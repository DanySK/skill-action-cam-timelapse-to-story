#!/usr/bin/env python3
"""Reframe a video to another aspect ratio (default 9:16) with a crop window that follows people.

Usage: vertical.py VIDEO DETECTIONS.csv OUT.mp4 [options]   (see --help)

Inputs: the source video and the person detections written by detect.py.
Outputs: OUT.mp4 (H.264 video; the original audio, re-timed to match, if the source has any)
and OUT.track.csv (per source frame: crop centre, person present, frame kept).

Timeline editing, applied in this order on source frames:
  --start/--end      restrict to a sub-range (trim, or split one clip into several outputs)
  --cut A-B          remove a source time range entirely (repeatable)
  --absent MODE      what to do with stretches where nobody is detected for > --absent-gap s:
                     speed (default: fast-forward them to --absent-keep s), cut, or keep
  --target S         uniform speed-up (frame decimation) so the result lasts at most S s (0 = off)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

Det = tuple[float, float, float, float, float]   # (score, x1, y1, x2, y2) in source pixels
Track = dict[int, tuple[float, float, bool]]     # frame -> (cx, cy, touches_frame_edge)
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Segment = tuple[float, float, float]             # (src_start_s, src_end_s, out_dur_s)


@dataclass(frozen=True)
class TimelineOptions:
    """How choose_frames treats absences and the final length (see the --absent* and --target options)."""

    absent: str = "speed"
    absent_gap: float = 1.0
    absent_keep: float = 0.15
    pad: float = 0.15
    keep_end: float = 0.0
    target: float | None = 20.0


# ---------------------------------------------------------------- detections -> subject track

def load_dets(path: str) -> tuple[dict[int, list[Det]], list[int]]:
    """Read detect.py output: person boxes per frame, and the list of frames that were analysed."""
    dets: dict[int, list[Det]] = {}
    sampled: set[int] = set()
    with open(path) as f:
        for r in csv.DictReader(f):
            fr, sc = int(r["frame"]), float(r["score"])
            sampled.add(fr)
            if sc > 0:
                dets.setdefault(fr, []).append((sc, float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])))
    return dets, sorted(sampled)


def pick_track(dets: dict[int, list[Det]], sampled: Sequence[int], W: int, H: int,
               min_score: float, rel_min_h: float, follow: str) -> Track:
    """One subject position per sampled frame. Returns {frame: (cx, cy, touches_edge)}.

    follow="main": a single person, favouring continuity with the previous pick.
    follow="group": the box enclosing everyone detected.
    rel_min_h > 0 drops boxes shorter than that fraction of the clip's typical person height
    (mirror reflections); it also drops crouching poses, so only use it when mirrors cause trouble.
    """
    good = [d[4] - d[2] for fr in sampled for d in dets.get(fr, [])
            if d[0] >= 0.7 and d[1] > 2 and d[3] < W - 2]
    ref = float(np.median(good)) if good else 0.0
    track: Track = {}
    prev: float | None = None
    for fr in sampled:
        cands = [d for d in dets.get(fr, []) if d[0] >= min_score and d[4] - d[2] >= rel_min_h * ref]
        if not cands:
            continue
        if follow == "group":
            x1, y1 = min(d[1] for d in cands), min(d[2] for d in cands)
            x2, y2 = max(d[3] for d in cands), max(d[4] for d in cands)
        else:
            def cost(d: Det, prev: float | None = prev) -> float:
                jump = 0 if prev is None else abs((d[1] + d[3]) / 2 - prev) / W
                return -d[0] + 0.8 * jump
            _, x1, y1, x2, y2 = min(cands, key=cost)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        track[fr] = (cx, cy, x1 <= 2 or x2 >= W - 2 or y1 <= 2 or y2 >= H - 2)
        prev = cx
    return track


def build_path(points: dict[int, float], n: int, lo: float, hi: float, sigma: float,
               hold_gap: int = 45, ease: int = 30) -> FloatArray:
    """Smooth 1-D crop-centre path over n frames from sparse {frame: value}, clipped to [lo, hi].

    Short gaps are interpolated. During long absences the window eases to the centre of the
    action (median position) instead of freezing wherever the subject was last seen.
    """
    if not points:
        return np.full(n, (lo + hi) / 2)
    frames = sorted(points)
    xs = np.array([points[f] for f in frames])
    if len(xs) >= 5:
        xs = ndimage.median_filter(xs, size=5, mode="nearest")  # single-sample outliers
    home = float(np.median(xs))
    path: FloatArray = np.empty(n)

    def rest(a: int, b: int, x_from: float, x_to: float | None) -> None:
        e = min(ease, (b - a) // 2)
        path[a:b] = home
        path[a:a + e] = np.linspace(x_from, home, e, endpoint=False)
        if x_to is not None:
            path[b - e:b] = np.linspace(home, x_to, e, endpoint=False)

    if frames[0] > hold_gap:
        rest(0, frames[0], home, xs[0])
    else:
        path[:frames[0]] = xs[0]
    if n - frames[-1] > hold_gap:
        rest(frames[-1], n, xs[-1], None)
    else:
        path[frames[-1]:] = xs[-1]
    for (f0, x0), (f1, x1) in zip(zip(frames[:-1], xs[:-1], strict=True), zip(frames[1:], xs[1:], strict=True),
                                  strict=True):
        if f1 - f0 <= hold_gap:
            path[f0:f1] = np.linspace(x0, x1, f1 - f0, endpoint=False)
        else:
            rest(f0, f1, x0, x1)
    smooth: FloatArray = ndimage.gaussian_filter1d(path, sigma, mode="nearest")
    return np.clip(smooth, lo, hi)


# ---------------------------------------------------------------- timeline (which frames to keep)

def runs(mask: BoolArray) -> Iterator[tuple[int, int]]:
    """Yield (start, end) of consecutive True runs."""
    i, m = 0, len(mask)
    while i < m:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < m and mask[j]:
            j += 1
        yield i, j
        i = j


def choose_frames(present: BoolArray, excl: BoolArray, fps: float, a: TimelineOptions) -> BoolArray:
    """Decide which source frames make it into the output (absences, cuts, then --target)."""
    m = len(present)
    keep: BoolArray = np.ones(m, bool)
    if a.absent != "keep":
        pad = round(a.pad * fps)
        for i, j in runs(~present):
            if j == m:  # absence until the end: keep --keep-end seconds of it (e.g. a reveal)
                keep[min(m, i + round(a.keep_end * fps)):] = False
                continue
            if (j - i) / fps <= a.absent_gap:
                continue
            lo, hi = (i + pad if i > 0 else 0), j - pad
            keep[lo:hi] = False
            k = round(a.absent_keep * fps) if a.absent == "speed" else 0
            if hi - lo > k > 0:
                keep[np.linspace(lo, hi - 1, k).round().astype(int)] = True
    keep &= ~excl
    if a.target and a.target > 0:
        idx = np.flatnonzero(keep)
        k = int(a.target * fps)
        if len(idx) > k:
            keep[:] = False
            keep[idx[np.linspace(0, len(idx) - 1, k).round().astype(int)]] = True
            print(f"speed-up x{len(idx) / k:.2f} to reach {a.target:g}s", file=sys.stderr)
    return keep


# ---------------------------------------------------------------- audio

def audio_info(video: str) -> int | None:
    """Sample rate of the first audio stream, or None if the video has no audio."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate", "-of", "json", video], capture_output=True, text=True).stdout
    s = json.loads(out or "{}").get("streams", [])
    return int(s[0]["sample_rate"]) if s else None


def audio_segments(src_frames: Sequence[int] | NDArray[np.intp], fps: float) -> list[Segment]:
    """Group kept source frames into segments with a roughly constant step.

    Returns [(src_start_s, src_end_s, out_dur_s)]: each segment's source audio gets time-stretched
    to its output duration, so sound stays in sync with picture through cuts and speed changes.
    """
    fr = [int(v) for v in src_frames]
    segs: list[Segment] = []
    a, n = 0, len(fr)
    while a < n:
        b = a
        mean: float | None = None
        while b + 1 < n:
            step = fr[b + 1] - fr[b]
            if mean is not None and not (mean / 1.5 <= step <= mean * 1.5):
                break
            mean = step if mean is None else (mean * (b - a) + step) / (b - a + 1)
            b += 1
        step_s = mean or 1.0
        end = fr[b] + step_s
        if b + 1 < n:  # never run into the next segment's audio
            end = min(end, fr[b + 1])
        segs.append((fr[a] / fps, end / fps, (b - a + 1) / fps))
        a = b + 1
    return segs


def atempo_chain(f: float) -> str:
    """ffmpeg atempo filters (each limited to 0.5-100) whose product is the tempo factor f."""
    parts: list[float] = []
    while f > 100:
        parts.append(100.0)
        f /= 100
    while f < 0.5:
        parts.append(0.5)
        f /= 0.5
    parts.append(f)
    return ",".join(f"atempo={p:.6f}" for p in parts if abs(p - 1) > 1e-4)


def mux_audio(video_only: str, source: str, out: str, segs: list[Segment], sr: int) -> None:
    """Add the source audio, re-timed segment by segment, to the rendered (silent) video."""
    graph: list[str] = []
    labels: list[str] = []
    for i, (s0, s1, dur) in enumerate(segs):
        ns = round(dur * sr)
        f = (s1 - s0) / dur
        chain = f"[1:a]atrim=start={s0:.5f}:end={s1:.5f},asetpts=PTS-STARTPTS"
        if f > 50:  # essentially a cut: a slice at natural speed beats unintelligible noise
            chain = f"[1:a]atrim=start={s0:.5f}:duration={dur:.5f},asetpts=PTS-STARTPTS"
        elif atempo_chain(f):
            chain += "," + atempo_chain(f)
        chain += f",aresample={sr},apad=whole_len={ns},atrim=end_sample={ns}[a{i}]"
        graph.append(chain)
        labels.append(f"[a{i}]")
    graph.append("".join(labels) + f"concat=n={len(labels)}:v=0:a=1[aout]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video_only, "-i", source,
                    "-filter_complex", ";".join(graph), "-map", "0:v", "-map", "[aout]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out],
                   check=True)


# ---------------------------------------------------------------- main

def parse_ratio(s: str) -> float:
    w, h = (float(v) for v in s.replace("x", ":").split(":"))
    return w / h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("dets")
    ap.add_argument("out")
    g = ap.add_argument_group("framing")
    g.add_argument("--aspect", default="9:16", help="output aspect ratio, e.g. 9:16 (stories/reels), 4:5, 1:1, 16:9")
    g.add_argument("--size", default=None, help="output WxH; default: 1080 on the short side at --aspect")
    g.add_argument("--follow", choices=["main", "group"], default="main",
                   help="main: follow one person; group: keep everyone detected in frame")
    g.add_argument("--sigma", type=float, default=15.0, help="path smoothing, in frames")
    g.add_argument("--min-score", type=float, default=0.35)
    g.add_argument("--rel-min-h", type=float, default=0.0,
                   help="ignore boxes shorter than this fraction of typical person height (mirror reflections)")
    g = ap.add_argument_group("timeline")
    g.add_argument("--start", type=float, default=0.0)
    g.add_argument("--end", type=float, default=None)
    g.add_argument("--cut", action="append", default=[], help="source range A-B in seconds to remove; repeatable")
    g.add_argument("--absent", choices=["speed", "cut", "keep"], default="speed")
    g.add_argument("--absent-gap", type=float, default=1.0, help="absences longer than this (s) are handled")
    g.add_argument("--absent-keep", type=float, default=0.15, help="--absent speed: seconds each absence lasts")
    g.add_argument("--pad", type=float, default=0.15, help="seconds of real time kept at each side of an absence")
    g.add_argument("--keep-end", type=float, default=0.0, help="seconds of a trailing absence to keep (a reveal)")
    g.add_argument("--target", type=float, default=20.0, help="max output length in seconds; 0 = no speed-up")
    g = ap.add_argument_group("encoding")
    g.add_argument("--crf", type=int, default=18)
    g.add_argument("--preset", default="slow")
    g.add_argument("--no-audio", action="store_true")
    g.add_argument("--track-only", action="store_true", help="dry run: print durations, write track CSV only")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    r = parse_ratio(a.aspect)
    if a.size:
        out_w, out_h = (int(v) for v in a.size.lower().split("x"))
    else:
        # Instagram-native: 1080 on the short side (1080x1920, 1080x1350, 1080x1080, 1920x1080)
        out_w, out_h = (1080, round(1080 / r / 2) * 2) if r <= 1 else (round(1080 * r / 2) * 2, 1080)
    if r < W / H:   # output narrower than source: full height, pan horizontally
        crop_w, crop_h = H * r, float(H)
    else:           # output wider: full width, pan vertically
        crop_w, crop_h = float(W), W / r
    scale = out_h / crop_h

    f0 = round(a.start * fps)
    f1 = n if a.end is None else min(n, round(a.end * fps))
    m = f1 - f0
    excl: BoolArray = np.zeros(m, bool)
    for rng in a.cut:
        c0, c1 = (float(v) for v in rng.split("-"))
        excl[max(0, round(c0 * fps) - f0): max(0, round(c1 * fps) - f0)] = True

    dets, sampled = load_dets(a.dets)
    dets = {k - f0: v for k, v in dets.items() if f0 <= k < f1 and not excl[k - f0]}
    sampled = [k - f0 for k in sampled if f0 <= k < f1 and not excl[k - f0]]
    track = pick_track(dets, sampled, W, H, a.min_score, a.rel_min_h, a.follow)

    present: BoolArray = np.zeros(m, bool)
    for f in track:
        present[max(0, f - 7): f + 8] = True
    inside = {f: v for f, v in track.items() if not v[2]}  # edge boxes make the window bounce
    px = build_path({f: v[0] for f, v in inside.items()}, m, crop_w / 2, W - crop_w / 2, a.sigma)
    py = build_path({f: v[1] for f, v in inside.items()}, m, crop_h / 2, H - crop_h / 2, a.sigma)
    timeline = TimelineOptions(absent=a.absent, absent_gap=a.absent_gap, absent_keep=a.absent_keep,
                               pad=a.pad, keep_end=a.keep_end, target=a.target)
    keep = choose_frames(present, excl, fps, timeline)

    with open(os.path.splitext(a.out)[0] + ".track.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "cx", "cy", "present", "kept"])
        for i in range(m):
            wr.writerow([i + f0, f"{px[i]:.1f}", f"{py[i]:.1f}", int(present[i]), int(keep[i])])
    print(f"{a.video} [{f0}:{f1}] {m / fps:.1f}s -> {keep.sum() / fps:.1f}s at {out_w}x{out_h}; "
          f"subject present {present.mean() * 100:.0f}%", file=sys.stderr)
    if a.track_only:
        return

    sr = None if a.no_audio else audio_info(a.video)
    video_out = a.out if sr is None else os.path.splitext(a.out)[0] + ".noaudio.tmp.mp4"
    ff = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", f"{fps}", "-i", "-",
        "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-pix_fmt", "yuv420p",
        "-profile:v", "high", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart", video_out,
    ], stdin=subprocess.PIPE)
    if ff.stdin is None:
        raise RuntimeError("could not open a pipe to ffmpeg")
    for _ in range(f0):  # decode-skip: frame-accurate, unlike seeking
        cap.grab()
    total, done = int(keep.sum()), 0
    for i in range(m):
        ok, img = cap.read()
        if not ok:
            break
        if not keep[i]:
            continue
        x0, y0 = px[i] - crop_w / 2, py[i] - crop_h / 2
        M = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]], np.float32)
        ff.stdin.write(cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_LANCZOS4,
                                      borderMode=cv2.BORDER_REPLICATE).tobytes())
        done += 1
        if done % 300 == 0:
            print(f"{os.path.basename(a.out)}: {done}/{total} frames ({100 * done // total}%)",
                  file=sys.stderr, flush=True)
    ff.stdin.close()
    ff.wait()

    if sr is not None:
        src_frames = np.flatnonzero(keep) + f0
        mux_audio(video_out, a.video, a.out, audio_segments(src_frames, fps), sr)
        os.remove(video_out)
    print(f"wrote {a.out}" + ("" if sr else " (no audio)"), file=sys.stderr)


if __name__ == "__main__":
    main()
