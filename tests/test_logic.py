"""Unit tests for the path, timeline and audio-timing logic of vertical.py and the decoder of detect.py."""
from types import SimpleNamespace

import numpy as np
import pytest

FPS = 30.0


def opts(**kw):
    base = dict(absent="speed", absent_gap=1.0, absent_keep=0.15, pad=0.15, keep_end=0.0, target=0)
    base.update(kw)
    return SimpleNamespace(**base)


# ------------------------------------------------------------------ path

def test_path_interpolates_and_clips(vertical):
    path = vertical.build_path({0: 100.0, 30: 1000.0, 60: 1800.0}, 90, 304, 1616, sigma=0.1)
    assert path.min() >= 304 and path.max() <= 1616
    assert path[0] == pytest.approx(304)            # clipped to the left bound
    assert path[30] == pytest.approx(1000, abs=1)
    assert np.all(np.diff(path) >= -1e-6)           # monotone between monotone samples


def test_path_without_points_is_centred(vertical):
    assert np.allclose(vertical.build_path({}, 10, 300, 700, sigma=5), 500)


def test_long_absence_rests_at_action_centre(vertical):
    pts = {f: 500.0 for f in range(0, 60, 3)} | {f: 1500.0 for f in range(600, 660, 3)}
    pts |= {f: 1000.0 for f in range(900, 960, 3)}
    path = vertical.build_path(pts, 1000, 0, 1920, sigma=1)
    assert path[330] == pytest.approx(1000, abs=1)  # median of all positions, not the last-seen 500


def test_pick_track_follows_continuity_and_skips_small_boxes(vertical):
    big = lambda cx, s=0.9: (s, cx - 100, 200, cx + 100, 900)
    dets = {0: [big(500)], 3: [big(520, 0.8), big(1500, 0.85)], 6: [big(540), (0.95, 1400, 600, 1450, 700)]}
    tr = vertical.pick_track(dets, [0, 3, 6], 1920, 1080, 0.35, 0.0, "main")
    assert tr[3][0] == pytest.approx(520)           # continuity beats a slightly higher score
    tr = vertical.pick_track(dets, [0, 3, 6], 1920, 1080, 0.35, 0.7, "main")
    assert tr[6][0] == pytest.approx(540)           # tiny "reflection" box ignored with rel_min_h


def test_pick_track_group_and_edge_flag(vertical):
    dets = {0: [(0.9, 0, 200, 200, 900), (0.9, 1000, 200, 1200, 900)]}
    tr = vertical.pick_track(dets, [0], 1920, 1080, 0.35, 0.0, "group")
    cx, cy, edge = tr[0]
    assert cx == pytest.approx(600) and edge is True


# ------------------------------------------------------------------ timeline

def absent_mask(m, ranges):
    present = np.ones(m, bool)
    for a, b in ranges:
        present[a:b] = False
    return present


@pytest.mark.parametrize("mode,expected", [("keep", 900), ("cut", 900 - 300 + 2 * 4), ("speed", 900 - 300 + 2 * 4 + 4)])
def test_absent_modes(vertical, mode, expected):
    present = absent_mask(900, [(300, 600)])         # a 10 s absence
    keep = vertical.choose_frames(present, np.zeros(900, bool), FPS, opts(absent=mode, absent_keep=0.15))
    assert keep.sum() == pytest.approx(expected, abs=1)


def test_short_absence_untouched(vertical):
    present = absent_mask(300, [(100, 120)])         # 0.67 s < absent_gap
    assert vertical.choose_frames(present, np.zeros(300, bool), FPS, opts()).all()


def test_cut_and_keep_end(vertical):
    present = absent_mask(600, [(500, 600)])         # empty until the end
    excl = np.zeros(600, bool)
    excl[100:200] = True
    keep = vertical.choose_frames(present, excl, FPS, opts(keep_end=1.0))
    assert not keep[100:200].any()
    assert keep[500:530].all() and not keep[530:].any()


def test_target_speed_up(vertical):
    keep = vertical.choose_frames(np.ones(3000, bool), np.zeros(3000, bool), FPS, opts(target=20))
    assert keep.sum() == 600
    assert keep[0] and keep[-1]


# ------------------------------------------------------------------ audio timing

def test_audio_segments_match_output_duration(vertical):
    rng = np.random.default_rng(0)
    keep = rng.random(5000) < 0.3
    keep[1000:2000] = False                           # a cut
    frames = np.flatnonzero(keep)
    segs = vertical.audio_segments(frames, FPS)
    assert sum(d for _, _, d in segs) == pytest.approx(len(frames) / FPS)
    assert all(s1 > s0 for s0, s1, _ in segs)
    assert all(s0 >= segs[i - 1][1] - 1e-9 for i, (s0, _, _) in enumerate(segs) if i)  # monotone, no overlap


def test_uniform_decimation_is_one_segment(vertical):
    segs = vertical.audio_segments(np.arange(0, 3000, 5), FPS)
    assert len(segs) == 1
    s0, s1, d = segs[0]
    assert (s1 - s0) / d == pytest.approx(5)


@pytest.mark.parametrize("f", [0.3, 1.0, 2.5, 99, 150, 4000])
def test_atempo_chain_product(vertical, f):
    chain = vertical.atempo_chain(f)
    vals = [float(p.split("=")[1]) for p in chain.split(",") if p]
    assert all(0.5 <= v <= 100 for v in vals)
    assert np.prod(vals or [1.0]) == pytest.approx(f, rel=1e-4)


# ------------------------------------------------------------------ detector decoding

def test_detect_decode_finds_synthetic_person(detect):
    out = np.zeros((1, 8400, 85), np.float32)
    out[0, :, 2:4] = -10                              # tiny boxes everywhere ...
    i = 100                                           # ... and one confident person at grid cell 100 (stride 8)
    out[0, i, :4] = [0.5, 0.5, np.log(10), np.log(20)]
    out[0, i, 4] = out[0, i, 5] = 0.99
    dets = detect.decode(out, r=0.5)
    assert len(dets) == 1
    score, x1, y1, x2, y2 = dets[0]
    gx, gy = detect.GRID[i]
    assert score > 0.9
    assert (x1 + x2) / 2 == pytest.approx((gx + 0.5) * 8 / 0.5)
    assert (y2 - y1) == pytest.approx(160 / 0.5)


def test_detect_preprocess_letterbox(detect):
    blob, r = detect.preprocess(np.zeros((1080, 1920, 3), np.uint8))
    assert blob.shape == (1, 3, 640, 640)
    assert r == pytest.approx(640 / 1920)
