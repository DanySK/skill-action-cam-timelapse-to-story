"""Shared helpers: synthetic footage, fake detections, and script runners."""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
FPS = 30
W, H = 1920, 1080


def need_ffmpeg() -> None:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg/ffprobe not on PATH")


def make_video(path: Path, seconds: int, audio: bool) -> Path:
    """Synthetic 1920x1080 landscape clip (optionally with a tone)."""
    need_ffmpeg()
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={W}x{H}:rate={FPS}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


def write_dets(path: Path, n_frames: int, absent: Sequence[tuple[int, int]] = (), step: int = 3) -> Path:
    """Fake detections: one person walking left to right, missing during the `absent` frame ranges."""
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "score", "x1", "y1", "x2", "y2"])
        for fr in range(0, n_frames, step):
            if any(a <= fr < b for a, b in absent):
                wr.writerow([fr, 0, 0, 0, 0, 0])
                continue
            cx = 300 + (W - 600) * fr / n_frames
            wr.writerow([fr, 0.9, cx - 100, 300, cx + 100, 1000])
    return path


def probe(path: Path) -> dict[str, dict[str, Any]]:
    """ffprobe streams of a file, keyed by codec type ("video", "audio")."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def run_vertical(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPTS / "vertical.py"), *map(str, args)],
                          capture_output=True, text=True, check=True)
