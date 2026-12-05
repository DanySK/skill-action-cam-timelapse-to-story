import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
FPS = 30
W, H = 1920, 1080


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def vertical():
    return load_script("vertical")


@pytest.fixture(scope="session")
def detect():
    return load_script("detect")


def need_ffmpeg():
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg/ffprobe not on PATH")


def make_video(path, seconds, audio):
    """Synthetic 1920x1080 landscape clip (optionally with a tone)."""
    need_ffmpeg()
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={W}x{H}:rate={FPS}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


def write_dets(path, n_frames, absent=(), step=3):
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


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def run_vertical(*args):
    return subprocess.run([sys.executable, str(SCRIPTS / "vertical.py"), *map(str, args)],
                          capture_output=True, text=True, check=True)
