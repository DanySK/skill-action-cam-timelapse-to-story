"""End-to-end renders on synthetic footage with fake detections (needs ffmpeg)."""
from __future__ import annotations

import csv
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
from conftest import FPS, ROOT, SCRIPTS, make_video, probe, run_vertical, write_dets


@pytest.fixture(scope="module")
def clip_audio(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("clip")
    return make_video(d / "a.mp4", 12, audio=True), write_dets(d / "a.csv", 12 * FPS, absent=[(150, 240)])


@pytest.fixture(scope="module")
def clip_silent(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("clip")
    return make_video(d / "s.mp4", 6, audio=False), write_dets(d / "s.csv", 6 * FPS)


def test_story_with_audio_and_target(clip_audio: tuple[Path, Path], tmp_path: Path) -> None:
    video, dets = clip_audio
    out = tmp_path / "story.mp4"
    run_vertical(video, dets, out, "--target", "4", "--crf", "35", "--preset", "ultrafast")
    s = probe(out)
    assert (int(s["video"]["width"]), int(s["video"]["height"])) == (1080, 1920)
    assert float(s["video"]["duration"]) == pytest.approx(4, abs=0.1)
    assert float(s["audio"]["duration"]) == pytest.approx(float(s["video"]["duration"]), abs=0.05)
    assert not list(tmp_path.glob("*.tmp.mp4"))


def test_full_length_with_cut_keeps_audio_in_sync(clip_audio: tuple[Path, Path], tmp_path: Path) -> None:
    video, dets = clip_audio
    out = tmp_path / "full.mp4"
    run_vertical(video, dets, out, "--target", "0", "--absent", "keep", "--cut", "2-4",
                 "--crf", "35", "--preset", "ultrafast")
    s = probe(out)
    assert float(s["video"]["duration"]) == pytest.approx(10, abs=0.1)
    assert float(s["audio"]["duration"]) == pytest.approx(10, abs=0.05)


def test_silent_source_gives_silent_output(clip_silent: tuple[Path, Path], tmp_path: Path) -> None:
    video, dets = clip_silent
    out = tmp_path / "silent.mp4"
    r = run_vertical(video, dets, out, "--target", "0", "--crf", "35", "--preset", "ultrafast")
    assert "no audio" in r.stderr
    assert "audio" not in probe(out)


@pytest.mark.parametrize(("aspect", "size"), [("4:5", (1080, 1350)), ("1:1", (1080, 1080)), ("16:9", (1920, 1080))])
def test_aspect_ratios(clip_silent: tuple[Path, Path], tmp_path: Path, aspect: str, size: tuple[int, int]) -> None:
    video, dets = clip_silent
    out = tmp_path / "x.mp4"
    run_vertical(video, dets, out, "--aspect", aspect, "--target", "1", "--crf", "35", "--preset", "ultrafast")
    v = probe(out)["video"]
    assert (int(v["width"]), int(v["height"])) == size


def test_track_follows_subject(clip_silent: tuple[Path, Path], tmp_path: Path) -> None:
    video, dets = clip_silent
    out = tmp_path / "t.mp4"
    run_vertical(video, dets, out, "--track-only", "--sigma", "3")
    assert not out.exists()
    with open(tmp_path / "t.track.csv") as fh:
        rows = list(csv.DictReader(fh))
    xs = [float(r["cx"]) for r in rows]
    assert xs[len(xs) // 2] == pytest.approx(960, abs=60)   # subject crosses the centre mid-clip
    assert xs[-1] > xs[0] + 800                               # and the window followed it right


def test_absences_are_sped_through(clip_audio: tuple[Path, Path], tmp_path: Path) -> None:
    video, dets = clip_audio
    r = run_vertical(video, dets, tmp_path / "d.mp4", "--track-only", "--target", "0")
    # a 3 s absence becomes ~0.15 s + 2 x 0.15 s padding: 12 s -> ~9.4 s
    assert "-> 9." in r.stderr


def test_sheet_script(clip_silent: tuple[Path, Path], tmp_path: Path) -> None:
    video, _ = clip_silent
    out = tmp_path / "sheet.jpg"
    subprocess.run([sys.executable, str(SCRIPTS / "sheet.py"), str(video), str(out), "-n", "4"], check=True)
    assert out.stat().st_size > 0


MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"


@pytest.mark.model
def test_detect_end_to_end(clip_silent: tuple[Path, Path], tmp_path: Path) -> None:
    model = ROOT / ".cache" / "yolox_s.onnx"
    if not model.exists():
        model.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model)
    video, _ = clip_silent
    out = tmp_path / "det.csv"
    subprocess.run([sys.executable, str(SCRIPTS / "detect.py"), str(video), str(out),
                    "--step", "30", "--model", str(model)], check=True)
    with open(out) as fh:
        rows = list(csv.DictReader(fh))
    assert {int(r["frame"]) for r in rows} == {0, 30, 60, 90, 120, 150}
