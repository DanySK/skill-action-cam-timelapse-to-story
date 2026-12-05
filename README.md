# action-cam-timelapse-to-story

An agent skill (for Claude Code and other agents that read `SKILL.md`) that turns landscape action-cam timelapses into vertical Instagram stories. The crop window follows the person in the shot.

Given a fixed-camera timelapse of someone working, the agent:

- detects people in every frame with a small ONNX model (YOLOX) and steers a smooth 9:16 (or 4:5, 1:1, 16:9) crop window to follow them, or the whole group;
- fast-forwards, cuts or keeps the stretches where nobody is in shot (your choice; the default is a near-cut fast-forward);
- trims messy starts and ends, splits clips that contain several activities, and removes ranges you don't want;
- speeds the result up to a target length (20 s by default, one story card);
- keeps the original audio in sync through every cut and speed change, or produces a silent video if the source has none;
- renders cheap drafts for review, then CRF 18 H.264 finals straight from the originals, without overwriting earlier versions.

The workflow and the lessons behind each default are in [`SKILL.md`](SKILL.md).

## Install

As a Claude Code plugin, via the [DanySK marketplace](https://github.com/DanySK/claude-marketplace):

```
/plugin marketplace add DanySK/claude-marketplace
/plugin install action-cam-timelapse-to-story@danysk
```

As a plain skill (Claude Code or any agent supporting [Agent Skills](https://agentskills.io)), copy or clone this folder into the agent's skills directory, for example:

```bash
git clone https://github.com/DanySK/skill-action-cam-timelapse-to-story.git ~/.claude/skills/action-cam-timelapse-to-story
```

Then ask something like *"make these timelapses vertical for Instagram stories, keeping the frame on me"*.

## Requirements

- `ffmpeg` and `ffprobe` on `PATH`
- Python ≥ 3.10 with `opencv-python(-headless)`, `onnxruntime`, `numpy` and `scipy`. With [uv](https://docs.astral.sh/uv/): `uv sync`.
- The YOLOX model, downloaded on first use into your project folder (not into the skill):
  `curl -sSL -o yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx`

A GPU is not needed: detection runs on the CPU.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/detect.py VIDEO OUT.csv --step 3 --model yolox_m.onnx` | Person boxes per frame (the slow step; run once per clip). |
| `scripts/vertical.py VIDEO DETS.csv OUT.mp4 [options]` | Crop path, timeline editing (trim, cut, absences, target length), rendering and audio re-timing. `--track-only` gives an instant dry run. See `--help`. |
| `scripts/sheet.py VIDEO OUT.jpg [-n N]` | Contact sheet of N frames, used by the agent to check its own renders. |

Example:

```bash
uv run scripts/detect.py clip.mp4 clip.csv --step 3 --model yolox_m.onnx
uv run scripts/vertical.py clip.mp4 clip.csv drafts/v1/clip.mp4 --target 0 --crf 28 --preset veryfast   # draft
uv run scripts/vertical.py clip.mp4 clip.csv final/clip_story_v1.mp4                                     # 20 s final
```

## Development

```bash
uv sync
uv run pytest                 # all tests, including real model inference (downloads yolox_s, ~35 MB)
uv run pytest -m "not model"  # skip the model download
uv run ruff check             # lint: style, imports, likely bugs, security, missing annotations
uv run basedpyright           # strict type checking
uv run vulture                # dead code
```

All tool settings live in `pyproject.toml`. The tests render synthetic `ffmpeg` test footage with simulated detections, so no real video is needed. CI runs them on Linux, macOS and Windows. Dependencies are kept up to date by Renovate.

## License

[GPL-3.0-or-later](LICENSE)
