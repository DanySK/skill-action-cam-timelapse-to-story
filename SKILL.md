---
name: action-cam-timelapse-to-story
description: Turn landscape action-cam timelapses (DJI, GoPro, Insta360, any fixed-camera timelapse of people doing something) into vertical Instagram Stories / Reels — or other aspect ratios like 4:5 or 1:1 — with a crop window that automatically follows the person (or the group), fast-forwards or cuts the stretches where nobody is in shot, trims messy starts/ends, splits clips that contain several activities, and speeds each result up to a target length (20 s by default). Use this whenever the user wants horizontal footage made vertical, wants the frame to "stay on me", wants clips prepared for Instagram/TikTok/Shorts/stories, or wants long timelapses shortened, even if they don't mention tracking or Instagram explicitly.
---

# Action-cam timelapse → Instagram story

Pipeline: **probe → plan with the user → detect people → render drafts → review → fix → render finals from the originals.**
Everything is scripted with ffmpeg and a small ONNX person detector; no editing GUI.

The user judges by watching the videos; you judge by looking at contact sheets (`scripts/sheet.py`, then Read the image). Check a contact sheet after *every* render: framing problems (window on a reflection, bouncing at the frame edge, empty frames) are only visible there.

## 0. Setup

- Dependencies: Python 3 with `cv2` (OpenCV), `onnxruntime`, `numpy`, `scipy`, plus `ffmpeg`/`ffprobe` on PATH. Check with
  `python3 -c "import cv2, onnxruntime, numpy, scipy"`. If something is missing, tell the user what is needed and let them install it the way they prefer (system package manager or pip: `opencv-python onnxruntime numpy scipy`). If several Python interpreters exist, find the one that has these modules and call it explicitly.
- The CPU build of onnxruntime is enough; a GPU is not needed.
- Model: YOLOX-m ONNX (COCO classes), downloaded into the project folder, not into the skill:
  `curl -sSL -o tools/yolox_m.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx`
  Pass it with `--model`, or copy `scripts/detect.py` next to it. `yolox_s.onnx` from the same release is ~3× faster and somewhat less accurate.
- Keep all working files (model, detections, drafts, finals) inside the project folder.

## 1. Probe

```bash
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames:stream_side_data=rotation:format=duration -of compact clip.MP4
ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 clip.MP4   # empty = no audio
python3 scripts/sheet.py clip.MP4 sheet.jpg -n 6 -w 480     # then Read sheet.jpg
```
- **Rotation / variable frame rate**: if there is rotation side data, or `r_frame_rate` ≠ `avg_frame_rate`, first normalise to a constant-frame-rate, upright intermediate (`ffmpeg -i in -r <fps> -c:v libx264 -crf 16 -c:a copy norm.mp4`) and work from that, because OpenCV and ffmpeg may disagree on frame timing or orientation.
- Note per clip: who is in shot, mirrors (reflections get detected as people), handheld/camera-moving parts, and several camera setups (several activities: candidates for splitting).
- Cropping 9:16 out of 1080p leaves a 608-px-wide window, upscaled ~1.8×. That's fine on a phone but softer than the original. Mention it, and suggest shooting 2.7K/4K when vertical output is planned.

## 2. Plan with the user

Before the first render, ask briefly about the choices that change the result, offering the defaults:

| Choice | Option | Default |
|---|---|---|
| Output format | `--aspect` 9:16 / 4:5 / 1:1 / 16:9 (`--size` to override) | 9:16 at 1080×1920 |
| Who to follow | `--follow main` (one person) or `group` (keep everyone in frame) | main |
| Stretches with nobody in shot | `--absent speed` (fast-forward), `cut`, or `keep` | speed, very fast (`--absent-keep 0.15`): almost a cut, but time visibly passes |
| Final length | `--target S`, `0` for no speed-up | 20 s (one story card; short enough not to be skipped) |
| Audio | the original audio is kept and re-timed to stay in sync; clips without audio stay silent | — |

Recommended order: first a draft with the vertical framing and absences handled, at full length (`--target 0`). Speed up to the target length only in the finals, once the user has approved the framing and cuts.

## 3. Detect people (the slow step: run in background)

```bash
python3 tools/detect.py clip.MP4 tools/det/clip.csv --step 3 --model tools/yolox_m.onnx
```
Every 3rd frame is plenty for a timelapse, since the path is interpolated and smoothed anyway. YOLOX-m ran at ~4 detections/s on a 12-core CPU at 1080p; time it on the shortest clip first to estimate the rest. Run clips one after another (the runtime already uses all cores). Detections are reused by every later render, so this runs once per clip.

## 4. Render

```bash
python3 scripts/vertical.py clip.MP4 tools/det/clip.csv out/drafts/v1/clip.mp4 --target 0 --crf 28 --preset veryfast
python3 scripts/vertical.py ... --track-only    # instant dry run: prints resulting length / speed-up
```
How `vertical.py` behaves (full list: `--help`):
- **Path**: picks the subject per frame (continuity-based, or the group's bounding box), ignores boxes touching the frame edge when steering (partial bodies make the window bounce) but counts them as present, removes outliers, and smooths (`--sigma`, frames). During long absences the window eases to the centre of the action instead of freezing where the subject was last seen.
- **Timeline**: `--start/--end` trim or split; `--cut A-B` removes source ranges (repeatable); `--absent` with `--absent-gap` (min length, default 1 s), `--absent-keep`, and `--pad` (real-time margin kept around each absence); `--keep-end S` keeps S s of an empty final shot (e.g. the finished work); `--target` speeds up uniformly by frame decimation (keeps frames sharp; blending would ghost a moving person).
- **Output**: a single sub-pixel Lanczos crop+scale, H.264 (yuv420p, bt709, faststart), AAC audio when the source has audio. Also writes `<out>.track.csv` (crop centre, presence, kept, per source frame). It prints progress while rendering.

## 5. Review and fix

Make a contact sheet of every render (`python3 scripts/sheet.py out.mp4 sheet.jpg`), look at it, and report per clip: length, speed-up, size, and what you saw, including weak spots. Common fixes:

| Symptom | Fix |
|---|---|
| Window drifts to a small figure in a mirror | `--rel-min-h 0.7` (drop boxes under 70% of the typical person height). Only for clips with mirrors: it also drops crouching/bending poses. |
| Messy start/end (carrying the camera, setting it down) | Sheet the first/last ~30 s at 1 fps, find where the camera becomes stable, then `--start`/`--end`. Keep set-up activity if it's part of the story; ask when unsure. |
| One clip holds several activities / camera positions | Sample at 1 fps (then 2 fps around the transition) to find the camera move. ffmpeg's scene detection misses gradual handheld moves. Render each part with `--start/--end`, named as the user wants, and drop leftover handheld tails. |
| Something the user wants gone (a moment, a passer-by) | `--cut A-B` with a small margin, after confirming the times on a sheet. |
| Absences handled the wrong way | Re-ask the absence choice for that clip; switch `--absent` or `--absent-keep`. |
| Final reveal flashes by | `--target` decimates it too. Offer a longer `--keep-end` or a slightly lower speed-up. |

To inspect detections directly: `awk -F, 'NR>1 && $1>=2000 && $1<=2250 && $2>=0.3' tools/det/clip.csv` (frame, score, box).

## 6. Drafts, finals and encoding

- **Never overwrite an earlier render**: the user wants to see the steps. Each draft round gets its own folder (`out/drafts/v1/`, `v2/`, …). Finals go to `out/final/<clip>_story_v1.mp4`, and a corrected final becomes `_v2` (keep `_v1`). Name split parts as the user asks.
- **Drafts**: CRF ~28, `--preset veryfast`. Good enough to judge framing and cuts, quick, and ~10× smaller.
- **Finals**: rendered straight from the original footage (never re-encode a draft), CRF 18, preset slow, with the agreed `--target`.
- **Codec**: H.264, not x265. Instagram re-encodes everything, H.264 is the safest upload format, and x265 would save only a few MB per short clip at several times the encode time.
- Rough sizes for 1080×1920 timelapse output: CRF 18 ≈ 1.6–1.9 MB/s (a 20 s final ≈ 40–50 MB); CRF 28 veryfast ≈ 0.15 MB/s. Timelapses compress poorly because every frame differs.

## 7. Long jobs

- Run detection and multi-clip renders in the background. Renders of different clips can run in parallel.
- For ETAs, use the progress lines the scripts print (frames done / total). Output file size is a poor proxy, because bitrate varies a lot with content.
- In shells that don't word-split variables (zsh), write options out literally rather than storing them in `$OPTS`.
