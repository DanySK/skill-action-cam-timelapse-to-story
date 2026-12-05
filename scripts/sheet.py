#!/usr/bin/env python3
"""Contact sheet: N evenly spaced frames of a video tiled into one image (rows of up to 20).

Usage: sheet.py VIDEO OUT.jpg [-n 20] [-w 108] [--start S] [--duration S]

Look at the result with an image viewer (agents: read the image). Some ffmpeg builds lack
drawtext, so no timestamps are burned in: frame i is at START + i * DURATION / N.
"""
from __future__ import annotations

import argparse
import subprocess


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("-n", type=int, default=20, help="number of frames")
    ap.add_argument("-w", "--width", type=int, default=108, help="thumbnail width in pixels")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None, help="default: until the end")
    a = ap.parse_args()
    d = a.duration
    if d is None:
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "csv=p=0", a.video], capture_output=True, text=True,
                                 check=True).stdout) - a.start
    cols = min(a.n, 20)
    rows = -(-a.n // cols)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.start), "-i", a.video, "-t", str(d),
                    "-vf", f"fps={a.n}/{d},scale={a.width}:-1,tile={cols}x{rows}", "-frames:v", "1", a.out],
                   check=True)
    print(f"{a.out}: {a.n} frames from {a.start:g}s over {d:.2f}s (one every {d / a.n:.2f}s)")


if __name__ == "__main__":
    main()
