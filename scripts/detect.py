#!/usr/bin/env python3
"""Detect people in every frame of a video with YOLOX; write a CSV of person boxes.

Usage: detect.py VIDEO OUT.csv [--step N] [--model yolox_m.onnx]
CSV columns: frame,score,x1,y1,x2,y2  (one row per person detection, score>=0.25;
frames with no detection get a row with score=0)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import cast

import cv2
import numpy as np
import onnxruntime as ort
from cv2.typing import MatLike
from numpy.typing import NDArray

# (score, x1, y1, x2, y2) in source-frame pixels
Box = tuple[float, float, float, float, float]

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 640


def make_grids() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Anchor-free YOLOX decoding grid: cell coordinates and stride for each of the 8400 outputs."""
    grids: list[NDArray[np.int_]] = []
    strides: list[NDArray[np.int_]] = []
    for s in (8, 16, 32):
        n = SIZE // s
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


GRID, STRIDE = make_grids()


def preprocess(img: MatLike) -> tuple[NDArray[np.float32], float]:
    """Letterbox a BGR frame into the 640x640 network input; returns the blob and the resize ratio."""
    h, w = int(img.shape[0]), int(img.shape[1])
    r = min(SIZE / h, SIZE / w)
    resized = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
    pad: NDArray[np.uint8] = np.full((SIZE, SIZE, 3), 114, np.uint8)
    pad[: resized.shape[0], : resized.shape[1]] = resized
    blob: NDArray[np.float32] = np.expand_dims(np.transpose(pad, (2, 0, 1)), 0).astype(np.float32)  # NCHW
    return blob, r


def decode(output: NDArray[np.float32], r: float, thr: float = 0.25) -> list[Box]:
    """Turn the raw (1, 8400, 85) network output into NMS-filtered person boxes, best first."""
    out = output[0]
    xy = (out[:, :2] + GRID) * STRIDE
    wh = np.exp(out[:, 2:4]) * STRIDE
    score = out[:, 4] * out[:, 5]  # objectness * person-class prob
    keep = score >= thr
    if not keep.any():
        return []
    xy, wh, score = xy[keep], wh[keep], score[keep]
    boxes = np.concatenate([xy - wh / 2, wh], 1) / r  # x,y,w,h in original pixels
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), thr, 0.45)
    res: list[Box] = []
    for i in np.array(idx).flatten():
        x, y, w, h = (float(v) for v in boxes[i])
        res.append((float(score[i]), x, y, x + w, y + h))
    return sorted(res, reverse=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--model", default=os.path.join(HERE, "yolox_m.onnx"),
                    help="YOLOX ONNX model (COCO, 640x640 input, raw 0-255 BGR)")
    a = ap.parse_args()
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    cap = cv2.VideoCapture(a.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t0 = time.time()
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "score", "x1", "y1", "x2", "y2"])
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % a.step == 0:
                blob, r = preprocess(img)
                # onnxruntime is untyped: its first output is the (1, 8400, 85) float32 tensor
                raw = cast("list[NDArray[np.float32]]", sess.run(None, {"images": blob}))[0]
                dets = decode(raw, r)
                if dets:
                    for d in dets:
                        wr.writerow([i, f"{d[0]:.3f}"] + [f"{v:.1f}" for v in d[1:]])
                else:
                    wr.writerow([i, 0, 0, 0, 0, 0])
                if i % 200 == 0:
                    el = time.time() - t0
                    print(f"{os.path.basename(a.video)} {i}/{total} {i / max(el, 1e-6):.1f} fps",
                          file=sys.stderr, flush=True)
            i += 1
    print(f"done {a.video}: {i} frames in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
