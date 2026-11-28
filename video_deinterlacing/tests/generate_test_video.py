"""Generate synthetic progressive test videos.

Each video has a gradient background (smooth region), a static checkerboard
(static edges) and moving objects (moving edges): a coloured rectangle, a
circle and a thin diagonal bar. Speed and direction vary with the seed, so
several videos can be generated and split by source for a smoke test.

These clips are TEST FIXTURES for checking the pipeline, not training data
for research results.

    python tests/generate_test_video.py                 # one video
    python tests/generate_test_video.py --n_videos 6    # six different ones
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import INPUT_DIR  # noqa: E402


def make_frames(n_frames=48, width=320, height=240, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg = np.stack([60 + 120 * xx / width, 80 + 100 * yy / height, 160 - 60 * xx / width], -1)
    vx, vy = rng.uniform(2, 7) * rng.choice([-1, 1]), rng.uniform(1, 4) * rng.choice([-1, 1])
    cvx = rng.uniform(3, 8) * rng.choice([-1, 1])
    colour = tuple(int(c) for c in rng.integers(40, 255, 3))
    frames = []
    for t in range(n_frames):
        img = bg.copy().astype(np.uint8)
        # static checkerboard (static edges)
        # 7-px squares starting on an odd row, so the edges do not all line up
        # with the field structure (grid-aligned edges would unfairly favour bob)
        s = max(7, min(63, height - 18, width - 18) // 7 * 7)   # fits small test frames too
        cb = ((np.arange(s)[:, None] // 7 + np.arange(s)[None, :] // 7) % 2) * 255
        img[17:17 + s, width - 17 - s:width - 17] = cb[..., None].astype(np.uint8)
        # moving rectangle (bounces)
        x = int((40 + vx * t) % (2 * (width - 70)))
        x = x if x < width - 70 else 2 * (width - 70) - x
        y = int((60 + vy * t) % (2 * (height - 60)))
        y = y if y < height - 60 else 2 * (height - 60) - y
        cv2.rectangle(img, (x, y), (x + 60, y + 45), colour, -1)
        # moving circle
        cx = int(width / 2 + (width / 3) * np.sin(cvx * t / 40.0))
        cv2.circle(img, (cx, height - 50), 22, (240, 240, 40), -1, lineType=cv2.LINE_AA)
        # thin rotating bar (fine, diagonal moving edges)
        ang = t * 0.12 + seed
        p1 = (int(110 + 45 * np.cos(ang)), int(120 + 45 * np.sin(ang)))
        p2 = (int(110 - 45 * np.cos(ang)), int(120 - 45 * np.sin(ang)))
        cv2.line(img, p1, p2, (20, 20, 20), 3, lineType=cv2.LINE_AA)
        frames.append(img)
    return frames


def write(frames, path: Path, fps: float = 30.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    # MJPG in AVI is near-lossless at high quality and widely supported by OpenCV
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise IOError("Could not open VideoWriter")
    for f in frames:
        writer.write(f)
    writer.release()
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(INPUT_DIR))
    ap.add_argument("--n_videos", type=int, default=1)
    ap.add_argument("--n_frames", type=int, default=48)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()
    for i in range(args.n_videos):
        p = write(make_frames(args.n_frames, args.width, args.height, seed=i),
                  Path(args.out_dir) / f"synthetic_test_{i:02d}.avi", args.fps)
        print("wrote", p)


if __name__ == "__main__":
    main()
