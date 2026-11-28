"""Comparison grids, error maps, zoomed crops and plots."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from .interlace_sim import to_gray
from .video_loader import to_uint8_bgr


def label(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    h = max(18, out.shape[0] // 14)
    cv2.rectangle(out, (0, 0), (out.shape[1], h + 6), (0, 0, 0), -1)
    cv2.putText(out, text, (4, h), cv2.FONT_HERSHEY_SIMPLEX, h / 28, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def error_map(pred: np.ndarray, gt: np.ndarray, gain: float = 5.0) -> np.ndarray:
    """Colour-coded |pred - gt| on luma (blue = small, red = large), BGR uint8."""
    err = np.abs(to_gray(np.clip(pred, 0, 1)) - to_gray(gt)) * gain
    err = np.clip(err * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(err, cv2.COLORMAP_JET)


def motion_crop_box(a: np.ndarray, b: np.ndarray, size: int) -> Tuple[int, int, int, int]:
    """Square crop centred on the strongest motion between two frames."""
    h, w = a.shape[:2]
    size = min(size, h, w)
    m = cv2.GaussianBlur(np.abs(to_gray(a) - to_gray(b)), (0, 0), 8)
    cy, cx = np.unravel_index(np.argmax(m), m.shape)
    y0 = int(np.clip(cy - size // 2, 0, h - size)); y0 -= y0 % 2
    x0 = int(np.clip(cx - size // 2, 0, w - size))
    return y0, x0, size, size


def crop_zoom(img: np.ndarray, box, zoom: int = 3) -> np.ndarray:
    y0, x0, ch, cw = box
    c = img[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(c, (cw * zoom, ch * zoom), interpolation=cv2.INTER_NEAREST)


def make_grid(tiles: Sequence[np.ndarray], cols: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = cv2.resize(t, (w, h))
    return grid


def comparison_figure(outputs: Dict[str, np.ndarray], gt: np.ndarray, interlaced: np.ndarray,
                      box, out_path: Path, zoom: int = 3) -> None:
    """Row 1: zoomed crops (interlaced input, each method, GT).
    Row 2: matching error maps."""
    crops = [label(crop_zoom(to_uint8_bgr(interlaced), box, zoom), "input (interlaced)")]
    errs = [label(crop_zoom(error_map(interlaced, gt), box, zoom), "error")]
    for name, img in outputs.items():
        crops.append(label(crop_zoom(to_uint8_bgr(np.clip(img, 0, 1)), box, zoom), name))
        errs.append(label(crop_zoom(error_map(img, gt), box, zoom), f"error {name}"))
    crops.append(label(crop_zoom(to_uint8_bgr(gt), box, zoom), "ground truth"))
    errs.append(np.zeros_like(errs[0]))
    grid = make_grid(crops + errs, cols=len(crops))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def side_by_side_video_frames(streams: Dict[str, List[np.ndarray]], max_cols: int = 4,
                              max_width: int = 1920) -> List[np.ndarray]:
    """Arrange several equally long frame lists in a labelled grid (BGR uint8).
    The grid is scaled so it is at most `max_width` pixels wide, keeping it within
    what common video codecs accept. Width and height are forced to be even."""
    names = list(streams)
    n = min(len(v) for v in streams.values())
    cols = min(max_cols, len(names))
    h0, w0 = streams[names[0]][0].shape[:2]
    scale = min(1.0, max_width / (cols * w0))
    tw, th = int(w0 * scale) // 2 * 2, int(h0 * scale) // 2 * 2
    out = []
    for i in range(n):
        tiles = [label(cv2.resize(to_uint8_bgr(np.clip(streams[k][i], 0, 1)), (tw, th),
                                  interpolation=cv2.INTER_AREA), k) for k in names]
        out.append(make_grid(tiles, cols))
    return out


# ------------------------------------------------------------------ plots
def plot_training_curves(log_csv: Path, out_png: Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(log_csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows], label="train total")
    ax[0].plot(ep, [float(r["train_l1"]) for r in rows], label="train L1")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(frameon=False)
    ax[1].plot(ep, [float(r["val_psnr_missing"]) for r in rows], color="C2")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val PSNR, missing rows (dB)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_method_bars(summary: Dict[str, Dict[str, float]], metrics: Sequence[str], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = list(summary)
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.4))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        vals = [summary[k].get(m, np.nan) for k in methods]
        ax.bar(range(len(methods)), vals, color="#4C78A8")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=8)
        ax.set_title(m, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        finite = [v for v in vals if np.isfinite(v)]
        if finite and m.startswith(("psnr", "ssim")):
            lo, hi = min(finite), max(finite)
            pad = (hi - lo) * 0.3 + 1e-3
            ax.set_ylim(lo - pad, hi + pad)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
