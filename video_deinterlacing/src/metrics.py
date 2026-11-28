"""Phase 7 - evaluation metrics.

All metrics are computed on lossless float frames in [0, 1] (never on
re-encoded video).

Per output frame
    psnr           full-frame PSNR (dB)
    psnr_missing   PSNR on the reconstructed (missing) rows only. Full-frame
                   PSNR is inflated because half the rows are copied exactly,
                   so this is the more honest number.
    ssim           full-frame SSIM (skimage, colour)
    edge_err       mean |Sobel(pred) - Sobel(gt)| on luma (lower is better)
    edge_err_moving / edge_err_static
                   the same, restricted to moving / static pixels. The moving
                   number is the key metric for this project's hypothesis.
    psnr_moving    PSNR on moving pixels of the missing rows

Per sequence (temporal)
    warp_err       mean |O_j - warp(O_{j+1})| using optical flow computed on the
                   ground truth (same flow for every method, occlusions masked)
    warp_err_gt    the same quantity for the ground truth itself
    temporal_gap   warp_err - warp_err_gt  (closer to 0 = more temporally
                   consistent; positive values indicate added flicker)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .interlace_sim import missing_row_mask, to_gray


# ------------------------------------------------------------------ pixel metrics
def psnr(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None, max_val: float = 1.0) -> float:
    diff = (pred.astype(np.float64) - gt.astype(np.float64)) ** 2
    if mask is not None:
        if mask.ndim == 2 and diff.ndim == 3:
            mask = mask[..., None].repeat(diff.shape[2], axis=2)
        if mask.sum() == 0:
            return float("nan")
        mse = diff[mask].mean()
    else:
        mse = diff.mean()
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(max_val ** 2 / mse))


def ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = np.clip(pred, 0, 1).astype(np.float32)
    gt = gt.astype(np.float32)
    min_side = min(pred.shape[0], pred.shape[1])
    win = 7 if min_side >= 7 else (min_side if min_side % 2 else min_side - 1)
    return float(structural_similarity(pred, gt, channel_axis=-1 if pred.ndim == 3 else None,
                                       data_range=1.0, win_size=win))


def sobel_xy(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    g = to_gray(frame).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    return gx, gy


def edge_error(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    pgx, pgy = sobel_xy(np.clip(pred, 0, 1))
    ggx, ggy = sobel_xy(gt)
    err = np.abs(pgx - ggx) + np.abs(pgy - ggy)
    if mask is not None:
        if mask.sum() == 0:
            return float("nan")
        return float(err[mask].mean())
    return float(err.mean())


def frame_metrics(pred: np.ndarray, gt: np.ndarray, parity: int,
                  moving: Optional[np.ndarray] = None) -> Dict[str, float]:
    """All per-frame metrics for one reconstructed field."""
    pred = np.clip(pred, 0, 1)
    h = gt.shape[0]
    rows_missing = missing_row_mask(h, parity)
    miss2d = np.repeat(rows_missing[:, None], gt.shape[1], axis=1)
    out = {
        "psnr": psnr(pred, gt),
        "psnr_missing": psnr(pred, gt, miss2d),
        "ssim": ssim(pred, gt),
        "edge_err": edge_error(pred, gt),
    }
    if moving is not None:
        out["moving_fraction"] = float(moving.mean())
        out["edge_err_moving"] = edge_error(pred, gt, moving)
        out["edge_err_static"] = edge_error(pred, gt, ~moving)
        out["psnr_moving"] = psnr(pred, gt, moving & miss2d)
    return out


# ------------------------------------------------------------------ temporal metrics
def _flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ga = np.clip(to_gray(a) * 255, 0, 255).astype(np.uint8)
    gb = np.clip(to_gray(b) * 255, 0, 255).astype(np.uint8)
    return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 15, 3, 5, 1.2, 0)


def _warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1],
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def gt_flows(gt_frames: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Forward flow j->j+1 on the ground truth plus a validity mask from a
    forward-backward consistency check (excludes occlusions / bad flow)."""
    out = []
    h, w = gt_frames[0].shape[:2]
    for j in range(len(gt_frames) - 1):
        fwd = _flow(gt_frames[j], gt_frames[j + 1])
        bwd = _flow(gt_frames[j + 1], gt_frames[j])
        bwd_w = _warp(bwd, fwd)
        s = fwd + bwd_w
        valid = (s ** 2).sum(-1) < 0.01 * ((fwd ** 2).sum(-1) + (bwd_w ** 2).sum(-1)) + 0.5
        # pixels whose flow leaves the image are invalid too
        gx, gy = np.meshgrid(np.arange(w), np.arange(h))
        tx, ty = gx + fwd[..., 0], gy + fwd[..., 1]
        valid &= (tx >= 0) & (tx <= w - 1) & (ty >= 0) & (ty <= h - 1)
        out.append((fwd, valid))
    return out


def warp_error(frames: Sequence[np.ndarray], flows: Sequence[Tuple[np.ndarray, np.ndarray]],
               pairs: Sequence[int]) -> float:
    """Mean over j in `pairs` of |O_j - warp(O_{j+1}, flow_j)| on valid pixels."""
    errs = []
    for j in pairs:
        fwd, valid = flows[j]
        if valid.sum() == 0:
            continue
        warped = _warp(np.clip(frames[j + 1], 0, 1), fwd)
        diff = np.abs(np.clip(frames[j], 0, 1) - warped).mean(-1)
        errs.append(float(diff[valid].mean()))
    return float(np.mean(errs)) if errs else float("nan")


def temporal_metrics(outputs_by_target: Dict[int, np.ndarray], gt_frames: Sequence[np.ndarray],
                     flows: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, float]:
    """`outputs_by_target` maps ground-truth frame index -> reconstructed frame.
    Only consecutive indices that both have an output are compared."""
    pairs = [j for j in range(len(gt_frames) - 1) if j in outputs_by_target and j + 1 in outputs_by_target]
    if not pairs:
        return {"warp_err": float("nan"), "warp_err_gt": float("nan"), "temporal_gap": float("nan")}
    seq = {j: outputs_by_target[j] for j in outputs_by_target}
    dense_out = [seq.get(j, gt_frames[j]) for j in range(len(gt_frames))]
    e_out = warp_error(dense_out, flows, pairs)
    e_gt = warp_error(gt_frames, flows, pairs)
    return {"warp_err": e_out, "warp_err_gt": e_gt, "temporal_gap": e_out - e_gt}
