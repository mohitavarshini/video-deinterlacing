"""Phase 2 - controlled interlacing simulation with an unambiguous target.

Field-based formulation (decided up front, used everywhere in the project)
--------------------------------------------------------------------------
Given progressive frames F_0, F_1, F_2, ... we build interlaced frames from
non-overlapping pairs, exactly like a real interlaced stream:

    I_k = interlace(F_{2k}, F_{2k+1})

With top-field-first ("tff") order:
    even rows of I_k  <- F_{2k}     (top field,    captured at time 2k)
    odd  rows of I_k  <- F_{2k+1}   (bottom field, captured at time 2k+1)

Each interlaced frame therefore holds TWO fields and yields TWO training
samples / output frames:

    sample (I_k, parity=0): known rows = even rows,  target = F_{2k}
    sample (I_k, parity=1): known rows = odd rows,   target = F_{2k+1}

"parity" always means "which rows are KNOWN (kept exactly)": 0 = even, 1 = odd.
The model only has to invent the missing rows, the known rows are copied
through, and the output frame rate is doubled (one output per field). This
removes the "which frame is the ground truth?" ambiguity.

For bottom-field-first ("bff") the row sources swap: odd rows come from
F_{2k} (parity 1 -> target F_{2k}) and even rows from F_{2k+1}.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Sequence, Tuple

import numpy as np


# ------------------------------------------------------------------ core ops
def interlace(frame_a: np.ndarray, frame_b: np.ndarray, field_order: str = "tff") -> np.ndarray:
    """Weave two progressive frames into one interlaced frame.

    tff: even rows from frame_a (earlier), odd rows from frame_b (later).
    bff: odd rows from frame_a (earlier), even rows from frame_b (later).
    """
    if frame_a.shape != frame_b.shape:
        raise ValueError(f"Frame shapes differ: {frame_a.shape} vs {frame_b.shape}")
    if frame_a.shape[0] % 2:
        raise ValueError("Frame height must be even")
    out = np.empty_like(frame_a)
    if field_order == "tff":
        out[0::2] = frame_a[0::2]
        out[1::2] = frame_b[1::2]
    elif field_order == "bff":
        out[1::2] = frame_a[1::2]
        out[0::2] = frame_b[0::2]
    else:
        raise ValueError(f"Unknown field order: {field_order}")
    return out


def field_parities(field_order: str = "tff") -> Tuple[int, int]:
    """Parity (known rows) of the (earlier field, later field)."""
    if field_order == "tff":
        return 0, 1
    if field_order == "bff":
        return 1, 0
    raise ValueError(f"Unknown field order: {field_order}")


def known_row_mask(height: int, parity: int) -> np.ndarray:
    """Boolean vector of length H: True where the row is known for this parity."""
    rows = np.arange(height)
    return (rows % 2) == parity


def missing_row_mask(height: int, parity: int) -> np.ndarray:
    return ~known_row_mask(height, parity)


def extract_field(frame: np.ndarray, parity: int) -> np.ndarray:
    """Return the half-height field (rows parity, parity+2, ...)."""
    return frame[parity::2]


# ------------------------------------------------------------------ scene cuts / motion
def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def is_scene_cut(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
    return mean_abs_diff(a, b) > threshold


def to_gray(frame: np.ndarray) -> np.ndarray:
    """RGB float -> luma (BT.601)."""
    if frame.ndim == 2:
        return frame
    return (0.299 * frame[..., 0] + 0.587 * frame[..., 1] + 0.114 * frame[..., 2]).astype(np.float32)


def motion_map(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Per-pixel motion strength in [0, 1] = |gray(a) - gray(b)|."""
    return np.abs(to_gray(frame_a) - to_gray(frame_b)).astype(np.float32)


def motion_mask(frame_a: np.ndarray, frame_b: np.ndarray, threshold: float, dilate: int = 3) -> np.ndarray:
    """Binary mask of moving pixels, dilated so it covers both edge positions."""
    import cv2
    m = (motion_map(frame_a, frame_b) > threshold).astype(np.uint8)
    if dilate > 0:
        k = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
        m = cv2.dilate(m, k)
    return m.astype(bool)


# ------------------------------------------------------------------ sequences
@dataclass
class FieldSample:
    """One field of one interlaced frame = one output frame."""
    interlaced_index: int    # k
    parity: int              # which rows are known (0 even, 1 odd)
    target_index: int        # index of the progressive ground-truth frame
    source_a: int            # earlier source frame of I_k
    source_b: int            # later source frame of I_k

    def to_dict(self) -> dict:
        return asdict(self)


def interlace_sequence(frames: Sequence[np.ndarray], field_order: str = "tff",
                       scene_cut_threshold: float | None = None
                       ) -> Tuple[List[np.ndarray], List[FieldSample], List[int]]:
    """Build I_k = interlace(F_2k, F_2k+1) for a whole sequence.

    Returns (interlaced_frames, field_samples, skipped_k). Pairs straddling a
    scene cut are skipped (their k is reported in skipped_k, and they get no
    interlaced frame). Field samples are ordered in display order, so the
    targets run F_0, F_1, F_2, ... (frame-rate doubling).
    """
    p_early, p_late = field_parities(field_order)
    interlaced, samples, skipped = [], [], []
    n_pairs = len(frames) // 2
    for k in range(n_pairs):
        a, b = 2 * k, 2 * k + 1
        if scene_cut_threshold is not None and is_scene_cut(frames[a], frames[b], scene_cut_threshold):
            skipped.append(k)
            continue
        idx = len(interlaced)
        interlaced.append(interlace(frames[a], frames[b], field_order))
        samples.append(FieldSample(idx, p_early, a, a, b))
        samples.append(FieldSample(idx, p_late, b, a, b))
    return interlaced, samples, skipped


def interlace_pair_at(frames: Sequence[np.ndarray], t: int, field_order: str = "tff") -> np.ndarray:
    """Interlaced frame built from (F_t, F_t+1). Used by the training dataset,
    which may start a pair at any t (a free data augmentation)."""
    return interlace(frames[t], frames[t + 1], field_order)


def neighbour_start_indices(t: int, n_frames: int) -> Tuple[int, int]:
    """Start indices of the previous / next interlaced frames for a pair starting
    at t (pairs are 2 frames long). Out-of-range neighbours are replaced by t
    (replicate padding) so sequence boundaries are handled consistently."""
    prev_t = t - 2 if t - 2 >= 0 else t
    next_t = t + 2 if t + 3 <= n_frames - 1 else t
    return prev_t, next_t


def combing_score(frame: np.ndarray) -> float:
    """Simple combing measure: mean |row_y - (row_{y-1}+row_{y+1})/2|.
    Large values indicate inter-field disagreement (comb artefacts)."""
    g = to_gray(frame)
    mid = g[1:-1]
    avg = 0.5 * (g[:-2] + g[2:])
    return float(np.mean(np.abs(mid - avg)))
