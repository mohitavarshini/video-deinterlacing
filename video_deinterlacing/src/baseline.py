"""Phase 3 - conventional (non-learned) deinterlacing baselines.

Every method takes ONE interlaced frame and the parity of the field to
reconstruct, keeps the known rows exactly, and fills the missing rows.

    weave  - leave the other field's rows in place (shows the comb artefact)
    bob    - line doubling: copy the known row above
    linear - average of the known rows above and below
    ela    - edge-based line averaging: interpolate along the best of three
             directions (-45 deg, vertical, +45 deg), chosen per pixel by the
             smallest luma difference. A classic edge-directed method and the
             most relevant hand-crafted competitor to an edge-aware CNN.
    motion_adaptive - weave where the two fields agree (static), ELA where they
             disagree (motion). This is how classical TV deinterlacers work and
             it is the strongest non-learned baseline here: on mostly static
             content it beats every purely spatial method.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

from .interlace_sim import FieldSample, known_row_mask, to_gray


def _neighbour_rows(height: int, parity: int):
    """For each missing row y, indices of the known rows above and below
    (reflected at the image border, so they are always known rows)."""
    missing = np.where(~known_row_mask(height, parity))[0]
    above = missing - 1
    below = missing + 1
    above = np.where(above < 0, below, above)
    below = np.where(below >= height, above, below)
    return missing, above, below


def weave(frame: np.ndarray, parity: int) -> np.ndarray:
    return frame.copy()


def bob(frame: np.ndarray, parity: int) -> np.ndarray:
    out = frame.copy()
    missing, above, _ = _neighbour_rows(frame.shape[0], parity)
    out[missing] = frame[above]
    return out


def linear(frame: np.ndarray, parity: int) -> np.ndarray:
    out = frame.copy()
    missing, above, below = _neighbour_rows(frame.shape[0], parity)
    out[missing] = 0.5 * (frame[above] + frame[below])
    return out


def ela(frame: np.ndarray, parity: int) -> np.ndarray:
    out = frame.copy()
    missing, above, below = _neighbour_rows(frame.shape[0], parity)
    A = frame[above]                      # (M, W, C)
    B = frame[below]
    Ag, Bg = to_gray(A), to_gray(B)        # (M, W)

    def shift(x, d):                       # x[:, j + d] with edge replication
        if d == 0:
            return x
        pad = [(0, 0), (1, 1)] + [(0, 0)] * (x.ndim - 2)
        xp = np.pad(x, pad, mode="edge")
        return xp[:, 1 + d: 1 + d + x.shape[1]]

    diffs, cands = [], []
    # vertical first so ties prefer the vertical direction
    for d in (0, -1, 1):
        diffs.append(np.abs(shift(Ag, d) - shift(Bg, -d)))
        cands.append(0.5 * (shift(A, d) + shift(B, -d)))
    diffs = np.stack(diffs, 0)            # (3, M, W)
    cands = np.stack(cands, 0)            # (3, M, W, C)
    best = np.argmin(diffs, axis=0)       # (M, W)
    m_idx, w_idx = np.indices(best.shape)
    out[missing] = cands[best, m_idx, w_idx]
    return out


def comb_map(frame: np.ndarray, parity: int, threshold: float = 0.03) -> np.ndarray:
    """Classic comb detector. A pixel of the other field is "combed" when it is
    brighter (or darker) than BOTH known rows around it by more than the
    threshold: (above - mid) * (below - mid) > threshold^2. A static
    horizontal edge has the middle row between its neighbours and is not
    flagged. Returns a boolean (H, W) mask, True on combed missing-row pixels."""
    h = frame.shape[0]
    g = to_gray(frame)
    missing, above, below = _neighbour_rows(h, parity)
    comb = np.zeros(g.shape, bool)
    comb[missing] = (g[above] - g[missing]) * (g[below] - g[missing]) > threshold ** 2
    return comb


def motion_adaptive(frame: np.ndarray, parity: int, threshold: float = 0.03) -> np.ndarray:
    """Classic motion-adaptive deinterlacing: keep the other field (weave)
    where there is no combing (static content) and use ELA where combing is
    detected (motion). Uses no ground truth."""
    import cv2
    comb = comb_map(frame, parity, threshold).astype(np.uint8)
    comb = cv2.dilate(comb, np.ones((5, 7), np.uint8)).astype(bool)   # cover whole moving edges
    return np.where(comb[..., None], ela(frame, parity), frame).astype(frame.dtype)


BASELINES: Dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "weave": weave,
    "bob": bob,
    "linear": linear,
    "ela": ela,
    "motion_adaptive": motion_adaptive,
}


def run_baseline_sequence(method: str, interlaced: Sequence[np.ndarray],
                          samples: Sequence[FieldSample]) -> List[np.ndarray]:
    """Apply a baseline to every field sample; output order matches `samples`."""
    fn = BASELINES[method]
    return [fn(interlaced[s.interlaced_index], s.parity) for s in samples]
