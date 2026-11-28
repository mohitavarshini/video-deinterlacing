"""PyTorch dataset that builds interlaced training samples on the fly.

Nothing interlaced is stored on disk for training: each sample is created
from the progressive ground-truth frames when it is requested, using exactly
the same `interlace()` function the evaluation uses.

Sample for a pair starting at frame t and a field parity p:
    cur      = interlace(F_t, F_{t+1})                       (3 ch)
    prev/nxt = interlace(F_{t-2}, F_{t-1}), interlace(F_{t+2}, F_{t+3})
               (temporal model only; replicated at sequence borders)
    known    = 1 on rows of parity p, 0 elsewhere              (1 ch)
    target   = F_t or F_{t+1}, whichever frame field p came from
    motion   = |gray(F_t) - gray(F_{t+1})|  (only used by the motion-weighted loss)
"""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .interlace_sim import field_parities, interlace, motion_map, neighbour_start_indices
from .video_loader import list_frames, load_frame

MODEL_INPUT_CHANNELS = {"single": 4, "temporal": 10}


@lru_cache(maxsize=96)
def _cached_frame(path: str) -> np.ndarray:
    return load_frame(path)


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    if img.ndim == 2:
        img = img[..., None]
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()


class DeinterlaceDataset(Dataset):
    def __init__(self, seq_dirs: Sequence[Path], mode: str = "single", field_order: str = "tff",
                 patch_size: int | None = 128, train: bool = True, samples_per_epoch: int | None = None,
                 max_samples: int | None = None, seed: int = 0):
        if mode not in MODEL_INPUT_CHANNELS:
            raise ValueError(f"mode must be one of {list(MODEL_INPUT_CHANNELS)}")
        if patch_size is not None and patch_size % 2:
            raise ValueError("patch_size must be even to preserve field parity")
        self.mode, self.field_order = mode, field_order
        self.patch_size, self.train = patch_size, train
        self.samples_per_epoch = samples_per_epoch
        self.p_early, self.p_late = field_parities(field_order)

        self.sequences: List[List[str]] = []
        for d in seq_dirs:
            files = [str(p) for p in list_frames(d)]
            if len(files) >= 2:
                self.sequences.append(files)
        if not self.sequences:
            raise RuntimeError("No usable sequences (need >= 2 frames each). Check your split files.")

        # every (sequence, start frame t, parity) combination
        self.index = [(s, t, p) for s, files in enumerate(self.sequences)
                      for t in range(len(files) - 1) for p in (0, 1)]
        if not train:
            rng = random.Random(seed)
            if max_samples is not None and len(self.index) > max_samples:
                self.index = sorted(rng.sample(self.index, max_samples))

    def __len__(self) -> int:
        if self.train and self.samples_per_epoch:
            return self.samples_per_epoch
        return len(self.index)

    # ---------------------------------------------------------------- helpers
    def _interlaced(self, files: List[str], t: int) -> np.ndarray:
        return interlace(_cached_frame(files[t]), _cached_frame(files[t + 1]), self.field_order)

    def _crop_box(self, h: int, w: int):
        ps = self.patch_size
        if ps is None:
            return 0, 0, h, w
        ph, pw = min(ps, h - h % 2), min(ps, w)
        if self.train:
            y0 = random.randrange(0, h - ph + 1)
            y0 -= y0 % 2                      # keep parity: crop must start on an even row
            x0 = random.randrange(0, w - pw + 1)
        else:
            y0 = (h - ph) // 2
            y0 -= y0 % 2
            x0 = (w - pw) // 2
        return y0, x0, ph, pw

    # ---------------------------------------------------------------- main
    def __getitem__(self, i: int) -> dict:
        if self.train and self.samples_per_epoch:
            s, t, parity = self.index[random.randrange(len(self.index))]
        else:
            s, t, parity = self.index[i]
        files = self.sequences[s]
        f_a, f_b = _cached_frame(files[t]), _cached_frame(files[t + 1])
        cur = interlace(f_a, f_b, self.field_order)
        target = f_a if parity == self.p_early else f_b
        motion = motion_map(f_a, f_b)

        stack = [cur]
        if self.mode == "temporal":
            prev_t, next_t = neighbour_start_indices(t, len(files))
            stack = [self._interlaced(files, prev_t), cur, self._interlaced(files, next_t)]

        h, w = cur.shape[:2]
        y0, x0, ph, pw = self._crop_box(h, w)
        sl = (slice(y0, y0 + ph), slice(x0, x0 + pw))
        stack = [x[sl] for x in stack]
        cur_c, target, motion = cur[sl], target[sl], motion[sl]

        flip = self.train and random.random() < 0.5
        if flip:  # horizontal flip only: a vertical flip would change field parity
            stack = [x[:, ::-1] for x in stack]
            cur_c, target, motion = cur_c[:, ::-1], target[:, ::-1], motion[:, ::-1]

        known = np.zeros((ph, pw), np.float32)
        known[parity::2] = 1.0              # y0 is even, so row parity is unchanged by the crop

        inp = np.concatenate(stack + [known[..., None]], axis=2)
        return {
            "input": _to_tensor(inp),
            "cur": _to_tensor(cur_c),
            "known": _to_tensor(known),
            "target": _to_tensor(target),
            "motion": _to_tensor(motion),
            "parity": parity,
        }


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)
