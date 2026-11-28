"""Dataset preparation: turning raw videos / downloaded datasets into
progressive frame sequences and leakage-free train/val/test splits.

A *sequence* is a folder of ordered progressive frames. Split files
(data/splits/<name>.txt) list one sequence folder per line. Splits are always
made by *source* (whole video, or Vimeo-90K top-level folder), never by
individual frame, so near-identical frames cannot appear in both train and test.
"""
from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from config import PROJECT_ROOT, SPLITS_DIR, IMAGE_EXTS, VIDEO_EXTS, SCENE_CUT_THRESHOLD
from .video_loader import iter_video_frames, make_even_size, read_video_metadata, list_frames


# ------------------------------------------------------------------ split files
def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def write_split(name: str, seq_dirs: Iterable[Path], splits_dir: Path = SPLITS_DIR) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = splits_dir / f"{name}.txt"
    with open(path, "w") as f:
        for d in seq_dirs:
            f.write(_rel(d) + "\n")
    return path


def read_split(name_or_path: str, splits_dir: Path = SPLITS_DIR) -> List[Path]:
    path = Path(name_or_path)
    if not path.suffix:
        path = splits_dir / f"{name_or_path}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}. Run scripts/prepare_dataset.py first.")
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        out.append(p if p.is_absolute() else PROJECT_ROOT / p)
    return out


def split_groups(groups: Dict[str, List[Path]], val_ratio: float, test_ratio: float,
                 seed: int = 0) -> Tuple[List[Path], List[Path], List[Path], dict]:
    """Assign whole groups (sources) to train / val / test."""
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    n = len(keys)
    n_test = int(round(n * test_ratio)) if test_ratio > 0 else 0
    n_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
    if test_ratio > 0 and n_test == 0 and n >= 3:
        n_test = 1
    if val_ratio > 0 and n_val == 0 and n - n_test >= 2:
        n_val = 1
    test_k, val_k, train_k = keys[:n_test], keys[n_test:n_test + n_val], keys[n_test + n_val:]
    pick = lambda ks: [d for k in sorted(ks) for d in groups[k]]
    manifest = {"seed": seed, "train_sources": sorted(train_k), "val_sources": sorted(val_k),
                "test_sources": sorted(test_k)}
    return pick(train_k), pick(val_k), pick(test_k), manifest


# ------------------------------------------------------------------ raw videos -> sequences
def videos_to_sequences(video_dir: Path, out_root: Path, clip_len: int = 32,
                        resize: Tuple[int, int] | None = None, max_frames_per_video: int | None = None,
                        scene_cut_threshold: float = SCENE_CUT_THRESHOLD, min_clip_len: int = 6
                        ) -> Dict[str, List[Path]]:
    """Decode every video in `video_dir` into clips of at most `clip_len`
    frames, cutting at scene changes. Returns {video_stem: [clip dirs]}."""
    video_dir, out_root = Path(video_dir), Path(out_root)
    videos = sorted(p for p in video_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise FileNotFoundError(f"No videos with extensions {VIDEO_EXTS} in {video_dir}")
    groups: Dict[str, List[Path]] = OrderedDict()
    for vid in videos:
        meta = read_video_metadata(vid, count_decoded=False)
        stem = vid.stem.replace(" ", "_")
        clips, cur, prev, n = [], [], None, 0
        for frame in iter_video_frames(vid):
            if max_frames_per_video is not None and n >= max_frames_per_video:
                break
            n += 1
            frame = make_even_size(frame, resize)
            f32 = frame.astype(np.float32) / 255.0
            cut = prev is not None and np.mean(np.abs(f32 - prev)) > scene_cut_threshold
            if cut or len(cur) >= clip_len:
                clips.append(cur)
                cur = []
            cur.append(frame)
            prev = f32
        if cur:
            clips.append(cur)
        dirs = []
        for ci, clip in enumerate(c for c in clips if len(c) >= min_clip_len):
            d = out_root / stem / f"clip_{ci:04d}"
            d.mkdir(parents=True, exist_ok=True)
            for fi, fr in enumerate(clip, start=1):
                cv2.imwrite(str(d / f"frame_{fi:06d}.png"), fr)
            with open(d / "metadata.json", "w") as f:
                json.dump({"source_video": str(vid), "clip_index": ci, "n_frames": len(clip),
                           "source_fps": meta["fps"], "source_size": [meta["width"], meta["height"]]}, f, indent=2)
            dirs.append(d)
        print(f"  {vid.name}: {n} frames -> {len(dirs)} clips")
        if dirs:
            groups[stem] = dirs
    return groups


# ------------------------------------------------------------------ Vimeo-90K septuplet
def vimeo_groups(root: Path, list_file: Path | None = None, max_sequences: int | None = None,
                 seed: int = 0) -> Dict[str, List[Path]]:
    """Vimeo-90K septuplet layout: <root>/sequences/00001/0001/im1.png ... im7.png
    with list files sep_trainlist.txt / sep_testlist.txt containing "00001/0001".
    Sequences are grouped by their top-level folder (00001) so that related
    clips stay in the same split."""
    root = Path(root)
    seq_root = root / "sequences" if (root / "sequences").is_dir() else root
    if list_file is not None:
        ids = [l.strip() for l in Path(list_file).read_text().splitlines() if l.strip()]
    else:
        ids = sorted(f"{a.name}/{b.name}" for a in seq_root.iterdir() if a.is_dir()
                     for b in a.iterdir() if b.is_dir())
    ids = [i for i in ids if (seq_root / i).is_dir()]
    if max_sequences is not None and len(ids) > max_sequences:
        # subsample whole top-level folders first, to keep grouping meaningful
        rng = random.Random(seed)
        tops = sorted({i.split("/")[0] for i in ids})
        rng.shuffle(tops)
        chosen, keep = set(), []
        for t in tops:
            members = [i for i in ids if i.split("/")[0] == t]
            if len(keep) + len(members) > max_sequences and keep:
                break
            chosen.add(t)
            keep.extend(members)
        ids = keep
    groups: Dict[str, List[Path]] = OrderedDict()
    for i in sorted(ids):
        groups.setdefault(i.split("/")[0], []).append(seq_root / i)
    return groups


# ------------------------------------------------------------------ generic frame folders (Vid4, REDS, DAVIS ...)
def frame_folder_groups(root: Path, min_frames: int = 6) -> Dict[str, List[Path]]:
    """Every folder (at any depth) that directly contains >= min_frames images is
    one sequence; each sequence is its own group."""
    root = Path(root)
    groups: Dict[str, List[Path]] = OrderedDict()
    for d in sorted([root] + [p for p in root.rglob("*") if p.is_dir()]):
        try:
            n = sum(1 for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        except PermissionError:
            continue
        if n >= min_frames:
            groups[_rel(d).replace("/", "__")] = [d]
    return groups


def summarize_sequences(seq_dirs: Sequence[Path]) -> dict:
    n_frames, sizes = [], set()
    for d in seq_dirs:
        files = list_frames(d)
        n_frames.append(len(files))
        if files:
            img = cv2.imread(str(files[0]))
            if img is not None:
                sizes.add(f"{img.shape[1]}x{img.shape[0]}")
    return {"sequences": len(seq_dirs), "frames": int(sum(n_frames)),
            "min_frames": int(min(n_frames)) if n_frames else 0, "sizes": sorted(sizes)}
