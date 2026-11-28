"""Turn downloaded data into sequence folders + leakage-free split files.

Sources
-------
vimeo   Vimeo-90K septuplet (already frames: sequences/00001/0001/im1..im7.png).
        Nothing is copied; split files point at the original folders.
          python scripts/prepare_dataset.py vimeo --root D:/data/vimeo_septuplet \
              --list sep_testlist.txt --max_sequences 3000
        (with --list sep_trainlist.txt you can use the official training list)

videos  Your own progressive videos (mp4/avi/...). Decoded to PNG clips in
        data/ground_truth/, cut at scene changes, split by source video.
          python scripts/prepare_dataset.py videos --input data/input --clip_len 32 --resize 640 360

frames  Any folder of frame folders (Vid4, REDS, DAVIS ...). Each sub-folder
        with images is one sequence. Usually written to its own split for a
        cross-dataset generalisation test:
          python scripts/prepare_dataset.py frames --root D:/data/Vid4/GT --as_split test_vid4

Ratios are of SOURCES (videos / Vimeo top-level folders), not frames.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src  # noqa: F401,E402
from config import GT_DIR, INPUT_DIR, SPLITS_DIR, ensure_dirs  # noqa: E402
from src.preprocessing import (frame_folder_groups, split_groups, summarize_sequences,  # noqa: E402
                               videos_to_sequences, vimeo_groups, write_split)


def finish(groups, args):
    if not groups:
        sys.exit("No sequences found - check the path.")
    if args.as_split:
        dirs = [d for g in groups.values() for d in g]
        p = write_split(args.as_split, dirs)
        print(f"Wrote {len(dirs)} sequences to {p}")
        print(json.dumps(summarize_sequences(dirs), indent=2))
        return
    train, val, test, manifest = split_groups(groups, args.val_ratio, args.test_ratio, args.seed)
    prefix = f"{args.prefix}_" if args.prefix else ""
    for name, dirs in (("train", train), ("val", val), ("test", test)):
        p = write_split(prefix + name, dirs)
        print(f"{name:5s}: {len(dirs):6d} sequences from {len(manifest[name + '_sources'])} sources -> {p}")
        if dirs:
            print("       ", summarize_sequences(dirs[:200]))
    overlap = set(manifest["train_sources"]) & (set(manifest["val_sources"]) | set(manifest["test_sources"]))
    assert not overlap, f"source leakage between splits: {overlap}"
    with open(SPLITS_DIR / f"{prefix}split_manifest.json", "w") as f:
        json.dump({**manifest, "source": args.source, "args": vars(args)}, f, indent=2, default=str)
    print("No source appears in more than one split (checked).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="source", required=True)

    def common(p):
        p.add_argument("--val_ratio", type=float, default=0.1)
        p.add_argument("--test_ratio", type=float, default=0.1)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--prefix", default="", help="prefix for split names, e.g. 'synthetic'")
        p.add_argument("--as_split", default=None, help="put EVERYTHING into one split with this name")

    v = sub.add_parser("vimeo")
    v.add_argument("--root", required=True)
    v.add_argument("--list", default=None, help="sep_trainlist.txt / sep_testlist.txt (relative to root ok)")
    v.add_argument("--max_sequences", type=int, default=None, help="subsample for CPU-sized experiments")
    common(v)

    vid = sub.add_parser("videos")
    vid.add_argument("--input", default=str(INPUT_DIR))
    vid.add_argument("--out", default=str(GT_DIR))
    vid.add_argument("--clip_len", type=int, default=32)
    vid.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W", "H"))
    vid.add_argument("--max_frames_per_video", type=int, default=None)
    common(vid)

    fr = sub.add_parser("frames")
    fr.add_argument("--root", required=True)
    fr.add_argument("--min_frames", type=int, default=6)
    common(fr)

    args = ap.parse_args()
    ensure_dirs()
    if args.source == "vimeo":
        root = Path(args.root)
        lst = None
        if args.list:
            lst = Path(args.list)
            if not lst.exists():
                lst = root / args.list
        groups = vimeo_groups(root, lst, args.max_sequences, args.seed)
    elif args.source == "videos":
        groups = videos_to_sequences(Path(args.input), Path(args.out), args.clip_len,
                                     tuple(args.resize) if args.resize else None, args.max_frames_per_video)
    else:
        groups = frame_folder_groups(Path(args.root), args.min_frames)
    finish(groups, args)


if __name__ == "__main__":
    main()
