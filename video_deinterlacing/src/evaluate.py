"""Phase 7 - evaluate baselines and trained models on the same held-out data.

Example
-------
python -m src.evaluate --split test \
    --methods weave bob linear ela \
    --checkpoint A_l1=models/checkpoints/single_l1_s42/best.pt \
    --checkpoint B_motion_edge=models/checkpoints/single_motion_edge0.1_s42/best.pt \
    --save_comparisons 5

Outputs (outputs/metrics/<out_name>/):
    per_sequence.csv   one row per (method, sequence), metrics averaged over frames
    summary.csv/json   mean and std over sequences per method
    summary.md         the same as a markdown table, ready for the report
and comparison grids in outputs/comparisons/<out_name>/, a bar chart in
outputs/plots/.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import src  # noqa: F401
from config import (COMPARISON_DIR, FIELD_ORDER, METRICS_DIR, MOTION_THRESHOLD, PLOTS_DIR,
                    RESTORED_DIR, SCENE_CUT_THRESHOLD)
from .baseline import BASELINES
from .inference import get_method
from .interlace_sim import interlace_sequence, motion_mask
from .metrics import frame_metrics, gt_flows, temporal_metrics
from .preprocessing import read_split
from .video_loader import load_sequence, write_video
from .visualization import comparison_figure, motion_crop_box, plot_method_bars, side_by_side_video_frames

KEY_METRICS = ["psnr", "psnr_missing", "ssim", "edge_err", "edge_err_moving", "edge_err_static",
               "psnr_moving", "warp_err", "temporal_gap"]


def evaluate(split: str, methods: list, checkpoints: dict, field_order: str, max_sequences: int | None,
             max_frames: int | None, save_comparisons: int, save_videos: int, out_name: str, device: str):
    seq_dirs = read_split(split)
    if max_sequences:
        seq_dirs = seq_dirs[:max_sequences]
    runners = {m: get_method(m) for m in methods}
    for name, ckpt in checkpoints.items():
        runners[name] = get_method("model", ckpt, device)

    out_dir = METRICS_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmp_dir = COMPARISON_DIR / out_name
    per_seq_rows = []

    for si, d in enumerate(seq_dirs):
        frames = load_sequence(d, max_frames)
        interlaced, samples, skipped = interlace_sequence(frames, field_order, SCENE_CUT_THRESHOLD)
        if not samples:
            print(f"  skip {d} (no usable frame pairs)")
            continue
        flows = gt_flows(frames)
        moving = {}
        for s in samples:
            key = (s.source_a, s.source_b)
            if key not in moving:
                moving[key] = motion_mask(frames[s.source_a], frames[s.source_b], MOTION_THRESHOLD)

        all_outputs = {}
        for name, run in runners.items():
            outs = run(interlaced, samples)
            all_outputs[name] = outs
            per_frame = [frame_metrics(o, frames[s.target_index], s.parity, moving[(s.source_a, s.source_b)])
                         for o, s in zip(outs, samples)]
            row = {"method": name, "sequence": str(d), "n_frames": len(samples)}
            for k in per_frame[0]:
                row[k] = float(np.nanmean([p[k] for p in per_frame])) if any(
                    np.isfinite(p[k]) for p in per_frame) else float("nan")
            row.update(temporal_metrics({s.target_index: o for o, s in zip(outs, samples)}, frames, flows))
            per_seq_rows.append(row)

        if si < save_comparisons:
            # the field sample with the most motion is the most informative one to show
            j = int(np.argmax([moving[(s.source_a, s.source_b)].mean() for s in samples]))
            s = samples[j]
            box = motion_crop_box(frames[s.source_a], frames[s.source_b], 96)
            comparison_figure({n: o[j] for n, o in all_outputs.items()}, frames[s.target_index],
                              interlaced[s.interlaced_index], box, cmp_dir / f"seq{si:03d}_frame{s.target_index:03d}.png")
        if si < save_videos:
            streams = {"interlaced": [interlaced[s.interlaced_index] for s in samples]}
            streams.update({n: o for n, o in all_outputs.items()})
            streams["ground truth"] = [frames[s.target_index] for s in samples]
            try:  # a demo video must never stop the evaluation
                write_video(side_by_side_video_frames(streams),
                            RESTORED_DIR / out_name / f"seq{si:03d}_side_by_side.mp4", 10)
            except Exception as e:
                try:
                    write_video(side_by_side_video_frames(streams),
                                RESTORED_DIR / out_name / f"seq{si:03d}_side_by_side.avi", 10)
                except Exception as e2:
                    print(f"  (could not write side-by-side video: {e}; {e2})")
        print(f"  [{si + 1}/{len(seq_dirs)}] {Path(d).name}: " + ", ".join(
            f"{r['method']}={r['psnr_missing']:.2f}dB" for r in per_seq_rows[-len(runners):]))

    if not per_seq_rows:
        raise RuntimeError("Nothing was evaluated")

    # ---- write per-sequence CSV
    cols = list(per_seq_rows[0].keys())
    for r in per_seq_rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(out_dir / "per_sequence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(per_seq_rows)

    # ---- summary over sequences
    by_method = defaultdict(list)
    for r in per_seq_rows:
        by_method[r["method"]].append(r)
    summary = {}
    for m, rows in by_method.items():
        summary[m] = {"sequences": len(rows)}
        for k in KEY_METRICS:
            vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
            vals = vals[np.isfinite(vals)]
            summary[m][k] = float(vals.mean()) if len(vals) else float("nan")
            summary[m][k + "_std"] = float(vals.std()) if len(vals) else float("nan")
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"split": split, "field_order": field_order, "methods": summary}, f, indent=2)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "sequences"] + KEY_METRICS)
        for m, s in summary.items():
            w.writerow([m, s["sequences"]] + [f"{s[k]:.4f}" for k in KEY_METRICS])
    lines = ["| method | " + " | ".join(KEY_METRICS) + " |", "|" + "---|" * (len(KEY_METRICS) + 1)]
    for m, s in summary.items():
        lines.append(f"| {m} | " + " | ".join(f"{s[k]:.4f}" for k in KEY_METRICS) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    plot_method_bars(summary, ["psnr_missing", "ssim", "edge_err_moving", "temporal_gap"],
                     PLOTS_DIR / f"methods_{out_name}.png")
    print("\n" + "\n".join(lines))
    print(f"\nSaved metrics to {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", nargs="*", default=list(BASELINES), help="baselines to include")
    ap.add_argument("--checkpoint", action="append", default=[], help="NAME=path/to/best.pt (repeatable)")
    ap.add_argument("--field_order", default=FIELD_ORDER)
    ap.add_argument("--max_sequences", type=int, default=None)
    ap.add_argument("--max_frames", type=int, default=None, help="frames per sequence (even number)")
    ap.add_argument("--save_comparisons", type=int, default=5)
    ap.add_argument("--save_videos", type=int, default=0)
    ap.add_argument("--out_name", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    ckpts = {}
    for c in args.checkpoint:
        name, _, path = c.partition("=")
        if not path:
            name, path = Path(c).parent.name, c
        ckpts[name] = path
    evaluate(args.split, args.methods, ckpts, args.field_order, args.max_sequences, args.max_frames,
             args.save_comparisons, args.save_videos, args.out_name or Path(args.split).stem, args.device)


if __name__ == "__main__":
    main()
