"""Phase 4 / 5 - training.

Examples
--------
# Model A (baseline, L1 only)
python -m src.train --model single --loss l1

# Model B (proposed, motion-weighted edge loss)
python -m src.train --model single --loss motion_edge --lambda_edge 0.1

# Plain edge loss (ablation) and the temporal variant
python -m src.train --model single --loss edge --lambda_edge 0.1
python -m src.train --model temporal --loss motion_edge

Every flag defaults to config.TrainConfig, so A and B differ ONLY in --loss.
Run each configuration with 2-3 seeds (--seed) before claiming a difference.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import src  # noqa: F401  (puts project root on sys.path)
from config import CHECKPOINT_DIR, PLOTS_DIR, TrainConfig, ensure_dirs
from .dataset import DeinterlaceDataset, worker_init_fn
from .losses import DeinterlaceLoss, sobel
from .model import build_model, count_parameters
from .preprocessing import read_split


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def batch_to(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def validate(model, loader, device) -> dict:
    model.eval()
    psnrs, edges = [], []
    for b in loader:
        b = batch_to(b, device)
        pred = model(b["input"], b["cur"], b["known"]).clamp(0, 1)
        miss = (1.0 - b["known"]).expand_as(pred)
        mse = (((pred - b["target"]) ** 2) * miss).flatten(1).sum(1) / miss.flatten(1).sum(1).clamp_min(1)
        psnrs.extend((10 * torch.log10(1.0 / mse.clamp_min(1e-10))).tolist())
        pgx, pgy = sobel(pred)
        tgx, tgy = sobel(b["target"])
        edges.extend(((pgx - tgx).abs() + (pgy - tgy).abs()).flatten(1).mean(1).tolist())
    model.train()
    return {"val_psnr_missing": float(np.mean(psnrs)), "val_edge_err": float(np.mean(edges))}


def train(cfg: TrainConfig, train_split: str = "train", val_split: str = "val",
          max_train_sequences: int | None = None, resume: bool = False) -> Path:
    ensure_dirs()
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    run = cfg.resolved_run_name()
    run_dir = CHECKPOINT_DIR / run
    run_dir.mkdir(parents=True, exist_ok=True)

    train_dirs = read_split(train_split)
    if max_train_sequences:
        train_dirs = train_dirs[:max_train_sequences]
    val_dirs = read_split(val_split)

    train_ds = DeinterlaceDataset(train_dirs, cfg.model, cfg.field_order, cfg.patch_size, train=True,
                                  samples_per_epoch=cfg.samples_per_epoch, seed=cfg.seed)
    val_ds = DeinterlaceDataset(val_dirs, cfg.model, cfg.field_order, cfg.val_crop, train=False,
                                max_samples=cfg.val_samples, seed=cfg.seed)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                          drop_last=True, pin_memory=pin, worker_init_fn=worker_init_fn,
                          persistent_workers=cfg.num_workers > 0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False,  # batch 1: sequences may differ in size
                        num_workers=cfg.num_workers, pin_memory=pin)

    model = build_model(cfg.model, cfg.features, cfg.n_blocks).to(device)
    criterion = DeinterlaceLoss(cfg.loss, cfg.lambda_edge, cfg.motion_beta)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, len(train_dl))
    total_steps = cfg.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)) * 0.98 + 0.02)

    print(f"[{run}] device={device} params={count_parameters(model):,} "
          f"train_seqs={len(train_ds.sequences)} val_samples={len(val_ds)} steps/epoch={steps_per_epoch}")
    with open(run_dir / "config.json", "w") as f:
        json.dump({**cfg.to_dict(), "train_split": train_split, "val_split": val_split,
                   "train_sequences": len(train_ds.sequences)}, f, indent=2)

    log_path = run_dir / "log.csv"
    best, start_epoch = -1.0, 1
    last_path = run_dir / "last.pt"
    if resume and last_path.exists():
        ck = torch.load(str(last_path), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        if "opt_state" in ck:
            opt.load_state_dict(ck["opt_state"])
        start_epoch = ck["epoch"] + 1
        for _ in range(ck["epoch"] * steps_per_epoch):   # put the LR schedule back where it was
            sched.step()
        if "sched_state" in ck:
            sched.load_state_dict(ck["sched_state"])
        best = ck.get("best", ck.get("val", {}).get("val_psnr_missing", -1.0))
        bp = run_dir / "best.pt"
        if bp.exists():
            best = max(best, torch.load(str(bp), map_location="cpu", weights_only=False)["val"]["val_psnr_missing"])
        # keep only log rows of completed epochs
        if log_path.exists():
            with open(log_path) as f:
                rows = list(csv.reader(f))
            rows = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) < start_epoch]
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerows(rows)
        random.seed(cfg.seed + start_epoch); np.random.seed(cfg.seed + start_epoch); torch.manual_seed(cfg.seed + start_epoch)
        print(f"  resumed from epoch {ck['epoch']} (best so far {best:.2f} dB)")
        if start_epoch > cfg.epochs:
            print(f"[{run}] already finished all {cfg.epochs} epochs.")
            return run_dir / "best.pt"
    else:
        if resume:
            print("  --resume given but no last.pt found: starting from scratch")
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_l1", "train_edge", "val_psnr_missing",
                                    "val_edge_err", "lr", "seconds"])
        base = validate(model, val_dl, device)     # epoch 0 = linear interpolation (tail is zero-initialised)
        print(f"  epoch 0 (linear init): val PSNR(missing)={base['val_psnr_missing']:.2f} dB")
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        sums, n = {"total": 0.0, "l1": 0.0, "edge": 0.0}, 0
        for b in train_dl:
            b = batch_to(b, device)
            pred = model(b["input"], b["cur"], b["known"])
            loss, parts = criterion(pred, b["target"], b["known"], b["motion"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k in sums:
                if k in parts:
                    sums[k] += float(parts[k])
            n += 1
        v = validate(model, val_dl, device)
        dt = time.time() - t0
        row = [epoch, sums["total"] / n, sums["l1"] / n, sums["edge"] / n if cfg.loss != "l1" else "",
               v["val_psnr_missing"], v["val_edge_err"], sched.get_last_lr()[0], round(dt, 1)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"  epoch {epoch:3d}/{cfg.epochs} loss={row[1]:.4f} val PSNR(missing)={v['val_psnr_missing']:.2f} dB "
              f"edge={v['val_edge_err']:.4f} ({dt:.0f}s)")
        is_best = v["val_psnr_missing"] > best
        if is_best:
            best = v["val_psnr_missing"]
        state = {"model_state": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch, "val": v}
        if is_best:
            torch.save(state, run_dir / "best.pt")
        full = {**state, "opt_state": opt.state_dict(), "sched_state": sched.state_dict(), "best": best}
        tmp = run_dir / "last.pt.tmp"       # write then rename, so a power cut cannot corrupt last.pt
        torch.save(full, tmp)
        os.replace(tmp, last_path)

    try:
        from .visualization import plot_training_curves
        plot_training_curves(log_path, PLOTS_DIR / f"curves_{run}.png", title=run)
    except Exception as e:  # plotting must never break training
        print(f"  (could not plot curves: {e})")
    print(f"[{run}] done. best val PSNR(missing)={best:.2f} dB -> {run_dir / 'best.pt'}")
    return run_dir / "best.pt"


def parse_args() -> tuple[TrainConfig, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        val = getattr(defaults, f.name)
        ap.add_argument(f"--{f.name}", type=type(val) if val != "" else str, default=val)
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--val_split", default="val")
    ap.add_argument("--max_train_sequences", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny fast run to check the pipeline")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run with the same --run_name from its last finished epoch")
    args = ap.parse_args()
    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    if args.smoke:
        cfg.epochs, cfg.samples_per_epoch, cfg.val_samples = 2, 64, 16
        cfg.batch_size, cfg.patch_size, cfg.features, cfg.n_blocks = 8, 64, 16, 2
        cfg.num_workers = 0
        cfg.run_name = cfg.run_name or f"smoke_{cfg.model}_{cfg.loss}"
    return cfg, args


if __name__ == "__main__":
    cfg, args = parse_args()
    train(cfg, args.train_split, args.val_split, args.max_train_sequences, args.resume)
