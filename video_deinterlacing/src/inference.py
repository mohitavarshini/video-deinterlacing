"""Phase 8 - run a deinterlacer on a video or frame folder and rebuild the video.

Two modes
---------
simulate  The input is PROGRESSIVE (a normal video or frame folder). It is
          interlaced with the project's simulator, deinterlaced, and saved
          together with the interlaced input and the ground truth, so you can
          compare against the truth. Output frame j corresponds to GT frame j.

real      The input is a genuinely INTERLACED video (e.g. an old DV/TV
          capture, each decoded frame = one interlaced frame I_k). Every input
          frame produces two output frames, so the output has double frame
          rate. There is no ground truth, so only visual inspection is possible.

Examples
--------
python -m src.inference --input data/input/clip.mp4 --method ela
python -m src.inference --input data/input/clip.mp4 --checkpoint models/checkpoints/single_l1_s42/best.pt
python -m src.inference --input old_tv.avi --mode real --field_order tff --checkpoint .../best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence

import numpy as np

import src  # noqa: F401
from config import RESTORED_DIR, VIDEO_EXTS, FIELD_ORDER, SCENE_CUT_THRESHOLD
from .baseline import BASELINES, run_baseline_sequence
from .interlace_sim import FieldSample, field_parities, interlace_sequence
from .video_loader import (iter_video_frames, load_sequence, make_even_size, read_video_metadata,
                           save_sequence, write_video)


# ------------------------------------------------------------------ model wrapper
class ModelDeinterlacer:
    """Callable that applies a trained checkpoint to a whole interlaced sequence."""

    def __init__(self, checkpoint: str | Path, device: str = "auto", tile: int = 512, overlap: int = 32):
        import torch
        from .model import build_model
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        state = torch.load(str(checkpoint), map_location=self.device, weights_only=False)
        cfg = state["config"]
        self.mode = cfg["model"]
        self.field_order = cfg.get("field_order", "tff")
        self.model = build_model(self.mode, cfg["features"], cfg["n_blocks"]).to(self.device).eval()
        self.model.load_state_dict(state["model_state"])
        self.tile, self.overlap = tile - tile % 2, overlap - overlap % 2
        self.name = Path(checkpoint).parent.name

    def _run(self, inp: np.ndarray, cur: np.ndarray, known: np.ndarray) -> np.ndarray:
        t = self.torch
        to_t = lambda a: t.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None].float().to(self.device)
        with t.no_grad():
            out = self.model(to_t(inp), to_t(cur), to_t(known))
        return out[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)

    def _run_tiled(self, inp, cur, known):
        h, w = cur.shape[:2]
        if h <= self.tile and w <= self.tile:
            return self._run(inp, cur, known)
        out = np.zeros_like(cur)
        weight = np.zeros(cur.shape[:2] + (1,), np.float32)
        step = self.tile - 2 * self.overlap
        for y in range(0, h, step):
            for x in range(0, w, step):
                y0 = max(0, min(y, h - self.tile)); y0 -= y0 % 2     # even start keeps parity
                x0 = max(0, min(x, w - self.tile))
                y1, x1 = min(h, y0 + self.tile), min(w, x0 + self.tile)
                o = self._run(inp[y0:y1, x0:x1], cur[y0:y1, x0:x1], known[y0:y1, x0:x1])
                out[y0:y1, x0:x1] += o
                weight[y0:y1, x0:x1] += 1
        return out / np.maximum(weight, 1)

    def __call__(self, interlaced: Sequence[np.ndarray], samples: Sequence[FieldSample]) -> List[np.ndarray]:
        outs = []
        n = len(interlaced)
        for s in samples:
            k = s.interlaced_index
            cur = interlaced[k]
            known = np.zeros(cur.shape[:2] + (1,), np.float32)
            known[s.parity::2] = 1.0
            if self.mode == "temporal":
                prev_f = interlaced[k - 1] if k - 1 >= 0 else cur
                next_f = interlaced[k + 1] if k + 1 < n else cur
                inp = np.concatenate([prev_f, cur, next_f, known], axis=2)
            else:
                inp = np.concatenate([cur, known], axis=2)
            outs.append(self._run_tiled(inp, cur, known))
        return outs


def get_method(method: str, checkpoint: str | None = None, device: str = "auto"):
    """Return a function (interlaced, samples) -> outputs."""
    if checkpoint:
        return ModelDeinterlacer(checkpoint, device)
    if method not in BASELINES:
        raise ValueError(f"Unknown method {method}; choose from {list(BASELINES)} or pass --checkpoint")
    return lambda inter, samples: run_baseline_sequence(method, inter, samples)


def real_interlaced_samples(n_frames: int, field_order: str) -> List[FieldSample]:
    p_early, p_late = field_parities(field_order)
    out = []
    for k in range(n_frames):
        out.append(FieldSample(k, p_early, 2 * k, 2 * k, 2 * k + 1))
        out.append(FieldSample(k, p_late, 2 * k + 1, 2 * k, 2 * k + 1))
    return out


def _load_input(path: Path, max_frames: int | None, resize):
    if path.is_dir():
        frames = load_sequence(path, max_frames)
        fps = 30.0
        meta_file = path / "metadata.json"
        if meta_file.exists():
            m = json.loads(meta_file.read_text())
            fps = m.get("fps") or m.get("source_fps") or fps
        return frames, fps
    if path.suffix.lower() not in VIDEO_EXTS:
        raise ValueError(f"Input must be a frame folder or a video ({VIDEO_EXTS})")
    import cv2
    meta = read_video_metadata(path, count_decoded=False)
    frames = []
    for fr in iter_video_frames(path):
        if max_frames is not None and len(frames) >= max_frames:
            break
        fr = make_even_size(fr, resize)
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    return frames, meta["fps"] or 30.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file or folder of frames")
    ap.add_argument("--mode", choices=["simulate", "real"], default="simulate")
    ap.add_argument("--method", default="ela", help=f"baseline name {list(BASELINES)} (ignored with --checkpoint)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--field_order", default=None, help="tff / bff (default: checkpoint's or config's)")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W", "H"))
    ap.add_argument("--out", default=None, help="output folder (default outputs/restored/<input>_<method>)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    method = get_method(args.method, args.checkpoint, args.device)
    name = method.name if args.checkpoint else args.method
    field_order = args.field_order or getattr(method, "field_order", None) or FIELD_ORDER
    src_path = Path(args.input)
    out_dir = Path(args.out) if args.out else RESTORED_DIR / f"{src_path.stem}_{args.mode}_{name}"
    frames, fps = _load_input(src_path, args.max_frames, args.resize)
    print(f"Loaded {len(frames)} frames ({frames[0].shape[1]}x{frames[0].shape[0]}) at {fps:.2f} fps")

    if args.mode == "simulate":
        interlaced, samples, skipped = interlace_sequence(frames, field_order, SCENE_CUT_THRESHOLD)
        if skipped:
            print(f"Skipped {len(skipped)} frame pairs at scene cuts")
        outputs = method(interlaced, samples)
        gt = [frames[s.target_index] for s in samples]
        save_sequence(outputs, out_dir / "restored")
        save_sequence(interlaced, out_dir / "interlaced")
        save_sequence(gt, out_dir / "ground_truth")
        write_video(outputs, out_dir / "restored.mp4", fps)
        write_video(interlaced, out_dir / "interlaced_input.mp4", fps / 2)
        write_video(gt, out_dir / "ground_truth.mp4", fps)
        from .metrics import frame_metrics
        scores = [frame_metrics(o, g, s.parity) for o, g, s in zip(outputs, gt, samples)]
        summary = {k: float(np.nanmean([d[k] for d in scores])) for k in scores[0]}
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
        print("Mean metrics:", {k: round(v, 4) for k, v in summary.items()})
    else:
        samples = real_interlaced_samples(len(frames), field_order)
        outputs = method(frames, samples)
        save_sequence(outputs, out_dir / "restored")
        write_video(outputs, out_dir / "restored.mp4", fps * 2)
        write_video(frames, out_dir / "interlaced_input.mp4", fps)
    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
