"""Make a labelled result video for the submission (kept under a size limit).

For each test sequence it shows a 2x2 grid, cropped at full resolution around the
strongest motion (no downscaling, so the comb artefacts stay visible):

    interlaced input | linear interpolation
    CNN result       | ground truth

with a title card before each sequence. Default: breakdance, judo and skate-park
with the temporal model.

    python scripts/make_result_video.py --checkpoint models/checkpoints/T_A_l1/best.pt ^
        --davis "C:/Users/<you>/Downloads/DAVIS/JPEGImages/480p" --name "Temporal CNN (T_A)"

Output: outputs/result_video.mp4 (or .avi). The script shrinks the video until it
is under --max_mb (default 9.5 MB).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: F401,E402
from src.baseline import BASELINES  # noqa: E402
from src.interlace_sim import interlace_sequence, to_gray  # noqa: E402
from src.metrics import psnr  # noqa: E402
from src.interlace_sim import missing_row_mask  # noqa: E402
from src.video_loader import iter_video_frames, load_sequence, make_even_size, to_uint8_bgr  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def motion_crop(frames, cw, ch):
    h, w = frames[0].shape[:2]
    cw, ch = min(cw, w), min(ch, h - h % 2)
    acc = np.zeros((h, w), np.float32)
    for a, b in zip(frames[:-1], frames[1:]):
        acc += np.abs(to_gray(a) - to_gray(b))
    acc = cv2.GaussianBlur(acc, (0, 0), 25)
    cy, cx = np.unravel_index(np.argmax(acc), acc.shape)
    y0 = int(np.clip(cy - ch // 2, 0, h - ch)); y0 -= y0 % 2
    x0 = int(np.clip(cx - cw // 2, 0, w - cw))
    return y0, x0, ch, cw


def panel(img, box, label, sub=""):
    y0, x0, ch, cw = box
    p = to_uint8_bgr(np.clip(img[y0:y0 + ch, x0:x0 + cw], 0, 1)).copy()
    cv2.rectangle(p, (0, 0), (cw, 34), (24, 36, 48), -1)
    cv2.putText(p, label, (10, 24), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, FONT, 0.6, 1)
        cv2.putText(p, sub, (cw - tw - 10, 24), FONT, 0.6, (120, 230, 170), 1, cv2.LINE_AA)
    return p


def title_card(w, h, lines):
    img = np.full((h, w, 3), (48, 36, 27), np.uint8)
    y = h // 2 - 30 * (len(lines) - 1)
    for i, t in enumerate(lines):
        s = 1.3 if i == 0 else 0.8
        (tw, th), _ = cv2.getTextSize(t, FONT, s, 2)
        cv2.putText(img, t, ((w - tw) // 2, y), FONT, s, (255, 255, 255), 2 if i == 0 else 1, cv2.LINE_AA)
        y += 60
    return img


def load_input(d, max_frames, height=480):
    """A folder of frames, or a normal video file (e.g. your own phone video),
    which is resized to `height` pixels so CPU inference stays fast."""
    d = Path(d)
    if d.is_dir():
        return load_sequence(d, max_frames)
    frames = []
    for fr in iter_video_frames(d):
        if len(frames) >= max_frames:
            break
        h, w = fr.shape[:2]
        if h > height:
            fr = cv2.resize(fr, (int(w * height / h), height), interpolation=cv2.INTER_AREA)
        fr = make_even_size(fr)
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    if len(frames) < 4:
        raise IOError(f"Could not read enough frames from {d}")
    return frames


def build_frames(seq_dirs, runner, name, cw, ch, max_frames):
    out = []
    for d in seq_dirs:
        frames = load_input(d, max_frames)
        inter, samples, _ = interlace_sequence(frames, "tff", 0.25)
        lin = [BASELINES["linear"](inter[s.interlaced_index], s.parity) for s in samples]
        cnn = runner(inter, samples)
        box = motion_crop(frames, cw, ch)
        gts = [frames[s.target_index] for s in samples]
        miss = lambda s: np.repeat(missing_row_mask(frames[0].shape[0], s.parity)[:, None], frames[0].shape[1], 1)
        p_lin = np.mean([psnr(np.clip(o, 0, 1), g, miss(s)) for o, g, s in zip(lin, gts, samples)])
        p_cnn = np.mean([psnr(np.clip(o, 0, 1), g, miss(s)) for o, g, s in zip(cnn, gts, samples)])
        W, H = 2 * box[3], 2 * box[2]
        card = title_card(W, H, [Path(d).name, f"linear {p_lin:.2f} dB   vs   {name} {p_cnn:.2f} dB",
                                 "(PSNR on reconstructed rows)"])
        out += [card] * 15
        for s, l, c, g in zip(samples, lin, cnn, gts):
            top = np.hstack([panel(inter[s.interlaced_index], box, "Interlaced input"),
                             panel(l, box, "Linear interpolation")])
            bot = np.hstack([panel(c, box, name), panel(g, box, "Ground truth")])
            out.append(np.vstack([top, bot]))
        print(f"  {Path(d).name}: {len(samples)} frames, linear {p_lin:.2f} dB, {name} {p_cnn:.2f} dB")
    return out


def write(frames, path, fps, scale):
    h, w = frames[0].shape[:2]
    W, H = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    for ext, codec in ((".mp4", "mp4v"), (".avi", "MJPG")):
        p = path.with_suffix(ext)
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*codec), fps, (W, H))
        if not vw.isOpened():
            continue
        for f in frames:
            vw.write(f if scale == 1 else cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
        vw.release()
        if p.exists() and p.stat().st_size > 0:
            return p
    raise IOError("No working video codec found")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="trained model (e.g. models/checkpoints/T_A_l1/best.pt)")
    ap.add_argument("--method", default="ela", help="baseline used instead when no --checkpoint is given")
    ap.add_argument("--name", default=None, help="label for the model panel")
    ap.add_argument("--davis", default=None, help="DAVIS JPEGImages/480p folder")
    ap.add_argument("--sequences", nargs="*", default=["breakdance", "judo", "skate-park"])
    ap.add_argument("--seq_dirs", nargs="*", default=None, help="frame folders or video files (overrides --davis)")
    ap.add_argument("--crop", type=int, nargs=2, default=[640, 360], metavar=("W", "H"))
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--max_frames", type=int, default=80)
    ap.add_argument("--max_mb", type=float, default=9.5)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "result_video.mp4"))
    a = ap.parse_args()

    if a.seq_dirs:
        dirs = [Path(d) for d in a.seq_dirs]
    elif a.davis:
        dirs = [Path(a.davis) / s for s in a.sequences]
    else:
        sys.exit("Give --davis <DAVIS/JPEGImages/480p> or --seq_dirs <folders>")
    for d in dirs:
        if not d.exists():
            sys.exit(f"Not found: {d}")

    if a.checkpoint:
        from src.inference import ModelDeinterlacer
        runner = ModelDeinterlacer(a.checkpoint)
        name = a.name or "CNN"
    else:
        runner = lambda inter, samples: [BASELINES[a.method](inter[s.interlaced_index], s.parity) for s in samples]
        name = a.name or a.method.upper()

    frames = build_frames(dirs, runner, name, a.crop[0], a.crop[1], a.max_frames)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = 1.0
    while True:
        p = write(frames, out, a.fps, scale)
        mb = p.stat().st_size / 1e6
        print(f"  wrote {p} ({mb:.1f} MB at scale {scale:.2f})")
        if mb <= a.max_mb or scale < 0.35:
            break
        scale *= 0.8
    print(f"Done: {p}  ({len(frames)} frames, {len(frames) / a.fps:.0f} s)")


if __name__ == "__main__":
    main()
