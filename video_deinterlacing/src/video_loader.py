"""Phase 1 - video reading, frame extraction and video writing.

All frames are handled as OpenCV BGR uint8 arrays on disk and converted to
RGB float32 in [0, 1] only when they enter the numerical pipeline
(see `load_frame` / `save_frame`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import IMAGE_EXTS  # noqa: E402


# ------------------------------------------------------------------ metadata
def _fourcc_to_str(code: float) -> str:
    code = int(code)
    if code <= 0:
        return "unknown"
    chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return chars if chars.isprintable() else "unknown"


def read_video_metadata(video_path: str | Path, count_decoded: bool = True) -> dict:
    """Return width, height, fps, reported frame count, codec and (optionally)
    the number of frames that actually decode."""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"OpenCV could not open video: {video_path}")
    meta = {
        "path": str(video_path),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "reported_frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec": _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    if count_decoded:
        n = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            n += 1
        meta["decoded_frame_count"] = n
    cap.release()
    return meta


# ------------------------------------------------------------------ frames
def iter_video_frames(video_path: str | Path) -> Iterable[np.ndarray]:
    """Yield BGR uint8 frames in decode order."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"OpenCV could not open video: {video_path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def extract_frames(video_path: str | Path, out_dir: str | Path, max_frames: int | None = None,
                   resize: tuple[int, int] | None = None, start_index: int = 1) -> dict:
    """Decode a video and save every frame as frame_000001.png, frame_000002.png, ...

    `resize` is (width, height); both are forced to even numbers so that the
    two fields always have the same number of rows. PNG is lossless, so the
    saved frames are exact ground truth.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = read_video_metadata(video_path, count_decoded=False)
    n = 0
    for frame in iter_video_frames(video_path):
        if max_frames is not None and n >= max_frames:
            break
        frame = make_even_size(frame, resize)
        cv2.imwrite(str(out_dir / f"frame_{start_index + n:06d}.png"), frame)
        n += 1
    meta["decoded_frame_count"] = n
    meta["saved_frames"] = n
    meta["frames_dir"] = str(out_dir)
    if n:
        h, w = cv2.imread(str(out_dir / f"frame_{start_index:06d}.png")).shape[:2]
        meta["saved_width"], meta["saved_height"] = w, h
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def make_even_size(frame: np.ndarray, resize: tuple[int, int] | None = None) -> np.ndarray:
    """Optionally resize, then crop one row/column if needed so H and W are even."""
    if resize is not None:
        w, h = resize
        frame = cv2.resize(frame, (w - w % 2, h - h % 2), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    return frame[: h - h % 2, : w - w % 2]


def list_frames(frames_dir: str | Path) -> List[Path]:
    """Sorted list of image files in a sequence folder."""
    frames_dir = Path(frames_dir)
    files = [p for p in frames_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda p: p.name)


def load_frame(path: str | Path) -> np.ndarray:
    """Read an image as RGB float32 in [0, 1] (H, W, 3), cropped to even size."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read image: {path}")
    img = make_even_size(img)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def load_sequence(frames_dir: str | Path, max_frames: int | None = None) -> List[np.ndarray]:
    files = list_frames(frames_dir)
    if max_frames is not None:
        files = files[:max_frames]
    return [load_frame(p) for p in files]


def to_uint8_bgr(frame: np.ndarray) -> np.ndarray:
    """RGB float [0,1] -> BGR uint8 (rounded, clipped)."""
    if frame.dtype != np.uint8:
        frame = np.clip(np.round(frame * 255.0), 0, 255).astype(np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame


def save_frame(frame: np.ndarray, path: str | Path) -> None:
    """Save an RGB float frame (or a BGR uint8 frame) as a lossless image."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), to_uint8_bgr(frame))


def save_sequence(frames: Sequence[np.ndarray], out_dir: str | Path, prefix: str = "frame") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(frames, start=1):
        save_frame(fr, out_dir / f"{prefix}_{i:06d}.png")


# ------------------------------------------------------------------ video writing
_CODEC_CANDIDATES = {
    ".mp4": ["mp4v", "avc1"],
    ".avi": ["MJPG", "XVID"],
    ".mkv": ["mp4v", "MJPG"],
}


def write_video(frames: Sequence[np.ndarray], out_path: str | Path, fps: float) -> dict:
    """Write frames (RGB float or BGR uint8) to a video and re-open it to verify.

    Video files are for viewing only: they are lossy, so metrics must always
    be computed on the PNG frames, never on re-decoded video.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(frames) == 0:
        raise ValueError("No frames to write")
    first = to_uint8_bgr(frames[0])
    h, w = first.shape[:2]
    last_err = None
    for codec in _CODEC_CANDIDATES.get(out_path.suffix.lower(), ["mp4v", "MJPG"]):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if not writer.isOpened():
            last_err = f"codec {codec} not available"
            continue
        for fr in frames:
            writer.write(to_uint8_bgr(fr))
        writer.release()
        info = verify_video(out_path, expected_frames=len(frames), expected_size=(w, h))
        info["codec_used"] = codec
        if info["ok"]:
            return info
        last_err = f"verification failed with codec {codec}: {info}"
    raise IOError(f"Could not write a readable video to {out_path}: {last_err}")


def verify_video(path: str | Path, expected_frames: int | None = None,
                 expected_size: tuple[int, int] | None = None) -> dict:
    """Re-open a written video and check it decodes with the expected shape/count."""
    try:
        meta = read_video_metadata(path, count_decoded=True)
    except IOError as e:
        return {"ok": False, "error": str(e)}
    ok = meta["decoded_frame_count"] > 0
    if expected_frames is not None:
        ok &= meta["decoded_frame_count"] == expected_frames
    if expected_size is not None:
        ok &= (meta["width"], meta["height"]) == tuple(expected_size)
    meta["ok"] = bool(ok)
    return meta


def frames_dir_to_video(frames_dir: str | Path, out_path: str | Path, fps: float = 30.0) -> dict:
    frames = [cv2.imread(str(p)) for p in list_frames(frames_dir)]
    return write_video(frames, out_path, fps)
