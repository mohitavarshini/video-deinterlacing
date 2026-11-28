"""Phase 1 tests: metadata, frame extraction, ordering and video write-back."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runner import run  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from generate_test_video import make_frames, write  # noqa: E402
from src.video_loader import (extract_frames, list_frames, load_frame, read_video_metadata,  # noqa: E402
                              write_video, verify_video)

TMP = Path(tempfile.mkdtemp(prefix="deint_p1_"))
N, W, H = 24, 160, 120


def _video():
    p = TMP / "src.avi"
    if not p.exists():
        write(make_frames(N, W, H, seed=3), p, fps=25)
    return p


def test_metadata():
    m = read_video_metadata(_video())
    assert (m["width"], m["height"]) == (W, H), m
    assert abs(m["fps"] - 25) < 0.01, m
    assert m["decoded_frame_count"] == N, m
    assert m["codec"] != "", m


def test_extract_frames_count_and_names():
    out = TMP / "frames"
    m = extract_frames(_video(), out)
    files = list_frames(out)
    assert m["saved_frames"] == N == len(files)
    assert files[0].name == "frame_000001.png" and files[-1].name == f"frame_{N:06d}.png"
    assert (out / "metadata.json").exists()


def test_frames_in_order():
    """Extracted frames must match the decoded stream frame by frame."""
    out = TMP / "frames"
    if not out.exists():
        extract_frames(_video(), out)
    cap = cv2.VideoCapture(str(_video()))
    for p in list_frames(out):
        ok, fr = cap.read()
        assert ok
        assert np.array_equal(cv2.imread(str(p)), fr), f"mismatch at {p.name}"
    cap.release()


def test_even_size_and_resize():
    out = TMP / "frames_resized"
    m = extract_frames(_video(), out, max_frames=5, resize=(101, 77))
    f = load_frame(list_frames(out)[0])
    assert f.shape[0] % 2 == 0 and f.shape[1] % 2 == 0, f.shape
    assert m["saved_frames"] == 5
    assert f.dtype == np.float32 and 0 <= f.min() and f.max() <= 1


def test_write_and_reopen_video():
    frames = [np.random.default_rng(i).random((H, W, 3)).astype(np.float32) for i in range(10)]
    info = write_video(frames, TMP / "out.mp4", fps=30)
    assert info["ok"] and info["decoded_frame_count"] == 10, info
    assert verify_video(TMP / "out.mp4", 10, (W, H))["ok"]


if __name__ == "__main__":
    run(globals())
