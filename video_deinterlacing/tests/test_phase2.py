"""Phase 2-3 tests: interlacing rows, field/target mapping, baselines, metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runner import run  # noqa: E402

import numpy as np  # noqa: E402

from generate_test_video import make_frames  # noqa: E402
from src.interlace_sim import (combing_score, field_parities, interlace, interlace_sequence,  # noqa: E402
                               motion_mask, neighbour_start_indices)
from src.baseline import BASELINES, ela, linear, bob  # noqa: E402
from src.metrics import frame_metrics, gt_flows, psnr, temporal_metrics  # noqa: E402

RNG = np.random.default_rng(0)
A = RNG.random((8, 6, 3)).astype(np.float32)
B = RNG.random((8, 6, 3)).astype(np.float32)


def _synthetic():
    return [f[..., ::-1].astype(np.float32) / 255 for f in make_frames(12, 160, 120, seed=1)]


def test_tff_row_assignment():
    I = interlace(A, B, "tff")
    assert np.array_equal(I[0::2], A[0::2]) and np.array_equal(I[1::2], B[1::2])


def test_bff_row_assignment():
    I = interlace(A, B, "bff")
    assert np.array_equal(I[1::2], A[1::2]) and np.array_equal(I[0::2], B[0::2])


def test_odd_height_rejected():
    try:
        interlace(A[:7], B[:7])
    except ValueError:
        return
    raise AssertionError("odd height should raise")


def test_sequence_targets_and_parity():
    frames = [np.full((8, 6, 3), i / 10, np.float32) for i in range(7)]   # 7 frames -> 3 interlaced
    for order in ("tff", "bff"):
        inter, samples, skipped = interlace_sequence(frames, order)
        assert len(inter) == 3 and len(samples) == 6 and not skipped
        assert [s.target_index for s in samples] == [0, 1, 2, 3, 4, 5]
        for s in samples:
            known = inter[s.interlaced_index][s.parity::2]
            # the known rows must come from exactly the target frame
            assert np.allclose(known, frames[s.target_index][s.parity::2]), (order, s)
        assert (samples[0].parity, samples[1].parity) == field_parities(order)


def test_scene_cut_skipped():
    frames = [np.zeros((8, 6, 3), np.float32), np.ones((8, 6, 3), np.float32)] * 2
    inter, samples, skipped = interlace_sequence(frames, "tff", scene_cut_threshold=0.25)
    assert skipped == [0, 1] and not inter


def test_combing_appears_only_with_motion():
    frames = _synthetic()
    static = interlace(frames[0], frames[0])
    moving = interlace(frames[0], frames[1])
    assert combing_score(moving) > combing_score(static) * 1.2


def test_neighbour_indices():
    assert neighbour_start_indices(0, 7) == (0, 2)
    assert neighbour_start_indices(2, 7) == (0, 4)
    assert neighbour_start_indices(4, 7) == (2, 4)   # t+3 = 7 is out of range -> replicate


def test_baselines_keep_known_rows_exact():
    I = interlace(A, B)
    for name, fn in BASELINES.items():
        for p in (0, 1):
            out = fn(I, p)
            assert out.shape == I.shape
            assert np.array_equal(out[p::2], I[p::2]), name


def test_linear_and_bob_values():
    col = np.arange(8, dtype=np.float32)[:, None, None].repeat(4, 1).repeat(3, 2)  # row y has value y
    lin = linear(col, 0)
    assert np.allclose(lin[1::2][:-1], col[1::2][:-1])       # interior odd rows exactly recovered
    assert np.allclose(lin[7], col[6])                       # bottom border reflects
    assert np.allclose(bob(col, 0)[1::2], col[0::2])
    assert np.allclose(linear(col, 1)[0], col[1])            # top border reflects


def test_ela_follows_diagonal_edge():
    img = np.zeros((16, 16, 3), np.float32)
    for y in range(16):
        img[y, : y + 2] = 1.0                                # diagonal edge
    out_ela, out_lin = ela(img, 0), linear(img, 0)
    assert np.abs(out_ela - img).sum() <= np.abs(out_lin - img).sum()


def _natural_like(seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random((120, 160, 3)).astype(np.float32), (0, 0), 3)
    img = (img - img.min()) / (img.max() - img.min())
    yy, xx = np.mgrid[0:120, 0:160]
    img[(xx * 0.7 + yy) > 100] *= 0.3                       # slanted hard edge
    return img


def test_baseline_ranking_on_natural_like_image():
    img = _natural_like()
    s = {n: psnr(fn(img, 0), img) for n, fn in BASELINES.items() if n != "weave"}
    assert s["ela"] > s["linear"] > s["bob"], s


def test_linear_beats_weave_with_motion():
    frames = _synthetic()
    inter, samples, _ = interlace_sequence(frames, "tff")
    sc = {n: np.mean([psnr(BASELINES[n](inter[x.interlaced_index], x.parity), frames[x.target_index])
                      for x in samples]) for n in ("weave", "linear")}
    assert sc["linear"] > sc["weave"], sc


def test_metrics_perfect_and_temporal():
    frames = _synthetic()
    inter, samples, _ = interlace_sequence(frames, "tff")
    mov = motion_mask(frames[0], frames[1], 0.04)
    assert mov.any() and not mov.all()
    m = frame_metrics(frames[0], frames[0], 0, mov)
    assert m["psnr"] == 100.0 and abs(m["ssim"] - 1) < 1e-6 and m["edge_err"] == 0
    flows = gt_flows(frames)
    t_gt = temporal_metrics({i: f for i, f in enumerate(frames)}, frames, flows)
    assert abs(t_gt["temporal_gap"]) < 1e-9
    noisy = {i: np.clip(f + np.random.default_rng(i).normal(0, 0.05, f.shape), 0, 1) for i, f in enumerate(frames)}
    assert temporal_metrics(noisy, frames, flows)["temporal_gap"] > 0


if __name__ == "__main__":
    run(globals())
