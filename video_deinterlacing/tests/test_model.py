"""Model / loss / training tests (need PyTorch; skipped otherwise)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runner import Skip, run  # noqa: E402

import numpy as np  # noqa: E402

try:
    import torch  # noqa: E402
except ImportError:
    torch = None


def _need_torch():
    if torch is None:
        raise Skip("PyTorch is not installed")


def _frames_dir(n=8, seed=2):
    import cv2
    from generate_test_video import make_frames
    d = Path(tempfile.mkdtemp(prefix="deint_seq_"))
    for i, f in enumerate(make_frames(n, 96, 64, seed=seed), start=1):
        cv2.imwrite(str(d / f"frame_{i:06d}.png"), f)
    return d


def test_linear_interp_matches_numpy_baseline():
    _need_torch()
    from src.model import linear_field_interp
    from src.baseline import linear
    from src.interlace_sim import interlace
    rng = np.random.default_rng(0)
    I = interlace(rng.random((10, 8, 3)).astype(np.float32), rng.random((10, 8, 3)).astype(np.float32))
    for p in (0, 1):
        known = np.zeros((10, 8, 1), np.float32); known[p::2] = 1
        t = lambda a: torch.from_numpy(a.transpose(2, 0, 1))[None]
        out = linear_field_interp(t(I), t(known))[0].numpy().transpose(1, 2, 0)
        assert np.allclose(out, linear(I, p), atol=1e-6), p


def test_forward_shapes_and_known_rows():
    _need_torch()
    from src.model import build_model
    for mode, ch in (("single", 4), ("temporal", 10)):
        m = build_model(mode, features=8, n_blocks=2)
        torch.nn.init.normal_(m.tail.weight, std=0.1)          # make the residual non-zero
        cur = torch.rand(2, 3, 16, 12)
        known = torch.zeros(2, 1, 16, 12); known[:, :, 0::2] = 1
        out = m(torch.rand(2, ch, 16, 12), cur, known)
        assert out.shape == cur.shape
        assert torch.equal(out[:, :, 0::2], cur[:, :, 0::2])
        assert not torch.equal(out[:, :, 1::2], cur[:, :, 1::2])


def test_dataset_samples():
    _need_torch()
    from src.dataset import DeinterlaceDataset
    d = _frames_dir()
    for mode, ch in (("single", 4), ("temporal", 10)):
        ds = DeinterlaceDataset([d], mode, "tff", patch_size=32, train=True, samples_per_epoch=10)
        b = ds[0]
        assert b["input"].shape == (ch, 32, 32) and b["target"].shape == (3, 32, 32)
        k = b["known"][0]
        p = b["parity"]
        assert torch.all(k[p::2] == 1) and torch.all(k[1 - p::2] == 0)
        # known rows of the interlaced input equal the target's rows
        assert torch.allclose(b["cur"][:, p::2], b["target"][:, p::2])
    val = DeinterlaceDataset([d], "single", "tff", patch_size=None, train=False)
    assert len(val) == 2 * 7


def test_losses():
    _need_torch()
    from src.losses import DeinterlaceLoss
    t = torch.rand(2, 3, 16, 16)
    known = torch.zeros(2, 1, 16, 16); known[:, :, 0::2] = 1
    motion = torch.rand(2, 1, 16, 16)
    for kind in ("l1", "edge", "motion_edge"):
        loss_fn = DeinterlaceLoss(kind, 0.1, 4.0)
        zero, _ = loss_fn(t, t, known, motion)
        assert zero.item() < 1e-7
        bad, parts = loss_fn(t + 0.1 * torch.randn_like(t), t, known, motion)
        assert bad.item() > 0 and torch.isfinite(bad)


def test_training_step_reduces_loss_and_checkpoint_roundtrip():
    _need_torch()
    from src.dataset import DeinterlaceDataset
    from src.losses import DeinterlaceLoss
    from src.model import build_model
    torch.manual_seed(0)
    seq_dir = _frames_dir()
    ds = DeinterlaceDataset([seq_dir], "single", "tff", patch_size=32, train=False)
    batch = [ds[i] for i in range(8)]
    stack = lambda k: torch.stack([b[k] for b in batch])
    m = build_model("single", 16, 2)
    opt = torch.optim.Adam(m.parameters(), 3e-4)
    loss_fn = DeinterlaceLoss("motion_edge", 0.1, 4.0)
    first = None
    for _ in range(300):
        pred = m(stack("input"), stack("cur"), stack("known"))
        loss, _ = loss_fn(pred, stack("target"), stack("known"), stack("motion"))
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first, (first, loss.item())
    path = Path(tempfile.mkdtemp()) / "ck.pt"
    torch.save({"model_state": m.state_dict(), "config": {"model": "single", "features": 16, "n_blocks": 2}}, path)
    from src.inference import ModelDeinterlacer
    from src.interlace_sim import interlace_sequence
    from src.video_loader import load_sequence
    frames = load_sequence(seq_dir)
    inter, samples, _ = interlace_sequence(frames)
    outs = ModelDeinterlacer(path, "cpu")(inter, samples)
    assert len(outs) == len(samples) and outs[0].shape == frames[0].shape


if __name__ == "__main__":
    run(globals())
