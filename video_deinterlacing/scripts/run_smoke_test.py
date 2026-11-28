"""End-to-end smoke test on synthetic videos (no downloads needed).

    python scripts/run_smoke_test.py

1. generates 6 synthetic progressive videos
2. extracts them to clips and makes source-level train/val/test splits
3. runs the unit tests
4. evaluates the classical baselines on the synthetic test split
5. if PyTorch is installed: trains tiny Model A (L1) and Model B
   (motion-weighted edge loss) for 2 epochs and evaluates them too

The numbers it prints only prove that the pipeline runs; they are not results.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def sh(*args):
    print("\n$", " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([PY, *map(str, args)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"Step failed: {' '.join(map(str, args))}")


def main():
    syn = ROOT / "data" / "input" / "synthetic"
    sh("tests/generate_test_video.py", "--n_videos", 6, "--n_frames", 40, "--out_dir", syn)
    sh("scripts/prepare_dataset.py", "videos", "--input", syn, "--out", ROOT / "data" / "ground_truth" / "synthetic",
       "--clip_len", 20, "--prefix", "synthetic", "--val_ratio", 0.17, "--test_ratio", 0.17)
    for t in ("tests/test_phase1.py", "tests/test_phase2.py", "tests/test_model.py"):
        sh(t)
    sh("-m", "src.evaluate", "--split", "synthetic_test", "--out_name", "smoke_baselines", "--save_comparisons", 2)
    try:
        import torch  # noqa: F401
    except ImportError:
        print("\nPyTorch not installed - skipping the training part of the smoke test.")
        return
    ck = ROOT / "models" / "checkpoints"
    sh("-m", "src.train", "--smoke", "--loss", "l1", "--train_split", "synthetic_train", "--val_split", "synthetic_val")
    sh("-m", "src.train", "--smoke", "--loss", "motion_edge", "--train_split", "synthetic_train",
       "--val_split", "synthetic_val")
    sh("-m", "src.evaluate", "--split", "synthetic_test", "--out_name", "smoke_models", "--methods", "linear", "ela",
       "--checkpoint", f"A_l1={ck / 'smoke_single_l1' / 'best.pt'}",
       "--checkpoint", f"B_motion_edge={ck / 'smoke_single_motion_edge' / 'best.pt'}",
       "--save_comparisons", 2, "--save_videos", 1)
    print("\nSmoke test finished: the full pipeline runs end to end.")


if __name__ == "__main__":
    main()
