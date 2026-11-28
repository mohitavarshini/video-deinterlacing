"""Central configuration for the deinterlacing project.

Every script reads its defaults from here, and most can be overridden from the
command line. Keep experiment-defining values (field order, patch size, loss
weights, seeds) here so that Model A and Model B are trained under identical
conditions.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- paths
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input"              # raw progressive videos (.mp4, .avi, ...)
GT_DIR = DATA_DIR / "ground_truth"          # progressive frame sequences, one folder per sequence
INTERLACED_DIR = DATA_DIR / "interlaced"    # optional saved interlaced frames (for inspection only)
SPLITS_DIR = DATA_DIR / "splits"            # train.txt / val.txt / test.txt (one sequence dir per line)

MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESTORED_DIR = OUTPUT_DIR / "restored"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOTS_DIR = OUTPUT_DIR / "plots"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".y4m")


# ---------------------------------------------------------------- interlacing
# "tff" (top field first): even rows (0, 2, 4, ...) come from frame t,
#                           odd rows come from frame t+1.
# "bff" (bottom field first): odd rows from frame t, even rows from frame t+1.
FIELD_ORDER = "tff"

# A pair of frames whose mean absolute difference exceeds this is treated as a
# scene cut and is never used to build an interlaced frame (values in [0, 1]).
SCENE_CUT_THRESHOLD = 0.25

# Pixels whose grey-level change between the two source frames exceeds this
# are counted as "moving" for the moving-region edge metric and the
# motion-weighted edge loss (values in [0, 1]).
MOTION_THRESHOLD = 0.04


@dataclass
class TrainConfig:
    """Hyper-parameters for one training run (saved inside every checkpoint)."""
    model: str = "single"            # "single" (one interlaced frame) | "temporal" (prev+cur+next)
    loss: str = "l1"                 # "l1" (Model A) | "edge" | "motion_edge" (Model B variants)
    lambda_edge: float = 0.1         # weight of the edge term
    motion_beta: float = 4.0         # extra weight on moving pixels for motion_edge loss
    features: int = 48
    n_blocks: int = 8
    patch_size: int = 128            # must be even so field parity is preserved
    batch_size: int = 16
    epochs: int = 30
    lr: float = 2e-4
    weight_decay: float = 0.0
    samples_per_epoch: int = 4000    # random samples drawn per epoch (keeps epochs short)
    val_samples: int = 200           # validation samples evaluated per epoch
    val_crop: int = 256              # centre crop used during validation (speed)
    num_workers: int = 2
    seed: int = 42
    field_order: str = FIELD_ORDER
    run_name: str = ""               # defaults to "<model>_<loss>_s<seed>"
    device: str = "auto"             # "auto" | "cpu" | "cuda"

    def resolved_run_name(self) -> str:
        if self.run_name:
            return self.run_name
        tag = self.loss if self.loss == "l1" else f"{self.loss}{self.lambda_edge:g}"
        return f"{self.model}_{tag}_s{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)


def ensure_dirs() -> None:
    for d in (INPUT_DIR, GT_DIR, INTERLACED_DIR, SPLITS_DIR, CHECKPOINT_DIR,
              RESTORED_DIR, COMPARISON_DIR, METRICS_DIR, PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
