# Motion-Aware Edge-Preserving Video Deinterlacing

Research question: **does a motion-weighted edge loss improve the reconstruction of
moving object boundaries during deinterlacing, without hurting overall quality or
temporal consistency?**

Base paper: Gao, Song, Schroers, Zhang, *Revitalizing Legacy Video Content:
Deinterlacing with Bidirectional Information Propagation*, BMVC 2024.

---

## Quick demo (Windows)

1. Double-click `run_demo.bat` (uses the DAVIS "judo" clip and the trained model).
   Or in cmd: `run_demo.bat breakdance`
2. To try your own video, drag any .mp4 file onto `run_demo.bat`.
3. The comparison video opens automatically (also saved in `outputs\demo\`):
   top-left interlaced input, top-right linear interpolation, bottom-left our CNN,
   bottom-right ground truth. Pause on a moving arm or leg to see the comb lines
   disappear. In VLC press E to step one frame at a time.

The script expects DAVIS in `Downloads\DAVIS\JPEGImages\480p`; change the
`DAVIS=` line at the top of `run_demo.bat` if it is elsewhere.

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install numpy opencv-python scikit-image matplotlib pandas
# PyTorch - pick the right command for your machine at https://pytorch.org/get-started/locally/
pip install torch torchvision
```

Run everything from the project root (`video_deinterlacing/`).

## 2. Check that everything works (no download needed)

```bash
python scripts/run_smoke_test.py
```

This generates 6 synthetic videos, splits them by source, runs all unit tests,
evaluates the baselines and (if PyTorch is installed) trains tiny Model A and
Model B for 2 epochs and evaluates them. It takes a few minutes on CPU. Its
numbers only prove the pipeline runs; they are **not** results.

Individual tests: `python tests/test_phase1.py`, `test_phase2.py`, `test_model.py`.

## 3. Datasets

| Role | Dataset | Size | Why |
|---|---|---|---|
| **Train + test (main)** | Vimeo-90K **septuplet**, "original test set" | ~15 GB | 7,824 seven-frame clips at 448x256. Enough for a student project; we split it by source folder into our own train/val/test. |
| Train (full scale, GPU only) | Vimeo-90K septuplet, "original training + test set" | ~82 GB | What the base paper trained on. Only worth it with a GPU and time. |
| **Generalisation test** | Vid4 (calendar, city, foliage, walk) | small | Standard video benchmark the base paper also tests on; never used for training. |

Download page for Vimeo-90K: http://toflow.csail.mit.edu/ (also mirrored at
data.csail.mit.edu/tofu/). Vid4 is linked from the BasicSR dataset guide
(github.com/XPixelGroup/BasicSR, `docs/DatasetPreparation.md`).

**Recommendation:** start with the 15 GB Vimeo-90K original test set + Vid4.
Use `--max_sequences` to train on a few thousand clips if you are on CPU.

### Prepare splits

```bash
# Vimeo-90K (nothing is copied; split files point at the original folders)
python scripts/prepare_dataset.py vimeo --root D:/datasets/vimeo_septuplet --list sep_testlist.txt --max_sequences 3000

# Vid4 as a separate test split
python scripts/prepare_dataset.py frames --root D:/datasets/Vid4/GT --as_split test_vid4

# Your own progressive videos (put them in data/input/)
python scripts/prepare_dataset.py videos --input data/input --clip_len 32 --resize 640 360
```

Splits are made **by source** (Vimeo top-level folder / source video), never by
frame, and the script asserts there is no source overlap.

## 4. How the data is formed (important)

From progressive frames F0, F1, F2, ... we build interlaced frames
`I_k = interlace(F_2k, F_2k+1)`. With top-field-first:

* even rows of `I_k` come from `F_2k`, odd rows from `F_2k+1`;
* field sample `(I_k, parity 0)`: keep the even rows, predict the odd rows, target **F_2k**;
* field sample `(I_k, parity 1)`: keep the odd rows, predict the even rows, target **F_2k+1**.

Every target is unambiguous, known rows are copied through exactly, and the
output has double the interlaced frame rate (one frame per field). Training
samples are created on the fly from the progressive frames; nothing interlaced
needs to be stored.

## 5. Experiments

```bash
# Baselines only
python -m src.evaluate --split test

# Model A: L1 only
python -m src.train --model single --loss l1 --seed 42
# Model B: proposed motion-weighted edge loss
python -m src.train --model single --loss motion_edge --lambda_edge 0.1 --seed 42
# Ablation: plain (not motion-weighted) edge loss
python -m src.train --model single --loss edge --lambda_edge 0.1 --seed 42
# Temporal variant (uses previous + next interlaced frames)
python -m src.train --model temporal --loss motion_edge --lambda_edge 0.1 --seed 42

# Compare everything on the same test data
python -m src.evaluate --split test \
  --checkpoint A=models/checkpoints/single_l1_s42/best.pt \
  --checkpoint B=models/checkpoints/single_motion_edge0.1_s42/best.pt \
  --checkpoint B_plain=models/checkpoints/single_edge0.1_s42/best.pt \
  --save_comparisons 10 --save_videos 2
python -m src.evaluate --split test_vid4 --checkpoint A=... --checkpoint B=...
```

A and B differ **only** in `--loss`. Repeat with `--seed 1` and `--seed 2` and
report mean ± std before claiming a difference. Try `--lambda_edge` 0.05, 0.1, 0.2.

Useful CPU settings: `--patch_size 96 --batch_size 8 --samples_per_epoch 2000 --epochs 20 --features 32 --n_blocks 6`.

## 6. Metrics (outputs/metrics/<name>/summary.md)

| metric | meaning |
|---|---|
| psnr / ssim | full frame (inflated: half the rows are copied exactly) |
| **psnr_missing** | PSNR on reconstructed rows only - the honest quality number |
| edge_err | mean Sobel-gradient error (lower is better) |
| **edge_err_moving** | edge error on moving pixels - the key metric for the hypothesis |
| edge_err_static | edge error on static pixels (should not get worse) |
| psnr_moving | PSNR on moving pixels of the missing rows |
| warp_err / **temporal_gap** | flow-warping error vs. ground truth; > 0 means added flicker |

## 7. Baselines

`weave` (shows combing), `bob` (line doubling), `linear` (line averaging),
`ela` (edge-based line averaging), `motion_adaptive` (weave where static, ELA
where combing is detected - how classical TV deinterlacers work). Learned
models must beat `motion_adaptive` and `ela` to be interesting.

## 8. Inference on any video

```bash
# progressive video -> simulated interlacing -> deinterlace, with ground truth and metrics
python -m src.inference --input data/input/myclip.mp4 --checkpoint models/checkpoints/<run>/best.pt
# a genuinely interlaced video (old TV/DV capture): output has double frame rate
python -m src.inference --input old_tape.avi --mode real --field_order tff --checkpoint ...
```

## 9. What is and is not our contribution

* From the base paper: the problem setup, synthetic interlacing on Vimeo-90K, PSNR/SSIM evaluation.
  We do **not** implement its bidirectional recurrent propagation or flow-guided refinement.
* Our `temporal` model uses the previous and next interlaced frames as extra input
  (early fusion). Do not call it "bidirectional propagation".
* Our proposed extension: the **motion-weighted edge loss** (`src/losses.py`) and the
  moving/static edge evaluation (`src/metrics.py`).
* Gradient/edge losses already exist in image restoration; position the novelty as
  *motion-weighted* edge supervision for deinterlacing, and verify with a related-work
  search before calling it novel.

## 10. Known limitations

* Vimeo-90K frames come from ~24-30 fps video, so the motion between our simulated fields
  is larger than between real 50i/60i fields. State this in the report.
* Real interlaced video also has chroma subsampling and compression effects that the
  simulation does not model.
* Video files (.mp4) are for viewing only; all metrics use lossless PNG frames.


## Results (DAVIS 2017, 9 held-out test sequences)

| Method | PSNR missing rows (dB) | SSIM | Edge error, moving | Temporal gap |
|---|---|---|---|---|
| Weave | 20.98 | 0.760 | 0.0523 | 0.0284 |
| Bob | 26.40 | 0.894 | 0.0383 | 0.0094 |
| Motion-adaptive | 29.77 | 0.928 | 0.0278 | 0.0043 |
| ELA | 29.84 | 0.933 | 0.0276 | 0.0047 |
| Linear | 30.58 | 0.944 | 0.0258 | 0.0041 |
| A: CNN, L1 | 32.81 | 0.954 | 0.0214 | 0.0025 |
| B_edge, lambda 0.2 | 32.78 | 0.954 | 0.0215 | 0.0025 |
| B motion-weighted edge, lambda 0.2 | 32.75 | 0.954 | 0.0215 | 0.0025 |
| B motion-weighted edge, lambda 1.0 | 32.72 | 0.954 | 0.0214 | 0.0026 |
| T_A: temporal CNN, L1 | 33.12 | 0.956 | 0.0211 | 0.0020 |
| T_B: temporal + motion edge | 33.13 | 0.956 | 0.0211 | 0.0020 |

* The CNN beats every classical method (+2.5 dB, -18 % moving-edge error, -51 % flicker vs. linear).
* Temporal context helps, most on fast motion (breakdance +1.20 dB, judo +0.96 dB).
* Edge-preserving losses gave no measurable improvement in any setting.

## Result video

```bash
python scripts/make_result_video.py --checkpoint models/checkpoints/T_A_l1/best.pt \
    --davis <path>/DAVIS/JPEGImages/480p --name "Temporal CNN (T_A)"
```
Writes `outputs/result_video.mp4` (interlaced | linear | CNN | ground truth), kept under 9.5 MB.

## Project layout

```
config.py              paths, field order, default hyper-parameters
src/video_loader.py    Phase 1: metadata, frame extraction, video writing
src/interlace_sim.py   Phase 2: interlacing, field/target mapping, motion masks
src/baseline.py        Phase 3: weave, bob, linear, ELA, motion-adaptive
src/dataset.py         on-the-fly training samples (PyTorch)
src/model.py           residual dilated CNN, single / temporal input
src/losses.py          L1, edge, motion-weighted edge losses
src/train.py           training with logging and checkpoints
src/metrics.py         PSNR, SSIM, edge, moving/static, temporal metrics
src/evaluate.py        compare all methods on a split
src/inference.py       deinterlace a video / frame folder
src/visualization.py   comparison grids, error maps, plots
scripts/prepare_dataset.py   datasets -> split files
scripts/run_smoke_test.py    end-to-end check
scripts/make_result_video.py labelled side-by-side result video
tests/                 unit tests + synthetic video generator
```
