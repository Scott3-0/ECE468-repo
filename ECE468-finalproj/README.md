# ECE 468 Final Project 2: Deep-Learning Super-Resolution

Scott Bremmer, Oregon State University

Submission for both scales: **s = 4 (required)** and **s = 8 (bonus)**.
Results report: `ECE468_FinalProject2_Report_ScottBremmer.pdf` (8 components
per scale).

## Contents

```
README.md                         this file
ECE468_FinalProject2_Report_ScottBremmer.pdf   the single results PDF
requirements.txt                  Python dependencies
setup_wsl.sh                      one-shot setup: venv, deps, GPU check, dataset build
build_bsds500_sr_pairs.py         provided dataset builder (unmodified)
sr/                               source package (OOP, PEP 8)
  config.py                       ExperimentConfig, ProjectPaths
  data.py                         HDF5 loading, SRBatches (keras.utils.PyDataset)
  layers.py                       PixelShuffle, BicubicUpsample (keras.ops only)
  models.py                       ModelFactory: Baseline, Net1, Net2
  metrics.py                      per-image MSE / PSNR on raw outputs
  trainer.py                      training loop, per-epoch evaluation, checkpoints
  plotting.py                     PSNR/MSE curves, example and 4-column figures
  experiments.py                  all experiment IDs and settings
  runtime.py                      backend/device check
scripts/
  train.py                        train one experiment
  run_all.py                      train every experiment for given scales, then compare
  compare.py                      select best runs, tables, 4-column figure
  evaluate.py                     reload checkpoints, report mean val PSNR
  predict.py                      super-resolve image files with a checkpoint
win/                              double-click launchers for WSL on Windows
results/s4/, results/s8/
  best_models/                    the 3 selected BEST checkpoints per scale
  comparison.csv                  Baseline/Net1/Net2 best PSNR + epoch, Baseline final PSNR
  experiments.csv                 all runs (epochs, batch, lr, best PSNR, epoch)
  ranking_check.json              Net1 > Baseline and Net2 > Net1 checks
  s{4,8}_four_column_comparison.png
  <EXP_ID>/                       per run: history.csv, summary.json, curves, examples
report_src/                       LaTeX source of the PDF and its figures
```

Not included, per the assignment: `images.zip`, `Data/`, `training_pairs.h5`,
`test_pairs.h5`. Only the selected best checkpoints are included (the per-run
"latest" and non-selected checkpoints are left out to keep the ZIP small).

## Software versions

| Item | Version |
|---|---|
| Python | 3.12.3 |
| Keras | 3.16.0, **PyTorch backend** (`KERAS_BACKEND=torch`) |
| PyTorch | 2.15.0 (CUDA build) |
| NumPy / h5py / Pillow / Matplotlib | 2.5.5 / 3.16.0 / 13.0.0 / 3.11.2 |
| OS | WSL2 Ubuntu on Windows 11 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (CPU also works, slower) |

The code uses only Keras 3 and PyTorch. The `sr` package and every script
select the torch backend automatically before Keras is imported.

## Setup (once)

From this folder, with `images.zip` copied next to `build_bsds500_sr_pairs.py`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_bsds500_sr_pairs.py        # creates Data/training_pairs.h5 and Data/test_pairs.h5
```

`bash setup_wsl.sh` does the same steps and prints the Keras backend and
CUDA device. On Windows, `win/1_setup_wsl.bat` runs it inside WSL.

## Experiment IDs, settings and seeds

Every run: Adam optimizer, pixelwise MSE loss, **random seed 468**, training set
reshuffled each epoch, full train (9,600) and validation (200) evaluation after
every epoch, best epoch = maximum mean per-image validation PSNR.
The same IDs and settings are used at both scales.

| Experiment ID | Model | Epochs | Batch | Learning rate |
|---|---|---|---|---|
| `Baseline_ref` | Baseline (reference) | 10 | 64 | 0.001 |
| `Net1_A` | Net1 | 10 | 64 | 0.001 |
| `Net1_B` | Net1 | 15 | 32 | 0.0005 |
| `Net1_C` | Net1 | 15 | 64 | 0.0003 |
| `Net2_A` | Net2 | 10 | 64 | 0.001 |
| `Net2_B` | Net2 | 15 | 32 | 0.0005 |
| `Net2_C` | Net2 | 20 | 64 | 0.0005 |

**Selected experiments** (both scales): Baseline `Baseline_ref`,
Net1 `Net1_B`, Net2 `Net2_B`.

## Best checkpoint files

Filenames are `s{scale}_{model}_{experiment}_best.keras`.

| Scale | Model | Checkpoint | Best epoch | Max val PSNR (dB) |
|---|---|---|---|---|
| 4 | Baseline | `results/s4/best_models/s4_Baseline_Baseline_ref_best.keras` | 10 | 24.4081 (final epoch 24.4081) |
| 4 | Net1 | `results/s4/best_models/s4_Net1_Net1_B_best.keras` | 11 | 24.7263 |
| 4 | Net2 | `results/s4/best_models/s4_Net2_Net2_B_best.keras` | 15 | 25.0535 |
| 8 | Baseline | `results/s8/best_models/s8_Baseline_Baseline_ref_best.keras` | 9 | 21.8600 (final epoch 21.8449) |
| 8 | Net1 | `results/s8/best_models/s8_Net1_Net1_B_best.keras` | 14 | 22.0401 |
| 8 | Net2 | `results/s8/best_models/s8_Net2_Net2_B_best.keras` | 15 | 22.2596 |

Each `.keras` file stores the full model (architecture and weights). The
custom layers live in `sr/layers.py`, so keep the `sr/` folder next to the
scripts when reloading.

## Reproduce the reported results

### 1. Check the saved checkpoints (no training needed)

```bash
python scripts/evaluate.py results/s4/best_models/*.keras results/s8/best_models/*.keras
```

This reloads each checkpoint and prints its mean per-image PSNR on
`Data/test_pairs.h5`. It reproduces the table above (on CPU vs GPU the values
may differ in the 4th decimal, e.g. 24.7269 vs 24.7263 dB).

### 2. Retrain everything

s = 4 (required):

```bash
python scripts/run_all.py --scales 4 --force
```

s = 8 (bonus):

```bash
python scripts/run_all.py --scales 8 --force
```

A single experiment:

```bash
python scripts/train.py --scale 4 --exp Net2_B --force
python scripts/train.py --scale 8 --exp Net1_B --force
```

Then rebuild the per-scale tables and the 4-column figure:

```bash
python scripts/compare.py --scales 4 8
```

Without `--force`, finished runs (status `complete` in their `summary.json`)
are skipped, so `compare.py` and `run_all.py` can be rerun safely. Outputs go
to `results/s{scale}/{EXP_ID}/` (best and latest checkpoints, `history.csv`,
`summary.json`, PSNR/MSE curves, six-example figure). The selected best
checkpoints are copied to `results/s{scale}/best_models/`.

Training time on the RTX 4060 Laptop GPU was about 11 min for all seven s = 8
runs and 29 min for all seven s = 4 runs. GPU kernels are not bit-exact, so a
retrain with the same seed reproduces the curves closely but not to every
decimal.

## Running the models on other images

**Same HDF5 layout as `test_pairs.h5`** (`test/hr`, `test/lr_s4`, `test/lr_s8`):

```bash
python scripts/evaluate.py results/s4/best_models/*.keras --h5 path/to/other_pairs.h5
python scripts/evaluate.py results/s8/best_models/*.keras --h5 path/to/other_pairs.h5
```

Use `--group` if the datasets are under a different HDF5 group name.

**Image files.** HR photos (center-cropped to 256x256 and bicubic-downsampled
exactly like the provided builder, then scored):

```bash
python scripts/predict.py results/s4/best_models/s4_Net2_Net2_B_best.keras img1.png img2.jpg --from-hr --out predictions
```

Or LR inputs that are already 64x64 (s = 4) or 32x32 (s = 8), without
`--from-hr`. Images are converted to the luminance (Y) channel. PSNR uses the
raw output, and outputs are clipped to [0, 1] only when saved as PNG.

**From your own Python code:**

```python
import os
os.environ["KERAS_BACKEND"] = "torch"   # before importing keras
import keras
import sr.layers                         # registers PixelShuffle, BicubicUpsample
model = keras.models.load_model("results/s4/best_models/s4_Net2_Net2_B_best.keras")
sr_images = model.predict(lr_batch)      # lr_batch: float32 (N, 64, 64, 1) in [0, 1]
```
