# ECE 468 Final Project 2: Super-Resolution Plan

Framework: Keras 3 on the PyTorch backend (`KERAS_BACKEND=torch`).
Pure Keras + PyTorch stack. Allowed by the assignment, Section 1
("any other environment that supports deep learning").
Starter notebook / MATLAB code is NOT used. Own OOP code, PEP 8.
Scales: s = 4 (required) and s = 8 (bonus), s = 8 trained first.
Max 50 epochs per run, total training budget about 40 min on the GPU.
Write-up (PDF + submission README) is deferred until models work.

## 1. Environment

- Run in WSL2 Ubuntu on the RTX 4060 Laptop GPU (PyTorch CUDA build).
- New venv at `./.venv` inside this folder.
- `requirements.txt`: `keras`, `torch`, `numpy`, `h5py`, `Pillow`,
  `matplotlib`.
- `setup_wsl.sh` creates the venv, installs deps, checks the GPU, and runs
  the provided builder once to create `Data/*.h5` from `images.zip`.
- `win/1_setup_wsl.bat` and `win/2_train_all_wsl.bat` run those steps in
  WSL from a double-click, logging to `logs/`.

## 2. File structure

```
ECE468-finalproj/
  PLAN.md                  this file
  requirements.txt
  setup_wsl.sh             venv + deps + GPU check + dataset build
  win/                     double-click launchers for WSL
  build_bsds500_sr_pairs.py  provided, unmodified
  images.zip               provided, kept zipped
  Data/                    created by builder (not submitted)
  sr/                      Python package (OOP)
    config.py              ExperimentConfig, ProjectPaths dataclasses
    data.py                SRSplit/SRDataset (HDF5), SRBatches (PyDataset)
    layers.py              PixelShuffle, BicubicUpsample (keras.ops only)
    models.py              ModelFactory: Baseline, Net1, Net2
    metrics.py             PSNREvaluator: per-image MSE/PSNR, raw outputs
    trainer.py             Trainer + EpochEvaluator callback
    plotting.py            curves, 6-example and 4-column figures
    experiments.py         experiment registry (all IDs + settings)
    runtime.py             backend/device check
  scripts/
    train.py               train one experiment by ID
    run_all.py             train every experiment for given scales
    compare.py             pick best runs, tables, 4-column figure
    evaluate.py            reload a checkpoint and report PSNR
  results/s4/, results/s8/ per-experiment outputs + comparison
  logs/                    console logs from runs
```

## 3. Data and metric (per assignment)

- `Data/training_pairs.h5` (9600 pairs) for training only.
- `Data/test_pairs.h5` (200 pairs) for validation only, never for updates.
- LR and HR scaled to float32 / 255. Input `lr_s4` (64x64) or `lr_s8`
  (32x32), target `hr` (256x256).
- Loss: pixelwise MSE on unclipped output.
- Per image: MSE_i over 256x256, PSNR_i = -10 log10(max(MSE_i, 1e-12)).
  Reported PSNR = arithmetic mean of PSNR_i.
- After every epoch: evaluate all 9600 train and all 200 val images with
  fixed weights. Best epoch = max mean val PSNR.

## 4. Architectures (same at both scales, s only changes the last conv)

Baseline (exact reference): Conv5x5 1->64 ReLU, Conv3x3 64->64 ReLU,
Conv3x3 64->32 ReLU, Conv3x3 32->s^2 linear, pixel shuffle by s.

Net1 (deeper plain CNN): Conv5x5 1->64 ReLU, 5x Conv3x3 64->64 ReLU,
Conv3x3 64->32 ReLU, Conv3x3 32->s^2 linear, pixel shuffle by s.

Net2 (small symmetric encoder-decoder, the assignment's recommendation):
- Enc1: Conv5x5 1->64, Conv3x3 64->64 (ReLU), MaxPool 2
- Enc2: 2x Conv3x3 ->128 (ReLU), MaxPool 2
- Bottleneck: 2x Conv3x3 ->256 (ReLU)
- Dec2: TransposedConv 3x3 s2 ->128, concat Enc2, 2x Conv3x3 ->128
- Dec1: TransposedConv 3x3 s2 ->64, concat Enc1, 2x Conv3x3 ->64
- Conv3x3 64->s^2 linear, pixel shuffle by s
- Output = that residual + fixed bicubic upsample of the LR input
  (constant 5x5 conv + pixel shuffle, no trainable weights)
All convs stride 1, same padding, no final sigmoid.

## 5. Experiments (both scales, seed 468, Adam, MSE)

| ID           | Model    | Epochs | Batch | LR     |
|--------------|----------|--------|-------|--------|
| Baseline_ref | Baseline | 10     | 64    | 1e-3   |
| Net1_A       | Net1     | 10     | 64    | 1e-3   |
| Net1_B       | Net1     | 15     | 32    | 5e-4   |
| Net1_C       | Net1     | 15     | 64    | 3e-4   |
| Net2_A       | Net2     | 10     | 64    | 1e-3   |
| Net2_B       | Net2     | 15     | 32    | 5e-4   |
| Net2_C       | Net2     | 20     | 64    | 5e-4   |

Each run writes `results/s{s}/{ID}/`: `s{s}_{model}_{ID}_best.keras`,
`..._latest.keras`, `history.csv`, `summary.json`, PSNR and MSE curves,
and a six-example figure (indices 0, 17, 41, 78, 120, 199).
An existing finished run is skipped unless `--force` is given.

`compare.py` then writes per scale: `experiments.csv` (all runs, for the
settings tables), `comparison.csv` (Baseline/Net1/Net2 best PSNR and epoch
plus Baseline final-epoch PSNR, param counts), `ranking_check.json`,
`best_models/` (labeled best checkpoints), and the six-row, four-column
figure HR | LR | Net1 | Net2.

## 6. Order of work

1. Write code, smoke test on synthetic data in a sandbox.
2. WSL: run `win/1_setup_wsl.bat` (venv, GPU check, build HDF5).
3. `win/2_train_all_wsl.bat` = `run_all.py --scales 8 4`, logs to `logs/`.
4. `compare.py`, confirm Net2 > Net1 > Baseline at both scales.
   If not, adjust settings (still <= 50 epochs) and rerun.
5. Later: PDF report + submission README + ZIP (no datasets).
