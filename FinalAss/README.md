# ECE468 Final Project: Deep Denoising of MNIST Digits

A convolutional denoising autoencoder (U-Net style) built with
Keras 3 (TensorFlow backend) that takes a noisy 28x28 MNIST digit and
outputs the restored digit. The trained model is exported to LiteRT
(Google's successor to TensorFlow Lite) for deployment. See
[PLAN.md](PLAN.md) for the design plan.

**Stack.** Keras 3 builds and trains the model, TensorFlow runs it
(`tf.data` pipeline, noise ops, metrics), LiteRT (`ai-edge-litert`) runs
the exported model and `ai-edge-quantizer` makes the int8 version. The
deprecated `tf.lite` API is not used anywhere in the project code.

## Setup

Python 3.14 on Windows (TensorFlow 2.22 also supports 3.10 to 3.13).
Training runs on the CPU (TensorFlow has no native GPU support on
Windows).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
```

On Linux/macOS use `.venv/bin/python` instead of `.venv/Scripts/python`.

Windows shortcuts (double-click in Explorer): `setup_venv.bat` makes the
venv, installs everything and runs the tests. `run_training.bat` runs
`main.py all` (extra args pass through, e.g. `run_training.bat --quick`)
and saves the console output to `outputs/logs/console.log`.

## Usage

```bash
.venv/Scripts/python main.py all              # train, test, export, figures
.venv/Scripts/python main.py train --epochs 30
.venv/Scripts/python main.py evaluate         # test models/denoiser.keras
.venv/Scripts/python main.py export           # LiteRT export + test
.venv/Scripts/python main.py demo             # redraw example figures only
.venv/Scripts/python main.py all --quick      # 2-epoch smoke test on a subset
```

Options: `--noise {gaussian,salt_pepper,mixed}` (training noise, default
`mixed`), `--batch-size`, `--seed`.

The first run downloads the four MNIST IDX files from
http://yann.lecun.com/exdb/mnist/ into `data/mnist/`. That site often
refuses downloads, so byte-identical mirrors are tried next, and every
file is checked against its MD5 sum. You can also drop the four `.gz`
files into `data/mnist/` by hand.

Checks:

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/python -m flake8
```

## Method

**Data.** 60k training images (54k train / 6k validation, fixed seed) and
the 10k test set, scaled to [0, 1]. The test set is only used for the
final numbers.

**Noise.** Noise is added inside the `tf.data` pipeline, so every epoch
sees new noise (free data augmentation). Training uses `mixed` noise:
Gaussian with std drawn per image from U(0.1, 0.6), then salt and pepper
with density drawn from U(0, 0.2). Test noise uses fixed seeds so the
numbers repeat.

**Model** (`denoiser/model.py`, 468k parameters):

```
noisy 28x28x1
 -> [Conv3x3-BN-ReLU] x2, 32   --------------------------- skip ---+
 -> MaxPool -> [Conv-BN-ReLU] x2, 64  ------------- skip ---+       |
 -> MaxPool -> [Conv-BN-ReLU] x2, 128 (7x7 bottleneck)      |       |
 -> ConvTranspose 2x up, 64 -> concat ---------------------+       |
 -> [Conv-BN-ReLU] x2, 64                                          |
 -> ConvTranspose 2x up, 32 -> concat ----------------------------+
 -> [Conv-BN-ReLU] x2, 32 -> Conv1x1 + sigmoid -> clean 28x28x1
```

**Training.** Adam (lr 1e-3), MSE loss, batch 128, EarlyStopping
(patience 5), ReduceLROnPlateau (x0.5, patience 2), best model by
validation loss saved to `models/denoiser.keras`.

**Testing.** MSE, PSNR and SSIM on all 10k test images for the noisy
input and the denoised output, across noise types and strengths,
including two strengths stronger than anything seen in training.

**LiteRT.** `model.export(path, format="litert")` (Keras 3) writes a
float32 LiteRT model, and `ai-edge-quantizer` makes a dynamic int8
weight version (about 4x smaller). Both run in the LiteRT interpreter
on the same test noise and are compared with Keras (PSNR, max
difference, speed). LiteRT models still use the `.tflite` extension.

## Results

Not trained yet. After `main.py all` the results are in:

* `outputs/metrics/keras_test.md`: noisy vs denoised MSE/PSNR/SSIM per
  noise type and strength
* `outputs/metrics/litert_report.md`: Keras vs LiteRT float32 vs int8
* `outputs/figures/denoise_mixed.png`: noisy row over denoised row, the
  same layout as the assignment figure (plus `*_with_clean.png`,
  `noise_sweep.png`, `training_curves.png`)

## Layout

```
FinalAss/
├── PLAN.md                  design plan
├── README.md
├── main.py                  CLI: DenoiseProject runs each stage
├── requirements.txt         runtime deps
├── requirements-dev.txt     + pytest, flake8, pep8-naming
├── pytest.ini, setup.cfg    test and flake8 config
├── denoiser/
│   ├── config.py            ProjectPaths, NoiseConfig, TrainingConfig
│   ├── mnist_dataset.py     IdxFile, MnistDownloader, MnistDataset
│   ├── noise.py             NoiseModel ABC, Gaussian, SaltPepper, Mixed
│   ├── pipeline.py          DenoisingPipeline (tf.data noisy/clean pairs)
│   ├── model.py             DenoisingAutoencoder
│   ├── metrics.py           psnr/ssim Keras metrics, ImageQuality
│   ├── trainer.py           DenoiserTrainer
│   ├── evaluator.py         DenoiserEvaluator, EvaluationResult
│   ├── litert_export.py     LiteRTExporter, LiteRTDenoiser
│   └── visualize.py         DenoiseFigure, HistoryFigure
├── tests/                   pytest unit tests
├── data/mnist/              downloaded IDX files (git ignored)
├── models/                  denoiser.keras, LiteRT .tflite files
└── outputs/
    ├── figures/             result figures, training curves
    ├── metrics/             test tables (.md) and raw numbers (.json)
    └── logs/                history.csv
```
