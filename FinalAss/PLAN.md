# ECE468 Final Project Plan: Deep Image Denoiser (MNIST)

## Goal

Design, train and test a deep network that takes a noisy 28x28 MNIST
digit and outputs the restored, clean digit (noisy row in, clean row out,
as in the assignment figure).

## Approach

1. **Data.** Download the four original MNIST IDX files from
   http://yann.lecun.com/exdb/mnist/ (with mirrors of the same files as
   fallbacks, since that site often refuses downloads), check their MD5
   sums, parse the IDX format with NumPy and scale pixels to [0, 1].
   Hold out 10% of the 60k training set for validation. The 10k test set
   is only used for final testing.
2. **Noise.** The network learns the mapping `noisy -> clean`, so noise is
   added on the fly inside the `tf.data` pipeline (a new noise sample every
   epoch, which acts as data augmentation). Noise models:
   * Additive Gaussian, `g = clip(f + s * N(0, 1))`, `s` drawn per image
     from a range so one model handles light and heavy noise.
   * Salt and pepper, density `p`.
   * Mixed: Gaussian, then salt and pepper (closest to the figure).
   Test noise uses a fixed seed so results are repeatable.
3. **Model.** Convolutional denoising autoencoder with U-Net style skip
   connections, built with the Keras functional API:
   * Encoder: Conv(32) x2 -> MaxPool -> Conv(64) x2 -> MaxPool
   * Bottleneck: Conv(128) x2 (7x7x128)
   * Decoder: Conv2DTranspose up -> concat skip -> Conv x2, twice
   * Output: 1x1 Conv + sigmoid (pixels in [0, 1])
   * BatchNorm + ReLU after each conv. 468k parameters, trains on
     a CPU in minutes.
4. **Training.** Adam (lr 1e-3), MSE loss, batch 128, up to 30 epochs
   with EarlyStopping, ReduceLROnPlateau and best-checkpoint saving.
   History saved to CSV and plotted.
5. **Testing.** On the 10k test set report MSE, PSNR and SSIM for
   (noisy vs clean) and (denoised vs clean), for each noise type and for
   several noise strengths, including strengths not seen in training.
   Save a figure in the same layout as the assignment figure plus a
   3-row figure with the clean reference.
6. **LiteRT (successor to TFLite).** Export the trained model with
   Keras 3 `model.export(..., format="litert")`, make a dynamic int8
   weight version with `ai-edge-quantizer`, run both with the LiteRT
   interpreter (`ai-edge-litert`) on the test set and compare PSNR,
   file size, speed and agreement with the Keras model. The deprecated
   `tf.lite` API is not used.

## Software design (OOP, PEP 8)

```
FinalAss/
├── PLAN.md, README.md
├── main.py                 CLI: train | evaluate | export | demo | all
├── requirements.txt, requirements-dev.txt, pytest.ini, setup.cfg
├── denoiser/
│   ├── config.py           ProjectPaths, NoiseConfig, TrainingConfig
│   ├── mnist_dataset.py    IdxFile, MnistDownloader, MnistDataset
│   ├── noise.py            NoiseModel ABC, GaussianNoise,
│   │                       SaltPepperNoise, MixedNoise, make_noise
│   ├── pipeline.py         DenoisingPipeline (tf.data noisy/clean pairs)
│   ├── model.py            DenoisingAutoencoder (builder)
│   ├── metrics.py          psnr / ssim Keras metrics + NumPy helpers
│   ├── trainer.py          DenoiserTrainer
│   ├── evaluator.py        DenoiserEvaluator, EvaluationResult
│   ├── litert_export.py    LiteRTExporter, LiteRTDenoiser
│   └── visualize.py        DenoiseFigure, HistoryFigure
├── tests/                  pytest unit tests (IDX parser, noise, model,
│                           LiteRT round trip)
├── data/                   downloaded MNIST (git ignored)
├── models/                 denoiser.keras, LiteRT .tflite files
└── outputs/                figures/, metrics/, logs/
```

Checks: `flake8` (PEP 8 + pep8-naming) and `pytest` must pass.

## Milestones

1. Plan (this file)
2. Package, CLI and unit tests
3. Train in a fresh venv, evaluate, export to LiteRT
4. README with setup, usage, results and figures
