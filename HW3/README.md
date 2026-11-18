# ECE468 HW3: Noise Models and Denoising Filters

- **Problem 1** (written): `written/hw3_written_responses.pdf`, built from
  `written/hw3_written_responses.tex`. `problem1.py` checks the numbers
  and draws `written/figures/problem1_filters.png`.
- **Problem 2** (code): `Denoise(filename)` in `main.py` reads
  `filename.jpg`, converts it to grayscale `f(x, y)`, and saves these eight
  images to `output_images/`:

| File                              | Contents                                         |
|-----------------------------------|--------------------------------------------------|
| `filenameGNoise.jpg`              | `g = f + η_g`, `η_g ~ N(10, 1024)`               |
| `filenameSPNoise.jpg`             | pixel-sensitive salt and pepper `s`, Eq. (1)     |
| `filename{G,SP}NoiseGFilter3.jpg` | 3×3 Gaussian filter, σ = 1                       |
| `filename{G,SP}NoiseGFilter7.jpg` | 7×7 Gaussian filter, σ = 1                       |
| `filenameGNoiseAFilter.jpg`       | adaptive filter, Eq. (2), `σ_n² = 1024`          |
| `filenameSPNoiseAFilter.jpg`      | adaptive filter, Eq. (2), `σ_n² = σ_s²(x, y)`, Eq. (4) |

## Setup and usage

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python main.py            # every .jpg in input_images/
.venv/Scripts/python main.py Hollywood_sign --seed 468
.venv/Scripts/python problem1.py
```

`main.py` also prints each output's PSNR and saves comparison figures to
`written/figures/`. The noise uses a fixed seed (default 468), so reruns
give the same images.

Checks:

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/python -m flake8 --exclude .venv .
```

Build the PDF (MiKTeX or TeX Live):

```bash
cd written && pdflatex hw3_written_responses.tex && pdflatex hw3_written_responses.tex
```

## Layout

```
HW3/
├── main.py                    Denoise(filename), folders, command line
├── problem1.py                Problem 1 numerical check and figure
├── denoise_lab/
│   ├── noise.py               NoiseModel ABC, GaussianNoise, PixelSaltPepperNoise
│   ├── filters.py             ImageFilter ABC, GaussianFilter, LocalStatistics, AdaptiveLocalFilter
│   ├── denoise_experiment.py  DenoiseExperiment (pipeline + file names), DenoiseResults, psnr
│   ├── kernel_analysis.py     SpatialKernel: noise power gain, DC gain, |H(u, v)|
│   ├── grayscale_image.py     GrayscaleImage: OpenCV load/save, 8-bit clipping
│   └── figures.py             Matplotlib figures
├── input_images/              Hollywood_sign.jpg
├── output_images/             the eight required outputs
├── written/                   LaTeX source, figures, compiled PDF
└── tests/test_denoise.py
```

## Design choices

- **One class per job.** Noise models share a `NoiseModel` interface with
  `apply(image, rng)` and `variance(image)`, so the adaptive filter gets
  `σ_n²` from the noise model in both cases: a constant 1024 for Gaussian
  noise and the per-pixel Eq. (4) for salt and pepper. Filters share
  `ImageFilter.apply`. `DenoiseExperiment.denoise` does the math with no
  file I/O, which makes it easy to test; `run` adds loading and saving.
- **Floating point throughout.** Noise is added and filtered in `float64`
  without clipping, so `g` really has noise variance 1024 when the adaptive
  filter assumes it. Values are rounded and clipped to `[0, 255]` only when
  saved (JPEG quality 95).
- **Gaussian kernels** come from `cv2.getGaussianKernel(n, 1.0)` (sampled,
  normalized to sum 1) and are applied separably with mirrored borders.
- **Numerically safe adaptive filter.** Local mean and variance come from a
  3×3 box filter (`var = E[z²] − E[z]²`, clipped at 0). The gain
  `σ_n²/σ_L²` is set to 1 where `σ_L² ≤ 1e-8` and clipped to `[0, 1]`
  everywhere, so a flat window returns the local mean instead of dividing
  by zero, and the filter never overshoots past `m_L`.
- **Salt-and-pepper variance uses the clean `f`**, following the
  assignment's derivation (`p = f/255`). `Denoise` has `f`, so this is
  exact. In practice `f` is unknown and would have to be estimated.
- `Denoise` keeps the assignment's name, so it has `# noqa: N802`.
  Everything else follows PEP 8 and passes flake8 with `pep8-naming`.

## Results (Hollywood_sign.jpg, seed 468)

| Image          | Gaussian noise | Salt and pepper |
|----------------|---------------:|----------------:|
| noisy          | 17.97 dB       |  8.31 dB        |
| 3×3 Gaussian   | 23.76 dB       | 16.32 dB        |
| 7×7 Gaussian   | 24.27 dB       | 17.70 dB        |
| adaptive       | 23.40 dB       | 15.75 dB        |

The write-up discusses these numbers.
