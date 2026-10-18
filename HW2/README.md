# ECE468 HW2: Inverse DFTs of Edited Spectra

`DFTs(filename)` reads `filename.jpg`, converts it to a grayscale image
`f(x, y)`, takes its 2-D DFT `F(u, v) = |F(u, v)| e^{jΦ(u, v)}`, and saves
four reconstructions to `output_images/`:

| File            | Spectrum inverted               | What you see                              |
|-----------------|---------------------------------|-------------------------------------------|
| `filename1.jpg` | `F₁ = e^{jΦ(u, v)}` (`\|F\| = 1`) | Edges and outlines: phase carries structure |
| `filename2.jpg` | `F₂ = \|F(u, v)\|` (`Φ = 0`)      | No recognizable scene, energy at the corners |
| `filename3.jpg` | `F₃ = F(u, v)·(−1)^{u+v}`       | Image shifted by half its size (quadrants swapped) |
| `filename4.jpg` | `F₄ = F(−u, −v)`                | Image rotated 180° (`f(−x, −y)`)          |

## Setup and usage

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python main.py
```

With no arguments, `main.py` processes every `.jpg` in `input_images/`.
You can also name images: `main.py image1 image3`. A name is used as
given if that file exists; otherwise it is looked up in `input_images/`.
Results always go to `output_images/`, which is created if missing.

From Python, `DFTs("image1")` and `DFTs("image1.jpg")` both work. If
the name has no extension, `.jpg` is assumed, because the assignment
calls the function with the base name of `filename.jpg`.

Checks:

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/python -m flake8 --exclude .venv .
```

`requirements.txt` holds the runtime dependencies (NumPy, Pillow).
`requirements-dev.txt` adds flake8 with `pep8-naming` for PEP 8 checks
and pytest. All versions are pinned, as in HW1.

## Layout

```
HW2/
├── main.py                   DFTs(filename), the input/output folders, and the command line
├── dft_lab/                  the implementation, as a package
│   ├── dft_experiment.py     Reconstruction (one F_k + how to save it), DFTExperiment (runs all four)
│   ├── fourier_spectrum.py   FourierSpectrum: the DFT and its four edits
│   ├── intensity_mapping.py  IntensityMapper strategies: real values -> 8-bit gray levels
│   └── grayscale_image.py    GrayscaleImage: load as grayscale, save as JPEG
├── input_images/             image1-3.jpg, the assignment's inputs
├── output_images/            image11.jpg ... image34.jpg, the saved results
├── tests/test_dft.py         each edit checked against its known spatial effect
├── requirements.txt          runtime dependencies
├── requirements-dev.txt      plus flake8, pep8-naming, pytest
└── pytest.ini                puts HW2/ on the import path for tests
```

`main.py` stays at the top of `HW2/` as the assignment's entry point and
is the only file that knows the folder layout. `dft_lab` takes input and
output folders as arguments, so it doesn't depend on where it's run
from.

## Design choices

### Object-oriented structure

Each class does one job:

- **`FourierSpectrum`** wraps the complex array `F(u, v)` and exposes
  `magnitude` and `phase`. Each of the four edits is a method
  (`with_unit_magnitude`, `with_zero_phase`, `modulated`, `reflected`)
  that returns a *new* spectrum. The forward DFT is computed once per
  image and every edit starts from that same unmodified spectrum, so one
  edit can't leak into another.
- **`Reconstruction`** is a frozen dataclass that pairs an edit with the
  intensity mapper used to save its result. All four parts of the
  assignment are one table, `RECONSTRUCTIONS` in `dft_lab/dft_experiment.py`.
  Adding a fifth spectrum edit means adding one row; no control flow
  changes.
- **`DFTExperiment`** handles filenames and orchestration: it resolves
  the input path (falling back to `input_dir`), builds output names
  (`output_dir / stem + index + .jpg`), and runs each reconstruction.
  Without an `output_dir`, results go beside the input.
- **`IntensityMapper`** is an abstract base class with one concrete
  strategy per way of turning real numbers into 0-255. The math stays
  separate from display decisions. Keeping display choices in their own
  classes makes them easy to see and change.
- **`GrayscaleImage`** isolates Pillow so the rest of the code works
  with NumPy arrays only.

`DFTs` keeps the exact name the assignment asks for. It breaks PEP 8
function naming, so it has a `# noqa: N802` comment, as `spatialFiltering`
did in HW1. Everything else follows PEP 8 and passes flake8.

### Computing the DFT

The transform uses `numpy.fft.fft2` / `ifft2`, which compute exactly
the DFT from the course definition:
`F(u, v) = Σₓ Σᵧ f(x, y) e^{−j2π(ux/M + vy/N)}`, with the `1/MN` in the
inverse. The spectrum is **not** centered (no `fftshift` and no
pre-multiplying by `(−1)^{x+y}`). Centering would change what parts 5.3
and 5.4 mean, because 5.3 *is* the centering operation.

Grayscale conversion uses Pillow's `convert("L")` (ITU-R 601 luma), the
same as HW1. All math is in `float64`/`complex128`; the result is
converted to 8 bits only when saving.

### The four edits

- **5.1, `|F| = 1`:** `exp(j·angle(F))`. Where `F = 0`, `angle` returns
  0, so those terms become 1. No division by zero.
- **5.2, `Φ = 0`:** `abs(F)`.
- **5.3, `(−1)^{u+v}`:** builds the ±1 checkerboard from the parity of
  `u + v` instead of computing `(−1)**(u+v)` in floating point. The
  result is exact and cheap.
- **5.4, `F(−u, −v)`:** DFT indices are periodic, so `−u` means
  `(−u) mod M`. `np.flip` maps `u → M − 1 − u`, and rolling by one gives
  `M − u ≡ −u`. A plain flip alone would be off by one pixel. The result
  is `f(−x, −y)`: the image rotated 180° about pixel (0, 0), with
  wraparound.

### Real part only

Every inverse DFT returns a complex array. The saved image is its real
part:

- `F₁`, `F₂` and `F₄` stay conjugate-symmetric because `f` is real, so
  `f₁`, `f₂` and `f₄` are real up to round-off (~1e-12).
- `F₃` is conjugate-symmetric only when `M` and `N` are even. See the
  next section.

### Odd image sizes and part 5.3

image2 is 936×625 and image3 is 643×360. Each has one odd dimension, and
along that axis `image23.jpg` and `image33.jpg` come out as stripes.
**This is the correct result of the formula, not a bug,** so the code
computes it exactly as written instead of trimming the image.

With even `N`, `(−1)^v = e^{j2πv(N/2)/N}`, and the shift theorem gives
a circular shift by exactly `N/2` pixels. With odd `N`, `N/2` is not a
whole pixel. Writing `t = x + N/2 − n` (a half-integer), the inverse DFT
becomes

```
f₃(x) = (1/N) Σₙ f(n) · Σ_{v=0}^{N−1} e^{j2πvt/N}
      = (1/N) Σₙ f(n) · (1 + j·cot(πt/N))
```

because at half-integer `t` the Dirichlet kernel's factor
`e^{jπt}·sin(πt)` is always exactly `j`. So:

- **real part** = `(1/N) Σₙ f(n)`, the line's mean, the same at every `x`;
- **imaginary part** = a discrete Hilbert transform of the half-shifted line.

The saved real part is therefore constant along the odd axis: vertical
stripes for image2 (odd rows) and horizontal stripes for image3 (odd
columns). Along the even axis the half-image shift still happens. The
test `test_modulation_on_odd_axis_averages_real_part` checks this
behavior.

### Mapping results to 8 bits

The four results have very different value ranges, so each gets the
mapper that makes it readable while staying honest about what it is:

| Result | Mapper             | Why |
|--------|--------------------|-----|
| `f₁`   | `PercentileMapper` (1st-99th percentile stretch, clip) | Phase-only values are small and a few pixels are extreme. A plain min-max stretch left the image almost uniformly gray. |
| `f₂`   | `LogMapper` (`log(1 + \|f\|)`, then min-max) | One huge DC term at the corners dominates. On a linear scale the image is a few white corner pixels on black. |
| `f₃`   | `ClipMapper` (round, clip to 0-255) | Rearranges the original pixels, so it is already in the input's range. Rescaling would change its brightness. |
| `f₄`   | `ClipMapper`       | Same reason. |

`MinMaxMapper` (plain linear stretch) is also available. It was the
first choice for `f₁` and is swapped out for the reason above. Changing
any mapper is a one-word edit in `RECONSTRUCTIONS`.

JPEGs are saved at quality 95, as in HW1, so compression doesn't hide
the fine edge detail in `f₁`.

## Tests

`tests/test_dft.py` uses a random 32×48 image (fixed seed) and checks:

- the inverse DFT of the unedited spectrum recovers the image;
- 5.1 has `|F| = 1` with the original phase; 5.2 has `Φ = 0` with the
  original magnitude; both inverses are real;
- 5.3 equals `np.roll(f, (M/2, N/2))` for even sizes;
- 5.3 on an odd axis gives a real part equal to the line mean;
- 5.4 equals `f[(−x) mod M, (−y) mod N]`;
- `DFTExperiment` finds the input in `input_dir` and writes
  `name1.jpg`…`name4.jpg` to `output_dir` at the input's size, whether or
  not `.jpg` was given;
- without an `output_dir`, results are saved beside the input.
