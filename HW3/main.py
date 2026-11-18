"""ECE468 HW3 Problem 2: add noise to an image, then denoise it.

For an input image ``filename.jpg`` these eight files are written to
``output_images/``:

* ``filenameGNoise.jpg``, ``filenameSPNoise.jpg``: the noisy images
* ``filename{G,SP}NoiseGFilter3.jpg``: 3x3 Gaussian filter, sigma = 1
* ``filename{G,SP}NoiseGFilter7.jpg``: 7x7 Gaussian filter, sigma = 1
* ``filename{G,SP}NoiseAFilter.jpg``: adaptive local noise-reduction filter

A summary figure of all eight results is also saved to
``written/figures/`` for the write-up.

Usage::

    python main.py                       # every .jpg in input_images/
    python main.py Hollywood_sign        # looked up in input_images/
    python main.py Hollywood_sign --seed 7
"""

import argparse
from pathlib import Path

from denoise_lab import DenoiseExperiment
from denoise_lab.figures import ResultsFigure

HW_DIR = Path(__file__).resolve().parent
INPUT_DIR = HW_DIR / "input_images"
OUTPUT_DIR = HW_DIR / "output_images"
FIGURE_DIR = HW_DIR / "written" / "figures"
DEFAULT_SEED = 468


def Denoise(filename, seed=DEFAULT_SEED):  # noqa: N802 - name from assignment
    """Run every step of Problem 2 on ``filename`` and save the outputs."""
    experiment = DenoiseExperiment(filename, input_dir=INPUT_DIR,
                                   output_dir=OUTPUT_DIR, seed=seed)
    return experiment.run(), experiment.input_path.stem


def save_summary(results, stem):
    """Save the full-size and zoomed comparison figures for ``stem``."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows, cols = results.clean.shape
    zoom = (slice(rows // 3, rows // 3 + rows // 4),
            slice(cols // 3, cols // 3 + cols // 4))
    ResultsFigure(results).save(FIGURE_DIR / f"{stem}_summary.png")
    ResultsFigure(results, crop=zoom).save(FIGURE_DIR / f"{stem}_zoom.png")


def print_psnr_table(results, stem):
    """Print the PSNR of each output against the clean image."""
    print(f"{stem}: PSNR against the clean grayscale image")
    for suffix, value in results.psnr_table().items():
        print(f"  {stem + suffix + '.jpg':<36} {value:6.2f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("filenames", nargs="*",
                        help="input image(s), looked up in input_images/ "
                             "if not found; '.jpg' is assumed if no "
                             "extension is given (default: every .jpg in "
                             "input_images/)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="random seed for the noise "
                             f"(default: {DEFAULT_SEED})")
    args = parser.parse_args()
    filenames = args.filenames or sorted(INPUT_DIR.glob("*.jpg"))
    for filename in filenames:
        results, stem = Denoise(filename, seed=args.seed)
        print_psnr_table(results, stem)
        save_summary(results, stem)


if __name__ == "__main__":
    main()
