"""ECE468 HW2: inverse DFTs of edited Fourier spectra.

For an input image ``filename.jpg`` these files are written to
``output_images/``:

* ``filename1.jpg``: inverse DFT of ``exp(j Phi(u, v))`` (``|F| = 1``)
* ``filename2.jpg``: inverse DFT of ``|F(u, v)|`` (``Phi = 0``)
* ``filename3.jpg``: inverse DFT of ``F(u, v) (-1)^(u + v)``
* ``filename4.jpg``: inverse DFT of ``F(-u, -v)``

Usage::

    python main.py                  # every .jpg in input_images/
    python main.py image1 image2    # looked up in input_images/
"""

import argparse
from pathlib import Path

from dft_lab import DFTExperiment

HW_DIR = Path(__file__).resolve().parent
INPUT_DIR = HW_DIR / "input_images"
OUTPUT_DIR = HW_DIR / "output_images"


def DFTs(filename):  # noqa: N802 - name required by assignment
    """Compute and save the four HW2 reconstructions of ``filename``."""
    DFTExperiment(filename, input_dir=INPUT_DIR,
                  output_dir=OUTPUT_DIR).run()
    return


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("filenames", nargs="*",
                        help="input image file(s), looked up in "
                             "input_images/ if not found; '.jpg' is "
                             "assumed if no extension is given "
                             "(default: every .jpg in input_images/)")
    args = parser.parse_args()
    filenames = args.filenames or sorted(INPUT_DIR.glob("*.jpg"))
    for filename in filenames:
        DFTs(filename)


if __name__ == "__main__":
    main()
