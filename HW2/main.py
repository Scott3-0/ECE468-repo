"""ECE468 HW2: inverse DFTs of edited Fourier spectra.

For an input image ``filename.jpg`` these files are written next to it:

* ``filename1.jpg``: inverse DFT of ``exp(j Phi(u, v))`` (``|F| = 1``)
* ``filename2.jpg``: inverse DFT of ``|F(u, v)|`` (``Phi = 0``)
* ``filename3.jpg``: inverse DFT of ``F(u, v) (-1)^(u + v)``
* ``filename4.jpg``: inverse DFT of ``F(-u, -v)``

Usage::

    python main.py image1.jpg [image2.jpg ...]
"""

import argparse

from dft_experiment import DFTExperiment


def DFTs(filename):  # noqa: N802 - name required by assignment
    """Compute and save the four HW2 reconstructions of ``filename``."""
    DFTExperiment(filename).run()
    return


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("filenames", nargs="+",
                        help="input image file(s); '.jpg' is assumed if "
                             "no extension is given")
    args = parser.parse_args()
    for filename in args.filenames:
        DFTs(filename)


if __name__ == "__main__":
    main()
