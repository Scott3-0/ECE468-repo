"""Matplotlib figures summarizing the HW3 results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from .grayscale_image import GrayscaleImage  # noqa: E402

FIGURE_DPI = 200


def _show_gray(axis, image, title):
    axis.imshow(GrayscaleImage(image).to_uint8(), cmap="gray",
                vmin=0, vmax=255, interpolation="nearest")
    axis.set_title(title, fontsize=8)
    axis.set_axis_off()


class ResultsFigure:
    """Grid of the clean image and the eight outputs, labelled by PSNR.

    Row 1 holds the Gaussian-noise pipeline and row 2 the salt-and-pepper
    pipeline. ``crop`` is an optional ``(row_slice, col_slice)`` that
    zooms every panel to the same region.
    """

    COLUMNS = ("", "GFilter3", "GFilter7", "AFilter")
    ROWS = ("GNoise", "SPNoise")

    def __init__(self, results, crop=None):
        self.results = results
        self.crop = crop

    def _region(self, image):
        return image if self.crop is None else image[self.crop]

    def save(self, path):
        """Draw the grid and write it to ``path``."""
        psnrs = self.results.psnr_table()
        fig, axes = plt.subplots(len(self.ROWS), len(self.COLUMNS) + 1,
                                 figsize=(12, 4.6), constrained_layout=True)
        for row, kind in enumerate(self.ROWS):
            _show_gray(axes[row, 0], self._region(self.results.clean),
                       "original f(x, y)")
            for col, step in enumerate(self.COLUMNS, start=1):
                suffix = kind + step
                _show_gray(axes[row, col],
                           self._region(self.results.images[suffix]),
                           f"{suffix}\nPSNR {psnrs[suffix]:.2f} dB")
        fig.savefig(path, dpi=FIGURE_DPI)
        plt.close(fig)
