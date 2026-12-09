"""Matplotlib figures summarizing the HW3 results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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


class KernelComparisonFigure:
    """Frequency responses of two kernels and their effect on a test image.

    Top row: ``|H(u, v)|`` of each kernel. Bottom row: a noisy synthetic
    image (flat regions, an edge and a ramp) and each kernel's output.
    """

    def __init__(self, kernels, test_image, noisy_image):
        self.kernels = kernels
        self.test_image = np.asarray(test_image, dtype=np.float64)
        self.noisy_image = np.asarray(noisy_image, dtype=np.float64)

    def save(self, path):
        """Draw the comparison and write it to ``path``."""
        count = len(self.kernels)
        fig, axes = plt.subplots(2, count + 1, figsize=(10, 6.2),
                                 constrained_layout=True)
        frequencies = np.linspace(-np.pi, np.pi, 129)
        extent = (frequencies[0], frequencies[-1],
                  frequencies[0], frequencies[-1])

        axes[0, 0].plot(self.test_image[self.test_image.shape[0] // 2],
                        color="black", label="f (clean)")
        axes[0, 0].plot(self.noisy_image[self.noisy_image.shape[0] // 2],
                        color="tab:gray", alpha=0.6, linewidth=0.8,
                        label="g = f + noise")
        axes[0, 0].set_title("middle row of test image", fontsize=9)
        axes[0, 0].legend(fontsize=7)

        for col, kernel in enumerate(self.kernels, start=1):
            response = axes[0, col].imshow(
                kernel.frequency_response(), extent=extent, origin="lower",
                cmap="viridis", vmin=0.0, vmax=1.0)
            axes[0, col].set_title(
                f"|{kernel.name.upper()}(u, v)|   (DC gain "
                f"{kernel.dc_gain:g})", fontsize=9)
            axes[0, col].set_xlabel(r"$\omega_y$", fontsize=8)
            axes[0, col].set_ylabel(r"$\omega_x$", fontsize=8)
            fig.colorbar(response, ax=axes[0, col], shrink=0.8)

        axes[1, 0].imshow(self.noisy_image, cmap="gray", vmin=0, vmax=120)
        axes[1, 0].set_title("noisy test image g  [0, 120]", fontsize=9)
        for col, kernel in enumerate(self.kernels, start=1):
            output = kernel.apply(self.noisy_image)
            if kernel.dc_gain == 0:
                limit = np.max(np.abs(output))
                low, high = -limit, limit
            else:
                low, high = 0, 120
            axes[1, col].imshow(output, cmap="gray", vmin=low, vmax=high)
            axes[1, col].set_title(
                f"{kernel.name} applied to g  [{low:.0f}, {high:.0f}]",
                fontsize=9)
        for axis in axes[1]:
            axis.set_axis_off()

        fig.savefig(path, dpi=FIGURE_DPI)
        plt.close(fig)
