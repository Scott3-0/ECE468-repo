"""ECE468 HW3 Problem 1: numerical check of the written answer.

Compares the filters

    h = 1/8 [[1, 2, 1], [0, 0, 0], [-1, -2, -1]]
    w = 1/8 [[0, 1, 0], [1, 4, 1], [0, 1, 0]]

on i.i.d. N(0, 1) noise (analytic and Monte Carlo output variance) and on
constant, ramp and edge content, then saves a figure for the write-up.

Usage::

    python problem1.py
"""

from pathlib import Path

import numpy as np

from denoise_lab import SpatialKernel
from denoise_lab.figures import KernelComparisonFigure

FIGURE_DIR = Path(__file__).resolve().parent / "written" / "figures"
NOISE_VARIANCE = 1.0
SEED = 468

H = SpatialKernel("h", np.array([[1, 2, 1],
                                 [0, 0, 0],
                                 [-1, -2, -1]]) / 8.0)
W = SpatialKernel("w", np.array([[0, 1, 0],
                                 [1, 4, 1],
                                 [0, 1, 0]]) / 8.0)


class SyntheticScene:
    """A test image with flat regions, edges in both directions and a ramp.

    ``x`` is the row index, so ``h`` (which differences rows) responds to
    the horizontal edge in the left third and to nothing else.
    """

    def __init__(self, rows=96, cols=96):
        self.rows = rows
        self.cols = cols

    def clean(self):
        """Left third 60 over 20, middle third 80, right third a ramp."""
        image = np.full((self.rows, self.cols), 20.0)
        third = self.cols // 3
        image[:self.rows // 2, :third] = 60.0
        image[:, third:2 * third] = 80.0
        ramp_cols = self.cols - 2 * third
        image[:, 2 * third:] = np.linspace(20.0, 100.0, ramp_cols)
        return image

    def noisy(self, rng, noise_variance=NOISE_VARIANCE, scale=6.0):
        """The clean scene plus visible Gaussian noise (std ``scale``)."""
        noise = rng.normal(0.0, scale * np.sqrt(noise_variance),
                           size=(self.rows, self.cols))
        return self.clean() + noise


def report(kernel, rng):
    """Print the noise and content figures of merit for ``kernel``."""
    analytic = kernel.output_noise_variance(NOISE_VARIANCE)
    empirical = kernel.empirical_noise_variance(NOISE_VARIANCE, rng=rng)
    constant = kernel.apply_valid(np.full((8, 8), 50.0))
    ramp = 3.0 * np.arange(8, dtype=np.float64)[:, None] * np.ones((1, 8))
    ramp_out = kernel.apply_valid(ramp)
    ramp_error = np.max(np.abs(ramp_out - ramp[1:-1, 1:-1]))
    print(f"filter {kernel.name}:")
    print(f"  sum h               = {kernel.dc_gain:.4f}")
    print(f"  sum h^2             = {kernel.noise_power_gain:.4f}")
    print(f"  output var          = {analytic:.4f} (analytic), "
          f"{empirical:.4f} (Monte Carlo)")
    print(f"  constant 50 ->        {np.unique(np.round(constant, 10))}")
    print(f"  ramp f = 3x ->        {np.unique(np.round(ramp_out, 10))[:4]}"
          f" (max |out - f| = {ramp_error:g})")


def main():
    rng = np.random.default_rng(SEED)
    for kernel in (H, W):
        report(kernel, rng)

    scene = SyntheticScene()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    KernelComparisonFigure((H, W), scene.clean(), scene.noisy(rng)).save(
        FIGURE_DIR / "problem1_filters.png")


if __name__ == "__main__":
    main()
