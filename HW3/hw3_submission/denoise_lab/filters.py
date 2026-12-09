"""Denoising filters: Gaussian smoothing and the adaptive local filter."""

from abc import ABC, abstractmethod

import cv2
import numpy as np

BORDER = cv2.BORDER_REFLECT_101


class ImageFilter(ABC):
    """A filter that maps a noisy image to a denoised one."""

    @abstractmethod
    def apply(self, image):
        """Return the filtered copy of ``image`` as ``float64``."""


class GaussianFilter(ImageFilter):
    """An ``n x n`` Gaussian low-pass filter with spread ``sigma``.

    The kernel is ``G(s, t) = K exp(-(s^2 + t^2) / (2 sigma^2))`` sampled on
    the ``n x n`` grid and normalized so its weights sum to one. It is
    separable, so it is applied as a column pass then a row pass.
    """

    def __init__(self, size, sigma=1.0):
        if size < 1 or size % 2 == 0:
            raise ValueError("size must be a positive odd integer")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.size = int(size)
        self.sigma = float(sigma)
        self._kernel_1d = cv2.getGaussianKernel(self.size, self.sigma,
                                                cv2.CV_64F)

    @property
    def kernel(self):
        """The full ``n x n`` kernel (outer product of the 1-D kernel)."""
        return self._kernel_1d @ self._kernel_1d.T

    def apply(self, image):
        image = np.asarray(image, dtype=np.float64)
        return cv2.sepFilter2D(image, cv2.CV_64F, self._kernel_1d,
                               self._kernel_1d, borderType=BORDER)


class LocalStatistics:
    """Local arithmetic mean and variance over an ``n x n`` window."""

    def __init__(self, size=3):
        if size < 1 or size % 2 == 0:
            raise ValueError("size must be a positive odd integer")
        self.size = int(size)

    def _average(self, image):
        return cv2.blur(image, (self.size, self.size), borderType=BORDER)

    def compute(self, image):
        """Return ``(m_L, sigma_L^2)`` for every pixel of ``image``.

        Uses ``var = E[z^2] - E[z]^2`` and clips tiny negative round-off
        to zero.
        """
        image = np.asarray(image, dtype=np.float64)
        local_mean = self._average(image)
        local_var = self._average(image * image) - local_mean ** 2
        return local_mean, np.maximum(local_var, 0.0)


class AdaptiveLocalFilter(ImageFilter):
    """Adaptive local noise-reduction filter (Eq. 2).

    ``f_hat = z - (sigma_n^2 / sigma_L^2) (z - m_L)``

    The ratio ``sigma_n^2 / sigma_L^2`` is made numerically safe by:

    * using a ratio of 1 wherever ``sigma_L^2 <= eps`` (a flat window, so
      the output is the local mean instead of a division by zero), and
    * clipping the ratio to ``[0, max_ratio]`` (default 1). When the
      noise estimate exceeds the local variance the filter falls back to
      the local mean rather than over-correcting past it.
    """

    def __init__(self, noise_variance, size=3, eps=1e-8, max_ratio=1.0):
        self.noise_variance = noise_variance
        self.statistics = LocalStatistics(size)
        self.eps = float(eps)
        self.max_ratio = float(max_ratio)

    def gain(self, local_var):
        """The safe ratio ``sigma_n^2 / sigma_L^2`` at every pixel."""
        noise_var = np.broadcast_to(
            np.asarray(self.noise_variance, dtype=np.float64),
            local_var.shape)
        ratio = np.ones_like(local_var)
        np.divide(noise_var, local_var, out=ratio,
                  where=local_var > self.eps)
        return np.clip(ratio, 0.0, self.max_ratio)

    def apply(self, image):
        image = np.asarray(image, dtype=np.float64)
        local_mean, local_var = self.statistics.compute(image)
        return image - self.gain(local_var) * (image - local_mean)
