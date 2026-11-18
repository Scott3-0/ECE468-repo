"""Noise and content analysis of small linear spatial filters (Problem 1)."""

import cv2
import numpy as np


class SpatialKernel:
    """A linear spatial filter ``h(s, t)`` applied by correlation.

    For i.i.d. zero-mean noise of variance ``sigma^2`` the output noise is
    ``sum h(s, t) eta(x + s, y + t)``, whose variance is
    ``sigma^2 * sum h(s, t)^2`` (the cross terms vanish because the noise
    samples are uncorrelated).
    """

    def __init__(self, name, weights):
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 2:
            raise ValueError("weights must be a 2-D array")
        self.name = name
        self._weights = weights

    @property
    def weights(self):
        """The kernel coefficients."""
        return self._weights.copy()

    @property
    def dc_gain(self):
        """``sum h``: the output for a constant image of value 1."""
        return float(self._weights.sum())

    @property
    def noise_power_gain(self):
        """``sum h^2``: output-to-input noise variance ratio."""
        return float(np.sum(self._weights ** 2))

    def output_noise_variance(self, noise_variance=1.0):
        """Variance of the filtered i.i.d. noise."""
        return noise_variance * self.noise_power_gain

    def apply(self, image):
        """Correlate ``image`` with the kernel (mirror-reflected borders)."""
        image = np.asarray(image, dtype=np.float64)
        return cv2.filter2D(image, cv2.CV_64F, self._weights,
                            borderType=cv2.BORDER_REFLECT_101)

    def apply_valid(self, image):
        """Like :meth:`apply` but drop the border rows and columns."""
        rows, cols = (np.array(self._weights.shape) - 1) // 2
        out = self.apply(image)
        return out[rows:out.shape[0] - rows, cols:out.shape[1] - cols]

    def empirical_noise_variance(self, noise_variance=1.0,
                                 shape=(1024, 1024), rng=None):
        """Monte Carlo estimate of the output noise variance."""
        rng = rng or np.random.default_rng()
        noise = rng.normal(0.0, np.sqrt(noise_variance), size=shape)
        return float(np.var(self.apply_valid(noise)))

    def frequency_response(self, size=129):
        """Centered magnitude ``|H(u, v)|`` on a ``size x size`` grid."""
        padded = np.zeros((size, size))
        rows, cols = self._weights.shape
        padded[:rows, :cols] = self._weights
        return np.abs(np.fft.fftshift(np.fft.fft2(padded)))
