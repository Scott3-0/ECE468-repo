"""The 2-D DFT of an image and the spectrum edits used in HW2."""

import numpy as np


class FourierSpectrum:
    """The 2-D DFT ``F(u, v) = |F(u, v)| exp(j Phi(u, v))`` of an image.

    Every edit returns a new spectrum, so one transform can be reused
    for any number of reconstructions.
    """

    def __init__(self, coefficients):
        self._coefficients = np.asarray(coefficients, dtype=np.complex128)

    @classmethod
    def from_image(cls, pixels):
        """Compute the 2-D DFT of a real-valued image ``f(x, y)``."""
        return cls(np.fft.fft2(np.asarray(pixels, dtype=np.float64)))

    @property
    def coefficients(self):
        """The complex DFT coefficients ``F(u, v)``."""
        return self._coefficients

    @property
    def shape(self):
        """The ``(M, N)`` size of the transform."""
        return self._coefficients.shape

    @property
    def magnitude(self):
        """The spectrum ``|F(u, v)|``."""
        return np.abs(self._coefficients)

    @property
    def phase(self):
        """The phase angle ``Phi(u, v)`` in radians."""
        return np.angle(self._coefficients)

    def with_unit_magnitude(self):
        """Return ``exp(j Phi(u, v))``: the phase with ``|F| = 1``."""
        return FourierSpectrum(np.exp(1j * self.phase))

    def with_zero_phase(self):
        """Return ``|F(u, v)|``: the magnitude with ``Phi = 0``."""
        return FourierSpectrum(self.magnitude)

    def modulated(self):
        """Return ``F(u, v) * (-1)^(u + v)``."""
        rows, cols = self.shape
        u = np.arange(rows)[:, np.newaxis]
        v = np.arange(cols)[np.newaxis, :]
        sign = np.where((u + v) % 2 == 0, 1.0, -1.0)
        return FourierSpectrum(self._coefficients * sign)

    def reflected(self):
        """Return ``F(-u, -v)``, with indices taken modulo ``(M, N)``.

        Flipping both axes maps index ``u`` to ``M - 1 - u``; rolling
        by one then gives ``(M - u) mod M``, i.e. ``-u``.
        """
        flipped = np.flip(self._coefficients)
        return FourierSpectrum(np.roll(flipped, 1, axis=(0, 1)))

    def inverse(self):
        """Return the complex inverse DFT of this spectrum."""
        return np.fft.ifft2(self._coefficients)
