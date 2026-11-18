"""Noise models used to corrupt the clean image ``f(x, y)``."""

from abc import ABC, abstractmethod

import numpy as np

MAX_GRAY = 255.0


class NoiseModel(ABC):
    """Something that turns a clean image into a noisy observation."""

    @abstractmethod
    def apply(self, image, rng):
        """Return a noisy copy of ``image`` using the generator ``rng``."""

    @abstractmethod
    def variance(self, image):
        """Return the noise variance at every pixel of ``image``."""


class GaussianNoise(NoiseModel):
    """Additive Gaussian noise: ``g = f + eta``, ``eta ~ N(mean, var)``."""

    def __init__(self, mean=10.0, variance=1024.0):
        if variance < 0:
            raise ValueError("variance must be non-negative")
        self.mean = float(mean)
        self._variance = float(variance)

    @property
    def std(self):
        """The standard deviation ``sqrt(variance)``."""
        return np.sqrt(self._variance)

    def sample(self, shape, rng):
        """Draw the random matrix ``eta_g(x, y)``."""
        return rng.normal(self.mean, self.std, size=shape)

    def apply(self, image, rng):
        image = np.asarray(image, dtype=np.float64)
        return image + self.sample(image.shape, rng)

    def variance(self, image):
        return np.full(np.shape(image), self._variance)


class PixelSaltPepperNoise(NoiseModel):
    """Salt-and-pepper noise whose probabilities depend on ``f(x, y)``.

    With ``t1, t2 ~ U[0, 255]`` drawn independently at every pixel::

        s = 255   if t1 <  f
        s = 0     if t1 >= f and t2 >= f
        s = f     if t1 >= f and t2 <  f

    so with ``p = f / 255`` and ``q = 1 - p``::

        P(s = 255) = p,   P(s = 0) = q**2,   P(s = f) = p * q.
    """

    def apply(self, image, rng):
        image = np.asarray(image, dtype=np.float64)
        t1 = rng.uniform(0.0, MAX_GRAY, size=image.shape)
        t2 = rng.uniform(0.0, MAX_GRAY, size=image.shape)
        pepper_or_keep = np.where(t2 >= image, 0.0, image)
        return np.where(t1 < image, MAX_GRAY, pepper_or_keep)

    @staticmethod
    def probabilities(image):
        """Return ``(P(s = 0), P(s = f), P(s = 255))`` at every pixel."""
        p = np.clip(np.asarray(image, dtype=np.float64) / MAX_GRAY, 0.0, 1.0)
        q = 1.0 - p
        return q * q, p * q, p

    def mean(self, image):
        """Expected value ``mu_s = 255 p + f p q`` (Eq. 3)."""
        image = np.asarray(image, dtype=np.float64)
        _, p_keep, p_salt = self.probabilities(image)
        return MAX_GRAY * p_salt + image * p_keep

    def variance(self, image):
        """Noise variance ``sigma_s^2`` from Eq. 4.

        ``(255 - mu)^2 p + mu^2 q^2 + (f - mu)^2 p q``
        """
        image = np.asarray(image, dtype=np.float64)
        p_pepper, p_keep, p_salt = self.probabilities(image)
        mu = self.mean(image)
        return ((MAX_GRAY - mu) ** 2 * p_salt
                + mu ** 2 * p_pepper
                + (image - mu) ** 2 * p_keep)
