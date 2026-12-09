"""Noise models applied to batches of clean images in [0, 1].

All models use TensorFlow stateless random ops, so the same ``seed``
(an int tensor of shape ``[2]``) always gives the same noise. That keeps
test results repeatable while the training pipeline feeds a new seed to
every batch of every epoch.
"""

from abc import ABC, abstractmethod

import tensorflow as tf


class NoiseModel(ABC):
    """Base class: ``noisy = model(clean, seed)``, output clipped to [0, 1]."""

    @abstractmethod
    def add(self, images, seed):
        """Return ``images`` with noise added (before clipping)."""

    def __call__(self, images, seed):
        images = tf.convert_to_tensor(images, dtype=tf.float32)
        seed = tf.cast(tf.convert_to_tensor(seed), tf.int32)
        return tf.clip_by_value(self.add(images, seed), 0.0, 1.0)

    @staticmethod
    def _per_image(images, value_range, seed):
        """Draw one value per image uniformly from ``value_range``."""
        low, high = (float(v) for v in value_range)
        shape = tf.stack([tf.shape(images)[0], 1, 1, 1])
        return tf.random.stateless_uniform(shape, seed, low, high)


class GaussianNoise(NoiseModel):
    """Additive white Gaussian noise ``g = f + sigma * N(0, 1)``."""

    def __init__(self, sigma_range=(0.5, 0.5)):
        self.sigma_range = sigma_range

    def add(self, images, seed):
        seed_sigma, seed_noise = tf.unstack(
            tf.random.experimental.stateless_split(seed, 2))
        sigma = self._per_image(images, self.sigma_range, seed_sigma)
        noise = tf.random.stateless_normal(tf.shape(images), seed_noise)
        return images + sigma * noise

    def __repr__(self):
        return f"GaussianNoise(sigma_range={self.sigma_range})"


class SaltPepperNoise(NoiseModel):
    """Impulse noise: a fraction ``density`` of pixels set to 0 or 1."""

    def __init__(self, density_range=(0.1, 0.1)):
        self.density_range = density_range

    def add(self, images, seed):
        seed_density, seed_mask = tf.unstack(
            tf.random.experimental.stateless_split(seed, 2))
        density = self._per_image(images, self.density_range, seed_density)
        u = tf.random.stateless_uniform(tf.shape(images), seed_mask)
        images = tf.where(u < density / 2.0, 0.0, images)
        return tf.where(u > 1.0 - density / 2.0, 1.0, images)

    def __repr__(self):
        return f"SaltPepperNoise(density_range={self.density_range})"


class MixedNoise(NoiseModel):
    """Gaussian noise followed by salt and pepper noise."""

    def __init__(self, sigma_range=(0.5, 0.5), density_range=(0.1, 0.1)):
        self.gaussian = GaussianNoise(sigma_range)
        self.salt_pepper = SaltPepperNoise(density_range)

    def add(self, images, seed):
        seed_g, seed_sp = tf.unstack(
            tf.random.experimental.stateless_split(seed, 2))
        noisy = tf.clip_by_value(self.gaussian.add(images, seed_g), 0.0, 1.0)
        return self.salt_pepper.add(noisy, seed_sp)

    def __repr__(self):
        return (f"MixedNoise(sigma_range={self.gaussian.sigma_range}, "
                f"density_range={self.salt_pepper.density_range})")


def make_noise(kind, sigma_range=(0.5, 0.5), density_range=(0.1, 0.1)):
    """Build a noise model from its name."""
    if kind == "gaussian":
        return GaussianNoise(sigma_range)
    if kind == "salt_pepper":
        return SaltPepperNoise(density_range)
    if kind == "mixed":
        return MixedNoise(sigma_range, density_range)
    raise ValueError(f"unknown noise kind {kind!r}; "
                     "use gaussian, salt_pepper or mixed")
