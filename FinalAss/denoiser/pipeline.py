"""tf.data pipelines that turn clean images into (noisy, clean) pairs."""

import numpy as np
import tensorflow as tf


class DenoisingPipeline:
    """Batch clean images and add noise on the fly.

    Training pipelines get a fresh noise sample every epoch (data
    augmentation). Evaluation pipelines use the same noise on every pass.
    """

    def __init__(self, noise_model, batch_size=128, seed=468):
        self.noise_model = noise_model
        self.batch_size = batch_size
        self.seed = seed

    def build(self, images, training=False):
        """Return a dataset of ``(noisy, clean)`` float32 batches."""
        clean = tf.data.Dataset.from_tensor_slices(
            np.asarray(images, dtype=np.float32))
        if training:
            clean = clean.shuffle(len(images), seed=self.seed,
                                  reshuffle_each_iteration=True)
        clean = clean.batch(self.batch_size)
        seeds = tf.data.Dataset.random(
            seed=self.seed, rerandomize_each_iteration=training).batch(2)
        pairs = tf.data.Dataset.zip((clean, seeds)).map(
            lambda batch, seed: (self.noise_model(batch, seed), batch),
            num_parallel_calls=tf.data.AUTOTUNE)
        return pairs.prefetch(tf.data.AUTOTUNE)

    def noisy_copy(self, images):
        """Return a NumPy array of repeatable noisy versions of ``images``."""
        return np.concatenate([noisy.numpy() for noisy, _ in
                               self.build(images, training=False)])
