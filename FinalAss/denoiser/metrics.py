"""Image quality metrics for images scaled to [0, 1]."""

import numpy as np
import tensorflow as tf


def psnr(y_true, y_pred):
    """Mean PSNR in dB over a batch (usable as a Keras metric)."""
    return tf.reduce_mean(tf.image.psnr(y_true, y_pred, max_val=1.0))


def ssim(y_true, y_pred):
    """Mean SSIM over a batch (usable as a Keras metric)."""
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


class ImageQuality:
    """MSE, PSNR and SSIM of a set of images against their references.

    Values are averaged per image, so PSNR is the mean of per-image PSNR.
    """

    def __init__(self, batch_size=1000):
        self.batch_size = batch_size

    def __call__(self, reference, estimate):
        reference = np.asarray(reference, dtype=np.float32)
        estimate = np.asarray(estimate, dtype=np.float32)
        if reference.shape != estimate.shape:
            raise ValueError(f"shape mismatch {reference.shape} "
                             f"vs {estimate.shape}")
        mse, psnr_db, ssim_val = [], [], []
        for start in range(0, len(reference), self.batch_size):
            ref = reference[start:start + self.batch_size]
            est = estimate[start:start + self.batch_size]
            mse.append(np.mean((ref - est) ** 2, axis=(1, 2, 3)))
            psnr_db.append(tf.image.psnr(ref, est, max_val=1.0).numpy())
            ssim_val.append(tf.image.ssim(ref, est, max_val=1.0).numpy())
        return {
            "mse": float(np.mean(np.concatenate(mse))),
            "psnr_db": float(np.mean(np.concatenate(psnr_db))),
            "ssim": float(np.mean(np.concatenate(ssim_val))),
        }
