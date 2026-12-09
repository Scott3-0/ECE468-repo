"""Per-image MSE and PSNR on raw (unclipped) model outputs."""

from __future__ import annotations

import keras
import numpy as np

from sr.data import SRBatches

MSE_FLOOR = 1e-12


def psnr_from_mse(mse) -> np.ndarray:
    """PSNR_i = -10 log10(max(MSE_i, 1e-12)) for images in [0, 1]."""
    return -10.0 * np.log10(np.maximum(mse, MSE_FLOOR))


class PSNREvaluator:
    """Evaluates a model over a dataset with fixed weights (no updates)."""

    def __init__(self, model: keras.Model) -> None:
        self.model = model

    def per_image_mse(self, batches: SRBatches) -> np.ndarray:
        chunks = []
        for i in range(len(batches)):
            lr, hr = batches[i]
            pred = np.asarray(self.model.predict_on_batch(lr),
                              dtype=np.float64)
            chunks.append(np.mean((pred - hr) ** 2, axis=(1, 2, 3)))
        return np.concatenate(chunks)

    def evaluate(self, batches: SRBatches) -> dict:
        """Mean per-image MSE and arithmetic-mean per-image PSNR."""
        mse = self.per_image_mse(batches)
        return {"mse": float(mse.mean()),
                "psnr": float(psnr_from_mse(mse).mean()),
                "count": int(mse.size)}
