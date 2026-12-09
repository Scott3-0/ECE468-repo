"""Loading the fixed HDF5 image pairs and batching them for Keras."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import keras
import numpy as np


def to_float(images: np.ndarray) -> np.ndarray:
    """uint8 (N, H, W) -> float32 (N, H, W, 1) in [0, 1]."""
    return images.astype(np.float32)[..., None] / 255.0


class SRBatches(keras.utils.PyDataset):
    """Batches of (lr, hr) float32 pairs, optionally reshuffled each epoch."""

    def __init__(self, lr: np.ndarray, hr: np.ndarray, batch_size: int,
                 shuffle: bool = False, seed: int | None = None) -> None:
        super().__init__()
        self.lr = lr
        self.hr = hr
        self.batch_size = batch_size
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)
        self._order = np.arange(len(hr))
        if shuffle:
            self._rng.shuffle(self._order)

    def __len__(self) -> int:
        return math.ceil(len(self._order) / self.batch_size)

    def __getitem__(self, index: int):
        start = index * self.batch_size
        idx = np.sort(self._order[start:start + self.batch_size])
        return to_float(self.lr[idx]), to_float(self.hr[idx])

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self._rng.shuffle(self._order)


class SRSplit:
    """One split (train or test) of LR/HR pairs at a given scale.

    Images stay in memory as uint8 (N, H, W) and are converted to float32
    in [0, 1] one batch at a time, to save RAM.
    """

    def __init__(self, h5_path: Path, group: str, scale: int) -> None:
        if not h5_path.exists():
            raise FileNotFoundError(
                f"{h5_path} not found. Run build_bsds500_sr_pairs.py first."
            )
        with h5py.File(h5_path, "r") as handle:
            self.hr = handle[f"{group}/hr"][...]
            self.lr = handle[f"{group}/lr_s{scale}"][...]
        if len(self.hr) != len(self.lr):
            raise ValueError(f"LR/HR count mismatch in {h5_path}")
        self.scale = scale

    def __len__(self) -> int:
        return len(self.hr)

    def batches(self, batch_size: int, shuffle: bool = False,
                seed: int | None = None) -> SRBatches:
        return SRBatches(self.lr, self.hr, batch_size, shuffle, seed)

    def examples(self, indices) -> tuple[np.ndarray, np.ndarray]:
        """Selected (lr, hr) pairs as float32 arrays of shape (k, H, W, 1)."""
        idx = list(indices)
        return to_float(self.lr[idx]), to_float(self.hr[idx])


class SRDataset:
    """Training and validation splits for one scale."""

    def __init__(self, train_file: Path, test_file: Path,
                 scale: int) -> None:
        self.scale = scale
        self.train = SRSplit(train_file, "train", scale)
        self.val = SRSplit(test_file, "test", scale)

    def __repr__(self) -> str:
        return (f"SRDataset(scale={self.scale}, train={len(self.train)}, "
                f"val={len(self.val)})")
