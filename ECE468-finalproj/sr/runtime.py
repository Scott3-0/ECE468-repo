"""Backend and device checks shared by the scripts."""

from __future__ import annotations

import keras
import torch


def configure_backend(verbose: bool = True) -> str:
    """Confirm Keras runs on PyTorch and report the device in use."""
    backend = keras.backend.backend()
    if backend != "torch":
        raise RuntimeError(
            f"Keras backend is {backend!r}, expected 'torch'. Import sr or "
            "scripts/_bootstrap.py before keras, or set KERAS_BACKEND=torch."
        )
    if torch.cuda.is_available():
        device = f"cuda ({torch.cuda.get_device_name(0)})"
    else:
        device = "cpu (no CUDA GPU found, slow)"
    if verbose:
        print(f"Keras {keras.__version__} on PyTorch {torch.__version__}, "
              f"device: {device}", flush=True)
    return device
