"""Super-resolution package for ECE 468 Final Project 2.

Keras 3 on the PyTorch backend.
The backend must be chosen before Keras is first imported, so it is set
here and checked again in sr.runtime.
"""

import os

os.environ["KERAS_BACKEND"] = "torch"

__all__ = [
    "config",
    "data",
    "experiments",
    "layers",
    "metrics",
    "models",
    "plotting",
    "runtime",
    "trainer",
]
