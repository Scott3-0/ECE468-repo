"""Loading and saving grayscale images."""

from pathlib import Path

import numpy as np
from PIL import Image

JPEG_QUALITY = 95


class GrayscaleImage:
    """A single-channel image held as a 2-D array of pixels."""

    def __init__(self, pixels):
        pixels = np.asarray(pixels)
        if pixels.ndim != 2:
            raise ValueError(f"expected a 2-D image, got shape {pixels.shape}")
        self._pixels = pixels

    @classmethod
    def load(cls, path):
        """Read ``path`` and convert it to grayscale ``f(x, y)``."""
        with Image.open(path) as image:
            gray = image.convert("L")
        return cls(np.asarray(gray, dtype=np.float64))

    @property
    def pixels(self):
        """The pixel values as a 2-D array."""
        return self._pixels

    def save(self, path):
        """Write the image to ``path``; pixels must already be 8-bit."""
        if self._pixels.dtype != np.uint8:
            raise TypeError("convert pixels to uint8 before saving")
        Image.fromarray(self._pixels).save(Path(path), quality=JPEG_QUALITY)
