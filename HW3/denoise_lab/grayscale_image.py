"""Loading and saving grayscale images with OpenCV."""

from pathlib import Path

import cv2
import numpy as np

JPEG_QUALITY = 95


class GrayscaleImage:
    """A single-channel image held as a 2-D ``float64`` array."""

    def __init__(self, pixels):
        pixels = np.asarray(pixels, dtype=np.float64)
        if pixels.ndim != 2:
            raise ValueError(f"expected a 2-D image, got shape {pixels.shape}")
        self._pixels = pixels

    @classmethod
    def load(cls, path):
        """Read ``path`` and convert it to the grayscale image ``f(x, y)``.

        The file is read through ``np.fromfile`` and ``cv2.imdecode`` so
        paths with non-ASCII characters also work on Windows.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        data = np.fromfile(path, dtype=np.uint8)
        gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"could not decode image: {path}")
        return cls(gray)

    @property
    def pixels(self):
        """The pixel values as a 2-D ``float64`` array."""
        return self._pixels

    @property
    def shape(self):
        """The image size as ``(rows, columns)``."""
        return self._pixels.shape

    def to_uint8(self):
        """Round and clip the pixels to the 8-bit range ``[0, 255]``."""
        return np.clip(np.rint(self._pixels), 0, 255).astype(np.uint8)

    def save(self, path):
        """Write the image to ``path`` as a JPEG, clipped to 8 bits."""
        path = Path(path)
        ok, encoded = cv2.imencode(
            ".jpg", self.to_uint8(), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise OSError(f"could not encode image for {path}")
        encoded.tofile(path)
