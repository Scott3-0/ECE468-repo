"""Map real-valued results onto 8-bit gray levels for saving."""

from abc import ABC, abstractmethod

import numpy as np


class IntensityMapper(ABC):
    """Convert a real-valued array to a ``uint8`` image."""

    @abstractmethod
    def to_uint8(self, values):
        """Return ``values`` as an 8-bit image of the same shape."""

    @staticmethod
    def _round_and_clip(values):
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)


class ClipMapper(IntensityMapper):
    """Keep values as gray levels, clipping anything outside [0, 255].

    Suits results that should land in the input's own intensity range.
    """

    def to_uint8(self, values):
        return self._round_and_clip(values)


class MinMaxMapper(IntensityMapper):
    """Linearly rescale values so they span [0, 255]."""

    def to_uint8(self, values):
        values = np.asarray(values, dtype=np.float64)
        low, high = values.min(), values.max()
        if high == low:
            return np.zeros(values.shape, dtype=np.uint8)
        return self._round_and_clip((values - low) * 255.0 / (high - low))


class PercentileMapper(IntensityMapper):
    """Stretch the ``low``-``high`` percentile range to [0, 255].

    A few extreme values would otherwise squeeze everything else into
    a narrow band of grays; values outside the range are clipped.
    """

    def __init__(self, low=1.0, high=99.0):
        self.low = low
        self.high = high

    def to_uint8(self, values):
        values = np.asarray(values, dtype=np.float64)
        low, high = np.percentile(values, (self.low, self.high))
        if high == low:
            return MinMaxMapper().to_uint8(values)
        return self._round_and_clip((values - low) * 255.0 / (high - low))


class LogMapper(MinMaxMapper):
    """Rescale ``log(1 + |values|)`` to [0, 255].

    For results whose dynamic range is too wide to see linearly, such
    as a reconstruction dominated by one huge DC term.
    """

    def to_uint8(self, values):
        return super().to_uint8(np.log1p(np.abs(values)))
