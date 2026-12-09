"""Custom Keras layers (backend-agnostic keras.ops only).

Registered so saved .keras checkpoints reload with keras.models.load_model
once the sr package has been imported.
"""

from __future__ import annotations

import keras
import numpy as np
from keras import ops


@keras.saving.register_keras_serializable(package="sr")
class PixelShuffle(keras.layers.Layer):
    """Depth-to-space: (h, w, s*s*C) -> (s*h, s*w, C), channels last."""

    def __init__(self, scale: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scale = int(scale)

    def call(self, inputs):
        s = self.scale
        _, height, width, channels = inputs.shape
        out_ch = channels // (s * s)
        x = ops.reshape(inputs, (-1, height, width, s, s, out_ch))
        x = ops.transpose(x, (0, 1, 3, 2, 4, 5))
        return ops.reshape(x, (-1, height * s, width * s, out_ch))

    def compute_output_shape(self, input_shape):
        batch, height, width, channels = input_shape
        s = self.scale
        return (batch, height * s, width * s, channels // (s * s))

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"scale": self.scale})
        return config


def _keys_cubic(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Keys cubic convolution kernel (a = -0.5, as in PIL bicubic)."""
    x = np.abs(x)
    near = (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1
    far = a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a
    return np.where(x <= 1.0, near, np.where(x < 2.0, far, 0.0))


def bicubic_kernel(scale: int) -> np.ndarray:
    """(5, 5, 1, s*s) conv kernel: one 2-D bicubic filter per sub-pixel.

    Output pixel (s*i + p) samples source coordinate i + d_p with
    d_p = (p + 0.5) / s - 0.5 (half-pixel centers), using taps i-2..i+2.
    Channel order dy*s + dx matches PixelShuffle.
    """
    taps = np.arange(-2, 3)
    phase = (np.arange(scale) + 0.5) / scale - 0.5
    w1d = _keys_cubic(phase[:, None] - taps[None, :])          # (s, 5)
    w1d /= w1d.sum(axis=1, keepdims=True)
    kernel = np.einsum("yi,xj->ijyx", w1d, w1d)                  # (5,5,s,s)
    return kernel.reshape(5, 5, 1, scale * scale).astype(np.float32)


@keras.saving.register_keras_serializable(package="sr")
class BicubicUpsample(keras.layers.Layer):
    """Fixed (non-trainable) bicubic upsampling of a 1-channel image.

    A constant 5x5 convolution produces the s*s sub-pixel phases, then
    PixelShuffle interleaves them. Borders use edge replication.
    """

    def __init__(self, scale: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scale = int(scale)
        self._kernel = bicubic_kernel(self.scale)
        self._shuffle = PixelShuffle(self.scale)

    @staticmethod
    def _edge_pad(x, width: int = 2):
        """Replicate border rows/columns (backend-agnostic edge padding)."""
        top, bottom = x[:, :1], x[:, -1:]
        x = ops.concatenate([top] * width + [x] + [bottom] * width, axis=1)
        left, right = x[:, :, :1], x[:, :, -1:]
        return ops.concatenate([left] * width + [x] + [right] * width,
                               axis=2)

    def call(self, inputs):
        padded = self._edge_pad(inputs)
        kernel = ops.convert_to_tensor(self._kernel, dtype=inputs.dtype)
        phases = ops.conv(padded, kernel, strides=1, padding="valid")
        return self._shuffle(phases)

    def compute_output_shape(self, input_shape):
        batch, height, width, channels = input_shape
        s = self.scale
        return (batch, height * s, width * s, channels)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"scale": self.scale})
        return config
