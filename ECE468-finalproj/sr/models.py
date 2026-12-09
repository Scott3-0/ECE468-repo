"""Baseline, Net1 and Net2 super-resolution networks."""

from __future__ import annotations

import keras
from keras import layers

from sr.layers import BicubicUpsample, PixelShuffle

HR_SIZE = 256


class ModelFactory:
    """Builds a named network for a given upscaling factor."""

    MODEL_NAMES = ("Baseline", "Net1", "Net2")

    def __init__(self, scale: int) -> None:
        self.scale = scale
        self.lr_size = HR_SIZE // scale

    def build(self, name: str) -> keras.Model:
        builders = {
            "Baseline": self.baseline,
            "Net1": self.net1,
            "Net2": self.net2,
        }
        if name not in builders:
            raise ValueError(f"Unknown model {name!r}; use {self.MODEL_NAMES}")
        return builders[name]()

    # Helpers -------------------------------------------------------------
    def _input(self) -> keras.Input:
        return keras.Input(shape=(self.lr_size, self.lr_size, 1), name="lr")

    @staticmethod
    def _conv(x, filters: int, kernel: int = 3, activation="relu",
              name: str | None = None):
        return layers.Conv2D(filters, kernel, strides=1, padding="same",
                             activation=activation, name=name)(x)

    def _reconstruct(self, x):
        """Linear conv to s^2 channels, then pixel shuffle to 256x256."""
        x = self._conv(x, self.scale ** 2, 3, activation=None,
                       name="recon_conv")
        return PixelShuffle(self.scale, name="pixel_shuffle")(x)

    # Networks ------------------------------------------------------------
    def baseline(self) -> keras.Model:
        """Exact reference Baseline from the assignment."""
        inp = self._input()
        x = self._conv(inp, 64, 5, name="conv1")
        x = self._conv(x, 64, 3, name="conv2")
        x = self._conv(x, 32, 3, name="conv3")
        out = self._reconstruct(x)
        return keras.Model(inp, out, name=f"Baseline_s{self.scale}")

    def net1(self) -> keras.Model:
        """Deeper plain CNN: Baseline with five 64-channel 3x3 layers."""
        inp = self._input()
        x = self._conv(inp, 64, 5, name="conv1")
        for i in range(2, 7):
            x = self._conv(x, 64, 3, name=f"conv{i}")
        x = self._conv(x, 32, 3, name="conv7")
        out = self._reconstruct(x)
        return keras.Model(inp, out, name=f"Net1_s{self.scale}")

    def net2(self) -> keras.Model:
        """Two-level encoder-decoder with skips and a bicubic residual."""
        inp = self._input()

        e1 = self._conv(inp, 64, 5, name="enc1_conv1")
        e1 = self._conv(e1, 64, 3, name="enc1_conv2")
        x = layers.MaxPooling2D(2, name="pool1")(e1)

        e2 = self._conv(x, 128, 3, name="enc2_conv1")
        e2 = self._conv(e2, 128, 3, name="enc2_conv2")
        x = layers.MaxPooling2D(2, name="pool2")(e2)

        x = self._conv(x, 256, 3, name="bott_conv1")
        x = self._conv(x, 256, 3, name="bott_conv2")

        x = layers.Conv2DTranspose(128, 3, strides=2, padding="same",
                                   activation="relu", name="up2")(x)
        x = layers.Concatenate(name="skip2")([x, e2])
        x = self._conv(x, 128, 3, name="dec2_conv1")
        x = self._conv(x, 128, 3, name="dec2_conv2")

        x = layers.Conv2DTranspose(64, 3, strides=2, padding="same",
                                   activation="relu", name="up1")(x)
        x = layers.Concatenate(name="skip1")([x, e1])
        x = self._conv(x, 64, 3, name="dec1_conv1")
        x = self._conv(x, 64, 3, name="dec1_conv2")

        residual = self._reconstruct(x)
        bicubic = BicubicUpsample(self.scale, name="bicubic")(inp)
        out = layers.Add(name="global_residual")([residual, bicubic])
        return keras.Model(inp, out, name=f"Net2_s{self.scale}")
