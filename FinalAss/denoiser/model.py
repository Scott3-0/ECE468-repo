"""Convolutional denoising autoencoder with U-Net style skip connections."""

import keras
from keras import layers


class DenoisingAutoencoder:
    """Builds the Keras model that maps a noisy image to a clean one.

    Encoder: two conv blocks, each followed by 2x2 max pooling
    (28 -> 14 -> 7). Bottleneck: one conv block at 7x7. Decoder: two
    transposed-conv upsampling steps, each concatenated with the encoder
    features at the same size, then a conv block. A 1x1 conv with a
    sigmoid gives pixels in [0, 1].
    """

    def __init__(self, input_shape=(28, 28, 1), base_filters=32):
        self.input_shape = input_shape
        self.base_filters = base_filters

    @staticmethod
    def conv_block(x, filters, name):
        """Two 3x3 Conv -> BatchNorm -> ReLU layers."""
        for i in (1, 2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                              name=f"{name}_conv{i}")(x)
            x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
            x = layers.ReLU(name=f"{name}_relu{i}")(x)
        return x

    def build(self):
        f = self.base_filters
        inputs = keras.Input(shape=self.input_shape, name="noisy")

        enc1 = self.conv_block(inputs, f, "enc1")                 # 28x28
        x = layers.MaxPooling2D(name="pool1")(enc1)               # 14x14
        enc2 = self.conv_block(x, 2 * f, "enc2")
        x = layers.MaxPooling2D(name="pool2")(enc2)               # 7x7

        x = self.conv_block(x, 4 * f, "bottleneck")

        x = layers.Conv2DTranspose(2 * f, 2, strides=2, name="up2")(x)
        x = layers.Concatenate(name="skip2")([x, enc2])          # 14x14
        x = self.conv_block(x, 2 * f, "dec2")
        x = layers.Conv2DTranspose(f, 2, strides=2, name="up1")(x)
        x = layers.Concatenate(name="skip1")([x, enc1])          # 28x28
        x = self.conv_block(x, f, "dec1")

        outputs = layers.Conv2D(self.input_shape[-1], 1,
                                activation="sigmoid", name="clean")(x)
        return keras.Model(inputs, outputs, name="denoising_autoencoder")
