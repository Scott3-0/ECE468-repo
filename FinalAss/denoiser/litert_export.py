"""Export the trained denoiser to LiteRT and run it with LiteRT.

LiteRT is Google's successor to TensorFlow Lite. Nothing here uses the
deprecated ``tf.lite`` API:

* Export: Keras 3 ``model.export(path, format="litert")``.
* Quantization: ``ai-edge-quantizer`` (dynamic int8 weights, float
  activations), applied to the exported float model.
* Inference: the LiteRT interpreter, ``ai_edge_litert.interpreter``.
  (LiteRT's newer ``CompiledModel`` API does not resize its output
  buffers when the batch size changes in ai-edge-litert 2.3, so the
  interpreter is used for variable batch sizes.)

LiteRT models keep the ``.tflite`` file extension (same FlatBuffer
format).
"""

from pathlib import Path

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import quantizer, recipe


class LiteRTExporter:
    """Write float32 and dynamic int8 quantized LiteRT models."""

    def __init__(self, model, image_shape=(28, 28, 1)):
        self.model = model
        self.image_shape = image_shape

    def export(self, path):
        """Save the float32 LiteRT model. Returns the file size in bytes."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        signature = [tf.TensorSpec((None, *self.image_shape), tf.float32,
                                   name="noisy")]
        self.model.export(str(path), format="litert",
                          input_signature=signature, verbose=False)
        return path.stat().st_size

    @staticmethod
    def quantize(float_path, quant_path):
        """Quantize weights to int8 with ai-edge-quantizer.

        Activations stay float32, so no calibration data is needed.
        Returns the file size in bytes.
        """
        quant_path = Path(quant_path)
        qt = quantizer.Quantizer(str(float_path))
        qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        qt.quantize().export_model(str(quant_path), overwrite=True)
        return quant_path.stat().st_size


class LiteRTDenoiser:
    """Run a LiteRT denoiser on NumPy batches."""

    def __init__(self, model_path, batch_size=256):
        self.model_path = Path(model_path)
        self.batch_size = batch_size
        self.interpreter = Interpreter(model_path=str(self.model_path))
        self._input = self.interpreter.get_input_details()[0]["index"]
        self._output = self.interpreter.get_output_details()[0]["index"]
        self._batch = None

    def _resize(self, batch, image_shape):
        if batch != self._batch:
            self.interpreter.resize_tensor_input(
                self._input, [batch, *image_shape])
            self.interpreter.allocate_tensors()
            self._batch = batch

    def predict(self, images):
        """Denoise ``images`` of shape (N, 28, 28, 1), float32 in [0, 1]."""
        images = np.asarray(images, dtype=np.float32)
        outputs = []
        for start in range(0, len(images), self.batch_size):
            chunk = images[start:start + self.batch_size]
            self._resize(len(chunk), images.shape[1:])
            self.interpreter.set_tensor(self._input, chunk)
            self.interpreter.invoke()
            outputs.append(self.interpreter.get_tensor(self._output).copy())
        return np.concatenate(outputs)
