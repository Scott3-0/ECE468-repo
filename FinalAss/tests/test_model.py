"""Model shape, metric and LiteRT round-trip tests (untrained model)."""

import numpy as np
import pytest

from denoiser.metrics import ImageQuality
from denoiser.model import DenoisingAutoencoder
from denoiser.litert_export import LiteRTDenoiser, LiteRTExporter


@pytest.fixture(scope="module")
def model():
    return DenoisingAutoencoder(base_filters=8).build()


@pytest.fixture
def images():
    rng = np.random.default_rng(0)
    return rng.random((5, 28, 28, 1), dtype=np.float32)


def test_output_shape_and_range(model, images):
    out = model.predict(images, verbose=0)
    assert out.shape == images.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_image_quality_identical(images):
    quality = ImageQuality()(images, images)
    assert quality["mse"] == 0.0
    assert quality["ssim"] == pytest.approx(1.0)


def test_image_quality_known_mse():
    ref = np.zeros((2, 28, 28, 1), dtype=np.float32)
    est = ref + 0.1
    quality = ImageQuality()(ref, est)
    assert quality["mse"] == pytest.approx(0.01)
    assert quality["psnr_db"] == pytest.approx(20.0, abs=1e-3)


def test_litert_float_matches_keras(model, images, tmp_path):
    path = tmp_path / "model.tflite"
    assert LiteRTExporter(model).export(path) > 0
    runner = LiteRTDenoiser(path, batch_size=2)  # exercises resizing
    np.testing.assert_allclose(runner.predict(images),
                               model.predict(images, verbose=0), atol=1e-4)


def test_litert_quantized_close_to_keras(model, images, tmp_path):
    float_path = tmp_path / "model.tflite"
    quant_path = tmp_path / "model_quant.tflite"
    exporter = LiteRTExporter(model)
    float_size = exporter.export(float_path)
    assert exporter.quantize(float_path, quant_path) < float_size
    output = LiteRTDenoiser(quant_path).predict(images)
    np.testing.assert_allclose(output, model.predict(images, verbose=0),
                               atol=0.05)
