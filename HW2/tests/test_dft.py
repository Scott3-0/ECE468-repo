"""Check the spectrum edits against their known spatial effects."""

import numpy as np
import pytest

from dft_lab import RECONSTRUCTIONS, DFTExperiment, FourierSpectrum
from dft_lab.grayscale_image import GrayscaleImage


@pytest.fixture
def image():
    rng = np.random.default_rng(468)
    return rng.integers(0, 256, size=(32, 48)).astype(np.float64)


@pytest.fixture
def spectrum(image):
    return FourierSpectrum.from_image(image)


def test_inverse_recovers_image(image, spectrum):
    np.testing.assert_allclose(spectrum.inverse().real, image, atol=1e-9)


def test_unit_magnitude_keeps_phase(spectrum):
    edited = spectrum.with_unit_magnitude()
    np.testing.assert_allclose(edited.magnitude, 1.0)
    np.testing.assert_allclose(edited.phase, spectrum.phase, atol=1e-12)


def test_zero_phase_keeps_magnitude(spectrum):
    edited = spectrum.with_zero_phase()
    np.testing.assert_allclose(edited.phase, 0.0)
    np.testing.assert_allclose(edited.magnitude, spectrum.magnitude)


@pytest.mark.parametrize("edit", [FourierSpectrum.with_unit_magnitude,
                                  FourierSpectrum.with_zero_phase])
def test_edits_give_real_images(spectrum, edit):
    result = edit(spectrum).inverse()
    assert np.abs(result.imag).max() < 1e-9 * np.abs(result.real).max()


def test_modulation_shifts_by_half_period(image, spectrum):
    rows, cols = image.shape
    expected = np.roll(image, (rows // 2, cols // 2), axis=(0, 1))
    result = spectrum.modulated().inverse().real
    np.testing.assert_allclose(result, expected, atol=1e-9)


def test_reflection_reverses_coordinates(image, spectrum):
    rows, cols = image.shape
    x = (-np.arange(rows)) % rows
    y = (-np.arange(cols)) % cols
    expected = image[np.ix_(x, y)]
    result = spectrum.reflected().inverse().real
    np.testing.assert_allclose(result, expected, atol=1e-9)


@pytest.mark.parametrize("name", ["photo", "photo.jpg"])
def test_experiment_saves_numbered_files(tmp_path, image, name):
    input_dir, output_dir = tmp_path / "in", tmp_path / "out"
    input_dir.mkdir()
    GrayscaleImage(image.astype(np.uint8)).save(input_dir / "photo.jpg")
    saved = DFTExperiment(name, input_dir=input_dir,
                          output_dir=output_dir).run()
    assert saved == [output_dir / f"photo{r.index}.jpg"
                     for r in RECONSTRUCTIONS]
    for path in saved:
        assert GrayscaleImage.load(path).pixels.shape == image.shape


def test_experiment_defaults_to_saving_beside_input(tmp_path, image):
    GrayscaleImage(image.astype(np.uint8)).save(tmp_path / "photo.jpg")
    saved = DFTExperiment(tmp_path / "photo").run()
    assert all(path.parent == tmp_path for path in saved)


def test_modulation_on_odd_axis_averages_real_part():
    image = np.random.default_rng(1).random((31, 48))
    result = FourierSpectrum.from_image(image).modulated().inverse().real
    expected = np.roll(image.mean(axis=0), 24)
    np.testing.assert_allclose(result, np.tile(expected, (31, 1)),
                               atol=1e-12)
