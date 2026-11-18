"""Checks for the HW3 noise models, filters and experiment."""

import numpy as np
import pytest

from denoise_lab import (AdaptiveLocalFilter, DenoiseExperiment,
                         GaussianFilter, GaussianNoise, GrayscaleImage,
                         LocalStatistics, PixelSaltPepperNoise, SpatialKernel)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def image(rng):
    return rng.uniform(0.0, 255.0, size=(40, 56))


def test_gaussian_noise_statistics(rng):
    noise = GaussianNoise(10.0, 1024.0).sample((400, 400), rng)
    assert noise.mean() == pytest.approx(10.0, abs=0.3)
    assert noise.var() == pytest.approx(1024.0, rel=0.02)


def test_salt_pepper_values_follow_rule(rng, image):
    s = PixelSaltPepperNoise().apply(image, rng)
    is_salt = s == 255.0
    is_pepper = s == 0.0
    is_kept = s == image
    assert np.all(is_salt | is_pepper | is_kept)


def test_salt_pepper_probabilities_and_moments(rng):
    f = np.full((300, 300), 100.0)
    model = PixelSaltPepperNoise()
    p_pepper, p_keep, p_salt = model.probabilities(f)
    assert np.allclose(p_pepper + p_keep + p_salt, 1.0)

    s = model.apply(f, rng)
    assert np.mean(s == 255.0) == pytest.approx(p_salt[0, 0], abs=0.01)
    assert np.mean(s == 0.0) == pytest.approx(p_pepper[0, 0], abs=0.01)
    assert s.mean() == pytest.approx(model.mean(f)[0, 0], rel=0.02)
    assert s.var() == pytest.approx(model.variance(f)[0, 0], rel=0.03)


def test_salt_pepper_variance_matches_definition(image):
    model = PixelSaltPepperNoise()
    p0, pf, p255 = model.probabilities(image)
    mu = 0.0 * p0 + image * pf + 255.0 * p255
    expected = (mu ** 2 * p0 + (image - mu) ** 2 * pf
                + (255.0 - mu) ** 2 * p255)
    assert np.allclose(model.mean(image), mu)
    assert np.allclose(model.variance(image), expected)


def test_salt_pepper_variance_is_zero_at_extremes():
    model = PixelSaltPepperNoise()
    assert np.allclose(model.variance(np.array([[0.0, 255.0]])), 0.0)


@pytest.mark.parametrize("size", [3, 7])
def test_gaussian_kernel_is_normalized_and_symmetric(size):
    kernel = GaussianFilter(size, 1.0).kernel
    assert kernel.shape == (size, size)
    assert kernel.sum() == pytest.approx(1.0)
    assert np.allclose(kernel, kernel.T)
    assert kernel.argmax() == (size * size) // 2


def test_gaussian_filter_preserves_constant():
    flat = np.full((20, 30), 42.0)
    assert np.allclose(GaussianFilter(7, 1.0).apply(flat), 42.0)


def test_gaussian_filter_rejects_even_size():
    with pytest.raises(ValueError):
        GaussianFilter(4, 1.0)


def test_local_statistics_match_brute_force(image):
    mean, var = LocalStatistics(3).compute(image)
    window = image[10:13, 20:23]
    assert mean[11, 21] == pytest.approx(window.mean())
    assert var[11, 21] == pytest.approx(window.var())


def test_adaptive_filter_flat_region_is_safe():
    flat = np.full((10, 10), 7.0)
    out = AdaptiveLocalFilter(noise_variance=1024.0).apply(flat)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, 7.0)


def test_adaptive_filter_zero_noise_is_identity(image):
    out = AdaptiveLocalFilter(noise_variance=0.0).apply(image)
    assert np.allclose(out, image)


def test_adaptive_filter_large_noise_gives_local_mean(image):
    mean, _ = LocalStatistics(3).compute(image)
    out = AdaptiveLocalFilter(noise_variance=1e12).apply(image)
    assert np.allclose(out, mean)


def test_problem1_variances():
    h = SpatialKernel("h", np.array([[1, 2, 1], [0, 0, 0],
                                     [-1, -2, -1]]) / 8.0)
    w = SpatialKernel("w", np.array([[0, 1, 0], [1, 4, 1],
                                     [0, 1, 0]]) / 8.0)
    assert h.output_noise_variance(1.0) == pytest.approx(3 / 16)
    assert w.output_noise_variance(1.0) == pytest.approx(5 / 16)
    assert h.dc_gain == pytest.approx(0.0)
    assert w.dc_gain == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    assert h.empirical_noise_variance(rng=rng) == pytest.approx(3 / 16,
                                                                rel=0.03)
    assert w.empirical_noise_variance(rng=rng) == pytest.approx(5 / 16,
                                                                rel=0.03)


def test_experiment_writes_all_outputs(tmp_path, image):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    GrayscaleImage(image).save(in_dir / "pic.jpg")

    results = DenoiseExperiment("pic", input_dir=in_dir, output_dir=out_dir,
                                seed=3).run()

    assert list(results.images) == list(DenoiseExperiment.SUFFIXES)
    for suffix in DenoiseExperiment.SUFFIXES:
        saved = GrayscaleImage.load(out_dir / f"pic{suffix}.jpg")
        assert saved.shape == image.shape


def test_experiment_is_reproducible_with_seed(image):
    first = DenoiseExperiment("x", seed=5).denoise(image)
    second = DenoiseExperiment("x", seed=5).denoise(image)
    for suffix in DenoiseExperiment.SUFFIXES:
        assert np.array_equal(first.images[suffix], second.images[suffix])
