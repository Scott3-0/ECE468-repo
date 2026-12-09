"""Noise model and pipeline tests."""

import numpy as np
import pytest

from denoiser.noise import (GaussianNoise, MixedNoise, SaltPepperNoise,
                            make_noise)
from denoiser.pipeline import DenoisingPipeline

SEED = (1, 2)


@pytest.fixture
def gray():
    return np.full((64, 28, 28, 1), 0.5, dtype=np.float32)


def test_gaussian_std_and_range(gray):
    noisy = GaussianNoise((0.1, 0.1))(gray, SEED).numpy()
    assert noisy.min() >= 0.0 and noisy.max() <= 1.0
    assert np.std(noisy - gray) == pytest.approx(0.1, rel=0.05)


def test_salt_pepper_density(gray):
    noisy = SaltPepperNoise((0.2, 0.2))(gray, SEED).numpy()
    changed = np.mean(noisy != 0.5)
    assert changed == pytest.approx(0.2, abs=0.01)
    assert set(np.unique(noisy)) <= {0.0, 0.5, 1.0}


def test_same_seed_same_noise(gray):
    noise = MixedNoise()
    np.testing.assert_array_equal(noise(gray, SEED), noise(gray, SEED))
    assert not np.array_equal(noise(gray, SEED), noise(gray, (3, 4)))


def test_make_noise():
    assert isinstance(make_noise("gaussian"), GaussianNoise)
    assert isinstance(make_noise("salt_pepper"), SaltPepperNoise)
    assert isinstance(make_noise("mixed"), MixedNoise)
    with pytest.raises(ValueError):
        make_noise("speckle")


def test_pipeline_pairs_and_repeatability(gray):
    pipeline = DenoisingPipeline(GaussianNoise((0.3, 0.3)), batch_size=16)
    batches = list(pipeline.build(gray))
    assert len(batches) == 4
    noisy, clean = batches[0]
    assert noisy.shape == clean.shape == (16, 28, 28, 1)
    np.testing.assert_array_equal(clean, gray[:16])
    np.testing.assert_array_equal(pipeline.noisy_copy(gray),
                                  pipeline.noisy_copy(gray))


def test_training_pipeline_changes_noise_each_epoch(gray):
    dataset = DenoisingPipeline(GaussianNoise((0.3, 0.3)),
                                batch_size=64).build(gray, training=True)
    first = next(iter(dataset))[0].numpy()
    second = next(iter(dataset))[0].numpy()
    assert not np.array_equal(first, second)
