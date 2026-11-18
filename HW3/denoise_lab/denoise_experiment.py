"""The HW3 experiment: corrupt an image two ways, then denoise it."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .filters import AdaptiveLocalFilter, GaussianFilter
from .grayscale_image import GrayscaleImage
from .noise import GaussianNoise, PixelSaltPepperNoise

GAUSSIAN_NOISY = "GNoise"
SALT_PEPPER_NOISY = "SPNoise"


def psnr(reference, image, peak=255.0):
    """Peak signal-to-noise ratio of ``image`` against ``reference`` (dB).

    Both are rounded and clipped to 8 bits first, as they are when saved.
    """
    ref = GrayscaleImage(reference).to_uint8().astype(np.float64)
    img = GrayscaleImage(image).to_uint8().astype(np.float64)
    mse = np.mean((ref - img) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(peak ** 2 / mse))


@dataclass
class DenoiseResults:
    """The clean image and every named output, in assignment order."""

    clean: np.ndarray
    images: dict = field(default_factory=dict)

    def psnr_table(self):
        """Map each output suffix to its PSNR against the clean image."""
        return {suffix: psnr(self.clean, image)
                for suffix, image in self.images.items()}


class DenoiseExperiment:
    """Runs all of HW3 Problem 2 for one input image.

    For ``filename.jpg`` the outputs are saved as ``filename<suffix>.jpg``
    in ``output_dir`` (or beside the input when no ``output_dir`` is
    given), with the suffixes listed in :attr:`SUFFIXES`.
    """

    SUFFIXES = (
        GAUSSIAN_NOISY,
        SALT_PEPPER_NOISY,
        GAUSSIAN_NOISY + "GFilter3",
        SALT_PEPPER_NOISY + "GFilter3",
        GAUSSIAN_NOISY + "GFilter7",
        SALT_PEPPER_NOISY + "GFilter7",
        GAUSSIAN_NOISY + "AFilter",
        SALT_PEPPER_NOISY + "AFilter",
    )

    def __init__(self, filename, input_dir=None, output_dir=None, seed=None,
                 gaussian_noise=None, salt_pepper_noise=None):
        self.filename = Path(filename)
        self.input_dir = Path(input_dir) if input_dir else None
        self.output_dir = Path(output_dir) if output_dir else None
        self.rng = np.random.default_rng(seed)
        self.gaussian_noise = gaussian_noise or GaussianNoise(10.0, 1024.0)
        self.salt_pepper_noise = salt_pepper_noise or PixelSaltPepperNoise()

    @property
    def input_path(self):
        """The input file; ``.jpg`` is assumed when there is no suffix.

        A name is used as given if it exists, otherwise it is looked up in
        ``input_dir``.
        """
        path = self.filename
        if not path.suffix:
            path = path.with_suffix(".jpg")
        if not path.exists() and self.input_dir is not None:
            path = self.input_dir / path.name
        return path

    def output_path(self, suffix):
        """Where the output with the given ``suffix`` is written."""
        folder = self.output_dir or self.input_path.parent
        return folder / f"{self.input_path.stem}{suffix}.jpg"

    def denoise(self, clean):
        """Corrupt ``clean`` and denoise it; no file I/O.

        All math is done in floating point on the unclipped noisy images,
        so the Gaussian noise really has variance 1024 when the adaptive
        filter assumes it. Images are clipped to 8 bits only on saving.
        """
        clean = np.asarray(clean, dtype=np.float64)
        noisy = {
            GAUSSIAN_NOISY: self.gaussian_noise.apply(clean, self.rng),
            SALT_PEPPER_NOISY: self.salt_pepper_noise.apply(clean, self.rng),
        }
        adaptive = {
            GAUSSIAN_NOISY: AdaptiveLocalFilter(
                self.gaussian_noise.variance(clean)),
            SALT_PEPPER_NOISY: AdaptiveLocalFilter(
                self.salt_pepper_noise.variance(clean)),
        }
        smoothing = {"GFilter3": GaussianFilter(3, 1.0),
                     "GFilter7": GaussianFilter(7, 1.0)}

        results = DenoiseResults(clean=clean)
        results.images.update(noisy)
        for name, image_filter in smoothing.items():
            for kind, image in noisy.items():
                results.images[kind + name] = image_filter.apply(image)
        for kind, image in noisy.items():
            results.images[kind + "AFilter"] = adaptive[kind].apply(image)

        results.images = {suffix: results.images[suffix]
                          for suffix in self.SUFFIXES}
        return results

    def run(self):
        """Load the input, compute every output, and save all eight."""
        clean = GrayscaleImage.load(self.input_path).pixels
        results = self.denoise(clean)
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix, image in results.images.items():
            GrayscaleImage(image).save(self.output_path(suffix))
        return results
