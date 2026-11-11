"""Run the four HW2 inverse-DFT reconstructions on one image."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .fourier_spectrum import FourierSpectrum
from .grayscale_image import GrayscaleImage
from .intensity_mapping import (ClipMapper, IntensityMapper, LogMapper,
                                PercentileMapper)

DEFAULT_EXTENSION = ".jpg"


@dataclass(frozen=True)
class Reconstruction:
    """One edited spectrum ``F_k(u, v)`` and how to save its inverse."""

    index: int
    description: str
    edit: Callable[[FourierSpectrum], FourierSpectrum]
    mapper: IntensityMapper

    def apply(self, spectrum):
        """Return ``f_k(x, y)``, the inverse DFT of ``F_k``, as 8 bits.

        Only the real part is kept. ``f_1``, ``f_2`` and ``f_4`` are
        real up to round-off. ``f_3`` is real only when ``M`` and ``N``
        are even; along an odd axis ``(-1)^u`` is not a whole-pixel
        shift, and the real part reduces to that line's mean.
        """
        spatial = self.edit(spectrum).inverse().real
        return GrayscaleImage(self.mapper.to_uint8(spatial))


RECONSTRUCTIONS = (
    Reconstruction(1, "phase only: |F(u, v)| = 1",
                   FourierSpectrum.with_unit_magnitude, PercentileMapper()),
    Reconstruction(2, "magnitude only: Phi(u, v) = 0",
                   FourierSpectrum.with_zero_phase, LogMapper()),
    Reconstruction(3, "F(u, v) (-1)^(u + v)",
                   FourierSpectrum.modulated, ClipMapper()),
    Reconstruction(4, "F(-u, -v)",
                   FourierSpectrum.reflected, ClipMapper()),
)


class DFTExperiment:
    """Transform one image and save each reconstruction.

    For input ``name.jpg`` the results are ``name1.jpg`` through
    ``name4.jpg`` in ``output_dir``. ``filename`` is used as given if
    it exists; otherwise it is looked up in ``input_dir``.
    """

    def __init__(self, filename, input_dir=None, output_dir=None,
                 reconstructions=RECONSTRUCTIONS):
        source = Path(filename)
        if not source.suffix:
            source = source.with_suffix(DEFAULT_EXTENSION)
        if not source.exists() and input_dir is not None:
            source = Path(input_dir) / source
        self.source = source
        self.output_dir = (Path(output_dir) if output_dir is not None
                           else source.parent)
        self.reconstructions = reconstructions

    def output_path(self, reconstruction):
        """Return where ``reconstruction``'s result is saved."""
        name = f"{self.source.stem}{reconstruction.index}{DEFAULT_EXTENSION}"
        return self.output_dir / name

    def run(self):
        """Compute and save every reconstruction; return the paths."""
        image = GrayscaleImage.load(self.source)
        spectrum = FourierSpectrum.from_image(image.pixels)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for reconstruction in self.reconstructions:
            path = self.output_path(reconstruction)
            reconstruction.apply(spectrum).save(path)
            saved.append(path)
        return saved
