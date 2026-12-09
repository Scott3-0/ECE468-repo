"""Test a denoiser on the MNIST test set under several noise conditions."""

import json
from dataclasses import asdict, dataclass

from .metrics import ImageQuality
from .noise import GaussianNoise, MixedNoise, SaltPepperNoise
from .pipeline import DenoisingPipeline

# (label, noise model). Gaussian sigma 0.7 and salt and pepper density
# 0.3 are stronger than anything seen during training.
DEFAULT_CONDITIONS = (
    ("gaussian s=0.1", GaussianNoise((0.1, 0.1))),
    ("gaussian s=0.3", GaussianNoise((0.3, 0.3))),
    ("gaussian s=0.5", GaussianNoise((0.5, 0.5))),
    ("gaussian s=0.7*", GaussianNoise((0.7, 0.7))),
    ("s&p p=0.05", SaltPepperNoise((0.05, 0.05))),
    ("s&p p=0.1", SaltPepperNoise((0.1, 0.1))),
    ("s&p p=0.2", SaltPepperNoise((0.2, 0.2))),
    ("s&p p=0.3*", SaltPepperNoise((0.3, 0.3))),
    ("mixed s=0.5 p=0.1", MixedNoise((0.5, 0.5), (0.1, 0.1))),
)


@dataclass
class EvaluationResult:
    """Quality of the noisy input and the denoised output for one case."""

    condition: str
    noisy: dict
    denoised: dict

    @property
    def psnr_gain_db(self):
        return self.denoised["psnr_db"] - self.noisy["psnr_db"]


class DenoiserEvaluator:
    """Score any ``predict(images) -> images`` callable.

    ``predict`` can be a Keras model's ``predict`` or
    :meth:`denoiser.litert_export.LiteRTDenoiser.predict`, so the Keras
    and LiteRT models are tested the same way on identical noise.
    """

    def __init__(self, predict, conditions=DEFAULT_CONDITIONS, seed=2026):
        self.predict = predict
        self.conditions = conditions
        self.seed = seed
        self.quality = ImageQuality()

    def evaluate(self, clean):
        results = []
        for label, noise_model in self.conditions:
            noisy = DenoisingPipeline(noise_model, 1000,
                                      self.seed).noisy_copy(clean)
            denoised = self.predict(noisy)
            results.append(EvaluationResult(
                label, self.quality(clean, noisy),
                self.quality(clean, denoised)))
        return results

    @staticmethod
    def table(results, title="Test set (10,000 images)"):
        """Format results as a Markdown table."""
        lines = [
            f"**{title}**  (* = stronger than training noise)",
            "",
            "| Noise | Noisy PSNR (dB) | Denoised PSNR (dB) | Gain (dB) "
            "| Noisy SSIM | Denoised SSIM | Denoised MSE |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in results:
            lines.append(
                f"| {r.condition} | {r.noisy['psnr_db']:.2f} "
                f"| {r.denoised['psnr_db']:.2f} | {r.psnr_gain_db:+.2f} "
                f"| {r.noisy['ssim']:.3f} | {r.denoised['ssim']:.3f} "
                f"| {r.denoised['mse']:.5f} |")
        return "\n".join(lines)

    @staticmethod
    def save(results, path):
        data = [dict(asdict(r), psnr_gain_db=r.psnr_gain_db)
                for r in results]
        path.write_text(json.dumps(data, indent=2))
