"""ECE468 final project: train, test and export an MNIST image denoiser.

Usage::

    python main.py all                  # train, evaluate, export, figures
    python main.py train --epochs 30
    python main.py evaluate             # test the saved Keras model
    python main.py export               # export to LiteRT and test it
    python main.py demo                 # only redraw the example figures
    python main.py all --quick          # 2-epoch smoke test on a subset
"""

import argparse
import time

import keras
import numpy as np

from denoiser import (DenoiserEvaluator, DenoiserTrainer,
                      DenoisingAutoencoder, DenoisingPipeline, GaussianNoise,
                      MixedNoise, MnistDataset, NoiseConfig, ProjectPaths,
                      LiteRTDenoiser, LiteRTExporter, SaltPepperNoise,
                      TrainingConfig)
from denoiser.metrics import ImageQuality
from denoiser.visualize import DenoiseFigure, HistoryFigure

FIGURE_NOISE = MixedNoise((0.5, 0.5), (0.1, 0.1))
FIGURE_SEED = 7


class DenoiseProject:
    """Runs each stage of the project and writes its outputs."""

    def __init__(self, config, paths=None, quick=False):
        self.config = config
        self.paths = paths or ProjectPaths()
        self.quick = quick
        self._splits = None
        self.paths.make_dirs()

    @property
    def splits(self):
        if self._splits is None:
            self._splits = MnistDataset(
                self.paths.data_dir, self.config.validation_fraction,
                self.config.seed).load()
            if self.quick:
                s = self._splits
                s.x_train, s.y_train = s.x_train[:6000], s.y_train[:6000]
                s.x_val, s.y_val = s.x_val[:1000], s.y_val[:1000]
                s.x_test, s.y_test = s.x_test[:2000], s.y_test[:2000]
        return self._splits

    def load_model(self):
        return keras.models.load_model(self.paths.keras_model, compile=False)

    def keras_predict(self, model):
        return lambda images: model.predict(images, batch_size=500,
                                            verbose=0)

    # -- stages ---------------------------------------------------------
    def train(self):
        model = DenoisingAutoencoder(
            base_filters=self.config.base_filters).build()
        model.summary()
        trainer = DenoiserTrainer(model, self.config, self.paths)
        trainer.train(self.splits)
        history = trainer.read_history(self.paths.logs_dir / "history.csv")
        HistoryFigure(history).save(
            self.paths.figures_dir / "training_curves.png")

    def evaluate(self):
        model = self.load_model()
        evaluator = DenoiserEvaluator(self.keras_predict(model))
        results = evaluator.evaluate(self.splits.x_test)
        table = evaluator.table(
            results, f"Keras model, test set ({len(self.splits.x_test)} "
                     "images)")
        print(table)
        evaluator.save(results, self.paths.metrics_dir / "keras_test.json")
        (self.paths.metrics_dir / "keras_test.md").write_text(table + "\n")
        self.demo(model)

    def export(self):
        model = self.load_model()
        exporter = LiteRTExporter(model)
        sizes = {
            "float32": exporter.export(self.paths.litert_float),
            "dynamic int8 weights": exporter.quantize(
                self.paths.litert_float, self.paths.litert_quant),
        }
        keras_file = self.paths.keras_model.stat().st_size
        clean = self.splits.x_test
        noisy = DenoisingPipeline(FIGURE_NOISE, 1000, 2026).noisy_copy(clean)
        reference = model.predict(noisy, batch_size=500, verbose=0)
        lines = [
            "**LiteRT vs Keras** (mixed s=0.5 p=0.1 test noise)", "",
            "| Model | File size (KB) | Denoised PSNR (dB) "
            "| Max abs diff vs Keras | ms / image |",
            "|---|---|---|---|---|",
            self._row("Keras (.keras)", keras_file, clean, reference,
                      reference, self.keras_predict(model), noisy),
        ]
        for (name, size), path in zip(sizes.items(),
                                      (self.paths.litert_float,
                                       self.paths.litert_quant)):
            runner = LiteRTDenoiser(path)
            output = runner.predict(noisy)
            lines.append(self._row(f"LiteRT {name}", size, clean, output,
                                   reference, runner.predict, noisy))
            if name == "float32":
                full = DenoiserEvaluator(runner.predict)
                litert_results = full.evaluate(clean)
                full.save(litert_results,
                          self.paths.metrics_dir / "litert_float32_test.json")
        report = "\n".join(lines)
        print(report)
        (self.paths.metrics_dir / "litert_report.md").write_text(
            report + "\n")

    @staticmethod
    def _row(name, size, clean, output, reference, predict, noisy):
        quality = ImageQuality()(clean, output)
        diff = float(np.max(np.abs(output - reference)))
        sample = noisy[:1000]
        start = time.perf_counter()
        predict(sample)
        ms = (time.perf_counter() - start) * 1000 / len(sample)
        return (f"| {name} | {size / 1024:.0f} | {quality['psnr_db']:.2f} "
                f"| {diff:.2e} | {ms:.3f} |")

    def demo(self, model=None):
        """Save figures in the layout of the assignment figure."""
        model = model or self.load_model()
        clean = self.example_digits()
        figures = self.paths.figures_dir
        cases = (
            ("mixed", FIGURE_NOISE, "Gaussian s=0.5 + salt & pepper p=0.1"),
            ("gaussian", GaussianNoise((0.5, 0.5)), "Gaussian s=0.5"),
            ("salt_pepper", SaltPepperNoise((0.2, 0.2)),
             "Salt & pepper p=0.2"),
        )
        for name, noise, title in cases:
            noisy = DenoisingPipeline(noise, len(clean),
                                      FIGURE_SEED).noisy_copy(clean)
            denoised = model.predict(noisy, verbose=0)
            DenoiseFigure([("Noisy", noisy), ("Denoised", denoised)],
                          title).save(figures / f"denoise_{name}.png")
            DenoiseFigure([("Noisy", noisy), ("Denoised", denoised),
                           ("Clean", clean)], title).save(
                figures / f"denoise_{name}_with_clean.png")
        self.noise_sweep(model, clean[:1])
        print(f"figures saved to {figures}")

    def noise_sweep(self, model, digit):
        """One digit at increasing Gaussian noise, noisy and denoised."""
        sigmas = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
        noisy = np.concatenate([
            DenoisingPipeline(GaussianNoise((s, s)), 1,
                              FIGURE_SEED).noisy_copy(digit)
            for s in sigmas])
        denoised = model.predict(noisy, verbose=0)
        DenoiseFigure([("Noisy", noisy), ("Denoised", denoised)],
                      "Gaussian s = " + ", ".join(map(str, sigmas))).save(
            self.paths.figures_dir / "noise_sweep.png")

    def example_digits(self):
        """First test image of each digit 0 to 9."""
        y = self.splits.y_test
        return self.splits.x_test[[int(np.argmax(y == d))
                                   for d in range(10)]]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("train", "evaluate", "export",
                                          "demo", "all"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--noise", default="mixed",
                        choices=("gaussian", "salt_pepper", "mixed"),
                        help="training noise type (default: mixed)")
    parser.add_argument("--seed", type=int, default=468)
    parser.add_argument("--quick", action="store_true",
                        help="2 epochs on a small subset (smoke test)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = TrainingConfig(epochs=2 if args.quick else args.epochs,
                            batch_size=args.batch_size, seed=args.seed,
                            noise=NoiseConfig(kind=args.noise))
    project = DenoiseProject(config, quick=args.quick)
    stages = (("train", "evaluate", "export") if args.stage == "all"
              else (args.stage,))
    for stage in stages:
        print(f"\n=== {stage} ===")
        getattr(project, stage)()


if __name__ == "__main__":
    main()
