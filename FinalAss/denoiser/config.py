"""Project paths and hyperparameters, kept in one place."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectPaths:
    """Folders and files the project reads and writes."""

    root: Path = PROJECT_DIR

    @property
    def data_dir(self):
        return self.root / "data" / "mnist"

    @property
    def models_dir(self):
        return self.root / "models"

    @property
    def figures_dir(self):
        return self.root / "outputs" / "figures"

    @property
    def metrics_dir(self):
        return self.root / "outputs" / "metrics"

    @property
    def logs_dir(self):
        return self.root / "outputs" / "logs"

    @property
    def keras_model(self):
        return self.models_dir / "denoiser.keras"

    @property
    def litert_float(self):
        return self.models_dir / "denoiser_float32.tflite"

    @property
    def litert_quant(self):
        return self.models_dir / "denoiser_dynamic_quant.tflite"

    def make_dirs(self):
        """Create every output folder that does not exist yet."""
        for folder in (self.data_dir, self.models_dir, self.figures_dir,
                       self.metrics_dir, self.logs_dir):
            folder.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class NoiseConfig:
    """Noise added to clean digits during training and testing.

    ``kind`` is ``"gaussian"``, ``"salt_pepper"`` or ``"mixed"``.
    During training the Gaussian std and the salt and pepper density are
    drawn uniformly per image from the given ranges.
    """

    kind: str = "mixed"
    sigma_range: tuple = (0.1, 0.6)
    density_range: tuple = (0.0, 0.2)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for :class:`denoiser.trainer.DenoiserTrainer`."""

    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    validation_fraction: float = 0.1
    early_stop_patience: int = 5
    lr_patience: int = 2
    seed: int = 468
    base_filters: int = 32
    noise: NoiseConfig = field(default_factory=NoiseConfig)
