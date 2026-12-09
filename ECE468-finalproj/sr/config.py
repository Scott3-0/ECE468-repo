"""Experiment settings and project paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = 468
EXAMPLE_INDICES = (0, 17, 41, 78, 120, 199)
SUPPORTED_SCALES = (4, 8)


@dataclass(frozen=True)
class ExperimentConfig:
    """One training run: model, scale and training hyperparameters."""

    exp_id: str
    model_name: str
    scale: int
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        if self.scale not in SUPPORTED_SCALES:
            raise ValueError(f"scale must be one of {SUPPORTED_SCALES}")
        if not 1 <= self.epochs <= 50:
            raise ValueError("epochs must be between 1 and 50")

    @property
    def tag(self) -> str:
        """Filename prefix such as 's4_Net1_Net1_A'."""
        return f"s{self.scale}_{self.model_name}_{self.exp_id}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ProjectPaths:
    """All filesystem locations used by the project."""

    root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.root / "Data"

    @property
    def train_file(self) -> Path:
        return self.data_dir / "training_pairs.h5"

    @property
    def test_file(self) -> Path:
        return self.data_dir / "test_pairs.h5"

    def scale_dir(self, scale: int) -> Path:
        return self.root / "results" / f"s{scale}"

    def run_dir(self, config: ExperimentConfig) -> Path:
        return self.scale_dir(config.scale) / config.exp_id

    def best_checkpoint(self, config: ExperimentConfig) -> Path:
        return self.run_dir(config) / f"{config.tag}_best.keras"

    def latest_checkpoint(self, config: ExperimentConfig) -> Path:
        return self.run_dir(config) / f"{config.tag}_latest.keras"
