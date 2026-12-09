"""Registry of every experiment, for both scales (about 40 min on GPU)."""

from __future__ import annotations

from sr.config import SUPPORTED_SCALES, ExperimentConfig

# exp_id: (model, epochs, batch size, learning rate)
SETTINGS = {
    "Baseline_ref": ("Baseline", 10, 64, 1e-3),
    "Net1_A": ("Net1", 10, 64, 1e-3),
    "Net1_B": ("Net1", 15, 32, 5e-4),
    "Net1_C": ("Net1", 15, 64, 3e-4),
    "Net2_A": ("Net2", 10, 64, 1e-3),
    "Net2_B": ("Net2", 15, 32, 5e-4),
    "Net2_C": ("Net2", 20, 64, 5e-4),
}


def get_experiment(exp_id: str, scale: int) -> ExperimentConfig:
    if exp_id not in SETTINGS:
        raise KeyError(f"Unknown experiment {exp_id!r}; "
                       f"choose from {list(SETTINGS)}")
    model, epochs, batch, lr = SETTINGS[exp_id]
    return ExperimentConfig(exp_id=exp_id, model_name=model, scale=scale,
                            epochs=epochs, batch_size=batch,
                            learning_rate=lr)


def all_experiments(scales=SUPPORTED_SCALES) -> list[ExperimentConfig]:
    return [get_experiment(exp_id, s) for s in scales for exp_id in SETTINGS]
