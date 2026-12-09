"""Training loop with per-epoch full evaluation and checkpointing."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import keras
import numpy as np

from sr.config import EXAMPLE_INDICES, ExperimentConfig, ProjectPaths
from sr.data import SRDataset
from sr.metrics import PSNREvaluator
from sr.models import ModelFactory
from sr.plotting import plot_curves, plot_examples

EVAL_BATCH = 64
HISTORY_FIELDS = ("epoch", "train_loss", "train_mse", "train_psnr",
                  "val_mse", "val_psnr", "epoch_time_s")


class EpochEvaluator(keras.callbacks.Callback):
    """After each epoch: evaluate all train/val images, save checkpoints."""

    def __init__(self, trainer: "Trainer") -> None:
        super().__init__()
        self.trainer = trainer
        self.evaluator: PSNREvaluator | None = None
        self._start = 0.0

    def on_train_begin(self, logs=None):
        self.evaluator = PSNREvaluator(self.model)

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        t = self.trainer
        train = self.evaluator.evaluate(t.train_eval)
        val = self.evaluator.evaluate(t.val_eval)
        row = {
            "epoch": epoch + 1,
            "train_loss": float((logs or {}).get("loss", np.nan)),
            "train_mse": train["mse"],
            "train_psnr": train["psnr"],
            "val_mse": val["mse"],
            "val_psnr": val["psnr"],
            "epoch_time_s": time.time() - self._start,
        }
        t.record(row)
        print(f"[{t.config.tag}] epoch {row['epoch']:>2}/{t.config.epochs} "
              f"loss {row['train_loss']:.5f} | train {train['psnr']:.3f} dB"
              f" | val {val['psnr']:.3f} dB | {row['epoch_time_s']:.1f}s",
              flush=True)


class Trainer:
    """Trains one experiment and writes all of its results."""

    def __init__(self, config: ExperimentConfig, dataset: SRDataset,
                 paths: ProjectPaths | None = None) -> None:
        if dataset.scale != config.scale:
            raise ValueError("dataset scale does not match config scale")
        self.config = config
        self.data = dataset
        self.paths = paths or ProjectPaths()
        self.run_dir = self.paths.run_dir(config)
        self.history: list[dict] = []
        self.best_psnr = -np.inf
        self.train_eval = dataset.train.batches(EVAL_BATCH)
        self.val_eval = dataset.val.batches(EVAL_BATCH)
        self.model: keras.Model | None = None

    # State -------------------------------------------------------------
    @property
    def summary_path(self) -> Path:
        return self.run_dir / "summary.json"

    def is_complete(self) -> bool:
        if not self.summary_path.exists():
            return False
        summary = json.loads(self.summary_path.read_text())
        return (summary.get("status") == "complete"
                and summary.get("config") == self.config.to_dict())

    def record(self, row: dict) -> None:
        """Store one epoch, save latest and (if improved) best weights."""
        self.history.append(row)
        self.model.save(self.paths.latest_checkpoint(self.config))
        if row["val_psnr"] > self.best_psnr:
            self.best_psnr = row["val_psnr"]
            self.model.save(self.paths.best_checkpoint(self.config))
        self._write_history()

    def _write_history(self) -> None:
        with open(self.run_dir / "history.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(self.history)

    # Main ----------------------------------------------------------------
    def run(self, force: bool = False) -> dict:
        if self.is_complete() and not force:
            print(f"[{self.config.tag}] already complete, skipping "
                  "(use --force to retrain)")
            return json.loads(self.summary_path.read_text())

        cfg = self.config
        self.run_dir.mkdir(parents=True, exist_ok=True)
        keras.utils.set_random_seed(cfg.seed)
        self.model = ModelFactory(cfg.scale).build(cfg.model_name)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
            loss="mse",
        )
        print(f"[{cfg.tag}] params={self.model.count_params():,} "
              f"epochs={cfg.epochs} batch={cfg.batch_size} "
              f"lr={cfg.learning_rate}", flush=True)
        self._write_summary(status="running", train_time=0.0)

        start = time.time()
        self.model.fit(
            self.data.train.batches(cfg.batch_size, shuffle=True,
                                    seed=cfg.seed),
            epochs=cfg.epochs,
            callbacks=[EpochEvaluator(self)],
            verbose=0,
        )
        train_time = time.time() - start

        summary = self._write_summary(status="complete",
                                      train_time=train_time)
        self._make_figures()
        print(f"[{cfg.tag}] done: best val {summary['best_val_psnr']:.3f} dB"
              f" at epoch {summary['best_epoch']}, final "
              f"{summary['final_val_psnr']:.3f} dB, {train_time / 60:.1f} min",
              flush=True)
        return summary

    def _write_summary(self, status: str, train_time: float) -> dict:
        summary = {"config": self.config.to_dict(), "status": status,
                   "backend": f"keras {keras.__version__} / "
                              f"{keras.backend.backend()}",
                   "params": int(self.model.count_params()),
                   "train_time_s": train_time,
                   "best_checkpoint":
                       self.paths.best_checkpoint(self.config).name,
                   "latest_checkpoint":
                       self.paths.latest_checkpoint(self.config).name}
        if self.history:
            best = max(self.history, key=lambda h: h["val_psnr"])
            summary.update({
                "best_epoch": best["epoch"],
                "best_val_psnr": best["val_psnr"],
                "best_train_psnr": best["train_psnr"],
                "final_epoch": self.history[-1]["epoch"],
                "final_val_psnr": self.history[-1]["val_psnr"],
            })
        self.summary_path.write_text(json.dumps(summary, indent=2))
        return summary

    def _make_figures(self) -> None:
        plot_curves(self.history, self.config.tag, self.run_dir)
        best = keras.models.load_model(
            self.paths.best_checkpoint(self.config))
        lr, hr = self.data.val.examples(EXAMPLE_INDICES)
        pred = best.predict(lr, verbose=0)
        plot_examples(lr, hr, pred, EXAMPLE_INDICES, self.config.model_name,
                      self.run_dir / "examples.png")
