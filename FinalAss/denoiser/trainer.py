"""Training loop for the denoising autoencoder."""

import csv
import time

import keras

from .metrics import psnr, ssim
from .noise import make_noise
from .pipeline import DenoisingPipeline


class DenoiserTrainer:
    """Compile, train and save a denoiser.

    Parameters
    ----------
    model : keras.Model
        Model from :class:`denoiser.model.DenoisingAutoencoder`.
    config : denoiser.config.TrainingConfig
    paths : denoiser.config.ProjectPaths
    """

    def __init__(self, model, config, paths):
        self.model = model
        self.config = config
        self.paths = paths
        noise = config.noise
        self.noise_model = make_noise(noise.kind, noise.sigma_range,
                                      noise.density_range)

    def compile(self):
        self.model.compile(
            optimizer=keras.optimizers.Adam(self.config.learning_rate),
            loss="mse",
            metrics=[psnr, ssim],
        )

    def callbacks(self):
        cfg = self.config
        return [
            keras.callbacks.ModelCheckpoint(
                self.paths.keras_model, monitor="val_loss",
                save_best_only=True),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=cfg.early_stop_patience,
                restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=cfg.lr_patience,
                min_lr=1e-5),
            keras.callbacks.CSVLogger(self.paths.logs_dir / "history.csv"),
        ]

    def train(self, splits):
        """Fit on ``splits.x_train``, validate on ``splits.x_val``.

        Returns the Keras ``History``. The best model (lowest validation
        loss) is saved to ``paths.keras_model``.
        """
        self.paths.make_dirs()
        keras.utils.set_random_seed(self.config.seed)
        train_ds = DenoisingPipeline(
            self.noise_model, self.config.batch_size,
            self.config.seed).build(splits.x_train, training=True)
        val_ds = DenoisingPipeline(
            self.noise_model, self.config.batch_size,
            self.config.seed + 1).build(splits.x_val, training=False)

        self.compile()
        print(f"training on {len(splits.x_train)} images, "
              f"validating on {len(splits.x_val)}, noise: "
              f"{self.noise_model}")
        start = time.perf_counter()
        history = self.model.fit(train_ds, validation_data=val_ds,
                                 epochs=self.config.epochs,
                                 callbacks=self.callbacks(), shuffle=False,
                                 verbose=2)
        minutes = (time.perf_counter() - start) / 60
        print(f"training took {minutes:.1f} min, best model saved to "
              f"{self.paths.keras_model}")
        return history

    @staticmethod
    def read_history(csv_path):
        """Load ``history.csv`` written by the CSVLogger as lists."""
        with open(csv_path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        return {key: [float(row[key]) for row in rows] for key in rows[0]}
