"""Matplotlib figures for results and training curves."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)


class DenoiseFigure:
    """Grid of digits: one row per stage (noisy, denoised, clean, ...).

    With rows ``[("Noisy", x), ("Denoised", y)]`` this matches the
    assignment figure: noisy digits on top, restored digits below.
    """

    def __init__(self, rows, title=None, cell_size=1.6):
        self.rows = rows
        self.title = title
        self.cell_size = cell_size

    def save(self, path):
        n_rows = len(self.rows)
        n_cols = len(self.rows[0][1])
        fig, axes = plt.subplots(
            n_rows, n_cols, squeeze=False,
            figsize=(self.cell_size * n_cols, self.cell_size * n_rows + 0.4))
        for r, (label, images) in enumerate(self.rows):
            for c in range(n_cols):
                ax = axes[r][c]
                ax.imshow(images[c].squeeze(), cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(label, fontsize=10)
        if self.title:
            fig.suptitle(self.title, fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


class HistoryFigure:
    """Training and validation loss and PSNR per epoch."""

    def __init__(self, history):
        self.history = history

    def save(self, path):
        hist = self.history
        epochs = [int(e) + 1 for e in hist["epoch"]]
        fig, (ax_loss, ax_psnr) = plt.subplots(1, 2, figsize=(10, 3.8))
        ax_loss.plot(epochs, hist["loss"], label="train")
        ax_loss.plot(epochs, hist["val_loss"], label="validation")
        ax_loss.set_yscale("log")
        ax_loss.set_ylabel("MSE loss")
        ax_psnr.plot(epochs, hist["psnr"], label="train")
        ax_psnr.plot(epochs, hist["val_psnr"], label="validation")
        ax_psnr.set_ylabel("PSNR (dB)")
        for ax in (ax_loss, ax_psnr):
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
