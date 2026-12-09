"""Figures: training curves, example reconstructions, 4-column comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sr.metrics import psnr_from_mse  # noqa: E402


def _show(ax, image: np.ndarray, title: str) -> None:
    ax.imshow(np.clip(image.squeeze(), 0.0, 1.0), cmap="gray",
              vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def plot_curves(history: list[dict], title: str, out_dir: Path) -> None:
    """PSNR and MSE vs epoch, marking the max validation PSNR epoch."""
    epochs = [h["epoch"] for h in history]
    best = max(history, key=lambda h: h["val_psnr"])
    for key, label in (("psnr", "Mean PSNR (dB)"), ("mse", "Mean MSE")):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, [h[f"train_{key}"] for h in history], "o-",
                ms=3, label="Training")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], "s-",
                ms=3, label="Validation")
        ax.axvline(best["epoch"], color="gray", ls="--", lw=1)
        ax.plot(best["epoch"], best[f"val_{key}"], "r*", ms=12,
                label=(f"Best epoch {best['epoch']} "
                       f"({best['val_psnr']:.3f} dB)"))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{title}: {label}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"curve_{key}.png", dpi=150)
        plt.close(fig)


def _image_psnr(pred: np.ndarray, hr: np.ndarray) -> float:
    return float(psnr_from_mse(np.mean((pred - hr) ** 2)))


def plot_examples(lr, hr, pred, indices, title: str, path: Path) -> None:
    """Rows of HR | LR | prediction for one model."""
    fig, axes = plt.subplots(len(indices), 3,
                             figsize=(7.5, 2.5 * len(indices)))
    for row, idx in enumerate(indices):
        _show(axes[row, 0], hr[row], f"HR target (val {idx})")
        _show(axes[row, 1], lr[row], "LR input")
        _show(axes[row, 2], pred[row],
              f"{title} ({_image_psnr(pred[row], hr[row]):.2f} dB)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_four_column(lr, hr, pred1, pred2, indices, names, scale: int,
                     path: Path) -> None:
    """Six rows of HR | LR | Net1 | Net2 (required report figure)."""
    fig, axes = plt.subplots(len(indices), 4,
                             figsize=(10, 2.5 * len(indices)))
    for row, idx in enumerate(indices):
        _show(axes[row, 0], hr[row], f"HR target (val {idx})")
        _show(axes[row, 1], lr[row], f"LR input (s={scale})")
        _show(axes[row, 2], pred1[row],
              f"{names[0]} ({_image_psnr(pred1[row], hr[row]):.2f} dB)")
        _show(axes[row, 3], pred2[row],
              f"{names[1]} ({_image_psnr(pred2[row], hr[row]):.2f} dB)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
