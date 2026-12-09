"""Reload a saved checkpoint and report its mean per-image validation PSNR.

Example:
    python scripts/evaluate.py results/s4/best_models/s4_Net2_Net2_C_best.keras
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401  (adds project root, sets torch backend)
import keras

import sr.layers  # noqa: F401  (registers custom layers)
from sr.config import ProjectPaths
from sr.data import SRSplit
from sr.metrics import PSNREvaluator
from sr.runtime import configure_backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--h5", type=Path, default=ProjectPaths().test_file,
                        help="HDF5 file with test/hr and test/lr_s{4,8}")
    parser.add_argument("--group", default="test")
    args = parser.parse_args()

    configure_backend(verbose=False)
    for ckpt in args.checkpoints:
        model = keras.models.load_model(ckpt)
        scale = model.output_shape[1] // model.input_shape[1]
        split = SRSplit(args.h5, args.group, scale)
        result = PSNREvaluator(model).evaluate(split.batches(64))
        print(f"{ckpt.name}: s={scale} n={result['count']} "
              f"mean PSNR {result['psnr']:.4f} dB  mean MSE "
              f"{result['mse']:.6f}")


if __name__ == "__main__":
    main()
