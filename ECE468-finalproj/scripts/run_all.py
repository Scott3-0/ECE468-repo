"""Train every registered experiment for the chosen scales, then compare.

Example:
    python scripts/run_all.py --scales 8 4
"""

from __future__ import annotations

import argparse
import gc

import _bootstrap  # noqa: F401  (adds project root, sets torch backend)
import keras

from compare import compare_scale
from sr.config import ProjectPaths
from sr.data import SRDataset
from sr.experiments import SETTINGS, get_experiment
from sr.runtime import configure_backend
from sr.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scales", type=int, nargs="+", choices=(4, 8),
                        default=[8, 4])
    parser.add_argument("--exps", nargs="+", choices=list(SETTINGS),
                        default=list(SETTINGS))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_backend()
    paths = ProjectPaths()
    for scale in args.scales:
        data = SRDataset(paths.train_file, paths.test_file, scale)
        print(data, flush=True)
        for exp_id in args.exps:
            Trainer(get_experiment(exp_id, scale), data, paths).run(
                args.force)
            keras.backend.clear_session()
            gc.collect()
        compare_scale(scale, paths, data)


if __name__ == "__main__":
    main()
