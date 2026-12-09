"""Train one experiment.

Example:
    python scripts/train.py --scale 4 --exp Net1_A
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (adds project root, sets torch backend)

from sr.config import ProjectPaths
from sr.data import SRDataset
from sr.experiments import SETTINGS, get_experiment
from sr.runtime import configure_backend
from sr.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", type=int, choices=(4, 8), default=4)
    parser.add_argument("--exp", required=True, choices=list(SETTINGS))
    parser.add_argument("--force", action="store_true",
                        help="retrain even if a finished run exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_backend()
    paths = ProjectPaths()
    data = SRDataset(paths.train_file, paths.test_file, args.scale)
    print(data, flush=True)
    Trainer(get_experiment(args.exp, args.scale), data, paths).run(args.force)


if __name__ == "__main__":
    main()
