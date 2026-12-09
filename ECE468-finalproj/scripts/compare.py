"""Select the best run per model and build the comparison outputs.

Example:
    python scripts/compare.py --scales 4 8
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil

import _bootstrap  # noqa: F401  (adds project root to sys.path)
import keras

from sr.config import EXAMPLE_INDICES, ProjectPaths
from sr.data import SRDataset
from sr.models import ModelFactory
from sr.plotting import plot_four_column


def load_summaries(scale: int, paths: ProjectPaths) -> list[dict]:
    summaries = []
    for path in sorted(paths.scale_dir(scale).glob("*/summary.json")):
        summary = json.loads(path.read_text())
        if summary.get("status") == "complete":
            summaries.append(summary)
    return summaries


def write_csv(path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_scale(scale: int, paths: ProjectPaths,
                  data: SRDataset | None = None) -> dict:
    out_dir = paths.scale_dir(scale)
    summaries = load_summaries(scale, paths)
    if not summaries:
        print(f"s={scale}: no finished runs")
        return {}

    write_csv(out_dir / "experiments.csv", [{
        "exp_id": s["config"]["exp_id"],
        "model": s["config"]["model_name"],
        "epochs": s["config"]["epochs"],
        "batch_size": s["config"]["batch_size"],
        "learning_rate": s["config"]["learning_rate"],
        "params": s["params"],
        "best_val_psnr_db": round(s["best_val_psnr"], 4),
        "best_epoch": s["best_epoch"],
        "final_val_psnr_db": round(s["final_val_psnr"], 4),
        "train_time_min": round(s["train_time_s"] / 60, 2),
    } for s in summaries])

    best: dict[str, dict] = {}
    for s in summaries:
        name = s["config"]["model_name"]
        current = best.get(name)
        if current is None or s["best_val_psnr"] > current["best_val_psnr"]:
            best[name] = s

    model_dir = out_dir / "best_models"
    model_dir.mkdir(exist_ok=True)
    rows = []
    for name in ModelFactory.MODEL_NAMES:
        if name not in best:
            continue
        s = best[name]
        src = out_dir / s["config"]["exp_id"] / s["best_checkpoint"]
        dst = model_dir / s["best_checkpoint"]
        if src.exists():
            shutil.copy2(src, dst)
        elif not dst.exists():
            raise FileNotFoundError(f"Missing checkpoint {src} and {dst}")
        rows.append({
            "model": name,
            "selected_exp": s["config"]["exp_id"],
            "params": s["params"],
            "best_val_psnr_db": round(s["best_val_psnr"], 4),
            "best_epoch": s["best_epoch"],
            "final_val_psnr_db": round(s["final_val_psnr"], 4),
            "checkpoint": s["best_checkpoint"],
        })
    write_csv(out_dir / "comparison.csv", rows)

    psnr = {r["model"]: r["best_val_psnr_db"] for r in rows}
    checks = {}
    if {"Baseline", "Net1"} <= psnr.keys():
        checks["Net1 > Baseline"] = psnr["Net1"] > psnr["Baseline"]
    if {"Net1", "Net2"} <= psnr.keys():
        checks["Net2 > Net1"] = psnr["Net2"] > psnr["Net1"]
    (out_dir / "ranking_check.json").write_text(json.dumps(checks, indent=2))

    print(f"\n=== s={scale} comparison ===")
    for r in rows:
        print(f"  {r['model']:<9} {r['selected_exp']:<13} "
              f"best {r['best_val_psnr_db']:.4f} dB @ epoch {r['best_epoch']}"
              f"  final {r['final_val_psnr_db']:.4f} dB")
    for check, ok in checks.items():
        print(f"  {check}: {'PASS' if ok else 'FAIL'}")

    if {"Net1", "Net2"} <= best.keys():
        data = data or SRDataset(paths.train_file, paths.test_file, scale)
        lr, hr = data.val.examples(EXAMPLE_INDICES)
        preds = []
        for name in ("Net1", "Net2"):
            model = keras.models.load_model(
                model_dir / best[name]["best_checkpoint"])
            preds.append(model.predict(lr, verbose=0))
        plot_four_column(lr, hr, preds[0], preds[1], EXAMPLE_INDICES,
                         ("Net1", "Net2"), scale,
                         out_dir / f"s{scale}_four_column_comparison.png")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scales", type=int, nargs="+", choices=(4, 8),
                        default=[4, 8])
    args = parser.parse_args()
    paths = ProjectPaths()
    for scale in args.scales:
        compare_scale(scale, paths)


if __name__ == "__main__":
    main()
