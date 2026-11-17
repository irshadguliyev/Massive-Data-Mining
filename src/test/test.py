"""Evaluate saved CV+ predictions.

Usage:
    python -m src.test.test

The calibration stage writes one NPZ file per variant and test subset. This
module computes accuracy and interval-calibration metrics from those files,
then writes tabular results and comparison plots.
"""
import argparse
import csv
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SUBSETS = ("test_id", "unseen_drug", "unseen_cell", "unseen_both")
DEFAULT_VARIANTS = (
    "tpm_chemberta",
    "tpm_fingerprint",
    "chemberta",
    "fingerprint",
    "tpm",
    "chemberta_rand_perm_tpm",
)
LEVELS = ("global", "drug", "cell_line")
METRIC_FIELDS = (
    "variant",
    "subset",
    "level",
    "entity",
    "n",
    "rmse",
    "mae",
    "r2",
    "coverage",
    "target_coverage",
    "coverage_error",
    "mean_width",
)


@dataclass(frozen=True)
class EvaluationConfig:
    data_dir: str = "data/calibrate"
    output_dir: str = "output/test"
    alpha: float | None = None


def _validate(data, path):
    required = ("target", "prediction", "lower", "upper", "drug", "cell")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path} is missing required arrays: {', '.join(missing)}")
    lengths = {key: len(data[key]) for key in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{path} has arrays with different lengths: {lengths}")
    if lengths["target"] == 0:
        raise ValueError(f"{path} contains no test rows")
    if not all(np.isfinite(data[key]).all() for key in ("target", "prediction", "lower", "upper")):
        raise ValueError(f"{path} contains non-finite target, prediction, or interval values")
    alpha = float(data["alpha"])
    if not 0 < alpha < 1:
        raise ValueError(f"{path} has invalid alpha={alpha}")
    return alpha


def _metrics(target, prediction, lower, upper, alpha):
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    residual = target - prediction
    target_mean = target.mean()
    total = np.sum((target - target_mean) ** 2)
    r2 = float(1 - np.sum(residual ** 2) / total) if total else float("nan")
    coverage = float(np.mean((target >= lower) & (target <= upper)))
    return {
        "n": int(len(target)),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": r2,
        "coverage": coverage,
        "target_coverage": 1 - alpha,
        "coverage_error": abs(coverage - (1 - alpha)),
        "mean_width": float(np.mean(upper - lower)),
    }


def _row(variant, subset, level, entity, metrics):
    return {"variant": variant, "subset": subset, "level": level, "entity": entity, **metrics}


def evaluate_file(path, variant, subset, alpha_override=None):
    """Return global, per-drug, and per-cell-line metrics for one NPZ file."""
    with np.load(path) as data:
        alpha = _validate(data, path)
        if alpha_override is not None and not np.isclose(alpha, alpha_override):
            raise ValueError(f"{path} uses alpha={alpha}, expected {alpha_override}")
        target = data["target"]
        prediction = data["prediction"]
        lower = data["lower"]
        upper = data["upper"]
        rows = [_row(variant, subset, "global", "all",
                     _metrics(target, prediction, lower, upper, alpha))]
        for level, key in (("drug", "drug"), ("cell_line", "cell")):
            for entity in np.unique(data[key]):
                selected = data[key] == entity
                rows.append(_row(
                    variant,
                    subset,
                    level,
                    str(int(entity)),
                    _metrics(target[selected], prediction[selected], lower[selected], upper[selected], alpha),
                ))
    return rows


def _write_csv(path, rows):
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(path, rows):
    global_rows = [row for row in rows if row["level"] == "global"]
    with open(path, "w") as output:
        output.write("Test accuracy and CV+ calibration\n\n")
        output.write("Metrics: RMSE, MAE, R2, coverage, absolute coverage error, and mean interval width.\n")
        output.write("Coverage target is read from each calibration artifact (1 - alpha).\n\n")
        output.write(
            f"{'Variant':<27} {'Subset':<15} {'n':>7} {'RMSE':>8} {'MAE':>8} "
            f"{'R2':>8} {'Coverage':>10} {'Width':>10}\n"
        )
        output.write("-" * 100 + "\n")
        for row in global_rows:
            output.write(
                f"{row['variant']:<27} {row['subset']:<15} {row['n']:>7} "
                f"{row['rmse']:>8.4f} {row['mae']:>8.4f} {row['r2']:>8.4f} "
                f"{row['coverage']:>10.4f} {row['mean_width']:>10.4f}\n"
            )


def _plot_level(rows, level, path, variant):
    selected = [row for row in rows if row["level"] == level and row["variant"] == variant]
    subsets = list(dict.fromkeys(row["subset"] for row in selected))
    if level == "global":
        selected = [row for row in selected]
        x_labels = [row["subset"] for row in selected]
        x = np.arange(len(selected))
        figure, axes = plt.subplots(1, 2, figsize=(max(12, len(selected) * 0.65), 5))
        axes[0].bar(x, [row["rmse"] for row in selected], color="#2a78d6")
        axes[0].set_ylabel("RMSE")
        axes[0].set_title("Test accuracy")
        axes[1].bar(x, [row["coverage"] for row in selected], color="#1baf7a")
        axes[1].axhline(selected[0]["target_coverage"], color="#eb6834", linestyle="--", label="target")
        axes[1].set_ylabel("Coverage")
        axes[1].set_ylim(0, 1)
        axes[1].set_title("CV+ calibration")
        axes[1].legend(frameon=False)
        for axis in axes:
            axis.set_xticks(x, x_labels, rotation=75, ha="right", fontsize=7)
            axis.grid(axis="y", alpha=0.25)
    else:
        figure, axes = plt.subplots(1, 2, figsize=(13, 5))
        for subset in subsets:
            group = [row for row in selected if row["subset"] == subset]
            axes[0].scatter(
                [row["n"] for row in group], [row["rmse"] for row in group],
                s=10, alpha=0.55, label=subset,
            )
            axes[1].scatter(
                [row["n"] for row in group], [row["coverage"] for row in group],
                s=10, alpha=0.55, label=subset,
            )
        axes[0].set_ylabel("Group RMSE")
        axes[0].set_title(f"Per-{level.replace('_', '-')}: accuracy")
        axes[1].set_ylabel("Group coverage")
        axes[1].set_ylim(0, 1)
        axes[1].set_title(f"Per-{level.replace('_', '-')}: calibration")
        axes[1].axhline(selected[0]["target_coverage"], color="#eb6834", linestyle="--", label="target")
        for axis in axes:
            axis.set_xlabel("Rows in group")
            axis.grid(alpha=0.25)
        axes[1].legend(frameon=False, fontsize=7, loc="best")
    figure.suptitle(f"{variant}: test performance and calibration", x=0.02, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate(config, variants):
    rows = []
    for variant in variants:
        for subset in SUBSETS:
            path = os.path.join(config.data_dir, variant, f"{subset}.npz")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing calibration result: {path}")
            rows.extend(evaluate_file(path, variant, subset, config.alpha))
    os.makedirs(config.output_dir, exist_ok=True)
    _write_csv(os.path.join(config.output_dir, "metrics.csv"), rows)
    _write_summary(os.path.join(config.output_dir, "summary.txt"), rows)
    for variant in variants:
        variant_dir = os.path.join(config.output_dir, variant)
        os.makedirs(variant_dir, exist_ok=True)
        for level in LEVELS:
            _plot_level(rows, level, os.path.join(variant_dir, f"{level}.png"), variant)
    return rows


def discover_variants(data_dir):
    """Return known variants whose complete calibration outputs are available."""
    available, pending = [], []
    for variant in DEFAULT_VARIANTS:
        variant_dir = os.path.join(data_dir, variant)
        if all(os.path.exists(os.path.join(variant_dir, f"{subset}.npz")) for subset in SUBSETS):
            available.append(variant)
        else:
            pending.append(variant)
    if pending:
        print(
            "Skipping variants without complete calibration outputs: "
            + ", ".join(pending)
        )
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/calibrate")
    parser.add_argument("--output-dir", default="output/test")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument(
        "variants",
        nargs="*",
        help="variants to evaluate; defaults to calibrated variants that are available",
    )
    args = parser.parse_args()
    variants = args.variants or discover_variants(args.data_dir)
    if not variants:
        raise FileNotFoundError(f"No complete calibration outputs found in {args.data_dir}")
    rows = evaluate(EvaluationConfig(args.data_dir, args.output_dir, args.alpha), variants)
    print(f"Wrote {len(rows):,} metric rows and plots to {args.output_dir}")


if __name__ == "__main__":
    main()
