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
SUBSET_COLORS = {
    "test_id": "#2a78d6",
    "unseen_drug": "#ff7f0e",
    "unseen_cell": "#2ca02c",
    "unseen_both": "#9467bd",
}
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
    if np.any(data["lower"] > data["upper"]):
        raise ValueError(f"{path} contains intervals where lower exceeds upper")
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
        target_coverages = sorted({
            row["target_coverage"] for row in global_rows
        })
        if target_coverages:
            output.write(
                "Target coverage: "
                + ", ".join(f"{coverage:.4f}" for coverage in target_coverages)
                + "\n\n"
            )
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


def _plot_global_error(rows, path, variant):
    selected = [
        row for row in rows
        if row["level"] == "global" and row["variant"] == variant
    ]
    figure, axis = plt.subplots(figsize=(6, 6))
    x = np.arange(len(selected))
    axis.bar(x, [row["rmse"] for row in selected], color="#d62728")
    axis.set_xticks(x, [row["subset"] for row in selected], rotation=45, ha="right")
    axis.set_ylabel("RMSE")
    axis.set_xlabel("Test subset")
    axis.set_title("Global test error")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_global_calibration(rows, path, variant):
    selected = [
        row for row in rows
        if row["level"] == "global" and row["variant"] == variant
    ]
    figure, coverage_axis = plt.subplots(figsize=(6, 6))
    width_axis = coverage_axis.twinx()
    x = np.arange(len(selected))
    width = 0.35

    coverage_axis.bar(
        x - width / 2,
        [row["coverage"] for row in selected],
        width,
        color="#1baf7a",
    )
    width_axis.bar(
        x + width / 2,
        [row["mean_width"] for row in selected],
        width,
        color="#2a78d6",
    )
    if selected:
        coverage_axis.axhline(
            selected[0]["target_coverage"],
            color="#eb6834",
            linestyle="--",
        )

    coverage_axis.set_xticks(x, [row["subset"] for row in selected], rotation=45, ha="right")
    coverage_axis.set_xlabel("Test subset")
    coverage_axis.set_ylabel("Coverage", color="#1baf7a")
    coverage_axis.set_ylim(0, 1)
    width_axis.set_ylabel("Mean interval length", color="#2a78d6")
    coverage_axis.set_title("Global calibration")
    coverage_axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_entity_rmse_vs_error(rows, level, path, variant, data_dir):
    """Plot absolute individual errors against their entity-level RMSE."""
    selected = [row for row in rows if row["level"] == level and row["variant"] == variant]
    figure, axis = plt.subplots(figsize=(8, 6))
    entity_key = "drug" if level == "drug" else "cell"
    entity_label = "Drug" if level == "drug" else "Cell line"
    labeled_subsets = set()
    for subset in dict.fromkeys(row["subset"] for row in selected):
        artifact = os.path.join(data_dir, variant, f"{subset}.npz")
        if not os.path.exists(artifact):
            continue
        with np.load(artifact) as data:
            errors = np.abs(np.asarray(data["target"]) - np.asarray(data["prediction"]))
            entities = np.asarray(data[entity_key])
        for entity_row in (row for row in selected if row["subset"] == subset):
            if entity_row["entity"] == "all":
                continue
            entity = int(entity_row["entity"])
            entity_errors = errors[entities == entity]
            if len(entity_errors):
                axis.scatter(
                    np.full(len(entity_errors), entity_row["rmse"]),
                    entity_errors,
                    s=8,
                    alpha=0.35,
                    color=SUBSET_COLORS[subset],
                    label=subset if subset not in labeled_subsets else None,
                )
                labeled_subsets.add(subset)
    axis.set_xlabel(f"{entity_label} RMSE")
    axis.set_ylabel("Absolute individual prediction error")
    axis.set_title(f"{entity_label} RMSE vs individual prediction error")
    axis.grid(alpha=0.25)
    if labeled_subsets:
        axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_entity_calibration(rows, level, path, variant):
    """Plot each entity's coverage/width ratio against entity RMSE."""
    selected = [
        row for row in rows
        if row["level"] == level and row["variant"] == variant
    ]
    entity_label = "Drug" if level == "drug" else "Cell line"
    figure, axis = plt.subplots(figsize=(8, 6))
    for subset in dict.fromkeys(row["subset"] for row in selected):
        group = [row for row in selected if row["subset"] == subset]
        ratios = [
            row["coverage"] / row["mean_width"]
            if row["mean_width"] > 0
            else float("nan")
            for row in group
        ]
        axis.scatter(
            [row["rmse"] for row in group],
            ratios,
            s=20,
            alpha=0.65,
            color=SUBSET_COLORS[subset],
            label=subset,
        )
    axis.set_xlabel(f"{entity_label} RMSE")
    axis.set_ylabel("Coverage / interval length")
    axis.set_title(f"{entity_label} RMSE vs coverage / interval length")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=7)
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
        global_dir = os.path.join(variant_dir, "global")
        drug_dir = os.path.join(variant_dir, "drug")
        cell_dir = os.path.join(variant_dir, "cell")
        os.makedirs(global_dir, exist_ok=True)
        os.makedirs(drug_dir, exist_ok=True)
        os.makedirs(cell_dir, exist_ok=True)

        _plot_global_error(rows, os.path.join(global_dir, "error.png"), variant)
        _plot_global_calibration(
            rows,
            os.path.join(global_dir, "calibration.png"),
            variant,
        )
        _plot_entity_rmse_vs_error(
            rows,
            "drug",
            os.path.join(drug_dir, "error.png"),
            variant,
            config.data_dir,
        )
        _plot_entity_calibration(
            rows,
            "drug",
            os.path.join(drug_dir, "calibration.png"),
            variant,
        )
        _plot_entity_rmse_vs_error(
            rows,
            "cell_line",
            os.path.join(cell_dir, "error.png"),
            variant,
            config.data_dir,
        )
        _plot_entity_calibration(
            rows,
            "cell_line",
            os.path.join(cell_dir, "calibration.png"),
            variant,
        )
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
