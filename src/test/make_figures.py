"""Paper figures, tables, and headline numbers from the saved CV+ outputs.

Usage (from the repo root, after `make test`, which writes output/test/metrics.csv):
    python -m src.test.make_figures

Reads only files already on disk (nothing is retrained or recalibrated):
    data/calibrate/<variant>/{calibration,test_id,unseen_drug,unseen_cell,unseen_both}.npz
    output/test/metrics.csv
    data/split/{metadata,drug_clusters,cell_line_clusters}.json
    data/raw/rnaseq_merged_rsem_tpm.csv   (header row 3 = RNA-seq data source per cell-line column)
    data/raw/compounds.csv + data/processed/drug_map.json   (drug names, for numbers.json only)

Writes, next to the per-variant plots from src/test/test.py:
    output/test/{coverage,level_shift,per_entity}.png
    output/test/{main_results,per_entity}.tex   (booktabs rows; wrap in your own table/tabular)
    output/test/numbers.json
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

# ----------------------------------------------------------------------------------------------------------------------
# Inputs, outputs, names
# ----------------------------------------------------------------------------------------------------------------------
CALIBRATE_DIR = "data/calibrate"
METRICS_CSV = "output/test/metrics.csv"
METADATA_JSON = "data/split/metadata.json"
DRUG_CLUSTERS_JSON = "data/split/drug_clusters.json"
CELL_CLUSTERS_JSON = "data/split/cell_line_clusters.json"
RAW_TPM_CSV = "data/raw/rnaseq_merged_rsem_tpm.csv"
COMPOUNDS_CSV = "data/raw/compounds.csv"
DRUG_MAP_JSON = "data/processed/drug_map.json"

OUTPUT_DIR = "output/test"
FIGURE_DIR = OUTPUT_DIR
TABLE_DIR = OUTPUT_DIR
NUMBERS_JSON = f"{OUTPUT_DIR}/numbers.json"
FIGURE_DPI = 300  # PNG is the final format, so use print resolution

VARIANTS = ("tpm_chemberta", "tpm_fingerprint", "chemberta", "fingerprint", "tpm", "chemberta_rand_perm_tpm")
DISPLAY = {
    "tpm_chemberta": "Full (ChemBERTa)",
    "tpm_fingerprint": "Full (fingerprint)",
    "chemberta": "Drug-only (ChemBERTa)",
    "fingerprint": "Drug-only (fingerprint)",
    "tpm": "Expression-only",
    "chemberta_rand_perm_tpm": "Permuted expression",
}
# Subsets in order of shift severity; every figure, table, and JSON block uses this order.
SUBSETS = ("test_id", "unseen_cell", "unseen_drug", "unseen_both")
SUBSET_DISPLAY = {
    "test_id": "In-distribution",
    "unseen_cell": "Unseen cell",
    "unseen_drug": "Unseen drug",
    "unseen_both": "Unseen both",
}
SUBSET_TICK = {  # two-line tick labels so four groups fit in a half-width panel at 8 pt
    "test_id": "In-\ndistribution",
    "unseen_cell": "Unseen\ncell",
    "unseen_drug": "Unseen\ndrug",
    "unseen_both": "Unseen\nboth",
}
FULL = ("tpm_chemberta", "tpm_fingerprint")

# Okabe-Ito, one fixed colour per variant. ChemBERTa variants are blues, fingerprint variants are oranges;
# yellow is left out (too light on white) and black is reserved for reference lines.
COLORS = {
    "tpm_chemberta": "#0072B2",            # blue
    "tpm_fingerprint": "#D55E00",          # vermillion
    "chemberta": "#56B4E9",                # sky blue
    "fingerprint": "#E69F00",              # orange
    "tpm": "#009E73",                      # bluish green
    "chemberta_rand_perm_tpm": "#CC79A7",  # reddish purple
}
INK = "#222222"
MUTED = "#555555"
GRID = "#dcdcdc"

# Per-entity statistics (per-drug / per-cell-line coverage, within-drug Pearson) use only entities with at least
# this many test rows in the subset; smaller entities give coverage estimates too coarse to be meaningful.
MIN_ENTITY_ROWS = 10
# Within-entity spread (ln IC50 units) at or below which predictions count as constant (float32 noise is ~1e-7).
CONSTANT_TOL = 1e-6

FIG_WIDTH = 5.5  # NeurIPS text width, inches

# ----------------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------------


def load_results():
    """results[variant][subset] = DataFrame(cell, drug, target, prediction, lower, upper); also returns alpha."""
    results, alphas = {}, set()
    for variant in VARIANTS:
        results[variant] = {}
        for subset in SUBSETS:
            with np.load(f"{CALIBRATE_DIR}/{variant}/{subset}.npz") as d:
                results[variant][subset] = pd.DataFrame({
                    "cell": d["cell"].astype(np.int64), "drug": d["drug"].astype(np.int64),
                    "target": d["target"].astype(np.float64), "prediction": d["prediction"].astype(np.float64),
                    "lower": d["lower"].astype(np.float64), "upper": d["upper"].astype(np.float64),
                })
                alphas.add(float(d["alpha"]))
    assert len(alphas) == 1, f"variants use different alpha values: {alphas}"
    # Every variant was scored on the same rows in the same order.
    for subset in SUBSETS:
        ref = results[VARIANTS[0]][subset]
        for variant in VARIANTS[1:]:
            other = results[variant][subset]
            assert np.array_equal(ref[["cell", "drug"]].values, other[["cell", "drug"]].values), (variant, subset)
            assert np.array_equal(ref["target"].values, other["target"].values), (variant, subset)
    return results, alphas.pop()


def load_metrics_csv():
    with open(METRICS_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["n"] = int(row["n"])
        for key in ("rmse", "mae", "r2", "coverage", "target_coverage", "coverage_error", "mean_width"):
            row[key] = float(row[key])
    return rows


def load_rna_source():
    """RNA-seq data source ('Broad' / 'Sanger') indexed by cell-line index (= column index after the 3 gene columns)."""
    header = pd.read_csv(RAW_TPM_CSV, nrows=3, header=None)
    assert header.iloc[2, 0] == "data_source"
    return np.asarray(header.iloc[2, 3:].values, dtype=object)


def load_drug_names():
    """drug index -> name(s) from compounds.csv (several GDSC DRUG_IDs can map to one drug index)."""
    with open(DRUG_MAP_JSON) as f:
        drug_map = json.load(f)
    compounds = pd.read_csv(COMPOUNDS_CSV)
    name_of_id = dict(zip(compounds["DRUG_ID"].astype(str), compounds["DRUG_NAME"]))
    names = {}
    for drug_id, idx in drug_map.items():
        if drug_id in name_of_id:
            names.setdefault(int(idx), set()).add(str(name_of_id[drug_id]))
    return {idx: " / ".join(sorted(v)) for idx, v in names.items()}


# ----------------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------------


def pointwise_metrics(df):
    y, p, lo, up = (df[k].values for k in ("target", "prediction", "lower", "upper"))
    e = y - p
    total = np.sum((y - y.mean()) ** 2)
    width = up - lo
    constant = np.std(p) == 0 or np.std(y) == 0
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(np.abs(e))),
        "r2": float(1 - np.sum(e ** 2) / total) if total else float("nan"),
        "pearson": float("nan") if constant else float(stats.pearsonr(y, p)[0]),
        "spearman": float("nan") if constant else float(stats.spearmanr(y, p)[0]),
        "coverage": float(np.mean((y >= lo) & (y <= up))),
        "frac_below_lower": float(np.mean(y < lo)),
        "frac_above_upper": float(np.mean(y > up)),
        "mean_width": float(np.mean(width)),
        "median_width": float(np.median(width)),
        "bias": float(np.mean(e)),  # mean(y - y_hat); negative = over-prediction
    }


def within_entity_rmse(df, key):
    """RMSE after removing each entity's mean error, pair-weighted: sqrt(mean_rows (e - mean_e_of_its_entity)^2)."""
    e = df["target"] - df["prediction"]
    centred = e - e.groupby(df[key]).transform("mean")
    return float(np.sqrt(np.mean(centred.values ** 2)))


def within_entity_pearson(df, key):
    """Pearson r between target and prediction inside each entity with >= MIN_ENTITY_ROWS rows.

    Entities whose predictions (or targets) are constant are skipped: r is undefined there. This is every entity
    for drug-only models grouped by drug, since their prediction depends on the drug alone.
    """
    rs, n_small, n_constant = [], 0, 0
    for _, g in df.groupby(key):
        if len(g) < MIN_ENTITY_ROWS:
            n_small += 1
            continue
        # Tolerance, not == 0: drug-only predictions vary by ~1e-7 within a drug from float32 rounding in the
        # fold models, which would otherwise yield meaningless correlations on numerical noise.
        if np.ptp(g["prediction"].values) <= CONSTANT_TOL or np.ptp(g["target"].values) <= CONSTANT_TOL:
            n_constant += 1
            continue
        rs.append(stats.pearsonr(g["target"].values, g["prediction"].values)[0])
    out = {"n_entities": len(rs), "n_skipped_fewer_rows": n_small, "n_skipped_constant": n_constant}
    if rs:
        q1, med, q3 = np.percentile(rs, [25, 50, 75])
        out.update({"median": float(med), "q1": float(q1), "q3": float(q3)})
    else:
        out.update({"median": None, "q1": None, "q3": None})
    return out


def entity_coverage(metrics_rows, variant, subset, level):
    """Per-entity coverage values from metrics.csv, restricted to entities with >= MIN_ENTITY_ROWS rows."""
    return np.array([r["coverage"] for r in metrics_rows
                     if r["variant"] == variant and r["subset"] == subset and r["level"] == level
                     and r["n"] >= MIN_ENTITY_ROWS])


def coverage_summary(values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return {"n_entities": int(len(values)), "median": float(med), "q1": float(q1), "q3": float(q3),
            "n_below_0.90": int(np.sum(values < 0.90)), "n_below_0.50": int(np.sum(values < 0.50)),
            "min": float(values.min()), "max": float(values.max())}


def group_metrics(df, mask, entity_key):
    g = df[mask]
    y, p = g["target"].values, g["prediction"].values
    return {"n": int(len(g)), f"n_{entity_key}s": int(g[entity_key].nunique()),
            "coverage": float(np.mean((y >= g["lower"].values) & (y <= g["upper"].values))),
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "mean_true": float(np.mean(y)), "bias": float(np.mean(y - p))}


def ic50_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {"n": int(len(values)), "mean": float(values.mean()), "sd": float(values.std()),  # population SD (ddof=0)
            "median": float(np.median(values))}


# ----------------------------------------------------------------------------------------------------------------------
# Numbers
# ----------------------------------------------------------------------------------------------------------------------


def compute_numbers(results, alpha, metrics_rows, metadata, drug_cluster, cell_cluster, source, drug_names):
    numbers = {
        "settings": {
            "alpha": alpha, "target_coverage": 1 - alpha, "cv_plus_guarantee": 1 - 2 * alpha,
            "min_entity_rows": MIN_ENTITY_ROWS, "constant_prediction_tol": CONSTANT_TOL,
            "sd": "population SD (ddof=0), as in data/split/metadata.json",
            "bias": "mean(y - y_hat); negative means the model over-predicts ln IC50",
            "within_drug_rmse": "sqrt(mean over rows of (e - mean e of its drug)^2), e = y - y_hat",
            "share_mse_from_drug_offsets": "1 - (within_drug_rmse / rmse)^2",
            "variant_display_names": DISPLAY, "subset_display_names": SUBSET_DISPLAY,
        },
    }

    # Global metrics, variant x subset
    numbers["global"] = {v: {s: pointwise_metrics(results[v][s]) for s in SUBSETS} for v in VARIANTS}

    # Level shift on unseen_drug
    held_drug_clusters = metadata["clustering"]["drug"]["held_out_clusters"]
    level = {}
    per_drug = {}
    for v in VARIANTS:
        df = results[v]["unseen_drug"]
        raw = numbers["global"][v]["unseen_drug"]["rmse"]
        within = within_entity_rmse(df, "drug")
        means = df.groupby("drug")[["target", "prediction"]].mean()
        level[v] = {"rmse": raw, "within_drug_rmse": within, "share_mse_from_drug_offsets": 1 - (within / raw) ** 2,
                    "n_drugs": int(len(means)),
                    "n_drugs_mean_pred_above_mean_true": int((means["prediction"] > means["target"]).sum())}
        per_drug[v] = means
    numbers["unseen_drug_level_shift"] = level

    counts = results[VARIANTS[0]]["unseen_drug"].groupby("drug").size()
    numbers["unseen_drug_per_drug"] = [
        {"drug": int(d), "name": drug_names.get(int(d)), "cluster": drug_cluster[int(d)], "n": int(counts[d]),
         "mean_true": float(per_drug[FULL[0]].loc[d, "target"]),
         **{f"mean_pred_{v}": float(per_drug[v].loc[d, "prediction"]) for v in FULL}}
        for d in per_drug[FULL[0]].index
    ]

    # Within-drug Pearson
    numbers["within_drug_pearson"] = {v: {s: within_entity_pearson(results[v][s], "drug") for s in SUBSETS}
                                      for v in VARIANTS}

    # Per-entity coverage (from metrics.csv) for the two full models
    numbers["per_entity_coverage"] = {
        v: {level_name: {s: coverage_summary(entity_coverage(metrics_rows, v, s, level_name)) for s in SUBSETS}
            for level_name in ("drug", "cell_line")}
        for v in FULL
    }

    # Breakdowns for the two full models
    held_cell_clusters = metadata["clustering"]["cell_line"]["held_out_clusters"]
    breakdown = {}
    for v in FULL:
        uc = results[v]["unseen_cell"]
        ud = results[v]["unseen_drug"]
        uc_cluster = uc["cell"].map(cell_cluster)
        ud_cluster = ud["drug"].map(drug_cluster)
        breakdown[v] = {
            "unseen_cell_by_cell_cluster": {str(c): group_metrics(uc, uc_cluster == c, "cell")
                                            for c in held_cell_clusters},
            "unseen_drug_by_drug_cluster": {str(c): group_metrics(ud, ud_cluster == c, "drug")
                                            for c in held_drug_clusters},
            "by_rna_source": {
                s: {src: group_metrics(results[v][s], source[results[v][s]["cell"].values] == src, "cell")
                    for src in ("Broad", "Sanger")}
                for s in ("test_id", "unseen_cell")
            },
        }
    numbers["full_model_breakdowns"] = breakdown

    # ln IC50 distribution: training folds (from the out-of-fold calibration file) and each test subset
    with np.load(f"{CALIBRATE_DIR}/{FULL[0]}/calibration.npz") as cal:
        cal_target, cal_fold = cal["target"].astype(np.float64), cal["fold"]
    dist = {"train": ic50_stats(cal_target)}
    for k in np.unique(cal_fold):
        dist[f"fold{k + 1}"] = ic50_stats(cal_target[cal_fold == k])
    for s in SUBSETS:
        dist[s] = ic50_stats(results[VARIANTS[0]][s]["target"].values)
    numbers["ln_ic50"] = dist
    return numbers


# ----------------------------------------------------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------------------------------------------------


def verify_against_metrics_csv(numbers, results, alpha, metrics_rows):
    """Hard asserts: global metrics and per-entity coverage reproduce output/test/metrics.csv."""
    n_checked = 0
    for row in metrics_rows:
        if row["level"] != "global":
            continue
        mine = numbers["global"][row["variant"]][row["subset"]]
        assert mine["n"] == row["n"], row
        for key in ("rmse", "mae", "r2", "coverage", "mean_width"):
            assert abs(mine[key] - row[key]) < 1e-9, (row["variant"], row["subset"], key, mine[key], row[key])
        assert abs(row["target_coverage"] - (1 - alpha)) < 1e-12
        n_checked += 1
    assert n_checked == len(VARIANTS) * len(SUBSETS), n_checked
    # Per-entity coverage in metrics.csv matches the .npz files (the per-entity figure and table read metrics.csv).
    for v in VARIANTS:
        for s in SUBSETS:
            df = results[v][s]
            covered = (df["target"] >= df["lower"]) & (df["target"] <= df["upper"])
            for level_name, key in (("drug", "drug"), ("cell_line", "cell")):
                mine = covered.groupby(df[key]).mean()
                csv_rows = {int(r["entity"]): r["coverage"] for r in metrics_rows
                            if r["variant"] == v and r["subset"] == s and r["level"] == level_name}
                assert set(csv_rows) == set(mine.index.astype(int)), (v, s, level_name)
                assert max(abs(mine[e] - c) for e, c in csv_rows.items()) < 1e-9, (v, s, level_name)
    return n_checked


def verify_split(numbers, results, metadata, drug_cluster, cell_cluster, source):
    """Hard asserts tying the npz rows to the split metadata."""
    held_drugs = set(metadata["held_out_drugs"])
    held_cells = set(metadata["held_out_cell_lines"])
    df = results[VARIANTS[0]]
    assert set(df["unseen_drug"]["drug"]) == held_drugs
    assert set(df["unseen_cell"]["cell"]) == held_cells
    held_drug_clusters = set(metadata["clustering"]["drug"]["held_out_clusters"])
    held_cell_clusters = set(metadata["clustering"]["cell_line"]["held_out_clusters"])
    assert {drug_cluster[d] for d in held_drugs} == held_drug_clusters
    assert {cell_cluster[c] for c in held_cells} == held_cell_clusters
    # RNA-seq source per held-out cluster reproduces the split's own source-balance record.
    for c, expected in metadata["clustering"]["cell_line"]["source_balance"]["per_cluster"].items():
        cells = np.array([cl for cl in held_cells if cell_cluster[cl] == int(c)])
        got = {s: int((source[cells] == s).sum()) for s in ("Broad", "Sanger")}
        assert got == expected, (c, got, expected)
    # ln IC50 statistics reproduce metadata counts.
    for name, stat in numbers["ln_ic50"].items():
        meta = metadata["counts"][name]
        assert stat["n"] == meta["rows"], name
        assert abs(stat["mean"] - meta["ic50_mean"]) < 1e-9 and abs(stat["sd"] - meta["ic50_sd"]) < 1e-9, name


SPOT_CHECKS = [  # (label, path into numbers, expected, tolerance = half a unit in the last quoted digit)
    *[(f"Full (ChemBERTa) coverage {s}", ("global", "tpm_chemberta", s, "coverage"), e, 5e-5)
      for s, e in zip(SUBSETS, (0.9248, 0.8195, 0.3618, 0.3654))],
    *[(f"Full (ChemBERTa) RMSE {s}", ("global", "tpm_chemberta", s, "rmse"), e, 5e-5)
      for s, e in zip(SUBSETS, (0.8885, 1.2538, 4.3317, 4.2505))],
    ("unseen_drug within-drug RMSE Full (ChemBERTa)",
     ("unseen_drug_level_shift", "tpm_chemberta", "within_drug_rmse"), 1.446, 5e-4),
    ("unseen_drug within-drug RMSE Full (fingerprint)",
     ("unseen_drug_level_shift", "tpm_fingerprint", "within_drug_rmse"), 1.414, 5e-4),
    ("unseen_drug Pearson Full (ChemBERTa)", ("global", "tpm_chemberta", "unseen_drug", "pearson"), 0.066, 5e-4),
    ("unseen_drug Pearson Full (fingerprint)", ("global", "tpm_fingerprint", "unseen_drug", "pearson"), 0.445, 5e-4),
    ("unseen_drug Pearson Drug-only (ChemBERTa)", ("global", "chemberta", "unseen_drug", "pearson"), -0.336, 5e-4),
]


def spot_check(numbers):
    out = []
    for label, path, expected, tol in SPOT_CHECKS:
        value = numbers
        for key in path:
            value = value[key]
        out.append({"check": label, "expected": expected, "got": value, "tolerance": tol,
                    "ok": bool(abs(value - expected) <= tol)})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------------


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8,
        "mathtext.default": "regular",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.labelpad": 2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.2, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
        "hatch.linewidth": 0.6,
        "figure.dpi": FIGURE_DPI, "savefig.dpi": FIGURE_DPI,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
    })


def add_panel_labels(fig, axes, labels=("(a)", "(b)")):
    """Bold (a)/(b) in each panel's top-left corner, flush with the left edge of its y-axis label."""
    titles = [ax.set_title(label, loc="left", fontweight="bold", pad=4) for ax, label in zip(axes, labels)]
    fig.canvas.draw()  # resolve the constrained layout so the y-axis extent is known
    renderer = fig.canvas.get_renderer()
    for ax, title in zip(axes, titles):
        left = ax.yaxis.get_tightbbox(renderer).x0
        x_axes = ax.transAxes.inverted().transform((left, 0))[0]
        title.set_x(x_axes)
        title.set_ha("left")


def save(fig, name):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = f"{FIGURE_DIR}/{name}.png"
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return [path]


def variant_handles(variants=VARIANTS):
    return [Patch(facecolor=COLORS[v], edgecolor="none", label=DISPLAY[v]) for v in variants]


def grouped_bars(ax, values, width=0.8):
    """values[variant] = list over SUBSETS. Bars grouped by subset, variants in fixed order with 2-pt-ish gaps."""
    x = np.arange(len(SUBSETS))
    w = width / len(VARIANTS)
    for i, v in enumerate(VARIANTS):
        ax.bar(x + (i - (len(VARIANTS) - 1) / 2) * w, values[v], w, color=COLORS[v],
               edgecolor="white", linewidth=0.4, label=DISPLAY[v])
    ax.set_xticks(x, [SUBSET_TICK[s] for s in SUBSETS])
    ax.set_xlim(-0.5, len(SUBSETS) - 0.5)
    ax.tick_params(axis="x", length=0)


def figure_coverage(numbers, alpha):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.4), layout="constrained")
    g = numbers["global"]

    grouped_bars(ax_a, {v: [g[v][s]["coverage"] for s in SUBSETS] for v in VARIANTS})
    target, guarantee = 1 - alpha, 1 - 2 * alpha
    ax_a.axhline(target, color=INK, linestyle=(0, (4, 2)), linewidth=0.8, zorder=3)
    ax_a.axhline(guarantee, color=INK, linestyle=(0, (1, 1.5)), linewidth=0.8, zorder=3)
    # Labels sit at the right, over the unseen-drug/both groups whose bars stay well below 0.80.
    right = len(SUBSETS) - 0.5 - 0.04
    ax_a.text(right, target + 0.012, f"Target {target:.2f}", ha="right", va="bottom", color=INK)
    ax_a.text(right, guarantee - 0.015, rf"CV+ bound 1$-$2$\alpha$ = {guarantee:.2f}", ha="right", va="top",
              color=INK)
    ax_a.set_ylim(0, 1)
    ax_a.set_yticks(np.linspace(0, 1, 6))
    ax_a.set_ylabel("Empirical coverage")

    grouped_bars(ax_b, {v: [g[v][s]["mean_width"] for s in SUBSETS] for v in VARIANTS})
    ax_b.set_ylim(0, None)
    ax_b.set_ylabel(r"Mean interval width (ln IC$_{50}$)")

    fig.legend(handles=variant_handles(), loc="outside lower center", ncol=3)
    add_panel_labels(fig, (ax_a, ax_b))
    return save(fig, "coverage")


def figure_level_shift(numbers, metadata):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.4), layout="constrained")

    # (a) per-drug mean truth vs mean prediction; colour = variant, marker = held-out drug cluster
    clusters = metadata["clustering"]["drug"]["held_out_clusters"]
    markers = dict(zip(clusters, ("o", "^")))
    per_drug = numbers["unseen_drug_per_drug"]
    xs = np.array([d["mean_true"] for d in per_drug])
    for v in FULL:
        ys = np.array([d[f"mean_pred_{v}"] for d in per_drug])
        for c in clusters:
            sel = np.array([d["cluster"] == c for d in per_drug])
            ax_a.scatter(xs[sel], ys[sel], s=16, marker=markers[c], color=COLORS[v], edgecolor="white",
                         linewidth=0.4, zorder=3)
    every = np.concatenate([xs] + [[d[f"mean_pred_{v}"] for d in per_drug] for v in FULL])
    lo, hi = np.floor(every.min() - 0.3), np.ceil(every.max() + 0.3)
    ax_a.plot([lo, hi], [lo, hi], color=MUTED, linestyle=(0, (4, 2)), linewidth=0.8, zorder=2)
    ax_a.text(hi - 0.15, hi - 0.15, "y = x", ha="right", va="bottom", color=MUTED, rotation=0)
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_xlabel(r"Mean true ln IC$_{50}$")
    ax_a.set_ylabel(r"Mean predicted ln IC$_{50}$")
    cluster_handles = [Line2D([], [], marker=markers[c], linestyle="none", markersize=4, color=MUTED,
                              markeredgecolor="white", markeredgewidth=0.4, label=f"Drug cluster {c}")
                       for c in clusters]
    ax_a.legend(handles=cluster_handles, loc="lower right")

    # (b) raw vs within-drug RMSE for every variant
    level = numbers["unseen_drug_level_shift"]
    x = np.arange(len(VARIANTS))
    w = 0.36
    for i, v in enumerate(VARIANTS):
        ax_b.bar(x[i] - w / 2 - 0.01, level[v]["rmse"], w, color=COLORS[v], edgecolor=COLORS[v], linewidth=0.6)
        ax_b.bar(x[i] + w / 2 + 0.01, level[v]["within_drug_rmse"], w, facecolor="white", edgecolor=COLORS[v],
                 hatch="//////", linewidth=0.6)
    ax_b.set_xticks(x, [""] * len(VARIANTS))
    ax_b.tick_params(axis="x", length=0)
    ax_b.set_xlim(-0.6, len(VARIANTS) - 0.4)
    ax_b.set_ylim(0, None)
    ax_b.set_ylabel(r"RMSE (ln IC$_{50}$)")
    kind_handles = [Patch(facecolor=MUTED, edgecolor=MUTED, linewidth=0.6, label="Raw"),
                    Patch(facecolor="white", edgecolor=MUTED, hatch="//////", linewidth=0.6, label="Within-drug")]
    ax_b.legend(handles=kind_handles, loc="upper right", ncol=2)
    ax_b.set_ylim(0, max(level[v]["rmse"] for v in VARIANTS) * 1.18)

    fig.legend(handles=variant_handles(), loc="outside lower center", ncol=3)
    add_panel_labels(fig, (ax_a, ax_b))
    return save(fig, "level_shift")


def figure_per_entity(numbers, metrics_rows, alpha):
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.3), layout="constrained")
    variant = FULL[0]
    color = COLORS[variant]
    rng = np.random.default_rng(0)  # fixed jitter so the figure is reproducible
    for ax, level_name, ylabel in ((axes[0], "drug", "Per-drug coverage"),
                                   (axes[1], "cell_line", "Per-cell-line coverage")):
        data = [entity_coverage(metrics_rows, variant, s, level_name) for s in SUBSETS]
        x = np.arange(len(SUBSETS))
        for i, values in enumerate(data):
            ax.scatter(x[i] + rng.uniform(-0.22, 0.22, len(values)), values, s=3, color=color, alpha=0.35,
                       linewidths=0, zorder=2)
        ax.boxplot(data, positions=x, widths=0.55, whis=1.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=INK, linewidth=0.8),
                   medianprops=dict(color=INK, linewidth=1.2),
                   whiskerprops=dict(color=INK, linewidth=0.8), capprops=dict(color=INK, linewidth=0.8),
                   zorder=3)
        ax.axhline(1 - alpha, color=INK, linestyle=(0, (4, 2)), linewidth=0.8, zorder=4)
        ax.set_xticks(x, [f"{SUBSET_TICK[s]}\nn = {len(v)}" for s, v in zip(SUBSETS, data)])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(SUBSETS) - 0.5)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_ylabel(ylabel)
    add_panel_labels(fig, axes)
    return save(fig, "per_entity")


# ----------------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------------


# A plain \input right after \begin{tabular}{...} breaks on the leading \toprule ("Misplaced \noalign"), because
# \input is not expandable. The LaTeX primitive \@@input is, so the files are meant to be loaded with it.
LOAD_HINT = (r"% Load inside your tabular with \makeatletter\@@input ../output/test/<name>.tex \makeatother"
             r" (path from deliverables/; plain \input fails on \toprule).")


def table_main_results(numbers):
    g = numbers["global"]
    n_cols = 1 + 2 * len(SUBSETS)
    lines = [
        "% Generated by src/test/make_figures.py -- do not edit by hand.",
        LOAD_HINT,
        f"% Suggested column spec: l{' rr' * len(SUBSETS)}. Coverage target 0.90; coverage 3 d.p., RMSE 2 d.p.",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SUBSET_DISPLAY[s]}}}" for s in SUBSETS) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SUBSETS))),
        "Model & " + " & ".join("Coverage & RMSE" for _ in SUBSETS) + r" \\",
        r"\midrule",
    ]
    for v in VARIANTS:
        cells = [f"{g[v][s]['coverage']:.3f} & {g[v][s]['rmse']:.2f}" for s in SUBSETS]
        lines.append(f"{DISPLAY[v]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    assert all(line.count("&") in (0, n_cols - 1) or line.startswith("%") or "multicolumn" in line
               for line in lines)
    return "\n".join(lines) + "\n"


def table_per_entity(numbers):
    pe = numbers["per_entity_coverage"]

    def cells(summary):
        return (f"{summary['n_entities']} & {summary['median']:.3f} [{summary['q1']:.3f}, {summary['q3']:.3f}] & "
                f"{summary['n_below_0.90']} / {summary['n_below_0.50']}")

    lines = [
        "% Generated by src/test/make_figures.py -- do not edit by hand.",
        LOAD_HINT,
        f"% Suggested column spec: l rrr rrr. Entities with fewer than {MIN_ENTITY_ROWS} test rows are excluded.",
        "% Median [IQR] = median [25th, 75th percentile] of per-entity coverage; last column of each block counts",
        "% entities with coverage below 0.90 / below 0.50.",
        r"\toprule",
        r" & \multicolumn{3}{c}{Drugs} & \multicolumn{3}{c}{Cell lines} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Subset & $n$ & Median [IQR] & $<$0.90 / $<$0.50 & $n$ & Median [IQR] & $<$0.90 / $<$0.50 \\",
    ]
    for v in FULL:
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{DISPLAY[v]}}}}} \\"]
        for s in SUBSETS:
            lines.append(rf"\quad {SUBSET_DISPLAY[s]} & {cells(pe[v]['drug'][s])} & "
                         rf"{cells(pe[v]['cell_line'][s])} \\")
    lines.append(r"\bottomrule")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------------------------------------------------


def clean(obj, digits=6):
    """JSON-safe copy: numpy scalars -> Python, floats rounded, NaN -> null."""
    if isinstance(obj, dict):
        return {str(k): clean(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v, digits) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else round(float(obj), digits)
    return obj


def compact_json(obj, indent=0):
    """Indented JSON where any dict/list holding only scalars stays on one line."""
    pad = "  " * indent
    scalar = lambda v: not isinstance(v, (dict, list))  # noqa: E731
    if isinstance(obj, dict):
        if all(scalar(v) for v in obj.values()):
            return json.dumps(obj)
        items = [f"{pad}  {json.dumps(k)}: {compact_json(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if all(scalar(v) for v in obj):
            return json.dumps(obj)
        items = [f"{pad}  {compact_json(v, indent + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj)


def main():
    results, alpha = load_results()
    metrics_rows = load_metrics_csv()
    with open(METADATA_JSON) as f:
        metadata = json.load(f)
    with open(DRUG_CLUSTERS_JSON) as f:
        drug_cluster = {int(k): int(v) for k, v in json.load(f).items()}
    with open(CELL_CLUSTERS_JSON) as f:
        cell_cluster = {int(k): int(v) for k, v in json.load(f).items()}
    source = load_rna_source()
    drug_names = load_drug_names()

    numbers = compute_numbers(results, alpha, metrics_rows, metadata, drug_cluster, cell_cluster, source, drug_names)
    n_checked = verify_against_metrics_csv(numbers, results, alpha, metrics_rows)
    verify_split(numbers, results, metadata, drug_cluster, cell_cluster, source)
    checks = spot_check(numbers)
    numbers["checks"] = {
        "metrics_csv_global_match_1e-9": f"{n_checked} variant x subset rows: rmse, mae, r2, coverage, mean_width",
        "metrics_csv_per_entity_coverage_match_1e-9": True,
        "split_metadata_consistent": True,
        "spot_checks": checks,
    }

    set_style()
    written = []
    written += figure_coverage(numbers, alpha)
    written += figure_level_shift(numbers, metadata)
    written += figure_per_entity(numbers, metrics_rows, alpha)

    os.makedirs(TABLE_DIR, exist_ok=True)
    for name, text in (("main_results", table_main_results(numbers)), ("per_entity", table_per_entity(numbers))):
        with open(f"{TABLE_DIR}/{name}.tex", "w") as f:
            f.write(text)
        written.append(f"{TABLE_DIR}/{name}.tex")

    os.makedirs(os.path.dirname(NUMBERS_JSON), exist_ok=True)
    text = compact_json(clean(numbers))
    with open(NUMBERS_JSON, "w") as f:
        f.write(text + "\n")
    written.append(NUMBERS_JSON)

    print(text)
    print()
    for c in checks:
        status = "OK      " if c["ok"] else "MISMATCH"
        print(f"{status} {c['check']}: expected {c['expected']}, got {c['got']:.6f} (tol {c['tolerance']})")
    print(f"\nmetrics.csv: {n_checked} global rows and all per-entity coverages match to 1e-9")
    print("wrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
