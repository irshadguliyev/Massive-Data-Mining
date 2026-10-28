import os
import csv
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

GDSC_PATH = 'data/processed/gdsc.pt'
CELL_LINE_MAP_PATH = 'data/processed/cell_line_map.json'
DRUG_MAP_PATH = 'data/processed/drug_map.json'
QC_EXCLUDE_PATH = 'src/data/split/qc_exclude.json'
SPLIT_DIR = 'data/split'
OUTPUT_DIR = 'output/split'

SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a']


def load_gdsc():
    cell_lines, drugs, ic50 = torch.load(GDSC_PATH)
    return np.asarray(cell_lines), np.asarray(drugs), np.asarray(ic50, dtype=np.float64)


def load_qc_exclusions():
    """QC exclusions: {'cell_lines': [{cell_line_idx, sanger_model_id, model_name, reason}],
    'drugs': [{drug_idx, drug_id, drug_name, reason}]}. Excluded entities are dropped from clustering and every split."""
    with open(QC_EXCLUDE_PATH, 'r') as f:
        excluded = json.load(f)
    with open(CELL_LINE_MAP_PATH, 'r') as f:
        cell_line_map = json.load(f)
    with open(DRUG_MAP_PATH, 'r') as f:
        drug_map = json.load(f)
    for entry in excluded['cell_lines']:
        assert cell_line_map[entry['sanger_model_id']] == entry['cell_line_idx'], entry
    for entry in excluded['drugs']:
        assert drug_map[entry['drug_id']] == entry['drug_idx'], entry
    return excluded


def excluded_cell_lines():
    return np.array(sorted(entry['cell_line_idx'] for entry in load_qc_exclusions()['cell_lines']), dtype=np.int64)


def excluded_drugs():
    return np.array(sorted(entry['drug_idx'] for entry in load_qc_exclusions()['drugs']), dtype=np.int64)


def fit_kmeans(features, k, seed, n_init):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(features)


def sweep(features, ks, seed, n_init, reference=None):
    """reference: optional (name, labels) pair; adds the adjusted Rand index of each clustering against labels."""
    results = []
    for k in ks:
        kmeans = fit_kmeans(features, k, seed, n_init)
        sizes = np.bincount(kmeans.labels_, minlength=k)
        extra = {reference[0]: float(adjusted_rand_score(reference[1], kmeans.labels_))} if reference else {}
        results.append({
            'k': k,
            'inertia': float(kmeans.inertia_),
            'within_cluster_mse': float(kmeans.inertia_ / len(features)),
            'silhouette': float(silhouette_score(features, kmeans.labels_)),
            'min_size': int(sizes.min()),
            'median_size': float(np.median(sizes)),
            'max_size': int(sizes.max()),
            'n_singletons': int((sizes == 1).sum()),
            **extra,
            'sizes': sorted(sizes.tolist(), reverse=True),
        })
        print(f"k={k:3d}  inertia={kmeans.inertia_:12.1f}  silhouette={results[-1]['silhouette']:.4f}  "
              f"sizes min/med/max={sizes.min()}/{np.median(sizes):.0f}/{sizes.max()}"
              + ''.join(f'  {name}={value:.3f}' for name, value in extra.items()))
    return results


def save_sweep(name, results, info):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(f'{OUTPUT_DIR}/{name}_sweep.json', 'w') as f:
        json.dump({'info': info, 'results': results}, f, indent=2)

    columns = [c for c in results[0] if c != 'sizes']
    with open(f'{OUTPUT_DIR}/{name}_sweep.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns + ['sizes'])
        for r in results:
            writer.writerow([r[c] for c in columns] + [' '.join(map(str, r['sizes']))])

    plot_sweep(name, results, info, f'{OUTPUT_DIR}/{name}_sweep.png')


def plot_sweep(name, results, info, path):
    ks = [r['k'] for r in results]
    panels = [
        ('Within-cluster MSE (elbow)', [('within_cluster_mse', None)]),
        ('Silhouette score', [('silhouette', None)]),
        (f'Cluster size (# {info["entity"]})', [('max_size', 'largest'), ('median_size', 'median'), ('min_size', 'smallest')]),
    ]
    if 'ari_vs_data_source' in results[0]:
        panels.append(('Adjusted Rand index vs data source', [('ari_vs_data_source', None)]))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.2), facecolor=SURFACE)
    for ax, (title, series) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for i, (key, label) in enumerate(series):
            values = [r[key] for r in results]
            ax.plot(ks, values, color=SERIES[i], linewidth=2, marker='o', markersize=4, label=label)
            if label is not None:
                ax.annotate(label, (ks[-1], values[-1]), xytext=(6, 0), textcoords='offset points',
                            va='center', fontsize=9, color=TEXT_SECONDARY)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY)
            ax.set_yscale('log')
        ax.set_title(title, loc='left', fontsize=11, color=TEXT_PRIMARY)
        ax.set_xlabel('k', color=TEXT_SECONDARY)
        ax.set_xticks(ks if len(ks) <= 20 else ks[::2])
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
    fig.suptitle(f'{name} k-means sweep  (n={info["n"]}, features: {info["features"]}, seed={info["seed"]}, n_init={info["n_init"]})',
                 x=0.01, ha='left', fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
