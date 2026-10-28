import os
import json
import hashlib
import argparse
import numpy as np
import torch

from .common import load_gdsc, load_qc_exclusions, fit_kmeans, GDSC_PATH, SPLIT_DIR
from .cluster_drugs import DrugClusters
from .cluster_cell_lines import CellLineClusters

SUBSETS = ('train', 'test_id', 'unseen_drug', 'unseen_cell', 'unseen_both')
STREAMS = ('drug_holdout', 'cell_holdout', 'test_id', 'folds')


def greedy_holdout(sizes, order, frac, max_frac):
    """Visit clusters in order; skip any cluster larger than max_frac of the entities and add a cluster
    when it brings the held-out entity count closer to frac * n."""
    n = sizes.sum()
    target, total, chosen = frac * n, 0, []
    for c in order:
        if sizes[c] > max_frac * n:
            continue
        if abs(total + sizes[c] - target) < abs(total - target):
            chosen.append(int(c))
            total += sizes[c]
    return sorted(chosen)


def choose_holdout(labels, frac, max_frac, rng, accept=None, max_orderings=10000):
    """Try seeded cluster orderings in sequence; return the first held-out set that accept() allows,
    with the number of orderings tried."""
    sizes = np.bincount(labels)
    for tried in range(1, max_orderings + 1):
        chosen = greedy_holdout(sizes, rng.permutation(len(sizes)), frac, max_frac)
        if chosen and (accept is None or accept(np.isin(labels, chosen))):
            return chosen, tried
    raise RuntimeError(f'no held-out cluster set satisfied the constraints in {max_orderings} orderings')


def build_split(args):
    cell_lines, drugs, ic50 = load_gdsc()
    qc = load_qc_exclusions()
    excluded_cells = [e['cell_line_idx'] for e in qc['cell_lines']]
    excluded_drugs = [e['drug_idx'] for e in qc['drugs']]
    kept = ~np.isin(cell_lines, excluded_cells) & ~np.isin(drugs, excluded_drugs)
    streams = dict(zip(STREAMS, np.random.SeedSequence(args.seed).spawn(len(STREAMS))))

    # Final clusterings with the human-chosen k, on the same features as the sweeps
    drug_x, drug_ids, drug_info = DrugClusters.features(args.drug_pca, args.seed)
    drug_labels = fit_kmeans(drug_x, args.drug_k, args.seed, args.n_init).labels_
    cell_x, cell_ids, gene_mask, cell_info = CellLineClusters.features(args.cell_pca, args.seed)
    cell_labels = fit_kmeans(cell_x, args.cell_k, args.seed, args.n_init).labels_
    assert np.array_equal(drug_ids, np.unique(drugs[kept])) and np.array_equal(cell_ids, np.unique(cell_lines[kept]))

    held_drug_clusters, drug_orderings = choose_holdout(
        drug_labels, args.drug_holdout_frac, args.max_cluster_frac, np.random.default_rng(streams['drug_holdout']))

    source = CellLineClusters.data_source(cell_ids)
    broad_frac = float((source == 'Broad').mean())
    def balanced(mask):
        return abs((source[mask] == 'Broad').mean() - broad_frac) <= args.source_balance_tol
    held_cell_clusters, cell_orderings = choose_holdout(
        cell_labels, args.cell_holdout_frac, args.max_cluster_frac, np.random.default_rng(streams['cell_holdout']),
        accept=balanced)

    held_drugs = drug_ids[np.isin(drug_labels, held_drug_clusters)]
    held_cells = cell_ids[np.isin(cell_labels, held_cell_clusters)]

    # Unit of assignment: unique (cell line, drug) pair, so replicate measurements share a subset and fold
    rows = np.flatnonzero(kept)
    pair_keys, pair_of_row = np.unique(cell_lines[rows] * (drugs.max() + 1) + drugs[rows], return_inverse=True)
    pair_cell, pair_drug = pair_keys // (drugs.max() + 1), pair_keys % (drugs.max() + 1)
    drug_held, cell_held = np.isin(pair_drug, held_drugs), np.isin(pair_cell, held_cells)

    pair_subset = np.full(len(pair_keys), -1)
    pair_subset[drug_held & ~cell_held] = SUBSETS.index('unseen_drug')
    pair_subset[~drug_held & cell_held] = SUBSETS.index('unseen_cell')
    pair_subset[drug_held & cell_held] = SUBSETS.index('unseen_both')
    in_dist = np.flatnonzero(~drug_held & ~cell_held)
    shuffled = np.random.default_rng(streams['test_id']).permutation(in_dist)
    n_test = int(round(args.test_id_frac * len(in_dist)))
    pair_subset[shuffled[:n_test]] = SUBSETS.index('test_id')
    train_pairs = shuffled[n_test:]
    pair_subset[train_pairs] = SUBSETS.index('train')

    # Folds: random at the pair level, sizes differ by at most one pair
    pair_fold = np.full(len(pair_keys), -1)
    order = np.random.default_rng(streams['folds']).permutation(train_pairs)
    pair_fold[order] = np.arange(len(order)) * args.n_folds // len(order)

    row_subset, row_fold = pair_subset[pair_of_row], pair_fold[pair_of_row]
    indices = {name: rows[row_subset == i].tolist() for i, name in enumerate(SUBSETS)}
    indices['train_fold'] = row_fold[row_subset == SUBSETS.index('train')].tolist()

    return {
        'gdsc': (cell_lines, drugs, ic50),
        'indices': indices,
        'gene_mask': gene_mask,
        'drug_clusters': {int(d): int(c) for d, c in zip(drug_ids, drug_labels)},
        'cell_line_clusters': {int(c): int(l) for c, l in zip(cell_ids, cell_labels)},
        'held_drugs': held_drugs, 'held_cells': held_cells,
        'excluded_drugs': excluded_drugs, 'excluded_cells': excluded_cells,
        'clustering': {
            'drug': {'k': args.drug_k, 'features': drug_info, 'sizes': np.bincount(drug_labels).tolist(),
                     'held_out_clusters': held_drug_clusters, 'orderings_tried': drug_orderings,
                     'held_out_entities': len(held_drugs), 'held_out_frac': len(held_drugs) / len(drug_ids)},
            'cell_line': {'k': args.cell_k, 'features': cell_info, 'sizes': np.bincount(cell_labels).tolist(),
                          'held_out_clusters': held_cell_clusters, 'orderings_tried': cell_orderings,
                          'held_out_entities': len(held_cells), 'held_out_frac': len(held_cells) / len(cell_ids),
                          'source_balance': {
                              'overall_broad_frac': broad_frac, 'tolerance': args.source_balance_tol,
                              'held_out_broad_frac': float((source[np.isin(cell_labels, held_cell_clusters)] == 'Broad').mean()),
                              'per_cluster': {int(c): {s: int(((cell_labels == c) & (source == s)).sum()) for s in ('Broad', 'Sanger')}
                                              for c in held_cell_clusters}}},
        },
        'qc': qc,
    }


def check_split(cell_lines, drugs, indices, held_drugs, held_cells, excluded_drugs, excluded_cells, n_folds):
    """Sanity checks on a split given row indices into gdsc.pt. Returns {check name: bool}."""
    n = len(cell_lines)
    kept = ~np.isin(cell_lines, excluded_cells) & ~np.isin(drugs, excluded_drugs)
    count = np.zeros(n, dtype=int)
    for name in SUBSETS:
        np.add.at(count, indices[name], 1)
    pair = cell_lines * (drugs.max() + 1) + drugs
    subset_of_row = np.full(n, -1)
    for i, name in enumerate(SUBSETS):
        subset_of_row[indices[name]] = i
    train = np.asarray(indices['train'])
    fold_of_row = np.full(n, -1)
    fold_of_row[train] = indices['train_fold']

    def same_within_pair(values):
        order = np.argsort(pair, kind='stable')
        p, v = pair[order], values[order]
        boundary = np.r_[True, p[1:] != p[:-1]]
        first = np.maximum.accumulate(np.where(boundary, np.arange(n), 0))
        return bool((v == v[first]).all())

    def entities(name):
        rows = np.asarray(indices[name], dtype=int)
        return np.isin(drugs[rows], held_drugs), np.isin(cell_lines[rows], held_cells)

    checks = {}
    checks['every kept row in exactly one subset'] = bool((count[kept] == 1).all())
    checks['QC-excluded rows in no subset'] = bool((count[~kept] == 0).all())
    checks['replicates of a pair share subset'] = same_within_pair(subset_of_row)
    checks['replicates of a pair share fold'] = same_within_pair(fold_of_row)
    for name in ('train', 'test_id'):
        d, c = entities(name)
        checks[f'no held-out drug or cell line in {name}'] = bool(not d.any() and not c.any())
    d, c = entities('unseen_drug')
    checks['unseen_drug = held-out drug, seen cell line'] = bool(d.all() and not c.any())
    d, c = entities('unseen_cell')
    checks['unseen_cell = seen drug, held-out cell line'] = bool(not d.any() and c.all())
    d, c = entities('unseen_both')
    checks['unseen_both = held-out drug and cell line'] = bool(d.all() and c.all())
    folds = np.asarray(indices['train_fold'])
    checks['folds partition train'] = bool(len(folds) == len(train) and set(folds.tolist()) == set(range(n_folds)))
    fold_pairs = [len(np.unique(pair[train[folds == f]])) for f in range(n_folds)]
    checks['fold sizes differ by at most one pair'] = max(fold_pairs) - min(fold_pairs) <= 1
    fold_rows = np.bincount(folds, minlength=n_folds)
    checks['fold row counts within 1% of mean'] = bool((np.abs(fold_rows - fold_rows.mean()) <= 0.01 * fold_rows.mean()).all())
    return checks


def summarize(cell_lines, drugs, indices, n_folds):
    pair = cell_lines * (drugs.max() + 1) + drugs
    def counts(rows):
        rows = np.asarray(rows, dtype=int)
        _, multiplicity = np.unique(pair[rows], return_counts=True)
        return {'rows': len(rows), 'pairs': len(multiplicity), 'pairs_with_replicates': int((multiplicity > 1).sum()),
                'drugs': len(np.unique(drugs[rows])), 'cell_lines': len(np.unique(cell_lines[rows]))}
    summary = {name: counts(indices[name]) for name in SUBSETS}
    train, folds = np.asarray(indices['train']), np.asarray(indices['train_fold'])
    summary['folds'] = {f: counts(train[folds == f]) for f in range(n_folds)}
    return summary


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_split(result, args, summary, checks):
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    cell_lines, drugs, ic50 = result['gdsc']
    indices = result['indices']

    # Same format as data/processed/gdsc.pt: [cell_lines, drugs, ic50] as Python lists
    for name in SUBSETS:
        rows = indices[name]
        torch.save([cell_lines[rows].tolist(), drugs[rows].tolist(), ic50[rows].tolist()], f'{out}/{name}.pt')
    with open(f'{out}/indices.json', 'w') as f:
        json.dump(indices, f)
    with open(f'{out}/drug_clusters.json', 'w') as f:
        json.dump(result['drug_clusters'], f, indent=1)
    with open(f'{out}/cell_line_clusters.json', 'w') as f:
        json.dump(result['cell_line_clusters'], f, indent=1)
    torch.save(result['gene_mask'], f'{out}/gene_mask.pt')

    excluded_rows = {
        'cell_lines': {e['sanger_model_id']: int((cell_lines == e['cell_line_idx']).sum()) for e in result['qc']['cell_lines']},
        'drugs': {e['drug_id']: int((drugs == e['drug_idx']).sum()) for e in result['qc']['drugs']},
    }
    metadata = {
        'args': vars(args),
        'gdsc_sha256': sha256(GDSC_PATH),
        'gdsc_rows': len(ic50),
        'qc_exclusions': result['qc'],
        'qc_excluded_rows': excluded_rows,
        'qc_excluded_rows_total': int(len(ic50) - sum(summary[name]['rows'] for name in SUBSETS)),
        'clustering': result['clustering'],
        'held_out_drugs': result['held_drugs'].tolist(),
        'held_out_cell_lines': result['held_cells'].tolist(),
        'counts': summary,
        'pairs_with_replicates_total': int(sum(summary[name]['pairs_with_replicates'] for name in SUBSETS)),
        'gene_mask_size': len(result['gene_mask']),
        'checks': checks,
    }
    with open(f'{out}/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)


def print_report(result, summary, checks):
    for entity in ('drug', 'cell_line'):
        c = result['clustering'][entity]
        print(f"{entity}: k={c['k']} held-out clusters {c['held_out_clusters']} "
              f"({c['held_out_entities']} entities, {c['held_out_frac']:.1%}) after {c['orderings_tried']} ordering(s)")
    balance = result['clustering']['cell_line']['source_balance']
    print(f"cell-line held-out Broad fraction {balance['held_out_broad_frac']:.3f} "
          f"(overall {balance['overall_broad_frac']:.3f} +/- {balance['tolerance']}), per cluster {balance['per_cluster']}")
    print(f"\n{'subset':12s} {'rows':>8s} {'pairs':>8s} {'repl.':>6s} {'drugs':>6s} {'cells':>6s}")
    for name, c in [(n, summary[n]) for n in SUBSETS] + [(f'fold {f}', c) for f, c in summary['folds'].items()]:
        print(f"{name:12s} {c['rows']:8d} {c['pairs']:8d} {c['pairs_with_replicates']:6d} {c['drugs']:6d} {c['cell_lines']:6d}")
    print()
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")


def main(args):
    result = build_split(args)
    cell_lines, drugs, _ = result['gdsc']
    checks = check_split(cell_lines, drugs, result['indices'], result['held_drugs'], result['held_cells'],
                         result['excluded_drugs'], result['excluded_cells'], args.n_folds)
    if not args.skip_determinism_check:
        again = build_split(args)
        checks['same seed gives identical split'] = (again['indices'] == result['indices']
                                                     and again['drug_clusters'] == result['drug_clusters']
                                                     and again['cell_line_clusters'] == result['cell_line_clusters'])
    summary = summarize(cell_lines, drugs, result['indices'], args.n_folds)
    print_report(result, summary, checks)
    save_split(result, args, summary, checks)
    print(f'\nsaved to {args.out_dir}/')
    if not all(checks.values()):
        raise SystemExit('sanity checks failed')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Cluster-based train/test split and CV folds for GDSC2.')
    parser.add_argument('--drug-k', type=int, required=True, help='number of drug clusters (pick from output/split/drug_sweep.png)')
    parser.add_argument('--cell-k', type=int, required=True, help='number of cell-line clusters (pick from output/split/cell_line_sweep.png)')
    parser.add_argument('--drug-holdout-frac', type=float, default=0.15, help='target fraction of drugs in held-out clusters')
    parser.add_argument('--cell-holdout-frac', type=float, default=0.15, help='target fraction of cell lines in held-out clusters')
    parser.add_argument('--max-cluster-frac', type=float, default=0.25, help='never hold out a cluster larger than this fraction of its entities')
    parser.add_argument('--source-balance-tol', type=float, default=0.10,
                        help='held-out cell lines must have a Broad fraction within this of the overall Broad fraction')
    parser.add_argument('--test-id-frac', type=float, default=0.10, help='fraction of in-distribution pairs sampled into test_id')
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-init', type=int, default=20)
    parser.add_argument('--drug-pca', type=int, default=0, help='PCA components for drug features, 0 disables PCA')
    parser.add_argument('--cell-pca', type=int, default=50, help='PCA components for cell-line features, 0 disables PCA')
    parser.add_argument('--out-dir', default=SPLIT_DIR)
    parser.add_argument('--skip-determinism-check', action='store_true', help='skip rebuilding the split to confirm it is identical')
    return parser.parse_args(argv)

if __name__ == '__main__':
    main(parse_args())
