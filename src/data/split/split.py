import os
import json
import hashlib
import argparse
import numpy as np
import torch

from .common import load_gdsc, fit_kmeans, GDSC_PATH, SPLIT_DIR
from .cluster_drugs import DrugClusters
from .cluster_cell_lines import CellLineClusters

TESTS = ('test_id', 'unseen_drug', 'unseen_cell', 'unseen_both')
STREAMS = ('drug_holdout', 'cell_holdout', 'test_id', 'folds', 'perm_tpm')


def fold_names(n_folds):
    return [f'fold{f + 1}' for f in range(n_folds)]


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
    streams = dict(zip(STREAMS, np.random.SeedSequence(args.seed).spawn(len(STREAMS))))

    # Final clusterings with the human-chosen k, on the same features as the sweeps
    drug_x, drug_ids, drug_info = DrugClusters.features()
    drug_labels = fit_kmeans(drug_x, args.drug_k, args.seed, args.n_init).labels_
    cell_x, cell_ids, cell_info = CellLineClusters.features()
    cell_labels = fit_kmeans(cell_x, args.cell_k, args.seed, args.n_init).labels_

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
    base = drugs.max() + 1
    pair_keys, pair_of_row = np.unique(cell_lines * base + drugs, return_inverse=True)
    drug_held, cell_held = np.isin(pair_keys % base, held_drugs), np.isin(pair_keys // base, held_cells)

    # Pair labels: 0..3 = TESTS, 4.. = folds
    pair_label = np.full(len(pair_keys), -1)
    pair_label[drug_held & ~cell_held] = TESTS.index('unseen_drug')
    pair_label[~drug_held & cell_held] = TESTS.index('unseen_cell')
    pair_label[drug_held & cell_held] = TESTS.index('unseen_both')
    in_dist = np.flatnonzero(~drug_held & ~cell_held)
    shuffled = np.random.default_rng(streams['test_id']).permutation(in_dist)
    n_test = int(round(args.test_id_frac * len(in_dist)))
    pair_label[shuffled[:n_test]] = TESTS.index('test_id')

    # Folds: random at the pair level, sizes differ by at most one pair
    train_pairs = np.random.default_rng(streams['folds']).permutation(shuffled[n_test:])
    pair_label[train_pairs] = len(TESTS) + np.arange(len(train_pairs)) * args.n_folds // len(train_pairs)

    names = list(TESTS) + fold_names(args.n_folds)
    row_label = pair_label[pair_of_row]
    indices = {name: np.flatnonzero(row_label == i).tolist() for i, name in enumerate(names)}

    # Permuted-TPM folds: shuffle cell lines within each fold; drugs and IC50 stay in place
    # indices['perm_tpm'][fold][j] = position within the fold whose cell line row j receives
    indices['perm_tpm'] = {name: np.random.default_rng(rng).permutation(len(indices[name])).tolist()
                           for name, rng in zip(fold_names(args.n_folds), streams['perm_tpm'].spawn(args.n_folds))}

    return {
        'gdsc': (cell_lines, drugs, ic50),
        'indices': indices,
        'drug_clusters': {int(d): int(c) for d, c in zip(drug_ids, drug_labels)},
        'cell_line_clusters': {int(c): int(l) for c, l in zip(cell_ids, cell_labels)},
        'held_drugs': held_drugs, 'held_cells': held_cells,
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
    }


def subset_files(cell_lines, drugs, ic50, indices, n_folds):
    """The (cell_line_idx, drug_idx, ic50) tuples written to data/split/, keyed by relative path."""
    files = {}
    for name in TESTS:
        rows = indices[name]
        files[f'test/{name}.pt'] = (cell_lines[rows].tolist(), drugs[rows].tolist(), ic50[rows].tolist())
    for name in fold_names(n_folds):
        rows = np.asarray(indices[name], dtype=int)
        files[f'train/{name}.pt'] = (cell_lines[rows].tolist(), drugs[rows].tolist(), ic50[rows].tolist())
        perm = np.asarray(indices['perm_tpm'][name], dtype=int)
        files[f'train_perm_tpm/{name}.pt'] = (cell_lines[rows[perm]].tolist(), drugs[rows].tolist(), ic50[rows].tolist())
    return files


def check_split(cell_lines, drugs, indices, held_drugs, held_cells, n_folds, files):
    """Sanity checks on a split given row indices into gdsc.pt and the subset files. Returns {check name: bool}."""
    n = len(cell_lines)
    folds = fold_names(n_folds)
    names = list(TESTS) + folds
    pair = cell_lines * (drugs.max() + 1) + drugs
    count = np.zeros(n, dtype=int)
    label = np.full(n, -1)
    for i, name in enumerate(names):
        np.add.at(count, indices[name], 1)
        label[indices[name]] = i
    is_train = label >= len(TESTS)

    def same_within_pair(values):
        order = np.argsort(pair, kind='stable')
        p, v = pair[order], values[order]
        boundary = np.r_[True, p[1:] != p[:-1]]
        first = np.maximum.accumulate(np.where(boundary, np.arange(n), 0))
        return bool((v == v[first]).all())

    def held(rows):
        rows = np.asarray(rows, dtype=int)
        return np.isin(drugs[rows], held_drugs), np.isin(cell_lines[rows], held_cells)

    checks = {}
    checks['every gdsc.pt row in exactly one test subset or fold'] = bool((count == 1).all())
    checks['replicates of a pair share train/test subset'] = same_within_pair(np.where(is_train, len(TESTS), label))
    checks['replicates of a pair share fold'] = same_within_pair(label)
    d, c = held(np.flatnonzero(is_train))
    checks['no held-out drug or cell line in any fold'] = bool(not d.any() and not c.any())
    d, c = held(indices['test_id'])
    checks['no held-out drug or cell line in test_id'] = bool(not d.any() and not c.any())
    d, c = held(indices['unseen_drug'])
    checks['unseen_drug = held-out drug, seen cell line'] = bool(d.all() and not c.any())
    d, c = held(indices['unseen_cell'])
    checks['unseen_cell = seen drug, held-out cell line'] = bool(not d.any() and c.all())
    d, c = held(indices['unseen_both'])
    checks['unseen_both = held-out drug and cell line'] = bool(d.all() and c.all())
    fold_pairs = [len(np.unique(pair[indices[f]])) for f in folds]
    checks['fold sizes differ by at most one pair'] = max(fold_pairs) - min(fold_pairs) <= 1
    fold_rows = np.array([len(indices[f]) for f in folds])
    checks['fold row counts within 1% of mean'] = bool((np.abs(fold_rows - fold_rows.mean()) <= 0.01 * fold_rows.mean()).all())

    same_multiset, unchanged, no_test_cells = True, True, True
    for f in folds:
        train_c, train_d, train_y = files[f'train/{f}.pt']
        perm_c, perm_d, perm_y = files[f'train_perm_tpm/{f}.pt']
        same_multiset &= sorted(perm_c) == sorted(train_c)
        unchanged &= perm_d == train_d and perm_y == train_y
        no_test_cells &= not np.isin(perm_c, held_cells).any()
    checks['permuted folds: same multiset of cell lines per fold'] = bool(same_multiset)
    checks['permuted folds: drugs and IC50 unchanged'] = bool(unchanged)
    checks['permuted folds: no held-out (test) cell line'] = bool(no_test_cells)
    return checks


def summarize(cell_lines, drugs, ic50, indices, n_folds):
    pair = cell_lines * (drugs.max() + 1) + drugs
    def counts(rows):
        rows = np.asarray(rows, dtype=int)
        _, multiplicity = np.unique(pair[rows], return_counts=True)
        return {'rows': len(rows), 'pairs': len(multiplicity), 'pairs_with_replicates': int((multiplicity > 1).sum()),
                'drugs': len(np.unique(drugs[rows])), 'cell_lines': len(np.unique(cell_lines[rows])),
                'ic50_mean': float(ic50[rows].mean()), 'ic50_sd': float(ic50[rows].std())}
    summary = {name: counts(indices[name]) for name in list(TESTS) + fold_names(n_folds)}
    summary['test'] = counts(sum((indices[name] for name in TESTS), []))
    summary['train'] = counts(sum((indices[f] for f in fold_names(n_folds)), []))
    return summary


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_split(result, args, files, summary, checks):
    out = args.out_dir
    for path, data in files.items():
        os.makedirs(os.path.dirname(f'{out}/{path}'), exist_ok=True)
        torch.save(data, f'{out}/{path}')
    with open(f'{out}/indices.json', 'w') as f:
        json.dump(result['indices'], f)
    with open(f'{out}/drug_clusters.json', 'w') as f:
        json.dump(result['drug_clusters'], f, indent=1)
    with open(f'{out}/cell_line_clusters.json', 'w') as f:
        json.dump(result['cell_line_clusters'], f, indent=1)

    metadata = {
        'args': vars(args),
        'gdsc_sha256': sha256(GDSC_PATH),
        'gdsc_rows': len(result['gdsc'][2]),
        'random_streams': f'numpy SeedSequence({args.seed}).spawn({len(STREAMS)}) -> {list(STREAMS)}; '
                          f'perm_tpm stream spawned into one child per fold',
        'clustering': result['clustering'],
        'held_out_drugs': result['held_drugs'].tolist(),
        'held_out_cell_lines': result['held_cells'].tolist(),
        'counts': summary,
        'pairs_with_replicates_total': int(sum(summary[name]['pairs_with_replicates'] for name in TESTS)
                                           + summary['train']['pairs_with_replicates']),
        'checks': checks,
    }
    with open(f'{out}/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)


def print_report(result, summary, checks, n_folds):
    for entity in ('drug', 'cell_line'):
        c = result['clustering'][entity]
        print(f"{entity}: k={c['k']} held-out clusters {c['held_out_clusters']} "
              f"({c['held_out_entities']} entities, {c['held_out_frac']:.1%}) after {c['orderings_tried']} ordering(s)")
    balance = result['clustering']['cell_line']['source_balance']
    print(f"cell-line held-out Broad fraction {balance['held_out_broad_frac']:.3f} "
          f"(overall {balance['overall_broad_frac']:.3f} +/- {balance['tolerance']}), per cluster {balance['per_cluster']}")
    print(f"\n{'subset':12s} {'rows':>8s} {'pairs':>8s} {'repl.':>6s} {'drugs':>6s} {'cells':>6s} {'ic50 mean':>10s} {'sd':>6s}")
    for name in list(TESTS) + ['test', 'train'] + fold_names(n_folds):
        c = summary[name]
        print(f"{name:12s} {c['rows']:8d} {c['pairs']:8d} {c['pairs_with_replicates']:6d} {c['drugs']:6d} "
              f"{c['cell_lines']:6d} {c['ic50_mean']:10.2f} {c['ic50_sd']:6.2f}")
    print()
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")


def main(args):
    result = build_split(args)
    cell_lines, drugs, ic50 = result['gdsc']
    files = subset_files(cell_lines, drugs, ic50, result['indices'], args.n_folds)
    checks = check_split(cell_lines, drugs, result['indices'], result['held_drugs'], result['held_cells'],
                         args.n_folds, files)
    if not args.skip_determinism_check:
        again = build_split(args)
        checks['same seed gives identical split'] = (again['indices'] == result['indices']
                                                     and again['drug_clusters'] == result['drug_clusters']
                                                     and again['cell_line_clusters'] == result['cell_line_clusters'])
    summary = summarize(cell_lines, drugs, ic50, result['indices'], args.n_folds)
    print_report(result, summary, checks, args.n_folds)
    save_split(result, args, files, summary, checks)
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
    parser.add_argument('--out-dir', default=SPLIT_DIR)
    parser.add_argument('--skip-determinism-check', action='store_true', help='skip rebuilding the split to confirm it is identical')
    return parser.parse_args(argv)

if __name__ == '__main__':
    main(parse_args())
