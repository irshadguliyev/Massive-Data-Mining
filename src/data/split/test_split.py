"""Tests a saved split: rebuilds it twice from the args in its metadata.json and compares every output, then reruns
the sanity checks on the saved files through GDSCSplit. Usage: python -m src.data.split.test_split [--split-dir DIR]"""
import sys
import json
import argparse
import tempfile
import subprocess
import numpy as np
import torch

from ..preprocess.gdsc import GDSC
from .gdsc_split import GDSCSplit
from .split import SUBSETS, check_split
from .common import SPLIT_DIR

JSON_FILES = ('indices.json', 'drug_clusters.json', 'cell_line_clusters.json')
TENSOR_FILES = tuple(f'{name}.pt' for name in SUBSETS) + ('gene_mask.pt',)


def rebuild(args, out_dir):
    argv = []
    for key, value in args.items():
        if key in ('out_dir', 'skip_determinism_check'):
            continue
        argv += [f'--{key.replace("_", "-")}', str(value)]
    subprocess.run([sys.executable, '-m', 'src.data.split.split', *argv, '--out-dir', out_dir, '--skip-determinism-check'],
                   check=True, stdout=subprocess.DEVNULL)


def same_outputs(a, b):
    for name in JSON_FILES:
        with open(f'{a}/{name}') as fa, open(f'{b}/{name}') as fb:
            if json.load(fa) != json.load(fb):
                return False
    for name in TENSOR_FILES:
        ta, tb = torch.load(f'{a}/{name}'), torch.load(f'{b}/{name}')
        if not (torch.equal(ta, tb) if isinstance(ta, torch.Tensor) else ta == tb):
            return False
    with open(f'{a}/metadata.json') as fa, open(f'{b}/metadata.json') as fb:
        ma, mb = json.load(fa), json.load(fb)
    ignore = lambda m: {k: v for k, v in m.items() if k not in ('args', 'checks')}
    return ignore(ma) == ignore(mb)


def main(split_dir):
    with open(f'{split_dir}/metadata.json') as f:
        metadata = json.load(f)
    results = {}

    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        rebuild(metadata['args'], first)
        rebuild(metadata['args'], second)
        results['two rebuilds with the same seed are identical'] = same_outputs(first, second)
        results[f'rebuild matches saved split in {split_dir}'] = same_outputs(first, split_dir)

    gdsc = GDSC()
    cell_lines, drugs, ic50 = np.asarray(gdsc.cell_lines), np.asarray(gdsc.drugs), np.asarray(gdsc.ic50)
    with open(f'{split_dir}/indices.json') as f:
        indices = json.load(f)

    rows_match = True
    for name in SUBSETS:
        subset = GDSCSplit(name, split_dir=split_dir)
        rows = subset.indices
        rows_match &= (subset.cell_lines == cell_lines[rows].tolist() and subset.drugs == drugs[rows].tolist()
                       and subset.ic50 == ic50[rows].tolist())
    results['subset files equal gdsc.pt at their indices'] = bool(rows_match)

    n_folds = metadata['args']['n_folds']
    by_fold = [GDSCSplit('train', folds=[f], split_dir=split_dir).indices for f in range(n_folds)]
    rest = [GDSCSplit('train', folds=[g for g in range(n_folds) if g != f], split_dir=split_dir).indices for f in range(n_folds)]
    results['GDSCSplit folds partition train'] = sorted(sum(by_fold, [])) == sorted(indices['train'])
    results['GDSCSplit fold complements are disjoint from the fold'] = all(not set(a) & set(b) for a, b in zip(by_fold, rest))

    qc = metadata['qc_exclusions']
    checks = check_split(cell_lines, drugs, indices, metadata['held_out_drugs'], metadata['held_out_cell_lines'],
                         [e['drug_idx'] for e in qc['drugs']], [e['cell_line_idx'] for e in qc['cell_lines']], n_folds)
    results.update(checks)

    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(results.values()):
        raise SystemExit('split tests failed')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split-dir', default=SPLIT_DIR)
    main(parser.parse_args().split_dir)
