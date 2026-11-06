"""Tests a saved split: rebuilds it twice from the args in its metadata.json and compares every output, then reruns
the sanity checks on the saved files through GDSCsplit. Usage: python -m src.data.split.test_split [--split-dir DIR]"""
import os
import sys
import json
import argparse
import tempfile
import subprocess
import numpy as np
import torch

from ..preprocess.gdsc import GDSC
from .gdsc_split import GDSCsplit
from .split import TESTS, fold_names, check_split
from .common import SPLIT_DIR

JSON_FILES = ('indices.json', 'drug_clusters.json', 'cell_line_clusters.json')


def data_files(split_dir):
    return sorted(os.path.relpath(os.path.join(root, f), split_dir)
                  for root, _, names in os.walk(split_dir) for f in names if f.endswith('.pt'))


def rebuild(args, out_dir):
    argv = []
    for key, value in args.items():
        if key in ('out_dir', 'skip_determinism_check'):
            continue
        argv += [f'--{key.replace("_", "-")}', str(value)]
    subprocess.run([sys.executable, '-m', 'src.data.split.split', *argv, '--out-dir', out_dir, '--skip-determinism-check'],
                   check=True, stdout=subprocess.DEVNULL)


def same_outputs(a, b):
    if data_files(a) != data_files(b):
        return False
    for name in JSON_FILES:
        with open(f'{a}/{name}') as fa, open(f'{b}/{name}') as fb:
            if json.load(fa) != json.load(fb):
                return False
    for name in data_files(a):
        if torch.load(f'{a}/{name}') != torch.load(f'{b}/{name}'):
            return False
    with open(f'{a}/metadata.json') as fa, open(f'{b}/metadata.json') as fb:
        ma, mb = json.load(fa), json.load(fb)
    ignore = lambda m: {k: v for k, v in m.items() if k not in ('args', 'checks')}
    return ignore(ma) == ignore(mb)


def main(split_dir):
    with open(f'{split_dir}/metadata.json') as f:
        metadata = json.load(f)
    n_folds = metadata['args']['n_folds']
    folds = fold_names(n_folds)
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

    # Load every file through the public interface
    loaded = {}
    for name in TESTS:
        ds = GDSCsplit(name, split_dir=split_dir)
        loaded[f'test/{name}.pt'] = (ds.cell_lines, ds.drugs, ds.ic50)
    test = GDSCsplit('test', split_dir=split_dir)
    loaded['test'] = (test.cell_lines, test.drugs, test.ic50)
    for name in folds:
        for perm, sub in ((False, 'train'), (True, 'train_perm_tpm')):
            ds = GDSCsplit(name, perm_tpm=perm, split_dir=split_dir)
            loaded[f'{sub}/{name}.pt'] = (ds.cell_lines, ds.drugs, ds.ic50)

    matches = all(loaded[f'test/{name}.pt'] == (cell_lines[indices[name]].tolist(), drugs[indices[name]].tolist(),
                                                ic50[indices[name]].tolist()) for name in TESTS)
    aggregate_test_matches = loaded['test'] == tuple(
        sum((loaded[f'test/{name}.pt'][i] for name in TESTS), []) for i in range(3))
    matches &= aggregate_test_matches
    results["GDSCsplit('test') is all test subsets in order"] = aggregate_test_matches
    matches &= all(loaded[f'train/{name}.pt'] == (cell_lines[indices[name]].tolist(), drugs[indices[name]].tolist(),
                                                 ic50[indices[name]].tolist()) for name in folds)
    results['test and fold files equal gdsc.pt at indices.json rows'] = bool(matches)
    perm_matches = all(loaded[f'train_perm_tpm/{name}.pt'][0]
                       == cell_lines[np.asarray(indices[name])[indices['perm_tpm'][name]]].tolist() for name in folds)
    results['permuted fold cell lines follow indices.json perm_tpm'] = bool(perm_matches)

    train = GDSCsplit('train', split_dir=split_dir)
    results["GDSCsplit('train') is the 5 folds in order"] = (
        (train.cell_lines, train.drugs, train.ic50)
        == tuple(sum((list(loaded[f'train/{name}.pt'][i]) for name in folds), []) for i in range(3)))
    perm_train = GDSCsplit('train', perm_tpm=True, split_dir=split_dir)
    results["GDSCsplit('train', perm_tpm=True) is the 5 permuted folds in order"] = (
        perm_train.cell_lines == sum((loaded[f'train_perm_tpm/{name}.pt'][0] for name in folds), []))
    results['GDSCsplit len/getitem match GDSC format'] = (
        len(train) == len(train.ic50) and train[0] == (train.cell_lines[0], train.drugs[0], train.ic50[0]))
    try:
        GDSCsplit('unseen_drug', perm_tpm=True, split_dir=split_dir)
        results['perm_tpm=True with a test subset raises'] = False
    except ValueError:
        results['perm_tpm=True with a test subset raises'] = True
    checks = check_split(cell_lines, drugs, indices, metadata['held_out_drugs'], metadata['held_out_cell_lines'],
                         n_folds, loaded)
    results.update(checks)

    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(results.values()):
        raise SystemExit('split tests failed')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split-dir', default=SPLIT_DIR)
    main(parser.parse_args().split_dir)
