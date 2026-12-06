"""
Readable summary of the calibration results.
"""
import os
import sys

import numpy as np

DATA_DIR = 'data/calibrate'
OUTPUT_DIR = 'output/calibrate'
TESTS = ('test_id', 'unseen_drug', 'unseen_cell', 'unseen_both')


def summary_text(data_dir, title=None):
    """The summary table for one variant's .npz directory, as a string. Subsets whose .npz is missing are skipped."""
    lines = [title or os.path.basename(os.path.normpath(data_dir)), '']

    path = f'{data_dir}/calibration.npz'
    if os.path.exists(path):
        residual = np.load(path)['residual']
        lines.append(f'Calibration pairs:   {len(residual):,}')
        lines.append(f'Out-of-fold RMSE:    {np.sqrt(np.mean(residual ** 2)):.4f}')

    rows, alpha = [], None
    for name in TESTS:
        path = f'{data_dir}/{name}.npz'
        if not os.path.exists(path):
            continue
        d = np.load(path)
        target, prediction, lower, upper = d['target'], d['prediction'], d['lower'], d['upper']
        alpha = float(d['alpha'])
        covered = (target >= lower) & (target <= upper)
        rows.append((name, len(target), covered.mean(), np.mean(upper - lower),
                     np.sqrt(np.mean((target - prediction) ** 2))))
    if alpha is not None:
        lines.append(f'Target coverage:     {1 - alpha:.2f} (alpha = {alpha:g})')

    lines += ['', f"{'Subset':<12}  {'n':>7}  {'Coverage':>8}  {'Mean width':>10}  {'RMSE':>7}",
              f"{'-' * 12}  {'-' * 7}  {'-' * 8}  {'-' * 10}  {'-' * 7}"]
    for name, n, coverage, width, rmse in rows:
        lines.append(f'{name:<12}  {n:>7,}  {coverage:>8.3f}  {width:>10.3f}  {rmse:>7.4f}')
    return '\n'.join(lines) + '\n'


def export_variant(data_dir, output_path, title=None):
    """Write the summary table to output_path from the .npz files in data_dir."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(summary_text(data_dir, title))


def main(variants):
    if not variants:
        variants = sorted(name for name in os.listdir(DATA_DIR) if os.path.isdir(f'{DATA_DIR}/{name}'))
    for variant in variants:
        export_variant(f'{DATA_DIR}/{variant}', f'{OUTPUT_DIR}/{variant}.txt')
        print(f'wrote {OUTPUT_DIR}/{variant}.txt')


if __name__ == '__main__':
    main(sys.argv[1:])
