import os
import csv
import json
import numpy as np
import pandas as pd
import torch

from .common import load_gdsc, OUTPUT_DIR

class CellLineQC:
    """QC of the RNA-seq profile of every cell line in gdsc.pt. Reports only; exclusions live in qc_exclude.json."""
    RAW_PATH = 'data/raw/rnaseq_merged_rsem_tpm.csv'
    TPM_PATH = 'data/processed/tpm.pt'
    CELL_LINE_MAP_PATH = 'data/processed/cell_line_map.json'
    SAVE_CSV = f'{OUTPUT_DIR}/cell_line_qc.csv'
    ROBUST_Z_FLAG = -5.0

    @classmethod
    def load(cls):
        cell_lines, _, _ = load_gdsc()
        ids = np.unique(cell_lines)
        rows = np.bincount(cell_lines)[ids]

        # tpm.pt is genes x cell lines: cell line indices select columns
        tpm = torch.load(cls.TPM_PATH)
        x = tpm[:, torch.from_numpy(ids)].T.numpy().astype(np.float64)
        del tpm
        x = x[:, np.isfinite(x).all(axis=0)]

        log_x = np.log1p(x)
        median_profile = np.median(log_x, axis=0)
        centered = log_x - log_x.mean(axis=1, keepdims=True)
        median_centered = median_profile - median_profile.mean()
        corr = centered @ median_centered / (np.linalg.norm(centered, axis=1) * np.linalg.norm(median_centered))
        metrics = {'sum_tpm': x.sum(axis=1), 'frac_nonzero': (x > 0).mean(axis=1), 'corr_median_log1p': corr}

        # robust z-score: (value - median) / (1.4826 * MAD); a failed sample sits far below the bulk
        z = {}
        for name, values in metrics.items():
            mad = 1.4826 * np.median(np.abs(values - np.median(values)))
            z[name] = (values - np.median(values)) / mad

        with open(cls.CELL_LINE_MAP_PATH, 'r') as f:
            idx_to_id = {v: k for k, v in json.load(f).items()}
        header = pd.read_csv(cls.RAW_PATH, nrows=3, header=None)
        names, sources = header.iloc[1, 3:].values, header.iloc[2, 3:].values

        table = []
        for i, cell_line in enumerate(ids):
            row = {'cell_line_idx': int(cell_line), 'sanger_model_id': idx_to_id[cell_line], 'model_name': names[cell_line],
                   'data_source': sources[cell_line], 'gdsc_rows': int(rows[i])}
            for name in metrics:
                row[name] = float(metrics[name][i])
                row[f'{name}_robust_z'] = float(z[name][i])
            row['flagged'] = any(z[name][i] < cls.ROBUST_Z_FLAG for name in metrics)
            table.append(row)
        table.sort(key=lambda r: r['corr_median_log1p'])

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(cls.SAVE_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

        print(f'{len(ids)} cell lines, {x.shape[1]} genes present in all of them')
        for name, values in metrics.items():
            print(f'{name:18s} median {np.median(values):10.3f}  min {values.min():10.3f}  max {values.max():10.3f}')
        print(f'\nflagged (robust z < {cls.ROBUST_Z_FLAG} on any metric): {sum(r["flagged"] for r in table)}')
        print('lowest 10 by correlation with the median profile:')
        print(pd.DataFrame(table[:10]).drop(columns=['flagged']).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

if __name__ == '__main__':
    CellLineQC.load()
