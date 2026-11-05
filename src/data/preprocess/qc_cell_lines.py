import os
import csv
import json
import numpy as np
import pandas as pd
import torch

class CellLineQC:
    """QC of the RNA-seq profile of every GDSC2 cell line that has RNA-seq. Reports only; exclusions are listed by
    hand in qc_exclude.json, which gdsc.py applies."""
    RAW_PATH = 'data/raw/rnaseq_merged_rsem_tpm.csv'
    GDSC_PATH = 'data/raw/GDSC2.xlsx'
    TPM_PATH = 'data/processed/tpm.pt'
    CELL_LINE_MAP_PATH = 'data/processed/cell_line_map.json'
    SAVE_CSV = 'output/preprocess/cell_line_qc.csv'
    ROBUST_Z_FLAG = -5.0

    @classmethod
    def load(cls):
        # Population comes from the raw screen, not gdsc.pt, so excluded cell lines are still reported
        gdsc = pd.read_excel(cls.GDSC_PATH)
        with open(cls.CELL_LINE_MAP_PATH, 'r') as f:
            cell_line_map = json.load(f)
        model_ids = gdsc['SANGER_MODEL_ID'].astype(str)
        ids = np.unique([cell_line_map[m] for m in model_ids if m in cell_line_map])
        rows = model_ids.map(cell_line_map).value_counts()

        # tpm.pt is cell lines x genes, already restricted to genes measured in every cell line and already
        # log2(TPM + 1); the metrics use these values directly
        x = torch.load(cls.TPM_PATH)[torch.from_numpy(ids)].numpy().astype(np.float64)

        median_profile = np.median(x, axis=0)
        centered = x - x.mean(axis=1, keepdims=True)
        median_centered = median_profile - median_profile.mean()
        corr = centered @ median_centered / (np.linalg.norm(centered, axis=1) * np.linalg.norm(median_centered))
        metrics = {'sum_expression': x.sum(axis=1), 'frac_nonzero': (x > 0).mean(axis=1), 'corr_median_profile': corr}

        # robust z-score: (value - median) / (1.4826 * MAD); a failed sample sits far below the bulk
        z = {}
        for name, values in metrics.items():
            mad = 1.4826 * np.median(np.abs(values - np.median(values)))
            z[name] = (values - np.median(values)) / mad

        idx_to_id = {v: k for k, v in cell_line_map.items()}
        header = pd.read_csv(cls.RAW_PATH, nrows=3, header=None)
        names, sources = header.iloc[1, 3:].values, header.iloc[2, 3:].values

        table = []
        for i, cell_line in enumerate(ids):
            row = {'cell_line_idx': int(cell_line), 'sanger_model_id': idx_to_id[cell_line], 'model_name': names[cell_line],
                   'data_source': sources[cell_line], 'gdsc_rows': int(rows[cell_line])}
            for name in metrics:
                row[name] = float(metrics[name][i])
                row[f'{name}_robust_z'] = float(z[name][i])
            row['flagged'] = any(z[name][i] < cls.ROBUST_Z_FLAG for name in metrics)
            table.append(row)
        table.sort(key=lambda r: r['corr_median_profile'])

        os.makedirs(os.path.dirname(cls.SAVE_CSV), exist_ok=True)
        with open(cls.SAVE_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

        print(f'{len(ids)} cell lines, {x.shape[1]} genes')
        for name, values in metrics.items():
            print(f'{name:18s} median {np.median(values):10.3f}  min {values.min():10.3f}  max {values.max():10.3f}')
        print(f'\nflagged (robust z < {cls.ROBUST_Z_FLAG} on any metric): {sum(r["flagged"] for r in table)}')
        print('lowest 10 by correlation with the median profile:')
        print(pd.DataFrame(table[:10]).drop(columns=['flagged']).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

if __name__ == '__main__':
    CellLineQC.load()
