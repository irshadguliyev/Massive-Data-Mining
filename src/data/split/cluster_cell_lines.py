import time
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from .common import load_gdsc, sweep, save_sweep

class CellLineClusters:
    RAW_PATH = 'data/raw/rnaseq_merged_rsem_tpm.csv'
    TPM_PATH = 'data/processed/tpm.pt'

    @classmethod
    def features(cls):
        """Clustering features for the cell lines that appear in gdsc.pt.

        Returns (features, cell_line_ids, info); row i of features is cell line index cell_line_ids[i].
        """
        cell_lines, _, _ = load_gdsc()
        ids = np.unique(cell_lines)

        # tpm.pt is cell lines x genes (genes measured in every cell line), already log2(TPM + 1): no further log
        x = torch.load(cls.TPM_PATH)[torch.from_numpy(ids)].numpy().astype(np.float64)
        nonconstant = x.std(axis=0) > 0
        x = StandardScaler().fit_transform(x[:, nonconstant])
        info = {'entity': 'cell lines', 'n': len(ids), 'n_genes': int(nonconstant.size), 'n_genes_used': int(nonconstant.sum()),
                'transform': 'drop zero-variance genes -> standardize', 'features': 'tpm.pt rows (log2(TPM + 1))'}
        return x, ids, info

    @classmethod
    def data_source(cls, ids):
        """RNA-seq data source (Broad/Sanger) of each cell line index, from the raw TPM header."""
        header = pd.read_csv(cls.RAW_PATH, nrows=3, header=None)
        assert header.iloc[2, 0] == 'data_source'
        return header.iloc[2, 3:].values[ids]

    @classmethod
    def load(cls, k_min, k_max, seed, n_init):
        start = time.time()
        x, ids, info = cls.features()
        info.update({'seed': seed, 'n_init': n_init})
        source = cls.data_source(ids)
        info['data_source_counts'] = {s: int((source == s).sum()) for s in np.unique(source)}
        print(info)
        results = sweep(x, range(k_min, k_max + 1), seed, n_init, reference=('ari_vs_data_source', source))
        info['runtime_seconds'] = round(time.time() - start, 1)
        save_sweep('cell_line', results, info)
        print(f"runtime {info['runtime_seconds']}s")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sweep k for k-means clustering of cell lines (tpm.pt, log2(TPM + 1)).')
    parser.add_argument('--k-min', type=int, default=2)
    parser.add_argument('--k-max', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-init', type=int, default=20)
    args = parser.parse_args()
    CellLineClusters.load(args.k_min, args.k_max, args.seed, args.n_init)
