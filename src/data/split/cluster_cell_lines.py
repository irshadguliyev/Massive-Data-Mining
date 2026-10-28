import os
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from .common import load_gdsc, excluded_cell_lines, sweep, save_sweep, SPLIT_DIR

class CellLineClusters:
    RAW_PATH = 'data/raw/rnaseq_merged_rsem_tpm.csv'
    TPM_PATH = 'data/processed/tpm.pt'
    SAVE_GENE_MASK = f'{SPLIT_DIR}/gene_mask.pt'

    @classmethod
    def features(cls, pca=50, seed=42):
        """Clustering features for the cell lines that appear in gdsc.pt, minus the QC exclusions.

        Returns (features, cell_line_ids, gene_mask, info); row i of features is cell line index cell_line_ids[i],
        gene_mask holds the tpm.pt row indices of the genes measured in every one of those cell lines.
        """
        cell_lines, _, _ = load_gdsc()
        excluded = excluded_cell_lines()
        ids = np.setdiff1d(np.unique(cell_lines), excluded)

        # tpm.pt is genes x cell lines: cell line indices select columns
        tpm = torch.load(cls.TPM_PATH)
        x = tpm[:, torch.from_numpy(ids)].T.numpy().astype(np.float64)
        del tpm

        # The merged RNA-seq file has NaN for genes a source (Broad/Sanger) did not quantify
        complete = np.isfinite(x).all(axis=0)
        gene_mask = torch.from_numpy(np.flatnonzero(complete))
        x = np.log1p(x[:, complete])
        nonconstant = x.std(axis=0) > 0
        x = StandardScaler().fit_transform(x[:, nonconstant])
        info = {'entity': 'cell lines', 'n': len(ids), 'qc_excluded': excluded.tolist(), 'n_genes': int(complete.size), 'n_genes_complete': int(complete.sum()),
                'n_genes_used': int(nonconstant.sum()),
                'transform': 'drop genes with NaN in any used cell line -> log1p -> drop zero-variance genes -> standardize',
                'pca': pca, 'seed': seed}
        if pca:
            model = PCA(n_components=pca, random_state=seed)
            x = model.fit_transform(x)
            info['pca_explained_variance'] = float(model.explained_variance_ratio_.sum())
        info['features'] = f'log1p TPM, PCA {pca}' if pca else 'log1p TPM, no PCA'
        return x, ids, gene_mask, info

    @classmethod
    def save_gene_mask(cls, gene_mask):
        os.makedirs(os.path.dirname(cls.SAVE_GENE_MASK), exist_ok=True)
        torch.save(gene_mask, cls.SAVE_GENE_MASK)

    @classmethod
    def data_source(cls, ids):
        """RNA-seq data source (Broad/Sanger) of each cell line index, from the raw TPM header."""
        header = pd.read_csv(cls.RAW_PATH, nrows=3, header=None)
        assert header.iloc[2, 0] == 'data_source'
        return header.iloc[2, 3:].values[ids]

    @classmethod
    def load(cls, k_min, k_max, pca, seed, n_init):
        x, ids, gene_mask, info = cls.features(pca, seed)
        info['n_init'] = n_init
        cls.save_gene_mask(gene_mask)
        source = cls.data_source(ids)
        info['data_source_counts'] = {s: int((source == s).sum()) for s in np.unique(source)}
        print(info)
        results = sweep(x, range(k_min, k_max + 1), seed, n_init, reference=('ari_vs_data_source', source))
        save_sweep('cell_line', results, info)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sweep k for k-means clustering of cell lines (TPM).')
    parser.add_argument('--k-min', type=int, default=2)
    parser.add_argument('--k-max', type=int, default=30)
    parser.add_argument('--pca', type=int, default=50, help='number of PCA components, 0 disables PCA')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-init', type=int, default=20)
    args = parser.parse_args()
    CellLineClusters.load(args.k_min, args.k_max, args.pca, args.seed, args.n_init)
