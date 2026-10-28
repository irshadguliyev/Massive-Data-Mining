import argparse
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from .common import load_gdsc, excluded_drugs, sweep, save_sweep

class DrugClusters:
    CHEMBERTA_PATH = 'data/processed/chemberta.pt'

    @classmethod
    def features(cls, pca=0, seed=42):
        """Clustering features for the drugs that appear in gdsc.pt, minus the QC exclusions.

        Returns (features, drug_ids, info); row i of features is drug index drug_ids[i].
        """
        _, drugs, _ = load_gdsc()
        excluded = excluded_drugs()
        ids = np.setdiff1d(np.unique(drugs), excluded)

        chemberta = torch.load(cls.CHEMBERTA_PATH)
        x = chemberta[torch.from_numpy(ids)].numpy().astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError('ChemBERTa embeddings contain non-finite values')

        x = StandardScaler().fit_transform(x)
        info = {'entity': 'drugs', 'n': len(ids), 'qc_excluded': excluded.tolist(), 'n_dims': x.shape[1], 'transform': 'standardize', 'pca': pca, 'seed': seed}
        if pca:
            model = PCA(n_components=pca, random_state=seed)
            x = model.fit_transform(x)
            info['pca_explained_variance'] = float(model.explained_variance_ratio_.sum())
        info['features'] = f'ChemBERTa, PCA {pca}' if pca else 'ChemBERTa, no PCA'
        return x, ids, info

    @classmethod
    def load(cls, k_min, k_max, pca, seed, n_init):
        x, ids, info = cls.features(pca, seed)
        info['n_init'] = n_init
        print(info)
        results = sweep(x, range(k_min, k_max + 1), seed, n_init)
        save_sweep('drug', results, info)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sweep k for k-means clustering of drugs (ChemBERTa embeddings).')
    parser.add_argument('--k-min', type=int, default=2)
    parser.add_argument('--k-max', type=int, default=20)
    parser.add_argument('--pca', type=int, default=0, help='number of PCA components, 0 disables PCA')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-init', type=int, default=20)
    args = parser.parse_args()
    DrugClusters.load(args.k_min, args.k_max, args.pca, args.seed, args.n_init)
