import argparse
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .common import load_gdsc, sweep, save_sweep

class DrugClusters:
    CHEMBERTA_PATH = 'data/processed/chemberta.pt'

    @classmethod
    def features(cls):
        """Clustering features for the drugs that appear in gdsc.pt.

        Returns (features, drug_ids, info); row i of features is drug index drug_ids[i].
        """
        _, drugs, _ = load_gdsc()
        ids = np.unique(drugs)

        chemberta = torch.load(cls.CHEMBERTA_PATH)
        x = chemberta[torch.from_numpy(ids)].numpy().astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError('ChemBERTa embeddings contain non-finite values')

        x = StandardScaler().fit_transform(x)
        info = {'entity': 'drugs', 'n': len(ids), 'n_dims': x.shape[1], 'transform': 'standardize', 'features': 'ChemBERTa embeddings'}
        return x, ids, info

    @classmethod
    def load(cls, k_min, k_max, seed, n_init):
        x, ids, info = cls.features()
        info.update({'seed': seed, 'n_init': n_init})
        print(info)
        results = sweep(x, range(k_min, k_max + 1), seed, n_init)
        save_sweep('drug', results, info)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sweep k for k-means clustering of drugs (ChemBERTa embeddings).')
    parser.add_argument('--k-min', type=int, default=2)
    parser.add_argument('--k-max', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-init', type=int, default=20)
    args = parser.parse_args()
    DrugClusters.load(args.k_min, args.k_max, args.seed, args.n_init)
