import sys
import os
import torch
import csv

from ..preprocess.fingerprint import Fingerprint
from ..split.gdsc_split import GDSCsplit
from .pca import sweep_pca, pca

SAVE_PATH = 'data/transform/fingerprint_pca.pt'
SWEEP_PATH = 'output/transform/fingerprint_pca_sweep.csv'

fingerprint = Fingerprint()
gdsc = GDSCsplit('train')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
X = torch.empty(len(gdsc), len(fingerprint[0]), device=device)
for i in range(len(gdsc)):
    _, idx, _ = gdsc[i]
    X[i] = fingerprint[idx]

if __name__ == '__main__':
    if len(sys.argv) < 2:
        if not os.path.exists(SWEEP_PATH):
            os.makedirs(os.path.dirname(SWEEP_PATH), exist_ok=True)
        sweep = sweep_pca(X, list(range(1, 101)))
        with open(SWEEP_PATH, 'w') as f:
            writer = csv.writer(f)
            writer.writerow(['n_components', 'explained_variance_ratio'])
            for n_components, result in sweep.items():
                explained_variance_ratio = result['explained_variance_ratio'].tolist()
                writer.writerow([n_components, explained_variance_ratio])
    else:
        n_components = int(sys.argv[1])
        mean, components, explained_variance_ratio = pca(X, n_components)
        if not os.path.exists(SAVE_PATH):
            os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        torch.save((mean, components), SAVE_PATH)
