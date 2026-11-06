import sys
import os
import torch
import csv

from ..preprocess.fingerprint import Fingerprint
from ..split.gdsc_split import GDSCsplit
from .pca import sweep_pca

SAVE_PATH = 'data/transform/fingerprint_pca.pt'
SWEEP_PATH = 'output/transform/fingerprint_pca_sweep.csv'

fingerprint = Fingerprint()
gdsc = GDSCsplit('train')

indices = torch.as_tensor(gdsc.drugs, dtype=torch.long)
X = fingerprint[indices]

if __name__ == '__main__':
    if not os.path.exists(SWEEP_PATH):
        os.makedirs(os.path.dirname(SWEEP_PATH), exist_ok=True)
    sweep, mean, components = sweep_pca(X, list(range(1, 201)))
    with open(SWEEP_PATH, 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['k', 'explained_variance_ratio'])
        for k, explained_variance_ratio in sweep.items():
            writer.writerow([k, explained_variance_ratio])

    if len(sys.argv) >= 2:
        threshold = float(sys.argv[1])
        k = next(k for k, explained_variance_ratio in sweep.items() if explained_variance_ratio >= threshold)
        if not os.path.exists(SAVE_PATH):
            os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        torch.save((mean, components[:, :k]), SAVE_PATH)
