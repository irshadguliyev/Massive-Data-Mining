import sys
import os
import torch
import csv

from ..preprocess.chemberta import Chemberta
from ..split.gdsc_split import GDSCsplit
from .pca import sweep_pca, pca

SAVE_PATH = 'data/transform/chemberta_pca.pt'
SWEEP_PATH = 'output/transform/chemberta_pca_sweep.csv'

chemberta = Chemberta()
gdsc = GDSCsplit('train')

indices = torch.as_tensor(gdsc.drugs, dtype=torch.long)
X = chemberta[indices]

if __name__ == '__main__':
    if len(sys.argv) < 2:
        if not os.path.exists(SWEEP_PATH):
            os.makedirs(os.path.dirname(SWEEP_PATH), exist_ok=True)
        sweep = sweep_pca(X, list(range(1, 101)))
        with open(SWEEP_PATH, 'w') as f:
            writer = csv.writer(f)
            writer.writerow(['k', 'explained_variance_ratio'])
            for k, explained_variance_ratio in sweep.items():
                writer.writerow([k, explained_variance_ratio])
    else:
        k = int(sys.argv[1])
        mean, components, explained_variance_ratio = pca(X, k)
        if not os.path.exists(SAVE_PATH):
            os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        torch.save((mean, components), SAVE_PATH)
