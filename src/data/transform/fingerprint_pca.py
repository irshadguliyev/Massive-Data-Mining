import torch

from ..preprocess.fingerprint import Fingerprint
from ..split.gdsc_split import GDSCsplit
from .pca import save_pca_sweep

SAVE_PATH = 'data/transform/fingerprint_pca.pt'
SWEEP_PATH = 'output/transform/fingerprint_pca_sweep.csv'

fingerprint = Fingerprint()
gdsc = GDSCsplit('train')

indices = torch.as_tensor(gdsc.drugs, dtype=torch.long)
X = fingerprint[indices]

if __name__ == '__main__':
    save_pca_sweep(X, SWEEP_PATH, SAVE_PATH)
