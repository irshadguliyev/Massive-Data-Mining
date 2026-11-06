import torch

from ..preprocess.fingerprint import Fingerprint
from ..split.gdsc_split import GDSCsplit
from .pca import save_pca_sweep

SAVE_PATH = 'data/transform/fingerprint_pca.pt'
SWEEP_PATH = 'output/transform/fingerprint_pca_sweep.csv'
    
if __name__ == '__main__':
    fingerprint = Fingerprint()
    gdsc = GDSCsplit('train')

    indices = torch.as_tensor(gdsc.drugs, dtype=torch.long)
    indices = torch.unique(indices)
    X = fingerprint[indices]

    save_pca_sweep(X, SWEEP_PATH, SAVE_PATH)
