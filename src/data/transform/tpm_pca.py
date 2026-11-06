import torch

from ..preprocess.tpm import TPM
from ..split.gdsc_split import GDSCsplit
from .pca import save_pca_sweep

SAVE_PATH = 'data/transform/tpm_pca.pt'
SWEEP_PATH = 'output/transform/tpm_pca_sweep.csv'

if __name__ == '__main__':
    tpm = TPM()
    gdsc = GDSCsplit('train')

    indices = torch.as_tensor(gdsc.cell_lines, dtype=torch.long)
    indices = torch.unique(indices)
    X = tpm[indices]
    
    save_pca_sweep(X, SWEEP_PATH, SAVE_PATH)
