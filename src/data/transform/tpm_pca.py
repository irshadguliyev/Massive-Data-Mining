import torch

from ..preprocess.tpm import TPM
from ..split.gdsc_split import GDSCsplit
from .pca import save_pca_sweep

class TPM_PCA(TPM):
    SWEEP_PATH = 'output/transform/tpm_pca_sweep.csv'
    PCA_PATH = 'data/transform/tpm_pca.pt'
    SAVE_TENSOR = 'data/transform/tpm_transformed.pt'

    @classmethod
    def load(cls):
        tpm = TPM()
        gdsc = GDSCsplit('train')
    
        indices = torch.as_tensor(gdsc.cell_lines, dtype=torch.long)
        indices = torch.unique(indices)
        X = tpm[indices]
        
        save_pca_sweep(X, cls.SWEEP_PATH, cls.PCA_PATH, cls.SAVE_TENSOR, tpm)

if __name__ == '__main__':
    TPM_PCA.load()

