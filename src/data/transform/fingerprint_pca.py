import torch

from ..preprocess.fingerprint import Fingerprint
from ..split.gdsc_split import GDSCsplit
from .pca import save_pca_sweep

class Fingerprint_PCA(Fingerprint):
    SWEEP_PATH = 'output/transform/fingerprint_pca_sweep.csv'
    PCA_PATH = 'data/transform/fingerprint_pca.pt'
    SAVE_TENSOR = 'data/transform/fingerprint_transformed.pt'

    @classmethod
    def load(cls):
        fingerprint = Fingerprint()
        gdsc = GDSCsplit('train')

        indices = torch.as_tensor(gdsc.drugs, dtype=torch.long)
        indices = torch.unique(indices)
        X = fingerprint[indices]

        save_pca_sweep(X, cls.SWEEP_PATH, cls.PCA_PATH, cls.SAVE_TENSOR, fingerprint)

if __name__ == '__main__':
    Fingerprint_PCA.load()
