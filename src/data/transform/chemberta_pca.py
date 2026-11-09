import torch

from ..preprocess.chemberta import Chemberta
from ..split.gdsc_split import GDSCsplit
from .pca import save_pca_sweep

class Chemberta_PCA(Chemberta):
    SWEEP_PATH = 'output/transform/chemberta_pca_sweep.csv'
    PCA_PATH = 'data/transform/chemberta_pca.pt'
    SAVE_TENSOR = 'data/transform/chemberta_transformed.pt'

    @classmethod
    def load(cls):
        chemberta = Chemberta()
        gdsc = GDSCsplit('train')

        indices = torch.as_tensor(gdsc.drugs, dtype=torch.long)
        indices = torch.unique(indices)
        X = chemberta[indices]

        save_pca_sweep(X, cls.SWEEP_PATH, cls.PCA_PATH, cls.SAVE_TENSOR, chemberta)

if __name__ == '__main__':
    Chemberta_PCA.load()
