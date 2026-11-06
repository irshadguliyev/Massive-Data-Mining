import torch

from ..preprocess.chemberta import Chemberta
from ..split.gdsc_split import GDSCsplit
from .pca import save_pca_sweep

SAVE_PATH = 'data/transform/chemberta_pca.pt'
SWEEP_PATH = 'output/transform/chemberta_pca_sweep.csv'

chemberta = Chemberta()
gdsc = GDSCsplit('train')

indices = torch.as_tensor(gdsc.drugs, dtype=torch.long)
X = chemberta[indices]

if __name__ == '__main__':
    save_pca_sweep(X, SWEEP_PATH, SAVE_PATH)
