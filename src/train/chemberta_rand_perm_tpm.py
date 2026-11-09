import torch

from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.chemberta_pca import Chemberta_PCA
from src.data.transform.tpm_pca import TPM_PCA
from src.train.train import Hyperparameters, train


def main():
    train(
        Hyperparameters(
            epochs=100,
            batch_size=32,
            learning_rate=0.01,
            weights_path='weights/chemberta_rand_perm_tpm/fold{}.pt',
            output_path='output/chemberta_rand_perm_tpm.png',
            title='ChemBERTa + randomly permuted TPM cross-validation loss',
            perm_tpm=True,
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        torch.load(Chemberta_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
