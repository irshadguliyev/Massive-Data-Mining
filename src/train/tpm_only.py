import torch

from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.tpm_pca import TPM_PCA
from src.train.train import Hyperparameters, train


def main():
    train(
        Hyperparameters(
            weights_path='weights/tpm/fold{}.pt',
            output_path='output/train/tpm.png',
            title='TPM cross-validation loss',
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        None,
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
