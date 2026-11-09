import torch

from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.tpm_pca import TPM_PCA
from src.train.train import Hyperparameters, train


def main():
    train(
        Hyperparameters(
            epochs=100,
            batch_size=32,
            learning_rate=0.01,
            weights_path='weights/tpm/fold{}.pt',
            output_path='output/tpm.png',
            title='TPM cross-validation loss',
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        None,
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
