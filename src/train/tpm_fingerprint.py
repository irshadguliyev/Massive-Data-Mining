import torch

from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.fingerprint_pca import Fingerprint_PCA
from src.data.transform.tpm_pca import TPM_PCA
from src.train.train import Hyperparameters, train


def main():
    train(
        Hyperparameters(
            epochs=100,
            batch_size=32,
            learning_rate=0.01,
            weights_path='weights/tpm_fingerprint/fold{}.pt',
            output_path='output/tpm_fingerprint.png',
            title='TPM + fingerprint cross-validation loss',
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        torch.load(Fingerprint_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
