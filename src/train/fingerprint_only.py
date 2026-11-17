import torch

from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.fingerprint_pca import Fingerprint_PCA
from src.train.train import Hyperparameters, train


def main():
    train(
        Hyperparameters(
            weights_path='weights/fingerprint/fold{}.pt',
            output_path='output/train/fingerprint.png',
            title='Fingerprint cross-validation loss',
        ),
        None,
        torch.load(Fingerprint_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
