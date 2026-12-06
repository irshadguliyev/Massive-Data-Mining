import torch

from src.calibrate.calibrate import CalibrationConfig, calibrate
from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.chemberta_pca import Chemberta_PCA
from src.data.transform.tpm_pca import TPM_PCA

def main():
    calibrate(
        CalibrationConfig(
            weights_path='weights/chemberta_rand_perm_tpm/fold{}.pt',
            data_dir='data/calibrate/chemberta_rand_perm_tpm',
            output_path='output/calibrate/chemberta_rand_perm_tpm.txt',
            title='ChemBERTa + randomly permuted TPM CV+ calibration',
            perm_tpm=True,
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        torch.load(Chemberta_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
