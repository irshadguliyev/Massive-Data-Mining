import torch

from src.calibrate.calibrate import CalibrationConfig, calibrate
from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.fingerprint_pca import Fingerprint_PCA
from src.data.transform.tpm_pca import TPM_PCA

def main():
    calibrate(
        CalibrationConfig(
            weights_path='weights/tpm_fingerprint/fold{}.pt',
            data_dir='data/calibrate/tpm_fingerprint',
            output_path='output/calibrate/tpm_fingerprint.txt',
            title='TPM + fingerprint CV+ calibration',
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        torch.load(Fingerprint_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
