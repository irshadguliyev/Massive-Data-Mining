import torch

from src.calibrate.calibrate import CalibrationConfig, calibrate
from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.tpm_pca import TPM_PCA

def main():
    calibrate(
        CalibrationConfig(
            weights_path='weights/tpm/fold{}.pt',
            data_dir='data/calibrate/tpm',
            output_path='output/calibrate/tpm.txt',
            title='TPM CV+ calibration',
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        None,
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
