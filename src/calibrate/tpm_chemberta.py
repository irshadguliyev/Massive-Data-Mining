import torch

from src.calibrate.calibrate import CalibrationConfig, calibrate
from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.chemberta_pca import Chemberta_PCA
from src.data.transform.tpm_pca import TPM_PCA

def main():
    calibrate(
        CalibrationConfig(
            weights_path='weights/tpm_chemberta/fold{}.pt',
            data_dir='data/calibrate/tpm_chemberta',
            output_path='output/calibrate/tpm_chemberta.txt',
            title='TPM + ChemBERTa CV+ calibration',
        ),
        torch.load(TPM_PCA.SAVE_TENSOR),
        torch.load(Chemberta_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
