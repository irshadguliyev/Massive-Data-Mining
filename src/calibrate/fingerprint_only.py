import torch

from src.calibrate.calibrate import CalibrationConfig, calibrate
from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.fingerprint_pca import Fingerprint_PCA

def main():
    calibrate(
        CalibrationConfig(
            weights_path='weights/fingerprint/fold{}.pt',
            data_dir='data/calibrate/fingerprint',
            output_path='output/calibrate/fingerprint.txt',
            title='Fingerprint CV+ calibration',
        ),
        None,
        torch.load(Fingerprint_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
