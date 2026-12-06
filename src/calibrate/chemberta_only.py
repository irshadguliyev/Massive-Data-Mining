import torch

from src.calibrate.calibrate import CalibrationConfig, calibrate
from src.data.split.gdsc_split import GDSCsplit
from src.data.transform.chemberta_pca import Chemberta_PCA

def main():
    calibrate(
        CalibrationConfig(
            weights_path='weights/chemberta/fold{}.pt',
            data_dir='data/calibrate/chemberta',
            output_path='output/calibrate/chemberta.txt',
            title='ChemBERTa CV+ calibration',
        ),
        None,
        torch.load(Chemberta_PCA.SAVE_TENSOR),
        GDSCsplit,
    )


if __name__ == '__main__':
    main()
