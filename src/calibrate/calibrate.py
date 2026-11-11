"""
Calibrate one five-fold ensemble with CV+.

Inputs are the fold models trained by src.train.train: weights/<variant>/fold{k}.pt was trained on every fold
except fold k, so it is the model mu_{-k} CV+ needs for the pairs in fold k.
"""
from dataclasses import dataclass
import os
import time

import numpy as np
import torch

from src.calibrate.cv_plus import oof_residuals, cv_plus_interval, point_prediction
from src.calibrate.export import export_variant
from src.train.train import _make_model

TESTS = ('test_id', 'unseen_drug', 'unseen_cell', 'unseen_both')
N_FOLDS = 5


@dataclass(frozen=True)
class CalibrationConfig:
    weights_path: str          # same template the variant was trained with, e.g. 'weights/tpm/fold{}.pt'
    data_dir: str              # per-pair results are written here: calibration.npz and one .npz per test subset
    output_path: str           # the readable summary is written to this .txt file
    title: str
    alpha: float = 0.1         # target coverage is 1 - alpha
    perm_tpm: bool = False     # True for the permuted-TPM ablation: residuals use the permuted folds it trained on
    batch_size: int = 4096
    chunk: int = 128           # test pairs per CV+ chunk


def _progress_printer(label, every=0.1):
    """Returns a progress(done, total) callback that prints about every `every` fraction, with elapsed time."""
    start, state = time.time(), {'next': every}

    def progress(done, total):
        if done >= total or done / total >= state['next']:
            print(f'\t\t{label}: {done:,}/{total:,} test pairs ({done / total:.0%}), '
                  f'{time.time() - start:.0f}s elapsed', flush=True)
            while state['next'] <= done / total:
                state['next'] += every
    return progress


def _load_models(config, cell_features, drug_features, device):
    models = []
    for fold in range(1, N_FOLDS + 1):
        model = _make_model(cell_features, drug_features, dropout=0.0).to(device)
        model.load_state_dict(torch.load(config.weights_path.format(fold), map_location=device))
        model.eval()  # BatchNorm must use running statistics
        models.append(model)
    return models


@torch.no_grad()
def _predict(model, dataset, cell_features, drug_features, device, batch_size):
    """Predictions for every pair of `dataset` (a GDSCsplit), in dataset order."""
    cell_indices = torch.as_tensor(dataset.cell_lines, dtype=torch.long, device=device)
    drug_indices = torch.as_tensor(dataset.drugs, dtype=torch.long, device=device)
    outputs = []
    for start in range(0, len(dataset), batch_size):
        cell = None if cell_features is None else cell_features[cell_indices[start:start + batch_size]]
        drug = None if drug_features is None else drug_features[drug_indices[start:start + batch_size]]
        if cell is not None and drug is not None:
            out = model(cell, drug)
        elif cell is not None:
            out = model(cell)
        else:
            out = model(drug)
        outputs.append(out.view(-1).double().cpu())
    return torch.cat(outputs).numpy()


def calibrate(config, cell_features, drug_features, gdsc_dataset):
    """CV+ intervals for each test subset."""
    os.makedirs(config.data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.output_path), exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(config.title)
    print(f'\tCalibrating on {device}, alpha={config.alpha}')
    cell_features = None if cell_features is None else cell_features.float().to(device)
    drug_features = None if drug_features is None else drug_features.float().to(device)
    print('\tLoading fold models', flush=True)
    models = _load_models(config, cell_features, drug_features, device)
    start = time.time()

    # Out-of-fold residuals: fold k is scored by the model that never trained on it (models[k]).
    fold_predictions, fold_targets, fold_pairs = [], [], []
    for k, model in enumerate(models):
        print(f'\tPredicting fold {k + 1}/{N_FOLDS} with its held-out model', flush=True)
        fold = gdsc_dataset(f'fold{k + 1}', perm_tpm=config.perm_tpm)
        fold_predictions.append(_predict(model, fold, cell_features, drug_features, device, config.batch_size))
        fold_targets.append(np.asarray(fold.ic50, dtype=np.float64))
        fold_pairs.append((np.asarray(fold.cell_lines), np.asarray(fold.drugs)))
    residuals, fold_of = oof_residuals(fold_predictions, fold_targets)
    np.savez(
        f'{config.data_dir}/calibration.npz',
        residual=residuals, fold=fold_of,
        cell=np.concatenate([c for c, _ in fold_pairs]), drug=np.concatenate([d for _, d in fold_pairs]),
        target=np.concatenate(fold_targets), prediction=np.concatenate(fold_predictions),
    )
    print(f'\tn calibration pairs = {len(residuals):,}; '
          f'out-of-fold RMSE = {np.sqrt(np.mean(residuals ** 2)):.4f} '
          f'({time.time() - start:.0f}s)', flush=True)

    for name in TESTS:
        print(f'\t{name}: predicting with all {N_FOLDS} fold models', flush=True)
        test = gdsc_dataset(name)
        # (K, m): row k = predictions of the model not trained on fold k
        test_predictions = np.stack([
            _predict(model, test, cell_features, drug_features, device, config.batch_size) for model in models
        ])
        lower, upper = cv_plus_interval(test_predictions, residuals, fold_of, config.alpha, chunk=config.chunk,
                                        progress=_progress_printer(f'{name} intervals'))
        prediction = point_prediction(test_predictions)
        target = np.asarray(test.ic50, dtype=np.float64)
        np.savez(
            f'{config.data_dir}/{name}.npz',
            cell=np.asarray(test.cell_lines), drug=np.asarray(test.drugs),
            target=target, prediction=prediction, lower=lower, upper=upper,
            alpha=config.alpha,
        )
        coverage = float(((target >= lower) & (target <= upper)).mean())
        print(f'\t{name:12s} n={len(target):6d} | coverage={coverage:.3f} | '
              f'mean width={np.mean(upper - lower):.3f} | RMSE={np.sqrt(np.mean((target - prediction) ** 2)):.4f}',
              flush=True)

    export_variant(config.data_dir, config.output_path, config.title)
    print(f'\tSaved .npz results in {config.data_dir}/ and the summary in {config.output_path}', flush=True)
