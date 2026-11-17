from dataclasses import dataclass
import os

import matplotlib.pyplot as plt
import torch
from torch.utils.data import ConcatDataset, DataLoader

from src.models.cell_model import CellModel
from src.models.drug_model import DrugModel
from src.models.full_model import FullModel


@dataclass(frozen=True)
class Hyperparameters:
    weights_path: str
    output_path: str
    title: str
    early_stopping_patience: int = 10
    batch_size: int = 32
    learning_rate: float = 0.01
    weight_decay: float = 1e-5
    dropout: float = 0.1
    num_workers: int = 4
    scheduler_factor: float = 0.5
    scheduler_patience: int = 4
    perm_tpm: bool = False


def _make_loaders(hyperparameters, dataset):
    folds = [
        dataset(f'fold{i}', perm_tpm=hyperparameters.perm_tpm)
        for i in range(1, 6)
    ]
    loaders = []
    for validation_fold, validation_dataset in enumerate(folds):
        training_dataset = ConcatDataset(
            folds[:validation_fold] + folds[validation_fold + 1:]
        )
        loaders.append((
            DataLoader(
                training_dataset,
                batch_size=hyperparameters.batch_size,
                shuffle=True,
                num_workers=hyperparameters.num_workers,
            ),
            DataLoader(
                validation_dataset,
                batch_size=hyperparameters.batch_size,
                num_workers=hyperparameters.num_workers,
            ),
        ))
    return loaders


def _make_model(cell_features, drug_features, dropout):
    if cell_features is not None and drug_features is not None:
        return FullModel(
            cell_dim=cell_features.shape[1],
            drug_dim=drug_features.shape[1],
            dropout=dropout,
        )
    if cell_features is not None:
        return CellModel(cell_dim=cell_features.shape[1], dropout=dropout)
    if drug_features is not None:
        return DrugModel(drug_dim=drug_features.shape[1], dropout=dropout)
    raise ValueError('At least one feature tensor is required')


def _run_epoch(
    model,
    loader,
    cell_features,
    drug_features,
    loss_function,
    optimizer=None,
    device='cpu',
):
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_samples = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for cell_indices, drug_indices, labels in loader:
            cell_indices = cell_indices.to(device=device, dtype=torch.long)
            drug_indices = drug_indices.to(device=device, dtype=torch.long)
            labels = labels.to(device=device, dtype=torch.float32).view(-1, 1)

            cell = None if cell_features is None else cell_features[cell_indices]
            drug = None if drug_features is None else drug_features[drug_indices]
            if cell is not None and drug is not None:
                predictions = model(cell, drug)
            elif cell is not None:
                predictions = model(cell)
            else:
                predictions = model(drug)
            loss = loss_function(predictions, labels)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            samples = labels.size(0)
            total_loss += loss.item() * samples
            total_samples += samples

    if total_samples == 0:
        raise ValueError('Cannot run an epoch with an empty data loader')
    return total_loss / total_samples


def _update_plot(fig, axis, history, hyperparameters):
    axis.clear()
    epochs = range(1, len(history['train']) + 1)
    axis.plot(epochs, history['train'], label='train')
    axis.plot(epochs, history['validation'], label='validation')
    axis.set_xlabel('Epoch')
    axis.set_ylabel('MSE loss')
    axis.set_title(hyperparameters.title)
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(hyperparameters.output_path, dpi=150)


def train(hyperparameters, cell_features, drug_features, gdsc_dataset):
    """Train one five-fold cross-validation ensemble.

    ``gdsc_dataset`` is the dataset class or factory used to construct
    ``fold1`` through ``fold5``. Feature tensors may be ``None`` for an
    ablation that does not use that feature type.
    """
    os.makedirs(os.path.dirname(hyperparameters.output_path), exist_ok=True)
    os.makedirs(os.path.dirname(hyperparameters.weights_path), exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(hyperparameters.title)
    print(f'\tTraining on {device}')
    cell_features = (
        None if cell_features is None else cell_features.float().to(device)
    )
    drug_features = (
        None if drug_features is None else drug_features.float().to(device)
    )
    loaders = _make_loaders(hyperparameters, gdsc_dataset)
    loss_function = torch.nn.MSELoss()
    models = [
        _make_model(
            cell_features,
            drug_features,
            hyperparameters.dropout,
        ).to(device)
        for _ in loaders
    ]
    print(f'\tNumber of parameters: {sum(p.numel() for p in models[0].parameters()):,}')
    optimizers = [
        torch.optim.Adam(
            model.parameters(),
            lr=hyperparameters.learning_rate,
            weight_decay=hyperparameters.weight_decay,
        )
        for model in models
    ]
    schedulers = [
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=hyperparameters.scheduler_factor,
            patience=hyperparameters.scheduler_patience,
        )
        for optimizer in optimizers
    ]
    best_validation_losses = [float('inf')] * len(models)
    epochs_without_improvement = [0] * len(models)
    stopped_folds = [False] * len(models)
    fold_train_losses = [float('inf')] * len(models)
    fold_validation_losses = [float('inf')] * len(models)
    history = {'train': [], 'validation': []}
    fig, axis = plt.subplots()

    epoch = 0
    while not all(stopped_folds):
        epoch += 1
        for fold, (
            (training_loader, validation_loader),
            model,
            optimizer,
            scheduler,
        ) in enumerate(
            zip(loaders, models, optimizers, schedulers), start=1
        ):
            fold_index = fold - 1
            if stopped_folds[fold_index]:
                continue
            train_loss = _run_epoch(
                model,
                training_loader,
                cell_features,
                drug_features,
                loss_function,
                optimizer,
                device,
            )
            validation_loss = _run_epoch(
                model,
                validation_loader,
                cell_features,
                drug_features,
                loss_function,
                device=device,
            )
            fold_train_losses[fold_index] = train_loss
            fold_validation_losses[fold_index] = validation_loss
            scheduler.step(validation_loss)
            if validation_loss < best_validation_losses[fold_index]:
                best_validation_losses[fold_index] = validation_loss
                epochs_without_improvement[fold_index] = 0
                torch.save(
                    model.state_dict(),
                    hyperparameters.weights_path.format(fold),
                )
            else:
                epochs_without_improvement[fold_index] += 1
                if (
                    epochs_without_improvement[fold_index]
                    >= hyperparameters.early_stopping_patience
                ):
                    stopped_folds[fold_index] = True

        train_loss = sum(fold_train_losses) / len(fold_train_losses)
        validation_loss = sum(fold_validation_losses) / len(fold_validation_losses)
        history['train'].append(train_loss)
        history['validation'].append(validation_loss)
        fold_train = ', '.join(f'{loss:.4f}' for loss in fold_train_losses)
        fold_validation = ', '.join(
            f'{loss:.4f}' for loss in fold_validation_losses
        )
        print(
            f'\tEpoch {epoch:03d} | ',
            f'train={train_loss:.4f} (min: {min(fold_train_losses):.4f}, max: {max(fold_train_losses):.4f}) | ',
            f'validation={validation_loss:.4f} (min: {min(fold_validation_losses):.4f}, max: {max(fold_validation_losses):.4f})',
            flush=True,
        )
        _update_plot(fig, axis, history, hyperparameters)

    plt.close(fig)
