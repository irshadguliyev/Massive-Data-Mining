import csv
import os
import sys

import torch

def sweep_pca(X):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    X = X.to(device)
    n, d = X.shape
    K = min(n-1, d)

    X_mean = X.mean(dim=0)
    X = X - X_mean
    print(X.shape)
    
    if n >= d:
        U, S, V = torch.linalg.svd(X, full_matrices=False)
        components = V[:K]
        variances = S.square() / (n - 1)
    else:
        L, U = torch.linalg.eigh(X @ X.T)
        L = L.flip(0).clamp(min=0)
        U = U.flip(1)
        S = L.sqrt()
        tol = torch.finfo(X.dtype).eps * max(n, d) * S[0]
        valid = S > tol
        S_valid = S[valid]
        U_valid = U[:, valid]
        components = (X.T @ U_valid) / S_valid.unsqueeze(0)
        components = components.T[:K]
        variances = L[valid] / (n - 1)

    total_variance = variances.sum()

    results = {}
    for k in range(1, K + 1):
        explained_variance_ratio = variances[:k].sum() / total_variance
        results[k] = explained_variance_ratio.item()
    return results, X_mean, components

def save_pca_sweep(X, SWEEP_PATH, PCA_PATH, SAVE_PATH, dataset):
    if not os.path.exists(SWEEP_PATH):
        os.makedirs(os.path.dirname(SWEEP_PATH), exist_ok=True)
    sweep, mean, components = sweep_pca(X)
    with open(SWEEP_PATH, 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['k', 'explained_variance_ratio'])
        for k, explained_variance_ratio in sweep.items():
            writer.writerow([k, explained_variance_ratio])

    if len(sys.argv) >= 2:
        k = int(sys.argv[1])
        components = components[:k]
        if not os.path.exists(PCA_PATH):
            os.makedirs(os.path.dirname(PCA_PATH), exist_ok=True)
        torch.save((mean, components), PCA_PATH)

        data = dataset[:]
        dataset_transformed = (data - mean) @ components.T
        torch.save(dataset_transformed, SAVE_PATH)
