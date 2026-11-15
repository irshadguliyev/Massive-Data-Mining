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
        variances = S[:K].square() / (n - 1)
    else:
        L, U = torch.linalg.eigh(X @ X.T)
        L = L.flip(0).clamp(min=0)
        U = U.flip(1)
        S = L.sqrt()
        tol = torch.finfo(X.dtype).eps * max(n, d) * S[0]
        K = min(K, int(torch.sum(S > tol).item()))
        components = (X.T @ U[:, :K]) / S[:K]
        components = components.T
        variances = L[:K] / (n - 1)

    total_variance = variances.sum()
    inv_std = torch.rsqrt(variances.clamp(min=1e-12))

    results = {}
    for k in range(1, K + 1):
        explained_variance_ratio = variances[:k].sum() / total_variance
        results[k] = explained_variance_ratio.item()
    return results, X_mean, components, inv_std

def save_pca_sweep(X, SWEEP_PATH, PCA_PATH, SAVE_PATH, dataset):
    os.makedirs(os.path.dirname(SWEEP_PATH), exist_ok=True)
    sweep, mean, components, inv_std = sweep_pca(X)
    with open(SWEEP_PATH, 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['k', 'explained_variance_ratio'])
        for k, explained_variance_ratio in sweep.items():
            writer.writerow([k, explained_variance_ratio])

    if len(sys.argv) >= 2:
        k = int(sys.argv[1])
        components = components[:k]
        inv_std = inv_std[:k]
        
        os.makedirs(os.path.dirname(PCA_PATH), exist_ok=True)
        torch.save((mean, components, inv_std), PCA_PATH)

        data = dataset[:].to(mean.device)
        dataset_transformed = ((data - mean) @ components.T) * inv_std
        torch.save(dataset_transformed.cpu(), SAVE_PATH)
