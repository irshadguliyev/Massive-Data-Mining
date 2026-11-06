import csv
import os
import sys

import torch

def sweep_pca(X, k_list):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)

    X_mean = X.mean(dim=0)
    X -= X_mean
    X = X.to(device)
    print(X.shape)

    S2, V = torch.lobpcg(X.T @ X, k=max(k_list), largest=True)
    variances = S2 / (X.shape[0] - 1)
    total_variance = variances.sum()

    results = {}
    for k in k_list:
        explained_variance_ratio = variances[:k].sum() / total_variance
        results[k] = explained_variance_ratio.item()
    return results, X_mean, V

def save_pca_sweep(X, SWEEP_PATH, SAVE_PATH):
    if not os.path.exists(SWEEP_PATH):
        os.makedirs(os.path.dirname(SWEEP_PATH), exist_ok=True)
    k_max = 200
    if len(sys.argv) >= 2:
        k_max = max(k_max, int(sys.argv[1]))
    sweep, mean, components = sweep_pca(X, list(range(1, k_max + 1)))
    with open(SWEEP_PATH, 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['k', 'explained_variance_ratio'])
        for k, explained_variance_ratio in sweep.items():
            writer.writerow([k, explained_variance_ratio])

    if len(sys.argv) >= 2:
        k = int(sys.argv[1])
        if not os.path.exists(SAVE_PATH):
            os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        torch.save((mean, components[:, :k]), SAVE_PATH)
