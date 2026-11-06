import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def sweep_pca(X, k_list):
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
