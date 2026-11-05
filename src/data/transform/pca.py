import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def pca(X, k):
    X_mean = X.mean(dim=0)
    X -= X_mean
    X = X.to(device)

    S2, V = torch.lobpcg(X.T @ X, k=k, largest=True)
    components = V[:k]

    variances = S2 / (X.shape[0] - 1)
    total_variance = variances.sum()
    explained_variance_ratio = variances[:k].sum() / total_variance

    return X_mean, components, explained_variance_ratio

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
        results[k] = explained_variance_ratio
    return results
