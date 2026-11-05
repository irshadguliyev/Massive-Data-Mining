import torch

def pca(X, n_components):
    X_mean = X.mean(dim=0)
    X_centered = X - X_mean

    U, S, V = torch.linalg.svd(X_centered, full_matrices=False)
    components = V[:n_components]

    variances = (S ** 2) / (X.shape[0] - 1)
    total_variance = variances.sum()
    explained_variance_ratio = variances[:n_components] / total_variance


    return X_mean, components, explained_variance_ratio

def sweep_pca(X, n_components_list):
    X_mean = X.mean(dim=0)
    X_centered = X - X_mean

    U, S, V = torch.linalg.svd(X_centered, full_matrices=False)
    variances = (S ** 2) / (X.shape[0] - 1)
    total_variance = variances.sum()


    results = {}
    for n_components in n_components_list:
        explained_variance_ratio = variances[:n_components] / total_variance
        
        results[n_components] = {
            'n_components': n_components,
            'explained_variance_ratio': explained_variance_ratio
        }
    return results
