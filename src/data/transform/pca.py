import torch

def pca(X, n_components):
    X_mean = X.mean(dim=0)
    X_centered = X - X_mean

    U, S, V = torch.linalg.svd(X_centered, full_matrices=False)
    components = V[:n_components]
    X_proj = torch.matmul(X_centered, components.T)

    explained_variance = (S ** 2) / (X.size(0) - 1)
    total_variance = explained_variance.sum()
    explained_variance_ratio = explained_variance / total_variance

    return components, explained_variance_ratio

def sweep_pca(X, n_components_list):
    results = {}
    for n_components in n_components_list:
        components, explained_variance_ratio = pca(X, n_components)
        results[n_components] = {
            'components': components,
            'explained_variance_ratio': explained_variance_ratio
        }
    return results
