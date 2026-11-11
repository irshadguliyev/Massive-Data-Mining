"""
Notation (n calibration pairs, K folds, m test pairs):
    k(i)           fold containing calibration pair i
    mu_{-k(i)}     model trained on the other K-1 folds (never saw pair i)
    R_i            |y_i - mu_{-k(i)}(x_i)|                     (out-of-fold residual)
    lower(x)       floor(alpha (n+1))-th smallest of { mu_{-k(i)}(x) - R_i }_{i=1..n}
    upper(x)       ceil((1-alpha)(n+1))-th smallest of { mu_{-k(i)}(x) + R_i }_{i=1..n}
The point prediction is the mean of the K fold models, mean_k mu_{-k}(x).
"""
import math

import numpy as np


def oof_residuals(fold_predictions, fold_targets):
    """
    Out-of-fold absolute residuals.

    fold_predictions[k], fold_targets[k]: predictions of the model that did NOT train on fold k, and the
    targets, for the pairs in fold k. Returns (residuals, fold_of), both of length n, where fold_of[i] = k(i).
    """
    residuals = [np.abs(np.asarray(y, dtype=np.float64) - np.asarray(p, dtype=np.float64))
                 for p, y in zip(fold_predictions, fold_targets)]
    fold_of = [np.full(len(r), k, dtype=np.int64) for k, r in enumerate(residuals)]
    return np.concatenate(residuals), np.concatenate(fold_of)


def ranks(n, alpha):
    """1-indexed ranks (lower, upper) of the CV+ order statistics."""
    lower = math.floor(alpha * (n + 1) + 1e-9)
    upper = math.ceil((1 - alpha) * (n + 1) - 1e-9)
    return lower, upper


def cv_plus_interval(test_predictions, residuals, fold_of, alpha, chunk=128, progress=None):
    """
    CV+ prediction interval for each test pair.

    test_predictions: (K, m), row k = predictions of the model not trained on fold k, at the m test pairs.
    residuals, fold_of: from oof_residuals.
    Returns (lower, upper), each of length m.
    """
    test_predictions = np.asarray(test_predictions, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    fold_of = np.asarray(fold_of)
    n, m = len(residuals), test_predictions.shape[1]
    if test_predictions.shape[0] != fold_of.max() + 1:
        raise ValueError('test_predictions needs one row per fold')
    lower_rank, upper_rank = ranks(n, alpha)

    lower = np.full(m, -np.inf)
    upper = np.full(m, np.inf)
    for start in range(0, m, chunk):
        # (chunk, n): entry [j, i] = mu_{-k(i)}(x_j)
        base = test_predictions[:, start:start + chunk].T[:, fold_of]
        if lower_rank >= 1:
            lower[start:start + chunk] = np.partition(base - residuals, lower_rank - 1, axis=1)[:, lower_rank - 1]
        if upper_rank <= n:
            upper[start:start + chunk] = np.partition(base + residuals, upper_rank - 1, axis=1)[:, upper_rank - 1]
        if progress is not None:
            progress(min(start + chunk, m), m)
    return lower, upper


def point_prediction(test_predictions):
    """Ensemble point prediction: the mean of the K fold models."""
    return np.asarray(test_predictions, dtype=np.float64).mean(axis=0)
