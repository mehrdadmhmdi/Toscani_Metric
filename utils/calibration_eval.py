# calibration_eval.py
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

def affine_fit(x, y):
    """Fit y ≈ αx + β; returns (α, β, yhat, rmse, r2)."""
    x = np.asarray(x).reshape(-1, 1); y = np.asarray(y)
    lr = LinearRegression().fit(x, y)
    yhat = lr.predict(x)
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    return float(lr.coef_[0]), float(lr.intercept_), yhat, rmse, float(lr.score(x, y))

def calibrate_T_to_W(T, W):
    """Return T_calibrated on W-scale and (α,β) from T ≈ α W + β."""
    alpha, beta, _, _, _ = affine_fit(W, T)
    alpha = alpha if alpha != 0 else 1.0
    return (np.asarray(T) - beta) / alpha, alpha, beta


def rmse_after_affine(T, W, normalize=False, normalize_by="mean"):
    """RMSE of T after affine calibration to W.

    Args:
        T, W: distances
        normalize: if True, normalize RMSE
        normalize_by: "mean" or "std"

    Returns:
        float
    """
    Tcal, _, _ = calibrate_T_to_W(T, W)
    rmse = np.sqrt(np.mean((np.asarray(W) - Tcal) ** 2))

    if normalize:
        if normalize_by == "mean":
            denom = np.mean(W)
        elif normalize_by == "std":
            denom = np.std(W)
        else:
            raise ValueError("normalize_by must be 'mean' or 'std'")
        return float(rmse / denom if denom > 0 else np.nan)

    return float(rmse)


def spearman_corr(T, W) -> float:
    return float(spearmanr(np.asarray(W), np.asarray(T)).correlation)

def auc_same_vs_diff(distances, y_same) -> float:
    """Smaller distance ⇒ same-class."""
    return float(roc_auc_score(np.asarray(y_same), -np.asarray(distances)))

def triplet_accuracy(pairs, D1, D2, idx_map):
    """
    Compute triplet accuracy using flat distance vectors and a mapping to matrix form.

    Args:
        pairs: list of (ca, i, cb, j) tuples used to build the distances
        D1: flat distance values (reference) aligned with 'pairs'
        D2: flat distance values (test) aligned with 'pairs'
        idx_map: dict mapping (class, local_idx) → global index

    Returns:
        Triplet agreement accuracy (float)
    """
    from itertools import combinations
    import numpy as np

    n = len(idx_map)
    if n < 3:
        return np.nan

    # Rebuild full distance matrices
    D1_mat = np.zeros((n, n))
    D2_mat = np.zeros((n, n))
    for (ca, i, cb, j), d1, d2 in zip(pairs, D1, D2):
        a = idx_map[(ca, i)]
        b = idx_map[(cb, j)]
        D1_mat[a, b] = D1_mat[b, a] = d1
        D2_mat[a, b] = D2_mat[b, a] = d2

    # Compute triplet agreement
    correct, total = 0, 0
    for i, j, k in combinations(range(n), 3):
        for a, b in [(i, j), (j, k), (k, i)]:
            s1 = np.sign(D1_mat[a, i] - D1_mat[a, k])
            s2 = np.sign(D2_mat[a, i] - D2_mat[a, k])
            if s1 == s2:
                correct += 1
            total += 1

    return correct / total if total > 0 else np.nan
