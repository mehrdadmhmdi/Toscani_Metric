# core_utils.py
import numpy as np

def _to_prob(M: np.ndarray) -> np.ndarray:
    X = np.asarray(M, float)
    X[X < 0] = 0.0
    s = X.sum()
    return X / s if s > 0 else np.full_like(X, 1.0 / X.size)

def downsample_prob(A: np.ndarray, factor: int = 2) -> np.ndarray:
    H, W = A.shape
    f = factor
    A = A[: H - (H % f), : W - (W % f)]
    H2, W2 = A.shape[0] // f, A.shape[1] // f
    return _to_prob(A.reshape(H2, f, W2, f).sum(axis=(1, 3)))

def grid_points_weights(A: np.ndarray):
    A = _to_prob(A)
    H, W = A.shape
    xs, ys = np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    w = A.ravel()
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    nz = w > 0
    return P[nz], w[nz]
