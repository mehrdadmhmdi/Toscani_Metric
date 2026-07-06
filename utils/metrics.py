# metrics.py
import numpy as np
import ot  # POT: pip install POT
from .core_utils import _to_prob, grid_points_weights

def wasserstein_distance(A: np.ndarray, B: np.ndarray, p: int = 2, reg: float = 1e-2) -> float:
    """
    Sinkhorn W_p on a *small* grid (e.g., 64×64). Provide A,B already at target resolution.
    """
    if p < 1:
        raise ValueError("Wasserstein p must be ≥ 1")

    A = _to_prob(A)
    B = _to_prob(B)
    a, b = A.ravel(), B.ravel()

    H, W = A.shape
    xs, ys = np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], axis=1)

    M = ot.dist(P, P)  # pairwise Euclidean distances
    C = M ** p         # cost matrix for W_p

    val = ot.sinkhorn2(a, b, C, reg=reg, numItermax=2000, stopThr=1e-9)
    return float(max(val, 0.0) ** (1/p))


def wasserstein_distance_sliced(A: np.ndarray, B: np.ndarray, n_projections: int = 64, p: int = 2, seed: int = 0) -> float:
    """
    Full-res sliced W_p without (HW)^2 memory. Uses POT's ot.sliced.sliced_wasserstein_distance.
    """
    Xs, a = grid_points_weights(A)
    Xt, b = grid_points_weights(B)
    return float(ot.sliced.sliced_wasserstein_distance(Xs, Xt, a=a, b=b, n_projections=n_projections, p=p, seed=seed))
# POT sliced-W docs & API. :contentReference[oaicite:1]{index=1}

def toscani_metric(A: np.ndarray, B: np.ndarray, p: int = 2, s: float = 1.5) -> float:
    """
    Toscani T_{s,p} via 2-D FFT of characteristic functions on the pixel grid.
    In 2-D: use s > 2/p (e.g., p=2 ⇒ s>1).
    """
    A = _to_prob(A); B = _to_prob(B)
    FA, FB = np.fft.fft2(A), np.fft.fft2(B)
    D = FA - FB
    H, W = A.shape
    kx = (2*np.pi) * np.fft.fftfreq(H)
    ky = (2*np.pi) * np.fft.fftfreq(W)
    Ux, Uy = np.meshgrid(kx, ky, indexing="ij")
    R = np.hypot(Ux, Uy)
    eps0 = (2*np.pi) / max(H, W)
    Wgt = np.maximum(R, eps0) ** (p * s)
    integrand = (np.abs(D) ** p) / Wgt
    integrand[0, 0] = 0.0
    dux = (2*np.pi) / H
    duy = (2*np.pi) / W
    Ts = integrand.sum() * dux * duy
    return float(Ts ** (1.0 / p))
