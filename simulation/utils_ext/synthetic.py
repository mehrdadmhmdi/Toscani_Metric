import numpy as np
from dataclasses import dataclass

@dataclass
class Spec:
    name: str
    d: int
    params: dict

def sample(spec: Spec, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = spec.d
    name = spec.name.lower()
    p = spec.params

    if name == "rand_mixture":
        # params: k, mean_scale, cov_floor, cov_spread
        k = int(p.get("k", 30))
        mean_scale = float(p.get("mean_scale", 2.0))
        cov_floor = float(p.get("cov_floor", 0.2))
        cov_spread = float(p.get("cov_spread", 1.5))

        means = rng.normal(size=(k, d)) * mean_scale

        # diagonal cov per component (anisotropic)
        scales = cov_floor + cov_spread * rng.random(size=(k, d))
        weights = rng.random(k)
        weights = weights / weights.sum()

        z = rng.choice(k, size=n, p=weights)
        X = rng.normal(size=(n, d)) * np.sqrt(scales[z]) + means[z]
        return X

    if name == "gaussian":
        mean = np.array(p.get("mean", [0.0]*d), float)
        cov_scale = float(p.get("cov_scale", 1.0))
        return rng.normal(size=(n, d)) * np.sqrt(cov_scale) + mean[None, :]

    if name == "gaussian_mixture":
        means = np.array(p["means"], float)
        weights = np.array(p["weights"], float); weights = weights/weights.sum()
        cov_scale = float(p.get("cov_scale", 1.0))
        k = means.shape[0]
        z = rng.choice(k, size=n, p=weights)
        return rng.normal(size=(n, d)) * np.sqrt(cov_scale) + means[z]

    if name == "uniform_box":
        lo = float(p.get("lo", 0.0))
        hi = float(p.get("hi", 1.0))
        return rng.uniform(lo, hi, size=(n, d))

    raise ValueError(f"Unknown spec: {spec.name}")

def mix(X: np.ndarray, Y: np.ndarray, eps: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    take = rng.random(n) < eps
    out = X.copy()
    if take.any():
        idx = rng.integers(0, Y.shape[0], size=int(take.sum()))
        out[take] = Y[idx]
    return out
