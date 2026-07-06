import numpy as np, math
from dataclasses import dataclass

def sphere_surface_area(d: int) -> float:
    return 2.0 * math.pi ** (d/2.0) / math.gamma(d/2.0)

def annulus_Z(d: int, p: float, s: float, r_min: float, r_max: float) -> float:
    if r_min <= 0 or r_max <= r_min:
        raise ValueError("Need 0 < r_min < r_max.")
    SA = sphere_surface_area(d)
    expo = d - p*s
    if abs(expo) < 1e-12:
        radial = math.log(r_max / r_min)
    else:
        radial = (r_max**expo - r_min**expo) / expo
    return SA * radial

def sample_u(d: int, p: float, s: float, M: int, r_min: float, r_max: float, rng: np.random.Generator):
    dirs = rng.normal(size=(M, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    expo = d - p*s
    U = rng.random(M)
    if abs(expo) < 1e-12:
        r = r_min * np.exp(U * np.log(r_max / r_min))
    else:
        r = (r_min**expo + U*(r_max**expo - r_min**expo)) ** (1.0/expo)
    return dirs * r[:, None]

@dataclass
class DiscreteMeasure:
    x: np.ndarray
    w: np.ndarray
    @staticmethod
    def from_samples(x: np.ndarray):
        x = np.asarray(x, float)
        n = x.shape[0]
        return DiscreteMeasure(x=x, w=np.full(n, 1.0/n, float))

def _chi(meas: DiscreteMeasure, U: np.ndarray, chunk_x: int = 8192) -> np.ndarray:
    x = meas.x; w = meas.w
    B = U.shape[0]
    out = np.zeros(B, dtype=np.complex128)
    n = x.shape[0]
    for i in range(0, n, chunk_x):
        xs = x[i:i+chunk_x]
        ws = w[i:i+chunk_x]
        dots = xs @ U.T
        out += (ws[:, None] * np.exp(1j * dots)).sum(axis=0)
    return out

def ts_estimate(mu: DiscreteMeasure, nu: DiscreteMeasure, p: float, s: float,
                M: int = 4096, r_min: float = 1e-2, r_max: float = 50.0,
                seed: int = 0, batch_u: int = 256, chunk_x: int = 8192) -> float:
    mu.x = np.asarray(mu.x, float); mu.w = np.asarray(mu.w, float)
    nu.x = np.asarray(nu.x, float); nu.w = np.asarray(nu.w, float)
    d = mu.x.shape[1]
    rng = np.random.default_rng(seed)
    Z = annulus_Z(d, p, s, r_min, r_max)
    tot = 0.0; done = 0
    while done < M:
        B = min(batch_u, M - done)
        U = sample_u(d, p, s, B, r_min, r_max, rng)
        dm = _chi(mu, U, chunk_x=chunk_x)
        dn = _chi(nu, U, chunk_x=chunk_x)
        tot += float((np.abs(dm - dn) ** p).sum())
        done += B
    I = Z * (tot / M)
    return float(I ** (1.0/p))
