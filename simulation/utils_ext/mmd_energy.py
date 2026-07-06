import numpy as np

def energy_mmd2(X: np.ndarray, Y: np.ndarray, alpha: float, unbiased: bool = True, chunk: int = 512) -> float:
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    n = X.shape[0]; m = Y.shape[0]
    if n < 2 or m < 2:
        raise ValueError("Need >=2 samples per set.")
    def avg_pair(A, B, exclude_diag=False):
        A = np.asarray(A, float); B = np.asarray(B, float)
        na = A.shape[0]; nb = B.shape[0]
        tot = 0.0; cnt = 0
        for i in range(0, na, chunk):
            Ai = A[i:i+chunk]
            diff = Ai[:, None, :] - B[None, :, :]
            dist = np.linalg.norm(diff, axis=2) ** alpha
            if exclude_diag and (A is B):
                for ii in range(Ai.shape[0]):
                    j = i + ii
                    if j < nb:
                        dist[ii, j] = np.nan
                tot += np.nansum(dist); cnt += np.sum(~np.isnan(dist))
            else:
                tot += float(dist.sum()); cnt += dist.size
        return tot / cnt
    EXY = avg_pair(X, Y, False)
    EXX = avg_pair(X, X, unbiased)
    EYY = avg_pair(Y, Y, unbiased)
    return float(2.0*EXY - EXX - EYY)
