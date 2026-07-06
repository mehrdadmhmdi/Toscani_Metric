# evaluation.py
import time, numpy as np
from .core_utils import _to_prob, downsample_prob
from .metrics import wasserstein_distance, wasserstein_distance_sliced, toscani_metric

def cache_baseline(pairs, data_dict, *, baseline='sliced', n_proj=64, reg=1e-2, p=2, seed=0):
    """
    Compute baseline distances W for all pairs.
    params:
        - baseline: 'sliced' (full-res sliced W2) or 'sinkhorn64' (downsample 128→64 then Sinkhorn).
        - n_proj: number of projections to use in baseline computation.
    Return:
        - W: wasserstein distance matrix
    """
    W = []
    for (ca, i, cb, j) in pairs:
        A, B = data_dict[ca][i], data_dict[cb][j]
        if baseline == 'sliced':
            W.append(wasserstein_distance_sliced(A, B, n_projections=n_proj, p=p, seed=seed))
        else:
            A64, B64 = downsample_prob(_to_prob(A), 2), downsample_prob(_to_prob(B), 2)
            W.append(wasserstein_distance(A64, B64, p=p, reg=reg))
    return np.asarray(W)

def compute_toscani_grid(pairs, data_dict, s_list, *, p=2):
    T_by_s = {}
    for s in s_list:
        T = []
        for (ca, i, cb, j) in pairs:
            A, B = data_dict[ca][i], data_dict[cb][j]
            T.append(toscani_metric(A, B, p=p, s=s))
        T_by_s[s] = np.asarray(T)
    return T_by_s

def runtime_per_pair(pairs, data_dict, *, resolutions=(64,128), reg=1e-2, s=1.5):
    """
    Rough timing vs resolution for W2 (downsample + Sinkhorn) and Toscani (FFT).
    """
    stats = []
    subset = pairs[: min(10, len(pairs))]
    for R in resolutions:
        factor = 128 // R
        for label in ('W2', 'Toscani'):
            t0 = time.time()
            for (ca, i, cb, j) in subset:
                A, B = data_dict[ca][i], data_dict[cb][j]
                A_R = downsample_prob(_to_prob(A), factor) if R < 128 else _to_prob(A)
                B_R = downsample_prob(_to_prob(B), factor) if R < 128 else _to_prob(B)
                if label == 'W2':
                    _ = wasserstein_distance(A_R, B_R, p=2, reg=reg)
                else:
                    _ = toscani_metric(A_R, B_R, p=2, s=s)
            dt = (time.time() - t0) / len(subset)
            stats.append((R, label, dt))
    return stats


def runtime_per_pair_full(
    pairs, data_dict, *,
    p=2, n_proj=64, reg=1e-2, s=1.5, seed=0,
    subset_k=10, allow_sinkhorn_max_points=16384
):
    """
    Mean per-pair runtime (seconds) for:
      - sliced W_p (full res)
      - sinkhorn W_p (only if grid points <= allow_sinkhorn_max_points)
      - Toscani T_{s,p}

    Returns dict: {"sliced": t, "sinkhorn": t_or_nan, "toscani": t}
    """
    import time, numpy as np
    from .metrics import wasserstein_distance_sliced, wasserstein_distance, toscani_metric

    subset = pairs[: min(subset_k, len(pairs))]
    if len(subset) == 0:
        return {"sliced": np.nan, "sinkhorn": np.nan, "toscani": np.nan}

    # Determine grid size from first image
    c0 = next(iter(data_dict.keys()))
    H, W = data_dict[c0][0].shape
    n_points = H * W

    # sliced W_p
    t0 = time.time()
    for (ca, i, cb, j) in subset:
        A, B = data_dict[ca][i], data_dict[cb][j]
        _ = wasserstein_distance_sliced(A, B, n_projections=n_proj, p=p, seed=seed)
    t_sliced = (time.time() - t0) / len(subset)

    # sinkhorn W_p (skip if too big)
    if n_points <= allow_sinkhorn_max_points:
        t0 = time.time()
        for (ca, i, cb, j) in subset:
            A, B = data_dict[ca][i], data_dict[cb][j]
            _ = wasserstein_distance(A, B, p=p, reg=reg)
        t_sinkhorn = (time.time() - t0) / len(subset)
    else:
        t_sinkhorn = np.nan

    # Toscani T_{s,p}
    t0 = time.time()
    for (ca, i, cb, j) in subset:
        A, B = data_dict[ca][i], data_dict[cb][j]
        _ = toscani_metric(A, B, p=p, s=s)
    t_toscani = (time.time() - t0) / len(subset)

    return {"sliced": float(t_sliced), "sinkhorn": float(t_sinkhorn), "toscani": float(t_toscani)}
