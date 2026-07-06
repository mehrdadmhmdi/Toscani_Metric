import os
import re
import csv
import json
import math
import hashlib
import warnings
warnings.filterwarnings("ignore")

# Best practice safety if user forgets env vars in sbatch
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations
from joblib import Parallel, delayed

from utils.orchestrator import toscani_plot
from utils.pairing import build_idx_map


# -----------------------
# Settings
# -----------------------
MAIN_FOLDER = "data/Data"
OUTPUT_BASE = "results_mmd"

RES_LIST = [256]  # [32, 64, 128, 256]
P_LIST = [2, 5]

# Fixed s grids to match the pairwise comparison script
S_GRID = {
    2: [1.01, 1.34, 1.66, 1.99],
    5: [0.41, 0.74, 1.06, 1.39],
}

EXCLUDED_CLASSES = {"CauchyDensity", "WhiteNoise"}

# Baseline distance in toscani_plot; keep identical to pairwise script
N_PROJ_SLICED = 64
SINKHORN_REG = 1e-2
SEED = 0

# Permutation test settings
N_PERM = 2000
ALPHA = 0.05
PERMUTE_SEED_OFFSET = 10_000

# Plot controls
MAKE_HEATMAPS = True
HEATMAP_STAT = "pvalue"   # one of: "pvalue", "mmd_u"
HEATMAP_CMAP = "viridis_r"


# -----------------------
# Basic helpers
# -----------------------
def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def write_csv(path, header, rows):
    ensure_dir(Path(path).parent)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def merge_csv(paths, out_path):
    rows = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        with open(p, "r", newline="") as f:
            r = csv.DictReader(f)
            rows.extend(list(r))
    if not rows:
        return
    write_csv(out_path, list(rows[0].keys()), rows)


def stable_seed(*parts):
    """
    Deterministic seed across processes/runs.
    """
    msg = "||".join(map(str, parts)).encode("utf-8")
    digest = hashlib.blake2b(msg, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") % (2**32 - 1)


def ordered_class_names(data_dict_R):
    return sorted(list(data_dict_R.keys()))


# -----------------------
# Data loading
# -----------------------
def load_data_by_resolution(main_folder_path, res_list, excluded_classes):
    pats = {r: re.compile(fr"(?<!\d){r}(?!\d)") for r in res_list}
    data_by_res = {r: {} for r in res_list}

    for subdir in Path(main_folder_path).iterdir():
        if not subdir.is_dir():
            continue

        class_name = subdir.name
        if class_name in excluded_classes:
            continue

        for f in sorted(subdir.glob("*.csv")):
            fname = f.name
            for R, pat in pats.items():
                if pat.search(fname):
                    arr = np.loadtxt(f, delimiter=",", skiprows=1)
                    data_by_res[R].setdefault(class_name, []).append(arr)
                    break

    return data_by_res


def flatten_observations(data_dict_pair):
    flat = []
    labels = []
    for cname, imgs in data_dict_pair.items():
        for img in imgs:
            flat.append(img)
            labels.append(cname)
    return flat, labels


# -----------------------
# Robust pair/index handling
# -----------------------
def n_obs_from_idx_map(idx_map):
    vals = [int(v) for v in idx_map.values()]
    if not vals:
        return 0
    return max(vals) + 1


def _normalize_hashable_key(obj):
    if isinstance(obj, np.ndarray):
        return tuple(obj.tolist())
    if isinstance(obj, list):
        return tuple(obj)
    return obj


def _resolve_idx_map_key(obj, idx_map):
    """
    Resolve an object used inside `pairs` to an integer observation index.
    Supports:
      - direct integer index
      - exact idx_map key
      - list -> tuple conversion
    """
    obj = _normalize_hashable_key(obj)

    if isinstance(obj, (int, np.integer)):
        return int(obj)

    if obj in idx_map:
        return int(idx_map[obj])

    raise KeyError(f"Could not resolve object {obj!r} in idx_map.")


def pair_to_indices(pair, idx_map):
    """
    Convert one pair returned by prepare_all_pairs() into integer indices.

    Supported formats:
      1) (i, j)
      2) ((class_a, idx_a), (class_b, idx_b))
      3) (class_a, idx_a, class_b, idx_b)
    """
    pair = _normalize_hashable_key(pair)

    if not hasattr(pair, "__len__"):
        raise ValueError(f"Unsupported pair object: {pair!r}")

    if len(pair) == 2:
        a, b = pair
        i = _resolve_idx_map_key(a, idx_map)
        j = _resolve_idx_map_key(b, idx_map)
        return i, j

    if len(pair) == 4:
        a = _normalize_hashable_key((pair[0], pair[1]))
        b = _normalize_hashable_key((pair[2], pair[3]))
        i = _resolve_idx_map_key(a, idx_map)
        j = _resolve_idx_map_key(b, idx_map)
        return i, j

    raise ValueError(f"Unsupported pair format with len={len(pair)}: {pair!r}")


def labels_from_idx_map(tp_data, idx_map):
    """
    Build class labels in the exact observation order used by idx_map.
    This avoids relying on flatten_observations order when idx_map uses
    a different internal indexing order.
    """
    n_obs = n_obs_from_idx_map(idx_map)
    labels = [None] * n_obs

    # Most likely case: keys look like (class_name, local_index)
    ok = True
    for key, idx in idx_map.items():
        idx = int(idx)
        key_norm = _normalize_hashable_key(key)

        if isinstance(key_norm, tuple) and len(key_norm) >= 1:
            labels[idx] = str(key_norm[0])
        else:
            ok = False
            break

    if ok and all(lab is not None for lab in labels):
        return labels

    # Fallback only if order already matches flattened data
    _, fallback_labels = flatten_observations(tp_data)
    if len(fallback_labels) != n_obs:
        raise ValueError(
            f"Label reconstruction mismatch: len(fallback_labels)={len(fallback_labels)} "
            f"but n_obs={n_obs} from idx_map."
        )
    return fallback_labels


def condensed_to_square(pairs, dvec, idx_map, n_obs):
    """
    Build a full symmetric distance matrix from the pair list and aligned vector.
    """
    D = np.zeros((n_obs, n_obs), dtype=float)

    if len(pairs) != len(dvec):
        raise ValueError(
            f"Length mismatch: len(pairs)={len(pairs)} but len(dvec)={len(dvec)}."
        )

    for pair, val in zip(pairs, dvec):
        i, j = pair_to_indices(pair, idx_map)
        D[i, j] = float(val)
        D[j, i] = float(val)

    np.fill_diagonal(D, 0.0)
    return D


# -----------------------
# MMD helpers
# -----------------------
def median_heuristic_from_distance_matrix(D):
    vals = D[np.triu_indices_from(D, k=1)]
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0]
    if vals.size == 0:
        return 1.0
    return float(np.median(vals))


def gaussian_kernel_from_distances(D, sigma):
    sigma = max(float(sigma), 1e-12)
    K = np.exp(-(D ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(K, 1.0)
    return K


def unbiased_mmd2_from_kernel(K, idx_x, idx_y):
    idx_x = np.asarray(idx_x, dtype=int)
    idx_y = np.asarray(idx_y, dtype=int)

    n1 = len(idx_x)
    n2 = len(idx_y)
    if n1 < 2 or n2 < 2:
        raise ValueError("Need at least 2 observations in each group for unbiased MMD.")

    Kxx = K[np.ix_(idx_x, idx_x)]
    Kyy = K[np.ix_(idx_y, idx_y)]
    Kxy = K[np.ix_(idx_x, idx_y)]

    term_x = (Kxx.sum() - np.trace(Kxx)) / (n1 * (n1 - 1))
    term_y = (Kyy.sum() - np.trace(Kyy)) / (n2 * (n2 - 1))
    term_xy = 2.0 * Kxy.sum() / (n1 * n2)

    return float(term_x + term_y - term_xy)


def permutation_pvalue(K, idx_x, idx_y, n_perm=2000, seed=0):
    idx_x = np.asarray(idx_x, dtype=int)
    idx_y = np.asarray(idx_y, dtype=int)

    obs = unbiased_mmd2_from_kernel(K, idx_x, idx_y)

    n_total = K.shape[0]
    n1 = len(idx_x)
    rng = np.random.default_rng(seed)
    ge = 1  # add-one smoothing

    all_idx = np.arange(n_total)
    for _ in range(int(n_perm)):
        perm = rng.permutation(all_idx)
        px = perm[:n1]
        py = perm[n1:]
        stat = unbiased_mmd2_from_kernel(K, px, py)
        if stat >= obs:
            ge += 1

    pval = ge / (int(n_perm) + 1)
    return float(obs), float(pval)


def run_single_metric_test(distance_matrix, group_labels, class_a, class_b, n_perm, seed):
    sigma = median_heuristic_from_distance_matrix(distance_matrix)
    K = gaussian_kernel_from_distances(distance_matrix, sigma=sigma)

    idx_a = [i for i, lab in enumerate(group_labels) if lab == class_a]
    idx_b = [i for i, lab in enumerate(group_labels) if lab == class_b]

    if len(idx_a) < 2 or len(idx_b) < 2:
        raise ValueError(
            f"Need at least 2 images in each class for unbiased MMD, got "
            f"{class_a}: {len(idx_a)}, {class_b}: {len(idx_b)}."
        )

    mmd_u, pvalue = permutation_pvalue(K, idx_a, idx_b, n_perm=n_perm, seed=seed)
    return {
        "bandwidth_sigma": float(sigma),
        "mmd_u": float(mmd_u),
        "pvalue": float(pvalue),
        "reject_alpha": int(pvalue < ALPHA),
        "n1": len(idx_a),
        "n2": len(idx_b),
    }


# -----------------------
# Distance computation
# -----------------------
def compute_distance_matrices_for_pair(data_dict_pair, p_val):
    """
    Compute all pairwise distances among the pooled observations from two classes.
    Returns:
      - flat_labels in the exact matrix order
      - one baseline distance matrix
      - one Toscani distance matrix per s in S_GRID[p_val]
    """
    tp = toscani_plot(
        data_dict_pair,
        baseline="sliced",
        p=p_val,
        reg=SINKHORN_REG,
        seed=SEED,
    )

    pairs, _ = tp.prepare_all_pairs()
    idx_map = build_idx_map(tp.data)
    n_obs = n_obs_from_idx_map(idx_map)

    flat_labels = labels_from_idx_map(tp.data, idx_map)

    # Baseline (same baseline used in pairwise script)
    W_vec = tp.cache_baseline(n_proj=N_PROJ_SLICED)
    W_mat = condensed_to_square(pairs, W_vec, idx_map, n_obs)

    # Toscani for the whole s-grid
    s_list = S_GRID[p_val]
    tp.compute_toscani(s_list)

    T_mats = {}
    for s in s_list:
        T_vec = tp.T_by_s[s]
        T_mats[s] = condensed_to_square(pairs, T_vec, idx_map, n_obs)

    return flat_labels, W_mat, T_mats


# -----------------------
# One (p,res,class-pair) task
# -----------------------
def run_task(p_val, R, class_a, class_b, data_dict_R):
    out_task = Path(OUTPUT_BASE) / "task_outputs" / f"p{p_val}_res{R}" / f"{class_a}__vs__{class_b}"
    ensure_dir(out_task)

    data_dict_pair = {
        class_a: data_dict_R[class_a],
        class_b: data_dict_R[class_b],
    }

    flat_labels, W_mat, T_mats = compute_distance_matrices_for_pair(data_dict_pair, p_val)

    rows = []

    # Baseline MMD on sliced Wasserstein distances
    base_seed = stable_seed("baseline", R, p_val, class_a, class_b)
    res_base = run_single_metric_test(
        distance_matrix=W_mat,
        group_labels=flat_labels,
        class_a=class_a,
        class_b=class_b,
        n_perm=N_PERM,
        seed=SEED + PERMUTE_SEED_OFFSET + base_seed,
    )
    rows.append({
        "res": R,
        "p": p_val,
        "metric": "sliced_wasserstein",
        "s": "",
        "class_1": class_a,
        "class_2": class_b,
        **res_base,
        "n_perm": N_PERM,
    })

    # Toscani MMD for each s
    for s, T_mat in T_mats.items():
        s_seed = stable_seed("toscani", R, p_val, class_a, class_b, float(s))
        res_t = run_single_metric_test(
            distance_matrix=T_mat,
            group_labels=flat_labels,
            class_a=class_a,
            class_b=class_b,
            n_perm=N_PERM,
            seed=SEED + PERMUTE_SEED_OFFSET + s_seed,
        )
        rows.append({
            "res": R,
            "p": p_val,
            "metric": "toscani",
            "s": s,
            "class_1": class_a,
            "class_2": class_b,
            **res_t,
            "n_perm": N_PERM,
        })

    csv_path = out_task / f"mmd_p{p_val}_res{R}_{class_a}__vs__{class_b}.csv"
    write_csv(csv_path, list(rows[0].keys()), rows)

    # Save matrices for debugging / downstream diagnostics
    npz_dict = {"W_mat": W_mat, "labels": np.array(flat_labels, dtype=object)}
    for s, T_mat in T_mats.items():
        npz_dict[f"T_s{str(s).replace('.', '_')}"] = T_mat
    np.savez_compressed(out_task / f"distance_mats_p{p_val}_res{R}_{class_a}__vs__{class_b}.npz", **npz_dict)

    return str(csv_path)


# -----------------------
# Plotting
# -----------------------
def heatmap_table(rows, stat_key, fixed_res, fixed_p, metric, s_value=None):
    subset = [
        r for r in rows
        if int(r["res"]) == int(fixed_res)
        and int(r["p"]) == int(fixed_p)
        and r["metric"] == metric
    ]

    if s_value is None:
        subset = [r for r in subset if str(r["s"]) == ""]
    else:
        subset = [r for r in subset if abs(float(r["s"]) - float(s_value)) < 1e-12]

    if not subset:
        return None, None

    classes = sorted(set([r["class_1"] for r in subset] + [r["class_2"] for r in subset]))
    idx = {c: i for i, c in enumerate(classes)}
    M = np.full((len(classes), len(classes)), np.nan, dtype=float)
    np.fill_diagonal(M, 0.0)

    for r in subset:
        i = idx[r["class_1"]]
        j = idx[r["class_2"]]
        val = float(r[stat_key])
        M[i, j] = val
        M[j, i] = val

    return classes, M


def save_heatmap(classes, M, out_path, title, cmap="viridis_r"):
    ensure_dir(Path(out_path).parent)

    fig, ax = plt.subplots(figsize=(0.75 * len(classes) + 4, 0.75 * len(classes) + 3))
    im = ax.imshow(M, cmap=cmap)

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=60, ha="right")
    ax.set_yticklabels(classes)
    ax.set_title(title)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(title.split(":")[-1].strip(), rotation=90)

    fig.tight_layout()
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def make_all_plots(all_rows):
    if not MAKE_HEATMAPS:
        return

    fig_dir = Path(OUTPUT_BASE) / "figures"
    ensure_dir(fig_dir)

    for R in RES_LIST:
        for p_val in P_LIST:
            # baseline heatmap
            classes, M = heatmap_table(
                all_rows, HEATMAP_STAT, R, p_val,
                metric="sliced_wasserstein", s_value=None
            )
            if M is not None:
                save_heatmap(
                    classes,
                    M,
                    fig_dir / f"heatmap_{HEATMAP_STAT}_baseline_p{p_val}_res{R}.png",
                    title=f"res={R}, p={p_val}, sliced Wasserstein: {HEATMAP_STAT}",
                    cmap=HEATMAP_CMAP,
                )

            # Toscani heatmaps
            for s in S_GRID[p_val]:
                classes, M = heatmap_table(
                    all_rows, HEATMAP_STAT, R, p_val,
                    metric="toscani", s_value=s
                )
                if M is not None:
                    save_heatmap(
                        classes,
                        M,
                        fig_dir / f"heatmap_{HEATMAP_STAT}_toscani_p{p_val}_s{str(s).replace('.', '_')}_res{R}.png",
                        title=f"res={R}, p={p_val}, s={s}, Toscani: {HEATMAP_STAT}",
                        cmap=HEATMAP_CMAP,
                    )


# -----------------------
# Main
# -----------------------
if __name__ == "__main__":
    ensure_dir(OUTPUT_BASE)

    # Save run config
    with open(Path(OUTPUT_BASE) / "run_config.json", "w") as f:
        json.dump({
            "MAIN_FOLDER": MAIN_FOLDER,
            "OUTPUT_BASE": OUTPUT_BASE,
            "RES_LIST": RES_LIST,
            "P_LIST": P_LIST,
            "S_GRID": S_GRID,
            "EXCLUDED_CLASSES": sorted(list(EXCLUDED_CLASSES)),
            "N_PROJ_SLICED": N_PROJ_SLICED,
            "SINKHORN_REG": SINKHORN_REG,
            "SEED": SEED,
            "N_PERM": N_PERM,
            "ALPHA": ALPHA,
            "MAKE_HEATMAPS": MAKE_HEATMAPS,
            "HEATMAP_STAT": HEATMAP_STAT,
        }, f, indent=2)

    data_by_res = load_data_by_resolution(MAIN_FOLDER, RES_LIST, EXCLUDED_CLASSES)

    tasks = []
    for p_val in P_LIST:
        for R in RES_LIST:
            if R not in data_by_res or len(data_by_res[R]) == 0:
                continue
            class_names = ordered_class_names(data_by_res[R])
            for class_a, class_b in combinations(class_names, 2):
                tasks.append((p_val, R, class_a, class_b))

    if not tasks:
        raise RuntimeError("No tasks found: check MAIN_FOLDER / RES_LIST / excluded classes.")

    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE")
    n_jobs = int(slurm_cpus) if slurm_cpus is not None else (os.cpu_count() or 1)
    n_jobs = max(1, min(n_jobs, len(tasks)))

    print(f"Using n_jobs={n_jobs} for {len(tasks)} tasks (from Slurm if available).")

    csv_paths = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run_task)(p_val, R, class_a, class_b, data_by_res[R])
        for (p_val, R, class_a, class_b) in tasks
    )

    merged_csv = Path(OUTPUT_BASE) / "mmd_results_full.csv"
    merge_csv(csv_paths, merged_csv)

    if not merged_csv.exists():
        raise RuntimeError("Merged CSV was not created. Check task outputs for failures.")

    # Small summary table: rejection rates averaged over class pairs
    summary_rows = []
    with open(merged_csv, "r", newline="") as f:
        rdr = csv.DictReader(f)
        all_rows = list(rdr)

    groups = {}
    for r in all_rows:
        key = (r["res"], r["p"], r["metric"], r["s"])
        groups.setdefault(key, []).append(r)

    for (res, p_val, metric, s), rows in sorted(groups.items()):
        pvals = np.array([float(r["pvalue"]) for r in rows], dtype=float)
        mmds = np.array([float(r["mmd_u"]) for r in rows], dtype=float)
        rejs = np.array([int(r["reject_alpha"]) for r in rows], dtype=int)

        summary_rows.append({
            "res": res,
            "p": p_val,
            "metric": metric,
            "s": s,
            "n_class_pairs": len(rows),
            "mean_mmd_u": float(np.mean(mmds)),
            "median_mmd_u": float(np.median(mmds)),
            "mean_pvalue": float(np.mean(pvals)),
            "median_pvalue": float(np.median(pvals)),
            "reject_rate_alpha": float(np.mean(rejs)),
        })

    write_csv(
        Path(OUTPUT_BASE) / "mmd_summary.csv",
        [
            "res", "p", "metric", "s", "n_class_pairs",
            "mean_mmd_u", "median_mmd_u",
            "mean_pvalue", "median_pvalue", "reject_rate_alpha"
        ],
        summary_rows,
    )

    make_all_plots(all_rows)

    print(f"\n✅ Done. See: {OUTPUT_BASE}")