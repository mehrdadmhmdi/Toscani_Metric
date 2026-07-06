import os
import re
import gc
import time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize_scalar
from collections import Counter
from itertools import combinations

from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from utils.pairing import prepare_pairs, prepare_all_pairs
from utils.metrics import toscani_metric, wasserstein_distance, wasserstein_distance_sliced
from utils.calibration_eval import affine_fit, rmse_after_affine, spearman_corr, triplet_accuracy
from utils.orchestrator import toscani_plot

# --------------------------- Config ---------------------------
USE_ALL_PAIRS = True

main_folder_path = 'data/Data'
eval_csv_path = "results/toscani_full_eval.csv"
distmat_dir = "results/distance_matrices"
os.makedirs("results", exist_ok=True)
os.makedirs(distmat_dir, exist_ok=True)

RES_LIST = [32,64,128, 256]
p_values = [2, 5]
d = 2
n_s_grid = 4

# ---------------------- Init CSV Header -----------------------
with open(eval_csv_path, "w") as f:
    f.write("res,p,s,nrmse,spearman,r2,triplet_acc,rmse_val,"
            "time_w2_sliced,time_w2_sinkhorn,time_toscani,"
            "knn_acc,ari,nmi,purity\n")

# ----------------------- Load Data ----------------------------
ALLOWED_CLASSES = {"LogGRF", "LogitGRF", "GRFrough", "Shapes", "MicroscopyImages", "ClassicImages",
                   "GRFsmooth", "GRFmoderate"}  # Set target class names here
# LogGRF, LogitGRF, GRFrough, Shapes, MicroscopyImages, CauchyDensity, ClassicImages, GRFsmooth, GRFmoderate, WhiteNoise

pats = {r: re.compile(fr"(?<!\d){r}(?!\d)") for r in RES_LIST}
data_by_res = {r: {} for r in RES_LIST}

for subdir in Path(main_folder_path).iterdir():
    if not subdir.is_dir(): continue
    class_name = subdir.name

    # 🔒 Skip classes that are not in the allowed list
    if class_name not in ALLOWED_CLASSES:
        continue

    for f in sorted(subdir.glob('*.csv')):
        fname = f.name
        for r, pat in pats.items():
            if pat.search(fname):
                arr = np.loadtxt(f, delimiter=',', skiprows=1)
                data_by_res[r].setdefault(class_name, []).append(arr)
                break

# --------------------- Helper Functions -----------------------
def get_labels(pairs):
    idx_map, labels, idx = {}, [], 0
    for (ca, i, cb, j) in pairs:
        for cname, ix in [(ca, i), (cb, j)]:
            key = (cname, ix)
            if key not in idx_map:
                idx_map[key] = idx
                labels.append(cname)
                idx += 1
    return idx_map, np.array(labels)

def compute_purity(y_true, y_pred):
    """
    Compute clustering purity given true and predicted labels.
    y_true can be string labels.
    """
    # Convert string labels to integer indices
    _, y_true_int = np.unique(y_true, return_inverse=True)
    y_true_int = np.asarray(y_true_int)
    y_pred = np.asarray(y_pred)

    total = 0
    for cluster in np.unique(y_pred):
        mask = (y_pred == cluster)
        if np.any(mask):
            # Majority class count in this cluster
            most_common = np.bincount(y_true_int[mask]).max()
            total += most_common
    return total / len(y_true_int)

def save_distance_matrix(flat_dists, pairs, labels, fname):
    n = len(labels)
    D = np.zeros((n, n))
    for (i, j), d in zip(pairs, flat_dists):
        D[i, j] = D[j, i] = d
    pd.DataFrame(D, index=labels, columns=labels).to_csv(fname)
    del D

# ===================== MAIN EVALUATION ========================
for p in p_values:
    # compute s-grid once per p (independent of res)
    s_min = d / p + 0.01
    s_max = 1 + d / p - 0.01
    s_grid = np.round(np.linspace(s_min, s_max, n_s_grid), 4)

    for res in RES_LIST:
        data_dict = data_by_res.get(res, {})
        if not data_dict:
            continue

        print(f"\n--- p={p}, res={res} ---")

        # Create Toscani object
        tp = toscani_plot(data_dict, baseline='sliced', p=p, reg=1e-2, seed=0)
        if USE_ALL_PAIRS:
            tp.prepare_all_pairs()
        else:
            tp.prepare_pairs(n_within_pick=6, max_within_pairs=15, max_cross_pairs=25)
        pairs = tp.pairs
        y_same = tp.y_same

        # Flatten data for global indexing
        all_data, label_list = [], []
        for cname, arrs in data_dict.items():
            for a in arrs:
                all_data.append(a)
                label_list.append(cname)
        N = len(all_data)
        pair_idxs   = list(combinations(range(N), 2))
        pair_to_idx = {tuple(sorted((i, j))): idx for idx, (i, j) in enumerate(pair_idxs)}

        # ---------------- Sliced Wasserstein ----------------
        t0           = time.time()
        dists_sliced = [wasserstein_distance_sliced(all_data[i], all_data[j], p=p, n_projections=64)
                        for (i, j) in pair_idxs]
        t1       = time.time()
        t_sliced = (t1 - t0) / len(dists_sliced)

        fname = f"{distmat_dir}/distmat_p{p}_sliced_res{res}.csv"
        save_distance_matrix(dists_sliced, pair_idxs, label_list, fname)
        dists_sliced = np.array(dists_sliced)

        # ---------------- Sinkhorn Wasserstein ----------------
        t0 = time.time()
        dists_sinkhorn = [wasserstein_distance(all_data[i], all_data[j], p=p, reg=1e-2)
                          for (i, j) in pair_idxs]
        t1 = time.time()
        t_sinkhorn = (t1 - t0) / len(dists_sinkhorn)

        fname = f"{distmat_dir}/distmat_p{p}_sinkhorn_res{res}.csv"
        save_distance_matrix(dists_sinkhorn, pair_idxs, label_list, fname)
        del dists_sinkhorn
        gc.collect()

        # ---------------- Toscani Grid Evaluation ----------------
        for s in s_grid:
            print(f"[Toscani] s = {s}")
            t0 = time.time()
            dists_toscani = [toscani_metric(all_data[i], all_data[j], p=p, s=s)
                             for (i, j) in pair_idxs]
            t1 = time.time()
            t_toscani = (t1 - t0) / len(dists_toscani)
            fname = f"{distmat_dir}/distmat_p{p}_toscani_res{res}_s{s}.csv"
            save_distance_matrix(dists_toscani, pair_idxs, label_list, fname)

            T = np.array([toscani_metric(data_dict[ca][i], data_dict[cb][j], p=p, s=s)
                          for (ca, i, cb, j) in pairs])

            # Build full (cname, local_idx) → global_idx map
            global_idx_map = {}
            counter = {}
            for idx, cname in enumerate(label_list):
                local_idx = counter.get(cname, 0)
                global_idx_map[(cname, local_idx)] = idx
                counter[cname] = local_idx + 1

            # Map (ca, i), (cb, j) to global indices
            subset_idxs = []
            for (ca, i, cb, j) in pairs:
                i_global = global_idx_map[(ca, i)]
                j_global = global_idx_map[(cb, j)]
                idx = pair_to_idx[tuple(sorted((i_global, j_global)))]
                subset_idxs.append(idx)

            W_subset = dists_sliced[subset_idxs]
            idx_map, labels = get_labels(pairs)
            n_pts = len(idx_map)

            # --- Now safely use consistent arrays for evaluation ---
            norm_rmse   = rmse_after_affine(T, W_subset, normalize=True)
            rho         = spearman_corr(T, W_subset)
            alpha, beta, yhat, rmse_val, r2 = affine_fit(W_subset, T)
            T_cal       = alpha * W_subset + beta
            r2          = 1 - np.sum((T_cal - T) ** 2) / np.sum((T - T.mean()) ** 2)
            trip_acc = triplet_accuracy(pairs, W_subset, T, idx_map)

            dist_mat = np.zeros((n_pts, n_pts))
            for (ca, i, cb, j), d in zip(pairs, T):
                a = idx_map[(ca, i)]
                b = idx_map[(cb, j)]
                dist_mat[a, b] = dist_mat[b, a] = d

            knn = KNeighborsClassifier(n_neighbors=1, metric="precomputed")
            knn.fit(dist_mat, labels)
            knn_acc = knn.score(dist_mat, labels)

            n_clusters = len(np.unique(labels))
            clustering = AgglomerativeClustering(n_clusters=n_clusters, metric='precomputed', linkage='average')
            y_pred     = clustering.fit_predict(dist_mat)

            ari    = adjusted_rand_score(labels, y_pred)
            nmi    = normalized_mutual_info_score(labels, y_pred)
            purity = compute_purity(np.array(labels), y_pred)

            with open(eval_csv_path, "a") as f:
                f.write(f"{res},{p},{s:.4f},{norm_rmse:.4f},{rho:.4f},{r2:.4f},{trip_acc:.4f},{rmse_val:.4f},"
                        f"{t_sliced:.4f},{t_sinkhorn:.4f},{t_toscani:.4f}, {knn_acc:.4f},{ari:.4f},{nmi:.4f},{purity:.4f}\n")

            del T, T_cal, dist_mat, y_pred, labels, idx_map
            gc.collect()

        del dists_sliced, tp, pairs, y_same, all_data, label_list
        gc.collect()

print(f"\n✅ All results written to {eval_csv_path}")
