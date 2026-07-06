import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
from pathlib import Path

from utils.orchestrator import toscani_plot
from utils.pairing import build_idx_map
from utils.calibration_eval import spearman_corr, auc_same_vs_diff, triplet_accuracy
from utils.evaluation import runtime_per_pair_full
from utils.viz import plot_scatter_with_fit, plot_roc, save_dotmark_montage

from utils_ext.common import ensure_dir, write_json, write_csv
from utils_ext.metrics_extra import loglog_fit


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

def run(out_dir: str, task: dict):
    out_dir = ensure_dir(out_dir)
    MAIN_FOLDER = task["MAIN_FOLDER"]
    RES_LIST = task.get("RES_LIST", [32,64,128,256])
    P_LIST = task.get("P_LIST", [2,5])
    S_GRID = task["S_GRID"]
    EXCLUDED_CLASSES = set(task.get("EXCLUDED_CLASSES", []))
    N_PROJ_SLICED = int(task.get("N_PROJ_SLICED", 64))
    SINKHORN_REG = float(task.get("SINKHORN_REG", 1e-2))
    SEED = int(task.get("SEED", 0))
    RUNTIME_SUBSET_K = int(task.get("RUNTIME_SUBSET_K", 10))
    MONTAGE_RES = int(task.get("MONTAGE_RES", 128))
    MONTAGE_COLS = int(task.get("MONTAGE_COLS", 10))
    PAIR_RES = int(task.get("PAIR_RES", RES_LIST[0]))
    allow_sinkhorn_max_points = int(task.get("allow_sinkhorn_max_points", 16384))

    data_by_res = load_data_by_resolution(MAIN_FOLDER, RES_LIST, EXCLUDED_CLASSES)

    if (MONTAGE_RES in data_by_res) and (len(data_by_res[MONTAGE_RES])>0):
        save_dotmark_montage(data_by_res[MONTAGE_RES], str(out_dir/"DOTmark_montage.png"), n_cols=MONTAGE_COLS, seed=SEED)

    if PAIR_RES not in data_by_res or len(data_by_res[PAIR_RES])==0:
        raise RuntimeError(f"PAIR_RES {PAIR_RES} not found for pairing.")
    pairing_tp = toscani_plot(data_by_res[PAIR_RES], baseline="sliced", p=2, reg=SINKHORN_REG, seed=SEED)
    pairs, y_same = pairing_tp.prepare_all_pairs()

    metric_rows=[]
    runtime_rows=[]
    fig_dir = ensure_dir(out_dir/"figures")

    for p_val in P_LIST:
        for R in RES_LIST:
            if R not in data_by_res or len(data_by_res[R])==0:
                continue
            tp = toscani_plot(data_by_res[R], baseline="sliced", p=p_val, reg=SINKHORN_REG, seed=SEED)
            tp.pairs = pairs
            tp.y_same = y_same

            W_vec = tp.cache_baseline(n_proj=N_PROJ_SLICED)
            s_list = S_GRID[str(p_val)] if isinstance(next(iter(S_GRID.keys())), str) else S_GRID[p_val]
            tp.compute_toscani(s_list)
            idx_map = build_idx_map(tp.data)

            for s in s_list:
                T_vec = tp.T_by_s[s]
                rho = spearman_corr(T_vec, W_vec)
                auc_w = auc_same_vs_diff(W_vec, y_same)
                auc_t = auc_same_vs_diff(T_vec, y_same)
                tacc = triplet_accuracy(pairs, W_vec, T_vec, idx_map)
                slope, intercept, rmse = loglog_fit(W_vec, T_vec)
                metric_rows.append({
                    "p": p_val, "res": R, "s": s,
                    "spearman": rho,
                    "auc_w": auc_w, "auc_t": auc_t,
                    "triplet_acc": tacc,
                    "loglog_slope": slope, "loglog_intercept": intercept, "loglog_rmse": rmse,
                    "n_pairs": len(pairs)
                })

                # Save per-(p,res,s) plots (cluster-safe)
                try:
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(5.2,4.6))
                    plot_scatter_with_fit(W_vec, T_vec, ax=ax, title=fr"$p={p_val}$, $s={s}$, res={R}")
                    fig.savefig(fig_dir/f"scatter_p{p_val}_s{str(s).replace('.','_')}_res{R}.png", dpi=300, bbox_inches="tight")
                    plt.close(fig)

                    fig, ax = plt.subplots(figsize=(5.2,4.6))
                    plot_roc({fr"$W_{p_val}$": W_vec, fr"$T_{s,p}$": T_vec}, y_same, ax=ax, title=fr"ROC: $p={p_val}$, $s={s}$, res={R}")
                    fig.savefig(fig_dir/f"roc_p{p_val}_s{str(s).replace('.','_')}_res{R}.png", dpi=300, bbox_inches="tight")
                    plt.close(fig)
                except Exception:
                    pass

            s_rt = max(s_list)
            rt = runtime_per_pair_full(
                pairs, data_by_res[R],
                p=p_val, n_proj=N_PROJ_SLICED, reg=SINKHORN_REG, s=s_rt, seed=SEED,
                subset_k=RUNTIME_SUBSET_K,
                allow_sinkhorn_max_points=allow_sinkhorn_max_points
            )
            rho_rt = [r["spearman"] for r in metric_rows if (r["p"]==p_val and r["res"]==R and abs(float(r["s"])-float(s_rt))<1e-12)]
            rho_rt = float(rho_rt[0]) if rho_rt else float("nan")

            runtime_rows.append({
                "p": p_val, "res": R, "s": s_rt,
                "correlation": rho_rt,
                "time_sliced": rt["sliced"],
                "time_sinkhorn": rt["sinkhorn"],
                "time_toscani": rt["toscani"],
                "subset_k": RUNTIME_SUBSET_K,
                "n_proj": N_PROJ_SLICED,
                "reg": SINKHORN_REG,
            })

    write_json(out_dir/"task.json", task)
    write_csv(out_dir/"dotmark_metrics.csv", metric_rows)
    write_csv(out_dir/"dotmark_runtime.csv", runtime_rows)
