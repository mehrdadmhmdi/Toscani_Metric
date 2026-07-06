# run_equivalence_cluster.py
import os, re, csv, json, warnings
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
from joblib import Parallel, delayed

from utils.orchestrator import toscani_plot
from utils.pairing import build_idx_map
from utils.calibration_eval import rmse_after_affine, spearman_corr, auc_same_vs_diff, affine_fit, triplet_accuracy
from utils.evaluation import runtime_per_pair_full
from utils.viz import plot_scatter_with_fit, plot_bland_altman, plot_roc, save_dotmark_montage

# -----------------------
# Settings (edit if needed)
# -----------------------
MAIN_FOLDER = "data/Data"
OUTPUT_BASE = "results_equivalence"

RES_LIST = [256] # [32, 64, 128, 256]
P_LIST   = [2, 5]

# Fixed s grids to match your LaTeX table
S_GRID = {
    2: [1.01, 1.34, 1.66, 1.99],
    5: [0.41, 0.74, 1.06, 1.39],
}

EXCLUDED_CLASSES = {"CauchyDensity", "WhiteNoise"}

N_PROJ_SLICED = 64
SINKHORN_REG  = 1e-2
SEED = 0

# runtime table uses the *largest s* in each grid (matches your LaTeX runtime table)
S_RUNTIME = {p: max(S_GRID[p]) for p in P_LIST}
RUNTIME_SUBSET_K = 10

# Montage
MONTAGE_RES = 128
MONTAGE_COLS = 10

# Pairing resolution used to build shared_pairs
# safest default: first resolution actually loaded in this run
PAIR_RES = RES_LIST[0]

# -----------------------
# Helpers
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
        with open(p, "r", newline="") as f:
            r = csv.DictReader(f)
            rows.extend(list(r))
    if not rows:
        return
    write_csv(out_path, list(rows[0].keys()), rows)

def make_panel_axes(n_panels, panel_width=4.5, height=4.2):
    fig, axs = plt.subplots(1, n_panels, figsize=(panel_width * n_panels, height))
    if n_panels == 1:
        axs = [axs]
    return fig, axs

# -----------------------
# One (p,res) task (parallel unit)
# -----------------------
def run_task(p_val, R, data_dict_R, shared_pairs, shared_y_same):
    out_task = Path(OUTPUT_BASE) / "task_outputs" / f"p{p_val}_res{R}"
    ensure_dir(out_task)

    tp = toscani_plot(data_dict_R, baseline="sliced", p=p_val, reg=SINKHORN_REG, seed=SEED)
    tp.pairs = shared_pairs
    tp.y_same = shared_y_same

    # baseline W_p (sliced)
    W_vec = tp.cache_baseline(n_proj=N_PROJ_SLICED)

    # Toscani grid
    s_list = S_GRID[p_val]
    tp.compute_toscani(s_list)
    idx_map = build_idx_map(tp.data)

    rows = []
    for s in s_list:
        T_vec = tp.T_by_s[s]

        nrmse = rmse_after_affine(T_vec, W_vec, normalize=True)  # normalized by mean(W)
        rho   = spearman_corr(T_vec, W_vec)
        tacc  = triplet_accuracy(shared_pairs, W_vec, T_vec, idx_map)

        # extra diagnostics (exported)
        auc_w = auc_same_vs_diff(W_vec, shared_y_same)
        auc_t = auc_same_vs_diff(T_vec, shared_y_same)
        alpha, beta, _, rmse_lin, r2_lin = affine_fit(W_vec, T_vec)

        rows.append({
            "p": p_val,
            "res": R,
            "s": s,
            "nrmse": nrmse,
            "spearman": rho,
            "triplet_acc": tacc,
            "auc_w": auc_w,
            "auc_t": auc_t,
            "affine_alpha": alpha,
            "affine_beta": beta,
            "affine_rmse": rmse_lin,
            "affine_r2": r2_lin,
            "n_pairs": len(shared_pairs),
        })

    # runtime row for s_runtime
    s_rt = S_RUNTIME[p_val]
    rt = runtime_per_pair_full(
        shared_pairs, data_dict_R,
        p=p_val, n_proj=N_PROJ_SLICED, reg=SINKHORN_REG, s=s_rt, seed=SEED,
        subset_k=RUNTIME_SUBSET_K,
        allow_sinkhorn_max_points=999999999  # allows 128x128 but skips 256x256
    )

    rho_rt = [r["spearman"] for r in rows if abs(float(r["s"]) - float(s_rt)) < 1e-12][0]

    runtime_row = {
        "p": p_val,
        "res": R,
        "s": s_rt,
        "correlation": rho_rt,
        "time_sliced": rt["sliced"],
        "time_sinkhorn": rt["sinkhorn"],
        "time_toscani": rt["toscani"],
        "subset_k": RUNTIME_SUBSET_K,
        "n_proj": N_PROJ_SLICED,
        "reg": SINKHORN_REG,
    }

    # write per-task outputs (cluster-safe)
    metrics_csv = out_task / f"metrics_p{p_val}_res{R}.csv"
    runtime_csv = out_task / f"runtime_p{p_val}_res{R}.csv"
    vec_npz     = out_task / f"vectors_p{p_val}_res{R}.npz"

    write_csv(metrics_csv, list(rows[0].keys()), rows)
    write_csv(runtime_csv, list(runtime_row.keys()), [runtime_row])

    # store vectors for plotting
    npz_dict = {"W": W_vec, "y_same": shared_y_same}
    for s in s_list:
        npz_dict[f"T_s{str(s).replace('.','_')}"] = tp.T_by_s[s]
    np.savez_compressed(vec_npz, **npz_dict)

    return str(metrics_csv), str(runtime_csv), str(vec_npz)

# -----------------------
# Plot assembly (after tasks)
# -----------------------
def make_all_plots():
    fig_dir = Path(OUTPUT_BASE) / "figures"
    ensure_dir(fig_dir)

    n_res = len(RES_LIST)

    for p_val in P_LIST:
        for s in S_GRID[p_val]:
            s_key = f"T_s{str(s).replace('.','_')}"

            W_by_res, T_by_res, y_by_res = {}, {}, {}
            for R in RES_LIST:
                npz = Path(OUTPUT_BASE) / "task_outputs" / f"p{p_val}_res{R}" / f"vectors_p{p_val}_res{R}.npz"
                if not npz.exists():
                    continue
                z = np.load(npz, allow_pickle=False)
                if ("W" in z) and (s_key in z) and ("y_same" in z):
                    W_by_res[R] = z["W"]
                    T_by_res[R] = z[s_key]
                    y_by_res[R] = z["y_same"]

            # Scatter
            fig, axs = make_panel_axes(n_res, panel_width=4.5, height=4.2)
            for i, R in enumerate(RES_LIST):
                if R in W_by_res:
                    plot_scatter_with_fit(
                        W_by_res[R], T_by_res[R],
                        ax=axs[i],
                        title=f"{R}×{R} Pixels",
                        xlabel=fr"$W_{p_val}$",
                        ylabel=fr"$T_{{{s},{p_val}}}$"
                    )
                else:
                    axs[i].axis("off")
            plt.subplots_adjust(top=0.85, wspace=0.35)
            plt.figtext(0.5, 0.95, f"p = {p_val}    s = {s}", ha="center", fontsize=14)
            fig.savefig(fig_dir / f"scatter_plot_p{p_val}_s{str(s).replace('.','_')}.png", dpi=600, bbox_inches="tight")
            plt.close(fig)

            # Bland–Altman
            fig, axs = make_panel_axes(n_res, panel_width=4.5, height=4.2)
            for i, R in enumerate(RES_LIST):
                if R in W_by_res:
                    plot_bland_altman(W_by_res[R], T_by_res[R], ax=axs[i], title=f"{R}×{R} Pixels")
                else:
                    axs[i].axis("off")
            plt.subplots_adjust(top=0.85, wspace=0.35)
            plt.figtext(0.5, 0.95, f"p = {p_val}    s = {s}", ha="center", fontsize=14)
            fig.savefig(fig_dir / f"ba_plot_p{p_val}_s{str(s).replace('.','_')}.png", dpi=600, bbox_inches="tight")
            plt.close(fig)

            # ROC
            fig, axs = make_panel_axes(n_res, panel_width=4.5, height=4.2)
            for i, R in enumerate(RES_LIST):
                if R in W_by_res:
                    metrics_dict = {fr"$W_{p_val}$": W_by_res[R], "Toscani": T_by_res[R]}
                    plot_roc(metrics_dict, y_by_res[R], ax=axs[i], title=f"{R}×{R} Pixels")
                else:
                    axs[i].axis("off")
            plt.subplots_adjust(top=0.85, wspace=0.35)
            plt.figtext(0.5, 0.95, f"p = {p_val}    s = {s}", ha="center", fontsize=14)
            fig.savefig(fig_dir / f"roc_plot_p{p_val}_s{str(s).replace('.','_')}.png", dpi=600, bbox_inches="tight")
            plt.close(fig)

# -----------------------
# Main
# -----------------------
if __name__ == "__main__":
    ensure_dir(OUTPUT_BASE)

    # Save run config
    with open(Path(OUTPUT_BASE) / "run_config.json", "w") as f:
        json.dump({
            "MAIN_FOLDER": MAIN_FOLDER,
            "RES_LIST": RES_LIST,
            "P_LIST": P_LIST,
            "S_GRID": S_GRID,
            "EXCLUDED_CLASSES": sorted(list(EXCLUDED_CLASSES)),
            "N_PROJ_SLICED": N_PROJ_SLICED,
            "SINKHORN_REG": SINKHORN_REG,
            "SEED": SEED,
            "RUNTIME_SUBSET_K": RUNTIME_SUBSET_K,
            "MONTAGE_RES": MONTAGE_RES,
            "MONTAGE_COLS": MONTAGE_COLS,
            "PAIR_RES": PAIR_RES,
        }, f, indent=2)

    # Load data
    data_by_res = load_data_by_resolution(MAIN_FOLDER, RES_LIST, EXCLUDED_CLASSES)

    # Save montage
    if MONTAGE_RES in data_by_res and len(data_by_res[MONTAGE_RES]) > 0:
        out_mont = Path(OUTPUT_BASE) / "data_montages" / f"DOTmark_montage_res{MONTAGE_RES}.png"
        save_dotmark_montage(data_by_res[MONTAGE_RES], str(out_mont), n_cols=MONTAGE_COLS, seed=SEED)

    # Shared pairs from chosen resolution
    if PAIR_RES not in data_by_res or len(data_by_res[PAIR_RES]) == 0:
        raise RuntimeError(f"Resolution {PAIR_RES} data not found; needed to build shared_pairs.")

    pairing_tp = toscani_plot(data_by_res[PAIR_RES], baseline="sliced", p=2, reg=SINKHORN_REG, seed=SEED)
    shared_pairs, shared_y_same = pairing_tp.prepare_all_pairs()

    # Tasks over (p,res)
    tasks = []
    for p_val in P_LIST:
        for R in RES_LIST:
            if R in data_by_res and len(data_by_res[R]) > 0:
                tasks.append((p_val, R))

    if not tasks:
        raise RuntimeError("No tasks found: check MAIN_FOLDER / RES_LIST / excluded classes.")

    # Best practice: use Slurm CPU allocation (no n_jobs=-1)
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE")
    n_jobs = int(slurm_cpus) if slurm_cpus is not None else (os.cpu_count() or 1)
    n_jobs = max(1, min(n_jobs, len(tasks)))

    print(f"Using n_jobs={n_jobs} for {len(tasks)} tasks (from Slurm if available).")

    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run_task)(p_val, R, data_by_res[R], shared_pairs, shared_y_same)
        for (p_val, R) in tasks
    )

    metric_csvs  = [r[0] for r in results]
    runtime_csvs = [r[1] for r in results]

    # Merge exported CSVs
    merge_csv(metric_csvs,  Path(OUTPUT_BASE) / "metrics_full.csv")
    merge_csv(runtime_csvs, Path(OUTPUT_BASE) / "runtime_table.csv")

    # CSV for LaTeX optimal_s table
    in_path = Path(OUTPUT_BASE) / "metrics_full.csv"
    out_path = Path(OUTPUT_BASE) / "table_optimal_s.csv"
    rows = []
    with open(in_path, "r", newline="") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            rows.append({
                "p": row["p"], "res": row["res"], "s": row["s"],
                "nrmse": row["nrmse"], "spearman": row["spearman"], "triplet_acc": row["triplet_acc"]
            })
    write_csv(out_path, ["p","res","s","nrmse","spearman","triplet_acc"], rows)

    # Make plots
    make_all_plots()

    print("\n✅ Done. See:", OUTPUT_BASE)
