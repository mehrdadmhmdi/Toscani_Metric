#======================================#
#        Plotting the Equivalence      #
#======================================#
import warnings
warnings.filterwarnings("ignore")
import gc
import numpy as np
import random, re, os
import matplotlib.pyplot as plt
from pathlib import Path

from utils.orchestrator import toscani_plot
from utils.metrics import wasserstein_distance_sliced, wasserstein_distance, toscani_metric
from utils.core_utils import _to_prob, downsample_prob

from utils.evaluation import cache_baseline, compute_toscani_grid, runtime_per_pair
from utils.calibration_eval import affine_fit, calibrate_T_to_W, rmse_after_affine, spearman_corr, auc_same_vs_diff
from utils.viz import plot_scatter_with_fit, plot_bland_altman, plot_roc, plot_within_cross_box, distance_heatmap, mds_from_distance
from utils.pairing import prepare_all_pairs, prepare_pairs
import matplotlib.font_manager as fm

#======================================#
# Load data
main_folder_path = 'data/Data'
RES_LIST =  [32, 256]
pats = {r: re.compile(fr"(?<!\d){r}(?!\d)") for r in RES_LIST}
data_by_res = {r: {} for r in RES_LIST}
output_base = "results"
os.makedirs(output_base, exist_ok=True)

for subdir in Path(main_folder_path).iterdir():
    if not subdir.is_dir():
        continue
    class_name = subdir.name
    for f in sorted(subdir.glob('*.csv')):
        fname = f.name
        for R, pat in pats.items():
            if pat.search(fname):
                arr = np.loadtxt(f, delimiter=',', skiprows=1)
                data_by_res[R].setdefault(class_name, []).append(arr)
                break

#======================================#
# Sample Toscani s values for p=2 and p=5
# p2_s_val = round(random.uniform(1.01, 1.99), 3)
# p5_s_val = round(random.uniform(0.41, 1.39), 3)
p2_s_val = 1.482
p5_s_val = 0.693
print(f"\nS value for p=2: {p2_s_val} --- S value for p=5: {p5_s_val}\n")

# Init metrics CSV
metrics_path = os.path.join(output_base, "summary_metrics.csv")
if not os.path.exists(metrics_path):
    with open(metrics_path, "w") as f:
        f.write("p,s,res,spearman,time_w2,time_toscani\n")


#======================================#
# Loop across values and plot
for p_val in [2, 5]: #2,5
    s_val = 1.482 if p_val == 2 else 0.693
    tp_W = {}
    tp_T = {}

    # Reuse the same pairs across all resolutions (generated from 128x128)
    pairing_tp = toscani_plot(data_by_res[256], baseline='sliced', p=p_val, reg=1e-2, seed=0)
    # shared_pairs, shared_y_same = pairing_tp.prepare_pairs(n_within_pick=6, max_within_pairs=5, max_cross_pairs=20)
    shared_pairs, shared_y_same = pairing_tp.prepare_all_pairs()

    for R in RES_LIST:
        data_dict = data_by_res.get(R, {})
        if not data_dict:
            continue

        # tp = toscani_plot(data_dict, baseline='sliced', p=p_val, reg=1e-2, seed=0)
        # tp.pairs  = shared_pairs
        # tp.y_same = shared_y_same
        #
        # tp_W[R]  = tp.cache_baseline(n_proj=64)
        # tp.compute_toscani([s_val])
        # tp_T[R] = tp.T_by_s[s_val]
        # del tp, data_dict
        # gc.collect()
    # #--------------------------------------------------
    # # Scatter Plot
    # fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    # for i, R in enumerate(RES_LIST):
    #     if R in tp_W and R in tp_T:
    #         plot_scatter_with_fit(tp_W[R], tp_T[R], ax=axs[i], title=f"{R}×{R} Pixels")
    # fname = f"scatter_plot_p{p_val}_s{str(s_val).replace('.', '_')}.png"
    # plt.tight_layout()
    # plt.savefig(os.path.join(output_base, fname), dpi=600)
    # plt.close(fig)
    # print(f"Scatter Plot for p = {p_val} saved!")
    #
    # #--------------------------------------------------
    # # Bland-Altman Plot
    # fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    # for i, R in enumerate(RES_LIST):
    #     if R in tp_W and R in tp_T:
    #         plot_bland_altman(tp_W[R], tp_T[R], ax=axs[i], title=f"{R}×{R} Pixels")
    # fname = f"ba_plot_p{p_val}_s{str(s_val).replace('.', '_')}.png"
    # plt.tight_layout()
    # plt.savefig(os.path.join(output_base, fname), dpi=600)
    # plt.close(fig)
    # print(f"BA Plot for p = {p_val} saved!")

    #--------------------------------------------------
    # # ROC Plot
    # fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    # for i, R in enumerate(RES_LIST):
    #     if R in tp_W and R in tp_T:
    #         row, col = divmod(i, 2)
    #         metrics_dict = {r"$W_2$": tp_W[R], f"Toscani, s = {s_val}": tp_T[R]}
    #         plot_roc(metrics_dict, shared_y_same, ax=axs[row][col], title=f"{R}×{R} Pixels")
    # plt.subplots_adjust(top=0.85, wspace=0.35)
    # plt.tight_layout()
    # fname = f"roc_plot_p{p_val}_s{str(s_val).replace('.', '_')}.png"
    # plt.savefig(os.path.join(output_base, fname), dpi=600)
    # plt.close(fig)
    # print(f"ROC Plot for p = {p_val} saved!")
    # del fig, axs, metrics_dict
    #
    # gc.collect()
    #--------------------------------------------------
    # del pairing_tp
    # gc.collect()
    # Metrics Logging
    for R in RES_LIST:
        if R in tp_W and R in tp_T:
            W_vec = tp_W[R]
            T_vec = tp_T[R]
            # auc_W = auc_same_vs_diff(W_vec, shared_y_same)
            # auc_T = auc_same_vs_diff(T_vec, shared_y_same)
            rho   = spearman_corr(T_vec, W_vec)

            stats = runtime_per_pair(shared_pairs, data_by_res[R], resolutions=(R,), s=s_val)
            t_w2 = [dt for R_, label, dt in stats if (R_ == R and label == 'W2')][0]
            t_T  = [dt for R_, label, dt in stats if (R_ == R and label == 'Toscani')][0]

            print(f"\n=== Resolution {R}x{R}, p = {p_val}, s = {s_val} ===")
            print(f"Spearman ρ(W2, T_s,p): {rho:.3f}")
            print(f"Time per pair — W2({R}): {t_w2:.4f}s, Toscani({R}): {t_T:.4f}s")

            with open(metrics_path, "a") as f:
                f.write(f"{p_val},{s_val},{R},{rho:.3f},{t_w2:.4f},{t_T:.4f}\n")

            del W_vec, T_vec  # or any large objects
            gc.collect()

    del tp_W, tp_T

print("\nDONE!!!")
