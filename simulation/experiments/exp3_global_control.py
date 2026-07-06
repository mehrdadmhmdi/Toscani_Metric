import numpy as np
from utils_ext.synthetic import Spec, sample
from utils_ext.toscani_mc import DiscreteMeasure, ts_estimate
from utils_ext.wasserstein_extra import wasserstein_1d_empirical, sliced_wasserstein
from utils_ext.metrics_extra import loglog_fit
from utils_ext.common import ensure_dir, write_json, write_csv
from utils_ext.plots_extra import plot_loglog_scatter, plot_ratio

def run(out_dir: str, task: dict):
    out_dir = ensure_dir(out_dir)
    d       = int(task.get("d", 2))
    p       = float(task.get("p", 2))
    s       = float(task.get("s", 1.5))
    alpha   = float(task.get("alpha", s - d / p))

    n       = int(task.get("n", 2500))
    M       = int(task.get("M", 4096))
    r_min   = float(task.get("r_min", 1e-3))
    r_max   = float(task.get("r_max", 8.0 if p <= 2 else 6.0))
    n_proj  = int(task.get("n_proj", 128))
    seed    = int(task.get("seed", 0))
    K       = int(task.get("K", 120))

    # New controls for tighter experiments
    shift_min = float(task.get("shift_min", 0.02))
    shift_max = float(task.get("shift_max", 0.60))
    scale_min = float(task.get("scale_min", 1.00))
    scale_max = float(task.get("scale_max", 1.00))
    base_seed = int(task.get("base_seed", seed + 12345))

    rng = np.random.default_rng(seed)

    if not (d / p < s < 1.0 + d / p):
        raise ValueError(f"Need d/p < s < 1 + d/p. Got d={d}, p={p}, s={s}.")
    if alpha <= 0:
        raise ValueError(f"Need alpha > 0. Got alpha={alpha}.")

    # FIX 1: sample the base ONCE, not inside the loop
    base = sample(
        Spec("rand_mixture", d=d, params={
            "k": 20,
            "mean_scale": 1.0,
            "cov_floor": 0.15,
            "cov_spread": 0.60
        }),
        n=n,
        seed=base_seed
    )

    W_list = []
    control_list = []
    T_list = []
    ratio_list = []
    rows = []

    for k in range(K):
        # FIX 2: much narrower perturbation; by default pure translation
        shift = float(rng.uniform(shift_min, shift_max))
        scale = float(rng.uniform(scale_min, scale_max))

        X = base
        Y = scale * base.copy()
        Y[:, 0] += shift

        mu = DiscreteMeasure.from_samples(X)
        nu = DiscreteMeasure.from_samples(Y)

        T = ts_estimate(
            mu, nu, p=p, s=s, M=M, r_min=r_min, r_max=r_max,
            seed=seed + 10 * k + 3
        )

        if d == 1:
            baseline = wasserstein_1d_empirical(X[:, 0], Y[:, 0], p=p)
            baseline_name = "W_p"
        else:
            baseline = sliced_wasserstein(
                X, Y, p=p, n_proj=n_proj, seed=seed + 10 * k + 4
            )
            baseline_name = "sliced_wasserstein"

        control = max(baseline ** alpha, baseline) if baseline > 0 else np.nan
        ratio = T / control if control > 0 else np.nan

        W_list.append(baseline)
        control_list.append(control)
        T_list.append(T)
        ratio_list.append(ratio)

        rows.append({
            "k": k,
            "d": d,
            "p": p,
            "s": s,
            "alpha": alpha,
            "shift": shift,
            "scale": scale,
            "baseline": float(baseline),
            "control": float(control),
            "T": float(T),
            "ratio": float(ratio)
        })

    W_list = np.asarray(W_list, float)
    control_list = np.asarray(control_list, float)
    T_list = np.asarray(T_list, float)
    ratio_list = np.asarray(ratio_list, float)

    # FIX 3: fit against the theoretical control, not raw W
    slope_W, intercept_W, rmse_W = loglog_fit(W_list, T_list)
    slope_C, intercept_C, rmse_C = loglog_fit(control_list, T_list)
    frac_baseline_gt1 = float(np.mean(W_list > 1.0))

    summary = {
        "d": d,
        "p": p,
        "s": s,
        "alpha": alpha,
        "baseline": baseline_name,

        "loglog_slope_T_vs_baseline": slope_W,
        "loglog_intercept_T_vs_baseline": intercept_W,
        "loglog_rmse_T_vs_baseline": rmse_W,

        "loglog_slope_T_vs_control": slope_C,
        "loglog_intercept_T_vs_control": intercept_C,
        "loglog_rmse_T_vs_control": rmse_C,

        "ratio_max": float(np.nanmax(ratio_list)),
        "ratio_q95": float(np.nanquantile(ratio_list, 0.95)),
        "ratio_median": float(np.nanmedian(ratio_list)),

        "baseline_min": float(np.nanmin(W_list)),
        "baseline_max": float(np.nanmax(W_list)),
        "frac_baseline_gt1": frac_baseline_gt1,

        "K": K,
        "shift_min": shift_min,
        "shift_max": shift_max,
        "scale_min": scale_min,
        "scale_max": scale_max,
        "r_min": r_min,
        "r_max": r_max
    }

    write_json(out_dir / "task.json", task)
    write_json(out_dir / "summary.json", summary)
    write_csv(out_dir / "summary.csv", [summary])
    write_csv(out_dir / "metrics.csv", rows)

    baseline_label = fr"$W_{{{int(p)}}}$" if d == 1 else fr"${{}}^{{\mathrm{{(Sliced)}}}}{{W}}_{{{int(p)}}}$"
    baseline_tex   = fr"W_{{{int(p)}}}" if d == 1 else fr"{{}}^{{\mathrm{{(Sliced)}}}}{{W}}_{{{int(p)}}}"
    control_label  = fr"$\max({baseline_tex}^\alpha,\ {baseline_tex})$"

    plot_loglog_scatter(
        control_list,
        T_list,
        control_label,
        fr"$\mathrm{{T}}_{{{s:.2f},{int(p)}}}$",
        "Global control illustration: log-log",
        out_dir / "plot_loglog_T_vs_control.png",
        fit=True)

    plot_loglog_scatter(
        W_list,
        T_list,
        baseline_label,
        fr"$\mathrm{{T}}_{{{s:.2f},{int(p)}}}$",
        "Translation family: log-log against sliced Wasserstein",
        out_dir / "plot_loglog_T_vs_W.png",
        fit=True
    )

    plot_ratio(
        W_list,
        ratio_list,
        baseline_label,
        fr"$\mathrm{{T}}/\max({baseline_tex}^\alpha,\ {baseline_tex})$",
        fr"Ratio check ($\alpha$={alpha:.3f})",
        out_dir / "plot_ratio.png")