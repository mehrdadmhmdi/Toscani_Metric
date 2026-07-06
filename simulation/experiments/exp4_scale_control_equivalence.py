import numpy as np
from utils_ext.synthetic import Spec, sample, mix
from utils_ext.toscani_mc import DiscreteMeasure, ts_estimate
from utils_ext.wasserstein_extra import wasserstein_1d_empirical, sliced_wasserstein
from utils_ext.common import ensure_dir, write_json, write_csv
from utils_ext.metrics_extra import loglog_fit
from utils_ext.plots_extra import plot_lines, plot_loglog_scatter

def run(out_dir: str, task: dict):
    out_dir = ensure_dir(out_dir)

    d = int(task.get("d", 2))
    p = float(task.get("p", 2))
    s = float(task.get("s", 1.5))
    alpha = float(task.get("alpha", s - d / p))

    n = int(task.get("n", 30000 if d == 2 else 50000))
    M = int(task.get("M",
                     8192 if d == 2 and p == 2 else 16384 if d == 16 and p == 2 else 32768 if d == 16 and p == 5 else 8192))
    n_proj = int(task.get("n_proj", 8192 if d == 2 else 16384))

    r_min = float(task.get("r_min", 1e-3 if d == 2 else 5e-4))
    r_max = float(task.get("r_max", 8.0 if p == 2 else 6.0))
    seed = int(task.get("seed", 0))

    n_reps = int(task.get("n_reps", 50))
    eps_list = [float(x) for x in task.get("eps_list", np.geomspace(0.3, 1e-3, 32))]

    if not (d / p < s < 1.0 + d / p):
        raise ValueError(
            f"Need d/p < s < 1 + d/p. Got d={d}, p={p}, s={s}."
        )
    mu_spec  = Spec("uniform_box", d=d, params={"lo": 0.0, "hi": 1.0})
    rho_spec = Spec("uniform_box", d=d, params={"lo": 0.0, "hi": 1.0})

    W_vals, T_vals, rows = [], [], []

    for rep in range(n_reps):
        rep_seed = seed + 1000 * rep

        X0 = sample(mu_spec, n=n, seed=rep_seed)
        Y0 = sample(rho_spec, n=n, seed=rep_seed + 1)
        Y0 = np.clip(Y0**3, 0.0, 1.0)

        mu = DiscreteMeasure.from_samples(X0)

        for j, eps in enumerate(eps_list):
            Xeps = mix(X0, Y0, eps, seed=rep_seed + 10_000 * j)
            nu = DiscreteMeasure.from_samples(Xeps)

            T = ts_estimate(mu, nu, p=p, s=s, M=M, r_min=r_min, r_max=r_max, seed=rep_seed + 7 + j)

            if d == 1:
                W = wasserstein_1d_empirical(X0[:, 0], Xeps[:, 0], p=p)
            else:
                W = sliced_wasserstein(X0, Xeps, p=p, n_proj=n_proj, seed=rep_seed + 9 + j)

            control = max(W ** alpha, W) if W > 0 else np.nan
            ratio = T / control if control > 0 else np.nan

            W_vals.append(W)
            T_vals.append(T)
            rows.append({
                "rep": rep, "d": d, "p": p, "s": s, "alpha": alpha,
                "eps": eps, "W": float(W), "control": float(control),
                "T": float(T), "ratio": float(ratio)
            })

    write_json(out_dir / "task.json", task)
    write_csv(out_dir / "metrics.csv", rows)

    # per-eps summaries for line plots
    eps_arr = np.asarray(eps_list, float)
    W_arr = np.asarray(W_vals, float).reshape(n_reps, len(eps_list))
    T_arr = np.asarray(T_vals, float).reshape(n_reps, len(eps_list))

    W_mean = W_arr.mean(axis=0)
    T_mean = T_arr.mean(axis=0)

    baseline_label = fr"$W_{{{int(p)}}}$" if d == 1 else fr"${{Sliced-}}{{W}}_{{{int(p)}}}$"

    plot_lines(
        eps_arr, [W_mean], [baseline_label],
        r"$\varepsilon$ (contamination proportion)", baseline_label,
        fr"Convergence under contamination $(d={d},p={int(p)})$",
        out_dir / "plot_W_vs_eps.png", xscale="log", yscale="log"
    )

    plot_lines(eps_arr, [T_mean], [fr"$T_{{{s:.2f},{int(p)}}}$"],
               r"$\varepsilon$ (contamination proportion)", fr"$T_{{{s:.2f},{int(p)}}}$",
               fr"Convergence under contamination $(d={d},p={int(p)},s={s:.2f})$",
               out_dir / "plot_T_vs_eps.png", xscale="log", yscale="log")

    W_vals = np.asarray(W_vals, float)
    T_vals = np.asarray(T_vals, float)
    control_vals = np.maximum(W_vals ** alpha, W_vals)
    ratio_vals = T_vals / control_vals

    slope, intercept, rmse = loglog_fit(control_vals, T_vals)

    summary = {
        "d": d, "p": p, "s": s, "alpha": alpha,
        "baseline": "W_p" if d == 1 else "sliced_wasserstein",
        "loglog_slope_T_vs_control": slope,
        "loglog_intercept_T_vs_control": intercept,
        "loglog_rmse_T_vs_control": rmse,
        "ratio_median": float(np.nanmedian(ratio_vals)),
        "ratio_q95": float(np.nanquantile(ratio_vals, 0.95)),
        "ratio_max": float(np.nanmax(ratio_vals)),
        "n_reps": n_reps
    }
    write_json(out_dir / "summary.json", summary)
    write_csv(out_dir / "summary.csv", [summary])

    baseline_tex = fr"W_{{{int(p)}}}" if d == 1 else fr"{{}}^{{\mathrm{{(Sliced)}}}}{{W}}_{{{int(p)}}}"
    control_label = fr"$\max({baseline_tex}^\alpha,\ {baseline_tex})$"

    plot_loglog_scatter(
        control_vals, T_vals,
        control_label, fr"$\mathrm{{T}}_{{{s:.2f},{int(p)}}}$",
        "Scale-controlled scatter (bounded support)",
        out_dir / "plot_scatter_control_T.png",
        fit=True
    )
