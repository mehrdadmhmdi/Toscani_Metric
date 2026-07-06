import math
import numpy as np
from utils_ext.synthetic import Spec, sample
from utils_ext.toscani_mc import DiscreteMeasure, ts_estimate
from utils_ext.mmd_energy import energy_mmd2
from utils_ext.common import ensure_dir, write_json, write_csv
from utils_ext.plots_extra import plot_scatter_linear

def run(out_dir: str, task: dict):
    out_dir = ensure_dir(out_dir)
    d = int(task.get("d", 2))
    s = float(task.get("s", 1.5))
    alpha = float(task.get("alpha", 2*s - d))
    if not (0.0 < alpha < 2.0):
        raise ValueError(f"Need alpha=2s-d in (0,2); got alpha={alpha}. Choose s in (d/2, d/2+1).")
    H = s - d / 2.0
    c_theory = (
        math.pi ** (d / 2.0)
        * math.gamma(1.0 - H)
        / (H * (2.0 ** (2.0 * H)) * math.gamma(d / 2.0 + H))
    )

    n = int(task.get("n", 2500))
    M = int(task.get("M", 4096))
    r_min = float(task.get("r_min", 1e-2))
    r_max = float(task.get("r_max", 50.0))
    seed = int(task.get("seed", 0))
    K = int(task.get("K", 80))

    rng = np.random.default_rng(seed)

    T2=[]; E2=[]; rows=[]
    for k in range(K):
        shift = float(rng.uniform(0.0, 2.0))
        cov_scale = float(rng.uniform(0.4, 1.3))
        mu_spec = Spec("gaussian", d=d, params={"mean":[0.0]*d, "cov_scale":cov_scale})
        nu_spec = Spec("gaussian", d=d, params={"mean":[shift]+[0.0]*(d-1), "cov_scale":cov_scale})
        X = sample(mu_spec, n=n, seed=seed+11*k+1)
        Y = sample(nu_spec, n=n, seed=seed+11*k+2)

        mu = DiscreteMeasure.from_samples(X)
        nu = DiscreteMeasure.from_samples(Y)
        T = ts_estimate(mu, nu, p=2.0, s=s, M=M, r_min=r_min, r_max=r_max, seed=seed+11*k+3)
        t2 = T*T
        e2 = energy_mmd2(X, Y, alpha=alpha, unbiased=True, chunk=512)

        T2.append(t2); E2.append(e2)
        rows.append({"k":k,"d":d,"s":s,"alpha":alpha,"shift":shift,"cov_scale":cov_scale,"T2":float(t2),"energy_mmd2":float(e2)})

    T2 = np.asarray(T2,float); E2=np.asarray(E2,float)
    c_fit = float((E2 * T2).sum() / (E2 * E2).sum())

    rel_err_fit = np.abs(T2 - c_fit * E2) / (np.abs(T2) + 1e-12)
    rel_err_theory = np.abs(T2 - c_theory * E2) / (np.abs(T2) + 1e-12)

    summary = {
        "d": d, "s": s, "alpha": alpha,
        "fit_c": c_fit,
        "theory_c": c_theory,
        "fit_over_theory": c_fit / c_theory,
        "abs_rel_gap_c": abs(c_fit - c_theory) / c_theory,
        "median_rel_err_fit": float(np.median(rel_err_fit)),
        "q95_rel_err_fit": float(np.quantile(rel_err_fit, 0.95)),
        "median_rel_err_theory": float(np.median(rel_err_theory)),
        "q95_rel_err_theory": float(np.quantile(rel_err_theory, 0.95)),
        "K": K
    }

    write_json(out_dir/"task.json", task)
    write_json(out_dir/"summary.json", summary)
    write_csv(out_dir/"metrics.csv", rows)

    plot_scatter_linear(
        E2, T2,
        fr"$\mathrm{{MMD}}_{{k_\alpha}}^2$",
        fr"$\mathrm{{T}}_{{{s:.2f},2}}^2$",
        fr"$p=2$ identity check ($\alpha$={alpha:.3f}), fit $c={c_fit:.3g}$, theory $c={c_theory:.3g}$",
        out_dir / "plot_T2_vs_energy.png",
        fit=True
    )
