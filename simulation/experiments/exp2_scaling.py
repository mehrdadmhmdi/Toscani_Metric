import numpy as np
from utils_ext.synthetic import Spec, sample
from utils_ext.toscani_mc import DiscreteMeasure, ts_estimate
from utils_ext.wasserstein_extra import wasserstein_1d_empirical, sliced_wasserstein
from utils_ext.metrics_extra import loglog_fit
from utils_ext.common import ensure_dir, write_json, write_csv
from utils_ext.plots_extra import plot_loglog_scatter

def run(out_dir: str, task: dict):
    out_dir = ensure_dir(out_dir)
    d = int(task.get("d", 2))
    p = float(task.get("p", 2))
    s = float(task.get("s", 1.5))
    n = int(task.get("n", 3000))
    M = int(task.get("M", 4096))
    r_min = float(task.get("r_min", 1e-2))
    r_max = float(task.get("r_max", 50.0))
    n_proj = int(task.get("n_proj", 128))
    seed = int(task.get("seed", 0))
    lambdas = np.array(task.get("lambdas", [0.25,0.5,1.0,2.0,4.0,8.0]), float)
    if not (d / p < s < 1.0 + d / p):
        raise ValueError(
            f"Need d/p < s < 1 + d/p. Got d={d}, p={p}, s={s}."
        )
    # mu_spec = Spec("gaussian_mixture", d=d, params={
    #     "means":[[-0.8]+[0.0]*(d-1), [0.8]+[0.0]*(d-1)],
    #     "weights":[0.5,0.5],
    #     "cov_scale":0.4
    # })
    # nu_spec = Spec("gaussian_mixture", d=d, params={
    #     "means":[[-0.4]+[0.0]*(d-1), [1.2]+[0.0]*(d-1)],
    #     "weights":[0.5,0.5],
    #     "cov_scale":0.4
    # })
    mu_spec = Spec("rand_mixture", d=d, params={"k": 50, "mean_scale": 2.0, "cov_floor": 0.2, "cov_spread": 2.0})
    nu_spec = Spec("rand_mixture", d=d, params={"k": 50, "mean_scale": 2.0, "cov_floor": 0.2, "cov_spread": 2.0})

    X0 = sample(mu_spec, n=n, seed=seed)
    Y0 = sample(nu_spec, n=n, seed=seed+1)

    W_list=[]; T_list=[]; rows=[]
    for lam in lambdas:
        X = lam * X0; Y = lam * Y0
        mu = DiscreteMeasure.from_samples(X)
        nu = DiscreteMeasure.from_samples(Y)
        T = ts_estimate(
            mu, nu, p=p, s=s, M=M,
            r_min=r_min / lam,
            r_max=r_max / lam,
            seed=seed
        )
        if d==1:
            W = wasserstein_1d_empirical(X[:,0], Y[:,0], p=p)
        else:
            W = sliced_wasserstein(X, Y, p=p, n_proj=n_proj, seed=seed)
        W_list.append(W); T_list.append(T)
        rows.append({"d":d,"p":p,"s":s,"lambda":float(lam),"W":float(W),"T":float(T)})

    W_list=np.array(W_list,float); T_list=np.array(T_list,float)
    slope_W, _, rmse_W = loglog_fit(lambdas, W_list)
    slope_T, _, rmse_T = loglog_fit(lambdas, T_list)

    summary = {
        "d": d, "p": p, "s": s,
        "slope_W": slope_W,
        "slope_T": slope_T,
        "theory_slope_W": 1.0,
        "theory_slope_T": float(s - d/p),
        "rmse_log_W": rmse_W,
        "rmse_log_T": rmse_T,
        "baseline": "W_p" if d == 1 else "sliced_wasserstein",
    }

    write_json(out_dir/"task.json", task)
    write_json(out_dir/"summary.json", summary)
    write_csv(out_dir/"metrics.csv", rows)

    transport_label = fr"$W_{{{int(p)}}}$" if d == 1 else fr"${{Sliced-}}{{W}}_{{{int(p)}}}$"
    transport_title = r"Scaling of $W_p$ under dilation" if d == 1 else "Scaling of sliced Wasserstein under dilation"

    plot_loglog_scatter(
        lambdas, W_list,
        r"$\lambda$ (dilation factor)", transport_label,
        transport_title,
        out_dir / "plot_scaling_W.png"
    )

    plot_loglog_scatter(
        lambdas, T_list,
        r"$\lambda$ (dilation factor)", fr"$\mathrm{{T}}_{{{s:.2f},{int(p)}}}$",
        fr"Scaling of $\mathrm{{T}}_{{{s:.2f},{int(p)}}}$ under dilation",
        out_dir / "plot_scaling_T.png"
    )
