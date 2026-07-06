import numpy as np
from utils_ext.synthetic import Spec, sample
from utils_ext.toscani_mc import DiscreteMeasure, ts_estimate
from utils_ext.common import ensure_dir, write_json, write_csv
from utils_ext.plots_extra import plot_lines

def run(out_dir: str, task: dict):
    out_dir = ensure_dir(out_dir)
    d = int(task.get("d", 2))
    p = float(task.get("p", 2))
    n = int(task.get("n", 2500))
    M = int(task.get("M", 4096))
    seed = int(task.get("seed", 0))

    mu_spec = Spec("gaussian", d=d, params={"mean":[0.0]*d, "cov_scale":1.0})
    nu_spec = Spec("gaussian", d=d, params={"mean":[0.8]+[0.0]*(d-1), "cov_scale":1.0})

    X = sample(mu_spec, n=n, seed=seed)
    Y = sample(nu_spec, n=n, seed=seed+1)

    mu = DiscreteMeasure.from_samples(X)
    nu = DiscreteMeasure.from_samples(Y)

    if "s_targets" in task:
        s_grid = np.asarray([float(v) for v in task["s_targets"]], dtype=float)
    else:
        s_lo = d / p - float(task.get("s_margin", 0.4))
        s_hi = 1 + d / p + float(task.get("s_margin", 0.4))
        n_s = int(task.get("n_s", 13))
        s_grid = np.linspace(s_lo, s_hi, n_s)

    r_min_fixed = float(task.get("r_min_fixed", 1e-2))
    r_max_grid  = [float(x) for x in task.get("r_max_grid", [10.0, 30.0, 80.0, 200.0])]

    r_max_fixed = float(task.get("r_max_fixed", 50.0))
    r_min_grid  = [float(x) for x in task.get("r_min_grid", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2])]

    rows = []
    for s in s_grid:
        for rmax in r_max_grid:
            T = ts_estimate(mu, nu, p=p, s=float(s), M=M, r_min=r_min_fixed, r_max=rmax, seed=seed)
            rows.append({"mode":"vary_rmax","d":d,"p":p,"s":float(s),"r_min":r_min_fixed,"r_max":float(rmax),"M":M,"n":n,"T":T})
        for rmin in r_min_grid:
            T = ts_estimate(mu, nu, p=p, s=float(s), M=M, r_min=rmin, r_max=r_max_fixed, seed=seed)
            rows.append({"mode":"vary_rmin","d":d,"p":p,"s":float(s),"r_min":float(rmin),"r_max":r_max_fixed,"M":M,"n":n,"T":T})

    write_json(out_dir/"task.json", task)
    write_csv(out_dir/"metrics.csv", rows)

    s_targets = [float(v) for v in s_grid]

    x = np.array(r_max_grid, float)
    ys, labels = [], []
    for s in s_targets:
        ys.append([r["T"] for r in rows if r["mode"]=="vary_rmax" and abs(r["s"]-s)<1e-12])
        labels.append(fr"$s={s:.1f}$")
    plot_lines(
        x, ys, labels,
        r"$r_{\max}$",
        rf"$\mathrm{{T}}_{{s,{int(p)}}}$ (truncated)",
        rf"Infinity cutoff sensitivity (varying $r_{{\max}}$; $d={d}$, $p={int(p)}$, fixed $r_{{\min}}={r_min_fixed:g}$)",
        out_dir / "plot_vary_rmax.png",
        legend_loc="center left",
        legend_bbox=(1.02, 0.5),
    )
    x = np.array(r_min_grid, float)
    ys, labels = [], []
    for s in s_targets:
        ys.append([r["T"] for r in rows if r["mode"]=="vary_rmin" and abs(r["s"]-s)<1e-12])
        labels.append(f"s={s:.1f}")
    plot_lines(
        x, ys, labels,
        r"$r_{\min}$",
        rf"$\mathrm{{T}}_{{s,{int(p)}}}$ (truncated)",
        rf"Origin cutoff sensitivity (varying $r_{{\min}}$; $d={d}$, $p={int(p)}$, fixed $r_{{\max}}={r_max_fixed:g}$)",
        out_dir / "plot_vary_rmin.png",
        legend_loc="center left",
        legend_bbox=(1.02, 0.5),
    )