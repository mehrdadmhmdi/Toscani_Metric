import time, numpy as np
from utils_ext.synthetic import Spec, sample
from utils_ext.toscani_mc import DiscreteMeasure, ts_estimate
from utils_ext.wasserstein_extra import wasserstein_1d_empirical, sliced_wasserstein
from utils_ext.common import ensure_dir, write_json, write_csv
from utils_ext.plots_extra import plot_lines

def run(out_dir: str, task: dict):
    out_dir = ensure_dir(out_dir)
    d = int(task.get("d", 2))
    p = float(task.get("p", 2))
    s = float(task.get("s", 1.5))
    seed = int(task.get("seed", 0))
    r_min = float(task.get("r_min", 1e-2))
    r_max = float(task.get("r_max", 50.0))
    n_proj = int(task.get("n_proj", 128))

    n_list = [int(x) for x in task.get("n_list", [500,1000,2000,4000,8000])]
    M_list = [int(x) for x in task.get("M_list", [512,1024,2048,4096,8192])]

    base_spec = Spec("gaussian", d=d, params={"mean":[0.0]*d, "cov_scale":1.0})
    shift_spec = Spec("gaussian", d=d, params={"mean":[0.8]+[0.0]*(d-1), "cov_scale":1.0})

    M0 = int(task.get("M0", 4096))
    time_T_n=[]; time_W_n=[]
    for n in n_list:
        X = sample(base_spec, n=n, seed=seed)
        Y = sample(shift_spec, n=n, seed=seed+1)
        mu = DiscreteMeasure.from_samples(X)
        nu = DiscreteMeasure.from_samples(Y)

        t0=time.time()
        _ = ts_estimate(mu, nu, p=p, s=s, M=M0, r_min=r_min, r_max=r_max, seed=seed)
        time_T_n.append((time.time()-t0))

        t0=time.time()
        if d==1:
            _ = wasserstein_1d_empirical(X[:,0], Y[:,0], p=p)
        else:
            _ = sliced_wasserstein(X, Y, p=p, n_proj=n_proj, seed=seed)
        time_W_n.append((time.time()-t0))

    n0 = int(task.get("n0", 4000))
    X = sample(base_spec, n=n0, seed=seed)
    Y = sample(shift_spec, n=n0, seed=seed+1)
    mu = DiscreteMeasure.from_samples(X)
    nu = DiscreteMeasure.from_samples(Y)

    time_T_M=[]
    for M in M_list:
        t0=time.time()
        _ = ts_estimate(mu, nu, p=p, s=s, M=M, r_min=r_min, r_max=r_max, seed=seed)
        time_T_M.append((time.time()-t0))

    rows=[]
    for n, tT, tW in zip(n_list, time_T_n, time_W_n):
        rows.append({"mode":"vary_n","d":d,"p":p,"s":s,"n":n,"M":M0,"time_T":float(tT),"time_W":float(tW)})
    for M, tT in zip(M_list, time_T_M):
        rows.append({"mode":"vary_M","d":d,"p":p,"s":s,"n":n0,"M":M,"time_T":float(tT)})

    write_json(out_dir/"task.json", task)
    write_csv(out_dir/"metrics.csv", rows)

    plot_lines(np.array(n_list), [time_T_n, time_W_n], ["Toscani (MC)", "W baseline"],
               fr"$n$ (samples)", "seconds", fr"Runtime vs $\quad n \ $ for $(d={d},p={p},s={s}, M={M0})$",
               out_dir/"plot_runtime_vs_n.png", xscale="log", yscale="log")

    plot_lines(np.array(M_list), [time_T_M], ["Toscani (MC)"],
               fr"$M$ (frequencies)", "seconds", fr"Runtime vs $\quad M \ for $(d={d},p={p},s={s}, n={n0})$",
               out_dir/"plot_runtime_vs_M.png", xscale="log", yscale="log")
