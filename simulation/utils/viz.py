# viz.py
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.manifold import MDS

from .calibration_eval import affine_fit, calibrate_T_to_W
# scikit-learn MDS supports dissimilarity='precomputed'. :contentReference[oaicite:2]{index=2}

import matplotlib.font_manager as fm
desired_font = 'Nimbus Roman'

if desired_font not in [f.name for f in fm.fontManager.ttflist]:
    print(f"Warning: Font '{desired_font}' not found. Falling back to default.")
else:
    plt.rcParams['font.family'] = desired_font

def plot_scatter_with_fit(W, T, *, ax=None, title=None, xlabel=r"$W_p$", ylabel=r"$T_{s,p}$"):
    import matplotlib.pyplot as plt
    alpha, beta, yhat, rmse, r2 = affine_fit(W, T)
    rho  = spearmanr(W, T).correlation
    if ax is None:
        ax = plt.gca()
    ax.scatter(W, T, s=18, alpha=0.7, color='#13294B', edgecolor='none')
    xs = np.linspace(np.min(W), np.max(W), 100)
    ax.plot(xs, alpha * xs + beta, lw=2, color='#FF5F05')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title or fr"$R^2$={r2:.3f}, rho={rho:.3f}, RMSE={rmse:.3e}")
    return dict(alpha=alpha, beta=beta, rmse=rmse, r2=r2, spearman=rho)

def plot_bland_altman(W, T, *, ax=None, title=None):
    import matplotlib.pyplot as plt
    Tcal, alpha, beta = calibrate_T_to_W(T, W)
    diff = Tcal - W
    mean = 0.5 * (Tcal + W)
    m, sd = float(np.mean(diff)), float(np.std(diff, ddof=1))
    lo, hi = m - 1.96 * sd, m + 1.96 * sd
    ax = ax or plt.gca()
    ax.scatter(mean, diff, s=18, alpha=0.7,color='#FF5F05', edgecolor='none')
    ax.axhline(m,color='#13294B', lw=2); ax.axhline(lo, color='#13294B', ls='--'); ax.axhline(hi,color='#13294B', ls='--')
    ax.set_xlabel("Mean (W, T_calibrated)")
    ax.set_ylabel("Diff (T_calibrated − W)")
    ax.set_title(title or f"Bias={m:.2e}, LoA=({lo:.2e},{hi:.2e})")
    return dict(bias=m, loa=(lo, hi), alpha=alpha, beta=beta)

def plot_roc(metrics_dict, y_same, *, ax=None, title=None):
    from sklearn.metrics import roc_auc_score, roc_curve
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca()
    aucs = {}
    W_color = "#13294B"  # dark blue for any W_p
    Toscani_color = "#FF5F05"  # orange for Toscani

    for label, d in metrics_dict.items():
        d = np.asarray(d)
        fpr, tpr, _ = roc_curve(y_same, -d)  # smaller⇒same
        aucs[label] = float(roc_auc_score(y_same, -d))
        lab = label.lower()
        if ("toscani" in lab) or ("t_{" in lab) or ("t_{s" in lab):
            color = Toscani_color
        elif ("w" in lab) or ("w_{" in lab):
            color = W_color
        else:
            color = W_color

        ax.plot(fpr, tpr, label=f"{label} (AUC={aucs[label]:.3f})", color=color)
    ax.plot([0, 1], [0, 1], color=W_color, ls="--", lw=1)
    ax.set_xlabel("FPR", fontsize=12)
    ax.set_ylabel("TPR", fontsize=12)
    ax.set_title(title or "ROC: same vs different", fontsize=12)
    ax.legend(loc="lower right", fontsize=12)
    return aucs

def plot_within_cross_box(dist_dict, y_same, *, ax=None, title=None):
    if ax is None:
        ax = plt.gca()
    pos = 1; labels = []
    for label, d in dist_dict.items():
        d = np.asarray(d)
        ax.boxplot([d[y_same == 1], d[y_same == 0]], positions=[pos, pos + 0.8], widths=0.6, labels=['within', 'cross'])
        labels.append(label); pos += 2.0
    ax.set_title(title or "Within vs Cross")
    ax.set_xticks([1.4 + 2 * i for i in range(len(labels))])
    ax.set_xticklabels(labels, rotation=0)
    return True

def distance_heatmap(D, labels, *, ax=None, title=None, cmap='viridis'):
    if ax is None:
        ax = plt.gca()
    im = ax.imshow(np.asarray(D), cmap=cmap)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title or "Distance heatmap")
    if labels is not None:
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=12)
        ax.set_yticklabels(labels, fontsize=12)
    return im

def mds_from_distance(D, labels=None, *, ax=None, title=None, random_state=0):
    emb = MDS(n_components=2, dissimilarity='precomputed', random_state=random_state).fit_transform(np.asarray(D))
    if ax is None:
        ax = plt.gca()
    if labels is None:
        ax.scatter(emb[:,0], emb[:,1], s=35, alpha=0.8)
    else:
        labs = np.asarray(labels); uniq = sorted(set(labs))
        for c in uniq:
            m = (labs == c)
            ax.scatter(emb[m,0], emb[m,1], s=35, alpha=0.8, label=c)
        ax.legend(ncol=2, fontsize=12)
    ax.set_title(title or "MDS (precomputed)")
    return emb

def save_dotmark_montage(data_dict, out_path, *, n_cols=10, seed=0, cmap="gray"):
    """
    Save a DOTmark-style montage:
      rows = classes, cols = example images.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    rng = np.random.default_rng(seed)
    classes = sorted([k for k, v in data_dict.items() if len(v) > 0])
    if len(classes) == 0:
        return

    n_rows = len(classes)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(1.2*n_cols, 0.8*n_rows))
    if n_rows == 1:
        axs = np.array([axs])

    for r, c_name in enumerate(classes):
        imgs = data_dict[c_name]
        idx = np.arange(len(imgs))
        if len(idx) >= n_cols:
            pick = rng.choice(idx, size=n_cols, replace=False)
        else:
            pick = np.pad(idx, (0, n_cols - len(idx)), mode="wrap")

        for c in range(n_cols):
            ax = axs[r, c]
            ax.imshow(imgs[int(pick[c])], cmap=cmap)
            ax.axis("off")
            if c == 0:
                ax.set_title(c_name, fontsize=9, loc="left", pad=2)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
