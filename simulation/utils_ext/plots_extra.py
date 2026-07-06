import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from .common import ensure_dir
import matplotlib.ticker as mticker

# --- Global style  ---
UIUC_ORANGE = "#FF5F05"
UIUC_BLUE   = "#13294B"
UIUC_PALETTE = [UIUC_BLUE, UIUC_ORANGE]
UIUC_LINESTYLES = ["-", "--", ":", "-."]

plt.rcParams["font.family"] = "Nimbus Roman"
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["axes.unicode_minus"] = True

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 11


def savefig(fig, path, dpi=300):
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _style_ax(ax):
    ax.grid(True, which="both", ls="--", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _pick_style(k: int):
    return UIUC_PALETTE[k % len(UIUC_PALETTE)], UIUC_LINESTYLES[k % len(UIUC_LINESTYLES)]


def _maybe_label_all_log_xticks(ax, x, rotate=0, ha="center", max_labels=10):
    """
    For log-x plots: if x has only a few distinct values (<= max_labels),
    label all of them explicitly. Otherwise keep default log tick behavior.
    """
    x = np.asarray(x, float)
    x = np.unique(x)
    if len(x) <= max_labels:
        ax.set_xticks(x)
        sf = mticker.ScalarFormatter()
        sf.set_scientific(False)
        ax.xaxis.set_major_formatter(sf)
        for lab in ax.get_xticklabels():
            lab.set_rotation(rotate)
            lab.set_ha(ha)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def plot_lines(x, ys, labels, xlabel, ylabel, title, out_path,xscale="log", yscale="log",
               legend_loc="best", legend_bbox=None, legend_ncol=1):
    x = np.asarray(x, float)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    _style_ax(ax)

    for k, y in enumerate(ys):
        c, ls = _pick_style(k)
        ax.plot(x, y, color=c, ls=ls, lw=2.2, marker="o", ms=3.5, alpha=0.90, label=labels[k])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if xscale:
        ax.set_xscale(xscale)
        if xscale == "log":
            _maybe_label_all_log_xticks(ax, x, rotate=0, ha="center", max_labels=10)

    if yscale:
        ax.set_yscale(yscale)

    ax.legend(
        frameon=False,
        loc=legend_loc,
        bbox_to_anchor=legend_bbox,
        ncol=legend_ncol
    )
    savefig(fig, out_path)


def plot_loglog_scatter(x, y, xlabel, ylabel, title, out_path, fit=True):
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    _style_ax(ax)

    ax.scatter(x, y, s=18, alpha=0.65, color=UIUC_ORANGE, edgecolor="none")
    ax.set_xscale("log")
    ax.set_yscale("log")

    # If x is short (e.g., lambda grid), label all x values; otherwise avoid clutter.
    _maybe_label_all_log_xticks(ax, x, rotate=0, ha="center", max_labels=10)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if fit:
        lx, ly = np.log(x), np.log(y)
        A = np.vstack([lx, np.ones_like(lx)]).T
        slope, intercept = np.linalg.lstsq(A, ly, rcond=None)[0]

        xs = np.geomspace(x.min(), x.max(), 80)
        ys = np.exp(intercept) * (xs ** slope)
        ax.plot(xs, ys, lw=2.4, color=UIUC_BLUE)

        ax.text(0.05, 0.95, fr"slope$={slope:.3f}$",
                transform=ax.transAxes, va="top", color=UIUC_BLUE)

    savefig(fig, out_path)


def plot_scatter_linear(x, y, xlabel, ylabel, title, out_path, fit=True):
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    _style_ax(ax)

    ax.scatter(x, y, s=18, alpha=0.65, color=UIUC_BLUE, edgecolor="none")

    if fit:
        A = np.vstack([x, np.ones_like(x)]).T
        slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
        xs = np.linspace(x.min(), x.max(), 200)
        ys = slope * xs + intercept
        ax.plot(xs, ys, lw=2.4, color=UIUC_ORANGE)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    savefig(fig, out_path)


def plot_ratio(x, ratio, xlabel, ylabel, title, out_path, xscale="log"):
    x = np.asarray(x, float)
    ratio = np.asarray(ratio, float)

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    _style_ax(ax)

    ax.scatter(x, ratio, s=18, alpha=0.65, color=UIUC_ORANGE, edgecolor="none")

    if xscale:
        ax.set_xscale(xscale)
        if xscale == "log":
            _maybe_label_all_log_xticks(ax, x, rotate=0, ha="center", max_labels=10)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    savefig(fig, out_path)