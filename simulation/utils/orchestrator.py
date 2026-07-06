# orchestrator.py
import numpy as np
from .pairing import prepare_pairs, prepare_all_pairs
from .evaluation import cache_baseline, compute_toscani_grid
from .calibration_eval import affine_fit, calibrate_T_to_W, rmse_after_affine, spearman_corr, auc_same_vs_diff
from .viz import plot_scatter_with_fit, plot_bland_altman, plot_roc, plot_within_cross_box, distance_heatmap, mds_from_distance

class toscani_plot:
    """
    Thin wrapper around the functional modules for convenience in notebooks.
    Pass in {class_name: [np.ndarray]} preloaded from anywhere.
    """
    def __init__(self, data_dict, *, baseline='sliced', p=2, reg=1e-2, seed=0):
        self.data = data_dict
        self.baseline = baseline
        self.p = p
        self.reg = reg
        self.seed = seed
        self.pairs = []
        self.y_same = None
        self.W = None
        self.T_by_s = {}

    def prepare_pairs(self, **kw):
        self.pairs, self.y_same = prepare_pairs(self.data, **kw)
        return self.pairs, self.y_same

    def prepare_all_pairs(self):
        self.pairs, self.y_same = prepare_all_pairs(self.data)
        return self.pairs, self.y_same

    def cache_baseline(self, **kw):
        self.W = cache_baseline(self.pairs, self.data, baseline=self.baseline, p=self.p, reg=self.reg, seed=self.seed, **kw)
        return self.W

    def compute_toscani(self, s_list, **kw):
        out = compute_toscani_grid(self.pairs, self.data, s_list, p=self.p, **kw)
        self.T_by_s.update(out)
        return out
