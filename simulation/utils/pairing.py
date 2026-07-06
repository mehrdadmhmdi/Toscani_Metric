# pairing.py
import random
import numpy as np
from itertools import combinations

def prepare_pairs(data_dict: dict, *, n_within_pick: int = 6, max_within_pairs: int = 15, max_cross_pairs: int = 45, seed: int = 0):
    """
    Build labeled pairs from {class_name: [arrays]}.
    Params:
        - n_within_pick: images to pick per class
        - max_within_pairs: Max total within-class pairs
        - max_cross_pairs: Max total cross-class pairs
    Returns:
        pairs [(cA,i,cB,j)], y_same (1=within-class, 0=cross-class).
    """
    rng = random.Random(seed)
    classes = [k for k, v in data_dict.items() if len(v) >= 2]
    pairs_same, pairs_diff = [], []

    for c in classes:
        idx = list(range(len(data_dict[c]))); rng.shuffle(idx)
        for i, j in combinations(idx[:n_within_pick], 2):
            pairs_same.append((c, i, c, j))
            if len(pairs_same) >= max_within_pairs * len(classes):
                break

    cls_subset = classes[: min(len(classes), 10)]
    for ca, cb in combinations(cls_subset, 2):
        i = rng.randrange(len(data_dict[ca]))
        j = rng.randrange(len(data_dict[cb]))
        pairs_diff.append((ca, i, cb, j))
        if len(pairs_diff) >= max_cross_pairs:
            break

    pairs = pairs_same + pairs_diff
    y_same = np.r_[np.ones(len(pairs_same)), np.zeros(len(pairs_diff))].astype(int)
    return pairs, y_same
 ##-----------------------------------
def prepare_all_pairs(data_dict):
    pairs_same, pairs_diff = [], []
    classes = list(data_dict.keys())

    # All within-class pairs
    for c in classes:
        n = len(data_dict[c])
        pairs_same.extend((c, i, c, j) for i, j in combinations(range(n), 2))

    # All cross-class pairs
    for ca, cb in combinations(classes, 2):
        na, nb = len(data_dict[ca]), len(data_dict[cb])
        pairs_diff.extend((ca, i, cb, j) for i in range(na) for j in range(nb))

    # Combine
    pairs = pairs_same + pairs_diff
    y_same = np.r_[np.ones(len(pairs_same)), np.zeros(len(pairs_diff))].astype(int)
    return pairs, y_same
###----------------------------
def build_idx_map(data_dict: dict):
    """
    Deterministic map (class, local_idx) -> global_idx for triplet_accuracy.
    Uses sorted class names for reproducibility.
    """
    idx_map = {}
    k = 0
    for c in sorted(data_dict.keys()):
        for i in range(len(data_dict[c])):
            idx_map[(c, i)] = k
            k += 1
    return idx_map

