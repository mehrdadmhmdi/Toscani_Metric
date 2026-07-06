import numpy as np

def pearson_corr(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x - x.mean(); y = y - y.mean()
    denom = np.sqrt((x*x).sum()) * np.sqrt((y*y).sum())
    return float((x*y).sum()/denom) if denom>0 else np.nan

def _rankdata(a):
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(a)+1, dtype=float)
    sorted_a = a[order]
    i=0
    while i < len(a):
        j=i
        while j+1 < len(a) and sorted_a[j+1]==sorted_a[i]:
            j+=1
        if j>i:
            avg = (i+1 + j+1)/2.0
            ranks[order[i:j+1]] = avg
        i = j+1
    return ranks

def spearman_corr(x, y):
    rx = _rankdata(x); ry = _rankdata(y)
    return pearson_corr(rx, ry)

def loglog_fit(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    lx = np.log(x); ly = np.log(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    slope = float(coef[0]); intercept=float(coef[1])
    resid = ly - (slope*lx + intercept)
    rmse = float(np.sqrt(np.mean(resid**2)))
    return slope, intercept, rmse
