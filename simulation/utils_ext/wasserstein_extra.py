import numpy as np

def wasserstein_1d_empirical(x, y, p=1):
    x = np.sort(np.asarray(x, float).ravel())
    y = np.sort(np.asarray(y, float).ravel())
    n=len(x); m=len(y)
    if n==0 or m==0:
        raise ValueError("Empty sample.")
    if n==m:
        return float((np.mean(np.abs(x-y)**p))**(1.0/p))
    k=max(n,m)
    qs=(np.arange(k)+0.5)/k
    xq=np.interp(qs, (np.arange(n)+0.5)/n, x)
    yq=np.interp(qs, (np.arange(m)+0.5)/m, y)
    return float((np.mean(np.abs(xq-yq)**p))**(1.0/p))

def sliced_wasserstein(X, Y, p=2, n_proj=64, seed=0):
    X=np.asarray(X, float); Y=np.asarray(Y, float)
    d=X.shape[1]
    rng=np.random.default_rng(seed)
    dirs=rng.normal(size=(n_proj,d))
    dirs/=np.linalg.norm(dirs, axis=1, keepdims=True)+1e-12
    vals=[]
    for v in dirs:
        xp=X@v; yp=Y@v
        vals.append(wasserstein_1d_empirical(xp, yp, p=p)**p)
    return float((np.mean(vals))**(1.0/p))
