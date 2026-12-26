import numpy as np, sys, itertools
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence

K = int(sys.argv[1])
seed = int(sys.argv[2])
rng = np.random.default_rng(seed)
import time

t0 = time.time()
best = None
tried = 0
kinds = [
    (lo, hi, wl, wh)
    for wl in range(K)
    for wh in range(wl, K)
    for lo in range(wl, wh + 1)
    for hi in range(lo, wh + 1)
    if (lo, hi) != (wl, wh)
]
while time.time() - t0 < 40:
    m = rng.integers(3, 6)
    R = np.array([kinds[i] for i in rng.integers(0, len(kinds), m)])
    n = rng.integers(1, 8, m).astype(float)
    lo, hi, wl, wh = R.T
    if npmle_existence(lo, hi, wl, wh, n, K)[0] != "exists":
        continue
    a = np.arange(K)
    A = ((lo[:, None] <= a) & (a <= hi[:, None])).astype(float)
    W = ((wl[:, None] <= a) & (a <= wh[:, None])).astype(float)
    tried += 1
    P = np.vstack([np.full(K, 1.0), rng.dirichlet(np.full(K, 0.5), 9) + 1e-9])
    # EM with ghosts, vectorised over starts
    for it in range(1500):
        s = P @ A.T
        w = P @ W.T
        num = (n / s) @ A
        g = n / w
        d = P * (num + g.sum(1)[:, None] - g @ W)
        P = d / d.sum(1)[:, None]
        P = np.maximum(P, 1e-300)
    s = P @ A.T
    w = P @ W.T
    L = np.log(s / w) @ n
    D = (n / s) @ A - (n / w) @ W
    ok = (np.abs(D * P).max(1) < 1e-6) & (D.max(1) < 1e-3) & (w.min(1) > 1e-3)
    if ok.sum() < 2 or not ok[0]:
        continue
    L0 = L[0]
    L = L[ok]
    P = P[ok]
    if L0 > L.max() - 1e-2:
        continue
    i, j = L.argmax(), L.argmin()
    if L[i] - L[j] > 1e-2 and (best is None or (m, K, n.sum()) < best):
        best = (m, K, n.sum())
        print(
            m,
            n.sum(),
            R.tolist(),
            n.tolist(),
            L[i],
            L[j],
            P[i].round(4),
            P[j].round(4),
            flush=True,
        )
print("tried", tried)
