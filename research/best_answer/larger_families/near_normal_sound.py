import sys, warnings
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import surpyval as sp
from surpyval.univariate.parametric import _generalized_gamma_maximum as G
import near_normal_q as N

seed0, count = int(sys.argv[1]), int(sys.argv[2])
worst = -np.inf; verified = pkg = seen = 0
for s in range(seed0, seed0 + count):
    rng = np.random.default_rng([777, s])
    n = int(rng.choice([20, 100, 1000, 5000]))
    law = s % 3
    x = [rng.weibull(rng.uniform(0.7, 4), n) * 100,
         np.exp(rng.normal(4, rng.uniform(0.2, 1.5), n)),
         np.abs(100 + 20 * rng.normal(size=n)) + 1][law]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = sp.GeneralizedGamma.fit(x)
        except Exception:
            continue
    seen += 1
    pkg += m.maximum == "verified"
    r = N.verify(x, tuple(m.params))
    if r is None:
        continue
    verified += 1
    gap = r[0]
    least = x.min(); logs = np.log1p((x - least) / least); w = np.full(n, 1 / n)
    y = logs - np.sum(w * logs); spread = np.sqrt(np.sum(w * y * y)); y = y / spread
    fit, err = G._fit_value(logs, w, least, spread, tuple(m.params))
    best = -np.inf
    for v in (y, -y):
        p = lambda b: float(np.log(b) + G._H_above(G._D(v, w, np.array([b])))[0])
        grid = np.geomspace(1e-7, 60 / max(v.max(), 1e-9), 600)
        vals = [p(b) for b in grid]
        i = int(np.argmax(vals))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        r2 = minimize_scalar(lambda b: -p(b), bounds=(lo, hi), method="bounded", options={"xatol": 1e-15})
        best = max(best, -r2.fun, max(vals))
    best = max(best, -0.5 * np.log(2 * np.pi) - 0.5)
    excess = (best - fit) * n - gap
    worst = max(worst, excess)
    if excess > 1e-9:
        print("ABOVE", s, n, law, excess, m.params, flush=True)
print(f"seen {seen}: package verified {pkg}, in Q verified {verified}; worst (profile - fit) n - gap = {worst:.3g}")
