"""What _baseline_exists says of the data, against the cover and a look far out."""
import sys, collections, time
import numpy as np
from surpyval.univariate.regression import _baseline_cover as C, _baseline_exists as X
from surpyval.univariate.regression._baseline_scan import best_of_all
from surpyval.univariate.regression._baseline_curves import _SIDES
np.seterr(all="ignore"); seed, reps = map(int, sys.argv[1:3])
def far(p, r):
    u = np.pi/(1+np.exp(-np.arange(-25, 25.01, .1))); extra = []
    # the law about each age, tighter and tighter
    for y in np.unique(p.y)[:3]:
        for v in (-4., -2, -1, -.5, 0, .5, 1, 2, 4): extra.append([v-r*y, r])
    t = np.r_[r*np.c_[np.cos(u), np.sin(u)], np.array(extra)]
    return p.profile(t)[0].max()
for i, (link, law) in enumerate(_SIDES):
    if sys.argv[3:] and link+law not in sys.argv[3:]: continue
    rng = np.random.default_rng([seed, i]); out = collections.Counter(); bad = []; T = []
    for _ in range(reps):
        n = int(rng.integers(3, 9)); q = int(rng.integers(1, 3))
        Z = np.where(rng.random(q) < .5, rng.integers(0, 2, (n, q)), rng.integers(1, 6, (n, q))/rng.choice([1., 4.])).astype(float)
        y = rng.integers(1, 7, n).astype(float); k = rng.choice([0, 0, 0, 1, 2], n); k[0] = 0
        if len(set(y)) < 2: continue
        p = C.Problem(link, law, y, Z, k, np.ones(n)); a = time.perf_counter(); say = X.data_say(p, law).exists; T.append(time.perf_counter()-a)
        peak = best_of_all(p); top = peak[2] if peak else -np.inf
        f = [far(p, r) for r in (1e2, 1e4, 1e6)]
        if say is True and max(f) > top-1e-3 and f[2] > f[0]-1: bad.append((y.tolist(), Z.tolist(), k.tolist(), top, f))
        if say is False and not (f[2] > f[1]+.05): bad.append((y.tolist(), Z.tolist(), k.tolist(), top, f))
        rises = f[2] > f[1]+.05 and f[1] > f[0]+.05
        out[(say, "rises far out" if rises else "falls or level")] += 1
    print(link, law, dict(out), "%.1f ms" % (1e3*np.median(T)), "CONTRADICT" if bad else "", bad[:2], flush=True)
