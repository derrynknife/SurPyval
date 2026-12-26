import sys
from samples import sample
import numpy as np, surpyval as sp, time, warnings, importlib

T = importlib.import_module("surpyval.univariate.nonparametric.turnbull")
warnings.simplefilter("ignore")
o = T.prove
spent = [0]
mv = [0]


def pr(*a, **k):
    t = time.perf_counter()
    r = o(*a, **k)
    spent[0] += time.perf_counter() - t
    mv[0] += r.moved
    return r


T.prove = pr
for kind in sys.argv[1:] or ["", "c", "l", "lc", "lr", "lrc"]:
    for N in (10, 100, 1000, 5000):
        d = sample(np.random.default_rng(N), N, kind)
        spent[0] = 0
        mv[0] = 0
        r = 1 if N >= 1000 else 20
        t = time.perf_counter()
        for _ in range(r):
            m = sp.Turnbull.fit(**d, turnbull_estimator="Kaplan-Meier")
        t = time.perf_counter() - t
        print(
            f"{kind:4}{N:6} fit {1e3*(t-spent[0])/r:9.2f} ms  proof {1e3*spent[0]/r:8.2f}  {spent[0]/(t-spent[0]):.0%} moved {mv[0]/r:.0f} {m.maximum} {m.maximum_gap} {m.npmle} it {m.iters}",
            flush=True,
        )
