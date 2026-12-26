"""What the unseen breaks need: a test that sees each."""
import numpy as np, sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "../mut/surpyval/tests/univariate/nonparametric")
from surpyval.univariate.nonparametric import _npmle_proof as proof
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence
from surpyval.univariate.nonparametric._window_ceiling import Windows, window_ceiling
from test_window_ceiling import _block
rng = np.random.default_rng(int(sys.argv[1])); from collections import Counter
C = Counter()
for _ in range(60):
    rows = _block(rng); pr = Windows(rows)
    p = pr.settled(pr.climb(np.ones(pr.K), 20000)); fl = pr.value(p)
    # least masses: any masses as likely as a floor obey them
    for back in (0.01, 1.0):
        sm = pr.smallest(fl - back)
        for _ in range(100):
            q = p + rng.random() ** 2 * (rng.dirichlet(np.full(pr.K, .5)) - p)
            if pr.value(q) >= fl - back and np.any(pr.V @ q < sm - 1e-12): C["smallest wrong"] += 1
    # few boxes: no ceiling below other peaks, none claimed with boxes open
    a = window_ceiling(rows, np.ones(pr.K) / pr.K, 1)
    b = window_ceiling(rows, np.ones(pr.K) / pr.K, 120)
    C["1 box top"] += a.top is not None; C["120 top"] += b.top is not None
    k = npmle_existence(*rows)[0]; C[k + (" exists" if b.exists else " -")] += 1
    if k == "does not exist" and (a.exists or b.exists): C["EXISTS WRONG"] += 1
print(dict(C))
