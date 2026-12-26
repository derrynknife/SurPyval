"""Fits on this branch or dev: python devold.py OUT (PYTHONPATH says which)."""

import sys, json, warnings, time
import numpy as np
import surpyval as sp
from surpyval import Weibull, LogNormal, Exponential
import surpyval.multivariate as M

warnings.simplefilter("ignore")
np.seterr(all="ignore")
out = []
rng = np.random.default_rng([9001, 3])
t0 = time.time()
for it in range(150):
    name = [
        "Clayton",
        "Gumbel",
        "Joe",
        "Frank",
        "AMH",
        "Gaussian",
        "StudentT",
    ][it % 7]
    n = int(rng.choice([4, 8, 20, 60]))
    z = rng.standard_normal((n, 2))
    r = rng.uniform(-0.9, 0.95)
    z[:, 1] = r * z[:, 0] + np.sqrt(1 - r * r) * z[:, 1]
    x = np.exp(z * 0.5) * 10
    mode = rng.integers(3)
    if mode == 1:
        x = np.maximum(np.round(x / 3) * 3, 1)
    c = (rng.random((n, 2)) < rng.choice([0, 0.3, 0.6])).astype(int)
    how = ["IFM", "IFM", "MLE"][rng.integers(3)] if n > 4 else "IFM"
    f = getattr(M, name)
    t = time.time()
    try:
        m = f.fit(x, c=c, margins=[Weibull, LogNormal], how=how)
        ll = -float(m.neg_ll())
        out.append(
            [
                it,
                name,
                n,
                how,
                "ok",
                ll,
                m.maximum,
                np.ravel(m.params).tolist(),
                time.time() - t,
            ]
        )
    except Exception as e:
        out.append(
            [
                it,
                name,
                n,
                how,
                type(e).__name__,
                str(e)[:90],
                None,
                None,
                time.time() - t,
            ]
        )
json.dump(out, open(sys.argv[1], "w"))
print(len(out), time.time() - t0)
