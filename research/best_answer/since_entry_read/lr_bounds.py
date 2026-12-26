"""Likelihood-ratio bounds of plain fits with late entry: python lr_bounds.py SETS OUT"""

import pickle, sys, warnings
import numpy as np
import surpyval as sp

rng = np.random.default_rng(91)
out = {}
np.seterr(all="ignore")
for i in range(int(sys.argv[1])):
    n = int(rng.integers(5, 15))
    x = 5 * rng.weibull(rng.choice([2.0, 6.0]), n)
    tl = np.where(rng.random(n) < 0.4, x * rng.uniform(0.2, 0.95, n), 0.0)
    c = rng.choice([0, 0, 0, 1], n)
    c[:3] = 0
    e = x.max() * rng.choice([1.05, 1.3, 2.0, 5.0])
    d = rng.choice([0.01, 1.0])
    x, tl, c = np.r_[x, e + d], np.r_[tl, e], np.r_[c, rng.choice([-1, 0])]
    for name in ("Gumbel", "Gompertz", "Weibull"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m = getattr(sp, name).fit(
                    x,
                    c=c,
                    tl=(
                        np.where(tl == 0, -np.inf, tl)
                        if name == "Gumbel"
                        else tl
                    ),
                )
                k = len(w)
                b = m.cb([np.median(x)], on="sf", method="likelihood-ratio")
                p = m.param_cb(
                    m.dist.param_names[1], method="likelihood-ratio"
                )
                out[i, name] = (
                    m.params,
                    m.neg_ll(),
                    m.maximum,
                    np.r_[np.ravel(b), np.ravel(p)],
                    k,
                    [str(q.message)[:90] for q in w],
                )
            except Exception as q:
                out[i, name] = f"{type(q).__name__}: {str(q)[:120]}"
pickle.dump(out, open(sys.argv[2], "wb"))
