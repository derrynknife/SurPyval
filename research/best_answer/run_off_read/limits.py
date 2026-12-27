"""Truncated regressions that are held to a limit of their baseline: is there
a member above that limit? python limits.py SEED SETS OUT"""

import pickle
import sys
import warnings

import numpy as np
from scipy.optimize import minimize

import surpyval as sp
import surpyval.univariate.regression._fit_skeleton as FS

seed, sets = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
seen = []
if hasattr(FS, "held_to_a_limit"):
    plain = FS.held_to_a_limit

    def kept(verdict, data, fitter, fixed, *more, **kw):
        out = plain(verdict, data, fitter, fixed, *more, **kw)
        if out.maximum != verdict.maximum:
            lim = FS.best_limit(fitter.dist, data)
            seen.append(
                (data, fitter, lim, verdict.maximum, float(verdict.res.fun))
            )
        return out

    FS.held_to_a_limit = kept
KINDS = [
    "WeibullPH",
    "WeibullAFT",
    "AFT:LogLogistic",
    "PO:LogLogistic",
    "AFT:LogNormal",
    "PH:Gumbel",
    "PO:Weibull",
    "PH:LogNormal",
    "AFT:Normal",
    "PH:Logistic",
]
out = {}


def highest(data, fitter, start):
    """The best value of many searches, in logs of the positive ones."""
    own = np.random.default_rng(1)
    pos = [b[0] == 0 for b in fitter.dist.bounds]
    k, q = len(pos), data.Z.shape[1]
    f = lambda u: fitter.neg_ll(
        data, *[np.exp(v) if i < k and pos[i] else v for i, v in enumerate(u)]
    )  # noqa: E731

    def g(u):
        with np.errstate(all="ignore"):
            v = float(f(u))
        return v if np.isfinite(v) else 1e10

    best = (np.inf, None)
    xs = np.asarray(data.x, float).ravel()
    mid = np.median(xs)
    for i in range(24):
        b = own.normal(0, 1.5, q) / max(1e-9, data.Z.std())
        u = []
        for j in range(k):
            u.append(
                np.log(mid if j == 0 else 2.0) + own.normal(0, 1.2)
                if pos[j]
                else (mid if j == 0 else 0) + own.normal(0, xs.std() + 0.1)
            )
        r = minimize(
            g,
            np.r_[u, b],
            method="Nelder-Mead",
            options={
                "maxiter": 1500,
                "xatol": 1e-7,
                "fatol": 1e-9,
                "adaptive": True,
            },
        )
        if r.fun < best[0]:
            best = (float(r.fun), r.x)
    return best


for i in range(sets):
    n = int(rng.integers(4, 11))
    z = rng.integers(0, 2, n) * 1.0 if i % 2 else rng.normal(size=n).round(1)
    if np.ptp(z) == 0:
        z[0] += 1
    mode = i % 5
    x = np.round(
        rng.uniform(1, 11, n) if mode < 3 else 8 * rng.weibull(2, n) + 0.5, 1
    )
    tl = np.full(n, -np.inf)
    tr = np.full(n, np.inf)
    if mode in (0, 1, 3):
        tr = np.ceil(x + rng.choice([0.1, 2.0]) * rng.random(n)) + (
            0 if mode else 1
        )
    if mode in (2, 4):
        tl = np.floor(x * rng.uniform(0.3, 0.95, n))
    if mode == 1:
        tl = np.where(rng.random(n) < 0.6, np.floor(x * 0.6), -np.inf)
    c = np.zeros(n, int)
    X = np.column_stack([x, x])
    if i % 3 == 0:
        c[0] = 2
        X[0, 1] = min(x[0] + 0.5, tr[0])
        if X[0, 1] <= x[0]:
            c[0], X[0, 1] = 0, x[0]
        if mode in (2, 4):
            c[1] = 1
        elif n > 5:
            c[1] = -1
    cnt = rng.integers(1, 4, n)
    kw = {}
    if i % 7 == 0:
        kw["w"] = rng.uniform(0.5, 2, n).round(2)
    for name in (KINDS[i % 10], KINDS[(i + 3) % 10], KINDS[(i + 6) % 10]):
        a, _, b = name.partition(":")
        f = getattr(sp, a)(getattr(sp, b)) if b else getattr(sp, a)
        seen.clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m = f.fit(X, Z=z[:, None], c=c, n=cnt, tl=tl, tr=tr, **kw)
                r = (np.asarray(m.params, float), float(m.neg_ll()), m.maximum)
            except Exception as e:  # noqa: BLE001
                r = (None, None, f"{type(e).__name__}: {str(e)[:80]}")
        extra = None
        if seen:
            d, ff, lim, was, fun = seen[0]
            extra = (lim, was, fun, highest(d, ff, r[0]))
        out[i, name] = (r, extra, [str(q.message)[:260] for q in w])
        pickle.dump(out, open(sys.argv[3], "wb"))
pickle.dump(out, open(sys.argv[3], "wb"))
