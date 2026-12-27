"""Small samples whose fit ended at a limit though a best answer exists: what
is said, and is there a better one? python level.py SEED SETS"""

import sys
import time
import warnings
from collections import Counter

import numpy as np
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    likelihood_at,
)
from surpyval.utils.no_maximum import quiet_maximum_warnings

np.seterr(all="ignore")
seed, sets = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
NAMES = [
    "Weibull",
    "Gompertz",
    "Gumbel",
    "LogNormal",
    "Normal",
    "Logistic",
    "LogLogistic",
    "GumbelLEV",
    "Gamma",
    "BetaGeometric",
    "ExpoWeibull",
    "Hypoexponential",
]
C = Counter()


def highest(d, data, m, windows):
    pos = [b[0] == 0 and b[1] is None for b in d.bounds]
    unit = [b[0] == 0 and b[1] == 1 for b in d.bounds]

    def back(u):
        return [
            np.exp(v) if p else 1 / (1 + np.exp(-v)) if q else v
            for v, p, q in zip(u, pos, unit)
        ]

    def f(u):
        p = back(u)
        v = (
            -likelihood_at(d, data, p)
            if windows
            else float(d._neg_ll_func(data, *p, 0, 0, 1))
        )
        return v if np.isfinite(v) else 1e10

    own = np.random.default_rng(1)
    p0 = np.asarray(m.params, float)
    best = (np.inf, None)
    ages = np.ravel(data.x)
    for i in range(8):
        u = [
            (
                np.log(p) + own.normal(0, 2.5)
                if a
                else (
                    np.log(p / (1 - p)) + own.normal(0, 2)
                    if q
                    else p + own.normal(0, 3 * np.std(ages) + 1)
                )
            )
            for p, a, q in zip(
                np.clip(p0, 1e-8, None) if any(pos) else p0, pos, unit
            )
        ]
        for _ in range(2):
            r = minimize(
                f,
                u,
                method="Nelder-Mead",
                options=dict(maxiter=1200, xatol=1e-8, fatol=1e-12),
            )
            u = r.x
        if r.fun < best[0]:
            best = (r.fun, back(r.x))
    return best, f


began = time.time()
for i in range(sets):
    if time.time() - began > 480:
        break
    n = int(rng.integers(3, 8))
    name = NAMES[i % len(NAMES)]
    d = getattr(sp, name)
    x = (
        np.round(rng.uniform(1, 30, n))
        if rng.random() < 0.6
        else np.round(rng.normal(28, 2, n))
    )
    x = np.maximum(x, 1)
    c = rng.choice([1, -1, 0], n, p=[0.45, 0.35, 0.2])
    cnt = rng.integers(1, 35, n)
    kw = {}
    if i % 4 == 0 and name not in ("BetaGeometric", "Hypoexponential"):
        kw["tl"] = np.where(
            rng.random(n) < 0.5,
            np.floor(x * rng.uniform(0, 0.9, n)),
            (
                0
                if name not in ("Normal", "Gumbel", "Logistic", "GumbelLEV")
                else -np.inf
            ),
        )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = time.time()
        try:
            m = d.fit(x, c=c, n=cnt, **kw)
        except Exception as e:  # noqa: BLE001
            C[type(e).__name__] += 1
            continue
        s = time.time() - s
    short = getattr(m, "_stopped_short", "")
    C[m.maximum, "exists", m.maximum_exists, short] += 1
    if m.maximum == "no finite maximum" and m.maximum_exists:
        print("DENIED", name, x, c, cnt, kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with quiet_maximum_warnings():
            q = d.fit(x, c=c, n=cnt, **kw)
        again = (
            q.maximum == "no finite maximum"
            and m.maximum != "no finite maximum"
        )
        if again:
            C["was no finite maximum, now", m.maximum, short] += 1
        if short or again:
            data = m.surv_data
            (best, at), f = highest(d, data, m, bool(kw))
            mine = (
                float(m.neg_ll())
                if not kw
                else -likelihood_at(d, data, m.params)
            )
            gain = mine - best
            C[
                "said",
                short or "a fit",
                (
                    "better by more than 1e-6"
                    if gain > 1e-6 * max(1, abs(best))
                    else "none better"
                ),
            ] += 1
            if gain > 1e-6 * max(1, abs(best)):
                print(
                    seed,
                    i,
                    name,
                    short or "fit",
                    m.maximum,
                    "x",
                    x.tolist(),
                    "c",
                    c.tolist(),
                    "n",
                    cnt.tolist(),
                    {k: v.tolist() for k, v in kw.items()},
                    np.round(m.params, 5),
                    mine,
                    "better",
                    round(gain, 7),
                    np.round(at, 5),
                    "seconds",
                    round(s, 1),
                )
                print("     ", [str(v.message)[:330] for v in w])
for k, v in sorted(C.items(), key=str):
    print(v, k)
