"""One-sided samples under a Gompertz (and others): 'no better than a limit'
against a search over the shape. python gompertz.py SEED SECONDS"""

import sys
import time
import warnings
from collections import Counter

import numpy as np
from scipy.optimize import minimize_scalar

import surpyval as sp

np.seterr(all="ignore")
rng = np.random.default_rng(int(sys.argv[1]))
C, began, shown = Counter(), time.time(), 0


def ll(x, c, n, a, b):
    H = b * x if abs(a) < 1e-12 else b * np.expm1(a * x) / a
    logh = np.log(b) + a * x
    return float(
        np.sum(
            n
            * np.where(
                c == 1, -H, np.where(c == 0, logh - H, np.log(-np.expm1(-H)))
            )
        )
    )


def best(x, c, n):
    out = (-np.inf, 0, 0)
    for a in np.r_[
        -np.geomspace(1e-6, 50, 160), 0.0, np.geomspace(1e-6, 3, 120)
    ]:
        r = minimize_scalar(
            lambda q: -ll(x, c, n, a, np.exp(q)),
            bounds=(-60, 12),
            method="bounded",
            options=dict(xatol=1e-10),
        )
        g = [(-ll(x, c, n, a, np.exp(q)), q) for q in np.linspace(-40, 8, 60)]
        q0 = min(g)[1]
        r2 = minimize_scalar(
            lambda q: -ll(x, c, n, a, np.exp(q)),
            bounds=(q0 - 1, q0 + 1),
            method="bounded",
            options=dict(xatol=1e-11),
        )
        v = max((-r.fun, r.x), (-r2.fun, r2.x))
        if v[0] > out[0]:
            out = (v[0], a, float(np.exp(v[1])))
    return out


print(
    "hand check:",
    best(
        np.array([16.0, 2, 27, 20, 25, 3]),
        np.array([1, 1, 1, 1, 1, -1]),
        np.array([26, 31, 6, 7, 32, 13]),
    ),
)
while time.time() - began < float(sys.argv[2]):
    m_ = int(rng.integers(3, 7))
    x = np.round(rng.uniform(1, 30, m_))
    c = rng.choice([1, -1, 0], m_, p=[0.5, 0.45, 0.05])
    n = rng.integers(1, 35, m_)
    if not ((c == 1).any() and (c != 1).any()):
        continue
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = sp.Gompertz.fit(x, c=c, n=n)
        except ValueError:
            C["refused"] += 1
            continue
    short = getattr(m, "_stopped_short", "")
    C[m.maximum, m.maximum_exists, short] += 1
    if short:
        v, a, b = best(x, c, n)
        gain = v + float(m.neg_ll())
        C[
            short,
            (
                "better by more than 1e-3"
                if gain > 1e-3
                else "by 1e-6 to 1e-3" if gain > 1e-6 else "none better"
            ),
        ] += 1
        if gain > 1e-6 and shown < 4:
            shown += 1
            again = sp.Gompertz
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = sp.Gompertz.fit(x, c=c, n=n, init=[a, b])
            print(
                "x",
                x.tolist(),
                "c",
                c.tolist(),
                "n",
                n.tolist(),
                "fit",
                np.round(m.params, 4).tolist(),
                -m.neg_ll(),
                "better by",
                round(gain, 6),
                "at",
                round(a, 5),
                round(b, 6),
                "| started there:",
                np.round(r.params, 5).tolist(),
                -r.neg_ll(),
                r.maximum,
            )
for k, v in sorted(C.items(), key=str):
    print(v, k)
