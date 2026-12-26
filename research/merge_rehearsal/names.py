"""An unchanged class of the user's, with the name (of the class and of the law) of another
family of ours: what it is told has to be what the family it is built on is told.
"""

import sys, warnings, re, traceback
import numpy as np, surpyval as sp
from surpyval.utils.aliases import is_own

L = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
    "Exponential",
    "Rayleigh",
    "Gamma",
    "InverseGaussian",
    "BirnbaumSaunders",
    "Gompertz",
    "GeneralizedGamma",
    "ExpoWeibull",
    "GeneralizedF",
]
D = [
    "Poisson",
    "Geometric",
    "NegativeBinomial",
    "BetaGeometric",
    "DiscreteWeibull",
]
Z = np.array([0, 1, 0, 1, 1, 0, 1.0])


def fits(d):
    x = [4, 7, 9, 12, 15, 18, 21]
    c = [0, 0, 1, 0, 1, 0, 1]
    yield "censored", lambda: d.fit(x, c=c)
    yield "late", lambda: d.fit(x, c=c, tl=1)
    yield "late, ends", lambda: d.fit([4, 7, 9, 12, 15], tl=1, tr=40)
    yield "ranges", lambda: d.fit(xl=[1, 3, 5, 2], xr=[3, 5, 8, 6])
    yield "one look", lambda: d.fit([5, 5, 5, 5], c=[-1, -1, 1, 1])
    yield "looks", lambda: d.fit([3, 4, 8, 9], c=[1, -1, 1, -1])
    yield "lfp", lambda: d.fit(x + [40, 40], c=c + [1, 1], lfp=True)
    yield "MPS", lambda: d.fit([4, 7, 9, 12, 15], how="MPS")
    yield "promotion", lambda: sp.PromotionTime(d).fit(
        [2, 2.5, 3, 9, 9], c=[0, 0, 0, 1, 1]
    )
    yield "discretized", lambda: sp.Discretize(d).fit(x, c=c)
    for k in ("PH", "AFT", "PO", "AH"):
        yield k, lambda k=k: getattr(sp, k)(d).fit(x, Z=Z, c=c)


def told(make):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = make()
        except Exception as e:
            return ("refused", type(e).__name__, "")
        try:
            ex = m.maximum_exists
        except Exception as e:
            ex = type(e).__name__ + str(e)[:60]
        try:
            k = m.maximum_check()
            ch = (k.status, k.theorem, k.exists_theorem)
        except Exception as e:
            ch = type(e).__name__ + ": " + str(e)[:100]
        try:
            ll = round(float(m.neg_ll()), 6)
        except Exception:
            ll = None
        return (m.maximum, ex, ch, ll, len(w))


part, of = int(sys.argv[1]), int(sys.argv[2])
n = 0
from collections import Counter

bad = 0
for G, names in ((L, L), (D, D)):
    for i, f in enumerate(G):
        if i % of != part:
            continue
        base = getattr(sp, f)
        ref = {k: told(m) for k, m in fits(base)}
        others = [
            "Mine",
            names[(i + 1) % len(names)],
            names[(i + 5) % len(names)],
            (
                "Gompertz"
                if G is L and f != "Gompertz"
                else names[(i + 2) % len(names)]
            ),
        ]
        for g in others:
            cls = type(g + "_", (type(base),), {"__module__": "mine"})
            d = cls(g)
            for k, m in fits(d):
                n += 1
                t = told(m)
                a, b = ref[k], t
                if a != b:
                    bad += 1
                    print(
                        f"{f} called {g} | {k} | own={is_own(d)} | {a} -> {b}",
                        flush=True,
                    )
print("fits", n, "different", bad)
