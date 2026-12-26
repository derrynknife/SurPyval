"""The Bayesian likelihoods against own formulas in many digits: random
points, a unit with a window far out, with offset, limited share and zeros."""

import sys
import warnings
from collections import Counter

import mpmath as mp
import numpy as np
from autograd import value_and_grad

import surpyval as sp
from surpyval.bayes import LogLikelihood
from surpyval.bayes._lean import LeanLikelihood

warnings.simplefilter("ignore")
np.seterr(all="ignore")
mp.mp.dps = 60
INF = np.inf


def H(name, x, a, b):
    x, a, b = mp.mpf(x), mp.mpf(a), mp.mpf(b)
    if name == "Gumbel":
        return mp.exp((x - a) / b)
    if x <= 0:
        return mp.mpf(0)
    if name == "Weibull":
        return (x / a) ** b
    if name == "Gompertz":
        return b / a * mp.expm1(a * x)


def logh(name, x, a, b):
    x, a, b = mp.mpf(x), mp.mpf(a), mp.mpf(b)
    if name == "Gumbel":
        return (x - a) / b - mp.log(b)
    if name == "Weibull":
        return mp.log(b / x) + b * mp.log(x / a)
    return mp.log(b) + a * x


def ref(name, rows, a, b, g, p, f0):
    """Every row given its own window, the share in units alive at entry."""
    tot = mp.mpf(0)
    for lo, hi, c, tl, tr in rows:
        base = H(name, tl - g, a, b) if tl > -INF else mp.mpf(0)
        q = p - f0

        def S(x):  # exp(base) * (S(x)): survivors relative to entry
            if x == INF:
                return mp.mpf(0)
            if x == -INF:
                return mp.exp(base)
            return mp.exp(base - H(name, x - g, a, b))

        m = lambda l, h: (f0 if l <= 0 and h >= 0 and f0 else 0)
        E = mp.exp(base) if base < 10**7 else None

        def chance(l, h):
            """relative to exp(-base)"""
            s = q * (S(l) - S(h))
            if h == INF and p < 1:
                s += (1 - p) * E if E is not None else mp.inf
            if f0 and m(l, h):
                s += f0 * E
            return s

        win = chance(tl, tr)
        if c == 0:
            num = q * mp.exp(
                logh(name, lo - g, a, b) + base - H(name, lo - g, a, b)
            )
        elif c == 1:
            num = chance(lo, tr)
        elif c == -1:
            num = chance(tl, lo)
        else:
            num = chance(lo, hi)
        if win == mp.inf or num == 0:
            return None
        tot += mp.log(num / win)
    return float(tot)


ORD = [
    (3.0, 3.0, 0, -INF, INF),
    (5.0, 5.0, 1, -INF, INF),
    (4.0, 4.0, 0, 1.0, INF),
    (2.0, 4.5, 2, -INF, INF),
    (3.5, 3.5, -1, -INF, 9.0),
]
FAR = {
    "left": (24.5, 24.5, -1, 24.0, INF),
    "exact": (24.01, 24.01, 0, 24.0, INF),
    "right": (24.01, 24.01, 1, 24.0, INF),
    "both,left": (24.5, 24.5, -1, 24.0, 26.0),
    "both,exact": (24.01, 24.01, 0, 24.0, 26.0),
    "both,right": (24.01, 24.01, 1, 24.0, 26.0),
    "both,between": (24.01, 24.3, 2, 24.0, 26.0),
}
rng = np.random.default_rng(301)
C = Counter()
worst = {}
for name in ("Gumbel", "Weibull", "Gompertz"):
    for far, row in FAR.items():
        rows = [*ORD, row]
        xl, xr, c, tl, tr = (np.array(v) for v in zip(*rows))
        d = sp.SurpyvalData(
            np.column_stack([xl, xr]), c, t=np.column_stack([tl, tr])
        )
        for kind in ("plain", "offset", "lfp", "zi"):
            if kind == "zi" and name == "Gumbel":
                continue
            for _ in range(25):
                a, b = {
                    "Gumbel": (
                        rng.uniform(3, 7),
                        np.exp(rng.uniform(-1.3, 1)),
                    ),
                    "Weibull": (
                        rng.uniform(3, 7),
                        np.exp(rng.uniform(0, 3.3)),
                    ),
                    "Gompertz": (
                        rng.uniform(0.1, 2.5),
                        np.exp(rng.uniform(-9, -2)),
                    ),
                }[name]
                g, p, f0 = 0.0, 1.0, 0.0
                P = [a, b]
                if kind == "offset":
                    g = rng.uniform(-1, 1)
                    P = [g, a, b]
                if kind == "lfp":
                    p = rng.uniform(0.3, 0.99)
                    P = [a, b, p]
                if kind == "zi":
                    f0 = rng.uniform(0.05, 0.4)
                    P = [a, b, f0]
                try:
                    want = ref(name, rows, a, b, g, p, f0)
                except (OverflowError, ValueError):
                    want = None
                if want is None or not np.isfinite(want):
                    C[kind, "no reference"] += 1
                    continue
                kw = {k: k == kind for k in ("offset", "lfp", "zi")}
                got = float(
                    LogLikelihood(getattr(sp, name), d, **kw)(np.array(P))
                )
                lean, grad = value_and_grad(
                    LeanLikelihood(getattr(sp, name), d, **kw)
                )(np.array(P))
                for w, v in (("grid", got), ("sampler", float(lean))):
                    off = abs(v - want) if np.isfinite(v) else np.inf
                    ok = off <= 1e-6 * max(1, abs(want))
                    C[
                        kind,
                        far if not ok else "",
                        w,
                        "right" if ok else "OFF",
                    ] += 1
                    if not ok:
                        worst.setdefault(
                            (kind, far, w),
                            (
                                name,
                                np.round(P, 4).tolist(),
                                "want",
                                want,
                                "got",
                                v,
                            ),
                        )
                if not np.isfinite(grad).all() and np.isfinite(lean):
                    C[kind, "slope not finite"] += 1
for k, v in sorted(C.items(), key=str):
    print(v, *k)
for k, v in worst.items():
    print(k, v)
