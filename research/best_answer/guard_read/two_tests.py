"""The two tests whose expectation changed, with many digits of my own."""

import mpmath as mp
import numpy as np
import surpyval as sp
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    best_limit,
)

mp.mp.dps = 60
L, E1 = mp.log, mp.expm1
print("-- Hypoexponential, two stages")
x = sp.Weibull.random(100, 10, 0.8, random_state=3)
X = [mp.mpf(float(v)) for v in np.ravel(x)]


def row(v, c, a, b):
    if c == 0:
        return L(a) + L(b) - L(b - a) - a * v + L(-E1((a - b) * v))
    return L(1 - (b * mp.exp(-a * v) - a * mp.exp(-b * v)) / (b - a))


def top_a(cs, b, a0):
    f = lambda a: sum(row(v, c, a, b) for v, c in zip(X, cs))  # noqa: E731
    lo, hi = a0 * mp.mpf("0.8"), a0 * mp.mpf("1.25")
    g = (mp.sqrt(5) - 1) / 2
    for _ in range(90):
        m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if f(m1) > f(m2):
            hi = m2
        else:
            lo = m1
    return f((lo + hi) / 2), (lo + hi) / 2


for tag, cs in (
    ("all exact", [0] * 100),
    (
        "every fourth found failed",
        [-1 if i % 4 == 0 else 0 for i in range(100)],
    ),
):

    def one(a):
        return sum(
            (L(a) - a * v) if c == 0 else L(-E1(-a * v)) for v, c in zip(X, cs)
        )

    a = mp.mpf(100) / sum(X)
    lo, hi = a / 2, a * 3
    for _ in range(200):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if one(m1) < one(m2):
            lo = m1
        else:
            hi = m2
    a1, l1 = lo, one(lo)
    print(
        tag, "smallest age", float(min(X)), "one stage", float(l1), float(a1)
    )
    for b in (
        0.3,
        1,
        3,
        10,
        100,
        500,
        1000,
        2000,
        2308,
        2610,
        3000,
        1e4,
        1e6,
        1e9,
    ):
        v, aa = top_a(cs, mp.mpf(b), a1)
        print("   second rate", b, "above one stage", mp.nstr(v - l1, 8))
print("-- Gumbel, seen through a window")
rows = [(3, 1, 11, 0), (3, -1, 33, 0), (4, -1, 13, 0), (20, -1, 11, 18)]


def gum(m, s):
    H = lambda t: mp.exp((mp.mpf(t) - m) / s)  # noqa: E731
    return sum(
        n * ((H(t) - H(v)) if c == 1 else L(-E1(H(t) - H(v))))
        for v, c, n, t in rows
    )


d = sp.SurpyvalData(
    [3, 3, 4, 20], [1, -1, -1, -1], [11, 33, 13, 11], tl=[0, 0, 0, 18]
)
lim = best_limit(sp.Gumbel, d)
print("package's limit", lim)


# as the place runs off: hazard h0 exp(r t): constant hazard k (r -> 0) and any r, both signs only r > 0 is a Gumbel
def ray(k, r):
    H = lambda a, b: (
        k * (b - a) if r == 0 else k * (mp.exp(r * b) - mp.exp(r * a)) / r
    )  # noqa: E731
    return sum(
        n * (-H(t, v) if c == 1 else L(-E1(-H(t, v)))) for v, c, n, t in rows
    )


def bestk(r):
    lo, hi = mp.mpf(-12), mp.mpf(3)
    f = lambda q: ray(mp.exp(q), r)  # noqa: E731
    for _ in range(160):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(m1) < f(m2):
            lo = m1
        else:
            hi = m2
    return f(lo), mp.exp(lo)


base = bestk(mp.mpf(0))
print("constant hazard", mp.nstr(base[0], 12))
for r in (
    "1e-9",
    "1e-6",
    "1e-4",
    "1e-3",
    "0.01",
    "0.05",
    "0.1",
    "0.3",
    "1",
    "3",
    "10",
):
    v, k = bestk(mp.mpf(r))
    print(
        "   1/sigma", r, "above the constant hazard", mp.nstr(v - base[0], 6)
    )
