"""The same as check_curvature.py for the Gaussian, in atanh(rho) and 50
digits; its density also against the bound from the sums.

    python check_gaussian.py SEED COUNT
"""

import numpy as np, mpmath as mp, sys
from surpyval.multivariate.parametric.copula import _curvature as cv
from surpyval.utils.intervals import Interval

mp.mp.dps = 50
np.seterr(all="ignore")
rng = np.random.default_rng(int(sys.argv[1]))
bad = tot = 0
Phi = mp.ncdf


def ld(a, b, z):
    r = mp.tanh(z)
    return -mp.log(1 - r * r) / 2 - (
        r * r * (a * a + b * b) - 2 * r * a * b
    ) / (2 * (1 - r * r))


def lh(a, b, z):
    r = mp.tanh(z)
    return mp.log(Phi((b - r * a) / mp.sqrt(1 - r * r)))


def lH(a, b, z):
    r = mp.tanh(z)
    return mp.log(Phi(-(b - r * a) / mp.sqrt(1 - r * r)))


def dC(a, b, z):
    r = mp.tanh(z)
    return (
        mp.exp(-(a * a - 2 * r * a * b + b * b) / (2 * (1 - r * r)))
        / (2 * mp.pi * mp.sqrt(1 - r * r))
        * (1 - r * r)
    )


def C(a, b, z):
    return mp.quad(
        lambda x: mp.npdf(x) * Phi((b - mp.tanh(z) * x) * mp.cosh(z)),
        [-mp.inf, min(a, -3) - 3, min(a, 0) - 1, a],
    )


h = mp.mpf(10) ** -12
for i in range(int(sys.argv[2])):
    a, b = [float(x) for x in rng.normal(size=2) * rng.choice([0.5, 1, 2])]
    lo = float(rng.normal() * rng.choice([0.3, 1]))
    hi = lo + float(rng.choice([1e-3, 0.03, 0.15]))
    t = float(rng.uniform(lo, hi))
    w = float(rng.choice([0, 1e-3, 0.05]))
    A = Interval(
        np.array([a - w * rng.random()]), np.array([a + w * rng.random()])
    )
    B = Interval(
        np.array([b - w * rng.random()]), np.array([b + w * rng.random()])
    )
    p = cv.Points(A, A, B, B)
    G = cv.GaussianCells(np.array([[lo]]), np.array([[hi]]))
    T, ma, mb = mp.mpf(t), mp.mpf(a), mp.mpf(b)

    def D(f):
        return (f(T + h) - f(T - h)) / (2 * h), (
            f(T + h) - 2 * f(T) + f(T - h)
        ) / h**2

    R = [
        ("d", G.density(p), D(lambda z: ld(ma, mb, z))),
        ("h", G.below_given(p), D(lambda z: lh(ma, mb, z))),
        ("H", G.above_given(p), D(lambda z: lH(ma, mb, z))),
    ]
    if i % 5 == 0:
        d, dd = G.cdf_slopes(p)
        e1 = dC(ma, mb, T)
        e2 = (dC(ma, mb, T + h) - dC(ma, mb, T - h)) / (2 * h)
        if i % 25 == 0:
            num = (
                C(ma, mb, T + mp.mpf(10) ** -8)
                - C(ma, mb, T - mp.mpf(10) ** -8)
            ) / (2 * mp.mpf(10) ** -8)
            assert abs(num - e1) < 1e-12 * max(1, 1), (num, e1)
        R.append(("C", cv.Curvature(d, dd), (e1, e2)))
    s = G.bend_of_sums(1.0, (a - b) ** 2, (a + b) ** 2)
    tot += 1
    if not s.max() >= float(R[0][2][1]) - 1e-9:
        bad += 1
        print("sums", a, b)
    for k, K, (x, y) in R:
        x, y = float(x), float(y)
        v = [
            np.ravel(q)[0]
            for q in (K.slope.lo, K.slope.hi, K.bend.lo, K.bend.hi)
        ]
        tot += 1
        e = 1e-8 * (1 + abs(y))
        if not (v[0] - e <= x <= v[1] + e and v[2] - e <= y <= v[3] + e):
            bad += 1
            print("BAD", k, a, b, lo, hi, t, x, y, v)
print("Gaussian bad", bad, "of", tot)
