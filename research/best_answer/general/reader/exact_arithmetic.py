"""Exact arithmetic: products, inverses, sums of ranges with 0, huge, tiny and infinite ends; _curved with exact quadratic forms; ceilings."""

import sys

sys.path.insert(0, ".")
import numpy as np
from fractions import Fraction as Fr
from surpyval.utils import box_proof as bp
from surpyval.utils.enclosures import Iv

np.seterr(all="ignore")
rng = np.random.default_rng(41)
M = 1.7976931348623157e308
T = 5e-324
S = np.array(
    [
        0.0,
        -0.0,
        T,
        -T,
        1e-310,
        -1e-310,
        1e-160,
        -1e-160,
        1.0,
        -1.0,
        1 / 3,
        -3.0,
        1e160,
        -1e160,
        1e308,
        -1e308,
        M,
        -M,
        np.inf,
        -np.inf,
    ]
)
n = 30000


def d():
    return np.where(
        rng.uniform(size=n) < 0.7,
        rng.choice(S, n),
        rng.normal(size=n) * 10.0 ** rng.integers(-5, 5, n),
    )


def iv():
    a, b = d(), d()
    a = np.where(rng.uniform(size=n) < 0.2, b, a)
    return Iv(np.minimum(a, b), np.maximum(a, b))


def pick(v, i):  # finite members
    l, h = v.lo[i], v.hi[i]
    o = []
    for q in (
        l,
        h,
        max(l, min(h, 0.0)),
        max(l, min(h, 1.0)),
        max(l, min(h, M)),
        max(l, min(h, -M)),
    ):
        if np.isfinite(q):
            o.append(Fr(q))
    return o


def le(a, x):
    return a == -np.inf or (a != np.inf and Fr(float(a)) <= x)


def ge(a, x):
    return a == np.inf or (a != -np.inf and Fr(float(a)) >= x)


x, y = iv(), iv()
miss = {}
# whole arrays take the general branch; the others by sign and by point
sets = {"general": np.arange(n)}
sets["a>=0"] = np.flatnonzero(x.lo >= 0)
sets["both>=0"] = np.flatnonzero((x.lo >= 0) & (y.lo >= 0))
sets["+-"] = np.flatnonzero((x.lo >= 0) & (y.hi <= 0))
for nm, ix in sets.items():
    a, b = x[ix], y[ix]
    forms = {
        "mul": (a * b, lambda p, q: p * q),
        "rmul": (b * a, lambda p, q: p * q),
        "add": (a + b, lambda p, q: p + q),
        "sub": (a - b, lambda p, q: p - q),
        "div": (a / b, lambda p, q: p / q if q else None),
        "sq": (a.square(), lambda p, q: p * p),
    }
    pt = Iv(np.where(np.isfinite(a.lo), a.lo, 0.0))
    forms["point"] = (pt * b, None)
    for f, (o, g) in forms.items():
        k = 0
        for i in range(min(len(ix), 2500)):
            for p in (pick(a, i) if g else [Fr(float(pt.lo[i]))]):
                for q in pick(b, i):
                    v = g(p, q) if g else p * q
                    if v is None:
                        continue
                    if not (le(o.lo[i], v) and ge(o.hi[i], v)):
                        k += 1
                        if k == 1:
                            print(
                                "miss",
                                nm,
                                f,
                                a.lo[i],
                                a.hi[i],
                                b.lo[i],
                                b.hi[i],
                                "->",
                                o.lo[i],
                                o.hi[i],
                                float(p),
                                float(q),
                            )
        miss[nm, f] = k
print({k: v for k, v in miss.items() if v} or "arithmetic: none missed")
# sums
bad = 0
for s in range(3000):
    k = int(rng.integers(1, 40))
    z = (
        rng.normal(size=k)
        * 10.0 ** rng.integers(-300, 300, k)
        * (rng.uniform(size=k) < 0.9)
    )
    if s % 10 == 0:
        z = rng.choice([1.7e308, -1.7e308, 1.0, -1e300], k)
    o = Iv(z).sum()
    e = sum(map(Fr, z.tolist()))
    if not (le(o.lo, e) and ge(o.hi, e)):
        bad += 1
print(
    "sums missed", bad, "(of 3000, 300 with entries near the largest double)"
)
# _curved: exact forms
bad = 0
for s in range(400):
    k = int(rng.integers(1, 5))
    A = rng.normal(size=(k, k)) * 10.0 ** rng.integers(-8, 8)
    A = A + A.T
    if s % 3 == 0:
        v = rng.normal(size=k)
        A = -np.outer(v, v)
    h = np.abs(A) * rng.choice([0, 1e-15, 1e-3, 1])
    r = 10.0 ** rng.uniform(-9, 3, k)
    m = bp._curved(Iv((A - h)[None], (A + h)[None]), r[None])[0]
    B = A + h * np.sign(rng.normal(size=(k, k)))
    B = np.triu(B) + np.triu(B, 1).T
    for q in list(rng.normal(size=(6, k))) + [
        np.linalg.eigh(B * np.outer(r, r))[1][:, -1]
    ]:
        F = lambda t: Fr(float(t))
        f = sum(
            F(B[i, j]) * F(r[i]) * F(r[j]) * F(q[i]) * F(q[j])
            for i in range(k)
            for j in range(k)
        )
        if f > Fr(float(m)) * sum(F(t) ** 2 for t in q):
            bad += 1
print("_curved below an exact form", bad)
