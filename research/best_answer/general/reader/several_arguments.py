"""Functions of several arguments, with all first and second derivatives, against mpmath over random and nasty boxes."""

import sys

sys.path.insert(0, ".")
import numpy as np, mpmath as mp, collections, time
from surpyval.utils import enclosures as en, enclosures_special as es
from surpyval.utils.enclosures import Iv, Jet

name, seed, T = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
t0 = time.time()
mp.mp.dps = 130
rng = np.random.default_rng(seed)
E = mp.mpf


def der(f, p, H="1e-32"):
    d = len(p)
    h = [E(H) * (abs(v) if v else 1) for v in p]
    o = {}

    def g(*m):
        q = list(p)
        for i, s in m:
            q[i] += s * h[i]
        return f(*q)

    f0 = g()
    o[()] = f0
    for i in range(d):
        u, v = g((i, 1)), g((i, -1))
        o[i,] = (u - v) / 2 / h[i]
        o[i, i] = (u - 2 * f0 + v) / h[i] ** 2
        for j in range(i):
            o[j, i] = (
                (
                    g((i, 1), (j, 1))
                    - g((i, 1), (j, -1))
                    - g((i, -1), (j, 1))
                    + g((i, -1), (j, -1))
                )
                / 4
                / h[i]
                / h[j]
            )
    return o


def lsum(*z):
    t = max(z)
    return t + mp.log(sum(mp.exp(a - t) for a in z))


def btw(a, b):
    return (
        mp.log(mp.ncdf(b) - mp.ncdf(a))
        if a + b < 0
        else mp.log(mp.ncdf(-a) - mp.ncdf(-b))
    )


def lsej(*z):
    c = Jet(
        Iv(np.broadcast_to(np.arange(3.0), (len(z[0].v.lo), 3)))[..., :1],
        {},
        {},
        2,
    )
    return None


def lse(p):
    # rows a+b*k, for k = -1, 0.5, 3, and a row of its own c
    k = np.array([-1.0, 0.5, 3.0])
    return en.log_sum_exp(p[0] * k + p[1] * (k * k) + en.softplus(p[2] * k))


S = {
    "power": (
        lambda p: en.power(p[0], p[1]),
        lambda x, a: (
            x ** a if x else (E(0) if a > 0 else E(1) if a == 0 else mp.inf)
        ),
        2,
    ),
    "logaddexp": (lambda p: en.logaddexp(p[0], p[1]), lsum, 2),
    "between": (lambda p: en.log_ndtr_between(p[0], p[1]), btw, 2),
    "lse": (
        lse,
        lambda a, b, c: lsum(
            *[
                a * k + b * k * k + mp.log1p(mp.exp(c * k))
                for k in (E(-1), E(".5"), E(3))
            ]
        ),
        3,
    ),
    "gammainc": (
        lambda p: es.log_gammainc(p[0], p[1]),
        lambda a, x: (
            mp.log(mp.gammainc(a, 0, x, regularized=True))
            if x < a + 60
            else mp.log1p(-mp.gammainc(a, x, mp.inf, regularized=True))
        ),
        2,
    ),
    "gammaincc": (
        lambda p: es.log_gammaincc(p[0], p[1]),
        lambda a, x: mp.log(mp.gammainc(a, x, mp.inf, regularized=True)),
        2,
    ),
    "betainc": (
        lambda p: es.log_betainc(p[0], p[1], p[2]),
        lambda a, b, x: mp.log(mp.betainc(a, b, 0, x, regularized=True)),
        3,
    ),
}
f, g, d = S[name]
n = 0
err = 0
bad = collections.defaultdict(list)
wide = collections.defaultdict(list)


def box():
    r = rng.random
    w = 0 if r() < 0.3 else 10 ** rng.uniform(-8, 0.3)
    if name == "power":
        x = (
            rng.choice(
                [0.0, 0.0, 5e-324, 1e-300, 1e-9, 0.3, 1.0, 1 - 1e-9, 2.0, 50.0]
            )
            if r() < 0.5
            else np.exp(rng.uniform(-9, 5))
        )
        a = (
            rng.choice(
                [0.0, 0.5, 1.0, 1 + 1e-9, 2.0, 2.5, 3.0, -1.0, -0.5, 1e-6]
            )
            if r() < 0.5
            else rng.uniform(-2, 4)
        )
        return [x, a], [x + w * max(x, 0.1) * r(), a + w * r()]
    if name in ("logaddexp", "lse"):
        a = rng.normal(size=d) * rng.choice([1, 10, 300 if d == 2 else 20])
        return a, a + w * rng.random(d) * rng.choice([1, 10])
    if name == "between":
        a = rng.normal() * rng.choice([1, 6, 20])
        b = a + rng.choice([1e-9, 1e-3, 0.5, 3, 40]) * (1 + r())
        v = (b - a) * 0.6 * min(w, 1) * r()
        return [a, b], [a + v * 0.5, b + v]
    if name.startswith("gamma"):
        a = np.exp(rng.uniform(-6, 6))
        x = (
            a * np.exp(rng.uniform(-6, 3))
            if r() < 0.7
            else rng.choice(
                [
                    5.0,
                    np.nextafter(5, 0),
                    a,
                    np.nextafter(a, 0),
                    a + 600,
                    a + 601,
                    1e-20,
                    1e-3,
                ]
            )
        )
        return [a, x], [a * (1 + w * r()), x * (1 + w * r())]
    a, b = np.exp(rng.uniform(-5, 6, 2))
    x = (
        1 / (1 + b / a * np.exp(rng.uniform(-6, 6)))
        if r() < 0.7
        else rng.choice(
            [0.5, 1e-12, 1 - 2**-53, 1 - 1e-9, (a + 1) / (a + b + 2)]
        )
    )
    x = min(x, 1 - 2**-53)
    return [a, b, x], [
        a * (1 + w * r()),
        b * (1 + w * r()),
        x + (1 - x) * min(w, 0.9) * r(),
    ]


while time.time() - t0 < T:
    lo, hi = (np.asarray(v, float) for v in box())
    with np.errstate(all="ignore"):
        o = f(
            [
                Jet(Iv(lo[i : i + 1][None], hi[i : i + 1][None]), {i: Iv(1.0)})
                for i in range(d)
            ]
        )
    P = {(): o.v, **{(i,): o.g[i] for i in range(d)}, **o.h}
    for t in (np.zeros(d), np.ones(d), rng.integers(0, 2, d), rng.random(d)):
        p = [
            E(float(a)) + E(float(u)) * (E(float(b)) - E(float(a)))
            for a, b, u in zip(lo, hi, t)
        ]
        try:
            D = (
                der(g, p)
                if not (name == "power" and p[0] == 0)
                else {(): g(*p)}
            )
        except Exception:
            err += 1
            continue
        for k, v in D.items():
            if isinstance(v, mp.mpc) or mp.isnan(v):
                err += 1
                continue
            q = P[k]
            l, h = float(q.lo.ravel()[0]), float(q.hi.ravel()[0])
            n += 1
            slack = E(10) ** -17 * (abs(v) + E(10) ** -6) if len(k) else E(0)
            if not (E(l) - slack <= v <= E(h) + slack):
                bad[k].append(
                    (
                        lo.tolist(),
                        hi.tolist(),
                        [mp.nstr(z, 8) for z in p],
                        l,
                        mp.nstr(v, 18),
                        h,
                    )
                )
            if (lo == hi).all() and np.isfinite(h - l):
                wide[k].append((h - l) / (1 + abs(float(v))))
print(
    name,
    seed,
    "checked",
    n,
    "err",
    err,
    "missed",
    {k: len(v) for k, v in bad.items()},
    "median width at points",
    {k: "%.0e" % np.median(v) for k, v in wide.items()},
)
for k, v in bad.items():
    for r in v[:3]:
        print("  ", k, *r)
