"""Looks for mistakes in the later parts of docs/proofs/ph_one_curve.rst: the
table of the middle rule, the two ends of the curve of the normal law
(Lemma 3, Theorems 7a and 7b), and the two examples of Theorem 10, first
with their slopes and then with the plain likelihood. It proves nothing."""

import numpy as np
from mpmath import exp, inf, log, log1p, mp, mpf, ncdf, npdf, pi, quad, sqrt
from scipy.optimize import minimize

mp.dps = 60
print(
    "no harm up to:",
    [round(np.log(2) / np.log(r / 10), 2) for r in (11, 15, 20, 40)],
)


def chance(p, q):
    return ncdf(q) - ncdf(p) if p < 0 else ncdf(-p) - ncdf(-q)


def normal_row(m, s, l, a, b, r):
    z = [(mpf(v) - m) / s for v in (l, a, b, r)]
    top = npdf(z[1]) / s if a == b else chance(z[1], z[2])
    return log(top) - log(chance(z[0], z[3]))


def tilted(eta, p, q):
    """log of the integral of exp(eta y) from p to q"""
    if q == inf:
        return eta * p - log(-eta) if eta < 0 else inf
    if p == -inf:
        return eta * q - log(eta) if eta > 0 else inf
    return log(quad(lambda y: exp(eta * y), [p, q]))


def limit_row(eta, l, a, b, r):
    window = tilted(eta, l, r)
    if window == inf:
        return 0 if (b == inf or a == -inf) else -inf
    return (eta * a if a == b else tilted(eta, a, b)) - window


# Lemma 3 and Theorem 7b (a), row by row
rng = np.random.default_rng(8)
worst = [-9.0, -9.0]
for _ in range(400):
    l, a, b, r = np.sort(rng.uniform(-3, 3, 4))
    s = float(np.exp(rng.uniform(-3, 2)))
    m = float(rng.uniform(-8, 8))
    d = min(a - l, r - a)
    bound = -log(quad(lambda u: exp(-u * u / (2 * s * s)), [0, d]))
    worst[0] = max(worst[0], float(normal_row(m, s, l, a, a, r) - bound))
    delta = float(rng.uniform(0.05, 3))
    m = a - delta - float(rng.exponential())
    d = min(delta, a - l)
    fall = 3 * d * d / (8 * s * s)
    worst[1] = max(
        worst[1],
        float(normal_row(m, s, l, a, b, r) - log(s * sqrt(2 * pi) / d) + fall),
        float(normal_row(m, s, l, a, a, r) - log(2 / mpf(d)) + fall),
    )
print("over the bounds of Lemma 3 and 7b (never above 0):", worst)

# Theorem 7a (b)
sets = {
    "late entry": [
        (0, 0, 1, 1, inf),
        (0, 0.3, 2.5, 2.5, inf),
        (1, 0.2, 0.6, 0.6, inf),
        (1, 0.5, 0.8, 0.8, inf),
        (1, 0.1, 0.9, inf, inf),
    ],
    "both ends": [
        (0, 0, 0.5, 0.5, 2),
        (0, 0.3, 0.9, 0.9, 3),
        (1, 0.2, 0.6, 0.7, 1.5),
        (1, 0.5, 0.8, 0.8, 1.2),
    ],
    "late and right": [
        (0, 0, 0.5, 0.5, inf),
        (0, 0.3, 0.9, 0.9, inf),
        (1, -inf, 0.6, 0.6, 1.5),
        (1, -inf, 0.8, 0.8, 1.2),
    ],
}


def best(fun, starts):
    def low(k):
        v = float(fun(k))
        return -v if np.isfinite(v) else 1e9

    opt = dict(xatol=1e-7, fatol=1e-10, maxiter=500)
    runs = [
        minimize(low, k, method="Nelder-Mead", options=opt) for k in starts
    ]
    return min(runs, key=lambda o: o.fun)


mp.dps = 30
for name, rows in sets.items():
    end = best(
        lambda k: sum(limit_row(k[0] + k[1] * q[0], *q[1:]) for q in rows),
        [(-1, 0.2), (-1, 3), (1, 1)],
    )
    curve = []
    for s in (10, 100, 1000):
        o = best(
            lambda k: sum(
                normal_row((k[0] + k[1] * q[0]) * s * s, s, *q[1:])
                for q in rows
            ),
            [end.x],
        )
        curve.append(round(-o.fun, 5))
    print(name, "limit", round(-end.fun, 5), "at 10, 100, 1000:", curve)


# Theorem 10: the signs, and the heights from the likelihood itself
def logistic(w):
    e = exp(mpf(-20))
    inner = 1 / (1 + w) - w / ((1 + w) * log1p(w))
    return 1 - 2 * e * w / (1 + e * w) + 8 * inner


def normal(v):
    h = npdf(v) / ncdf(-v)
    return 40 - v + 128 * (h - v + h / log(ncdf(-v)))


print(
    "LogLogistic slopes",
    [float(logistic(mpf(w))) for w in (1e-9, 4, exp(10), exp(60))],
)
print("LogNormal slopes", [float(normal(mpf(v))) for v in (-9, 0, 20, 60)])


def loglogistic_fit(k):
    w, g = np.exp(k)
    e = np.exp(-20.0)
    alone = k[0] - 2 * np.log1p(w * e)
    return alone + 8 * (k[0] - np.log1p(w) + k[1] - g * np.log1p(w))


for start in ((-3.0, 3.0), (15.0, -3.0)):
    o = best(loglogistic_fit, [start])
    print("LogLogistic peak", o.x.round(4), "height", round(-o.fun, 5))


# Theorem 5a: the heights and the bound that makes the points bounded
def three(b, u, g):
    q = np.exp(-4 * b)

    def phi(s):
        return s - q * np.exp(s) - np.log(-np.expm1(-np.exp(s)))

    fixed = 3 * np.log(b) - 8 * b + 8 + u - np.exp(u)
    return fixed + phi(u + g) + phi(u - g)


def hump(c):
    w = np.linspace(1e-3, 12, 2_000_001)
    h = 3 * np.log(w) - 2 * np.log(-np.expm1(-w)) - c * w
    return float(h.max()), float(w[np.argmax(h)])


print("Theorem 5a, at (3/4, 0, 3):", three(0.75, 0.0, 3.0), "humps:")
print([hump(c) for c in (1.0, 1.18)])
b = np.exp(rng.uniform(-4, 3, 100_000))
u, g = rng.uniform(-9, 5, 100_000), rng.uniform(0, 12, 100_000)
with np.errstate(all="ignore"):
    most = 3 * np.log(b) - 4 * b + 8 + np.log(2) + u + np.maximum(u, 0)
    print("over its bound:", np.nanmax(three(b, u, g) - (most - np.exp(u))))
