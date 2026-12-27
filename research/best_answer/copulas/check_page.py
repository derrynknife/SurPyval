"""The formulas and numbers quoted in docs/proofs/copulas.rst, against the
package's densities and each other. It looks for slips; it proves nothing.

    python check_page.py
"""

import numpy as np
from scipy.special import gammaln, ndtri

import surpyval.multivariate as mv

rng = np.random.default_rng(0)
n = 20000
u, v = rng.uniform(0.001, 0.999, (2, n))
lo, hi = np.minimum(u, v), np.maximum(u, v)


def show(name, value):
    print(f"{name:58s} {value}")


def lemma_1(name, U, t):
    """The right side of Lemma 1."""
    k = U.shape[1]
    i = np.arange(1.0, k)
    x = {"Joe": -np.log1p(-U), "Frank": U}.get(name, -np.log(U))
    fact = gammaln(k)
    if name in ("Clayton", "Gumbel"):
        x0 = x.max(axis=1)
        rest = x.sum(axis=1) - x0
        if name == "Clayton":
            d = (x0[:, None] - x).sum(axis=1)
            return np.log1p(i * t).sum() - t * d + rest
        d = (np.log(x0)[:, None] - np.log(x)).sum(axis=1)
        p = np.log(i * t - 1 + k * x0[:, None]).sum(axis=1)
        return p - (t - 1) * d - (k - 1) * np.log(x0) + rest
    x0 = x.min(axis=1)
    d = (x - x0[:, None]).sum(axis=1)
    if name == "Joe":
        return fact + (k - 1) * np.log(t) - (t - 1) * d + (k - 1) * x0
    return fact + (k - 1) * np.log(-t / np.expm1(-t)) - t * d


for name in ("Clayton", "Gumbel", "Joe", "Frank"):
    worst = -np.inf
    for t in (0.1, 0.7, 2.0, 5.0, 12.0):
        t += name in ("Gumbel", "Joe")
        c = np.log(getattr(mv, name).pdf(u, v, t))
        worst = max(worst, np.max(c - lemma_1(name, np.c_[u, v], t)))
    show(f"Lemma 1, {name}: most above the bound", worst)

for name, t in (("Clayton", 3.0), ("Gumbel", 3.0), ("Joe", 3.0)):
    x = np.log(hi / lo)
    if name == "Gumbel":
        x = np.log(np.log(lo) / np.log(hi))
    elif name == "Joe":
        x = np.log((1 - lo) / (1 - hi))
    F = getattr(mv, name)
    e = 1e-6 * np.minimum(hi, 1 - hi)
    below = (F.cdf(hi + e, lo, t) - F.cdf(hi - e, lo, t)) / (2 * e)
    power = t + 1 if name == "Clayton" else t - 1
    show(f"Lemma 8, {name}, below", np.max(below - np.exp(-power * x)))
    e = 1e-6 * np.minimum(lo, 1 - lo)
    above = 1 - (F.cdf(lo + e, hi, t) - F.cdf(lo - e, hi, t)) / (2 * e)
    one = {"Clayton": 1 + 1 / t, "Joe": 2.0}.get(name, 1 - 2 * np.log(lo) / t)
    show(f"Lemma 8, {name}, above", np.max(above - one * np.exp(-t * x)))

r = rng.uniform(-0.99, 0.99, n)
a, b = ndtri(u), ndtri(v)
e = 1 - r * r
form = -0.5 * np.log(e) - r * (a - b) ** 2 / (2 * e)
form += r * (a * a + b * b) / (2 * (1 + r))
direct = (2 * r * a * b - r * r * (a * a + b * b)) / (2 * e) - 0.5 * np.log(e)
show("Lemma 4: difference", np.max(np.abs(form - direct)))
eta = np.arctanh(r)
other = np.log(np.cosh(eta)) + (a * a + b * b) / 4
other -= ((a - b) ** 2 * np.exp(2 * eta) + (a + b) ** 2 * np.exp(-2 * eta)) / 8
show("Theorem 12, the same in eta", np.max(np.abs(other - direct)))

m, p = (1 - u) * (1 - v), u * v
D = 1 - r * m
c = (1 - r) / D**2 + 2 * r * p / D**3
amh_pdf = np.array([mv.AMH.pdf(*q) for q in zip(u, v, r)])
show("Theorem 4(b), AMH density", np.max(np.abs(c - amh_pdf)))
show("AMH, c max(u, v), at most 3", np.max(c * hi))
h = 1e-6


def amh(s):
    D = 1 - s * m
    return (1 - s) / D**2 + 2 * s * p / D**3


Q = (2 * m + 2 * p - 1) + 2 * m * (2 * p - m) * r + m * m * r * r
slope = (amh(r + h) - amh(r - h)) / (2 * h) * D**4
show("Theorem 4(b), Q: difference", np.max(np.abs(slope - Q)))

E1 = np.exp(-1.05)
show("Frank (1/2, 0.49) at 1.5", mv.Frank.pdf(0.5, 0.49, 1.5))
show("Clayton x = 0.92, 1.05 at 1", mv.Clayton.pdf(np.exp(-0.92), E1, 1.0))
show("Joe a = 1/4, b = 1/2 at 2", mv.Joe.pdf(0.75, 0.5, 2.0))
show("Gumbel x = 1.05, 0.435 at 1.25", mv.Gumbel.pdf(E1, np.exp(-0.435), 1.25))
x, y = 1.05, 0.435
T = x + y
s = T * np.log(T) - x * np.log(x) - y * np.log(y)
s += np.log(x * y) - 2 * np.log(T) + 1 / T
show("Gumbel, slope at 1 there", s)
for first in (0.40, 0.45):
    show(
        f"AMH ({first}, 0.65) at -1 and 1",
        [round(float(mv.AMH.pdf(first, 0.65, k)), 5) for k in (-1.0, 1.0)],
    )
for name, x in (("Clayton", 0.3), ("Gumbel", 0.3), ("Joe", 0.3)):
    F, at = getattr(mv, name), float(name != "Clayton")
    pair = np.exp(-0.3), np.exp(-1.7)
    if name == "Joe":
        pair = 1 - pair[0], 1 - pair[1]
    x, y, T = 0.3, 1.7, 2.0
    if name == "Clayton":
        s = (1 - x) * (1 - y)
    elif name == "Joe":
        S = np.exp(-x) + np.exp(-y) - np.exp(-T)
        s = -T - np.log(S) + 1 / S
    else:
        s = T * np.log(T) - x * np.log(x) - y * np.log(y)
        s += np.log(x * y) - 2 * np.log(T) + 1 / T
    slope = np.log(F.pdf(*pair, at + 1e-5)) / 1e-5
    show(f"{name}, slope at independence", (round(slope, 4), round(s, 4)))
power = 2 - 2 * np.exp(-4) - 2 * np.exp(-2) - np.exp(0.1)
show("Theorem 14, the exponent", power)
