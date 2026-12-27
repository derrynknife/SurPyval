"""Theorems 4 and 5 of docs/proofs/weibull_direct_looks.rst: the best shape as
a sum. A look for mistakes, not a proof.

    python series.py
"""

import math

import numpy as np
from direct import KINDS, exact
from scipy.special import lambertw


def inverse(c, L):
    """The coefficients of the inverse of d + c[2] d^2 + ..., by substitution."""
    a = np.zeros(L + 1)
    a[1] = 1.0
    for l in range(2, L + 1):
        # sum of c_k a(x)^k, without the still unknown a_l
        power, total = a.copy(), 0.0
        for k in range(2, l + 1):
            power = np.convolve(power, a)[: L + 1]
            total += c[k] * power[l]
        a[l] = -total
    return a


def as_a_sum(u, n, r, L=20):
    """The partial sums, and what the proof bounds: M_2 and X / R."""
    M, nu = u.max(), n.sum() / r
    Q = 64 * math.ceil(nu)
    top = n[u == M].sum()
    B = 1 + lambertw((n.sum() - top) / (math.e * top)).real
    low, high = Q, math.ceil(Q * B)
    while high - low > 1:
        j = (low + high) // 2
        v = j * u / (Q * M)
        low, high = (j, high) if (n * np.exp(v)) @ (v - 1) <= 0 else (low, j)
    v = low * u / (Q * M)
    w = n * np.exp(v)
    m = [w @ v**k / w.sum() for k in range(L + 2)]
    X = (1 - m[1]) / m[2]
    c = [0.0, 1.0] + [
        (m[k + 1] / math.factorial(k - 1) + m[k] / math.factorial(k - 2))
        / (k * m[2])
        for k in range(2, L + 1)
    ]
    terms = inverse(c, L) * X ** np.arange(L + 1)
    b = low / (Q * M) * (1 + np.cumsum(terms))
    return b, m[2], X * 6 * nu * low / Q / 0.525


if __name__ == "__main__":
    g = np.random.default_rng(24073)
    show = (1, 2, 3, 5, 8, 20)
    print("largest error after so many terms:", *show, "| least M_2, X / R")
    for running in (False, True):
        for name, draw in KINDS.items():
            worst, least, ratio = np.zeros(len(show)), 9.0, 0.0
            for _ in range(300):
                n = int(np.exp(g.uniform(np.log(3), np.log(3000))))
                y, failed = np.log(draw(g, n)), np.ones(n)
                if running:
                    failed = 1.0 * (g.random(n) < g.uniform(0.1, 1))
                    failed[:2] = 1.0
                u, one = y - (failed @ y) / failed.sum(), np.ones(n)
                b, m2, x = as_a_sum(u, one, failed.sum())
                off = np.abs((b / exact(b[-1], u, one) - 1).astype(float))
                worst = np.maximum(worst, off[list(show)])
                least, ratio = min(least, m2), max(ratio, x)
            words = "with running units," if running else "failures alone,"
            print(words, name, *(f"{e:.0e}" for e in worst), end=" | ")
            print(round(least, 3), round(ratio, 3))
