"""Theorems 6 and 7 of docs/proofs/weibull_direct_looks.rst: the best shape as
a product. A look for mistakes, not a proof.

    python product.py
"""

import math

import mpmath as mp
import numpy as np
from direct import KINDS
from scipy.special import lambertw


def look(b, u, n):
    """``b m``, and Newton's and Halley's factor (0 where m is not above 0)."""
    top = max(b * v for v in u)
    w = [k * mp.exp(b * v - top) for v, k in zip(u, n)]
    all_ = mp.fsum(w)
    m = [mp.fsum(a * v**k for a, v in zip(w, u)) / all_ for k in range(4)]
    if m[1] <= 0:
        return b * m[1], 0, 0
    k2 = m[2] - m[1] ** 2
    k3 = m[3] - 3 * m[2] * m[1] + 2 * m[1] ** 3
    h, g = mp.log(b * m[1]), b * k2 / m[1]
    one, two = 1 + g, g + b * b * k3 / m[1] - g * g
    halley = mp.exp(-2 * h * one / (2 * one**2 - h * two))
    return b * m[1], mp.exp(-h / one), halley


def ends(u, n):
    M, N = max(u), sum(n)
    top = sum(k for v, k in zip(u, n) if v == M)
    B = 1 + lambertw((N - top) / (math.e * top)).real
    return 1 / M, mp.mpf(B * (1 + 1e-12)) / M


def grid(u, n, r):
    """The place of Theorem 6."""
    Q = 128 * math.ceil(sum(n) / r)
    low, high = Q, math.ceil(Q * float(ends(u, n)[1] * max(u)))
    while high - low > 1:
        j = (low + high) // 2
        below = look(j / (Q * max(u)), u, n)[0] <= 1
        low, high = (j, high) if below else (low, j)
    return low / (Q * max(u))


def with_ends(b, u, n, which, nu, stop=mp.mpf("1e-25")):
    """Theorem 7: the shape, and how many looks."""
    low, high = ends(u, n)
    near, last = 1 / (128 * nu * high * max(u)), mp.inf
    for i in range(1, 500):
        found = look(b, u, n)
        off = abs(found[0] - 1)
        if off < stop:
            return b, i
        low, high = (b, high) if found[0] <= 1 else (low, b)
        new = b * found[which]
        if off <= near or (low < new < high and off <= last / 2):
            b, last = new, off
        else:
            b = mp.sqrt(low * high)
    return b, i


def plain(u, n):
    N, M = sum(n), max(u)
    sd = mp.sqrt(mp.fsum(k * v * v for v, k in zip(u, n)) / N)
    top = sum(k for v, k in zip(u, n) if v == M)
    low, high = ends(u, n)
    b = min(mp.mpf(1.28255) / sd, (1 + mp.log(mp.mpf(N) / top)) / M)
    return min(max(b, low), high)


def told(name, samples):
    worst, most = np.zeros((2, 4)), [0, 0]
    for u, n, r in samples:
        best = with_ends(
            plain(u, n), u, n, 2, mp.mpf(sum(n)) / r, mp.mpf("1e-45")
        )[0]
        for which in (1, 2):
            b = grid(u, n, r)
            for i in range(4):
                b *= look(b, u, n)[which]
                off = float(abs(mp.log(b / best)))
                worst[which - 1, i] = max(worst[which - 1, i], off)
            b, looks = with_ends(plain(u, n), u, n, which, mp.mpf(sum(n)) / r)
            assert abs(b / best - 1) < 1e-24
            most[which - 1] = max(most[which - 1], looks)
    for which in (0, 1):
        print(
            name,
            ("Newton", "Halley")[which],
            *(f"{e:.0e}" for e in worst[which]),
            "| most looks with two ends, to 1e-25:",
            most[which],
        )


if __name__ == "__main__":
    mp.mp.dps = 50
    g = np.random.default_rng(24074)
    print("largest |log(b / best)| after 1, 2, 3 and 4 factors from the grid")
    for running in (False, True):
        for name, draw in KINDS.items():
            samples = []
            for _ in range(25):
                n = int(np.exp(g.uniform(np.log(3), np.log(120))))
                y, failed = np.log(draw(g, n)), np.ones(n)
                if running:
                    failed = 1.0 * (g.random(n) < g.uniform(0.2, 1))
                    failed[:2] = 1.0
                r = int(failed.sum())
                y = [mp.mpf(float(v)) for v in y]
                mean = mp.fsum(v for v, f in zip(y, failed) if f) / r
                samples.append(([v - mean for v in y], [1] * n, r))
            told(("with running units, " if running else "") + name, samples)
    hard = []
    for many, early, late in (
        (10_000, 10, 0.1),
        (400, 1, 0.05),
        (10**6, 100, 0.01),
        (10**8, 300, 1),
    ):
        y, n = [mp.mpf(-early), mp.mpf(0), mp.mpf(late)], [1, many - 2, 1]
        mean = mp.fsum(k * v for v, k in zip(y, n)) / many
        hard.append(([v - mean for v in y], n, many))
        told(f"{many} failures, {early} earlier, {late} later:", hard[-1:])
