"""A Weibull with a limited share, all running units at one age: samples with a
peak at p < 1 beside the plain fit, and better than it.

    PYTHONPATH=. python research/best_answer/weibull_direct/second_peak.py
"""

import warnings

import mpmath as mp
import numpy as np

import surpyval as sp

mp.mp.dps = 50


def peaks(x, n, m, T):
    """(shape, scale, p, log-likelihood) at every peak, in 50 digits: at each
    shape the best c = H(T) and p are known, and a peak is where the slope of
    that height along the shape falls through 0."""
    t = [mp.log(mp.mpf(a) / T) for a in x]
    r, st = sum(n), sum(k * a for k, a in zip(n, t))
    c0 = mp.log(1 + mp.mpf(r) / m)

    def best_c(b):
        s = sum(k * mp.exp(b * a) for k, a in zip(n, t))
        c = r / (s + m)
        if c <= c0:
            return c
        low, high = c0, mp.mpf(r) / s
        for _ in range(170):  # (halving: the slope in c falls)
            c = (low + high) / 2
            if r / c - r / mp.expm1(c) - s > 0:
                low = c
            else:
                high = c
        return c

    def slope(b):
        ds = sum(k * a * mp.exp(b * a) for k, a in zip(n, t))
        return r / b + st - best_c(b) * ds

    scale = -r / st
    grid = [scale * mp.exp(mp.mpf(i) / 40) for i in range(-160, 241)]
    values = [slope(b) for b in grid]
    out = []
    for i in range(400):
        if values[i] > 0 >= values[i + 1]:
            low, high = grid[i], grid[i + 1]
            for _ in range(120):
                mid = (low + high) / 2
                low, high = (mid, high) if slope(mid) > 0 else (low, mid)
            b, c = low, best_c(low)
            F = 1 - mp.exp(-c)
            p = min(mp.mpf(1), mp.mpf(r) / (r + m) / F)
            ll = r * mp.log(p * b * c) + (b - 1) * st - r * mp.log(T)
            ll -= c * sum(k * mp.exp(b * a) for k, a in zip(n, t))
            ll += m * mp.log(1 - p * F)
            out.append([float(v) for v in (b, T / c ** (1 / b), p, ll)])
    return out


def package(x, n, m, T):
    x, n = list(x) + [T], list(n) + [m]
    c = [0] * (len(x) - 1) + [1]
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        for lfp in (False, True):
            f = sp.Weibull.fit(x, c=c, n=n, lfp=lfp)
            print(
                "  package", "lfp  " if lfp else "plain",
                np.round(f.params, 5), "p", round(float(f.lfp_p), 6),
                "loglik", round(-f.neg_ll(), 6),
            )  # fmt: skip
        print("  told:", [str(w.message)[:150] for w in told])


def largest_share(seed=11, tries=400):
    """The largest r / N at which failures of two to four ages have the plain
    peak and another."""
    rng, b = np.random.default_rng(seed), np.exp(np.linspace(-2, 5, 700))
    lc = np.linspace(-9, 7, 8001)
    cs = np.exp(lc)
    ss = 1 / cs - 1 / np.expm1(np.minimum(cs, 700))
    found = []
    for q in np.linspace(0.02, 0.94, 47):
        c0, two, better, inner = -np.log1p(-q), 0, 0, 0
        for _ in range(tries):
            d = int(rng.integers(2, 5))
            t = -np.exp(rng.uniform(-7, 2, (50, d)))
            w = np.exp(rng.uniform(-7, 0, (50, d)))
            w /= w.sum(1)[:, None]
            t /= -(t * w).sum(1)[:, None]
            e = w[:, None, :] * np.exp(b[None, :, None] * t[:, None, :])
            s, ds = e.sum(2), (e * t[:, None, :]).sum(2)
            plain = 1 / (s + (1 - q) / q)
            c = np.where(plain <= c0, plain, np.interp(-s, -ss, cs))
            G = 1 / b - 1 - c * ds
            h = np.log(b * c) - b - c * s
            h += np.where(
                plain <= c0,
                -c * (1 - q) / q,
                -np.log(-np.expm1(-c))
                + np.log(q)
                + (1 - q) / q * np.log1p(-q),
            )
            down = (G[:, :-1] > 0) & (G[:, 1:] <= 0)
            for i in np.flatnonzero(down.sum(1) > 1):
                j = np.flatnonzero(down[i])
                two += 1
                inner += c[i, j[0]] > c0
                better += h[i, j[-1]] > h[i, j[0]]
        found.append((round(float(q), 2), two, better, inner))
    return found


if __name__ == "__main__":
    for case in (
        ([39, 90], [1, 11], 1000, 100),
        ([39, 90], [1, 11], 100, 100),
        ([39, 90], [1, 11], 30, 100),
        ([35, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95], [1] * 11, 1000, 100),
        ([35, 86, 88, 89, 90, 91, 92, 93, 94, 95], [1] * 10, 200, 100),
    ):
        print(case)
        for peak in peaks(*case):
            print(
                "  peak: shape %.5f scale %.5f p %.6f loglik %.6f"
                % tuple(peak)
            )
        package(*case)
    print("r/N, two peaks, inner better, both inner (of 20000):")
    for row in largest_share():
        print("  ", *row)
