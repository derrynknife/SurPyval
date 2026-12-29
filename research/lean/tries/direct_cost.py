"""The programs of docs/proofs/lean/SurpyvalProofs/DirectCost*.lean, line by
line, beside the package: that they give its best shapes, and that their looks
are within the limits of the theorems. A trial, no part of a proof.

    python3 research/lean/tries/direct_cost.py
"""

import math

import numpy as np

from surpyval import Weibull

EPS = 1e-9


def halve(below, lo, hi):
    """``halve``: the lower of two neighbours, and the number of tries."""
    tries = 0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        tries += 1
        lo, hi = (mid, hi) if below(mid) else (lo, mid)
    return lo, tries


def solve(x, n, failed, eps):
    """``solve``: the shape, the looks for the place and those after it."""
    y = np.log(x)
    units, r = n.sum(), n[failed].sum()
    u = y - (n * y)[failed].sum() / r
    top = max(0.0, u.max())
    at_top = n[u >= top].sum()
    nu = units / r
    q = math.ceil(128 * nu)
    b1 = 1 + math.log(1 + (units - at_top) / (math.e * at_top))
    j, tries = halve(
        lambda j: (
            n * (j / (q * top) * u - 1) * np.exp(j / (q * top) * u)
        ).sum()
        <= 0,
        q,
        math.ceil(q * b1),
    )
    b = j / (q * top)
    after = math.ceil(math.log2(max(1, math.log(1 / eps) / 2.43)))
    for _ in range(after):
        w = n * np.exp(b * u)
        m1 = b * (w * u).sum() / w.sum()
        m2 = b * b * (w * u * u).sum() / w.sum()
        b *= math.exp(-math.log(m1) / (1 + m2 / m1 - m1))
    return b, tries, after, 9 + math.log2(nu) + math.log2(b1)


def late_look(lam, last, start, n, mean, b):
    """``lateLook``: ``F(b)`` and its slope."""
    sums = np.zeros(3)
    for t, sign in ((last, 1.0), (np.where(start, 0.0, lam), -1.0)):
        z = np.exp(b * t) / b
        d = t - 1 / b
        parts = np.array([z, z * d, z * (d * d + 1 / b**2)])
        if sign < 0:
            parts = np.where(start, 0.0, parts)
        sums += sign * (n * parts).sum(axis=1)
    mu = sums[1] / sums[0]
    return mu - mean, sums[2] / sums[0] - mu**2


def psi(v):
    return (v - 1) * math.exp(v)


def search(lam, last, start, n, failed):
    """The ends and the halving of Theorem 3, units watched from the start."""
    mean = (n * last)[failed].sum() / n[failed].sum()
    lam, last = lam - mean, last - mean
    al = min(last.min(), lam[~start].min(initial=np.inf))
    m, units, n0 = last.max(), n.sum(), n[start].sum()
    old = last == m
    a = max(0.0, lam[old & ~start].max(initial=0.0))
    ratio = units / n[old].sum()
    lo, hi = 0.0, 1.0 / m
    while psi(hi * m) - psi(hi * a) < ratio:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if psi(mid * m) - psi(mid * a) < ratio:
            lo = mid
        else:
            hi = mid
    c, size = hi, m - al
    low = min(1 / size, math.sqrt(2 * n0 / (math.e * units)) / m)
    s = 2 + math.log(ratio * m / (m - a))
    limit = (
        13
        + 2 * math.log2(size / m)
        + 2 * math.log2(s)
        + 2 * math.log2(math.log(1.17 * s * size / m * math.sqrt(units / n0)))
    )
    p, q, looks = math.log(low), math.log(c), 0
    while True:
        b = math.exp((p + q) / 2)
        f, f1 = late_look(lam, last, start, n, 0.0, b)
        looks += 1
        if (size + 6 / b) * abs(f) / f1 <= 0.25:
            break
        p, q = (math.log(b), q) if f <= 0 else (p, math.log(b))
    for _ in range(5):
        f, f1 = late_look(lam, last, start, n, 0.0, b)
        b -= f / f1
    return b, looks, limit, c * m <= s


def main():
    rng = np.random.default_rng(20261229)
    worst, most, room, count = 0.0, 0, np.inf, 0
    for k in range(300):
        m = int(rng.integers(3, 40))
        x = np.round(rng.weibull(rng.uniform(0.3, 5), m) * 50 + 1, 1)
        n = rng.integers(1, 6, m).astype(float)
        failed = rng.random(m) < rng.uniform(0.2, 1)
        if np.unique(x[failed]).size < 2:
            continue
        b, tries, after, limit = solve(x, n, failed, EPS)
        fit = Weibull.fit(x, c=(~failed).astype(int), n=n.astype(int))
        count += 1
        worst = max(worst, abs(math.log(b / fit.params[1])))
        most, room = max(most, tries), min(room, limit - tries)
    print(count, "from the start: off by", worst, "looks", most, "room", room)
    worst, most, room, count, all_small = 0.0, 0, np.inf, 0, True
    for k in range(300):
        m = int(rng.integers(4, 40))
        x = np.round(rng.weibull(rng.uniform(0.5, 4), m) * 50 + 2, 1)
        start = rng.random(m) < 0.5
        start[0] = True
        entry = np.where(
            start, 0.0, np.round(x * rng.uniform(0.05, 0.95, m), 2)
        )
        n = rng.integers(1, 6, m).astype(float)
        failed = rng.random(m) < 0.7
        if np.unique(x[failed]).size < 2:
            continue
        with np.errstate(divide="ignore"):
            lam = np.where(start, 0.0, np.log(np.where(start, 1.0, entry)))
        b, looks, limit, small = search(lam, np.log(x), start, n, failed)
        fit = Weibull.fit(
            x, c=(~failed).astype(int), n=n.astype(int), tl=entry
        )
        count += 1
        worst = max(worst, abs(math.log(b / fit.params[1])))
        most, room = max(most, looks), min(room, limit - looks)
        all_small &= small
    print(
        count,
        "late entry: off by",
        worst,
        "looks",
        most,
        "room",
        room,
        all_small,
    )


if __name__ == "__main__":
    main()
