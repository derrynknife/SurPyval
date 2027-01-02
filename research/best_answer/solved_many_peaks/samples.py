"""Data for ``compare.py``: the examples of the counting page with several
peaks, others like them, and random rows in random windows."""

import numpy as np

import surpyval as sp

INF = np.inf


def data(rows):
    xl, xr, tl, tr, n = (np.array(v, float) for v in zip(*rows))
    return sp.SurpyvalData(xl=xl, xr=xr, tl=tl, tr=tr, n=n.astype(int))


#: Three peaks (``counting_peaks``, Theorem 7)
THREE = [
    (0, 5, 0, 600, 2),
    (0, 10, 0, 30, 20),
    (0, 10, 0, 600, 4),
    (0, 150, 0, 600, 60),
    (5, 250, 0, 600, 12),
    (5, 250, 2, INF, 7),
    (5, INF, 2, INF, 65),
    (10, INF, 2, INF, 30),
]


def scales(K, rho, N, n=20, p=0.5, p0=0.9):
    """K peaks (Theorem 8): one window about the age 1 on each of K scales."""
    failed = int(round(p0 * N))
    rows = [(0, 1, 0, INF, failed), (1, INF, 0, INF, N - failed)]
    for j in range(1, K + 1):
        s = rho ** -float(j)
        a, b = np.exp(-s), np.exp(9 * s)
        some = int(round(n * p))
        rows += [(a, 1, a, b, some), (1, b, a, b, n - some)]
    return rows


def like_three(rng):
    """The rows of three peaks with other counts."""
    return [
        (*row[:4], max(1, int(round(row[4] * np.exp(rng.normal(0, 0.35))))))
        for row in THREE
    ]


def in_windows(rng, size):
    """Units of one or two Weibulls, seen through windows of their own as
    failures, intervals, found failed or running."""
    two = rng.random() < 0.5
    rows = []
    a, b = rng.uniform(5, 20), rng.uniform(0.7, 4)
    a2, b2 = a * rng.uniform(1.5, 6), rng.uniform(0.7, 6)
    late, shut = rng.random(2) * 0.8
    while len(rows) < size:
        x = a * rng.weibull(b)
        if two and rng.random() < 0.4:
            x = a2 * rng.weibull(b2)
        tl = a * rng.uniform(0, 1.2) if rng.random() < late else 0.0
        tr = tl + a * rng.uniform(0.3, 4) if rng.random() < shut else INF
        if not tl < x < tr:
            continue
        kind = rng.random()
        if kind < 0.5:
            rows.append((x, x, tl, tr, 1))
            continue
        look = tl + (min(tr, 3 * a + tl) - tl) * rng.uniform(0.05, 0.95)
        if kind < 0.8:
            pair = (tl, look) if x < look else (look, tr)
        else:
            pair = (max(tl, 0.8 * x), min(tr, 1.3 * x))
        rows.append((*pair, tl, tr, 1))
    return rows


def groups(rng, size):
    """No failure at a known age: units looked at once, some in windows that
    are shut (several peaks are common here)."""
    rows = []
    for _ in range(size):
        mid = np.exp(rng.normal(0, 1))
        wide = np.exp(np.clip(rng.normal(0, 1.5), -4, 1.5))
        tl = mid * np.exp(-wide) if rng.random() < 0.7 else 0.0
        tr = (
            mid * np.exp(wide * rng.uniform(0.2, 3))
            if rng.random() < 0.7
            else INF
        )
        n = int(rng.integers(3, 60))
        some = int(rng.integers(1, n))
        rows += [(tl, mid, tl, tr, some), (mid, tr, tl, tr, n - some)]
    return rows
