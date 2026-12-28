"""The rounding of _beta_geometric_windows against 60 digits: the error over
the allowance, for the log-likelihood and for the two convex functions, worst
of many points, long counts among them."""

import sys

import mpmath as mp
import numpy as np

from surpyval.univariate.parametric import _beta_geometric_windows as W

mp.mp.dps = 60


def exact(square, sign, u, v, most):
    """C or W with the numbers that the code used for k and K."""
    rows, L = square.rows, square.largest
    x, y, one = mp.exp(mp.mpf(u)), mp.exp(mp.mpf(v)), mp.mpf(1)
    a, b, per = {0: (x, y, one), 1: (one, x, y), 2: (x, one, y)}[L]
    g = [b + per * j for j in range(rows.top)]
    h = [a + w for w in g]
    lg, lh = [mp.log(w) for w in g], [mp.log(w) for w in h]
    k = [mp.mpf(float(f)) for f in most.fails[0]]
    psi = [lh[j] - (1 - k[j]) * lg[j] for j in range(rows.top)]
    total, of_a = mp.mpf(0), mp.mpf(float(np.sum(rows.on)))
    steps = [
        -mp.mpf(float(rows.on[j] + rows.passed[j])) for j in range(rows.top)
    ]
    parts = [mp.mpf(0)] * rows.top
    for (s, t, n), odds in zip(rows.sets, most.odds):
        for end, m, K in zip(t, n, odds[0]):
            m = mp.mpf(float(m))
            R = mp.mpf(1)
            for j in range(s, end + 1):
                R *= g[j] / h[j]
            if np.isnan(K):
                of_a += m
                for j in range(s, end + 1):
                    steps[j] -= m
                if sign * m > 0:
                    log_M = mp.log(1 - R) - mp.log(a) + sum(lh[s : end + 1])
                    total += abs(m) * log_M
            else:
                K = mp.mpf(float(K))
                for j in range(s, end + 1):
                    parts[j] += m * K
                if sign * m < 0:
                    G = -mp.log(1 - R) + K * sum(psi[s : end + 1])
                    total += abs(m) * G
    for j in range(rows.top):
        p = mp.mpf(float(rows.passed[j]))
        left = min(p, max(-steps[j], 0))
        if sign > 0:
            total += (p - left * (1 - k[j])) * lg[j]
        total += max(sign * (parts[j] - left), 0) * psi[j]
        total += max(sign * (steps[j] + left), 0) * lh[j]
    return total + max(sign * of_a, 0) * mp.log(a)


def one(rng, longest):
    size = int(rng.integers(1, 6))
    low = np.where(rng.random(size) < 0.5, rng.integers(0, longest, size), 0)
    high = low + rng.integers(1, longest, size)
    first = rng.integers(low, high + 1)
    last = np.where(
        rng.random(size) < 0.7, first, rng.integers(first, high + 1)
    )
    open_ = rng.random(size) < 0.4
    high = np.where(open_, np.inf, high).astype(float)
    n = rng.integers(1, 5, size).astype(float)
    if np.all((first == low) & (last == high)):
        return None
    rows = W._Rows(
        *(np.asarray(w, float) for w in (first, last, low, high)), n
    )
    square = W._Square(rows, int(rng.integers(0, 3)))
    u, v = -np.exp(rng.uniform(-8, 3, 2))
    d = np.exp(rng.uniform(-8, 0, 2))
    most = square._low(
        np.array([[u - d[0], min(u + d[0], 0), v - d[1], min(v + d[1], 0)]])
    )
    U, V = np.array([u]), np.array([v])
    out = []
    for sign in (1, -1):
        got = square._convex(sign, U, V, most)
        true = exact(square, sign, u, v, most)
        out.append(
            float(abs(mp.mpf(float(got.value[0])) - true))
            / (W.ULPS * W._EPS * got.size[0] + 1e-300)
        )
    a, b = (mp.mpf(float(w)) for w in W._member(square.largest, u, v))
    value, off = rows.value(np.array([[float(a)]]), np.array([[float(b)]]))
    true = mp.mpf(0)
    for s, t, e, d_, m in zip(first, last, low, high, n):
        if s == e and t == d_:
            continue
        P = mp.mpf(1)
        for j in range(e, s):
            P *= (b + j) / (a + b + j)

        def F(i, k):
            R = mp.mpf(1)
            for j in range(i, k + 1):
                R *= (b + j) / (a + b + j)
            return 1 - R

        P *= F(s, t)
        if np.isfinite(d_):
            P /= F(e, int(d_))
        true += mp.mpf(float(m)) * mp.log(P)
    out.append(float(abs(mp.mpf(float(value[0])) - true)) / off[0])
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]))
    for longest, points in ((20, 1500), (300, 200), (2900 // 2, 25)):
        found = [w for _ in range(points) if (w := one(rng, longest))]
        print(
            longest,
            len(found),
            "C, W, log-likelihood:",
            np.max(found, axis=0).round(3),
        )
