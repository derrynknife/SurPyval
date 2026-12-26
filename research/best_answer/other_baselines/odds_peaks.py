"""Look for data with two peaks under proportional odds. The profile over the
coefficient is taken on a grid of (centre, log b), and each top of the grid is
climbed from. `odds_peaks.py SEED LAWS SECONDS [LINK]`."""

import sys, time
import numpy as np
from scipy.optimize import minimize
from surpyval.univariate.regression._baseline_cover import Problem

M, B = np.meshgrid(
    np.linspace(-5, 5, 61), np.linspace(-4, 4, 49), indexing="ij"
)


def height(P, q):
    """The profile where the law's centre is at q[0] (in y) and b = exp(q[1])."""
    q = np.atleast_2d(q)
    b = np.exp(q[:, 1])
    with np.errstate(all="ignore"):
        out = P.highest(np.column_stack([-b * q[:, 0], b]))
    return np.where(out[1].found & np.isfinite(out[0]), out[0], -1e10)


def peaks(P):
    H = height(P, np.column_stack([M.ravel(), B.ravel()])).reshape(M.shape)
    top = np.ones((M.shape[0] - 2, M.shape[1] - 2), bool)
    mid = H[1:-1, 1:-1]
    for i in (0, 1, 2):
        for j in (0, 1, 2):
            if (i, j) != (1, 1):
                top &= mid > H[i : i + mid.shape[0], j : j + mid.shape[1]]
    good = []
    for i, j in np.argwhere(top & (mid > -1e9)):
        q = minimize(
            lambda q: -height(P, q)[0],
            [M[i + 1, j + 1], B[i + 1, j + 1]],
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-13, maxiter=800),
        )
        u = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ring = height(P, q.x + 1e-3 * np.column_stack([np.cos(u), np.sin(u)]))
        if np.all(ring < -q.fun - 1e-10) and not any(
            np.hypot(*(q.x - x)) < 1e-3 for _, x in good
        ):
            good.append((-q.fun, q.x))
    return good


if __name__ == "__main__":
    seed, laws, end = (
        int(sys.argv[1]),
        sys.argv[2].split(","),
        time.time() + float(sys.argv[3]),
    )
    link = sys.argv[4] if len(sys.argv) > 4 else "odds"
    rng = np.random.default_rng([20261226, 12, seed])
    looked = two = 0
    while time.time() < end:
        law = laws[looked % len(laws)]
        n = int(rng.integers(5, 13))
        base = rng.choice([0.0, 3.0, 30.0])
        looked += 1
        Z = base + rng.integers(0, 2, n).astype(float)
        y = rng.normal(size=n) * rng.choice([0.3, 1.0, 3.0]) + rng.normal() * (
            Z - base
        )
        kind = (rng.random(n) < 0.2).astype(int)
        if np.ptp(Z) == 0 or not (kind == 0).any():
            continue
        got = peaks(Problem(link, law, y, Z[:, None], kind, np.ones(n)))
        if len(got) > 1:
            two += 1
            if two <= 3:
                print(
                    law,
                    base,
                    y.round(3).tolist(),
                    (Z - base).astype(int).tolist(),
                    kind.tolist(),
                    [(round(h, 5), x.round(3).tolist()) for h, x in got],
                    flush=True,
                )
    print("seed", seed, laws, link, looked, "samples", two, "with two peaks")
