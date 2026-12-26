"""Small data sets whose likelihood has two peaks, looked for at random.

    python two_peaks.py KIND SEED SETS

KIND: ph (one cause, late entry, intervals), tr (right truncation), cr (two
causes, intervals), po (proportional odds, late entry). For each data set the
profile over one coefficient is worked out on a grid, each point from several
starts of the baseline, and the peaks inside the grid are counted. The seeds
are the ones the notes quote; nothing here proves anything.
"""

import sys
import warnings

import numpy as np

from surpyval.univariate.regression.proportional_hazards import (
    _cs_npmle as engine,
)
from surpyval.univariate.regression.proportional_odds import (
    proportional_odds as po,
)

warnings.simplefilter("ignore")
np.seterr(all="ignore")
GRID = np.linspace(-6, 6, 49)


def ph_lik(rng, kind):
    N = rng.integers(4, 9)
    K = 2 if kind == "cr" else 1
    Z = rng.integers(0, 3, N).astype(float)[:, None]
    if np.ptp(Z) == 0:
        return None
    lo = rng.integers(0, 6, N).astype(float)
    wide = rng.integers(0, 4, N)
    xr = lo + wide
    xl = lo.copy()
    cause = rng.integers(0, K, N)
    if kind != "tr":
        out = rng.random(N) < 0.25
        xr[out], cause[out] = np.inf, -1
    tl, tr = np.full(N, -np.inf), np.full(N, np.inf)
    if kind == "ph":
        some = rng.random(N) < 0.6
        tl[some] = np.maximum(xl[some] - rng.integers(1, 4, N)[some], 0)
    if kind == "tr":
        some = rng.random(N) < 0.8
        tr[some] = xr[some] + rng.integers(0, 4, N)[some]
    rows = xl, xr, cause, np.ones(N), tl, tr
    if len(set(cause[cause >= 0])) < K:
        return None
    try:
        s = engine.build(*rows, K)
    except ValueError:
        return None
    if s.verdict != "exists":
        return None
    return engine.Likelihood(s, Z - Z.mean()), (rows, Z)


def ph_profile(lik, rng, b, warm):
    K = lik.K
    tops = []
    starts = [lik.start()] + [w for w in warm]
    for _ in range(3):
        t = lik.start()
        t[lik.n_beta :] = rng.exponential(1, lik.n_free) ** 3
        starts.append(t)
    beta = np.full((K, 1), 0.0)
    beta[0, 0] = b
    for t in starts:
        t = t.copy()
        if K == 1:
            sol = engine.profile(lik, beta, t, tol=1e-10)
        else:
            t[: lik.n_beta] = [b] + [0.0] * (K - 1)
            sol = engine.profile(lik, beta, t, tol=1e-10)
        if sol.converged and np.isfinite(sol.value):
            tops.append((sol.value, sol.theta))
    return tops


def po_lik(rng):
    N = rng.integers(4, 9)
    Z = rng.integers(0, 3, N).astype(float)[:, None]
    x = rng.integers(1, 7, N).astype(float)
    c = (rng.random(N) < 0.25).astype(int)
    tl = np.where(rng.random(N) < 0.6, x - rng.integers(1, 5, N), -np.inf)
    if np.ptp(Z) == 0 or not np.any(c == 0):
        return None
    n = np.ones(N)
    lik = po._POLikelihood(x, c, n, tl, Z - Z.mean())
    return lik, ((x, c, tl), Z)


def po_profile(lik, rng, b, warm):
    tops = []
    starts = list(warm) + [rng.normal(0, 3, lik.m) for _ in range(4)]
    for u in starts:
        u, der = po._inner(lik, np.array([b]), u, 1e-10)
        if np.max(np.abs(der["grad_u"])) < 1e-6:
            tops.append((der["value"], u))
    return tops


def main(kind, seed, sets):
    rng = np.random.default_rng(seed)
    done = inner = outer = 0
    for _ in range(sets):
        made = po_lik(rng) if kind == "po" else ph_lik(rng, kind)
        if made is None:
            continue
        lik, data = made
        done += 1
        profile = po_profile if kind == "po" else ph_profile
        best, warm, spread = [], [], 0.0
        for b in GRID:
            tops = profile(lik, rng, b, warm)
            if not tops:
                best.append(np.nan)
                continue
            values = [v for v, _ in tops]
            spread = max(spread, max(values) - min(values))
            top = max(tops, key=lambda t: t[0])
            best.append(top[0])
            warm = [top[1]]
        best = np.array(best)
        if spread > 1e-4:
            inner += 1
            if inner <= 2:
                print("baseline peaks apart by", round(spread, 4), data)
        mid = best[1:-1]
        peaks = np.flatnonzero(
            (mid > best[:-2] + 1e-6) & (mid > best[2:] + 1e-6)
        )
        if peaks.size > 1:
            outer += 1
            if outer <= 3:
                print("peaks at", GRID[1:-1][peaks], mid[peaks], data)
    print(kind, "sets", done, "baseline peaks", inner, "two peaks", outer)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
