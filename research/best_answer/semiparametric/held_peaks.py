"""Data on which, with the coefficients held, the baseline's likelihood has two
peaks: right truncation (tr), and two causes with shared intervals (cr).

    python held_peaks.py KIND SEED SECONDS

Few atoms, few rows, whole-number covariates and coefficients. A peak is a
point where a general search in the logs of the increments stops with a
gradient of 0 and a negative definite second derivative, well inside the
range. Prints what it finds; the notes quote the smallest.
"""

import sys
import time
import warnings

import numpy as np
from scipy.optimize import minimize

from surpyval.univariate.regression.proportional_hazards import (
    _cs_npmle as engine,
)

warnings.simplefilter("ignore")
np.seterr(all="ignore")


def made(rng, kind):
    N = int(rng.integers(3, 7))
    K = 2 if kind == "cr" else 1
    lo = rng.integers(1, 4, N).astype(float)
    wide = rng.integers(0, 3, N) if kind == "cr" else np.zeros(N)
    xl, xr = lo, np.minimum(lo + wide, 4)
    cause = rng.integers(0, K, N)
    tr = np.full(N, np.inf)
    if kind == "tr":
        some = rng.random(N) < 0.7
        tr[some] = np.minimum(xr[some] + rng.integers(0, 3, N)[some], 3)
        out = ~some & (rng.random(N) < 0.5)
    else:
        out = rng.random(N) < 0.2
    xr = np.where(out, np.inf, xr)
    cause = np.where(out, -1, cause)
    if len(set(cause[cause >= 0])) < K:
        return None
    Z = rng.integers(0, 3, N).astype(float)[:, None]
    n = rng.integers(1, 6, N).astype(float)
    rows = (xl, xr, cause, n, np.full(N, -np.inf), tr)
    try:
        s = engine.build(*rows, K)
    except ValueError:
        return None
    return rows, Z, engine.Likelihood(s, Z)


def main(kind, seed, seconds):
    rng = np.random.default_rng(seed)
    end, sets, found = time.time() + seconds, 0, 0
    while time.time() < end:
        out = made(rng, kind)
        if out is None or not 0 < out[2].n_free <= 5:
            continue
        rows, Z, lik = out
        beta = rng.integers(-3, 4, lik.n_beta).astype(float)
        sets += 1

        def loss(logs):
            theta = np.concatenate([beta, np.exp(logs)])
            value = lik.value(theta)
            if not np.isfinite(value):
                return 1e6, 0.0 * logs
            g = lik.derivatives(theta).grad[lik.n_beta :]
            return -value, -g * np.exp(logs)

        tops = []
        for _ in range(6):
            r = minimize(
                loss,
                rng.normal(-1, 3, lik.n_free),
                jac=True,
                method="BFGS",
                options={"gtol": 1e-7},
            )
            inside = np.all(np.abs(r.x) < 9)
            if np.max(np.abs(r.jac)) < 1e-5 and inside:
                if all(np.max(np.abs(r.x - t[1])) > 0.1 for t in tops):
                    E = 1e-4 * np.eye(r.x.size)
                    H = np.array(
                        [
                            (loss(r.x + e)[1] - loss(r.x - e)[1]) / 2e-4
                            for e in E
                        ]
                    )
                    if np.linalg.eigvalsh(0.5 * (H + H.T))[0] > 1e-4:
                        tops.append((-r.fun, r.x))
        if len(tops) > 1:
            found += 1
            if found <= 4:
                print(kind, "beta", beta, "rows (xl, xr, cause, n, tl, tr)")
                print([a.tolist() for a in rows], "Z", Z.ravel().tolist())
                for value, x in tops:
                    print("   ", round(value, 6), np.exp(x).round(5))
    print(kind, "sets", sets, "with two peaks", found)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
