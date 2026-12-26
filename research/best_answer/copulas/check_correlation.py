"""The Gaussian of three and four series, all observed, against a search from
many starts of its own (Cholesky angles, BFGS), and how often there is more
than one peak.

    python check_correlation.py SEED COUNT
"""

import sys

import numpy as np
from scipy.optimize import minimize

from surpyval.multivariate.parametric.copula._proof import prove_correlation


def matrix(phi, d):
    L = np.zeros((d, d))
    L[0, 0] = 1
    k = 0
    for i in range(1, d):
        rest = 1.0
        for j in range(i):
            z = np.tanh(phi[k])
            L[i, j] = z * np.sqrt(rest)
            rest *= 1 - z * z
            k += 1
        L[i, i] = np.sqrt(rest)
    return L @ L.T


def main(seed, count):
    rng = np.random.default_rng(seed)
    tally = dict(proven=0, unproven=0, several=0, several_proven=0, wrong=0)
    for case in range(count):
        d = int(rng.integers(3, 5))
        n = int(rng.integers(d + 1, 40))
        A = rng.normal(size=(d, d))
        z = rng.normal(size=(n, d)) @ A.T
        z /= np.sqrt(np.mean(z * z, axis=0))
        z *= rng.choice([1.0, 0.9, 0.7, 1.2]) * np.exp(
            rng.choice([0, 0.05, 0.3]) * rng.normal(size=d)
        )
        W = z.T @ z / n

        def f(phi, W=W, d=d, n=n):
            R = matrix(phi, d)
            sign, logdet = np.linalg.slogdet(R)
            if sign <= 0 or logdet < -60:
                return 1e6
            return 0.5 * n * (logdet + np.trace(np.linalg.solve(R, W)))

        found = []
        for _ in range(12):
            r = minimize(f, rng.normal(size=d * (d - 1) // 2), method="BFGS")
            found.append((r.fun, tuple(np.round(matrix(r.x, d)[0], 2))))
        best = min(found)
        several = len({v for u, v in found if u < 1e5}) > 1
        tally["several"] += several
        res = [
            minimize(f, rng.normal(size=d * (d - 1) // 2), method="BFGS")
            for _ in range(4)
        ]
        for r in res:
            R, short = prove_correlation(z, np.ones(n), matrix(r.x, d), False)
            if short is None:
                tally["unproven"] += 1
                continue
            tally["proven"] += 1
            tally["several_proven"] += several
            sign, logdet = np.linalg.slogdet(R)
            here = 0.5 * n * (logdet + np.trace(np.linalg.solve(R, W)))
            if best[0] < here - short - 1e-9 * max(1, abs(here)):
                tally["wrong"] += 1
                print("WRONG", seed, case, best, here, short)
    print(seed, tally)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
