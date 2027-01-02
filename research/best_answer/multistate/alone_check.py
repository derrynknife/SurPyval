"""The data that ``competing_risks._alone.proven_none`` refuses, against a
search: no law that a climb finds is as good as one of the edge that the
argument names, and the likelihood rises along the way there. And of the data
it does not refuse while a cause alone has no best law, how many are found to
have an interior best answer.

    python alone_check.py SEED SECONDS
"""

import sys
import time

import numpy as np
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.competing_risks import _alone

G, W = np.polynomial.legendre.leggauss(40)


def log_lik(p, x, c, own):
    s, b = p[[0, 2]], np.exp(p[[1, 3]])

    def H(k, y):
        return np.exp(np.clip(b[k] * (y - s[k]), -700, 700))

    y1 = np.log(np.maximum(x[:, 0], 1e-12))
    y2 = np.log(x[:, 1])
    out = 0.0
    for i in range(len(x)):
        if c[i] == 1:
            out -= H(0, y1[i]) + H(1, y1[i])
            continue
        k = own[i]
        if c[i] == 0:
            y = y1[i]
            out += np.log(b[k]) + b[k] * (y - s[k]) - H(0, y) - H(1, y)
            continue
        # in the cause's own chance, so that a gathered law is read right
        u1, u2 = (0.0 if c[i] == -1 else H(k, y1[i])), H(k, y2[i])
        q1, q2 = -np.expm1(-u1), -np.expm1(-u2)
        if q2 - q1 <= 0:
            return -np.inf
        cuts = np.linspace(q1, q2, 9)
        total = 0.0
        for a, z in zip(cuts[:-1], cuts[1:]):
            q = 0.5 * (a + z) + 0.5 * (z - a) * G
            y = s[k] + np.log(-np.log1p(-np.minimum(q, 1 - 1e-16))) / b[k]
            total += 0.5 * (z - a) * (W @ np.exp(-H(1 - k, y)))
        if not total > 0:
            return -np.inf
        out += np.log(total)
    return out


def main(seed, seconds):
    rng = np.random.default_rng(seed)
    began, told = time.time(), [0, 0, 0, 0]
    while time.time() - began < seconds:
        m = int(rng.integers(3, 6))
        c = rng.choice([2, 2, 2, 0, 1, -1], size=m)
        lo = rng.integers(1, 8, size=m).astype(float)
        hi = lo + rng.integers(1, 5, size=m)
        x = np.column_stack([lo, np.where((c == 0) | (c == 1), lo, hi)])
        x[c == -1, 0] = 0.0
        x[c == -1, 1] = lo[c == -1]
        own = rng.integers(0, 2, size=m)
        e = np.array(
            [None if a == 1 else "ab"[k] for a, k in zip(c, own)],
            dtype=object,
        )
        if len({v for v in e if v}) < 2:
            continue
        said = [
            _alone.proven_none(
                surv.Weibull,
                _alone.seen_by(k, ["a", "b"], 0.0, x, c, np.ones(m), e, None),
                0.0,
            )
            for k in "ab"
        ]
        if not any(said):
            told[1] += 1
            continue
        told[0] += 1

        def f(p):
            if np.any(np.abs(p[[1, 3]]) > 9) or np.any(np.abs(p) > 60):
                return 1e6
            v = log_lik(p, x, c, own)
            return -v if np.isfinite(v) else 1e6

        ends = []
        for _ in range(4):
            start = np.array([1.5, 0.5, 1.5, 0.5]) + rng.normal(size=4)
            got = minimize(
                f, start, method="Nelder-Mead", options=dict(maxiter=1500)
            )
            ends.append((got.fun, *got.x))
        best = min(ends)
        # at an edge a shape is far from 1, either way
        far = max(abs(best[2]), abs(best[4]))
        told[2 if far > 3 else 3] += 1
        if far <= 3:
            print("INTERIOR?", x.tolist(), c, e, best)
    print("refused, not, run to an edge, not seen to", told)


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]))
