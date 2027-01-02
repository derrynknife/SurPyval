"""``_proof_dependence`` against its parts: random rows of every kind, each
with a range of its own ``eta``.

1. The slope and the second derivative of each row's log-likelihood at a random
   ``eta`` in its range, by differences of 60-digit values, against the ranges.
2. The bounds far out: ``crude`` and ``reach`` against the log-likelihood.

    python check_dependence.py SEED COUNT
"""

import sys

import mpmath as mp
import numpy as np
from likelihoods import C, Cu, density

from surpyval.multivariate import Frank, Gaussian
from surpyval.multivariate.parametric.copula import _proof_dependence

mp.mp.dps = 60
np.seterr(all="ignore")


class Uniform:
    def ff(self, x):
        return np.asarray(x, dtype=float)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


def frank(a, b, u, v, t):
    """The likelihood of codes ``a`` and ``b`` (0, 1 or -1), any sign of t."""
    if t < 0:  # the family seen from the side
        return frank(a, -b, u, 1 - v, -t)
    if (a, b) == (0, 0):
        return density("Frank", u, v, t)
    if a and not b:
        return frank(b, a, v, u, t)
    if not a:
        p = Cu("Frank", u, v, t)
        return p if b == -1 else 1 - p
    p = C("Frank", u, v, t)
    return {
        (-1, -1): p,
        (1, 1): 1 - u - v + p,
        (-1, 1): u - p,
        (1, -1): v - p,
    }[a, b]


def gaussian(a, b, u, v, z):
    x, y = (mp.sqrt(2) * mp.erfinv(2 * p - 1) for p in (u, v))
    if (a, b) == (0, 0):
        out = (
            mp.log(mp.cosh(z))
            - (
                (x - y) ** 2 * mp.expm1(2 * z)
                + (x + y) ** 2 * mp.expm1(-2 * z)
            )
            / 8
        )
        return mp.exp(out)
    if a and not b:
        return gaussian(b, a, v, u, z)
    if not a:
        w = y * mp.cosh(z) - x * mp.sinh(z)
        return mp.ncdf(w if b == -1 else -w)
    # (Plackett: the slope of C in rho is the density at (x, y))
    x, y, r = -a * x, -b * y, a * b * mp.tanh(z)

    def f(s):
        q = (x * x - 2 * s * x * y + y * y) / (2 * (1 - s * s))
        return mp.exp(-q) / (2 * mp.pi * mp.sqrt(1 - s * s))

    return mp.ncdf(x) * mp.ncdf(y) + mp.quad(f, [0, r / 2, r])


def main(seed, count):
    rng = np.random.default_rng(seed)
    for family, one in ((Frank, frank), (Gaussian, gaussian)):
        N = count
        u = 1 / (1 + np.exp(rng.logistic(size=(N, 2)) * rng.choice([0.5, 1])))
        c = rng.choice([0, 0, 0, 1, -1], size=(N, 2))
        out = np.full(N, np.inf)
        dims = [
            family._prepare_dim(
                Uniform(), u[:, d], c[:, d], u[:, d], u[:, d], -out, out
            )
            for d in (0, 1)
        ]
        W = np.column_stack([np.ones(N), rng.normal(size=N)])
        problem = _proof_dependence._Problem(family, dims, np.ones(N), W)
        size = 6.0 if family is Frank else 1.0
        middle = size * rng.normal(size=N)
        half = size * rng.choice([0, 0.01, 0.1, 0.5], size=N)
        lo, hi = middle - half, middle + half
        at = lo + rng.random(N) * (hi - lo)
        least, most, top = (
            r[0] for r in problem.curvature(lo[None, :], hi[None, :])
        )
        wrong = near = 0
        for i in range(N):
            h = mp.mpf(10) ** -14
            f = [
                mp.log(one(*map(int, c[i]), *map(mp.mpf, u[i]), at[i] + s * h))
                for s in (-1, 0, 1)
            ]
            d = float((f[2] - f[0]) / (2 * h))
            dd = float((f[0] - 2 * f[1] + f[2]) / h**2)
            e = 1e-8 * (1 + abs(d) + abs(dd))
            if not (least[i] - e <= d <= most[i] + e and dd <= top[i] + e):
                wrong += 1
                print("WRONG", family.name, c[i], u[i], (lo[i], hi[i]), at[i])
                print("     ", d, dd, least[i], most[i], top[i])
            near += half[i] == 0 and top[i] - dd < 1e-6 * (1 + abs(dd))
        far = 0
        S = np.linalg.inv(np.linalg.cholesky(W.T @ W)).T
        s = problem.reach(S, -30.0)
        for _ in range(count):
            g = size * rng.normal(size=2) * rng.choice([0.3, 1, 3])
            r = np.abs(g) * rng.choice([0, 0.1]) * np.abs(W)
            eta, r = W @ g, r.sum(axis=1)
            value = problem.value(g)[0]
            bound = problem.crude((eta - r)[None, :], (eta + r)[None, :])[0]
            far += value > bound
            if s is not None:
                h = rng.uniform(-1, 1, 2)
                h = h / np.abs(h).max() * s * rng.uniform(1, 1.5)
                far += problem.value(S @ h)[0] > -30.0
        print(
            f"{family.name}: {wrong} wrong of {N} ranges, {far} bounds passed; "
            f"{near} of {int((half == 0).sum())} points exact"
        )


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
