"""The Gaussian copula with censored rows (``_proof_gaussian``), against
quadrature of its own.

1. The lemma: the second derivative of a censored row's log-likelihood along a
   line of correlation matrices, against half of ``tr M^2``; how near it comes.
2. The bound on every matrix as good as the fit: random matrices, and climbs
   from random starts; none may be higher than the fit by more than the proof
   says, and none as good may have an eigenvalue of ``R^-1 W`` below ``m_0``.

    python check_censored_gaussian.py SEED LINES SAMPLES
"""

import sys
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr, ndtri

from surpyval.multivariate import Gaussian
from surpyval.multivariate.parametric.copula import _proof_gaussian

warnings.simplefilter("ignore")
np.seterr(all="ignore")
NODES, WEIGHTS = np.polynomial.legendre.leggauss(300)


class Uniform:
    def ff(self, x):
        return np.asarray(x, dtype=float)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


def row(R, z, c):
    """The log copula likelihood of one row, up to two series censored."""
    O, C = np.flatnonzero(c == 0), np.flatnonzero(c != 0)
    out, mean, V = 0.0, np.zeros(C.size), R[np.ix_(C, C)]
    if O.size:
        S = R[np.ix_(O, O)]
        out = -0.5 * np.linalg.slogdet(S)[1]
        out += 0.5 * (z[O] @ z[O] - z[O] @ np.linalg.solve(S, z[O]))
        K = np.linalg.solve(S, R[np.ix_(O, C)]).T
        mean, V = K @ z[O], V - K @ R[np.ix_(O, C)]
    if not C.size:
        return out
    side = -c[C].astype(float)  # (1 for below, -1 for above)
    at = side * (z[C] - mean)
    if C.size == 1:
        return out + log_ndtr(at[0] / np.sqrt(V[0, 0]))
    s = np.sqrt(np.diag(V))
    rho = side[0] * side[1] * V[0, 1] / (s[0] * s[1])
    a, b = at / s
    lo = min(a - 12.0, -12.0)
    x = lo + 0.5 * (a - lo) * (NODES + 1.0)
    f = log_ndtr((b - rho * x) / np.sqrt(1 - rho**2)) - 0.5 * x * x
    m = f.max()
    return (
        out
        + m
        + np.log(0.5 * (a - lo) * WEIGHTS @ np.exp(f - m) / np.sqrt(2 * np.pi))
    )


def correlation(rng, D):
    A = rng.normal(size=(D, D + int(rng.integers(0, 4))))
    S = A @ A.T
    s = np.sqrt(np.diag(S))
    return S / np.outer(s, s)


def lemma(rng, count):
    worst = -np.inf
    for _ in range(count):
        D = int(rng.integers(2, 5))
        R = correlation(rng, D)
        if np.linalg.eigvalsh(R)[0] < 0.02:
            continue
        E = rng.normal(size=(D, D))
        E = E + E.T
        np.fill_diagonal(E, 0.0)
        w, Q = np.linalg.eigh(R)
        half = Q @ np.diag(w**-0.5) @ Q.T
        M = half @ E @ half
        E = E / np.sqrt(np.sum(M * M))  # (so that tr M^2 = 1)
        c = np.zeros(D, dtype=int)
        c[rng.permutation(D)[: rng.integers(1, 3)]] = rng.choice([-1, 1])
        z = rng.normal(size=D) * rng.choice([0.5, 1, 3])
        h = 3e-3
        a, b, d = (row(R + s * h * E, z, c) for s in (-1, 0, 1))
        worst = max(worst, (a - 2 * b + d) / h**2)
    print(f"(log P)'' over tr M^2: at most {worst:.4f} (the lemma: 0.5)")


def samples(rng, count):
    proven = wrong = 0
    for case in range(count):
        D = int(rng.integers(3, 5))
        N = int(rng.integers(40, 120))
        R = correlation(rng, D)
        z = rng.multivariate_normal(np.zeros(D), R, size=N)
        u = ndtr(z)
        c = np.zeros((N, D), dtype=int)
        some = rng.permutation(N)[: int(rng.integers(1, 5))]
        for i in some:
            on = rng.permutation(D)[: rng.integers(1, 3)]
            c[i, on] = rng.choice([-1, 1], size=on.size)
        margins = [Uniform()] * D
        model = Gaussian.fit(u, c=c, margins=margins)
        family = model.copula
        dims = family._prepared(margins, model.data)
        at, gap = _proof_gaussian.prove(
            family, dims, model.data.n, model.params
        )
        if gap is None:
            continue
        proven += 1
        rows = _proof_gaussian.Rows(dims, model.data.n)
        x = np.column_stack([ndtri(d["u"]) for d in dims])
        codes, n = model.data.c, model.data.n

        def value(r):
            S = family.correlation(*r)
            if np.linalg.eigvalsh(S)[0] < 1e-6:
                return -np.inf
            return sum(k * row(S, a, b) for k, a, b in zip(n, x, codes))

        best = value(at)
        least = 0.5 * (1.0 + rows.C / rows.N)
        for _ in range(3):
            S = correlation(rng, D)
            r = np.array([S[i, j] for i, j in family.pairs])
            found = minimize(
                lambda r: -value(r),
                r,
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 150},
            )
            if -found.fun > best + gap + 1e-7:
                wrong += 1
                print("HIGHER", case, -found.fun - best)
        for _ in range(60):
            # (near the best, where matrices as good as it are)
            step = rng.normal(size=at.size) * rng.choice([1e-5, 1e-3, 0.1])
            if value(at + step) >= best:
                S = family.correlation(*(at + step))
                if (
                    np.linalg.eigvals(np.linalg.solve(S, rows.W)).real.min()
                    < least
                ):
                    wrong += 1
                    print("OUTSIDE", case)
    print(f"samples: {proven} proven of {count}, {wrong} wrong")


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]))
    lemma(rng, int(sys.argv[2]))
    samples(rng, int(sys.argv[3]))
