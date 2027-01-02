"""Bias and spread of the Weibull regressions by moments and by spacings,
beside maximum likelihood, and the time they take.

    PYTHONPATH=. python research/regressions_by_moments/beside_likelihood.py

2,000 samples for each shape and number of units, two standard normal
covariates with the coefficients 0.5 and -0.3 (drawn afresh for each sample).
The seeds are fixed. The likelihood is maximised here by Newton's steps on the
strictly concave function of ``proofs/regressions``, checked on the first 20
samples of each against ``WeibullAFT.fit``.
"""

import time
import warnings

import numpy as np

import surpyval as sp
from surpyval.univariate.regression import _direct_moments as direct

warnings.simplefilter("ignore")
COEFS = np.array([0.5, -0.3])


def likelihood(x, Z):
    """``(shape, coefficients)`` by maximum likelihood: in ``b`` and
    ``a = b theta`` the log-likelihood is ``n log b + sum(w - e^w)``,
    ``w = b y - u'a``."""
    y = np.log(x)
    unit, spread = y.mean(), y.std()
    y = (y - unit) / spread
    U = np.column_stack([y, -np.ones(len(x)), -Z])
    t = np.r_[1.0, np.zeros(1 + Z.shape[1])]

    def value(t):
        w = U @ t
        return len(x) * np.log(t[0]) + np.sum(w - np.exp(w))

    for _ in range(100):
        e = np.exp(U @ t)
        g = U.T @ (1 - e)
        A = (U * e[:, None]).T @ U
        g[0] += len(x) / t[0]
        A[0, 0] += len(x) / t[0] ** 2
        d = np.linalg.solve(A, g)
        share, before, rise = 1.0, value(t), float(g @ d)
        while (
            t[0] + share * d[0] <= 0
            or not value(t + share * d) >= before + 0.25 * share * rise - 1e-9
        ):
            share /= 2
        t = t + share * d
        if rise < 1e-20:
            break
    # (in SurPyval's sign)
    return t[0] / spread, -t[2:] / t[0] * spread


def one(x, Z):
    n = np.ones(len(x))
    found = direct.moment_coefficients(x, Z, n)
    mom = direct.weibull_by_moments(found, n).params[1]
    mps = direct.by_spacings(found, n, sp.Weibull).params[1]
    beta, coefs = likelihood(x, Z)
    return [mom, mps, beta, *-found.theta[1:], *coefs]


def measure(runs=2000):
    print("shape  units | shape: mean / true, moments, spacings, likelihood")
    print("             | spread of the shape / true, the same three")
    print("             | spread of the coefficients, moments, likelihood")
    for i, shape in enumerate((0.7, 1.0, 2.0, 3.5)):
        for j, n in enumerate((20, 60, 200)):
            rng = np.random.default_rng([2423, 100, i, j])
            out = []
            for k in range(runs):
                Z = rng.normal(size=(n, 2))
                x = 10 * rng.weibull(shape, n) * np.exp(-Z @ COEFS)
                out.append(one(x, Z))
                if k < 20:
                    fit = sp.WeibullAFT.fit(x, Z).params
                    off = np.abs(fit[1:] / np.r_[out[-1][2], out[-1][5:7]] - 1)
                    assert np.max(off) < 1e-3, off
            out = np.array(out)
            m, s = out.mean(axis=0), out.std(axis=0)
            se = s[:3] / shape / np.sqrt(runs)
            worst = np.max(np.abs(m[3:] - np.r_[COEFS, COEFS]))
            print(
                f"{shape:5} {n:6} |",
                *(f"{v / shape:.3f}" for v in m[:3]),
                f"(+- {se.max():.3f}) |",
                *(f"{v / shape:.3f}" for v in s[:3]),
                "|",
                f"{np.sqrt(np.mean(s[3:5] ** 2)):.4f}",
                f"{np.sqrt(np.mean(s[5:7] ** 2)):.4f}",
                f"| bias of these at most {worst:.4f}",
                flush=True,
            )


def times():
    rng = np.random.default_rng([2423, 101])
    print("time of a whole fit, ms (median of 15): moments, spacings, MLE")
    for n in (60, 1000, 30000):
        Z = rng.normal(size=(n, 2))
        x = 10 * rng.weibull(2.0, n) * np.exp(-Z @ COEFS)
        row = []
        for how in ("MOM", "MPS", "MLE"):
            took = []
            for _ in range(15):
                begun = time.perf_counter()
                sp.WeibullAFT.fit(x, Z, how=how)
                took.append(time.perf_counter() - begun)
            row.append(1e3 * np.median(took))
        begun = time.perf_counter()
        for _ in range(20):
            direct.moment_coefficients(x, Z, np.ones(n))
        alone = (time.perf_counter() - begun) / 20 * 1e3
        print(n, "units:", *(f"{v:.1f}" for v in row), end="; ")
        print(f"the coefficients alone {alone:.2f}")


def many_covariates(runs=2000):
    print("shape 2, by moments, mean / true (units, covariates):")
    for j, (n, p) in enumerate(((20, 1), (20, 5), (20, 10), (60, 10))):
        rng = np.random.default_rng([2423, 102, j])
        out = []
        for _ in range(runs):
            Z = rng.normal(size=(n, p))
            out.append(np.array(one(rng.weibull(2.0, n), Z)[:3]) / 2)
        m = np.mean(out, axis=0)
        print(n, p, "moments, spacings, likelihood:", m.round(3))


if __name__ == "__main__":
    measure()
    many_covariates()
    times()
