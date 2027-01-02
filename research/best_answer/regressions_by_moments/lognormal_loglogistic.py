"""LogNormal and LogLogistic accelerated lives by moments and by spacings, beside
maximum likelihood, on random samples.

    python lognormal_loglogistic.py [SAMPLES]

Ages x = exp(eta) T, eta = 1 + 0.7 z1 - 0.4 z2, z1 a group and z2 a normal
number. For each law and size: the mean error and the spread of the estimate of the
coefficient of z2 and of the second parameter (sigma, or the log of the shape), by

- MLE, both laws by Newton's steps on the concave likelihood;
- MOM: the coefficients from the means, the second parameter from the spread;
- MPS: coefficients from the means, then the one-sample fit by spacings;
- MPS+: coefficients by least squares on the log ages, then the same.

The seeds were set before any result was seen."""

import sys

import numpy as np
from scipy.special import expit

import surpyval as sp
from surpyval.univariate.parametric.fitters.direct_moments_and_spacings import (
    loglogistic_moments,
)

TRUE = np.array([1.0, 0.7, -0.4])


def climb(f, t, steps=200):
    """Newton's steps down the convex ``f`` (value, slope, bend) from ``t``."""
    v, g, H = f(t)
    for _ in range(steps):
        d = -np.linalg.solve(H, g)
        if -g @ d < 1e-22 * max(1.0, abs(v)):
            return t + d
        s = 1.0
        while s > 1e-12:
            new = f(t + s * d)
            if new[0] <= v + 0.25 * s * (g @ d) + 1e-14 * abs(v):
                break
            s /= 2
        t, (v, g, H) = t + s * d, new
    return t


def by_means(X, x):
    """The coefficients that make the ages over their fitted means average 1 and
    be uncorrelated with every column."""

    def f(t):
        with np.errstate(over="ignore"):
            r = x * np.exp(-X @ t)
        if not np.all(np.isfinite(r)):
            return np.inf, t, np.eye(t.size)
        return np.sum(X @ t + r), X.T @ (1 - r), (X.T * r) @ X

    start = np.zeros(X.shape[1])
    start[0] = np.log(np.mean(x))
    return climb(f, start)


def by_logs(X, x):
    return np.linalg.lstsq(X, np.log(x), rcond=None)[0]


def logistic_mle(X, x):
    """The coefficients and the shape: (shape * coefficients, log-free shape)."""
    y = np.log(x)
    A = np.column_stack([-X, y])

    def f(t):
        b = t[-1]
        if not b > 0:
            return np.inf, t, np.eye(t.size)
        z = A @ t
        F = expit(z)
        g = A.T @ (2 * F - 1)
        g[-1] -= y.size / b
        H = (A.T * (2 * F * (1 - F))) @ A
        H[-1, -1] += y.size / b**2
        return np.sum(2 * np.logaddexp(0, z) - z) - y.size * np.log(b), g, H

    start = by_logs(X, x)
    b = np.pi / np.sqrt(3) / np.std(y - X @ start)
    t = climb(f, np.r_[start * b, b])
    return t[:-1] / t[-1], t[-1]


def one(law, X, x):
    """The estimates of one sample: the coefficient of z2 and the second one."""
    out = []
    means, logs = by_means(X, x), by_logs(X, x)
    if law == "LogNormal":
        out.append((logs[2], np.std(np.log(x) - X @ logs)))
    else:
        t, b = logistic_mle(X, x)
        out.append((t[2], np.log(b)))
    spread = np.mean((x * np.exp(-X @ means) - 1) ** 2)
    if law == "LogNormal":
        out.append((means[2], np.sqrt(np.log1p(spread))))
    else:
        out.append(
            (means[2], np.log(loglogistic_moments(1.0, spread).ravel()[-1]))
        )
    for t in (means, logs):
        at0 = x * np.exp(-X[:, 1:] @ t[1:])
        fit = getattr(sp, law).fit(at0, how="MPS")
        second = fit.params[1]
        out.append((t[2], second if law == "LogNormal" else np.log(second)))
    return out


def main(samples):
    print(f"{samples} samples; mean error, spread (standard deviation)")
    print(
        "law        second   n   method  coefficient of z2   second parameter"
    )
    for law, seconds in (
        ("LogNormal", (0.5, 1.0, 2.0)),
        ("LogLogistic", (0.8, 1.5, 3.0, 6.0)),
    ):
        for second in seconds:
            for n in (20, 60, 200):
                rng = np.random.default_rng([2423, int(10 * second), n])
                found = []
                for _ in range(samples):
                    X = np.c_[np.ones(n), np.arange(n) % 2, rng.normal(size=n)]
                    if law == "LogNormal":
                        e = second * rng.normal(size=n)
                    else:
                        e = rng.logistic(size=n) / second
                    found.append(one(law, X, np.exp(X @ TRUE + e)))
                found = np.array(found) - np.array(
                    [TRUE[2], second if law == "LogNormal" else np.log(second)]
                )
                for j, name in enumerate(("MLE", "MOM", "MPS", "MPS+")):
                    m, s = found[:, j].mean(0), found[:, j].std(0)
                    print(
                        f"{law:12}{second:4} {n:4}   {name:5} "
                        f"{m[0]:8.3f} {s[0]:7.3f}   {m[1]:8.3f} {s[1]:7.3f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
