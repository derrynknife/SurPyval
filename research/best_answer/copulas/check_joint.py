"""Margins and copula fitted together: the profile of the log-likelihood over
two Weibull margins as the copula's parameter grows, for a few exact rows.

Section 13 of ``more_series.md``: with ``N > 2 m`` rows, ``m`` the most on a
line of the logs, it falls; with three rows, of which the one off the line of
the two others is above both and near it, it rises without bound.

    python check_joint.py SEED CASES
"""

import sys

import numpy as np
from scipy.optimize import minimize

THETAS = (5.0, 1e2, 1e4, 1e6, 1e8, 1e10)


def log_c(name, a, b, t):
    """The log density at ``-log u = a``, ``-log v = b``: the Clayton's, or the
    Joe's seen from the other corner."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    q = np.log1p(np.exp(-t * (hi - lo)) - np.exp(-t * hi))
    if name == "Clayton":
        return np.log1p(t) + lo - t * (hi - lo) - (2 + 1 / t) * q
    A = np.exp(q - t * lo)
    return -(t - 1) * (hi - lo) + (1 / t - 2) * q + np.log(A + t - 1)


def loglik(name, p, y, t):
    z = (y - p[:2]) / np.exp(p[2:])
    H = np.exp(z)
    logf = np.sum(z - H - p[2:])
    if name == "Clayton":
        a = -np.log(-np.expm1(-H))
        return logf + np.sum(log_c(name, a[:, 0], a[:, 1], t))
    # (Joe: x = -log(1 - u) is the cumulative hazard)
    return logf + np.sum(log_c(name, H[:, 0], H[:, 1], t))


def profile(name, y, rng):
    out, starts = [], []
    b = (y[1, 1] - y[0, 1]) / (y[1, 0] - y[0, 0])
    for s in (1.0, 0.5, 0.25, 0.12):
        # (margins that put the first two rows on the line)
        mu = y[:2, 0].mean() + rng.normal() * s
        starts.append(
            [mu, y[0, 1] + b * (mu - y[0, 0]), np.log(s), np.log(s * abs(b))]
        )
    for t in THETAS:
        best = None
        # (and the odd row where 1 - u is 1/theta: z = log log theta)
        far = [
            [y[2, 0] - s * z, y[2, 0] - s * z, np.log(s), np.log(s)]
            for s in (1.0, 0.5, 0.3)
            for z in [np.log(np.log(t))]
        ]
        for p in [*starts, *far]:
            found = minimize(
                lambda p: -np.nan_to_num(loglik(name, p, y, t), nan=-1e300),
                p,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 4000},
            )
            if best is None or found.fun < best.fun:
                best = found
        starts = [best.x, *starts[-3:]]
        out.append(-best.fun)
    return out


def main(seed, cases):
    rng = np.random.default_rng(seed)
    with np.errstate(all="ignore"):
        for name in ("Clayton", "Joe"):
            y = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.05]])
            if name == "Joe":
                y = -y  # (its other corner: small probabilities)
            values = profile(name, y, rng)
            print(
                f"{name}, 3 rows, the odd one out beyond both, near the line:"
            )
            print("   ", np.round(values, 2))
            for _ in range(cases):
                y = np.sort(rng.normal(size=(6, 2)), axis=0)
                y += 0.05 * rng.normal(size=y.shape)
                values = profile(name, y, rng)
                print(f"{name}, 6 rows, no three on a line:")
                print("   ", np.round(values, 2))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
