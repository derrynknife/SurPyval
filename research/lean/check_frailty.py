"""The definitions of the Lean files on shared frailty, tried against the
package on random samples: ``mass``, ``Data.logLik`` and ``Cox.PL`` written
out here as in ``FrailtyDefinitions.lean``, ``FrailtyModels.lean``,
``FrailtyInspected.lean``, ``FrailtyCox.lean``, ``FrailtyCoxFit.lean``,
``FrailtyLate.lean`` and ``lap`` as in ``FrailtyLaplace.lean``.

    python3 research/lean/check_frailty.py
"""

import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import gammaln

import surpyval as sp
from surpyval.univariate.regression.frailty import Frailty

warnings.simplefilter("ignore")


def over_law(family, theta, lik):
    """The mean of ``lik(u)`` over the law of the frailty."""
    if theta == 0:  # the point 1
        return lik(1.0)
    nu = 1 / theta
    if family == "gamma":  # density of w = log u

        def dens(w):
            return np.exp(nu * np.log(nu) - gammaln(nu) + nu * (w - np.exp(w)))

    elif family == "lognormal":

        def dens(w):
            return np.sqrt(nu / 2 / np.pi) * np.exp(-nu * w * w / 2)

    else:

        def dens(w):
            return np.sqrt(nu / 2 / np.pi) * np.exp(
                -w / 2 - nu * (np.cosh(w) - 1)
            )

    def whole(w):
        return dens(w) * lik(np.exp(w))

    grid = np.linspace(-30, 8, 4001)
    values = np.array([whole(w) for w in grid])
    peak = grid[np.argmax(values)]
    live = grid[values > values.max() * 1e-17]
    total, _ = quad(
        whole,
        live[0] - 0.1,
        live[-1] + 0.1,
        points=[peak],
        limit=400,
        epsabs=0,
        epsrel=1e-11,
    )
    return total


def sample(rng, groups=8, size=4):
    g = np.repeat(np.arange(groups), size)
    u = rng.gamma(2, 0.5, groups)[g]
    z = rng.normal(size=(g.size, 1))
    x = (
        10
        * (rng.exponential(size=g.size) / (u * np.exp(0.4 * z[:, 0]))) ** 0.6
    )
    end = np.quantile(x, 0.8)
    return np.minimum(x, end), (x > end).astype(int), z, g


def weibull(rng, family, inspected):
    """The package's log-likelihood at its fit, and ours there."""
    x, c, z, g = sample(rng)
    pairs = None
    if inspected:
        left = 3 * np.floor(x / 3)
        pairs = np.column_stack([left, left + 3])
        known = (rng.uniform(size=x.size) < 0.3) | (c == 1)
        pairs[known] = x[known, None]
        flags = np.where(known, c, 2)
        flags = np.where(~known & (left == 0), -1, flags)
        pairs[flags == -1, 0] = pairs[flags == -1, 1]
        model = Frailty(sp.Weibull, family).fit(pairs, Z=z, c=flags, groups=g)
    else:
        flags = c
        model = Frailty(sp.Weibull, family).fit(x, Z=z, c=c, groups=g)
    alpha, b = model.dist_params
    beta = np.asarray(model.beta)
    share = np.exp(z @ beta)

    def hazard(age, i):
        return (age / alpha) ** b * share[i]

    ours = 0.0
    for group in np.unique(g):
        rows = np.flatnonzero(g == group)

        def lik(u):
            out = 1.0
            for i in rows:
                if flags[i] == 0:
                    h = hazard(x[i], i)
                    out *= u * h * np.exp(-u * h)
                elif flags[i] == 1:
                    out *= np.exp(-u * hazard(x[i], i))
                elif flags[i] == -1:
                    out *= -np.expm1(-u * hazard(pairs[i, 1], i))
                else:
                    out *= np.exp(-u * hazard(pairs[i, 0], i)) - np.exp(
                        -u * hazard(pairs[i, 1], i)
                    )
            return out

        ours += np.log(over_law(family, model.theta, lik))
    failures = flags == 0
    ours += np.sum(np.log(b / x[failures]))
    return -model.neg_ll(), ours, model.theta


def partial(x, c, z, g, beta, omega, ties):
    """``Cox.PL``, term by term."""
    eta = z @ beta + omega[g]
    total = 0.0
    for t in np.unique(x[c == 0]):
        risk, failed = x >= t, (x == t) & (c == 0)
        d = failed.sum()
        total += eta[failed].sum()
        for j in range(d):
            left = 0 if ties == "breslow" else j / d
            total -= np.log(
                np.sum((1 - left * failed[risk]) * np.exp(eta[risk]))
            )
    return total


def cox(rng, ties):
    """The differences of the criterion between two variances."""
    x, c, z, g = sample(rng)
    x = np.ceil(x)  # ties
    out = []
    for theta in (0.3, 0.9):
        model = sp.CoxFrailty.fit(
            x, Z=z, c=c, groups=g, tie_method=ties, theta=theta
        )
        nu = 1 / theta
        d = np.bincount(g, weights=c == 0)
        best = np.log([model.frailties[str(k)] for k in np.unique(g)])
        pl = partial(x, c, z, g, np.asarray(model.beta), best, ties)
        pen = np.sum(np.exp(best) - 1 - best)
        cd = (
            gammaln(d + nu)
            - gammaln(nu)
            + nu * np.log(nu)
            - (d + nu) * np.log(d + nu)
            + d
        )
        out.append((model.log_likelihood, pl - nu * pen + cd.sum()))
    (a1, b1), (a2, b2) = out
    return a2 - a1, b2 - b1


def partial_curve(x, c, z, g, beta, b, ties):
    """``info``: minus the second derivative of ``Cox.PL`` in the effects."""
    eta = np.exp(z @ beta + b[g])
    out = np.zeros((b.size, b.size))
    for t in np.unique(x[c == 0]):
        risk, failed = x >= t, (x == t) & (c == 0)
        for j in range(failed.sum()):
            left = j / failed.sum() if ties == "efron" else 0.0
            weight = np.where(risk, 1.0, 0.0) - left * failed
            part = np.bincount(g, weights=weight * eta, minlength=b.size)
            part = part / part.sum()
            out += np.diag(part) - np.outer(part, part)
    return out


def laplace(rng, ties):
    """The criterion with one random intercept: ``lap``, at the package's
    best variance, the best effects found here."""
    x, c, z, g = sample(rng)
    x = np.ceil(x)
    model = sp.CoxMixedEffects.fit(x, Z=z, c=c, groups=g, tie_method=ties)
    variance = float(model.variance_components()["variance"].iloc[0])
    k, p = g.max() + 1, z.shape[1]

    def loss(q):
        b = q[p:]
        return -partial(x, c, z, g, q[:p], b, ties) + b @ b / 2 / variance

    best = minimize(loss, np.zeros(p + k), method="BFGS", tol=1e-10)
    curve = partial_curve(x, c, z, g, best.x[:p], best.x[p:], ties)
    det = np.linalg.slogdet(np.eye(k) + variance * curve)[1]
    return model.log_likelihood, -best.fun - det / 2, variance


def late(rng, family, shaped):
    """The same with late entry by groups: ``Late.lateLik``."""
    x, c, z, g = sample(rng)
    entered = np.where(rng.uniform(size=x.size) < 0.4, 0.4 * x, 0.0)
    dist = sp.Weibull if shaped else sp.Exponential
    model = Frailty(dist, family).fit(
        x, Z=z, c=c, groups=g, tl=entered, entry_selects="groups"
    )
    if shaped:
        alpha, b = model.dist_params
        level = -b * np.log(alpha)
    else:
        b, level = 1.0, np.log(model.dist_params[0])
    # the atoms at the exits, and the lags
    atoms = np.exp(level + b * np.log(x) + z @ np.asarray(model.beta))
    there = entered > 0
    lag = np.log(x[there] / entered[there])
    entry = np.zeros(x.size)
    entry[there] = atoms[there] * np.exp(-lag * b)
    ours = np.sum(np.log(atoms[c == 0]) + np.log(b) - np.log(x[c == 0]))
    for group in np.unique(g):
        rows = g == group
        D = int(np.sum(c[rows] == 0))
        H, A = atoms[rows].sum(), entry[rows].sum()
        ours += np.log(
            over_law(family, model.theta, lambda u: u**D * np.exp(-u * H))
        )
        ours -= np.log(over_law(family, model.theta, lambda u: np.exp(-u * A)))
    return -model.neg_ll(), ours, model.theta


if __name__ == "__main__":
    rng = np.random.default_rng(20261229)
    for family in ("gamma", "lognormal", "inverse_gaussian"):
        for inspected in (False, True):
            for _ in range(3):
                theirs, ours, theta = weibull(rng, family, inspected)
                print(
                    family,
                    "inspected" if inspected else "exact",
                    round(theta, 3),
                    theirs,
                    ours,
                    f"{theirs - ours:.1e}",
                )
    for family in ("gamma", "inverse_gaussian"):
        for shaped in (True, False):
            for _ in range(2):
                theirs, ours, theta = late(rng, family, shaped)
                print(
                    family,
                    "late, Weibull" if shaped else "late, Exponential",
                    round(theta, 3),
                    theirs,
                    ours,
                    f"{theirs - ours:.1e}",
                )
    for ties in ("breslow", "efron"):
        for _ in range(3):
            theirs, ours = cox(rng, ties)
            print("cox", ties, theirs, ours, f"{theirs - ours:.1e}")
    for ties in ("breslow", "efron"):
        for _ in range(3):
            theirs, ours, variance = laplace(rng, ties)
            print(
                "laplace",
                ties,
                round(variance, 3),
                theirs,
                ours,
                f"{theirs - ours:.1e}",
            )
