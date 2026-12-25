"""The Royston-Parmar splines and the additive hazards model with a
constant baseline are "verified" where they are proven to be at the maximum
of their likelihood, to within 1e-6, over every parameter value there is
(``concave.spline_coordinates``, ``concave.rate_coordinates``).

The likelihoods here are written apart from the package's, in 40 digits."""

import warnings

import mpmath as mp
import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as surv
from surpyval.tests.univariate.regression._exact_rise import rise_near
from surpyval.utils.maximum_proof import PROVEN_WITHIN

INF = float("inf")


def quiet(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


# -- the likelihoods ----------------------------------------------------------


def spline(x, knots, gamma, exact=mp):
    """The restricted cubic spline and its slope, in ``y = log x``
    (Durrleman and Simon 1989)."""
    y = exact.log(x)
    first, last = knots[0], knots[-1]
    value, slope = gamma[0] + gamma[1] * y, gamma[1]
    for k, g in zip(knots[1:-1], gamma[2:]):
        share = (last - k) / (last - first)
        for at, w in ((k, 1), (first, -share), (last, share - 1)):
            up = (y - at) * (y > at)
            value = value + g * w * up**3
            slope = slope + 3 * g * w * up**2
    return value, slope


def _tails(scale, eta):
    """``S`` and the density in ``eta``."""
    if scale == "hazard":
        return mp.exp(-mp.exp(eta)), mp.exp(eta - mp.exp(eta))
    if scale == "odds":
        s = 1 / (1 + mp.exp(eta))
        return s, s * (1 - s)
    return mp.ncdf(-eta), mp.npdf(eta)


def spline_likelihood(scale, knots, rows, gamma, beta):
    """``rows`` are ``(low, high, c, z, opens)``."""
    out = mp.mpf(0)
    for low, high, c, z, opens in rows:
        shift = mp.fsum(b * v for b, v in zip(beta, z))

        def sf(x):
            return _tails(scale, spline(x, knots, gamma)[0] + shift)[0]

        if c == 0:
            value, slope = spline(low, knots, gamma)
            if not slope > 0:
                return -mp.inf
            out += mp.log(_tails(scale, value + shift)[1] * slope / low)
        elif c == 1:
            out += mp.log(sf(low))
        elif c == -1:
            out += mp.log(1 - sf(low))
        else:
            out += mp.log(sf(low) - sf(high))
        if opens > 0:
            out -= mp.log(sf(opens))
    return out


def rate_likelihood(rows, rate, beta):
    """``rows`` are ``(low, high, c, z, opens, closes)``."""
    out = mp.mpf(0)
    for low, high, c, z, opens, closes in rows:
        h = rate + mp.fsum(b * v for b, v in zip(beta, z))

        def sf(x):
            return mp.mpf(0) if x == mp.inf else mp.exp(-h * x)

        if c == 0:
            out += mp.log(h) - h * low
        else:
            start = opens if c == -1 else low
            end = closes if c == 1 else high
            out += mp.log(sf(start) - sf(end))
        if opens > 0 or closes < mp.inf:
            out -= mp.log(sf(opens) - sf(closes))
    return out


# -- the samples --------------------------------------------------------------

CODES = {"exact": [0], "right": [0, 0, 1], "any": [0, 0, 1, -1, 2]}


def sample(rng, kind, n, p, windows=()):
    """``(x, Z, c, keywords, rows)`` of ages about 10."""
    Z = np.where(
        rng.random(p) < 0.5,
        rng.normal(size=(n, p)).round(2),
        rng.integers(0, 2, (n, p)),
    )
    x = np.ceil(100 * rng.weibull(1.5, n) * np.exp(-0.3 * Z.sum(axis=1)))
    x = (x + 5.0) / 10.0
    c = rng.choice(CODES[kind], n)
    c[:6] = 0
    high = np.where(c == 2, x + rng.integers(1, 9, n), x)
    opens, closes = np.zeros(n), np.full(n, INF)
    kwargs = {}
    if "entry" in windows:
        opens = np.floor(10 * x * rng.uniform(0, 0.9, n)) / 10
        kwargs["tl"] = opens
    if "end" in windows:
        closes = high + rng.integers(4, 40, n)
        kwargs["tr"] = closes
    rows = [
        (
            *(mp.mpf(float(v)) for v in (x[i], high[i])),
            int(c[i]),
            [mp.mpf(float(v)) for v in Z[i]],
            mp.mpf(float(opens[i])),
            mp.mpf(float(closes[i])),
        )
        for i in range(n)
    ]
    return np.c_[x, high] if np.any(c == 2) else x, Z, c, kwargs, rows


def short_by(model, likelihood):
    """How far the fit is below the maximum next to it, in 40 digits."""
    with mp.workdps(40):
        V = np.asarray(model.covariance(), dtype=float)
        size = np.sqrt(np.diag(V))
        L = size[:, None] * np.linalg.cholesky(V / np.outer(size, size))
        d = len(L)
        start = [mp.mpf(float(v)) for v in model.params]
        root = [[mp.mpf(float(v)) for v in row] for row in L]

        def fun(u):
            return likelihood(
                [
                    a + mp.fsum(r * v for r, v in zip(row, u))
                    for a, row in zip(start, root)
                ]
            )

        return rise_near(fun, d)


# -- splines ------------------------------------------------------------------


def fit_spline(rng, scale, df, p, kind, n, late=False):
    """The fit, and its likelihood as a function of all its parameters."""
    x, Z, c, kwargs, rows = sample(
        rng, kind, n, max(p, 1), ("entry",) if late else ()
    )
    rows = [row[:5] for row in rows]
    if p:
        fitter = surv.RoystonParmarRegression(df, scale)
        m = quiet(fitter.fit, x, Z, c=c, **kwargs)
        knots, sign = m.distribution.knots, 1 if scale == "hazard" else -1
    else:
        m = quiet(surv.RoystonParmar.fit, x, c, df=df, scale=scale, **kwargs)
        rows = [(*row[:3], [], row[4]) for row in rows]
        knots, sign = m.knots, 1
    knots = [mp.mpf(float(k)) for k in knots]
    k = len(knots)

    def likelihood(q):
        return spline_likelihood(
            scale, knots, rows, q[:k], [sign * b for b in q[k:]]
        )

    return m, likelihood


def rises(m):
    """Whether the fitted spline rises everywhere, on a fine grid."""
    knots = m.knots if hasattr(m, "knots") else m.distribution.knots
    y = np.linspace(knots[0] - 1, knots[-1] + 1, 4001)
    slope = spline(np.exp(y), knots, m.params[: len(knots)], np)[1]
    return bool(np.min(slope) > 0)
