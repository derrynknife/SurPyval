"""Likelihoods written out by hand, and a direct search over a family.

Nothing here comes from SurPyval's likelihoods, its searches or its tests
for a maximum: it is what those are compared with. A row is a tuple:
``("e", x)`` an exact failure, ``("l", x)`` found failed by ``x``,
``("r", x)`` still running at ``x`` and ``("i", lo, hi)`` failed in
``(lo, hi]``. ``small_cases`` gives every data set of a few such rows.

``direct_search`` profiles the likelihood over one parameter that sets the
spread (a coarse grid and a golden section in the other one), over a
range so wide that its ends are the limits, and says whether the highest
point is inside the range and above both ends.
"""

from itertools import combinations_with_replacement

import numpy as np
from scipy import special

LOG_AGE = {
    "Weibull": "Gumbel",
    "LogNormal": "Normal",
    "LogLogistic": "Logistic",
}


def _normal(z):
    return -0.5 * z * z - 0.5 * np.log(2 * np.pi)


def _logistic(z):
    return -np.abs(z) - 2 * np.log1p(np.exp(-np.abs(z)))


def _sev(z):
    return z - np.exp(z)


def _sev_cdf(z):
    return np.where(z < -30, z, np.log(-np.expm1(-np.exp(z))))


#: Each standard law's log density, log cdf and log survival
_STANDARD = {
    "Normal": (
        _normal,
        special.log_ndtr,
        lambda z: special.log_ndtr(-z),
    ),
    "Logistic": (
        _logistic,
        lambda z: -np.logaddexp(0, -z),
        lambda z: -np.logaddexp(0, z),
    ),
    "Gumbel": (_sev, _sev_cdf, lambda z: -np.exp(z)),
    "GumbelLEV": (
        lambda z: _sev(-z),
        lambda z: -np.exp(-z),
        lambda z: _sev_cdf(-z),
    ),
}


def log_difference(high, low):
    """log(e^high - e^low)."""
    gap = low - high
    return high + np.where(gap < 0, np.log(-np.expm1(gap)), -np.inf)


def _sum(rows, log_f, log_cdf, log_sf):
    total = 0.0
    for kind, *at in rows:
        if kind == "e":
            total = total + log_f(*at)
        elif kind == "l":
            total = total + log_cdf(*at)
        elif kind == "r":
            total = total + log_sf(*at)
        else:
            lo, hi = at
            # From whichever tail is smaller
            total = total + np.where(
                log_cdf(lo) > -0.7,
                log_difference(log_sf(lo), log_sf(hi)),
                log_difference(log_cdf(hi), log_cdf(lo)),
            )
    return np.where(np.isnan(total), -np.inf, total)


def location_scale(family, rows, a, b):
    """The log-likelihood at z = a + b y, y the age or its log."""
    log = family in LOG_AGE
    f, cdf, sf = _STANDARD[LOG_AGE.get(family, family)]

    def y(x):
        return np.log(x) if log else x

    return _sum(
        rows,
        lambda x: f(a + b * y(x)) + np.log(b) - (y(x) if log else 0.0),
        lambda x: cdf(a + b * y(x)),
        lambda x: sf(a + b * y(x)),
    )


def gamma(rows, shape, log_rate):
    def tails(x):
        log_u = np.log(x) + log_rate
        u = np.exp(np.minimum(log_u, 700))
        small = log_u < -30
        start = shape * log_u - special.gammaln(shape + 1)
        return (
            np.where(small, start, np.log(special.gammainc(shape, u))),
            np.where(
                small,
                np.log(-np.expm1(np.minimum(start, 0))),
                np.log(special.gammaincc(shape, u)),
            ),
        )

    def log_f(x):
        log_u = np.log(x) + log_rate
        return (
            shape * log_u
            - np.exp(np.minimum(log_u, 700))
            - special.gammaln(shape)
            - np.log(x)
        )

    return _sum(rows, log_f, lambda x: tails(x)[0], lambda x: tails(x)[1])


def beta(rows, log_a, log_b):
    a, b = np.exp(log_a), np.exp(log_b)
    return _sum(
        rows,
        lambda x: (a - 1) * np.log(x)
        + (b - 1) * np.log1p(-x)
        - special.betaln(a, b),
        lambda x: np.log(special.betainc(a, b, x)),
        lambda x: np.log(special.betainc(b, a, 1 - x)),
    )


def gompertz(rows, shape, log_rate):
    def hazard_to(x):
        y = shape * x
        near = np.abs(y) < 1e-8
        rise = np.where(
            near,
            x,
            np.expm1(np.minimum(y, 700)) / np.where(near, 1.0, shape),
        )
        return np.exp(np.minimum(log_rate + np.log(rise), 700))

    return _sum(
        rows,
        lambda x: log_rate + shape * x - hazard_to(x),
        lambda x: np.log(-np.expm1(-hazard_to(x))),
        lambda x: -hazard_to(x),
    )


def _golden(f, lo, hi, grid=0, steps=42):
    """The maximum of ``f`` in [lo, hi], elementwise, bracketed on a grid
    first (a golden section alone is lost where ``f`` is -inf)."""
    lo, hi = np.broadcast_arrays(
        np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    )
    if grid:
        at = lo + (hi - lo) * np.linspace(0, 1, grid)[:, None]
        k, j = np.argmax(f(at), axis=0), np.arange(lo.size)
        lo, hi = (
            at[np.maximum(k - 1, 0), j],
            at[np.minimum(k + 1, grid - 1), j],
        )
    q = (np.sqrt(5) - 1) / 2
    c, d = hi - q * (hi - lo), lo + q * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(steps):
        left = fc >= fd
        hi, lo = np.where(left, d, hi), np.where(left, lo, c)
        c, d = (
            np.where(left, hi - q * (hi - lo), d),
            np.where(left, c, lo + q * (hi - lo)),
        )
        new = f(np.where(left, c, d))
        fc, fd = np.where(left, new, fd), np.where(left, fc, new)
    return np.maximum(fc, fd)


def _profile(family, rows, s, grid=260):
    """The log-likelihood maximised over the other parameter, at each
    ``s`` (the log of the slope b, of a shape; the Gompertz shape)."""
    ages = np.array([v for row in rows for v in row[1:]], dtype=float)
    if family == "Gamma":
        shape, log_x = np.exp(s), np.log(ages)
        lo = np.minimum(-60 / shape, -5) - max(log_x) - 5
        hi = np.log(shape + 60 + 12 * np.sqrt(shape)) - min(log_x) + 1
        return _golden(lambda r: gamma(rows, shape, r), lo, hi, grid)
    if family == "Beta":
        return _golden(lambda b: beta(rows, s, b), s - 8, s + 8, grid)
    if family == "Gompertz":
        far = 60 + np.abs(s) * max(ages)
        return _golden(lambda r: gompertz(rows, s, r), -far, far, grid)
    slope = np.exp(s)
    y = np.log(ages) if family in LOG_AGE else ages
    return _golden(
        lambda a: location_scale(family, rows, a, slope),
        -slope * max(y) - 45,
        -slope * min(y) + 45,
        grid,
    )


def whole_numbers(rows):
    """The rows of a discrete family as the law behind it reads them: an
    exact ``k`` is the interval ``(k - 1, k]``, from 0 for ``k = 1``."""
    return tuple(
        (
            row
            if row[0] != "e"
            else (("l", 1.0) if row[1] == 1 else ("i", row[1] - 1, row[1]))
        )
        for row in rows
    )


def direct_search(family, rows):
    """``(whether the highest point is inside, its log-likelihood)``."""
    if family == "DiscreteWeibull":
        family, rows = "Weibull", whole_numbers(rows)
    if family == "Gompertz":
        ages = [v for row in rows for v in row[1:]]
        w = np.exp(np.linspace(-6, 4.5, 30)) / np.mean(ages)
        s = np.concatenate([-w[::-1], [0], w])
    else:
        s = np.linspace(-9, 6, 41)
    with np.errstate(all="ignore"):
        p = _profile(family, rows, s)
        k = int(np.argmax(p))
        best = float(p[k])
        if not 0 < k < s.size - 1:
            return False, best
        inside = _golden(
            lambda t: _profile(family, rows, np.atleast_1d(t)),
            s[[k - 1]],
            s[[k + 1]],
            steps=30,
        )
    best = max(best, float(inside[0]))
    return best > max(p[0], p[-1]) + 1e-10, best


def small_cases(ages, size):
    """Every data set of ``size`` rows with these ages, repeats included."""
    kinds = [(kind, x) for kind in "elr" for x in ages]
    kinds += [
        ("i", lo, hi) for i, lo in enumerate(ages) for hi in ages[i + 1 :]
    ]
    return list(combinations_with_replacement(kinds, size))


def as_fit_data(rows):
    """``x`` and ``c`` of the rows, for ``fit``."""
    code = {"e": 0, "l": -1, "r": 1, "i": 2}
    c = [code[row[0]] for row in rows]
    if 2 in c:
        return dict(x=[[row[1], row[-1]] for row in rows], c=c)
    return dict(x=[row[1] for row in rows], c=c)
