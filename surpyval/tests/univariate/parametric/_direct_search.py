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
from scipy import optimize, special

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


# -- families searched over two parameters, s and t, whose ranges reach
# -- every edge (`_PLANES`), or over one (`_LINES`)


def _birnbaum_saunders(rows, s, t):
    u, v = np.exp(s), np.exp(t)

    def z(x):
        return u * np.sqrt(x) - v / np.sqrt(x)

    return _sum(
        rows,
        lambda x: _normal(z(x))
        + np.log(u / (2 * np.sqrt(x)) + v / (2 * x**1.5)),
        lambda x: special.log_ndtr(z(x)),
        lambda x: special.log_ndtr(-z(x)),
    )


def _inverse_gaussian(rows, s, t):
    nu, h = np.exp(s), np.exp(t)

    def parts(x):
        return (
            nu * np.sqrt(x) - h / np.sqrt(x),
            2 * nu * h + special.log_ndtr(-nu * np.sqrt(x) - h / np.sqrt(x)),
        )

    def cdf(x):
        z, other = parts(x)
        return np.logaddexp(special.log_ndtr(z), other)

    def sf(x):
        z, other = parts(x)
        return log_difference(special.log_ndtr(-z), other)

    return _sum(
        rows,
        lambda x: t
        - 0.5 * np.log(2 * np.pi)
        - 1.5 * np.log(x)
        - (nu * x - h) ** 2 / (2 * x),
        cdf,
        sf,
    )


def _two_stages(rows, s, t):
    # The rates e^t and e^(t + |s|)
    slow = np.exp(t)

    def rise(x):
        y = slow * np.expm1(np.abs(s)) * x
        return np.where(
            y < 1e-9, 1 - y / 2, -np.expm1(-y) / np.where(y == 0, 1, y)
        )

    def sf(x):
        return -slow * x + np.log1p(slow * x * rise(x))

    return _sum(
        rows,
        lambda x: 2 * t + np.abs(s) + np.log(x) - slow * x + np.log(rise(x)),
        lambda x: np.log(-np.expm1(sf(x))),
        sf,
    )


def _negative_binomial(rows, s, t):
    # r = e^s and P(K = 1) = p^r = exp(-e^t)
    r, y = np.exp(s), np.exp(t)
    p, q = np.exp(-y / r), -np.expm1(-y / r)

    def sf(k):
        if k == 0:
            return np.ones_like(q)
        # q rounds to 1 for a small p, and p itself underflows, where
        # P(K <= k) is its first term, p^r / (r B)
        first = np.exp(-y - s - special.betaln(r, k))
        cdf = np.where(p < 1e-200, first, special.betainc(r, k, p))
        return np.where(p < 1e-3, 1 - cdf, special.betainc(k, r, q))

    def log_f(k):
        j = k - 1.0
        return (
            special.gammaln(j + r)
            - special.gammaln(r)
            - special.gammaln(j + 1)
            - y
            + (j * np.log(q) if j else 0.0)
        )

    return _sum(
        rows,
        log_f,
        lambda k: np.log1p(-sf(k)),
        lambda k: np.log(sf(k)),
    )


def _beta_geometric(rows, s, t):
    # a + b = e^s and a / (a + b) = 1 / (1 + e^-t)
    whole = np.exp(s)
    a = whole * special.expit(t)

    def sf(k):
        return sum(
            (np.log1p(-a / (whole + i)) for i in range(int(k))),
            np.zeros(np.broadcast(s, t).shape),
        )

    return _sum(
        rows,
        lambda k: sf(k - 1) + np.log(a / (whole + k - 1)),
        lambda k: np.log(-np.expm1(sf(k))),
        sf,
    )


#: The likelihood, and the ranges of s and of t (in units of the ages'
#: middle for the continuous families)
_PLANES = {
    "BirnbaumSaunders": (_birnbaum_saunders, (-9, 5), (-9, 7.5)),
    "InverseGaussian": (_inverse_gaussian, (-12, 5), (-9, 7.5)),
    "Hypoexponential": (_two_stages, (-12, 12), (-12, 4)),
    "NegativeBinomial": (_negative_binomial, (-8, 10), (-12, 4.5)),
    "BetaGeometric": (_beta_geometric, (-9, 11), (-13, 13)),
}


_LINES = ("Exponential", "Rayleigh", "Poisson", "Geometric")


def _scaled(rows, unit):
    return tuple((row[0], *(v / unit for v in row[1:])) for row in rows)


def _search_plane(family, rows):
    f, s_range, t_range = _PLANES[family]
    unit = 1.0
    if family in ("BirnbaumSaunders", "InverseGaussian", "Hypoexponential"):
        unit = float(np.exp(np.mean([np.log(v) for r in rows for v in r[1:]])))
        rows = _scaled(rows, unit)
    s = np.linspace(*s_range, 45)

    def over_t(at):
        return _golden(lambda t: f(rows, at, t), *t_range, 160, like=at)

    def over_s(at, lo, hi):
        return _golden(lambda s: f(rows, s, at), lo, hi, 160)

    p = over_t(s)
    k = int(np.argmax(p))
    # Every side of the range is a limit
    ends = np.array(t_range, dtype=float)
    sides = max(
        p[0], p[-1], float(np.max(over_s(ends, np.full(2, s[0]), s[-1])))
    )
    best = float(p[k])
    if 0 < k < s.size - 1:
        t = np.linspace(*t_range, 300)
        start = [s[k], t[int(np.argmax(f(rows, np.full(300, s[k]), t)))]]

        def loss(at):
            if not t_range[0] <= at[1] <= t_range[1]:
                return np.inf
            return -float(f(rows, np.array(at[0]), np.array(at[1])))

        found = optimize.minimize(
            loss,
            start,
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-13, maxiter=2000),
        )
        best = max(best, -found.fun)
    # A density is that of the scaled time
    best -= sum(np.log(unit) for row in rows if row[0] == "e")
    sides -= sum(np.log(unit) for row in rows if row[0] == "e")
    return best > sides + 1e-9, best


def _search_line(family, rows):
    """The families of one parameter, which only moves the mass."""

    def f(t):
        rate = np.exp(t)
        if family == "Poisson":
            return _sum(
                rows,
                lambda k: special.xlogy(k, rate)
                - rate
                - special.gammaln(k + 1),
                lambda k: np.log(special.gammaincc(k + 1, rate)),
                lambda k: np.log(special.gammainc(k + 1, rate)),
            )
        if family == "Geometric":
            return _sum(
                rows,
                lambda k: np.log(-np.expm1(-rate)) - rate * (k - 1),
                lambda k: np.log(-np.expm1(-rate * k)),
                lambda k: -rate * k,
            )
        power = 2.0 if family == "Rayleigh" else 1.0
        return _sum(
            rows,
            lambda x: t + np.log(power * x ** (power - 1)) - rate * x**power,
            lambda x: np.log(-np.expm1(-rate * x**power)),
            lambda x: -rate * x**power,
        )

    t = np.linspace(-14, 7, 200)
    p = np.broadcast_to(f(t), t.shape)
    k = int(np.argmax(p))
    if not 0 < k < t.size - 1:
        return False, float(p[k])
    best = float(_golden(f, t[[k - 1]], t[[k + 1]])[0])
    return best > max(p[0], p[-1]) + 1e-10, best


def _golden(f, lo, hi, grid=0, steps=42, like=None):
    """The maximum of ``f`` in [lo, hi], elementwise, bracketed on a grid
    first (a golden section alone is lost where ``f`` is -inf)."""
    lo, hi = np.broadcast_arrays(
        np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    )
    if like is not None:
        lo, hi = lo + 0 * like, hi + 0 * like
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
    if family in _PLANES or family in _LINES:
        search = _search_plane if family in _PLANES else _search_line
        with np.errstate(all="ignore"):
            return search(family, rows)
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
