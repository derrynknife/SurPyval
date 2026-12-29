r"""The simpler laws at the edges of a family, and the slope from them.

Some families turn into a simpler law as their parameters run off: an
InverseGaussian with an infinite mean, a NegativeBinomial that is a
Poisson. Where every other way out loses the whole likelihood, there is a
maximum if the likelihood rises from each such law: then some member
beats them all. Each function here fits the one number of a simpler law
(its log-likelihood is concave in it, or in its log) and says whether the
likelihood rises from there, for rows read as ranges of failure times
(``_maximum_exists.Ranges``).

- *BirnbaumSaunders*, :math:`F(x) = \Phi(u\sqrt x - v/\sqrt x)` with
  :math:`u = 1/(\alpha\sqrt\beta)` and :math:`v = \sqrt\beta/\alpha`: the
  edges :math:`u = 0`, where half of the units never fail, and
  :math:`v = 0`, where half fail at once (the first edge again for the
  times :math:`1/x`). The log-likelihood is concave in ``(u, v)``, so
  there is a maximum exactly when it rises from both.
- *InverseGaussian*, with :math:`\nu = \sqrt\lambda/\mu` and
  :math:`h = \sqrt\lambda`: at an infinite mean (:math:`\nu = 0`),
  :math:`F(x) = 2\Phi(-h/\sqrt x)` and :math:`\partial F/\partial\nu =
  h F`, so each failure, however it is censored, adds ``h`` to the slope
  and a unit still running takes away ``h F / (1 - F)``.
- *NegativeBinomial* at the Poisson (of ``k - 1``, mean ``m``), and
  *BetaGeometric* at the Geometric (``p``, ``q = 1 - p``): the slope in
  the dispersion is, up to a constant, the sum over the rows of the mean
  of ``w(k)`` given the row, ``w = (k - 1 - m)^2 - (k - 1)`` for the one
  and ``(k - 1)(k - 2)/q^2 - 2(k - 1)/(p q)`` for the other. Partial sums
  of ``w`` times the mass are ``m (m - j) f(j)`` to ``j = k - 1`` for the
  Poisson and ``-k (k - 1) q^(k - 2)`` for the Geometric.
- Both also tend to a law under which a share of the units fails at 1 and
  the rest never. It matters where no unit is known to have failed after
  1, and the likelihood rises from it where the units found failed have a
  higher mean ``1 + 1/2 + ... + 1/(k - 1)`` than those still running.

The same laws, and the two that most families tend to (all of the mass at
one age, and the same chance of failure at every age), are limits of a
least-squares fit too (:func:`least_squares_limit`).

A limited failure population runs to another kind of law, whose units
fail at one age or never (:func:`one_step`).
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import optimize, special

from surpyval.utils.own_law import known_class

if TYPE_CHECKING:
    from ._maximum_exists import Ranges

#: A slope within this share of its terms' sizes is rounding, and none
_NO_SLOPE = 1e-11
_LOG_2PI = float(np.log(2 * np.pi))
#: The logs of the numbers searched reach this far either side of 0
_FAR = 300.0


class Edge(NamedTuple):
    """A family's simpler law fitted to the rows."""

    log_likelihood: float
    #: Whether the family's likelihood rises from it; ``None`` where that is
    #: within rounding, and only a "no" refuses the data
    rises: bool | None
    #: The one number of the simpler law
    value: float


def _rises(terms: npt.NDArray) -> bool | None:
    """Whether the terms of a slope sum to more than 0; ``None`` where the
    sum is within rounding of it. (Terms that cancel are no proof of 0: they
    are rounded.)"""
    total, rounding = np.sum(terms), _NO_SLOPE * np.sum(np.abs(terms))
    return None if abs(total) <= rounding else bool(total > 0)


def _peak(slope: Callable[[float], float], start: float) -> float:
    """The positive number at which a function with one peak has it, from
    the sign of its ``slope``; next to 0 where it falls all the way."""
    lo = hi = float(np.log(start))
    step = 1.0
    while slope(np.exp(hi)) > 0 and hi < _FAR:
        lo, hi, step = hi, min(hi + step, _FAR), 2 * step
    step = 1.0
    while slope(np.exp(lo)) <= 0:
        if lo == -_FAR:
            return float(np.exp(lo))
        hi, lo, step = lo, max(lo - step, -_FAR), 2 * step
    root = optimize.brentq(
        lambda s: slope(np.exp(s)), lo, hi, xtol=1e-14, rtol=1e-14
    )
    return float(np.exp(root))


def _log_density(z: npt.NDArray) -> npt.NDArray:
    """The log of the standard Normal's density."""
    return -0.5 * z**2 - 0.5 * np.log(2 * np.pi)


def _log_diff(high: npt.NDArray, low: npt.NDArray) -> npt.NDArray:
    """log(e^high - e^low)."""
    return high + np.log(-np.expm1(low - high))


class _Rows(NamedTuple):
    """The ranges sorted by kind: the ages (or the ends of the
    intervals), each with its weight."""

    exact: npt.NDArray
    n_exact: npt.NDArray
    left: npt.NDArray
    n_left: npt.NDArray
    right: npt.NDArray
    n_right: npt.NDArray
    lo: npt.NDArray
    hi: npt.NDArray
    n_between: npt.NDArray


def _by_kind(rows: Ranges) -> _Rows:
    left, right = np.isneginf(rows.start), np.isposinf(rows.end)
    exact = rows.start == rows.end
    between = ~(left | right | exact)
    return _Rows(
        rows.end[exact],
        rows.weight[exact],
        rows.end[left],
        rows.weight[left],
        rows.start[right],
        rows.weight[right],
        rows.start[between],
        rows.end[between],
        rows.weight[between],
    )


# -- BirnbaumSaunders and InverseGaussian ------------------------------------


def half_never_fail(rows: Ranges) -> Edge:
    """The BirnbaumSaunders' edge ``F(x) = Phi(-v / sqrt(x))``."""
    r = _by_kind(rows)

    def parts(v: float) -> tuple[npt.NDArray, npt.NDArray, float]:
        """The terms of the slopes in ``v`` and in ``u``, and the
        log-likelihood."""
        with np.errstate(all="ignore"):
            z_l, z_r = -v / np.sqrt(r.left), -v / np.sqrt(r.right)
            z_lo, z_hi = -v / np.sqrt(r.lo), -v / np.sqrt(r.hi)
            log_l, log_r = special.log_ndtr(z_l), special.log_ndtr(-z_r)
            log_b = _log_diff(special.log_ndtr(z_hi), special.log_ndtr(z_lo))
            f_l = np.exp(_log_density(z_l) - log_l)
            f_r = np.exp(_log_density(z_r) - log_r)
            f_lo = np.exp(_log_density(z_lo) - log_b)
            f_hi = np.exp(_log_density(z_hi) - log_b)
            in_v = np.concatenate(
                [
                    r.n_exact * (1 / v - v / r.exact),
                    -r.n_left * f_l / np.sqrt(r.left),
                    r.n_right * f_r / np.sqrt(r.right),
                    r.n_between
                    * (f_lo / np.sqrt(r.lo) - f_hi / np.sqrt(r.hi)),
                ]
            )
            in_u = np.concatenate(
                [
                    r.n_exact * (v + r.exact / v),
                    r.n_left * f_l * np.sqrt(r.left),
                    -r.n_right * f_r * np.sqrt(r.right),
                    r.n_between
                    * (f_hi * np.sqrt(r.hi) - f_lo * np.sqrt(r.lo)),
                ]
            )
            ll = (
                np.sum(
                    r.n_exact
                    * (
                        _log_density(-v / np.sqrt(r.exact))
                        + np.log(v / 2)
                        - 1.5 * np.log(r.exact)
                    )
                )
                + np.sum(r.n_left * log_l)
                + np.sum(r.n_right * log_r)
                + np.sum(r.n_between * log_b)
            )
        return in_v, in_u, float(ll)

    v = _peak(lambda v: float(np.sum(parts(v)[0])), _middle(rows) ** 0.5)
    _, in_u, ll = parts(v)
    return Edge(ll, _rises(in_u), v)


def half_fail_at_once(rows: Ranges) -> Edge:
    """The BirnbaumSaunders' edge ``F(x) = Phi(u sqrt(x))``: the other
    edge, for the times ``1 / x`` (whose density is ``x^2`` times as
    high)."""
    with np.errstate(divide="ignore"):
        start = np.where(np.isneginf(rows.start), np.inf, 1.0 / rows.start)
        end = np.where(np.isposinf(rows.end), -np.inf, 1.0 / rows.end)
    edge = half_never_fail(rows._replace(start=end, end=start))
    exact = rows.start == rows.end
    jacobian = 2 * np.sum(rows.weight[exact] * np.log(rows.end[exact]))
    return edge._replace(log_likelihood=float(edge[0] - jacobian))


def infinite_mean(rows: Ranges, h: "float | None" = None) -> Edge:
    """The InverseGaussian with an infinite mean, ``F(x) = 2 Phi(-h /
    sqrt(x))``; ``value`` is ``h``, the root of ``lam``: the best one, or
    the one given."""
    r = _by_kind(rows)
    log_2 = np.log(2.0)

    def log_ff(x: npt.NDArray, h: float) -> npt.NDArray:
        return log_2 + special.log_ndtr(-h / np.sqrt(x))

    def log_sf(x: npt.NDArray, h: float) -> npt.NDArray:
        return np.log(special.erf(h / np.sqrt(2 * x)))

    def slope(h: float) -> float:
        def density(x: npt.NDArray) -> npt.NDArray:
            # -dF/dh, in logs
            z = h / np.sqrt(x)
            return log_2 - 0.5 * (z * z + _LOG_2PI + np.log(x))

        with np.errstate(all="ignore"):
            log_b = _log_diff(log_ff(r.hi, h), log_ff(r.lo, h))
            return float(
                np.sum(r.n_exact * (1 / h - h / r.exact))
                - np.sum(
                    r.n_left * np.exp(density(r.left) - log_ff(r.left, h))
                )
                + np.sum(
                    r.n_right * np.exp(density(r.right) - log_sf(r.right, h))
                )
                + np.sum(
                    r.n_between
                    * (
                        np.exp(density(r.lo) - log_b)
                        - np.exp(density(r.hi) - log_b)
                    )
                )
            )

    def height(h: float) -> float:
        with np.errstate(all="ignore"):
            return float(
                np.sum(
                    r.n_exact
                    * (
                        np.log(h)
                        - h * h / (2 * r.exact)
                        - 0.5 * _LOG_2PI
                        - 1.5 * np.log(r.exact)
                    )
                )
                + np.sum(r.n_left * log_ff(r.left, h))
                + np.sum(r.n_right * log_sf(r.right, h))
                + np.sum(
                    r.n_between * _log_diff(log_ff(r.hi, h), log_ff(r.lo, h))
                )
            )

    if h is None:
        h = _peak(slope, _middle(rows) ** 0.5)
        ll = _concave_top(height, slope, h)
    else:
        ll = height(h)
    with np.errstate(all="ignore"):
        failed = np.concatenate([r.n_exact, r.n_left, r.n_between])
        running = r.n_right * np.exp(log_ff(r.right, h) - log_sf(r.right, h))
    return Edge(ll, _rises(np.concatenate([failed, -running])), h)


def _concave_top(
    height: Callable[[float], float], slope: Callable[[float], float], h: float
) -> float:
    """The most that ``height``, concave in ``log h``, can be, by where its
    tangents on the two sides of its peak at ``h`` cross; ``height(h)`` where
    those do not enclose one. (An age of the law is ``h^2 / Z^2``, and
    ``log Z^2`` has a log-concave density:
    docs/proofs/gamma_beta_gompertz.rst, Theorem 4.)"""
    best = height(h)
    for step in (1e-6, 1e-4, 1e-2):
        low, high = h * np.exp(-step), h * np.exp(step)
        up, down = low * slope(low), -high * slope(high)
        if up > 0 and down > 0:
            # (the higher end of either tangent, over the 2 steps between)
            left, right = height(low), height(high)
            share = (right - left + 2 * step * down) / (up + down)
            return float(max(best, left + up * min(max(share, 0), 2 * step)))
    return best


def _middle(rows: Ranges) -> float:
    """An age in the middle of the rows' finite ends, by its log."""
    ends = np.concatenate([rows.start, rows.end])
    return float(np.exp(np.mean(np.log(ends[np.isfinite(ends)]))))


# -- NegativeBinomial and BetaGeometric --------------------------------------
# (a count k is the range (k - 1, k], so a range's end is its last count
# and its start the count before its first)


def _sum_of_rows(
    rows: Ranges,
    at: npt.NDArray,
    before: npt.NDArray,
    log_p: npt.NDArray,
    single: npt.NDArray,
    one: npt.NDArray,
) -> npt.NDArray:
    """Each row's mean, given the row, of a function whose partial sums,
    times the mass, have the logs of their sizes and signs in ``at`` (to
    the row's end) and ``before`` (to its start): ``one`` where the row
    is a ``single`` count, which needs no difference."""
    with np.errstate(all="ignore"):
        mean = at[1] * np.exp(at[0] - log_p) - before[1] * np.exp(
            before[0] - log_p
        )
    return rows.weight * np.where(single, one, mean)


def _signed(values: npt.NDArray, log_f: npt.NDArray) -> npt.NDArray:
    """``values * exp(log_f)`` as the logs of its sizes and its signs."""
    with np.errstate(divide="ignore"):
        return np.array([np.log(np.abs(values)) + log_f, np.sign(values)])


def poisson_law(rows: Ranges) -> Edge:
    """The Poisson of ``k - 1``, from which a NegativeBinomial starts as
    ``r`` comes in from infinity; ``value`` is its mean."""
    # (not with the module: `import surpyval` leaves scipy.stats out)
    from scipy import stats

    # The last count of the row, from 0, and the one before its first
    top, low = rows.end - 1.0, rows.start - 1.0
    ends, starts = np.isfinite(top), np.isfinite(low)
    j, i = np.where(ends, top, 0.0), np.where(starts, low, 0.0)
    single = ends & (rows.end - np.where(starts, rows.start, 0.0) == 1.0)

    def logs(m: float) -> tuple[npt.NDArray, ...]:
        """The log mass at the row's end and before its start, and the
        row's log probability."""
        with np.errstate(all="ignore"):
            f_j = np.where(ends, stats.poisson.logpmf(j, m), -np.inf)
            f_i = np.where(starts, stats.poisson.logpmf(i, m), -np.inf)
            cdf_j, cdf_i = stats.poisson.logcdf(j, m), stats.poisson.logcdf(
                i, m
            )
            sf_j, sf_i = stats.poisson.logsf(j, m), stats.poisson.logsf(i, m)
            between = np.where(
                cdf_i > -0.7, _log_diff(sf_i, sf_j), _log_diff(cdf_j, cdf_i)
            )
        log_p = np.where(~ends, sf_i, np.where(~starts, cdf_j, between))
        return f_j, f_i, np.where(single, f_j, log_p)

    def slope(m: float) -> float:
        f_j, f_i, log_p = logs(m)
        # (the derivative of F(j) in m is -f(j))
        return float(
            np.sum(
                _sum_of_rows(
                    rows,
                    _signed(-np.ones_like(j), f_j),
                    _signed(-np.ones_like(i), f_i),
                    log_p,
                    single,
                    j / m - 1.0,
                )
            )
        )

    if np.all(single):
        m = float(np.average(j, weights=rows.weight))
    else:
        m = _peak(slope, max(float(np.mean(np.where(ends, j, i))), 0.5))
    f_j, f_i, log_p = logs(m)
    terms = _sum_of_rows(
        rows,
        _signed(m * (m - j), f_j),
        _signed(m * (m - i), f_i),
        log_p,
        single,
        (j - m) ** 2 - j,
    )
    return Edge(float(np.sum(rows.weight * log_p)), _rises(terms), m)


def geometric_law(rows: Ranges) -> Edge:
    """The Geometric, from which a BetaGeometric starts as ``a`` and
    ``b`` come in from infinity; ``value`` is its ``p``."""
    ends, starts = np.isfinite(rows.end), np.isfinite(rows.start)
    k, i = np.where(ends, rows.end, 0.0), np.where(starts, rows.start, 0.0)
    # The counts in the row (with no end, a width of 1 that is not used)
    width = np.where(ends, k - i, 1.0)
    single = ends & (width == 1.0)

    def log_prob(rate: float) -> npt.NDArray:
        # S(k) = e^{-rate k}, with rate = -log(1 - p)
        return -rate * i + np.where(
            ends, np.log(-np.expm1(-rate * width)), 0.0
        )

    def slope(rate: float) -> float:
        with np.errstate(over="ignore"):
            gone = np.where(ends, width / np.expm1(rate * width), 0.0)
        return float(np.sum(rows.weight * (gone - i)))

    rate = _peak(slope, 1.0 / max(float(np.mean(np.maximum(k, i))), 1.0))
    log_q, log_p = -rate, log_prob(rate)
    p, q = -float(np.expm1(-rate)), float(np.exp(-rate))
    terms = _sum_of_rows(
        rows,
        _signed(np.where(ends, -k * (k - 1.0), 0.0), (k - 2.0) * log_q),
        _signed(-i * (i - 1.0), (i - 2.0) * log_q),
        log_p,
        single,
        (k - 1.0) * (k - 2.0) / q**2 - 2.0 * (k - 1.0) / (p * q),
    )
    return Edge(float(np.sum(rows.weight * log_p)), _rises(terms), p)


def rises_from_one_or_never(rows: Ranges) -> bool:
    """Whether the likelihood rises from the law whose units fail at 1 or
    never, on rows none of which is known to have failed after 1."""
    r = _by_kind(rows)

    def h(k: npt.NDArray) -> npt.NDArray:
        # 1 + 1/2 + ... + 1/(k - 1)
        return special.digamma(k) + np.euler_gamma

    failed = np.average(h(r.left), weights=r.n_left)
    running = np.average(h(r.right), weights=r.n_right)
    return bool(failed - running > 1e-12 * max(failed, running, 1.0))


# -- least squares -----------------------------------------------------------

#: The families that can gather at any one age, and those that can flatten
#: towards the same chance of failure at every age, by the fitter's class
_GATHER = frozenset(
    {
        "Weibull_",
        "LogNormal_",
        "LogLogistic_",
        "Normal_",
        "Logistic_",
        "Gumbel_",
        "GumbelLEV_",
        "Gamma_",
        "Beta_",
        "Gompertz_",
        "DiscreteWeibull_",
        "ExpoWeibull_",
        "GeneralizedGamma_",
        "GeneralizedF_",
        "BirnbaumSaunders_",
        "InverseGaussian_",
    }
)
_FLATTEN = (_GATHER - {"BirnbaumSaunders_", "InverseGaussian_"}) | {
    "NegativeBinomial_",
    "BetaGeometric_",
}

#: The chance of failure by ``x`` under each family's other simpler laws,
#: with their one number ``s`` as its log
_ONE_NUMBER: dict[str, list[tuple[str, Callable[..., npt.NDArray]]]] = {
    "BirnbaumSaunders_": [
        (
            "half of the units never fail",
            lambda x, s: special.ndtr(-np.exp(s) / np.sqrt(x)),
        ),
        (
            "half of the units fail at once",
            lambda x, s: special.ndtr(np.exp(s) * np.sqrt(x)),
        ),
    ],
    "InverseGaussian_": [
        (
            "the mean is infinite",
            lambda x, s: 2 * special.ndtr(-np.exp(s) / np.sqrt(x)),
        )
    ],
    "NegativeBinomial_": [
        (
            "it is a Poisson of x - 1",
            lambda x, s: special.pdtr(x - 1, np.exp(s)),
        )
    ],
    "BetaGeometric_": [
        ("it is a Geometric", lambda x, s: -np.expm1(-np.exp(s) * x))
    ],
}


def least_squares_limit(
    dist: Any, x: npt.NDArray, ff: npt.NDArray
) -> tuple[float, str] | None:
    """The least sum of squares, over the points ``(x, ff)``, of the laws
    that ``dist`` tends to and does not reach, and which law it is (to
    follow "where"); ``None`` for a family with no such law listed.

    A law gathered at an age has a chance of failure of 0 before it, 1
    after it and any one value at it. Points outside the support, where
    every member has the same chance, count the same for each law."""
    base = getattr(dist, "dist", dist)
    name = known_class(base)
    low, high = base.support
    before, after = x <= low, x >= high
    outside = np.sum(ff[before] ** 2) + np.sum((1 - ff[after]) ** 2)
    inside = ~(before | after)
    x, ff = x[inside], ff[inside]
    if x.size == 0:
        return None
    found: list[tuple[float, str]] = []
    if name in _GATHER:
        for at in np.unique(x):
            here = ff[x == at]
            squares = (
                np.sum(ff[x < at] ** 2)
                + np.sum((here - np.mean(here)) ** 2)
                + np.sum((1 - ff[x > at]) ** 2)
            )
            found.append((float(squares), f"all of its mass is at {at:g}"))
    if name in _FLATTEN:
        share = float(np.mean(ff))
        found.append(
            (
                float(np.sum((ff - share) ** 2)),
                f"the chance of failure is the same, {share:.3g}, at every "
                "age",
            )
        )
    for what, law in _ONE_NUMBER.get(name, []):
        middle = float(np.mean(np.log(x)))
        grid = np.linspace(-20.0 - abs(middle), 20.0 + abs(middle), 400)

        def squares_at(s: float, law: Any = law) -> float:
            return float(np.sum((law(x, s) - ff) ** 2))

        with np.errstate(all="ignore"):
            k = int(np.argmin([squares_at(s) for s in grid]))
            best = optimize.minimize_scalar(
                squares_at,
                bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 399)]),
                method="bounded",
                options=dict(xatol=1e-10),
            )
        found.append((float(min(best.fun, squares_at(grid[k]))), what))
    if not found:
        return None
    squares, what = min(found)
    return float(squares + outside), what


# -- a limited failure population ---------------------------------------------


class Step(NamedTuple):
    """The best law whose units fail at one age or never."""

    log_likelihood: float
    #: The age, and the shares of the units that fail by it and at all. A
    #: law that gathers there can have any part of its mass at or below it
    age: float
    by: float
    able: float
    #: The latest age in the rows below it, after which the failures can
    #: be anywhere up to it where they all come by it
    after: float
    #: How many ages the rows have
    ages: int
    #: Whether no law of any kind, rising or not, has a higher likelihood:
    #: exactly, or by far more than rounding (:func:`_unbeaten`)
    unbeaten: bool


def _two_shares(a: Any, b: Any, c: Any, d: Any, e: Any) -> tuple[Any, Any]:
    """``v`` and ``w``, ``0 <= v <= w <= 1``, at the highest point of
    ``v^a (w - v)^b w^c (1 - v)^d (1 - w)^e``, with ``a > 0``. (Exact, of
    fractions, where ``b`` is 0.)"""
    if b == 0:
        v = a / (a + d)
        w = c / (c + e) if c + e > 0 else v
        if v > w:
            v = w = (a + c) / (a + c + d + e)
        return v, w

    def part(w: float) -> float:
        # v / w, the lower root of the quadratic
        half = 0.5 * (a + b + (a + d) * w)
        under = max(half**2 - a * (a + b + d) * w, 0.0)
        return a / (half + float(np.sqrt(under)))

    if e == 0:
        return part(1.0), 1.0

    def slope(w: float) -> float:
        return (b / (1.0 - part(w)) + c) / w - e / (1.0 - w)

    w = optimize.brentq(slope, 1e-300, 1.0 - 2.0**-53, xtol=1e-15)
    return part(w) * w, w


def _unbeaten(
    slopes: npt.NDArray,
    total: float,
    least: float,
    held: "set[int]",
    exactly: "Callable[[int], Any] | None",
) -> bool:
    """Whether no law of any kind is more likely than the best with one
    step: whether no mass between two ages would help, that is whether none
    of the ``slopes`` of the log-likelihood in those masses is above the
    ``total`` weight.

    Data are refused on it, so rounding is never given the benefit of the
    doubt. Next to the total ``exactly`` says what a slope is, in fractions.
    Where it cannot, only the slopes in ``held`` may be there, those of the
    masses that the step has: they are the total, as it is the best step.
    Any other has to be below it by far more than rounding, which goes by the
    ``least`` weight in the data."""
    margin = total * max(1e-9, 1e-12 * total / least)
    near = np.flatnonzero(slopes > total - margin)
    if exactly is None:
        return {int(k) for k in near} <= held
    if np.any(slopes[near] > total + margin):
        return False
    return all(exactly(int(k)) <= int(total) for k in near)


def one_step(rows: Ranges, rounding: float) -> Step | None:
    r"""The best law on rows with no exact failure, some of them found
    failed, whose units fail at one age or never; ``None`` where every
    such law gives some row no chance. Ages closer than ``rounding`` of
    their size are one age.

    With ``G`` the share failed by an age, a unit found failed in
    ``(a, b]`` has the probability ``G(b) - G(a)`` and one running at
    ``a`` has ``1 - G(a)``. The likelihood is a continuous function of
    ``G`` at the ages in the data. For a family of a position and a
    spread times a share ``p``, those values tend to ``p`` times 0, 1 and
    at most one number between them, in order, as the spread falls to 0
    (the number at the age on which the position closes), and to the same
    share at every age as the spread grows, the position runs off or
    ``p`` falls to 0. So every limit is a law with one step, the last a
    step at the youngest age.

    A step at ``m`` explains the units found failed only between the
    latest start and the earliest end of their ranges. The earliest end
    is as good as any other: the units running below it are certain, and
    those running from there on may never fail. With ``v`` the share by
    it and ``w`` the share in all, the likelihood is

    .. math:: v^A (w - v)^B w^C (1 - v)^D (1 - w)^E

    for ``A`` units whose range ends at ``m``, ``B`` whose range starts
    there, ``C`` found failed around it, and ``D`` and ``E`` running at
    and beyond it. It is log-concave. ``v`` solves a quadratic for a given
    ``w``; without ``B`` the shares are ``A / (A + D)`` and ``C / (C + E)``,
    pooled where the first is the higher (:func:`_two_shares`).

    It is the best of all laws where moving mass anywhere is no gain, which
    is decided exactly or not at all (:func:`_unbeaten`): the
    log-likelihood is concave in the masses between the ages, so none is
    higher by more than the largest of the sums of ``1 / probability``
    over the rows that a mass between two ages would help, less the
    number of units.

    No member of the family ties with it then, on three ages or more. The
    probabilities of the rows are the same in every best law, and a member
    has mass between every two ages, so in a tie each of those sums would
    be the number of units. From one to the next they change by the units
    whose range starts at the age between less those whose range ends
    there, which would have to balance at each age. None is found failed
    before ``m``, so no range would start there: ``m`` would be the
    youngest age. The units found failed all start before or at ``m``, so
    those that end at a later age would be balanced by units running from
    it, whose probability is ``1 - w``: the member's share would be ``w``
    at each later age, and it rises, so there would be one. On two ages,
    with ``0 < v < w < 1``, and on one a whole curve of members does tie.
    """
    rows = type(rows)(*(value[rows.weight > 0] for value in rows))
    failed = np.isfinite(rows.end)
    ends = np.concatenate([rows.start, rows.end])
    known = np.isfinite(ends)
    ages, place = np.unique(ends[known], return_inverse=True)
    apart = np.diff(ages) > rounding * np.abs(ages[1:])
    # The number of each age, from 1, with 0 for a range open below and
    # last + 1 for one that has no end
    number = np.append(1, 1 + np.cumsum(apart))
    last = int(number[-1])
    at = np.where(ends < 0, 0, last + 1)
    at[known] = number[place]
    first, end = np.split(at, 2)
    w = rows.weight
    m = int(np.min(end[failed]))
    if np.max(first[failed]) > m:
        return None

    def units(those: npt.NDArray) -> float:
        return float(np.sum(w[those]))

    a = units(failed & (end == m) & (first < m))
    b = units(failed & (first == m))
    c = units(failed & (first < m) & (end > m))
    d, e = units(~failed & (first == m)), units(~failed & (first > m))
    by, able = _two_shares(a, b, c, d, e)
    log_likelihood = float(
        special.xlogy(a, by)
        + special.xlogy(b, able - by)
        + special.xlogy(c, able)
        + special.xlog1py(d, -by)
        + special.xlog1py(e, -able)
    )

    # What a little mass between each two ages would gain
    kinds = [
        failed & (first == m),
        failed & (end == m),
        failed & (first < m) & (end > m),
        ~failed & (first < m),
        ~failed & (first == m),
        ~failed & (first > m),
    ]

    def chances(v: Any, w: Any) -> "list[Any]":
        # (a fraction, as a count over 1 would be rounded)
        return [w - v, v, w, Fraction(1), 1 - v, 1 - w]

    chance = np.select(kinds, [float(p) for p in chances(by, able)])
    gain = np.zeros(last + 2)
    np.add.at(gain, first, w / chance)
    np.add.at(gain, end, -w / chance)
    total = float(np.sum(w))
    slopes = np.cumsum(gain)[: last + 1]
    # The mass of the step: by m, after it, and never
    held = {m - 1} | ({m} if able > by else set())
    held |= {last} if able < 1.0 else set()
    exactly: "Callable[[int], Any] | None" = None
    if b == 0 and total < 2.0**53 and np.all(w == np.floor(w)):
        # (sums of counts are exact)
        exact = chances(
            *_two_shares(*(Fraction(int(n)) for n in (a, b, c, d, e)))
        )

        # The units of each kind whose range holds each place for a mass
        holding = np.zeros((len(kinds), last + 2))
        for row, kind in zip(holding, kinds):
            np.add.at(row, first[kind], w[kind])
            np.add.at(row, end[kind], -w[kind])
        holding = np.cumsum(holding, axis=1)

        def in_fractions(k: int) -> Any:
            parts = zip(holding[:, k].tolist(), exact)
            return sum((int(n) / p for n, p in parts if n), Fraction(0))

        exactly = in_fractions

    return Step(
        log_likelihood,
        float(np.max(ages[number == m])),
        by,
        able,
        float(np.max(ages[number == m - 1])) if m > 1 else -np.inf,
        last,
        _unbeaten(slopes, total, float(np.min(w)), held, exactly),
    )
