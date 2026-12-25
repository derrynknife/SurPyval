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
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import optimize, special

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
    #: Whether the family's likelihood rises from it
    rises: bool
    #: The one number of the simpler law
    value: float


def _rises(terms: npt.NDArray) -> bool:
    """Whether the terms of a slope sum to more than rounding."""
    return bool(np.sum(terms) > _NO_SLOPE * np.sum(np.abs(terms)))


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


def infinite_mean(rows: Ranges) -> Edge:
    """The InverseGaussian with an infinite mean, ``F(x) = 2 Phi(-h /
    sqrt(x))``; ``value`` is ``h``, the root of ``lam``."""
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

    h = _peak(slope, _middle(rows) ** 0.5)
    with np.errstate(all="ignore"):
        ll = (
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
            + np.sum(r.n_between * _log_diff(log_ff(r.hi, h), log_ff(r.lo, h)))
        )
        failed = np.concatenate([r.n_exact, r.n_left, r.n_between])
        running = r.n_right * np.exp(log_ff(r.right, h) - log_sf(r.right, h))
    return Edge(float(ll), _rises(np.concatenate([failed, -running])), h)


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
    name = type(base).__name__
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
