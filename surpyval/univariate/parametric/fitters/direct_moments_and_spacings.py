r"""The fits by moments of a Weibull and a LogLogistic, and by spacings of
seven families, worked out without a search. The proofs are in
``docs/proofs/direct_moments_and_spacings.rst``.

*Moments.* The coefficient of variation is a function of the shape alone. In
one over the shape for a Weibull, and in ``(pi / shape)^2`` for a LogLogistic,
Newton's steps go to its root from one side, and five steps, or four, are
enough whatever the ages are (Theorems 1 and 3). The number is fixed, and so
many samples are worked out at once.

*Spacings.* The product of spacings is the likelihood of made up rows: one
unit found failed at the first age of failure, one that failed between each
two neighbours, one still running at the last, ``n - 1`` exact failures at an
age that ``n`` have, and the censored units, those found failed between two
ages among them, as they are. For a Weibull,
LogNormal, LogLogistic, Normal, Logistic, Gumbel and GumbelLEV its log is
strictly concave in ``a = mu / sigma`` and ``b = 1 / sigma``, and its second
slopes are nowhere singular, so Newton's steps, halved where they overshoot,
reach the best answer from any start (Theorem 5). The most that it can still be
higher anywhere is worked out at the end (``utils.maximum_proof``).

A chance is worked out by its log and the width of its range, so that a start
far away does not make it 0 and a narrow range keeps its digits.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import digamma, expit, gammaln, log_ndtr, zetac

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    ceiling,
    inverse_root,
    not_below_rounding,
)

from .spacings_proof import Spacings, spacings_of

_Array = npt.NDArray[np.float64]

# -- moments -----------------------------------------------------------------

#: Newton's steps that are enough for all data: Theorems 1 and 3
_WEIBULL_STEPS, _LOGLOGISTIC_STEPS = 5, 4

#: Below this ``1 / shape`` the two logs of ``G`` nearly cancel, and its series
#: is used. Its terms are at most ``2 t^k`` (Lemma 3)
_SMALL = 0.25
_K = np.arange(2, 30)
_SERIES = (-1.0) ** _K * zetac(_K) * (2.0**_K - 2.0) / _K

#: ``2 (zeta(2k) - 1)``, k = 1, 2, ...; term ``k`` is below ``6 / 16^k``
_EVEN = 2.0 * zetac(2.0 * np.arange(1, 15))


def weibull_ratio(t: _Array) -> "tuple[_Array, _Array]":
    """``G(t)``, the log of the mean square over the square of the mean at the
    shape ``1 / t``, and its slope."""
    small = t < _SMALL
    s = np.where(small, t, 0.0)
    rest = s * s * np.polynomial.polynomial.polyval(s, _SERIES)
    slope = s * np.polynomial.polynomial.polyval(s, _K * _SERIES)
    near = np.log1p(s * s / (1.0 + 2.0 * s)) + rest
    # (the slope of the first term, put on one denominator)
    near_slope = 2.0 * s / ((1.0 + s) * (1.0 + 2.0 * s)) + slope
    far = gammaln(1.0 + 2.0 * t) - 2.0 * gammaln(1.0 + t)
    far_slope = 2.0 * (digamma(1.0 + 2.0 * t) - digamma(1.0 + t))
    return np.where(small, near, far), np.where(small, near_slope, far_slope)


def weibull_moments(m: npt.ArrayLike, ratio: npt.ArrayLike) -> _Array:
    """The ``(alpha, beta)`` of the Weibulls with the means ``m`` and the
    variances ``ratio`` times ``m**2``, all above 0: a row for each.

    Examples
    --------
    An Exponential's variance is its mean squared, and it is the Weibull of
    shape 1:

    >>> from surpyval.univariate.parametric.fitters import (
    ...     direct_moments_and_spacings as direct,
    ... )
    >>> direct.weibull_moments([10.0, 10.0], [1.0, 1e-12]).round(6)
    array([[1.00000000e+01, 1.00000000e+00],
           [1.00000045e+01, 1.28254927e+06]])
    """
    mean = np.atleast_1d(np.asarray(m, dtype=float))
    c = np.log1p(np.atleast_1d(np.asarray(ratio, dtype=float)))
    root = np.sqrt(c)
    t = np.maximum(np.sqrt(6.0) / np.pi * root, c / (2.0 * np.log(2.0)))
    for _ in range(_WEIBULL_STEPS):
        G, slope = weibull_ratio(t)
        have = np.sqrt(G)
        t = t + 2.0 * have * (root - have) / slope
    return np.column_stack([mean * np.exp(-gammaln(1.0 + t)), 1.0 / t])


def loglogistic_share(r: _Array) -> "tuple[_Array, _Array]":
    """``P``, the variance over the mean square, of the LogLogistics of the
    shapes ``r**-0.5``, ``r`` up to 0.25, and its slope in ``r`` (Lemma 4)."""
    rest = np.polynomial.polynomial.polyval(r, _EVEN)
    slope = np.polynomial.polynomial.polyval(
        r, np.arange(1, _EVEN.size + 1) * _EVEN
    )
    return r * (2.0 / (1.0 - r) + rest), 2.0 / (1.0 - r) ** 2 + slope


def loglogistic_moments(m: npt.ArrayLike, ratio: npt.ArrayLike) -> _Array:
    """The same of the LogLogistics, whose shape is then above 2.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     direct_moments_and_spacings as direct,
    ... )
    >>> alpha, beta = direct.loglogistic_moments(10.0, 0.25)[0]
    >>> round(float(alpha), 6), round(float(beta), 6)
    (9.06641, 4.137443)
    """
    mean = np.atleast_1d(np.asarray(m, dtype=float))
    ratio = np.atleast_1d(np.asarray(ratio, dtype=float))
    p = ratio / (1.0 + ratio)
    # The root in r = (pi / shape)^2 / pi^2 = 1 / shape^2
    unit = np.pi**2
    r = np.minimum(3.0 * p / unit, 0.25)
    for _ in range(_LOGLOGISTIC_STEPS):
        P, slope = loglogistic_share(r)
        r = r - (P - p) / slope
    t = np.sqrt(r)
    return np.column_stack([mean * np.sinc(t), 1.0 / t])


_MOMENTS: "dict[str, Callable[..., _Array]]" = {
    "Weibull_": weibull_moments,
    "LogLogistic_": loglogistic_moments,
}


def match_moments(dist: Any, x: _Array) -> "_Array | None":
    """The parameters of ``dist`` with the mean and the variance of the ages
    ``x``, or ``None`` where that is not a Weibull or a LogLogistic, or the
    ages are all the same.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     direct_moments_and_spacings as direct,
    ... )
    >>> x = np.array([3.0, 5.0, 8.0, 13.0])
    >>> params = direct.match_moments(sp.Weibull, x)
    >>> round(float(sp.Weibull.mean(*params)), 9), float(x.mean())
    (7.25, 7.25)
    """
    solve = _MOMENTS.get(family_of(dist))
    if solve is None or not x.size:
        return None
    m = float(np.mean(x))
    if not (np.isfinite(m) and m > 0):
        return None
    # (from the distances to the mean, and in units of it)
    ratio = float(np.mean(((x - m) / m) ** 2))
    if not (np.isfinite(ratio) and ratio > 0):
        return None
    params = solve(m, ratio)[0]
    return params if np.all(np.isfinite(params)) else None


# -- spacings: the laws ------------------------------------------------------


class _Ends(NamedTuple):
    """The log of the chance of rows known by one end ``z``, or of exact
    failures at ``z``, with its first two slopes."""

    value: _Array
    slope: _Array
    bend: _Array


class _Ranges(NamedTuple):
    """The log of the chance between ``p`` and ``p + w``, with its slopes in
    ``p``, ``w``, ``p`` twice, ``p`` and ``w``, and ``w`` twice."""

    value: _Array
    p: _Array
    w: _Array
    pp: _Array
    pw: _Array
    ww: _Array


class _Law(NamedTuple):
    #: The log density, of exact failures
    exact: Callable[[_Array], _Ends]
    #: Found failed by ``z``, and still running at it
    left: Callable[[_Array], _Ends]
    right: Callable[[_Array], _Ends]
    between: Callable[[_Array, _Array], _Ranges]


def _rule(points: int) -> "tuple[_Array, _Array]":
    """Gauss and Legendre's points and weights on (0, 1)."""
    at, weight = np.polynomial.legendre.leggauss(points)
    return 0.5 * (at[:, None] + 1.0), 0.5 * weight[:, None]


#: Where the log density changes by less than the first number over a range,
#: the points give its chance and the slopes to the last digits
_NARROW = ((0.03, _rule(3)), (0.5, _rule(6)))


def _log_expm1(w: _Array) -> _Array:
    """``log(e^w - 1)``, for ``w > 0``."""
    big = w > 1.0
    return np.where(
        big,
        w + np.log1p(-np.exp(-np.where(big, w, 1.0))),
        np.log(np.expm1(np.where(big, 1.0, w))),
    )


def _normal_left(z: _Array) -> _Ends:
    value = log_ndtr(z)
    A = np.exp(-0.5 * z * z - _LOG_ROOT - value)
    return _Ends(value, A, -A * (z + A))


_LOG_ROOT = 0.5 * float(np.log(2.0 * np.pi))


def _normal_right(z: _Array) -> _Ends:
    value, slope, bend = _normal_left(-z)
    return _Ends(value, -slope, bend)


def _normal_narrow(p: _Array, w: _Array, rule: tuple) -> tuple:
    """Over a narrow range: its chance as a mean of densities."""
    s, weight = rule
    sz = s * w
    # The points' share of the chance, from the density over that at ``p``
    f = weight * np.exp(-sz * (p + 0.5 * sz))
    size = f.sum(axis=0)
    f /= size
    fs, z = f * s, p + sz
    slope, by_width = -(f * z).sum(axis=0), -(fs * z).sum(axis=0)
    zs = z * s
    return (
        np.log(w * size) - 0.5 * p * p - _LOG_ROOT,
        slope,
        1.0 / w + by_width,
        -1.0 + (f * (z + slope) ** 2).sum(axis=0),
        -fs.sum(axis=0) + (f * (z + slope) * (zs + by_width)).sum(axis=0),
        -1.0 / w**2
        - (fs * s).sum(axis=0)
        + (f * (zs + by_width) ** 2).sum(axis=0),
    )


def _normal_wide(p: _Array, w: _Array) -> tuple:
    """Over any other: as a difference of chances."""
    q = p + w
    # On the side of 0 where the smaller tail is
    flip = p + q > 0
    top = log_ndtr(np.where(flip, -p, q))
    low = log_ndtr(np.where(flip, -q, p))
    value = top + np.log(-np.expm1(low - top))
    A = np.exp(-0.5 * p * p - _LOG_ROOT - value)
    B = np.exp(-0.5 * q * q - _LOG_ROOT - value)
    # (0 times an end past the doubles' squares is 0)
    Ap = np.where(A > 0, A * np.where(A > 0, p, 0.0), 0.0)
    Bq = np.where(B > 0, B * np.where(B > 0, q, 0.0), 0.0)
    return (
        value,
        B - A,
        B,
        Ap - Bq - (B - A) ** 2,
        A * B - Bq - B * B,
        -Bq - B * B,
    )


def _normal_between(p: _Array, w: _Array) -> _Ranges:
    out = np.empty((6, p.size))
    change = w * (1.0 + np.abs(p) + w)
    left = np.ones(p.size, dtype=bool)
    for below, rule in _NARROW:
        here = left & (change < below)
        left &= ~here
        if np.any(here):
            out[:, here] = _normal_narrow(p[here], w[here], rule)
    if np.any(left):
        out[:, left] = _normal_wide(p[left], w[left])
    return _Ranges(*out)


def _logistic_right(z: _Array) -> _Ends:
    F = expit(z)
    return _Ends(-np.logaddexp(0.0, z), -F, -F * expit(-z))


def _logistic_left(z: _Array) -> _Ends:
    S = expit(-z)
    return _Ends(-np.logaddexp(0.0, -z), S, -S * expit(z))


def _logistic_exact(z: _Array) -> _Ends:
    up, down = _logistic_left(z), _logistic_right(z)
    return _Ends(*(a + b for a, b in zip(up, down)))


def _logistic_between(p: _Array, w: _Array) -> _Ranges:
    # F(q) - F(p) = F(q) {1 - F(p)} (1 - e^-w)
    up, down = _logistic_left(p + w), _logistic_right(p)
    K = 1.0 / np.expm1(w)
    return _Ranges(
        up.value + down.value + _log_expm1(w) - w,
        up.slope + down.slope,
        up.slope + K,
        up.bend + down.bend,
        up.bend,
        up.bend - K * (1.0 + K),
    )


def _shares(P: _Array) -> "tuple[_Array, _Array]":
    """``P / (e^P - 1)`` and ``P / (1 - e^-P)``, for ``P >= 0``: 1 at 0, and
    0 and 0 where the first is past the doubles."""
    small, big = P < 1e-300, P > 700.0
    safe = np.where(small | big, 1.0, P)
    first, second = safe / np.expm1(safe), safe / -np.expm1(-safe)
    first = np.where(small, 1.0, np.where(big, 0.0, first))
    return first, np.where(small, 1.0, np.where(big, 0.0, second))


def _log_failed(log_P: _Array, P: _Array) -> _Array:
    """``log(1 - e^-P)`` from ``log(P)`` as well, for a ``P`` near 0."""
    small = P < 1.0
    safe = np.where(small & (P > 1e-300), P, 1.0)
    near = np.where(P > 1e-300, np.log(-np.expm1(-safe) / safe), 0.0)
    return np.where(small, log_P + near, np.log1p(-np.exp(-P)))


def _smallest_right(z: _Array) -> _Ends:
    P = np.exp(z)
    return _Ends(-P, -P, -P)


def _smallest_left(z: _Array) -> _Ends:
    P = np.exp(z)
    first, second = _shares(P)
    return _Ends(_log_failed(z, P), first, first * (1.0 - second))


def _smallest_exact(z: _Array) -> _Ends:
    P = np.exp(z)
    return _Ends(z - P, 1.0 - P, -P)


def _smallest_between(p: _Array, w: _Array) -> _Ranges:
    # e^-P (1 - e^-D), D = P (e^w - 1), of which log D has the slopes 1 in p
    # and E in w
    P, log_w = np.exp(p), _log_expm1(w)
    D = np.exp(p + log_w)
    first, second = _shares(D)
    E = 1.0 + 1.0 / np.expm1(w)
    return _Ranges(
        -P + _log_failed(p + log_w, D),
        first - P,
        first * E,
        first * (1.0 - second) - P,
        first * E * (1.0 - second),
        first * E * (1.0 - second * E),
    )


_NORMAL = _Law(
    lambda z: _Ends(-0.5 * z * z - _LOG_ROOT, -z, -np.ones_like(z)),
    _normal_left,
    _normal_right,
    _normal_between,
)
_LOGISTIC = _Law(
    _logistic_exact, _logistic_left, _logistic_right, _logistic_between
)
_SMALLEST = _Law(
    _smallest_exact, _smallest_left, _smallest_right, _smallest_between
)

#: Each family: its law, whether it is of the log of the age, and whether it is
#: looked at from the other end
_FAMILIES = {
    "Weibull_": (_SMALLEST, True, False),
    "LogLogistic_": (_LOGISTIC, True, False),
    "LogNormal_": (_NORMAL, True, False),
    "Normal_": (_NORMAL, False, False),
    "Logistic_": (_LOGISTIC, False, False),
    "Gumbel_": (_SMALLEST, False, False),
    "GumbelLEV_": (_SMALLEST, False, True),
}
#: The families whose parameters are a scale and a shape, not a place and a
#: scale (of the log of the age, for a LogNormal)
_BY_SHAPE = ("Weibull_", "LogLogistic_")

# -- spacings: the rows ------------------------------------------------------


class _Rows(NamedTuple):
    """The made up rows, on the line ``u``: the age or its log, from the age
    ``origin`` on and in units of ``unit``."""

    law: _Law
    #: The lower ends of the ranges, their widths, and how many of each
    low: _Array
    width: _Array
    n_range: _Array
    left: _Array
    n_left: _Array
    right: _Array
    n_right: _Array
    tied: _Array
    n_tied: _Array
    origin: float
    unit: float
    #: What the measure has more, whatever the parameters: the density of a
    #: tied failure is by the age, and not by ``u``
    more: float

    def at(self, t: _Array) -> "tuple[float, _Array, _Array]":
        """The log-likelihood at ``t = (a, b)``, its gradient and minus its
        second slopes; ``z = b u - a``."""
        a, b = float(t[0]), float(t[1])
        value, ga, gb, aa, ab, bb = self.more, 0.0, 0.0, 0.0, 0.0, 0.0
        for u, n, of in (
            (self.left, self.n_left, self.law.left),
            (self.right, self.n_right, self.law.right),
            (self.tied, self.n_tied, self.law.exact),
        ):
            if not u.size:
                continue
            v, slope, bend = of(b * u - a)
            slope, bend = n * slope, n * bend
            value += float(n @ v)
            ga -= float(slope.sum())
            gb += float(slope @ u)
            aa -= float(bend.sum())
            ab += float(bend @ u)
            bb -= float(bend @ (u * u))
        if self.tied.size:
            total = float(self.n_tied.sum())
            value += total * float(np.log(b))
            gb += total / b
            bb += total / b**2
        if self.low.size:
            u, d = self.low, self.width
            r = _Ranges(
                *(self.n_range * v for v in self.law.between(b * u - a, b * d))
            )
            value += float(r.value.sum())
            ga -= float(r.p.sum())
            gb += float(r.p @ u + r.w @ d)
            aa -= float(r.pp.sum())
            ab += float(r.pp @ u + r.pw @ d)
            bb -= float(
                r.pp @ (u * u) + 2.0 * (r.pw @ (u * d)) + r.ww @ (d * d)
            )
        return value, np.array([ga, gb]), np.array([[aa, ab], [ab, bb]])


def _log_ratio(x: _Array, by: Any) -> _Array:
    """``log(x / by)``, to its last digit where the two are near."""
    near = np.abs(x - by) <= 0.5 * by
    part = np.where(near, (x - by) / by, 0.0)
    return np.where(near, np.log1p(part), np.log(x) - np.log(by))


def _rows(family: str, data: Spacings) -> "_Rows | None":
    """The made up rows of ``data``, or ``None`` where they are not known to
    have one best answer with slopes to it (Theorem 5)."""
    law, logs, back = _FAMILIES[family]
    x, ages, ties = data.all, data.ages, data.ties
    counts = (ties, data.n_left, data.n_right, data.n_between)
    if not (np.all(np.isfinite(x)) and np.all(np.concatenate(counts) > 0)):
        return None
    if logs and not np.all(x > 0):
        return None
    if not ages.size:
        return None
    if ages.size == 1:
        # (some unit failed at another age)
        apart = data.found < ages[0]
        apart |= bool(np.any(np.r_[data.right, data.low] > ages[0]))
        if not (ties[0] > 1 and apart):
            return None
    origin = float(ages[ages.size // 2])

    def line(at: _Array) -> _Array:
        return _log_ratio(at, origin) if logs else at - origin

    # In units of the spread of the ages, and not of the ages themselves: that
    # can be 1e-9 of them
    seen = line(ages if ages.size > 1 else x)
    unit = float(np.std(seen))
    if not (np.isfinite(unit) and unit > 0):
        return None
    low = np.r_[ages[:-1], data.low]
    high = np.r_[ages[1:], data.high]
    gaps = high - low if not logs else _log_ratio(high, low)
    if not (np.all(np.isfinite(gaps)) and np.all(gaps > 0)):
        return None
    n_range = np.r_[np.ones(ages.size - 1), data.n_between]
    ends = np.r_[line(ages[:1]), line(data.left)] / unit
    n_ends = np.r_[1.0, data.n_left]
    runs = np.r_[line(ages[-1:]), line(data.right)] / unit
    n_runs = np.r_[1.0, data.n_right]
    many = ties > 1
    low, width = line(low) / unit, gaps / unit
    tied, n_tied = line(ages[many]) / unit, ties[many] - 1.0
    more = -float(n_tied.sum()) * float(np.log(unit))
    if logs:
        more -= float(n_tied @ np.log(ages[many]))
    if back:
        low, tied = -line(high) / unit, -tied
        ends, n_ends, runs, n_runs = -runs, n_runs, -ends, n_ends
    return _Rows(
        law,
        low,
        width,
        n_range,
        ends,
        n_ends,
        runs,
        n_runs,
        tied,
        n_tied,
        origin,
        unit,
        more,
    )


def _params(family: str, rows: _Rows, t: _Array) -> _Array:
    """The family's parameters at the coordinates ``t = (a, b)``."""
    logs, back = _FAMILIES[family][1:]
    place = rows.unit * float(t[0] / t[1]) * (-1.0 if back else 1.0)
    scale = rows.unit / float(t[1])
    if family in _BY_SHAPE:
        return np.array([rows.origin * np.exp(place), 1.0 / scale])
    if logs:
        return np.array([np.log(rows.origin) + place, scale])
    return np.array([rows.origin + place, scale])


# -- spacings: the steps -----------------------------------------------------

#: Newton's steps, and halvings of one (enough to come down from the largest
#: double). Random samples take four to eight steps; past these the search is
#: used as for any other fit
_STEPS, _HALVINGS = 100, 1100
#: A step of this many standard errors is the last: the next is its square
_LAST = 1e-8


class Spaced(NamedTuple):
    """The parameters with the highest product of spacings, its log there, the
    most that this can be higher anywhere (``None`` where it was not asked
    for), how many times the rows were looked at, and how far the log can be
    off where it is worked out from the family's chances of failure."""

    params: _Array
    log_product: float
    gap: "float | None"
    evaluations: int
    rounding: float


def _off(family: str, params: _Array) -> float:
    """The rounding of a standardised age."""
    place, scale = float(params[0]), float(params[1])
    size = scale if family in _BY_SHAPE else abs(place) / scale
    return 16.0 * float(np.finfo(float).eps) * (1.0 + size)


def _lost_in_place(
    family: str, rows: _Rows, params: _Array, t: _Array, seen: tuple
) -> float:
    """How far the measure falls where the first parameter is held as a
    double: by two of its last places, in units of the ages' spread. It is
    nothing until the ages agree to some 13 digits."""
    step = 2.0 * float(np.spacing(abs(params[0])))
    if family in _BY_SHAPE:
        step /= float(params[0])
    moved = float(t[1]) * step / rows.unit
    return 0.5 * float(seen[2][0, 0]) * moved**2


def _rounding(family: str, rows: _Rows, params: _Array, t: _Array) -> float:
    """What rounding does to the log of the product of spacings where it is
    worked out from differences of chances of failure: that of the ages, over
    the width of each range, and that of the chances, over their
    differences."""
    a, b = float(t[0]), float(t[1])
    width = b * rows.width
    logs = np.concatenate(
        [
            rows.law.between(b * rows.low - a, width).value,
            rows.law.left(b * rows.left - a).value,
            rows.law.right(b * rows.right - a).value,
        ]
    )
    n = np.concatenate([rows.n_range, rows.n_left, rows.n_right])
    chances = 16.0 * float(np.finfo(float).eps) * float(n @ np.exp(-logs))
    return (
        _off(family, params) * float(rows.n_range @ (1.0 + 1.0 / width))
        + chances
    )


def same_chances(dist: Any, params: _Array, x: npt.ArrayLike) -> bool:
    """Whether the chances of failure of ``dist`` by the ages ``x`` are those
    of the family it has the name of, and not of a function put in its place.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     direct_moments_and_spacings as direct,
    ... )
    >>> direct.same_chances(sp.Weibull, np.array([10.0, 2.0]), [3.0, 30.0])
    True
    """
    family = family_of(dist)
    law, logs, back = _FAMILIES[family]
    ages = np.asarray(x, dtype=float)
    if family in _BY_SHAPE:
        z = params[1] * _log_ratio(ages, params[0])
    else:
        z = ((np.log(ages) if logs else ages) - params[0]) / params[1]
    with np.errstate(all="ignore"):
        known = np.exp((law.right(-z) if back else law.left(z)).value)
        apart = np.abs(dist.ff(ages, *params) - known)
    return bool(np.all(apart <= 1e-8 + _off(family, params)))


def _start(rows: _Rows) -> "tuple[_Array, tuple] | None":
    """Where the steps start: the mean and the spread of the ends of the rows,
    made wider until every row has a chance."""
    u = np.concatenate([rows.low, rows.left, rows.right, rows.tied])
    middle, spread = float(np.mean(u)), float(np.std(u))
    # (an e^z of an age far above the others is not to be millions)
    far = float(np.max(np.abs(np.r_[u, rows.low + rows.width] - middle)))
    b = min(1.0 / spread, (3.0 + np.log(u.size)) / far)
    for _ in range(_HALVINGS):
        t = np.array([b * middle, b])
        seen = rows.at(t)
        if np.isfinite(seen[0]):
            return t, seen
        b = 0.5 * b
    return None


def _climb(rows: _Rows) -> "tuple[_Array, tuple, int] | None":
    """Newton's steps to the top (Theorem 5)."""
    begun = _start(rows)
    if begun is None:
        return None
    (t, seen), looks = begun, 1
    for _ in range(_STEPS):
        value, g, info = seen
        S = inverse_root(info)
        if S is None or not np.all(np.isfinite(g)):
            return None
        length = S.T @ g
        step, rise = S @ length, float(length @ length)
        if not np.isfinite(rise):
            return None
        # What the measure's own rounding hides
        level = 64.0 * np.finfo(float).eps * max(1.0, abs(value))
        share = 1.0
        for _ in range(_HALVINGS):
            new = t + share * step
            if new[1] > 0:
                looks += 1
                there = rows.at(new)
                if there[0] >= value + 0.25 * share * rise - level:
                    break
            share = 0.5 * share
        else:
            return None
        t, seen = new, there
        if rise <= _LAST**2:
            return t, seen, looks
    return None


def _above(rows: _Rows, t: _Array, seen: tuple) -> "float | None":
    """The most that the measure can be higher than at ``t``, anywhere."""
    S = inverse_root(seen[2])
    if S is None:
        return None
    gap = ceiling(
        lambda s: rows.at(s)[1], t, S, lambda s: bool(s[1] > 0), seen[1]
    )
    if gap is None or gap > PROVEN_WITHIN:
        return None
    return not_below_rounding(gap, seen[0])


def solve_spacings(
    dist: Any,
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    proven: bool = True,
) -> "Spaced | None":
    """The highest product of spacings of the ages ``x`` (one for each row, or
    the two ends of a range), with the flags ``c`` (0 failed, 1 still running,
    -1 found failed, 2 found failed between two ages) and the counts ``n``;
    ``None`` where ``dist`` is not one of the seven families, or the data are
    not known to have one best answer that Newton's steps lead to, or it is not
    proven at the end that they did, or the family's parameters cannot hold it
    (ages that agree to 13 digits). With ``proven`` false that last is not
    asked.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     direct_moments_and_spacings as direct,
    ... )
    >>> found = direct.solve_spacings(
    ...     sp.Weibull, [3.0, 5.0, 8.0, 13.0], [0, 0, 0, 1], [1, 1, 1, 2]
    ... )
    >>> found.params.round(4), found.gap < 1e-6
    (array([16.5129,  0.8671]), True)
    """
    family = family_of(dist)
    if family not in _FAMILIES:
        return None
    with np.errstate(all="ignore"):
        rows = _rows(family, spacings_of(x, c, n, dist))
        found = None if rows is None else _climb(rows)
        if rows is None or found is None:
            return None
        t, seen, looks = found
        gap = _above(rows, t, seen) if proven else None
        params = _params(family, rows, t)
        rounding = _rounding(family, rows, params, t)
        lost = _lost_in_place(family, rows, params, t, seen)
    if proven and gap is None:
        return None
    if not (np.all(np.isfinite(params)) and params[1] > 0):
        return None
    # (the best answer was found, but no double is near enough to it)
    if not lost <= PROVEN_WITHIN:
        return None
    return Spaced(params, float(seen[0]), gap, looks, rounding)
