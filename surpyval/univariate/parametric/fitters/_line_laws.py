r"""The log-likelihood of rows whose standardised age is linear in the
coordinates, with its first two derivatives.

A Weibull, LogNormal, LogLogistic, Normal, Logistic or Gumbel has a chance
of failure :math:`G(z)`, with :math:`z = a + b y` and ``y`` the age or its
log. More generally each end of a row can be any linear function of the
coordinates :math:`\theta`. A row adds

- *a range*, :math:`\log\{G(z_2) - G(z_1)\}`;
- *found failed*, :math:`\log G(z)`, and *still running*,
  :math:`\log\{1 - G(z)\}`;
- *an exact failure*, :math:`\log g(z) + \log s`, with ``s`` the slope of
  ``z`` in the age, linear in :math:`\theta` as well.

Each of the four densities ``g`` here is log-concave, so each term is a
concave function of :math:`\theta` (Prekopa 1973, for the ranges), and so is
the sum.

A range is worked out from its width as well as its ends, so that a narrow
one keeps its digits.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr, ndtr

_LOG_2PI = float(np.log(2.0 * np.pi))
_Array = npt.NDArray[np.float64]


class Law(NamedTuple):
    """A standard law on the whole line, its density log-concave and
    highest at 0."""

    #: log g(z)
    log_g: Callable[[_Array], _Array]
    #: The slope of log g(z), and minus the slope of that
    score: Callable[[_Array], _Array]
    bend: Callable[[_Array], _Array]
    #: log G(z) and log(1 - G(z))
    log_ff: Callable[[_Array], _Array]
    log_sf: Callable[[_Array], _Array]
    #: log(G(z + w) - G(z)), from ``z`` and ``w``
    log_range: Callable[[_Array, _Array], _Array]


def _log1mexp(x: _Array) -> _Array:
    """log(1 - e^-x), for x > 0."""
    small = x < 0.69
    return np.where(
        small,
        np.log(-np.expm1(-np.where(small, x, 1.0))),
        np.log1p(-np.exp(-np.where(small, 1.0, x))),
    )


def _normal_range(z: _Array, w: _Array) -> _Array:
    # On the side of 0 where the tail is the smaller number
    high = z + w
    flip = z + high > 0
    low = np.where(flip, -high, z)
    top = low + w
    log_top, log_low = log_ndtr(top), log_ndtr(low)
    apart = log_top + _log1mexp(np.maximum(log_top - log_low, 0.0))
    # A narrow range: the density at its middle times its width, and the
    # next two terms of the series
    mid = low + 0.5 * w
    m2, h = mid * mid, w * w
    bend = 1.0 + h / 24.0 * (m2 - 1.0)
    bend = bend + h * h / 1920.0 * (m2 * m2 - 6.0 * m2 + 3.0)
    narrow = -0.5 * (m2 + _LOG_2PI) + np.log(w) + np.log(np.abs(bend))
    # (straddling 0 the two chances are subtracted themselves)
    middle = (low > -1.0) & (top > -1.0)
    plain = np.log(ndtr(top) - ndtr(low))
    out = np.where(middle, plain, apart)
    return np.where(w * np.maximum(1.0, np.abs(mid)) < 0.02, narrow, out)


def _logistic_range(z: _Array, w: _Array) -> _Array:
    return (
        z + w + _log1mexp(w) - np.logaddexp(0.0, z) - np.logaddexp(0.0, z + w)
    )


def _smallest_range(z: _Array, w: _Array) -> _Array:
    e = np.exp(z)
    return -e + _log1mexp(e * np.expm1(w))


def _smallest_ff(z: _Array) -> _Array:
    return _log1mexp(np.exp(z))


NORMAL = Law(
    lambda z: -0.5 * (z * z + _LOG_2PI),
    lambda z: -z,
    lambda z: np.ones_like(z),
    log_ndtr,
    lambda z: log_ndtr(-z),
    _normal_range,
)
LOGISTIC = Law(
    lambda z: -np.abs(z) - 2.0 * np.log1p(np.exp(-np.abs(z))),
    lambda z: -np.tanh(0.5 * z),
    lambda z: 0.5 / np.cosh(0.5 * np.clip(z, -700.0, 700.0)) ** 2,
    lambda z: -np.logaddexp(0.0, -z),
    lambda z: -np.logaddexp(0.0, z),
    _logistic_range,
)
#: The smallest extreme value law, G(z) = 1 - exp(-exp(z))
SMALLEST = Law(
    lambda z: z - np.exp(z),
    lambda z: 1.0 - np.exp(z),
    np.exp,
    _smallest_ff,
    lambda z: -np.exp(z),
    _smallest_range,
)
#: The largest, G(z) = exp(-exp(-z)): the other in the mirror
LARGEST = Law(
    lambda z: -z - np.exp(-z),
    lambda z: np.exp(-z) - 1.0,
    lambda z: np.exp(-z),
    lambda z: -np.exp(-z),
    lambda z: _smallest_ff(-z),
    lambda z, w: _smallest_range(-(z + w), w),
)


def _above(z: _Array, inside: _Array, below: float) -> _Array:
    """``inside`` above the start of the support, ``below`` before it."""
    return np.where(z > 0, inside, below)


#: Two laws that start at 0. Their densities are log-concave on z > 0, and a
#: unit still running before it adds nothing.
EXPONENTIAL = Law(
    lambda z: _above(z, -z, -np.inf),
    lambda z: -np.ones_like(z),
    np.zeros_like,
    lambda z: _above(z, _log1mexp(np.abs(z)), -np.inf),
    lambda z: _above(z, -z, 0.0),
    lambda z, w: _above(z, -z + _log1mexp(w), np.nan),
)
RAYLEIGH = Law(
    lambda z: _above(z, np.log(np.abs(z)) - 0.5 * z * z, -np.inf),
    lambda z: 1.0 / z - z,
    lambda z: 1.0 / z**2 + 1.0,
    lambda z: _above(z, _log1mexp(0.5 * z * z), -np.inf),
    lambda z: _above(z, -0.5 * z * z, 0.0),
    lambda z, w: _above(
        z, -0.5 * z * z + _log1mexp(w * (z + 0.5 * w)), np.nan
    ),
)


class LineRows(NamedTuple):
    """Rows whose ends are linear in the coordinates: a matrix each, a row
    of the data by a coordinate, and the rows' counts."""

    #: Ranges, by their lower end and their width
    low: _Array
    width: _Array
    n_range: _Array
    #: Found failed by an age
    left: _Array
    n_left: _Array
    #: Still running at one
    right: _Array
    n_right: _Array
    #: Exact failures: ``z``, and its slope in the age
    exact: _Array
    slope: _Array
    n_exact: _Array

    @property
    def count(self) -> float:
        return float(
            self.n_range.sum()
            + self.n_left.sum()
            + self.n_right.sum()
            + self.n_exact.sum()
        )


def log_likelihood(
    law: Law, rows: LineRows, at: _Array
) -> "tuple[float, _Array, _Array]":
    """The log-likelihood of ``rows`` at the coordinates ``at``, its
    gradient and minus its second derivative.

    Examples
    --------
    Two units failed by 0 and two after it, at a Logistic of mean 0:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters._line_laws import (
    ...     LOGISTIC, LineRows, log_likelihood,
    ... )
    >>> none, one = np.empty((0, 2)), np.array([[1.0, 0.0]])
    >>> few, two = np.empty(0), np.array([2.0])
    >>> rows = LineRows(
    ...     none, none, few, one, two, one, two, none, none, few
    ... )
    >>> value, slope, bend = log_likelihood(LOGISTIC, rows, np.zeros(2))
    >>> round(value / np.log(0.5), 9), slope.tolist(), bend.tolist()
    (4.0, [0.0, 0.0], [[1.0, 0.0], [0.0, 0.0]])
    """
    d = at.size
    value, grad, info = 0.0, np.zeros(d), np.zeros((d, d))
    if rows.n_range.size:
        z, w = rows.low @ at, rows.width @ at
        n = rows.n_range
        log_p = law.log_range(z, w)
        top = z + w
        p1 = np.exp(law.log_g(z) - log_p)
        p2 = np.exp(law.log_g(top) - log_p)
        value += float(n @ log_p)
        # By the lower end with the width held, and by the width
        s1, s2 = law.score(z), law.score(top)
        # (over a narrow range the first is the score at its middle, to the
        # square of the width: the difference would leave none of its digits)
        mid = z + 0.5 * w
        middle = law.score(mid)
        narrow = w * (1.0 + np.abs(mid) + np.abs(middle)) < 1e-5
        by_low = np.where(narrow, middle, p2 - p1)
        by_width = p2
        ll = np.where(narrow, law.bend(mid), by_low**2 - (p2 * s2 - p1 * s1))
        lw = by_low * by_width - p2 * s2
        ww = by_width**2 - p2 * s2
        L, W = rows.low, rows.width
        grad += L.T @ (n * by_low) + W.T @ (n * by_width)
        cross = L.T @ ((n * lw)[:, None] * W)
        info += (
            L.T @ ((n * ll)[:, None] * L)
            + cross
            + cross.T
            + W.T @ ((n * ww)[:, None] * W)
        )
    if rows.n_left.size:
        z, n = rows.left @ at, rows.n_left
        log_p = law.log_ff(z)
        p = np.exp(law.log_g(z) - log_p)
        value += float(n @ log_p)
        grad += rows.left.T @ (n * p)
        bend = n * p * (p - law.score(z))
        info += rows.left.T @ (bend[:, None] * rows.left)
    if rows.n_right.size:
        z, n = rows.right @ at, rows.n_right
        log_p = law.log_sf(z)
        p = np.exp(law.log_g(z) - log_p)
        value += float(n @ log_p)
        grad -= rows.right.T @ (n * p)
        bend = n * p * (p + law.score(z))
        info += rows.right.T @ (bend[:, None] * rows.right)
    if rows.n_exact.size:
        z, s, n = rows.exact @ at, rows.slope @ at, rows.n_exact
        value += float(n @ (law.log_g(z) + np.log(s)))
        grad += rows.exact.T @ (n * law.score(z)) + rows.slope.T @ (n / s)
        info += rows.exact.T @ ((n * law.bend(z))[:, None] * rows.exact)
        info += rows.slope.T @ ((n / s**2)[:, None] * rows.slope)
    return value, grad, info
