"""The maximum-likelihood fit of a Weibull, solved without a search.

With failures at known ages and units still running (no windows, no
intervals) the best scale at each shape ``b`` is a formula, and the best
shape is the one root of one rising function. Let ``u`` be the log age less
the mean log age of the failures, and ``v = b u``. Then

    P(b) = sum n e^v (v - 1) = 0,

summed over the units of both kinds with their counts ``n``. Newton's method
on it goes one way: from any start above the root every step goes down, and
none passes the root, so that no step has to be checked. Where there are more
than ``_FEW`` running units to a failure that is shown for ``e^(ab) P(b)``,
which has the same root and somewhat shorter steps, ``a`` growing with the log
of how many there are. From a start below the root one step leads above it.
The proofs are in
``docs/proofs/weibull_one_way.rst``.

A Gumbel is a Weibull in the log age, and a GumbelLEV is a Gumbel looked at
from the other end, where a unit found failed is what a running one is here.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    kinds_of_data,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

#: Up to this many running units to a failure the plain steps go one way, and
#: with ``e^(2 x)`` times as many those that are shorter by ``x``, up to this
#: ``x`` (Theorem 2)
_FEW, _FURTHEST = 10.0, 8.0
#: Many more steps than any fit has been seen to take (some 20)
_STEPS = 200
#: A step shorter than this, as a share of the shape, leaves no error that a
#: float can hold: the next would be its square
_SHORT = 1e-9

#: The families, with what each asks of the data, whether its ages are taken
#: by their logs, and whether they are looked at from the other end
_FAMILIES = {
    "Weibull_": ({"exact", "right"}, True, False),
    "Gumbel_": ({"exact", "right"}, False, False),
    "GumbelLEV_": ({"exact", "left"}, False, True),
}


class Solved(NamedTuple):
    """The best parameters, their covariance (the inverse of the observed
    information), the log-likelihood there, the most that it can be higher
    anywhere, and how many times the sums over the data were taken."""

    params: npt.NDArray
    covariance: npt.NDArray
    log_likelihood: float
    gap: float
    evaluations: int


class _Sums(NamedTuple):
    """At a shape: ``P``, the slope of ``P``, and the sums of ``e^v`` and of
    ``u e^v``, all over ``e^(b max u)``."""

    p: float
    rise: float
    size: float
    moment: float


def _sums(u: npt.NDArray, n: npt.NDArray, top: float, b: float) -> _Sums:
    v = b * u
    w = n * np.exp(v - b * top)
    uw = u * w
    size, moment = float(np.sum(w)), float(np.sum(uw))
    return _Sums(b * moment - size, float(uw @ v), size, moment)


def shape_of(
    u: npt.NDArray, n: npt.NDArray, failures: float
) -> "tuple[float, float, int] | None":
    """The root ``b`` of ``P`` for units at ``u``, the log age less its mean
    over the failures, with the counts ``n``, ``failures`` of them failures;
    how far below the highest the log-likelihood can be there; and the
    evaluations it took. ``None`` where there is no root, as no unit is above
    the failures' mean, and for 10^8 running units to a failure.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.one_way import shape_of
    >>> u = np.log([5.0, 8.0])
    >>> b, gap, evaluations = shape_of(u - u.mean(), np.ones(2), 2.0)
    >>> round(b * np.log(8 / 5), 5), gap < 1e-12
    (2.39936, True)
    """
    top, units = float(np.max(u)), float(np.sum(n))
    if not (top > 0 and np.isfinite(top)):
        return None
    many = (units - failures) / (_FEW * failures)
    shorter = 0.5 * np.log(many) if many > 1.0 else 0.0
    if shorter > _FURTHEST:
        return None
    # Never below the root (Theorem 1), and a guess: the shape with this
    # spread of the logs, by all the units
    highest = (1.0 + np.log(units / float(np.sum(n[u == top])))) / top
    spread = np.sqrt(float(n @ (u - n @ u / units) ** 2) / units)
    b = min(np.pi / np.sqrt(6.0) / spread, highest) if spread else highest
    at, asked = _sums(u, n, top, b), 1
    if at.p < 0:
        b = min(at.size / at.moment, highest) if at.moment > 0 else highest
        at, asked = _sums(u, n, top, b), 2
    while at.p > 0 and asked < _STEPS:
        # (b * size / (b * moment) is not above the root)
        step = at.p / (at.rise + shorter * at.moment / at.size * at.p)
        b -= step
        at, asked = _sums(u, n, top, b), asked + 1
        if step <= _SHORT * b:
            break
    # Theorem 4: the log-likelihood is concave in the log of the shape, with
    # the slope -failures * off; and 1 / (1 + off) of this shape is on the
    # other side of the root
    off = at.p / at.size
    if not (np.isfinite(b) and b > 0 and off > -1.0):
        return None
    return b, failures * abs(off * np.log1p(off)), asked


def solve(dist: Any, data: Any) -> "Solved | None":
    """The best parameters of ``dist``, one of the package's own Weibull,
    Gumbel and GumbelLEV, on ``data``, a ``SurpyvalData``: ``None`` for
    other laws and other data, and where there is no best one.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.one_way import solve
    >>> found = solve(Weibull, SurpyvalData([3, 5, 8, 9], c=[0, 0, 0, 1]))
    >>> found.params.round(3).tolist(), found.evaluations < 10
    ([7.619, 2.337], True)
    """
    known = _FAMILIES.get(family_of(dist))
    if known is None:
        return None
    rows, logs, mirrored = known
    kinds = kinds_of_data(data, dist.support)
    if not ("exact" in kinds and kinds <= rows):
        return None
    failed = np.asarray(data.x_o, dtype=float)
    n = np.asarray(data.n_o, dtype=float)
    others = np.asarray(data.x_l if mirrored else data.x_r, dtype=float)
    m = np.asarray(data.n_l if mirrored else data.n_r, dtype=float)
    if logs:
        # (a unit still running at age 0 says nothing)
        others, m = others[others > 0], m[others > 0]
    ages, counts = np.r_[failed, others], np.r_[n, m]
    if not (np.all(np.isfinite(ages)) and np.all(counts > 0)):
        return None
    if logs and not np.all(ages > 0):
        return None
    failures = float(np.sum(n))
    with np.errstate(all="ignore"):
        # Ages close to one another differ by more than their logs can hold:
        # they are measured from one of them
        origin = float(np.median(failed))
        if logs:
            apart = (ages - origin) / origin
            y = np.where(
                np.abs(apart) < 0.5, np.log1p(apart), np.log(ages / origin)
            )
        else:
            y = origin - ages if mirrored else ages - origin
        centre = float(n @ y[: len(n)]) / failures
        u = y - centre
        found = shape_of(u, counts, failures)
        if found is None:
            return None
        b, gap, asked = found
        top = float(np.max(u))
        size = _sums(u, counts, top, b).size
        # The log age at which the cumulative hazard is 1, on the scale of u
        at = top + np.log(size / failures) / b
        place = centre + at
        away = u - at
        hazard = counts * np.exp(b * away)
        # The information on that log age and on the shape
        across = -b * float(hazard @ away)
        of_shape = failures / b**2 + float(hazard @ away**2)
        spread = of_shape * failures * b**2 - across**2
        covariance = (
            np.array([[of_shape, -across], [-across, failures * b**2]])
            / spread
        )
        level = failures * (np.log(b * failures / size) - b * top - 1.0)
        if logs:
            level -= float(n @ np.log(failed))
            params = np.array([origin * np.exp(place), b])
            scale = np.array([params[0], 1.0])
        else:
            sign = -1.0 if mirrored else 1.0
            params = np.array([origin + sign * place, 1.0 / b])
            scale = np.array([sign, -1.0 / b**2])
        covariance = covariance * np.outer(scale, scale)
    gap = not_below_rounding(gap, failures)
    finite = np.all(np.isfinite(params)) and np.all(np.isfinite(covariance))
    if not (finite and spread > 0 and gap <= PROVEN_WITHIN):
        return None
    return Solved(params, covariance, float(level), gap, asked)
