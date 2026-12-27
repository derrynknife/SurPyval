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
#: More steps than any fit has been seen to take: some 20 at most with up to
#: 100 running units to a failure, and on samples built to be hard 55 with
#: 10,000 and 184 with 80 million
_STEPS = 1000
#: After a step shorter than this, as a share of the shape, the next would be
#: of the size of its square: the bound on the gap says what is left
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


class Shapes(NamedTuple):
    """For each row of counts: the best shape, ``nan`` where there is none;
    the mean log age of the failures; how far below the highest the
    log-likelihood can be; and how many times the sums were taken."""

    shape: npt.NDArray
    centre: npt.NDArray
    gap: npt.NDArray
    evaluations: npt.NDArray


class _Sums(NamedTuple):
    """At a shape: ``P``, the slope of ``P``, and the sums of ``e^v`` and of
    ``u e^v``, all over ``e^(b max u)``."""

    p: npt.NDArray
    rise: npt.NDArray
    size: npt.NDArray
    moment: npt.NDArray


def _sums(
    u: npt.NDArray, n: npt.NDArray, top: npt.NDArray, b: npt.NDArray
) -> _Sums:
    """The sums along the last axis, for each row a shape ``b``."""
    v = b[:, None] * u
    w = n * np.exp(v - (b * top)[:, None])
    uw = u * w
    size, moment = np.sum(w, axis=1), np.sum(uw, axis=1)
    return _Sums(b * moment - size, np.sum(uw * v, axis=1), size, moment)


def shapes_of(y: npt.NDArray, failed: npt.NDArray, n: npt.NDArray) -> Shapes:
    """The best shape for units at the log ages ``y``, those that are
    ``failed`` failures and the others still running, for each row of the
    counts or weights ``n`` (0 for a unit that is not in that sample). There
    is none for a row where no unit is above the mean of its failures, and
    none is given for one with 10^8 running units to a failure, or that is
    not done in ``_STEPS``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.one_way import shapes_of
    >>> y, failed = np.array([1.0, 2.0, 2.5]), np.array([True, True, False])
    >>> counts = np.array([[1, 1, 0], [1, 1, 3], [1, 0, 0]])
    >>> found = shapes_of(y, failed, counts)
    >>> found.shape.round(5)
    array([2.39936, 1.16872,     nan])
    """
    n = np.atleast_2d(np.asarray(n, dtype=float))
    out = Shapes(*(np.full(len(n), np.nan) for _ in range(4)))
    with np.errstate(all="ignore"):
        failures, units = np.sum(n[:, failed], axis=1), np.sum(n, axis=1)
        # (counted from the last failure, so that the mean of failures that
        # are all at one age is that age, to the last digit)
        there = np.where(n[:, failed] > 0, y[failed], -np.inf)
        last = np.max(there, axis=1, initial=-np.inf)
        before = np.where(n[:, failed] > 0, y[failed] - last[:, None], 0.0)
        centre = last + np.sum(n[:, failed] * before, axis=1) / failures
        # (a unit that is not there adds nothing wherever it is put)
        u = np.where(n > 0, y - centre[:, None], 0.0)
        top = np.max(u, axis=1)
        shorter = 0.5 * np.log(
            np.maximum((units - failures) / (_FEW * failures), 1.0)
        )
        # Never below the root (Theorem 1), and a guess: the shape with this
        # spread of the logs, by all the units
        at_top = np.sum(np.where(u == top[:, None], n, 0.0), axis=1)
        highest = (1.0 + np.log(units / at_top)) / top
        off = u - (np.sum(n * u, axis=1) / units)[:, None]
        spread = np.sqrt(np.sum(n * off**2, axis=1) / units)
        b = np.fmin(np.pi / np.sqrt(6.0) / spread, highest)

        # (the samples that are not done, by their rows)
        todo = np.flatnonzero(
            (failures > 0)
            & (top > 0)
            & np.isfinite(b)
            & (b > 0)
            & (shorter <= _FURTHEST)
        )
        short = np.zeros(len(n), dtype=bool)
        for asked in range(1, _STEPS + 1):
            if not len(todo):
                break
            now = b[todo]
            at = _sums(u[todo], n[todo], top[todo], now)
            # Theorem 4: the log-likelihood is concave in the shape, its
            # slope is -failures * p / b, and b / (1 + p) is on the other
            # side of the root
            p = at.p / at.size
            done = (short[todo] & np.isfinite(p)) | (p == 0)
            # (only the first can be below the root, but for the rounding)
            below = p < 0
            done |= below & (asked > 2)
            ended = todo[done]
            out.shape[ended], out.centre[ended] = now[done], centre[ended]
            out.gap[ended] = failures[ended] * p[done] ** 2 / (1.0 + p[done])
            out.evaluations[ended] = asked
            up = np.where(at.moment > 0, at.size / at.moment, np.inf)
            less = shorter[todo] * at.moment / at.size
            step = at.p / (at.rise + less * at.p)
            b[todo] = np.where(below, np.fmin(up, highest[todo]), now - step)
            short[todo] = ~below & (step <= _SHORT * now)
            todo = todo[~done]
    return out


def solve(dist: Any, data: Any) -> "Solved | None":
    """The best parameters of ``dist``, one of the package's own Weibull,
    Gumbel and GumbelLEV, on ``data``, a ``SurpyvalData``: ``None`` for
    other laws and other data, and where there is no best one.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.one_way import solve
    >>> found = solve(Weibull, SurpyvalData([3, 5, 8, 9], c=[0, 0, 0, 1]))
    >>> found.params.round(3).tolist(), found.evaluations < 12
    ([7.71, 2.263], True)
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
        found = shapes_of(y, np.arange(len(y)) < len(n), counts)
        b, centre, gap, asked = (float(v[0]) for v in found)
        if not np.isfinite(b):
            return None
        u = y - centre
        top = float(np.max(u))
        size = float(np.sum(counts * np.exp(b * (u - top))))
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
    gap = not_below_rounding(gap, max(failures, abs(float(level))))
    finite = np.all(np.isfinite(params)) and np.all(np.isfinite(covariance))
    if not (finite and spread > 0 and gap <= PROVEN_WITHIN):
        return None
    return Solved(params, covariance, float(level), gap, int(asked))
