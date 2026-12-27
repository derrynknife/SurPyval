"""The maximum-likelihood fit of a Weibull, worked out without a search.

With failures at known ages and units still running (no windows, no
intervals) the best scale at each shape ``b`` is a formula, and the best
shape is the one root of one equation. Let ``u`` be the log age less the mean
log age of the failures, and ``m`` the mean of ``u`` over the units of both
kinds, each with the weight ``n e^(b u)``. Then the best shape is where

    b m = 1.

``b m`` is below 1 at every shape below the best, and above 1 at every shape
above it, by at least as much as the shape itself is off, in parts of the
best. So each look at the data moves one of two ends between which the best
shape is, and says how far off the shape can be. The next shape is a product,
of this one and a factor that would be exact if ``log(b m)`` were a parabola
in ``log b``, nearly (Halley's); where that leaves the two ends, or gets no
nearer, it is their geometric mean. That ends for all data, after a number of
looks with a proven limit: ``docs/proofs/weibull_direct_looks.rst``, Theorem
7. Three to five looks do for ordinary data.

``docs/proofs/weibull_one_way.rst`` has another way to the same shape, with
steps that go one way. The tests hold the one to the other.

A Gumbel is a Weibull in the log age, and a GumbelLEV is a Gumbel looked at
from the other end, where a unit found failed is what a running one is here.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import lambertw

from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    kinds_of_data,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

#: Nearer to 1 than this ``b m`` is not looked at again
_NEAR = 1e-14
#: Nor is it after the look that follows a factor this close to 1: what was
#: left was of the size of its cube
_LAST = 1e-5
#: Many more looks than any data need: 37 is the proven limit for a million
#: failures at different ages, and 12 the most seen
_LOOKS = 300

#: How a fit says that it was worked out this way (``model.optimizer``)
DIRECT = "direct"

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
    log-likelihood can be; and how many times the data were looked at."""

    shape: npt.NDArray
    centre: npt.NDArray
    gap: npt.NDArray
    evaluations: npt.NDArray


def shapes_of(y: npt.NDArray, failed: npt.NDArray, n: npt.NDArray) -> Shapes:
    """The best shape for units at the log ages ``y``, those that are
    ``failed`` failures and the others still running, for each row of the
    counts or weights ``n`` (0 for a unit that is not in that sample). There
    is none for a row where no unit is above the mean of its failures.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters.direct_shape import (
    ...     shapes_of,
    ... )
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
        since = np.where(n[:, failed] > 0, y[failed] - last[:, None], 0.0)
        centre = last + np.sum(n[:, failed] * since, axis=1) / failures
        # (a unit that is not there adds nothing wherever it is put)
        u = np.where(n > 0, y - centre[:, None], 0.0)
        top = np.max(u, axis=1)
        # The two ends (Lemma 1), and a guess: the shape with this spread of
        # the logs, by all the units
        oldest = np.sum(np.where(u == top[:, None], n, 0.0), axis=1)
        most = 1.0 + lambertw((units - oldest) / (np.e * oldest)).real
        low, high = 1.0 / top, most / top
        near = 1.0 / (128.0 * units / failures * most)
        off = u - (np.sum(n * u, axis=1) / units)[:, None]
        spread = np.sqrt(np.sum(n * off**2, axis=1) / units)
        b = np.clip(np.pi / np.sqrt(6.0) / spread, low, high)

        # (the samples that are not done, by their rows)
        todo = np.flatnonzero((failures > 0) & (top > 0) & np.isfinite(b))
        before = np.full(len(n), np.inf)
        settled = np.zeros(len(n), dtype=bool)
        for looks in range(1, _LOOKS + 1):
            if not len(todo):
                break
            now, x = b[todo], u[todo]
            # The mean of u, and the spread and the skew of b u about it
            w = n[todo] * np.exp(now[:, None] * (x - top[todo][:, None]))
            size = np.sum(w, axis=1)
            mean = np.sum(w * x, axis=1) / size
            v = now[:, None] * (x - mean[:, None])
            w *= v
            second = np.sum(w * v, axis=1) / size
            third = np.sum(w * v * v, axis=1) / size
            product = now * mean
            p = product - 1.0
            far = np.abs(p)
            done = (far <= _NEAR) | (settled[todo] & np.isfinite(p))
            ended = todo[done]
            out.shape[ended], out.centre[ended] = now[done], centre[ended]
            # The log-likelihood is concave in the shape, its slope is
            # -failures * p / b, and b / (1 + p) is on the other side of the
            # best (weibull_one_way, Theorem 4)
            out.gap[ended] = failures[ended] * p[done] ** 2 / product[done]
            out.evaluations[ended] = looks
            low[todo] = np.where(p <= 0, now, low[todo])
            high[todo] = np.where(p <= 0, high[todo], now)
            # Halley's factor, by the slopes of log(b m) in log b
            h = np.log(product)
            g = second / product
            slope, bend = 1.0 + g, g + third / product - g * g
            factor = np.exp(-2.0 * h * slope / (2.0 * slope**2 - h * bend))
            after = now * factor
            nearer = (after > low[todo]) & (after < high[todo])
            nearer &= far <= 0.5 * before[todo]
            # (with units still running the mean can be below 0)
            take = (mean > 0) & (nearer | (far <= near[todo]))
            before[todo] = np.where(take, far, before[todo])
            settled[todo] = take & (np.abs(factor - 1.0) <= _LAST)
            b[todo] = np.where(take, after, np.sqrt(low[todo] * high[todo]))
            todo = todo[~done]
    return out


def solve(dist: Any, data: Any) -> "Solved | None":
    """The best parameters of ``dist``, one of the package's own Weibull,
    Gumbel and GumbelLEV, on ``data``, a ``SurpyvalData``: ``None`` for
    other laws and other data, and where there is no best one.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.direct_shape import solve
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
