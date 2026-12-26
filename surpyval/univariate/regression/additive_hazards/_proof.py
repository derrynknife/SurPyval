"""Proof that an additive hazards fit whose hazard is linear in its
parameters is the maximum of its likelihood, over every parameter value.

On an Exponential baseline, and on a Rayleigh, the log-likelihood ``l`` is
concave in the baseline's weight and the coefficients, and the limits of the
support, ``c_i >= 0``, are linear (:mod:`._linear_region`). A concave function
is nowhere above its tangent planes. So with any points ``p_j``, any weights
``w_j >= 0`` that add up to 1 and any ``m_i >= 0``, at every ``v`` of the
support

.. math::
    \\ell(v) \\le \\sum_j w_j \\{\\ell(p_j) + \\nabla \\ell(p_j)'(v - p_j)\\}
    + \\sum_i m_i c_i(v)

The right side is linear in ``v``. Where the weights balance the slopes, those
of the planes and of the limits together, it is the same everywhere: a ceiling
over the whole support (Lagrange duality: Boyd & Vandenberghe 2004, ch. 5).
Inside the support the planes balance by themselves. Where the likelihood would
go on rising past a limit, the ``m_i`` are how hard it is held there.

The balance is over every parameter. In a direction in which nothing curves the
likelihood, as that of the hazard of a group in which nobody failed, only the
limits can level the slope, near ones or far: a slope of a billionth of the
others', left over there, can be worth more than all the rest, as the support
goes on for ever. What is left in the end is rounding, and it is counted: the
weights have to be able to take up all that it can be, in every direction at
once (:func:`_ceiling`), or there is no proof.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog, nnls

from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from ._linear_region import (
    LinearRegion,
    baseline_is_constant,
    region_of_fit,
)

#: The room to a limit, in standard errors, below which it is first tried for
#: holding the fit: none of them, for a fit inside the support, then the
#: nearest.
_NEAR = (None, 1e-8, 1e-6, 1e-4)
#: How far from the end of the next Newton step the planes are placed, in
#: standard errors (as ``maximum_proof.SIZES``).
_SIZES = (1e-4, 1e-5, 5e-4)
#: The share of the greatest curvature below which a direction is taken to
#: have none, so that no plane is placed along it. (That finds the proof, and
#: is no part of it.)
_FLAT = 1e-14
#: The share of the greatest slope that a limit takes up where it holds the
#: fit.
_HOLDS = 1e-6
#: How far short a fit whose baseline is best at 0 is left.
_AT_0 = 0.01
#: The rounding allowed for in a sum, as a share of its terms' sizes.
_ROUNDING = 64.0 * float(np.finfo(float).eps)


class Ceiling(NamedTuple):
    """What :func:`ceiling_over` found."""

    #: The most that the log-likelihood can be above its value at the
    #: estimate, anywhere in the support.
    gap: float
    #: Whether an observation holds the estimate on the boundary of the
    #: support, its hazard 0 there by its covariates.
    held: bool
    #: Whether the baseline does, at 0.
    no_baseline: bool

    @property
    def near(self) -> bool:
        """Whether the estimate is the maximum, to within the tolerance."""
        return self.gap <= PROVEN_WITHIN

    @property
    def at_0(self) -> bool:
        """Whether a baseline of 0 alone holds the estimate."""
        return self.no_baseline and not self.held


def ceiling_over(region: LinearRegion) -> Ceiling | None:
    """How high the log-likelihood goes over the estimate of ``region``;
    ``None`` where that is not proven."""
    v = region.estimate[region.free]
    rows, offset = region.limits
    level, slope, bend = region.log_likelihood(v)
    room = rows @ v + offset
    if not (np.isfinite(level) and np.all(room >= 0)):
        return None
    # In units in which each parameter's own curvature is 1, or, for one with
    # none, its slope
    size = np.linalg.norm(bend, axis=0)
    size = np.where(size > 0, size, np.abs(region.lived))
    unit = 1.0 / np.where(size > 0, size, 1.0)
    walls, bend, slope = rows * unit, bend * unit, slope * unit
    length = np.linalg.norm(walls, axis=1)
    walls, room = walls / length[:, None], room / length
    room = room + _ROUNDING * (np.abs(rows) @ np.abs(v) + np.abs(offset)) / (
        length
    )
    _, sizes, turned = finite_svd(np.linalg.qr(bend, mode="r"))
    curved = int(np.sum(sizes > _FLAT * sizes[0]))
    if not curved:
        # (each row all but certain: nothing to put a plane beside)
        return None
    along, level_in = turned[:curved].T, turned[curved:].T
    # One standard error in each direction with curvature
    step = along @ np.linalg.inv(np.linalg.qr(bend @ along, mode="r"))
    corners = np.vstack([np.eye(curved), np.full(curved, -(curved**-0.5))])

    events = np.vstack([region.failed[0], region.ended[0]]) * unit

    def slope_at(point: npt.NDArray) -> _Slope | None:
        value, slope, _ = region.log_likelihood(point)
        if not np.isfinite(value):
            return None
        return _Slope(slope * unit, *_rounding(region, point, unit))

    here = slope_at(v)
    assert here is not None

    def planes(centre: npt.NDArray, far: float) -> _Planes | None:
        points = v + unit * ((centre + far * corners) @ step.T)
        at = (points - v) / unit
        found = [slope_at(point) for point in points]
        if any(each is None for each in found):
            return None
        made = _Planes(*(np.array(part) for part in zip(*found)))
        # Each plane's height at the estimate, above the likelihood there: by
        # concavity no less than from the slopes at the two
        heights = np.sum((here.slope - made.slopes) * at, axis=1)
        heights += np.sum((made.sums + here.sums) * np.abs(at), axis=1)
        heights += np.sum((made.each + here.each) * np.abs(at @ events.T), 1)
        return made._replace(heights=heights)

    for near in _NEAR:
        push = np.zeros(room.size)
        if near is not None:
            on = np.flatnonzero(room <= near)
            if on.size == 0:
                continue
            found = _multipliers(walls[on], slope, along, level_in)
            if found is None:
                continue
            push[on] = found
        centre = step.T @ (slope + push @ walls)
        if not float(centre @ centre) <= PROVEN_WITHIN:
            # (the ceiling is the square of the Newton step above, at least)
            continue
        for far in _SIZES:
            made = planes(centre, far)
            if made is None:
                continue
            share = made.balance(push @ walls, step)
            if share is None:
                continue
            gap = _ceiling(made, events, share, walls, room, push)
            if gap is None and level_in.size:
                more = _levelled(
                    walls, room, push, share @ made.slopes, level_in
                )
                if more is not None:
                    push = more
                    gap = _ceiling(made, events, share, walls, room, push)
            if gap is None:
                continue
            steepest = float(np.max(np.abs(region.lived * unit)))
            holds = np.flatnonzero(push > _HOLDS * steepest)
            by_covariates = ~region.of_baseline[holds]
            return Ceiling(
                gap, bool(np.any(by_covariates)), not np.all(by_covariates)
            )
    return None


def _rounding(
    region: LinearRegion, v: npt.NDArray, unit: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """What rounding can do to the slope of the log-likelihood at ``v``: to
    each event's part of it, along what the event reads of the parameters (a
    hazard is a difference of large numbers where the covariates are far from
    0), and to each parameter's sum."""
    size = np.abs(v)
    rows, offset = region.failed
    h = rows @ v + offset
    part = region.n_failed / h
    each = [part / h * (np.abs(rows) @ size + np.abs(offset))]
    sums = region.lived_through * unit + part @ (np.abs(rows) * unit)
    rows, offset = region.ended
    left = 1.0 / np.expm1(rows @ v + offset)
    part = region.n_ended * left
    through = region.ended_through
    each.append(part * (1 + left) * (through @ size + np.abs(offset)))
    sums = sums + part @ (through * unit)
    return _ROUNDING * np.concatenate(each), _ROUNDING * sums


class _Slope(NamedTuple):
    """The slope of the log-likelihood at a point, and the most rounding in
    each event's part of it and in each parameter's sum."""

    slope: npt.NDArray
    each: npt.NDArray
    sums: npt.NDArray


class _Planes(NamedTuple):
    """Tangent planes of the log-likelihood, near the estimate: the
    :class:`_Slope` of each, and their heights at the estimate above the
    likelihood there."""

    slopes: npt.NDArray
    each: npt.NDArray
    sums: npt.NDArray
    heights: npt.NDArray = np.zeros(0)

    def balance(
        self, push: npt.NDArray, step: npt.NDArray
    ) -> npt.NDArray | None:
        """The weights with which the planes, each with ``push`` added to its
        slope, are level along the columns of ``step``."""
        G = (self.slopes + push) @ step
        size = max(float(np.max(np.abs(G), initial=0.0)), 1e-300)
        ones = np.ones(len(G))
        try:
            share = np.linalg.solve(
                np.vstack([G.T / size, ones]), np.eye(len(G))[-1]
            )
        except np.linalg.LinAlgError:
            return None
        return share if np.all(share > 0) else None


def _ceiling(
    planes: _Planes,
    events: npt.NDArray,
    share: npt.NDArray,
    walls: npt.NDArray,
    room: npt.NDArray,
    push: npt.NDArray,
) -> float | None:
    """The ceiling of the planes with the weights ``share`` and the limits
    with ``push``, or ``None`` where the two do not balance.

    They never do to the last digit. But where the slopes of the planes and
    limits in use span every direction, a small change of their weights takes
    up whatever is left, and there is an exact balance beside this one. The
    change needed for what is left here, and for all that rounding can have
    done to the slopes, is found. Made with slopes that are out themselves it
    leaves something again, at most the same share of what was there as it is
    of the weights, and so on: with a change of less than half of each weight
    all of them together are less than twice the first. That is what is
    allowed, and its cost is counted."""
    on = np.flatnonzero(push > 0)
    d = walls.shape[1]
    columns = np.vstack(
        [
            np.column_stack([planes.slopes, np.ones(share.size)]),
            np.column_stack([walls[on], np.zeros(on.size)]),
        ]
    )
    cost = np.r_[planes.heights, room[on]]
    weights = np.r_[share, push[on]]
    # (each column in its own size)
    wide = np.linalg.norm(columns, axis=1)
    scaled, weights, cost = (
        columns / wide[:, None],
        weights * wide,
        cost / wide,
    )
    U, sizes, Vt = finite_svd(scaled, full_matrices=False)
    if sizes.size < d + 1 or not sizes[-1] > _FLAT * sizes[0]:
        return None
    takes_up = (U / sizes) @ Vt
    target = np.eye(d + 1)[d]
    for _ in range(3):
        weights = weights + takes_up @ (target - weights @ scaled)
    if not np.all(weights > 0):
        return None
    left = np.abs(target - weights @ scaled)
    left += _ROUNDING * (np.abs(weights) @ np.abs(scaled))
    share = weights[: share.size] / wide[: share.size]
    left[:d] += share @ planes.sums
    change = np.abs(takes_up) @ left
    change += np.abs(takes_up[:, :d] @ events.T) @ (share @ planes.each)
    if not np.all(2 * change < weights):
        return None
    return float(cost @ (weights + 2 * change))


def _multipliers(
    walls: npt.NDArray,
    slope: npt.NDArray,
    along: npt.NDArray,
    level_in: npt.NDArray,
) -> npt.NDArray | None:
    """How hard each of ``walls`` holds against ``slope``, none of them
    pulling: with what is left of it as small as can be, first in the
    directions ``level_in``, in which there is no curvature to turn it, and
    then in the others, ``along``."""
    both = np.vstack([along.T, level_in.T * 1e9])
    try:
        found, _ = nnls(both @ walls.T, -(both @ slope))
    except RuntimeError:
        return None
    # Which walls hold is settled. How hard, to the last digit: the great
    # weight on some directions takes digits from the others
    holds = found > 0
    pushes = walls[holds].T
    level = level_in.T @ pushes
    exact = finite_lstsq(level, -(level_in.T @ slope), rcond=None)[0]
    _, sizes, turned = finite_svd(level)
    spare = turned[int(np.sum(sizes > 1e-9)) :].T
    exact += (
        spare
        @ finite_lstsq(
            along.T @ pushes @ spare,
            -(along.T @ (slope + pushes @ exact)),
            rcond=None,
        )[0]
    )
    if np.all(exact > 0):
        found[holds] = exact
    return found


def _levelled(
    walls: npt.NDArray,
    room: npt.NDArray,
    push: npt.NDArray,
    slope: npt.NDArray,
    level_in: npt.NDArray,
) -> npt.NDArray | None:
    """``push`` with what it leaves of ``slope``, in the directions
    ``level_in`` with no curvature, taken up by the limits in which that costs
    the least, however far they are (a linear programme)."""
    left = -(level_in.T @ (slope + push @ walls))
    size = float(np.max(np.abs(left)))
    if size == 0:
        return None
    found = linprog(
        np.minimum(room / PROVEN_WITHIN, 1e9),
        A_eq=level_in.T @ walls.T,
        b_eq=left / size,
        bounds=np.column_stack([-push / size, np.full(push.size, np.inf)]),
    )
    if found.status != 0:
        return None
    return np.maximum(push + size * np.asarray(found.x), 0.0)


class Proof(NamedTuple):
    """What :func:`prove` found."""

    #: The parameters of the maximum.
    params: npt.NDArray
    #: The most that the log-likelihood can be above theirs anywhere, where
    #: that is proven to be within ``PROVEN_WITHIN``.
    gap: float | None
    #: The log-likelihood there.
    level: float
    #: Whether an observation holds them on the boundary of the support.
    held: bool


def prove(
    fitter: Any,
    data: Any,
    params: npt.NDArray,
    free: list[int],
    neg_ll: float,
) -> Proof | None:
    """The maximum, at ``params`` where they are within ``PROVEN_WITHIN`` of
    it; ``None`` where that is not proven, as for every baseline but an
    Exponential and a Rayleigh. ``neg_ll`` is the fit's at ``params``, which
    the likelihood here has to agree with.

    Where the covariates give all of the hazard the baseline is best at 0,
    which its parameter only tends to. Such a fit stays where its search
    stopped, with no proof, unless it is more than ``_AT_0`` short: all that
    it is short by is that the baseline is not nearer to 0. (Each step
    further takes digits from the covariance, and its Wald bounds with
    them.)"""
    with np.errstate(all="ignore"):
        regions: list[LinearRegion] = []
        for region in _views(fitter, data, params, free):
            if not (regions or _agree(region.top, neg_ll)):
                return None
            regions.append(region)
            found = ceiling_over(region)
            if found is None:
                continue
            gap = found.gap + abs(region.top + neg_ll)
            if gap <= PROVEN_WITHIN:
                return Proof(params, gap, region.top, found.held)
            if found.at_0 and gap <= _AT_0:
                return Proof(params, None, region.top, False)
        for region in regions:
            found = ceiling_over(region) if region.settle() else None
            if found is not None and found.near:
                there = region.own(region.estimate)
                top = region.log_likelihood(region.estimate[region.free])[0]
                return Proof(there, found.gap, top, found.held)
    return None


def _views(
    fitter: Any, data: Any, params: npt.NDArray, free: list[int]
) -> Iterator[LinearRegion]:
    """The fit's :class:`LinearRegion`, and where the baseline's hazard is
    constant the same with the covariates measured from a unit's: the one that
    failed at the lowest hazard. From 0 a hazard can be the small difference
    of two large numbers, where the covariates are far from it or one group's
    hazard is a millionth of another's, and rounding hides the maximum."""
    region = region_of_fit(fitter, data, params, free)
    if region is None:
        return
    yield region
    if not baseline_is_constant(region.baseline) or 0 not in free:
        return
    h = region.reads_h(data.x_o, data.Z_o) @ region.estimate
    if h.size:
        lowest = np.asarray(data.Z_o, dtype=float)[int(np.argmin(h))]
        region = region_of_fit(fitter, data, params, free, lowest)
        if region is not None:
            yield region


def level_at(
    fitter: Any, data: Any, params: npt.NDArray, free: list[int]
) -> float:
    """The log-likelihood at ``params`` as they are, with the covariates
    measured from where a hazard loses the fewest digits (:func:`_views`)."""
    with np.errstate(all="ignore"):
        *_, region = _views(fitter, data, params, free)
    return region.top


def _agree(level: float, neg_ll: float) -> bool:
    return abs(level + neg_ll) <= 1e-8 * max(1.0, abs(neg_ll))
