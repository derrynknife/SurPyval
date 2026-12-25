"""Proof that an additive hazards fit whose hazard is linear in its
parameters is the maximum of its likelihood, over every parameter value.

On an Exponential baseline, and on a Rayleigh, the log-likelihood is concave
in the baseline's weight and the coefficients, and the limits of the support
are linear (:mod:`._linear_region`). A concave function is nowhere above its
tangent planes, so a fit inside the support is proven as any other concave
one is (:mod:`surpyval.utils.maximum_proof`).

Where the likelihood would go on rising past a limit the maximum is on it, and
no slope is 0 there. The limits that hold it take the slope up. With ``c_i >=
0`` the limits, and any weights ``m_i >= 0``,

.. math::
    \\ell(v) \\le \\Lambda(v) = \\ell(v) + \\sum_i m_i c_i(v)

at every ``v`` of the support. ``Lambda`` is concave too, and with the
multipliers of the constrained maximum for weights its slope there is 0: the
tangent planes of ``Lambda`` say how high it goes anywhere, and with it the
log-likelihood (Lagrange duality: Boyd & Vandenberghe 2004, ch. 5).

A group in which nobody failed adds a term linear in the parameters, and its
hazard, 0, is held by one limit alone. Nothing curves ``Lambda`` in that
direction: the multipliers level it exactly, or there is no proof.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import nnls

from surpyval.utils.maximum_proof import PROVEN_WITHIN, ceiling

from ._linear_region import LinearRegion, region_of_fit

#: The room to a limit, in standard errors, below which it can hold the fit:
#: none of them, for a fit inside the support, then the nearest.
_NEAR = (None, 1e-8, 1e-6, 1e-4)
#: The share of the greatest curvature below which there is none, and of the
#: greatest slope below which what is left of one is rounding.
_FLAT = 1e-9
#: The share of the greatest slope that a limit takes up where it holds the
#: fit.
_HOLDS = 1e-6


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
    _, sizes, turned = np.linalg.svd(np.linalg.qr(bend, mode="r"))
    curved = int(np.sum(sizes > _FLAT * sizes[0]))
    along, level_in = turned[:curved].T, turned[curved:].T
    inverse_root = np.linalg.inv(np.linalg.qr(bend @ along, mode="r"))
    steepest = float(np.max(np.abs(region.lived * unit)))

    def full(y: npt.NDArray) -> npt.NDArray:
        return v + unit * (along @ y)

    for near in _NEAR:
        weights, on = np.zeros(0), np.zeros(0, dtype=int)
        if near is not None:
            on = np.flatnonzero(room <= near * length)
            if on.size == 0:
                continue
            found = _multipliers(
                walls[on] / length[on, None], slope, along, level_in
            )
            if found is None:
                continue
            weights = found / length[on]
        push = weights @ walls[on]
        if np.any(np.abs(level_in.T @ (slope + push)) > _FLAT * steepest):
            continue
        top = ceiling(
            lambda y, push=push: along.T  # type: ignore[misc]
            @ (region.log_likelihood(full(y))[1] * unit + push),
            np.zeros(curved),
            inverse_root,
            lambda y: bool(np.isfinite(region.log_likelihood(full(y))[0])),
        )
        if top is not None:
            holds = on[weights * length[on] > _HOLDS * steepest]
            by_covariates = np.any(rows[holds][:, region.free > 0], axis=1)
            return Ceiling(
                top + float(weights @ room[on]),
                bool(np.any(by_covariates)),
                not np.all(by_covariates),
            )
    return None


class Proof(NamedTuple):
    """What :func:`prove` found."""

    #: The parameters of the maximum.
    params: npt.NDArray
    #: The most that the log-likelihood can be above theirs anywhere.
    gap: float
    #: Whether an observation holds them on the boundary of the support.
    held: bool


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
    both = np.vstack([along.T, level_in.T / _FLAT])
    try:
        found, _ = nnls(both @ walls.T, -(both @ slope))
    except RuntimeError:
        return None
    # Which walls hold is settled. How hard, to the last digit: the great
    # weight on some directions takes digits from the others
    holds = found > 0
    pushes = walls[holds].T
    level = level_in.T @ pushes
    exact = np.linalg.lstsq(level, -(level_in.T @ slope), rcond=None)[0]
    _, sizes, turned = np.linalg.svd(level)
    spare = turned[int(np.sum(sizes > _FLAT)) :].T
    exact += (
        spare
        @ np.linalg.lstsq(
            along.T @ pushes @ spare,
            -(along.T @ (slope + pushes @ exact)),
            rcond=None,
        )[0]
    )
    if np.all(exact > 0):
        found[holds] = exact
    return found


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
    which its parameter only tends to: such a fit stays where its search
    stopped, near enough or not. (Each step further takes digits from the
    covariance, and its Wald bounds with them.)"""
    with np.errstate(all="ignore"):
        region = region_of_fit(fitter, data, params, free)
        if region is None or not _agree(region.top, neg_ll):
            return None
        found = ceiling_over(region)
        if found is not None and found.near:
            return Proof(params, found.gap, found.held)
        if (found is not None and found.at_0) or not region.settle():
            return None
        found = ceiling_over(region)
        if found is None or found.at_0 or not found.near:
            return None
        return Proof(region.own(region.estimate), found.gap, found.held)


def _agree(level: float, neg_ll: float) -> bool:
    return abs(level + neg_ll) <= 1e-8 * max(1.0, abs(neg_ll))
