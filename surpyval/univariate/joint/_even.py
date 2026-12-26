r"""The integral over an item's varying path parameters where a reading known
as a range cuts it off.

A reading below a limit takes away the parameters whose path is above it,
over a distance of the noise. An adaptive Gauss-Hermite grid
(:func:`._likelihood.adaptive_nodes`) follows that where the distance is not
small beside what is not known of the item; where most of an item's readings
are below the limit, and the noise is small, it does not. Its points are far
apart, and most of them are far out, where nothing is.

There the points are evenly apart instead, on the box, along the axes of the
item's root at its mode, that holds all of the integrand but
``exp(-DROP)`` of its peak (:func:`even_nodes`). The error of the rule falls
as ``exp(-2 pi^2 (s / h)^2)`` for a cut of width ``s`` and points ``h`` apart,
so half the distance gives four times the digits. Of 60 random items most of
whose readings were below a limit, with a noise of 0.15 beside a spread of
about 0.5, the log-likelihood was off, for nine in ten and at the worst, by

===================  =======  =======
points               90%      worst
===================  =======  =======
15 (Gauss-Hermite)   2e-3     1e-2
41 (Gauss-Hermite)   2e-5     3e-4
33 (evenly apart)    1e-6     9e-5
===================  =======  =======

and with a noise of 0.05 by 1e-2 at nine in ten with 41 points, 6e-3 with 33
evenly apart and 2e-5 with 65.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from ._likelihood import (
    JointArrays,
    Model,
    adaptive_nodes,
    log_integrals,
    log_integrand,
)
from ._ranges import APART, EVEN, POINTS

#: The integrand is left out where it is below its peak by this, in logs.
DROP = 18.0
#: The points a parameter that the box is looked for with, how far each way
#: it is at first, in the root's scale, how many of their steps further it
#: goes where the integrand is not down at its end, and the most turns.
LOOK = 17
FAR = 6.0
FURTHER = 6
TURNS = 8


def fewer(points: int) -> int:
    """How many points a parameter an item's ``points`` are held against:
    about three quarters."""
    if points <= POINTS:
        return points - 4
    return 3 * (points - 1) // 4 + 1


def pruned(model: Model) -> bool:
    """Whether the Gauss-Hermite points of an item with a reading known as a
    range leave out those of negligible weight: with three varying parameters
    they do, 1,959 of 3,375 being left."""
    return model.prune or model.layout.q > 2


def nodes_of(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    own: tuple,
    points: int,
    ends: tuple,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The items' nodes ``(b, logw)`` at their modes and roots ``own``, by the
    rule that has ``points`` a parameter; ``ends``: the ages, whether each
    failed and the ends of their failing, as :func:`log_integrals` takes
    them."""
    if points <= POINTS:
        mode, root = own
        return adaptive_nodes(mode, root, points, pruned(model))
    return even_nodes(theta, model, arrays, own, points, ends)


def _lattice(points: int, q: int) -> npt.NDArray:
    """The places ``(points ** q, q)`` of a lattice's points, from 0."""
    each = np.meshgrid(*[np.arange(points)] * q, indexing="ij")
    return np.stack([v.ravel() for v in each], axis=-1)


def _box(value: Any, n: int, q: int) -> npt.NDArray:
    """The box ``(n, 2, q)`` of each of ``n`` items that holds its integrand,
    whose log is ``value(z)``, down to :data:`DROP` below its peak."""
    at = _lattice(LOOK, q)
    box = np.tile(np.array([[-FAR], [FAR]]), (n, 1, q))
    peak = np.full(n, -np.inf)
    for _ in range(TURNS):
        step = (box[:, 1] - box[:, 0]) / (LOOK - 1)
        v = value(box[:, :1] + at[None] * step[:, None])
        v = np.where(np.isnan(v), -np.inf, v)
        peak = np.maximum(peak, v.max(axis=1))
        on = (v > (peak - DROP)[:, None])[..., None]
        first = np.where(on, at[None], LOOK - 1).min(axis=1)
        last = np.where(on, at[None], 0).max(axis=1)
        short = first == 0, last == LOOK - 1
        low = box[:, 0] + step * np.where(short[0], -FURTHER, first - 1)
        high = box[:, 0] + step * np.where(
            short[1], LOOK - 1 + FURTHER, last + 1
        )
        held = ~(short[0] | short[1]).any(axis=1)
        close = (LOOK - 1) * step < 1.5 * (high - low)
        done = held & close.all(axis=1)
        box = np.stack([low, high], axis=1)
        if done.all():
            break
    return box


def even_nodes(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    own: tuple,
    points: int,
    ends: tuple,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Nodes ``(b, logw)`` evenly apart, ``points`` a parameter, on the box
    that holds each item's integrand (:func:`_box`), as
    :func:`._likelihood.adaptive_nodes` gives them."""
    mode, root = own
    n, q = mode.shape
    none = np.zeros((n, 1))

    def moved(z: npt.NDArray) -> npt.NDArray:
        return mode[:, None] + np.einsum("nij,nkj->nki", root, z)

    def value(z: npt.NDArray) -> npt.NDArray:
        t, d, upper = ends
        with np.errstate(all="ignore"):
            terms = log_integrand(
                *(theta, model, arrays, (moved(z), none)),
                *(t, d, True, upper),
            )
        return np.asarray(terms)

    box = _box(value, n, q)
    step = (box[:, 1] - box[:, 0]) / (points - 1)
    z = box[:, :1] + _lattice(points, q)[None] * step[:, None]
    # Most of the box is outside what the integrand is: as many of its points
    # as the item with the most of them has inside. (One whose integrand is
    # no number is kept, for the integral to say so)
    v = value(z)
    v = np.where(np.isnan(v), np.inf, v)
    peak = np.max(np.where(np.isinf(v), -np.inf, v), axis=1, keepdims=True)
    most = max(1, int((v > peak - DROP).sum(axis=1).max()))
    if most < v.shape[1]:
        kept = np.argpartition(-v, most - 1, axis=1)[:, :most]
        z = np.take_along_axis(z, kept[..., None], axis=1)
    log_det = np.log(np.abs(np.diagonal(root, axis1=1, axis2=2))).sum(axis=1)
    logw = np.log(step).sum(axis=1) + log_det
    return moved(z), np.repeat(logw[:, None], z.shape[1], axis=1)


def range_points(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    own: tuple,
    ends: tuple,
    apart: float = APART,
) -> npt.NDArray:
    """How many points a parameter each item with a reading known as a range
    takes at ``theta``, by its mode and root ``own`` there (0 for the other
    items): the least of :data:`~._ranges.POINTS`, by Gauss and Hermite's
    rule, and :data:`~._ranges.EVEN`, evenly apart, whose integral is within
    ``apart`` of that by :func:`fewer`, or the most there are."""
    (mode, root), (t, d, upper) = own, ends
    counts = np.zeros(len(arrays.w), dtype=int)
    left = np.flatnonzero(arrays.ranged)
    for points in (POINTS, *EVEN[model.layout.q]):
        if not left.size:
            break
        counts[left] = points
        some = arrays.take(left)
        its = mode[left], root[left]
        to = t[left], d[left], None if upper is None else upper[left]
        with np.errstate(all="ignore"):
            both = [
                log_integrals(
                    theta,
                    model,
                    some,
                    nodes_of(theta, model, some, its, n, to),
                    *to[:2],
                    True,
                    to[2],
                )
                for n in (points, fewer(points))
            ]
            # (not a number: no more points mend that)
            left = left[np.abs(both[0] - both[1]) > apart]
    return counts
