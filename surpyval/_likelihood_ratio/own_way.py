"""A family's own way to an end of a likelihood-ratio bound, asked before the
searches of ``engine``.

A family gives ``_lr_own_end(psi, free, crit, way)`` on the class of its
searches, or ``_lr_own_end(searches, psi, free, crit, way)`` on its
distribution. ``psi`` is a function of every parameter, or the place in
``free`` of the parameter whose search coordinate is bounded; ``crit`` is the
critical value of the deviance, measured from ``_lr_reference_nll``; ``way`` is
-1 for the lower side and 1 for the upper. It answers with an :class:`End`, or
with ``None`` where the side is not its own: at once, as the searches then run
as if it had not been asked, from the state they had. So it is not to change
that state, nor to warn.

An end is taken only where what it says of itself holds: its place is on the
edge of the region and has that value there; and either the family has shown
how far beyond it the true end can be, or the conditions for an extreme hold
there and the family names the written argument for there being no further one
(:func:`holds`). Those conditions alone are met wherever the bounded quantity
turns on the edge, and the door cannot tell which of them is the furthest. Any
other end is left to the searches.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

Array = npt.NDArray

#: How far from the critical value an end's deviance may be, over it; how far
#: its value from the function's there, beyond 1 of its size
_ON_THE_EDGE, _THE_SAME = 1e-7, 1e-8
#: How far beyond an end the true one may be, over the distance from the
#: estimate to it
_SURE = 1e-6
#: What may be left of the conditions, over the slope of the deviance; and the
#: steps of the differences, in standard errors: both are to say so, as one
#: alone can be below what a function has of digits
_LEFT, _STEPS = 1e-3, (1e-3, 1e-2)


class End(NamedTuple):
    """An end: its value on the scale of what is bounded, the parameters
    there, and the most that the true end can be beyond it where the family
    has proven that, else ``None``. Without that, ``no_further`` names what
    says that no end is further: a theorem and its page, or a note."""

    value: float
    theta: Array
    short_by: float | None = None
    no_further: str = ""


def own_end(
    searches: Any,
    psi: "Callable[[Array], float] | int",
    free: list[int],
    crit: float,
    way: float,
) -> "End | None":
    """The family's own end on the side ``way``, where it has one that holds
    (the module's docstring); else ``None``."""
    asked = getattr(searches, "_lr_own_end", None)
    theirs = getattr(searches.dist, "_lr_own_end", None)
    if not crit > 0 or (asked is None and theirs is None):
        return None
    with np.errstate(all="ignore"):
        found = None if asked is None else asked(psi, free, crit, way)
        if found is None and theirs is not None:
            found = theirs(searches, psi, free, crit, way)
        if found is None or not holds(searches, psi, free, crit, way, found):
            return None
    return found


def holds(
    searches: Any,
    psi: "Callable[[Array], float] | int",
    free: list[int],
    crit: float,
    way: float,
    end: End,
) -> bool:
    """Whether ``end`` is what it says."""
    coords, _ = searches._lr_coords()
    theta = np.asarray(end.theta, dtype=float)
    hat = np.asarray(searches.params, dtype=float)
    if not (np.isfinite(end.value) and np.all(np.isfinite(theta))):
        return False
    best = searches._lr_reference_nll()

    def value(at: Array) -> float:
        if callable(psi):
            return float(psi(at))
        return float(coords[free[psi]].to_u(at[free[psi]]))

    def deviance(at: Array) -> float:
        return 2.0 * (float(searches._lr_neg_ll(at)) - best)

    if not abs(deviance(theta) - crit) <= _ON_THE_EDGE * crit:
        return False
    if not abs(value(theta) - end.value) <= _THE_SAME * max(1, abs(end.value)):
        return False
    out = way * (end.value - value(hat))
    if not out > 0:
        return False
    if end.short_by is not None:
        return bool(0 <= end.short_by <= _SURE * out)
    if not end.no_further:
        return False
    # The slope of the deviance is that of what is bounded, times a number
    # above 0
    sizes = searches._lr_wald_sd_u(coords, free, hat)
    if sizes is None or not np.all(np.isfinite(sizes) & (sizes > 0)):
        return False
    u = np.array([coords[j].to_u(theta[j]) for j in free])

    def at(moved: Array) -> Array:
        there = theta.copy()
        there[free] = [coords[j].from_u(v) for j, v in zip(free, moved)]
        return there

    for step in _STEPS:
        slopes = []
        for f in (deviance, value):
            slopes.append(
                [
                    (f(at(u + e)) - f(at(u - e))) / (2.0 * step)
                    for e in np.diag(step * sizes)
                ]
            )
        D, V = np.array(slopes[0]), way * np.array(slopes[1])
        if not (np.all(np.isfinite(D)) and V @ V > 0 and D @ V > 0):
            return False
        left = D - (D @ V) / (V @ V) * V
        if not np.linalg.norm(left) <= _LEFT * np.linalg.norm(D):
            return False
    return True
