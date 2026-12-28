"""A family's own way to an end of a likelihood-ratio bound, asked before the
searches of ``engine``.

A family gives ``_lr_own_end(psi, free, crit, way)`` on the class of its
searches, or ``_lr_own_end(searches, psi, free, crit, way)`` on its
distribution. ``psi`` is a function of every parameter, or the place in
``free`` of the parameter whose search coordinate is bounded; ``crit`` is the
critical value of the deviance, measured from ``_lr_reference_nll``; ``way`` is
-1 for the lower side and 1 for the upper. It answers with an :class:`End`, or
with ``None``, at once, where the side is not its own or where its way fails:
it is not to raise, as that would reach the user. The searches then run as if
it had not been asked, from the state they had; so it is not to change that
state, nor to warn.

It is not asked of a fit that is not at the top (:func:`at_the_top`): what the
searches say of such a one would be lost. An end is taken only where its place
is on the edge of the region and has that value there, and where the family has
shown how far beyond it the true end can be (:func:`holds`). That the
conditions for an extreme hold at a place is not enough: they do wherever the
bounded quantity turns on the edge. A side on which the region runs to an edge
of the space, within the level, is open: the true end can be any way beyond,
and the answer is ``None``. Any other end is left to the searches.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import state_of_checks

Array = npt.NDArray

#: How far from the critical value an end's deviance may be, over it; how far
#: its value from the function's there, beyond 1 of its size
_ON_THE_EDGE, _THE_SAME = 1e-7, 1e-8
#: How far beyond an end the true one may be, over the distance from the
#: estimate to it
_SURE = 1e-6
#: How much higher the likelihood may be than at the fit, by its slopes there;
#: and the step they are taken with, in standard errors
_LIFT, _STEP = 1e-6, 1e-2
#: What a fit says of itself that is not at the top, or not known to be
_NOT_AT_THE_TOP = ("local maximum", "no finite maximum", "unverified")


class End(NamedTuple):
    """An end: its value on the scale of what is bounded, the parameters
    there, and the most that the true end can be beyond it, which the family
    has proven."""

    value: float
    theta: Array
    short_by: float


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
        if not at_the_top(searches, free):
            return None
        found = None if asked is None else asked(psi, free, crit, way)
        if found is None and theirs is not None:
            found = theirs(searches, psi, free, crit, way)
        if found is None or not holds(searches, psi, free, crit, way, found):
            return None
    return found


def at_the_top(searches: Any, free: list[int]) -> bool:
    """Whether the fit is at the top of the likelihood, as far as is seen from
    it: no limit of the family is better, it says nothing against it, and the
    likelihood has no slope there. Kept."""
    kept = searches.__dict__.setdefault("_lr_own_top", {})
    key = searches._lr_key(-1, 0.0, 0.0)
    if key not in kept:
        kept[key] = _at_the_top(searches, free)
    return kept[key]


def _at_the_top(searches: Any, free: list[int]) -> bool:
    fit = getattr(searches, "model", None) or getattr(searches, "fitted", None)
    if fit is not None and state_of_checks(fit) in _NOT_AT_THE_TOP:
        return False
    if searches._lr_reference_deviance() > 0:
        return False
    coords, _ = searches._lr_coords()
    hat = np.asarray(searches.params, dtype=float)
    try:
        cov = searches._lr_wald_cov_u(coords, free, hat)
        axes = np.linalg.cholesky(np.asarray(cov, dtype=float)).T
    except (np.linalg.LinAlgError, TypeError, ValueError):
        return False
    u = np.array([coords[j].to_u(hat[j]) for j in free])
    best, lift = searches._lr_neg_ll(hat), 0.0
    # (along the covariance's own axes: the parameters can move together)
    for axis in axes:
        sides = []
        for way in (_STEP, -_STEP):
            there = hat.copy()
            there[free] = [
                coords[j].from_u(v) for j, v in zip(free, u + way * axis)
            ]
            # (``nan`` where it is above the fit's by more than rounding)
            sides.append(searches._lr_neg_ll(there))
        if not np.isfinite(sides[0] + sides[1] + best):
            return False
        lift += 0.5 * ((sides[0] - sides[1]) / (2.0 * _STEP)) ** 2
    return bool(lift <= _LIFT)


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
    return bool(0 <= end.short_by <= _SURE * out)
