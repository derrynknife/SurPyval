"""Newton's steps down a convex function, halved while they do not go down
enough, for the fits that are worked out without a search. They end where a
bound says how far above the lowest point the place is, and that there is one
(``docs/proofs/weibull_direct_regressions`` and ``normal_direct``, Theorems 2
and 3 of each)."""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import LinAlgError, cholesky, solve_triangular

#: Newton's step, in standard errors, at which nothing is left to find; and
#: one from which a step that is not half as long as the last is one at the
#: rounding of the sums
_NEAR, _LEVEL = 1e-10, 1e-6
#: More steps than data with a best answer were seen to need (some 10), and
#: halvings of one
_STEPS, _HALVINGS = 60, 60
#: The share of the way down that a straight line would go that a step has to
#: go
_ENOUGH = 0.1
#: The least that a unit's unknown may tell apart from the others: below it
#: the rounding of the sums is as large as what is left
_APART = 1e-5

#: ``L`` and ``s`` with ``H = s L L' s``
Half = tuple[npt.NDArray, npt.NDArray]


class Down(NamedTuple):
    """Where the steps ended: the place, the value there, how far above the
    lowest it can be, how many times the data were looked at, and the slope
    and the second slopes there."""

    at: npt.NDArray
    value: float
    gap: float
    looks: int
    slope: npt.NDArray
    H: npt.NDArray


def half_of(H: npt.NDArray) -> "Half | None":
    """``L`` and ``s`` with ``H = s L L' s``, ``s`` a scale for each unknown;
    ``None`` where the unknowns cannot be told apart."""
    scale = np.sqrt(np.diag(H))
    if not (np.all(np.isfinite(H)) and np.all(scale > 0)):
        return None
    try:
        L = cholesky(H / np.outer(scale, scale), lower=True)
    except LinAlgError:
        return None
    return (L, scale) if np.min(np.diag(L)) > _APART else None


def lengths(half: Half, rows: npt.NDArray) -> npt.NDArray:
    """How much each of ``rows`` times the unknowns can change in a move of
    one standard error."""
    L, scale = half
    if not len(rows):
        return np.zeros(0)
    along = solve_triangular(L, (rows / scale).T, lower=True)
    return np.sqrt(np.einsum("ij,ij->j", along, along))


def gap_by(step: float, fastest: float) -> tuple[float, float]:
    """For a step of Newton's of the length ``step``, and weights of the second
    slopes that fall no faster than ``e^(-fastest t)``: how far above the
    lowest value the place can be, and how far from it, in standard errors.
    ``step`` times ``fastest`` is at most a half."""
    share = step * fastest
    if share < 1e-4:
        # (1/2 + share / 6 + ..., which the closed form loses)
        return (0.5 + 0.17 * share) * step**2, step * (1.0 + share)
    left = np.log1p(-share)
    ratio = (share + (1.0 - share) * left) / share**2
    return ratio * step**2, -left / fastest


def descend(
    look: "Callable[[npt.NDArray], Any]",
    slope_of: "Callable[[Any, npt.NDArray], npt.NDArray]",
    matrix_of: "Callable[[Any, npt.NDArray], npt.NDArray]",
    short_by: "Callable[..., float | None]",
    at: npt.NDArray,
    size: float,
    lower_end: "Callable[[npt.NDArray, float], npt.NDArray | None] | None" = (
        None
    ),
    above_of: "Callable[[Any, npt.NDArray], npt.NDArray] | None" = None,
    anywhere: bool = False,
) -> "Down | None":
    """Newton's steps from ``at``, whose first number stays above 0; ``None``
    where they do not end, or it is not shown that they ended at the best.

    ``look(at)`` looks at the data and has the ``value``; ``slope_of(look,
    at)`` and ``matrix_of(look, at)`` make the slope and the second slopes of
    it; ``short_by(look, at, slope, half)`` says how far above the lowest value
    it can be. ``size`` is that of the sums, for their rounding.
    ``lower_end(at, value)`` is asked once, at the first step that would bring
    the first number to 0, for the place to go on from: where the value can
    stay finite there the steps could creep up to it
    (``docs/proofs/normal_direct_any``, Theorem 2). ``above_of(look, at)``,
    for a value that is not convex everywhere, makes second slopes that are
    above its own and positive: they are taken for a step where its own are
    not positive, which is a way down too, and not to say where it ends.
    ``anywhere`` is for a value that is finite and convex at a first number of
    0 and below as well: the steps are then not kept above it
    (``docs/proofs/logistic_solved``, Theorem 3)."""
    seen, looks, last = look(at), 1, np.inf
    for _ in range(_STEPS):
        if not np.isfinite(seen.value):
            return None
        slope, H = slope_of(seen, at), matrix_of(seen, at)
        half, own = half_of(H), True
        if half is None and above_of is not None:
            half, own = half_of(above_of(seen, at)), False
        if half is None or not np.all(np.isfinite(slope)):
            return None
        L, scale = half
        down = solve_triangular(L, slope / scale, lower=True)
        step = float(np.sqrt(down @ down))
        if own and (step <= _NEAR or (step <= _LEVEL and step > 0.5 * last)):
            gap = short_by(seen, at, slope, half)
            if gap is None:
                return None
            return Down(at, seen.value, gap, looks, slope, H)
        last = step
        move = -solve_triangular(L.T, down, lower=False) / scale
        rounding = 1e-13 * max(1.0, abs(seen.value), size)
        share = 1.0
        if at[0] + move[0] <= 0 and not anywhere:
            if lower_end is not None:
                on, lower_end = lower_end(at, float(seen.value)), None
                if on is None:
                    return None
                at, seen, last = on, look(on), np.inf
                looks += 1
                continue
            share = -0.9 * at[0] / move[0]
        for _ in range(_HALVINGS):
            there = at + share * move
            after = look(there)
            looks += 1
            if (
                after.value
                <= seen.value - _ENOUGH * share * step**2 + rounding
            ):
                break
            share *= 0.5
        else:
            return None
        at, seen = there, after
    return None
