"""The maximum-likelihood fit of a Weibull regression, proportional hazards
or accelerated failure time, worked out by Newton's steps on all the unknowns
together.

With the shape ``b`` the log of the cumulative hazard of a unit is
``b log(age) + a + g'Z``. In ``b``, ``a`` and ``g`` that is a sum, and minus
the log-likelihood is convex in them for units found failed at a known age, by
an age or between two, and for units still running. (Known since Olsen, 1978,
Pratt, 1981, and Burridge, 1981.) So there is one peak at most, and Newton's
steps, halved while they do not go down enough, end at it from any start. What
one look at the data proves of how far off the best is, in log-likelihood and
in standard errors, is Theorem 3 of ``docs/proofs/weibull_direct_regressions``:
it is what is reported, and where it does not say that the best is found the
fit is searched for as any other.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.newton_down import Down, descend, gap_by
from surpyval.utils.newton_down import half_of as _half
from surpyval.utils.newton_down import lengths as _lengths

from ._scaled_design import Solved, design_of, in_parameters


class _Units(NamedTuple):
    """The units by what is known of them, with the logs of their ages and
    their covariates as the columns of ``A``, ``log age, 1, covariates``, each
    brought to a middle of 0 and a spread of 1. ``grows`` are the rows that
    add ``n e^eta``: failures at a known age, running units, and the first
    look at those that failed between two; ``ended`` those that had failed by
    an age, and by the second look, which is ``gap`` later."""

    grows: npt.NDArray
    n_grows: npt.NDArray
    ended: npt.NDArray
    n_ended: npt.NDArray
    #: How many of the last rows of both are the two looks at one unit
    between: int
    gap: npt.NDArray
    #: The sum of the failures' rows, and how many they are
    failures: npt.NDArray
    failed: float


class _Look(NamedTuple):
    """At one place: minus the log-likelihood, without what does not hang on
    the unknowns; its slope; and what the matrix of its second slopes is made
    of: for each row a weight, and the least of the interval's own."""

    value: float
    w: npt.NDArray
    z: npt.NDArray
    bent: npt.NDArray
    slope_1: npt.NDArray
    rows: npt.NDArray
    own: npt.NDArray


def _bend(z: npt.NDArray, eta: npt.NDArray) -> npt.NDArray:
    """``z + eta - 1``, ``eta = z / (e^z - 1)``, by a series where it is a
    small difference."""
    small = z < 0.03
    x = np.where(small, z, 0.0)
    return np.where(small, x / 2 + x * x / 12 - x**4 / 720, z + eta - 1.0)


def _look(units: _Units, at: npt.NDArray) -> _Look:
    """The data looked at from ``at``."""
    b = at[0]
    w = units.n_grows * np.exp(units.grows @ at)
    value = float(np.sum(w) - units.failures @ at)
    if units.failed:
        value -= units.failed * float(np.log(b))
    v, rows = units.ended @ at, units.ended
    k, own = units.between, np.zeros(0)
    if k:
        # The hazard between the two looks: the log of e^r - e^l, whose slope
        # is that of an age between them, or beyond the second
        width = b * units.gap
        share = -np.expm1(-width)
        v[-k:] += np.log(share)
        rows = rows.copy()
        rows[-k:, 0] += units.gap * (1.0 / share - 1.0)
        own = units.gap**2 * np.exp(-width) / share**2
    z = np.exp(np.minimum(v, 700.0))
    with np.errstate(over="ignore"):
        eta = z / np.expm1(z)
    if len(z):
        value -= float(units.n_ended @ np.log(-np.expm1(-z)))
    slope = units.n_ended * eta
    if k:
        own = slope[-k:] * own
    return _Look(value, w, z, slope * _bend(z, eta), slope, rows, own)


def _slope(units: _Units, look: _Look, b: float) -> npt.NDArray:
    out = units.grows.T @ look.w - units.failures
    if len(look.z):
        out = out - look.rows.T @ look.slope_1
    if units.failed:
        out[0] -= units.failed / b
    return out


def _matrix(
    units: _Units, look: _Look, b: float, least: bool = False
) -> npt.NDArray:
    """The second slopes; with ``least`` without the part of the units that
    failed between two looks that a move can bring to nothing."""
    out = units.grows.T @ (look.w[:, None] * units.grows)
    k = len(look.z) - units.between if least else len(look.z)
    if k:
        rows = look.rows[:k]
        out += rows.T @ (look.bent[:k, None] * rows)
    out[0, 0] += units.failed / b**2 + float(np.sum(look.own))
    return out


def _short_by(
    units: _Units,
    look: _Look,
    at: npt.NDArray,
    slope: npt.NDArray,
    half: "tuple[npt.NDArray, npt.NDArray]",
) -> "float | None":
    """How far above the least the value there can be
    (weibull_direct_regressions, Theorem 3), ``None`` where the look does not
    say."""
    k = units.between
    if k:
        least = _half(_matrix(units, look, at[0], least=True))
        if least is None:
            return None
        half = least
    first = np.zeros((1, len(at)))
    first[0, 0] = 1.0 / at[0]
    in_b = float(_lengths(half, first)[0])
    fastest = max(
        2.0 * in_b, float(np.max(_lengths(half, units.grows), initial=0.0))
    )
    furthest = np.inf
    if len(look.z):
        each = _lengths(half, look.rows)
        moves = np.maximum(1.0, 1.72 * look.z) * each
        if k:
            width = at[0] * units.gap
            moves[-k:] = (2.0 + width) * in_b + 1.72 * look.z[-k:] * each[-k:]
        # (a row too far out to bend says nothing, and needs no bound)
        fastest = max(fastest, float(np.max(moves)))
        furthest = 1.0 / float(np.max(each))
    step = float(_lengths(half, slope[None, :])[0])
    share = step * fastest
    if not share <= 0.5:
        return None
    gap, reach = gap_by(step, fastest)
    return gap if reach <= furthest else None


def _start(units: _Units, y: npt.NDArray, U: npt.NDArray, n: Any) -> Any:
    """Where to begin: the straight line through the log ages, a shape with
    the spread of what is left, and the scale with which as many failures are
    expected as there were."""
    X = np.column_stack([np.ones(len(y)), U])
    root = np.sqrt(n)
    line = finite_lstsq(X * root[:, None], y * root, rcond=None)[0]
    left = y - X @ line
    spread = np.sqrt(float(n @ left**2) / float(np.sum(n)))
    b = np.pi / np.sqrt(6.0) / max(spread, 1e-3)
    at = np.concatenate([[b, 0.0], -b * line[1:]])
    rate = units.grows @ at
    top = float(np.max(rate, initial=-np.inf))
    if np.isfinite(top):
        total = float(units.n_grows @ np.exp(rate - top))
        failed = units.failed + float(np.sum(units.n_ended))
        at[1] = np.log(failed / total) - top
    return at


def _descend(units: _Units, at: npt.NDArray) -> "Down | None":
    """Newton's steps from ``at`` (:func:`~surpyval.utils.newton_down.descend`)
    for ``units``."""
    return descend(
        lambda here: _look(units, here),
        lambda look, here: _slope(units, look, here[0]),
        lambda look, here: _matrix(units, look, here[0]),
        lambda look, here, *rest: _short_by(units, look, here, *rest),
        at,
        units.failed,
    )


def solve(
    kind: str, dist: Any, data: Any, kept: "list[int] | None" = None
) -> "Solved | None":
    """The best parameters of the regression of ``kind`` on a Weibull of the
    package's own, ``dist``, for ``data``, a ``SurpyvalData`` with its
    covariates; ``None`` for others, for data with a truncation, and where
    there is no best one or it was not shown to be. With ``kept`` the
    coefficients of the other covariates are held at 0.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.regression._direct_weibull import solve
    >>> data = SurpyvalData([3, 4, 5, 6, 8, 9], c=[0, 0, 0, 0, 0, 1])
    >>> data.add_covariates([[0.0], [1], [0], [1], [0], [1]])
    >>> found = solve("Proportional Hazard", Weibull, data)
    >>> found.params.round(3).tolist(), found.evaluations < 10
    ([5.938, 2.648, -0.785], True)
    """
    if kind not in (PROPORTIONAL_HAZARD, ACCELERATED_FAILURE_TIME):
        return None
    if family_of(dist) != "Weibull_":
        return None
    if data.x_tl.size or data.x_tr.size:
        return None
    with np.errstate(all="ignore"):
        return _solved(kind, data, kept)


def _solved(kind: str, data: Any, kept: "list[int] | None") -> "Solved | None":
    design = design_of(data, kept, logged=True, looks=False)
    if design is None:
        return None
    A, second, gap, n, (known, running, between, _), *_ = design
    U, first = A[:, 2:], known + running
    n_known = n[:known]
    units = _Units(
        A[: first + between],
        n[: first + between],
        np.concatenate([A[first + between :], second]),
        np.concatenate([n[first + between :], n[first : first + between]]),
        between,
        gap,
        n_known @ A[:known],
        float(np.sum(n_known)),
    )
    found = _descend(units, _start(units, design.middle, U, n))
    if found is None:
        return None
    accelerated = kind == ACCELERATED_FAILURE_TIME
    return in_parameters(design, found, accelerated=accelerated)
