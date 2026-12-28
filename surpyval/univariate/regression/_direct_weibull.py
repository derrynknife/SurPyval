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
from scipy.linalg import LinAlgError, cholesky, solve_triangular

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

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


#: How much of a covariate, in its own spread, has to be its own and not a sum
#: of the others
_DISTINCT = 1e-9


class Solved(NamedTuple):
    """The best parameters, scale, shape and coefficients; minus the
    log-likelihood there; the most that it can be lower anywhere; how many
    times the data were looked at; the observed information, the second
    slopes in the parameters (without those of coefficients held at 0); and
    its inverse, the covariance, worked out in the unknowns of the steps."""

    params: npt.NDArray
    neg_ll: float
    gap: float
    evaluations: int
    information: npt.NDArray
    covariance: npt.NDArray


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


def _half(H: npt.NDArray) -> "tuple[npt.NDArray, npt.NDArray] | None":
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


def _lengths(
    half: "tuple[npt.NDArray, npt.NDArray]", rows: npt.NDArray
) -> npt.NDArray:
    """How much each of ``rows`` times the unknowns can change in a move of
    one standard error."""
    L, scale = half
    if not len(rows):
        return np.zeros(0)
    along = solve_triangular(L, (rows / scale).T, lower=True)
    return np.sqrt(np.einsum("ij,ij->j", along, along))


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
    if share < 1e-4:
        # (1/2 + share / 6 + ..., which the closed form loses)
        ratio, reach = 0.5 + 0.17 * share, step * (1.0 + share)
    else:
        left = np.log1p(-share)
        ratio = (share + (1.0 - share) * left) / share**2
        reach = -left / fastest
    return ratio * step**2 if reach <= furthest else None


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


def _descend(units: _Units, at: npt.NDArray) -> "tuple | None":
    """Newton's steps from ``at``: where they end, minus the log-likelihood
    there, the bound on what is left, the looks taken, and the slope and the
    second slopes there."""
    look, looks, last = _look(units, at), 1, np.inf
    for _ in range(_STEPS):
        if not np.isfinite(look.value):
            return None
        slope = _slope(units, look, at[0])
        H = _matrix(units, look, at[0])
        half = _half(H)
        if half is None or not np.all(np.isfinite(slope)):
            return None
        L, scale = half
        down = solve_triangular(L, slope / scale, lower=True)
        step = float(np.sqrt(down @ down))
        if step <= _NEAR or (step <= _LEVEL and step > 0.5 * last):
            gap = _short_by(units, look, at, slope, half)
            return (
                None if gap is None else (at, look.value, gap, looks, slope, H)
            )
        last = step
        move = -solve_triangular(L.T, down, lower=False) / scale
        rounding = 1e-13 * max(1.0, abs(look.value), units.failed)
        share = 1.0
        if at[0] + move[0] <= 0:
            share = -0.9 * at[0] / move[0]
        for _ in range(_HALVINGS):
            there = at + share * move
            after = _look(units, there)
            looks += 1
            if (
                after.value
                <= look.value - _ENOUGH * share * step**2 + rounding
            ):
                break
            share *= 0.5
        else:
            return None
        at, look = there, after
    return None


def _spread(v: npt.NDArray, n: npt.NDArray) -> tuple:
    middle = np.average(v, axis=0, weights=n)
    spread = np.sqrt(np.average((v - middle) ** 2, axis=0, weights=n))
    return middle, np.where(spread > 0, spread, 1.0)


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
    low, high = (np.asarray(v, dtype=float) for v in (data.x_il, data.x_ir))
    parts = [
        (np.asarray(x, dtype=float), np.asarray(Z, dtype=float), n)
        for x, Z, n in (
            (data.x_o, data.Z_o, data.n_o),
            (data.x_r, data.Z_r, data.n_r),
            (low, data.Z_i, data.n_i),
            (data.x_l, data.Z_l, data.n_l),
        )
    ]
    # (a unit still running at the age 0 says nothing)
    started = parts[1][0] > 0
    parts[1] = tuple(v[started] for v in parts[1])  # type: ignore
    sizes = [len(x) for x, _, _ in parts]
    x = np.concatenate([x for x, _, _ in parts])
    Z = np.concatenate([Z.reshape(len(v), -1) for v, Z, _ in parts if len(v)])
    n = np.concatenate([np.asarray(n, dtype=float) for _, _, n in parts])
    columns = Z.shape[1]
    kept = list(range(columns)) if kept is None else kept
    Z = Z[:, kept]
    known, running, between, by = sizes
    # A shape goes to 0 only where no failure is known from both sides
    if not known + between or not (
        np.all(x > 0)
        and np.all(np.isfinite(x))
        and np.all(np.isfinite(high))
        and np.all(np.isfinite(Z))
        and np.all(n > 0)
    ):
        return None
    y, gap = np.log(x), np.log(high / low)
    close = high < 1.5 * low
    gap[close] = np.log1p((high[close] - low[close]) / low[close])
    middle = y.copy()
    first = known + running
    middle[first : first + between] += 0.5 * gap
    (y_mid, y_by), (Z_mid, Z_by) = _spread(middle, n), _spread(Z, n)
    y, gap = (y - y_mid) / y_by, gap / y_by
    # (covariates that are nearly equal are told apart by their difference)
    if len(y) <= Z.shape[1]:
        return None
    U, back = np.linalg.qr((Z - Z_mid) / Z_by)
    U, back = U * np.sqrt(len(y)), back / np.sqrt(len(y))
    if np.min(np.abs(np.diag(back)), initial=1.0) < _DISTINCT:
        return None
    A = np.column_stack([y, np.ones(len(y)), U])
    second = A[first : first + between].copy()
    second[:, 0] += gap
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(second))):
        # (numbers whose sums or ratios are out of range)
        return None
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
    found = _descend(units, _start(units, (middle - y_mid) / y_by, U, n))
    if found is None:
        return None
    at, value, short_by, looks, slope, H = found
    b, rates = at[0] / y_by, solve_triangular(back, at[2:]) / Z_by
    scale = np.exp(y_mid - (at[1] - rates @ Z_mid) / b)
    coefs = rates / b if kind == ACCELERATED_FAILURE_TIME else rates
    # How the unknowns that the steps are taken in move with the parameters
    accelerated = kind == ACCELERATED_FAILURE_TIME
    moves = np.zeros((len(at), len(at)))
    moves[0, 1] = y_by
    moves[1, :2] = -b / scale, y_mid - np.log(scale)
    moves[1, 2:] = Z_mid * (b if accelerated else 1.0)
    moves[2:, 2:] = back * Z_by * (b if accelerated else 1.0)
    if accelerated:
        moves[1, 1] += coefs @ Z_mid
        moves[2:, 1] = back @ (Z_by * coefs)
    # The covariance is taken over in the same way, and not by turning the
    # information round: where covariates are nearly equal, or of very
    # different sizes, that has lost the digits it takes
    half = _half(H)
    assert half is not None
    L, size_of = half
    out = solve_triangular(L, np.diag(1.0 / size_of), lower=True).T
    own = solve_triangular(back, out[2:]) / Z_by[:, None]
    shape = out[0] / y_by
    level = (y_mid - np.log(scale)) * shape + Z_mid @ own - out[1]
    if accelerated:
        own = (own - np.outer(coefs, shape)) / b
    out = np.vstack([scale / b * level, shape, own])
    covariance = out @ out.T
    H = moves.T @ H @ moves
    # (the moves bend themselves: nothing where the slope is 0, and it is that
    # but for the last steps' rest)
    H[0, 0] += slope[1] * b / scale**2
    bends = np.zeros(len(at))
    bends[0] = -slope[1] / scale
    if accelerated:
        bends[2:] = slope[1] * Z_mid + (slope[2:] @ back) * Z_by
    H[1] += bends
    H[:, 1] += bends
    # (the density of the age, not of its log over ``y_by``)
    value += float(n_known @ np.log(x[:known])) + units.failed * np.log(y_by)
    size = max(abs(value), float(np.sum(n)))
    params = np.zeros(2 + columns)
    params[:2] = scale, b
    params[[2 + j for j in kept]] = coefs
    short_by = not_below_rounding(short_by, size)
    if not (
        np.all(np.isfinite(params)) and scale > 0 and short_by <= PROVEN_WITHIN
    ):
        return None
    return Solved(
        params, float(value), short_by, looks, 0.5 * (H + H.T), covariance
    )
