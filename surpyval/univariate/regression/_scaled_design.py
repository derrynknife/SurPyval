"""The rows of a regression whose standard value is ``b y + a + g'Z``, ``y``
the age or its log, brought to a middle of 0 and a spread of 1: what the
regressions that are worked out without a search start from
(``_direct_weibull``, ``_direct_logistic``)."""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import solve_triangular

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding
from surpyval.utils.newton_down import Down, half_of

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


class Design(NamedTuple):
    """The rows ``y, 1, covariates`` of the failures at a known age, the units
    still running, those that failed between two looks, at the first of them,
    and those found failed, in that order, with their counts; the rows at the
    second look, which is ``gap`` later; and how they were scaled."""

    A: npt.NDArray
    second: npt.NDArray
    gap: npt.NDArray
    n: npt.NDArray
    #: How many failed at a known age, still ran, failed between two looks,
    #: and were found failed
    sizes: "tuple[int, int, int, int]"
    #: The ages, of a range the first
    x: npt.NDArray
    #: ``y`` at the middle of a range, scaled
    middle: npt.NDArray
    y_mid: float
    y_by: float
    Z_mid: npt.NDArray
    Z_by: npt.NDArray
    #: The covariates are ``A``'s times this, scaled
    back: npt.NDArray
    #: How many covariates there are, and which of them have a coefficient
    columns: int
    kept: "list[int]"
    #: Whether ``y`` is the log of the age
    logged: bool


def _spread(v: npt.NDArray, n: npt.NDArray) -> tuple:
    middle = np.average(v, axis=0, weights=n)
    spread = np.sqrt(np.average((v - middle) ** 2, axis=0, weights=n))
    return middle, np.where(spread > 0, spread, 1.0)


def design_of(
    data: Any, kept: "list[int] | None", logged: bool, looks: bool
) -> "Design | None":
    """The rows of ``data``, a ``SurpyvalData`` with its covariates; ``None``
    where a number is out of range, or where the coefficients cannot be told
    apart. With ``kept`` the coefficients of the other covariates are held at
    0. The time is the log of the age where ``logged``. Data of which no
    failure is known from both sides are taken with ``looks`` only."""
    low, high = (np.asarray(v, dtype=float) for v in (data.x_il, data.x_ir))
    start = 0.0 if logged else -np.inf
    ran = np.asarray(data.x_r, dtype=float)
    # (a unit still running at the start says nothing, and one that failed
    # between it and an age had failed by that age)
    within = low > start
    parts = [
        (np.asarray(x, dtype=float)[of], Z[of], np.asarray(n)[of])
        for x, Z, n, of in (
            (data.x_o, data.Z_o, data.n_o, slice(None)),
            (ran, data.Z_r, data.n_r, ran > start),
            (low, data.Z_i, data.n_i, within),
            (data.x_l, data.Z_l, data.n_l, slice(None)),
            (high, data.Z_i, data.n_i, ~within),
        )
    ]
    low, high = low[within], high[within]
    sizes = [len(x) for x, _, _ in parts]
    x, Z, n = (np.concatenate(v) for v in zip(*parts, strict=True))
    n = n.astype(float)
    columns = Z.shape[1]
    kept = list(range(columns)) if kept is None else kept
    Z = Z[:, kept]
    known, running, between, *by = sizes
    # A shape goes to 0 only where no failure is known from both sides
    if not (known + between or looks) or not (
        (np.all(x > 0) or not logged)
        and np.all(np.isfinite(x))
        and np.all(np.isfinite(high))
        and np.all(np.isfinite(Z))
        and np.all(n > 0)
    ):
        return None
    y, gap = x, high - low
    if logged:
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
    return Design(
        A,
        second,
        gap,
        n,
        (known, running, between, sum(by)),
        x,
        (middle - y_mid) / y_by,
        y_mid,
        y_by,
        Z_mid,
        Z_by,
        back,
        columns,
        kept,
        logged,
    )


def in_parameters(
    design: Design, found: Down, *, accelerated: bool = False, sign: float = 1
) -> "Solved | None":
    """Where the steps ended, in the parameters of the regression; ``None``
    where it was not shown to be the best, or is out of range.

    The coefficients are ``sign`` times those of the covariates in the
    standard value, or those over the shape where ``accelerated``. The other
    two are the scale and the shape of a law of the log of the age, or the
    middle and the spread of one of the age."""
    at, value, short_by, looks, slope, H = found
    y_mid, y_by, Z_mid, Z_by = design[7:11]
    back, kept, logged = design.back, design.kept, design.logged
    b, rates = at[0] / y_by, solve_triangular(back, at[2:]) / Z_by
    loc = y_mid - (at[1] - rates @ Z_mid) / b
    by = b if accelerated else sign
    coefs = rates / by
    # How the unknowns that the steps are taken in move with the middle, the
    # shape and the coefficients
    moves = np.zeros((len(at), len(at)))
    moves[0, 1] = y_by
    moves[1, :2] = -b, y_mid - loc
    moves[1, 2:] = Z_mid * by
    moves[2:, 2:] = back * Z_by * by
    if accelerated:
        moves[1, 1] += coefs @ Z_mid
        moves[2:, 1] = back @ (Z_by * coefs)
    # The covariance is taken over in the same way, and not by turning the
    # information round: where covariates are nearly equal, or of very
    # different sizes, that has lost the digits it takes
    half = half_of(H)
    assert half is not None
    L, size_of = half
    out = solve_triangular(L, np.diag(1.0 / size_of), lower=True).T
    own = solve_triangular(back, out[2:]) / Z_by[:, None]
    shape = out[0] / y_by
    level = ((y_mid - loc) * shape + Z_mid @ own - out[1]) / b
    own = (own - np.outer(coefs, shape) if accelerated else own) / by
    H = moves.T @ H @ moves
    # (the moves bend themselves: nothing where the slope is 0, and it is that
    # but for the last steps' rest)
    bends = np.zeros(len(at))
    bends[0] = -slope[1]
    if accelerated:
        bends[2:] = slope[1] * Z_mid + (slope[2:] @ back) * Z_by
    H[1] += bends
    H[:, 1] += bends
    in_loc, in_b = slope @ moves[:, :2]
    # The first two parameters, how the middle and the shape move with them,
    # and how those moves bend
    if logged:
        scale = np.exp(loc)
        first = scale, b
        each, bent = (1.0 / scale, 1.0), (-in_loc / scale**2, 0.0)
    else:
        first = loc, 1.0 / b
        each, bent = (1.0, -(b**2)), (0.0, 2.0 * in_b * b**3)
    out = np.vstack([level / each[0], shape / each[1], own])
    covariance = out @ out.T
    turn = np.concatenate([each, np.ones(len(at) - 2)])
    H = H * turn * turn[:, None]
    H[[0, 1], [0, 1]] += bent
    # (the density of the age, not of ``y``)
    n_known = design.n[: design.sizes[0]]
    value += float(np.sum(n_known)) * np.log(y_by)
    if logged:
        value += float(n_known @ np.log(design.x[: len(n_known)]))
    size = max(abs(value), float(np.sum(design.n)))
    params = np.zeros(2 + design.columns)
    params[:2] = first
    params[[2 + j for j in kept]] = coefs
    short_by = not_below_rounding(short_by, size)
    if not (
        np.all(np.isfinite(params))
        and params[int(not logged)] > 0
        and short_by <= PROVEN_WITHIN
    ):
        return None
    return Solved(
        params, float(value), short_by, looks, 0.5 * (H + H.T), covariance
    )
