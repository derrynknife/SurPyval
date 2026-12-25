"""Whether a parametric regression's data have no maximum, told before the
search and with a proof.

A regression of the proportional hazards, proportional odds or accelerated
failure time family reads each unit's age through one number,

.. math::
    z = a + b\\, y + \\gamma' Z,

with ``y`` the log age (or the age itself), ``b > 0`` one over the law's
spread, and ``a`` the constant that some baselines take in. The unit's
probability is that of a range of ``z`` under a fixed law. So take a
*direction* ``(da, db, dgamma)`` along which

- no unit that failed at a known age moves,
- no unit still running at an age moves up,
- no unit found failed by an age moves down, and
- ``db`` is not below 0.

Moving along it never lowers any unit's likelihood, from any starting
point, and raises it if some unit moves or some failure is exact and ``db``
is above 0 (the law tightens around it). Whatever parameters are named,
those further along are better: there is no maximum. For a covariate this
is the separation of a logistic regression (Albert and Anderson 1984): a
group in which nothing failed, say.

A linear programme looks for a direction (:func:`_push`). It works to about
nine digits, so what it finds is only a suggestion: the direction is worked
out again in exact arithmetic and tried on every row
(:func:`_exact_direction`), and data are refused on that alone. Where no
direction is found, or none can be made exact, nothing is said and the fit
runs.

**Units seen through a window** (``tl``, ``tr``). A unit's likelihood is then
the share of its window that its range takes. With ``db = 0`` every ``z`` of
a unit moves by the same amount, and for a law with a log-concave density
the part of a window above a point never loses share as the law moves up
past it, nor the part below as it moves down. So the directions with ``db =
0`` prove the same thing. Those with ``db > 0`` prove it only where a failure
is exact: its density has no upper limit, and the windows only raise the
others. :func:`truncated_answer` is the place for a test made for windows.

**The flat law.** Units each looked at once (running at an age, or found
failed by one) have probabilities, not densities, and the law can also
spread out for ever (``b`` to 0), until the age does not matter. The
likelihood is concave, so its highest point over ``b >= 0`` is at ``b = 0``
exactly when the likelihood does not rise from the best law there
(:func:`_flat_slope`), and that law is not one of the family's.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Iterator
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.aliases import canonical_name
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    estimates_only_active,
    maximum_warnings_quiet,
)

from .kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

#: The families whose ``z`` is linear in the numbers fitted, the law's
#: spread included, with the link of the units looked at once: ``y`` is the
#: log age where the baseline is a lifetime, the age where it is on the
#: whole line.
_LINEAR = {
    (PROPORTIONAL_HAZARD, "Weibull"): "cloglog",
    (PROPORTIONAL_HAZARD, "Gumbel"): "cloglog",
    (ACCELERATED_FAILURE_TIME, "Weibull"): "cloglog",
    (ACCELERATED_FAILURE_TIME, "LogNormal"): "probit",
    (ACCELERATED_FAILURE_TIME, "LogLogistic"): "logit",
    (PROPORTIONAL_ODDS, "Logistic"): "logit",
    (PROPORTIONAL_ODDS, "LogLogistic"): "logit",
}
_ON_THE_AGE = ("Gumbel", "Logistic")

#: The baselines that can gather around any one age, with a share of the
#: units on each side of it that does not go to 0 as they do.
_GATHER = (
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
    "Gamma",
    "Gompertz",
    "BirnbaumSaunders",
    "InverseGaussian",
    "ExpoWeibull",
    "GeneralizedGamma",
    "GeneralizedF",
)

#: The baselines whose log age has a log-concave density: an accelerated
#: failure time model's ``z``. (A proportional hazards or odds model's is a
#: Gumbel or a logistic, whatever the baseline.)
_LOG_CONCAVE = (
    "Weibull",
    "Exponential",
    "Rayleigh",
    "LogNormal",
    "LogLogistic",
    "Gamma",
    "GeneralizedGamma",
)

#: A row this close to not moving, in the columns' own spread, is taken as
#: not moving, for the exact arithmetic to confirm.
_STILL = 1e-7
#: The slope at the flat law below which the likelihood is said to fall,
#: per unit and in the ages' own spread.
_SLOPE = 1e-7


_FIT_ANYWAY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_fit_data_with_no_maximum", default=False
)


@contextlib.contextmanager
def fit_anyway() -> Iterator[None]:
    """Fit data proven to have no maximum all the same inside the block,
    with the search's own warning, instead of refusing them: for a caller
    that counts such fits (``coverage_check``)."""
    token = _FIT_ANYWAY.set(True)
    try:
        yield
    finally:
        _FIT_ANYWAY.reset(token)


def refusal_wanted() -> bool:
    """Whether data with no maximum are to be refused: not inside
    :func:`fit_anyway`, nor where the caller reads what a fit reached from
    its model (:func:`~surpyval.utils.no_maximum.quiet_maximum_warnings`,
    :func:`~surpyval.utils.no_maximum.estimates_only`), as a bootstrap does,
    which counts such a resample and keeps it at its limit."""
    return not (
        _FIT_ANYWAY.get()
        or maximum_warnings_quiet()
        or estimates_only_active()
    )


class Answer(NamedTuple):
    """What :func:`refuse_no_maximum` says of data it does not refuse."""

    #: Whether there is a maximum. (``False`` says nothing.)
    exists: bool = False
    #: Whether there is one and the units were each looked at once
    #: (``one_look_start``).
    looked_at_once: bool = False
    #: A negative log-likelihood that the fit has to be below: that of a law
    #: spread out for ever, where the likelihood neither rises nor falls
    #: from it to the digits there are.
    to_beat: float | None = None


class Rows(NamedTuple):
    """What each row of the data says of ``y``."""

    #: The age (as given) at which the unit was still running, that by
    #: which it had failed, and which rows say each. Both, and equal, for
    #: an exact failure.
    low: npt.NDArray
    high: npt.NDArray
    has_low: npt.NDArray
    has_high: npt.NDArray
    exact: npt.NDArray
    Z: npt.NDArray
    #: Whether some unit was seen through a window that cuts off part of
    #: the baseline's support.
    windows: bool

    def kept(self, keep: npt.NDArray) -> Rows:
        """These rows without those not in ``keep``."""
        return self._replace(
            low=self.low[keep],
            high=self.high[keep],
            has_low=self.has_low[keep],
            has_high=self.has_high[keep],
            exact=self.exact[keep],
            Z=self.Z[keep],
        )


def read_rows(data: Any, Z: npt.NDArray, support: Any) -> Rows:
    """The :class:`Rows` of ``data`` with the covariates ``Z``. A range that
    fills its unit's window on a side says nothing there, nor does a unit
    running at the start of the support; a row that counts for nothing (a
    weight of 0) is left out."""
    start = float(support[0])
    start = -np.inf if np.isnan(start) else start
    size = len(data.c)
    low, high = np.full(size, -np.inf), np.full(size, np.inf)
    low[data.mask_o] = high[data.mask_o] = data.x_o
    low[data.mask_r] = data.x_r
    high[data.mask_l] = data.x_l
    low[data.mask_i], high[data.mask_i] = data.x_il, data.x_ir
    t = np.asarray(data.t, dtype=float)
    opens = np.maximum(np.where(np.isnan(t[:, 0]), -np.inf, t[:, 0]), start)
    closes = np.where(np.isnan(t[:, 1]), np.inf, t[:, 1])
    exact = np.asarray(data.mask_o, dtype=bool)
    has_low = exact | (low > opens)
    has_high = exact | (high < closes)
    counted = np.asarray(data._likelihood_counts(), dtype=float) > 0
    keep = counted & (has_low | has_high)
    return Rows(
        np.where(has_low, low, 0.0)[keep],
        np.where(has_high, high, 0.0)[keep],
        has_low[keep],
        has_high[keep],
        exact[keep],
        np.asarray(Z, dtype=float)[keep],
        bool(np.any(opens[counted] > start) or np.any(closes < np.inf)),
    )


# -- numbers in exact arithmetic ----------------------------------------------
#
# A log age is not a fraction, so a number here is a sum of fractions times
# logs of ages: {None: q, t: c, ...} is q + c log(t) + ... Two such sums with
# the same terms are the same number exactly.

Number = dict


def _exactly(value: float) -> Fraction:
    """``value`` as the decimal it was written as: 0.1 is one tenth, not the
    double next to it."""
    return Fraction(repr(float(value)))


def _plus(total: Number, number: Number, times: Fraction) -> None:
    """Add ``times number`` to ``total``."""
    for term, value in number.items():
        value = total.get(term, Fraction(0)) + times * value
        if value:
            total[term] = value
        else:
            total.pop(term, None)


def _sign(number: Number) -> int | None:
    """-1, 0 or 1; ``None`` where the digits of a double do not tell."""
    if not number:
        return 0
    if len(number) == 1 and None in number:
        return 1 if number[None] > 0 else -1
    parts = [
        float(value) * (1.0 if term is None else math.log(term))
        for term, value in number.items()
    ]
    size = sum(abs(part) for part in parts)
    value = math.fsum(parts)
    if abs(value) > 1e-12 * size:
        return 1 if value > 0 else -1
    if None in number:
        return None
    # c1 log t1 + c2 log t2 + ... = 0 is t1^c1 t2^c2 ... = 1
    whole = math.lcm(*(value.denominator for value in number.values()))
    powers = {term: int(value * whole) for term, value in number.items()}
    if sum(abs(power) for power in powers.values()) > 200:
        return None
    product = Fraction(1)
    for term, power in powers.items():
        product *= Fraction(term) ** power
    return 0 if product == 1 else None


def _solve(
    A: list[list[Fraction]], rhs: list[Number], free: list[Fraction]
) -> list[Number] | None:
    """Numbers ``v`` with ``A v = rhs`` exactly, a coordinate that the
    equations leave free at its value of ``free``; ``None`` for none."""
    size = len(free)
    rows = [(list(row), dict(value)) for row, value in zip(A, rhs)]
    pivots: dict[int, tuple[list[Fraction], Number]] = {}
    for row, value in rows:
        for j, (pivot, at) in pivots.items():
            if row[j]:
                times = row[j]
                row = [p - times * q for p, q in zip(row, pivot)]
                _plus(value, at, -times)
        found = [j for j in range(size) if row[j]]
        if not found:
            if _sign(value) != 0:
                return None
            continue
        j = max(found, key=lambda i: abs(row[i]))
        over = 1 / row[j]
        row = [p * over for p in row]
        value = {term: v * over for term, v in value.items()}
        for i, (pivot, at) in pivots.items():
            if pivot[j]:
                times = pivot[j]
                _plus(at, value, -times)
                pivots[i] = ([p - times * q for p, q in zip(pivot, row)], at)
        pivots[j] = (row, value)
    out: list[Number] = [{None: v} if v else {} for v in free]
    for j, (pivot, at) in pivots.items():
        number = dict(at)
        for i in range(size):
            if i != j and pivot[i]:
                _plus(number, out[i], -pivot[i])
        out[j] = number
    return out


# -- the directions -----------------------------------------------------------


class Model(NamedTuple):
    """What of ``z`` a fit is free to move."""

    #: Whether the baseline takes in a constant, and whether the law's
    #: spread is searched with it.
    constant: bool
    spread: bool
    #: Whether ``y`` is the log age.
    log: bool
    #: -1 where a rise of the linear predictor makes an age at or below 0
    #: later (an accelerated failure time model on the whole line).
    signed: bool


def _columns(
    model: Model, rows: Rows, at: npt.NDArray, x: npt.NDArray, spread: bool
) -> npt.NDArray:
    """The columns ``(1, y, Z)`` of the rows ``at`` at the ages ``x``, those
    that cannot move left out (``y`` unless ``spread``)."""
    x = x[at]
    out = [rows.Z[at]]
    if spread:
        out.insert(0, (np.log(x) if model.log else x)[:, None])
    if model.constant:
        out.insert(0, np.ones((x.size, 1)))
    columns = np.hstack(out)
    return columns * np.sign(x)[:, None] if model.signed else columns


class _Programme(NamedTuple):
    """The linear programme for the directions ``shift``-ed and in the
    columns' own ``spread``: ``basis @ w`` for every ``w`` leaves the exact
    failures still, and ``falls @ w`` may not be above 0."""

    basis: npt.NDArray
    falls: npt.NDArray
    shift: npt.NDArray
    spread: npt.NDArray
    #: The law's spread: its column, or ``None`` where it is not moved.
    law: int | None
    #: Whether some failure is exact, which a tighter law raises.
    exact: bool


def _programme(model: Model, rows: Rows, spread: bool) -> _Programme | None:
    """The programme of ``rows``, with the law's spread or not; ``None``
    where the exact failures hold every direction still."""
    still = _columns(model, rows, rows.exact, rows.low, spread)
    down = rows.has_low & ~rows.exact
    up = rows.has_high & ~rows.exact
    falls = np.vstack(
        [
            _columns(model, rows, down, rows.low, spread),
            -_columns(model, rows, up, rows.high, spread),
        ]
    )
    size = still.shape[1]
    if size == 0:
        return None
    shift = np.zeros(size)
    centred = model.constant and not model.signed
    # (the rows found failed are held with their signs turned)
    sign = np.r_[np.ones(len(still) + int(down.sum())), -np.ones(up.sum())]
    every = np.vstack([still, falls]) * sign[:, None]
    if centred:
        # the constant takes in the means
        shift[1:] = every[:, 1:].mean(axis=0)
    scale = np.sqrt(np.mean((every - shift) ** 2, axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    if centred:
        scale[0] = 1.0
        falls = falls - falls[:, :1] * shift
        still = still - shift
    still, falls = still / scale, falls / scale
    basis = np.eye(size)
    if len(still):
        r = np.linalg.qr(still, mode="r")
        _, held, V = np.linalg.svd(r)
        limit = max(still.shape) * np.finfo(float).eps * held[0]
        basis = V[int(np.sum(held > limit)) :].T
        if basis.shape[1] == 0:
            return None
        falls = np.unique(np.round(falls @ basis, 13), axis=0)
    return _Programme(
        basis,
        falls,
        shift,
        scale,
        int(model.constant) if spread else None,
        bool(len(still)),
    )


def _linprog(programme: _Programme, cost: npt.NDArray) -> npt.NDArray | None:
    """The direction of the least ``cost`` (of the columns), each of its
    parts within 1, or ``None`` where none has a cost below 0."""
    from scipy.optimize import linprog

    basis, falls = programme.basis, programme.falls
    size, free = basis.shape
    low, high = np.full(size, -1.0), np.ones(size)
    if programme.law is not None:
        low[programme.law] = 0.0
    whole = free == size and np.array_equal(basis, np.eye(size))
    A, b = [falls], [np.zeros(len(falls))]
    if not whole:
        A += [basis, -basis]
        b += [high, -low]
    A_ub = np.vstack(A)
    found = linprog(
        cost @ basis,
        A_ub=A_ub if len(A_ub) else None,
        b_ub=np.concatenate(b) if len(A_ub) else None,
        bounds=list(zip(low, high)) if whole else [(None, None)] * free,
        method="highs",
    )
    if found.status != 0 or not found.fun < -1e-8:
        return None
    return np.asarray(basis @ found.x, dtype=float)


def _push(programme: _Programme) -> npt.NDArray | None:
    """A direction that seems to raise the likelihood for ever."""
    basis, falls = programme.basis, programme.falls
    cost = np.zeros(len(basis))
    if len(falls):
        cost = basis @ falls.sum(axis=0) / len(falls)
    if programme.law is not None and programme.exact:
        cost[programme.law] -= 1e-3
    return _linprog(programme, cost)


def _exact_direction(
    model: Model,
    rows: Rows,
    programme: _Programme,
    d: npt.NDArray,
    level: bool = False,
) -> bool:
    """Whether a direction next to ``d`` leaves every row where it may be,
    worked out and tried in exact arithmetic, and raises the likelihood
    (or, ``level``, moves no row at all: the likelihood is the same all
    along it)."""
    raw = d / programme.spread
    first = int(model.constant)
    if model.constant:
        raw[0] -= float(raw @ programme.shift)
    law = programme.law
    tight = law is not None and d[law] > _STILL
    size = float(raw[law] if tight else np.max(np.abs(raw)))
    raw = raw / size
    coefs = raw[first + (law is not None) :]
    # only the numbers that move: the constant, and these coefficients
    use = np.flatnonzero(np.abs(coefs) > 1e-9 * np.max(np.abs(raw)))
    moving = np.r_[raw[:first], coefs[use]]
    guess = [_exactly(v).limit_denominator(10**9) for v in moving]

    def read(at: npt.NDArray, x: npt.NDArray) -> list:
        """Each distinct row's columns, its ``y`` where the law tightens,
        and how far it seems to move."""
        x, Z = x[at], rows.Z[at][:, use]
        side = np.sign(x) if model.signed else np.ones(x.size)
        kept = np.unique(
            np.column_stack([x if tight else np.zeros(x.size), side, Z]) + 0.0,
            axis=0,
        )
        out = []
        for age, turn, *z in kept.tolist():
            columns = [Fraction(int(turn))] * first
            columns += [int(turn) * _exactly(v) for v in z]
            y: Number = {}
            if tight and model.log and age != 1:
                y = {_exactly(age): Fraction(1)}
            elif tight and not model.log and age:
                y = {None: _exactly(age)}
            seems = float(np.dot([float(v) for v in columns], moving))
            if tight:
                seems += math.log(age) if model.log else age
            out.append((columns, y, abs(seems * size)))
        return out

    still = read(rows.exact, rows.low)
    falls = read(rows.has_low & ~rows.exact, rows.low)
    rises = read(rows.has_high & ~rows.exact, rows.high)
    held = _independent(
        still + [row for row in falls + rises if row[2] <= _STILL]
    )
    v = _solve(
        [columns for columns, *_ in held],
        [{term: -c for term, c in y.items()} for _, y, _ in held],
        guess,
    )
    if v is None:
        return False

    def moves(row: tuple) -> int | None:
        total = dict(row[1])
        for column, number in zip(row[0], v):
            if column:
                _plus(total, number, column)
        return _sign(total)

    if any(moves(row) != 0 for row in still):
        return False
    signs = [moves(row) for row in falls]
    signs += [None if s is None else -s for s in map(moves, rises)]
    if any(s is None or s > 0 for s in signs):
        return False
    if level:
        return not any(signs) and not still
    return bool(tight and still) or any(s == -1 for s in signs)


def _independent(held: list) -> list:
    """Some of the rows ``held`` whose columns say all that they say
    together (the others are tried on the answer, as every row is)."""
    if not held:
        return []
    from scipy.linalg import qr

    A = np.array([[float(v) for v in columns] for columns, *_ in held])
    if A.shape[1] == 0:
        return held[:1]
    scale = np.max(np.abs(A), axis=0)
    A = A / np.where(scale > 0, scale, 1.0)
    _, r, order = qr(A.T, mode="economic", pivoting=True)
    size = np.abs(np.diag(r))
    rank = int(np.sum(size > 1e-10 * max(float(size[0]), 1e-300)))
    return [held[i] for i in sorted(order[: max(rank, 1)])]


def _can_move(programme: _Programme, d: npt.NDArray) -> npt.NDArray:
    """Which columns some direction of the programme moves, ``d`` being one
    of them (it may leave some out). A cost drawn at random on the columns
    not seen to move is 0 along every direction only if none moves them."""
    seen = np.abs(d) > 1e-6
    rng = np.random.default_rng(0)
    while not seen.all():
        cost = np.where(seen, 0.0, rng.uniform(0.5, 1.0, seen.size))
        cost *= rng.choice([-1.0, 1.0], seen.size)
        for way in (cost, -cost):
            found = _linprog(programme, way)
            if found is not None and np.any(np.abs(found[~seen]) > 1e-6):
                seen |= np.abs(found) > 1e-6
                break
        else:
            break
    return seen


# -- one age, and the flat law ------------------------------------------------


def _one_age(rows: Rows) -> bool:
    """Whether one age explains every row, so that a law gathered there
    has a likelihood with no upper limit (some failure is exact), or one
    that gets as near to 1 as asked for and never is."""
    low = np.max(rows.low[rows.has_low], initial=-np.inf)
    high = np.min(rows.high[rows.has_high], initial=np.inf)
    return bool(low <= high if rows.exact.any() else low < high)


def _flat_slope(
    data: Any, Z: npt.NDArray, link: str, log: bool
) -> tuple[float, float] | None:
    """The slope of the log-likelihood in ``b`` at the best law with ``b =
    0``, per unit and in the ages' own spread, of units looked at once, and
    the negative log-likelihood there; ``None`` where the slope is not
    known to well within ``_SLOPE``."""
    from surpyval.univariate.binomial_regression import (
        _fisher,
        _fit_glm,
        _pieces,
    )

    failed = np.asarray(data.mask_l, dtype=bool)
    x = np.zeros(failed.size)
    x[data.mask_l], x[data.mask_r] = data.x_l, data.x_r
    y = np.log(x) if log else x
    n = np.asarray(data._likelihood_counts(), dtype=float)
    keep = (n > 0) & np.isfinite(y)
    y, n, failed, Z = y[keep], n[keep], failed[keep], Z[keep]
    spread = float(np.std(y))
    y = (y - np.mean(y)) / (spread if spread > 0 else 1.0)
    sd = np.std(Z, axis=0)
    Z = (Z - Z.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    X = np.column_stack([np.ones(y.size), Z])
    hits = np.where(failed, n, 0.0)
    b, best, converged = _fit_glm(hits, n, X, link)
    if not converged:
        return None
    eta = X @ b
    score, information = _fisher(hits, n, X, link, eta)
    log_p, _, ratio, weight = _pieces(link, eta)
    slope = float(np.sum(y * ratio * (hits - n * np.exp(log_p))))
    try:
        # how far the best law there can be from ``b``, and what that is
        # worth in the slope
        off = np.linalg.solve(information, score)
    except np.linalg.LinAlgError:
        return None
    across = X.T @ (n * weight * y)
    error = 10.0 * abs(float(across @ off)) / n.sum()
    if not error < 0.1 * _SLOPE:
        return None
    return slope / float(n.sum()), -best


# -- the refusal --------------------------------------------------------------


def truncated_answer(
    rows: Rows, model: Model, family: tuple[str, str]
) -> bool | None:
    """What a test made for units seen through windows says of the data:
    ``True``, there is a maximum (nothing is then refused), ``False``,
    there is none, or ``None``, it does not tell. There is none yet."""
    return None


def _model_of(
    kind: str, name: str, fitter: Any, fixed: dict, rows: Rows
) -> Model:
    from ._fit_skeleton import origin_entry

    entry = origin_entry(kind, fitter.dist)
    names = list(fitter.param_map)
    constant = entry is not None and not any(
        names[i] in fixed for i in entry[0]
    )
    free = constant and not any(name in fixed for name in names)
    whole_line = not np.isfinite(float(fitter.dist.support[0]))
    linear = (kind, name) in _LINEAR
    ends = np.concatenate([rows.low[rows.has_low], rows.high[rows.has_high]])
    spread = free and linear
    log = not whole_line
    if kind == ACCELERATED_FAILURE_TIME:
        # A coefficient held at a value is worth ``b`` times it in ``z``
        given = any(
            value != 0 for key, value in fixed.items() if key not in names
        )
        spread = spread and not given
        if not linear and free and not given and name in _GATHER:
            # Gathered where every unit's own age is the same
            spread = bool(rows.exact.any() and np.all(ends > 0))
        log = True
    if rows.windows and not rows.exact.any():
        spread = False
    return Model(
        constant,
        spread,
        log,
        kind == ACCELERATED_FAILURE_TIME and whole_line,
    )


def refuse_no_maximum(
    fitter: Any,
    kind: str | None,
    data: Any,
    Z: npt.NDArray,
    fixed: dict,
    pmap: dict,
    per_column: bool,
    origin: npt.NDArray | None,
) -> Answer:
    """Refuse (:class:`NoFiniteMaximumError`) data proven to have no maximum
    under the regression ``fitter`` of the family ``kind``, saying what runs
    off and what to do.

    ``Z`` are the covariates as given, ``pmap`` the coefficients' names and
    columns, and ``fixed`` the parameters held (an aliased coefficient
    among them), whose columns are left out. ``origin`` is where the
    covariates are measured from, where the baseline cannot take a constant
    in and is kept at their means (``center=True``).

    Returns what else was found (:class:`Answer`)."""
    if (
        kind
        not in (
            PROPORTIONAL_HAZARD,
            PROPORTIONAL_ODDS,
            ACCELERATED_FAILURE_TIME,
        )
        or not per_column
        or getattr(fitter.dist, "discrete", False)
    ):
        return Answer()
    name = canonical_name(fitter.dist) or ""
    names = sorted(pmap, key=pmap.__getitem__)
    free = [j for j in range(Z.shape[1]) if names[j] not in fixed]
    Zf = Z[:, free]
    if origin is not None:
        Zf = Zf - origin[free]
    rows = read_rows(data, Zf, fitter.dist.support)
    if not rows.exact.size:
        return Answer()
    model = _model_of(kind, name, fitter, fixed, rows)
    if rows.windows:
        answer = truncated_answer(rows, model, (kind, name))
        if answer is not None:
            if not answer:
                raise NoFiniteMaximumError(_message([], name, rows, "age"))
            return Answer()
        if kind == ACCELERATED_FAILURE_TIME and name not in _LOG_CONCAVE:
            return Answer()
    baseline_free = not any(key in fixed for key in fitter.param_map)
    if name in _GATHER and baseline_free and _one_age(rows):
        raise NoFiniteMaximumError(_message([], name, rows, "one age"))
    link = _LINEAR.get((kind, name))
    # The likelihood is concave in ``z``'s own numbers: without a direction
    # it has a highest point
    linear = link is not None or (
        name == "Exponential" and kind != PROPORTIONAL_ODDS
    )
    concave = (
        linear
        and model.constant
        and baseline_free
        and not rows.windows
        and not any(value != 0 for value in fixed.values())
    )
    for spread in (False, True) if model.spread else (False,):
        programme = _programme(model, rows, spread)
        d = None if programme is None else _push(programme)
        if programme is None or d is None:
            continue
        if not _exact_direction(model, rows, programme, d):
            concave = False
            continue
        runs = []
        if not spread:
            moved = _can_move(programme, d)[int(model.constant) :]
            runs = [names[free[j]] for j in np.flatnonzero(moved)]
        raise NoFiniteMaximumError(
            _message(runs, name, rows, "law" if spread else "covariates")
        )
    if not concave:
        return Answer()
    if link is None or np.any(rows.has_low & rows.has_high):
        return Answer(exists=True)
    flat = _flat_slope(data, Zf, link, model.log)
    if flat is None:
        return Answer()
    if flat[0] > _SLOPE:
        return Answer(exists=True, looked_at_once=True)
    slope, best = flat
    if slope < -_SLOPE:
        raise NoFiniteMaximumError(_message([], name, rows, "flat"))
    # Level at the flat law: because the age is a mix of the covariates, or
    # by chance (the fit then runs, and has to beat that law)
    programme = _programme(model, rows, True)
    assert programme is not None
    ages = programme.falls[:, 1]
    others = np.delete(programme.falls, 1, axis=1)
    mix = np.linalg.lstsq(others, -ages, rcond=None)[0]
    if np.max(np.abs(others @ mix + ages)) <= _STILL:
        d = np.insert(mix, 1, 1.0)
        if _exact_direction(model, rows, programme, d, level=True):
            raise NoFiniteMaximumError(_message([], name, rows, "level"))
    return Answer(to_beat=best)


def refuse_separated(rows: Rows, constant: bool, names: list[str]) -> None:
    """Refuse data in which the covariates of one of a model's parameters
    separate the units (:class:`NoFiniteMaximumError`), for a model whose
    units all live longer, or all shorter, as that parameter's linear
    predictor rises: the columns of ``rows.Z``, with ``constant`` where the
    parameter itself is free, and the coefficients called ``names``.

    This is the direction of :func:`refuse_no_maximum` with everything else
    held where it is, so it needs nothing of the law but that order. It is
    not known to hold for units seen through windows, and nothing is said of
    them."""
    if rows.windows or not rows.exact.size:
        return
    model = Model(constant, spread=False, log=True, signed=False)
    programme = _programme(model, rows, False)
    d = None if programme is None else _push(programme)
    if programme is None or d is None:
        return
    if _exact_direction(model, rows, programme, d):
        moved = np.flatnonzero(_can_move(programme, d)[int(constant) :])
        runs = [names[j] for j in moved]
        raise NoFiniteMaximumError(_message(runs, "", rows, "covariates"))


def refuse_separated_share(
    more: npt.NDArray, Z: npt.NDArray, names: list[str]
) -> None:
    """:func:`refuse_separated` for a share of the units (those that can
    ever fail, those that fail at 0), whatever the rest of the model: the
    likelihood of ``more`` of the rows rises with it, and that of the others
    falls or does not move. Nothing is said where all are of one kind: the
    share itself then runs to its end, which the fit says in its own
    words."""
    if not more.any() or more.all():
        return
    zeros, none = np.zeros(more.size), np.zeros(more.size, dtype=bool)
    refuse_separated(
        Rows(zeros, zeros, ~more, more, none, Z, False), True, names
    )


def _message(runs: list[str], name: str, rows: Rows, why: str) -> str:
    """What is said of data with no maximum: why there is none and what to
    do."""
    start = "No finite maximum: "
    if not np.any(rows.has_high):
        return (
            f"{start}no unit failed, so the likelihood keeps increasing as "
            "every life grows without bound. A fit needs a failure. For a "
            "lower bound on the life of a Weibull or Exponential whose shape "
            "is known, use surpyval.weibayes(x, c, n, beta=...)."
        )
    if not np.any(rows.has_low):
        return (
            f"{start}every unit was found failed and none is known to have "
            "been running at any age, so the likelihood keeps increasing as "
            "every life shrinks. Give an age at which some units were still "
            "running (c=1), or between which they failed (c=2)."
        )
    if why == "covariates" and runs:
        one = len(runs) == 1
        listed = ", ".join(repr(run) for run in runs)
        return (
            f"{start}the likelihood keeps increasing as the coefficient"
            f"{'' if one else 's'} of {listed} grow{'s' if one else ''} "
            "without bound, so there is no best estimate (a covariate "
            "separates the failures from the units still running, as a group "
            "in which nothing failed does). Merge the group with another, "
            "leave the covariate out, or fit with a penalty "
            "(penalizer=0.1, say), which keeps the coefficients finite."
        )
    if why == "flat":
        return (
            f"{start}each unit was looked at once, and those found failed "
            "were no older than those still running once the covariates are "
            f"allowed for, so the likelihood keeps increasing as the {name} "
            "law spreads out until the age does not matter. Fit the share "
            "that failed with BinomialRegression, or fix the law's shape or "
            "scale (fixed={...})."
        )
    if why == "level":
        return (
            f"{start}the age and the covariates cannot be told apart (as "
            "where the units of each group were all looked at at one age), "
            f"so {name} laws of any spread have the same likelihood. Look at "
            "some units of a group at another age, leave a covariate out, or "
            "fix the law's shape or scale (fixed={...})."
        )
    if why == "one age":
        what = "one age explains every row"
    else:
        what = "the covariates and one law reproduce every failure age exactly"
    return (
        f"{start}{what}, so the likelihood keeps increasing as the {name} "
        "law tightens around it without end. Give more failures at "
        "different ages, leave covariates out, or fix the law's shape or "
        "scale (fixed={...})."
    )


# -- the start ----------------------------------------------------------------


def one_look_start(
    kind: str, name: str, data: Any, Z: npt.NDArray, free: list[int]
) -> npt.NDArray | None:
    """The parameters of the highest likelihood of units each looked at
    once, where :func:`refuse_no_maximum` has found that there is one: a
    binomial regression on the constant, the age and the ``free`` columns
    of ``Z`` is the same likelihood in other terms. ``None`` where it does
    not come out. (The regression's own search starts there, and judges
    it.)"""
    from surpyval.univariate.binomial_regression import _fit_glm

    link = _LINEAR[kind, name]
    failed = np.asarray(data.mask_l, dtype=bool)
    x = np.zeros(failed.size)
    x[data.mask_l], x[data.mask_r] = data.x_l, data.x_r
    n = np.asarray(data._likelihood_counts(), dtype=float)
    with np.errstate(divide="ignore"):
        y = x if name in _ON_THE_AGE else np.log(x)
    keep = (n > 0) & np.isfinite(y)
    A = np.column_stack([y, Z[:, free]])[keep]
    middle, spread = A.mean(axis=0), A.std(axis=0)
    if not np.all(spread > 0):
        return None
    X = np.column_stack([np.ones(len(A)), (A - middle) / spread])
    hits = np.where(failed, n, 0.0)[keep]
    b, _, converged = _fit_glm(hits, n[keep], X, link)
    slopes = b[1:] / spread
    if not converged or not slopes[0] > 0:
        return None
    a, b = b[0] - float(slopes @ middle), slopes[0]
    # z = a + b y + g'Z, in the family's own parameters
    with np.errstate(over="ignore"):
        if name in ("Weibull", "LogLogistic"):
            baseline = [np.exp(-a / b), b]
        else:
            baseline = [-a / b, 1.0 / b]
    side = {ACCELERATED_FAILURE_TIME: 1.0 / b, PROPORTIONAL_ODDS: -1.0}
    coefs = np.zeros(Z.shape[1])
    coefs[free] = slopes[1:] * side.get(kind, 1.0)
    out = np.array([*baseline, *coefs])
    return out if np.all(np.isfinite(out)) and out[0] != 0 else None


def baseline_start(dist: Any, data: Any, refuse: bool) -> Any:
    """The fit of the baseline ``dist`` to ``data`` without the covariates,
    to start a regression's search from. Where the baseline alone has no
    maximum though the regression can have one, a guess: the fit to every
    row's age taken as that of a failure, and to a fifth earlier and later,
    so that they differ. Data that one age explains, which no regression has
    a maximum on, are refused as the baseline refuses them; and so are any
    that it refuses where a refusal of the regression's is not wanted
    (``refuse``, :func:`refusal_wanted`)."""
    fit = dist._fit_from_surpyval_data
    try:
        found = fit(data)
    except NoFiniteMaximumError:
        if not refuse or _one_age(
            read_rows(data, np.zeros((len(data.c), 0)), dist.support)
        ):
            raise
        found = None
    if found is not None and (
        getattr(found, "maximum", None) != "no finite maximum" or not refuse
    ):
        return found
    from surpyval.utils.surpyval_data import SurpyvalData

    x = np.asarray(data.x, dtype=float)
    if x.ndim == 2:
        low, high = x[:, 0], x[:, 1]
        low = np.where(np.isfinite(low), low, high)
        high = np.where(np.isfinite(high), high, low)
        x = 0.5 * (low + high)
    size = float(np.max(np.abs(x))) or 1.0
    x = np.where(x != 0, x, 1e-3 * size) if np.all(x >= 0) else x
    step = 0.2 * np.where(x != 0, np.abs(x), size)
    ages = np.concatenate([x, x, x - step, x + step])
    return fit(SurpyvalData(ages, None, None, None, group_and_sort=True))
