"""Whether data have no maximum under a law that reads each unit's age
through one number, told before any search and with a proof.

A Weibull regression, among others, reads each unit's age through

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

A linear programme looks for a direction. It lets a row miss by about 1e-7
of the columns' spread, so what it finds is only a suggestion: the
direction is worked out again in exact arithmetic and tried on every row
(:func:`_exact_direction`), and data are said to have no maximum on that
alone. Nor is there said to be a maximum because the programme finds
nothing: its multipliers have to prove it (:func:`_none_there`).

**Units seen through a window** (entered late, or known of only if they
failed by an age). A unit's likelihood is then the share of its window that
its range takes, which is never below the range's own probability.

- *A direction with* ``db`` *above 0, some failure exact.* The likelihood
  without the windows has no upper limit along it, so neither has this one.
  (It may fall at first, where an exact failure lies just past its entry.)
- *A direction with* ``db = 0``. Every ``z`` of a unit moves by the same
  amount, and for a law with a log-concave density the part of a window
  above a point never loses share as the law moves up past it, nor the part
  below as it moves down.
- *A direction with* ``db`` *above 0, no failure exact.* Nothing is proven,
  and none is looked for.

**The flat law.** The law can also spread out for ever (``b`` to 0), until
the age does not matter. That has a limit in two cases, and in both the
likelihood is concave in the right terms, so its highest point over ``b >=
0`` is at ``b = 0`` exactly when it does not rise from the best law there:

- units each looked at once (running at an age, or found failed by one),
  whose limit is a binomial regression without the age
  (:func:`_flat_slope`);
- failures and running units that all entered late, under a Weibull or a
  Gumbel. The limit has a constant hazard in ``y``
  (:func:`_late_flat_slope`). This is so however many covariates there are
  and whatever their rank.

This module knows of arrays alone, not of the models: :func:`rows_of`,
:func:`prove` and :func:`raising_direction` are for any fit whose units'
``z`` is as above. The regressions' use of it is
``univariate/regression/_no_maximum.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_lstsq, finite_svd

#: A row this close to not moving, in the columns' own spread, is taken as
#: not moving, for the exact arithmetic to confirm.
_STILL = 1e-7
#: Rows whose columns differ by less than this, in the columns' own spread,
#: may be a tie or not: where they cannot all be still, one of them is held.
_ALIKE = 1e-6
#: How many choices of the rows to hold still are tried.
_CHOICES = 10
#: The slope at the flat law below which the likelihood is said to fall,
#: per unit and in the ages' own spread.
_SLOPE = 1e-7


class Rows(NamedTuple):
    """What each row of the data says of its unit's age (:func:`rows_of`)."""

    #: The age (as given) at which the unit was still running, that by
    #: which it had failed, and which rows say each. Both, and equal, for
    #: an exact failure. (0 where the row does not say.)
    low: npt.NDArray
    high: npt.NDArray
    has_low: npt.NDArray
    has_high: npt.NDArray
    exact: npt.NDArray
    Z: npt.NDArray
    #: How many units each row stands for.
    n: npt.NDArray
    #: The window each unit was seen through: the age at which it entered
    #: (``start`` for one watched from the start) and that by which it had
    #: to fail to be known of (infinite for none).
    opens: npt.NDArray
    closes: npt.NDArray
    #: Where the law's support starts.
    start: float
    #: ``Z`` as fractions, where the numbers of ``Z`` are not decimals as
    #: they were written (one over a stress, say).
    exact_Z: npt.NDArray | None = None
    #: Which columns of ``Z`` are the logs of those of ``exact_Z``; ``None``
    #: for none.
    logs: tuple[bool, ...] | None = None
    #: What multiplies each unit's age in ``y = log(times age)``, as
    #: fractions; ``None`` for 1.
    times: npt.NDArray | None = None
    #: What the refusals say of the data as given (:func:`rows_of` leaves out
    #: what a window says already): which rows are of units still running,
    #: whether any of the data is, and whether some range shares an end with
    #: its unit's window.
    runs: npt.NDArray | None = None
    running: bool = True
    shares: bool = False

    @property
    def windows(self) -> bool:
        """Whether some unit was seen through a window that cuts off part of
        the law's support."""
        return bool(
            np.any(self.opens > self.start) or np.any(self.closes < np.inf)
        )

    def kept(self, keep: npt.NDArray) -> Rows:
        """These rows without those not in ``keep``."""
        parts: list[Any] = [
            part[keep] if isinstance(part, np.ndarray) else part
            for part in self
        ]
        return Rows(*parts)


def rows_of(
    low: npt.ArrayLike,
    high: npt.ArrayLike,
    Z: npt.ArrayLike,
    n: npt.ArrayLike | None = None,
    opens: npt.ArrayLike | None = None,
    closes: npt.ArrayLike | None = None,
    start: float = 0.0,
    exact_Z: npt.NDArray | None = None,
    logs: tuple[bool, ...] | None = None,
    times: npt.NDArray | None = None,
) -> Rows:
    """The :class:`Rows` of units that failed between the ages ``low`` and
    ``high``: equal for an exact failure, ``high`` infinite for a unit still
    running at ``low``, and ``low`` at ``start`` or below for one found
    failed by ``high``.

    ``Z`` has a column for each number that is free to move (none that is
    held at a value, nor one that the others and a constant make up); ``n``
    is how many units a row stands for, ``opens`` the ages at which they
    entered and ``closes`` those by which they had to fail to be known of.

    Rows that say nothing are left out: a range that fills its unit's
    window (a unit running at the age it entered, or at the start of the
    support), and a row that stands for no unit. A side on which the range
    fills the window says nothing either."""
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    size = low.size

    def full(value: npt.ArrayLike | None, none: float) -> npt.NDArray:
        if value is None:
            return np.full(size, none)
        out = np.array(np.broadcast_to(np.asarray(value, float), size))
        return np.where(np.isnan(out), none, out)

    count = full(n, 1.0)
    entry = np.maximum(full(opens, start), start)
    known = full(closes, np.inf)
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or len(Z) != size:
        Z = Z.reshape(size, -1)
    exact = low == high
    has_low = exact | (low > entry)
    has_high = exact | (high < known)
    runs = np.isposinf(high)
    shares = ((low <= entry) & (entry > start)) | (
        (high >= known) & (known < np.inf)
    )
    return Rows(
        np.where(has_low, low, 0.0),
        np.where(has_high, high, 0.0),
        has_low,
        has_high,
        exact,
        Z,
        count,
        entry,
        known,
        float(start),
        exact_Z,
        logs,
        times,
        runs,
        bool(np.any(runs & (count > 0))),
        bool(np.any(shares & ~exact & (count > 0))),
    ).kept((count > 0) & (has_low | has_high))


# -- numbers in exact arithmetic ----------------------------------------------
#
# A log age is not a fraction, so a number here is a sum of fractions times
# logs of ages: {None: q, t: c, ...} is q + c log(t) + ... Two such sums with
# the same terms are the same number exactly.

Number = dict


def exactly(value: float | Fraction) -> Fraction:
    """``value`` as the decimal it was written as: 0.1 is one tenth, not the
    double next to it. (A fraction is itself.)"""
    if isinstance(value, Fraction):
        return value
    return Fraction(repr(float(value)))


def _plus(total: Number, number: Number, times: Fraction) -> None:
    """Add ``times number`` to ``total``."""
    for term, value in number.items():
        value = total.get(term, Fraction(0)) + times * value
        if value:
            total[term] = value
        else:
            total.pop(term, None)


def _float(number: Number) -> float:
    """The number as a double."""
    return math.fsum(
        float(value) * (1.0 if term is None else math.log(term))
        for term, value in number.items()
    )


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


def solve_exactly(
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

    #: Whether the baseline takes in a constant (``a``), and whether the
    #: law's spread is searched with it (``b``).
    constant: bool = True
    spread: bool = True
    #: Whether ``y`` is the log age.
    log: bool = True
    #: Whether the law of ``z`` has a log-concave density, so that a
    #: direction that leaves the spread alone says as much of units seen
    #: through windows. (Where it has not, none is looked for among them.)
    log_concave: bool = True
    #: Whether the likelihood of each row is a log-concave function of ``a``,
    #: ``b`` and ``gamma``, all free, with nothing else fitted: without a
    #: direction it then has a highest point.
    concave: bool = False
    #: The link of the law's units looked at once (``"cloglog"``,
    #: ``"probit"`` or ``"logit"``), of a ``concave`` model whose spread is
    #: free; ``None`` where the flat law is not to be looked at.
    link: str | None = None


def _age(model: Model, rows: Rows, x: npt.NDArray) -> npt.NDArray:
    """``y`` at the ages ``x``, one for each row."""
    if not model.log:
        return x
    y = np.log(np.where(x > 0, x, 1.0))
    return y if rows.times is None else y + np.log(rows.times.astype(float))


def _columns(
    model: Model, rows: Rows, at: npt.NDArray, x: npt.NDArray, spread: bool
) -> npt.NDArray:
    """The columns ``(1, y, Z)`` of the rows ``at`` at the ages ``x``, those
    that cannot move left out (``y`` unless ``spread``)."""
    out = [rows.Z[at]]
    if spread:
        out.insert(0, _age(model, rows, x)[at][:, None])
    if model.constant:
        out.insert(0, np.ones((int(at.sum()), 1)))
    return np.hstack(out)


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
    #: Whether the exact failures' rank is clear of the rounding.
    clear: bool


def _programme(model: Model, rows: Rows, spread: bool) -> _Programme:
    """The programme of ``rows``, with the law's spread or not. Its
    ``basis`` has no column where the exact failures hold every direction
    still."""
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
    shift = np.zeros(size)
    # (the rows found failed are held with their signs turned)
    sign = np.r_[np.ones(len(still) + int(down.sum())), -np.ones(up.sum())]
    every = np.vstack([still, falls]) * sign[:, None]
    if model.constant:
        # the constant takes in the means
        shift[1:] = every[:, 1:].mean(axis=0)
    scale = np.sqrt(np.mean((every - shift) ** 2, axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    if model.constant:
        scale[0] = 1.0
        falls = falls - falls[:, :1] * shift
        still = still - shift
    still, falls = still / scale, falls / scale
    basis, clear = np.eye(size), True
    if len(still) and size:
        r = np.linalg.qr(still, mode="r")
        _, held, V = finite_svd(r)
        limit = max(still.shape) * np.finfo(float).eps * held[0]
        clear = not np.any((held > limit) & (held <= 1e4 * limit))
        basis = V[int(np.sum(held > limit)) :].T
        falls = np.unique(np.round(falls @ basis, 13), axis=0)
    return _Programme(
        basis,
        falls,
        shift,
        scale,
        int(model.constant) if spread else None,
        bool(len(still)),
        clear,
    )


def _linprog(programme: _Programme, cost: npt.NDArray) -> Any:
    """The linear programme's answer for the least ``cost`` (of the
    columns), each part of the direction within 1; ``None`` where the
    solver did not solve it."""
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
    return found if found.status == 0 else None


def _direction(programme: _Programme, found: Any) -> npt.NDArray | None:
    """The direction ``found`` by :func:`_linprog`, or ``None`` for none
    with a cost below 0."""
    if found is None or not found.fun < -1e-8:
        return None
    return np.asarray(programme.basis @ found.x, dtype=float)


def _push(programme: _Programme, law_alone: bool = False) -> Any:
    """What the linear programme answers when asked for a direction that
    raises the likelihood for ever (``law_alone``, by a tighter law
    alone)."""
    basis, falls = programme.basis, programme.falls
    cost = np.zeros(len(basis))
    if len(falls) and not law_alone:
        cost = basis @ falls.sum(axis=0) / len(falls)
    if programme.law is not None and programme.exact:
        cost[programme.law] -= 1e-3
    return _linprog(programme, cost)


def _none_there(programme: _Programme, found: Any) -> bool:
    """Whether the answer ``found`` of :func:`_push` proves that there is no
    direction, nor one that moves no row.

    The programme's multipliers put weights ``m``, all above 0, on the rows
    with ``m @ falls = k law + r``: ``k`` at or above 0, ``law`` the part of
    ``w`` that moves the law's spread, and ``r`` what the rounding leaves. A
    direction ``w`` of length 1 has ``falls @ w <= 0`` and ``law @ w >= 0``,
    so ``m @ |falls @ w| + k law @ w = -r @ w``, which is no more than the
    length of ``r``; and it is no less than the smallest singular value of
    the rows so weighted. With ``r`` shorter than that there is no such
    ``w``."""
    if not programme.clear:
        return False
    basis, falls = programme.basis, programme.falls
    if basis.shape[1] == 0:
        return True
    if found is None or not len(falls):
        return False
    m = 1.0 / len(falls) - np.asarray(found.ineqlin.marginals)[: len(falls)]
    m = np.maximum(m, 1.0 / len(falls))
    r, weighted = m @ falls, m.min() * falls
    if programme.law is not None:
        law = basis[programme.law]
        size = float(law @ law)
        k = max(float(r @ law) / size, 0.0) if size > 0 else 0.0
        r = r - k * law
        weighted = np.vstack([weighted, k * law])
    least = np.linalg.svd(weighted, compute_uv=False)
    if least.size < basis.shape[1]:
        return False
    rounding = 1e-12 * float(m.sum()) * float(np.max(np.abs(falls)))
    return bool(np.linalg.norm(r) + rounding < 0.1 * least[-1])


def _exact_direction(
    model: Model,
    rows: Rows,
    programme: _Programme,
    d: npt.NDArray,
    level: bool = False,
) -> npt.NDArray | None:
    """The direction ``(da, db, dgamma)`` next to ``d`` that leaves every
    row where it may be, worked out and tried in exact arithmetic, and
    raises the likelihood (or, ``level``, moves no row at all: the
    likelihood is the same all along it); ``None`` where there is none that
    can be shown to.

    Rows that lie closer together than the programme can tell are not all
    still along a direction that separates them. So where holding them all
    fails, one of each such group is held (:func:`_near_ties`)."""
    along = _held_still(model, rows, programme, d, level)
    if along is None and not level:
        along = _held_still(model, rows, programme, d, level, True)
    return along


def _held_still(
    model: Model,
    rows: Rows,
    programme: _Programme,
    d: npt.NDArray,
    level: bool,
    near_ties: bool = False,
) -> npt.NDArray | None:
    """:func:`_exact_direction`, with the rows that ``d`` seems not to move
    all held still, or, ``near_ties``, some of them, by as little as every
    column can add."""
    raw = d / programme.spread
    first = int(model.constant)
    if model.constant:
        raw[0] -= float(raw @ programme.shift)
    law = programme.law
    tight = law is not None and d[law] > _STILL
    coefs = raw[first + (law is not None) :]
    in_log = np.array(rows.logs or (False,) * coefs.size, dtype=bool)
    in_log &= np.abs(coefs) > 1e-9 * np.max(np.abs(raw))
    size = float(np.max(np.abs(coefs[in_log] if in_log.any() else raw)))
    size = float(raw[law]) if tight else size
    raw, coefs = raw / size, coefs / size
    # only the numbers that move: the constant, and these coefficients
    counts = np.abs(coefs) > 1e-9 * np.max(np.abs(raw))
    if near_ties:
        counts = ~np.array(rows.logs or (False,) * coefs.size, dtype=bool)
    use = np.flatnonzero(counts & ~in_log)
    moving = np.r_[raw[:first], coefs[use]]
    guess = [exactly(v).limit_denominator(10**9) for v in moving]
    # The coefficient of a log has to be a fraction for its sums with the
    # other logs to be known exactly: one with few digits is tried
    turns = {
        j: exactly(coefs[j]).limit_denominator(1000)
        for j in np.flatnonzero(in_log).tolist()
    }
    both = [*use.tolist(), *turns]

    def read(at: npt.NDArray, x: npt.NDArray) -> list:
        """Each distinct row's columns, what moves it beside them (its
        ``y`` where the law tightens, and the logs), and how far it seems
        to move."""
        seen: dict = {}
        ages = x[at] if tight else np.zeros(int(at.sum()))
        every = rows.Z if rows.exact_Z is None else rows.exact_Z
        every = every[at][:, both]
        by = rows.times[at] if tight and rows.times is not None else None
        for i, (age, z) in enumerate(zip(ages.tolist(), every.tolist())):
            key = (age, *z, None if by is None else by[i])
            if key in seen:
                continue
            columns = [Fraction(1)] * first
            columns += [exactly(v) for v in z[: use.size]]
            y: Number = {}
            if tight and model.log:
                age = exactly(age) * (1 if by is None else by[i])
                y = {age: Fraction(1)} if age != 1 else {}
            elif tight and age:
                y = {None: exactly(age)}
            seems = float(np.dot([float(v) for v in columns], moving))
            seems += _float(y)
            for value, (j, turn) in zip(z[use.size :], turns.items()):
                seems += coefs[j] * math.log(value)
                if value != 1:
                    _plus(y, {exactly(value): Fraction(1)}, turn)
            seen[key] = columns, y, abs(seems * size)
        return list(seen.values())

    still = read(rows.exact, rows.low)
    falls = read(rows.has_low & ~rows.exact, rows.low)
    rises = read(rows.has_high & ~rows.exact, rows.high)
    loose = falls + rises
    near = [row for row in loose if row[2] <= _STILL]

    def moves(row: tuple, v: list[Number]) -> int | None:
        total = dict(row[1])
        for column, number in zip(row[0], v):
            if column:
                _plus(total, number, column)
        return _sign(total)

    def tried(held: list) -> tuple[list[Number] | None, list]:
        """The direction that leaves the rows ``held`` still, where it is
        one that will do, and the rows that it moves the wrong way."""
        v = solve_exactly(
            [columns for columns, *_ in held],
            [{term: -c for term, c in y.items()} for _, y, _ in held],
            guess,
        )
        if v is None or any(moves(row, v) != 0 for row in still):
            return None, []
        signs = [moves(row, v) for row in falls]
        signs += [
            None if s is None else -s for s in (moves(r, v) for r in rises)
        ]
        wrong = [r for r, s in zip(loose, signs) if s is None or s > 0]
        moved = any(signs) or bool(tight and still)
        return (None if wrong or moved == level else v), wrong

    if not near_ties:
        v, _ = tried(independent_rows(still + near))
    else:
        # (another of a group is held where one moves some the wrong way)
        v = None
        ahead: list = []
        for _ in range(_CHOICES):
            held = still + ahead + near
            v, wrong = tried(_near_ties(held, still + loose, model.constant))
            if v is not None or not wrong:
                break
            ahead = wrong + [row for row in ahead if row not in wrong]
    if v is None:
        return None
    along = np.zeros(2 + rows.Z.shape[1])
    numbers = [_float(number) for number in v]
    along[:first], along[1] = numbers[:first], float(tight)
    along[2 + use] = numbers[first:]
    for j, turn in turns.items():
        along[2 + j] = float(turn)
    return along


def independent_rows(held: list) -> list:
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


def _near_ties(held: list, every: list, constant: bool) -> list:
    """Of the rows ``held``, from the first on, each whose columns are not
    alike (:data:`_ALIKE`, in the spread that the columns have over ``every``
    row) to a combination of those taken before it. The first column is the
    ``constant``, where there is one."""
    if not held:
        return []
    A = np.array([[float(v) for v in columns] for columns, *_ in held])
    if A.shape[1] == 0:
        return held[:1]
    of_all = np.array([[float(v) for v in columns] for columns, *_ in every])
    if constant:
        shift = np.r_[0.0, of_all[:, 1:].mean(axis=0)]
        A, of_all = A - shift, of_all - shift
    scale = np.sqrt(np.mean(of_all**2, axis=0))
    A = A / np.where(scale > 0, scale, 1.0)
    taken: list = []
    axes = np.zeros((0, A.shape[1]))
    for row, a in zip(held, A):
        rest = a - (a @ axes.T) @ axes
        rest = rest - (rest @ axes.T) @ axes
        size = float(np.linalg.norm(rest))
        if size > _ALIKE:
            axes = np.vstack([axes, rest / size])
            taken.append(row)
        if len(taken) == A.shape[1]:
            break
    return taken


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
            found = _direction(programme, _linprog(programme, way))
            if found is not None and np.any(np.abs(found[~seen]) > 1e-6):
                seen |= np.abs(found) > 1e-6
                break
        else:
            break
    return seen


class _Look(NamedTuple):
    """What :func:`_look` finds."""

    #: A direction ``(da, db, dgamma)`` that raises the likelihood for ever,
    #: and which columns of ``Z`` some such direction moves.
    along: npt.NDArray | None = None
    moved: npt.NDArray | None = None
    #: Whether it is proven that there is none, nor one that moves no row.
    none_there: bool = False


def _look(model: Model, rows: Rows, spread: bool) -> _Look:
    """A direction, with the law's spread moving or not, that lowers no row
    and raises one, proven in exact arithmetic."""
    alone = False
    if rows.windows:
        if spread and not rows.exact.any():
            return _Look()
        # a law whose shares may fall: a tighter law alone tells
        alone = not model.log_concave
        if alone and not spread:
            return _Look()
    programme = _programme(model, rows, spread)
    if programme.basis.shape[1] == 0:
        return _Look(none_there=programme.clear)
    found = _push(programme, alone)
    d = _direction(programme, found)
    if d is None:
        return _Look(none_there=not alone and _none_there(programme, found))
    along = _exact_direction(model, rows, programme, d)
    if along is None or (alone and not along[1] > 0):
        return _Look()
    moved = _can_move(programme, d)[int(model.constant) + int(spread) :]
    return _Look(along, moved)


def raising_direction(
    model: Model, rows: Rows, spread: bool
) -> npt.NDArray | None:
    """Which columns of ``Z`` (``True`` for each) move along a direction
    that never lowers the likelihood and raises it, proven in exact
    arithmetic; ``None`` where none is found, which says nothing. With
    ``spread`` the law may tighten along it (``db`` above 0), and then no
    column need move. (Of units seen through windows, the likelihood may
    fall at first along such a one, and then has no limit.)

    A counting process whose events have the rate ``d/dt exp(z)`` at age
    ``t`` has the same directions: each event as an exact failure, and each
    unit as one still running where its watch ends (and where it starts, if
    ``exp(z)`` may fall with the age).

    Examples
    --------
    >>> from surpyval.utils.no_maximum_proof import (
    ...     Model, raising_direction, rows_of
    ... )
    >>> inf = float("inf")
    >>> rows = rows_of([1, 2, 3, 3], [1, 2, inf, inf], [[0], [0], [1], [1]])
    >>> raising_direction(Model(), rows, spread=False).tolist()
    [True]
    """
    if not rows.exact.size:
        return None
    return _look(model, rows, spread).moved


def tightens(rows: Rows, model: Model) -> bool:
    """Whether a law of some life ``a + gamma' Z`` that tightens without end
    has a likelihood with no upper limit on ``rows``, proven in exact
    arithmetic: some failure is exact, that life is the age of every exact
    failure, and it is inside the range of every other row, or at an end of
    it. The rows are to be those that such a law could make impossible: a
    unit still running that may never fail is none of them.

    Examples
    --------
    One failure age in each of two groups:

    >>> from surpyval.utils.no_maximum_proof import Model, rows_of, tightens
    >>> rows = rows_of([5, 5, 9], [5, 5, 9], [[0], [0], [1]])
    >>> tightens(rows, Model())
    True
    >>> rows = rows_of([5, 6, 9], [5, 6, 9], [[0], [0], [1]])
    >>> tightens(rows, Model())
    False
    """
    if not rows.exact.any():
        return False
    programme = _programme(model, rows, True)
    if programme.basis.shape[1] == 0:
        return False
    d = _direction(programme, _push(programme, law_alone=True))
    if d is None:
        return False
    along = _exact_direction(model, rows, programme, d)
    return along is not None and bool(along[1] > 0)


def direction_of(
    model: Model, rows: Rows, exact_Z: Callable[[], npt.NDArray] | None = None
) -> npt.NDArray | None:
    """The coefficients of ``Z`` along a direction, the law's spread left
    alone, that never lowers the likelihood and raises it, proven in exact
    arithmetic; ``None`` where none is found, which says nothing.
    ``exact_Z`` works out ``Z`` in fractions, where its numbers are not
    decimals as they were written (differences of them): it is asked for
    only where the programme finds a direction.

    Examples
    --------
    >>> from surpyval.utils.no_maximum_proof import (
    ...     Model, direction_of, rows_of
    ... )
    >>> inf = float("inf")
    >>> rows = rows_of([1, 2, 3, 3], [1, 2, inf, inf], [[0], [0], [1], [1]])
    >>> direction_of(Model(), rows).tolist()
    [-1.0]
    """
    if not rows.exact.size:
        return None
    programme = _programme(model, rows, False)
    if programme.basis.shape[1] == 0:
        return None
    d = _direction(programme, _push(programme))
    if d is None:
        return None
    if exact_Z is not None:
        rows = rows._replace(exact_Z=exact_Z())
    along = _exact_direction(model, rows, programme, d)
    return None if along is None else along[2:]


def fractions_of(Z: npt.NDArray) -> npt.NDArray:
    """The numbers of ``Z`` as the decimals that they were written as."""
    out = np.empty(Z.shape, dtype=object)
    out.ravel()[:] = [exactly(v) for v in Z.ravel().tolist()]
    return out


# -- one age, and the flat laws -----------------------------------------------


def one_age(rows: Rows) -> bool:
    """Whether one age explains every row, so that a law gathered there
    has a likelihood with no upper limit (some failure is exact), or one
    that gets as near to 1 as asked for and never is. (For a law that can
    gather around any one age, covariates or not.)"""
    low = np.max(rows.low[rows.has_low], initial=-np.inf)
    high = np.min(rows.high[rows.has_high], initial=np.inf)
    return bool(low <= high if rows.exact.any() else low < high)


class _Flat(NamedTuple):
    """The best law with ``b = 0``: the slope of the log-likelihood in ``b``
    there, per unit and in the ages' own spread, and the negative
    log-likelihood."""

    slope: float
    neg_ll: float


def _standard(
    model: Model, rows: Rows
) -> tuple[npt.NDArray, npt.NDArray, float, float]:
    """``y`` of rows with one age each, in its own spread; the columns
    ``(1, Z)`` in theirs; and the mean and spread of ``y``."""
    y = _age(model, rows, np.where(rows.has_high, rows.high, rows.low))
    middle, spread = float(np.mean(y)), float(np.std(y)) or 1.0
    sd = np.std(rows.Z, axis=0)
    Z = (rows.Z - rows.Z.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    X = np.column_stack([np.ones(y.size), Z])
    return (y - middle) / spread, X, middle, spread


def _known(
    slope: float,
    neg_ll: float,
    score: npt.NDArray,
    information: npt.NDArray,
    across: npt.NDArray,
    size: float,
) -> _Flat | None:
    """The :class:`_Flat` of a law found by a search, unless the slope is
    not known to well within ``_SLOPE``: how far the best law there can be
    from the one found, and what that is worth in the slope."""
    try:
        off = np.linalg.solve(information, score)
    except np.linalg.LinAlgError:
        return None
    if not 10.0 * abs(float(across @ off)) / size < 0.1 * _SLOPE:
        return None
    return _Flat(slope / size, neg_ll)


def _flat_slope(model: Model, rows: Rows) -> _Flat | None:
    """The best law with ``b = 0`` of units each looked at once; ``None``
    where it is not known well enough."""
    from surpyval.univariate.binomial_regression import (
        fit_glm,
        link_pieces,
        score_and_information,
    )

    assert model.link is not None
    y, X, *_ = _standard(model, rows)
    n, link = rows.n, model.link
    hits = np.where(rows.has_high, n, 0.0)
    b, best, converged = fit_glm(hits, n, X, link)
    if not converged:
        return None
    eta = X @ b
    score, information = score_and_information(hits, n, X, link, eta)
    log_p, _, ratio, weight = link_pieces(link, eta)
    slope = float(np.sum(y * ratio * (hits - n * np.exp(log_p))))
    across = X.T @ (n * weight * y)
    return _known(slope, -best, score, information, across, float(n.sum()))


def _late_flat_slope(model: Model, rows: Rows) -> _Flat | None:
    """The best law with ``b = 0`` of failures and running units that all
    entered late, under a Weibull or a Gumbel; ``None`` where it is not
    known well enough.

    With ``c = a + log b`` the log-likelihood is the sum over the failures
    of ``c + b y + gamma' Z``, less the sum over all of the integral of
    ``exp(c + b u + gamma' Z)`` from ``u`` at the entry to ``y``. The log of
    that integral is convex in ``(c, b, gamma)``, so the log-likelihood is
    concave, at ``b = 0`` too, where each unit's hazard is constant in
    ``y``: a Poisson regression on the time each was watched for."""
    y, X, middle, spread = _standard(model, rows)
    entry = (_age(model, rows, rows.opens) - middle) / spread
    watched, n = y - entry, rows.n
    failed = np.where(rows.exact, n, 0.0)
    if not (np.all(watched > 0) and np.all(np.isfinite(watched))):
        return None

    def value(b: npt.NDArray) -> tuple[float, npt.NDArray]:
        with np.errstate(over="ignore", invalid="ignore"):
            eta = X @ b
            mean = n * watched * np.exp(eta)
            return float(failed @ eta - mean.sum()), mean

    b = np.zeros(X.shape[1])
    b[0] = math.log(failed.sum() / float(n @ watched))
    best, mean = value(b)
    for _ in range(100):
        score = X.T @ (failed - mean)
        information = X.T @ (mean[:, None] * X)
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            return None
        gain, size = float(score @ step), 1.0
        while size > 1e-10:
            new, mean_new = value(b + size * step)
            if new >= best - 1e-12 * abs(best):
                break
            size *= 0.5
        else:
            break
        b, best, mean = b + size * step, new, mean_new
        if gain < 1e-24 * float(n.sum()):
            break
    score = X.T @ (failed - mean)
    information = X.T @ (mean[:, None] * X)
    middles = 0.5 * (y + entry)
    slope = float(failed @ y - mean @ middles)
    # the density of the age itself: d eta / d x is 1 / spread, and 1 / x
    # with the log age
    ages = np.log(rows.high[rows.exact]) if model.log else 0.0
    best -= float(failed.sum()) * math.log(spread)
    best -= float(np.sum(rows.n[rows.exact] * ages))
    across = X.T @ (mean * middles)
    return _known(slope, -best, score, information, across, float(n.sum()))


# -- the proof ----------------------------------------------------------------


class Proof(NamedTuple):
    """What :func:`prove` finds of the data."""

    #: What runs off, where there is no maximum: ``"covariates"`` (the
    #: coefficients ``moved``, and the constant with them), ``"law"`` (it
    #: tightens around ages that the covariates explain), ``"flat"`` or
    #: ``"late"`` (it spreads out until the age does not matter), or
    #: ``"level"`` (laws of any spread have the same likelihood). Empty
    #: where none of these is proven, which says nothing.
    why: str = ""
    #: Which columns of ``Z`` run off, for ``"covariates"`` and ``"law"``.
    moved: npt.NDArray | None = None
    #: A direction ``(da, db, dgamma)`` that proves it, where one does.
    along: npt.NDArray | None = None
    #: Whether it is proven that there is a maximum. (``False`` says
    #: nothing.)
    exists: bool = False
    #: A negative log-likelihood that a fit has to be below: that of a law
    #: spread out for ever, where the likelihood neither rises nor falls
    #: from it to the digits there are.
    to_beat: float | None = None


def prove(rows: Rows, model: Model) -> Proof:
    """Whether the data ``rows`` have no maximum under ``model``, or have
    one, where either can be proven.

    Examples
    --------
    Failures at 1 and 2 in one group, and a second in which both units were
    still running at 3: the second group's coefficient runs off.

    >>> from surpyval.utils.no_maximum_proof import Model, prove, rows_of
    >>> inf = float("inf")
    >>> rows = rows_of([1, 2, 3, 3], [1, 2, inf, inf], [[0], [0], [1], [1]])
    >>> found = prove(rows, Model())
    >>> found.why, found.moved.tolist()
    ('covariates', [True])
    """
    if not rows.exact.size:
        return Proof()
    settled = False
    for spread in (False, True) if model.spread else (False,):
        look = _look(model, rows, spread)
        if look.along is not None:
            why = "law" if look.along[1] > 0 else "covariates"
            return Proof(why, look.moved, look.along)
        settled = look.none_there
    if not model.concave:
        return Proof()
    once = not np.any(rows.has_low & rows.has_high)
    if not rows.windows:
        if model.link is None or not once:
            return Proof(exists=settled)
        flat, why = _flat_slope(model, rows), "flat"
    else:
        # concave with late entry alone, of failures and running units
        # under a Weibull or a Gumbel
        if (
            model.link != "cloglog"
            or np.any(rows.closes < np.inf)
            or np.any(rows.has_high & ~rows.exact)
        ):
            return Proof()
        if np.any(rows.opens <= rows.start):
            # watched from the start, a flat law has no chance
            return Proof(exists=settled)
        flat, why = _late_flat_slope(model, rows), "late"
    if flat is None:
        return Proof()
    if flat.slope > _SLOPE:
        return Proof(exists=settled)
    if flat.slope < -_SLOPE:
        return Proof(why)
    along = _level(model, rows) if why == "flat" else None
    if along is not None:
        return Proof("level", along=along)
    return Proof(to_beat=flat.neg_ll)


def _level(model: Model, rows: Rows) -> npt.NDArray | None:
    """The direction that moves no row where the age is a mix of the
    covariates, in units each looked at once: laws of any spread then have
    the same likelihood."""
    programme = _programme(model, rows, True)
    ages = programme.falls[:, 1]
    others = np.delete(programme.falls, 1, axis=1)
    mix = finite_lstsq(others, -ages, rcond=None)[0]
    if np.max(np.abs(others @ mix + ages)) > _STILL:
        return None
    d = np.insert(mix, 1, 1.0)
    return _exact_direction(model, rows, programme, d, level=True)


#: For the proofs that other packages make of their own numbers
add_to, sign_of = _plus, _sign
