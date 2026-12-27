r"""A ceiling for additive hazards with a Weibull or a Gompertz baseline over
every shape, scale and coefficient there is
(``docs/proofs/additive_weibull.rst``). In the words of the Weibull:

With ``xb`` the last time, ``y = log(x / xb)`` and ``t`` the baseline's
cumulative hazard at ``xb``, a unit has

.. math::
    H_i = t e^{s y_i} + x_i \beta'Z_i , \qquad
    h_i = t s e^{s y_i} / x_i + \beta'Z_i ,

both linear in ``(t, beta)`` at a fixed shape ``s``. So the log-likelihood is
concave in them there, and has a ceiling from multipliers (theorem 1): numbers
``q > 0``, one for each limit ``h_i >= 0`` and ``H_i >= 0``, that balance its
slopes. The ceiling is a function of ``s`` alone. Over a range of shapes the
multipliers are moved with ``s`` so that they balance all along (theorem 2).
Shapes above ``S`` have a formula (theorem 3), and those next to 0 one set of
multipliers (theorem 4). A Gompertz has the same with other functions of the
age (:class:`Law`), and two far ends (theorems 8 and 9). With late entry a unit
costs ``H(x) - H(e)``, which is linear too (theorems 11 to 17). All in ranges
(:mod:`surpyval.utils.enclosures`).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils import enclosures as en
from surpyval.utils.box_proof import evaluate
from surpyval.utils.enclosures import Iv, trusted
from surpyval.utils.linalg import finite_pinv
from surpyval.utils.weights import as_weighted

from ..kinds import ADDITIVE_HAZARD

Array = npt.NDArray

#: What the multipliers of the limits cost, in all, in log-likelihood
_COST = 1e-7
#: Ranges of shapes looked at before giving up, fewer with many units (most
#: fits take fewer than 500, and the most that one of 380 proven took is 3,426)
RANGES = 5_000
_AT_ONCE = 64
#: Added to ``e^{s y}`` in the limits at large shapes (:func:`_slopes`)
_FLOOR = 1e-8
_NOT_TRUSTED = (
    "numpy's exp or log is less exact on this machine than a proof needs"
)
_LARGEST = Fraction(float(np.finfo(float).max))
#: The width, as a share, at which a range is tried without it
_NARROW = 1e-2


class Law:
    """A baseline at a fixed shape ``s >= 0``: its hazard is ``t a(x)`` and
    its cumulative hazard ``t b(x)``, with ``b = 1`` at the last age. ``y``
    is what :meth:`ages` makes of the ages."""

    def ages(self, x: Array) -> Any:
        raise NotImplementedError

    def numbers(self, x: Array, s: Any, floor: Any = 0.0) -> Any:
        """``a`` and ``b`` as numbers, for one shape or a column of them;
        ``floor`` is what :func:`_slopes` says."""
        raise NotImplementedError

    def parts(self, x: Array, y: Any, s: Any, floor: Any = None) -> Any:
        """The same in ranges."""
        raise NotImplementedError

    def slopes(self, x: Array, s: Array, floor: Any = 0.0) -> Any:
        """Their derivatives in ``s``, close to (nothing is proven by
        them)."""
        step = 1e-5 * (1.0 + s)
        least = np.maximum(s - step, 0.0)
        above, below = self.numbers(x, s + step), self.numbers(x, least)
        over = s + step - least
        return tuple((u - v) / over for u, v in zip(above, below))

    # -- with late entry: theorem 11

    def late_ages(self, x: Array, e: Array) -> Any:
        raise NotImplementedError

    def late_numbers(self, x: Array, e: Array, s: Any, floor: Any) -> Any:
        """``a(x)``; ``b`` at the age of the unit's limit (:meth:`Rows.edge`),
        or ``None`` where the limits of the hazard are enough; and ``b(x) -
        b(e)``. In units of ``t`` that can be the law's own."""
        raise NotImplementedError

    def late_parts(
        self, x: Array, e: Array, y: Any, s: Any, floor: Any
    ) -> Any:
        """The same in ranges."""
        raise NotImplementedError


def _ratio(v: Any) -> Any:
    """``(1 - e^{-v}) / v`` in doubles, 1 at 0."""
    v = np.asarray(v, dtype=float)
    near = v < 1e-8
    w = np.where(near, 1.0, v)
    return np.where(near, 1.0 - 0.5 * v, -np.expm1(-w) / w)


class _Weibull(Law):
    """``e^{s y} s / x`` and ``e^{s y}``, ``y = log(x / last)``."""

    def ages(self, x: Array) -> Any:
        return en.log(en.constant(x)) - en.log(en.constant(np.max(x)))

    def numbers(self, x: Array, s: Any, floor: Any = 0.0) -> Any:
        e = np.exp(s * np.log(x / x.max())) + floor
        return s * e / x, e

    def slopes(self, x: Array, s: Array, floor: Any = 0.0) -> Any:
        y = np.log(x / x.max())
        e = np.exp(s * y)
        return (e * (1.0 + s * y) + floor) / x, e * y

    def parts(self, x: Array, y: Any, s: Any, floor: Any = None) -> Any:
        e = en.exp(s * y)
        if floor is not None:
            e = e + Iv(floor)
        return e * s / en.constant(x), e

    def late_ages(self, x: Array, e: Array) -> Any:
        late = e > 0
        last = en.log(en.constant(np.max(x)))
        log_e = en.log(en.constant(np.where(late, e, x)))
        log_x = en.log(en.constant(x))
        # (log of each age, and of the exit over the entry, 0 with none)
        return log_x - last, log_e - last, (log_x - log_e) * (1.0 * late)

    def late_numbers(self, x: Array, e: Array, s: Any, floor: Any) -> Any:
        late, last = e > 0, x.max()
        at = np.exp(s * np.log(x / last))
        edge = np.where(late, e, x)
        passed = np.where(late, -np.expm1(-s * np.log(x / edge)), 1.0)
        limit = np.exp(s * np.log(edge / last))
        return s * (at + floor) / x, limit + floor, at * passed

    def late_parts(
        self, x: Array, e: Array, y: Any, s: Any, floor: Any
    ) -> Any:
        exit_, edge, way = y
        late = 1.0 * (e > 0)
        at, limit = en.exp(s * exit_), en.exp(s * edge)
        loss = at * (-en.expm1(-(s * way)) * late + (1.0 - late))
        if floor is not None:
            limit = limit + Iv(floor)
            return (at + Iv(floor)) * s / en.constant(x), limit, loss
        return at * s / en.constant(x), limit, loss


class _Next(_Weibull):
    """A Weibull of a shape from 0 to 1 where every unit entered late, in
    units of ``v = s t`` (theorem 14): the hazard ``v e^{s y} / x``, which at
    a shape of 0 is ``v / x``. There the hazards' limits are enough."""

    def late_numbers(self, x: Array, e: Array, s: Any, floor: Any) -> Any:
        at = np.exp(s * np.log(x / x.max()))
        way = np.log(x / e)
        return (at + floor) / x, None, at * way * _ratio(s * way)

    def late_parts(
        self, x: Array, e: Array, y: Any, s: Any, floor: Any
    ) -> Any:
        exit_, _, way = y
        at = en.exp(s * exit_)
        loss = at * en.exp_ratio(s * way) * way
        if floor is not None:
            return (at + Iv(floor)) / en.constant(x), None, loss
        return at / en.constant(x), None, loss


class _Gompertz(Law):
    """A Gompertz with the hazard ``b e^{g x}``, and ``s = |g|`` times the
    last age: rising (``g >= 0``) or falling. With ``u = x / last`` and
    ``r(v) = (1 - e^{-v}) / v``, 1 at 0, they are ``e^{-s l} / (last r(s))``
    and ``u r(s u) / r(s)``, the second times ``e^{-s l}`` where it rises;
    ``l`` is ``1 - u`` where it rises, and ``u`` where it falls."""

    def __init__(self, rises: bool) -> None:
        self.rises = rises

    def ages(self, x: Array) -> Any:
        u = en.constant(x) / float(np.max(x))
        return u, ((1.0 - u).clip(low=0.0) if self.rises else u)

    def numbers(self, x: Array, s: Any, floor: Any = 0.0) -> Any:
        last = x.max()
        u = x / last
        e = np.exp(-s * ((1.0 - u) if self.rises else u))
        b = u * _ratio(s * u) / _ratio(s) * (e if self.rises else 1.0)
        return e / (last * _ratio(s)) + floor / last, b + floor

    def parts(self, x: Array, y: Any, s: Any, floor: Any = None) -> Any:
        u, lag = y
        last = float(np.max(x))
        e = en.exp(-(s * lag))
        over = 1.0 / en.exp_ratio(s * 1.0)
        a = e * over / last
        b = en.exp_ratio(s * u) * over * u
        if self.rises:
            b = b * e
        if floor is not None:
            a, b = a + Iv(floor) / last, b + Iv(floor)
        return a, b

    # (a falling one in units of its hazard at the first entry, as with a
    # steep fall what is left at the last age is next to nothing)

    def late_ages(self, x: Array, e: Array) -> Any:
        last, edge = float(np.max(x)), np.where(e > 0, e, x)
        u, w = en.constant(x) / last, (Iv(x) - Iv(e)) / last
        v = en.constant(edge) / last
        if self.rises:
            lag, other = (1.0 - u).clip(low=0.0), (1.0 - v).clip(low=0.0)
        else:
            first = float(np.min(e))
            lag = (Iv(x) - Iv(first)) / last
            other = ((Iv(e) - Iv(first)) / last).clip(low=0.0)
        return lag, other, v, w

    def late_numbers(self, x: Array, e: Array, s: Any, floor: Any) -> Any:
        last, over = x.max(), 1.0 / _ratio(s)
        w = (x - e) / last
        spent = w * _ratio(s * w) * over
        if not self.rises:
            at = np.exp(-s * (x - e.min()) / last)
            loss = np.exp(-s * (e - e.min()) / last) * spent
            return (at * over + floor) / last, None, loss
        at, v = np.exp(-s * (1.0 - x / last)), np.where(e > 0, e, x) / last
        limit = np.exp(-s * (1.0 - v)) * v * _ratio(s * v) * over
        return (at * over + floor) / last, limit + floor, at * spent

    def late_parts(
        self, x: Array, e: Array, y: Any, s: Any, floor: Any
    ) -> Any:
        lag, other, v, w = y
        last = float(np.max(x))
        over = 1.0 / en.exp_ratio(s * 1.0)
        at, there = en.exp(-(s * lag)), en.exp(-(s * other))
        spent = en.exp_ratio(s * w) * over * w
        more = Iv(0.0) if floor is None else Iv(floor)
        a = (at * over + more) / last
        if not self.rises:
            return a, None, there * spent
        limit = there * en.exp_ratio(s * v) * over * v + more
        return a, limit, at * spent


WEIBULL, NEXT = _Weibull(), _Next()
RISING, FALLING = _Gompertz(True), _Gompertz(False)


class Rows(NamedTuple):
    """Units watched to ``x``, from 0 or from ``e``: failed there, or still
    running."""

    x: Array
    failed: Array
    n: Array
    Z: Array
    law: Law = WEIBULL
    #: The ages at entry, or ``None`` where all are 0
    e: "Array | None" = None

    @property
    def y(self) -> Any:
        if self.e is None:
            return self.law.ages(self.x)
        return self.law.late_ages(self.x, self.e)

    @property
    def watched(self) -> Array:
        return self.x if self.e is None else self.x - self.e

    @property
    def watched_in(self) -> Iv:
        """The same in ranges."""
        return Iv(self.x) if self.e is None else Iv(self.x) - Iv(self.e)

    @property
    def edge(self) -> Array:
        """The age at which the unit's cumulative hazard is a limit: its
        entry, and where that is 0 its exit."""
        return (
            self.x if self.e is None else np.where(self.e > 0, self.e, self.x)
        )

    def numbers(self, s: Any, floor: Any = 0.0) -> Any:
        """What ``h``, the cumulative hazard at the edge and the unit's loss
        read of ``t``, in doubles; ``None`` for the second where the law
        needs no such limit."""
        if self.e is None:
            a, b = self.law.numbers(self.x, s, floor)
            return a, b, self.law.numbers(self.x, s)[1]
        return self.law.late_numbers(self.x, self.e, s, floor)

    def slopes(self, s: Array, floor: Any = 0.0) -> Any:
        """Their derivatives in ``s``, close to."""
        if self.e is None:
            da, db = self.law.slopes(self.x, s, floor)
            return da, db, db
        step = 1e-5 * (1.0 + s)
        least = np.maximum(s - step, 0.0)
        above, below = self.numbers(s + step), self.numbers(least)
        return tuple(
            None if u is None else (u - v) / (s + step - least)
            for u, v in zip(above, below)
        )

    def parts(self, y: Any, s: Any, floor: Any = None) -> Any:
        """:meth:`numbers` in ranges, with ``y`` for :attr:`y`."""
        if self.e is None:
            a, b = self.law.parts(self.x, y, s, floor)
            return (
                a,
                b,
                b if floor is None else self.law.parts(self.x, y, s)[1],
            )
        return self.law.late_parts(self.x, self.e, y, s, floor)


class Ceiling(NamedTuple):
    """What :func:`ceiling` found."""

    #: Nothing is more than this above the level; ``None`` if not shown.
    gap: "float | None"
    #: Why not, or ``""``.
    reason: str
    #: A shape at which something is higher, or that was not settled.
    shape: "float | None"
    #: How many ranges of shapes were looked at.
    ranges: int
    #: From this shape on theorem 3 is used.
    far: "float | None" = None


# -- the best scale and coefficients at a shape -------------------------------


def _slopes(rows: Rows, s: float, floor: float = 0.0) -> "tuple[Array, Array]":
    """What ``h`` and ``H`` read of ``(t, beta)``. ``floor`` is added to
    the baseline's in the limits, not in what ``H`` costs: the first balance of
    theorem 1 then holds with an inequality, and the ceiling is higher; but
    numbers of 1e-50 need not cancel."""
    a, b, _ = rows.numbers(s, floor)
    h = np.column_stack([a, rows.Z])
    if b is None:
        return h, np.empty((0, h.shape[1]))
    return h, np.column_stack([b, rows.edge[:, None] * rows.Z])


def best_at(
    rows: Rows, s: float, floor: float = 0.0, within: float = _COST
) -> Any:
    """``(t, beta)`` close to the best at the shape ``s``, by Newton's steps
    on the log-likelihood with a small multiple of the logs of the limits
    added; ``None`` where none is found. ``within`` is what the
    limits' logs may cost."""
    A, B = _slopes(rows, s, floor)
    d, N = A.shape[1], rows.x.size
    gain = rows.n * rows.failed
    loss = np.r_[rows.n @ rows.numbers(s)[2], (rows.n * rows.watched) @ rows.Z]
    # (each column in units of its size)
    unit = 1.0 / np.maximum(
        np.max(np.abs(np.concatenate([A, B])), axis=0),
        1e-300,
    )
    A, B, loss = A * unit, B * unit, loss * unit
    p = np.zeros(d)
    p[0] = np.sum(gain) / max(loss[0], 1e-300)
    cost = 1e-2 * np.sum(gain)
    last = within / (2.0 * N)

    def value(p: Array, cost: float) -> float:
        h, H = A @ p, B @ p
        if not (np.all(h > 0) and np.all(H > 0)):
            return -np.inf
        return float(
            (gain + cost) @ np.log(h) + cost * np.sum(np.log(H)) - loss @ p
        )

    while True:
        cost = max(cost * 0.05, last)
        for _ in range(200):
            h, H = A @ p, B @ p
            u, v = (gain + cost) / h, cost / H
            g = u @ A + v @ B - loss
            M = (A * (u / h)[:, None]).T @ A + (B * (v / H)[:, None]).T @ B
            # (the sizes of t and beta can be 1e20 apart)
            size = np.sqrt(np.diag(M))
            try:
                step = np.linalg.solve(M / np.outer(size, size), g / size)
            except np.linalg.LinAlgError:
                return None
            step = step / size
            fall = float(g @ step)
            if not np.isfinite(fall):
                return None
            if fall < 1e-3 * cost:
                # (close by: whole steps are safe, and square the distance)
                p = p + step
                if fall < 1e-22:
                    break
                continue
            dh, dH = A @ step, B @ step
            with np.errstate(divide="ignore", invalid="ignore"):
                room = min(
                    float(np.min(np.where(dh < 0, -h / dh, np.inf))),
                    float(
                        np.min(
                            np.where(dH < 0, -H / dH, np.inf), initial=np.inf
                        )
                    ),
                )
            far, now = min(1.0, 0.95 * room), value(p, cost)
            while far > 1e-12 and not (
                value(p + far * step, cost) > now + 1e-4 * far * fall
            ):
                far *= 0.5
            if far <= 1e-12:
                break
            p = p + far * step
        if cost == last:
            break
    if np.any(A @ p <= 0) or np.any(B @ p <= 0):
        return None
    return p * unit


# -- the ceiling over a range of shapes ---------------------------------------


class _Set(NamedTuple):
    """Multipliers at the middles of some ranges of shapes."""

    #: (ranges, rows): of ``h >= 0``, the failures' own included, and of
    #: ``H >= 0``
    on_h: Array
    on_H: Array
    #: (ranges,): what was added to ``e^{s y}`` in the limits
    floor: "Array | float" = 0.0


def _multipliers(
    rows: Rows, p: Array, s: float, floor: float = 0.0
) -> "tuple[Array, Array]":
    A, B = _slopes(rows, s, floor)
    cost = _COST / (2.0 * rows.x.size)
    on_H = cost / (B @ p) if B.size else np.zeros(rows.x.size)
    return (rows.n * rows.failed + cost) / (A @ p), on_H


class Plan(NamedTuple):
    """The numbers of theorem 2, for each range. Nothing is proven by them,
    and :func:`ceiling_of` holds for any."""

    #: The shape in the range that the multipliers are written about
    c: Array
    #: ``w_0`` and ``w_1``: those of ``h``, then those of ``H``
    moved: Array
    turned: Array
    D: Array
    M: Array
    #: What each balance is multiplied by
    unit: Array
    floor: Array


def plan(rows: Rows, lo: Array, hi: Array, q: _Set) -> Plan:
    """How the multipliers have to move with the shape, in doubles."""
    k, d = lo.size, rows.Z.shape[1] + 1
    x, n = rows.x, rows.n
    c = np.clip(0.5 * (lo + hi), lo, hi)
    with np.errstate(all="ignore"):
        floor = np.broadcast_to(q.floor, (k,))[:, None]
        on, limit, loss = rows.numbers(c[:, None], floor)
        # (a law without the second kind of limit has nothing there)
        none = limit is None
        G = np.empty((k, d, 2 * x.size))
        G[:, 0, : x.size] = on
        G[:, 0, x.size :] = 0.0 if none else limit
        G[:, 1:, : x.size] = rows.Z.T
        G[:, 1:, x.size :] = 0.0 if none else (rows.edge[:, None] * rows.Z).T
        w = np.concatenate([q.on_h, q.on_H], axis=1)
        W = w * w / np.maximum(np.concatenate([n, n]), 1e-300)
        W[:, x.size :] = w[:, x.size :] ** 2
        W[:, : x.size][:, ~rows.failed] = w[:, : x.size][:, ~rows.failed] ** 2
        # (each balance in units of its own size)
        unit = 1.0 / np.sqrt(np.einsum("kij,kj->ki", G * G, W))
        unit = np.where(np.isfinite(unit), unit, 0.0)
        G = G * unit[:, :, None]
        D = np.einsum("kij,kj->kij", G, W).transpose(0, 2, 1)
        GD = G @ D
        sound = np.all(np.isfinite(GD), axis=(1, 2))
        M = np.full_like(GD, np.nan)
        M[sound] = finite_pinv(GD[sound])
        # Columns of D: the moves; first what is missing at c, then its slope
        want = np.empty((k, d))
        want[:, 0] = loss @ n
        want[:, 1:] = (n * rows.watched) @ rows.Z
        want = want * unit
        at = np.einsum("kij,kj->ki", M, want - np.einsum("kij,kj->ki", G, w))
        da, db, dloss = rows.slopes(c[:, None], floor)
        dG = np.concatenate([da, np.zeros_like(da) if none else db], axis=1)
        moved = w + np.einsum("kij,kj->ki", D, at)
        slope = np.zeros((k, d))
        slope[:, 0] = dloss @ n - np.sum(dG * moved, axis=1)
        slope = slope * unit
        by = np.einsum("kij,kj->ki", M, slope)
    bad = ~(
        np.all(np.isfinite(D), axis=(1, 2))
        & np.all(np.isfinite(M), axis=(1, 2))
        & np.all(np.isfinite(by) & np.isfinite(at), axis=1)
    )
    for a in (D, M, at, by, moved):
        a[bad] = 0.0
    turned = np.einsum("kij,kj->ki", D, by)
    unit = np.where(bad[:, None], 0.0, unit)
    return Plan(c, moved, turned, D, M, unit, floor)


def over_ranges(rows: Rows, lo: Array, hi: Array, q: _Set) -> Array:
    """The ceiling of theorem 2 over each range of shapes; infinite where it
    is not shown."""
    return ceiling_of(rows, lo, hi, plan(rows, lo, hi, q))


def ceiling_of(rows: Rows, lo: Array, hi: Array, by: Plan) -> Array:
    """Theorem 2 for the numbers ``by``, in ranges. (Those that are not
    finite were made 0, with which nothing is shown.)"""
    k, d = lo.size, rows.Z.shape[1] + 1
    y, x, n = rows.y, rows.x, rows.n
    out, first = np.full(k, np.inf), x.size
    c, moved, turned, D, M, unit, floor = by
    none = rows.numbers(1.0)[1] is None

    def multipliers(s: Any) -> "tuple[Any, Any]":
        ds = s - Iv(c[:, None])
        return (
            ds * Iv(turned[:, :first]) + Iv(moved[:, :first]),
            ds * Iv(turned[:, first:]) + Iv(moved[:, first:]),
        )

    def missing(j: int) -> Any:
        """What the ``j``-th balance lacks."""

        def terms(p: Any) -> Any:
            s = p[0]
            on_h, on_H = multipliers(s)
            if j == 0:
                a, b, _ = rows.parts(y, s, floor)
                loss = rows.parts(y, s)[2]
                if b is None:
                    return [loss * n, -(on_h * a)]
                return [loss * n, -(on_h * a), -(on_H * b)]
            z = rows.Z[:, j - 1]
            all_of = (s * 0.0 + 1.0) * (rows.watched_in * z * n)
            if none:
                return [all_of, -(on_h * z)]
            return [all_of, -(on_h * z), -(on_H * (Iv(rows.edge) * z))]

        return terms

    L, U = lo[:, None], hi[:, None]
    half = Iv(-(r := np.nextafter(np.maximum(hi - c, c - lo), np.inf)), r)
    middle = c[:, None]
    lack = []
    for j in range(d):
        near = evaluate(missing(j), middle, middle, 1)
        over = evaluate(missing(j), L, U, 2)
        assert near.slope is not None and over.bend is not None
        lack.append(
            (
                near.value
                + near.slope[:, 0] * half
                + over.bend[:, 0, 0] * half.square() * 0.5
            )
            * unit[:, j]
        )
    # The rest is made up by a further move D l with (G(s) D) l = lack: l is
    # M lack to within |1 - M G(s) D| of itself
    S = Iv(L, U)
    a, b, _ = rows.parts(y, S, floor)
    first_guess = [
        sum(
            (Iv(M[:, i, j]) * lack[j] for j in range(1, d)),
            Iv(M[:, i, 0]) * lack[0],
        )
        for i in range(d)
    ]
    cells = []
    for i in range(d):
        row = []
        for j in range(d):
            top = (a * Iv(D[:, :first, j])).sum()
            if not none:
                top = top + (b * Iv(D[:, first:, j])).sum()
            total = Iv(M[:, i, 0]) * (top * unit[:, 0])
            for m in range(1, d):
                z = rows.Z[:, m - 1]
                part = (Iv(D[:, :first, j]) * z).sum()
                if not none:
                    own = Iv(D[:, first:, j]) * (Iv(rows.edge) * z)
                    part = part + own.sum()
                total = total + Iv(M[:, i, m]) * (part * unit[:, m])
            row.append(Iv((total - float(i == j)).size))
        cells.append(sum(row[1:], row[0]).hi)
    e_all = np.max(np.array(cells), axis=0)
    size = np.max(np.array([g.size for g in first_guess]), axis=0)
    ok = e_all < 0.5
    with np.errstate(all="ignore"):
        off = np.where(ok, (Iv(e_all) * Iv(size) / (1.0 - Iv(e_all))).hi, 0.0)
    more: Any = None
    for i in range(d):
        g = first_guess[i] + Iv(-off, off)
        g = Iv(g.lo[:, None], g.hi[:, None])
        part = Iv(D[:, :, i]) * g
        more = part if more is None else more + part
    on_h, on_H = multipliers(S)
    all_h = on_h + more[:, :first]
    ok &= np.all(all_h.lo > 0, axis=1)
    if not none:
        # (a law without these limits has no multipliers of them)
        all_H = on_H + more[:, first:]
        ok &= np.all(all_H.lo >= 0, axis=1)
    if not np.any(ok):
        return out
    f = rows.failed
    nf = n[f]
    guard = np.where(ok[:, None], 0.0, 1.0)

    def value(p: Any) -> Any:
        # - sum n (1 + log(q / n)), without the further move
        ds = p[0] - Iv(c[:, None])
        own = ds * Iv(np.where(ok[:, None], turned[:, :first], 0.0)[:, f])
        own = own + Iv((moved[:, :first] * (1 - guard) + guard)[:, f])
        return -((en.log(own / en.constant(nf)) + 1.0) * nf)

    near = evaluate(value, middle, middle, 1)
    over = evaluate(value, L, U, 2)
    assert near.slope is not None and over.bend is not None
    found = (
        near.value
        + near.slope[:, 0] * half
        + over.bend[:, 0, 0] * half.square() * 0.5
    )
    # log(q + m) >= log q - |m| / (q - |m|)
    low = Iv(np.where(ok[:, None], all_h.lo, 1.0)[:, f])
    lost = Iv(np.where(ok[:, None], more[:, :first].size, 0.0)[:, f]) / low
    found = found + (lost * nf).sum()
    out[ok] = found.hi[ok]
    return np.where(np.isnan(out), np.inf, out)


# -- shapes next to 0, and far up ---------------------------------------------


def next_to_0(rows: Rows, end: float, q: "tuple[Array, Array]") -> float:
    """The ceiling of theorem 4 over the shapes from 0 to ``end``, by the
    multipliers ``q`` of a larger shape, those of ``H >= 0`` left out."""
    n, Z = rows.n, rows.Z
    p = Z.shape[1]
    on_h = q[0]
    # The covariates' balances are made exact by a move D l of the
    # multipliers, as in theorem 2
    D = on_h[:, None] ** 2 * Z / np.where(rows.failed, n, 1.0)[:, None]
    with np.errstate(all="ignore"):
        unit = 1.0 / np.sqrt(np.sum(Z * D, axis=0))
        D = D * unit
        ZD = (Z * unit).T @ D
    if not (np.all(np.isfinite(D)) and np.all(np.isfinite(ZD))):
        return np.inf
    M = finite_pinv(ZD)
    lack = [
        ((rows.watched_in * Z[:, j] * n).sum() - (Iv(on_h) * Z[:, j]).sum())
        * unit[j]
        for j in range(p)
    ]
    off = 0.0
    for i in range(p):
        row = Iv(0.0)
        for j in range(p):
            cell = Iv(0.0)
            for m in range(p):
                part = (Iv(Z[:, m]) * D[:, j]).sum() * unit[m]
                cell = cell + Iv(M[i, m]) * part
            row = row + Iv((cell - float(i == j)).size)
        if not float(row.hi) < 0.5:
            return np.inf
        off = max(off, float(row.hi))
    first = [
        sum((Iv(M[i, j]) * lack[j] for j in range(p)), Iv(0.0))
        for i in range(p)
    ]
    size = max(float(g.size) for g in first)
    more = float((Iv(off) * size / (1.0 - Iv(off))).hi)
    all_h = Iv(on_h)
    for i in range(p):
        all_h = all_h + Iv(D[:, i]) * (first[i] + Iv(-more, more))
    if not (np.all(all_h.lo >= 0) and np.all(all_h.lo[rows.failed] > 0)):
        return np.inf
    s = Iv(np.zeros(1), np.full(1, end))
    a, _, loss = rows.parts(rows.y, Iv(s.lo[:, None], s.hi[:, None]))
    left = (a * all_h).sum() - (loss * n).sum()
    if not left.hi[0] <= 0:
        return np.inf
    f = rows.failed
    nf = n[f]
    return float((-((en.log(all_h[f] / en.constant(nf)) + 1.0) * nf)).sum().hi)


class Balance(NamedTuple):
    """Units with weights above 0 whose covariates, so weighted, add to
    exactly 0. The first is the one it was looked for."""

    units: "list[int]"
    #: Exact, the first 1
    weights: "list[Fraction]"


def _exact(Z: Array, units: "list[int]") -> "list[Fraction] | None":
    """The weights of ``units`` that balance, the first 1, worked out in
    fractions; ``None`` where there are none above 0."""
    rows = [[Fraction(float(v)) for v in Z[u]] for u in units]
    k, p = len(units) - 1, Z.shape[1]
    # p equations in the weights of the others
    table = [
        [rows[i + 1][j] for i in range(k)] + [-rows[0][j]] for j in range(p)
    ]
    at = 0
    for i in range(k):
        pick = next((j for j in range(at, p) if table[j][i] != 0), None)
        if pick is None:
            return None
        table[at], table[pick] = table[pick], table[at]
        head = table[at][i]
        table[at] = [v / head for v in table[at]]
        for j in range(p):
            if j != at and table[j][i] != 0:
                by = table[j][i]
                table[j] = [v - by * w for v, w in zip(table[j], table[at])]
        at += 1
    if any(table[j][k] != 0 for j in range(at, p)):
        return None
    found = [Fraction(1)] + [table[i][k] for i in range(k)]
    # (nor any that no double is as large as)
    return found if all(0 < w < _LARGEST for w in found) else None


def balance_of(
    rows: Rows, unit: int, among: Array, cost: Array
) -> "Balance | None":
    """A balance that holds ``unit`` and some of ``among``, with the least
    ``cost`` in all; ``None`` where none is found."""
    Z = rows.Z
    if not np.any(Z[unit]):
        return Balance([unit], [Fraction(1)])
    among = among[among != unit]
    if not among.size:
        return None
    if Z.shape[1] == 1:
        z = Z[among, 0]
        other = among[z * np.sign(Z[unit, 0]) < 0]
        if not other.size:
            return None
        k = int(other[np.argmin(cost[other] / np.abs(Z[other, 0]))])
        weights = _exact(Z, [unit, k])
        return None if weights is None else Balance([unit, k], weights)
    size = np.max(np.abs(Z), axis=0)
    size = np.where(size > 0, size, 1.0)
    scale = np.max(cost[among])
    found = linprog(
        cost[among] / scale,
        A_eq=(Z[among] / size).T,
        b_eq=-Z[unit] / size,
        method="highs-ds",
    )
    if found.status != 0:
        return None
    kept = among[found.x > 1e-9 * np.max(found.x)]
    units = [unit, *(int(k) for k in kept)]
    weights = _exact(Z, units)
    return None if weights is None else Balance(units, weights)


def _above(w: Fraction) -> Iv:
    """The range of a fraction above 0."""
    v = float(w)
    return Iv(np.nextafter(v, 0.0), np.nextafter(v, np.inf))


def late_balances(rows: Rows, most: int = 5) -> "list[Balance]":
    """Theorem 3's ``B``: of units seen no earlier than the last failure."""
    x = rows.x
    last = np.flatnonzero(x >= np.max(x[rows.failed]))
    last = last[np.argsort(-x[last], kind="stable")]
    found: list[Balance] = []
    for k in last:
        one = balance_of(
            rows, int(k), np.arange(x.size), 1.0 / (rows.n * rows.watched)
        )
        if one is not None:
            found.append(one)
        if len(found) == most:
            break
    return found


def early_balances(
    rows: Rows, most: int = 200, last: bool = True
) -> "list[Balance]":
    """Theorem 3's ``B_f``, for the failures that are in a balance: each with
    its last age as early as it can be; or, with ``last`` false, its first as
    late as it can be."""
    x = rows.x if last else -rows.x
    order = np.argsort(x, kind="stable")
    found = []
    for f in np.flatnonzero(rows.failed)[:most]:
        first = int(np.searchsorted(x[order], x[f], side="right"))
        low, high, best = first, x.size, None
        while low <= high:
            middle = (
                low if best is None and low == first else (low + high) // 2
            )
            one = balance_of(rows, int(f), order[:middle], 1.0 / rows.x)
            if one is None:
                low = middle + 1
            else:
                best, high = one, middle - 1
        if best is not None:
            found.append(best)
    return found


def _share_of(rows: Rows, late: Balance, alone: Array) -> "tuple[Array, Iv]":
    """How much of its ``n H`` each failure that is ``alone`` uses, and the
    least of ``n`` times the time watched over ``w``, over the balance and
    with what is left.
    """
    share = np.ones(rows.x.size)
    for i in late.units:
        if alone[i]:
            share[i] = 0.5
    keep = np.where(alone, 1.0 - share, 1.0)
    least = [
        (Iv(rows.n[i] * keep[i]) * rows.watched_in[i] / _above(w)).lo
        for i, w in zip(late.units, late.weights)
    ]
    return share, Iv(float(min(least)))


def _logs(rows: Rows, share: Array, alone: Array) -> Iv:
    """The sum of ``n log(share D)``, ``D`` the time watched."""
    own = rows.watched_in[alone] * share[alone]
    return (en.log(own) * rows.n[alone]).sum()


def gompertz_up(
    rows: Rows, S: float, late: Balance, early: "list[Balance]"
) -> float:
    """The ceiling of theorem 8 for every rising hazard of the shape ``S``
    (times the last age) and more."""
    x, n = rows.x, rows.n
    X, k = en.constant(x), late.units[0]
    rate_of = Iv(S) / float(x.max())
    small, rate = Iv(0.0), Iv(0.0)
    alone = rows.failed.copy()
    for units, weights in early:
        b = units[int(np.argmax(x[units]))]
        if not x[b] < x[k]:
            continue
        V = Iv(0.0)
        for w in weights:
            V = V + _above(w)
        alone[units[0]] = False
        small = small + en.log(V / X[k]) * float(n[units[0]])
        rate = rate + (X[k] - X[b]) * float(n[units[0]])
    share, least = _share_of(rows, late, alone)
    kappa = least / rows.watched_in[k]
    if rows.e is not None and rows.e[k] > 0:
        kappa = kappa * (1.0 - en.exp(-(rate_of * rows.watched_in[k])))
    N = Iv(n[rows.failed]).sum()
    if not (rate.lo > 0 and rate_of.lo >= (N / rate).hi):
        return np.inf
    base = small - rate * rate_of
    if np.any(alone):
        base = base - _logs(rows, share, alone)
    # a C x_k, with C = 1 / (1 - e^{-a x_k})
    v = rate_of * X[k]
    top = v / (1.0 - en.exp(-v))
    more = N * (en.log(top * N / kappa) - 1.0)
    return float((base + Iv(max(more.lo, 0.0), max(more.hi, 0.0))).hi)


def gompertz_down(
    rows: Rows, S: float, late: Balance, first: "list[Balance]"
) -> float:
    """The ceiling of theorem 9 for every falling hazard of the shape ``S``
    (times the last age) and more."""
    x, n = rows.x, rows.n
    X = en.constant(x)
    rate_of = Iv(S) / float(x.max())
    small, rate = Iv(0.0), Iv(0.0)
    alone = rows.failed.copy()
    for units, weights in first:
        V = Iv(0.0)
        for w in weights:
            V = V + _above(w)
        f = units[0]
        alone[f] = False
        small = small + en.log(V) * float(n[f])
        rate = rate + X[units[int(np.argmin(x[units]))]] * float(n[f])
    if np.all(alone == rows.failed):
        return np.inf
    share, least = _share_of(rows, late, alone)
    held = Iv(0.0)
    for i, w in zip(late.units, late.weights):
        held = held + _above(w) / X[i] * (1.0 - en.exp(-(rate_of * X[i])))
    kappa = least * held
    N = Iv(n[rows.failed & ~alone]).sum()
    if not (rate.lo > 0 and rate_of.lo >= (N / rate).hi and kappa.lo > 0):
        return np.inf
    C = 1.0 / (1.0 - en.exp(-Iv(S)))
    base = small + N * en.log(C) - rate * rate_of
    if np.any(alone):
        base = base - (en.log(X[alone] * share[alone]) * n[alone]).sum()
    return float((base + N * (en.log(rate_of * N / kappa) - 1.0)).hi)


def late_down(
    rows: Rows, S: float, late: Balance, first: "list[Balance]"
) -> float:
    """The ceiling of theorem 13, for falling hazards with late entry."""
    x, n, e = rows.x, rows.n, rows.e
    assert e is not None
    X = en.constant(x)
    rate_of = Iv(S) / float(x.max())
    best = np.inf
    # (any unit of the balance can be the theorem's j: the first to enter)
    j = min(late.units, key=lambda i: e[i])
    small, rate = Iv(0.0), Iv(0.0)
    alone = rows.failed.copy()
    for units, weights in first:
        f, least_age = units[0], units[int(np.argmin(x[units]))]
        if not x[least_age] > e[j]:
            continue
        V = Iv(0.0)
        for w in weights:
            V = V + _above(w)
        alone[f] = False
        small = small + en.log(V) * float(n[f])
        rate = rate + (X[least_age] - Iv(e[j])) * float(n[f])
    if np.all(alone == rows.failed):
        return best
    share, least = _share_of(rows, late, alone)
    way = rows.watched_in[j]
    own = _above(late.weights[late.units.index(j)])
    kappa = own / way * (1.0 - en.exp(-(rate_of * way))) * least
    N = Iv(n[rows.failed & ~alone]).sum()
    if not (rate.lo > 0 and rate_of.lo >= (N / rate).hi and kappa.lo > 0):
        return best
    base = small - rate * rate_of
    if np.any(alone):
        base = base - _logs(rows, share, alone)
    return float((base + N * (en.log(rate_of * N / kappa) - 1.0)).hi)


def far_up(
    rows: Rows, S: float, late: Balance, early: "list[Balance]"
) -> float:
    """The ceiling of theorem 3, or 12, for every shape of ``S`` and more."""
    x, n = rows.x, rows.n
    X = en.constant(x)
    k = late.units[0]
    # The failures whose hazard falls with the shape
    small, rate = Iv(0.0), Iv(0.0)
    alone = rows.failed.copy()
    for units, weights in early:
        b = units[int(np.argmax(x[units]))]
        if not x[b] < x[k]:
            continue
        f = units[0]
        A = Iv(0.0)
        for i, w in zip(units, weights):
            A = A + _above(w) / X[i]
        alone[f] = False
        small = small + en.log(A) * float(n[f])
        rate = rate + en.log(X[k] / X[b]) * float(n[f])
    share, least = _share_of(rows, late, alone)
    kappa = least / rows.watched_in[k]
    if rows.e is not None and rows.e[k] > 0:
        # 1 - (e / x)^S
        way = en.log(X[k] / float(rows.e[k]))
        kappa = kappa * (1.0 - en.exp(-(way * S)))
    N = Iv(n[rows.failed]).sum()
    if not (rate.lo > 0 and S >= max(1.0, float((N / rate).hi))):
        return np.inf
    s = Iv(S)
    base = small - rate * s
    if np.any(alone):
        base = base - _logs(rows, share, alone)
    more = N * (en.log(s * N / kappa) - 1.0)
    return float((base + Iv(max(more.lo, 0.0), max(more.hi, 0.0))).hi)


def log_likelihood(rows: Rows, s: float, t: float, beta: Array) -> Iv:
    """At a point, in ranges; nothing is known of it where a limit could be
    broken."""
    a, b, loss = rows.parts(rows.y, Iv(s))
    more = Iv(np.zeros(rows.x.size))
    for j, one in enumerate(np.atleast_1d(beta)):
        more = more + Iv(float(one)) * rows.Z[:, j]
    h, f = a * Iv(t) + more, rows.failed
    # (where the law has no second kind of limit, the first implies it)
    held = b is None or np.all((b * Iv(t) + more * Iv(rows.edge)).lo >= 0)
    if not (np.all(h.lo >= 0) and held):
        return Iv(-np.inf, np.inf)
    G = loss * Iv(t) + more * rows.watched_in
    return (en.log(h[f]) * rows.n[f]).sum() - (G * rows.n).sum()


class _Search(NamedTuple):
    """Ranges of shapes of one law to be covered, and what is known of the
    rest of its shapes."""

    rows: Rows
    grid: Array
    #: From here on the floor is tried first
    deep: float
    #: The ceiling of the shapes outside the grid
    top: float


def _weibull_ends(rows: Rows, s: float, level: float) -> "list[_Search] | str":
    by = late_balances(rows)
    if not by:
        return "the last unit is in no balance"
    early = early_balances(rows)
    if not early:
        return "no failure is in a balance"
    S = 1.25 * max(s, 1.0)
    while True:
        top = min(far_up(rows, S, one, early) for one in by)
        if top <= level:
            break
        S *= 1.1
        if S > 1e6:
            return "no ceiling for large shapes"
    if rows.e is not None and np.all(rows.e > 0):
        return _all_late(rows, s, S, top)
    small = 0.5 * min(s, 1.0)
    while True:
        p = best_at(rows, small)
        if p is not None:
            low = next_to_0(rows, 0.5 * small, _multipliers(rows, p, small))
            if low <= level:
                break
        small *= 0.5
        if small < 1e-6:
            return "no ceiling for shapes next to 0"
    edge = 0.5 * small
    # (from the fit out both ways)
    grid = np.unique(np.r_[np.geomspace(edge, S, 40), s * 0.999, s * 1.001])
    grid = np.unique(np.r_[edge, grid[(grid > edge) & (grid < S)], S])
    return [_Search(rows, grid, 1.5 * s, max(top, low))]


def _all_late(rows: Rows, s: float, S: float, top: float) -> "list[_Search]":
    """Where every unit entered late there is a limit at a shape of 0
    (theorem 14), and a law of its own up to a shape of 1."""
    near = np.r_[0.0, np.geomspace(0.01, 1.0, 12)]
    far = np.geomspace(1.0, S, 30)
    if s < 1:
        near = np.r_[near, s * 0.999, min(s * 1.001, 1.0)]
    else:
        far = np.r_[far, max(s * 0.999, 1.0), s * 1.001]
    far = np.unique(np.r_[1.0, far[(far > 1) & (far < S)], S])
    return [
        _Search(rows, far, 1.5 * max(s, 1.0), top),
        _Search(rows._replace(law=NEXT), np.unique(near), 2.0, -np.inf),
    ]


def _gompertz_ends(
    rows: Rows, s: float, level: float
) -> "list[_Search] | str":
    """``s`` below 0 for a falling hazard."""
    late = late_balances(rows)
    if not late:
        return "the last unit is in no balance"
    early, first = early_balances(rows), early_balances(rows, last=False)
    if not early:
        return "no failure is in a balance"
    down, held = gompertz_down, late
    if rows.e is not None:
        # (the balances of the failures themselves, with the first entries)
        down, held = late_down, [*late, *first[:20]]
    out = []
    for law in (RISING, FALLING):
        mine = rows._replace(law=law)
        here = s if law.rises else -s
        S = max(1.25 * here, 2.0)
        while True:
            top = min(
                (
                    gompertz_up(mine, S, one, early)
                    if law.rises
                    else down(mine, S, one, first)
                )
                for one in (late if law.rises or rows.e is None else held)
            )
            if top <= level:
                break
            S *= 1.1
            if S > 1e6:
                return "no ceiling for shapes far from 0"
        grid = np.r_[0.0, np.geomspace(min(0.05, 0.01 * S), S, 30)]
        if here > 0:
            grid = np.r_[grid, here * 0.999, here * 1.001]
        out.append(_Search(mine, np.unique(grid), 1.5 * max(here, 5.0), top))
    return out


def ceiling(
    rows: Rows, s: float, level: float, within: float = 1e-6
) -> Ceiling:
    """Whether nothing is more than ``within`` above ``level``, the
    log-likelihood of a fit with the shape ``s`` (of a Gompertz, below 0
    where its hazard falls)."""
    if not trusted():
        return Ceiling(None, _NOT_TRUSTED, None, 0)
    K = level + 0.999 * within
    ends = _weibull_ends if rows.law in (WEIBULL, NEXT) else _gompertz_ends
    if rows.law is NEXT:
        rows = rows._replace(law=WEIBULL)
    searches = ends(rows, s, level)
    if isinstance(searches, str):
        return Ceiling(None, searches, None, 0)
    looked, best = 0, -np.inf
    for one in searches:
        found = _cover(one, K, looked)
        looked = found.ranges
        if found.gap is None:
            if one.rows.law is FALLING and found.shape is not None:
                found = found._replace(shape=-found.shape)
            return found
        best = max(best, found.gap)
    gap = float(np.nextafter(best - level, np.inf))
    far = float(searches[0].grid[-1])
    return Ceiling(max(gap, 0.0), "", None, looked, far)


def _most(rows: Rows) -> int:
    """How many ranges are looked at before giving up: fewer with many units,
    where each is more work, so that all of them take less than a minute."""
    return int(RANGES / np.sqrt(1.0 + rows.x.size / 20.0))


def _cover(search: _Search, K: float, looked: int) -> Ceiling:
    """The highest ceiling of a law's shapes (as ``gap``), each at most
    ``K``, or why not."""
    rows, grid, deep, best = search
    most = _most(rows)
    S = float(grid[-1])
    waiting = [
        (a, b, _FLOOR if a > deep else 0.0)
        for a, b in zip(grid[:-1], grid[1:])
    ]
    while waiting:
        now, waiting = waiting[-_AT_ONCE:], waiting[:-_AT_ONCE]
        lo, hi, floor = (np.array([w[j] for w in now]) for j in range(3))
        looked += lo.size
        if looked > most:
            why = (
                f"the work ran out, after {most} ranges of shapes: a higher "
                "fit at another shape could not be ruled out"
            )
            return Ceiling(None, why, float(lo[0]), looked, S)
        on_h = np.ones((lo.size, rows.x.size))
        on_H = np.ones((lo.size, rows.x.size))
        known = np.zeros(lo.size, dtype=bool)
        for i in range(lo.size):
            c = 0.5 * (lo[i] + hi[i])
            p = best_at(rows, c, floor[i])
            if p is None:
                continue
            known[i] = True
            on_h[i], on_H[i] = _multipliers(rows, p, c, floor[i])
            if log_likelihood(rows, c, p[0], p[1:]).lo > K:
                return Ceiling(None, "higher", float(c), looked, S)
        tops = over_ranges(rows, lo, hi, _Set(on_h, on_H, floor))
        done = known & (tops <= K)
        best = max(best, float(np.max(tops[done], initial=-np.inf)))
        for k in np.flatnonzero(~done):
            a, b, with_floor = now[k]
            if with_floor and b - a < _NARROW * b:
                waiting.append((a, b, 0.0))
                continue
            c = 0.5 * (a + b)
            if not a < c < b or b - a < 1e-9 * b:
                return Ceiling(None, "not settled", float(c), looked, S)
            waiting += [(a, c, with_floor), (c, b, with_floor)]
    return Ceiling(best, "", None, looked, S)


#: (of a Gompertz, the one that rises stands for both)
_LAWS = {"Weibull_": WEIBULL, "Gompertz_": RISING}


def ceiling_at_0(rows: Rows) -> float:
    """The ceiling of theorem 14's limit, that of a Weibull whose shape falls
    to 0 where every unit entered late; infinite where it is not shown."""
    rows = rows._replace(law=NEXT)
    best = best_at(rows, 0.0)
    if best is None:
        return np.inf
    on_h, on_H = _multipliers(rows, best, 0.0)
    zero = np.zeros(1)
    by = _Set(on_h[None, :], on_H[None, :], zero)
    return float(over_ranges(rows, zero, zero, by)[0])


def rows_of(model: Any) -> "Rows | str":
    """The rows of an additive hazards fit, or why it is not covered."""
    if getattr(model, "kind", None) != ADDITIVE_HAZARD:
        return "this is not an additive hazards model"
    fitter = model.model
    law = _LAWS.get(family_of(fitter.dist))
    if law is None:
        return "the proof is of a Weibull or a Gompertz baseline only"
    if any(v == v for v in dict(getattr(model, "fixed", {})).values()):
        return "a parameter is held at a value (``fixed``)"
    center = getattr(model, "center", None)
    if center is not None and np.any(np.asarray(center, dtype=float)):
        return (
            "the covariates are measured from their means: fit with "
            "``center=False``"
        )
    data = getattr(model, "data", None)
    if data is None:
        return "the model was restored without its data"
    n = np.asarray(data._likelihood_counts(), dtype=float)
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    x = x[:, 0] if x.ndim == 2 else x
    # (a unit still running at 0 says nothing, and without its limit the
    # ceiling is no lower)
    kept = (n > 0) & ~((c == 1) & (x == 0))
    t = np.asarray(data.t, dtype=float)[kept]
    if not np.all(np.isin(c[kept], (0, 1))) or np.any(np.isfinite(t[:, 1])):
        return (
            "there are left-censored or interval-censored rows or windows "
            "that end (``tr``), and the proof is of failures and "
            "right-censored rows, with late entry or without"
        )
    Z = np.asarray(data.Z, dtype=float)[kept]
    if np.linalg.matrix_rank(Z) < Z.shape[1]:
        return "one covariate is made of the others"
    entry = np.maximum(t[:, 0], 0.0)
    late = entry if np.any(entry > 0) else None
    rows = Rows(x[kept], c[kept] == 0, n[kept], Z, law, late)
    if not (
        np.any(rows.failed)
        and np.all(rows.watched > 0)
        and np.all(np.isfinite(rows.x) & np.isfinite(rows.n))
        and np.any(Z)
    ):
        return "there is no failure at an age above 0, or no covariate"
    return rows


def _own_units(rows: Rows, s: float, t: float) -> "tuple[Rows, float]":
    """The law that a fit with late entry is written in, and its scale."""
    assert rows.e is not None
    if rows.law is WEIBULL and s < 1 and np.all(rows.e > 0):
        return rows._replace(law=NEXT), s * t
    if rows.law is FALLING:
        first = float(np.min(rows.e)) / float(np.max(rows.x))
        return rows, t * float(np.exp(-s * first))
    return rows, t


def check_shapes(model: Any, within: float = 1e-6) -> Ceiling:
    """The ceiling of an additive hazards fit with a Weibull or a Gompertz
    baseline, over every shape, scale and coefficient. ``within`` is in units
    of a mean weight of 1, and the gap in the model's own, as its
    ``maximum_gap``.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression.additive_hazards import (
    ...     _shape_ceiling,
    ... )
    >>> x = np.array([1.2, 2.0, 2.9, 3.1, 4.4, 5.0, 1.0, 1.7, 2.2, 6.0])
    >>> Z = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0.0])
    >>> c = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    >>> model = sp.WeibullAH.fit(x, Z[:, None], c=c)
    >>> found = _shape_ceiling.check_shapes(model)
    >>> found.gap < 1e-6
    True
    """
    rows = rows_of(model)
    if isinstance(rows, str):
        return Ceiling(None, rows, None, 0)
    one, two, *beta = (float(v) for v in np.asarray(model.params))
    if not np.all(np.isfinite([one, two, *beta])) or not two > 0:
        return Ceiling(None, "the fit has no finite parameters", None, 0)
    last = float(np.max(rows.x))
    if rows.law is WEIBULL:
        # (scale and shape; the shape is searched as it is)
        scale, signed = 1.0, two
        t = float(np.exp(two * np.log(last / one)))
    else:
        # (growth and rate at 0; the growth is searched times the last age)
        scale, signed = last, one * last
        t = two * (last if one == 0 else float(np.expm1(signed)) / one)
        rows = rows._replace(law=RISING if one >= 0 else FALLING)
    shape = abs(signed)
    if rows.e is not None:
        rows, t = _own_units(rows, shape, t)
    here = log_likelihood(rows, shape, t, np.array(beta))
    unit, short = as_weighted(1.0, model.data.n, model.data.w), 0.0
    if not np.isfinite(here.lo):
        # A fit held where a hazard is 0 can be past it by a rounding: a
        # point inside, and by how much the fit as reported is short of it
        near = best_at(rows, shape)
        if near is not None:
            here = log_likelihood(rows, shape, near[0], near[1:])
        if not np.isfinite(here.lo):
            return Ceiling(None, "the fit is outside the model", None, 0)
        # (reported with the weights as given; here they have a mean of 1)
        own = -float(model.neg_ll()) / unit
        short = max(float(here.hi) - own, 0.0) + 1e-9 * max(abs(own), 1.0)
        if not short < 0.5 * within:
            return Ceiling(None, "higher", signed / scale, 0)
    found = ceiling(rows, signed, float(here.lo), within - short)
    if found.shape is not None:
        found = found._replace(shape=found.shape / scale)
    if found.gap is None:
        return found
    gap = float((Iv(found.gap) + short).hi)
    return found._replace(gap=float((Iv(gap) * unit).hi))
