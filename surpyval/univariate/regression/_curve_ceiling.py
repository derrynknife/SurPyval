r"""A ceiling on the curve of :mod:`._every_peak`: a proof that no member of a
regression is more than a stated amount above a fit, whatever the number of its
covariates (``docs/proofs/ph_one_curve.rst``, Theorems 8 and 8a).

It is that of one sample
(:mod:`~surpyval.univariate.parametric.fitters._curve_ceiling`, with its
pieces), with a level for each row in the place of one rate. Over a strip of
the shape ``b`` take a line :math:`k(b)` for the constant and the coefficients,
close to the best. The log-likelihood along the line is bounded by its value
and slope at the middle and its largest second derivative. What a better ``k``
adds is at most :math:`\tau^2 / 2c`: with a matrix ``S`` that makes the second
derivative in ``u``, :math:`k = k(b) + S u`, about minus one, :math:`\tau` is
the most that the slope in ``u`` is on the line, and minus the second
derivative is at least ``c`` for all ``u`` no longer than :math:`\rho > \tau /
c`. Each row's is, at its own level moved by at most its :math:`|x' S| \rho`.
Strips whose ceiling is not below the fit are cut.

It is had for the laws with a hazard (a Weibull, a Gumbel) where no window
ends; and where windows end, if the covariates name as many groups as there are
coefficients, a constant among them. The ceiling is then the sum of those of
the groups, each a sample of its own with the shape in common (Theorem 6).

The ages on the law's own scale and the covariates about their middle, as
doubles, are taken for the data, and so are the levels ``x' k`` on the line.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

from surpyval.univariate.parametric.fitters import _curve_ceiling as sample
from surpyval.univariate.parametric.fitters._curve_ceiling import Side
from surpyval.univariate.parametric.fitters._one_curve import Curve
from surpyval.utils.enclosures import Iv, iv_log, trusted
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.theorems import is_read

from ._covering import _bounded, _life, _log_linear, _Terms
from ._every_peak import _Climb, _view, climb_of
from .kinds import ACCELERATED_LIFE

Array = npt.NDArray

_ULP = float(np.finfo(float).eps)
#: What an eigenvalue is taken to be off by, as a share of the largest: far
#: beyond the rounding of it and of its matrix.
_MARGIN = 1e-10
#: The strips worked out at once: as many as these numbers hold.
_NUMBERS = 20_000
#: The most strips: a proof that ends takes a few hundred.
_STRIPS = 5_000
#: What an answer rests on, with groups and without
_BY_STEPS = "proofs/ph_one_curve: Theorems 8 and 8a"
_BY_GROUP = (
    "proofs/ph_one_curve: Theorems 6 and 8a; "
    "proofs/counting_peaks: Theorems 10a, 10b and 11"
)
_HIGHER = "another member is higher"


class Proof(NamedTuple):
    """How far above a fit any member can be at most, or ``None`` and ``why``
    not; whether the fit is above everything beyond the strips, so that a best
    answer ``exists``; the ``work``, in strips times rows; the fit's own
    ``level``; the ``theorem`` that it is shown by; and where another
    member is higher, its ``params`` and ``value``."""

    gap: "float | None"
    exists: bool
    why: str
    work: int
    level: float = -np.inf
    theorem: str = ""
    params: "Array | None" = None
    value: float = -np.inf


class _Rows(NamedTuple):
    """Of each row in plain numbers: the slope and the second derivative of
    its share in its level, and the derivative of that slope in ``b``."""

    slope: Array
    bend: Array
    turn: Array


def _numbers(side: Side, c: Array, middle: "Sequence[Any]") -> _Rows:
    slope: Array = np.broadcast_to(side.exact, c.shape).copy()
    bend, turn = np.zeros(c.shape), np.zeros(c.shape)
    for j, (some, one) in enumerate(zip((side.before, side.across), middle)):
        v = np.exp(np.minimum(one.log.mid + c, 600.0))
        if j:
            low = np.maximum(v, 1e-8)
            first = np.where(v < 1e-8, 1.0 - 0.5 * v, low / np.expm1(low))
            two = np.where(v < 1e-6, -0.5 * v, first * (1.0 - v - first))
        else:
            first = two = -v
        slope += np.where(some.there, first, 0.0)
        bend += np.where(some.there, two, 0.0)
        turn += np.where(some.there, two * one.mean.mid, 0.0)
    return _Rows(slope, bend, turn)


class _Line(NamedTuple):
    """At the middle of each strip: the level of every row on the line, how it
    changes with ``b``, and each row's ``x' S``, enclosed."""

    c: Array
    turn: Array
    W: Iv


def _line(
    climb: _Climb, side: Side, b: Array, middle: "Sequence[Any]"
) -> _Line:
    X, n = climb.X, side.n
    along = climb(climb.curve, b[:, 0])
    k = np.array(
        [
            climb.best.get(float(at), np.full(X.shape[1], np.nan))
            for at in b[:, 0]
        ]
    )
    k[:, 0] += b[:, 0] * side.middle
    del along
    at = _numbers(side, k @ X.T, middle)
    H = np.einsum("mi,ij,il->mjl", -n * at.bend, X, X, optimize=True)
    rise = (n * at.turn) @ X
    turn, S = np.zeros_like(k), np.zeros_like(H)
    for m in range(len(b)):
        try:
            L = np.linalg.cholesky(H[m])
            S[m] = np.linalg.inv(L).T
            turn[m] = np.linalg.solve(H[m], rise[m])
        except np.linalg.LinAlgError:
            S[m] = np.nan
    size = np.einsum("ij,mjl->mil", np.abs(X), np.abs(S))
    off = 4 * X.shape[1] * _ULP * size
    W = np.einsum("ij,mjl->mil", X, S)
    return _Line(k @ X.T, turn @ X.T, Iv(W - off, W + off))


def _better(
    side: Side, W: Iv, slopes: Iv, z: "Callable[[Array], Sequence[Iv]]"
) -> Array:
    """What a better ``k`` can add to the line over each strip. ``slopes`` has
    those of each row in its level, over the strip, and ``z`` gives the logs of
    the hazards over the strip with each row's level moved either way by a
    number."""
    n = side.n
    by_column = Iv(np.swapaxes(W.lo, 1, 2), np.swapaxes(W.hi, 1, 2))
    each = Iv(slopes.lo[:, None, :], slopes.hi[:, None, :]) * by_column
    turned = (Iv(n) * each).sum()
    tau2 = Iv(np.maximum(np.abs(turned.lo), np.abs(turned.hi))).square().sum()
    tau = np.sqrt(tau2.hi) * (1.0 + 4 * _ULP)
    wide = np.maximum(np.abs(W.lo), np.abs(W.hi))
    reach = np.sqrt(np.sum(wide**2, axis=2)) * (1.0 + 1e-12)
    out = np.where(tau == 0, 0.0, np.inf)
    rho = np.full(len(tau), 1.0)
    middle, off = 0.5 * (W.lo + W.hi), 0.5 * (W.hi - W.lo)
    long, short = (np.sqrt(np.sum(x**2, axis=2)) for x in (wide, off))
    for _ in range(4):
        v, across = z(reach * rho[:, None])
        bend = np.where(side.before.there, sample._sizes(v).lo, 0.0)
        two = sample._eta(sample._sizes(across))[1]
        bend = bend + np.where(side.across.there, -two.hi, 0.0)
        M = np.einsum("mi,mij,mil->mjl", n * bend, middle, middle)
        good = np.all(np.isfinite(M), axis=(1, 2))
        values = np.linalg.eigvalsh(np.where(good[:, None, None], M, 0.0))
        c = values[:, 0] - _MARGIN * np.maximum(values[:, -1], 1.0)
        c = c - 2.1 * np.sum(n * bend * long * short, axis=1)
        c = np.where(good, c, 0.0)
        some = np.where(c > 0, c, 1.0)
        far = tau / some
        holds = (c > 0) & (1.001 * far <= rho)
        top = tau**2 / (2.0 * some) * (1.0 + 1e-12)
        out = np.where(holds, np.minimum(out, top), out)
        rho = np.where(c > 0, np.clip(2.0 * far, 1e-12, 1e3), 0.1 * rho)
    return out


def over_strips(climb: _Climb, side: Side, lo: Array, hi: Array) -> Array:
    """For each strip from ``lo`` to ``hi`` of ``b`` a number that the
    log-likelihood does not pass at any ``k``; infinite where none is
    shown."""
    lo, hi = (np.asarray(v, dtype=float)[:, None] for v in (lo, hi))
    mid = 0.5 * (lo + hi)
    with np.errstate(all="ignore"):
        middle, mean, varies, h = sample._strips(side, lo, mid, hi)
        c, turn, W = _line(climb, side, mid, middle)
        a = [one.log + Iv(c) for one in middle]
        value = sample._value(side, mid, c, a)
        d = Iv(turn)
        g0, g1 = (one.mean + d for one in middle[:2])
        s0, s1 = (sample._sizes(one) for one in a[:2])
        only = sample._only
        slope = side.exact * (Iv(side.ages) + d) - only(side.before, s0 * g0)
        eta = sample._eta(s1)[0]
        slope = slope + only(side.across, eta * g1)
        rates = [one + d for one in mean]
        z = [one + h * rate for one, rate in zip(a, rates)]
        sizes = [sample._sizes(one) for one in z]
        bend = sample._second(side, sizes, rates, varies)[0]
        rise = sample._highest((side.n * slope).sum(), bend.hi, h)
        # Each row's slope in its level, over the strip
        two = sample._eta(sizes[1])[1]
        drift = only(side.across, two * rates[1])
        drift = drift - only(side.before, sizes[0] * rates[0])
        slopes = side.exact + only(side.across, eta) - only(side.before, s0)
        slopes = slopes + h * drift

        def moved(far: Array) -> "Sequence[Iv]":
            by = Iv(-far, far)
            return z[0] + by, z[1] + by

        more = _better(side, W, slopes, moved)
        out = (value + Iv(rise) + Iv(np.zeros(len(rise)), more)).hi
    return np.where(np.isnan(out), np.inf, out)


def _below(climb: _Climb, side: Side, v: float) -> float:
    """A number that the log-likelihood does not pass at any ``b`` from 0 to
    ``v``: that of one sample (``_curve_ceiling._below``), with a level for
    each row, or what the failures alone say."""
    at, b = np.array([[v]]), Iv(np.zeros((1, 1)), np.full((1, 1), v))
    kinds = (side.before, side.across, side.window)
    with np.errstate(all="ignore"):
        top = [sample._known_at(one, at) for one in kinds]
        c, _, W = _line(climb, side, at, top)
        by_rate = bool(np.any(side.before.whole))
        c = c - np.log(v) * by_rate
        log_b = Iv(np.full((1, 1), -np.inf), iv_log(Iv(at)).hi)
        logs, ratios = [], []
        for some, one in zip(kinds, top):
            middle = Iv(some.top) - 0.5 * Iv(some.span)
            mean = Iv(middle.lo, np.maximum(one.mean.hi, middle.hi))
            plain = sample.choose(
                some.whole, b * Iv(some.top), iv_log(Iv(some.span)) + b * mean
            )
            ratios.append(plain)
            if by_rate:
                size = sample.choose(some.whole, plain, plain + log_b)
            else:
                size = sample.choose(some.whole, plain - log_b, plain)
            logs.append(size + Iv(c))
        sizes = [sample._sizes(one) for one in logs]
        value = sample._most_at_0(side, b, c, log_b, by_rate, sizes, ratios)
        only = sample._only
        slopes = side.exact + only(side.across, sample._eta(sizes[1])[0])
        slopes = slopes - only(side.before, sizes[0])

        def moved(far: Array) -> "Sequence[Iv]":
            by = Iv(-far, far)
            return logs[0] + by, logs[1] + by

        out = float((Iv(value) + Iv(_better(side, W, slopes, moved)[0])).hi)
        # What the failures alone say, whatever ``k`` is, which rises in b
        # (Theorem 8a (b))
        curve = climb.curve
        begins = curve.start > curve.opens
        share = -np.expm1(-v * np.where(begins, curve.before, 1.0))
        each = np.where(curve.exact, np.log(v) - 1.0 - np.log(share), 0.0)
        most = float(np.sum(curve.n * each)) + curve.density
        most_of = float(np.sum(curve.n * np.abs(each))) + abs(curve.density)
        alone = most + 1e-9 * (1.0 + most_of)
    out = np.inf if np.isnan(out) else out
    return min(out, np.inf if np.isnan(alone) else alone)


def missed_by(climb: _Climb) -> float:
    """The least, over the rules ``x' c`` for the (log) age, of the most by
    which one misses a row (``ph_one_curve``, Theorem 8a (c)), or a
    number below it; 0 where none above 0 is shown.

    The rows with a multiplier in the linear program's answer have shares,
    above 0, that take ``c`` out of the sum: those are worked out as fractions,
    and what the sum then is no rule misses by less than."""
    curve, X = climb.curve, climb.X
    begins, ends = curve.start > curve.opens, curve.end < curve.closes
    A = np.concatenate([-X[begins], X[ends]])
    up = np.concatenate([-curve.start[begins], curve.end[ends]])
    if not len(A):
        return 0.0
    with_it = np.column_stack([A, -np.ones(len(A))])
    cost = np.append(np.zeros(X.shape[1]), 1.0)
    found = linprog(cost, with_it, up, bounds=(None, None), method="highs-ds")
    if not found.success or not found.fun > 0:
        return 0.0
    some = np.flatnonzero(-found.ineqlin.marginals > 1e-12)
    shares = _that_cancel(A[some])
    if shares is None:
        return 0.0
    ages = [Fraction(v) for v in up[some].tolist()]
    least = -sum(s * v for s, v in zip(shares, ages)) / sum(shares)
    return max(float(np.nextafter(float(least), -np.inf)), 0.0)


def _that_cancel(A: Array) -> "list[Fraction] | None":
    """The numbers above 0, but for their size, with which the rows of ``A``
    add up to 0, exactly; ``None`` where there are none, or more than one
    choice."""
    rows = [[Fraction(v) for v in row] for row in A.T.tolist()]
    many, done = len(A), 0
    for j in range(many - 1):
        at = next((i for i in range(done, len(rows)) if rows[i][j]), None)
        if at is None:
            return None
        rows[done], rows[at] = rows[at], rows[done]
        lead = [v / rows[done][j] for v in rows[done]]
        rows[done] = lead
        for i, row in enumerate(rows):
            if i != done and row[j]:
                rows[i] = [v - row[j] * w for v, w in zip(row, lead)]
        done += 1
    if any(row[-1] for row in rows[done:]):
        return None
    out = [-row[-1] for row in rows[:done]] + [Fraction(1)]
    return out if all(v > 0 for v in out) else None


def _above(climb: _Climb, B: float, missed: float) -> float:
    """A number that the log-likelihood does not pass at any ``b`` from ``B``
    up (``ph_one_curve``, Theorem 8a (a)); infinite where none is
    shown. In plain numbers, with a margin far beyond their rounding."""
    curve = climb.curve
    late = np.where(curve.start > curve.opens, curve.before, np.inf)
    n, exact = curve.n, curve.exact
    # From there on the ceiling falls: for a row of the weight n that is missed
    # its slope in b, over n, is at most (1 + N / n) / b less what it misses by
    if not B * missed > 1.01 * (1.0 + float(np.sum(n[exact]) / np.min(n))):
        return np.inf
    if np.any(np.exp(min(B * missed, 700.0)) * -np.expm1(-B * late) < 2.0):
        return np.inf
    with np.errstate(all="ignore"):
        top = float(climb._ceiling(np.array([[B]]), missed)[0])
    return top + 1e-9 * (1.0 + abs(top)) if np.isfinite(top) else np.inf


class _Ceilings(NamedTuple):
    """What bounds the log-likelihood over strips of ``b``, from 0 to a ``b``
    and from a ``b`` up; the numbers that a strip takes; and whether at each
    ``b`` of a strip with a ceiling some ``k`` is the best."""

    strips: "Callable[[Array, Array], Array]"
    below: "Callable[[float], float]"
    above: "Callable[[float], float]"
    size: int
    reached: bool


def _ceilings(climb: _Climb) -> "_Ceilings | str":
    """Those of ``climb``, or why there are none."""
    curve, rows = climb.curve, len(climb.curve.n)
    if climb.normal:
        return "no ceiling is known for this law"
    if climb.by_group:
        sides = [sample.side_of(one) for one in climb.groups]

        def of_all(each: "Sequence[Any]") -> Array:
            return sum((Iv(one) for one in each), Iv(curve.density)).hi

        return _Ceilings(
            lambda lo, hi: (
                Iv(sample.over_strips(sides, lo, hi)) + curve.density
            ).hi,
            lambda v: float(of_all([sample._below(one, v) for one in sides])),
            lambda B: float(of_all([sample._above(one, B) for one in sides])),
            rows,
            all(_has_a_best_rate(one) for one in climb.groups),
        )
    if np.any(np.isfinite(curve.closes)):
        return "no ceiling is known for these windows that end"
    missed = missed_by(climb)
    if not missed > 0:
        return "a line through the ages may agree with every row"
    side = sample.side_of(curve)
    return _Ceilings(
        lambda lo, hi: over_strips(climb, side, lo, hi),
        lambda v: _below(climb, side, v),
        lambda B: _above(climb, B, missed),
        rows * climb.X.shape[1],
        # (what a better k adds is had from a ball that has the best in it)
        True,
    )


def _has_a_best_rate(curve: Curve) -> bool:
    """Whether a unit found failed by some age in a window that does not end,
    and one seen to live for some time, say that the log-likelihood falls
    without an end as the rate goes to 0 and to infinity (Theorem 8a (e))."""
    failed = curve.exact | (curve.end < curve.closes)
    failed &= np.isposinf(curve.closes)
    return bool(np.any(failed) and np.any(curve.before > 0))


def _value_at(climb: _Climb, b: float, k: Array) -> float:
    """The log-likelihood of one member, or a number just below it."""
    side = sample.side_of(climb.curve)
    at = np.array([[b]])
    c = (k @ climb.X.T + b * side.middle)[None, :]
    kinds = (side.before, side.across, side.window)
    logs = [sample._known_at(one, at).log + Iv(c) for one in kinds]
    return float(sample._value(side, at, c, logs).lo[0])


def prove(climb: _Climb, within: float = 1e-6, most: float = 3e6) -> Proof:
    """Whether no member is more than ``within`` above the fit that the climbs
    of ``climb`` begin at. ``most`` is the work that it may take."""
    if not trusted():
        return Proof(None, False, "numpy is less exact here than is needed", 0)
    if not climb.first:
        return Proof(None, False, "the fit has no place on the curve", 0)
    found = _ceilings(climb)
    if isinstance(found, str):
        return Proof(None, False, found, 0)
    rows = len(climb.curve.n)
    near, at = next(iter(climb.first.items()))
    with np.errstate(all="ignore"):
        level = _value_at(climb, near, at)
    if not np.isfinite(level):
        return Proof(None, False, "the fit's value is not known", 0)
    aim, most = level + within, min(most, _STRIPS * rows)
    work, ends, beyond = 0.0, [], -np.inf
    for bound, by, b, where in (
        (found.below, 0.1, min(0.05, near / 20), "small"),
        (found.above, 2.0, max(8.0, 2 * near), "large"),
    ):
        for _ in range(60):
            top = bound(b)
            work += rows
            if top < aim:
                break
            b *= by
        else:
            why = f"no ceiling is shown at {where} shapes"
            return Proof(None, False, why, int(work))
        ends.append(b)
        beyond = max(beyond, top)
    edges = sample._edges(ends[0], ends[1], near)
    lo, hi, top = edges[:-1], edges[1:], beyond
    many = max(_NUMBERS // found.size, 1)
    while len(lo):
        work += len(lo) * rows
        if work > most:
            return Proof(None, False, "the work ran out", int(work))
        tops = np.concatenate(
            [
                found.strips(lo[i : i + many], hi[i : i + many])
                for i in range(0, len(lo), many)
            ]
        )
        done = tops < aim
        top = max(top, float(np.max(tops[done], initial=-np.inf)))
        lo, hi = lo[~done], hi[~done]
        if len(lo):
            here = climb(climb.curve, 0.5 * (lo + hi)).value
            if np.max(here) > aim:
                return Proof(None, False, _HIGHER, int(work), level)
        if np.any(hi - lo <= 1e-12 * hi):
            return Proof(
                None, False, "a strip could not be settled", int(work)
            )
        part = np.linspace(lo, hi, 4)
        part[0], part[-1] = lo, hi
        lo, hi = part[:-1].ravel(), part[1:].ravel()
    gap = max(float(np.nextafter(top - level, np.inf)), 0.0)
    # (over the strips the curve is continuous and has a highest point)
    exists = found.reached and beyond < level - 1e-9 * (1.0 + abs(level))
    named = _BY_GROUP if climb.by_group else _BY_STEPS
    return Proof(gap, exists, "", int(work), level, named)


def ceiling_above(
    kind: str, model: Any, terms: _Terms, most: float = 3e6
) -> Proof:
    """How far any member can be above the fit ``model``, whose ``z`` is that
    of ``terms`` (:func:`prove`)."""
    with np.errstate(all="ignore"):
        try:
            made = climb_of(kind, model, terms)
            if made is None:
                why = "no ceiling is known for this law"
                return Proof(None, False, why, 0)
            climb, params_of = made
            proof = prove(climb, most=most)
            if proof.why != _HIGHER:
                return proof
            b = max(climb.value, key=climb.value.__getitem__)
            b = climb.top(b, 0.3) or b
            value = float(climb(climb.curve, [b]).value[0])
            params = params_of(climb.curve, b, 0.0)
            return proof._replace(params=params, value=value)
        except (ArithmeticError, ValueError):
            return Proof(None, False, "the ceiling could not be worked out", 0)


#: The most work, in strips times rows, that a fit does for a proof, and the
#: strips that the shortest take: up to about a second, for 200 rows at most.
#: More is for ``maximum_check()``.
_WORK_AT_FIT = 20_000
_LEAST_STRIPS = 90


def gap_at_a_fit(
    kind: str,
    fitter: Any,
    data: Any,
    params: Array,
    aliased: "list[int]",
    neg_ll: float,
) -> "float | None":
    """How far any member can be above a fit at most, where that is within
    ``PROVEN_WITHIN`` and a best answer is shown to exist, and ``None``
    elsewhere, or where it takes longer than a fit may. ``params`` are the
    ``fitter``'s, in the coordinates of ``data.Z``, ``aliased`` the numbers of
    the coefficients that the data cannot determine, and ``neg_ll`` the fit's
    own value."""
    rows = len(np.asarray(data.n))
    if rows * _LEAST_STRIPS > _WORK_AT_FIT or not is_read(_BY_STEPS):
        return None
    view = _view(kind, fitter, data, params, aliased)
    try:
        with np.errstate(all="ignore"):
            life = kind == ACCELERATED_LIFE
            terms = _life(view) if life else _log_linear(view)
    except (ArithmeticError, ValueError):
        return None
    if terms is None or _bounded(view):
        return None
    proof = ceiling_above(kind, view, terms, _WORK_AT_FIT)
    if proof.gap is None or not proof.exists or not is_read(proof.theorem):
        return None
    # (the two likelihoods are one, or nothing here is about the fit)
    if not abs(proof.level + neg_ll) < 1e-6 * (1.0 + abs(neg_ll)):
        return None
    # (the fit's own value may be the lower of the two, by the rounding)
    gap = float(proof.gap + max(proof.level + neg_ll, 0.0))
    return gap if gap <= PROVEN_WITHIN else None
