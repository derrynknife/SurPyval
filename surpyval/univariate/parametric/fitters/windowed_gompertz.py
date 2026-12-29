r"""Proof that a Gompertz fit to units seen through windows is the maximum of
its likelihood (:mod:`~.windowed_proof` has the method).

The hazard is :math:`h e^{a y}`. With ``a`` above 0 that is a Gumbel's, and a
life of at least 0 is a window that begins there: the Gompertz *is* a Gumbel
whose windows all begin at 0 or later. So that half of the parameters is
:func:`.windowed_proof.below_everywhere`, on those windows. (With ``a`` at 0,
an Exponential, the Gumbel is at a limit of its own.)

What is left is ``a`` from minus infinity to 0. As every window has a start
the likelihood is smooth in ``(h, a)`` on all of ``h >= 0``, through ``a = 0``,
and boxes are bounded as in the upper tail there (``_tail_by_rate``):
``psi(y) = log h + a y - h (e^(a y) - 1) / a``, with the most that ``y^k
e^(a y)`` is over a row for ``a <= 0``. The
ages are scaled to lie from 0 to 1. Beyond the boxes, with ``D`` the distance
of a failure or a range from the start of its window, above 0:

- ``a <= -A``. The log density falls at a rate of ``|a|`` or more, and what is
  left of the hazard after a distance ``D`` is ``1 / (e^(|a| D) - 1)`` of what
  came before. So a failure has at most ``log |a| - log(e^(|a| D) - 1)``, and
  a range that ends, or whose window does, ``-|a| D``. Both fall with ``|a|``.
  (A unit still running in a window without an end has at most 0: the units
  that never fail.)
- ``h >= H``, ``a`` from ``-A`` to 0. The hazard at the failure is at least
  ``k = h e^(-A y)`` and was no less before it. So a failure has at most ``log
  k - log(e^(k D) - 1)`` and any range ``-k D``, which fall with ``k``.

So a limit of the likelihood is one of the Gumbel's, or is at ``h = 0``, or
one in which each unit fails at its entry or never, as ``a`` falls to minus
infinity (:func:`limit_of`). A fit above those shows that there is a maximum.
That there are no others is Theorem 16 of ``docs/proofs/truncated.rst``. Not
proven: data with a failure at the very start of its window. And where the
last of those limits is there, no ceiling above ends, so that a fit is not
shown to be the best.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

from surpyval.univariate.parametric._maximum_exists import LimitLaw

from ._truncated_maximum import (
    FAR_FOR_A_PROOF,
    Limit,
    Rows,
    _power_law,
    _scaled,
)
from ._truncated_maximum import _shares as _split
from ._truncated_maximum import limits_of, rows_of, settled, truncated_rows
from ._windowed_laws import _AT, _WEIGHT, SMALLEST, Array, Units, log1mexp
from .windowed_proof import (
    _BEATEN,
    _NO_LIMIT,
    _ROUNDING,
    WITHIN,
    NotBelow,
    Verdict,
    _Bounds,
    _Cover,
    _doubling,
    _Problem,
    _put_together,
    _touching,
    _units,
    below_everywhere,
)


def rows_from_0(data: Any) -> Rows:
    """The rows of ``data`` with every window begun at 0 or later."""
    rows = rows_of(data, (-np.inf, np.inf))
    tl = np.maximum(rows.tl, 0.0)
    start = np.maximum(rows.start, tl)
    says = rows.exact | (start > tl) | (rows.end < rows.tr)
    return rows._replace(start=start, tl=tl).where(says)


def _hazard_over(
    h: Array, a: Array, start: Array, length: Array
) -> "tuple[Array, Array]":
    """The cumulative hazard from ``start`` over ``length``, and its slope in
    ``a``; infinite, and 0, over a length without an end."""
    ended = np.isfinite(length)
    t = np.where(ended, length, 0.0)
    d = a * t
    near = np.abs(d) < 4.0
    with np.errstate(all="ignore"):
        first = np.exp(a * start)
        per = np.where(d == 0, 1.0, np.expm1(d) / np.where(d == 0, 1.0, d))
        whole = h * first * t * per
        # the integral of y e^(a y): in full far out, else by quadrature
        far = start * per * t + (t * np.exp(d) - per * t) / a
        at = t[..., None] * _AT
        some = np.exp(a[..., None] * at) * (start[..., None] + at)
        sloped = np.where(near, t * (some @ _WEIGHT), far)
    return (
        np.where(ended, whole, np.inf),
        np.where(ended, h * first * sloped, 0.0),
    )


def _shares(
    u: Units, h: Array, a: Array
) -> "tuple[Array, Array, Array, Array, Array]":
    """The log of each row's share, its slopes in ``h`` and ``a``, and what
    the value and ``h`` times its slope can be off by, in last digits."""
    size = np.broadcast_shapes(h.shape, u.p.shape)
    h_, a_ = (np.broadcast_to(v, size) for v in (h, a))

    def over(start: Array, length: Array) -> "tuple[Array, Array]":
        s, t = (np.broadcast_to(v, size) for v in (start, length))
        return _hazard_over(h_, a_, s, t)

    late, late_a = over(u.l, u.late)
    whole, whole_a = over(u.l, u.window)
    range_, range_a = over(u.p, np.where(u.exact, np.inf, u.across))
    ended = np.isfinite(whole)
    part = ~u.exact & np.isfinite(range_)
    with np.errstate(all="ignore"):
        value = -late - np.where(ended, log1mexp(whole), 0.0)
        value = value + np.where(part, log1mexp(range_), 0.0)
        value = value + np.where(u.exact, np.log(h) + a * u.p, 0.0)
        # (of log(1 - e^-w), times w)
        by_w = np.where(ended, whole / np.expm1(np.minimum(whole, 700.0)), 0)
        by_r = np.where(part, range_ / np.expm1(np.minimum(range_, 700.0)), 0)
        in_h = (-late + by_r - by_w + u.exact) / h
        in_a = -late_a + np.where(part, by_r / range_ * range_a, 0.0)
        in_a = in_a - np.where(ended, by_w / whole * whole_a, 0.0)
        in_a = in_a + np.where(u.exact, u.p, 0.0)
        # (each hazard is a product, right to its own last digits)
        digits = 4.0 + np.abs(value) + late
    return value, in_h, in_a, digits, 4.0 + late + digits


def _box_bounds(p: _Problem, boxes: Array) -> _Bounds:
    """Boxes of ``(h, a)`` with ``a`` at or below 0."""
    u = p.units
    h1, h2, a1, a2 = (boxes[:, k, None] for k in range(4))
    h, a = (h1 + h2) / 2.0, (a1 + a2) / 2.0
    half = (h2 - h1) / 2.0, (a2 - a1) / 2.0
    value, in_h, in_a, off, off_slope = _shares(u, h, a)
    running, to_end = p.running, np.isfinite(u.r)
    y = np.where(to_end, u.r, np.where(running, u.p, u.q))

    def most(k: float) -> Array:
        """The most of ``y^k e^(a y)`` over the row, ``y`` from 0 to 1."""
        at = np.where(a2 < 0, k / np.where(a2 < 0, -a2, 1.0), np.inf)
        at = np.clip(at, u.l, y)
        return at**k * np.exp(a2 * at)

    first, second, third = most(0.0), most(1.0), most(2.0)
    slope = np.maximum(1.0, h2 * second)
    across = np.where(u.exact | running, 0.0, u.across)
    late = np.where(running, u.late, 0.0)
    reach = np.where(to_end, u.window, np.where(running, 0.0, y - u.l))
    held = np.where(to_end, h2, 0.0)

    def cost(dh: Array, da: Array) -> Array:
        f = (across * (da * slope + first * dh)) ** 2 / 4.0
        bent = 2.0 * second * da * dh + held * third * da**2
        return np.where(
            running, 2.0 * late * second * dh * da, f + reach * bent
        )

    values = value, in_h, in_a, off, off_slope / h, off_slope
    return _put_together(p, None, values, cost, half)


def _beyond(u: Units, k: "float | Array", apart: Array) -> float:
    """A ceiling where the density falls at ``k`` or more: at most ``log k -
    log(e^(k D) - 1)`` a failure and ``-k D`` a range, ``apart`` marking
    those; infinite where a failure is at the start of its window."""
    if (u.exact & (u.late == 0)).any():
        return np.inf
    lost = k * u.late
    failed = np.log(k) - lost - log1mexp(np.where(u.exact, lost, 1.0))
    row = np.where(u.exact, failed, np.where(apart, -lost, 0.0))
    return float(row @ u.n + _ROUNDING * ((1.0 + np.abs(row)) @ u.n))


def below_where_it_falls(p: _Problem, below: float, budget: int) -> None:
    """Show that the log-likelihood is under ``below`` at every Gompertz whose
    hazard falls or is constant, or raise :class:`NotBelow` (whose ``at`` is
    ``(h, a)``)."""
    u = p.units
    A = 4.0
    ends = np.isfinite(u.q) | np.isfinite(u.r)
    while not _beyond(u, A, ends & (u.late > 0)) < below:
        A *= 2.0
        if A > 1e5:
            raise NotBelow("a hazard that falls ever faster")
    H = 4.0
    ages = np.where(np.isfinite(u.p), u.p, 0.0)
    while not _beyond(u, H * np.exp(-A * ages), u.late > 0) < below:
        H *= 2.0
        if H > 1e12:
            raise NotBelow("an ever larger hazard")
    cover = _Cover(p, below, budget, False)
    rates = _doubling(0.0, H, 2.0**-6)
    slopes = _doubling(0.0, A, 0.5)
    cover.run(
        [
            (x, y, -t, -s)
            for x, y in zip(rates[:-1], rates[1:])
            for s, t in zip(slopes[:-1], slopes[1:])
        ],
        lambda t: _box_bounds(p, t),
        lambda t: np.zeros(len(t), bool),
        lambda h, a: (h, a),
    )


def _never_failing(rows: Rows) -> Limit:
    """The best of the densities that fall as ``e^(a y)`` in windows that all
    end, 0 where there are none."""
    if not len(rows.n):
        return Limit(0.0, "power", 1)
    scaled = _scaled(rows, False, FAR_FOR_A_PROOF)
    if not scaled.wide > 0:
        return Limit(np.inf, "power", 1)
    value, at, short = _power_law(scaled.rows, scaled.spans, 1)
    return Limit(value + scaled.density, "power", 1, at, short)


def _at_entry(rows: Rows) -> Limit:
    """The limit as ``a`` falls to minus infinity: of the units in windows
    without an end, those that entered before some age fail as they enter and
    the later ones never fail, and those that entered at that age are split
    between the two. In a window with an end every failure is at its start.

    It rules out a row that starts inside its window, but for a unit still
    running in one without an end, and it rules out all where such a unit
    entered before one that was found failed in a window without an end."""
    inside, endless = rows.start > rows.tl, np.isinf(rows.tr)
    runs = endless & inside & np.isinf(rows.end)
    fails = endless & ~inside
    first = float(np.min(rows.tl[runs], initial=np.inf))
    last = float(np.max(rows.tl[fails], initial=-np.inf))
    if (inside & ~runs).any() or last > first:
        return Limit(-np.inf)
    if last < first:
        return Limit(0.0, "at entry")
    before = float(np.sum(rows.n[fails & (rows.tl == last)]))
    after = float(np.sum(rows.n[runs & (rows.tl == first)]))
    share = before / (before + after)
    return Limit(_split(before, after), "at entry", 0, share)


def limit_of(rows: Rows) -> Limit:
    """The highest log-likelihood that a Gompertz can end at as its
    parameters run off, on ``rows`` from 0.

    Of the limits of the Gumbel a density that falls exponentially is none
    here, but an Exponential's. It is one again where every window ends, but
    for those of units that still run in one without an end: as ``h`` falls
    to 0 with ``a`` below 0 nearly every unit never fails, so those are
    certain, and the failures in the other windows fall as ``e^(a y)``. The
    last is :func:`_at_entry`."""
    limits = [
        limit
        for limit in limits_of(rows, False)
        if not (limit.kind == "power" and limit.side > 0)
    ]
    endless = np.isinf(rows.tr)
    if np.isinf(rows.end[endless]).all():
        limits.append(_never_failing(rows.where(~endless)))
    limits.append(_at_entry(rows))
    best = max(limits, key=lambda limit: limit.log_likelihood)
    digits = 1e-14 * float(np.sum(rows.n))
    return best._replace(rounding=max(best.rounding, digits))


#: The limits in words, by kind and the side a density falls to
_IN_WORDS = {
    "one age": "failures that all gather at one age",
    "flat": "a law whose failures are equally likely at every age inside a "
    "window",
    "falls": "a density that falls exponentially with the age inside the "
    "windows, where nearly no unit ever fails",
    "rises": "a density that rises exponentially with the age inside the "
    "windows, where next to none have failed",
    "at entry": "a law under which each unit fails at its entry or never",
}


def limit_to_beat(dist: Any, data: Any) -> "LimitLaw | None":
    """The law that a Gompertz fitted to truncated ``data`` has to be more
    likely than to be a maximum (``_truncated_maximum.limit_to_beat``);
    ``None`` where the rows rule them all out, where not all of them are
    known, and for data without windows."""
    if truncated_rows(dist, data) is None:
        return None
    rows = rows_from_0(data)
    if not len(rows.n) or (rows.exact & (rows.start == rows.tl)).any():
        return None
    with np.errstate(all="ignore"):
        limit = limit_of(rows)
    if limit.log_likelihood == -np.inf:
        return None
    kind = limit.kind
    if kind == "power":
        kind = "falls" if limit.side > 0 else "rises"
    return LimitLaw(
        limit.log_likelihood + limit.rounding,
        _IN_WORDS[kind],
        "the data do not tell the Gompertz from that law, seen through "
        "their windows: it needs a unit without a tr that failed at a known "
        "time, or between two known ones",
    )


def gompertz_has_maximum(
    data: Any, params: "npt.ArrayLike | None" = None
) -> "tuple[bool | None, str]":
    """Whether the likelihood of a Gompertz has a maximum on ``data``, and
    why: where its rows rule every limit out, or a fit ``params`` is above
    them; or a limit explains every row, which no Gompertz does; ``None``
    elsewhere."""
    rows = rows_from_0(data)
    if (rows.exact & (rows.start == rows.tl)).any():
        return None, "a failure at the start of its own window"
    with np.errstate(all="ignore"):
        limit = limit_of(rows)
        if limit.log_likelihood == -np.inf:
            return True, _NO_LIMIT
        if _at_entry(rows).log_likelihood == 0.0:
            return False, (
                "a hazard that falls ever faster from each unit's entry on "
                "explains every row"
            )
        if params is None or not above_its_limits(data, params):
            return None, ""
    return True, _BEATEN


def on_its_way(dist: Any, data: Any, params: npt.ArrayLike) -> bool:
    """Whether a fit of a Gompertz with a falling hazard is no peak but a
    search that stopped on its way to :func:`_at_entry`: the best likelihood
    at a shape rises from there on, step by step, as the shape falls."""
    shape, rate = (float(v) for v in np.asarray(params, dtype=float))
    if not (shape < 0 and rate > 0):
        return False

    def lost(q: float, at: float) -> float:
        value = float(dist._neg_ll_func(data, at, np.exp(q), 0.0, 0.0, 1.0))
        return value if np.isfinite(value) else np.inf

    with np.errstate(all="ignore"):
        last = lost(np.log(rate), shape)
        for more in (1.02, 1.1, 1.25, 1.5):
            # (the hazard at the start grows about as the shape falls)
            low, high = np.log(rate) - 1.0, np.log(rate) + 3.0 + 12 * more
            found = minimize_scalar(
                lost,
                bounds=(low, high),
                args=(shape * more,),
                method="bounded",
            )
            if not found.fun < last:
                return False
            last = float(found.fun)
    return True


def level_with_a_limit(
    dist: Any, data: Any, params: npt.ArrayLike, neg_ll: float
) -> bool:
    """Whether a fit of a Gompertz is only as likely as a law that the family
    tends to: a search that ran towards it and stopped, not a peak. Next to a
    limit the likelihood has lost digits, and can read a little above it, so
    a fit is held to be above only where :func:`above_its_limits` shows it."""
    limit = limit_to_beat(dist, data)
    if limit is None:
        return False
    best = limit.log_likelihood
    level = abs(-neg_ll - best) <= 1e-5 * max(1.0, abs(best))
    return level and not above_its_limits(data, params)


def above_its_limits(data: Any, params: npt.ArrayLike) -> bool:
    """Whether a Gompertz with ``params``, ``(shape, rate)``, is more likely
    on ``data`` than every law that the family tends to."""
    rows = rows_from_0(data)
    with np.errstate(all="ignore"):
        if not len(rows.n) or settled(rows) is False:
            return False
        found = _member(rows, params)
        return found is not None and found.above


class _Member(NamedTuple):
    """A Gompertz on scaled rows: them, its ``(h, a)``, its log-likelihood
    there, no higher than it is, and whether that is above every limit."""

    units: Units
    first: float
    wide: float
    h: float
    a: float
    value: float
    above: bool


def _member(rows: Rows, params: npt.ArrayLike) -> "_Member | None":
    """The Gompertz with ``params`` on ``rows`` from 0; ``None`` where there
    is none, or nothing to scale by."""
    shape, rate = (float(v) for v in np.asarray(params, dtype=float))
    scaled = _scaled(rows, False, FAR_FOR_A_PROOF)
    if not (np.isfinite(shape) and 0 < rate < np.inf and scaled.wide > 0):
        return None
    units, wide = _units(scaled), scaled.wide
    if units is None:
        return None
    first = scaled.middle - wide / 2.0
    h, a = rate * float(np.exp(shape * first)) * wide, shape * wide
    if not 0 < h < np.inf:
        return None
    found = _shares(units, np.array([[h]]), np.array([[a]]))
    value = float(found[0][0] @ units.n)
    value -= _ROUNDING * float(found[3][0] @ units.n)
    if (rows.exact & (rows.start == rows.tl)).any():
        # (what the limits are is not proven there)
        return _Member(units, first, wide, h, a, value, False)
    limit = limit_of(rows)
    limit = limit._replace(
        log_likelihood=limit.log_likelihood - scaled.density
    )
    return _Member(units, first, wide, h, a, value, limit.beaten_by(value))


def check_gompertz(
    data: Any, params: npt.ArrayLike, budget: int = 200_000
) -> Verdict:
    """Whether ``params``, ``(shape, rate)``, maximise the likelihood of a
    Gompertz on ``data`` (a ``SurpyvalData``), over every value there is.

    Examples
    --------
    >>> from surpyval import Gompertz, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.windowed_gompertz import (
    ...     check_gompertz,
    ... )
    >>> data = SurpyvalData(
    ...     [2.0, 3.5, 4.0, 6.0, 7.5], tl=[0, 1, 1, 2, 0], tr=[9, 9, 8, 12, 9]
    ... )
    >>> model = Gompertz.fit(data)
    >>> check_gompertz(data, model.params).gap
    5e-07
    """
    rows = rows_from_0(data)
    if not len(rows.n) or settled(rows) is False:
        return Verdict(None, None, "no maximum")
    with np.errstate(all="ignore"):
        member = _member(rows, params)
        if member is None:
            return Verdict(None, None, "no member")
        if not member.above:
            return Verdict(None, None, "no higher than a limit")
        units, first, wide, h, a, value, _ = member
        below = value + WITHIN
        try:
            below_where_it_falls(_Problem(SMALLEST, units, 0.0), below, budget)
        except NotBelow as short:
            if short.at is None:
                return Verdict(None, None, short.why)
            h, a = short.at
            return Verdict(None, _params(h, a, first, wide), short.why)
        try:
            mode = -float(np.log(h / a)) / a if a > 0 else 0.5
            below_everywhere(
                SMALLEST, units, below, mode, _touching(units), budget
            )
        except NotBelow as short:
            if short.at is None:
                return Verdict(None, None, short.why)
            a, b = short.at
            return Verdict(
                None, _params(a * np.exp(b), a, first, wide), short.why
            )
    return Verdict(WITHIN, None, "")


def _params(h: float, a: float, first: float, wide: float) -> npt.NDArray:
    shape = a / wide
    return np.array([shape, h / wide * np.exp(-shape * first)])
