"""A row's chance under a pair-copula where a window or an interval holds
next to none of a margin.

The copula's likelihood reads each margin as probabilities. The ends of a
window that holds 1e-9 of a margin share nine of their sixteen digits, or
all of them, and the mass of two such windows, 1e-18, is nothing beside the
four numbers near 1 it is a difference of: it was 0, and the row was divided
by a floor of 1e-300. Fifteen pairs seen only because both lives ended
between two inspections had a log-likelihood of some +650 each under a
margin all but flat there.

Such a row is taken here from what each margin gives in logs: the normal
scores of its values and of the ends (exact in both tails), and the log of
the chance of the window itself. The copula's part is then the mean, over
the window, of the density or of the conditional distribution, which is a
number of ordinary size however little the window holds.

So is a row with no window whose own value lies far in a margin's tail. The
probabilities are kept 1e-10 from 0 and from 1, and a pair still running at
an age that one in 1e50 reaches counted as if one in 1e10 did.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.special import log_ndtr, ndtr

from surpyval.univariate.parametric._rate_across import pieces_across
from surpyval.univariate.parametric.parametric_fitter import log1mexp
from surpyval.univariate.regression._likelihood import log_window

from ._scores import (
    Z_CAP,
    _log_diff_ndtr,
    _log_quadrant,
    _score,
    first_given_second,
    log_pdf,
    second_given_first,
)

#: A window, or an interval, that holds less of its margin than this is
#: taken here: the mass of two of them, less than 1e-8, is a difference of
#: numbers near 1, each off by 1e-16, and keeps fewer than eight digits
SMALL = 1e-4

#: A value with less than this of its margin beyond it, or before it, is
#: taken here too (the probabilities stop at 1e-10, and next to 1 they have
#: half of their digits here). The likelihood alone does this: the fitted
#: model's own functions (``sf`` and the others) still stop there (#2429)
FAR = 1e-8

#: A window with less than this of the units still running at its start, or
#: failed by its end, has its chance from the hazard across it
_NARROW = 1e-4

#: The log of the smallest normal float, ``log_window``'s floor
_FLOOR = float(onp.log(onp.finfo(float).tiny))
_LOG_ROOT_2PI = 0.5 * float(onp.log(2.0 * onp.pi))
_NODES, _WEIGHTS = onp.polynomial.legendre.leggauss(8)
#: The mean over a window is taken over up to this many pieces, and is known
#: where halving them moves it by no more than ``_AGREE`` of itself
_MOST_PIECES = 64
_AGREE = 1e-11
#: The narrowest window, in units of the normal score's own scale there,
#: that is integrated over the whole of the scores instead
_WIDE = 4.0

#: ``name, x, rows`` to a margin's function ``name`` at the times ``x``,
#: each of the data's row that ``rows`` (an index) has for it
Margin = Callable[[str, npt.NDArray, npt.NDArray], npt.NDArray]


#: The log-likelihood given to a row whose own is not known, as its chance
#: was held at the last score: the least that a chance is read as
#: (``copula._LOG_FLOOR``), which leaves the other rows their digits
HELD = float(onp.log(1e-300))


# -- what a margin gives -------------------------------------------------
def small_parts(dim: dict) -> tuple[npt.NDArray, npt.NDArray]:
    """The rows of a prepared dimension whose interval, and whose truncation
    window, holds less than ``SMALL`` of the margin."""
    interval = (dim["c"] == 2) & (dim["uhi"] - dim["ulo"] < SMALL)
    return interval, dim["ur"] - dim["ul"] < SMALL


def with_small_windows(
    dim: dict,
    times: tuple,
    margin: Margin,
    has: Callable[[str], bool],
    start: float,
) -> dict:
    """``dim`` with the scores and log chances of the rows that have a
    small window, from ``margin``'s functions (``has`` says which there
    are) at the dimension's ``times``, ``(x, xl, xr, tl, tr)``; ``dim`` as
    it is where none has one. ``start`` is the start of the support."""
    interval, window = small_parts(dim)
    x, xl, xr, tl, tr = (onp.asarray(t, dtype=float) for t in times)
    # (a value at the start itself has no score)
    far = (dim["u"] < FAR) & (x > start) | (dim["u"] > 1.0 - FAR)
    rows = interval | window | (far & (dim["c"] != 2))
    if not rows.any():
        return dim
    ranged = rows & (dim["c"] == 2)

    def score(t: npt.NDArray, at: npt.NDArray, without: float) -> npt.NDArray:
        """The scores of ``t`` at the rows ``at``; ``without`` at one that
        is no end."""
        out = onp.full(rows.shape, onp.nan)
        out[at] = without
        at = at & onp.isfinite(t) & (t > start)
        if at.any():
            some = onp.flatnonzero(at)
            out[some] = _score(
                *(margin(name, t[some], some) for name in ("log_ff", "log_sf"))
            )
        # (an end with nothing below it, or above it)
        beyond = onp.abs(out) >= Z_CAP
        return onp.where(beyond, onp.sign(out) * onp.inf, out)

    def functions(at: npt.NDArray) -> Any:
        """The margin's functions as ``log_window`` calls them, for the
        rows ``at`` (an index)."""

        def named(name: str) -> Any:
            if not has(name):
                raise AttributeError(name)

            return lambda t, some: margin(name, t, at[some])

        return named

    def chance(
        low: npt.NDArray, high: npt.NDArray, at: npt.NDArray
    ) -> npt.NDArray:
        """The log chance of the windows ``(low, high]`` of ``at``."""
        out = onp.full(rows.shape, onp.nan)
        opens, closes = low > start, onp.isfinite(high)
        out[at & ~opens & ~closes] = 0.0
        for some, name, t in (
            (at & opens & ~closes, "log_sf", low),
            (at & ~opens & closes, "log_ff", high),
        ):
            if some.any():
                out[some] = margin(name, t[some], onp.flatnonzero(some))
        both = onp.flatnonzero(at & opens & closes)
        if both.size:
            out[both] = _chance_between(
                low[both], high[both], functions(both), start
            )
        # (``log_window``'s floor is no likelihood)
        return onp.where(out == _FLOOR, onp.nan, out)

    with onp.errstate(all="ignore"):
        found = {
            "z": score(x, rows & ~ranged, -onp.inf),
            "zlo": score(xl, ranged, -onp.inf),
            "zhi": score(xr, ranged, onp.inf),
            "lw": chance(xl, xr, ranged),
            "zl": score(tl, rows, -onp.inf),
            "zr": score(tr, rows, onp.inf),
            "lt": chance(tl, tr, rows),
        }
    # (a failure's own chance has underflowed there: its density is not
    # that of a point with nothing below it, e^(5e11))
    found["z"][onp.isneginf(found["z"]) & (dim["c"] == 0)] = onp.nan
    # (nor has one whose hazard is no float: its own log density, no float
    # either, does not outweigh the copula's at the last score)
    none = ~(onp.asarray(dim["logf"]) > onp.log(1e-300) + 1e-9)
    none &= onp.isposinf(found["z"]) & (dim["c"] == 0)
    found["z"][none] = onp.nan
    return {**dim, "small": rows, "windows": found}


def _chance_between(
    low: npt.NDArray, high: npt.NDArray, functions: Any, start: float
) -> npt.NDArray:
    """The log chance of the windows ``(low, high]``, both ends finite and
    past ``start``: ``log_window``'s, and for the narrow ones, which that
    takes from a difference with half of its digits (a likelihood off by
    1e-9, too rough to verify a maximum with), from the hazard added up
    across the window."""
    out = onp.asarray(log_window(low, high, functions, start), dtype=float)
    every = onp.arange(low.size)

    def at(name: str, t: npt.NDArray) -> npt.NDArray:
        return onp.asarray(functions(name)(t, every), dtype=float)

    lower, upper, log_sf = at("ff", low), at("ff", high), at("log_sf", low)
    # (of what is left at its start, or of what has failed at its end; far
    # down the lower tail ``F`` has no digits to say)
    narrow = onp.where(
        lower > 0.5,
        out - log_sf < onp.log(_NARROW),
        (upper - lower < _NARROW * upper) & (upper > 1e-290),
    )
    narrow &= onp.isfinite(log_sf)
    if narrow.any():
        some = onp.flatnonzero(narrow)
        pieces, gathered, valid = pieces_across(
            low[some], high[some], some, functions("hf"), start >= 0
        )
        gap = onp.bincount(pieces[0], gathered, minlength=some.size)
        gap[pieces[0][~valid]] = onp.nan
        found = log_sf[some] + onp.asarray(log1mexp(gap), dtype=float)
        out[some] = onp.where(onp.isfinite(found), found, out[some])
    return out


def from_the_start(
    margin: Any, x: Any, c: Any, xl: Any, xr: Any
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(x, c)`` with an interval that starts where the lives of ``margin``
    do (a fitted model, or the start itself) as the left-censored value that
    it is: a life of a Weibull that ended between 0 and ``xr``."""
    start = margin if isinstance(margin, float) else _start_of(margin)
    x, c = onp.asarray(x, dtype=float), onp.asarray(c, dtype=int)
    whole = (c == 2) & (onp.asarray(xl, dtype=float) <= start)
    if whole.any():
        x, c = onp.where(whole, xr, x), onp.where(whole, -1, c)
    return x, c


def with_model_windows(dim: dict, model: Any, times: tuple) -> dict:
    """:func:`with_small_windows` for a fitted univariate model."""
    names = {"ff", "hf", "log_ff", "log_sf", "log_df"}

    def log_sf(t: npt.NDArray) -> Any:
        if hasattr(model, "Hf"):
            return -onp.asarray(model.Hf(t), dtype=float)
        if hasattr(model, "sf"):
            return onp.log(model.sf(t))
        return onp.log1p(-onp.asarray(model.ff(t), dtype=float))

    def margin(name: str, t: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        if name == "log_sf":
            out = log_sf(t)
        elif name == "log_ff":
            # (by the survival function where that is the smaller)
            F = onp.asarray(model.ff(t), dtype=float)
            out = onp.where(F < 0.5, onp.log(F), log1mexp(-log_sf(t)))
        elif name == "log_df":
            out = onp.log(model.df(t))
        else:
            out = getattr(model, name)(t)
        return onp.asarray(out, dtype=float)

    return with_small_windows(
        dim, times, margin, names.__contains__, _start_of(model)
    )


def _start_of(model: Any) -> float:
    """The start of a fitted model's support, where its ``F`` is 0;
    ``-inf`` where that is not known, or some fail at 0."""
    if getattr(model, "f0", 0.0):
        return -onp.inf
    support = getattr(getattr(model, "dist", None), "support", None)
    if support is None:
        return -onp.inf
    gamma = getattr(model, "gamma", 0.0)
    start = float(support[0]) + float(gamma or 0.0)
    return -onp.inf if onp.isnan(start) else start


def rows_of_windows(dim: dict, rows: Any) -> dict:
    """The windows of the rows ``rows`` (an index) of ``dim``: the
    margin's own where it gave them, and from the probabilities elsewhere,
    which have the digits there."""
    codes = dim["c"][rows]
    u, ulo, uhi = (dim[k][rows] for k in ("u", "ulo", "uhi"))
    ul, ur = dim["ul"][rows], dim["ur"][rows]
    with onp.errstate(divide="ignore", invalid="ignore"):

        def score(p: Any) -> npt.NDArray:
            ends = onp.where(p >= 1.0, onp.inf, -onp.inf)
            inside = (p > 0.0) & (p < 1.0)
            return onp.where(inside, _score(onp.log(p), onp.log1p(-p)), ends)

        out = {
            "z": score(u),
            "zlo": score(ulo),
            "zhi": score(uhi),
            "lw": onp.log(uhi - ulo),
            "zl": score(ul),
            "zr": score(ur),
            "lt": onp.log(ur - ul),
        }
    if "windows" in dim:
        own = dim["small"][rows]
        out = {
            k: onp.where(own, dim["windows"][k][rows], v)
            for k, v in out.items()
        }
    out["c"] = codes
    return out


def dim_rows(dim: dict, rows: Any) -> dict:
    """The rows ``rows`` of a prepared dimension."""
    out = {
        k: v[rows] if isinstance(v, onp.ndarray) else v for k, v in dim.items()
    }
    if "windows" in dim:
        out["windows"] = {k: v[rows] for k, v in dim["windows"].items()}
    return out


# -- the copula's part ---------------------------------------------------
def _narrow(low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
    """The windows of scores over which the normal density, and so the mean
    under it, is taken directly."""
    with onp.errstate(invalid="ignore"):
        far = onp.maximum(onp.abs(low), onp.abs(high))
        return (high - low) * (1.0 + far) < _WIDE


def _mean_over(
    evaluate: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    low: npt.NDArray,
    high: npt.NDArray,
) -> npt.NDArray:
    """The log of the mean of ``exp(evaluate(rows, z))`` over the scores in
    each window ``(low, high]``, under the normal density; ``nan`` where the
    pieces it is taken over do not settle."""
    out = onp.full(low.shape, onp.nan)
    left = onp.arange(low.size)
    before = onp.full(low.shape, onp.nan)
    pieces = 1
    while left.size and pieces <= _MOST_PIECES:
        starts = onp.arange(pieces)[:, None]
        share = ((starts + 0.5 * (_NODES + 1.0)) / pieces).ravel()
        a, width = low[left, None], (high - low)[left, None]
        # (the density against the low end's, from the difference: the
        # square of a score of 1e5 has no digit of it)
        step = width * share
        z = a + step
        log_w = onp.log(onp.tile(_WEIGHTS, pieces)) - step * (a + 0.5 * step)
        value = evaluate(onp.repeat(left, share.size), z.ravel())
        value = onp.asarray(value, dtype=float).reshape(z.shape)
        now = _log_sum(value + log_w) - _log_sum(log_w)
        settled = onp.abs(now - before[left]) <= _AGREE
        settled |= onp.isneginf(now) & onp.isneginf(before[left])
        # (a window with no width has the one value)
        settled |= width[:, 0] == 0.0
        out[left[settled]] = now[settled]
        before[left] = now
        left = left[~settled & ~onp.isnan(now)]
        pieces *= 2
    return out


def _log_sum(logs: npt.NDArray) -> npt.NDArray:
    top = onp.max(logs, axis=1, keepdims=True)
    top = onp.where(onp.isfinite(top), top, 0.0)
    return top[:, 0] + onp.log(onp.sum(onp.exp(logs - top), axis=1))


def _given(
    family: Any, theta: Any, outer: int, low: Any, high: Any, chance: Any
) -> Callable[[npt.NDArray, npt.NDArray], npt.NDArray]:
    """``(rows, z)`` to the log chance that the other series is in its
    window, given the score ``z`` of the series ``outer``."""
    narrow = _narrow(low, high) & onp.isfinite(chance)

    def density(z: Any, y: Any) -> Any:
        pair = (z, y) if outer == 0 else (y, z)
        return log_pdf(family, *pair, theta)

    def below(z: Any, y: Any) -> Any:
        if outer == 0:
            return second_given_first(family, z, y, theta)
        return first_given_second(family, y, z, theta)

    def value(rows: npt.NDArray, z: npt.NDArray) -> npt.NDArray:
        out = onp.empty(rows.shape)
        thin = narrow[rows]
        if thin.any():
            of, at = rows[thin], z[thin]
            out[thin] = chance[of] + _mean_over(
                lambda k, y: density(at[k], y), low[of], high[of]
            )
        # (and where that does not settle, as the density changes by many
        # powers of ten in the window, from the window's two ends)
        rest = ~thin
        rest[thin] = onp.isnan(out[thin])
        if rest.any():
            of, at = rows[rest], z[rest]
            out[rest] = _log_diff_ndtr(below(at, low[of]), below(at, high[of]))
        return out

    return value


def _log_mass(
    family: Any, theta: Any, first: tuple, second: tuple
) -> npt.NDArray:
    """The log of the copula's mass over the windows ``first`` of the one
    series and ``second`` of the other, each ``(low, high, log chance)`` in
    scores."""
    out = onp.full(first[0].shape, onp.nan)
    everything = [
        onp.isneginf(low) & onp.isposinf(high)
        for low, high, _ in (first, second)
    ]
    # (a series that may have any value leaves the other's own chance)
    out = onp.where(everything[1], first[2], out)
    out = onp.where(everything[0], second[2], out)
    left = ~(everything[0] | everything[1])
    # The mean over a narrow window, of the other's chance given it
    for outer, (own, other) in enumerate(((first, second), (second, first))):
        rows = onp.flatnonzero(left & onp.isnan(out) & _narrow(own[0], own[1]))
        if rows.size:
            low, high, chance = (e[rows] for e in own)
            out[rows] = chance + _mean_over(
                _given(family, theta, outer, *(e[rows] for e in other)),
                low,
                high,
            )
    # A quadrant, from the family's own form of it in logs
    codes = [_side_of(low, high) for low, high, _ in (first, second)]
    at = [
        onp.where(code == 1, low, high)
        for code, (low, high, _) in zip(codes, (first, second))
    ]
    for a in (-1, 1):
        for b in (-1, 1):
            rows = onp.flatnonzero(
                left & onp.isnan(out) & (codes[0] == a) & (codes[1] == b)
            )
            if rows.size:
                logs = _log_quadrant(
                    family, a, b, at[0][rows], at[1][rows], theta
                )
                if logs is not None:
                    out[rows] = onp.where(onp.isfinite(logs), logs, onp.nan)
    rows = onp.flatnonzero(left & onp.isnan(out))
    if rows.size:
        out[rows] = _integrated(
            family,
            theta,
            tuple(e[rows] for e in first),
            tuple(e[rows] for e in second),
        )
    return out


def _side_of(low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
    """1 for a window open above, -1 for one open below, 2 for one closed
    on both sides."""
    code = onp.where(onp.isposinf(high), 1, 2)
    return onp.where(onp.isneginf(low), -1, code)


def _integrated(
    family: Any, theta: Any, first: tuple, second: tuple
) -> npt.NDArray:
    """:func:`_log_mass` as the integral over the first series' window."""
    from .vine import _BASE, _GRID, _quad_log, _quantiles

    low, high, _ = first
    given = _given(family, theta, 0, *second)
    # (the breaks: across the body of the normal, near the window's ends on
    # the scale of the density there, where the other series' ends are
    # likely, and as far out as those are, on either side: a Student-t has
    # a share of its mass in all four corners)
    size = low.size
    near = onp.array([0.0, 0.25, 1.0, 4.0, 16.0])
    near = onp.concatenate([-near[:0:-1], near])
    breaks = [onp.broadcast_to(_BASE, (size, _BASE.size))]
    grid = onp.broadcast_to(_GRID, (size, _GRID.size))
    for end in (low, high, *second[:2]):
        end = onp.where(onp.isfinite(end), end, 0.0)[:, None]
        for at in (end, -end):
            breaks.append(at + near / (1.0 + onp.abs(at)))
    for end in second[:2]:
        end = onp.where(onp.isfinite(end), end, 0.0)[:, None]
        reached = first_given_second(family, grid, end, theta)
        breaks.append(_quantiles(ndtr(reached)))
    return _quad_log(
        lambda rows, z: given(rows, z) - 0.5 * z**2 - _LOG_ROOT_2PI,
        low,
        high,
        onp.concatenate(breaks, axis=1),
        drops=True,
    )


def rows_loglik(
    family: Any, theta: Any, dims: tuple[dict, dict], rows: npt.NDArray
) -> npt.NDArray:
    """The log-likelihood of the rows ``rows`` (an index) of two prepared
    dimensions, each over its truncation window, from the margins' scores
    and logs; ``nan`` where that is not known, and ``HELD`` where its chance
    was held at the last score. ``theta`` is one value."""
    ends = [rows_of_windows(d, rows) for d in dims]
    with onp.errstate(all="ignore"):
        out = factor = _log_factor(family, theta, ends)
        for d, e in zip(dims, ends):
            out = out + onp.where(e["c"] == 0, d["logf"][rows], 0.0)
        if any(d["has_trunc"] for d in dims):
            out = out - _log_mass(
                family, theta, *((e["zl"], e["zr"], e["lt"]) for e in ends)
            )
    out = onp.where(onp.isposinf(factor), HELD, out)
    return onp.where(onp.isfinite(out), out, onp.nan)


def _held(
    family: Any, theta: Any, outer: int, ends: list, ranges: list, rows: Any
) -> npt.NDArray:
    """Where a range in a window, given the other's value, begins past the
    last score or ends before the first (``Z_CAP``). Its chance is held at
    ``e^(-5e11)``, where that of its window is not: read together they were
    far above 1. How likely the row is is not known: it can be an ordinary
    one, where the other series has a window as well."""
    low, high, _ = (r[rows] for r in ranges[1 - outer])
    z, own = ends[outer]["z"][rows], ends[1 - outer]

    def score(end: npt.NDArray) -> npt.NDArray:
        if outer == 0:
            return second_given_first(family, z, end, theta)
        return first_given_second(family, end, z, theta)

    held = (onp.isfinite(low) & (score(low) >= Z_CAP)) | (
        onp.isfinite(high) & (score(high) <= -Z_CAP)
    )
    windowed = onp.isfinite(own["zl"][rows]) | onp.isfinite(own["zr"][rows])
    return held & windowed


def _log_factor(family: Any, theta: Any, ends: list) -> npt.NDArray:
    """The log of the copula's factor of each row: its density where both
    values are observed, the chance of the one's range given the other's
    value, or the mass of both ranges."""
    ranges = []
    for e in ends:
        c, z = e["c"], e["z"]
        low = onp.where(c == 2, e["zlo"], onp.where(c == -1, -onp.inf, z))
        high = onp.where(c == 2, e["zhi"], onp.where(c == 1, onp.inf, z))
        chance = onp.where(
            c == 2, e["lw"], onp.where(c == 1, log_ndtr(-z), log_ndtr(z))
        )
        ranges.append((low, high, chance))
    seen = [e["c"] == 0 for e in ends]
    out = onp.full(seen[0].shape, onp.nan)
    both = seen[0] & seen[1]
    if both.any():
        out[both] = log_pdf(
            family, ends[0]["z"][both], ends[1]["z"][both], theta
        )
    for outer in (0, 1):
        one = onp.flatnonzero(seen[outer] & ~seen[1 - outer])
        if one.size:
            given = _given(
                family, theta, outer, *(r[one] for r in ranges[1 - outer])
            )
            out[one] = given(onp.arange(one.size), ends[outer]["z"][one])
            held = _held(family, theta, outer, ends, ranges, one)
            out[one[held]] = onp.inf
    neither = onp.flatnonzero(~(seen[0] | seen[1]))
    if neither.size:
        out[neither] = _log_mass(
            family, theta, *(tuple(e[neither] for e in r) for r in ranges)
        )
    return out
