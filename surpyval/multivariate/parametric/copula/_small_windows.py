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
    _unclipped,
    first_given_second,
    log_pdf,
    second_given_first,
)
from .archimedean import (
    AMHCopula,
    ClaytonCopula,
    FrankCopula,
    GumbelCopula,
    JoeCopula,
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
    # (where some never fail, F is not near 1 at a density that is no float)
    far |= (dim["c"] == 0) & ~(onp.asarray(dim["logf"]) > _LOG_LEAST)
    # (an interval of any size with an end out there: ``u`` is neither end)
    ends_far = (dim["ulo"] < FAR) & (xl > start)
    ends_far |= (dim["uhi"] > 1.0 - FAR) & onp.isfinite(xr)
    rows = interval | window | onp.where(dim["c"] == 2, ends_far, far)
    if not rows.any():
        return dim
    ranged = rows & (dim["c"] == 2)
    margin = _with_its_lower_tail(margin, has, start)

    # Every end's logs at once: the calls are most of the work
    ends = {
        "z": (x, rows & ~ranged, -onp.inf),
        "zlo": (xl, ranged, -onp.inf),
        "zhi": (xr, ranged, onp.inf),
        "zl": (tl, rows, -onp.inf),
        "zr": (tr, rows, onp.inf),
    }
    asked = {
        name: onp.flatnonzero(at & onp.isfinite(t) & (t > start))
        for name, (t, at, _) in ends.items()
    }
    sizes = onp.cumsum([some.size for some in asked.values()])
    ages = onp.concatenate([ends[name][0][asked[name]] for name in ends])
    owners = onp.concatenate(list(asked.values()))
    logs = {}
    with onp.errstate(all="ignore"):
        for name in ("log_sf", "log_ff"):
            found = margin(name, ages, owners) if ages.size else ages
            logs[name] = dict(zip(ends, onp.split(found, sizes[:-1])))

    def score(name: str) -> npt.NDArray:
        """The scores of an end, ``without`` at a row where it is none."""
        _, at, without = ends[name]
        out = onp.full(rows.shape, onp.nan)
        out[at] = without
        some = asked[name]
        if some.size:
            out[some] = _score(logs["log_ff"][name], logs["log_sf"][name])
        # (an end with nothing below it, or above it)
        beyond = onp.abs(out) >= Z_CAP
        out = onp.where(beyond, onp.sign(out) * onp.inf, out)
        if name == "z":
            # (a failure's own chance has underflowed there: its density is
            # not that of a point with nothing below it, e^(5e11))
            out[onp.isneginf(out) & (dim["c"] == 0)] = onp.nan
        return out

    def functions(at: npt.NDArray) -> Any:
        """The margin's functions as ``log_window`` calls them, for the
        rows ``at`` (an index)."""

        def named(name: str) -> Any:
            if not has(name):
                raise AttributeError(name)

            return lambda t, some: margin(name, t, at[some])

        return named

    def chance(below: str, above: str) -> npt.NDArray:
        """The log chance of the windows between the ends of the two
        names."""
        (low, at, _), (high, _, _) = ends[below], ends[above]
        out = onp.full(rows.shape, onp.nan)
        opens, closes = low > start, onp.isfinite(high)
        out[at & ~opens & ~closes] = 0.0
        for some, name, end in (
            (at & opens & ~closes, "log_sf", below),
            (at & ~opens & closes, "log_ff", above),
        ):
            if some.any():
                every = onp.full(rows.shape, onp.nan)
                every[asked[end]] = logs[name][end]
                out[some] = every[some]
        both = onp.flatnonzero(at & opens & closes)
        if both.size:
            out[both] = _chance_between(
                low[both], high[both], functions(both), start
            )
            # (both ends' chances under the smallest float)
            lost = both[~(out[both] > _FLOOR)]
            if lost.size:
                upper = margin("log_ff", high[lost], lost)
                step = upper - margin("log_ff", low[lost], lost)
                step = upper + onp.asarray(log1mexp(step), dtype=float)
                deep = onp.isfinite(step) & (upper < _FLOOR)
                out[lost[deep]] = step[deep]
        # (``log_window``'s floor is no likelihood)
        return onp.where(out == _FLOOR, onp.nan, out)

    with onp.errstate(all="ignore"):
        windows = {
            **{name: score(name) for name in ends},
            "lw": chance("zlo", "zhi"),
            "lt": chance("zl", "zr"),
        }
    logf = onp.asarray(dim["logf"], dtype=float)
    lost = onp.flatnonzero(rows & (dim["c"] == 0) & ~(logf > _LOG_LEAST))
    if lost.size and has("log_df"):
        with onp.errstate(all="ignore"):
            own = margin("log_df", x[lost], lost)
        deep = onp.isfinite(own) & (own < _LOG_LEAST)
        logf = logf.copy()
        logf[lost[deep]] = own[deep]
        # (a failure whose hazard is no float has no score either: at the
        # last one the copula's density is e^(5e11))
        none = lost[~deep & ~(own >= _LOG_LEAST)]
        windows["z"][none] = onp.nan
    dim = {**dim, "logf": logf, "small": rows, "windows": windows}
    return _past_the_scores(dim, (x, xl, xr, tl, tr), margin)


#: The log of the density a margin is given where its own is no float
#: (``copula._LOG_FLOOR``'s)
_LOG_LEAST = float(onp.log(1e-300)) + 1e-9


def _with_its_lower_tail(
    margin: Margin, has: Callable[[str], bool], start: float
) -> Margin:
    """``margin`` with the log of ``F`` where ``F`` is below the smallest
    float, from the log density, which is still known there: with ``g`` the
    log density of ``s = log(t - start)``, ``F = e^g / g' (1 + g'' / g'^2 +
    ...)``, whose first term is exact for a power law, as a Weibull's lower
    tail is, and whose next are 1e-6 for a LogNormal's."""
    if not onp.isfinite(start) or not has("log_df"):
        return margin
    h = 0.05

    def asked(name: str, t: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        out = margin(name, t, rows)
        if name != "log_ff" or not onp.size(t):
            return out
        lost = onp.flatnonzero(onp.isneginf(out) & (t > start))
        if lost.size:
            s = onp.log(t[lost] - start)
            before, here, after = (
                margin("log_df", start + onp.exp(at), rows[lost]) + at
                for at in (s - h, s, s + h)
            )
            slope = (after - before) / (2.0 * h)
            bend = (after - 2.0 * here + before) / h**2
            tail = here - onp.log(slope) + onp.log1p(bend / slope**2)
            known = onp.isfinite(tail) & (tail < _FLOOR) & (slope > 0)
            out = out.copy()
            out[lost[known]] = tail[known]
        return out

    return asked


#: The log of the share of a row that not even the logs give: its entry is
#: past its margin's last float, so that its cumulative hazard since then is
#: beyond 1e308 (or its window ends before the first)
IMPOSSIBLE = -1e200
#: The scores at which a window past the last one is put: the copula given a
#: value there is that at its end, where the two agree
AT_THE_ENDS = (38.0, 100.0)
#: One nearer to the last (``Z_CAP``), for where they do not
LAST_SCORE = 0.1 * Z_CAP


def _past_the_scores(dim: dict, times: tuple, margin: Margin) -> dict:
    """``dim`` with its rows past what a score holds (``Z_CAP``, a chance of
    ``e^(-5e11)``), where there are any: ``place`` 1 for a window that begins
    past the last score and -1 for one that ends before the first, 2 and -2
    for an interval there whose window does not, 0 elsewhere; and ``share``,
    from the margin's logs the log of the part of its window that the row
    is, or of the interval's chance. (The chance and the window were both
    taken as the least float, and the row as about 1.)"""
    x, xl, xr, tl, tr = times
    found, c, small = dim["windows"], dim["c"], dim["small"]
    above = small & onp.isposinf(found["zl"])
    below = small & onp.isneginf(found["zr"])
    gone = above | below
    place = onp.where(above, 1, onp.where(below, -1, 0))
    apart = small & (c == 2) & ~gone
    place[apart & onp.isposinf(found["zlo"])] = 2
    place[apart & onp.isneginf(found["zhi"])] = -2
    if not place.any():
        return dim
    share = onp.zeros(gone.shape)
    lt = found["lt"]
    with onp.errstate(all="ignore"):
        failed = gone & (c == 0)
        logf = onp.asarray(dim["logf"], dtype=float)
        share[failed] = (logf - lt)[failed]
        share[failed & (onp.abs(logf - _LOG_LEAST) < 1e-6)] = onp.nan
        firsts = onp.flatnonzero(below & (c == -1) & (x < tr))
        if firsts.size:
            share[firsts] = margin("log_ff", x[firsts], firsts) - lt[firsts]
        lasts = onp.flatnonzero(above & (c == 1) & (x > tl))
        if lasts.size:
            share[lasts] = margin("log_sf", x[lasts], lasts) - lt[lasts]
        part = gone & (c == 2) & ~((xl <= tl) & (xr >= tr))
        # (from the entry on, all of it is over at once)
        part &= ~(above & (xl <= tl) & (xr > tl))
        share[part] = onp.minimum((found["lw"] - lt)[part], 0.0)
        far = onp.abs(place) == 2
        share[far] = found["lw"][far]
    share = onp.where(onp.isfinite(share), share, IMPOSSIBLE)
    return {**dim, "place": place, "share": share}


def at_the_ends(dim: dict, score: float) -> dict:
    """``dim`` for a pair's likelihood, its rows past the scores
    (``_past_the_scores``) as intervals at the copula's end, from ``score``
    on: the whole of the window there, or the interval over a window that is
    not, by the chance that it has there."""
    if "place" not in dim:
        return dim
    place, found = dim["place"], dim["windows"]
    whole, far = onp.abs(place) == 1, onp.abs(place) == 2
    end = onp.where(place > 0, score, -onp.inf)
    stop = onp.where(place > 0, onp.inf, -score)
    chance = log_ndtr(-score)
    windows = {
        "z": onp.where(whole, onp.nan, found["z"]),
        "zlo": onp.where(place != 0, end, found["zlo"]),
        "zhi": onp.where(place != 0, stop, found["zhi"]),
        "lw": onp.where(place != 0, chance, found["lw"]),
        "zl": onp.where(whole, end, found["zl"]),
        "zr": onp.where(whole, stop, found["zr"]),
        "lt": onp.where(whole, chance, found["lt"]),
    }
    out = {k: v for k, v in dim.items() if k not in ("place", "share")}
    return {
        **out,
        "c": onp.where(whole, 2, dim["c"]),
        "ulo": onp.where(whole, dim["ul"], dim["ulo"]),
        "uhi": onp.where(whole, dim["ur"], dim["uhi"]),
        "windows": windows,
        "beside": onp.where(far, -chance, 0.0),
    }


def without_windows(dim: dict) -> dict:
    """``dim`` as if it had no truncation windows."""
    out = {k: v for k, v in dim.items() if k not in ("place", "share")}
    return {**out, "has_trunc": False}


def of_theta(dim: dict) -> dict:
    """``dim`` for a search over the copula's own parameters, its margin
    held: without the ``share`` of each row past the scores, which does not
    move with them. It can be -1e12 and beyond, or stand for one that is not
    known, and the other rows were lost in the digits of the sum: the search
    stayed where it began."""
    if "place" not in dim:
        return dim
    apart = (onp.abs(dim["place"]) == 1) & (dim["share"] < 0.0)
    return {**dim, "share": onp.zeros(apart.shape), "apart": apart}


def with_shares(ll: npt.NDArray, dims: list, known: Any) -> npt.NDArray:
    """The log-likelihoods ``ll`` of rows of three series or more, those with
    a series whose window is past the scores by that series' share of it
    alone, and the densities of the others: not known, and no peak."""
    for d in dims:
        if "place" not in d:
            continue
        gone = (onp.abs(d["place"]) == 1) & (d["share"] < 0.0)
        gone = d.get("apart", gone)
        if gone.any():
            own = onp.zeros(ll.shape)
            for e in dims:
                past = "place" in e and onp.abs(e["place"]) == 1
                failed = (e["c"] == 0) & ~onp.asarray(past)
                own = own + onp.where(failed, e["logf"], 0.0)
                if "place" in e:
                    own = own + onp.where(past, e["share"], 0.0)
            ll = onp.where(gone, own, ll)
            if known is not None:
                known[gone] = False
    return ll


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

    last: list = [None, None]

    def _log_df(t: npt.NDArray) -> Any:
        """The log density: the distribution's own form of it, with the
        share that fails and not at 0, where the density is no float."""
        out = onp.log(model.df(t))
        lost = ~onp.isfinite(out)
        own = getattr(getattr(model, "dist", None), "log_df", None)
        if lost.any() and own is not None:
            gamma = float(getattr(model, "gamma", 0.0) or 0.0)
            share = float(getattr(model, "lfp_p", 1.0) or 1.0)
            share -= float(getattr(model, "f0", 0.0) or 0.0)
            out[lost] = own(t[lost] - gamma, *model.params) + onp.log(share)
        return out

    def margin(name: str, t: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        if name == "log_sf":
            out = log_sf(t)
            last[:] = t, out
        elif name == "log_ff":
            # (by the survival function where that is the smaller)
            F = onp.asarray(model.ff(t), dtype=float)
            left = last[1] if last[0] is t else log_sf(t)
            out = onp.where(F < 0.5, onp.log(F), log1mexp(-left))
        elif name == "log_df":
            out = _log_df(t)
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
    if "windows" in dim and dim["small"][rows].all():
        out = {k: v[rows] for k, v in dim["windows"].items()}
        out["c"] = codes
        return out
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
    # (a window past the last score there is holds nothing)
    for low, high, _ in (first, second):
        nothing = onp.isnan(out) & onp.isinf(low) & (low == high)
        out = onp.where(nothing, -onp.inf, out)
    left = onp.isnan(out)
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
    # What the family's own forms of a quadrant in logs say of the rest
    rows = onp.flatnonzero(left & onp.isnan(out))
    if rows.size:
        out[rows] = _by_corners(
            family,
            theta,
            *(tuple(e[rows] for e in w) for w in (first, second)),
        )
    rows = onp.flatnonzero(left & onp.isnan(out))
    if rows.size:
        out[rows] = _integrated(
            family,
            theta,
            tuple(e[rows] for e in first),
            tuple(e[rows] for e in second),
        )
    return out


def _by_corners(
    family: Any, theta: Any, first: tuple, second: tuple
) -> npt.NDArray:
    """:func:`_log_mass` from the masses of quadrants: one, or for a window
    closed on both sides the difference of two (of four, for two such), in
    the corner where they are the smallest; ``nan`` where that has lost its
    digits, or the family has no form of them in logs."""
    size = first[0].size
    out, best = onp.full(size, onp.nan), onp.full(size, _KEPT_OF_FOUR)
    codes = [_side_of(low, high) for low, high, _ in (first, second)]
    known: dict = {}

    def corner(a: int, b: int, x: str, y: str) -> Any:
        """The mass beyond the ends ``x`` and ``y`` on the sides ``a`` and
        ``b``."""
        if (a, b, x, y) not in known:
            ends = first[_ENDS[x]], second[_ENDS[y]]
            logs = _log_quadrant(family, a, b, *ends, theta)
            # (the chance beyond the one end of an open window is its own)
            own = [
                onp.where(code == side, w[2], onp.nan)
                for code, side, w in zip(codes, (a, b), (first, second))
            ]
            if logs is None:
                logs = _log_corner(family, a, b, *ends, theta, *own)
            known[a, b, x, y] = logs
        return known[a, b, x, y]

    # A window's own end on each side, and the one beyond it
    near, beyond = {1: "low", -1: "high"}, {1: "high", -1: "low"}
    for a in (-1, 1):
        for b in (-1, 1):
            here = (codes[0] == a) | (codes[0] == 2)
            here &= (codes[1] == b) | (codes[1] == 2)
            if not here.any():
                continue
            top = corner(a, b, near[a], near[b])
            if top is None:
                return out
            left = onp.ones(size)
            for sign, x, y, closed in (
                (-1.0, beyond[a], near[b], codes[0] == 2),
                (-1.0, near[a], beyond[b], codes[1] == 2),
                (1.0, beyond[a], beyond[b], (codes[0] == 2) & (codes[1] == 2)),
            ):
                if (closed & here).any():
                    less = onp.exp(corner(a, b, x, y) - top)
                    left = left + onp.where(closed, sign * less, 0.0)
            single = (codes[0] != 2) & (codes[1] != 2)
            better = here & onp.isfinite(top) & (single | (left > best))
            out = onp.where(better, top + onp.log(left), out)
            best = onp.where(better, left, best)
    return out


#: A difference of quadrants is taken where it is more than this of the
#: largest of them: each is good to 1e-13
_KEPT_OF_FOUR = 1e-3
#: Where a window of scores has its ends
_ENDS = {"low": 0, "high": 1}
#: A mass that is a difference is taken where it is more than this of what it
#: is a difference of: it has eleven digits there
_KEPT = 1e-5
#: The log of a share so small that its square is nothing beside it
_BESIDE = -36.0


def _log_corner(
    family: Any,
    a: int,
    b: int,
    x: npt.NDArray,
    y: npt.NDArray,
    theta: Any,
    log_p: npt.NDArray,
    log_q: npt.NDArray,
) -> "npt.NDArray | None":
    """The log of the mass of a quadrant (as ``_log_quadrant``, which has no
    form in logs of these) from the chances ``p`` and ``q`` of its two sides
    alone, which the scores keep in full however small (``log_p`` and
    ``log_q`` are theirs where they are known otherwise): in the corners
    along a family's diagonal, and in every corner of an AMH. ``nan`` where
    the difference that some of them are has lost its digits, and ``None``
    for a family with no such form (the Student-t)."""
    base, f0, f1, _ = _unclipped(family)
    corners = _CORNERS.get(type(base))
    if corners is None:
        return None
    # (one series, or both, seen from the other end)
    a, x = (-a, -x) if f0 else (a, x)
    b, y = (-b, -y) if f1 else (b, y)
    t = float(theta[0])
    if type(base) is FrankCopula and t < 0:
        b, y, t = -b, -y, -t
    p = onp.where(onp.isnan(log_p), log_ndtr(-a * x), log_p)
    q = onp.where(onp.isnan(log_q), log_ndtr(-b * y), log_q)
    if a == b:
        out = corners[a == 1](p, q, t)
        # (a side that holds everything leaves the other's own chance)
        return onp.where(p == 0.0, q, onp.where(q == 0.0, p, out))
    if type(base) is not AMHCopula:
        return None
    # P(U < u, V > v) = u q (1 - t (1 - u)) / (1 - t (1 - u) q)
    p, q = (q, p) if a == 1 else (p, q)
    rest = (1.0 - t) + t * onp.exp(p)
    return p + q + onp.log(rest) - onp.log1p(t * onp.expm1(p) * onp.exp(q))


def _log_share(e: Any, t: float, power: Any) -> Any:
    """``log(1 - e^power)``, where ``power`` is ``- t e^e`` but for a share
    that is next to nothing where ``e^e`` is."""
    first = e + onp.log(t)
    return onp.where(first < _BESIDE, first, onp.log(-onp.expm1(power)))


def _log_one_less(p: Any) -> Any:
    """``log(1 - e^p)``."""
    return onp.asarray(log1mexp(-p), dtype=float)


def _log_left(one: Any, two: Any, both: Any) -> Any:
    """``log(1 - both)``, ``both = (1 - e^one) (1 - e^two)``: where next to
    nothing is left of 1, from the sum that this is."""
    left = onp.logaddexp(one, two + _log_one_less(one))
    return onp.where(both < 0.5, onp.log1p(-both), left)


def _amh_low(p: Any, q: Any, t: float) -> Any:
    u, v = onp.exp(p), onp.exp(q)
    return p + q - onp.log((1.0 - t) + t * (u - v * onp.expm1(p)))


def _amh_high(p: Any, q: Any, t: float) -> Any:
    u, v = onp.exp(p), onp.exp(q)
    return p + q + onp.log((1.0 + t) - t * (u + v)) - onp.log1p(-t * u * v)


def _clayton_low(p: Any, q: Any, t: float) -> Any:
    if t < 1e-12:
        return p + q
    more, less = -t * onp.minimum(p, q), -t * onp.maximum(p, q)
    # (e^more + e^less - 1, over e^more)
    rest = onp.log1p(onp.exp(less - more) * -onp.expm1(-less))
    return -(more + rest) / t


def _clayton_high(p: Any, q: Any, t: float) -> Any:
    """``u q + (1 - u) (1 - q) ((1 - s_u s_q)^(-1/t) - 1)``, ``s = 1 - (1 -
    u)^t``: a sum, with nothing lost, for ``u = e^p`` and ``q`` alike."""
    if t < 1e-12:
        return p + q
    ones = [_log_one_less(e) for e in (p, q)]
    both = _log_share(p, t, t * ones[0]) + _log_share(q, t, t * ones[1])
    gone = _log_left(t * ones[0], t * ones[1], onp.exp(both))
    more = onp.where(
        both < _BESIDE, both - onp.log(t), onp.log(onp.expm1(-gone / t))
    )
    return onp.logaddexp(p + q, ones[0] + ones[1] + more)


def _gumbel_low(p: Any, q: Any, t: float) -> Any:
    more, less = -onp.minimum(p, q), -onp.maximum(p, q)
    return -more * onp.exp(onp.log1p((less / more) ** t) / t)


def _joe_low(p: Any, q: Any, t: float) -> Any:
    one, two = t * _log_one_less(p), t * _log_one_less(q)
    both = _log_share(p, t, one) + _log_share(q, t, two)
    gone = _log_left(one, two, onp.exp(both))
    return onp.where(
        both < _BESIDE, both - onp.log(t), onp.log(-onp.expm1(gone / t))
    )


def _frank_low(p: Any, q: Any, t: float) -> Any:
    if t < 1e-12:
        return p + q
    u, v = onp.exp(p), onp.exp(q)
    whole = -onp.expm1(-t)
    both = _log_share(p, t, -t * u) + _log_share(q, t, -t * v)
    both = both - onp.log(whole)
    # (what is left of 1, a sum, where next to nothing is)
    left = -onp.exp(-t * u) * onp.expm1(t * onp.expm1(p))
    left = (left - onp.exp(-t * v) * onp.expm1(-t * u)) / whole
    gone = onp.exp(both)
    gone = onp.where(gone < 0.5, onp.log1p(-gone), onp.log(left))
    out = onp.where(both < _BESIDE, both, onp.log(-gone))
    return out - onp.log(t)


def _above(beyond: Callable[[Any, Any, float], Any]) -> Callable:
    """The corner above of a family: ``e^p + e^q`` less one less the copula
    ``C`` at ``1 - e^p`` and ``1 - e^q``. ``beyond(p, q, t)``, ``p`` the
    larger, is how far ``1 - C`` goes beyond ``e^p``, over ``e^q``."""

    def corner(p: Any, q: Any, t: float) -> Any:
        more, less = onp.maximum(p, q), onp.minimum(p, q)
        left = 1.0 - beyond(more, less, t)
        return onp.where(left > _KEPT, less + onp.log(left), onp.nan)

    return corner


def _gumbel_beyond(p: Any, q: Any, t: float) -> Any:
    one = -_log_one_less(p)
    logs = [
        onp.where(e < _BESIDE, e, onp.log(-_log_one_less(e))) for e in (p, q)
    ]
    ratio = logs[1] - logs[0]
    further = onp.expm1(onp.log1p(onp.exp(t * ratio)) / t)
    near = onp.where(
        p < _BESIDE,
        further * onp.exp(p - q),
        -onp.exp(-one - q) * onp.expm1(-one * further),
    )
    # (``e^q`` next to nothing beside ``e^p``: the first term of it)
    far = onp.exp((t - 1.0) * ratio - one) / t
    return onp.where(q - p > _BESIDE, near, far)


def _joe_beyond(p: Any, q: Any, t: float) -> Any:
    rest = -onp.expm1(t * p)
    near = onp.expm1(onp.log1p(onp.exp(t * (q - p)) * rest) / t)
    far = onp.exp((t - 1.0) * (q - p)) * rest / t
    return onp.where(q - p > _BESIDE, near * onp.exp(p - q), far)


#: The corners below and above, by the class of the family
_CORNERS: dict[type, tuple[Callable, Callable]] = {
    AMHCopula: (_amh_low, _amh_high),
    ClaytonCopula: (_clayton_low, _clayton_high),
    GumbelCopula: (_gumbel_low, _above(_gumbel_beyond)),
    JoeCopula: (_joe_low, _above(_joe_beyond)),
    # (the same from either end)
    FrankCopula: (_frank_low, _frank_low),
}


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
