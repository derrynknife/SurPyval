"""Rows taken given their windows, where a window has next to no chance.

The likelihood of a unit in a window is its row over the window, and both hold
the same number: the survival to its entry, or the chance to fail by its
window's end. The log of that is huge where the hazard is steep, and it
cancels: a unit found failed long after the others has a chance of 1. But all
rows are added first and the windows are taken off after them, and beside a
number of 1e17 the other rows are less than its last place. A Gumbel's
log-likelihood of -13.26 was reported as 0 (#2367), and so was that of a
GumbelLEV with a window that ends long before the others failed (#2388).

So where the windows add up to a huge number (:data:`HUGE`), each row whose
window has a log chance below :data:`STEEP` is taken as what the unit did given
that window: alive at its entry, or failed by the window's end. The common
number is then never formed. Everything else is added as it was, to the last
bit.
"""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt
from autograd import elementwise_grad
from autograd.tracer import getval, isbox

import surpyval.utils.boxed_numpy as np
from surpyval.utils.share_window import FEW_DIGITS

#: The size of the sum of the windows' logs from which their rows are looked
#: at: at 1e5 a last place is 1e-11
HUGE = 1e5
#: The log chance below which a window's rows are taken given it
STEEP = -1e4

#: The size of the log chance to have failed above which the rate of it is
#: its slope: the difference of two logs has lost its digits
LOST = 1e6

#: How a window's rows are taken: as they were, from the survival to its
#: start, or from the chance to have failed by its end
AS_IT_WAS, ALIVE, FAILED = 0, 1, 2

#: A function of ages and of the places of their windows
AtRows = Callable[[Any, npt.NDArray], Any]
#: A part of a sum over rows: which they are, and a value for each
Part = tuple[npt.NDArray, Any]


class Life(NamedTuple):
    """The functions of a life, each called with ages and the places of
    their windows."""

    log_df: AtRows
    log_sf: AtRows
    log_ff: AtRows
    hf: AtRows
    #: The same at parameters without autograd's boxes, where there are any
    plain: Any = None


class Ages(NamedTuple):
    """What is known of each row: it lived to ``opens`` (for an exact
    failure, that is its age) and failed by ``closes``, in the window from
    ``entry`` to ``end``."""

    opens: npt.NDArray
    closes: npt.NDArray
    entry: npt.NDArray
    end: npt.NDArray


def _plain(value: Any) -> Any:
    """``value`` without autograd's boxes."""
    while isbox(value):
        value = getval(value)
    return value


def is_huge(windows: Any) -> bool:
    """Whether the sum of the ``windows``' logs is so large that rows
    beside it lose digits, or is no number at all."""
    return not abs(float(_plain(windows))) <= HUGE


def is_steep(log_chance: npt.ArrayLike) -> npt.NDArray:
    """Whether each log chance is next to none."""
    return onp.asarray(_plain(log_chance), dtype=float) < STEEP


def _slope(log: Callable[[Any], Any], ages: npt.NDArray) -> Any:
    """The slope of ``log`` in each of the ``ages``; nan for one that
    autograd cannot differentiate in them."""
    try:
        return elementwise_grad(log)(ages)
    except (NotImplementedError, TypeError, ValueError):
        return onp.full(len(ages), onp.nan)


def ways_of(
    entry: npt.NDArray,
    end: npt.NDArray,
    log_sf: Callable[[npt.NDArray, npt.NDArray], Any],
    log_ff: Callable[[npt.NDArray, npt.NDArray], Any],
    may_be: tuple[npt.NDArray, npt.NDArray],
) -> npt.NDArray:
    """How the rows of each window from ``entry`` to ``end`` are taken
    (:data:`ALIVE`, ...). ``may_be`` says of which windows the survival to
    the entry, and the chance to fail by the end, are in their rows too. The
    functions are called without boxes, with ages and the windows' places."""
    ways = onp.full(len(entry), AS_IT_WAS)
    alive, failed = may_be
    for way, log, ages, some in (
        (ALIVE, log_sf, entry, alive & onp.isfinite(entry)),
        (FAILED, log_ff, end, failed & onp.isfinite(end)),
    ):
        of = onp.flatnonzero(some & (ways == AS_IT_WAS))
        if of.size:
            ways[of[is_steep(log(ages[of], of))]] = way
    return ways


def parts_given_window(
    life: Life,
    ages: Ages,
    of: npt.NDArray,
    exact: npt.NDArray,
    way: int,
    start: float,
) -> tuple[list[Part], list[Part]]:
    """The log-likelihood of rows given that the unit was alive at its entry,
    or had failed by its window's end (``way``), in parts that add up; and
    that of the rest of the window. ``of`` are the places of the windows and
    ``start`` is where the life starts: an age at it or before is no bound.

    Only what a row needs is evaluated, so that a gradient passes."""
    # (which themselves import this module)
    from ._rate_across import where_it_changes
    from .parametric_fitter import log1mexp

    opens, closes, entry, end = ages
    log = life.log_sf if way == ALIVE else life.log_ff

    def rate(x: npt.NDArray, by: npt.NDArray, life: Life = life) -> Any:
        """The hazard, or the rate at which the chance to have failed grows:
        the difference of the logs of the density and of that chance or,
        where those are huge, the slope of the second."""
        if way == ALIVE:
            return life.hf(x, by)
        chance = life.log_ff(x, by)
        plain = np.exp(life.log_df(x, by) - chance)
        far = onp.abs(_plain(chance)) > LOST
        if not far.any():
            return plain
        slope = _slope(lambda ages: life.log_ff(ages, by[far]), x[far])
        return np.where(far, slope[onp.cumsum(far) - 1], plain)

    def plain(x: npt.NDArray, by: npt.NDArray) -> Any:
        return rate(x, by, life.plain or life)

    def gap(
        near: npt.NDArray, far: npt.NDArray, by: npt.NDArray, beyond: Any
    ) -> Any:
        """``log G(near) - log G(far)``, ``G`` the survival or the chance to
        have failed. A difference that has few digits left is what the rate
        gathers between the two."""
        at = log(near, by)
        # (0 from an age to itself, and without the slopes of the two, beside
        # which the others' are less than the last place)
        out = np.where(near != far, at - beyond, 0.0)
        size = onp.abs(_plain(at))
        few = _plain(out) <= FEW_DIGITS * size
        few &= near != far
        if few.any():
            low, high = (
                onp.minimum(near, far)[few],
                onp.maximum(near, far)[few],
            )
            # (a hazard of lives that start at 0 is smoother in ``log t``,
            # and takes fewer pieces there)
            by_log = start >= 0 and bool((low > 0).all())
            if by_log:
                middle = onp.sqrt(low) * onp.sqrt(high)
                width = middle * onp.log1p((high - low) / low)
            else:
                middle, width = low + 0.5 * (high - low), high - low
            across = where_it_changes(
                rate(middle, by[few]) * width,
                low,
                high,
                by[few],
                rate,
                by_log,
                plain,
            )
            out = np.where(few, across[onp.cumsum(few) - 1], out)
        return out

    def between(near: Any, far: Any, rows: npt.NDArray) -> list[Part]:
        """``log(1 - G(far) / G(near))``."""
        if not rows.size:
            return []
        beyond = log(far[rows], of[rows])
        # (where next to nothing is beyond, the chance is 1)
        some = onp.flatnonzero(~onp.isneginf(_plain(beyond)))
        if not some.size:
            return []
        rows, beyond = rows[some], beyond[some]
        return [(rows, log1mexp(gap(near[rows], far[rows], of[rows], beyond)))]

    edge = entry if way == ALIVE else end
    row: list[Part] = []
    rows = onp.flatnonzero(exact)
    if rows.size:
        by, at = of[rows], opens[rows]
        if way == ALIVE:
            passed = gap(edge[rows], at, by, log(at, by))
            value = np.log(life.hf(at, by)) - passed
        else:
            density, chance = life.log_df(at, by), log(edge[rows], by)
            value = density - chance
            # (the difference of two huge numbers has few digits left)
            lost = onp.abs(_plain(chance)) > LOST
            if lost.any():
                near, far, by = edge[rows][lost], at[lost], by[lost]
                passed = gap(near, far, by, log(far, by))
                known = np.log(rate(far, by)) - passed
                value = np.where(lost, known[onp.cumsum(lost) - 1], value)
        row.append((rows, value))
    if way == ALIVE:
        near, apart = opens, ~exact & (opens > entry)
        row += between(
            opens, closes, onp.flatnonzero(~exact & (closes < onp.inf))
        )
        rest = between(entry, end, onp.flatnonzero(end < onp.inf))
    else:
        near, apart = closes, ~exact & (closes < end)
        row += between(
            closes, opens, onp.flatnonzero(~exact & (opens > start))
        )
        rest = between(end, entry, onp.flatnonzero(entry > start))
    rows = onp.flatnonzero(apart)
    if rows.size:
        by = of[rows]
        beyond = log(near[rows], by)
        row.append((rows, -gap(edge[rows], near[rows], by, beyond)))
    return row, rest


def added_up(parts: list[Part], size: int, least: float) -> Any:
    """The sum of the ``parts`` for each of ``size`` rows, no lower than
    ``least``."""
    out: Any = onp.zeros(size)
    for rows, value in parts:
        some = onp.zeros(size, dtype=bool)
        some[rows] = True
        out = out + np.where(some, value[onp.cumsum(some) - 1], 0.0)
    return np.maximum(np.where(onp.isnan(_plain(out)), least, out), least)


def places_of(data: Any) -> npt.NDArray:
    """Of each row of ``data``, its place among those with a window (the
    order of ``data.x_tl``), and -1 where it has none."""
    truncated = onp.asarray(data.truncated_mask)
    return onp.where(truncated, onp.cumsum(truncated) - 1, -1)


def counts_of(data: Any) -> Any:
    """How many units each row of ``data`` stands for, in the order of the
    rows, from the split rows: a caller can have put counts of its own there,
    to take a derivative in them."""
    out: Any = onp.zeros(len(data.mask_o))
    for mask, n in (
        (data.mask_o, data.n_o),
        (data.mask_r, data.n_r),
        (data.mask_l, data.n_l),
        (data.mask_i, data.n_i),
    ):
        mask = onp.asarray(mask)
        if mask.any():
            out = out + np.where(mask, n[onp.cumsum(mask) - 1], 0.0)
    return out


def _ways_of_rows(places: npt.NDArray, ways: npt.NDArray) -> npt.NDArray:
    """How each row is taken, from its window's place and the ``ways``."""
    out = onp.full(len(places), AS_IT_WAS)
    out[places >= 0] = ways[places[places >= 0]]
    return out


def without(data: Any, ways: npt.NDArray) -> SimpleNamespace:
    """The split rows of ``data`` that a likelihood adds up as they were: not
    those that their windows' ``ways`` take. (Its windows are those of rows,
    not the distinct ones.)"""
    kept_rows = _ways_of_rows(places_of(data), ways) == AS_IT_WAS
    out: dict = {}
    for name, names in (
        ("mask_o", ("x_o", "n_o", "Z_o")),
        ("mask_r", ("x_r", "n_r", "Z_r")),
        ("mask_l", ("x_l", "n_l", "Z_l")),
        ("mask_i", ("x_il", "x_ir", "n_i", "Z_i")),
        ("truncated_mask", ("x_tl", "x_tr", "n_t", "Z_t")),
    ):
        mask = onp.asarray(getattr(data, name))
        kept = kept_rows[mask]
        out[name] = mask[kept_rows]
        for of in names:
            if getattr(data, of, None) is not None:
                out[of] = getattr(data, of)[kept]
    windows = {"tl": out["x_tl"], "tr": out["x_tr"], "n_t": out["n_t"]}
    out.update({f"{name}_unique": rows for name, rows in windows.items()})
    return SimpleNamespace(**out)


def ll_given_windows(
    data: Any, ways: npt.NDArray, life: Life, start: float
) -> Any:
    """The log-likelihood of the rows of ``data`` that their windows'
    ``ways`` take, given those windows.

    Only the split rows of ``data`` are read (``x_o``, ``n_o``, ..., with the
    masks that say whose they are), as the likelihood reads them: a caller can
    have put counts of its own there, to take a derivative in them."""
    places = places_of(data)
    ways_of_rows = _ways_of_rows(places, ways)
    ll: Any = 0.0
    # (a unit found failed is a range from its entry on, and one still
    # running in a window that ends a range to that end)
    for mask, first, last, n in (
        (data.mask_o, data.x_o, data.x_o, data.n_o),
        (data.mask_r, data.x_r, None, data.n_r),
        (data.mask_l, None, data.x_l, data.n_l),
        (data.mask_i, data.x_il, data.x_ir, data.n_i),
    ):
        for way in (ALIVE, FAILED):
            rows = onp.flatnonzero(ways_of_rows[mask] == way)
            if not rows.size:
                continue
            of = places[mask][rows]
            size = rows.size
            ages = Ages(
                onp.full(size, -onp.inf) if first is None else first[rows],
                onp.full(size, onp.inf) if last is None else last[rows],
                data.x_tl[of],
                data.x_tr[of],
            )
            exact = onp.full(size, first is last)
            row, rest = parts_given_window(life, ages, of, exact, way, start)
            for some, value in row:
                ll = ll + np.sum(n[rows[some]] * value)
            for some, value in rest:
                ll = ll - np.sum(n[rows[some]] * value)
    return ll
