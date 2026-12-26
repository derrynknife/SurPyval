"""The rows whose window has next to no chance, given their window.

A unit that entered late counts by its row over its window, and both hold the
log survival to its entry (one seen only if it fails by an age has the chance
to fail by it in both). Where the hazard is steep that is a huge number, which
cancels. But beside a number of 1e17 the other rows are less than its last
place, and a rounded 0 stood there for a log-likelihood. Taking each window
from its own row first is no cure in a graph: pytensor is free to add the
numbers up in another order, and does.

So a row whose window has a log chance below :data:`STEEP` is taken as what
the unit did *given* its window, and the common number is never formed. Which
rows those are depends on the parameters, so it is decided in the graph, with
no gradient. A form is evaluated at the family's ``centre`` on the rows that it
does not serve, so that no NaN gets into a gradient.
"""

from __future__ import annotations

import importlib
from typing import Any, NamedTuple

import numpy as np

from surpyval.pymc._logp import Family, log1mexp

#: The log chance of a window below which its rows are taken given it
STEEP = -1e4


class Windowed(NamedTuple):
    """The rows that have a window: their places among all rows, whether each
    is an exact failure, and what is known of it. It lived to ``opens`` (an
    exact failure's age) and failed by ``closes``, in the window from
    ``entry`` to ``end``: ``-inf`` or ``inf`` where that is no bound."""

    index: np.ndarray
    exact: np.ndarray
    opens: np.ndarray
    closes: np.ndarray
    entry: np.ndarray
    end: np.ndarray


class Given(NamedTuple):
    """For each row with a window: whether it is to be ``taken`` from the
    survival to its entry or the chance to have failed by its end, the log of
    that chance (``edge``) and, given it, the logs of the row's own chance
    (``row``) and of the rest of its window's (``rest``); 0 where it is not.
    ``lost`` are the rows for which that chance rounds to 0."""

    taken: Any
    lost: Any
    edge: Any
    row: Any
    rest: Any


def windowed(data: Any, support: tuple) -> Windowed | None:
    """The rows of ``data`` with a window, or ``None`` if there are none."""
    if not data.truncated_mask.any():
        return None
    index = np.flatnonzero(data.truncated_mask)
    opens = np.full(len(data.c), -np.inf)
    closes = np.full(len(data.c), np.inf)
    opens[data.mask_o] = closes[data.mask_o] = data.x_o
    opens[data.mask_r] = data.x_r
    closes[data.mask_l] = data.x_l
    opens[data.mask_i], closes[data.mask_i] = data.x_il, data.x_ir
    entry = data.x_tl.astype(float)
    end = data.x_tr.astype(float)
    entry = np.where(entry > support[0], entry, -np.inf)
    end = np.where(end < support[1], end, np.inf)
    exact = np.asarray(data.mask_o)[index]
    low, high = opens[index], closes[index]
    low = np.where(low > support[0], low, -np.inf)
    high = np.where(high < support[1], high, np.inf)
    return Windowed(
        index,
        exact,
        np.where(exact, low, np.maximum(low, entry)),
        np.where(exact, high, np.minimum(high, end)),
        entry,
        end,
    )


def rows_off(pt: Any, seen: Windowed, taken: Any, rows: int) -> Any:
    """Which of all ``rows`` are ``taken`` given their windows."""
    return pt.set_subtensor(pt.zeros(rows, dtype=bool)[seen.index], taken)


def at_rows(
    pt: Any,
    family: Family,
    log: Any,
    x: np.ndarray,
    p: list,
    off: Any,
    index: np.ndarray,
) -> Any:
    """``log(x)`` for the rows ``index``, 0 for those that are ``off``."""
    if off is None:
        return log(pt, x, *p)
    centre = _still(family.centre(pt, *p) * pt.ones(len(index)))
    skip = off[index]
    return pt.switch(skip, 0.0, log(pt, pt.switch(skip, centre, x), *p))


def _still(value: Any) -> Any:
    """``value`` with no gradient."""
    return importlib.import_module("pytensor.gradient").disconnected_grad(
        value
    )


def given_window(pt: Any, family: Family, seen: Windowed, p: list) -> Any:
    """What the rows ``seen`` did given their windows, at the parameters
    ``p`` (scalars, or one value a row of ``seen``), as :class:`Given`, or
    ``None`` where no window has an end inside the support."""
    size = len(seen.index)
    centre = _still(family.centre(pt, *p) * pt.ones(size))

    def at(log: Any, x: np.ndarray, use: Any) -> tuple[Any, Any]:
        """``log(x)`` on the rows to ``use`` where it is finite, with which
        those are."""
        inside = np.isfinite(x)
        use = pt.and_(use, inside)
        ages = np.where(inside, x, 0.0)
        first = _still(log(pt, pt.switch(use, ages, centre), *p))
        use = pt.and_(use, ~pt.isinf(first))
        return log(pt, pt.switch(use, ages, centre), *p), use

    def side(
        log: Any, edge: np.ndarray, other: np.ndarray, allowed: Any
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Which rows are taken from ``edge``, those for which it rounds
        to 0, its log, their own log chance
        given it and that of the rest of the window. ``log`` is the survival's
        or the distribution function's, which falls from ``edge`` on to
        ``near`` and ``far``, the ends of what is known of the row."""
        from_entry = edge is seen.entry
        near, far = (
            (seen.opens, seen.closes)
            if from_entry
            else (seen.closes, seen.opens)
        )
        at_edge, known = at(log, edge, allowed)
        on = pt.and_(known, _still(at_edge) < STEEP)
        lost = pt.and_(allowed, np.isfinite(edge)) & ~known
        at_edge, _ = at(log, edge, on)
        at_edge = pt.switch(on, at_edge, 0.0)

        def beyond(x: np.ndarray, start: Any, some: Any) -> Any:
            """``log(1 - G(x) / G(start))``: 0 where nothing is beyond."""
            value, use = at(log, x, some)
            gap = pt.switch(use, value - start, -1.0)
            return pt.switch(use, log1mexp(pt, gap), 0.0)

        apart = ~seen.exact & (near != edge)
        at_near, reached = at(log, near, pt.and_(on, apart))
        moved = pt.and_(on, apart)
        row = pt.switch(
            moved, pt.switch(reached, at_near - at_edge, -np.inf), 0.0
        )
        row = row + beyond(
            far,
            pt.switch(apart, at_near, at_edge),
            pt.and_(on, pt.or_(~apart, reached) & ~seen.exact),
        )
        if seen.exact.any():
            density, some = at(
                family.log_df, seen.opens, pt.and_(on, seen.exact)
            )
            row = row + pt.switch(
                pt.and_(on, seen.exact),
                pt.switch(some, density - at_edge, -np.inf),
                0.0,
            )
        return on, lost, at_edge, row, beyond(other, at_edge, on)

    out = None
    for log, edge, other in (
        (family.log_sf, seen.entry, seen.end),
        (family.log_ff, seen.end, seen.entry),
    ):
        if not np.isfinite(edge).any():
            continue
        if out is None:
            out = Given(*side(log, edge, other, np.ones(size, dtype=bool)))
            continue
        ways = Given(*side(log, edge, other, ~out.taken))
        out = Given(
            pt.or_(out.taken, ways.taken),
            pt.or_(out.lost, ways.lost) & ~ways.taken,
            out.edge + ways.edge,
            out.row + ways.row,
            out.rest + ways.rest,
        )
    return out
