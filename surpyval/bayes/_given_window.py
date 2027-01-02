"""The chance of a row given its own window, where the window's own chance is
too small to be taken off afterwards.

A unit that entered late counts by its row over its window, and both hold the
survival to the entry; one that is only seen if it fails by an age has the
chance to fail by it in both. The log of that is a huge number where the
hazard is steep, and it cancels. But the likelihood adds up all rows and takes
the windows off after them, and beside a number of 1e17 the other rows are
less than its last place. A grid goes to such parameters: a rounded 0 stood
there for a log-likelihood, all of the posterior went to them, and nothing
warned (a survival of 0.43, from 0 to 1, for 0.61, from 0.26 to 0.90).

So where the windows add up to a huge number (:func:`is_huge`) the likelihood
is taken row by row, and each row whose window has a log chance below
:data:`STEEP` as what the unit did *given* its window: the common number is
then never formed. Everything else is added up as it was, to the last bit.
"""

from typing import Any

import numpy as np
import numpy.typing as npt
from autograd.tracer import getval

import surpyval.utils.boxed_numpy as anp

#: The size of the sum of the windows' logs from which the rows are taken one
#: by one: at 1e5 a last place is 1e-11
HUGE = 1e5
#: The log chance of a window below which its rows are taken given it
STEEP = -1e4


def is_huge(windows: Any) -> npt.NDArray:
    """Whether each sum of the ``windows``' logs is too large (or no number
    at all) for the rows beside it to keep their digits."""
    return ~(np.abs(np.asarray(windows, dtype=float)) <= HUGE)


def _log1mexp(d: Any) -> Any:
    """``log(1 - exp(-d))`` for ``d >= 0``, traceable."""
    small = getval(d) < np.log(2.0)
    low, high = anp.where(small, d, 1.0), anp.where(small, 1.0, d)
    return anp.where(
        small, anp.log(-anp.expm1(-low)), anp.log1p(-anp.exp(-high))
    )


def steep_windows(
    dist: Any,
    dp: list,
    window: tuple[npt.NDArray, npt.NDArray],
    shift: Any,
    form: tuple[float, bool, bool],
) -> tuple[npt.NDArray, npt.NDArray]:
    """Which windows ``(entry, end)`` have a log chance below :data:`STEEP`:
    by the survival to their entry, and else by the chance to fail by their
    end. ``shift`` is the offset, and ``form`` the support's start and
    whether the model has a limited share and zeros. With a share a unit in a
    window that does not end is alive at its entry with at least the chance
    never to fail; a mass of zeros is behind a unit that entered after 0, and
    in a window that begins before it."""
    entry, end = window
    start, lfp, zi = form
    late = np.isfinite(entry) & (entry - shift > start)
    behind = (not zi) | (late & (entry > 0))

    def steep(name: str, of: npt.NDArray, some: npt.NDArray) -> npt.NDArray:
        some = some.copy()
        k = np.flatnonzero(some)
        if k.size:
            own = [v[k] if np.ndim(v) else v for v in dp]
            ages = of[k] - (shift[k] if np.ndim(shift) else shift)
            with np.errstate(all="ignore"):
                log = np.asarray(getattr(dist, name)(ages, *own), dtype=float)
            # (a nan too: what the terms make of it is no likelihood)
            some[k] = ~(log >= STEEP)
        return some

    ends = (not lfp) | np.isfinite(end)
    alive = steep("log_sf", entry, late & behind & ends)
    ending = steep("log_ff", end, np.isfinite(end) & behind & ~alive)
    return alive, ending


def terms_given_window(
    dist: Any,
    dp: list,
    c: npt.NDArray,
    ages: tuple[Any, Any, Any, Any],
    alive: bool,
    start: float,
) -> list[tuple[npt.NDArray, Any]]:
    """The parts of the log-likelihood of rows given their windows, each as
    ``(rows, values)``: a row's own is the sum of those it is in.

    ``ages`` are each row's ``(low, high, entry, end)``, the offset taken
    off, and ``dp`` the parameters: numbers, or arrays with one for each row.
    With ``alive`` they are taken from the survival to their entry, and else
    from the chance to have failed by their window's end, for windows far down
    the lower tail. An entry at ``start``, the support's, or before is none.
    Only what a row needs is evaluated, so that a gradient passes."""
    low, high, entry, end = ages
    plain = [np.asarray(getval(v), dtype=float) for v in ages]
    exact, running = c == 0, c == 1
    # What is known of each: it lived to ``opens`` and failed by ``closes``
    # (one still running in a window that ends is to fail by that end)
    first, last = plain[0].copy(), plain[1].copy()
    first[c == -1] = plain[2][c == -1]
    last[running] = plain[3][running]
    opens = anp.where(c == -1, entry, low)
    closes = anp.where(running, end, high)
    out: list[tuple[npt.NDArray, Any]] = []

    def at(name: str, x: Any, rows: npt.NDArray) -> Any:
        own = [v[rows] if np.ndim(getval(v)) else v for v in dp]
        return getattr(dist, name)(x[rows], *own)

    def between(
        name: str, near: Any, far: Any, rows: npt.NDArray, sign: float = 1.0
    ) -> None:
        """Adds ``sign log(1 - G(far) / G(near))``, ``G`` the survival or
        the chance to have failed, by its log ``name``."""
        if not rows.size:
            return
        beyond = at(name, far, rows)
        # (next to nothing is beyond: the chance is 1)
        some = np.flatnonzero(~np.isneginf(getval(beyond)))
        if some.size:
            gap = at(name, near, rows[some]) - beyond[some]
            value = sign * _log1mexp(anp.maximum(gap, 0.0))
            out.append((rows[some], value))

    name, edge = ("log_sf", entry) if alive else ("log_ff", end)
    rows = np.flatnonzero(exact)
    if rows.size:
        value = at("log_df", low, rows) - at(name, edge, rows)
        out.append((rows, value))
    if alive:
        rows = np.flatnonzero(~exact & (first > plain[2]))
        if rows.size:
            value = at(name, opens, rows) - at(name, entry, rows)
            out.append((rows, value))
        rows = np.flatnonzero(~exact & np.isfinite(last))
        between(name, opens, closes, rows)
        rows = np.flatnonzero(np.isfinite(plain[3]))
        between(name, entry, end, rows, -1.0)
    else:
        rows = np.flatnonzero(~exact & (last < plain[3]))
        if rows.size:
            value = at(name, closes, rows) - at(name, end, rows)
            out.append((rows, value))
        between(name, closes, opens, np.flatnonzero(~exact & (first > start)))
        between(name, end, entry, np.flatnonzero(plain[2] > start), -1.0)
    return out
