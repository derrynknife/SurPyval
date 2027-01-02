"""The rows of a competing-risks likelihood that lie far out in the survival
of the unit, each given that the unit was alive where its row begins.

A unit that entered late counts by its row over the survival to its entry,
:math:`S(t_l)`, of every cause together. Where the hazards are steep next to
nothing survives to there. The chance of a failure in a window from the entry
on rounds to 0, whose log is no likelihood, although the unit is as good as
sure to fail in it; and the logs of the survival, which cancel, are numbers of
1e17, beside which the other rows are lost.

Such a row is taken here by what follows its start :math:`a` alone. With
:math:`H` the cumulative hazard of all causes, a failure from cause :math:`k`
in :math:`(a, b]` has the log chance

.. math::
    -\\{H(a) - H(t_l)\\} + \\log \\int_0^{b - a} h_k(a + v)
    \\exp[-\\{H(a + v) - H(a)\\}]\\,dv.

The integral is over the time since the start, as the unit can fail within a
time too short to be told apart in its age. Its nodes are evenly spread in
``v`` times the hazard at the start, so they are set anew at every value of
the parameters. No derivative is taken of where they are: the integral does
not depend on it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from autograd.tracer import getval, isbox

import surpyval.utils.boxed_numpy as anp

#: A window whose start has a cumulative hazard above this is taken from there
#: (the density underflows from about 700)
FAR = 300.0
#: Where the entries' cumulative hazards add up to more than HUGE, so are the
#: rows whose entry's own is above STEEP
HUGE = 1e5
STEEP = 1e4
#: The most of the cumulative hazard after its start that a window is
#: integrated over: exp(-60) is left
_MOST = 60.0
#: The share of a cumulative hazard below which a difference of two is taken
#: as the hazard rate over the time between them
_SHORT = 1e-3

_X, _W = np.polynomial.legendre.leggauss(12)
_EDGES = np.array([0.0, 0.015, 0.05, 0.12, 0.25, 0.5, 1.0])
_X = (_EDGES[:-1, None] + 0.5 * np.diff(_EDGES)[:, None] * (_X + 1.0)).ravel()
_W = (0.5 * np.diff(_EDGES)[:, None] * _W).ravel()
_RATE_X, _RATE_W = np.polynomial.legendre.leggauss(5)
_RATE_X, _RATE_W = 0.5 * (_RATE_X + 1.0), 0.5 * _RATE_W

#: A function of a cause: of ages, and of the rows that they are of
AtRows = Callable[[npt.NDArray, npt.NDArray], Any]


class CauseLife(NamedTuple):
    """A cause's cumulative hazard, 0 at or below its support's lower end,
    and its hazard rate, 0 there too."""

    Hf: AtRows
    hf: AtRows


class Rows(NamedTuple):
    """The merged rows: how often each was seen (``n``), its flag ``c``, the
    place of its cause (-1 where it is not known), what is known of it (from
    ``low`` to ``high``: the same age for a failure or a unit still running,
    and from its entry on where it was found failed) and its ``entry``,
    ``-inf`` for none."""

    n: npt.NDArray
    c: npt.NDArray
    cause: npt.NDArray
    low: npt.NDArray
    high: npt.NDArray
    entry: npt.NDArray


def plain(value: Any) -> Any:
    """``value`` without autograd's boxes."""
    while isbox(value):
        value = getval(value)
    return value


def _total(lives: list[CauseLife], x: npt.NDArray, of: npt.NDArray) -> Any:
    out = np.zeros(len(x))
    use = np.isfinite(x)
    if use.any():
        with np.errstate(all="ignore"):
            out[use] = sum(
                np.asarray(plain(life.Hf(x[use], of[use])), dtype=float)
                for life in lives
            )
    return out


def far_rows(
    lives: list[CauseLife], rows: Rows, points: int = 1
) -> npt.NDArray:
    """Which rows are taken given the unit was alive at their start; the
    ``lives`` at plain parameters. With several ``points`` of the parameters
    the rows are all of them at each point in turn."""
    far = np.zeros(len(rows.n), dtype=bool)
    window = np.flatnonzero(
        ((rows.c == -1) | (rows.c == 2))
        & (rows.cause >= 0)
        & np.isfinite(rows.low)
    )
    far[window] = _total(lives, rows.low[window], window) > FAR
    late = np.flatnonzero(np.isfinite(rows.entry))
    if late.size:
        at_entry = np.zeros(len(far))
        at_entry[late] = _total(lives, rows.entry[late], late)
        sums = np.sum((rows.n * at_entry).reshape(points, -1), axis=1)
        huge = np.repeat(~(sums <= HUGE), len(far) // points)
        far |= huge & (at_entry > STEEP)
    return far


def _rise(
    life: CauseLife, start: npt.NDArray, over: npt.NDArray, of: npt.NDArray
) -> Any:
    """The rise of a cause's cumulative hazard ``over`` the times from
    ``start`` on, by its rate: for a time short enough for that."""
    ages = start[:, None] + over[:, None] * _RATE_X
    rate = life.hf(ages.ravel(), np.repeat(of, _RATE_X.size))
    return over * anp.dot(anp.reshape(rate, ages.shape), _RATE_W)


def _between(
    lives: list[CauseLife],
    start: npt.NDArray,
    end: npt.NDArray,
    of: npt.NDArray,
) -> Any:
    """The rise of the cumulative hazard of all causes from ``start``
    (``-inf`` for the start of life) to ``end``."""
    total: Any = 0.0
    begun = np.isfinite(start)
    first = np.where(begun, start, end)
    for life in lives:
        at_end = life.Hf(end, of)
        gap = at_end - anp.where(begun, life.Hf(first, of), 0.0)
        short = begun & ~(np.abs(plain(gap)) > _SHORT * np.abs(plain(at_end)))
        if short.any():
            gap = anp.where(short, _rise(life, first, end - first, of), gap)
        total = total + gap
    return total


def _log_windows(
    lives: list[CauseLife],
    cause: int,
    low: npt.NDArray,
    high: npt.NDArray,
    of: npt.NDArray,
) -> Any:
    """The log chance of a failure from ``cause`` in each window, given that
    the unit was alive at its start."""
    rate = sum(
        np.asarray(plain(life.hf(low, of)), dtype=float) for life in lives
    )
    reach = np.minimum(high - low, _MOST / rate)
    after = (reach[:, None] * _X).ravel()
    start, by = np.repeat(low, _X.size), np.repeat(of, _X.size)
    gone: Any = 0.0
    for life in lives:
        gone = gone + _rise(life, start, after, by)
    # (in terms of the rate at the start, which can be a huge number)
    share = lives[cause].hf(start + after, by) / np.repeat(rate, _X.size)
    parts = anp.reshape(share * anp.exp(-gone), (len(low), _X.size))
    return anp.log(rate * reach * anp.dot(parts, _W))


def parts_of(
    lives: list[CauseLife], rows: Rows, far: npt.NDArray
) -> list[tuple[npt.NDArray, Any]]:
    """The log-likelihood of the rows ``far``, their entry in it, in parts
    ``(rows, values)`` that add up, each for a unit seen once."""
    of = np.flatnonzero(far)
    low, high, entry = rows.low[of], rows.high[of], rows.entry[of]
    c, causes = rows.c[of], rows.cause[of]
    out: list[tuple[npt.NDArray, Any]] = []
    # (nothing passes from an entry to a row that begins with it)
    some = np.flatnonzero(low > entry)
    if some.size:
        by = of[some]
        out.append((by, -_between(lives, entry[some], low[some], by)))
    window = (c != 0) & (c != 1)
    for i, life in enumerate(lives):
        some = np.flatnonzero((c == 0) & (causes == i))
        if some.size:
            by = of[some]
            out.append((by, anp.log(life.hf(low[some], by))))
        some = np.flatnonzero(window & (causes == i))
        if some.size:
            by = of[some]
            out.append((by, _log_windows(lives, i, low[some], high[some], by)))
    some = np.flatnonzero(window & (causes < 0))
    if some.size:
        by = of[some]
        rise = _between(lives, low[some], high[some], by)
        out.append((by, anp.log(-anp.expm1(-rise))))
    return out


def ll_of(lives: list[CauseLife], rows: Rows, far: npt.NDArray) -> Any:
    """The log-likelihood of the rows ``far``, their entry in it."""
    ll: Any = 0.0
    for by, values in parts_of(lives, rows, far):
        ll = ll + anp.sum(rows.n[by] * values)
    return ll
