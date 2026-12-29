"""What a hazard rate gathers across a window, where it changes within it.

A window that holds next to none of the units has its chance from the rate in
its middle times its width: the difference of the two cumulative hazards at
its ends has lost its digits. That is right for a rate that is about the same
all across. Where it changes much, a Gompertz's that falls by many powers of
ten, it is added up here over as many pieces as that takes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import unboxed

#: A rate, called with times and the places of their windows
AtRows = Callable[[npt.NDArray, npt.NDArray], Any]
#: Gauss-Legendre's sixteen points and weights on (0, 1)
_GL_X, _GL_W = onp.polynomial.legendre.leggauss(16)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W
#: How far the rate in the middle of a window may be from its mean there, of
#: itself, to be taken for it
_SAME_RATE = 1e-7
#: A piece of a window is halved while that moves it by more than this share
#: of the window, at most so many times, and only while the window has fewer
#: pieces than this: a rate with few digits left, an additive one next to 0,
#: would be halved without end. (The sum as far as it got is taken then: it is
#: off by no more than such a rate is.)
_PIECE_RTOL = 1e-12
_MOST_HALVINGS = 30
_MOST_PIECES = 200
#: A piece is not halved again for rounding: where that moves it by less than
#: this share of the window, and neither it nor the other half of the piece it
#: was cut from moves by less than a quarter of what that piece did. Of a
#: smooth rate each halving takes nearly all that is left off (16 points are
#: right to the 32nd power of the width). Where the rate goes at an end as a
#: power, a Weibull's hazard at age 0, each takes a steady share off there,
#: however far it goes, but the half away from the end settles; and the piece
#: at the start of the window is always halved. (An InverseGaussian's hazard
#: far down its tail has seven digits, and its windows were cut into 200 pieces
#: at every step of a search. An end under rounding of its own size is lost
#: with that.)
_ROUNDING = 1e-7
#: A piece with less than this share of its window is left out
_NOTHING = 1e-17
#: The windows cut into pieces at a time, so that many rows take no more memory
_BLOCK = 4096


def where_it_changes(
    out: Any,
    low: npt.NDArray,
    high: npt.NDArray,
    rows: npt.NDArray,
    rate: AtRows,
    by_log: bool,
    plain: AtRows | None = None,
) -> Any:
    """``out``, the ``rate`` in the middle of each window from ``low`` to
    ``high`` times its width, with the sum over the window in its place where
    the two differ. The rate is taken as smooth in the log of the time
    (``by_log``) or in the time. ``plain`` is the rate at parameters without
    autograd's boxes: with it, the pieces are found in much less time.

    A window keeps ``out`` where the rate is below 0 anywhere in it: an
    additive hazard can be at parameters that are no distribution, and what
    it adds up to there is no chance."""
    kept, changes = [], onp.zeros(len(low), dtype=bool)
    sums = onp.zeros(len(low))
    for start in range(0, len(low), _BLOCK):
        some = slice(start, start + _BLOCK)
        old = onp.asarray(unboxed(out)[some], dtype=float)
        pieces, values, valid = pieces_across(
            low[some], high[some], rows[some], plain or rate, by_log
        )
        whole = onp.bincount(pieces[0], values, minlength=len(old))
        with onp.errstate(invalid="ignore"):
            new = onp.abs(old - whole) > _SAME_RATE * onp.abs(whole)
        new[pieces[0][~valid]] = False
        changes[some], sums[some] = new, whole
        of = new[pieces[0]] & (values > _NOTHING * whole[pieces[0]])
        if of.any():
            window, *others = (part[of] for part in pieces)
            kept.append((window + start, *others))
    if not kept:
        return out
    if isinstance(out, onp.ndarray):
        # (no slope is asked for, and the sums are there already)
        return onp.where(changes, sums, out)
    window, ages, weights, by = (onp.concatenate(part) for part in zip(*kept))
    place = onp.cumsum(changes) - 1
    parts = (place[window], ages, weights, by)
    added = _sum_by_window(*parts, int(changes.sum()), rate)
    return np.where(changes, added[onp.maximum(place, 0)], out)


def _sum_by_window(
    window: npt.NDArray,
    ages: npt.NDArray,
    weights: npt.NDArray,
    rows: npt.NDArray,
    size: int,
    rate: AtRows,
) -> Any:
    """The ``rate`` at the ``ages`` times their ``weights``, added up for
    each ``window`` of ``size``."""
    values = rate(ages.ravel(), onp.repeat(rows, ages.shape[1]))
    each = np.sum(np.reshape(values, ages.shape) * weights, axis=1)
    # (a line for each window with the places of its pieces, and past them
    # that of a 0)
    order = onp.argsort(window, kind="stable")
    counts = onp.bincount(window, minlength=size)
    line = onp.arange(int(counts.max())) < counts[:, None]
    of = onp.full(line.shape, len(window))
    of[line] = order
    return np.sum(np.append(each, 0.0)[of], axis=1)


def pieces_across(
    low: npt.NDArray,
    high: npt.NDArray,
    rows: npt.NDArray,
    rate: AtRows,
    by_log: bool,
) -> tuple[tuple, npt.NDArray, npt.NDArray]:
    """The points and weights that add up a hazard ``rate`` across windows:
    Gauss-Legendre's sixteen on each of the pieces ``(window, ages, weights,
    rows)``, a line each, a piece halved while that changes what it adds.
    They are set at the parameters as they are, with no slope of where they
    lie. With them, what each piece adds, and whether the rate is nowhere
    below 0 in it."""

    def points(a: npt.NDArray, b: npt.NDArray) -> tuple:
        if not by_log:
            wide = b - a
            return a[:, None] + wide[:, None] * _GL_X, wide[:, None] * _GL_W
        wide = onp.log1p((b - a) / a)
        ages = a[:, None] * onp.exp(wide[:, None] * _GL_X)
        return ages, ages * wide[:, None] * _GL_W

    def added(w: npt.NDArray, *parts: tuple) -> list[tuple]:
        """What each of the ``parts``, points and weights for the windows
        ``w``, adds up to, and whether the rate is nowhere below 0 in it:
        by one call of the rate, as most of its cost is the call."""
        ages = onp.concatenate([part[0] for part in parts])
        by = onp.repeat(onp.tile(rows[w], len(parts)), ages.shape[1])
        found = onp.asarray(unboxed(rate(ages.ravel(), by)), dtype=float)
        each = onp.split(found.reshape(ages.shape), len(parts))
        return [
            (onp.sum(f * part[1], axis=1), (f >= 0).all(axis=1))
            for f, part in zip(each, parts)
        ]

    def halved(a: npt.NDArray, b: npt.NDArray) -> tuple:
        middle = onp.sqrt(a) * onp.sqrt(b) if by_log else a + 0.5 * (b - a)
        return middle, points(a, middle), points(middle, b)

    w, a, b = onp.arange(len(low)), low, high
    ages, weights = points(a, b)
    with onp.errstate(all="ignore"):
        middle, first, second = halved(a, b)
        (here, valid), *halves = added(w, (ages, weights), first, second)
    done: list[tuple] = []
    before = onp.full(len(low), onp.inf)
    with onp.errstate(all="ignore"):
        for left in range(_MOST_HALVINGS, -1, -1):
            both = halves[0][0] + halves[1][0]
            total = onp.bincount(w, both, minlength=len(low))
            for part, value, _ in done:
                total += onp.bincount(part[0], value, minlength=len(low))
            moved, size = onp.abs(both - here), onp.abs(total[w])
            split = moved > _PIECE_RTOL * size
            # (the two halves of a piece are half of the arrays apart)
            other = onp.roll(moved, len(moved) // 2)
            split &= (
                (moved > _ROUNDING * size)
                | (onp.fmin(moved, other) < 0.25 * before)
                | (a == low[w])
            )
            split &= (middle > a) & (middle < b)
            split &= left > 0
            count = onp.bincount(w, minlength=len(low))
            for part, *_ in done:
                count += onp.bincount(part[0], minlength=len(low))
            split &= count[w] < _MOST_PIECES
            stay = ~split
            done.append(
                (
                    (w[stay], ages[stay], weights[stay], rows[w[stay]]),
                    here[stay],
                    valid[stay],
                )
            )
            if not split.any():
                break
            w = onp.concatenate([w[split], w[split]])
            before = onp.concatenate([moved[split], moved[split]])
            a, b = (
                onp.concatenate([a[split], middle[split]]),
                onp.concatenate([middle[split], b[split]]),
            )
            ages, weights = (
                onp.concatenate([first[k][split], second[k][split]])
                for k in (0, 1)
            )
            here, valid = (
                onp.concatenate([halves[0][k][split], halves[1][k][split]])
                for k in (0, 1)
            )
            middle, first, second = halved(a, b)
            halves = added(w, first, second)
    pieces = tuple(
        onp.concatenate([part[k] for part, *_ in done]) for k in range(4)
    )
    values, valid = (
        onp.concatenate([each[k] for each in done]) for k in (1, 2)
    )
    return pieces, values, valid
