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

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt

from surpyval.univariate.parametric.parametric_fitter import unboxed

#: A rate, called with times and the places of their windows
AtRows = Callable[[npt.NDArray, npt.NDArray], Any]
#: Gauss-Legendre's eight points and weights on (0, 1)
_GL_X, _GL_W = onp.polynomial.legendre.leggauss(8)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W
#: How far the rate in the middle of a window may be from its mean there, of
#: itself, to be taken for it
_SAME_RATE = 1e-7
#: A piece of a window is halved while that moves it by more than this share
#: of the window, at most so many times, and only while the window has fewer
#: pieces than this: a rate with few digits left, an additive one next to 0,
#: would be halved without end
_PIECE_RTOL = 1e-12
_MOST_HALVINGS = 30
_MOST_PIECES = 200


def where_it_changes(
    out: Any,
    low: npt.NDArray,
    high: npt.NDArray,
    rows: npt.NDArray,
    rate: AtRows,
    by_log: bool,
) -> Any:
    """``out``, the ``rate`` in the middle of each window from ``low`` to
    ``high`` times its width, with the sum over the window in its place where
    the two differ. The rate is taken as smooth in the log of the time
    (``by_log``) or in the time.

    A window keeps ``out`` where the rate is below 0 anywhere in it: an
    additive hazard can be at parameters that are no distribution, and what
    it adds up to there is no chance."""
    pieces = _pieces(low, high, rows, rate, by_log)
    whole = _sum_by_window(*pieces, len(rows), rate, plain=True)
    changes = onp.abs(unboxed(out) - whole) > _SAME_RATE * onp.abs(whole)
    if changes.any():
        window, ages, _, by = pieces
        at = rate(ages.ravel(), onp.repeat(by, ages.shape[1]))
        above = onp.asarray(unboxed(at), dtype=float).reshape(ages.shape) >= 0
        changes[window[~above.all(axis=1)]] = False
    if not changes.any():
        return out
    window, ages, weights, by = pieces
    of, place = changes[window], onp.cumsum(changes) - 1
    parts = (place[window[of]], ages[of], weights[of], by[of])
    added = _sum_by_window(*parts, int(changes.sum()), rate)
    return np.where(changes, added[onp.maximum(place, 0)], out)


def _sum_by_window(
    window: npt.NDArray,
    ages: npt.NDArray,
    weights: npt.NDArray,
    rows: npt.NDArray,
    size: int,
    rate: AtRows,
    plain: bool = False,
) -> Any:
    """The ``rate`` at the ``ages`` times their ``weights``, added up for
    each ``window`` of ``size``."""
    values = rate(ages.ravel(), onp.repeat(rows, ages.shape[1]))
    if plain:
        found = onp.asarray(unboxed(values), dtype=float).reshape(ages.shape)
        return onp.bincount(
            window, onp.sum(found * weights, axis=1), minlength=size
        )
    each = np.sum(np.reshape(values, ages.shape) * weights, axis=1)
    # (a line for each window with the places of its pieces, and past them
    # that of a 0)
    order = onp.argsort(window, kind="stable")
    counts = onp.bincount(window, minlength=size)
    line = onp.arange(int(counts.max())) < counts[:, None]
    of = onp.full(line.shape, len(window))
    of[line] = order
    return np.sum(np.append(each, 0.0)[of], axis=1)


def _pieces(
    low: npt.NDArray,
    high: npt.NDArray,
    rows: npt.NDArray,
    rate: AtRows,
    by_log: bool,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """The points and weights that add up a hazard ``rate`` across windows:
    Gauss-Legendre's eight on each of the pieces ``(window, ages, weights,
    rows)``, a line each, a piece halved while that changes what it adds.
    They are set at the parameters as they are, with no slope of where they
    lie."""

    def points(a: npt.NDArray, b: npt.NDArray) -> tuple:
        if not by_log:
            wide = b - a
            return a[:, None] + wide[:, None] * _GL_X, wide[:, None] * _GL_W
        wide = onp.log1p((b - a) / a)
        ages = a[:, None] * onp.exp(wide[:, None] * _GL_X)
        return ages, ages * wide[:, None] * _GL_W

    def added(w: npt.NDArray, ages: npt.NDArray, weights: npt.NDArray) -> Any:
        found = rate(ages.ravel(), onp.repeat(rows[w], ages.shape[1]))
        found = onp.asarray(unboxed(found), dtype=float).reshape(ages.shape)
        return onp.sum(found * weights, axis=1)

    w, a, b = onp.arange(len(low)), low, high
    ages, weights = points(a, b)
    here = added(w, ages, weights)
    done: list[tuple] = []
    with onp.errstate(all="ignore"):
        for left in range(_MOST_HALVINGS, -1, -1):
            middle = onp.sqrt(a) * onp.sqrt(b) if by_log else a + 0.5 * (b - a)
            first, second = points(a, middle), points(middle, b)
            halves = added(w, *first), added(w, *second)
            both = halves[0] + halves[1]
            total = onp.bincount(w, both, minlength=len(low))
            for part, value in done:
                total += onp.bincount(part[0], value, minlength=len(low))
            split = onp.abs(both - here) > _PIECE_RTOL * onp.abs(total[w])
            split &= (middle > a) & (middle < b)
            split &= left > 0
            count = onp.bincount(w, minlength=len(low))
            for part, _ in done:
                count += onp.bincount(part[0], minlength=len(low))
            split &= count[w] < _MOST_PIECES
            stay = ~split
            done.append(
                (
                    (w[stay], ages[stay], weights[stay], rows[w[stay]]),
                    here[stay],
                )
            )
            if not split.any():
                break
            w = onp.concatenate([w[split], w[split]])
            a, b = (
                onp.concatenate([a[split], middle[split]]),
                onp.concatenate([middle[split], b[split]]),
            )
            ages, weights = (
                onp.concatenate([first[k][split], second[k][split]])
                for k in (0, 1)
            )
            here = onp.concatenate([halves[0][split], halves[1][split]])
    window, ages, weights, by = (
        onp.concatenate([part[k] for part, _ in done]) for k in range(4)
    )
    return window, ages, weights, by
