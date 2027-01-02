"""Rows of three or more series whose chances are worked out in logs.

A copula reads each margin as probabilities, kept 1e-10 from 0 and from 1.
Three unit exponentials seen only between 40 and 50 are all cut to the same
one: their window had no mass, and their log-likelihood was -240.7 where it
is -37.0. ``_small_windows`` has what each margin gives of such a row in logs
(the normal scores of its values and of its windows' ends, and the log chance
of each window), and this module the likelihood of three series or more from
those, as ``_small_windows.rows_loglik`` has that of two.

Here are the parts that every family shares (:func:`loglik`), and those of
the Gaussian and the Student-t copulas (:func:`log_factor`). The four others
have their own, in closed form (``archimedean_nd``).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt

from ._small_windows import HELD, _log_sum, _narrow, dim_rows, rows_of_windows

#: The points along each window that the mean over it is taken at, one rule
#: after the other until two agree to ``_AGREE`` in its log: with twice the
#: points the error is about the square of what it was, so about its square
_POINTS = (2, 4, 8, 16, 32, 64)
_AGREE = 1e-5
#: The most points that a row's mean is taken at, over all its windows
_MOST_POINTS = 2**16
#: The most points worked out at once
_BLOCK = 2**17


def loglik(
    copula: Any, params: Any, dims: list, known: Any = None
) -> npt.NDArray:
    """Each row's log-likelihood under ``copula``, of three series or more:
    from the margins' probabilities (``_by_probabilities``), or for a row with
    a window, an interval or a value of next to no chance from their logs
    (``_in_logs``). ``known``, a boolean array where given, is set to
    ``False`` for the rows whose own is not known."""
    size = len(dims[0]["c"])
    small = onp.zeros(size, dtype=bool)
    for d in dims:
        if "windows" in d:
            small |= d["small"]
    if not small.any():
        return onp.asarray(copula._by_probabilities(params, dims, known))
    out = onp.empty(size)
    rest, at = onp.flatnonzero(~small), onp.flatnonzero(small)
    if rest.size:
        own = onp.ones(rest.size, dtype=bool)
        some = [dim_rows(d, rest) for d in dims]
        out[rest] = copula._by_probabilities(params, some, own)
        if known is not None:
            known[rest] &= own
    ends = [rows_of_windows(d, at) for d in dims]
    windowed = any(d["has_trunc"] for d in dims)
    with onp.errstate(all="ignore"):
        found, sure = copula._in_logs(params, _stacked(ends), windowed)
    for d in dims:
        found = found + onp.where(d["c"][at] == 0, d["logf"][at], 0.0)
        if "beside" in d:
            found = found + d["beside"][at]
    none = ~onp.isfinite(found)
    out[at] = onp.where(none, HELD, found)
    if known is not None:
        known[at] &= sure & ~none
    return out


def _stacked(ends: list) -> dict:
    """The rows' scores and log chances, a column for each series: ``low``,
    ``high`` and ``chance`` of the range that each is known to lie in (its
    value, where ``seen``), and those of its truncation window."""
    c, z, zlo, zhi, lw = (
        onp.column_stack([e[k] for e in ends])
        for k in ("c", "z", "zlo", "zhi", "lw")
    )
    return {
        "seen": c == 0,
        "z": z,
        "low": onp.where(c == 2, zlo, onp.where(c == -1, -onp.inf, z)),
        "high": onp.where(c == 2, zhi, onp.where(c == 1, onp.inf, z)),
        "chance": onp.where(c == 2, lw, onp.nan),
        "window": tuple(
            onp.column_stack([e[k] for e in ends]) for k in ("zl", "zr", "lt")
        ),
    }


# -- the Gaussian and the Student-t ---------------------------------------
def log_factor(
    given: Callable[..., tuple],
    seen: Any,
    z: Any,
    low: Any,
    high: Any,
    chance: Any,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The log of an elliptical copula's factor of each row, and whether it
    is known: the density of the series ``seen``, at the scores ``z``, times
    the chance that the others lie between ``low`` and ``high`` given them
    (one free on both sides is left out).

    ``given(z, low, high, O, C)`` has the same for the series ``O`` seen and
    ``C`` not, for rows of one pattern. A narrow window is a difference of
    numbers next to each other, so the factor is taken there as the mean of
    that with the series seen, over the window, times the window's own
    ``chance``."""
    # (rows with one window, as of units all seen from one age, once)
    z = onp.where(seen, z, 0.0)
    low, high = onp.where(seen, 0.0, low), onp.where(seen, 0.0, high)
    each, first, back = onp.unique(
        onp.hstack([seen, z, low, high, chance]),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    if len(each) < len(seen):
        found = log_factor(
            given, *(v[first] for v in (seen, z, low, high, chance))
        )
        back = onp.ravel(back)
        return found[0][back], found[1][back]
    size = len(seen)
    out, sure = onp.full(size, onp.nan), onp.zeros(size, dtype=bool)
    ranged = ~seen & (onp.isfinite(low) | onp.isfinite(high))
    narrow = ranged & _narrow(low, high) & onp.isfinite(chance)
    kind = onp.where(seen, 0, onp.where(narrow, 1, onp.where(ranged, 2, 3)))
    closed = ranged & onp.isfinite(low) & onp.isfinite(high)
    closed &= onp.isfinite(chance)
    for again in (False, True):
        for pattern in onp.unique(kind[~sure], axis=0):
            rows = onp.flatnonzero(~sure & (kind == pattern).all(axis=1))
            O, N, C = (onp.flatnonzero(pattern == k) for k in range(3))
            out[rows], sure[rows] = _mean_over_windows(
                given, z[rows], low[rows], high[rows], chance[rows], O, N, C
            )
        # (a window of ordinary size can be next to nothing beside the scale
        # that a series far out gives it: as a narrow one, then)
        left = ~sure & (closed & (kind == 2)).any(axis=1)
        if again or not left.any():
            return out, sure
        kind = onp.where(closed & left[:, None], 1, kind)
    return out, sure


def _mean_over_windows(
    given: Callable[..., tuple],
    z: npt.NDArray,
    low: npt.NDArray,
    high: npt.NDArray,
    chance: npt.NDArray,
    O: npt.NDArray,
    N: npt.NDArray,
    C: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`log_factor` of rows that see the series ``O``, have narrow
    windows in ``N`` and other ranges in ``C``."""
    if not N.size:
        return given(z[:, O], low[:, C], high[:, C], O, C)
    size = z.shape[0]
    both = onp.r_[O, N]
    order = onp.argsort(both)
    a, width = low[:, N], (high - low)[:, N]
    out, sure = onp.full(size, onp.nan), onp.zeros(size, dtype=bool)
    left = onp.arange(size)
    for count in _POINTS:
        total = count**N.size
        if not left.size or (total > _MOST_POINTS and count > _POINTS[0]):
            break
        nodes, weights = onp.polynomial.legendre.leggauss(count)
        # (every point of the windows' box: a row's ``total``)
        which = onp.array(list(itertools.product(range(count), repeat=N.size)))
        share, log_w = 0.5 * (nodes + 1.0)[which], onp.log(weights)[which]
        now, good = onp.empty(left.size), onp.empty(left.size, dtype=bool)
        block = max(_BLOCK // total, 1)
        for start in range(0, left.size, block):
            rows = left[start : start + block]
            step = width[rows, None, :] * share
            at = a[rows, None, :] + step
            # (the density against that at the low end, by the difference)
            own = log_w - step * (a[rows, None, :] + 0.5 * step)
            points = onp.concatenate(
                [onp.repeat(z[rows, None, :][:, :, O], total, axis=1), at],
                axis=2,
            ).reshape(-1, both.size)
            of = onp.repeat(rows, total)
            value, fine = given(
                points[:, order],
                low[onp.ix_(of, C)],
                high[onp.ix_(of, C)],
                both[order],
                C,
            )
            own = own.sum(axis=2)
            value = value.reshape(own.shape)
            now[start : start + block] = _log_sum(value + own) - _log_sum(own)
            good[start : start + block] = fine.reshape(own.shape).all(axis=1)
        settled = good & (onp.abs(now - out[left]) <= _AGREE)
        # (a window with no width has the one value)
        settled |= good & (width[left] == 0.0).all(axis=1)
        out[left], sure[left] = now, settled
        left = left[~settled & ~onp.isnan(now)]
    return out + chance[:, N].sum(axis=1), sure
