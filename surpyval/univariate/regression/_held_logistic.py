"""Units that entered late, under a log-logistic law whose shape is held.

The survival is ``S(x) = u / (u + x^b)``, ``b`` the shape and ``u`` a number
above 0 that the scale and the covariates move: under proportional odds
``alpha^b exp(-z)``, under accelerated failure time ``(alpha exp(-z))^b``, so
that ``log u`` is linear in what is fitted. The shorter the lives, the nearer
``u`` is to 0, and a unit still running at ``l`` fails by ``x`` with a chance
of no more than ``1 - (l / x)^b``. Where more did, the likelihood keeps
increasing as ``u`` falls, and has no highest point. (Of units watched from
the start any share can fail, and a shape that is free can grow.)

Each row's likelihood is a product of powers of ``u + c``, ``c`` its ages to
the power ``b`` (:func:`_powers`), so the slope of the log-likelihood of units
with the same covariates is a sum of ``s / (u + c)``, whose sign at every
``u`` is found by bounding it over ranges of ``u`` (:func:`_sign`). Units
whose likelihood falls with ``u`` everywhere say what units found failed do,
those whose likelihood rises with it what units still running do, and the
others hold their ``u`` where it is: a direction of the coefficients that
suits them all is looked for as for any data (``utils.no_maximum_proof``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum_proof import Model, raising_direction, rows_of

#: What the slope has to be from 0, as a part of the size of its terms.
_CLEAR = 1e-9
#: The ranges of ``u`` tried first, how many in all, and how many terms are
#: worked out at a time.
_FIRST, _MOST, _BLOCK = 128, 20_000, 2_000_000
#: The most groups of units with the same covariates that are looked at.
_GROUPS = 2_000


def _powers(data: Any, shape: float) -> tuple[npt.NDArray, npt.NDArray]:
    """The ``c`` and the powers ``s`` of ``u + c`` in each row's likelihood:
    three for what became of the unit (a failure between ``a`` and ``x``,
    or a unit running at ``a``, has the chance ``u / (u + a^b) - u / (u +
    x^b)``) and three for the window that it was seen through, which
    divides it. Ages are divided by the largest one."""
    size = len(data.c)
    low, high = np.zeros(size), np.full(size, np.inf)
    low[data.mask_o] = high[data.mask_o] = data.x_o
    low[data.mask_r] = data.x_r
    high[data.mask_l] = data.x_l
    low[data.mask_i], high[data.mask_i] = data.x_il, data.x_ir
    t = np.asarray(data.t, dtype=float)
    enters = np.where(t[:, 0] > 0, t[:, 0], 0.0)
    leaves = np.where(np.isnan(t[:, 1]), np.inf, t[:, 1])
    ages = np.column_stack([low, high, enters, leaves])
    largest = np.max(ages[np.isfinite(ages)])
    known = np.isfinite(ages)
    c = np.where(known, np.where(known, ages, 1.0) / largest, 0.0) ** shape
    # (an exact failure's density has u / (u + x^b)^2: the same powers)
    none = np.zeros(size)
    s = np.column_stack(
        [
            none + 1.0,
            none - 1.0,
            -known[:, 1].astype(float),
            none - 1.0,
            none + 1.0,
            known[:, 3].astype(float),
        ]
    )
    return np.column_stack([none, c[:, :2], none, c[:, 2:]]), s


def _bounds(
    c: npt.NDArray,
    up: npt.NDArray,
    down: npt.NDArray,
    low: npt.NDArray,
    high: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Over each range of ``u`` from ``low`` to ``high``: the most that the
    terms ``up`` add to the slope, the least that the terms ``down`` take
    from it, and what they take at ``low``. All are times ``u`` and the
    largest ``c``, so that each term falls towards its power."""
    far = c.max()
    out = np.empty((3, low.size))
    for part in np.array_split(
        np.arange(low.size), low.size * c.size // _BLOCK + 1
    ):
        a, b = low[part, None], high[part, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            first = (a + far) / (a + c)
            last = np.where(np.isinf(b), 1.0, (b + far) / (b + c))
            out[0, part] = np.where(up > 0, first * up, 0.0).sum(axis=1)
            out[1, part] = np.where(down > 0, last * down, 0.0).sum(axis=1)
            out[2, part] = np.where(down > 0, first * down, 0.0).sum(axis=1)
    return out[0], out[1], out[2]


def _sign(c: npt.NDArray, s: npt.NDArray) -> int:
    """The sign of ``sum(s / (u + c))`` if it is the same at every ``u``
    above 0, else 0 (as where it comes too near 0 to be told). Over a range
    of ``u`` each term is between its values at the ends, which bounds the
    sum; the ranges that this does not settle are halved."""
    c, where = np.unique(c, return_inverse=True)
    s = np.bincount(np.ravel(where), weights=s)
    c, s = c[s != 0], s[s != 0]
    if not c.size:
        return 0
    # (its sign far out; ``down`` are the terms that have it)
    sign = 1 if s.sum() > 0 else -1
    up, down = np.maximum(-sign * s, 0.0), np.maximum(sign * s, 0.0)
    least = c[c > 0].min() if np.any(c > 0) else 1.0
    ends = np.geomspace(1e-3 * least, 1e3 * max(c.max(), least), _FIRST)
    low, high = np.append(0.0, ends), np.append(ends, np.inf)
    tried = low.size
    while True:
        rises, falls, at_low = _bounds(c, up, down, low, high)
        if np.any(rises > at_low):
            return 0
        unsettled = ~(rises < (1.0 - _CLEAR) * falls)
        low, high = low[unsettled], high[unsettled]
        if not low.size:
            return sign
        with np.errstate(invalid="ignore"):
            middle = np.sqrt(low * high)
        middle = np.where(low == 0, 1e-3 * high, middle)
        middle = np.where(np.isinf(high), 1e3 * low, middle)
        low, high = np.append(low, middle), np.append(middle, high)
        tried += low.size
        if (
            tried > _MOST
            or np.any(middle < 1e-12 * least)
            or np.any(middle > 1e12 * max(c.max(), least))
        ):
            return 0


def outrun(
    data: Any,
    Z: npt.NDArray,
    free: list[int],
    shape: float,
    constant: bool,
) -> npt.NDArray | None:
    """Which of the ``free`` columns of ``Z`` move (``True`` for each) along
    a direction that raises the likelihood of ``data`` for ever, with the
    ``shape`` of the log-logistic law held and its scale free where
    ``constant`` is; ``None`` where none is proven. None need move where a
    scale that falls raises the likelihood of all the units."""
    c, s = _powers(data, shape)
    s = s * np.asarray(data._likelihood_counts(), dtype=float)[:, None]
    _, first, group = np.unique(
        Z, axis=0, return_index=True, return_inverse=True
    )
    if first.size > _GROUPS:
        return None
    group = np.ravel(group)
    signs = np.array(
        [
            _sign(np.ravel(c[group == g]), np.ravel(s[group == g]))
            for g in range(first.size)
        ]
    )
    if not signs.any():
        return None
    if constant and np.all(signs < 0):
        # (the scale alone does it)
        return np.zeros(len(free), dtype=bool)
    # At one age: found failed by it where u may fall, running at it where it
    # may rise, and otherwise failed at it, which may not move
    return raising_direction(
        Model(constant),
        rows_of(
            np.where(signs < 0, -np.inf, 1.0),
            np.where(signs > 0, np.inf, 1.0),
            Z[first][:, free],
        ),
        False,
    )
