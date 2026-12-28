"""How each row's likelihood changes as a copula tends to perfect dependence,
its margins held.

There a row either cannot be (what it says of its series leaves no
probability that they could share), and its likelihood falls as ``e^(-theta
d)``; or its likelihood is a number times a power of ``theta``:

- ``k - 1`` where ``k >= 1`` series are observed, all at one probability,
  whether it is inside what the row says of the others or at an end of it;
- -1 where none is observed and the row's ranges share one probability only;
- 0 where none is observed and they share an interval.

So where every row can be, the log-likelihood goes as ``S log(theta)``, ``S``
the sum of the powers by the rows' weights: without bound for ``S > 0`` and
to minus infinity for ``S < 0``. For ``S = 0`` it has a finite limit, and the
values decide. For the Gaussian, and the Student-t at any ``nu``,
``(1 - rho^2)^(-1/2)`` takes the place of ``theta``.

The proof is that of Theorem 1 of ``docs/proofs/copulas.rst``, for the
Clayton, Gumbel, Joe and Frank of any number of series and the Gaussian of
two; for the Student-t of two, Theorem 9.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from .copula import _U_CLIP

#: How far apart two probabilities have to be to be told apart for certain
_APART = 1e-12


def powers(dims: list, turned: tuple = ()) -> npt.NDArray:
    """The power of each row, the series of ``turned`` seen from their other
    end: ``-inf`` for one that cannot be there, and ``nan`` where rounding
    leaves it open. Truncation windows are not looked at.

    Examples
    --------
    One row observed in both at one probability; one observed in the first,
    the second above that; one below 0.3 and above it; and one observed at
    two probabilities.

    >>> import numpy as np
    >>> from surpyval.multivariate.parametric.copula._powers import powers
    >>> u, v = np.array([0.5, 0.5, 0.3, 0.2]), np.array([0.5, 0.5, 0.3, 0.6])
    >>> codes = np.array([0, 0, -1, 0]), np.array([0, 1, 1, 0])
    >>> dims = [
    ...     {"c": c, "u": p, "ulo": p, "uhi": p}
    ...     for c, p in zip(codes, (u, v))
    ... ]
    >>> powers(dims).tolist()
    [1.0, 0.0, -1.0, -inf]
    """
    lows, highs, seen, own = [], [], [], []
    for d, dim in enumerate(dims):
        c, u = np.asarray(dim["c"]), np.asarray(dim["u"], dtype=float)
        first, last = (
            np.where(c == 2, np.asarray(dim[k], dtype=float), u)
            for k in ("ulo", "uhi")
        )
        # Whether both are the margin's own numbers: not cut off next to 0
        # or 1, and not rounded where the series is turned
        whole = np.ones(c.shape, dtype=bool)
        for x in (first, last):
            whole &= (x > _U_CLIP) & (x < 1.0 - _U_CLIP)
            if d in turned:
                whole &= 1.0 - (1.0 - x) == x
        low, high = np.where(c == -1, 0.0, first), np.where(c == 1, 1.0, last)
        if d in turned:
            low, high = 1.0 - high, 1.0 - low
        lows.append(low)
        highs.append(high)
        seen.append(c == 0)
        own.append(whole)
    start, end = np.max(lows, axis=0), np.min(highs, axis=0)
    apart = start - end
    k = np.sum(seen, axis=0)
    # What is said of a series holds well inside it at what they share, or
    # ends there exactly: the same number, and the margins' own. Each end by
    # itself is equal or clear of it (one only just past what they share may
    # in truth fall short of it, and then the row cannot be there)
    room = np.ones(k.shape, dtype=bool)
    exact = apart == 0.0
    for low, high, s, whole in zip(lows, highs, seen, own):
        inside = (start - low > _APART) & (high - start > _APART)
        room &= s | inside
        clear = [
            (gap == 0.0) | (gap > _APART)
            for gap in (start - low, high - start)
        ]
        exact &= inside | (
            whole & (s | (clear[0] & clear[1] & (high - low > _APART)))
        )
    out = np.full(k.shape, np.nan)
    out[apart > _APART] = -np.inf
    out[(k == 0) & (apart < -_APART)] = 0.0
    out[(k == 0) & exact] = -1.0
    out[(k == 1) & room] = 0.0
    on = (k > 0) & exact
    out[on] = k[on] - 1.0
    return out


def total(dims: list, weights: Any, turned: tuple = ()) -> float:
    """``S``, the sum of the rows' powers by weight: ``-inf`` where some row
    cannot be at perfect dependence, ``nan`` where that is open."""
    n = np.asarray(weights, dtype=float)
    p, n = powers(dims, turned)[n > 0], n[n > 0]
    if np.isneginf(p).any():
        return -np.inf
    if np.isnan(p).any():
        return np.nan
    # (a refusal hangs on the sign, which a rounded sum of weights that are
    # not whole can miss)
    times = np.abs(p).astype(int)
    return math.fsum(np.repeat(np.copysign(n, p), times))


def windowed(dims: list) -> bool:
    """Whether some row has a truncation window, whose mass divides: then a
    likelihood that falls is not shown to."""
    return any(d["has_trunc"] for d in dims)
