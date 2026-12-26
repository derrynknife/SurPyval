r"""Whether the likelihood of a Beta4, whose support ``[a, b]`` is estimated,
has an upper limit, on rows of every kind (no truncation), with any counts or
weights.

**It has none exactly when** some failure is at a known age and

- no row's range ends before the first such age ``x_1``, or
- no row's range begins after the last one.

*Without end.* In the first case take ``alpha < n_1 / (n_1 + m)``, ``n_1`` the
failures at ``x_1`` and ``m`` the other rows whose range ends at it; ``beta =
1``; ``b`` past every age; and ``a = x_1 - d``. As ``d`` falls to 0 each of the
``n_1`` adds ``(alpha - 1) log d`` and a constant, each of the ``m`` adds
``alpha log d`` and a constant, and every other row tends to a finite number
(its range holds ages between ``x_1`` and ``b``). The sum is ``((alpha - 1) n_1
+ alpha m) log d``, which grows without end. The second case is its mirror
image. ∎

*With one.* Otherwise some row's range ends at an age ``e`` before ``x_1``, and
some begins at an age ``s`` after the last failure at a known age. Their
chances are above 0 only if ``a < e`` and ``b > s``. So every failure at a
known age is at least ``h > 0`` from either end, ``h`` read from the data. The
other rows add at most 0, and a failure at ``x``:

- with both shapes below 1, the density is convex: its mean over ``[x - h, x +
  h]`` is at least its value at ``x``, so that is at most ``1 / (2 h)``;
- with ``alpha < 1 <= beta`` it falls all the way: at most ``1 / h`` (and with
  ``beta < 1 <= alpha`` it rises);
- with both at least 1 it is log-concave. A density of height ``M`` somewhere
  falls away from its peak as ``e^{-D M / 2}`` for ``D > 2 / M``, so one of the
  two rows costs at least ``(s - e) M / 4``, less a constant, against a gain of
  ``log M`` a failure.

Failures at no known age add at most 0 each. ∎

So with failures at known ages alone, or with units still running or units
found failed beside them, there is never a maximum: a fit with both ends away
from the data is a peak of its own, and can only be the highest of the members
whose shapes are both at least 1."""

from __future__ import annotations

from typing import Any

import numpy as np


def unbounded(start: Any, end: Any) -> str | None:
    """Which end of the support the likelihood grows without limit at, ``"a"``
    or ``"b"``, for rows whose ranges of ages are ``start`` to ``end`` (equal
    for a failure at a known age, infinite for an open side); ``None`` where
    it has an upper limit."""
    start, end = (np.asarray(v, dtype=float) for v in (start, end))
    exact = start == end
    if not exact.any():
        return None
    if np.min(end) >= np.min(start[exact]):
        return "a"
    if np.max(start) <= np.max(start[exact]):
        return "b"
    return None
