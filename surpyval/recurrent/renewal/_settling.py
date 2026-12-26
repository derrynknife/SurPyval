"""How the calculated counts of the renewal models are refined until they
stop moving."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from surpyval.recurrent.renewal._g1_counts import TOL, _apart


class NotResolved(Exception):
    """A solver reached its size limit before it resolved the process."""


def settle(
    solve: Callable[[int], np.ndarray], levels: int, tol: float = TOL
) -> tuple[np.ndarray, float]:
    """``solve(level)`` for ``level = 0, 1, ...`` until two in a row agree
    to ``tol`` at every time (relative above 1, as G1's counts are).
    Returns the last answer and the largest change it was from the one
    before: above ``tol`` if ``levels`` refinements were not enough, or a
    level met its size limit (``inf`` if there is only one answer)."""
    last = None
    change = np.inf
    for level in range(levels):
        try:
            found = solve(level)
        except NotResolved:
            if last is None and level + 1 < levels:
                continue
            break
        if last is not None:
            change = _apart(found, last)
        last = found
        if change <= tol:
            break
    if last is None:
        raise NotResolved
    return last, change
