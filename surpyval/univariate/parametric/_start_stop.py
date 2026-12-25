"""Start-stop rows read as the untruncated data they are.

A unit's time is often kept in several rows, each entering (``tl``) at the
age where the one before ended still running, as a Cox model takes it. A row
that enters at ``a`` has its likelihood divided by the chance of lasting to
``a``, and one still running at ``a`` has that chance for its likelihood, so
the two cancel, whichever units they are of. Where every row that enters late
finds one, no window is left: the data are untruncated, and what is known of
those (a proof of the maximum, or that there is none) holds.
"""

from typing import Any

import numpy as np

from surpyval.utils.surpyval_data import SurpyvalData


def joined_rows(
    dist: Any, data: SurpyvalData, offset: bool = False
) -> SurpyvalData | None:
    """The rows of ``data`` with every late entry cancelled by a row still
    running at that age, for a likelihood of ``dist`` alone: it is the same at
    every parameter. ``None`` where the data have no late entry, or some
    window would be left: only ages equal as given cancel, a unit for a unit,
    and a ``tr`` never does.

    Weighted data are left alone: their weights are scaled to sum to the
    units, and there would be fewer."""
    low = -np.inf if offset else dist.support[0]
    tl, tr = np.asarray(data.t, dtype=float).T
    late = ~(tl <= low)
    if not late.any() or data.weighted or not (tr >= dist.support[1]).all():
        return None
    x, c, n = np.array(data.x, dtype=float), np.array(data.c), data.n
    x = np.column_stack([x, x]) if x.ndim == 1 else x
    ages, which = np.unique(tl[late], return_inverse=True)
    running = np.flatnonzero(c == 1)
    place = np.searchsorted(ages, x[running, 0])
    place[place == len(ages)] = 0
    found = ages[place] == x[running, 0]
    ended, place = running[found], place[found]
    entered = np.bincount(which, n[late])
    left = np.bincount(place, n[ended], len(ages)) - entered
    if (left < 0).any():
        return None
    # A row found failed by its age failed after its entry
    since = np.where(c == -1, tl, np.maximum(x[:, 0], tl))
    x[late, 0] = since[late]
    c[late & (c == -1)] = 2
    keep = np.ones(len(c), dtype=bool)
    keep[ended] = False
    # (those still running at such an age that no entry cancels)
    more = np.column_stack([ages, ages])[left > 0]
    return SurpyvalData(
        np.concatenate([x[keep], more]),
        np.concatenate([c[keep], np.ones(len(more), dtype=c.dtype)]),
        np.concatenate([n[keep], left[left > 0].astype(n.dtype)]),
    )
