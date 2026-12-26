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

#: How many units in the last place apart two ages can be and be the same age:
#: a start typed as 0.3 and a stop worked out as 0.1 * 3 differ by one. (The
#: log-likelihood moves by the hazard times that, less than its own rounding.)
_ULPS = 8


def joined_rows(
    dist: Any, data: SurpyvalData, offset: bool = False
) -> SurpyvalData | None:
    """The rows of ``data`` with every late entry cancelled by a row still
    running at that age, for a likelihood of ``dist`` alone: it is the same at
    every parameter. ``None`` where the data have no late entry, or some
    window would be left: only the same age cancels (within ``_ULPS``), a unit
    for a unit, and a ``tr`` never does.

    Weighted data are left alone: their weights are scaled to sum to the
    units, and there would be fewer."""
    low = -np.inf if offset else dist.support[0]
    tl, tr = np.asarray(data.t, dtype=float).T
    late = ~(tl <= low)
    if not late.any() or data.weighted or not (tr >= dist.support[1]).all():
        return None
    x, c, n = np.array(data.x, dtype=float), np.array(data.c), data.n
    x = np.column_stack([x, x]) if x.ndim == 1 else x
    running = np.flatnonzero(c == 1)
    one = tl[late][0]
    if not np.any(np.abs(x[running, 0] - one) <= _ULPS * np.spacing(abs(one))):
        # (most data with late entries end here)
        return None
    # The ages of the entries, then of the rows still running, each numbered
    # by the age it is
    ages = np.concatenate([tl[late], x[running, 0]])
    order = np.argsort(ages)
    risen = np.diff(ages[order], prepend=-np.inf)
    first = risen > _ULPS * np.spacing(np.abs(ages[order]))
    number = np.empty(len(ages), dtype=int)
    number[order] = np.cumsum(first) - 1
    entry, end = number[: late.sum()], number[late.sum() :]
    entered = np.bincount(entry, n[late], first.sum())
    left = np.bincount(end, n[running], first.sum()) - entered
    if (left < 0).any():
        return None
    # A row found failed by its age failed after its entry
    since = np.where(c == -1, tl, np.maximum(x[:, 0], tl))
    x[late, 0] = since[late]
    c[late & (c == -1)] = 2
    keep = np.ones(len(c), dtype=bool)
    keep[running[entered[end] > 0]] = False
    # (those still running at such an age that no entry cancels)
    more = (left > 0) & (entered > 0)
    at = ages[order][first][more]
    if not keep.any() and not len(at):
        # (each row entered at the age it was last seen running)
        return None
    return SurpyvalData(
        np.concatenate([x[keep], np.column_stack([at, at])]),
        np.concatenate([c[keep], np.ones(len(at), dtype=c.dtype)]),
        np.concatenate([n[keep], left[more].astype(n.dtype)]),
    )
