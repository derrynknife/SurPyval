"""Units that entered late at a steep hazard, read from their entry on.

The likelihood of such a unit is its row over its window, and both hold the
survival to the entry. Its log is a huge number where the hazard is steep, and
it cancels: a unit found failed long after the others has a chance of 1. But
all rows are added first and the windows are taken off after them, and beside
a number of 1e17 the other rows are less than its last place. A Gumbel's
log-likelihood of -13.26 was reported as 0 (#2367).

So where the windows add up to a huge number (:data:`HUGE`), each unit alive at
an entry with a log survival below :data:`STEEP` has the chance of what it did
from its entry on, in which the survival to the entry is one and the same
double and goes away. Everything else is added as it was, to the last bit.
"""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from autograd.tracer import getval, isbox

from surpyval.utils.share_window import FEW_DIGITS

#: The size of the sum of the windows' logs from which their rows are looked
#: at: at 1e5 a last place is 1e-11
HUGE = 1e5
#: The log survival to an entry below which a unit is read from it on
STEEP = -1e4

#: A function of ages and of the positions of their rows
AtRows = Callable[[npt.NDArray, npt.NDArray], Any]


def _plain(value: Any) -> Any:
    """``value`` without autograd's boxes."""
    while isbox(value):
        value = getval(value)
    return value


def is_huge(windows: Any) -> bool:
    """Whether the sum of the ``windows``' logs is so large that rows
    beside it lose digits. (An infinite one is no matter of digits.)"""
    size = abs(float(_plain(windows)))
    return HUGE < size < onp.inf


def is_steep(log_sf: npt.ArrayLike) -> npt.NDArray:
    """Whether each log survival to an entry is far down the upper tail, and
    still a number."""
    at = onp.asarray(_plain(log_sf), dtype=float)
    return onp.isfinite(at) & (at < STEEP)


def _places(data: Any) -> npt.NDArray:
    """Of each row of ``data``, its place among those with a window (the
    order of ``data.x_tl``), and -1 where it has none."""
    truncated = onp.asarray(data.truncated_mask)
    return onp.where(truncated, onp.cumsum(truncated) - 1, -1)


def _which(
    places: npt.NDArray, mask: npt.NDArray, late: npt.NDArray
) -> npt.NDArray:
    """Which rows of one kind, of ``mask``, are of the windows ``late``."""
    at = places[mask]
    return (at >= 0) & late[at] if late.size else at >= 0


def split_counts(data: Any) -> Any:
    """The count of each row of ``data``, from its split rows: where a caller
    puts counts of its own there (:func:`ll_since_entry`), those. A row that
    is in no part, as it says no more than its window, counts 0."""
    kinds = ("o", "r", "l", "i")
    masks = [onp.asarray(getattr(data, f"mask_{kind}")) for kind in kinds]
    masks.append(~onp.any(masks, axis=0))
    counts = [getattr(data, f"n_{kind}") for kind in kinds]
    counts.append(onp.zeros(onp.count_nonzero(masks[-1])))
    rows = onp.concatenate([onp.flatnonzero(mask) for mask in masks])
    return np.concatenate(counts)[onp.argsort(rows)]


def without(data: Any, late: npt.NDArray) -> SimpleNamespace:
    """The split rows of ``data`` that a likelihood adds up, but for those of
    the windows ``late``. (Its windows are those of rows, not the distinct
    ones.)"""
    places = _places(data)
    gone = _which(places, onp.ones(len(places), dtype=bool), late)
    out: dict = {}
    for name, names in (
        ("mask_o", ("x_o", "n_o", "Z_o")),
        ("mask_r", ("x_r", "n_r", "Z_r")),
        ("mask_l", ("x_l", "n_l", "Z_l")),
        ("mask_i", ("x_il", "x_ir", "n_i", "Z_i")),
        ("truncated_mask", ("x_tl", "x_tr", "n_t", "Z_t")),
    ):
        mask = onp.asarray(getattr(data, name))
        kept = ~gone[mask]
        out[name] = mask[~gone]
        for of in names:
            if getattr(data, of, None) is not None:
                out[of] = getattr(data, of)[kept]
    windows = {"tl": out["x_tl"], "tr": out["x_tr"], "n_t": out["n_t"]}
    out.update({f"{name}_unique": rows for name, rows in windows.items()})
    return SimpleNamespace(**out)


def ll_since_entry(
    data: Any,
    late: npt.NDArray,
    log_df: AtRows,
    log_sf: AtRows,
    hf: AtRows,
) -> Any:
    """The log-likelihood of the rows of ``data`` that have the windows
    ``late``, from their entry on. The functions are those of the life itself,
    each called with ages and the places of their windows.

    Only the split rows of ``data`` are read (``x_o``, ``n_o``, ..., with the
    masks that say whose they are), as the likelihood reads them: a caller can
    have put counts of its own there, to take a derivative in them."""
    # (which itself imports this module)
    from ._rate_across import where_it_changes
    from .parametric_fitter import log1mexp

    places = _places(data)

    def across(low: Any, high: Any, of: npt.NDArray) -> Any:
        """The hazard from ``low`` to ``high``: that in the middle times the
        width, or its sum where it changes much on the way."""
        by_log = bool(onp.all(low > 0))
        middle, width = low + 0.5 * (high - low), high - low
        if by_log:
            middle = onp.sqrt(low) * onp.sqrt(high)
            width = middle * onp.log1p((high - low) / low)
        rough = hf(middle, of) * width
        return where_it_changes(rough, low, high, of, hf, by_log)

    def failed_by(since: Any, until: Any, of: npt.NDArray) -> Any:
        """The log chance to fail from ``since`` to ``until``, of one alive."""
        at_since, at_until = log_sf(since, of), log_sf(until, of)
        sure = onp.isneginf(_plain(at_until))
        gap = at_since - np.where(sure, 0.0, at_until)
        # (a difference that has few digits left is taken from the hazard)
        few = ~sure & (_plain(gap) <= FEW_DIGITS * onp.abs(_plain(at_since)))
        if few.any():
            found = across(since[few], until[few], of[few])
            gap = np.where(few, found[onp.maximum(few.cumsum() - 1, 0)], gap)
        return np.where(sure, 0.0, log1mexp(np.where(sure, 1.0, gap)))

    ll: Any = 0.0
    # What is known of each: it lived to the first age, and failed by the
    # second (one found failed is a range from its entry on, and one still
    # running in a window that ends a range to that end)
    for mask, first, last, n in (
        (data.mask_o, data.x_o, data.x_o, data.n_o),
        (data.mask_r, data.x_r, None, data.n_r),
        (data.mask_i, data.x_il, data.x_ir, data.n_i),
    ):
        rows = onp.flatnonzero(_which(places, mask, late))
        if not rows.size:
            continue
        of = places[mask][rows]
        n = n[rows]
        opens, entry, end = first[rows], data.x_tl[of], data.x_tr[of]
        if first is last:
            term = log_df(opens, of) - log_sf(entry, of)
            ll = ll + np.sum(n * term)
        else:
            lived = opens > entry
            if lived.any():
                at, by = of[lived], opens[lived]
                term = log_sf(by, at) - log_sf(entry[lived], at)
                ll = ll + np.sum(n[lived] * term)
            if last is not None:
                ll = ll + np.sum(n * failed_by(opens, last[rows], of))
        ends = onp.isfinite(end)
        if ends.any():
            term = failed_by(entry[ends], end[ends], of[ends])
            ll = ll - np.sum(n[ends] * term)
    return ll
