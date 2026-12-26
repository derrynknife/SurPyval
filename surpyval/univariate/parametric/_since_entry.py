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


def without(data: Any, late: npt.NDArray) -> SimpleNamespace:
    """The split rows of ``data`` that a likelihood adds up, but for the rows
    ``late``. (Its windows are those of rows, not the distinct ones.)"""
    out: dict = {}
    for mask, names in (
        (data.mask_o, ("x_o", "n_o", "Z_o")),
        (data.mask_r, ("x_r", "n_r", "Z_r")),
        (data.mask_l, ("x_l", "n_l", "Z_l")),
        (data.mask_i, ("x_il", "x_ir", "n_i", "Z_i")),
        (data.truncated_mask, ("x_tl", "x_tr", "n_t", "Z_t")),
    ):
        kept = ~late[mask]
        for name in names:
            if getattr(data, name, None) is not None:
                out[name] = getattr(data, name)[kept]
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
    """The log-likelihood of the rows ``late`` of ``data``, from their entry
    on. The functions are those of the life itself, each called with ages and
    the positions of their rows."""
    # (which itself imports this module)
    from .parametric_fitter import log1mexp

    rows = onp.flatnonzero(late)
    x, c = data.x[rows], data.c[rows]
    n = data._likelihood_counts()[rows]
    entry, end = data.t[rows].T
    low, high = (x, x) if x.ndim == 1 else x.T
    # What is known of each: it lived to ``opens`` and failed by ``closes``
    # (one still running in a window that ends is to fail by that end)
    opens = onp.where(c == -1, entry, low)
    closes = onp.where(c == 1, end, high)

    def failed_by(which: npt.NDArray, since: Any, until: Any) -> Any:
        """The log chance to fail from ``since`` to ``until``, of one alive."""
        a, b, of = since[which], until[which], rows[which]
        at_a, at_b = log_sf(a, of), log_sf(b, of)
        sure = onp.isneginf(_plain(at_b))
        gap = at_a - np.where(sure, 0.0, at_b)
        # (a difference that has few digits left is the hazard times the time)
        few = ~sure & (_plain(gap) <= FEW_DIGITS * onp.abs(_plain(at_a)))
        if few.any():
            middle = onp.where(few, a + 0.5 * (b - a), a)
            gap = np.where(few, hf(middle, of) * (b - a), gap)
        return np.where(sure, 0.0, log1mexp(np.where(sure, 1.0, gap)))

    exact, ranges = c == 0, (c != 0) & onp.isfinite(closes)
    lived = ~exact & (opens > entry)
    ll: Any = 0.0
    if exact.any():
        at = log_sf(entry[exact], rows[exact])
        ll = ll + np.sum(n[exact] * (log_df(low[exact], rows[exact]) - at))
    if lived.any():
        at = log_sf(entry[lived], rows[lived])
        ll = ll + np.sum(n[lived] * (log_sf(opens[lived], rows[lived]) - at))
    if ranges.any():
        ll = ll + np.sum(n[ranges] * failed_by(ranges, opens, closes))
    ends = onp.isfinite(end)
    if ends.any():
        ll = ll - np.sum(n[ends] * failed_by(ends, entry, end))
    return ll
