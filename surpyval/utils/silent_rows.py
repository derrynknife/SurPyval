r"""Rows of data that say nothing about a life, left out of a likelihood.

**Theorem.** *Let a law have* ``F(start) = 0`` *at every value of its
parameters. Then the likelihood of a unit still running at* ``start`` *is 1 at
every value, and so is that of a unit given by the interval from* ``start``
*without end.*

*Proof.* The first is ``1 - F(start)``. The second is read as the same event:
the unit outlived ``start``, and nothing is known of when it fails, or whether
it does where only a share of the units ever fail.

So a fit without the row has the same likelihood, to the last digit, and the
same best parameters. The law has to be one of which that is known: one of the
package's own whose support starts at a number, and that is not discrete. In
the formula of each of these the cumulative hazard is 0 there, whatever the
parameters. A law of the user's own can have a mass at its start (``H(x) = a +
b x``), of which such a row tells, so its rows are all left in.

A unit that is still running at age 0 has a chance of 1 under every law of
lives that start at 0, and so has one that is only known to fail at some time
after 0. With late entry, or a window that ends, a row says nothing where all
it tells is what the window says already: a unit still running at the age at
which it entered. The log-likelihood of such a row is 0 whatever the
parameters, but the derivatives of a formula at the end of the support need
not be (a Weibull's ``x ** beta`` at 0 with a shape below 1), and a proof that
holds for some kinds of rows has no use for one more kind.

:func:`telling` gives the data to a likelihood without them. Only what the
likelihood reads is changed (the rows by the kind of observation, ``x_o``,
``x_r``, ``x_l``, ``x_il``, the windows and their covariates): the rows
themselves, their counts and their weights stay, so that whatever a fit
counts, it counts as before. The data as given are its ``given``, for what a
model asks of every row, whether it says anything or not (additive hazards: a
hazard that is not below 0).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.aliases import is_own
from surpyval.utils.numeric import unique_pairs


def _start_of(dist: Any) -> float:
    """The start of the support, or minus infinity where it has none or
    moves with the parameters."""
    start = float(getattr(dist, "support", (-np.inf, np.inf))[0])
    return -np.inf if np.isnan(start) else start


def silent_rows(
    data: Any, dist: Any, offset: bool = False, zi: bool = False
) -> npt.NDArray:
    """Which rows of ``data`` (a ``SurpyvalData``) say nothing about the
    parameters of ``dist``.

    The support decides, not the number 0: a unit still running at 0 does
    tell of a Normal life. With an ``offset`` the support starts where the
    fit puts it, and a law of the user's own may have a mass there, so then
    only a row that fills its own window says nothing. With
    zeros (``zi``) a unit running at 0 did not fail at 0, which tells of
    their share. A discrete law can have a chance of its first value, and a
    unit running at that is one that did not take it.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.silent_rows import silent_rows
    >>> data = sp.SurpyvalData([0, 2, 5], c=[1, 0, 1])
    >>> silent_rows(data, sp.Weibull)
    array([ True, False, False])
    >>> silent_rows(data, sp.Normal).any()
    np.False_
    """
    return says_nothing(data.x, data.c, data.t, dist, offset, zi)


def says_nothing(
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    t: npt.ArrayLike,
    dist: Any = None,
    offset: bool = False,
    zi: bool = False,
    start: "float | None" = None,
) -> npt.NDArray:
    """:func:`silent_rows` of the rows ``x``, ``c`` and ``t``. Without a law
    ``dist`` a row says nothing where its range is as wide as its window, or
    reaches back to a ``start`` before which nothing fails, whatever the
    curve.

    Examples
    --------
    >>> from surpyval.utils.silent_rows import says_nothing
    >>> x, c = [[2, 6], [2, 5], [4, 4]], [2, 2, 1]
    >>> says_nothing(x, c, [[2, 6], [2, 6], [0, float("inf")]])
    array([ True, False, False])
    """
    x, c = np.asarray(x, dtype=float), np.asarray(c)
    entry, closes = np.asarray(t, dtype=float).T
    lead = x if x.ndim == 1 else x[:, 0]
    trail = x if x.ndim == 1 else x[:, -1]
    low = np.where(c == -1, -np.inf, lead)
    high = np.where(c == 1, np.inf, np.where(c == -1, lead, trail))
    # (a regression's is its baseline's)
    law = getattr(dist, "dist", dist)
    # (all of it the package's own: a regression that a user wrote can have a
    # hazard of its own making at the start)
    known = is_own(dist) and not offset
    if start is None:
        start = _start_of(dist) if known else -np.inf
    if getattr(law, "discrete", False):
        from_start = (low < start) | (low == -np.inf)
        # (what an interval says of its own lower end is not relied on)
        filled = from_start | ((low <= entry) & (c != 2))
    else:
        from_start = low <= start
        filled = from_start | (low <= entry)
    if zi:
        filled = filled & ~((c == 1) & (low == 0))
    return (c != 0) & (low < high) & filled & (high >= closes)


def rows_that_tell(
    dist: Any,
    rows: "tuple[Any, Any, Any, Any]",
    offset: bool = False,
    zi: bool = False,
) -> "tuple[Any, Any, Any, Any]":
    """The rows ``(x, c, n, t)`` without those that say nothing about the
    parameters of ``dist`` (:func:`silent_rows`), for what ranks the units:
    plotting positions, in which each unit counts. All of them where none
    says anything.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.utils.silent_rows import rows_that_tell
    >>> data = sp.SurpyvalData([0, 2, 5], c=[1, 0, 1], n=[30, 1, 1])
    >>> x, c, n, t = rows_that_tell(sp.Weibull, data.to_xcnt())
    >>> x, c, n
    (array([2., 5.]), array([0, 1]), array([1, 1]))
    """
    x, c, n, t = rows
    silent = says_nothing(x, c, t, dist, offset, zi)
    if not np.any(silent) or np.all(silent):
        return rows
    x, c, n, t = (np.asarray(row)[~silent] for row in rows)
    return x, c, n, t


def telling(
    data: Any, dist: Any, offset: bool = False, zi: bool = False
) -> Any:
    """``data`` for the likelihood of ``dist``, without the rows that say
    nothing (:func:`silent_rows`): ``data`` itself where there are none, or
    nothing but such rows.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.silent_rows import telling
    >>> data = sp.SurpyvalData([0, 2, 5], c=[1, 0, 1])
    >>> read = telling(data, sp.Weibull)
    >>> read.x_r, read.x
    (array([5.]), array([0., 2., 5.]))
    >>> telling(data, sp.Normal) is data
    True
    """
    silent = silent_rows(data, dist, offset, zi)
    if not np.any(silent) or np.all(silent):
        return data
    out = copy.copy(data)
    out.given = getattr(data, "given", data)
    has_Z = getattr(data, "Z", None) is not None
    for kind, times in (("r", ("x_r",)), ("l", ("x_l",)), ("i", _INTERVAL)):
        mask = getattr(data, f"mask_{kind}")
        keep = ~silent[mask]
        setattr(out, f"mask_{kind}", mask & ~silent)
        for name in (*times, f"n_{kind}"):
            setattr(out, name, getattr(data, name)[keep])
        if has_Z:
            setattr(out, f"Z_{kind}", getattr(data, f"Z_{kind}")[keep])
    keep = ~silent[data.truncated_mask]
    out.truncated_mask = data.truncated_mask & ~silent
    for name in ("x_tl", "x_tr", "n_t"):
        setattr(out, name, getattr(data, name)[keep])
    if has_Z:
        out.Z_t = data.Z_t[keep]
    if out.x_tl.size:
        out.tl_unique, out.tr_unique, inverse = unique_pairs(
            out.x_tl, out.x_tr
        )
        out.n_t_unique = np.bincount(inverse, weights=out.n_t)
    else:
        out.tl_unique = out.tr_unique = out.n_t_unique = np.array([])
    return out


_INTERVAL = ("x_il", "x_ir")
