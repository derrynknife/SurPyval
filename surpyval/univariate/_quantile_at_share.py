"""The warning of a Wald bound on a quantile near an estimated share: the
share of units that can ever fail (at or past it the quantile is infinite)
or the share failed at 0 (up to it the quantile is 0) (#2013).

The Wald bound is the delta method at the estimate, so it sees one side of
the share only: past it the quantile does not move with the parameters and
the bound is a single point, and just on the other side the bound is finite,
or above 0, whatever the share's own error. The number is left as it is,
and the call warns where the probability asked for is inside the share's
own Wald interval, at the tail and on the side the bound uses.

Where the follow-up ends before the curve levels off, the data hardly bound
the share that can fail from above, and its Wald upper limit is far too low
(0.35 where the likelihood-ratio limit is 1). Past that limit the bound is
``[inf, inf]``, so there the share's likelihood-ratio limit decides
(``Share.reach``).
"""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel

#: A share this close to 0 or 1 is estimated at its bound, where its Wald
#: interval means nothing (as ``Parametric``'s repr reads ``lfp_p``).
_AT_BOUND = 1e-5

#: How many shares (a regression has one a covariate row) are written out.
_SHOWN = 3

_NAMES = {
    "limit": "the share of units that can ever fail",
    "zero": "the share of units failed at 0",
}
_MEANS = {
    "limit": (
        "the quantile is infinite at or past that share",
        "so it may be infinite at these p, or finite",
    ),
    "zero": (
        "the quantile is 0 up to that share",
        "so it may be 0 at these p, or above 0",
    ),
}


class Share(NamedTuple):
    """An estimated share and its Wald limits, one value per probability
    asked for (or one for all). ``kind`` is ``"limit"`` (the share that can
    ever fail) or ``"zero"`` (the share failed at 0); a limit is ``None``
    where the side asked for does not use it. ``reach`` is the share's upper
    limit by likelihood ratio, where a probability past ``upper`` asked for
    it: ``inf`` where the fit has none, so that every probability past the
    share is counted."""

    kind: str
    value: npt.ArrayLike
    lower: npt.ArrayLike | None
    upper: npt.ArrayLike | None
    reach: float | None = None


def _between(kind: str, p: Any, share: Any, limit: Any) -> npt.NDArray:
    """Whether ``p`` is on one side of the share's estimate and on the
    other of its ``limit``. At the estimate itself the quantile is infinite
    (``"limit"``) or 0 (``"zero"``)."""
    with np.errstate(invalid="ignore"):
        inside = (np.minimum(share, limit) < p) & (
            p < np.maximum(share, limit)
        )
        beyond = limit > share if kind == "limit" else limit < share
        return np.asarray(inside | ((p == share) & beyond))


def _flagged(
    p: npt.NDArray, share: Share, ends: npt.NDArray, bound: str
) -> npt.NDArray:
    """The probabilities at which an end of the bound (``ends``, one row a
    probability) is not to be trusted. The quantile falls as the share
    that can fail, or the share failed at 0, rises, so its upper end goes
    with the share's lower limit and its lower end with the upper. An end
    that is ``nan`` is no bound, and is not counted."""
    ends = ends.reshape(p.size, -1)
    out = np.zeros(p.size, dtype=bool)
    upper = share.upper
    if upper is not None and share.reach is not None:
        upper = np.maximum(upper, share.reach)
    for side, limit, column in (
        ("lower", upper, 0),
        ("upper", share.lower, -1),
    ):
        if bound in ("two-sided", side) and limit is not None:
            out |= _between(share.kind, p, share.value, limit) & ~np.isnan(
                ends[:, column]
            )
    return out


def _clause(
    p: npt.NDArray, share: Share, at: npt.NDArray, level: str, note: str
) -> str:
    """What the warning says of one share, at the probabilities ``at``."""

    def column(v: Any) -> npt.NDArray:
        # (a limit not asked for, or nan, is not written: rows are compared)
        a = np.asarray(-1.0 if v is None else v, dtype=float)
        return np.broadcast_to(np.where(np.isnan(a), -1.0, a), p.shape)

    table = np.column_stack(
        [column(share.value), column(share.lower), column(share.upper)]
    )[at]
    asked = p[at]
    rows, first = np.unique(table, axis=0, return_index=True)
    said = []
    edge = False
    for row in rows[np.argsort(first)][:_SHOWN]:
        value, low, high = (float(v) for v in row)
        same = np.all(table == row, axis=1)
        ps = sorted({float(f"{v:.6g}") for v in asked[same]})
        if share.lower is not None and share.upper is not None:
            interval = f"{level} interval {low:.3g} to {high:.3g}"
        elif share.lower is not None:
            interval = f"one-sided {level} lower limit {low:.3g}"
        else:
            interval = f"one-sided {level} upper limit {high:.3g}"
        text = f"at p = {ps}, estimate {value:.3g}, {interval}"
        if share.reach is not None:
            text += (
                f", but by likelihood ratio up to {share.reach:.3g}"
                if np.isfinite(share.reach)
                else ", which can fall far short where the follow-up "
                "ends early, and this fit has no confirmed likelihood-ratio "
                "limit"
            )
        if min(value, 1.0 - value) < _AT_BOUND:
            edge = True
            text += (
                ", which means little with the estimate at its bound of "
                f"{round(value)}"
            )
        said.append(text)
    if len(rows) > _SHOWN:
        said.append(f"and {len(rows) - _SHOWN} more such shares")
    rule, so = _MEANS[share.kind]
    if edge:
        so = "and that interval cannot say on which side of it these p are"
    are = "may be" if share.reach == np.inf else "are"
    return (
        f"{_NAMES[share.kind]}{note} is itself estimated, and these p {are} "
        f"within its own error ({'; '.join(said)}): {rule}, {so}"
    )


def warn_quantile_at_share(
    p: npt.ArrayLike,
    ends: npt.ArrayLike,
    shares: list[Share],
    alpha_ci: float,
    bound: str,
    instead: Any,
    note: str = "",
) -> None:
    """Warn, once, where a Wald bound on the quantile at ``p`` (``ends``)
    is not to be trusted for the error of one of ``shares``. ``instead()``
    gives what to use, as a sentence, or ``None``: it is asked only where
    there is something to warn about. ``note`` follows the share's name."""
    p = np.asarray(p, dtype=float).reshape(-1)
    ends = np.asarray(ends, dtype=float)
    level = f"{100 * (1 - alpha_ci):g}%"
    clauses = []
    for share in shares:
        at = _flagged(p, share, ends, bound)
        if at.any():
            clauses.append(_clause(p, share, at, level, note))
    if not clauses:
        return
    text = (
        "The Wald bound on the quantile is not to be trusted at every p "
        f"asked for: {'. Also, '.join(clauses)}. The Wald bound does not "
        "allow for that."
    )
    use = instead()
    if use:
        text += f" {use}"
    warnings.warn(text, UserWarning, stacklevel=caller_stacklevel())
