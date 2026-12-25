"""The confidence bounds of a quantile, from those of a survival curve
(Brookmeyer and Crowley 1982): the times at which the curve's pointwise
interval holds ``1 - p``."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt


def quantiles_of_bounds(
    times: npt.ArrayLike,
    lower_sf: npt.ArrayLike,
    upper_sf: npt.ArrayLike,
    p: npt.ArrayLike,
) -> npt.NDArray:
    """``[lower, upper]`` for the quantile at each probability ``p``,
    from the pointwise bounds ``lower_sf`` and ``upper_sf`` of a step
    survival curve at its ``times``.

    A time enters the interval once the lower bound of the curve has
    fallen to ``1 - p``, and leaves it once the upper bound is below it.
    An end that no time reaches (the curve's bound stops above ``1 - p``,
    as censoring leaves it) is ``nan``: the interval is open there. So is
    each end at a ``p`` that is ``nan`` or outside [0, 1].

    Examples
    --------
    >>> from surpyval.utils.quantile_bounds import quantiles_of_bounds
    >>> quantiles_of_bounds(
    ...     [1, 2, 3], [0.7, 0.4, 0.1], [0.95, 0.8, 0.45], [0.5, 0.75]
    ... )
    array([[ 2.,  3.],
           [ 3., nan]])
    """
    times = np.asarray(times, dtype=float)
    lower_sf = np.asarray(lower_sf, dtype=float)
    upper_sf = np.asarray(upper_sf, dtype=float)
    p = np.atleast_1d(np.asarray(p, dtype=float))
    out = np.full((p.size, 2), np.nan)
    for i, p_i in enumerate(p):
        if not 0 <= p_i <= 1:
            continue
        with np.errstate(invalid="ignore"):
            reached = (lower_sf <= 1.0 - p_i, upper_sf < 1.0 - p_i)
        for side, hit in enumerate(reached):
            if hit.any():
                out[i, side] = times[np.argmax(hit)]
    return out


def inverted_bounds(
    sf_bound: Callable[[int, str, float], npt.ArrayLike],
    times: npt.ArrayLike,
    p: npt.ArrayLike,
    which: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The bounds on the quantile at each ``p`` of a regression whose
    predicted curves are steps at ``times``: :func:`quantiles_of_bounds`
    of ``sf_bound(k, side, alpha)``, the one-sided bound at every one of
    ``times`` on the survival of the ``k``-th covariate row (``side`` is
    ``"lower"`` or ``"upper"``), for the ``k`` that ``which`` gives each
    ``p``. ``[lower, upper]`` on a last axis for a ``"two-sided"``
    ``bound``.

    Examples
    --------
    >>> from surpyval.utils.quantile_bounds import inverted_bounds
    >>> curves = {"lower": [0.7, 0.4, 0.1], "upper": [0.95, 0.8, 0.45]}
    >>> inverted_bounds(
    ...     lambda k, side, alpha: curves[side],
    ...     [1, 2, 3], [0.5], [0], 0.05, "lower"
    ... )
    array([2.])
    """
    p = np.asarray(p, dtype=float)
    which = np.asarray(which)
    two = bound == "two-sided"
    sides = ("lower", "upper") if two else (bound,)
    unread = np.full(np.shape(times), np.nan)
    out = np.full((p.size, 2), np.nan)
    for k in np.unique(which):
        ends = {
            side: sf_bound(int(k), side, alpha_ci / 2 if two else alpha_ci)
            for side in sides
        }
        at = which == k
        out[at] = quantiles_of_bounds(
            times, ends.get("lower", unread), ends.get("upper", unread), p[at]
        )
    if two:
        return out
    return out[:, 0] if bound == "lower" else out[:, 1]
