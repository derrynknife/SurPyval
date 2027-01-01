"""A Weibull with an offset fitted by product of spacings to units seen
through windows: whether the fit is the best of all with a shape of 1 or more,
or which limit is better than all of them.

The product is the likelihood of made up rows, each in the window of its unit
(``spacings_in_a_window``), for a law with an offset as for any other
(Theorem 6a of ``docs/proofs/direct_moments_and_spacings.rst``). So what is
found of the likelihood of such rows (:mod:`.offset_windows_best`) is found of
the product: :func:`check` is the answer to ``model.maximum_check()``, and
:func:`nearest_best` what a fit asks where its search ended at no peak, or at
one with a shape below 1, beside which a higher one can lie.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum import quiet_maximum_warnings
from surpyval.utils.warnings import ignoring_warnings

from ..._other_theorems import OFFSET_IN_WINDOWS
from .concave import family_of
from .offset_verdict import check_in_windows
from .offset_windows_best import (
    IN_A_FIT,
    LIMITS,
    best_in_windows,
    is_windowed,
)
from .spacings_in_a_window import Measured, log_product

#: Logs of the product that differ by less than this share are the same
_SAME = 1e-9


def is_taken(dist: Any, spaced: Measured) -> bool:
    """Whether the best offset Weibull is looked for on the made up rows of
    ``spaced``.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     offset_spacings_windows as offsets,
    ... )
    >>> from surpyval.univariate.parametric.fitters.spacings_in_a_window import (  # noqa: E501
    ...     measured,
    ... )
    >>> data = sp.SurpyvalData([12, 15, 17, 21], tl=10)
    >>> split = {"x": data.x, "c": data.c, "n": data.n, "t": data.t}
    >>> spaced = measured(sp.Weibull, split, True)
    >>> offsets.is_taken(sp.Weibull, spaced)
    True
    >>> offsets.is_taken(sp.LogNormal, spaced)
    False
    """
    if family_of(dist) != "Weibull_" or spaced.seen_whole:
        return False
    return is_windowed(spaced.rows)


def check(dist: Any, spaced: Measured, at: npt.NDArray) -> MaximumCheck:
    """What is known of a fit ``at`` an offset, a scale and a shape, where
    :func:`is_taken`.

    Examples
    --------
    >>> import surpyval as sp
    >>> x = [12, 13, 15, 16, 17, 19, 21, 24, 28]
    >>> model = sp.Weibull.fit(x, tl=10, offset=True, how="MPS")
    >>> check = model.maximum_check()
    >>> check.status, check.region
    ('proven', 'all offset Weibulls with a shape (beta) of 1 or more')
    """
    # (the units that are left out, as theirs is their whole window, have to
    # fail after the offset as well)
    said = check_in_windows(
        dist, spaced.rows, 1.0, np.asarray(at), spaced.window[1]
    )
    of = "window" if spaced.shared else "units' windows"
    why = (
        f"the product of spacings is the likelihood of rows seen in the {of};"
        f" {said.why}"
    )
    by = f"{OFFSET_IN_WINDOWS}; {said.theorem}" if said.theorem else ""
    return replace(said, why=why, theorem=by)


class Nearest(NamedTuple):
    """What :func:`nearest_best` found: the offset, the scale and the shape of
    a Weibull that spaces the data better than the fit, or ``towards``, the
    limit that none with a shape of 1 or more reaches, where the fit is not
    above it."""

    params: "npt.NDArray | None" = None
    towards: "str | None" = None


def nearest_best(dist: Any, spaced: Measured, at: npt.NDArray) -> Nearest:
    """Whether another Weibull spaces the data better than the one ``at`` an
    offset, a scale and a shape, where a search ended: the best with a shape
    of 1 or more, and, where shapes below 1 can be better than those, the one
    where the maximum-likelihood fit of the made up rows ends.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     offset_spacings_windows as offsets,
    ... )
    >>> from surpyval.univariate.parametric.fitters.spacings_in_a_window import (  # noqa: E501
    ...     measured,
    ... )
    >>> x = [12, 13, 15, 16, 17, 19, 21, 24, 28]
    >>> data = sp.SurpyvalData(x, tl=10)
    >>> split = {"x": data.x, "c": data.c, "n": data.n, "t": data.t}
    >>> spaced = measured(sp.Weibull, split, True)
    >>> at = np.array([11.0, 9.0, 0.8])
    >>> found = offsets.nearest_best(sp.Weibull, spaced, at)
    >>> bool(found.params[2] > 1), found.towards
    (True, None)
    """
    rows = spaced.rows

    def level(params: npt.NDArray) -> float:
        return log_product(dist, rows, params[1:], float(params[0]))

    found: list = []
    own, below, towards = level(at), at[2] < 1.0, None
    best = best_in_windows(dist, rows, 1.0, IN_A_FIT, spaced.window[1])
    if best is not None and best.settled:
        # (no more than what rounding adds)
        higher = own <= best.level + _SAME * max(1.0, abs(best.level))
        if best.params is not None and best.params[2] > 1.0:
            found.append(np.asarray(best.params, dtype=float))
        elif higher and best.name in ("Exponential", "Weibull"):
            # (a slope is left at a shape of 1: one below it is better)
            below = True
        elif higher:
            towards = f"a {LIMITS[best.name]}"
    if below:
        found += _by_likelihood(dist, rows)
    if found:
        levels = [level(params) for params in found]
        k = int(np.argmax(levels))
        ahead = own
        if best is not None and towards is not None:
            ahead = max(own, best.level)
        if levels[k] > ahead + _SAME * max(1.0, abs(ahead)):
            return Nearest(found[k])
    return Nearest(None, towards)


def _by_likelihood(dist: Any, rows: Any) -> "list[npt.NDArray]":
    """Where a maximum-likelihood fit of the made up rows ends, if it does at
    a peak."""
    try:
        with ignoring_warnings(), quiet_maximum_warnings():
            fit = dist._fit_from_surpyval_data(rows, how="MLE", offset=True)
    except (ValueError, ArithmeticError):
        return []
    if fit.maximum == "no finite maximum":
        return []
    return [np.array([fit.gamma, *fit.params], dtype=float)]
