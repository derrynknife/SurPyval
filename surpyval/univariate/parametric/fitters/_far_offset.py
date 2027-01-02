"""Whether the answer of a fit by spacings or by least squares has an offset
that falls without bound.

As its offset falls a family with one tends to a law without: a Weibull to a
Gumbel, a LogNormal to a Normal. Where that law fits better than every member
there is no best offset, and a search ends wherever the measure has become too
level to follow. It can pass for a peak there: an ExpoWeibull by spacings
ended at an offset of -1.1e5, for ages of 1 to 12, without a word.

So an answer far below the data is held against the best one with the offset
ten times as far. With ``r`` the distance to the offset in ranges of the ages
the measure (the lower the better) is, along its best members, about the
limit's plus ``a / r``. Where ``a`` is above 0 the member ten times as far is
better by ``0.9 a / r``, and past a best offset it is worse.
It is one more fit, and only of an answer that far.

An answer can be beaten there because it is poor, and not as there is no best
offset: a search by least squares stopped 137 ranges down, and a member a tenth
of a range below the first failure was better than any far one. So before it is
said that the offset falls, some near the data are looked at too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from surpyval.utils.no_maximum import (
    estimates_only_active,
    maximum_warnings_quiet,
    quiet_maximum_warnings,
)
from surpyval.utils.warnings import ignoring_warnings

if TYPE_CHECKING:
    from ..parametric import Parametric

#: How far below the first failure, in ranges of the ages, an offset is before
#: it is asked whether one further down is better
_FAR = 3.0

#: And how far before one as good is enough: the measure is then level to the
#: digits that are left. Nearer it can be level for another reason (a Gompertz
#: by spacings can have the same measure at every offset)
_VERY_FAR = 100.0

#: From here on no further one is looked at. A best offset is better than the
#: limit by ``a / 2r`` at most, which the digits that are lost by then hide
_BEYOND = 1e5

#: How much better a further one is to be, over the measure's size
_BETTER = 1e-9

#: How much further that one is
_FURTHER = 10.0

#: Those near the data, in ranges of the ages
_NEAR = (0.1, 1.0, 2.5)

#: What :func:`far_offset` finds
FALLS, STOPPED_SHORT = "falls", "stopped short"


def far_offset(model: "Parametric", gamma: float, reached: float) -> str:
    """What is wrong with the fit of ``model`` by its own method that ended at
    the offset ``gamma``, with its measure at ``reached`` (the lower the
    better). :data:`FALLS` where that is far below the data and less good than
    the best fit with an offset further down, or very far and no better;
    :data:`STOPPED_SHORT` where that is so, but one near the data is better
    than both; else ``""``. Not asked where nobody is told: in a bootstrap's
    refits, or in a fit that another makes on its way.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric.fitters._far_offset import (
    ...     far_offset,
    ... )
    >>> x = [3, 5, 6, 8, 9, 13, 21]
    >>> model = surv.Weibull.fit(x, offset=True, how="MPS")
    >>> far_offset(model, model.gamma, model.res.fun)
    ''
    """
    if not model.offset or maximum_warnings_quiet() or estimates_only_active():
        return ""
    held = dict(getattr(model.fitting_info["const"], "fixed", None) or {})
    ages = np.asarray(model.surv_data.x, dtype=float)
    ages = ages[np.isfinite(ages)]
    first = model.bounds[0][1]
    if "gamma" in held or first is None or not ages.size:
        return ""
    wide = float(np.ptp(ages))
    if not (wide > 0 and np.isfinite(reached)):
        return ""
    far = (float(first) - float(gamma)) / wide
    if not far > _FAR:
        return ""

    def best_at(ranges: float) -> float:
        """The measure of the best fit with the offset so far down."""
        at = {**held, "gamma": float(first) - ranges * wide}
        with np.errstate(all="ignore"), ignoring_warnings():
            with quiet_maximum_warnings():
                try:
                    fit: Any = model.dist._fit_from_surpyval_data(
                        model.surv_data,
                        how=model.method,
                        offset=True,
                        fixed=at,
                    )
                    value = float(fit.res.fun)
                except (ValueError, ArithmeticError, TypeError):
                    return np.inf
        return value if np.isfinite(value) else np.inf

    size = max(1.0, abs(reached))
    least = reached
    if far <= _BEYOND:
        further = best_at(_FURTHER * far)
        # (an age less a far offset has lost digits, and with them the measure)
        lost = 100.0 * float(np.finfo(float).eps) * far
        room = lost if far > _VERY_FAR else -_BETTER
        if not further <= reached + room * size:
            return ""
        least = min(further, reached)
    near = min(best_at(ranges) for ranges in _NEAR)
    return STOPPED_SHORT if near < least - _BETTER * size else FALLS
