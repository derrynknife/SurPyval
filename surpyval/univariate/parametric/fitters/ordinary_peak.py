"""Whether a fit below a limit law of its family is at an ordinary peak, or
is a search that stopped on its way to that law.

Both can pass the checks of a maximum, as the slope next to a limit is as
small as at a peak. What tells them apart is the gain that one Newton step
promises, ``g' H^-1 g / 2``. At a peak it is nothing but what the search left.
On the way to a limit the log-likelihood is short of it by about ``e^-s`` or
``s^-k`` at a distance ``s``, and the step promises a half of that, or
``k / (2 (k + 1))`` of it: a fixed part of all that is missing. And a search
can stop where the log-likelihood is level, as it is for every member whose
failures all come between two inspections: that is no peak either.
"""

from typing import Any

import numpy as np

#: The part of the distance to the limit that a step may promise at a peak
_PART = 0.01
#: What a search can leave at a peak: at some 220 fits that were peaks a step
#: promised 1e-8 at most, and at two that were none, far below the limit, 5e-5
#: and 4e-4
_LEFT = 3e-8, 1e-6
#: The least second derivative at a peak, by the log of a parameter: with less,
#: a parameter e times as large is as likely to some 1e-5
_LEVEL = 1e-5
_STEP = 1e-3


def _runs_off_with_the_share(
    value: Any, logs: Any, at: float, p: float
) -> bool:
    """Whether a parameter e times as large or as small is as likely when the
    share that never fails, all but 0, changes as much with it: a Gamma whose
    shape falls to 0 as the share goes to 1 has the chance of a failure by any
    age fixed, and looks like a peak while the share is held."""
    for i in np.flatnonzero(logs):
        for by, never in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            moved = np.zeros(logs.size)
            moved[i] = by
            share = 1 - (1 - p) * np.exp(never)
            if value(moved, share) < at + _LEVEL:
                return True
    return False


def is_ordinary_peak(
    dist: Any, data: Any, params: Any, f0: float, p: float, below: float
) -> bool:
    """Whether the log-likelihood of ``dist`` with the limited share ``p`` and
    the zeros ``f0`` has a peak at ``params``, ``below`` a limit law.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric.fitters.ordinary_peak import (
    ...     is_ordinary_peak,
    ... )
    >>> model = surv.Gamma.fit([4, 7, 9, 12, 15], c=[1, 0, 0, 0, 0])
    >>> fit = model.dist, model.surv_data
    >>> is_ordinary_peak(*fit, model.params, 0.0, 1.0, 0.1)
    True
    >>> is_ordinary_peak(*fit, 1.1 * model.params, 0.0, 1.0, 0.1)
    False
    """
    values = np.asarray(params, dtype=float)
    ages = np.abs(np.asarray(data.x, dtype=float))
    width = 1.0 / float(np.max(ages[np.isfinite(ages)]))
    logs = np.array([low == 0 for low, _ in dist.bounds])
    if np.any(values[logs] <= 0):
        return False
    # (a share of 1 is an end of its range, where only the slope counts)
    whole = p > 1 - 1e-6
    size = values.size + (not whole)

    def value(by: Any, share: float = p) -> float:
        own = by[: values.size]
        moved = np.where(logs, values * np.exp(own), values + width * own)
        if not whole:
            share = 1 / (1 + (1 - p) / p * np.exp(-by[-1]))
        return float(dist._neg_ll_func(data, *moved, 0.0, f0, share))

    with np.errstate(all="ignore"):
        at = value(np.zeros(size))
        # (a slope that is too small to be seen from next to 1 is from further)
        less = [value(np.zeros(size), p - by) for by in (1e-6, 1e-4, 1e-3)]
        if whole and min(less) < at - 1e-12 * abs(at):
            return False
        if whole and p < 1 and _runs_off_with_the_share(value, logs, at, p):
            return False
        moves = _STEP * np.eye(size)
        up = np.array([value(m) for m in moves])
        down = np.array([value(-m) for m in moves])
        slope = (up - down) / (2 * _STEP)
        bend = np.diag(up + down - 2 * at) / _STEP**2
        for i in range(size):
            for j in range(i):
                both, apart = moves[i] + moves[j], moves[i] - moves[j]
                cross = value(both) + value(-both)
                cross -= value(apart) + value(-apart)
                bend[i, j] = bend[j, i] = cross / (4 * _STEP**2)
    if not (np.all(np.isfinite(bend)) and np.all(np.isfinite(slope))):
        return False
    if np.min(np.linalg.eigvalsh(bend)) <= _LEVEL:
        return False
    gain = 0.5 * float(slope @ np.linalg.solve(bend, slope))
    return gain <= min(max(_PART * below, _LEFT[0]), _LEFT[1])
