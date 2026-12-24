"""The probability of a window ``(l, r]`` of time where only a share of the
units can fail, or some fail at 0, without the digits that a difference of
two CDFs loses."""

from __future__ import annotations

from typing import Any

import autograd.numpy as np
import numpy.typing as npt

#: A window below this times the larger of the two CDFs that it is the
#: difference of has lost some half of its digits, and is taken from
#: :func:`log_share_of_window`.
FEW_DIGITS = 1e-7


def log_share_of_window(
    alone: Any, xl: npt.NDArray, xr: npt.NDArray, f0: Any, p: Any
) -> Any:
    """``log P(xl < T <= xr)`` of a model in which a share ``p`` of the
    units fail in the end and ``f0`` of them at 0, from ``alone``, the log
    probability of the same window under the distribution alone.

    The window holds the mass at 0 where it opens at 0 or below and does
    not close before 0, and the units that never fail where it has no
    upper end: ``f0 [0 in it] + (1 - p) [no upper end] + (p - f0)
    exp(alone)``, each term of it positive. Where neither is held it is a
    sum of logs, which does not underflow. ``xl`` and ``xr`` are data;
    infinite where the window has no such end."""
    log_part = np.log(p - f0) + alone
    held = f0 * ((xl <= 0) & (xr >= 0)) + (1.0 - p) * (xr == np.inf)
    some = held > 0
    total = np.where(some, held, 1.0) + np.exp(np.where(some, log_part, 0.0))
    return np.where(some, np.log(total), log_part)
