"""The probability of a window ``(l, r]`` of time where only a share of the
units can fail, or some fail at 0, without the digits that a difference of
two CDFs loses, and that of being alive, ``(l, inf)``, without those that 1
less a CDF does."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy.typing as npt

import surpyval.utils.boxed_numpy as np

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


def log_alive(
    alive: Any,
    few: npt.NDArray,
    log_sf: Callable[..., Any],
    x: Any,
    early: Any,
    f0: Any,
    p: Any,
) -> Any:
    """``log alive``, the log of the probability of being alive at the times
    ``x``, where a ``few`` of it are below ``FEW_DIGITS``.

    ``alive`` is ``1 - f0 - (p - f0) F(x)`` in doubles, and ``F`` is rounded
    next to 1. With ``1 - p`` and the survival at 1e-15 no digit was left of
    it, and a likelihood of 37 units censored there was 0.11 too high. Those
    are taken from ``(1 - p) + (p - f0) exp(log_sf(x))`` (and ``f0`` where
    ``early``, before the mass at 0), a sum of positive terms, and the
    others as they are."""
    # (one of these times stands in for each of the others)
    at = np.where(few, np.arange(len(few)), np.flatnonzero(few)[0])
    opens = np.where(early, -1.0, 1.0) * np.ones(len(few))
    shared = log_share_of_window(log_sf(x[at]), opens[at], np.inf, f0, p)
    return np.where(few, shared, np.log(np.where(few, 1.0, alive)))
