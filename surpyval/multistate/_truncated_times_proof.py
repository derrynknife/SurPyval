r"""Constant intensities, moves at known times, and units seen only because
they reached a state by a cut-off: the log-likelihood is concave.

A unit that entered in the state :math:`g` and reached :math:`r` a time
:math:`c` or less later adds its history's likelihood, divided by the chance
of getting there in time. Where there is one way from :math:`g` to :math:`r`,
through the states :math:`1, \dots, m`, by moves of the intensities
:math:`q_1, \dots, q_m`, that chance is

.. math::
    q_1 \cdots q_m \int_{u \ge 0, \; u_1 + \dots + u_m \le c}
    e^{-\sum_k \Lambda_k u_k} \, du = q_1 \cdots q_m \, I(\Lambda) ,

:math:`\Lambda_k` the intensity of leaving state :math:`k` by any way: the sum
of the :math:`q` out of it. The history has each of these moves too, so that
their logs cancel, and with :math:`D_h` the moves seen, :math:`N_h \le D_h`
the truncated units whose way it is on, and :math:`T_k` the time spent

.. math::
    \ell(q) = \sum_h (D_h - N_h) \log q_h - \sum_k \Lambda_k T_k -
    \sum_i \log I_i(\Lambda) .

The log of an integral of exponentials of linear functions is convex (by
Hoelder's inequality), and the rest is concave in the :math:`q`. So
:math:`\ell` is, and planes prove the maximum (``maximum_proof``), where it is
not at an intensity of 0. (It can be: a single move that was made later, on
average, than halfway to the cut-off is fitted best by an intensity of 0.)

With several ways to the state, or a way back, the chance is a sum over them,
the logs of the intensities do not cancel, and this says nothing; nor with
covariates, or a move known only to lie between two times.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import expm, expm_frechet

from surpyval.utils.maximum_proof import ceiling, inverse_root


def only_way(
    frm: npt.NDArray, to: npt.NDArray, start: int, end: int
) -> "list[int] | None":
    """The moves (positions) from ``start`` to ``end`` where there is one way
    alone, of which no state can be come back to; else ``None``."""
    ways: list[list[int]] = []

    def walk(state: int, path: list[int], been: set) -> bool:
        if state == end:
            ways.append(path)
            return len(ways) < 2
        for h in np.flatnonzero(frm == state).tolist():
            into = int(to[h])
            if into in been:
                if _leads(frm, to, into, end):
                    return False
                continue
            if not walk(into, [*path, h], been | {into}):
                return False
        return True

    single = walk(start, [], {start})
    return ways[0] if single and len(ways) == 1 else None


def _leads(frm: npt.NDArray, to: npt.NDArray, start: int, end: int) -> bool:
    """Whether ``end`` can be reached from ``start``."""
    reached, todo = {start}, [start]
    while todo:
        for into in to[frm == todo.pop()].tolist():
            if into not in reached:
                reached.add(into)
                todo.append(into)
    return end in reached


def _log_chance(rates: npt.NDArray, c: float) -> tuple[float, npt.NDArray]:
    """``log I`` for the ``rates`` of leaving the states on the way, and
    minus its derivatives: the mean times in them."""
    m = rates.size
    M = np.diag(np.append(-rates, 0.0)) + np.diag(np.ones(m), 1)
    whole = expm(c * M)[0, m]
    mean = np.empty(m)
    for k in range(m):
        E = np.zeros_like(M)
        E[k, k] = c
        mean[k] = expm_frechet(c * M, E, compute_expm=False)[0, m]
    return float(np.log(whole)), mean / whole


class Reached(NamedTuple):
    """What the log-likelihood reads (the module docstring)."""

    #: ``D_h - N_h``, for each move.
    left: npt.NDArray
    #: ``T_k``, for each state.
    time: npt.NDArray
    #: How many truncated units there are, by their way and their cut-off.
    units: dict


def reached_of(data: Any) -> "Reached | None":
    """:class:`Reached` of right-truncated spells; ``None`` where the data
    are of another kind."""
    if data.tr is None or data.has_intervals:
        return None
    tm = data.tm
    frm, to = tm.from_index(), tm.to_index()
    r = int(data.reached)
    since = np.where(np.isfinite(data.tl), data.tl, 0.0)
    if np.any(since < 0):
        return None
    time = np.bincount(data.g, data.n * (data.x - since), tm.n_states)
    left = np.array(
        [
            float(data.n[(data.g == a) & (data.h == b)].sum())
            for a, b in zip(frm, to)
        ]
    )
    # Each truncated unit's way, by its first spell
    keep = frm != r
    units: dict = {}
    order = np.lexsort((data.tl, data.cluster))
    first = order[np.r_[True, np.diff(data.cluster[order]) != 0]]
    for k in first[np.isfinite(data.tr[first])].tolist():
        if data.g[k] == r:
            continue
        way = only_way(
            np.where(keep, frm, -1), np.where(keep, to, -1), int(data.g[k]), r
        )
        if way is None:
            return None
        key = (tuple(way), float(data.tr[k] - since[k]))
        units[key] = units.get(key, 0.0) + float(data.n[k])
        left[way] -= data.n[k]
    if np.any(left < 0):
        return None
    return Reached(left, time, units)


def gap_of(data: Any, rates: npt.NDArray) -> "float | None":
    """The most that the log-likelihood of right-truncated spells can be
    above its value at the ``rates``, one for each transition; ``None`` where
    that is not proven, or the data are of another kind."""
    found = reached_of(data)
    if found is None or len(found.units) > 2000 or not np.all(rates > 0):
        return None
    left, time, units = found
    tm = data.tm
    frm, H, K = tm.from_index(), rates.size, tm.n_states

    def slope(q: npt.NDArray) -> npt.NDArray:
        total = np.bincount(frm, q, K)
        stayed = np.array(time, dtype=float)
        for (way, c), n in units.items():
            on = frm[list(way)]
            stayed[on] -= n * _log_chance(total[on], c)[1]
        return np.asarray(left / q - stayed[frm])

    at = np.asarray(rates, dtype=float)
    with np.errstate(all="ignore"):
        # (by differences: it only places the points)
        J = np.empty((H, H))
        for h in range(H):
            step = np.zeros(H)
            step[h] = 1e-5 * at[h]
            J[h] = (slope(at - step) - slope(at + step)) / (2 * step[h])
        S = inverse_root(0.5 * (J + J.T))
        if S is None:
            return None
        return ceiling(slope, at, S, lambda q: bool(np.all(q > 0)))
