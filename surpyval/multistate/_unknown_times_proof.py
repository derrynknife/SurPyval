r"""Constant intensities where some moves are known only to lie between two
times: a ceiling on the likelihood over every value of them.

A unit adds the intensity of each move that it made, and :math:`e^{-\Lambda_r
T_r}` for the time :math:`T_r` spent in each state :math:`r`, :math:`\Lambda_r`
the intensity of leaving it by any way. Where a move from :math:`r` to
:math:`s` was at a time :math:`u` not known, in :math:`(a, a + w]`, that is
integrated over :math:`u`, which ends the time in :math:`r` and starts that in
:math:`s`. The intervals of a unit do not overlap (``ParametricMultiState``
refuses such), so each :math:`u` is on its own, and with :math:`\Lambda_s = 0`
for a state never left

.. math::
    \ell = \sum_h D_h \log \pi_h + \sum_r (D_r \log \Lambda_r - \Lambda_r
    B_r) + \sum_k K_k(\Lambda_{r_k} - \Lambda_{s_k}), \qquad
    K_k(\kappa) = \log \int_0^{w_k} e^{-\kappa v} \, dv ,

:math:`\pi_h` the share of the moves out of a state that are by way
:math:`h`, :math:`D` counts of moves and :math:`B_r` known times. The first sum
is highest at the shares seen (Gibbs' inequality). In the rest
:math:`\log \Lambda` is concave, and :math:`K` is convex, with a second
derivative, the variance of an Exponential cut off at :math:`w`, of at most
:math:`w^2 / 12` (:mod:`._illness_proof`). It can have two peaks: a short stay
in one state and a long one in the next, or the other way about, can both
explain a move seen only at the ends of a long interval (a case is in the
tests).

**A ceiling over a box** of the :math:`\Lambda_r` with the middle :math:`c` and
the half widths :math:`\rho` is thus the value at the middle, :math:`\sum_r
|\nabla_r| \rho_r`, and :math:`\sum_k (\rho_{r_k} + \rho_{s_k})^2 w_k^2 / 24`.

**Any box**: with :math:`T_r` the least time that the units can have spent in
:math:`r`, the likelihood is at most :math:`\sum_r (D_r \log \Lambda_r -
\Lambda_r T_r) + \sum_k \log w_k`, each term of which is highest at
:math:`D_r / T_r`, or the end of the box nearest to it. Where every
:math:`T_r` is above 0 this falls without end as an intensity grows, or falls
to 0, so there is a maximum. Where one is 0 nothing is said.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN

#: The most boxes looked at before the proof is given up, and at once.
_MOST, _AT_ONCE = 300_000, 4096


class Times(NamedTuple):
    """What the likelihood reads (the module docstring), for the states that
    are left, in turn."""

    moves: npt.NDArray  # D_r
    known: npt.NDArray  # B_r
    least: npt.NDArray  # T_r
    #: The intervals: how many of each, their width, and 1 for the state left
    #: and -1 for that moved into, a column for each of the states
    n: npt.NDArray
    width: npt.NDArray
    turn: npt.NDArray


def _cut_off(kappa: npt.NDArray, w: npt.NDArray) -> tuple:
    """``K`` and minus its derivative, the mean of ``v``."""
    y = kappa * w
    a = np.abs(y)
    small = a < 1e-3
    a_ = np.where(small, 1.0, a)
    whole = np.where(
        small,
        1.0 - a / 2 + a**2 / 6 - a**3 / 24 + a**4 / 120,
        -np.expm1(-a_) / a_,
    )
    mean = np.where(
        small,
        0.5 - a / 12 + a**3 / 720,
        1.0 / a_ - np.exp(-a_) / -np.expm1(-a_),
    )
    # (from the end at which the exponential is highest)
    value = np.log(w * whole) + np.maximum(-y, 0.0)
    return value, w * np.where(y < 0, 1.0 - mean, mean)


def log_likelihood(d: Times, rate: npt.NDArray) -> tuple:
    """The log-likelihood but for the shares, and its slope, at each row of
    ``rate`` (points, states)."""
    kappa = rate @ d.turn.T
    value, mean = _cut_off(kappa, d.width[None, :])
    with np.errstate(divide="ignore"):
        out = np.log(rate) @ d.moves - rate @ d.known + value @ d.n
        slope = d.moves / rate - d.known - (mean * d.n) @ d.turn
    return out, slope


def shortfall(d: Times, rate: npt.NDArray) -> "float | None":
    """The most that the log-likelihood can be above its value at the
    intensities ``rate``, but for the shares; ``None`` where that is not
    proven to be within 1e-6."""
    rate = np.asarray(rate, dtype=float)
    if not (np.all(d.least > 0) and np.all(d.moves > 0)):
        return None
    if not (np.all(rate > 0) and np.all(np.isfinite(rate))):
        return None
    level = float(log_likelihood(d, rate[None])[0][0])
    size = 1.0 + float(d.moves.sum() + d.n.sum() + rate @ np.abs(d.known))
    rounding = 1e2 * np.finfo(float).eps * (size + abs(level))
    room = PROVEN_WITHIN - rounding
    widths = float(d.n @ np.log(d.width))
    best = d.moves / d.least
    ends = [
        np.concatenate([[0.0], r * np.exp([-3.0, 0.0, 3.0]), [np.inf]])
        for r in rate
    ]
    at = np.meshgrid(*[np.arange(4)] * rate.size)
    lo = np.column_stack([e[np.ravel(k)] for e, k in zip(ends, at)])
    hi = np.column_stack([e[np.ravel(k) + 1] for e, k in zip(ends, at)])
    worst, used = 0.0, 0
    while len(lo):
        used += len(lo)
        if used > _MOST:
            return None
        a, b = lo[-_AT_ONCE:], hi[-_AT_ONCE:]
        lo, hi = lo[:-_AT_ONCE], hi[:-_AT_ONCE]
        with np.errstate(divide="ignore", invalid="ignore"):
            peak = np.clip(best, a, b)
            top = np.log(peak) @ d.moves - peak @ d.least + widths
            ended = np.all(np.isfinite(b), axis=1)
            c, half = 0.5 * (a + b)[ended], 0.5 * (b - a)[ended]
            value, slope = log_likelihood(d, c)
            more = (half @ np.abs(d.turn).T) ** 2 @ (d.n * d.width**2 / 24.0)
            top[ended] = np.minimum(
                top[ended], value + np.sum(np.abs(slope) * half, axis=1) + more
            )
        above = top - level
        fine = above <= np.where(ended, room, -rounding)
        worst = max(worst, float(np.max(above[fine], initial=0.0)))
        a, b = a[~fine], b[~fine]
        if not len(a):
            continue
        wide = np.where(
            np.isinf(b), np.inf, (b - a) / np.maximum(a, 1e-3 * rate)
        )
        k, row = np.argmax(wide, axis=1), np.arange(len(a))
        left, right = a[row, k], b[row, k]
        if np.any(right - left < 1e-11 * rate[k]):
            return None
        middle = np.where(np.isinf(right), 4.0 * left, 0.5 * (left + right))
        upper, lower = b.copy(), a.copy()
        upper[row, k] = lower[row, k] = middle
        lo = np.concatenate([lo, a, lower])
        hi = np.concatenate([hi, upper, b])
    return worst + rounding


def times_of(data: Any, lik: Any, states: npt.NDArray) -> Times:
    """What the likelihood of the spells ``data`` reads of the ``states``
    (positions) that are left; ``lik`` their ``IntervalLikelihood``, which
    has linked them."""
    R = states.size
    column = np.full(data.tm.n_states, -1)
    column[states] = np.arange(R)
    here = column[data.g] >= 0
    moved = here & (data.h >= 0)
    interval = data.interval
    low = data.x if data.xl is None else data.xl
    g = column[data.g]
    moves = np.bincount(g[moved], data.n[moved], R)
    known, least = np.zeros(R), np.zeros(R)
    # Each spell's start and end: known, or the start of the interval
    linked = lik.prev >= 0
    entry = np.where(np.isfinite(data.tl), np.maximum(data.tl, 0.0), 0.0)
    begins = np.where(linked, low[lik.prev], entry)
    latest = np.where(linked, data.x[lik.prev], entry)
    ends = np.where(interval, low, data.x)
    np.add.at(known, g[here], (data.n * (ends - begins))[here])
    np.add.at(least, g[here], (data.n * np.maximum(ends - latest, 0.0))[here])
    rows = np.flatnonzero(here & interval)
    into = column[data.h[rows]]
    turn = np.zeros((rows.size, R))
    turn[np.arange(rows.size), g[rows]] = 1.0
    ahead = np.flatnonzero(into >= 0)
    turn[ahead, into[ahead]] -= 1.0
    # A unit moved into a state it can leave, of which no more was seen, was
    # there until the interval's end
    tail = ahead[lik.succ[rows[ahead]] < 0]
    width = (data.x - low)[rows]
    np.add.at(known, into[tail], (data.n[rows] * width)[tail])
    key = np.column_stack([width, turn])
    key, which = np.unique(key, axis=0, return_inverse=True)
    return Times(
        moves,
        known,
        least,
        np.bincount(np.ravel(which), data.n[rows], len(key)),
        key[:, 0],
        key[:, 1:],
    )


def gap_of(
    data: Any, lik: Any, which: npt.NDArray, rates: npt.NDArray
) -> "float | None":
    """The most that the factor of the likelihood of spells that is of the
    transitions ``which`` (positions, with every way out of the states they
    leave, and out of those that their intervals lead to) can be above its
    value at the ``rates``, the same for every unit; ``None`` where that is
    not proven."""
    frm = data.tm.from_index()[which]
    to = data.tm.to_index()[which]
    states = np.unique(frm)
    if states.size > 3:
        return None
    seen = np.array(
        [
            float(data.n[(data.g == a) & (data.h == b)].sum())
            for a, b in zip(frm, to)
        ]
    )
    if not (np.all(seen > 0) and np.all(rates > 0)):
        return None
    total = np.array([rates[frm == s].sum() for s in states])
    at = np.searchsorted(states, frm)
    share = seen / np.array([seen[frm == s].sum() for s in states])[at]
    off = rates / total[at] / share - 1.0
    shares = float(seen @ (off - np.log1p(off)))
    gap = shortfall(times_of(data, lik, states), total)
    return None if gap is None else gap + max(shares, 0.0)
