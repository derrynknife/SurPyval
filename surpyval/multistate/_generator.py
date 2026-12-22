r"""The transition probabilities of a Markov model with constant
intensities, :math:`P = \exp(Q)`, and their derivatives, right at any
rate.

scipy's ``expm`` is accurate to about the rounding error times the norm
of its argument (``test_panel_far_rates``: 1e-11 at a norm of 1e6, 1e-5
at 1e12, 0.01 at 1e15). Its argument holds the intensities out of a state
only through their sum on the diagonal, where one far below the largest
is lost, and its rows are not held to sum to 1. A likelihood-ratio search
goes to such rates wherever the data do not bound an intensity from
above, and read a likelihood there that was better than it is (#1954).

:func:`transition_matrix` does the same scaling and squaring on
quantities that are never negative, so nothing cancels. The generator
times :math:`2^{-k}`, plus a multiple of the identity that makes its
diagonal non-negative, is exponentiated by its Taylor series (Xue & Ye
2013, "Computing exponentials of essentially non-negative matrices
entrywise to high relative accuracy", Math. Comp. 82); the multiple only
scales the result, and dividing each row by its sum removes it. The result
is squared :math:`k` times, each row divided by its sum again each time,
which keeps the rounding from doubling with each squaring: a small
probability keeps its relative accuracy beside large ones, as the
probabilities of a Markov chain depend on the relative sizes of its
transitions, not on their absolute ones (O'Cinneide 1993, Numer. Math.
65). The derivative by each log intensity is carried through the same
steps, its rows held to sum to 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

#: The terms of the Taylor series, for a scaled generator whose largest
#: rate out of a state is at most 1/2: the rest is below 1e-16 of the sum.
_TERMS = 14
#: The largest log rate exponentiated as it is (``exp`` overflows at 709,
#: and each unit is 1.4 more squarings); :func:`within_reach` draws in a
#: set of rates that goes beyond it, to gaps of ``_APART`` at most (a
#: factor of 1e26 between two rates).
_REACH = 200.0
_APART = 60.0


def within_reach(logq: npt.NDArray) -> tuple[npt.NDArray, Any]:
    """The log rates ``logq`` (``(n, H)``, per unit of the gaps' scale)
    with those of a row that goes beyond ``_REACH`` drawn in, and
    ``None``, or where any was, ``(n, H, H)`` their derivatives by
    ``logq``.

    Where some rates are far above the others the probabilities depend
    only on the ratios among them: the chain is at the balance of the
    fast moves before a slow one happens. So a gap between one rate and
    the next (or between the least above 0 and 0) of more than ``_APART``
    is closed to it, which changes a probability by about ``exp(-_APART)``
    at most, and every rate stays a double however far a search goes."""
    far = np.max(logq, axis=1, initial=-np.inf) > _REACH
    far &= np.all(logq < np.inf, axis=1)
    if not np.any(far):
        return logq, None
    n, H = logq.shape
    most = min(_APART, 600.0 / H)
    out = logq.copy()
    J = np.broadcast_to(np.eye(H), (n, H, H)).copy()
    rows, which = np.unique(logq[far], axis=0, return_inverse=True)
    drawn, by = np.empty(rows.shape), np.empty((*rows.shape, H))
    for r, row in enumerate(rows):
        drawn[r], by[r] = row, np.eye(H)
        order = np.argsort(row, kind="stable")
        order = order[row[order] > 0]
        # (with 0 before the first)
        gaps = np.diff(row[order], prepend=0.0)
        kept = gaps <= most
        steps = np.eye(H)[order]
        steps[1:] -= np.eye(H)[order[:-1]]
        drawn[r, order] = np.cumsum(np.where(kept, gaps, most))
        by[r, order] = np.cumsum(steps * kept[:, None], axis=0)
    which = np.ravel(which)
    out[far], J[far] = drawn[which], by[which]
    return out, J


def _rows_to_one(P: npt.NDArray) -> npt.NDArray:
    return P / P.sum(axis=-1, keepdims=True)


def _rows_to_zero(D: npt.NDArray) -> npt.NDArray:
    """``D`` with each row's rounding (its sum, exactly 0) taken off its
    largest element, which leaves the small ones as accurate as they
    are."""
    at = np.argmax(np.abs(D), axis=-1)[..., None]
    big = np.take_along_axis(D, at, axis=-1)
    np.put_along_axis(D, at, big - D.sum(axis=-1, keepdims=True), axis=-1)
    return D


def transition_matrix(
    rates: npt.NDArray,
    fr: npt.NDArray,
    to: npt.NDArray,
    k: int,
    deriv: bool = False,
) -> tuple[npt.NDArray, Any]:
    """``(P, dP)``: ``(n, K, K)`` transition probabilities over a gap in
    which each transition ``h`` (from ``fr[h]`` to ``to[h]``, of ``k``
    states) has the cumulative intensity ``rates[:, h]``, and ``(n, H, K,
    K)`` their derivatives by each ``log rates[:, h]`` (``None`` without
    ``deriv``). A row with a rate that is not finite gives nan."""
    if rates.shape[0] > 1:
        # (visits a fixed time apart have the same rates)
        rows, which = np.unique(rates, axis=0, return_inverse=True)
        if rows.shape[0] < rates.shape[0]:
            P, dP = transition_matrix(rows, fr, to, k, deriv)
            which = np.ravel(which)
            return P[which], dP[which] if deriv else None
    n, H = rates.shape
    out = np.full((n, k, k), np.nan)
    dout: Any = np.full((n, H, k, k), np.nan) if deriv else None
    # (a quarter of each first, so that a sum of them stays finite)
    exits = np.zeros((n, k))
    np.add.at(exits.T, fr, 0.25 * rates.T)
    most = exits.max(axis=1)
    ok = np.flatnonzero(np.isfinite(most))
    if ok.size == 0:
        return out, dout
    # the squarings: the rates over 2 ** squarings leave a state at 1/2
    # at most
    squarings = np.maximum(np.frexp(most[ok])[1] + 3, 0)
    # (the most squarings first, so that those still to do are a slice)
    order = np.argsort(-squarings, kind="stable")
    ok, squarings = ok[order], squarings[order]
    q = np.ldexp(rates[ok], -squarings[:, None])
    m, eye = ok.size, np.eye(k)
    leave = np.zeros((m, k))
    np.add.at(leave.T, fr, q.T)
    shift = leave.max(axis=1, keepdims=True)
    N = np.zeros((m, k, k))
    N[:, fr, to] = q
    N[:, np.arange(k), np.arange(k)] = shift - leave
    term = np.broadcast_to(eye, (m, k, k)).copy()
    P = term.copy()
    dN: Any = None
    if deriv:
        h = np.arange(H)
        dN = np.zeros((m, H, k, k))
        dN[:, h, fr, to] = q
        dN[:, h, fr, fr] = -q
        dterm = np.zeros((m, H, k, k))
        D = dterm.copy()
    for j in range(1, _TERMS + 1):
        if deriv:
            dterm = (dterm @ N[:, None] + term[:, None] @ dN) / j
            D += dterm
        term = term @ N / j
        P += term
    if deriv:
        D = _rows_to_zero(D / P.sum(axis=-1)[:, None, :, None])
    P = _rows_to_one(P)
    for j in range(int(squarings[0])):
        left = int(np.count_nonzero(squarings > j))
        p = P[:left]
        if deriv:
            d = D[:left]
            D[:left] = _rows_to_zero(d @ p[:, None] + p[:, None] @ d)
        P[:left] = _rows_to_one(p @ p)
    out[ok] = P
    if deriv:
        dout[ok] = D
    return out, dout
