r"""The least-squares step of Aalen's additive hazards estimate at each event
time, :math:`(X'YX + P)^{-1} X_i` for the design :math:`X = [1, Z]` of the
units at risk, and where it stops: the first event time at which those units
cannot tell the covariates apart (``X'YX + P`` is singular).

Neither depends on the units or the origin of a covariate. The matrix does:
with a date in days its entries are 1, 7e5 and 5e11, and a rank read from
them says that every unit is alike. So

- a covariate far from 0 for its range is taken from its median (and one of
  a tiny or huge size scaled), ``u = (z - centre) / size``;
- each sum is of the units at risk alone (``WindowSums``), and is scaled to a
  diagonal of ones;
- where the least eigenvalue left is below ``_CLEAR``, the units themselves
  are asked, not their squares. Taken from one of them, those that are all
  alike in a covariate, or in a combination of two, differ by 0 or by their
  last digits, and any others by more. The step is then worked out from those
  differences too: in the sums they are squared, and with ages a millionth
  apart hardly a digit of the hazard was left.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_svd
from surpyval.utils.window_sums import WindowSums

#: The least eigenvalue of the scaled sums, over the units at risk, that
#: leaves the step 7 digits or more; the rows are asked below it. (Each
#: asking is a decomposition of them all: covariates that are nearly one,
#: a year and its square, are seldom below it.)
_CLEAR = 1e-8

_EPS = float(np.finfo(float).eps)


def _windows(
    x: npt.NDArray, tl: npt.NDArray, times: npt.NDArray
) -> WindowSums:
    """The rows at risk at each of ``times``: entered before it (``tl < t``)
    and not yet out (``x >= t``)."""
    first = np.searchsorted(times, tl, side="right")
    return WindowSums(first, np.searchsorted(times, x, "right"), times.size)


def risk_set_sums(
    x: npt.NDArray, tl: npt.NDArray, times: npt.NDArray
) -> "Callable[[npt.NDArray], npt.NDArray]":
    """What sums values, a row's each, over the rows at risk at each of
    ``times`` (:func:`_windows`). Each sum is of those rows alone, never a
    difference of two running totals: that would leave rounding noise where
    few rows remain, or where those still to enter weigh far more, and the
    noise made a singular X'YX (one unit at risk) look invertible. (With
    nobody late it is itself a running total, which is quick, and misses by
    up to the rows' number times the last digit.)"""
    if np.any(np.searchsorted(times, tl, side="right")):
        return _windows(x, tl, times).by_time
    order = np.argsort(x)
    at = np.searchsorted(x[order], times, "left")

    def summed(values: npt.NDArray) -> npt.NDArray:
        tail = np.cumsum(values[order][::-1], 0)[::-1]
        tail = np.concatenate([tail, np.zeros((1,) + values.shape[1:])])
        return tail[at]

    return summed


class OwnUnits(NamedTuple):
    """Covariates in units of their own, ``u = (z - centre) / size``: the
    design ``U = [1, u]``, the ``centre`` and the ``size``."""

    U: npt.NDArray
    centre: npt.NDArray
    size: npt.NDArray

    @property
    def back(self) -> npt.NDArray:
        """Takes coefficients on ``U`` to those on ``[1, z - centre]``."""
        return np.diag(np.r_[1.0, 1.0 / self.size])


def from_the_middle(centre: npt.NDArray) -> npt.NDArray:
    """Takes coefficients on ``[1, z - centre]`` to those on ``[1, z]``."""
    out = np.eye(centre.size + 1)
    out[0, 1:] = 0.0 - centre
    return out


def own_units(Z: npt.NDArray) -> OwnUnits:
    """The covariates ``Z`` in units of their own.

    One that lies within 10 times its range of 0, and whose size is neither
    tiny nor huge, is left as it is, and the arithmetic with it. The others
    are taken from their median, and scaled by a power of 2."""
    p = Z.shape[1]
    U = np.ones((Z.shape[0], p + 1))
    if not Z.size:
        return OwnUnits(U, np.zeros(p), np.ones(p))
    away = np.max(np.abs(Z), axis=0) > 10.0 * np.ptp(Z, axis=0)
    centre = np.where(away, np.median(Z, axis=0), 0.0)
    U[:, 1:] = Z - centre
    size = np.max(np.abs(U[:, 1:]), axis=0)
    as_it_is = (size == 0) | ((size > 1e-3) & (size < 1e3))
    size = np.exp2(np.round(np.log2(np.where(as_it_is, 1.0, size))))
    U[:, 1:] /= size
    return OwnUnits(U, centre, size)


def _by_rows(
    u: npt.NDArray, Z: npt.NDArray, w: npt.NDArray, ridge: npt.NDArray
) -> "npt.NDArray | None":
    """The step for each of the rows at risk at one event time, from the
    differences between them: ``(U'YU + P)^{-1} U_i``, a row each. Their
    covariates are ``u`` (those of ``U``), ``Z`` as given, with weights ``w``
    and penalties ``ridge``. ``None`` where they cannot tell the covariates
    apart."""
    # Rows alike count as one: a fit of theirs has no residual to lose digits
    # by, squared, where the others are nearly alike
    Z, at, which = np.unique(Z, axis=0, return_index=True, return_inverse=True)
    which = which.ravel()
    u, w = u[at], np.bincount(which, w)
    # From the heaviest: rows alike in a covariate differ by exactly 0
    first, root = u[int(np.argmax(w))], np.sqrt(w)[:, None]
    away = u - first
    centre = (w @ away) / float(w.sum())
    away = away - centre
    held = np.diag(np.sqrt(ridge))
    rows = np.block([[root, root * away], [np.zeros((len(ridge), 1)), held]])
    norm = np.sqrt(np.sum(rows**2, axis=0))
    if not np.all(norm > 0):
        return None
    left, r, turn = finite_svd(rows / norm, full_matrices=False)
    if len(r) < len(norm):
        return None
    # Whether they tell the covariates apart does not depend on how much each
    # counts, but its digits do: asked of the rows alone
    told = r
    if not ridge.any() and np.any(w != w[0]):
        alone = np.column_stack([np.ones(len(w)), u - first])
        alone[:, 1:] -= alone[:, 1:].mean(axis=0)
        size = np.sqrt(np.sum(alone**2, axis=0))
        if not np.all(size > 0):
            return None
        told = np.linalg.svd(alone / size, compute_uv=False)
    # (a combination of the covariates that holds to their own last digits
    # holds: each is off by up to its size times eps, which in a column scaled
    # to length 1 is that over its standard deviation)
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.abs(Z).max(axis=0) / (Z - Z[0]).std(axis=0)
    most = float(np.max(own[np.isfinite(own)], initial=0.0))
    rounding = min(4.0 * _EPS * (max(rows.shape) + most), 0.5)
    if not told[-1] > rounding * told[0] or not r[-1] > 0:
        return None
    step = (left[: len(w)] / r) @ turn / norm / root
    step[:, 0] -= step[:, 1:] @ (first + centre)
    return step[which]


class RiskSetLeastSquares:
    r""":math:`(U'YU + P)^{-1}` at each of ``times`` (sorted), over the rows
    at risk there (``tl < t <= x``), each counted ``n`` times, up to the first
    at which it is singular: ``times`` is then cut there. ``U`` is the design
    ``[1, Z]`` in units of its own (``units``, :func:`own_units`). ``penalty``
    is a ridge on the terms of ``[1, Z]``, 0 on the first."""

    def __init__(
        self,
        x: npt.NDArray,
        tl: npt.NDArray,
        n: npt.NDArray,
        Z: npt.NDArray,
        times: npt.NDArray,
        penalty: "npt.NDArray | None" = None,
    ) -> None:
        self.units = own_units(Z)
        self.U = U = self.units.U
        q = U.shape[1]
        ridge = np.zeros(q) if penalty is None else penalty
        ridge = ridge * np.diag(self.units.back) ** 2
        # (never a running total: units all alike in a covariate, whose codes
        # are not whole numbers, would look different by its rounding)
        A = _windows(x, tl, times).by_time(
            n[:, None, None] * U[:, :, None] * U[:, None, :]
        )
        A = A + np.diag(ridge)
        size = np.sqrt(np.diagonal(A, axis1=1, axis2=2))
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = A / (size[:, :, None] * size[:, None, :])
        whole = np.isfinite(scaled).all(axis=(1, 2))
        scaled[~whole] = 0.0
        least = np.where(whole, np.linalg.eigvalsh(scaled)[:, 0], 0.0)
        clear = least > _CLEAR
        self.inverse = np.zeros_like(A)
        self.inverse[clear] = np.linalg.inv(scaled[clear]) / (
            size[clear][:, :, None] * size[clear][:, None, :]
        )
        self._rows = x, tl, n, Z, ridge[1:]
        # The times whose rows are asked, and the step for those that end there
        # (the events among them: all that the increments need)
        self._asked: dict[int, tuple[npt.NDArray, npt.NDArray]] = {}
        kept = times.size
        for k in np.flatnonzero(~clear).tolist():
            there, step = self._of_the_rows(times[k])
            if step is None:
                kept = k
                break
            ends = x[there] == times[k]
            self._asked[k] = there[ends], step[ends]
        #: The least eigenvalue of the scaled sums at each time: their
        #: inverse is off by about the last digit over it.
        self.least = least[:kept]
        self.times = times[:kept]
        self.inverse = self.inverse[:kept]

    def _of_the_rows(
        self, time: float
    ) -> "tuple[npt.NDArray, npt.NDArray | None]":
        """The rows at risk at ``time`` and the step for each, from their
        differences (:func:`_by_rows`)."""
        x, tl, n, Z, ridge = self._rows
        there = np.flatnonzero((tl < time) & (x >= time))
        u = self.U[there, 1:]
        return there, _by_rows(u, Z[there], n[there], ridge)

    def influence(self, k: int, rows: npt.NDArray) -> npt.NDArray:
        r""":math:`(U'YU + P)^{-1} U_i` at the ``k``-th time for each of
        ``rows``, sorted and at risk there: what an event of each adds to the
        coefficients."""
        if k not in self._asked:
            return self.U[rows] @ self.inverse[k]
        there, known = self._asked[k]
        if not np.isin(rows, there).all():
            there, step = self._of_the_rows(self.times[k])
            assert step is not None
            known = step
        return known[np.searchsorted(there, rows)]

    def increments(
        self, x: npt.NDArray, c: npt.NDArray, n: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The coefficients' increments at each time, the sum of the
        influences of the events there, each ``n`` times, and that of the
        influences' outer products."""
        k, q = self.times.size, self.U.shape[1]
        events = np.flatnonzero(c == 0)
        bucket = np.searchsorted(self.times, x[events])
        events, bucket = events[bucket < k], bucket[bucket < k]
        g = np.einsum("ia,iab->ib", self.U[events], self.inverse[bucket])
        for j in self._asked:
            there = bucket == j
            g[there] = self.influence(j, events[there])
        dB, dC = np.zeros((k, q)), np.zeros((k, q, q))
        weighted = n[events][:, None] * g
        np.add.at(dB, bucket, weighted)
        np.add.at(dC, bucket, weighted[:, :, None] * g[:, None, :])
        return dB, dC
