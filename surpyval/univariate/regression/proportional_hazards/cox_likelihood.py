# This code was created for and sponsored by Cartiga (www.cartiga.com).
# Cartiga makes no representations or warranties in connection with the code
# and waives any and all liability in connection therewith. Your use of the
# code constitutes acceptance of these terms.

# Copyright 2022 Cartiga LLC

"""The Cox partial likelihood: its tie terms, its generators and its solver.

``CoxLikelihoodMixin``, which
:class:`~surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_`
inherits, builds the ``(neg_ll, jac_hess)`` pair of each tie method
(Efron, Breslow, exact and Kalbfleisch-Prentice) from the risk sets
(``CoxRiskSets``) and tie terms defined here. ``newton_raphson`` maximises
the partial likelihood; ``baseline_at_origin`` moves a baseline fitted at
the covariate means to ``Z = 0``, ``strata_labels`` reads stratum labels,
and ``cox_at_risk_mask`` is the risk-set convention. The shared frailty
fit uses the solver, the baseline move and the labels too.
"""

from __future__ import annotations

import copy
import functools
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np
import numpy.typing as npt
from pandas import isna
from scipy.optimize import OptimizeResult

from surpyval.univariate.parametric.fitters.runaway import LOG_MAX
from surpyval.utils import is_missing_event
from surpyval.utils.no_maximum import maximum_warnings_quiet
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.window_sums import tree_cover, tree_size

from .._fit_skeleton import baseline_at_origin_error


class _GroupBy:
    """Pure-NumPy grouped aggregation, replacing numpy_indexed.group_by.

    The multi-dimensional sum used to be ``np.add.at``, which is an
    unbuffered scatter with no fast path: at n=50 000 with ten covariates
    it was 6.3s of a 16.9s Efron fit, called about ten times per
    ``jac_hess`` on arrays of shape ``(n, p, p)`` (#329).

    Sorting once here turns each of those into ``np.add.reduceat``, a
    C-level segmented reduction. Every unique key has at least one member
    by construction, so the group starts strictly increase and
    ``reduceat`` is well defined.

    Two cases skip work entirely. When the keys already arrive grouped --
    the common case for start-stop (time-varying covariate) data -- there
    is nothing to permute. And when every key is distinct there is nothing
    to *add*: the sum is the permutation and no reduction is needed at
    all. That second case is continuous event times, where ``reduceat``
    would otherwise be asked for fifty thousand one-element segments and
    pay the per-segment overhead on every one of them.

    One consequence to know about: when both shortcuts apply at once --
    keys already grouped *and* all distinct -- ``sum`` returns the input
    array itself rather than a copy, because the sum of one-element groups
    in their existing order is the input. Treat the result as read-only.
    Every caller in this module builds its argument as a fresh temporary
    and only ever rebinds the result, never mutates it in place.
    """

    def __init__(self, keys: npt.NDArray) -> None:
        self.unique, self._inv = np.unique(keys, return_inverse=True)
        self._inv = np.asarray(self._inv).ravel()
        self._n = len(self.unique)

        counts = np.bincount(self._inv, minlength=self._n)
        self._starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self._all_distinct = self._n == len(self._inv)

        already_grouped = bool(np.all(np.diff(self._inv) >= 0))
        self._order = (
            None if already_grouped else np.argsort(self._inv, kind="stable")
        )

    def sum(self, values: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        # ``asarray`` rather than ``astype``: no copy when the caller
        # already handed over float64, which it almost always does.
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            result = np.bincount(self._inv, weights=values, minlength=self._n)
        else:
            ordered = values if self._order is None else values[self._order]
            result = (
                ordered
                if self._all_distinct
                else np.add.reduceat(ordered, self._starts, axis=0)
            )
        return self.unique, result

    def max(self, values: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        values = np.asarray(values)
        result = np.full(self._n, -np.inf)
        np.maximum.at(result, self._inv, values)
        return self.unique, result


def _efron_tie_terms(n_d: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """The Efron terms of every event time, stored raggedly: for each of
    the ``int(d)`` tied deaths at time ``i``, the time's index and its
    weight ``c = j / d``, ``j = 0, ..., int(d) - 1``.

    The count ``d`` can be fractional -- ``n`` is a weight, not necessarily
    an integer -- and the loop this replaces ran ``range(int(d))`` while
    dividing by the unrounded ``d``. The number of terms therefore
    truncates and the weights do not; getting that backwards would
    silently change the Efron correction for weighted data.

    There are as many terms as deaths, so a per-time sum over them is a
    ``bincount`` of O(deaths) work. A dense ``(times x largest tie)``
    array padded with a mask, as used before, cost 1.5 million entries for
    one 51-way tie among 30 000 times, and ``(times x largest tie x p)``
    in the score (#515).

    Shared by the log-likelihood denominator, the score and the hessian so
    the three agree on the convention by construction.
    """
    n_d = np.asarray(n_d, dtype=float).reshape(-1)
    counts = np.where(n_d >= 1, n_d, 0).astype(int)
    idx = np.repeat(np.arange(len(n_d)), counts)
    first = np.cumsum(counts) - counts
    j = np.arange(idx.size) - first[idx]
    return idx, j / n_d[idx]


class _EfronTies:
    """Efron's tie terms of a fit (:func:`_efron_tie_terms`), worked out
    once: they depend on the deaths ``n_d`` only, not on ``beta``.

    ``one`` marks the times with a single death term (``c = 0``), where
    every Efron sum is its one term; ``tied`` those with more, and
    ``t_idx`` / ``t_c`` are the tied times' terms alone, ``t_idx``
    indexing ``tied``. The ragged sums then run over the tied deaths only,
    nothing at all on continuous data, and take the same additions in the
    same order as a sum over every death, so the results are unchanged to
    the last bit (#516).
    """

    def __init__(self, n_d: npt.NDArray) -> None:
        idx, c = _efron_tie_terms(n_d)
        counts = np.bincount(idx, minlength=len(n_d))
        self.one = np.flatnonzero(counts == 1)
        self.tied = np.flatnonzero(counts > 1)
        self.active = np.flatnonzero(counts >= 1)
        in_tie = counts[idx] > 1
        self.t_idx = np.searchsorted(self.tied, idx[in_tie])
        self.t_c = c[in_tie]

    def _sum(self, values: npt.NDArray) -> npt.NDArray:
        """Sum the tied deaths' ``values`` to their times."""
        return np.bincount(
            self.t_idx, weights=values, minlength=self.tied.size
        )

    def log_denominator(self, R: npt.NDArray, D: npt.NDArray) -> npt.NDArray:
        """Per event time, ``sum_j log(R - c D)``; see
        :func:`efron_log_denominator`."""
        out = np.zeros(len(R))
        out[self.one] = np.log(R[self.one])
        if self.tied.size:
            Rt, Dt = R[self.tied], D[self.tied]
            out[self.tied] = self._sum(
                np.log(Rt[self.t_idx] - self.t_c * Dt[self.t_idx])
            )
        return out

    def log_denominator_of_logs(
        self, log_R: npt.NDArray, log_D: npt.NDArray
    ) -> npt.NDArray:
        """:meth:`log_denominator` from the logs of ``R`` and ``D``:
        ``log(R - c D) = log R + log(1 - c D / R)``, with ``D <= R``, for
        sums too large or small to form (#728)."""
        out = np.zeros(len(log_R))
        out[self.one] = log_R[self.one]
        if self.tied.size:
            lR, lD = log_R[self.tied], log_D[self.tied]
            ratio = np.exp(np.minimum(lD - lR, 0.0))[self.t_idx]
            out[self.tied] = self._sum(
                lR[self.t_idx] + np.log1p(-self.t_c * ratio)
            )
        return out

    def sums(self, R: npt.NDArray, D: npt.NDArray) -> tuple[npt.NDArray, ...]:
        """At the tied times, ``sum u``, ``sum c u``, ``sum u^2``,
        ``sum c u^2`` and ``sum c^2 u^2`` over the tied deaths, with
        ``u = 1 / (R - c D)``: the scalars of the score
        (:meth:`expected`) and the information (:func:`_cox_information`)."""
        Rt, Dt = R[self.tied], D[self.tied]
        c = self.t_c
        u = 1.0 / (Rt[self.t_idx] - c * Dt[self.t_idx])
        u2 = u**2
        return (
            self._sum(u),
            self._sum(c * u),
            self._sum(u2),
            self._sum(c * u2),
            self._sum(c**2 * u2),
        )

    def expected(
        self,
        R: npt.NDArray,
        ZR: npt.NDArray,
        ZD: npt.NDArray,
        sums: tuple[npt.NDArray, ...],
    ) -> npt.NDArray:
        """Per event time, the expected covariate sum of the Efron score;
        see :func:`efron_jac`. ``sums`` is :meth:`sums` of ``R`` and
        ``D``."""
        out = np.zeros(ZR.shape)
        out[self.one] = ZR[self.one] / R[self.one, None]
        if self.tied.size:
            s_u, s_cu = sums[0][:, None], sums[1][:, None]
            out[self.tied] = s_u * ZR[self.tied] - s_cu * ZD[self.tied]
        return out


def efron_log_denominator(
    n_d: npt.NDArray, Ri: npt.NDArray, Di: npt.NDArray
) -> npt.NDArray:
    """Per event time, ``sum_j log(R - (j/d) D)`` over the ``d`` tied deaths.

    Where at most one death occurs, ``j`` only ever takes the value 0, so
    ``c = 0`` and this collapses to ``log(R)`` — Breslow's denominator. On
    continuous data that is every event time, which is why the Efron and
    Breslow fits agree digit for digit there; splitting the two cases out
    means that agreement no longer costs a Python loop (#329).
    """
    m = len(n_d)
    R = np.asarray(Ri).reshape(m)
    D = np.asarray(Di).reshape(m)
    return _EfronTies(n_d).log_denominator(R, D)


def efron_jac(
    n_d: npt.NDArray,
    Ri: npt.NDArray,
    ZRi: npt.NDArray,
    Di: npt.NDArray,
    ZDi: npt.NDArray,
) -> npt.NDArray:
    """Per event time, the expected covariate sum of the Efron score,
    ``sum_j (ZR - c ZD) / (R - c D)`` over the ``d`` tied deaths.

    As in :func:`_cox_information`, only ``c`` depends on ``j``, so with
    ``u = 1 / (R - c D)`` the sum factors into two scalars per time:

        sum_j (ZR - c ZD) u  =  (sum u) ZR - (sum c u) ZD.

    This used to be evaluated on a ``numpy.ma`` masked array of shape
    ``(times x largest tie x p)``: 12.9 s of fitting for 30 000 rows with
    one 51-way tie, against 1.15 s with none (#515). A time with a single
    death (c = 0) is ``ZR / R`` exactly as before, so untied data give the
    same score to the last bit; a time with no deaths contributes 0.
    """
    m = len(n_d)
    R = np.asarray(Ri).reshape(m)
    D = np.asarray(Di).reshape(m)
    ties = _EfronTies(n_d)
    sums = ties.sums(R, D) if ties.tied.size else ()
    return ties.expected(R, np.asarray(ZRi), np.asarray(ZDi), sums)


class _RiskSetRows:
    """Where each row of a fit sits on the event-time axis, for
    :func:`_cox_information`.

    ``x`` are the rows' exit times in increasing order (the generators sort
    them first), ``unique_x`` the distinct ones and ``tl`` the entry times.
    A row is at risk at the event times in ``(tl, x]``
    (:func:`cox_at_risk_mask`): those from index ``entered`` -- the number
    of distinct times at or before ``tl`` -- up to and including ``exit``.
    ``truncated`` is whether any row enters after the first time, i.e.
    whether the not-yet-entered terms are anything but exact zeros; when
    not, the generators skip them (#516).
    """

    def __init__(
        self, x: npt.NDArray, unique_x: npt.NDArray, tl: npt.NDArray
    ) -> None:
        self.exit = np.searchsorted(unique_x, x)
        self.truncated = bool(tl.size) and bool(tl.max() >= unique_x[0])
        self.entered = (
            np.searchsorted(unique_x, tl, side="right")
            if self.truncated
            else None
        )

    def over_risk_set(self, per_time: npt.NDArray) -> npt.NDArray:
        """For each row, the sum of ``per_time`` over the event times at
        which the row is at risk."""
        total = np.cumsum(per_time)
        if self.entered is None:
            return total[self.exit]
        total = np.concatenate([[0.0], total])
        return total[self.exit + 1] - total[self.entered]

    def over_risk_set_kept(self, per_time: npt.NDArray) -> npt.NDArray | None:
        """:meth:`over_risk_set` of a ``per_time`` of no negative values,
        or ``None`` where, with delayed entry, the sum over a row's times
        at risk is the difference of two cumulative sums of which less than
        ``_KEPT`` is left, at a row at risk at a time with a positive value:
        the times before it entered outweigh its own, and the difference
        is rounding (#746)."""
        out = self.over_risk_set(per_time)
        if self.entered is None:
            return out
        total = np.concatenate([[0.0], np.cumsum(per_time)])
        some = np.concatenate([[0], np.cumsum(per_time > 0)])
        counted = some[self.exit + 1] > some[self.entered]
        if np.any(counted & ~(out > _KEPT * total[self.exit + 1])):
            return None
        return out

    def log_by_time(self, log_w: npt.NDArray, m: int) -> npt.NDArray:
        """Per event time (of ``m``), the log of the sum of ``exp(log_w)``
        over the rows at risk, for each column of the rows' ``log_w``
        (``n x k``): summed over each risk set itself, never as a
        difference, so it holds at any linear predictor (#746).

        Without delayed entry a risk set is the rows exiting at or after
        the time, a cumulative ``logaddexp``. With it, each row is added to
        the nodes of a segment tree over the times that cover its times at
        risk, and each time sums the nodes above it."""
        if self.entered is None:
            grouped = _grouped_logsumexp(self.exit, log_w, m)
            return np.logaddexp.accumulate(grouped[::-1], axis=0)[::-1]
        size = tree_size(m)
        nodes, owners = tree_cover(self.entered, self.exit, size)
        tree = _grouped_logsumexp(nodes, log_w[owners], 2 * size)
        leaf = np.arange(m) + size
        out = tree[leaf]
        while np.any(leaf > 1):
            leaf = leaf >> 1
            out = np.logaddexp(out, tree[leaf])
        return out

    def log_by_row(self, log_v: npt.NDArray) -> npt.NDArray:
        """For each row, the log of the sum of ``exp(log_v)`` over the
        times at which it is at risk, for each column of the per-time
        ``log_v`` (``m x k``): the transpose of :meth:`log_by_time`, a
        cumulative ``logaddexp`` without delayed entry and a segment-tree
        sum over each row's own times with it, never a difference
        (#746)."""
        m = log_v.shape[0]
        if self.entered is None:
            return np.logaddexp.accumulate(log_v, axis=0)[self.exit]
        size = tree_size(m)
        tree = np.full((2 * size,) + log_v.shape[1:], -np.inf)
        tree[size : size + m] = log_v
        level = size
        while level > 1:
            # The nodes level // 2 .. level - 1, from their children
            top = level
            level //= 2
            tree[level:top] = np.logaddexp(
                tree[2 * level : 2 * top : 2],
                tree[2 * level + 1 : 2 * top : 2],
            )
        nodes, owners = tree_cover(self.entered, self.exit, size)
        return _grouped_logsumexp(owners, tree[nodes], self.exit.size)


def _grouped_logsumexp(
    keys: npt.NDArray, log_w: npt.NDArray, size: int
) -> npt.NDArray:
    """Per key ``0 .. size - 1``, the log of the sum of ``exp(log_w)``
    over the rows with that key, column by column (``-inf`` where every
    term is 0)."""
    top = np.full((size,) + log_w.shape[1:], -np.inf)
    np.maximum.at(top, keys, log_w)
    shift = np.where(np.isfinite(top), top, 0.0)
    total = np.zeros(top.shape)
    np.add.at(total, keys, np.exp(log_w - shift[keys]))
    with np.errstate(divide="ignore"):
        return np.log(total) + shift


class CoxRiskSets:
    """The data of an Efron or Breslow partial likelihood in event-time
    order (:func:`_sort_by_event_time`), with the risk-set bookkeeping both
    generators share: the grouping by exit and by entry time, the deaths
    ``n_d`` at each unique time, where each row sits on the time axis
    (``rows``) and the summed covariates of the deaths ``S_d``.
    ``n_d_x`` (the deaths of each row) and ``n`` are columns.

    All but ``Z`` and ``S_d`` is of the times alone: :meth:`of` gives the
    sets of other covariates on the same rows, which share it."""

    def __init__(
        self,
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
    ) -> None:
        #: The order that puts the rows as given in event-time order
        self.order = np.argsort(x, kind="stable")
        x, Z, c, n, tl = _sort_by_event_time(x, Z, c, n, tl, self.order)
        self.Z = Z
        self.gb_x = _GroupBy(x)
        self.gb_tl = _GroupBy(tl)
        death_n = np.where(c == 0, n, 0)
        self.n_d = self.gb_x.sum(death_n)[1]
        self.death_n = death_n
        self.risk_n = n
        self.n_d_x = death_n.reshape(-1, 1)
        self.n = n.reshape(-1, 1)
        # For each unique event time, how many unique entry times precede
        # it: feeds the not-yet-entered suffix-sum gather.
        self.pos = np.searchsorted(
            self.gb_tl.unique, self.gb_x.unique, side="left"
        )
        self.rows = _RiskSetRows(x, self.gb_x.unique, tl)
        self._last: tuple | None = None
        self._ties: list[_EfronTies] = []

    def of(self, Z: npt.NDArray) -> "CoxRiskSets":
        """These sets with the covariates ``Z``, in the rows' given
        order."""
        out = copy.copy(self)
        out.Z, out._last = Z[self.order], None
        out.__dict__.pop("S_d", None)
        return out

    @functools.cached_property
    def S_d(self) -> npt.NDArray:
        """The deaths' summed covariates at each time."""
        return self.gb_x.sum(self.n_d_x * self.Z)[1]

    @property
    def ties(self) -> _EfronTies:
        """Efron's tie terms, which depend on the deaths only: worked out
        once for these sets and all :meth:`of` them."""
        if not self._ties:
            self._ties.append(_EfronTies(self.n_d))
        return self._ties[0]

    def entered(self, R: npt.NDArray, w: npt.NDArray) -> npt.NDArray:
        """The at-risk sums ``R`` of the row weights ``w`` less the mass
        not yet entered. ``w`` may be Z-weighted, so signed: the exact
        gather of ``not_yet_entered`` (#250)."""
        if not self.rows.truncated:
            return R
        return R - not_yet_entered(self.pos, self.gb_tl.sum(self.n * w)[1])

    def direct(self, beta_z: npt.NDArray) -> tuple | None:
        """``exp(beta_z)`` as a column, and the at-risk sums of ``n`` times
        it per unique time (less the mass not yet entered), where they can
        be summed directly; ``None`` where the linear predictor is beyond
        ``_DIRECT_ETA``, or where taking off the mass not yet entered
        leaves less than ``_KEPT`` of a sum at a time with a death: the
        difference has then lost more than ``eps / _KEPT`` to rounding
        (all of it, at a large ``beta``, #728), and the partial likelihood
        is worked out in logs instead (:meth:`log_risk_sums`).

        The last answer is kept: the score at a ``beta`` is asked for after
        the likelihood there, of the same sums."""
        last = self._last
        if last is None or not np.array_equal(last[0], beta_z):
            last = self._last = (beta_z, self._direct(beta_z))
        return last[1]

    def _direct(self, beta_z: npt.NDArray) -> tuple | None:
        if not (np.abs(beta_z) <= _DIRECT_ETA).all():
            return None
        e_beta_z = np.exp(beta_z).reshape(-1, 1)
        total = at_risk_beta_Z(e_beta_z, self.n, self.gb_x)
        Ri = self.entered(total, e_beta_z)
        if self.rows.truncated:
            active = self.n_d > 0
            if not np.all(Ri[active, 0] > _KEPT * total[active, 0]):
                return None
        return e_beta_z, Ri

    def log_risk_sums(self, beta_z: npt.NDArray) -> tuple:
        """Per unique time, the logs of the at-risk sum of
        ``n exp(beta_z)`` (less the mass not yet entered) and of the
        deaths' ``n_d exp(beta_z)``, without forming either: the partial
        likelihood at a linear predictor that would over- or underflow
        ``exp`` (#728). Without delayed entry the at-risk sums are
        cumulative ``logaddexp``; with it, a time where the mass not yet
        entered is all but the whole sum is summed over its own risk set
        (:func:`_log_at_risk`), so the difference is not lost to
        rounding."""
        with np.errstate(divide="ignore"):
            log_w = np.log(self.risk_n) + beta_z
            log_d = np.log(self.death_n) + beta_z
        log_D = _group_logsumexp(self.gb_x, log_w=log_d)
        log_total = _suffix_logsumexp(_group_logsumexp(self.gb_x, log_w))
        if not self.rows.truncated:
            return log_total, log_D
        log_out = _suffix_logsumexp(_group_logsumexp(self.gb_tl, log_w))
        log_out = np.r_[log_out, -np.inf][self.pos]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_R = log_total + np.log1p(-np.exp(log_out - log_total))
        lost = (self.n_d > 0) & ~(log_out - log_total < np.log1p(-_KEPT))
        if np.any(lost):
            log_R[lost] = _log_at_risk(
                self.rows, log_w, np.flatnonzero(lost), len(log_total)
            )
        return log_R, log_D

    def log_score_information(
        self, beta_z: npt.NDArray, ties: _EfronTies | None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The score and information of the Efron (``ties``) or Breslow
        (``None``) partial likelihood with every risk set's sums scaled by
        the set's own total, so that they hold at a linear predictor whose
        ``exp`` would over- or underflow (#746).

        Directly, the information at a large ``beta`` was ``Z2R / R -
        ZR ZR' / R^2`` with ``R^2`` overflowing: the second term went to 0
        and the information, about 0 there, looked healthy. Here each sum
        is formed in logs and divided by ``R`` before it is used, so ``R``
        is 1 at every time and ``ZR``, ``D`` and ``ZD`` are the risk set's
        means and the deaths' share of it; the rows' weights in the
        information are ``n e^eta`` times the sum of ``s_u / R`` over the
        times they are at risk, in logs too, which is at most the sum of
        ``s_u``. The information is a covariance in each risk set, so it is
        taken of the covariates less their least values, which keeps every
        sum positive (its logarithm defined); the score is not (with a
        fractional number of deaths Efron's likelihood depends on that
        shift), and takes the means back."""
        Z, rows = self.Z, self.rows
        if not np.all(np.isfinite(beta_z)):
            # (a coefficient or linear predictor that is not finite)
            p = Z.shape[1]
            return np.full(p, np.nan), np.full((p, p), np.nan)
        m = len(self.gb_x.unique)
        z0 = Z.min(axis=0)
        Zp = Z - z0
        with np.errstate(divide="ignore"):
            log_Zp = np.log(Zp)
            log_w = np.log(self.risk_n) + beta_z
            log_dw = np.log(self.death_n) + beta_z
        log_R = rows.log_by_time(
            np.column_stack([log_w, log_w[:, None] + log_Zp]), m
        )
        log_D = _grouped_logsumexp(
            rows.exit, np.column_stack([log_dw, log_dw[:, None] + log_Zp]), m
        )
        # (a time whose rows all have no weight has none of its own)
        L = np.where(np.isfinite(log_R[:, 0]), log_R[:, 0], 0.0)
        ZpR = np.exp(log_R[:, 1:] - L[:, None])
        D = np.exp(log_D[:, 0] - L)
        ZpD = np.exp(log_D[:, 1:] - L[:, None])
        ZR, ZD = ZpR + z0, ZpD + z0 * D[:, None]
        ones = np.ones(m)
        tail = None
        if ties is None:
            active = np.flatnonzero(self.n_d > 0)
            s_u = self.n_d
            s_u2 = self.n_d[active]
            expected = self.n_d[:, None] * ZR
            death = np.zeros(len(beta_z))
        else:
            active = ties.active
            s_u = np.zeros(m)
            s_u2 = np.zeros(m)
            s_u[ties.one] = 1.0
            s_u2[ties.one] = 1.0
            sums = ties.sums(ones, D) if ties.tied.size else ()
            expected = ties.expected(ones, ZR, ZD, sums)
            s_cu = np.zeros(m)
            if ties.tied.size:
                tied = ties.tied
                s_u[tied], s_cu[tied], s_u2[tied] = sums[:3]
                tail = (sums[3], sums[4], ZpR[tied], ZpD[tied])
            s_u2 = s_u2[active]
            death = np.exp(log_dw - L[rows.exit]) * s_cu[rows.exit]
        jacobian = -(self.S_d - expected).sum(axis=0)
        with np.errstate(divide="ignore"):
            log_v = np.log(s_u) - L
        q = np.exp(log_w + rows.log_by_row(log_v[:, None])[:, 0]) - death
        info = _information_of(Zp, q, s_u2, ZpR[active], tail)
        return jacobian, info


#: The largest linear predictor whose ``exp`` the partial likelihood sums
#: directly; beyond it the sums are taken in logs (#728).
_DIRECT_ETA = 300.0

#: The least share of a risk set's sum that may be left once the mass
#: not yet entered is taken off (#728); below it the risk set is summed
#: over itself (:func:`_log_at_risk`).
_KEPT = 1e-6


def log_baseline_sums(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    eta: npt.NDArray,
    tl: npt.NDArray,
    unique_x: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Per time of ``unique_x`` (the distinct ``x``), the logs of the
    risk set's weight, the sum of ``n exp(eta)`` over the rows at risk
    (entered ``tl < t``, not yet exited ``x >= t``), and of the deaths'
    there, summed in logs over the risk set itself
    (:meth:`_RiskSetRows.log_by_time`): ``CoxPH.baseline`` at a linear
    predictor whose ``exp`` would overflow, or where the weight not yet
    entered all but cancels a risk set (#760)."""
    rows = _RiskSetRows(x, unique_x, tl)
    m = len(unique_x)
    with np.errstate(divide="ignore"):
        log_w = np.log(n) + eta
    log_r = rows.log_by_time(log_w[:, None], m)[:, 0]
    event = c == 0
    log_d = _grouped_logsumexp(rows.exit[event], log_w[event][:, None], m)
    return log_r, log_d[:, 0]


def sums_directly(eta: npt.NDArray) -> bool:
    """Whether every linear predictor ``eta`` is within ``_DIRECT_ETA``
    of 0, where ``CoxPH.baseline`` sums ``n exp(eta)`` directly; beyond it
    (or at a predictor that is not finite) the sums are taken in logs
    (:func:`log_baseline_sums`). CoxFrailty's group hazards use the same
    test (#777)."""
    return bool(np.all(np.abs(eta) <= _DIRECT_ETA))


def _group_logsumexp(gb: _GroupBy, log_w: npt.NDArray) -> npt.NDArray:
    """Per group of ``gb``, the log of the sum of ``exp(log_w)`` over its
    rows (``-inf`` where every term is 0)."""
    top = np.full(gb._n, -np.inf)
    np.maximum.at(top, gb._inv, log_w)
    shift = np.where(np.isfinite(top), top, 0.0)
    total = np.bincount(
        gb._inv, weights=np.exp(log_w - shift[gb._inv]), minlength=gb._n
    )
    with np.errstate(divide="ignore"):
        return np.log(total) + shift


def _suffix_logsumexp(log_v: npt.NDArray) -> npt.NDArray:
    """The log of each suffix sum of ``exp(log_v)``."""
    return np.logaddexp.accumulate(log_v[::-1])[::-1]


def _log_at_risk(
    rows: _RiskSetRows, log_w: npt.NDArray, times: npt.NDArray, m: int
) -> npt.NDArray:
    """The log of the sum of ``exp(log_w)`` over the rows at risk at each
    of the unique ``times`` (indices, of ``m``), summed over the risk set
    itself rather than as the difference of two sums. Rows are added as
    they enter, into a Fenwick tree of ``logaddexp`` keyed by their exit,
    and each time sums those still at risk: ``O((n + T) log m)``, in
    Python, so kept for the times where the difference is lost
    (:meth:`CoxRiskSets.log_risk_sums`)."""
    exit_at = m - rows.exit  # 1-based, reversed: a suffix is a prefix
    assert rows.entered is not None  # (only with delayed entry)
    order = np.argsort(rows.entered, kind="stable")
    entered = rows.entered[order]
    tree = [-np.inf] * (m + 1)
    out = np.empty(len(times))
    k = 0
    for q in np.argsort(times, kind="stable").tolist():
        t = int(times[q])
        while k < len(order) and entered[k] <= t:
            j = int(order[k])
            i = int(exit_at[j])
            v = float(log_w[j])
            while i <= m:
                tree[i] = float(np.logaddexp(tree[i], v))
                i += i & -i
            k += 1
        acc = -np.inf
        i = m - t
        while i > 0:
            acc = float(np.logaddexp(acc, tree[i]))
            i -= i & -i
        out[q] = acc
    return out


def _cox_information(
    Z: npt.NDArray,
    rows: _RiskSetRows,
    risk_w: npt.NDArray,
    s_u: npt.NDArray,
    s_u2: npt.NDArray,
    ZR: npt.NDArray,
    efron: tuple[npt.NDArray, ...] | None = None,
) -> npt.NDArray | None:
    """The observed information (Hessian of the negative partial
    log-likelihood) of a Breslow or Efron fit, without a ``p x p`` array
    per event time (#516).

    Per event time ``i`` the information is (Efron's form, Breslow's being
    ``c = 0`` with ``d`` copies of the one term)

        sum_j (Z2R - c Z2D) u - a a' u^2,   a = ZR - c ZD,  u = 1/(R - c D),

    over the ``d`` tied deaths, ``c = j / d``. The sum over ``j`` factors
    into the scalars ``s_u = sum u``, ``s_cu``, ``s_u2``, ``s_cu2`` and
    ``s_c2u2`` (#329, #515), so it is

        s_u Z2R - s_cu Z2D - s_u2 ZR ZR'
            + s_cu2 (ZR ZD' + ZD ZR') - s_c2u2 ZD ZD'.

    The ``Z2`` sums are where the cost was: ``Z2R`` sums ``w z z'`` over the
    risk set, which used to be built per event time as an ``(times x p x
    p)`` array (and again for the not-yet-entered rows and ``Z2D``) and
    weighted afterwards. Summed over the event times first,

        sum_i s_u(i) Z2R(i) = sum_k w_k z_k z_k' sum_{i: k at risk} s_u(i),

        sum_i s_cu(i) Z2D(i) = sum_{k dies} w_k z_k z_k' s_cu(i_k),

    which is one ``Z' diag(q) Z`` over the rows, with ``q`` from a
    cumulative sum of ``s_u`` (:meth:`_RiskSetRows.over_risk_set`). The
    outer-product terms are ``(times x p)`` matrix products.

    ``risk_w`` is each row's risk weight ``n exp(beta'Z)``, ``s_u`` is per
    event time, and ``s_u2`` and the ``Z``-weighted risk sums ``ZR`` are
    those of the times with a death only. ``efron`` carries Efron's tie
    terms, ``(death_w, s_cu, s_cu2, s_c2u2, ZR, ZD)``: the rows' death
    weight ``n_d exp(beta'Z)``, ``s_cu`` per event time, and the rest at
    the tied times only (elsewhere ``c = 0`` and they vanish); it is
    ``None`` for Breslow, or when no event time is tied.

    The not-yet-entered rows of left-truncated (start-stop) data need no
    term of their own: each row collects ``s_u`` only over the times at
    which it is at risk. ``None`` where that sum is rounding
    (:meth:`_RiskSetRows.over_risk_set_kept`); the caller then takes the
    information in logs (:meth:`CoxRiskSets.log_score_information`).
    """
    at_risk = rows.over_risk_set_kept(s_u)
    if at_risk is None:
        return None
    q = risk_w * at_risk
    if efron is None:
        return _information_of(Z, q, s_u2, ZR)
    death_w, s_cu = efron[:2]
    q = q - death_w * s_cu[rows.exit]
    return _information_of(Z, q, s_u2, ZR, efron[2:])


def _information_of(
    Z: npt.NDArray,
    q: npt.NDArray,
    s_u2: npt.NDArray,
    ZR: npt.NDArray,
    tied: tuple[npt.NDArray, ...] | None = None,
) -> npt.NDArray:
    """:func:`_cox_information` from the rows' weights ``q``, with Efron's
    terms at the tied times ``tied = (s_cu2, s_c2u2, ZR, ZD)``."""
    info = (Z.T * q) @ Z - (ZR.T * s_u2) @ ZR
    if tied is not None:
        s_cu2, s_c2u2, ZR_t, ZD_t = tied
        cross = (ZR_t.T * s_cu2) @ ZD_t
        info = info + cross + cross.T - (ZD_t.T * s_c2u2) @ ZD_t
    # The products above are symmetric only to rounding.
    return (info + info.T) / 2


class CoxInformation:
    """The observed information of a Breslow or Efron partial likelihood
    at the linear predictor ``eta``, as an operator on row values (#551).

    The information of :func:`_cox_information` is a quadratic form in the
    covariates, ``Z' M Z``, with ``M`` the ``n x n`` matrix

        M = diag(q) - R' diag(s_u2) R
            + R_t' diag(s_cu2) D_t + D_t' diag(s_cu2) R_t
            - D_t' diag(s_c2u2) D_t,

    ``R`` the risk-set sums at the times with a death (``R v`` sums
    ``n exp(eta) v`` over each risk set), and ``R_t`` and ``D_t`` the
    risk-set and death sums at Efron's tied times. ``M`` depends on
    ``eta`` alone, and each of its terms is a cumulative or grouped sum, so
    :meth:`apply` gives ``M v`` in ``O(n k)`` for ``k`` columns of row
    values, without ever forming a column per covariate: the information
    of covariates with many columns (a group indicator per frailty, say)
    is then ``Z' (M Z)`` at the cost of its products, and its products
    with a vector at the cost of one :meth:`apply`.

    Rows are taken in the order given; ``tl`` (default untruncated) are
    the entry times, as in the generators. ``sets`` are the risk sets of
    these rows, for a caller that has them (whatever their covariates).

    Where the generators take the score and information in logs
    (:meth:`CoxRiskSets.log_score_information`: a linear predictor
    beyond ``_DIRECT_ETA``, or a delayed-entry risk set all but cancelled
    by the rows yet to enter), so does the operator: every risk set's sums
    are divided by the set's own total before use, so that ``R v`` is the
    risk set's weighted mean of ``v``, and each row's weight at a time is
    ``exp(log(n e^eta) - log R)``, summed over its times at risk in logs.
    Directly, ``exp(eta)`` overflowed and ``1 / R^2`` with it, and ``M``
    was nan (#760). Elsewhere the direct sums are used, unchanged.
    """

    def __init__(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        eta: npt.NDArray,
        tie_method: str,
        tl: npt.NDArray | None = None,
        sets: CoxRiskSets | None = None,
    ) -> None:
        rs = sets
        if rs is None:
            x = np.asarray(x, dtype=float)
            if tl is None:
                tl = np.full(x.shape, -np.inf)
            rs = CoxRiskSets(x, np.zeros((x.size, 0)), c, n, tl)
        self.order = rs.order
        self.rs = rs
        self.tie_method = tie_method
        self.logs = False
        eta = np.asarray(eta, dtype=float)[self.order]
        direct = rs.direct(eta)
        if direct is None:
            self._in_logs(eta)
            return
        # (the risk sets' sums of exp(eta), as _risk_set_sums of ones)
        e, R = direct[0][:, 0], direct[1][:, 0]
        self.e = e
        self.r = rs.risk_n * e
        self.death_w = rs.death_n * e
        m = len(rs.gb_x.unique)
        self.m = m
        D = rs.gb_x.sum(self.death_w.reshape(-1, 1))[1][:, 0]
        s_u = np.zeros(m)
        self.tied = np.zeros(0, dtype=int)
        if tie_method == "breslow":
            self.active = np.flatnonzero(rs.n_d > 0)
            n_d = rs.n_d[self.active]
            s_u[self.active] = n_d / R[self.active]
            self.s_u2 = n_d / R[self.active] ** 2
        else:
            ties = rs.ties
            self.active = ties.active
            s_u2 = np.zeros(m)
            s_u[ties.one] = 1.0 / R[ties.one]
            s_u2[ties.one] = s_u[ties.one] ** 2
            if ties.tied.size:
                self.tied = ties.tied
                sums = ties.sums(R, D)
                s_u[ties.tied], s_cu_t, s_u2[ties.tied] = sums[:3]
                self.s_cu2, self.s_c2u2 = sums[3], sums[4]
                self.s_cu = np.zeros(m)
                self.s_cu[ties.tied] = s_cu_t
            self.s_u2 = s_u2[self.active]
        at_risk = rs.rows.over_risk_set_kept(s_u)
        if at_risk is None:
            # (the sum over a row's times at risk is rounding, #746)
            self._in_logs(eta)
            return
        self.q = self.r * at_risk
        if self.tied.size:
            self.q = self.q - self.death_w * self.s_cu[rs.rows.exit]

    def _in_logs(self, eta: npt.NDArray) -> None:
        # The operator's terms with every risk set's sums divided by the
        # set's total R (``log_R``): ``s_u`` and ``s_cu`` are R times
        # theirs, the squared terms R^2 times, and a row's weight at a time
        # is exp(log_w - log_R), as in log_score_information.
        rs = self.rs
        rows, m = rs.rows, len(rs.gb_x.unique)
        self.m = m
        self.logs = True
        if not np.all(np.isfinite(eta)):
            # (a linear predictor that is not finite)
            self.q = np.full(eta.shape, np.nan)
            return
        with np.errstate(divide="ignore"):
            self.log_w = np.log(rs.risk_n) + eta
            self.log_dw = np.log(rs.death_n) + eta
        log_R = rows.log_by_time(self.log_w[:, None], m)[:, 0]
        # (a time whose rows all have no weight has none of its own)
        L = np.where(np.isfinite(log_R), log_R, 0.0)
        self.L = L
        log_D = _grouped_logsumexp(rows.exit, self.log_dw[:, None], m)[:, 0]
        self.D = np.exp(log_D - L)
        s_u = np.zeros(m)
        s_cu = np.zeros(m)
        self.tied = np.zeros(0, dtype=int)
        if self.tie_method == "breslow":
            self.active = np.flatnonzero(rs.n_d > 0)
            s_u[self.active] = rs.n_d[self.active]
            self.s_u2 = rs.n_d[self.active]
        else:
            ties = rs.ties
            self.active = ties.active
            s_u2 = np.zeros(m)
            s_u[ties.one] = 1.0
            s_u2[ties.one] = 1.0
            if ties.tied.size:
                self.tied = ties.tied
                sums = ties.sums(np.ones(m), self.D)
                s_u[ties.tied], s_cu[ties.tied], s_u2[ties.tied] = sums[:3]
                self.s_cu2, self.s_c2u2 = sums[3], sums[4]
            self.s_u2 = s_u2[self.active]
        with np.errstate(divide="ignore"):
            log_v = np.log(s_u) - L
        self.q = np.exp(self.log_w + rows.log_by_row(log_v[:, None])[:, 0])
        if self.tied.size:
            self.death_share = np.exp(self.log_dw - L[rows.exit])
            self.q = self.q - self.death_share * s_cu[rows.exit]

    def _log_over_risk_set(self, per_time: npt.NDArray) -> npt.NDArray:
        # For each row, the sum over the times it is at risk of its weight
        # there, exp(log_w - log_R), times ``per_time`` (signed; ``m x k``):
        # the positive and negative parts each summed in logs
        rows = self.rs.rows
        out = []
        for part in (np.maximum(per_time, 0.0), np.maximum(-per_time, 0.0)):
            with np.errstate(divide="ignore"):
                log_v = np.log(part) - self.L[:, None]
            out.append(np.exp(self.log_w[:, None] + rows.log_by_row(log_v)))
        return out[0] - out[1]

    def _apply_in_logs(self, v: npt.NDArray) -> npt.NDArray:
        # ``M v`` for sorted row values ``v`` (``n x k``), in logs
        rs, rows, m = self.rs, self.rs.rows, self.m
        if not np.all(np.isfinite(self.q)):
            return np.full(v.shape, np.nan)
        # Each risk set's weighted mean of v (R v / R), of v less its least
        # value, which keeps every sum positive (its log defined)
        low = v.min(axis=0) if v.shape[0] else np.zeros(v.shape[1])
        with np.errstate(divide="ignore"):
            log_vp = np.log(v - low)
        log_Rv = rows.log_by_time(self.log_w[:, None] + log_vp, m)
        mean = np.exp(log_Rv - self.L[:, None]) + low
        per_time = np.zeros((m, v.shape[1]))
        per_time[self.active] = self.s_u2[:, None] * mean[self.active]
        if self.tied.size:
            # The deaths' sums of v, D v / R
            log_Dv = _grouped_logsumexp(
                rows.exit, self.log_dw[:, None] + log_vp, m
            )
            dead = np.exp(log_Dv - self.L[:, None]) + low * self.D[:, None]
            per_time[self.tied] -= self.s_cu2[:, None] * dead[self.tied]
        out = self.q[:, None] * v - self._log_over_risk_set(per_time)
        if self.tied.size:
            own = np.zeros((m, v.shape[1]))
            own[self.tied] = (
                self.s_cu2[:, None] * mean[self.tied]
                - self.s_c2u2[:, None] * dead[self.tied]
            )
            out += self.death_share[:, None] * own[rs.rows.exit]
        return out

    def _risk_set_sums(self, v: npt.NDArray) -> npt.NDArray:
        # Per event time, the sum of n exp(eta) v over its risk set
        rs = self.rs
        w = self.e.reshape(-1, 1) * v
        return rs.entered(at_risk_beta_Z(w, rs.n, rs.gb_x), w)

    def _over_risk_set(self, per_time: npt.NDArray) -> npt.NDArray:
        # For each row, the sum of per_time over the times it is at risk
        rows = self.rs.rows
        total = np.cumsum(per_time, axis=0)
        if rows.entered is None:
            return total[rows.exit]
        total = np.concatenate([np.zeros((1,) + per_time.shape[1:]), total])
        return total[rows.exit + 1] - total[rows.entered]

    def apply(self, v: npt.NDArray) -> npt.NDArray:
        """``M v`` for row values ``v`` (``n`` or ``n x k``), in the rows'
        given order."""
        v = np.asarray(v, dtype=float)
        flat = v.ndim == 1
        out = self.apply_sorted(v.reshape(v.shape[0], -1)[self.order])
        result = np.empty_like(out)
        result[self.order] = out
        return result[:, 0] if flat else result

    def apply_sorted(self, v: npt.NDArray) -> npt.NDArray:
        """``M v`` for row values ``v`` (``n x k``) given in time order
        (the rows' order ``order``), in that order: what :meth:`apply`
        does between putting the rows in time order and back. A caller
        that keeps its rows in time order (``CoxFrailty``'s products by
        group) skips both."""
        if self.logs:
            return self._apply_in_logs(v)
        ZR = self._risk_set_sums(v)
        per_time = np.zeros_like(ZR)
        per_time[self.active] = self.s_u2[:, None] * ZR[self.active]
        out = self.q[:, None] * v
        out -= self.r[:, None] * self._over_risk_set(per_time)
        if self.tied.size:
            death_sums = self.rs.gb_x.sum(self.death_w[:, None] * v)[1]
            ZD_t, ZR_t = death_sums[self.tied], ZR[self.tied]
            # R_t' diag(s_cu2) D_t v, then D_t' (diag(s_cu2) R_t v -
            # diag(s_c2u2) D_t v)
            per_time = np.zeros_like(ZR)
            per_time[self.tied] = self.s_cu2[:, None] * ZD_t
            out += self.r[:, None] * self._over_risk_set(per_time)
            per_time = np.zeros_like(ZR)
            per_time[self.tied] = (
                self.s_cu2[:, None] * ZR_t - self.s_c2u2[:, None] * ZD_t
            )
            out += self.death_w[:, None] * per_time[self.rs.rows.exit]
        return out


#: The most of Efron's terms that a baseline forms at once
_BLOCK = 1 << 16


class BaselineTimes:
    """What ``CoxPH.baseline`` works out of the rows' times, counts and
    censoring, whatever the coefficients: the distinct times ``x``, where
    each row sits on them (``exit``), the deaths ``d`` at each and which rows
    they are, the last time at or before each row's entry, and (``tied``) the
    times with tied deaths, by how many they have."""

    def __init__(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray | None = None,
    ) -> None:
        self.x = np.unique(x)
        self.size = self.x.size
        self.exit = np.searchsorted(self.x, x)
        self.event = c == 0
        self.died = self.exit[self.event]
        self.d = self.sum(self.died, n[self.event])
        #: The rows that entered after a time, and the last such time
        self.late = np.zeros(0, dtype=int)
        self.entry = self.late
        if tl is not None:
            k = np.searchsorted(self.x, tl, side="right") - 1
            self.late = np.flatnonzero(k >= 0)
            self.entry = k[self.late]

    @functools.cached_property
    def tied(self) -> "list[tuple[npt.NDArray, npt.NDArray]]":
        """``(l / m, times)``, the shares ``l = 0 .. m - 1`` of the times
        with ``m`` tied deaths, at most ``_BLOCK`` terms at once."""
        tied = np.flatnonzero(self.d > 1)
        size = np.round(self.d[tied]).astype(int)
        out = []
        for m in np.unique(size).tolist():
            at, some = tied[size == m], max(_BLOCK // m, 1)
            share = np.arange(m) / m
            for i in range(0, at.size, some):
                out.append((share, at[i : i + some]))
        return out

    def sum(self, at: npt.NDArray, values: npt.NDArray) -> npt.NDArray:
        """The ``values`` summed by the time ``at`` each is of, in order."""
        return np.bincount(at, weights=values, minlength=self.size)

    def efron(
        self, r: npt.NDArray, r_tied: npt.NDArray, own: bool = False
    ) -> Iterator[tuple[npt.NDArray, npt.NDArray]]:
        """For each number of tied deaths, its times and Efron's sums there,
        ``sum_l 1 / (r - (l / m) r_tied)``; with ``own`` each term times
        ``1 - l / m``, the share of the step that a row dying at the time is
        at risk for."""
        for frac, at in self.tied:
            steps = r[at, None] - frac * r_tied[at, None]
            yield at, np.sum((1.0 - frac if own else 1.0) / steps, axis=1)


def _sort_by_event_time(
    x: npt.NDArray,
    Z: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    order: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Put the rows in event-time ``order`` before building the closures.

    Nothing in the partial likelihood depends on the order of the rows --
    every quantity is aggregated to unique event times first -- but
    ``_GroupBy`` gets to skip its permutation when the keys already arrive
    grouped. One reordering of ``Z`` here replaces a gather of the per-row
    arrays on every ``jac_hess`` call (#329).

    The caller keeps the unsorted arrays: ``fit`` stores those on the model
    for the residual and diagnostic code, and the closures only ever hand
    back beta-shaped or unique-time-shaped results.
    """
    return x[order], Z[order], c[order], n[order], tl[order]


def at_risk_beta_Z(
    arr: npt.NDArray, n: npt.NDArray, gb_x: _GroupBy
) -> npt.NDArray:
    R = gb_x.sum(n * arr)[1]
    # Get the reverse cumulative sum
    return R[::-1].cumsum(axis=0)[::-1]


def not_yet_entered(pos: npt.NDArray, mass_by_tl: npt.NDArray) -> npt.NDArray:
    """Per unique event time, the total ``mass_by_tl`` of observations whose
    entry (left-truncation) time is at or after that event time — the amount
    to subtract from the reverse-cumulative at-risk sums so that a subject
    only enters the risk set strictly after its ``tl``.

    ``pos`` is ``searchsorted(unique_tl, unique_x, side="left")``. This is an
    exact suffix-sum gather and is valid for *signed* quantities (the
    Z-weighted score and information sums), unlike the previous scatter +
    ``minimum.accumulate`` forward fill, which is only a forward fill for
    positive non-increasing sequences and silently corrupted the gradient and
    Hessian of every delayed-entry / start-stop fit containing a negative
    covariate value (#250).
    """
    suffix = mass_by_tl[::-1].cumsum(axis=0)[::-1]
    pad = np.zeros((1,) + suffix.shape[1:])
    return np.concatenate([suffix, pad], axis=0)[pos]


def strata_labels(strata: npt.ArrayLike) -> tuple[npt.NDArray, npt.NDArray]:
    """The stratum labels as an array, and a mask of the missing ones.

    A label is missing when it is ``None``, ``NaN`` or pandas ``NA``. A
    list is read element by element: ``np.asarray(["a", np.nan])`` would
    turn the ``NaN`` into the string ``"nan"``, a stratum of its own.
    Missing entries of a list are filled with a present label, so the
    array keeps the dtype the present labels alone would give; they are
    dropped by the mask before the labels are used.
    """
    if isinstance(strata, (list, tuple)):
        values = list(strata)
        missing = np.array([is_missing_event(v) for v in values], dtype=bool)
        present = [v for v, m in zip(values, missing) if not m]
        fill = present[0] if present else 0
        arr = np.asarray([fill if m else v for v, m in zip(values, missing)])
        return arr, missing
    arr = np.asarray(strata)
    missing = np.asarray(isna(arr), dtype=bool).reshape(arr.shape)
    return arr, missing


def _kp_tie_term(
    eta: npt.NDArray, Z: npt.NDArray, d: int, derivs: bool = True
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """``log e_d`` of the risk-set scores ``exp(eta)``, with its gradient and
    Hessian in ``beta`` (``eta = Z @ beta`` over the risk set).

    ``e_d`` is the ``d``-th elementary symmetric polynomial -- the sum, over
    every ``d``-subset of the risk set, of the product of its scores -- which
    is the denominator of the Kalbfleisch-Prentice (discrete) tie term. It is
    evaluated by the Gail, Lubin & Rubinstein (1981) recursion over the risk
    set that R's ``coxph(ties="exact")`` also uses: with ``B_k(j)`` the value
    of ``e_k`` over the first ``j`` members,

        B_k(j) = B_k(j - 1) + r_j B_{k-1}(j - 1),

    and the same recursion differentiated once and twice gives the score and
    information. For fixed ``k`` that is a cumulative sum over ``j``, so the
    Python loop runs ``d`` times over vectorised risk-set arrays, O(d m p^2)
    in all. The same recursion used to run as a scalar autograd trace of
    ``m * d`` Python-level operations, re-traced for every gradient, which
    took minutes on a tie set of a hundred.

    Each row ``k`` is rescaled by its largest entry (the running ``log_scale``
    keeps the value) so ``e_d`` cannot overflow; derivatives are carried in
    the same scale, and only their ratios to ``e_d`` are used.
    """
    m, p = Z.shape
    if d > m - d:
        # e_d(v) = prod(v) * e_{m-d}(1/v): the complement runs fewer
        # iterations, and when every member of the risk set dies (d = m) it
        # runs none at all.
        log_e, g, h = _kp_tie_term(-eta, -Z, m - d, derivs)
        return float(eta.sum()) + log_e, Z.sum(axis=0) + g, h

    shift = float(eta.max()) if m else 0.0
    r = np.exp(eta - shift)
    B = np.ones(m + 1)
    dB = np.zeros((m + 1, p))
    d2B = np.zeros((m + 1, p, p))
    ZZ = Z[:, :, None] * Z[:, None, :] if derivs else None
    log_scale = 0.0
    for _ in range(d):
        Bp = B[:-1]
        B = np.concatenate([[0.0], np.cumsum(r * Bp)])
        if derivs:
            dBp, d2Bp = dB[:-1], d2B[:-1]
            t1 = dBp + Z * Bp[:, None]
            t2 = (
                d2Bp
                + Z[:, :, None] * dBp[:, None, :]
                + dBp[:, :, None] * Z[:, None, :]
                + ZZ * Bp[:, None, None]
            )
            dB = np.concatenate(
                [np.zeros((1, p)), np.cumsum(r[:, None] * t1, axis=0)]
            )
            d2B = np.concatenate(
                [
                    np.zeros((1, p, p)),
                    np.cumsum(r[:, None, None] * t2, axis=0),
                ]
            )
        # The cumulative sums only add non-negative terms, so the last entry
        # is the largest.
        scale = B[-1]
        if not scale > 0:
            # Every product of k scores underflowed: their range is wider
            # than a float's, as at a large beta (#728)
            break
        log_scale += np.log(scale)
        B = B / scale
        if derivs:
            dB = dB / scale
            d2B = d2B / scale
    else:
        log_e = log_scale + d * shift
        if not derivs:
            return log_e, np.zeros(p), np.zeros((p, p))
        g = dB[-1] / B[-1]
        return log_e, g, d2B[-1] / B[-1] - np.outer(g, g)
    if derivs:
        return _kp_tie_term_far(eta, Z, d)
    return _log_elementary(eta, d), np.zeros(p), np.zeros((p, p))


def _kp_tie_term_far(
    eta: npt.NDArray, Z: npt.NDArray, d: int
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """:func:`_kp_tie_term` for scores too far apart for the products of
    ``d`` of them to be formed with one scale, as at a large ``beta``
    (#746): the risk set taken in decreasing order of its scores, and each
    row ``k`` of the recursion scaled by the ``k``-th largest score. In
    that order ``e_k`` over the first ``j`` members is at least the
    product of the ``k`` largest scores, the first term the row adds, so
    every term a row keeps is within a factor of ``C(m, k)`` of the row's
    total, and the terms that underflow are below it by more than a
    float's range. The members above the ``k``-th add nothing to row
    ``k`` (each multiplies a product of ``k - 1`` of the members before
    it, of which there are fewer), and their scores, which would overflow
    on that scale, are not formed."""
    m, p = Z.shape
    order = np.argsort(-eta, kind="stable")
    eta, Z = eta[order], Z[order]
    B = np.ones(m + 1)
    dB = np.zeros((m + 1, p))
    d2B = np.zeros((m + 1, p, p))
    ZZ = Z[:, :, None] * Z[:, None, :]
    log_scale = 0.0
    for k in range(d):
        r = np.zeros(m)
        r[k:] = np.exp(eta[k:] - eta[k])
        Bp, dBp, d2Bp = B[:-1], dB[:-1], d2B[:-1]
        B = np.concatenate([[0.0], np.cumsum(r * Bp)])
        t1 = dBp + Z * Bp[:, None]
        t2 = (
            d2Bp
            + Z[:, :, None] * dBp[:, None, :]
            + dBp[:, :, None] * Z[:, None, :]
            + ZZ * Bp[:, None, None]
        )
        dB = np.concatenate([np.zeros((1, p)), np.cumsum(r[:, None] * t1, 0)])
        d2B = np.concatenate(
            [np.zeros((1, p, p)), np.cumsum(r[:, None, None] * t2, 0)]
        )
        scale = B[-1]
        if not scale > 0:
            # (wider apart than C(m, k) can be held, m in the thousands)
            nan = np.nan
            return (
                _log_elementary(eta, d),
                np.full(p, nan),
                np.full((p, p), nan),
            )
        log_scale += np.log(scale) + eta[k]
        B, dB, d2B = B / scale, dB / scale, d2B / scale
    g = dB[-1] / B[-1]
    return float(log_scale), g, d2B[-1] / B[-1] - np.outer(g, g)


def _log_elementary(eta: npt.NDArray, d: int) -> float:
    """``log e_d`` of the scores ``exp(eta)`` (see :func:`_kp_tie_term`),
    by the same recursion taken in logs: for scores too far apart for
    their products to be formed (#728)."""
    log_B = np.zeros(len(eta) + 1)
    for _ in range(d):
        log_B = np.r_[-np.inf, np.logaddexp.accumulate(eta + log_B[:-1])]
    return float(log_B[-1])


def _weighted_moments(
    eta: npt.NDArray, Z: npt.NDArray
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """``log sum exp(eta)`` with the ``exp(eta)``-weighted mean and
    covariance of the rows of ``Z``."""
    shift = eta.max()
    w = np.exp(eta - shift)
    total = w.sum()
    w = w / total
    mean = w @ Z
    Zc = Z - mean
    cov = (w[:, None] * Zc).T @ Zc
    return float(shift + np.log(total)), mean, cov


# DeLong et al. integrand, integrated over ``w = log t``: points further than
# this many log-units below the mode contribute below 1e-26 relative, and the
# coarse grid used to bracket the mode steps by ``_EXACT_COARSE_STEP``.
_EXACT_DROP = 60.0
_EXACT_COARSE_STEP = 0.1
_EXACT_NODES = 401

#: While a proof of the maximum is made (:func:`slope_errors`): a list to
#: which each exact-ties term adds the most that the integration can put
#: each part of its slope wrong. ``None`` otherwise, and nothing is
#: worked out.
_SLOPE_ERRORS: ContextVar["list[npt.NDArray] | None"] = ContextVar(
    "cox_exact_slope_errors", default=None
)


@contextmanager
def slope_errors() -> Iterator["list[npt.NDArray]"]:
    """A list that fills with the bounds on the integration's error in the
    slope, one for each exact-ties term worked out inside the ``with``:
    their sum bounds the error of the whole slope. No value of the
    likelihood is changed."""
    found: list[npt.NDArray] = []
    token = _SLOPE_ERRORS.set(found)
    try:
        yield found
    finally:
        _SLOPE_ERRORS.reset(token)


def trapezoid_error(d: int, step: float) -> float:
    """The most that the trapezoid rule over the whole line, with this
    ``step`` between its points, can be off for the exact-ties integral of
    ``d`` deaths, as a share of the integral::

        2 cos(a)^-(d + 1) / (exp(2 pi a / step) - 1)

    for any ``a`` between 0 and ``pi / 2`` (Theorem 10 of
    ``docs/proofs/semiparametric.rst``). Each value of ``a`` gives a
    bound, and the lowest of 200 is returned.

    Examples
    --------
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     cox_likelihood,
    ... )
    >>> cox_likelihood.trapezoid_error(2, 0.06) < 1e-50
    True
    >>> cox_likelihood.trapezoid_error(2, 6.0) > 1
    True
    """
    a = np.linspace(0.005, 1.0, 200) * (np.pi / 2 - 0.005)
    turns = 2 * np.pi * a / step
    # log(e^t - 1), written not to overflow
    log_error = (
        np.log(2.0)
        - (d + 1) * np.log(np.cos(a))
        - turns
        - np.log(-np.expm1(-turns))
    )
    return float(np.exp(min(log_error.min(), 700.0)))


def _exact_mean_error(
    d: int, nodes: npt.NDArray, g: npt.NDArray, total: float
) -> float:
    """The most that a mean of a quantity between 0 and 1 over the
    exact-ties integrand can be off, taken by the trapezoid rule at
    ``nodes``, where the integrand's log is ``g`` and its sum, as a share
    of its largest value there, ``total``.

    What the rule leaves out beyond an end is bounded by concavity: ``g``
    falls on at least as steeply as from its highest node to that end. A
    share ``e`` in both the integral and the quantity's is at most ``2 e /
    (1 - e)`` in the mean."""
    step = float(nodes[1] - nodes[0])
    top = int(np.argmax(g))
    left = 0.0
    for end in (0, -1):
        fall = float(g[top] - g[end])
        away = abs(float(nodes[top] - nodes[end]))
        if not fall > 0:
            return np.inf
        left += np.exp(-fall) * away / fall
    left /= step * total
    line = trapezoid_error(d, step)
    share = line + left * (1 + line)
    return 2 * share / (1 - share) if share < 1 else np.inf


def _exact_tie_term(
    eta_d: npt.NDArray,
    Z_d: npt.NDArray,
    eta_w: npt.NDArray,
    Z_w: npt.NDArray,
    derivs: bool = True,
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """``log`` of the exact (average-over-orderings) tie contribution, with
    its gradient and Hessian in ``beta``.

    For ``d`` tied deaths with scores ``a_j = exp(eta_j)`` and the rest of the
    risk set scoring ``W = sum exp(eta_w)``, the sum over the ``d!`` orderings
    of the sequential Cox terms equals (DeLong, Guirguis & So 1994)

        L = int_0^inf prod_j (1 - exp(-a_j t / W)) exp(-t) dt,

    the formula SAS uses for ``TIES=EXACT``. This replaces an O(2^d) subset
    recursion that was capped at twelve ties and still took tens of seconds
    to fit. In ``w = log t`` the log-integrand

        g(w) = sum_j log(1 - exp(-c_j e^w)) - e^w + w,   c_j = a_j / W,

    is concave, so the integrand is a single smooth bump. A coarse grid
    brackets the region within ``_EXACT_DROP`` log-units of its peak and the
    trapezoid rule on a fine grid there -- spectrally accurate for a smooth,
    negligible-at-the-ends integrand -- gives ``L`` to machine precision. The
    score and information follow by differentiating under the integral:
    with ``E`` the expectation over the normalised integrand,

        d log L = E[dg],   d2 log L = E[d2g] + Var[dg].
    """
    d, p = Z_d.shape
    if eta_w.size == 0:
        # Everyone left at risk dies: every ordering's product telescopes
        # and the orderings sum to exactly one.
        return 0.0, np.zeros(p), np.zeros((p, p))

    lse_w, mean_w, cov_w = _weighted_moments(eta_w, Z_w)
    log_c = eta_d - lse_w
    if not np.all(np.isfinite(log_c)):
        # (a linear predictor that is not finite, #728)
        return np.nan, np.full(p, np.nan), np.full((p, p), np.nan)

    def log_integrand(w: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        log_x = log_c[None, :] + w[:, None]
        # Beyond e^700 a factor is 1 to the last bit (and x would
        # overflow, #728)
        x = np.exp(np.minimum(log_x, 700.0))
        with np.errstate(divide="ignore"):
            # log(1 - e^-x), which is log x where x underflows to 0: at a
            # large beta every node can be that far out (#728).
            g_j = np.where(x > 0, np.log(-np.expm1(-x)), log_x)
        g = g_j.sum(axis=1) - np.exp(w) + w
        return g, x

    # The mode lies in (0, log(d + 1)): g' = sum x/(e^x - 1) - e^w + 1 with
    # every summand in (0, 1). g falls at least as fast as w - e^w to the left
    # and as (d + 1)(w - e^w) to the right, so this range contains every point
    # within _EXACT_DROP of the peak.
    coarse = np.arange(
        -(_EXACT_DROP + 2.0), np.log(d + 1.0) + 4.0, _EXACT_COARSE_STEP
    )
    g_coarse = log_integrand(coarse)[0]
    # g is concave, so the points above the threshold form one run; a coarse
    # point below it bounds the region from outside on each side.
    inside = np.flatnonzero(g_coarse >= g_coarse.max() - _EXACT_DROP)
    lo = coarse[max(inside[0] - 1, 0)]
    hi = coarse[min(inside[-1] + 1, coarse.size - 1)]

    nodes = np.linspace(lo, hi, _EXACT_NODES)
    step = nodes[1] - nodes[0]
    g, x = log_integrand(nodes)
    g_max = g.max()
    weight = np.exp(g - g_max)
    total = weight.sum()
    log_L = float(g_max + np.log(step * total))
    if not derivs:
        return log_L, np.zeros(p), np.zeros((p, p))

    # q = x / (e^x - 1) = d/dlog(x) of log(1 - e^-x), written to stay finite
    # for large x; q -> 1 as x -> 0 (a node that underflowed to x = 0).
    one_minus = -np.expm1(-x)
    positive = x > 0
    safe = np.where(positive, one_minus, 1.0)
    q = np.where(positive, x * np.exp(-x) / safe, 1.0)
    # x q'(x), the second log-derivative, is q (1 - x / (1 - e^-x)).
    xq = np.where(positive, q * (1.0 - x / safe), 0.0)

    Zc = Z_d - mean_w
    dg = q @ Zc
    d2g = (
        np.einsum("nd,dp,dq->npq", xq, Zc, Zc)
        - q.sum(axis=1)[:, None, None] * cov_w
    )
    prob = weight / total
    mean_dg = prob @ dg
    errors = _SLOPE_ERRORS.get()
    if errors is not None:
        errors.append(
            _exact_mean_error(d, nodes, g, total) * np.abs(Zc).sum(axis=0)
        )
    hess = (
        np.einsum("n,npq->pq", prob, d2g)
        + np.einsum("n,np,nq->pq", prob, dg, dg)
        - np.outer(mean_dg, mean_dg)
    )
    return log_L, mean_dg, hess


_NEWTON_MAX_ITER = 20
_NEWTON_MAX_HALVINGS = 40


def newton_raphson(
    neg_ll: Callable,
    jac: Callable,
    beta: npt.NDArray,
    tol: float,
    score: npt.NDArray,
    hess: npt.NDArray,
) -> OptimizeResult | None:
    """Newton-Raphson with step-halving on the negative partial
    log-likelihood, the standard Cox algorithm (R's ``coxph``, lifelines):
    a handful of information matrices where ``root(hybr)`` built one for
    each of its ~16 evaluations (#516).

    ``score`` and ``hess`` are ``jac(beta)`` at the start. A step that
    does not decrease ``neg_ll`` (beyond rounding) is halved. The iteration
    has converged when a full step is at most ``tol`` in size measured
    by the information, ``sqrt(step' H step) <= tol`` -- ``tol`` standard
    errors, so the scale of the covariates does not matter, and the error
    left after that step is of the order of its square. Rounding stops
    the step shrinking near ``1e-16 sqrt(events)``; a step that has
    stopped shrinking once below ``1e-8`` is taken as converged there.

    Returns ``None`` -- the caller then uses the root-finder -- when an
    information matrix is singular or not finite, when halving finds no
    decrease, or after ``_NEWTON_MAX_ITER`` steps, which is where a
    likelihood with no finite maximum (#392) ends up. Otherwise the
    result carries ``jac`` and ``hess`` at the solution.
    """
    beta = np.atleast_1d(np.asarray(beta, dtype=float))
    f = float(neg_ll(beta))
    if not np.isfinite(f):
        return None
    lam_prev = np.inf
    for it in range(1, _NEWTON_MAX_ITER + 1):
        score = np.atleast_1d(score)
        hess = np.atleast_2d(hess)
        if not (np.all(np.isfinite(score)) and np.all(np.isfinite(hess))):
            return None
        try:
            step = np.linalg.solve(hess, score)
        except np.linalg.LinAlgError:
            return None
        lam = float(np.sqrt(np.abs(score @ step)))
        if not (np.all(np.isfinite(step)) and np.isfinite(lam)):
            return None
        slack = 1e3 * np.finfo(float).eps * max(abs(f), 1.0)
        t = 1.0
        for _ in range(_NEWTON_MAX_HALVINGS):
            new = beta - t * step
            f_new = float(neg_ll(new))
            if np.isfinite(f_new) and f_new <= f + slack:
                break
            t /= 2
        else:
            return None
        beta, f = new, f_new
        score, hess = jac(beta)
        full = t == 1.0
        if full and (lam <= tol or (lam <= 1e-8 and lam >= lam_prev / 2)):
            return OptimizeResult(
                x=beta,
                fun=f,
                jac=np.atleast_1d(score),
                hess=np.atleast_2d(hess),
                nit=it,
                success=True,
                status=0,
                message="Newton-Raphson converged",
            )
        lam_prev = lam if full else np.inf
    return None


def _combine_generators(gens: list) -> tuple[Callable, Callable]:
    """Sum per-stratum ``(log_like, jac_hess)`` generators into one.

    The Cox partial likelihood factorises across strata: with a separate
    baseline hazard per stratum and a *shared* coefficient vector, the total
    log-likelihood (and hence its score and observed information) is the sum
    of the per-stratum contributions. Risk sets never cross a stratum
    boundary because each stratum's score/information is built only from its
    own observations.
    """

    def neg_ll(beta: npt.NDArray) -> float:
        return sum(g[0](beta) for g in gens)

    def jac_hess(beta: npt.NDArray) -> tuple:
        jac_total = None
        hess_total = None
        for g in gens:
            j, h = g[1](beta)
            jac_total = j if jac_total is None else jac_total + j
            hess_total = h if hess_total is None else hess_total + h
        return jac_total, hess_total

    return neg_ll, jac_hess


def combined_generators(
    func_generator: Callable, strata_args: list
) -> tuple[Callable, Callable]:
    """The stratified likelihood and its derivatives: ``func_generator``
    (a tie method's generator) on each stratum's ``(x, Z, c, n, tl)``,
    summed (``_combine_generators``). A stratified fit's model keeps its
    likelihood as this function and its arguments, so it pickles
    (#573)."""
    return _combine_generators([func_generator(*a) for a in strata_args])


_TINY = float(np.finfo(float).tiny)


def baseline_at_origin(
    beta: npt.NDArray,
    center: npt.NDArray,
    Z: npt.NDArray,
    r: npt.NDArray,
    h0: npt.NDArray,
    what: str = "baseline hazard",
    hint: str | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The risk weights ``r`` and baseline increments ``h0`` fitted at the
    covariate ``center`` moved to ``Z = 0`` (#463), as R's
    ``basehaz(fit, centered = FALSE)``: ``h0 * exp(-beta'center)`` and
    ``r * exp(beta'center)``, computed on the log scale.

    Refused, with a ``ValueError`` that points to ``center=True``, where
    that is not representable: a positive increment underflows (to 0 or a
    subnormal number) or overflows, a risk weight does, or ``exp(beta'Z)``
    overflows on the fitted rows ``Z`` -- the covariates are too far from
    0 for a baseline there to mean anything in floating point. ``hint``
    ends the refusal in place of the advice to fit with ``center=True``,
    for a fit that has no such option (CoxFrailty).
    """
    beta = np.asarray(beta, dtype=float)
    shift = float(np.dot(beta, center))
    with np.errstate(all="ignore"):
        lp = np.asarray(Z, dtype=float) @ beta
        h0_0 = np.exp(np.log(h0) - shift)
        r_0 = np.exp(np.log(r) + shift)
    ok = (
        bool(np.all(np.abs(lp) < LOG_MAX))
        and bool(np.all(np.isfinite(h0_0)) and np.all(np.isfinite(r_0)))
        and bool(np.all(h0_0[h0 > 0] >= _TINY))
        and bool(np.all(r_0[r > 0] >= _TINY))
    )
    if not ok:
        # Whether the move itself takes a value out of range (one that is
        # in range at the centre); if not, the rows' exp(beta'Z) is what
        # overflows, and the refusal says so (#777).
        held = np.isfinite(r) & (r >= _TINY)
        jumps = np.isfinite(h0) & (h0 >= _TINY)
        move_fails = not (
            np.all(np.isfinite(h0_0[jumps]))
            and np.all(np.isfinite(r_0[held]))
            and np.all(h0_0[jumps] >= _TINY)
            and np.all(r_0[held] >= _TINY)
        )
        raise baseline_at_origin_error(
            what,
            center,
            shift,
            -shift,
            " (as it does when a covariate separates the events, and the "
            "coefficients run off towards infinity)",
            None if move_fails else lp,
            **({} if hint is None else {"hint": hint}),
        )
    return r_0, h0_0


#: The warning of a fit with no finite maximum whose baseline stays at the
#: covariate means because it cannot be moved to ``Z = 0``.
KEPT_AT_CENTER = (
    "The baseline is kept at the covariate means (model.center = {}), as "
    "with center=True, not moved to Z = 0: with no finite maximum the "
    "coefficients ran off, and exp(beta'Z) over- or underflows on the "
    "covariates as given, so a baseline at Z = 0 cannot be represented. "
    "Predictions are those of the runaway estimate (see the 'No finite "
    "maximum' warning); for a baseline at Z = 0, remove or coarsen the "
    "separating covariates, or use a penalised fit."
)


def baselines_at_origin(
    beta: npt.NDArray,
    center: npt.NDArray,
    Z: npt.NDArray,
    baselines: list[tuple[npt.NDArray, npt.NDArray]],
    maximum: str,
) -> tuple[list[tuple[npt.NDArray, npt.NDArray]], bool]:
    """Each ``(r, h0)`` of ``baselines`` moved to ``Z = 0`` by
    :func:`baseline_at_origin`, and ``True``; or, for a fit with no finite
    maximum whose move cannot be represented, the baselines as given (at
    ``center``), and ``False``, with one warning saying so.

    A fit with no finite maximum has coefficients that ran off, so
    ``exp(beta'Z)`` can overflow on the rows as given; refusing it then
    would turn the warning a separated fit gives into an error, and only
    for ``center=False``. It is kept where it was fitted, as
    ``center=True`` keeps it. A fit with a maximum is refused as before.
    """
    try:
        moved = [
            baseline_at_origin(beta, center, Z, r, h0) for r, h0 in baselines
        ]
    except ValueError:
        if maximum != "no finite maximum":
            raise
        if not maximum_warnings_quiet():
            warnings.warn(
                KEPT_AT_CENTER.format(
                    "[" + ", ".join(f"{v:.4g}" for v in np.ravel(center)) + "]"
                ),
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return list(baselines), False
    return moved, True


def cox_at_risk_mask(
    x: npt.NDArray, tl: npt.NDArray, tau: float
) -> npt.NDArray:
    """The Cox risk-set convention, in one place (#299): a row is at risk
    at event time ``tau`` once it has entered (``tl < tau`` — strict, so a
    start-stop row is not at risk at its own entry time) and until it
    exits (``x >= tau`` — inclusive, so a row is at risk at its own event
    or censoring time)."""
    return (tl < tau) & (x >= tau)


class CoxLikelihoodMixin:
    """The partial-likelihood generators of :class:`CoxPH_`, which
    inherits this mixin: each ``create_*_ll_jac_hess`` returns the
    negative partial log-likelihood and a function giving its gradient and
    Hessian (the observed information) for one tie method."""

    def create_efron_ll_jac_hess(
        self,
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        sets: CoxRiskSets | None = None,
    ) -> tuple[Callable, Callable]:
        # The reference used to compute the jacobian and hessian
        # was https://mathweb.ucsd.edu/~rxu/math284/slect5.pdf
        # Left-truncation is handled by subtracting the pre-entry risk set
        # (``Ri - TRi``) below, so delayed-entry data is fitted correctly.
        # ``sets`` are the risk sets of these rows, for a caller that has
        # them (whatever their covariates).
        rs = CoxRiskSets(x, Z, c, n, tl) if sets is None else sets.of(Z)
        Z, gb_x, n_d_x, n = rs.Z, rs.gb_x, rs.n_d_x, rs.n
        death_n, risk_n, rows = rs.death_n, rs.risk_n, rs.rows

        # Efron's tie terms depend on the deaths only.
        m = len(gb_x.unique)
        ties = rs.ties
        one, tied = ties.one, ties.tied

        def log_like(beta: npt.NDArray) -> float:
            with np.errstate(over="ignore", invalid="ignore"):
                beta_z = Z @ beta
            if not np.all(np.isfinite(beta_z)):
                # (a coefficient or linear predictor that is not finite)
                return np.nan

            S_dz = gb_x.sum(n_d_x * beta_z.reshape(-1, 1))[1].reshape(-1, 1)
            direct = rs.direct(beta_z)
            if direct is None:
                log_R, log_D = rs.log_risk_sums(beta_z)
                efron_denom = ties.log_denominator_of_logs(log_R, log_D)
                return -(S_dz.sum() - efron_denom.sum())
            e_beta_z, Ri = direct

            Di = gb_x.sum(n_d_x * e_beta_z)[1]

            efron_denom = ties.log_denominator(Ri.reshape(m), Di.reshape(m))

            like = S_dz.sum() - efron_denom.sum()
            return -like

        def jac_hess(beta: npt.NDArray) -> tuple:
            # This line troubled me for longer than I care
            # to admit. I was using n, but it is only the
            # number of deaths at each point, n_d_x

            # Only call this once.. Yay.
            with np.errstate(over="ignore", invalid="ignore"):
                beta_z = Z @ beta
            direct = rs.direct(beta_z)
            if direct is None:
                # Summed directly, the information underflows, or the
                # mass yet to enter all but cancels a risk set (#746)
                return rs.log_score_information(beta_z, ties)
            e_beta_z, Ri = direct
            z_e_beta_z = Z * e_beta_z

            # Subtract the not-yet-entered mass from the risk sums.
            ZRi = rs.entered(at_risk_beta_Z(z_e_beta_z, n, gb_x), z_e_beta_z)

            Di = gb_x.sum(n_d_x * e_beta_z)[1]
            ZDi = gb_x.sum(n_d_x * z_e_beta_z)[1]

            # As ``efron_jac``, with the tie sums kept for the information.
            R = Ri.reshape(m)
            D = Di.reshape(m)
            sums = ties.sums(R, D) if tied.size else ()
            expected_S_d = ties.expected(R, ZRi, ZDi, sums)

            diff = rs.S_d - expected_S_d
            jacobian = -diff.sum(axis=0)

            # Observed information (Hessian of the negative log-likelihood),
            # positive definite, so ``inv(hess)`` gives the parameter
            # covariance directly; see ``_cox_information`` for the sums.
            # A time with one death term has u = 1 / R.
            s_u = np.zeros(m)
            s_u2 = np.zeros(m)
            s_u[one] = 1.0 / R[one]
            s_u2[one] = s_u[one] ** 2
            efron = None
            if tied.size:
                s_u[tied], s_cu_t, s_u2[tied], s_cu2, s_c2u2 = sums
                s_cu = np.zeros(m)
                s_cu[tied] = s_cu_t
                efron = (
                    death_n * e_beta_z[:, 0],
                    s_cu,
                    s_cu2,
                    s_c2u2,
                    ZRi[tied],
                    ZDi[tied],
                )
            active = ties.active
            hess_matrix = _cox_information(
                Z,
                rows,
                risk_n * e_beta_z[:, 0],
                s_u,
                s_u2[active],
                ZRi[active],
                efron,
            )
            if hess_matrix is None:
                return rs.log_score_information(beta_z, ties)

            return jacobian, hess_matrix

        return log_like, jac_hess

    def create_breslow_ll_jac_hess(
        self,
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        sets: CoxRiskSets | None = None,
    ) -> tuple[Callable, Callable]:
        # The reference used to compute the jacobian and hessian
        # was https://mathweb.ucsd.edu/~rxu/math284/slect5.pdf
        # Left-truncation is handled by subtracting the pre-entry risk set
        # (``Ri - TRi``) below, so delayed-entry data is fitted correctly.
        # ``sets`` are the risk sets of these rows, for a caller that has
        # them (whatever their covariates).
        rs = CoxRiskSets(x, Z, c, n, tl) if sets is None else sets.of(Z)
        Z, gb_x, n_d_x, n, n_d = rs.Z, rs.gb_x, rs.n_d_x, rs.n, rs.n_d
        risk_n, rows = rs.risk_n, rs.rows
        # The times with a death, the only ones the information sums over.
        active = n_d > 0
        n_d_active = n_d[active]

        # Create the log_like function for the data
        def log_like(beta: npt.NDArray) -> float:
            with np.errstate(over="ignore", invalid="ignore"):
                beta_z = Z @ beta
            if not np.all(np.isfinite(beta_z)):
                # (a coefficient or linear predictor that is not finite)
                return np.nan
            di_beta_z = gb_x.sum(n_d_x * beta_z.reshape(-1, 1))[1].reshape(
                -1, 1
            )
            direct = rs.direct(beta_z)
            if direct is None:
                log_R = rs.log_risk_sums(beta_z)[0]
                active = n_d > 0
                return -(di_beta_z.sum() - n_d[active] @ log_R[active])
            Ri = direct[1]

            Ri = np.log(Ri)
            Ri = n_d.reshape(-1, 1) * Ri

            like = di_beta_z - Ri

            return -like.sum()

        def jac_hess(beta: npt.NDArray) -> tuple:
            # Only call this once.. Yay.
            with np.errstate(over="ignore", invalid="ignore"):
                beta_z = Z @ beta
            direct = rs.direct(beta_z)
            if direct is None:
                # Summed directly, the information underflows, or the
                # mass yet to enter all but cancels a risk set (#746)
                return rs.log_score_information(beta_z, None)
            e_beta_z, Ri = direct
            z_e_beta_z = Z * e_beta_z

            # Subtract the not-yet-entered mass from the risk sums.
            ZRi = rs.entered(at_risk_beta_Z(z_e_beta_z, n, gb_x), z_e_beta_z)

            EZ = ZRi / Ri
            EZ = n_d.reshape(-1, 1) * EZ

            jacobian = -(rs.S_d - EZ).sum(axis=0)

            # Breslow's information is Efron's with every tie weight c = 0:
            # per death time n_d (Z2R / R - ZR ZR' / R^2); see
            # ``_cox_information``.
            R = Ri[:, 0]
            s_u = np.zeros(len(R))
            s_u[active] = n_d_active / R[active]
            hess_matrix = _cox_information(
                Z,
                rows,
                risk_n * e_beta_z[:, 0],
                s_u,
                n_d_active / R[active] ** 2,
                ZRi[active],
            )
            if hess_matrix is None:
                return rs.log_score_information(beta_z, None)

            return jacobian, hess_matrix

        return log_like, jac_hess

    def _prepare_exact_tie_data(
        self,
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
    ) -> tuple:
        """Expand count-weighted rows and pre-compute, per event time, the
        death rows, the (delayed-entry-aware) risk-set rows, and the death
        covariate sum. Shared by the ``exact`` and ``kalbfleisch-prentice``
        generators.

        Counts ``n`` are expanded into individual rows -- a row with a count of
        two events is genuinely two tied deaths -- so the exact and discrete
        tie formulae see the true multiplicity. Non-integer counts have no such
        interpretation and are rejected.
        """
        n = np.asarray(n, dtype=float)
        n_int = np.round(n).astype(int)
        if np.any(n_int < 1) or np.any(np.abs(n - n_int) > 1e-9):
            raise ValueError(
                "The 'exact' and 'kalbfleisch-prentice' tie methods require "
                "integer counts n (each row is expanded to n identical "
                "observations); use 'efron' or 'breslow' for fractional "
                "weights."
            )
        rep = np.repeat(np.arange(len(x)), n_int)
        xe = np.asarray(x, dtype=float)[rep]
        ce = np.asarray(c, dtype=int)[rep]
        tle = np.asarray(tl, dtype=float)[rep]
        Ze = np.asarray(Z, dtype=float)[rep]

        event_times = np.unique(xe[ce == 0])
        death_idx = []
        risk_idx = []
        death_Z_sum = []
        for tau in event_times:
            d_mask = (xe == tau) & (ce == 0)
            r_mask = cox_at_risk_mask(xe, tle, tau)
            death_idx.append(np.where(d_mask)[0])
            risk_idx.append(np.where(r_mask)[0])
            death_Z_sum.append(Ze[d_mask].sum(axis=0))
        return Ze, event_times, death_idx, risk_idx, np.array(death_Z_sum)

    @staticmethod
    def _tie_term_ll_jac_hess(
        n_events: int,
        term: Callable[[npt.NDArray, int, bool], tuple],
    ) -> tuple[Callable, Callable]:
        """Sum per-event-time ``term(eta, i, derivs) -> (log L_i, grad,
        hess)`` contributions into the ``(neg_ll, jac_hess)`` contract used
        by :meth:`fit` (the gradient and Hessian of the *negative*
        log-likelihood, so the Hessian is the observed information)."""

        def total(beta: npt.NDArray, derivs: bool) -> tuple:
            beta = np.asarray(beta, dtype=float)
            p = beta.shape[0]
            ll, score, hess = 0.0, np.zeros(p), np.zeros((p, p))
            for i in range(n_events):
                ll_i, g_i, h_i = term(beta, i, derivs)
                ll += ll_i
                score = score + g_i
                hess = hess + h_i
            return -ll, -score, -hess

        def neg_ll(beta: npt.NDArray) -> float:
            # Finite at any finite linear predictor (#728); one that
            # overflows is not finite, and the value then nan, quietly
            with np.errstate(over="ignore", invalid="ignore"):
                value = float(total(beta, False)[0])
            return value if np.isfinite(value) else np.nan

        def jac_hess(beta: npt.NDArray) -> tuple:
            _, score, hess = total(beta, True)
            return score, hess

        return neg_ll, jac_hess

    def create_kalbfleisch_prentice_ll_jac_hess(
        self,
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
    ) -> tuple[Callable, Callable]:
        """Kalbfleisch-Prentice discrete (conditional-logistic) tie handling.

        Treats tied event times as genuinely discrete: the contribution of a
        tie set ``D`` (``d`` deaths) with risk set ``R`` is

            exp(b' * sum_{j in D} Z_j) / e_d({exp(Z_k'b) : k in R}),

        where ``e_d`` is the ``d``-th elementary symmetric polynomial of the
        risk-set scores -- i.e. the sum over all ``d``-subsets of ``R`` of the
        product of their scores. This is the exact discrete
        proportional-hazards (Cox 1972 discrete model / Kalbfleisch-Prentice)
        likelihood, R's ``ties="exact"``. ``e_d`` and its derivatives come
        from the polynomial recursion in :func:`_kp_tie_term`.
        """
        Ze, event_times, death_idx, risk_idx, S = self._prepare_exact_tie_data(
            x, Z, c, n, tl
        )
        Z_risk = [Ze[r] for r in risk_idx]
        ds = [len(d) for d in death_idx]

        def term(beta: npt.NDArray, i: int, derivs: bool) -> tuple:
            log_e, g, h = _kp_tie_term(
                Z_risk[i] @ beta, Z_risk[i], ds[i], derivs
            )
            return float(S[i] @ beta) - log_e, S[i] - g, -h

        return self._tie_term_ll_jac_hess(len(event_times), term)

    def create_exact_ll_jac_hess(
        self,
        x: npt.NDArray,
        Z: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
    ) -> tuple[Callable, Callable]:
        """Exact (average-over-orderings) partial-likelihood tie handling.

        Appropriate when ties arise from coarse rounding of an underlying
        continuous time. Each tie set is treated as having occurred in an
        unknown order and its contribution is the sequential Cox partial
        likelihood summed over all orderings of the tied deaths, evaluated
        as the DeLong et al. integral (SAS's ``TIES=EXACT``; see
        :func:`_exact_tie_term`). Reduces to Breslow/Efron when there are no
        ties.
        """
        Ze, event_times, death_idx, risk_idx, S = self._prepare_exact_tie_data(
            x, Z, c, n, tl
        )
        Z_death = [Ze[d] for d in death_idx]
        # The rest of the risk set: at risk at the time but not dying there.
        survivors = [np.setdiff1d(r, d) for r, d in zip(risk_idx, death_idx)]
        Z_surv = [Ze[s] for s in survivors]
        Z_risk = [Ze[r] for r in risk_idx]

        def term(beta: npt.NDArray, i: int, derivs: bool) -> tuple:
            if len(death_idx[i]) == 1:
                # A single death needs no ordering: a_j / sum over the risk
                # set, the Breslow term, in closed form.
                lse, mean, cov = _weighted_moments(Z_risk[i] @ beta, Z_risk[i])
                return float(S[i] @ beta) - lse, S[i] - mean, -cov
            return _exact_tie_term(
                Z_death[i] @ beta,
                Z_death[i],
                Z_surv[i] @ beta,
                Z_surv[i],
                derivs,
            )

        return self._tie_term_ll_jac_hess(len(event_times), term)

    def _resolve_func_generator(self, tie_method: str) -> Callable[..., Any]:
        """Map a ``tie_method`` name to its likelihood generator."""
        generators: dict[str, Callable[..., Any]] = {
            "efron": self.create_efron_ll_jac_hess,
            "breslow": self.create_breslow_ll_jac_hess,
            "exact": self.create_exact_ll_jac_hess,
            "kalbfleisch-prentice": (
                self.create_kalbfleisch_prentice_ll_jac_hess
            ),
            "kp": self.create_kalbfleisch_prentice_ll_jac_hess,
        }
        check_option("tie_method", tie_method, generators)
        return generators[tie_method]
