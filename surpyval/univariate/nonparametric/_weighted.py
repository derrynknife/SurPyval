"""Kaplan-Meier, Nelson-Aalen and Fleming-Harrington with weights ``w``.

The estimate is the usual one on weighted numbers at risk and of deaths:
each unit counts ``w`` instead of 1. Its variance is the robust
(infinitesimal jackknife) one, as R's ``survfit(..., weights = w,
robust = TRUE)`` computes it: the derivative of the estimate in each unit's
weight, ``U_i(t)``, its influence, and ``Var = sum_i w_i^2 U_i(t)^2``
(``n_i`` identical units contribute ``n_i`` such terms). Greenwood's and
Aalen's formulas would treat the weights as counts of units seen.

For the log of the survival estimate, with ``r_k`` and ``d_k`` the
weighted numbers at risk and of deaths at time ``t_k`` and ``h_k = d_k /
r_k``:

- Kaplan-Meier, ``log S = sum log(1 - h_k)``:
  ``U_i(t) = -sum_{t_k <= t} (dN_i(t_k) - Y_i(t_k) h_k) / (r_k - d_k)``;
- Nelson-Aalen, ``log S = -sum h_k``:
  ``U_i(t) = -sum_{t_k <= t} (dN_i(t_k) - Y_i(t_k) h_k) / r_k``;
- Fleming-Harrington, whose increment with ``m_k`` tied deaths is
  ``g_k = sum_{l < m_k} a_k / (r_k - l a_k)``, ``a_k = d_k / m_k`` (each
  tied death taken at the mean weight, as R's ``ctype = 2`` does):
  ``U_i(t) = -sum_{t_k <= t} (dN_i(t_k) / m_k dg/da + Y_i(t_k) dg/dr)``,

where ``Y_i`` is 1 while unit ``i`` is at risk (``tl < t <= x``) and
``dN_i`` 1 at its failure.

A unit that has most of the weight at risk makes most of ``h_k`` by its own
failure, so that ``dN_i - h_k`` is next to 0 whatever the data are, and the
sum of the squares leaves out most of the variance (#2509). A failure with
``w_j / r_k`` above ``weights.OWN_SAY``, and the failures at a time that
leaves nobody at risk, are therefore *set aside*: they are left out of
``dN_i`` and of ``h_k`` in ``U``, and each has the variance of its count
instead, that of the fit without weights with ``w_j^2`` for each 1:
``w_j^2 / (r_k (r_k - d_k))`` (Kaplan-Meier, Greenwood's), ``w_j^2 / r_k^2``
(Nelson-Aalen) and ``w_j^2 / m_k sum_{l < m_k} 1 / (r_k - l a_k)^2``
(Fleming-Harrington). R has no such step. ``docs/proofs/aalen_weights.rst``
has the proof.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from surpyval.utils.weights import OWN_SAY

# Rows by times worked on at once in the influence sums.
_BLOCK = 2_000_000


class WeightedLadder:
    """The weighted ladder of a right censored, left truncated sample:
    ``x`` the distinct times, ``r`` and ``d`` the weighted numbers at risk
    and of deaths, ``m`` the number of units dying (their counts), and the
    units' own rows (``exit``, ``event``, ``entry``, ``n``, ``w``)."""

    def __init__(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        t: npt.NDArray,
        w: npt.NDArray,
    ) -> None:
        x = np.asarray(x, dtype=float)
        c = np.asarray(c)
        n = np.asarray(n, dtype=float)
        w = np.asarray(w, dtype=float)
        tl = np.asarray(t, dtype=float)[:, 0]
        times, idx = np.unique(x, return_inverse=True)
        nw = n * w
        died = c == 0
        self.x = times
        self.d = np.bincount(idx, weights=nw * died, minlength=times.size)
        self.m = np.bincount(idx, weights=n * died, minlength=times.size)
        leaving = np.bincount(idx, weights=nw, minlength=times.size)
        # Entered before each time: the (entry, exit] convention
        entry = np.searchsorted(times, tl, side="right")
        entered = np.cumsum(
            np.bincount(entry, weights=nw, minlength=times.size + 1)
        )[: times.size]
        self.r = entered - (np.cumsum(leaving) - leaving)
        # The units at risk, in whole numbers: whether a time leaves nobody
        # is not to be read off ``r - d``, which rounding moves off 0
        gone = np.bincount(idx, weights=n, minlength=times.size)
        units = np.cumsum(
            np.bincount(entry, weights=n, minlength=times.size + 1)
        )[: times.size] - (np.cumsum(gone) - gone)
        self.last = (self.m > 0) & (np.round(units - self.m) <= 0)
        self.exit = idx
        self.event = died
        self.entry = entry
        self.n = n
        self.w = w
        with np.errstate(all="ignore"):
            say = np.where(self.last[idx], 1.0, w / self.r[idx])
        # (two units alike have a half each, to rounding)
        self.aside = died & (say > OWN_SAY + 1e-9)

    def _count_variance(self, estimator: str) -> npt.NDArray:
        """What the failures that are set aside add to the variance of
        ``log S`` at each time: that of their counts."""
        out = np.zeros(self.x.size)
        if not np.any(self.aside):
            return out
        r, d, m = self.r, self.d, self.m
        rows = self.aside
        squares = np.bincount(
            self.exit[rows],
            weights=(self.n * self.w**2)[rows],
            minlength=self.x.size,
        )
        for k in np.flatnonzero(squares > 0):
            if estimator == "Kaplan-Meier":
                left = 0.0 if self.last[k] else max(r[k] - d[k], 0.0)
                each = 1.0 / (r[k] * left) if left > 0 else np.inf
            elif estimator == "Nelson-Aalen":
                each = 1.0 / r[k] ** 2
            else:
                a, ell = d[k] / m[k], np.arange(int(round(m[k])))
                each = np.sum(1.0 / (r[k] - ell * a) ** 2) / m[k]
            out[k] = squares[k] * each
        return out

    def _not_aside(self) -> npt.NDArray:
        """The share of each time's weight of deaths that is not set
        aside."""
        rows = self.aside
        share = np.ones(self.x.size)
        if np.any(rows):
            weights = self.n * self.w
            k = self.x.size
            aside = np.bincount(
                self.exit[rows], weights=weights[rows], minlength=k
            )
            others = self.event & ~rows
            rest = np.bincount(
                self.exit[others], weights=weights[others], minlength=k
            )
            at = aside > 0
            share[at] = rest[at] / self.d[at]
        return share

    def log_sf_increments(self, estimator: str) -> npt.NDArray:
        """The increment of ``log S`` at each time."""
        r, d = self.r, self.d
        with np.errstate(all="ignore"):
            if estimator == "Kaplan-Meier":
                # (a time that leaves nobody: 0 survive, not 0 to rounding)
                steps = np.where(d > 0, np.log1p(-d / r), 0.0)
                return np.where(self.last | (d > r), -np.inf, steps)
            if estimator == "Nelson-Aalen":
                return np.where(d > 0, -d / r, 0.0)
            g, _, _ = self._fh_terms()
            return -g

    def _fh_terms(
        self,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """Fleming-Harrington's ``g``, ``dg/da`` and ``dg/dr`` per time."""
        r, d, m = self.r, self.d, self.m
        g = np.zeros_like(r)
        dg_da = np.zeros_like(r)
        dg_dr = np.zeros_like(r)
        for k in np.flatnonzero(m > 0):
            a = d[k] / m[k]
            ell = np.arange(int(round(m[k])))
            den = r[k] - ell * a
            with np.errstate(all="ignore"):
                g[k] = np.sum(a / den)
                dg_da[k] = np.sum(r[k] / den**2)
                dg_dr[k] = -np.sum(a / den**2)
        return g, dg_da, dg_dr

    def _influence_coefficients(
        self, estimator: str
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``(alpha, beta)``: a unit's influence on ``log S`` gains
        ``alpha_k`` at its failure at ``t_k`` (0 if that is set aside) and
        ``beta_k`` at each time ``t_k`` it is at risk."""
        r, d, m = self.r, self.d, self.m
        with np.errstate(all="ignore"):
            if estimator == "Kaplan-Meier":
                alpha = -1.0 / (r - d)
                beta = d / (r * (r - d))
            elif estimator == "Nelson-Aalen":
                alpha = -1.0 / r
                beta = d / r**2
            else:
                _, dg_da, dg_dr = self._fh_terms()
                alpha = -dg_da / np.where(m > 0, m, 1.0)
                beta = -dg_dr
        alpha = np.where(d > 0, alpha, 0.0)
        share = self._not_aside()
        with np.errstate(all="ignore"):
            beta = np.where((d > 0) & (share > 0), beta * share, 0.0)
        return alpha, beta

    def influence_blocks(
        self, estimator: str
    ) -> Iterator[tuple[npt.NDArray, npt.NDArray]]:
        """Each block of units' influence on ``log S`` at every time,
        without the failures that are set aside: ``(rows, U)``, ``U`` of
        shape ``(len(rows), len(x))``."""
        alpha, beta = self._influence_coefficients(estimator)
        B = np.concatenate([[0.0], np.cumsum(beta)])
        k = self.x.size
        cols = np.arange(k)
        step = max(1, _BLOCK // max(k, 1))
        for start in range(0, self.exit.size, step):
            rows = np.arange(start, min(start + step, self.exit.size))
            e = self.exit[rows][:, None]
            s = self.entry[rows][:, None]
            j = cols[None, :]
            with np.errstate(all="ignore"):
                at_risk = B[np.minimum(j, e) + 1] - B[s]
                U = np.where(j >= s, at_risk, 0.0)
                own = self.event[rows] & ~self.aside[rows]
                failed = own[:, None] & (j >= e)
                U = U + np.where(failed, alpha[e], 0.0)
            yield rows, U

    def log_sf_variance(self, estimator: str) -> npt.NDArray:
        """The robust variance of ``log S`` at each time (``inf`` from a
        time at which every unit at risk fails, under Kaplan-Meier)."""
        return self.window_variance(estimator, -1)

    def window_variance(self, estimator: str, start: int) -> npt.NDArray:
        """:meth:`log_sf_variance` of what ``log S`` gains after the time
        of the index ``start``, at each time from there on (-1: from the
        beginning)."""
        var = np.zeros(self.x.size)
        factor = self.n * self.w**2
        for rows, U in self.influence_blocks(estimator):
            U0 = U[:, [start]] if start >= 0 else 0.0
            with np.errstate(all="ignore"):
                var += np.nansum(factor[rows][:, None] * (U - U0) ** 2, axis=0)
        counted = self._count_variance(estimator)
        counted[: start + 1] = 0.0
        var += np.cumsum(counted)
        if estimator == "Kaplan-Meier":
            gone = self.last | ((self.d > 0) & (self.r - self.d <= 0))
            var = np.where(np.cumsum(gone) > 0, np.inf, var)
        return var

    def area_variance(
        self, estimator: str, R: npt.NDArray, tau: float
    ) -> float:
        """The robust variance of the area under the survival estimate
        ``R`` (on this ladder) from 0 to ``tau``: the influence of the area
        is ``sum_k R_k U_i(t_k) width_k``, the area of each step times the
        influence on ``log S`` there. A failure that is set aside moves the
        area from its time on."""
        xs = self.x
        upper = np.minimum(np.concatenate([xs[1:], [np.inf]]), tau)
        widths = np.clip(upper - np.minimum(xs, tau), 0, None)
        area = widths * R
        factor = self.n * self.w**2
        total = 0.0
        for rows, U in self.influence_blocks(estimator):
            with np.errstate(all="ignore"):
                U_area = np.where(area > 0, U * area[None, :], 0.0).sum(1)
            total += float(np.sum(factor[rows] * U_area**2))
        after = np.cumsum(np.where(area > 0, area, 0.0)[::-1])[::-1]
        counted = self._count_variance(estimator)
        some = (after > 0) & (counted > 0)
        total += float(np.sum(counted[some] * after[some] ** 2))
        return total
