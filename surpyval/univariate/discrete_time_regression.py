r"""Discrete-time hazard regression: lives counted in whole units (landings,
cycles, shots, starts), with covariates on the hazard of each unit.

A life ``T`` takes the values 1, 2, 3, ...: the count (the landing, the
cycle, the shot) on which the item failed. Its hazard at count ``k`` is
the probability of failing on that count having survived the ones
before, and it depends on the covariates ``z`` through a link,

.. math::

    h(k \mid z) = P(T = k \mid T \ge k, z) = g^{-1}(\alpha_k + \beta' z),

with ``g`` the complementary log-log (the grouped proportional hazards
model of Prentice and Gloeckler 1978: each coefficient is a log hazard
ratio of the continuous life underneath, and ``1 - h = (1 - h_0)^{\exp
\beta' z}``, a discrete model's ``hr=``), the logit (the proportional
odds model of Cox 1972, Allison 1982) or the probit. The baseline
:math:`\alpha_k` is free, one value per count with a failure (the
semi-parametric model, whose fit without covariates is the Kaplan-Meier
estimate), constant (a geometric life with covariates) or
:math:`\alpha + \gamma \log k` (a smooth baseline whose hazard grows or
falls as a power of the count, as a Weibull's).

The survival function is :math:`S(k \mid z) = \prod_{j \le k} (1 - h(j
\mid z))`, and the likelihood of a life seen to fail at ``x`` (or to
survive it, censored) after entering at ``tl`` is a product of Bernoulli
trials, one per count at risk ("person-period" rows, Allison 1982; Tutz
and Schmid 2016). That likelihood is fitted by the binomial regression's
engine (:mod:`surpyval.univariate.binomial_regression`): its Fisher
scoring, separation check and profile likelihood. Each count at risk
takes the covariates in force on it, so covariates that change from count
to count (:meth:`DiscreteTimeRegression.fit_tvc`) are the same likelihood;
their rows and paths are read by
:mod:`surpyval.univariate.discrete_time_tvc`.

It imports no plotting library, and scipy only when called.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.check import bound_as_asked, warn_unsettled
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.serialisation import (
    FLOATS,
    LIST,
    SCHEMA_UNIT_ROWS,
    TOLIST,
    Field,
    SerialisableMixin,
    declared_to_dict,
)
from surpyval.univariate.binomial_regression import (
    _BOUNDS,
    _HALF_LOG_2PI,
    _MAX_DOUBLINGS,
    _MAX_ITER,
    _log_likelihood,
    _pick,
    _profile,
    fit_proven,
    link_pieces,
    score_and_information,
    wald_summary,
)
from surpyval.univariate.discrete_time_tvc import (
    UNIT_IDS,
    DiscreteTVCFitMixin,
    on_counts,
    unit_rows,
)
from surpyval.univariate.regression._aliasing import (
    dataframe_covariates,
    fit_columns,
)
from surpyval.univariate.trial_newton import trial_curvature, trial_score
from surpyval.univariate.trials_maximum import (
    binomial_shortfall,
    exact_columns,
    run_off,
    separated_columns,
    state,
    turned,
    warn_state,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.fitter_repr import ToldApart
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import NoFiniteMaximumError, reached
from surpyval.utils.shapes import numeric_array
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.validation import (
    check_alpha_ci,
    check_bound_method,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import (
    names_its_missing_bounds,
    refuses_other_letters,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["DiscreteTimeRegression", "DiscreteTimeRegressionModel"]

#: The links of the hazard.
LINKS = ("cloglog", "logit", "probit")
#: The baselines: one value per count with a failure, one for all counts,
#: or ``alpha + gamma log k``.
BASELINES = ("free", "constant", "log")
_CB_METHODS = ("wald", "lr", "bootstrap", "bca")
_ON = ("sf", "ff", "Hf", "hf")
_ON_ALIASES = {"R": "sf", "F": "ff"}
# A constrained fit (the profile of log H) stops when the squared step
# in the Fisher metric is below this and the constraint holds.
_STEP = 1e-20
# A likelihood-ratio bound on log H is confirmed where its deviance is
# within this of the critical value, and is taken further only where the
# region reaches past it by more than ``_HAIR`` (relative, beyond 1).
_CONFIRMED = 1e-6
# The most corners of the region a likelihood-ratio bound along a path of
# covariates is checked from.
_CORNERS = 8
_HAIR = 1e-6
# The bootstrap's refits a model keeps: the bytes of one set of them at
# most, and how many sets.
_KEPT_BYTES, _KEPT_SETS = 100_000_000, 4


# ---------------------------------------------------------------------------
# The person-period rows
# ---------------------------------------------------------------------------


def _person_period(
    x: npt.NDArray, c: npt.NDArray, n: npt.NDArray, tl: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """For each count ``k`` each row is at risk at (``tl < k <= x``):
    the row's index, ``k``, and whether its life ended there (a failure
    at ``x``)."""
    lengths = (x - tl).astype(np.int64)
    idx = np.repeat(np.arange(x.size), lengths)
    starts = np.cumsum(lengths) - lengths
    k = tl[idx] + (np.arange(idx.size) - starts[idx]) + 1.0
    failed = (c[idx] == 0) & (k == x[idx])
    return idx, k, failed


class _Design:
    """The person-period rows of a data set, grouped, and the design of a
    baseline on them: what a fit needs, and what a fitted curve needs to
    be evaluated at any count and covariates (in the fit's own, centred
    and scaled, coordinates)."""

    def __init__(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
        baseline: str,
        kept: npt.NDArray,
    ) -> None:
        self.baseline = baseline
        #: The columns of ``Z`` the design has.
        self.kept = kept
        idx, k, failed = _person_period(x, c, n, tl)
        Zr = Z[idx][:, kept]
        keys = np.column_stack([k, Zr])
        if keys.shape[0]:
            uniq, inv = np.unique(keys, axis=0, return_inverse=True)
            inv = inv.ravel()
        else:
            uniq, inv = np.zeros((0, 1 + kept.size)), np.zeros(0, int)
        m = np.bincount(inv, weights=n[idx], minlength=uniq.shape[0])
        y = np.bincount(
            inv, weights=np.where(failed, n[idx], 0.0), minlength=uniq.shape[0]
        )
        k, Zr = uniq[:, 0], uniq[:, 1:]
        #: The total trials (unit-counts at risk) and failures.
        self.trials = float(m.sum())
        self.failures = float(y.sum())
        #: The largest count any unit was at risk at.
        self.K = int(k.max()) if k.size else 0
        if baseline == "free":
            # A count with no failure has hazard 0 (alpha = -inf), one at
            # which every unit at risk failed hazard 1 (alpha = +inf):
            # the boundary maximum, as the Kaplan-Meier estimate's. Their
            # rows add nothing more to the likelihood and are left out.
            K = self.K
            fail_k = np.bincount(k.astype(int), weights=y, minlength=K + 1)
            risk_k = np.bincount(k.astype(int), weights=m, minlength=K + 1)
            fixed = np.full(K + 1, -np.inf)
            fixed[(fail_k > 0) & (fail_k == risk_k)] = np.inf
            free = (fail_k > 0) & (fail_k < risk_k)
            free[0] = False
            fixed[free] = np.nan
            #: alpha's fixed values by count (index 0 unused), nan where
            #: it is estimated.
            self.fixed = fixed
            #: The counts whose alpha is estimated, in column order.
            self.periods = np.flatnonzero(free).astype(float)
            col = np.full(K + 1, -1)
            col[self.periods.astype(int)] = np.arange(self.periods.size)
            self.col = col
            use = free[k.astype(int)]
            k, Zr, y, m = k[use], Zr[use], y[use], m[use]
        self.k, self.y, self.m, self.Zr = k, y, m, Zr
        self.q = {
            "free": int(getattr(self, "periods", np.zeros(0)).size),
            "constant": 1,
            "log": 2,
        }[baseline]
        # The baseline's columns sum, with these weights, to 1: the
        # intercept a covariate's centring moves.
        self.w = np.r_[np.ones(self.q)] if baseline != "log" else np.r_[1, 0]
        mean = Zr.mean(axis=0) if Zr.shape[0] else np.zeros(kept.size)
        sd = Zr.std(axis=0) if Zr.shape[0] else np.ones(kept.size)
        self.mean = mean
        self.sd = np.where(sd > 0, sd, 1.0)
        self.X = np.column_stack([self.B(k), self.scaled(Zr)])

    def scaled(self, Zk: npt.NDArray) -> npt.NDArray:
        return (Zk - self.mean) / self.sd

    def at(self, rows: npt.NDArray) -> npt.NDArray:
        """Covariate rows (a value for every column of ``Z``) in this
        design's coordinates: the columns it has, scaled as it scales
        them."""
        return self.scaled(rows[:, self.kept])

    def B(self, k: npt.NDArray) -> npt.NDArray:
        """The baseline's columns at counts ``k`` (estimated counts of a
        free baseline; any count of the others)."""
        k = np.asarray(k, dtype=float)
        if self.baseline == "constant":
            return np.ones((k.size, 1))
        if self.baseline == "log":
            return np.column_stack([np.ones(k.size), np.log(k)])
        out = np.zeros((k.size, self.q))
        ki = k.astype(int)
        inside = (ki >= 1) & (ki <= self.K)
        cols = np.full(k.size, -1)
        cols[inside] = self.col[ki[inside]]
        hit = cols >= 0
        out[np.flatnonzero(hit), cols[hit]] = 1.0
        return out

    def fixed_at(self, k: npt.NDArray) -> npt.NDArray:
        """alpha's fixed value at counts ``k`` (nan where estimated): for
        a free baseline, -inf at a count with no failure and past the
        data, +inf where every unit at risk failed."""
        k = np.asarray(k, dtype=float)
        if self.baseline != "free":
            return np.full(k.shape, np.nan)
        ki = k.astype(int)
        out = np.full(k.shape, -np.inf)
        inside = (ki >= 1) & (ki <= self.K)
        out[inside] = self.fixed[ki[inside]]
        return out

    def shortfall(self, link: str, bs: npt.NDArray) -> "float | None":
        """The most the log-likelihood can be above its value at ``bs``
        (:func:`~surpyval.univariate.trials_maximum.shortfall`). A count
        that is not estimated is at its limit already, and adds nothing."""
        return binomial_shortfall(self.y, self.m, self.X, link, bs)

    def run_off(self) -> "npt.NDArray | None":
        """The columns of ``Z`` whose coefficients run to infinity, by proof
        (none of them where it is a log baseline's slope that does):
        :mod:`~surpyval.univariate.trials_maximum`. ``None`` where nothing
        is proven to."""
        survived, failed = self.y < self.m, self.y > 0
        if not survived.any():
            # (one hazard for every count, and no survival: it is 1)
            return np.zeros(0, dtype=int)
        found = separated_columns(
            self.y,
            self.m,
            self.Zr,
            self.k if self.baseline == "free" else 0.0 * self.k,
        )
        if found is not None:
            return self.kept[found]
        if self.baseline != "log":
            return None
        # With a log baseline its slope may run off too
        whole = np.vectorize(Fraction, otypes=[object])
        base = whole(np.column_stack([np.ones(self.k.size), self.k]))
        rows = np.hstack([base, exact_columns(self.Zr)])
        logs = (False, True) + (False,) * self.kept.size
        rises = np.vstack([rows[~survived], turned(rows[~failed], logs)])
        moved = run_off(rows[survived & failed], rises, logs)
        return None if moved is None else self.kept[moved[2:]]

    def T(self) -> npt.NDArray:
        """``b = T bs``: the user's coefficients from the fit's own."""
        p = self.mean.size
        T = np.eye(self.q + p)
        T[self.q :, self.q :] = np.diag(1.0 / self.sd)
        T[: self.q, self.q :] = -np.outer(self.w, self.mean / self.sd)
        return T


# ---------------------------------------------------------------------------
# A fitted curve: cumulative hazard and its gradient at counts and rows
# ---------------------------------------------------------------------------


def _dot(A: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """``A @ b`` summed column by column, so each row's value is the same
    whatever rows it is worked out with (a matrix product's summation can
    depend on the array's size and alignment)."""
    out = np.zeros(A.shape[0])
    for j in range(b.size):
        out = out + A[:, j] * b[j]
    return out


def _dH(link: str, eta: npt.NDArray) -> npt.NDArray:
    """``d(-log(1 - h)) / d eta``, the rate at which a count's cumulative
    hazard moves with its linear predictor."""
    from scipy import special

    if link == "cloglog":
        return np.exp(np.clip(eta, -745.0, 700.0))
    if link == "logit":
        return special.expit(eta)
    log_phi = -0.5 * eta**2 - _HALF_LOG_2PI
    return np.exp(log_phi - special.log_ndtr(-eta))


def _d2H(link: str, eta: npt.NDArray) -> npt.NDArray:
    """The second derivative of ``-log(1 - h(eta))``."""
    first = _dH(link, eta)
    if link == "cloglog":
        return first
    if link == "logit":
        return first * (1.0 - first)
    return first * (first - eta)


def _H_terms(link: str, eta: npt.NDArray) -> npt.NDArray:
    """``-log(1 - h(eta))`` for each count, ``inf`` at ``eta = inf`` and
    0 at ``-inf``."""
    with np.errstate(invalid="ignore", over="ignore"):
        out = -link_pieces(link, eta)[1]
    out = np.where(eta == -np.inf, 0.0, out)
    return np.where(eta == np.inf, np.inf, out)


def _H_at_inf(link: str, gamma: float) -> float:
    """``H(inf | z)`` of a baseline ``alpha + gamma log k`` (constant for
    ``gamma = 0``): infinite while the hazard falls no faster than ``1 /
    k`` (``gamma >= -1``; ``gamma >= 0`` for the probit link, whose hazard
    falls faster than any power of ``k`` once ``gamma < 0``), else not
    worked out (``nan``)."""
    slowest = 0.0 if link == "probit" else -1.0
    return np.inf if gamma >= slowest else np.nan


class _Curve:
    """A fit's hazard at any count and covariates: the design's baseline
    with coefficients ``bs`` in the fit's own coordinates."""

    def __init__(self, design: _Design, link: str, bs: npt.NDArray) -> None:
        self.d = design
        self.link = link
        self.bs = np.asarray(bs, dtype=float)
        #: What a bootstrap refit reached: it may have no finite maximum.
        self.maximum = reached(True)
        #: Whether its hazards are at the limit itself, 0 or 1 at every
        #: count, and not near it: no unit failed, or a free baseline has
        #: no count left to estimate.
        self.at_limit = design.failures == 0 or design.y.size == 0

    def rows(self, k: npt.NDArray, zs: npt.NDArray) -> npt.NDArray:
        """The design rows at counts ``k`` with scaled covariates ``zs``."""
        return np.column_stack([self.d.B(k), zs])

    def eta(
        self, k: npt.NDArray, zs: npt.NDArray, bs: Any = None
    ) -> npt.NDArray:
        """The linear predictor at counts ``k`` (whole, 1 or more) and the
        scaled covariate rows ``zs`` paired with them."""
        b = self.bs if bs is None else bs
        out = _dot(self.rows(k, zs), b)
        fixed = self.d.fixed_at(k)
        with np.errstate(invalid="ignore"):
            out = np.where(np.isnan(fixed), out, fixed + 0.0 * out)
        return out

    def cumulative(
        self,
        k: npt.NDArray,
        zs: npt.NDArray,
        bs: Any = None,
        grad: bool = False,
    ) -> tuple[npt.NDArray, npt.NDArray | None]:
        """``H(k | z)`` at whole counts ``k >= 0`` paired with the rows
        ``zs`` (``k`` may be ``inf``), and with ``grad`` its gradient in
        the fit's own coordinates (zero where ``H`` is 0 or infinite)."""
        b = self.bs if bs is None else bs
        n, p = k.size, b.size
        H = np.zeros(n)
        G = np.zeros((n, p)) if grad else None
        finite_rows = np.all(np.isfinite(zs), axis=1) & ~np.isnan(k)
        H[~finite_rows] = np.nan
        if G is not None:
            G[~finite_rows] = np.nan
        if self.d.baseline == "constant":
            eta = _dot(zs, b[1:]) + b[0]
            term = _H_terms(self.link, eta)
            with np.errstate(invalid="ignore"):
                H = np.where(finite_rows, np.where(k > 0, k * term, 0.0), H)
            if G is not None:
                w = _dH(self.link, eta) * np.where(k > 0, k, 0.0)
                with np.errstate(invalid="ignore"):
                    G = np.where(
                        finite_rows[:, None],
                        w[:, None] * np.column_stack([np.ones(n), zs]),
                        G,
                    )
            return H, G
        kk = np.where(np.isfinite(k), k, -1.0)
        if self.d.baseline == "free":
            # Past the data the hazard is 0: H holds at its value at K.
            kk = np.where(np.isinf(k), self.d.K, np.minimum(kk, self.d.K))
        if not finite_rows.any():
            return H, G
        uz, inv = np.unique(zs[finite_rows], axis=0, return_inverse=True)
        inv = inv.ravel()
        where = np.flatnonzero(finite_rows)
        for u in range(uz.shape[0]):
            sel = where[inv == u]
            J = int(max(kk[sel].max(), 0))
            if J == 0:
                H[sel] = np.where(np.isinf(k[sel]), np.nan, 0.0)
                if self.d.baseline == "log":
                    H[sel] = self._log_limit(uz[u], b, H[sel], k[sel])
                continue
            j = np.arange(1.0, J + 1.0)
            zrow = np.broadcast_to(uz[u], (J, uz.shape[1]))
            eta = self.eta(j, zrow, b)
            cum = np.r_[0.0, np.cumsum(_H_terms(self.link, eta))]
            at = np.maximum(kk[sel], 0).astype(int)
            H[sel] = cum[at]
            if self.d.baseline == "log":
                H[sel] = self._log_limit(uz[u], b, H[sel], k[sel])
            if G is not None:
                est = np.isnan(self.d.fixed_at(j))
                w = np.where(est, _dH(self.link, eta), 0.0)
                rows = self.rows(j, zrow) * w[:, None]
                cg = np.vstack([np.zeros(p), np.cumsum(rows, axis=0)])
                g = cg[at]
                g[~np.isfinite(H[sel])] = 0.0
                G[sel] = g
        return H, G

    def counts_to(
        self, k: float, zs: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The counts ``H(k | z)`` sums over, ``1`` to ``k`` (a free
        baseline's within the data), and the scaled row ``zs`` on each."""
        J = int(min(k, self.d.K) if self.d.baseline == "free" else k)
        return np.arange(1.0, J + 1.0), np.broadcast_to(zs, (J, zs.size))

    def log_H(
        self, k: float, zs: npt.NDArray, bs: npt.NDArray
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """``log H(k | z)`` at one whole count ``k`` (finite, 1 or more)
        and one scaled row ``zs``, as :meth:`log_H_over` gives it."""
        return self.log_H_over(*self.counts_to(k, zs), bs)

    def log_H_over(
        self, j: npt.NDArray, zrow: npt.NDArray, bs: npt.NDArray
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """The log of the cumulative hazard summed over the counts ``j``
        with the scaled rows ``zrow`` paired with them, with its gradient
        and Hessian in the fit's own coordinates."""
        eta = self.eta(j, zrow, bs)
        est = np.isnan(self.d.fixed_at(j))
        R = self.rows(j, zrow)[est]
        e = eta[est]
        H = float(np.sum(_H_terms(self.link, eta)))
        G = R.T @ _dH(self.link, e)
        Hess = R.T @ (R * _d2H(self.link, e)[:, None])
        slope = G / H
        return float(np.log(H)), slope, Hess / H - np.outer(slope, slope)

    def along(
        self,
        k: npt.NDArray,
        j: npt.NDArray,
        zs: npt.NDArray,
        grad: bool = False,
    ) -> tuple[npt.NDArray, npt.NDArray | None]:
        """The cumulative hazard along a path, summed over the counts of
        ``j`` (consecutive) up to each of ``k`` (whole, ``inf`` or
        ``nan``), with the scaled row of ``zs`` on each count of ``j``;
        and with ``grad`` its gradient (as :meth:`cumulative`). ``j`` runs
        to the largest finite ``k`` (a free baseline's within the data);
        at ``inf`` the covariates are bounded, so the limit is that of
        one row's."""
        b = self.bs
        with np.errstate(invalid="ignore"):
            upto = np.where(
                np.isnan(k), 0.0, k - (j[0] - 1.0 if j.size else 0)
            )
        at = np.clip(upto, 0, j.size).astype(int)
        eta = self.eta(j, zs)
        H = np.r_[0.0, np.cumsum(_H_terms(self.link, eta))][at]
        if self.d.baseline != "free" and np.any(np.isinf(k)):
            slope = 0.0 if self.d.baseline == "constant" else b[1]
            end = 0.0 if np.isneginf(b[0]) else _H_at_inf(self.link, slope)
            H = np.where(np.isposinf(k), end, H)
        H = np.where(np.isnan(k), np.nan, H)
        if not grad:
            return H, None
        w = np.where(np.isnan(self.d.fixed_at(j)), _dH(self.link, eta), 0.0)
        rows = self.rows(j, zs) * w[:, None]
        G = np.vstack([np.zeros(b.size), np.cumsum(rows, axis=0)])[at]
        G[~np.isfinite(H)] = 0.0
        return H, G

    def _log_limit(
        self, z: npt.NDArray, b: npt.NDArray, H: npt.NDArray, k: npt.NDArray
    ) -> npt.NDArray:
        """``H(inf | z)`` of a log baseline (:func:`_H_at_inf`)."""
        if not np.any(np.isinf(k)):
            return H
        return np.where(np.isinf(k), _H_at_inf(self.link, b[1]), H)

    def hazard(self, k: npt.NDArray, zs: npt.NDArray) -> npt.NDArray:
        """``h(k | z)``: 0 off the counts (below 1, between whole
        numbers, and past the data of a free baseline)."""
        on = np.isfinite(k) & (k >= 1) & (k == np.floor(k))
        kk = np.where(on, k, 1.0)
        eta = self.eta(kk, zs)
        log_p = link_pieces(self.link, eta)[0]
        with np.errstate(over="ignore"):
            h = np.exp(log_p)
        h = np.where(eta == np.inf, 1.0, np.where(eta == -np.inf, 0.0, h))
        out = np.where(on, h, 0.0)
        bad = np.isnan(k) | ~np.all(np.isfinite(zs), axis=1)
        return np.where(bad, np.nan, out)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _as_rows(x: Any, c: Any, n: Any, tl: Any, tr: Any) -> tuple:
    x = numeric_array(x, "x")
    if x.ndim == 2:
        raise ValueError(_CENSORING)
    x = x.ravel()
    if x.size == 0:
        raise ValueError("x is empty: give at least one life.")
    size = x.size

    def column(v: Any, name: str, default: float) -> npt.NDArray:
        if v is None:
            return np.full(size, default)
        arr = numeric_array(v, name).ravel()
        if arr.size == 1:
            return np.full(size, float(arr[0]))
        if arr.size != size:
            raise ValueError(
                f"{name} must have one entry per entry of x ({size}), got "
                f"{arr.size}."
            )
        return arr

    c = column(c, "c", 0.0)
    n = column(n, "n", 1.0)
    tl = column(tl, "tl", 0.0)
    # (no late entry, as a SurpyvalData has it)
    tl = np.where(np.isneginf(tl), 0.0, tl)
    tr = column(tr, "tr", np.inf)
    for name, arr in (("x", x), ("c", c), ("n", n), ("tl", tl)):
        if np.any(np.isnan(arr)):
            raise ValueError(
                f"{name} has {int(np.isnan(arr).sum())} missing value(s) "
                "(nan): a life's count, censoring, count weight and entry "
                "must be known. Remove the rows or fill them."
            )
    if np.any((c == -1) | (c == 2)):
        raise ValueError(_CENSORING)
    if np.any((c != 0) & (c != 1)):
        raise ValueError(
            "c must be 0 (failed on count x) or 1 (survived count x, right "
            "censored)."
        )
    if np.any(np.isfinite(tr)):
        raise ValueError(
            "Right truncation (a finite tr) is not taken: the likelihood "
            "of a life seen only if it failed by tr divides by F(tr), which "
            "is not a product of Bernoulli trials. Fit the units without it "
            "(their tr infinite), or fit a parametric life, which takes tr: "
            "surpyval.PH(surpyval.DiscreteWeibull) with the covariates, or "
            "surpyval.DiscreteWeibull without."
        )
    if np.any(x != np.floor(x)) or np.any(~np.isfinite(x)):
        raise ValueError(
            "x must be whole, finite counts (the landing, cycle or shot on "
            "which the item failed, or the last one it survived); round "
            "or group the counts first."
        )
    if np.any(tl != np.floor(tl)) or np.any(tl < 0) or np.any(np.isinf(tl)):
        raise ValueError(
            "tl must be whole counts of 0 or more (the counts already "
            "survived when the unit came under observation)."
        )
    if np.any(n < 0) or np.any(n != np.floor(n)) or np.any(np.isinf(n)):
        raise ValueError("n must be whole numbers of 0 or more.")
    if np.any((c == 0) & (x < 1)):
        raise ValueError(
            "A failure must be on count 1 or later: x counts from 1 (the "
            "first landing, cycle or shot), and x = 0 has no count to "
            "fail on."
        )
    if np.any((c == 0) & (x <= tl)) or np.any(x < tl):
        raise ValueError(
            "A unit cannot fail on or before the count it entered after: "
            "each failure needs x > tl (and each censored unit x >= tl)."
        )
    return x, c, n, tl


_CENSORING = (
    "Left- and interval-censored counts (c = -1 or 2, or a two-column x) "
    "are not taken: their likelihood, S(l) - S(r), is not a product of "
    "Bernoulli trials. For the grouped proportional hazards model "
    "(cloglog) fit surpyval.IntervalCoxPH to the counts as intervals; "
    "otherwise fit a parametric life, which takes every kind of censoring: "
    "surpyval.PH(surpyval.DiscreteWeibull) with the covariates, or "
    "surpyval.DiscreteWeibull without."
)


def _covariates(Z: Any, rows: int) -> tuple[npt.NDArray, list[str] | None]:
    names = None
    if Z is None:
        return np.zeros((rows, 0)), None
    if hasattr(Z, "columns"):
        names = [str(c) for c in Z.columns]
        Z = Z.to_numpy(dtype=float)
    try:
        arr = np.asarray(Z, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "Z must hold numbers, one row per life; encode a categorical "
            "covariate as 0/1 columns, or use fit_from_df with a formula."
        ) from None
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] != rows:
        raise ValueError(
            f"Z must have one row per life ({rows}), got shape {arr.shape}."
        )
    return arr, names


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _solve(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
    link: str,
    baseline: str,
    kept: npt.NDArray,
    strict: bool,
    names: list[str] | None = None,
) -> tuple[_Design, npt.NDArray, bool]:
    """The design and the maximising coefficients (the fit's own
    coordinates). ``strict`` refuses a likelihood with no finite maximum,
    naming the columns of ``Z`` by ``names``; a bootstrap refit keeps it at
    its limits (with no failure at all, a hazard of 0: an intercept of
    ``-inf``)."""
    design = _Design(x, c, n, tl, Z, baseline, kept)
    if design.failures == 0:
        if strict:
            raise NoFiniteMaximumError(_no_failures(design))
        bs = np.zeros(design.X.shape[1])
        if baseline != "free":
            # (a free baseline's counts are each at their limit already)
            bs[0] = -np.inf
        return design, bs, False
    if design.y.size == 0:
        if strict:
            raise NoFiniteMaximumError(
                "Every count with a failure saw every unit at risk fail, "
                "so the free baseline's hazard is 1 there whatever the "
                "covariates and the data say nothing of their effect. Fit "
                "surpyval.KaplanMeier without covariates, or use "
                "baseline='constant' or 'log'."
            )
        return design, np.zeros(design.X.shape[1]), False
    bs, converged, proven = fit_proven(design.y, design.m, design.X, link)
    if proven:
        return design, bs, True
    moved = design.run_off()
    if not strict:
        return design, bs, converged and moved is None
    if moved is not None:
        raise NoFiniteMaximumError(_separated_by(moved, names))
    if not converged:
        raise ValueError(
            f"The discrete-time regression did not converge in {_MAX_ITER} "
            "Fisher scoring steps, nor by Newton's method. Check the "
            "covariates for values far "
            "from the rest, or rescale them."
        )
    return design, bs, True


def _separated_by(moved: npt.NDArray, names: list[str] | None) -> str:
    """The refusal of data on which the coefficients of the columns
    ``moved`` of ``Z`` run off."""
    ran = [repr(names[j]) if names else f"'coef_{j}'" for j in moved.tolist()]
    if not ran:
        return (
            "The discrete-time regression has no finite maximum: the "
            "baseline runs to infinity, as every unit failed on its first "
            "count at risk, or (a log baseline's slope 'gamma') the "
            "failures are all on the first counts or all on the last. Use "
            "baseline='free', or surpyval.KaplanMeier."
        )
    return (
        "The discrete-time regression has no finite maximum: the "
        f"covariate(s) {', '.join(ran)} separate the units that failed from "
        "those that survived at the counts they shared, so some hazards run "
        "to 0 or 1 and their coefficients to infinity. Merge the covariate "
        "levels that have no failures with others, or leave the "
        "separating covariate out (surpyval.KaplanMeier fits the "
        "curve without covariates)."
    )


def _no_failures(design: _Design) -> str:
    return (
        "The discrete-time regression has no finite maximum: no unit "
        f"failed ({design.trials:g} unit-counts at risk), so every hazard "
        "estimate is 0. Bound the hazard per count instead with the exact "
        "(Clopper-Pearson) upper bound, surpyval.Bernoulli.fit([0], "
        f"n=[{design.trials:g}]).param_cb('p', bound='upper')."
    )


def _undetermined(
    Z: npt.NDArray,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    baseline: str,
) -> npt.NDArray:
    """The columns of ``Z`` that the trials do not determine once the
    baseline is taken out: with a free one, those that are constant (or a
    combination of the others) among the units at risk on each count whose
    hazard is estimated."""
    from surpyval.univariate.regression._aliasing import (
        Rows,
        aliased_columns,
        constant_columns,
    )

    if Z.shape[1] == 0:
        return np.zeros(0, int)
    design = _Design(x, c, n, tl, Z, baseline, np.arange(Z.shape[1]))
    if design.failures == 0 or design.k.size == 0:
        # (a fit refuses these; a refit's covariates are read over all of
        # its trials)
        idx, _, _ = _person_period(x, c, n, tl)
        rows = Z[idx] if idx.size else Z
        centred = rows - rows.mean(axis=0)
        return aliased_columns(
            centred.T @ centred, rows, constant_columns(rows)
        )
    rows, B = design.Zr, design.B(design.k)
    groups = design.k if baseline == "free" else None
    flat = constant_columns(rows, groups)
    centred = rows - rows.mean(axis=0)
    if baseline == "free":
        at = design.col[design.k.astype(int)]
        size = np.bincount(at, minlength=design.q)
        for j in range(rows.shape[1]):
            total = np.bincount(at, weights=centred[:, j], minlength=design.q)
            centred[:, j] -= (total / size)[at]
    elif baseline == "log":
        centred = centred - B @ finite_lstsq(B, centred, rcond=None)[0]
    spread = np.sum((rows - rows.mean(axis=0)) ** 2, axis=0)
    return aliased_columns(
        centred.T @ centred,
        Rows(rows, groups, beside=B[:, 1:] if baseline == "log" else None),
        flat,
        spread=spread,
    )


def _aliased(
    Z: npt.NDArray,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    baseline: str,
    names: list[str] | None,
) -> npt.NDArray:
    """:func:`_undetermined`, with one warning naming the columns."""
    aliased = _undetermined(Z, x, c, n, tl, baseline)
    if aliased.size:
        shown = ", ".join(
            f"{j} ({names[j]!r})" if names else str(j)
            for j in aliased.tolist()
        )
        warnings.warn(
            f"Covariate column(s) {shown} of Z cannot be estimated: each is "
            "constant or a combination of the others over the units at "
            "risk. Their coefficients are aliased -- reported as nan, as R "
            "reports NA -- and the model is fitted on the other columns; "
            "predictions take them as 0. Remove the column(s) from Z to fit "
            "without this warning.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return aliased


# ---------------------------------------------------------------------------
# What the fitted models of counts share
# ---------------------------------------------------------------------------


class CountModelMixin(SerialisableMixin):
    """What the fitted regressions of whole counts share, one cause of
    failure (:class:`DiscreteTimeRegressionModel`) or several
    (:class:`~surpyval.univariate.competing_risks.regression.
    discrete_time_causes.DiscreteTimeCompetingRisksModel`): the
    information criteria, how a query's counts and covariates are read,
    and the ends of the case bootstrap."""

    if TYPE_CHECKING:
        baseline: str
        columns: list[str]
        params: npt.NDArray
        Z: npt.NDArray
        _design: Any
        _log_likelihood: float

        def covariance(self) -> npt.NDArray: ...

        def _k(self) -> int: ...

        def _resampling(self, on_curve: bool = False) -> Any: ...

    def _parameter_bounds(self) -> list[tuple]:
        """Each parameter's range, as the other models give it: every one
        is unbounded."""
        return [(None, None)] * self.params.size

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The square roots of the diagonal of :meth:`covariance`."""
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self.covariance()))

    @property
    def log_likelihood(self) -> float:
        """The maximised log-likelihood: that of the trials of the
        person-period rows (Bernoulli, or multinomial with several
        causes), with no constant."""
        return self._log_likelihood

    def neg_ll(self) -> float:
        """``-log_likelihood``, as on every fitted model."""
        return -self.log_likelihood

    def aic(self) -> float:
        """Akaike's criterion, ``2k - 2 log L`` with ``k`` the estimated
        parameters (R's ``AIC`` of the ``glm`` on person-period rows)."""
        return float(2.0 * self._k() - 2.0 * self.log_likelihood)

    def aic_c(self) -> float:
        """The small-sample AIC, ``AIC + 2k(k + 1) / (N - k - 1)``, with
        ``N`` the unit-counts at risk (the trials); ``nan`` where
        ``N <= k + 1``, where it is undefined, as on every other model."""
        from surpyval.univariate.information_criteria import corrected_aic

        return corrected_aic(self.aic(), self._k(), self._design.trials)

    def bic(self) -> float:
        """The Bayesian criterion, ``k log N - 2 log L``, with ``N`` the
        unit-counts at risk (the person-period rows of R's ``glm``)."""
        return float(
            self._k() * np.log(self._design.trials) - 2.0 * self.log_likelihood
        )

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """The parameters with their standard errors, Wald ``z``,
        two-sided p-values (R's ``summary.glm``) and Wald bounds."""
        check_alpha_ci(alpha_ci)
        return wald_summary(self, alpha_ci)

    def _query_rows(self, x: Any, Z: Any) -> tuple:
        """Counts and covariate rows, paired, and a function giving a
        result the query's shape."""
        from surpyval.univariate.regression.regression_data import prepare_Z
        from surpyval.utils.shapes import check_paired_rows, flatten_query

        k = self.Z.shape[1]
        flat, restore = flatten_query(x)
        if Z is None:
            if k:
                raise ValueError(
                    f"Z is needed: the model has {k} covariate column(s) "
                    f"({', '.join(self.columns)})."
                )
            rows = np.zeros((1, 0))
        else:
            rows = prepare_Z(
                Z,
                getattr(self, "feature_names", None),
                getattr(self, "_model_spec", None),
            )
            if rows.ndim == 0:
                rows = rows.reshape(1, 1)
            elif rows.ndim == 1:
                rows = rows.reshape(-1, 1) if k == 1 else rows.reshape(1, -1)
            if rows.shape[1] != k:
                raise ValueError(
                    f"Z must have {k} column(s) ({', '.join(self.columns)}),"
                    f" one row per count; got shape {rows.shape}."
                )
        check_paired_rows(flat.size, rows.shape[0], grid=False)
        size = max(flat.size, rows.shape[0]) if flat.size else 0
        xs = flat if flat.size == size else np.full(size, flat[0])
        zr = rows if rows.shape[0] == size else np.repeat(rows, size, 0)

        def shaped(values: Any) -> Any:
            # one count for several rows: a value per row
            return restore(values) if flat.size == size else values

        return xs, zr, shaped

    def _along(
        self, x: Any, Z: Any, xl: Any, given: float | None
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, Any]:
        """The whole counts ``k`` of a query along the path ``Z`` (as
        :meth:`sf_tvc` takes it), 0 for one at or before ``given`` and
        ``nan`` where there is none, the counts ``j`` whose hazards their
        ``H`` sums, the covariate row on each, and a function giving a
        result the query's shape."""
        from surpyval.univariate.regression.tvc_path import CovariatePath
        from surpyval.univariate.regression.tvc_schedule import (
            as_covariate_path,
            is_item,
        )
        from surpyval.utils.shapes import flatten_query

        flat, shaped = flatten_query(x)
        g = 0.0 if given is None else float(given)
        missing = np.isnan(g)
        names = getattr(self, "feature_names", None)
        if hasattr(Z, "columns") and not is_item(Z):
            from surpyval.univariate.regression.regression_data import (
                prepare_Z,
            )

            Z = prepare_Z(Z, names, getattr(self, "_model_spec", None))
        path = as_covariate_path(
            Z, xl, names, None if given is None or missing else g
        )
        p = self.Z.shape[1]
        if path.p != p:
            raise ValueError(
                f"Z has {path.p} covariate(s) and the model was fitted "
                f"with {p}: {', '.join(self.columns) or 'none'}."
            )
        if missing:
            flat, g = np.full(flat.shape, np.nan), 0.0
        elif np.isfinite(g):
            g = max(np.floor(g), 0.0)
        with np.errstate(invalid="ignore"):
            k = np.where(np.isnan(flat), np.nan, np.floor(flat))
            k = np.where(k <= g, 0.0, k)
        free = self.baseline == "free"
        if np.any(np.isposinf(k)) and not free:
            if isinstance(path, CovariatePath) and path._unmarked:
                raise ValueError(
                    "x has an infinite count, and the covariates are a "
                    "function of time (CovariatePath.from_callable), whose "
                    "limit is not known. Ask at a finite count, or give "
                    "the path by its points (CovariatePath.from_points)."
                )
        # Past the data a free baseline's hazard is 0.
        last = np.max(k[np.isfinite(k)], initial=0.0)
        if free:
            last = float(self._design.K if np.isposinf(k).any() else last)
            last = min(last, float(self._design.K))
        j = np.arange(g + 1.0, last + 1.0) if last > g else np.zeros(0)
        return k, j, on_counts(path, j), shaped

    def _boot_ends(
        self,
        value: Any,
        curve: Any,
        tail: float,
        method: str,
        bound: str,
        n_boot: int,
        random_state: Any,
        on_curve: bool = False,
        limits: bool = True,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The ``tail`` and ``1 - tail`` ends of ``value(curve)`` over the
        case bootstrap's refits: the percentile ones (``"bootstrap"``), or
        Efron's BCa ones (``"bca"``, about the fit's own ``curve``, the
        acceleration from the jackknife over the same units: each row of
        count ``n`` left out once, standing for its ``n`` units).
        ``bound`` is the side of ``value`` asked for: a one-sided one is
        returned as both ends. ``on_curve`` as :meth:`_resampling`'s,
        ``limits`` as :meth:`_boot`'s."""
        from surpyval._bootstrap import warn_end_refits

        alpha_ci = 2.0 * tail if bound == "two-sided" else tail
        rs = self._resampling(on_curve)
        values = self._boot(rs, value, n_boot, random_state, limits, on_curve)
        if method == "bootstrap":
            warn_end_refits(values, alpha_ci, bound, default_rule=True)
            return _percentiles(values, tail)
        from surpyval._bootstrap import (
            jackknife_draws,
            kept_jackknife_fits,
            warn_jackknife,
        )
        from surpyval.univariate._refit_bounds import bca_bounds

        left = self._kept_refits(
            ("jackknife", on_curve),
            rs.counts.size,
            lambda: kept_jackknife_fits(rs),
        )
        warn_jackknife(left)
        jack, weights = jackknife_draws(rs, value, left)
        ends = bca_bounds(
            values,
            value(curve),
            jack,
            weights,
            alpha_ci,
            bound,
            alternative="method='lr'",
        )
        if bound != "two-sided":
            return ends, ends
        return ends[..., 0], ends[..., 1]

    def _boot(
        self,
        rs: Any,
        value: Any,
        n_boot: int,
        random_state: Any,
        limits: bool,
        on_curve: bool,
    ) -> Any:
        """``value(curve)`` for each of ``n_boot`` refits of the case
        bootstrap ``rs``, stacked. The refits are kept for a whole number as
        the seed, so that bounds on other parameters, at other counts or
        levels, take them again. ``limits`` is whether ``value`` of a
        refit at its limit (:attr:`_Curve.at_limit`) is that limit, for
        the warning's text: a coefficient of one is not, as such a refit
        does not estimate it."""
        from surpyval._bootstrap import bootstrap_draws, check_n_boot

        n_boot = check_n_boot(n_boot)

        def draw() -> Any:
            return bootstrap_draws(rs, None, n_boot, random_state)

        whole = isinstance(random_state, (int, np.integer))
        if whole and not isinstance(random_state, bool):
            key = (n_boot, int(random_state), on_curve)
            fits = self._kept_refits(key, n_boot, draw)
        else:
            fits = draw()
        with ignoring_warnings(), np.errstate(all="ignore"):
            values = [np.asarray(value(fit), dtype=float) for fit in fits.fits]
        fits.warn(
            advice="a bound may be 0 or 1; with so few failures, "
            "method='lr' is the bound to use",
            at_limit=limits and sum(fit.at_limit for fit in fits.fits),
        )
        return np.array(values, dtype=float)

    def _kept_refits(self, key: tuple, size: int, draw: Any) -> Any:
        """What ``draw()`` gives, about ``size`` refits, or what it gave
        before for this ``key``. Refits that would take more than
        :data:`_KEPT_BYTES` in all (each has a table of the data's rows) are
        not kept, and of the others the last :data:`_KEPT_SETS`."""
        from surpyval._bootstrap import keep_last

        kept = self.__dict__.setdefault("_boot_refits", {})
        found = kept.get(key)
        if found is None:
            found = draw()
            if size * self._table_bytes() <= _KEPT_BYTES:
                keep_last(kept, key, found, _KEPT_SETS)
        return found

    def _table_bytes(self) -> int:
        """The size of the tables of a fit's rows, in bytes."""
        X = self._design.X
        return sum(x.nbytes for x in (X if isinstance(X, list) else [X]))

    def __getstate__(self) -> dict:
        """What pickles: everything but the refits kept."""
        state = self.__dict__.copy()
        state.pop("_boot_refits", None)
        return state


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------


@names_its_missing_bounds
class DiscreteTimeRegressionModel(CountModelMixin):
    r"""A fitted discrete-time hazard regression: from
    :meth:`DiscreteTimeRegression.fit` or ``fit_from_df``.

    The hazard at count ``k`` (1, 2, ...) for covariates ``z`` is
    :math:`h(k \mid z) = g^{-1}(\alpha_k + \beta' z)`; ``sf``, ``ff``,
    ``Hf``, ``hf`` and ``df`` take counts and covariate rows paired as
    every regression model's do (one row for every count, or one count
    for every row). Between whole counts ``sf``, ``ff`` and ``Hf`` hold
    their value at the count below, and ``hf`` and ``df`` are 0.

    Attributes
    ----------
    link : str
        ``"cloglog"``, ``"logit"`` or ``"probit"``.
    baseline : str
        ``"free"``, ``"constant"`` or ``"log"``.
    params : numpy.ndarray
        The baseline's coefficients, then a coefficient per covariate
        column (``nan`` for an aliased one): for a free baseline
        ``alpha_k`` for each count with a failure (and a unit at risk
        that did not fail), for a constant one ``alpha``, and for a log
        one ``alpha`` and ``gamma``.
    parameter_names : list of str
        The names of :attr:`params`: ``alpha_<k>``, ``alpha``, ``gamma``,
        then each covariate column's name (``coef_j`` for an array).
    alpha : numpy.ndarray
        A free baseline's :math:`\alpha_k` for every count from 1 to the
        last at which a unit was at risk: ``-inf`` at a count with no
        failure (hazard 0, as the Kaplan-Meier estimate has there) and
        ``inf`` at one where every unit at risk failed. Past the last, the
        hazard is 0 and the curve holds. (The constant and log baselines'
        are in :attr:`params`.)
    beta : numpy.ndarray
        The covariates' coefficients (``nan`` for an aliased one): log
        hazard ratios with the cloglog link, log odds ratios of the hazard
        with the logit.
    aliased : numpy.ndarray
        The indices of the columns of ``Z`` the data do not determine.
    log_likelihood : float
        The maximised log-likelihood (the Bernoulli trials', with no
        constant: the survival likelihood of the lives).
    maximum : str
        ``"verified"``: proven to be the maximum. (The likelihood is concave,
        and data on which it has no finite maximum are refused.)
        ``"not proven"`` where the rounding is too coarse for the proof.
    maximum_gap : float or None
        The most the log-likelihood can be below its maximum, at most
        0.000001; ``None`` where there is no proof.
    is_tvc : bool
        Whether the model was fitted to covariates that change over the
        counts (:meth:`DiscreteTimeRegression.fit_tvc`). ``sf_tvc``,
        ``Hf_tvc`` and ``cb_tvc`` predict along a path of covariates,
        whichever way the model was fitted.
    tvc_subject_ids : numpy.ndarray or None
        The unit of each fitted row (``x``, ``c``, ``n``, ``tl``, ``Z``)
        of a ``fit_tvc`` model, sorted by unit and entry.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import DiscreteTimeRegression
    >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
    >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
    >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]
    >>> model = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
    >>> model.params.round(4)
    array([-2.5252,  1.7702])
    >>> model.sf([3, 3], [[0], [1]]).round(4)
    array([0.7865, 0.2441])
    >>> model.cb(3, [1], method="lr").round(4)
    array([0.0559, 0.5727])
    """

    def __init__(
        self,
        link: str,
        baseline: str,
        params: npt.ArrayLike,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
        names: list[str] | None,
        i: npt.NDArray | None = None,
    ) -> None:
        self.link = link
        self.baseline = baseline
        self.x = np.asarray(x, dtype=float)
        self.c = np.asarray(c, dtype=float)
        self.n = np.asarray(n, dtype=float)
        self.tl = np.asarray(tl, dtype=float)
        self.Z = np.asarray(Z, dtype=float).reshape(self.x.size, -1)
        self.is_tvc = i is not None
        self.tvc_subject_ids = i
        # The lives: each row's own, or (fit_tvc) all the rows of a unit,
        # which share its count n. The bootstrap draws lives.
        self._life = np.arange(self.x.size)
        self._life_n = self.n
        if i is not None:
            _, first, self._life = np.unique(
                i, return_index=True, return_inverse=True
            )
            self._life_n = self.n[first]
        k = self.Z.shape[1]
        self.columns = (
            list(names)
            if names is not None
            else [f"coef_{j}" for j in range(k)]
        )
        params = np.asarray(params, dtype=float)
        self.beta = params[params.size - k :].copy()
        self.aliased = np.flatnonzero(np.isnan(self.beta))
        self._kept = np.flatnonzero(~np.isnan(self.beta))
        d = _Design(
            self.x, self.c, self.n, self.tl, self.Z, baseline, self._kept
        )
        self._design = d
        if params.size != d.q + k:
            raise ValueError(
                f"params must hold the baseline's {d.q} coefficient(s) and "
                f"one per column of Z ({d.q + k} values), got {params.size}."
            )
        self.params = params
        if baseline == "free":
            base_names = [f"alpha_{int(p)}" for p in d.periods]
        elif baseline == "constant":
            base_names = ["alpha"]
        else:
            base_names = ["alpha", "gamma"]
        self.parameter_names = base_names + self.columns
        self._T = d.T()
        b = params[np.r_[np.arange(d.q), d.q + self._kept]]
        self._bs = np.linalg.solve(self._T, b)
        self._curve = _Curve(d, link, self._bs)
        if baseline == "free":
            alpha = d.fixed[1:].copy()
            est = np.isnan(alpha)
            alpha[est] = params[: d.q]
            self.alpha = alpha
        self._log_likelihood = _log_likelihood(d.y, d.m, link, d.X @ self._bs)
        score, info = score_and_information(
            d.y, d.m, d.X, link, d.X @ self._bs
        )
        p = d.X.shape[1]
        try:
            cov_s = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov_s = np.full((p, p), np.nan)
        self._cov_s = cov_s
        self.maximum_gap = d.shortfall(link, self._bs)
        self.maximum = state(self.maximum_gap, score, cov_s)

    # -- the parameters ---------------------------------------------------

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """The covariance of :attr:`params`: the inverse of the Fisher
        information of the person-period likelihood, as R's ``vcov`` of
        the ``glm`` on person-period rows; ``nan`` rows and columns for an
        aliased coefficient.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> model = DiscreteTimeRegression.fit(
        ...     [3, 5, 2, 8, 4, 6, 1, 7], [1, 0, 1, 0, 1, 0, 1, 0],
        ...     [0, 0, 0, 1, 0, 0, 0, 1], baseline="constant")
        >>> model.covariance().round(4)
        array([[ 0.5003, -0.5003],
               [-0.5003,  0.7558]])
        """
        p = self.params.size
        out = np.full((p, p), np.nan)
        q = self._design.q
        idx = np.r_[np.arange(q), q + self._kept]
        out[np.ix_(idx, idx)] = self._T @ self._cov_s @ self._T.T
        return out

    def _k(self) -> int:
        return self._design.q + self._kept.size

    # -- predictions ------------------------------------------------------

    def _query(self, x: Any, Z: Any) -> tuple:
        """Counts and scaled covariate rows, paired, and a function giving
        a result the query's shape."""
        xs, rows, shaped = self._query_rows(x, Z)
        return xs, self._design.at(rows), shaped

    def _H(self, x: Any, Z: Any) -> tuple:
        k, zs, shaped = self._query(x, Z)
        with np.errstate(invalid="ignore"):
            kk = np.where(np.isnan(k), np.nan, np.floor(k))
        H, _ = self._curve.cumulative(kk, zs)
        return H, shaped

    def Hf(self, x: Any, Z: Any = None) -> Any:
        """The cumulative hazard :math:`H(k \\mid z) = -\\log S(k \\mid
        z)`, summed over the counts up to ``x``.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> model = DiscreteTimeRegression.fit([1, 2, 2, 3, 4, 4],
        ...                                    c=[0, 0, 1, 0, 0, 1])
        >>> model.Hf([1, 2, 3, 4]).round(4)
        array([0.1823, 0.4055, 0.8109, 1.5041])
        """
        H, shaped = self._H(x, Z)
        return shaped(H)

    def sf(self, x: Any, Z: Any = None) -> Any:
        """The probability of surviving count ``x`` (failing after it),
        :math:`S(k \\mid z) = \\prod_{j \\le k} (1 - h(j \\mid z))`.
        Without covariates and with a free baseline it is the
        Kaplan-Meier estimate.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> model = DiscreteTimeRegression.fit([1, 2, 2, 3, 4, 4],
        ...                                    c=[0, 0, 1, 0, 0, 1])
        >>> model.sf([1, 2, 3, 4]).round(4)
        array([0.8333, 0.6667, 0.4444, 0.2222])
        """
        H, shaped = self._H(x, Z)
        return shaped(np.exp(-H))

    def ff(self, x: Any, Z: Any = None) -> Any:
        """The probability of failing on or before count ``x``,
        ``1 - sf``."""
        H, shaped = self._H(x, Z)
        return shaped(-np.expm1(-H))

    def hf(self, x: Any, Z: Any = None) -> Any:
        """The hazard: the probability of failing on count ``x`` having
        survived the counts before it (0 off the whole counts).

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> model = DiscreteTimeRegression.fit([1, 2, 2, 3, 4, 4],
        ...                                    c=[0, 0, 1, 0, 0, 1])
        >>> model.hf([1, 2, 3, 4]).round(4)
        array([0.1667, 0.2   , 0.3333, 0.5   ])
        """
        k, zs, shaped = self._query(x, Z)
        return shaped(self._curve.hazard(k, zs))

    def df(self, x: Any, Z: Any = None) -> Any:
        """The probability of failing on count ``x``, :math:`h(k \\mid z)
        S(k - 1 \\mid z)` (0 off the whole counts)."""
        k, zs, shaped = self._query(x, Z)
        h = self._curve.hazard(k, zs)
        with np.errstate(invalid="ignore"):
            prev = np.where(np.isnan(k), np.nan, np.floor(k) - 1.0)
        H, _ = self._curve.cumulative(prev, zs)
        with np.errstate(invalid="ignore"):
            out = np.where(h == 0, 0.0, h * np.exp(-H))
        return shaped(np.where(np.isnan(h), np.nan, out))

    # -- along a path of covariates ----------------------------------------

    def Hf_tvc(
        self,
        x: Any,
        Z: Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
    ) -> Any:
        r"""The cumulative hazard of a unit whose covariates follow a
        path, :math:`H(k) = -\sum_{j \le k} \log(1 - h(j \mid z_j))`,
        ``z_j`` the covariates in force on count ``j``. The arguments are
        those of :meth:`sf_tvc`, and ``sf_tvc = exp(-Hf_tvc)``.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
        >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
        >>> H = model.Hf_tvc([2, 4], [[0], [1]], xl=[0, 2])
        >>> H.round(4)
        array([0.1601, 1.1  ])
        """
        k, j, rows, shaped = self._along(x, Z, xl, given)
        return shaped(self._curve.along(k, j, self._design.at(rows))[0])

    def sf_tvc(
        self,
        x: Any,
        Z: Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
    ) -> Any:
        r"""The probability that a unit whose covariates follow a path
        survives count ``x``, :math:`\prod_{j \le x} (1 - h(j \mid
        z_j))`, ``z_j`` the covariates in force on count ``j``.

        A covariate that changes at ``a`` acts from the next count: count
        ``a`` has the old value and count ``a + 1`` the new one (4 and 5
        for a change at 4 or at 4.5), as the rows ``(xl, xr]`` of
        :meth:`DiscreteTimeRegression.fit_tvc` have it. The path must be
        *external*, known in advance and not driven by the unit's own
        state, for this to be a probability.

        Parameters
        ----------
        x : array like
            The counts.
        Z : StepSchedule, CovariatePath or array like
            The path of the covariates: a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`,
            a :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`
            (read on each count; nothing is integrated), or one covariate
            row per stretch, with ``xl`` giving where each starts. It must
            start at or before 0 (or ``given``), and the last value holds.
        xl : array like, optional
            Where each stretch starts, only with an array ``Z``.
        given : float, optional
            Survival given that the unit has survived count ``given``:
            1 at and before it, and after it the product over the counts
            after it, which the covariates before do not touch. A ``nan``
            gives ``nan``.

        Examples
        --------
        A unit loaded (``z = 1``) from its third count on:

        >>> from surpyval import DiscreteTimeRegression, StepSchedule
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
        >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
        >>> path = StepSchedule.from_changepoints([0, 2], [0, 1])
        >>> model.sf_tvc([1, 2, 3, 4], path).round(4)
        array([0.9231, 0.8521, 0.5325, 0.3329])
        >>> model.sf_tvc([3, 4], path, given=2).round(4)
        array([0.625 , 0.3906])
        """
        k, j, rows, shaped = self._along(x, Z, xl, given)
        H, _ = self._curve.along(k, j, self._design.at(rows))
        return shaped(np.exp(-H))

    @wald_needs_a_maximum
    def cb_tvc(
        self,
        x: Any,
        Z: Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        r"""Confidence bounds on ``sf`` (the default), ``ff`` or ``Hf``
        along a path of covariates, the bounds of :meth:`cb` carried along
        it: on :math:`\log H` of :meth:`Hf_tvc`, by the delta method
        (``"wald"``), the likelihood ratio (``"lr"``) or the case
        bootstrap (``"bootstrap"``, ``"bca"``). A path that never changes
        gives :meth:`cb`.

        Parameters
        ----------
        x, Z, xl, given
            As for :meth:`sf_tvc`. With ``given`` the bounds are on the
            survival from there: 1, with no width, at and before it.
        on : str, optional
            ``"sf"`` (or ``"R"``), ``"ff"`` (or ``"F"``) or ``"Hf"``.
            The hazard on a count depends on that count's covariates
            alone: bound it with :meth:`cb` (``on="hf"``) at them.
        alpha_ci, bound, method, n_boot, random_state
            As for :meth:`cb`.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
        >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
        >>> model.cb_tvc(4, [[0], [1]], xl=[0, 2], method="lr").round(4)
        array([0.1227, 0.6055])
        """
        on = _ON_ALIASES.get(on, on)
        if on in ("hf", "df"):
            raise ValueError(
                f"on={on!r} is not bounded along a path: the hazard on a "
                "count depends on that count's covariates alone. Bound it "
                "with cb(k, z, on='hf'), z the covariates in force on "
                "count k."
            )
        if on not in _ON:
            raise ValueError(
                f"on must be 'sf', 'ff' or 'Hf' (or 'R', 'F'), got {on!r}."
            )
        check_alpha_ci(alpha_ci)
        if bound not in _BOUNDS:
            raise ValueError(f"bound must be one of {_BOUNDS}, got {bound!r}.")
        method = check_bound_method(self, "cb_tvc", method, _CB_METHODS)
        warn_past_tested(alpha_ci, method)
        asked = (alpha_ci, bound)
        level = signed_side(alpha_ci, bound) if method == "lr" else asked
        k, j, rows, shaped = self._along(x, Z, xl, given)
        zs = self._design.at(rows)

        def counts(i: int) -> tuple[npt.NDArray, npt.NDArray]:
            upto = j <= k[i]
            return j[upto], zs[upto]

        out = self._through_log_H(
            on,
            self._curve.along(k, j, zs, grad=True),
            counts,
            lambda idx: lambda c: _log(c.along(k[idx], j, c.d.at(rows))[0]),
            asked,
            level,
            method,
            n_boot,
            random_state,
        )
        return shaped(out)

    # -- bounds -----------------------------------------------------------

    @wald_needs_a_maximum
    def cb(
        self,
        x: Any,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        r"""Confidence bounds on ``sf`` (the default), ``ff``, ``Hf`` or
        ``hf`` at counts ``x`` and covariate rows ``Z``.

        The bounds on ``sf``, ``ff`` and ``Hf`` are bounds on
        :math:`\log H(k \mid z)` carried through each (so they stay in
        range and agree with each other), and those on ``hf`` are bounds
        on the linear predictor :math:`\alpha_k + \beta' z` carried
        through the inverse link.

        - ``method="wald"`` (the default): the delta method on
          :math:`\log H` (the log-log bound on ``sf``), and the linear
          predictor's Wald bound for ``hf``, from :meth:`covariance`.
        - ``method="lr"``: the likelihood-ratio bounds, the values of the
          target at which the profile log-likelihood is :math:`z^2 / 2`
          below its maximum. For ``hf`` the profile of a linear function
          of the coefficients, as the binomial regression's; for the
          others the lowest and highest :math:`\log H(k \mid z)` over
          the coefficients the likelihood does not reject, each climbed to
          along the edge of that set.
        - ``method="bootstrap"``: the case bootstrap's percentile bounds,
          the units resampled with replacement and refitted ``n_boot``
          times. A refit with no finite maximum (a covariate level left
          with no failure, say) is kept with its hazards at their limits,
          and counted in one warning.
        - ``method="bca"``: Efron's bias-corrected and accelerated (BCa)
          interval of the same refits (Efron 1987; Efron & Tibshirani
          1993, ch. 14), of :math:`\log H` and of the linear predictor as
          above, its acceleration from the jackknife over the same units,
          as :meth:`param_cb`'s. Where leaving one unit out puts that
          quantity at a limit (the only failure up to count ``x``), the
          acceleration is not defined and is taken as 0.

        A value fixed by the data (``sf`` 1 before the first failure, a
        free baseline's hazard of 0 at a count with no failure, or of 1
        where every unit at risk failed) has itself as both bounds.

        Parameters
        ----------
        x : array like
            The counts.
        Z : array like or DataFrame, optional
            The covariate rows, paired with ``x`` as :meth:`sf` pairs them.
        on : str, optional
            ``"sf"`` (or ``"R"``), ``"ff"`` (or ``"F"``), ``"Hf"`` or
            ``"hf"``. ``"df"`` is refused: it is a product of the hazard
            and the survival at the count before, bound those instead.
        alpha_ci : float, optional
            The bounds' total tail probability, 0.05 by default.
        bound : str, optional
            ``"two-sided"`` (a last axis ``[lower, upper]``), ``"lower"``
            or ``"upper"``.
        method : str, optional
            ``"wald"``, ``"lr"``, ``"bootstrap"`` or ``"bca"``.
        n_boot : int, optional
            Keyword only: the bootstrap's refits, 1000 by default.
        random_state : None, int or numpy.random.Generator, optional
            Keyword only: the bootstrap's seed; ``None`` draws from
            numpy's global generator.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
        >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeRegression.fit(x, z, c)
        >>> model.cb(3, [1]).round(4)
        array([0.018 , 0.5658])
        >>> model.cb(3, [1], on="hf", method="lr").round(4)
        array([0.1287, 0.9559])
        """
        on = _ON_ALIASES.get(on, on)
        if on == "df":
            raise ValueError(
                "on='df' is not bounded: the probability of failing on a "
                "count is the hazard there times the survival to the count "
                "before, not a monotone function of one quantity. Bound "
                "on='hf' and on='sf' (at x - 1) instead."
            )
        if on not in _ON:
            raise ValueError(
                f"on must be one of {_ON} (or 'R', 'F'), got {on!r}."
            )
        check_alpha_ci(alpha_ci)
        if bound not in _BOUNDS:
            raise ValueError(f"bound must be one of {_BOUNDS}, got {bound!r}.")
        method = check_bound_method(self, "cb", method, _CB_METHODS)
        warn_past_tested(alpha_ci, method)
        asked = (alpha_ci, bound)
        if method == "lr":
            # A one-sided bound above one half is the other side's.
            alpha_ci, bound = signed_side(alpha_ci, bound)
        k, rows, shaped = self._query_rows(x, Z)
        if on == "hf":
            tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
            crit = critical_value(alpha_ci, bound)
            ends = self._hf_bounds(
                k, rows, tail, crit, method, bound, n_boot, random_state
            )
            return shaped(_pick(ends, bound))
        with np.errstate(invalid="ignore"):
            kk = np.where(np.isnan(k), np.nan, np.floor(k))
        curve, zs = self._curve, self._design.at(rows)
        out = self._through_log_H(
            on,
            curve.cumulative(kk, zs, grad=True),
            lambda i: curve.counts_to(float(kk[i]), zs[i]),
            lambda idx: lambda c: _log(
                c.cumulative(kk[idx], c.d.at(rows[idx]))[0]
            ),
            asked,
            (alpha_ci, bound),
            method,
            n_boot,
            random_state,
        )
        return shaped(out)

    def _through_log_H(
        self,
        on: str,
        H: tuple[npt.NDArray, npt.NDArray | None],
        counts: Any,
        refitted: Any,
        asked: tuple[float, str],
        level: tuple[float, str],
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> npt.NDArray:
        """The bounds on ``sf``, ``ff`` or ``Hf`` (``on``) carried through
        those on ``log H``: ``H`` the cumulative hazards and their
        gradients, ``counts(i)`` the counts the ``i``-th sums over with
        the scaled covariates on each, and ``refitted(idx)`` the function
        that gives ``log H`` at the points ``idx`` from a refit's curve.
        ``level`` is ``(alpha_ci, bound)`` as the method takes them,
        ``asked`` as the caller gave them."""
        alpha_ci, bound = level
        sides = {"two-sided": [0, 1], "lower": [0], "upper": [1]}[bound]
        if on == "sf":
            sides = [1 - side for side in sides]
        with bound_as_asked(
            asked[1], "Compare it with method='bootstrap'", asked[0]
        ):
            lo, hi = self._logH_bounds(
                H,
                counts,
                refitted,
                alpha_ci,
                bound,
                method,
                n_boot,
                random_state,
                sides,
            )
        with np.errstate(over="ignore"):
            Hlo, Hhi = np.exp(lo), np.exp(hi)
        if on == "Hf":
            lo, hi = Hlo, Hhi
        elif on == "sf":
            lo, hi = np.exp(-Hhi), np.exp(-Hlo)
        else:
            lo, hi = -np.expm1(-Hlo), -np.expm1(-Hhi)
        return _pick((lo, hi), bound)

    def _hf_bounds(
        self,
        k: npt.NDArray,
        rows: npt.NDArray,
        tail: float,
        crit: float,
        method: str,
        bound: str,
        n_boot: int,
        random_state: Any,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        from scipy import stats

        q = float(stats.norm.ppf(1.0 - tail))
        curve = self._curve
        zs = self._design.at(rows)
        h = curve.hazard(k, zs)
        lo, hi = h.copy(), h.copy()
        on = np.isfinite(k) & (k >= 1) & (k == np.floor(k))
        kk = np.where(on, k, 1.0)
        free = on & np.isnan(self._design.fixed_at(kk))
        free &= np.all(np.isfinite(zs), axis=1)
        idx = np.flatnonzero(free)
        if idx.size == 0:
            return lo, hi
        A = curve.rows(kk[idx], zs[idx])
        if method == "wald":
            value = A @ self._bs
            se = np.sqrt(np.einsum("ij,jk,ik->i", A, self._cov_s, A))
            e_lo, e_hi = value - q * se, value + q * se
        elif method == "lr" and not crit > 0:
            # (one side at a level of one half: the bound is the estimate)
            e_lo = e_hi = A @ self._bs
        elif method == "lr":
            d = self._design
            e_lo = np.empty(idx.size)
            e_hi = np.empty(idx.size)
            for i, a in enumerate(A):
                e_lo[i], e_hi[i] = _profile(
                    d.y, d.m, d.X, self.link, self._bs, self._cov_s, a, crit
                )
        else:
            e_lo, e_hi = self._boot_ends(
                lambda c: c.eta(kk[idx], c.d.at(rows[idx])),
                curve,
                tail,
                method,
                bound,
                n_boot,
                random_state,
                on_curve=True,
            )
        lo[idx] = _hazard_of(self.link, e_lo)
        hi[idx] = _hazard_of(self.link, e_hi)
        return lo, hi

    def _logH_bounds(
        self,
        at: tuple[npt.NDArray, npt.NDArray | None],
        counts: Any,
        refitted: Any,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
        sides: list[int],
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The bounds on ``log H`` (the arguments
        :meth:`_through_log_H`'s), of which the caller returns those of
        ``sides`` (0 lower, 1 upper): what a warning is of."""
        from scipy import stats

        tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
        crit = critical_value(alpha_ci, bound)
        q = float(stats.norm.ppf(1.0 - tail))
        H, G = at
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log(H)
        lo, hi = L.copy(), L.copy()
        assert G is not None
        moving = np.isfinite(L) & np.any(G != 0, axis=1)
        idx = np.flatnonzero(moving)
        if idx.size == 0:
            return lo, hi
        if method == "wald":
            g = G[idx] / H[idx, None]
            se = np.sqrt(np.einsum("ij,jk,ik->i", g, self._cov_s, g))
            lo[idx], hi[idx] = L[idx] - q * se, L[idx] + q * se
        elif method == "lr" and crit > 0:
            # (at a critical value of 0, one side at a level of one half,
            # the bound is the estimate, as ``lo`` and ``hi`` are)
            sure = np.ones((idx.size, 2), dtype=bool)
            # (a far point's hazard can underflow, and is then not solved)
            with np.errstate(all="ignore"):
                for j, i in enumerate(idx):
                    upto, zrow = counts(i)
                    (lo[i], hi[i]), sure[j] = self._profile_logH(
                        upto, zrow, crit, tuple((-1.0, 1.0)[k] for k in sides)
                    )
            if not np.all(sure[:, sides]):
                warn_unsettled(
                    "on the cumulative hazard or the survival function",
                    found=["search"],
                )
        elif method != "lr":
            lo[idx], hi[idx] = self._boot_ends(
                refitted(idx),
                self._curve,
                tail,
                method,
                # (the side of ``log H``, as ``sides`` has it)
                bound if len(sides) == 2 else ("lower", "upper")[sides[0]],
                n_boot,
                random_state,
                on_curve=True,
            )
        return lo, hi

    def _profile_logH(
        self,
        j: npt.NDArray,
        zrow: npt.NDArray,
        crit: float,
        sides: tuple[float, ...],
    ) -> tuple[tuple[float, float], tuple[bool, bool]]:
        """The likelihood-ratio bounds on ``log H``, the cumulative hazard
        summed over the counts ``j`` with the scaled covariates ``zrow``
        on each: the values at which twice the fall of the likelihood
        maximised with ``log H`` held is ``crit``, and whether each is
        confirmed.

        ``H`` is a sum of ``-log(1 - h(eta))``, each convex in the
        coefficients under the three links, and the region is convex (the
        binomial log-likelihood is concave). So the lower bound is a
        convex problem, with one minimum. The upper one is the maximum of
        a convex function, which can have more than one: it is checked
        from other corners of the region (:meth:`_other_corners`), and
        goes on from one that reaches further. A side is confirmed where
        its deviance is ``crit``."""
        d, link, curve = self._design, self.link, self._curve

        def g(b: npt.NDArray) -> tuple[float, npt.NDArray, npt.NDArray]:
            return curve.log_H_over(j, zrow, b)

        return profile_ends(
            lambda b: _log_likelihood(d.y, d.m, link, d.X @ b),
            lambda b: score_and_information(d.y, d.m, d.X, link, d.X @ b),
            g,
            self._bs,
            self._cov_s,
            crit,
            lambda side: (
                self._other_corners(j, zrow, crit) if side > 0 else []
            ),
            self._slopes,
            sides,
        )

    def _slopes(self, b: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The score, and minus the second derivative of the
        log-likelihood."""
        d, link = self._design, self.link
        eta = d.X @ b
        bend = trial_curvature(d.y, d.m, link, eta)
        score = d.X.T @ trial_score(d.y, d.m, link, eta)
        return score, d.X.T @ (bend[:, None] * d.X)

    def _other_corners(
        self, j: npt.NDArray, zrow: npt.NDArray, crit: float
    ) -> list[npt.NDArray]:
        """The points at which one count alone would have its greatest
        hazard, by the Wald approximation of the region at ``crit``: where
        ``H`` is nearly all one count's, its maximum is at that count's.
        The counts are the first and the last whose hazard is estimated
        and, along a path, the first and the last of each stretch with one
        covariate row, those with the greatest hazards there of more than
        ``_CORNERS``. A hazard that is one number over the counts has one
        corner: none is needed."""
        est = np.isnan(self._design.fixed_at(j))
        j, zrow = j[est], zrow[est]
        if j.size < 2:
            return []
        steps = np.any(zrow[1:] != zrow[:-1], axis=1)
        if self._design.baseline == "constant" and not steps.any():
            return []
        ends = np.unique(
            np.r_[0, np.flatnonzero(steps), np.flatnonzero(steps) + 1]
        )
        ends = np.unique(np.r_[ends, j.size - 1])
        rows = self._curve.rows(j[ends], zrow[ends])
        moves = rows @ self._cov_s
        size = np.sqrt(np.einsum("ij,ij->i", moves, rows))
        good = np.isfinite(size) & (size > 0)
        if good.sum() > _CORNERS:
            most = _dot(rows, self._bs) + np.sqrt(crit) * size
            most = np.where(good, most, -np.inf)
            keep = np.argsort(-most, kind="stable")[:_CORNERS]
            chosen = np.zeros(good.size, dtype=bool)
            chosen[keep] = True
            good &= chosen
        return [
            self._bs + np.sqrt(crit) * move / s
            for move, s in zip(moves[good], size[good])
        ]

    def _resampling(self, on_curve: bool = False) -> Any:
        """The case bootstrap's units (each life's ``n``, drawn as one
        multinomial; a unit of a ``fit_tvc`` is drawn with every row it
        has) and its refit. ``on_curve`` is for a value of the
        refit's curve: a column its resample does not determine is then
        left out of the refit, as :meth:`DiscreteTimeRegression.fit`
        leaves it out. A coefficient's bounds read the refit with every
        column the fit has."""
        from surpyval._bootstrap import Resample, Resampling

        def refit(resample: Resample) -> _Curve:
            counts = resample.counts.astype(float)[self._life]
            use = counts > 0
            x, c, n, tl, Z = (
                self.x[use],
                self.c[use],
                counts[use],
                self.tl[use],
                self.Z[use],
            )
            kept = self._kept
            if on_curve:
                kept = np.delete(
                    kept, _undetermined(Z[:, kept], x, c, n, tl, self.baseline)
                )
            design, bs, ok = _solve(
                x,
                c,
                n,
                tl,
                Z,
                self.link,
                self.baseline,
                kept,
                strict=False,
            )
            curve = _Curve(design, self.link, bs)
            # (a covariate level, or the whole resample, left with no
            # failures: the hazards at those limits, so a bound may be 0
            # or 1)
            curve.maximum = reached(True) if ok else "no finite maximum"
            return curve

        return Resampling(self._life_n, refit, multinomial=True)

    def _aliased_parameters(self) -> list[str]:
        """The names of the aliased columns' coefficients (for
        ``param_cb``: the last ``k`` parameters are the coefficients)."""
        names = self.parameter_names
        start = len(names) - self.beta.size
        return [names[start + j] for j in self.aliased.tolist()]

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str | int,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on one parameter, named as in
        :attr:`parameter_names` (or its index): ``"wald"``, ``"lr"``
        (the profile likelihood's), ``"bootstrap"`` (the case
        bootstrap's percentiles) or ``"bca"``: Efron's bias-corrected and
        accelerated (BCa) interval of the same refits (Efron 1987; Efron &
        Tibshirani 1993, ch. 14), the bias correction from the share of
        refits below the estimate, the acceleration from the jackknife
        over the same units (the model refitted with each unit left out,
        once per row of count ``n``, standing for its ``n`` units); its
        levels read at the ``(n + 1) p``-th smallest refit, the package's
        rule, where the percentile bounds here keep numpy's default
        ``(n - 1) p``. ``nan`` for an aliased coefficient.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
        >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
        >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeRegression.fit(x, z, c, baseline="constant")
        >>> model.param_cb("coef_0", method="lr").round(4)
        array([0.4331, 3.3294])
        """
        from scipy import stats

        if isinstance(name, (int, np.integer)) and not isinstance(name, bool):
            index = int(name)
            if not 0 <= index < self.params.size:
                raise ValueError(
                    f"name must be one of {self.parameter_names} or an "
                    f"index below {self.params.size}, got {name!r}."
                )
        elif name in self.parameter_names:
            index = self.parameter_names.index(name)
        else:
            raise ValueError(
                f"name must be one of {self.parameter_names}, got {name!r}."
            )
        check_alpha_ci(alpha_ci)
        if bound not in _BOUNDS:
            raise ValueError(f"bound must be one of {_BOUNDS}, got {bound!r}.")
        method = check_bound_method(self, "param_cb", method, _CB_METHODS)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            # A one-sided bound above one half is the other side's.
            alpha_ci, bound = signed_side(alpha_ci, bound)
        if np.isnan(self.params[index]):
            from surpyval._bootstrap import check_refits
            from surpyval.univariate.regression._aliasing import (
                aliased_bound,
            )

            def check() -> None:
                # (what the method's refits refuse, with none drawn)
                if method in ("bootstrap", "bca"):
                    self._resampling()
                    check_refits(n_boot, random_state)

            aliased = aliased_bound(
                self, self.parameter_names[index], bound, check
            )
            if aliased is not None:
                return aliased if bound == "two-sided" else aliased[0]
            nan = np.float64(np.nan)
            return np.array([nan, nan]) if bound == "two-sided" else nan
        q_ = self._design.q
        e = np.zeros(self.params.size)
        e[index] = 1.0
        a = e[np.r_[np.arange(q_), q_ + self._kept]] @ self._T
        tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
        z = float(stats.norm.ppf(1.0 - tail))
        value = float(a @ self._bs)
        if method == "wald":
            se = float(np.sqrt(a @ self._cov_s @ a))
            lo, hi = value - z * se, value + z * se
        elif method == "lr":
            crit = critical_value(alpha_ci, bound)
            d = self._design
            # (one side at a level of one half: the bound is the estimate)
            lo, hi = (value, value)
            if crit > 0:
                lo, hi = _profile(
                    d.y, d.m, d.X, self.link, self._bs, self._cov_s, a, crit
                )
        else:
            ends = self._boot_ends(
                lambda c: np.array([_named(c, self, index)]),
                self._curve,
                tail,
                method,
                bound,
                n_boot,
                random_state,
                limits=index < q_ and self.parameter_names[index] != "gamma",
            )
            lo, hi = float(ends[0][0]), float(ends[1][0])
        return _pick((np.float64(lo), np.float64(hi)), bound)

    # -- draws --------------------------------------------------------------

    def random(
        self, size: int, Z: Any = None, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Draw ``size`` lives (whole counts) for each covariate row of
        ``Z``. A free baseline says nothing past the last count at which a
        unit was at risk: a life that survives it is ``inf``.

        Returns the draws, row by row, and the covariate row of each.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> model = DiscreteTimeRegression.fit(
        ...     [3, 5, 2, 8, 4, 6, 1, 7], [1, 0, 1, 0, 1, 0, 1, 0],
        ...     [0, 0, 0, 1, 0, 0, 0, 1], baseline="constant")
        >>> model.random(5, [[1]], random_state=0)[0]
        array([2., 1., 1., 1., 4.])
        """
        from surpyval.utils.rng import as_generator

        if not (isinstance(size, (int, np.integer)) and size >= 0):
            raise ValueError(f"size must be a whole number, got {size!r}.")
        rng = as_generator(random_state)
        k = self.Z.shape[1]
        if Z is None:
            if k:
                raise ValueError(
                    f"Z is needed: the model has {k} covariate column(s)."
                )
            rows = np.zeros((1, 0))
        else:
            from surpyval.univariate.regression.regression_data import (
                prepare_Z,
            )
            from surpyval.utils.shapes import covariate_rows

            rows = covariate_rows(
                prepare_Z(
                    Z,
                    getattr(self, "feature_names", None),
                    getattr(self, "_model_spec", None),
                ),
                k,
            )
        out = []
        for row in rows:
            target = -np.log1p(-rng.uniform(size=int(size)))
            out.append(self._invert(target, row))
        draws = np.concatenate(out) if out else np.zeros(0)
        return draws, np.repeat(rows, int(size), axis=0)

    def _invert(self, target: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
        """The smallest count at which ``H(k | row)`` reaches each
        target."""
        zs = self._design.at(row[None, :])
        if not np.all(np.isfinite(zs)):
            return np.full(target.size, np.nan)
        if target.size == 0:
            return target
        if self.baseline == "constant":
            term = float(self._curve.cumulative(np.array([1.0]), zs)[0][0])
            with np.errstate(divide="ignore"):
                k = np.ceil(target / term * (1.0 - 1e-15))
            return np.maximum(k, 1.0)
        J = self._design.K if self.baseline == "free" else 64
        while True:
            j = np.arange(1.0, J + 1.0)
            H, _ = self._curve.cumulative(j, np.repeat(zs, J, axis=0))
            if self.baseline == "free" or H[-1] >= target.max() or J > 2**30:
                break
            J *= 2
        at = np.searchsorted(H, target, side="left")
        return np.where(at < J, at + 1.0, np.inf)

    # -- saving -------------------------------------------------------------

    def to_dict(self) -> dict:
        """A plain, JSON-ready dictionary of the model: its link,
        baseline, parameters and the data it was fitted to (which the
        likelihood-ratio and bootstrap bounds refit).

        Examples
        --------
        >>> import surpyval
        >>> from surpyval import DiscreteTimeRegression
        >>> model = DiscreteTimeRegression.fit([1, 2, 2, 3, 4, 4],
        ...                                    c=[0, 0, 1, 0, 0, 1])
        >>> back = surpyval.from_dict(model.to_dict())
        >>> back.sf(3).round(4)
        np.float64(0.4444)
        """
        return declared_to_dict(self)

    _model_tag = "DiscreteTimeRegressionModel"
    _model_kind = "a discrete-time hazard regression"
    _fields = (
        Field("link"),
        Field("baseline"),
        Field("params", FLOATS.numbers()),
        Field("parameter_names", LIST),
        Field("x", FLOATS.numbers()),
        Field("c", FLOATS.numbers()),
        Field("n", FLOATS.numbers()),
        Field("tl", FLOATS.numbers()),
        Field("Z", TOLIST),
        Field("columns", LIST),
        Field("feature_names", LIST, optional=True),
        # (an older reader would resample the rows of a unit as units)
        Field(
            "tvc_subject_ids", UNIT_IDS, optional=True, since=SCHEMA_UNIT_ROWS
        ),
    )

    @classmethod
    def _from_fields(
        cls, values: dict[str, Any]
    ) -> DiscreteTimeRegressionModel:
        link, baseline = values.pop("link"), values.pop("baseline")
        if link not in LINKS:
            raise ValueError(f"link must be one of {LINKS}, got {link!r}.")
        if baseline not in BASELINES:
            raise ValueError(
                f"baseline must be one of {BASELINES}, got {baseline!r}."
            )
        # (the names are the model's own, made again from the columns)
        values.pop("parameter_names")
        x = values.pop("x")
        return cls(
            link,
            baseline,
            values.pop("params"),
            x,
            values.pop("c"),
            values.pop("n"),
            values.pop("tl"),
            values.pop("Z").reshape(x.size, -1),
            values.pop("columns"),
            values.pop("tvc_subject_ids", None),
        )

    def __repr__(self) -> str:
        table = self.summary().round(6).to_string()
        return (
            "Discrete-Time Hazard Regression\n"
            "===============================\n"
            f"Link       : {self.link}\n"
            f"Baseline   : {self.baseline}\n"
            f"Units      : {self._life_n.sum():g} "
            f"({self._design.failures:g} "
            f"failed, {self._design.trials:g} unit-counts at risk)\n"
            f"Log-Like   : {self.log_likelihood:.6g}\n"
            f"{table}"
        )


def _percentiles(
    values: npt.NDArray, tail: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The ``tail`` and ``1 - tail`` percentiles of each column of
    ``values``, interpolated as numpy's default does; ``values`` may hold
    infinities (a refit's hazard of 0 or 1), and a percentile between an
    infinite value and a finite one is the infinite one."""
    v = np.sort(values, axis=0)
    n = v.shape[0]

    def at(q: float) -> npt.NDArray:
        h = (n - 1) * q
        lo = int(np.floor(h))
        hi = min(lo + 1, n - 1)
        frac = h - lo
        a, b = v[lo], v[hi]
        with np.errstate(invalid="ignore"):
            mid = a + frac * (b - a)
        out = np.where((a == b) | (frac == 0), a, mid)
        out = np.where(np.isinf(a) & (frac > 0) & (a != b), a, out)
        return np.where(np.isinf(b) & (frac > 0) & np.isfinite(a), b, out)

    return at(tail), at(1.0 - tail)


def _log(H: npt.NDArray) -> npt.NDArray:
    with np.errstate(divide="ignore"):
        return np.log(H)


def _hazard_of(link: str, eta: npt.NDArray) -> npt.NDArray:
    eta = np.asarray(eta, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        h = np.exp(link_pieces(link, eta)[0])
    return np.where(eta == np.inf, 1.0, np.where(eta == -np.inf, 0.0, h))


def _named(
    curve: _Curve, model: DiscreteTimeRegressionModel, index: int
) -> float:
    """The parameter ``index`` of ``model`` (by its name) in a refit's
    curve: an ``alpha_k`` is the refit's linear predictor at ``k`` with
    every covariate 0 (``-inf`` if no unit failed there), a coefficient
    its value (0 if the refit could not estimate it, as with no failure
    at all)."""
    d = curve.d
    if d.failures == 0 and model.baseline != "free":
        return -np.inf if index == 0 else 0.0
    T = d.T()
    b = T @ curve.bs
    name = model.parameter_names[index]
    q = d.q
    if index >= model._design.q:
        j = index - model._design.q
        pos = np.flatnonzero(model._kept == j)
        return float(b[q + pos[0]]) if pos.size else 0.0
    if model.baseline != "free":
        return float(b[index])
    k = int(name.split("_", 1)[1])
    fixed = d.fixed_at(np.array([float(k)]))[0]
    if not np.isnan(fixed):
        return float(fixed)
    return float(b[d.col[k]])


def profile_ends(
    ll: Callable[[npt.NDArray], float],
    fisher: Callable[[npt.NDArray], tuple[npt.NDArray, npt.NDArray]],
    g: Callable[[npt.NDArray], tuple[float, npt.NDArray, npt.NDArray]],
    b_hat: npt.NDArray,
    cov: npt.NDArray,
    crit: float,
    corners: Callable[[float], list[npt.NDArray]],
    slopes: Callable[[npt.NDArray], tuple[npt.NDArray, npt.NDArray]],
    sides: tuple[float, ...] = (-1.0, 1.0),
) -> tuple[tuple[float, float], tuple[bool, bool]]:
    """The likelihood-ratio bounds on a function of the coefficients:
    the lowest and the highest values of ``g`` (which gives its value,
    gradient and Hessian) at which twice the fall of the log-likelihood
    ``ll`` maximised with ``g`` held is ``crit``, and whether each is
    confirmed (its deviance is ``crit``). ``ll`` is concave, ``b_hat`` its
    maximum and ``cov`` the covariance there, and ``fisher`` gives its
    score and information. ``corners(side)`` are the other points a side
    (-1 lower, 1 upper) is checked from: the search goes on from one that
    reaches further. A side not in ``sides`` is ``nan`` and not searched.

    As ``ll`` is concave the coefficients allowed are a convex set, and each
    end is first climbed to along its edge (``_edge_climb``), from the
    estimate's own way out and from every corner, with the exact ``slopes``
    of ``ll`` (its score, and minus its second derivative). Where a climb
    has no answer (a side that is open, a hazard that underflows) the side
    is searched as said above."""
    from scipy.optimize import brentq

    from surpyval.univariate._edge_climb import Region, highest

    t_hat, grad, _ = g(b_hat)
    se = float(np.sqrt(grad @ cov @ grad))
    if not (np.isfinite(se) and se > 0):
        se = 1.0
    ll_hat = ll(b_hat)
    start = {"b": b_hat}

    def gap(t: float) -> float:
        b, top = _held(ll, fisher, g, t, start["b"])
        if np.all(np.isfinite(b)):
            start["b"] = b
        out = 2.0 * (ll_hat - top) - crit
        return out if np.isfinite(out) else np.inf

    def walked(t: float, b: npt.NDArray, side: float) -> float:
        """The crossing walked to from ``t``, inside the region at
        ``b``, each step from the last point inside: shorter where
        one is outside, or is not solved."""
        step = se
        while step > 1e-12 * (1.0 + abs(t)):
            start["b"] = b
            if gap(t + side * step) < 0:
                t, b = t + side * step, start["b"]
                step *= 2.0
            else:
                step *= 0.5
        start["b"] = b
        return t

    def crossing(side: float) -> float:
        step, inner = se, t_hat
        start["b"] = b_hat
        for _ in range(_MAX_DOUBLINGS):
            if gap(t_hat + side * step) >= 0:
                break
            inner = t_hat + side * step
            step *= 2.0
        else:
            return side * np.inf
        outer = t_hat + side * step
        start["b"] = b_hat
        lo, hi = sorted((inner, outer))
        xtol = 1e-12 * (1.0 + abs(t_hat))
        try:
            return brentq(gap, lo, hi, xtol=xtol, rtol=1e-14)
        except ValueError:
            # (from the estimate, a far point is not always solved)
            return walked(t_hat, b_hat, side)

    region = Region(ll, slopes, b_hat, crit)
    out = np.sqrt(crit) * (cov @ grad) / se
    ends, sure = [], []
    for side in (-1.0, 1.0):
        if side not in sides:
            ends.append(np.nan)
            sure.append(True)
            continue
        others = corners(side)
        climbed = highest(region, g, side, [b_hat + side * out, *others])
        if climbed is not None:
            ends.append(climbed[0])
            sure.append(True)
            continue
        t = crossing(side)
        if np.isfinite(t) and not abs(gap(t)) < _CONFIRMED:
            t = walked(t_hat, b_hat, side)
        others = others if np.isfinite(t) else []
        if others:
            further = t + side * _HAIR * (1.0 + abs(t))
            own = start["b"]
            for b in others:
                start["b"] = b
                if gap(further) < 0:
                    t = walked(further, start["b"], side)
                    own = start["b"]
                    further = t + side * _HAIR * (1.0 + abs(t))
            # (a corner's failed try can have run far from the end)
            start["b"] = own
        ends.append(t)
        sure.append(not np.isfinite(t) or abs(gap(t)) < _CONFIRMED)
    return (ends[0], ends[1]), (sure[0], sure[1])


def _held(
    ll: Callable[[npt.NDArray], float],
    fisher: Callable[[npt.NDArray], tuple[npt.NDArray, npt.NDArray]],
    g: Any,
    t: float,
    start: npt.NDArray,
) -> tuple[npt.NDArray, float]:
    """The log-likelihood ``ll`` maximised with ``g(b) = t``, by sequential
    quadratic programming: each step solves the quadratic model of the
    Lagrangian (the Fisher information of the likelihood, and ``g``'s own
    Hessian times its multiplier) with ``g`` linearised, and a step that
    does not raise the merit ``ll - rho |g - t|`` is halved. ``g(b)``
    gives ``(value, gradient, Hessian)``."""
    b = np.asarray(start, dtype=float).copy()
    p = b.size
    nu = 0.0

    def merit(b_: npt.NDArray, rho: float) -> float:
        val = g(b_)[0]
        return ll(b_) - rho * abs(val - t)

    for _ in range(_MAX_ITER):
        score, info = fisher(b)
        val, G, Hg = g(b)
        if not (np.isfinite(val) and np.all(np.isfinite(G))):
            return b, -np.inf
        K = np.zeros((p + 1, p + 1))
        lagrangian = info + nu * Hg
        if not np.all(np.isfinite(lagrangian)):
            # (a hazard so small that it underflows)
            return b, -np.inf
        if np.any(np.linalg.eigvalsh(lagrangian) <= 0):
            lagrangian = info
        K[:p, :p] = lagrangian
        K[:p, p] = G
        K[p, :p] = G
        rhs = np.r_[score, t - val]
        try:
            sol = np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            sol = finite_lstsq(K, rhs, rcond=None)[0]
        step, mu = sol[:p], sol[p]
        nu = float(mu)
        size = float(step @ info @ step)
        if size < _STEP and abs(t - val) < 1e-12 * (1.0 + abs(t)):
            b = b + step
            break
        rho = 2.0 * abs(mu) + 1.0
        now = merit(b, rho)
        s = 1.0
        while s > 1e-12:
            trial = b + s * step
            if merit(trial, rho) >= now - 1e-13 * abs(now):
                break
            s *= 0.5
        else:
            break
        b = trial
    return b, ll(b)


# ---------------------------------------------------------------------------
# The fitter
# ---------------------------------------------------------------------------


def _check_options(link: str, baseline: str) -> None:
    if link not in LINKS:
        raise ValueError(
            f"link must be one of {LINKS}, got {link!r}: cloglog is "
            "the grouped proportional hazards model (its coefficients "
            "log hazard ratios), logit the proportional odds model."
        )
    if baseline not in BASELINES:
        raise ValueError(
            f"baseline must be one of {BASELINES}, got {baseline!r}: "
            "'free' gives each count its own hazard, 'constant' one "
            "hazard for every count (a geometric life), 'log' a "
            "hazard that moves as a power of the count."
        )


def _fitted(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
    link: str,
    baseline: str,
    names: list[str] | None,
    i: npt.NDArray | None = None,
) -> DiscreteTimeRegressionModel:
    """The model fitted to checked rows (``i`` the unit of each, for the
    rows of a ``fit_tvc``)."""
    if x.size == 0:
        raise ValueError("Every row has a count weight n of 0.")
    aliased = _aliased(Z, x, c, n, tl, baseline, names)
    kept = np.setdiff1d(np.arange(Z.shape[1]), aliased)
    design, bs, _ = _solve(x, c, n, tl, Z, link, baseline, kept, True, names)
    b = design.T() @ bs
    params = np.full(design.q + Z.shape[1], np.nan)
    params[: design.q] = b[: design.q]
    params[design.q + kept] = b[design.q :]
    model = DiscreteTimeRegressionModel(
        link, baseline, params, x, c, n, tl, Z, names, i
    )
    warn_state(model.maximum, "The discrete-time regression")
    return model


@refuses_fit_bayes(
    "DiscreteTimeRegression",
    (
        "no Bayesian target is written for it: its baseline can have a "
        "parameter for every period, a number that grows with the "
        "follow-up, which the Laplace engine has not been checked on"
    ),
    "Use WeibullPH.fit_bayes (or RoystonParmarPH.fit_bayes, a "
    "spline baseline) on the same lives as interval-censored times, "
    "each period's start and end as xl and xr: the continuous-time "
    "proportional hazards model that the complementary log-log link "
    "is in discrete time.",
)
class DiscreteTimeRegression_(DiscreteTVCFitMixin, ToldApart):
    r"""Discrete-time hazard regression: lives counted in whole units
    (landings, cycles, shots), with covariates on the hazard of failing on
    each count through a ``cloglog`` (the default: grouped proportional
    hazards), ``logit`` (proportional odds) or ``probit`` link, and a free
    (the default), constant or log-linear baseline. The fit is maximum
    likelihood on the person-period rows, R's ``glm(y ~ factor(period) +
    ., family = binomial(link))`` on the rows of ``discSurv::dataLong``;
    see :class:`DiscreteTimeRegressionModel` for what the fitted model
    gives, and every bound (``"wald"``, ``"lr"``, ``"bootstrap"`` and
    ``"bca"``).

    Without covariates a free baseline gives the Kaplan-Meier estimate,
    and a constant one :data:`surpyval.Geometric`'s fit; with the cloglog
    link and a constant baseline, ``exp(beta)`` is the ``hr=`` of a
    :data:`surpyval.Geometric`.

    Examples
    --------
    >>> from surpyval import DiscreteTimeRegression
    >>> x = [3, 5, 2, 8, 4, 6, 1, 7, 3, 9, 5, 2]
    >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
    >>> z = [1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1]
    >>> model = DiscreteTimeRegression.fit(x, z, c)
    >>> model.beta.round(4)
    array([2.6782])
    >>> model.sf(4, [[0], [1]]).round(4)
    array([0.8575, 0.1066])
    """

    name = "DiscreteTimeRegression"

    #: ``w`` is an argument of the fits only to be refused
    _refuses_weights = True
    #: ``tr`` too, where it is finite
    _refuses_right_truncation = True

    def __repr__(self) -> str:
        return (
            "DiscreteTimeRegression: lives in whole counts with covariates "
            "on the hazard per count"
        )

    @refuses_other_letters()
    @dataframe_covariates
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        tr: npt.ArrayLike | None = None,
        w: Any = None,
    ) -> DiscreteTimeRegressionModel:
        """Fit the hazard per count to lives counted in whole units.

        Parameters
        ----------
        x : array like
            Each life's count: the count it failed on (``c = 0``), or the
            last count it survived (``c = 1``). Whole numbers; a failure
            on count 1 or later. Or a :class:`~surpyval.SurpyvalData`
            holding the lives (and then ``Z``, ``c``, ``n`` and ``tl`` are
            left out); covariates that change over time (``from_items``)
            are fitted by :meth:`fit_tvc`.
        Z : array like or DataFrame, optional
            The covariates, one row per life (a 1-D array for one
            covariate). A DataFrame's column names name the coefficients.
            None fits the baseline alone.
        c : array like, optional
            0 for a failure (the default) and 1 for a right-censored life.
            Left and interval censoring are refused, naming what takes
            them.
        n : array like, optional
            The number of lives in each row, whole numbers, 1 by
            default. A count of 0 is a row seen no times, which carries
            no life.
        tl : array like, optional
            Delayed entry: the counts each life had already survived when
            it came under observation (0 by default).
        link : str, optional
            ``"cloglog"`` (the default), ``"logit"`` or ``"probit"``.
        baseline : str, optional
            ``"free"`` (the default: one value per count with a failure),
            ``"constant"`` (a geometric life) or ``"log"`` (``alpha +
            gamma log k``).
        tr : array like, optional
            Right truncation: refused unless infinite.
        w : array like, optional
            Weights: refused (not built), naming the models that take
            them; identical units are counts, ``n``.

        Returns
        -------
        DiscreteTimeRegressionModel

        Raises
        ------
        NoFiniteMaximumError
            (A ``ValueError``.) When it is proven that the likelihood has no
            finite maximum (no failures, or covariates that separate the
            units that failed from those that survived), naming the
            covariates and what to use instead.

        Notes
        -----
        A row with a missing covariate (``nan``) is left out, with one
        warning giving the count; a missing count, censoring flag, weight
        or entry raises. A covariate column the data do not determine is
        aliased: ``nan`` in ``params``, with one warning.

        Examples
        --------
        >>> from surpyval import DiscreteTimeRegression
        >>> model = DiscreteTimeRegression.fit(
        ...     [3, 5, 2, 8, 4, 6, 1, 7], [1, 0, 1, 0, 1, 0, 1, 0],
        ...     [0, 0, 0, 1, 0, 0, 0, 1], link="logit",
        ...     baseline="constant")
        >>> model.params.round(4)
        array([-2.4849,  2.0794])
        """
        if w is not None:
            from surpyval.utils.weights import refuse_unsupported_weights

            raise refuse_unsupported_weights(self)
        _check_options(link, baseline)
        x_, c_, n_, tl_ = _as_rows(x, c, n, tl, tr)
        Zarr, names = _covariates(Z, x_.size)
        names = names or fit_columns()
        if Zarr.shape[1]:
            from surpyval.utils.covariates import finite_covariate_mask

            keep = finite_covariate_mask(Zarr)
            x_, c_, n_, tl_, Zarr = (
                x_[keep],
                c_[keep],
                n_[keep],
                tl_[keep],
                Zarr[keep],
            )
        use = n_ > 0
        x_, c_, n_, tl_, Zarr = x_[use], c_[use], n_[use], tl_[use], Zarr[use]
        return _fitted(x_, c_, n_, tl_, Zarr, link, baseline, names)

    @refuses_other_letters()
    @dataframe_covariates
    def fit_tvc(
        self,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        c: npt.ArrayLike,
        Z: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        w: Any = None,
    ) -> DiscreteTimeRegressionModel:
        r"""Fit covariates that change over the counts, in start-stop
        rows: row ``(xl, xr]`` of unit ``i`` gives the covariates of its
        counts ``xl + 1, ..., xr``, and only the row that ends at the
        unit's failure has ``c = 0``. The likelihood is that of
        :meth:`fit`, each count at risk with the covariates in force on
        it, so a unit whose covariates do not change gives the same fit
        however its counts are split into rows.

        **Which row a count takes.** The one with ``xl < k <= xr``: a
        covariate that changes at count 4 has its old value on count 4
        and its new one from count 5, as in every ``fit_tvc`` of the
        package. A covariate whose new value acted *on* count 4 changes at
        3. A change between two counts (4.5) acts from the next one (5).

        Parameters
        ----------
        i : array like
            The unit of each row, in any order.
        xl, xr : array like
            The counts the row covers, ``(xl, xr]``: ``xl`` the counts the
            unit had survived when the row starts (0 for its first count),
            ``xr`` the last count of the row. A unit's rows must not
            overlap; a gap is a time it was not watched, which adds
            nothing to the likelihood, and a first ``xl`` above 0 is a
            late entry.
        c : array like
            0 on the row that ends at the unit's failure (its last), 1 on
            every other.
        Z : array like or DataFrame
            The covariates on each row (a 1-D array for one covariate).
            A missing value is refused: leaving the row out would cut the
            unit's history short.
        n : array like, optional
            The number of units that share the history, the same on each
            of a unit's rows; 1 by default.
        link, baseline
            As for :meth:`fit`.
        w : array like, optional
            Weights: refused (not built), as by :meth:`fit`.

        Returns
        -------
        DiscreteTimeRegressionModel
            The fitted model, with ``is_tvc`` set. ``sf_tvc``, ``Hf_tvc``
            and ``cb_tvc`` predict along a path of covariates, and ``sf``
            and the rest at covariates that do not change. The bootstrap
            draws units with all their rows, not rows.

        Examples
        --------
        Units 0 and 2 move to ``Z = 1`` part of the way through:

        >>> from surpyval import DiscreteTimeRegression
        >>> i  = [0, 0, 1, 2, 2, 3, 4, 5]
        >>> xl = [0, 2, 0, 0, 1, 0, 0, 0]
        >>> xr = [2, 5, 3, 1, 4, 6, 2, 5]
        >>> c  = [1, 0, 0, 1, 0, 1, 0, 1]
        >>> Z  = [0, 1, 0, 0, 1, 0, 1, 1]
        >>> model = DiscreteTimeRegression.fit_tvc(
        ...     i, xl, xr, c, Z, baseline="constant")
        >>> model.params.round(4)
        array([-2.4417,  1.1037])
        >>> model.sf_tvc([2, 5], [[0], [1]], xl=[0, 2]).round(4)
        array([0.8403, 0.3825])
        """
        self._no_weights(w, "fit_tvc")
        _check_options(link, baseline)
        x_, c_, n_, tl_, Z_, ident = unit_rows(i, xl, xr, c, Z, n)
        return _fitted(
            x_, c_, n_, tl_, Z_, link, baseline, fit_columns(), ident
        )

    @refuses_other_letters()
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str = "x",
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        tl_col: str | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        tr_col: str | None = None,
        w_col: str | None = None,
    ) -> DiscreteTimeRegressionModel:
        """Fit from a DataFrame (pandas, or a Polars or Arrow table): the
        count, censoring, weight, entry (and right truncation, refused)
        columns by name, and the covariates by ``Z_cols`` or a
        ``formula`` (none for the baseline alone), as :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import DiscreteTimeRegression
        >>> df = pd.DataFrame({"landings": [3, 5, 2, 8, 4, 6, 1, 7],
        ...                    "c": [0, 0, 0, 1, 0, 0, 0, 1],
        ...                    "heavy": [1, 0, 1, 0, 1, 0, 1, 0]})
        >>> model = DiscreteTimeRegression.fit_from_df(
        ...     df, x_col="landings", c_col="c", Z_cols="heavy",
        ...     baseline="constant")
        >>> model.parameter_names
        ['alpha', 'heavy']
        """
        from surpyval.univariate.regression.regression_data import (
            FrameDesign,
        )
        from surpyval.utils.dataframe import check_columns, require_frame

        if w_col is not None:
            from surpyval.utils.weights import refuse_unsupported_weights

            raise refuse_unsupported_weights(self, "fit", "w_col")
        df = require_frame(df)
        check_columns(
            df,
            x_col=x_col,
            c_col=c_col,
            n_col=n_col,
            tl_col=tl_col,
            tr_col=tr_col,
        )
        if Z_cols is None and formula is None:
            frame = None
            rows = df
            Z = None
        else:
            frame = FrameDesign(df, Z_cols, formula)
            rows = frame.rows
            Z = frame.Z

        def column(col: str | None) -> Any:
            return None if col is None else rows[col].values

        def fit() -> DiscreteTimeRegressionModel:
            Zarg = None
            if Z is not None:
                import pandas as pd

                assert frame is not None
                Zarg = pd.DataFrame(
                    np.asarray(Z, dtype=float), columns=frame.feature_names
                )
            return self.fit(
                rows[x_col].values,
                Zarg,
                column(c_col),
                column(n_col),
                column(tl_col),
                link=link,
                baseline=baseline,
                tr=column(tr_col),
            )

        if frame is None:
            return fit()
        return frame.fit(fit)


#: The discrete-time hazard regression fitter.
DiscreteTimeRegression = DiscreteTimeRegression_()
