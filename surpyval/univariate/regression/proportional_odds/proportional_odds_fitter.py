from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd.tracer import isbox

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    unboxed,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import penalty_argument
from surpyval.utils.distribution_argument import require_distribution
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit

from .._closed_form_qf import closed_form_times
from .._count_life import before, is_discrete
from .._fit_skeleton import (
    LogLinearPhi,
    draws_by_row,
    split_log_linear,
)
from .._log_age import in_range
from .._regression_fitter import LogLinearRegressionFitter
from ..kinds import PROPORTIONAL_ODDS
from ..parametric_regression_model import ParametricRegressionModel
from ..tvc_fit import TVCFitMixin

_TINY = float(np.finfo(float).tiny)
#: Out of this range the odds multiplier is taken by its log. A baseline's
#: ``F_0`` or ``S_0`` is lost where its log is below -709.8, and a multiplier
#: of the same size beside it is an ordinary double: their sum has then lost
#: half of itself, up to 1.4 of a row's log density. Far inside the doubles,
#: so that neither the squares nor the products of the formulas do, nor those
#: of the second slopes: from 1e-100 a standard error was still 0.71 of the
#: right one.
_ORDINARY = (1e-50, 1e50)
#: Below this a value of the baseline's is taken by its own log: its square,
#: in the second derivatives of its log, underflows long before it does
#: (as ``SMALL_BASELINE`` of the proportional hazards)
_SMALL_BASELINE = 1e-50


def _log_far_out(
    value: Boxable, log_of: Callable, x: Numeric, dist_params: tuple
) -> Boxable:
    """The log of ``value``, a function of the baseline at the times ``x``:
    ``log_of(x, *dist_params)`` where it is very small, or 0 (a normal's
    density past 38 standard deviations is one of a few denormal numbers,
    and its log was ``-inf`` from 39 on: a NormalPO whose location ran off
    was given a likelihood 1.1 too high). Where that is ``-inf`` too the
    value is 0 itself."""
    small = unboxed(value) < _SMALL_BASELINE
    if not small.any():
        return np.log(value)
    # (each form only at times where it is used, and at one of those
    # elsewhere: autograd takes the slope of both)
    logs = log_of(np.where(small, x, unboxed(x)[small][0]), *dist_params)
    small = small & onp.isfinite(unboxed(logs))
    with np.errstate(divide="ignore"):
        rest = np.log(np.where(small, 1.0, value))
    return np.where(small, logs, rest)


def _log_denominator(
    F0: Boxable,
    phi: Boxable,
    S0: Boxable,
    log_F0: Callable,
    log_phi: Boxable,
    x: Numeric,
    dist_params: tuple,
) -> Boxable:
    """``log(F_0 + phi S_0)`` at the times ``x``, ``log_F0(x,
    *dist_params)`` being the baseline's own ``log F_0``. Below the smallest
    normal float the sum has few digits left, or is 0: there it is taken
    from the two logs (and ``S_0`` is 1)."""
    total = F0 + phi * S0
    lost = unboxed(total) < onp.finfo(float).tiny
    if not lost.any():
        return np.log(total)
    rest = np.log(np.where(lost, 1.0, total))
    # (the baseline's log at times where it is used alone, and not where
    # F_0 is 0 itself)
    logs = log_F0(np.where(lost, x, unboxed(x)[lost][0]), *dist_params)
    both = lost & onp.isfinite(unboxed(logs))
    out = np.where(lost, log_phi, rest)
    if not both.any():
        return out
    at = np.where(both, x, unboxed(x)[both][0])
    logs = np.where(both, log_F0(at, *dist_params), 0.0)
    return np.where(
        both, np.logaddexp(logs, np.where(both, log_phi, 0.0)), out
    )


class ProportionalOddsFitter(TVCFitMixin, LogLinearRegressionFitter):
    """
    Proportional Odds model fitter using :math:`\\phi = e^{\\beta' Z}` as
    the multiplier of the survival odds :math:`O(x) = S(x) / F(x)`:

    .. math::
        O(x \\mid Z) = \\phi\\, O_0(x), \\qquad
        S(x \\mid Z) = \\frac{\\phi S_0(x)}{F_0(x) + \\phi S_0(x)}, \\qquad
        h(x \\mid Z) = \\frac{h_0(x)}{F_0(x) + \\phi S_0(x)}.

    A positive beta coefficient means higher covariate values increase the
    survival odds (protective effect -- longer life). This is the opposite
    sign to the PH and AFT fitters, where a positive coefficient shortens
    life; negate the coefficients to compare them.

    The hazard depends only on the time and the current covariate, so a
    fitted model is evaluated exactly along a step covariate path by
    ``sf_tvc`` / ``Hf_tvc`` (a sum of per-segment cumulative-hazard
    increments), and ``fit_tvc`` (with the timeline and DataFrame variants)
    fits start-stop time-varying-covariate data exactly by splitting each
    subject into one delayed-entry row per constant-covariate interval, as
    for the proportional and additive hazards fitters.

    On a discrete baseline (``PO(DiscreteWeibull)``) the survival is the
    same, :math:`h_0(k)` and :math:`h(k \\mid Z)` are probabilities of
    failing at :math:`k` given survival to it, and each failure is fitted
    by its probability :math:`S(k - 1 \\mid Z) - S(k \\mid Z)`.

    Use the pre-built instances (``LogisticPO``, ``WeibullPO``, ...) or the
    ``PO`` factory.
    """

    #: The ``repr`` (#614)
    fitter_kind = "proportional odds fitter"
    _penalised_kind = PROPORTIONAL_ODDS
    name_suffix = "PO"
    _baseline_functions = ("Hf", "hf", "sf", "ff", "df", "log_sf")
    _takes_discrete_baseline = True

    def __init__(self, distribution: Any) -> None:
        self._take_distribution(distribution)

    def _phi(self, Z: Numeric, *phi_params: Boxable) -> Boxable:
        return LogLinearPhi.phi(Z, *phi_params)

    def _ages_in_range(
        self, x: npt.NDArray, Z: npt.NDArray, *params: float
    ) -> npt.NDArray:
        """``RegressionFitter._ages_in_range``, and whether ``phi`` and
        ``F_0``, whose ratio the odds are, have their digits."""
        ages, dist_params, phi = split_log_linear(self, x, Z, params)
        factors = [phi, self.ff_dist(ages, *dist_params)]
        return in_range(self.dist.name, ages, factors, dist_params)

    def _by_rows(
        self, name: str, x: Numeric, Z: Numeric, params: tuple
    ) -> Boxable:
        """The function ``name`` (``sf``, ``ff``, ``hf``, ``df``, ``Hf``, and
        the logs of the first two and of the density): by its formula
        (``_plain_<name>``) at the rows whose ``phi`` is well inside the range
        of a double (``_ORDINARY``), as if they were alone, and from the logs
        (:meth:`_by_logs`) at the others, where the formula is 0 / 0 or
        ``inf`` times 0 though the baseline can make up for ``phi``
        (covariates measured far from 0).

        The likelihood is made of these too. It was ``nan`` at an infinite
        ``phi`` well inside a region, and a search for a bound stopped there
        (#2532)."""
        plain = getattr(self, f"_plain_{name}")
        ages: Any = np.atleast_1d(
            x if isbox(x) else np.asarray(x, dtype=float)
        )
        rows: Any = np.atleast_2d(np.asarray(Z, dtype=float))
        size = unboxed(self._phi(rows, *params[self.k_dist :]))
        far = (size < _ORDINARY[0]) | (size > _ORDINARY[1])
        if not far.any():
            return plain(ages, rows, *params)
        with np.errstate(all="ignore"):
            if far.all():
                return self._by_logs(name, ages, rows, params)
            ages = np.broadcast_to(ages, far.shape)
            others = self._by_logs(name, ages[far], rows[far], params)
        own = plain(ages[~far], rows[~far], *params)
        back = onp.argsort(
            onp.append(onp.flatnonzero(~far), onp.flatnonzero(far))
        )
        return np.concatenate([own, others])[back]

    def _by_logs(
        self, name: str, x: Numeric, Z: Numeric, params: tuple
    ) -> Boxable:
        """The function ``name`` from the logs of ``F_0``, ``phi S_0`` and
        their sum ``D``."""
        x, dist_params, log_S0, log_odds = self._log_odds_far(x, Z, params)
        log_F0 = self.dist.log_ff(x, *dist_params)
        log_D = np.logaddexp(log_F0, log_odds)
        if name == "log_sf":
            return -np.logaddexp(0.0, log_F0 - log_odds)
        if name == "log_ff":
            return -np.logaddexp(0.0, log_odds - log_F0)
        if name == "log_df":
            line = np.dot(Z, np.array(params[self.k_dist :]))
            if not is_discrete(self.dist):
                return self.dist.log_df(x, *dist_params) + line - 2.0 * log_D
            at, started = before(self.dist, x)
            S_before, F_before = (
                np.where(started, log(at, *dist_params), 0.0)
                for log in (self.log_sf_dist, self.dist.log_ff)
            )
            log_before = np.where(
                started, np.logaddexp(F_before, line + S_before), line
            )
            mass = self.dist.log_df(x, *dist_params)
            return line + mass - log_before - log_D
        if name == "sf":
            return np.exp(log_odds - log_D)
        if name == "ff":
            return np.exp(log_F0 - log_D)
        if name == "Hf":
            return np.logaddexp(0.0, log_F0 - log_odds)
        # The hazard of the baseline is its own, which has its digits at late
        # ages (the logs of f_0 and S_0 lose them, and are both -inf in the
        # end), and from those two where it is very small
        h0 = self.hf_dist(x, *dist_params)
        if is_discrete(self.dist):
            return h0 * np.exp(-log_D)

        def difference(x: Numeric, *p: Boxable) -> Boxable:
            return self.dist.log_df(x, *p) - self.log_sf_dist(x, *p)

        log_h0 = _log_far_out(h0, difference, x, dist_params)
        if name == "hf":
            return np.exp(log_h0 - log_D)
        # (f_0 is h_0 S_0, but where S_0 is 0: at and past the end of the
        # support, or so far out that no log of it is a float)
        ended = unboxed(log_S0) == -onp.inf
        log_f = np.where(ended, 0.0, log_h0) + np.where(ended, 0.0, log_odds)
        if ended.any():
            line = np.dot(Z, np.array(params[self.k_dist :]))
            last = self.dist.log_df(x, *dist_params) + line
            log_f = np.where(ended, last, log_f)
        return np.exp(log_f - 2.0 * log_D)

    def sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Survival function :math:`\\phi S_0 / (F_0 + \\phi S_0)` at ``x`` for
        covariates ``Z``; ``params`` are the distribution parameters
        followed by the covariate coefficients.
        """
        return self._by_rows("sf", x, Z, params)

    def _plain_sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        S0 = self.sf_dist(x, *dist_params)
        F0 = self.ff_dist(x, *dist_params)
        return phi * S0 / (F0 + phi * S0)

    def ff(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Failure (CDF) function :math:`F_0 / (F_0 + \\phi S_0)` at ``x`` for
        covariates ``Z``; ``params`` as for :meth:`sf`.
        """
        return self._by_rows("ff", x, Z, params)

    def _plain_ff(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        S0 = self.sf_dist(x, *dist_params)
        F0 = self.ff_dist(x, *dist_params)
        return F0 / (F0 + phi * S0)

    def hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Hazard rate :math:`h_0 / (F_0 + \\phi S_0)` at ``x`` for covariates
        ``Z``; ``params`` as for :meth:`sf`.
        """
        return self._by_rows("hf", x, Z, params)

    def _plain_hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        h0 = self.hf_dist(x, *dist_params)
        S0 = self.sf_dist(x, *dist_params)
        F0 = self.ff_dist(x, *dist_params)
        return h0 / (F0 + phi * S0)

    def Hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Cumulative hazard :math:`-\\ln S(x \\mid Z)` at ``x`` for covariates
        ``Z``; ``params`` as for :meth:`sf`.

        Evaluated as :math:`\\ln(1 + F_0 / (\\phi S_0))`, which keeps full
        relative precision where the cumulative hazard is small (#528), and
        where :math:`\\phi S_0` is below the normal range as
        :math:`H_0(x) - \\ln\\phi + \\ln(1 + (\\phi - 1) S_0)`, which stays
        finite there (``-log(sf)`` is ``inf``, and a difference of two such
        values along a time-varying path would be ``nan``).
        """
        return self._by_rows("Hf", x, Z, params)

    def _plain_Hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return -self.log_sf(x, Z, *params)

    def df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Density :math:`\\phi f_0 / (F_0 + \\phi S_0)^2` at ``x`` for
        covariates ``Z``; ``params`` as for :meth:`sf`. On a discrete
        baseline the probability of failing at the count ``x``,
        :math:`S(x - 1 \\mid Z) - S(x \\mid Z)`.
        """
        if is_discrete(self.dist):
            return self._plain_df(x, Z, *params)
        return self._by_rows("df", x, Z, params)

    def _plain_df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        if is_discrete(self.dist):
            return np.exp(self.log_df(x, Z, *params))
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        f0 = self.df_dist(x, *dist_params)
        S0 = self.sf_dist(x, *dist_params)
        F0 = self.ff_dist(x, *dist_params)
        denom = F0 + phi * S0
        return phi * f0 / (denom * denom)

    def log_sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Log of the survival function, :math:`-H(x \\mid Z)`; see :meth:`Hf`.
        """
        return self._by_rows("log_sf", x, Z, params)

    def _plain_log_sf(
        self, x: Numeric, Z: Numeric, *params: Boxable
    ) -> Boxable:
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        log_phi = np.log(phi)
        # S = phi S0 / (F0 + phi S0) = 1 / (1 + F0 / (phi S0)), so
        # log S = -log(1 + e^r) with r = log F0 - log phi - log S0, the log
        # of the baseline's odds over phi: ``logaddexp`` keeps full
        # relative precision where H is small (the old log(phi) + log(S0)
        # - log(F0 + phi S0) cancelled to about 1e-16 absolute: 20 % wrong
        # at H = 4e-16, #528) and stays finite where phi S0 is below the
        # normal range, where log S is log phi + log S0 - log F0. Each log
        # from the baseline's own log_ff and log_sf. The ratio F0 / (phi
        # S0) it replaced had a second derivative of 1 / (phi S0)^3, which
        # overflowed where phi S0 was 1e-115 (a WeibullPO whose alpha ran
        # off to 6e43, towards the log-logistic PO): its Hessian was not
        # finite, and the no-maximum check had nothing to read (#634).
        # (A missing query value, nan, is nan quietly, as it was)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (
                self.dist.log_ff(x, *dist_params)
                - log_phi
                - self.log_sf_dist(x, *dist_params)
            )
            return -np.logaddexp(0.0, r)

    def log_ff(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """Log of the failure function, with ``log F_0`` the baseline's own
        where ``F_0`` is below the normal range (``_log_far_out``)."""
        return self._by_rows("log_ff", x, Z, params)

    def _plain_log_ff(
        self, x: Numeric, Z: Numeric, *params: Boxable
    ) -> Boxable:
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        log_phi = np.log(phi)
        S0 = self.sf_dist(x, *dist_params)
        F0 = self.ff_dist(x, *dist_params)
        log_ff = self.dist.log_ff
        log_F0 = _log_far_out(F0, log_ff, x, dist_params)
        return log_F0 - _log_denominator(
            F0, phi, S0, log_ff, log_phi, x, dist_params
        )

    def _phi_at(self, Z: Numeric, *phi_params: Boxable) -> Boxable:
        """The odds multiplier at the rows ``Z``."""
        return self._phi(Z, *phi_params)

    @staticmethod
    def _baseline_target(h: npt.NDArray, phi: npt.NDArray) -> npt.NDArray:
        """The baseline cumulative hazard at the time where the model's,
        with the multiplier ``phi``, is ``h``."""
        return np.logaddexp(0.0, np.log(phi) + h + np.log(-np.expm1(-h)))

    def _log_mass(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """The log of ``S(x - 1 | Z) - S(x | Z)`` on a discrete baseline.
        With ``D = F0 + phi S0`` the difference is ``phi (S0(x - 1) F0(x)
        - S0(x) F0(x - 1)) / (D(x - 1) D(x))``, whose bracket is the
        baseline's own mass at ``x``."""
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        log_phi = np.log(phi)
        at, started = before(self.dist, x)

        def log_D(t: Numeric) -> Boxable:
            S0 = self.sf_dist(t, *dist_params)
            F0 = self.ff_dist(t, *dist_params)
            return _log_denominator(
                F0, phi, S0, self.dist.log_ff, log_phi, t, dist_params
            )

        log_before = np.where(started, log_D(at), log_phi)
        return (
            log_phi + self.dist.log_df(x, *dist_params) - log_before - log_D(x)
        )

    def _log_odds_far(
        self, x: Numeric, Z: Numeric, params: tuple
    ) -> "tuple[Numeric, tuple, Boxable, Boxable]":
        """``(x, dist_params, log S_0, log(phi S_0))``, the log of ``phi``
        being the linear predictor, which no size of it overflows."""
        # (a slope in the ages passes: ``_since_entry`` takes one)
        x = np.atleast_1d(x)
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        dist_params = params[: self.k_dist]
        log_S0 = self.log_sf_dist(x, *dist_params)
        line = np.dot(Z, np.array(params[self.k_dist :]))
        return x, dist_params, log_S0, line + log_S0

    def _log_ff_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """``log F`` where ``F`` is below the smallest numbers: there it is
        ``F_0 / (phi S_0)``, with the baseline's own ``log F_0``
        (``_likelihood.log_window``)."""
        x, dist_params, _, log_odds = self._log_odds_far(x, Z, params)
        return self.dist.log_ff(x, *dist_params) - log_odds

    def _log_df_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """The log density there, ``f_0 / (phi S_0^2)``."""
        x, dist_params, log_S0, log_odds = self._log_odds_far(x, Z, params)
        return self.dist.log_df(x, *dist_params) - log_S0 - log_odds

    def log_df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """Log of the density, with ``log f_0`` and ``log S_0`` the
        baseline's own where they are below the normal range
        (``_log_far_out``); of the chance of the count ``x`` with a
        discrete baseline."""
        return self._by_rows("log_df", x, Z, params)

    def _plain_log_df(
        self, x: Numeric, Z: Numeric, *params: Boxable
    ) -> Boxable:
        if is_discrete(self.dist):
            return self._log_mass(x, Z, *params)
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        log_phi = np.log(phi)
        f0 = self.df_dist(x, *dist_params)
        S0 = self.sf_dist(x, *dist_params)
        F0 = self.ff_dist(x, *dist_params)
        log_f0 = _log_far_out(f0, self.dist.log_df, x, dist_params)
        log_denom = _log_denominator(
            F0, phi, S0, self.dist.log_ff, log_phi, x, dist_params
        )
        far = unboxed(S0) < _SMALL_BASELINE
        if far.any():
            # (F_0 is 1 there, and a very large phi can make up for S_0)
            log_S0 = _log_far_out(S0, self.log_sf_dist, x, dist_params)
            with np.errstate(divide="ignore"):
                odds = np.where(far, log_phi + log_S0, 0.0)
            log_denom = np.where(far, np.logaddexp(0.0, odds), log_denom)
        return log_phi + log_f0 - 2.0 * log_denom

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        *params: float,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` samples for each covariate row of ``Z``.

        The odds of surviving are ``phi`` times the baseline's, so a draw
        ``U`` of the survival is reached where the baseline's survival is
        ``S0 = U / (U + phi (1 - U))``, at the baseline cumulative hazard
        ``log(1 + phi (1 - U) / U)``, which the baseline inverts. Returns
        the draws and a 2-D array of the covariate row each was drawn at,
        row by row, as the proportional hazards ``random``.
        ``random_state`` seeds the draw: ``None`` (the default) draws from
        numpy's global generator, so ``np.random.seed`` reproduces it; an
        int or a ``numpy.random.Generator`` gives a stream of its own.

        Examples
        --------
        With ``Z = 1`` and ``beta = 0.5`` the odds of surviving to the
        baseline's median are ``e^0.5`` to 1, so ``sf`` there is
        ``e^0.5 / (1 + e^0.5)``, about 0.622, and so is the share of the
        draws beyond it:

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPO
        >>> x, Z = WeibullPO.random(20000, [[1.0]], 10.0, 2.0, 0.5,
        ...                         random_state=1)
        >>> float(np.mean(x > Weibull.qf(0.5, 10.0, 2.0)).round(3))
        0.625
        """
        dist_params = np.array(params[: self.k_dist], dtype=float)
        coefs = params[self.k_dist :]

        def invert(U: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
            phi = self._phi(row, *coefs)
            with np.errstate(over="ignore", divide="ignore"):
                h0 = np.log1p(phi * (1.0 - U) / U)
            if not _TINY <= float(phi) < np.inf:
                # (the odds from their logs, as the quantiles have them)
                rows = np.tile(row, (len(U), 1))
                known = np.array(params, dtype=float)
                times = closed_form_times(self, known, rows, -np.log(U))
                if times is not None and np.all(np.isfinite(times)):
                    return times
            return self._invert_cumulative_hazard(h0, dist_params)

        return draws_by_row(size, Z, random_state, invert)

    @penalty_argument("_fit_penalised", groups=True)
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
    ) -> ParametricRegressionModel:
        """
        Fit the proportional odds model by maximum likelihood.

        Parameters
        ----------

        x : array_like
            The observed event times.
        Z : array_like
            The covariate matrix, one row per observation (a 1-D array is
            read as a single covariate). Rows with a missing or infinite
            covariate are dropped, with a warning.
        c : array_like, optional
            The censoring indicators (0 observed, 1 right, -1 left, 2
            interval). Defaults to all observed.
        n : array_like, optional
            The count of observations at each time. Defaults to 1.
        t : array_like, optional
            Truncation bounds: an (N, 2) array of the left and right
            truncation times of each observation.
        tl, tr : array_like or float, optional
            The left / right truncation times of each observation (or one
            for every observation), the columns of ``t``, which they
            replace (#662).
        init : array_like, optional
            Initial parameter values: the distribution parameters followed
            by the covariate coefficients.
        fixed : dict, optional
            Parameters to hold fixed, by name (a distribution parameter
            such as ``"beta"``, or a coefficient: its covariate's column
            name, else ``"coef_0"``, ...).
        center : bool, optional
            ``False`` (the default) reports the baseline at ``Z = 0``.
            ``True`` reports the baseline at the covariate means (stored as
            ``model.center``) instead: the fit runs on ``Z - center``, and
            ``init`` and ``fixed`` are read there too. Use it for
            covariates far from 0 (a year, a date), where the baseline at
            ``Z = 0`` cannot be represented or fitted, which the default
            fit refuses with a ``ValueError`` saying so, or, for a baseline
            that has another form at the means (that of a WeibullPO), says
            in a warning.

        w : array_like or float, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``). The fit maximises the weighted
            (pseudo) likelihood and ``covariance()``, behind every Wald
            bound, is the robust (sandwich) covariance, as R's
            ``survreg(..., weights = w, robust = TRUE)``; the
            likelihood-ratio bounds and the information criteria refuse,
            and the bootstrap bounds resample the units with their
            weights (see :doc:`/Weighted Data`).

        Returns
        -------

        ParametricRegressionModel
            The fitted model.

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Logistic, LogisticPO
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Logistic.random(100, 10, 2) + 2.0 * Z[:, 0]
        >>> model = LogisticPO.fit(x, Z)
        >>> model.params.round(3)
        array([9.708, 2.337, 0.918])
        """
        return self._fit(x, Z, c, n, t, init, fixed, center, tl, tr, w)


def PO(distribution: Any) -> ProportionalOddsFitter:
    """
    Create a Proportional Odds fitter for the given distribution.

    Uses exp(beta'Z) as the odds multiplier — the standard parameterisation
    for proportional odds survival models.

    Parameters
    ----------
    distribution : ParametricFitter
        A surpyval parametric distribution (e.g. ``Logistic``,
        ``LogLogistic``).

    Returns
    -------
    ProportionalOddsFitter
        A configured fitter with a ``.fit(x, Z, ...)`` method.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Logistic
    >>> from surpyval import PO
    >>> np.random.seed(1)
    >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
    >>> x = Logistic.random(100, 10, 2) + 2.0 * Z[:, 0]
    >>> model = PO(Logistic).fit(x, Z=Z)
    >>> model.params.round(3)
    array([9.708, 2.337, 0.918])
    """
    require_distribution(distribution, "PO", "PO({})")
    return ProportionalOddsFitter(distribution)
