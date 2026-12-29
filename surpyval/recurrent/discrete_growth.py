"""Reliability growth of one-shot items: success/fail data by stage.

A one-shot item (a missile, an airbag, an engine start, a medical device
that must work first time) either succeeds or fails on each trial. A
development programme tests it in stages (or configurations), fixing what
failed between them, and the chance of success should rise from stage to
stage. These models fit that rise to the successes and trials of each
stage, and project the next stage:

- :class:`CrowAMSAADiscrete`, the AMSAA discrete tracking model
  (MIL-HDBK-189C section 6.2.4): the expected number of failures in the
  first ``T`` trials is :math:`\\lambda T^\\beta`, Duane's learning curve
  counted in trials, so configuration ``i``, trials
  :math:`(T_{i-1}, T_i]`, fails with chance
  :math:`f_i = \\lambda (T_i^\\beta - T_{i-1}^\\beta) / N_i`;
- :class:`LloydLipow`, :math:`R_k = R_\\infty - \\alpha / k` at stage ``k``
  (Lloyd and Lipow 1962);
- :class:`GompertzGrowth`, :math:`R(T) = a b^{c^T}`, and
  :class:`ModifiedGompertzGrowth`, :math:`R(T) = d + a b^{c^T}`, S-shaped
  growth (Virene 1968).

Each is fitted by maximum likelihood, the successes of each stage
binomial with that stage's reliability (``method="mle"``), or, as is
traditional for Lloyd-Lipow and Gompertz, by least squares on the observed
reliabilities (``method="least_squares"``: the only fit for data given as
reliabilities alone). Bounds on a reliability are Wald bounds on its
logit (from the observed information, or for least squares from the
residual variance), for maximum likelihood fits likelihood-ratio bounds
(the reliability profiled), and, for data given as failures and trials,
parametric bootstrap bounds (percentile, seeded by ``random_state``).
``param_cb`` and ``next_reliability_cb`` take the same three methods.
A fitted model saves and restores with ``to_dict`` / ``from_dict`` (and
``surpyval.from_dict``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from autograd import grad, hessian, jacobian
from autograd.tracer import isbox
from scipy import optimize, stats
from scipy.special import xlog1py, xlogy

import surpyval.utils.boxed_numpy as anp
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.serialisation import (
    ARRAY,
    FLOATS,
    Codec,
    Field,
    Maximum,
    SerialisableMixin,
    declared_to_dict,
)
from surpyval.univariate.parametric.fitters import (
    preconditioned_bfgs,
    verified_maximum,
)
from surpyval.utils.maximum_proof import concave_state
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    reached,
    warn_unverified,
)
from surpyval.utils.surpyval_data import refuses_surpyval_data_with
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_past_tested,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

from ._stage_proof import prove_configurations, prove_line

#: What a growth model's fit says when given a SurpyvalData.
_COUNTS_NOT_ROWS = (
    "A discrete growth model takes success/fail counts by stage, which "
    "have no rows in a SurpyvalData: pass failures= and trials= (and "
    "stage=) as arrays, one value a stage, or reliability= alone."
)

__all__ = [
    "CrowAMSAADiscrete",
    "DiscreteGrowthModel",
    "GompertzGrowth",
    "LloydLipow",
    "ModifiedGompertzGrowth",
]

#: Why a growth programme has no case bootstrap (nor BCa, which is built
#: on it): the maintainer's D2 for one series (DECISIONS, 10 Dec 2026).
_ONE_SERIES = (
    "the stages of one growth programme are one series, and the case "
    "bootstrap resamples independent units, of which a single programme "
    "has none: its stages are one dependent sequence, each tested with the "
    "fixes of the stages before it (Efron and Tibshirani 1993, ch. 8; "
    "Davison and Hinkley 1997, section 8.2)"
)

#: Why a least squares fit has no likelihood-ratio bound.
_NO_LIKELIHOOD = (
    "it needs a likelihood, and this model was fitted by least squares. "
    "Refit with method='mle' (from failures and trials) for it"
)

#: Why a fit to reliabilities alone has no parametric bootstrap.
_NO_COUNTS = (
    "it draws new failures from each stage's trials, and this model was "
    "fitted to reliabilities alone. Fit the failures and trials for it"
)


class _Data:
    """The stages as arrays (the fits read them many times)."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.stage = frame["stage"].to_numpy(float)
        self.trials = frame["trials"].to_numpy(float)
        self.failures = frame["failures"].to_numpy(float)
        self.succ = self.trials - self.failures
        self.reliability = frame["reliability"].to_numpy(float)
        self.counts = bool(np.all(np.isfinite(self.trials)))

    def __len__(self) -> int:
        return len(self.stage)


def _np(value: Any) -> Any:
    """The numpy to work ``value`` out in: autograd's where it traces it,
    and numpy itself where not, which gives the same numbers with less ado
    (a search asks for tens of thousands)."""
    return anp if isbox(value) else np


def _expit(u: Any) -> Any:
    return 1.0 / (1.0 + _np(u).exp(-u))


def _logit(p: Any) -> Any:
    return np.log(p) - np.log1p(-p)


def _binomial_nll(r: Any, successes: Any, failures: Any) -> Any:
    """Minus the binomial log-likelihood (no constant) of reliabilities
    ``r``; ``inf`` where a reliability with outcomes against it is 0 or
    1."""
    xp = _np(r)
    inside = xp.all(r > 0) and xp.all(r < 1)
    if not inside:
        ok_low = xp.all((r > 0) | (successes == 0))
        ok_high = xp.all((r < 1) | (failures == 0))
        if not (ok_low and ok_high):
            return np.inf
        r = xp.clip(r, 1e-300, 1 - 1e-16)
    return -xp.sum(successes * xp.log(r) + failures * xp.log1p(-r))


_STAGE_COLUMNS = ("stage", "trials", "failures", "reliability")


def _stage_lists(frame: pd.DataFrame) -> dict:
    """The stages of a growth test, as a dictionary stores them."""
    return {key: [float(v) for v in frame[key]] for key in _STAGE_COLUMNS}


def _stage_frame(stages: dict) -> pd.DataFrame:
    """:func:`_stage_lists` read back."""
    return pd.DataFrame(
        {key: np.asarray(stages[key], dtype=float) for key in _STAGE_COLUMNS}
    )


@names_its_missing_bounds
class DiscreteGrowthModel(SerialisableMixin):
    """A fitted growth model of success/fail data by stage: returned by
    the ``fit`` of :class:`CrowAMSAADiscrete`, :class:`LloydLipow`,
    :class:`GompertzGrowth` and :class:`ModifiedGompertzGrowth`.

    Attributes
    ----------
    name : str
        The model.
    params : numpy.ndarray
        The fitted parameters, in the order of ``param_names``.
    param_names : tuple of str
    method : str
        ``"mle"`` or ``"least_squares"``.
    data : pandas.DataFrame
        One row per stage: ``stage``, ``trials`` and ``failures`` (``nan``
        for data given as reliabilities), and the observed
        ``reliability``.
    cov : numpy.ndarray
        The parameters' covariance: the inverse observed information for
        a maximum likelihood fit; the residual variance times
        :math:`(J^T J)^{-1}` for least squares.
    log_likelihood : float
        The binomial log-likelihood at the fit (``nan`` for data given as
        reliabilities).
    maximum : str
        Whether a maximum likelihood fit reached the maximum:
        ``"verified"`` where that is proven (a ``LloydLipow``, whose
        log-likelihood is concave), ``"not proven"`` where the fit passes
        the checks at the point it reports, and ``"unverified"`` where it
        does not, which it warns of. ``"not applicable"`` for least
        squares.
    maximum_gap : float or None
        Where it is ``"verified"``, the most that the log-likelihood can be
        short of its maximum (at most 0.000001).

    The model saves with :meth:`to_dict` (or ``to_json``) and comes back
    with :meth:`from_dict` or ``surpyval.from_dict``.

    Examples
    --------
    >>> from surpyval.recurrent import LloydLipow
    >>> model = LloydLipow.fit(
    ...     failures=[6, 5, 4, 3, 3, 2], trials=[10, 10, 10, 10, 10, 10]
    ... )
    >>> model.name, model.method, model.param_names
    ('Lloyd-Lipow', 'mle', ('R_inf', 'alpha'))
    >>> round(model.reliability(6), 3), round(model.log_likelihood, 3)
    (0.725, -37.988)
    >>> model.param_cb().round(3)
           value  lower  upper
    param
    R_inf  0.798  0.523  0.934
    alpha  0.437  0.169  1.130
    """

    def __init__(
        self,
        fitter: _GrowthFitter,
        params: np.ndarray,
        method: str,
        data: _Data,
        cov: np.ndarray,
        maximum: str = "not applicable",
        maximum_gap: float | None = None,
    ) -> None:
        self._fitter = fitter
        self.maximum = maximum
        self.maximum_gap = maximum_gap
        self.name = fitter.name
        self.param_names = fitter.param_names
        self.params = np.asarray(params, dtype=float)
        self.method = method
        self._d = data
        self.data = data.frame
        self.cov = cov
        if data.counts:
            r = self._fitter._stage_reliability(self.params, data)
            self.log_likelihood = -float(
                _binomial_nll(
                    r,
                    data.succ,
                    data.failures,
                )
            )
        else:
            self.log_likelihood = np.nan

    # -- point values ------------------------------------------------------

    def reliability(self, stage: npt.ArrayLike) -> Any:
        """The fitted reliability (chance of success on a trial) at
        ``stage``, the same scale as the stages given to ``fit``: for
        :class:`CrowAMSAADiscrete`, the configuration number (1, 2, ...)
        of a fitted configuration."""
        s = np.asarray(stage, dtype=float)
        value = np.asarray(self._fitter._r(self.params, s, self._d))
        return value.item() if value.ndim == 0 else value

    def next_reliability(self, trials: float | None = None) -> float:
        """The projected reliability of the next stage: the stage after
        the last one fitted (the last stage plus one); for
        :class:`CrowAMSAADiscrete`, a next configuration of ``trials``
        trials (by default as many as the last), :math:`1 - \\lambda
        ((T_K + N)^\\beta - T_K^\\beta) / N`."""
        return float(self._fitter._next(self.params, self._d, trials))

    @property
    def limit(self) -> float:
        """The reliability the growth tends to with ever more stages:
        :math:`R_\\infty` (Lloyd-Lipow), ``a`` (Gompertz), ``a + d``
        (modified Gompertz); 1 for :class:`CrowAMSAADiscrete` with
        :math:`\\beta < 1`, which grows without limit below 1."""
        return float(self._fitter._limit(self.params))

    # -- bounds ------------------------------------------------------------

    def param_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> pd.DataFrame:
        """Confidence bounds on each parameter: a table, one row a
        parameter, of its ``value`` and its ``lower`` and ``upper`` bounds
        (the one asked for, for a one-sided ``bound``).

        ``method="wald"`` (the default): from ``cov``, on the logit of a
        parameter in (0, 1) (a reliability, ``b``, ``c``) and on the log of
        any other positive parameter, so the bounds stay in range.
        ``method="lr"`` (maximum likelihood fits): the profile-likelihood
        interval of each parameter, the values at which its profile
        deviance (the other parameters refitted) reaches the chi-squared
        critical value with one degree of freedom (Meeker and Escobar
        1998, section 8.3); where it stays below it to the edge of the
        parameter's space, the bound is that edge.
        ``method="parametric_bootstrap"`` (fits to failures and trials):
        the percentiles of the parameters refitted to failures drawn from
        the fit, as :meth:`reliability_cb` draws them.

        Parameters
        ----------
        alpha_ci : float, optional
            One minus the confidence level, by default 0.05.
        bound : str, optional
            ``"two-sided"`` (the default), ``"lower"`` or ``"upper"``.
        method : str, optional
            ``"wald"`` (the default), ``"lr"`` or
            ``"parametric_bootstrap"``.
        n_boot : int, optional
            Keyword only: the bootstrap's replicates, by default 1000.
        random_state : None, int or numpy.random.Generator, optional
            Keyword only: the bootstrap's seed.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``param``: ``value``, ``lower`` and ``upper``, or
            ``value`` and the one side.

        Examples
        --------
        >>> from surpyval.recurrent import LloydLipow
        >>> model = LloydLipow.fit(
        ...     failures=[6, 5, 4, 3, 3, 2], trials=[10, 10, 10, 10, 10, 10]
        ... )
        >>> model.param_cb(method="lr").round(3)
               value  lower  upper
        param
        R_inf  0.798  0.580  0.985
        alpha  0.437  0.003  0.799
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_method(method, "param_cb")
        warn_past_tested(alpha_ci, method)
        tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci
        if method == "parametric_bootstrap":
            draws = self._bootstrap(
                lambda p: np.asarray(p, dtype=float), n_boot, random_state
            )
            ends = _percentiles(draws, tail, bound)
        elif method == "lr":
            ends = self._param_lr(alpha_ci, bound)
        else:
            ends = self._param_wald(tail)
        frame = pd.DataFrame(
            {
                "param": list(self.param_names),
                "value": self.params,
                "lower": ends[:, 0],
                "upper": ends[:, 1],
            }
        ).set_index("param")
        if bound != "two-sided":
            frame = frame[["value", bound]]
        return frame

    def _param_wald(self, tail: float) -> np.ndarray:
        """Rows ``[lower, upper]``: each parameter's Wald bounds."""
        z = stats.norm.ppf(1 - tail)
        se = np.sqrt(np.diag(self.cov))
        unit = self._fitter.unit_params
        rows = []
        for name, p, sd in zip(self.param_names, self.params, se):
            if name in unit and 0 < p < 1:
                w = z * sd / (p * (1 - p))
                lo = p / (p + (1 - p) * np.exp(w))
                hi = p / (p + (1 - p) * np.exp(-w))
            elif p > 0:
                lo, hi = p * np.exp(-z * sd / p), p * np.exp(z * sd / p)
            else:
                lo, hi = p - z * sd, p + z * sd
            rows.append([lo, hi])
        return np.array(rows, dtype=float)

    def _param_lr(self, alpha_ci: float, bound: str) -> np.ndarray:
        """Rows ``[lower, upper]`` (``nan`` on a side not asked for): each
        parameter's profile-likelihood interval, through the one front
        door of the profile bounds (``profile_bounds``), which signs a
        one-sided bound and applies the edge rules."""
        from surpyval._likelihood_ratio.profile import profile_bounds

        curve, fit = self._curve_region(), self.log_likelihood
        greatest = fit if curve is None else curve.best
        crit = critical_value(*signed_side(alpha_ci, bound))
        if 0 < crit <= 2 * (greatest - fit):
            import warnings

            # (no search starts from a fit outside the region)
            warnings.warn(
                "This level rejects the fit itself: a curve whose b is "
                "smaller than a number can be (a step from one level to "
                "another, often) fits these data better, by "
                f"{greatest - fit:.3g} in log-likelihood. The bounds on the "
                "parameters are measured from the fit, so they are too "
                "wide. A smaller alpha_ci takes the fit in, and "
                "reliability_cb is measured from the better curve.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            greatest = fit
        regions = self.__dict__.setdefault("_lr_regions", {})
        region = regions.get(greatest)
        if region is None:
            region = regions[greatest] = _growth_region(self, greatest)
        rows = []
        for name in self.param_names:
            out = np.asarray(
                profile_bounds(region, name, alpha_ci, bound), dtype=float
            )
            if bound == "lower":
                out = np.array([out[0], np.nan])
            elif bound == "upper":
                out = np.array([np.nan, out[0]])
            rows.append(out)
        return np.array(rows, dtype=float)

    def reliability_cb(
        self,
        stage: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """Confidence bounds on the reliability at ``stage``.

        ``method="wald"``: the delta method on the logit of the
        reliability, so the bounds stay in (0, 1):
        :math:`\\hat R / [\\hat R + (1 - \\hat R) e^{\\pm z\\,
        \\mathrm{se}(\\hat R) / (\\hat R (1 - \\hat R))}]`.
        ``method="lr"``: the likelihood-ratio bounds, the reliabilities at
        which the profile log-likelihood falls
        :math:`\\chi^2_{1}(1 - \\alpha) / 2` below its maximum, and for
        one side :math:`z_{1 - \\alpha}^2 / 2` (Meeker and Escobar 1998,
        section 8.3), maximum likelihood fits only. A one-sided bound at
        ``alpha_ci`` above one half is on the far side of the estimate:
        the other side's bound at ``1 - alpha_ci``, where the signed root
        of the deviance reaches :math:`z_{1 - \\alpha}`, as the Wald bound
        has it. Where the profile stays within that drop all the way to 0
        or 1, the bound is 0 or 1; where it cannot be evaluated or solved,
        it is ``nan``, with a warning.
        ``method="parametric_bootstrap"``: the parametric bootstrap, which
        simulates from the fitted model and so is conditional on it (a
        growth test is one series of stages, with no independent units for
        a case bootstrap to resample; the parametric bootstrap is the
        textbook one for that case: Efron and Tibshirani 1993, section
        6.5; Davison and Hinkley 1997, section 2.2). Each of
        ``n_boot`` replicates draws every stage's failures from a binomial
        with that stage's trials and its fitted chance of failure, refits
        the model by the same method, and gives the reliability at
        ``stage``; the bounds are the percentiles of the replicates
        (``alpha_ci / 2`` and ``1 - alpha_ci / 2`` two-sided). In plain
        words: how far the fitted reliability would move if the test were
        run again with the fitted model as the truth. It needs the
        failures and trials (not reliabilities alone). A replicate in
        which every trial succeeds is fitted as well (its reliability
        goes to its limit), so no replicate is dropped.

        Parameters
        ----------
        stage : array_like
            As :meth:`reliability` takes it.
        alpha_ci : float, optional
            One minus the confidence level, by default 0.05.
        bound : str, optional
            ``"two-sided"`` (rows of lower and upper), ``"lower"`` or
            ``"upper"``.
        method : str, optional
            ``"wald"`` (the default), ``"lr"`` or
            ``"parametric_bootstrap"``. ``"bootstrap"`` (the case
            bootstrap, as everywhere) and ``"bca"`` are refused: the
            stages of one programme are one series, with no independent
            units to resample. So is ``"exact"``: no closed-form interval
            is built.
        n_boot : int, optional
            Keyword only: the bootstrap's replicates, by default 1000
            (``method="parametric_bootstrap"`` only).
        random_state : None, int or numpy.random.Generator, optional
            Keyword only: the bootstrap's seed (see the conventions on
            random draws); ``None`` draws from numpy's global generator.

        Returns
        -------
        numpy.ndarray
            ``(..., 2)`` for two-sided bounds, else the shape of
            ``stage``.
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_method(method, "reliability_cb")
        warn_past_tested(alpha_ci, method)
        s = np.asarray(stage, dtype=float)
        flat = s.reshape(-1)
        tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci
        if method == "parametric_bootstrap":
            for si in flat:
                self._fitter._r(self.params, si, self._d)  # a valid stage
            draws = self._bootstrap(
                lambda p: np.atleast_1d(self._fitter._r(p, flat, self._d)),
                n_boot,
                random_state,
            )
            out = _percentiles(draws, tail, bound)
        elif method == "wald":
            out = np.array([self._wald(self._at(si), tail) for si in flat])
        else:
            out = np.array(
                [
                    self._lr_on(
                        si,
                        self._fitter._r(self.params, si, self._d),
                        alpha_ci,
                        bound,
                    )
                    for si in flat
                ]
            )
        return _shape(out, s.shape, bound)

    def next_reliability_cb(
        self,
        trials: float | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """Bounds on :meth:`next_reliability`, as :meth:`reliability_cb`
        gives them for a fitted stage: Wald bounds on its logit
        (``method="wald"``, the default), the likelihood-ratio bounds
        (``method="lr"``, maximum likelihood fits: the profile of the next
        stage's reliability, the parameters with that reliability held at
        each value refitted), or the parametric bootstrap's percentiles
        (``method="parametric_bootstrap"``). ``trials`` is for
        :class:`CrowAMSAADiscrete` only (the next configuration's trials,
        by default as many as the last).

        Examples
        --------
        >>> from surpyval.recurrent import LloydLipow
        >>> model = LloydLipow.fit(
        ...     failures=[6, 5, 4, 3, 3, 2], trials=[10, 10, 10, 10, 10, 10]
        ... )
        >>> model.next_reliability_cb(method="lr").round(3)
        array([0.565, 0.881])
        >>> bound = model.next_reliability_cb(
        ...     alpha_ci=0.1, bound="lower", method="lr"
        ... )
        >>> round(bound, 3)
        0.625
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_method(method, "next_reliability_cb")
        warn_past_tested(alpha_ci, method)
        tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci
        fitter, data = self._fitter, self._d
        r_hat = fitter._next(self.params, data, trials)  # valid trials
        if method == "wald":
            out = self._wald(lambda p: fitter._next(p, data, trials), tail)
            return _shape(np.array([out]), (), bound)
        if method == "lr":
            where = fitter._next_where(data, trials)
            out = self._lr_on(where, r_hat, alpha_ci, bound)
            return _shape(np.array([out]), (), bound)
        draws = self._bootstrap(
            lambda p: np.atleast_1d(fitter._next(p, data, trials)),
            n_boot,
            random_state,
        )
        return _shape(_percentiles(draws, tail, bound), (), bound)

    def _check_method(self, method: Any, what: str) -> str:
        """``method`` of the bound method ``what``, checked: ``'wald'``
        always, ``'lr'`` for a maximum likelihood fit and
        ``'parametric_bootstrap'`` for a fit to failures and trials; the
        case bootstrap, BCa and ``'exact'`` are refused by name, with the
        reason and what this model offers."""
        owner = type(self._fitter).__name__.rstrip("_")
        offered: tuple[str, ...] = ("wald",)
        if self.method == "mle":
            offered += ("lr",)
        if self._d.counts:
            offered += ("parametric_bootstrap",)
        names = [f"method={m!r}" for m in offered]
        use = (
            f"{', '.join(names[:-1])} or {names[-1]}"
            if len(names) > 1
            else f"{names[0]} (the default)"
        )
        return check_bound_method(
            owner,
            what,
            method,
            offered,
            lr=None if "lr" in offered else (_NO_LIKELIHOOD, use),
            parametric_bootstrap=(
                None
                if "parametric_bootstrap" in offered
                else (_NO_COUNTS, use)
            ),
            bootstrap=(_ONE_SERIES, use),
            bca=(
                "it corrects the case bootstrap's percentiles, and "
                + _ONE_SERIES,
                use,
            ),
            exact=("no closed-form (exact) interval is built for it", use),
        )

    def _lr_on(
        self, where: Any, r_hat: float, alpha_ci: float, bound: str
    ) -> np.ndarray:
        """``[lower, upper]`` likelihood-ratio bounds on the reliability
        at ``where`` (a stage, as ``_pin`` takes it), estimated ``r_hat``,
        for the asked ``bound``'s column: a one-sided bound at ``alpha_ci``
        above one half is the other side's at ``1 - alpha_ci``
        (``signed_side``)."""
        level, side = signed_side(alpha_ci, bound)
        crit = critical_value(level, side)
        curve = self._curve_region() if crit > 0 else None
        if curve is None:
            out = self._lr(where, float(r_hat), crit, self.log_likelihood)
        elif 2 * (curve.best - self.log_likelihood) < crit:
            out = self._lr(where, float(r_hat), crit, curve.best)
            out = curve.further(where, out, crit)
        else:
            out = curve.further(where, np.full(2, np.nan), crit)
            import warnings

            warnings.warn(
                "This level rejects the fit itself: a curve whose b is "
                "smaller than a number can be (a step from one level to "
                "another, often) fits these data better, by "
                f"{curve.best - self.log_likelihood:.3g} in "
                "log-likelihood, and the likelihood-ratio bounds are the "
                "range of the reliability over the curves that the level "
                "allows. The estimate can be outside it. A smaller "
                "alpha_ci takes the fit in.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        return out[::-1] if side != bound else out

    def _curve_region(self) -> _GompertzCurve | None:
        """The region of a Gompertz (or modified Gompertz) fit in the
        curve's own terms, kept; ``None`` for the other models."""
        if not isinstance(
            self._fitter, (GompertzGrowth_, ModifiedGompertzGrowth_)
        ):
            return None
        curve = self.__dict__.get("_lr_curve")
        if curve is None:
            curve = _GompertzCurve(self)
            self.__dict__["_lr_curve"] = curve
        return curve

    def _bootstrap(
        self,
        f: Callable[[np.ndarray], np.ndarray],
        n_boot: Any,
        random_state: Any,
    ) -> np.ndarray:
        """``f`` of each of ``n_boot`` parametric bootstrap refits: one
        row a replicate."""
        if (
            isinstance(n_boot, bool)
            or not isinstance(n_boot, (int, np.integer))
            or n_boot < 2
        ):
            raise ValueError(
                f"n_boot must be a whole number, 2 or more; got {n_boot!r}."
            )
        if not self._d.counts:
            raise ValueError(
                "method='parametric_bootstrap' draws new failures from each "
                "stage's trials, and this model was fitted to reliabilities "
                "alone. Fit the failures and trials, or use method='wald'."
            )
        from surpyval._bootstrap import Simulation, bootstrap_draws

        fitter, data = self._fitter, self._d
        chance = 1 - np.clip(
            np.asarray(fitter._stage_reliability(self.params, data)), 0, 1
        )
        trials = data.trials.astype(np.int64)
        u0 = fitter._from_params(self.params, data)

        def simulate(rng: np.random.Generator) -> Any:
            failures = rng.binomial(trials, chance).astype(float)
            frame = data.frame.copy()
            frame["failures"] = failures
            frame["reliability"] = 1 - failures / data.trials
            return frame

        def refit(frame: Any) -> Any:
            return fitter._refit(_Data(frame), self.method, u0)

        fits = bootstrap_draws(
            Simulation(simulate, refit),
            lambda params: np.asarray(f(params), dtype=float),
            n_boot,
            random_state,
        )
        fits.warn(likelihood=False)
        width = np.asarray(f(self.params), dtype=float).size
        return fits.values.reshape(len(fits.fits), width)

    def _at(self, stage: float) -> Callable[[Any], Any]:
        def r(params: Any) -> Any:
            return self._fitter._r(params, stage, self._d)

        return r

    def _wald(self, f: Callable[[Any], Any], tail: float) -> np.ndarray:
        r = float(f(self.params))
        grad = np.asarray(jacobian(f)(self.params), dtype=float)
        se = float(np.sqrt(max(grad @ self.cov @ grad, 0.0)))
        if not 0 < r < 1:
            return np.array([r, r])
        z = stats.norm.ppf(1 - tail)
        w = z * se / (r * (1 - r))
        return np.array(
            [r / (r + (1 - r) * np.exp(w)), r / (r + (1 - r) * np.exp(-w))]
        )

    def _lr(
        self, stage: Any, r_hat: float, crit: float, greatest: float
    ) -> np.ndarray:
        """``[lower, upper]``: the reliabilities at ``stage`` either side
        of the estimate ``r_hat`` at which the profile deviance, from the
        ``greatest`` log-likelihood, reaches ``crit``."""
        fitter, data = self._fitter, self._d
        best = -greatest
        drop = crit / 2

        def gap(r: float) -> float:
            return (
                fitter._profile_nll(r, stage, data, self.params) - best - drop
            )

        def side(end: float, edge: float) -> float:
            # The deviance below crit all the way to the edge of (0, 1):
            # the bound is that edge (Meeker and Escobar 1998, 8.3).
            with np.errstate(all="ignore"):
                g = gap(end)
            if not g > 0:
                return edge if g <= 0 else np.nan
            try:
                return optimize.brentq(gap, *sorted((end, r_hat)), xtol=1e-10)
            except (ValueError, RuntimeError):
                return np.nan

        eps = 1e-10
        out = np.array([side(eps, 0.0), side(1 - eps, 1.0)])
        if np.any(np.isnan(out)):
            import warnings

            warnings.warn(
                "A likelihood-ratio bound on the reliability could not be "
                "found (its profile likelihood "
                "could not be evaluated or solved); nan is returned for "
                "it. method='wald' gives a bound in its place.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        return out

    def handbook_lower_bound(self, alpha_ci: float = 0.05) -> float:
        """MIL-HDBK-189C's approximate lower ``1 - alpha_ci`` bound on the
        last configuration's reliability, for :class:`CrowAMSAADiscrete`
        (section 6.2.4.8.1):
        :math:`1 - (1 - \\hat R_K)\\, \\chi^2_{1-\\alpha}(2n + 2) / (2n)`,
        ``n`` the total failures. It treats the last configuration's chance
        of failure as a rate with ``n`` failures behind it, as the usual
        approximation to Crow's bound on an MTBF does. It is not
        conservative: in 4000 simulated programmes (6 configurations of
        25 trials) a 95% bound covered the truth in 0.878 of them, where
        ``reliability_cb(..., bound="lower")`` covered it in 0.958 (Wald)
        and 0.950 (likelihood ratio). Use it to check a calculation
        against the handbook. The other models refuse it: use
        :meth:`reliability_cb`."""
        check_alpha_ci(alpha_ci)
        if not isinstance(self._fitter, CrowAMSAADiscrete_):
            raise ValueError(
                "handbook_lower_bound is MIL-HDBK-189C's bound for "
                "CrowAMSAADiscrete; for this model use reliability_cb(..., "
                "bound='lower')."
            )
        n = float(self.data["failures"].sum())
        r = float(self.reliability(len(self.data)))
        chi = stats.chi2.ppf(1 - alpha_ci, 2 * n + 2)
        return float(1 - (1 - r) * chi / (2 * n))

    # -- saving ------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, JSON-serialisable dict: the model,
        its parameters, the fitting method, the data of each stage and the
        parameters' covariance.

        Examples
        --------
        >>> import surpyval
        >>> from surpyval.recurrent import LloydLipow
        >>> model = LloydLipow.fit(
        ...     failures=[6, 5, 4, 3, 3, 2], trials=[10, 10, 10, 10, 10, 10]
        ... )
        >>> back = surpyval.from_dict(model.to_dict())
        >>> back.name, round(back.reliability(6), 3)
        ('Lloyd-Lipow', 0.725)
        """
        return declared_to_dict(self)

    _model_tag = "DiscreteGrowthModel"
    _model_kind = "a discrete growth model"
    _fields = (
        Field(
            "growth_model",
            get=lambda model: type(model._fitter).__name__.rstrip("_"),
        ),
        Field("params", FLOATS.numbers()),
        Field("method"),
        Field("data", Codec(_stage_lists, _stage_frame)),
        Field("cov", ARRAY),
        Maximum(),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> DiscreteGrowthModel:
        name = values.pop("growth_model")
        if name not in _FITTERS:
            raise ValueError(
                f"Unknown discrete growth model {name!r}: one of "
                f"{sorted(_FITTERS)}."
            )
        fitter = _FITTERS[name]
        method = values.pop("method")
        if method not in ("mle", "least_squares"):
            raise ValueError(
                "The serialised method must be 'mle' or 'least_squares', "
                f"got {method!r}."
            )
        params = values.pop("params")
        if params.shape != (len(fitter.param_names),):
            raise ValueError(
                f"{fitter.name} has {len(fitter.param_names)} parameters "
                f"({', '.join(fitter.param_names)}); the dictionary gives "
                f"{params.size}."
            )
        frame = values.pop("data")
        maximum = values.pop("maximum")
        if method == "least_squares":
            # (a model saved before it said so)
            maximum = "not applicable"
        return cls(
            fitter,
            params,
            method,
            _Data(frame),
            values.pop("cov"),
            maximum,
            values.pop("maximum_gap", None),
        )

    # -- display -----------------------------------------------------------

    def plot(
        self,
        ax: Any = None,
        *,
        alpha_ci: float = 0.05,
        stages: int = 1,
    ) -> Any:
        """Plot the observed reliability of each stage, the fitted curve
        with its two-sided Wald band, and the projection ``stages`` stages
        past the last. Returns the axes."""
        import matplotlib.pyplot as plt

        from surpyval import plotting

        check_alpha_ci(alpha_ci)

        if ax is None:
            _, ax = plt.subplots()
        plotting.style_axes(ax)
        data = self.data
        s = data.stage
        ax.scatter(
            s, data["reliability"], color="grey", zorder=3, label="Observed"
        )
        if self._fitter.continuous_stage:
            grid = np.linspace(s.min(), s.max() + stages, 200)
        else:
            grid = np.arange(1, len(s) + 1, dtype=float)
        band = self.reliability_cb(grid, alpha_ci=alpha_ci)
        color = plotting.next_color(ax)
        (line,) = ax.plot(
            grid, self.reliability(grid), color=color, label=self.name
        )
        ax.fill_between(
            grid,
            band[:, 0],
            band[:, 1],
            color=line.get_color(),
            alpha=0.2,
            linewidth=0,
            label=f"{1 - alpha_ci:.0%} bounds",
        )
        nxt = self.next_reliability()
        ax.scatter(
            [s.max() + 1],
            [nxt],
            marker="D",
            color=line.get_color(),
            label="Next stage",
        )
        ax.set_xlabel("Stage")
        ax.set_ylabel("Reliability")
        plotting.style_legend(ax)
        return ax

    def __repr__(self) -> str:
        header = f"{self.name} growth model ({self.method})"
        lines = [header, "=" * len(header)]
        for name, value in zip(self.param_names, self.params):
            lines.append(f"{name:<7}: {value:.6g}")
        lines.append(f"Stages : {len(self.data)}")
        lines.append(f"Next   : {self.next_reliability():.6g}")
        return "\n".join(lines)


class _GompertzCurve:
    """The likelihood-ratio region of a Gompertz (or modified Gompertz)
    fit, searched in the curve's own terms, for the bounds on a stage's
    reliability.

    The model's profile is searched on the logits of ``b`` and ``c``, which
    do not move from an estimate at 0 or 1, as these curves' often are: an
    upper bound was 0.0117 at 80%, 95% and 99% alike, where the region
    reaches 0.050, 0.133 and 0.224. And near 0 the curve hardly depends on
    ``b`` and ``c`` apart. Here the curve is

        R(s) = floor + (top - floor) exp(-exp(lag) c ** (s - s_1)),

    ``lag`` being how far below the top it is at the first stage ``s_1``
    (``log(-log(b) c ** s_1)``), ``top = a + d`` and ``floor = d`` (0 for
    :class:`GompertzGrowth`). At a ``lag`` and a ``c`` it is linear in
    ``floor`` and ``top``, in which the binomial log-likelihood is concave,
    so the best curve there is one easy search, and a grid of the two gives
    the starts. Its last starts
    are steps with one stage part of the way up, which the wider grids step
    over."""

    LAGS = (-6.0, -3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 6.0)
    PACES = (0.001, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.97)
    EDGE = 1e-9
    #: How fast (``-log(c)``) a curve is that rises between two stages.
    JUMPS = (0.7, 1.5, 3.0, 6.0)
    #: How far a stage part of the way up a step has risen, and the step's
    #: speed.
    PARTS = (0.2, 0.5, 0.8)
    STEP = 9.0
    FARTHEST = 200.0
    TRIES = 20
    #: How many of the grid's best curves are climbed from, for the greatest
    #: likelihood.
    NEAREST = 6

    def __init__(self, model: DiscreteGrowthModel) -> None:
        data = model._d
        self.succ, self.fail = data.succ, data.failures
        self.stage = np.asarray(data.stage, dtype=float)
        self.first = float(self.stage.min())
        self.lifted = isinstance(model._fitter, ModifiedGompertzGrowth_)
        self.at_fit = self.best = model.log_likelihood
        self._last: tuple | None = None
        a, b, c = (float(p) for p in model.params[:3])
        floor = float(model.params[3]) if self.lifted else 0.0
        self.box = [(0.0, 1.0 if self.lifted else 0.0), (0.0, 1.0)]
        self.box += [(-self.FARTHEST, self.FARTHEST)]
        self.box += [(self.EDGE, 1 - self.EDGE)]
        with np.errstate(all="ignore"):
            lag = np.nan_to_num(np.log(-np.log(b)) + self.first * np.log(c))
        self.fit = np.clip(
            np.array([floor, a + floor, lag, c]), *np.array(self.box).T
        )
        #: The best curve at each node of the grid and its deviance.
        self.nodes: list[tuple[float, np.ndarray]] = []
        #: The curve with the greatest likelihood, where it is not the fit.
        self.peak: np.ndarray | None = None
        with np.errstate(all="ignore"), ignoring_warnings():
            slow = [(lag, c) for lag in self.LAGS for c in self.PACES]
            halfway = np.linspace(self.first - 0.5, self.stage.max() + 0.5, 8)
            fast = [
                ((at - self.first) * jump, np.exp(-jump))
                for at in halfway
                for jump in self.JUMPS
            ]
            steps = [
                (np.log(-np.log(part)) + (at - self.first) * self.STEP,)
                + (np.exp(-self.STEP),)
                for at in np.unique(self.stage)
                for part in self.PARTS
            ]
            curves = [self._node(g, float(c)) for g, c in slow + fast + steps]
            self._rise(curves, _gompertz_peaks(data, self.lifted, False))
            self.nodes = [(self.deviance(q), q) for q in curves]

    def _rise(self, curves: list[np.ndarray], peaks: list[tuple]) -> None:
        """Take ``best``, which the region is measured from, up to the
        greatest likelihood of any curve, where the fit is below it: a
        step, and a curve that rises late in stages far from 0, has a ``b``
        smaller than a double can be."""
        greatest = self._best_step()
        box = np.array(self.box).T
        starts = sorted(curves, key=self.deviance)[: self.NEAREST]
        for floor, top, rise, pace in peaks:
            lag = rise + self.first * pace
            starts.append(np.clip([floor, top, lag, np.exp(pace)], *box))
        for start in starts:
            q = np.clip(self._climb(start), *box)
            q = min((q, start), key=self.deviance)
            gain = -self.deviance(q) / 2
            if gain > _BETTER and (
                self.peak is None
                or self.deviance(q) < self.deviance(self.peak)
            ):
                self.peak = q
            greatest = max(greatest, self.at_fit + gain)
        if greatest > self.at_fit + _BETTER:
            self.best = greatest

    def _best_step(self) -> float:
        """The greatest log-likelihood of a step: one level before a stage
        and one after it, with that stage anywhere between. Its levels are
        the observed shares, pooled where they would fall (the isotonic
        regression of the three groups)."""
        best = -np.inf
        for k in range(len(self.stage)):
            levels: list[tuple[float, float]] = []
            total = 0.0
            if not self.lifted and np.any(self.succ[:k] > 0):
                break  # (a Gompertz curve's floor is 0)
            groups = [slice(k, k + 1), slice(k + 1, None)]
            if self.lifted:
                groups.insert(0, slice(0, k))
            for group in groups:
                up = float(np.sum(self.succ[group]))
                down = float(np.sum(self.fail[group]))
                if up + down == 0:
                    continue
                while levels and levels[-1][0] * down >= up * levels[-1][1]:
                    more = levels.pop()
                    up, down = up + more[0], down + more[1]
                levels.append((up, down))
            for up, down in levels:
                share = up / (up + down)
                total += float(xlogy(up, share) + xlog1py(down, -share))
            best = max(best, total)
        return best

    def _climb(self, start: np.ndarray) -> np.ndarray:
        """The curve of greatest likelihood that a search from ``start``
        finds."""
        return optimize.minimize(
            lambda q: -self.ll(q)[0],
            start,
            jac=lambda q: -self.ll(q)[1],
            method="SLSQP",
            bounds=self.box,
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda q: q[1] - q[0],
                    "jac": lambda q: np.array([-1.0, 1.0, 0.0, 0.0]),
                }
            ],
            options={"ftol": 1e-12, "maxiter": 200},
        ).x

    def curve(self, q: np.ndarray, s: Any) -> tuple[Any, np.ndarray]:
        """The reliability at the stages ``s`` and its derivatives by
        ``q = (floor, top, lag, c)`` (on a last axis)."""
        floor, top, lag, c = q
        ahead = np.asarray(s, dtype=float) - self.first
        fall = np.exp(lag + ahead * np.log(c))
        up = np.exp(-fall)
        span = top - floor
        slopes = np.empty((*up.shape, 4))
        slopes[..., 0] = 1 - up
        slopes[..., 1] = up
        slopes[..., 2] = -span * np.where(up > 0, up * fall, 0.0)
        slopes[..., 3] = slopes[..., 2] * ahead / c
        return floor + span * up, slopes

    def ll(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        """The log-likelihood at ``q`` and its gradient; the last ones are
        kept, as a search asks for each at the same place."""
        last = self._last
        if last is None or not np.array_equal(last[0], q):
            last = self._last = (np.array(q), self._ll(q))
        return last[1]

    def _ll(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        r, slopes = self.curve(q, self.stage)
        up, d_up = self._log(r, self.succ)
        down, d_down = self._log(1 - r, self.fail)
        value = np.sum(self.succ * up + self.fail * down)
        slope = self.succ * d_up - self.fail * d_down
        return float(value), slope @ slopes

    def _log(self, r: np.ndarray, seen: np.ndarray) -> tuple:
        """``log(r)`` and its slope, carried on as its second-order
        expansion below a thousandth of the share ``seen``: a search that
        steps to a reliability of 0 or 1 finds its way back."""
        t = 1e-3 * np.maximum(seen, 1) / (self.succ + self.fail)
        x = np.maximum(r, t)
        gap = np.minimum(r - t, 0.0) / t
        return np.log(x) + gap - gap**2 / 2, (1 - gap) / x

    def deviance(self, q: np.ndarray) -> float:
        """The deviance at ``q``, by the likelihood itself."""
        r = self.curve(q, self.stage)[0]
        ll = float(np.sum(xlogy(self.succ, r) + xlog1py(self.fail, -r)))
        return 2 * (self.best - ll) if np.isfinite(ll) else np.inf

    def _node(self, lag: float, c: float) -> np.ndarray:
        """The best curve with this ``lag`` and ``c``."""

        def full(v: np.ndarray) -> np.ndarray:
            return np.array([v[0], v[1], lag, c])

        observed = self.succ / (self.succ + self.fail)
        start = [0.5 * observed.min() if self.lifted else 0.0, 0.0]
        start[1] = min(0.99, observed.max() + 0.01)
        res = optimize.minimize(
            lambda v: -self.ll(full(v))[0],
            start,
            jac=lambda v: -self.ll(full(v))[1][:2],
            method="SLSQP",
            bounds=self.box[:2],
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda v: v[1] - v[0],
                    "jac": lambda v: np.array([-1.0, 1.0]),
                }
            ],
            options={"ftol": 1e-9},
        )
        return full(res.x)

    def _starts(self, stage: float, crit: float, sign: float) -> list:
        """The fit, and of the nodes' own furthest curves inside the region
        the peaks over the grid, the furthest three. (From a node's best
        curve a search can go nowhere: where that is flat, neither ``lag``
        nor ``c`` changes it.)"""
        slow = len(self.LAGS) * len(self.PACES)
        fast = slow + 8 * len(self.JUMPS)
        grids = (
            (self.nodes[:slow], (len(self.LAGS), len(self.PACES))),
            (self.nodes[slow:fast], (-1, len(self.JUMPS))),
            (self.nodes[fast:], (-1, len(self.PARTS))),
        )
        peaks = []
        for nodes, shape in grids:
            found = [
                (
                    self._furthest(q, stage, crit, sign, 2)
                    if dev < crit
                    else (-np.inf, q)
                )
                for dev, q in nodes
            ]
            far = np.reshape([value for value, _ in found], shape)
            padded = np.pad(far, 1, constant_values=-np.inf)
            for k, (value, q) in enumerate(found):
                i, j = np.unravel_index(k, far.shape)
                around = padded[i : i + 3, j : j + 3]
                if np.isfinite(value) and value >= np.max(around) - 1e-12:
                    peaks.append((value, q))
        peaks.sort(key=lambda peak: -peak[0])
        ours = [self.fit] if self.peak is None else [self.fit, self.peak]
        return [*ours, *(q for _, q in peaks[:3])]

    def _furthest(
        self,
        start: np.ndarray,
        stage: float,
        crit: float,
        sign: float,
        free: int = 4,
    ) -> tuple[float, np.ndarray]:
        """The furthest reliability at ``stage`` towards ``sign`` (times
        ``sign``) in the region at ``crit`` that a search from ``start``
        over the first ``free`` of ``q`` finds, and where: sequential
        quadratic programming with exact gradients, gone on with from
        where it stops for as long as that moves out. ``-inf`` where the
        start is outside the region."""
        held = start[free:]
        box = np.array(self.box[:free]).T

        def full(v: np.ndarray) -> np.ndarray:
            return np.append(v, held)

        def value(v: np.ndarray) -> float:
            return sign * float(self.curve(full(v), stage)[0])

        def allowed(v: np.ndarray) -> bool:
            return v[1] >= v[0] and self.deviance(full(v)) <= crit

        level = np.array([-1.0, 1.0, 0.0, 0.0])[:free]
        holds = [
            {
                "type": "ineq",
                "fun": lambda v: crit - 2 * (self.best - self.ll(full(v))[0]),
                "jac": lambda v: 2 * self.ll(full(v))[1][:free],
            },
            {
                "type": "ineq",
                "fun": lambda v: v[1] - v[0],
                "jac": lambda v: level,
            },
        ]
        v = start[:free]
        if not allowed(v):
            return -np.inf, start
        for _ in range(self.TRIES):
            to = optimize.minimize(
                lambda v: -value(v),
                v,
                jac=lambda v: -sign * self.curve(full(v), stage)[1][:free],
                method="SLSQP",
                bounds=self.box[:free],
                constraints=holds,
                options={"ftol": 1e-12, "maxiter": 50},
            ).x
            if not np.all(np.isfinite(to)):
                break
            to = np.clip(to, *box)
            if not allowed(to):
                # (back along the line to the start, which is inside)
                low, high = 0.0, 1.0
                for _ in range(40):
                    mid = 0.5 * (low + high)
                    if allowed(v + mid * (to - v)):
                        low = mid
                    else:
                        high = mid
                to = v + low * (to - v)
            gain = value(to) - value(v)
            if gain > 0:
                v = to
            if free == 2 or not gain > 1e-8:
                break
        return value(v), full(v)

    def _nested(
        self,
        q: np.ndarray,
        reached: float,
        stage: float,
        crit: float,
        sign: float,
    ) -> float:
        """The furthest reliability (times ``sign``) that a simplex search
        over ``lag`` and ``c`` from ``q`` finds, the best curve and then the
        furthest worked out at each: it follows the region's curved edge,
        along which a search over all four can stop. ``reached`` where that
        is no further."""

        def loss(v: np.ndarray) -> float:
            lag, c = v[0], float(_expit(v[1]))
            if not abs(lag) <= self.FARTHEST:
                return np.inf
            node = self._node(lag, np.clip(c, self.EDGE, 1 - self.EDGE))
            return -self._furthest(node, stage, crit, sign, 2)[0]

        v = np.array([q[2], float(_logit(q[3]))])
        best = -reached
        for size in (0.5, 0.1):
            res = optimize.minimize(
                loss,
                v,
                method="Nelder-Mead",
                options={
                    "initial_simplex": v
                    + size * np.array([[0, 0], [1, 0], [0, 1]]),
                    "xatol": 1e-4,
                    "fatol": 1e-8,
                    "maxfev": 80,
                },
            )
            gain = best - float(res.fun)
            v, best = res.x, min(best, float(res.fun))
            if not gain > 1e-7:
                break
        return -best

    def further(self, stage: float, out: np.ndarray, crit: float) -> Any:
        """``out``, the bounds on the reliability at ``stage``, each
        replaced by the furthest point of the region beyond it that a
        search from one of ``_starts`` finds; none gets nearer."""
        found = np.array(out, dtype=float)
        # (a step outside the box, which the search clips, warns)
        with np.errstate(all="ignore"), ignoring_warnings():
            for side, sign in enumerate((-1.0, 1.0)):
                ends = [
                    self._furthest(start, stage, crit, sign)
                    for start in self._starts(stage, crit, sign)
                ]
                far, q = max(ends, key=lambda end: end[0])
                if np.isfinite(far):
                    far = self._nested(q, far, stage, crit, sign)
                if np.isnan(found[side]) and np.isfinite(far):
                    found[side] = sign * far
                elif far - sign * found[side] > 1e-7:
                    found[side] = sign * far
        return found


def _growth_region(model: DiscreteGrowthModel, greatest: float) -> Any:
    """The likelihood-ratio searches over a fitted growth model's
    parameters (``LikelihoodRegion``): the binomial likelihood of the
    stages, measured from the ``greatest`` log-likelihood, each parameter
    within its declared range (``param_bounds``), and defined where every
    stage's reliability is in [0, 1] and the fitter's own constraints hold
    (``_support``)."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
        RegionProblem,
    )

    fitter, data = model._fitter, model._d

    class _Problem(RegionProblem):
        def support(self) -> Callable[[np.ndarray], np.ndarray] | None:
            return support

    class _Region(LikelihoodRegion):
        _problem_class = _Problem

        def _lr_supremum_nll(self) -> float | None:
            """The greatest likelihood, which the fit can be below."""
            return -greatest if greatest > model.log_likelihood else None

    def neg_ll(theta: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            value = float(fitter._nll_params(np.asarray(theta, float), data))
        return value if np.isfinite(value) else np.inf

    def support(theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        with np.errstate(all="ignore"):
            r = np.asarray(fitter._stage_reliability(theta, data), float)
        return np.concatenate([r, 1 - r, fitter._support(theta)])

    return _Region(
        neg_ll,
        model.params,
        list(model.param_names),
        list(fitter.param_bounds),
        set(),
        model.cov,
    )


def _percentiles(
    draws: np.ndarray, tail: float, bound: str = "two-sided"
) -> np.ndarray:
    """Rows ``[lower, upper]``, one per column of ``draws``: the ``tail``
    and ``1 - tail`` percentiles of the replicates (``bound`` is the one
    asked for, for the warning of too few of them)."""
    finite = np.isfinite(draws)
    if not np.all(finite):
        import warnings

        bad = int(np.sum(~np.all(finite, axis=1)))
        warnings.warn(
            f"{bad} of {len(draws)} bootstrap replicates gave no finite "
            "reliability and were left out of the percentiles. Use more "
            "trials a stage, or method='lr'.",
            stacklevel=4,
        )
        draws = draws[np.all(finite, axis=1)]
    if len(draws) < 2:
        import warnings

        warnings.warn(
            f"{len(draws)} bootstrap replicate(s) were left to read the "
            "percentiles from, and they need 2 or more, so the bounds are "
            "nan. Use more trials a stage, or method='lr'.",
            stacklevel=4,
        )
        return np.full((draws.shape[1], 2), np.nan)
    from surpyval._bootstrap import warn_end_refits

    alpha_ci = 2 * tail if bound == "two-sided" else tail
    warn_end_refits(draws, alpha_ci, bound, default_rule=True)
    lo = np.quantile(draws, tail, axis=0)
    hi = np.quantile(draws, 1 - tail, axis=0)
    return np.column_stack([lo, hi])


def _shape(out: np.ndarray, shape: tuple, bound: str) -> np.ndarray:
    if bound == "two-sided":
        return out.reshape(shape + (2,))
    column = 0 if bound == "lower" else 1
    result = out[:, column].reshape(shape)
    return result.item() if result.ndim == 0 else result


# -- the fitters ----------------------------------------------------------


@refuses_fit_bayes(
    "A growth model of trials",
    NO_TARGET,
    "Use fit and its bounds; for growth in time, CrowAMSAA.fit_bayes.",
)
class _GrowthFitter:
    """What each growth model supplies; the fitting is shared."""

    name: str = ""
    param_names: tuple[str, ...] = ()
    continuous_stage = True
    least_squares = True
    unit_params: tuple[str, ...] = ()
    #: Each parameter's ``(lower, upper)`` (``None`` for none), as the
    #: likelihood-ratio searches of ``param_cb`` take them.
    param_bounds: tuple[tuple[Any, Any], ...] = ()
    #: Whether the search's coordinates are logs (else logits).
    _log_scale = False
    #: Whether the log-likelihood is concave in the parameters: the
    #: reliabilities are straight lines in them.
    _concave = False

    def _support(self, params: np.ndarray) -> np.ndarray:
        """The fitter's own constraints on its parameters, ``>= 0`` where
        they hold (besides each stage's reliability in [0, 1])."""
        return np.zeros(0)

    # The model: reliability at stage s, the parameters natural.
    def _curve(self, params: Any, s: Any) -> Any:
        raise NotImplementedError

    def _r(self, params: Any, s: Any, data: _Data) -> Any:
        return self._curve(params, s)

    def _stage_reliability(self, params: Any, data: _Data) -> Any:
        return self._curve(params, data.stage)

    def _next(self, params: Any, data: _Data, trials: Any) -> Any:
        if trials is not None:
            raise ValueError(
                f"{self.name}'s next stage is the last plus one: trials "
                "is for CrowAMSAADiscrete only."
            )
        return self._curve(params, float(data.stage.max()) + 1.0)

    def _next_where(self, data: _Data, trials: Any) -> Any:
        """The next stage as ``_pin`` takes it (its likelihood-ratio
        bound): the last stage plus one."""
        return float(data.stage.max()) + 1.0

    def _limit(self, params: Any) -> float:
        raise NotImplementedError

    # Unconstrained coordinates u <-> natural parameters.
    def _to_params(self, u: Any, data: _Data) -> Any:
        raise NotImplementedError

    def _from_params(self, params: Any, data: _Data) -> np.ndarray:
        raise NotImplementedError

    def _starts(self, data: _Data) -> list[np.ndarray]:
        raise NotImplementedError

    def _other_peaks(self, data: _Data) -> list[np.ndarray]:
        """Starts at the peaks of the likelihood that ``_starts`` can miss
        (none where it has one peak)."""
        return []

    # Profile: the parameters with R(s) = r, from the other coordinates.
    def _pin(self, v: Any, r: float, s: Any, data: _Data) -> Any:
        raise NotImplementedError

    def _unpin(self, params: Any, s: Any, data: _Data) -> Any:
        raise NotImplementedError

    # -- fitting -------------------------------------------------------------

    @refuses_surpyval_data_with(_COUNTS_NOT_ROWS, argument="failures")
    def fit(
        self,
        failures: npt.ArrayLike | None = None,
        trials: npt.ArrayLike | None = None,
        stage: npt.ArrayLike | None = None,
        *,
        reliability: npt.ArrayLike | None = None,
        method: str | None = None,
    ) -> DiscreteGrowthModel:
        """Fit the growth model to success/fail data by stage.

        Parameters
        ----------
        failures : array_like, optional
            The failures of each stage, whole numbers.
        trials : array_like, optional
            The trials of each stage, whole numbers, at least 1.
        stage : array_like, optional
            The stage of each row, increasing: 1, 2, ... by default (the
            stage number of Lloyd-Lipow; any time, such as months, for
            Gompertz). Not taken by :class:`CrowAMSAADiscrete`, whose time
            is the cumulative trials.
        reliability : array_like, optional
            Keyword only: observed reliabilities (fractions in [0, 1]) in
            place of failures and trials; fitted by least squares.
        method : str, optional
            Keyword only: ``"mle"`` (binomial maximum likelihood, the
            default with failures and trials) or ``"least_squares"`` (on
            the observed reliabilities, the default and only fit with
            ``reliability``).

        Returns
        -------
        DiscreteGrowthModel

        Raises
        ------
        ValueError
            For data in which every trial succeeded (or every trial
            failed), which show no growth; for a maximum likelihood fit
            without trials; and for malformed counts or stages.
        """
        data = self._data(failures, trials, stage, reliability)
        counts = data.counts
        if method is None:
            method = "mle" if counts else "least_squares"
        if method not in ("mle", "least_squares"):
            raise ValueError(
                "method must be 'mle' or 'least_squares', got " f"{method!r}."
            )
        if method == "mle" and not counts:
            raise ValueError(
                "method='mle' needs the failures and trials of each stage; "
                "with reliabilities alone use method='least_squares'."
            )
        if method == "least_squares" and not self.least_squares:
            raise ValueError(
                f"{self.name} is fitted by maximum likelihood only: use "
                "method='mle'."
            )
        k = len(self.param_names)
        if method == "least_squares" and len(data) <= k:
            raise ValueError(
                f"A least squares fit of {self.name} needs more than {k} "
                f"stages (for the residual variance); got {len(data)}."
            )
        if method == "mle":
            if np.all(data.failures == 0):
                raise ValueError(
                    "Every trial succeeded: there is no growth to fit. "
                    "The reliability these trials demonstrate is "
                    "surpyval.test_planning.demonstrated_reliability "
                    "(or surpyval.success_run)."
                )
            if np.all(data.failures == data.trials):
                raise ValueError(
                    "Every trial failed: there is no growth to fit."
                )
            self._check_identified(data)
            params, cov, state, gap = self._fit_mle(data)
            return DiscreteGrowthModel(
                self, params, method, data, cov, state, gap
            )
        params, cov = self._fit_ls(data)
        return DiscreteGrowthModel(self, params, method, data, cov)

    def _data(
        self,
        failures: Any,
        trials: Any,
        stage: Any,
        reliability: Any,
    ) -> _Data:
        if reliability is not None:
            if failures is not None or trials is not None:
                raise ValueError(
                    "Give either failures and trials, or reliability, "
                    "not both."
                )
            r = np.asarray(reliability, dtype=float).reshape(-1)
            if np.any(~np.isfinite(r)) or np.any(r < 0) or np.any(r > 1):
                raise ValueError(
                    "reliability must be in [0, 1] (as a fraction, not a "
                    f"percentage), got {reliability!r}."
                )
            f = np.full(r.shape, np.nan)
            n = np.full(r.shape, np.nan)
        else:
            if failures is None or trials is None:
                raise ValueError(
                    "Give the failures and the trials of each stage (or "
                    "reliability=, the observed reliability of each)."
                )
            f = np.asarray(failures, dtype=float).reshape(-1)
            n = np.asarray(trials, dtype=float).reshape(-1)
            if f.shape != n.shape:
                raise ValueError(
                    "failures and trials must have one value per stage: "
                    f"got {f.size} and {n.size}."
                )
            whole = np.all(np.isfinite(f)) and np.all(f == np.round(f))
            whole = whole and np.all(np.isfinite(n))
            whole = whole and np.all(n == np.round(n))
            if not whole or np.any(n < 1) or np.any(f < 0) or np.any(f > n):
                raise ValueError(
                    "failures and trials must be whole numbers, trials at "
                    "least 1 and failures between 0 and trials."
                )
            r = 1 - f / n
        if r.size < 2:
            raise ValueError("Growth needs at least two stages.")
        if stage is None:
            s = np.arange(1, r.size + 1, dtype=float)
        else:
            s = np.asarray(stage, dtype=float).reshape(-1)
            if s.shape != r.shape or np.any(~np.isfinite(s)):
                raise ValueError(
                    "stage must give one finite number per stage, got "
                    f"{stage!r}."
                )
            if np.any(np.diff(s) <= 0):
                raise ValueError(f"stage must increase, got {stage!r}.")
        self._check_stages(s)
        return _Data(
            pd.DataFrame(
                {"stage": s, "trials": n, "failures": f, "reliability": r}
            )
        )

    def _check_stages(self, s: np.ndarray) -> None:
        pass

    def _check_identified(self, data: _Data) -> None:
        """Refuse counts on which the model's likelihood is known to have
        no maximum (none, by default)."""

    def _nll_u(self, u: Any, data: _Data) -> Any:
        params = self._to_params(u, data)
        r = self._stage_reliability(params, data)
        succ = data.succ
        return _binomial_nll(r, succ, data.failures)

    def _nll_params(self, params: Any, data: _Data) -> Any:
        r = self._stage_reliability(params, data)
        succ = data.succ
        return _binomial_nll(r, succ, data.failures)

    def _minimise(
        self, f: Callable[[np.ndarray], float], starts: list[np.ndarray]
    ) -> np.ndarray:
        """Nelder-Mead from the three best of ``starts``, each restarted
        once from where it stopped."""
        with np.errstate(all="ignore"):
            values = [f(x0) for x0 in starts]
        order = [i for i in np.argsort(values) if np.isfinite(values[i])]
        if not order:
            raise ValueError(
                f"{self.name} could not be fitted to these data: no "
                "starting point gave a finite likelihood."
            )
        best = None
        for i in order[:3]:
            x = np.asarray(starts[i], dtype=float)
            for _ in range(2):
                with np.errstate(all="ignore"):
                    res = optimize.minimize(
                        f,
                        x,
                        method="Nelder-Mead",
                        options={
                            "xatol": 1e-10,
                            "fatol": 1e-13,
                            "maxfev": 4000,
                        },
                    )
                x = res.x
            if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                best = res
        assert best is not None
        return np.asarray(best.x)

    def _fit_mle(
        self, data: _Data
    ) -> tuple[np.ndarray, np.ndarray, str, float | None]:
        """The parameters, their covariance, and whether the point is a
        maximum: ``DiscreteGrowthModel``'s ``maximum`` and
        ``maximum_gap``."""

        def nll(u: np.ndarray) -> float:
            return float(self._nll_u(u, data))

        u = self._minimise(nll, self._starts(data))
        others = self._other_peaks(data)
        if others:
            with np.errstate(all="ignore"):
                found = min((_nelder_mead(nll, v) for v in others), key=nll)
                if nll(found) < nll(u) - _BETTER:
                    u = self._minimise(nll, [found, u])
        at_peak = self._at_peak(u, data)
        if not at_peak:
            # The search's word is not taken for it: it can stop short
            with np.errstate(all="ignore"), ignoring_warnings():
                polish = preconditioned_bfgs(
                    nll,
                    u,
                    (),
                    grad(lambda v: self._nll_u(v, data)),
                    obj_scale=float(np.sum(data.trials)),
                )
                if np.all(np.isfinite(polish.x)) and nll(polish.x) <= nll(u):
                    u = np.asarray(polish.x, dtype=float)
            at_peak = self._at_peak(u, data)
        # (at an edge the derivatives overflow: ``_inverse`` says so)
        with np.errstate(all="ignore"):
            params = np.asarray(self._to_params(u, data), dtype=float)
            info = np.asarray(
                hessian(lambda p: self._nll_params(p, data))(params),
                dtype=float,
            )
        state, gap = reached(at_peak), None
        if not at_peak:
            warn_unverified(
                f"The {self.name} fit",
                advice="give more stages, or fit a model with fewer "
                "parameters (LloydLipow has two)",
            )
        elif self._concave:
            slope = grad(lambda p: -self._nll_params(p, data))
            state, gap = concave_state(slope, params, info)
            if gap is None:
                # (on an edge, or too flat for the planes: its own ceiling)
                gap = prove_line(
                    data.failures, data.trials, data.stage, params
                )
                state = reached(True, proven=gap is not None)
        return params, _inverse(info, self.name), state, gap

    def _at_peak(self, u: np.ndarray, data: _Data) -> bool:
        """Whether the likelihood has a peak at ``u``: a zero gradient, and
        a log-likelihood that curves down, or falls as a parameter comes off
        an end of its range (``verified_maximum``), in the coordinates
        within their ranges that ``u`` is the logit, or the log, of."""

        def neg_ll(v: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                u = np.log(v) if self._log_scale else _logit(np.asarray(v))
                return float(self._nll_u(u, data))

        with np.errstate(all="ignore"), ignoring_warnings():
            at = np.exp(u) if self._log_scale else _expit(np.asarray(u))
            return verified_maximum(
                neg_ll,
                at,
                [(0, None if self._log_scale else 1)] * len(at),
                float(np.sum(data.trials)),
            )

    def _fit_ls(self, data: _Data) -> tuple[np.ndarray, np.ndarray]:
        y = data.reliability

        def sse_u(u: np.ndarray) -> float:
            params = self._to_params(u, data)
            with np.errstate(all="ignore"):
                r = np.asarray(self._stage_reliability(params, data))
            value = float(np.sum((y - r) ** 2))
            return value if np.isfinite(value) else np.inf

        u = self._minimise(sse_u, self._starts(data))
        params = np.asarray(self._to_params(u, data), dtype=float)
        params = self._polish_ls(params, data)
        return params, self._ls_cov(params, data)

    def _polish_ls(self, params: np.ndarray, data: _Data) -> Any:
        y = data.reliability

        def resid(p: np.ndarray) -> np.ndarray:
            return np.asarray(self._stage_reliability(p, data)) - y

        with np.errstate(all="ignore"):
            res = optimize.least_squares(
                resid,
                params,
                method="lm",
                xtol=1e-15,
                ftol=1e-15,
                gtol=1e-15,
            )
        if res.success and np.sum(res.fun**2) <= np.sum(resid(params) ** 2):
            return res.x
        return params

    def _ls_cov(self, params: np.ndarray, data: _Data) -> np.ndarray:
        y = data.reliability
        jac = np.asarray(
            jacobian(lambda p: self._stage_reliability(p, data))(params),
            dtype=float,
        )
        resid = y - np.asarray(self._stage_reliability(params, data))
        sigma2 = float(resid @ resid) / (len(y) - len(params))
        return sigma2 * _inverse(jac.T @ jac, self.name)

    def _refit(self, data: _Data, method: str, u0: np.ndarray) -> np.ndarray:
        """The parameters fitted to ``data`` by ``method`` from ``u0``
        alone (a bootstrap replicate: near the fit it was drawn from), with
        no refusals and no covariance."""
        if method == "mle":
            u = _nelder_mead(lambda x: float(self._nll_u(x, data)), u0)
            return np.asarray(self._to_params(u, data), dtype=float)
        y = data.reliability

        def sse_u(u: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                r = np.asarray(
                    self._stage_reliability(self._to_params(u, data), data)
                )
            value = float(np.sum((y - r) ** 2))
            return value if np.isfinite(value) else np.inf

        u = _nelder_mead(sse_u, u0)
        params = np.asarray(self._to_params(u, data), dtype=float)
        return np.asarray(self._polish_ls(params, data), dtype=float)

    def _profile_nll(
        self, r: float, s: Any, data: _Data, params: np.ndarray
    ) -> float:
        v0 = np.asarray(self._unpin(params, s, data), dtype=float)

        def f(v: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                p = self._pin(v, r, s, data)
                if p is None:
                    return np.inf
                value = float(self._nll_params(p, data))
            return value if np.isfinite(value) else np.inf

        starts = [v0] + [v0 + d for d in self._profile_steps(v0)]
        with np.errstate(all="ignore"):
            values = [f(x) for x in starts]
        order = [i for i in np.argsort(values) if np.isfinite(values[i])]
        best = np.inf
        for i in order[:2]:
            x = starts[i]
            for _ in range(2):
                with np.errstate(all="ignore"):
                    res = optimize.minimize(
                        f,
                        x,
                        method="Nelder-Mead",
                        options={
                            "xatol": 1e-9,
                            "fatol": 1e-12,
                            "maxfev": 3000,
                        },
                    )
                x = res.x
            best = min(best, float(res.fun))
        return best

    def _profile_steps(self, v0: np.ndarray) -> list[np.ndarray]:
        steps = []
        for i in range(v0.size):
            for sign in (-1.0, 1.0):
                d = np.zeros_like(v0)
                d[i] = sign * 0.5
                steps.append(d)
        return steps


#: How much greater the log-likelihood at another peak must be for a fit to
#: move there.
_BETTER = 1e-6


def _shape_u(rise: float, pace: float) -> tuple[float, float]:
    """The logits of ``b`` and ``c`` from ``log(-log(b))`` and ``log(c)``,
    exact where ``b`` is near 0."""
    log_b = -np.exp(rise)
    return (
        float(log_b - np.log(-np.expm1(log_b))),
        float(pace - np.log(-np.expm1(pace))),
    )


def _gompertz_peaks(
    data: _Data, lifted: bool, double: bool = True
) -> list[tuple]:
    """The highest three peaks of the binomial likelihood of a Gompertz
    curve (``lifted`` for the modified one) over a grid of when it rises and
    how fast: ``(floor, top, log(-log(b)), log(c))`` at each. ``double``
    keeps to a ``b`` that a double can hold.

    At given ``b`` and ``c`` the curve is linear in its floor and top, so
    the best two there are a few steps of weighted least squares, worked
    out over the whole grid at once."""
    succ, stage = data.succ, np.asarray(data.stage, dtype=float)
    first, last = float(stage[0]), float(stage[-1])
    gap = (last - first) / (len(stage) - 1)
    # (the stage at which the curve has 1/e of its rise, and its speed)
    middle = first + gap * np.arange(-4.0, len(stage) + 2.0, 0.125)
    speed = np.geomspace(0.02, 12.0, 40) / gap
    M, S = (g.ravel() for g in np.meshgrid(middle, speed, indexing="ij"))
    with np.errstate(all="ignore"):
        up = np.exp(
            -np.exp(np.minimum(S[:, None] * (M[:, None] - stage), 700))
        )
    down = 1.0 - up if lifted else np.zeros_like(up)
    share = succ / data.trials
    r = np.full(up.shape, float(np.sum(succ) / np.sum(data.trials)))
    best = np.full(M.size, -np.inf)
    levels = np.zeros((M.size, 2))
    with np.errstate(all="ignore"):
        for _ in range(8):
            spread = np.clip(r, 0.005, 0.995)
            w = data.trials / (spread * (1.0 - spread))
            dd, du, uu = ((w * v).sum(1) for v in (down**2, down * up, up**2))
            d1, u1 = ((w * v * share).sum(1) for v in (down, up))
            det = dd * uu - du**2
            floor = (uu * d1 - du * u1) / det
            top = (dd * u1 - du * d1) / det
            alone = ~(floor > 0)
            floor = np.where(alone, 0.0, floor)
            top = np.where(alone, u1 / uu, top)
            floor = np.clip(floor, 1e-9, 1.0 - 2e-9)
            top = np.clip(np.nan_to_num(top), floor + 1e-9, 1.0 - 1e-9)
            r = floor[:, None] * down + top[:, None] * up
            ll = np.sum(xlogy(succ, r) + xlog1py(data.failures, -r), axis=1)
            higher = ll > best
            best[higher] = ll[higher]
            levels[higher] = np.stack([floor, top], axis=1)[higher]
    # (``b`` a double: its logarithm is above -700)
    held = (S * M <= np.log(700.0)) | (not double)
    grid = np.where(held, best, -np.inf).reshape(middle.size, speed.size)
    around = np.pad(grid, 1, constant_values=-np.inf)
    ring = np.max(
        [
            around[1 + i : 1 + i + middle.size, 1 + j : 1 + j + speed.size]
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
        ],
        axis=0,
    )
    peaks = np.flatnonzero((grid >= ring) & np.isfinite(grid))
    # (a level curve is as high at many places: one of them is enough)
    _, once = np.unique(np.round(-grid.ravel()[peaks], 8), return_index=True)
    peaks = peaks[once][:3]
    return [(*levels[k], S[k] * M[k], -S[k]) for k in peaks]


def _nelder_mead(f: Callable[[np.ndarray], float], u0: np.ndarray) -> Any:
    """One Nelder-Mead search from ``u0``, to the precision a bootstrap
    percentile needs (the parameters to about 1e-7)."""
    with np.errstate(all="ignore"):
        res = optimize.minimize(
            f,
            u0,
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-10, "maxfev": 4000},
        )
    return res.x


def _inside(p: Any) -> Any:
    """``p`` moved just inside (0, 1), for a logit."""
    return np.clip(p, 1e-9, 1 - 1e-9)


def _inverse(info: np.ndarray, name: str) -> np.ndarray:
    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        cov = np.full(info.shape, np.nan)
    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) < 0):
        import warnings

        warnings.warn(
            f"The {name} fit's information matrix is singular or not "
            "positive definite (the fit is at the edge of the parameters, "
            "or the data do not identify them): its Wald bounds are nan. "
            "Use method='lr' bounds, or more stages.",
            stacklevel=caller_stacklevel(),
        )
        cov = np.full(info.shape, np.nan)
    return cov


class LloydLipow_(_GrowthFitter):
    """Lloyd and Lipow's (1962) reliability growth model for success/fail
    data in stages: :math:`R_k = R_\\infty - \\alpha / k`.

    In plain words: the reliability climbs towards a ceiling,
    :math:`R_\\infty`, the gap closing as one over the stage number, so most
    of the gain comes in the first few stages. ``alpha`` is the gap at the
    first stage.

    ``fit(failures, trials, stage=None, *, reliability=None,
    method=None)``: the failures and trials of each stage (stages
    1, 2, ... by default; ``stage`` gives others), fitted by maximum
    likelihood (the default) or, with ``method="least_squares"``, by
    least squares on the observed reliabilities, which has the closed
    form

    .. math::
        \\hat\\alpha = \\frac{\\sum\\frac1k\\sum R_k - K\\sum\\frac{R_k}{k}}
                            {K\\sum\\frac1{k^2} - (\\sum\\frac1k)^2},\\qquad
        \\hat R_\\infty = \\frac{\\sum R_k + \\hat\\alpha\\sum\\frac1k}{K}.

    ``reliability=`` takes observed reliabilities alone (least squares).

    Examples
    --------
    >>> from surpyval.recurrent import LloydLipow
    >>> model = LloydLipow.fit(
    ...     failures=[6, 5, 4, 3, 3, 2], trials=[10, 10, 10, 10, 10, 10]
    ... )
    >>> round(model.limit, 3), round(model.next_reliability(), 3)
    (0.798, 0.735)
    """

    name = "Lloyd-Lipow"
    param_names = ("R_inf", "alpha")
    unit_params = ("R_inf",)
    param_bounds = ((0, 1), (0, None))
    _concave = True

    def _check_stages(self, s: np.ndarray) -> None:
        if np.any(s <= 0):
            raise ValueError(
                f"Lloyd-Lipow's stages are positive (1, 2, ...), got {s}."
            )

    def _curve(self, params: Any, s: Any) -> Any:
        return params[0] - params[1] / s

    def _limit(self, params: Any) -> float:
        return float(params[0])

    def _to_params(self, u: Any, data: _Data) -> Any:
        r_inf = _expit(u[0])
        s1 = float(data.stage.min())
        return _np(u).array([r_inf, r_inf * s1 * _expit(u[1])])

    def _starts(self, data: _Data) -> list[np.ndarray]:
        out = []
        for r_inf in (0.6, 0.8, 0.9, 0.97, 0.995):
            for frac in (0.05, 0.3, 0.6, 0.9):
                out.append(np.array([_logit(r_inf), _logit(frac)]))
        return out

    def _fit_ls(self, data: _Data) -> tuple[np.ndarray, np.ndarray]:
        x = 1.0 / data.stage
        y = data.reliability
        K = len(y)
        denom = K * np.sum(x**2) - np.sum(x) ** 2
        alpha = (np.sum(x) * np.sum(y) - K * np.sum(x * y)) / denom
        r_inf = (np.sum(y) + alpha * np.sum(x)) / K
        params = np.array([r_inf, alpha])
        return params, self._ls_cov(params, data)

    def _from_params(self, params: Any, data: _Data) -> np.ndarray:
        r_inf, alpha = float(params[0]), float(params[1])
        s1 = float(data.stage.min())
        return np.array(
            [_logit(_inside(r_inf)), _logit(_inside(alpha / (r_inf * s1)))]
        )

    def _refit(self, data: _Data, method: str, u0: np.ndarray) -> np.ndarray:
        if method == "least_squares":
            return self._fit_ls(data)[0]
        return super()._refit(data, method, u0)

    def _pin(self, v: Any, r: float, s: Any, data: _Data) -> Any:
        return _np(v).array([r + v[0] / s, v[0]])

    def _unpin(self, params: Any, s: Any, data: _Data) -> Any:
        return np.array([params[1]])


class GompertzGrowth_(_GrowthFitter):
    """The Gompertz reliability growth model: :math:`R(T) = a b^{c^T}`.

    In plain words: an S-shaped climb from :math:`a b` at stage 0 to the
    ceiling ``a``; ``c`` sets the pace (small ``c``, fast early growth).
    All three are in (0, 1).

    ``fit(failures, trials, stage=None, *, reliability=None,
    method=None)``: as :class:`LloydLipow` takes them (stages 1, 2, ... by
    default; the stage may be any increasing time, such as months), fitted
    by maximum likelihood or by least squares on the observed
    reliabilities (Levenberg-Marquardt, from a grid of starts).

    Examples
    --------
    >>> from surpyval.recurrent import GompertzGrowth
    >>> model = GompertzGrowth.fit(
    ...     reliability=[0.58, 0.66, 0.725, 0.78, 0.82, 0.85],
    ...     stage=[0, 1, 2, 3, 4, 5],
    ... )
    >>> [round(float(p), 4) for p in model.params]
    [0.9422, 0.6152, 0.7321]
    """

    name = "Gompertz"
    param_names = ("a", "b", "c")
    unit_params = ("a", "b", "c")
    param_bounds = ((0, 1),) * 3

    def _curve(self, params: Any, s: Any) -> Any:
        return params[0] * params[1] ** (params[2] ** s)

    def _limit(self, params: Any) -> float:
        return float(params[0])

    def _to_params(self, u: Any, data: _Data) -> Any:
        return _np(u).array([_expit(u[0]), _expit(u[1]), _expit(u[2])])

    def _starts(self, data: _Data) -> list[np.ndarray]:
        out = []
        top = float(min(0.999, max(data.reliability.max(), 0.05)))
        for a in (top, (1 + top) / 2, 0.999):
            for b in (0.1, 0.5, 0.9):
                for c in (0.3, 0.6, 0.9):
                    out.append(_logit(np.array([a, b, c])))
        return out

    def _other_peaks(self, data: _Data) -> list[np.ndarray]:
        return [
            np.array([_logit(_inside(top)), *_shape_u(rise, pace)])
            for _, top, rise, pace in _gompertz_peaks(data, False)
        ]

    def _from_params(self, params: Any, data: _Data) -> np.ndarray:
        return _logit(_inside(np.asarray(params, dtype=float)))

    def _pin(self, v: Any, r: float, s: Any, data: _Data) -> Any:
        b, c = _expit(v[0]), _expit(v[1])
        a = r / b ** (c**s)
        if not 0 < a <= 1:
            return None
        return _np(v).array([a, b, c])

    def _unpin(self, params: Any, s: Any, data: _Data) -> Any:
        return _logit(np.asarray(params[1:], dtype=float))


class ModifiedGompertzGrowth_(_GrowthFitter):
    """The modified Gompertz reliability growth model:
    :math:`R(T) = d + a b^{c^T}`.

    In plain words: the Gompertz curve lifted by ``d``, for growth that
    starts slowly, speeds up and levels off (an S shape the Gompertz curve
    cannot bend to). It climbs from :math:`d + a b` at stage 0 to the
    ceiling :math:`a + d`; ``b`` and ``c`` are in (0, 1), and ``d`` in
    [0, 1) with :math:`a + d \\le 1`. Fitted as :class:`GompertzGrowth`.

    Where the data rise from one level to another between two stages, the
    best curve is a step, which no ``b`` a computer can hold quite reaches:
    the fit stops a little below its likelihood. The likelihood-ratio bounds
    are measured from the step's likelihood.

    Examples
    --------
    Reliabilities on the curve with ``a = 0.6``, ``b = 0.2``, ``c = 0.5``
    and ``d = 0.3`` (to four decimals) give those parameters back, and the
    ceiling ``a + d``:

    >>> from surpyval.recurrent import ModifiedGompertzGrowth
    >>> model = ModifiedGompertzGrowth.fit(
    ...     reliability=[0.42, 0.5683, 0.7012, 0.7907, 0.8426, 0.8706, 0.8851],
    ...     stage=[0, 1, 2, 3, 4, 5, 6],
    ... )
    >>> [round(float(p), 3) for p in model.params]
    [0.6, 0.2, 0.5, 0.3]
    >>> round(model.limit, 3)
    0.9
    """

    name = "Modified Gompertz"
    param_names = ("a", "b", "c", "d")
    unit_params = ("a", "b", "c", "d")
    param_bounds = ((0, 1),) * 4

    def _support(self, params: np.ndarray) -> np.ndarray:
        # The ceiling a + d is at most 1.
        return np.array([1 - params[0] - params[3]])

    def _curve(self, params: Any, s: Any) -> Any:
        return params[3] + params[0] * params[1] ** (params[2] ** s)

    def _limit(self, params: Any) -> float:
        return float(params[0] + params[3])

    def _to_params(self, u: Any, data: _Data) -> Any:
        d = _expit(u[3])
        return _np(u).array(
            [(1 - d) * _expit(u[0]), _expit(u[1]), _expit(u[2]), d]
        )

    def _starts(self, data: _Data) -> list[np.ndarray]:
        out = []
        low = float(np.clip(data.reliability.min(), 0.01, 0.95))
        top = float(np.clip(data.reliability.max(), low + 0.01, 0.999))
        for d in (0.01, low * 0.5, low * 0.9):
            for b in (0.01, 0.2, 0.6):
                for c in (0.3, 0.5, 0.8):
                    a = max(top - d, 1e-3)
                    a_frac = min(a / (1 - d), 0.999)
                    out.append(
                        np.array(
                            [_logit(a_frac), _logit(b), _logit(c), _logit(d)]
                        )
                    )
        return out

    def _other_peaks(self, data: _Data) -> list[np.ndarray]:
        out = []
        for floor, top, rise, pace in _gompertz_peaks(data, True):
            a = _inside((top - floor) / (1.0 - floor))
            out.append(
                np.array([_logit(a), *_shape_u(rise, pace), _logit(floor)])
            )
        return out

    def _from_params(self, params: Any, data: _Data) -> np.ndarray:
        a, b, c, d = (float(p) for p in params)
        d = _inside(d)
        return _logit(_inside(np.array([a / (1 - d), b, c, d])))

    def _pin(self, v: Any, r: float, s: Any, data: _Data) -> Any:
        a, b, c = _np(v).exp(v[0]), _expit(v[1]), _expit(v[2])
        d = r - a * b ** (c**s)
        if not (0 <= d < 1 and a + d <= 1):
            return None
        return _np(v).array([a, b, c, d])

    def _unpin(self, params: Any, s: Any, data: _Data) -> Any:
        p = np.asarray(params, dtype=float)
        return np.array([np.log(p[0]), _logit(p[1]), _logit(p[2])])


class CrowAMSAADiscrete_(_GrowthFitter):
    """The AMSAA (Crow) discrete reliability growth tracking model for
    one-shot items (MIL-HDBK-189C, section 6.2.4).

    In plain words: Duane's learning curve counted in trials. The expected
    number of failures in the first ``T`` trials is
    :math:`\\lambda T^\\beta`; with :math:`\\beta < 1` failures thin out as
    testing goes on. The system is tested in configurations, fixes going
    in between them, and configuration ``i`` (trials
    :math:`(T_{i-1}, T_i]`, :math:`N_i` of them) fails on a trial with
    chance

    .. math::
        f_i = \\frac{\\lambda (T_i^\\beta - T_{i-1}^\\beta)}{N_i}.

    ``fit(failures, trials)``: the failures and trials of each
    configuration, in order, by maximum likelihood (the configurations are
    binomial; the handbook's likelihood). Trial-by-trial data are
    configurations of one trial each.

    The handbook's approximate lower bound on the last configuration's
    reliability is :meth:`handbook_lower_bound`.

    Failures that are all in the first configuration, or all in the last,
    have no maximum-likelihood fit (``beta`` runs off to 0, or to
    infinity), and are refused, saying so. All others have one, over the
    parameters that give no configuration a chance of failure above 1. Where
    every trial of a configuration failed the best can be a chance of just 1
    there: then ``maximum`` is ``"verified"``, and the Wald bounds are nan.

    Examples
    --------
    MIL-HDBK-189C's example (table IX): four configurations.

    >>> from surpyval.recurrent import CrowAMSAADiscrete
    >>> model = CrowAMSAADiscrete.fit(
    ...     failures=[5, 3, 4, 4], trials=[14, 19, 15, 20]
    ... )
    >>> [round(float(p), 3) for p in model.params]
    [0.595, 0.78]
    >>> [round(float(r), 3) for r in model.reliability([1, 2, 3, 4])]
    [0.667, 0.766, 0.794, 0.81]
    """

    name = "Crow-AMSAA discrete"
    param_names = ("lambda", "beta")
    param_bounds = ((0, None), (0, None))
    continuous_stage = False
    least_squares = False
    _log_scale = True

    def _ends(self, data: _Data) -> np.ndarray:
        return np.cumsum(data.trials)

    def _config(self, params: Any, start: Any, n: Any) -> Any:
        lam, beta = params[0], params[1]
        start = np.asarray(start, dtype=float)
        # 0 ** beta is 0, but its derivative in beta would be 0 * log 0.
        positive = start > 0
        safe = np.where(positive, start, 1.0)
        before = _np(beta).where(positive, safe**beta, 0.0)
        return 1 - lam * ((start + n) ** beta - before) / n

    def _stage_reliability(self, params: Any, data: _Data) -> Any:
        ends = self._ends(data)
        n = data.trials
        return self._config(params, ends - n, n)

    def _r(self, params: Any, s: Any, data: _Data) -> Any:
        s_ = np.asarray(s, dtype=float)
        k = len(data)
        if np.any(s_ != np.round(s_)) or np.any(s_ < 1) or np.any(s_ > k):
            raise ValueError(
                "stage is the number of a fitted configuration, 1 to "
                f"{k}, got {s!r}: for a new configuration use "
                "next_reliability(trials)."
            )
        idx = s_.astype(int) - 1
        ends = self._ends(data)
        n = data.trials
        return self._config(params, (ends - n)[idx], n[idx])

    def _next(self, params: Any, data: _Data, trials: Any) -> Any:
        n = float(data.trials[-1]) if trials is None else trials
        if not (np.isfinite(n) and n >= 1):
            raise ValueError(f"trials must be 1 or more, got {trials!r}.")
        return self._config(params, float(self._ends(data)[-1]), float(n))

    def _limit(self, params: Any) -> float:
        return 1.0 if params[1] < 1 else 0.0

    def _to_params(self, u: Any, data: _Data) -> Any:
        """``lambda`` and ``beta``, ``lambda`` no greater than gives a
        configuration in which every trial failed a chance of failure of 1.
        (Any success makes a chance of 1 impossible, and such a ``lambda``
        infinitely unlikely.)"""
        if not np.any(data.succ == 0):
            return _np(u).exp(u)
        xp = _np(u)
        return xp.array(
            [xp.exp(xp.minimum(u[0], self._edge(u[1], data))), xp.exp(u[1])]
        )

    def _edge(self, log_beta: Any, data: _Data) -> Any:
        """The log of the greatest ``lambda``: where the chance of failure
        reaches 1 in a configuration in which every trial failed."""
        all_failed = data.succ == 0
        ends = self._ends(data)[all_failed]
        n = data.trials[all_failed]
        xp = _np(log_beta)
        rise = 1.0 - self._config([1.0, xp.exp(log_beta)], ends - n, n)
        return -xp.log(xp.max(rise))

    def _nll_params(self, params: Any, data: _Data) -> Any:
        r = self._stage_reliability(params, data)
        if _np(r).any(r < -1e-12):
            # (a chance of failure above 1: not a model)
            return np.inf
        return _binomial_nll(r, data.succ, data.failures)

    def _fit_mle(
        self, data: _Data
    ) -> tuple[np.ndarray, np.ndarray, str, float | None]:
        """As the other models', but where every trial of some configuration
        failed. The most likely ``lambda`` can then be on the edge, where the
        chance of failure there is 1, and the slope at the best is not 0. So
        the fit is accepted on the ceiling over every ``lambda`` and ``beta``
        (``_stage_proof.prove_configurations``)."""
        if not np.any(data.succ == 0):
            return super()._fit_mle(data)

        def nll(u: np.ndarray) -> float:
            return float(self._nll_u(u, data))

        def on_edge(log_beta: float) -> np.ndarray:
            return np.array([self._edge(log_beta, data), log_beta])

        starts = self._starts(data)
        with np.errstate(all="ignore"):
            grid = [on_edge(v) for v in np.linspace(-7.0, 5.0, 241)]
            values = [nll(u) for u in grid]
            k = int(np.argmin(values))
            res = optimize.minimize_scalar(
                lambda v: nll(on_edge(v)),
                bounds=(grid[max(k - 1, 0)][1], grid[min(k + 1, 240)][1]),
                method="bounded",
                options={"xatol": 1e-12},
            )
            edge = min((on_edge(res.x), grid[k]), key=nll)
        u, gap = min((self._minimise(nll, starts), edge), key=nll), None
        for again in range(3, -1, -1):
            params = np.asarray(self._to_params(u, data), dtype=float)
            gap, better = prove_configurations(
                data.failures, data.trials, params
            )
            if better is None or not again:
                break
            u = self._minimise(nll, [self._from_params(better, data)])
        if gap is None:
            warn_unverified(
                f"The {self.name} fit",
                advice="give more stages, or fit a model with fewer "
                "parameters (LloydLipow has two)",
            )
        if u[0] >= self._edge(u[1], data) - 1e-9:
            # (the slope is not 0 there: the curvature says nothing)
            info = np.full((2, 2), np.nan)
        else:
            info = np.asarray(
                hessian(lambda p: self._nll_params(p, data))(params),
                dtype=float,
            )
        state = reached(gap is not None, proven=gap is not None)
        return params, _inverse(info, self.name), state, gap

    def _from_params(self, params: Any, data: _Data) -> np.ndarray:
        return np.log(np.maximum(np.asarray(params, dtype=float), 1e-300))

    def _starts(self, data: _Data) -> list[np.ndarray]:
        T = float(self._ends(data)[-1])
        F = float(data.failures.sum())
        out = []
        for beta in (0.3, 0.6, 0.8, 1.0, 1.2):
            out.append(np.log([F / T**beta, beta]))
        return out

    def _check_stages(self, s: np.ndarray) -> None:
        pass

    def _check_identified(self, data: _Data) -> None:
        """Refuse failures that are all in the first configuration, or all
        in the last. The failures expected in a configuration are in
        proportion to ``T**beta`` at its end less that at its start, so as
        ``beta`` falls to 0 all of them are in the first, and as it grows
        without bound in the last. Such data are fitted best there, at no
        ``beta``. With a failure after the first and one before the last,
        the likelihood falls to 0 both ways, and it has a maximum."""
        failed = np.flatnonzero(data.failures > 0)
        k = len(data)
        if failed[0] == k - 1:
            where, way = "last", "grows without bound"
            fix = (
                "Failures that come only at the end show no growth: the "
                "chance of failure of that configuration alone is its "
                "failures over its trials."
            )
        elif failed[-1] == 0:
            where, way = "first", "falls to 0"
            fix = (
                "Fit LloydLipow, whose reliability can rise to 1, or give "
                "the reliability that the trials since then demonstrate "
                "(surpyval.test_planning.demonstrated_reliability)."
            )
        else:
            return
        raise NoFiniteMaximumError(
            f"The {self.name} model has no maximum-likelihood fit to these "
            f"data: every failure is in the {where} of the {k} "
            f"configurations, so the likelihood keeps rising as beta {way}. "
            f"{fix}"
        )

    @refuses_surpyval_data_with(_COUNTS_NOT_ROWS, argument="failures")
    def fit(
        self,
        failures: npt.ArrayLike | None = None,
        trials: npt.ArrayLike | None = None,
        stage: npt.ArrayLike | None = None,
        *,
        reliability: npt.ArrayLike | None = None,
        method: str | None = None,
    ) -> DiscreteGrowthModel:
        """Fit the AMSAA discrete model to the ``failures`` and ``trials``
        of each configuration, in order, by maximum likelihood. It takes
        no ``stage`` (its time is the cumulative trials) and no
        ``reliability``; otherwise as the other growth models' ``fit``."""
        if stage is not None:
            raise ValueError(
                "CrowAMSAADiscrete's time is the cumulative number of "
                "trials, from the trials of each configuration: it takes "
                "no stage."
            )
        if reliability is not None:
            raise ValueError(
                "CrowAMSAADiscrete is fitted from the failures and trials "
                "of each configuration, not from reliabilities."
            )
        return super().fit(failures, trials, method=method)

    def _next_where(self, data: _Data, trials: Any) -> Any:
        """The next configuration as ``_pin`` takes it: ``(start, n)``,
        its trials after the last configuration's end."""
        n = float(data.trials[-1]) if trials is None else float(trials)
        return float(self._ends(data)[-1]), n

    def _pin(self, v: Any, r: float, s: Any, data: _Data) -> Any:
        beta = _np(v).exp(v[0])
        if isinstance(s, tuple):
            start, n = s
        else:
            idx = int(s) - 1
            n = float(data.trials[idx])
            start = float(self._ends(data)[idx] - n)
        before = start**beta if start > 0 else 0.0
        lam = (1 - r) * n / ((start + n) ** beta - before)
        return _np(v).array([lam, beta])

    def _unpin(self, params: Any, s: Any, data: _Data) -> Any:
        return np.array([np.log(params[1])])


LloydLipow = LloydLipow_()
GompertzGrowth = GompertzGrowth_()
ModifiedGompertzGrowth = ModifiedGompertzGrowth_()
CrowAMSAADiscrete = CrowAMSAADiscrete_()

#: The fitters by the name ``to_dict`` writes.
_FITTERS: dict[str, _GrowthFitter] = {
    "LloydLipow": LloydLipow,
    "GompertzGrowth": GompertzGrowth,
    "ModifiedGompertzGrowth": ModifiedGompertzGrowth,
    "CrowAMSAADiscrete": CrowAMSAADiscrete,
}
