"""Forecasting failures from where a fleet is now (#581).

A fitted model answers questions about new units; a fleet in service is
made of units that have already survived to their current ages. Each unit
(or cohort of ``n`` identical units) at age :math:`a_i` fails within the
next :math:`h` with the conditional probability

.. math::
    p_i(h) = 1 - R(h \\mid a_i) = \\frac{F(a_i + h) - F(a_i)}{1 - F(a_i)},

with its covariates :math:`Z_i` for a regression model. The number of
failures over the horizon is a sum of independent Bernoulli variables
(binomial for a cohort): a Poisson-binomial variable with mean
:math:`\\sum_i n_i p_i` and variance :math:`\\sum_i n_i p_i (1 - p_i)`,
whose exact distribution gives the prediction interval.

:func:`forecast` is the one entry point, for the univariate models (a
distribution, a non-parametric estimate) and the regression models (with
a covariate row per unit) alike.

A repairable unit is not lost at its failure, and the recurrent-event
models count every failure (#615). For a Poisson process (``HPP``,
``CrowAMSAA``, ``Duane``, ``CoxLewis`` and the proportional-intensity
models) a unit at age :math:`a_i` has a Poisson number of failures over
the next :math:`h`, with mean :math:`\\Lambda(a_i + h) - \\Lambda(a_i)`, and
the fleet's count is Poisson with the sum of those means. For a renewal or
imperfect-repair model (``GeneralizedRenewal``, ``GeneralizedOneRenewal``,
``ARA``, ``ARI``) the future depends on each unit's own history, so each
starts from its current state (its virtual age now, or the intensity
reduction in force), from which the probability of each number of failures
is calculated, or simulated where it cannot be.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.ids import plain_ids
from surpyval.utils.model_data import event_data
from surpyval.utils.rng import as_generator
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

#: The most simulated futures of a renewal model held at once: a fleet with
#: more is simulated a group of units at a time.
_HISTORIES_AT_ONCE = 500_000
#: The most failures of a unit followed in each simulated future.
_MOST_EVENTS = 10_000

__all__ = ["Forecast", "forecast"]

# Elements of the (units x frequencies) characteristic-function matrix
# built at once, so a large fleet is summed in chunks.
_CHUNK = 1_000_000
# The exact distribution costs (units x window) complex logarithms; past
# this many, where the count's variance is large enough for the refined
# normal approximation to be accurate to a fraction of a count at the
# interval's ends, that is used instead.
_EXACT_BUDGET = 4_000_000
_NORMAL_VARIANCE = 100.0
# The most failures expected of a repairable unit for which the chance of
# each number is calculated: the time it takes grows with the square of them,
# and is about 5 seconds at 40.
_MOST_AHEAD = 50.0


class _FitByDefault(str):
    """The default of ``uncertainty``: ``"fit"``, told apart from one asked
    for by name, so that a model of units that fail once, whose forecast
    has no fit's uncertainty, keeps its range without a refusal."""


#: ``uncertainty``'s default: the fit's uncertainty wherever the forecast
#: has it (a repairable fleet's)
FIT_BY_DEFAULT = _FitByDefault("fit")


@dataclass
class Forecast:
    """The failures a fleet is expected to have over a horizon.

    Returned by :func:`forecast`. Each horizon :math:`h_k` (time from
    now) has the expected number of failures in :math:`(0, h_k]`, its
    variance and an equal-tailed prediction interval, and the same for
    the failures in each period :math:`(h_{k-1}, h_k]` (with
    :math:`h_0 = 0`).
    """

    #: The horizons, times from now, increasing.
    horizon: npt.NDArray
    #: ``probability[i, k]``: the chance that a unit of row ``i`` fails
    #: within ``horizon[k]``, given it has survived to its age.
    probability: npt.NDArray
    #: The number of units each row stands for.
    n: npt.NDArray
    #: Expected failures in ``(0, horizon[k]]``.
    expected: npt.NDArray
    #: Their variance, :math:`\\sum_i n_i p_i (1 - p_i)`.
    variance: npt.NDArray
    #: The prediction interval of the count in ``(0, horizon[k]]``: the
    #: ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` quantiles of its exact
    #: (Poisson-binomial) distribution.
    lower: npt.NDArray
    upper: npt.NDArray
    #: Expected failures in each period ``(horizon[k - 1], horizon[k]]``.
    period_expected: npt.NDArray
    #: The prediction interval of each period's count.
    period_lower: npt.NDArray
    period_upper: npt.NDArray
    #: The significance level of the intervals.
    alpha_ci: float
    #: ``per_unit[i, k]``: the expected failures of one unit of row ``i``
    #: within ``horizon[k]``, for a recurrent-event model (where a unit
    #: can fail more than once); ``None`` where each unit fails at most
    #: once, and it is ``probability``.
    per_unit: npt.NDArray | None = None
    #: The labels of the units (the fitted data's items), when they were
    #: taken from the model's data; ``None`` otherwise.
    units: npt.NDArray | None = None
    #: The number of simulated futures per unit behind ``variance`` and
    #: the intervals of a renewal model, where they are not calculated;
    #: ``None`` where they are.
    simulations: int | None = None
    #: Whether the expected numbers are averages over those futures too:
    #: a renewal model whose expected number is not calculated.
    expected_simulated: bool = False
    #: The chance of infinitely many failures in ``(0, horizon[k]]`` under
    #: a renewal model whose failures can pile up (each gap shorter than the
    #: last, so that infinitely many fit in a finite time): ``expected`` and
    #: ``variance`` are then ``inf``, and the interval is still that of the
    #: count. 0 for the other renewal models, ``None`` for the rest. With
    #: the fit's uncertainty it is the share of the futures at the drawn
    #: parameters, so it can be above 0 where ``expected``, which is at the
    #: estimate, is finite.
    infinite: npt.NDArray | None = None
    #: The expected failures in ``(0, horizon[k]]`` given that there are not
    #: infinitely many: ``expected`` where that is finite and ``infinite``
    #: is 0, and ``None`` where that is.
    finite_expected: npt.NDArray | None = None
    #: ``"fit"`` where the variance, the intervals and :attr:`pmf` carry
    #: the uncertainty of the fit's parameters as well as the count's own
    #: (``forecast(..., uncertainty="fit")``); ``None`` where the model
    #: is taken as known.
    uncertainty: str | None = None
    #: With ``uncertainty="fit"``: what works out :attr:`pmf` when it is
    #: first read (it can be long: a wide range runs to many counts).
    _pmf_of: Callable[[], npt.NDArray] | None = field(
        default=None, repr=False, compare=False
    )

    #: The fields that appear only with ``uncertainty="fit"``: left out of
    #: :meth:`to_dict` otherwise, which is then as it was before them.
    _FIT_ONLY = ("uncertainty", "pmf")

    @property
    def pmf(self) -> npt.NDArray | None:
        """With ``uncertainty="fit"``: ``pmf[j]``, the chance of ``j``
        failures in ``(0, horizon[-1]]``, from 0 to where what is left is
        below 1e-12, worked out when first read; ``None`` otherwise."""
        if self._pmf_of is None:
            return None
        kept = self.__dict__.get("_pmf_kept")
        if kept is None:
            kept = np.asarray(self._pmf_of(), dtype=float)
            self.__dict__["_pmf_kept"] = kept
        return kept

    @property
    def unit_expected(self) -> npt.NDArray:
        """``unit_expected[i, k]``: the expected failures of row ``i``
        within ``horizon[k]`` (``n[i] * probability[i, k]``, or ``n[i] *
        per_unit[i, k]`` for a recurrent-event model); sort by the last
        column for the units most at risk."""
        each = self.probability if self.per_unit is None else self.per_unit
        return self.n[:, None] * each

    def to_dict(self) -> dict[str, Any]:
        """
        The forecast as a plain dict of native Python numbers and lists,
        ready for ``json.dumps`` (#666): each field by its name
        (``per_unit``, ``units`` and ``simulations`` are ``None`` where the
        forecast has none).

        Examples
        --------
        >>> import json
        >>> import surpyval as surv
        >>> model = surv.Weibull.from_params([60.0, 1.5])
        >>> result = surv.forecast(model, age=[3, 2], n=[950, 1000], horizon=1)
        >>> d = result.to_dict()
        >>> d["lower"], d["upper"]
        ([5.0], [18.0])
        >>> isinstance(json.dumps(d), str)
        True
        """
        from dataclasses import fields

        from surpyval.serialisation import to_native

        out: dict[str, Any] = {}
        for f in fields(self):
            if f.name == "_pmf_of" or (
                f.name in self._FIT_ONLY and self.uncertainty is None
            ):
                continue
            value = getattr(self, f.name)
            if isinstance(value, np.ndarray):
                value = to_native(value)
            elif isinstance(value, (np.generic, float)):
                value = to_native(value)
            out[f.name] = value
        if self.uncertainty is not None:
            out["pmf"] = to_native(self.pmf)
        return out

    def to_frame(self) -> Any:
        """
        The totals over the horizons as a :class:`pandas.DataFrame`, one
        row per horizon (the index, ``horizon``), with the columns
        ``expected``, ``variance``, ``lower``, ``upper``,
        ``period_expected``, ``period_lower`` and ``period_upper`` (#666).
        Each unit's ``probability`` (or ``per_unit``) is
        :meth:`to_dict`'s.

        Examples
        --------
        >>> import surpyval as surv
        >>> model = surv.Weibull.from_params([60.0, 1.5])
        >>> result = surv.forecast(
        ...     model, age=[3, 2], n=[950, 1000], horizon=[1, 2]
        ... )
        >>> list(result.to_frame().columns)  # doctest: +NORMALIZE_WHITESPACE
        ['expected', 'variance', 'lower', 'upper', 'period_expected',
         'period_lower', 'period_upper']
        """
        import pandas as pd

        columns = [
            "expected",
            "variance",
            "lower",
            "upper",
            "period_expected",
            "period_lower",
            "period_upper",
        ]
        return pd.DataFrame(
            {name: np.asarray(getattr(self, name), float) for name in columns},
            index=pd.Index(np.asarray(self.horizon, float), name="horizon"),
        )

    def __repr__(self) -> str:
        level = 100 * (1 - self.alpha_ci)
        head = (
            "Forecast of failures: {:g} units; {:g}% prediction "
            "intervals".format(float(np.sum(self.n)), level)
        )
        if self.per_unit is not None:
            head += "; every failure counted"
        if self.uncertainty == "fit":
            head += "; with the fit's uncertainty"
        if self.simulations is not None:
            what = "" if self.expected_simulated else "intervals from "
            head += f" ({what}{self.simulations} simulated futures per unit)"
        columns = [
            ("horizon", self.horizon),
            ("expected", self.expected),
            ("lower", self.lower),
            ("upper", self.upper),
            ("in period", self.period_expected),
            ("period lower", self.period_lower),
            ("period upper", self.period_upper),
        ]
        if self.infinite is not None and np.any(self.infinite > 0):
            columns.append(("P(infinitely many)", self.infinite))
            assert self.finite_expected is not None
            columns.append(("expected if not", self.finite_expected))
        cells = [
            [name] + [f"{v:.4g}" for v in values] for name, values in columns
        ]
        widths = [max(len(c) for c in col) for col in cells]
        rows = [
            "  ".join(col[r].rjust(w) for col, w in zip(cells, widths))
            for r in range(len(self.horizon) + 1)
        ]
        return "\n".join([head] + rows)


def forecast(
    model: Any,
    age: npt.ArrayLike | None = None,
    horizon: npt.ArrayLike | None = None,
    Z: Any = None,
    n: npt.ArrayLike | None = None,
    limit: npt.ArrayLike | None = None,
    alpha_ci: float = 0.05,
    *,
    items: int | None = None,
    random_state: Any = None,
    cluster: npt.ArrayLike | None = None,
    uncertainty: str | None = FIT_BY_DEFAULT,
    draws: int | None = None,
) -> Forecast:
    r"""
    Forecast the failures of units in service at their current ages.

    Each unit (or cohort) at age :math:`a_i` that has not failed yet fails
    within the next :math:`h` with probability
    :math:`p_i(h) = 1 - R(a_i + h) / R(a_i)` (the model's conditional
    survival, ``cs``), and the fleet's failures over the horizon are the
    sum: expected :math:`\sum_i n_i p_i`, variance
    :math:`\sum_i n_i p_i (1 - p_i)`, and a prediction interval from
    their exact (Poisson-binomial) distribution. A unit that fails is
    counted once (it is not replaced).

    A forecast is for a fleet over calendar periods. For the distribution
    of the number of events in a period, use ``count`` on a model that has
    it (a Bayesian recurrent-event fit, or :meth:`RenewalModel.count` for
    a new unit).

    A recurrent-event model counts every failure of a repairable unit
    (#615):

    - a Poisson process (``HPP``, ``CrowAMSAA``, ``Duane``,
      ``CoxLewis``; with ``Z``, a proportional-intensity model): a unit at
      age :math:`a_i` has a Poisson number of failures in the next
      :math:`h`, with mean :math:`\mu_i = \Lambda(a_i + h) -
      \Lambda(a_i)`; the fleet's count is Poisson with mean
      :math:`\sum_i n_i \mu_i` (also its variance), and its interval is
      the Poisson one. A ``CauseSpecificNHPP`` is forecast as the sum of
      its causes' processes, failures of every type (its ``forecast``
      method takes one type as ``event``).
    - a renewal or imperfect-repair model (``GeneralizedRenewal``,
      ``GeneralizedOneRenewal``, ``ARA``, ``ARI``): each unit's future
      depends on its own history, and starts from its current state (see
      :meth:`RenewalModel.unit_states
      <surpyval.recurrent.renewal.renewal_model.RenewalModel.unit_states>`).
      The probability of each number of failures of each unit is calculated
      from it, as the model's ``count`` is from new, to about 3e-4; the
      fleet's count is the sum over its units, and its variance and
      interval are those of its distribution. That takes about 0.1 to 2
      seconds a unit, so ``items=`` is there for a large fleet: the variance
      and the intervals are then those of that many simulated futures of
      each unit. So they are, from 10,000, where a unit is expected to have
      more than 50 failures, and for the one model whose counts are not
      calculated (``GeneralizedOneRenewal`` with a discrete lifetime), whose
      expected number is the average over those futures too: the result's
      ``expected_simulated`` is ``True``.

      Under some of these models the failures can pile up: infinitely many
      fit in a finite time. That is so where each gap is shorter than the
      last (``GeneralizedOneRenewal`` with ``q < 0``, and a Kijima II model
      with ``q > 1`` and a hazard that keeps rising), and where the repairs
      let the age reach a lifetime's longest value. However small its chance,
      ``expected`` and ``variance`` are then ``inf``. The interval is still
      that of the count (an end is ``inf`` where infinitely many failures
      are likely enough), ``infinite`` is their chance, and
      ``finite_expected`` the expected number without them. With the fit's
      uncertainty (``uncertainty="fit"``, the default) these two are over the
      futures at the drawn parameters: ``infinite`` can be above 0 where
      ``expected``, at the estimate, is finite.
    - a Poisson process with a shared frailty (a ``SharedFrailtyModel``,
      from ``fit(..., frailty=...)``, or a ``CauseSpecificFrailty``, whose
      items are the clusters, for events of every type): the units of a
      cluster share an unobserved factor on their intensity, so their
      counts are not Poisson. A fitted cluster's frailty is that given its
      history (with a gamma frailty its count ahead is negative binomial),
      a new unit's is the frailty distribution itself; the fleet's count
      is the sum over the clusters, and its interval is that of its
      exact distribution, wider than the Poisson one. With nested
      frailties (``nested=True``) the units differ within their cluster
      too, and the count is mixed over both frailties.

    ``probability`` is then the chance of at least one failure, and
    ``per_unit`` and ``unit_expected`` the expected number.

    Parameters
    ----------
    model : fitted model
        A univariate model (a distribution, a mixture, a non-parametric
        estimate; anything with ``sf(x)``), a regression model (with
        ``sf(x, Z)``), or a recurrent-event model: a Poisson process
        (``ParametricRecurrenceModel``, ``ProportionalIntensityModel``,
        ``CauseSpecificNHPP``) or a renewal model (``RenewalModel``).
    age : array_like, optional
        The current age of each unit or cohort: the time it has survived
        so far, on the model's time scale (for a recurrent-event model,
        its time since new, or since entry), at least 0. Required for a
        univariate or regression model. For a recurrent-event model fitted
        to data it may be left out: the units are then the fitted data's
        items, each
        at the end of its observation (with its own covariates, and for a
        renewal model its own failure history). Ages given to a renewal
        model are those of units with no failure yet.
    horizon : scalar or array_like
        The time ahead to forecast over, or several increasing times
        ahead (the end of each period: ``[1, 2, ..., 12]`` months).
        Required.
    Z : array_like or DataFrame, optional
        The covariates of each unit, for a regression model: one row per
        unit (or a single row for every unit), as its ``sf`` takes them.
        Not taken by a univariate model.
    n : array_like, optional
        The number of units in service at each age (a cohort's
        survivors): one per age, or one for every age; 1 each by
        default.
    limit : scalar or array_like, optional
        An age past which a unit's failures are not counted (the end of
        its warranty, or a planned retirement), one for every unit or one
        each. A unit at or past its limit contributes nothing.
    alpha_ci : float, optional
        The significance level of the prediction intervals (default 0.05,
        a 95% interval).
    items : int, optional
        For a renewal model only: the number of simulated futures of each
        unit the variance and the intervals are read off (see *Simulated
        futures* in the Notes). Keyword only.
    random_state : int or numpy.random.Generator, optional
        The seed of a renewal model's simulated futures and parameter
        draws (see *Simulated futures* in the Notes). Keyword only. Every
        other model's forecast is calculated, with nothing to simulate, so
        it ignores ``random_state`` (it is accepted so that one call serves
        a loop over model types; #666).
    cluster : array_like, optional
        For a shared- or nested-frailty model, with ``age``: the cluster of
        each unit, whose units share a frailty. A label of a fitted
        cluster stands for that cluster, with its history; any other is
        a new cluster. By default each unit is a new cluster of its own.
        Keyword only.
    uncertainty : {'fit', None}, optional
        ``'fit'`` (the default for a repairable fleet): the intervals
        carry the uncertainty of the fitted parameters as well as the
        count's. ``None`` (or ``'none'``): the model is taken as known,
        and the intervals are those of the count alone, narrower than
        they should be (see the Notes); the expected numbers are the same
        either way. Where the fit's uncertainty cannot be had (a model
        built from its parameters or restored without a covariance, a
        penalised fit, a frailty other than gamma, a covariance with no
        standard error), the range is that of the model taken as known,
        with a warning that says so; ``None`` asks for it without the
        warning. A model of units that fail once (a distribution, a
        regression model) has no fit's uncertainty in its forecast: its
        range is that of the model taken as known, and it refuses
        ``'fit'`` given by name.

        For a Poisson process (``ParametricRecurrenceModel``; with ``Z``,
        a ``ProportionalIntensityModel``, whose expected counts carry the
        coefficients' uncertainty too) each expected count ahead
        :math:`\mu` (each horizon's, and each period's on its own) has
        its delta-method standard error :math:`s` on the log scale, from
        the parameters' covariance (for a ``CauseSpecificNHPP``, whose
        causes are fitted apart, :math:`s^2 = \sum_c \mu_c^2 s_c^2 /
        \mu^2` over its causes), and the count is Poisson with a mean
        spread as :math:`\log \mu \sim N(\log \hat\mu, s^2)`: its
        distribution is that mixture, worked out (not simulated) on a
        grid fine enough for the Poisson's own spread. ``expected`` stays
        :math:`\hat\mu`, the fitted expected count; ``variance`` is the
        mixture's; the intervals are its equal-tailed ones, each period's
        of its own count (so they carry how the periods' counts move
        together through the shared parameters); and ``pmf`` is the
        mixture's distribution of the count in ``(0, horizon[-1]]``.
        For a shared gamma frailty (``SharedFrailtyModel`` with
        ``frailty="gamma"``, ``CauseSpecificFrailty``) each cluster's
        count at known parameters is negative binomial as without
        ``uncertainty`` (a fitted cluster's frailty given its history, a
        new one's the frailty distribution),
        and the fit's uncertainty scales every cluster's expected count
        ahead by a common :math:`W`, :math:`\log W \sim N(0, s^2)`, ``s``
        the delta-method standard error of the log of the expected total
        (through the baseline, the frailty variance and each cluster's
        exposure): the count is that mixture of sums of negative
        binomials, each worked out exactly. A fitted cluster with no event
        has its own posterior too (it was watched, and nothing happened);
        only a unit outside the fitted clusters has the frailty
        distribution itself. Nested frailties (``nested=True``) are treated
        alike, with both variances in ``s``. Where :math:`\hat\theta` is
        0, its edge, the delta method does not hold for it: the range is
        then the Poisson process's own, with the baseline's uncertainty,
        and a warning says so; where :math:`\theta` has no standard error
        it is taken as known, with a warning that the range is narrower for
        it. For a
        renewal model (``GeneralizedRenewal``, ``GeneralizedOneRenewal``,
        ``ARA``, ``ARI``) the ranges are then read off simulated futures
        (as they are without the fit's uncertainty where they cannot be
        calculated), simulated in ``draws`` groups, each at its own
        parameters drawn from the fit's normal approximation on the scale
        each parameter's range (``parameter_bounds``) allows, the
        covariance mapped there by the delta method
        (:data:`RENEWAL_DRAW_SCALES`):

        ================  ==========================  =====================
        range             scale                       parameters
        ================  ==========================  =====================
        ``(low, None)``   ``log(x - low)``            ``q`` (low 0 for the
                                                      generalized renewal
                                                      process, -1 for G1);
                                                      a positive lifetime
                                                      or baseline parameter
        ``(None, high)``  ``log(high - x)``           one bounded above
        ``(low, high)``   ``logit((x - low) /         ``rho`` (ARA, ARI)
                          (high - low))``
        ``(None, None)``  ``x``                       a location
        ================  ==========================  =====================

        ``items / draws`` futures a group; the expected numbers stay those
        at the estimate. A restoration parameter held on the edge of its
        range (no standard error) stays there, with a warning. Drawn
        parameters under which a future's failures pile up within the
        horizon count it as infinite, said in a warning with their number:
        the upper end is ``inf`` where their share (``infinite``) passes
        ``alpha_ci / 2``. Checked against refits to data simulated from the fit
        (a generalized renewal process, 90%): with 141 failures seen the range
        held 92% and 91% of the refits' futures 10 and 20 ahead (the
        known-parameter one 78% and 64%); with 6 failures in all it held only
        79% and 71% (the known-parameter one 32% and 17%), as the refits'
        parameters, and so their futures, have far heavier tails than a normal
        approximation. With so few failures use the posterior predictive of a
        Bayesian fit, ``fit_bayes(...).count(duration)``, which carries the
        parameters' whole posterior.
        Keyword only.
    draws : int, optional
        For a renewal model with the fit's uncertainty only: the number of
        parameter draws the ``items`` futures are shared among (see
        *Simulated futures* in the Notes). Keyword only.

    Returns
    -------
    Forecast
        The expected failures in ``(0, h]`` for each horizon ``h``, their
        variance and prediction interval, the same for each period, and
        each unit's probability of failing (``probability``,
        ``unit_expected``).

    Raises
    ------
    ValueError
        If an age, horizon or limit is missing or infinite, an age is
        negative, ``n`` or ``limit`` has neither one value nor one per age,
        the horizons are not positive and increasing, a count is not a
        whole number,
        ``Z`` is given to a univariate model or not given to a regression
        model, or ``alpha_ci`` is not strictly between 0 and 1; if ``age``
        is left out for a model that is not a recurrent-event model fitted
        to data; if ``n`` is given to a renewal model (each unit is
        forecast from its own state: give one age per unit), or ``items``
        to a model that is not one.

    Warns
    -----
    RuntimeWarning
        If the model gives some units a survival of 0 at their age (they
        cannot be in service under it): their probability, and the
        totals, are ``nan``.
    UserWarning
        If a renewal model's expected number of failures is infinite; and if
        the calculation of a renewal model's expected numbers, or of
        its variance and intervals, does not settle: they are then those
        of the simulated futures.

    Notes
    -----
    The units are taken to fail independently given their ages (and
    covariates). A repairable fleet's interval carries the uncertainty of
    the fit by default (``uncertainty="fit"``, the default since 0.36):
    the interval of the model taken as known (``uncertainty=None``) is
    that of the count, not of the model's estimate, and falls short of
    its level, the more the further ahead. Of the 90% intervals of a
    Crow-AMSAA fleet's failures (data sets of 4 to 55 failures, simulated
    and refitted), the model taken as known held 56% to 59% one test
    length ahead and 20% to 22% four ahead, the fit's 94% to 95% and 92%
    to 96%. A forecast of units that fail once takes the model as known.
    Comparing the forecasts of several plausible models shows how much
    the extrapolation depends on the choice.

    With the fit's uncertainty, for an HPP the interval is close to the
    exact prediction interval (given the
    total of the failures seen and to come, those to come are binomial;
    Nelson, 1970): with 3, 10 or 50 failures seen and a time ahead a
    quarter of, equal to or four times that seen, its lower end is up to
    2 failures above the exact one and its upper end up to 1 below. At
    those designs its 90% interval covers the count 90.4% to 98.1% of
    the time (summed exactly over the counts seen and to come), where the
    interval of the model as known covers it 54.7% to 95.1% (the more the
    time ahead exceeds that seen, the less).

    *Simulated futures* (``items``, ``random_state``, ``draws``). Only a
    renewal model's forecast simulates: every other model's is
    calculated, refuses ``items`` and ``draws`` and ignores
    ``random_state``. A renewal model's expected numbers are calculated
    whatever these are. By default (the fit's uncertainty) its variance
    and intervals are read off ``items`` simulated futures of each unit
    (10,000 if not given), shared among ``draws`` parameter draws (1000,
    or ``items`` if fewer; ``draws=items`` gives each future its own),
    all seeded by ``random_state``. A draw costs a few milliseconds
    whatever its futures; 1000 draws leave the variance about 3% from the
    mixture's (it agreed with a 27-point quadrature of calculated
    distributions to 1%), and the upper tail rests on the few draws far
    out, so fewer draws make it shorter. With ``uncertainty=None`` the
    variance and intervals are calculated from each unit's state where
    few failures are ahead, with no simulation, at about 0.1 to 2
    seconds a unit, unless ``items`` is given: that asks for that many
    simulated futures in place of the calculation (``random_state``
    seeds them; ``draws`` is refused, as no parameters are drawn). A
    seeded range of a renewal model is reproducible, but not the one the
    same call gave before the fit's uncertainty became the default. For
    a large fleet the default takes a few seconds for tens of units and
    about half a minute for 500 (on one core); ``items=1000, draws=100``
    gives a rougher range of the same kind in a fraction of that, and
    ``uncertainty=None, items=1000`` is quickest of all, with the
    parameters taken as known.

    The interval is the equal-tailed one of the exact distribution of the
    count (Hong, 2013), so its ends are whole numbers of failures. That
    costs a complex logarithm per unit and count in a window around the
    mean; for a fleet where that passes four million and the count's
    variance is at least 100, the refined normal approximation (Volkova,
    1996) is used instead, which is then within about 1e-4 of the exact
    distribution function (an end can move by one failure).

    Examples
    --------
    A warranty: three monthly shipment cohorts, in service for 3, 2 and 1
    months, with 12-month cover (a warranty table of shipments by return
    period gives the fit's data and the cohorts' ages and survivors:
    :class:`~surpyval.utils.nevada.NevadaTable`, whose ``forecast`` calls
    this):

    >>> import surpyval as surv
    >>> model = surv.Weibull.from_params([60.0, 1.5])
    >>> result = surv.forecast(
    ...     model, age=[3, 2, 1], n=[950, 1000, 1000],
    ...     horizon=[1, 2, 3], limit=12,
    ... )
    >>> print(result)
    Forecast of failures: 2950 units; 95% prediction intervals
    horizon  expected  lower  upper  in period  period lower  period upper
          1     14.72      8     23      14.72             8            23
          2     32.21     22     44      17.49            10            26
          3     51.98     38     66      19.77            12            29

    A fleet with covariates: each unit's own age and covariate row.

    >>> import numpy as np
    >>> from surpyval import Weibull, WeibullPH
    >>> np.random.seed(1)
    >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
    >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
    >>> ph = WeibullPH.fit(x, Z)
    >>> fleet = surv.forecast(ph, age=[2.0, 5.0, 8.0], Z=[[0], [1], [1]],
    ...                       horizon=1.0)
    >>> fleet.probability.round(4)
    array([[0.0638],
           [0.2393],
           [0.3157]])
    >>> fleet.expected.round(4)
    array([0.6187])

    A repairable fleet under a Crow-AMSAA process: every failure in the
    next 100 hours of three systems at 200, 500 and 900 hours. A model
    given by its parameters has no fit's uncertainty to carry:
    ``uncertainty=None`` takes them as known without a warning.

    >>> from surpyval.recurrent import CrowAMSAA
    >>> nhpp = CrowAMSAA.from_params([50.0, 1.3])
    >>> repairs = surv.forecast(nhpp, age=[200.0, 500.0, 900.0],
    ...                         horizon=100.0, uncertainty=None)
    >>> repairs.per_unit.round(3)
    array([[4.208],
           [5.337],
           [6.289]])
    >>> repairs.expected.round(3), repairs.lower, repairs.upper
    (array([15.833]), array([9.]), array([24.]))
    """
    check_alpha_ci(alpha_ci)
    h = _horizons(horizon)
    kind = _recurrent_kind(model)
    if draws is not None and kind != "renewal":
        raise ValueError(
            "draws sets how many parameter draws a renewal model's "
            "simulated futures are shared among with uncertainty='fit'; "
            "this forecast draws no parameters (its fit's uncertainty, "
            "where it has one, is calculated), so leave draws out"
        )
    if draws is not None and _known_asked(uncertainty):
        raise ValueError(
            "draws sets how many parameter draws the simulated futures are "
            "shared among with uncertainty='fit'; with uncertainty=None the "
            "parameters are taken as known and none are drawn, so leave "
            "draws out (or give items= for more futures)"
        )
    uncertainty, known_why = _resolve_uncertainty(model, kind, uncertainty)
    # random_state is ignored where the forecast is exact (#666): a loop
    # over model types passes it to every one.
    if kind != "renewal" and items is not None:
        raise ValueError(
            "items sets the number of simulated futures of a renewal "
            "model's forecast; this model's forecast is exact, so there is "
            "nothing to simulate"
        )
    if kind not in ("frailty", "nested") and cluster is not None:
        raise ValueError(
            "cluster names the units that share a frailty, for a "
            "shared- or nested-frailty model's forecast (a fit with "
            "frailty=...); "
            "this model has no frailty"
        )
    if kind is not None:
        if kind == "renewal":
            result = _renewal_forecast(
                model,
                age,
                h,
                Z,
                n,
                limit,
                alpha_ci,
                items,
                random_state,
                uncertainty,
                draws,
            )
        elif kind == "nested":
            if n is not None:
                raise ValueError(_NO_N.format("a nested-frailty"))
            result = nested_forecast(
                model,
                age,
                h,
                Z,
                limit,
                alpha_ci,
                cluster,
                uncertainty=uncertainty,
            )
        elif kind == "frailty":
            result = _frailty_forecast(
                model, age, h, Z, n, limit, alpha_ci, cluster, uncertainty
            )
        else:
            result = _intensity_forecast(
                model, age, h, Z, n, limit, alpha_ci, uncertainty
            )
        if known_why is not None:
            # (once the forecast is made: a call refused for its input
            # says only that)
            _warn_known(known_why)
        return result
    if age is None:
        raise ValueError(
            "age is required: the current age of each unit or cohort (only "
            "a recurrent-event model fitted to data takes its units from "
            "the data)"
        )
    age_arr = _ages(age)
    k = age_arr.size
    counts = _counts(n, k)
    end_limit = _limits(limit, k)
    regression = _takes_covariates(model)
    if regression and Z is None:
        raise ValueError(
            "This is a regression model: give the covariates of each unit "
            "as Z (one row per unit, or a single row for every unit)"
        )
    if not regression and Z is not None:
        raise ValueError(
            "This model takes no covariates, so Z cannot be used; it "
            "forecasts every unit from its age alone"
        )
    prob = np.empty((k, h.size))
    for j, hj in enumerate(h):
        prob[:, j] = _failure_probability(
            model, age_arr, hj, end_limit, Z, regression
        )
    undefined = np.isnan(prob).any(axis=1)
    if undefined.any():
        warnings.warn(
            "{} of the {} units have a survival of 0 at their age under "
            "this model, so their chance of failing is undefined (nan) and "
            "so are the totals. The model says no unit survives to those "
            "ages: check the ages are on the model's time scale, or the "
            "model's fit in its tail.".format(int(undefined.sum()), k),
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    period = np.diff(np.column_stack([np.zeros(k), prob]), axis=1)
    level = (alpha_ci / 2, 1 - alpha_ci / 2)
    cum = [_count_summary(prob[:, j], counts, level) for j in range(h.size)]
    per = [_count_summary(period[:, j], counts, level) for j in range(h.size)]
    return Forecast(
        horizon=h,
        probability=prob,
        n=counts,
        expected=np.array([c[0] for c in cum]),
        variance=np.array([c[1] for c in cum]),
        lower=np.array([c[2] for c in cum]),
        upper=np.array([c[3] for c in cum]),
        period_expected=np.array([c[0] for c in per]),
        period_lower=np.array([c[2] for c in per]),
        period_upper=np.array([c[3] for c in per]),
        alpha_ci=float(alpha_ci),
    )


def _finite(values: Any, name: str) -> npt.NDArray:
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "{} must be finite numbers; got {}".format(
                name, arr.reshape(-1)[~np.isfinite(arr.reshape(-1))][:5]
            )
        )
    return arr


def _horizons(horizon: Any) -> npt.NDArray:
    """The horizons as positive, increasing times ahead."""
    if horizon is None:
        raise ValueError(
            "horizon is required: the time ahead to forecast over, or "
            "several increasing times ahead"
        )
    h = _finite(horizon, "horizon").reshape(-1)
    if h.size == 0 or np.any(h <= 0) or np.any(np.diff(h) <= 0):
        raise ValueError(
            "horizon must be positive times ahead, increasing; got "
            "{}".format(h.tolist())
        )
    return h


def _ages(age: Any) -> npt.NDArray:
    """The ages as a 1-D array: finite and at least 0, for every model
    type (the renewal models refused a negative age; the others read it
    as an age before new, or returned nan, #659)."""
    ages = _finite(age, "age").reshape(-1)
    if np.any(ages < 0):
        raise ValueError(
            "age must be finite times of at least 0 (each unit's time "
            "since new, or since entry, on the model's time scale); got "
            "{}".format(ages[ages < 0][:5])
        )
    return ages


def _per_unit(values: Any, k: int, name: str) -> npt.NDArray:
    """``values`` (finite) as one per unit: a scalar, or one per age."""
    arr = _finite(values, name).reshape(-1)
    if arr.size not in (1, k):
        raise ValueError(
            "{} must be one value for every unit or one per age ({} "
            "ages); got {} values".format(name, k, arr.size)
        )
    return np.broadcast_to(arr, (k,)).astype(float)


def _counts(n: Any, k: int) -> npt.NDArray:
    if n is None:
        return np.ones(k)
    counts = _per_unit(n, k, "n")
    if np.any(counts < 0) or np.any(counts != np.round(counts)):
        raise ValueError(
            "n must be whole numbers of units, at least 0; got "
            "{}".format(counts[(counts < 0) | (counts != np.round(counts))])
        )
    return counts


def _recurrent_kind(model: Any) -> str | None:
    """``"renewal"`` for a renewal model, ``"intensity"`` for a Poisson
    process (plain or proportional intensity), ``"frailty"`` for one with
    a shared frailty, ``"nested"`` for one with nested frailties, else
    ``None``."""
    from surpyval.recurrent.competing_risks.parametric import (
        CauseSpecificNHPP,
    )
    from surpyval.recurrent.competing_risks.regression import (
        CauseSpecificFrailty,
        CauseSpecificProportionalIntensity,
        cause_specific_frailty,
    )
    from surpyval.recurrent.nested_frailty import NestedFrailtyModel
    from surpyval.recurrent.parametric.parametric_recurrence import (
        ParametricRecurrenceModel,
    )
    from surpyval.recurrent.regression.proportional_intensity import (
        ProportionalIntensityModel,
    )
    from surpyval.recurrent.renewal.renewal_model import RenewalModel
    from surpyval.recurrent.shared_frailty import SharedFrailtyModel

    if isinstance(model, NestedFrailtyModel):
        return "nested"
    if isinstance(
        model,
        (
            SharedFrailtyModel,
            CauseSpecificFrailty,
            cause_specific_frailty.FrailtyEvents,
        ),
    ):
        return "frailty"
    if isinstance(model, CauseSpecificProportionalIntensity):
        # Several event types with covariates: not forecast yet. The
        # model's own refusal says what to use instead.
        model.forecast()
    if isinstance(model, RenewalModel):
        return "renewal"
    if isinstance(
        model,
        (
            ParametricRecurrenceModel,
            ProportionalIntensityModel,
            CauseSpecificNHPP,
        ),
    ):
        return "intensity"
    return None


def _limits(limit: Any, k: int) -> npt.NDArray:
    if limit is None:
        return np.full(k, np.inf)
    return _per_unit(limit, k, "limit")


def _poisson_summary(
    mean: npt.NDArray, level: tuple[float, float]
) -> tuple[npt.NDArray, npt.NDArray]:
    """The equal-tailed interval of Poisson counts with means ``mean``."""
    from scipy.stats import poisson

    ends = [np.asarray(poisson.ppf(q, mean), dtype=float) for q in level]
    # A mean of 0 has no failures: ppf is nan at a zero mean in old scipy.
    return tuple(np.where(mean > 0, e, 0.0) for e in ends)  # type: ignore


def _warn_beyond(model: Any, latest: np.ndarray) -> None:
    """What a forecast to the ages ``latest`` rests on, where the model's
    process has something to say of it (``SplineNHPP``). (The total over
    causes has no one process, and the constant rate nothing to say.)"""
    warn = getattr(getattr(model, "dist", None), "_warn_beyond", None)
    if warn is not None:
        warn(latest)


def _warn_known(reason: str) -> None:
    """The one warning of a forecast whose range takes the parameters as
    known though the fit's uncertainty was asked for (by default)."""
    reason = reason.strip()
    if not reason.endswith("."):
        reason += "."
    warnings.warn(
        "The forecast's range takes the parameters as known, as "
        "uncertainty=None does, so it leaves out the fit's uncertainty and "
        f"is narrower than one that carried it. {reason} Pass "
        "uncertainty=None to ask for this range without the warning.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _no_covariance(error: Exception) -> str:
    """The reason :func:`_warn_known` gives for a model whose covariance
    is refused with ``error``."""
    return f"The model has no covariance: {error}"


def _fit_available(model: Any, kind: str) -> str | None:
    """Why the forecast of ``model`` (a repairable fleet's, of ``kind``)
    cannot carry the fit's uncertainty, or ``None`` where it can."""
    if kind == "frailty" and callable(getattr(model, "_superposed", None)):
        # A frailty shared by several event types: events of every type
        model = model._superposed()
    if kind == "frailty" and model.family != "gamma":
        return (
            f"Its frailty is {model.family!r}, and the fit's uncertainty is "
            "built for a shared gamma frailty, whose clusters' counts are "
            "negative binomial in closed form: refit with frailty='gamma' "
            "for a range with it."
        )
    if kind in ("frailty", "nested") and getattr(model, "_lik", None) is None:
        return (
            "The model was restored without its data, from which each "
            "fitted cluster's exposure at other parameters is worked out: "
            "forecast with the fitted model for a range with it."
        )
    causes = getattr(model, "models", None)
    fits = list(causes.values()) if isinstance(causes, dict) else [model]
    for fit in fits:
        try:
            fit._check_inference()
        except ValueError as error:
            return _no_covariance(error)
    return None


def _known_asked(uncertainty: Any) -> bool:
    """Whether ``uncertainty`` asks for the parameters taken as known:
    ``None``, or ``"none"`` by name."""
    return uncertainty is None or (
        isinstance(uncertainty, str)
        and uncertainty is not FIT_BY_DEFAULT
        and uncertainty.lower() == "none"
    )


def _resolve_uncertainty(
    model: Any, kind: str | None, uncertainty: Any
) -> tuple[str | None, str | None]:
    """The ``uncertainty`` the forecast of ``model`` gives, ``"fit"`` or
    ``None`` (the parameters as known), and why it is ``None`` where the
    fit's was asked for (for the warning, :func:`_warn_known`). ``None``
    (or ``"none"``) asks for the latter; ``"fit"`` for the former, which a
    model of units that fail once refuses by name and keeps its range by
    default, and a repairable fleet's that cannot have it gives the
    latter, saying why."""
    by_default = uncertainty is FIT_BY_DEFAULT
    if _known_asked(uncertainty):
        return None, None
    if uncertainty != "fit":
        raise ValueError(
            "uncertainty must be 'fit' (the default: the ranges carry the "
            "fitted parameters' uncertainty as well as the count's) or "
            "None (the parameters taken as known); got {!r}".format(
                uncertainty
            )
        )
    if kind is None:
        if by_default:
            return None, None
        raise ValueError(
            "uncertainty='fit' is built for a repairable fleet's forecast "
            "(a Poisson process, with or without covariates or several "
            "causes, a shared gamma frailty, a renewal model); this model's "
            "units fail once, and its forecast takes the model as known. "
            "Use uncertainty=None, and read its intervals as narrower than "
            "ones that carried the fit."
        )
    reason = _fit_available(model, kind)
    return ("fit", None) if reason is None else (None, reason)


def _intensity_forecast(
    model: Any,
    age: Any,
    h: npt.NDArray,
    Z: Any,
    n: Any,
    limit: Any,
    alpha_ci: float,
    uncertainty: str | None = None,
) -> Forecast:
    """:func:`forecast` for a Poisson process: every failure counted."""
    from surpyval.recurrent.regression.proportional_intensity import (
        ProportionalIntensityModel,
    )

    regression = isinstance(model, ProportionalIntensityModel)
    causes = None
    if callable(getattr(model, "_superposed", None)):
        # A cause-specific model: events of every type, the sum of its
        # independent Poisson processes, which is one too.
        causes = list(model.models.values())
        model = model._superposed()
    units = None
    if age is None:
        data = event_data(model)
        if data is None or getattr(data, "window_map", None) is not None:
            raise ValueError(
                "age is required: this model carries no data to take the "
                "units from (built from parameters, restored, or fitted to "
                "gapped observation)"
            )
        if Z is not None:
            raise ValueError(
                "With age left out the units are the fitted data's items, "
                "with their own covariates; give Z only with age"
            )
        first, _ = data.item_rows()
        _, age_arr = data.item_observation_windows()
        age_arr = np.asarray(age_arr, dtype=float)
        units = np.asarray(data.ids)
        if regression:
            Z = np.asarray(data.Z, dtype=float)[first]
    else:
        age_arr = _ages(age)
    k = age_arr.size
    counts = _counts(n, k)
    end_limit = _limits(limit, k)
    if regression and Z is None:
        raise ValueError(
            "This is a regression model: give the covariates of each unit "
            "as Z (one row per unit, or a single row for every unit)"
        )
    if not regression and Z is not None:
        raise ValueError(
            "This model takes no covariates, so Z cannot be used; it "
            "forecasts every unit from its age alone"
        )
    args: tuple = ()
    if regression:
        Z_arr = np.asarray(Z, dtype=float)
        Z_arr = Z_arr.reshape(1, -1) if Z_arr.ndim < 2 else Z_arr
        args = (np.broadcast_to(Z_arr, (k, Z_arr.shape[1])),)
    _warn_beyond(model, np.minimum(age_arr + h[-1], end_limit))
    start = np.asarray(model.cif(age_arr, *args), dtype=float)
    mean = np.empty((k, h.size))
    for j, hj in enumerate(h):
        span = np.clip(np.minimum(age_arr + hj, end_limit) - age_arr, 0, None)
        end = np.asarray(model.cif(age_arr + span, *args), dtype=float)
        mean[:, j] = np.where(span > 0, end - start, 0.0)
    period = np.diff(np.column_stack([np.zeros(k), mean]), axis=1)
    level = (alpha_ci / 2, 1 - alpha_ci / 2)
    total = counts @ mean
    period_total = counts @ period
    lower, upper = _poisson_summary(total, level)
    period_lower, period_upper = _poisson_summary(period_total, level)
    variance = total.copy()
    pmf: Callable[[], npt.NDArray] | None = None
    if uncertainty == "fit":
        try:
            (
                variance,
                lower,
                upper,
                period_lower,
                period_upper,
                pmf,
            ) = _fit_mixed(
                model,
                age_arr,
                counts,
                end_limit,
                h,
                level,
                Z=args[0] if regression else None,
                causes=causes,
            )
        except _NoFitRange as error:
            _warn_known(str(error))
            uncertainty = None
    return Forecast(
        horizon=h,
        probability=-np.expm1(-mean),
        n=counts,
        expected=total,
        variance=variance,
        lower=lower,
        upper=upper,
        period_expected=period_total,
        period_lower=period_lower,
        period_upper=period_upper,
        alpha_ci=float(alpha_ci),
        per_unit=mean,
        units=units,
        uncertainty=uncertainty,
        _pmf_of=pmf,
    )


class _NoFitRange(ValueError):
    """Raised where a forecast's range cannot carry the fit's uncertainty
    (no covariance, a family without it, a covariance with no standard
    error, ...): :func:`forecast` then gives the range at known
    parameters, with one warning that says why and what to use."""


def _held_covariance(model: Any, estimate: npt.NDArray) -> npt.NDArray:
    """The fit's covariance, refused (:class:`_NoFitRange`) where it has
    none, with an aliased coefficient (``nan`` in the estimate, taken as 0
    by the predictions) held as known."""
    try:
        cov = np.array(model.covariance(), dtype=float)
    except ValueError as error:
        raise _NoFitRange(_no_covariance(error)) from None
    aliased = np.isnan(estimate)
    return np.where(aliased[:, None] | aliased[None, :], 0.0, cov)


def _log_means(
    model: Any,
    start: npt.NDArray,
    ahead: npt.NDArray,
    weight: npt.NDArray,
    Z: npt.NDArray | None,
    shape: tuple[int, int, int],
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(log mu, its delta-method se)`` of each horizon's expected count
    and then each period's: the sum over units of ``exp(weight)`` (the log
    of each row's count of units) times the failures expected from
    ``start`` over ``ahead`` (flat, unit by unit), at the fitted
    parameters and as a function of them, for a Poisson process (its
    ``_log_gained``) or one with covariates ``Z`` (its baseline's
    cumulative intensity times ``exp(Z beta)``)."""
    from scipy.special import logsumexp

    from surpyval.utils.linalg import delta_method_se

    twice, k, m = shape
    estimate = np.asarray(model._mle, dtype=float)
    if Z is None:
        log_gained = model._log_gained(start, ahead)
    else:
        base = len(np.atleast_1d(model.params))
        rows = np.repeat(np.asarray(Z, dtype=float), m, axis=0)
        rows = np.concatenate([rows, rows])

        def log_gained(params: npt.NDArray) -> npt.NDArray:
            own = np.nan_to_num(params, nan=0.0)
            with np.errstate(all="ignore"):
                gained = np.asarray(
                    model.dist.cif(start + ahead, *own[:base]), dtype=float
                ) - np.asarray(model.dist.cif(start, *own[:base]), dtype=float)
                return np.log(gained) + rows @ own[base:]

    def log_mu(params: npt.NDArray) -> npt.NDArray:
        gained = np.asarray(log_gained(params), float).reshape(twice, k, m)
        with np.errstate(invalid="ignore"):
            return logsumexp(weight + gained, axis=1).reshape(-1)

    cov = _held_covariance(model, estimate)
    at = np.nan_to_num(estimate, nan=0.0)
    centre = log_mu(at)
    with np.errstate(all="ignore"):
        se = delta_method_se(log_mu, at, cov, True)
    bad = np.isfinite(centre) & ~(np.isfinite(se) & (se >= 0))
    if bad.any():
        raise _NoFitRange(
            "The fit's covariance gives no standard error for {} of the "
            "expected counts (it is not finite: see model.covariance())."
            "".format(int(bad.sum()))
        )
    return centre, se


def _fit_mixed(
    model: Any,
    age: npt.NDArray,
    counts: npt.NDArray,
    end_limit: npt.NDArray,
    h: npt.NDArray,
    level: tuple[float, float],
    Z: npt.NDArray | None = None,
    causes: list | None = None,
) -> tuple:
    """``forecast(..., uncertainty="fit")`` for a Poisson process: the
    variance and intervals of each horizon's count and each period's, and
    the distribution of the last horizon's, each count Poisson with a
    mean :math:`\\mu(\\theta)` whose log is normal about its estimate,
    with its delta-method standard error. A process with covariates
    (``Z``, one row a unit) has them in it; one of several independent
    causes (``causes``, each a fitted process) has the sum of theirs, its
    variance the sum of theirs, :math:`s^2 = \\sum_c \\mu_c^2 s_c^2 /
    \\mu^2`."""
    k, m = age.size, h.size
    # Each unit's time counted to each horizon (0 past its limit)
    span = np.clip(np.minimum(age[:, None] + h, end_limit[:, None]), 0, None)
    span = np.clip(span - age[:, None], 0, None)
    before = np.column_stack([np.zeros(k), span[:, :-1]])
    start = np.concatenate(
        [np.repeat(age, m), (age[:, None] + before).reshape(-1)]
    )
    ahead = np.concatenate([span.reshape(-1), (span - before).reshape(-1)])
    with np.errstate(divide="ignore"):
        weight = np.log(counts)[None, :, None]
    shape = (2, k, m)
    if causes is None:
        centre, se = _log_means(model, start, ahead, weight, Z, shape)
    else:
        parts = [
            _log_means(cause, start, ahead, weight, None, shape)
            for cause in causes
        ]
        means = np.array([np.exp(c) for c, _ in parts])
        spread = np.array([np.exp(c) * s for c, s in parts])
        total = means.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            centre = np.log(total)
            se = np.where(
                total > 0, np.sqrt(np.sum(spread**2, axis=0)) / total, 0.0
            )
    out = [_mixed_poisson_summary(c, s, level) for c, s in zip(centre, se)]
    variance = np.array([o[0] for o in out[:m]])
    lower = np.array([o[1] for o in out[:m]])
    upper = np.array([o[2] for o in out[:m]])
    period_lower = np.array([o[1] for o in out[m:]])
    period_upper = np.array([o[2] for o in out[m:]])
    last, last_se = float(centre[m - 1]), float(se[m - 1])

    def pmf() -> npt.NDArray:
        return _mixed_poisson_pmf(last, last_se)

    return variance, lower, upper, period_lower, period_upper, pmf


#: The mixtures' grid on the standard normal: to 8.5 standard deviations
#: (the mass past it is below 2e-17) at a step of 0.1, where the
#: Poisson's own spread on that scale, 1 / (s sqrt(j + 1)), is at least
#: four steps (s sqrt(j + 1) <= _GRID_SWITCH)
_GRID_END = 8.5
_GRID_STEP = 0.1
_GRID_SWITCH = 2.5
#: Past the switch the count's distribution function is read off the
#: gamma whose tail it is, on a grid of the log of that gamma: from 15 of
#: its standard deviations below its mode to 10 above, at 0.4 of one (the
#: normal's scale there is at least 2.5 of them: the trapezoid rule's
#: error is then below 1e-16)
_GAMMA_BELOW, _GAMMA_ABOVE, _GAMMA_STEPS = 15.0, 10.0, 64
#: The step of a frailty forecast's mixture: at most 0.5 (the trapezoid
#: rule's error on the normal is then below 1e-30) and at most a quarter
#: of the count's own spread at known parameters, on the scale of log W
_MIXTURE_STEP = 0.5
#: A frailty mixture's count runs to where W's normal has 1e-12 left
_W_TAIL = 7.1
#: Beyond this many operations (grid points x clusters x counts) a
#: frailty mixture is refused, saying why (a few tens of seconds)
_MIXTURE_WORK = 2e9
#: The pmf of the total runs to where what is left is below this
_TAIL = 1e-12


def _mixed_poisson_cdf(
    j: npt.ArrayLike, log_mu: float, se: float
) -> npt.NDArray:
    """:math:`P(N \\le j)` for each count ``j``, ``N`` Poisson with a mean
    :math:`\\mu`, :math:`\\log \\mu \\sim N(` ``log_mu``, ``se``
    :math:`^2)`.

    It is :math:`E[Q(j + 1, \\mu)]`, ``Q`` the regularised upper incomplete
    gamma: the chance that a Gamma(:math:`j + 1`) variable :math:`G`
    exceeds :math:`\\mu`. Where :math:`s \\sqrt{j + 1}` is at most 2.5 the
    expectation is taken over :math:`\\log \\mu`, by the trapezoid rule on
    the standard normal at a step of 0.1 (at least four to the width of
    the Poisson's fall there). Past that it is taken over :math:`G` instead,
    :math:`E[\\Phi((\\log G - \\log \\hat\\mu) / s)]`, on a grid of
    :math:`\\log G` (whose spread, :math:`1 / \\sqrt{j + 1}`, is then the
    narrower), to 15 of its standard deviations below its mode and 10
    above, at 0.4 of one: :math:`\\Phi` changes on the scale :math:`s`,
    at least 6 steps. Both rules converge geometrically for these smooth
    integrands (the trapezoid rule's error falls as
    :math:`e^{-2 \\pi w / h}`, ``w`` the scale and ``h`` the step)."""
    from scipy.special import gammaincc, gammaln, ndtr

    j = np.atleast_1d(np.asarray(j, dtype=float))
    out = np.empty(j.size)
    narrow = se * np.sqrt(j + 1.0) <= _GRID_SWITCH
    if narrow.any():
        z = np.arange(-_GRID_END, _GRID_END + 0.5 * _GRID_STEP, _GRID_STEP)
        w = np.exp(-0.5 * z**2)
        w /= w.sum()
        mu = np.exp(log_mu + se * z)
        rows = np.flatnonzero(narrow)
        for at in range(0, rows.size, 4096):
            block = rows[at : at + 4096]
            out[block] = gammaincc(j[block, None] + 1.0, mu[None, :]) @ w
    wide = np.flatnonzero(~narrow)
    if wide.size:
        t = np.linspace(-_GAMMA_BELOW, _GAMMA_ABOVE, _GAMMA_STEPS + 1)
        for at in range(0, wide.size, 4096):
            block = wide[at : at + 4096]
            shape = j[block, None] + 1.0
            u = np.log(shape) + t[None, :] / np.sqrt(shape)
            log_density = shape * u - np.exp(u) - gammaln(shape)
            weight = np.exp(log_density - log_density.max(axis=1)[:, None])
            weight /= weight.sum(axis=1)[:, None]
            out[block] = np.sum(weight * ndtr((u - log_mu) / se), axis=1)
    return np.clip(out, 0.0, 1.0)


def _mixed_poisson_summary(
    log_mu: float, se: float, level: tuple[float, float], pmf: bool = False
) -> tuple[float, float, float, npt.NDArray | None]:
    """``(variance, lower, upper, pmf)`` of a count that is Poisson with a
    mean :math:`\\mu`, :math:`\\log \\mu \\sim N(` ``log_mu``, ``se``
    :math:`^2)`: the mixture's variance (in closed form, :math:`E[\\mu] +
    \\mathrm{Var}[\\mu]` of the log-normal), its equal-tailed interval at
    ``level`` (the least counts whose distribution function reaches each,
    by bisection on :func:`_mixed_poisson_cdf`) and, with ``pmf``, its
    distribution from 0 to where what is left is below 1e-12."""
    if not np.isfinite(log_mu):
        # no exposure ahead: no failure, whatever the parameters
        return 0.0, 0.0, 0.0, (np.ones(1) if pmf else None)
    first = float(np.exp(log_mu + 0.5 * se**2))
    variance = first + first**2 * float(np.expm1(se**2))

    ends = [float(_least_count(log_mu, se, q)) for q in level]
    dist = _mixed_poisson_pmf(log_mu, se) if pmf else None
    return variance, ends[0], ends[1], dist


def _least_count(log_mu: float, se: float, q: float) -> int:
    """The least count whose mixed distribution function reaches ``q``."""
    hi = 1
    while _mixed_poisson_cdf(hi, log_mu, se)[0] < q:
        hi *= 2
    lo = -1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _mixed_poisson_cdf(mid, log_mu, se)[0] >= q:
            hi = mid
        else:
            lo = mid
    return hi


def _mixed_poisson_pmf(log_mu: float, se: float) -> npt.NDArray:
    """The distribution of :func:`_mixed_poisson_summary`'s count, from 0
    to where what is left is below 1e-12."""
    if not np.isfinite(log_mu):
        return np.ones(1)
    top = _least_count(log_mu, se, 1.0 - _TAIL)
    cdf = _mixed_poisson_cdf(np.arange(top + 1), log_mu, se)
    return np.diff(cdf, prepend=0.0)


#: Why a frailty forecast takes no counts of units.
_NO_N = (
    "n is not taken for {} model: units that share a frailty are named by "
    "cluster, and each other unit has its own, so give one age per unit"
)


def _convolved(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """The distribution of the sum of two counts with probabilities ``a``
    and ``b`` on ``0 .. len - 1``, on the same range (exact there: a sum
    in the range has both its parts in it)."""
    from scipy.signal import fftconvolve

    if a.size * b.size <= 250_000:
        out = np.convolve(a, b)
    else:
        out = fftconvolve(a, b)
    return np.clip(out[: a.size], 0.0, None)


def _frailty_count_summary(
    model: Any,
    events: npt.NDArray,
    exposure: npt.NDArray,
    ahead: npt.NDArray,
    level: tuple[float, float],
) -> tuple[float, float, float, float]:
    """The mean, variance and equal-tailed interval of the number of
    failures of clusters with ``events`` so far over a cumulative
    intensity ``exposure`` (at frailty 1), over a time ahead in which
    their cumulative intensities are ``ahead``: the sum of independent
    mixed-Poisson counts."""
    from scipy.special import gammaln

    from surpyval.recurrent.shared_frailty import (
        frailty_moments,
        mixed_poisson_log_moment,
    )

    theta, family = model.theta, model.family
    m1, v = frailty_moments(events, exposure, theta, family)
    mean = float(np.sum(ahead * m1))
    variance = float(np.sum(ahead * m1 + ahead**2 * v))
    if not (np.isfinite(mean) and np.isfinite(variance)):
        return mean, variance, np.nan, np.nan
    active = ahead > 0
    if not active.any():
        return mean, variance, 0.0, 0.0
    base = mixed_poisson_log_moment(
        events[active], exposure[active], theta, family
    )
    size = int(np.ceil(mean + 12.0 * np.sqrt(variance))) + 30
    while True:
        k = np.arange(size + 1, dtype=float)
        total = None
        for g, (n_g, a_g, m_g) in enumerate(
            zip(events[active], exposure[active], ahead[active])
        ):
            with np.errstate(over="ignore", under="ignore"):
                pmf = np.exp(
                    k * np.log(m_g)
                    - gammaln(k + 1)
                    + mixed_poisson_log_moment(
                        n_g + k, a_g + m_g, theta, family
                    )
                    - base[g]
                )
            total = pmf if total is None else _convolved(total, pmf)
        assert total is not None
        cdf = np.cumsum(total)
        if cdf[-1] >= level[1] + 0.5 * (1.0 - level[1]) or size > 2**24:
            break
        size *= 2
    ends = [float(np.searchsorted(cdf, q - 1e-12, side="left")) for q in level]
    return mean, variance, min(ends[0], size), min(ends[1], size)


def _frailty_units(
    model: Any,
    age: Any,
    h: npt.NDArray,
    Z: Any,
    limit: Any,
    cluster: Any,
) -> tuple:
    """What a forecast with a frailty reads of its units: their ids (``None``
    for new ones), each one's cluster, the fitted item each is (``None`` for
    new ones), their cumulative intensities at frailty 1 to each horizon
    and over each period, and their ages, limits and covariates."""
    units = items = None
    if age is None:
        data = event_data(model)
        if data is None or getattr(data, "window_map", None) is not None:
            raise ValueError(
                "age is required: this model carries no data to take the "
                "units from (restored, or fitted to gapped observation)"
            )
        if Z is not None or cluster is not None:
            raise ValueError(
                "With age left out the units are the fitted data's items, "
                "with their own covariates and clusters; give Z and "
                "cluster only with age"
            )
        first, _ = data.item_rows()
        _, age_arr = data.item_observation_windows()
        age_arr = np.asarray(age_arr, dtype=float)
        units = np.asarray(data.ids)
        labels = [model._item_cluster[item] for item in plain_ids(data.ids)]
        items = plain_ids(data.ids)
        if model.regression:
            Z = np.asarray(data.Z, dtype=float)[first]
    else:
        age_arr = _ages(age)
        if cluster is None:
            labels = [("new unit", j) for j in range(age_arr.size)]
        else:
            labels = np.asarray(cluster, dtype=object).reshape(-1).tolist()
            if len(labels) != age_arr.size:
                raise ValueError(
                    "cluster must be one label per age ({} ages); got {} "
                    "labels".format(age_arr.size, len(labels))
                )
    k = age_arr.size
    end_limit = _limits(limit, k)
    if model.regression and Z is None:
        raise ValueError(
            "This is a regression model: give the covariates of each unit "
            "as Z (one row per unit, or a single row for every unit)"
        )
    if not model.regression and Z is not None:
        raise ValueError(
            "This model takes no covariates, so Z cannot be used; it "
            "forecasts every unit from its age alone"
        )
    kwargs: dict = {"frailty": 1.0}
    if model.regression:
        Z_arr = np.asarray(Z, dtype=float)
        Z_arr = Z_arr.reshape(1, -1) if Z_arr.ndim < 2 else Z_arr
        kwargs["Z"] = np.broadcast_to(Z_arr, (k, Z_arr.shape[1]))
    # Each unit's cumulative intensity ahead, at frailty 1
    start = np.asarray(model.cif(age_arr, **kwargs), dtype=float)
    at_one = np.empty((k, h.size))
    for j, hj in enumerate(h):
        span = np.clip(np.minimum(age_arr + hj, end_limit) - age_arr, 0, None)
        end = np.asarray(model.cif(age_arr + span, **kwargs), dtype=float)
        at_one[:, j] = np.where(span > 0, end - start, 0.0)
    period_one = np.diff(np.column_stack([np.zeros(k), at_one]), axis=1)
    rows = (age_arr, end_limit, kwargs.get("Z"))
    return units, labels, items, at_one, period_one, rows


def _frailty_forecast(
    model: Any,
    age: Any,
    h: npt.NDArray,
    Z: Any,
    n: Any,
    limit: Any,
    alpha_ci: float,
    cluster: Any,
    uncertainty: str | None = None,
) -> Forecast:
    """:func:`forecast` for a Poisson process with a shared frailty:
    every failure counted, the clusters' counts mixed over what is known
    of their frailties."""
    from surpyval.recurrent.shared_frailty import (
        frailty_moments,
        mixed_poisson_log_moment,
    )

    if callable(getattr(model, "_superposed", None)):
        # A frailty shared by several event types: events of every type
        model = model._superposed()
    if n is not None:
        raise ValueError(_NO_N.format("a shared-frailty"))
    fitted = {}
    if model.cluster_ids is not None:
        fitted = {
            label: (float(e), float(a))
            for label, e, a in zip(
                model.cluster_ids, model.cluster_events, model.cluster_exposure
            )
        }
    units, labels, _, at_one, period_one, (age_arr, end_limit, rows) = (
        _frailty_units(model, age, h, Z, limit, cluster)
    )
    k = len(labels)
    # The clusters: what is known of each one's frailty
    names = list(dict.fromkeys(labels))
    position = {label: g for g, label in enumerate(names)}
    of_unit = np.array([position[label] for label in labels], dtype=int)
    events = np.array([fitted.get(label, (0.0, 0.0))[0] for label in names])
    exposure = np.array([fitted.get(label, (0.0, 0.0))[1] for label in names])
    theta, family = model.theta, model.family
    m1, _ = frailty_moments(events, exposure, theta, family)
    level = (alpha_ci / 2, 1 - alpha_ci / 2)

    def summaries(per_unit: npt.NDArray) -> list:
        out = []
        for j in range(h.size):
            ahead = np.bincount(
                of_unit, weights=per_unit[:, j], minlength=len(names)
            )
            out.append(
                _frailty_count_summary(model, events, exposure, ahead, level)
            )
        return out

    cum = summaries(at_one)
    per = summaries(period_one)
    pmf_of: Callable[[], npt.NDArray] | None = None
    if uncertainty == "fit":
        spans = np.clip(
            np.minimum(age_arr[:, None] + h, end_limit[:, None])
            - age_arr[:, None],
            0,
            None,
        )
        try:
            mixed = _frailty_fit_mixed(
                model,
                names,
                of_unit,
                events,
                age_arr,
                spans,
                rows,
                level,
            )
        except _NoFitRange as error:
            _warn_known(str(error))
            uncertainty = None
        else:
            cum = [(c[0], *m[:3]) for c, m in zip(cum, mixed[: h.size])]
            per = [(c[0], *m[:3]) for c, m in zip(per, mixed[h.size :])]
            total = mixed[h.size - 1][3]
            pmf_of = lambda: total  # noqa: E731 - (worked out already)

    base = mixed_poisson_log_moment(events, exposure, theta, family)[of_unit]
    none = np.exp(
        mixed_poisson_log_moment(
            events[of_unit][:, None],
            exposure[of_unit][:, None] + at_one,
            theta,
            family,
        )
        - base[:, None]
    )
    return Forecast(
        horizon=h,
        probability=1.0 - none,
        n=np.ones(k),
        expected=np.array([c[0] for c in cum]),
        variance=np.array([c[1] for c in cum]),
        lower=np.array([c[2] for c in cum]),
        upper=np.array([c[3] for c in cum]),
        period_expected=np.array([c[0] for c in per]),
        period_lower=np.array([c[2] for c in per]),
        period_upper=np.array([c[3] for c in per]),
        alpha_ci=float(alpha_ci),
        per_unit=at_one * m1[of_unit][:, None],
        units=units,
        uncertainty=uncertainty,
        _pmf_of=pmf_of,
    )


def _ahead_at(
    model: Any,
    params: npt.NDArray,
    age: npt.NDArray,
    spans: npt.NDArray,
    Zr: npt.NDArray,
) -> npt.NDArray:
    """Each unit's cumulative intensity ahead at frailty 1, at the
    parameters ``params``: to each horizon, then in each period."""
    ones = np.ones(age.size)
    with np.errstate(all="ignore"):
        start = model._f("cif", params, age, Zr, ones)
        to = np.column_stack(
            [
                model._f("cif", params, age + spans[:, j], Zr, ones)
                for j in range(spans.shape[1])
            ]
        )
    per_unit = np.where(spans > 0, to - start[:, None], 0.0)
    return np.column_stack([per_unit, np.diff(per_unit, axis=1, prepend=0.0)])


def _frailty_covariance(
    model: Any, estimate: npt.NDArray, thetas: dict[str, int], at_zero: str
) -> npt.NDArray:
    """The covariance of a frailty model's parameters for its forecast's
    range: 0 for one taken as known, which is one held on its edge, a
    coefficient aliased away, or a frailty variance (``thetas``, where each
    is among the parameters) that is 0 or has no standard error, with a
    warning. ``at_zero`` says what the fit is with a variance at 0."""
    try:
        cov = np.array(model.covariance(), dtype=float)
    except ValueError as error:
        raise _NoFitRange(_no_covariance(error)) from None
    held = np.array(getattr(model, "_held", np.zeros(cov.shape[0], bool)))
    for name, k in thetas.items():
        said = None
        if estimate[k] < 1e-12 or held[k]:
            said = (
                f"The frailty variance {name} is estimated at 0, its edge, "
                f"where the delta method does not hold for it: {at_zero}"
            )
        elif not np.isfinite(cov[k, k]):
            said = (
                f"The frailty variance {name} has no standard error (its "
                "entry of model.covariance() is not a number), so the range "
                f"takes {name} as known: it carries the baseline's "
                f"uncertainty but not {name}'s, and is narrower for it."
            )
        if said is not None:
            held[k] = True
            warnings.warn(said, UserWarning, stacklevel=caller_stacklevel())
    return np.where(held[:, None] | held[None, :], 0.0, cov)


def _log_mean_se(
    log_mu: Callable[[npt.NDArray], npt.NDArray],
    estimate: npt.NDArray,
    cov: npt.NDArray,
) -> npt.NDArray:
    """The delta-method standard errors of the logs of the expected
    counts, refused (:class:`_NoFitRange`) where one is not finite."""
    from surpyval.utils.linalg import delta_method_se

    with np.errstate(all="ignore"):
        se = delta_method_se(log_mu, estimate, cov, True)
    centre = log_mu(estimate)
    bad = np.isfinite(centre) & ~(np.isfinite(se) & (se >= 0))
    if bad.any():
        raise _NoFitRange(
            "The fit's covariance gives no standard error for {} of the "
            "expected counts (it is not finite: see model.covariance())."
            "".format(int(bad.sum()))
        )
    return se


def _frailty_fit_mixed(
    model: Any,
    names: list,
    of_unit: npt.NDArray,
    events: npt.NDArray,
    age: npt.NDArray,
    spans: npt.NDArray,
    Z: Any,
    level: tuple[float, float],
) -> list:
    """``forecast(..., uncertainty="fit")`` for a shared gamma frailty:
    ``(variance, lower, upper, pmf)`` of each horizon's count, then each
    period's (``pmf`` of the last horizon's only).

    At known parameters a cluster's count ahead is negative binomial: its
    frailty given its ``n`` events and exposure ``a`` (at frailty 1) is
    gamma with shape :math:`1/\\theta + n` and rate :math:`1/\\theta + a`
    (a new cluster's, with none, the frailty distribution itself), and
    the fleet's count is their sum, worked out from the product of their
    generating functions by a fast Fourier transform. The fit's
    uncertainty scales every cluster's expected count ahead by a common
    :math:`W`, :math:`\\log W \\sim N(0, s^2)`, ``s`` the delta-method
    standard error of the log of the expected total, through the
    baseline's and the coefficients' parameters, :math:`\\theta`, and each
    fitted cluster's exposure; the count's distribution is the mixture
    over :math:`W`, on the grid of :func:`_mixed_poisson_summary`."""
    k = model._k
    fitted = {label: g for g, label in enumerate(model.cluster_ids or [])}
    seen = np.array([label in fitted for label in names])
    where = np.array([fitted.get(label, 0) for label in names], dtype=int)
    n_clusters, m = len(names), spans.shape[1]
    Zr = model._rows(Z, age.size)

    def pieces(params: npt.NDArray) -> tuple:
        """Each cluster's count ahead to each horizon and in each period
        at frailty 1, and its frailty's posterior shape and rate."""
        per_unit = _ahead_at(model, params, age, spans, Zr)
        ahead = np.vstack(
            [
                np.bincount(of_unit, per_unit[:, q], minlength=n_clusters)
                for q in range(2 * m)
            ]
        ).T
        exposure = np.zeros(n_clusters)
        if seen.any():
            exposure[seen] = model._lik.exposure(params)[where[seen]]
        theta = float(params[k])
        return ahead, events, exposure, theta

    def log_mu(params: npt.NDArray) -> npt.NDArray:
        ahead, n_g, a_g, theta = pieces(params)
        if theta < 1e-12:
            post = np.ones(n_clusters)
        else:
            post = (n_g + 1.0 / theta) / (a_g + 1.0 / theta)
        with np.errstate(divide="ignore"):
            return np.log(post @ ahead)

    estimate = np.nan_to_num(np.asarray(model._mle, dtype=float), nan=0.0)
    cov = _frailty_covariance(
        model,
        estimate,
        {"theta": k},
        "the fit is that of the Poisson process without frailty, and so is "
        "the range, with the uncertainty of the baseline's parameters (as "
        "surpyval.forecast(model fitted without frailty, "
        "uncertainty='fit') gives it).",
    )
    se = _log_mean_se(log_mu, estimate, cov)
    ahead, n_g, a_g, theta = pieces(estimate)
    return [
        _mixed_negative_binomial_summary(
            ahead[:, q], n_g, a_g, theta, float(se[q]), level, q == m - 1
        )
        for q in range(2 * m)
    ]


def _too_much_work(work: float, se: float, spread: float) -> _NoFitRange:
    """Why a frailty mixture past :data:`_MIXTURE_WORK` is refused:
    ``spread`` is the count's standard deviation over its mean at known
    parameters."""
    return _NoFitRange(
        "The fit's uncertainty would need about {:.1e} operations for this "
        "forecast: the standard error of the log of its expected count is "
        "{:.2f}, so the count's range spans a factor of about {:.0f} while "
        "its own spread at known parameters is {:.0%} of its mean. Forecast "
        "a shorter horizon for a range with it (the error grows with the "
        "horizon).".format(work, se, np.exp(2 * 1.645 * se), spread)
    )


def _mixed_negative_binomial_summary(
    ahead: npt.NDArray,
    events: npt.NDArray,
    exposure: npt.NDArray,
    theta: float,
    se: float,
    level: tuple[float, float],
    pmf: bool = False,
) -> tuple[float, float, float, npt.NDArray | None]:
    """``(variance, lower, upper, pmf)`` of the sum of the clusters'
    counts with every expected count ahead scaled by :math:`W`,
    :math:`\\log W \\sim N(0,` ``se`` :math:`^2)`: at each :math:`W` the
    sum of negative binomials (Poisson for ``theta`` 0), from the product
    of their generating functions on the unit circle by an inverse fast
    Fourier transform."""
    from scipy.stats import norm

    active = ahead > 0
    if not active.any():
        return 0.0, 0.0, 0.0, (np.ones(1) if pmf else None)
    m, n, a = ahead[active], events[active], exposure[active]
    if theta < 1e-12:
        shape, rate = None, None
        mean1, var1 = float(m.sum()), float(m.sum())
    else:
        shape, rate = n + 1.0 / theta, a + 1.0 / theta
        mean1 = float(np.sum(m * shape / rate))
        var1 = mean1 + float(np.sum(m**2 * shape / rate**2))
    # (the count's top: its known-parameter spread at the 1e-12 tail of W)
    spread = np.exp(_W_TAIL * se)
    size = int(
        2 ** np.ceil(np.log2(spread * (mean1 + 14.0 * np.sqrt(var1)) + 64))
    )
    step = _MIXTURE_STEP
    if se > 0:
        step = min(step, 0.25 * np.sqrt(var1) / mean1 / se)
        z = np.arange(-_GRID_END, _GRID_END + 0.5 * step, step)
    else:
        z = np.zeros(1)
    w = norm.pdf(z)
    work = float(z.size) * m.size * size
    if work > _MIXTURE_WORK:
        raise _too_much_work(work, se, np.sqrt(var1) / mean1)
    w /= w.sum()
    unit = 1.0 - np.exp(-2j * np.pi * np.arange(size) / size)
    cf = np.zeros(size, dtype=complex)
    for weight, scale in zip(w, np.exp(se * z)):
        if shape is None:
            log_cf = -scale * m.sum() * unit
        else:
            log_cf = np.sum(
                -shape[:, None]
                * np.log1p(scale * (m / rate)[:, None] * unit[None, :]),
                axis=0,
            )
        cf += weight * np.exp(log_cf)
    dist = np.clip(np.fft.ifft(cf).real, 0.0, None)
    dist /= dist.sum()
    values = np.arange(size, dtype=float)
    first = float(values @ dist)
    variance = float(values**2 @ dist) - first**2
    cdf = np.cumsum(dist)
    ends = [float(np.searchsorted(cdf, q - 1e-12, side="left")) for q in level]
    out = None
    if pmf:
        last = np.flatnonzero(cdf < 1.0 - _TAIL)
        out = dist[: (int(last[-1]) + 2 if last.size else 1)]
    return variance, ends[0], ends[1], out


def _power_of_two(size: float) -> int:
    """The least power of two at least ``size``, and at least 64."""
    return int(2 ** np.ceil(np.log2(max(size, 64.0))))


def _nested_moments(
    p: npt.NDArray, shape: npt.NDArray, scale: npt.NDArray
) -> tuple[float, float]:
    """The mean and the variance of the count of one cluster's units: ``p``
    the probabilities of the values of its frailty, and the units' ``(shape,
    scale)`` given it (a row per unit, a column per value), the count of one
    being Poisson with a gamma mean of that shape and scale (or, with an
    infinite shape, Poisson with the mean ``scale``)."""
    gamma = np.isfinite(shape)
    each = np.where(gamma, np.where(gamma, shape, 0.0) * scale, scale)
    given = each.sum(axis=0)
    spread = np.where(gamma, each * scale, 0.0).sum(axis=0)
    mean = float(p @ given)
    return mean, float(p @ (given + spread + (given - mean) ** 2))


def _chebyshev(n: int, low: float, high: float) -> npt.NDArray:
    """``n`` Chebyshev points of ``low`` to ``high``."""
    turn = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    return 0.5 * (low + high) + 0.5 * (high - low) * turn


def _smooth_table(
    f: Callable[[npt.NDArray], npt.NDArray],
    sizes: tuple[float, float],
    turns: tuple[float, float],
) -> Callable[[npt.NDArray, npt.NDArray], npt.NDArray]:
    """``f(c)`` of a complex ``c``, analytic but for ``c`` negative, read off
    a polynomial in the log of the size of ``c`` and its angle, both within
    the ranges given: a function of the two. It takes about a thousand
    values of ``f``, however many are then read.

    The nearest singularity is at an angle of pi, so the terms of each
    Chebyshev series fall geometrically, at a rate its range sets, and as
    many are taken as bring them below 1e-12 of the first."""
    from numpy.polynomial import chebyshev

    ends = (sizes, turns)
    middle = [0.5 * (low + high) for low, high in ends]
    half = [max(0.5 * (high - low), 1e-3) for low, high in ends]
    # (how far the singularity is, in half ranges: beside one, past the end
    # of the other)
    past = (np.pi - middle[1]) / half[1]
    rates = np.arcsinh((np.pi - turns[1]) / half[0]), np.arccosh(past)
    n = [int(np.ceil(28.0 / rate)) + 4 for rate in rates]
    at = [_chebyshev(k, m - h, m + h) for k, m, h in zip(n, middle, half)]
    c = np.exp(np.add.outer(at[0], 1j * at[1]))
    values = f(c.reshape(-1)).reshape(n)
    # (the values as coefficients, by the discrete orthogonality)
    for axis in (0, 1):
        k = n[axis]
        basis = chebyshev.chebvander(_chebyshev(k, -1.0, 1.0), k - 1) / k
        basis[:, 1:] *= 2.0
        values = np.moveaxis(np.tensordot(basis.T, values, (1, axis)), 0, axis)

    def read(size: npt.NDArray, turn: npt.NDArray) -> npt.NDArray:
        both = [
            chebyshev.chebvander((v - m) / h, k - 1)
            for v, m, h, k in zip((size, turn), middle, half, n)
        ]
        return np.sum((both[0] @ values) * both[1], axis=1)

    return read


def _nested_count(
    model: Any,
    rows: tuple[npt.NDArray, npt.NDArray, npt.NDArray],
    ahead: npt.NDArray,
    mean: float,
    variance: float,
    level: tuple[float, float],
    se: float = 0.0,
) -> tuple[float, float, float, npt.NDArray]:
    """The variance, equal-tailed interval and distribution of the count of
    items whose cumulative intensities ahead are ``ahead``, of ``mean`` and
    ``variance`` at known parameters; ``rows`` are their events so far, their
    cumulative intensities until now and their clusters, coded from 0 (an item
    not forecast has its history there and 0 ahead).

    With ``se`` every intensity ahead is multiplied by a common :math:`W`,
    :math:`\\log W \\sim N(0,` ``se`` :math:`^2)`, for the fit's uncertainty.

    The distribution comes from its generating function on the unit circle,
    a product over the clusters: exact but for rounding once the circle has
    more points than the count can reach."""
    from scipy.interpolate import make_interp_spline

    from surpyval.recurrent.nested_frailty import log_complex_moments

    if not (np.isfinite(mean) and np.isfinite(variance)):
        return variance, np.nan, np.nan, np.full(1, np.nan)
    if mean == 0:
        return 0.0, 0.0, 0.0, np.ones(1)
    n, A, group = rows
    thetas = model.theta_cluster, model.theta_item
    clusters = int(group.max()) + 1

    def log_moment(c: npt.NDArray) -> npt.NDArray:
        at = np.arange(c.size)
        each = log_complex_moments(
            np.tile(n, c.size),
            (A + np.outer(c, ahead)).reshape(-1),
            (group + clusters * at[:, None]).reshape(-1),
            clusters * c.size,
            *thetas,
        )
        return each.reshape(c.size, clusters).sum(axis=1)

    base = log_moment(np.zeros(1, dtype=complex))[0]
    block = max(1, 4096 // n.size)

    def direct(c: npt.NDArray) -> npt.NDArray:
        """The log of the generating function where ``1 - z`` is ``c``."""
        out = np.empty(c.size, dtype=complex)
        for start in range(0, c.size, block):
            out[start : start + block] = log_moment(c[start : start + block])
        return out - base

    # The function with ``c`` real bounds its size at any ``c`` of that real
    # part: from ``gone`` on it is below e^-36
    gone = 1.0
    while gone < 1e300 and direct(np.array([gone + 0j]))[0].real > -36.0:
        gone *= 2.0
    low = 0.0
    for _ in range(12):
        half = 0.5 * (low + gone)
        if direct(np.array([half + 0j]))[0].real > -36.0:
            low = half
        else:
            gone = half
    table: Any = None

    def log_g(angle: npt.NDArray, by: float) -> npt.NDArray:
        """The log of the generating function at ``e^{-i angle}``, with
        every intensity ahead times ``by``, for increasing angles, on one
        branch; ``-inf`` where the function is below ``e^-36``."""
        out = np.full(angle.size, -np.inf, dtype=complex)
        half = 0.5 * angle
        # (1 - e^{-i angle}: its size, and its real part, half the square)
        size = 2.0 * np.sin(half)
        seen = 0.5 * by * size**2 < gone
        size, half = size[seen], half[seen]
        if table is None:
            out[seen] = direct(by * size * np.exp(1j * (0.5 * np.pi - half)))
        else:
            out[seen] = table(np.log(by * size), 0.5 * np.pi - half)
        return out

    def counts(size: int, by: float) -> npt.NDArray:
        """The distribution on ``0 .. size - 1`` with every intensity ahead
        times ``by``, from the generating function at half the points of a
        circle of ``size`` (the other half is its mirror image). Its log is
        smooth in the log of the angle, so on a large circle it is
        interpolated."""
        angle = 2.0 * np.pi * np.arange(1, size // 2 + 1) / size
        if size <= 2048:
            log = log_g(angle, by)
        else:
            top = np.log(np.pi)
            knots = np.linspace(
                np.log(angle[0]),
                top,
                2 + int(64 * (top - np.log(angle[0]))),
            )
            values = log_g(np.exp(knots), by)
            seen = np.isfinite(values.real)
            s, values = knots[seen], values[seen]
            inside = angle <= np.exp(s[-1]) * (1 + 1e-12)
            log = np.full(angle.size, -np.inf, dtype=complex)
            log[inside] = make_interp_spline(s, values, k=5)(
                np.log(angle[inside])
            )
        out = np.ones(size // 2 + 1, dtype=complex)
        out[1:] = np.exp(np.where(np.isfinite(log.real), log, -800.0))
        return np.clip(np.fft.irfft(out, size), 0.0, None)

    def reach(by: float) -> float:
        """How far the count goes at ``W = by``, by its mean and spread:
        given ``W`` its variance is ``W mean + W^2 (variance - mean)``."""
        here = by * mean
        spread = here + by**2 * (variance - mean)
        return here + 12.0 * float(np.sqrt(spread)) + 30

    def ends(pmf: npt.NDArray) -> list:
        cdf = np.cumsum(pmf)
        return [
            float(np.searchsorted(cdf, q - 1e-9, side="left")) for q in level
        ]

    size, before = _power_of_two(reach(1.0)), None
    while True:
        pmf = counts(size, 1.0)
        found = ends(pmf)
        # A circle too small folds the upper tail back onto small counts
        if found == before or size > 2**24:
            break
        before = found
        size *= 2
    if se > 0:
        # Mixed over W, each value on a circle of its own (as much larger
        # than its reach as the one at W = 1 had to be)
        spread = np.sqrt(variance) / mean
        step = min(_MIXTURE_STEP, 0.5 * spread / se)
        w = np.arange(-_GRID_END, _GRID_END + 0.5 * step, step)
        weights = np.exp(-0.5 * w**2)
        weights /= weights.sum()
        scales = np.exp(se * w)
        room = size / reach(1.0)
        sizes = [_power_of_two(room * reach(by)) for by in scales]
        # (about ten operations, of 10 ns, to a point of a circle)
        if 10.0 * sum(sizes) > _MIXTURE_WORK:
            raise _too_much_work(10.0 * sum(sizes), se, spread)
        # (every value of W reads the same function: tabulated once)
        far = np.sqrt(np.minimum(4.0, 2.0 * gone / scales))
        near = scales * 2.0 * np.sin(np.pi / np.array(sizes))
        table = _smooth_table(
            direct,
            (float(np.log(near.min())), float(np.log((scales * far).max()))),
            (float(np.arccos(0.5 * far.max())), 0.5 * np.pi),
        )
        pmf = np.zeros(max(sizes))
        for weight, by, own in zip(weights, scales, sizes):
            pmf[:own] += weight * counts(own, by)
        found = ends(pmf)
        s2 = se**2
        variance = (
            mean * np.exp(s2 / 2)
            + (variance - mean) * np.exp(2 * s2)
            + mean**2 * np.exp(s2) * np.expm1(s2)
        )
    # (to where what is left is that the interval's ends allow for)
    pmf = pmf / pmf.sum()
    last = np.flatnonzero(np.cumsum(pmf) < 1.0 - 1e-9)
    pmf = pmf[: int(last[-1]) + 2 if last.size else 1]
    return variance, found[0], found[1], pmf


def _nested_parts(
    model: Any, names: list, of_unit: npt.NDArray, items: list | None
) -> list:
    """What is known of the units of each cluster ``names``, given its
    fitted items' histories: the units' places, the probabilities of the
    values of the cluster's frailty, and the gamma ``(shape, scale)`` (a row
    per unit, a column per value) of what multiplies each unit's cumulative
    intensity ahead (an infinite shape: ``scale`` for sure)."""
    n_all = np.asarray(model.item_events, dtype=float)
    A_all = np.asarray(model.item_exposure, dtype=float)
    group = np.asarray(model._of_cluster, dtype=int)
    fitted = {label: g for g, label in enumerate(model.cluster_ids or [])}
    v, p = model._known(n_all, A_all, group, len(fitted))
    v_new, p_new = model._known(
        np.zeros(1), np.zeros(1), np.zeros(1, dtype=int), 1
    )
    place = {item: j for j, item in enumerate(model.item_ids or [])}
    parts = []
    for g, label in enumerate(names):
        at = fitted.get(label)
        v_g, p_g = (v_new[0], p_new[0]) if at is None else (v[at], p[at])
        keep = p_g > 1e-16 * p_g.max()
        v_g, p_g = v_g[keep], p_g[keep] / p_g[keep].sum()
        rows = np.flatnonzero(of_unit == g)
        n_g, A_g = np.zeros(rows.size), np.zeros(rows.size)
        if items is not None:
            mine = [place[items[j]] for j in rows]
            n_g, A_g = n_all[mine], A_all[mine]
        # The mean of a unit's count ahead is its cumulative intensity
        # times a gamma variable of this shape and scale
        if model.theta_item > 0:
            shape, rate = model._own(n_g[:, None], v_g * A_g[:, None])
            shape = np.broadcast_to(shape, rate.shape)
            scale = v_g / rate
        else:
            scale = np.broadcast_to(v_g, (rows.size, v_g.size))
            shape = np.full(scale.shape, np.inf)
        parts.append((rows, p_g, shape, scale))
    return parts


def _nested_log_mean_se(
    model: Any,
    names: list,
    of_unit: npt.NDArray,
    items: list | None,
    h: npt.NDArray,
    seen: tuple,
) -> npt.NDArray:
    """The delta-method standard error of the log of the expected count to
    each horizon, then in each period, of a nested-frailty model: through
    the baseline and the coefficients, both variances, and the exposures
    that say what is known of the fitted items' frailties."""
    age, end_limit, Z = seen
    spans = np.minimum(age[:, None] + h, end_limit[:, None]) - age[:, None]
    spans = np.clip(spans, 0, None)
    Zr, k = model._rows(Z, age.size), model._k
    moved = copy(model)

    def log_mu(params: npt.NDArray) -> npt.NDArray:
        # (a variance taken as 0 is not moved below it)
        params = params.copy()
        params[k : k + 2] = np.maximum(params[k : k + 2], 0.0)
        ahead = _ahead_at(model, params, age, spans, Zr)
        moved.params = params
        moved.item_exposure = model._lik.exposure(params)
        total = np.zeros(ahead.shape[1])
        for rows, p, shape, scale in _nested_parts(
            moved, names, of_unit, items
        ):
            mean = scale if np.isinf(shape).any() else shape * scale
            total += (mean @ p) @ ahead[rows]
        with np.errstate(divide="ignore"):
            return np.log(total)

    estimate = np.nan_to_num(np.asarray(model._mle, dtype=float), nan=0.0)
    cov = _frailty_covariance(
        model,
        estimate,
        {"theta_cluster": k, "theta_item": k + 1},
        "the range takes it as 0, and carries the uncertainty of the other "
        "parameters.",
    )
    return _log_mean_se(log_mu, estimate, cov)


def nested_forecast(
    model: Any,
    age: Any,
    horizon: Any,
    Z: Any,
    limit: Any,
    alpha_ci: float,
    cluster: Any,
    chosen: Any = None,
    uncertainty: str | None = None,
) -> Forecast:
    """:func:`forecast` for a Poisson process with a frailty of each unit
    within its cluster's: every failure counted, the counts mixed over what
    is known of both. ``chosen`` picks fitted items (their ids), without
    ``age``."""
    h = _horizons(horizon)
    uncertainty, known_why = _resolve_uncertainty(model, "nested", uncertainty)
    if chosen is not None and age is not None:
        raise ValueError(
            "units picks fitted items to forecast, so it goes without age; "
            "with age the units are new ones: leave out units"
        )
    units, labels, items, at_one, period_one, seen = _frailty_units(
        model, age, h, Z, limit, cluster
    )
    if chosen is not None:
        wanted = [chosen] if np.ndim(chosen) == 0 else plain_ids(chosen)
        place = {item: j for j, item in enumerate(items)}
        unknown = [item for item in wanted if item not in place]
        if unknown or not wanted:
            raise ValueError(
                f"units must name fitted items; {unknown[:5]} are not among "
                f"the {len(place)} (item_ids lists them)"
            )
        picked = [place[item] for item in dict.fromkeys(wanted)]
        units = np.asarray(units)[picked]
        labels = [labels[j] for j in picked]
        items = [items[j] for j in picked]
        at_one, period_one = at_one[picked], period_one[picked]
        seen = tuple(None if v is None else v[picked] for v in seen)
    names = list(dict.fromkeys(labels))
    of_unit = np.array([names.index(label) for label in labels], dtype=int)

    parts = _nested_parts(model, names, of_unit, items)
    level = (alpha_ci / 2, 1 - alpha_ci / 2)

    ses = np.zeros(2 * h.size)
    if uncertainty == "fit":
        try:
            ses = _nested_log_mean_se(model, names, of_unit, items, h, seen)
        except _NoFitRange as error:
            _warn_known(str(error))
            uncertainty = None

    # The histories of the clusters' items, then the units: an item that is
    # forecast is its own row, a new one a row without a history
    known = {label: g for g, label in enumerate(model.cluster_ids or [])}
    group = np.asarray(model._of_cluster, dtype=int)
    position = {known[k]: g for g, k in enumerate(names) if k in known}
    old = np.flatnonzero(np.isin(group, list(position)))
    of_old = np.array([position[g] for g in group[old].tolist()], dtype=int)
    if items is None:
        extra = len(labels)
        at_row = old.size + np.arange(extra)
        of_new = of_unit
    else:
        extra = 0
        row_of = {model.item_ids[j]: at for at, j in enumerate(old.tolist())}
        at_row = np.array([row_of[item] for item in items], dtype=int)
        of_new = np.zeros(0, dtype=int)
    rows_all = (
        np.r_[np.asarray(model.item_events)[old], np.zeros(extra)],
        np.r_[np.asarray(model.item_exposure)[old], np.zeros(extra)],
        np.r_[of_old, of_new],
    )

    def summaries(per_unit: npt.NDArray, ses: npt.NDArray, first: int) -> list:
        out = []
        for j in range(first, h.size):
            each = [
                _nested_moments(p_g, shape, scale * per_unit[rows, j][:, None])
                for rows, p_g, shape, scale in parts
            ]
            mean, variance = (float(sum(m)) for m in zip(*each))
            ahead = np.zeros(old.size + extra)
            ahead[at_row] = per_unit[:, j]
            count = _nested_count(
                model, rows_all, ahead, mean, variance, level, float(ses[j])
            )
            out.append((mean, *count))
        return out

    expected = np.empty(at_one.shape)
    none = np.empty(at_one.shape)
    for rows, p_g, shape, scale in parts:
        m = at_one[rows][:, :, None] * scale[:, None, :]
        if model.theta_item > 0:
            expected[rows] = (m * shape[:, None, :]) @ p_g
            none[rows] = np.exp(-shape[:, None, :] * np.log1p(m)) @ p_g
        else:
            expected[rows] = m @ p_g
            none[rows] = np.exp(-m) @ p_g

    def both(ses: npt.NDArray) -> tuple[list, list]:
        # (the first period is that to the first horizon)
        cum = summaries(at_one, ses[: h.size], 0)
        return cum, cum[:1] + summaries(period_one, ses[h.size :], 1)

    try:
        cum, per = both(ses)
    except _NoFitRange as error:
        _warn_known(str(error))
        uncertainty = None
        cum, per = both(np.zeros(2 * h.size))
    total = cum[-1][4]
    if known_why is not None:
        _warn_known(known_why)
    return Forecast(
        horizon=h,
        probability=1.0 - none,
        n=np.ones(len(labels)),
        expected=np.array([c[0] for c in cum]),
        variance=np.array([c[1] for c in cum]),
        lower=np.array([c[2] for c in cum]),
        upper=np.array([c[3] for c in cum]),
        period_expected=np.array([c[0] for c in per]),
        period_lower=np.array([c[2] for c in per]),
        period_upper=np.array([c[3] for c in per]),
        alpha_ci=float(alpha_ci),
        per_unit=expected,
        units=units,
        uncertainty=uncertainty,
        _pmf_of=(lambda: total) if uncertainty == "fit" else None,
    )


def _renewal_forecast(
    model: Any,
    age: Any,
    h: npt.NDArray,
    Z: Any,
    n: Any,
    limit: Any,
    alpha_ci: float,
    items: int | None,
    random_state: Any,
    uncertainty: str | None = None,
    draws: int | None = None,
) -> Forecast:
    """:func:`forecast` for a renewal model: the expected numbers
    calculated from each unit's current state, and the rest from each unit
    simulated forward from it (with ``uncertainty="fit"``, at parameters
    drawn from the fit's normal approximation)."""
    regression = hasattr(model, "coeffs")
    if Z is not None and not regression:
        raise ValueError(
            "A renewal model takes no covariates, so Z cannot be used"
        )
    if n is not None:
        raise ValueError(
            "n is not taken for a renewal model: each unit is forecast "
            "from its own state, so give one age per unit"
        )
    from surpyval.recurrent.simulation import SIMULATED_HISTORIES

    given = items is not None
    items = SIMULATED_HISTORIES if items is None else int(items)
    if items < 2:
        raise ValueError(f"items must be at least 2; got {items}")
    states = model._states(
        None if age is None else _ages(age), **({"Z": Z} if regression else {})
    )
    k = states.now.size
    end_limit = _limits(limit, k)
    span = np.clip(
        np.minimum(h[None, :], (end_limit - states.now)[:, None]), 0, None
    )
    with np.errstate(all="ignore"):
        prob = -np.expm1(-model._next_failure_hazard(states, span))
    prob = np.where(span > 0, prob, 0.0)
    level = [alpha_ci / 2, 1 - alpha_ci / 2]
    per_unit = _calculated_counts(model, states, span)
    simulated = per_unit is None
    spread = None
    drawn_away = 0
    simulations: int | None = items
    if uncertainty == "fit":
        # (simulated: every future at parameters drawn from the fit)
        rng = as_generator(random_state)
        try:
            totals, period, drawn_away = _simulated_counts_with_fit(
                model,
                states,
                span,
                items,
                draws,
                rng,
                model._items_covariates() if regression and age is None else Z,
            )
        except _NoFitRange as error:
            _warn_known(str(error))
            uncertainty = None
        else:
            spread = _simulated_spread(totals, period, level)
            if per_unit is None:
                # (at the estimate, as those that are calculated)
                *_, averages = _simulated_counts(
                    model, states, span, items, rng
                )
    if spread is None and per_unit is not None and not given:
        # (one that is infinite says nothing of how many are likely)
        most = np.max(per_unit, initial=0, where=np.isfinite(per_unit))
        if most <= _MOST_AHEAD:
            spread = _calculated_spread(model, states, span, level)
        simulations = items if spread is None else None
    if spread is None:
        totals, period, averages = _simulated_counts(
            model, states, span, items, random_state
        )
        spread = _simulated_spread(totals, period, level)
    if per_unit is None:
        per_unit = averages
        known = _runs_away(model, states, span)
        if known is not None:
            per_unit[known[0]] = np.inf
    variance, lower, upper, p_lower, p_upper, infinite, rest = spread
    expected = per_unit.sum(axis=0)
    endless = np.isposinf(expected)
    if endless.any():
        drawn = "" if uncertainty is None else " with the fit's uncertainty"
        warnings.warn(
            "The expected number of failures is infinite: "
            f"{model._why_infinite()}. By the last horizon that has the "
            f"probability {infinite[-1]:.3g}{drawn} (the result's infinite)"
            + (
                f", and without it {rest[-1]:.4g} are expected (its "
                "finite_expected)"
                if np.isfinite(rest[-1])
                else ""
            )
            + ". The intervals are those of the count, and hold.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    elif drawn_away:
        warnings.warn(
            f"Under {drawn_away} of the parameters drawn from the fit a "
            "unit's failures piled up within the horizon (towards a finite "
            "time). Those futures count as infinite, not left out: "
            f"{infinite[-1]:.1%} of all by the last horizon (the result's "
            "infinite), so an upper end is inf where their share passes its "
            "tail.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    # After infinitely many failures of a unit there are so many in every
    # later period, for as long as it is watched.
    before = np.c_[np.zeros(k), per_unit[:, :-1]]
    with np.errstate(invalid="ignore"):
        each = np.where(np.isposinf(per_unit), np.inf, per_unit - before)
    each[np.diff(span, axis=1, prepend=0.0) <= 0] = 0.0
    in_period = each.sum(axis=0)
    units = None if states.units is None else np.asarray(states.units)
    return Forecast(
        horizon=h,
        probability=prob,
        n=np.ones(k),
        expected=expected,
        variance=np.where(endless, np.inf, variance),
        lower=lower.astype(float),
        upper=upper.astype(float),
        period_expected=in_period,
        period_lower=p_lower.astype(float),
        period_upper=p_upper.astype(float),
        alpha_ci=float(alpha_ci),
        per_unit=per_unit,
        units=units,
        simulations=simulations,
        expected_simulated=simulated,
        infinite=infinite,
        finite_expected=np.where(endless | (infinite > 0), rest, expected),
        uncertainty=uncertainty,
    )


def _runs_away(
    model: Any, states: Any, span: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray] | None:
    """Where (units by horizons) the expected number of failures is infinite,
    and where infinitely many are certain; ``None`` where that is not
    known (a Kijima or ARA model of a discrete lifetime)."""
    from surpyval.recurrent.renewal._ahead_counts import (
        is_certain,
        is_infinite,
    )
    from surpyval.recurrent.renewal._repair_counts import NoDirectCount

    if hasattr(model, "runs_away"):
        return model.runs_away(span)
    try:
        return is_infinite(model, states, span), is_certain(
            model, states, span
        )
    except NoDirectCount:
        return None


def _simulated_spread(
    totals: npt.NDArray, period: npt.NDArray, level: list[float]
) -> tuple[npt.NDArray, ...]:
    """What :func:`_calculated_spread` gives, from the simulated ``totals``
    and those of each ``period`` (futures by horizons, ``inf`` for infinitely
    many failures)."""
    endless = np.isposinf(totals)
    ends = []
    for counts in (totals, period):
        # The least count whose share of the futures, with those below it, is
        # the level: a count that was simulated, inf among them.
        at = np.ceil(len(counts) * np.array(level) - 1.0).astype(int)
        ends += list(np.sort(counts, axis=0)[np.maximum(at, 0)])
    variance = np.where(endless, 0.0, totals).var(axis=0, ddof=1)
    variance[endless.any(axis=0)] = np.inf
    return (variance, *ends, *_finite_part(totals))


def _finite_part(totals: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """The share of the simulated ``totals`` (futures by horizons) that are
    infinite, and the mean of the rest (``nan`` where there is none)."""
    finite = np.isfinite(totals)
    some = finite.sum(axis=0)
    whole = np.where(finite, totals, 0.0).sum(axis=0)
    mean = np.where(some > 0, whole / np.maximum(some, 1), np.nan)
    return 1.0 - some / len(totals), mean


#: How a renewal model's parameters are drawn with ``uncertainty="fit"``:
#: on the scale its range (``parameter_bounds``) allows, normal there with
#: the covariance mapped by the delta method, then mapped back.
#:
#: ===========================  ==============================  ==========
#: range                        scale                           e.g.
#: ===========================  ==============================  ==========
#: ``(low, None)``              ``log(x - low)``                GRP ``q``,
#:                                                              G1 ``q``,
#:                                                              Weibull's
#: ``(None, high)``             ``log(high - x)``
#: ``(low, high)``              ``logit((x - low) / (high -     ARA/ARI
#:                              low))``                         ``rho``
#: ``(None, None)``             ``x``                           a location
#: ===========================  ==============================  ==========
RENEWAL_DRAW_SCALES = {
    "below": "log(x - low)",
    "above": "log(high - x)",
    "both": "logit((x - low) / (high - low))",
    "none": "x",
}
#: The default number of parameter draws of a renewal forecast with the
#: fit's uncertainty (each simulates ``items / draws`` futures). 50 fell
#: short of the upper tail that refits gave: 61 against 65 at the 95th
#: percentile with 141 failures seen, 30 against 56 (1000 draws) with 6.
_RENEWAL_DRAWS = 1000


def _renewal_parameter_draws(
    model: Any, draws: int, rng: np.random.Generator
) -> npt.NDArray:
    """``draws`` parameter vectors (rows, in ``covariance_names``' order)
    from the fit's normal approximation on the scale of
    :data:`RENEWAL_DRAW_SCALES`. A parameter with no standard error (a
    restoration parameter held on the edge of its range) stays at its
    estimate, with a warning."""
    estimate = np.asarray(model._estimates(), dtype=float)
    try:
        cov = np.asarray(model.covariance(), dtype=float)
    except ValueError as error:
        raise _NoFitRange(_no_covariance(error)) from None
    bounds = model.parameter_bounds
    names = list(model.covariance_names)
    k = estimate.size
    eta = np.empty(k)
    slope = np.empty(k)
    held = ~np.isfinite(np.diag(cov))
    for j, (low, high) in enumerate(bounds):
        x = estimate[j]
        if low is not None and high is not None:
            width = high - low
            if not low < x < high:
                held[j] = True
                eta[j], slope[j] = 0.0, 1.0
                continue
            p = (x - low) / width
            eta[j] = np.log(p) - np.log1p(-p)
            slope[j] = 1.0 / (width * p * (1.0 - p))
        elif low is not None:
            if not x > low:
                held[j] = True
                eta[j], slope[j] = 0.0, 1.0
                continue
            eta[j], slope[j] = np.log(x - low), 1.0 / (x - low)
        elif high is not None:
            if not x < high:
                held[j] = True
                eta[j], slope[j] = 0.0, 1.0
                continue
            eta[j], slope[j] = np.log(high - x), -1.0 / (high - x)
        else:
            eta[j], slope[j] = x, 1.0
    if held.any():
        warnings.warn(
            "{} of the renewal model's parameters ({}) have no standard "
            "error (on the edge of their range): the futures keep them at "
            "their estimates, so the ranges leave their uncertainty "
            "out.".format(int(held.sum()), ", ".join(np.asarray(names)[held])),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    free = ~held
    out = np.tile(estimate, (draws, 1))
    if not free.any():
        return out
    block = cov[np.ix_(free, free)] * np.outer(slope[free], slope[free])
    values, vectors = np.linalg.eigh(0.5 * (block + block.T))
    if np.any(values < -1e-10 * max(1.0, float(np.abs(values).max()))):
        raise _NoFitRange(
            "The renewal model's parameters are drawn from its covariance, "
            "which is not positive semi-definite here (see "
            "model.covariance())."
        )
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    z = rng.standard_normal((draws, int(free.sum())))
    drawn = eta[free] + z @ root.T
    for col, at in enumerate(np.flatnonzero(free).tolist()):
        low, high = bounds[at]
        v = drawn[:, col]
        if low is not None and high is not None:
            out[:, at] = low + (high - low) / (1.0 + np.exp(-v))
        elif low is not None:
            out[:, at] = low + np.exp(v)
        elif high is not None:
            out[:, at] = high - np.exp(v)
        else:
            out[:, at] = v
    return out


def _simulated_counts_with_fit(
    model: Any,
    states: Any,
    span: npt.NDArray,
    items: int,
    draws: int | None,
    rng: np.random.Generator,
    Z: Any = None,
) -> tuple[npt.NDArray, npt.NDArray, int]:
    """:func:`_simulated_counts` with the fit's uncertainty: the futures
    shared among ``draws`` parameter draws (:func:`_renewal_parameter_draws`),
    each draw's units in their states under its own parameters (and, with the
    units' covariates ``Z``, under its own coefficients). The totals, those of
    each period, and the number of draws under which a unit's failures piled
    up within a horizon."""
    k, n_h = span.shape
    groups = min(_RENEWAL_DRAWS, items) if draws is None else int(draws)
    if groups < 1 or groups > items:
        raise ValueError(
            f"draws must be a whole number from 1 to items ({items}); got "
            f"{draws!r}"
        )
    totals, period = np.zeros((items, n_h)), np.zeros((items, n_h))
    if not np.any(span > 0):
        return totals, period, 0
    thetas = _renewal_parameter_draws(model, groups, rng)
    sizes = np.full(groups, items // groups)
    sizes[: items % groups] += 1
    start = np.concatenate([[0], np.cumsum(sizes)])
    away, short = 0, np.zeros(2, dtype=bool)
    for g, theta in enumerate(thetas):
        drawn = model.with_params(theta)
        own = drawn._state_of(states.units, states.failures, states.now)
        if Z is not None:
            own = replace(own, intensity_ratio=drawn._ratios(Z, k))
        rows = slice(start[g], start[g + 1])
        with ignoring_warnings():
            totals[rows], period[rows], _, cut = followed_futures(
                drawn, own, span, int(sizes[g]), rng
            )
        away += int(np.isposinf(totals[rows]).any())
        short |= cut
    warn_cut_short(short)
    return totals, period, away


def _simulated_counts(
    model: Any,
    states: Any,
    span: npt.NDArray,
    items: int,
    random_state: Any,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The first three of :func:`followed_futures`, with a warning where
    futures
    were cut short."""
    *found, short = followed_futures(
        model, states, span, items, as_generator(random_state)
    )
    warn_cut_short(short)
    totals, period, averages = found
    return totals, period, averages


def warn_cut_short(short: npt.NDArray) -> None:
    """The warnings for the last of :func:`followed_futures`."""
    from surpyval.recurrent.simulation import (
        MAX_EVENTS_WARNING,
        STALLED_WARNING,
    )

    for said, text in zip(
        short, (STALLED_WARNING, MAX_EVENTS_WARNING.format(_MOST_EVENTS))
    ):
        if said:
            warnings.warn(text, stacklevel=caller_stacklevel())


def followed_futures(
    model: Any,
    states: Any,
    span: npt.NDArray,
    items: int,
    rng: np.random.Generator,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """The failures of all the units together in each of ``items``
    simulated futures over each ``span`` ahead, those over each period from
    one to the next, and each unit's average over the futures. ``inf`` is a
    future in which a unit's failures have piled up by then; they count as so
    many in each later period, for as long as the unit is watched. And
    whether any other future was cut short of failures it would have had:
    where its failures stalled, and where it had the most that are
    followed."""
    k, n_h = span.shape
    totals = np.zeros((items, n_h))
    period = np.zeros((items, n_h))
    averages = np.zeros((k, n_h))
    cut_short = np.zeros(2, dtype=bool)
    if not np.any(span > 0):
        return totals, period, averages, cut_short
    before = np.c_[np.zeros(k), span[:, :-1]]
    until = float(span.max())
    size = max(1, _HISTORIES_AT_ONCE // items)
    for first in range(0, k, size):
        units = np.arange(first, min(first + size, k))
        unit, replicate, ahead, stop = model._simulate_from_states(
            states.take(units), until, items, rng, None, _MOST_EVENTS, True
        )
        # Each unit's futures that were ended early: its failures were piling
        # up, or it had the most that are followed.
        stop = stop.reshape(units.size, items)
        cut = np.isfinite(stop)
        most = np.zeros(stop.shape, dtype=bool)
        endless = None
        if cut.any():
            number = np.bincount(unit * items + replicate, minlength=stop.size)
            most = cut & (number.reshape(stop.shape) >= _MOST_EVENTS)
            endless = _runs_away(model, states.take(units), span[units])
            if endless is not None and np.ndim(endless[0]) == 2:
                # (the same for every future, unless each has its own
                # parameters: ``RescaledFutures``)
                endless = endless[0][:, None], endless[1][:, None]
        for j in range(n_h):
            keep = ahead <= span[units[unit], j]
            totals[:, j] += np.bincount(replicate[keep], minlength=items)
            new = keep & (ahead > before[units[unit], j])
            period[:, j] += np.bincount(replicate[new], minlength=items)
            averages[units, j] = (
                np.bincount(unit[keep], minlength=units.size) / items
            )
            away = cut & (stop <= span[units, j][:, None])
            # (one with the most failures runs away only if the model can)
            if endless is None:
                away &= ~most
            else:
                away &= endless[0][..., j]
                away |= endless[1][..., j]
            totals[away.any(axis=0), j] = np.inf
            watched = (span[units, j] > before[units, j])[:, None]
            period[(away & watched).any(axis=0), j] = np.inf
            averages[units[away.any(axis=1)], j] = np.inf
        # Any others were cut short of failures they would have had.
        short = cut & ~away & (stop < span[units, -1][:, None])
        cut_short |= [(short & ~most).any(), (short & most).any()]
    return totals, period, averages, cut_short


def _calculated_spread(
    model: Any, states: Any, span: npt.NDArray, level: list[float]
) -> tuple[npt.NDArray, ...] | None:
    """The variance of the failures of all the units together over each
    ``span`` ahead, their quantiles at ``level``, those of the failures in
    each period, the chance of infinitely many and the mean if there are not;
    or ``None`` where they have to be simulated."""
    from surpyval.recurrent.renewal._ahead_counts import chances_ahead
    from surpyval.recurrent.renewal._settling import NotResolved

    try:
        totals, periods = chances_ahead(model, states, span)
    except NotResolved:
        warnings.warn(
            "The calculation of the variance and the intervals did not "
            "settle, so they are from simulated futures. The horizon is "
            "long, or the lifetime or baseline changes very fast; more "
            "items makes them closer.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return None
    out = []
    for units in (totals, periods):
        for j in range(span.shape[1]):
            out.append(
                _sum_of_counts([chances[j] for chances in units], level)
            )
    total, period = np.split(np.array(out).T, 2, axis=1)
    return (*total[:3], *period[1:3], *total[3:])


def _sum_of_counts(
    chances: list[npt.NDArray], level: list[float]
) -> tuple[float, float, float, float, float]:
    """Of a sum of independent counts, each with its ``chances`` of 0, 1, 2,
    ..., which lack of 1 that of infinitely many: the variance if it is
    finite, the two quantiles, the chance that it is infinite, and the mean
    if it is not (``nan`` where that is too unlikely to tell)."""
    from surpyval.recurrent.renewal._ahead_counts import LEAST_FINITE

    variance = whole = 0.0
    least, total = 0, np.ones(1)
    finite = 1.0
    for chance in chances:
        some = float(chance.sum())
        if not some > 0.0:
            return np.inf, np.inf, np.inf, 1.0, np.nan
        chance = chance / some
        # (what rounding leaves out is no chance of infinitely many)
        finite *= some if some < 1.0 - 1e-12 else 1.0
        n = np.arange(chance.size)
        mean = chance @ n
        whole += float(mean) if some > LEAST_FINITE else np.nan
        variance += float(chance @ (n - mean) ** 2)
        total = np.convolve(total, chance)
        # (without the tails that have next to no chance)
        below = np.cumsum(total)
        low = int(np.searchsorted(below, 1e-15))
        high = int(np.searchsorted(below, below[-1] - 1e-15)) + 1
        total, least = total[low:high], least + low
    below = np.cumsum(total) / total.sum()
    last = below.size - 1
    ends = [np.inf, np.inf]
    for j, q in enumerate(level):
        if q <= finite:
            at = min(int(np.searchsorted(below, q / finite)), last)
            ends[j] = float(least + at)
    return variance, ends[0], ends[1], 1.0 - finite, whole


def _calculated_counts(
    model: Any, states: Any, span: npt.NDArray
) -> npt.NDArray | None:
    """A renewal model's expected number of failures of each unit over
    each ``span`` ahead, or ``None`` where it has to be simulated."""
    from surpyval.recurrent.renewal._ahead_counts import (
        expected_ahead,
        refusal,
    )
    from surpyval.recurrent.renewal._repair_counts import NotResolved

    if refusal(model):
        return None
    try:
        return expected_ahead(model, states, span)
    except NotResolved:
        warnings.warn(
            "The calculation of the expected numbers did not settle, so "
            "they are averages over the simulated futures. The horizon is "
            "long, or the lifetime or baseline changes very fast; more "
            "items makes the averages closer.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return None


def _takes_covariates(model: Any) -> bool:
    """Whether the model's ``sf`` takes covariates (a regression model)."""
    try:
        params = inspect.signature(model.sf).parameters
    except (TypeError, ValueError, AttributeError):
        raise ValueError(
            "forecast needs a fitted model with an sf; got {}".format(
                type(model).__name__
            )
        ) from None
    return "Z" in params


def _failure_probability(
    model: Any,
    age: npt.NDArray,
    h: float,
    limit: npt.NDArray,
    Z: Any,
    regression: bool,
) -> npt.NDArray:
    """The chance each unit fails in ``(age, min(age + h, limit)]`` given
    it survived to ``age``: ``1 - cs`` where the model has ``cs`` (exact
    in the far tail), else from the ratio of ``sf``."""
    span = np.clip(np.minimum(age + h, limit) - age, 0.0, None)
    args = (Z,) if regression else ()
    with np.errstate(all="ignore"):
        if callable(getattr(model, "cs", None)):
            survive = np.asarray(model.cs(span, age, *args), dtype=float)
        else:
            survive = np.asarray(
                model.sf(age + span, *args), dtype=float
            ) / np.asarray(model.sf(age, *args), dtype=float)
    survive = np.broadcast_to(survive, age.shape)
    # Nothing counted past a limit (span 0): certainly no failure, even
    # where the model's survival at the age is 0.
    return np.where(span > 0, 1.0 - survive, 0.0)


def _count_summary(
    p: npt.NDArray, n: npt.NDArray, level: tuple[float, float]
) -> tuple[float, float, float, float]:
    """``(mean, variance, lower, upper)`` of the number of successes of
    independent ``Binomial(n_i, p_i)`` variables."""
    if np.isnan(p).any():
        return (np.nan,) * 4
    p = np.clip(p, 0.0, 1.0)
    mean = float(np.sum(n * p))
    variance = float(np.sum(n * p * (1 - p)))
    size, _ = _window(n, mean, variance)
    rows = int(np.count_nonzero((p > 0) & (n > 0)))
    if rows * size > _EXACT_BUDGET and variance >= _NORMAL_VARIANCE:
        values, cdf = _refined_normal_cdf(p, n, mean, variance)
    else:
        values, pmf = _poisson_binomial_pmf(p, n, mean, variance)
        cdf = np.cumsum(pmf)
    # The smallest count whose cumulative probability reaches each level.
    at = np.minimum(np.searchsorted(cdf, level), len(values) - 1)
    lower, upper = values[at]
    return mean, variance, float(lower), float(upper)


def _window(n: npt.NDArray, mean: float, variance: float) -> tuple[int, int]:
    """``(size, offset)`` of the counts the distribution is computed at:
    every count from 0 to the number of units, or a window around the
    mean 12 standard deviations and 60 wide on either side, outside which
    the mass is below 1e-30 (Bernstein's inequality)."""
    total = int(round(float(np.sum(n))))
    half = int(np.ceil(12 * np.sqrt(variance) + 60))
    if 2 * half + 1 >= total + 1:
        return total + 1, 0
    size = 2 * half + 1
    return size, int(np.clip(round(mean) - half, 0, total + 1 - size))


def _refined_normal_cdf(
    p: npt.NDArray, n: npt.NDArray, mean: float, variance: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The counts of the window and the refined normal approximation of
    their cumulative probabilities (Volkova, 1996): the normal with a
    continuity and a skewness correction,
    :math:`\\Phi(x) + \\gamma (1 - x^2) \\phi(x) / 6` at
    :math:`x = (k + 1/2 - \\mu) / \\sigma`."""
    from scipy.special import ndtr

    size, offset = _window(n, mean, variance)
    values = offset + np.arange(size, dtype=float)
    sd = np.sqrt(variance)
    skew = float(np.sum(n * p * (1 - p) * (1 - 2 * p))) / sd**3
    x = (values + 0.5 - mean) / sd
    phi = np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)
    cdf = ndtr(x) + skew * (1 - x**2) * phi / 6
    return values, np.clip(np.maximum.accumulate(cdf), 0.0, 1.0)


def _poisson_binomial_pmf(
    p: npt.NDArray, n: npt.NDArray, mean: float, variance: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The distribution of the sum of independent ``Binomial(n_i, p_i)``.

    From its characteristic function
    :math:`\\prod_i (1 - p_i + p_i e^{i\\omega})^{n_i}` at the ``M``
    Fourier frequencies (the DFT-CF method; Hong, 2013): exact when ``M``
    is the number of units plus one. A large fleet uses a window of ``M``
    values around the mean instead, wide enough (12 standard deviations
    and 60 on either side) that the mass outside it, which would wrap
    into it, is below 1e-30 by Bernstein's inequality. Returns the counts
    and their probabilities.
    """
    size, offset = _window(n, mean, variance)
    keep = (p > 0) & (n > 0)
    p, n = p[keep], n[keep]
    omega = 2 * np.pi * np.arange(size) / size
    log_cf = np.zeros(size, dtype=complex)
    step = max(1, _CHUNK // max(size, 1))
    for start in range(0, p.size, step):
        pc = p[start : start + step, None]
        nc = n[start : start + step, None]
        z = 1 - pc + pc * np.exp(1j * omega)
        # An exact zero (p = 1/2 at omega = pi) is a factor of 0.
        z = np.where(z == 0, 1e-300, z)
        log_cf += np.sum(nc * np.log(z), 0)
    cf = np.exp(log_cf - 1j * omega * offset)
    pmf = np.clip(np.fft.fft(cf).real / size, 0.0, None)
    pmf /= pmf.sum()
    return offset + np.arange(size, dtype=float), pmf
