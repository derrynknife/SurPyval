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
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.ids import plain_ids
from surpyval.utils.model_data import event_data
from surpyval.utils.rng import as_generator
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import caller_stacklevel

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
    #: count. 0 for the other renewal models, ``None`` for the rest.
    infinite: npt.NDArray | None = None
    #: The expected failures in ``(0, horizon[k]]`` given that there are not
    #: infinitely many: ``expected`` where ``infinite`` is 0, and ``None``
    #: where that is.
    finite_expected: npt.NDArray | None = None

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
            value = getattr(self, f.name)
            if isinstance(value, np.ndarray):
                value = to_native(value)
            elif isinstance(value, (np.generic, float)):
                value = to_native(value)
            out[f.name] = value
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
      ``finite_expected`` the expected number without them.
    - a Poisson process with a shared frailty (a ``SharedFrailtyModel``,
      from ``fit(..., frailty=...)``): the units of a cluster share an
      unobserved factor on their intensity, so their counts are not
      Poisson. A fitted cluster's frailty is that given its history
      (with a gamma frailty its count ahead is negative binomial), a
      new unit's is the frailty distribution itself; the fleet's count
      is the sum over the clusters, and its interval is that of its
      exact distribution, wider than the Poisson one.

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
        For a renewal model only: simulate this many futures of each unit
        for the variance and the intervals, in place of calculating them.
        Not given, they are calculated, or taken from 10,000 where they
        cannot be. Keyword only.
    random_state : int or numpy.random.Generator, optional
        The seed of a renewal model's simulation. Keyword only. Every
        other model's forecast is exact, with nothing to simulate, so it
        ignores ``random_state`` (it is accepted so that one call serves a
        loop over model types; #666).
    cluster : array_like, optional
        For a shared-frailty model only, with ``age``: the cluster of
        each unit, whose units share a frailty. A label of a fitted
        cluster stands for that cluster, with its history; any other is
        a new cluster. By default each unit is a new cluster of its own.
        Keyword only.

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
    covariates), and the model as known: the interval is that of the
    count, not of the model's estimate, so it is narrower than an
    interval that also carried the uncertainty of the fit. Comparing the
    forecasts of several plausible models shows how much the
    extrapolation depends on the choice.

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
    next 100 hours of three systems at 200, 500 and 900 hours.

    >>> from surpyval.recurrent import CrowAMSAA
    >>> nhpp = CrowAMSAA.from_params([50.0, 1.3])
    >>> repairs = surv.forecast(nhpp, age=[200.0, 500.0, 900.0],
    ...                         horizon=100.0)
    >>> repairs.per_unit.round(3)
    array([[4.208],
           [5.337],
           [6.289]])
    >>> repairs.expected.round(3), repairs.lower, repairs.upper
    (array([15.833]), array([9.]), array([24.]))
    """
    check_alpha_ci(alpha_ci)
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
    kind = _recurrent_kind(model)
    # random_state is ignored where the forecast is exact (#666): a loop
    # over model types passes it to every one.
    if kind != "renewal" and items is not None:
        raise ValueError(
            "items sets the number of simulated futures of a renewal "
            "model's forecast; this model's forecast is exact, so there is "
            "nothing to simulate"
        )
    if kind != "frailty" and cluster is not None:
        raise ValueError(
            "cluster names the units that share a frailty, for a "
            "shared-frailty model's forecast (a fit with frailty=...); "
            "this model has no frailty"
        )
    if kind == "renewal":
        return _renewal_forecast(
            model, age, h, Z, n, limit, alpha_ci, items, random_state
        )
    if kind == "frailty":
        return _frailty_forecast(model, age, h, Z, n, limit, alpha_ci, cluster)
    if kind == "intensity":
        return _intensity_forecast(model, age, h, Z, n, limit, alpha_ci)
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
    a shared frailty, else ``None``."""
    from surpyval.recurrent.competing_risks.parametric import (
        CauseSpecificNHPP,
    )
    from surpyval.recurrent.competing_risks.regression import (
        CauseSpecificProportionalIntensity,
    )
    from surpyval.recurrent.parametric.parametric_recurrence import (
        ParametricRecurrenceModel,
    )
    from surpyval.recurrent.regression.proportional_intensity import (
        ProportionalIntensityModel,
    )
    from surpyval.recurrent.renewal.renewal_model import RenewalModel
    from surpyval.recurrent.shared_frailty import SharedFrailtyModel

    if isinstance(model, SharedFrailtyModel):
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


def _intensity_forecast(
    model: Any,
    age: Any,
    h: npt.NDArray,
    Z: Any,
    n: Any,
    limit: Any,
    alpha_ci: float,
) -> Forecast:
    """:func:`forecast` for a Poisson process: every failure counted."""
    from surpyval.recurrent.regression.proportional_intensity import (
        ProportionalIntensityModel,
    )

    regression = isinstance(model, ProportionalIntensityModel)
    if callable(getattr(model, "_superposed", None)):
        # A cause-specific model: events of every type, the sum of its
        # independent Poisson processes, which is one too.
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
    return Forecast(
        horizon=h,
        probability=-np.expm1(-mean),
        n=counts,
        expected=total,
        variance=total.copy(),
        lower=lower,
        upper=upper,
        period_expected=period_total,
        period_lower=period_lower,
        period_upper=period_upper,
        alpha_ci=float(alpha_ci),
        per_unit=mean,
        units=units,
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


def _frailty_forecast(
    model: Any,
    age: Any,
    h: npt.NDArray,
    Z: Any,
    n: Any,
    limit: Any,
    alpha_ci: float,
    cluster: Any,
) -> Forecast:
    """:func:`forecast` for a Poisson process with a shared frailty:
    every failure counted, the clusters' counts mixed over what is known
    of their frailties."""
    from surpyval.recurrent.shared_frailty import (
        frailty_moments,
        mixed_poisson_log_moment,
    )

    if n is not None:
        raise ValueError(
            "n is not taken for a shared-frailty model: units that share "
            "a frailty are named by cluster, and each other unit has its "
            "own, so give one age per unit"
        )
    fitted = {}
    if model.cluster_ids is not None:
        fitted = {
            label: (float(e), float(a))
            for label, e, a in zip(
                model.cluster_ids, model.cluster_events, model.cluster_exposure
            )
        }
    units = None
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
) -> Forecast:
    """:func:`forecast` for a renewal model: the expected numbers
    calculated from each unit's current state, and the rest from each unit
    simulated forward from it."""
    if Z is not None:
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
    states = model._states(None if age is None else _ages(age))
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
    if per_unit is not None and not given:
        # (one that is infinite says nothing of how many are likely)
        most = np.max(per_unit, initial=0, where=np.isfinite(per_unit))
        if most <= _MOST_AHEAD:
            spread = _calculated_spread(model, states, span, level)
    if spread is None:
        totals, period, averages = _simulated_counts(
            model, states, span, items, random_state
        )
        spread = _simulated_spread(totals, period, level)
    else:
        items = None
    if per_unit is None:
        per_unit = averages
        known = _runs_away(model, states, span)
        if known is not None:
            per_unit[known[0]] = np.inf
    variance, lower, upper, p_lower, p_upper, infinite, rest = spread
    expected = per_unit.sum(axis=0)
    endless = np.isposinf(expected)
    if endless.any():
        warnings.warn(
            "The expected number of failures is infinite: "
            f"{model._why_infinite()}. By the last horizon that has the "
            f"probability {infinite[-1]:.3g} (the result's infinite)"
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
        simulations=items,
        expected_simulated=simulated,
        infinite=infinite,
        finite_expected=np.where(endless, rest, expected),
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


def _simulated_counts(
    model: Any,
    states: Any,
    span: npt.NDArray,
    items: int,
    random_state: Any,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The failures of all the units together in each of ``items``
    simulated futures over each ``span`` ahead, those over each period from
    one to the next, and each unit's average over the futures. ``inf`` is a
    future in which a unit's failures have piled up by then; they count as so
    many in each later period, for as long as the unit is watched."""
    from surpyval.recurrent.simulation import (
        MAX_EVENTS_WARNING,
        STALLED_WARNING,
    )

    k, n_h = span.shape
    totals = np.zeros((items, n_h))
    period = np.zeros((items, n_h))
    averages = np.zeros((k, n_h))
    if not np.any(span > 0):
        return totals, period, averages
    before = np.c_[np.zeros(k), span[:, :-1]]
    rng, until = as_generator(random_state), float(span.max())
    size = max(1, _HISTORIES_AT_ONCE // items)
    endless = _runs_away(model, states, span)
    stalled = hit_max = False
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
        if cut.any():
            number = np.bincount(unit * items + replicate, minlength=stop.size)
            most = cut & (number.reshape(stop.shape) >= _MOST_EVENTS)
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
                away &= endless[0][units, j][:, None]
                away |= endless[1][units, j][:, None]
            totals[away.any(axis=0), j] = np.inf
            watched = (span[units, j] > before[units, j])[:, None]
            period[(away & watched).any(axis=0), j] = np.inf
            averages[units[away.any(axis=1)], j] = np.inf
        # Any others were cut short of failures they would have had.
        short = cut & ~away & (stop < span[units, -1][:, None])
        hit_max |= bool((short & most).any())
        stalled |= bool((short & ~most).any())
    if stalled:
        warnings.warn(STALLED_WARNING, stacklevel=caller_stacklevel())
    if hit_max:
        warnings.warn(
            MAX_EVENTS_WARNING.format(_MOST_EVENTS),
            stacklevel=caller_stacklevel(),
        )
    return totals, period, averages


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
