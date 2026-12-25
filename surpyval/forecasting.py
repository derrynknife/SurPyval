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
reduction in force). The expected numbers are calculated from it, and the
variance and the intervals are read off simulated futures.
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
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import caller_stacklevel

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
    #: the intervals (a renewal model); ``None`` where they are exact.
    simulations: int | None = None
    #: Whether the expected numbers are averages over those futures too:
    #: a renewal model whose expected number is not calculated.
    expected_simulated: bool = False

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
      The expected numbers are calculated from it, as the model's ``mcf``
      is from new; the variance and the intervals are those of ``items``
      simulated futures of each unit. For the few models whose expected
      number is not calculated (``ARA`` and ``ARI`` with a finite memory
      of 2 or more, ``GeneralizedOneRenewal`` with ``q < 0`` or a
      discrete lifetime, and a lifetime with a longest value) it is the
      average over those futures too, and the result's
      ``expected_simulated`` is ``True``.
    - a Poisson process with a shared frailty (a ``SharedFrailtyModel``,
      from ``fit(..., frailty=...)``, or a ``CauseSpecificFrailty``, whose
      items are the clusters, for events of every type): the units of a
      cluster share an unobserved factor on their intensity, so their
      counts are not Poisson. A fitted cluster's frailty is that given its
      history (with a gamma frailty its count ahead is negative binomial),
      a new unit's is the frailty distribution itself; the fleet's count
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
        For a renewal model only: the number of simulated futures of
        each unit behind the variance and the intervals (default 1000).
        Keyword only.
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
        If the calculation of a renewal model's expected numbers does not
        settle: they are then the averages of the simulated futures.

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
    h = _horizons(horizon)
    kind = _recurrent_kind(model)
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
            "shared-frailty model's forecast (a fit with frailty=...); "
            "this model has no frailty"
        )
    if kind == "renewal":
        return _renewal_forecast(
            model, age, h, Z, n, limit, alpha_ci, items, random_state
        )
    if kind == "nested":
        if n is not None:
            raise ValueError(_NO_N.format("a nested-frailty"))
        return _nested_forecast(model, age, h, Z, limit, alpha_ci, cluster)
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
    a shared frailty, else ``None``."""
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
    new ones), and their cumulative intensities at frailty 1 to each horizon
    and over each period."""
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
    return units, labels, items, at_one, period_one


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
    units, labels, _, at_one, period_one = _frailty_units(
        model, age, h, Z, limit, cluster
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


def _nested_ends(
    model: Any,
    rows: tuple[npt.NDArray, npt.NDArray, npt.NDArray],
    ahead: npt.NDArray,
    mean: float,
    variance: float,
    level: tuple[float, float],
) -> tuple[float, float]:
    """The equal-tailed interval of the count of items whose cumulative
    intensities ahead are ``ahead``; ``rows`` are their events so far, their
    cumulative intensities until now and their clusters, coded from 0 (an item
    not forecast has its history there and 0 ahead).

    The distribution comes from its generating function on the unit circle,
    a product over the clusters: exact but for rounding once the circle has
    more points than the count can reach."""
    from scipy.interpolate import make_interp_spline

    from surpyval.recurrent.nested_frailty import log_complex_moments

    if not (np.isfinite(mean) and np.isfinite(variance)):
        return np.nan, np.nan
    if mean == 0:
        return 0.0, 0.0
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

    def log_g(angle: npt.NDArray) -> npt.NDArray:
        """The log of the generating function at ``e^{-i angle}``, for
        increasing angles, on one branch; ``-inf`` where the function is
        below ``e^-36``."""
        out = np.full(angle.size, -np.inf, dtype=complex)
        for start in range(0, angle.size, block):
            turn = angle[start : start + block]
            c = 2.0 * np.sin(turn / 2) ** 2 + 1j * np.sin(turn)
            out[start : start + block] = log_moment(c) - base
            # (its size with ``c`` real bounds all that is further round)
            if (log_moment(c[-1:].real + 0j)[0] - base).real < -36.0:
                break
        return out

    def on_circle(size: int) -> npt.NDArray:
        """The generating function at half the points of a circle of
        ``size`` (the other half is its mirror image). Its log is smooth in
        the log of the angle, so on a large circle it is interpolated."""
        angle = 2.0 * np.pi * np.arange(1, size // 2 + 1) / size
        if size <= 2048:
            log = log_g(angle)
        else:
            top = np.log(np.pi)
            knots = np.linspace(
                np.log(angle[0]),
                top,
                2 + int(64 * (top - np.log(angle[0]))),
            )
            values = log_g(np.exp(knots))
            seen = np.isfinite(values.real)
            s, values = knots[seen], values[seen]
            inside = angle <= np.exp(s[-1]) * (1 + 1e-12)
            log = np.full(angle.size, -np.inf, dtype=complex)
            log[inside] = make_interp_spline(s, values, k=5)(
                np.log(angle[inside])
            )
        out = np.ones(size // 2 + 1, dtype=complex)
        out[1:] = np.exp(np.where(np.isfinite(log.real), log, -800.0))
        return out

    size = 64
    while size < mean + 12.0 * np.sqrt(variance) + 30:
        size *= 2
    before = None
    while True:
        pmf = np.fft.irfft(on_circle(size), size)
        cdf = np.cumsum(np.clip(pmf, 0.0, None))
        ends = (
            float(np.searchsorted(cdf, level[0] - 1e-9, side="left")),
            float(np.searchsorted(cdf, level[1] - 1e-9, side="left")),
        )
        # A circle too small folds the upper tail back onto small counts
        if ends == before or size > 2**24:
            return ends
        before = ends
        size *= 2


def _nested_forecast(
    model: Any,
    age: Any,
    horizon: Any,
    Z: Any,
    limit: Any,
    alpha_ci: float,
    cluster: Any,
    chosen: Any = None,
) -> Forecast:
    """:func:`forecast` for a Poisson process with a frailty of each unit
    within its cluster's: every failure counted, the counts mixed over what
    is known of both."""
    h = _horizons(horizon)
    if chosen is not None and age is not None:
        raise ValueError(
            "units picks fitted items to forecast, so it goes without age; "
            "with age the units are new ones: leave out units"
        )
    units, labels, items, at_one, period_one = _frailty_units(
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
    names = list(dict.fromkeys(labels))
    of_unit = np.array([names.index(label) for label in labels], dtype=int)

    # Each cluster's frailty given its fitted items' histories
    n_all = np.asarray(model.item_events, dtype=float)
    A_all = np.asarray(model.item_exposure, dtype=float)
    group = np.asarray(model._of_cluster, dtype=int)
    fitted = {label: g for g, label in enumerate(model.cluster_ids or [])}
    v, p = model._known(n_all, A_all, group, len(fitted))
    v_new, p_new = model._known(
        np.zeros(1), np.zeros(1), np.zeros(1, dtype=int), 1
    )
    place = {item: j for j, item in enumerate(model.item_ids or [])}
    theta = model.theta_item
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
        if theta > 0:
            shape, rate = model._own(n_g[:, None], v_g * A_g[:, None])
            shape = np.broadcast_to(shape, rate.shape)
            scale = v_g / rate
        else:
            scale = np.broadcast_to(v_g, (rows.size, v_g.size))
            shape = np.full(scale.shape, np.inf)
        parts.append((rows, p_g, shape, scale))
    level = (alpha_ci / 2, 1 - alpha_ci / 2)

    # The histories of the clusters' items, then the units: an item that is
    # forecast is its own row, a new one a row without a history
    position = {fitted[k]: g for g, k in enumerate(names) if k in fitted}
    old = np.flatnonzero(np.isin(group, list(position)))
    row_of = {j: at for at, j in enumerate(old.tolist())}
    if items is None:
        extra = len(labels)
        at_row = old.size + np.arange(extra)
        of_new = of_unit
    else:
        extra = 0
        at_row = np.array([row_of[place[item]] for item in items], dtype=int)
        of_new = np.zeros(0, dtype=int)
    rows_all = (
        np.r_[n_all[old], np.zeros(extra)],
        np.r_[A_all[old], np.zeros(extra)],
        np.r_[
            np.array([position[g] for g in group[old].tolist()], dtype=int),
            of_new,
        ],
    )

    def summaries(per_unit: npt.NDArray) -> list:
        out = []
        for j in range(h.size):
            each = [
                _nested_moments(p_g, shape, scale * per_unit[rows, j][:, None])
                for rows, p_g, shape, scale in parts
            ]
            mean, variance = (float(sum(m)) for m in zip(*each))
            ahead = np.zeros(old.size + extra)
            ahead[at_row] = per_unit[:, j]
            out.append(
                (
                    mean,
                    variance,
                    *_nested_ends(
                        model, rows_all, ahead, mean, variance, level
                    ),
                )
            )
        return out

    expected = np.empty(at_one.shape)
    none = np.empty(at_one.shape)
    for rows, p_g, shape, scale in parts:
        m = at_one[rows][:, :, None] * scale[:, None, :]
        if theta > 0:
            expected[rows] = (m * shape[:, None, :]) @ p_g
            none[rows] = np.exp(-shape[:, None, :] * np.log1p(m)) @ p_g
        else:
            expected[rows] = m @ p_g
            none[rows] = np.exp(-m) @ p_g
    cum, per = summaries(at_one), summaries(period_one)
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
    items = 1000 if items is None else int(items)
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
    counts = np.zeros((k, items, h.size))
    if np.any(span > 0):
        unit, replicate, ahead = model._simulate_from_states(
            states, float(span.max()), items, random_state
        )
        cell = unit * items + replicate
        for j in range(h.size):
            keep = ahead <= span[unit, j]
            counts[:, :, j] = np.bincount(
                cell[keep], minlength=k * items
            ).reshape(k, items)
    totals = counts.sum(axis=0)
    period = np.diff(
        np.concatenate([np.zeros((items, 1)), totals], axis=1), axis=1
    )
    level = [alpha_ci / 2, 1 - alpha_ci / 2]
    lower, upper = np.quantile(totals, level, axis=0, method="inverted_cdf")
    p_lower, p_upper = np.quantile(
        period, level, axis=0, method="inverted_cdf"
    )
    per_unit = _calculated_counts(model, states, span)
    simulated = per_unit is None
    if per_unit is None:
        per_unit = counts.mean(axis=1)
    expected = per_unit.sum(axis=0)
    units = None if states.units is None else np.asarray(states.units)
    return Forecast(
        horizon=h,
        probability=prob,
        n=np.ones(k),
        expected=expected,
        variance=totals.var(axis=0, ddof=1),
        lower=lower.astype(float),
        upper=upper.astype(float),
        period_expected=np.diff(expected, prepend=0.0),
        period_lower=p_lower.astype(float),
        period_upper=p_upper.astype(float),
        alpha_ci=float(alpha_ci),
        per_unit=per_unit,
        units=units,
        simulations=items,
        expected_simulated=simulated,
    )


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
