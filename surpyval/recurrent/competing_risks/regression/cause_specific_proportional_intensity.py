"""
Cause-specific proportional-intensity regression: recurrent events of
several mutually exclusive types (marks ``e``) on items described by
covariates.

This is the regression counterpart of :class:`CauseSpecificNHPP`. Each
event type has its own baseline intensity and its own coefficients,

.. math::
    \\lambda_k(t \\mid Z) = \\lambda_{0k}(t)\\, e^{\\beta_k' Z},

so a covariate can raise the rate of one type of event and leave another
alone. For a marked Poisson process the types are **independent thinned
Poisson processes**, so the likelihood factorises over them: each type's
parameters are the maximum-likelihood proportional-intensity fit to that
type's events over every item's *full* observation window, the other
types' events ignored, exactly as a censored period would be. So each
type is fitted by the ordinary proportional-intensity fitters
(``ProportionalIntensityHPP`` / ``ProportionalIntensityNHPP``) and is an
ordinary :class:`ProportionalIntensityModel`; nothing here has a likelihood
of its own.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval.recurrent.competing_risks.parametric.cause_specific_nhpp import (
    CauseSpecificNHPP,
    cause_rows,
    event_labels,
    naming_the_cause,
    parameter_interval,
    refuse_no_cause,
)
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.parametric import HPP, Duane
from surpyval.recurrent.parametric.counting_process import (
    CountingProcess,
    exact_bounds_of,
)
from surpyval.recurrent.parametric.parametric_recurrence import (
    OPPOSITE_BOUND,
    ParametricRecurrenceModel,
)
from surpyval.recurrent.parametric.spline_nhpp import refuse_spline
from surpyval.recurrent.regression.hpp_proportional_intensity import (
    ProportionalIntensityHPP,
)
from surpyval.recurrent.regression.nhpp_proportional_intensity import (
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.regression.proportional_intensity import (
    ProportionalIntensityModel,
)
from surpyval.recurrent.regression.tvc import (
    ProportionalIntensityTVCFitMixin,
    handle_recurrent_tvc,
    handle_recurrent_tvc_timeline,
)
from surpyval.recurrent.serialisation import (
    intensity_dist_by_name,
    saved_dist,
)
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
    ordered_labels,
)
from surpyval.univariate.information_criteria import SummedCriteriaMixin
from surpyval.univariate.regression._aliasing import (
    collect_aliased,
    dataframe_covariates,
    warn_collected,
)
from surpyval.univariate.regression.regression_data import named_covariates
from surpyval.utils.data_formats import is_missing_event
from surpyval.utils.dataframe import (
    as_pandas,
    column_arguments,
    fit_from_columns,
    refuse_recurrent_column_names,
)
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.errors import NotAvailable
from surpyval.utils.event_history_data import (
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.linalg import delta_method_se, log_transformed_cb
from surpyval.utils.model_data import RecurrentData
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import combined_gap, combined_maximum
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    notes_text,
    takes_terminal_column,
)
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    refuse_right_truncation,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_bound_method,
    check_option,
    unknown_cause_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import (
    stays_in_every_part,
    wald_needs_a_maximum,
)
from surpyval.utils.warnings import caller_stacklevel, warn_no_covariance
from surpyval.utils.ways_out import names_its_missing_bounds, who_takes

_NAME = "CauseSpecificProportionalIntensity"

# What each method this model does not have yet says to use instead
# (principles 2 and 22). ``{model}`` is "model.models[event]", one event
# type's own fitted proportional-intensity model.
_PER_TYPE = (
    "Each event type is an ordinary proportional-intensity model, a "
    "Poisson process of its own: call {name} on model.models[event] for "
    "one type"
)
_NOT_AVAILABLE = {
    "diagnose": _PER_TYPE + ", and compare candidate baselines and "
    "covariates over every type with aic() and bic().",
    "residuals": _PER_TYPE + ".",
    "cramer_von_mises": _PER_TYPE + ".",
    "trend_test": _PER_TYPE
    + ", or read each type's trend parameter and its interval from "
    "summary().",
    "plot": _PER_TYPE
    + ", or plot cif(x, Z, event) and total_cif(x, Z) with their bounds "
    "(cif_cb, total_cif_cb) against x at a covariate row of interest.",
    "count_terminated_simulation": _PER_TYPE
    + " (at one covariate vector Z); the types are independent, so their "
    "simulated events can be pooled.",
    "count_terminated_simulation_data": _PER_TYPE
    + " (at one covariate vector Z); the types are independent, so their "
    "simulated events can be pooled.",
    "time_terminated_simulation": _PER_TYPE
    + " (at one covariate vector Z); the types are independent, so their "
    "simulated events can be pooled.",
    "time_terminated_simulation_data": _PER_TYPE
    + " (at one covariate vector Z); the types are independent, so their "
    "simulated events can be pooled.",
    "mcf": "The expected number of events is exact for this model: use "
    "cif(x, Z, event) for one type and total_cif(x, Z) for every type "
    "(cif_tvc and total_cif_tvc along a covariate schedule).",
    "forecast": "For the expected number of events of an item of age a "
    "over the next h, use total_cif_tvc(a + h, Z, xl=[a], given=a) (every "
    "type) or cif_tvc(a + h, Z, event, xl=[a], given=a) (one type), with "
    "bounds from total_cb_tvc and cb_tvc; for one type's forecast with "
    "its prediction interval, surpyval.forecast(model.models[event], "
    "age, horizon, Z=Z).",
    "growth": "The baseline's trend does not depend on the covariates: "
    "read each type's trend parameter (beta of CrowAMSAA and CoxLewis, "
    "alpha of Duane) and its interval from summary(), and each type's "
    "intensity at a covariate row from iif(x, Z, event) and iif_cb.",
}


def _not_available(name: str) -> Callable[..., Any]:
    """A method that refuses, saying what to use instead."""
    instead = _NOT_AVAILABLE[name].format(name=name + "()")

    def refuse(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise NotAvailable(
            f"{name}() is not available on a {_NAME} model yet. {instead}"
        )

    refuse.__name__ = name
    refuse.__qualname__ = f"{_NAME}.{name}"
    refuse.__doc__ = (
        f"Not available on this model yet: raises a "
        f"``ValueError`` that says what to use instead. "
        f"{instead}\n\n"
        "        Examples\n"
        "        --------\n"
        "        >>> from surpyval.recurrent import (\n"
        "        ...     HPP, CauseSpecificProportionalIntensity,\n"
        "        ... )\n"
        "        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, "
        "38, 60]\n"
        "        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]\n"
        "        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]\n"
        '        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", '
        "None,\n"
        '        ...      "a", "a", "b", None]\n'
        "        >>> harsh = [0] * 5 + [1] * 9\n"
        "        >>> model = CauseSpecificProportionalIntensity.fit(\n"
        "        ...     x, harsh, i=i, c=c, e=e, baseline=HPP\n"
        "        ... )\n"
        "        >>> try:\n"
        f"        ...     model.{name}()\n"
        "        ... except ValueError as error:\n"
        f"        ...     print(str(error)[:{len(name) + 19}])\n"
        f"        {name}() is not available\n"
    )
    return refuse


def _fitter(baseline: Any) -> tuple[Any, dict]:
    """The single-type fitter for ``baseline`` and the options that name
    the baseline to it."""
    if exact_bounds_of(baseline) == "HPP":
        return ProportionalIntensityHPP, {}
    refuse_spline(baseline, "CauseSpecificProportionalIntensity")
    if not isinstance(baseline, CountingProcess):
        raise ValueError(
            "baseline must be an intensity model from surpyval.recurrent "
            "(HPP, Duane, CrowAMSAA or CoxLewis), the baseline of every "
            f"event type; got {baseline!r}"
        )
    return ProportionalIntensityNHPP, {"baseline": baseline}


def _marks(e: Any, nrow: int | None = None) -> np.ndarray:
    """``e`` as an object array, one mark per row, a missing value (``NaN``,
    pandas ``NA``) as ``None``."""
    if e is None:
        raise ValueError(
            "e (the event type of each failure) is required for a "
            "cause-specific model: give the type of each failure row, and "
            "None on the other rows."
        )
    try:
        values = list(e)
    except TypeError:
        raise ValueError(
            "e must hold one event type per row (None on a row that is "
            f"not a failure); got {e!r}"
        ) from None
    out = np.empty(len(values), dtype=object)
    for k, value in enumerate(values):
        out[k] = None if is_missing_event(value) else value
    if nrow is not None and out.shape[0] != nrow:
        raise ValueError(
            "i and e must have the same length; e has "
            f"{out.shape[0]} value(s), expected {nrow} rows"
        )
    return out


class _TimeVaryingFrame(ProportionalIntensityTVCFitMixin):
    """The single-type models' reader of a DataFrame of time-varying
    rows, used for this model's ``_from_df`` forms."""


_FRAME = _TimeVaryingFrame()


@refuses_fit_bayes(
    "CauseSpecificProportionalIntensity",
    NO_TARGET,
    "Use ProportionalIntensityNHPP.fit_bayes on the events of one cause at "
    "a time: the causes have likelihoods of their own.",
)
@names_its_missing_bounds
class CauseSpecificProportionalIntensity(
    SummedCriteriaMixin, SerialisableMixin
):
    """
    Proportional-intensity regression for a recurrent process with
    several event types (failure modes): each type has its own baseline
    intensity and its own covariate coefficients,

    .. math::
        \\lambda_k(t \\mid Z) = \\lambda_{0k}(t)\\, e^{\\beta_k' Z}.

    It is the regression counterpart of :class:`CauseSpecificNHPP`. The
    types of a marked Poisson process are independent, so each is fitted
    by the single-type regression (``ProportionalIntensityHPP`` for
    ``baseline=HPP``, else ``ProportionalIntensityNHPP``) to its own
    events over every item's whole observation window. The fitted
    per-type models, each an ordinary
    :class:`~surpyval.recurrent.regression.proportional_intensity.ProportionalIntensityModel`,
    are in ``models[event]``; the methods here take the type as ``event``
    after the covariates ``Z``, and ``total_`` in front sums over the
    types.

    Attributes
    ----------
    event_types : list
        The event types, in a fixed order.
    models : dict
        Each type's fitted ``ProportionalIntensityModel``.
    baseline : CountingProcess
        The baseline intensity model of every type.
    feature_names : list of str or None
        The covariates' column names (a DataFrame ``Z``, or the
        ``_from_df`` forms), which name the coefficients; ``None`` for an
        array ``Z``, whose coefficients are ``coef_0``, ``coef_1``, ...
    is_tvc : bool
        Whether the model was fitted to covariates that change over time
        (``fit_tvc``, ``fit_tvc_timeline``).

    Examples
    --------
    Four pumps watched for 60 months, two of them (3 and 4) in harsh
    service. Each failure is of the seal (``"a"``) or the bearing
    (``"b"``); the ``c=1`` rows end each pump's record:

    >>> from surpyval.recurrent import HPP, CauseSpecificProportionalIntensity
    >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
    >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
    >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
    ...      "a", "a", "b", None]
    >>> harsh = [0] * 5 + [1] * 9
    >>> model = CauseSpecificProportionalIntensity.fit(
    ...     x, harsh, i=i, c=c, e=e, baseline=HPP
    ... )
    >>> model
    Cause-specific proportional intensity (Constant baseline) with causes: \
['a', 'b']

    Seal failures: 2 in the 120 pump-months of normal service and 5 in
    the 120 of harsh service, a rate ratio of 2.5. Bearing failures: 1
    and 2, a rate ratio of 2:

    >>> model.coefficients()["exp(coef)"].round(2)
    event  covariate
    a      coef_0       2.5
    b      coef_0       2.0
    Name: exp(coef), dtype: float64

    The expected number of failures of a pump in harsh service by month
    60, of each type and in total:

    >>> model.cif(60, [1], "a").round(2), model.cif(60, [1], "b").round(2)
    (np.float64(2.5), np.float64(1.0))
    >>> model.total_cif(60, [1]).round(2)
    np.float64(3.5)

    The likelihood is the types' own, summed (they are separate
    factors), and the information criteria count the parameters of
    every type and the events of any type:

    >>> from surpyval.recurrent import (
    ...     HPP, CauseSpecificProportionalIntensity,
    ... )
    >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
    >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
    >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
    ...      "a", "a", "b", None]
    >>> harsh = [0] * 5 + [1] * 9
    >>> model = CauseSpecificProportionalIntensity.fit(
    ...     x, harsh, i=i, c=c, e=e, baseline=HPP
    ... )
    >>> each = [model.models[k].neg_ll() for k in model.event_types]
    >>> bool(abs(model.neg_ll() - sum(each)) < 1e-12)
    True

    Two parameters per type (a rate and a coefficient), and ten
    events:

    >>> bool(abs(model.aic() - (2 * 4 + 2 * model.neg_ll())) < 1e-12)
    True
    >>> import numpy as np
    >>> bool(abs(model.bic()
    ...          - (4 * np.log(10) + 2 * model.neg_ll())) < 1e-12)
    True
    """

    #: ``tr`` is an argument of the fits only to be refused where finite
    _refuses_right_truncation = True

    # What the fit made of the data it was given (from a SurpyvalData:
    # how the terminal flags a were read), shown by the repr; empty
    # for a fit from arrays.
    notes: tuple = ()

    # Populated by the fit classmethods; declared for the type checker.
    df: Any
    #: The fitted histories as a SurpyvalData with units i
    #: (``_event_data`` keeps what the fits work on).
    data = RecurrentData()
    event_types: list
    models: dict
    baseline: Any
    feature_names: list[str] | None = None
    # (documented under Attributes above; such a fit keeps no ``data``)
    is_tvc: bool = False
    # A restored model's saved inference: each type's parameter
    # covariance (None where its fit had none).
    _covariances: dict

    # -- fitting -----------------------------------------------------------

    @classmethod
    def _assemble(
        cls, event_types: list, models: dict, baseline: Any
    ) -> CauseSpecificProportionalIntensity:
        out = cls()
        out.event_types = list(event_types)
        out.models = models
        out.baseline = baseline
        out.feature_names = models[event_types[0]].feature_names
        return out

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @classmethod
    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        cls,
        data: Any,
        baseline: Any = Duane,
        init: ArrayLike | None = None,
    ) -> CauseSpecificProportionalIntensity:
        """
        Fit from prepared :class:`EventHistoryData` carrying event-type
        marks ``e`` and covariates ``Z``, as built by
        ``handle_xicn``. :meth:`fit` builds one from its arrays
        and calls this.

        Parameters
        ----------
        data : EventHistoryData
            Recurrent data with event types (``data.e``) and covariates
            (``data.Z``), exact events (``c=0``) and end-of-observation
            rows (``c=1``).
        baseline : CountingProcess, optional
            The baseline intensity model of every type, as for
            :meth:`fit`.
        init : array_like, optional
            Initial parameters for each type's search, as for :meth:`fit`.

        Returns
        -------
        CauseSpecificProportionalIntensity

        Examples
        --------
        >>> from surpyval import SurpyvalData
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> data = SurpyvalData(x, c, i=i, e=e, Z=harsh)
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     data, baseline=HPP
        ... )
        >>> model.event_types
        ['a', 'b']
        """
        fitter, options = _fitter(baseline)
        if data.e is None:
            raise ValueError(
                "The data has no event-type marks; pass `e` (the event "
                "type of each failure row, None on the other rows) to fit "
                "a cause-specific model."
            )
        if data.Z is None:
            raise ValueError(
                "EventHistoryData has no covariates; pass `Z` (one row "
                "per row of x, the same on every row of an item), or use "
                "CauseSpecificNHPP for event types without covariates."
            )
        if data.x.ndim != 1:
            raise ValueError(
                f"{_NAME} needs exact (1D) event times: counts of events "
                "in an interval (c=2, c=-1) carry no event type per "
                "event. Fit each type's own counts with "
                "ProportionalIntensityNHPP.fit instead."
            )
        # Selection on the first failure of any type, which a model of
        # each type apart cannot account for (#924)
        refuse_right_truncation(data, _NAME)
        unsupported = sorted(set(data.c.tolist()) - {0, 1})
        if unsupported:
            raise ValueError(
                f"{_NAME} takes exact events (c=0) and end-of-observation "
                f"rows (c=1) only; c has the code(s) {unsupported}. "
                + who_takes("inspected", "recurrent-causes-regression")
            )
        refuse_no_cause(data, baseline)
        windows = {
            item: CauseSpecificNHPP._item_window(data, item)
            for item in data.ids
        }
        Z = np.asarray(data.Z, dtype=float)
        Z_of = {item: Z[data.i == item][0] for item in data.ids}
        models = {}
        # One aliasing warning for the fits of every type (principle 22)
        with collect_aliased() as aliased:
            for cause in data.event_types:
                cx, ci, cc, ctl = cause_rows(data, cause, windows)
                cause_data = handle_xicn(
                    cx,
                    ci,
                    cc,
                    tl=ctl,
                    Z=np.array([Z_of[item] for item in ci]),
                )
                with naming_the_cause(cause):
                    models[cause] = fitter._fit_from_recurrent_data(
                        cause_data, init=init, **options
                    )
        warn_collected(aliased, "in the fit of each event type")
        out = cls._assemble(data.event_types, models, baseline)
        out.data = data
        return out

    @classmethod
    @ambiguous_item_ids("a regression's fit(x, Z, c, n)")
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        cls,
        x: ArrayLike,
        Z: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        e: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        tr: ArrayLike | None = None,
        baseline: Any = Duane,
        init: ArrayLike | None = None,
    ) -> CauseSpecificProportionalIntensity:
        """
        Fit the model to event times with their types and each item's
        (fixed) covariates.

        The arguments are those of the single-type regressions' ``fit``
        (``ProportionalIntensityNHPP.fit``), with the event type ``e`` of
        each row as :meth:`CauseSpecificNHPP.fit` takes it. Each type is
        fitted to its own events over every item's whole observation
        window, the other types' events left out.

        Parameters
        ----------
        x : array_like
            The event (and end-of-observation) times, pooled over items.
            Or a ``SurpyvalData`` with each row's unit ``i``, which
            holds the data: ``fit(data)``, with the other data
            arguments left out. Its rows are read as each unit's
            history (gaps as ``windows``, covariates that change
            within a unit by ``fit_tvc`` where the model has one),
            and the model's ``notes`` say what was made of the
            terminal flags ``a``.
        Z : array_like or dict
            Covariates: a matrix with one row per row of ``x`` (a 1-D
            array is a single covariate), a DataFrame (its column names
            then name the coefficients) or a ``{item: covariates}`` dict.
            They describe the item, so they must be the same on every row
            of an item; for covariates that change during an item's life
            use :meth:`fit_tvc`.
        i : array_like, optional
            The item each row belongs to. Defaults to a single item.
        c : array_like, optional
            Censoring flag of each row: 0 an observed event, 1 the
            right-censored end of an item's observation. Counts of events
            (``c=2``, ``c=-1``) are refused: they carry no type per event.
        n : array_like, optional
            The number of events each row stands for; every row stands
            for one, so ``n > 1`` is refused (repeat the row for
            simultaneous events). Defaults to 1.
        e : array_like
            The event type (mark) of each row; ``None`` / ``NaN`` on the
            end-of-observation rows. A mark may be any hashable label.
            Required.
        tl : array_like or scalar, optional
            Left-truncation (delayed-entry) time of each item, as for
            :meth:`CauseSpecificNHPP.fit`.
        tr : array_like or scalar, optional
            Accepted for a uniform interface; a finite value (right
            truncation) is refused, as for :meth:`CauseSpecificNHPP.fit`:
            give the end of an item's observation as a ``c=1`` row.
        baseline : CountingProcess, optional
            The baseline intensity model of every type: ``Duane`` (the
            default, as for ``ProportionalIntensityNHPP``), ``CrowAMSAA``
            or ``CoxLewis`` from ``surpyval.recurrent``, or ``HPP`` for
            constant rates (each type is then fitted by
            ``ProportionalIntensityHPP``).
        init : array_like, optional
            Initial parameters for each type's search: the baseline
            parameters followed by the covariate coefficients.

        Returns
        -------
        CauseSpecificProportionalIntensity
            The fitted model, with each type's
            ``ProportionalIntensityModel`` in ``models[event]``.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ...     ProportionalIntensityHPP,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> seal = model.models["a"]
        >>> seal.params.round(4), seal.coeffs.round(4)
        (array([0.0167]), array([0.9163]))

        Type ``"a"``'s fit is the single-type regression of its events
        alone, each pump still watched to month 60:

        >>> alone = ProportionalIntensityHPP.fit(
        ...     [20, 60, 30, 60, 8, 15, 40, 60, 12, 25, 60],
        ...     [0] * 4 + [1] * 7,
        ...     i=[1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4],
        ...     c=[0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1],
        ... )
        >>> alone.params.round(4), alone.coeffs.round(4)
        (array([0.0167]), array([0.9163]))
        """
        data = handle_xicn(x, i, c, n, tl=tl, tr=tr, Z=Z, e=e)
        return cls._fit_from_recurrent_data(data, baseline=baseline, init=init)

    @classmethod
    @ambiguous_item_ids(
        "a competing-risks regression's fit_from_df(df, x_col, e_col, "
        "Z_cols, c_col)",
        column=True,
    )
    @column_arguments("x", "i", "c", "n", "e", "tl", "tr")
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: str | list[str],
        e_col: str,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        **fit_options: Any,
    ) -> CauseSpecificProportionalIntensity:
        """
        Fit to an event log held in the columns of a
        :class:`pandas.DataFrame`, naming the columns to read. See
        :meth:`fit` for the meaning of each; ``Z_cols`` (a column name or
        a list of them) names the covariates, whose names then name the
        coefficients, and every other option of :meth:`fit`
        (``baseline``, ``init``, ``unit``) is passed to it.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> log = pd.DataFrame({
        ...     "month": [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25,
        ...               38, 60],
        ...     "pump": [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4],
        ...     "c": [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        ...     "mode": ["a", "b", None, "a", None, "a", "a", "b", "a",
        ...              None, "a", "a", "b", None],
        ...     "harsh": [0] * 5 + [1] * 9,
        ... })
        >>> model = CauseSpecificProportionalIntensity.fit_from_df(
        ...     log, x_col="month", Z_cols="harsh", e_col="mode",
        ...     i_col="pump", c_col="c", baseline=HPP,
        ... )
        >>> model.feature_names
        ['harsh']
        >>> model.coefficients()["coef"].round(4)
        event  covariate
        a      harsh        0.9163
        b      harsh        0.6931
        Name: coef, dtype: float64
        """
        refuse_recurrent_column_names(fit_options, "Z")
        model = fit_from_columns(cls, locals())
        # The columns name the coefficients.
        names = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
        model.feature_names = [str(name) for name in names]
        model.df = as_pandas(df)
        return model

    @classmethod
    @dataframe_covariates
    @takes_unit
    def fit_tvc(
        cls,
        i: ArrayLike,
        xl: ArrayLike,
        xr: ArrayLike,
        c: ArrayLike,
        Z: ArrayLike,
        n: ArrayLike | None = None,
        e: ArrayLike | None = None,
        baseline: Any = Duane,
        init: ArrayLike | None = None,
    ) -> CauseSpecificProportionalIntensity:
        """
        Fit the model to covariates that change over time, in start-stop
        format.

        Each row is one interval ``(xl, xr]`` of item ``i``'s history over
        which its covariate row ``Z`` is constant, exactly as the
        single-type regressions' ``fit_tvc``
        (``ProportionalIntensityNHPP.fit_tvc``) takes them, with the type
        ``e`` of the failure that ends a ``c = 0`` row. The covariates in
        force multiply each type's intensity by that type's own factor.
        Each type is fitted to the same rows with the rows that end in
        another type's failure read as ending in none (``c = 1``): for
        that type they are a change of row and nothing more.

        Parameters
        ----------
        i : array_like
            The item of each interval row.
        xl, xr : array_like
            The open-closed interval ``(xl, xr]`` of each row, in the
            item's own time (its age).
        c : array_like
            What ends the row at ``xr``: ``0`` a failure (of type ``e``),
            ``1`` no failure (a covariate change or the end of the item's
            record). A count of failures within a row (``c = 2``) is
            refused: it carries no type per failure.
        Z : array_like
            The covariate row in force on each interval (a 1-D array is a
            single covariate). A missing value raises a ``ValueError``.
        n : array_like, optional
            Accepted for a uniform interface; every row stands for one,
            so anything but 1 is refused.
        e : array_like
            The type of the failure ending each ``c = 0`` row; ``None`` /
            ``NaN`` on the other rows (a mark on a ``c = 1`` row is
            ignored). A failure row without a mark warns and counts
            towards no type, as in :meth:`fit`. Required.
        baseline : CountingProcess, optional
            The baseline intensity model of every type, as for
            :meth:`fit`.
        init : array_like, optional
            Initial parameters for each type's search: the baseline
            parameters followed by the covariate coefficients.

        Returns
        -------
        CauseSpecificProportionalIntensity
            The fitted model, with ``is_tvc`` set.

        Examples
        --------
        Two pumps watched for 20 months. The first runs at low load to
        month 10 and at high load after it; the second the other way
        round. Each failure is of the seal or the motor:

        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> i = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> xl = [0, 6, 10, 13, 17, 0, 3, 7, 10, 16]
        >>> xr = [6, 10, 13, 17, 20, 3, 7, 10, 16, 20]
        >>> c = [0, 1, 0, 0, 1, 0, 0, 1, 0, 1]
        >>> e = ["motor", None, "seal", "seal", None, "seal", "motor", None,
        ...      "seal", None]
        >>> high_load = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
        >>> model = CauseSpecificProportionalIntensity.fit_tvc(
        ...     i, xl, xr, c, high_load, e=e, baseline=HPP
        ... )
        >>> model.is_tvc
        True

        Seal failures: one in the 20 pump-months at low load and three in
        the 20 at high load. Motor failures: one in each:

        >>> model.coefficients()["exp(coef)"].round(3)
        event  covariate
        motor  coef_0       1.0
        seal   coef_0       3.0
        Name: exp(coef), dtype: float64

        The expected number of seal failures by months 12 and 24 of a
        pump that switches to high load at month 12:

        >>> model.cif_tvc([12, 24], [[0], [1]], "seal", xl=[0, 12]).round(3)
        array([0.6, 2.4])
        """
        fitter, options = _fitter(baseline)
        # The single-type fits' own checks of the rows (lengths, flags,
        # counts, overlaps), before the types are told apart.
        handle_recurrent_tvc(i, xl, xr, c, Z, n)
        ident = np.asarray(i)
        nrow = ident.shape[0]
        flags = np.asarray(c, dtype=float).astype(int)
        if np.any(flags == 2):
            raise ValueError(
                f"c = 2 (a count of failures within a row) is not taken by "
                f"{_NAME}: a count carries no event type per failure, and "
                "the rows of an item cannot overlap to hold one count per "
                "type. Fit each type's own counts with "
                "ProportionalIntensityNHPP.fit_tvc (or "
                "ProportionalIntensityHPP.fit_tvc) instead; the types are "
                "independent, so those fits are this model's."
            )
        marks = _marks(e, nrow)
        failed = flags == 0
        unmarked = failed & np.array([m is None for m in marks], dtype=bool)
        if unmarked.any():
            # As the fixed-covariate fit (and CauseSpecificNHPP) reads a
            # failure without a mark: it counts towards no type.
            warnings.warn(
                f"{int(unmarked.sum())} row(s) that end in a failure "
                "(c = 0) have no event type (e is missing). They count "
                "towards no type, so the types' intensities are "
                "underestimated by those failures; give their types if "
                "they are known.",
                stacklevel=caller_stacklevel(),
            )
        event_types = ordered_labels(marks[failed])
        if not event_types:
            raise ValueError(
                "The data has no failures (no c = 0 row), so no event "
                "type's intensity can be estimated."
            )
        models = {}
        with collect_aliased() as aliased:
            for cause in event_types:
                ends_in_cause = failed & label_mask(marks, cause)
                with naming_the_cause(cause):
                    models[cause] = fitter.fit_tvc(
                        ident,
                        xl,
                        xr,
                        np.where(ends_in_cause, 0, 1),
                        Z,
                        init=init,
                        **options,
                    )
        warn_collected(aliased, "in the fit of each event type")
        out = cls._assemble(event_types, models, baseline)
        out.is_tvc = True
        return out

    @classmethod
    def fit_tvc_timeline(
        cls,
        i: ArrayLike,
        x: ArrayLike,
        Z: ArrayLike,
        c: ArrayLike,
        n: ArrayLike | None = None,
        e: ArrayLike | None = None,
        **fit_options: Any,
    ) -> CauseSpecificProportionalIntensity:
        """
        Fit the model from each item's covariate *timeline*: a log with
        one row each time something happens to an item.

        The rows are those of the single-type regressions'
        ``fit_tvc_timeline``, with the type ``e`` of each failure row.
        The timeline is expanded to start-stop intervals and fitted as
        :meth:`fit_tvc`.

        Parameters
        ----------
        i : array_like
            The item of each timeline row.
        x : array_like
            The time of each row, strictly increasing within an item: the
            first is the item's entry, the last the end of its record.
        Z : array_like
            The covariate row in force from ``x`` until the item's next
            row; the value on an item's last row is ignored.
        c : array_like
            What happened at ``x``: ``0`` a failure (of type ``e``), ``1``
            no failure (the entry, a change of covariates or the end of
            the record). An item's first row is its entry and must be
            ``1``.
        n : array_like, optional
            Accepted for a uniform interface; anything but 1 is refused.
        e : array_like
            The type of the failure on each ``c = 0`` row; ``None`` /
            ``NaN`` on the others. Required.
        **fit_options
            Passed to :meth:`fit_tvc` (``baseline``, ``init``, ``unit``).

        Returns
        -------
        CauseSpecificProportionalIntensity
            The fitted model, with ``is_tvc`` set.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
        >>> x = [0, 6, 10, 13, 17, 20, 0, 3, 7, 10, 16, 20]
        >>> c = [1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1]
        >>> e = [None, "motor", None, "seal", "seal", None,
        ...      None, "seal", "motor", None, "seal", None]
        >>> load = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
        >>> model = CauseSpecificProportionalIntensity.fit_tvc_timeline(
        ...     i, x, load, c, e=e, baseline=HPP
        ... )
        >>> model.coefficients()["exp(coef)"].round(3)
        event  covariate
        motor  coef_0       1.0
        seal   coef_0       3.0
        Name: exp(coef), dtype: float64
        """
        ident = np.asarray(i)
        marks = _marks(e, ident.shape[0] if ident.ndim == 1 else None)
        i_ss, xl, xr, c_ss, Z_ss, n_ss = handle_recurrent_tvc_timeline(
            i, x, Z, c, n
        )
        # The rows as the timeline reader sorted them (by item, then
        # time), each interval ending at a row that is not an item's first
        order = np.lexsort((np.asarray(x, dtype=float), ident))
        sorted_ident = ident[order]
        later = np.r_[False, sorted_ident[1:] == sorted_ident[:-1]]
        return cls.fit_tvc(
            i_ss, xl, xr, c_ss, Z_ss, n_ss, marks[order][later], **fit_options
        )

    @classmethod
    def fit_tvc_from_df(
        cls,
        df: Any,
        i_col: str,
        xl_col: str,
        xr_col: str,
        c_col: str,
        Z_cols: str | list[str],
        e_col: str,
        n_col: str | None = None,
        **fit_options: Any,
    ) -> CauseSpecificProportionalIntensity:
        """Fit start-stop time-varying-covariate rows from a DataFrame.

        ``i_col``, ``xl_col``, ``xr_col``, ``c_col``, ``e_col`` and
        ``n_col`` name the columns passed to :meth:`fit_tvc` as ``i``,
        ``xl``, ``xr``, ``c``, ``e`` and ``n``, and ``Z_cols`` (a column
        name or a list of them) the covariates, whose names then name the
        coefficients. Other keyword arguments go to :meth:`fit_tvc`
        (``baseline``, ``init``, ``unit``).

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> df = pd.DataFrame({
        ...     "pump": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        ...     "start": [0, 6, 10, 13, 17, 0, 3, 7, 10, 16],
        ...     "stop": [6, 10, 13, 17, 20, 3, 7, 10, 16, 20],
        ...     "c": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1],
        ...     "mode": ["motor", None, "seal", "seal", None, "seal",
        ...              "motor", None, "seal", None],
        ...     "high_load": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
        ... })
        >>> model = CauseSpecificProportionalIntensity.fit_tvc_from_df(
        ...     df, "pump", "start", "stop", "c", "high_load", "mode",
        ...     baseline=HPP,
        ... )
        >>> model.models["seal"].parameter_names
        ['lambda', 'high_load']
        >>> model.models["seal"].coeffs.round(4)
        array([1.0986])
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return _FRAME._fit_tvc_frame(
            cls.fit_tvc,
            df,
            {
                "i": i_col,
                "xl": xl_col,
                "xr": xr_col,
                "c": c_col,
                "e": e_col,
                "n": n_col,
            },
            Z_cols,
            fit_options,
        )

    @classmethod
    def fit_tvc_timeline_from_df(
        cls,
        df: Any,
        i_col: str,
        x_col: str,
        Z_cols: str | list[str],
        c_col: str,
        e_col: str,
        n_col: str | None = None,
        **fit_options: Any,
    ) -> CauseSpecificProportionalIntensity:
        """Fit a covariate timeline from a DataFrame.

        ``i_col``, ``x_col``, ``c_col``, ``e_col`` and ``n_col`` name the
        columns passed to :meth:`fit_tvc_timeline` as ``i``, ``x``,
        ``c``, ``e`` and ``n``, and ``Z_cols`` (a column name or a list
        of them) the covariates in force from each row, whose names then
        name the coefficients. Other keyword arguments go to
        :meth:`fit_tvc` (``baseline``, ``init``, ``unit``).

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> log = pd.DataFrame({
        ...     "pump": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        ...     "month": [0, 6, 10, 13, 17, 20, 0, 3, 7, 10, 16, 20],
        ...     "c": [1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1],
        ...     "mode": [None, "motor", None, "seal", "seal", None,
        ...              None, "seal", "motor", None, "seal", None],
        ...     "high_load": [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        ... })
        >>> fit = CauseSpecificProportionalIntensity.fit_tvc_timeline_from_df
        >>> model = fit(
        ...     log, "pump", "month", "high_load", "c", "mode", baseline=HPP
        ... )
        >>> model.models["seal"].coeffs.round(4)
        array([1.0986])
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return _FRAME._fit_tvc_frame(
            cls.fit_tvc_timeline,
            df,
            {
                "i": i_col,
                "x": x_col,
                "c": c_col,
                "e": e_col,
                "n": n_col,
            },
            Z_cols,
            fit_options,
        )

    # -- the fit as a whole ------------------------------------------------

    @property
    def maximum(self) -> str:
        """What the types' fits reached, one of ``MAXIMUM_STATES``
        (``surpyval.utils.no_maximum``): the worst of the per-type
        models' ``maximum`` (principles 12 and 13).

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... ).maximum
        'verified'
        """
        return combined_maximum(
            getattr(self.models[k], "maximum", "unknown")
            for k in self.event_types
        )

    @property
    def maximum_gap(self) -> "float | None":
        """The most the log-likelihood can be below its maximum, where
        that is proven of every type's fit (:attr:`maximum`
        ``"verified"``); otherwise ``None``."""
        return combined_gap(self.models[k] for k in self.event_types)

    @property
    def aliased(self) -> np.ndarray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine in some event type's fit: a constant column (where the
        baseline has a scale, which is the intercept) or a linear
        combination of the others. Their coefficients are ``nan`` in that
        type's model's ``coeffs`` and rows of :meth:`coefficients`, one
        warning names them, and predictions take them as 0.

        Examples
        --------
        A second covariate that repeats the first cannot be told from it:

        >>> import warnings
        >>> import numpy as np
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = np.array([0.0] * 5 + [1.0] * 9)
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     model = CauseSpecificProportionalIntensity.fit(
        ...         x, np.c_[harsh, harsh], i=i, c=c, e=e, baseline=HPP
        ...     )
        >>> len(caught)
        1
        >>> model.aliased
        array([1])
        >>> model.models["a"].coeffs.round(4)
        array([0.9163,    nan])
        """
        coeffs = np.array(
            [
                np.asarray(self.models[k].coeffs, dtype=float)
                for k in self.event_types
            ]
        )
        return np.flatnonzero(np.isnan(coeffs).any(axis=0))

    def _parts(self) -> list:
        return [self.models[k] for k in self.event_types]

    def _ic_terms(self) -> tuple[float, float]:
        # The parameters estimated over every type (an aliased
        # coefficient is not one), and the number of events of any type.
        k_total, n_total = 0.0, 0.0
        for cause in self.event_types:
            model = self.models[cause]
            model._check_fitted()
            k_total += float(model._ic_k())
            n_total += float(model._n_obs)
        return k_total, n_total

    def __repr__(self) -> str:
        return (
            "Cause-specific proportional intensity ({} baseline) with "
            "causes: {}".format(
                self.models[self.event_types[0]].dist.name, self.event_types
            )
            + notes_text(self)
        )

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise this fitted model to a plain, JSON-serialisable dict:
        the baseline's name, the event types, each type's fitted
        proportional-intensity model and each type's parameter covariance.

        The covariances are what the restored model's bounds,
        :meth:`coefficients` and :meth:`summary` are computed from, so
        they are the fitted model's. The data are not kept: the
        likelihood and the information criteria are refused on the
        restored model.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> restored = CauseSpecificProportionalIntensity.from_dict(
        ...     model.to_dict()
        ... )
        >>> restored.total_cif_cb(60.0, [1]).round(2)
        array([1.67, 7.34])
        >>> model.total_cif_cb(60.0, [1]).round(2)
        array([1.67, 7.34])

        See Also
        --------
        from_dict, to_json, from_json
        """
        out: dict = {
            "model": _NAME,
            "baseline": saved_dist(self.models[self.event_types[0]].dist),
            "event_types": to_native(list(self.event_types)),
            "models": [
                self.models[cause].to_dict() for cause in self.event_types
            ],
            "covariances": [
                self._saved_covariance(cause) for cause in self.event_types
            ],
        }
        if self.feature_names is not None:
            out["feature_names"] = list(self.feature_names)
        return stamp_schema(out)

    def _saved_covariance(self, cause: Any) -> list | None:
        """A type's parameter covariance as ``to_dict`` writes it: the
        fit's, a restored model's saved one, or ``None`` without either."""
        model = self.models[cause]
        if hasattr(model, "_neg_ll"):
            return model._covariance_matrix()[0].tolist()
        saved = getattr(self, "_covariances", {}).get(cause)
        return None if saved is None else np.asarray(saved).tolist()

    @classmethod
    def from_dict(cls, model_dict: dict) -> CauseSpecificProportionalIntensity:
        """
        Rebuild a model from a :meth:`to_dict` dictionary.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(
            model_dict, _NAME, "a cause-specific proportional-intensity model"
        )
        # JSON writes a tuple label as a list; turn it back into a tuple.
        event_types = [label_from_native(v) for v in model_dict["event_types"]]
        models = {
            cause: ProportionalIntensityModel.from_dict(sub)
            for cause, sub in zip(event_types, model_dict["models"])
        }
        first = models[event_types[0]]
        baseline = (
            HPP
            if first.kind == "HPP"
            else intensity_dist_by_name(model_dict["baseline"])
        )
        out = cls._assemble(event_types, models, baseline)
        names = model_dict.get("feature_names")
        out.feature_names = None if names is None else list(names)
        saved = model_dict.get("covariances") or [None] * len(event_types)
        out._covariances = {
            cause: (
                None
                if cov is None
                else np.array(
                    [[np.nan if v is None else v for v in row] for row in cov],
                    dtype=float,
                )
            )
            for cause, cov in zip(event_types, saved)
        }
        return out

    # -- evaluation --------------------------------------------------------

    def _check_cause(self, cause: Any) -> None:
        if cause not in self.models:
            raise unknown_cause_error(cause, self.event_types)

    def cif(self, x: ArrayLike, Z: ArrayLike, event: Any) -> np.ndarray:
        """
        The expected number of events of type ``event`` by ``x`` of an
        item with covariates ``Z``: that type's model's ``cif(x, Z)``.

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like
            The item's covariates: one vector used at every time, or one
            row per time in ``x``.
        event : hashable
            The event type; one of ``event_types``.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.cif([30, 60], [0], "a").round(3)
        array([0.5, 1. ])
        >>> model.cif([30, 60], [1], "a").round(3)
        array([1.25, 2.5 ])
        """
        self._check_cause(event)
        return self.models[event].cif(x, Z)

    def iif(self, x: ArrayLike, Z: ArrayLike, event: Any) -> np.ndarray:
        """
        The intensity (rate) of events of type ``event`` at ``x`` for an
        item with covariates ``Z``: that type's model's ``iif(x, Z)``.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.iif(30, [1], "a").round(4), model.iif(30, [1], "b").round(4)
        (np.float64(0.0417), np.float64(0.0167))
        """
        self._check_cause(event)
        return self.models[event].iif(x, Z)

    def cif_tvc(
        self,
        x: ArrayLike,
        Z: Any,
        event: Any,
        xl: ArrayLike | None = None,
        given: float | None = None,
    ) -> np.ndarray:
        """
        The expected number of events of type ``event`` by ``x`` of an
        item that follows a covariate schedule: that type's model's
        ``cif_tvc(x, Z, xl, given)``.

        Parameters
        ----------
        x : array_like
            The times.
        Z : StepSchedule or array_like
            The covariate schedule: a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`,
            or an array of per-segment covariate rows with ``xl`` the
            time each takes effect.
        event : hashable
            The event type; one of ``event_types``.
        xl : array_like, optional
            The start of each row of an array ``Z``.
        given : float, optional
            An age to count from: the expected number of events in
            ``(given, x]``. The schedule then need only start by
            ``given``.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )

        A pump moved to harsh service at month 30:

        >>> model.cif_tvc([30, 60], [[0], [1]], "a", xl=[0, 30]).round(3)
        array([0.5 , 1.75])
        >>> model.cif_tvc(60, [[1]], "a", xl=[30], given=30).round(3)
        np.float64(1.25)
        """
        self._check_cause(event)
        return self.models[event].cif_tvc(x, Z, xl=xl, given=given)

    def iif_tvc(
        self,
        x: ArrayLike,
        Z: Any,
        event: Any,
        xl: ArrayLike | None = None,
    ) -> np.ndarray:
        """
        The intensity of events of type ``event`` at ``x`` with the
        covariates in force then along a schedule: that type's model's
        ``iif_tvc(x, Z, xl)``. ``Z`` and ``xl`` are as for
        :meth:`cif_tvc`.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.iif_tvc([10, 40], [[0], [1]], "a", xl=[0, 30]).round(4)
        array([0.0167, 0.0417])
        """
        self._check_cause(event)
        return self.models[event].iif_tvc(x, Z, xl=xl)

    @keeps_query_shape
    def total_cif(self, x: ArrayLike, Z: ArrayLike) -> np.ndarray:
        """
        The expected number of events of any type by ``x`` of an item
        with covariates ``Z``: the sum of the types' :meth:`cif`.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_cif([30, 60], [1]).round(3)
        array([1.75, 3.5 ])
        """
        return self._sum(lambda model: model.cif(x, Z))

    @keeps_query_shape
    def total_iif(self, x: ArrayLike, Z: ArrayLike) -> np.ndarray:
        """
        The intensity of events of any type at ``x`` for an item with
        covariates ``Z``: the sum of the types' :meth:`iif`.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_iif([30, 30], [[0], [1]]).round(4)
        array([0.025 , 0.0583])
        """
        return self._sum(lambda model: model.iif(x, Z))

    @keeps_query_shape
    def total_cif_tvc(
        self,
        x: ArrayLike,
        Z: Any,
        xl: ArrayLike | None = None,
        given: float | None = None,
    ) -> np.ndarray:
        """
        The expected number of events of any type by ``x`` of an item
        that follows a covariate schedule: the sum of the types'
        :meth:`cif_tvc`. ``Z``, ``xl`` and ``given`` are as there.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_cif_tvc([30, 60], [[0], [1]], xl=[0, 30]).round(3)
        array([0.75, 2.5 ])
        """
        return self._sum(lambda model: model.cif_tvc(x, Z, xl=xl, given=given))

    @keeps_query_shape
    def total_iif_tvc(
        self,
        x: ArrayLike,
        Z: Any,
        xl: ArrayLike | None = None,
    ) -> np.ndarray:
        """
        The intensity of events of any type at ``x`` with the covariates
        in force then along a schedule: the sum of the types'
        :meth:`iif_tvc`.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_iif_tvc([10, 40], [[0], [1]], xl=[0, 30]).round(4)
        array([0.025 , 0.0583])
        """
        return self._sum(lambda model: model.iif_tvc(x, Z, xl=xl))

    def _sum(self, each: Callable[[Any], Any]) -> np.ndarray:
        """The sum over the types of ``each(model)``."""
        total: Any = None
        for cause in self.event_types:
            value = np.asarray(each(self.models[cause]), dtype=float)
            total = value if total is None else total + value
        return total

    # -- inference ---------------------------------------------------------

    def _kind(self, name: str, method: Any) -> str:
        """The ``method`` of the bound method ``name``, checked: the delta
        method, the likelihood ratio, the case bootstrap over the
        systems, which one system refuses (D2), and the parametric
        bootstrap."""
        from surpyval.recurrent.parametric._bounds import (
            ONE_SYSTEM,
            ONE_SYSTEM_BCA,
            ONE_SYSTEM_FIX,
            causes_refusal,
        )
        from surpyval.recurrent.regression._bounds import (
            one_system,
            parametric_refusal,
        )
        from surpyval.utils.model_data import event_data

        model = self.models[self.event_types[0]]
        has_data = event_data(model) is not None or getattr(
            model, "is_tvc", False
        )
        one = has_data and one_system(model)
        simulated = next(
            (
                why
                for why in (
                    causes_refusal(getattr(self, "data", None)),
                    *(
                        parametric_refusal(self.models[k])
                        for k in self.event_types
                    ),
                )
                if why is not None
            ),
            None,
        )
        offered = ("wald", "lr") + (() if one else ("bootstrap", "bca"))
        offered += ("parametric_bootstrap",) if simulated is None else ()
        fix = ONE_SYSTEM_FIX if simulated is None else ONE_SYSTEM[1]
        refusals: dict[str, Any] = (
            {"bootstrap": (ONE_SYSTEM[0], fix), "bca": ONE_SYSTEM_BCA}
            if one
            else {}
        )
        if simulated is not None:
            refusals["parametric_bootstrap"] = simulated
        method = check_bound_method(self, name, method, offered, **refusals)
        if method != "wald":
            # The likelihood and the data, which a model restored from a
            # dict does not keep: refused, saying to refit
            for cause in self.event_types:
                self.models[cause]._check_fitted()
        return method

    def _total_other_cb(
        self,
        fname: str,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> np.ndarray:
        """The ``"lr"``, ``"bootstrap"`` or ``"bca"`` bound(s) on the sum
        over the types of ``fname`` (``"cif"`` or ``"iif"``) at ``x`` for
        covariates ``Z``. The likelihood ratio: the extreme of the sum's
        log over the region of every type's parameters together (an
        aliased coefficient held at 0), whose likelihood is the sum of the
        types'. The bootstrap: every type's model refitted to its rows of
        the same resamples of the systems."""
        from surpyval.recurrent.parametric._bounds import interval
        from surpyval.recurrent.regression._bounds import (
            cause_resampling,
            cause_simulation,
            defined,
            lr_paired_cb,
        )
        from surpyval.univariate.regression.regression_data import (
            named_covariates,
        )

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        x = np.atleast_1d(np.asarray(x, dtype=float)).reshape(-1)
        Z = np.asarray(named_covariates(Z, self.feature_names), dtype=float)
        if method == "lr":
            region, split = self._joint_region()

            def total(
                t: np.ndarray, theta: np.ndarray, z: np.ndarray
            ) -> np.ndarray:
                out = np.zeros(t.shape)
                for cause, part in zip(self.event_types, split(theta)):
                    model = self.models[cause]
                    k = len(model.params)
                    out = out + getattr(model.dist, fname)(
                        t, *part[:k]
                    ) * np.exp(z @ part[k:])
                return out

            first = self.models[self.event_types[0]]
            return lr_paired_cb(
                self,
                total,
                x,
                first._query_rows(x, Z),
                np.size(first.coeffs),
                alpha_ci,
                bound,
                zero=(
                    (lambda at: at == 0)
                    if fname == "cif"
                    else (lambda at: False)
                ),
                region=region,
            )
        return interval(
            (
                cause_simulation(self.models)
                if method == "parametric_bootstrap"
                else cause_resampling(self.models)
            ),
            lambda fits: np.sum(
                [
                    (
                        np.zeros(x.size)
                        if fits[c] is None
                        else defined(
                            self.models[c],
                            fits[c],
                            getattr(fits[c], fname)(x, Z),
                            Z,
                        )
                    )
                    for c in self.event_types
                ],
                axis=0,
            ),
            self.models,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        )

    def _joint_region(self) -> tuple[Any, Any]:
        """The likelihood-ratio searches over every type's parameters
        together, ``[type a's..., type b's..., ...]`` (each type's aliased
        coefficients held at 0), whose negative log-likelihood is the sum
        of the types' (kept); and the function that splits a vector into
        the types' parts."""
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )
        from surpyval.utils.warnings import ignoring_warnings

        models = [self.models[c] for c in self.event_types]
        sizes = [len(m._mle) for m in models]
        edges = np.cumsum([0, *sizes])

        def split(theta: np.ndarray) -> list[np.ndarray]:
            return [
                np.asarray(theta[a:b], dtype=float)
                for a, b in zip(edges[:-1], edges[1:])
            ]

        kept = self.__dict__.get("_lr_joint_kept")
        if kept is None:

            def neg_ll(theta: np.ndarray) -> float:
                return float(
                    sum(m._neg_ll(p) for m, p in zip(models, split(theta)))
                )

            params = np.concatenate([m._mle_values() for m in models])
            names = [
                f"{c}:{name}"
                for c, m in zip(self.event_types, models)
                for name in m.parameter_names
            ]
            bounds = [b for m in models for b in m._parameter_bounds()]
            held = {
                int(a + j)
                for m, a in zip(models, edges[:-1])
                for j in np.flatnonzero(~m._estimated())
            }
            cov = np.zeros((params.size, params.size))
            for m, a, b in zip(models, edges[:-1], edges[1:]):
                with ignoring_warnings():
                    try:
                        cov[a:b, a:b] = m.covariance()
                    except ValueError:
                        cov[a:b, a:b] = np.nan
            kept = LikelihoodRegion(neg_ll, params, names, bounds, held, cov)
            self.__dict__["_lr_joint_kept"] = kept
        return kept, split

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches,
        which are rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_joint_kept", None)
        return state

    def _has_likelihood(self, cause: Any) -> bool:
        return hasattr(self.models[cause], "_neg_ll")

    def _inference(
        self, cause: Any, warn: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(estimates, values, covariance)`` of a type's parameters,
        baseline first: the estimates as fitted (``nan`` for an aliased
        coefficient), the values the model predicts with (0 there), and
        the covariance (``nan`` rows and columns there): the fit's, or
        the one a restored model saved. Without either it raises the
        type's model's own refusal. ``warn=False`` leaves a covariance
        that could not be found as ``nan`` without the warning."""
        model = self.models[cause]
        if hasattr(model, "_neg_ll"):
            model._refuse_if_penalised()
            cov, found = model._covariance_matrix()
            estimates = np.asarray(model._mle, dtype=float)
        else:
            saved = getattr(self, "_covariances", {}).get(cause)
            if saved is None:
                model._check_fitted()
            cov = np.asarray(saved, dtype=float)
            estimates = np.r_[
                np.asarray(model.params, dtype=float),
                np.asarray(model.coeffs, dtype=float),
            ]
            found = bool(np.all(np.isfinite(cov[~np.isnan(estimates)])))
        if warn and not found:
            warn_no_covariance()
        values = np.where(np.isnan(estimates), 0.0, estimates)
        return estimates, values, cov

    def _wald_cb(
        self,
        curve: Callable[[Any], Callable[[np.ndarray], np.ndarray]],
        causes: Any,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        """Log-scale Wald bounds on the sum over ``causes`` of the curve
        ``curve(model)(theta)`` of each type's parameters: the types'
        delta-method variances added (their estimates are independent),
        then the single-type construction, so one type's are its own
        model's."""
        estimate: Any = 0.0
        variance: Any = 0.0
        for cause in causes:
            estimates, values, cov = self._inference(cause)
            # An aliased coefficient is held at 0 and has no variance.
            held = np.isnan(estimates)
            cov = cov.copy()
            cov[held, :] = 0.0
            cov[:, held] = 0.0
            function_at = curve(self.models[cause])
            estimate = estimate + function_at(values)
            variance = (
                variance
                + delta_method_se(function_at, values, cov, scale_free=True)
                ** 2
            )
        return log_transformed_cb(estimate, np.sqrt(variance), alpha_ci, bound)

    def _fixed_cb(
        self,
        function: str,
        x: ArrayLike,
        Z: ArrayLike,
        causes: Any,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        """Bounds on the sum over ``causes`` of the ``cif`` or ``iif``
        (``function``) at ``x`` for covariates ``Z``."""
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        xq = np.atleast_1d(np.asarray(x, dtype=float))
        first = self.models[self.event_types[0]]
        Zq = np.asarray(
            first._query_rows(xq, named_covariates(Z, self.feature_names)),
            dtype=float,
        )

        def curve(model: Any) -> Callable[[np.ndarray], np.ndarray]:
            k = len(model.params)
            baseline = getattr(model.dist, function)

            def function_at(theta: np.ndarray) -> np.ndarray:
                return baseline(xq, *theta[:k]) * np.exp(Zq @ theta[k:])

            return function_at

        return self._wald_cb(curve, causes, alpha_ci, bound)

    def _schedule_cb(
        self,
        x: ArrayLike,
        Z: Any,
        xl: ArrayLike | None,
        given: float | None,
        on: str,
        causes: Any,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        """Bounds on the sum over ``causes`` of the expected count
        (``on="cif"``) or the intensity (``"iif"``) along a schedule, as
        the single-type ``cb_tvc`` forms one type's."""
        check_alpha_ci(alpha_ci)
        check_option("on", on, ("cif", "iif"))
        check_option("bound", bound, BOUNDS)
        if on == "iif" and given is not None:
            raise ValueError(
                "given applies to on='cif' (the events counted from an "
                "age): the intensity at a time depends only on the "
                "covariates then. Leave given out, with a schedule from "
                "the time origin."
            )
        for cause in causes:
            self._inference(cause, warn=False)
        first = self.models[self.event_types[0]]
        xq = np.atleast_1d(np.asarray(x, dtype=float))
        shape = xq.shape + ((2,) if bound == "two-sided" else ())
        lo, from_given = first._given(given)
        schedule = first._tvc_schedule(Z, xl, lo, from_given)
        if np.isnan(lo) or xq.size == 0:
            return np.full(shape, np.nan)
        segments = first._tvc_segments(schedule, lo, xq)

        def curve(model: Any) -> Callable[[np.ndarray], np.ndarray]:
            k = len(model.params)

            def function_at(theta: np.ndarray) -> np.ndarray:
                if on == "iif":
                    return model._iif_tvc(xq, segments, theta[:k], theta[k:])
                return model._cif_tvc(
                    xq, segments, lo, from_given, theta[:k], theta[k:]
                )

            return function_at

        return self._wald_cb(curve, causes, alpha_ci, bound)

    @keeps_query_shape
    def _saved_fixed_cb(
        self,
        x: ArrayLike,
        function: str,
        Z: ArrayLike,
        event: Any,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        return self._fixed_cb(function, x, Z, (event,), alpha_ci, bound)

    @keeps_query_shape
    def _saved_schedule_cb(
        self,
        x: ArrayLike,
        Z: Any,
        event: Any,
        xl: ArrayLike | None,
        given: float | None,
        on: str,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        return self._schedule_cb(
            x, Z, xl, given, on, (event,), alpha_ci, bound
        )

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound (``utils.wald_maximum``), where every
        type's model has its data."""
        kept = all(hasattr(m, "_neg_ll") for m in self.models.values())
        return "method='lr'" if kept else ""

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """Which Wald bounds of a fit with no finite maximum do not depend
        on what ran off (``utils.wald_maximum``): those of one type whose
        own fit has one, as each type is fitted alone."""
        event = given.get("event")
        parts = self.event_types if event is None else [event]
        return stays_in_every_part(
            [self.models[k] for k in parts if k in self.models], name, given
        )

    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the expected number of events of type
        ``event`` (:meth:`cif`): that type's model's ``cif_cb(x, Z)``,
        the delta method on the log scale.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        Z : array_like
            The item's covariates.
        event : hashable
            The event type; one of ``event_types``.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            The kind of bound. ``'wald'`` (the default) is
            the delta-method (normal-approximation) interval described above.
            ``'lr'``: the extreme over the likelihood-ratio region of the
            parameters (Cox and Hinkley 1974, section 9.3). ``'bootstrap'`` and
            ``'bca'``: the percentile and BCa intervals over refits to
            resamples of the systems (Efron and Tibshirani 1993, sections 13.3
            and 14.3), set by ``n_boot`` and ``random_state``; refused for one
            system. ``'parametric_bootstrap'``: the percentile interval over
            refits to data simulated from the fit, each type from its own
            intensities over the data's windows (Efron and Tibshirani 1993,
            section 6.5); conditional on the model, so one system has it;
            an item observed to its last failure (no ``c=1`` row) refuses
            it.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.cif_cb(60.0, [1], "a").round(2)
        array([1.04, 6.01])
        >>> model.models["a"].cif_cb(60.0, [1]).round(2)
        array([1.04, 6.01])
        """
        method = self._kind("cif_cb", method)
        self._check_cause(event)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method != "wald":
            return self.models[event].cif_cb(
                x, Z, alpha_ci, bound, method, n_boot, random_state
            )
        if self._has_likelihood(event):
            return self.models[event].cif_cb(x, Z, alpha_ci, bound)
        return self._saved_fixed_cb(x, "cif", Z, event, alpha_ci, bound)

    @wald_needs_a_maximum
    def iif_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the intensity of events of type ``event``
        (:meth:`iif`): that type's model's ``iif_cb(x, Z)``. The
        arguments are those of :meth:`cif_cb`.

        ``method`` is the kind of bound. ``'wald'`` (the default) is the
        delta-method (normal-approximation) interval described
        above. ``'lr'``: the extreme over the likelihood-ratio region of the
        parameters (Cox and Hinkley 1974, section 9.3). ``'bootstrap'`` and
        ``'bca'``: the percentile and BCa intervals over refits to resamples of
        the systems (Efron and Tibshirani 1993, sections 13.3 and 14.3), set by
        ``n_boot`` and ``random_state``; refused for one system.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.iif_cb(30.0, [1], "a").round(4)
        array([0.0173, 0.1001])
        """
        method = self._kind("iif_cb", method)
        self._check_cause(event)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method != "wald":
            return self.models[event].iif_cb(
                x, Z, alpha_ci, bound, method, n_boot, random_state
            )
        if self._has_likelihood(event):
            return self.models[event].iif_cb(x, Z, alpha_ci, bound)
        return self._saved_fixed_cb(x, "iif", Z, event, alpha_ci, bound)

    @wald_needs_a_maximum
    def cb_tvc(
        self,
        x: ArrayLike,
        Z: Any,
        event: Any,
        xl: ArrayLike | None = None,
        given: float | None = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> np.ndarray:
        """
        Confidence bounds along a covariate schedule on the expected
        number of events of type ``event`` (``on="cif"``,
        :meth:`cif_tvc`) or on its intensity (``on="iif"``,
        :meth:`iif_tvc`): that type's model's ``cb_tvc``.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        Z : StepSchedule or array_like
            The covariate schedule, as for :meth:`cif_tvc`.
        event : hashable
            The event type; one of ``event_types``.
        xl : array_like, optional
            The start of each row of an array ``Z``.
        given : float, optional
            An age to count from (``on="cif"`` only).
        on : {'cif', 'iif'}, optional
            What to bound. Default ``"cif"``.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.cb_tvc(60.0, [[0], [1]], "a", xl=[0, 30]).round(2)
        array([0.83, 3.67])
        """
        check_alpha_ci(alpha_ci)
        self._check_cause(event)
        if self._has_likelihood(event):
            return self.models[event].cb_tvc(
                x,
                Z,
                xl=xl,
                given=given,
                on=on,
                alpha_ci=alpha_ci,
                bound=bound,
            )
        return self._saved_schedule_cb(
            x, Z, event, xl, given, on, alpha_ci, bound
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_cif_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the expected number of events of any type
        (:meth:`total_cif`) for an item with covariates ``Z``.

        The types are independent Poisson processes, each fitted to its
        own events, so their estimates are independent and the variance
        of the total is the sum of the types' delta-method variances. The
        bounds are then formed on the log scale, as each type's are
        (:meth:`cif_cb`) and as :meth:`CauseSpecificNHPP.total_cif_cb`
        forms them, so a model with one type has the total's bounds equal
        to that type's.

        Parameters
        ----------
        x : array_like
            Values at which to compute the confidence bounds.
        Z : array_like
            The item's covariates.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            The kind of bound. ``'wald'`` (the default) is
            the delta-method (normal-approximation) interval described above.
            ``'lr'``: the extreme over the likelihood-ratio region of the
            parameters (Cox and Hinkley 1974, section 9.3). ``'bootstrap'`` and
            ``'bca'``: the percentile and BCa intervals over refits to
            resamples of the systems (Efron and Tibshirani 1993, sections 13.3
            and 14.3), set by ``n_boot`` and ``random_state``; refused for one
            system. ``'parametric_bootstrap'``: the percentile interval over
            refits to data simulated from the fit, each type from its own
            intensities over the data's windows (Efron and Tibshirani 1993,
            section 6.5); conditional on the model, so one system has it;
            an item observed to its last failure (no ``c=1`` row) refuses
            it.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_cif(60.0, [1]).round(2)
        np.float64(3.5)
        >>> model.total_cif_cb(60.0, [1]).round(2)
        array([1.67, 7.34])
        """
        method = self._kind("total_cif_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method != "wald":
            return self._total_other_cb(
                "cif", x, Z, alpha_ci, bound, method, n_boot, random_state
            )
        return self._fixed_cb("cif", x, Z, self.event_types, alpha_ci, bound)

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_iif_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the intensity of events of any type
        (:meth:`total_iif`) for an item with covariates ``Z``: the types'
        delta-method variances added, and the bounds formed on the log
        scale, as :meth:`total_cif_cb`.

        ``method`` is the kind of bound. ``'wald'`` (the default) is the
        delta-method (normal-approximation) interval described
        above. ``'lr'``: the extreme over the likelihood-ratio region of the
        parameters (Cox and Hinkley 1974, section 9.3). ``'bootstrap'`` and
        ``'bca'``: the percentile and BCa intervals over refits to resamples of
        the systems (Efron and Tibshirani 1993, sections 13.3 and 14.3), set by
        ``n_boot`` and ``random_state``; refused for one system.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_iif_cb(30.0, [1]).round(4)
        array([0.0278, 0.1224])
        """
        method = self._kind("total_iif_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method != "wald":
            return self._total_other_cb(
                "iif", x, Z, alpha_ci, bound, method, n_boot, random_state
            )
        return self._fixed_cb("iif", x, Z, self.event_types, alpha_ci, bound)

    def mtbf(self, x: ArrayLike, Z: ArrayLike, event: Any) -> np.ndarray:
        """
        The instantaneous mean time between events of type ``event`` at
        ``x`` for an item with covariates ``Z``: the reciprocal of the
        intensity, ``1 / iif(x, Z, event)``.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> round(float(model.mtbf(30.0, [1], "a")), 2)
        24.0
        """
        with np.errstate(divide="ignore"):
            return 1.0 / np.asarray(self.iif(x, Z, event), dtype=float)

    @wald_needs_a_maximum
    def mtbf_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the instantaneous MTBF of events of type
        ``event`` (:meth:`mtbf`): the reciprocals of the bounds on the
        intensity (:meth:`iif_cb`) by the same ``method``, with the
        sides swapped, so ``bound="lower"`` is a lower bound on the MTBF.
        Each kind of bound is unchanged by this monotone map: the
        likelihood-ratio bound is the extreme of the MTBF over the region
        and a bootstrap interval that of the refits' MTBFs. The arguments
        are those of :meth:`iif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.mtbf_cb(30.0, [1], "a").round(2)
        array([ 9.99, 57.66])
        """
        check_option("bound", bound, BOUNDS)
        from surpyval._likelihood_ratio.check import bound_as_asked

        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        with bound_as_asked(bound):
            cb = self.iif_cb(
                x,
                Z,
                event,
                alpha_ci,
                OPPOSITE_BOUND[bound],
                method,
                n_boot,
                random_state,
            )
        return ParametricRecurrenceModel._reciprocal_cb(cb, bound)

    @keeps_query_shape
    def total_mtbf(self, x: ArrayLike, Z: ArrayLike) -> np.ndarray:
        """
        The instantaneous mean time between events of any type at ``x``
        for an item with covariates ``Z``: the reciprocal of the total
        intensity, ``1 / total_iif(x, Z)``.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> round(float(model.total_mtbf(30.0, [1])), 2)
        17.14
        """
        with np.errstate(divide="ignore"):
            return 1.0 / np.asarray(self.total_iif(x, Z), dtype=float)

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_mtbf_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the instantaneous MTBF of events of any type
        (:meth:`total_mtbf`): the reciprocals of the bounds on the total
        intensity (:meth:`total_iif_cb`) by the same ``method``, with the
        sides swapped, so ``bound="lower"`` is a lower bound on the MTBF.
        The arguments are those of :meth:`total_iif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_mtbf_cb(30.0, [1]).round(2)
        array([ 8.17, 35.97])
        """
        check_option("bound", bound, BOUNDS)
        from surpyval._likelihood_ratio.check import bound_as_asked

        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        with bound_as_asked(bound):
            cb = self.total_iif_cb(
                x,
                Z,
                alpha_ci,
                OPPOSITE_BOUND[bound],
                method,
                n_boot,
                random_state,
            )
        return ParametricRecurrenceModel._reciprocal_cb(cb, bound)

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_cb_tvc(
        self,
        x: ArrayLike,
        Z: Any,
        xl: ArrayLike | None = None,
        given: float | None = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> np.ndarray:
        """
        Confidence bounds along a covariate schedule on the expected
        number of events of any type (``on="cif"``,
        :meth:`total_cif_tvc`) or on the total intensity (``on="iif"``,
        :meth:`total_iif_tvc`): the types' delta-method variances added,
        and the bounds formed on the log scale, as :meth:`total_cif_cb`.
        The arguments are those of :meth:`cb_tvc`, without ``event``. A
        schedule that never changes gives :meth:`total_cif_cb` and
        :meth:`total_iif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.total_cb_tvc(60.0, [[0], [1]], xl=[0, 30]).round(2)
        array([1.35, 4.65])
        """
        check_alpha_ci(alpha_ci)
        return self._schedule_cb(
            x, Z, xl, given, on, self.event_types, alpha_ci, bound
        )

    def coefficients(self, alpha_ci: float = 0.05) -> Any:
        """
        The coefficient table: one row per event type and covariate, to
        see which covariate matters for which type.

        The columns are those of the regressions' coefficient tables
        (``CoxPH.summary``): the coefficient ``coef``; ``exp(coef)``, the
        **rate ratio**, the factor by which one more unit of the
        covariate multiplies the rate of that type of event (2 doubles
        it, 1 leaves it alone, 0.5 halves it); the standard error; a
        two-sided ``1 - alpha_ci`` Wald interval for both; and the Wald
        statistic ``z`` with its two-sided p-value ``p`` for "this
        covariate has no effect on this type" (a rate ratio of 1). An
        aliased coefficient is ``nan`` throughout.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(event, covariate)``, with columns ``coef``,
            ``exp(coef)``, ``se(coef)``, ``coef lower <level>``, ``coef
            upper <level>``, ``exp(coef) lower <level>``, ``exp(coef)
            upper <level>``, ``z`` and ``p``.

        Notes
        -----
        A wide interval that contains 1 says the data do not show an
        effect on that type, not that there is none: a type with few
        events has wide intervals.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> table = model.coefficients()
        >>> table[["coef", "exp(coef)", "se(coef)", "p"]].round(3)
        ... # doctest: +NORMALIZE_WHITESPACE
                          coef  exp(coef)  se(coef)      p
        event covariate
        a     coef_0     0.916        2.5     0.837  0.273
        b     coef_0     0.693        2.0     1.225  0.571
        """
        import pandas as pd

        from surpyval.univariate.regression._summary import coefficient_table

        check_alpha_ci(alpha_ci)
        tables, events = [], []
        for cause in self.event_types:
            model = self.models[cause]
            estimates, _, cov = self._inference(cause, warn=False)
            k = len(model.params)
            var = np.diag(cov)[k:]
            with np.errstate(invalid="ignore"):
                se = np.where(var > 0, np.sqrt(var), np.nan)
            table = coefficient_table(
                model._coefficient_names(), estimates[k:], se, alpha_ci
            )
            tables.append(table)
            events += [cause] * len(table)
        stacked = pd.concat(tables)
        stacked.index = pd.MultiIndex.from_arrays(
            [event_labels(events), list(stacked.index)],
            names=["event", "covariate"],
        )
        return stacked

    def summary(self, alpha_ci: float = 0.05) -> Any:
        """
        The fitted parameters of every event type with their standard
        errors and Wald intervals: the single-type ``summary`` of each
        type's model, stacked, one row per type and parameter (the
        baseline's parameters, then the coefficients), as
        :meth:`CauseSpecificNHPP.summary`.

        The intervals are those of ``param_cb`` (on the log scale for a
        positive parameter, on its own scale for a coefficient). For the
        coefficients as rate ratios with tests, see :meth:`coefficients`.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(event, parameter)``, with columns ``estimate``,
            ``se``, ``lower <level>`` and ``upper <level>``.

        Examples
        --------
        >>> from surpyval.recurrent import (
        ...     HPP, CauseSpecificProportionalIntensity,
        ... )
        >>> x = [20, 45, 60, 30, 60, 8, 15, 31, 40, 60, 12, 25, 38, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        >>> e = ["a", "b", None, "a", None, "a", "a", "b", "a", None,
        ...      "a", "a", "b", None]
        >>> harsh = [0] * 5 + [1] * 9
        >>> model = CauseSpecificProportionalIntensity.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.summary().round(2)  # doctest: +NORMALIZE_WHITESPACE
                         estimate    se  lower 95%  upper 95%
        event parameter
        a     lambda         0.02  0.01       0.00       0.07
              coef_0         0.92  0.84      -0.72       2.56
        b     lambda         0.01  0.01       0.00       0.06
              coef_0         0.69  1.22      -1.71       3.09
        """
        import pandas as pd

        check_alpha_ci(alpha_ci)
        level = f"{100 * (1 - alpha_ci):g}%"
        rows, events, names = [], [], []
        for cause in self.event_types:
            model = self.models[cause]
            estimates, _, cov = self._inference(cause, warn=False)
            for k, (value, (lo, hi)) in enumerate(
                zip(estimates, model._parameter_bounds())
            ):
                events.append(cause)
                names.append(model.parameter_names[k])
                rows.append(
                    [
                        value,
                        *parameter_interval(
                            value, cov[k, k], lo, hi, alpha_ci
                        ),
                    ]
                )
        return pd.DataFrame(
            rows,
            index=pd.MultiIndex.from_arrays(
                [event_labels(events), names], names=["event", "parameter"]
            ),
            columns=["estimate", "se", f"lower {level}", f"upper {level}"],
            dtype=float,
        )

    # -- not carried over yet: each refuses, saying what to use ------------

    diagnose = _not_available("diagnose")
    residuals = _not_available("residuals")
    cramer_von_mises = _not_available("cramer_von_mises")
    trend_test = _not_available("trend_test")
    plot = _not_available("plot")
    count_terminated_simulation = _not_available("count_terminated_simulation")
    count_terminated_simulation_data = _not_available(
        "count_terminated_simulation_data"
    )
    time_terminated_simulation = _not_available("time_terminated_simulation")
    time_terminated_simulation_data = _not_available(
        "time_terminated_simulation_data"
    )
    mcf = _not_available("mcf")
    forecast = _not_available("forecast")
    growth = _not_available("growth")
