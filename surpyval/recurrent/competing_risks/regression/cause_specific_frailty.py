"""
Several types of recurrent event on each item, with a frailty of the item
that every type shares.

A machine that seizes often may also leak often: machines differ, and a
bad one is bad in every way. :class:`CauseSpecificFrailty` gives each event
type (mark ``e``) its own baseline intensity and coefficients, and each item
one unseen multiplier of **every** type's intensity,

.. math::
    \\lambda_k(t \\mid Z, u_i) = u_i \\, \\lambda_{0k}(t)\\, e^{\\beta_k'Z},
    \\qquad u_i \\sim \\text{Gamma, mean 1, variance } \\theta.

With one type it is the shared-frailty process of
``ProportionalIntensityNHPP.fit(..., frailty="gamma")``
(:class:`~surpyval.recurrent.shared_frailty.SharedFrailtyModel`), and at
``theta = 0`` it is :class:`CauseSpecificProportionalIntensity`, whose types
are independent.

It is a model of its own, not a ``frailty=`` of
:class:`CauseSpecificProportionalIntensity`, because that model *is* its
independent parts: ``models[event]`` holds a whole fit of each type, and its
covariance, information criteria, likelihood-ratio region and bootstrap are
the parts' put side by side. The frailty ties the types together, so none of
those is a type at a time.

**What the types' correlation can be.** Over any time the counts of two
types in one item have covariance ``theta Lambda_j Lambda_k``: positive, or
0 at ``theta = 0``, never negative. The types' *rates* differ from item to
item by the same factor (their correlation is 1, and the variance of each
is the same ``theta``); it is the chance in the counts that makes the
counts' correlation less (:meth:`CauseSpecificFrailty.correlation`). Types
that go against each other (an item prone to one is spared the other), and
types that are only partly related, need a random effect of each type, which
is not built.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import hessian as _ag_hessian
from numpy.typing import ArrayLike

import surpyval.utils.boxed_numpy as anp
from surpyval.forecasting import FIT_BY_DEFAULT
from surpyval.recurrent.inference import (
    LikelihoodInferenceMixin,
    check_alpha_ci,
)
from surpyval.recurrent.parametric import HPP, CoxLewis, CrowAMSAA, Duane
from surpyval.recurrent.parametric.spline_nhpp import refuse_spline
from surpyval.recurrent.regression.proportional_intensity import (
    alias_covariates,
)
from surpyval.recurrent.serialisation import (
    intensity_dist_by_name,
    saved_dist,
)
from surpyval.recurrent.shared_frailty import (
    frailty_moments,
    frailty_quantiles,
)
from surpyval.serialisation import (
    SerialisableMixin,
    dict_numbers,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks.labels import label_from_native
from surpyval.univariate.regression._aliasing import (
    aliased_bound,
    collect_aliased,
    dataframe_covariates,
    fit_columns,
    warn_collected,
)
from surpyval.univariate.regression.regression_data import named_covariates
from surpyval.utils.covariates import coefficient_names
from surpyval.utils.dataframe import (
    as_pandas,
    column_arguments,
    fit_from_columns,
    refuse_recurrent_column_names,
)
from surpyval.utils.event_history_data import (
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.linalg import (
    delta_method_se,
    log_transformed_cb,
    no_wald_at_an_end,
)
from surpyval.utils.model_data import RecurrentData, event_data
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    maximum_entry,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    notes_text,
    takes_terminal_column,
)
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    refuse_right_truncation,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_bound_method,
    check_option,
    missing_cause_error,
    unknown_cause_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import (
    caller_stacklevel,
    ignoring_warnings,
    warn_no_covariance,
)
from surpyval.utils.ways_out import names_its_missing_bounds

from ..parametric.cause_specific_nhpp import event_labels
from ._cause_frailty_engine import (
    CauseFrailtyLikelihood,
    CauseHistories,
    maximise,
)

_NAME = "CauseSpecificFrailty"
_BASELINES = (HPP, Duane, CrowAMSAA, CoxLewis)
_METHODS = ("wald", "lr", "bootstrap", "bca")
_NO_TYPES = (
    "e (the event type of each failure) is required: give the type of each "
    "failure row, and None on the other rows. For events of one kind use "
    "ProportionalIntensityNHPP or CrowAMSAA with fit(..., frailty='gamma')."
)


def _check_data(data: Any) -> None:
    """Refuse the event histories the model does not take."""
    if data.e is None:
        raise ValueError(_NO_TYPES)
    c = np.asarray(data.c)
    if np.asarray(data.x).ndim != 1 or np.any((c != 0) & (c != 1)):
        raise ValueError(
            f"{_NAME} takes exact events (c=0) and end-of-observation rows "
            "(c=1) only: counts of events in an interval (c=2, c=-1) carry "
            "no event type per event. CauseSpecificPanelCountRegression "
            "takes counts by type between inspections, without the frailty."
        )
    refuse_right_truncation(data, _NAME)
    masked = sum(
        1 for ck, ek in zip(c.tolist(), list(data.e)) if ck == 0 and ek is None
    )
    if masked:
        raise ValueError(
            f"{masked} event(s) (c=0) have no event type in e. Each event "
            "says how prone its item is, so it cannot be left out as if it "
            "were censored: give its type, or make the untyped events a "
            "type of their own (SurpyvalData's "
            "relabel_event_types({None: 'unknown'}))."
        )
    if not len(data.event_types):
        raise ValueError(
            "The data has no events (no c=0 row), so no event type's "
            "intensity can be estimated."
        )


def _baselines(baseline: Any, event_types: list) -> list:
    """The baseline of each type: ``baseline`` for every one, or its entry
    of a ``{event type: baseline}`` dict."""
    if isinstance(baseline, dict):
        missing = [k for k in event_types if k not in baseline]
        unseen = [k for k in baseline if k not in event_types]
        if missing or unseen:
            raise ValueError(
                "baseline must have one entry for each event type in the "
                f"data ({event_types}): "
                + (
                    f"it has none for {missing}."
                    if missing
                    else f"no event is of type {unseen}, so its intensity "
                    "cannot be estimated; leave it out."
                )
            )
        chosen = [baseline[k] for k in event_types]
    else:
        chosen = [baseline] * len(event_types)
    for dist in chosen:
        refuse_spline(dist, _NAME)
    for dist in chosen:
        if not any(dist is known for known in _BASELINES):
            raise ValueError(
                f"baseline={dist!r} is not a baseline of {_NAME}: it takes "
                "HPP, Duane, CrowAMSAA or CoxLewis from surpyval.recurrent, "
                "one for every event type or an {event type: baseline} dict."
            )
    return chosen


def _warn_theta_zero(items: int) -> None:
    """The one warning of a frailty variance estimated at 0."""
    warnings.warn(
        "The frailty variance theta is estimated at its boundary 0: the "
        f"{items} items' numbers of events of all types together differ no "
        "more than those of Poisson processes without a frailty would, so "
        "the fit is CauseSpecificProportionalIntensity's (theta = 0, its "
        "standard error and Wald bounds nan, every frailty 1, the types "
        "independent). It is also what types that go against each other "
        "give, which one shared frailty cannot describe: compare the types' "
        "counts by item if that may be so.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


class FrailtyEvents:
    """The model's events of the types ``causes`` as
    :func:`surpyval.forecast` reads a process with a shared frailty: their
    cumulative intensity, and what is known of each fitted item's frailty
    (from its events of every type). At other parameters too, by the names
    a :class:`~surpyval.recurrent.shared_frailty.SharedFrailtyModel` has
    for them, for the range that carries the fit's uncertainty."""

    family = "gamma"

    def __init__(self, model: CauseSpecificFrailty, causes: list) -> None:
        self._model, self._causes = model, causes
        self.theta = model.theta
        self.regression = model.n_covariates > 0
        self.cluster_ids = model.item_ids
        self.cluster_events = model.item_events
        self.cluster_exposure = model.item_exposure
        self._item_cluster = {k: k for k in model.item_ids or []}
        self.data = event_data(model)
        #: The likelihood, for its ``exposure`` (``None`` once restored)
        self._lik = None if model._lik is None else self
        self._rows = model._rows
        self.covariance = model.covariance
        self._check_inference = model._check_inference
        self._mle, self._held = model.params, model._held
        #: Where theta is among the parameters
        self._k = len(model.params) - 1

    def cif(self, x: Any, Z: Any = None, frailty: float = 1.0) -> Any:
        """The types' cumulative intensity, at ``frailty``."""
        x = np.asarray(x, dtype=float)
        m = self._model
        return self._f("cif", m._p(), x, m._rows(Z, x.size), frailty)

    def _f(self, name: str, p: Any, x: Any, rows: Any, frailty: Any) -> Any:
        """The types' ``cif`` at the parameters ``p``, at ``frailty``."""
        return self._model._sum(name, p, x, rows, self._causes) * frailty

    def exposure(self, params: Any) -> npt.NDArray:
        """Each fitted item's cumulative intensity over every type of the
        model, at frailty 1, at the parameters ``params``."""
        assert self._model._lik is not None
        return np.asarray(self._model._lik.item_exposure(params), dtype=float)


@refuses_fit_bayes(
    _NAME,
    "no Bayesian target is written for it: the frailty ties the event "
    "types' parameters together, so their posteriors are not a type at a "
    "time",
    "Use CauseSpecificNHPP.fit_bayes, without the frailty.",
)
@names_its_missing_bounds
class CauseSpecificFrailty(SerialisableMixin, LikelihoodInferenceMixin):
    """
    Recurrent events of several types on each item (failure modes of a
    machine, kinds of infection of a patient), with a baseline intensity
    and coefficients of each type and one gamma frailty of the item (mean
    1, variance ``theta``) that multiplies every type's intensity.

    Build it with :meth:`fit` or :meth:`fit_from_df`. ``cif(x, Z, event)``
    is the expected number of events of one type by age ``x`` and
    ``iif(x, Z, event)`` their rate, ``total_cif`` and ``total_iif`` those
    of every type together. Each is

    - **marginal** (the population's) by default: averaged over the
      frailty, whose mean is 1, so for an item not in the data;
    - **conditional** with ``item=`` (an item of the fit, at the mean of
      its frailty given its history) or ``frailty=`` (a value).

    An item's history of *every* type says how prone it is to *each*:
    :meth:`frailties` gives the fitted items', :meth:`expected_frailty`
    that of an item not in the fit from its age and number of events, and
    :meth:`forecast` the events ahead with prediction intervals.

    One shared frailty makes the types' counts positively correlated
    (:meth:`correlation`), or independent at ``theta = 0``; it cannot make
    them negatively correlated, and it gives every type the same spread
    between items. Where types go against each other, or one varies much
    more than another, the model does not fit: compare ``theta`` with that
    of each type fitted alone
    (``ProportionalIntensityNHPP.fit(..., frailty="gamma")``).

    Attributes
    ----------
    event_types : list
        The event types, in a fixed order.
    baselines : dict
        Each type's baseline intensity.
    params : numpy.ndarray
        Every parameter, named by ``parameter_names``: type by type its
        baseline's parameters and its coefficients (``nan`` where
        aliased), then ``theta``.
    item_ids : list
        The fitted items, in the order of :meth:`frailties`.
    item_events, item_exposure : numpy.ndarray
        Each item's number of events of any type, and the number expected
        of it at frailty 1.
    maximum : str
        What the fit reached: ``"verified"`` where it is proven to be the
        maximum, over every intensity and every ``theta`` there is,
        ``"not proven"`` where it passed its checks, ``"unverified"`` or
        ``"no finite maximum"``.
    maximum_gap : float or None
        The most by which the log-likelihood can be higher anywhere, where
        that is proven (at most 1e-6).

    Examples
    --------
    Six pumps watched for 60 months, whose seals and bearings fail. Pumps 4
    and 5 fail often in both ways, and pump 3 not at all:

    >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
    >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
    ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
    >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
    >>> c = [int(v == 60) for v in x]
    >>> e = ["seal", "seal", None, "bearing", None, None, "seal", "bearing",
    ...      "seal", "seal", "bearing", "seal", None, "bearing", "seal",
    ...      "seal", "bearing", "seal", "bearing", "seal", None, "seal",
    ...      None]
    >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
    >>> model.parameter_names
    ['bearing: lambda', 'seal: lambda', 'theta']

    The expected number of seal failures by month 60 of a new pump, and of
    pump 5, whose bearing failures count against it too:

    >>> new = model.cif(60, event="seal")
    >>> pump_5 = model.cif(60, event="seal", item=5)
    >>> new.round(2), pump_5.round(2)
    (np.float64(1.83), np.float64(3.61))
    """

    #: ``tr`` is an argument of the fits only to be refused where finite
    _refuses_right_truncation = True

    # Populated by the fit; declared for the type checker.
    df: Any
    #: The fitted histories as a SurpyvalData with units i
    #: (``_event_data`` keeps what the fits work on).
    data = RecurrentData()
    params: npt.NDArray
    event_types: list
    baselines: dict
    n_covariates: int
    feature_names: list | None = None
    maximum: str = "unknown"
    maximum_gap: "float | None" = None
    how: str = "MLE"
    item_ids: list | None = None
    item_events: npt.NDArray | None = None
    item_exposure: npt.NDArray | None = None
    #: What ``fit(data)`` made of the data's terminal flags ``a`` (empty
    #: from arrays); not serialised.
    notes: tuple = ()
    _held: npt.NDArray
    _lik: CauseFrailtyLikelihood | None = None
    _ll_null: float

    def __getstate__(self) -> dict:
        """The state to pickle, without what is worked out when needed."""
        state = dict(vars(self))
        for name in ("_lr_region", "_cov_cache"):
            state.pop(name, None)
        return state

    # -- fitting -----------------------------------------------------------

    @classmethod
    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        cls, data: Any, baseline: Any = Duane, init: ArrayLike | None = None
    ) -> CauseSpecificFrailty:
        """The fit to prepared ``EventHistoryData``."""
        return cls._fit(data, baseline, init, fit_columns())

    @classmethod
    def _fit(
        cls,
        data: Any,
        baseline: Any,
        init: ArrayLike | None,
        names: list | None,
    ) -> CauseSpecificFrailty:
        """The fit, its covariates' ``names`` given."""
        _check_data(data)
        h = CauseHistories(data)
        dists = _baselines(baseline, h.event_types)
        if len(h.items) < 2:
            raise ValueError(
                f"{_NAME} needs at least 2 items to estimate how much they "
                f"differ; the data has {len(h.items)}. Give each row's item "
                "in i, or fit CauseSpecificNHPP, without the frailty."
            )
        p = h.Z.shape[1]
        out = cls()
        out.event_types = h.event_types
        out.baselines = dict(zip(h.event_types, dists))
        out.n_covariates = p
        out.feature_names = names
        kept = np.arange(p)
        if p:
            with collect_aliased() as found:
                kept = np.setdiff1d(kept, alias_covariates(h.Z, True))
            warn_collected(found, "in the intensity of each event type")
        start = None
        if init is not None:
            start = np.asarray(init, dtype=float).reshape(-1)
            size = len(out.parameter_names)
            if start.size != size:
                raise ValueError(
                    f"'init' must have {size} values, in the order of "
                    f"parameter_names ({out.parameter_names}); got "
                    f"{start.size}."
                )
            low = np.array(
                [
                    -np.inf if b[0] is None else b[0]
                    for b in out._parameter_bounds()
                ]
            )
            if not np.all(np.isfinite(start)) or np.any(start <= low):
                raise ValueError(
                    "'init' must be finite, and above 0 for the baselines' "
                    f"positive parameters and theta; got {start.tolist()}."
                )
        found_at = maximise(
            data, h, dists, kept, start, coefficient_names(p, names, [])
        )
        # (a theta held at 0 comes back from its log scale as -0)
        out.params = found_at["params"] + 0.0
        out.maximum = found_at["maximum"]
        out.maximum_gap = found_at["maximum_gap"]
        if found_at["theta_zero"]:
            _warn_theta_zero(len(h.items))
        out._held = np.isnan(out.params)
        out._held[-1] = found_at["theta_zero"]
        out.data = data
        out._lik = CauseFrailtyLikelihood(h, dists)
        out._neg_ll = out._lik.value
        out._mle = out.params.copy()
        out._n_obs = float(h.N.sum())
        out._ll_null = found_at["ll_null"]
        out.item_ids = list(h.items)
        out.item_events = h.N.copy()
        out.item_exposure = np.asarray(
            out._lik.item_exposure(out._p()), dtype=float
        )
        return out

    @classmethod
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        cls,
        x: ArrayLike,
        Z: ArrayLike | None = None,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        e: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        tr: ArrayLike | None = None,
        baseline: Any = Duane,
        init: ArrayLike | None = None,
    ) -> CauseSpecificFrailty:
        """
        Fit the model to event times with their types, by maximum
        likelihood, the frailty integrated out in closed form.

        The arguments are those of
        :meth:`CauseSpecificProportionalIntensity.fit`, with the covariates
        optional. The items may be watched for different times. An item
        with no events (of one type, or of any) counts, as evidence of a
        low frailty: give it a ``c=1`` row.

        Parameters
        ----------
        x : array_like
            The event (and end-of-observation) times, pooled over items.
            Or a ``SurpyvalData`` with each row's unit ``i``, which holds
            the data: ``fit(data)``, with the other data arguments left
            out.
        Z : array_like or dict, optional
            Covariates: a matrix with one row per row of ``x`` (a 1-D
            array is a single covariate), a DataFrame (its column names
            then name the coefficients) or a ``{item: covariates}`` dict.
            They must be the same on every row of an item.
        i : array_like
            The item each row belongs to; at least two items.
        c : array_like, optional
            0 an event, 1 the end of an item's observation. An item
            without a ``c=1`` row was watched until its last event.
        n : array_like, optional
            Accepted for a uniform interface; every row stands for one
            event, so ``n > 1`` is refused.
        e : array_like
            The event type of each row; ``None`` on the end-of-observation
            rows. An event without a type is refused.
        tl : array_like or scalar, optional
            The age at which the observation of each item began.
        tr : array_like or scalar, optional
            Accepted for a uniform interface; a finite value (right
            truncation) is refused.
        baseline : CountingProcess or dict, optional
            The baseline intensity: ``Duane`` (the default, as for
            ``CauseSpecificProportionalIntensity``), ``CrowAMSAA``,
            ``CoxLewis`` or ``HPP``, for every type, or an ``{event type:
            baseline}`` dict.
        init : array_like, optional
            Starting values, in the order of ``parameter_names``. The
            default starts are tried as well.

        Returns
        -------
        CauseSpecificFrailty
            The fitted model. Where the items' counts differ no more than
            Poisson counts would, ``theta`` is estimated at its boundary 0
            and the fit warns: it is then the model without the frailty.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["seal", "seal", None, "bearing", None, None, "seal",
        ...      "bearing", "seal", "seal", "bearing", "seal", None,
        ...      "bearing", "seal", "seal", "bearing", "seal", "bearing",
        ...      "seal", None, "seal", None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)

        Watched for the same 60 months, the pumps' mean rates are the
        events over the 360 pump-months, 11 of the seals and 6 of the
        bearings:

        >>> round(model.params[1] * 360, 3), round(model.params[0] * 360, 3)
        (np.float64(11.0), np.float64(6.0))
        """
        if e is None:
            raise ValueError(_NO_TYPES)
        data = handle_xicn(x, i, c, n, tl=tl, tr=tr, Z=Z, e=e)
        return cls._fit_from_recurrent_data(data, baseline=baseline, init=init)

    @classmethod
    @column_arguments("x", "i", "c", "n", "e", "tl", "tr")
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: str | list[str] | None = None,
        e_col: str | None = None,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        **fit_options: Any,
    ) -> CauseSpecificFrailty:
        """
        Fit to an event log held in the columns of a
        :class:`pandas.DataFrame`, naming the columns to read; every other
        option of :meth:`fit` (``baseline``, ``init``, ``unit``) is passed
        to it.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> log = pd.DataFrame({
        ...     "month": [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...               5, 18, 26, 33, 41, 52, 58, 60, 28, 60],
        ...     "pump": [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2,
        ...     "mode": ["seal", "seal", None, "bearing", None, None, "seal",
        ...              "bearing", "seal", "seal", "bearing", "seal", None,
        ...              "bearing", "seal", "seal", "bearing", "seal",
        ...              "bearing", "seal", None, "seal", None],
        ... })
        >>> log["end"] = (log["month"] == 60).astype(int)
        >>> model = CauseSpecificFrailty.fit_from_df(
        ...     log, x_col="month", e_col="mode", i_col="pump", c_col="end",
        ...     baseline=HPP,
        ... )
        >>> model.event_types
        ['bearing', 'seal']
        """
        if e_col is None:
            raise ValueError(
                "e_col (the column of each failure's event type) is required."
            )
        refuse_recurrent_column_names(fit_options, "Z")
        model = fit_from_columns(cls, locals())
        if Z_cols is not None:
            names = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
            model.feature_names = [str(name) for name in names]
        model.df = as_pandas(df)
        return model

    # -- the parameters ----------------------------------------------------

    def _slices(self) -> list[tuple[slice, slice]]:
        """Where each type's baseline and coefficients are in ``params``."""
        out, at = [], 0
        for cause in self.event_types:
            k = len(self.baselines[cause].parameter_names)
            out.append(
                (slice(at, at + k), slice(at + k, at + k + self.n_covariates))
            )
            at += k + self.n_covariates
        return out

    def _parameter_names(self) -> list[str]:
        out = []
        labels = [str(k) for k in self.event_types]
        if len(set(labels)) < len(labels):  # (1 and "1")
            labels = [repr(k) for k in self.event_types]
        for cause, label in zip(self.event_types, labels):
            own = list(self.baselines[cause].parameter_names)
            own += coefficient_names(
                self.n_covariates, self.feature_names, own
            )
            out += [f"{label}: {name}" for name in own]
        return [*out, "theta"]

    def _parameter_bounds(self) -> list:
        out: list = []
        for cause in self.event_types:
            out += [
                *self.baselines[cause].bounds,
                *[(None, None)] * self.n_covariates,
            ]
        return [*out, (0, None)]

    def _estimated(self) -> npt.NDArray:
        return ~np.asarray(self._held, dtype=bool)

    def _p(self) -> npt.NDArray:
        """The parameters as the predictions take them: an aliased
        coefficient as 0."""
        return np.nan_to_num(np.asarray(self.params, dtype=float), nan=0.0)

    @property
    def theta(self) -> float:
        """The variance of the frailty; 0 where the items differ no more
        than Poisson counts do."""
        return float(self.params[-1])

    @property
    def coeffs(self) -> npt.NDArray:
        """The coefficients, one row per event type and one column per
        covariate (``nan`` where aliased): log rate ratios between items of
        the same frailty, and of the population's mean rates too."""
        return np.array(
            [self.params[coef] for _, coef in self._slices()], dtype=float
        ).reshape(len(self.event_types), self.n_covariates)

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine: ``nan`` in ``coeffs``, taken as 0 in predictions."""
        return np.flatnonzero(np.isnan(self.coeffs).any(axis=0))

    def _aliased_parameters(self) -> list[str]:
        """The names of the aliased coefficients (for ``param_cb``)."""
        return [
            name
            for name, v in zip(self.parameter_names, self.params)
            if np.isnan(v)
        ]

    def _covariance_matrix(self) -> tuple[npt.NDArray, bool]:
        """The inverse of autograd's Hessian of the negative marginal
        log-likelihood at the estimate, over the estimated parameters."""
        self._check_inference()
        lik = self._lik
        if lik is None:
            return super()._covariance_matrix()
        cached = self.__dict__.get("_cov_cache")
        if cached is not None:
            return cached
        full, free = self._p(), self._estimated()

        def neg_ll_free(values: Any) -> Any:
            parts, at = [], 0
            for j in range(full.size):
                parts.append(values[at] if free[j] else 0.0 * values[0])
                at += int(free[j])
            return lik(anp.array(parts))

        out = np.full((full.size, full.size), np.nan)
        with np.errstate(all="ignore"):
            H = np.asarray(_ag_hessian(neg_ll_free)(full[free]), dtype=float)
        found = bool(np.all(np.isfinite(H)))
        if found:
            try:
                out[np.ix_(free, free)] = np.linalg.inv(0.5 * (H + H.T))
            except np.linalg.LinAlgError:
                found = False
        self._cov_cache = (out, found)
        return out, found

    # -- predictions -------------------------------------------------------

    def _causes(self, event: Any) -> list:
        """``[event]``, a type of the model."""
        if event is None:
            raise missing_cause_error("This function")
        if event not in self.event_types:
            raise unknown_cause_error(event, self.event_types)
        return [event]

    def _rows(self, Z: Any, n: int) -> npt.NDArray:
        """``Z`` as one row of covariates per time."""
        p = self.n_covariates
        if p == 0:
            if Z is not None:
                raise ValueError(
                    "'Z' is not taken: the model was fitted without "
                    "covariates."
                )
            return np.zeros((n, 0))
        if Z is None:
            raise ValueError(
                f"'Z' is needed: the model has {p} covariate(s); give one "
                "row, or one row per time."
            )
        rows = np.asarray(named_covariates(Z, self.feature_names), dtype=float)
        if rows.ndim <= 1:
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[1] != p:
            raise ValueError(
                f"'Z' must have {p} column(s), one per covariate; got "
                f"{rows.shape[-1]}."
            )
        if rows.shape[0] == 1:
            return np.repeat(rows, n, axis=0)
        if rows.shape[0] != n and n != 1:
            raise ValueError(
                f"'Z' has {rows.shape[0]} rows for {n} times: give one row, "
                "or one row per time."
            )
        return rows

    def _paired(self, x: Any, Z: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The times and covariate rows paired."""
        x = np.asarray(x, dtype=float).reshape(-1)
        rows = self._rows(Z, x.size)
        if rows.shape[0] != x.size and x.size == 1:
            x = np.repeat(x, rows.shape[0])
        return x, rows

    def _multiplier(self, item: Any, frailty: Any, n: int) -> npt.NDArray:
        """What multiplies the population's intensity at each of ``n``
        times: 1, the mean frailty, for the population."""
        if item is not None and frailty is not None:
            raise ValueError(
                "Give item (an item of the fit) or frailty (a value), not "
                "both; with neither the frailty is averaged over."
            )
        if item is not None:
            return np.full(n, self._frailty_of(item))
        if frailty is None:
            return np.ones(n)
        try:
            u = np.asarray(frailty, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            u = np.array([-1.0])
        if np.any(u < 0) or np.any(np.isinf(u)):
            raise ValueError(
                "'frailty' must be a number, 0 or more (1 is an item of "
                f"average rates); got {frailty!r}."
            )
        if u.size not in (1, n):
            raise ValueError("'frailty' must be one value, or one per time.")
        return np.broadcast_to(u, (n,))

    def _frailty_of(self, item: Any) -> float:
        """The mean of a fitted item's frailty, given its history."""
        ids = self.item_ids or []
        if item not in ids:
            shown = to_native(ids[:8])
            raise ValueError(
                f"item={item!r} is not an item of the fit (they are "
                f"{shown}{' ...' if len(ids) > 8 else ''}). Leave item out "
                "for a new item, or give frailty=, from expected_frailty() "
                "for an item with a history of its own."
            )
        k = ids.index(item)
        assert self.item_events is not None and self.item_exposure is not None
        mean, _ = frailty_moments(
            self.item_events[k : k + 1],
            self.item_exposure[k : k + 1],
            self.theta,
            "gamma",
        )
        return float(mean[0])

    def _sum(
        self,
        name: str,
        params: npt.NDArray,
        x: npt.NDArray,
        rows: npt.NDArray,
        causes: list,
    ) -> npt.NDArray:
        """The ``cif`` or ``iif`` (``name``) at frailty 1 at the parameters
        ``params``, summed over the types ``causes``; ``nan`` outside a
        baseline's support."""
        total = np.zeros(x.size)
        with np.errstate(all="ignore"):
            for cause, (base, coef) in zip(self.event_types, self._slices()):
                if cause not in causes:
                    continue
                dist = self.baselines[cause]
                low, high = getattr(dist, "support", (-np.inf, np.inf))
                at = np.where((x >= low) & (x <= high), x, np.nan)
                value = np.asarray(
                    getattr(dist, name)(at, *params[base]), dtype=float
                )
                total = total + value * np.exp(rows @ params[coef])
        return total

    def _predict(
        self, name: str, x: Any, Z: Any, causes: list, item: Any, frailty: Any
    ) -> npt.NDArray:
        xs, rows = self._paired(x, Z)
        u = self._multiplier(item, frailty, xs.size)
        return u * self._sum(name, self._p(), xs, rows, causes)

    @keeps_query_shape
    def cif(
        self,
        x: ArrayLike,
        Z: Any = None,
        event: Any = None,
        item: Any = None,
        frailty: Any = None,
    ) -> Any:
        """
        The cumulative intensity of events of one type at age ``x``: the
        expected number of them by ``x``.

        Parameters
        ----------
        x : array_like
            Ages.
        Z : array_like, optional
            Covariates, for a model fitted with them: one row for every
            age, or one per age.
        event : hashable
            The event type; one of ``event_types``. Required
            (:meth:`total_cif` is of every type).
        item : hashable, optional
            An item of the fit: the value at the mean of its frailty given
            its history (:meth:`frailties`).
        frailty : float or array_like, optional
            The value at this frailty. Without ``item`` and ``frailty`` it
            is the population's, averaged over the frailty; as its mean is
            1 that is the value at ``frailty=1``.

        Returns
        -------
        numpy.ndarray
            The expected number, of the shape of ``x``.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.cif([30, 60], event="a").round(3)
        array([0.917, 1.833])
        >>> model.cif([30, 60], event="a", frailty=2).round(3)
        array([1.833, 3.667])
        """
        return self._predict("cif", x, Z, self._causes(event), item, frailty)

    @keeps_query_shape
    def iif(
        self,
        x: ArrayLike,
        Z: Any = None,
        event: Any = None,
        item: Any = None,
        frailty: Any = None,
    ) -> Any:
        """
        The intensity (rate) of events of one type at age ``x``: the
        derivative of :meth:`cif`, with its arguments. The population's is
        the mean rate over items of that age, not the rate of an item
        given its past.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.iif(30, event="b").round(4)
        np.float64(0.0167)
        """
        return self._predict("iif", x, Z, self._causes(event), item, frailty)

    @keeps_query_shape
    def total_cif(
        self,
        x: ArrayLike,
        Z: Any = None,
        item: Any = None,
        frailty: Any = None,
    ) -> Any:
        """
        The expected number of events of every type by age ``x``: the sum
        of the types' :meth:`cif`, with its arguments.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.total_cif(60).round(3)  # 17 events of six items
        np.float64(2.833)
        """
        return self._predict("cif", x, Z, self.event_types, item, frailty)

    @keeps_query_shape
    def total_iif(
        self,
        x: ArrayLike,
        Z: Any = None,
        item: Any = None,
        frailty: Any = None,
    ) -> Any:
        """
        The rate of events of any type at age ``x``: the sum of the types'
        :meth:`iif`, with its arguments.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.total_iif(30).round(4)
        np.float64(0.0472)
        """
        return self._predict("iif", x, Z, self.event_types, item, frailty)

    def _two_types(self, event: Any, other: Any) -> tuple:
        """The two different types a correlation is between."""
        if other is None:
            raise ValueError(
                "'other' is needed: the second event type of the "
                f"correlation, one of {self.event_types}."
            )
        if other not in self.event_types:
            raise unknown_cause_error(other, self.event_types, "other")
        self._causes(event)
        if event == other:
            raise ValueError(
                "'event' and 'other' are the same event type "
                f"({event!r}): give two different ones."
            )
        return event, other

    def _correlation(
        self,
        params: npt.NDArray,
        x: npt.NDArray,
        rows: npt.NDArray,
        types: tuple,
    ) -> npt.NDArray:
        """:meth:`correlation` at the parameters ``params``."""
        theta = params[-1]
        a, b = (self._sum("cif", params, x, rows, [k]) for k in types)
        with np.errstate(all="ignore"):
            return theta * np.sqrt(
                a / (1.0 + theta * a) * (b / (1.0 + theta * b))
            )

    @keeps_query_shape
    def correlation(
        self,
        x: ArrayLike,
        Z: Any = None,
        event: Any = None,
        other: Any = None,
    ) -> Any:
        """
        The correlation, over items alike in their covariates, of their
        numbers of events of two types by age ``x``,

        .. math::
            \\theta \\sqrt{\\frac{\\Lambda_j \\Lambda_k}
            {(1 + \\theta\\Lambda_j)(1 + \\theta\\Lambda_k)}},

        with :math:`\\Lambda` the types' population :meth:`cif` at ``x``.
        It is 0 at ``theta = 0`` and otherwise positive, rising towards 1
        as the counts grow: the model has no negative correlation. What the
        data say of it beyond that is what they say of ``theta``.

        Parameters
        ----------
        x : array_like
            Ages.
        Z : array_like, optional
            Covariates, as for :meth:`cif`.
        event, other : hashable
            The two event types.

        Returns
        -------
        numpy.ndarray
            The correlation, of the shape of ``x``.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.correlation([12, 60], event="a", other="b").round(2)
        array([0.15, 0.47])
        """
        types = self._two_types(event, other)
        xs, rows = self._paired(x, Z)
        return self._correlation(self._p(), xs, rows, types)

    # -- the items ---------------------------------------------------------

    def frailties(self, alpha_ci: float = 0.05) -> Any:
        """
        Each fitted item's predicted frailty: the mean of its frailty given
        its history, with an equal-tailed interval of that distribution.

        An item with ``n`` events of any type, where ``L`` were expected of
        it at frailty 1, has a gamma frailty given its history, of mean
        ``(n + 1/theta) / (L + 1/theta)``: its events over those expected,
        shrunk towards 1. Which types the events were of does not matter.
        The interval is at the fitted parameters and does not carry their
        uncertainty.

        Parameters
        ----------
        alpha_ci : float, optional
            The interval's total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            One row per item: ``events``, ``expected``, ``frailty``, and
            ``lower <level>`` and ``upper <level>``.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.frailties()["events"].tolist()
        [2.0, 1.0, 0.0, 6.0, 7.0, 1.0]
        """
        import pandas as pd

        check_alpha_ci(alpha_ci)
        N, A = self.item_events, self.item_exposure
        assert N is not None and A is not None and self.item_ids is not None
        mean, _ = frailty_moments(N, A, self.theta, "gamma")
        ends = frailty_quantiles(
            N, A, self.theta, "gamma", (alpha_ci / 2, 1 - alpha_ci / 2)
        )
        level = f"{100 * (1 - alpha_ci):g}%"
        return pd.DataFrame(
            {
                "events": N,
                "expected": A,
                "frailty": mean,
                f"lower {level}": ends[:, 0],
                f"upper {level}": ends[:, 1],
            },
            index=pd.Index(event_labels(self.item_ids), name="item"),
        )

    @keeps_query_shape
    def expected_frailty(
        self, x: ArrayLike, events: ArrayLike, Z: Any = None
    ) -> Any:
        """
        The expected frailty of an item not in the fit, given its history:
        watched from new to age ``x``, it had ``events`` events, of all
        types together. Give it as ``frailty=`` to :meth:`cif` or
        :meth:`iif` for the item's own.

        Parameters
        ----------
        x : array_like
            The item's age, or one per item.
        events : array_like
            Its number of events of any type: one, or one per age.
        Z : array_like, optional
            Covariates, as for :meth:`cif`.

        Returns
        -------
        numpy.ndarray
            The mean of the frailty given the history, of the shape of
            ``x``: 1 at age 0, and 1 throughout where ``theta`` is 0.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)

        Another pump, with four failures by month 30, and the bearing
        failures it can expect in the 30 months after:

        >>> u = model.expected_frailty(30, 4)
        >>> ahead = (model.cif(60, event="b", frailty=u)
        ...          - model.cif(30, event="b", frailty=u))
        >>> u.round(2), ahead.round(2)
        (np.float64(1.89), np.float64(0.95))
        """
        xs, rows = self._paired(x, Z)
        try:
            count = np.asarray(events, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            count = np.array([-1.0])
        if np.any(count < 0) or np.any(count != np.floor(count)):
            raise ValueError(
                "'events' must be the number of events so far, a whole "
                f"number of 0 or more; got {events!r}."
            )
        if count.size not in (1, xs.size):
            raise ValueError("'events' must be one count, or one per age.")
        A = self._sum("cif", self._p(), xs, rows, self.event_types)
        theta = self.theta
        return (1.0 + theta * count) / (1.0 + theta * A)

    def _superposed(self) -> FrailtyEvents:
        """Events of every type, for :func:`surpyval.forecast`."""
        return FrailtyEvents(self, self.event_types)

    def forecast(
        self,
        horizon: ArrayLike,
        age: ArrayLike | None = None,
        Z: Any = None,
        event: Any = None,
        item: ArrayLike | None = None,
        limit: ArrayLike | None = None,
        alpha_ci: float = 0.05,
        *,
        uncertainty: str | None = FIT_BY_DEFAULT,
    ) -> Any:
        """
        Forecast the number of events over the time ahead, of one type or
        of all, with prediction intervals that carry the frailty and the
        fitted parameters' uncertainty.

        Without ``age`` the units are the fitted items, each at the end of
        its observation and with the frailty its whole history gives it.
        At known parameters an item's count ahead given its history is
        negative binomial.

        Parameters
        ----------
        horizon : scalar or array_like
            The time ahead, or several increasing times ahead.
        age : array_like, optional
            The current age of each unit. These are new items, each of a
            frailty of its own, unless ``item`` names them.
        Z : array_like, optional
            Each unit's covariates, with ``age``, for a model that has
            them.
        event : hashable, optional
            The event type to count; by default events of every type.
        item : array_like, optional
            Each unit's item, with ``age``: a fitted item's label stands
            for it, with its history.
        limit : scalar or array_like, optional
            An age past which a unit's events are not counted.
        alpha_ci : float, optional
            The prediction intervals' significance level. Default 0.05.
        uncertainty : {'fit', None}, optional
            ``'fit'`` (the default): the intervals carry the fitted
            parameters' uncertainty too; ``None``: the parameters are taken
            as known (see :func:`surpyval.forecast`). Keyword only.

        Returns
        -------
        Forecast
            As :func:`surpyval.forecast` returns.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.forecast(12, event="b").per_unit.round(2).ravel()
        array([0.16, 0.11, 0.07, 0.35, 0.39, 0.11])
        """
        check_alpha_ci(alpha_ci)
        from surpyval.forecasting import forecast

        causes = self.event_types if event is None else self._causes(event)
        return forecast(
            FrailtyEvents(self, causes),
            age=age,
            horizon=horizon,
            Z=Z,
            limit=limit,
            alpha_ci=alpha_ci,
            cluster=item,
            uncertainty=uncertainty,
        )

    # -- the test of no frailty --------------------------------------------

    def frailty_test(self) -> Any:
        """
        The likelihood-ratio test of no frailty, ``theta = 0``: that items
        alike in their covariates have the same rates, so that the types
        are independent.

        The statistic is twice the gain in log-likelihood over
        :class:`CauseSpecificProportionalIntensity`. ``theta = 0`` is on
        the edge of its space, so under it the statistic is 0 half the
        time and :math:`\\chi^2_1` the other half (Self and Liang 1987):
        the p-value is half the :math:`\\chi^2_1` tail, and 1 where the
        estimate is 0. That is for many items; with few, the statistic is 0
        more than half the time and the test rejects less often than its
        level: in simulation, with 80 items of some 3 events each, 62% of
        the time and in 2.8% of the samples at a level of 5%.

        Returns
        -------
        pandas.DataFrame
            One row, ``theta = 0``: ``statistic``, ``p`` and
            ``reference`` (the null distribution).

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> round(float(model.frailty_test()["p"].iloc[0]), 3)
        0.023
        """
        import pandas as pd
        from scipy.stats import chi2

        self._check_fitted()
        statistic = max(0.0, 2.0 * (self.log_likelihood - self._ll_null))
        p = 1.0 if statistic <= 1e-9 else 0.5 * float(chi2.sf(statistic, 1))
        return pd.DataFrame(
            {
                "statistic": [statistic],
                "p": [p],
                "reference": ["50:50 mixture of 0 and chi2(1)"],
            },
            index=["theta = 0"],
        )

    # -- bounds ------------------------------------------------------------

    def _bound_kind(self, name: str, method: Any) -> str:
        """The ``method`` of the bound method ``name``, checked."""
        method = check_bound_method(self, name, method, _METHODS)
        if method != "wald" and self._lik is None:
            raise ValueError(
                f"method={method!r} needs the data the model was fitted "
                "to, which a model restored from a dict does not keep: "
                "refit the model to its data, or use method='wald'."
            )
        return method

    def _region(self) -> Any:
        """The likelihood-ratio searches over the parameters: ``theta`` on
        its range from 0, an aliased coefficient held at 0; kept."""
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        region = self.__dict__.get("_lr_region")
        if region is None:
            assert self._lik is not None
            region = self._lr_region = LikelihoodRegion(
                self._lik.value,
                self._p(),
                self.parameter_names,
                self._parameter_bounds(),
                set(np.flatnonzero(np.isnan(self.params)).tolist()),
                self._covariance_matrix()[0],
                neg_ll_grad=self._lik.gradient,
            )
        return region

    def _resampling(self) -> Any:
        """The bootstrap of the items: each drawn with all its events of
        every type, each copy an item of its own, and the model refitted
        to the resample. An event type with no event in it has a rate of 0
        there, the limit its likelihood is maximised at."""
        from surpyval.recurrent.parametric._bounds import resampling
        from surpyval.recurrent.regression._bounds import checked

        def refit(drawn: Any) -> Any:
            present = _present_types(drawn)
            fit = CauseSpecificFrailty._fit(
                drawn,
                {k: self.baselines[k] for k in present},
                None,
                self.feature_names,
            )
            if not self.n_covariates:
                return fit
            return checked(self, fit, drawn.Z, _first_coefficients)

        return resampling(self, refit)

    def _function_cb(
        self,
        name: str,
        value: Callable[[Any, npt.NDArray, Any, Any, Any], npt.NDArray],
        x: Any,
        Z: Any,
        frailty: Any,
        alpha_ci: float,
        bound: str,
        method: Any,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The bounds, by the method ``name``'s ``method``, on
        ``value(model, params, x, rows, u)``, positive."""
        self._check_inference()
        method = self._bound_kind(name, method)
        check_option("bound", bound, BOUNDS)
        # (each method has checked alpha_ci, whose warning is of its caller)
        warn_past_tested(alpha_ci, method, depth=1)
        xs, rows = self._paired(x, Z)
        u = self._multiplier(None, frailty, xs.size)
        if method == "wald":
            return self._wald(
                lambda p: value(self, p, xs, rows, u), alpha_ci, bound
            )
        if method == "lr":
            from surpyval.recurrent.parametric._bounds import lr_function_cb

            def certain(j: int) -> Callable:
                return lambda t: u[j] == 0 or (t == 0 and "cif" in name)

            def at(j: int) -> Callable:
                own = slice(j, j + 1)
                return lambda t, p: value(self, p, t, rows[own], u[own])

            region = self._region()
            return np.concatenate(
                [
                    lr_function_cb(
                        self,
                        at(j),
                        xs[j : j + 1],
                        alpha_ci,
                        bound,
                        zero=certain(j),
                        region=region,
                    )
                    for j in range(xs.size)
                ]
            )
        return self._bootstrap(
            lambda fit: value(fit, fit._p(), xs, rows, u),
            rows,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method,
        )

    def _wald(
        self,
        f: Callable[[npt.NDArray], npt.NDArray],
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """Delta-method bounds on the log of the positive ``f(params)``."""
        cov, found = self._covariance_matrix()
        if not found:
            warn_no_covariance()
        cov = cov.copy()
        held = ~self._estimated()
        cov[held, :] = 0.0
        cov[:, held] = 0.0
        at = self._p()
        with np.errstate(all="ignore"):
            se = delta_method_se(f, at, cov, scale_free=True)
            return log_transformed_cb(f(at), se, alpha_ci, bound)

    def _bootstrap(
        self,
        value: Callable[[Any], npt.NDArray],
        rows: npt.NDArray,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        method: str,
    ) -> npt.NDArray:
        """The percentile or BCa interval of ``value(refit)``, one per row
        of ``rows``."""
        from surpyval.recurrent.parametric._bounds import interval
        from surpyval.recurrent.regression._bounds import defined

        return interval(
            self._resampling(),
            lambda fit: defined(
                self, fit, value(fit), rows, _first_coefficients
            ),
            self,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        event: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`cif`: the population's, or at a value
        of ``frailty``. A fitted item's own has no bound, as its frailty is
        itself an estimate from few events (:meth:`forecast` gives a
        prediction interval of its count).

        Parameters
        ----------
        x : array_like
            Ages.
        Z : array_like, optional
            Covariates, as for :meth:`cif`.
        event : hashable
            The event type.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds add a last ``[lower, upper]`` axis.
        frailty : float or array_like, optional
            As for :meth:`cif`.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default): the delta method on the log, from the
            parameters' covariance. ``'lr'``: the extremes over the
            likelihood-ratio region of every parameter. ``'bootstrap'`` and
            ``'bca'``: from the model refitted to resamples of the items,
            each with its events of every type. The three last need the
            data, which a model restored from a dict does not keep.
        n_boot : int, optional
            The bootstrap's refits. Default 1000.
        random_state : optional
            The bootstrap's seed (see the conventions on seeds).

        Returns
        -------
        numpy.ndarray
            The bound(s).

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.cif_cb(60, event="a").round(2)
        array([0.76, 4.44])
        """
        check_alpha_ci(alpha_ci)
        causes = self._causes(event)
        return self._function_cb(
            "cif_cb",
            lambda m, p, t, rows, u: u * m._sum("cif", p, t, rows, causes),
            x,
            Z,
            frailty,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def iif_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        event: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`iif`, with the arguments of
        :meth:`cif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.iif_cb([20, 40], event="a").shape
        (2, 2)
        """
        check_alpha_ci(alpha_ci)
        causes = self._causes(event)
        return self._function_cb(
            "iif_cb",
            lambda m, p, t, rows, u: u * m._sum("iif", p, t, rows, causes),
            x,
            Z,
            frailty,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_cif_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`total_cif`, with the arguments of
        :meth:`cif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.total_cif_cb(60).round(2)
        array([1.26, 6.38])
        """
        check_alpha_ci(alpha_ci)
        causes = self.event_types
        return self._function_cb(
            "total_cif_cb",
            lambda m, p, t, rows, u: u * m._sum("cif", p, t, rows, causes),
            x,
            Z,
            frailty,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def total_iif_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        frailty: Any = None,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`total_iif`, with the arguments of
        :meth:`cif_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> bool(model.total_iif_cb(30, bound="upper") > model.total_iif(30))
        True
        """
        check_alpha_ci(alpha_ci)
        causes = self.event_types
        return self._function_cb(
            "total_iif_cb",
            lambda m, p, t, rows, u: u * m._sum("iif", p, t, rows, causes),
            x,
            Z,
            frailty,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def correlation_cb(
        self,
        x: ArrayLike,
        Z: Any = None,
        event: Any = None,
        other: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`correlation`, by the methods of
        :meth:`cif_cb`. The Wald bound is formed on the logit, so it stays
        between 0 and 1 and never reaches 0, whatever :meth:`frailty_test`
        says; it is ``nan`` where ``theta`` is estimated at 0. The
        likelihood-ratio bound has the lower end 0 where the data allow no
        frailty, and an upper end wherever the estimate is.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> model.correlation_cb(
        ...     60, event="a", other="b", method="lr").round(2)
        array([0.01, 0.9 ])
        """
        types = self._two_types(event, other)
        self._check_inference()
        method = self._bound_kind("correlation_cb", method)
        check_option("bound", bound, BOUNDS)
        check_alpha_ci(alpha_ci)
        warn_past_tested(alpha_ci, method)
        xs, rows = self._paired(x, Z)
        if method == "wald":
            return self._wald_correlation(xs, rows, types, alpha_ci, bound)
        if method == "lr":
            from surpyval._likelihood_ratio.profile import profile_bounds

            region = self._region()
            width = 2 if bound == "two-sided" else 1
            out = np.zeros((xs.size, width))
            at = self._correlation(self._p(), xs, rows, types)
            for j in range(xs.size):
                own = slice(j, j + 1)
                if np.isnan(at[j]):
                    out[j] = np.nan
                elif xs[j] != 0:  # (at age 0 there are no events)
                    out[j] = profile_bounds(
                        region,
                        lambda p, own=own: float(
                            self._correlation(p, xs[own], rows[own], types)[0]
                        ),
                        alpha_ci,
                        bound,
                        ends=(0.0, 1.0),
                    )
            return out if width == 2 else out[:, 0]
        return self._bootstrap(
            lambda fit: fit._correlation(fit._p(), xs, rows, types),
            rows,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method,
        )

    def _wald_correlation(
        self,
        x: npt.NDArray,
        rows: npt.NDArray,
        types: tuple,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The delta method on the logit of the correlation."""
        r = self._correlation(self._p(), x, rows, types)

        def odds(p: npt.NDArray) -> npt.NDArray:
            value = self._correlation(p, x, rows, types)
            return value / (1.0 - value)

        out = self._wald(odds, alpha_ci, bound)
        out = out / (1.0 + out)
        # (0 for certain at age 0; else 0 is the edge theta = 0)
        out[(r == 0) & (x != 0)] = np.nan
        return out

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a named parameter, by the methods of
        :meth:`cif_cb`.

        The Wald bound is on the log scale for a positive parameter
        (``theta`` among them), and ``nan`` for a ``theta`` estimated at
        0. The likelihood-ratio bound (the profile likelihood's) on
        ``theta`` starts at 0 where the data allow no frailty, and has an
        upper end wherever the estimate is.

        Parameters
        ----------
        name : str
            One of :attr:`parameter_names`.
        alpha_ci : float, optional
            Total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As for :meth:`cif_cb`.
        n_boot : int, optional
            The bootstrap's refits. Default 1000.
        random_state : optional
            The bootstrap's seed (see the conventions on seeds).

        Returns
        -------
        numpy.ndarray
            The bound(s).

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> lo, hi = model.param_cb("theta", method="lr")
        >>> bool(0 < lo < model.theta < hi)
        True
        """
        from surpyval._bootstrap import check_refits
        from surpyval.recurrent.parametric._bounds import interval
        from surpyval.univariate.regression._likelihood_ratio import (
            profile_bounds,
        )

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of {names}"
            )
        method = self._bound_kind("param_cb", method)
        warn_past_tested(alpha_ci, method)

        def check() -> None:
            if method in ("bootstrap", "bca"):
                check_refits(n_boot, random_state)

        aliased = aliased_bound(self, name, bound, check)
        if aliased is not None:
            return aliased
        if method == "wald":
            self._check_inference()
            if name == "theta" and self.theta == 0:
                return no_wald_at_an_end(name, bound)
            if not self._estimated()[names.index(name)]:
                return np.full(2 if bound == "two-sided" else 1, np.nan)
            return super().param_cb(name, alpha_ci, bound)
        if method == "lr":
            return profile_bounds(self._region(), name, alpha_ci, bound)

        def value(fit: Any) -> npt.NDArray:
            # (nan in a refit without an event of its type)
            own = dict(zip(fit.parameter_names, fit.params.tolist()))
            return np.array([own.get(name, np.nan)])

        return interval(
            self._resampling(),
            value,
            self,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        ).reshape(-1)

    # -- reports -----------------------------------------------------------

    def coefficients(self, alpha_ci: float = 0.05) -> Any:
        """
        The coefficient table, one row per event type and covariate, as
        :meth:`CauseSpecificProportionalIntensity.coefficients`: the
        coefficient, the rate ratio ``exp(coef)``, the standard error,
        Wald intervals and the test of no effect on that type.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(event, covariate)``.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> harsh = [int(k in (1, 4, 6)) for k in i]
        >>> model = CauseSpecificFrailty.fit(
        ...     x, harsh, i=i, c=c, e=e, baseline=HPP
        ... )
        >>> model.coefficients()["exp(coef)"].round(2)
        event  covariate
        a      coef_0       1.75
        b      coef_0       0.50
        Name: exp(coef), dtype: float64
        """
        import pandas as pd

        from surpyval.univariate.regression._summary import coefficient_table

        check_alpha_ci(alpha_ci)
        cov, _ = self._covariance_matrix()
        own = coefficient_names(self.n_covariates, self.feature_names, [])
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.diag(cov))
        tables, events = [], []
        for cause, (_, coef) in zip(self.event_types, self._slices()):
            tables.append(
                coefficient_table(own, self.params[coef], se[coef], alpha_ci)
            )
            events += [cause] * len(own)
        stacked = pd.concat(tables)
        stacked.index = pd.MultiIndex.from_arrays(
            [event_labels(events), list(stacked.index)],
            names=["event", "covariate"],
        )
        return stacked

    def __repr__(self) -> str:
        title = "Cause-specific shared frailty recurrence model"
        lines = [title, "=" * len(title)]
        for cause in self.event_types:
            lines.append(f"{cause!s:<20}: {self.baselines[cause].name}")
        lines += [
            f"{'Frailty':<20}: gamma, one per item, on every type",
            f"{'Fitted by':<20}: MLE",
            "Parameters          :",
        ]
        names = self.parameter_names
        width = max(10, *(len(name) for name in names))
        for name, value in zip(names, self.params):
            lines.append(f"    {name:>{width}}: {value:.6g}")
        return "\n".join(lines) + notes_text(self) + "\n"

    # -- saving ------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        A plain, JSON-safe dict of the model: its event types and
        baselines, the parameters and their covariance (so that the Wald
        bounds survive), and each item's number of events and cumulative
        intensity (so that :meth:`frailties` does). The data are not kept:
        the likelihood, the other bounds, the test and a forecast of the
        fitted items at their own ages need a refit.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> again = CauseSpecificFrailty.from_dict(model.to_dict())
        >>> bool(again.cif(30, event="a") == model.cif(30, event="a"))
        True
        """
        assert self.item_events is not None and self.item_exposure is not None
        return stamp_schema(
            {
                "model": _NAME,
                "event_types": to_native(list(self.event_types)),
                "baselines": [
                    saved_dist(self.baselines[k]) for k in self.event_types
                ],
                "params": np.asarray(self.params, dtype=float).tolist(),
                "n_covariates": int(self.n_covariates),
                "feature_names": (
                    None
                    if self.feature_names is None
                    else [str(n) for n in self.feature_names]
                ),
                "held": [bool(v) for v in self._held],
                "covariance": self._covariance_entry(),
                "item_ids": to_native(list(self.item_ids or [])),
                "item_events": self.item_events.tolist(),
                "item_exposure": self.item_exposure.tolist(),
                **maximum_entry(self.maximum, self.maximum_gap),
            }
        )

    @classmethod
    def from_dict(cls, model_dict: dict) -> CauseSpecificFrailty:
        """
        Rebuild a model from :meth:`to_dict`'s dict, without its data.

        Examples
        --------
        >>> from surpyval.recurrent import HPP, CauseSpecificFrailty
        >>> x = [12, 31, 60, 22, 60, 60, 8, 15, 24, 39, 47, 55, 60,
        ...      5, 18, 26, 33, 41, 52, 58, 60, 28, 60]
        >>> i = [1] * 3 + [2] * 2 + [3] + [4] * 7 + [5] * 8 + [6] * 2
        >>> c = [int(v == 60) for v in x]
        >>> e = ["a", "a", None, "b", None, None, "a", "b", "a", "a", "b",
        ...      "a", None, "b", "a", "a", "b", "a", "b", "a", None, "a",
        ...      None]
        >>> model = CauseSpecificFrailty.fit(x, i=i, c=c, e=e, baseline=HPP)
        >>> again = CauseSpecificFrailty.from_dict(model.to_dict())
        >>> again.theta == model.theta
        True
        """
        require_model_tag(
            model_dict, _NAME, "a cause-specific shared-frailty model"
        )
        out = cls()
        out.event_types = [
            label_from_native(v) for v in model_dict["event_types"]
        ]
        out.baselines = {
            k: intensity_dist_by_name(name)
            for k, name in zip(out.event_types, model_dict["baselines"])
        }
        out.n_covariates = int(model_dict["n_covariates"])
        names = model_dict.get("feature_names")
        out.feature_names = None if names is None else list(names)
        out.params = np.asarray(dict_numbers(model_dict, "params"), float)
        if out.params.size != len(out.parameter_names):
            raise ValueError(
                "The serialised 'params' must have one value for each of "
                f"{out.parameter_names}; got {out.params.size}."
            )
        out._held = np.asarray(model_dict["held"], dtype=bool)
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out.item_ids = [label_from_native(v) for v in model_dict["item_ids"]]
        out.item_events = np.asarray(
            dict_numbers(model_dict, "item_events"), float
        )
        out.item_exposure = np.asarray(
            dict_numbers(model_dict, "item_exposure"), float
        )
        out.data = None
        out._restore_covariance(model_dict, out.params)
        return out


def _first_coefficients(model: Any) -> npt.NDArray:
    """The coefficients of the model's first event type, ``nan`` where
    aliased (the same columns for every type)."""
    return np.asarray(model.coeffs, dtype=float)[0]


def _present_types(data: Any) -> list:
    """The event types with an event in a resample's ``data``."""
    with ignoring_warnings():
        found = list(data.event_types)
    if not found:
        raise ValueError("the resample has no event")
    return found
