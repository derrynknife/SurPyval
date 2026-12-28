"""
Parametric competing-risks regression.

``ParametricCompetingRisksRegression`` gives every cause of failure its own
parametric regression model of the covariates -- a Weibull proportional
hazards model for one cause, a lognormal accelerated failure time model
for another -- and assembles from them each cause's cumulative incidence
at any covariate row, as a smooth curve that goes on past the last
observation.

It is the regression counterpart of
:class:`~surpyval.univariate.competing_risks.ParametricCompetingRisks`
(one distribution per cause, no covariates) and the parametric
counterpart of the cause-specific Cox model
(:class:`~surpyval.univariate.competing_risks.
CompetingRisksProportionalHazards`), whose cumulative incidences are step
functions that stop at the last event.

The likelihood of cause-specific hazard models **factorises across the
causes**: a unit that failed from cause :math:`k` at :math:`x` contributes
:math:`h_k(x \\mid Z)` times the survival from every cause, and the
survival from every cause is the product of the causes' own
:math:`\\exp\\{-H_j(x \\mid Z)\\}`. So the parameters of cause :math:`k`
are fitted by its own regression with the failures of the other causes
right-censored, exactly. Nothing is assumed about how the causes' latent
failure times depend on each other: the cause-specific hazards, and the
cumulative incidences built from them, are identified by the data either
way (see "Net and crude probabilities" in
:doc:`/Competing Risks Analysis`). Only the *net* functions of one cause
(``sf(x, Z, event=k)``: what would happen were the other causes removed)
need the causes to be independent to mean that.

The cumulative incidence of cause :math:`k` at covariates :math:`Z` is

.. math::
    \\mathrm{CIF}_k(t \\mid Z) = \\int_0^t h_k(u \\mid Z)\\,S(u \\mid Z)\\,du,
    \\qquad S(u \\mid Z) = \\exp\\Big\\{-\\sum_j H_j(u \\mid Z)\\Big\\},

and the causes' incidences sum to the all-cause failure probability
:math:`1 - S(t \\mid Z)`.

A left- or interval-censored row (a unit found failed from a known cause
at an inspection, some time since the one before) contributes
:math:`\\mathrm{CIF}_k(b \\mid Z) - \\mathrm{CIF}_k(a \\mid Z)`, which holds
every cause's parameters at once, so with such rows the causes are fitted
together (see :meth:`ParametricCompetingRisksRegression.fit`).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.integrate import quad
from scipy.optimize import brentq

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks._assembly import (
    FALL_BETWEEN,
    block_diagonal,
    delta_variance,
    first_failures,
    incidence_with_failures,
    integrand_function,
    narrow_falls,
    shares_evaluations,
    summed_ic_terms,
    wald_all_cause_bound,
    wald_cif_bound,
    warn_unsettled_incidence,
)
from surpyval.univariate.competing_risks._constant_rates import (
    power_of as constant_power_of,
)
from surpyval.univariate.competing_risks._constant_rates import (
    refuse_no_maximum as refuse_constant_rates,
)
from surpyval.univariate.competing_risks._constant_rates import (
    regression_gap as constant_rate_regression_gap,
)
from surpyval.univariate.competing_risks._constant_rates import (
    rows_of as constant_rate_rows,
)
from surpyval.univariate.competing_risks._early_ages import Early, EarlyAges
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
    ordered_labels,
)
from surpyval.univariate.information_criteria import SummedCriteriaMixin
from surpyval.univariate.parametric import ExpoWeibull
from surpyval.univariate.regression import WeibullPH
from surpyval.univariate.regression._aliasing import (
    collect_aliased,
    dataframe_covariates,
    warn_collected,
)
from surpyval.univariate.regression._closed_form_qf import closed_form_times
from surpyval.univariate.regression._count_life import refuse_on_counts
from surpyval.univariate.regression.kinds import (
    ACCELERATED_LIFE,
    ADDITIVE_HAZARD,
    PROPORTIONAL_HAZARD,
)
from surpyval.univariate.regression.parametric_regression_model import (
    ParametricRegressionModel,
)
from surpyval.univariate.regression.regression_data import (
    DataFrameRegressionMixin,
    check_finite_event_times,
    restore_covariate_meta,
    serialise_covariate_meta,
)
from surpyval.utils import check_c_and_e, check_e_and_x, xcnt_handler
from surpyval.utils._value_method import value_method
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import (
    check_covariate_rows,
    finite_covariate_mask,
)
from surpyval.utils.data_formats import resolve_cr_censoring
from surpyval.utils.dataframe import (
    cause_column,
    check_columns,
    exact_or_range_frame,
    fit_from_columns,
    frame_column,
    read_column,
    require_frame,
)
from surpyval.utils.linalg import standard_errors_of
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    combined_gap,
    combined_held,
    combined_maximum,
    estimates_only,
    reached,
    refused_in,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    flatten_query,
    keeps_query_shape,
)
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.unsettled import searched
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    unknown_cause_error,
    validate_cif_event,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import (
    stays_in_every_part,
    wald_needs_a_maximum,
)
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

from .._alone import ADVICE
from ..parametric._bounds import (
    Refit,
    bca,
    check_rows,
    joint_region,
    lr_curve,
    no_data_error,
    refits,
    sure_by_ff,
)
from ..parametric.parametric_competing_risks import check_some_cause
from . import _interval_likelihood as joint
from ._life_bounds import RegressionLifeBoundsMixin
from .competing_risks_proportional_hazard import _entry_or_none
from .fine_gray import _validated

if TYPE_CHECKING:
    import pandas as pd

_CB_ON = ("cif", "sf", "ff", "Hf", "R", "F")
_CB_METHODS = ("wald", "lr", "bootstrap", "bca")


def _window_flags(x: Any, e: Any, c: Any, n: Any, tl: Any) -> Any:
    """The times and censoring flags of data with a left- or
    interval-censored row, or ``None`` where no row is one. Flags not
    given are derived from the times, as every fit derives them (``[xl,
    xr]`` is 2, or -1 with no lower end), and a row with no cause that is
    no window is censored."""
    if c is not None:
        try:
            flags = np.asarray(c, dtype=float)
        except (TypeError, ValueError):
            return None
        return (x, c) if np.isin(flags, (-1, 2)).any() else None
    try:
        with ignoring_warnings():
            x, derived, _, _ = xcnt_handler(
                x, None, n, tl=tl, group_and_sort=False
            )
            _, by_cause = resolve_cr_censoring(e, None)
    except (TypeError, ValueError, IndexError):
        return None  # (the ordinary checks say what is wrong)
    if not np.isin(derived, (-1, 2)).any() or by_cause.size != derived.size:
        return None
    return x, np.where((by_cause == 1) & (derived == 0), 1, derived)


def _times_column(df: Any, value: Any, argument: str) -> npt.NDArray:
    """The times of ``fit_from_df``: the column ``x_col``, or the ``[xl,
    xr]`` rows of a pair of them, a blank end an open one."""
    if isinstance(value, str) or not isinstance(value, list):
        return read_column(df, value, argument)
    lower, upper = (
        np.asarray(frame_column(df, name, arg, time=True), dtype=float)
        for name, arg in zip(value, ("xl_col", "xr_col"))
    )
    return np.column_stack(
        [
            np.where(np.isnan(lower), -np.inf, lower),
            np.where(np.isnan(upper), np.inf, upper),
        ]
    )


def _validated_windows(
    x: Any, Z: Any, e: Any, c: Any, n: Any, tl: Any
) -> tuple[
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray | None,
]:
    """The checked ``(x, Z, e, c, n, tl)`` of data with left- or
    interval-censored rows, ``x`` its ``[xl, xr]`` rows: read as the exact
    and right-censored rows are (:func:`~.fine_gray._validated`), with a
    failure in a window allowed to have no cause."""
    if tl is not None and np.ndim(tl) == 2:
        raise ValueError(
            "ParametricCompetingRisksRegression takes left truncation "
            "(delayed entry) only, as a one-dimensional `tl` of entry "
            "times, one per row. Pass the entry times alone, tl=entry."
        )
    e, c = resolve_cr_censoring(e, c, x)
    x, c, n, t = xcnt_handler(x, c, n, tl=tl, group_and_sort=False)
    x, c, n = (np.asarray(a, dtype=float) for a in (x, c, n))
    if x.ndim == 1:
        x = np.column_stack([x, x])
    check_e_and_x(e, x[:, 0])
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    elif Z.ndim != 2:
        raise ValueError("Covariate matrix must be two dimensional")
    check_covariate_rows(Z, x.shape[0])
    entry = np.asarray(t, dtype=float)[:, 0]
    keep = finite_covariate_mask(Z)
    x, Z, e, c, n, entry = (a[keep] for a in (x, Z, e, c, n, entry))
    # (a window needs no cause: masked as censored for the check of the
    # others, which refuses an exact failure without one)
    nameless = np.array([v is None for v in e], dtype=bool)
    window = (c == -1) | (c == 2)
    e = check_c_and_e(np.where(window & nameless, 1, c), e)
    check_finite_event_times(x[:, 0], np.where(window, 1, c))
    return x, Z, e, c, n, entry if np.isfinite(entry).any() else None


def _cause_fitters(model: Any, causes: list) -> dict:
    """The regression fitter of each cause: ``model`` for every one, or
    its entry of a ``{cause: fitter}`` dict; each must be a parametric
    regression fitter."""
    if isinstance(model, dict):
        missing = [k for k in causes if k not in model]
        if missing:
            raise ValueError(
                "`model` has no regression fitter for the cause(s) {}; "
                "give one for every cause {}.".format(missing, causes)
            )
        fitters = {k: model[k] for k in causes}
    else:
        fitters = {k: model for k in causes}
    for k, fitter in fitters.items():
        if not isinstance(fitter, DataFrameRegressionMixin):
            raise ValueError(
                "`model` must be a parametric regression fitter, such as "
                "WeibullPH, ExponentialPH, WeibullAFT, LogNormalAFT or "
                "LogNormalPO (for every cause, or one per cause in a "
                "dict); got {!r} for cause {!r}. For a semi-parametric "
                "(Cox) model of each cause use "
                "CompetingRisksProportionalHazards.".format(fitter, k)
            )
        refuse_on_counts(
            getattr(fitter, "dist", None),
            f"Competing risks regression (cause {k!r})",
            "two causes can tie at a count, and the incidence of each is a "
            "sum over the counts, where this model integrates. Use a "
            "continuous baseline, such as WeibullPH.",
        )
    return fitters


def _cause_inits(init: Any, causes: list) -> dict:
    """The starting values of each cause's fit: ``init`` for every cause,
    or its entry of a ``{cause: init}`` dict (a cause left out starts at
    its fitter's default)."""
    if isinstance(init, dict):
        unknown = [k for k in init if k not in causes]
        if unknown:
            raise ValueError(
                "`init` has starting values for {}, which are not causes "
                "in the data {}.".format(unknown, causes)
            )
        return {k: init.get(k) for k in causes}
    return {k: init for k in causes}


@names_its_missing_bounds
class ParametricCompetingRisksRegression(
    RegressionLifeBoundsMixin,
    SummedCriteriaMixin,
    ParameterBoundsMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    """
    A parametric competing-risks regression: one parametric regression
    model per cause, each of that cause's hazard given the covariates,
    combined into cumulative incidence functions of time and covariates.

    Build it from data with :meth:`fit` or :meth:`fit_from_df`. The
    fitted per-cause models are ordinary SurPyval regression models, in
    ``models[cause]``; ``causes`` lists the causes in order. Every
    function takes the times ``x`` and the covariate rows ``Z`` as the
    regressions take them: one row per time, one row used at every time,
    or one time for every row.

    ``event`` picks a cause. Without it ``hf``, ``Hf``, ``sf``, ``ff``
    and ``df`` are the all-cause functions (any failure); with it they are
    the cause's *net* ones (its own model, as if the other causes were
    removed). ``cif(x, Z, event)`` is the cumulative incidence: the
    probability of having failed from that cause by ``x``, with the other
    causes competing.

    ``diagnose()`` on the whole model is not built yet and says so: check
    each cause's own regression, ``models[cause].diagnose()``.
    """

    #: The causes, in sorted order.
    causes: list
    #: Each cause's fitted regression model, by cause.
    models: dict
    # The rows of a fit, its fitters and starting values, for the
    # bootstrap's resamples (whose refits are kept in ``_boot_refits``
    # by ``(n_boot, random_state)`` for an integer seed). Not saved by
    # ``to_dict``.
    _fit_rows: dict | None = None
    # The joint fit of data with left- or interval-censored rows: its
    # covariance (``None`` where the Hessian was not positive definite),
    # negative log-likelihood, parameter count and BIC sample size; and
    # its likelihood, for the likelihood-ratio bounds (not saved by
    # ``to_dict``). ``None`` for a model fitted a cause at a time.
    _joint: dict | None = None
    _joint_likelihood: Any = None

    @property
    def _fitted_jointly(self) -> bool:
        """Whether the causes were fitted together (left- or
        interval-censored rows)."""
        return self._joint is not None

    # -- covariate metadata, shared with the causes' models ---------------

    @property
    def feature_names(self) -> list | None:
        """The covariates' names (a DataFrame ``Z``, or ``fit_from_df``),
        which name the coefficients and by which a DataFrame of new
        covariates is read; ``None`` for an array ``Z``."""
        return self._first().feature_names

    @feature_names.setter
    def feature_names(self, names: list | None) -> None:
        for model in self.models.values():
            model.feature_names = names

    @property
    def formula(self) -> Any:
        """The formula the covariates were built with (``fit_from_df``
        with ``formula``), else ``None``."""
        return self._first().formula

    @formula.setter
    def formula(self, formula: Any) -> None:
        for model in self.models.values():
            model.formula = formula

    @property
    def _model_spec(self) -> Any:
        return self._first()._model_spec

    @_model_spec.setter
    def _model_spec(self, spec: Any) -> None:
        for model in self.models.values():
            model._model_spec = spec

    def _first(self) -> Any:
        return self.models[self.causes[0]]

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the fitted model to a plain, JSON-serialisable dict:
        the causes and each cause's regression model (its own
        ``to_dict``, with its parameter covariance), and the covariates'
        names and formula. The reloaded model reproduces every
        prediction, and its Wald bounds and summary. A model fitted to
        left- or interval-censored rows also stores its joint fit under
        ``"joint"`` (the covariance over every cause's parameters, the
        negative log-likelihood, the number of parameters and the BIC's
        sample size), and is stamped schema 8, which an older SurPyval
        refuses rather than load it without the terms between causes.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool(np.allclose(restored.cif([5, 9], [1], "a"),
        ...                  model.cif([5, 9], [1], "a")))
        True
        """
        out: dict = {
            "model": "ParametricCompetingRisksRegression",
            "causes": to_native(list(self.causes)),
            "models": [self.models[cause].to_dict() for cause in self.causes],
        }
        if self._joint is not None:
            fitted = {
                "neg_ll": float(self._joint["neg_ll"]),
                "k": int(self._joint["k"]),
                "n": float(self._joint["n"]),
            }
            if self._joint["covariance"] is not None:
                fitted["covariance"] = np.asarray(
                    self._joint["covariance"], dtype=float
                ).tolist()
            out["joint"] = fitted
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> ParametricCompetingRisksRegression:
        """Rebuild a parametric competing-risks regression from a
        :meth:`to_dict` dictionary."""
        require_model_tag(
            model_dict,
            "ParametricCompetingRisksRegression",
            "a parametric competing-risks regression",
        )
        out = cls()
        out.causes = [label_from_native(k) for k in model_dict["causes"]]
        out.models = {
            cause: ParametricRegressionModel.from_dict(sub)
            for cause, sub in zip(out.causes, model_dict["models"])
        }
        fitted = model_dict.get("joint")
        if fitted is not None:
            cov = fitted.get("covariance")
            out._joint = {
                "covariance": (
                    None if cov is None else np.array(cov, dtype=float)
                ),
                "neg_ll": float(fitted["neg_ll"]),
                "k": int(fitted["k"]),
                "n": float(fitted["n"]),
            }
        restore_covariate_meta(out, model_dict)
        return out

    def __repr__(self) -> str:
        kinds = ", ".join(
            "{}: {} ({})".format(
                k, self.models[k].distribution.name, self.models[k].kind
            )
            for k in self.causes
        )
        return (
            "Parametric Competing Risks Regression SurPyval Model\n"
            "====================================================\n"
            "Causes              : {causes}\n"
            "Cause models        : {kinds}\n"
            "Covariates          : {names}".format(
                causes=list(self.causes),
                kinds=kinds,
                names=", ".join(self._coefficient_names()),
            )
        )

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficient the data do not
        determine (a constant column, or a combination of the others):
        their coefficients are ``nan`` in ``params`` and taken as 0 in
        the predictions, as on the causes' own models, whose ``aliased``
        these are (every cause is fitted to the same covariates)."""
        found = [
            np.asarray(self.models[k].aliased, dtype=int).ravel()
            for k in self.causes
        ]
        return np.unique(np.concatenate(found)).astype(int)

    def _coefficient_names(self) -> list[str]:
        return [str(name) for name in self._first()._coefficient_names()]

    # -- helpers -----------------------------------------------------------

    def _check_event(self, event: Any) -> None:
        if event not in self.models:
            raise unknown_cause_error(event, self.causes)

    def _of(self, event: Any, x: Any, Z: Any) -> list:
        """The models a function is over, every cause's or ``event``'s,
        once the times ``x`` and the rows of ``Z`` are seen to pair (these
        functions have no ``grid`` for the refusal to name, as a cause's
        own have: #2002)."""
        if event is not None:
            self._check_event(event)
        check_paired_rows(np.size(x), self._rows(Z).shape[0], grid=False)
        causes = self.causes if event is None else [event]
        return [self.models[k] for k in causes]

    def _rows(self, Z: Any) -> npt.NDArray:
        """``Z`` as numeric covariate rows ``(m, p)``, read as the
        causes' models read it (a DataFrame by the fitted columns or
        formula)."""
        first = self._first()
        return covariate_rows(first._prepare_Z(Z), first._n_covariates())

    def _pairs(self, x: Any, Z: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The times and covariate rows paired, each of the same length:
        one row for every time, or one time for every row."""
        t = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        rows = self._rows(Z)
        check_paired_rows(t.size, rows.shape[0], grid=False)
        # (an empty query stays empty)
        m = rows.shape[0] if t.size == 1 else t.size
        return (
            np.array(np.broadcast_to(t, (m,))),
            np.array(np.broadcast_to(rows, (m, rows.shape[1]))),
        )

    # -- cause-specific and all-cause functions ---------------------------

    def Hf(self, x: npt.ArrayLike, Z: Any, event: Any = None) -> npt.NDArray:
        """Cumulative hazard at times ``x`` and covariates ``Z``: the
        all-cause :math:`\\sum_k H_k(x \\mid Z)`, or with ``event=k``
        cause ``k``'s own."""
        return sum(m.Hf(x, Z) for m in self._of(event, x, Z))

    def hf(self, x: npt.ArrayLike, Z: Any, event: Any = None) -> npt.NDArray:
        """Hazard rate at times ``x`` and covariates ``Z``: the all-cause
        :math:`\\sum_k h_k(x \\mid Z)`, or with ``event=k`` the
        cause-specific hazard of ``k``."""
        return sum(m.hf(x, Z) for m in self._of(event, x, Z))

    def sf(self, x: npt.ArrayLike, Z: Any, event: Any = None) -> npt.NDArray:
        """
        Survival at times ``x`` and covariates ``Z``. ``event=None`` (the
        default) is the all-cause survival, the probability of no failure
        of any cause by ``x``: :math:`\\prod_k S_k(x \\mid Z)`.
        ``event=k`` is the *net* survival of cause ``k``, its own model's
        (as if the other causes were removed); it is not one minus the
        cumulative incidence, which is :meth:`cif`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.sf([5, 10], [[0], [1]]).round(4)
        array([0.6439, 0.0749])
        >>> model.sf([5, 10], [[0], [1]], event="a").round(4)
        array([0.8033, 0.1246])
        """
        out: Any = 1.0
        for m in self._of(event, x, Z):
            out = out * m.sf(x, Z)
        return out

    def ff(self, x: npt.ArrayLike, Z: Any, event: Any = None) -> npt.NDArray:
        """Failure probability at times ``x`` and covariates ``Z``: the
        all-cause one, ``1 - sf`` (the sum of the causes' cumulative
        incidences), or with ``event=k`` the net one of cause ``k`` alone
        (its own model's; for the probability of failing from ``k`` with
        the other causes competing, use :meth:`cif`)."""
        if event is not None:
            return self._of(event, x, Z)[0].ff(x, Z)
        return 1.0 - self.sf(x, Z)

    def df(self, x: npt.ArrayLike, Z: Any, event: Any = None) -> npt.NDArray:
        """Density at times ``x`` and covariates ``Z``: of the time to
        the first failure of any cause, ``hf * sf``, or with ``event=k``
        the net density of cause ``k`` alone (its own model's). The
        density of failures *from* a cause with the others competing is
        :meth:`iif`."""
        if event is not None:
            return self._of(event, x, Z)[0].df(x, Z)
        return self.hf(x, Z) * self.sf(x, Z)

    def iif(self, x: npt.ArrayLike, Z: Any, event: Any) -> npt.NDArray:
        """The instantaneous incidence (the sub-distribution density) of
        cause ``event`` at times ``x`` and covariates ``Z``:
        :math:`h_k(x \\mid Z)\\,S(x \\mid Z)`, the derivative of
        :meth:`cif`."""
        self._check_event(event)
        return self.hf(x, Z, event) * self.sf(x, Z)

    @keeps_query_shape
    def cif(self, x: npt.ArrayLike, Z: Any, event: Any = None) -> npt.NDArray:
        """
        Cumulative incidence at times ``x`` and covariates ``Z``: the
        probability of having failed from cause ``event`` by ``x``, with
        the other causes competing. ``event=None`` gives the all-cause
        incidence :math:`1 - S(x \\mid Z)`, the sum of the causes'.

        It is a smooth function of time defined at every time, past the
        last observation too; ``inf`` gives the eventual probability of
        the cause (:meth:`probability_of_cause`). The integral
        :math:`\\int_0^x h_k S\\,du` is taken over the cause's own
        probability scale,

        .. math::
            \\mathrm{CIF}_k(x \\mid Z) = \\int_0^{F_k(x \\mid Z)}
            \\prod_{j \\neq k} S_j\\left(F_k^{-1}(p \\mid Z) \\mid Z
            \\right) dp,

        to a relative accuracy of about :math:`10^{-11}`, each (time, row)
        pair on its own (a vector call gives each pair its single-call
        value). A smooth integrand is taken by one fixed rule, which is
        checked against a second one with other nodes, and the rest by
        adaptive quadrature, the subintervals
        at the ends of the range on the log of the distance from the end,
        so that mass decades of :math:`p` from an end (where the other
        causes have ended) or a steep fall just inside one is not missed.
        Where another cause has nearly all its failures in a short time,
        the range is split on each side of that fall.
        The integrand is bounded by 1 and monotone, so the result is as
        accurate for a cause whose density is infinite at 0 (a Weibull
        shape below 1) or heavy-tailed as for any other.

        Parameters
        ----------
        x : array_like or float
            The times.
        Z : array_like or DataFrame
            The covariates: one row used at every time, one row per time,
            or several rows for one time.
        event : optional
            The cause; ``None`` for all causes combined.

        Returns
        -------
        numpy array or scalar
            The cumulative incidence of each (time, row) pair; ``nan``
            where the time or a covariate is missing.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.cif([5, 10, 50], [1], "a").round(4)
        array([0.3739, 0.6916, 0.7578])
        >>> model.cif(10, [[0], [1]], "a").round(4)
        array([0.4274, 0.6916])
        """
        if event is None:
            return np.asarray(self.ff(x, Z))
        self._check_event(event)
        t, rows = self._pairs(x, Z)
        # (row by row in memory, as one pair's row is: a row's product with
        # the coefficients can round differently where its values lie apart)
        rows = np.array(rows, dtype=float, order="C")
        own = self.models[event]
        others = [self.models[k] for k in self.causes if k != event]
        # F_k for each (time, row) pair on its own, as a call with that
        # pair alone gives it (a row's value can differ in its last bit
        # when computed with others)
        with np.errstate(all="ignore"), ignoring_warnings():
            top = np.array(
                [
                    float(np.asarray(own.ff(t[i : i + 1], rows[i : i + 1]))[0])
                    for i in range(len(t))
                ]
            )
        missing = np.isnan(t) | np.isnan(rows).any(axis=1) | np.isnan(top)
        top = np.clip(np.where(missing, 0.0, top), 0.0, 1.0)
        out = np.where(missing, np.nan, 0.0)
        todo = (top > 0) & ~missing
        if todo.any():
            # Each (time, row) pair integrated on its own, as a call with
            # that pair alone: a vector call gives each the same value, bit
            # for bit. The pairs of one row share the integrand's
            # evaluations (the row's linear predictor computed once, as for
            # the pair alone); rows are not evaluated together.
            groups: dict[bytes, list[int]] = {}
            for i in np.flatnonzero(todo):
                groups.setdefault(rows[i].tobytes(), []).append(int(i))
            failed = np.zeros(len(t), dtype=bool)
            for members in groups.values():
                out[members], failed[members] = _incidence_at(
                    own, others, top[members], rows[members[0]]
                )
            # one warning for the call, over every row (principle 22)
            warn_unsettled_incidence(failed[todo], t[todo])
        return out

    def probability_of_cause(self, Z: Any, event: Any) -> Any:
        """
        The eventual probability that a unit with covariates ``Z`` fails
        from ``event``, :math:`\\mathrm{CIF}_k(\\infty \\mid Z)`: one
        value per row of ``Z`` (a scalar for one row). Over the causes
        they sum to one.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.probability_of_cause([[0], [1]], "a").round(4)
        array([0.6372, 0.7578])
        """
        self._check_event(event)
        return self.cif(np.inf, Z, event)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """
        Quantile of the time to the first failure of any cause at
        covariates ``Z``: the time by which a fraction ``p`` of such
        units has failed (``p = 0.1`` the B10 life), the inverse of the
        all-cause :meth:`ff`. ``Z`` is paired with ``p`` as with the
        times of the other functions.

        Each quantile is found by root finding on the all-cause
        cumulative hazard, between two brackets from the causes' own
        quantiles: the unit fails no later than its earliest cause's
        ``p`` quantile, and no earlier than the earliest of the causes'
        ``1 - (1 - p)^(1/K)`` quantiles (``K`` causes). A probability
        outside [0, 1] gives ``nan``, with one warning.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.qf([0.1, 0.5], [1]).round(4)
        array([1.4205, 4.6339])
        """
        probs, rows = self._pairs(p, Z)
        outside = warn_outside_unit_interval(probs)
        missing = outside | np.isnan(probs) | np.isnan(rows).any(axis=1)
        out = np.full(probs.shape, np.nan)
        models = [self.models[k] for k in self.causes]
        ok = np.flatnonzero(~missing)
        if not ok.size:
            return out
        with np.errstate(all="ignore"), ignoring_warnings():
            share = -np.expm1(np.log1p(-probs[ok]) / len(models))
            hi = np.min(
                [np.ravel(m.qf(probs[ok], rows[ok])) for m in models], axis=0
            )
            lo = np.min(
                [np.ravel(m.qf(share, rows[ok])) for m in models], axis=0
            )
        for i, a, b in zip(ok, lo, hi):
            out[i] = self._quantile(probs[i], rows[i : i + 1], a, b)
        return out

    def _quantile(
        self, p: float, row: npt.NDArray, lo: float, hi: float
    ) -> float:
        """The all-cause ``p`` quantile at one covariate ``row``, between
        the brackets ``lo <= hi``.

        ``hi`` is infinite where every cause levels off above ``1 - p``,
        but the causes together can still reach ``p``: then a finite
        upper bracket is searched for, and the answer is infinite only
        when the all-cause survival levels off at ``1 - p`` or above."""
        if p >= 1.0 or not hi > -np.inf:
            # (-inf at p = 0 of a baseline on the whole line, or nan where
            # a cause has no quantile: neither is a search away)
            return float(hi)
        target = -np.log1p(-p)

        def resid(t: float) -> float:
            with np.errstate(all="ignore"):
                return float(np.ravel(self.Hf(t, row))[0]) - target

        if not np.isfinite(hi):
            hi = self._finite_upper_bracket(resid, lo)
            if not np.isfinite(hi):
                return float(hi)
            if not (np.isfinite(lo) and lo < hi):
                lo = 0.0
        if not (np.isfinite(lo) and hi > lo):
            return float(hi)

        f_lo, f_hi = resid(lo), resid(hi)
        if not (f_lo < 0.0 < f_hi):
            # (a bracket that is the answer to rounding)
            return float(lo if abs(f_lo) <= abs(f_hi) else hi)
        return float(brentq(resid, lo, hi, xtol=1e-300, rtol=1e-13))

    @staticmethod
    def _finite_upper_bracket(
        resid: Callable[[float], float], lo: float
    ) -> float:
        """A time where the all-cause cumulative hazard has passed the
        target (``resid > 0``), doubling from ``lo`` (or 1); ``inf`` when
        it does not pass it at infinity."""
        with np.errstate(all="ignore"):
            if not resid(np.inf) > 0.0:
                return np.inf
        t = lo if np.isfinite(lo) and lo > 0.0 else 1.0
        while np.isfinite(t):
            if resid(t) > 0.0:
                return t
            t *= 2.0
        return np.inf

    def mean(self, Z: Any) -> Any:
        """
        Mean time to the first failure of any cause at covariates ``Z``
        (the MTTF of a unit there): one value per row of ``Z``, a scalar
        for one row. It is the area under the all-cause survival, taken
        on either side of the median: ``median + integral of sf above it
        - integral of ff below it``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.mean([[0], [1]]).round(4)
        array([7.4784, 5.0858])
        """
        from surpyval.univariate.regression.tvc_path import integrate_life

        rows = self._rows(Z)
        lower = min(
            float(self.models[k].distribution.support[0]) for k in self.causes
        )
        out = np.full(rows.shape[0], np.nan)
        for i in range(rows.shape[0]):
            row = rows[i : i + 1]
            if np.isnan(row).any():
                continue
            with np.errstate(all="ignore"), ignoring_warnings():
                median = float(np.ravel(self.qf(0.5, row))[0])
                if not np.isfinite(median):
                    # Half never fail, or the survival has no value at late
                    # times (an additive hazard that has turned negative)
                    late = float(np.ravel(self.sf(np.inf, row))[0])
                    out[i] = np.nan if np.isnan(late) else median
                    continue
                above = integrate_life(
                    lambda t: self.sf(t, row),
                    median,
                    lambda t: self.Hf(t, row),
                )
                if np.isfinite(lower):
                    below = quad(
                        lambda t: float(np.ravel(self.ff(t, row))[0]),
                        lower,
                        median,
                        epsabs=0.0,
                        epsrel=1e-10,
                        limit=500,
                    )[0]
                else:
                    # (what is below the median, seen from it)
                    below = integrate_life(
                        lambda u: self.ff(median - u, row),
                        0.0,
                        lambda u: -np.log(self.ff(median - u, row)),
                    )
            out[i] = median + above - below
        single = np.ndim(Z) <= 1 and rows.shape[0] == 1
        return out[0] if single else out

    def random(
        self, size: int, Z: Any, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` units at each covariate row of ``Z``: a latent time
        is drawn from each cause's model at the row, and the unit fails
        at the earliest, from that cause (the latent failure time
        picture, with independent causes).

        Parameters
        ----------
        size : int
            The number of units drawn at each row.
        Z : array_like or DataFrame
            The covariate row(s) to draw at.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the draw. ``None`` (the default) draws from
            numpy's global generator, so ``np.random.seed`` reproduces
            it; an int or a ``Generator`` gives a stream of its own.

        Returns
        -------
        draws : numpy structured array
            Fields ``x`` (the time) and ``e`` (the cause), the ``size``
            draws of each row, row by row.
        Z : numpy array
            The covariate row of each draw.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> draws, rows = model.random(3, [[0], [1]], random_state=1)
        >>> draws["x"].round(3)
        array([ 4.359,  2.32 , 11.926,  1.448,  5.984,  6.281])
        >>> list(draws["e"])
        ['b', 'a', 'b', 'a', 'b', 'a']
        >>> rows.ravel()
        array([0., 0., 0., 1., 1., 1.])
        """
        rng = as_generator(random_state)
        rows = self._rows(Z)
        latent, drawn_at = [], rows
        for k in self.causes:
            times, drawn_at = self.models[k].random(
                size, rows, random_state=rng
            )
            latent.append(np.ravel(times))
        out = first_failures(np.column_stack(latent), self.causes)
        return out, np.asarray(drawn_at, dtype=float)

    # -- parameters and their uncertainty ---------------------------------

    @property
    def params(self) -> npt.NDArray:
        """Every cause's fitted parameters, cause by cause in the order
        of ``causes``, named by ``parameter_names``."""
        return np.concatenate(
            [
                np.ravel(np.asarray(self.models[k].params, dtype=float))
                for k in self.causes
            ]
        )

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: ``"<cause>: <name>"``,
        the cause and its model's own parameter name (a baseline
        parameter, or a covariate's coefficient).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.parameter_names
        ['a: alpha', 'a: beta', 'a: coef_0', 'b: alpha', 'b: beta', 'b: coef_0']
        """  # noqa: E501
        return [
            f"{k}: {name}"
            for k in self.causes
            for name in self.models[k].parameter_names
        ]

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows and columns of :meth:`covariance`:
        ``"<cause>: <name>"`` over each cause's own
        ``covariance_names``."""
        return [
            f"{k}: {name}"
            for k in self.causes
            for name in self.models[k].covariance_names
        ]

    def _declared_bounds(self) -> list:
        """Each cause's own ranges, in the order of
        :attr:`covariance_names`."""
        return [
            b for k in self.causes for b in self.models[k].parameter_bounds
        ]

    def _estimates(self) -> npt.NDArray:
        """The fitted values in the order of ``covariance_names``."""
        return np.concatenate(
            [
                np.ravel(np.asarray(self.models[k]._estimates(), float))
                for k in self.causes
            ]
        )

    @value_method
    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of the parameter estimates, named by
        ``covariance_names``: block-diagonal, each block one cause's own
        ``models[cause].covariance()``. The blocks between causes are
        zero, exactly: the likelihood factorises over the causes, so
        their estimates are asymptotically independent. With left- or
        interval-censored rows it does not: the causes are fitted jointly
        (see :meth:`fit`), and the covariance is the inverse of the joint
        Hessian, with the terms between causes; each cause's own
        ``covariance()`` is then its block of it.
        """
        if self._joint is not None:
            cov = self._joint["covariance"]
            if cov is None:
                raise no_covariance_error(
                    "the joint fit's Hessian was not positive definite at "
                    "its optimum"
                )
            return np.array(cov, dtype=float)
        return block_diagonal(
            [self.models[k].covariance() for k in self.causes]
        )

    @value_method
    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The standard errors of the estimates, the square roots of the
        diagonal of :meth:`covariance`."""
        return standard_errors_of(self.covariance())

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The parameter table of every cause, stacked: each cause's own
        regression ``summary`` (its baseline parameters and its
        coefficients, with standard errors, a two-sided ``1 - alpha_ci``
        Wald interval, ``z`` and ``p``; ``exp(coef)`` where the
        coefficient is a log ratio), under the cause as the first level
        of the index.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.summary()[["coef", "se(coef)"]].round(3)
                                     coef  se(coef)
        cause part         name
        a     baseline     alpha   11.107     0.781
                           beta     1.903     0.117
              coefficients coef_0   0.933     0.178
        b     baseline     alpha   18.672     3.196
                           beta     1.145     0.127
              coefficients coef_0   0.040     0.266
        """
        import pandas as pd

        check_alpha_ci(alpha_ci)
        return pd.concat(
            {k: self.models[k].summary(alpha_ci) for k in self.causes},
            names=["cause"],
        )

    def with_params(
        self, params: npt.ArrayLike
    ) -> ParametricCompetingRisksRegression:
        """
        The same model at other parameter values: ``params`` in the
        order of ``covariance_names`` (every cause's, cause by cause),
        each cause rebuilt by its own model's ``with_params``. The data,
        covariance and likelihood are not carried over: the result
        predicts, and has no uncertainty.
        """
        values = np.ravel(np.asarray(params, dtype=float))
        sizes = [len(self.models[k].covariance_names) for k in self.causes]
        if values.size != sum(sizes):
            raise ValueError(
                "params must have {} values, one for each of {}; got "
                "{}.".format(sum(sizes), self.covariance_names, values.size)
            )
        out = copy.copy(self)
        # (no data: no rows to resample, and no refits of them)
        out._fit_rows = None
        out._joint = out._joint_likelihood = None
        out.__dict__.pop("_boot_refits", None)
        out.models = {}
        start = 0
        for k, size in zip(self.causes, sizes):
            out.models[k] = self.models[k].with_params(
                values[start : start + size]
            )
            start += size
        return out

    # -- confidence bounds --------------------------------------------------

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """Which Wald bounds of a fit with no finite maximum do not depend
        on what ran off (``utils.wald_maximum``): as the causes' own models
        say, the one cause's for a net function and every cause's for the
        others, which are functions of them all."""
        event, on = given.get("event"), given.get("on", "cif")
        if event is not None and on != "cif" and event in self.models:
            return stays_in_every_part([self.models[event]], name, given)
        parts = [self.models[k] for k in self.causes]
        return stays_in_every_part(parts, name, given)

    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Pointwise confidence bounds at times ``x`` and covariates ``Z``
        on the cumulative incidence of cause ``event`` (``on="cif"``, the
        default), or on the survival, failure probability or cumulative
        hazard (``on="sf"``, ``"ff"``, ``"Hf"``) of all causes
        (``event=None``) or of one cause's net ones.

        The Wald bounds carry the uncertainty of every cause's parameters
        (:meth:`covariance`) to the function by the delta method, on a
        scale that keeps them in range:

        - the all-cause ``sf``, ``ff`` and ``Hf`` share one bound, on the
          log of the all-cause cumulative hazard. The causes' estimates
          are independent, so :math:`\mathrm{Var}\,H = \sum_k
          \mathrm{Var}\,H_k`, each from its cause's gradient (after a
          joint fit they are not, and the gradient is over every cause's
          parameters with the joint covariance);
        - the cumulative incidence on the logit scale. It depends on
          every cause's parameters through an integral, so its gradient
          is taken by central differences on ``covariance_names`` (each
          step :math:`10^{-5}` of the parameter's value or standard
          error, whichever is larger);
        - one cause's net ``sf``, ``ff`` and ``Hf`` (``event=k``) are
          functions of that cause's parameters alone: the bound is the
          cause's own ``models[k].cb``, by every method (the likelihood
          factorises, so its profile over the model's likelihood is over
          its parameters alone). After a fit to left- or
          interval-censored rows the Wald bound is from the cause's block
          of the joint covariance, and the others profile or refit the
          joint likelihood.

        ``method="lr"`` is the profile-likelihood bound (Cox & Hinkley
        1974 §9.3; Meeker & Escobar 1998 §8.3): the values whose profile
        deviance over every cause's parameters is within the chi-squared
        critical value with one degree of freedom (``z ** 2`` for one
        side), over the product of the causes' regression likelihoods
        (Kalbfleisch & Prentice 2002 §8.2; the joint likelihood of a fit
        to left- or interval-censored rows), searched on the logit of the
        cumulative incidence and the log of the cumulative hazard. With
        one cause it is the cause's own bound.

        On the cumulative incidence each step of the search computes the
        incidence by quadrature (see :meth:`cif`), and a band takes from
        several hundred to a few thousand steps: about 5 to 20 seconds on
        one machine with two causes, against a fraction of a second for
        ``method="wald"``. It is much slower where a cause's quantile has
        no formula (a baseline such as the ``ExpoWeibull``, whose
        incidence takes a tenth of a second to a few seconds a step).
        Where every cause is additive on an Exponential baseline
        (``ExponentialAH``) the region is convex and the bound is found on
        its edge exactly, with a cause that never failed in a group too.

        ``method="bootstrap"`` is the percentile interval over ``n_boot``
        case-bootstrap refits (Efron & Tibshirani 1993 ch. 13; Davison &
        Hinkley 1997 §5.2): the rows resampled with replacement, each
        with its time, covariates, cause and entry, and every cause
        refitted. A resample with no failure of some cause has no finite
        maximum of that cause's likelihood, highest as its hazard runs to
        0: the refit is kept at that limit (its cumulative incidence 0)
        and counted in a warning.

        ``method="bca"`` is Efron's bias-corrected and accelerated (BCa)
        interval of the same refits (Efron 1987; Efron & Tibshirani 1993
        ch. 14): the bias correction from the share of refits below the
        estimate, the acceleration from the jackknife over the same units
        (every cause refitted with each unit left out, once per row of
        count ``n``, standing for its ``n`` units). A cause's net function
        is its own model's, as above.

        After a fit to left- or interval-censored rows a refit takes from
        a fraction of a second to a few seconds.

        These need the data, which ``from_dict`` does not restore; a
        model without them refuses, naming ``method="wald"``.

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like or DataFrame
            The covariates, paired with the times as for :meth:`cif`.
        event : optional
            The cause: required for ``on="cif"``; for the others ``None``
            is all causes.
        on : {"cif", "sf", "ff", "Hf", "R", "F"}, optional
            The function bounded (``"R"`` is ``"sf"``, ``"F"`` is
            ``"ff"``). Default ``"cif"``.
        alpha_ci : float, optional
            One minus the confidence level. Default 0.05.
        bound : {"two-sided", "upper", "lower"}, optional
            Default ``"two-sided"``.
        method : {"wald", "lr", "bootstrap", "bca"}, optional
            ``"wald"`` (the default), ``"lr"``, ``"bootstrap"`` or
            ``"bca"`` (above).
        n_boot, random_state
            For ``method="bootstrap"`` and ``"bca"``: the number of
            refits and their seed (the refits are kept on the model for
            each ``n_boot`` and integer seed, and reused).

        Returns
        -------
        numpy array
            The bounds, in the shape of the (time, row) pairs: with a
            last ``[lower, upper]`` axis for a two-sided bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.cb([5, 10], [1], "a").round(4)
        array([[0.3062, 0.4471],
               [0.6065, 0.7654]])
        >>> model.cb(10, [1], on="sf", bound="lower").round(4)
        np.float64(0.0475)
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, _CB_ON)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(self, "cb", method, _CB_METHODS)
        warn_past_tested(alpha_ci, method)
        if event is not None:
            self._check_event(event)
        by_joint = self._joint is not None and method != "wald"
        if on != "cif" and event is not None and not by_joint:
            # A net function: the cause's own model and its own bounds. (A
            # likelihood-ratio warning names what this model offers, not
            # the cause model's bound_check.)
            from surpyval._likelihood_ratio.check import bound_as_asked

            try:
                with bound_as_asked(instead="Use method='bootstrap'"):
                    out = self.models[event].cb(
                        x,
                        Z,
                        on=on,
                        alpha_ci=alpha_ci,
                        bound=bound,
                        method=method,
                        n_boot=n_boot,
                        random_state=random_state,
                    )
                return np.asarray(out, dtype=float)[()]
            except ValueError as err:
                raise ValueError(f"cause {event!r}: {err}") from err
        if on == "cif":
            validate_cif_event(event)
        if method == "lr":
            # (the cumulative incidence and the all-cause functions search
            # every cause's likelihood: refused where a cause's model
            # refuses it as a documented gap; a net function above is its
            # cause's own model's, which refuses for itself)
            method = self._bound_method("cb", method)
        stuck = False
        if method == "lr":
            from ._constant_hazards import (
                constant_hazards,
                stuck_on_the_boundary,
            )

            constant = constant_hazards(self)
            stuck = constant is None and stuck_on_the_boundary(self)
            # (a model without its likelihood refuses before any time)
            region = None if constant or stuck else self._lr_region()
        elif method in ("bootstrap", "bca"):
            check_rows(self, method)
        flat, restore = flatten_query(x)
        t, rows = self._pairs(flat, Z)
        if method != "wald" and t.size == 0:
            return restore(np.empty((0, 2) if bound == "two-sided" else (0,)))
        if stuck:
            width = (2,) if bound == "two-sided" else ()
            return restore(np.full((t.size, *width), np.nan))
        if method == "lr" and constant is not None:
            return restore(
                constant._bounds(t, rows, event, on, alpha_ci, bound)
            )
        if method == "lr":
            return restore(
                self._cb_lr(t, rows, event, on, alpha_ci, bound, region)
            )
        if method in ("bootstrap", "bca"):
            return restore(
                self._cb_bootstrap(
                    t,
                    rows,
                    event,
                    on,
                    alpha_ci,
                    bound,
                    n_boot,
                    random_state,
                    method,
                )
            )
        with np.errstate(all="ignore"):
            if on == "cif":
                out = self._cb_cif(t, rows, event, alpha_ci, bound)
            else:
                out = self._cb_all_cause(t, rows, on, alpha_ci, bound)
        return restore(out)

    def _bound_method(self, name: str, method: Any) -> str:
        """``method`` of the bound method ``name``, checked: the
        likelihood ratio is refused where a cause's model refuses it as a
        documented gap (``_causes_lr_gap``: an additive hazards model on a
        baseline outside ``LR_CHECKED_ADDITIVE``), with that model's
        reason. Only where every
        cause's model holds its data: otherwise ``_lr_region`` refuses for
        want of it, naming what runs."""
        models = getattr(self, "models", {})
        held = all(
            getattr(m, "data", None) is not None
            and not getattr(m, "_restored", False)
            for m in models.values()
        )
        gap = self._causes_lr_gap() if held else None
        if gap is None:
            return check_bound_method(self, name, method, _CB_METHODS)
        offered = tuple(m for m in _CB_METHODS if m != "lr")
        return check_bound_method(self, name, method, offered, lr=gap)

    def _causes_lr_gap(self) -> tuple[str, str] | None:
        """The documented likelihood-ratio gap of a cause's model
        (``lr_gaps``), as ``(why, use)``, or ``None`` where no cause's
        model has one."""
        from surpyval.univariate.regression._inference import lr_gaps

        return lr_gaps(
            (f"cause {k!r}", m) for k, m in getattr(self, "models", {}).items()
        )

    def _lr_region(self) -> Any:
        """The model's likelihood over every cause's parameters, in the
        order of ``covariance_names``: the sum of the causes' own
        regression likelihoods (each with the other causes' failures
        right censored; it factorises, Kalbfleisch & Prentice 2002
        §8.2), each as its own likelihood-ratio bounds search it
        (``lr_search``), with the parameters it holds held; or the joint
        likelihood of a fit to left- or interval-censored rows."""
        if self._joint is not None:
            if self._joint_likelihood is None:
                raise no_data_error(
                    "lr",
                    "a model restored with from_dict does not keep them",
                    self,
                )
            return joint.region(self._joint_likelihood)
        from surpyval.univariate.regression._likelihood_ratio import (
            lr_search,
        )

        parts = []
        # (each cause's own starting point: an aliased coefficient, nan in
        # _estimates, is held at the 0 its search holds it at)
        starts: list = []
        for k in self.causes:
            m = self.models[k]
            try:
                search = lr_search(m, reported=True)
            except ValueError as err:
                raise no_data_error(
                    "lr",
                    f"cause {k!r}'s model has none (it was built from "
                    "parameters or restored with from_dict)",
                    self,
                ) from err
            if list(search.names) != list(m.covariance_names):
                raise ValueError(
                    f"method='lr' is not available: cause {k!r}'s "
                    f"likelihood is in {search.names}, not its "
                    f"covariance_names {m.covariance_names}; use "
                    "method='wald'."
                )
            starts.append(np.asarray(search.params, dtype=float))
            parts.append(
                (
                    search.neg_ll,
                    len(search.names),
                    list(search._bounds),
                    sorted(search._held_idx),
                )
            )
        try:
            cov = self.covariance()
        except ValueError:
            cov = None
        return joint_region(
            list(self.covariance_names), np.concatenate(starts), parts, cov
        )

    def _refit(self, counts: npt.NDArray) -> Any:
        """The model fitted again to its rows with ``counts``; a cause
        with no failure in them is at its limit, a cumulative hazard of 0
        (:class:`Refit`)."""
        rows = self._fit_rows
        assert rows is not None
        x, Z, e, c, n, tl = rows["rows"]
        keep = counts > 0
        present = ordered_labels(e[keep & (c != 1)])
        missing = tuple(k for k in self.causes if k not in present)
        nameless = np.array([v is None for v in e], dtype=bool) & (c != 1)
        if missing and (nameless & keep).any():
            # A failure of unknown cause in a window depends on every
            # cause's hazard there, so a cause with no failure of its own
            # is not at its limit of 0: left out, and counted.
            raise NoFiniteMaximumError(
                f"the resample has no failure of cause(s) {list(missing)} "
                "but has failures of unknown cause"
            )
        if len(missing) == len(self.causes):
            return Refit(None, missing, "no finite maximum")
        init = rows["init"]
        if isinstance(init, dict):
            init = {k: v for k, v in init.items() if k in present}
        with estimates_only():
            fitted = type(self)._fit_arrays(
                x[keep],
                Z[keep],
                e[keep],
                c[keep],
                counts[keep].astype(float),
                None if tl is None else tl[keep],
                rows["model"],
                init,
            )
        return Refit(
            fitted,
            missing,
            "no finite maximum" if missing else fitted.maximum,
        )

    def _cb_lr(
        self,
        t: npt.NDArray,
        rows: npt.NDArray,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        region: Any,
    ) -> npt.NDArray:
        """The likelihood-ratio bound at each (time, row) pair on cause
        ``event``'s cumulative incidence, or on the all-cause
        (``event=None``) or, after a joint fit, a cause's net ``sf``,
        ``ff`` or ``Hf`` (:func:`lr_curve`): see :meth:`cb`."""
        if on == "cif":
            est = np.asarray(self.cif(t, rows, event), dtype=float)
            if len(self.causes) == 1:
                rest = (alpha_ci, bound, region)
                out = sure_by_ff(
                    est,
                    bound,
                    lambda k: self._cb_lr(t[k], rows[k], event, "cif", *rest),
                    lambda k: self._cb_lr(t[k], rows[k], None, "ff", *rest),
                )
                if out is not None:
                    return out

            def value_at(m: Any, j: int) -> float:
                F = m.cif(t[j : j + 1], rows[j : j + 1], event)
                return float(np.ravel(F)[0])

        else:
            est = np.asarray(self.Hf(t, rows, event), dtype=float)

            def value_at(m: Any, j: int) -> float:
                H = m.Hf(t[j : j + 1], rows[j : j + 1], event)
                return float(np.ravel(H)[0])

        likelihood = self._joint_likelihood
        return lr_curve(
            self if likelihood is None else joint.Searched(self, likelihood),
            region,
            on,
            est,
            value_at,
            alpha_ci,
            bound,
        )

    def _cb_bootstrap(
        self,
        t: npt.NDArray,
        rows: npt.NDArray,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """The percentile (or, ``method="bca"``, the BCa) bound at each
        (time, row) pair over the case-bootstrap refits of the model
        (:func:`refits`), each with a cause it has no failure of at its
        limit: see :meth:`cb`."""
        from surpyval._bootstrap import percentile_interval

        found = refits(self, n_boot, random_state)
        # A cause's model with the documented likelihood-ratio gap: these
        # bounds (on the cumulative incidence or all causes) read every
        # cause's model, so no bound that needs no refits is named, the
        # Wald bound no more than its refusal names it (#1929, #1949).
        gap = self._causes_lr_gap() is not None
        alternative = None if gap else "method='lr' or method='wald'"
        found.warn(
            advice="treat the bounds as rough"
            + ("" if alternative is None else f", or use {alternative}")
        )
        if on == "cif":
            est = self.cif(t, rows, event)
        else:
            est = getattr(self, on)(t, rows, event)

        def value(fit: Refit) -> Any:
            m = fit.model
            if on == "cif":
                return (
                    0.0
                    if event in fit.missing
                    else np.asarray(m.cif(t, rows, event), dtype=float)
                )
            H = (
                np.zeros(t.shape)
                if m is None or event in fit.missing
                else np.asarray(m.Hf(t, rows, event), dtype=float)
            )
            return {"sf": np.exp(-H), "ff": -np.expm1(-H), "Hf": H}[on]

        draws = np.empty((len(found.fits), t.size))
        with np.errstate(all="ignore"):
            for b, fit in enumerate(found.fits):
                draws[b] = value(fit)
        if method == "bca":
            return bca(
                self,
                draws,
                np.asarray(est, dtype=float),
                lambda fit: np.broadcast_to(value(fit), t.shape),
                alpha_ci,
                bound,
                alternative=alternative,
            )
        return np.asarray(
            percentile_interval(
                draws,
                alpha_ci,
                bound,
                np.asarray(est, dtype=float),
                alternative=alternative,
            )
        )

    def _cb_all_cause(
        self,
        t: npt.NDArray,
        rows: npt.NDArray,
        on: str,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The Wald bound on the all-cause ``sf``, ``ff`` or ``Hf``: one
        bound on ``log H``, ``Var H`` the sum of the causes' (over the
        joint covariance where the causes were fitted together)."""
        H = np.asarray(self.Hf(t, rows), dtype=float)
        if self._joint is not None:

            def H_all(values: npt.NDArray) -> npt.NDArray:
                with ignoring_warnings():
                    rebuilt = self.with_params(values)
                    return np.asarray(rebuilt.Hf(t, rows), dtype=float)

            var = delta_variance(H_all, *self._joint_estimates(), t.size)
            return wald_all_cause_bound(H, var, t, on, alpha_ci, bound)
        var = np.zeros(t.shape)
        for k in self.causes:
            model = self.models[k]
            cov = np.atleast_2d(np.asarray(model.covariance(), dtype=float))

            def H_of(values: npt.NDArray, model: Any = model) -> npt.NDArray:
                with ignoring_warnings():
                    rebuilt = model.with_params(values)
                    return np.asarray(rebuilt.Hf(t, rows), dtype=float)

            var = var + delta_variance(
                H_of, np.ravel(model._estimates()), cov, t.size
            )
        return wald_all_cause_bound(H, var, t, on, alpha_ci, bound)

    def _joint_estimates(self) -> tuple[npt.NDArray, npt.NDArray]:
        """The joint fit's parameters and covariance for its Wald bounds,
        a coefficient that was not estimated (aliased) at the 0 every
        prediction takes it as, with no variance."""
        return np.nan_to_num(self._estimates()), np.nan_to_num(
            self.covariance()
        )

    def _cb_cif(
        self,
        t: npt.NDArray,
        rows: npt.NDArray,
        event: Any,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The Wald bound on cause ``event``'s cumulative incidence, on
        the logit scale, from its numerical gradient."""
        F = np.asarray(self.cif(t, rows, event), dtype=float)
        cov = self.covariance()

        def cif_of(values: npt.NDArray) -> npt.NDArray:
            with ignoring_warnings():
                rebuilt = self.with_params(values)
                return np.asarray(rebuilt.cif(t, rows, event), dtype=float)

        values = self._estimates()
        if self._joint is not None:
            values, cov = self._joint_estimates()
        var = delta_variance(cif_of, values, cov, t.size)
        return wald_cif_bound(F, var, t, alpha_ci, bound)

    # -- goodness of fit (the likelihood factorises over causes) ----------

    @property
    def maximum(self) -> str:
        """What the causes' fits reached, one of ``MAXIMUM_STATES``
        (``surpyval.utils.no_maximum``): the worst of the causes' own
        ``maximum``, since the likelihood is maximised a cause at a
        time; with left- or interval-censored rows, what the joint fit
        reached, which every cause's model carries."""
        return combined_maximum(
            getattr(self.models[k], "maximum", "unknown") for k in self.causes
        )

    def neg_ll(self) -> float:
        """The negative log-likelihood of the whole model: the sum over
        the causes' fits, or the joint fit's where there are left- or
        interval-censored rows."""
        if self._joint is not None:
            return float(self._joint["neg_ll"])
        return super().neg_ll()

    @property
    def maximum_gap(self) -> "float | None":
        """The most the log-likelihood can be below its maximum, where
        that is proven of every cause's fit (:attr:`maximum`
        ``"verified"``), or of their fit together; otherwise ``None``."""
        if self._joint is not None:
            # (one gap, which every cause's model carries)
            return getattr(self._first(), "maximum_gap", None)
        return combined_gap(self._parts())

    @property
    def held_at(self) -> dict | None:
        """The causes whose fit an observation holds on the boundary of its
        support, each with the time of that observation (its own model's
        ``held_at``): additive hazards ones; ``None`` where none is."""
        return combined_held((k, self.models[k]) for k in self.causes)

    def _parts(self) -> list:
        return [self.models[k] for k in self.causes]

    def _ic_terms(self) -> tuple[int, float]:
        # The parameters estimated over every cause, and the failures of
        # every cause (in a window or not).
        if self._joint is not None:
            return int(self._joint["k"]), float(self._joint["n"])
        return summed_ic_terms([self.models[k] for k in self.causes])

    # -- construction -----------------------------------------------------

    @classmethod
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        e: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | float | None = None,
        model: Any = WeibullPH,
        init: Any = None,
    ) -> ParametricCompetingRisksRegression:
        """
        Fit a parametric regression model to each cause's cause-specific
        hazard.

        Parameters
        ----------
        x : array_like
            Failure or censoring times; for an interval-censored row, its
            ``[xl, xr]`` (a row of two values, as every SurPyval fit takes
            it).
        Z : array_like or DataFrame
            Covariate matrix, one row per observation. Rows with a
            missing (``NaN``) or infinite covariate are dropped, with a
            warning.
        e : array_like
            The cause of each failure: any hashable labels, kept in
            sorted order in ``causes``; ``None`` (or ``NaN``) for a
            right-censored observation.
        c : array_like, optional
            Censoring flags: 0 a failure at ``x``, 1 right censored, -1
            left censored (found failed from its cause at ``x``, at some
            time before, or since ``tl``), 2 interval censored (failed
            from its cause in ``(xl, xr]``). Derived from ``e`` and the
            times if not given (a missing cause is censored). A left- or
            interval-censored row may have no cause (a unit found failed,
            its cause not recorded). With any such row the causes are
            fitted jointly (see Notes).
        n : array_like, optional
            Counts of each row. Default 1.
        tl : array_like or float, optional
            Entry times (delayed entry, left truncation): a unit is
            observed only from ``tl``, having not failed before. The
            same entry time applies to every cause's fit, which is
            exact, as each cause's likelihood term is conditional on
            surviving that cause to ``tl``.
        model : regression fitter or dict, optional
            The parametric regression fitted to every cause (default
            ``WeibullPH``), or a ``{cause: fitter}`` dict to choose per
            cause: any parametric regression fitter, such as
            ``ExponentialPH``, ``WeibullAFT``, ``LogNormalAFT`` or
            ``LogLogisticPO``.
        init : array_like or dict, optional
            Starting values for the causes' fits, in the order of the
            fitter's parameters: one set used for every cause, or a
            ``{cause: init}`` dict.

        Returns
        -------
        ParametricCompetingRisksRegression
            The fitted model: ``causes``, and each cause's regression
            model in ``models[cause]``.

        Notes
        -----
        Each cause is fitted by its fitter's own ``fit`` with the
        failures of the other causes right-censored. That is the
        maximum-likelihood fit of the whole model, since the likelihood
        factorises over the causes; it does not assume that the causes
        are independent.

        Left and interval censoring do not factorise. A unit found failed
        from cause :math:`k` in :math:`(x_l, x_r]` contributes
        :math:`\\{\\mathrm{CIF}_k(x_r \\mid Z) - \\mathrm{CIF}_k(x_l \\mid
        Z)\\} / S(t_l \\mid Z)`, an integral of the all-cause survival (a
        left-censored row is the window from its entry ``tl``, or from the
        start), and one whose cause was not recorded the probability of a
        failure of any cause there, :math:`\\{S(x_l \\mid Z) - S(x_r \\mid
        Z)\\} / S(t_l \\mid Z)`, which assumes that whether a cause goes
        unrecorded does not depend on which cause it was. So with any such
        row the causes are fitted together, over every cause's parameters
        at once, by maximum likelihood; the integral is taken by
        Gauss-Legendre quadrature. The covariance is the inverse of the
        joint Hessian, with terms between causes, and each model in
        ``models`` carries its parameters and its block of it, but not the
        data: use this model's ``neg_ll``, ``aic``, and
        likelihood-ratio and bootstrap bounds (``cb(x, Z, event=k,
        on="sf", method="lr")``), not the cause's. This is built for the
        proportional hazards, accelerated failure time, proportional odds
        and accelerated life regressions on a continuous distribution;
        another regression (an additive hazard, a spline baseline) is
        refused with such rows.

        Data proven to have no best fit are refused
        (``NoFiniteMaximumError``, a ``ValueError``), naming the cause: a
        covariate that separates its failures from all the other units,
        say.

        Examples
        --------
        Two causes: the covariate shortens the time to cause ``a`` and
        leaves cause ``b`` alone.

        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit(x, Z, e)
        >>> model.causes
        ['a', 'b']
        >>> model.models["a"].params.round(3)
        array([11.107,  1.903,  0.933])
        >>> model.cif(10, [[0], [1]], "a").round(4)
        array([0.4274, 0.6916])

        A different model for each cause:

        >>> from surpyval import ExponentialPH, WeibullAFT
        >>> mixed = ParametricCompetingRisksRegression.fit(
        ...     x, Z, e, model={"a": WeibullAFT, "b": ExponentialPH}
        ... )
        >>> mixed.cif(10, [[0], [1]], "a").round(4)
        array([0.4212, 0.6892])

        The same failures found at inspections every 4 time units, each
        known only to be in the window ``[xl, xr]`` since the last one:

        >>> hi = 4 * np.ceil(x / 4)
        >>> found = ParametricCompetingRisksRegression.fit(
        ...     np.column_stack([hi - 4, hi]), Z, e, c=np.full(200, 2)
        ... )
        >>> found.models["a"].params.round(2)
        array([11.09,  1.89,  0.96])
        >>> found.cif(10, [[0], [1]], "a").round(3)
        array([0.436, 0.7  ])
        """
        tl = _entry_or_none(tl)
        found = _window_flags(x, e, c, n, tl)
        if found is None:
            x, Z, e, c, n, _, tl = _validated(x, Z, e, c, n, None, tl)
        else:
            x, Z, e, c, n, tl = _validated_windows(
                found[0], Z, e, found[1], n, tl
            )
        out = cls._fit_arrays(x, Z, e, c, n, tl, model, init)
        # The rows, for the bootstrap's resamples (not saved by to_dict).
        out._fit_rows = {
            "rows": (x, Z, e, c, n, tl),
            "n": n,
            "model": model,
            "init": init,
        }
        return out

    @classmethod
    def _fit_arrays(
        cls,
        x: npt.NDArray,
        Z: npt.NDArray,
        e: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray | None,
        model: Any,
        init: Any,
    ) -> ParametricCompetingRisksRegression:
        """The fit of :meth:`fit` to checked rows: each cause's model in
        turn, or jointly with left- or interval-censored rows."""
        if ((c == -1) | (c == 2)).any():
            return cls._fit_joint(x, Z, e, c, n, tl, model, init)
        if x.ndim == 2:
            # (a resample that drew none of the windows)
            x = x[:, 0]
        causes = ordered_labels(e)
        if not causes:
            raise ValueError("No observed events: every row is censored.")
        fitters = _cause_fitters(model, causes)
        inits = _cause_inits(init, causes)
        models = {}
        found: list = []
        for k in causes:
            # Cause k is observed where it occurred; a failure from any
            # other cause, like a censoring, is right-censored for it.
            c_k = np.where(label_mask(e, k) & (c == 0), 0, 1)
            extra = {} if tl is None else {"tl": tl}
            with collect_aliased() as aliased, refused_in(f"cause {k!r}"):
                models[k] = fitters[k].fit(
                    x, Z, c=c_k, n=n, init=inits[k], **extra
                )
            found += aliased
        warn_collected(found, "in the fit of each cause")
        out = cls()
        out.causes = causes
        out.models = models
        return out

    @classmethod
    def _fit_joint(
        cls,
        x: npt.NDArray,
        Z: npt.NDArray,
        e: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray | None,
        model: Any,
        init: Any,
    ) -> ParametricCompetingRisksRegression:
        """The fit of data with left- or interval-censored rows: every
        cause's parameters at once (see the Notes of :meth:`fit`)."""
        causes = ordered_labels(e)
        check_some_cause(causes, c)
        fitters = _cause_fitters(model, causes)
        inits = _cause_inits(init, causes)
        with collect_aliased() as aliased:
            begun, doubts = joint.starts(
                causes, fitters, inits, x, Z, e, c, n, tl
            )
        warn_collected(aliased, "in the fit of each cause")
        power = constant_power_of(
            [cause.model.distribution for cause in begun]
        )
        rows = None
        if power is not None:
            rows = constant_rate_rows(causes, x, c, n, e, tl, power)
            refuse_constant_rates(rows, begun, Z)
        found = searched(
            lambda: joint.fit(begun, x, Z, e, c, n, tl),
            lambda fit: combined_maximum(
                m.maximum for m in fit.models.values()
            ),
            doubts,
            "ParametricCompetingRisksRegression.fit",
            ADVICE,
        )
        if rows is not None:
            cls._prove(found, rows, Z)
        out = cls()
        out.causes = causes
        out.models = found.models
        out._joint = {
            "covariance": found.covariance,
            "neg_ll": found.neg_ll,
            "k": found.k,
            "n": found.n_ic,
        }
        out._joint_likelihood = found.data
        return out

    @staticmethod
    def _prove(found: Any, rows: Any, Z: npt.NDArray) -> None:
        """Give each cause's model of the joint fit ``found`` the
        ``maximum_gap`` of the whole, where the fit is proven to be the
        maximum: causes that all have a constant hazard
        (``_constant_rates``), of the data ``rows``."""
        if any(m.maximum != reached(True) for m in found.models.values()):
            return
        data = found.data
        gap = constant_rate_regression_gap(
            rows, data.causes, data.split(data.estimate), Z, found.neg_ll
        )
        if gap is not None:
            for model in found.models.values():
                model.maximum = reached(True, proven=True)
                model.maximum_gap = gap
                # (proven of these parameters, not of those it started from)
                model._keep_proven(anew=True)

    @classmethod
    @takes_unit
    @accepts_surpyval_data
    def fit_bayes(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        e: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | float | None = None,
        model: Any = WeibullPH,
        *,
        priors: Any = None,
        method: str = "auto",
        importance: bool = False,
    ) -> Any:
        """
        Fit each cause's regression by Bayes' rule: priors on its
        coefficients and baseline parameters times the cause-specific
        likelihood :meth:`fit` maximises.

        The likelihood factorises over the causes, so with priors stated
        a cause at a time each cause has its own posterior, computed
        exactly as its fitter's ``fit_bayes`` computes it with the other
        causes' failures right censored (the Laplace engine, checked
        against the exact posterior; see ``WeibullPH.fit_bayes``).
        Nothing else is fitted: the result combines the causes' fits,
        for one covariate row at a time.

        Left- and interval-censored rows are refused: they tie the causes
        together, so the posteriors are not a cause at a time.

        Parameters
        ----------
        x, Z, e, c, n, tl, model
            The data and the regressions, as for :meth:`fit`, with exact
            and right-censored rows only.
        priors : optional
            One set of priors for every cause (as the fitter's
            ``fit_bayes`` takes them: ``{"coef_0": ..., "beta": ...}``),
            or a set a cause, ``{cause: {...}}`` (a cause left out has
            the fitter's defaults: a coefficient ``Normal(0, 2.5 / sd)``,
            any other parameter flat on its unconstrained scale).
        method, importance
            As for the fitter's ``fit_bayes``.

        Returns
        -------
        surpyval.univariate.competing_risks.regression.bayes.BayesianCompetingRisksRegression
            ``models`` (each cause's
            :class:`~surpyval.bayes.BayesianRegression`); ``at(Z)``, the
            life of a unit with the covariate row ``Z``, with the
            predictive ``sf``, ``ff``, ``cif``, ``qf`` and the credible
            intervals ``cri`` and ``quantile_cri``; and the same
            functions taking ``Z`` on the model itself.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.weibull(2.0, 200) * 10 * np.exp(-0.4 * Z[:, 0])
        >>> t_b = rng.exponential(20, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = ParametricCompetingRisksRegression.fit_bayes(x, Z, e)
        >>> unit = model.at([1.0])     # a unit with Z = 1
        >>> lo, hi = unit.cri(10.0, "a")
        >>> bool(lo < unit.cif(10.0, "a") < hi)
        True
        """
        from surpyval.univariate.competing_risks.regression import bayes

        if _window_flags(x, e, c, n, _entry_or_none(tl)) is not None:
            raise ValueError(
                "fit_bayes does not take left- or interval-censored rows "
                "(c = -1 or 2): it fits each cause's posterior on its own, "
                "and such rows tie the causes together. Use "
                "ParametricCompetingRisksRegression.fit, which fits the "
                "causes jointly by maximum likelihood, with Wald, "
                "likelihood-ratio and bootstrap bounds; or, without "
                "covariates, ParametricCompetingRisks.fit_bayes, which "
                "takes them."
            )
        return bayes.fit(
            cls,
            x,
            Z,
            e,
            c,
            n,
            tl,
            model,
            priors=priors,
            method=method,
            importance=importance,
        )

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str | None,
        e_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        formula: str | None = None,
        model: Any = WeibullPH,
        init: Any = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
    ) -> ParametricCompetingRisksRegression:
        """
        Fit the model from the columns of a :class:`pandas.DataFrame`.

        Parameters
        ----------
        df : pandas.DataFrame
            The data.
        x_col : str
            Column of failure or censoring times; ``None`` where the times
            are given as windows, by ``xl_col`` and ``xr_col``.
        e_col : str
            Column of the causes; a blank (``None`` / ``NaN``) cell for a
            censored row.
        Z_cols : str or list of str, optional
            The covariate column(s). Mutually exclusive with ``formula``.
        c_col, n_col, tl_col : str, optional
            Columns of the censoring flags, counts and entry times, as
            ``c``, ``n`` and ``tl`` of :meth:`fit`.
        formula : str, optional
            A ``formulaic`` formula of the covariates, e.g. ``"age +
            C(site)"``, as the single-event regressions take it.
            Mutually exclusive with ``Z_cols``.
        model, init
            As for :meth:`fit`.
        xl_col, xr_col : str, optional
            In place of ``x_col``: the columns of each row's lower and
            upper time, ``[xl, xr]`` in :meth:`fit` (equal for a failure
            or censoring at one time; a blank lower end is a row left
            censored at the upper one, a blank upper end one right
            censored at the lower one). Given with ``x_col``, each row is
            an exact time in ``x_col`` (``xl_col`` and ``xr_col`` blank)
            or a window in these (``x_col`` blank); a row giving both is
            left out, with a warning.

        Returns
        -------
        ParametricCompetingRisksRegression
            The fitted model. Its functions take a DataFrame of the raw
            covariate columns (the ``formula`` is applied to it) or a
            covariate array in the fitted column order.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import ParametricCompetingRisksRegression
        >>> rng = np.random.default_rng(1)
        >>> g = rng.choice(["a", "b", "c"], 300)
        >>> scale = 10 * np.exp(-np.select([g == "b", g == "c"], [0.5, -0.3]))
        >>> t_1 = rng.weibull(1.5, 300) * scale
        >>> t_2 = rng.exponential(20, 300)
        >>> df = pd.DataFrame({
        ...     "time": np.minimum(t_1, t_2).round(3),
        ...     "cause": np.where(t_1 < t_2, "wear", "shock"),
        ...     "g": g,
        ... })
        >>> model = ParametricCompetingRisksRegression.fit_from_df(
        ...     df, "time", "cause", formula="g"
        ... )
        >>> model.feature_names
        ['g[T.b]', 'g[T.c]']
        >>> new = pd.DataFrame({"g": ["a", "b", "c"]})
        >>> model.cif(np.full(3, 5.0), new, "wear").round(4)
        array([0.2844, 0.5163, 0.1903])
        """
        arguments = dict(locals())
        for name in ("xl_col", "xr_col"):
            del arguments[name]
        if xl_col is not None or xr_col is not None:
            df = require_frame(df)
            check_columns(df, x_col=x_col, xl_col=xl_col, xr_col=xr_col)
            df, x_col, xl_col, xr_col = exact_or_range_frame(
                df, x_col, xl_col, xr_col, c_col, blank_is_infinite=True
            )
            if xl_col is None or xr_col is None:
                raise ValueError(
                    "Give the times as x_col, or as both xl_col and xr_col "
                    "(with x_col=None)."
                )
            arguments.update(df=df, x_col=[xl_col, xr_col])
        elif x_col is None:
            raise ValueError(
                "Give the times: x_col, or xl_col and xr_col for windows."
            )
        return fit_from_columns(
            cls,
            arguments,
            read={"e_col": cause_column, "x_col": _times_column},
            design=True,
            drop_missing=True,
        )

    @classmethod
    @takes_unit
    def fit_bayes_from_df(
        cls,
        df: Any,
        x_col: str,
        e_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        formula: str | None = None,
        *,
        model: Any = WeibullPH,
        priors: Any = None,
        method: str = "auto",
        importance: bool = False,
    ) -> Any:
        """
        :meth:`fit_bayes` on the columns of a :class:`pandas.DataFrame`,
        named as :meth:`fit_from_df` names them (``Z_cols`` or
        ``formula`` for the covariates; a row with a missing covariate
        is left out, with a warning). ``model``, ``priors``, ``method``
        and ``importance`` are :meth:`fit_bayes`'s, passed to it
        unchanged; a coefficient is named in ``priors`` by its column
        (``{"load": ...}``), as :meth:`fit_from_df` names it.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisksRegression,
        ... )
        >>> rng = np.random.default_rng(3)
        >>> df = pd.DataFrame({
        ...     "hours": rng.weibull(1.5, 40) * 10,
        ...     "cause": rng.choice(["a", "b"], 40).astype(object),
        ...     "load": rng.normal(size=40),
        ... })
        >>> model = ParametricCompetingRisksRegression.fit_bayes_from_df(
        ...     df, "hours", "cause", Z_cols=["load"])
        >>> model.causes
        ['a', 'b']
        >>> model.models["a"].parameter_names
        ['alpha', 'beta', 'load']
        """
        return fit_from_columns(
            cls,
            locals(),
            "fit_bayes",
            read={"e_col": cause_column},
            design=True,
            drop_missing=True,
        )


def _quantile_at(own: Any, at: npt.NDArray) -> Any:
    """``own.qf(p, at)`` of a cause at the one covariate row ``at``, for
    many probabilities a call, each the value it has asked alone, bit for
    bit, where the cause shares its evaluations
    (:func:`~.._assembly.shares_evaluations`).

    ``qf`` pairs the row with every probability and multiplies them all by
    the coefficients, and a row's product with others beside it can differ
    in its last bit. So the product is taken once, of the row alone, and
    given to the same closed form as a covariate with a coefficient of 1.
    An accelerated life cause at one row is its distribution with the life
    there as a parameter, so its quantile is the distribution's own, which
    ``qf`` finds by inversion instead (to a relative 1e-12, #1956). What
    these leave (a time past the floats) is asked of ``qf``, one
    probability a call."""

    def qf(p: npt.NDArray) -> npt.NDArray:
        with ignoring_warnings():
            return own.qf(p, at)

    one_a_call = integrand_function(None, qf)
    if not shares_evaluations(own):
        return one_a_call
    k = int(own.k_dist)
    params = np.asarray(own._eval_params(), dtype=float)
    row = np.asarray(own._centred(own._prepare_Z(at)), dtype=float)
    lower, upper = (float(v) for v in own.distribution.support)
    times: Any
    if own.kind == ACCELERATED_LIFE:
        by_row = own.model._dist_params_by_row(
            own.model._stress_matrix(row), tuple(params)
        )
        at_row = tuple(float(v) for v in by_row)

        def times(p: npt.NDArray, H: npt.NDArray) -> npt.NDArray:
            t = np.asarray(own.distribution.qf(p, *at_row), dtype=float)
            return np.where(np.isfinite(t), t, np.nan)

    else:
        eta = float((row.reshape(1, -1) @ params[k:])[0])
        params = np.append(params[:k], 1.0)

        def times(p: npt.NDArray, H: npt.NDArray) -> npt.NDArray:
            rows = np.full((p.size, 1), eta)
            t = closed_form_times(own.model, params, rows, H)
            # (None only where the evaluations are not shared)
            return np.full(p.shape, np.nan) if t is None else t

    def quantile(p: npt.NDArray) -> npt.NDArray:
        p = np.asarray(p, dtype=float).ravel()
        with np.errstate(all="ignore"):
            H = -np.log1p(-p)
            t = times(p, H)
        t = np.where(H == 0, lower, np.where(H == np.inf, upper, t))
        left = np.flatnonzero(np.isnan(t))
        if left.size:
            t[left] = one_a_call(p[left])
        return t

    return quantile


def _survival_at(own: Any, at: npt.NDArray) -> Any:
    """``own.sf(t, at)`` of a cause at the one covariate row ``at``, for
    many times a call, each the value it has asked alone, bit for bit.

    Where the cause shares its evaluations this is what ``sf`` computes
    (the family's survival at the row, 1 below the support) with the row
    and the parameters read once, not at every call of the integrand,
    which ``sf`` spends about half its time on (#1956)."""

    def sf(t: npt.NDArray) -> npt.NDArray:
        with ignoring_warnings():
            return own.sf(t, at)

    one_a_call = integrand_function(None, sf)
    if not shares_evaluations(own):
        return one_a_call
    params = tuple(own._eval_params())
    row = own._centred(own._prepare_Z(at))
    if own.kind == ADDITIVE_HAZARD:
        # (an Exponential's: lambda + beta'Z the one hazard at every time)
        rate = float(np.ravel(own.model.hf(np.ones(1), row, *params))[0])
        if not rate > 0:
            return one_a_call
    lower = float(own.distribution.support[0])
    inside = lower + 1.0 if np.isfinite(lower) else 0.0

    def survival(t: npt.NDArray) -> npt.NDArray:
        t = np.asarray(t, dtype=float)
        below = t < lower
        any_below = below.any()
        if any_below:
            t = np.where(below, inside, t)
        out = own.model.sf(t, row, *params)
        return np.where(below, 1.0, out) if any_below else out

    return survival


def _from_start(own: Any, at: npt.NDArray) -> Early:
    """The cause ``own`` at the one covariate row ``at``, for its failures
    next to an age of 0 (:class:`~.._early_ages.EarlyAges`)."""
    ratio, power = 1.0, 1.0
    dist = own.distribution
    params = np.asarray(own._eval_params(), dtype=float)[: int(own.k_dist)]
    if own.kind == PROPORTIONAL_HAZARD:
        middle = np.atleast_1d(dist.qf(0.5, *params))
        ratio = float(np.ravel(own.Hf(middle, at))[0]) / float(
            np.ravel(dist.Hf(middle, *params))[0]
        )
    if type(dist) is type(ExpoWeibull):
        power = float(params[2])

    def failure(t: npt.NDArray) -> npt.NDArray:
        with ignoring_warnings():
            return own.ff(t, at)

    return Early(
        0.0,
        failure,
        _survival_at(own, at),
        _quantile_at(own, at),
        1.0,
        ratio,
        power,
    )


def _incidence_at(
    own: Any, others: list[Any], upper: npt.NDArray, row: Any
) -> tuple[npt.NDArray, npt.NDArray]:
    """A cause's incidence at times of one covariate row, from its own
    F_k(t) at each (``upper``), each as a call with that time alone, and
    whether each one's integral stopped before its target."""
    at = np.asarray(row, dtype=float).reshape(1, -1)
    # (no regression family has a cure fraction, an offset or an f0: the known
    # kinks are the ends of another cause's support within the cause's, as
    # that of a positive life beside one on the whole line, and the sides of
    # another cause's narrow fall)
    with np.errstate(all="ignore"), ignoring_warnings():
        falls = []
        for m in others:
            lo, hi = np.asarray(_quantile_at(m, at)(FALL_BETWEEN), dtype=float)
            falls.append((float(lo), float(hi)))
        ends = np.array([m.distribution.support for m in others]).ravel()
        ends = np.unique(ends[np.isfinite(ends)])
        known = np.empty((upper.size, 0))
        if ends.size:
            start = np.asarray(own.ff(ends, at), dtype=float).ravel()
            known = np.tile(
                np.where(start > 0, start, np.nan), (upper.size, 1)
            )
        if falls:
            sides = narrow_falls(lambda t: own.ff(t, at), falls, upper)
            known = np.hstack([known, sides])
        return incidence_with_failures(
            np.asarray(upper, dtype=float),
            _quantile_at(own, at),
            [_survival_at(m, at) for m in others],
            kinks=known,
            early=EarlyAges.of(
                _from_start(own, at),
                lambda: [_from_start(m, at) for m in others],
                upper,
            ),
        )
