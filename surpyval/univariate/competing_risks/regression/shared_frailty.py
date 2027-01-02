r"""
Competing-risks regression with a frailty shared by the units of a group.

Lives that come in groups (machines of a site, patients of a hospital,
two components of one unit) and end from one of several causes:
:class:`CompetingRisksFrailty` gives each cause a parametric proportional
hazards model of the covariates, and each group one unseen multiplier of
**every** cause's hazard,

.. math::
    \lambda_k(t \mid Z, u_g) = u_g \, h_{0k}(t) \, e^{\beta_k'Z},
    \qquad u_g \sim \text{Gamma, mean 1, variance } \theta.

With one cause it is :class:`~surpyval.univariate.regression.FrailtyModel`
(``WeibullFrailty``), and at ``theta = 0`` it is
:class:`ParametricCompetingRisksRegression`, a regression per cause.

It is a model of its own, not an ``e=`` of ``WeibullFrailty``, because a
fitted :class:`FrailtyModel` is one baseline and one life: its ``sf``,
``params`` and ``beta`` have no cause, and what a competing-risks model is
asked for, the cumulative incidence of a cause, it does not have.

**Two kinds of prediction.** Every function gives the *marginal*
(population) value unless it is told whose frailty to use: the frailty is
integrated out, for a unit of a group that is not in the data. With
``group=`` (a fitted group, at its posterior mean frailty) or
``frailty=`` (a value) it is the *conditional* one. The marginal
incidence of a cause is

.. math::
    \mathrm{CIF}_k(t \mid Z) = \int_0^t \lambda_k(v \mid Z)\,
    \{1 + \theta s(v \mid Z)\}^{-1/\theta - 1} \, dv, \qquad
    s = \textstyle\sum_j \Lambda_j,

with the hazards at ``u = 1``. It is not the incidence of causes that each
have a frailty of their own, integrated out a cause at a time
(:math:`h_k / (1 + \theta \Lambda_k)`): a group whose frailty is high
fails sooner from *every* cause, so the units that have escaped cause
``j`` are those less prone to cause ``k`` too.

Multi-state models with a frailty, a different effect of the frailty on
each cause, and frailties of each cause that are only correlated are not
built.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from autograd import grad
from scipy.optimize import brentq
from scipy.special import expit, ndtri
from scipy.stats import chi2, norm

import surpyval.utils.boxed_numpy as anp
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.information_criteria import InformationCriteriaMixin
from surpyval.univariate.parametric import Weibull
from surpyval.univariate.regression._aliasing import (
    aliased_bound,
    collect_aliased,
    dataframe_covariates,
    expand,
    fit_columns,
    warn_collected,
)
from surpyval.univariate.regression._closed_form_qf import baseline_inverse
from surpyval.univariate.regression._fit_skeleton import (
    alias_coefficients,
    check_baseline_support,
    judge_search,
    natural_information,
    optimise_ph,
    origin_entry,
    require_finite_fit,
    say_verdict,
)
from surpyval.univariate.regression._no_maximum import (
    baseline_start,
    refusal_wanted,
)
from surpyval.univariate.regression._prediction import quantiles_by_inversion
from surpyval.univariate.regression.frailty._entry_interval import (
    ENTRY_SELECTS,
    ran_off,
    warn_ran_off,
)
from surpyval.univariate.regression.frailty._frailty_bounds import (
    refit_bounds,
)
from surpyval.univariate.regression.frailty._late_groups import (
    Climbed,
    at_an_end,
    settled,
    with_raised_hazard,
)
from surpyval.univariate.regression.frailty._ordinary_peak import (
    NO_INTERVAL,
    local_line,
    ordinary_peak,
    refuse_likelihood_ratio,
    variances,
    warn_ordinary,
)
from surpyval.univariate.regression.frailty._variance_proof import (
    Cause,
    Ceiling,
    prove_gamma,
    proven_name,
    refuse_tied,
    tied_words,
    watched,
)
from surpyval.univariate.regression.frailty.frailty_fitter import (
    AUTOGRAD_OPS,
    BESIDE_NONE,
    NEXT_TO_NONE,
    NO_FRAILTY,
    NUMPY_OPS,
    at_zero_variance,
    grouped_rows,
    held_covariance,
    looks_again,
    second_start,
    settle_on_zero_variance,
    warn_boundary,
    warn_large_variance,
    what_was_tried,
)
from surpyval.univariate.regression.kinds import PROPORTIONAL_HAZARD
from surpyval.univariate.regression.regression_data import (
    check_covariate_width,
    prepare_Z,
    restore_covariate_meta,
    serialise_covariate_meta,
)
from surpyval.utils import check_c_and_e, check_e_and_x, xcnt_handler
from surpyval.utils._value_method import value_method
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import coefficient_floor, coefficient_names
from surpyval.utils.data_formats import resolve_cr_censoring
from surpyval.utils.dataframe import cause_column, fit_from_columns
from surpyval.utils.linalg import (
    curvature_scales,
    numerical_hessian,
    standard_errors_of,
)
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    estimates_only_active,
    maximum_entry,
    maximum_line,
    quiet_maximum_warnings,
    reached,
    refused_in,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    flatten_query,
    keeps_query_shape,
)
from surpyval.utils.surpyval_data import (
    SurpyvalData,
    accepts_surpyval_data,
    covariates_optional,
)
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    unknown_cause_error,
    validate_cif_event,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

from .._assembly import (
    delta_variance,
    wald_all_cause_bound,
    wald_cif_bound,
    warn_unsettled_incidence,
)
from ..labels import label_from_native, label_mask, ordered_labels
from ..parametric._bounds import lr_curve
from ._growing_groups import Growth, ways_to_grow
from ._grown_baselines import least_grown
from ._no_maximum import WORDS, refuse_separated_cause
from ._shared_frailty_bounds import SharedFrailtyLifeBoundsMixin
from ._shared_frailty_engine import Curves, Given, Likelihood, Population

#: The steps on the way to hazards without bound, in the log hazard: at
#: the last the likelihood is its limit to the floats' accuracy.
_RAISED = (1.0, 3.0, 8.0, 40.0)

#: The frailty variances that a search for the likelihood's limit, of hazards
#: without bound, starts from besides the fit's.
_THETAS = (1.0, 0.05, 20.0)

#: The log odds of a cause's share past which it is 0 or 1.
_FAR_ODDS = 60.0

#: The most ways for the hazards of some groups to grow whose limits are
#: searched for, for a bound at one row of covariates.
_MOST_LIMITS = 30

#: How far below the fit, in deviance, the likelihood's limit is to be for
#: the walks to be told of it.
_SHOWN_BELOW = 1e-3

if TYPE_CHECKING:
    import pandas as pd


class _Open(NamedTuple):
    """Where a likelihood region has no end (``_open_at``): ``is_open``;
    where that it has one is not shown, ``unsure``; and the least deviance
    of the hazards of any size in it."""

    is_open: npt.NDArray
    unsure: npt.NDArray
    deviance: float


_CB_ON = ("cif", "sf", "ff", "Hf", "R", "F")
_METHODS = ("wald", "lr", "bootstrap", "bca")

#: The baselines taken: on (0, inf), with the inverse of the cumulative
#: hazard in closed form, which a cause's incidence is integrated over.
_BASELINES = "Weibull, Exponential, Gamma, LogNormal or LogLogistic"


def _cause_distributions(distribution: Any, causes: list) -> list:
    """The baseline of each cause: ``distribution`` for every one, or its
    entry of a ``{cause: distribution}`` dict."""
    if isinstance(distribution, dict):
        missing = [k for k in causes if k not in distribution]
        if missing:
            raise ValueError(
                f"distribution has no baseline for the cause(s) {missing}; "
                f"give one for every cause {causes}."
            )
        unseen = [k for k in distribution if k not in causes]
        if unseen:
            raise ValueError(
                f"distribution has a baseline for {unseen}, and no row "
                "failed from it: with no failure the estimate of a cause's "
                "hazard is 0 and it has no parameters to fit. Leave it out "
                f"of distribution (the causes in the data are {causes})."
            )
        chosen = [distribution[k] for k in causes]
    else:
        chosen = [distribution] * len(causes)
    for k, dist in zip(causes, chosen):
        if baseline_inverse(dist) is None or tuple(
            float(v) for v in dist.support
        ) != (0.0, np.inf):
            raise ValueError(
                f"distribution={dist!r} for cause {k!r} is not a baseline "
                f"of CompetingRisksFrailty: it takes {_BASELINES}, one for "
                "every cause or a {cause: distribution} dict. "
                "ParametricCompetingRisksRegression.fit(model=PH(...)) "
                "takes other baselines, without the frailty."
            )
    return chosen


def _refuse_windows(x: Any, c: Any) -> None:
    """Refuse left- and interval-censored rows, naming what takes them."""
    flags = np.asarray(c, dtype=float)
    if not np.isin(flags, (-1, 2)).any() and np.ndim(x) == 1:
        return
    raise ValueError(
        "CompetingRisksFrailty takes exact (c=0) and right-censored (c=1) "
        "rows, not left- or interval-censored ones (c = -1 or 2): the "
        "chance of failing from a cause in a window is an integral over "
        "the frailty and the times together, which is not built. Use "
        "ParametricCompetingRisksRegression, which takes them without the "
        "frailty, or WeibullFrailty on the failures of any cause."
    )


@dataclass
class _Refit:
    """One refit of the cluster bootstrap: the model, the causes with no
    failure in the resample (their hazard at its limit, 0), what the fit
    reached, and its parameters in the order of the full fit's, ``nan``
    for a cause that is missing."""

    model: Any
    missing: tuple
    maximum: str
    vector: npt.NDArray

    def _param_vector(self) -> npt.NDArray:
        return self.vector


@refuses_fit_bayes(
    "CompetingRisksFrailty",
    "no Bayesian target is written for it: the frailty ties the causes' "
    "parameters together, so their posteriors are not a cause at a time",
    "Use WeibullFrailty.fit_bayes on the failures of any cause, or "
    "ParametricCompetingRisksRegression.fit_bayes without the frailty.",
)
@names_its_missing_bounds
class CompetingRisksFrailty(
    SharedFrailtyLifeBoundsMixin,
    InformationCriteriaMixin,
    ParameterBoundsMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    r"""
    A competing-risks regression for units in groups: a parametric
    proportional hazards model per cause, and one gamma frailty per group
    (mean 1, variance ``theta``) that multiplies the hazard of every
    cause.

    Build it with :meth:`fit` or :meth:`fit_from_df`. Every function takes
    the times and the covariate rows paired, as every regression does (one
    row per time, one row for every time, or one time for every row), and
    is

    - **marginal** (the population's) by default: for a unit of a group
      not in the data, its frailty integrated out;
    - **conditional** with ``group=`` (a group of the fit, at its
      posterior mean frailty, ``frailties[group]``) or ``frailty=`` (a
      value; ``frailty=1`` is a group of average hazard, which is not the
      population curve).

    ``cif(x, Z, event)`` is the probability of having failed from a cause
    by ``x`` with the others at work, and ``hf(x, Z, event)`` the cause's
    hazard among the units still working. ``sf``, ``ff``, ``Hf``, ``df``
    and ``qf`` are of a failure of any cause and take no ``event``: what
    one cause would do alone, the others removed, is not offered. The
    coefficients are log hazard ratios *given the frailty*; the ratio of
    two marginal hazards shrinks towards 1 as the frailer units fail.

    Attributes
    ----------
    causes : list
        The causes, in sorted order.
    distributions : list
        Each cause's baseline distribution.
    params : numpy.ndarray
        Every estimated parameter, named by ``parameter_names``: cause by
        cause its baseline's parameters and its coefficients, then
        ``theta``.
    beta : numpy.ndarray
        The coefficients, one row per cause and one column per covariate
        (``nan`` for an aliased one).
    theta : float
        The variance of the frailty.
    frailties : dict
        Each group's posterior mean frailty, by its label.
    entry_selects : str or None
        With delayed entry, the sampling the fit assumed (see
        :meth:`fit`).
    maximum : str
        What the fit reached: ``"verified"`` (no parameters have a
        log-likelihood more than ``maximum_gap`` higher, proven where every
        baseline is a Weibull or an Exponential and no unit entered late),
        ``"not proven"`` (it passes the checks of a maximum; that none is
        higher is not proven), ``"unverified"`` or ``"no finite maximum"``.

    Examples
    --------
    Sixty sites of six pumps, which wear out or are damaged; a site's
    conditions act on both:

    >>> import numpy as np
    >>> from surpyval import CompetingRisksFrailty
    >>> rng = np.random.default_rng(5)
    >>> site = np.repeat(np.arange(60), 6)
    >>> u = rng.gamma(2.0, 0.5, 60)[site]          # variance 0.5
    >>> Z = rng.binomial(1, 0.5, (360, 1)).astype(float)
    >>> wear = 10 * (rng.exponential(size=360)
    ...              / (u * np.exp(0.7 * Z[:, 0]))) ** 0.5
    >>> damage = 20 * rng.exponential(size=360) / u
    >>> x = np.minimum(wear, damage)
    >>> e = np.where(wear < damage, "wear", "damage")
    >>> model = CompetingRisksFrailty.fit(x, Z, e, groups=site)
    >>> model.parameter_names  # doctest: +NORMALIZE_WHITESPACE
    ['damage: alpha', 'damage: beta', 'damage: coef_0',
     'wear: alpha', 'wear: beta', 'wear: coef_0', 'theta']

    The chance that a pump at a new site has worn out by 8, and that one
    at site 0 has:

    >>> new = model.cif(8, [1], "wear")
    >>> at_0 = model.cif(8, [1], "wear", group=0)
    >>> bool(0 < new < 1 and 0 < at_0 < 1)
    True
    """

    causes: list
    distributions: list
    params: npt.NDArray
    parameter_names: list
    beta: npt.NDArray
    theta: float
    frailties: dict
    entry_selects: str | None = None
    maximum: str = "unknown"
    maximum_gap: "float | None" = None
    n_groups: int
    n_obs: int
    n_events: int
    _n_covariates: int
    _curves: Curves
    feature_names: list | None = None
    formula: Any = None
    _model_spec: Any = None
    # What the fit ran on, for the likelihood-ratio and bootstrap bounds
    # (not saved by ``to_dict``), and the start given to it.
    _lik: Likelihood | None = None
    _init: Any = None
    _covariance: npt.NDArray | None = None

    # -- the parameters ----------------------------------------------------

    def _set_params(self, values: npt.NDArray) -> None:
        """Take ``values`` (every parameter, an aliased coefficient
        ``nan``), and the curves they give."""
        self.params = np.asarray(values, dtype=float)
        p, start, base, beta = self._n_covariates, 0, [], []
        for dist in self.distributions:
            k = len(dist.parameter_names)
            base.append(tuple(float(v) for v in self.params[start:][:k]))
            beta.append(self.params[start + k :][:p])
            start += k + p
        self.beta = np.array(beta).reshape(len(self.causes), p)
        self.theta = float(self.params[-1])
        # (an aliased coefficient is predicted with as 0)
        self._curves = Curves(
            self.distributions, base, np.nan_to_num(self.beta, nan=0.0)
        )

    def _names(self, columns: list | None) -> list[str]:
        """``parameter_names`` for covariates named ``columns``."""
        out = []
        for cause, dist in zip(self.causes, self.distributions):
            own = list(dist.parameter_names)
            own += coefficient_names(self._n_covariates, columns, own)
            out += [f"{cause}: {name}" for name in own]
        return [*out, "theta"]

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows and columns of :meth:`covariance`, which
        are ``parameter_names``."""
        return list(self.parameter_names)

    def _parameter_bounds(self) -> list:
        free = [(None, None)] * self._n_covariates
        return [
            *(b for dist in self.distributions for b in (*dist.bounds, *free)),
            (0, None),
        ]

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficient the data do not
        determine for some cause: ``nan`` in ``beta``, and 0 in the
        predictions."""
        return np.flatnonzero(np.isnan(self.beta).any(axis=0))

    def _param_vector(self) -> npt.NDArray:
        return self.params

    def _proof_of(self, at: npt.NDArray) -> Ceiling:
        """Whether the fit, with the parameters ``at`` in the order of its
        likelihood, is proven to be the maximum (``maximum_check()``)."""
        if self._lik is None:
            return Ceiling(None, reason="the model has no data")
        found = {"maximum": self.maximum, "at": at, "neg_ll": self._neg_ll}
        return _prove(self._lik, found, in_fit=False)

    def _higher_peak(self) -> "tuple[float, Any, float] | None":
        """A higher peak than a fit without a frailty, searched from a large
        variance: the variance, each cause's parameters and coefficients,
        and by how much."""
        lik = self._lik
        if lik is None or lik.n_groups < 2:
            return None
        params = np.asarray(self.params, dtype=float)
        found = {"at": params[np.isfinite(params)], "neg_ll": self._neg_ll}
        rows = SimpleNamespace(x=lik.x, Z=lik.Z, n=lik.n)
        there = second_start("gamma")
        other = _higher_from(lik, found, there, rows)  # type: ignore
        if other is None:
            return None
        at = other["at"]
        parts = [(at[part.base], at[part.coef]) for part in lik.parts]
        return float(at[-1]), parts, self._neg_ll - other["neg_ll"]

    @value_method
    @says_its_state
    def covariance(self) -> npt.NDArray:
        """The covariance of ``params``, over every cause's parameters and
        ``theta`` at once: the inverse of the marginal likelihood's
        Hessian (``nan`` for an aliased coefficient). The terms between
        causes are not 0, as the frailty ties them together. With
        ``theta`` estimated at 0, its row and column are ``nan`` and the
        others are of the model without frailty."""
        if self._covariance is None:
            raise no_covariance_error()
        return np.array(self._covariance, dtype=float)

    @value_method
    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The square roots of the diagonal of :meth:`covariance`."""
        return standard_errors_of(self.covariance())

    @property
    def p_values(self) -> npt.NDArray:
        """The Wald p-value of each coefficient against 0, in the order of
        ``params`` (``nan`` for the baselines and ``theta``)."""
        out = np.full(self.params.shape, np.nan)
        if self._covariance is None:
            return out
        with np.errstate(all="ignore"):
            z = np.abs(self.params / self.standard_errors())
        coef = self._coefficient_positions().ravel()
        out[coef] = 2 * norm.sf(z[coef])
        return out

    def _coefficient_positions(self) -> npt.NDArray:
        """Where each cause's coefficients are in ``params``, one row per
        cause."""
        out, start = [], 0
        for dist in self.distributions:
            start += len(dist.parameter_names)
            out.append(np.arange(start, start + self._n_covariates))
            start += self._n_covariates
        return np.array(out, dtype=int).reshape(len(self.causes), -1)

    def with_params(self, params: npt.ArrayLike) -> CompetingRisksFrailty:
        """The model at other parameter values, in the order of
        ``parameter_names``. It predicts for the population and at a given
        ``frailty=``; the data, the covariance, the likelihood and the
        groups' own frailties (which depend on the parameters) are not
        carried over."""
        values = np.ravel(np.asarray(params, dtype=float))
        if values.size != self.params.size:
            raise ValueError(
                f"params must have {self.params.size} values, one for each "
                f"of {self.parameter_names}; got {values.size}."
            )
        for name, v, (low, _) in zip(
            self.parameter_names, values, self._parameter_bounds()
        ):
            if low is not None and (v < 0 or (v == 0 and name != "theta")):
                raise ValueError(
                    f"params: {name!r} must be "
                    + ("0 or more" if name == "theta" else "above 0")
                    + f"; got {v:g}."
                )
        out = copy.copy(self)
        for name in self._KEPT:
            out.__dict__.pop(name, None)
        out._lik = out._covariance = out._neg_ll = None  # type: ignore
        out._ic_n = None
        out.frailties = {}
        out.maximum = "unknown"
        out._set_params(values)
        return out

    #: What is worked out from the data and kept: none of it is pickled.
    _KEPT = (
        "_region",
        "_limit",
        "_limits_kept",
        "_ways_kept",
        "_refit_bounds",
        "_aic",
        "_bic",
        "_aic_c",
    )

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        for name in self._KEPT:
            state.pop(name, None)
        return state

    # -- predictions -------------------------------------------------------

    def _cause(self, event: Any) -> int:
        """The number of the cause ``event``."""
        try:
            return self.causes.index(event)
        except ValueError:
            raise unknown_cause_error(event, self.causes) from None

    def _any_cause(self, what: str, event: Any) -> None:
        """Refuse one cause's ``sf``, ``ff``, ``Hf`` or ``df``."""
        if event is None:
            return
        self._cause(event)
        raise ValueError(
            f"{what} is of a failure of any cause and takes no event: what "
            "one cause alone would do with the others removed is not given "
            "by this model. Use cif(x, Z, event) for the probability of "
            "failing from the cause by x, iif(x, Z, event) for its "
            "derivative and hf(x, Z, event) for the cause's hazard."
        )

    def _mix(self, group: Any, frailty: Any) -> Any:
        """The frailty of the unit asked for: the population's, or the
        one value of ``group`` or ``frailty``."""
        if group is not None and frailty is not None:
            raise ValueError(
                "Give group (a group of the fit) or frailty (a value), not "
                "both; with neither the frailty is integrated out."
            )
        if frailty is not None:
            try:
                u = float(frailty)
            except (TypeError, ValueError):
                u = -1.0
            if u < 0 or u == np.inf:
                raise ValueError(
                    "frailty must be one number, 0 or more (1 is a group of "
                    f"average hazard); got {frailty!r}."
                )
            return Given(u)
        if group is None:
            return Population(self.theta)
        try:
            fitted = group in self.frailties
        except TypeError:  # (a list: no label)
            fitted = False
        if not fitted:
            known = to_native(list(self.frailties))
            raise ValueError(
                f"group={group!r} is not a group of the fit"
                + (
                    f" (they are {known[:8]}"
                    + (", ...)" if len(known) > 8 else ")")
                    if known
                    else ": a model from with_params keeps none"
                )
                + ". Leave group out for a unit of a new group, or give its "
                "frailty."
            )
        return Given(self.frailties[group])

    def _rows_of(self, Z: Any) -> npt.NDArray:
        """``Z`` as numeric covariate rows."""
        p = self._n_covariates
        if p == 0:
            return np.zeros((1, 0))
        if Z is None:
            raise ValueError(
                "This model was fit with covariates; 'Z' is required."
            )
        rows = prepare_Z(Z, self.feature_names, self._model_spec)
        own = self.parameter_names[
            len(self.distributions[0].parameter_names) :
        ]
        check_covariate_width(rows, [s.split(": ", 1)[-1] for s in own[:p]])
        return covariate_rows(rows, p)

    def _pairs(self, x: Any, Z: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The times and covariate rows paired: one row for every time, or
        one time for every row."""
        t = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        rows = self._rows_of(Z)
        check_paired_rows(t.size, rows.shape[0], grid=False)
        m = rows.shape[0] if t.size == 1 else t.size
        return (
            np.array(np.broadcast_to(t, (m,))),
            np.array(np.broadcast_to(rows, (m, rows.shape[1])), order="C"),
        )

    def _any(self, x: Any, Z: Any) -> tuple:
        """``(t, rows, log_eta, s)``: the pairs, and the all-cause
        cumulative hazard at ``u = 1`` of each."""
        t, rows = self._pairs(x, Z)
        log_eta = self._curves.log_eta(rows)
        return t, rows, log_eta, self._curves.all_causes(t, log_eta)

    @keeps_query_shape
    def Hf(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        r"""Cumulative hazard of a failure of any cause at times ``x`` and
        covariates ``Z``: the population's :math:`\log(1 + \theta s) /
        \theta`, or :math:`u s` given a ``group`` or a ``frailty``."""
        self._any_cause("Hf", event)
        mix = self._mix(group, frailty)
        return mix.cumulative(self._any(x, Z)[3])

    @keeps_query_shape
    def sf(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        """Probability of no failure of any cause by ``x``: the
        population's, or given a ``group`` or a ``frailty``."""
        self._any_cause("sf", event)
        return np.exp(-self.Hf(x, Z, group=group, frailty=frailty))

    @keeps_query_shape
    def ff(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        """Probability of a failure of any cause by ``x``, ``1 - sf``: the
        sum of the causes' :meth:`cif`."""
        self._any_cause("ff", event)
        return -np.expm1(-self.Hf(x, Z, group=group, frailty=frailty))

    @keeps_query_shape
    def hf(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        r"""Hazard at times ``x`` and covariates ``Z`` of a failure from
        cause ``event``, or of any cause (``None``), among the units with
        no failure yet. The population's is :math:`\lambda_k / (1 +
        \theta s)`, the cause's hazard at ``u = 1`` times the mean frailty
        of the units still working, which falls as *any* cause takes the
        frailer ones."""
        causes = (
            range(len(self.causes)) if event is None else [self._cause(event)]
        )
        mix = self._mix(group, frailty)
        t, _, log_eta, s = self._any(x, Z)
        out = np.zeros(t.shape)
        for k in causes:
            out = out + self._curves.hazard(k, t, log_eta[k])
        with np.errstate(all="ignore"):
            return out * mix.mean(s)

    @keeps_query_shape
    def df(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        """Density of the time to a failure of any cause, ``hf * sf``."""
        self._any_cause("df", event)
        of = {"group": group, "frailty": frailty}
        return self.hf(x, Z, **of) * self.sf(x, Z, **of)

    @keeps_query_shape
    def iif(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        """The instantaneous incidence of cause ``event``, the derivative
        of :meth:`cif`: ``hf(x, Z, event) * sf(x, Z)``."""
        validate_cif_event(event)
        of = {"group": group, "frailty": frailty}
        return self.hf(x, Z, event, **of) * self.sf(x, Z, **of)

    @keeps_query_shape
    def cif(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        r"""
        Cumulative incidence at times ``x`` and covariates ``Z``: the
        probability of having failed from cause ``event`` by ``x``, with
        the other causes at work (``None``: from any cause, ``ff``). The
        causes' incidences sum to ``1 - sf``.

        By default it is the population's, for a unit of a new group: the
        mean over the frailty of the incidence given it, :math:`\int_0^x
        \lambda_k\,(1 + \theta s)^{-1/\theta - 1}\,dv`. With ``group=`` or
        ``frailty=`` it is the incidence at that one frailty,
        :math:`\int_0^x u \lambda_k e^{-u s}\,dv`. Each is computed by the
        adaptive quadrature of ``ParametricCompetingRisksRegression.cif``,
        to a relative accuracy of about :math:`10^{-11}`; ``inf`` gives the
        eventual probability of the cause.

        Parameters
        ----------
        x : array_like or float
            The times.
        Z : array_like or DataFrame, optional
            The covariates, paired with the times: one row used at every
            time, one row per time, or several rows for one time. Not
            needed by a model without covariates.
        event : optional
            The cause; ``None`` for all causes combined.
        group : optional
            A group of the fit: the incidence of a unit of it, at the
            group's posterior mean frailty.
        frailty : float, optional
            A value of the frailty, in place of ``group``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CompetingRisksFrailty
        >>> x = [2, 5, 3, 8, 1, 2, 9, 6, 4, 7, 12, 10]
        >>> e = ["a", "b", "a", None, "a", "b", "b", None, "a", "b", None, "a"]
        >>> lot = [1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4]
        >>> model = CompetingRisksFrailty.fit(x, None, e, groups=lot)
        >>> total = model.cif(6, event="a") + model.cif(6, event="b")
        >>> bool(np.isclose(total, 1 - model.sf(6)))
        True
        """
        if event is None:
            return self.ff(x, Z, group=group, frailty=frailty)
        k, mix = self._cause(event), self._mix(group, frailty)
        t, rows = self._pairs(x, Z)
        if isinstance(mix, Given) and np.isnan(mix.u):
            return np.full(t.shape, np.nan)
        out, failed = self._curves.incidence(k, t, rows, mix)
        warn_unsettled_incidence(failed, t)
        return out

    def probability_of_cause(
        self,
        Z: Any = None,
        event: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> Any:
        """The eventual probability of failing from ``event``, ``cif(inf,
        Z, event)``: one value per row of ``Z``. Over the causes they sum
        to 1."""
        validate_cif_event(event)
        return self.cif(np.inf, Z, event, group=group, frailty=frailty)

    @keeps_query_shape
    def qf(
        self,
        p: npt.ArrayLike,
        Z: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> npt.NDArray:
        """The time by which a proportion ``p`` of the units with
        covariates ``Z`` have failed, from any cause, ``ff(qf(p, Z), Z) =
        p``: of the population, or given a ``group`` or a ``frailty``. A
        probability outside [0, 1] gives ``nan``, with a warning."""
        from surpyval.univariate.regression._prediction import (
            paired_probabilities,
        )

        self._mix(group, frailty)
        u, rows, _ = paired_probabilities(p, self._rows_of(Z))
        with np.errstate(all="ignore"), ignoring_warnings():
            # Sooner than the earliest cause alone, about
            start = np.min(
                [
                    np.asarray(d.qf(np.clip(u, 0, 1), *own), dtype=float)
                    * np.ones(u.shape)
                    for d, own in zip(self.distributions, self._curves.base)
                ],
                axis=0,
            )
        # (the search doubles its way to a quantile past the floats)
        with np.errstate(over="ignore"):
            return quantiles_by_inversion(
                lambda t, k: np.asarray(
                    self.Hf(t, rows[k], group=group, frailty=frailty)
                ),
                u,
                (0.0, np.inf),
                start,
            )

    # -- bounds ------------------------------------------------------------

    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        frailty: float | None = None,
        group: Any = None,
    ) -> npt.NDArray:
        r"""
        Pointwise confidence bounds at times ``x`` and covariates ``Z`` on
        the cumulative incidence of cause ``event`` (``on="cif"``, the
        default), or on the survival, failure probability or cumulative
        hazard of any cause (``on="sf"``, ``"ff"``, ``"Hf"``). They are on
        the population's function, or on the one at a given ``frailty``.

        They bound the *function*, a mean over the groups or the curve at
        one frailty: how far one new group may be from it is not in them.
        A fitted group's own curve (``group=``) has no bound: its frailty
        is estimated from its few units, and an interval that took it as
        known would be too narrow. Bound the curve at a value with
        ``frailty=``.

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like or DataFrame, optional
            The covariates, paired with the times as for :meth:`cif`.
        event : optional
            The cause, for ``on="cif"`` only.
        on : {"cif", "sf", "ff", "Hf", "R", "F"}, optional
            The function (``"R"`` is ``"sf"``, ``"F"`` is ``"ff"``).
        alpha_ci : float, optional
            One minus the confidence level. Default 0.05.
        bound : {"two-sided", "upper", "lower"}, optional
            Default ``"two-sided"``.
        method : {"wald", "lr", "bootstrap", "bca"}, optional
            ``"wald"`` (the default) is the delta method from
            :meth:`covariance`, on the logit of an incidence and the log
            of the cumulative hazard; where ``theta`` is estimated at 0 it
            takes ``theta`` as known to be 0. ``"lr"`` is the
            profile-likelihood bound over every parameter, which lets
            ``theta`` move off 0; on an incidence it is much slower (each
            step integrates it). With ``entry_selects="groups"`` and a
            late entry in every group, hazards of any size can be inside
            its region at a high level; the cumulative hazard then has no
            upper bound, and the incidence none (``nan``), with a warning.
            They can be those of some of the groups alone, where these
            entered late and a covariate is the same for all of a group: the
            cumulative hazard has no upper bound at their covariates then,
            with a warning, and the incidence has bounds.
            ``"bootstrap"`` and ``"bca"`` are the
            percentile and BCa intervals of the cluster bootstrap: the
            groups drawn with replacement, each with all its rows. A
            cause with no failure in a resample has incidence 0 there,
            and such resamples are counted in a warning.
        n_boot, random_state
            The number of refits and their seed.
        frailty : float, optional
            Bound the curve at this frailty in place of the population's.
        group : None
            Refused, as above.

        Returns
        -------
        numpy array
            The bounds in the shape of the (time, row) pairs, with a last
            ``[lower, upper]`` axis for a two-sided bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CompetingRisksFrailty
        >>> rng = np.random.default_rng(5)
        >>> site = np.repeat(np.arange(60), 6)
        >>> u = rng.gamma(2.0, 0.5, 60)[site]
        >>> wear = 10 * (rng.exponential(size=360) / u) ** 0.5
        >>> damage = 20 * rng.exponential(size=360) / u
        >>> model = CompetingRisksFrailty.fit(
        ...     np.minimum(wear, damage), None,
        ...     np.where(wear < damage, "wear", "damage"), groups=site)
        >>> lower, upper = model.cb(8, event="wear")
        >>> bool(lower < model.cif(8, event="wear") < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, _CB_ON)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(self, "cb", method, _METHODS)
        if on == "cif":
            validate_cif_event(event)
            self._cause(event)
        else:
            self._any_cause(on, event)
        self._refuse_group_bound("cb", "curve", group)
        self._mix(None, frailty)
        warn_past_tested(alpha_ci, method)
        flat, restore = flatten_query(x)
        t, rows = self._pairs(flat, Z)
        region = None
        if method == "wald":
            self.covariance()  # (refused where there is none)
        elif method == "lr":
            region = self._lr_region()
        else:
            self._cluster_bootstrap().check(n_boot, random_state)
        if t.size == 0:
            return restore(np.empty((0, 2) if bound == "two-sided" else 0))
        # (the function the bounds are worked out on: the all-cause ones
        # share the cumulative hazard's)
        what = "cif" if on == "cif" else "Hf"
        Zt = rows if rows.shape[1] else None

        def value(m: CompetingRisksFrailty, name: str = what) -> npt.NDArray:
            with ignoring_warnings():
                of_cause = (event,) if name == "cif" else ()
                return np.asarray(
                    getattr(m, name)(t, Zt, *of_cause, frailty=frailty),
                    dtype=float,
                )

        est = value(self)
        if method == "lr":

            def value_at(m: Any, j: int) -> float:
                of_cause = (event,) if what == "cif" else ()
                at = None if Zt is None else Zt[j : j + 1]
                out = getattr(m, what)(
                    t[j : j + 1], at, *of_cause, frailty=frailty
                )
                return float(np.ravel(out)[0])

            out = np.empty((t.size, 2) if bound == "two-sided" else t.size)
            ends = self._open_at(rows, alpha_ci, bound)
            if ends.unsure.any():
                self._warn_unsure_region()
            alike = ends.deviance == self._limit_deviance()
            for state in (False, True):
                some = np.flatnonzero(ends.is_open == state)
                if not some.size:
                    continue
                curve: Any = lr_curve
                if state and on == "cif" and not alike:
                    curve = self._beside_the_shares(rows[some], event)
                elif state:
                    curve = self._open_lr_curve
                    self._warn_open_region(
                        ends.deviance,
                        (
                            "The bounds on the incidence are nan."
                            if on == "cif"
                            else "The failure probability has no upper bound "
                            "short of 1."
                        ),
                    )
                out[some] = curve(
                    self,
                    region,
                    on,
                    est[some],
                    lambda m, j, some=some: value_at(m, some[j]),
                    alpha_ci,
                    bound,
                )
            return restore(out)
        if method != "wald":

            def of_refit(fit: _Refit) -> npt.NDArray:
                if on == "cif" and event in fit.missing:
                    return np.zeros(t.shape)
                return value(fit.model, on)

            return restore(
                self._bootstrap_interval(
                    method,
                    of_refit,
                    value(self, on),
                    alpha_ci,
                    bound,
                    n_boot,
                    random_state,
                )
            )
        with np.errstate(all="ignore"):
            var = delta_variance(
                lambda v: value(self.with_params(v)),
                np.nan_to_num(self.params),
                np.nan_to_num(self.covariance()),
                t.size,
            )
            if on == "cif":
                return restore(wald_cif_bound(est, var, t, alpha_ci, bound))
            return restore(
                wald_all_cause_bound(est, var, t, on, alpha_ci, bound)
            )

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
        r"""
        Confidence bound on one parameter, named as in
        ``parameter_names``: ``"wear: coef_0"``, ``"theta"``.

        ``"wald"`` (the default) is from :meth:`covariance`, on the log
        scale of a positive parameter; ``theta`` estimated at 0 has none
        (``nan``, with a warning). ``"lr"`` is the profile-likelihood
        interval. For ``theta``, whose space ends at 0, its lower end is 0
        where the deviance there is below the :math:`\chi^2_1` critical
        value. ``"bootstrap"`` and ``"bca"`` are the percentile and BCa
        intervals of the cluster bootstrap (see :meth:`cb`); a resample
        with no failure of a cause says nothing of that cause's
        parameters, and is left out of their intervals and counted.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CompetingRisksFrailty
        >>> rng = np.random.default_rng(5)
        >>> site = np.repeat(np.arange(60), 6)
        >>> u = rng.gamma(2.0, 0.5, 60)[site]
        >>> wear = 10 * (rng.exponential(size=360) / u) ** 0.5
        >>> damage = 20 * rng.exponential(size=360) / u
        >>> model = CompetingRisksFrailty.fit(
        ...     np.minimum(wear, damage), None,
        ...     np.where(wear < damage, "wear", "damage"), groups=site)
        >>> lower, upper = model.param_cb("theta", method="lr")
        >>> bool(0 < lower < model.theta < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(self, "param_cb", method, _METHODS)
        if name not in self.parameter_names:
            raise ValueError(
                f"Unknown parameter {name!r}; name one of "
                f"{self.parameter_names}."
            )
        warn_past_tested(alpha_ci, method)
        j = self.parameter_names.index(name)
        est = float(self.params[j])
        size = 2 if bound == "two-sided" else 1

        def check() -> None:
            if method == "wald":
                self.covariance()
            elif method == "lr":
                self._lr_region()
            else:
                self._cluster_bootstrap().check(n_boot, random_state)

        aliased = aliased_bound(self, name, bound, check)
        if aliased is not None:
            return aliased
        check()
        if method == "lr":
            from surpyval._likelihood_ratio.profile import profile_bounds

            return profile_bounds(self._lr_region(), name, alpha_ci, bound)
        if method != "wald":
            return np.atleast_1d(
                self._bootstrap_interval(
                    method,
                    lambda fit: fit.vector[[j]],
                    np.array([est]),
                    alpha_ci,
                    bound,
                    n_boot,
                    random_state,
                    [name],
                )[0]
            )
        if name == "theta" and est == 0:
            warnings.warn(
                "theta is estimated at 0, the edge of its space, where it "
                "has no Wald interval (nan)"
                + (
                    f"; {NO_INTERVAL}."
                    if self.maximum == "local maximum"
                    else ". Use method='lr', whose interval starts at 0."
                ),
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
            return np.full(size, np.nan)
        se = float(self.standard_errors()[j])
        q = ndtri(1 - alpha_ci / size)
        signs = {
            "two-sided": np.array([-1.0, 1.0]),
            "lower": np.array([-1.0]),
            "upper": np.array([1.0]),
        }[bound]
        if self._parameter_bounds()[j][0] == 0:
            # (theta next to 0: its upper bound can pass the floats)
            with np.errstate(over="ignore", under="ignore"):
                return est * np.exp(signs * q * se / est)
        return est + signs * q * se

    def _held(self) -> set[int]:
        """The positions of the aliased coefficients."""
        return set(np.flatnonzero(np.isnan(self.params)).tolist())

    def _data(self, what: str) -> Likelihood:
        """What the fit ran on, or a refusal of ``what``."""
        if self._lik is None:
            raise ValueError(
                f"{what} bounds need the data the model was fitted to, "
                "which a model restored from a dict or built by "
                "with_params does not keep: refit it with "
                "CompetingRisksFrailty.fit"
                + (
                    ", or use method='wald'."
                    if self._covariance is not None
                    else "."
                )
            )
        return self._lik

    def _lr_region(self) -> Any:
        """The likelihood-ratio searches over the marginal likelihood of
        every parameter, kept with what they find."""
        refuse_likelihood_ratio(self)
        lik = self._data("Likelihood-ratio")
        kept = self.__dict__.get("_region")
        if kept is not None:
            return kept
        from surpyval.univariate.regression._likelihood_ratio import (
            FamilyLimits,
            LikelihoodRegion,
        )

        free = np.setdiff1d(np.arange(self.params.size), list(self._held()))

        def neg_ll(v: npt.NDArray) -> float:
            with np.errstate(all="ignore"):
                return float(lik.neg_ll(np.asarray(v, dtype=float)[free]))

        slope = grad(lambda v: lik.neg_ll(v, AUTOGRAD_OPS))

        def neg_ll_grad(v: npt.NDArray) -> npt.NDArray:
            out = np.zeros(self.params.size)
            with np.errstate(all="ignore"), ignoring_warnings():
                out[free] = slope(np.asarray(v, dtype=float)[free])
            return out

        self._region = LikelihoodRegion(
            neg_ll,
            np.nan_to_num(self.params),
            list(self.parameter_names),
            self._parameter_bounds(),
            self._held(),
            self._covariance,
            neg_ll_grad=neg_ll_grad,
        )
        limits = self._limits_of_the_sides()
        if limits:
            self._region.dist = FamilyLimits(limits)
        return self._region

    def _limits_of_the_sides(self) -> dict[tuple[int, float], float]:
        """The negative log-likelihood that each side of a parameter runs to
        with hazards of any size (:meth:`_limit_deviance`), by its position
        and direction, for the walks along the profiles to stop at
        (``_lr_walk``): there the profile is level, and further out no double
        holds the hazards. None where the likelihood does not level off, or
        levels off at the fit's own height, nor where the limit is that of a
        larger family than the model (``Likelihood.scaled``)."""
        lik, deviance = self._data("Likelihood-ratio"), self._limit_deviance()
        known = lik.scaled and not self._held()
        if not (known and _SHOWN_BELOW < deviance < np.inf):
            return {}
        assert self._neg_ll is not None
        nll, sides = self._neg_ll + 0.5 * deviance, {}
        for part in lik.parts:
            if part.scale is not None:
                at, direction = part.scale
                sides[(part.base.start + at, direction)] = nll
        return sides

    def _limit_deviance(self) -> float:
        """The deviance, over the parameters, of hazards that all grow
        without bound by one factor: ``inf`` except with
        ``entry_selects="groups"`` and a late entry in every group
        (``Likelihood.levels_off``). Of baselines that no parameter scales it
        is that of the shapes that they come to (``least_grown``), or,
        where those are not all there is, of a larger family
        (:meth:`_limit_is_its_own`), at most the model's own: a region that it
        shows closed is closed to such hazards, and one that it leaves open
        need not be open. Hazards that grow in some of the groups alone, with
        a covariate that is the same in all of a group, are
        :meth:`_limit_on`'s."""
        lik = self._data("Likelihood-ratio")
        if not lik.levels_off:
            return np.inf
        kept = self.__dict__.get("_limit")
        if kept is None:
            if lik.scaled:
                kept = self._least_grown(np.ones((len(lik.parts), lik.x.size)))
            else:
                fit = self.params[~np.isnan(self.params)]
                own = least_grown(
                    lik,
                    [fit[part.coef] for part in lik.parts],
                    [max(float(fit[-1]), 1e-3), *_THETAS],
                )
                self.__dict__["_limit_own"] = own is not None
                if own is None:
                    kept = self._raised()
                else:
                    assert self._neg_ll is not None
                    kept = 2 * (own - self._neg_ll)
            self.__dict__["_limit"] = kept
        return kept

    def _limit_is_its_own(self) -> bool:
        """Whether :meth:`_limit_deviance` is the limit of the model's own
        hazards, and not of a larger family's."""
        self._limit_deviance()
        own = self._data("Likelihood-ratio").scaled
        return own or self.__dict__.get("_limit_own", False)

    def _on_search_scale(self) -> tuple[npt.NDArray, npt.NDArray]:
        """Which of the fit's parameters are positive, and the fit with the
        logs of these."""
        positive = self._data("Likelihood-ratio").positive()
        at = self.params[~np.isnan(self.params)]
        return positive, np.where(positive, np.log(np.maximum(at, 1e-3)), at)

    def _raised(self) -> float:
        """The deviance of hazards raised by ``e^40``, from the fit by steps
        (``_RAISED``), for the baselines that no parameter scales. (Not
        looked for from other places: a lower one, of a larger family, says
        less of the model.)"""
        lik = self._data("Likelihood-ratio")
        positive, u = self._on_search_scale()
        with np.errstate(all="ignore"), ignoring_warnings():
            for raised in _RAISED:
                res = optimise_ph(
                    lambda v, r=raised: lik.neg_ll(
                        _natural(positive, v), AUTOGRAD_OPS, r
                    ),
                    u,
                    quiet=True,
                )
                u = np.asarray(res.x, dtype=float)
        assert self._neg_ll is not None
        return 2 * (float(res.fun) - self._neg_ll)

    def _least_grown(
        self, rate: npt.NDArray, left_out: npt.NDArray | None = None
    ) -> float:
        """The least deviance of hazards that grow without bound, each
        cause's and row's at its ``rate``, without the groups ``left_out``
        (``Likelihood.neg_ll_grown``)."""
        _, fit = self._on_search_scale()
        # (theta is the last. Next to 0 the search can stay where it starts,
        # far above the least)
        starts = [
            np.r_[fit[:-1], theta] for theta in (fit[-1], *np.log(_THETAS))
        ]
        return self._least_from(starts, rate, left_out)[0]

    def _least_from(
        self,
        starts: list[npt.NDArray],
        rate: npt.NDArray,
        left_out: npt.NDArray | None = None,
        tied: Callable[[Any], Any] | None = None,
    ) -> tuple[float, npt.NDArray]:
        """:meth:`_least_grown` from the ``starts``, two that agree being
        enough, and where it is, on the search's scale; over the parameters
        that ``tied`` makes of those searched, if it is given."""
        lik = self._data("Likelihood-ratio")
        none = np.zeros(lik.n_groups, dtype=bool)
        left_out = none if left_out is None else left_out
        positive = lik.positive()

        def neg_ll(u: Any) -> Any:
            v = _natural(positive, u if tied is None else tied(u))
            return lik.neg_ll_grown(v, AUTOGRAD_OPS, rate, left_out)

        assert self._neg_ll is not None
        least, place = np.inf, starts[0]
        with np.errstate(all="ignore"), ignoring_warnings():
            for u in starts:
                res = optimise_ph(neg_ll, u, quiet=True)
                agree = abs(res.fun - least) < 1e-6
                if res.fun < least:
                    least, place = float(res.fun), np.asarray(res.x)
                if agree:
                    break
        if tied is not None:
            place = np.array(tied(place), dtype=float)
        return 2 * (least - self._neg_ll), place

    def _ways(self) -> tuple[list[Growth], bool]:
        """``ways_to_grow``, kept."""
        kept = self.__dict__.get("_ways_kept")
        if kept is None:
            kept = ways_to_grow(self._data("Likelihood-ratio"))
            self.__dict__["_ways_kept"] = kept
        return kept

    def _limit_on(self, j: int, then: int | None = None) -> float:
        """The deviance that the hazards tend to on way ``j`` (:meth:`_ways`),
        or on that and way ``then`` after it."""
        kept = self.__dict__.setdefault("_limits_kept", {})
        if (j, then) not in kept:
            ways, _ = self._ways()
            way = ways[j] if then is None else ways[j].then(ways[then])
            rows = self._data("Likelihood-ratio").Z
            kept[j, then] = self._least_grown(way.at(rows))
        return kept[j, then]

    def _least_beside(self, j: int, z: npt.NDArray) -> float:
        """A bound below on the deviance of every way that has way ``j`` in
        it and hazards at the covariates ``z`` that grow: without the groups
        that have no failure, but for those whose units all have ``z``, where
        the causes grow alike on every way: theirs grow by one factor."""
        lik = self._data("Likelihood-ratio")
        left_out = lik.D == 0
        at_z = [way.at(z[None, :]) for way in self._ways()[0]]
        if all(np.ptp(rates) < 1e-7 for rates in at_z):
            others = (lik.x > 0) & np.any(lik.Z != z, axis=1)
            left_out &= np.bincount(lik.inv, others, lik.n_groups) > 0
        rate = self._ways()[0][j].at(lik.Z)
        if not np.any(left_out[lik.inv[(rate != 0).any(axis=0)]]):
            return self._limit_on(j)
        kept = self.__dict__.setdefault("_limits_kept", {})
        key = (j, left_out.tobytes())
        if key not in kept:
            kept[key] = self._least_grown(rate, left_out)
        return kept[key]

    def _open_at(
        self, rows: npt.NDArray, alpha_ci: float, bound: str
    ) -> _Open:
        """At which of the covariate ``rows`` the likelihood region at this
        level holds hazards of any size: of all the groups
        (:meth:`_limit_deviance`), or of some of them (:meth:`_ways`) and of
        a unit with those covariates."""
        sides = 1 if bound == "two-sided" else 2
        no = np.zeros(len(rows), dtype=bool)
        if sides * alpha_ci >= 1:
            return _Open(no, no, np.inf)
        crit = chi2.ppf(1 - sides * alpha_ci, 1)
        if self._limit_deviance() <= crit:
            return _Open(~no, no, self._limit_deviance())
        if not self._data("Likelihood-ratio").scaled:
            # (the ways' limits would be a larger family's)
            return _Open(no, no, np.inf)
        ways, every = self._ways()
        if not every:
            return _Open(no, ~no, np.nan)
        points, of = np.unique(rows, axis=0, return_inverse=True)
        found = [self._open_there(z, crit) for z in points]
        is_open = np.array([d <= crit for d in found])[np.ravel(of)]
        unsure = np.array([np.isnan(d) for d in found])[np.ravel(of)]
        return _Open(is_open, unsure, float(np.nanmin([*found, np.inf])))

    def _open_there(self, z: npt.NDArray, crit: float) -> float:
        """The deviance, no more than ``crit``, that hazards without bound
        tend to at the covariates ``z``, the first that is found; ``inf``
        where there is none, and ``nan`` where that is not shown: no more
        than ``_MOST_LIMITS`` ways are searched."""
        ways, _ = self._ways()

        def grows(way: Growth) -> bool:
            return bool((way.at(z[None, :]) > 0).any())

        grow = [j for j, way in enumerate(ways) if grows(way)]
        # (first what shows that there is none)
        near = [
            j for j in grow[:_MOST_LIMITS] if self._least_beside(j, z) <= crit
        ]
        if not near and len(grow) <= _MOST_LIMITS:
            return np.inf
        for j in near:
            if self._limit_on(j) <= crit:
                return self._limit_on(j)
        if len(grow) + len(ways) > _MOST_LIMITS:
            return np.nan
        # The limit can be on one way and then on another, which a search
        # from the fit need not come to; and a group with no failure can fall
        # on the first, where it grows on the second alone
        alone = [self._limit_on(k) for k in range(len(ways))]
        for k in np.argsort(alone)[:3].tolist():
            for j in near:
                way = ways[k].then(ways[j])
                if alone[k] > crit or not grows(way):
                    continue
                if self._limit_on(k, j) <= crit:
                    return self._limit_on(k, j)
        return np.nan

    def _beside_the_shares(self, rows: npt.NDArray, event: Any) -> Any:
        """``lr_curve`` for the incidence of ``event`` where the region
        holds hazards of any size of some of the groups alone: the wider of
        what the search finds and of the incidence there
        (:meth:`_share_ends`)."""

        def curve(
            model: Any,
            region: Any,
            on: str,
            est: npt.NDArray,
            value_at: Any,
            alpha_ci: float,
            bound: str,
        ) -> npt.NDArray:
            two = bound == "two-sided"
            out = np.array(
                lr_curve(model, region, on, est, value_at, alpha_ci, bound)
            )
            crit = float(chi2.ppf(1 - (1 if two else 2) * alpha_ci, 1))
            k = list(self.causes).index(event)
            known = True
            for z in np.unique(rows, axis=0):
                # (an incidence of 0, at age 0 or a frailty of 0, is that)
                at = np.all(rows == z, axis=1) & (est > 0)
                ends = self._share_ends(z, k, crit)
                if ends is None:
                    known = False
                    continue
                if two or bound == "lower":
                    low = out[at, 0] if two else out[at]
                    out[(at, 0) if two else at] = np.fmin(low, ends[0])
                if two or bound == "upper":
                    high = out[at, 1] if two else out[at]
                    out[(at, 1) if two else at] = np.fmax(high, ends[1])
            self._warn_open_region(
                self._open_at(rows, alpha_ci, bound).deviance,
                (
                    "The bounds on the incidence take that in."
                    if known
                    else "The bounds on the incidence are those that the "
                    "search found, and can be too narrow."
                ),
            )
            return out

        return curve

    def _share_ends(
        self, z: npt.NDArray, k: int, crit: float
    ) -> tuple[float, float] | None:
        """The least and the greatest share of cause ``k`` among the failures
        at the covariates ``z``, over the hazards without bound there of some
        of the groups (:meth:`_ways`) whose deviance is no more than
        ``crit``: a unit there fails at once, and its incidence at any age is
        that share. ``None`` where it is not worked out."""
        ways, _ = self._ways()
        lik, at = self._data("Likelihood-ratio"), z[None, :]
        shapes = [len(part.dist.parameter_names) > 1 for part in lik.parts]
        ends: list[tuple[float, float] | None] = []
        for j, way in enumerate(ways):
            rates = way.at(at)[:, 0]
            if not rates.max() > 0 or self._limit_on(j) > crit:
                continue
            rate = way.at(lik.Z)
            if rates[k] <= 0:
                ends.append((0.0, 0.0))
            elif not any(shapes):
                ends.append(self._share_of_rates(z, k, crit, rate, rates))
            elif sum(shapes) >= len(shapes) - 1:
                ends.append(self._share_of_shapes(k, crit, rate, rates))
            else:
                return None
        known = [pair for pair in ends if pair is not None]
        if len(known) < max(len(ends), 1):
            return None
        return min(low for low, _ in known), max(high for _, high in known)

    def _share_of_rates(
        self,
        z: npt.NDArray,
        k: int,
        crit: float,
        rate: npt.NDArray,
        rates: npt.NDArray,
    ) -> tuple[float, float]:
        """:meth:`_share_ends` on one way, of Exponential causes: those whose
        hazard at ``z`` grows fastest share the failures as their hazards
        there do. By the profile of the log odds of cause ``k``, its rate
        worked out from them."""
        lik = self._data("Likelihood-ratio")
        fastest = np.flatnonzero(rates > rates.max() - 1e-7).tolist()
        if fastest == [k]:
            return 1.0, 1.0
        if k not in fastest:
            return 0.0, 0.0
        xp = AUTOGRAD_OPS.np

        def log_hazard_at(u: Any, j: int) -> Any:
            part = lik.parts[j]
            return u[part.base.start] + xp.dot(z[part.kept], u[part.coef])

        def odds(u: Any) -> Any:
            others = [log_hazard_at(u, j) for j in fastest if j != k]
            return log_hazard_at(u, k) - xp.log(
                xp.sum(xp.exp(xp.array(others)))
            )

        own = np.arange(lik.size) == lik.parts[k].base.start
        _, fit = self._on_search_scale()
        _, best = self._least_from(
            [np.r_[fit[:-1], theta] for theta in (fit[-1], *np.log(_THETAS))],
            rate,
        )
        middle = float(odds(best))

        def side(direction: float) -> float:
            place = best

            def above(psi: float) -> float:
                nonlocal place
                deviance, place = self._least_from(
                    [place], rate, tied=lambda u: u + own * (psi - odds(u))
                )
                return deviance - crit

            inside, step = middle, 1.0
            while above(middle + direction * step) < 0:
                inside, step = middle + direction * step, 2 * step
                if step > _FAR_ODDS:
                    return direction * np.inf
            ends = sorted((inside, middle + direction * step))
            if above(inside) >= 0:
                return inside
            return float(brentq(above, *ends, xtol=1e-7))

        return float(expit(side(-1.0))), float(expit(side(1.0)))

    def _share_of_shapes(
        self,
        k: int,
        crit: float,
        rate: npt.NDArray,
        rates: npt.NDArray,
    ) -> tuple[float, float] | None:
        """:meth:`_share_ends` on one way, where no two causes are
        Exponentials (docs/proofs/frailty.rst, Theorem 24): the age of
        the failure goes to 0, and there the cause with the largest rate
        for its shape, ``rate / beta``, has all of them. So the share is 0
        or 1, and either is an end where the parameters that make it so are
        within the level; where both are, the way from one to the other is
        too. ``None`` where more than one other cause is before it."""
        lik = self._data("Likelihood-ratio")
        shape = [
            part.base.start + 1 if len(part.dist.parameter_names) > 1 else None
            for part in lik.parts
        ]
        _, fit = self._on_search_scale()
        starts = [
            np.r_[fit[:-1], theta] for theta in (fit[-1], *np.log(_THETAS))
        ]
        _, best = self._least_from(starts, rate)

        def pace(u: Any, j: int) -> Any:
            at = shape[j]
            return np.log(rates[j]) - (0.0 if at is None else u[at])

        others = [j for j in range(len(rates)) if j != k and rates[j] > 0]
        first = [pace(best, k) > pace(best, j) for j in others]
        low, high = float(all(first)), float(all(first))
        if len(first) - sum(first) > 1:
            return None
        for j, ahead in zip(others, first):
            if low == 0 and high == 1:
                break
            if ahead and not all(first):
                continue
            # The least with the two at one pace: cause k's place is then on
            # either side of it
            place = shape[k] if shape[k] is not None else shape[j]
            other = j if place == shape[k] else k
            own = np.arange(lik.size) == place
            to = np.log(rates[k if place == shape[k] else j])

            def level_with(
                u: Any, own: Any = own, to: Any = to, at: Any = (place, other)
            ) -> Any:
                return u + own * (to - pace(u, at[1]) - u[at[0]])

            deviance, there = self._least_from([best], rate, tied=level_with)
            if deviance <= crit:
                if any(pace(there, k) < pace(there, i) - 1e-9 for i in others):
                    return None
                low, high = 0.0, 1.0
        return low, high

    def _open_lr_curve(
        self,
        model: Any,
        region: Any,
        on: str,
        est: npt.NDArray,
        value_at: Any,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """``lr_curve`` where the region holds hazards of any size: the
        cumulative hazard has no upper bound, its lower one is searched
        for, and an incidence, whose extreme is somewhere on the way to
        that limit or in it, has none (``nan``)."""
        certain = (est == 0) | (est == (1.0 if on == "cif" else np.inf))
        two = bound == "two-sided"
        # (the side of ``on`` the hazards' limit is on, and its value)
        limit = {"Hf": np.inf, "ff": 1.0, "sf": 0.0, "cif": np.nan}[on]
        closed = "upper" if on == "sf" else "lower"
        if on == "cif":
            at = est
            far = np.where(certain, est, limit)
            near = far
        else:
            at = {"Hf": est, "ff": -np.expm1(-est), "sf": np.exp(-est)}[on]
            far = np.where(certain, at, limit)
            near = at
            if two or bound == closed:
                level = alpha_ci / 2 if two else alpha_ci
                near = np.ravel(
                    lr_curve(model, region, on, est, value_at, level, closed)
                )
        if not two:
            return near if bound == closed else far
        ends = (far, near) if on == "sf" else (near, far)
        return np.column_stack(ends)

    def _cluster_bootstrap(self) -> Any:
        """The cluster bootstrap's refits (``_frailty_bounds``), kept."""
        lik = self._data("Bootstrap")
        if self.maximum == "no finite maximum":
            raise ValueError(
                "Bootstrap bounds need a finite maximum of the likelihood, "
                "and this fit has none (as it warned): act on the fit's "
                "warning and refit."
            )
        places = self._coefficient_positions()

        def lost(rows: npt.NDArray) -> npt.NDArray:
            """The parameters a resample may have no estimate of: every
            one of a cause with no failure in it, and the coefficients of
            a column all 0 in it."""
            out = np.zeros(self.params.size, dtype=bool)
            out[places[:, np.all(lik.Z[rows] == 0, axis=0)]] = True
            for k in range(len(self.causes)):
                if not np.any(lik.cause[rows] == k):
                    out[self._positions(k)] = True
            return out

        def refit(rows: npt.NDArray, labels: npt.NDArray) -> _Refit:
            return self._refit(lik, rows, labels)

        return refit_bounds(self, lik.n, lik.inv, refit, lost)

    def _positions(self, k: int) -> npt.NDArray:
        """Where cause ``k``'s parameters are in ``params``."""
        sizes = [
            len(d.parameter_names) + self._n_covariates
            for d in self.distributions
        ]
        start = sum(sizes[:k])
        return np.arange(start, start + sizes[k])

    def _refit(
        self, lik: Likelihood, rows: npt.NDArray, labels: npt.NDArray
    ) -> _Refit:
        """The model fitted again to the rows ``rows``, grouped as
        ``labels``."""
        cause = lik.cause[rows]
        present = [k for k in range(len(self.causes)) if np.any(cause == k)]
        missing = tuple(
            c for k, c in enumerate(self.causes) if k not in present
        )
        if not present:
            raise ValueError("the resample has no failure")
        number = np.full(len(self.causes) + 1, -1)  # (the last: censored)
        number[present] = np.arange(len(present))
        fitted = _fit_rows(
            Rows(
                lik.x[rows],
                number[cause],
                lik.n[rows],
                lik.Z[rows],
                labels,
                None if lik.tl is None else lik.tl[rows],
                list(range(int(labels.max()) + 1)),
                self.entry_selects,
            ),
            [self.causes[k] for k in present],
            [self.distributions[k] for k in present],
            # (from the fit's own start, as the model was fitted)
            None if missing else self._init,
            None,
        )
        vector = np.full(self.params.size, np.nan)
        at = np.concatenate([self._positions(k) for k in present])
        vector[np.r_[at, self.params.size - 1]] = fitted.params
        return _Refit(
            fitted,
            missing,
            "no finite maximum" if missing else fitted.maximum,
            vector,
        )

    def _bootstrap_interval(
        self,
        method: str,
        value: Any,
        estimate: npt.NDArray,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        names: list | None = None,
        points: list | None = None,
    ) -> npt.NDArray:
        """The ``method`` interval of ``value(refit)`` over the cluster
        bootstrap's refits, with its warnings: of the parameters ``names``,
        or of a function at the ``points`` a warning names."""
        rb = self._cluster_bootstrap()
        fits = rb.refits(n_boot, random_state)
        fits.warn(
            advice="treat the bounds as rough, and compare them with "
            "method='lr'"
        )
        if names is not None:
            gone = sum(
                bool(np.isnan(np.asarray(value(f))).any()) for f in fits.fits
            )
            if gone:
                warnings.warn(
                    f"{gone} of the {len(fits.fits)} bootstrap refits had "
                    f"no failure (or no unit) that says anything of "
                    f"{names[0]!r}: its bound is from the others, "
                    "conditional on its being estimable. Use method='lr', "
                    "which needs no refits.",
                    UserWarning,
                    stacklevel=caller_stacklevel(),
                )
        return np.asarray(
            rb.interval(
                method,
                value,
                estimate,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                fits,
                names=points if names is None else names,
            ),
            dtype=float,
        )

    # -- reports -----------------------------------------------------------

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """The parameter table: each cause's baseline parameters and
        coefficients, then ``theta``, with standard errors and two-sided
        ``1 - alpha_ci`` Wald intervals (those of :meth:`param_cb`), and
        for a coefficient the hazard ratio given the frailty,
        ``exp(coef)``, ``z`` and ``p``. The index is ``(cause, part,
        name)``, with ``"all"`` for ``theta``, which is every cause's.

        Examples
        --------
        >>> from surpyval import CompetingRisksFrailty
        >>> x = [2, 5, 3, 8, 1, 2, 9, 6, 4, 7, 12, 10]
        >>> e = ["a", "b", "a", None, "a", "b", "b", None, "a", "b", None, "a"]
        >>> lot = [1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4]
        >>> model = CompetingRisksFrailty.fit(x, None, e, groups=lot)
        >>> list(model.summary().index)[-1]
        ('all', 'frailty', 'theta')
        """
        import pandas as pd

        from surpyval.univariate.regression._summary import coefficient_table

        check_alpha_ci(alpha_ci)
        se = np.full(self.params.shape, np.nan)
        if self._covariance is not None:
            with np.errstate(all="ignore"):
                se = self.standard_errors()
        table = coefficient_table(
            self.parameter_names, self.params, se, alpha_ci
        )
        level = f"{100 * (1 - alpha_ci):g}%"
        coef = set(self._coefficient_positions().ravel().tolist())
        for j, name in enumerate(self.parameter_names):
            if j in coef:
                continue
            table.iloc[j, [1, 5, 6, 7, 8]] = np.nan
            if np.isfinite(se[j]):
                with ignoring_warnings():
                    table.loc[
                        name, ["coef lower " + level, "coef upper " + level]
                    ] = self.param_cb(name, alpha_ci)
        index = []
        for k, cause in enumerate(self.causes):
            index += [
                (
                    cause,
                    "coefficients" if j in coef else "baseline",
                    self.parameter_names[j].split(": ", 1)[-1],
                )
                for j in self._positions(k)
            ]
        index.append(("all", "frailty", "theta"))
        table.index = pd.MultiIndex.from_tuples(
            index, names=["cause", "part", "name"]
        )
        return table

    def __repr__(self) -> str:
        baselines = ", ".join(
            f"{k}: {d.name}" for k, d in zip(self.causes, self.distributions)
        )
        columns = self.parameter_names[
            len(self.distributions[0].parameter_names) :
        ][: self._n_covariates]
        out = (
            "Competing Risks Shared-Frailty Regression SurPyval Model"
            "\n========================================================"
            f"\nCauses              : {list(self.causes)}"
            f"\nBaselines           : {baselines}"
            "\nCovariates          : "
            + (", ".join(c.split(": ", 1)[-1] for c in columns) or "none")
            + "\nFrailty             : gamma, on every cause "
            f"(mean 1, variance theta = {self.theta:.4g})"
            f"\nGroups              : {self.n_groups}"
            f"  (observations {self.n_obs}, failures {self.n_events})"
        )
        if self.entry_selects is not None:
            out += (
                f"\nDelayed entry       : entry_selects="
                f"{self.entry_selects!r}, assumed of the sampling:"
                f"\n                      {ENTRY_SELECTS[self.entry_selects]}"
            )
        if self.maximum == "local maximum":
            out += local_line(self)
        return out + maximum_line(self)

    # -- saving ------------------------------------------------------------

    def to_dict(self) -> dict:
        """The fitted model as a plain, JSON-serialisable dict: its
        parameters, their covariance, the groups' posterior frailties and
        the likelihood, without the data. The restored model predicts and
        has the Wald bounds.

        Examples
        --------
        >>> import surpyval
        >>> from surpyval import CompetingRisksFrailty
        >>> x = [2, 5, 3, 8, 1, 2, 9, 6, 4, 7, 12, 10]
        >>> e = ["a", "b", "a", None, "a", "b", "b", None, "a", "b", None, "a"]
        >>> lot = [1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4]
        >>> model = CompetingRisksFrailty.fit(x, None, e, groups=lot)
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool(restored.cif(5, event="a") == model.cif(5, event="a"))
        True
        """
        out: dict[str, Any] = {
            "model": "CompetingRisksFrailty",
            "causes": to_native(list(self.causes)),
            "distributions": [d.name for d in self.distributions],
            "params": self.params.tolist(),
            "parameter_names": list(self.parameter_names),
            "n_covariates": int(self._n_covariates),
            "group_labels": to_native(list(self.frailties)),
            "frailties": [float(u) for u in self.frailties.values()],
            "n_groups": int(self.n_groups),
            "n_obs": int(self.n_obs),
            "n_events": int(self.n_events),
            "k": int(self.k),
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self._neg_ll is not None:
            out["_neg_ll"] = float(self._neg_ll)
        if self._ic_n is not None:
            out["ic_n"] = float(self._ic_n)
        if self._covariance is not None:
            out["covariance"] = np.asarray(self._covariance).tolist()
        if self.entry_selects is not None:
            out["entry_selects"] = self.entry_selects
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CompetingRisksFrailty:
        """Rebuild a model from a :meth:`to_dict` dictionary."""
        import surpyval

        require_model_tag(
            model_dict,
            "CompetingRisksFrailty",
            "a competing-risks shared-frailty regression",
        )
        out = cls()
        out.causes = [label_from_native(k) for k in model_dict["causes"]]
        out.distributions = _cause_distributions(
            {
                k: getattr(surpyval, name, None)
                for k, name in zip(out.causes, model_dict["distributions"])
            },
            out.causes,
        )
        out._n_covariates = int(model_dict["n_covariates"])
        out.parameter_names = list(model_dict["parameter_names"])
        out._set_params(np.array(model_dict["params"], dtype=float))
        labels = [label_from_native(g) for g in model_dict["group_labels"]]
        out.frailties = dict(zip(labels, map(float, model_dict["frailties"])))
        out.n_groups = int(model_dict["n_groups"])
        out.n_obs = int(model_dict["n_obs"])
        out.n_events = int(model_dict["n_events"])
        out.k = int(model_dict["k"])
        nll = model_dict.get("_neg_ll")
        out._neg_ll = None if nll is None else float(nll)  # type: ignore
        out._ic_n = cls._restored_ic_n(model_dict)
        cov = model_dict.get("covariance")
        out._covariance = None if cov is None else np.array(cov, dtype=float)
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        selects = model_dict.get("entry_selects")
        if selects is not None and selects not in ENTRY_SELECTS:
            raise ValueError(
                "'entry_selects' of a saved model must be 'groups' or "
                f"'units'; got {selects!r}."
            )
        out.entry_selects = selects
        restore_covariate_meta(out, model_dict)
        return out

    # -- fitting -----------------------------------------------------------

    @classmethod
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    @covariates_optional
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: Any,
        e: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        groups: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | float | None = None,
        entry_selects: str | None = None,
        distribution: Any = Weibull,
        init: npt.ArrayLike | None = None,
    ) -> CompetingRisksFrailty:
        r"""
        Fit every cause's hazard and the variance of the frailty together,
        by maximum likelihood with the frailties integrated out.

        Parameters
        ----------
        x : array_like
            Failure or censoring times.
        Z : array_like, DataFrame or None
            The covariates, one row per observation, the same for every
            cause (each cause has coefficients of its own); ``None`` for
            none. Rows with a missing covariate are dropped, with a
            warning.
        e : array_like
            The cause of each failure: any hashable labels; ``None`` (or
            ``NaN``) for a right-censored row. A failure whose cause is
            not known (a masked cause) is refused.
        c : array_like, optional
            0 for a failure and 1 for a right-censored row, taken from
            ``e`` if not given. Left- and interval-censored rows are
            refused.
        n : array_like, optional
            The number of units in each row, all of the row's group.
            Default 1.
        groups : array_like
            The group of each row, required: the units of a group share
            one frailty. Rows with a missing label are dropped, with a
            warning. (Not ``i``, which is a unit's own id in SurPyval's
            data; ``WeibullFrailty`` and ``CoxFrailty`` name it the same.)
        tl : array_like or float, optional
            Delayed entry (left truncation): the time each row came under
            observation, having not failed from any cause before.
        entry_selects : {"groups", "units"}, optional
            How the rows with delayed entry were sampled, which the data
            cannot show and the estimates depend on, as for
            ``WeibullFrailty.fit``. ``"groups"`` (the default with ``tl``):
            a group is in the data because all its units had survived to
            entry, so its frailty tends to be low. ``"units"``: the groups
            are in the data whatever became of their units, and each row
            is a unit picked among those alive at its ``tl``. Refused
            without ``tl``; kept and printed by the model.
        distribution : distribution or dict, optional
            The baseline of every cause (default ``Weibull``), or a
            ``{cause: distribution}`` dict: Weibull, Exponential, Gamma,
            LogNormal or LogLogistic.
        init : array_like, optional
            A start for the search, in the order of ``parameter_names``.

        Returns
        -------
        CompetingRisksFrailty
            The fitted model.

        Notes
        -----
        A group with ``D`` failures, from any cause, whose rows have
        all-cause cumulative hazards adding to ``H`` at ``u = 1``,
        contributes the failures' log hazards and :math:`\log E[u^D
        e^{-uH}]`, which for the gamma frailty is a closed form. The
        causes' parameters meet in that term, so they are not fitted one
        cause at a time.

        **What the frailty rests on.** ``theta`` is learned from the units
        of a group failing together. Groups of one unit show no such
        thing: ``theta`` is then told only from the shape of the hazards,
        as the baseline and proportional hazards are taken to hold
        exactly, and the fit warns so. A frailty common to the causes
        makes them dependent: given the group they are taken as
        independent, which, as in any competing-risks data, these cannot
        check.

        **No frailty.** ``theta = 0`` is the edge of its space: the model
        is then ``ParametricCompetingRisksRegression``, a regression per
        cause. A fit that ends there warns, reports ``theta`` as 0, and
        gives no standard error for it. Test ``theta = 0`` by the
        likelihood ratio, ``2 * (without.neg_ll() - model.neg_ll())``,
        whose p-value is half of the :math:`\chi^2_1` one (Self and Liang
        1987).

        **Data with no best fit.** A covariate that separates the failures
        from one cause from all the other units, or failures from one cause
        that are all at one age with no unit running on past it, are refused
        (``NoFiniteMaximumError``, a ``ValueError``), naming the cause: the
        likelihood keeps increasing as that cause's parameters run off. With
        ``entry_selects="groups"`` a unit that entered late does not count
        towards the first, as the likelihood can then have a maximum.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CompetingRisksFrailty
        >>> rng = np.random.default_rng(5)
        >>> site = np.repeat(np.arange(60), 6)
        >>> u = rng.gamma(2.0, 0.5, 60)[site]
        >>> Z = rng.binomial(1, 0.5, (360, 1)).astype(float)
        >>> wear = 10 * (rng.exponential(size=360)
        ...              / (u * np.exp(0.7 * Z[:, 0]))) ** 0.5
        >>> damage = 20 * rng.exponential(size=360) / u
        >>> x = np.minimum(wear, damage)
        >>> e = np.where(wear < damage, "wear", "damage")
        >>> model = CompetingRisksFrailty.fit(x, Z, e, groups=site)
        >>> model.beta.shape
        (2, 1)
        >>> bool(model.theta > 0)
        True

        An exponential baseline for the damage:

        >>> from surpyval import Exponential, Weibull
        >>> mixed = CompetingRisksFrailty.fit(
        ...     x, Z, e, groups=site,
        ...     distribution={"wear": Weibull, "damage": Exponential})
        >>> mixed.parameter_names[:2]
        ['damage: failure_rate', 'damage: coef_0']
        """
        if groups is None:
            raise ValueError(
                "groups is required: the group (site, lot, patient) of each "
                "row, whose units share a frailty. Without groups use "
                "ParametricCompetingRisksRegression."
            )
        if e is None:
            raise ValueError(
                "e is required: the cause of each failure, None for a "
                "censored row. For one cause use WeibullFrailty."
            )
        rows, causes = _read(x, Z, e, c, n, groups, tl, entry_selects)
        out = _fit_rows(
            rows,
            causes,
            _cause_distributions(distribution, causes),
            init,
            fit_columns(),
        )
        out._init = init
        return out

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        e_col: str,
        group_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | float | None = None,
        formula: str | None = None,
        entry_selects: str | None = None,
        distribution: Any = Weibull,
        init: npt.ArrayLike | None = None,
    ) -> CompetingRisksFrailty:
        """
        Fit from the columns of a :class:`pandas.DataFrame`: the time, the
        cause (blank for a censored row) and the group, the covariates by
        ``Z_cols`` or a ``formula`` (or neither), and the censoring flag,
        count and entry time where there are such columns. The rest is
        :meth:`fit`'s.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import CompetingRisksFrailty
        >>> df = pd.DataFrame({
        ...     "hours": [2, 5, 3, 8, 1, 2, 9, 6, 4, 7, 12, 10],
        ...     "cause": ["a", "b", "a", None, "a", "b", "b", None, "a",
        ...               "b", None, "a"],
        ...     "lot": [1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4],
        ...     "load": [1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]})
        >>> model = CompetingRisksFrailty.fit_from_df(
        ...     df, "hours", "cause", "lot", Z_cols="load")
        >>> model.parameter_names[:3]
        ['a: alpha', 'a: beta', 'a: load']
        """
        return fit_from_columns(
            cls,
            locals(),
            read={"e_col": cause_column},
            to={"group_col": "groups"},
            design=True,
            optional=True,
        )


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------


@dataclass
class Rows:
    """The checked rows of a fit: each one's time, the number of its cause
    (-1 censored), count, covariates, group (an index into ``labels``) and
    entry."""

    x: npt.NDArray
    cause: npt.NDArray
    n: npt.NDArray
    Z: npt.NDArray
    inv: npt.NDArray
    tl: npt.NDArray | None
    labels: list
    entry_selects: str | None

    def truncation(self) -> npt.NDArray | None:
        """Each row's window, ``None`` where no row has an entry."""
        if self.tl is None:
            return None
        return np.column_stack([self.tl, np.full(self.tl.size, np.inf)])


def _read(
    x: Any, Z: Any, e: Any, c: Any, n: Any, groups: Any, tl: Any, selects: Any
) -> tuple[Rows, list]:
    """The rows of :meth:`CompetingRisksFrailty.fit`, checked and in the
    order the fit runs in, and the causes in them."""
    if tl is not None and np.ndim(tl) > 1:
        raise ValueError(
            "CompetingRisksFrailty takes delayed entry only, as a "
            "one-dimensional tl of entry times, one per row."
        )
    e, c = resolve_cr_censoring(e, c, x)
    x, c, n, t = xcnt_handler(x, c, n, tl=tl, group_and_sort=False)
    _refuse_windows(x, c)
    check_e_and_x(e, x)
    e = check_c_and_e(c, e)
    causes = ordered_labels(e)
    if not causes:
        raise ValueError(
            "No row has failed: every one is censored. At least one failure "
            "(c=0, with its cause in e) is required."
        )
    cause = np.full(x.size, -1)
    for k, label in enumerate(causes):
        cause[label_mask(e, label)] = k
    # Sorted by cause first: ``grouped_rows``'s sort is stable, so rows
    # alike but for their cause have one order too, however they are given
    first = np.argsort(cause, kind="stable")
    labels = np.empty(np.size(np.asarray(groups, dtype=object)), dtype=object)
    labels[:] = np.asarray(groups, dtype=object).ravel().tolist()
    if labels.size != x.size:
        raise ValueError(
            f"'groups' has {labels.size} label(s) but there are {x.size} "
            "rows; give one group label per row."
        )
    if Z is not None:
        Z = np.asarray(Z, dtype=float)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        from surpyval.utils import check_covariate_rows

        check_covariate_rows(Z, x.size)
        Z = Z[first]
    held = grouped_rows(
        x[first],
        Z,
        np.asarray(c)[first],
        np.asarray(n)[first],
        labels[first],
        None if tl is None else np.asarray(t, dtype=float)[first, 0],
        selects,
        exact_only=True,
        one_group=True,
    )
    cause = cause[first][held.given]
    # (a cause whose failures were all on rows left out is not in the data)
    left = [k for k in range(len(causes)) if np.any(cause == k)]
    number = np.full(len(causes) + 1, -1)  # (the last: censored)
    number[left] = np.arange(len(left))
    return (
        Rows(
            held.x,
            number[cause],
            held.w,
            np.zeros((held.x.size, 0)) if held.Z is None else held.Z,
            held.inv,
            held.tl,
            list(held.labels),
            held.entry_selects,
        ),
        [causes[k] for k in left],
    )


def _starts(rows: Rows, causes: list, dists: list, kept: list) -> npt.NDArray:
    """Where the search starts: each cause's baseline fitted alone (or a
    guess, where that alone has no maximum), no covariate effects and a
    frailty variance of one half. A cause whose failures one age explains
    is refused there."""
    out: list = []
    for k, (cause, dist) in enumerate(zip(causes, dists)):
        flags = np.where(rows.cause == k, 0, 1)
        own = SurpyvalData(
            rows.x, flags, rows.n, rows.truncation(), group_and_sort=True
        )
        try:
            with ignoring_warnings(), refused_in(f"cause {cause!r}"):
                start = baseline_start(
                    dist, own, refusal_wanted(), words=WORDS
                ).params
        except NoFiniteMaximumError:
            raise
        except ValueError as err:
            raise ValueError(
                f"The {dist.name} baseline of cause {cause!r} cannot be "
                f"fitted to its {int(np.sum(flags == 0))} failure row(s): "
                f"{err}"
            ) from err
        out += [*np.asarray(start, dtype=float), *np.zeros(kept[k].size)]
    return np.array([*out, 0.5])


def _refuse_separated(
    rows: Rows, causes: list, dists: list, kept: list, names: list
) -> None:
    """Refuse covariates that separate a cause's failures from the other
    units (:mod:`._no_maximum`). ``names`` are the coefficients', a list for
    each cause.

    Given the group's frailty ``u`` a row's factor rises, or stays, along
    the direction that module describes, whatever ``u`` is, and so does the
    average over ``u``. Where a group is divided by its chance of being
    kept (``entry_selects="groups"``) that chance moves too, as its units
    that entered late do: they are held still."""
    still = None
    if rows.tl is not None and rows.entry_selects == "groups":
        still = rows.tl > 0
    for k, (cause, dist) in enumerate(zip(causes, dists)):
        refuse_separated_cause(
            cause,
            dist,
            rows.x,
            np.where(rows.cause == k, rows.x, np.inf),
            rows.Z[:, kept[k].astype(int)],
            rows.n,
            [names[k][j] for j in kept[k].astype(int)],
            origin_entry(PROPORTIONAL_HAZARD, dist) is not None,
            still,
        )


def _fit_rows(
    rows: Rows,
    causes: list,
    dists: list,
    init: Any,
    columns: list | None,
) -> CompetingRisksFrailty:
    """The maximum of the marginal likelihood of ``rows``."""
    p, n_causes = rows.Z.shape[1], len(causes)
    flags = np.where(rows.cause >= 0, 0, 1)
    data = SurpyvalData(
        rows.x, flags, rows.n, rows.truncation(), group_and_sort=False
    )
    kept = []
    with collect_aliased() as found:
        for dist in dists:
            fitter = SimpleNamespace(dist=dist, name="CompetingRisksFrailty")
            check_baseline_support(fitter, data)
            names = {f"coef_{j}": j for j in range(p)}
            out = alias_coefficients(
                fitter, PROPORTIONAL_HAZARD, rows.Z, rows.n, {}, names
            )
            held = getattr(out, "aliased", ())
            kept.append(
                np.array([j for n, j in names.items() if n not in held])
            )
    warn_collected(found, "in the hazard of each cause")
    lik = Likelihood(
        rows.x,
        rows.cause,
        rows.n,
        rows.Z,
        rows.inv,
        rows.tl,
        rows.entry_selects == "units",
        dists,
        kept,
    )
    if not np.any(np.bincount(rows.inv, weights=rows.n) > 1):
        warnings.warn(
            f"Each of the {lik.n_groups} groups has one unit, so no two "
            "units show how alike a group's are: theta is told only from "
            "the shape of the hazards, and holds only as far as the "
            "baselines and proportional hazards do. Use "
            "ParametricCompetingRisksRegression, or give the groups that "
            "units share.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    model = CompetingRisksFrailty()
    model.causes, model.distributions = list(causes), list(dists)
    model._n_covariates = p
    model.parameter_names = model._names(columns)
    _refuse_separated(
        rows,
        causes,
        dists,
        kept,
        [
            coefficient_names(p, columns, list(dist.parameter_names))
            for dist in dists
        ],
    )
    # Where the likelihood's vector (without the aliased coefficients) is
    # in ``params``
    free = np.concatenate(
        [
            np.r_[
                model._positions(k)[: len(dist.parameter_names)],
                model._coefficient_positions()[k][kept[k].astype(int)],
            ]
            for k, dist in enumerate(dists)
        ]
        + [[sum(len(d.parameter_names) for d in dists) + n_causes * p]]
    ).astype(int)
    if init is None:
        start = _starts(rows, causes, dists, kept)
    else:
        given = np.asarray(init, dtype=float).ravel()
        if given.size != len(model.parameter_names):
            raise ValueError(
                f"init has {given.size} value(s) but the model has "
                f"{len(model.parameter_names)} parameters: "
                f"{model.parameter_names}."
            )
        start = given[free]
        bad = lik.positive() & ~(start > 0)
        if np.any(bad) or not np.all(np.isfinite(start)):
            raise ValueError(
                "init must be finite, and above 0 for the baselines' "
                f"positive parameters and theta; got {given.tolist()}."
            )
    tied = None
    if refusal_wanted() and rows.tl is None:
        tied = _tied(rows, dists)
    if tied is None and lik.levels_off and not estimates_only_active():
        found_at, proof = _late(lik, start, rows), Ceiling(None)
    elif tied is None:
        found_at = _maximise(lik, start, rows)
        proof = _prove(lik, found_at)
    else:
        found_at = _ordinary(lik, start, rows, tied)
        proof = Ceiling(None)
    if proof.better is not None:
        # There is a higher peak: up that one
        t, parts, _ = proof.better
        there = np.concatenate([np.r_[p, b] for p, b in parts])
        other = _maximise(lik, np.r_[there, max(t, 1e-6)], rows)
        if (
            other["maximum"] in PASSED_CHECKS
            and other["neg_ll"] < found_at["neg_ll"]
        ):
            found_at, proof = other, _prove(lik, other)
    looked = False
    if (
        found_at["theta_zero"]
        and found_at["maximum"] in PASSED_CHECKS
        and proof.gap is None
        and not estimates_only_active()
    ):
        theta = looks_again("gamma", rows.x.size, lik.n_groups)
        if theta is not None:
            looked = True
            higher = _higher_from(lik, found_at, theta, rows)
            if higher is not None:
                found_at, proof = higher, _prove(lik, higher)
    at, theta_zero = found_at["at"], found_at["theta_zero"]
    params = expand(at, free, len(model.parameter_names))
    model._set_params(params)
    cov = found_at["covariance"]
    if cov is not None:
        full = np.full((params.size, params.size), np.nan)
        full[np.ix_(free, free)] = cov
        cov = full
    model._covariance = cov
    if theta_zero:
        local = found_at["maximum"] == "local maximum"
        proven = proof.gap is not None
        tried = what_was_tried(found_at["maximum"], proven, looked)
        warn_boundary("gamma", lik.n_groups, local, tried)
    else:
        warn_large_variance(float(at[-1]), found_at["maximum"])
    model.frailties = {
        label: float(u)
        for label, u in zip(rows.labels, lik.posterior_means(at))
    }
    model.entry_selects = rows.entry_selects
    model.n_groups = lik.n_groups
    model.n_obs = int(rows.x.size)
    model.n_events = int(np.sum(rows.cause >= 0))
    model.k = int(free.size)
    model._neg_ll = found_at["neg_ll"]
    model._ic_n = float(np.sum(rows.n[rows.cause >= 0]))
    model.maximum = found_at["maximum"]
    if proof.gap is not None:
        model.maximum = reached(True, proven=True)
        model.maximum_gap = proof.gap
    model._lik = lik
    return model


def _tied(rows: Rows, dists: list) -> "tuple[str, str] | None":
    """What to say of failures that are all together at the last age of
    their groups, where every cause's baseline is a Weibull: there is then no
    maximum (``_variance_proof.tied_words``). ``None`` of other data."""
    if not all(proven_name(dist) == "Weibull" for dist in dists):
        return None
    return tied_words(
        rows.x,
        rows.cause >= 0,
        rows.n,
        rows.inv,
        "gamma",
        "else use baselines with no shape of their own, such as the "
        "Exponential",
    )


def _ordinary(
    lik: Likelihood, start: npt.NDArray, rows: Rows, tied: "tuple[str, str]"
) -> dict:
    """:func:`_maximise` from the highest ordinary peak of a likelihood that
    ``tied`` says has no highest point; refused where it has none."""
    positive = lik.positive()
    at = variances("gamma")
    found = ordinary_peak(
        _on_the_search_scale(lik),
        lambda u: _maximise(
            lik,
            np.where(positive, np.exp(np.where(positive, u, 0.0)), u),
            rows,
        ),
        lambda one: (one["maximum"], one["neg_ll"], float(one["at"][-1])),
        np.where(positive, np.log(np.where(positive, start, 1.0)), start)[:-1],
        np.log(at),
        np.asarray(_floor(lik, rows))[:-1],
        float(at[-1]),
    )
    if found is None:
        refuse_tied(tied)
    warn_ordinary(*tied)
    return {**found, "maximum": "local maximum"}


def _prove(lik: Likelihood, found: dict, in_fit: bool = True) -> Ceiling:
    """Whether what a search ``found`` is proven to be the maximum
    (``regression.frailty._variance_proof``)."""
    if found["maximum"] not in PASSED_CHECKS or estimates_only_active():
        return Ceiling(None, reason="the fit does not pass its own checks")
    x = None
    if lik.tl is None or lik.by_unit:
        x = watched(
            lik.x, lik.tl, [proven_name(part.dist) for part in lik.parts]
        )
    if x is None:
        return Ceiling(None, reason="late entry")
    at = found["at"]
    return prove_gamma(
        x,
        lik.cause,
        lik.n,
        lik.Z,
        lik.inv,
        [
            Cause(
                proven_name(part.dist),
                at[part.base],
                at[part.coef],
                part.kept,
            )
            for part in lik.parts
        ],
        float(at[-1]),
        found["neg_ll"],
        in_fit,
    )


def _late(lik: Likelihood, start: npt.NDArray, rows: Rows) -> dict:
    """:func:`_maximise` where every group entered late: the likelihood can
    then be highest as the hazards grow without end
    (``frailty._late_groups``)."""

    def climb(at: npt.NDArray) -> Climbed:
        one = _maximise(lik, at, rows)
        return Climbed(
            one,
            one["maximum"],
            one["neg_ll"],
            one["ran_off"],
            partial(_at_an_end, lik, one["at"]),
        )

    def near() -> "list[Climbed]":
        out = []
        for theta in (0.05, 0.3, 0.9):
            try:
                out.append(climb(np.r_[start[:-1], theta]))
            except ValueError:
                continue
        return out

    names = [proven_name(part.dist) for part in lik.parts]

    def far() -> Climbed:
        at = np.array(first.found["at"], dtype=float)
        for part, name in zip(lik.parts, names):
            at[part.base] = with_raised_hazard(name, at[part.base])
        at[-1] = min(max(at[-1], 0.3), 0.9)
        return climb(at)

    with quiet_maximum_warnings(), ignoring_warnings():
        first = climb(start)
    found, maximum = settled(first, far if all(names) else None, near)
    if maximum not in (*PASSED_CHECKS, "local maximum") and not first.ran_off:
        found["say"]()
    return {**found, "maximum": maximum}


def _natural(positive: npt.NDArray, u: Any, ops: Any = AUTOGRAD_OPS) -> Any:
    """The natural parameters of those of the search's scale, which has the
    logs of the ``positive`` ones."""
    xp = ops.np
    return xp.array(
        [xp.exp(u[j]) if pos else u[j] for j, pos in enumerate(positive)]
    )


def _on_scale(lik: Likelihood, at: npt.NDArray) -> npt.NDArray:
    """Natural parameters on the search's scale."""
    out, positive = np.array(at, dtype=float), lik.positive()
    with np.errstate(divide="ignore"):
        out[positive] = np.log(out[positive])
    # (a variance of 0)
    out[-1] = max(out[-1], NO_FRAILTY)
    return out


def _on_the_search_scale(lik: Likelihood) -> Any:
    """The negative log-likelihood there, to be differentiated."""
    positive = lik.positive()

    def traced(u: npt.NDArray) -> Any:
        return lik.neg_ll(_natural(positive, u), AUTOGRAD_OPS)

    return traced


def _coefficients(lik: Likelihood) -> "list[tuple[int, int]]":
    """Where each coefficient is, and its column."""
    return [
        (part.coef.start + j, int(col))
        for part in lik.parts
        for j, col in enumerate(part.kept)
    ]


def _floor(lik: Likelihood, rows: Rows) -> Any:
    """The search's least unit for each parameter."""
    return coefficient_floor(lik.size, _coefficients(lik), rows.Z)


def _maximise(lik: Likelihood, start: npt.NDArray, rows: Rows) -> dict:
    """The maximum-likelihood search from ``start`` (natural parameters),
    and a warning where it did not reach a maximum. One that stopped short
    is not left below the fit without a frailty (#2368)."""
    found = _climb(lik, start, rows)
    if found["maximum"] == "unverified":
        for theta in (BESIDE_NONE, NEXT_TO_NONE):
            there = _without(lik, found, rows)
            if there is None:
                break
            try:
                other = _climb(lik, np.r_[there, theta], rows)
            except ValueError:
                # (it went to where the likelihood is not finite)
                continue
            if other["neg_ll"] < found["neg_ll"]:
                found = other
    found["say"]()
    return found


def _higher_from(
    lik: Likelihood, found: dict, theta: float, rows: Rows
) -> "dict | None":
    """A higher ordinary peak than what a search ``found`` without a frailty,
    searched from the variance ``theta`` (#2372); ``None`` for none."""
    try:
        other = _climb(lik, np.r_[found["at"][:-1], theta], rows)
    except ValueError:
        return None
    if (
        other["maximum"] not in PASSED_CHECKS
        or not other["neg_ll"] < found["neg_ll"] - 1e-6
        or _at_an_end(lik, other["at"])
    ):
        return None
    return other


def _at_an_end(lik: Likelihood, at: npt.NDArray) -> bool:
    """Whether the parameters are at an end of a baseline's law
    (``frailty._late_groups.at_an_end``)."""
    traced = _on_the_search_scale(lik)
    positive = [int(i) for i in np.flatnonzero(lik.positive()[:-1])]
    u = _on_scale(lik, at)
    return at_an_end(lambda v: float(traced(v)), u, positive)


def _without(lik: Likelihood, found: dict, rows: Rows) -> "npt.NDArray | None":
    """The best parameters without a frailty but for the variance, from what
    a search ``found``, where they are better; ``None`` where not."""
    positive = lik.positive()[:-1]
    traced = _on_the_search_scale(lik)
    near = np.array(found["at"][:-1], dtype=float)
    near[positive] = np.log(near[positive])
    with np.errstate(all="ignore"):
        none = optimise_ph(
            lambda v: traced(anp.append(v, NO_FRAILTY)),
            near,
            quiet=True,
            floor=np.broadcast_to(_floor(lik, rows), lik.size)[:-1],
        )
    if not none.fun < found["neg_ll"] - 1e-6:
        return None
    at = np.array(none.x, dtype=float)
    at[positive] = np.exp(at[positive])
    return at


def _climb(lik: Likelihood, start: npt.NDArray, rows: Rows) -> dict:
    """The search of :func:`_maximise`, with a frailty variance on its way
    to 0 taken there: the parameters, their covariance, what the search
    reached, and the warning to ``say`` of it."""
    positive = lik.positive()

    def to_natural(u: Any, ops: Any = AUTOGRAD_OPS) -> Any:
        return _natural(positive, u, ops)

    traced = _on_the_search_scale(lik)

    def plain(u: npt.NDArray) -> float:
        v = np.array(u, dtype=float)
        v[positive] = np.exp(v[positive])
        return float(lik.neg_ll(v))

    coefs = _coefficients(lik)
    floor = _floor(lik, rows)
    u0 = np.where(positive, np.log(np.where(positive, start, 1.0)), start)
    n_units = float(np.sum(rows.n))
    with np.errstate(all="ignore"):
        res = optimise_ph(traced, u0, quiet=True, floor=floor)
        require_finite_fit(float(res.fun))
        res = settle_on_zero_variance(plain, res)
        theta_zero = at_zero_variance(plain, res, n_units)
    verdict = judge_search(
        traced,
        res,
        coefs,
        u0,
        n_units,
        held=(lik.size - 1,) if theta_zero else (),
        floor=floor,
    )
    res = verdict.res
    at = np.array(res.x, dtype=float)
    at[positive] = np.exp(at[positive])
    if theta_zero:
        at[-1] = 0.0
    off = False
    if lik.levels_off and not verdict.no_maximum:
        with np.errstate(all="ignore"):
            at_entry = lik._cumulative(at, NUMPY_OPS)[2]
        late = lik.entry
        off = ran_off(
            traced,
            res.x,
            [(part.dist, part.base.start) for part in lik.parts],
            at_entry,
            np.bincount(lik.inv[late], lik.n[late], lik.n_groups),
        )
    if theta_zero:
        covariance = held_covariance(lik.neg_ll, at)
    else:
        covariance = _covariance(lik, at, verdict, to_natural)
    return {
        "at": at,
        "theta_zero": theta_zero,
        "covariance": covariance,
        "neg_ll": float(lik.neg_ll(at)),
        "maximum": "no finite maximum" if off else verdict.maximum,
        "ran_off": at_entry if off else None,
        # (one warning: that it ran off says why it is not verified)
        "say": (
            partial(warn_ran_off, at_entry)
            if off
            else partial(say_verdict, verdict)
        ),
    }


def _covariance(
    lik: Likelihood, at: npt.NDArray, verdict: Any, to_natural: Any
) -> npt.NDArray | None:
    """The inverse of the exact Hessian in the natural parameters, or of a
    numerical one where the search has none (no finite maximum)."""
    H = None
    if not verdict.no_maximum:
        H = natural_information(verdict.derivatives, to_natural, verdict.res.x)
    with np.errstate(all="ignore"):
        try:
            if H is None:
                scales = curvature_scales(lik.neg_ll, at)
                usable = np.isfinite(scales) & (scales > 0)
                steps = np.where(
                    usable, 1e-3 * scales, 1e-5 * np.maximum(np.abs(at), 1.0)
                )
                H = numerical_hessian(lik.neg_ll, at, step=steps)
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
    return cov if np.all(np.isfinite(cov)) else None
