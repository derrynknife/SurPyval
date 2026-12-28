"""
Parametric competing-risks model.

Where :class:`~surpyval.univariate.competing_risks.CompetingRisks` estimates
each cause's cumulative incidence non-parametrically (a step function),
``ParametricCompetingRisks`` fits a *parametric distribution* to each cause's
cause-specific hazard and assembles smooth, extrapolatable cumulative-incidence
functions from them.

The key fact that makes this simple and exact is that the parametric
cause-specific likelihood **factorises across causes**: the contribution of an
observation is the cause-specific density if it failed from that cause and the
cause-specific survival otherwise, so maximising the joint likelihood is the
same as fitting each cause's distribution independently with the *other*
causes' events treated as right-censored. The cumulative incidence of cause
:math:`k` is then

.. math::
    \\mathrm{CIF}_k(t) = \\int_0^t h_k(u)\\,S(u)\\,du
                       = \\int_0^t f_k(u)\\!\\!\\prod_{j\\neq k} S_j(u)\\,du,

with the all-cause survival :math:`S(u) = \\prod_j S_j(u) = \\exp(-\\sum_j
H_j(u))`. The cause CIFs sum to the all-cause failure probability
:math:`1 - S(t)`.

A left- or interval-censored row (a unit found failed from a known cause
at an inspection, some time since the one before) contributes
:math:`\\mathrm{CIF}_k(b) - \\mathrm{CIF}_k(a)`, which holds every cause's
parameters at once, so with such rows the causes are fitted together (see
:meth:`ParametricCompetingRisks.fit`).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq
from scipy.special import expit

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks._alone import (
    ADVICE,
    at_a_limit,
    can_run_off,
    gathered,
)
from surpyval.univariate.competing_risks._assembly import (
    FALL_BETWEEN,
    block_diagonal,
    delta_variance,
    first_failures,
    incidence_on_probability_scale,
    incidence_over_counts,
    integral_over_counts,
    integrand_function,
    narrow_falls,
    summed_ic_terms,
    wald_all_cause_bound,
    wald_cif_bound,
)
from surpyval.univariate.competing_risks._constant_rates import (
    gap_of as constant_rate_gap,
)
from surpyval.univariate.competing_risks._constant_rates import (
    power_of as constant_power_of,
)
from surpyval.univariate.competing_risks._constant_rates import (
    refuse_no_maximum as refuse_constant_rates,
)
from surpyval.univariate.competing_risks._constant_rates import (
    rows_of as constant_rate_rows,
)
from surpyval.univariate.competing_risks._early_ages import Early, EarlyAges
from surpyval.univariate.competing_risks._few_events import (
    event_counts,
    warn_few_events,
)
from surpyval.univariate.competing_risks._ties import (
    Cause,
    Ties,
    at_points_only,
    at_risk_table,
    check_masses_at_zero,
    cross_covariance,
    describe,
    find_ties,
    tied_draws,
    tied_incidence,
)
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
    ordered_labels,
)
from surpyval.univariate.competing_risks.parametric import (
    _bounds,
)
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as joint,
)
from surpyval.univariate.competing_risks.parametric._life_bounds import (
    LifeBoundsMixin,
)
from surpyval.univariate.competing_risks.rmtl import rmtl_result
from surpyval.univariate.information_criteria import SummedCriteriaMixin
from surpyval.univariate.nonparametric.nonparametric import NonParametric
from surpyval.univariate.parametric import (
    ExpoWeibull,
    Uniform,
    Weibull,
)
from surpyval.univariate.parametric.mixture_model import MixtureModel
from surpyval.univariate.parametric.parametric import Parametric
from surpyval.utils import check_e_and_x, is_missing_event, xcnt_handler
from surpyval.utils._value_method import value_method
from surpyval.utils.aliases import is_own
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.data_formats import resolve_cr_censoring
from surpyval.utils.dataframe import exact_or_range_frame, frame_column
from surpyval.utils.deprecation import positional_option
from surpyval.utils.distribution_argument import require_distribution
from surpyval.utils.linalg import standard_errors_of
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    combined_gap,
    combined_maximum,
    fitted_anyway,
    likelihood_maximum,
    reached,
    refused_in,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape, numeric_array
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

_CB_ON = ("cif", "sf", "ff", "Hf", "R", "F")
_CB_METHODS = ("wald", "lr", "bootstrap", "bca")


def _validate(
    x: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    e: npt.ArrayLike,
    tl: npt.ArrayLike | float | None = None,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Wrangle ``x``/``c``/``n``/``tl`` and check the event labels: ``e``
    is the per-observation cause. A missing event (``None`` / ``NaN``)
    marks a censored observation; if ``c`` is not given it is derived from
    the events. The truncation is checked as every fitter checks it (each
    row's time above its ``tl``) and returned as the ``(N, 2)`` ``t``.
    With a left- or interval-censored row, ``x`` is ``(N, 2)``: each
    row's ``[xl, xr]``.
    """
    if c is None:
        # A window given as [xl, xr] without flags: its flag from the times
        # (2, or -1 with no lower end), as every fit derives it, and 1 where
        # the row has no cause and the times say nothing more.
        x_derived, derived, _, _ = xcnt_handler(
            x, None, n, tl=tl, group_and_sort=False
        )
        if np.isin(derived, (-1, 2)).any():
            missing = np.fromiter(
                (is_missing_event(v) for v in np.asarray(e, dtype=object)),
                dtype=bool,
            )
            x = x_derived
            c = np.where(missing & (derived == 0), 1, derived)
    e, c = resolve_cr_censoring(e, c, x)
    x, c, n, t = xcnt_handler(x, c, n, tl=tl, group_and_sort=False)
    x, c, n = (np.asarray(a, dtype=float) for a in (x, c, n))
    e = np.asarray(e, dtype=object)
    check_e_and_x(e, x[:, 0] if x.ndim == 2 else x)
    if any(ev is not None for ev in e[c == 1]) or any(
        ev is None for ev in e[c == 0]
    ):
        raise ValueError(
            "A missing event type (None / NaN) is allowed only for a "
            "censored observation (c = 1) or a failure found in a window "
            "from an unknown cause (c = -1 or 2), and every censored "
            "observation must have one: an exact failure (c = 0) needs "
            "its cause in 'e'. (A window with no upper end, [xl, inf], is "
            "a unit right censored at xl.)"
        )
    return x, c, n, e, t


def _frame_arrays(
    df: Any,
    x_col: str | None,
    e_col: str,
    c_col: str | None,
    n_col: str | None,
    tl_col: str | float | None,
    xl_col: str | None,
    xr_col: str | None,
) -> tuple:
    """The ``x, e, c, n, tl`` of ``fit`` read from the columns of ``df``
    as ``fit_from_df`` names them."""
    from surpyval.utils.dataframe import as_pandas as _as_pandas

    df = _as_pandas(df)
    df, x_col, xl_col, xr_col = exact_or_range_frame(
        df, x_col, xl_col, xr_col, c_col, blank_is_infinite=True
    )
    if xl_col is not None or xr_col is not None:
        if x_col is not None or xl_col is None or xr_col is None:
            raise ValueError(
                "Give the times as x_col, or as xl_col and xr_col "
                "(with x_col=None), not both."
            )
        lower = frame_column(df, xl_col, "xl_col", time=True)
        upper = frame_column(df, xr_col, "xr_col", time=True)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        x = np.column_stack(
            [
                np.where(np.isnan(lower), -np.inf, lower),
                np.where(np.isnan(upper), np.inf, upper),
            ]
        )
    elif x_col is None:
        raise ValueError(
            "Give the times: x_col, or xl_col and xr_col for windows."
        )
    else:
        x = df[x_col].to_numpy()
    e = df[e_col].to_numpy(dtype=object)
    c = None if c_col is None else df[c_col].to_numpy()
    n = None if n_col is None else df[n_col].to_numpy()
    tl = (
        frame_column(df, tl_col, "tl_col", time=True)
        if isinstance(tl_col, str)
        else tl_col
    )
    return x, e, c, n, tl


def check_some_cause(causes: list, c: npt.NDArray) -> None:
    """Refuse data whose failures all lack a cause (each found in a
    window from a cause not recorded): there is no cause to fit."""
    if causes:
        return
    if (np.asarray(c) != 1).any():
        raise ValueError(
            "No failure has a recorded cause: every failure is in a window "
            "(c = -1 or 2) with 'e' missing, so there is no cause to fit a "
            "distribution to. Give at least one failure its cause, or fit "
            "one distribution to all the failures (Weibull.fit(x, c=c, ...)"
            ") if the causes are not wanted."
        )
    raise ValueError("No observed events to fit a cause to.")


def _formula(model: Any, name: str) -> Callable[[npt.NDArray], Any]:
    """``model.qf`` or ``model.sf`` (``name``) for the cumulative-incidence
    integrand, which calls it hundreds of times on a few values (#1695).
    For a plain fitted distribution (a ``Parametric`` with no hazard
    ratio, offset, cure fraction or zero-inflation, ``_plain()``, and
    continuous) it is
    the distribution's own formula with the parameters bound once, the
    same function the model's ``qf``/``sf`` reach after their checks:
    the same values, without the checks' cost on every node. Any other
    model is called as it is."""
    method = getattr(model, name)
    if not isinstance(model, Parametric) or model.hr != 1:
        return method
    if not model._plain() or getattr(model.dist, "discrete", False):
        return method
    wrapper = getattr(type(model.dist), name, None)
    pair = getattr(wrapper, "_unchecked", None)
    # The pair must be this class's own wrapper's, as ``_unchecked_qf``
    # requires: a subclass that decorates its parent's function copies
    # the parent's pair, whose formula skips the decorator.
    if (
        pair is None
        or pair[0] is not wrapper
        or name in getattr(model.dist, "__dict__", ())
    ):
        return method
    formula = pair[1]
    dist, params = model.dist, tuple(model.params)

    def call(v: npt.NDArray) -> Any:
        # (+ 0.0: a -0.0 is 0.0, as the model's own functions give it;
        # the integral runs under np.errstate(all="ignore"))
        return formula(dist, v, *params) + 0.0

    return call


def _at_a_block(
    model: Any, one_a_call: Callable[[npt.NDArray], Any]
) -> Callable[[npt.NDArray], Any]:
    """The survival of another cause for :func:`incidence_over_counts`: a
    distribution of SurPyval's, or a mixture of one, is asked for a whole
    block of counts in one call. A model or a law of the caller's own, which
    comes as a ``Parametric`` too, keeps ``one_a_call``: it can be written
    for one time, or give a time another value beside others."""
    if type(model) not in (Parametric, MixtureModel):
        return one_a_call
    dist = model.dist
    if not is_own(dist) or any(callable(v) for v in vars(dist).values()):
        return one_a_call
    return _formula(model, "sf")


@names_its_missing_bounds
class ParametricCompetingRisks(
    LifeBoundsMixin,
    SummedCriteriaMixin,
    ParameterBoundsMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    """
    A parametric competing-risks model: one distribution per cause, combined
    into cumulative-incidence functions. Build it in one step from data with
    :meth:`fit` / :meth:`fit_from_df`, or assemble it from already-fitted
    per-cause models -- each of any distribution family -- with
    :meth:`from_fitted`.

    Examples
    --------
    The information criteria are those of the whole model: ``bic()``
    charges the parameters of every cause ``ln`` of the failures of any
    cause (for a model assembled with :meth:`from_fitted`, the sum of the
    models' own sample sizes, which is the whole data's count when each
    was fitted to the cause-specific view of the same data):

    >>> import numpy as np
    >>> from surpyval import Exponential
    >>> from surpyval.univariate.competing_risks import (
    ...     ParametricCompetingRisks,
    ... )
    >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
    >>> model = ParametricCompetingRisks.fit(x, e, dist=Exponential)
    >>> round(model.bic(), 4)
    61.5902
    >>> round(float(2 * model.neg_ll() + 2 * np.log(8)), 4)
    61.5902
    """

    causes: list
    models: dict
    # The joint fit of data with left- or interval-censored rows: its
    # covariance (``None`` where the Hessian was not positive definite),
    # negative log-likelihood, parameter count and BIC sample size. ``None``
    # for a model fitted a cause at a time or assembled from fitted models.
    _joint: dict | None = None
    # True for a model this SurPyval fitted jointly (``_fit_joint``), which
    # ``diagnose()`` refuses with its own message; a model restored with
    # ``from_dict`` (which keeps ``_joint`` but not this) is refused as
    # restored. Not saved.
    _fitted_jointly: bool = False
    # A joint fit's prepared data and estimate, for the likelihood-ratio
    # bounds; and the rows of a fit, its distributions and ``how``, for
    # the bootstrap's resamples (whose refits are kept in ``_boot_refits``
    # by ``(n_boot, random_state)`` for an integer seed). Not saved by
    # ``to_dict``.
    _joint_state: dict | None = None
    _fit_rows: dict | None = None
    # The causes and the instants two of them share (``_ties``), for the
    # models they were found from. Arrays and models only.
    _shared: tuple | None = None

    def _ties(self) -> tuple[list[Cause], Ties] | None:
        """``(causes, ties)`` where two or more causes have mass at one
        instant, else ``None`` (and every function is as the causes'
        survivals alone give it): see
        :mod:`~surpyval.univariate.competing_risks._ties`."""
        key = tuple(id(self.models[k]) for k in self.causes)
        found = self._shared
        if found is None or found[0] != key:
            causes = [describe(self.models[k]) for k in self.causes]
            found = (key, find_ties(causes))
            self._shared = found
        if found[1] is None:
            return None
        return [describe(self.models[k]) for k in self.causes], found[1]

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise this fitted parametric competing-risks model to a plain,
        JSON-serialisable dict: the list of causes and each cause's fitted
        distribution (via its own ``to_dict``). The reloaded model reproduces
        every cumulative-incidence / hazard function exactly. A model fitted
        to left- or interval-censored rows also stores its joint fit under
        ``"joint"``: the covariance over every cause's parameters, the
        negative log-likelihood, the number of parameters and the BIC's
        sample size, and is stamped schema 4, which a SurPyval before
        v0.27 (reading up to schema 3) refuses with a request to upgrade
        rather than load it without the terms between causes. Any other
        model's dict is unchanged.
        """
        out: dict = {
            "model": "ParametricCompetingRisks",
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
        tied = None if self._joint is not None else self._ties()
        if tied is not None:
            # (for the covariance between causes that share instants)
            out["at_risk"] = [
                at_risk_table(self.models[k]) for k in self.causes
            ]
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> ParametricCompetingRisks:
        """Rebuild a parametric competing-risks model from a dict."""
        require_model_tag(
            model_dict,
            "ParametricCompetingRisks",
            "a parametric competing-risks model",
        )
        out = cls()
        out.causes = [label_from_native(k) for k in model_dict["causes"]]
        out.models = {
            cause: Parametric.from_dict(sub)
            for cause, sub in zip(out.causes, model_dict["models"])
        }
        check_masses_at_zero(out.models)
        _check_whole_offsets(out.models)
        for cause, table in zip(out.causes, model_dict.get("at_risk", [])):
            out.models[cause]._at_risk_table = table
        fitted = model_dict.get("joint")
        if fitted is not None:
            cov = fitted.get("covariance")
            out._joint = {
                "covariance": (
                    None if cov is None else np.asarray(cov, dtype=float)
                ),
                "neg_ll": float(fitted["neg_ll"]),
                "k": int(fitted["k"]),
                "n": float(fitted["n"]),
            }
        return out

    def __repr__(self) -> str:
        dists = ", ".join(
            f"{k}: {self.models[k].dist.name}" for k in self.causes
        )
        return (
            "Parametric Competing Risks SurPyval Model\n"
            "=========================================\n"
            "Causes              : {causes}\n"
            "Cause distributions : {dists}".format(
                causes=list(self.causes), dists=dists
            )
        )

    # -- cause-specific and all-cause functions ---------------------------

    def Hf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """Cumulative hazard. ``event=None`` gives the all-cause cumulative
        hazard :math:`\\sum_k H_k`; ``event=k`` gives cause ``k``'s."""
        if event is not None:
            self._check_event(event)
            return self.models[event].Hf(x)
        out = sum(self.models[k].Hf(x) for k in self.causes)
        tied = self._ties()
        if tied is None:
            return out
        return out - tied[1].log_factor(x).reshape(np.shape(out))[()]

    def hf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """Hazard rate. ``event=None`` is the all-cause hazard
        :math:`\\sum_k h_k`; ``event=k`` is the cause-specific hazard."""
        if event is not None:
            self._check_event(event)
            return self.models[event].hf(x)
        out = sum(self.models[k].hf(x) for k in self.causes)
        tied = self._ties()
        if tied is None:
            return out
        # (hazards that add to more than 1 at an instant take everyone)
        over = tied[1].at[tied[1].over]
        capped = np.isin(np.asarray(x, dtype=float), over)
        capped = capped.reshape(np.shape(out))
        return np.where(capped, np.minimum(out, 1.0), out)[()]

    def sf(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Survival. ``event=None`` (the default) gives the all-cause
        survival :math:`S(t) = \\prod_k S_k(t)`, the probability of having
        failed from no cause by ``t`` (where causes can fail at the same
        instant their hazards add there instead, as in :meth:`cif`);
        ``event=k`` gives the net survival
        :math:`S_k(t)` from cause ``k`` alone, as if the other causes were
        removed. The net survival is *not* the probability of escaping
        cause ``k`` while the others still act -- use :meth:`cif` for
        that.

        Parameters
        ----------
        x : array_like or float
            Times at which to evaluate the survival.
        event : optional
            The cause; ``None`` for all causes combined.

        Returns
        -------
        numpy array or float
            The survival at each time, in the shape of ``x``.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Exponential.from_params([0.1]),
        ...      "b": Exponential.from_params([0.3])}
        ... )
        >>> round(float(model.sf(2.0)), 6)  # exp(-0.4 * 2)
        0.449329
        >>> round(float(model.sf(2.0, event="a")), 6)  # exp(-0.1 * 2)
        0.818731
        """
        if event is not None:
            self._check_event(event)
            return self.models[event].sf(x)
        return np.exp(-self.Hf(x))

    def ff(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Failure probability, ``1 - sf``. ``event=None`` (the default) gives
        the all-cause failure probability :math:`1 - S(t)`, the total
        cumulative incidence over all causes; ``event=k`` gives the net
        failure probability :math:`F_k(t) = 1 - S_k(t)` from cause ``k``
        with the others removed. For the probability of failing *from*
        cause ``k`` while the others still act, use :meth:`cif`.

        Parameters
        ----------
        x : array_like or float
            Times at which to evaluate the failure probability.
        event : optional
            The cause; ``None`` for all causes combined.

        Returns
        -------
        numpy array or float
            The failure probability at each time, in the shape of ``x``.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Exponential.from_params([0.1]),
        ...      "b": Exponential.from_params([0.3])}
        ... )
        >>> round(float(model.ff(2.0)), 6)
        0.550671
        >>> round(float(model.ff(2.0, event="a")), 6)
        0.181269
        >>> round(float(model.cif(2.0, "a")), 6)  # a quarter of ff(2)
        0.137668
        """
        if event is not None:
            self._check_event(event)
            return self.models[event].ff(x)
        return -np.expm1(-self.Hf(x))

    def df(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Probability density. ``event=None`` (the default) gives the density
        of the all-cause failure time (the time of the first failure from
        any cause),

        .. math::
            f(t) = S(t) \\sum_k h_k(t),

        which is also the sum of the causes' :meth:`iif`; ``event=k`` gives
        cause ``k``'s net density :math:`f_k(t)`, the density of its own
        model, matching ``sf(x, event=k)``. At an instant with a mass (a
        count of a cause on counts, a mass at 0, an exact time) it is the
        step of :meth:`ff` there, :math:`S(t^-) \\sum_k h_k(t)`.

        Parameters
        ----------
        x : array_like or float
            Times at which to evaluate the density.
        event : optional
            The cause; ``None`` for all causes combined.

        Returns
        -------
        numpy array or float
            The density at each time, in the shape of ``x``.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Exponential.from_params([0.1]),
        ...      "b": Exponential.from_params([0.3])}
        ... )
        >>> model.df([0.0, 2.0]).round(6)  # 0.4 exp(-0.4 t)
        array([0.4     , 0.179732])
        """
        if event is not None:
            self._check_event(event)
            return self.models[event].df(x)
        t = np.asarray(numeric_array(x, "x"))
        parts = [np.asarray(self.iif(t, k), dtype=float) for k in self.causes]
        total = sum(parts)
        # At an instant with a mass, the density is the step of ff there:
        # that of the causes that have one.
        step = np.zeros(t.shape)
        instant = np.zeros(t.shape, dtype=bool)
        for k, part in zip(self.causes, parts):
            cause = describe(self.models[k])
            has = (np.isin(t, cause.points) | cause.counts(t)) & (part > 0)
            step = step + np.where(has, part, 0.0)
            instant |= has
        return np.where(instant, step, total)[()]

    def qf(self, p: npt.ArrayLike, event: Any = None) -> npt.NDArray:
        """
        Quantile function. ``event=None`` (the default) gives the time by
        which a fraction ``p`` of units has failed from any cause: the
        inverse of the all-cause :meth:`ff`, so the B10 life is
        ``qf(0.1)`` and the median ``qf(0.5)``. ``event=k`` gives cause
        ``k``'s net quantile (its own model's ``qf``, the inverse of
        ``ff(x, event=k)``).

        The all-cause failure function has no closed-form inverse, so the
        quantile is the root of :math:`H(t) = -\\log(1 - p)`, with
        :math:`H = \\sum_k H_k` the all-cause cumulative hazard, found by
        bracketed root finding (Brent's method) on :math:`\\log t`. It is
        the same equation as ``ff(t) = p``, since :math:`F = 1 -
        e^{-H}`, but on the cumulative-hazard scale it keeps every digit
        of a small survival, so ``qf(1 - 1e-12)`` is as precise as
        ``qf(0.5)``. The root lies between the causes' net quantiles: no
        later than the earliest cause's quantile at ``p``, and no earlier
        than the earliest at :math:`1 - (1 - p)^{1/K}` for ``K`` causes.

        Parameters
        ----------
        p : array_like or float
            Probabilities, in [0, 1].
        event : optional
            The cause; ``None`` for all causes combined.

        Returns
        -------
        numpy array or float
            The quantile at each probability, in the shape of ``p``.

        Notes
        -----
        If the causes carry a cure (limited-failure) fraction, the
        all-cause failure probability only reaches its ceiling
        :math:`1 - \\prod_k (1 - p_k)` in the limit, so a quantile at or
        above the ceiling is infinite, as a limited-failure ``Parametric``
        model's ``qf`` gives. ``qf(0)`` and ``qf(1)`` are the ends of the
        support. A probability outside [0, 1] gives NaN with one warning,
        as every other ``qf`` (it is most often a percentage given for a
        probability: ``qf(10)`` for the B10 life); NaN gives NaN.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Exponential.from_params([0.1]),
        ...      "b": Exponential.from_params([0.3])}
        ... )
        >>> round(float(model.qf(0.1)), 6)  # -log(0.9) / 0.4
        0.263401
        >>> round(float(model.qf(0.1, event="a")), 6)  # -log(0.9) / 0.1
        1.053605
        """
        if event is not None:
            self._check_event(event)
            return self.models[event].qf(p)
        u = numeric_array(p, "p")
        flat = np.atleast_1d(u).ravel()
        outside = warn_outside_unit_interval(flat)
        q = np.full(flat.shape, np.nan)
        ok = ~outside & ~np.isnan(flat)
        ceiling = self._ff_ceiling()
        q[ok & (flat == 0)] = self._support_end(0.0)
        if ceiling < 1:
            q[ok & (flat >= ceiling)] = np.inf
        else:
            end = self._support_end(1.0)
            tied = self._ties()
            if tied is not None and np.isneginf(tied[1].log_c[-1]):
                everyone = tied[1].at[np.isneginf(tied[1].log_c)][0]
                end = min(end, float(everyone))
            q[ok & (flat == 1)] = end
        for i in np.flatnonzero(ok & (flat > 0) & (flat < min(ceiling, 1))):
            q[i] = self._invert_Hf(float(flat[i]))
        return q.reshape(u.shape)[()]

    @positional_option(
        "defective",
        "whether the mean counts only the units that fail",
        "the time 'tau' to restrict the mean to, as in a non-parametric "
        "model's mean(tau)",
        "defective=...",
    )
    def mean(self, defective: bool = False) -> float:
        """
        The mean time to the first failure from any cause (the all-cause
        MTTF),

        .. math::
            \\mathbb{E}[T] = \\int_0^\\infty S(t)\\,dt,

        the area under the all-cause survival curve, by adaptive quadrature
        on a log-time axis, to a relative accuracy of about
        :math:`10^{-12}`.

        Parameters
        ----------
        defective : bool, optional
            Only matters when a cause has a limited-failure (cure)
            fraction, so that the all-cause failure probability levels off
            below 1. If :code:`False` (the default), the mean lifetime,
            which is infinite there, since some units never fail. If
            :code:`True`, the *defective* mean :math:`\\int t\\,dF(t)`,
            the integral over the units that fail, as
            ``Parametric.mean(defective=True)``; that is not the mean life
            of the units that fail, which divides it by the ceiling
            :math:`F(\\infty)`.

        Returns
        -------
        mean : float
            The mean of the all-cause failure time; ``inf`` where it is
            infinite.

        Notes
        -----
        With a single cause this is that cause's ``Parametric.mean()``;
        with exponential causes it is :math:`1 / \\sum_k \\lambda_k`. A net
        mean of one cause, with the others removed, is
        ``model.models[k].mean()``. A tail too heavy for the integral to
        converge (a survival falling no faster than :math:`1/t` at very
        long times, as a LogLogistic with shape at most 1 alone) gives
        ``inf``. Over a support reaching below 0 (a Normal cause), the
        negative part :math:`-\\int_{-\\infty}^0 F(t)\\,dt` is added.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Exponential.from_params([0.1]),
        ...      "b": Exponential.from_params([0.3])}
        ... )
        >>> round(model.mean(), 10)  # 1 / (0.1 + 0.3)
        2.5
        """
        ceiling = self._ff_ceiling()
        if ceiling < 1 and not defective:
            # Some units never fail: E[T] is infinite, as Parametric.mean.
            return np.inf
        # S(inf), as sf computes it (exp(-H(inf))), so S - S(inf) is 0
        # in the cured tail rather than a rounding residue.
        s_end = 0.0
        if ceiling < 1:
            with np.errstate(all="ignore"):
                s_end = float(np.exp(-np.ravel(self.Hf(np.inf))[0]))
            if not np.isfinite(s_end):
                s_end = 1.0 - ceiling
        scale = float(self.qf(min(0.5, ceiling / 2)))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0

        def upper(y: float) -> float:
            with np.errstate(all="ignore"):
                t = scale * np.exp(y)
                s = float(np.ravel(self.sf(t))[0]) - s_end
            if not np.isfinite(s) or s <= 8 * np.finfo(float).eps * s_end:
                return 0.0
            return t * s

        if self._heavy_tail(upper):
            return np.inf
        # The part a sum over the counts has, where a cause is on counts
        # (and the survival, short of S(inf), falls to 0): the rest is past
        # the time it was taken to.
        total, reached = 0.0, 0.0
        if s_end == 0.0 and any(map(_on_counts, self.models.values())):
            total, reached = self._mean_over_counts()
        begin = -np.inf if reached == 0.0 else np.log(reached / scale)
        middle = max(begin, 0.0)
        with ignoring_warnings(IntegrationWarning):
            total += sum(
                quad(upper, a, b, epsabs=0.0, epsrel=1e-12, limit=500)[0]
                for a, b in ((begin, middle), (middle, np.inf))
                if a < b
            )
            if self._support_end(0.0) < 0:
                # The part of the support below 0 counts negatively.
                def lower(t: float) -> float:
                    with np.errstate(all="ignore"):
                        f = float(np.ravel(self.ff(t))[0])
                    return f if np.isfinite(f) else 0.0

                total -= quad(lower, -np.inf, 0.0, epsrel=1e-12, limit=500)[0]
        return float(total)

    def _mean_over_counts(self) -> tuple[float, float]:
        """``(area, end)``: the area under the all-cause survival from 0 to
        ``end`` (``inf`` where all of it is), with some of the causes on
        counts, whose survivals hold steady between two of them."""
        models = list(self.models.values())
        counted = [m.sf for m in models if _on_counts(m)]
        smooth = [m for m in models if not _on_counts(m)]

        def rate(t: npt.NDArray) -> npt.NDArray:
            out = np.ones(t.shape)
            for m in smooth:
                out = out * np.asarray(m.sf(t), dtype=float)
            return out

        tied = self._ties()
        shared = np.empty(0)
        if tied is not None:
            shared = tied[1].at[tied[1].at > 0]
        with np.errstate(all="ignore"), ignoring_warnings():
            area, end = integral_over_counts(
                np.append(shared, np.inf),
                0.0,
                counted,
                rate if smooth else None,
                None if smooth else np.asarray,
                cuts=_sharp_times(smooth),
            )
        if tied is None:
            return float(area[0]), float(end[0])
        # The area between two shared instants, times C there.
        factor = np.exp(tied[1].log_factor(np.append(0.0, shared)))
        total = float(np.sum(factor * np.diff(area, prepend=0.0)))
        return total, float(end[-1])

    def _ff_ceiling(self) -> float:
        """``lim F(t)`` as ``t -> inf`` of the all-cause failure function:
        1, or ``1 - prod_k (1 - p_k)`` with cure fractions."""
        limits = [min(_ff_limit(m), 1.0) for m in self.models.values()]
        if max(limits) >= 1.0:
            return 1.0
        left = sum(np.log1p(-v) for v in limits)
        tied = self._ties()
        if tied is not None:
            left = left + tied[1].log_c[-1]
        return float(-np.expm1(left))

    def _support_end(self, p: float) -> float:
        """The all-cause support's lower (``p = 0``) or upper (``p = 1``)
        end: the earliest of the causes' ends (the first failure ends it)."""
        with np.errstate(all="ignore"), ignoring_warnings():
            ends = [float(np.ravel(m.qf(p))[0]) for m in self.models.values()]
        return min(ends)

    def _invert_Hf(self, p: float) -> float:
        """The all-cause quantile at ``p`` in (0, ceiling): the root of
        ``Hf(t) = -log(1 - p)``, bracketed by the causes' quantiles (see
        :meth:`qf`)."""
        target = -np.log1p(-p)
        k = len(self.causes)
        p_low = float(-np.expm1(np.log1p(-p) / k))
        with np.errstate(all="ignore"), ignoring_warnings():
            lows = [
                float(np.ravel(m.qf(p_low))[0]) for m in self.models.values()
            ]
            highs = [float(np.ravel(m.qf(p))[0]) for m in self.models.values()]
        lo = min(v for v in lows if not np.isnan(v))
        hi = min(v for v in highs if not np.isnan(v))

        def resid(t: float) -> float:
            with np.errstate(all="ignore"):
                return float(np.ravel(self.Hf(t))[0]) - target

        tied = self._ties()
        if tied is not None:
            # Failures at one instant add, so more of them have happened
            # than the causes' own quantiles say: the lower bracket is
            # the shared instant before, and a quantile at a shared
            # instant is that instant.
            ties = tied[1]
            reached = target - 8 * np.finfo(float).eps * max(1.0, target)
            with np.errstate(all="ignore"):
                by = np.asarray(self.Hf(ties.at), dtype=float)
                j = int(np.searchsorted(by, reached, side="left"))
                if j < by.size:
                    if -np.log(ties.survival_before[j]) < reached:
                        return float(ties.at[j])
                    hi = min(hi, float(ties.at[j]))
            lo = float(ties.at[j - 1]) if j > 0 else self._support_end(0.0)
            if not np.isfinite(lo):
                lo = min(hi, -1.0)
                while resid(lo) >= 0 and lo > -1e300:
                    lo *= 10.0

        if not np.isfinite(hi):
            # Every cause's own quantile is infinite (cure fractions below
            # p), yet together they pass p: widen until H reaches target.
            hi = max(lo, 1.0) * 2.0
            while resid(hi) < 0 and hi < 1e300:
                hi *= 10.0
        r_lo, r_hi = resid(lo), resid(hi)
        if r_lo >= 0:
            return lo
        if r_hi <= 0:
            return hi
        if lo > 0:
            y = brentq(
                lambda v: resid(np.exp(v)),
                np.log(lo),
                np.log(hi),
                xtol=1e-14,
                rtol=4 * np.finfo(float).eps,
                maxiter=500,
            )
            return self._at_count(float(np.exp(y)), resid)
        return self._at_count(
            float(
                brentq(
                    resid,
                    lo,
                    hi,
                    xtol=1e-14 * max(abs(lo), abs(hi), 1e-300),
                    rtol=4 * np.finfo(float).eps,
                    maxiter=500,
                )
            ),
            resid,
        )

    def _at_count(self, t: float, resid: Callable[[float], float]) -> float:
        """The root ``t``, or the whole count beside it where a cause on
        counts steps past the target there: the root-finder stops a rounding
        short of it, where the target is not reached."""
        k = float(np.round(t))
        if (
            t != k
            and abs(t - k) <= 1e-9 * max(1.0, abs(k))
            and any(map(_on_counts, self.models.values()))
            and resid(k) >= 0
        ):
            return k
        return t

    @staticmethod
    def _heavy_tail(upper: Any) -> bool:
        """Whether ``int t S(t) dlog t`` diverges: the integrand ``t S(t)``
        (``upper`` on the log axis) still not falling at very long times,
        where a survival decaying as ``t^-a`` gives the slope ``1 - a``."""
        y1, y2 = np.log(1e12), np.log(1e14)
        g1, g2 = upper(y1), upper(y2)
        if g1 <= 0 or g2 <= 0:
            return False
        return bool((np.log(g2) - np.log(g1)) / (y2 - y1) > -1e-3)

    def iif(self, x: npt.ArrayLike, event: Any) -> npt.NDArray:
        """
        Instantaneous incidence function (the subdistribution density) of a
        cause: :math:`f_k^{\\mathrm{sub}}(t) = h_k(t) S(t) = f_k(t)
        \\prod_{j\\neq k} S_j(t)`.
        """
        self._check_event(event)
        x = np.asarray(x, dtype=float)
        others = np.ones_like(x, dtype=float)
        for j in self.causes:
            if j != event:
                others = others * self.models[j].sf(x)
        # A density may be singular at 0 (e.g. LogNormal); the grid includes
        # 0, so silence the harmless evaluation there.
        model = self.models[event]
        cause = describe(model)
        point = np.isin(x, cause.points)
        with np.errstate(divide="ignore", invalid="ignore"):
            if at_points_only(model):
                density = np.zeros(x.shape)
            else:
                density = np.array(model.df(x), dtype=float)
            if point.any():
                # (the mass there, which not every model's df gives)
                _, before, after = cause.masses(np.atleast_1d(x[point]))
                density = np.array(density, dtype=float)
                density[point] = before - after
            out = np.where(others == 0, 0.0, density * others)[()]
        tied = self._ties()
        if tied is None:
            return out
        ties = tied[1]
        k = self.causes.index(event)
        here = ties.index(x)
        at_once = ties.survival_before[here] * ties.share[here, k]
        factor = np.exp(ties.log_factor(x))
        return np.where(here >= 0, at_once, out * factor)[()]

    def cif(self, x: npt.ArrayLike, event: Any = None) -> npt.NDArray | float:
        """
        Cumulative incidence function. ``event=k`` returns
        :math:`\\int_0^t f_k^{\\mathrm{sub}}(u)\\,du`, the probability of
        having failed from cause ``k`` by ``t``; ``event=None`` gives the
        all-cause incidence :math:`1 - S(t) = \\sum_k \\mathrm{CIF}_k(t)`.

        The integral is taken over the cause's own probability scale,

        .. math::
            \\mathrm{CIF}_k(t) = \\int_0^{F_k(t)}
            \\prod_{j \\neq k} S_j\\left(F_k^{-1}(p)\\right) dp,

        (the substitution :math:`p = F_k(u)`), to a relative accuracy of
        about :math:`10^{-11}`. A smooth integrand is taken by one fixed
        rule, which is checked against a second one with other nodes, and
        the rest by adaptive quadrature. There the range is split
        where the integrand jumps or kinks at a known time (a cause's
        ``f0``, an offset ``gamma``, the end of a bounded support, up to
        256 counts of a Poisson) and on each side of a steep fall, where
        another cause has nearly all its failures in a short time, and
        the subintervals at each piece's ends are taken on the log of the
        distance from the end, so that mass decades of :math:`p` from an
        end (where the other causes have ended) or a steep fall just
        inside one is not missed. The integrand is bounded by 1 and
        monotone, so the result is accurate also where a cause's density
        is infinite (a Weibull shape below 1) or very heavy-tailed. The
        incidence of a cause on counts (a Geometric, a Poisson) is the sum
        :math:`\\sum_x f_k(x) \\prod_{j \\neq k} S_j(x)` instead. Each
        time is computed on its own, so a vector call gives each time its
        single-call value. The causes' CIFs sum to the
        all-cause ``ff`` to that accuracy.

        Causes that can fail at the same instant (two causes with an
        ``f0``, two causes on counts, two ``ExactEventTime`` at one time)
        have their hazards added there: a cause's own fit counts a unit
        that another cause failed at that age as at risk and not failed,
        so :math:`h_k(t)` is a share of all the units still at risk,
        :math:`S(t) = S(t^-)(1 - \\sum_k h_k(t))` and cause :math:`k` gets
        :math:`S(t^-) h_k(t)`. Where the hazards add to more than 1 (two
        causes on counts, far enough into their tails) every unit left
        fails there, split in proportion to :math:`h_k`, with a warning
        where more than 1% of units get that far. The all-cause ``sf``,
        ``ff``, ``Hf``, ``qf``, ``mean`` and ``random`` follow the same
        rule; each cause's own (net) functions are unchanged.

        The rule can still miss, with
        no warning, a sharp fall it is not told of: one part of a mixture,
        or a Poisson's steps where it has more than 256 counts. Beside a
        LogLogistic that ends early in the cause's life it can be a few
        parts in :math:`10^{9}` off. Where that
        is in doubt, compare that sum with ``ff``. Each cause's model needs a
        quantile function ``qf``.

        Parameters
        ----------
        x : array_like or float
            Times at which to evaluate the incidence; ``inf`` gives the
            eventual probability of the cause (see
            :meth:`probability_of_cause`).
        event : optional
            The cause; ``None`` for all causes combined.

        Returns
        -------
        numpy array or float
            The cumulative incidence at each time, in the shape of ``x`` (a
            numpy scalar for a scalar ``x``).
        """
        if event is None:
            return self.ff(x)
        self._check_event(event)
        x_arr = numeric_array(x, "x")
        out = self._incidence(np.atleast_1d(x_arr).ravel(), event)
        if np.ndim(x) == 0:
            return np.float64(out[0])
        return out.reshape(x_arr.shape)

    def _incidence(
        self, flat: npt.NDArray, event: Any, beside: tuple = ()
    ) -> npt.NDArray:
        """:meth:`cif` of cause ``event`` at the times ``flat``, with the
        models ``beside`` as further causes."""
        tied = self._ties()
        if tied is None:
            return self._incidence_apart(flat, event, beside)
        causes, ties = tied
        return tied_incidence(
            ties,
            causes,
            self.causes.index(event),
            self._apart_at_many(event, beside),
            flat,
            [m.sf for m in beside],
        )

    def _apart_at_many(
        self, event: Any, beside: tuple
    ) -> Callable[[npt.NDArray], npt.NDArray]:
        """:meth:`_incidence_apart` as a function of the times, for the
        many shared instants it is asked at. For a continuous cause beside
        causes on counts it is one sum over the counts
        (:meth:`_incidence_between_counts`) rather than an integral at
        each, split at every count before it."""
        model = self.models[event]
        others = [self.models[j] for j in self.causes if j != event]
        others.extend(beside)
        counted = [m for m in others if _on_counts(m)]

        def apart(t: npt.NDArray) -> npt.NDArray:
            return self._incidence_apart(t, event, beside)

        if not counted or _on_counts(model):
            return apart
        if at_points_only(model):
            return apart
        firsts = [_first_count(m) for m in counted]
        if any(v % 1.0 != firsts[0] % 1.0 for v in firsts):
            return apart
        first = min(firsts)

        def at_many(t: npt.NDArray) -> npt.NDArray:
            value = np.full(t.shape, np.nan)
            late = t > first
            if late.any():
                value[late] = self._incidence_between_counts(
                    t[late], event, counted, others, value[late]
                )
            missed = np.isnan(value)
            if missed.any():
                value[missed] = apart(t[missed])
            return value

        return at_many

    def _incidence_apart(
        self, flat: npt.NDArray, event: Any, beside: tuple = ()
    ) -> npt.NDArray:
        r""":meth:`_incidence` as the causes' survivals alone give it,
        :math:`\int \prod_{j \ne k} S_j \, dF_k`: right wherever no
        two causes have mass at one instant."""
        model = self.models[event]
        others = [self.models[j] for j in self.causes if j != event]
        others.extend(beside)

        if at_points_only(model):
            # A sum over its instants, with the others' survival at each.
            cause = describe(model)
            _, before, after = cause.masses(cause.points)
            mass = before - after
            for m in others:
                mass = mass * describe(m).sf(cause.points)
            out = (mass * (cause.points <= flat[:, None])).sum(axis=1)
            return np.where(np.isnan(flat), np.nan, out)

        # F_k(x): the upper limit of the integral on the probability scale.
        # A time outside a model's support can give NaN (a Weibull's
        # log(-5)); no probability has accrued there. ``inf`` is the
        # model's limit, which a few families' formulas cannot evaluate
        # (inf / inf).
        with np.errstate(all="ignore"):
            top = np.asarray(model.ff(flat), dtype=float).ravel()
        top = np.where(np.isinf(flat) & (flat > 0), _ff_limit(model), top)
        top = np.where(np.isfinite(top), np.clip(top, 0.0, 1.0), 0.0)
        out = np.where(np.isnan(flat), np.nan, 0.0)
        todo = (top > 0) & ~np.isnan(flat)
        if todo.any():
            upper = top[todo]
            # The survival of the other causes at the far end of a cause's
            # support, used where its quantile is infinite.
            quantile = integrand_function(model, _formula(model, "qf"))
            survivals = [
                integrand_function(m, _formula(m, "sf")) for m in others
            ]
            ends = [1.0 - _ff_limit(m) for m in others]
            known = _break_points(model, others, upper)
            # Each time integrated on its own, as a call with that time
            # alone (only the integrand's evaluations are shared): a
            # vector call gives each time the same value, bit for bit.
            value = np.full(upper.shape, np.nan)
            if _on_counts(model) or (
                type(model) is Parametric
                and getattr(model.dist, "discrete", False)
            ):
                # (a sum over its counts; ``nan`` where there are too many)
                with np.errstate(all="ignore"), ignoring_warnings():
                    first = float(np.ravel(model.qf(np.array([1e-300])))[0])
                    if np.isfinite(first):
                        value = incidence_over_counts(
                            upper,
                            first,
                            model.ff,
                            [
                                _at_a_block(m, one)
                                for m, one in zip(others, survivals)
                            ],
                        )
            many = [m for m in others if _on_counts(m)]
            if not _on_counts(model) and any(
                _has_many_counts(m) for m in many
            ):
                # (more steps of another cause than the integral is split at)
                value = self._incidence_between_counts(
                    flat[todo], event, many, others, value
                )
            left = np.isnan(value)
            if left.any():
                value[left] = incidence_on_probability_scale(
                    upper[left],
                    quantile,
                    survivals,
                    ends,
                    known[left],
                    times=flat[todo][left],
                    early=EarlyAges.of(
                        _from_start(model),
                        lambda: [_from_start(m) for m in others],
                        upper[left],
                    ),
                )
            out[todo] = value
        return out

    def _incidence_between_counts(
        self,
        times: npt.NDArray,
        event: Any,
        many: list,
        others: list,
        value: npt.NDArray,
    ) -> npt.NDArray:
        """:meth:`_incidence` of the continuous cause ``event`` at ``times``
        beside the causes ``many`` on counts, whose survivals hold steady
        between two of them, and the rest of ``others``: a sum over the
        counts, ``value`` where it does not reach."""
        model = self.models[event]
        smooth = [m for m in others if not any(m is d for d in many)]
        alone = _Beside(model, smooth)
        first = min(_first_count(m) for m in many)
        late = times > first
        start = float(alone.cif(np.array([first]))[0])
        value = np.array(value)
        if not np.isfinite(start):
            return value
        if (~late).any():
            value[~late] = alone.cif(times[~late])
        if not late.any():
            return value + self._at_instants(times, model, many, smooth)
        with np.errstate(all="ignore"), ignoring_warnings():
            total, reached = integral_over_counts(
                times[late],
                first,
                [m.sf for m in many],
                alone.rate if smooth else None,
                alone.cif if smooth else model.ff,
                lambda t: 1.0 - float(np.ravel(model.ff(t))[0]),
                _sharp_times([model, *smooth]) if smooth else (),
            )
        whole = reached == times[late]
        value[late] = np.where(whole, start + total, np.nan)
        return value + self._at_instants(times, model, many, smooth)

    @staticmethod
    def _at_instants(
        times: npt.NDArray, model: Any, many: list, smooth: list
    ) -> npt.NDArray:
        """What the sum over the counts misses of the masses of the
        continuous cause ``model`` (an ``f0``): the sum takes the survival
        of the causes on counts just before an instant, and a mass there
        is taken beside their survival at it, as the causes' survivals
        alone give the incidence."""
        cause = describe(model)
        points = cause.points
        if not points.size:
            return np.zeros(times.shape)
        _, before, after = cause.masses(points)
        mass = before - after
        for m in smooth:
            mass = mass * describe(m).sf(points)
        held = np.ones(points.shape)
        passed = np.ones(points.shape)
        for m in many:
            _, just_before, at = describe(m).masses(points)
            held = held * just_before
            passed = passed * at
        missed = mass * (passed - held)
        return (missed * (points <= times[:, None])).sum(axis=1)

    def probability_of_cause(self, event: Any) -> Any:
        """
        The eventual probability that a unit fails from ``event``,
        :math:`\\mathrm{CIF}_k(\\infty)`. These sum to one over all causes
        unless a cause has a cure (limited-failure) fraction, in which case
        they sum to the all-cause probability of ever failing.

        It is :meth:`cif` at ``inf``: the integral runs over the whole of
        the cause's probability scale, so no finite horizon is chosen and
        a very heavy-tailed cause (a LogNormal with a large :math:`\\sigma`)
        is as accurate as any other.
        """
        self._check_event(event)
        return self.cif(np.inf, event)

    def eliminate(self, *events: Any) -> ParametricCompetingRisks:
        """
        The model with one or more causes removed: what the reliability
        would be if those failure modes were designed out, the others
        unchanged.

        The causes left keep their fitted distributions, so the new
        model's all-cause survival is the product of their net survivals,
        :math:`S(t) = \\prod_{k \\notin E} S_k(t)` (where two of them can
        fail at the same instant their hazards add there, as in
        :meth:`cif`), and its cumulative
        incidences, mean, bounds and draws are those of the causes left
        competing among themselves. This assumes the causes are
        independent: removing a cause leaves the others' hazards as they
        were. The data cannot check that (Tsiatis 1975): a cause that
        shares a weakness with the one removed would in truth change too.

        For the non-parametric estimate, the same quantity is the product of
        the kept causes' net survivals, ``cr.sf(x, k)`` of a
        :class:`~surpyval.univariate.competing_risks.CompetingRisks`, under
        the same assumption.

        Parameters
        ----------
        *events
            The causes to remove, at least one, leaving at least one.

        Returns
        -------
        ParametricCompetingRisks
            The model of the causes left.

        Raises
        ------
        ValueError
            If no cause, an unknown cause, or every cause is given, or the
            model was fitted to left- or interval-censored rows (its
            causes' estimates are correlated, so the causes left cannot be
            taken alone; refit without those rows, or treat the result
            of ``from_fitted`` as ignoring that correlation).

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Exponential.from_params([0.1]),
        ...      "b": Exponential.from_params([0.3])}
        ... )
        >>> round(float(model.sf(2.0)), 6)  # exp(-0.4 * 2)
        0.449329
        >>> without_b = model.eliminate("b")
        >>> without_b.causes
        ['a']
        >>> round(float(without_b.sf(2.0)), 6)  # exp(-0.1 * 2)
        0.818731
        """
        if not events:
            raise ValueError(
                f"eliminate needs at least one cause to remove, one of "
                f"{self.causes}."
            )
        for event in events:
            self._check_event(event)
        removed = set(events)
        kept = {k: self.models[k] for k in self.causes if k not in removed}
        if not kept:
            raise ValueError(
                f"eliminate would remove every cause ({self.causes}); leave "
                "at least one."
            )
        if self._joint is not None:
            raise ValueError(
                "This model was fitted to left- or interval-censored rows, "
                "with every cause at once: the causes' estimates are "
                "correlated, and a found-failed row of a removed cause still "
                "informs the others, so the causes left cannot be taken "
                "alone. Refit without those rows, or build "
                "ParametricCompetingRisks.from_fitted({k: model.models[k] "
                "for k in kept}), whose bounds then ignore that correlation."
            )
        return type(self).from_fitted(kept)

    def random(
        self, size: int, random_state: int | None = None
    ) -> npt.NDArray:
        """
        Draw ``size`` samples of ``(time, cause)`` from the model, using the
        latent-failure-time representation: draw a latent time from each cause
        and take the earliest, recording its cause.

        Each latent time is drawn by inverse-transform sampling through the
        cause's quantile function, so it works for *any* per-cause model,
        including limited-failure (cure) models -- there the quantile is
        infinite above the cure ceiling, so a draw in the cure region yields an
        infinite latent time. A unit whose every latent time is infinite never
        fails; it is returned with ``x = inf`` and cause ``None``.

        Returns a structured array with fields ``x`` and ``e``.
        """
        rng = as_generator(random_state)
        latent = np.column_stack(
            [
                np.ravel(self.models[k].qf(rng.uniform(size=size)))
                for k in self.causes
            ]
        )
        out = first_failures(latent, self.causes)
        tied = self._ties()
        if tied is None:
            return out
        return tied_draws(tied[1], self.causes, out, rng)

    # -- parameters, their covariance and the model at other values -------

    @property
    def params(self) -> npt.NDArray:
        """
        Every cause's parameters in one vector: each cause's ``params``
        (its distribution's parameters), cause by cause in the order of
        :attr:`causes`. :attr:`parameter_names` names them. The rows of
        :meth:`covariance` are the longer :attr:`covariance_names`, which
        add a cause's ``lfp_p`` and ``f0`` where it has them.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Exponential.from_params([0.1]),
        ...      "b": Exponential.from_params([0.3])}
        ... )
        >>> model.params
        array([0.1, 0.3])
        """
        return np.concatenate(
            [
                np.ravel(np.asarray(self.models[k].params, dtype=float))
                for k in self.causes
            ]
        )

    @property
    def parameter_names(self) -> list[str]:
        """
        The names of :attr:`params`, entry by entry: ``"<cause>: <name>"``
        for each cause's ``parameter_names``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Weibull.from_params([10, 2]),
        ...      "b": Weibull.from_params([15, 1])}
        ... )
        >>> model.parameter_names
        ['a: alpha', 'a: beta', 'b: alpha', 'b: beta']
        """
        return [
            f"{k}: {name}"
            for k in self.causes
            for name in self.models[k].parameter_names
        ]

    @property
    def covariance_names(self) -> list[str]:
        """
        The names of the rows (and columns) of :meth:`covariance`, in its
        order: ``"<cause>: <name>"`` for each cause's own
        ``covariance_names`` (its distribution's parameters, then
        ``lfp_p`` and ``f0`` where it has them), cause by cause. A
        cause's offset ``gamma`` is not a row, as it is not in the cause's
        own covariance; it is held at its estimate.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Weibull.from_params([10, 2], lfp_p=0.6),
        ...      "b": Weibull.from_params([15, 1])}
        ... )
        >>> model.covariance_names
        ['a: alpha', 'a: beta', 'a: lfp_p', 'b: alpha', 'b: beta']
        """
        return [
            f"{k}: {name}"
            for k in self.causes
            for name in _cause_covariance_names(self.models[k])
        ]

    def _declared_bounds(self) -> list:
        """Each cause's own ranges, in the order of
        :attr:`covariance_names`."""
        return [
            b for k in self.causes for b in self.models[k].parameter_bounds
        ]

    def _estimates(self) -> npt.NDArray:
        """The fitted parameters in the order of :attr:`covariance_names`:
        each cause's in turn."""
        return np.concatenate(
            [_cause_estimates(self.models[k]) for k in self.causes]
        )

    @value_method
    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of every cause's fitted parameters, in the order of
        :attr:`covariance_names`: the causes' own ``covariance()`` on the
        diagonal, and zeros between causes that cannot fail at the same
        instant.

        For those the zeros are exact, not an approximation: the
        competing-risks likelihood is a product of one factor per cause
        (each cause's
        density where it failed, its survival elsewhere), so each cause's
        parameters are estimated from their own factor and the
        information matrix is block diagonal. With left- or
        interval-censored rows it is not: those rows tie the causes
        together, the causes are fitted jointly (see :meth:`fit`), and
        the covariance is the inverse of the joint Hessian, with the
        terms between causes; each cause's ``covariance()`` is then its
        block of it. A cause fitted with
        ``lfp=True`` or ``zi=True`` adds its ``lfp_p`` or ``f0`` row; an
        offset ``gamma`` has no row (see :attr:`covariance_names`).

        Causes that can fail at the same instant (two causes on counts,
        two with an ``f0``) are not independent: the numbers failing of
        each there are multinomial, so their estimates are correlated:

        .. math::
            \\mathrm{Cov}(\\hat\\theta_a, \\hat\\theta_b) = -V_a \\left[
            \\sum_t n_t \\frac{\\partial h_a}{1 - h_a}
            \\frac{\\partial h_b'}{1 - h_b} \\right] V_b

        over the shared instants, :math:`n_t` the units at risk. Those
        terms are here (from the data the causes were fitted to; causes
        fitted to different units have none).

        Returns
        -------
        numpy array
            The ``(P, P)`` covariance, ``P`` the number of
            :attr:`covariance_names`. All ``nan`` for a joint fit whose
            Hessian was not positive definite where its search stopped, and
            so are the standard errors and Wald bounds.

        Raises
        ------
        ValueError
            Where a cause has no covariance (fitted by ``how="MPS"``,
            ``"MSE"`` or ``"MPP"``, built from parameters, or with a
            singular Hessian), naming the cause.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Exponential)
        >>> model.covariance().round(6)  # rate^2 / failures, per cause
        array([[0.001653, 0.      ],
               [0.      , 0.000992]])
        """
        if self._joint is not None:
            cov = self._joint["covariance"]
            if cov is None:
                # (where the search ran off, which the fit warned of)
                return np.full((self._joint["k"],) * 2, np.nan)
            return np.array(cov, dtype=float)
        covs = [self._cause_covariance(k) for k in self.causes]
        out = block_diagonal(covs)
        tied = self._ties()
        if tied is None:
            return out
        # (causes that can fail at one instant are not estimated apart)
        causes, ties = tied
        models = [self.models[k] for k in self.causes]
        ends = np.concatenate([[0], np.cumsum([c.shape[0] for c in covs])])
        for a, b, between in cross_covariance(
            ties,
            models,
            causes,
            covs,
            [_cause_estimates(m) for m in models],
            lambda j, v: _rebuild_cause(self.causes[j], models[j], v, None),
        ):
            rows = slice(ends[a], ends[a + 1])
            columns = slice(ends[b], ends[b + 1])
            out[rows, columns] = between
            out[columns, rows] = between.T
        return out

    def _cause_covariance(self, k: Any) -> npt.NDArray:
        """Cause ``k``'s covariance, or the refusal naming it."""
        model = self.models[k]
        names = _cause_covariance_names(model)
        try:
            cov = np.atleast_2d(np.asarray(model.covariance(), dtype=float))
        except (ValueError, AttributeError) as err:
            raise no_covariance_error(
                f"cause {k!r} has none: its model was not fitted by MLE, "
                "was built from parameters, or its Hessian was singular at "
                "the optimum"
            ) from err
        if cov.shape != (len(names), len(names)):
            raise no_covariance_error(
                f"cause {k!r}'s covariance has shape {cov.shape}, not one "
                f"row per name in {names}"
            )
        return cov

    @value_method
    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        The standard errors of every cause's fitted parameters, the square
        roots of the diagonal of :meth:`covariance`, in the order of
        :attr:`covariance_names`; ``nan`` where a variance is not positive.
        Raises the ``ValueError`` of :meth:`covariance` where a cause has
        none.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Exponential)
        >>> model.standard_errors().round(4)
        array([0.0407, 0.0315])
        """
        return standard_errors_of(self.covariance())

    def with_params(
        self, params: npt.ArrayLike, gamma: dict | None = None
    ) -> ParametricCompetingRisks:
        """
        The same model -- its causes, each cause's distribution, offset,
        limited-failure and zero-inflation options and unit -- at other
        parameter values: for propagating the fit's uncertainty by drawing
        parameters from :meth:`covariance`, say.

        Parameters
        ----------
        params : array like
            A flat vector in the order of :attr:`covariance_names` (each
            cause's distribution parameters, then its ``lfp_p`` and ``f0``
            where it has them, cause by cause), as a draw from
            :meth:`covariance` comes; or, shorter, in the order of
            :attr:`parameter_names` (the distributions' parameters only),
            keeping each cause's ``lfp_p`` and ``f0``.
        gamma : dict, optional
            ``{cause: offset}`` for causes fitted with an offset; a cause
            left out keeps its fitted ``gamma``, which no covariance row
            holds.

        Returns
        -------
        ParametricCompetingRisks
            A new model built from parameters, as :meth:`from_fitted` of
            ``from_params`` models: it has no data, covariance or fitted
            likelihood, so its ``cb``, ``covariance`` and ``aic`` refuse.
            A fit to data with counts is just the distributions at those
            parameters. The model itself is not changed.

        Raises
        ------
        ValueError
            If ``params`` has neither length, naming both and the names;
            if a value is outside its parameter's range (as
            ``from_params`` checks it: a draw can give an ``lfp_p`` above
            1); or if a cause's model cannot be rebuilt from parameters.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> model = ParametricCompetingRisks.from_fitted(
        ...     {"a": Weibull.from_params([10, 2], lfp_p=0.6),
        ...      "b": Weibull.from_params([15, 1])}
        ... )
        >>> other = model.with_params([12, 2, 0.5, 15, 1])
        >>> other.models["a"].params, other.models["a"].lfp_p
        (array([12.,  2.]), 0.5)
        >>> model.with_params([12, 2, 15, 1]).models["a"].lfp_p
        0.6
        """
        values = np.asarray(params, dtype=float)
        full = [
            len(_cause_covariance_names(self.models[k])) for k in self.causes
        ]
        short = [len(self.models[k].parameter_names) for k in self.causes]
        if values.ndim != 1 or values.size not in (sum(full), sum(short)):
            expected = (
                "{} values in the order of covariance_names ({})".format(
                    sum(full), ", ".join(self.covariance_names)
                )
            )
            if sum(short) != sum(full):
                expected += (
                    ", or {} in the order of parameter_names ({})".format(
                        sum(short), ", ".join(self.parameter_names)
                    )
                )
            raise ValueError(
                "'params' must be a flat vector of {}; got shape {}".format(
                    expected, np.shape(params)
                )
            )
        sizes = full if values.size == sum(full) else short
        offsets = {} if gamma is None else dict(gamma)
        for k in offsets:
            self._check_event(k)
        models = {}
        start = 0
        for k, size in zip(self.causes, sizes):
            models[k] = _rebuild_cause(
                k, self.models[k], values[start : start + size], offsets.get(k)
            )
            start += size
        _check_whole_offsets(models)
        return type(self)._assembled(models)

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

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        event: Any = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Pointwise confidence bounds on the cumulative incidence of cause
        ``event`` (``on="cif"``, the default), or on the survival, failure
        probability or cumulative hazard (``on="sf"``, ``"ff"``, ``"Hf"``)
        of all causes (``event=None``) or one cause's net ones, as
        ``CompetingRisks.cb`` bounds them for the non-parametric fit.

        The Wald bounds carry the uncertainty of every cause's parameters
        (:meth:`covariance`) to the function by the delta method, on a
        scale that keeps them in range:

        - the all-cause ``sf``, ``ff`` and ``Hf`` share one bound, on
          :math:`\log H(t)`, the log of the all-cause cumulative hazard
          (``log(-log sf)``, the scale of the univariate bounds). As
          :math:`H = \sum_k H_k` and the causes' parameters are
          independent, :math:`\mathrm{Var}\,H = \sum_k \mathrm{Var}\,H_k`,
          each from its cause's analytic gradient. A model fitted to
          left- or interval-censored rows has covariance between causes:
          there the gradient is over every parameter at once, by central
          differences as for the cumulative incidence below;
        - the cumulative incidence on the logit scale,
          :math:`\log(\mathrm{CIF}/(1 - \mathrm{CIF}))`. It depends on
          every cause's parameters through an integral, so its gradient
          is taken by central differences on :attr:`covariance_names`
          (each step :math:`10^{-5}` of the parameter's value or standard
          error, whichever is larger);
        - one cause's net ``sf``, ``ff`` and ``Hf`` (``event=k``) are
          functions of that cause's parameters alone: the bound is the
          cause's own ``models[k].cb``. For a model fitted to left- or
          interval-censored rows, whose causes were fitted jointly, it
          is the cause's block of the joint covariance.

        ``method="lr"`` is the profile-likelihood bound (Cox & Hinkley
        1974 §9.3; Meeker & Escobar 1998 §8.3): the values of the
        function whose profile deviance over every cause's parameters is
        within the chi-squared critical value with one degree of freedom
        (``z ** 2`` for one side). It is refused where two or more causes
        can fail at the same instant (two causes on counts, say): use
        ``"wald"`` or ``"bootstrap"``. The likelihood is the model's: the
        product of the causes' own likelihoods, each with the other
        causes' failures right censored, where it factorises
        (Kalbfleisch & Prentice 2002 §8.2), the joint likelihood of a
        fit to left- or interval-censored rows otherwise. The search is
        on the logit of the cumulative incidence, and on the log of the
        cumulative hazard for ``sf``, ``ff`` and ``Hf`` (each a monotone
        function of it), so the bounds stay in range. With one cause (and
        no offset, which the bound holds at its estimate, as the Wald bound
        does) it is the univariate fit's bound. A cause's net function of
        causes fitted a cause at a time is its own model's bound, as
        above: the profile over the product likelihood is over its
        parameters alone.

        ``method="bootstrap"`` is the percentile interval over ``n_boot``
        case-bootstrap refits (Efron & Tibshirani 1993 ch. 13; Davison &
        Hinkley 1997 §5.2): the units resampled with replacement, each
        with its time or window, cause and entry, and the model fitted
        again to each resample. A resample with no failure of some cause
        has no finite maximum of that cause's likelihood, which is
        highest as its hazard runs to 0: the refit is kept at that limit
        (the cause's cumulative incidence 0, its net survival 1), and
        such refits are counted in a warning. Where the resample also
        has failures of unknown cause in a window, which depend on every
        cause's hazard, that cause is not at 0 and its estimate is not
        found: the resample is left out, and counted.

        ``method="bca"`` is Efron's bias-corrected and accelerated (BCa)
        interval of the same refits (Efron 1987; Efron & Tibshirani 1993
        ch. 14; Davison & Hinkley 1997 §5.3): the bias correction from the
        share of refits below the estimate, the acceleration from the
        jackknife over the same units (the model fitted again with each
        unit left out, once per row of count ``n``, standing for its
        ``n`` units; kept on the model with the refits). A net function of
        causes fitted a cause at a time is its own model's, as above.

        Both need the data the model was fitted to: ``"lr"`` the causes'
        (or the joint fit's), which ``from_dict`` does not restore, and
        ``"bootstrap"`` the rows of :meth:`fit`, which ``from_fitted``
        and ``from_dict`` do not have (as does ``"bca"``). A model without
        them refuses, and says to use ``method="wald"``.

        The bounds hold at each ``x`` separately.

        Parameters
        ----------
        x : array_like
            The times at which to bound the function.
        event : optional
            The cause; required for ``on="cif"``. For ``sf``, ``ff`` and
            ``Hf``, ``None`` (the default) is all causes and a cause its
            net function.
        on : ('cif', 'sf', 'ff', 'Hf'), str, optional
            The function to bound ('R' and 'F' are accepted for 'sf' and
            'ff'). Defaults to 'cif'.
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95%
            interval.
        bound : ('two-sided', 'lower', 'upper'), str, optional
            The two-sided interval (the default), with one row per ``x``
            and the columns ``[lower, upper]``, or one side, which puts all
            of ``alpha_ci`` on that side.
        method : ('wald', 'lr', 'bootstrap', 'bca'), str, optional
            ``"wald"`` (the default), ``"lr"``, ``"bootstrap"`` or
            ``"bca"`` (above).
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples (the refits are kept on
            the model for each ``n_boot`` and integer seed, and reused at
            other times, for other functions and by :meth:`rmtl`).

        Returns
        -------
        numpy array
            The bounds at each ``x``: ``[lower, upper]`` rows for a
            two-sided bound, one value per ``x`` for one side, in the shape
            of ``x``.

        Raises
        ------
        ValueError
            If ``on``, ``bound`` or ``method`` is not one of the values
            above, ``alpha_ci`` is not between 0 and 1, ``event`` is not a
            cause of the model, ``on="cif"`` is asked without an
            ``event``, or a cause has no covariance (naming it).

        Notes
        -----
        Where the function is 0 (before any failure can happen) or its
        variance is 0, both bounds are the estimate. Where the
        delta-method variance is negative or not finite the bound is
        ``nan``, with a warning. A cause with an offset ``gamma`` holds it
        at its estimate, with that cause's warning, as
        ``Parametric.cb`` does. A simulation study
        (``scripts/studies/parametric_competing_risks_cb_coverage.py``)
        checks the coverage.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', 'b'] * 2
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Weibull)
        >>> round(model.cif(5, 'a'), 4)
        np.float64(0.1598)
        >>> model.cb(5, 'a').round(4)
        array([0.0566, 0.3762])
        >>> model.cb(5, 'a', bound='upper').round(4)
        np.float64(0.3338)

        The all-cause survival:

        >>> model.cb([5, 10], on='sf').round(4)
        array([[0.5365, 0.8956],
               [0.1963, 0.576 ]])
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, _CB_ON)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(self, "cb", method, _CB_METHODS)
        warn_past_tested(alpha_ci, method)
        if event is not None:
            self._check_event(event)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        t = np.atleast_1d(np.asarray(x, dtype=float))
        if on != "cif" and event is not None:
            if self._joint is not None and method != "wald":
                # The causes were fitted together: the bound profiles or
                # refits the joint likelihood.
                return self._cb_by(
                    t, event, on, alpha_ci, bound, method, n_boot, random_state
                )
            # A net function: the cause's own model and its own bounds
            # (for causes fitted a cause at a time the likelihood
            # factorises, so its profile over the model's likelihood is
            # over its own parameters alone; for a joint fit, its Wald
            # bound is from its block of the joint covariance).
            from surpyval._bootstrap import taking
            from surpyval._likelihood_ratio.check import bound_as_asked

            try:
                # (a likelihood-ratio warning names what this model offers:
                # its bootstrap, not the cause model's coverage_check; a
                # bootstrap warning, only the bounds this method takes:
                # not the pivotal one of a cause fitted by MPP)
                with (
                    bound_as_asked(instead="Use method='bootstrap'"),
                    taking(_CB_METHODS),
                ):
                    out = self.models[event].cb(
                        t,
                        on=on,
                        alpha_ci=alpha_ci,
                        bound=bound,
                        method=method,
                        n_boot=n_boot,
                        random_state=random_state,
                    )
                return np.asarray(out, dtype=float)
            except ValueError as err:
                raise ValueError(f"cause {event!r}: {err}") from err
        if on == "cif":
            validate_cif_event(event)
        if method != "wald":
            return self._cb_by(
                t, event, on, alpha_ci, bound, method, n_boot, random_state
            )
        if t.size == 0:
            return np.empty((0, 2) if bound == "two-sided" else (0,))
        cov = self.covariance()
        for k in self.causes:
            warn_offset = getattr(self.models[k], "_warn_offset_wald", None)
            if callable(warn_offset):
                warn_offset("cb")
        with np.errstate(all="ignore"):
            if on == "cif":
                return self._cb_cif(t, event, cov, alpha_ci, bound)
            return self._cb_all_cause(t, on, alpha_ci, bound)

    def _cb_by(
        self,
        t: npt.NDArray,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``cb`` by ``method="lr"``, ``"bootstrap"`` or ``"bca"``."""
        if method == "lr":
            # (a model without its likelihood refuses before any time)
            region = self._lr_region()
        else:
            _bounds.check_rows(self, method)
        if t.size == 0:
            return np.empty((0, 2) if bound == "two-sided" else (0,))
        if method == "lr":
            return self._cb_lr(t, event, on, alpha_ci, bound, region)
        return self._cb_bootstrap(
            t, event, on, alpha_ci, bound, n_boot, random_state, method
        )

    def _lr_region(self) -> Any:
        """The model's likelihood (:func:`_bounds.likelihood_region`)."""
        return _bounds.likelihood_region(self)

    def _refit(self, counts: npt.NDArray) -> Any:
        """The model fitted again to its rows with ``counts``
        (:func:`_bounds.refit_rows`)."""
        return _bounds.refit_rows(self, counts)

    def _cb_lr(
        self,
        t: npt.NDArray,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        region: Any,
    ) -> npt.NDArray:
        """The likelihood-ratio bound on cause ``event``'s cumulative
        incidence, or on the all-cause (``event=None``) or a cause's net
        ``sf``, ``ff`` or ``Hf``, over the model's likelihood
        (:func:`_bounds.lr_curve`): see :meth:`cb`."""
        if on == "cif":
            est = np.asarray(self.cif(t, event), dtype=float)
            if len(self.causes) == 1:
                rest = (alpha_ci, bound, region)
                out = _bounds.sure_by_ff(
                    est,
                    bound,
                    lambda k: self._cb_lr(t[k], event, "cif", *rest),
                    lambda k: self._cb_lr(t[k], None, "ff", *rest),
                )
                if out is not None:
                    return out

            def value_at(m: Any, j: int) -> float:
                return float(np.ravel(m.cif(t[j : j + 1], event))[0])

        else:
            of = (
                (lambda m: m) if event is None else (lambda m: m.models[event])
            )
            est = np.asarray(of(self).Hf(t), dtype=float)

            def value_at(m: Any, j: int) -> float:
                return float(np.ravel(of(m).Hf(t[j : j + 1]))[0])

        return _bounds.lr_curve(
            self,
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
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """The percentile (or, ``method="bca"``, the BCa) bound on the
        function over the case-bootstrap refits of the model
        (:func:`_bounds.refits`): see :meth:`cb`."""
        from surpyval._bootstrap import percentile_interval

        found = _bounds.refits(self, n_boot, random_state)
        alternative = _bounds.no_refits_alternative(self)
        found.warn(
            advice="treat the bounds as rough"
            + ("" if alternative is None else f", or use {alternative}")
        )
        if on == "cif":
            est = self.cif(t, event)
        elif event is None:
            est = getattr(self, on)(t)
        else:
            est = getattr(self.models[event], on)(t)
        est = np.asarray(est, dtype=float)
        draws = np.empty((len(found.fits), t.size))
        with np.errstate(all="ignore"):
            for b, fit in enumerate(found.fits):
                draws[b] = _bounds.refit_value(fit, on, t, event)
        if method == "bca":
            return _bounds.bca(
                self,
                draws,
                est,
                lambda fit: _bounds.refit_value(fit, on, t, event),
                alpha_ci,
                bound,
                alternative,
            )
        return np.asarray(
            percentile_interval(
                draws, alpha_ci, bound, est, alternative=alternative
            )
        )

    def _cb_all_cause(
        self, t: npt.NDArray, on: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The Wald bound on the all-cause ``sf``, ``ff`` or ``Hf``: one
        bound on ``log H``, with ``Var H`` the sum of the causes' (over
        the joint covariance where the causes were fitted together)."""
        H = np.asarray(self.Hf(t), dtype=float)
        if self._joint is not None or self._ties() is not None:
            # Covariance between causes, or hazards that add at an
            # instant: the gradient over every cause's parameters.
            cov = self.covariance()

            def H_of(values: npt.NDArray) -> npt.NDArray:
                return np.asarray(self.with_params(values).Hf(t), float)

            var = delta_variance(H_of, self._estimates(), cov, t.size)
        else:
            var = np.zeros(t.shape)
            for k in self.causes:
                var = var + self._var_Hf_cause(k, t)
        return wald_all_cause_bound(H, var, t, on, alpha_ci, bound)

    def _var_Hf_cause(self, k: Any, t: npt.NDArray) -> npt.NDArray:
        """The delta-method variance of cause ``k``'s cumulative hazard at
        ``t``: from the analytic (autograd) gradient of a ``Parametric``
        cause, as its own ``cb`` takes it, else by central differences."""
        model = self.models[k]
        if isinstance(model, Parametric):
            ctx = model._cb_context()
            finite = np.isfinite(t)
            var = np.full(t.shape, np.nan)
            if finite.any():
                tf = t[finite]

                def func_at_f(idx: Any) -> Any:
                    ti = tf[idx]
                    return lambda phi: model._cb_full_Hf(ti, phi, ctx)

                var[finite] = model._cb_delta_var_each(
                    func_at_f, ctx, int(tf.size)
                )
            return var
        cov = self._cause_covariance(k)
        est = _cause_estimates(model)

        def H_of(values: npt.NDArray) -> npt.NDArray:
            rebuilt = _rebuild_cause(k, model, values, None)
            return np.asarray(rebuilt.Hf(t), dtype=float)

        return delta_variance(H_of, est, cov, t.size)

    def _cb_cif(
        self,
        t: npt.NDArray,
        event: Any,
        cov: npt.NDArray,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The Wald bound on cause ``event``'s cumulative incidence, on
        the logit scale, from its numerical gradient."""
        F = np.asarray(self.cif(t, event), dtype=float)

        def cif_of(values: npt.NDArray) -> npt.NDArray:
            return np.asarray(
                self.with_params(values).cif(t, event), dtype=float
            )

        var = delta_variance(cif_of, self._estimates(), cov, t.size)
        return wald_cif_bound(F, var, t, alpha_ci, bound)

    # -- restricted mean time lost ---------------------------------------

    def _rmtl_default_tau(self, what: str) -> float:
        """The default horizon: the largest finite time in the data the
        causes were fitted to."""
        for k in self.causes:
            data = getattr(self.models[k], "data", None)
            if isinstance(data, dict) and data.get("x") is not None:
                x = np.asarray(data["x"], dtype=float).ravel()
                x = x[np.isfinite(x)]
                if x.size:
                    return float(np.max(x))
        raise ValueError(
            f"{what}: this model holds no data to take the default horizon "
            "from (it was built from parameters or fitted jointly); pass "
            "tau."
        )

    def _rmtl_at(self, event: Any, tau: float) -> float:
        """The area under cause ``event``'s cumulative incidence from 0
        to ``tau``, which is ``E[max(tau - max(T, 0), 0)]`` over the units
        that fail of it: ``tau`` times its incidence by ``tau`` beside one
        more cause, uniform on ``(0, tau)``, whose survival is
        ``1 - t / tau``. So it is as accurate as :meth:`cif`, however long
        ``tau`` is beside the lives, and a sum for a cause on counts."""
        if tau == 0:
            return 0.0
        end = Uniform.from_params([0.0, tau])
        return tau * float(self._incidence(np.array([tau]), event, (end,))[0])

    def _rmtl_estimate(
        self, event: Any, tau: float, who: str = "the model"
    ) -> tuple[float, float]:
        """The time lost to ``event`` up to ``tau`` and its delta-method
        variance over every cause's parameters."""
        validate_cif_event(event)
        self._check_event(event)
        tau = float(tau)
        if not np.isfinite(tau) or tau < 0:
            raise ValueError(
                f"tau must be a finite number at least 0; got {tau!r}."
            )
        try:
            cov = self.covariance()
        except ValueError as err:
            raise ValueError(
                f"{who} has no standard error of the time lost: {err}"
            ) from err
        mu = self._rmtl_at(event, tau)

        def rmtl_of(values: npt.NDArray) -> npt.NDArray:
            with ignoring_warnings():
                fit = self.with_params(values)
                return np.array([fit._rmtl_at(event, tau)])

        var = float(delta_variance(rmtl_of, self._estimates(), cov, 1)[0])
        return mu, max(var, 0.0)

    @wald_needs_a_maximum
    def rmtl(
        self,
        event: Any,
        tau: float | None = None,
        alpha_ci: float = 0.05,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> dict:
        r"""
        Restricted mean time lost to cause ``event`` up to ``tau``, with
        inference: the area under the fitted cumulative incidence, as
        ``CompetingRisks.rmtl`` gives it from the non-parametric estimate,

        .. math::
            \text{RMTL}_k(\tau) = \int_0^\tau \text{CIF}_k(t)\,dt,

        to the accuracy of :meth:`cif` (about :math:`10^{-11}`, relative),
        however long ``tau`` is beside the lives. The
        standard error is the delta method's over every cause's
        parameters (:meth:`covariance`), with the gradient by central
        differences, and the interval is that Wald bound on the logit of
        ``rmtl / tau``, so it stays inside ``(0, tau)``, as the parametric
        ``rmst``.

        Parameters
        ----------
        event : hashable
            The cause.
        tau : scalar, optional
            The horizon; defaults to the largest observed time. A ``tau``
            past the data is allowed: the fitted distributions
            extrapolate.
        alpha_ci : scalar, optional
            Significance level for the interval (default 0.05).
        method : ('wald', 'lr', 'bootstrap', 'bca'), str, optional
            The kind of interval. ``'wald'`` (the default) is the
            delta-method interval described above. ``'lr'`` is the
            profile-likelihood interval: the values of the time lost
            whose profile deviance over every cause's parameters is
            within the chi-squared critical value (searched on the logit
            of ``rmtl / tau``), as :meth:`cb` takes it. ``'bootstrap'``
            is the percentile interval over ``n_boot`` case-bootstrap
            refits, as :meth:`cb` takes it (a resample with no failure of
            ``event`` has lost no time to it: 0). ``'bca'`` is the BCa
            interval of the same refits, as :meth:`cb` takes it. ``'lr'``
            needs the causes' data and ``'bootstrap'`` and ``'bca'`` the
            rows of a fit, which ``from_dict`` does not restore.
        n_boot : int, optional
            The number of bootstrap refits, with ``method='bootstrap'``.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------
        dict
            ``{"rmtl", "se", "lower", "upper", "tau"}``. ``se`` is the
            delta-method standard error whatever the ``method`` (``nan``
            where the model has no covariance).

        Raises
        ------
        ValueError
            If ``event`` is not a cause, ``tau`` is negative or not
            finite, or the model has no covariance (see
            :meth:`covariance`).

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Exponential)
        >>> res = model.rmtl('a', tau=8)
        >>> print(round(res["rmtl"], 4), round(res["se"], 4))
        2.0452 0.7458
        """
        method = check_bound_method(self, "rmtl", method, _CB_METHODS)
        check_alpha_ci(alpha_ci)
        validate_cif_event(event)
        self._check_event(event)
        if tau is None:
            tau = self._rmtl_default_tau("rmtl")
        tau = float(tau)
        if not np.isfinite(tau) or tau < 0:
            raise ValueError(
                f"tau must be a finite number at least 0; got {tau!r}."
            )
        warn_past_tested(alpha_ci, method)
        if method == "wald":
            mu, var = self._rmtl_estimate(event, tau)
            return rmtl_result(mu, var, tau, alpha_ci, "logit")
        if method == "lr":
            region = self._lr_region()
        else:
            _bounds.check_rows(self, method)
        try:
            mu, var = self._rmtl_estimate(event, tau)
        except ValueError:
            # (no covariance: no standard error, the interval regardless)
            mu, var = self._rmtl_at(event, tau), np.nan
        out = rmtl_result(mu, var, tau, alpha_ci, "logit")
        if not 0 < mu < tau:
            # No time can be lost yet (or all of it): nothing to bound.
            out["lower"] = out["upper"] = mu
            if (
                method == "lr"
                and tau > 0
                and _bounds.share_missed(
                    self.with_params,
                    region,
                    lambda m: m._rmtl_at(event, tau) / tau,
                    mu / tau,
                    alpha_ci,
                    "two-sided",
                )
            ):
                _bounds.warn_not_searched(self)
            return out
        if method == "lr":

            def psi(m: Any) -> float:
                v = m._rmtl_at(event, tau)
                return float(np.log(v) - np.log(tau - v))

            lo, hi = tau * expit(
                _bounds.profile(
                    self.with_params, region, psi, alpha_ci, "two-sided"
                )
            )
        else:
            from surpyval._bootstrap import percentile_interval

            found = _bounds.refits(self, n_boot, random_state)
            alternative = _bounds.no_refits_alternative(self)
            found.warn(
                advice="treat the interval as rough"
                + ("" if alternative is None else f", or use {alternative}"),
                what="interval",
            )
            draws = np.empty((len(found.fits), 1))
            with np.errstate(all="ignore"):
                for b, fit in enumerate(found.fits):
                    draws[b] = _bounds.refit_value(
                        fit, "rmtl", np.array([tau]), event
                    )
            if method == "bca":
                lo, hi = np.ravel(
                    _bounds.bca(
                        self,
                        draws,
                        [mu],
                        lambda fit: _bounds.refit_value(
                            fit, "rmtl", np.array([tau]), event
                        ),
                        alpha_ci,
                        "two-sided",
                        alternative,
                    )
                )
            else:
                lo, hi = np.ravel(
                    percentile_interval(
                        draws,
                        alpha_ci,
                        "two-sided",
                        [mu],
                        alternative=alternative,
                    )
                )
        out["lower"], out["upper"] = float(lo), float(hi)
        return out

    # -- goodness of fit (the joint likelihood factorises over causes) ----

    @property
    def maximum(self) -> str:
        """What the causes' fits reached, one of ``MAXIMUM_STATES``
        (``surpyval.utils.no_maximum``): the worst of the causes' own
        ``maximum``, since the joint likelihood is maximised a cause at a
        time (principles 12 and 13); with left- or interval-censored rows,
        what the joint fit reached, which every cause's model carries.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8]
        >>> e = ["a", "b", "a", "b", "a", "b", "a", "b"]
        >>> ParametricCompetingRisks.fit(x, e, dist=Exponential).maximum
        'verified'
        """
        return combined_maximum(
            likelihood_maximum(self.models[k]) for k in self.causes
        )

    @property
    def maximum_gap(self) -> "float | None":
        """The most the log-likelihood can be below its maximum, where
        that is proven of every cause's fit (:attr:`maximum`
        ``"verified"``), or of their fit together; otherwise ``None``."""
        if self._joint is not None:
            # (one gap, which every cause's model carries)
            return getattr(self.models[self.causes[0]], "maximum_gap", None)
        return combined_gap(self.models[k] for k in self.causes)

    def neg_ll(self) -> float:
        """Total negative log-likelihood: the sum over the per-cause fits,
        or the joint fit's where there are left- or interval-censored
        rows.

        Where causes can fail at the same instant (two causes on counts,
        say) the sum is what the fits maximise, but not the log of the
        chance of the data under the model, whose hazards add there: at
        each such instant that differs by ``(n - d) log(1 - sum h) -
        sum((n - d_k) log(1 - h_k))``. Two Geometric causes with hazards
        0.5 and 0.4 are far from independent there, and ``neg_ll`` (and
        ``aic`` and ``bic`` with it) is larger than the model's own."""
        if self._joint is not None:
            return float(self._joint["neg_ll"])
        return super().neg_ll()

    def aic(self) -> float:
        """Akaike information criterion of the joint model,
        ``2 K + 2 neg_ll`` with ``K`` the number of parameters estimated
        over all causes: the sum of the causes' AICs, since both terms
        add over causes."""
        if self._joint is not None:
            return float(2 * self._joint["k"] + 2 * self._joint["neg_ll"])
        return float(sum(self.models[k].aic() for k in self.causes))

    def _parts(self) -> list:
        return [self.models[k] for k in self.causes]

    def _ic_terms(self) -> tuple[int, float]:
        # The parameters estimated over every cause, and the sample size of
        # the whole data (see bic): every failure, in a window or not.
        if self._joint is not None:
            return int(self._joint["k"]), float(self._joint["n"])
        return summed_ic_terms([self.models[k] for k in self.causes])

    # -- helpers ----------------------------------------------------------

    def _check_event(self, event: Any) -> None:
        if event not in self.models:
            raise unknown_cause_error(event, self.causes)

    # -- construction -----------------------------------------------------

    @classmethod
    def from_fitted(cls, models: dict) -> ParametricCompetingRisks:
        """
        Assemble a competing-risks model from already-fitted single-cause
        models -- one per cause -- instead of fitting them here.

        Each cause's model may be of a completely different family: a Weibull
        with a limited-failure (cure) fraction for one cause, a LogNormal for
        another, a discrete distribution for a third, and so on. The only
        requirement is that every model exposes the standard surpyval model
        interface (``sf`` / ``ff`` / ``df`` / ``hf`` / ``Hf``, and the
        quantile function ``qf``, over which the cumulative incidence is
        integrated and the samples are drawn); the cumulative incidence,
        all-cause survival and sampling are then assembled from them exactly
        as for a :meth:`fit` model.

        This is the right entry point when each cause has been modelled
        separately -- for example fitted with its own distribution, offset,
        limited-failure or zero-inflated options -- and you want to combine
        them into one competing-risks object.

        Parameters
        ----------
        models : dict or sequence
            Either a ``{cause: model}`` mapping, or a sequence of models whose
            causes are taken to be their positions ``0, 1, 2, ...``.

        Returns
        -------
        ParametricCompetingRisks
            The assembled model.

        Raises
        ------
        ValueError
            If there is no model, a model lacks one of those methods, or
            the causes' ``f0`` (their shares of units failed at time 0)
            add to more than 1.

        Notes
        -----
        Each per-cause model should be fitted to the *cause-specific* view of
        the data (that cause's events observed, every other cause's events and
        every censored unit treated as right-censored) for the assembled CIFs
        to be the competing-risks quantities. If the causes carry a cure
        fraction the all-cause survival need not fall to zero, so the cause
        probabilities need not sum to one -- some units never fail.
        """
        if isinstance(models, dict):
            mapping = dict(models)
        else:
            mapping = {i: m for i, m in enumerate(models)}
        if len(mapping) == 0:
            raise ValueError("At least one cause model is required.")
        for k, m in mapping.items():
            missing = [
                a
                for a in ("sf", "ff", "df", "hf", "Hf", "qf")
                if not callable(getattr(m, a, None))
            ]
            if missing:
                raise ValueError(
                    "Model for cause {!r} is missing the method(s) {}; it "
                    "does not look like a fitted surpyval model.".format(
                        k, missing
                    )
                )
        stepped = [k for k, m in mapping.items() if _is_nonparametric(m)]
        if stepped:
            raise ValueError(
                "from_fitted takes parametric models, and the model for "
                "cause(s) {} is a non-parametric estimate (Kaplan-Meier and "
                "the like), whose incidence this model cannot integrate. "
                "Estimate the incidences from the data with "
                "surpyval.CompetingRisks.fit(x, e) (Aalen-Johansen), or fit "
                "a distribution to each cause.".format(
                    ", ".join(repr(k) for k in stepped)
                )
            )
        check_masses_at_zero(mapping)
        _check_whole_offsets(mapping)
        return cls._assembled(mapping)

    @classmethod
    def _assembled(cls, mapping: dict) -> ParametricCompetingRisks:
        """The model of the causes' models ``mapping``, unchecked."""
        causes = ordered_labels(mapping)

        model = cls()
        model.causes = causes
        model.models = mapping
        return model

    @classmethod
    @takes_unit
    @accepts_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        e: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        dist: Any = Weibull,
        how: str = "MLE",
        tl: npt.ArrayLike | float | None = None,
    ) -> ParametricCompetingRisks:
        """
        Fit a parametric distribution to each cause's cause-specific hazard.

        Parameters
        ----------
        x : array_like
            Observed times; for an interval-censored row, its ``[xl, xr]``
            (a row of two values, as every SurPyval fit takes it).
        e : array_like
            The cause of each observation: any hashable labels (integers,
            strings, tuples, or a mix), kept in sorted order in ``causes``.
            A missing value (``None`` / ``NaN``) marks a censored
            observation with no attributed cause.
        c : array_like, optional
            Censoring flag: 0 a failure at ``x``, 1 right censored (still
            working at ``x``), -1 left censored (found failed from its
            cause at ``x``, at some time before, or since ``tl``), 2
            interval censored (failed from its cause in ``(xl, xr]``). If
            omitted it is derived from ``e`` -- a missing event is
            censored, an event present is observed -- so data can be
            passed as ``(x, e)`` alone. A left- or interval-censored row
            may have no cause (a unit found failed, its cause not
            recorded); with any such row the causes are fitted jointly
            (see Notes).
        n : array_like, optional
            Counts per observation.
        dist : ParametricFitter or dict, optional
            The distribution fitted to each cause (default ``Weibull``). Pass a
            ``{cause: distribution}`` mapping, with an entry for every cause,
            to use a different distribution per cause.
        how : str, optional
            Estimation method passed to each distribution's ``fit`` (default
            ``"MLE"``).
        tl : array_like or scalar, optional
            Left truncation (delayed entry): the time each unit came under
            observation, a scalar for every unit, as the univariate
            ``fit`` takes it. A unit seen only from ``tl`` (say, when the
            maintenance records start) counts as at risk only after it.

        Returns
        -------
        ParametricCompetingRisks
            The fitted model.

        Notes
        -----
        Left truncation keeps the likelihood factorising across causes:
        a unit entering at :math:`t_l` contributes
        :math:`\\prod_k h_k(x)^{\\delta_k} S_k(x) / S_k(t_l)`, so each cause's
        distribution is fitted with the same ``tl``.

        Left and interval censoring do not factorise. A unit found failed
        from cause :math:`k` in :math:`(x_l, x_r]` contributes the
        probability of that, :math:`(\\mathrm{CIF}_k(x_r) -
        \\mathrm{CIF}_k(x_l)) / S(t_l)`, an integral of the all-cause
        survival (a left-censored row is the window from its entry
        ``tl``, or from the start). A unit found failed in the window
        from a cause not recorded contributes the probability of a
        failure of any cause there, :math:`(S(x_l) - S(x_r)) / S(t_l)`,
        the all-cause survival over the window (the sum of the causes'
        terms); this assumes that whether a cause goes unrecorded does
        not depend on which cause it was. So with any such row the causes are
        fitted together, by maximum likelihood over every cause's
        parameters at once (``how="MLE"`` only, continuous
        distributions); the integral is taken by Gauss-Legendre
        quadrature on the cause's probability scale. The covariance is
        then the inverse of the joint Hessian, with terms between causes
        (see :meth:`covariance`), and each cause's model in ``models``
        carries the parameters and its block of it, but not the data, so
        its own ``neg_ll``, ``aic``, likelihood-ratio and bootstrap
        bounds are not available: use this model's (``cb(x, event=k,
        on="sf", method="lr")`` or ``method="bootstrap"``, over the
        joint likelihood). Fitting each cause as
        a univariate model with the other causes' events right censored
        would be an approximation, not this model's likelihood (it is the
        starting point of the search). Without such rows the fit is a
        cause at a time, as before. Right truncation is not taken.

        Examples
        --------
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', None, 'b', 'a']
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Exponential)
        >>> model.cif([5, 10], 'a').round(4)
        array([0.323 , 0.4791])
        >>> round(model.probability_of_cause('a'), 4)
        np.float64(0.625)

        With failures found at inspections -- a window ``[xl, xr]``
        flagged 2, or one found at the first inspection flagged -1 -- the
        causes are fitted together, and their estimates are correlated:

        >>> x = [[2, 2], [2, 4], [4, 6], [5, 5], [6, 8], [7, 7], [8, 10],
        ...      [9, 9], [10, 10], [12, 12]]
        >>> e = ['a', 'b', 'a', 'b', 'a', 'a', 'b', None, 'a', None]
        >>> c = [-1, 2, 2, 0, 2, 0, 2, 1, 0, 1]
        >>> joint = ParametricCompetingRisks.fit(x, e, c=c, dist=Exponential)
        >>> joint.params.round(4)
        array([0.0737, 0.0442])
        >>> joint.covariance().round(6)
        array([[1.09e-03, 1.00e-06],
               [1.00e-06, 6.53e-04]])
        """
        x, c, n, e, t = _validate(x, c, n, e, tl)
        truncated = tl is not None
        failed = c != 1
        warn_few_events(
            event_counts(e, failed, n, ordered_labels(e[failed])),
            "each such cause's distribution, and the cumulative incidence "
            "and bounds built on it, rest on few failures. Check how wide "
            "cb() is, give the cause a one-parameter distribution "
            "(dist={cause: Exponential, ...}), or use the non-parametric "
            "CompetingRisks.",
        )
        model = cls._fit_arrays(x, c, n, e, t, dist, how, truncated)
        # The rows, for the bootstrap's resamples (not saved by to_dict).
        model._fit_rows = {
            "rows": (x, c, n, e, t),
            "n": n,
            "dist": dist,
            "how": how,
            "truncated": truncated,
        }
        return model

    @classmethod
    def _fit_arrays(
        cls,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        e: npt.NDArray,
        t: npt.NDArray,
        dist: Any,
        how: str,
        truncated: bool,
        init: npt.NDArray | None = None,
    ) -> ParametricCompetingRisks:
        """The fit of :meth:`fit` to checked rows: jointly with left- or
        interval-censored rows (from ``init``, where given), else a cause
        at a time."""
        if ((c == -1) | (c == 2)).any():
            return cls._fit_joint(x, c, n, e, t, dist, how, init)

        causes = ordered_labels(e[c == 0])
        if not causes:
            raise ValueError("No observed events to fit a cause to.")
        _check_counts(x, c, e, dist)
        if isinstance(dist, dict):
            missing = [k for k in causes if k not in dist]
            if missing:
                raise ValueError(
                    "`dist` has no distribution for the cause(s) {}; give "
                    "one for every cause {}.".format(missing, causes)
                )

        models = {}
        for k in causes:
            # Cause k observed where its event occurred; every other event and
            # every censored row is right-censored for cause k.
            c_k = np.where(label_mask(e, k) & (c == 0), 0, 1).astype(int)
            distribution = dist[k] if isinstance(dist, dict) else dist
            require_distribution(distribution, "ParametricCompetingRisks.fit")
            # The same entry time for every cause (left truncation
            # factorises; see Notes).
            extra = {"t": t} if truncated else {}
            with refused_in(f"cause {k!r}"):
                models[k] = distribution.fit(x=x, c=c_k, n=n, how=how, **extra)

        model = cls()
        model.causes = causes
        model.models = models
        return model

    @classmethod
    @takes_unit
    @accepts_surpyval_data
    def fit_bayes(
        cls,
        x: npt.ArrayLike,
        e: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        dist: Any = Weibull,
        tl: npt.ArrayLike | float | None = None,
        *,
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
        importance: bool = False,
    ) -> Any:
        """
        Fit each cause's distribution by Bayes' rule: priors on its
        parameters times the likelihood ``fit`` uses.

        With exact failures and right censoring (and left truncation)
        the likelihood factorises over the causes, so with priors
        stated a cause at a time each cause has its own posterior,
        computed exactly as ``dist.fit_bayes`` computes it with the
        other causes' failures right censored (the grid for up to three
        free parameters: exact). Nothing else is fitted: the result
        combines the causes' fits.

        A unit found failed from cause :math:`k` in a window
        :math:`(x_l, x_r]` (``c`` of 2, or -1 for a window from its
        entry or the start) contributes the probability that its first
        failure came in the window and was cause :math:`k`'s,
        :math:`\\int_{x_l}^{x_r} h_k(u) S(u)\\,du` with :math:`S` the
        all-cause survival -- the cause's sub-density over the window,
        not :math:`F_k(x_r) - F_k(x_l)` of the cause alone -- which is
        the likelihood :meth:`fit` maximises. It holds every cause's
        parameters, so with such rows the causes are fitted together:
        one posterior over all of their parameters (the grid for up to
        three free parameters in all, Laplace beyond), and the causes'
        posteriors are then dependent (``model.joint`` is True).

        Parameters
        ----------
        x, e, c, n, dist, tl
            The data and the distributions, as for :meth:`fit`: exact
            failures, right censoring, failures found in a window (with
            their cause) and left truncation.
        priors : optional
            One set of priors for every cause (as ``dist.fit_bayes``
            takes: ``{"beta": ...}``), or a set a cause, ``{cause:
            {"beta": ...}}`` (a cause left out has none: its parameters
            are flat on their unconstrained scale, allowed where its
            data determine them). With failures found in a window the
            priors are taken a parameter at a time (no joint prior).
        method, points, importance
            As for ``dist.fit_bayes``.

        Returns
        -------
        surpyval.univariate.competing_risks.parametric.bayes.BayesianCompetingRisks
            ``models`` (each cause's
            :class:`~surpyval.bayes.BayesianParametric`); the predictive
            ``sf``, ``ff``, ``cif``, ``qf`` for a new unit; ``cri(x,
            event)`` on a cause's cumulative incidence or the all-cause
            survival, and ``quantile_cri(p)`` on the all-cause B-life.

        Examples
        --------
        >>> import surpyval as sp
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [12, 25, 31, 40, 44, 52, 60, 71, 80, 80]
        >>> e = ["wear", "crack", "wear", "wear", "crack", "wear", "crack",
        ...      "wear", None, None]
        >>> model = ParametricCompetingRisks.fit_bayes(
        ...     x, e, dist=sp.Exponential)
        >>> model.method
        {'crack': 'grid', 'wear': 'grid'}
        >>> b10 = model.quantile_cri(0.1)    # the all-cause B10 life
        >>> b10.shape
        (2,)
        """
        from surpyval.univariate.competing_risks.parametric import bayes

        return bayes.fit(
            cls,
            x,
            e,
            c,
            n,
            dist,
            tl,
            priors=priors,
            method=method,
            points=points,
            importance=importance,
        )

    @classmethod
    def _fit_joint(
        cls,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        e: npt.NDArray,
        t: npt.NDArray,
        dist: Any,
        how: str,
        init: npt.NDArray | None = None,
    ) -> ParametricCompetingRisks:
        """The fit of data with left- or interval-censored rows: every
        cause's parameters at once (see the Notes of :meth:`fit`), from
        ``init`` where given (a bootstrap refit, from the estimate)."""
        if how != "MLE":
            raise ValueError(
                f"how={how!r}: data with left- or interval-censored rows "
                "(c = -1 or 2) are fitted by maximum likelihood over every "
                "cause at once; use how='MLE'."
            )
        causes = ordered_labels(e[c != 1])
        check_some_cause(causes, c)
        if isinstance(dist, dict):
            missing = [k for k in causes if k not in dist]
            if missing:
                raise ValueError(
                    "`dist` has no distribution for the cause(s) {}; give "
                    "one for every cause {}.".format(missing, causes)
                )
        dists = [dist[k] if isinstance(dist, dict) else dist for k in causes]
        for one in dists:
            require_distribution(one, "ParametricCompetingRisks.fit")
        data = joint.prepare(causes, dists, x, c, n, e, t)
        power, rows = constant_power_of(dists), None
        if power is not None:
            rows = constant_rate_rows(causes, x, c, n, e, t[:, 0], power)
            refuse_constant_rates(rows)
        doubts: dict = {}
        milder = init is None
        if init is None:
            init, doubts = joint.start(causes, dists, x, c, n, e, t)

        def other() -> npt.NDArray | None:
            return joint.milder_start(causes, dists, x, c, n, e, t)

        begins = min(float(d.support[0]) for d in dists)
        rows_seen = (x, c, n, e, t[:, 0])

        def at_one_age(params: list) -> bool:
            laws = {
                k: d.from_params(p) for k, d, p in zip(causes, dists, params)
            }
            return bool(gathered(laws, causes, *rows_seen))

        def refused(theta: npt.NDArray) -> bool:
            # (what ``searched`` refuses, wherever the search goes on to: with
            # a law of a location and a slope, or near the most that there
            # is, ``settled`` can yet tell of the fit as having run off)
            params = joint.split(theta, data.sizes)
            return at_one_age(params) and not at_a_limit(
                *rows_seen, begins, float(joint.neg_ll(theta, data))
            )

        asked = doubts and not fitted_anyway() and not can_run_off(dists)

        def came_to(fit: joint.JointFit) -> str:
            if at_a_limit(*rows_seen, begins, fit.neg_ll) or at_one_age(
                fit.params
            ):
                return "unverified"
            return fit.maximum

        doubted = [k for k, z in enumerate(causes) if f"cause {z!r}" in doubts]
        firsts: list = []

        def first() -> joint.JointFit:
            fit = joint.fit(
                data,
                init,
                other if milder else None,
                refused if asked else None,
            )
            firsts.append(came_to(fit))
            return fit

        # (refused, where the data are too few, only if nothing is known of
        # the fit: not one that is told of as having run off, nor one whose
        # first search passed its checks)
        found = searched(
            lambda: joint.settled(
                causes, dists, data, first, rows_seen, doubted
            ),
            lambda fit: (
                reached(True)
                if firsts[0] in PASSED_CHECKS
                or fit.maximum == "no finite maximum"
                else came_to(fit)
            ),
            doubts,
            "ParametricCompetingRisks.fit",
            ADVICE,
        )
        fitted = [d.from_params(p) for d, p in zip(dists, found.params)]
        state, gap = found.maximum, None
        if rows is not None and state == reached(True):
            gap = constant_rate_gap(rows, fitted, found.neg_ll)
            state = reached(True, proven=gap is not None)
        models = {}
        start = 0
        for k, model, p in zip(causes, fitted, found.params):
            stop = start + p.size
            # The cause's parameters and its block of the joint covariance:
            # its Wald bounds hold; it has no data of its own.
            model.method = "MLE"
            # (what the joint fit reached, the gap that of all the causes)
            model.maximum, model.maximum_gap = state, gap
            if found.covariance is not None:
                block = np.array(found.covariance[start:stop, start:stop])
                model.hess_inv = block
                model._covariance = block
            models[k] = model
            start = stop
        out = cls()
        out.causes = causes
        out.models = models
        out._fitted_jointly = True
        out._joint = {
            "covariance": found.covariance,
            "neg_ll": found.neg_ll,
            "k": found.k,
            "n": found.n_ic,
        }
        # What the likelihood-ratio bounds need: the prepared data (its
        # quadrature set at the estimate) and the estimate.
        out._joint_state = {
            "data": data,
            "theta": np.asarray(found.theta, dtype=float),
            "dists": dists,
        }
        return out

    @classmethod
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str | None,
        e_col: str,
        c_col: str | None = None,
        n_col: str | None = None,
        dist: Any = Weibull,
        how: str = "MLE",
        tl_col: str | float | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
    ) -> ParametricCompetingRisks:
        """
        Fit from the columns of a :class:`pandas.DataFrame`; see :meth:`fit`.

        Parameters
        ----------
        df : DataFrame
            The data.
        x_col, e_col : str
            The time and cause columns. ``x_col`` is ``None`` where the
            times are given as windows, by ``xl_col`` and ``xr_col``.
        c_col, n_col : str, optional
            The censoring-flag and count columns.
        dist, how : optional
            As for :meth:`fit`.
        tl_col : str or scalar, optional
            The column of each unit's left truncation (entry) time, or a
            number for every unit; the ``tl`` of :meth:`fit` (#571).
        xl_col, xr_col : str, optional
            In place of ``x_col``: the columns of each row's lower and
            upper time, ``[xl, xr]`` in :meth:`fit` (equal for a failure
            or censoring at one time; a blank lower end is a row left
            censored at the upper one, a blank upper end one right
            censored at the lower one). Given with ``x_col``, each row is
            an exact time in ``x_col`` (``xl_col`` and ``xr_col`` blank) or
            a window in these (``x_col`` blank); a row giving both is left
            out, with a warning.

        Returns
        -------
        ParametricCompetingRisks
            The fitted model.
        """
        x, e, c, n, tl = _frame_arrays(
            df, x_col, e_col, c_col, n_col, tl_col, xl_col, xr_col
        )
        model = cls.fit(x, e, c=c, n=n, dist=dist, how=how, tl=tl)
        return model

    @classmethod
    @takes_unit
    def fit_bayes_from_df(
        cls,
        df: Any,
        x_col: str | None,
        e_col: str,
        c_col: str | None = None,
        n_col: str | None = None,
        *,
        dist: Any = Weibull,
        tl_col: str | float | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
        importance: bool = False,
    ) -> Any:
        """
        :meth:`fit_bayes` on the columns of a :class:`pandas.DataFrame`,
        named as :meth:`fit_from_df` names them (``xl_col`` and
        ``xr_col`` for windows, ``tl_col`` for entry times). ``dist``,
        ``priors``, ``method``, ``points`` and ``importance`` are
        :meth:`fit_bayes`'s, passed to it unchanged.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import Exponential
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> df = pd.DataFrame({
        ...     "hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ...     "cause": ["a", "b", "a", None, "a", "b", "a", None, "b",
        ...               "a"],
        ... })
        >>> model = ParametricCompetingRisks.fit_bayes_from_df(
        ...     df, "hours", "cause", dist=Exponential)
        >>> model.causes
        ['a', 'b']
        """
        x, e, c, n, tl = _frame_arrays(
            df, x_col, e_col, c_col, n_col, tl_col, xl_col, xr_col
        )
        return cls.fit_bayes(
            x,
            e,
            c=c,
            n=n,
            dist=dist,
            tl=tl,
            priors=priors,
            method=method,
            points=points,
            importance=importance,
        )


def _ff_limit(model: Any) -> float:
    """``lim F(t)`` as ``t -> inf``: 1, or the cure ceiling of a
    limited-failure model.

    ``ff(inf)`` gives it for most families; a few formulas evaluate
    ``inf / inf`` there (the LogLogistic), so fall back to the last finite
    value of ``ff`` on a geometric grid of large times (``ff`` is monotone).
    """
    with np.errstate(all="ignore"):
        val = float(np.ravel(model.ff(np.inf))[0])
        if np.isfinite(val):
            return min(max(val, 0.0), 1.0)
        grid = np.logspace(0, 300, 301)
        vals = np.asarray(model.ff(grid), dtype=float).ravel()
    finite = vals[np.isfinite(vals)]
    return float(min(max(finite[-1], 0.0), 1.0)) if finite.size else 1.0


def _from_start(model: Any) -> Early:
    """The cause ``model`` by the age from the start of its life, its offset
    ``gamma``, for the failures next to it (:class:`~.._early_ages.EarlyAges`).
    A small age added to an offset is lost; here it is not."""
    start, bare, ratio, power = 0.0, model, 1.0, 1.0
    if type(model) is Parametric:
        if model.gamma != 0:
            start, bare = float(model.gamma), copy.copy(model)
            bare.gamma = 0.0
        ratio = float(model.hr)
        if type(model.dist) is type(ExpoWeibull):
            power = float(model.params[2])
    return Early(
        start,
        bare.ff,
        integrand_function(bare, _formula(bare, "sf")),
        integrand_function(bare, _formula(bare, "qf")),
        _ff_limit(model),
        ratio,
        power,
    )


def _cause_covariance_names(model: Any) -> list[str]:
    """The names of a cause's covariance rows: its ``covariance_names``,
    or its ``parameter_names`` for a model without them."""
    names = getattr(model, "covariance_names", None)
    if names is None:
        names = model.parameter_names
    return list(names)


def _cause_estimates(model: Any) -> npt.NDArray:
    """A cause's fitted values in the order of its covariance names: its
    own ``_estimates()`` where it has one, else (a ``Parametric``) its
    parameters, then ``lfp_p`` and ``f0`` where it has them."""
    own = getattr(model, "_estimates", None)
    if callable(own):
        return np.ravel(np.asarray(own(), dtype=float))
    values = list(np.ravel(np.asarray(model.params, dtype=float)))
    if isinstance(model, Parametric):
        if model.lfp:
            values.append(float(model.lfp_p))
        if model.zi:
            values.append(float(model.f0))
    if len(values) != len(_cause_covariance_names(model)):
        raise ValueError(
            "{}'s parameters do not line up with its covariance_names {}, "
            "so it cannot be part of the competing-risks covariance".format(
                type(model).__name__, _cause_covariance_names(model)
            )
        )
    return np.asarray(values, dtype=float)


def _rebuild_cause(k: Any, model: Any, values: npt.NDArray, gamma: Any) -> Any:
    """Cause ``k``'s model at ``values`` (its covariance names' order, or
    its distribution's parameters only), keeping its options. A
    ``Parametric`` is rebuilt by its distribution's ``from_params``, with
    its offset, ``lfp_p`` and ``f0`` kept unless ``values`` or ``gamma``
    give them; any other model by its own ``with_params``."""
    if isinstance(model, Parametric):
        n_core = len(model.parameter_names)
        extras = dict(model.extras)
        names = _cause_covariance_names(model)
        for name, value in zip(names[n_core:], values[n_core:]):
            extras[name] = float(value)
        if gamma is not None:
            if not model.offset:
                raise ValueError(
                    f"cause {k!r} was not fitted with an offset, so "
                    "'gamma' has no offset of it to replace; leave the "
                    "cause out of 'gamma'"
                )
            extras["gamma"] = float(gamma)
        return model.dist.from_params(
            values[:n_core], **extras, unit=model.unit
        )
    if gamma is not None:
        raise ValueError(
            f"cause {k!r} is not a Parametric model with an offset; leave "
            "it out of 'gamma'"
        )
    rebuild = getattr(model, "with_params", None)
    if not callable(rebuild):
        raise ValueError(
            f"cause {k!r}'s model ({type(model).__name__}) has no "
            "with_params, so it cannot be rebuilt from parameters"
        )
    return rebuild(values)


#: The most counts of another cause the incidence's integral is split at.
_MOST_SPLITS = 256


def _on_counts(model: Any) -> bool:
    """Whether the cause ``model`` fails at whole counts only and holds
    steady between them: a distribution on counts, or a mixture of one."""
    return type(model) in (Parametric, MixtureModel) and bool(
        getattr(model.dist, "_on_counts", False)
    )


def _first_count(model: Any) -> float:
    """The first count of a cause on counts (:func:`_on_counts`)."""
    with np.errstate(all="ignore"), ignoring_warnings():
        return float(np.ravel(model.qf(np.array([1e-300])))[0])


def _has_many_counts(model: Any) -> bool:
    """Whether a cause on counts has more of them than the integral of
    another's incidence is split at (:func:`_counts`)."""
    first = _first_count(model)
    return np.isfinite(first) and not _counts(model).size


def _check_whole_offsets(models: dict) -> None:
    """Refuse a cause on counts whose offset is not a whole number: its
    failures would be at times no other cause's count, and no sum over
    counts, can meet."""
    for k, model in models.items():
        gamma = float(getattr(model, "gamma", 0) or 0)
        if _on_counts(model) and gamma != np.round(gamma):
            raise ValueError(
                f"Cause {k!r} is on counts with an offset gamma = {gamma:g}: "
                "beside other causes the offset of a distribution on counts "
                "must be a whole number. Give it one, or measure the times "
                "of every cause in a unit in which it is."
            )


def _check_counts(
    x: npt.NDArray, c: npt.NDArray, e: npt.NDArray, dist: Any
) -> None:
    """Say how to give the times of other failures where a cause on counts
    is fitted beside a continuous one: every cause's fit sees every time,
    and a cause on counts takes whole ones only."""
    if np.ndim(x) != 1:
        return
    x = np.asarray(x, dtype=float)
    between = np.isfinite(x) & (x != np.round(x))
    if not between.any():
        return
    for k in ordered_labels(e[c == 0]):
        fitted = dist.get(k) if isinstance(dist, dict) else dist
        if not getattr(fitted, "_on_counts", False):
            continue
        own = label_mask(e, k) & (c == 0)
        if (between & ~own).any() and not (between & own).any():
            raise ValueError(
                f"Cause {k!r} is on counts, and its fit sees the times of "
                "the other causes' failures and of the censored units, some "
                f"of which are not whole ({x[between][0]:g}). Round those "
                "DOWN to the count before them: a unit that fails of another "
                "cause, or leaves, between two counts was still at risk at "
                "the first of them and not at the next (rounding to the "
                "nearest count biases the fit)."
            )


def _is_nonparametric(model: Any) -> bool:
    """Whether ``model`` is a non-parametric estimate of a distribution."""
    return isinstance(model, NonParametric)


class _Beside:
    """The incidence of a continuous cause ``model`` beside the continuous
    causes ``others`` alone."""

    def __init__(self, model: Any, others: list) -> None:
        self.model, self.others = model, others
        self.pair = ParametricCompetingRisks.from_fitted(
            {0: model, **{j + 1: m for j, m in enumerate(others)}}
        )

    def cif(self, t: npt.NDArray) -> npt.NDArray:
        # (by the survivals alone: the model these are part of adds the
        # causes' failures at one instant)
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return self.pair._incidence_apart(t, 0)

    def rate(self, t: npt.NDArray) -> npt.NDArray:
        out = np.asarray(self.model.df(t), dtype=float)
        for m in self.others:
            out = out * np.asarray(m.sf(t), dtype=float)
        return out


def _sharp_times(models: list) -> list[float]:
    """The times at which the functions of the continuous causes ``models``
    may start, end, jump, or fall within a few counts."""
    times = [0.0]
    for m in models:
        times.extend(getattr(m, "support", (-np.inf, np.inf)))
        times.extend(describe(m).points)
        if type(m) is Parametric:
            lo, hi = _fall(m)
            if hi - lo < 3.0:
                times.extend((lo, hi))
    return [float(t) for t in times if np.isfinite(t)]


def _counts(model: Any) -> npt.NDArray:
    """The counts at which the survival of the cause ``model`` steps, all
    but 1e-16 of its probability between the first and the last: none
    where it is not a distribution on counts (:func:`_on_counts`), where its
    survival does not step (a fixed probability of failing), or where there
    are more than :data:`_MOST_SPLITS`
    (:func:`~.._assembly.integral_over_counts` adds those up)."""
    none = np.empty(0)
    if not _on_counts(model):
        return none
    with np.errstate(all="ignore"), ignoring_warnings():
        ends = np.array([1e-16, 0.5, 1 - 1e-16])
        lo, mid, hi = np.asarray(model.qf(ends), dtype=float).ravel()
        if not (np.isfinite([lo, mid, hi]).all() and hi - lo < _MOST_SPLITS):
            return none
        s = np.asarray(model.sf(np.array([mid, mid + 0.5])), dtype=float)
    return lo + np.arange(hi - lo + 1) if s[0] == s[1] else none


def _fall(model: Any) -> tuple[float, float]:
    """The times between which the survival of a continuous cause falls,
    from its mass at 0 to its cure fraction, if any (from its start where
    some fail before the mass)."""
    start = 0.0 if model._fails_early() else float(model.f0 or 0)
    p = start + (_ff_limit(model) - start) * FALL_BETWEEN
    lo, hi = np.asarray(model.qf(p), dtype=float).ravel()
    return float(lo), float(hi)


def _known_points(model: Any, others: list[Any]) -> npt.NDArray:
    """F_k at the times where the integrand of the incidence can jump or
    kink: the cause's own support start (its quantile is flat below a
    mass there, an ``f0``), the two sides of a mass past it, each other
    cause's finite support ends (an offset ``gamma``, a bounded support's
    end), 0 where another cause has a mass ``f0`` there (its survival
    jumps), and the counts of another cause on counts (:func:`_counts`)."""
    times = [getattr(model, "support", (-np.inf, np.inf))[0]]
    if type(model) is Parametric and model._fails_early():
        # (its quantile is 0 across the mass there)
        times.extend([float(np.nextafter(0.0, -1.0)), 0.0])
    for m in others:
        times.extend(getattr(m, "support", (-np.inf, np.inf)))
        times.extend(describe(m).points)
        times.extend(_counts(m))
    finite = np.array([float(t) for t in times if np.isfinite(t)])
    if finite.size == 0:
        return np.empty(0)
    with np.errstate(all="ignore"), ignoring_warnings():
        p = np.asarray(model.ff(finite), dtype=float).ravel()
    return np.unique(p[np.isfinite(p) & (p > 0) & (p < 1)])


def _break_points(
    model: Any, others: list[Any], upper: npt.NDArray
) -> npt.NDArray:
    """The probabilities at which the incidence's integral is split, a row
    for each point of ``upper`` (the cause's F_k at its time): the known
    points, and each side of another continuous cause's fall where that is
    narrow in the point's range (:func:`narrow_falls`)."""
    known = _known_points(model, others)
    known = np.broadcast_to(known, (upper.size, known.size))
    with np.errstate(all="ignore"), ignoring_warnings():
        falls = [
            _fall(m)
            for m in others
            if type(m) is Parametric and not getattr(m.dist, "discrete", False)
        ]
        if not falls:
            return known
        return np.hstack([known, narrow_falls(model.ff, falls, upper)])
