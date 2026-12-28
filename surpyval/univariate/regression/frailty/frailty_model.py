"""The fitted shared-frailty model returned by :class:`FrailtyFitter`.

A shared-frailty model is a proportional-hazards model with an extra random
multiplier ``u`` on the hazard that is *shared* by every observation in a
group (a lot, a site, a repairable unit):

.. math::
    h(t \\mid Z, u) = u \\, h_0(t) \\, e^{\\beta' Z},

with the frailties drawn once per group from a Gamma distribution of mean 1 and
variance :math:`\\theta` (``theta``), or, with ``family="lognormal"``, as
``u = exp(w)`` with ``w`` normal of mean 0 and variance :math:`\\theta`, or
from an inverse Gaussian distribution of mean 1 and variance ``theta``
(``family="inverse_gaussian"``), or a positive stable one of index
``alpha = 1 - theta`` (``family="positive_stable"``; its Laplace transform
is ``exp(-s^alpha)``, it has no finite mean, and ``theta`` is Kendall's
tau). ``theta`` measures the unexplained between-group variability;
``theta = 0`` recovers an ordinary parametric PH model.

Because the frailty enters multiplicatively on the *cumulative* hazard, a Gamma
frailty integrates out of a group's likelihood in closed form, and the same
conjugacy gives each group's posterior frailty in closed form (a log-normal
frailty's are computed by quadrature) -- so prediction comes in two flavours:

* **marginal** (population-averaged), integrating the frailty out --
  ``S(t \\mid Z) = (1 + \\theta\\, e^{\\beta'Z} H_0(t))^{-1/\\theta}`` for the
  gamma frailty -- the right curve for a new unit from an unknown group; and
* **conditional**, on a supplied frailty value or on an *observed* group's
  posterior frailty ``S(t \\mid Z, u) = e^{-u e^{\\beta'Z} H_0(t)}``.
"""

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import ndtri as _z
from scipy.stats import norm

from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    label_to_native,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.utils import is_missing_event
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import loaded_coefficient_names
from surpyval.utils.linalg import (
    no_wald_at_an_end,
    param_name,
    standard_errors_of,
    warn_wald_undefined,
)
from surpyval.utils.no_maximum import (
    edge_line,
    maximum_entry,
    restored_gap,
    restored_maximum,
    unverified_line,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
    numeric_array,
)
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_at_the_limit, wald_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

from .._aliasing import aliased_bound
from .._concordance import ConcordanceMixin
from .._discrete_baseline import refuse_discrete_baseline
from .._penalised import PenalisedModelMixin
from .._prediction import (
    ConditionalSurvivalMixin,
    paired_probabilities,
    quantiles_by_inversion,
)
from .._ran_off import at_its_limit, with_held
from ..regression_data import (
    check_covariate_width,
    prepare_Z,
    restore_covariate_meta,
    serialise_covariate_meta,
)
from . import _frailty_bounds
from ._curve_bounds import CurveBoundsMixin
from ._entry_interval import ENTRY_SELECTS
from ._ordinary_peak import (
    NO_INTERVAL,
    local_line,
    refuse_likelihood_ratio,
)
from .families import (
    LAPLACE_FAMILIES,
    frailty_cv2,
    kendall_tau,
    laplace_log_integral,
    lognormal_log_integral,
    theta_upper,
)

if TYPE_CHECKING:
    import pandas as pd


def _standard_error(variance: Any) -> np.ndarray:
    """``sqrt`` of a variance, ``nan`` where it is negative.

    With ``theta`` close to zero the numerical information matrix is barely
    invertible and a variance can come out negative: the standard error is
    then unavailable, which ``nan`` says without the invalid-value warning a
    bare ``sqrt`` would emit.
    """
    variance = np.asarray(variance, dtype=float)
    return np.sqrt(np.where(variance >= 0, variance, np.nan))


class _SharedFrailty(
    PenalisedModelMixin,
    ConditionalSurvivalMixin,
    InformationCriteriaMixin,
    ConcordanceMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    """What the fitted shared-frailty models have in common: the frailty
    (its family, variance ``theta`` and each group's posterior), the
    coefficients, the marginal and conditional predictions, and the
    parameter table. A subclass gives the baseline (:meth:`_H0`,
    :meth:`_h0`, :meth:`_baseline_names`)."""

    def __init__(self) -> None:
        self.kind = "Frailty"
        self.family = "gamma"
        self.dist: Any = None
        self.dist_params: np.ndarray = np.array([])
        self.beta: np.ndarray = np.array([])
        self.theta: float = 0.0
        self.k_dist: int = 0
        self.feature_names: "list[str] | None" = None
        self.formula: "str | None" = None
        self._model_spec: Any = None
        self.group_labels: list = []
        self.frailties: dict = {}
        self._covariance: "np.ndarray | None" = None
        self.parameter_names: "list[str]" = []
        self.n_obs: int = 0
        self.n_events: int = 0
        self.n_groups: int = 0
        # Count-weighted numbers of events and observations, from which
        # the sample size of the information criteria follows
        # (``n_events``/``n_obs`` count rows).
        self.n_events_weighted: float = 0.0
        self.n_obs_weighted: float = 0.0
        self._neg_ll: float = 0.0
        # The number of estimated parameters -- the baseline, the
        # coefficients and theta -- the ``k`` of the information criteria.
        self.k: int = 0
        # What the fit reached, one of ``MAXIMUM_STATES``
        # (``surpyval.utils.no_maximum``), as its warnings say; "unknown"
        # for a model restored from a dict saved without it.
        self.maximum: str = "unknown"
        # The most that the log-likelihood can be above the fit's anywhere,
        # where that is proven
        self.maximum_gap: float | None = None
        # The coefficients found running off, by name, where the fit found
        # those alone
        self._ran_off: frozenset = frozenset()

    def _wald_that_stays(self, name: str, given: dict) -> bool:
        """Which Wald bounds of a fit with no finite maximum do not depend
        on what ran off (``utils.wald_maximum``; ``regression._ran_off`` has
        the argument): the coefficients that did not, the frailty's
        ``theta`` and the baseline's parameters, where every failure has a 0
        in the columns of those that did."""
        asked = given.get("name")
        if name != "param_cb" or not self._ran_off or asked in self._ran_off:
            return False
        names = list(self.parameter_names)
        data = getattr(self, "_fit_data", None)
        # (a fit with aliased columns keeps the others alone)
        if data is None or asked not in names:
            return False
        if np.shape(data["Z"])[1] != len(names) - self.k_dist - 1:
            return False
        columns = [names.index(k) - self.k_dist for k in self._ran_off]
        rows = {**data, "n": data["n"] if "n" in data else data["w"]}
        failed = np.asarray(data["Z"])[np.asarray(data["c"]) == 0]
        # (with failures at other covariates the baseline of Z = 0 ran off)
        still = bool(np.all(failed[:, columns] == 0))
        return still and at_its_limit(self, columns, rows)

    @says_its_state
    def covariance(self) -> np.ndarray:
        """The parameters' covariance, in the order of
        ``parameter_names`` (#605). It was an attribute before v0.23.

        Raises a ``ValueError`` where the model has none (its information
        was singular, or it is a penalised fit)."""
        self._refuse_if_penalised()
        if self._covariance is None:
            raise no_covariance_error()
        return np.asarray(self._covariance)

    # -- information criteria (InformationCriteriaMixin) -------------------

    def _ic_k(self) -> float:
        # A penalised fit counts its effective degrees of freedom.
        penalised_k = self._penalised_ic_k()
        return self.k if penalised_k is None else penalised_k

    def _ic_sample_size_from_data(self) -> float:
        # The shared rule (ic_sample_size) on the fitted data, which the
        # stored weighted counts summarise: every row that is not
        # right-censored is one of a known failure.
        n_censored = self.n_obs_weighted - self.n_events_weighted
        return ic_sample_size([0, 1], [self.n_events_weighted, n_censored])

    # -- covariate / frailty resolution ------------------------------------

    def _concordance_risk(self, x: np.ndarray, Z: Any) -> np.ndarray:
        # The conditional log hazard ratio beta'Z (a unit of mean frailty).
        if self.beta.size == 0:
            return np.zeros(x.size)
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        Zp = np.asarray(Zp, dtype=float).reshape(x.size, -1)
        return Zp @ np.where(np.isnan(self.beta), 0.0, self.beta)

    def _eta(self, Z: Any) -> np.ndarray:
        """The hazard multiplier ``exp(beta'Z)`` for a covariate setting."""
        if self.beta.size == 0:
            return np.array(1.0)
        if Z is None:
            raise ValueError(
                "This model was fit with covariates; 'Z' is required."
            )
        Zp = self._covariate_rows(Z)
        # Relative to the covariates the baseline is kept at, where a
        # model keeps it elsewhere than Z = 0 (CoxFrailty's center=True,
        # #794).
        center = getattr(self, "center", None)
        if center is not None and np.size(center):
            Zp = Zp - np.asarray(center, dtype=float)
        # An aliased coefficient (nan, #476) is predicted with as 0.
        eta = np.exp(Zp @ np.where(np.isnan(self.beta), 0.0, self.beta))
        return eta[0] if eta.shape[0] == 1 else eta

    def _covariate_rows(self, Z: Any) -> np.ndarray:
        """``Z`` as ``(m, p)`` rows, refused, naming the coefficients,
        where its width is not the model's (#657)."""
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        names = list(self.parameter_names[self.k_dist :][: self.beta.size])
        check_covariate_width(Zp, names)
        return covariate_rows(Zp, self.beta.size)

    def _paired(self, x: np.ndarray, eta: Any) -> None:
        """Refuse covariate rows that cannot be paired with the times
        (#488, #657): one row for every time, or a row per time."""
        if np.ndim(eta):
            check_paired_rows(np.size(x), np.size(eta), grid=False)

    def _resolve_frailty(self, group: Any, frailty: Any) -> "float | None":
        """Return the frailty value to condition on, or ``None`` (marginal)."""
        if group is not None and frailty is not None:
            raise ValueError("Pass at most one of 'group' or 'frailty'.")
        if frailty is not None:
            return float(frailty)
        if group is not None and is_missing_event(group):
            # A missing group label (NaN, pandas NA) predicts nan, as a
            # missing stratum does in a stratified Cox model.
            return float("nan")
        if group is not None:
            key = group
            if key not in self.frailties:
                key = str(group)
            if key not in self.frailties:
                raise KeyError(
                    f"Unknown group {group!r}; known groups are "
                    f"{list(self.frailties)[:8]}..."
                )
            return float(self.frailties[key])
        return None

    # -- prediction --------------------------------------------------------

    def _cumulative(self, s: Any, u: "float | None") -> np.ndarray:
        """The cumulative hazard of a unit whose ``eta H0`` is ``s``:
        ``u s`` given its frailty ``u``, or, for ``u`` ``None``, the
        marginal ``-log E[exp(-u s)]`` (the frailty's Laplace transform)."""
        if u is not None:
            return u * s
        if self.family == "lognormal":
            return -lognormal_log_integral(0.0, s, self.theta)
        if self.family in LAPLACE_FAMILIES:
            # the log of the Laplace transform: (q - 1) / theta for the
            # inverse Gaussian, s^alpha for the positive stable
            return -laplace_log_integral(self.family, 0.0, s, self.theta)
        if self.theta < 1e-12:
            # theta -> 0 is the no-frailty PH limit
            # log(1 + theta s)/theta -> s; dividing by a zero theta
            # (e.g. frailty-free data, or a restored model) gave NaN
            # (#262).
            return s
        return np.log1p(self.theta * s) / self.theta

    def Hf(
        self, x: Any, Z: Any = None, group: Any = None, frailty: Any = None
    ) -> np.ndarray:
        """Cumulative hazard (marginal, or conditional on a frailty)."""
        x = numeric_array(x, "x")
        eta = self._eta(Z)
        self._paired(x, eta)
        s = eta * self._H0(x)
        return self._cumulative(s, self._resolve_frailty(group, frailty))

    def sf(
        self, x: Any, Z: Any = None, group: Any = None, frailty: Any = None
    ) -> np.ndarray:
        """Survival function (marginal by default)."""
        return np.exp(-self.Hf(x, Z, group=group, frailty=frailty))

    def ff(
        self, x: Any, Z: Any = None, group: Any = None, frailty: Any = None
    ) -> np.ndarray:
        """CDF / failure function."""
        # 1 - exp(-H) without the cancellation of 1 - sf for a small H
        return -np.expm1(-self.Hf(x, Z, group=group, frailty=frailty))

    def hf(
        self, x: Any, Z: Any = None, group: Any = None, frailty: Any = None
    ) -> np.ndarray:
        """Hazard function (marginal by default)."""
        x = numeric_array(x, "x")
        eta = self._eta(Z)
        self._paired(x, eta)
        H0 = self._H0(x)
        h0 = self._h0(x)
        u = self._resolve_frailty(group, frailty)
        if u is None and self.family == "lognormal":
            # eta h0 times the mean frailty of the survivors to t
            s = eta * H0
            mean_u = np.exp(
                lognormal_log_integral(1.0, s, self.theta)
                - lognormal_log_integral(0.0, s, self.theta)
            )
            return eta * h0 * mean_u
        if u is None and self.family in LAPLACE_FAMILIES:
            # eta h0 times the mean frailty of the survivors to t, which
            # is finite (the positive stable's: alpha s^(alpha - 1))
            s = eta * H0
            with np.errstate(divide="ignore"):
                mean_u = np.exp(
                    laplace_log_integral(self.family, 1.0, s, self.theta)
                    - laplace_log_integral(self.family, 0.0, s, self.theta)
                )
            return eta * h0 * mean_u
        if u is None:
            return eta * h0 / (1.0 + self.theta * eta * H0)
        return u * eta * h0

    def df(
        self, x: Any, Z: Any = None, group: Any = None, frailty: Any = None
    ) -> np.ndarray:
        """Density function."""
        return self.hf(x, Z, group=group, frailty=frailty) * self.sf(
            x, Z, group=group, frailty=frailty
        )

    @keeps_query_shape
    def qf(
        self,
        p: Any,
        Z: Any = None,
        group: Any = None,
        frailty: Any = None,
    ) -> np.ndarray:
        """
        The quantile function: the time by which a proportion ``p`` of the
        units with covariates ``Z`` have failed, ``ff(qf(p, Z), Z) = p``
        (#662) -- marginal by default, or given ``group=`` (that group's
        posterior frailty) or ``frailty=``, as for :meth:`sf`. The median
        life of a unit is ``qf(0.5, Z)``.

        ``Z`` is paired with ``p`` as :meth:`sf` pairs it with ``x``: one
        row for every ``p``, or one ``p`` for every row. A parametric
        baseline's curve is inverted from the cumulative hazard, to a
        relative ``1e-12``; a Cox baseline's is a step function, whose
        quantile is the first baseline time at which the failure
        probability reaches ``p``, ``nan`` where it never does (the curve
        stops at the last event time), as for ``CoxPH.qf``. A probability
        outside [0, 1] gives ``nan``, with a warning.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(0)
        >>> g = np.repeat(np.arange(30), 5)
        >>> z = rng.normal(size=g.size)
        >>> u = rng.gamma(2.0, 0.5, 30)[g]
        >>> x = 10 * rng.exponential(size=g.size) / (u * np.exp(0.5 * z))
        >>> model = WeibullFrailty.fit(x=x, Z=z[:, None], groups=g)
        >>> median = model.qf(0.5, [[0.0], [1.0]])
        >>> model.ff(median, [[0.0], [1.0]]).round(12)
        array([0.5, 0.5])
        """
        # A group label is checked before anything else
        self._resolve_frailty(group, frailty)
        if self.beta.size == 0:
            rows = np.zeros((1, 0))
        elif Z is None:
            raise ValueError(
                "This model was fit with covariates; 'Z' is required."
            )
        else:
            rows = self._covariate_rows(Z)
        u, rows, _ = paired_probabilities(p, rows)

        def cumulative(t: np.ndarray, R: np.ndarray) -> np.ndarray:
            # Hf at the times t, paired with the rows R
            H = self.Hf(
                t, R if R.shape[1] else None, group=group, frailty=frailty
            )
            return np.asarray(H, dtype=float) * np.ones(np.shape(t))

        return self._quantiles(cumulative, u, rows)

    def _quantiles(
        self, cumulative: Any, u: np.ndarray, rows: np.ndarray
    ) -> np.ndarray:
        """The quantiles ``u`` of the curves of ``rows``, from their
        cumulative hazard ``cumulative(t, rows)``: by the baseline."""
        raise NotImplementedError

    # -- inference ---------------------------------------------------------

    @property
    def frailty_variance(self) -> float:
        """
        The variance of the frailty scaled to mean 1, :math:`\\mathrm{Var}(u)
        / E(u)^2`, which compares the families: :math:`\\hat\\theta` for the
        gamma frailty (mean 1, variance ``theta``) and
        :math:`e^{\\hat\\theta} - 1` for the log-normal (``theta`` the
        variance of :math:`\\log u`), :math:`\\hat\\theta` for the inverse
        Gaussian (mean 1, variance ``theta``), and ``inf`` for the
        positive stable, which has no finite mean or variance (compare
        families by :attr:`kendall_tau` instead). A baseline whose scale
        multiplies the hazard (Weibull, Exponential) absorbs the frailty's
        mean, so this is the spread the data identify.

        Examples
        --------
        >>> from surpyval.univariate.regression import FrailtyModel
        >>> model = FrailtyModel()
        >>> model.family, model.theta = "lognormal", 0.5
        >>> round(model.frailty_variance, 4)
        0.6487
        """
        return frailty_cv2(self.family, float(self.theta))

    @property
    def kendall_tau(self) -> float:
        """
        Kendall's tau between the event times of two units of one group
        (no covariates, no censoring): the within-group dependence the
        frailty induces, on the same scale for every family (Hougaard 2000,
        section 4.2). ``theta / (theta + 2)`` for the gamma frailty; by
        quadrature for the log-normal.

        Examples
        --------
        >>> from surpyval.univariate.regression import FrailtyModel
        >>> model = FrailtyModel()
        >>> model.theta = 0.5
        >>> model.kendall_tau
        0.2
        """
        return kendall_tau(self.family, float(self.theta))

    @property
    def _at_edge(self) -> "dict | None":
        """``theta`` where the fit put it on the end of its range, 0 (one
        given to the fit is no estimate)."""
        given = (self.__dict__.get("_fit_data") or {}).get("theta")
        at_0 = self.theta == 0.0 and given is None
        return {"theta": 0.0} if at_0 else None

    def _edge_printout(self) -> str:
        """The printed model's line on a ``theta`` of 0."""
        if self._at_edge is None or self.penalty is not None:
            return ""
        return "\n" + edge_line(self._at_edge)

    @property
    def aliased(self) -> np.ndarray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine (#476): a constant column where the baseline's scale is
        the intercept, or a linear combination of the others. Their
        ``beta`` is ``nan`` (R's ``NA``), and predictions take it as 0."""
        return np.flatnonzero(np.isnan(np.asarray(self.beta, dtype=float)))

    @says_its_state
    def standard_errors(self) -> np.ndarray:
        """Wald standard errors of the parameters, an array in the order of
        ``parameter_names`` and of ``covariance()`` (``nan`` where a
        variance is not positive), as on every model.

        .. versionchanged:: 0.23
           An array (#613); it was a dict keyed by parameter name. The
           standard error of ``theta``, the last parameter, is
           ``standard_errors()[-1]``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(0)
        >>> group = np.repeat(np.arange(30), 4)
        >>> Z = rng.normal(size=(120, 1))
        >>> u = rng.gamma(2.0, 0.5, 30)[group]
        >>> x = 10 * (rng.exponential(size=120) / (u * np.exp(0.5 * Z[:, 0])))
        >>> model = WeibullFrailty.fit(x, Z, groups=group)
        >>> se = model.standard_errors()
        >>> se.shape == (len(model.parameter_names),)
        True
        """
        return standard_errors_of(self.covariance())

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: "str | None" = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """Confidence bound on a named parameter.

        ``method="wald"`` (or ``None``, the default): formed on a scale
        chosen from the parameter's support (log for the positive baseline
        parameters and ``theta``, natural for the unbounded coefficients)
        so the interval stays valid. ``method="bootstrap"`` and ``"bca"``:
        the percentile and BCa intervals of the cluster bootstrap, the
        groups drawn with replacement, each with all its rows (a group
        drawn twice is two groups), and the model refitted to each
        (``n_boot`` refits, seeded by ``random_state``; Davison & Hinkley
        1997, section 3.8). ``method="lr"``, where the model has it, is
        its own ``param_cb``'s.
        """
        check_alpha_ci(alpha_ci)
        from .._inference import offered_without_data

        offered, reasons = offered_without_data(
            self, "param_cb", self._param_cb_methods
        )
        method = check_bound_method(
            self, "param_cb", method, offered, **reasons
        )
        self._refuse_if_penalised()
        if name not in self.parameter_names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, self.parameter_names
                )
            )
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        aliased = aliased_bound(
            self,
            name,
            bound,
            lambda: self._check_param_cb(method, n_boot, random_state),
        )
        if aliased is not None:
            return aliased
        if method == "lr":
            return self._lr_param_cb(name, alpha_ci, bound)
        if method != "wald":
            out = _frailty_bounds.boot_param_cb(
                self,
                self._cluster_bootstrap(),
                name,
                method,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                self._refits_alternative(name),
            )
            return out
        cov = self.covariance()
        idx = self.parameter_names.index(name)
        if self._ran_off and wald_at_the_limit():
            cov = with_held(
                cov, [self.parameter_names.index(k) for k in self._ran_off]
            )
        est = self._param_vector()[idx]
        if name == "theta" and self._at_edge:
            # (no detectable frailty)
            if self.maximum == "local maximum":
                warn_wald_undefined(
                    param_name(name),
                    "its estimate, 0, is the end of its range",
                    advice=NO_INTERVAL,
                )
                return np.full(2 if bound == "two-sided" else 1, np.nan)
            return no_wald_at_an_end(name, bound)
        se = float(_standard_error(cov[idx, idx]))
        positive = name == "theta" or (
            idx < self.k_dist and self.dist.bounds[idx][0] == 0
        )
        if bound == "two-sided":
            q = _z(1 - alpha_ci / 2)
            signs = np.array([-1.0, 1.0])
        elif bound == "lower":
            q = _z(1 - alpha_ci)
            signs = np.array([-1.0])
        else:
            q = _z(1 - alpha_ci)
            signs = np.array([1.0])
        if positive and name == "theta" and self.family == "positive_stable":
            # theta = 1 - alpha is in (0, 1): its interval on the logit
            # scale stays there (the delta method: se / (theta (1 - theta)))
            logit = np.log(est / (1.0 - est))
            half = q * se / (est * (1.0 - est))
            return 1.0 / (1.0 + np.exp(-(logit + signs * half)))
        if positive:
            # Near the boundary ``se / est`` is huge, and the upper bound
            # really is beyond any float: ``exp`` of the log-scale half-width
            # is inf, the lower bound underflows to 0. That is the answer,
            # not an accident, so the overflow is not reported as one.
            with np.errstate(over="ignore"):
                return est * np.exp(signs * q * se / est)
        return est + signs * q * se

    def _check_param_cb(
        self, method: str, n_boot: Any, random_state: Any
    ) -> None:
        """Refuse what ``method`` refuses of a coefficient's bound, with
        nothing refitted: :meth:`param_cb` answers an aliased coefficient
        with ``nan`` after it."""
        if method == "lr":
            self._check_lr_coefficient()
        elif method == "wald":
            self.covariance()
        else:
            self._cluster_bootstrap().check(n_boot, random_state)

    def _check_lr_coefficient(self) -> None:
        """Refuse the likelihood-ratio bound of a coefficient where the
        fit cannot give one (a model without its data is refused by
        ``param_cb`` before)."""

    #: The kinds of ``param_cb`` bound the model has (``lr`` where a
    #: subclass gives ``_lr_param_cb``).
    _param_cb_methods: tuple = ("wald", "lr", "bootstrap", "bca")

    def _lr_param_cb(self, name: str, alpha_ci: float, bound: str) -> Any:
        raise NotImplementedError

    def _fit_rows(self) -> dict:
        """The data the model was fitted to, for the bootstrap, or a
        refusal saying what to do."""
        data = self.__dict__.get("_fit_data")
        if data is None or "inv" not in data:
            raise ValueError(
                "Bootstrap bounds need the data the model was fitted to, "
                "which a model restored from a dict does not keep: refit "
                "it, or use method='wald'."
            )
        if self.maximum == "no finite maximum":
            raise ValueError(
                "Bootstrap bounds need a finite maximum of the likelihood, "
                "and this fit has none (as it warned): act on the fit's "
                "warning and refit, or use method='wald' where it has one."
            )
        return data

    def _refit(self, rows: np.ndarray, labels: np.ndarray) -> Any:
        """The model refitted to the rows ``rows`` of its data, grouped as
        ``labels`` (a cluster bootstrap resample)."""
        raise NotImplementedError

    def __getstate__(self) -> dict:
        # The kept searches, refits and profile hold closures over the
        # data; they are rebuilt where asked for (or refused, saying to
        # refit, where the data are needed).
        state = dict(self.__dict__)
        for name in (
            "_lr_search",
            "_lr_coefficients",
            "_refit_bounds",
            "_theta_profile",
        ):
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def _refits_alternative(self, name: str) -> str | None:
        """What the warning of a one-sided bootstrap of the parameter
        ``name`` says to use where that is not the likelihood ratio
        (``_frailty_bounds.refit_bounds``)."""
        return None

    def _cluster_bootstrap(self) -> Any:
        data = self._fit_rows()
        return _frailty_bounds.refit_bounds(
            self,
            data["n"] if "n" in data else data["w"],
            data["inv"],
            self._refit,
            self._zero_coefficients,
        )

    def _zero_coefficients(self, rows: np.ndarray) -> np.ndarray:
        """Which entries of ``_param_vector`` are the coefficients of a
        column all 0 in the rows ``rows`` of the fit's data (its ``Z``,
        every column or the columns not aliased)."""
        data = self._fit_rows()
        out = np.zeros(self._param_vector().size, dtype=bool)
        Z = np.asarray(data["Z"], dtype=float)
        cols = np.arange(self.beta.size)
        if Z.shape[1] != self.beta.size:
            cols = np.setdiff1d(cols, self.aliased)
        if cols.size:
            out[self.k_dist + cols] = np.all(Z[rows] == 0, axis=0)
        return out

    @property
    def p_values(self) -> np.ndarray:
        """
        The Wald p-values of the coefficients, as ``CoxPH``'s
        ``p_values`` (#662): :math:`2 (1 - \\Phi(|\\beta /
        se(\\beta)|))`, in the order of ``params`` and
        ``parameter_names``. The baseline parameters and ``theta`` are not
        tested against 0 (``nan``), nor is an aliased coefficient; without
        a covariance every entry is ``nan``. The ``p`` column of
        :meth:`summary`.
        """
        params = self._param_vector()
        out = np.full(params.shape, np.nan)
        if self._covariance is None or not self.beta.size:
            return out
        coef = slice(self.k_dist, self.k_dist + self.beta.size)
        with np.errstate(all="ignore"):
            se = np.asarray(
                _standard_error(np.diag(self._covariance)), dtype=float
            )
            out[coef] = 2 * norm.sf(np.abs(params[coef] / se[coef]))
        return out

    @property
    def params(self) -> np.ndarray:
        """Every estimated parameter, in the order of ``parameter_names``: the
        baseline's parameters, the coefficients, then ``theta``."""
        return self._param_vector()

    def _param_vector(self) -> np.ndarray:
        return np.concatenate(
            [self.dist_params, self.beta, [self.theta]]
        ).astype(float)

    def summary(self, alpha_ci: float = 0.05) -> "pd.DataFrame":
        """
        The parameter table, in the layout of the parametric regression
        models' :meth:`summary` (#484): the baseline distribution's
        parameters, the regression coefficients and the frailty variance
        ``theta``, each with its standard error and a two-sided
        ``1 - alpha_ci`` Wald interval; for the coefficients also the
        hazard ratio ``exp(coef)`` (conditional on the frailty), the Wald
        statistic ``z`` and its two-sided p-value. The coefficients are
        named by ``feature_names`` for a model fitted with ``fit_from_df``.

        The baseline parameters' and ``theta``'s intervals are those of
        :meth:`param_cb`, which stay in the parameter's support. Without a
        stored covariance there are no standard errors or intervals
        (``nan``), nor for an aliased coefficient (#476), whose value is
        ``nan`` too, or a ``theta`` of 0, the end of its range.

        .. versionchanged:: 0.22
           Returns a ``DataFrame``; it returned the text ``repr`` prints.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(part, name)``, ``part`` one of ``"baseline"``,
            ``"coefficients"`` or ``"frailty"``, with the columns of
            ``CoxPH``'s :meth:`summary`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(0)
        >>> g = np.repeat(np.arange(30), 5)
        >>> z = rng.normal(size=g.size)
        >>> u = rng.gamma(2.0, 0.5, 30)[g]
        >>> x = 10 * rng.exponential(size=g.size) / (u * np.exp(0.5 * z))
        >>> model = WeibullFrailty.fit(x=x, Z=z[:, None], groups=g)
        >>> list(model.summary().index)  # doctest: +NORMALIZE_WHITESPACE
        [('baseline', 'alpha'), ('baseline', 'beta'),
         ('coefficients', 'coef_0'), ('frailty', 'theta')]
        """
        check_alpha_ci(alpha_ci)
        import pandas as pd

        from .._summary import coefficient_table

        params = self._param_vector()
        k = self.k_dist
        n_beta = self.beta.size
        se = np.full(params.shape, np.nan)
        if self._covariance is not None:
            with np.errstate(all="ignore"):
                se = np.asarray(
                    _standard_error(np.diag(self._covariance)), dtype=float
                )
        level = f"{100 * (1 - alpha_ci):g}%"
        columns = list(coefficient_table([], [], [], alpha_ci).columns)

        def others(indices: "list[int]") -> pd.DataFrame:
            # A parameter with a support: its estimate, standard error and
            # the support-respecting interval of ``param_cb``.
            rows = []
            for i in indices:
                bounds = np.full(2, np.nan)
                if np.isfinite(se[i]):
                    try:
                        with (
                            ignoring_warnings(),
                            np.errstate(all="ignore"),
                        ):
                            bounds = np.asarray(
                                self.param_cb(
                                    self.parameter_names[i], alpha_ci
                                ),
                                dtype=float,
                            ).ravel()
                    except (ValueError, ArithmeticError):
                        pass
                rows.append(
                    {
                        "coef": params[i],
                        "se(coef)": se[i],
                        "coef lower " + level: bounds[0],
                        "coef upper " + level: bounds[-1],
                    }
                )
            return pd.DataFrame(rows, columns=columns)

        names = list(self.parameter_names[k : k + n_beta])
        coef = slice(k, k + n_beta)
        coefs = coefficient_table(names, params[coef], se[coef], alpha_ci)
        parts = [coefs.reset_index(drop=True), others([k + n_beta])]
        if k:
            parts.insert(0, others(list(range(k))))
        table = pd.concat(parts)
        index = (
            [("baseline", name) for name in self._baseline_names()]
            + [("coefficients", name) for name in names]
            + [("frailty", "theta")]
        )
        table.index = pd.MultiIndex.from_tuples(index, names=["part", "name"])
        return table

    def _family_line(self) -> str:
        if self.family == "inverse_gaussian":
            return (
                "inverse Gaussian (mean 1, variance theta); Kendall's "
                "tau = {:.4g}".format(self.kendall_tau)
            )
        if self.family == "positive_stable":
            return (
                "positive stable (Laplace transform exp(-s^a), index a = "
                "1 - theta = {:.4g}; no finite mean); Kendall's tau = "
                "theta; a marginal hazard ratio is exp(a coef)".format(
                    1.0 - self.theta
                )
            )
        if self.family == "lognormal":
            return (
                "lognormal (log u ~ N(0, theta)); Var(u)/E(u)^2 = "
                "{:.4g}, Kendall's tau = {:.4g}".format(
                    self.frailty_variance, self.kendall_tau
                )
            )
        return "gamma (mean 1, variance theta); Kendall's tau = {:.4g}".format(
            self.kendall_tau
        )

    # -- the baseline, given by a subclass --------------------------------

    def _H0(self, x: np.ndarray) -> np.ndarray:
        """The baseline cumulative hazard at ``x``."""
        raise NotImplementedError

    def _h0(self, x: np.ndarray) -> np.ndarray:
        """The baseline hazard at ``x``."""
        raise NotImplementedError

    def _baseline_names(self) -> "list[str]":
        """The names of the baseline's parameters, in ``params``."""
        raise NotImplementedError


@names_its_missing_bounds
class FrailtyModel(CurveBoundsMixin, _SharedFrailty):
    """A fitted shared-frailty proportional-hazards model.

    See :class:`FrailtyFitter` for how one is produced. Prediction methods
    (:meth:`sf`, :meth:`ff`, :meth:`hf`, :meth:`Hf`, :meth:`df`) return the
    *marginal* (population) curve by default; pass ``group=`` to condition on
    an observed group's posterior frailty, or ``frailty=`` to condition on a
    supplied frailty value.

    :meth:`neg_ll`, :meth:`aic`, :meth:`bic` and :meth:`aic_c` use the
    marginal likelihood and count every estimated parameter (baseline,
    coefficients and ``theta``), on the same data conventions as the
    parametric regression models, so a frailty fit can be compared directly
    with the proportional-hazards fit (``WeibullPH`` for ``WeibullFrailty``)
    of the same data -- the model it reduces to at ``theta = 0``.

    ``params`` is every estimated parameter in one vector, in the order of
    ``parameter_names``: the baseline distribution's parameters, then the
    covariate coefficients (each named by its covariate's column, else
    ``coef_0``, ``coef_1``, ...; #614), then the frailty
    variance ``theta`` -- the order of :meth:`standard_errors` and of the
    stored ``covariance``. ``dist_params``, ``beta`` and ``theta`` hold the
    same values by part.

    Examples
    --------
    Thirty groups of six units, each group sharing a gamma frailty:

    >>> import numpy as np
    >>> from surpyval import WeibullFrailty
    >>> rng = np.random.default_rng(4)
    >>> groups = np.repeat(np.arange(30), 6)
    >>> u = rng.gamma(2.0, 0.5, 30)[groups]
    >>> Z = rng.binomial(1, 0.5, (180, 1))
    >>> H = rng.exponential(1, 180) / (u * np.exp(0.5 * Z[:, 0]))
    >>> x = 10 * H**0.5  # Weibull baseline, alpha 10 and beta 2
    >>> model = WeibullFrailty.fit(x, Z=Z, groups=groups)
    >>> round(model.theta, 3)
    0.432
    >>> model.parameter_names
    ['alpha', 'beta', 'coef_0', 'theta']
    >>> model.params.round(3)
    array([10.442,  1.962,  0.399,  0.432])

    The population curve, and the curve for group 0 given its posterior
    frailty:

    >>> model.sf([5, 10], [1]).round(4)
    array([0.721 , 0.3411])
    >>> model.sf([5, 10], [1], group=0).round(4)
    array([0.7226, 0.2821])
    """

    @property
    def _bound_label(self) -> str:
        """The name a refusal of a bound gives this model: the fitter
        that returns it (#1693), as the frailty diagnostics name it:
        ``WeibullFrailty`` for a built-in gamma one, else ``Frailty(Weibull,
        family='lognormal')``."""
        if getattr(self, "dist", None) is None:
            return "FrailtyModel"
        from surpyval.diagnostics.frailty import frailty_fitter_name

        return frailty_fitter_name(self)

    #: The rows fitted, ``{"x", "c", "w", "Z", "inv"}`` (``Z`` the columns
    #: whose coefficients were estimated, ``inv`` each row's group), for
    #: ``param_cb(method="lr")``; not saved by :meth:`to_dict`. Where any
    #: row has delayed entry or is left- or interval-censored, ``"rows"``
    #: (``_entry_interval.EntryIntervalRows``) is in place of ``"x"`` and
    #: ``"c"``.
    _fit_data: "dict | None" = None
    #: With delayed entry (``tl``), the sampling the fit took it to have:
    #: ``"groups"`` (a group is in the data because all its units survived
    #: to entry) or ``"units"`` (the groups are in the data whatever became
    #: of their units, each row a unit picked among those alive); ``None``
    #: without. See :meth:`FrailtyFitter.fit`.
    entry_selects: "str | None" = None
    #: The likelihood-ratio searches of ``param_cb(method="lr")``, with
    #: what they have found, while the parameters stay as they are; not
    #: pickled (``__getstate__``).
    _lr_search: Any = None

    # -- inference ---------------------------------------------------------

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound (``utils.wald_maximum``), where the
        model has its data, and is not at a local maximum."""
        if self.maximum == "local maximum":
            return ""
        kept = getattr(self, "_fit_data", None) is not None
        return "method='lr'" if kept else ""

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: "str | None" = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """Confidence bound(s) on a named parameter.

        Four methods; ``"wald"`` is the default:

        - ``"wald"`` -- from the stored covariance, on a scale chosen from
          the parameter's support (log for the positive baseline
          parameters and ``theta``, natural for the unbounded
          coefficients) so the interval stays valid. ``nan``, with a
          warning, for a ``theta`` estimated at 0, the end of its range;
          those of the other parameters take it as known.
        - ``"lr"`` -- the profile-likelihood (likelihood-ratio) interval
          (#617): the values whose profile deviance of the marginal
          likelihood, every other parameter re-fitted, stays below the
          :math:`\\chi^2_1` critical value (aliases ``"likelihood"``,
          ``"likelihood-ratio"``, ``"profile"``). It need not be symmetric
          about the estimate; where the deviance stays below the critical
          value to the edge of the space (``theta`` down to 0, no
          detectable frailty), the bound is that edge. A side that cannot
          be found is ``nan``, with a warning. It needs the data the model
          was fitted to, which a model restored from a dict does not keep.
          Refused of a fit at a local maximum (``model.maximum``): a
          likelihood ratio is taken from the highest point.
        - ``"bootstrap"`` and ``"bca"`` -- the percentile and BCa intervals
          of the cluster bootstrap (``n_boot`` refits, seeded by
          ``random_state``): the groups drawn with replacement, each with
          all its rows, a group drawn twice being two groups (Davison and
          Hinkley 1997, section 3.8).

        ``theta = 0`` is the edge of its space. The likelihood-ratio
        interval inverts the likelihood-ratio test: a value inside the
        space against :math:`\\chi^2_1`, and ``theta = 0`` against the
        even mixture of a point mass at 0 and :math:`\\chi^2_1` (Self and
        Liang 1987). As the deviance is continuous at 0, the interval's
        lower end is 0 where the deviance at 0 is at most the
        :math:`\\chi^2_1(1 - \\alpha)` critical value, and 0 itself is in
        it where the deviance is at most :math:`\\chi^2_1(1 - 2\\alpha)`.

        Parameters
        ----------
        name : str
            One of :attr:`parameter_names`.
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : {'wald', 'lr'} or None, optional
            As above. Default ``'wald'``, which ``None`` also means.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(30), 6)
        >>> u = rng.gamma(2.0, 0.5, 30)[groups]
        >>> Z = rng.binomial(1, 0.5, (180, 1))
        >>> H = rng.exponential(1, 180) / (u * np.exp(0.5 * Z[:, 0]))
        >>> model = WeibullFrailty.fit(10 * H**0.5, Z=Z, groups=groups)
        >>> model.param_cb("theta").round(3)
        array([0.226, 0.825])
        >>> model.param_cb("theta", method="lr").round(3)
        array([0.22 , 0.819])
        """
        check_alpha_ci(alpha_ci)
        # No bound of any kind on a penalised estimate.
        self._refuse_if_penalised()
        check_option("bound", bound, BOUNDS)
        if name in self.parameter_names:  # (any other is refused there)
            warn_past_tested(alpha_ci, method)
        return super().param_cb(
            name, alpha_ci, bound, method, n_boot, random_state
        )

    def _lr_param_cb(self, name: str, alpha_ci: float, bound: str) -> Any:
        from .._likelihood_ratio import profile_bounds

        return profile_bounds(self._lr_region(), name, alpha_ci, bound)

    def _covariates_of(self, data: dict) -> np.ndarray:
        """The covariates of the fit's ``data``, a column for each
        coefficient (0 where it is aliased, whose column is not kept)."""
        Z = np.zeros((data["w"].size, self.beta.size))
        Z[:, np.setdiff1d(np.arange(self.beta.size), self.aliased)] = data["Z"]
        return Z

    def _concordance_data(self) -> "tuple | None":
        data = self._fit_data
        if data is None:
            return None
        if "rows" in data:
            raise ValueError(
                "Harrell's C ranks times that are exact or right-censored, "
                "of units followed from the start, and this model was fitted "
                "to rows with delayed entry (tl) or left- or interval "
                "censoring; pass x, c and Z to score data."
            )
        return data["x"], data["c"], data["w"], self._covariates_of(data)

    def _refit(self, rows: np.ndarray, labels: np.ndarray) -> Any:
        from .frailty_fitter import FrailtyFitter

        data = self._fit_rows()
        Z = self._covariates_of(data)
        fitter = FrailtyFitter.create(self.dist, self.family)
        held = data.get("rows")
        # From the fit's own start, as the model was fitted: a start at an
        # estimate of theta on its edge (0) keeps a refit there.
        return fitter.fit(
            (data["x"] if held is None else held.x)[rows],
            Z[rows] if self.beta.size else None,
            (data["c"] if held is None else held.c)[rows],
            data["w"][rows],
            groups=labels,
            tl=held.tl[rows] if held and self.entry_selects else None,
            entry_selects=self.entry_selects if held else None,
        )

    def _quantiles(
        self, cumulative: Any, u: np.ndarray, rows: np.ndarray
    ) -> np.ndarray:
        # Inverted from the cumulative hazard, from the baseline's
        # quantile, as the parametric regressions' qf is.
        with np.errstate(all="ignore"):
            start = np.asarray(
                self.dist.qf(np.clip(u, 0.0, 1.0), *self.dist_params),
                dtype=float,
            ) * np.ones(u.shape)
        return quantiles_by_inversion(
            lambda t, k: cumulative(t, rows[k]),
            u,
            self.dist.support,
            start,
        )

    def _search_covariance(self) -> Any:
        """The covariance the likelihood-ratio searches take their steps
        from: that of the fit, and a step of 0.1 in a ``theta`` of 0, which
        has no variance (without one the search never left ``theta = 0``,
        and missed a region off it). ``theta`` has no unit, and the bounds
        found are the same from 0.01 to 10."""
        cov = self._covariance
        if cov is None or not np.isnan(cov[-1, -1]):
            return cov
        cov = np.array(cov, dtype=float)
        cov[-1, :] = cov[:, -1] = 0.0
        cov[-1, -1] = 0.01
        return cov

    def _lr_region(self) -> Any:
        """The likelihood-ratio searches over the marginal likelihood of
        every parameter (``LikelihoodRegion``), kept while the parameters
        are as they are; an aliased coefficient is held (its bound is
        ``nan``)."""
        from .._likelihood_ratio import LikelihoodRegion
        from .frailty_fitter import FrailtyFitter

        refuse_likelihood_ratio(self)
        data = self._fit_data
        if data is None:
            raise ValueError(
                "Likelihood-ratio bounds need the data the model was fitted "
                "to, which a model restored from a dict does not keep; use "
                "method='wald'."
            )
        # (an aliased coefficient, nan, is held at 0)
        params = np.nan_to_num(self._param_vector(), nan=0.0)
        point = params.tobytes()
        search = self._lr_search
        if search is not None and search.point == point:
            return search
        k = self.k_dist
        aliased = k + self.aliased
        n_beta = self.beta.size - aliased.size
        kept = np.setdiff1d(np.arange(params.size), aliased)
        fitter = FrailtyFitter.create(self.dist, self.family)

        def neg_ll(theta: np.ndarray) -> float:
            return fitter._neg_ll_of(theta[kept], data, n_beta)

        upper = theta_upper(self.family)
        bounds = [
            *self.dist.bounds,
            *((None, None),) * self.beta.size,
            (0, None if not np.isfinite(upper) else upper),
        ]
        search = LikelihoodRegion(
            neg_ll,
            params,
            list(self.parameter_names),
            bounds,
            set(aliased.tolist()),
            self._search_covariance(),
            point,
        )
        if self.family == "inverse_gaussian":
            # Its limit as theta grows (``StableHalfLimit``)
            from .._likelihood_ratio import StableHalfLimit

            stable = FrailtyFitter.create(self.dist, "positive_stable")

            def stable_neg_ll(theta: np.ndarray) -> float:
                if "rows" not in data:
                    return stable._neg_ll_of(theta[kept], data, n_beta)
                # The integral over an interval's rows is there at index
                # 1/2 only, which is all the limit asks for. A narrow
                # interval's probability keeps fewer digits than the
                # limit's search refines to (1e-12), and it wandered over
                # the rounding: to 1e-9, more than the limit is read to.
                at = np.r_[theta[kept][:-1], 0.5]
                return round(float(stable._neg_ll_of(at, data, n_beta)), 9)

            search.dist = StableHalfLimit(
                stable_neg_ll,
                list(self.parameter_names),
                bounds,
                set(aliased.tolist()),
                params.size - 1,
            )
        self._lr_search = search
        return search

    # -- the parametric baseline -----------------------------------------

    def _H0(self, x: np.ndarray) -> np.ndarray:
        return self.dist.Hf(x, *self.dist_params)

    def _h0(self, x: np.ndarray) -> np.ndarray:
        return self.dist.hf(x, *self.dist_params)

    def _baseline_names(self) -> "list[str]":
        return list(self.dist.parameter_names)

    def __repr__(self) -> str:
        from .._summary import coefficient_repr, format_table

        out = (
            "Shared-Frailty Regression SurPyval Model"
            "\n========================================"
            f"\nDistribution        : {self.dist.name}"
            f"\nFrailty             : {self._family_line()}"
            f"\nGroups              : {self.n_groups}"
            f"  (observations {self.n_obs}, events {self.n_events})"
        )
        if self.entry_selects is not None:
            out += (
                f"\nDelayed entry       : entry_selects="
                f"{self.entry_selects!r}, assumed of the sampling:"
                f"\n                      {ENTRY_SELECTS[self.entry_selects]}"
            )
        if self.dist is None or not self.parameter_names:
            return out
        table = self.summary()
        estimates = {
            "coef": "estimate",
            "se(coef)": "se",
            "coef lower 95%": "lower 95%",
            "coef upper 95%": "upper 95%",
        }

        def block(part: str) -> str:
            rows = table.loc[part].rename(columns=estimates)
            rows.index.name = None
            return format_table(rows, list(estimates.values()))

        out += self._penalty_printout()
        wald = "Wald 95% intervals" if self.penalty is None else "no intervals"
        out += (
            "\nBaseline            : {} parameters; {}\n".format(
                self.dist.name, wald
            )
        ) + block("baseline")
        if self.beta.size:
            out += (
                "\nCoefficients        : exp(coef) is the hazard ratio "
                "given the frailty; {}\n".format(wald)
            ) + coefficient_repr(table.loc["coefficients"])
        out += (
            (
                "\nFrailty theta (tau) : "
                if self.family == "positive_stable"
                else "\nFrailty variance    : "
            )
            + ("Wald 95% interval" if self.penalty is None else "no interval")
            + "\n"
            + block("frailty")
        )
        if self.maximum == "local maximum":
            out += local_line(self)
        return out + unverified_line(self) + self._edge_printout()

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """Serialise to a plain, JSON-serialisable ``dict``."""
        out: dict[str, Any] = {
            "model": "FrailtyModel",
            "kind": self.kind,
            "family": self.family,
            "distribution": self.dist.name,
            "dist_params": np.asarray(self.dist_params, float).tolist(),
            "beta": np.asarray(self.beta, float).tolist(),
            "theta": float(self.theta),
            "k_dist": int(self.k_dist),
            "param_names": list(self.parameter_names),
            "group_labels": [label_to_native(g) for g in self.group_labels],
            "frailties": {str(k): float(v) for k, v in self.frailties.items()},
            "n_obs": int(self.n_obs),
            "n_events": int(self.n_events),
            "n_groups": int(self.n_groups),
            "n_events_weighted": float(self.n_events_weighted),
            "n_obs_weighted": float(self.n_obs_weighted),
            "_neg_ll": to_native(self._neg_ll),
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self._covariance is not None:
            out["covariance"] = np.asarray(self._covariance, float).tolist()
        if self.entry_selects is not None:
            # (an older reader would drop what the estimates assume)
            out["entry_selects"] = self.entry_selects
        out.update(self._penalty_entry())
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> "FrailtyModel":
        """Rebuild a model from a :meth:`to_dict` dictionary."""
        import surpyval as surv
        from surpyval.univariate.parametric.parametric_fitter import (
            ParametricFitter,
        )

        require_model_tag(model_dict, "FrailtyModel", "a frailty model")

        dist = getattr(surv, model_dict["distribution"], None)
        if not isinstance(dist, ParametricFitter):
            raise ValueError(
                f"Unknown distribution '{model_dict['distribution']}'"
            )

        refuse_discrete_baseline(
            dist, "shared frailty", "Frailty", intervals=False
        )

        out = cls()
        out.family = model_dict.get("family", "gamma")
        out.dist = dist
        out.dist_params = np.array(model_dict["dist_params"], dtype=float)
        out.beta = np.array(model_dict["beta"], dtype=float)
        out.theta = float(model_dict["theta"])
        out.k_dist = int(model_dict["k_dist"])
        # A dict saved before v0.23 named the coefficients beta_j: they
        # load with the names the model has now (#614).
        out.parameter_names = loaded_coefficient_names(
            model_dict["param_names"],
            out.k_dist,
            out.beta.size,
            model_dict.get("feature_names"),
        )
        out.k = len(out.parameter_names)
        out.group_labels = list(model_dict.get("group_labels", []))
        out.frailties = {
            k: float(v) for k, v in model_dict.get("frailties", {}).items()
        }
        out.n_obs = int(model_dict.get("n_obs", 0))
        out.n_events = int(model_dict.get("n_events", 0))
        out.n_groups = int(model_dict.get("n_groups", 0))
        # Dicts written before these were stored have unit weights.
        out.n_events_weighted = float(
            model_dict.get("n_events_weighted", out.n_events)
        )
        out.n_obs_weighted = float(model_dict.get("n_obs_weighted", out.n_obs))
        out._neg_ll = float(model_dict.get("_neg_ll", 0.0))
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        if "covariance" in model_dict:
            out._covariance = np.array(model_dict["covariance"], dtype=float)
        selects = model_dict.get("entry_selects")
        if selects is not None and selects not in ENTRY_SELECTS:
            raise ValueError(
                "'entry_selects' of a saved frailty model must be 'groups' "
                f"or 'units'; got {selects!r}."
            )
        out.entry_selects = selects
        out._restore_penalty(model_dict)
        restore_covariate_meta(out, model_dict)
        return out
