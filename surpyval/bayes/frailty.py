"""Bayesian fits of the parametric shared-frailty regressions.

``WeibullFrailty.fit_bayes(x, Z, c, groups=...)`` and every
``Frailty(dist, family=...)`` come here. The posterior is over the
baseline's parameters, the covariates' coefficients and the frailty's
``theta``; each group's frailty is integrated out exactly as ``fit``
integrates it (the gamma, inverse Gaussian and positive stable
frailties in closed form, the log-normal by quadrature), so the
likelihood is the fitter's own marginal likelihood and the unit of the
predictive criteria is the group.

``theta`` and the edge of its range
-----------------------------------
- ``theta`` is searched and drawn on its unconstrained scale (its log;
  the logit for the positive stable family, whose ``theta`` is below
  1), where 0 is infinitely far: no draw is outside the model.
- As ``theta`` goes to 0 the model becomes the proportional hazards
  model without frailty, and the likelihood tends to that model's, a
  positive constant. A prior flat on ``log(theta)`` would then have no
  finite mass there on any data, so it is refused, and ``theta`` given
  no prior gets a proper one (:func:`theta_default`): Exponential with
  rate 1 (uniform on (0, 1) for the positive stable family). ``theta``
  has no unit, so neither prior depends on the unit of time or of a
  covariate.
- Where the data show little or no frailty the posterior of
  ``log(theta)`` is a long shoulder running off to the left, not a
  normal. So a Laplace fit's draws are always reweighted by the exact
  posterior (the engine's ``importance=True``), and where the engine's
  check does not allow that (the Pareto k of the exact posterior
  against the normal above 0.7) the fit is refused, naming what works:
  the fit without frailty, or an informative prior that keeps ``theta``
  away from 0.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes.engines.grid import weighted_quantile
from surpyval.bayes.posterior import Posterior
from surpyval.bayes.prior import (
    BoundPriors,
    NormalOnScale,
    PowerPrior,
    PriorSpec,
)
from surpyval.bayes.regression import (
    _AFFINE,
    COEFFICIENT_SCALE,
    _centring_map,
    _design_collinearity,
    centring_reparam,
    interval_levels,
)
from surpyval.bayes.result import BayesianResult, fit_target
from surpyval.bayes.target import Target, axis_scales, register_target
from surpyval.serialisation import require_model_tag, stamp_schema
from surpyval.utils.bound_refusals import names_its_missing_bounds
from surpyval.utils.shapes import (
    covariate_rows,
    keeps_query_shape,
    paired_shape,
)
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import ignoring_warnings

#: The Laplace engine's draws for a frailty regression.
DRAWS = 1024
_ON = ("sf", "ff", "Hf", "hf", "df")
#: Where the search for the posterior's peak starts ``theta`` when the
#: maximum-likelihood estimate is 0 (its boundary), which has no
#: unconstrained value.
THETA_START = 1e-3


def theta_default(family: str) -> Any:
    """The proper prior ``theta`` gets where it is given none:
    Exponential with rate 1 for the gamma, log-normal and inverse
    Gaussian frailties (``theta`` their variance, or the variance of the
    log frailty), and uniform on (0, 1) for the positive stable (whose
    ``theta`` is Kendall's tau).

    Examples
    --------
    >>> from surpyval.bayes.frailty import theta_default
    >>> from surpyval.bayes.transforms import Transform
    >>> theta_default("gamma").describe(Transform.for_bounds((0, None)))
    'Exponential(1)'
    """
    import surpyval
    from surpyval.bayes.prior import from_distribution, uniform

    if family == "positive_stable":
        return uniform(0.0, 1.0)
    return from_distribution(surpyval.Exponential.from_params([1.0]))


class _Rows:
    """The rows of a frailty fit as the fitter reads them (sorted, with
    counts), with the names the regressions' helpers use (``Z``,
    ``n``)."""

    def __init__(self, x: Any, c: Any, w: Any, Z: Any, inv: Any) -> None:
        self.x = np.asarray(x, dtype=float)
        self.c = np.asarray(c, dtype=int)
        self.w = np.asarray(w, dtype=float)
        self.n = self.w
        self.Z = np.asarray(Z, dtype=float).reshape(len(self.x), -1)
        self.inv = np.asarray(inv, dtype=int)

    def to_dict(self) -> dict:
        return {
            "x": self.x.tolist(),
            "c": self.c.tolist(),
            "w": self.w.tolist(),
            "Z": self.Z.tolist(),
            "inv": self.inv.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> _Rows:
        Z = np.asarray(d["Z"], dtype=float).reshape(len(d["x"]), -1)
        return cls(d["x"], d["c"], d["w"], Z, d["inv"])


class _Family:
    """What the priors see as a frailty regression's family."""

    support = (0.0, np.inf)

    def __init__(self, name: str, names: list[str], bounds: list) -> None:
        self.name = name
        self.parameter_names = list(names)
        self.bounds = list(bounds)
        self.k = len(names)
        self.param_map = {nm: i for i, nm in enumerate(names)}


@register_target
class FrailtyTarget(Target):
    """The parametric shared-frailty regressions' side of a Bayesian fit
    (:mod:`surpyval.bayes.target`): the fitter's own marginal likelihood
    (the frailties integrated out), the maximum-likelihood fit's names
    and start, and the default priors.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.bayes.frailty import FrailtyTarget
    >>> rng = np.random.default_rng(4)
    >>> groups = np.repeat(np.arange(30), 6)
    >>> u = rng.gamma(2.0, 0.5, 30)[groups]
    >>> Z = rng.binomial(1, 0.5, (180, 1)).astype(float)
    >>> H = rng.exponential(1, 180) / (u * np.exp(0.5 * Z[:, 0]))
    >>> x = 10 * H**0.5
    >>> target = FrailtyTarget(sp.WeibullFrailty.fit(x, Z=Z, groups=groups))
    >>> target.names, target.unit_name
    (['alpha', 'beta', 'coef_0', 'theta'], 'group')
    """

    tag = "frailty"
    unit_name = "group"
    default_method = "laplace"
    laplace_draws = DRAWS
    laplace_only = True

    def __init__(self, mle: Any, data: _Rows | None = None) -> None:
        from surpyval.univariate.regression.frailty.families import (
            theta_upper,
        )
        from surpyval.univariate.regression.frailty.frailty_fitter import (
            FrailtyFitter,
        )

        self.mle = mle
        self.frailty_family = str(mle.family)
        self.fitter = FrailtyFitter.create(mle.dist, self.frailty_family)
        if data is None:
            fit_data = getattr(mle, "_fit_data", None)
            if fit_data is None:
                raise ValueError(
                    "This frailty model does not hold its data (it was "
                    "loaded, or built from parameters), so it cannot be "
                    "the start of a Bayesian fit. Fit it again."
                )
            data = _Rows(
                fit_data["x"],
                fit_data["c"],
                fit_data["w"],
                fit_data["Z"],
                fit_data["inv"],
            )
        self.data = data
        self.k_dist = int(mle.k_dist)
        self.n_beta = int(data.Z.shape[1])
        self.names = list(mle.parameter_names)
        upper = theta_upper(self.frailty_family)
        theta_bounds = (0, None) if np.isinf(upper) else (0, upper)
        self.bounds = (
            list(mle.dist.bounds)
            + [(None, None)] * self.n_beta
            + [theta_bounds]
        )
        self.fixed = {}
        base = getattr(mle.dist, "name", "")
        self.family = (
            f"{base} shared-frailty regression "
            f"({self.frailty_family.replace('_', ' ')} frailty)"
        )
        self.dist = _Family(f"{base}Frailty", self.names, self.bounds)
        self.baseline = base
        self.n_groups = int(data.inv.max()) + 1

    # -- the likelihood ------------------------------------------------------
    def neg_ll(self, theta: npt.NDArray) -> float:
        d = self.data
        with np.errstate(all="ignore"):
            return float(
                self.fitter._neg_ll_natural(
                    np.asarray(theta, dtype=float),
                    d.x,
                    d.c,
                    d.w,
                    d.Z,
                    d.inv,
                    self.n_beta,
                )
            )

    def estimates(self) -> npt.NDArray:
        """The maximum-likelihood fit's parameters; a ``theta`` of 0 (a
        maximum on its boundary) as ``THETA_START``, which has an
        unconstrained value to search from."""
        out = np.concatenate(
            [
                np.asarray(self.mle.dist_params, dtype=float),
                np.asarray(self.mle.beta, dtype=float),
                [max(float(self.mle.theta), THETA_START)],
            ]
        )
        return out

    def covariance(self) -> npt.NDArray:
        return np.asarray(self.mle.covariance(), dtype=float)

    def mle_interval(self, name: str, alpha_ci: float) -> tuple | None:
        # (the Wald interval of a theta on its boundary is not one: the
        # summary then gives the estimate alone)
        if name == "theta" and not float(self.mle.theta) > 0:
            return None
        return super().mle_interval(name, alpha_ci)

    def coordinate_scales(self, bound: Any) -> npt.NDArray | None:
        """A coefficient in units of one over its covariate's standard
        deviation; the baseline's parameters and ``theta`` in units of
        their maximum-likelihood standard errors along each axis on the
        unconstrained scale (where the fit gives them: not for a
        ``theta`` on its boundary, which the search scales from the
        posterior's own curvature)."""
        out = np.full(bound.d, np.nan)
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                base = axis_scales(self.estimates(), self.covariance(), bound)
            if base is not None and float(self.mle.theta) > 0:
                out = base.copy()
        except Exception:  # a fit that cannot give its covariance
            pass
        sds = _covariate_sds(self.data)
        for j, name in enumerate(bound.free_names):
            if name in self._coefficients():
                sd = float(sds[self._coefficients().index(name)])
                if np.isfinite(sd) and sd > 0:
                    out[j] = 1.0 / sd
        return out

    def _coefficients(self) -> list[str]:
        return self.names[self.k_dist : self.k_dist + self.n_beta]

    def reparam(self, bound: Any) -> Any | None:
        """The baseline at the covariates' means, where the baseline has
        it in closed form (a Weibull, Exponential or Gumbel: the
        proportional hazards regressions' centring), so that a covariate
        far from 0 does not tie the baseline to its coefficient."""
        names = self._coefficients()
        mapping = _centring_map("Proportional Hazard", self.baseline)
        if not names or mapping is None:
            return None
        return centring_reparam(
            bound,
            self.names,
            self.k_dist,
            names,
            _covariate_means(self.data),
            _covariate_sds(self.data),
            mapping,
            ("Proportional Hazard", self.baseline) in _AFFINE,
        )

    def collinearity(self, bound: Any) -> float | None:
        if not self._coefficients():
            return None
        if _centring_map("Proportional Hazard", self.baseline):
            return None
        return _design_collinearity(self.data)

    # -- units: one group ----------------------------------------------------
    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        """Each group's marginal log-likelihood (its frailty integrated
        out) at rows of parameters: the events' log hazards and the
        group's frailty term, which sum to the likelihood ``fit``
        maximises."""
        from surpyval.univariate.regression.frailty.frailty_fitter import (
            group_frailty_ll,
        )

        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        d = self.data
        event = d.c == 0
        G = self.n_groups
        D = np.bincount(d.inv, weights=d.w * event, minlength=G)
        out = np.empty((len(theta), G))
        dist = self.mle.dist
        k, m = self.k_dist, self.n_beta
        with ignoring_warnings(), np.errstate(all="ignore"):
            for i, row in enumerate(theta):
                H0 = dist.Hf(d.x, *row[:k])
                h0 = dist.hf(d.x, *row[:k])
                eta = np.exp(d.Z @ row[k : k + m]) if m else np.ones(len(d.x))
                logs = np.where(event, np.log(h0) + np.log(eta), 0.0)
                events = np.bincount(d.inv, weights=d.w * logs, minlength=G)
                H = np.bincount(d.inv, weights=d.w * eta * H0, minlength=G)
                out[i] = events + group_frailty_ll(
                    D, H, float(row[-1]), None, self.frailty_family
                )
        return np.where(np.isnan(out), -np.inf, out)

    def unit_counts(self) -> npt.NDArray:
        return np.ones(self.n_groups)

    # -- models --------------------------------------------------------------
    def with_params(self, theta: npt.NDArray) -> Any:
        """The frailty model at a full parameter vector: the baseline's
        parameters, the coefficients and ``theta``. It has no covariance,
        and no group's own frailty (those are the fit's)."""
        theta = np.asarray(theta, dtype=float)
        out = copy.copy(self.mle)
        out.dist_params = theta[: self.k_dist].copy()
        out.beta = theta[self.k_dist : self.k_dist + self.n_beta].copy()
        out.theta = float(theta[-1])
        out._covariance = None
        out.frailties = {}
        out.maximum = "not applicable"
        return out

    # -- priors --------------------------------------------------------------
    def default_priors(self, spec: Any, fixed: dict) -> dict:
        """``Normal(0, 2.5 / sd)`` on each coefficient given none (a log
        hazard ratio at a given frailty), and :func:`theta_default` on
        ``theta``."""
        covered = set(spec.single) | set(fixed)
        for j in spec.joint:
            if j.is_likelihood:
                continue
            if j.names is None:
                return {}
            covered |= set(j.names)
        out: dict = {}
        sds = _covariate_sds(self.data)
        for k, name in enumerate(self._coefficients()):
            if name in covered:
                continue
            sd = float(sds[k])
            if not sd > 0:
                raise ValueError(
                    f"The covariate of {name} is the same for every row, so "
                    "the data say nothing about its coefficient and it has no "
                    "scale for a default prior. Leave the column out, or give "
                    f"the coefficient a prior (priors={{{name!r}: ...}})."
                )
            scale = COEFFICIENT_SCALE / sd
            out[name] = NormalOnScale(
                loc=0.0,
                scale=scale,
                kind="identity",
                said=(
                    f"default: Normal(0, {scale:.4g}), which is "
                    f"{COEFFICIENT_SCALE:g} over the covariate's standard "
                    f"deviation ({sd:.4g})"
                ),
            )
        if "theta" not in covered:
            out["theta"] = theta_default(self.frailty_family)
        return out

    def check(self, bound: BoundPriors) -> None:
        for j in bound.spec.joint:
            if isinstance(j, PowerPrior):
                raise ValueError(
                    "prior.from_data holds the lives of a life "
                    "distribution, without covariates or groups. For an "
                    "earlier frailty regression use "
                    "prior.from_model(earlier_bayesian_fit)."
                )

    def check_flat(self, bound: BoundPriors) -> None:
        improper = bound.improper_names
        if "theta" in improper:
            scale = (
                "logit" if self.frailty_family == "positive_stable" else "log"
            )
            raise ValueError(
                f"theta cannot have a prior flat on its {scale} scale: as "
                "theta goes to 0 the model becomes the proportional hazards "
                "model without frailty, where its likelihood tends to a "
                "positive constant (that model's), so the posterior would "
                "have no finite mass on any data. Leave theta's prior out "
                "for the default (Exponential with rate 1; uniform on (0, 1) "
                "for the positive stable family), or give one from what is "
                "known (priors={'theta': surpyval.prior.between(0.1, 1.5)})."
            )
        if set(improper) and not np.any(self.data.c == 0):
            raise ValueError(
                "With no failures, the data do not determine "
                f"{', '.join(improper)}; give each a prior."
            )

    # -- words ---------------------------------------------------------------
    def describe_data(self) -> str:
        d = self.data
        total, failed = int(d.w.sum()), int(d.w[d.c == 0].sum())
        m = self.n_beta
        return (
            f"{total} items ({failed} failed) in {self.n_groups} groups, "
            f"{m} covariate{'s' if m != 1 else ''}"
        )

    def same_data(self, other: Any) -> bool:
        a, b = self.data, other.data
        for name in ("x", "c", "w", "Z", "inv"):
            u, v = getattr(a, name), getattr(b, name)
            if u.shape != v.shape or not np.array_equal(u, v):
                return False
        return True

    def to_dict(self) -> dict:
        return {
            "target": self.tag,
            "mle": self.mle.to_dict(),
            "data": self.data.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> FrailtyTarget:
        import surpyval

        with ignoring_warnings():
            mle = surpyval.from_dict(d["mle"])
        return cls(mle, _Rows.from_dict(d["data"]))


def _covariate_sds(data: _Rows) -> npt.NDArray:
    """Each covariate's standard deviation in the data, the rows
    weighted by their counts."""
    mean = _covariate_means(data)
    out: npt.NDArray = np.sqrt(
        np.sum(data.w[:, None] * (data.Z - mean) ** 2, axis=0) / data.w.sum()
    )
    return out


def _covariate_means(data: _Rows) -> npt.NDArray:
    out: npt.NDArray = np.sum(data.w[:, None] * data.Z, axis=0) / data.w.sum()
    return out


@names_its_missing_bounds
class BayesianFrailty(BayesianResult):
    """
    A Bayesian fit of a parametric shared-frailty regression: the
    posterior of the baseline's parameters, the coefficients and the
    frailty's ``theta``, and the posterior predictive distribution of
    the life of a unit of a *new* group at given covariates (the
    frailty averaged over its distribution, as the maximum-likelihood
    model's ``sf`` does), or of a unit with a given ``frailty``.

    Built by a frailty fitter's ``fit_bayes`` (or ``fit_bayes_from_df``).

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians: the baseline's parameters, the
        coefficients, then ``theta``.
    posterior : Posterior
        The posterior's draws.
    default_priors : dict
        The priors SurPyval chose, by name, in words.
    mle : FrailtyModel
        The maximum-likelihood fit to the same data (with each group's
        own frailty).
    diagnostics : dict
        How the posterior was computed and its checks against the exact
        posterior (``pareto_k``, ``shift``, ``approximation``).
    family : str
        The frailty's distribution.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> rng = np.random.default_rng(4)
    >>> groups = np.repeat(np.arange(40), 6)
    >>> u = rng.gamma(2.0, 0.5, 40)[groups]
    >>> Z = rng.binomial(1, 0.5, (240, 1)).astype(float)
    >>> H = rng.exponential(1, 240) / (u * np.exp(0.5 * Z[:, 0]))
    >>> x = 10 * H**0.5
    >>> model = sp.WeibullFrailty.fit_bayes(x, Z=Z, groups=groups)
    >>> model.parameter_names
    ['alpha', 'beta', 'coef_0', 'theta']
    >>> lo, hi = model.param_cri("theta")
    >>> bool(0 < lo < model.params[-1] < hi)
    True
    >>> lo, hi = model.cri(8.0, [[1.0]])
    >>> bool(0 < lo < model.sf(8.0, [[1.0]]) < hi < 1)
    True
    """

    model_tag = "BayesianFrailty"

    def __init__(
        self,
        target: Any,
        posterior: Posterior,
        priors: PriorSpec,
        default_priors: dict[str, str],
        diagnostics: dict,
    ) -> None:
        diagnostics = {"method": "laplace", **dict(diagnostics)}
        super().__init__(
            target, posterior, priors, default_priors, diagnostics
        )
        self.family = target.frailty_family
        self.k_dist = target.k_dist
        self.kind = "Frailty"
        self.unit = getattr(self.mle, "unit", None)

    # -- every draw's functions ----------------------------------------------
    def _draws(self) -> npt.NDArray:
        return self.posterior.points

    def _weights(self) -> npt.NDArray:
        return self.posterior.weights

    def _check_Z(self, Z: Any) -> Any:
        if self.target.n_beta and Z is None:
            raise ValueError(
                "This model was fitted with covariates; 'Z' is required."
            )
        return Z if self.target.n_beta else None

    def _per_draw(self, fname: str, x: Any, Z: Any, frailty: Any) -> Any:
        """``fname`` at ``(x, Z)`` for every draw: ``(draws,) + shape``."""
        Z = self._check_Z(Z)
        # (the first draw's call validates the pairing of x and Z)
        values = []
        with np.errstate(all="ignore"):
            for d in self._draws():
                model = self.target.with_params(d)
                values.append(
                    np.asarray(
                        getattr(model, fname)(x, Z, frailty=frailty),
                        dtype=float,
                    )
                )
        return np.stack(values)

    def _mean(self, fname: str, x: Any, Z: Any, frailty: Any) -> Any:
        return self.posterior.expectation(self._per_draw(fname, x, Z, frailty))

    @keeps_query_shape
    def sf(
        self, x: npt.ArrayLike, Z: Any = None, *, frailty: Any = None
    ) -> Any:
        """
        The posterior predictive survival function at covariates ``Z``:
        the probability that a unit of a new group survives past ``x``,
        the uncertainty in the parameters and the group's frailty both
        averaged in.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like, optional
            The covariates: one row for every time, or a row per time
            (left out for a model fitted without covariates).
        frailty : float, optional
            A frailty to condition on (1 is a group at the mean of the
            gamma and inverse Gaussian frailties) in place of averaging
            over the frailty's distribution.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(40), 6)
        >>> u = rng.gamma(2.0, 0.5, 40)[groups]
        >>> x = 10 * (rng.exponential(1, 240) / u) ** 0.5
        >>> model = sp.WeibullFrailty.fit_bayes(x, groups=groups)
        >>> model.sf([5.0, 10.0]).shape
        (2,)
        >>> bool(model.sf(8.0, frailty=2.0) < model.sf(8.0, frailty=0.5))
        True
        """
        return self._mean("sf", x, Z, frailty)

    @keeps_query_shape
    def ff(
        self, x: npt.ArrayLike, Z: Any = None, *, frailty: Any = None
    ) -> Any:
        """The posterior predictive CDF at covariates ``Z`` (see
        :meth:`sf`)."""
        return 1.0 - self._mean("sf", x, Z, frailty)

    @keeps_query_shape
    def df(
        self, x: npt.ArrayLike, Z: Any = None, *, frailty: Any = None
    ) -> Any:
        """The posterior predictive density at covariates ``Z`` (see
        :meth:`sf`)."""
        return self._mean("df", x, Z, frailty)

    @keeps_query_shape
    def hf(
        self, x: npt.ArrayLike, Z: Any = None, *, frailty: Any = None
    ) -> Any:
        """The hazard of the posterior predictive distribution at
        covariates ``Z``, ``df / sf``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._mean("df", x, Z, frailty) / self._mean(
                "sf", x, Z, frailty
            )

    @keeps_query_shape
    def Hf(
        self, x: npt.ArrayLike, Z: Any = None, *, frailty: Any = None
    ) -> Any:
        """The cumulative hazard of the posterior predictive
        distribution at covariates ``Z``, ``-log sf``."""
        with np.errstate(divide="ignore"):
            return -np.log(self._mean("sf", x, Z, frailty))

    def _draw_quantiles(self, p: npt.NDArray, Z: Any, frailty: Any) -> Any:
        Z = self._check_Z(Z)
        out = []
        with ignoring_warnings(), np.errstate(all="ignore"):
            for d in self._draws():
                model = self.target.with_params(d)
                out.append(
                    np.atleast_1d(
                        np.asarray(
                            model.qf(p, Z, frailty=frailty), dtype=float
                        )
                    )
                )
        return np.stack(out)

    def _row(self, Z: Any, i: int, size: int) -> Any:
        """The covariate row of the ``i``-th of ``size`` probabilities."""
        if Z is None or not self.target.n_beta:
            return None
        rows = covariate_rows(Z, self.target.n_beta)
        return rows[i : i + 1] if len(rows) == size and size > 1 else rows[:1]

    @keeps_query_shape
    def qf(
        self, p: npt.ArrayLike, Z: Any = None, *, frailty: Any = None
    ) -> Any:
        """
        The quantile function of the posterior predictive distribution
        at covariates ``Z``: the time by which a unit of a new group has
        failed with probability ``p`` (:meth:`ff` inverted between the
        smallest and the largest of the draws' own quantiles).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(40), 6)
        >>> u = rng.gamma(2.0, 0.5, 40)[groups]
        >>> x = 10 * (rng.exponential(1, 240) / u) ** 0.5
        >>> model = sp.WeibullFrailty.fit_bayes(x, groups=groups)
        >>> b10 = model.qf(0.1)
        >>> bool(abs(model.ff(b10) - 0.1) < 1e-8)
        True
        """
        from scipy.optimize import brentq

        from surpyval.utils.validation import warn_outside_unit_interval

        flat = np.atleast_1d(np.asarray(p, dtype=float))
        warn_outside_unit_interval(flat)
        per_draw = self._draw_quantiles(flat, Z, frailty)
        # (one probability is every covariate row's: #1997)
        flat = np.broadcast_to(flat, (per_draw.shape[1],))
        out = np.full(len(flat), np.nan)
        for i, pi in enumerate(flat):
            q = per_draw[:, i]
            if not np.isfinite(pi) or not 0 <= pi <= 1:
                continue
            if pi in (0.0, 1.0) or not np.all(np.isfinite(q)):
                out[i] = np.nanmin(q) if pi == 0 else np.nanmax(q)
                continue
            lo, hi = float(q.min()), float(q.max())
            if lo == hi:
                out[i] = lo
                continue
            row = self._row(Z, i, len(flat))

            def gap(t: float, pi: float = pi, row: Any = row) -> float:
                return float(self.ff(t, row, frailty=frailty)) - pi

            out[i] = brentq(gap, lo, hi, xtol=1e-300, rtol=1e-13)
        return out

    # -- credible intervals --------------------------------------------------
    def cri(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        *,
        frailty: Any = None,
    ) -> npt.NDArray:
        """
        A credible interval for a function of the model at covariates
        ``Z``: the posterior's ``alpha_ci / 2`` and ``1 - alpha_ci / 2``
        points of the function's value over the parameters' draws (the
        group's frailty averaged over its distribution within each draw,
        or given as ``frailty``).

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like, optional
            The covariates.
        on : {'sf', 'ff', 'Hf', 'hf', 'df'}, optional
            The function (``'R'`` and ``'F'`` are ``'sf'`` and
            ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            1 minus the credible level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided adds a last ``[lower, upper]`` axis.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(40), 6)
        >>> u = rng.gamma(2.0, 0.5, 40)[groups]
        >>> x = 10 * (rng.exponential(1, 240) / u) ** 0.5
        >>> model = sp.WeibullFrailty.fit_bayes(x, groups=groups)
        >>> model.cri([5.0, 10.0], on="Hf").shape
        (2, 2)
        """
        check_alpha_ci(alpha_ci)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        if on not in _ON:
            raise ValueError(
                f"on must be one of {', '.join(_ON)}; got {on!r}. "
                "(quantile_cri gives the interval of a quantile, param_cri "
                "of a parameter.)"
            )
        levels = interval_levels(alpha_ci, bound)
        via_sf = on in ("ff", "Hf")
        values = self._per_draw("sf" if via_sf else on, x, Z, frailty)
        shape = values.shape[1:]
        flat = values.reshape(len(values), -1)
        out = []
        for level in levels:
            at = 1.0 - level if via_sf else level
            value = weighted_quantile(flat, self._weights(), at)
            if via_sf:
                with np.errstate(divide="ignore"):
                    value = 1.0 - value if on == "ff" else -np.log(value)
            out.append(np.reshape(value, shape))
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    def quantile_cri(
        self,
        p: npt.ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        *,
        frailty: Any = None,
    ) -> npt.NDArray:
        """
        A credible interval for the ``p`` quantile of life at covariates
        ``Z``: the posterior's points of each draw's own quantile.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(40), 6)
        >>> u = rng.gamma(2.0, 0.5, 40)[groups]
        >>> x = 10 * (rng.exponential(1, 240) / u) ** 0.5
        >>> model = sp.WeibullFrailty.fit_bayes(x, groups=groups)
        >>> lo, hi = model.quantile_cri(0.1)
        >>> bool(lo < model.qf(0.1) < hi)
        True
        """
        check_alpha_ci(alpha_ci)
        from surpyval.utils.validation import warn_outside_unit_interval

        levels = interval_levels(alpha_ci, bound)
        flat = np.reshape(np.asarray(p, dtype=float), -1)
        warn_outside_unit_interval(flat, "quantile_cri")
        per_draw = self._draw_quantiles(flat, Z, frailty)
        shape = paired_shape(p, per_draw.shape[1])
        out = [
            np.reshape(
                weighted_quantile(per_draw, self._weights(), level), shape
            )
            for level in levels
        ]
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    def _refuse_cb(self, what: str, instead: str) -> Any:
        raise ValueError(
            f"A Bayesian fit has credible intervals, not confidence "
            f"bounds: use {instead} in place of {what}."
        )

    def cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: a Bayesian fit's interval is :meth:`cri`."""
        return self._refuse_cb("cb", "cri(x, Z, on=...)")

    def quantile_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`quantile_cri`."""
        return self._refuse_cb("quantile_cb", "quantile_cri(p, Z)")

    def param_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`param_cri`."""
        return self._refuse_cb("param_cb", "param_cri(name)")

    def ppc(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: a frailty fit has no posterior predictive check yet
        (its replicates would need the groups' censoring design). The
        Laplace checks are in ``diagnostics``, and the family's residual
        checks on the maximum-likelihood fit: ``model.mle.diagnose()``."""
        raise ValueError(
            "A Bayesian frailty fit has no posterior predictive check: "
            "the Laplace approximation's checks are in model.diagnostics "
            "(pareto_k, approximation), and the family's residual checks "
            "on the maximum-likelihood fit, model.mle.diagnose()."
        )

    # -- saving --------------------------------------------------------------
    def to_dict(self) -> dict:
        """A strict-JSON dictionary of the fit: the maximum-likelihood
        fit, the rows as the fitter read them, the priors, the
        posterior's draws and the diagnostics. ``surpyval.from_dict``
        reads it."""
        return stamp_schema(super().to_dict())

    @classmethod
    def from_dict(cls, model_dict: dict) -> BayesianFrailty:
        """Rebuild a model from :meth:`to_dict`."""
        require_model_tag(
            model_dict, cls.model_tag, "a Bayesian frailty regression"
        )
        out: BayesianFrailty = super().from_dict(model_dict)
        return out


def without_frailty(target: FrailtyTarget) -> str:
    """The Bayesian fit that is this one without frailty, in words: the
    proportional hazards regression on the same baseline, or, with no
    covariates, the baseline distribution's own fit."""
    if not target.n_beta:
        return f"{target.baseline}.fit_bayes(x, c)"
    return f"{target.baseline}PH.fit_bayes(x, Z, c) (or PH({target.baseline}))"


def fit(
    fitter: Any,
    x: Any,
    Z: Any = None,
    c: Any = None,
    n: Any = None,
    groups: Any = None,
    *,
    priors: Any = None,
    importance: bool = False,
    method: str = "auto",
) -> BayesianFrailty:
    """The Bayesian fit of a parametric shared-frailty regression; see
    ``FrailtyFitter.fit_bayes``."""
    from surpyval.bayes.engines.laplace import K_BAD
    from surpyval.utils.no_maximum import quiet_maximum_warnings
    from surpyval.utils.warnings import caller_stacklevel, collecting_warnings

    try:
        with collecting_warnings() as caught:
            with quiet_maximum_warnings(), np.errstate(all="ignore"):
                mle = fitter.fit(x, Z=Z, c=c, n=n, groups=groups)
    except ValueError as e:
        raise ValueError(
            "fit_bayes starts from the maximum-likelihood fit, which "
            f"refuses these data: {e}"
        ) from None
    for w in caught:
        if str(w.message).startswith("Dropped "):
            warnings.warn(
                str(w.message), w.category, stacklevel=caller_stacklevel()
            )
    aliased = np.atleast_1d(getattr(mle, "aliased", ())).astype(int)
    if aliased.size:
        names = list(mle.parameter_names)
        which = ", ".join(names[mle.k_dist + j] for j in aliased.tolist())
        raise ValueError(
            f"The data do not determine {which} (the coefficient of a "
            "column that is constant or a combination of the others). "
            "Leave the column out."
        )
    target = FrailtyTarget(mle)
    # The posterior of log(theta) is skewed towards theta = 0 wherever
    # the data do not rule a small theta out, which a normal's draws do
    # not know: on the Laplace engine they are always reweighted by the
    # exact posterior, and a fit the engine cannot reweight is refused.
    laplace = method in ("auto", "laplace")
    with collecting_warnings() as caught:
        model: BayesianFrailty = fit_target(
            target,
            priors,
            method=method,
            importance=True if laplace else importance,
            result=BayesianFrailty,
        )
    diagnostics = model.diagnostics
    if model.method == "laplace" and not diagnostics["importance"]:
        raise ValueError(
            "The Laplace approximation cannot be trusted for this frailty "
            "fit: the Pareto k of the exact posterior against the normal "
            f"is {float(diagnostics['pareto_k']):.2f} (above {K_BAD}), so "
            "the posterior is far from normal and its draws cannot be "
            "reweighted. This is usual where the data show little or no "
            "frailty: the posterior of log(theta) then runs off towards "
            "theta = 0 (the model without frailty) and has no peak a "
            "normal describes. Fit the model without frailty, "
            f"{without_frailty(target)}; or, if frailty is known to be "
            "there, give theta an informative prior that keeps it away "
            "from 0 (priors={'theta': surpyval.prior.between(low, high)}); "
            "or use the maximum-likelihood fit (fit), which takes a "
            "theta of 0 and says so."
        )
    for w in caught:
        warnings.warn(
            str(w.message), w.category, stacklevel=caller_stacklevel()
        )
    return model
