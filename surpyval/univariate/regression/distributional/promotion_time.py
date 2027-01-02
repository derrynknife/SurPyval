"""Promotion-time (bounded cumulative hazard) cure regression.

Some units never have the event. The mixture-cure model
(:mod:`.mixture_cure`) splits the population into the cured and the
susceptible. The promotion-time model (Yakovlev and Tsodikov 1996; Chen,
Ibrahim and Sinha 1999) gets a cured fraction another way: a unit's
cumulative hazard rises to a ceiling :math:`\\theta` instead of without
end,

.. math::
    H(t \\mid z) = \\theta(z)\\, F_0(t), \\qquad
    S(t \\mid z) = \\exp\\{-\\theta(z)\\, F_0(t)\\},

with :math:`F_0` a lifetime distribution function. The survival levels
off at the cure fraction :math:`\\exp\\{-\\theta(z)\\}`. Its biological
reading: a unit carries a Poisson number, mean :math:`\\theta`, of latent
causes (say, cancer cells left after treatment), each of which would
cause the event after a time with distribution :math:`F_0`; the unit is
cured if it carries none. With the covariates on :math:`\\theta` alone
(through a log link, the default) it is a proportional hazards model,
:math:`H(t \\mid z) = e^{b'z} H_0(t)`, whose baseline cumulative hazard
:math:`H_0 = \\theta F_0` is bounded.

As the mixture cure model is, it is a distributional regression of a
*defective* distribution: the latency's parameters and one more,
``theta``. The likelihood is the regressions' own (every censoring,
truncation, count and weight of SurPyval's data model), a failure
contributing :math:`\\theta f_0 e^{-\\theta F_0}`, a unit still running
:math:`e^{-\\theta F_0}`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import minimize

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.distributions.promotion_time import (
    LR_FAR_LOOKS,
)
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    log1mexp,
    unboxed,
)
from surpyval.utils.aliases import canonical_name
from surpyval.utils.shapes import check_paired_rows, covariate_rows
from surpyval.utils.warnings import ignoring_warnings

from .._log_age import name_of_ours, shown_name
from .._no_maximum import (
    COVARIATES,
    UNPENALISED,
    Words,
    baseline_start,
    refusal_wanted,
)
from . import _concave, _links, _one_shape, _ways_out
from ._cure_bounds import CuredShareBounds
from .fitter import DistributionalFitter, uniform_draws
from .mixture_cure import _follow_up
from .model import DistributionalRegressionModel

#: The distributions :math:`F_0` a promotion-time model takes: the
#: continuous lifetimes on the positive half-line whose distribution
#: function rises to 1. (A Gompertz with a negative shape does not, so
#: it is not offered.)
LATENCIES = (
    "Weibull",
    "Exponential",
    "Gamma",
    "LogNormal",
    "LogLogistic",
    "Rayleigh",
    "InverseGaussian",
    "BirnbaumSaunders",
    "GeneralizedGamma",
    "ExpoWeibull",
)

#: The ceiling of the cumulative hazard; the cure fraction is exp(-theta).
THETA = "theta"

#: The smallest and largest starting value of theta (cure fractions of
#: 0.98 and 0.02).
_START = (-onp.log(0.98), -onp.log(0.02))


#: The ``theta`` past which the plateau is too low for the data to show, the
#: one that a likelihood-ratio profile is searched from there besides, and the
#: ones from which on it has run off, and where it has
#: (``_lr_profile_starts``).
_NO_PLATEAU, _FEW, _RUN_OFF, _FAR_OFF = 30.0, 10.0, 1e3, 1e8


class PromotionTimeDistribution:
    """A lifetime distribution whose cumulative hazard is bounded: the
    latency's parameters, then ``theta``, with :math:`S(t) =
    \\exp\\{-\\theta F_0(t)\\}`."""

    _LR_FAR_LOOKS = LR_FAR_LOOKS

    def __init__(self, latency: Any) -> None:
        self.latency = latency
        self.name = latency.name + "PromotionTimeCure"
        self.parameter_names = [*latency.parameter_names, THETA]
        self.bounds = (*latency.bounds, (0, None))
        self.support = latency.support
        self.k = len(self.parameter_names)

    def __reduce__(self) -> Any:
        return (_promotion_time, (self.latency.name,))

    def __repr__(self) -> str:
        return f"{self.name} (a {self.latency.name} latency)"

    def _F0(self, x: Numeric, lat: Any) -> Boxable:
        return self.latency.ff(x, *lat)

    def Hf(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, theta = params
        return theta * self._F0(x, lat)

    def log_sf(self, x: Numeric, *params: Boxable) -> Boxable:
        return -self.Hf(x, *params)

    def sf(self, x: Numeric, *params: Boxable) -> Boxable:
        return np.exp(-self.Hf(x, *params))

    def ff(self, x: Numeric, *params: Boxable) -> Boxable:
        return -np.expm1(-self.Hf(x, *params))

    def log_ff(self, x: Numeric, *params: Boxable) -> Boxable:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(-np.expm1(-self.Hf(x, *params)))

    def hf(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, theta = params
        return theta * self.latency.df(x, *lat)

    def df(self, x: Numeric, *params: Boxable) -> Boxable:
        return self.hf(x, *params) * self.sf(x, *params)

    def log_df(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, theta = params
        with np.errstate(divide="ignore", invalid="ignore"):
            return (
                np.log(theta)
                + self.latency.log_df(x, *lat)
                - theta * self._F0(x, lat)
            )

    def window_from_latency(
        self, alone: Boxable, low: Numeric, high: Numeric, *params: Boxable
    ) -> Boxable:
        """``log(F(high) - F(low))`` from ``alone``, the latency's:
        ``-theta F0(low) + log(1 - exp(-theta exp(alone)))``."""
        *lat, theta = params
        opens = low > self.support[0]
        # (its slope can be a nan at the start of the support)
        F0 = self._F0(onp.where(opens, low, high), lat)
        d = theta * np.exp(alone)
        # (log(1 - exp(-d)) is log d where d is next to 0, or underflows)
        small = unboxed(d) < 1e-20
        inside = np.where(
            small,
            np.log(theta) + alone,
            log1mexp(np.where(small, 1.0, d)),
        )
        return inside - theta * np.where(opens, F0, 0.0)

    def qf(self, u: Numeric, *params: Boxable) -> Boxable:
        """The population's quantile: infinite at and above the
        probability of ever failing, ``1 - exp(-theta)``."""
        *lat, theta = params
        u = onp.asarray(u, dtype=float)
        with onp.errstate(all="ignore"):
            # F0(t) = -log(1 - u) / theta
            target = -onp.log1p(-u) / theta
            inside = target < 1
            value = self.latency.qf(onp.where(inside, target, 0.5), *lat)
            out = onp.where(inside, value, onp.inf)
        return onp.where(onp.isnan(target), onp.nan, out)

    def mean(self, *params: float) -> float:
        # Some units never fail, whatever theta (exp(-theta) > 0)
        return float("inf")

    def _lr_profile_starts(
        self, searches: Any, params: npt.NDArray, idx: int
    ) -> list:
        """A start for the profile of the parameter ``idx`` at its value in
        ``params``, besides those from the fit, where the data show no
        plateau. The fit's ``theta`` then runs off and a search from it stays
        there, with the likelihood level in ``theta``, though away from the
        estimate a ``theta`` of a few units can have the higher one.

        It is where a search held to ``theta`` below ``_RUN_OFF`` comes to
        from ``theta = _FEW``, where the likelihood is higher than with
        ``theta`` run off, and inside the region that the walk goes to the end
        of: past it a lower deviance does not move the crossing. None
        elsewhere, for a search that is started twice on a level goes further
        along it, to where doubles cannot confirm a crossing."""
        k = self.k - 1
        if k not in searches._free() or idx == k:
            return []
        fitter = searches.fitted.model
        if self.latency._time_roles is None or fitter.links[k] != "log":
            return []
        data = searches.surv_data
        middle = onp.mean(onp.atleast_2d(data.Z), axis=0, keepdims=True)
        fitted = fitter._dist_params_at(middle, searches.params)
        *lat, theta = onp.ravel(fitted)
        if not theta > _NO_PLATEAU:
            return []

        def at_middle(at: npt.NDArray) -> Any:
            """``theta`` at the mean covariates, over that at 0: numpy's
            number, of which one over 0 is infinite."""
            return onp.divide(fitter._dist_params_at(middle, at)[k][0], at[k])

        t = float(onp.median(data.x))
        with onp.errstate(all="ignore"):
            H = theta * onp.ravel(self._F0(t, lat))[0]
            unit = 1.0 / at_middle(params)
            few = self._with_theta(params, idx, _FEW, unit, t, H)
            found, value = self._best_from(searches, few, idx, at_middle, True)
            theta = found[k] * at_middle(found)
            if not theta < 0.99 * _RUN_OFF:
                return []
            above = 2.0 * (value - searches._lr_reference_nll())
            if not above < searches._lr_walked_to:
                return []
            unit = 1.0 / at_middle(found)
            far = self._with_theta(found, idx, _FAR_OFF, unit, t, H)
            _, off = self._best_from(searches, far, idx, at_middle, False)
        return [found] if value < off - 1e-6 else []

    def _lr_nearer(self, searches: Any, params: npt.NDArray, idx: int) -> Any:
        """The best parameters with ``theta`` at ``_FAR_OFF`` and the one at
        ``idx`` held at its value in ``params``, or ``None``. Past there the
        likelihood is level in ``theta``: the cumulative hazard is
        ``theta F0``, and the latency's time scale goes with it."""
        k = self.k - 1
        fitter = searches.fitted.model
        if (
            idx == k
            or k not in searches._free()
            or self.latency._time_roles is None
            or fitter.links[k] != "log"
        ):
            return None
        data = searches.surv_data
        middle = onp.mean(onp.atleast_2d(data.Z), axis=0, keepdims=True)

        def at_middle(at: npt.NDArray) -> Any:
            return onp.divide(fitter._dist_params_at(middle, at)[k][0], at[k])

        t = float(onp.median(data.x))
        with onp.errstate(all="ignore"):
            *lat, theta = onp.ravel(fitter._dist_params_at(middle, params))
            if not theta > _FAR_OFF:
                return None
            H = theta * onp.ravel(self._F0(t, lat))[0]
            unit = 1.0 / at_middle(params)
            near = self._with_theta(params, idx, _FAR_OFF, unit, t, H)
            found, value = self._best_from(
                searches, near, idx, at_middle, False
            )
        return found if onp.isfinite(value) else None

    def _with_theta(
        self,
        params: npt.NDArray,
        idx: int,
        theta: float,
        unit: float,
        t: float,
        H: float,
    ) -> npt.NDArray:
        """``params`` with ``theta`` at the mean covariates, ``unit`` times it
        at the reference, and the latency's time scale such that the
        cumulative hazard at ``t`` is ``H``; where that scale is the parameter
        ``idx``, which is held, with the ``theta`` that it leaves."""
        out, k = onp.array(params, dtype=float), self.k - 1
        roles = self.latency._time_roles
        if idx < k and roles[idx] != "shape":
            out[k] = unit * H / onp.ravel(self._F0(t, out[:k]))[0]
            return out
        out[k] = unit * theta
        longer = t / onp.ravel(self.latency.qf(H / theta, *out[:k]))[0]
        for i, role in enumerate(roles):
            if role == "log_time":
                out[i] += onp.log(longer)
            elif role != "shape":
                out[i] *= longer if role == "time" else 1 / longer
        return out

    def _best_from(
        self,
        searches: Any,
        start: npt.NDArray,
        idx: int,
        at_middle: Callable[[npt.NDArray], Any],
        few: bool,
    ) -> tuple[npt.NDArray, float]:
        """The best parameters found from ``start`` with the one at ``idx``
        held, and ``theta`` at the mean covariates held too or, for a ``few``,
        at most ``_RUN_OFF``; and their negative log-likelihood. Not a number
        where there is none, or the search did not leave a place that is not
        the best.

        The search moves over that ``theta``, and over each coefficient by the
        spread of its covariate, so that neither the unit of a covariate nor
        its 0 has a part in it."""
        k, coords = self.k - 1, searches._lr_coords()[0]
        free = [j for j in searches._free() if j not in (idx, k)]
        lost = onp.full(start.size, onp.nan), onp.nan
        size = onp.ones(start.size)
        columns = onp.concatenate(
            searches.fitted.model._require_positions()
        ).astype(int)
        spread = onp.std(onp.atleast_2d(searches.surv_data.Z), axis=0)
        spread = spread[columns]
        size[self.k :] = 1.0 / onp.where(spread > 0, spread, 1.0)
        size = onp.append(size[free], [1.0] if few else [])

        def params_at(v: npt.NDArray) -> npt.NDArray:
            out, u = start.copy(), v * size
            out[free] = [coords[j].from_u(w) for j, w in zip(free, u)]
            theta = onp.exp(u[-1]) if few else theta_0
            out[k] = theta / at_middle(out)
            return out

        def nll(v: npt.NDArray) -> float:
            value = float(searches.neg_ll(params_at(v)))
            return value if onp.isfinite(value) else 1e300

        theta_0 = start[k] * at_middle(start)
        at = [coords[j].to_u(start[j]) for j in free]
        if few:
            at.append(float(onp.log(theta_0)))
        v = onp.array(at, dtype=float) / size
        if not onp.all(onp.isfinite(v)) or not nll(v) < 1e300:
            return lost
        if not v.size:
            return params_at(v), nll(v)
        ends: list[Any] = [(None, None)] * len(free)
        ends += [(None, onp.log(_RUN_OFF))] if few else []
        found = minimize(nll, v, method="L-BFGS-B", bounds=ends)
        if not found.success and not found.fun < nll(v) - 1e-6:
            return lost
        return params_at(found.x), float(found.fun)

    def _latency_start(
        self, data: Any, held: dict | None, words: Words
    ) -> Any:
        """The latency fitted as if every unit could fail, or a guess at
        it. (``held`` and ``words``: see ``baseline_start``.)"""
        return baseline_start(
            self.latency, data, refusal_wanted(), held, words, cured=True
        )

    def _fit_from_surpyval_data(
        self, data: Any, held: dict | None = None, words: Words = COVARIATES
    ) -> Any:
        """The start of the search: the latency and cure fraction of the
        mixture-cure (limited-failure) fit without covariates, the cure
        fraction ``1 - lfp_p`` read as ``exp(-theta)``."""
        from surpyval.utils.warnings import ignoring_warnings

        with ignoring_warnings():
            try:
                # (where one time explains the failures the fit with a share
                # is one of few that is not refused, and no better a start)
                if self.latency._unread_share(data) is not None:
                    raise ValueError("one time explains the failures")
                fitted = self.latency._fit_from_surpyval_data(data, lfp=True)
                params = [float(v) for v in fitted.params]
                p = float(fitted.lfp_p)
            except Exception:
                fitted = self._latency_start(data, held, words)
                params = [float(v) for v in fitted.params]
                p = 0.5
        if not onp.all(onp.isfinite(params)) or not onp.isfinite(p):
            fitted = self._latency_start(data, held, words)
            params, p = [float(v) for v in fitted.params], 0.5
        theta = -onp.log1p(-min(max(p, 0.02), 0.98))

        class _Start:
            pass

        start = _Start()
        start.params = onp.array(  # type: ignore[attr-defined]
            [*params, min(max(theta, _START[0]), _START[1])]
        )
        return start

    def fit(self, **kwargs: Any) -> Any:
        """The promotion-time fit without covariates (the null model of
        the global likelihood-ratio test)."""
        x = kwargs.pop("x")
        n = len(onp.atleast_1d(onp.asarray(x, dtype=float)))
        if onp.ndim(x) == 2:
            n = onp.asarray(x).shape[0]
        fitter = PromotionTimeCureFitter(self)
        return fitter.fit(x, onp.zeros((n, 0)), covariates={}, **kwargs)

    def from_params(self, params: Any) -> Any:
        """The univariate promotion-time distribution with these
        parameters; with an Exponential F0, the Gompertz that it is."""
        import surpyval

        *lat, theta = (float(v) for v in params)
        if canonical_name(self.latency) == "Exponential":
            return surpyval.Gompertz.from_params([-lat[0], lat[0] * theta])
        return surpyval.PromotionTime(self.latency).from_params([*lat, theta])


_PROMOTION: dict[str, PromotionTimeDistribution] = {}


def _promotion_time(name: str) -> PromotionTimeDistribution:
    """The promotion-time form of the latency distribution called
    ``name`` (one object per distribution, so fitters and models share
    it)."""
    import surpyval

    if name not in _PROMOTION:
        _PROMOTION[name] = PromotionTimeDistribution(getattr(surpyval, name))
    return _PROMOTION[name]


def _check_latency(latency: Any) -> None:
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    if not isinstance(latency, ParametricFitter):
        raise ValueError(
            "PromotionTimeCure takes the distribution F0 (Weibull, "
            "LogNormal, ...); got {!r}.".format(latency)
        )
    if name_of_ours(latency) == "Gompertz":
        raise ValueError(
            "A promotion-time cure model is not available with a Gompertz "
            "F0: with a negative shape the Gompertz's own distribution "
            "function stops short of 1, so its cure fraction could not be "
            "told apart from theta's. A Gompertz with a negative shape is "
            "itself a cure model: fit Gompertz (or Distributional(Gompertz)) "
            "instead."
        )
    if name_of_ours(latency) not in LATENCIES:
        raise ValueError(
            "A promotion-time cure model is not available with a {} F0: "
            "F0 is one of {} (continuous lifetimes on the positive "
            "half-line).".format(shown_name(latency), ", ".join(LATENCIES))
        )


class PromotionTimeCureFitter(DistributionalFitter):
    """A promotion-time cure regression fitter; build one with
    :func:`PromotionTimeCure`.

    The parameters are the latency distribution's at the reference row
    (``Z = 0``, or the covariate means with ``center=True``), then
    ``theta``, the ceiling of the cumulative hazard there (the cure
    fraction is ``exp(-theta)``), then each parameter's coefficients on
    its link scale, named ``<parameter>_<column>``. Every coefficient has
    SurPyval's sign: a positive one means a shorter life (on ``theta``,
    a larger cumulative hazard and a smaller cure fraction; with the log
    link ``exp`` of it is a hazard ratio).
    """

    fitter_kind = "promotion-time cure fitter"
    name_suffix = ""

    _shortens = (THETA,)

    def _lr_mp_neg_ll(self, data: Any) -> Any:
        """The likelihood of ``data`` at 50 digits, for the likelihood-ratio
        searches, or ``None`` (``_promotion_at_50_digits``)."""
        from ._promotion_at_50_digits import neg_ll_at_50_digits

        return neg_ll_at_50_digits(self, data)

    def _concave(self, data: Any, held: dict) -> Any:
        return _concave.cure(self, data, held, mixture=False)

    def _shapes(self, data: Any, held: dict) -> Any:
        return _one_shape.shapes_of(self, data, held, mixture=False)

    def _refuse_no_maximum(
        self,
        data: Any,
        held: Any,
        names: list[str],
        words: Words = COVARIATES,
    ) -> None:
        super()._refuse_no_maximum(data, held, names, words)
        if words is UNPENALISED:
            # (with a penalty, only of the covariates that it leaves alone)
            return
        _ways_out.refuse_tightening(self, data, held, "running")
        _ways_out.refuse_steep(self, data, held)

    def _refuse_after_search(
        self, data: Any, held: dict, params: npt.NDArray, Z: npt.NDArray
    ) -> bool:
        return _ways_out.refuse_short_follow_up(self, data, held, params, None)

    @staticmethod
    def _check_distribution(distribution: Any) -> None:
        if not isinstance(distribution, PromotionTimeDistribution):
            raise ValueError(
                "PromotionTimeCureFitter is built by "
                "PromotionTimeCure(latency), e.g. "
                "PromotionTimeCure(Weibull)."
            )

    def _model_class(self) -> Any:
        return PromotionTimeCureModel

    def _say_verdict(self, verdict: Any, values: dict, data: Any) -> None:
        """As the family's, except where theta runs off towards infinity
        (the cure fraction towards 0), alone or with the latency's
        parameters carrying it there: the data then show no cured
        fraction, and the warning says so."""
        from surpyval.utils.no_maximum import warn_no_maximum

        from .._fit_skeleton import NO_MAXIMUM_CONSEQUENCE

        theta = float(values.get(THETA, onp.nan))
        names = list(verdict.baseline or ())
        theta_runs = (
            verdict.no_maximum and not verdict.runaway and THETA in names
        )
        if theta_runs and theta > 1.0:
            warn_no_maximum(
                "the likelihood keeps increasing as theta ({:.4g}), the "
                "ceiling of the cumulative hazard at the reference row, "
                "runs on towards infinity, and the cure fraction "
                "exp(-theta) towards 0: the data show no sign of units "
                "that never fail there (no plateau at the end of "
                "follow-up), so the cure fraction is not "
                "identified".format(theta),
                NO_MAXIMUM_CONSEQUENCE,
                "fit F0 alone, without a cure fraction (a PH or AFT model, "
                "or Distributional({})), or follow the units for "
                "longer".format(self.dist.latency.name),
            )
            return
        super()._say_verdict(verdict, values, data)

    def _repr_details(self) -> list[str]:
        return [f"{self.dist.latency.name} F0"]

    @property
    def latency(self) -> Any:
        """The distribution :math:`F_0` of the promotion times."""
        return self.dist.latency

    @property
    def _failures_from(self) -> Any:
        """The distribution whose support the failures lie in."""
        return self.dist.latency

    @property
    def signs(self) -> tuple[float, ...]:
        latency = self.dist.latency.name
        return tuple(
            1.0 if name == THETA else _links.sign(latency, name)
            for name in self.parameter_names
        )

    def _resolve_covariates(
        self,
        covariates: Mapping[str, Any] | None,
        p: int,
        names: list[str] | None,
    ) -> tuple[npt.NDArray, ...]:
        """As the distributional regression's, with this default: every
        column on ``theta`` and none on F0, the proportional hazards
        form."""
        if covariates is None:
            covariates = {THETA: list(range(p))}
        return super()._resolve_covariates(covariates, p, names)

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        *params: float,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``size`` draws at each covariate row of ``Z``, row by row, and
        the row each was drawn at. A unit that never fails is drawn as
        ``inf``."""
        from surpyval.utils.rng import as_generator

        Z_arr = onp.atleast_2d(onp.asarray(Z, dtype=float))
        rng = None if random_state is None else as_generator(random_state)
        x, Z_out = [], []
        for row in Z_arr:
            dist_params = [
                float(onp.ravel(v)[0])
                for v in self._dist_params_at(row, params)
            ]
            U = uniform_draws(size, rng)
            x.append(onp.asarray(self.dist.qf(U, *dist_params), dtype=float))
            Z_out.append(onp.tile(row, (size, 1)))
        return onp.concatenate(x), onp.vstack(Z_out)


class PromotionTimeCureModel(CuredShareBounds, DistributionalRegressionModel):
    r"""
    A fitted promotion-time cure regression (:func:`PromotionTimeCure`).

    A unit with covariates :math:`z` has the bounded cumulative hazard
    :math:`H(t \mid z) = \theta(z) F_0(t \mid z)`, so

    .. math::
        S(t \mid z) = \exp\{-\theta(z) F_0(t \mid z)\}, \qquad
        P(\text{cured} \mid z) = e^{-\theta(z)}, \qquad
        \log \theta(z) = \log \theta + x_\theta(z)' b_\theta .

    ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf`` and the bounds are the
    population's: the survival levels off at the cure probability, the
    quantile function is infinite beyond the probability of ever
    failing, and :meth:`mean` is infinite. Each takes
    ``susceptible=True`` for the life of a unit that does fail, whose
    survival is :math:`(S(t) - e^{-\theta}) / (1 - e^{-\theta})`.

    ``params`` are F0's parameters at ``Z = 0`` (at ``center`` for a fit
    with ``center=True``), then ``theta`` there, then each parameter's
    coefficients, named ``<parameter>_<column>``. A positive coefficient
    means a shorter life; on ``theta`` (log link) ``exp`` of it is the
    hazard ratio, the same at every age, as in a Cox model.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullPromotionTimeCure
    >>> rng = np.random.default_rng(5)
    >>> z = rng.binomial(1, 0.5, 600)
    >>> theta = 0.5 * np.exp(0.8 * z)
    >>> causes = rng.poisson(theta)
    >>> life = np.array([
    ...     (100 * rng.weibull(2.0, k)).min() if k else np.inf
    ...     for k in causes
    ... ])
    >>> x, c = np.minimum(life, 400.0), (life > 400).astype(int)
    >>> model = WeibullPromotionTimeCure.fit(x, z, c=c)
    >>> model.parameter_names
    ['alpha', 'beta', 'theta', 'theta_coef_0']
    >>> model.cure_probability([[0], [1]]).round(2)
    array([0.65, 0.29])
    """

    _dict_model = "PromotionTimeCureModel"
    _repr_title = "Promotion-Time Cure Regression SurPyval Model"

    @classmethod
    def _fitter_from_dict(cls, model_dict: dict, links: tuple) -> Any:
        latency = str(model_dict.get("latency"))
        if canonical_name(latency) not in LATENCIES:
            raise ValueError(f"Unknown latency distribution {latency!r}")
        dist = _promotion_time(latency)
        return PromotionTimeCureFitter(
            dist, links=dict(zip(dist.parameter_names, links))
        )

    def _subclass_dict_entries(self) -> dict:
        return {"latency": self.latency.name}

    @property
    def latency(self) -> Any:
        """The distribution :math:`F_0` of the promotion times."""
        dist: Any = self.distribution
        return dist.latency

    # -- the two parts ------------------------------------------------------

    _share_kind = "limit"
    _cure_parameter = THETA
    _cure_words = "exp(-theta)"

    def _cured_from_value(self, value: npt.NDArray) -> npt.NDArray:
        return onp.exp(-value)

    def _cured_from_link(self, eta: npt.NDArray) -> npt.NDArray:
        return onp.exp(-_links.inverse(self.links[-1], eta))

    def _wald_cure_problem(self) -> str | None:
        """Why the Wald bound on the cured share means nothing, or None:
        with no maximum, where the search stopped has no spread to read (60
        units that all failed gave theta = 6e20 and the bound [0, 0])."""
        theta = float(self.params[list(self.parameter_names).index(THETA)])
        state = getattr(self, "maximum", None)
        if state == "unverified" and onp.exp(-theta) < 1e-6:
            return (
                "the search did not reach a maximum (as its fit warned): it "
                f"stopped at theta = {theta:.4g}, a cured share of 0"
            )
        if state != "no finite maximum":
            return None
        return (
            "the fit's likelihood has no finite maximum (as its fit warned; "
            f"theta is {theta:.4g} where its search stopped)"
        )

    def _share_hazard(self, Z: Any, params: Any) -> Any:
        return self.model._dist_params_at(Z, params)[-1]

    def _parts(self, Z: Any) -> tuple[list[npt.NDArray], npt.NDArray]:
        """F0's parameters and theta at each row of ``Z``."""
        rows = self._rows(Z)
        with onp.errstate(all="ignore"):
            values = self.model._dist_params_at(rows, self._eval_params())
        values = [
            onp.asarray(v, dtype=float) * onp.ones(rows.shape[0])
            for v in values
        ]
        missing = ~onp.all(onp.isfinite(rows), axis=1)
        values = [onp.where(missing, onp.nan, v) for v in values]
        return values[:-1], values[-1]

    def theta_at(self, Z: Any) -> Any:
        """The ceiling of the cumulative hazard, :math:`\\theta(z)`, at
        each row of ``Z`` (a number for one row)."""
        _, theta = self._parts(Z)
        return float(theta[0]) if theta.size == 1 else theta

    def cure_probability(self, Z: Any) -> Any:
        """
        The probability that a unit with covariates ``Z`` never fails,
        :math:`e^{-\\theta(z)}`: the level its survival curve settles at.
        """
        _, theta = self._parts(Z)
        out = onp.exp(-theta)
        return float(out[0]) if out.size == 1 else out

    def susceptible_probability(self, Z: Any) -> Any:
        """The probability that a unit with covariates ``Z`` ever fails,
        :math:`1 - e^{-\\theta(z)}`."""
        _, theta = self._parts(Z)
        out = -onp.expm1(-theta)
        return float(out[0]) if out.size == 1 else out

    def cure_given_survival(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        r"""
        The probability that a unit still running at age ``x`` is one
        that never fails, :math:`e^{-\theta(z)} / S(x \mid z)
        = \exp\{-\theta(z) (1 - F_0(x))\}`: the cure probability at
        ``x = 0``, rising towards 1. ``x`` and ``Z`` pair as for
        :meth:`sf`.
        """
        t = onp.asarray(x, dtype=float)
        cure = onp.asarray(self.cure_probability(Z), dtype=float)
        check_paired_rows(t.size, cure.size, grid=False)
        S = onp.asarray(self.sf(t, Z), dtype=float)
        with onp.errstate(all="ignore"):
            out = cure / S
        return onp.where(onp.isnan(S), onp.nan, onp.minimum(out, 1.0))

    def _susceptible_call(self, fn: str, x: Any, Z: Any) -> npt.NDArray:
        """The distribution of a unit that does fail, its ``fn`` at
        ``x`` for each row of ``Z``: with :math:`F_0` and
        :math:`q = 1 - e^{-\theta}`, :math:`F_u = (1 - e^{-\theta
        F_0}) / q` and :math:`f_u = \theta f_0 e^{-\theta F_0} / q`."""
        t = onp.asarray(x, dtype=float)
        lat, theta = self._parts(Z)
        check_paired_rows(t.size, theta.size)
        size = max(t.size, theta.size)
        flat = onp.broadcast_to(t.reshape(-1), (size,))
        lat = [onp.broadcast_to(v, (size,)) for v in lat]
        theta = onp.broadcast_to(theta, (size,))
        lower = float(self.latency.support[0])
        with onp.errstate(all="ignore"):
            q = -onp.expm1(-theta)
            if fn == "qf":
                u = flat
                target = -onp.log1p(-u * q) / theta
                out = onp.asarray(self.latency.qf(target, *lat), dtype=float)
            else:
                inside = onp.where(flat <= lower, lower + 1.0, flat)
                F0 = onp.asarray(self.latency.ff(inside, *lat), dtype=float)
                S0 = onp.asarray(self.latency.sf(inside, *lat), dtype=float)
                f0 = onp.asarray(self.latency.df(inside, *lat), dtype=float)
                F0 = onp.where(flat <= lower, 0.0, F0)
                S0 = onp.where(flat <= lower, 1.0, S0)
                f0 = onp.where(flat < lower, 0.0, f0)
                Fu = onp.expm1(-theta * F0) / onp.expm1(-theta)
                # S_u = e^{-theta F0} (1 - e^{-theta S0}) / q, with the
                # latency's own S0: 1 - F0 rounds in the far tail, which the
                # mean of a heavy-tailed fit is made of
                Su = onp.exp(-theta * F0) * -onp.expm1(-theta * S0) / q
                fu = theta * f0 * onp.exp(-theta * F0) / q
                out = {
                    "sf": Su,
                    "ff": Fu,
                    "df": fu,
                    "hf": fu / Su,
                    "Hf": -onp.log(Su),
                }[fn]
        out = onp.where(onp.isnan(flat + theta), onp.nan, out)
        if t.ndim == 0 and size == 1:
            return out[0]
        return out.reshape(t.shape) if t.size == size else out

    def sf(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """
        Survival at ``x`` for covariates ``Z``: the population's, which
        levels off at :meth:`cure_probability`. ``susceptible=True``
        gives the survival of a unit that does fail.
        """
        if susceptible:
            return self._susceptible_call("sf", x, Z)
        return super().sf(x, Z, **kw)

    def ff(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Failure probability by ``x``; as :meth:`sf`. The population's
        rises to :meth:`susceptible_probability`, not to 1."""
        if susceptible:
            return self._susceptible_call("ff", x, Z)
        return super().ff(x, Z, **kw)

    def df(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Density at ``x``; as :meth:`sf`."""
        if susceptible:
            return self._susceptible_call("df", x, Z)
        return super().df(x, Z, **kw)

    def hf(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Hazard rate at ``x``; as :meth:`sf`. The population's is
        :math:`\\theta f_0`, which falls towards 0 with :math:`f_0`."""
        if susceptible:
            return self._susceptible_call("hf", x, Z)
        return super().hf(x, Z, **kw)

    def Hf(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Cumulative hazard at ``x``; as :meth:`sf`. The population's
        rises to ``theta``."""
        if susceptible:
            return self._susceptible_call("Hf", x, Z)
        return super().Hf(x, Z, **kw)

    def qf(
        self,
        p: npt.ArrayLike,
        Z: Any,
        *,
        grid: bool = False,
        susceptible: bool = False,
    ) -> npt.NDArray:
        """
        The quantile at probability ``p`` for covariates ``Z``. The
        population's is infinite at and beyond the probability of ever
        failing; ``susceptible=True`` gives the age by which a fraction
        ``p`` of the units that do fail have failed.
        """
        if not susceptible:
            return super().qf(p, Z, grid=grid)
        from surpyval.utils.validation import warn_outside_unit_interval

        u = onp.asarray(p, dtype=float)
        u = onp.where(warn_outside_unit_interval(u), onp.nan, u)
        if grid:
            rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
            return onp.stack(
                [
                    self._susceptible_call("qf", u.reshape(-1), row)
                    for row in rows
                ]
            )
        return self._susceptible_call("qf", u, Z)

    def _quantile_cb_rows(
        self,
        probs: npt.NDArray,
        rows: npt.NDArray,
        alpha_ci: float,
        bound: str,
        method: str,
        *args: Any,
        **kwargs: Any,
    ) -> npt.NDArray:
        """``quantile_cb``'s bounds, as the mixture cure model's: with
        ``method="lr"`` the upper bound is ``inf`` wherever the
        likelihood region holds parameters whose probability of ever
        failing at the row, ``1 - exp(-theta)``, is at most ``p``: read
        from the profile lower bound on ``theta`` at the row."""
        sup = super()._quantile_cb_rows
        if method != "lr":
            return sup(probs, rows, alpha_ci, bound, method, *args, **kwargs)
        return self._cured_quantile_lr(
            sup,
            THETA,
            lambda low, q: -onp.expm1(-low) <= q,
            "1 - exp(-theta) at theta's lower bound is at most p",
            probs,
            rows,
            alpha_ci,
            bound,
            *args,
            **kwargs,
        )

    def mean(self, Z: Any, *, susceptible: bool = False) -> Any:
        """
        The mean life of a unit with covariates ``Z``. The population's
        is infinite (some units never fail; returned as ``inf`` without a
        warning); ``susceptible=True`` gives the mean life of a unit that
        does fail, by numerical integration of its survival.
        """
        from ..tvc_path import integrate_life

        _, theta = self._parts(Z)
        out = onp.full(theta.shape, onp.nan)
        finite = ~onp.isnan(theta)
        if not susceptible:
            out[finite] = onp.inf
        else:
            rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
            rows = onp.broadcast_to(rows, (theta.size, rows.shape[1]))
            for j in onp.flatnonzero(finite):

                def of(fn: str, row: Any = rows[j : j + 1]) -> Any:
                    return lambda t: self._susceptible_call(fn, t, row)

                with ignoring_warnings():
                    out[j] = integrate_life(of("sf"), 0.0, of("Hf"))
        return float(out[0]) if out.size == 1 else out

    def _mean_at(self, rows_c: npt.NDArray, params: Any) -> npt.NDArray:
        """The mean that the bounds are of: infinite at any parameters, as
        :meth:`mean` has it. (An integral of the survival is finite where the
        share that never fails is too small for it to see.)"""
        known = onp.all(onp.isfinite(rows_c), axis=1)
        return onp.where(known, onp.inf, onp.nan)

    def distribution_at(self, Z: Any) -> Any:
        """
        The distribution of a unit with the covariate row ``Z``, as a
        univariate model with every univariate function:
        ``PromotionTime(F0).from_params(...)``, or with an Exponential F0
        the ``Gompertz`` with a negative shape, which is the same
        distribution.
        """
        return super().distribution_at(Z)

    def _times_at_hazard(
        self, params: Any, center: Any, H_target: Any, Z: Any
    ) -> npt.NDArray:
        """The times at which the population's cumulative hazard reaches
        ``H_target``, row by row of ``Z`` (a bootstrap refit's
        quantiles, for ``quantile_cb``), infinite where the target is past
        ``theta``."""
        rows = onp.asarray(self._centred(Z, center), dtype=float)
        with onp.errstate(all="ignore"):
            u = -onp.expm1(-onp.asarray(H_target, dtype=float))
            values = self.model._dist_params_at(rows, params)
            values = [
                onp.asarray(v, dtype=float) * onp.ones(rows.shape[0])
                for v in values
            ]
            return onp.asarray(self.distribution.qf(u, *values), dtype=float)

    def follow_up(self) -> dict:
        """
        Whether the units were followed for long enough to tell a cured
        fraction from failures still to come: Maller and Zhou's check,
        as :meth:`MixtureCureModel.follow_up
        <surpyval.univariate.regression.distributional.mixture_cure.MixtureCureModel.follow_up>`.
        """
        data = getattr(self, "data", None)
        if data is None:
            raise ValueError(
                "follow_up needs the data the model was fitted to, which "
                "a restored model does not keep."
            )
        return _follow_up(data)


def PromotionTimeCure(
    latency: Any,
    covariates: Mapping[str, Any] | None = None,
    links: Mapping[str, str] | None = None,
) -> PromotionTimeCureFitter:
    r"""
    A promotion-time (bounded cumulative hazard) cure regression fitter:
    the cumulative hazard rises to a ceiling :math:`\theta(z)` instead
    of without end, so a fraction :math:`e^{-\theta(z)}` of the units
    never fails.

    .. math::
        S(t \mid z) = \exp\{-\theta(z)\, F_0(t)\}

    In words: think of each unit as carrying a random (Poisson) number of
    hidden causes of failure, on average :math:`\theta`, each of which
    would cause the event after a time drawn from :math:`F_0`; the unit
    fails at the first, and never fails if it carries none. The
    covariates act on :math:`\theta` through a log link by default, so
    ``exp`` of a coefficient is a hazard ratio, constant in time: the
    model is a proportional hazards model with the bounded baseline
    cumulative hazard :math:`\theta F_0(t)`. That is the difference from
    :func:`MixtureCure`, where the covariates move the cured fraction
    and the timing of the failures separately.

    Parameters
    ----------
    latency : ParametricFitter
        The distribution :math:`F_0`: Weibull, Exponential, Gamma,
        LogNormal, LogLogistic, Rayleigh, InverseGaussian,
        BirnbaumSaunders, GeneralizedGamma or ExpoWeibull.
    covariates : dict, optional
        The default of ``fit``'s ``covariates``: each parameter's
        columns of ``Z``, e.g. ``{"theta": [0, 1], "alpha": [0]}``. By
        default every column acts on ``theta`` and none on F0.
    links : dict, optional
        A link per parameter (the default is log for a positive
        parameter, ``theta`` included, and identity for one on the whole
        line).

    Returns
    -------
    PromotionTimeCureFitter
        With ``fit``, ``fit_from_df`` and ``fit_penalised``, each
        returning a :class:`PromotionTimeCureModel`.

    Examples
    --------
    >>> from surpyval import PromotionTimeCure, Weibull
    >>> PromotionTimeCure(Weibull)
    WeibullPromotionTimeCure: promotion-time cure fitter (Weibull F0)
    >>> PromotionTimeCure(Weibull).links
    ('log', 'log', 'log')
    """
    _check_latency(latency)
    return PromotionTimeCureFitter(
        _promotion_time(latency.name), covariates, dict(links or {})
    )
