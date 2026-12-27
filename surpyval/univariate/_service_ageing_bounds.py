"""The bounds of a fitted
:class:`~surpyval.univariate.service_ageing.ServiceAgeingModel`: Wald,
likelihood ratio (``method="lr"``) and bootstrap (``"bootstrap"``,
``"bca"``) on its parameters, its survival, its lives under a plan of
services, the ratio of two of them, and the rate of ageing.

**Wald.** The delta method over every fitted parameter, from the inverse
observed information.

**Likelihood ratio.** The set of values of a quantity ``psi`` that the data
don't rule out, ``{psi : 2 [l(hat) - sup{l : psi = psi}] <= c}``, ``c`` the
chi-squared critical value with one degree of freedom (Cox & Hinkley 1974,
section 9.3; Meeker & Escobar 1998, section 8.3), found by
:func:`surpyval._likelihood_ratio.profile.profile_bounds`. The power rate
is searched in ``kappa = (ref / theta)^p``, what the rate gains by the
typical time since a service ``ref``: no effect is ``kappa = 0``, where
the likelihood is smooth, and ``theta``'s bound is read from it.

**Bootstrap.** The items are drawn with replacement, each with its
services, censoring and entry, and the model refitted to each resample
from its estimate (Efron 1981; Efron & Tibshirani 1993, ch. 13).
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from autograd import jacobian
from scipy.special import expit
from scipy.stats import norm

from surpyval._bootstrap import Resample, Resampling, at_limit
from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._likelihood_ratio.search import (
    central_jacobian,
    critical_value,
    signed_side,
)
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.univariate._service_mean import mean_life
from surpyval.univariate._service_rate import (
    P_RANGE,
    Schedule,
    log_rate,
    to_core,
    to_natural,
)
from surpyval.utils.aliases import canonical_name
from surpyval.utils.linalg import cb_link, sf_link_bound

if TYPE_CHECKING:
    from surpyval.univariate.service_ageing import ServiceAgeingModel


def check_tau(tau: Any) -> float:
    """A restricted mean's horizon: a finite number, 0 or more."""
    try:
        t = float(tau)
    except (TypeError, ValueError):
        t = np.nan
    if not np.isfinite(t) or t < 0:
        raise ValueError(
            "tau, the age the mean life is taken up to, must be one finite "
            f"number, 0 or more; got {tau!r}."
        )
    return t


# -- a model's parameters at one point --
class Point:
    """The parameters a quantity is worked out at: the distribution's
    ``theta`` and the rate's ``core``."""

    def __init__(
        self, model: ServiceAgeingModel, theta: Any, core: tuple
    ) -> None:
        self.dist, self.shape = model.dist, model.rate_shape
        self.ref = model._ref
        self.theta, self.core = theta, core

    @classmethod
    def of(cls, model: ServiceAgeingModel) -> Point:
        return cls(model, list(model.dist_params), model._core)


class LogRate:
    """The log of the rate of ageing at the times ``s`` since a
    service."""

    def __init__(self, s: npt.NDArray) -> None:
        self.s = s
        self.size = s.size

    def one(self, i: int) -> LogRate:
        return LogRate(self.s[i : i + 1])

    def at_zero_theta(self) -> float | None:
        """Where the (first) value runs as ``theta`` goes to 0."""
        return np.inf if self.s[0] > 0 else None

    def at(self, q: Point) -> npt.NDArray:
        return np.asarray(
            log_rate(q.shape, self.s, q.core, q.ref), dtype=float
        )

    def of(self, model: ServiceAgeingModel) -> npt.NDArray:
        return self.at(Point.of(model))


class LogLife(LogRate):
    """The log of the ages by which fractions ``p`` have failed under a
    plan of services."""

    def __init__(self, p: npt.NDArray, plan: Schedule) -> None:
        self.p, self.plan = p, plan
        self.size = p.size

    def at_zero_theta(self) -> None:
        return None

    def one(self, i: int) -> LogLife:
        plan = self.plan
        if plan.interval is not None and plan.interval.size > 1:
            plan = Schedule(plan.interval[i : i + 1])
        return LogLife(self.p[i : i + 1], plan)

    def at(self, q: Point) -> npt.NDArray:
        with np.errstate(all="ignore"):
            v = np.asarray(q.dist.qf(self.p, *q.theta), dtype=float)
            return np.log(self.plan.age_at(q.shape, v, q.core, q.ref))

    def slope(self, model: ServiceAgeingModel) -> npt.NDArray:
        """The slope of the log life in ``params``: ``F(v(q)) = p`` holds
        as they move, so ``d log q = -dF / (q f(v) r)`` at ``q`` fixed."""
        dist, k = model.dist, model._k_dist
        life = np.exp(self.of(model))
        phi = np.asarray(model.params, dtype=float)

        def failed(par: Any) -> Any:
            return dist.ff(
                _ages(model, life, self.plan, par),
                *[par[j] for j in range(k)],
            )

        J = np.asarray(jacobian(failed)(phi), dtype=float)
        v = model._v(life, self.plan)
        _, since = self.plan.since(life)
        density = np.asarray(
            dist.df(v, *model.dist_params), dtype=float
        ) * np.exp(model._log_rate(since))
        return -J.reshape(self.size, phi.size) / (life * density)[:, None]


class LogLifeRatio(LogRate):
    """The log of how many times as long items serviced at each
    ``interval`` last as those serviced every ``than``: the ratio of the
    mean lives, or of the ages by which a fraction ``p`` have failed."""

    def __init__(
        self, interval: npt.NDArray, than: float, p: float | None
    ) -> None:
        if p is not None and (np.ndim(p) != 0 or not 0 < float(p) < 1):
            raise ValueError(
                "p, the fraction failed whose ages are compared, is one "
                f"number between 0 and 1 (None for the mean lives); got "
                f"{p!r}."
            )
        self.interval, self.than, self.p = interval, than, p
        self.size = interval.size

    def at_zero_theta(self) -> None:
        return None

    def one(self, i: int) -> LogLifeRatio:
        return LogLifeRatio(self.interval[i : i + 1], self.than, self.p)

    def _log(self, q: Point, tau: float) -> float:
        plan = Schedule(float(tau))
        if self.p is not None:
            return float(LogLife(np.array([self.p]), plan).at(q)[0])
        base = q.dist.from_params([float(v) for v in q.theta])
        with np.errstate(all="ignore"):
            return float(np.log(mean_life(base, q.shape, q.core, q.ref, plan)))

    def at(self, q: Point) -> npt.NDArray:
        base = self._log(q, self.than)
        return np.array([self._log(q, t) - base for t in self.interval])


def _ages(
    model: ServiceAgeingModel, t: npt.NDArray, plan: Schedule | None, par: Any
) -> Any:
    """The effective ages at ``t`` as an ``autograd`` function of the
    reported parameters ``par``."""
    if plan is None:
        return t
    k = model._k_dist
    own = [par[j] for j in range(k, len(model.params))]
    core = to_core(model.rate_shape, own, model._ref)
    return plan.effective(model.rate_shape, t, core, model._ref)


# -- Wald --
def _coordinates(model: ServiceAgeingModel) -> tuple:
    """The coordinates that numerical slopes are taken in, all of order 1:
    the log of a positive parameter, ``b`` times the typical time since a
    service; those a parameter was fitted in only. The model's place in
    them, the parameters they stand for and their covariance."""
    phi = np.asarray(model.params, dtype=float)
    free = [j for j in range(phi.size) if j not in model._held()]
    positive = [lo == 0 for lo, _ in model._parameter_bounds()]
    names = model.parameter_names
    scale = np.array(
        [
            (
                phi[j]
                if positive[j]
                else 1.0 / model._ref if names[j] == "b" else 1.0
            )
            for j in free
        ]
    )
    cov = model.covariance()[np.ix_(free, free)] / np.outer(scale, scale)
    at = np.zeros(len(free))

    def point(w: npt.NDArray) -> Point:
        par = phi.copy()
        for j, s, step in zip(free, scale, w):
            par[j] = (
                phi[j] * np.exp(step) if positive[j] else (phi[j] + s * step)
            )
        k = model._k_dist
        core = to_core(model.rate_shape, list(par[k:]), model._ref)
        return Point(model, list(par[:k]), tuple(float(q) for q in core))

    return at, point, cov


def _ends(alpha_ci: float, bound: str) -> list[float]:
    """The normal quantiles of a bound's ends."""
    if bound == "two-sided":
        z = float(norm.ppf(1.0 - alpha_ci / 2.0))
        return [-z, z]
    z = float(norm.ppf(1.0 - alpha_ci))
    return [-z if bound == "lower" else z]


def _wald_on_log(
    model: ServiceAgeingModel, value: Any, alpha_ci: float, bound: str
) -> npt.NDArray:
    centre = np.asarray(value.of(model), dtype=float)
    with np.errstate(all="ignore"):
        if isinstance(value, LogLife):
            J = value.slope(model)
            cov = model.covariance()
        else:
            at, point, cov = _coordinates(model)
            J = central_jacobian(lambda w: value.at(point(w)), at)
        var = np.einsum("ij,jk,ik->i", J, cov, J)
        se = np.sqrt(np.maximum(var, 0.0))
        out = np.exp(centre[:, None] + np.outer(se, _ends(alpha_ci, bound)))
        sure = ~np.isfinite(centre)
        out[sure] = np.exp(centre[sure])[:, None]
    return out


def _wald_survival(
    model: ServiceAgeingModel,
    t: npt.NDArray,
    plan: Schedule | None,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    cov = model.covariance()
    phi = np.asarray(model.params, dtype=float)
    dist, k = model.dist, model._k_dist
    v = t if plan is None else model._v(t, plan)
    # Where nothing moves (before 0, at infinity) the slope is 0.
    live = np.isfinite(v) & (v > 0) & np.isfinite(t)
    at = np.where(live, t, 1.0)

    def alive(par: Any) -> Any:
        return dist.sf(
            _ages(model, at, plan, par), *[par[j] for j in range(k)]
        )

    with np.errstate(all="ignore"):
        J = np.asarray(jacobian(alive)(phi), dtype=float)
        J = J.reshape(t.size, phi.size) * live[:, None]
        se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, cov, J), 0.0))
        base = model._base
        out = np.array(
            sf_link_bound(
                np.asarray(base.sf(v), dtype=float),
                se,
                alpha_ci,
                bound,
                cb_link(dist),
                np.asarray(base.ff(v), dtype=float),
                on,
            ),
            dtype=float,
        )
    out[np.isnan(v)] = np.nan
    return out


def rmst(
    model: ServiceAgeingModel, plan: Schedule, tau: float, alpha_ci: float
) -> dict:
    """The restricted mean life and its Wald interval, on the logit of its
    fraction of ``tau``."""
    value = model._mean(plan, tau)
    try:
        at, point, cov = _coordinates(model)
    except ValueError as error:
        raise ValueError(
            f"{error} The estimate alone is mean(tau={tau:g})."
        ) from None

    def of(w: npt.NDArray) -> npt.NDArray:
        q = point(w)
        base = q.dist.from_params([float(v) for v in q.theta])
        return np.array([mean_life(base, q.shape, q.core, q.ref, plan, tau)])

    with np.errstate(all="ignore"):
        g = np.ravel(central_jacobian(of, at))
        se = float(np.sqrt(max(float(g @ cov @ g), 0.0)))
        lower = upper = value
        if tau > 0 and se > 0 and 0 < value < tau:
            centre = np.log(value) - np.log(tau - value)
            width = se * (1.0 / value + 1.0 / (tau - value))
            z = norm.ppf(1.0 - alpha_ci / 2.0)
            lower = float(tau * expit(centre - z * width))
            upper = float(tau * expit(centre + z * width))
    return {
        "rmst": value,
        "se": se,
        "lower": lower,
        "upper": upper,
        "tau": tau,
    }


# -- what a likelihood-ratio or bootstrap bound needs --
def _data(model: ServiceAgeingModel, kind: str) -> Any:
    d = model._data
    if d is None:
        raise ValueError(
            f"{kind} bounds need the data the model was fitted to, which a "
            "model restored from a dictionary or built from parameters "
            "does not have: refit it, or use the Wald bound "
            "(method='wald')."
        )
    if model.maximum == "no finite maximum":
        raise ValueError(
            f"{kind} bounds need a finite maximum of the likelihood, and "
            "this fit has none (it warned which parameter runs off). Fit "
            "the other shape of the rate (rate=), or hold a parameter of "
            "this one (fixed=)."
        )
    return d


# -- likelihood ratio --
class _Region:
    """The likelihood-ratio searches of a model, and the parameters they
    move over.

    With one parameter of the rate fitted they are the distribution's, then
    ``b``, or ``kappa`` and ``p`` (one of them held). With ``theta`` and
    ``p`` both fitted the set of parameters that the data don't rule out
    can reach ``theta = 0``, a rate of ``s^p`` alone, with a life as long
    to match. So the searches move over ``share = kappa / (1 + kappa)``,
    from 0 (no effect) to 1 (there), and the scale of the life of an item
    serviced at the typical interval, which stays finite; and over ``p`` in
    the range that the fit looks for it in."""

    def __init__(self, model: ServiceAgeingModel) -> None:
        from surpyval.univariate._service_data import log_lik
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        d = _data(model, "Likelihood-ratio")
        self.model, k = model, model._k_dist
        self.k = k
        power = model.rate_shape == "power"
        self.reported = not power or "theta" in model.fixed
        self.both = power and not model.fixed
        names = list(model.parameter_names)
        bounds = model._parameter_bounds()
        if not self.reported:
            names[k] = "share" if self.both else "kappa"
            bounds[k] = (0, 1) if self.both else (0, None)
        if self.both:
            names[self._scale] = "scale at the typical interval"
            bounds[k + 1] = P_RANGE
        self.names = names
        params = self.place(Point.of(model))
        cov = None
        if model._covariance is not None:
            at, point, own = _coordinates(model)
            with np.errstate(all="ignore"):
                J = central_jacobian(lambda w: self.place(point(w)), at)
            cov = J @ own @ J.T

        def neg_ll(phi: npt.NDArray) -> float:
            q = self.point(phi)
            return -float(log_lik(q.dist, d, q.theta, q.shape, q.core))

        self.neg_ll = neg_ll
        self.search = LikelihoodRegion(
            neg_ll,
            params,
            names,
            bounds,
            set(model._held()),
            cov,
            np.asarray(model.params, dtype=float).tobytes(),
        )

    # -- the life's scale --
    @property
    def _scale(self) -> int:
        """Which of the distribution's parameters is its scale."""
        return 1 if canonical_name(self.model.dist) == "Gamma" else 0

    def _stretched(self, theta: list, factor: float) -> list:
        """The distribution's parameters for lives ``factor`` times as
        long."""
        out, j = list(theta), self._scale
        name = canonical_name(self.model.dist)
        if name == "LogNormal":
            out[j] = theta[j] + np.log(factor)
        elif name in ("Gamma", "Exponential"):  # a rate
            out[j] = theta[j] / factor
        else:
            out[j] = theta[j] * factor
        return out

    # -- to and from the searches' parameters --
    def place(self, q: Point) -> npt.NDArray:
        """Where a point is in the searches' parameters."""
        if self.reported:
            own = to_natural(q.shape, q.core, q.ref)
            return np.array([*q.theta, *own], dtype=float)
        if not self.both:
            return np.array([*q.theta, *q.core], dtype=float)
        kappa, p = q.core
        theta = self._stretched(q.theta, 1.0 / (1.0 + kappa / (p + 1.0)))
        return np.array([*theta, kappa / (1.0 + kappa), p], dtype=float)

    def point(self, phi: npt.NDArray) -> Point:
        theta = [float(v) for v in phi[: self.k]]
        own = tuple(float(v) for v in phi[self.k :])
        model = self.model
        if self.reported:
            core = to_core(model.rate_shape, list(own), model._ref)
            return Point(model, theta, tuple(float(v) for v in core))
        if not self.both:
            return Point(model, theta, own)
        share, p = min(own[0], 1.0 - 1e-12), own[1]
        kappa = share / (1.0 - share)
        theta = self._stretched(theta, 1.0 + kappa / (p + 1.0))
        return Point(model, theta, (kappa, p))

    def bounds(
        self,
        value: Any,
        alpha_ci: float,
        bound: str,
        at_zero: float | None = None,
        at_none: float | None = None,
    ) -> npt.NDArray:
        """The bounds on ``value`` (one of a quantity's points): itself
        where it is not finite. ``at_zero`` is where it runs (``-inf`` or
        ``inf``) as ``theta`` goes to 0 with the life under services held,
        and ``at_none`` as ``theta`` goes to ``inf``: its bound on that side
        where, with ``p`` fitted too, the data don't rule that out."""

        def psi(phi: npt.NDArray) -> float:
            with np.errstate(all="ignore"):
                return float(value(self.point(phi)))

        two = bound == "two-sided"
        at = psi(self.search.params)
        if not np.isfinite(at) and at_none is None:
            return np.full(2 if two else 1, at)
        if not self.both or (at_zero is None and at_none is None):
            return profile_bounds(self.search, psi, alpha_ci, bound)
        level, side = signed_side(alpha_ci, bound)
        critical = critical_value(level, side)
        tail = level / 2.0 if two else level
        out = []
        for end in ("lower", "upper") if two else (side,):
            here = -np.inf if end == "lower" else np.inf
            open_ended = (
                at_zero == here and self.deviance_at_zero <= critical
            ) or (at_none == here and self.deviance_at_none <= critical)
            if open_ended:
                out.append(here)
                continue
            with bound_as_asked(bound, alpha_ci=alpha_ci):
                out.append(
                    float(profile_bounds(self.search, psi, tail, end)[0])
                )
        return np.array(out)

    # -- the ends of theta's range, with p fitted --
    @cached_property
    def deviance_at_none(self) -> float:
        """Twice what the log-likelihood falls by at no effect
        (``theta`` ``inf``), the life at its best."""
        model = self.model
        if model._null_neg_ll is None:
            return np.inf
        return 2.0 * (model._null_neg_ll - model._neg_ll)

    @cached_property
    def deviance_at_zero(self) -> float:
        """Twice what the log-likelihood falls by as ``theta`` goes to 0,
        ``p`` and the life at their best."""
        from scipy.optimize import minimize_scalar

        from surpyval.univariate.service_ageing import _profile

        model = self.model

        def cost(log_p: float) -> float:
            core = (1e10, float(np.exp(log_p)))
            best = _profile(model.dist, model._data, "power", core)
            return np.inf if best is None else -best[0]

        low, high = np.log(P_RANGE)
        grid = np.linspace(low, high, 9)
        values = [cost(g) for g in grid]
        i = int(np.argmin(values))
        around = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        res = minimize_scalar(cost, bounds=around, method="bounded")
        return 2.0 * (min(float(res.fun), values[i]) - model._neg_ll)


def region(model: ServiceAgeingModel) -> _Region:
    """The model's searches, kept while its parameters are as they are."""
    point = np.asarray(model.params, dtype=float).tobytes()
    kept = model.__dict__.get("_lr_search")
    if kept is None or kept.search.point != point:
        kept = model.__dict__["_lr_search"] = _Region(model)
    return kept


def _undefined_at_none(model: ServiceAgeingModel, name: str) -> None:
    """Refuse a bound on a parameter that no effect leaves undefined."""
    if model._at_no_effect and "p" not in model.fixed:
        raise ValueError(
            f"{name} has no bound in this fit: the best rate of ageing is "
            "constant, where p has no meaning, and without it nor has the "
            "distance of theta from there. Hold p, fit(..., rate='power', "
            "fixed={'p': 1}), for a bound on theta; ageing_rate_cb and "
            "cb_at_interval bound what the rate does."
        )


def lr_param(
    model: ServiceAgeingModel, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``param_cb(method="lr")``."""
    r = region(model)
    if name in ("theta", "p"):
        _undefined_at_none(model, name)
    if name == "p" and r.both:
        # At no effect every p is as good, so where the data don't rule
        # that out they rule out no p.
        level, side = signed_side(alpha_ci, bound)
        if r.deviance_at_none <= critical_value(level, side):
            low, high = P_RANGE
            ends = {"two-sided": [low, high], "lower": [low]}
            return np.array(ends.get(side, [high]))
    if name in r.names:
        return profile_bounds(r.search, name, alpha_ci, bound)
    if "p" in model.fixed:
        # theta falls as kappa rises: its profile, read backwards
        side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        with bound_as_asked(bound):
            kappa = profile_bounds(r.search, "kappa", alpha_ci, side)
        p = model.fixed["p"]
        return np.array(
            [
                to_natural("power", (q, p), model._ref)[0] if q > 0 else np.inf
                for q in kappa[::-1]
            ]
        )
    if name == "theta":

        def log_theta(q: Point) -> float:
            return np.log(q.ref) - np.log(q.core[0]) / q.core[1]

        return np.exp(r.bounds(log_theta, alpha_ci, bound, -np.inf, np.inf))
    # The scale of the life: as theta goes to 0 it takes it without end.
    j = model.parameter_names.index(name)
    dist = canonical_name(model.dist)
    if dist == "LogNormal":
        return r.bounds(lambda q: q.theta[j], alpha_ci, bound, np.inf)
    away = -np.inf if dist in ("Gamma", "Exponential") else np.inf
    return np.exp(
        r.bounds(lambda q: np.log(q.theta[j]), alpha_ci, bound, away)
    )


def _lr_on_log(
    model: ServiceAgeingModel, value: Any, alpha_ci: float, bound: str
) -> npt.NDArray:
    r = region(model)
    rows = []
    for i in range(value.size):
        one = value.one(i)
        away = one.at_zero_theta()
        rows.append(r.bounds(lambda q: one.at(q)[0], alpha_ci, bound, away))
    with np.errstate(over="ignore"):
        return np.exp(np.array(rows, dtype=float))


def _lr_survival(
    model: ServiceAgeingModel,
    t: npt.NDArray,
    plan: Schedule | None,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """One bound on ``log Hf`` at each age, mapped to ``on``."""
    r = region(model)
    side = _side(on, bound)
    rows = []
    for i in range(t.size):
        here, own = t[i : i + 1], plan
        if plan is not None and plan.interval is not None:
            if plan.interval.size > 1:
                own = Schedule(plan.interval[i : i + 1])

        def log_H(
            q: Point, x: npt.NDArray = here, own: Schedule | None = own
        ) -> float:
            v = x if own is None else model._v(x, own, q.core)
            return np.log(-q.dist.log_sf(v, *q.theta))[0]

        # (an effective age means ever less as theta goes to 0)
        away = -np.inf if own is None and here[0] > 0 else None
        with bound_as_asked(bound):
            rows.append(r.bounds(log_H, alpha_ci, side, away))
    with np.errstate(over="ignore"):
        H = np.exp(np.array(rows, dtype=float))
    return _from_H(H, on, bound)


def _side(on: str, bound: str) -> str:
    if on == "sf" and bound != "two-sided":
        return {"lower": "upper", "upper": "lower"}[bound]
    return bound


def _from_H(H: npt.NDArray, on: str, bound: str) -> npt.NDArray:
    """Bounds on ``Hf`` (its ends on the last axis) as bounds on
    ``on``."""
    if on == "sf":
        return np.exp(-H[..., ::-1])
    if on == "ff":
        return -np.expm1(-H)
    return H


# -- bootstrap --
def _resampling(model: ServiceAgeingModel) -> Resampling:
    from surpyval.univariate.service_ageing import ServiceAgeingFitter, _fit

    d = model._data
    fitter = ServiceAgeingFitter(model.dist)
    init = np.asarray(model.params, dtype=float)

    def refit(resample: Resample) -> Any:
        return _fit(
            fitter,
            d.resample(resample.counts),
            model.rate_shape,
            model.fixed,
            init,
            tell=False,
            near=True,
        )

    return Resampling(d.n, refit)


def refit_bounds(model: ServiceAgeingModel) -> RefitBounds:
    """The bootstrap of ``model``, kept while its parameters are as they
    are."""
    _data(model, "Bootstrap")
    if model._at_no_effect:
        raise ValueError(
            "Bootstrap bounds don't hold in this fit: the best rate of "
            "ageing is constant, the edge of what theta can be, where the "
            "refits pile up on the edge too. Use method='lr'."
        )
    point = np.asarray(model.params, dtype=float)
    kept = model.__dict__.get("_refit_bounds")
    if kept is None or kept.point != point.tobytes():
        kept = model.__dict__["_refit_bounds"] = RefitBounds(
            lambda: _resampling(model), point, alternative="method='lr'"
        )
    return kept


def _boot(
    model: ServiceAgeingModel,
    kind: str,
    value: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The interval of ``value(fit)`` over the refits, its ends on the
    last axis."""
    rb = refit_bounds(model)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='lr', which needs no refits"
    )
    out = np.asarray(
        rb.interval(
            kind,
            value,
            value(model),
            alpha_ci,
            bound,
            n_boot,
            random_state,
            fits,
        ),
        dtype=float,
    )
    return out if bound == "two-sided" else out[..., None]


def boot_param(
    model: ServiceAgeingModel,
    i: int,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``param_cb`` by the bootstrap. A refit whose rate ran off has its
    parameter there, at the limit."""
    name = model.parameter_names[i]

    def value(fit: ServiceAgeingModel) -> list:
        params = np.asarray(fit.params, dtype=float)
        if fit.maximum == "no finite maximum" and name == "b":
            params = at_limit(params, [i]) * np.sign(params[i])
        return [params[i]]

    return _boot(model, kind, value, alpha_ci, bound, n_boot, random_state)[0]


# -- the front doors --
def on_log(
    model: ServiceAgeingModel,
    value: Any,
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """Bounds on ``exp(value)``, one row a point: formed on ``value``, the
    log, by ``method``."""
    if value.size == 0:
        return np.empty((0, 2 if bound == "two-sided" else 1))
    if method == "wald":
        return _wald_on_log(model, value, alpha_ci, bound)
    if method == "lr":
        return _lr_on_log(model, value, alpha_ci, bound)

    def draw(fit: ServiceAgeingModel) -> npt.NDArray:
        with np.errstate(over="ignore"):
            return np.exp(value.of(fit))

    return _boot(model, method, draw, alpha_ci, bound, n_boot, random_state)


def _mean_at(q: Point, plan: Schedule) -> float:
    base = q.dist.from_params([float(v) for v in q.theta])
    return float(mean_life(base, q.shape, q.core, q.ref, plan))


def _past_a_mean(q: Point, plan: Schedule) -> float:
    """How far past infinity the mean life under ``plan`` is, where it is
    infinite: 0 where it is just so."""
    ever = plan.interval is not None and np.all(np.isfinite(plan.interval))
    if not ever and q.shape == "exponential" and q.core[0] < 0:
        # (the item stops ageing, short of some lives)
        return -float(q.core[0])
    if canonical_name(q.dist) != "LogLogistic":
        return 0.0
    faster = 0.0 if ever or q.shape != "power" or q.core[0] == 0 else q.core[1]
    return 1.0 - (float(faster) + 1.0) * float(q.theta[1])


def means(
    model: ServiceAgeingModel,
    plans: list[Schedule],
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The bounds on the mean life under each of the ``plans``, on its log,
    over every parameter of the fit at once."""
    from surpyval._function_bounds import (
        Source,
        function_bounds,
        over_refits,
        time_scale,
    )

    def none() -> Any:
        raise AssertionError("not asked for by this method")

    # (each kind has its own coordinates; the bootstrap has none, but refits)
    here = Point.of(model)
    point: Any = lambda _: here
    source = Source(
        np.asarray(model.params, dtype=float),
        none,
        none,
        over_refits(lambda: refit_bounds(model), lambda fit: fit),
    )
    if method == "wald":
        at, point, cov = _coordinates(model)
        source = Source(at, lambda: cov, none)
    elif method == "lr":
        r = region(model)
        point = r.point
        source = Source(r.search.params, none, lambda: r.search)
    else:
        refit_bounds(model)

    def read(of: Any) -> Any:
        def value(what: Any, k: npt.NDArray) -> npt.NDArray:
            own = (
                point(what) if isinstance(what, np.ndarray) else Point.of(what)
            )
            return np.array([of(own, plans[i]) for i in k], dtype=float)

        return value

    return function_bounds(
        source,
        read(_mean_at),
        len(plans),
        time_scale(method, np.array([_mean_at(here, p) for p in plans])),
        method,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        past=read(_past_a_mean),
    )


def survival(
    model: ServiceAgeingModel,
    t: npt.NDArray,
    plan: Schedule | None,
    on: str,
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """Bounds on ``on`` at the ages ``t`` under ``plan``, or at the
    effective ages ``t`` (``plan`` None)."""
    if method == "wald":
        return _wald_survival(model, t, plan, on, alpha_ci, bound)
    if method == "lr":
        return _lr_survival(model, t, plan, on, alpha_ci, bound)

    def value(fit: ServiceAgeingModel) -> Any:
        return fit._base.Hf(t if plan is None else fit._v(t, plan))

    H = _boot(
        model,
        method,
        value,
        alpha_ci,
        _side(on, bound),
        n_boot,
        random_state,
    )
    with np.errstate(over="ignore"):
        return _from_H(H, on, bound)
