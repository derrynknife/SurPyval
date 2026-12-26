"""The bounds of a parametric shared-frailty model on what it predicts:
its survival curve (``cb``), its quantiles (``quantile_cb``), the survival
beyond an age (``cs_cb``) and Kendall's tau within a group
(``kendall_tau_cb``).

Each is a function of every parameter of the fit, the frailty's ``theta``
among them, bounded by :mod:`surpyval._function_bounds` over the marginal
likelihood the fit maximised, or over its cluster bootstrap's refits. They
are of the population, or of a unit of a frailty given: a fitted group's
frailty is itself predicted from the group's data, and a bound that took
it as known would be too narrow."""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from surpyval._function_bounds import (
    FROM_HAZARD,
    LOG,
    PLAIN,
    Source,
    function_bounds,
    over_refits,
)
from surpyval.utils.shapes import check_paired_rows, keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    not_a_caller,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum

from .._prediction import paired_probabilities
from .families import kendall_tau

F = TypeVar("F", bound=Callable[..., Any])

METHODS = ("wald", "lr", "bootstrap", "bca")

#: A ``theta`` this small is taken to be at its boundary 0, where the
#: Wald bounds of the curves hold it.
_AT_ZERO = 1e-8


#: The function that each bound is of, for a fitted group.
_WITHOUT_BOUND = {
    "cb": "sf(x, Z, group=group)",
    "quantile_cb": "qf(p, Z, group=group)",
    "cs_cb": "cs(x, given, Z, group=group)",
}


def refuses_group(method: F) -> F:
    """A bound method that refuses a ``group``, which the curves take, and
    says why it has none."""

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, group: Any = None, **kw: Any) -> Any:
        if group is None:
            return method(self, *args, **kw)
        one = (
            "frailty=u for a unit whose frailty is u"
            if "frailty" in inspect.signature(method).parameters
            else "marginal=False for a unit of a typical group"
        )
        raise ValueError(
            f"{type(self).__name__}.{method.__name__} takes no group: a "
            "fitted group's effect is itself predicted from the group's own "
            "data, and a bound that took it as known would be too narrow. "
            f"{_WITHOUT_BOUND[method.__name__]} gives the group's own, "
            "without a bound. For a bound, leave group out for a unit of a "
            f"group not yet seen, or use {one}."
        )

    return not_a_caller(wrapper)


def _quantiles(
    model: Any, p: npt.NDArray, Z: Any, frailty: "float | None"
) -> npt.NDArray:
    """``model.qf(p, Z, frailty=frailty)`` in closed form, by the
    baseline's own quantile function, where the frailty's Laplace transform
    has an inverse (a likelihood-ratio search asks thousands of times)."""
    target, theta = -np.log1p(-p), model.theta
    with np.errstate(all="ignore"):
        if frailty is not None:
            energy = target / frailty
        elif theta < 1e-12:
            energy = target
        elif model.family == "gamma":
            energy = np.expm1(theta * target) / theta
        elif model.family == "inverse_gaussian":
            energy = target + theta * target**2 / 2
        elif model.family == "positive_stable":
            energy = target ** (1 / (1 - theta))
        else:
            return model.qf(p, Z, frailty=frailty)
        energy = energy / model._eta(Z) * np.ones(p.shape)
        out = np.asarray(
            model.dist.qf(-np.expm1(-energy), *model.dist_params), dtype=float
        )
        far = energy > 10
        if far.any():
            out[far] = far_lives(model.dist, model.dist_params, energy[far])
    lost = np.isnan(out) & ~np.isnan(p)
    if lost.any():
        out[lost] = model.qf(
            p[lost], None if Z is None else Z[lost], None, frailty
        )
    return out


def far_lives(
    dist: Any, params: npt.NDArray, energy: npt.NDArray
) -> npt.NDArray:
    """The times at which the cumulative hazard of ``dist`` is ``energy``,
    past where its quantile function can give them (the probability of
    failing by then is 1 to rounding): by Newton's method from a time that
    it can give, on the log of the hazard and of the time (the time itself,
    for a life on the whole line); ``nan`` where it does not settle."""
    positive = dist.support[0] >= 0
    out = np.full(energy.shape, np.nan)
    # (a time too long to write, or, on a life from 0, too short)
    out[np.asarray(dist.Hf(np.finfo(float).max, *params)) < energy] = np.inf
    if positive:
        out[np.asarray(dist.Hf(5e-324, *params)) > energy] = 0.0
    left = np.isnan(out)
    if not left.any():
        return out
    energy = energy[left]
    known = -np.expm1(-np.minimum(energy, 10.0))
    t = np.asarray(dist.qf(known, *params), dtype=float)
    for _ in range(60):
        H = np.asarray(dist.Hf(t, *params), dtype=float)
        h = np.asarray(dist.hf(t, *params), dtype=float)
        step = np.log(energy / H) * H / h
        if positive:
            t = t * np.exp(np.clip(step / t, -5.0, 5.0))
        else:
            t = t + step
        if np.all(np.abs(step) < 1e-13 * np.abs(t)):
            break
    good = np.abs(np.asarray(dist.Hf(t, *params)) / energy - 1) < 1e-10
    out[left] = np.where(good, t, np.nan)
    return out


class FrailtyBoundsMixin:
    """What the bounds of the shared-frailty models have in common, and
    ``kendall_tau_cb``, from ``param_cb`` of ``theta``."""

    def _bound_kind(self: Any, name: str, method: Any) -> str:
        from .._inference import offered_without_data

        self._refuse_if_penalised()
        offered, reasons = offered_without_data(self, name, METHODS)
        return check_bound_method(self, name, method, offered, **reasons)

    def _curve_rows(self: Any, Z: Any) -> npt.NDArray:
        if self.beta.size == 0:
            return np.zeros((1, 0))
        if Z is None:
            raise ValueError(
                "This model was fit with covariates; 'Z' is required."
            )
        return self._covariate_rows(Z)

    @wald_needs_a_maximum
    def kendall_tau_cb(
        self: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on :attr:`kendall_tau`, the dependence between
        two units of a group: :meth:`param_cb` of ``theta``, carried to
        tau, which rises with it throughout. ``method="bca"`` is the BCa
        interval of the refits' own tau.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullFrailty
        >>> rng = np.random.default_rng(4)
        >>> groups = np.repeat(np.arange(30), 6)
        >>> u = rng.gamma(2.0, 0.5, 30)[groups]
        >>> x = 10 * (rng.exponential(1, 180) / u) ** 0.5
        >>> model = WeibullFrailty.fit(x, groups=groups)
        >>> round(model.kendall_tau, 3)
        0.191
        >>> model.kendall_tau_cb(method="lr").round(3)
        array([0.09 , 0.328])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._bound_kind("kendall_tau_cb", method)
        warn_past_tested(alpha_ci, method)

        def tau(theta: float) -> float:
            # (its limit as theta grows without end)
            if theta == np.inf:
                return 0.5 if self.family == "inverse_gaussian" else 1.0
            return kendall_tau(self.family, theta)

        if method != "bca":
            ends = self.param_cb(
                "theta", alpha_ci, bound, method, n_boot, random_state
            )
            return np.array([tau(float(v)) for v in np.atleast_1d(ends)])
        refits = self._cluster_bootstrap()
        fits = refits.refits(n_boot, random_state)
        fits.warn(
            advice="treat the bounds as rough, and compare them with "
            "method='lr'"
        )
        out = refits.interval(
            "bca",
            lambda fit: [tau(float(fit.theta))],
            [tau(float(self.theta))],
            alpha_ci,
            bound,
            n_boot,
            random_state,
            fits,
            names=["Kendall's tau"],
        )
        return np.asarray(out, dtype=float).reshape(-1)


class CurveBoundsMixin(FrailtyBoundsMixin):
    """``cb``, ``quantile_cb``, ``cs_cb`` and ``kendall_tau_cb`` for a
    shared-frailty model with a parametric baseline."""

    def _at_estimates(self: Any, theta: npt.NDArray) -> Any:
        """The model at the parameters ``theta`` (in the order of
        ``parameter_names``)."""
        out = copy.copy(self)
        k = self.k_dist
        out.dist_params = theta[:k]
        out.beta = theta[k:-1]
        out.theta = float(theta[-1])
        return out

    def _curve_covariance(self: Any) -> npt.NDArray:
        """The covariance the Wald bounds of the curves carry: that of the
        fit, an aliased coefficient's 0 (it is predicted with as 0), and,
        with ``theta`` at its boundary 0, that of the other parameters
        with it held there."""
        cov = np.array(self.covariance(), dtype=float)
        kept = np.setdiff1d(
            np.arange(cov.shape[0]), self.k_dist + self.aliased
        )
        if self.theta <= _AT_ZERO:
            others = kept[:-1]
            block = np.ix_(others, others)
            whole = cov[np.ix_(kept, kept)]
            held = cov[block]
            if np.all(np.isfinite(whole)):
                held = np.linalg.inv(np.linalg.inv(whole)[:-1, :-1])
            out = np.zeros_like(cov)
            out[block] = held
            return out
        out = np.zeros_like(cov)
        block = np.ix_(kept, kept)
        out[block] = cov[block]
        return out

    def _bound_source(self: Any) -> Source:
        return Source(
            params=np.nan_to_num(self._param_vector(), nan=0.0),
            covariance=self._curve_covariance,
            region=self._lr_region,
            resampled=over_refits(
                self._cluster_bootstrap,
                lambda fit: np.nan_to_num(fit._param_vector(), nan=0.0),
            ),
        )

    @refuses_group
    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        frailty: "float | None" = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the curves :meth:`sf`, :meth:`ff`,
        :meth:`Hf`, :meth:`hf` and :meth:`df`: of the population (marginal,
        the default), or of a unit whose ``frailty`` is given.

        They carry the uncertainty of every parameter: the baseline's, the
        coefficients' and the frailty's ``theta``. ``sf``, ``ff`` and
        ``Hf`` are bounded together, on the log of the cumulative hazard,
        so they agree and stay in range; ``hf`` and ``df`` on their logs.

        - ``method="wald"`` (the default): the delta method from
          :meth:`covariance`. Where ``theta`` is estimated at its boundary
          0, where it has no variance, it is taken as 0.
        - ``"lr"``: the likelihood-ratio bound: the extremes of the curve
          over the parameters whose deviance is below the chi-squared
          critical value (Meeker and Escobar 1998, section 8.3).
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of the cluster bootstrap (whole groups drawn with replacement),
          as for :meth:`param_cb`.

        A bound for a fitted group (``sf(x, Z, group=...)``) is not
        offered: the group's frailty is predicted from its own data, and
        taken as known would give too narrow a bound. The credible
        interval of ``fit_bayes``, ``cri(x, Z)``, carries the population's.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or pandas.DataFrame, optional
            The covariates: one row for every time, or a row per time.
        on : {'sf', 'ff', 'Hf', 'hf', 'df'}, optional
            The curve to bound (``'R'`` and ``'F'`` are aliases of
            ``'sf'`` and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            The seed of the bootstrap.
        frailty : float, optional
            A frailty to condition on; marginal if left out.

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
        >>> model.sf([5, 10], [1]).round(3)
        array([0.721, 0.341])
        >>> model.cb([5, 10], [1]).round(3)
        array([[0.634, 0.791],
               [0.245, 0.44 ]])
        >>> model.cb([5, 10], [1], method="lr").round(3)
        array([[0.636, 0.793],
               [0.249, 0.446]])
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, ("sf", "R", "ff", "F", "Hf", "hf", "df"))
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, BOUNDS)
        method = self._bound_kind("cb", method)
        warn_past_tested(alpha_ci, method)
        t = np.asarray(x, dtype=float).reshape(-1)
        rows = self._curve_rows(Z)
        check_paired_rows(t.size, rows.shape[0], grid=False)
        size = max(t.size, rows.shape[0]) if t.size else 0
        t = np.broadcast_to(t, (size,)) if size else t
        curve = "Hf" if on in FROM_HAZARD else on
        self._resolve_frailty(None, frailty)

        def value(theta: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
            model = self._at_estimates(theta)
            Z_at = rows if rows.shape[0] == 1 else rows[at]
            Z_at = Z_at if rows.shape[1] else None
            out = getattr(model, curve)(t[at], Z_at, frailty=frailty)
            return np.asarray(out, dtype=float) * np.ones(at.size)

        return function_bounds(
            self._bound_source(),
            value,
            size,
            FROM_HAZARD.get(on, LOG),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            names=[f"time {v:g}" for v in t],
        )

    @refuses_group
    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        frailty: "float | None" = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantile :meth:`qf` at each probability
        ``p``: of the population, or of a unit whose ``frailty`` is given.
        ``Z`` is paired with ``p`` as :meth:`qf` pairs it, and the rest is
        as for :meth:`cb`; the bound is on the log of the time (on the
        time, for a baseline on the whole line).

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
        >>> model.quantile_cb(0.1, [[0], [1]]).round(2)
        array([[2.66, 4.23],
               [2.19, 3.42]])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._bound_kind("quantile_cb", method)
        warn_past_tested(alpha_ci, method)
        self._resolve_frailty(None, frailty)
        u, rows, _ = paired_probabilities(p, self._curve_rows(Z))
        # (0 and 1 are the ends of the support, which are not bounded)
        u = np.where((u > 0) & (u < 1), u, np.nan)

        def value(theta: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
            model = self._at_estimates(theta)
            Z_at = rows[at] if rows.shape[1] else None
            return _quantiles(model, u[at], Z_at, frailty)

        return function_bounds(
            self._bound_source(),
            value,
            u.size,
            LOG if self.dist.support[0] >= 0 else PLAIN,
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            names=[f"p = {v:g}" for v in u],
        )

    @refuses_group
    @keeps_query_shape
    @wald_needs_a_maximum
    def cs_cb(
        self: Any,
        x: npt.ArrayLike,
        given: npt.ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        on: str = "sf",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        frailty: "float | None" = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the conditional survival :meth:`cs`: the
        chance that a unit that has reached the age ``given`` survives a
        further ``x`` (``on="ff"`` for the chance that it fails first,
        ``"Hf"`` for the cumulative hazard between the two ages, on whose
        log all three are bounded). The rest is as for :meth:`cb`.
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, ("sf", "R", "ff", "F", "Hf"))
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, BOUNDS)
        method = self._bound_kind("cs_cb", method)
        warn_past_tested(alpha_ci, method)
        self._resolve_frailty(None, frailty)
        rows = self._curve_rows(Z)
        more = np.asarray(x, dtype=float).reshape(-1)
        age = np.asarray(given, dtype=float)
        more, age = np.broadcast_arrays(more, age)
        check_paired_rows(more.size, rows.shape[0], grid=False)
        size = max(more.size, rows.shape[0]) if more.size else 0
        if size:
            more = np.broadcast_to(more, (size,))
            age = np.broadcast_to(age, (size,))

        def value(theta: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
            model = self._at_estimates(theta)
            Z_at = rows if rows.shape[0] == 1 else rows[at]
            Z_at = Z_at if rows.shape[1] else None
            end = model.Hf(age[at] + more[at], Z_at, frailty=frailty)
            start = model.Hf(age[at], Z_at, frailty=frailty)
            return (np.asarray(end) - start) * np.ones(at.size)

        return function_bounds(
            self._bound_source(),
            value,
            size,
            FROM_HAZARD[on],
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            names=[f"time {v:g} from {a:g}" for v, a in zip(more, age)],
        )
