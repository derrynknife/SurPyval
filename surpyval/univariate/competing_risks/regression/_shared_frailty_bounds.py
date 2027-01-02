"""``quantile_cb`` and ``iif_cb`` of a ``CompetingRisksFrailty``: the bounds
of the time to the first failure of any cause and of the rate of a cause's
incidence, over every cause's parameters and the frailty's ``theta`` at once
(:func:`surpyval._function_bounds.function_bounds`)."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._function_bounds import (
    LOG,
    Resampled,
    Scale,
    Source,
    function_bounds,
    time_scale,
    within_one,
)
from surpyval.univariate.competing_risks.parametric._life_bounds import (
    check_call,
)
from surpyval.univariate.regression._closed_form_qf import baseline_inverse
from surpyval.univariate.regression._prediction import paired_probabilities
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import check_alpha_ci, validate_cif_event
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._life_bounds import time_between

#: A value of the model at the points ``at``, or of one of the refits of its
#: cluster bootstrap, which can lack a cause: ``value(model, missing, at)``.
Value = Callable[[Any, tuple, npt.NDArray], npt.ArrayLike]


class SharedFrailtyLifeBoundsMixin:
    """The bounds of ``CompetingRisksFrailty`` on the time to the first
    failure and on the rate of a cause's incidence."""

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
        frailty: float | None = None,
        group: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantile :meth:`qf` of the time to the
        first failure of any cause at each probability ``p`` (at ``p=0.1``
        the B10 life): the population's, or that of a unit of a given
        ``frailty``. ``Z`` is paired with ``p`` as :meth:`qf` pairs it.

        They are on the log of the time, over every cause's parameters and
        ``theta`` together. The methods are those of :meth:`cb`:
        ``"wald"`` (the default), the delta method from
        :meth:`covariance`, with a ``theta`` estimated at 0 taken as known
        to be 0; ``"lr"``, the earliest and latest quantile over the
        parameters that the data do not reject; ``"bootstrap"`` and
        ``"bca"``, over the refits of the cluster bootstrap, where one
        without a failure of a cause has the quantile of the others. With
        ``entry_selects="groups"`` and a late entry in every group, hazards
        of any size can be in the likelihood-ratio region at a high level:
        the lower bound is 0 there, with a warning.

        The bounds are ``nan`` at ``p`` of 0 and 1, the ends of the
        support. A fitted group's own quantile (``group=``) has none, as
        :meth:`cb` says.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure, between 0 and 1.
        Z : array like or DataFrame, optional
            The covariates: one row for every ``p``, or a row for each.
        alpha_ci : float, optional
            One minus the confidence level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The number of the bootstrap's refits and their seed.
        frailty : float, optional
            Bound the quantile at this frailty in place of the
            population's.
        group : None
            Refused, as above.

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
        >>> lower, upper = model.quantile_cb(0.1)
        >>> bool(lower < model.qf(0.1) < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "quantile_cb", alpha_ci, bound, method)
        self._refuse_group_bound("quantile_cb", "quantile", group)
        self._mix(None, frailty)
        u, rows, _ = paired_probabilities(within_one(p), self._rows_of(Z))
        Zt = rows if rows.shape[1] else None

        def value(model: Any, missing: tuple, at: npt.NDArray) -> Any:
            t = None
            if at.size == 1:
                t = _quantile(model, float(u[at[0]]), rows[at], frailty)
            if t is None:
                Z_at = None if Zt is None else Zt[at]
                t = model.qf(u[at], Z_at, frailty=frailty)
            return _to_rounding(model, t, u[at], rows[at], frailty)

        def typical() -> npt.NDArray:
            if not u.size:
                return np.ones(0)
            half = np.full(u.shape, 0.5)
            with np.errstate(all="ignore"), ignoring_warnings():
                return np.asarray(self.qf(half, Zt, frailty=frailty))

        def bounds(level: float, side: str) -> npt.NDArray:
            return _bounds_over_everything(
                self,
                value,
                u.size,
                time_scale(method, typical()),
                method,
                level,
                side,
                n_boot,
                random_state,
                [f"p = {v:g}" for v in u],
            )

        if frailty == 0:
            # (a unit that never fails, whatever the parameters)
            never = np.where(np.isnan(u), np.nan, np.inf)
            two = bound == "two-sided"
            return np.stack([never, never], axis=1) if two else never
        if method != "lr":
            return bounds(alpha_ci, bound)
        is_open, unsure, deviance = self._open_at(rows, alpha_ci, bound)
        if not is_open.any():
            if unsure.any():
                self._warn_unsure_region()
            return bounds(alpha_ci, bound)
        if not is_open.all():
            return _each_apart(
                is_open,
                lambda at: self.quantile_cb(
                    u[at], rows[at], alpha_ci, bound, "lr", frailty=frailty
                ),
            )
        self._warn_open_region(
            deviance, "The quantile has no lower bound above 0."
        )
        none = np.where(np.isnan(u), np.nan, 0.0)
        if bound == "lower":
            return none
        two = bound == "two-sided"
        late = bounds(alpha_ci / 2 if two else alpha_ci, "upper")
        return np.stack([none, late], axis=1) if two else late

    @keeps_query_shape
    @wald_needs_a_maximum
    def iif_cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any = None,
        event: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        frailty: float | None = None,
        group: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the instantaneous incidence
        :meth:`iif` of cause ``event`` at times ``x`` and covariates
        ``Z``: the rate at which units fail from it, the slope of the
        cumulative incidence that :meth:`cb` bounds. They are on the log
        of the rate; the methods and the other arguments are those of
        :meth:`quantile_cb`. Where the rate is 0 so are both bounds.

        With ``method="lr"``, where the region holds hazards of any size
        (:meth:`cb`), the rate has no bounds: ``nan``, with a warning; or,
        where they are those of some groups alone, a lower bound of 0.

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
        >>> lower, upper = model.iif_cb(8, event="wear")
        >>> bool(lower < model.iif(8, event="wear") < upper)
        True
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "iif_cb", alpha_ci, bound, method)
        validate_cif_event(event)
        self._cause(event)
        self._refuse_group_bound("iif_cb", "rate", group)
        self._mix(None, frailty)
        t, rows = self._pairs(np.asarray(x, dtype=float).reshape(-1), Z)
        Zt = rows if rows.shape[1] else None
        if method == "lr" and t.size:
            is_open, unsure, deviance = self._open_at(rows, alpha_ci, bound)
            alike = deviance == self._limit_deviance()
            if is_open.all() and alike:
                self._warn_open_region(
                    deviance, "The bounds on the rate are nan."
                )
                shape = (t.size, 2)[: 1 + (bound == "two-sided")]
                return np.full(shape, np.nan)
            if is_open.any() and not is_open.all():
                return _each_apart(
                    is_open,
                    lambda at: self.iif_cb(
                        t[at],
                        rows[at],
                        event,
                        alpha_ci,
                        bound,
                        "lr",
                        frailty=frailty,
                    ),
                )
            if unsure.any():
                self._warn_unsure_region()

        def value(model: Any, missing: tuple, at: npt.NDArray) -> Any:
            if event in missing:
                return 0.0
            return model.iif(
                t[at], None if Zt is None else Zt[at], event, frailty=frailty
            )

        def bounds(level: float, side: str) -> npt.NDArray:
            return _bounds_over_everything(
                self,
                value,
                t.size,
                LOG,
                method,
                level,
                side,
                n_boot,
                random_state,
                [f"time {v:g}" for v in t],
            )

        if not (method == "lr" and t.size and is_open.any()):
            return bounds(alpha_ci, bound)
        # (of some of the groups alone, all these points: units with so large
        # a hazard have failed long before)
        self._warn_open_region(
            deviance, "The rate has no lower bound above 0."
        )
        none = np.where(np.isnan(t), np.nan, 0.0)
        if bound == "lower":
            return none
        two = bound == "two-sided"
        high = bounds(alpha_ci / 2 if two else alpha_ci, "upper")
        return np.stack([none, high], axis=1) if two else high

    def _refuse_group_bound(
        self: Any, name: str, what: str, group: Any
    ) -> None:
        if group is None:
            return
        raise ValueError(
            f"{name} has no bound for a fitted group (group=): the group's "
            "frailty is itself estimated, from its own few units, and a "
            "bound that took it as known would be too narrow. Leave group "
            f"out for the population's {what}, or give frailty= to bound the "
            f"{what} at a value of the frailty."
        )

    def _warn_open_region(self: Any, deviance: float, so: str) -> None:
        """Say that the likelihood-ratio region holds hazards of any size,
        whose ``deviance`` that is, or is not shown to have an end, and
        ``so`` what the bounds are."""
        lik, some = self._data("Likelihood-ratio"), True
        if deviance == self._limit_deviance():
            some = False
        which = " in those groups" if some else ""
        if lik.scaled or (not some and self._limit_is_its_own()):
            how = (
                "has no end",
                f"the data do not rule out hazards of any size{which} (their "
                f"deviance tends to {deviance:.3f})",
            )
        else:
            how = (
                "is not shown to have an end",
                "the data are not shown to rule out hazards of any "
                f"size{which} (the deviance of multiples of these baselines' "
                f"hazards, a larger family, tends to {deviance:.3f})",
            )
        warnings.warn(
            f"The likelihood-ratio region at this level {how[0]}: "
            f"every group{' of some covariates' if some else ''} has a row "
            "with delayed entry, and with entry_selects='groups' "
            f"{how[1]}. "
            f"{so} Use a lower level, or method='bootstrap'.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def _warn_unsure_region(self: Any) -> None:
        """Say that the region may have no end at some of the covariates."""
        warnings.warn(
            "The likelihood-ratio region at this level is not shown to have "
            "an end at all these covariates: with entry_selects='groups' the "
            "hazards of some groups alone can grow without bound, by "
            "covariates that are the same for all of a group, in more ways "
            "than were looked at. The bounds are those that a search finds, "
            "and can be too narrow. Compare method='bootstrap'.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


def _each_apart(
    is_open: npt.NDArray, bounds: Callable[[npt.NDArray], npt.NDArray]
) -> npt.NDArray:
    """The ``bounds`` of the points where the region is open, and of the
    others, each asked for by themselves."""
    parts = [np.flatnonzero(is_open), np.flatnonzero(~is_open)]
    found = np.concatenate([bounds(at) for at in parts])
    return found[np.argsort(np.concatenate(parts))]


def _quantile(
    model: Any, p: float, row: npt.NDArray, frailty: float | None
) -> float | None:
    """``model.qf(p, row)`` for one probability and one covariate row, as a
    likelihood-ratio search asks for by the thousand: between the time the
    first cause alone would take and the one it would if each cause had an
    equal share."""
    curves, mix = model._curves, model._mix(None, frailty)
    log_eta = curves.log_eta(row)[:, 0]
    want = float(mix.log_target(-np.log1p(-p)))
    inverses: list[Any] = [baseline_inverse(dist) for dist in curves.dists]
    own = [
        float(inverse(want - least - eta, *base))
        for least in (np.log(len(log_eta)), 0.0)
        for inverse, eta, base in zip(inverses, log_eta, curves.base)
    ]
    k = len(log_eta)
    if k == 1:
        return own[0]
    return time_between(
        lambda t: curves.all_causes(t, log_eta),
        min(own[:k]),
        min(own[k:]),
        float(np.exp(want)),
    )


def _to_rounding(
    model: Any,
    t: Any,
    p: npt.NDArray,
    rows: npt.NDArray,
    frailty: float | None,
) -> npt.NDArray:
    """The quantiles ``t`` at ``p``, right to a search's tolerance, by a step
    of Newton's method on the logs of the hazard and of the time: the delta
    method differences them, over steps that would magnify what is left."""
    curves, mix = model._curves, model._mix(None, frailty)
    t = np.reshape(np.asarray(t, dtype=float), p.shape)
    log_eta = curves.log_eta(rows)
    s = curves.all_causes(t, log_eta)
    rate = np.zeros(t.shape)
    for k in range(len(log_eta)):
        rate = rate + curves.hazard(k, t, log_eta[k])
    step = (np.log(s) - mix.log_target(-np.log1p(-p))) * s / (t * rate)
    return np.where(np.abs(step) < 1e-8, t * np.exp(-step), t)


def _bounds_over_everything(
    model: Any,
    value: Value,
    size: int,
    scale: Scale,
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    names: list[str],
) -> npt.NDArray:
    """The ``method`` bounds of ``size`` values of ``model`` over every
    parameter of the fit."""

    def read(what: Any, at: npt.NDArray) -> npt.NDArray:
        # (the parameters, or a refit)
        with np.errstate(all="ignore"), ignoring_warnings():
            if isinstance(what, np.ndarray):
                fit = copy.copy(model)
                fit._set_params(what)
                out = value(fit, (), at)
            else:
                out = value(what.model, what.missing, at)
            return np.broadcast_to(np.asarray(out, dtype=float), at.shape)

    def resampled(
        of: Callable[[Any], npt.NDArray],
        estimate: npt.NDArray,
        asked: Resampled,
    ) -> npt.NDArray:
        return model._bootstrap_interval(
            asked.method,
            of,
            estimate,
            asked.alpha_ci,
            asked.bound,
            asked.n_boot,
            asked.random_state,
            points=asked.names,
        )

    # (refused, where they are, whatever is asked for)
    if method == "wald":
        model.covariance()
    elif method == "lr":
        model._lr_region()
    else:
        model._cluster_bootstrap().check(n_boot, random_state)
    return function_bounds(
        Source(
            np.nan_to_num(model.params),
            lambda: _spread(model),
            model._lr_region,
            resampled,
        ),
        read,
        size,
        scale,
        method,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        names=names,
    )


def _spread(model: Any) -> npt.NDArray:
    """The covariance of the fit, 0 for an aliased coefficient, and for a
    ``theta`` estimated at 0, the edge of its space, where it has none."""
    covariance = np.array(model.covariance(), dtype=float)
    held = np.isnan(model.params)
    held[-1] = model.theta == 0
    covariance[held] = 0.0
    covariance[:, held] = 0.0
    return covariance
