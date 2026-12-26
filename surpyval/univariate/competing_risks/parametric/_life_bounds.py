"""Confidence bounds on the time to the first failure of any cause, its
quantiles and its mean, and on the rate of a cause's incidence, of a
parametric competing-risks model
(:class:`~surpyval.univariate.competing_risks.ParametricCompetingRisks`) and
of its regression.

Each is a function of every cause's parameters at once, bounded over them
all together (:func:`surpyval._function_bounds.function_bounds`): from their
covariance, from the likelihood of the whole model
(:mod:`._bounds`), or from its case-bootstrap refits. A cause with no
failure in a resample is at its limit there, a hazard of 0, and a resample
with no failure at all has an infinite life.
"""

from __future__ import annotations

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
    life_scale,
    mean_life,
    past_a_mean,
    past_the_ends,
    within_one,
)
from surpyval.univariate.competing_risks.parametric import _bounds
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings

METHODS = ("wald", "lr", "bootstrap", "bca")

#: A value of a model with every cause at its limit in ``Refit.missing``,
#: at the points ``at``.
Value = Callable[[_bounds.Refit, npt.NDArray], npt.ArrayLike]


def check_call(
    model: Any, name: str, alpha_ci: float, bound: str, method: Any
) -> str:
    """The checks each of the methods makes first, and its ``method``."""
    check_alpha_ci(alpha_ci)
    check_option("bound", bound, BOUNDS)
    method = check_bound_method(model, name, method, METHODS)
    warn_past_tested(alpha_ci, method, depth=1)
    return method


def bounds_over_causes(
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
    past: Value | None = None,
) -> npt.NDArray:
    """The ``method`` bounds of ``size`` values of ``model``,
    ``value(fit, at)``, over every cause's parameters; ``past``, in the same
    form, is that of
    :func:`~surpyval._function_bounds.function_bounds`."""
    if method in ("bootstrap", "bca"):
        _bounds.check_rows(model, method)

    def read(value: Value) -> Callable[[Any, npt.NDArray], npt.NDArray]:
        def of(what: Any, at: npt.NDArray) -> npt.NDArray:
            # (the parameters, or a refit)
            with np.errstate(all="ignore"), ignoring_warnings():
                fit = what
                if not isinstance(fit, _bounds.Refit):
                    fit = _bounds.Refit(model.with_params(what), (), "")
                return np.broadcast_to(
                    np.asarray(value(fit, at), dtype=float), at.shape
                )

        return of

    def resampled(
        of: Callable[[Any], npt.NDArray],
        estimate: npt.NDArray,
        asked: Resampled,
    ) -> npt.ArrayLike:
        from surpyval._bootstrap import percentile_interval

        found = _bounds.refits(model, asked.n_boot, asked.random_state)
        alternative = _alternative(model)
        found.warn(
            advice="treat the bounds as rough"
            + ("" if alternative is None else f", or use {alternative}")
        )
        draws = np.array([of(fit) for fit in found.fits], dtype=float)
        draws = draws.reshape(-1, estimate.size)
        if asked.method == "bca":
            return _bounds.bca(
                model,
                draws,
                estimate,
                of,
                asked.alpha_ci,
                asked.bound,
                alternative,
            )
        return percentile_interval(
            draws,
            asked.alpha_ci,
            asked.bound,
            estimate,
            names=asked.names,
            alternative=alternative,
        )

    return function_bounds(
        Source(
            model._estimates(),
            lambda: _spread(model),
            model._lr_region,
            resampled,
        ),
        read(value),
        size,
        scale,
        method,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        names=names,
        past=None if past is None else read(past),
    )


def _spread(model: Any) -> npt.NDArray:
    """The covariance of every cause's parameters, 0 for one that is not
    estimated (an aliased coefficient, which is ``nan``)."""
    covariance = np.array(model.covariance(), dtype=float)
    held = np.isnan(np.asarray(model._estimates(), dtype=float))
    covariance[held] = 0.0
    covariance[:, held] = 0.0
    return covariance


def _alternative(model: Any) -> str | None:
    """The bounds of ``model`` that need no refits, for a warning."""
    from surpyval._bootstrap import offered_alternative

    def check(method: str) -> None:
        if method == "lr":
            model._lr_region()
        else:
            model.covariance()

    with ignoring_warnings():
        return offered_alternative(check)


class LifeBoundsMixin:
    """``quantile_cb``, ``mean_cb`` and ``iif_cb`` of a
    ``ParametricCompetingRisks``."""

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        event: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantile :meth:`qf` at each probability
        ``p``: of the time to the first failure of any cause (the B10 life
        of the unit is at ``p=0.1``), or, given an ``event``, of that
        cause's net life, with the other causes removed.

        - ``method="wald"`` (the default): the delta method on the log of
          the time, from :meth:`covariance`.
        - ``"lr"``: the likelihood-ratio bound, the earliest and latest
          quantile over every cause's parameters that the data do not
          reject (Meeker and Escobar 1998, section 8.3).
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of the quantiles of the case-bootstrap refits, as for
          :meth:`cb`. A resample with no failure of a cause has none from
          it, and its quantile is that of the other causes.

        With a cause on the whole line (a ``Normal``) the bounds are on the
        time itself. A quantile that is infinite at the estimates (every
        cause has a limited failing share) has no Wald bound: ``nan``,
        with a warning. A cause with an offset ``gamma`` holds it at its
        estimate, as :meth:`cb` does. The bounds are ``nan`` at ``p`` of 0
        and 1, the ends of the support.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure, between 0 and 1.
        event : optional
            The cause whose net life to bound; all causes by default.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The number of the bootstrap's refits and their seed.

        Returns
        -------
        numpy array
            The bounds, in the shape of ``p``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', 'b'] * 2
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Weibull)
        >>> model.quantile_cb([0.1, 0.5]).round(2)
        array([[ 1.53,  5.97],
               [ 6.18, 11.6 ]])
        >>> model.quantile_cb(0.1, bound="lower", method="lr").round(2)
        np.float64(1.35)
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "quantile_cb", alpha_ci, bound, method)
        if event is not None:
            self._check_event(event)
            if self._joint is None:
                # (its own model's: the likelihood factorises)
                return self._net_quantile_cb(
                    p, event, alpha_ci, bound, method, n_boot, random_state
                )
        u = within_one(p)
        counted = [
            getattr(getattr(m, "dist", None), "_on_counts", False)
            for m in self.models.values()
        ]
        if method == "wald":
            _warn_offsets(self, "quantile_cb")
            if event is None and any(counted):
                return _inverted_ff(
                    self, np.asarray(u, dtype=float), alpha_ci, bound
                )

        def value(fit: _bounds.Refit, at: npt.NDArray) -> npt.ArrayLike:
            if fit.model is None or event in fit.missing:
                return np.inf
            return fit.model.qf(u[at], event)

        def past(fit: _bounds.Refit, at: npt.NDArray) -> npt.ArrayLike:
            if fit.model is None or event in fit.missing:
                return 1.0
            energy = -np.log1p(-u[at])
            return past_the_ends(
                energy, *fit.model.Hf(np.array([0.0, np.inf]), event)
            )

        start = float(self.qf(0.0, event))
        out = bounds_over_causes(
            self,
            value,
            u.size,
            life_scale(method, start, float(self.qf(0.5, event))),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            [f"p = {v:g}" for v in u],
            past,
        )
        if any(counted):
            # (a count, not a rounding beside it)
            near = np.round(out)
            with np.errstate(invalid="ignore"):
                out = np.where(
                    np.abs(out - near) <= 1e-9 * (1 + near), near, out
                )
        return out

    def _net_quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        event: Any,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``quantile_cb`` of the cause's own model, as :meth:`cb` asks it
        for a net function."""
        from surpyval._bootstrap import taking
        from surpyval._likelihood_ratio.check import bound_as_asked

        try:
            with (
                bound_as_asked(instead="Use method='bootstrap'"),
                taking(METHODS),
            ):
                return np.asarray(
                    self.models[event].quantile_cb(
                        p,
                        alpha_ci=alpha_ci,
                        bound=bound,
                        method=method,
                        n_boot=n_boot,
                        random_state=random_state,
                    ),
                    dtype=float,
                )
        except ValueError as err:
            raise ValueError(f"cause {event!r}: {err}") from err

    @wald_needs_a_maximum
    def mean_cb(
        self: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on the :meth:`mean` time to the first failure of
        any cause (the unit's MTTF); a net mean's, with the other causes
        removed, are ``model.models[event].mean_cb()``. The methods and the
        other arguments are those of :meth:`quantile_cb`.

        Where every cause has a limited failing share the mean is infinite,
        and so are its bounds. A mean that is infinite because the survival
        falls no faster than ``1 / t`` can be finite over part of the
        parameters: ``"lr"`` and the bootstraps then give the lower bound,
        and the Wald bounds are ``nan``, with a warning.

        Returns
        -------
        numpy array or float
            ``[lower, upper]``, or the one bound asked for.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', 'b'] * 2
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Weibull)
        >>> round(model.mean(), 2)
        9.08
        >>> model.mean_cb().round(2)
        array([ 6.86, 12.03])
        >>> model.mean_cb(method="lr").round(2)
        array([ 6.76, 12.52])
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "mean_cb", alpha_ci, bound, method)
        if self._ff_ceiling() < 1:
            # (some units never fail, whatever the parameters)
            both = np.array([np.inf, np.inf])
            return both if bound == "two-sided" else both[0]
        if method == "wald":
            _warn_offsets(self, "mean_cb")

        def value(fit: _bounds.Refit, at: npt.NDArray) -> npt.ArrayLike:
            return np.inf if fit.model is None else _mean(fit.model)

        def past(fit: _bounds.Refit, at: npt.NDArray) -> npt.ArrayLike:
            return 1.0 if fit.model is None else past_a_mean(fit.model.Hf)

        out = bounds_over_causes(
            self,
            value,
            1,
            life_scale(
                method, float(self._support_end(0.0)), float(self.qf(0.5))
            ),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            ["the mean"],
            past,
        )
        return out[0]

    @keeps_query_shape
    @wald_needs_a_maximum
    def iif_cb(
        self: Any,
        x: npt.ArrayLike,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the instantaneous incidence :meth:`iif` of
        cause ``event`` at the times ``x``: the rate at which units of the
        whole population fail from it, the slope of the cumulative
        incidence that :meth:`cb` bounds. They are on the log of the rate,
        pointwise; the methods and the other arguments are those of
        :meth:`quantile_cb`. Where the rate is 0 (at a time before any
        failure can come), so are both bounds.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.competing_risks import (
        ...     ParametricCompetingRisks,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        >>> e = ['a', 'b', 'a', None, 'a', 'b', 'a', 'b'] * 2
        >>> model = ParametricCompetingRisks.fit(x, e, dist=Weibull)
        >>> model.iif([5, 10], "a").round(4)
        array([0.0456, 0.0358])
        >>> model.iif_cb([5, 10], "a").round(4)
        array([[0.0254, 0.0818],
               [0.0178, 0.072 ]])
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "iif_cb", alpha_ci, bound, method)
        self._check_event(event)
        t = np.asarray(x, dtype=float).reshape(-1)
        if method == "wald":
            _warn_offsets(self, "iif_cb")

        def value(fit: _bounds.Refit, at: npt.NDArray) -> npt.ArrayLike:
            if event in fit.missing:
                return 0.0
            return fit.model.iif(t[at], event)

        return bounds_over_causes(
            self,
            value,
            t.size,
            LOG,
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            [f"time {v:g}" for v in t],
        )


def _inverted_ff(
    model: Any, p: npt.NDArray, alpha_ci: float, bound: str
) -> npt.NDArray:
    """Wald bounds on the quantiles of a model with causes on counts, as
    those of a distribution on counts: the quantile is a step function of
    the parameters, with no gradient to take, so the bounds on ``ff`` are
    inverted. The lower bound of the quantile is the first time at which
    the upper bound of ``ff`` reaches ``p``, and the upper one the first at
    which its lower bound does."""
    ends = ("lower", "upper") if bound == "two-sided" else (bound,)
    other = {"lower": "upper", "upper": "lower"}
    z_alpha = alpha_ci / 2 if bound == "two-sided" else alpha_ci
    start = min(float(model._support_end(0.0)), 0.0)

    def first(q: float, side: str) -> float:
        def reached(t: float) -> bool:
            value = model.cb(t, on="ff", alpha_ci=z_alpha, bound=side)
            return bool(np.ravel(value)[0] >= q * (1 - 1e-12))

        if not 0 < q < 1:
            return np.nan
        lo, hi = start, max(float(model.qf(q)), start + 1.0)
        if not np.isfinite(hi):
            hi = start + 1.0
        while not reached(hi):
            lo, hi = hi, start + 2 * (hi - start)
            if hi > 1e15:
                return np.inf
        if reached(lo):
            return lo
        while hi - lo > 1e-10 * max(1.0, abs(hi)):
            mid = 0.5 * (lo + hi)
            if reached(mid):
                hi = mid
            else:
                lo = mid
        near = float(np.round(hi))
        return near if abs(hi - near) <= 1e-8 * max(1.0, abs(near)) else hi

    out = np.array(
        [[first(float(q), other[side]) for side in ends] for q in np.ravel(p)]
    )
    return out if bound == "two-sided" else out[:, 0]


def _warn_offsets(model: Any, name: str) -> None:
    """Each cause's warning that its offset is held, as ``cb``'s."""
    for k in model.causes:
        warn_offset = getattr(model.models[k], "_warn_offset_wald", None)
        if callable(warn_offset):
            warn_offset(name)


def _mean(model: Any) -> float:
    """``model.mean()`` of a ``ParametricCompetingRisks``, by
    :func:`mean_life` where every cause is on the line, and by its own sum
    over the counts where one is not."""
    if model._ff_ceiling() < 1:
        return np.inf
    baselines = [getattr(m, "dist", None) for m in model.models.values()]
    if any(getattr(dist, "_on_counts", False) for dist in baselines):
        return float(model.mean())
    return mean_life(
        lambda t: np.asarray(model.sf(t), dtype=float),
        lambda t: np.asarray(model.Hf(t), dtype=float),
        float(model._support_end(0.0)),
        lambda: float(model.qf(0.5)),
    )
