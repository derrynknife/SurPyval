"""``quantile_cb``, ``mean_cb`` and ``iif_cb`` of a
``ParametricCompetingRisksRegression``: the bounds of
:mod:`surpyval.univariate.competing_risks.parametric._life_bounds` at
covariate rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._function_bounds import (
    LOG,
    life_scale,
    mean_life,
    past_a_mean,
    past_the_ends,
    within_one,
)
from surpyval.univariate.competing_risks.parametric._bounds import (
    Refit,
)
from surpyval.univariate.competing_risks.parametric._life_bounds import (
    bounds_over_causes,
    check_call,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.wald_maximum import wald_needs_a_maximum


class RegressionLifeBoundsMixin:
    """The bounds of a parametric competing-risks regression on the time to
    the first failure and on the rate of a cause's incidence."""

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantile :meth:`qf` of the time to the
        first failure of any cause at covariates ``Z`` (at ``p=0.1``, the
        B10 life of a unit there), at each probability ``p``. ``Z`` is
        paired with ``p`` as :meth:`qf` pairs it.

        - ``method="wald"`` (the default): the delta method on the log of
          the time, from :meth:`covariance`.
        - ``"lr"``: the likelihood-ratio bound, the earliest and latest
          quantile over every cause's parameters that the data do not
          reject (Meeker and Escobar 1998, section 8.3).
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of the quantiles of the case-bootstrap refits, as for
          :meth:`cb`. A resample with no failure of a cause has none from
          it, and its quantile is that of the other causes.

        With a baseline on the whole line the bounds are on the time
        itself. A quantile that is infinite at the estimates (too many
        units never fail) has no Wald bound: ``nan``, with a warning. The
        bounds are ``nan`` at ``p`` of 0 and 1, the ends of the support.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure, between 0 and 1.
        Z : array like or DataFrame
            The covariates: one row for every ``p``, or a row for each.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The number of the bootstrap's refits and their seed.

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
        >>> model.quantile_cb(0.1, [[0], [1]]).round(2)
        array([[1.4 , 2.49],
               [1.13, 1.79]])
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "quantile_cb", alpha_ci, bound, method)
        u, rows = self._pairs(within_one(p), Z)
        if method == "lr":
            energy = -np.log1p(-u)
            known = self._from_constant_rate(
                rows, lambda rate: energy / rate, alpha_ci, bound
            )
            if known is not None:
                return known

        def value(fit: Refit, at: npt.NDArray) -> npt.ArrayLike:
            if fit.model is None:
                return np.inf
            if at.size > 1:
                return fit.model.qf(u[at], rows[at])
            return _quantile(fit.model, u[at], rows[at])

        def past(fit: Refit, at: npt.NDArray) -> npt.ArrayLike:
            if fit.model is None:
                return 1.0
            ends = (
                fit.model.Hf(np.full(at.size, end), rows[at])
                for end in (0.0, np.inf)
            )
            return past_the_ends(-np.log1p(-u[at]), *ends)

        return bounds_over_causes(
            self,
            value,
            u.size,
            life_scale(method, self._first_time(), self._typical(rows)),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            [f"p = {v:g}" for v in u],
            past,
        )

    @wald_needs_a_maximum
    def mean_cb(
        self: Any,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on the :meth:`mean` time to the first failure of
        any cause at covariates ``Z`` (the MTTF of a unit there): one bound
        for each row, as :meth:`mean` gives one mean. The methods and the
        other arguments are those of :meth:`quantile_cb`.

        A mean that is infinite at the estimates has no Wald bound:
        ``nan``, with a warning. ``"lr"`` and the bootstraps give its lower
        bound where the data allow a finite one.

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
        >>> model.mean_cb([[0], [1]]).round(2)
        array([[6.55, 8.54],
               [4.55, 5.69]])
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "mean_cb", alpha_ci, bound, method)
        rows = self._rows(Z)
        single = np.ndim(Z) <= 1 and rows.shape[0] == 1
        out = None
        if method == "lr":
            out = self._from_constant_rate(
                rows, lambda rate: 1.0 / rate, alpha_ci, bound
            )
        if out is None:
            start = self._first_time()

            def value(fit: Refit, at: npt.NDArray) -> npt.ArrayLike:
                if fit.model is None:
                    return np.inf
                return [_mean(fit.model, rows[k : k + 1], start) for k in at]

            def past(fit: Refit, at: npt.NDArray) -> npt.ArrayLike:
                if fit.model is None:
                    return 1.0

                def far(k: int) -> float:
                    return past_a_mean(
                        lambda t: fit.model.Hf(t, rows[k : k + 1])
                    )

                return [far(k) for k in at]

            out = bounds_over_causes(
                self,
                value,
                rows.shape[0],
                life_scale(method, start, self._typical(rows)),
                method,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                [f"row {k}" for k in range(rows.shape[0])],
                past,
            )
        return out[0] if single else out

    @keeps_query_shape
    @wald_needs_a_maximum
    def iif_cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any,
        event: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the instantaneous incidence :meth:`iif` of
        cause ``event`` at times ``x`` and covariates ``Z``: the rate at
        which units there fail from it, the slope of the cumulative
        incidence that :meth:`cb` bounds. They are on the log of the rate,
        pointwise; the methods and the other arguments are those of
        :meth:`quantile_cb`. Where the rate is 0 (at a time before any
        failure can come), so are both bounds.

        ``method="lr"`` is not offered where every cause is an additive
        hazards model on a constant baseline (``ExponentialAH``): the
        search that is exact for its other bounds needs a function that
        only rises, or only falls, with each hazard, and this rate does
        neither.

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
        >>> model.iif_cb([5, 10], [1], "a").round(4)
        array([[0.0831, 0.112 ],
               [0.0217, 0.0405]])
        """
        check_alpha_ci(alpha_ci)
        method = check_call(self, "iif_cb", alpha_ci, bound, method)
        self._check_event(event)
        t, rows = self._pairs(x, Z)
        if method == "lr":
            constant, stuck = self._additive_causes()
            if constant is not None:
                raise ValueError(
                    f"{type(self).__name__}.iif_cb has no method='lr' where "
                    "every cause has an additive hazard on a constant "
                    "baseline: the rate of an incidence neither rises nor "
                    "falls throughout with each hazard, as the search for "
                    "these models needs. Use method='bootstrap', or cb(x, "
                    "Z, event, method='lr') for the incidence itself."
                )
            if stuck:
                return np.full(
                    (t.size, 2)[: 1 + (bound == "two-sided")], np.nan
                )

        def value(fit: Refit, at: npt.NDArray) -> npt.ArrayLike:
            if event in fit.missing:
                return 0.0
            return fit.model.iif(t[at], rows[at], event)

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

    def _first_time(self: Any) -> float:
        """The first time at which a unit can fail."""
        return min(
            float(self.models[k].distribution.support[0]) for k in self.causes
        )

    def _typical(self: Any, rows: npt.NDArray) -> npt.NDArray:
        """A life of the size of those at each of the covariate ``rows``."""
        if not rows.shape[0]:
            return np.ones(0)
        with np.errstate(all="ignore"):
            return np.asarray(self.qf(0.5, rows), dtype=float).reshape(-1)

    def _additive_causes(self: Any) -> tuple[Any, bool]:
        """``(constant, stuck)``: what :meth:`cb` takes the likelihood-ratio
        bounds of additive hazards from (:mod:`._constant_hazards`)."""
        from ._constant_hazards import constant_hazards, stuck_on_the_boundary

        constant = constant_hazards(self)
        return constant, constant is None and stuck_on_the_boundary(self)

    def _from_constant_rate(
        self: Any, rows: npt.NDArray, life: Any, alpha_ci: float, bound: str
    ) -> npt.NDArray | None:
        """The likelihood-ratio bounds of ``life(rate)``, which falls as the
        all-cause hazard ``rate`` rises, where that is constant in time at
        each of the ``rows``: from the bounds of the rate, the cumulative
        hazard at a time of 1. ``nan`` where the search over additive
        hazards is stuck, with its warning; ``None`` for other models."""
        constant, stuck = self._additive_causes()
        two = bound == "two-sided"
        if stuck:
            return np.full(
                (rows.shape[0], 2) if two else rows.shape[0], np.nan
            )
        if constant is None:
            return None
        side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        one = np.ones(rows.shape[0])
        rate = constant._bounds(one, rows, None, "Hf", alpha_ci, side)
        with np.errstate(divide="ignore"):
            if two:
                return np.stack([life(rate[:, 1]), life(rate[:, 0])], axis=1)
            return np.asarray(life(rate))


def _mean(model: Any, row: npt.NDArray, start: float) -> float:
    """``model.mean(row)`` for one covariate ``row``, by
    :func:`~surpyval._function_bounds.mean_life`.
    """
    return mean_life(
        lambda t: np.asarray(model.sf(t, row), dtype=float),
        lambda t: np.asarray(model.Hf(t, row), dtype=float),
        start,
        lambda: float(np.ravel(model.qf(0.5, row))[0]),
    )


def _quantile(model: Any, p: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
    """``model.qf(p, row)`` for one probability and one covariate ``row``, as
    a likelihood-ratio search asks for by the thousand: between the same two
    brackets from the causes' own quantiles, by :func:`time_between`."""
    models = model.models.values()
    target = -np.log1p(-p)
    share = -np.expm1(-target / len(models))
    low = min(float(np.ravel(m.qf(share, row))[0]) for m in models)
    high = min(float(np.ravel(m.qf(p, row))[0]) for m in models)
    t = time_between(
        lambda t: np.ravel(model.Hf(t, row)), low, high, float(target[0])
    )
    return np.ravel(model.qf(p, row)) if t is None else np.array([t])


def time_between(
    Hf: Any, low: float, high: float, target: float
) -> float | None:
    """The time between ``low`` and ``high`` at which the cumulative hazard
    ``Hf`` is ``target``: with the hazard asked for at many times at once,
    and the time read between them by a cubic in the log of the hazard,
    twice. ``None`` where that is not right to the rounding."""
    if not 0 < low < high < np.inf:
        return None
    want = float(np.log(target))
    steps = np.linspace(np.log(low), np.log(high), 32)
    for _ in range(2):
        log_H = np.log(Hf(np.exp(steps)))
        k = int(np.clip(np.searchsorted(log_H, want) - 2, 0, steps.size - 4))
        y, H = steps[k : k + 4], log_H[k : k + 4]
        if not (np.isfinite(H).all() and np.all(np.diff(H) > 0)):
            return None
        # (Lagrange's polynomial for the log of the time)
        found = 0.0
        for i in range(4):
            others = np.delete(H, i)
            found += y[i] * np.prod((want - others) / (H[i] - others))
        steps = found + 1e-4 * np.linspace(-1.0, 1.0, 6)
    t = float(np.exp(found))
    if abs(float(Hf(np.array([t]))[0]) / target - 1) > 1e-12:
        return None
    return t
