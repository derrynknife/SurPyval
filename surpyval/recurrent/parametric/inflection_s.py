import warnings
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

import surpyval.utils.boxed_numpy as np
from surpyval.recurrent.parametric.counting_process import Boxable
from surpyval.utils.event_history_data import (
    EventHistoryData,
    refuses_unmodelled_data,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.warnings import (
    caller_stacklevel,
    collecting_warnings,
    ignoring_warnings,
)

from ._no_best_fit import (
    LIMIT_MARGIN,
    counted_rows,
    gathered,
    log_linear_edge,
)
from .software_growth import CURVE_MARGIN, GrowthNHPPFitter, half_time


def _hyperbola(s: dict) -> float:
    """The greatest log-likelihood, on the data split ``s``, of the curve ``c
    x / (k + x)`` that the model tends to as ``b`` falls to 0 and ``psi`` to
    -1, ``k`` being the limit of ``(1 + psi) / b``."""
    start, end, n = counted_rows(s)
    exact = onp.asarray(s["x_o"], dtype=float)
    seen, total = n > 0, float(n.sum()) + exact.size
    fixed = total * onp.log(total) - total - float(onp.sum(gammaln(n + 1)))

    def neg_ll(log_k: Any) -> Any:
        k = onp.exp(onp.asarray(log_k, dtype=float))[..., None]
        share = k * (end - start) / ((k + start) * (k + end))
        value = fixed - total * onp.log(share.sum(axis=-1))
        value = value + onp.log(share[..., seen]) @ n[seen]
        return -value - onp.sum(onp.log(k / (k + exact) ** 2), axis=-1)

    # (There can be more than one peak. Beyond these the curve is a line, or
    # is level from the start)
    grid = onp.log(end.max()) + onp.linspace(-12.0, 14.0, 261)
    at = int(onp.argmin(neg_ll(grid)))
    ends = grid[max(at - 1, 0)], grid[min(at + 1, grid.size - 1)]
    best = minimize_scalar(
        neg_ll, bounds=ends, method="bounded", options={"xatol": 1e-10}
    )
    return -float(min(best.fun, neg_ll(grid[at])))


def _warn_at_a_limit(model: Any, data: EventHistoryData) -> None:
    """Warn of a least-squares fit that is no closer to the MCF than the curve
    ``c t / (k + t)``, which the model only tends to."""
    from ._inflection_cover import closest_hyperbola

    q, r, d = data.to_xrd()
    mcf = onp.cumsum(d / r)
    limit = closest_hyperbola(model.dist, q, mcf)
    if limit is None:
        return
    error = float(onp.sum((model.cif(q) - mcf) ** 2))
    if error < limit - CURVE_MARGIN * float(onp.sum(mcf**2)):
        return
    warnings.warn(
        "The Inflection S-shaped model has no closest curve to these data "
        "that the search could find: its squared error "
        f"({error:.6g}) is no less than that of the curve c t / (k + t), "
        "which the model tends to as b falls to 0 and psi to -1 "
        f"({limit:.6g}). The reported a, b and psi are only where the search "
        "stopped, and the curve is that one to within rounding. Fit "
        "GoelOkumoto or MusaOkumoto, which have fewer parameters.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


@singleton_fitter
class InflectionS(GrowthNHPPFitter):
    """
    Ohba's inflection S-shaped software reliability growth model, a
    non-homogeneous Poisson process with

    .. math::
        \\Lambda(t) = a\\, \\frac{1 - e^{-b t}}{1 + \\psi e^{-b t}},
        \\qquad
        \\lambda(t) = \\frac{a b (1 + \\psi)\\, e^{-b t}}
        {\\left(1 + \\psi e^{-b t}\\right)^{2}}.

    ``a`` is the expected number of faults that would be found in all,
    ``b`` a rate per unit of testing time and ``psi`` the inflection
    parameter: Ohba's ``(1 - r) / r``, where ``r`` is the share of the
    faults that can be found from the start (the rest are found only
    once others have been removed). With ``psi = 0`` it is
    ``GoelOkumoto``; with ``psi > 1`` the intensity rises to a peak at
    ``t = log(psi) / b`` before it falls, so the count is S-shaped.
    ``psi`` may be as low as -1 (below 0 the intensity falls faster at
    first than Goel-Okumoto's), so that a Goel-Okumoto shape is inside
    the model's range and not on its edge. ``InflectionS`` is an instance
    of this class; ``fit`` and ``from_params`` return a
    ``ParametricRecurrenceModel``.

    Three parameters need more data than two: with few failures ``psi``
    is poorly determined (see its standard error), and ``GoelOkumoto`` or
    ``YamadaDelayedS`` may do as well (compare ``aic()``). Data that show
    no growth are fitted no better than by a constant or an exponentially
    rising rate, the model's limits, and the fit is refused, saying so.
    ``inv_cif`` is ``inf`` for a count of ``a`` or more.

    References
    ----------
    Ohba, M. (1984), "Inflection S-shaped software reliability growth
    model", in Stochastic Models in Reliability Theory (eds S. Osaki and
    Y. Hatoyama), Springer, 144-162.

    Examples
    --------
    >>> from surpyval.recurrent import InflectionS
    >>> model = InflectionS.from_params([100, 0.1, 4.0])
    >>> model.cif([5, 10, 50]).round(3)
    array([11.48 , 25.593, 96.719])
    >>> model.iif([5, 10, 50]).round(3)
    array([2.584, 3.011, 0.319])
    >>> model.inv_cif([11.48, 25.593]).round(1)
    array([ 5., 10.])
    """

    #: Its limits are a constant rate (a growing without bound as b falls)
    #: and an exponentially rising one (a and psi growing together), so
    #: there is no one mean time to compare the failures' with: the fit
    #: is compared with both limits' instead.
    _limit_power = None
    _limit_name = "a constant or an exponentially rising rate"
    _edge = "a grows without bound"

    def __init__(self) -> None:
        self.name = "Inflection S-shaped"
        self.parameter_names = ["a", "b", "psi"]
        self.has_scale = True
        self.bounds = ((0, None), (0, None), (-1, None))
        self.support = (0.0, np.inf)

    @staticmethod
    def _slowed(x: Boxable, b: Boxable, psi: Boxable) -> Boxable:
        """``1 + psi exp(-b x)``. With ``psi`` near -1 and ``b x`` near 0,
        where the curve tends to ``x / (k + x)``, that is a difference of
        two near numbers: below 0 it is taken as ``(1 + psi) + psi
        expm1(-b x)``, a sum of two positive ones."""
        return np.where(
            psi < 0,
            (1.0 + psi) + psi * np.expm1(-b * x),
            1.0 + psi * np.exp(-b * x),
        )

    def _near_limits(
        self, params: npt.NDArray, start: float, end: float
    ) -> list[tuple[str, npt.NDArray]]:
        b, psi = float(params[1]), float(params[2])
        level, rising = [1.0, 1e-9 / end, max(psi, 0.0)], [1.0, b, 0.0]
        rising[2] = 1e9 * np.exp(min(b * end, 600.0))
        return [
            (self._limit_name, self._level_with(params, np.array(near), end))
            for near in (level, rising)
        ]

    def cif(self, x: Boxable, *params: Boxable) -> Boxable:
        a, b, psi = params
        return -a * np.expm1(-b * x) / self._slowed(x, b, psi)

    def iif(self, x: Boxable, *params: Boxable) -> Boxable:
        a, b, psi = params
        decay = np.exp(-b * x)
        slowed = self._slowed(x, b, psi)
        # (in this order: a psi of 1e154 has no square)
        return a * b * decay / slowed * ((1.0 + psi) / slowed)

    def log_iif(self, x: Boxable, *params: Boxable) -> Boxable:
        a, b, psi = params
        return (
            np.log(a)
            + np.log(b)
            + np.log1p(psi)
            - b * x
            - 2.0
            * np.where(
                psi < 0,
                np.log((1.0 + psi) + psi * np.expm1(-b * x)),
                np.log1p(psi * np.exp(-b * x)),
            )
        )

    def inv_cif(self, N: Boxable, *params: Boxable) -> Boxable:
        a, b, psi = params
        share = np.asarray(N, dtype=float) / a
        reached = share < 1.0
        y = np.where(reached, share, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (np.log1p(psi * y) - np.log1p(-y)) / b
        return np.where(reached, t, np.inf)

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: EventHistoryData,
        how: str = "MLE",
        init: Any = None,
        frailty: str | None = None,
        cluster: Any = None,
        nested: bool = False,
    ) -> Any:
        """The fit, or where a curve elsewhere is more likely
        (``_inflection_region.most_likely``) the fit from there. With
        ``b`` next to 0 the likelihood is nearly level, and the search
        stopped there, at "a verified maximum", up to 0.28 of
        log-likelihood below another peak."""
        fit = super()._fit_from_recurrent_data
        if frailty is not None or cluster is not None or nested:
            return fit(data, how, init, frailty, cluster, nested)
        if how != "MLE":
            model = fit(data, how, init)
            _warn_at_a_limit(model, data)
            return model
        from ._inflection_region import most_likely

        def log_likelihood(model: Any) -> float:
            return -float(model._neg_ll(onp.asarray(model.params)))

        found = most_likely(data)
        try:
            with collecting_warnings() as said:
                model = fit(data, how, init)
        except NoFiniteMaximumError:
            # (the search can run to a limit past a peak that is higher)
            limit = max(self._limit_log_likelihoods(data))
            if found is None or not found[0] > limit + LIMIT_MARGIN:
                raise
            return fit(data, how, found[1])
        if found is not None and found[0] > log_likelihood(model) + 1e-6:
            with collecting_warnings() as again:
                try:
                    other = fit(data, how, found[1])
                except ValueError:
                    # (a limit is as likely: said of the fit in hand)
                    other = model
            if log_likelihood(other) > log_likelihood(model) + 1e-6:
                model, said = other, again
        for w in said:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        return model

    def _limits_to_beat(self, s: dict) -> list[float]:
        # (The curve can do it all at once at any time)
        if self._has_selection(s):
            return []
        return [float(np.max(gathered(s))), _hyperbola(s)]

    def _limit_log_likelihoods(self, data: Any) -> list[float]:
        from .cox_lewis import CoxLewis
        from .software_growth import _power_law_limit

        s = data.split_for_nhpp_likelihood()
        limits = [_power_law_limit(s, 1)]
        edge = log_linear_edge(s)
        if edge is not None:
            # Every failure at the end, or counted in the last interval: the
            # rising rate has no best, and as it steepens its likelihood
            # passes that of any curve here. (Early ones: a falling rate.)
            return limits + [np.inf] * (edge in ("end", "last"))
        with ignoring_warnings():
            rising = CoxLewis._fit_from_recurrent_data(data)  # type: ignore
        if rising.params[1] > 0:
            limits.append(-float(rising._neg_ll(rising.params)))
        return limits

    def _default_start(
        self, data: Any, x_unique: npt.NDArray, mcf_hat: npt.NDArray
    ) -> npt.NDArray:
        # From psi = 1, where the share found is tanh(b t / 2): two thirds
        # of the faults found by the end (a is the last MCF value scaled
        # up by 1.5), and a third at the MCF's half-time.
        total, t_half = half_time(x_unique, mcf_hat)
        return np.array([1.5 * total, np.log(2.0) / t_half, 1.0])
