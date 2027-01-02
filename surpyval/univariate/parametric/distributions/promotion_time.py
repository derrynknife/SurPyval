"""The promotion-time (bounded cumulative hazard) distribution: a lifetime
whose survival levels off, ``S(t) = exp(-theta F0(t))``."""

from __future__ import annotations

from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import minimize

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
    log1mexp,
)
from surpyval.utils.no_maximum import warn_unverified
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

from ._mp_limits import mp_exp, mp_log_value

#: The distributions F0 it takes: continuous lifetimes on the positive
#: half-line that everyone reaches. The Exponential is left out because the
#: result is a Gompertz (see :func:`PromotionTime`).
_TAKES = (
    "Weibull",
    "Gamma",
    "LogNormal",
    "LogLogistic",
    "Rayleigh",
    "InverseGaussian",
    "BirnbaumSaunders",
    "GeneralizedGamma",
    "ExpoWeibull",
)

#: Those whose likelihood-ratio searches use the likelihood at 50 digits on
#: data with late entry: it finds bounds that were given as open. With a
#: LogNormal or an ExpoWeibull it found none, at up to 7 times the time, and
#: the others have no functions at 50 digits.
_AT_50_DIGITS = ("Weibull", "Gamma")

#: The most looks that one end of a likelihood-ratio interval may take for it:
#: at the likelihood far from the estimate, and at the one at 50 digits. The
#: ends it finds took up to 6,832 and 400 on some 40 data sets; those of an
#: end that is infinite either way went past 160,000.
LR_FAR_LOOKS = (15_000, 1_500)

#: The ``theta`` past which the ceiling is too high for the data to show, the
#: one that a likelihood-ratio profile is searched from there besides, and the
#: ones from which on it has run off, and where it has
#: (``_lr_profile_starts``)
_NO_CEILING, _FEW, _RUN_OFF, _FAR_OFF = 30.0, 10.0, 1e3, 1e8

#: The shares that fail that a search may start from.
_START = (0.02, 0.98)


class PromotionTimeFitter(OptimisedFitMixin, ParametricFitter):
    """The promotion-time form of a lifetime distribution; build one with
    :func:`PromotionTime`.

    Its parameters are F0's, then ``theta``, the ceiling of the cumulative
    hazard. A share ``exp(-theta)`` of the units never fails, so the
    survival function levels off there, the quantiles past ``1 -
    exp(-theta)`` are infinite, and so is the mean.
    """

    _counted_after = "all"
    _LR_FAR_LOOKS = LR_FAR_LOOKS

    def __init__(self, distribution: ParametricFitter) -> None:
        name = str(getattr(distribution, "canonical_name", None))
        if name == "Exponential":
            raise ValueError(
                "PromotionTime(Exponential) is the Gompertz distribution "
                "with a negative shape: exp(-theta (1 - exp(-lambda t))) is "
                "a Gompertz's survival with shape = -lambda and rate = "
                "lambda theta. Use Gompertz; its theta is -rate / shape and "
                "the share that never fails exp(rate / shape)."
            )
        if name not in _TAKES or not isinstance(
            distribution, ParametricFitter
        ):
            raise ValueError(
                "PromotionTime takes the distribution F0, one of {}; got "
                "{!r}.".format(", ".join(_TAKES), distribution)
            )
        # F0. Not ``dist``, which elsewhere means the same law on whole
        # counts (Discretize), whose proofs would be taken for this one's
        self.latency: Any = distribution
        super().__init__(
            name="PromotionTime(" + distribution.name + ")",
            k=distribution.k + 1,
            bounds=(*distribution.bounds, (0, None)),
            support=distribution.support,
            parameter_names=[*distribution.parameter_names, "theta"],
            param_map={**distribution.param_map, "theta": distribution.k},
            plot_x_scale="linear",
            y_ticks=list(onp.linspace(0, 1, 11)),
        )
        roles = distribution._time_roles
        self._time_roles = None if roles is None else (*roles, "shape")
        # No straight-line axis without the answer: it needs theta.
        self.supports_mpp = False

    @property
    def canonical_name(self) -> str:
        return "PromotionTime(" + str(self.latency.canonical_name) + ")"

    # -- the start of a fit -------------------------------------------------

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        """F0 and the share that fails from the limited-failure fit
        (``lfp=True``), whose curve is much the same."""
        if offset:
            return self._offset_seed(data)
        with ignoring_warnings(), onp.errstate(all="ignore"):
            try:
                fit = self.latency._fit_from_surpyval_data(data, lfp=True)
                start, p = onp.asarray(fit.params, dtype=float), fit.lfp_p
            except (ValueError, ArithmeticError):
                start, p = onp.array([onp.nan]), 0.5
            if not (onp.all(onp.isfinite(start)) and onp.isfinite(p)):
                start = self.latency._parameter_initialiser(data)
                p = 0.5
        theta = -onp.log1p(-min(max(float(p), _START[0]), _START[1]))
        return onp.array([*onp.asarray(start, dtype=float), theta])

    def _ceiling_above_fit(
        self, surv_data: SurpyvalData, params: npt.NDArray, memo: dict | None
    ) -> float | None:
        """How far below the highest likelihood the fit ``params`` with a
        Weibull F0 is, where that is proven to be within ``PROVEN_WITHIN``,
        on failures and running units (``fitters.promotion_time_proof``)."""
        from ..fitters.promotion_time_proof import weibull_shortfall

        return weibull_shortfall(self, surv_data, params)

    # -- its functions ------------------------------------------------------

    def _start_above_fit(
        self, surv_data: SurpyvalData, results: dict, options: tuple
    ) -> npt.NDArray | None:
        """A member above the law whose hazard has no ceiling, where the
        slope there says that there is one and the search stopped next to
        that law: the likelihood is then level for a long way."""
        from ..fitters.promotion_time_proof import member_above

        offset, zi, lfp, fixed = options
        if offset or zi or lfp or fixed or results.get("hr", 1.0) != 1.0:
            return None
        edge = self._edge_below(surv_data)
        reached = -float(results["_neg_ll"])
        if edge is None or reached > edge.log_likelihood + 1e-4:
            return None
        return member_above(self, surv_data, edge)

    def _edge_below(self, surv_data: SurpyvalData) -> Any:
        """The law whose hazard has no ceiling (``edge_of``), for a plain fit
        whose likelihood is proven to rise from it."""
        from .._maximum_exists import ROUNDING, failure_ranges, read_data
        from ..fitters.promotion_time_proof import edge_of

        if read_data(self, surv_data) is None:
            return None
        rows = failure_ranges(self, surv_data, False)
        failed = np.isfinite(rows.end)
        ages = np.where(failed, rows.end, rows.start)
        edge = edge_of(self, ages, failed, rows.weight)
        return edge if edge is not None and edge.slope > ROUNDING else None

    def _known_of_the_best(
        self, surv_data: SurpyvalData
    ) -> tuple[str, str] | None:
        """What the slope at the law whose hazard has no ceiling proves."""
        edge = self._edge_below(surv_data)
        if edge is None:
            return None
        return (
            "There is a best answer, and this fit stopped short of it: "
            f"it is above {edge.what} (log-likelihood "
            f"{edge.log_likelihood:.6g}), and can have parameters too large "
            "for a number to hold",
            (
                "read theta as a large number and no more, or fit that "
                "law, a Weibull or a Rayleigh"
                if "theta" in edge.what
                else "read mu as a large number and no more"
            ),
        )

    def _warn_of_search(
        self,
        surv_data: SurpyvalData,
        results: dict,
        unverified: bool,
        reason: str | None,
        plain: bool,
    ) -> None:
        """As every family's, and what is known of the best answer."""
        best = (
            self._known_of_the_best(surv_data)
            if unverified and plain
            else None
        )
        if best is None:
            super()._warn_of_search(
                surv_data, results, unverified, reason, plain
            )
            return
        warn_unverified(
            "The maximum-likelihood search",
            reason,
            advice=best[1],
            known=best[0],
        )

    def Hf(self, x: Numeric, *params: Boxable) -> Boxable:
        r"""Cumulative hazard, :math:`H(x) = \theta F_0(x)`, which rises
        to the ceiling :math:`\theta`."""
        *law, theta = params
        return theta * self.latency.ff(x, *law)

    def hf(self, x: Numeric, *params: Boxable) -> Boxable:
        r"""Hazard rate, :math:`h(x) = \theta f_0(x)`."""
        *law, theta = params
        return theta * self.latency.df(x, *law)

    def sf(self, x: Numeric, *params: Boxable) -> Boxable:
        r"""Survival function, :math:`R(x) = e^{-\theta F_0(x)}`, which
        levels off at :math:`e^{-\theta}`."""
        return np.exp(-self.Hf(x, *params))

    def ff(self, x: Numeric, *params: Boxable) -> Boxable:
        r"""Failure (CDF) function, :math:`F(x) = 1 - e^{-\theta
        F_0(x)}`."""
        return -np.expm1(-self.Hf(x, *params))

    def df(self, x: Numeric, *params: Boxable) -> Boxable:
        r"""Density, :math:`f(x) = \theta f_0(x) e^{-\theta F_0(x)}`."""
        return self.hf(x, *params) * self.sf(x, *params)

    def log_df(self, x: Numeric, *params: Boxable) -> Boxable:
        *law, theta = params
        return (
            np.log(theta) + self.latency.log_df(x, *law) - self.Hf(x, *params)
        )

    def log_sf(self, x: Numeric, *params: Boxable) -> Boxable:
        return -self.Hf(x, *params)

    def log_ff(self, x: Numeric, *params: Boxable) -> Boxable:
        # log(1 - exp(-H)), from log H where H is too small for a double
        *law, theta = params
        H = self.Hf(x, *params)
        small = H < 1e-20
        # (log1mexp: -expm1(-H) rounds to 1 where nearly everyone fails)
        inside = log1mexp(np.where(small, 1.0, H))
        if not np.any(small):
            return inside
        return np.where(
            small, np.log(theta) + self.latency.log_ff(x, *law), inside
        )

    # -- the starts of its likelihood-ratio searches ------------------------
    def _lr_profile_starts(
        self, searches: Any, params: npt.NDArray, idx: int
    ) -> list:
        """A start for the profile of the parameter ``idx`` at its value in
        ``params``, besides those from the fit, where the data show no
        ceiling. The fit's ``theta`` has then run off, and a search from it
        stays there, where the likelihood is level in ``theta``, though away
        from the estimate a ``theta`` of a few units can have the higher one.
        A Weibull F0's shape ended at 1.62 on seven ages, where it goes on to
        1.82, and the bounds on the survival stopped with it (#2507).

        It is where a search held to ``theta`` below ``_RUN_OFF`` comes to
        from ``_FEW``, where the likelihood is higher there than with
        ``theta`` at ``_FAR_OFF``. None elsewhere: a search that is started
        twice on the level goes further along it, to where doubles cannot
        confirm a crossing. (A regression's is
        ``PromotionTimeDistribution._lr_profile_starts``.)"""
        k = self.k - 1
        held = searches._user_fixed_idx()
        fitted = onp.asarray(searches.params, dtype=float)
        if idx == k or k in held or not fitted[k] > _NO_CEILING:
            return []
        if self.latency._time_roles is None:
            return []
        ages = onp.ravel(searches.surv_data.x).astype(float)
        t = float(onp.median(ages[onp.isfinite(ages) & (ages > 0)]))
        coords = searches._lr_coords()[0]
        free = [j for j in range(k) if j != idx and j not in held]

        def best(theta: float, most: float) -> tuple[npt.NDArray, float]:
            """The best member from ``theta``, which is held at it or, below
            ``most``, free."""
            start = self._with_theta(fitted, params, idx, held, theta, t)
            moved = free + ([k] if theta < most else [])
            at = onp.array([coords[j].to_u(start[j]) for j in moved])

            def member(u: npt.NDArray) -> npt.NDArray:
                out = start.copy()
                out[moved] = [coords[j].from_u(v) for j, v in zip(moved, u)]
                return out

            def nll(u: npt.NDArray) -> float:
                value = float(searches._lr_neg_ll(member(u)))
                return value if onp.isfinite(value) else 1e300

            if not onp.all(onp.isfinite(at)) or not nll(at) < 1e300:
                return start, onp.nan
            if not moved:
                return start, nll(at)
            ends = [(None, None)] * len(free) + [(None, onp.log(most))]
            found = minimize(
                nll, at, method="L-BFGS-B", bounds=ends[: len(moved)]
            )
            return member(found.x), float(found.fun)

        with onp.errstate(all="ignore"):
            few, value = best(_FEW, _RUN_OFF)
            if not few[k] < 0.99 * _RUN_OFF:
                return []
            _, off = best(_FAR_OFF, _FAR_OFF)
        return [few] if value < off - 1e-6 else []

    def _with_theta(
        self,
        fitted: npt.NDArray,
        params: npt.NDArray,
        idx: int,
        held: Any,
        theta: float,
        t: float,
    ) -> npt.NDArray:
        """``params`` with ``theta`` and, where F0's time scale is free, the
        one that leaves the cumulative hazard at ``t`` as it is for the
        ``fitted``."""
        out, k = onp.array(params, dtype=float), self.k - 1
        H = float(onp.ravel(self.Hf(t, *fitted))[0])
        out[k] = theta
        longer = t / onp.ravel(self.latency.qf(H / theta, *out[:k]))[0]
        for i, role in enumerate(self.latency._time_roles):
            if i == idx or i in held:
                continue
            if role == "log_time":
                out[i] += onp.log(longer)
            elif role != "shape":
                out[i] *= longer if role == "time" else 1 / longer
        return out

    # -- its likelihood at 50 digits ----------------------------------------
    # With late entry a search over the other parameters runs far out along
    # the level stretch where theta and F0's scale grow together, and a walk
    # to a bound stops at a point that far for a law with no likelihood at 50
    # digits to check a crossing with: the bound was then given as open.
    def _lr_at_50_digits(self, data: SurpyvalData) -> bool:
        """Whether the likelihood-ratio searches use the functions at 50
        digits on ``data``: with late entry, for some F0s
        (``_AT_50_DIGITS``)."""
        tl = getattr(data, "tl", None)
        return (
            tl is not None
            and self.latency.canonical_name in _AT_50_DIGITS
            and bool(onp.any(onp.asarray(tl, dtype=float) > self.support[0]))
        )

    def _lr_profile_by_itself(self, data: SurpyvalData) -> tuple | None:
        """The parameter whose likelihood-ratio interval is checked against
        its profile worked out by itself, and that profile: a Weibull F0's
        shape (``fitters.promotion_time_profile``), or ``None``."""
        from ..fitters.promotion_time_profile import shape_profile

        profile = shape_profile(self, data)
        return None if profile is None else (1, profile)

    def _mp_log_sf(self, x: Any, *params: Any) -> Any:
        *law, theta = params
        return mp_log_value(-theta * mp_exp(self.latency._mp_log_ff(x, *law)))

    def _mp_log_ff(self, x: Any, *params: Any) -> Any:
        # (in here, as it is optional: the fits read this module's names)
        from surpyval._likelihood_ratio.precision import mpmath

        return mpmath.log(-mpmath.expm1(self._mp_log_sf(x, *params)))

    def _mp_log_df(self, x: Any, *params: Any) -> Any:
        from surpyval._likelihood_ratio.precision import mpmath

        *law, theta = params
        return mp_log_value(
            mpmath.log(theta)
            + self.latency._mp_log_df(x, *law)
            + self._mp_log_sf(x, *params)
        )

    def _time_at_H(self, H: Any, *params: Any) -> Any:
        """The time at which the cumulative hazard is ``H``: F0's quantile
        at ``H / theta``, infinite from the ceiling on."""
        *law, theta = params
        u = H / theta
        fails = u < 1
        t = self.latency.qf(onp.where(fails, u, 0.5), *law)
        return onp.where(onp.isnan(u), onp.nan, onp.where(fails, t, onp.inf))

    def qf(self, u: Numeric, *params: Boxable) -> Boxable:
        r"""Quantile function, :math:`F_0^{-1}(-\ln(1 - u) / \theta)`;
        infinite for :math:`u \geq 1 - e^{-\theta}`, the share that ever
        fails."""
        with onp.errstate(divide="ignore", invalid="ignore"):
            H = -onp.log1p(-onp.asarray(u, dtype=float))
        return self._time_at_H(onp.where(H >= 0, H, onp.nan), *params)

    def isf(self, s: Numeric, *params: Boxable) -> Boxable:
        """The inverse survival function: the time at which the survival
        function is ``s``, infinite at and below ``exp(-theta)``."""
        with onp.errstate(divide="ignore", invalid="ignore"):
            H = -onp.log(onp.asarray(s, dtype=float))
        return self._time_at_H(onp.where(H >= 0, H, onp.nan), *params)

    def mean(self, *params: Boxable) -> Boxable:
        """Infinite: a share ``exp(-theta)`` of the units never fails."""
        return onp.inf

    def moment(self, m: int, *params: Boxable) -> Boxable:
        """The ``m``-th raw moment: infinite, as the mean is."""
        return 1.0 if m == 0 else onp.inf

    # -- its plot: the CDF itself, on linear axes -------------------------

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return y

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return y


def PromotionTime(distribution: ParametricFitter) -> PromotionTimeFitter:
    r"""
    The promotion-time form of a lifetime distribution :math:`F_0`: a
    distribution whose cumulative hazard rises to a ceiling
    :math:`\theta`, so that a share :math:`e^{-\theta}` of the units never
    fails.

    .. math::
        R(t) = \exp\{-\theta F_0(t)\}

    In words: each unit carries a random (Poisson) number of hidden causes
    of failure, :math:`\theta` on average, each of which would end its life
    after a time drawn from :math:`F_0`. The unit fails at the first, and
    never fails if it carries none.

    It is the one-sample form of
    :func:`~surpyval.univariate.regression.PromotionTimeCure`, whose
    ``distribution_at(Z)`` gives a model of it. For one sample,
    ``fit(..., lfp=True)`` describes much the same curve (a share ``1 -
    lfp_p`` never fails, and the others live as :math:`F_0` says), and is
    the one to use unless the hidden causes are the point: the two differ in
    the shape of the rise, not in having a level. With the same
    :math:`F_0` no promotion-time curve is a limited-failure one, whatever
    the parameters, but the two can be too close to tell apart: with
    everyone followed to the end and :math:`\theta = 0.7`, it takes some
    3,000 units with a Rayleigh :math:`F_0`, 10,000 with a Weibull and over
    a million with a LogLogistic.

    On failures and units still running, a fit with a Weibull, Gamma,
    LogNormal, Rayleigh or InverseGaussian :math:`F_0` is proven to be the
    highest point of the likelihood (``maximum`` is ``"verified"``; but for
    the Weibull, with late entry too). Data that do not show the failures
    slowing down have none: the likelihood keeps rising as :math:`\theta`
    grows without end, and the fit is refused, with the law it tends to. With
    the other :math:`F_0`, and other censoring, ``maximum`` is ``"not
    proven"``, and a warning says where :math:`\theta` runs off. With a
    BirnbaumSaunders
    :math:`F_0` the likelihood is now and then a little higher (0.02 to 0.2
    in the logarithm) as ``alpha`` and ``beta`` both grow without bound.

    Parameters
    ----------
    distribution : ParametricFitter
        :math:`F_0`: Weibull, Gamma, LogNormal, LogLogistic, Rayleigh,
        InverseGaussian, BirnbaumSaunders, GeneralizedGamma or ExpoWeibull.
        The Exponential is refused: the result is the ``Gompertz``
        distribution with a negative shape.

    Returns
    -------
    PromotionTimeFitter
        A distribution with the usual ``fit``, ``from_params``, ``sf``, ...
        Its parameters are F0's, then ``theta``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import PromotionTime, Weibull
    >>> law = PromotionTime(Weibull)
    >>> law
    PromotionTime(Weibull): parametric fitter
    >>> model = law.from_params([10, 2, 0.7])
    >>> model.sf([5, 20, 1000]).round(4)
    array([0.8566, 0.503 , 0.4966])
    >>> x = np.minimum(model.random(500, random_state=1), 60)
    >>> fit = law.fit(x, c=(x == 60).astype(int))
    >>> round(float(np.exp(-fit.theta)), 2)  # the share that never fails
    0.48
    """
    return PromotionTimeFitter(distribution)
