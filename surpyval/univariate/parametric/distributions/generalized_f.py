from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd.scipy.special import digamma as ag_digamma
from autograd.scipy.special import polygamma as ag_polygamma
from autograd.tracer import getval
from scipy.special import betaincinv, digamma, expit

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.distributions._mp_limits import (
    mp_beyond,
    mp_exp,
    mp_log_value,
)
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.autograd_gamma_compat import betaincln as abetaincln
from surpyval.utils.autograd_gamma_compat import betaln_accurate
from surpyval.utils.no_maximum import (
    estimates_only,
    estimates_only_active,
    fit_anyway,
    quiet_maximum_warnings,
    warn_no_maximum,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

from .._weighted import searched_neg_ll
from ._cut_off_laws import best_cut_off_law
from ._gamma_edge import GammaEdge
from ._generalized_f_life import mean_residual_life
from ._laplace_limit import best_laplace, laplace_neg_ll, laplace_regions
from ._limits import plain_likelihood
from ._quantile import broadcast_values, solve_log_tails
from ._stable import (
    log1mexp,
    numpy_for,
    on_support,
    positive_or_one,
    power_at_zero,
    softplus,
)
from .generalized_gamma import _LogGamma, warn_if_below_a_limit

#: Past this |v| = |z + ln(s1 / s2)| the beta variable (or its complement)
#: is below e^-700, where it underflows; the tails are then the first
#: term of the incomplete beta's series, exact to e^-700.
_FAR_V = 700.0

#: Where both shapes are past these, Q next to 0 and P next to it too, the
#: density (and the moments) and the tails are those of the generalised
#: gamma, the limit at P = 0, which is about 3 P off. The F's own lose
#: digits in proportion to the shapes (the density) or their square root
#: (the tails): at Q = 0 and P = 1e-15 the log density was 1.7 off, and a
#: fit with Q held at 0 climbed the rounding to P = 5e-40 (#2043).
_LARGE_DF = 1e9
_LARGE_TAILS = 1e10

#: And where one is past this, at any Q: P is so far below Q squared that the
#: two agree to the last digits, about 1e-12 in the log of a tail of e^-232.
#: The incomplete beta function has no value in the tails from a shape of
#: about 1e19, and from 1e304 the wrong one everywhere: 1.3e-6 for a survival
#: of 0.178, and quantiles of 1e304. A bound whose region reaches P = 0 is
#: searched for at such a P.
_ONE_LARGE = 1e16


#: A tail with a shape below the first, and a log above the second, is 1 but
#: for a few of its last digits (``_next_to_one``).
_SMALL_SHAPE, _NEXT_TO_ONE = 1e-6, -1e-3


def _next_to_one(
    tail: Boxable, s: Boxable, other: Boxable, log_y: Boxable
) -> Boxable:
    r"""``tail``, the log of a far tail :math:`y^s / (s B(s, t))`, with its
    digits where it is next to 0 with the shape ``s``: the difference of
    two logs of 50 there, it had three at a shape of 1e-22, where a window's
    chance is 1e-12, and a fit was 0.0004 more likely than it is. It is ``s``
    times a number: :math:`-\ln(s B(s, t))` is taken from the first two terms
    in ``s`` of :math:`\ln \Gamma(1 + t + s) - \ln \Gamma(1 + t) - \ln
    \Gamma(1 + s) - \ln(1 + s / t)`, with ``t`` the ``other`` shape."""
    np = numpy_for(tail, s, other, log_y)
    near = (getval(s) < _SMALL_SHAPE) & (getval(tail) > _NEXT_TO_ONE)
    if not onp.any(near):
        return tail
    s = np.where(near, s, 0.0)
    slope = ag_digamma(1.0 + other) + onp.euler_gamma
    bend = ag_polygamma(1, 1.0 + other) - onp.pi**2 / 6.0
    lead = s * (slope + 0.5 * s * bend) - np.log1p(s / other)
    return np.where(near, s * log_y + lead, tail)


@contextlib.contextmanager
def _to_compare(data: SurpyvalData) -> Iterator[None]:
    """For a GeneralizedGamma fitted to ``data`` to compare with: without
    its warnings and, where some rows are censored, made though it is proven
    to have no maximum. (On failures alone it is refused: the laws cut off at
    one end are compared with by themselves.)"""
    censored = bool(onp.any(onp.asarray(data.c) != 0))
    with ignoring_warnings():
        with fit_anyway() if censored else contextlib.nullcontext():
            yield


def _next_to_the_limit(s1: Any, s2: Any, P: Any, past: float) -> Any:
    """Whether the functions at the shapes ``s1`` and ``s2`` are taken from
    the generalised gamma: both ``past`` that, or one past ``_ONE_LARGE`` at
    a P above 0. (At 0 there is no member of the family.)"""
    # (the larger is nan, inf over inf, at a P below 1e-308)
    both = onp.fmin(s1, s2) > past
    one = (onp.fmax(s1, s2) > _ONE_LARGE) | onp.isnan(s1 + s2)
    return both | (one & (onp.asarray(P) > 0))


def _shapes(Q: Boxable, P: Boxable) -> tuple:
    r"""``(delta, s1, s2)``: :math:`\delta = \sqrt{Q^2 + 2P}`, :math:`s_1 =
    2 / (Q^2 + 2P + Q\delta)` and :math:`s_2 = 2 / (Q^2 + 2P - Q\delta)`.
    One of the two denominators is a difference that cancels when
    :math:`P \ll Q^2`; it is taken from :math:`s_1 s_2 = 2 / (P (Q^2 +
    2P))` instead."""
    np = numpy_for(Q, P)
    # (np.float64 is a float. An array is not kept, not even of one value: it
    # is the same object after a change made to it in place)
    plain = isinstance(Q, float) and isinstance(P, float)
    if plain:
        # (four times for one likelihood, at the same shapes)
        at, found = _LAST_SHAPES[0]
        if at == (Q, P) and type(at[0]) is type(Q) and type(at[1]) is type(P):
            return found
    tmp = Q * Q + 2.0 * P
    delta = np.sqrt(tmp)
    # (numpy's division: P squared is 0 below 1e-162, and the shape is inf,
    # where Python's floats raise)
    # (autograd takes the slope of abs at 0 as 0: there it is Q itself)
    size = np.where(Q == 0, Q, np.abs(Q))
    with onp.errstate(divide="ignore", over="ignore", invalid="ignore"):
        product = np.divide(2.0, P * tmp)
        big = tmp + size * delta  # no cancellation
        s_small = np.divide(2.0, big)  # the shape on Q's side
        s_large = product / s_small
    positive = Q >= 0
    s1 = np.where(positive, s_small, s_large)
    s2 = np.where(positive, s_large, s_small)
    if plain:
        _LAST_SHAPES[0] = ((Q, P), (delta, s1, s2))
    return delta, s1, s2


#: The last shapes that :func:`_shapes` was asked for as numbers, and what it
#: found (one tuple, replaced whole, so that threads can share it).
_LAST_SHAPES: list = [((None, None), None)]


def _where_asked(asked: Any, a: Any, b: Any, x: Any) -> npt.NDArray:
    """The log of the regularised incomplete beta function at the rows
    ``asked``, and -1 at the others."""
    asked, a, b, x = onp.broadcast_arrays(asked, a, b, x)
    if onp.all(asked):
        return abetaincln(a, b, x)
    out = onp.full(asked.shape, -1.0)
    if onp.any(asked):
        out[asked] = abetaincln(a[asked], b[asked], x[asked])
    return out


def _mp_log_beta(a: Any, b: Any) -> Any:
    from surpyval._likelihood_ratio.precision import mpmath

    log_gamma = mpmath.loggamma
    return log_gamma(a) + log_gamma(b) - log_gamma(a + b)


#: The most that ``x (a + b)`` can be for ``_mp_log_beta_sum``, which has
#: about that many terms, and 100 more.
_MP_MOST_TERMS = 500


def _mp_log_beta_sum(a: Any, b: Any, x: Any, y: Any, digits: int) -> Any:
    r"""The log of the regularised incomplete beta :math:`I_x(a, b)` to
    ``digits``, with ``y = 1 - x``. mpmath's working precision must hold ``a +
    b + 1`` to as many.

    mpmath's own ``betainc`` gives a sum that cancels where a shape is large:
    at 1e308 a probability came out as a negative number of 1e313 digits, and
    from 1e50 it was off by whole units of the log. Every term of this one is
    positive: :math:`x^a y^b / B(a, b)` times those of :math:`x^k (a + b)_k /
    (a)_{k + 1}`."""
    from surpyval._likelihood_ratio.precision import mpmath

    term = summed = 1 / a
    k, least = 0, mpmath.mpf(10) ** -digits
    while term > summed * least:
        term *= x * (a + b + k) / (a + k + 1)
        summed += term
        k += 1
    lead = a * mpmath.log(x) + b * mpmath.log(y) - _mp_log_beta(a, b)
    return lead + mpmath.log(summed)


def _mp_log_beta_integral(a: Any, b: Any, x: Any, y: Any, digits: int) -> Any:
    r"""The same where both tails have too many terms to sum, for ``x`` at or
    below the mean ``a / (a + b)``: the density of the logit, :math:`x^a y^b /
    B(a, b)`, times the integral over ``t`` above 0 of :math:`e^{-a t} (y + x
    e^{-t})^{-(a + b)}`, which falls all the way."""
    from surpyval._likelihood_ratio.precision import mpmath

    total = a + b
    # (from the slope and the curvature of its log at t = 0)
    width = 1 / (a - total * x + mpmath.sqrt(total * x * y))
    working = mpmath.mp.dps

    def inside(u: Any) -> Any:
        with mpmath.workdps(working):
            t = width * u
            fallen = mpmath.log1p(x * mpmath.expm1(-t))
            power = -a * t - total * fallen
        return mpmath.exp(power)

    with mpmath.workdps(digits):
        summed = mpmath.quad(inside, [0, 4, 16, 64, 256])
    lead = a * mpmath.log(x) + b * mpmath.log(y) - _mp_log_beta(a, b)
    return lead + mpmath.log(width * summed)


class GeneralizedF_(OptimisedFitMixin, ParametricFitter):
    r"""
    The generalised F distribution in Prentice's (1975)
    parameterisation, the one R's ``flexsurv`` calls ``genf``: the
    generalised gamma with a fourth parameter, ``P``, that lets the hazard
    take still more shapes and the tail be heavier. It holds the
    generalised gamma (``P = 0``, as a limit) and so the Weibull, the
    lognormal and the gamma, and the log-logistic (``Q = 0, P = 1``).

    The parameters are ``mu``, the location of the log time, ``sigma``,
    the scale of the log time (positive), and the shapes ``Q``, any real
    number, and ``P``, positive. With :math:`\delta = \sqrt{Q^2 + 2P}`,
    :math:`s_1 = 2 / (Q^2 + 2P + Q\delta)`, :math:`s_2 = 2 / (Q^2 + 2P -
    Q\delta)` and :math:`z = \delta (\ln x - \mu) / \sigma`, the variable
    :math:`e^{z}` has an F distribution on :math:`2 s_1` and :math:`2 s_2`
    degrees of freedom, so

    .. math::
        R(x) = 1 - I_{B}(s_1, s_2), \qquad
        B = \frac{s_1 e^{z}}{s_1 e^{z} + s_2},

    with :math:`I` the regularised incomplete beta function.

    Four parameters ask a lot of the data: fit the generalised gamma and
    compare by likelihood ratio before relying on ``P``: where the
    generalised gamma describes the data, the likelihood is highest at
    the edge ``P = 0``, and the fit stops near it with a warning that it
    has no finite maximum. At the other edge, as P runs to infinity
    with sigma falling to 0, the log time tends to an asymmetric Laplace
    distribution about mu; where that limit fits better than any member
    the fit warns too, and the likelihood-ratio bounds allow for it.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import GeneralizedF
    >>> model = GeneralizedF.from_params([2.0, 0.5, 0.5, 1.0])
    >>> model.sf([2, 5, 10]).round(4)
    array([0.9432, 0.6809, 0.2349])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        mu : numpy array or scalar
            location of the log time for the GeneralizedF distribution
        sigma : numpy array or scalar
            scale of the log time for the GeneralizedF distribution
        Q : numpy array or scalar
            first shape parameter for the GeneralizedF distribution
        P : numpy array or scalar
            second shape parameter for the GeneralizedF distribution
        """

    # mu is a log time; sigma, Q and P have no unit.
    _time_roles = ("log_time", "shape", "shape", "shape")

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=4,
            bounds=((None, None), (0, None), (None, None), (0, None)),
            support=(0, np.inf),
            parameter_names=["mu", "sigma", "Q", "P"],
            param_map={"mu": 0, "sigma": 1, "Q": 2, "P": 3},
            plot_x_scale="log",
        )
        # No linearising probability plot (the axis depends on Q and P).
        self.supports_mpp = False

    def _offset_limit_family(self) -> Any:
        """The log-gamma law of the times themselves, what the
        GeneralizedGamma tends to as its offset runs to -inf, and so this
        family as P falls to 0 with it. (The limit with P held is the law of
        the log of a GeneralizedF, which contains it: an offset fit above
        the one can still be below the other.)"""
        return _LogGamma

    def _warn_if_below_a_limit(
        self, surv_data: SurpyvalData, results: dict
    ) -> bool:
        """Warn when the fit is a local maximum, and the likelihood is
        higher in a limit that the family shares with the GeneralizedGamma
        (as P falls to 0): a law cut off at one end, or with an offset, the
        log-gamma law."""
        return warn_if_below_a_limit(self, surv_data, results)

    def _check_method(
        self,
        surv_data: SurpyvalData,
        how: str,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
    ) -> None:
        """Refuse the method of moments, then the checks of every family.
        The upper tail falls as a power of x, so only the moments below
        ``s2 delta / sigma`` exist: matching the first four can pick a
        member whose fourth moment is infinite (on 400 heavy-tailed
        quantiles it put sf(1) at 0.55 where the maximum likelihood fit
        has 0.92)."""
        if how == "MOM":
            raise ValueError(
                "GeneralizedF cannot be fitted by the method of moments "
                "(how='MOM'): its upper tail falls as a power of x, so its "
                "higher moments may not exist; use how='MLE', 'MPS' or 'MSE'"
            )
        super()._check_method(surv_data, how, offset, lfp, zi, fixed)

    def _refuse_mpp_without_plot(self) -> None:
        raise ValueError(
            "GeneralizedF distribution does not work with probability plot "
            "fitting: its straight-line axis depends on Q and P; use "
            "how='MLE', 'MPS' or 'MSE' instead"
        )

    def _runaway_advice(
        self, runaway: list[str], values: dict, offset: bool = False
    ) -> str:
        if "P" in runaway and values["P"] < 1:
            return (
                "as P falls to 0 the generalised F approaches the "
                "generalised gamma with the same mu, sigma and Q: fit "
                "surpyval.GeneralizedGamma instead"
            )
        if offset:
            return (
                "the data do not support an offset: as gamma runs to -inf "
                f"the {self.name} approaches a log-gamma distribution of the "
                "times themselves, which fits these data at least as well as "
                f"any {self.name} the search reached: "
                f"{_LogGamma.offset_advice}"
            )
        return super()._runaway_advice(runaway, values, offset)

    #: Below this P a maximum-likelihood fit is compared with the
    #: generalised gamma (its P = 0 limit) by :meth:`_warn_if_at_limit`.
    _GG_EDGE_P = 1e-2
    #: Below this one what P adds to the likelihood can be less than its
    #: rounding, and :meth:`_falls_off_the_edge` is asked instead.
    _GG_ROUNDING_P = 1e-5
    #: (with the parameters held in both)
    _limit_takes_fixed = True

    def _warn_if_at_limit(
        self,
        surv_data: SurpyvalData,
        results: dict,
        zi: bool,
        lfp: bool,
    ) -> bool:
        """Warn when the likelihood is highest at an edge of the family:
        the limit as P runs to infinity (``_warn_if_at_ridge_limit``,
        checked first, with nothing held), or the generalised gamma edge,
        P = 0.

        As P falls to 0 the generalised F tends to the generalised gamma
        with the same mu, sigma and Q, a limit no generalised F reaches.
        On data a generalised gamma describes, the likelihood keeps rising
        towards it, and the search stopped at P of about 1e-7, in silence,
        on five of six samples of 300 from a Weibull. The criterion
        compares the fit with its limit, as the BetaGeometric's does: a
        P below ``_GG_EDGE_P`` whose fit is no more likely than the
        GeneralizedGamma fitted to the same data (within the margin the
        fitter treats two answers as equal) is at the edge. An interior
        maximum is strictly more likely than the limit it contains, so an
        ordinary fit is never flagged.

        Parameters held (``fixed``) are held in the limit too. With Q held
        next to 0 both shapes are as large as 1 / P there, and rounding
        moves the likelihood by up to 1e-5: which of the two came out the
        more likely was the processor's (#2043). So a P next to 0 is at the
        edge as well where the likelihood falls off it."""
        fixed = results.get("fixed") or {}
        if not fixed:
            if super()._warn_if_at_limit(surv_data, results, zi, lfp):
                return True
            if self._warn_if_at_ridge_limit(surv_data, results):
                return True
        elif "P" in fixed or results.get("_placed"):
            # (one moved off the edge says so itself, ``_warn_of_level``)
            return False

        neg_ll = results.get("_neg_ll")
        params = onp.asarray(results.get("params", []), dtype=float)
        gamma = results.get("gamma") or 0.0
        if (
            neg_ll is None
            or params.size != 4
            or not onp.all(onp.isfinite(params))
            or params[3] >= self._GG_EDGE_P
            or gamma != 0.0
        ):
            return False
        limit = self._gg_edge(surv_data, results, zi, lfp)
        if limit is None:
            return False
        limit_neg_ll = searched_neg_ll(limit)
        mu, sigma, Q = (float(v) for v in limit.params)
        margin = 1e-9 * max(1.0, abs(limit_neg_ll))
        against = f"{-limit_neg_ll:.10g} against {-neg_ll:.10g}"
        if neg_ll < limit_neg_ll - margin:
            if params[3] >= self._GG_ROUNDING_P or not (
                self._falls_off_the_edge(limit)
            ):
                return False
            against = f"{-limit_neg_ll:.7g}, the same to rounding"
        use = "surpyval.GeneralizedGamma"
        if fixed:
            held = ", ".join(f"'{k}': {v:g}" for k, v in fixed.items())
            use += f" with fixed={{{held}}}"
        warn_no_maximum(
            "the GeneralizedF likelihood keeps increasing as P falls to 0, "
            "towards its generalised gamma limit, which the "
            "GeneralizedGamma fit to the same data reaches (mu = "
            f"{mu:.4g}, sigma = {sigma:.4g}, Q = {Q:.4g}; log-likelihood "
            f"{against}): the data need no fourth parameter",
            f"The reported P = {params[3]:.3g}, the standard errors and "
            "the bounds are meaningless",
            f"fit {use} instead",
        )
        return True

    @staticmethod
    def _gg_edge(
        surv_data: SurpyvalData, results: dict, zi: bool, lfp: bool
    ) -> Any:
        """The GeneralizedGamma fitted to the data of a fit's ``results``,
        with what that fit held; ``None`` where it has no likelihood."""
        from surpyval.univariate.parametric import GeneralizedGamma

        try:
            with _to_compare(surv_data), onp.errstate(all="ignore"):
                limit = GeneralizedGamma._fit_from_surpyval_data(
                    surv_data,
                    how="MLE",
                    zi=zi,
                    lfp=lfp,
                    fixed=results.get("fixed") or None,
                    hr=results.get("hr", 1.0),
                )
        except (ValueError, RuntimeError):
            return None
        neg_ll = getattr(limit, "_neg_ll", None)
        return None if neg_ll is None or not onp.isfinite(neg_ll) else limit

    def _falls_off_the_edge(self, limit: Any) -> bool:
        """Whether the likelihood falls as P leaves 0 for 1e-4, the other
        parameters at their best at 0 (``limit``, the GeneralizedGamma
        fitted to the data). To first order in P the best of the others
        make no more of it, and at 1e-4 it is far above the rounding."""
        rest = (0.0, limit.f0, limit.lfp_p)
        with onp.errstate(all="ignore"):
            off = self._neg_ll_func(
                limit.surv_data, *limit.params, 1e-4, *rest, hr=limit.hr
            )
        return bool(off > searched_neg_ll(limit))

    def _off_level(self, params: Any, n: float, held: Any) -> Any:
        """P moved from where the density is the generalised gamma's
        (``_LARGE_DF``), which has none, to 1e-4, or less for many units:
        their log-likelihood is within 0.04 of the limit's there."""
        with onp.errstate(all="ignore"):
            _, s1, s2 = _shapes(float(params[2]), float(params[3]))
        if 3 in held or not onp.fmin(s1, s2) > _LARGE_DF:
            return None
        return onp.array([*params[:3], min(1e-4, 0.3 / n)])

    def _warn_of_level(self, results: dict, fixed: dict) -> None:
        use = "surpyval.GeneralizedGamma"
        if "Q" in fixed:
            use += f" with fixed={{'Q': {fixed['Q']:g}}}"
        warn_no_maximum(
            "the GeneralizedF likelihood is highest in its limit as P falls "
            "to 0, the generalised gamma with the same mu, sigma and Q: the "
            "data need no fourth parameter",
            f"The search ran to it, and P is given as "
            f"{results['params'][3]:.3g}, where the log-likelihood is next "
            "to the limit's; that P and its standard error are meaningless",
            f"fit {use} instead",
        )

    def _warn_if_at_ridge_limit(
        self, surv_data: SurpyvalData, results: dict
    ) -> bool:
        r"""Warn when the likelihood is highest in the limit as P runs to
        infinity, where the log time is asymmetric Laplace about ``mu``.

        No member reaches that limit (``_lr_limit_nlls``), and on some
        samples it fits better than any member: at n = 200 from
        GeneralizedF(2, 0.5, 0.5, 1), 30% censored, the search stopped,
        in silence, at a local maximum (P = 1.8) 0.29 below it in
        log-likelihood, and on others on the ridge to it, P near 1e5.
        The criterion compares the fit with the best member of the limit
        (on the ridge at ``c = _RIDGE_C``, with the fit's zero inflation
        and limited failure population held): a limit at least as likely
        as the fit, within the margin the fitter treats two answers as
        equal, is the supremum. It is checked before the generalised
        gamma edge, since where both are at least as likely as the fit
        this one is the better (an edge fit is within that margin of the
        generalised gamma, and the limit above it).

        A search that ended far from the maximum can be below both limits.
        So the generalised gamma is fitted before this limit is said to be
        where the likelihood is highest, and is named instead where it is
        the more likely: a fit 11 below it named this one, 1.4 below it."""
        if estimates_only_active():
            # a bootstrap's refit: the check changes only the warning and
            # ``maximum``, which it does not use, and costs more than the
            # fit
            return False
        neg_ll = results.get("_neg_ll")
        params = onp.asarray(results.get("params", []), dtype=float)
        gamma = results.get("gamma") or 0.0
        if (
            neg_ll is None
            or not onp.isfinite(neg_ll)
            or params.size != 4
            or not onp.all(onp.isfinite(params))
            or gamma != 0.0
        ):
            return False
        f0 = results.get("f0", 0.0)
        p = results.get("lfp_p", 1.0)
        hr = results.get("hr", 1.0)

        def fit_neg_ll(theta: Any) -> float:
            return float(
                self._neg_ll_func(surv_data, *theta, 0.0, f0, p, hr=hr)
            )

        with ignoring_warnings(), onp.errstate(all="ignore"):
            found = self._ridge_limits(fit_neg_ll, params, surv_data)
        if found is None:
            return False
        limit_neg_ll, (mu, a, b) = found["best"]
        margin = 1e-9 * max(1.0, abs(limit_neg_ll))
        if neg_ll < limit_neg_ll - margin:
            return False
        if self._warn_if_below_the_gg(surv_data, results, limit_neg_ll):
            return True
        warn_no_maximum(
            "the GeneralizedF likelihood is highest in its limit as P runs "
            "to infinity and sigma falls to 0, where the log time is "
            "asymmetric Laplace about mu (the time a power law either side "
            "of exp(mu)), a limit no GeneralizedF reaches (mu = "
            f"{mu:.4g}, rate below mu a = {a:.4g}, rate above mu b = "
            f"{b:.4g}; log-likelihood {-limit_neg_ll:.10g} against "
            f"{-neg_ll:.10g})",
            f"The reported sigma = {params[1]:.3g} and P = {params[3]:.3g}, "
            "the Wald standard errors and the Wald bounds are meaningless",
            "use the likelihood-ratio bounds (method='lr'), which allow "
            "for this limit",
        )
        return True

    def _warn_if_below_the_gg(
        self, surv_data: SurpyvalData, results: dict, other: float
    ) -> bool:
        """Warn when the family's limit as P falls to 0, the
        GeneralizedGamma fitted to the data (with the zero inflation and
        limited failure population of the fit's ``results``), is more
        likely than its ``other`` limit, a negative log-likelihood that is
        no higher than the fit's."""
        from surpyval.univariate.parametric import GeneralizedGamma

        try:
            with _to_compare(surv_data), onp.errstate(all="ignore"):
                limit = GeneralizedGamma._fit_from_surpyval_data(
                    surv_data,
                    how="MLE",
                    zi=results.get("f0", 0.0) != 0,
                    lfp=results.get("lfp_p", 1.0) != 1,
                    hr=results.get("hr", 1.0),
                )
        except (ValueError, RuntimeError):
            return False
        best = searched_neg_ll(limit)
        if not best < other - 1e-9 * max(1.0, abs(other)):
            return False
        mu, sigma, Q = (float(v) for v in limit.params)
        warn_no_maximum(
            "the GeneralizedF likelihood is highest in its limit as P falls "
            "to 0, which the GeneralizedGamma fit to the same data reaches "
            f"(mu = {mu:.4g}, sigma = {sigma:.4g}, Q = {Q:.4g}; "
            f"log-likelihood {-best:.10g} against "
            f"{-results['_neg_ll']:.10g})",
            "The search did not come near it, and the reported parameters, "
            "standard errors and bounds are meaningless",
            "fit surpyval.GeneralizedGamma instead, or give its estimates "
            "with a small P as `init`",
        )
        return True

    # -- the likelihood-ratio searches' edges -------------------------------
    #: How near the limit as P runs to infinity its likelihood is taken:
    #: the members on the ridge at c = sigma / delta = 1e-10, whose
    #: log-likelihood agrees with the limit's to 1e-10 (the relative
    #: corrections are O(c)).
    _RIDGE_C = 1e-10

    @staticmethod
    def _ridge_params(mu: float, a: float, b: float, c: float) -> Any:
        r"""The member ``[mu, sigma, Q, P]`` on the ridge to the limit as P
        runs to infinity with shapes :math:`s_1 = a c` and :math:`s_2 = b
        c`: :math:`\delta^2 = 1/s_1 + 1/s_2`, :math:`Q = (1/s_1 - 1/s_2)
        / \delta`, :math:`P = 2 / (s_1 + s_2)` and :math:`\sigma = c
        \delta`. Not a number with a rate, ``a`` or ``b``, of 0:
        the limit is then a power law with an end, and no member is on this
        ridge (#2544)."""
        s1, s2 = onp.float64(a * c), onp.float64(b * c)
        with onp.errstate(all="ignore"):
            d2 = 1.0 / s1 + 1.0 / s2
            delta = onp.sqrt(d2)
            Q = (1.0 / s1 - 1.0 / s2) / delta
            return onp.array([mu, c * delta, Q, 2.0 / (s1 + s2)])

    def _ridge_limits(
        self, neg_ll: Any, params: Any, data: Any = None
    ) -> dict | None:
        r"""The best members of the limit as P runs to infinity (see
        ``_lr_limit_nlls``), on the ridge at ``c = _RIDGE_C``: ``{"best":
        (nll, (mu, a, b)), "symmetric": (nll, (mu, a, a)), "Q_sides": (up,
        down)}``, the best overall, the best with ``a = b``, and the best on
        Q's upper and lower sides; ``None`` where none is found.

        They are searched from the fit ``params``, and that finds the peak
        next to it: there can be one at every failure. So with the ``data``
        whose plain likelihood ``neg_ll`` is, the limit's own likelihood is
        searched too (``best_laplace``), from every failure, the more
        likely of the two is taken, and its value is the limit's own
        (``laplace_neg_ll``)."""
        params = onp.asarray(params, dtype=float)
        if params.size != 4 or not onp.all(onp.isfinite(params)):
            return None
        from scipy.optimize import minimize

        mu, sigma, Q, P = params
        delta, s1, s2 = (float(v) for v in _shapes(Q, P))
        c0 = sigma / delta
        c = self._RIDGE_C

        def nll(mu_: float, a: float, b: float) -> float:
            v = neg_ll(self._ridge_params(mu_, a, b, c))
            return float(v) if onp.isfinite(v) else onp.inf

        def best(starts: list, f: Any) -> tuple:
            out = (onp.inf, onp.asarray(starts[0], dtype=float))
            for u0 in starts:
                res = minimize(
                    f,
                    u0,
                    method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000},
                )
                if onp.isfinite(res.fun) and res.fun < out[0]:
                    out = (float(res.fun), onp.asarray(res.x))
            return out

        # Started from the fit carried onto the ridge (its own a and b,
        # far from the limit's where the fit is near P = 0) and from a
        # Laplace on the log time about mu (the rates 1 / sigma either
        # side), then the asymmetric limit from the symmetric one too.
        log_a, log_b = onp.log(s1 / c0), onp.log(s2 / c0)
        log_r = -onp.log(sigma)
        sym, u_sym = best(
            [onp.array([mu, 0.5 * (log_a + log_b)]), onp.array([mu, log_r])],
            lambda u: nll(u[0], onp.exp(u[1]), onp.exp(u[1])),
        )
        full, u = best(
            [
                onp.array([mu, log_a, log_b]),
                onp.array([mu, log_r, log_r]),
                onp.array([u_sym[0], u_sym[1], u_sym[1]]),
            ],
            lambda u: nll(u[0], onp.exp(u[1]), onp.exp(u[2])),
        )
        rate = float(onp.exp(u_sym[1]))
        symmetric = (sym, (float(u_sym[0]), rate, rate))
        rates = float(onp.exp(u[1])), float(onp.exp(u[2]))
        at_best = (full, (float(u[0]), *rates))
        if data is not None and plain_likelihood(self, neg_ll, params, data):
            symmetric = self._more_likely(symmetric, data, True)
            at_best = self._more_likely(at_best, data, False)
        full, sym = at_best[0], symmetric[0]
        if not onp.isfinite(full):
            return None
        if sym <= full:
            # (the symmetric limit is the best: both of Q's sides reach it)
            return {
                "best": symmetric,
                "symmetric": symmetric,
                "Q_sides": (sym, sym),
            }
        # Q's sign on the ridge is that of b - a
        _, low, high = at_best[1]
        return {
            "best": at_best,
            "symmetric": symmetric,
            "Q_sides": (full, sym) if high >= low else (sym, full),
        }

    @staticmethod
    def _more_likely(found: tuple, data: Any, symmetric: bool) -> tuple:
        """``found``, a ``(nll, (mu, a, b))`` of the limit, or the one that
        ``best_laplace`` finds where it is more likely by more than the
        rounding of the two, with the limit's own likelihood of ``data``
        (that of the member found, where they agree)."""
        own = laplace_neg_ll(data, found[1])
        if not abs(own - found[0]) <= 1e-9 * max(1.0, abs(own)):
            found = own, found[1]
        law = best_laplace(data, symmetric)
        if law is None:
            return found
        value = laplace_neg_ll(data, law)
        margin = 1e-7 * max(1.0, abs(value))
        return (value, law) if value < found[0] - margin else found

    #: The budget of the searches from inside the region
    #: (``InsideSearches``): two minutes or so. On eight random samples the
    #: region took up to 62,000 and a side up to 125,000.
    _LR_INSIDE_BUDGET = 160_000

    #: The largest ratio of the limit's two rates that ``_lr_inside``
    #: starts from.
    _MOST_LOPSIDED = 1e6

    def _lr_inside(
        self,
        neg_ll: Any,
        limits: list,
        most: float,
        params: Any = None,
        data: Any = None,
    ) -> npt.NDArray | None:
        """The parameters of a member on the ridge to the limit as P runs
        to infinity whose negative log-likelihood is ``most`` or less, or
        ``None``; the limit's best member is looked for from the fit,
        ``params``, and on the ``data`` (``_ridge_limits``).

        At a level that the limit is in and the fit is not, a search from
        the fit stops where it enters the region, or does not enter it: on
        25 lives an 80% upper bound on ``sf`` was 0.378 where the region
        reaches 0.422. The one returned is the best at its ``c``, the
        largest of those tried: next to the limit the likelihood is flat
        in ``c``, and a search does not leave it.

        ``None`` too where one of the limit's rates runs off (a power law
        with an end): the ridge is level in that direction as well, and
        the searches there took minutes."""
        from scipy.optimize import minimize

        found = self._ridge_limits(neg_ll, params, data)
        if found is None or not found["best"][0] <= most:
            return None
        mu, a, b = found["best"][1]
        if not 1.0 / self._MOST_LOPSIDED < b / a < self._MOST_LOPSIDED:
            return None
        at = onp.array([mu, onp.log(a), onp.log(b)])
        inside = None
        for c in onp.geomspace(1e-6, 10.0, 15):

            def member(v: Any) -> npt.NDArray:
                rates = onp.exp(v[1:])
                return self._ridge_params(v[0], rates[0], rates[1], c)

            def nll(v: Any) -> float:
                value = float(neg_ll(member(v)))
                return value if onp.isfinite(value) else onp.inf

            # (mu in the limit's own spread below it, 1 / a)
            steps = onp.diag([0.02 * onp.exp(-at[1]), 0.1, 0.1])
            best = minimize(
                nll,
                at,
                method="Nelder-Mead",
                options={
                    "xatol": 1e-4,
                    "fatol": 1e-6,
                    "initial_simplex": at + onp.vstack([0.0 * at, steps]),
                },
            )
            if not best.fun <= most:
                break
            at, inside = best.x, member(best.x)
        return inside

    def _lr_limit_regions(
        self, neg_ll: Any, most: float, params: Any, data: Any
    ) -> list:
        """The parts of the likelihood-ratio region, of the members whose
        negative log-likelihood is ``most`` or less, that are on the two
        edges of the family: the generalised gammas at P = 0 and the
        asymmetric Laplace laws of the log of the time as P runs to infinity.
        None where ``neg_ll`` is not the plain likelihood of ``data``.

        An end of a function's bound is often on one of them, among laws with
        other peaks than the best one's (of the Laplace there can be one at
        every failure), and the searches in the four parameters stop short of
        it: of 82 ends on ten samples of 10 to 30 lives 22 were, at a
        deviance of 1.2 to 3.8 for 3.84."""
        if not plain_likelihood(self, neg_ll, params, data):
            return []
        out: list = []
        gamma = self._gg_fit(data)
        if gamma is not None and float(gamma._neg_ll) < most:
            limit = best_cut_off_law(data, logs=True)
            out.append(GammaEdge(neg_ll, gamma.params, most, limit))

        def member(mu: float, a: float, b: float) -> npt.NDArray:
            return self._ridge_params(mu, a, b, self._RIDGE_C / max(1.0, a, b))

        law = best_laplace(data)
        if law is not None:
            inside = most - laplace_neg_ll(data, law)
            if inside > 0:
                out += laplace_regions(data, law, inside, member)
        return out

    def _lr_endless(
        self, neg_ll: Any, most: float, params: Any, data: Any
    ) -> tuple[int, ...]:
        """Q, where the likelihood-ratio region of the members whose negative
        log-likelihood is ``most`` or less has every value of it.

        As P runs to infinity with Q held, whatever it is, the family tends
        to the symmetric Laplace law of the log of the time (``_shapes``: the
        two are then as good as equal). With that law in the region no Q is
        out of it. The searches stopped at a Q of -2.4 on 17 lives, where the
        law's deviance is 2.64 for 3.84."""
        found = self._ridge_limits(neg_ll, params, data)
        inside = found is not None and found["symmetric"][0] < most
        return (2,) if inside else ()

    @staticmethod
    def _log_df_gradient(
        x: npt.NDArray, mu: float, sigma: float, Q: float, P: float
    ) -> npt.NDArray:
        r"""The gradient of ``log_df`` in ``(mu, sigma, Q, P)`` at the
        times ``x`` inside the support, a row for each parameter, for the
        likelihood-ratio searches from inside the region
        (``ParametricProblem.neg_ll_gradient``): autograd's costs 27
        likelihoods on 25 lives, and this half of one.

        With :math:`v = \delta w + \ln(s_1 / s_2)`, :math:`w = (\ln x -
        \mu) / \sigma`, the log density is :math:`\ln \delta - \ln
        (\sigma x) - s_1 \ln(1 + e^{-v}) - s_2 \ln(1 + e^v) - \ln B(s_1,
        s_2)`; the shapes and their logs' derivatives in Q and P are taken
        as ``_shapes`` takes the shapes, without a difference that
        cancels. Next to the generalised gamma, the limit at P = 0, the
        slope in ``ln P`` is about P times the square of the log density,
        and is taken as 0: the sum
        that it is loses digits in proportion to the larger shape. Where
        both are as large (``_LARGE_DF``) all of them do, and the slopes
        are those of the log-normal and its first term in Q."""
        w = (onp.log(x) - mu) / sigma
        P = max(P, 1e-150)
        tmp = Q * Q + 2.0 * P
        delta = onp.sqrt(tmp)
        sign = 1.0 if Q >= 0 else -1.0
        big = tmp + abs(Q) * delta
        s_small = 2.0 / big
        s_large = 2.0 / (P * tmp) / s_small
        if min(s_small, s_large) > _LARGE_DF:
            in_mu = w * (1.0 + Q * w / 2.0) / sigma
            in_sigma = w * in_mu - 1.0 / sigma
            return onp.array([in_mu, in_sigma, -(w**3) / 6.0, 0.0 * w])
        # in (Q, P): of delta, and of the logs of the two shapes
        d_delta = onp.array([Q, 1.0]) / delta
        d_tmp = onp.array([2.0 * Q, 2.0])
        d_small = -(d_tmp + onp.array([sign * delta, 0.0]))
        d_small = (d_small - abs(Q) * d_delta) / big
        d_large = -d_tmp / tmp - onp.array([0.0, 1.0 / P]) - d_small
        if Q >= 0:
            s1, s2, d_s1, d_s2 = s_small, s_large, d_small, d_large
        else:
            s1, s2, d_s1, d_s2 = s_large, s_small, d_large, d_small
        v = delta * w + onp.log(s1) - onp.log(s2)
        # of the log density in v at the shapes, and in the log of each
        # shape at v
        in_v = s1 * expit(-v) - s2 * expit(v)
        both = digamma(s1 + s2)
        in_s1 = -s1 * (onp.logaddexp(0.0, -v) + digamma(s1) - both)
        in_s2 = -s2 * (onp.logaddexp(0.0, v) + digamma(s2) - both)
        shapes = [
            d_delta[k] * (1.0 / delta + in_v * w)
            + in_v * (d_s1[k] - d_s2[k])
            + in_s1 * d_s1[k]
            + in_s2 * d_s2[k]
            for k in (0, 1)
        ]
        if s_large > _LARGE_DF:
            shapes[1] = 0.0 * w
        in_w = in_v * delta
        return onp.array(
            [-in_w / sigma, -(1.0 + in_w * w) / sigma, *shapes], dtype=float
        )

    def _lr_limit_nlls(
        self, neg_ll: Any, params: Any, data: Any = None
    ) -> dict:
        r"""The family's limit as P runs to infinity, for the
        likelihood-ratio searches (``_lr_family_limits``): the best
        member of it, as a negative log-likelihood (``neg_ll`` of the
        parameters), under the sides of the parameters' intervals that
        run to it.

        As P grows with :math:`\sigma^2 P` and :math:`\sigma Q` held, the
        shapes :math:`s_1, s_2` fall to 0 in proportion to :math:`c =
        \sigma / \delta`, and the log time tends to an asymmetric Laplace
        distribution about ``mu``, falling away at the rate :math:`a =
        s_1 / c` below it and :math:`b = s_2 / c` above it (the time
        itself to a power law either side of :math:`e^\mu`). No member
        reaches it, and on some samples it fits better than any member:
        at n = 200 from GeneralizedF(2, 0.5, 0.5, 1), 30% censored, the
        best member was 0.29 below it in log-likelihood. On the way to it
        sigma falls to 0, P runs to infinity and Q to plus infinity where
        :math:`b > a` (minus infinity where :math:`a > b`), so those
        sides are given the limit's likelihood: unconstrained for sigma's
        lower side and P's upper one, and with :math:`b \ge a` (or
        :math:`a \ge b`) for Q's upper (lower) side, which, where the
        best limit has the other sign, is the symmetric one, ``a = b``.
        """
        limits = self._gg_limit(neg_ll, params, data)
        found = self._ridge_limits(neg_ll, params, data)
        if found is None:
            return limits
        full = found["best"][0]
        q_up, q_down = found["Q_sides"]
        return {
            **limits,
            (1, -1.0): full,
            (3, 1.0): full,
            (2, 1.0): q_up,
            (2, -1.0): q_down,
        }

    #: The least P that the likelihood-ratio searches go to
    #: (``ParametricSearches._lr_raw_neg_ll``).
    _LR_LEAST = {3: 1e-300}
    #: The P that those for a bound on a function start from, where the
    #: coordinate it is searched in does not tell the fit's from 0
    #: (``ParametricSearches._lr_of_functions``)
    _LR_FROM_THE_EDGE = {3: 1e-8}
    #: ... and the P that they start from where the fit's is below it and
    #: about as likely as this one. From a P of 1e-5 or less the searches
    #: stayed beside 0 and could end short of an end at a larger P (a
    #: survival of 0.0620 for 0.0592); from 1e-4 or more they found it.
    _LR_INSIDE_THE_EDGE = {3: 1e-3}

    def _gg_limit(self, neg_ll: Any, params: Any, data: Any) -> dict:
        """The family's limit as P falls to 0, the generalised gamma with
        the same mu, sigma and Q (``_warn_if_at_limit``), fitted to
        ``data``, under P's lower side, which runs to it: where the fit
        is at that edge the profile is level to it down to 0, and the walk
        read noise as a crossing at 7e-155 (#1690). None where the
        searches' likelihood is not the distribution's own
        (``plain_likelihood``)."""
        if onp.size(params) != 4 or not plain_likelihood(
            self, neg_ll, params, data
        ):
            return {}
        limit = self._gg_fit(data)
        return {} if limit is None else {(3, -1.0): float(limit._neg_ll)}

    @staticmethod
    def _gg_fit(data: Any) -> Any:
        """The generalised gamma fitted to ``data``, ``None`` where it is
        refused or has no likelihood."""
        from surpyval.univariate.parametric import GeneralizedGamma

        try:
            with _to_compare(data), onp.errstate(all="ignore"):
                limit = GeneralizedGamma._fit_from_surpyval_data(
                    data, how="MLE"
                )
        except (ValueError, RuntimeError, ArithmeticError):
            return None
        found = float(getattr(limit, "_neg_ll", onp.nan))
        return limit if onp.isfinite(found) else None

    #: Above this P a fit is on the ridge to the limit as P runs to
    #: infinity (``_lr_limit_nlls``), where, as at the generalised gamma
    #: edge, the Wald standard errors are no scale for a search.
    _RIDGE_P = 1e3

    def _at_an_edge(self, P: float) -> bool:
        """Whether a fit's P is at the generalised gamma edge or on the
        ridge to the limit as P runs to infinity."""
        return bool(P < self._GG_EDGE_P or P > self._RIDGE_P)

    def _lr_search_sd(self, theta: Any, free: list, sd: Any) -> Any:
        """The likelihood-ratio searches' scale (``_wald_sd``), with those
        of log sigma and log P held to at most 1 where the fit is at an
        edge (``_at_an_edge``): there the likelihood is flat along the
        edge and the Wald standard errors run to thousands, so a search's
        first step went far off the profile's minimum (a sigma profile
        deviance of 4.67 where it is 2.99)."""
        sd = onp.array(sd, dtype=float)
        if self._at_an_edge(float(theta[3])):
            for j in (1, 3):
                if j in free:
                    k = free.index(j)
                    sd[k] = min(sd[k], 1.0)
        return sd

    def _lr_profile_starts(self, model: Any, theta: Any, idx: int) -> list:
        """Starts for a profile's search (``_profile_neg_ll``) besides the
        fit, where the fit is at an edge (``_at_an_edge``): the
        generalised gamma fitted to the same data, with P = 1, and the
        profiled parameter at its value. From the fit a search stays on
        the edge, where the likelihood is flat, and profiles the edge's
        model instead of the family."""
        if not self._at_an_edge(float(model.params[3])):
            return []
        kept = model.__dict__.get("_lr_gg_start")
        if kept is None or kept[0] is not model.surv_data:
            from surpyval.univariate.parametric import GeneralizedGamma

            gg = None
            try:
                with (
                    _to_compare(model.surv_data),
                    onp.errstate(all="ignore"),
                ):
                    fit = GeneralizedGamma._fit_from_surpyval_data(
                        model.surv_data, how="MLE"
                    )
                gg = onp.r_[onp.asarray(fit.params, dtype=float), 1.0]
                if not onp.all(onp.isfinite(gg)):
                    gg = None
            except (ValueError, RuntimeError):
                gg = None
            kept = (model.surv_data, gg)
            model.__dict__["_lr_gg_start"] = kept
        if kept[1] is None:
            return []
        out = onp.array(kept[1], dtype=float)
        out[idx] = theta[idx]
        return [out]

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if offset:
            return self._offset_seed(data)
        # The generalised gamma fitted to the data, with a small P: the
        # member of the family nearest to it.
        from surpyval.univariate.parametric import GeneralizedGamma

        # (what that fit has to say of its own maximum is not of this one)
        with (
            quiet_maximum_warnings(),
            estimates_only(),
            onp.errstate(all="ignore"),
        ):
            gg = GeneralizedGamma._fit_from_surpyval_data(data, how="MLE")
        mu, sigma, Q = (float(v) for v in gg.params)
        if not (onp.isfinite(mu) and sigma > 0 and onp.isfinite(Q)):
            log_x = onp.log(onp.asarray(data.x, dtype=float))
            log_x = log_x[onp.isfinite(log_x)]
            mu = float(onp.mean(log_x)) if log_x.size else 0.0
            sigma = float(onp.std(log_x)) if log_x.size > 1 else 1.0
            sigma, Q = (sigma if sigma > 0 else 1.0), 0.0
        return onp.array([mu, sigma, Q, 0.1])

    #: Past this |Q| a generalised gamma is a law that begins or ends at
    #: one time (a fit with a maximum has a Q of a few units).
    _SPIKE_Q = 100.0

    def _initial_guess(
        self,
        data: SurpyvalData,
        offset: bool,
        zi: bool,
        lfp: bool,
        heuristic: str,
        how: str = "MLE",
    ) -> npt.NDArray:
        """The start of every family, from a copy of the data with each left
        or interval censored row at one time and no truncation; but where
        the generalised gamma ran off on that copy (``_SPIKE_Q``), from the
        one fitted to the data as they are.

        Rows below one detection limit all go to the limit on the copy, and
        the generalised gamma runs off to a spike there. With 36 of 99 rows
        so, the search started 359 below the best member's log-likelihood,
        and ended 11 below it, on its way to a limit. On 200 random samples
        of the kind it ran off on 173, and 168 of those fits ended lower
        than from this start."""
        init = super()._initial_guess(data, offset, zi, lfp, heuristic, how)
        if offset or not abs(init[2]) > self._SPIKE_Q:
            return init
        x, c = onp.asarray(data.x, dtype=float), onp.asarray(data.c)
        truncated = onp.any(data.tl > 0) or onp.any(onp.isfinite(data.tr))
        if not truncated and not onp.any((c == -1) | (c == 2)):
            # (the copy is the data)
            return init
        # (with zero inflation, the zeros are not this distribution's)
        upper = x if x.ndim == 1 else x[:, 1]
        try:
            init[:4] = self._parameter_initialiser(data[upper > 0])
        except (ValueError, RuntimeError, ArithmeticError):
            pass
        return init

    @staticmethod
    def _z(x: Numeric, mu: Boxable, sigma: Boxable, delta: Boxable) -> tuple:
        """``z = delta (ln x - mu) / sigma`` and ``x``, with the points at
        and below 0, and at infinity, replaced by 1 (for ``_edges``)."""
        np = numpy_for(x, mu, sigma, delta)
        x_pos = positive_or_one(x)
        if onp.any(onp.isposinf(getval(x_pos))):
            x_pos = np.where(np.isinf(x_pos), 1.0, x_pos)
        return delta * (np.log(x_pos) - mu) / sigma, x_pos

    @staticmethod
    def _edges(x: Numeric, inside: Boxable, at_zero: Any, at_inf: Any) -> Any:
        """``inside`` in the support, its limits at x = 0 and x = inf."""
        out = on_support(x, inside, at_zero)
        if onp.any(onp.isposinf(onp.asarray(getval(x), dtype=float))):
            out = np.where(np.isposinf(x), at_inf + np.zeros_like(out), out)
        return out

    def _tails(
        self, x: Numeric, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> tuple:
        r"""``(ln S, ln F)``: the logs of the two tails of the beta
        variable :math:`B`, at :math:`B` and its complement :math:`1 - B =
        s_2 / (s_2 + s_1 e^z)`, each computed from logs so neither rounds
        (:math:`\ln B = -\operatorname{softplus}(-(z + \ln(s_1/s_2)))`)."""
        np = numpy_for(x, mu, sigma, Q, P)
        delta, s1, s2 = _shapes(Q, P)
        z, _ = self._z(x, mu, sigma, delta)
        v = z + np.log(s1) - np.log(s2)
        with onp.errstate(over="ignore", under="ignore"):
            b = np.exp(-softplus(-v))
            one_minus_b = np.exp(-softplus(v))
        # F = I_B(s1, s2) and S = I_{1-B}(s2, s1), each from whichever of
        # B and 1 - B is at most 1/2: the incomplete beta near an argument
        # of 1 works from its complement, which has rounded (F at 0.999
        # was 7e-6 off where s2 = 0.2), so the other tail is the
        # complement of the one computed directly.
        small_b = v <= 0.0
        # Where the series below takes over (|v| > _FAR_V), the direct
        # forms are evaluated at a harmless 0.25 instead: there B or 1 - B
        # underflows, and their gradient would be nan, which the masks
        # below would carry into every derivative.
        far = np.abs(v) > _FAR_V
        b_in = np.where(small_b & ~far, b, 0.25)
        c_in = np.where(small_b | far, 0.25, one_minus_b)
        if np is onp:
            # (without a gradient, each only at its own rows)
            direct_f = _where_asked(small_b & ~far, s1, s2, b_in)
            direct_s = _where_asked(~(small_b | far), s2, s1, c_in)
        else:
            direct_f = abetaincln(s1, s2, b_in)
            direct_s = abetaincln(s2, s1, c_in)
        if np.any(far):
            # and their complements from a log of -1, not of a tail that
            # may round to 0 at extreme shapes
            direct_f = np.where(far, -1.0, direct_f)
            direct_s = np.where(far, -1.0, direct_s)
        from_f = log1mexp(-direct_f, np.log(-direct_f))[0]
        from_s = log1mexp(-direct_s, np.log(-direct_s))[0]
        log_f = np.where(small_b, direct_f, from_s)
        log_s = np.where(small_b, from_f, direct_s)
        # Far out, where B (or 1 - B) underflows, the series of the
        # incomplete beta to its first term in logs, I_y(a, b) = y^a /
        # (a B(a, b)) (1 + O(y)), with ln y = -softplus(-v) (or
        # -softplus(v)) itself finite: the lower and the power-law upper
        # tail keep falling instead of stopping at -inf.
        if np.any(far):
            v_far = np.where(far, v, 2.0 * _FAR_V)
            lead = -betaln_accurate(s1, s2)
            log_b, log_c = -softplus(-v_far), -softplus(v_far)
            tail_f = s1 * log_b - np.log(s1) + lead
            tail_s = s2 * log_c - np.log(s2) + lead
            tail_f = _next_to_one(tail_f, s1, s2, log_b)
            tail_s = _next_to_one(tail_s, s2, s1, log_c)
            low = far & (v < 0)
            high = far & (v > 0)
            # and the other tail is 1 minus it, in logs: about -F (or
            # -S), not 0 (log_sf was 0 where F was 1e-300); each formed
            # only on its own rows (from -1 elsewhere), so that no nan
            # reaches a gradient
            r_s = -np.where(high, tail_s, -1.0)
            r_f = -np.where(low, tail_f, -1.0)
            near_f = log1mexp(r_s, np.log(r_s))[0]
            near_s = log1mexp(r_f, np.log(r_f))[0]
            log_f = np.where(low, tail_f, np.where(high, near_f, log_f))
            log_s = np.where(high, tail_s, np.where(low, near_s, log_s))
        return log_s, log_f

    # The functions at 50 digits for the check of a far likelihood-ratio
    # root (``_likelihood_ratio.precision``; P's sides run to the
    # generalised gamma, sigma to 0, #1690). The shapes as ``_shapes``
    # takes them, the larger from their product, and F = I_x(s1, s2), S =
    # I_y(s2, s1) with y = s2 / (s2 + s1 e^z) and x its complement.
    @staticmethod
    def _mp_parts(x: Any, mu: Any, sigma: Any, Q: Any, P: Any) -> tuple:
        from surpyval._likelihood_ratio.precision import mpmath

        tmp = Q * Q + 2 * P
        delta = mpmath.sqrt(tmp)
        s_small = 2 / (tmp + abs(Q) * delta)
        s_large = 2 / (P * tmp) / s_small
        s1, s2 = (s_small, s_large) if Q >= 0 else (s_large, s_small)
        z = delta * (mpmath.log(x) - mu) / sigma
        return delta, s1, s2, z

    @staticmethod
    def _mp_shape(P: Any) -> tuple:
        """``P`` for the functions, and the digits to work in besides those
        of the answer. The larger shape is about ``1 / P``, and 1 added to it
        must not round. Below the last digit of the answer the family is the
        generalised gamma, and a larger ``P`` there gives it in fewer."""
        from surpyval._likelihood_ratio.precision import mpmath

        P = max(P, mpmath.mpf(10) ** -(mpmath.mp.dps + 10))
        return P, 25 + max(0, int(mpmath.ceil(-mpmath.log10(P))))

    @classmethod
    def _mp_log_df(cls, x: Any, mu: Any, sigma: Any, Q: Any, P: Any) -> Any:
        from surpyval._likelihood_ratio.precision import mpmath

        P, more = cls._mp_shape(P)
        with mpmath.extradps(more):
            delta, s1, s2, z = cls._mp_parts(x, mu, sigma, Q, P)
            v = z + mpmath.log(s1) - mpmath.log(s2)
            # s1 v - (s1 + s2) log(1 + e^v), which is -s2 v at a huge v
            if mp_beyond(v):
                powers = -s2 * v if v > 0 else s1 * v
            else:
                powers = s1 * v - (s1 + s2) * mpmath.log1p(mpmath.exp(v))
            value = (
                mpmath.log(delta)
                - mpmath.log(sigma)
                - mpmath.log(x)
                + powers
                - _mp_log_beta(s1, s2)
            )
        return mp_log_value(+value)

    @classmethod
    def _mp_tails(cls, x: Any, mu: Any, sigma: Any, Q: Any, P: Any) -> tuple:
        """The logs of F and S at 50 digits."""
        from surpyval._likelihood_ratio.precision import mpmath

        digits = mpmath.mp.dps + 10
        P, more = cls._mp_shape(P)

        with mpmath.extradps(more):
            _, s1, s2, z = cls._mp_parts(x, mu, sigma, Q, P)
            v = z + mpmath.log(s1) - mpmath.log(s2)
            far = mp_beyond(v)
            if far:
                # y = 1 / (1 + e^v), or x = 1 - y, is e^-|v|, and the tail
                # in it is its first term, y^s2 / (s2 B) or x^s1 / (s1 B)
                small = s2 if v > 0 else s1
                tail = mp_log_value(
                    -small * abs(v) - mpmath.log(small) - _mp_log_beta(s1, s2)
                )
                other = mpmath.log1p(-mp_exp(tail))
                logs = (other, tail) if v > 0 else (tail, other)
        if far:
            return +logs[0], +logs[1]

        def parts() -> tuple:
            _, s1, s2, z = cls._mp_parts(x, mu, sigma, Q, P)
            odds = s1 * mpmath.exp(z) / s2
            return s1, s2, odds / (1 + odds), 1 / (1 + odds)

        with mpmath.extradps(more):
            s1, s2, failed, left = parts()
            terms = min(failed, left) * (s1 + s2)
            summed = terms <= _MP_MOST_TERMS
            # The tail that is summed, or else the smaller one
            lower = failed <= left if summed else failed * s2 <= left * s1
        # (what is left of 1 can be as small as exp(-terms))
        kept = int(terms / 2) if summed else 0
        with mpmath.extradps(more + kept):
            s1, s2, failed, left = parts()
            tail = _mp_log_beta_sum if summed else _mp_log_beta_integral
            if lower:
                log_f = tail(s1, s2, failed, left, digits + kept)
                log_s = mpmath.log1p(-mp_exp(log_f))
            else:
                log_s = tail(s2, s1, left, failed, digits + kept)
                log_f = mpmath.log1p(-mp_exp(log_s))
        return mp_log_value(+log_f), mp_log_value(+log_s)

    @classmethod
    def _mp_log_sf(cls, x: Any, mu: Any, sigma: Any, Q: Any, P: Any) -> Any:
        return cls._mp_tails(x, mu, sigma, Q, P)[1]

    @classmethod
    def _mp_log_ff(cls, x: Any, mu: Any, sigma: Any, Q: Any, P: Any) -> Any:
        return cls._mp_tails(x, mu, sigma, Q, P)[0]

    @staticmethod
    def _or_limit(
        name: str, x: Any, shapes: tuple, past: float, own: Any
    ) -> Boxable:
        """``own(P)``, and the generalised gamma's function ``name`` at
        ``x`` next to that limit (``_next_to_the_limit``); ``shapes`` is
        ``(mu, sigma, Q, P)``."""
        *gg, P = shapes
        with onp.errstate(all="ignore"):
            _, s1, s2 = _shapes(getval(gg[2]), getval(P))
            shapes_now = getval(s1), getval(s2), getval(P)
            near = _next_to_the_limit(*shapes_now, past)
        if not onp.any(near):
            return own(P)
        from surpyval.univariate.parametric import GeneralizedGamma

        limit = getattr(GeneralizedGamma, name)(x, *gg)
        if onp.all(near):
            # (at the shape of P too, which the limit has none of)
            return np.where(near, limit, limit) if onp.ndim(near) else limit
        return np.where(near, limit, own(np.where(near, 1.0, P)))

    def log_sf(
        self, x: Numeric, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        def own(P: Boxable) -> Boxable:
            tail = self._tails(x, mu, sigma, Q, P)[0]
            return self._edges(x, tail, 0.0, -np.inf)

        return self._or_limit(
            "log_sf", x, (mu, sigma, Q, P), _LARGE_TAILS, own
        )

    def log_ff(
        self, x: Numeric, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        def own(P: Boxable) -> Boxable:
            tail = self._tails(x, mu, sigma, Q, P)[1]
            return self._edges(x, tail, -np.inf, 0.0)

        return self._or_limit(
            "log_ff", x, (mu, sigma, Q, P), _LARGE_TAILS, own
        )

    def log_df(
        self, x: Numeric, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        def own(P: Boxable) -> Boxable:
            return self._own_log_df(x, mu, sigma, Q, P)

        return self._or_limit("log_df", x, (mu, sigma, Q, P), _LARGE_DF, own)

    def _own_log_df(
        self, x: Numeric, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        # ln delta - ln(sigma x) + s1 v - (s1 + s2) softplus(v) - ln B(s1,s2)
        # with v = z + ln(s1 / s2), the middle as -s1 softplus(-v) - s2
        # softplus(v): the same, since softplus(v) - v = softplus(-v), but
        # without s1 v and s1 softplus(v) cancelling far out (they lost 3
        # digits at s1 = 200, v = 24)
        np = numpy_for(x, mu, sigma, Q, P)
        delta, s1, s2 = _shapes(Q, P)
        z, x_pos = self._z(x, mu, sigma, delta)
        v = z + np.log(s1) - np.log(s2)
        inside = (
            np.log(delta)
            - np.log(sigma)
            - np.log(x_pos)
            - s1 * softplus(-v)
            - s2 * softplus(v)
            - betaln_accurate(s1, s2)
        )
        return self._edges(
            x,
            inside,
            lambda: self._log_df_at_zero(sigma, delta, s1, mu, s2),
            -np.inf,
        )

    def sf(
        self,
        x: Numeric,
        mu: Boxable,
        sigma: Boxable,
        Q: Boxable,
        P: Boxable,
    ) -> Boxable:
        r"""

        Survival (or reliability) function for the GeneralizedF
        distribution, :math:`R(x) = I_{1-B}(s_2, s_1)` with :math:`1 - B =
        s_2 / (s_2 + s_1 e^{z})`.

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            location of the log time for the GeneralizedF distribution
        sigma : numpy array or scalar
            scale of the log time for the GeneralizedF distribution
        Q : numpy array or scalar
            first shape parameter for the GeneralizedF distribution
        P : numpy array or scalar
            second shape parameter for the GeneralizedF distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GeneralizedF
        >>> x = np.array([1, 2, 5, 10])
        >>> GeneralizedF.sf(x, 1.5, 0.6, 0.5, 1.0)
        array([0.93645073, 0.80655108, 0.36929061, 0.08189491])
        """
        return np.exp(self.log_sf(x, mu, sigma, Q, P))

    def ff(
        self,
        x: Numeric,
        mu: Boxable,
        sigma: Boxable,
        Q: Boxable,
        P: Boxable,
    ) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the GeneralizedF
        distribution, :math:`F(x) = I_{B}(s_1, s_2)`.

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            location of the log time for the GeneralizedF distribution
        sigma : numpy array or scalar
            scale of the log time for the GeneralizedF distribution
        Q : numpy array or scalar
            first shape parameter for the GeneralizedF distribution
        P : numpy array or scalar
            second shape parameter for the GeneralizedF distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GeneralizedF
        >>> x = np.array([1, 2, 5, 10])
        >>> GeneralizedF.ff(x, 1.5, 0.6, 0.5, 1.0)
        array([0.06354927, 0.19344892, 0.63070939, 0.91810509])
        """
        return np.exp(self.log_ff(x, mu, sigma, Q, P))

    def df(
        self,
        x: Numeric,
        mu: Boxable,
        sigma: Boxable,
        Q: Boxable,
        P: Boxable,
    ) -> Boxable:
        r"""

        Density function for the GeneralizedF distribution:

        .. math::
            f(x) = \frac{\delta\, (s_1/s_2)^{s_1} e^{s_1 z}}{\sigma x\,
            B(s_1, s_2) \left(1 + s_1 e^{z} / s_2\right)^{s_1 + s_2}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            location of the log time for the GeneralizedF distribution
        sigma : numpy array or scalar
            scale of the log time for the GeneralizedF distribution
        Q : numpy array or scalar
            first shape parameter for the GeneralizedF distribution
        P : numpy array or scalar
            second shape parameter for the GeneralizedF distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GeneralizedF
        >>> x = np.array([1, 2, 5, 10])
        >>> GeneralizedF.df(x, 1.5, 0.6, 0.5, 1.0)
        array([0.10443958, 0.14920015, 0.11380869, 0.02228852])
        """
        return np.exp(self.log_df(x, mu, sigma, Q, P))

    def hf(
        self,
        x: Numeric,
        mu: Boxable,
        sigma: Boxable,
        Q: Boxable,
        P: Boxable,
    ) -> Boxable:
        r"""

        Instantaneous hazard rate for the GeneralizedF distribution,
        :math:`h(x) = f(x)/R(x)`.

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            location of the log time for the GeneralizedF distribution
        sigma : numpy array or scalar
            scale of the log time for the GeneralizedF distribution
        Q : numpy array or scalar
            first shape parameter for the GeneralizedF distribution
        P : numpy array or scalar
            second shape parameter for the GeneralizedF distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GeneralizedF
        >>> x = np.array([1, 2, 5, 10])
        >>> GeneralizedF.hf(x, 1.5, 0.6, 0.5, 1.0)
        array([0.11152704, 0.18498537, 0.30818191, 0.27215999])
        """
        # inside the support ln f - ln S; at 0 the density, at inf 0 (the
        # upper tail is a power of x, so the hazard falls like 1 / x)
        delta, s1, s2 = _shapes(Q, P)
        z, x_pos = self._z(x, mu, sigma, delta)
        inside = np.exp(
            self.log_df(x_pos, mu, sigma, Q, P)
            - self.log_sf(x_pos, mu, sigma, Q, P)
        )
        at_zero = np.exp(self._log_df_at_zero(sigma, delta, s1, mu, s2))
        return self._edges(x, inside, at_zero, 0.0)

    @staticmethod
    def _log_df_at_zero(
        sigma: Boxable,
        delta: Boxable,
        s1: Boxable,
        mu: Boxable = 0.0,
        s2: Boxable = 1.0,
    ) -> Boxable:
        r"""The log density's limit at x = 0, where it behaves like
        :math:`c\,x^{\delta s_1/\sigma - 1}`: -inf, :math:`\ln c` or inf
        as the power is above, at or below 0."""
        log_c = (
            np.log(delta)
            - np.log(sigma)
            + s1 * (np.log(s1) - np.log(s2) - delta * mu / sigma)
            - betaln_accurate(s1, s2)
        )
        return power_at_zero(delta * s1 / sigma - 1.0, log_c)[1]

    def Hf(
        self,
        x: Numeric,
        mu: Boxable,
        sigma: Boxable,
        Q: Boxable,
        P: Boxable,
    ) -> Boxable:
        r"""

        Cumulative hazard rate for the GeneralizedF distribution,
        :math:`H(x) = -\ln R(x)`.

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            location of the log time for the GeneralizedF distribution
        sigma : numpy array or scalar
            scale of the log time for the GeneralizedF distribution
        Q : numpy array or scalar
            first shape parameter for the GeneralizedF distribution
        P : numpy array or scalar
            second shape parameter for the GeneralizedF distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GeneralizedF
        >>> x = np.array([1, 2, 5, 10])
        >>> GeneralizedF.Hf(x, 1.5, 0.6, 0.5, 1.0)
        array([0.06565837, 0.21498805, 0.99617137, 2.50231844])
        """
        return -self.log_sf(x, mu, sigma, Q, P)

    def _from_beta(
        self, b: Any, one_minus_b: Any, mu: Any, sigma: Any, Q: Any, P: Any
    ) -> Any:
        delta, s1, s2 = (onp.asarray(v, dtype=float) for v in _shapes(Q, P))
        with onp.errstate(divide="ignore", over="ignore"):
            # e^z = s2 B / (s1 (1 - B))
            z = onp.log(b) - onp.log(one_minus_b) + onp.log(s2 / s1)
            return onp.exp(mu + sigma * z / delta)

    def _start(
        self, p: Any, s: Any, mu: Any, sigma: Any, Q: Any, P: Any
    ) -> Any:
        """A start for the solver: the inverse incomplete beta."""
        delta, s1, s2 = (onp.asarray(v, dtype=float) for v in _shapes(Q, P))
        with onp.errstate(all="ignore"):
            lower = p <= s
            # B = s1 e^z / (s1 e^z + s2) is Beta(s1, s2); its upper tail is
            # 1 - B, Beta(s2, s1)
            b = onp.where(lower, betaincinv(s1, s2, p), 1.0)
            c = onp.where(lower, 1.0 - b, betaincinv(s2, s1, s))
            b = onp.where(lower, b, 1.0 - c)
            start = self._from_beta(b, c, mu, sigma, Q, P)
            near = _next_to_the_limit(s1, s2, P, _LARGE_TAILS)
        if not onp.any(near):
            return start
        from surpyval.univariate.parametric import GeneralizedGamma

        limit = onp.where(
            lower,
            GeneralizedGamma.qf(p, mu, sigma, Q),
            GeneralizedGamma.isf(s, mu, sigma, Q),
        )
        return onp.where(near, limit, start)

    def qf(
        self, u: Numeric, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        r"""

        Quantile function for the GeneralizedF distribution: the inverse
        incomplete beta function for a start, refined by Newton's method
        on the log of the smaller tail, so that it inverts ``ff`` (and
        ``isf`` inverts ``sf``) to about 1e-14 in both tails.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GeneralizedF
        >>> GeneralizedF.qf(np.array([.1, .5, .9]), 1.5, 0.6, 0.5, 1.0)
        array([1.31990576, 3.98399262, 9.2803683 ])
        """
        u, *values = broadcast_values(u, mu, sigma, Q, P)
        params = tuple(values)
        start = self._start(u, 1.0 - u, *params)
        return solve_log_tails(self, u, 1.0 - u, params, start)

    def isf(
        self, s: Numeric, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``, from ``s`` itself.

        Examples
        --------
        >>> from surpyval import GeneralizedF
        >>> GeneralizedF.isf([0.5, 1e-300], 1.5, 0.6, 0.5, 1.0)
        array([3.98399262e+00, 5.12416026e+90])
        """
        s, *values = broadcast_values(s, mu, sigma, Q, P)
        params = tuple(values)
        start = self._start(1.0 - s, s, *params)
        return solve_log_tails(self, 1.0 - s, s, params, start)

    def moment(
        self, m: int, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        r"""
        The ``m``-th raw moment, with :math:`k = m\sigma/\delta`:

        .. math::
            E[X^m] = e^{m\mu} \left(\frac{s_2}{s_1}\right)^{k}
            \frac{B(s_1 + k, s_2 - k)}{B(s_1, s_2)},

        infinite unless :math:`s_2 > k`: the upper tail falls as a power of
        x, so only the moments below it exist.

        Examples
        --------
        >>> from surpyval import GeneralizedF
        >>> round(float(GeneralizedF.moment(2, 1.5, 0.6, 0.5, 1.0)), 6)
        42.633576
        """

        def own(P: Boxable) -> Boxable:
            return self._own_moment(m, mu, sigma, Q, P)

        return self._or_limit("moment", m, (mu, sigma, Q, P), _LARGE_DF, own)

    @staticmethod
    def _own_moment(
        m: int, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        delta, s1, s2 = _shapes(Q, P)
        k = m * sigma / delta
        exists = s2 > k
        k_ok = np.where(exists, k, 0.0)
        log_e = (
            m * mu
            + k_ok * (np.log(s2) - np.log(s1))
            + betaln_accurate(s1 + k_ok, s2 - k_ok)
            - betaln_accurate(s1, s2)
        )
        return np.where(exists, np.exp(log_e), np.inf)

    def mean(
        self, mu: Boxable, sigma: Boxable, Q: Boxable, P: Boxable
    ) -> Boxable:
        r"""The mean, the first moment (see :meth:`moment`); infinite where
        the upper tail is too heavy.

        Examples
        --------
        >>> from surpyval import GeneralizedF
        >>> round(float(GeneralizedF.mean(1.5, 0.6, 0.5, 1.0)), 6)
        4.926465
        """
        return self.moment(1, mu, sigma, Q, P)

    def _mrl_inside(self, x: Any, *params: Any) -> Any:
        """By one fixed rule on the density (``_generalized_f_life``), and
        by the integral of the survival function where that has no
        value."""
        mu, sigma, Q, P = params
        delta, s1, s2 = (float(v) for v in _shapes(Q, P))
        if _next_to_the_limit(s1, s2, P, onp.inf):
            from surpyval.univariate.parametric import GeneralizedGamma

            return GeneralizedGamma._mrl_inside(x, mu, sigma, Q)
        out = onp.array(
            [mean_residual_life(t, mu, sigma, delta, s1, s2) for t in x]
        )
        rest = ~onp.isfinite(out)
        if rest.any():
            out[rest] = super()._mrl_inside(x[rest], *params)
        return out

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return np.log(x)

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mu, sigma, Q, P = (float(getval(p)) for p in params[-4:])
        q = self.qf(onp.asarray(y, dtype=float), 0.0, 1.0, Q, P)
        with onp.errstate(divide="ignore"):
            return onp.log(q)

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mu, sigma, Q, P = (float(getval(p)) for p in params[-4:])
        return self.ff(onp.exp(onp.asarray(y, dtype=float)), 0.0, 1.0, Q, P)


GeneralizedF: GeneralizedF_ = GeneralizedF_("GeneralizedF")
