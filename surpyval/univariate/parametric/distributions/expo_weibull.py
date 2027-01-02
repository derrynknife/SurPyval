from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd.extend import defvjp_argnums, primitive
from autograd.numpy.numpy_vjps import unbroadcast_f
from autograd.tracer import isbox

import surpyval.utils.boxed_numpy as np
from surpyval.univariate import parametric as para
from surpyval.univariate.parametric.distributions._mp_limits import (
    mp_exp,
    mp_log_value,
)
from surpyval.univariate.parametric.fitters.mpp import starting_point
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    estimates_only_active,
    warn_local_maximum,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

from .._moments import gamma_variance
from .._weighted import searched_neg_ll
from .gumbel_lev import GumbelLEV, GumbelLEV_

# ln 2: log(1 - e^-r) is taken as log1p(-e^-r) above it and as
# log(-expm1(-r)) below it, each exact on its own side.
_LN2 = float(np.log(2.0))
# Below this log r, log(1 - e^-r) = log r - r / 2 to double precision (the
# next term is r^2 / 24), and it stays finite after r itself underflows.
_LOG_SMALL = -20.0
# Above this t, e^-t < 5e-18 and -log(1 - e^-t) = e^-t (1 + e^-t / 2 ...)
# is e^-t to double precision, so its log is -t, which stays finite after
# e^-t underflows.
_T_LARGE = 40.0


def _log1mexp(
    r: Boxable, log_r: Boxable, xp: Any = np
) -> tuple[Boxable, Boxable]:
    r"""
    :math:`\log(1 - e^{-r})` for :math:`r \geq 0`, and
    :math:`\log((1 - e^{-r}) / r)`, from :math:`r` and :math:`\log r`.

    Each ``np.where`` branch sees only arguments it is exact and finite
    on, so neither the values nor autograd's gradients of the branch not
    taken can be NaN. ``xp`` is the numpy that computes them: plain
    ``numpy`` where nothing is traced (see ``_raw_or_traced``).
    """
    small = log_r < _LOG_SMALL
    r_mid = xp.where(small, 1.0, r)
    mid = xp.where(
        r_mid > _LN2,
        xp.log1p(-xp.exp(-r_mid)),
        xp.log(-xp.expm1(-r_mid)),
    )
    log_r_mid = xp.where(small, 0.0, log_r)
    log_r_small = xp.where(small, log_r, _LOG_SMALL)
    half_r = xp.exp(log_r_small) / 2.0
    value = xp.where(small, log_r_small - half_r, mid)
    ratio = xp.where(small, -half_r, mid - log_r_mid)
    return value, ratio


def _log_neg_log1mexp(t: Boxable, log_g: Boxable, xp: Any = np) -> Boxable:
    r"""
    :math:`\log(-\log(1 - e^{-t}))` given :math:`\log(1 - e^{-t})`: the
    log of the right tail's :math:`-\log F^{1/\mu}`, which is
    :math:`-t` once :math:`e^{-t}` is below double precision.
    """
    large = t > _T_LARGE
    neg_log_g = xp.where(large, 1.0, -log_g)
    t_large = xp.where(large, t, _T_LARGE)
    return xp.where(large, -t_large, xp.log(neg_log_g))


def _tanh_sinh_nodes(
    h: float, z_max: float
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""
    The tanh-sinh rule for :math:`\int_0^1 f(p)\, dp`: with
    :math:`y = \pi \sinh z` and :math:`p = 1 / (1 + e^{-y})`, the
    trapezoidal rule of step ``h`` in ``z`` over :math:`[-z_{max},
    z_{max}]`. Returns the log of each node's weight,
    :math:`\ln(h\, dp/dz) = \ln(h \pi \cosh z\, p (1 - p))`, and
    :math:`\ln(-\ln p)`, both from ``y`` so that neither rounds where
    :math:`p` or :math:`1 - p` does: :math:`1 - p` is :math:`10^{-454}`
    at the last node.
    """
    z = h * np.arange(-round(z_max / h), round(z_max / h) + 1)
    y = np.pi * np.sinh(z)
    # ln p = -ln(1 + e^-y) and ln(1 - p) = -ln(1 + e^y)
    neg_log_p = np.logaddexp(0.0, -y)
    log_weight = (
        np.log(h * np.pi * np.cosh(z)) - neg_log_p - np.logaddexp(0.0, y)
    )
    # ln(-ln p) is -y to double precision once e^-y underflows
    far = y > 700.0
    log_neg_log_p = np.where(far, -y, np.log(np.where(far, 1.0, neg_log_p)))
    return log_weight, log_neg_log_p


# The tanh-sinh rule of ``_log_t_power_expectation``. Against 25-digit
# references (mpmath) over beta from 0.05 to 1e8, mu from 1e-3 to 1e6 and
# moments 1 to 4, a step of 1/16 is within 1.2e-11 and 1/24 within 2e-14
# (rounding); 1/32 keeps that margin. 6.5 reaches 1 - p = 1e-454, past
# where the rule's terms underflow for any moment that is finite.
_TS_LOG_WEIGHT, _TS_LOG_NEG_LOG_P = _tanh_sinh_nodes(1.0 / 32.0, 6.5)


def _log_t_power_expectation(
    s: npt.ArrayLike, mu: npt.ArrayLike
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""
    :math:`E[T^{s}]` for :math:`T = (X/\alpha)^{\beta}`, whose density
    :math:`\mu (1 - e^{-t})^{\mu - 1} e^{-t}` is free of :math:`\alpha`
    and :math:`\beta`, elementwise over ``s`` and ``mu``.

    It is :math:`\int_0^1 Q(p)^{s}\, dp` with
    :math:`Q(p) = -\ln(1 - p^{1/\mu})` the quantile of :math:`T`: over
    the probability the mass is spread evenly whatever :math:`\mu` and
    :math:`s`, and what is left at the ends is a power of :math:`p` at 0
    and of :math:`-\ln(1 - p)` at 1, which a tanh-sinh rule integrates to
    double precision with a few hundred fixed nodes (``_TS_LOG_WEIGHT``),
    for every parameter set at once. ``quad`` over ``t`` took 9 million
    calls of a Python integrand in one method-of-moments fit (#586), was
    off by up to 1.4e-9 at :math:`\mu = 0.01` and overflowed a Python
    float for :math:`s` near 80 (:math:`\beta = 0.05`).

    The terms are taken on the log scale, :math:`\ln Q` from
    :math:`r = -\ln p / \mu` as ``_log_forms`` takes the survival
    function's: :math:`p^{1/\mu}` underflows long before
    :math:`Q(p)^{s}` does (:math:`\mu = 10^{-3}`), and in the right tail
    :math:`Q` is carried by :math:`\ln(-\ln p)` after :math:`1 - p`
    rounds to 0.

    Given as ``(top, total)``, the expectation being ``exp(top) * total``:
    it can overflow where a moment, :math:`\alpha^{m}` times it, does not.
    """
    # the nodes along a last axis
    s_n = np.asarray(s, dtype=float)[..., None]
    mu_n = np.asarray(mu, dtype=float)[..., None]
    with np.errstate(all="ignore"):
        log_r = _TS_LOG_NEG_LOG_P - np.log(mu_n)
        r = np.exp(log_r)
        # ln(1 - p^(1/mu)) = ln(1 - e^-r), then ln Q = ln(-that)
        log_q = _log_neg_log1mexp(r, _log1mexp(r, log_r)[0])
        terms = s_n * log_q + _TS_LOG_WEIGHT
        top = np.max(terms, axis=-1, keepdims=True)
        top = np.where(np.isfinite(top), top, 0.0)
        total = np.sum(np.exp(terms - top), axis=-1)
    return top[..., 0], total


def _log_forms(
    x: Numeric,
    alpha: Boxable,
    beta: Boxable,
    mu: Boxable,
    right: bool = True,
    xp: Any = np,
) -> dict[str, Boxable]:
    r"""
    The pieces every function is built from, each on the log scale so
    that none of them rounds to 0, 1 or inf before it has to.

    With :math:`t = (x/\alpha)^{\beta}` and
    :math:`g = 1 - e^{-t}` (so :math:`F = g^{\mu}`):

    - ``log_t`` is :math:`\beta(\ln x - \ln \alpha)`, which does not
      overflow where :math:`x/\alpha` does;
    - ``log_g`` is :math:`\ln g`, exact in the lower tail where
      :math:`1 - e^{-t}` is exactly 0 once :math:`t < 10^{-16}`;
    - ``ratio_g`` is :math:`\ln(g / t)`, so that the density's
      :math:`\ln t + (\mu - 1) \ln g` is taken as
      :math:`\mu \ln g - \ln(g / t)`: as written it is the
      difference of two terms of the size of :math:`\beta \ln(x /
      \alpha)`, which at :math:`\beta = 10^{20}` cancel to an error of
      :math:`10^4` (#472);
    - ``log_ff`` is :math:`\mu \ln g`;
    - ``log_nl`` is :math:`\ln(-\ln g)`, which is :math:`-t` in the
      right tail after :math:`e^{-t}` underflows, so that
      ``log_r`` :math:`= \ln \mu + \ln(-\ln g) = \ln(-\ln F)`
      stays finite there;
    - ``log_sf`` is :math:`\ln(1 - F) = \ln(1 - e^{-r})` with
      :math:`r = -\ln F`, and ``ratio_r`` is
      :math:`\ln((1 - e^{-r}) / r)`, which ``hf`` needs to cancel the
      :math:`e^{-t}` of the density against that of the survival
      function exactly rather than as a difference of two large logs.

    ``right=False`` stops at ``log_ff``, all that ``ff``, ``log_ff``
    and the density need. Points at or below 0, and at infinity, are
    evaluated at 1 (the caller replaces them), so that no branch of any
    ``np.where`` sees a log of 0, or the ``inf - inf`` of the log forms
    at ``x = inf`` (#561). ``xp`` as for ``_log1mexp``.
    """
    x_pos = xp.where((x > 0) & (x < xp.inf), x, 1.0)
    log_x = xp.log(x_pos)
    log_t = beta * (log_x - xp.log(alpha))
    with xp.errstate(over="ignore"):
        t = xp.exp(log_t)
    log_g, ratio_g = _log1mexp(t, log_t, xp)
    log_ff = mu * log_g
    out = {
        "log_x": log_x,
        "t": t,
        "log_g": log_g,
        "ratio_g": ratio_g,
        "log_ff": log_ff,
    }
    if not right:
        return out
    log_nl = _log_neg_log1mexp(t, log_g, xp)
    log_sf, ratio_r = _log1mexp(-log_ff, xp.log(mu) + log_nl, xp)
    out.update(log_nl=log_nl, log_sf=log_sf, ratio_r=ratio_r)
    return out


def _log_t_at(log_r: npt.NDArray) -> npt.NDArray:
    r""":math:`\ln t` where :math:`-\ln F = \mu e^{\ln r}`: the log of
    :math:`-\ln(1 - e^{-r})`."""
    r = onp.exp(log_r)
    return onp.asarray(_log_neg_log1mexp(r, _log1mexp(r, log_r, onp)[0], onp))


def restricted_mean(y: float, alpha: float, beta: float, mu: float) -> float:
    r"""
    :math:`\int_0^y S(u)\,du` for one time ``y > 0``. By parts it is
    :math:`y S(y) + \int_0^{F(y)} Q(p)\,dp`, and the integral over
    :math:`p = F(y) v` has the fixed tanh-sinh rule of
    ``_log_t_power_expectation``: one evaluation of 417 points in place of
    a quadrature's calls of ``sf`` (126 on an ordinary fit), which were
    nine tenths of the time of a likelihood-ratio bound (#2043). Every
    term is positive and at most ``y``.
    """
    with onp.errstate(all="ignore"):
        at = _log_forms(float(y), alpha, beta, mu, xp=onp)
        # -ln p / mu = -ln F(y) / mu - ln v / mu
        log_r = onp.logaddexp(at["log_nl"], _TS_LOG_NEG_LOG_P - onp.log(mu))
        log_x = onp.log(alpha) + _log_t_at(log_r) / beta
        below = onp.sum(onp.exp(log_x + _TS_LOG_WEIGHT))
        return float(y * onp.exp(at["log_sf"]) + onp.exp(at["log_ff"]) * below)


def residual_means(
    x: npt.NDArray, alpha: float, beta: float, mu: float
) -> npt.NDArray:
    r"""
    The mean residual lives at the times ``x > 0``, a 1-D array:
    :math:`\int_0^1 (Q_S(S(x) v) - x)\,dv`, with :math:`Q_S` the inverse
    of the survival function, by the rule of :func:`restricted_mean`. Each
    life past ``x`` is :math:`x (e^{\delta / \beta} - 1)`, with
    :math:`\delta` the rise of :math:`\ln t`, so it keeps its digits where
    it is short beside ``x``.
    """
    x = x[:, None]
    with onp.errstate(all="ignore"):
        at = _log_forms(x, alpha, beta, mu, xp=onp)
        # -ln s = -ln S(x) - ln v, and -ln F = -ln(1 - s)
        log_a = onp.logaddexp(onp.log(-at["log_sf"]), _TS_LOG_NEG_LOG_P)
        rise = _log_t_at(_log_t_at(log_a) - onp.log(mu))
        rise = rise - beta * (at["log_x"] - onp.log(alpha))
        # (far in the tail S is mu e^-t, so t rises by just -ln v)
        in_tail = onp.log1p(onp.exp(_TS_LOG_NEG_LOG_P) / at["t"])
        rise = onp.where(at["log_sf"] < -40.0, in_tail, rise) / beta
        beyond = onp.where(
            rise < 1.0,
            x * onp.expm1(rise),
            onp.exp(at["log_x"] + rise) - x,
        )
        return onp.sum(beyond * onp.exp(_TS_LOG_WEIGHT), axis=1)


#: ``_log_forms``, public for the renewal likelihoods' hand-written
#: derivatives (``surpyval.recurrent.renewal._derivatives``).
log_forms = _log_forms


def _support(
    x: Numeric,
    inside: Boxable,
    at_zero: Boxable,
    at_inf: Boxable,
    xp: Any = np,
) -> Boxable:
    """``inside`` for 0 < x < inf, ``at_zero`` at 0, ``at_inf`` at
    inf and NaN below 0."""
    # autograd's ``where`` does not unbroadcast its gradient, so a
    # parameter-dependent ``at_zero`` must have the full shape.
    at_zero = at_zero + xp.zeros_like(inside)
    at_inf = at_inf + xp.zeros_like(inside)
    inside = xp.where(x == xp.inf, at_inf, inside)
    out = xp.where(x > 0, inside, xp.where(x == 0, at_zero, xp.nan))
    # a scalar in, a scalar out (a 0-d where is an array)
    return out[()]


# The four functions the likelihood calls -- the density's log for an
# observed failure, the CDF and its log and the survival function's log
# for the censored, interval and truncated terms -- are autograd
# primitives with their derivatives in closed form (``_partials``). Traced
# through, each evaluation of the 60-row likelihood of #584 recorded
# about 1,300 operations (every branch of every ``np.where`` of the log
# forms), and autograd's bookkeeping was most of a 7-9 ms evaluation and
# gradient (#598). The values are computed as before, by the same code,
# in plain numpy: a primitive's value is never traced, and autograd's
# wrappers of the numpy functions cost more than the arithmetic on
# arrays of this size.


def _raw_or_traced(*args: Boxable) -> Any:
    """The numpy to compute with: ``autograd.numpy`` if any argument is
    traced (an autograd box), plain ``numpy`` otherwise."""
    return np if any(isbox(a) for a in args) else onp


def _log_ff_value(
    x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
) -> Boxable:
    p = _log_forms(x, alpha, beta, mu, right=False, xp=onp)
    return _support(x, p["log_ff"], -onp.inf, 0.0, onp)


def _ff_value(
    x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
) -> Boxable:
    p = _log_forms(x, alpha, beta, mu, right=False, xp=onp)
    return _support(x, onp.exp(p["log_ff"]), 0.0, 1.0, onp)


def _log_sf_value(
    x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
) -> Boxable:
    # log(1 - e^-r) with r = -ln F carried as ln r, which in the right
    # tail is ln(mu) - t: finite after e^-t underflows, where the log
    # of the survival function itself is -inf (#257, #436).
    p = _log_forms(x, alpha, beta, mu, xp=onp)
    return _support(x, p["log_sf"], 0.0, -onp.inf, onp)


def _log_df_value(
    x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
) -> Boxable:
    p = _log_forms(x, alpha, beta, mu, right=False, xp=onp)
    # ln f = ln(beta mu / x) + ln t + (mu - 1) ln g - t, with
    # ln t + (mu - 1) ln g taken as mu ln g - ln(g / t): as written,
    # beta ln x - beta ln alpha + (mu - 1) ln g cancelled to an error of
    # about 1e4 at beta = 1e20, and put the likelihood far above its
    # maximum (#472).
    inside = (
        onp.log(beta)
        + onp.log(mu)
        - p["log_x"]
        + mu * p["log_g"]
        - p["ratio_g"]
        - p["t"]
    )
    bm = beta * mu
    at_zero = onp.where(
        bm < 1, onp.inf, onp.where(bm == 1, -onp.log(alpha), -onp.inf)
    )
    return _support(x, inside, at_zero, -onp.inf, onp)


def _partials(
    kind: str, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
) -> tuple[Boxable, Boxable, Boxable, Boxable]:
    r"""
    The derivatives of the function ``kind`` (``"log_ff"``, ``"ff"``,
    ``"log_sf"`` or ``"log_df"``) with respect to ``x``, ``alpha``,
    ``beta`` and ``mu``, each of the value's shape. Written in
    ``autograd.numpy`` from the log forms, so they are differentiable in
    turn (Hessians), in plain ``numpy`` where nothing is traced.

    Each is taken through :math:`\ell = \ln t`, whose own derivatives are
    :math:`\beta / x`, :math:`-\beta / \alpha` and
    :math:`\ln x - \ln \alpha`, with :math:`d \ln g / d\ell =
    t / (e^t - 1) = e^{-\ln(g/t) - t}`, from ``ratio_g`` so that it
    neither divides 0 by 0 in the lower tail nor inf by inf in the right.
    For the survival function's log,
    :math:`d \ln S / d\ell = -(F / S)\, \mu\, t / (e^t - 1)` and
    :math:`d \ln S / d\mu = (F / S) (-\ln g)` are taken in logs from
    :math:`\ln S = \ln((1 - e^{-r}) / r) + \ln \mu + \ln(-\ln g)`, which
    stay finite where :math:`S` underflows (there
    :math:`d \ln S / d\ell` is :math:`-t`). Outside the support the
    value is a constant, so they are 0, except the density's log at 0
    where :math:`\beta\mu = 1`, which is :math:`-\ln \alpha`.
    """
    xp = _raw_or_traced(x, alpha, beta, mu)
    p = _log_forms(x, alpha, beta, mu, right=kind == "log_sf", xp=xp)
    inside = (x > 0) & (x < xp.inf)
    x_pos = xp.where(inside, x, 1.0)
    log_x, t, log_g = p["log_x"], p["t"], p["log_g"]
    # ln(t / (e^t - 1)), at most 0
    log_w = -p["ratio_g"] - t
    d_x: Boxable = 0.0
    d_beta: Boxable = 0.0
    with xp.errstate(over="ignore"):
        if kind == "log_ff":
            d_log_t = mu * xp.exp(log_w)
            d_mu = log_g
        elif kind == "ff":
            ff = xp.exp(p["log_ff"])
            d_log_t = ff * mu * xp.exp(log_w)
            d_mu = ff * log_g
        elif kind == "log_sf":
            log_f_over_s = p["log_ff"] - p["ratio_r"]
            # ln(-ln g) + t first: in the right tail ln(-ln g) is -t, and
            # they cancel exactly, where added to the rest one at a time
            # they lost every digit of it at t = 1e18.
            log_nl_t = -p["log_nl"] - t
            d_log_t = -xp.exp(log_f_over_s - p["ratio_g"] + log_nl_t)
            d_mu = xp.exp(log_f_over_s) / mu
        else:
            d_log_t = (mu - 1.0) * xp.exp(log_w) + 1.0 - t
            d_mu = 1.0 / mu + log_g
            d_beta = 1.0 / beta
            d_x = -1.0 / x_pos
    full = xp.zeros(xp.shape(d_log_t))
    partials = [
        d_log_t * beta / x_pos + d_x,
        d_log_t * (-beta / alpha) + full,
        d_log_t * (log_x - xp.log(alpha)) + d_beta,
        d_mu + full,
    ]
    out = [xp.where(inside, d, 0.0) for d in partials]
    if kind == "log_df":
        at_zero = (x == 0) & (beta * mu == 1)
        out[1] = xp.where(at_zero, -1.0 / alpha + full, out[1])
    return out[0][()], out[1][()], out[2][()], out[3][()]


def _with_partials(kind: str, value: Callable) -> Callable:
    """``value`` as an autograd primitive whose derivatives are
    ``_partials(kind, ...)``, computed once for all the arguments that
    need them."""
    fn = primitive(value)

    def vjp_argnums(
        argnums: tuple[int, ...], ans: Boxable, args: tuple, kwargs: dict
    ) -> Callable:
        partials = _partials(kind, *args)
        return lambda g: tuple(
            unbroadcast_f(args[i], lambda g, d=partials[i]: g * d)(g)
            for i in argnums
        )

    defvjp_argnums(fn, vjp_argnums)
    return fn


_log_ff = _with_partials("log_ff", _log_ff_value)
_ff = _with_partials("ff", _ff_value)
_log_sf = _with_partials("log_sf", _log_sf_value)
_log_df = _with_partials("log_df", _log_df_value)


class ExpoWeibull_(OptimisedFitMixin, ParametricFitter):
    r"""
    The exponentiated Weibull distribution: a Weibull CDF raised to the
    power ``mu``, which lets the hazard be monotone, bathtub shaped or
    unimodal. With ``mu = 1`` it is the Weibull.

    The parameters are the scale ``alpha`` and the shapes ``beta`` and
    ``mu``, all positive. On the support :math:`(0, \infty)`,

    .. math::
        R(x) = 1 - \left [ 1 - e^{-\left ( x / \alpha \right )^\beta}
        \right ]^{\mu}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import ExpoWeibull
    >>> model = ExpoWeibull.from_params([100, 2, 0.5])
    >>> model.sf([50, 100, 150]).round(4)
    array([0.5297, 0.2049, 0.0542])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        """

    # How the parameters move with the time (rescale_time): alpha is a time;
    # beta and mu have no unit.
    _time_roles = ("time", "shape", "shape")

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=3,
            bounds=(
                (0, None),
                (0, None),
                (0, None),
            ),
            support=(0, np.inf),
            parameter_names=["alpha", "beta", "mu"],
            param_map={"alpha": 0, "beta": 1, "mu": 2},
            plot_x_scale="log",
        )
        self.supports_mpp = False

    def _gumbel_seed(
        self,
        x: npt.NDArray,
        c: npt.NDArray | None,
        n: npt.NDArray | None,
        refine: bool,
    ) -> tuple[float, float]:
        """
        Seed alpha and beta from a Gumbel fit to log(x).

        The ExpoWeibull with mu = 1 is a Weibull, and a Weibull's logs
        are Gumbel distributed with mu = log(alpha) and sigma = 1 / beta,
        so a fit of log(x) gives both shape parameters at once.

        ``refine`` runs the Gumbel MLE rather than reading the
        probability plot alone. Without an offset the plot is already
        good enough: refining cost 15-30% of the fit and changed nothing
        over 54 parameter combinations plus right, left and heavily tied
        data, every fit reaching the same optimum to the optimiser's own
        tolerance. With an offset the plot alone is measurably worse --
        five of 48 offset fits landed on a worse optimum, one of them at
        685.85 against 622.26 -- so the offset path refines.
        """
        log_x = np.log(x)
        log_x[np.isnan(log_x)] = 0
        with starting_point():
            # (named: the start of the search, whatever the plots' default)
            points = {"how": "MPP", "heuristic": "Nelson-Aalen"}
            how = {"how": "MLE"} if refine else points
            gumb = para.Gumbel.fit(log_x, c, n, **how)
            # ``res`` is the optimiser result, present only on an MLE
            # fit -- which is the only branch that sets refine.
            if refine and not gumb.res.success:
                gumb = para.Gumbel.fit(log_x, c, n, **points)
        mu, sigma = gumb.params
        alpha, beta = np.exp(mu), 1.0 / sigma
        if np.isinf(alpha) | np.isnan(alpha):
            alpha = np.median(x)
        if np.isinf(beta) | np.isnan(beta):
            beta = 1.0
        return alpha, beta

    def _lr_limit_fits(self, model: Any) -> list:
        """The likelihood-ratio searches' limits of the family
        (``LimitFit``), each fitted to ``model``'s data, so that a band
        takes their members' values where they are more extreme
        (``_lr_widen``):

        - As ``beta`` grows with ``mu`` falling, ``F`` tends to the power
          law ``(x/alpha)**(beta mu)`` up to ``alpha``, the four-parameter
          Beta with its lower end at 0 and its second shape 1; ``beta``'s
          upper side leads to it and ``mu``'s lower side runs to it. Left
          out where no fit of it is a verified maximum.
        - As ``mu`` grows, with ``alpha`` and ``beta`` falling, ``F``
          tends to a largest extreme value law of ``log(x)``, a Frechet
          distribution (``_Frechet``, ``_runaway_advice``); ``mu``'s upper
          side leads to it and ``alpha``'s and ``beta``'s lower sides run
          to it. The profile tends to it only as the log of ``mu`` (on the
          registry's data, 3.85 at ``mu`` = 1e14 and 4.10 at 1e45 against
          the Frechet's 4.2166), so in doubles the walk reads noise far
          out (#1687), and the band's searches stop short of the members
          near it: the walk stops at it, and a band takes its bound.

        None for an offset, limited-failure, zero-inflated or hazard-ratio
        model, whose likelihood is not the plain one.

        Its upper end is fitted at the largest time, the least it can be,
        with its searches free to move it up from there (the power law's
        likelihood falls as the end moves up past an exact failure, and
        the fitter, which reads an end on the largest time as no finite
        maximum, stopped 0.12 short of its best on the registry's
        ExpoWeibull data), unless a fit with the end free is better.

        The bounds each gives go on to the members next to it, which can
        reach further than the limit does (``_NextToALimit``)."""
        from surpyval._likelihood_ratio.search import LimitFit
        from surpyval.univariate.parametric import Beta4
        from surpyval.utils.no_maximum import quiet_maximum_warnings

        if model.offset or model.lfp or model.zi or model.hr != 1:
            return []
        data = model.surv_data
        x = onp.asarray(data.x, dtype=float)
        x = x[onp.isfinite(x)]
        if x.size == 0 or x.max() <= 0:
            return []
        fits = []
        with ignoring_warnings(), quiet_maximum_warnings():
            end = float(x.max())
            for fixed in (
                {"beta": 1.0, "a": 0.0, "b": end},
                {"beta": 1.0, "a": 0.0},
            ):
                if "b" in fixed and not onp.isfinite(
                    Beta4._neg_ll_func(data, 1.0, 1.0, 0.0, end, 0.0, 0.0, 1.0)
                ):
                    # The likelihood is 0 with the end there, whatever the
                    # shape, as where the largest time is censored: every
                    # one of the fitter's searches ran, for seconds, to no
                    # fit
                    continue
                try:
                    fit = Beta4._fit_from_surpyval_data(data, fixed=fixed)
                except (ValueError, ArithmeticError):
                    continue
                if fit.maximum in PASSED_CHECKS and onp.isfinite(fit._neg_ll):
                    fits.append(fit)
        out = []
        if fits:
            limit = min(fits, key=lambda fit: float(fit._neg_ll))
            # The end is free in the searches
            limit.fitting_info = {**limit.fitting_info, "fixed_idx": [1, 2]}
            _NextToALimit.follow(limit, model, _to_the_power_law)
            out.append(LimitFit(limit, (1, 1.0), ((2, -1.0),)))
        try:
            with ignoring_warnings(), quiet_maximum_warnings():
                frechet = _Frechet._fit_from_surpyval_data(data)
        except (ValueError, ArithmeticError):
            frechet = None
        if frechet is not None and onp.isfinite(float(frechet._neg_ll)):
            _NextToALimit.follow(frechet, model, _to_the_frechet)
            out.append(LimitFit(frechet, (2, 1.0), ((0, -1.0), (1, -1.0))))
        return out

    def _lr_second_range(
        self, model: Any, ask: Callable, crit: float
    ) -> npt.NDArray | None:
        """The ranges (rows of ``[lower, upper]``) of functions of a fitted
        ``model`` over the part of the region at ``crit`` that is near the
        power law and not joined to the estimate's in the parameters;
        ``None`` where there is none. ``ask(searches, crit)`` gives a
        limit's bounds.

        On few lives the level can allow the power law and the members
        next to it, and none of those between them and the fit (#2091).
        Each row is one range, with no value in it rejected. The power
        law's own region is convex (without truncation its log-likelihood
        is concave in ``(c, c log b)``), so a function takes every value
        between its ends there. An end that a member takes is joined to
        the limit's fit by a straight path tried at ``_CLOSE`` places,
        each in the region: the likelihood along it is smooth on the scale
        of its whole length."""
        from surpyval._likelihood_ratio.search import LimitFit

        # (a fit that ran off to the power law is at it, and its search
        # does not leave it)
        elsewhere = (
            model.maximum == "no finite maximum"
            and self._lr_ran_off(model.params) is None
        )
        truncated = onp.isfinite(onp.asarray(model.surv_data.t, dtype=float))
        if elsewhere or truncated.any():
            return None
        searches = model._lr_searches()
        if searches._lr_leaves_fit_out(crit):
            return None
        law: list[LimitFit] = [
            fit for fit in searches._lr_limit_fits() if fit.path == (1, 1.0)
        ]
        if not law:
            return None
        near = law[0].model._lr_searches()
        deviance = max(
            2.0 * (near._lr_reference_nll() - searches._lr_reference_nll()),
            0.0,
        )
        if (
            not deviance < crit
            or searches._lr_limit_deviance(law[0], crit) is not None
        ):
            return None
        with ignoring_warnings(), onp.errstate(all="ignore"):
            return onp.asarray(ask(near.closely(), crit - deviance), float)

    def _lr_parameter_gap(
        self, model: Any, idx: int, crit: float, way: float, end: float
    ) -> tuple[float, float] | None:
        """Where the values of parameter ``idx`` that the level allows
        round the estimate of ``model`` end before a second range of them,
        near the power law, that the search to side ``way`` (-1 or 1) went
        over to: the first value rejected, and a value in the second range.
        ``None`` where ``end``, the bound it found, is not over a gap.

        Between the fit and the power law the least deviance at each
        ``beta`` rises to a peak and falls again (``_NextToALimit._peak``).
        Where the peak is past ``crit``, the region is in two parts, one on
        each side of it. The parameter's value at the peak is then between
        their values, or is allowed all the same; its own profile there
        says which, and crosses ``crit`` between it and the estimate."""
        searches = model._lr_searches()
        if (
            model.maximum == "no finite maximum"
            or not crit > 0
            or searches._lr_leaves_fit_out(crit)
        ):
            return None
        law = [
            fit for fit in searches._lr_limit_fits() if fit.path == (1, 1.0)
        ]
        most = searches._lr_reference_nll() + crit / 2.0
        if (
            not law
            or not law[0].model._lr_searches()._lr_reference_nll() < most
        ):
            return None
        near = law[0].model._lr_searches()
        with ignoring_warnings(), onp.errstate(all="ignore"):
            return near.gap(idx, most, way, end)

    def _lr_inside(
        self,
        neg_ll: Any,
        limits: list,
        most: float,
        params: Any = None,
        data: Any = None,
    ) -> npt.NDArray | None:
        """The parameters of a member next to the power-law limit (among
        ``limits``, ``_lr_limit_fits``) whose negative log-likelihood is
        ``most`` or less, or ``None``.

        At a level that the limit is in and the fit is not, the members
        that the level allows are on the limit's side of the ridge between
        the two, where a search from the fit does not go. The one returned
        is the best at its ``beta``, the lowest of those tried: next to the
        limit the likelihood is flat in ``beta``, and the ends of some
        functions (a late quantile, ``sf`` past the last failure) are at a
        ``beta`` of 50 to 500."""
        from scipy.optimize import minimize

        law = [f.model.params for f in limits if f.path == (1, 1.0)]
        if not law:
            return None
        power, end = float(law[0][0]), float(law[0][-1])
        inside = None
        # log c, and how far log alpha is past log b, in units of 1 / beta
        at = onp.array([onp.log(power), 1.0])
        for beta in onp.geomspace(1e6, 10.0, 11):

            def member(v: Any) -> npt.NDArray:
                alpha = end * onp.exp(v[1] / beta)
                return onp.array([alpha, beta, onp.exp(v[0]) / beta])

            def nll(v: Any) -> float:
                value = float(neg_ll(member(v)))
                return value if onp.isfinite(value) else onp.inf

            simplex = at + onp.array([[0.0, 0.0], [0.1, 0.0], [0.0, 1.0]])
            best = minimize(
                nll,
                at,
                method="Nelder-Mead",
                options={
                    "xatol": 1e-4,
                    "fatol": 1e-6,
                    "initial_simplex": simplex,
                },
            )
            if not best.fun <= most:
                break
            at, inside = best.x, member(best.x)
        return inside

    def _lr_ran_off(self, params: Any) -> str | None:
        """Why the likelihood-ratio bounds of a fit that ran off, and ended
        at ``params``, can be short, or ``None``.

        Next to the power law (``_runaway_advice``) the likelihood is flat
        in ``beta``, and the search for a bound starts there. The members
        with a ``beta`` of a few units, which the level allows as well, are
        far away, and the region is narrow on the way to them: on each of 8
        random samples whose fit had run off there, one or both 95% bounds
        on the 99% quantile were short, by 0.1% to 13%, with no warning."""
        _, beta, mu = params
        if beta > 1 and mu < 1:
            return (
                "the fit ran off to a power law (see the fit's warning), and "
                "the search starts there, so it can miss a part of what the "
                "level allows"
            )
        return None

    def _runaway_advice(
        self, runaway: list[str], values: dict, offset: bool = False
    ) -> str:
        """The ExpoWeibull's two limits (#584). As ``mu`` grows, ``F =
        g**mu`` is the largest of ``mu`` Weibull lifetimes, which tends to
        a largest-extreme-value law of ``x**beta``, and with ``beta``
        falling too, of ``log(x)``: a Frechet distribution (60 interval
        censored, truncated rows reached log-likelihood -73.45 at mu =
        8e19 against the Frechet's -73.38). As ``beta`` grows with ``mu``
        falling, ``F`` tends to the power law ``(x/alpha)**(beta mu)`` up
        to ``alpha``, which ends at the largest observation (50 Weibull
        draws: -248.4447 at beta = 4e5 against the power law's
        -248.4433)."""
        if "mu" in runaway and values["mu"] > 1:
            return (
                "as mu grows the ExpoWeibull approaches a largest extreme "
                "value law of x**beta, and as beta falls too, of log(x) (a "
                "Frechet distribution): compare surpyval.GumbelLEV fitted "
                "to the logs of the times"
            )
        if "beta" in runaway and values["beta"] > 1 and values["mu"] < 1:
            return (
                "as beta grows and mu falls the ExpoWeibull approaches the "
                "power law F(x) = (x/alpha)**(beta*mu) up to x = alpha, "
                "which ends at the largest observation: the data look "
                "bounded above, which no ExpoWeibull is; compare a family "
                "with an upper limit"
            )
        return super()._runaway_advice(runaway, values, offset)

    #: The ``beta`` at which the family's members stand in for its
    #: power-law limit: their log-likelihood is within 1e-7 of it there.
    _POWER_LAW_BETA = 1e10

    def _warn_if_below_a_limit(
        self, surv_data: SurpyvalData, results: dict
    ) -> bool:
        """Warn when the fit is a local maximum, and the likelihood is
        higher towards the family's power-law limit (#2083).

        As ``beta`` grows with ``beta mu`` held, ``F`` tends to a power law
        that ends at ``alpha`` (``_runaway_advice``). A search that runs
        that way is found running off. One that starts on the near side of
        the ridge between the two stops at a maximum there, and verifies
        it, in silence: about one in ten of the fits to random samples of
        10 to 80 units that said "verified" was below the limit, by up to
        2.0 in log-likelihood. The criterion compares the fit with the
        members next to the limit (``_power_law_limit``): one that is more
        likely than the fit, by more than the margin within which the
        fitter treats two answers as equal, shows that the fit is not the
        maximum. The estimates stay as they are.

        Not under a hazard ratio below 1: the limit's density is infinite
        at its end there, so it is above the fit on any data that end on a
        failure, and says nothing of this one."""
        if estimates_only_active():
            # A bootstrap's refit does not use what the check changes
            return False
        neg_ll = results.get("_neg_ll")
        params = onp.asarray(results.get("params", []), dtype=float)
        hr = results.get("hr", 1.0)
        if (
            neg_ll is None
            or hr < 1
            or not onp.isfinite(neg_ll)
            or params.size != 3
            or not onp.all(onp.isfinite(params))
            or (results.get("gamma") or 0.0) != 0.0
        ):
            return False
        f0 = results.get("f0", 0.0)
        p = results.get("lfp_p", 1.0)

        def fit_neg_ll(theta: Any) -> float:
            return float(
                self._neg_ll_func(surv_data, *theta, 0.0, f0, p, hr=hr)
            )

        with ignoring_warnings(), onp.errstate(all="ignore"):
            found = self._power_law_limit(fit_neg_ll, surv_data, neg_ll)
        if found is None:
            return False
        limit_neg_ll, power, end = found
        if not limit_neg_ll < neg_ll - 1e-9 * max(1.0, abs(neg_ll)):
            return False
        warn_local_maximum(
            "the ExpoWeibull likelihood is higher in its limit as beta "
            "grows and mu falls to 0, the power law F(x) = (x / b)**c up to "
            f"x = b, which no ExpoWeibull reaches (b = {end:.6g}, c = "
            f"{power:.4g}; log-likelihood {-limit_neg_ll:.7g} against "
            f"{-neg_ll:.7g})",
            "The standard errors and the Wald bounds describe the "
            "likelihood around the reported parameters only, and a "
            "likelihood-ratio bound can leave out values that the limit "
            "allows",
            "compare a family with fewer parameters, such as "
            "surpyval.Weibull, or one with an upper limit",
        )
        return True

    def _power_law_limit(
        self, neg_ll: Any, data: SurpyvalData, fitted: float
    ) -> tuple[float, float, float] | None:
        """The best of the members next to the power-law limit ``F = (x /
        b)**c``, as ``(nll, c, b)``: those with ``beta`` at
        ``_POWER_LAW_BETA``, ``mu = c / beta`` and ``alpha`` just past
        ``b``, by ``neg_ll`` of the parameters; ``None`` where no unit is
        known to have lived. A search that is seen to end well above
        ``fitted``, the fit's own, is not finished.

        ``b`` is at least the longest time a unit is known to have lived.
        It is that time where the longest is a failure and few are censored
        near it, and past it otherwise (units still running at the end of a
        test). Without truncation the limit's log-likelihood is concave in
        ``(c, c log b)``: a best ``c`` at that time that no later ``b``
        improves is the maximum. With it both are tried."""
        from scipy.optimize import minimize, minimize_scalar

        x = onp.asarray(data.x, dtype=float)
        lived = (x if x.ndim == 1 else x[:, 0])[onp.asarray(data.c) != -1]
        lived = lived[onp.isfinite(lived) & (lived > 0)]
        if lived.size == 0:
            return None
        last = float(lived.max())
        beta = self._POWER_LAW_BETA

        def nll(log_c: float, log_past: float = -onp.inf) -> float:
            # At 20 / beta past ``b`` the density at ``b`` is the limit's
            # to a relative 1e-9 (at ``alpha`` itself it is 0.58 of it).
            end = last * (1.0 + onp.exp(log_past))
            v = neg_ll(
                [end * (1.0 + 20.0 / beta), beta, onp.exp(log_c) / beta]
            )
            return float(v) if onp.isfinite(v) else onp.inf

        def start(end: float) -> float:
            return -float(onp.log(max(onp.log(end / lived).mean(), 1e-8)))

        def limit(
            value: float, log_c: float, log_past: float
        ) -> tuple[float, float, float] | None:
            if not onp.isfinite(value):
                return None
            end = last * (1.0 + float(onp.exp(log_past)))
            return value, float(onp.exp(log_c)), end

        found = (onp.inf, 0.0, 0.0)
        u = start(last)
        if onp.isfinite(nll(u)):
            at_last = minimize_scalar(
                nll, bounds=(u - 3.0, u + 3.0), method="bounded"
            )
            found = (float(at_last.fun), float(at_last.x), -onp.inf)
            truncated = onp.isfinite(data.t).any()
            if not truncated and nll(found[1], onp.log(1e-6)) >= found[0]:
                return limit(*found)
        u = start(last * (1.0 + onp.exp(-1.0)))
        simplex = onp.array([[u, -1.0], [u + 0.5, -1.0], [u, -2.0]])
        for _ in range(12):
            past = minimize(
                lambda v: nll(v[0], v[1]),
                simplex[0],
                method="Nelder-Mead",
                options={
                    "xatol": 1e-6,
                    "fatol": 1e-9,
                    "maxfev": 40,
                    "initial_simplex": simplex,
                },
            )
            simplex, values = past.final_simplex
            left = values[-1] - values[0]
            if past.success or values[0] - fitted > 20.0 * left:
                break
        at = float(past.x[0]), float(past.x[1])
        found = min(found, (float(past.fun), *at))
        return limit(*found)

    _RUNS_OFF_IN = ("beta", "mu")

    def _fit_numerically(
        self,
        model: Any,
        fitting_info: Any,
        surv_data: SurpyvalData,
        tl: Any,
        tr: Any,
        how: str,
        offset: bool,
        zi: bool,
        lfp: bool,
        fixed: dict[str, float] | None,
        heuristic: str,
        init: Any,
        rr: str,
        on_d_is_0: bool,
        turnbull_estimator: str,
    ) -> dict:
        """The base's; and where a maximum-likelihood search of the times
        alone verified no maximum with ``mu`` above 1, one more from the
        best member on the ridge to the Frechet limit
        (``_best_on_the_ridge``). Its answer is taken where it is a
        verified maximum, and no less likely."""

        def search(info: dict, start: Any) -> dict:
            return super(ExpoWeibull_, self)._fit_numerically(
                model,
                info,
                surv_data,
                tl,
                tr,
                how,
                offset,
                zi,
                lfp,
                fixed,
                heuristic,
                start,
                rr,
                on_d_is_0,
                turnbull_estimator,
            )

        results = search(fitting_info, init)
        neg_ll = float(results.get("_neg_ll", onp.nan))
        if (
            how != "MLE"
            or offset
            or zi
            or lfp
            or fixed
            or results.get("_verified", True)
            or not onp.isfinite(neg_ll)
            or not results["params"][2] > 1.0
        ):
            return results
        start = self._best_on_the_ridge(surv_data, float(model.hr), neg_ll)
        if start is None:
            return results
        info: dict = {}
        again = search(info, start)
        better = again.get("_neg_ll", onp.inf) <= neg_ll
        if again.get("_verified", False) and better:
            fitting_info.clear()
            fitting_info.update(info)
            results = again
        model.fitting_info = fitting_info
        return results

    def _best_on_the_ridge(
        self, data: SurpyvalData, hr: float, reached: float
    ) -> npt.NDArray | None:
        """The parameters of the best member on the ridge to the Frechet
        limit, at a hazard ratio ``hr``, or ``None`` where its negative
        log-likelihood is no lower than ``reached``, a search's own, and
        than the limit's.

        A search that goes out along the ridge can have its maximum ahead
        of it, at a ``mu`` of 1e4 to 1e30: the likelihood is so nearly
        level in ``log(mu)`` that Newton's test on the way reads a
        parameter running off, and the search ends (``_Judge.watch``). On
        28 lives it stopped at ``mu`` = 8e5, 0.0018 below a maximum at
        4.6e7 that the same search verifies when it starts beside it. In
        the ridge's own coordinates (``_to_the_frechet``) the maximum is
        an ordinary one."""
        from scipy.optimize import minimize

        with ignoring_warnings(), onp.errstate(all="ignore"):
            try:
                limit = _Frechet._fit_from_surpyval_data(data)
            except (ValueError, ArithmeticError):
                return None
            at = onp.asarray(limit.params, dtype=float)
            if hr == 1:
                # (no lower than the limit itself, there is no maximum on
                # the way to it)
                reached = min(reached, searched_neg_ll(limit))
            if not onp.isfinite(at).all():
                return None

            def on_the_ridge(z: npt.NDArray) -> npt.NDArray:
                return _to_the_frechet(at, onp.array([*z[:2], onp.exp(z[2])]))

            def neg_ll(z: npt.NDArray) -> float:
                theta = on_the_ridge(z)
                value = float(
                    self._neg_ll_func(data, *theta, 0.0, 0.0, 1.0, hr=hr)
                )
                return value if onp.isfinite(value) else 1e300

            found = minimize(
                neg_ll,
                [0.0, 0.0, onp.log(0.04)],
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-8, "maxfev": 600},
            )
            if not found.fun < reached - 1e-9 * max(1.0, abs(reached)):
                return None
            best = on_the_ridge(found.x)
        return best if onp.isfinite(best).all() and (best > 0).all() else None

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if offset:
            # Estimate the offset first and seed alpha and beta from the
            # shifted data (``_offset_seed``). Taking logs before removing
            # the shift reads log(x) instead of log(x - gamma), and a large
            # shift compresses those logs into a narrow band: at
            # gamma = 100 with a true beta of 2 the seed came back at
            # beta = 23 and the MLE then failed outright.
            return self._offset_seed(data)
        x, c, n = data.x, data.c, data.n
        return np.array(
            [*self._gumbel_seed(x, c, n, refine=False), 1.0],
            dtype=float,
        )

    def _shifted_initialiser(self, data: SurpyvalData) -> npt.NDArray:
        """The seeds for data shifted by an offset, refined (see
        ``_gumbel_seed``)."""
        alpha, beta = self._gumbel_seed(data.x, data.c, data.n, refine=True)
        return np.array([alpha, beta, 1.0], dtype=float)

    _log_forms = staticmethod(_log_forms)
    _support = staticmethod(_support)

    def sf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""

        Survival (or reliability) function for the ExpoWeibull Distribution:

        .. math::
            R(x) = 1 - \left [ 1 - e^{-\left ( \frac{x}{\alpha} \right )^\beta}
             \right ]^{\mu}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ExpoWeibull
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> ExpoWeibull.sf(x, 3, 4, 1.2)
        array([9.94911330e-01, 8.72902497e-01, 4.23286791e-01, 5.06674866e-02,
               5.34717283e-04])
        """
        # -expm1(log F) is the cancellation-free form of 1 - F (#257);
        # past t = 1 exp(log_sf), which keeps the survival function from
        # underflowing with e^-t when mu e^-t is still representable
        # (#436).
        xp = _raw_or_traced(x, alpha, beta, mu)
        p = self._log_forms(x, alpha, beta, mu, xp=xp)
        inside = xp.where(
            p["t"] > 1.0, xp.exp(p["log_sf"]), -xp.expm1(p["log_ff"])
        )
        return self._support(x, inside, 1.0, 0.0, xp)

    def ff(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the ExpoWeibull
        Distribution:

        .. math::
            F(x) = \left [ 1 - e^{-\left ( \frac{x}{\alpha} \right )^\beta}
            \right ]^{\mu}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ExpoWeibull
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> ExpoWeibull.ff(x, 3, 4, 1.2)
        array([0.00508867, 0.1270975 , 0.57671321, 0.94933251, 0.99946528])
        """
        return _ff(x, alpha, beta, mu)

    def df(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""

        Density function for the ExpoWeibull Distribution:

        .. math::
            f(x) = \mu \left ( \frac{\beta}{\alpha} \right ) \left ( \frac{x}
            {\alpha} \right )^{\beta - 1} \left [ 1 - e^{-\left ( \frac{x}
            {\alpha} \right )^\beta} \right ]^{\mu - 1} e^{- \left ( \frac{x}
            {\alpha} \right )^\beta}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ExpoWeibull
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> ExpoWeibull.df(x, 3, 4, 1.2)
        array([0.02427515, 0.27589838, 0.53701385, 0.15943643, 0.00330058])
        """
        return np.exp(self.log_df(x, alpha, beta, mu))

    def hf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""

        Instantaneous hazard rate for the ExpoWeibull Distribution:

        .. math::
            h(x) = \frac{f(x)}{R(x)}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ExpoWeibull
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> ExpoWeibull.hf(x, 3, 4, 1.2)
        array([0.02439931, 0.3160701 , 1.26867613, 3.14672068, 6.17256436])
        """
        # f / R with the e^-t of both cancelled algebraically: with
        # r = -ln F and q = r / (mu e^-t) = -ln(1 - e^-t) / e^-t,
        # h = (beta / x) t g^(mu - 1) / (q (1 - e^-r) / r). The quotient
        # of the two separately computed functions is 0 / 0 once both
        # underflow, and their log difference loses t * eps (#436).
        xp = _raw_or_traced(x, alpha, beta, mu)
        p = self._log_forms(x, alpha, beta, mu, xp=xp)
        large = p["t"] > _T_LARGE
        # ln q, e^-t / 2 to double precision (so 0) in the right tail
        log_q = xp.where(
            large, 0.0, p["log_nl"] + xp.where(large, 0.0, p["t"])
        )
        # ln t + (mu - 1) ln g as mu ln g - ln(g / t), whose terms do not
        # cancel (#472).
        log_hf = (
            xp.log(beta)
            - p["log_x"]
            + mu * p["log_g"]
            - p["ratio_g"]
            - p["ratio_r"]
            - log_q
        )
        with xp.errstate(over="ignore"):
            inside = xp.exp(log_hf)
        return self._support(
            x,
            inside,
            self._df_at_zero(alpha, beta, mu),
            self._hf_at_inf(alpha, beta),
            xp,
        )

    def Hf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""

        Instantaneous hazard rate for the ExpoWeibull Distribution:

        .. math::
            H(x) = -\ln \left ( R(x) \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ExpoWeibull
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> ExpoWeibull.Hf(x, 3, 4, 1.2)
        array([5.10166141e-03, 1.35931416e-01, 8.59705336e-01, 2.98247086e+00,
               7.53377239e+00])
        """
        # 0 - rather than a unary minus, which gives -0.0 at x = 0
        return 0.0 - self.log_sf(x, alpha, beta, mu)

    def qf(
        self, u: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""

        Quantile function for the ExpoWeibull Distribution:

        .. math::
            q(u) = \alpha \left ( -\ln \left ( 1 - u^{1/\mu} \right )
            \right )^{1/\beta}

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        Q : scalar or numpy array
            The quantiles for the ExpoWeibull distribution at each value u

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ExpoWeibull
        >>> u = np.array([.1, .2, .3, .4, .5])
        >>> ExpoWeibull.qf(u, 3, 4, 1.2)
        array([1.89361341, 2.2261045 , 2.46627621, 2.66992747, 2.85807988])
        """
        # t = -ln(1 - v) with v = u^(1/mu), exact on both sides of
        # v = 1/2: at u = 1 - 1e-16 and mu = 500 v rounds to 1 and the
        # direct form is inf (#436). It is carried as log(t), since v
        # underflows long before the quantile does (u = 1e-30, mu = 0.01:
        # v = 1e-3000, but with beta = 1000 the quantile is alpha * 1e-3);
        # for small v, log(t) = log(v) + log(t / v) with t / v -> 1.
        # Outside [0, 1] it is NaN, without a warning.
        with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
            log_v = np.log(u) / mu
            v = np.exp(log_v)
            low = v < 0.5
            v_low = np.where(low & (v > 0), v, 0.25)
            log_v_high = np.where(low, -1.0, log_v)
            log_t = np.where(
                low,
                log_v + np.log(-np.log1p(-v_low) / v_low),
                np.log(-np.log(-np.expm1(log_v_high))),
            )
            log_t = np.where(low & ~(v > 0), log_v, log_t)
        with np.errstate(
            over="ignore", under="ignore", divide="ignore", invalid="ignore"
        ):
            q = alpha * np.exp(log_t / beta)
            # exp(log t / beta) overflows (or underflows) where the
            # quantile does not: at alpha = 2.2e-308, beta = 0.0076 and
            # mu = 3e95, qf(0.95) is 19.4 (#601). There it is taken in logs.
            far = ~np.isfinite(q) | (q == 0)
            return np.where(far, np.exp(np.log(alpha) + log_t / beta), q)

    def isf(
        self, s: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \alpha \left( -\ln\left(1 - (1 - s)^{1/\mu}\right)
            \right)^{1/\beta}

        Examples
        --------
        >>> from surpyval import ExpoWeibull
        >>> ExpoWeibull.isf([0.5, 1e-300], 10, 2, 1.5)
        array([  9.97068498, 262.9032128 ])
        """
        # F = (1 - e^-t)^mu with t = (x / alpha)^beta, so 1 - e^-t is
        # (1 - s)^(1 / mu) = exp(log1p(-s) / mu) and e^-t its complement,
        # -expm1 of it, exact for a small s; above s = 1/2, qf(1 - s).
        s = np.asarray(s, dtype=float)
        upper = s < 0.5
        su = np.where(upper, s, 0.25)
        with np.errstate(divide="ignore"):
            t = -np.log(-np.expm1(np.log1p(-su) / mu))
        with np.errstate(over="ignore"):
            tail = alpha * t ** (1.0 / beta)
        return np.where(
            upper,
            tail,
            self.qf(np.where(upper, 0.5, 1.0 - s), alpha, beta, mu),
        )

    def log_df(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        return _log_df(x, alpha, beta, mu)

    @staticmethod
    def _df_at_zero(alpha: Boxable, beta: Boxable, mu: Boxable) -> Boxable:
        r"""
        The density's limit at 0, where it behaves like
        :math:`x^{\beta\mu - 1} \mu\beta / \alpha^{\beta\mu}`: inf,
        :math:`1/\alpha` or 0 as :math:`\beta\mu` is below, at or above
        1 (the hazard's too, as the survival function there is 1).
        """
        bm = beta * mu
        return np.where(bm < 1, np.inf, np.where(bm == 1, 1.0 / alpha, 0.0))

    @staticmethod
    def _hf_at_inf(alpha: Boxable, beta: Boxable) -> Boxable:
        r"""
        The hazard's limit at infinity, where ``F`` is 1 and it is the
        Weibull's :math:`(\beta / \alpha) (x / \alpha)^{\beta - 1}`: 0,
        :math:`1/\alpha` or inf as :math:`\beta` is below, at or above 1.
        """
        return np.where(
            beta < 1, 0.0, np.where(beta == 1, 1.0 / alpha, np.inf)
        )

    def log_ff(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        return _log_ff(x, alpha, beta, mu)

    def log_sf(
        self, x: Numeric, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        return _log_sf(x, alpha, beta, mu)

    # The functions at 50 digits for the check of a far likelihood-ratio
    # root (``_likelihood_ratio.precision``), with z = (x / alpha)**beta
    # and log q = log(1 - e^-z) kept as logs: on the valley to the
    # Frechet law alpha is near exp(-1 / beta), e^-1107 at beta = 0.0052,
    # and mu near exp(1.6 / beta), and q**mu is 1 - e^-z to the e^320.
    @staticmethod
    def _mp_log_parts(x: Any, alpha: Any, beta: Any) -> tuple:
        from surpyval._likelihood_ratio.precision import mpmath

        log_z = beta * (mpmath.log(x) - mpmath.log(alpha))
        z = mp_exp(log_z)
        # log(1 - e^-z): below ln 2, e^-z is near 1 and 1 - e^-z is taken
        # by expm1; above it e^-z is small and log1p keeps it
        if z < mpmath.ln2:
            log_q = mpmath.log(-mpmath.expm1(-z))
        else:
            log_q = mpmath.log1p(-mp_exp(-z))
        return log_z, z, log_q

    @classmethod
    def _mp_log_df(cls, x: Any, alpha: Any, beta: Any, mu: Any) -> Any:
        from surpyval._likelihood_ratio.precision import mpmath

        log_z, z, log_q = cls._mp_log_parts(x, alpha, beta)
        return mp_log_value(
            mpmath.log(mu)
            + mpmath.log(beta)
            - mpmath.log(x)
            + log_z
            - z
            + (mu - 1) * log_q
        )

    @classmethod
    def _mp_log_ff(cls, x: Any, alpha: Any, beta: Any, mu: Any) -> Any:
        return mp_log_value(mu * cls._mp_log_parts(x, alpha, beta)[2])

    @classmethod
    def _mp_log_sf(cls, x: Any, alpha: Any, beta: Any, mu: Any) -> Any:
        from surpyval._likelihood_ratio.precision import mpmath

        log_f = cls._mp_log_ff(x, alpha, beta, mu)
        return mp_log_value(mpmath.log(-mpmath.expm1(log_f)))

    def moment(
        self, m: int, alpha: Boxable, beta: Boxable, mu: Boxable
    ) -> Boxable:
        r"""

        m-th (non central) moment of the ExpoWeibull distribution.

        .. math::
            E = \int_{0}^{\infty} x^{m} f(x) dx

        There is a closed form -- an infinite series in
        :math:`\binom{\mu - 1}{i}(-1)^{i}(i + 1)^{-(1 + m/\beta)}` -- but
        it only terminates when :math:`\mu` is a positive integer, and
        for other :math:`\mu` it is alternating and slow to converge,
        losing significance to cancellation as :math:`\mu` grows. So the
        integral is taken by quadrature on the distribution's own scale:
        with :math:`t = (x/\alpha)^{\beta}`,

        .. math::
            E[X^{m}] = \alpha^{m} \int_{0}^{\infty} t^{m/\beta}\,
            \mu (1 - e^{-t})^{\mu - 1} e^{-t}\, dt
            = \alpha^{m} \int_{0}^{1} Q(p)^{m/\beta}\, dp ,

        whose integrand does not depend on :math:`\alpha`, so the result
        is equally accurate at any scale. The second form, over the
        probability :math:`p` with :math:`Q(p) = -\ln(1 - p^{1/\mu})` the
        quantile of :math:`t`, is taken by a fixed tanh-sinh rule, all
        parameter sets at once (see ``_log_t_power_expectation``).

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the ExpoWeibull distribution

        Examples
        --------
        >>> from surpyval import ExpoWeibull
        >>> ExpoWeibull.moment(2, 3, 4, 1.2)
        8.59842561360511
        """

        a, b, u = np.broadcast_arrays(
            *(np.asarray(v, dtype=float) for v in (alpha, beta, mu))
        )
        top, total = _log_t_power_expectation(float(m) / b, u)
        with np.errstate(all="ignore"):
            out = a**m * (np.exp(top) * total)
            # The expectation overflows (or alpha**m underflows) where the
            # moment does not: at alpha = 2.2e-308, beta = 0.0076 and
            # mu = 2e95, next to a Frechet distribution, the mean is 13.6
            # (#2047). There it is taken in logs.
            far = ~np.isfinite(out) | (out == 0)
            out = np.where(far, np.exp(m * np.log(a) + top) * total, out)
        return float(out) if out.ndim == 0 else out

    @staticmethod
    def _t_expectation(
        g: Callable[[float], float], beta: Boxable, mu: Boxable
    ) -> float:
        r"""
        :math:`E[g(T)]` for :math:`T = (X/\alpha)^{\beta}`, whose density
        :math:`\mu (1 - e^{-t})^{\mu - 1} e^{-t}` is free of
        :math:`\alpha` (and of :math:`\beta`), by ``quad``, for
        ``entropy``; the moments, :math:`g(t) = t^{s}`, have the fixed
        rule of ``_log_t_power_expectation`` (#586).

        Integrating over ``x`` directly, the old way, put the mass wherever
        :math:`\alpha` put it, and ``quad`` over :math:`[0, \infty)`
        missed it away from unit scale: the mean at
        :math:`\alpha = 10^{-4}` came back as exactly 0, and at
        :math:`10^{4}` 0.2% high with an IntegrationWarning. In ``t`` the
        mass is always near 1; the split there keeps the (integrable)
        singularity at 0 for :math:`\mu < 1` apart from the tail.
        """
        from scipy import integrate

        mu_f = float(mu)
        log_mu = np.log(mu_f)

        def integrand(t: float) -> float:
            if t <= 0.0:
                return 0.0
            log_p = log_mu + (mu_f - 1.0) * np.log(-np.expm1(-t)) - t
            return float(g(t) * np.exp(log_p))

        with np.errstate(all="ignore"):
            lower = integrate.quad(integrand, 0.0, 1.0, limit=200)[0]
            upper = integrate.quad(integrand, 1.0, np.inf, limit=200)[0]
        return float(lower + upper)

    def mean(self, alpha: Boxable, beta: Boxable, mu: Boxable) -> Boxable:
        r"""
        The mean of the ExpoWeibull distribution, the first moment (see
        :meth:`moment`), found by numerical integration.

        Examples
        --------
        >>> from surpyval import ExpoWeibull
        >>> ExpoWeibull.mean(3, 4, 1.2)
        2.8422622081888917
        """
        return self.moment(1, alpha, beta, mu)

    def _mrl_inside(self, x: Any, *params: Any) -> Any:
        """By the fixed rule of ``residual_means``, and by the integral
        where that has no value (a cumulative hazard past a float)."""
        x = onp.asarray(x, dtype=float)
        out = residual_means(x, *params)
        rest = ~onp.isfinite(out)
        if rest.any():
            out[rest] = super()._mrl_inside(x[rest], *params)
        return out

    def entropy(self, alpha: Boxable, beta: Boxable, mu: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the ExpoWeibull distribution.

        The entropy of the ExpoWeibull distribution has no closed form
        and is therefore computed by numerical integration of:

        .. math::
            S = -\int_{0}^{\infty} f(x) \ln f(x) dx

        taken, like :meth:`moment`, over :math:`t = (x/\alpha)^{\beta}`
        (so :math:`S = \ln\alpha - E[\ln f_{1}(T^{1/\beta})]`, with
        :math:`f_{1}` the density at unit scale), which keeps it accurate
        at any scale.

        Parameters
        ----------

        alpha : numpy array or scalar
            scale parameter for the ExpoWeibull distribution
        beta : numpy array or scalar
            shape parameter for the ExpoWeibull distribution
        mu : numpy array or scalar
            shape parameter for the ExpoWeibull distribution

        Returns
        -------

        entropy : scalar
            The entropy of the ExpoWeibull distribution

        Examples
        --------
        >>> from surpyval import ExpoWeibull
        >>> round(ExpoWeibull.entropy(3, 1.5, 0.8), 6)
        1.822754
        """

        b, m = float(beta), float(mu)

        def log_f1(t: float) -> float:
            # log density at unit scale, at x = t ** (1 / beta)
            return float(
                np.log(b)
                + np.log(m)
                + (b - 1.0) / b * np.log(t)
                + (m - 1.0) * np.log(-np.expm1(-t))
                - t
            )

        return float(np.log(float(alpha)) - self._t_expectation(log_f1, b, m))

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return np.log(x)

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mu = params[-1]
        mask = (y == 0) | (y == 1)
        out = np.zeros_like(y)
        out[~mask] = np.log(-np.log1p(-y[~mask] ** (1.0 / mu)))
        out[mask] = np.nan
        return out

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        i = len(params)
        mu = params[i - 1]
        return (1 - np.exp(-np.exp(y))) ** mu

    def unpack_rr(
        self, params: npt.NDArray, rr: str
    ) -> tuple[Boxable, Boxable, float]:
        if rr == "y":
            beta = params[0]
            alpha = np.exp(params[1] / -beta)
        elif rr == "x":
            beta = 1.0 / params[0]
            alpha = np.exp(params[1] / (beta * params[0]))
        return alpha, beta, 1.0


ExpoWeibull: ExpoWeibull_ = ExpoWeibull_("ExpoWeibull")


class _Frechet_(GumbelLEV_):
    """The Frechet distribution, ``F(x) = exp(-exp(-(log x - mu) /
    sigma))`` for ``x > 0``: ``log(x)`` is largest extreme value
    (``GumbelLEV``) with location ``mu`` and scale ``sigma`` (a Frechet
    of scale ``e^mu`` and shape ``1 / sigma``). The ExpoWeibull's limit
    as ``mu`` grows, with ``alpha`` and ``beta`` falling (its
    ``LimitFit``, ``ExpoWeibull_._lr_limit_fits``). Private: it is no
    model of the package's. Each function is the GumbelLEV's at
    ``log(x)``, with the density's Jacobian ``1 / x``."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.support = (0.0, np.inf)

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        # The maximum itself: the GumbelLEV fitted to the logs of the
        # times (the Jacobian does not depend on the parameters)
        from ._limits import mapped

        def log(v: Any) -> Any:
            return onp.log(onp.maximum(v, 0.0))

        logs = mapped(data, log, increasing=True)
        return onp.asarray(
            GumbelLEV._fit_from_surpyval_data(logs).params, dtype=float
        )

    def sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return GumbelLEV.sf(np.log(x), mu, sigma)

    def ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return GumbelLEV.ff(np.log(x), mu, sigma)

    def df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return np.exp(self.log_df(x, mu, sigma))

    def hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        x = onp.asarray(x, dtype=float)
        safe = onp.where(x > 0.0, x, 1.0)
        out = GumbelLEV.hf(onp.log(safe), mu, sigma) / safe
        return np.where(x > 0.0, out, 0.0)

    def Hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return GumbelLEV.Hf(np.log(x), mu, sigma)

    def log_sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return GumbelLEV.log_sf(np.log(x), mu, sigma)

    def log_ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return GumbelLEV.log_ff(np.log(x), mu, sigma)

    def log_df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        # At x = 0 the density is 0: log_df is -inf (the GumbelLEV's at
        # -inf less log 0 would be nan)
        x = onp.asarray(x, dtype=float)
        safe = onp.where(x > 0.0, x, 1.0)
        log_x = onp.log(safe)
        out = GumbelLEV.log_df(log_x, mu, sigma) - log_x
        return np.where(x > 0.0, out, -np.inf)

    def qf(self, u: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return np.exp(GumbelLEV.qf(u, mu, sigma))

    def isf(self, s: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return np.exp(GumbelLEV.isf(s, mu, sigma))

    def mean(self, mu: Boxable, sigma: Boxable) -> Boxable:
        return self.moment(1, mu, sigma)

    def moment(self, m: int, mu: Boxable, sigma: Boxable) -> Boxable:
        """``E[X^m] = e^(m mu) Gamma(1 - m sigma)``, infinite where
        ``m sigma >= 1``."""
        from autograd.scipy.special import gamma

        with onp.errstate(all="ignore"):
            out = np.exp(m * mu) * gamma(1.0 - m * sigma)
        return np.where(m * sigma < 1.0, out, np.inf)

    def _var(self, mu: Any, sigma: Any) -> Any:
        return gamma_variance(np.exp(mu), -sigma)

    def entropy(self, mu: Boxable, sigma: Boxable) -> Boxable:
        """``1 + log(sigma) + gamma (1 + sigma) + mu``: the GumbelLEV's
        entropy plus ``E[log X] = mu + gamma sigma`` (the Jacobian)."""
        return 1.0 + np.log(sigma) + onp.euler_gamma * (1.0 + sigma) + mu

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return np.log(x)


_Frechet = _Frechet_("_Frechet")


def _to_the_frechet(limit: npt.NDArray, v: npt.NDArray) -> npt.NDArray:
    """The ExpoWeibull at ``v`` on the ridge to its Frechet limit, whose
    fit is ``limit``: the Frechet's ``mu`` and the log of its ``sigma``,
    each from the limit's, and ``w``, ``1 / log(mu)`` of the member, 0 at
    the limit.

    With ``L = log(mu)`` and ``beta = 1 / (sigma L)``, ``log(-log F)`` is
    ``-(e^(beta z) - 1) / (beta sigma)`` for ``z = log(x) - mu``, but for
    terms of the size of ``1 / mu``: smooth in ``w`` at 0, where it is the
    Frechet's ``-z / sigma``."""
    at, sigma, most = limit[0] + v[0], limit[1] * onp.exp(v[1]), 1.0 / v[2]
    beta = 1.0 / (sigma * most)
    return onp.array([onp.exp(at - onp.log(most) / beta), beta, onp.exp(most)])


def _to_the_power_law(limit: npt.NDArray, v: npt.NDArray) -> npt.NDArray:
    """The ExpoWeibull at ``v`` on the ridge to its power-law limit, whose
    fit is ``limit``: the log of the power from the limit's, how far
    ``log(alpha)`` is past the log of the limit's end in units of ``1 /
    beta``, and ``w``, the member's ``mu``, 0 at the limit."""
    power, end = limit[0] * onp.exp(v[0]), limit[-1]
    beta = power / v[2]
    return onp.array([end * onp.exp(v[1] / beta), beta, v[2]])


class _LimitAndMember:
    """A limit's fitted model, as ``_NextToALimit`` gives it to be asked
    for functions: it answers everything as the ``limit`` does, but that
    each list of functions of the parameters (``Parametric``'s methods
    named ``..._plain_fns``) comes with the ``member`` family's own, in
    pairs."""

    def __init__(self, limit: Any, member: Any) -> None:
        self._limit, self._member = limit, member

    def __getattr__(self, name: str) -> Any:
        if name in ("_limit", "_member"):  # (not set yet: a copy)
            raise AttributeError(name)
        own = getattr(self._limit, name)
        if not name.endswith("_plain_fns"):
            return own
        members = getattr(self._member, name)
        return lambda *args: list(zip(own(*args), members(*args)))


class _NextToALimit:
    """The likelihood-ratio searches of a limit of the ExpoWeibull
    (``limit``'s own, ``ParametricSearches``), whose bounds on a function
    go on from the limit's to the members next to it.

    Such a member can fit better than the limit and reach a little
    further: a bound was 0.1% to 0.2% short, in silence, where it was the
    limit's own end or where the family's search stalled on the way to it
    (#2084). ``place`` gives the member at a point of coordinates in which
    the likelihood is smooth up to the limit (``_to_the_frechet``,
    ``_to_the_power_law``), so one search from beside the limit's fit
    finds the end there, in about 100 likelihoods.

    The searches of ``family`` ask these for the limit's bound at the
    critical value that the limit leaves (``_lr_widen``), and take it
    where it is further out than their own. So an end is only ever moved
    outwards, and to a member that was found in the region."""

    #: Where the search starts on each ridge: the first two coordinates of
    #: the limit's fit, and two places in ``w``.
    _STARTS = {
        _to_the_frechet: (0.0, 0.0, (0.04, 0.01)),
        _to_the_power_law: (0.0, 1.0, (0.02, 0.002)),
    }
    #: The most times it is started again from its own answer.
    _AGAIN = 6
    #: At how many places the way to an answer is tried, and at how many
    #: where a bound is taken out over it (``closely``).
    _TRIED, _CLOSE = 9, 64
    #: An end is given this much (of its log, or its logit) short of the
    #: member's, so that one the family's search has found stays as it is.
    _HAIR = 1e-7
    #: The ``beta`` at which the best members away from the power law are
    #: found, in units of its power (``_away``), and where those near the
    #: law and those far from it part: a function can have an end on each.
    _BETAS = onp.geomspace(200.0, 0.1, 16)
    _PART = 7.0
    #: How far one such search goes, in each log, before it is started
    #: again: the likelihood falls off a cliff beside the last failure, and
    #: a longer step went over it and did not come back.
    _REACH = 1.0
    #: Below this it is not made shorter.
    _LEAST_REACH = 0.05

    def __init__(self, limit: Any, family: Any, place: Callable) -> None:
        from surpyval.univariate.parametric._likelihood_ratio import (
            ParametricSearches,
        )

        self._limit = limit
        self._own = ParametricSearches(limit)
        self._family = family
        self._place = place
        self._tried = self._TRIED
        self._kept: list[tuple[float, npt.NDArray]] = []

    def closely(self) -> _NextToALimit:
        """These searches, with the way to each answer tried at more
        places."""
        out = copy.copy(self)
        out._tried = self._CLOSE
        return out

    @classmethod
    def follow(cls, limit: Any, family: Any, place: Callable) -> None:
        """Have ``limit``, a limit of the fitted model ``family``, asked
        for its bounds through these searches."""
        limit.__dict__["_lr_searches_kept"] = cls(limit, family, place)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or "_own" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["_own"], name)

    @property
    def model(self) -> Any:
        """What a function's bounds are asked for with (``limit_fns``)."""
        return _LimitAndMember(self._limit, self._family)

    def _cb_lr_at(
        self,
        t: Any,
        on: str,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """The limit's bounds on ``on`` at ``t``, each taken out to the
        members next to it. ``sf``, ``ff`` and ``Hf`` all come from the
        logit of ``sf``, so that they agree."""
        left: list[tuple[int, float]] = []
        found = self._own._cb_lr_at(t, on, crit, bound, left)
        dist = self._family.dist
        times = onp.atleast_1d(onp.asarray(t, dtype=float))
        if on in ("hf", "df"):
            of, sense = getattr(dist, on), 1.0

            def psi(time: float, theta: npt.NDArray) -> float:
                return float(onp.log(of(time, *theta)))

            to_value: Callable = onp.exp
        else:
            sense = 1.0 if on in ("sf", "R") else -1.0

            def psi(time: float, theta: npt.NDArray) -> float:
                return sense * float(
                    dist.log_sf(time, *theta) - dist.log_ff(time, *theta)
                )

            def to_value(v: float) -> float:
                if on == "Hf":
                    return float(onp.logaddexp(0.0, v))
                return float(onp.exp(-onp.logaddexp(0.0, -v)))

        return self._further(
            found,
            [functools.partial(psi, time) for time in times],
            to_value,
            crit,
            bound,
            left,
            unsettled,
        )

    def _summary_cb_lr_at(
        self,
        fns: list,
        crit: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> npt.NDArray:
        """The limit's bounds on ``fns`` (``_lr_plain_fns``), each taken
        out to the members next to it."""
        left: list[tuple[int, float]] = []
        found = self._own._summary_cb_lr_at(
            [f for f, _ in fns], crit, bound, what, scale, left
        )

        def psi(f: Callable, theta: npt.NDArray) -> float:
            return float(onp.log(f(theta)))

        return self._further(
            found,
            [functools.partial(psi, f) for _, f in fns],
            onp.exp,
            crit,
            bound,
            left,
            unsettled,
        )

    def _further(
        self,
        found: Any,
        psis: list[Callable],
        to_value: Callable,
        crit: float,
        bound: str,
        left: list[tuple[int, float]],
        unsettled: list[tuple[int, float]] | None,
    ) -> npt.NDArray:
        """The bounds ``found`` of the limit, each the member's where that
        is further out. ``left`` are those the limit's search left
        unsettled: they go to ``unsettled`` but where the member's is
        taken."""
        out = onp.array(found, dtype=float)
        ends = out.reshape(len(psis), -1)
        most = self._own._lr_reference_nll() + crit / 2.0
        sides = {"two-sided": (-1.0, 1.0), "lower": (-1.0,)}.get(bound, (1.0,))
        taken = set()
        for i, psi in enumerate(psis):
            for k, side in enumerate(sides):
                at = ends[i, k]
                if onp.isnan(at) or at == side * onp.inf:
                    continue
                with ignoring_warnings(), onp.errstate(all="ignore"):
                    end = self._extreme(psi, side, most)
                    far = self._extreme_away(psi, side, most)
                    if end is None or (
                        far is not None and side * far > side * end
                    ):
                        end = far
                    value = (
                        onp.nan
                        if end is None
                        else float(to_value(end - side * self._HAIR))
                    )
                if side * value > side * at:
                    ends[i, k] = value
                    taken.add((i, side))
        if unsettled is not None:
            unsettled.extend(end for end in left if end not in taken)
        return out

    def _extreme(
        self, psi: Callable, side: float, most: float
    ) -> float | None:
        """The furthest ``psi`` on ``side`` among the members next to the
        limit whose negative log-likelihood is ``most`` or less, or
        ``None`` where the search found none that is joined to the limit
        within the region."""
        limit = onp.asarray(self._limit.params, dtype=float)
        neg_ll = self._family._lr_searches()._lr_raw_neg_ll
        first, second, places = self._STARTS[self._place]
        tried = self._tried

        def member(z: npt.NDArray) -> npt.NDArray:
            # (the search moves the log of w)
            return self._place(limit, onp.array([z[0], z[1], onp.exp(z[2])]))

        def room(z: npt.NDArray) -> float:
            value = most - float(neg_ll(member(z)))
            return value if onp.isfinite(value) else -1e10

        def cost(z: npt.NDArray) -> float:
            value = -side * psi(member(z))
            return value if onp.isfinite(value) else 1e10

        def joined(z: npt.NDArray) -> bool:
            """Whether all of the way straight from the limit's fit to
            ``z`` is in the region, but for the members too near the
            limit for their parameters to be doubles."""
            for share in onp.arange(1, tried + 1) / (tried + 1.0):
                at = onp.array(
                    [
                        first + share * (z[0] - first),
                        second + share * (z[1] - second),
                        onp.log(share) + z[2],
                    ]
                )
                if -1e10 < room(at) < -1e-8:
                    return False
            return True

        best = onp.inf
        for place in places:
            z = onp.array([first, second, onp.log(place)])
            value, _ = self._descend(cost, room, z, joined)
            best = min(best, value)
        return -side * best if abs(best) < 1e9 else None

    def _member(self, z: npt.NDArray) -> npt.NDArray:
        """The member with the logs of the median, ``beta`` and ``mu`` at
        ``z``."""
        beta, mu = onp.exp(z[1:])
        scale = float(self._family.dist.qf(0.5, 1.0, beta, mu))
        return onp.array([onp.exp(z[0]) / scale, beta, mu])

    def _away(self) -> list[tuple[float, npt.NDArray]]:
        """The best members at each of ``_BETAS``, from the power law's side
        on, as ``(nll, z)`` (``_member``), kept; none for the Frechet.

        Next to the power law the likelihood is nearly level in ``beta``,
        and the level can allow members with a ``beta`` of a few units or
        less as well, far away along a narrow region: a search from a fit
        that is next to the law did not go there, and gave the law's own
        end for the region's (0.4769 for 0.4080, on 20 units)."""
        if self._place is not _to_the_power_law:
            return []
        if not self._kept:
            from scipy.optimize import minimize

            neg_ll = self._family._lr_searches()._lr_raw_neg_ll
            power, end = float(self._limit.params[0]), self._limit.params[-1]
            middle = float(onp.log(end) + onp.log(0.5) / power)
            at = onp.array([middle, onp.log(1.0 / self._BETAS[0])])
            for beta in onp.log(self._BETAS * power):

                def cost(v: npt.NDArray, beta: float = beta) -> float:
                    z = onp.array([v[0], beta, v[1]])
                    value = float(neg_ll(self._member(z)))
                    return value if onp.isfinite(value) else 1e10

                best = minimize(
                    cost,
                    at,
                    method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-6},
                )
                at = best.x
                z = onp.array([at[0], beta, at[1]])
                self._kept.append((float(best.fun), z))
        return self._kept

    def _along(self) -> list[tuple[float, npt.NDArray]]:
        """The best members at each ``beta`` from next to the power law to
        the fit's, as ``(nll, z)`` (``_member``), kept: those of
        ``_away``, and before them five nearer the law, where the level can
        begin to allow them."""
        if "_way" not in self.__dict__:
            fit = float(onp.log(self._family.params[1]))
            far = self._away()
            nearer: list[tuple[float, npt.NDArray]] = []
            at = far[0][1] if far else onp.zeros(3)
            for _ in range(5 if far else 0):
                at = at + onp.log(5.0) * onp.array([0.0, 1.0, -1.0])
                beta = float(onp.exp(at[1]))
                nll, theta = self._least(1, beta, [onp.log(self._member(at))])
                at = onp.log(theta)
                at[0] = onp.log(float(self._family.dist.qf(0.5, *theta)))
                nearer.insert(0, (nll, at))
            self._way = nearer + [one for one in far if one[1][1] > fit]
        return self._way

    def _peak(self) -> tuple[float, npt.NDArray] | None:
        """The member at the peak between the fit and the power law of the
        least negative log-likelihood at each ``beta``, as ``(nll,
        theta)``, kept; ``None`` where it only falls or only rises on the
        way."""
        if "_peaked" not in self.__dict__:
            from scipy.optimize import minimize_scalar

            self._peaked: tuple[float, npt.NDArray] | None = None
            way = self._along()
            top = max(range(len(way)), key=lambda k: way[k][0], default=0)
            if 0 < top < len(way) - 1:
                start = way[top][1]

                def at(beta: float) -> tuple[float, npt.NDArray]:
                    held = onp.array([start[0], beta, start[2]])
                    held[2] -= beta - start[1]
                    theta = onp.log(self._member(held))
                    return self._least(1, float(onp.exp(beta)), [theta])

                best = minimize_scalar(
                    lambda beta: -at(beta)[0],
                    bounds=(way[top + 1][1][1], way[top - 1][1][1]),
                    method="bounded",
                    options={"xatol": 1e-3},
                )
                self._peaked = at(float(best.x))
        return self._peaked

    def _least(
        self, idx: int, value: float, starts: list[npt.NDArray]
    ) -> tuple[float, npt.NDArray]:
        """The least negative log-likelihood with parameter ``idx`` at
        ``value``, and the parameters there, by a search from each of
        ``starts`` (the logs of the parameters)."""
        from scipy.optimize import minimize

        neg_ll = self._family._lr_searches()._lr_raw_neg_ll

        def cost(v: npt.NDArray) -> float:
            if not (onp.abs(v) < 300).all():
                return 1e10
            got = float(neg_ll(onp.insert(onp.exp(v), idx, value)))
            return got if onp.isfinite(got) else 1e10

        found = []
        for start in starts:
            at = onp.delete(start, idx)
            for _ in range(2):
                best = minimize(
                    cost,
                    at,
                    method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 600},
                )
                at = best.x
            found.append(
                (float(best.fun), onp.insert(onp.exp(at), idx, value))
            )
        return min(found, key=lambda one: one[0])

    def gap(
        self, idx: int, most: float, way: float, end: float
    ) -> tuple[float, float] | None:
        """``ExpoWeibull_._lr_parameter_gap``, for a region of the members
        with a negative log-likelihood of ``most`` or less."""
        from scipy.optimize import brentq

        peak = self._peak()
        if peak is None or not peak[0] > most:
            return None
        past = onp.log(peak[1][1])
        inside = [one for one in self._along() if one[1][1] > past]
        # (the one nearest the fit that is well inside, not on its edge)
        well = (min(nll for nll, _ in inside) + most) / 2 if inside else most
        inside = [one for one in inside if one[0] <= well < most]
        if not inside:
            return None
        fit = onp.asarray(self._family.params, dtype=float)
        within = float(self._member(inside[-1][1])[idx])
        top = float(peak[1][idx])
        if not (
            way * (top - fit[idx]) > 0
            and way * (within - top) > 0
            and way * (end - top) > 0
        ):
            return None
        starts = [onp.log(peak[1]), onp.log(fit)]
        if not self._least(idx, top, starts)[0] > most:
            return None
        last = [onp.log(fit)]

        def over(v: float) -> float:
            nll, theta = self._least(idx, float(onp.exp(v)), last)
            if nll < most:
                last[0] = onp.log(theta)
            return nll - most

        a, b = float(onp.log(fit[idx])), float(onp.log(top))
        first = float(onp.exp(brentq(over, a, b, xtol=1e-10, rtol=1e-12)))
        return first, within

    def _extreme_away(
        self, psi: Callable, side: float, most: float
    ) -> float | None:
        """``_extreme``, from the best members away from the power law
        (``_away``) that the level allows, as far as they are joined to it
        one after the other."""
        starts: list[npt.NDArray] = []
        neg_ll = self._family._lr_searches()._lr_raw_neg_ll

        def room(z: npt.NDArray) -> float:
            value = most - float(neg_ll(self._member(z)))
            return value if onp.isfinite(value) else -1e10

        def cost(z: npt.NDArray) -> float:
            value = -side * psi(self._member(z))
            return value if onp.isfinite(value) else 1e10

        def joined(a: npt.NDArray, b: npt.NDArray) -> bool:
            shares = onp.arange(1, self._tried + 1) / (self._tried + 1.0)
            return all(room(a + s * (b - a)) >= -1e-8 for s in shares)

        for nll, z in self._away():
            if not nll <= most or (starts and not joined(starts[-1], z)):
                break
            starts.append(z)
        best = onp.inf

        def reached(z: npt.NDArray) -> bool:
            # (they are joined to one another: straight from any of them)
            order = sorted(starts, key=lambda a: abs(a[1] - z[1]))
            return any(joined(a, z) for a in order)

        near = int(onp.sum(self._BETAS[: len(starts)] > self._PART))
        parts = [part for part in (starts[:near], starts[near:]) if part]
        chosen = {id(z): z for z in (min(p, key=cost) for p in parts)}
        for z in (part[len(part) // 2] for part in parts[1:]):
            chosen[id(z)] = z
        for z in starts[-1:]:
            chosen[id(z)] = z
        for z in chosen.values():
            value, _ = self._descend(cost, room, z, reached, self._REACH)
            best = min(best, value)
        return -side * best if abs(best) < 1e9 else None

    def _descend(
        self,
        cost: Callable,
        room: Callable,
        z: npt.NDArray,
        joined: Callable,
        reach: float = onp.inf,
    ) -> tuple[float, npt.NDArray]:
        """The least ``cost`` where ``room`` is not below 0, and where, by
        a search from ``z`` that is started again from its own answer:
        SLSQP can stop short on the way, and say that it converged. An
        answer that is not ``joined`` is not taken; infinite where there is
        none. Each search goes no further than ``reach`` from where it
        starts in any coordinate, and one whose answer is outside the
        region, over a cliff of the likelihood, is started again with less
        of it."""
        from scipy.optimize import minimize

        value = onp.inf
        left = self._AGAIN
        while left:
            again = minimize(
                cost,
                z,
                method="SLSQP",
                bounds=(
                    None
                    if reach == onp.inf
                    else [(v - reach, v + reach) for v in z]
                ),
                constraints=[{"type": "ineq", "fun": room}],
                options={"ftol": 1e-10, "maxiter": 100},
            )
            if not (
                onp.isfinite(again.x).all()
                and room(again.x) >= -1e-8
                and joined(again.x)
            ):
                if not self._LEAST_REACH < reach < onp.inf:
                    break
                reach *= 0.3
                continue
            if not again.fun < value:
                break
            left -= 1
            gain, z, value = value - again.fun, again.x, float(again.fun)
            if gain < 1e-7:
                break
        return value, z
