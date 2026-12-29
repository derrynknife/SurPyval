"""
Pure-NumPy/SciPy autograd primitives for incomplete gamma and beta functions.

Replaces the abandoned autograd-gamma package. VJP approach:

  x-derivatives (analytical):
    Use autograd.numpy ops so that ArrayBox inputs (which appear when autograd
    computes Hessians by tracing through the backward pass) are handled
    correctly, giving correct second-order derivatives for the x (rate) param.

  shape-parameter derivatives (numerical central difference, traced):
    Each shape derivative is itself a ``primitive`` whose VJPs return
    numerical second derivatives (pure in a, mixed in the other shape
    parameter and in x). The first-order VJP therefore stays inside the
    autograd trace — both the cotangent ``g`` and the derivative factor are
    boxed — so Hessians through shape-parameter paths are correct. The
    previous implementation stripped the trace with ``getval`` on both
    factors, silently zeroing every second-derivative contribution through
    a shape parameter: censored/truncated Gamma and Beta fits got a
    corrupted (even asymmetric) covariance while their point estimates
    were fine (#270). Third- and higher-order derivatives are cut (the
    inner VJPs are plain numpy), which nothing in surpyval needs.

  The logs of the incomplete beta's tails (``betaincln``, ``betainccln``)
  take their shape derivatives analytically instead, from the continued
  fraction differentiated term by term (``_beta_log_shape_grad``, #621):
  to about 1e-15 against mpmath, where the five-point differences were
  1e-12 to 2e-4 off, in one pass for both shapes where the differences
  took eight evaluations. Their second derivatives are differences of
  those analytic first ones.
"""

import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd.extend import defvjp, primitive
from autograd.numpy.numpy_boxes import ArrayBox
from autograd.numpy.numpy_vjps import unbroadcast_f
from autograd.scipy.special import betaln as _ag_betaln
from autograd.scipy.special import gammaln as _ag_gammaln
from autograd.tracer import getval, isbox
from scipy.special import betainc as _sc_betainc
from scipy.special import betaincc as _sc_betaincc
from scipy.special import digamma as _sc_digamma
from scipy.special import exp1 as _sc_exp1
from scipy.special import gammainc as _sc_gammainc
from scipy.special import gammaincc as _sc_gammaincc
from scipy.special import gammaln as _sc_gammaln
from scipy.special import polygamma as _sc_polygamma
from scipy.special import zeta as _sc_zeta

from surpyval.utils.saddle_point import (
    LARGE_SHAPE,
    gamma_logs_large,
    log_binomial_mass,
    log_gamma_density_large,
)

# The value-or-box union the distributions use (see parametric_fitter):
# every boundary here may see a plain numpy value or an ArrayBox.
Boxable = npt.NDArray | float | ArrayBox

# Floor for the logs of the regularised incomplete functions: the smallest
# positive double, so log P / log Q stay exact down to scipy's underflow
# (1e-35 capped a Gamma cumulative hazard at 80.6, far short of the tail).
_LOG_EPS = float(np.finfo(float).tiny)
_EPS_H = np.finfo(float).eps ** (1.0 / 3.0)
# log P is taken as log1p(-Q) where Q is below this (and log Q as
# log1p(-P)): the log of a probability within 1e-3 of 1 has lost the
# digits of its complement (up to all of them, #442), and one further away
# keeps its relative precision to within 1e3 * eps.
_COMPLEMENT = 1e-3
# ... and the log of a probability whose complement is below this is
# log1p of minus the complement, where log of the probability itself lost
# up to eps / complement of its value (2e-13 at a complement of 1e-3).
# Below it the loss is at most 10 eps.
_LOG1P_FROM = 0.1
_LN2 = float(np.log(2.0))
# A probability is below _LOG1P_FROM only where its complement, as scipy
# computes it (to 1e-14), is above this.
_NEAR_ONE = 0.89


def _where_near_one(
    f: Callable, args: tuple, complement: npt.NDArray
) -> npt.NDArray:
    """``f(*args)`` where ``complement`` (f's complement, computed) is above
    ``_NEAR_ONE``, and 1 elsewhere: where f is below ``_LOG1P_FROM`` (the
    only place the callers use it, besides choosing a side) it is f, to
    the bit. Each incomplete function costs as much as its complement, and
    computing both everywhere doubled the cost of a censored fit."""
    complement = np.asarray(complement, dtype=float)
    out = np.ones(complement.shape)
    near = complement > _NEAR_ONE
    if np.any(near):
        out[near] = f(
            *(np.broadcast_to(v, complement.shape)[near] for v in args)
        )
    return out


def _step(v: Boxable) -> Boxable:
    """Exact floating-point step size for central differences."""
    h = np.maximum(np.abs(v) * _EPS_H, 1e-7)
    return (v + h) - v


def _cdiff(f: Callable, v: Boxable) -> Boxable:
    """5th-order central difference of a one-argument callable at v."""
    h = _step(v)
    return (-f(v + 2 * h) + 8 * f(v + h) - 8 * f(v - h) + f(v - 2 * h)) / (
        12 * h
    )


def _cdiff_second(f: Callable, v: Boxable) -> Boxable:
    """5-point second-derivative stencil of a one-argument callable at v."""
    h = _step(v)
    return (
        -f(v + 2 * h)
        + 16 * f(v + h)
        - 30 * f(v)
        + 16 * f(v - h)
        - f(v - 2 * h)
    ) / (12 * h * h)


def _cdiff1(f: Callable, a: Boxable, x: Boxable) -> Boxable:
    """5th-order central diff of f(a, x) w.r.t. a.

    Both a and x must be plain numpy values — call with getval().
    """
    return _cdiff(lambda aa: f(aa, x), a)


def _cdiff2_a(f: Callable, a: Boxable, b: Boxable, x: Boxable) -> Boxable:
    """5th-order central diff of f(a, b, x) w.r.t. a — all args plain numpy."""
    return _cdiff(lambda aa: f(aa, b, x), a)


def _cdiff2_b(f: Callable, a: Boxable, b: Boxable, x: Boxable) -> Boxable:
    """5th-order central diff of f(a, b, x) w.r.t. b — all args plain numpy."""
    return _cdiff(lambda bb: f(a, bb, x), b)


#: The most terms of the series and fraction of the incomplete gamma's
#: exact shape derivatives (``log_pq_da``, #797), and their tolerance.
_PQ_TERMS = 5000
_PQ_TOL = 4e-16


#: The shape below which ``d log Q / da`` is from its expansion at 0, whose
#: error, of order ``(a log x)^2``, is below that of ``1 - P`` there.
_SMALL_SHAPE = 1e-8


def _d_log_q_small_shape(a: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
    """``d log Q / da`` at a shape ``a`` next to 0 and an ``x`` up to 1.

    ``Gamma(a, x) = E1(x) + a J(x) + ...`` with ``J`` the integral of
    ``log(t) e^-t / t`` from ``x`` up, and ``-psi(a) = 1 / a + gamma +
    ...``, so it is ``1 / a + gamma + J / E1``. ``J`` is integrated term
    by term, its constant the coefficient of ``a`` in ``Gamma(a)``."""
    lx = np.log(x)
    j = np.euler_gamma**2 / 2 + np.pi**2 / 12 - lx**2 / 2
    term = np.ones(x.shape)
    for k in range(1, 21):  # (x^k / k!, below 1e-18 at the last)
        term = term * -x / k
        j = j - term * (lx / k - 1.0 / k**2)
    return 1.0 / a + (np.euler_gamma + j / _sc_exp1(x))


def _log_pq_shape_derivatives(a: npt.NDArray, x: npt.NDArray) -> tuple:
    """``(d log P / da, d log Q / da, converged)`` of the regularised
    incomplete gamma at shapes ``a > 0`` and times ``0 < x < inf``,
    elementwise, each to rounding (#797).

    Below ``x = a + 1`` from the series of P, ``P = x^a e^-x / Gamma(a +
    1) S`` with ``S = sum_n t_n``, ``t_n = t_{n-1} x / (a + n)``, whose
    terms' derivatives are carried along with them, ``t_n' = (t_{n-1}' x
    - t_n) / (a + n)``: ``d log P = log x - psi(a + 1) + S' / S``, and
    ``d log Q = -(P / Q) d log P`` (P is there below about 0.6). At or
    above it from Legendre's continued fraction of Q by the modified
    Lentz method (Numerical Recipes' ``gser`` and ``gcf``), each step's
    derivative in ``a`` carried along it: ``d log Q = log x - psi(a) + h'
    / h``, and ``d log P = -(Q / P) d log Q``. No difference is taken;
    the five-point differences these replace were up to 4e-9 off mpmath's
    (at ``a = 0.5``, ``x = 1``), these 1e-14. ``converged`` is False
    where neither settled within ``_PQ_TERMS`` terms."""
    a, x = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(x, dtype=float)
    )
    d_log_p = np.full(a.shape, np.nan)
    d_log_q = np.full(a.shape, np.nan)
    converged = np.zeros(a.shape, dtype=bool)
    lx = np.log(x)
    series = x < a + 1.0
    with np.errstate(all="ignore"):
        if np.any(series):
            aa, xx = a[series], x[series]
            t = np.ones(aa.shape)
            dt = np.zeros(aa.shape)
            total, d_total = t.copy(), dt.copy()
            done = np.zeros(aa.shape, dtype=bool)
            for n in range(1, _PQ_TERMS):
                inv = 1.0 / (aa + n)
                t_new = t * xx * inv
                dt = (dt * xx - t_new) * inv
                t = t_new
                total += t
                d_total += dt
                # (checked every fourth term: the checks cost as much as
                # the terms, and a converged sum takes no harm from more)
                if n % 4 == 0:
                    done = (np.abs(t) <= _PQ_TOL * total) & (
                        np.abs(dt) <= _PQ_TOL * np.abs(d_total)
                    )
                    if np.all(done):
                        break
            dlp = lx[series] - _sc_digamma(aa + 1.0) + d_total / total
            log_p = (
                aa * lx[series] - xx - _sc_gammaln(aa + 1.0) + np.log(total)
            )
            p_val = np.exp(log_p)
            d_log_p[series] = dlp
            dlq = -p_val / (1.0 - p_val) * dlp
            # (at a shape next to 0, P is 1 to rounding)
            small = aa < _SMALL_SHAPE
            if np.any(small):
                dlq[small] = _d_log_q_small_shape(aa[small], xx[small])
            d_log_q[series] = dlq
            converged[series] = done
        frac = ~series
        if np.any(frac):
            aa, xx = a[frac], x[frac]
            tiny = 1e-300
            b = xx + 1.0 - aa
            c = np.full(aa.shape, 1.0 / tiny)
            dc = np.zeros(aa.shape)
            d = 1.0 / b
            dd = d * d  # d(1 / b)/da, with db/da = -1
            h, dh = d.copy(), dd.copy()
            done = np.zeros(aa.shape, dtype=bool)
            # (From x >= a + 1 the denominators stay away from 0: no
            # guard against one is needed, and a point that is not finite
            # is not converged, so is differenced instead.)
            for i in range(1, _PQ_TERMS):
                an = -i * (i - aa)
                b += 2.0
                inv_c = 1.0 / c
                d_big_d = i * d + an * dd - 1.0
                dc = i * inv_c - an * dc * inv_c * inv_c - 1.0
                c = b + an * inv_c
                d = 1.0 / (an * d + b)
                dd = -d_big_d * d * d
                delta = d * c
                dh_new = dh * delta + h * (dd * c + d * dc)
                h = h * delta
                if i % 4 == 0:
                    done = (np.abs(delta - 1.0) <= _PQ_TOL) & (
                        np.abs(dh_new - dh) <= _PQ_TOL * np.abs(dh_new)
                    )
                    dh = dh_new
                    if np.all(done):
                        break
                else:
                    dh = dh_new
            dlq = lx[frac] - _sc_digamma(aa) + dh / h
            log_q = aa * lx[frac] - xx - _sc_gammaln(aa) + np.log(h)
            q_val = np.exp(log_q)
            d_log_q[frac] = dlq
            d_log_p[frac] = -q_val / (1.0 - q_val) * dlq
            converged[frac] = done
    return d_log_p, d_log_q, converged


#: The shape below which the second derivatives of ``log Q`` and ``log P``
#: through the shape are exact (:func:`_log_q_second`,
#: :func:`_log_p_second`), not differences. Those of ``log Q`` are of size
#: ``1 / a^2``, and a left-truncated Gamma's curvature is what is left of
#: them when the truncation's are taken from the density's. A
#: GeneralizedGamma's shape is ``1 / Q^2``, and on intervals its curvature
#: along a level line is what is left of both.
_SECOND_SHAPE = 0.1

#: The shape from which ``d2 P / da2`` is a second difference of ``P``: past
#: ``x = a`` the exact ``d log P / da`` is itself good to only 6e-12 at a
#: shape of 1e4 and 1e-10 at 1e5, and its difference divides that by the
#: step. The variance of the shape magnifies it by twice the shape, or so.
_LARGE_SECOND = 3000.0

_LEGENDRE = np.polynomial.legendre.leggauss(32)


def _log_q_second(a: npt.NDArray, x: npt.NDArray) -> tuple:
    """``(d2 log Q / da2, d2 log Q / da dx)`` of the regularised incomplete
    gamma at shapes ``0 < a < _SECOND_SHAPE`` and times ``0 < x < inf``.

    ``Q = Gamma(a, x) / Gamma(a)``, and the derivatives of ``log Gamma(a,
    x)`` in the shape are the mean and the variance of ``log t`` under the
    density ``t^(a - 1) e^-t`` beyond ``x``. So the first is ``var -
    trigamma(a)`` and the second ``(mean - log x) f / Q``, ``f`` the Gamma
    density at ``x``. The moments are integrals in ``u = log t`` of
    ``exp(a u - e^u)``, by 32 points on each of four stretches, up to
    where ``e^-t`` is 1e-19 of its value at ``x``."""
    nodes, weights = _LEGENDRE
    lx = np.log(x)
    # (below u = -40 the e^-t is 1 to rounding)
    inner = [np.maximum(lx, u) for u in (-40.0, -10.0, -1.0)]
    ends = [lx, *inner, np.log(x + 45.0)]
    from_lx, w = [], []
    for low, high in zip(ends[:-1], ends[1:]):
        half = 0.5 * (high - low)[..., None]
        v = (low - lx)[..., None] + half * (1.0 + nodes)
        # (e^u - x = x (e^v - 1), so that a large x is not taken from itself)
        rise = a[..., None] * v - x[..., None] * np.expm1(v)
        from_lx.append(v)
        w.append(half * weights * np.exp(rise))
    v, mass = np.concatenate(from_lx, axis=-1), np.concatenate(w, axis=-1)
    total = mass.sum(axis=-1)
    mean = (mass * v).sum(axis=-1) / total
    var = (mass * (v - mean[..., None]) ** 2).sum(axis=-1) / total
    # f / Q = x^(a - 1) e^-x / Gamma(a, x), and Gamma(a, x) = x^a e^-x total
    return var - _sc_polygamma(1, a), mean / (x * total)


#: The x up to which the second derivatives of ``log P`` at a small shape
#: are from its series, whose terms are then few; past it, from those of
#: ``log Q``.
_P_SERIES_TO = 10.0


def _log_p_second(a: npt.NDArray, x: npt.NDArray) -> tuple:
    """``(d2 log P / da2, d2 log P / da dx)`` of the regularised incomplete
    gamma at shapes ``0 < a < _SECOND_SHAPE`` and times ``0 < x < inf``.

    ``P = x^a e^-x / Gamma(a + 1) S`` with ``S`` the series of
    :func:`_log_pq_shape_derivatives`, whose terms' first two derivatives in
    ``a`` are carried along with them: ``t'' = (t_(n-1)'' x - 2 t') / (a +
    n)``. Those of each order are of one sign, so nothing cancels in a sum.
    The first is then ``S'' / S - (S' / S)^2 - trigamma(a + 1)``, and the
    second the derivative of ``d log P / dx = a / (x S)``. Past
    ``_P_SERIES_TO``, where P is within 1e-6 of 1, they are ``log(1 -
    Q)``'s, by :func:`_log_q_second`."""
    second = np.empty(a.shape)
    mixed = np.empty(a.shape)
    near = x <= _P_SERIES_TO
    if np.any(near):
        aa, xx = a[near], x[near]
        t, dt, d2t = np.ones(aa.shape), np.zeros(aa.shape), np.zeros(aa.shape)
        total, d_total, d2_total = t.copy(), dt.copy(), d2t.copy()
        for n in range(1, _PQ_TERMS):
            inv = 1.0 / (aa + n)
            t = t * xx * inv
            dt = (dt * xx - t) * inv
            d2t = (d2t * xx - 2.0 * dt) * inv
            total += t
            d_total += dt
            d2_total += d2t
            # (the last to settle: a derivative adds a factor of log n)
            if np.all(d2t <= _PQ_TOL * d2_total):
                break
        first = d_total / total
        second[near] = d2_total / total - first**2 - _sc_polygamma(1, aa + 1.0)
        mixed[near] = (1.0 - aa * first) / (xx * total)
    far = ~near
    if np.any(far):
        aa, xx = a[far], x[far]
        q = _sc_gammaincc(aa, xx)
        odds = q / (1.0 - q)
        d_log_q = _log_pq_shape_derivatives(aa, xx)[1]
        second[far] = -odds * (
            _log_q_second(aa, xx)[0] + (1.0 + odds) * d_log_q**2
        )
        density = np.exp(_log_gamma_density(aa, xx)) / (1.0 - q)
        mixed[far] = density * (np.log(xx) - _sc_digamma(aa) + odds * d_log_q)
    return second, mixed


def log_pq_da(which: int) -> Callable:
    """The exact shape derivative of log P (``which`` 0) or log Q (1),
    ``f(a, x)`` in plain numpy (:func:`_log_pq_shape_derivatives`);
    ``nan`` where that did not converge, or at an ``x`` of 0 or inf
    (``_make_da_primitive`` differences those)."""

    def f_a(a: Boxable, x: Boxable) -> npt.NDArray:
        a_arr, x_arr = np.broadcast_arrays(
            np.asarray(a, dtype=float), np.asarray(x, dtype=float)
        )
        inside = (x_arr > 0) & np.isfinite(x_arr) & (a_arr > 0)
        out = np.full(a_arr.shape, np.nan)
        if np.any(inside):
            found = _log_pq_shape_derivatives(a_arr[inside], x_arr[inside])
            value = found[which]
            out[inside] = np.where(
                found[2] & np.isfinite(value), value, np.nan
            )
        return out

    return f_a


def _make_da_primitive(
    f: Callable,
    dfdx: Callable,
    f_a: "Callable | None" = None,
    small: "Callable | None" = None,
    f_a_second: "Callable | None" = None,
) -> Callable:
    """Traced first derivative w.r.t. the shape parameter of f(a, x).

    Returns a primitive ``f_da(a, x) = df/da`` whose own VJPs are the
    numerical second derivatives d2f/da2 and d2f/dadx, so a Hessian pass
    through ``f_da`` picks up the correct curvature (further orders cut).

    The mixed derivative d2f/dadx is the difference in ``a`` of ``dfdx``,
    f's analytic derivative in x (plain numpy). It was the difference in
    x of the difference in a, whose step in x has a floor of 1e-7: at an
    x below 2e-7 its stencil reached a negative x, where the incomplete
    gamma is NaN, and the NaN reached every entry of a Hessian through x
    (a GammaAFT whose coefficients ran off to -23, its censored rows at
    x ~ 1e-10, #634). The step in ``a`` is relative to it, and ``a`` is
    positive.

    With ``f_a``, f's exact derivative in the shape where it is not
    ``nan`` (``log_pq_da``, #797), ``df/da`` is that: the five-point
    differences of ``f`` were up to 4e-9 off mpmath's for the logs of the
    incomplete gamma below x = 30. ``d2f/da2`` is then the difference of
    that first derivative.

    With ``small``, the exact ``(d2f/da2, d2f/dadx)`` at arrays of shapes
    below ``_SECOND_SHAPE``, those are used there. The step has a floor of
    1e-7, so the differences were off by more than a truncated Gamma's
    curvature at a shape of 1e-3, and ``nan`` below 2e-7 (#2043).

    ``f_a_second`` is an exact ``df/da`` too, for ``d2f/da2`` alone: the
    value stays the difference of ``f``, so that nothing which follows the
    gradient moves (a fit's estimates). It is used below a shape of
    ``_LARGE_SECOND``.
    """

    def exact_if_small(
        which: int, found: Boxable, a: Boxable, x: Boxable
    ) -> Boxable:
        if small is None or not np.any(np.asarray(a) < _SECOND_SHAPE):
            return found
        a_b, x_b, out = np.broadcast_arrays(
            np.asarray(a, dtype=float),
            np.asarray(x, dtype=float),
            np.asarray(found, dtype=float),
        )
        at = (a_b > 0) & (a_b < _SECOND_SHAPE) & (x_b > 0) & np.isfinite(x_b)
        out = np.array(out)
        with np.errstate(all="ignore"):
            out[at] = small(a_b[at], x_b[at])[which]
        return out if out.ndim else float(out)

    def first(a: Boxable, x: Boxable) -> Boxable:
        if f_a is None:
            return _cdiff1(f, a, x)
        out = np.array(f_a(a, x), dtype=float)
        missing = np.isnan(out)
        if np.any(missing):
            # (only where the exact form did not settle)
            a_b, x_b = np.broadcast_arrays(
                np.asarray(a, dtype=float), np.asarray(x, dtype=float)
            )
            out[missing] = _cdiff1(f, a_b[missing], x_b[missing])
        return out if out.ndim else float(out)

    @primitive
    def f_da(a: Boxable, x: Boxable) -> Boxable:
        return first(a, x)

    def vjp_a(ans: Boxable, a: Boxable, x: Boxable) -> Callable:
        av, xv = getval(a), getval(x)
        if f_a is None:
            d2 = _cdiff_second(lambda aa: f(aa, xv), av)
            below = np.asarray(av) < _LARGE_SECOND
            if f_a_second is not None and np.any(below):
                with np.errstate(all="ignore"):
                    exact = _cdiff(lambda aa: f_a_second(aa, xv), av)
                d2 = np.where(below & np.isfinite(exact), exact, d2)
        else:
            d2 = exact_if_small(
                0, _cdiff(lambda aa: first(aa, xv), av), av, xv
            )
        return unbroadcast_f(a, lambda g: getval(g) * d2)

    def vjp_x(ans: Boxable, a: Boxable, x: Boxable) -> Callable:
        av, xv = getval(a), getval(x)
        with np.errstate(all="ignore"):
            mixed = exact_if_small(
                1, _cdiff(lambda aa: dfdx(aa, xv), av), av, xv
            )
        return unbroadcast_f(x, lambda g: getval(g) * mixed)

    defvjp(f_da, vjp_a, vjp_x)
    return f_da


def _log_gamma_density(a: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
    """``log(x^(a-1) e^-x / Gamma(a))``, the log of dP(a, x)/dx, in plain
    numpy (for the mixed derivatives of ``_make_da_primitive``)."""
    with np.errstate(all="ignore"):
        return np.asarray(
            _ag_log_gamma_density(
                np.asarray(a, dtype=float), np.asarray(x, dtype=float)
            )
        )


def _ag_log_gamma_density(a: Boxable, x: Boxable) -> Boxable:
    """``log(x^(a-1) e^-x / Gamma(a))`` in autograd numpy: directly, and
    at a shape of ``LARGE_SHAPE`` or more by the saddle-point form
    (``log_gamma_density_large``), whose terms do not cancel: the direct
    one's, of size a log a, lost 1e-2 of the log density at a shape of
    1e12, and with it the derivative of the logs of the tails in x, which
    a fit near a normal limit follows (#1300)."""
    direct = -x + anp.log(x) * (a - 1) - _ag_gammaln(a)
    a_v = np.asarray(getval(a), dtype=float)
    x_v = np.asarray(getval(x), dtype=float)
    large = (a_v >= LARGE_SHAPE) & (x_v > 0) & np.isfinite(x_v)
    if not np.any(large):
        return direct
    a_s = anp.where(large, a, LARGE_SHAPE)
    x_s = anp.where(large, x, LARGE_SHAPE)
    return anp.where(large, log_gamma_density_large(a_s, x_s), direct)


def _make_dab_primitives(f: Callable) -> tuple[Callable, Callable]:
    """Traced first derivatives w.r.t. both shape parameters of f(a, b, x).

    Returns primitives ``(f_da, f_db)`` whose VJPs are the numerical pure,
    cross and mixed-with-x second derivatives.
    """

    @primitive
    def f_da(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
        return _cdiff2_a(f, a, b, x)

    @primitive
    def f_db(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
        return _cdiff2_b(f, a, b, x)

    def _vals(
        a: Boxable, b: Boxable, x: Boxable
    ) -> tuple[Boxable, Boxable, Boxable]:
        return getval(a), getval(b), getval(x)

    def da_vjp_a(ans: Boxable, a: Boxable, b: Boxable, x: Boxable) -> Callable:
        av, bv, xv = _vals(a, b, x)
        d2 = _cdiff_second(lambda aa: f(aa, bv, xv), av)
        return unbroadcast_f(a, lambda g: getval(g) * d2)

    def da_vjp_b(ans: Boxable, a: Boxable, b: Boxable, x: Boxable) -> Callable:
        av, bv, xv = _vals(a, b, x)
        d2 = _cdiff(lambda bb: _cdiff2_a(f, av, bb, xv), bv)
        return unbroadcast_f(b, lambda g: getval(g) * d2)

    def da_vjp_x(ans: Boxable, a: Boxable, b: Boxable, x: Boxable) -> Callable:
        av, bv, xv = _vals(a, b, x)
        mixed = _cdiff(lambda xx: _cdiff2_a(f, av, bv, xx), xv)
        return unbroadcast_f(x, lambda g: getval(g) * mixed)

    def db_vjp_a(ans: Boxable, a: Boxable, b: Boxable, x: Boxable) -> Callable:
        av, bv, xv = _vals(a, b, x)
        d2 = _cdiff(lambda aa: _cdiff2_b(f, aa, bv, xv), av)
        return unbroadcast_f(a, lambda g: getval(g) * d2)

    def db_vjp_b(ans: Boxable, a: Boxable, b: Boxable, x: Boxable) -> Callable:
        av, bv, xv = _vals(a, b, x)
        d2 = _cdiff_second(lambda bb: f(av, bb, xv), bv)
        return unbroadcast_f(b, lambda g: getval(g) * d2)

    def db_vjp_x(ans: Boxable, a: Boxable, b: Boxable, x: Boxable) -> Callable:
        av, bv, xv = _vals(a, b, x)
        mixed = _cdiff(lambda xx: _cdiff2_b(f, av, bv, xx), xv)
        return unbroadcast_f(x, lambda g: getval(g) * mixed)

    defvjp(f_da, da_vjp_a, da_vjp_b, da_vjp_x)
    defvjp(f_db, db_vjp_a, db_vjp_b, db_vjp_x)
    return f_da, f_db


# ---------------------------------------------------------------------------
# gammainc  —  P(a, x), regularised lower incomplete gamma
# ---------------------------------------------------------------------------


def _large_shape(a_arr: npt.NDArray, x_arr: npt.NDArray) -> npt.NDArray:
    """Where the shape is large enough for ``gamma_logs_large`` (#1300)."""
    return (a_arr >= LARGE_SHAPE) & np.isfinite(a_arr) & (x_arr >= 0)


def _gammainc_raw(a: Boxable, x: Boxable) -> Boxable:
    out = _sc_gammainc(a, x)
    a_arr, x_arr = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(x, dtype=float)
    )
    large = _large_shape(a_arr, x_arr)
    if not np.any(large):
        return out
    out = np.array(out, dtype=float, ndmin=1).reshape(a_arr.shape).copy()
    out[large] = np.exp(gamma_logs_large(a_arr[large], x_arr[large])[0])
    return out if out.ndim else float(out)


@primitive
def gammainc(a: Boxable, x: Boxable) -> Boxable:
    return _gammainc_raw(a, x)


def _gammainc_da_exact(a: Boxable, x: Boxable) -> npt.NDArray:
    """``dP/da = P d log P / da``, ``nan`` where that is not known."""
    return _gammainc_raw(a, x) * _log_p_da(a, x)


_log_p_da = log_pq_da(0)

_gammainc_da = _make_da_primitive(
    _gammainc_raw,
    lambda a, x: np.exp(_log_gamma_density(a, x)),
    f_a_second=_gammainc_da_exact,
)

defvjp(
    gammainc,
    # d/da: numerical but traced — the product keeps both g and the
    # derivative factor boxed so Hessians through a are correct (#270)
    lambda ans, a, x: unbroadcast_f(a, lambda g: g * _gammainc_da(a, x)),
    # d/dx: analytical; anp.log handles ArrayBox x for correct Hessian
    lambda ans, a, x: unbroadcast_f(
        x, lambda g: g * anp.exp(_ag_log_gamma_density(a, x))
    ),
)

# ---------------------------------------------------------------------------
# gammaincln  —  log P(a, x)
# ---------------------------------------------------------------------------


def _gammaincln_raw(a: Boxable, x: Boxable) -> Boxable:
    a_arr, x_arr = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(x, dtype=float)
    )
    p = _sc_gammainc(a_arr, x_arr)
    q = _where_near_one(_sc_gammaincc, (a_arr, x_arr), p)
    with np.errstate(divide="ignore"):
        # log1p(-Q) where P is near 1, and rounds to it (#442)
        out = np.where(
            q < _LOG1P_FROM, np.log1p(-np.minimum(q, _LOG1P_FROM)), np.log(p)
        )
    # P(a, x) underflows (or goes subnormal) for small x and for x far
    # below a large a, where a clipped log would stop at -708 (#443).
    # There the series
    #   P = x^a e^-x / Gamma(a + 1) * sum_n x^n / ((a + 1) ... (a + n))
    # converges, its terms shrinking by x / (a + n) < 1; it is summed in
    # logs, and to -inf at x = 0.
    # (Not at a large shape, taken below: at x near a huge a the series
    # runs to its last term without converging, only to be overwritten.)
    large = _large_shape(a_arr, x_arr)
    tail = (p < 1e-280) & (x_arr < a_arr) & (x_arr > 0) & ~large
    if np.any(tail):
        at, xt = a_arr[tail], x_arr[tail]
        total = np.ones_like(xt)
        term = np.ones_like(xt)
        for k in range(1, 2000):
            term = term * xt / (at + k)
            total = total + term
            if np.all(term <= 1e-17 * total):
                break
        out[tail] = (
            at * np.log(xt) - xt - _sc_gammaln(at + 1.0) + np.log(total)
        )
    out = np.where(x_arr == 0, -np.inf, out)
    if np.any(large):
        # The saddle-point prefactor and Temme's expansion (#1300)
        out = np.array(out, dtype=float)
        out[large] = gamma_logs_large(a_arr[large], x_arr[large])[0]
    return out if out.ndim else float(out)


@primitive
def gammaincln(a: Boxable, x: Boxable) -> Boxable:
    return _gammaincln_raw(a, x)


_gammaincln_da = _make_da_primitive(
    _gammaincln_raw,
    lambda a, x: np.exp(_log_gamma_density(a, x) - _gammaincln_raw(a, x)),
    log_pq_da(0),
    _log_p_second,
)

defvjp(
    gammaincln,
    lambda ans, a, x: unbroadcast_f(a, lambda g: g * _gammaincln_da(a, x)),
    # d/dx of log P = (dP/dx)/P; ans = log P avoids recomputing P
    lambda ans, a, x: unbroadcast_f(
        x,
        lambda g: g * anp.exp(_ag_log_gamma_density(a, x) - ans),
    ),
)

# ---------------------------------------------------------------------------
# gammainccln  —  log Q(a, x) = log(1 − P(a, x))
# ---------------------------------------------------------------------------


#: The x from which the asymptotic series of log Q in ``_gammainccln_raw``
#: settles to rounding within the terms it takes, whatever the shape.
_SERIES_FROM = 50.0


def _gammainccln_raw(a: Boxable, x: Boxable) -> Boxable:
    a_arr, x_arr = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(x, dtype=float)
    )
    q = _sc_gammaincc(a_arr, x_arr)
    out = np.array(np.log(np.clip(q, _LOG_EPS, np.inf)), dtype=float)
    # log1p(-P) where Q is near 1, and rounds to it (#442)
    p = _where_near_one(_sc_gammainc, (a_arr, x_arr), q)
    out = np.where(p < _LOG1P_FROM, np.log1p(-np.minimum(p, _LOG1P_FROM)), out)
    # Q(a, x) underflows past ~1e-308 (x of ~700 for a small a), where
    # a clipped log would cap the Gamma cumulative hazard. There x >> a
    # and the asymptotic series
    #   log Q = (a-1) log x - x - log Gamma(a)
    #           + log(1 + (a-1)/x + (a-1)(a-2)/x^2 + ...)
    # is accurate; it is summed until the terms stop shrinking.
    #
    # At a small x only a shape below about 1e-256 has a Q so small, and
    # the series is no use there. Q is a * E1(x) to a relative error of the
    # order of a, so its log is exact.
    tail = (q < 1e-280) & (x_arr > a_arr) & np.isfinite(x_arr)
    near = tail & (x_arr < _SERIES_FROM)
    if np.any(near):
        out[near] = np.log(a_arr[near]) + np.log(_sc_exp1(x_arr[near]))
        tail &= ~near
    if np.any(tail):
        at, xt = a_arr[tail], x_arr[tail]
        total = np.ones_like(xt)
        term = np.ones_like(xt)
        for k in range(1, 30):
            nxt = term * (at - k) / xt
            if np.all(np.abs(nxt) >= np.abs(term)):
                break
            term = np.where(np.abs(nxt) < np.abs(term), nxt, 0.0)
            total = total + term
        out[tail] = (
            (at - 1.0) * np.log(xt) - xt - _sc_gammaln(at) + np.log(total)
        )
    # Q(a, inf) = 0 (the series is inf - inf there, #561)
    out = np.where(np.isposinf(x_arr), -np.inf, out)
    large = _large_shape(a_arr, x_arr)
    if np.any(large):
        # The saddle-point prefactor and Temme's expansion (#1300)
        out = np.array(out, dtype=float)
        out[large] = gamma_logs_large(a_arr[large], x_arr[large])[1]
    return out if out.ndim else float(out)


@primitive
def gammainccln(a: Boxable, x: Boxable) -> Boxable:
    return _gammainccln_raw(a, x)


_gammainccln_da = _make_da_primitive(
    _gammainccln_raw,
    lambda a, x: -np.exp(_log_gamma_density(a, x) - _gammainccln_raw(a, x)),
    log_pq_da(1),
    _log_q_second,
)

defvjp(
    gammainccln,
    lambda ans, a, x: unbroadcast_f(a, lambda g: g * _gammainccln_da(a, x)),
    # d/dx of log Q = -(dP/dx)/Q; negated, ans = log Q
    lambda ans, a, x: unbroadcast_f(
        x,
        lambda g: g * -anp.exp(_ag_log_gamma_density(a, x) - ans),
    ),
)

# ---------------------------------------------------------------------------
# betainc  —  B(a, b; x), regularised incomplete beta
# ---------------------------------------------------------------------------


@primitive
def betainc(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
    return _sc_betainc(a, b, x)


_betainc_da, _betainc_db = _make_dab_primitives(_sc_betainc)

defvjp(
    betainc,
    lambda ans, a, b, x: unbroadcast_f(a, lambda g: g * _betainc_da(a, b, x)),
    lambda ans, a, b, x: unbroadcast_f(b, lambda g: g * _betainc_db(a, b, x)),
    # d/dx: x^(a-1)*(1-x)^(b-1)/B(a,b); anp handles ArrayBox x
    lambda ans, a, b, x: unbroadcast_f(
        x,
        lambda g: g
        * anp.exp(
            (a - 1) * anp.log(x) + (b - 1) * anp.log(1 - x) - _ag_betaln(a, b)
        ),
    ),
)

# ---------------------------------------------------------------------------
# betaincln  —  log B(a, b; x)
# ---------------------------------------------------------------------------


# The Stirling series of ln Gamma(y) - [(y - 1/2) ln y - y + ln(2 pi)/2],
# as coefficients of 1/y, 1/y^3, ..., 1/y^15: enough for 1e-17 at y >= 10.
_STIRLING = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
    -3617.0 / 122400.0,
)
_ASYMPTOTIC_FROM = 10.0


def _stirling_remainder(y: Boxable) -> Boxable:
    r"""The remainder :math:`\mu(y)` of Stirling's formula for
    :math:`\ln \Gamma(y)`, for :math:`y \geq 10`."""
    inv2 = 1.0 / (y * y)
    total: Boxable = _STIRLING[-1]
    for c in _STIRLING[-2::-1]:
        total = c + inv2 * total
    return total / y


def log_gamma_ratio(y: Boxable, a: Boxable) -> Boxable:
    r""":math:`\ln \Gamma(y + a) - \ln \Gamma(y)`, accurate at any ``y``.

    Two ``gammaln`` of size :math:`y \ln y` lose their difference at a
    large ``y``: at :math:`y = 10^{12}` each is 2.6e13 and carries an
    error of 6e-3, which was the relative error of a BetaGeometric
    survival there (#449). The difference is taken from Stirling's
    formula instead,

    .. math::
        (y - \tfrac12) \operatorname{log1p}(a / y) + a \ln(y + a) - a
        + \mu(y + a) - \mu(y),

    whose terms carry no cancellation (``log1p`` keeps a small ``a / y``),
    after moving a ``y`` below 10 up with :math:`\Gamma(z + 1) = z
    \Gamma(z)`, one :math:`\operatorname{log1p}(a / z)` per step. Each
    ``where`` branch is evaluated at a safe argument, so neither puts a
    nan into the other's gradient.
    """
    if not (isinstance(y, ArrayBox) or isinstance(a, ArrayBox)):
        return _log_gamma_ratio_plain(y, a)
    z = y
    shifted = 0.0
    for _ in range(int(_ASYMPTOTIC_FROM)):
        below = z < _ASYMPTOTIC_FROM
        if not np.any(below):
            # Each later step would add 0 to the value and to every
            # derivative. (A comparison gives plain numbers, not a box.)
            break
        z_safe = anp.where(below, z, 1.0)
        shifted = shifted + anp.where(below, anp.log1p(a / z_safe), 0.0)
        z = anp.where(below, z + 1.0, z)
    # z >= 10 here for every y > 0. (A ``where``, not ``maximum``: at a
    # tie, z = 10 exactly from y = 1, 2, ..., 10, autograd's ``maximum``
    # gives each side half the gradient, and d/dy came out halved. A
    # NegativeBinomial fit from r = 4 could not move, #665.)
    z = anp.where(z < _ASYMPTOTIC_FROM, _ASYMPTOTIC_FROM, z)
    return (
        (z - 0.5) * anp.log1p(a / z)
        + a * anp.log(z + a)
        - a
        + _stirling_remainder(z + a)
        - _stirling_remainder(z)
        - shifted
    )


def _log_gamma_ratio_plain(y: Any, a: Any) -> Any:
    """``log_gamma_ratio`` where nothing is traced: the same operations
    in plain numpy, to the bit, stopping the shifts once every ``z`` is
    at 10 or above (each later one leaves the values as they are).
    autograd's ``where`` took most of a NegativeBinomial likelihood's
    time, thirty calls of it an evaluation."""
    z = y
    shifted: Any = 0.0
    for _ in range(int(_ASYMPTOTIC_FROM)):
        below = np.less(z, _ASYMPTOTIC_FROM)
        if not below.any():
            break
        z_safe = np.where(below, z, 1.0)
        shifted = shifted + np.where(below, np.log1p(a / z_safe), 0.0)
        z = np.where(below, z + 1.0, z)
    z = np.where(np.less(z, _ASYMPTOTIC_FROM), _ASYMPTOTIC_FROM, z)
    return (
        (z - 0.5) * np.log1p(a / z)
        + a * np.log(z + a)
        - a
        + _stirling_remainder(z + a)
        - _stirling_remainder(z)
        - shifted
    )


def betaln_accurate(a: Boxable, b: Boxable) -> Boxable:
    r""":math:`\ln B(a, b)` without the cancellation of
    ``gammaln(b) - gammaln(a + b)`` at a large ``b``: 2e-6 at
    ``betaln(1e3, 7e8)`` (#458). With ``s`` the smaller argument and
    ``l`` the larger, :math:`\ln \Gamma(s) - [\ln \Gamma(l + s) - \ln
    \Gamma(l)]`."""
    small = anp.minimum(a, b)
    large = anp.maximum(a, b)
    return _ag_gammaln(small) - log_gamma_ratio(large, small)


def beta_cf(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    x: npt.ArrayLike,
    terms: int | None = None,
) -> npt.NDArray:
    """The continued fraction of the incomplete beta (Lentz), such that
    I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * beta_cf(a, b, x); it
    converges fast for x below (a + 1) / (a + b + 2). ``nan`` where it
    has not converged in ``terms`` terms (``_CF_TERMS`` by default)."""
    a, b, x = np.broadcast_arrays(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        np.asarray(x, dtype=float),
    )
    most = _CF_TERMS if terms is None else terms
    if 0 < x.size <= _CF_BY_ROW:
        rows = zip(a.ravel().tolist(), b.ravel().tolist(), x.ravel().tolist())
        try:
            found = [_beta_cf_row(*row, most) for row in rows]
        except ZeroDivisionError:
            # (inf in the arrays' arithmetic)
            pass
        else:
            return np.array(found).reshape(x.shape)
    tiny = 1e-300
    c = np.ones_like(x)
    d = 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / np.where(np.abs(d) < tiny, tiny, d)
    h = d.copy()
    done = np.zeros(x.shape, dtype=bool)
    for m in range(1, most):
        for aa in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / np.where(np.abs(d) < tiny, tiny, d)
            c = 1.0 + aa / c
            c = np.where(np.abs(c) < tiny, tiny, c)
            h = np.where(done, h, h * d * c)
        done = done | (np.abs(d * c - 1.0) < 1e-16) | ~np.isfinite(h)
        if np.all(done):
            break
    # Not converged: nan, never the unconverged value (#473, #520).
    return np.where(done, h, np.nan)


#: ``beta_cf`` takes its rows one by one, in Python's own floats, for this many
#: or fewer: the same operations, to the bit, without what each costs in numpy
#: whatever the size (some 25 to a term).
_CF_BY_ROW = 64


def _beta_cf_row(a: float, b: float, x: float, most: int) -> float:
    """``beta_cf`` of one row, by the same operations."""
    tiny = 1e-300
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (tiny if abs(d) < tiny else d)
    h = d
    for m in range(1, most):
        aa = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + aa * d
        d = 1.0 / (tiny if abs(d) < tiny else d)
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        h = h * d * c
        aa = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + aa * d
        d = 1.0 / (tiny if abs(d) < tiny else d)
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        h = h * d * c
        if abs(d * c - 1.0) < 1e-16 or not math.isfinite(h):
            return h
    return math.nan


#: The most terms of ``beta_cf``. Inside its region, x below (a + 1) /
#: (a + b + 2), it converges in tens of terms on the tails it is used for
#: (71 at most for shapes from 10 to 1e12, 2 to 30 standard deviations
#: out). Outside, the terms it needs grow as 1 / (1 - x): 273 at x = 0.999,
#: 62,042 at 1 - 1e-8, and at an x that rounds to 1 it ran to this limit,
#: 4.6 s a call, and its value was 40% off (#520).
_CF_TERMS = 100000

#: The most terms of a tail's continued fraction in ``_beta_logs`` before
#: the other side's power series is used instead (``_beta_series_log``):
#: past them its x is within 1e-3 of 1, where the series converges in a
#: few terms.
_CF_TAIL_TERMS = 1000


#: ln Gamma(1 + a) - (-euler a) as a power series in a: the coefficients of
#: a^2 ... a^12, (-1)^k zeta(k) / k, for |a| below ``_LNGAMMA1P_SERIES``.
_LNGAMMA1P_SERIES = 1e-2
_LNGAMMA1P_COEFFS = tuple(
    float((-1) ** k * _sc_zeta(k) / k) for k in range(2, 13)
)
_EULER = 0.57721566490153286061
_ZETA2, _ZETA3, _ZETA4 = (float(_sc_zeta(k)) for k in (2, 3, 4))


def _lngamma1p(a: npt.NDArray) -> npt.NDArray:
    """ln Gamma(1 + a), relative to its size for a tiny ``a`` as well:
    ``gammaln(1 + a)`` is 0 once 1 + a rounds to 1."""
    small = np.abs(a) < _LNGAMMA1P_SERIES
    a_s = np.where(small, a, 0.0)
    series = np.zeros_like(a_s)
    for c in _LNGAMMA1P_COEFFS[::-1]:
        series = c + a_s * series
    series = a_s * (-_EULER + a_s * series)
    return np.where(small, series, _sc_gammaln(1.0 + np.where(small, 1.0, a)))


def log_gamma_1p(a: Boxable) -> Boxable:
    """:func:`_lngamma1p` of an ``a`` above 0, in autograd numpy."""
    value = a
    while isbox(value):
        value = getval(value)
    small = np.asarray(value, dtype=float) < _LNGAMMA1P_SERIES
    a_s = anp.where(small, a, 0.0)
    series: Any = 0.0
    for c in _LNGAMMA1P_COEFFS[::-1]:
        series = c + a_s * series
    series = a_s * (a_s * series - _EULER)
    return anp.where(
        small, series, _ag_gammaln(1.0 + anp.where(small, 1.0, a))
    )


#: The most terms of ``_beta_series_log``; it is used where b x < a + 1,
#: and converges in a few.
_SERIES_TERMS = 10000


def _beta_series_log(
    a: npt.NDArray, b: npt.NDArray, x: npt.NDArray
) -> npt.NDArray:
    r"""log I_x(a, b) from its power series in x (DLMF 8.17.7),

    .. math::
        I_x(a, b) = x^a \frac{\Gamma(a + b)}{\Gamma(a + 1) \Gamma(b)}
        \Big(1 + a \sum_{n \geq 1} \frac{(1 - b)_n x^n}{n! (a + n)}\Big),

    with each factor's log taken to its own relative precision. It is for
    the side of a tail whose continued fraction does not converge
    (``_beta_logs``): there x is below (a + 1) / (a + b + 2) and I_x(a, b)
    is near 1 because ``a`` is small, b x is below a + 1, and the series
    converges in a few terms. The other tail is ``-expm1`` of this, exact
    to the last digits, where the continued fraction of this side gives a
    log near 0 as a difference of logs of size 1. ``nan`` where the series
    has not converged."""
    total = np.zeros_like(x)
    term = np.ones_like(x)
    done = np.zeros(x.shape, dtype=bool)
    for n in range(1, _SERIES_TERMS):
        term = term * (n - b) * x / n
        step = term / (a + n)
        total = np.where(done, total, total + step)
        done = done | (np.abs(step) <= 1e-17 * np.abs(total)) | (term == 0)
        if np.all(done):
            break
    with np.errstate(divide="ignore"):
        log_x = np.log(x)
    out = a * log_x + log_beta_front(a, b) + np.log1p(a * total)
    return np.where(done, out, np.nan)


#: Below this multiple of min(1, b), ``log_beta_front`` takes its Taylor
#: series in ``a``: the terms after a^4 are below 1e-16 of it.
_FRONT_SERIES = 1e-4


def log_beta_front(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    r""":math:`\ln \Gamma(a + b) - \ln \Gamma(b) - \ln \Gamma(1 + a)`,
    to its own relative precision at a small ``a``, where it is of size
    ``a`` and the gammas' rounding (1e-18 in the Stirling remainders of
    ``log_gamma_ratio``) is not: :math:`a (\psi(b) + \gamma) + \sum_{k
    \geq 2} a^k [\psi^{(k - 1)}(b) / k! - (-1)^k \zeta(k) / k]`, to
    :math:`a^4`, for an ``a`` below 1e-4 of min(1, b)."""
    tiny = a < _FRONT_SERIES * np.minimum(1.0, b)
    a_t = np.where(tiny, a, 0.0)
    b_t = np.where(tiny, b, 1.0)
    series = a_t * (
        (_sc_digamma(b_t) + _EULER)
        + a_t
        * (
            (_sc_polygamma(1, b_t) - _ZETA2) / 2.0
            + a_t
            * (
                (_sc_polygamma(2, b_t) + 2.0 * _ZETA3) / 6.0
                + a_t * (_sc_polygamma(3, b_t) - 6.0 * _ZETA4) / 24.0
            )
        )
    )
    a_g = np.where(tiny, 1.0, a)
    b_g = np.where(tiny, 1.0, b)
    general = log_gamma_ratio(b_g, a_g) - _lngamma1p(a_g)
    return np.where(tiny, series, general)


def _beta_cf_log(
    a: npt.NDArray,
    b: npt.NDArray,
    x: npt.NDArray,
    xc: npt.NDArray,
    terms: int | None = None,
) -> npt.NDArray:
    """log I_x(a, b) from ``beta_cf``, for x below (a + 1) / (a + b + 2),
    with ``xc = 1 - x``: the log of the front factor x^a (1 - x)^b /
    (a B(a, b)) stays finite where I_x itself underflows. Each log is
    taken from whichever of x and xc is below 1/2 (one of them is the
    caller's own, exact, argument): log(1 - p) of a rounded 1 - p, times
    k = 2.7e9, lost 5e-8 of a Negative Binomial's sf (#458). ``nan``
    where ``beta_cf`` has not converged in ``terms`` terms."""
    with np.errstate(divide="ignore"):
        log_x = np.where(x < 0.5, np.log(x), np.log1p(-xc))
        log_xc = np.where(xc < 0.5, np.log(xc), np.log1p(-x))
    front = a * log_x + b * log_xc - betaln_accurate(a, b) - np.log(a)
    saddle = (a >= 1.0) & (b >= 1.0) & (a + b >= _SADDLE_FRONT)
    if np.any(saddle):
        # x^a (1 - x)^b / (a B(a, b)) = b / (a + b) times the binomial
        # mass at a of a + b trials, by the saddle-point form: the terms
        # above are of size (a + b) log(a + b), and their rounding was
        # 1e-9 of a Binomial tail at n = 1e6 (#1300).
        a_s = np.where(saddle, a, 1.0)
        b_s = np.where(saddle, b, 1.0)
        front = np.where(
            saddle,
            -np.log1p(a_s / b_s)
            + log_binomial_mass(
                a_s, b_s, np.where(saddle, x, 0.5), np.where(saddle, xc, 0.5)
            ),
            front,
        )
    return front + np.log(beta_cf(a, b, x, terms))


#: The least ``a + b`` at which ``_beta_cf_log`` takes its front factor
#: from the saddle-point form; below it the terms of the direct one are
#: below 200, and their rounding below 5e-14.
_SADDLE_FRONT = 50.0


#: Below this first denominator of ``beta_cf`` (see ``_beta_logs``) the
#: small tail is summed down its second shape (``_beta_b_sum_log``).
CF_STIFF = 1e-3
#: The most terms of ``_beta_b_sum_log``.
_B_SUM_TERMS = 20000


def _beta_b_sum_log(
    a: npt.NDArray, b: npt.NDArray, x: npt.NDArray, y: npt.NDArray
) -> npt.NDArray:
    r"""log I_x(a, b), with ``y = 1 - x`` (each exact on its own side),
    from the recurrence in the second shape (DLMF 8.17.21),

    .. math::
        I_x(a, b) = \sum_{j \geq 0} t(b - 1 - j) + I_x(a, b - n), \qquad
        t(\beta) = \frac{x^a y^\beta}{\beta B(a, \beta)},

    whose terms shrink by :math:`t(\beta - 1) / t(\beta) = \beta / (y
    (a + \beta - 1))`, below 1 on the side of the tail where ``beta_cf``
    is used, and to 0 at :math:`\beta = 0` (for a whole ``b`` the sum
    ends there, exactly). The first term is from the saddle-point form,
    :math:`t(\beta) = a / (a + \beta)` times the binomial mass at ``a``
    of :math:`a + \beta` trials. Where the shape runs below 1 first, the
    rest, :math:`I_x(a, b - n)`, is ``beta_cf``'s. ``nan`` where the sum
    has not converged in ``_B_SUM_TERMS`` terms, or its terms grow."""
    log_t0, log_total = beta_b_sum_parts(a, b, x, y)
    return log_t0 + log_total


#: ``_sum_down`` takes its terms in blocks for this many rows or fewer; for
#: more a step of all of them at once is as quick, and needs no block.
_B_SUM_ROWS = 256
#: The most terms in a block.
_B_SUM_BLOCK = 2048


def _sum_down(
    a: npt.NDArray, beta: npt.NDArray, y: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    r"""The sum :math:`1 + r(\beta) + r(\beta) r(\beta - 1) + \dots`,
    :math:`r(\beta) = \beta / (y (a + \beta - 1))`, over the shapes
    :math:`\beta \geq 1`, for the 1-D ``a``, ``beta`` and ``y``: the shape
    each stopped at, its sum, and whether its terms had died out (within
    ``_B_SUM_TERMS`` terms). For a few rows the terms are taken in blocks,
    by cumulative products and sums, which go in order and so round as
    the steps one by one do: those took 0.2 s for 20,000 terms (#2043)."""
    beta, total = np.array(beta, dtype=float), np.ones(a.shape)
    term, done = np.ones(a.shape), np.zeros(a.shape, dtype=bool)
    taken, size = 0, 32
    going = beta >= 1.0
    while taken < _B_SUM_TERMS and np.count_nonzero(going) > _B_SUM_ROWS:
        ratio = np.where(going, beta / (y * (a + beta - 1.0)), 1.0)
        term = np.where(going, term * ratio, term)
        beta = np.where(going, beta - 1.0, beta)
        total = np.where(going, total + term, total)
        done |= going & (term <= 1e-17 * total)
        going = ~done & (beta >= 1.0)
        taken += 1
    live = np.flatnonzero(going)
    while live.size and taken < _B_SUM_TERMS:
        size = min(size, _B_SUM_TERMS - taken)
        betas = np.ones((live.size, size + 1))
        betas[:, 0] = beta[live]
        betas = np.subtract.accumulate(betas, axis=1)
        now = betas[:, :-1]
        terms, totals = np.empty_like(betas), np.empty_like(betas)
        terms[:, 0], totals[:, 0] = term[live], total[live]
        # (the shapes past a row's last are worked out too, and not used)
        with np.errstate(all="ignore"):
            terms[:, 1:] = now / (y[live, None] * (a[live, None] + now - 1.0))
            terms = np.multiply.accumulate(terms, axis=1)
            totals[:, 1:] = terms[:, 1:]
            totals = np.add.accumulate(totals, axis=1)
            died = terms[:, 1:] <= 1e-17 * totals[:, 1:]
        stop = died | ~(betas[:, 1:] >= 1.0)
        stopped = stop.any(axis=1)
        last = np.where(stopped, stop.argmax(axis=1), size - 1)
        row = np.arange(live.size)
        beta[live] = betas[row, last + 1]
        term[live], total[live] = terms[row, last + 1], totals[row, last + 1]
        done[live] = died[row, last]
        live = live[~stopped]
        taken += size
        size = min(4 * size, _B_SUM_BLOCK)
    return beta, total, done


def beta_b_sum_parts(
    a: npt.NDArray, b: npt.NDArray, x: npt.NDArray, y: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """``_beta_b_sum_log`` as the log of its first term, t(b - 1), and
    the log of the sum over it (``nan`` where it is not used). The second
    is the hazard's own: a Negative Binomial's mass over its tail is
    :math:`y (a + b - 1) / a` over the sum (``NegativeBinomial.hf``)."""
    beta = b - 1.0
    log_t0 = np.log(a / (a + beta)) + log_binomial_mass(a, beta, x, y)
    beta, total, done = _sum_down(a, beta, y)
    # the terms ran out (beta below 1) before they died out: the rest is
    # I_x(a, beta), 0 at beta = 0 (a whole b)
    log_total = np.log(total)
    rest = ~done & (beta > 0.0) & (beta < 1.0)
    if np.any(rest):
        with np.errstate(invalid="ignore", divide="ignore"):
            r_log = _beta_cf_log(
                a[rest], beta[rest], x[rest], y[rest], _CF_TAIL_TERMS
            )
        # the rest over the first term, added to the sum (kept apart
        # from log t0, which can be of size 1e9)
        log_total[rest] = np.logaddexp(log_total[rest], r_log - log_t0[rest])
    unfinished = ~done & (beta >= 1.0)
    return log_t0, np.where(unfinished, np.nan, log_total)


#: Where ``_beta_gamma_expansion_log`` is used: its terms shrink by about
#: (1 + |b - 1|) (z + b + 5) / a, below this.
_GAMMA_EXPANSION_FROM = 1e-4


def _beta_gamma_expansion_log(
    a: npt.NDArray, b: npt.NDArray, y: npt.NDArray
) -> npt.NDArray:
    r"""log I_x(a, b) at ``x = 1 - y`` near 1 and a large ``a``, as a sum
    of incomplete gammas (the expansion of TOMS 708's ``bgrat``). With
    :math:`t = e^{-u}` the integral of :math:`t^{a - 1} (1 - t)^{b - 1}`
    up to ``x`` is that of :math:`e^{-a u} u^{b - 1} (\frac{1 - e^{-u}}
    {u})^{b - 1}` from :math:`u_0 = -\ln x`, where the weight keeps
    :math:`u` within a few :math:`1 / a` of :math:`u_0`. The last factor's
    series :math:`\sum c_n u^n` makes it

    .. math::
        I_x(a, b) = \frac{\Gamma(a + b)}{\Gamma(a) a^b} Q(b, z)
        \sum_{n \geq 0} c_n \frac{\Gamma(b + n, z)}{\Gamma(b, z)
        a^n}, \qquad z = a u_0,

    with :math:`\Gamma(b + n, z)` from :math:`\Gamma(b, z)` by
    :math:`\Gamma(s + 1, z) = s \Gamma(s, z) + z^s e^{-z}`, every term
    positive. Five terms reach 1e-20 where ``_GAMMA_EXPANSION_FROM``
    holds; ``nan`` elsewhere."""
    log_lead, log_total, _ = beta_gamma_expansion_parts(a, b, y)
    return log_lead + log_total


def beta_gamma_expansion_parts(
    a: npt.NDArray, b: npt.NDArray, y: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    r"""``_beta_gamma_expansion_log`` as the log of its leading factor,
    :math:`\Gamma(a + b) Q(b, z) / (\Gamma(a) a^b)`, the log of the sum
    (``nan`` where it is not used), and :math:`\ln(z^b e^{-z} / \Gamma(b,
    z))`. A Negative Binomial's hazard is :math:`(z^b e^{-z} / \Gamma(b,
    z)) (y / u_0)^b / (a \sum)` (``NegativeBinomial.hf``)."""
    u0 = -np.log1p(-y)
    z = a * u0
    bm = b - 1.0
    scale = (1.0 + np.abs(bm)) * (z + b + 5.0) / a
    ok = scale < _GAMMA_EXPANSION_FROM
    log_q = _gammainccln_raw(b, z)
    log_gamma_bz = log_q + _sc_gammaln(b)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_e0 = b * np.log(z) - z - log_gamma_bz
        e0 = np.exp(log_e0)
    coeffs = (
        np.ones_like(bm),
        -bm / 2.0,
        bm / 24.0 + bm**2 / 8.0,
        -(bm**2) / 48.0 - bm**3 / 48.0,
        -bm / 2880.0 + bm**2 / 1152.0 + bm**3 / 192.0 + bm**4 / 384.0,
    )
    total = np.ones_like(a)
    g = np.ones_like(a)
    zpow = np.ones_like(a)
    for n in range(1, len(coeffs)):
        # Gamma(b + n, z) / Gamma(b, z)
        g = (b + n - 1.0) * g + e0 * zpow
        zpow = zpow * z
        total = total + coeffs[n] * g / a**n
    front = _log_gamma_ratio_plain(a, b) - b * np.log(a)
    log_total = np.log(total)
    keep = ok & np.isfinite(front + log_q + log_total)
    return front + log_q, np.where(keep, log_total, np.nan), log_e0


def _log1mexp_neg(v: npt.NDArray) -> npt.NDArray:
    """log(1 - exp(v)) for v <= 0, from whichever of expm1 and log1p keeps
    its digits."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > -_LN2, np.log(-np.expm1(v)), np.log1p(-np.exp(v)))


class _ShapeMemo:
    """The last few results of a pure function of three float arrays
    (``a``, ``b``, ``x``) and a flag, by the arrays' exact bytes: the same
    inputs give the stored result, a copy, bit for bit what the call would
    return (#1899). A fit asks the incomplete beta for the same points
    again and again: within one log-likelihood (its ``ff`` and ``sf`` at
    the same points, the derivative's own value of the converging side),
    and between the five-point differences of the gradient, which move
    one argument at a time. Locked, so threads share it safely (the lock
    is made anew in a forked child); a call whose inputs broadcast to more
    than ``_MEMO_MOST`` values, or with an input larger than that, is not
    stored. The key holds a byte copy of each input with its shape; the
    stored value is the function's own output, and each call gets a copy
    of it."""

    def __init__(self, fn: Callable, size: int) -> None:
        self.fn = fn
        self.size = size
        self.store: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        _MEMOS.append(self)

    def clear(self) -> None:
        """Forget every stored result (a test that changes the module's
        constants, or that must see a first call's warnings, calls
        :func:`_clear_memos`)."""
        with self.lock:
            self.store.clear()

    def __call__(self, a: Any, b: Any, x: Any, upper: bool) -> Any:
        arrays = [np.asarray(v, dtype=float) for v in (a, b, x)]
        try:
            size = int(
                np.prod(np.broadcast_shapes(*(v.shape for v in arrays)))
            )
        except ValueError:  # (not broadcastable: the call says so)
            return self.fn(a, b, x, upper)
        # The key holds every input: an input larger than the limit is not
        # kept either, though it broadcast to nothing (an (N, 1) against
        # a (0,) is 0 values with N in its key).
        if max(size, *(v.size for v in arrays)) > _MEMO_MOST:
            return self.fn(a, b, x, upper)
        key = (bool(upper),) + tuple((v.shape, v.tobytes()) for v in arrays)
        with self.lock:
            found = self.store.get(key)
            if found is not None:
                self.store.move_to_end(key)
        if found is None:
            found = self.fn(arrays[0], arrays[1], arrays[2], upper)
            with self.lock:
                self.store[key] = found
                while len(self.store) > self.size:
                    self.store.popitem(last=False)
        return _copied(found)


#: Every :class:`_ShapeMemo`, for :func:`_clear_memos` and the fork hook.
_MEMOS: list = []


def _clear_memos() -> None:
    """Forget every memo's stored results."""
    for memo in _MEMOS:
        memo.clear()


def _new_locks_after_fork() -> None:
    """In a forked child: a lock another thread of the parent held at the
    fork would never be released there, so each memo gets a new one."""
    for memo in _MEMOS:
        memo.lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_locks_after_fork)


def _copied(value: Any) -> Any:
    """``value`` (an array, a float, or a tuple of them) with its arrays
    copied, so that a caller cannot change what is stored."""
    if isinstance(value, tuple):
        return tuple(_copied(v) for v in value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


#: The most values of a call :class:`_ShapeMemo` stores, after its
#: inputs broadcast (larger calls are computed every time: the repeats it
#: saves are on small data sets, where each call's cost is numpy's
#: per-operation overhead).
_MEMO_MOST = 4096


def _beta_logs(a: Boxable, b: Boxable, x: Boxable, upper: bool) -> Boxable:
    """:func:`_beta_logs_uncached`, remembering the last 64 calls
    (:class:`_ShapeMemo`)."""
    return _BETA_LOGS_MEMO(a, b, x, upper)


def _beta_logs_uncached(
    a: Boxable, b: Boxable, x: Boxable, upper: bool
) -> Boxable:
    """log I_x(a, b) (``upper`` False) or log(1 - I_x(a, b)), accurate
    wherever the value is representable, and exact at the edges.

    Where both tails are above 1e-3, scipy's ``betainc`` and ``betaincc``
    are used as they are. Below that the small tail is taken from its own
    continued fraction, in logs, and the large one as log1p of minus it:
    ``log(betainc)`` was capped at -708 where it underflows (#443), the
    log of a probability near 1 lost its complement (#442), and scipy's
    small tail itself can be off (``betaincc(1e-3, 1e3, 0.1)`` is 1.74e-51
    for 1.34e-51, #458). Where that continued fraction does not converge
    in ``_CF_TAIL_TERMS`` terms (its x within about 1e-3 of 1, as it is
    where the other side's first shape is tiny), the other side comes
    from its power series (``_beta_series_log``) and the small tail from
    it: the fraction ran to 100,000 terms there, 4.6 s a call, and its
    value was 40% off (#520)."""
    a_arr, b_arr, x_arr = np.broadcast_arrays(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        np.asarray(x, dtype=float),
    )
    shape = x_arr.shape
    inside = (x_arr > 0.0) & (x_arr < 1.0)
    xs = np.where(inside, x_arr, 0.5)
    # The side asked for everywhere, the other where it can be the small
    # tail (``_where_near_one``): the two sides' only other use is to
    # choose the small one, and there a 1 chooses as the value would.
    args = (a_arr, b_arr, xs)
    if upper:
        q = _sc_betaincc(*args)
        p = _where_near_one(_sc_betainc, args, q)
    else:
        p = _sc_betainc(*args)
        q = _where_near_one(_sc_betaincc, args, p)
    with np.errstate(divide="ignore"):
        log_p = np.array(np.log(p), dtype=float, ndmin=1)
        log_q = np.array(np.log(q), dtype=float, ndmin=1)
    # The log of the side near 1 from its complement (``_LOG1P_FROM``)
    log_p = np.where(q < _LOG1P_FROM, np.log1p(-np.minimum(q, 0.5)), log_p)
    log_q = np.where(p < _LOG1P_FROM, np.log1p(-np.minimum(p, 0.5)), log_q)
    a_arr, b_arr, xs, p, q, inside, x_arr = (
        np.atleast_1d(v) for v in (a_arr, b_arr, xs, p, q, inside, x_arr)
    )
    tail = inside & (np.minimum(p, q) < _COMPLEMENT)
    if np.any(tail):
        at, bt, xt = a_arr[tail], b_arr[tail], xs[tail]
        low = p[tail] <= q[tail]
        # the small tail from its own side, the large one from it
        # (shapes and x of the small tail's side)
        a_s = np.where(low, at, bt)
        b_s = np.where(low, bt, at)
        x_s = np.where(low, xt, 1.0 - xt)
        xc_s = np.where(low, 1.0 - xt, xt)
        with np.errstate(invalid="ignore"):
            small = _beta_cf_log(a_s, b_s, x_s, xc_s, _CF_TAIL_TERMS)
        # Where the fraction's first denominator, 1 - (a + b) x / (a + 1),
        # is small, every odd step of it cancels to that size and loses
        # eps over it: 2e-9 of a Negative Binomial tail at k = 1.2e9 with
        # r = 1e3 and p = 1e-6, where it is 1.6e-7 (#1300). There the
        # tail is summed down its second shape instead.
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.abs(1.0 - (a_s + b_s) * x_s / (a_s + 1.0))
        stiff = (gap < CF_STIFF) & np.isfinite(small)
        by_sum = stiff & (b_s >= 1.0)
        if np.any(by_sum):
            summed = _beta_b_sum_log(
                a_s[by_sum], b_s[by_sum], x_s[by_sum], xc_s[by_sum]
            )
            small[by_sum] = np.where(np.isnan(summed), small[by_sum], summed)
        by_gamma = stiff & (b_s < 1.0)
        if np.any(by_gamma):
            expanded = _beta_gamma_expansion_log(
                a_s[by_gamma], b_s[by_gamma], xc_s[by_gamma]
            )
            small[by_gamma] = np.where(
                np.isnan(expanded), small[by_gamma], expanded
            )
        far = np.isnan(small)
        if np.any(far):
            # The small tail's continued fraction has not converged: its x
            # is near 1, far above its region, which happens where the
            # other side is near 1 because its first shape is small (a
            # NegativeBinomial r of 1e-172). That side from its power
            # series, and the small tail from it.
            large_far = _beta_series_log(b_s[far], a_s[far], xc_s[far])
            small[far] = _log1mexp_neg(large_far)
        large = _log1mexp_neg(small)
        log_p[tail] = np.where(low, small, large)
        log_q[tail] = np.where(low, large, small)
    out = log_q if upper else log_p
    at_zero, at_one = (0.0, -np.inf) if upper else (-np.inf, 0.0)
    out = np.where(x_arr <= 0.0, at_zero, np.where(x_arr >= 1.0, at_one, out))
    return out.reshape(shape) if shape else float(out[0])


#: The most terms of ``_beta_cf_shape_grad``: on its side of the
#: incomplete beta it converges in tens of terms for moderate shapes, and
#: in about sqrt(max(a, b)) for large ones.
_CF_GRAD_TERMS = 3000


def _beta_cf_shape_grad(
    a: npt.NDArray, b: npt.NDArray, x: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The derivatives in ``a`` and ``b`` of ``log beta_cf(a, b, x)``, by
    forward differentiation of its Lentz recursion (Boik and
    Robison-Cox 1998): each convergent's factors carry their derivatives
    with them. For ``x`` below (a + 1) / (a + b + 2), where the fraction
    converges; ``nan`` where it has not, value and derivatives, in
    ``_CF_GRAD_TERMS`` terms."""
    tiny = 1e-300
    one = np.ones_like(x)
    zero = np.zeros_like(x)
    # c and d with their derivatives in a and b
    c, c_a, c_b = one, zero, zero
    D = 1.0 - (a + b) * x / (a + 1.0)
    D_a = -x * (1.0 - b) / (a + 1.0) ** 2
    D_b = -x / (a + 1.0)
    D = np.where(np.abs(D) < tiny, tiny, D)
    d = 1.0 / D
    d_a, d_b = -D_a * d * d, -D_b * d * d
    g_a, g_b = D_a * -d, D_b * -d  # of log h
    done = np.zeros(x.shape, dtype=bool)
    for m in range(1, _CF_GRAD_TERMS):
        k1 = (a + 2 * m - 1) * (a + 2 * m)
        aa1 = m * (b - m) * x / k1
        aa1_a = -aa1 * (1.0 / (a + 2 * m - 1) + 1.0 / (a + 2 * m))
        aa1_b = m * x / k1
        k2 = (a + 2 * m) * (a + 2 * m + 1)
        aa2 = -(a + m) * (a + b + m) * x / k2
        aa2_a = aa2 * (
            1.0 / (a + m)
            + 1.0 / (a + b + m)
            - 1.0 / (a + 2 * m)
            - 1.0 / (a + 2 * m + 1)
        )
        aa2_b = aa2 / (a + b + m)
        step = one
        step_a, step_b = zero, zero
        for aa, aa_a, aa_b in ((aa1, aa1_a, aa1_b), (aa2, aa2_a, aa2_b)):
            D = 1.0 + aa * d
            D_a = aa_a * d + aa * d_a
            D_b = aa_b * d + aa * d_b
            D = np.where(np.abs(D) < tiny, tiny, D)
            d = 1.0 / D
            d_a, d_b = -D_a * d * d, -D_b * d * d
            C = 1.0 + aa / c
            C_a = aa_a / c - aa * c_a / (c * c)
            C_b = aa_b / c - aa * c_b / (c * c)
            C = np.where(np.abs(C) < tiny, tiny, C)
            c, c_a, c_b = C, C_a, C_b
            # log h gains log d + log c
            inc_a = -D_a / D + C_a / C
            inc_b = -D_b / D + C_b / C
            g_a = np.where(done, g_a, g_a + inc_a)
            g_b = np.where(done, g_b, g_b + inc_b)
            step = step * d * c
            step_a, step_b = step_a + inc_a, step_b + inc_b
        done = done | (
            (np.abs(step - 1.0) < 1e-16)
            & (np.abs(step_a) <= 1e-16 * (1.0 + np.abs(g_a)))
            & (np.abs(step_b) <= 1e-16 * (1.0 + np.abs(g_b)))
        )
        if np.all(done):
            break
    return np.where(done, g_a, np.nan), np.where(done, g_b, np.nan)


def _beta_log_shape_grad(
    a: Boxable, b: Boxable, x: Boxable, upper: bool
) -> tuple[Any, Any]:
    """:func:`_beta_log_shape_grad_uncached`, remembering the last 64
    calls (:class:`_ShapeMemo`): a gradient asks for the derivative in
    ``a`` and then in ``b`` at the same point, and both come from one
    pass."""
    return _SHAPE_GRAD_MEMO(a, b, x, upper)


def _beta_log_shape_grad_uncached(
    a: Boxable, b: Boxable, x: Boxable, upper: bool
) -> tuple[Any, Any]:
    """The derivatives in ``a`` and ``b`` of :func:`_beta_logs` (``log
    I_x(a, b)``, or ``log(1 - I_x(a, b))`` where ``upper``), analytic
    (#621): the side of the incomplete beta whose continued fraction
    converges, ``I_x(a, b)`` for x below (a + 1) / (a + b + 2) and ``1 -
    I_{1-x}(b, a)`` above, is differentiated through its front factor
    (digamma functions) and its fraction (``_beta_cf_shape_grad``); the
    other side's log follows from it by ``d log(1 - s) = -s / (1 - s) d
    log s``. Where that fraction does not converge (a shape below about
    1e-150, where the values come from ``_beta_series_log``), the
    derivatives are the five-point differences of the values they
    replace."""
    a_arr, b_arr, x_arr = np.broadcast_arrays(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        np.asarray(x, dtype=float),
    )
    shape = x_arr.shape
    a_arr, b_arr, x_arr = (np.atleast_1d(v) for v in (a_arr, b_arr, x_arr))
    inside = (x_arr > 0.0) & (x_arr < 1.0)
    xs = np.where(inside, x_arr, 0.5)
    # the converging side: its shapes and x (and 1 - x, exact)
    low = xs < (a_arr + 1.0) / (a_arr + b_arr + 2.0)
    a_s = np.where(low, a_arr, b_arr)
    b_s = np.where(low, b_arr, a_arr)
    x_s = np.where(low, xs, 1.0 - xs)
    xc_s = np.where(low, 1.0 - xs, xs)
    with np.errstate(all="ignore"):
        cf_a, cf_b = _beta_cf_shape_grad(a_s, b_s, x_s)
        log_x = np.where(x_s < 0.5, np.log(x_s), np.log1p(-xc_s))
        log_xc = np.where(xc_s < 0.5, np.log(xc_s), np.log1p(-x_s))
        psi_ab = _sc_digamma(a_s + b_s)
        # d/da_s and d/db_s of log I on the converging side
        s_a = log_x - _sc_digamma(a_s) + psi_ab - 1.0 / a_s + cf_a
        s_b = log_xc - _sc_digamma(b_s) + psi_ab + cf_b
        # in the caller's shapes
        g_a = np.where(low, s_a, s_b)
        g_b = np.where(low, s_b, s_a)
        # the converging side's log value; the asked-for side's from it
        log_s = np.asarray(_beta_logs(a_s, b_s, x_s, upper=False))
        log_other = _log1mexp_neg(log_s)
        factor = -np.exp(log_s - log_other)
    # asked for the converging side: its derivative; else the other's
    same = low != upper
    g_a = np.where(same, g_a, factor * g_a)
    g_b = np.where(same, g_b, factor * g_b)
    bad = inside & ~(np.isfinite(g_a) & np.isfinite(g_b))
    if np.any(bad):
        raw = _betainccln_raw if upper else _betaincln_raw
        ab, bb, xb = a_arr[bad], b_arr[bad], x_arr[bad]
        g_a[bad] = _cdiff2_a(raw, ab, bb, xb)
        g_b[bad] = _cdiff2_b(raw, ab, bb, xb)
    # at the edges the log is constant (0 or -inf) in the shapes
    g_a = np.where(inside, g_a, 0.0)
    g_b = np.where(inside, g_b, 0.0)
    if not shape:
        return float(g_a[0]), float(g_b[0])
    return g_a.reshape(shape), g_b.reshape(shape)


#: The memos of the incomplete beta's logs and their shape derivatives.
_BETA_LOGS_MEMO = _ShapeMemo(_beta_logs_uncached, 64)
_SHAPE_GRAD_MEMO = _ShapeMemo(_beta_log_shape_grad_uncached, 64)


def _make_analytic_dab_primitives(
    f: Callable, grad: Callable
) -> tuple[Callable, Callable]:
    """As :func:`_make_dab_primitives`, with the first derivatives from
    ``grad(a, b, x) -> (df/da, df/db)`` rather than differences of ``f``;
    their own VJPs (the Hessian's second derivatives) are the five-point
    differences of ``grad``."""

    @primitive
    def f_da(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
        return grad(a, b, x)[0]

    @primitive
    def f_db(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
        return grad(a, b, x)[1]

    def _vals(
        a: Boxable, b: Boxable, x: Boxable
    ) -> tuple[Boxable, Boxable, Boxable]:
        return getval(a), getval(b), getval(x)

    def vjp(which: int, arg: int) -> Callable:
        def make(ans: Boxable, a: Boxable, b: Boxable, x: Boxable) -> Callable:
            av, bv, xv = _vals(a, b, x)
            vals = [av, bv, xv]

            def moved(v: Boxable) -> Boxable:
                args = list(vals)
                args[arg] = v
                return grad(*args)[which]

            second = _cdiff(moved, vals[arg])
            return unbroadcast_f((a, b, x)[arg], lambda g: getval(g) * second)

        return make

    defvjp(f_da, vjp(0, 0), vjp(0, 1), vjp(0, 2))
    defvjp(f_db, vjp(1, 0), vjp(1, 1), vjp(1, 2))
    return f_da, f_db


def _betaincln_raw(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
    return _beta_logs(a, b, x, upper=False)


@primitive
def betaincln(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
    return _betaincln_raw(a, b, x)


_betaincln_da, _betaincln_db = _make_analytic_dab_primitives(
    _betaincln_raw,
    lambda a, b, x: _beta_log_shape_grad(a, b, x, upper=False),
)

defvjp(
    betaincln,
    lambda ans, a, b, x: unbroadcast_f(
        a, lambda g: g * _betaincln_da(a, b, x)
    ),
    lambda ans, a, b, x: unbroadcast_f(
        b, lambda g: g * _betaincln_db(a, b, x)
    ),
    # d/dx of log B = (dB/dx)/B; ans = log B
    lambda ans, a, b, x: unbroadcast_f(
        x,
        lambda g: g
        * anp.exp(
            (a - 1) * anp.log(x)
            + (b - 1) * anp.log(1 - x)
            - _ag_betaln(a, b)
            - ans
        ),
    ),
)

# ---------------------------------------------------------------------------
# betainccln  —  log(1 - B(a, b; x)), the log of the upper tail
# ---------------------------------------------------------------------------


def _betainccln_raw(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
    return _beta_logs(a, b, x, upper=True)


@primitive
def betainccln(a: Boxable, b: Boxable, x: Boxable) -> Boxable:
    return _betainccln_raw(a, b, x)


_betainccln_da, _betainccln_db = _make_analytic_dab_primitives(
    _betainccln_raw,
    lambda a, b, x: _beta_log_shape_grad(a, b, x, upper=True),
)

defvjp(
    betainccln,
    lambda ans, a, b, x: unbroadcast_f(
        a, lambda g: g * _betainccln_da(a, b, x)
    ),
    lambda ans, a, b, x: unbroadcast_f(
        b, lambda g: g * _betainccln_db(a, b, x)
    ),
    # d/dx of log(1 - B) = -(dB/dx)/(1 - B); ans = log(1 - B)
    lambda ans, a, b, x: unbroadcast_f(
        x,
        lambda g: -g
        * anp.exp(
            (a - 1) * anp.log(x)
            + (b - 1) * anp.log(1 - x)
            - _ag_betaln(a, b)
            - ans
        ),
    ),
)
