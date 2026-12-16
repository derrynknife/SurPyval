"""The built-in pair-copulas on the normal-score scale, for the vine.

A vine's likelihood passes each series through the h-functions of the
pair-copulas tree by tree. On the probability scale a value near 0 or 1
has no room left (``1 - 1e-20`` is 1 in floating point), so the vine's
functions used to clip every value at ``1e-10`` from 0 and 1, which
floored the probabilities far in the tail and put a censored row's
log-likelihood off by up to hundreds there. Here every value is carried
as its normal score ``z`` (``u = Phi(z)``), which keeps the relative
accuracy of both ``u`` and ``1 - u`` however near 0 or 1 it is, and each
family's density and h-functions are written in the logs of ``u`` and
``1 - u`` (or in the normal or t scores themselves), so that they keep
it too:

- ``log_pdf(fam, x, y, theta)``, the log of the pair-copula's density at
  the normal scores ``x`` and ``y``;
- ``second_given_first(fam, x, y, theta)``, the normal score of
  :math:`P(Y \\le y \\mid X = x)`, and ``first_given_second``, of
  :math:`P(X \\le x \\mid Y = y)`. A target of ``-inf`` or ``+inf`` (the
  end of a censoring range at 0 or 1) gives itself.

Each h-function is formed from the log of its value and the log of its
complement, each accurate where it is small (``_score``). A rotation is
a reflection of one or both scores, ``z -> -z``. A family that is not
built in (a user's own ``Copula``) is evaluated on the probability scale
through its own ``pdf``, ``du`` and ``_du_upper``, clipped at ``1e-10``
as before (``exact`` is ``False`` for it).
"""

from __future__ import annotations

from typing import Any

import numpy as onp
from scipy.special import gammaln, log_ndtr, ndtr, ndtri_exp, stdtr, stdtrit

from .archimedean import (
    AMHCopula,
    ClaytonCopula,
    FrankCopula,
    GumbelCopula,
    IndependenceCopula,
    JoeCopula,
    _frank_log_du,
    _frank_log_s,
    _frank_log_t,
    _log1mexp,
    _log_one_minus_exp,
    _logexpm1,
)
from .copula import _U_CLIP, RotatedCopula
from .elliptical import (
    GaussianCopula,
    StudentTCopula,
    _log_t_constant,
    _one_minus_rho2,
    _toward,
)

#: The largest normal score a family evaluated from probabilities takes
#: (the Frank and AMH, and a family that is not built in): ``Phi(-37.5)``
#: is about 5e-308, the smallest normal double; a score beyond it is
#: taken as it.
Z_MAX = 37.5
#: The largest normal score carried at all (``Phi(-1e4)`` is about
#: ``exp(-5e7)``): the other families are written in logs that hold to
#: it, so a row far in a tail keeps a finite, accurate log-likelihood.
Z_CAP = 1e6


def _score(log_p: Any, log_q: Any) -> Any:
    """The normal score of a probability given its log ``log_p`` and the
    log of its complement ``log_q``, each used where it is the smaller
    (so that a probability near 1 keeps its accuracy)."""
    log_p = onp.asarray(log_p, dtype=float)
    log_q = onp.asarray(log_q, dtype=float)
    low = log_p <= log_q
    with onp.errstate(invalid="ignore", over="ignore", divide="ignore"):
        out = onp.where(
            low,
            ndtri_exp(onp.where(low, log_p, -1.0)),
            -ndtri_exp(onp.where(low, -1.0, log_q)),
        )
    return onp.clip(out, -Z_CAP, Z_CAP)


def _from_log(log_p: Any) -> Any:
    """The normal score of a probability given its log alone, which must
    keep its relative accuracy where it is near 0 (the probability near
    1)."""
    return _score(log_p, _log_one_minus_exp(onp.minimum(log_p, 0.0)))


def _softplus(x: Any) -> Any:
    return onp.logaddexp(0.0, x)


def _split(x: Any, mask: Any, where_true: Any, where_false: Any) -> Any:
    """``where_true(x)`` where ``mask``, ``where_false(x)`` elsewhere, each
    evaluated only on its own elements (they are costly, and the masks
    are mostly all one way)."""
    x = onp.asarray(x, dtype=float)
    out = onp.empty(x.shape)
    if mask.all():
        out[...] = where_true(x)
    elif not mask.any():
        out[...] = where_false(x)
    else:
        out[mask] = where_true(x[mask])
        out[~mask] = where_false(x[~mask])
    return out


def _upper_log_neg_log_ndtr(z: Any) -> Any:
    lb = log_ndtr(-z)
    small = onp.exp(lb)
    ratio = onp.where(
        small > 0, -onp.log1p(-small) / onp.where(small > 0, small, 1.0), 1.0
    )
    return lb + onp.log(ratio)


def _log_neg_log_ndtr(z: Any) -> Any:
    """``log(-log Phi(z))``, accurate for any ``z``: for ``z`` above 5,
    ``-log Phi(z) = -log1p(-Phi(-z))`` is formed from ``log Phi(-z)``,
    which holds where ``Phi(-z)`` underflows."""
    z = onp.asarray(z, dtype=float)
    with onp.errstate(divide="ignore", invalid="ignore", under="ignore"):
        return _split(
            z,
            z > 5.0,
            _upper_log_neg_log_ndtr,
            lambda w: onp.log(-log_ndtr(w)),
        )


def _log1mexp_middle(s: Any) -> Any:
    x = onp.exp(onp.minimum(s, 700.0))
    # (log(-expm1(-x)) where 1 - exp(-x) is small, log1p(-exp(-x)) where
    # it is near 1)
    return onp.where(
        x < onp.log(2.0), onp.log(-onp.expm1(-x)), onp.log1p(-onp.exp(-x))
    )


def _log1mexp_exp(s: Any) -> Any:
    """``log(1 - exp(-exp(s)))``: its relative accuracy where ``exp(s)``
    is tiny (``s - exp(s) / 2``) or large."""
    s = onp.asarray(s, dtype=float)
    with onp.errstate(over="ignore", divide="ignore", under="ignore"):
        return _split(
            s, s < -20.0, lambda t: t - 0.5 * onp.exp(t), _log1mexp_middle
        )


def _logexpm1_middle(s: Any) -> Any:
    x = onp.exp(onp.minimum(s, 700.0))
    return onp.where(
        x > 30.0,
        x + onp.log1p(-onp.exp(-onp.maximum(x, 30.0))),
        onp.log(onp.expm1(onp.minimum(x, 30.0))),
    )


def _logexpm1_exp(s: Any) -> Any:
    """``log(exp(exp(s)) - 1)``, for any ``s``."""
    s = onp.asarray(s, dtype=float)
    with onp.errstate(over="ignore", divide="ignore", under="ignore"):
        return _split(
            s, s < -20.0, lambda t: t + 0.5 * onp.exp(t), _logexpm1_middle
        )


def _log_softplus(x: Any) -> Any:
    """``log(log(1 + exp(x)))``, holding where ``x`` is far below 0."""
    x = onp.asarray(x, dtype=float)
    with onp.errstate(divide="ignore", under="ignore"):
        return _split(
            x,
            x < -30.0,
            lambda t: t - 0.5 * onp.exp(t),
            lambda t: onp.log(_softplus(t)),
        )


def _log_neg_log1mexp_exp(s: Any) -> Any:
    """``log(-log(1 - exp(-exp(s))))``: where ``exp(s)`` is large the log
    of ``1 - exp(-exp(s))`` is about ``-exp(-exp(s))``, below the
    smallest double."""
    s = onp.asarray(s, dtype=float)
    with onp.errstate(over="ignore", divide="ignore", under="ignore"):
        x = onp.exp(onp.minimum(s, 700.0))
        near = onp.log(-_log1mexp_exp(onp.minimum(s, onp.log(30.0))))
    return onp.where(x > 30.0, -x - 0.5 * onp.exp(-onp.minimum(x, 700)), near)


def _from_neglog(log_neg: Any) -> Any:
    """The normal score of a probability ``p`` given ``log(-log p)``,
    which holds where ``p`` is so near 1 that ``log p`` underflows."""
    return _score(
        -onp.exp(onp.minimum(log_neg, 700.0)), _log1mexp_exp(log_neg)
    )


# -- the families, each in its own orientation: ``x`` the conditioning
# score, ``y`` the other; ``_h`` the score of P(Y <= y | X = x) ----------
def _gaussian_log_pdf(x: Any, y: Any, rho: float) -> Any:
    one_m = _one_minus_rho2(rho)
    s = _toward(rho)
    # y - rho x as (y - s x) + s (1 - |rho|) x; the exponent
    # -(rho^2 (x^2 + y^2) - 2 rho x y) / (2 (1 - rho^2)) as
    # -(y - rho x)^2 / (2 (1 - rho^2)) + y^2 / 2
    num = (y - s * x) + s * (1.0 - abs(rho)) * x
    return -0.5 * onp.log(one_m) - num**2 / (2.0 * one_m) + 0.5 * y**2


def _gaussian_h(x: Any, y: Any, rho: float) -> Any:
    s = _toward(rho)
    num = (y - s * x) + s * (1.0 - abs(rho)) * x
    return onp.clip(num / onp.sqrt(_one_minus_rho2(rho)), -Z_CAP, Z_CAP)


def _log_t_tail_constant(nu: float) -> float:
    """``log C`` with ``T_nu(-t) ~ C t^-nu`` as ``t`` grows: ``C = k
    nu^((nu - 1) / 2)``, ``k`` the t density's constant."""
    return float(
        gammaln((nu + 1.0) / 2.0)
        - gammaln(nu / 2.0)
        - 0.5 * onp.log(nu * onp.pi)
        + (nu - 1.0) / 2.0 * onp.log(nu)
    )


# Beyond |t| = exp(40) the t distribution's tail is its leading term
# C |t|^-nu to a relative 1e-34 (the next is of order nu^2 / t^2)
_T_LOG_FAR = 40.0


def _log_t_tail(nu: float, log_t: Any) -> Any:
    """``log T_nu(-|t|)`` from ``log |t|``, for any ``|t|``."""
    log_t = onp.asarray(log_t, dtype=float)
    far = log_t > _T_LOG_FAR
    with onp.errstate(divide="ignore", over="ignore", under="ignore"):
        near = onp.log(stdtr(nu, -onp.exp(onp.where(far, 0.0, log_t))))
    return onp.where(far, _log_t_tail_constant(nu) - nu * log_t, near)


def _t_scores(z: Any, nu: float) -> tuple:
    """``(sign, log |t|)`` of the t-quantiles (``nu`` degrees of freedom)
    of ``Phi(z)``: from the smaller tail, ``log Phi(-|z|)``, by
    ``stdtrit`` where ``|t|`` is below ``exp(40)`` and by the tail's
    leading term beyond, so that no ``|t|`` overflows (it reaches 1e308
    for ``nu`` under 1)."""
    z = onp.asarray(z, dtype=float)
    log_p = log_ndtr(-onp.abs(z))
    far = (_log_t_tail_constant(nu) - log_p) / nu
    with onp.errstate(divide="ignore", over="ignore", under="ignore"):
        t = stdtrit(nu, onp.exp(onp.where(far > _T_LOG_FAR, -1.0, log_p)))
        near = onp.log(-onp.minimum(t, 0.0))
    return onp.sign(z), onp.where(far > _T_LOG_FAR, far, near)


def _scaled(sa: Any, la: Any, sb: Any, lb: Any) -> tuple:
    """Two t-scores ``sa exp(la)``, ``sb exp(lb)`` divided by ``exp(M)``,
    ``M = max(la, lb, 0)``, and ``M``: each at most 1 in size."""
    M = onp.maximum(onp.maximum(la, lb), 0.0)
    with onp.errstate(under="ignore"):
        return sa * onp.exp(la - M), sb * onp.exp(lb - M), M


def _student_log_pdf(x: Any, y: Any, rho: float, nu: float) -> Any:
    # the bivariate t density over its margins' densities, in t-scores
    # scaled by exp(M) so that none of their squares overflows
    (sa, la), (sb, lb) = _t_scores(x, nu), _t_scores(y, nu)
    a, b, M = _scaled(sa, la, sb, lb)
    one_m = _one_minus_rho2(rho)
    s = _toward(rho)
    quad = ((a - s * b) ** 2 + 2.0 * s * (1.0 - abs(rho)) * a * b) / (
        nu * one_m
    )
    with onp.errstate(divide="ignore"):
        log1p_quad = onp.logaddexp(0.0, 2.0 * M + onp.log(quad))
    log1p_a = onp.logaddexp(0.0, 2.0 * la - onp.log(nu))
    log1p_b = onp.logaddexp(0.0, 2.0 * lb - onp.log(nu))
    return (
        _log_t_constant(nu)
        - 0.5 * onp.log(one_m)
        - (nu + 2.0) / 2.0 * log1p_quad
        + (nu + 1.0) / 2.0 * (log1p_a + log1p_b)
    )


def _student_h(x: Any, y: Any, rho: float, nu: float) -> Any:
    # T_{nu+1}((b - rho a) / sqrt((nu + a^2)(1 - rho^2) / (nu + 1))), its
    # argument as a sign and a log
    (sa, la), (sb, lb) = _t_scores(x, nu), _t_scores(y, nu)
    a, b, M = _scaled(sa, la, sb, lb)
    s = _toward(rho)
    num = (b - s * a) + s * (1.0 - abs(rho)) * a
    log_den = 0.5 * onp.logaddexp(onp.log(nu), 2.0 * la) + 0.5 * onp.log(
        _one_minus_rho2(rho) / (nu + 1.0)
    )
    with onp.errstate(divide="ignore"):
        log_t = M + onp.log(onp.abs(num)) - log_den
    tail = _log_t_tail(nu + 1.0, log_t)
    other = _log_one_minus_exp(onp.minimum(tail, 0.0))
    negative = num < 0
    return _score(
        onp.where(negative, tail, other), onp.where(negative, other, tail)
    )


def _clayton_log_base(a: Any, b: Any) -> Any:
    """``log(e^a + e^b - 1)`` for ``a, b >= 0`` (``a = -theta log u``; as
    ``ClaytonCopula._log_base``)."""
    m = onp.maximum(a, b)
    cap = ClaytonCopula._LOG_BASE_SPLIT
    with onp.errstate(over="ignore", invalid="ignore"):
        moderate = onp.log1p(
            onp.expm1(onp.minimum(a, cap)) + onp.expm1(onp.minimum(b, cap))
        )
        large = m + onp.log(onp.exp(a - m) + onp.exp(b - m) - onp.exp(-m))
    return onp.where(m > cap, large, moderate)


def _clayton_log_pdf(x: Any, y: Any, theta: float) -> Any:
    # (log u = -exp(log(-log u)), to its last digit)
    nu_, nv_ = _log_neg_log_ndtr(x), _log_neg_log_ndtr(y)
    lu, lv = -onp.exp(nu_), -onp.exp(nv_)
    a, b = theta * onp.exp(nu_), theta * onp.exp(nv_)
    return (
        onp.log1p(theta)
        - (theta + 1.0) * (lu + lv)
        - (1.0 / theta + 2.0) * _clayton_log_base(a, b)
    )


def _clayton_h(x: Any, y: Any, theta: float) -> Any:
    # dC/du = (1 + w)^(-1 - 1/theta), w = u^theta (v^-theta - 1): its log
    # is exact however near 0 it is (h near 1), v^-theta - 1 from
    # log(-log v)
    lu = log_ndtr(x)
    y = onp.asarray(y, dtype=float)
    with onp.errstate(divide="ignore"):
        # (log(v^-theta - 1): from log v itself up to a score of 5, from
        # log(-log v) beyond, where log v rounds towards 0)
        log_w = theta * lu + _split(
            y,
            y > 5.0,
            lambda w: _logexpm1_exp(onp.log(theta) + _log_neg_log_ndtr(w)),
            lambda w: _logexpm1(-theta * log_ndtr(w)),
        )
    return _from_neglog(onp.log1p(1.0 / theta) + _log_softplus(log_w))


def _gumbel_log_pdf(x: Any, y: Any, theta: float) -> Any:
    # c = C (x y)^(theta - 1) A^(2 / theta - 2) (1 + (theta - 1) A^(-1 /
    # theta)) / (u v), A = x^theta + y^theta, in -log u and -log v (their
    # logs from log(-log Phi))
    lx, ly = _log_neg_log_ndtr(x), _log_neg_log_ndtr(y)
    hi, lo = onp.maximum(lx, ly), onp.minimum(lx, ly)
    log_a = theta * hi + _softplus(theta * (lo - hi))
    root = onp.exp(log_a / theta)
    return (
        -root
        + onp.exp(lx)
        + onp.exp(ly)
        + (theta - 1.0) * (lx + ly)
        + (2.0 / theta - 2.0) * log_a
        + onp.log1p((theta - 1.0) / root)
    )


def _gumbel_h(x: Any, y: Any, theta: float) -> Any:
    # log dC/du = -x expm1(L / theta) + (1 / theta - 1) L, L = log(1 +
    # (y / x)^theta): two non-positive terms, exact near 0
    lx, ly = _log_neg_log_ndtr(x), _log_neg_log_ndtr(y)
    log_l = _log_softplus(theta * (ly - lx))
    with onp.errstate(divide="ignore", under="ignore"):
        log_neg = onp.logaddexp(
            lx + _logexpm1_exp(log_l - onp.log(theta)),
            onp.log(1.0 - 1.0 / theta) + log_l,
        )
    return _from_neglog(log_neg)


def _joe_logs(z: Any, theta: float) -> tuple:
    """``log(1 - u)`` and ``log(1 - (1 - u)^theta)`` at ``u = Phi(z)``,
    the second from ``log(-log(1 - u))`` so that it holds where ``u`` is
    far below rounding."""
    lub = log_ndtr(-z)
    return lub, _log1mexp_exp(onp.log(theta) + _log_neg_log_ndtr(-z))


def _joe_log_pdf(x: Any, y: Any, theta: float) -> Any:
    # c = T^(1/theta - 2) ubar^(theta - 1) vbar^(theta - 1) (theta - 1 + T),
    # T = ubar^theta + vbar^theta (1 - ubar^theta)
    lub, l1mu = _joe_logs(x, theta)
    lvb, _ = _joe_logs(y, theta)
    log_t = onp.logaddexp(theta * lub, theta * lvb + l1mu)
    return (
        (1.0 / theta - 2.0) * log_t
        + (theta - 1.0) * (lub + lvb)
        + onp.log(theta - 1.0 + onp.exp(log_t))
    )


def _joe_h(x: Any, y: Any, theta: float) -> Any:
    # dC/du = (1 + r)^(1/theta - 1) (1 - vbar^theta), r = vbar^theta (1 -
    # ubar^theta) / ubar^theta: two non-positive logs, exact near 0
    lub, l1mu = _joe_logs(x, theta)
    lvb, _ = _joe_logs(y, theta)
    log_r = theta * lvb + l1mu - theta * lub
    # -log h = (1 - 1/theta) log(1 + r) - log(1 - vbar^theta), its log
    # from each term's
    with onp.errstate(divide="ignore", under="ignore"):
        log_neg = onp.logaddexp(
            onp.log(1.0 - 1.0 / theta) + _log_softplus(log_r),
            _log_neg_log1mexp_exp(
                onp.log(theta) + _log_neg_log_ndtr(-onp.asarray(y))
            ),
        )
    return _from_neglog(log_neg)


def _frank_log_pdf(x: Any, y: Any, theta: float) -> Any:
    if theta == 0.0:
        return onp.zeros(onp.broadcast_shapes(onp.shape(x), onp.shape(y)))
    x, y = onp.clip(x, -Z_MAX, Z_MAX), onp.clip(y, -Z_MAX, Z_MAX)
    u, v = ndtr(x), ndtr(y)
    # (the family's density in logs, as FrankCopula.pdf forms it before
    # its exp, which underflows far from the diagonal at large theta)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if theta > 0:
            return (
                onp.log(theta)
                + _log1mexp(theta)
                - theta * (u + v)
                - 2.0 * _frank_log_s(u, v, theta)
            )
        eta = -theta
        return (
            onp.log(eta)
            + _logexpm1(eta)
            + eta * (u + v)
            - 2.0 * _frank_log_t(u, v, eta)
        )


def _frank_h(x: Any, y: Any, theta: float) -> Any:
    if theta == 0.0:
        return onp.broadcast_to(y, onp.broadcast_shapes(x.shape, y.shape))
    x, y = onp.clip(x, -Z_MAX, Z_MAX), onp.clip(y, -Z_MAX, Z_MAX)
    # radially symmetric: 1 - h(v | u) = h(1 - v | 1 - u)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _score(
            _frank_log_du(ndtr(x), ndtr(y), theta),
            _frank_log_du(ndtr(-x), ndtr(-y), theta),
        )


def _amh_d(u: Any, ub: Any, v: Any, vb: Any, theta: float) -> Any:
    """``1 - theta (1 - u)(1 - v)`` without cancelling: as written for
    ``theta < 0`` (every term positive), else as ``(1 - theta) + theta
    (u + (1 - u) v)``."""
    if theta < 0:
        return 1.0 - theta * ub * vb
    return (1.0 - theta) + theta * (u + ub * v)


def _amh_log_pdf(x: Any, y: Any, theta: float) -> Any:
    # c = n / D^3; the numerator as (1 - theta)(1 - theta + theta (u + v))
    # + theta (1 + theta) u v for theta >= 0 (the family's: 2 u v at
    # theta = 1), and for theta < 0 as (1 + theta)(1 - theta (ubar + u
    # vbar)) - (1 - theta) theta (ubar + vbar), two non-negative terms that
    # do not cancel near (1, 1) (at theta = -1 it is 2 (ubar + vbar),
    # which the other form lost)
    x, y = onp.clip(x, -Z_MAX, Z_MAX), onp.clip(y, -Z_MAX, Z_MAX)
    u, ub, v, vb = ndtr(x), ndtr(-x), ndtr(y), ndtr(-y)
    if theta < 0:
        # (1 - theta^2) + theta (1 + theta) u v = (1 + theta)(1 - theta (1
        # - u v)), 1 - u v = ubar + u vbar: both terms non-negative
        num = (1.0 + theta) * (1.0 - theta * (ub + u * vb)) - (
            1.0 - theta
        ) * theta * (ub + vb)
    else:
        num = (1.0 - theta) * (1.0 - theta + theta * (u + v)) + theta * (
            1.0 + theta
        ) * (u * v)
    with onp.errstate(divide="ignore"):
        return onp.log(num) - 3.0 * onp.log(_amh_d(u, ub, v, vb, theta))


def _amh_h(x: Any, y: Any, theta: float) -> Any:
    # h = v (1 - theta vbar) / D^2 and 1 - h = vbar n / D^2, n = (1 +
    # theta) - theta (vbar + 2 ubar) + theta^2 ubar^2 vbar (every term
    # non-negative for theta < 0: 2 ubar + vbar (1 + ubar^2) at theta =
    # -1) or (1 - theta)(1 - theta vbar) + theta u (2 - theta vbar (1 +
    # ubar)) for theta >= 0
    x, y = onp.clip(x, -Z_MAX, Z_MAX), onp.clip(y, -Z_MAX, Z_MAX)
    u, ub, v, vb = ndtr(x), ndtr(-x), ndtr(y), ndtr(-y)
    one_m_vb = (1.0 - theta) + theta * v
    log_d = onp.log(_amh_d(u, ub, v, vb, theta))
    if theta < 0:
        rest = (
            (1.0 + theta)
            - theta * (vb + 2.0 * ub)
            + theta * theta * ub * ub * vb
        )
    else:
        rest = (1.0 - theta) * one_m_vb + theta * u * (
            2.0 - theta * vb * (1.0 + ub)
        )
    with onp.errstate(divide="ignore", invalid="ignore"):
        log_p = log_ndtr(y) + onp.log(one_m_vb) - 2.0 * log_d
        log_q = log_ndtr(-y) + onp.log(onp.maximum(rest, 0.0)) - 2.0 * log_d
    return _score(log_p, log_q)


_FAMILIES: dict = {
    GaussianCopula: (_gaussian_log_pdf, _gaussian_h),
    StudentTCopula: (_student_log_pdf, _student_h),
    ClaytonCopula: (_clayton_log_pdf, _clayton_h),
    GumbelCopula: (_gumbel_log_pdf, _gumbel_h),
    JoeCopula: (_joe_log_pdf, _joe_h),
    FrankCopula: (_frank_log_pdf, _frank_h),
    AMHCopula: (_amh_log_pdf, _amh_h),
}


def _unclipped(family: Any) -> tuple:
    """``(base, flip_first, flip_second, functions)`` of a family: its
    unrotated family, whether each score is reflected, and its
    ``(log_pdf, h)`` on the normal-score scale, or ``None`` where it has
    none (a family that is not built in)."""
    flips = (False, False)
    base = family
    if isinstance(family, RotatedCopula):
        base = family.base
        flips = family._flips()
    return base, flips[0], flips[1], _FAMILIES.get(type(base))


def exact(family: Any) -> bool:
    """Whether ``family`` is evaluated on the normal-score scale without
    clipping (every built-in family is)."""
    if isinstance(family, IndependenceCopula):
        return True
    return _unclipped(family)[3] is not None


def _clipped_u(z: Any) -> Any:
    return onp.clip(ndtr(onp.clip(z, -Z_MAX, Z_MAX)), _U_CLIP, 1 - _U_CLIP)


def log_pdf(family: Any, x: Any, y: Any, theta: Any) -> Any:
    """The log of the pair-copula's density at the normal scores ``x``,
    ``y``."""
    x = onp.clip(onp.asarray(x, dtype=float), -Z_CAP, Z_CAP)
    y = onp.clip(onp.asarray(y, dtype=float), -Z_CAP, Z_CAP)
    if isinstance(family, IndependenceCopula):
        return onp.zeros(onp.broadcast_shapes(x.shape, y.shape))
    base, f0, f1, functions = _unclipped(family)
    if functions is None:
        with onp.errstate(divide="ignore"):
            return onp.log(
                onp.asarray(
                    family.pdf(_clipped_u(x), _clipped_u(y), *theta),
                    dtype=float,
                )
            )
    x, y = (-x if f0 else x), (-y if f1 else y)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return functions[0](x, y, *[float(t) for t in theta])


def _conditional(
    family: Any, cond: Any, target: Any, theta: Any, target_first: bool
) -> Any:
    cond = onp.asarray(cond, dtype=float)
    target = onp.asarray(target, dtype=float)
    cond, target = onp.broadcast_arrays(cond, target)
    if isinstance(family, IndependenceCopula):
        return target.copy()
    edge = ~onp.isfinite(target)
    t = onp.clip(onp.where(edge, 0.0, target), -Z_CAP, Z_CAP)
    c = onp.clip(cond, -Z_CAP, Z_CAP)
    base, f0, f1, functions = _unclipped(family)
    if functions is None:
        u, v = (t, c) if target_first else (c, t)
        u, v = _clipped_u(u), _clipped_u(v)
        if target_first:
            p = family.dv(u, v, *theta)
            q = family._dv_upper(u, v, *theta)
        else:
            p = family.du(u, v, *theta)
            q = family._du_upper(u, v, *theta)
        with onp.errstate(divide="ignore", invalid="ignore"):
            out = _score(
                onp.log(onp.clip(onp.asarray(p, dtype=float), 0.0, 1.0)),
                onp.log(onp.clip(onp.asarray(q, dtype=float), 0.0, 1.0)),
            )
    else:
        # every built-in family is exchangeable: P(X <= x | Y = y) is its
        # h-function with the arguments swapped
        fc, ft = (f1, f0) if target_first else (f0, f1)
        c = -c if fc else c
        t = -t if ft else t
        with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = functions[1](c, t, *[float(v) for v in theta])
        out = -out if ft else out
    return onp.where(edge, target, out)


def second_given_first(family: Any, x: Any, y: Any, theta: Any) -> Any:
    """The normal score of :math:`P(Y \\le y \\mid X = x)` (``du``)."""
    return _conditional(family, x, y, theta, target_first=False)


def first_given_second(family: Any, x: Any, y: Any, theta: Any) -> Any:
    """The normal score of :math:`P(X \\le x \\mid Y = y)` (``dv``)."""
    return _conditional(family, y, x, theta, target_first=True)
