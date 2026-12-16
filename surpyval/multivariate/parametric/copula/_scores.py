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
from scipy.special import log_ndtr, ndtr, ndtri_exp, stdtr

from .archimedean import (
    AMHCopula,
    ClaytonCopula,
    FrankCopula,
    GumbelCopula,
    IndependenceCopula,
    JoeCopula,
    _frank_log_du,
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

#: The largest normal score carried: ``Phi(-37.5)`` is about 5e-308, the
#: smallest normal double; a value beyond it is that value.
Z_MAX = 37.5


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
    return onp.clip(out, -Z_MAX, Z_MAX)


def _from_log(log_p: Any) -> Any:
    """The normal score of a probability given its log alone, which must
    keep its relative accuracy where it is near 0 (the probability near
    1)."""
    return _score(log_p, _log_one_minus_exp(onp.minimum(log_p, 0.0)))


def _softplus(x: Any) -> Any:
    return onp.logaddexp(0.0, x)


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
    return num / onp.sqrt(_one_minus_rho2(rho))


def _t_scores(z: Any, nu: float) -> Any:
    return StudentTCopula._quantile(nu, ndtr(z), ndtr(-z))


def _student_log_pdf(x: Any, y: Any, rho: float, nu: float) -> Any:
    a, b = _t_scores(x, nu), _t_scores(y, nu)
    one_m = _one_minus_rho2(rho)
    s = _toward(rho)
    quad = ((a - s * b) ** 2 + 2.0 * s * (1.0 - abs(rho)) * a * b) / (
        nu * one_m
    )
    return (
        _log_t_constant(nu)
        - 0.5 * onp.log(one_m)
        - (nu + 2.0) / 2.0 * onp.log1p(quad)
        + (nu + 1.0) / 2.0 * (onp.log1p(a**2 / nu) + onp.log1p(b**2 / nu))
    )


def _student_h(x: Any, y: Any, rho: float, nu: float) -> Any:
    a, b = _t_scores(x, nu), _t_scores(y, nu)
    scale = onp.hypot(a, onp.sqrt(nu)) * onp.sqrt(
        _one_minus_rho2(rho) / (nu + 1.0)
    )
    s = _toward(rho)
    t = ((b - s * a) + s * (1.0 - abs(rho)) * a) / scale
    with onp.errstate(divide="ignore"):
        return _score(
            onp.log(stdtr(nu + 1.0, t)), onp.log(stdtr(nu + 1.0, -t))
        )


def _clayton_log_base(lu: Any, lv: Any, theta: float) -> Any:
    """``log(u^-theta + v^-theta - 1)`` from ``log u`` and ``log v``
    (as ``ClaytonCopula._log_base``)."""
    a = -theta * lu
    b = -theta * lv
    m = onp.maximum(a, b)
    cap = ClaytonCopula._LOG_BASE_SPLIT
    with onp.errstate(over="ignore", invalid="ignore"):
        moderate = onp.log1p(
            onp.expm1(onp.minimum(a, cap)) + onp.expm1(onp.minimum(b, cap))
        )
        large = m + onp.log(onp.exp(a - m) + onp.exp(b - m) - onp.exp(-m))
    return onp.where(m > cap, large, moderate)


def _clayton_log_pdf(x: Any, y: Any, theta: float) -> Any:
    lu, lv = log_ndtr(x), log_ndtr(y)
    return (
        onp.log1p(theta)
        - (theta + 1.0) * (lu + lv)
        - (1.0 / theta + 2.0) * _clayton_log_base(lu, lv, theta)
    )


def _clayton_h(x: Any, y: Any, theta: float) -> Any:
    # dC/du = (1 + w)^(-1 - 1/theta), w = u^theta (v^-theta - 1): its log
    # is exact however near 0 it is (h near 1)
    lu, lv = log_ndtr(x), log_ndtr(y)
    with onp.errstate(divide="ignore"):
        log_w = theta * lu + _logexpm1(-theta * lv)
    return _from_log(-(1.0 + 1.0 / theta) * _softplus(log_w))


def _gumbel_logs(x: Any, y: Any, theta: float) -> tuple:
    gx, gy = -log_ndtr(x), -log_ndtr(y)  # -log u, -log v
    with onp.errstate(divide="ignore"):
        return gx, gy, onp.log(gx), onp.log(gy)


def _gumbel_log_pdf(x: Any, y: Any, theta: float) -> Any:
    # c = C (x y)^(theta - 1) A^(2 / theta - 2) (1 + (theta - 1) A^(-1 /
    # theta)) / (u v), A = x^theta + y^theta, in -log u and -log v
    gx, gy, lx, ly = _gumbel_logs(x, y, theta)
    hi, lo = onp.maximum(lx, ly), onp.minimum(lx, ly)
    log_a = theta * hi + _softplus(theta * (lo - hi))
    root = onp.exp(log_a / theta)
    return (
        -root
        + gx
        + gy
        + (theta - 1.0) * (lx + ly)
        + (2.0 / theta - 2.0) * log_a
        + onp.log1p((theta - 1.0) / root)
    )


def _gumbel_h(x: Any, y: Any, theta: float) -> Any:
    # log dC/du = -x expm1(L / theta) + (1 / theta - 1) L, L = log(1 +
    # (y / x)^theta): two non-positive terms, exact near 0
    gx, _, lx, ly = _gumbel_logs(x, y, theta)
    L = _softplus(theta * (ly - lx))
    return _from_log(-gx * onp.expm1(L / theta) + (1.0 / theta - 1.0) * L)


def _joe_log_pdf(x: Any, y: Any, theta: float) -> Any:
    # c = T^(1/theta - 2) ubar^(theta - 1) vbar^(theta - 1) (theta - 1 + T),
    # T = ubar^theta + vbar^theta (1 - ubar^theta)
    lub, lvb = log_ndtr(-x), log_ndtr(-y)
    with onp.errstate(divide="ignore"):
        log_t = onp.logaddexp(
            theta * lub, theta * lvb + _log_one_minus_exp(theta * lub)
        )
    return (
        (1.0 / theta - 2.0) * log_t
        + (theta - 1.0) * (lub + lvb)
        + onp.log(theta - 1.0 + onp.exp(log_t))
    )


def _joe_h(x: Any, y: Any, theta: float) -> Any:
    # dC/du = (1 + r)^(1/theta - 1) (1 - vbar^theta), r = vbar^theta (1 -
    # ubar^theta) / ubar^theta: two non-positive logs, exact near 0
    lub, lvb = log_ndtr(-x), log_ndtr(-y)
    with onp.errstate(divide="ignore"):
        log_r = theta * lvb + _log_one_minus_exp(theta * lub) - theta * lub
        return _from_log(
            (1.0 / theta - 1.0) * _softplus(log_r)
            + _log_one_minus_exp(theta * lvb)
        )


def _frank_log_pdf(x: Any, y: Any, theta: float) -> Any:
    if theta == 0.0:
        return onp.zeros(onp.broadcast_shapes(onp.shape(x), onp.shape(y)))
    with onp.errstate(divide="ignore"):
        return onp.log(FrankCopula().pdf(ndtr(x), ndtr(y), theta))


def _frank_h(x: Any, y: Any, theta: float) -> Any:
    if theta == 0.0:
        return onp.broadcast_to(y, onp.broadcast_shapes(x.shape, y.shape))
    # radially symmetric: 1 - h(v | u) = h(1 - v | 1 - u)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _score(
            _frank_log_du(ndtr(x), ndtr(y), theta),
            _frank_log_du(ndtr(-x), ndtr(-y), theta),
        )


def _amh_log_pdf(x: Any, y: Any, theta: float) -> Any:
    with onp.errstate(divide="ignore"):
        return onp.log(AMHCopula().pdf(ndtr(x), ndtr(y), theta))


def _amh_h(x: Any, y: Any, theta: float) -> Any:
    # h = v (1 - theta vbar) / D^2 and 1 - h = vbar ((1 - theta)(1 - theta
    # vbar) + theta u (2 - theta vbar (1 + ubar))) / D^2, D = 1 - theta
    # ubar vbar = (1 - theta) + theta (u + ubar v)
    u, ub, v, vb = ndtr(x), ndtr(-x), ndtr(y), ndtr(-y)
    one_m_vb = (1.0 - theta) + theta * v
    log_d = onp.log((1.0 - theta) + theta * (u + ub * v))
    with onp.errstate(divide="ignore", invalid="ignore"):
        log_p = log_ndtr(y) + onp.log(one_m_vb) - 2.0 * log_d
        rest = (1.0 - theta) * one_m_vb + theta * u * (
            2.0 - theta * vb * (1.0 + ub)
        )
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
    return onp.clip(ndtr(z), _U_CLIP, 1 - _U_CLIP)


def log_pdf(family: Any, x: Any, y: Any, theta: Any) -> Any:
    """The log of the pair-copula's density at the normal scores ``x``,
    ``y``."""
    x = onp.clip(onp.asarray(x, dtype=float), -Z_MAX, Z_MAX)
    y = onp.clip(onp.asarray(y, dtype=float), -Z_MAX, Z_MAX)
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
    t = onp.clip(onp.where(edge, 0.0, target), -Z_MAX, Z_MAX)
    c = onp.clip(cond, -Z_MAX, Z_MAX)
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
