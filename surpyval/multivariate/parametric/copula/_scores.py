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
from scipy.special import (
    gammaln,
    log_ndtr,
    ndtr,
    ndtri_exp,
    poch,
    stdtr,
    stdtrit,
)

from .archimedean import (
    AMHCopula,
    ClaytonCopula,
    FrankCopula,
    GumbelCopula,
    IndependenceCopula,
    JoeCopula,
    _clayton_theta,
    _log1mexp,
    _log_one_minus_exp,
    _logexpm1,
)
from .copula import _U_CLIP, RotatedCopula
from .elliptical import (
    _GAUSSIAN_NU,
    _GL_W,
    _GL_X,
    GaussianCopula,
    StudentTCopula,
    _log_t_constant,
    _normal_orthant,
    _normal_score,
    _one_minus_rho2,
    _toward,
)

#: The largest normal score a family that is not built in (evaluated
#: from probabilities through its own ``pdf`` and ``du``) takes:
#: ``Phi(-37.5)`` is about 5e-308, the smallest normal double; a score
#: beyond it is taken as it.
Z_MAX = 37.5
#: The largest normal score carried at all (``Phi(-1e4)`` is about
#: ``exp(-5e7)``): every built-in family is written in logs (of ``u``, of
#: ``1 - u``, of ``-log u`` or of a t-score) that hold to it, so a row far
#: in a tail keeps a finite, accurate log-likelihood.
Z_CAP = 1e6
_LOG_ROOT_2PI = 0.5 * float(onp.log(2.0 * onp.pi))


#: The scores past which scipy's own are not good to all digits
_FAR_SCORE = 30.0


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
        far = onp.abs(out) > _FAR_SCORE
        if onp.any(far):
            # (there it is 1e-12 off, and the chance read back from it 1e-7
            # for one of e^-300,000: a step of Newton's, by the hazard of
            # the normal, which is the score itself but for a share)
            size = onp.where(far, onp.abs(out), _FAR_SCORE)
            gap = log_ndtr(-size) - onp.where(low, log_p, log_q)
            step = gap / (size + 1.0 / size)
            step = onp.where(far & (onp.abs(step) < 1e-6 * size), step, 0.0)
            out = out + onp.sign(out) * step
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


def _log_half_ratio(a: float) -> float:
    """``log(Gamma(a + 1/2) / Gamma(a))``, as scipy's Pochhammer symbol
    (two ``gammaln`` of about ``a log a`` cancel to an error of 1e-7 at
    ``a = 5e7``)."""
    return float(onp.log(poch(a, 0.5)))


def _log_t_tail_constant(nu: float) -> float:
    """``log C`` with ``T_nu(-t) ~ C t^-nu`` as ``t`` grows: ``C = k
    nu^((nu - 1) / 2)``, ``k`` the t density's constant."""
    return float(
        _log_half_ratio(nu / 2.0)
        - 0.5 * onp.log(nu * onp.pi)
        + (nu - 1.0) / 2.0 * onp.log(nu)
    )


# Beyond |t| = exp(40) the t distribution's tail is its leading term
# C |t|^-nu to a relative 1e-34 (the next is of order nu^2 / t^2)
_T_LOG_FAR = 40.0
# Below this ``stdtr`` and ``stdtrit`` lose the tail (the smallest normal
# double is about exp(-708)); the tail is then the continued fraction's
_T_LOG_SMALL = -700.0


def _log_t_tail_cf(nu: float, log_t: Any) -> Any:
    """``log T_nu(-t)`` from ``log t``, by the incomplete beta function's
    continued fraction (Lentz), its prefactor in logs: ``T_nu(-t) = I_x
    (nu / 2, 1 / 2) / 2``, ``x = nu / (nu + t^2)``. It converges for ``x
    < (a + 1) / (a + b + 2)``, which holds wherever the tail is below
    ``exp(-700)``, for any ``nu``."""
    log_t = onp.asarray(log_t, dtype=float)
    a, b = nu / 2.0, 0.5
    # (log x = -log(1 + t^2 / nu) and log(1 - x) from w = log(t^2 / nu),
    # so that x near 1 at large nu keeps its accuracy: a log x is a sum
    # of order nu)
    w = 2.0 * log_t - onp.log(nu)
    log_x = -_softplus(w)
    log_1mx = w - _softplus(w)
    x = onp.exp(log_x)
    tiny = 1e-300
    c = onp.ones_like(x)
    d = 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / onp.where(onp.abs(d) < tiny, tiny, d)
    h = d.copy()
    for m in range(1, 5001):
        m2 = 2.0 * m
        for aa in (
            m * (b - m) * x / ((a - 1.0 + m2) * (a + m2)),
            -(a + m) * (a + b + m) * x / ((a + m2) * (a + 1.0 + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / onp.where(onp.abs(d) < tiny, tiny, d)
            c = 1.0 + aa / c
            c = onp.where(onp.abs(c) < tiny, tiny, c)
            step = d * c
            h = h * step
        if onp.all(onp.abs(step - 1.0) < 1e-16):
            break
    return (
        a * log_x
        + b * log_1mx
        - onp.log(a)
        - (gammaln(b) - _log_half_ratio(a))
        + onp.log(h)
        - onp.log(2.0)
    )


def _log_t_tail(nu: float, log_t: Any) -> Any:
    """``log T_nu(-|t|)`` from ``log |t|``, for any ``|t|``: by ``stdtr``
    where it is above ``exp(-700)``, by the continued fraction below it
    and by the leading term ``C |t|^-nu`` beyond ``|t| = exp(40)``."""
    log_t = onp.asarray(log_t, dtype=float)
    shape = log_t.shape
    log_t = log_t.reshape(-1)
    far = log_t > _T_LOG_FAR
    with onp.errstate(divide="ignore", over="ignore", under="ignore"):
        near = onp.log(stdtr(nu, -onp.exp(onp.where(far, 0.0, log_t))))
        small = ~far & (near < _T_LOG_SMALL)
        if small.any():
            near[small] = _log_t_tail_cf(nu, log_t[small])
    out = onp.where(far, _log_t_tail_constant(nu) - nu * log_t, near)
    return out.reshape(shape)


def _log_t_density(nu: float, log_t: Any) -> Any:
    """``log f_nu(t)`` from ``log |t|``."""
    return float(_log_half_ratio(nu / 2.0) - 0.5 * onp.log(nu * onp.pi)) - (
        nu + 1.0
    ) / 2.0 * onp.logaddexp(0.0, 2.0 * log_t - onp.log(nu))


#: The most Newton steps of ``_log_t_quantile``
_T_NEWTON = 200


def _log_t_quantile(nu: float, log_p: Any, lo: Any, hi: Any) -> Any:
    """``log t`` with ``log T_nu(-t) = log_p``, by Newton's method on
    ``log t`` kept within ``[lo, hi]`` (bisecting where a step leaves
    it): the tail where ``stdtrit`` cannot reach it. ``nan`` where
    ``_T_NEWTON`` steps do not find it (never seen, for scores to 1e6 and
    ``nu`` from 0.05 to 1e8), so that it shows (#1870)."""
    s = 0.5 * (lo + hi)
    for _ in range(_T_NEWTON):
        f = _log_t_tail(nu, s) - log_p
        lo = onp.where(f > 0, s, lo)
        hi = onp.where(f > 0, hi, s)
        # d log T(-e^s) / ds = -t f(t) / T(-t)
        slope = -onp.exp(s + _log_t_density(nu, s) - (f + log_p))
        step = s - f / slope
        inside = (step > lo) & (step < hi)
        new = onp.where(inside, step, 0.5 * (lo + hi))
        if onp.all(onp.abs(new - s) <= 1e-15 * onp.maximum(1.0, abs(s))):
            return new
        s = new
    missed = onp.abs(_log_t_tail(nu, s) - log_p) > 1e-9 * onp.abs(log_p)
    return onp.where(missed, onp.nan, s)


def _t_scores(z: Any, nu: float) -> tuple:
    """``(sign, log |t|)`` of the t-quantiles (``nu`` degrees of freedom)
    of ``Phi(z)``: from the smaller tail, ``log Phi(-|z|)``, by
    ``stdtrit`` where it is above ``exp(-700)``, by the tail's leading
    term beyond ``|t| = exp(40)`` and by a root of the tail's log
    between, so that no ``|t|`` overflows (it reaches 1e308 for ``nu``
    under 1) and none is lost to underflow (for large ``nu`` the tail
    underflows near ``|t| = 38``)."""
    z = onp.asarray(z, dtype=float)
    shape = z.shape
    z = z.reshape(-1)
    log_p = log_ndtr(-onp.abs(z))
    far = (_log_t_tail_constant(nu) - log_p) / nu
    use_far = far > _T_LOG_FAR
    with onp.errstate(divide="ignore", over="ignore", under="ignore"):
        t = stdtrit(nu, onp.exp(onp.where(use_far, -1.0, log_p)))
        near = onp.log(-onp.minimum(t, 0.0))
        small = ~use_far & (log_p < _T_LOG_SMALL)
        if small.any():
            # (the root lies between |z|, as the t's tail is the heavier
            # there, and the leading term's |t|, which bounds it above)
            zs = onp.abs(z[small])
            near[small] = _log_t_quantile(
                nu,
                log_p[small],
                onp.log(zs),
                onp.maximum(far[small], onp.log(zs)) + 1e-12,
            )
    return (
        onp.sign(z).reshape(shape),
        onp.where(use_far, far, near).reshape(shape),
    )


def _scaled(sa: Any, la: Any, sb: Any, lb: Any) -> tuple:
    """Two t-scores ``sa exp(la)``, ``sb exp(lb)`` divided by ``exp(M)``,
    ``M = max(la, lb, 0)``, and ``M``: each at most 1 in size."""
    M = onp.maximum(onp.maximum(la, lb), 0.0)
    with onp.errstate(under="ignore"):
        return sa * onp.exp(la - M), sb * onp.exp(lb - M), M


def _student_log_pdf(x: Any, y: Any, rho: float, nu: float) -> Any:
    # the bivariate t density over its margins' densities, in t-scores
    # scaled by exp(M) so that none of their squares overflows
    if nu > _GAUSSIAN_NU:
        return _gaussian_log_pdf(x, y, rho)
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
    if nu > _GAUSSIAN_NU:
        return _gaussian_h(x, y, rho)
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
    theta = _clayton_theta(theta)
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
    theta = _clayton_theta(theta)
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
    log_root = log_a / theta
    # (log(1 + (theta - 1) / root) as logaddexp(log root, log(theta -
    # 1)) - log root: root underflows to 0 where both scores are far
    # above 0, and theta - 1 is 0 at independence)
    with onp.errstate(divide="ignore"):
        log_tm1 = onp.log(theta - 1.0)
    return (
        -onp.exp(log_root)
        + onp.exp(lx)
        + onp.exp(ly)
        + (theta - 1.0) * (lx + ly)
        + (2.0 / theta - 2.0) * log_a
        + (onp.logaddexp(log_root, log_tm1) - log_root)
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
    # (log(theta - 1 + T) as a logaddexp: T underflows where both scores
    # are far above 0, and theta - 1 is 0 at independence)
    with onp.errstate(divide="ignore"):
        log_tm1 = onp.log(theta - 1.0)
    return (
        (1.0 / theta - 2.0) * log_t
        + (theta - 1.0) * (lub + lvb)
        + onp.logaddexp(log_tm1, log_t)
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


def _logs(z: Any) -> tuple:
    """``(log u, log(1 - u))`` at ``u = Phi(z)``, each accurate."""
    return log_ndtr(z), log_ndtr(-onp.asarray(z, dtype=float))


def _frank_log_s(lu: Any, lub: Any, lv: Any, theta: float) -> Any:
    """For ``theta > 0``, ``log S``, ``S = e^{-theta} expm1(theta (1 -
    u)) + e^{-theta v} (1 - e^{-theta u})``: two non-negative terms, each
    in logs from ``log u``, ``log(1 - u)`` and ``log v``, so that ``S``
    keeps its relative accuracy where ``u`` or ``1 - u`` is far below
    rounding."""
    lt = onp.log(theta)
    first = -theta + _logexpm1_exp(lt + lub)
    second = -theta * onp.exp(lv) + _log1mexp_exp(lt + lu)
    return onp.logaddexp(first, second)


def _frank_log_t(lu: Any, lv: Any, eta: float) -> Any:
    """For ``theta = -eta < 0``, ``log T``, ``T = expm1(eta) + expm1(eta
    u) expm1(eta v)`` (every term positive)."""
    le = onp.log(eta)
    return onp.logaddexp(
        _logexpm1(eta), _logexpm1_exp(le + lu) + _logexpm1_exp(le + lv)
    )


def _frank_log_du(lu: Any, lub: Any, lv: Any, lvb: Any, theta: float) -> Any:
    """``log dC/du`` of the Frank copula, ``theta != 0``, from the logs."""
    if theta > 0:
        # e^{-theta u} (1 - e^{-theta v}) / S
        return (
            -theta * onp.exp(lu)
            + _log1mexp_exp(onp.log(theta) + lv)
            - _frank_log_s(lu, lub, lv, theta)
        )
    # e^{eta u} expm1(eta v) / T
    eta = -theta
    return (
        eta * onp.exp(lu)
        + _logexpm1_exp(onp.log(eta) + lv)
        - _frank_log_t(lu, lv, eta)
    )


def _frank_log_pdf(x: Any, y: Any, theta: float) -> Any:
    if theta == 0.0:
        return onp.zeros(onp.broadcast_shapes(onp.shape(x), onp.shape(y)))
    (lu, lub), (lv, _) = _logs(x), _logs(y)
    u, v = onp.exp(lu), onp.exp(lv)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if theta > 0:
            return (
                onp.log(theta)
                + _log1mexp(theta)
                - theta * (u + v)
                - 2.0 * _frank_log_s(lu, lub, lv, theta)
            )
        eta = -theta
        return (
            onp.log(eta)
            + _logexpm1(eta)
            + eta * (u + v)
            - 2.0 * _frank_log_t(lu, lv, eta)
        )


def _frank_h(x: Any, y: Any, theta: float) -> Any:
    if theta == 0.0:
        return onp.broadcast_to(y, onp.broadcast_shapes(x.shape, y.shape))
    (lu, lub), (lv, lvb) = _logs(x), _logs(y)
    # radially symmetric: 1 - h(v | u) = h(1 - v | 1 - u)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _score(
            _frank_log_du(lu, lub, lv, lvb, theta),
            _frank_log_du(lub, lu, lvb, lv, theta),
        )


def _lse(*terms: Any) -> Any:
    """``log(sum(exp(terms)))``."""
    out = terms[0]
    for t in terms[1:]:
        out = onp.logaddexp(out, t)
    return out


def _amh_log_d(lu: Any, lub: Any, lv: Any, lvb: Any, theta: float) -> Any:
    """``log D``, ``D = 1 - theta (1 - u)(1 - v)``, without cancelling:
    ``1 + |theta| ubar vbar`` for ``theta < 0``, else ``(1 - theta) +
    theta (u + ubar v)``, every term non-negative."""
    if theta < 0:
        return onp.log1p(-theta * onp.exp(lub + lvb))
    return onp.logaddexp(
        onp.log(1.0 - theta), onp.log(theta) + onp.logaddexp(lu, lub + lv)
    )


def _amh_log_pdf(x: Any, y: Any, theta: float) -> Any:
    # c = n / D^3, n = (1 - theta)(1 - theta + theta (u + v)) + theta (1 +
    # theta) u v for theta >= 0 (the family's 2 u v at theta = 1), and
    # (1 - eta)(1 + eta (ubar + u vbar)) + eta (1 + eta)(ubar + vbar) for
    # theta = -eta < 0 (2 (ubar + vbar) at theta = -1): non-negative
    # terms, summed in logs from log u and log(1 - u) so that n keeps its
    # relative accuracy however far in a tail the scores are
    (lu, lub), (lv, lvb) = _logs(x), _logs(y)
    if theta < 0:
        eta = -theta
        log_n = onp.logaddexp(
            onp.log(1.0 - eta)
            + onp.log1p(eta * onp.exp(onp.logaddexp(lub, lu + lvb))),
            onp.log(eta * (1.0 + eta)) + onp.logaddexp(lub, lvb),
        )
    else:
        log_n = onp.logaddexp(
            onp.log(1.0 - theta)
            + onp.logaddexp(
                onp.log(1.0 - theta),
                onp.log(theta) + onp.logaddexp(lu, lv),
            ),
            onp.log(theta * (1.0 + theta)) + lu + lv,
        )
    return log_n - 3.0 * _amh_log_d(lu, lub, lv, lvb, theta)


def _amh_h(x: Any, y: Any, theta: float) -> Any:
    # h = v (1 - theta vbar) / D^2 and 1 - h = vbar n / D^2, n = (1 +
    # eta) + eta (vbar + 2 ubar) + eta^2 ubar^2 vbar for theta = -eta < 0
    # and, for theta >= 0, n = (1 - theta) A + theta u (A + D) with A = 1
    # - theta vbar = (1 - theta) + theta v (u (u + 2 v - u v) at theta =
    # 1): non-negative terms, summed in logs
    (lu, lub), (lv, lvb) = _logs(x), _logs(y)
    log_d = _amh_log_d(lu, lub, lv, lvb, theta)
    if theta < 0:
        eta = -theta
        log_a = onp.log1p(eta * onp.exp(lvb))
        log_n = _lse(
            onp.full(onp.shape(log_d), onp.log1p(-eta)),
            onp.log(eta) + lvb,
            onp.log(2.0 * eta) + lub,
            2.0 * onp.log(eta) + 2.0 * lub + lvb,
        )
    else:
        log_a = onp.logaddexp(onp.log(1.0 - theta), onp.log(theta) + lv)
        log_n = onp.logaddexp(
            onp.log(1.0 - theta) + log_a,
            onp.log(theta) + lu + onp.logaddexp(log_a, log_d),
        )
    log_p = lv + log_a - 2.0 * log_d
    log_q = lvb + log_n - 2.0 * log_d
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


def _log_diff_ndtr(a: Any, b: Any) -> Any:
    """``log(Phi(b) - Phi(a))`` for ``a <= b`` (either may be infinite),
    from the side of 0 where the two are smaller, so that it keeps its
    relative accuracy however far in a tail the range is; ``-inf`` where
    ``b <= a``."""
    a, b = onp.broadcast_arrays(
        onp.asarray(a, dtype=float), onp.asarray(b, dtype=float)
    )
    upper = a > 0
    # (in the upper half, Phi(b) - Phi(a) = Phi(-a) - Phi(-b))
    near, far = onp.where(upper, -a, b), onp.where(upper, -b, a)
    with onp.errstate(divide="ignore", invalid="ignore"):
        log_near = log_ndtr(near)
        out = log_near + _log_one_minus_exp(
            onp.minimum(log_ndtr(far) - log_near, 0.0)
        )
    return onp.where(b > a, out, -onp.inf)


def _log_normal_box(x0: Any, x1: Any, y0: Any, y1: Any, rho: float) -> Any:
    """``log P(x0 < X <= x1, y0 < Y <= y1)`` for standard normals with
    correlation ``rho``, however small: the integral over ``x`` of ``phi(x)
    (Phi(b1) - Phi(b0))``, ``b = (y - rho x) / sigma``, which is positive and
    log-concave. ``y0`` and ``y1`` may be infinite.

    By Gauss-Legendre on pieces that double in length away from each place
    where it can change fast (the ends, and where ``b0`` and ``b1`` are 0),
    the first half as long as its own scale there."""
    x0, x1, y0, y1 = onp.broadcast_arrays(x0, x1, y0, y1)
    sigma = float(onp.sqrt(_one_minus_rho2(rho)))
    if not sigma > 0:
        # (rho rounds to 1 or -1: no copula of the family)
        return onp.full(x0.shape, onp.nan)
    s, gap = _toward(rho), 1.0 - abs(rho)

    def bounds(x: Any) -> tuple:
        # (y - rho x, from y - s x and 1 - |rho|)
        shape = (slice(None),) + (None,) * (x.ndim - 1)
        return tuple(
            ((y[shape] - s * x) + s * gap * x) / sigma for y in (y0, y1)
        )

    def log_f(x: Any) -> Any:
        return -0.5 * x * x - _LOG_ROOT_2PI + _log_diff_ndtr(*bounds(x))

    if rho == 0.0:
        inner = [x0, x1]
    else:
        inner = [
            onp.clip(onp.where(onp.isfinite(y), y, x0) / rho, x0, x1)
            for y in (y0, y1)
        ]
    middle = onp.clip(0.0, x0, x1)
    points = onp.sort(onp.stack([x0, *inner, middle, x1], axis=1), axis=1)
    at = log_f(points)
    top = onp.max(at, axis=1)
    # Each point's scale: one over the slope of the log there
    low, high = bounds(points)
    with onp.errstate(over="ignore"):
        pull = onp.exp(
            -0.5 * low**2 - _LOG_ROOT_2PI - _log_diff_ndtr(low, high)
        )
        pull = pull - onp.exp(
            -0.5 * high**2 - _LOG_ROOT_2PI - _log_diff_ndtr(low, high)
        )
    slope = onp.abs(-points + rho / sigma * pull)
    # (and the density's own, as the slope can be 0)
    steep = 1.0 + abs(rho) / sigma
    scale = 1.0 / onp.fmax(onp.where(onp.isfinite(slope), slope, 0.0), steep)
    half = 0.5 * onp.diff(points, axis=1)
    total = onp.zeros(x0.shape)
    for k in range(half.shape[1]):
        length = half[:, k]
        if not onp.any(length > 0):
            continue
        for anchor, side in ((k, 1.0), (k + 1, -1.0)):
            unit = onp.minimum(0.5 * scale[:, anchor], length)
            ratio = length / onp.where(unit > 0, unit, 1.0)
            pieces = int(onp.ceil(onp.log2(max(float(ratio.max()), 1.0)))) + 1
            edges = unit[:, None] * 2.0 ** onp.arange(pieces)[None, :]
            edges = onp.minimum(edges, length[:, None])
            edges[:, -1] = length
            edges = onp.concatenate([onp.zeros((len(unit), 1)), edges], axis=1)
            h = 0.5 * onp.diff(edges, axis=1)
            c = 0.5 * (edges[:, 1:] + edges[:, :-1])
            d = c[:, :, None] + h[:, :, None] * _GL_X
            x = points[:, anchor][:, None, None] + side * d
            f = onp.exp(log_f(x) - top[:, None, None])
            total += onp.sum(h[:, :, None] * _GL_W * f, axis=(1, 2))
    return top + onp.log(total)


# -- the quadrants in logs --------------------------------------------------
# ``log P(X <= x, Y > y)``, each family in its own orientation (``theta`` its
# parameter): the quadrant that empties as the dependence grows. The
# identities are those of the families' ``_below_above``.
def _clayton_side(x: Any, y: Any, theta: float) -> Any:
    # u (1 - (1 + w)^(-1/theta)), w = u^theta (v^-theta - 1)
    theta = _clayton_theta(theta)
    lu = log_ndtr(x)
    log_w = theta * lu + _logexpm1_exp(onp.log(theta) + _log_neg_log_ndtr(y))
    return lu + _log1mexp_exp(_log_softplus(log_w) - onp.log(theta))


def _gumbel_side(x: Any, y: Any, theta: float) -> Any:
    # u (1 - e^-(A - x)), A - x = x expm1(L / theta)
    lx, ly = _log_neg_log_ndtr(x), _log_neg_log_ndtr(y)
    log_l = _log_softplus(theta * (ly - lx)) - onp.log(theta)
    return log_ndtr(x) + _log1mexp_exp(lx + _logexpm1_exp(log_l))


def _joe_side(x: Any, y: Any, theta: float) -> Any:
    # ubar expm1(log(1 + r) / theta), r as in ``_joe_h``
    lub, l1mu = _joe_logs(x, theta)
    log_r = theta * log_ndtr(-y) + l1mu - theta * lub
    return lub + _logexpm1_exp(_log_softplus(log_r) - onp.log(theta))


def _frank_side(x: Any, y: Any, theta: float) -> Any:
    # C at -theta < 0 and (u, 1 - v): log(1 + e^(theta (u - v)) (1 -
    # e^(-theta u)) (1 - e^(-theta (1 - v))) / (1 - e^-theta)) / theta
    lt = onp.log(theta)
    log_a = (
        theta * (ndtr(x) - ndtr(y))
        + _log1mexp_exp(lt + log_ndtr(x))
        + _log1mexp_exp(lt + log_ndtr(-y))
        - _log1mexp(theta)
    )
    return _log_softplus(log_a) - lt


_SIDES: dict = {
    ClaytonCopula: _clayton_side,
    GumbelCopula: _gumbel_side,
    JoeCopula: _joe_side,
}


def _log_quadrant(
    family: Any, a: int, b: int, x: Any, y: Any, theta: Any
) -> Any:
    """The log of the mass of a quadrant at the scores ``x``, ``y``, below a
    score where its code is -1 and above it where 1; ``None`` where the
    family has no form of it in logs (the Student-t), or where it cannot
    be too small for a float (the AMH, and the quadrants that a family's
    dependence fills)."""
    base, f0, f1, _ = _unclipped(family)
    if f0:
        a, x = -a, -x
    if f1:
        b, y = -b, -y
    t = float(theta[0]) if len(theta) else 0.0
    if type(base) is GaussianCopula:
        return _normal_orthant(-a * x, -b * y, a * b * t, log=True)
    side = _SIDES.get(type(base))
    if type(base) is FrankCopula and t != 0.0:
        side = _frank_side
        if t < 0:  # the family seen from the side
            b, y, t = -b, -y, -t
    if side is None or a == b:
        return None
    return side(x, y, t) if a == -1 else side(y, x, t)


def _log_mass(
    family: Any, a: int, b: int, end0: tuple, end1: tuple, theta: Any
) -> Any:
    """:func:`_log_quadrant` where the mass is too small for a float, and the
    log of the family's own (``Copula._quadrant``) elsewhere. ``end0`` and
    ``end1`` are each slot's ``(u, score)``."""
    (u, x), (v, y) = end0, end1
    mass = onp.asarray(family._quadrant(u, v, a == 1, b == 1, theta))
    out = onp.log(onp.clip(mass, 1e-300, None))
    lost = ~(mass > 1e-300)
    if lost.any():
        logs = _log_quadrant(family, a, b, x[lost], y[lost], theta)
        out[lost] = onp.nan if logs is None else logs
    return out


def _log_less(large: Any, small: Any) -> Any:
    """``log(e^large - e^small)``; ``nan`` where the difference has lost
    more than nine digits."""
    gap = _log_one_minus_exp(onp.minimum(small - large, 0.0))
    return onp.where(gap > onp.log(1e-7), large + gap, onp.nan)


def _difference(sides: Any) -> Any:
    """``log(e^large - e^small)`` from the first of two ``sides``, each a
    function of the rows asked for that gives ``(large, small)``, and from
    the second for the rows where the first has lost more than three
    digits: the one that keeps more of them, or ``nan`` (:func:`_log_less`)."""
    large, small = sides[0](slice(None))
    out = _log_less(large, small)
    lost = ~(out - large > onp.log(1e-3))
    if lost.any():
        other, less = sides[1](lost)
        again = _log_less(other, less)
        better = ~onp.isnan(again) & ~(out[lost] - large[lost] > again - other)
        out[lost] = onp.where(better, again, out[lost])
    return out


def _log_strip(
    family: Any, b: int, ends: tuple, end1: tuple, theta: Any
) -> Any:
    """The log of the mass between the two ``ends`` of the first slot, and
    below (``b = -1``) or above (1) ``end1`` in the second: the difference
    of two quadrants, on the side where they are the smaller."""
    low, high = ends

    def side(a: int, near: tuple, far: tuple) -> Any:
        return lambda rows: [
            _log_mass(family, a, b, _rows(e, rows), _rows(end1, rows), theta)
            for e in (near, far)
        ]

    # (the side of the end that is nearer to its own)
    turn = float(onp.mean(high[1] + low[1])) > 0
    sides = side(-1, high, low), side(1, low, high)
    return _difference(sides[::-1] if turn else sides)


def _rows(end: tuple, rows: Any) -> tuple:
    return tuple(e[rows] for e in end)


def log_factor(
    family: Any, a: int, b: int, ends0: tuple, ends1: tuple, theta: Any
) -> Any:
    """The log of a pair-copula's factor for rows with the censoring codes
    ``a`` and ``b`` (``Copula._log_factor``), from each slot's ``(u, ulo,
    uhi)``: exact where the factor is too small for a float. ``None`` for
    what has no form in logs: a family that is not built in, and a quadrant
    of the Student-t. A row with an interval beside a censored value, or
    another interval, is a difference of quadrants, ``nan`` where that has
    lost its digits."""
    if not exact(family) or isinstance(family, IndependenceCopula):
        return None
    with onp.errstate(all="ignore"):
        (x, x0, x1), (y, y0, y1) = (
            [_normal_score(p, 1.0 - p) for p in ends]
            for ends in (ends0, ends1)
        )
        if a == 0 and b == 0:
            return log_pdf(family, x, y, theta)
        if a == 0 and b == 2:
            return _log_diff_ndtr(
                second_given_first(family, x, y0, theta),
                second_given_first(family, x, y1, theta),
            )
        if a == 2 and b == 0:
            return _log_diff_ndtr(
                first_given_second(family, x0, y, theta),
                first_given_second(family, x1, y, theta),
            )
        if a == 0:
            return log_ndtr(-b * second_given_first(family, x, y, theta))
        if b == 0:
            return log_ndtr(-a * first_given_second(family, x, y, theta))
        if 2 not in (a, b):
            return _log_quadrant(family, a, b, x, y, theta)
        if isinstance(family, GaussianCopula):
            box = [
                {
                    -1: (onp.full(z.shape, -onp.inf), z),
                    1: (z, onp.full(z.shape, onp.inf)),
                    2: (z0, z1),
                }[code]
                for code, (z, z0, z1) in ((a, (x, x0, x1)), (b, (y, y0, y1)))
            ]
            # (over the series with two ends)
            first, second = box if a == 2 else box[::-1]
            return _log_normal_box(*first, *second, float(theta[0]))
        (u, u0, u1), (v, v0, v1) = ends0, ends1
        first, second = ((u0, x0), (u1, x1)), ((v0, y0), (v1, y1))
        if a == 2 and b == 2:

            def side(code: int, near: tuple, far: tuple) -> Any:
                return lambda rows: [
                    _log_strip(
                        family,
                        code,
                        tuple(_rows(e, rows) for e in first),
                        _rows(e, rows),
                        theta,
                    )
                    for e in (near, far)
                ]

            low, high = second
            return _difference((side(-1, high, low), side(1, low, high)))
        if a == 2:
            return _log_strip(family, b, first, (v, y), theta)
        # (every built-in family is exchangeable; a rotation by 90 degrees
        # is one by 270 with the series changed over)
        turned = family
        if isinstance(family, RotatedCopula) and family.rotation in (90, 270):
            turned = family.base.rotated(360 - family.rotation)
        return _log_strip(turned, a, second, (u, x), theta)
