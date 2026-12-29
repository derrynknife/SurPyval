"""Mills' ratio of the normal, and the gap between two of its values, for the
InverseGaussian and for the proof that its fit is the best."""

from typing import Any

import numpy as onp

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import Boxable

from ._stable import _erfcx

_SQRT_HALF_PI = float(onp.sqrt(onp.pi / 2.0))
_SQRT2 = float(onp.sqrt(2.0))


def mills_ratio(x: Boxable) -> Boxable:
    r"""Mills' ratio :math:`M(x) = (1 - \Phi(x)) / \phi(x) = \sqrt{\pi/2}\,
    \operatorname{erfcx}(x / \sqrt 2)`, for :math:`x \geq 0`."""
    return _SQRT_HALF_PI * _erfcx(x / _SQRT2)


#: Gauss-Legendre nodes and weights on [-1, 1] for the gap of Mills'
#: ratio (``mills_gap``).
_GL_NODES, _GL_WEIGHTS = (
    onp.asarray(v, dtype=float) for v in onp.polynomial.legendre.leggauss(12)
)
#: Above this t, ``1 - t M(t)`` is its asymptotic series (12 terms: the
#: last is 5e-19 of it at t = 20); below it, the direct form, which loses
#: at most t^2 eps.
_SERIES_T = 20.0
_DOUBLE_FACTORIAL = tuple(
    float(onp.prod(onp.arange(1, 2 * n + 2, 2))) for n in range(12)
)


def _one_minus_t_mills(t: Boxable) -> Boxable:
    r""":math:`1 - t M(t) = -M'(t)`, positive, about :math:`1/t^2` for a
    large :math:`t`."""
    big = t > _SERIES_T
    t_s = np.where(big, t, _SERIES_T)
    w = 1.0 / (t_s * t_s)
    series: Any = 0.0
    for k in reversed(range(12)):
        series = series * w + (-1.0) ** k * _DOUBLE_FACTORIAL[k]
    series = series * w
    t_d = np.where(big, 1.0, t)
    return np.where(big, series, 1.0 - t_d * mills_ratio(t_d))


def mills_gap(a: Boxable, d: Boxable) -> Boxable:
    r""":math:`M(a) - M(b)` for :math:`a > 0` and :math:`b = a + d`.
    Where :math:`b` is close to :math:`a` (far above the mean) the
    difference of the two cancels, to nothing at all by :math:`x/\mu =
    10^{16}`; there it is
    the integral :math:`\int_a^b (1 - t M(t))\,dt` by twelve-point
    Gauss-Legendre, of a smooth integrand on an interval no longer than
    half its start."""
    near = d < 0.5 * a
    if not np.any(near):
        return mills_ratio(a) - mills_ratio(a + d)
    a_n = np.where(near, a, 1.0)
    half = 0.5 * np.where(near, d, 0.2)
    total: Any = 0.0
    for node, weight in zip(_GL_NODES, _GL_WEIGHTS):
        total = total + weight * _one_minus_t_mills(a_n + half * (1.0 + node))
    quad = half * total
    if np.all(near):
        return quad
    a_f = np.where(near, 1.0, a)
    d_f = np.where(near, 2.0, d)
    return np.where(near, quad, mills_ratio(a_f) - mills_ratio(a_f + d_f))
