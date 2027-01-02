r"""The mean residual life of a GeneralizedF by one fixed rule.

With :math:`v = \delta (\ln t - \mu) / \sigma + \ln(s_1 / s_2)`, the density
of ``v`` is proportional to :math:`e^{g(v)}`, :math:`g(v) = -s_1 \ln(1 +
e^{-v}) - s_2 \ln(1 + e^v)`, so the mean residual life at ``x`` is

.. math::
    \int_{v_x} (t - x) e^{g(v)} dv \Big/ \int_{v_x} e^{g(v)} dv ,

two integrals of elementary functions. As a ratio of incomplete betas it
lost digits in proportion to the shapes (1e-8 at P = 2e-7), and as an
integral of the survival function it took 500 to 900 calls of it (#2043).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.special import expit

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)

#: The multiples of its width, either side of a density's top, at which its
#: panels end: they double, and the last is past any rate a finite mean
#: leaves.
_DOUBLINGS = np.concatenate([[0.5], 2.0 ** np.arange(0, 60)])

#: Below this ``|d|``, ``ln(1 + p (e^d - 1)) - p d`` is summed as a series.
_SERIES_D = 0.05

#: Above this ``d`` its exponential is not formed.
_FAR_D = 600.0


def _excess(d: npt.NDArray, p: float, q: float) -> npt.NDArray:
    r""":math:`\ln(1 + p (e^d - 1)) - p d`, ``q`` being ``1 - p``: to its
    own precision at a small ``d``, where it is about :math:`p q d^2 / 2`,
    from the cumulants of a Bernoulli variable."""
    e = p * q
    c = q - p
    # the cumulants 2 to 9, each over its factorial
    k = (
        e / 2.0,
        e * c / 6.0,
        e * (1.0 - 6.0 * e) / 24.0,
        e * c * (1.0 - 12.0 * e) / 120.0,
        e * (1.0 - 30.0 * e + 120.0 * e**2) / 720.0,
        e * c * (1.0 - 60.0 * e + 360.0 * e**2) / 5040.0,
        e * (1.0 - 126.0 * e + 1680.0 * e**2 - 5040.0 * e**3) / 40320.0,
        e * c * (1.0 - 252.0 * e + 5040.0 * e**2 - 20160.0 * e**3) / 362880.0,
    )
    near = np.abs(d) < _SERIES_D
    d_s = np.where(near, d, 0.0)
    total = np.zeros_like(d)
    for coefficient in k[::-1]:
        total = coefficient + d_s * total
    # From the side of the smaller of p and q, whose log1p keeps the digits
    # of a number that may be 1e-13: with d and p, or -d and q
    if p > q:
        d, p, q = -d, q, p
    d_l = np.where(near, 1.0, d)
    far = d_l > _FAR_D
    direct = np.where(
        far,
        np.logaddexp(np.log(q), np.log(p) + d_l),
        np.log1p(p * np.expm1(np.where(far, 1.0, d_l))),
    )
    return np.where(near, d_s * d_s * total, direct - p * d_l)


def _breaks(start: float, tops: list) -> npt.NDArray:
    """The ends of the panels from ``start`` up, about each of ``tops``
    (a place and a width)."""
    ends: list = [[start]]
    for top, width in tops:
        ends += [top - width * _DOUBLINGS, [top], top + width * _DOUBLINGS]
    out = np.unique(np.concatenate(ends))
    return np.asarray(out[(out >= start) & np.isfinite(out)], dtype=float)


def mean_residual_life(
    x: float, mu: float, sigma: float, delta: float, s1: float, s2: float
) -> float:
    """The mean residual life at one time ``x > 0`` of the GeneralizedF
    with the shapes ``s1`` and ``s2`` and a finite mean (``s2 > sigma /
    delta``)."""
    k = sigma / delta
    z = (np.log(x) - mu) / k
    # Everything is measured from the anchor, the density's top or ``x``
    # where that is past it, so that no exponent there is a difference of
    # large numbers: d = v - v_anchor.
    z_a = max(z, 0.0)
    v_a = z_a + np.log(s1) - np.log(s2)
    p, q = float(expit(v_a)), float(expit(-v_a))
    # g'(v) at the anchor, s1 - (s1 + s2) p, without that difference
    slope = s1 * s2 * np.expm1(-z_a) / (s2 * np.exp(-z_a) + s1)
    start = min(z, 0.0)

    # The tops of the density and of the density times t, each with the
    # width there; the place where the exponent bends, v = 0; the ends of
    # a small shape's long level side, about ln(1 + 1 / s1) past the top
    # and ln(1 + 1 / s2) short of it; and ``x``.
    tops: list[tuple[float, float]] = [
        (-v_a, 1.0),
        (np.log1p(1.0 / s1) - z_a, 1.0),
        (-np.log1p(1.0 / s2) - z_a, 1.0),
    ]
    for m in (0.0, k):
        # (ln((s1 + m) / (s2 - m)) - v_a, where m may be 1e-20 of them)
        top = np.log1p(m / s1) - np.log1p(-m / s2) - z_a
        width = np.sqrt(1.0 / (s1 + m) + 1.0 / (s2 - m))
        tops.append((top, min(1.0, width)))
    bend = np.sqrt((s1 + s2) * p * q)
    if start == 0.0:
        tops.append((0.0, 1.0 / (1.0 + abs(slope) + bend)))
    ends = _breaks(start, tops)
    half = 0.5 * np.diff(ends)[:, None]
    d = (0.5 * (ends[1:] + ends[:-1])[:, None] + half * _NODES).ravel()
    log_w = np.log(half * _WEIGHTS).ravel()
    with np.errstate(all="ignore"):
        log_f = slope * d - (s1 + s2) * _excess(d, p, q) + log_w
        # t - x over the anchor's time
        log_t = log_f + k * d + np.log(-np.expm1(-k * (d - start)))
        top_f, top_t = np.nanmax(log_f), np.nanmax(log_t)
        ratio = np.nansum(np.exp(log_t - top_t)) / np.nansum(
            np.exp(log_f - top_f)
        )
        return float(np.exp(np.log(x) - k * start + top_t - top_f) * ratio)
