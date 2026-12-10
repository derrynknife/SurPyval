"""Lawless's conditional (exact) intervals of the Weibull and the Gumbel
(the smallest extreme value distribution), complete or type II censored
data (``method="exact"``, #1639).

On the log scale a Weibull is an extreme value distribution of location
``u = log(alpha)`` and scale ``b = 1 / beta``; a Gumbel is one of
location ``mu`` and scale ``sigma``. With any equivariant estimates
``u_hat``, ``b_hat`` (the maximum likelihood ones here), the ancillaries
``a_i = (y_i - u_hat) / b_hat`` and the pivots ``Z1 = (u_hat - u) /
b_hat`` and ``Z2 = b_hat / b``, the density of the pivots given the
ancillaries, for ``r`` failures among ``n`` units, the survivors at the
last failure, is (Lawless 1978; Lawless 2003, sections 5.1.2 to 5.2)

.. math::

    g(z_1, z_2 \\mid a) \\propto z_2^{r - 1}
        \\exp\\Big(z_2 \\sum_{\\text{failed}} a_i + r z_1 z_2
        - e^{z_1 z_2} \\sum_{\\text{all}} e^{a_i z_2}\\Big).

Given ``Z2 = z2``, ``s(z2) e^{Z1 z2}`` is Gamma(``r``), with ``s(z2) =
sum e^{a_i z2}``, so ``Z2``'s density is proportional to ``z2^(r - 2)
exp(z2 sum_failed a_i) / s(z2)^r``, and for the quantile ``y_p = u + w_p
b`` (``w_p = log(-log(1 - p))``) the pivot ``Z_p = (u_hat - y_p) /
b_hat`` has

.. math::

    P(Z_p \\le z \\mid a) = \\int_0^\\infty g_2(z_2 \\mid a)\\,
        P\\big(r,\\ s(z_2)\\, e^{z z_2 + w_p}\\big)\\, dz_2,

``P`` the regularised lower incomplete gamma function: a one-dimensional
quadrature, on ``log z2``. The bounds of ``F(x)`` are those of the
quantile, inverted: ``F(x) >= 1 - exp(-e^w)`` where ``P(Z_p <= (u_hat -
y) / b_hat | a) = alpha`` (Lawless 2003, section 5.2.2).
"""

from __future__ import annotations

from typing import Any

import numpy as np

_EPS = 4 * np.finfo(float).eps


class Conditional:
    """The law of the pivots given the ancillaries of one data set."""

    def __init__(self, a: np.ndarray, n: np.ndarray, failed: np.ndarray):
        from scipy.optimize import minimize_scalar

        self.a, self.n = a, n
        self.r = float(n[failed].sum())
        self.sum_failed = float(np.sum(n[failed] * a[failed]))

        def neg(v: float) -> float:
            return -self._log_weight(v)

        # (the log density of log z2 is concave: one mode)
        self.mode = float(minimize_scalar(neg, bracket=(-1.0, 1.0)).x)
        self.peak = self._log_weight(self.mode)
        low = high = 1.0
        while self._log_weight(self.mode - low) > self.peak - 50:
            low *= 2.0
        while self._log_weight(self.mode + high) > self.peak - 50:
            high *= 2.0
        self.limits = (self.mode - low, self.mode + high)
        self.total = self._integral(lambda v: 1.0)

    def log_s(self, z2: float) -> float:
        """``log sum n e^(a z2)``, from its largest term."""
        e = self.a * z2
        top = e.max()
        return float(top + np.log(np.sum(self.n * np.exp(e - top))))

    def _log_weight(self, v: float) -> float:
        """The log density of ``v = log z2``, unnormalised."""
        z2 = np.exp(v)
        return (
            (self.r - 1) * v + z2 * self.sum_failed - self.r * self.log_s(z2)
        )

    def _integral(self, f: Any) -> float:
        from scipy.integrate import quad

        def integrand(v: float) -> float:
            return np.exp(self._log_weight(v) - self.peak) * f(v)

        out, _ = quad(
            integrand,
            *self.limits,
            points=[self.mode],
            limit=200,
            epsabs=0.0,
            epsrel=1e-10,
        )
        return float(out)

    def tail_scale(self, z: float, upper: bool = False) -> float:
        """``P(Z2 <= z | a)``, or ``P(Z2 > z | a)`` (``upper``), each
        integrated over its own range (not as one minus the other)."""
        from scipy.integrate import quad

        v = np.log(z) if z > 0 else -np.inf
        v = min(max(v, self.limits[0]), self.limits[1])
        ends = (v, self.limits[1]) if upper else (self.limits[0], v)
        out, _ = quad(
            lambda u: np.exp(self._log_weight(u) - self.peak),
            *ends,
            limit=200,
            epsabs=0.0,
            epsrel=1e-10,
        )
        return float(out) / self.total

    def tail_quantile(self, z: float, w: float, upper: bool = False) -> float:
        """``P(Z_p <= z | a)``, or ``P(Z_p > z | a)`` (``upper``), for the
        quantile with ``w_p = w``."""
        from scipy.special import gammainc, gammaincc

        gamma = gammaincc if upper else gammainc

        def inner(v: float) -> float:
            log_x = self.log_s(np.exp(v)) + z * np.exp(v) + w
            return float(gamma(self.r, np.exp(min(log_x, 700.0))))

        return self._integral(inner) / self.total

    def scale_quantile(self, tail: float, upper: bool = False) -> float:
        """The ``z`` with ``tail`` of ``Z2``'s law below it (above it,
        ``upper``)."""
        from scipy.optimize import brentq

        lo, hi = np.exp(self.limits[0]), np.exp(self.limits[1])
        return brentq(
            lambda z: self.tail_scale(z, upper) - tail,
            lo,
            hi,
            xtol=1e-300,
            rtol=_EPS,
        )

    def pivot_quantile(
        self, tail: float, w: float, upper: bool = False
    ) -> float:
        """The ``z`` with ``tail`` of ``Z_p``'s law (``w_p = w``) below it
        (above it, ``upper``)."""
        return _root(
            lambda z: self.tail_quantile(z, w, upper) - tail, 1.0 + abs(w)
        )

    def w_at(self, z0: float, tail: float, upper: bool = False) -> float:
        """The ``w`` at which ``P(Z_p <= z0 | a)`` (``P(Z_p > z0 | a)``,
        ``upper``) is ``tail``."""
        return _root(
            lambda w: self.tail_quantile(z0, w, upper) - tail, 1.0 + abs(z0)
        )


def _root(f: Any, width: float) -> float:
    """The root of a monotone ``f``, bracketed by doubling ``[-width,
    width]`` (at most 64 times)."""
    from scipy.optimize import brentq

    for _ in range(64):
        low, high = f(-width), f(width)
        if np.sign(low) * np.sign(high) < 0:
            return brentq(f, -width, width, xtol=1e-12, rtol=_EPS)
        width *= 2.0
    raise ValueError(
        "method='exact': the conditional interval's tail probability is not "
        "reached within the quadrature's precision (alpha_ci too small for "
        "a numerical integral to resolve). Use a larger alpha_ci, or "
        "method='lr'."
    )
