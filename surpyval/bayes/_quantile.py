"""The quantile of a posterior predictive distribution, inverted from its
``ff`` and ``sf`` between the quantiles of the posterior's draws."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

#: A time past any unit's life, whose logarithm and square are finite.
_FAR = 1e150


def log_gap(
    curve: Callable[[str, float], float], p: float
) -> Callable[[float], float]:
    """A function of time below 0 before the quantile at ``p`` and above it
    after: ``log ff - log p`` up to one half, ``log(1 - p) - log sf`` above
    (``1 - p`` is exact there). ``ff - p`` itself is flat to a rounding
    wherever ``ff`` is near 1, and a root-finder cannot leave such a
    stretch. ``curve("ff", t)`` and ``curve("sf", t)`` are the predictive
    distribution's. A log is held to -1000, below that of any double, so
    the ends of a bracket where nothing has failed, or nothing is left, are
    finite numbers of the right sign."""
    lower = p <= 0.5
    target = float(np.log(p) if lower else np.log1p(-p))

    def gap(t: float) -> float:
        v = float(curve("ff" if lower else "sf", t))
        if np.isnan(v):
            return float("nan")
        with np.errstate(divide="ignore"):
            log_v = max(float(np.log(v)), -1000.0)
        return log_v - target if lower else target - log_v

    return gap


def solve_on_log_time(
    f: Callable[[float], float], a: float, b: float, fb: float
) -> float:
    """The root of ``f`` (negative at ``a >= 0``, positive at ``b``)
    sought on the log of time, so it is found to a relative tolerance
    however close to 0 it is (a posterior point of a small shape puts
    the quantile at 1e-12 decades below the points' own quantiles). From
    a bracket starting at 0, a positive lower end is found first."""
    lo = a
    if lo == 0:
        lo = b
        flo = fb
        while flo >= 0 and lo > 5e-324:
            lo = lo * 1e-8 if lo > 1e-300 else 5e-324
            flo = f(lo)
        if flo >= 0:
            return lo
    if lo == b:
        return b

    def g(v: float) -> float:
        return f(float(np.exp(v)))

    v_lo, v_hi = float(np.log(lo)), float(np.log(b))
    # ``exp(log(t))`` need not be ``t`` to the last bit, so the ends of the
    # bracket are taken again on the log scale: where one has the other
    # end's sign there, the root is within a rounding of that end.
    g_lo, g_hi = g(v_lo), g(v_hi)
    if not g_lo < 0:
        return float(np.exp(v_lo)) if g_lo == g_lo else lo
    if not g_hi > 0:
        return float(np.exp(v_hi)) if g_hi == g_hi else b
    # To the last digits of the time, not of its log: near a time of 1
    # (the upper edge of a Beta) the log is near 0, and an absolute
    # tolerance of 1e-15 on it left the time nine doubles out, which moves
    # a tail probability of 1e-12 there by 1e-7 of itself.
    root = brentq(
        g,
        v_lo,
        v_hi,
        xtol=5e-324,
        rtol=4 * np.finfo(float).eps,
        maxiter=1000,
    )
    return float(np.exp(root))


def predictive_quantile(
    curve: Callable[[str, float], float], p: float, draws: npt.NDArray
) -> float:
    """The time by which the posterior predictive distribution, ``curve``
    as :func:`log_gap` takes it, has reached ``p``, from ``draws``, each
    draw's own quantile at ``p``.

    The predictive curve is the mean of the draws' curves, so it reaches
    ``p`` between the smallest and the largest of their quantiles. One draw
    with a nearly level tail may have its own at 1e30, so the root is
    sought on the log of time. One that levels off below ``p`` (a cured
    share above ``1 - p``) has none, and the mean of them all may reach
    ``p`` all the same: the answer is ``inf`` only where it does not."""
    draws = draws[~np.isnan(draws)]
    if not draws.size:
        return float("nan")
    if p in (0.0, 1.0):
        return float(draws.min() if p == 0 else draws.max())
    ends = draws[np.isfinite(draws)]
    if not ends.size:
        return float(draws.max())
    a, b = float(ends.min()), float(ends.max())
    gap = log_gap(curve, p)
    if gap(a) >= 0 or (a == b and ends.size == draws.size):
        # (an atom at the smallest, a zero-inflated model's failures at 0)
        return a
    at_b = gap(b)
    if not at_b >= 0:
        # Not reached where the last of the draws that reach it does
        if b < _FAR:
            b, at_b = _FAR, gap(_FAR)
        if not at_b >= 0:
            return float("inf")
    if a < 0:
        # (a baseline on the whole line)
        at_0 = gap(0.0)
        if at_0 == 0:
            return 0.0
        if at_0 > 0:
            return -solve_on_log_time(lambda t: -gap(-t), 0.0, -a, -gap(a))
        a = 0.0
    return solve_on_log_time(gap, a, b, at_b)
