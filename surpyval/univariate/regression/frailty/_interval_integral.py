"""The frailty integral of a group with left- or interval-censored rows.

Given its frailty ``u``, a row whose event is known to lie in ``(l, r]``
has the probability ``exp(-u H(l)) - exp(-u H(r))``, so a group with ``D``
events, a total cumulative hazard ``H`` (its exact and right-censored rows'
and the lower ends of its intervals) and intervals of cumulative hazard
``d_j = H(r_j) - H(l_j)`` needs

.. math::
    \\log \\int_0^\\infty u^D e^{-u H}
    \\prod_j \\big(1 - e^{-u d_j}\\big)^{w_j} \\, dG_\\theta(u).

Multiplied out, the product is a sum of ``2^m`` Laplace transforms with
alternating signs, whose terms cancel: forty such rows lose every digit of
a double, and one narrow interval loses most of them. Every factor of the
integrand is positive, so the integral itself is taken instead, by
quadrature in ``v = log u`` (:func:`interval_log_integral`), which loses
none: the values are within 1e-11 (log-normal: 1e-10) of the same in
30 digits or more
(``test_frailty_entry_interval.py``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from autograd.extend import defvjp, primitive
from autograd.scipy.special import gammaln as _ad_gammaln
from autograd.scipy.special import logsumexp as _ad_logsumexp
from autograd.tracer import getval, isbox

import surpyval.utils.boxed_numpy as anp

#: The families whose frailty has a density in closed form, so that the
#: integral can be taken over it. (The positive stable's is itself an
#: integral, and its transform's closed form is the alternating sum.)
DENSITY_FAMILIES = ("gamma", "lognormal", "inverse_gaussian")

#: The largest step of the trapezoid rule in ``v`` (``_EDGE_STEP``, divided
#: by ``1 + _EDGE_SHARPENS * log`` of the group's count of intervals, whose
#: product rises the more steeply the more there are) and as a share of the
#: integrand's scale at its mode (``_PEAK_STEP``), and the fall in nats from
#: the mode at which the rule stops on either side.
_EDGE_STEP = 0.24
_EDGE_SHARPENS = 0.3
_PEAK_STEP = 0.4
_DROP = 37.0
#: The most nodes of a rule: enough for a log-normal ``theta`` of 40000.
#: Beyond, the step grows, and the edges it no longer resolves are a
#: vanishing share of so wide an integral.
_MOST_NODES = 20000
_EPS = float(np.finfo(float).eps)
_EXP_CAP = 700.0


@primitive
def _sum_by_group(values: npt.NDArray, starts: npt.NDArray) -> npt.NDArray:
    """The sums of consecutive rows of ``values`` (``J x N``), a group
    starting at each of ``starts``."""
    return np.add.reduceat(values, starts, axis=0)


def _spread(starts: npt.NDArray, size: int) -> npt.NDArray:
    return np.repeat(np.arange(starts.size), np.diff(np.r_[starts, size]))


defvjp(
    _sum_by_group,
    lambda ans, values, starts: lambda g: g[_spread(starts, len(values))],
    argnums=(0,),
)


def _expm1_minus(v: npt.NDArray) -> npt.NDArray:
    """``exp(v) - 1 - v``, by its series near 0, where the difference
    loses its digits."""
    small = np.abs(v) < 0.05
    z = np.where(small, v, 0.0)
    tail = 1.0 + z / 8.0
    for k in (7.0, 6.0, 5.0, 4.0, 3.0):
        tail = 1.0 + z / k * tail
    return np.where(small, 0.5 * z**2 * tail, np.expm1(v) - v)


def _log_constant(theta: Any, family: str) -> Any:
    """The normalising constant of the density of ``v``: with
    :func:`_shape`, its logarithm."""
    if family == "positive_stable":
        return -0.5 * np.log(4.0 * np.pi)
    normal = -0.5 * anp.log(2.0 * np.pi * theta)
    if family != "gamma":
        return normal
    if float(getval(theta)) >= 0.04:
        k = 1.0 / theta
        return k * anp.log(k) - k - _ad_gammaln(k)
    # Stirling's series of log Gamma(1 / theta), whose leading terms
    # cancel those of the density
    t2 = theta * theta
    return normal - theta * (
        1.0 / 12 - t2 * (1.0 / 360 - t2 * (1.0 / 1260 - t2 / 1680))
    )


def _shape(v: npt.NDArray, family: str) -> tuple[npt.NDArray, npt.NDArray]:
    """``(a, b)`` with ``a(v) - b(v) / theta`` the log-density of ``v =
    log u`` less :func:`_log_constant`, free of cancellation near ``v =
    0``, where a small ``theta`` puts all of it."""
    zero = np.zeros_like(v)
    if family == "gamma":
        return zero, _expm1_minus(v)
    if family == "lognormal":
        return zero, 0.5 * v**2
    if family == "positive_stable":
        # Of index 1/2: Levy's, u^(-3/2) exp(-1 / (4 u)) / (2 sqrt(pi))
        return -0.5 * v - 0.25 * np.exp(np.minimum(-v, _EXP_CAP)), zero
    return -0.5 * v, 2.0 * np.sinh(np.clip(0.5 * v, -350, 350)) ** 2


class _Integrand:
    """The log-integrand ``g(v)`` of each group (without its constant) at
    given values of the parameters, and its first two derivatives. It is
    concave: each factor ``1 - e^{-d e^v}`` is a distribution function
    with a log-concave density, and the three densities are log-concave in
    ``v``."""

    def __init__(
        self,
        D: npt.NDArray,
        H: npt.NDArray,
        d: npt.NDArray,
        w: npt.NDArray,
        starts: npt.NDArray,
        theta: float,
        family: str,
    ) -> None:
        self.D, self.H, self.d, self.w = D, H, d, w
        self.starts = starts
        self.rows = _spread(starts, d.size)
        self.many = np.add.reduceat(w, starts)
        self.theta, self.family = theta, family

    def value(self, v: npt.NDArray) -> npt.NDArray:
        u = np.exp(np.minimum(v, _EXP_CAP))
        a, b = _shape(v, self.family)
        inside = self.w * np.log(-np.expm1(-self.d * u[self.rows]))
        return (
            self.D * v
            - self.H * u
            + np.add.reduceat(inside, self.starts)
            + a
            - b / self.theta
        )

    def slopes(self, v: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        u = np.exp(np.minimum(v, _EXP_CAP))
        y = self.d * u[self.rows]
        # y / (e^y - 1), and its derivative in v
        ratio = np.where(y > 0, y / np.expm1(np.where(y > 0, y, 1.0)), 1.0)
        ratio = np.where(y > _EXP_CAP, 0.0, ratio)
        change = ratio * (1.0 - y - ratio)
        change = np.where(y > _EXP_CAP, 0.0, change)
        first = self.D - self.H * u
        first = first + np.add.reduceat(self.w * ratio, self.starts)
        second = -self.H * u + np.add.reduceat(self.w * change, self.starts)
        if self.family == "gamma":
            first = first - np.expm1(np.minimum(v, _EXP_CAP)) / self.theta
            second = second - u / self.theta
        elif self.family == "lognormal":
            first = first - v / self.theta
            second = second - 1.0 / self.theta
        elif self.family == "positive_stable":
            pull = 0.25 * np.exp(np.minimum(-v, _EXP_CAP))
            first, second = first - 0.5 + pull, second - pull
        else:
            capped = np.clip(v, -_EXP_CAP, _EXP_CAP)
            first = first - 0.5 - np.sinh(capped) / self.theta
            second = second - np.cosh(capped) / self.theta
        return first, second

    def mode(self) -> tuple[npt.NDArray, npt.NDArray]:
        """The mode of each ``g`` and the scale ``1 / sqrt(-g'')`` there,
        by Newton's method held in a bracket; ``nan`` where there is none
        (a trial step of a search at which a term overflows). It only
        places the nodes, so a hundredth of the scale will do."""
        # The root of the slope with every ``y / (e^y - 1)`` taken as ``1
        # - y / 2`` and the frailty as the gamma
        k = 1.0 / self.theta
        pull = self.H + k
        pull = pull + 0.5 * np.add.reduceat(self.w * self.d, self.starts)
        v = np.log((self.D + self.many + k) / pull)
        first, second = self.slopes(v)
        reach = np.minimum(1.0 / np.sqrt(-second), 1.0)
        lo, hi = np.full_like(v, np.nan), np.full_like(v, np.nan)
        for _ in range(60):
            up = first > 0
            lo, hi = np.where(up, v, lo), np.where(up, hi, v)
            step = -first / second
            # (no wider than an edge of the integrand)
            scale = np.minimum(1.0 / np.sqrt(-second), 1.0)
            # Out by twice the last reach until the mode is bracketed
            out = np.isnan(lo) | np.isnan(hi)
            reach = np.where(out, 2.0 * reach, reach)
            step = np.where(out, np.clip(step, -reach, reach), step)
            new = v + step
            held = out | ((new > lo) & (new < hi))
            new = np.where(held, new, 0.5 * (lo + hi))
            near = np.abs(new - v) <= 1e-2 * scale
            v = new
            if np.all(near | ~np.isfinite(new)):
                break
            first, second = self.slopes(v)
        scale = 1.0 / np.sqrt(-self.slopes(v)[1])
        bad = ~(np.isfinite(v) & np.isfinite(scale) & (scale > 0))
        return np.where(bad, np.nan, v), np.where(bad, np.nan, scale)

    def nodes(self) -> tuple[npt.NDArray, npt.NDArray]:
        """The rule of each group: its nodes ``v`` and the logs of its
        weights, ``K x N``, the same number of nodes for every group.

        A trapezoid rule on an analytic integrand that has died away at
        both ends converges geometrically. Its step resolves the peak
        (``_PEAK_STEP`` of its scale) and the edges at which ``e^{-H u}``
        and each ``1 - e^{-d u}`` turn, which are about 1 wide in ``v``
        (``_EDGE_STEP``). Towards ``u = 0`` the gamma frailty's integrand
        falls only as a power of ``u``: below every edge, where nothing
        else is left, the substitution ``v = t - e^{p - t}`` makes that
        tail as short as the other."""
        mode, scale = self.mode()
        top = self.value(mode)
        if self.family == "gamma":
            widest = np.maximum.reduceat(self.d, self.starts)
            widest = np.maximum(widest, self.H + 1.0 / self.theta)
            bend = np.minimum(mode, -np.log(widest)) - 4.0
        else:
            bend = np.full_like(mode, -np.inf)
        ends = []
        for side in (-1.0, 1.0):
            t = 6.0 * scale
            for _ in range(60):
                at = mode + side * t
                short = top - self.value(at - np.exp(bend - at)) < _DROP
                if not short.any():
                    break
                t = np.where(
                    short, t + np.minimum(2.0 * scale + 0.1 * t, 4), t
                )
            ends.append(t)
        edge = _EDGE_STEP / (1.0 + _EDGE_SHARPENS * np.log(self.many))
        step = np.minimum(edge, _PEAK_STEP * scale)
        # (a group whose terms overflow has no rule: its nodes are nan)
        needed = (ends[0] + ends[1]) / step
        needed = needed[np.isfinite(needed)]
        n = int(min(np.ceil(needed.max(initial=1.0)), _MOST_NODES)) + 1
        t = np.linspace(mode - ends[0], mode + ends[1], n, axis=1)
        step = (ends[0] + ends[1]) / (n - 1)
        stretch = np.exp(bend[:, None] - t)
        return t - stretch, np.log(step)[:, None] + np.log1p(stretch)


def interval_log_integral(
    D: npt.ArrayLike,
    H: Any,
    d: Any,
    w: npt.ArrayLike,
    starts: npt.ArrayLike,
    theta: Any,
    family: str,
) -> Any:
    """
    Each group's log-integral over its frailty, for groups that all have
    left- or interval-censored rows (see the module).

    Parameters
    ----------
    D, H : array_like
        Each group's number of events and summed cumulative hazard (of the
        exact and right-censored rows, and of the lower ends of its
        intervals), ``K`` of each.
    d, w : array_like
        The cumulative hazard within each interval and its count, ``J`` of
        each, the rows of a group next to each other.
    starts : array_like
        The first row of each group in ``d``.
    theta : float
        The frailty's parameter. At 0, and where it is too small to change
        a value by more than rounding, the value is that of the model
        without frailty, ``-H + sum(w log(1 - exp(-d)))``.
    family : {'gamma', 'lognormal', 'inverse_gaussian'}
        The frailty's distribution. The positive stable's is taken at
        ``theta = 0.5`` only, where it has a density in closed form: the
        limit of the inverse Gaussian model as its ``theta`` grows, which
        its likelihood-ratio bounds use.

    Returns
    -------
    numpy.ndarray
        The ``K`` log-integrals, ``nan`` for a group whose hazards overflow
        (a trial point of a search). ``H``, ``d`` and ``theta`` may be traced
        by autograd: the nodes are held fixed, as a rule that has converged
        is as good wherever its nodes are.

    Examples
    --------
    A group of one unit that failed within an interval, whose integral is
    the difference of two Laplace transforms:

    >>> import numpy as np
    >>> from surpyval.univariate.regression.frailty._interval_integral import (
    ...     interval_log_integral,
    ... )
    >>> got = interval_log_integral([0], [0.5], [1.0], [1], [0], 0.5, "gamma")
    >>> exact = np.log((1 + 0.5 * 0.5) ** -2 - (1 + 0.5 * 1.5) ** -2)
    >>> bool(abs(got[0] - exact) < 1e-13)
    True
    """
    D = np.asarray(D, dtype=float)
    w = np.asarray(w, dtype=float)
    starts = np.asarray(starts, dtype=int)
    H, d = (a if isbox(a) else np.asarray(a, dtype=float) for a in (H, d))
    Hv = np.asarray(getval(H), dtype=float)
    dv = np.asarray(getval(d), dtype=float)
    tv = float(getval(theta))
    if family == "positive_stable" and tv != 0.5:
        raise ValueError(
            "The positive stable frailty's integral over left- or "
            "interval-censored rows is only available at theta = 0.5, "
            f"where its density has a closed form; got {tv}."
        )
    most = D + np.add.reduceat(w, starts)
    big = float(max(1.0, np.max(Hv), np.max(most)))
    if tv <= 0 or big < np.sqrt(_EPS / tv):
        with np.errstate(all="ignore"):
            inside = w * anp.log(-anp.expm1(-1.0 * d))
        return -1.0 * H + _sum_by_group(inside, starts)
    with np.errstate(all="ignore"):
        rule = _Integrand(D, Hv, dv, w, starts, tv, family)
        v, log_weight = rule.nodes()
        u = np.exp(np.minimum(v, _EXP_CAP))
        a, b = _shape(v, family)
        fixed = D[:, None] * v + a + log_weight
        inside = w[:, None] * anp.log(
            -anp.expm1(-anp.expand_dims(d, 1) * u[rule.rows])
        )
        g = (
            fixed
            - anp.expand_dims(H, 1) * u
            + _sum_by_group(inside, starts)
            - b / theta
        )
        return _log_constant(theta, family) + _ad_logsumexp(g, axis=1)
