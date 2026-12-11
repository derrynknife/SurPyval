"""Empirical-likelihood (likelihood-ratio) pointwise bounds of the
non-parametric estimates: ``cb(..., method='lr')``.

Each bound is the set of values ``v`` of the function at ``t`` whose
likelihood ratio statistic ``-2 log R(v)`` is at most a critical value:

- Kaplan-Meier: the empirical likelihood of the hazard jumps ``h_j`` at
  the event times, ``prod h_j^d_j (1 - h_j)^(r_j - d_j)``, maximised
  subject to ``prod_{t_j <= t} (1 - h_j) = s`` (Thomas and Grunkemeier
  1975; Owen 2001, Section 6.2). The Lagrange solution is
  ``h_j = d_j / (r_j + lam)``, one multiplier ``lam`` for every ``s``, and
  ``-2 log R = 2 sum [r_j log(1 + lam / r_j) - (r_j - d_j) log(1 + lam /
  (r_j - d_j))]``; the critical value is chi-squared on one degree of
  freedom.
- Nelson-Aalen: the Poisson empirical likelihood of the cumulative hazard,
  ``prod h_j^d_j exp(-r_j h_j)``, subject to ``sum_{t_j <= t} h_j = H``
  (Pan and Zhou 2002), solved by ``h_j = d_j / (r_j + lam)``, with ``-2 log
  R = 2 sum d_j [log(1 + lam / r_j) - lam / (r_j + lam)]`` (emplik's
  ``emplikH1.test``), against chi-squared on one degree of freedom.
- Fleming-Harrington: the same, on its tie ladder: ``d`` deaths tied at a
  time with ``r`` at risk are the steps ``(r, 1), (r - 1, 1), ...`` (a
  fractional remainder of ``d`` the last step), so the unconstrained
  estimate is the Fleming-Harrington one.
- Turnbull, for current-status data: the binomial likelihood of the
  distribution at the inspection times, maximised by isotonic regression
  with and without the constraint ``F(t) = theta`` (Banerjee and Wellner
  2001, Theorem 2.1 and its following paragraph), against the quantiles of
  their limit ``D`` (Table 2), not chi-squared.

Every root is found by Brent's method to the precision of the float (no
tolerance on the statistic). The variable searched is the multiplier
shifted to its pole, so that a value close to the pole keeps its digits.

References
----------
Thomas, D. R. and Grunkemeier, G. L. (1975), "Confidence interval
estimation of survival probabilities for censored data", *Journal of the
American Statistical Association*, 70(352), 865-871.

Owen, A. B. (2001), *Empirical Likelihood*, Chapman & Hall/CRC,
Section 6.2.

Pan, X.-R. and Zhou, M. (2002), "Empirical likelihood ratio in terms of
cumulative hazard function for censored data", *Journal of Multivariate
Analysis*, 80(1), 166-188.

Banerjee, M. and Wellner, J. A. (2001), "Likelihood ratio tests for
monotone functions", *The Annals of Statistics*, 29(6), 1699-1731.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

#: Estimated quantiles of Banerjee and Wellner's limit ``D`` of the
#: current-status likelihood ratio statistic: their Table 2, "Method 2"
#: (3 x 10^4 discretised two-sided Brownian motions plus ``t^2`` on a grid
#: of step 1/10^4 over [-2, 2]), the column they favour. By the
#: probability ``p`` with ``P(D <= x_p) = p``. Their Monte Carlo standard
#: errors, in the same table, are 0.0016 to 0.055.
D_QUANTILES = {
    0.25: 0.06402,
    0.50: 0.28506,
    0.75: 0.80694,
    0.80: 0.98729,
    0.85: 1.22756,
    0.90: 1.60246,
    0.95: 2.26916,
    0.99: 3.83630,
}


def _log1pmx(u: npt.NDArray) -> npt.NDArray:
    """``log(1 + u) - u`` for ``|u| <= 1/4``, without the cancellation of
    the difference: with ``z = u / (2 + u)``, ``log(1 + u) = 2 atanh z``,
    so it is ``2 (z^3/3 + z^5/5 + ...) - u^2 / (2 + u)`` (``z^2 < 0.021``,
    so 30 terms are past the float's precision)."""
    z = u / (2.0 + u)
    z2 = z * z
    term = z * z2
    total = np.zeros_like(u)
    for k in range(3, 63, 2):
        total = total + term / k
        term = term * z2
    return 2.0 * total - u * u / (2.0 + u)


def _km_terms(
    r: npt.NDArray, d: npt.NDArray, a: npt.NDArray, lam: float
) -> npt.NDArray:
    """Each event time's ``r log(a / r) - (r - d) log((a - d) / (r - d))``,
    ``a = r + lam`` (0 log for ``r = d``). Near ``lam = 0`` the two logs
    agree to first order, ``lam`` each, and are taken as ``x (log(1 + u)
    - u)`` by ``_log1pmx`` so that the difference keeps its digits; away
    from it, from ``a`` itself (which keeps its digits near a pole, where
    the caller computed it from the distance to it)."""
    alive = r - d
    some = alive > 0
    v = lam / np.where(some, alive, 1.0)
    small = some & (np.abs(v) <= 0.25)
    with np.errstate(divide="ignore", invalid="ignore"):
        tail = np.where(
            some, alive * np.log((a - d) / np.where(some, alive, 1.0)), 0.0
        )
        direct = r * np.log(a / r) - tail
    u = np.where(small, lam / r, 0.0)
    series = r * _log1pmx(u) - alive * _log1pmx(np.where(small, v, 0.0))
    return np.where(small, series, direct)


def _poisson_terms(
    r: npt.NDArray, d: npt.NDArray, a: npt.NDArray, lam: float
) -> npt.NDArray:
    """Each event time's ``d [log(a / r) - lam / a]``, ``a = r + lam``: by
    ``_log1pmx`` near ``lam = 0``, as ``d [log(1 + u) - u + u^2 / (1 +
    u)]``, ``u = lam / r``, and from ``a`` itself away from it."""
    u = lam / r
    small = np.abs(u) <= 0.25
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = np.log(a / r) - lam / a
    us = np.where(small, u, 0.0)
    series = _log1pmx(us) + us * us / (1.0 + us)
    return d * np.where(small, series, direct)


def _root(g: Callable[[float], float], lo: float, hi: float) -> float:
    """The root of ``g`` in ``(lo, hi)``, where ``g`` changes sign, to the
    float's precision. The iterations are not capped short of that: a
    bracket can span hundreds of orders of magnitude (a tiny ``alpha_ci``
    puts the multiplier near the largest float), which Brent's method may
    halve all the way down (a float has 2098 binary orders)."""
    return float(
        brentq(
            g,
            lo,
            hi,
            xtol=1e-300,
            rtol=4 * np.finfo(float).eps,
            maxiter=4200,
        )
    )


def _toward_pole(g: Callable[[float], float], width: float) -> float:
    """A ``w`` in ``(0, width)`` with ``g(w) > 0``, ``g`` growing without
    bound as ``w`` falls to 0: halve ``width`` until it is."""
    w = width / 2.0
    while not g(w) > 0:
        w /= 2.0
        if w == 0.0:
            raise FloatingPointError("no sign change above the pole")
    return w


def _outward(g: Callable[[float], float], start: float) -> float:
    """A ``lam > 0`` with ``g(lam) > 0``, ``g`` growing without bound:
    double ``start`` until it is. Infinity where no float is (an
    ``alpha_ci`` so small that the bound is at its limit, ``lam`` infinite,
    to the float's precision)."""
    lam = start
    while not g(lam) > 0:
        lam *= 2.0
        if not np.isfinite(lam):
            return np.inf
    return lam


def _which(size: int, steps: npt.ArrayLike | None) -> npt.NDArray:
    """The steps to compute: ``steps``, or all of them."""
    if steps is None:
        return np.arange(size)
    return np.unique(np.asarray(steps, dtype=int))


def _unset(
    size: int, steps: npt.ArrayLike | None, start: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The arrays of bounds before they are computed: ``start`` (the value
    before the first event) at the steps asked for, NaN elsewhere."""
    out = np.full(size, start if steps is None else np.nan)
    if steps is not None:
        out[_which(size, steps)] = start
    return out, out.copy()


def _events_to(r: npt.NDArray, d: npt.NDArray, i: int) -> tuple:
    """The steps with events up to and including step ``i``."""
    keep = d[: i + 1] > 0
    return r[: i + 1][keep], d[: i + 1][keep]


def km_bounds(
    r: npt.ArrayLike,
    d: npt.ArrayLike,
    q: float,
    steps: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Thomas and Grunkemeier's interval of the survival function at each
    step: ``(lower, upper)``, the values ``s`` whose ``-2 log R(s)`` is at
    most ``q``.

    Before the first event both are 1. Where the estimate is 0 (all at
    risk fail at some step) the lower bound is 0, the end of the values
    the hazard jumps can give. With ``steps``, only those steps are
    computed (the others are NaN).

    Examples
    --------
    Six units, no censoring: at the third failure the interval is the
    binomial likelihood ratio interval of 3 survivors out of 6.

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._empirical_likelihood import (
    ...     km_bounds,
    ... )
    >>> lower, upper = km_bounds(
    ...     np.array([6, 5, 4, 3, 2, 1]), np.ones(6), 3.841458820694124
    ... )
    >>> lower.round(4)
    array([0.4464, 0.2808, 0.1562, 0.0648, 0.0103, 0.    ])
    >>> upper.round(4)
    array([0.9897, 0.9352, 0.8438, 0.7192, 0.5536, 0.2739])
    """
    r = np.asarray(r, dtype=float)
    d = np.asarray(d, dtype=float)
    lower, upper = _unset(r.size, steps, 1.0)
    for i in _which(r.size, steps):
        rs, ds = _events_to(r, d, i)
        if rs.size == 0:
            continue

        def llr(a: npt.NDArray, lam: float) -> float:
            # -2 log R, a = r + lam.
            return float(2.0 * np.sum(_km_terms(rs, ds, a, lam)))

        def surv(a: npt.NDArray) -> float:
            return float(np.prod((a - ds) / a))

        # Upper: lam > 0.
        def g_up(lam: float) -> float:
            return llr(rs + lam, lam) - q

        hi = _outward(g_up, float(np.max(rs)))
        upper[i] = 1.0 if hi == np.inf else surv(rs + _root(g_up, 0.0, hi))
        # Lower: lam from its pole, max(d - r) <= 0, to 0; searched in
        # w = lam - pole, with r + lam = (r + pole) + w.
        pole = float(np.max(ds - rs))
        if pole == 0.0:
            lower[i] = 0.0
            continue
        base = rs + pole

        def g_low(w: float) -> float:
            return llr(base + w, pole + w) - q

        w = _root(g_low, _toward_pole(g_low, -pole), -pole)
        lower[i] = surv(base + w)
    return lower, upper


def _fh_ladder_steps(
    r: npt.NDArray, d: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Fleming-Harrington's tie ladder as steps of their own: ``d`` tied
    deaths with ``r`` at risk are ``(r, 1), (r - 1, 1), ...`` and a last
    ``(r - full, d - full)`` for a fractional remainder. Returns the
    pseudo-steps' ``r``, ``d`` and the index of the time each belongs
    to."""
    rs, ds, at = [], [], []
    for i, (r_i, d_i) in enumerate(zip(r, d)):
        if not d_i > 0:
            continue
        full = int(np.ceil(d_i)) - 1
        for k in range(full):
            rs.append(r_i - k)
            ds.append(1.0)
            at.append(i)
        rs.append(r_i - full)
        ds.append(d_i - full)
        at.append(i)
    return np.array(rs, float), np.array(ds, float), np.array(at, int)


def cumulative_hazard_bounds(
    r: npt.ArrayLike,
    d: npt.ArrayLike,
    q: float,
    ladder: bool = False,
    steps: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Pan and Zhou's interval of the cumulative hazard at each step:
    ``(lower, upper)``, the values ``H`` whose Poisson ``-2 log R(H)`` is at
    most ``q``. With ``ladder``, on Fleming-Harrington's tie ladder.

    Before the first event both are 0. With ``steps``, only those steps
    are computed (the others are NaN).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._empirical_likelihood import (
    ...     cumulative_hazard_bounds,
    ... )
    >>> lower, upper = cumulative_hazard_bounds(
    ...     np.array([5, 4, 3]), np.array([1, 1, 1]), 3.841458820694124
    ... )
    >>> lower.round(4)
    array([0.0114, 0.0744, 0.1916])
    >>> upper.round(4)
    array([0.8806, 1.4066, 2.0999])
    """
    r = np.asarray(r, dtype=float)
    d = np.asarray(d, dtype=float)
    if ladder:
        r_all, d_all, at = _fh_ladder_steps(r, d)
    else:
        keep = d > 0
        r_all, d_all, at = r[keep], d[keep], np.flatnonzero(keep)
    lower, upper = _unset(r.size, steps, 0.0)
    for i in _which(r.size, steps):
        mine = at <= i
        rs, ds = r_all[mine], d_all[mine]
        if rs.size == 0:
            continue

        def llr(a: npt.NDArray, lam: float) -> float:
            # -2 log R, a = r + lam.
            return float(2.0 * np.sum(_poisson_terms(rs, ds, a, lam)))

        def hazard(a: npt.NDArray) -> float:
            return float(np.sum(ds / a))

        # Lower H: lam > 0.
        def g_low(lam: float) -> float:
            return llr(rs + lam, lam) - q

        hi = _outward(g_low, float(np.max(rs)))
        lower[i] = 0.0 if hi == np.inf else hazard(rs + _root(g_low, 0.0, hi))
        # Upper H: lam from its pole, -min(r), to 0; searched in
        # w = lam - pole.
        pole = -float(np.min(rs))
        base = rs + pole

        def g_up(w: float) -> float:
            return llr(base + w, pole + w) - q

        w = _root(g_up, _toward_pole(g_up, -pole), -pole)
        upper[i] = hazard(base + w)
    return lower, upper


def _pava(k: npt.NDArray, m: npt.NDArray) -> npt.NDArray:
    """The isotonic (non-decreasing) regression of ``k / m`` with weights
    ``m``: the maximiser of the binomial likelihood ``sum k log w + (m - k)
    log(1 - w)`` over ``w_1 <= w_2 <= ...`` (Groeneboom and Wellner 1992,
    p. 41), by pooling adjacent violators."""
    level: list[float] = []
    weight: list[float] = []
    count: list[int] = []
    for k_i, m_i in zip(k, m):
        level.append(k_i)
        weight.append(m_i)
        count.append(1)
        while len(level) > 1 and (
            level[-2] / weight[-2] > level[-1] / weight[-1]
        ):
            k_last, m_last, c_last = level.pop(), weight.pop(), count.pop()
            level[-1] += k_last
            weight[-1] += m_last
            count[-1] += c_last
    return np.repeat(np.array(level) / np.array(weight), count)


def _binomial_loglik(k: npt.NDArray, m: npt.NDArray, w: npt.NDArray) -> float:
    """``sum k log w + (m - k) log(1 - w)``, with ``0 log 0 = 0``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(k > 0, k * np.log(w), 0.0)
        b = np.where(m - k > 0, (m - k) * np.log1p(-w), 0.0)
    return float(np.sum(a) + np.sum(b))


def d_quantile(level: float) -> float:
    """Banerjee and Wellner's tabled quantile of ``D`` at ``level``; a
    ``ValueError`` for a level they did not table."""
    for p, value in D_QUANTILES.items():
        if np.isclose(level, p, rtol=0.0, atol=1e-12):
            return value
    raise ValueError(
        "The likelihood-ratio bound of a current-status Turnbull estimate "
        "uses the quantiles of Banerjee and Wellner's limit D, which they "
        f"tabled at the levels {sorted(D_QUANTILES)} only; got the level "
        f"{level:g} (1 - alpha_ci two-sided, 1 - 2 alpha_ci one-sided). Use "
        "an alpha_ci that gives one of those, or method='wald' or "
        "method='bootstrap' for another level."
    )


def current_status_bounds(
    t: npt.ArrayLike,
    delta: npt.ArrayLike,
    n: npt.ArrayLike,
    at: npt.ArrayLike,
    q: float,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Banerjee and Wellner's interval of the distribution function ``F``
    at each of the times ``at``, from current-status data: inspection
    times ``t``, ``delta`` 1 where the unit had failed by then, counts
    ``n``. Returns ``(lower, upper)`` of ``F``, the values ``theta`` whose
    ``2 log lambda_n(theta)`` is at most ``q``.

    The constrained estimate is the isotonic regression of the
    inspections at or before the time, cut above at ``theta``, and of
    those after it, cut below at ``theta`` (their Section 2.2).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._empirical_likelihood import (
    ...     current_status_bounds,
    ... )
    >>> lower, upper = current_status_bounds(
    ...     [1, 2, 3, 4, 5, 6], [1, 0, 1, 0, 1, 1], np.ones(6), [3.0], 2.26916
    ... )
    >>> lower.round(4), upper.round(4)
    (array([0.171]), array([0.9118]))
    """
    t = np.asarray(t, dtype=float)
    delta = np.asarray(delta, dtype=float)
    n = np.asarray(n, dtype=float)
    times, inverse = np.unique(t, return_inverse=True)
    k = np.bincount(inverse, weights=n * delta, minlength=times.size)
    m = np.bincount(inverse, weights=n, minlength=times.size)
    fit = _pava(k, m)
    full = _binomial_loglik(k, m, fit)
    at = np.atleast_1d(np.asarray(at, dtype=float))
    lower = np.empty(at.size)
    upper = np.empty(at.size)
    for j, t0 in enumerate(at):
        left = times <= t0
        kl, ml, kr, mr = k[left], m[left], k[~left], m[~left]
        fl = _pava(kl, ml) if kl.size else np.empty(0)
        # The right block: the isotonic regression of 1 - F, reversed.
        fr = (
            1.0 - _pava((mr - kr)[::-1], mr[::-1])[::-1]
            if kr.size
            else np.empty(0)
        )

        def lrs(theta: float) -> float:
            return 2.0 * (
                full
                - _binomial_loglik(kl, ml, np.minimum(fl, theta))
                - _binomial_loglik(kr, mr, np.maximum(fr, theta))
            )

        # A value with 2 log lambda = 0: the unconstrained estimate at the
        # last inspection at or before t0 (0 before the first).
        inner = float(fit[left][-1]) if left.any() else 0.0

        def g(theta: float) -> float:
            return lrs(theta) - q

        if not g(0.0) > 0:
            lower[j] = 0.0
        else:
            w = _toward_pole(g, inner)
            lower[j] = _root(g, w, inner)
        if not g(1.0) > 0:
            upper[j] = 1.0
        else:

            def g_up(u: float) -> float:
                # in u = 1 - theta, so a value near 1 keeps its digits
                return lrs(1.0 - u) - q

            u = _toward_pole(g_up, 1.0 - inner)
            upper[j] = 1.0 - _root(g_up, u, 1.0 - inner)
    return lower, upper


# The empirical likelihood of a mean of the distribution, int g dF, from
# right-censored data (``mean_cb`` and ``rmst`` with ``method='lr'``).


def _mean_fit(
    g: npt.NDArray, d: npt.NDArray, c: npt.NDArray, lam: float, theta: float
) -> tuple[npt.NDArray, npt.NDArray] | None:
    """Zhou and Yang's (2015) recursion: the masses of the distribution
    that maximises the censored-data likelihood subject to ``sum w g =
    theta``, at the multiplier ``lam``. ``g``, ``d`` are each event
    time's value of the function and number of events (in time order),
    and ``c`` the number censored after it and before the next. Each event
    there has the mass ``1 / (n - lam (g - theta) - k)``, ``n`` the units
    and ``k`` the sum of ``1 / S`` over the censored before it, ``S`` the
    survival just after each one's time. Returns each time's ``(mass,
    survival after it)``, or None where ``lam`` is past the multipliers
    that give a distribution (a mass or a survival not positive)."""
    n = float(np.sum(d) + np.sum(c))
    mass = np.empty(g.size)
    surv = np.empty(g.size)
    s, k = 1.0, 0.0
    for j in range(g.size):
        den = n - lam * (g[j] - theta) - k
        if not den > 0:
            return None
        mass[j] = d[j] / den
        s -= mass[j]
        surv[j] = s
        if c[j] > 0:
            if not s > 0:
                return None
            k += c[j] / s
    return mass, surv


def _mean_loglik(
    d: npt.NDArray, c: npt.NDArray, mass: npt.NDArray, surv: npt.NDArray
) -> float:
    """``sum d log(mass / d) + sum c log S``: the log likelihood of the
    distribution, each event's own mass ``mass / d``."""
    cens = c > 0
    return float(
        np.sum(d * np.log(mass / d)) + np.sum(c[cens] * np.log(surv[cens]))
    )


def _mean_multiplier(
    g: npt.NDArray, d: npt.NDArray, c: npt.NDArray, theta: float
) -> float | None:
    """The multiplier of the constrained maximum: the ``lam`` other than 0
    at which :func:`_mean_fit`'s masses sum to 1. None where no ``lam``
    that gives a distribution does (``theta`` not attainable).

    The likelihood is concave in the masses and the constraints linear,
    so the maximum is the one point that meets the stationarity
    conditions, ``1 / w + k = gamma + lam g``, and both constraints.
    Multiplying by each ``w`` and summing gives ``sum d + sum_j c_j T_j /
    S_j = gamma + lam sum w g``, ``T_j`` the mass after the ``j``-th
    censored time and ``S_j`` one less the mass up to it; where the masses
    sum to 1, ``T_j = S_j``, so ``gamma = n - lam sum w g``. The recursion
    takes ``gamma = n - lam theta``, so that a ``lam`` whose masses sum to
    1 has ``sum w g = theta`` too. (Not conversely: ``sum w (g - theta)``
    can be 0 with the masses not summing to 1, so its root is not the
    equation solved.) At ``lam = 0`` the masses are the Kaplan-Meier's,
    which sum to 1 for every ``theta``; the root sought is on the side
    toward which ``theta`` moves the mean, where the survival after the
    last time, one less the masses, is above 0 until it."""
    fit0 = _mean_fit(g, d, c, 0.0, theta)
    assert fit0 is not None  # (the Kaplan-Meier)
    at0 = float(np.sum(fit0[0] * (g - theta)))
    if at0 == 0.0:
        return 0.0
    sign = -1.0 if at0 > 0 else 1.0

    def left(step: float) -> float:
        # less than 0 between 0 and the root; inf past the multipliers
        # that give a distribution
        fit = _mean_fit(g, d, c, sign * step, theta)
        return np.inf if fit is None else -float(fit[1][-1])

    scale = float(np.sum(d) + np.sum(c)) / float(np.max(np.abs(g - theta)))
    lo = scale / 1024.0
    while not left(lo) < 0:
        lo /= 2.0
        if lo == 0.0:
            return None
    hi = _outward(left, lo)
    if not np.isfinite(hi):
        return None
    if left(hi / 2.0) < 0:
        lo = max(lo, hi / 2.0)
    # (the doubling may have passed the end of the multipliers that give a
    # distribution as well as the root: bisect to a value that has one)
    while not np.isfinite(left(hi)):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            return None
        if left(mid) > 0:
            hi = mid
        else:
            lo = mid
    return sign * _root(left, lo, hi)


def mean_llr(
    g: npt.ArrayLike, d: npt.ArrayLike, c: npt.ArrayLike, theta: float
) -> float:
    """``-2 log R(theta)``, the censored-data empirical likelihood ratio of
    the mean ``int g dF = theta`` (Zhou, Theorem 1; emplik's
    ``el.cen.EM2`` and ``el.cen.kmc1d``): the likelihood ``prod dF(t)^d
    S(t)^c`` maximised over the distributions on the event times with
    that mean, over its maximum, the Kaplan-Meier. ``inf`` where no such
    distribution has the mean ``theta``.

    Examples
    --------
    With no censoring it is Owen's (1988) empirical likelihood of a mean:

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._empirical_likelihood import (
    ...     mean_llr,
    ... )
    >>> round(mean_llr([1.0, 2.0, 3.0, 4.0], np.ones(4), np.zeros(4), 2.5), 12)
    0.0
    """
    g = np.asarray(g, dtype=float)
    d = np.asarray(d, dtype=float)
    c = np.asarray(c, dtype=float)
    if not np.min(g) < theta < np.max(g):
        return 0.0 if np.min(g) == np.max(g) == theta else np.inf
    km = _mean_fit(g, d, c, 0.0, theta)
    lam = _mean_multiplier(g, d, c, theta)
    if km is None or lam is None:
        return np.inf
    fit = _mean_fit(g, d, c, lam, theta)
    if fit is None:
        return np.inf
    return max(0.0, 2.0 * (_mean_loglik(d, c, *km) - _mean_loglik(d, c, *fit)))


def mean_bounds(
    g: npt.ArrayLike, d: npt.ArrayLike, c: npt.ArrayLike, q: float
) -> tuple[float, float, list[str]]:
    """The interval of the mean ``int g dF``: the values ``theta`` whose
    :func:`mean_llr` is at most ``q``, ``(lower, upper, edges)``.

    The values a distribution on the event times can give are between the
    least and the greatest ``g`` there. Where the statistic stays below
    ``q`` up to such an end, to the float's precision, the bound is that
    end, and ``edges`` names it (``'lower'``, ``'upper'``), for the caller
    to warn.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._empirical_likelihood import (
    ...     mean_bounds,
    ... )

    The restricted mean to 6 of eight units, three censored (at 2, 5 and
    8; the last, past 6, is the mass at ``g = 6`` after the last event):

    >>> lower, upper, edges = mean_bounds(
    ...     [1.0, 3.0, 4.0, 6.0, 6.0, 6.0],
    ...     np.ones(6),
    ...     [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ...     3.841458820694124,
    ... )
    >>> round(lower, 4), round(upper, 4), edges
    (3.1948, 5.6134, [])
    """
    g = np.asarray(g, dtype=float)
    d = np.asarray(d, dtype=float)
    c = np.asarray(c, dtype=float)
    if np.min(g) == np.max(g):
        # (every distribution gives the one value: a tau at or before
        # the first event)
        return float(g[0]), float(g[0]), []
    km = _mean_fit(g, d, c, 0.0, 0.0)
    assert km is not None  # (the Kaplan-Meier always is one)
    estimate = float(np.sum(km[0] * g))
    edges: list[str] = []
    ends = []
    for side, end in (
        ("lower", float(np.min(g))),
        ("upper", float(np.max(g))),
    ):
        if end == estimate:
            ends.append(end)
            continue

        def excess(theta: float) -> float:
            return mean_llr(g, d, c, theta) - q

        # Out from the estimate to the end, halving the distance left,
        # until the statistic passes q; then the crossing, by Brent.
        inner, outer = estimate, end
        while True:
            step = inner + 0.5 * (outer - inner)
            if step in (inner, outer):
                ends.append(end)
                edges.append(side)
                break
            value = excess(step)
            if value > 0 and np.isfinite(value):
                ends.append(_root(excess, *sorted((inner, step))))
                break
            if value > 0:
                outer = step
            else:
                inner = step
    return ends[0], ends[1], edges
