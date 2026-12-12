"""
The cause-by-cause assembly shared by the competing-risks models.

A competing-risks model with one model per cause builds its all-cause
and per-cause quantities the same way whatever the per-cause models are
(distributions, or regressions evaluated at covariate rows):

- the cumulative incidence of a cause, as an integral over that cause's
  own probability scale (:func:`incidence_on_probability_scale`);
- the cumulative incidence from hazard increments on a time grid, the
  Aalen-Johansen (multi-state) step (:func:`aalen_johansen_steps`);
- random draws, the earliest of the causes' latent times
  (:func:`first_failures`);
- the covariance of the causes' estimates, block-diagonal where the
  likelihood factorises over causes (:func:`block_diagonal`);
- the information-criterion terms summed over causes
  (:func:`summed_ic_terms`);
- Wald bounds on the incidence (logit scale) and on the all-cause
  functions (log cumulative hazard), from a delta-method variance
  (:func:`wald_cif_bound`, :func:`wald_all_cause_bound`), whose gradient
  :func:`central_differences` takes where it has no closed form.

``ParametricCompetingRisks``, ``ParametricCompetingRisksRegression`` and
the cause-specific Cox model (``CompetingRisksProportionalHazards``) use
these, so each computation exists once.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.integrate import quad_vec
from scipy.special import ndtri

from surpyval.utils.linalg import bound_signs, warn_wald_undefined
from surpyval.utils.warnings import caller_stacklevel


def incidence_on_probability_scale(
    upper: npt.NDArray,
    quantile: Callable[[npt.NDArray], npt.ArrayLike],
    others: Sequence[Callable[[npt.NDArray], npt.ArrayLike]],
    ends: Sequence[float] | None = None,
    kinks: npt.ArrayLike | None = None,
) -> npt.NDArray:
    r"""
    The cumulative incidence of one cause at several points at once,

    .. math::
        \mathrm{CIF}_k = \int_0^{F_k} g(p)\, dp
        = \int_{-\infty}^{\log F_k} g(e^v)\, e^v\, dv,
        \qquad g(p) = \prod_{j \neq k} S_j\left(F_k^{-1}(p)\right),

    the integral of :math:`h_k S` over time after the substitution
    :math:`p = F_k(t)`: linear in :math:`p` above :math:`F_k / 64` and on
    :math:`v = \log p` below (so that every decade of :math:`p` there has
    its own share of the range), by one adaptive quadrature over every
    point (to a relative accuracy of about :math:`10^{-11}` of the
    largest). The integrand
    :math:`g` is in :math:`[0, 1]` and does not increase in :math:`p`.

    Parameters
    ----------
    upper : numpy array
        :math:`F_k` at each point (in ``(0, 1]``): the cause's own
        failure probability by the point's time.
    quantile : callable
        ``quantile(p)``: the cause's quantile at the probabilities ``p``,
        one per point (the cause's ``qf`` at each point's covariates for a
        regression).
    others : sequence of callables
        ``survival(t)`` of each other cause at the times ``t``, one per
        point.
    ends : sequence of float, optional
        Each other cause's survival at the far end of its support, used
        where the cause's quantile is infinite (a cure fraction). Default
        0 for every cause.

    kinks : array_like, optional
        Probabilities at which ``g`` can have a kink or a jump, one row
        per point (or one row for every point): :math:`F_k` at the finite
        ends of each cause's support, and at 0 for a cause with a mass
        there (an ``f0``). The range is split there, as QUADPACK's qagp
        splits at a known discontinuity. Values outside ``(0, upper)``
        and ``nan`` are ignored.
    Returns
    -------
    numpy array
        The cumulative incidence at each point.

    Examples
    --------
    Two exponential causes with rates 1 and 2: the first's incidence by
    ``t`` is ``(1 - exp(-3 t)) / 3``.

    >>> import numpy as np
    >>> from surpyval.univariate.competing_risks._assembly import (
    ...     incidence_on_probability_scale,
    ... )
    >>> t = np.array([0.5, 2.0])
    >>> cif = incidence_on_probability_scale(
    ...     -np.expm1(-t),
    ...     lambda p: -np.log1p(-p),
    ...     [lambda s: np.exp(-2 * s)],
    ... )
    >>> np.allclose(cif, -np.expm1(-3 * t) / 3, rtol=1e-12)
    True
    """
    upper = np.asarray(upper, dtype=float)
    s_end = [0.0] * len(others) if ends is None else list(ends)

    def survivals(p: npt.NDArray) -> npt.NDArray:
        """The integrand on the probability scale, prod_j S_j(F_k^-1(p)),
        at one probability per point."""
        # (under the errstate of the whole integral, below: one context,
        # not one per evaluation, #1695)
        s = np.asarray(quantile(p), dtype=float).ravel()
        val = np.ones_like(s)
        far = np.isposinf(s)
        for survival, end in zip(others, s_end):
            sj = np.asarray(survival(s), dtype=float).ravel()
            val = val * np.where(far, end, sj)
        # Below a model's support its survival formula can give NaN; it
        # is 1 there.
        return np.where(np.isfinite(val), val, 1.0)

    with np.errstate(all="ignore"):
        return _log_p_integral(survivals, upper, kinks)


def _log_p_integral(
    survivals: Callable[[npt.NDArray], npt.NDArray],
    upper: npt.NDArray,
    kinks: npt.ArrayLike | None,
) -> npt.NDArray:
    """The integral of ``survivals`` (g) over ``[0, upper]``, one per
    point: see :func:`incidence_on_probability_scale`."""
    # Where the other causes have ended, or nearly, before F_k(t), or
    # change sharply far below it, the incidence lies in a part of
    # [0, F_k(t)] that can be many decades of p below F_k(t), and a rule
    # sampling the range linearly in p can miss it, returning 0 or less
    # than the incidence at an earlier time (#1766). So the range keeps
    # the linear rule above F_k(t) / 64 and is taken on v = log p below,
    # where each decade has its own share of the range.
    #
    # Its top is F_k(t), brought down to the first probability at which g
    # is exactly 0 where it is 0 at F_k(t) (the part cut off is exactly
    # 0). Its bottom is 36 below log p_h, with g(p_h) >= G / 2, G = g(0+)
    # the supremum of g: the integral is then at least p_h G / 2, and the
    # part below, between e^v_lo g(e^v_lo) and e^v_lo G (g does not
    # increase), is taken as their mean, within e^v_lo G / 2
    # < 1.2e-16 p_h G of it: below 5e-16 relative.
    top = upper
    smallest = np.finfo(float).smallest_subnormal
    peak = survivals(np.full(top.shape, smallest))
    lo = np.log(_crossing(survivals, top, peak / 2)) - 36.0
    hi = np.log(top)
    # Pieces: [top / 64, top], linear in p, as the former single range
    # [0, top] linear in p gave it; below, pieces of log p at most 36
    # wide, each giving any part of it (at p < top / 64) more of its
    # range than the linear rule did (a width dv is dv / 36 of its
    # piece, against dv p / top of [0, top]). Each point's piece s is
    # mapped onto u in [s, s + 1], so that the splits are the same for
    # every point (Piessens et al. 1983, QUADPACK, the breakpoints of
    # qagp); a piece empty at every point is dropped.
    linear_from = hi - np.log(64.0)
    deep = int(np.ceil(np.max((linear_from - lo) / 36.0)))
    cuts = [linear_from - 36.0 * j for j in range(deep)]
    # and at the given kinks, the probabilities where g can kink or jump
    # (a breakpoint at a known discontinuity, QUADPACK's qagp): a rule
    # over a piece with a kink inside can stop on an error estimate far
    # below its error, where with the kink at a piece's end it cannot
    if kinks is not None:
        cuts += list(np.log(np.atleast_2d(np.asarray(kinks, dtype=float))).T)
    inner = np.stack(
        [
            np.where((c > lo) & (c < hi), c, hi) * np.ones_like(hi)
            for c in cuts
        ],
        axis=0,
    )
    knots = np.vstack([lo, np.sort(inner, axis=0), hi])
    keep = np.r_[True, np.any(np.diff(knots, axis=0) > 0, axis=1)]
    knots = knots[keep]
    linear = knots[:-1] >= linear_from
    ends = np.exp(knots)
    pieces = knots.shape[0] - 1

    def at(u: float) -> tuple[npt.NDArray, npt.NDArray]:
        """p at u, and dp/du."""
        s = min(int(u), pieces - 1)
        w = u - s
        on_log = np.exp(knots[s] + w * (knots[s + 1] - knots[s]))
        p = np.where(linear[s], ends[s] + w * (ends[s + 1] - ends[s]), on_log)
        dp = np.where(
            linear[s],
            ends[s + 1] - ends[s],
            on_log * (knots[s + 1] - knots[s]),
        )
        return p, dp

    def raw(u: float) -> npt.NDArray:
        p, dp = at(u)
        return survivals(p) * dp

    # Each point's integrand is divided by a rough value of its own
    # integral (Gauss-Legendre, 4 nodes a piece; at least the largest
    # g(p) p seen, which is no more than the integral, since
    # int_0^p g >= g(p) p), so that the integrator's one relative
    # tolerance, on the largest of them, is about that tolerance on each
    # point.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    rough = np.zeros_like(upper)
    least = np.zeros_like(upper)
    for s in range(pieces):
        for node, weight in zip(nodes, weights):
            p, dp = at(s + (node + 1.0) / 2)
            g = survivals(p)
            rough += weight / 2 * g * dp
            least = np.maximum(least, g * p)
    scale = np.maximum(rough, least)
    scale = np.where(scale > 0, scale, 1.0)

    def scaled(u: float) -> npt.NDArray:
        # A value below eps^2 (5e-32) of its point's own integral is
        # taken as 0: it is under the rounding of that integral's
        # rounding, even summed over every piece. scipy's error estimate
        # takes the largest error over the points (rounding, about eps,
        # at a point whose integrand is constant there, as a discrete
        # cause's is) over the largest spread of values (at another
        # point, which can be 1e-300 there), to the power 1.5, and
        # overflows; with the values kept above eps^2 the ratio is
        # bounded.
        v = raw(u) / scale
        return np.where(np.abs(v) < np.finfo(float).eps ** 2, 0.0, v)

    # Each piece has its own error target, the same relative tolerance
    # on its own value, so that one piece does not spend the budget
    # another needs (the integrator refines the piece with the largest
    # error estimate against one tolerance for its whole range).
    value = np.zeros_like(upper)
    for piece in range(pieces):
        part, _ = quad_vec(
            scaled,
            float(piece),
            float(piece + 1),
            # (no absolute floor above the smallest normal double: the
            # incidence can be 1e-50 and is wanted to its relative
            # accuracy; the floor ends the integral where g is 0 on the
            # whole piece)
            epsabs=np.finfo(float).tiny,
            epsrel=1e-11,
            norm="max",
            limit=2000,
        )
        value = value + np.asarray(part, dtype=float)
    floor = np.exp(lo)
    below = floor * (peak + survivals(floor)) / 2
    return scale * value + below


def _crossing(
    survivals: Callable[[npt.NDArray], npt.NDArray],
    top: npt.NDArray,
    level: npt.NDArray,
) -> npt.NDArray:
    """``top`` where ``survivals`` (non-increasing) is at least ``level``
    (one per point) there; elsewhere a probability ``p`` in ``(0, top)`` with
    ``survivals(p) >= level`` and ``survivals(p (1 + 1e-6)) < level`` (or
    the smallest positive double, where it is below ``level`` even
    there). Bisection on ``log p``: it only sets where the range starts,
    so to 1e-6 is ample."""
    below = survivals(top) < level
    if not below.any():
        return top

    def under(log_p: npt.NDArray) -> npt.NDArray:
        # (every point evaluated, each at its own probability)
        p = top.copy()
        p[below] = np.exp(log_p)
        return survivals(p)[below] < level[below]

    hi = np.log(top[below])
    lo = np.full(hi.shape, np.log(np.finfo(float).smallest_subnormal))
    # Invariant: g(exp(lo)) >= level > g(exp(hi)), or lo the floor.
    lo_under = under(lo)
    while np.any((hi - lo > 1e-6) & ~lo_under):
        mid = (hi + lo) / 2
        at_mid = under(mid)
        hi = np.where(at_mid & ~lo_under, mid, hi)
        lo = np.where(at_mid | lo_under, lo, mid)
    out = top.copy()
    out[below] = np.exp(lo)
    return out


def _last_mass(
    survivals: Callable[[npt.NDArray], npt.NDArray], upper: npt.NDArray
) -> npt.NDArray:
    """``upper``, where ``survivals`` (non-increasing in its argument) is
    positive there; elsewhere a probability ``p`` in ``(0, upper]`` with
    ``survivals(p) == 0`` and ``survivals(p (1 - 1e-12)) > 0`` (or ``p``
    the smallest positive double), so that ``survivals`` is exactly 0 on
    ``[p, upper]``. Bisection on ``log p``: about fifty evaluations, and
    none where the integrand is positive at ``upper``."""
    zero = survivals(upper) == 0
    if not zero.any():
        return upper

    def dead(log_p: npt.NDArray) -> npt.NDArray:
        # (every point evaluated, each at its own probability: the
        # quantile can be a different function at each point, a
        # regression's at its covariates)
        p = upper.copy()
        p[zero] = np.exp(log_p)
        return survivals(p)[zero] == 0

    hi = np.log(upper[zero])
    lo = np.full(hi.shape, np.log(np.finfo(float).smallest_subnormal))
    # An invariant: the integrand is 0 at exp(hi). Where it is 0 at the
    # smallest positive probability too, that probability is the limit.
    hi = np.where(dead(lo), lo, hi)
    # To 1e-12 relative, about fifty halvings: the first probability
    # with a zero integrand is then the end of the range, and a kink
    # there (the end of a bounded support) costs the integrator no
    # accuracy, where a cut within a factor of 2 left it inside.
    while np.any(hi - lo > 1e-12):
        mid = (hi + lo) / 2
        at_mid = dead(mid)
        hi = np.where(at_mid, mid, hi)
        lo = np.where(at_mid, lo, mid)
    out = upper.copy()
    out[zero] = np.exp(hi)
    return out


def aalen_johansen_steps(increments: npt.ArrayLike) -> npt.NDArray:
    r"""
    Each cause's step in cumulative incidence over consecutive intervals
    of time, from the causes' cumulative-hazard increments over them: the
    Aalen-Johansen estimate of the competing-risks multi-state model
    (one "event-free" state, one absorbing state per cause), with each
    step's transition probabilities the matrix exponential of the step's
    hazards, as R's ``survfit`` takes them for a multi-state ``coxph``.

    Over a step the causes' hazards add :math:`dH_k` each and :math:`dH`
    in all. A unit event-free before it, with probability
    :math:`S(t-) = \exp\{-H(t-)\}`, fails from cause :math:`k` over it
    with probability :math:`S(t-)\,(dH_k / dH)\,(1 - e^{-dH})`. The
    steps of the causes sum to the step in :math:`1 - \exp(-H)`, and a
    step stays a probability however large the increment. Exact where
    the causes' hazards are proportional to each other within each step
    (piecewise-constant hazards, or the jumps of a step estimate); on a
    fine grid of a smooth model, a numerical route to its incidence.

    Parameters
    ----------
    increments : array_like
        ``(n_causes, n_steps)``: the increments of each cause's
        cumulative hazard over each step.

    Returns
    -------
    numpy array
        ``(n_causes, n_steps)``: each cause's step in cumulative
        incidence; the cumulative sum along the steps is the incidence.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.competing_risks._assembly import (
    ...     aalen_johansen_steps,
    ... )
    >>> steps = aalen_johansen_steps([[0.1, 0.2], [0.3, 0.0]])
    >>> steps.round(6)
    array([[0.08242 , 0.121508],
           [0.24726 , 0.      ]])
    >>> bool(np.isclose(steps.sum(), 1 - np.exp(-0.6)))
    True
    """
    increments = np.asarray(increments, dtype=float)
    total = increments.sum(axis=0)
    # exp(-H(t-)): the survival just before each step.
    before = np.exp(-np.concatenate([[0.0], np.cumsum(total)[:-1]]))
    positive = total > 0
    share = np.where(
        positive, increments / np.where(positive, total, 1.0), 0.0
    )
    return before * -np.expm1(-total) * share


def first_failures(latent: npt.NDArray, causes: Sequence[Any]) -> npt.NDArray:
    """
    Competing-risks draws from latent failure times: each unit fails at
    the earliest of its causes' latent times (one column per cause, in
    the order of ``causes``), from that cause. A unit whose every latent
    time is infinite (a cure fraction) never fails: ``x = inf`` and cause
    ``None``.

    Returns a structured array with fields ``x`` (the time) and ``e``
    (the cause).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.competing_risks._assembly import (
    ...     first_failures,
    ... )
    >>> out = first_failures(np.array([[3.0, 1.0], [2.0, 5.0]]), ["a", "b"])
    >>> out["x"], list(out["e"])
    (array([1., 2.]), ['b', 'a'])
    """
    latent = np.asarray(latent, dtype=float)
    size = latent.shape[0]
    idx = np.argmin(latent, axis=1)
    x = latent[np.arange(size), idx]
    e = np.array([causes[i] for i in idx], dtype=object)
    never = ~np.isfinite(x)
    if never.any():
        e[never] = None
    out = np.empty(size, dtype=[("x", float), ("e", object)])
    out["x"] = x
    out["e"] = e
    return out


def block_diagonal(blocks: Sequence[npt.ArrayLike]) -> npt.NDArray:
    """The block-diagonal matrix of the causes' covariances, zeros
    between causes: exact where the likelihood factorises over the
    causes, since their estimates then share no information.

    Examples
    --------
    >>> from surpyval.univariate.competing_risks._assembly import (
    ...     block_diagonal,
    ... )
    >>> block_diagonal([[[1.0]], [[2.0, 0.5], [0.5, 3.0]]])
    array([[1. , 0. , 0. ],
           [0. , 2. , 0.5],
           [0. , 0.5, 3. ]])
    """
    mats = [np.atleast_2d(np.asarray(b, dtype=float)) for b in blocks]
    size = sum(b.shape[0] for b in mats)
    out = np.zeros((size, size))
    start = 0
    for b in mats:
        stop = start + b.shape[0]
        out[start:stop, start:stop] = b
        start = stop
    return out


def cause_ic_terms(model: Any) -> tuple[int, float]:
    """``(k, n)`` of one cause's model: the parameters it estimated and
    the sample size of its BIC (its observed failures). A parametric
    model counts only the parameters it estimated (``_ic_k``); a
    Royston-Parmar model carries both as attributes."""
    if hasattr(model, "_ic_k"):
        return int(model._ic_k()), float(model._ic_sample_size())
    return int(model.k), float(model._ic_n)


def summed_ic_terms(models: Sequence[Any]) -> tuple[int, float]:
    """``(K, n)`` of a model of several causes fitted cause by cause: the
    parameters estimated over every cause, and the failures of every
    cause (each cause's fit counts its own failures)."""
    k_total, n_total = 0, 0.0
    for model in models:
        k_cause, n_cause = cause_ic_terms(model)
        k_total += k_cause
        n_total += n_cause
    return k_total, n_total


def central_differences(
    func: Any, est: npt.NDArray, cov: npt.NDArray, size: int
) -> npt.NDArray:
    """The gradient of ``func`` (a vector of ``size`` values) at ``est``
    by central differences, one row per parameter: each step ``1e-5`` of
    the parameter's value or standard error, whichever is larger. A
    parameter with no variance (fixed) gets a zero row; where a step
    leaves the parameter's range (``from_params`` refuses it), the
    one-sided difference on the other side is used."""
    grad = np.zeros((est.size, size))
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    centre: list = []

    def at(values: npt.NDArray) -> Any:
        try:
            return np.ravel(np.asarray(func(values), dtype=float))
        except ValueError:
            return None

    def mid() -> npt.NDArray:
        if not centre:
            centre.append(np.ravel(np.asarray(func(est), dtype=float)))
        return centre[0]

    for j in range(est.size):
        if not sd[j] > 0:
            continue
        h = 1e-5 * max(abs(float(est[j])), float(sd[j]))
        up, down = est.copy(), est.copy()
        up[j] += h
        down[j] -= h
        f_up, f_down = at(up), at(down)
        if f_up is not None and f_down is not None:
            grad[j] = (f_up - f_down) / (2 * h)
        elif f_up is not None:
            grad[j] = (f_up - mid()) / h
        elif f_down is not None:
            grad[j] = (mid() - f_down) / h
        else:
            grad[j] = np.nan
    return grad


def checked_sd(
    var: npt.NDArray, t: npt.NDArray, on: str, where: npt.NDArray
) -> npt.NDArray:
    """``sqrt(var)``, ``nan`` with one warning where (among ``where``) the
    delta-method variance is negative or not finite. A variance a hair
    below 0 by rounding (a flat direction) is 0."""
    var = np.where((var < 0) & (var > -1e-14), 0.0, var)
    bad = where & ~(var >= 0) & ~np.isnan(t)
    if bad.any():
        warn_wald_undefined(
            f"{on} at x = {t[bad].tolist()}",
            "its delta-method variance is negative or not finite (the "
            "parameter covariance is not positive definite, or the "
            "function's derivatives overflow there)",
            stacklevel=caller_stacklevel(),
        )
    return np.sqrt(np.where(bad | ~(var >= 0), np.nan, var))


def wald_all_cause_bound(
    H: npt.NDArray,
    var: npt.NDArray,
    t: npt.NDArray,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The Wald bound on the all-cause ``sf``, ``ff`` or ``Hf`` (``on``)
    from the all-cause cumulative hazard ``H`` and its delta-method
    variance ``var`` at the times ``t``: one bound on ``log H``, carried
    to the function asked for."""
    ok = np.isfinite(H) & (H > 0)
    sd = np.where(ok, checked_sd(var, t, "Hf", ok), 0.0) / np.where(ok, H, 1.0)
    alpha, signs = bound_signs(alpha_ci, bound)
    if on == "sf":
        # sf falls as H rises: its lower bound is at H's upper one.
        signs = -signs
    H_b = H[:, None] * np.exp(signs[None, :] * ndtri(1 - alpha) * sd[:, None])
    if on == "Hf":
        out = H_b
    elif on == "sf":
        out = np.exp(-H_b)
    else:
        out = -np.expm1(-H_b)
    return out if bound == "two-sided" else out[:, 0]


def delta_variance(
    func: Any, est: npt.NDArray, cov: npt.NDArray, size: int
) -> npt.NDArray:
    """The delta-method variance of ``func`` (a vector of ``size``
    values) at ``est``, with the parameters' covariance ``cov``: its
    gradient by :func:`central_differences`, ``g' cov g`` at each
    value."""
    grad = central_differences(func, est, cov, size)
    return np.einsum("jt,jk,kt->t", grad, cov, grad)


def wald_cif_bound(
    F: npt.NDArray,
    var: npt.NDArray,
    t: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The Wald bound on a cumulative incidence ``F`` from its
    delta-method variance ``var`` at the times ``t``, on the logit scale
    (so it stays in ``(0, 1)``); ``F`` itself where it is 0 or 1."""
    ok = (F > 0) & (F < 1) & np.isfinite(F)
    sd = np.where(ok, checked_sd(var, t, "cif", ok), 0.0)
    sd_logit = sd / np.where(ok, F * (1 - F), 1.0)
    alpha, signs = bound_signs(alpha_ci, bound)
    centre = np.where(ok, F, 0.5)
    logit_F = np.log(centre) - np.log1p(-centre)
    moved = logit_F[:, None] + signs[None, :] * ndtri(1 - alpha) * (
        sd_logit[:, None]
    )
    out = np.where(ok[:, None], 1.0 / (1.0 + np.exp(-moved)), F[:, None])
    return out if bound == "two-sided" else out[:, 0]
