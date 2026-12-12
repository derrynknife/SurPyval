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
    kinks: Any = None,
) -> npt.NDArray:
    r"""
    The cumulative incidence of one cause at several points at once,

    .. math::
        \mathrm{CIF}_k = \int_0^{F_k} g(p)\, dp
        = \int_{-\infty}^{\log F_k} g(e^v)\, e^v\, dv,
        \qquad g(p) = \prod_{j \neq k} S_j\left(F_k^{-1}(p)\right),

    the integral of :math:`h_k S` over time after the substitution
    :math:`p = F_k(t)` (Kalbfleisch & Prentice 2002, section 8.2), by one
    adaptive quadrature linear in :math:`p` over every point, to a
    relative accuracy of about :math:`10^{-11}`. The range is split at
    the known points where :math:`g` jumps or kinks (``kinks``), as
    QUADPACK's breakpoints (Piessens et al. 1983). In each piece the
    lowest and highest subintervals the rule settles on hold everything
    between the piece's ends and the rule's outermost nodes, which can be
    decades of :math:`p` (where the other causes have ended before the
    cause's mass, #1766) or a steep fall just inside an end, so each is
    taken on the log of the distance from that end, each point held to
    its own relative accuracy. The integrand :math:`g` is in
    :math:`[0, 1]` and does not increase in :math:`p`.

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
    kinks : array, optional
        The probabilities :math:`F_k(t)` at the known times where
        :math:`g` can jump or kink (a support's end, an offset, a mass at
        0), the same for every point or one row per point. Default none.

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

    def on_unit(u: Any) -> npt.NDArray:
        """g at p = u F_k: the integrand on [0, 1], as the rule takes it."""
        return survivals(u * upper)

    with np.errstate(all="ignore"):
        # The pieces of [0, 1] in u = p / F_k between the known points
        # where g can jump or kink, each point's mapped onto [s, s + 1] of
        # the rule's variable w, so that the splits are the same for every
        # point (QUADPACK's qagp breakpoints, Piessens et al. 1983); a
        # point with fewer pieces has empty ones at u = 1.
        n = upper.shape[0]
        known = np.empty((n, 0)) if kinks is None else np.asarray(kinks)
        known = np.broadcast_to(known, (n, known.shape[-1]))
        cut = known / upper[:, None]
        cut = np.where((cut > 0) & (cut < 1), cut, 1.0)
        knots = np.sort(
            np.concatenate([np.zeros((n, 1)), cut, np.ones((n, 1))], axis=1),
            axis=1,
        )
        width = np.diff(knots, axis=1)
        used = np.any(width > 0, axis=0)
        left, width = knots[:, :-1][:, used], width[:, used]
        pieces = left.shape[1]

        def on_pieces(w: Any) -> npt.NDArray:
            s = min(int(w), pieces - 1)
            return on_unit(left[:, s] + (w - s) * width[:, s]) * width[:, s]

        # The adaptive rule linear in u over every piece. Each piece's
        # lowest and highest subintervals hold everything between its ends
        # and the rule's outermost nodes there (about 2e-3 of the
        # subinterval from each end): decades of p where the incidence can
        # lie (the other causes ended before the cause's mass, #1766) or a
        # steep fall just inside a piece's end (#1781). Each is taken on
        # the log of the distance from that end instead, the rule's own
        # 21-point Gauss-Kronrod sum there taken out (evaluated again:
        # scipy's record of each subinterval's value is a cache that can
        # drop the oldest).
        linear, _, info = quad_vec(
            on_pieces,
            0.0,
            float(pieces),
            epsabs=1e-13,
            epsrel=1e-11,
            norm="max",
            limit=2000,
            points=list(range(1, pieces)) or None,
            full_output=True,
        )
        total = np.asarray(linear, dtype=float)
        whole = np.abs(total)
        logs = np.zeros(n)
        intervals = np.asarray(info.intervals, dtype=float)
        ends = []
        for s in range(pieces):
            inside = intervals[
                (intervals[:, 0] >= s) & (intervals[:, 1] <= s + 1)
            ]
            low_end = float(inside[np.argmin(inside[:, 0]), 1])
            high_start = float(inside[np.argmax(inside[:, 1]), 0])
            if low_end > high_start:  # one subinterval: split at its middle
                total = total - _kronrod_21(on_pieces, s, s + 1.0)
                low_end = high_start = s + 0.5
            else:
                total = total - _kronrod_21(on_pieces, s, low_end)
                total = total - _kronrod_21(on_pieces, high_start, s + 1.0)
            ends.append((low_end, high_start))
            # A point whose piece s is empty gives 0 (evaluated inside
            # [0, 1], at u = 1/2, and not counted).
            live = width[:, s] > 0
            a = np.where(live, left[:, s], 0.0)
            b = np.where(live, left[:, s] + width[:, s], 1.0)
            x_low = np.where(live, (low_end - s) * width[:, s], 0.5)
            x_high = np.where(live, (s + 1.0 - high_start) * width[:, s], 0.5)

            def from_a(x: Any) -> npt.NDArray:
                return np.where(live, on_unit(a + x), 0.0)

            def from_b(x: Any) -> npt.NDArray:
                return np.where(live, on_unit(b - x), 0.0)

            logs = (
                logs
                + _log_p_integral(from_a, x_low, whole)
                + _log_p_integral(from_b, x_high, whole)
            )
        # The rule held every point to one tolerance on the largest value
        # and to 1e-13 absolute, which can be far above a point's
        # incidence. With the ends' subintervals fixed, the interiors are
        # integrated again, each point scaled by its incidence as found,
        # so that each is held to 1e-11 of its own (in a vector call as in
        # a call of its own).
        estimate = np.abs(total + logs)
        scale = np.where(estimate > 0, estimate, 1.0)

        def interior(w: Any) -> npt.NDArray:
            s = min(int(w), pieces - 1)
            if not ends[s][0] < w < ends[s][1]:
                return np.zeros(n)
            return on_pieces(w) / scale

        # (starting from the rule's own subintervals, so that no point is
        # held to less than it was)
        splits = sorted(
            {x for e in ends for x in e}
            | set(range(1, pieces))
            | set(intervals.ravel().tolist())
        )
        splits = [x for x in splits if 0 < x < pieces]
        inner, _ = quad_vec(
            interior,
            0.0,
            float(pieces),
            epsabs=1e-11,
            epsrel=1e-11,
            norm="max",
            limit=2000 + len(splits),
            points=splits or None,
        )
        return upper * (scale * np.asarray(inner, dtype=float) + logs)


#: The 21-point Gauss-Kronrod rule on [-1, 1]: the nodes from 1 down to 0
#: and their weights (QUADPACK's qk21, Piessens et al. 1983, as scipy's
#: quad_vec uses it); the rule is symmetric about 0.
_KRONROD_21_NODES = (
    0.995657163025808080735527280689003,
    0.973906528517171720077964012084452,
    0.930157491355708226001207180059508,
    0.865063366688984510732096688423493,
    0.780817726586416897063717578345042,
    0.679409568299024406234327365114874,
    0.562757134668604683339000099272694,
    0.433395394129247190799265943165784,
    0.294392862701460198131126603103866,
    0.148874338981631210884826001129720,
    0.0,
)
_KRONROD_21_WEIGHTS = (
    0.011694638867371874278064396062192,
    0.032558162307964727478818972459390,
    0.054755896574351996031381300244580,
    0.075039674810919952767043140916190,
    0.093125454583697605535065465083366,
    0.109387158802297641899210590325805,
    0.123491976262065851077958109831074,
    0.134709217311473325928054001771707,
    0.142775938577060080797094273138717,
    0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
)


def _kronrod_21(
    f: Callable[[Any], npt.NDArray], a: float, b: float
) -> npt.NDArray:
    """The 21-point Gauss-Kronrod sum of ``f`` over ``[a, b]``, in the
    order scipy's ``quad_vec`` takes it (nodes from ``+1`` to ``-1``)."""
    nodes = (
        _KRONROD_21_NODES[:-1]
        + (0.0,)
        + tuple(-x for x in reversed(_KRONROD_21_NODES[:-1]))
    )
    weights = _KRONROD_21_WEIGHTS + tuple(reversed(_KRONROD_21_WEIGHTS[:-1]))
    c = 0.5 * (a + b)
    h = 0.5 * (b - a)
    total: Any = 0.0
    for x, w in zip(nodes, weights):
        total = total + w * f(c + h * x)
    return np.asarray(total * h, dtype=float)


def _log_p_integral(
    survivals: Callable[[npt.NDArray], npt.NDArray],
    upper: npt.NDArray,
    whole: Any = 0.0,
) -> npt.NDArray:
    """The integral of ``survivals`` (g) over ``[0, upper]``, one per
    point, on the log of the variable: see
    :func:`incidence_on_probability_scale`. Each point is held to 1e-11
    of ``whole`` (its whole incidence) or of its own value, whichever is
    larger (in a vector call, of the smallest ``whole`` against its
    point's own value). ``survivals`` is monotone in the variable."""
    # The variable x is the distance from a piece's end, so the range is
    # [0, X], X = ``upper``. Its part near 0 can hold decades of x where
    # the integral lies (#1766), which a rule sampling [0, X] linearly
    # misses, so below X / 64 it is taken on v = log x, where each decade
    # has its own share of the range.
    #
    # The bottom is 36 below log x_h, where g(x_h) >= G / 2, G = g(0+).
    # Where g falls in x (the integral from a piece's start: G is its
    # largest value), the integral is at least x_h G / 2 and the part
    # below e^v_lo, between e^v_lo g(e^v_lo) and e^v_lo G, is taken as
    # their mean, within e^v_lo G / 2 < 1.2e-16 x_h G of it: below 5e-16
    # relative. Where g rises in x (from a piece's end), x_h = X and the
    # part below e^v_lo is at most e^v_lo g(e^v_lo), against at least
    # (X - e^v_lo) g(e^v_lo) above it: below 3e-16 relative.
    top = upper
    smallest = np.finfo(float).smallest_subnormal
    peak = survivals(np.full(top.shape, smallest))
    lo = np.log(_crossing(survivals, top, peak / 2)) - 36.0
    hi = np.log(top)
    # Pieces: [X / 64, X], linear in x; below, pieces of log x at most 36
    # wide, each giving any part of it (at x < X / 64) more of its range
    # than a linear rule would (a width dv is dv / 36 of its piece,
    # against dv x / X of [0, X]). Each point's piece s is mapped onto
    # [s, s + 1], so that the splits are the same for every point
    # (QUADPACK's qagp breakpoints); a piece empty at every point is
    # dropped.
    linear_from = hi - np.log(64.0)
    deep = int(np.ceil(np.max((linear_from - lo) / 36.0)))
    cuts = [linear_from - 36.0 * j for j in range(deep)]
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
    scale = np.maximum(np.maximum(rough, least), whole)
    # Guards a point where g is 0 at every probe (the other causes end
    # before the cause starts): its integral is 0, and 0 / 0 would be NaN.
    scale = np.where(scale > 0, scale, 1.0)

    def scaled(u: float) -> npt.NDArray:
        return raw(u) / scale

    # The top piece, [F_k / 64, F_k] (where F_k / 64 is above the
    # bottom), has its own error target, at the same relative tolerance
    # on its own value, so that the pieces below do not spend the budget
    # it needs (the integrator refines the piece with the largest error
    # estimate against one tolerance for the whole range).
    target = max(1e-11 * float(np.min(whole / scale)), np.finfo(float).tiny)
    value = np.zeros_like(upper)
    for a, b in ((0, pieces - 1), (pieces - 1, pieces)):
        if b == a:
            continue
        part, _ = quad_vec(
            scaled,
            float(a),
            float(b),
            # 1e-11 of each point's whole incidence, in the scaled units
            # (the strictest over the points); where that is 0 (the
            # collapse cases, the rule's value 0), the smallest normal
            # double, which ends the integral where g is 0 on the range
            epsabs=target,
            epsrel=1e-11,
            norm="max",
            limit=2000,
            points=list(range(a + 1, b)),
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
