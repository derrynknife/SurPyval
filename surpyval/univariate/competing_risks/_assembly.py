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

import heapq
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from surpyval.utils.linalg import bound_signs, warn_wald_undefined
from surpyval.utils.warnings import caller_stacklevel

from ._early_ages import EarlyAges


def incidence_on_probability_scale(
    upper: npt.NDArray,
    quantile: Callable[[npt.NDArray], npt.ArrayLike],
    others: Sequence[Callable[[npt.NDArray], npt.ArrayLike]],
    ends: Sequence[float] | None = None,
    kinks: Any = None,
    times: Any = None,
    early: EarlyAges | None = None,
) -> npt.NDArray:
    r"""
    The cumulative incidence of one cause at several points at once,

    .. math::
        \mathrm{CIF}_k = \int_0^{F_k} g(p)\, dp
        = \int_{-\infty}^{\log F_k} g(e^v)\, e^v\, dv,
        \qquad g(p) = \prod_{j \neq k} S_j\left(F_k^{-1}(p)\right),

    the integral of :math:`h_k S` over time after the substitution
    :math:`p = F_k(t)` (Kalbfleisch & Prentice 2002, section 8.2): where
    :math:`g` is smooth by a fixed rule that is checked against a second one
    (:func:`_in_one_look`), else by an adaptive quadrature linear in
    :math:`p` for each point, to a relative accuracy of about
    :math:`10^{-11}`. The range is split at the known
    points where :math:`g` jumps or kinks (``kinks``), as QUADPACK's
    breakpoints (Piessens et al. 1983). In each piece the lowest and
    highest subintervals the rule settles on hold everything between the
    piece's ends and the rule's outermost nodes, which can be decades of
    :math:`p` (where the other causes have ended before the cause's mass,
    #1766) or a steep fall just inside an end, so each is taken on the
    log of the distance from that end, each point held to its own
    relative accuracy. The integrand :math:`g` is in :math:`[0, 1]` and
    does not increase in :math:`p`.

    Each point is integrated on its own, exactly as a call with that
    point alone (scipy's ``quad_vec`` steps, point by point): only the
    evaluations of :math:`g` are shared, one call over every point's
    nodes at each step, so a vector call gives each point its
    single-call value, bit for bit, at a fraction of the cost of one call
    a point (#1898). The points are taken 256 at a time, which bounds the
    memory of one evaluation and changes no value. An integral that ends
    before its accuracy target (the integrator's limit of 2,000
    subintervals, or a value that is not finite) warns, naming how many
    points it affects.

    That holds only where ``quantile`` and each of ``others`` are
    elementwise in the strict sense: each value the same, bit for bit,
    whatever else is evaluated in the same call. numpy's elementwise
    functions are; a solver that iterates until every value of the batch
    has settled is not (the InverseGaussian's quantile, say). A caller
    passes the functions of a cause that is not known to be so through
    :func:`integrand_function`, which then asks for one value at a time.

    Parameters
    ----------
    upper : numpy array
        :math:`F_k` at each point (in ``(0, 1]``): the cause's own
        failure probability by the point's time.
    quantile : callable
        ``quantile(p)``: the cause's quantile at the probabilities ``p``,
        elementwise (the cause's ``qf`` at the points' covariate row for
        a regression).
    others : sequence of callables
        ``survival(t)`` of each other cause at the times ``t``,
        elementwise.
    ends : sequence of float, optional
        Each other cause's survival at the far end of its support, used
        where the cause's quantile is infinite (a cure fraction). Default
        0 for every cause.
    kinks : array, optional
        The probabilities :math:`F_k(t)` at the known times where
        :math:`g` can jump or kink (a support's end, an offset, a mass at
        0), the same for every point or one row per point. Default none.
    times : array, optional
        The time of each point, which a warning names (else its
        :math:`F_k`).
    early : EarlyAges, optional
        The integrand where the cause's first failures come at ages too small
        for a number (``_early_ages``), for the points it matters for.

    Returns
    -------
    numpy array
        The cumulative incidence at each point.

    Warns
    -----
    RuntimeWarning
        Where a point's integral did not reach its accuracy target, with
        the number of such points.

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
    out, failed = incidence_with_failures(
        upper, quantile, others, ends, kinks, early
    )
    warn_unsettled_incidence(failed, upper if times is None else times)
    return out


#: The distributions whose ``qf`` and ``sf`` give each value the same, bit
#: for bit, whatever else is asked with it, and so do an offset, a cure
#: fraction and a mass at 0 on one: formulas over numpy's and scipy's
#: elementwise functions, with no iteration that stops on the whole call.
#: The Gamma is one below a shape of 100 only, where its functions leave
#: scipy's for series of SurPyval's own (``_large_shape``).
_ELEMENTWISE = (
    "BirnbaumSaunders",
    "Exponential",
    "ExpoWeibull",
    "Gamma",
    "Gompertz",
    "Gumbel",
    "GumbelLEV",
    "LogLogistic",
    "LogNormal",
    "Logistic",
    "Normal",
    "Rayleigh",
    "Uniform",
    "Weibull",
)
_GAMMA_SHAPE = 100.0


def shares_evaluations(model: Any) -> bool:
    """Whether a cause's ``qf`` and ``sf`` may be asked for the nodes of
    many times in one call and still give each node the value it has asked
    alone, bit for bit, as the incidence integral needs (#1898).

    It is so for a distribution of :data:`_ELEMENTWISE` with no hazard
    ratio, and for a regression on one at one covariate row: a
    proportional hazards, accelerated failure time or proportional odds
    regression whose quantile is a formula, an additive hazards regression
    on the Exponential, and an accelerated life model, which at one row is
    the distribution itself. Any other cause is taken not to be, whether it
    is or not: one whose quantile is solved for (an InverseGaussian, a
    GeneralizedGamma, a Hypoexponential, a small hazard ratio, an additive
    hazards regression on any other baseline), a subclass or a distribution
    with a function of its own set on it, a mixture, and whatever else a
    caller brings."""
    import surpyval
    from surpyval.univariate.parametric.parametric import Parametric
    from surpyval.univariate.regression import kinds
    from surpyval.univariate.regression._closed_form_qf import (
        has_closed_form,
    )
    from surpyval.univariate.regression.accelerated_life import (
        parameter_substitution,
    )
    from surpyval.univariate.regression.parametric_regression_model import (
        ParametricRegressionModel,
    )

    if type(model) is Parametric:
        if model.hr != 1:
            return False
        dist = model.dist
    elif type(model) is ParametricRegressionModel:
        if model.kind == kinds.ACCELERATED_LIFE:
            if type(model.model) is not (
                parameter_substitution.ParameterSubstitutionFitter
            ):
                return False
        elif not has_closed_form(model.model):
            return False
        dist = model.distribution
    else:
        return False
    name = next(
        (n for n in _ELEMENTWISE if type(dist) is type(getattr(surpyval, n))),
        None,
    )
    if name is None or any(callable(v) for v in vars(dist).values()):
        return False
    return name != "Gamma" or float(model.params[0]) < _GAMMA_SHAPE


def integrand_function(
    model: Any, function: Callable[[npt.NDArray], npt.ArrayLike]
) -> Callable[[npt.NDArray], npt.ArrayLike]:
    """``function``, the ``qf`` or ``sf`` of the cause ``model`` for the
    incidence integral: as it is where the cause gives each value the same
    whatever is asked with it (:func:`shares_evaluations`), else asked for
    one value a call, as the integral of a single time does."""
    if shares_evaluations(model):
        return function

    def one_a_call(v: npt.NDArray) -> npt.NDArray:
        v = np.asarray(v, dtype=float).ravel()
        out = np.empty(v.size)
        for i in range(v.size):
            out[i] = np.asarray(function(v[i : i + 1]), dtype=float).ravel()[0]
        return out

    return one_a_call


def incidence_with_failures(
    upper: npt.NDArray,
    quantile: Callable[[npt.NDArray], npt.ArrayLike],
    others: Sequence[Callable[[npt.NDArray], npt.ArrayLike]],
    ends: Sequence[float] | None = None,
    kinks: Any = None,
    early: EarlyAges | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`incidence_on_probability_scale` without its warning: the
    incidence at each point, and whether each point's integral stopped
    before its accuracy target, for a caller that gathers several calls
    into one warning (:func:`warn_unsettled_incidence`)."""
    upper = np.asarray(upper, dtype=float).ravel()
    n = upper.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    s_end = [0.0] * len(others) if ends is None else list(ends)

    def survivals(p: npt.NDArray) -> npt.NDArray:
        """The integrand on the probability scale, prod_j S_j(F_k^-1(p)),
        elementwise in ``p`` (whatever point each probability is for)."""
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

    known = np.empty((n, 0)) if kinks is None else np.asarray(kinks)
    known = np.broadcast_to(known, (n, known.shape[-1]))
    out = np.empty(n)
    failed = np.zeros(n, dtype=bool)
    # The points a chunk at a time: each is integrated on its own, so the
    # chunks change no value, and they bound the memory of one integrand
    # call (every node of every point's step at once).
    if early is None:
        groups = [(np.arange(n), survivals)]
    else:
        needed = early.matters(upper)
        groups = [
            (np.flatnonzero(~needed), survivals),
            (np.flatnonzero(needed), early),
        ]
    for points, integrand in groups:
        for start in range(0, points.size, _CHUNK):
            part = points[start : start + _CHUNK]
            out[part], failed[part] = _incidence_points(
                upper[part], integrand, known[part]
            )
    return out, failed


#: The probabilities another cause's fall is taken between, and how narrow
#: it is, relative to F_k at the time asked for, to be split at.
FALL_BETWEEN = np.array([1e-13, 1 - 1e-13])
_NARROW = 0.05


def narrow_falls(
    failure: Callable[[npt.NDArray], npt.ArrayLike],
    falls: Sequence[tuple[float, float]],
    upper: npt.NDArray,
) -> npt.NDArray:
    """The probabilities :math:`F_k` at which to split a cause's incidence
    around the steep falls of the other causes (#1781), one row for each
    point of ``upper``, as ``kinks`` of
    :func:`incidence_on_probability_scale` (``nan`` for no split).

    ``falls`` are the times between which each other cause's survival falls
    (from its quantiles at ``FALL_BETWEEN``), ``failure`` the cause's
    :math:`F_k` and ``upper`` that at each point's time, the range of its
    integral. Where a fall is narrow in that range the adaptive rule can
    settle on subintervals that hold it between their end and their
    outermost node, and report a small error. With a break point on each
    side the fall fills a piece of its own. A wider fall is met by the
    rule's nodes, and is not split at."""
    ends = np.asarray(falls, dtype=float).reshape(-1, 2)
    F = np.asarray(failure(ends.ravel()), dtype=float).reshape(ends.shape)
    top = np.asarray(upper, dtype=float).reshape(-1, 1)
    with np.errstate(all="ignore"):
        # (not finite: no such time, as past a cause's cure fraction)
        width = np.minimum(F[:, 1], top) - F[:, 0]
        narrow = (width > 0) & (width < _NARROW * top)
    out = np.where(narrow[:, :, None], F, np.nan)
    return out.reshape(top.shape[0], ends.size)


#: The counts taken together by :func:`incidence_over_counts`, and the
#: most of them it takes before it leaves a point to the integral.
_COUNTS, _MOST_COUNTS = 256, 2**17


def incidence_over_counts(
    upper: npt.NDArray,
    first: float,
    failure: Callable[[npt.NDArray], npt.ArrayLike],
    others: Sequence[Callable[[npt.NDArray], npt.ArrayLike]],
) -> npt.NDArray:
    r"""
    The cumulative incidence of a cause on counts (a Geometric, a
    Poisson) at several points, :math:`\int_0^{F_k(t)} g(p)\, dp` as the
    sum it is: the cause's quantile is one count ``x`` over
    :math:`(F_k(x - 1), F_k(x)]`, so

    .. math::
        \mathrm{CIF}_k(t) = \sum_x \left[F_k(x) - F_k(x - 1)\right]
        \prod_{j \neq k} S_j(x),

    the last step only up to :math:`F_k(t)`. The adaptive rule met a jump
    at every count, which it could miss or spend its whole limit on
    (#1781).

    The counts are evaluated in the same blocks whatever the points, so a
    vector call gives each point its single-call value, bit for bit.

    Parameters
    ----------
    upper : numpy array
        :math:`F_k` at each point.
    first : float
        The first count; the others follow one apart.
    failure : callable
        The cause's :math:`F_k` at an array of counts.
    others : sequence of callables
        ``survival(t)`` of each other cause.

    Returns
    -------
    numpy array
        The incidence at each point, ``nan`` where it is not reached
        within ``_MOST_COUNTS`` counts, for the caller to integrate.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.competing_risks._assembly import (
    ...     incidence_over_counts,
    ... )
    >>> F = lambda x: 1 - 0.5**x
    >>> S = lambda x: 0.8**x
    >>> incidence_over_counts(np.array([F(2.0), 1.0]), 1.0, F, [S]).round(12)
    array([0.56      , 0.66666667])
    """
    out = np.full(upper.shape, np.nan)
    todo = np.ones(upper.shape, dtype=bool)
    before, total = 0.0, 0.0
    for start in range(0, _MOST_COUNTS, _COUNTS):
        x = first + start + np.arange(_COUNTS, dtype=float)
        F = np.asarray(failure(x), dtype=float).ravel()
        g = np.ones(_COUNTS)
        for survival in others:
            g = g * np.asarray(survival(x), dtype=float).ravel()
        # (below a model's support its survival formula can give NaN; it
        # is 1 there)
        g = np.where(np.isfinite(g), g, 1.0)
        if not np.all(np.isfinite(F)) or np.any(np.diff(F) < 0):
            break
        F_from = np.concatenate([[before], F[:-1]])
        # the incidence by each count (added in order)
        by = np.add.accumulate(np.concatenate([[total], (F - F_from) * g]))
        here = np.flatnonzero(todo & (upper <= F[-1]))
        at = np.searchsorted(F, upper[here])
        out[here] = by[at] + (upper[here] - F_from[at]) * g[at]
        todo[here] = False
        before, total = float(F[-1]), float(by[-1])
        # What is left of a point is at most (F_k(t) - F) g.
        # (to rounding, which can also leave F just short of a cure plateau)
        rest = todo & ((upper - before) * g[-1] <= 1e-15 * total)
        out[rest] = total
        todo &= ~rest
        if not todo.any():
            break
    return out


#: The most counts :func:`integral_over_counts` adds up.
_MOST_STEPS = 2**20


def integral_over_counts(
    at: npt.NDArray,
    first: float,
    stepped: Sequence[Callable[[npt.NDArray], npt.ArrayLike]],
    rate: Callable[[npt.NDArray], npt.ArrayLike] | None,
    area: Callable[[npt.NDArray], npt.ArrayLike] | None = None,
    beyond: Callable[[float], float] | None = None,
    cuts: npt.ArrayLike = (),
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""
    The integral of :math:`v(t) \prod_j S_j(t)` from the count ``first`` to
    each of the times ``at`` (``inf`` too), where the survivals ``stepped``
    of causes on counts hold steady between two of them: the sum

    .. math::
        \sum_k \prod_j S_j(k) \int_k^{k + 1} v(t)\, dt ,

    the last piece to the time itself. An adaptive rule over the whole range
    meets a jump at every count, and where there are thousands it was 1e-7
    out after seconds.

    Parameters
    ----------
    at : numpy array
        The times, none before ``first``.
    first : float
        The first count; the others follow one apart.
    stepped : sequence of callables
        The survival of each cause on counts.
    rate : callable or None
        ``v`` at an array of times: smooth between two counts, but for
        ``cuts``.
    area : callable, optional
        The integral of ``v`` to an array of times: used throughout where
        there is no ``rate``, else for the pieces with one of ``cuts``.
    beyond : callable, optional
        A bound on the integral of ``v`` past a time. Without one ``v``
        never rises, so that what is left falls at least as fast as the
        last two pieces do.
    cuts : array_like, optional
        Times at which ``v`` jumps or bends, or between which it falls
        within a count or so. Without an ``area`` the pieces are split
        there.

    Returns
    -------
    tuple of numpy array
        The integral to each time; and the time it was taken to, short of
        the time asked for where it takes more than ``_MOST_STEPS`` counts,
        for the caller to add the rest.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.competing_risks._assembly import (
    ...     integral_over_counts,
    ... )
    >>> S = lambda x: 0.5 ** np.floor(x)
    >>> at = np.array([1.5, np.inf])
    >>> integral_over_counts(at, 0.0, [S], None, lambda t: t)[0]
    array([1.25, 2.  ])
    """

    def between(lo: npt.NDArray, hi: npt.NDArray) -> npt.NDArray:
        out = np.zeros(lo.shape)
        known = np.full(lo.shape, rate is None)
        if area is not None:
            for cut in at_cuts:
                known |= (lo <= cut) & (cut <= hi)
            ends = np.concatenate([lo[known], hi[known]])
            if ends.size:
                to = np.asarray(area(ends), dtype=float)
                out[known] = np.diff(to.reshape(2, -1), axis=0)[0]
        if rate is not None and not known.all():
            split = at_cuts if area is None else np.empty(0)
            out[~known] = _area_of_pieces(rate, lo[~known], hi[~known], split)
        return out

    at_cuts = np.unique(np.asarray(cuts, dtype=float))
    out = np.zeros(at.shape)
    reached = np.array(at, dtype=float)
    todo = np.ones(at.shape, dtype=bool)
    total, start = 0.0, 0
    size = _COUNTS
    while todo.any() and start < _MOST_STEPS:
        k = first + start + np.arange(size, dtype=float)
        held = np.ones(size)
        for survival in stepped:
            held = held * np.asarray(survival(k), dtype=float).ravel()
        pieces = held * between(k, k + 1.0)
        # the integral to each count (added in order, in the same blocks
        # whatever the times, so that a time has its value on its own)
        by = np.add.accumulate(np.concatenate([[total], pieces]))
        here = np.flatnonzero(todo & (at < k[-1] + 1.0))
        if here.size:
            j = np.floor(at[here] - k[0]).astype(int)
            out[here] = by[j] + held[j] * between(k[j], at[here])
            todo[here] = False
        total, last = float(by[-1]), float(pieces[-1])
        start += size
        size = min(4 * size, 2**14)
        if beyond is not None:
            left = held[-1] * beyond(float(k[-1] + 1.0))
        else:
            ratio = last / pieces[-2] if pieces[-2] > 0 else 0.0
            left = last * ratio / (1.0 - ratio) if ratio < 1.0 else np.inf
        if left <= 1e-17 * total:
            out[todo] = total
            todo[:] = False
    out[todo] = total
    reached[todo] = first + start
    return out, reached


def _area_of_pieces(
    rate: Callable[[npt.NDArray], npt.ArrayLike],
    lo: npt.NDArray,
    hi: npt.NDArray,
    cuts: npt.NDArray,
) -> npt.NDArray:
    """The integral of ``rate`` over each of the pieces ``(lo, hi)``, split
    at ``cuts``: by the 21-point Gauss-Kronrod rule, a piece halved while its
    error is above 1e-13 of the largest piece's (a narrow fall inside one
    count)."""
    out = np.zeros(lo.shape)
    owner = np.arange(lo.size)
    for cut in cuts:
        inside = (lo < cut) & (cut < hi)
        owner = np.concatenate([owner, owner[inside]])
        end = hi[inside]
        hi = np.concatenate([np.where(inside, cut, hi), end])
        lo = np.concatenate([lo, np.full(end.size, cut)])
    most = 0.0
    for turn in range(40):
        x, half = (lo + hi) / 2.0, (hi - lo) / 2.0
        nodes = x[:, None] + half[:, None] * _PIECE_NODES
        v = np.asarray(rate(nodes.ravel()), dtype=float).reshape(nodes.shape)
        v = np.where(np.isfinite(v), v, 0.0)
        fine = v @ _PIECE_FINE * half
        error = np.abs(fine - v @ _PIECE_ROUGH * half)
        most = max(most, float(np.max(np.abs(fine), initial=0.0)))
        again = (error > 1e-13 * most) & (turn < 39)
        np.add.at(out, owner[~again], fine[~again])
        if not again.any():
            break
        lo, x, hi = lo[again], x[again], hi[again]
        owner = np.tile(owner[again], 2)
        lo, hi = np.concatenate([lo, x]), np.concatenate([x, hi])
    return out


def warn_unsettled_incidence(failed: npt.NDArray, at: Any) -> None:
    """One warning for the points of a call whose incidence integral
    stopped before its target (``failed``), with their count; ``at`` is
    each point's time (or its F_k), the first such named."""
    failed = np.asarray(failed, dtype=bool).ravel()
    if not failed.any():
        return
    first = float(np.asarray(at, dtype=float).ravel()[failed][0])
    warnings.warn(
        f"The cumulative incidence's integral did not reach its accuracy "
        f"target (about 1e-11 relative) at {int(failed.sum())} of "
        f"{failed.size} point(s), the first at {first:.6g}: the integrator "
        f"stopped at its limit of {_LIMIT} subintervals or met a value "
        "that is not finite, and the value there may be inaccurate. Check "
        "the causes' models at those times (a density with a spike or a "
        "support that ends there), or compare with the Aalen-Johansen "
        "estimate (CompetingRisks.fit).",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


#: The most points integrated together (see
#: :func:`incidence_on_probability_scale`).
_CHUNK = 256


def _double_exponential(
    step: float, far: float, aside: float = 0.0
) -> tuple[Any, Any]:
    """The shares of F_k that the double exponential rule looks at with
    ``step`` between its nodes, out to ``far``, and their weights. The nodes
    are moved by ``aside`` of a step."""
    count = int(far / step)
    t = np.pi * np.sinh(step * (np.arange(-count, count + 1.0) + aside))
    at = 1.0 / (1.0 + np.exp(-t))
    return at, step * np.hypot(t, np.pi) * at / (1.0 + np.exp(t))


#: The rules of :func:`_in_one_look`, one below the other: the one whose sum
#: is taken, and two that it is held against, with its nodes moved by half a
#: step, and with a step that has no common measure with its own.
_LOOKS = [
    _double_exponential(1 / 16, 3.4),
    _double_exponential(1 / 16, 3.4, 0.5),
    _double_exponential(0.0699, 3.4),
]
_LOOK_AT = np.concatenate([at for at, _ in _LOOKS])
_LOOK_ENDS = np.cumsum([at.size for at, _ in _LOOKS])
#: How near the sum must be to that over every other node and to the other
#: rules', how much the integrand may fall between two nodes, and the
#: smallest share of F_k that the incidence can be.
_LOOK_ROUGH, _LOOK_NEAR = 1e-10, 1e-13
_LOOK_FALL, _LOOK_SHARE = 0.25, 1e-3


def _incidence_points(
    upper: npt.NDArray,
    survivals: Callable[[npt.NDArray], npt.NDArray],
    known: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The incidence at each point of ``upper`` (its F_k), each integrated
    as a call with it alone, and whether its integral stopped before its
    target: :func:`incidence_on_probability_scale` for one chunk of
    points, ``survivals`` its integrand g(p) and ``known`` the known
    kinks, one row a point. A smooth integrand is taken by one fixed rule
    (:func:`_in_one_look`), and what that cannot settle by the adaptive
    one."""
    out, settled = _in_one_look(upper, survivals, known)
    left = np.flatnonzero(~settled)
    failed = np.zeros(upper.shape[0], dtype=bool)
    if left.size:
        out[left], failed[left] = _in_steps(
            upper[left], survivals, known[left]
        )
    return out, failed


def _in_one_look(
    upper: npt.NDArray,
    survivals: Callable[[npt.NDArray], npt.NDArray],
    known: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""The incidence at each point by the double exponential rule
    (Takahasi & Mori 1974), and whether it is settled: every node of every
    point in one call of the integrand.

    With :math:`p = F_k / (1 + e^{-\pi \sinh t})` the integrand falls off
    at both ends as a double exponential whatever power of :math:`p` it
    starts or ends with, and sums over equal steps of :math:`t` lose their
    error as the square with each halving of the step.

    What the sums' agreement says of the error:

    - Where the integrand is smooth, the sum over every other node is out by
      the root of the error or more, so where the two agree to
      :data:`_LOOK_ROUGH` the first is right to rounding.
    - A jump of size ``J`` in a cell between two nodes puts the first sum
      out by at most half a node's weight times ``J``, and the difference of
      the two sums is just that: a jump that counts is always seen.
    - A kink (a jump in a slope, or in a second or third one) puts them out
      by about the same with other signs, and there are places in a cell,
      one for a kink in the slope, where the difference passes through 0
      and the error does not. So two other rules must agree too, to
      :data:`_LOOK_NEAR`: the same nodes moved by half a step, and nodes at
      a step that has no common measure with this one. That all miss is not
      impossible, only unlikely and small: of 300,000 kinks of random place
      and size (100,000 each in the slope, the second and the third one)
      17,242 were passed, and none of them was more than 3e-13 out.

    A kink that is known (``known``: the start or end of a support, an
    offset, a mass, a count) is never left to that: a point with one inside
    its range is not settled here. Kinks that no one names are those of a
    law made by the user, or of a baseline with knots. A limited share or an
    offset only moves or scales the law, and has none of its own but at its
    start.

    Nor is a point settled where the integrand, which does not increase in
    :math:`p`, falls by more than :data:`_LOOK_FALL` between two nodes, or
    where the incidence is a small share of :math:`F_k`: the rules' range
    starts at 3e-21 of it.

    Each point has nodes of its own, so its value is the one that a call
    with it alone gives, bit for bit."""
    with np.errstate(all="ignore"):
        g = survivals((upper[None, :] * _LOOK_AT[:, None]).ravel())
        g = np.asarray(g, dtype=float).reshape(_LOOK_AT.size, -1)
        own, *others = np.split(g, _LOOK_ENDS[:-1])
        # (added one node after another, whatever the number of points)
        parts = _LOOKS[0][1][:, None] * own
        whole = np.add.accumulate(parts, axis=0)[-1]
        rough = 2.0 * np.add.accumulate(parts[::2], axis=0)[-1]
        near = np.ones(upper.shape, dtype=bool)
        for (_, weight), values in zip(_LOOKS[1:], others):
            beside = np.add.accumulate(weight[:, None] * values, axis=0)[-1]
            near &= np.abs(whole - beside) <= _LOOK_NEAR * whole
        fall = np.abs(np.diff(own, axis=0)).max(axis=0)
        inside = np.any((known > 0) & (known < upper[:, None]), axis=1)
        settled = (
            (np.abs(whole - rough) <= _LOOK_ROUGH * whole)
            & near
            & (whole > _LOOK_SHARE)
            & (fall <= _LOOK_FALL)
            & ~inside
            # (an incidence so small that it is not a normal number has
            # its floor in the adaptive rule)
            & (upper > 1e-290)
        )
        return upper * whole, settled


def _in_steps(
    upper: npt.NDArray,
    survivals: Callable[[npt.NDArray], npt.NDArray],
    known: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`_incidence_points` by the adaptive rule."""
    n = upper.shape[0]
    # The absolute floor of the incidence: 1e-11 of the smallest normal
    # double (no relative accuracy is held below it), in the units of the
    # integral on u = p / F_k.
    floor = _FLOOR / upper
    with np.errstate(all="ignore"):
        # The pieces of [0, 1] in u = p / F_k between the known points
        # where g can jump or kink, each point's piece s mapped onto
        # [s, s + 1] of the rule's variable w (QUADPACK's qagp
        # breakpoints, Piessens et al. 1983). Each point keeps only its
        # own non-empty pieces, in order, as a call with it alone does.
        cut = known / upper[:, None]
        cut = np.where((cut > 0) & (cut < 1), cut, 1.0)
        knots = np.sort(
            np.concatenate([np.zeros((n, 1)), cut, np.ones((n, 1))], axis=1),
            axis=1,
        )
        width = np.diff(knots, axis=1)
        used = width > 0
        order = np.argsort(~used, axis=1, kind="stable")
        left = np.take_along_axis(knots[:, :-1], order, axis=1)
        width = np.take_along_axis(width, order, axis=1)
        pieces = used.sum(axis=1)

        def on_pieces(point: npt.NDArray, w: npt.NDArray) -> npt.NDArray:
            """g at w, for each w's point, times the piece's width."""
            s = np.minimum(np.trunc(w).astype(int), pieces[point] - 1)
            size = width[point, s]
            u = left[point, s] + (w - s) * size
            return survivals(u * upper[point]) * size

        # The adaptive rule linear in u over every piece. Each piece's
        # lowest and highest subintervals hold everything between its ends
        # and the rule's outermost nodes there (about 2e-3 of the
        # subinterval from each end): decades of p where the incidence can
        # lie (the other causes ended before the cause's mass, #1766) or a
        # steep fall just inside a piece's end (#1781). Each is taken on
        # the log of the distance from that end instead, the rule's own
        # 21-point Gauss-Kronrod sum there taken out (evaluated again, as
        # scipy's record of each subinterval's value is a cache that can
        # drop the oldest).
        every = np.arange(n)
        linear = _quad_vec_points(
            on_pieces,
            np.zeros(n),
            pieces.astype(float),
            [list(range(1, int(k))) or None for k in pieces],
            np.full(n, 1e-13),
            1e-11,
        )
        total = linear.value.copy()
        whole = np.abs(total)
        failed = linear.failed.copy()

        # The Kronrod sums to take out, and the log integrals from each
        # piece's ends, of every point at once; the point's total takes
        # them in the order a call with it alone does.
        sums: list[tuple[int, float, float]] = []
        ends_of: list[tuple[int, float, float, float]] = []
        steps: list[list[tuple[list[int], int, int]]] = [[] for _ in every]
        # (the part of each piece between its two end subintervals)
        middles: list[tuple[int, float, float]] = []
        for i in range(n):
            spans = linear.intervals[i]
            for s in range(int(pieces[i])):
                inside = [ab for ab in spans if ab[0] >= s and ab[1] <= s + 1]
                low_end = min(inside, key=lambda ab: ab[0])[1]
                high_start = max(inside, key=lambda ab: ab[1])[0]
                first = len(sums)
                if low_end > high_start:  # one subinterval: split it
                    sums.append((i, float(s), s + 1.0))
                    low_end = high_start = s + 0.5
                else:
                    sums.append((i, float(s), low_end))
                    sums.append((i, high_start, s + 1.0))
                    if high_start > low_end:
                        middles.append((i, low_end, high_start))
                a = float(left[i, s])
                b = a + float(width[i, s])
                x_low = (low_end - s) * float(width[i, s])
                x_high = (s + 1.0 - high_start) * float(width[i, s])
                from_ends = len(ends_of)
                ends_of.append((i, a, 1.0, x_low))
                ends_of.append((i, b, -1.0, x_high))
                steps[i].append(
                    (list(range(first, len(sums))), from_ends, from_ends + 1)
                )
        kronrod = _kronrod_21(
            on_pieces,
            np.array([j[0] for j in sums]),
            np.array([j[1] for j in sums], dtype=float),
            np.array([j[2] for j in sums], dtype=float),
        )
        owner = np.array([j[0] for j in ends_of])
        start = np.array([j[1] for j in ends_of])
        direction = np.array([j[2] for j in ends_of])

        def from_end(job: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
            """g at the distance x from a piece's end, inward."""
            point = owner[job]
            return survivals((start[job] + direction[job] * x) * upper[point])

        logs = _log_p_integral(
            from_end,
            np.array([j[3] for j in ends_of]),
            whole[owner],
            floor[owner],
        )
        for i in range(n):
            for sub, at_a, at_b in steps[i]:
                for j in sub:
                    total[i] = total[i] - kronrod[j]
                total[i] = total[i] + logs.value[at_a] + logs.value[at_b]
                failed[i] |= logs.failed[at_a] | logs.failed[at_b]
        _refine_small(
            on_pieces, linear, middles, logs.value, ends_of, total, floor
        )
        # Below the absolute floor an incidence is 0 (a true value below
        # it is not resolved; it was 0 before too, where it underflowed).
        out = upper * total
        out = np.where(np.abs(out) < _FLOOR, 0.0, out)
    return out, failed


def _refine_small(
    on_pieces: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    linear: _Integrals,
    middles: list[tuple[int, float, float]],
    logs: npt.NDArray,
    ends_of: list[tuple[int, float, float, float]],
    total: npt.NDArray,
    floor: npt.NDArray,
) -> None:
    """Take ``total`` (the integral on u of each point) to its own
    relative accuracy where the first pass was only held to 1e-13 in u:
    where the incidence is under a hundredth of the cause's F_k, and that
    pass's error estimate is above 1e-11 of it (#1781). The end
    subintervals stay as they are; what lies between them (``middles``)
    is integrated again from the first pass's subintervals, to 1e-11 of
    the point's incidence.

    A point whose steep integrand is resolved to rounding before that
    target stops at the integrator's limit or rounding floor with a value
    at least as good as the first pass's, so it is no failure."""
    # (1 / 8 of the target, as the integrator's own test)
    small = (total < 1e-2) & (np.array(linear.error) > 1e-11 * total / 8)
    small &= total > floor
    job = [m for m, (i, _, _) in enumerate(middles) if small[i]]
    if not job:
        return
    small &= np.isin(np.arange(total.size), [middles[m][0] for m in job])
    owner = np.array([middles[m][0] for m in job])
    again = _quad_vec_points(
        lambda k, w: on_pieces(owner[k], w),
        np.array([middles[m][1] for m in job]),
        np.array([middles[m][2] for m in job]),
        [
            [
                a
                for a, b in linear.intervals[middles[m][0]]
                if middles[m][1] < a < middles[m][2]
            ]
            for m in job
        ],
        1e-11 * total[owner],
        1e-11,
    )
    value = np.zeros_like(total)
    for k, i in enumerate(owner):
        value[i] = value[i] + again.value[k]
    for j, end in enumerate(ends_of):
        value[end[0]] = value[end[0]] + logs[j]
    total[small] = np.where(np.isfinite(value), value, total)[small]


# ``_gk21`` and ``_quad_vec_points`` below are adapted from SciPy's
# ``scipy/integrate/_quad_vec.py`` (``_quadrature_gk``, ``quad_vec`` and
# ``_subdivide_interval``), whose arithmetic and stopping rule they repeat
# step for step. That code is used under its licence:
#
#   Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
#   All rights reserved.
#
#   Redistribution and use in source and binary forms, with or without
#   modification, are permitted provided that the following conditions
#   are met:
#
#   1. Redistributions of source code must retain the above copyright
#      notice, this list of conditions and the following disclaimer.
#
#   2. Redistributions in binary form must reproduce the above
#      copyright notice, this list of conditions and the following
#      disclaimer in the documentation and/or other materials provided
#      with the distribution.
#
#   3. Neither the name of the copyright holder nor the names of its
#      contributors may be used to endorse or promote products derived
#      from this software without specific prior written permission.
#
#   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
#   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
#   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
#   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
#   OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
#   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
#   LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
#   DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
#   THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
#   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# QUADPACK's nodes and weights (Piessens et al. 1983) are in the public
# domain.

#: The integrator's limit on the subintervals of one integral (scipy's
#: ``quad_vec`` ``limit``, as #1766 set it); a test starves it.
_LIMIT = 2000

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
#: The rule's 10-point Gauss weights, for the nodes at odd positions.
_GAUSS_10_WEIGHTS = (
    0.066671344308688137593568809893332,
    0.149451349150580593145776339657697,
    0.219086362515982043995534934228163,
    0.269266719309996355091226921569469,
    0.295524224714752870173892994651338,
    0.295524224714752870173892994651338,
    0.269266719309996355091226921569469,
    0.219086362515982043995534934228163,
    0.149451349150580593145776339657697,
    0.066671344308688137593568809893332,
)
#: All 21 nodes from +1 to -1, and their weights, in scipy's order.
_GK21_NODES = np.array(
    _KRONROD_21_NODES[:-1]
    + (0.0,)
    + tuple(-x for x in reversed(_KRONROD_21_NODES[:-1]))
)
_GK21_WEIGHTS = _KRONROD_21_WEIGHTS + tuple(reversed(_KRONROD_21_WEIGHTS[:-1]))


#: The same for the pieces between two counts, as arrays.
_PIECE_NODES = _GK21_NODES
_PIECE_FINE = np.array(_GK21_WEIGHTS)
_PIECE_ROUGH = np.zeros(21)
_PIECE_ROUGH[1::2] = _GAUSS_10_WEIGHTS


def _nodes(a: npt.NDArray, b: npt.NDArray) -> tuple[Any, Any, Any]:
    """The 21 nodes on each ``[a, b]`` (one row a node), and each
    interval's centre and half-width, as scipy's rule takes them."""
    c = 0.5 * (a + b)
    h = 0.5 * (b - a)
    return c[None, :] + h[None, :] * _GK21_NODES[:, None], c, h


def _kronrod_21(
    f: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    job: npt.NDArray,
    a: npt.NDArray,
    b: npt.NDArray,
) -> npt.NDArray:
    """The 21-point Gauss-Kronrod sum of ``f`` over each ``[a, b]`` (for
    the job ``job``), in the order scipy's ``quad_vec`` takes it (nodes
    from ``+1`` to ``-1``)."""
    if job.size == 0:
        return np.zeros(0)
    x, _, h = _nodes(a, b)
    values = f(np.tile(job, 21), x.ravel()).reshape(21, -1)
    total: Any = 0.0
    for k, w in enumerate(_GK21_WEIGHTS):
        total = total + w * values[k]
    return np.asarray(total * h, dtype=float)


def _gk21(
    f: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    job: npt.NDArray,
    a: npt.NDArray,
    b: npt.NDArray,
) -> tuple[list[float], list[float], list[float]]:
    """scipy's ``_quadrature_gk21`` on each ``[a, b]`` (for the job
    ``job``), all at once: the value, its error estimate and its rounding
    error, each as scipy computes it for a one-point ``quad_vec`` (the
    error's power in Python floats, as there)."""
    x, _, h = _nodes(a, b)
    fv = f(np.tile(job, 21), x.ravel()).reshape(21, -1)
    # (np.add.accumulate adds one node after another, as scipy's loop
    # does; a sum can add them in another order)
    weights = np.array(_GK21_WEIGHTS)[:, None]
    s_k = np.add.accumulate(weights * fv, axis=0)[-1]
    s_k_abs = np.add.accumulate(weights * np.abs(fv), axis=0)[-1]
    s_g = np.add.accumulate(
        np.array(_GAUSS_10_WEIGHTS)[:, None] * fv[1::2], axis=0
    )[-1]
    y0 = s_k / 2.0
    s_k_dabs = np.add.accumulate(weights * np.abs(fv - y0), axis=0)[-1]
    raw = np.abs((s_k - s_g) * h).tolist()
    dabs = np.abs(s_k_dabs * h).tolist()
    rounding = np.abs(50 * _EPS * h * s_k_abs).tolist()
    err = []
    for e, d, r in zip(raw, dabs, rounding):
        if d != 0 and e != 0:
            e = d * min(1.0, (200 * e / d) ** 1.5)
        if r > _TINY:
            e = max(e, r)
        err.append(e)
    return (h * s_k).tolist(), err, rounding


_EPS = sys.float_info.epsilon
_TINY = sys.float_info.min


class _Integrals:
    """The integrals of a :func:`_quad_vec_points` call, one per job."""

    def __init__(
        self,
        value: npt.NDArray,
        failed: npt.NDArray,
        intervals: list,
        error: list[float],
    ) -> None:
        self.value = value
        self.error = error
        self.failed = failed
        self.intervals = intervals


def _quad_vec_points(
    f: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    a: npt.NDArray,
    b: npt.NDArray,
    points: Sequence[Sequence[float] | None],
    epsabs: npt.NDArray,
    epsrel: float,
) -> _Integrals:
    """For each job ``j``, the integral of ``f(j, w)`` over ``[a_j, b_j]``
    split at ``points[j]``, by scipy's ``quad_vec`` (``norm="max"``,
    ``limit`` :data:`_LIMIT`, Gauss-Kronrod 21) applied to the job alone:
    the same subdivisions in the same order, the same sums and the same
    stopping rule, step for step, so each job's value is the one-job
    call's, bit for bit. Only the evaluations of ``f`` are shared: at each
    step one call takes every job's new nodes.

    A job ``failed`` where the rule stopped at the limit or on a value
    that is not finite (scipy's status 1 or 3), not where it reached its
    target or the rounding floor (0 or 2). ``intervals`` are each job's
    subintervals at the end, as ``full_output`` gives them."""
    jobs = len(a)
    # The initial intervals, split at the points, as quad_vec does.
    first_job, first_a, first_b = [], [], []
    for j in range(jobs):
        lo, hi = float(a[j]), float(b[j])
        prev = lo
        for point in sorted(points[j] or ()):
            p = float(point)
            if not (lo < p < hi) or p == prev:
                continue
            first_job.append(j)
            first_a.append(prev)
            first_b.append(p)
            prev = p
        first_job.append(j)
        first_a.append(prev)
        first_b.append(hi)
    values, errors, roundings = _gk21(
        f, np.array(first_job), np.array(first_a), np.array(first_b)
    )
    total: list[float] = [0.0] * jobs
    error: list[float] = [0.0] * jobs
    rounding: list[float] = [0.0] * jobs
    heaps: list[list[tuple[float, float, float]]] = [[] for _ in range(jobs)]
    caches: list[dict[tuple[float, float], float]] = [{} for _ in range(jobs)]
    seen = [False] * jobs
    for j, x1, x2, ig, err, rnd in zip(
        first_job, first_a, first_b, values, errors, roundings
    ):
        if not seen[j]:
            seen[j] = True
            total[j], error[j], rounding[j] = ig, err, rnd
        else:
            total[j] += ig
            error[j] += err
            rounding[j] += rnd
        # (scipy's cache of values holds far more than the limit's
        # intervals: none is dropped, so none is evaluated again)
        caches[j][(x1, x2)] = ig
        heaps[j].append((-err, x1, x2))
    for heap in heaps:
        heapq.heapify(heap)
    failed = np.ones(jobs, dtype=bool)
    active = list(range(jobs))
    while active:
        plan = []
        new_job: list[int] = []
        new_a: list[float] = []
        new_b: list[float] = []
        for j in active:
            heap = heaps[j]
            if not (heap and len(heap) < _LIMIT):
                continue  # stopped at the limit: not converged
            tol = max(float(epsabs[j]), epsrel * abs(total[j]))
            popped = []
            err_sum = 0.0
            for k in range(128):  # scipy's parallel_count
                if not heap:
                    break
                if k > 0 and err_sum > error[j] - tol / 8:
                    break
                neg_old_err, x1, x2 = heapq.heappop(heap)
                old_int = caches[j].pop((x1, x2), None)
                popped.append((-neg_old_err, x1, x2, old_int))
                err_sum += -neg_old_err
            for _, x1, x2, old_int in popped:
                c = 0.5 * (x1 + x2)
                new_job += [j, j]
                new_a += [x1, c]
                new_b += [c, x2]
                if old_int is None:  # (not reached: see above)
                    new_job.append(j)
                    new_a.append(x1)
                    new_b.append(x2)
            plan.append((j, popped))
        if not plan:
            break
        values, errors, roundings = _gk21(
            f, np.array(new_job), np.array(new_a), np.array(new_b)
        )
        k = 0
        still = []
        for j, popped in plan:
            heap = heaps[j]
            for old_err, x1, x2, old_int in popped:
                c = 0.5 * (x1 + x2)
                s1, err1, round1 = values[k], errors[k], roundings[k]
                s2, err2, round2 = (
                    values[k + 1],
                    errors[k + 1],
                    roundings[k + 1],
                )
                k += 2
                if old_int is None:
                    old_int = values[k]
                    k += 1
                total[j] += s1 + s2 - old_int
                error[j] += err1 + err2 - old_err
                rounding[j] += round1 + round2
                caches[j][(x1, c)] = s1
                heapq.heappush(heap, (-err1, x1, c))
                caches[j][(c, x2)] = s2
                heapq.heappush(heap, (-err2, c, x2))
            if len(heap) >= 2:
                tol = max(float(epsabs[j]), epsrel * abs(total[j]))
                if error[j] < tol / 8:  # converged
                    failed[j] = False
                    continue
                if error[j] < rounding[j]:  # at the rounding floor
                    failed[j] = False
                    continue
            if not (np.isfinite(error[j]) and np.isfinite(rounding[j])):
                continue  # not a number: failed
            still.append(j)
        active = still
    return _Integrals(
        np.array(total, dtype=float),
        failed,
        [[(x1, x2) for _, x1, x2 in heap] for heap in heaps],
        error,
    )


#: The absolute floor of an incidence: 1e-11 of the smallest normal double.
_FLOOR = 1e-11 * np.finfo(float).tiny


def _log_p_integral(
    survivals: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    upper: npt.NDArray,
    whole: npt.NDArray,
    absolute: npt.NDArray,
) -> _Integrals:
    """The integral of ``survivals`` (g) over ``[0, upper]`` for each job,
    ``survivals(job, x)`` its g at ``x``, on the log of the variable: see
    :func:`incidence_on_probability_scale`. Each job is held to 1e-11 of
    ``whole`` (its point's whole incidence) or of its own value,
    whichever is larger, and computed exactly as a call with it alone.
    ``survivals`` is monotone in the variable. (``intervals`` of the
    result are not kept.)"""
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
    jobs = upper.shape[0]
    every = np.arange(jobs)
    if jobs == 0:
        return _Integrals(np.zeros(0), np.zeros(0, dtype=bool), [], [])
    top = upper
    smallest = np.finfo(float).smallest_subnormal
    peak = survivals(every, np.full(top.shape, smallest))
    lo = np.log(_crossing(survivals, top, peak / 2)) - 36.0
    hi = np.log(top)
    # Pieces: [X / 64, X], linear in x; below, pieces of log x at most 36
    # wide, each giving any part of it (at x < X / 64) more of its range
    # than a linear rule would (a width dv is dv / 36 of its piece,
    # against dv x / X of [0, X]). Each job's piece s is mapped onto
    # [s, s + 1] (QUADPACK's qagp breakpoints); a piece of zero width is
    # dropped.
    linear_from = hi - np.log(64.0)
    deep = np.ceil((linear_from - lo) / 36.0).astype(int)
    rows = []
    for j in range(jobs):
        cuts = linear_from[j] - 36.0 * np.arange(deep[j])
        inner = np.where((cuts > lo[j]) & (cuts < hi[j]), cuts, hi[j]) * 1.0
        knots = np.concatenate([[lo[j]], np.sort(inner), [hi[j]]])
        keep = np.r_[True, np.diff(knots) > 0]
        rows.append(knots[keep])
    pieces = np.array([r.size - 1 for r in rows])
    knots = np.full((jobs, int(pieces.max()) + 1), np.nan)
    for row, r in enumerate(rows):
        knots[row, : r.size] = r
    linear = knots[:, :-1] >= linear_from[:, None]
    ends = np.exp(knots)

    def at(job: npt.NDArray, u: npt.NDArray) -> tuple[Any, Any]:
        """p at u, and dp/du."""
        s = np.minimum(np.trunc(u).astype(int), pieces[job] - 1)
        w = u - s
        k0, k1 = knots[job, s], knots[job, s + 1]
        e0, e1 = ends[job, s], ends[job, s + 1]
        on_log = np.exp(k0 + w * (k1 - k0))
        flat = linear[job, s]
        p = np.where(flat, e0 + w * (e1 - e0), on_log)
        dp = np.where(flat, e1 - e0, on_log * (k1 - k0))
        return p, dp

    # Each job's integrand is divided by a rough value of its own
    # integral (Gauss-Legendre, 4 nodes a piece; at least the largest
    # g(p) p seen, which is no more than the integral, since
    # int_0^p g >= g(p) p), so that the integrator's one relative
    # tolerance is about that tolerance on each job.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    most = int(pieces.max())
    probe_job = np.repeat(every, 4 * most)
    probe_u = np.tile(
        (np.arange(most)[:, None] + (nodes[None, :] + 1.0) / 2).ravel(), jobs
    )
    probe_p, probe_dp = at(probe_job, probe_u)
    # (only on the pieces each job has: past them the probe is outside the
    # job's range, at a probability below 0 or above 1)
    own = probe_u < pieces[probe_job]
    probe_g = np.zeros(probe_u.shape)
    probe_g[own] = survivals(probe_job[own], probe_p[own])
    shape = (jobs, most, 4)
    probe_p, probe_dp = probe_p.reshape(shape), probe_dp.reshape(shape)
    probe_g = probe_g.reshape(shape)
    rough = np.zeros_like(upper)
    least = np.zeros_like(upper)
    # (in each job's order: piece by piece, node by node)
    for s in range(most):
        live = pieces > s
        for q, weight in enumerate(weights):
            g, p = probe_g[live, s, q], probe_p[live, s, q]
            rough[live] += weight / 2 * g * probe_dp[live, s, q]
            least[live] = np.maximum(least[live], g * p)
    scale = np.maximum(np.maximum(rough, least), whole)
    # Guards a job where g is 0 at every probe (the other causes end
    # before the cause starts): its integral is 0, and 0 / 0 would be NaN.
    scale = np.where(scale > 0, scale, 1.0)

    # The top piece, [X / 64, X] (where X / 64 is above the bottom), has
    # its own error target, at the same relative tolerance on its own
    # value, so that the pieces below do not spend the budget it needs
    # (the integrator refines the piece with the largest error estimate
    # against one tolerance for the whole range). 1e-11 of the point's
    # whole incidence, and at least its absolute floor (``absolute``), in
    # the scaled units.
    target = np.maximum(np.maximum(1e-11 * whole, absolute), _FLOOR) / scale
    part_job, part_a, part_b, part_points = [], [], [], []
    for j in range(jobs):
        last = int(pieces[j])
        for a, b in ((0, last - 1), (last - 1, last)):
            if b == a:
                continue
            part_job.append(j)
            part_a.append(float(a))
            part_b.append(float(b))
            part_points.append(list(range(a + 1, b)))
    owner = np.array(part_job)

    def scaled(part: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
        job = owner[part]
        p, dp = at(job, u)
        return survivals(job, p) * dp / scale[job]

    parts = _quad_vec_points(
        scaled,
        np.array(part_a),
        np.array(part_b),
        part_points,
        target[owner],
        1e-11,
    )
    value = np.zeros_like(upper)
    failed = np.zeros(jobs, dtype=bool)
    for m, j in enumerate(part_job):
        value[j] = value[j] + parts.value[m]
        failed[j] |= parts.failed[m]
    floor = np.exp(lo)
    below = floor * (peak + survivals(every, floor)) / 2
    return _Integrals(scale * value + below, failed, [], [])


def _crossing(
    survivals: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    top: npt.NDArray,
    level: npt.NDArray,
) -> npt.NDArray:
    """For each job, ``top`` where ``survivals`` (non-increasing) is at
    least ``level`` there; elsewhere a probability ``p`` in ``(0, top)``
    with ``survivals(p) >= level`` and ``survivals(p (1 + 1e-6)) < level``
    (or the smallest positive double, where it is below ``level`` even
    there). Bisection on ``log p``, each job until its own bracket is
    narrow enough, as a call with it alone: it only sets where the range
    starts, so to 1e-6 is ample."""
    every = np.arange(top.shape[0])
    below = survivals(every, top) < level
    if not below.any():
        return top
    job = every[below]

    def under(which: npt.NDArray, log_p: npt.NDArray) -> npt.NDArray:
        return survivals(job[which], np.exp(log_p)) < level[job[which]]

    hi = np.log(top[below])
    lo = np.full(hi.shape, np.log(np.finfo(float).smallest_subnormal))
    # Invariant: g(exp(lo)) >= level > g(exp(hi)), or lo the floor.
    lo_under = under(np.arange(job.size), lo)
    going = (hi - lo > 1e-6) & ~lo_under
    while going.any():
        which = np.flatnonzero(going)
        mid = (hi[which] + lo[which]) / 2
        at_mid = under(which, mid)
        hi[which] = np.where(at_mid, mid, hi[which])
        lo[which] = np.where(at_mid, lo[which], mid)
        going[which] = hi[which] - lo[which] > 1e-6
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
