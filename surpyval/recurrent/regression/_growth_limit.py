r"""Whether a proportional intensity model with a growth model as its baseline
has a best fit, or runs off to the model's limit.

``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects`` have the rate
``h(t) exp(alpha + s z(t))`` with a free level ``alpha`` and a shape ``s >
0``: ``z = -t`` and ``h = 1`` or ``t``, or ``z = -t^2 / 2`` and ``h = t``. As
``s`` falls to 0 the rate tends to ``h(t) exp(alpha)``, a process that is none
of the model's. With covariates ``Z`` the rate is that times ``exp(beta'Z)``.

**Theorem.** *Let every event have a known time, at the end of a stretch
watched of positive length, and let the limiting process ``h(t) exp(alpha +
beta'Z)`` have a best fit to the data. There is a best fit of the model if and
only if the slope in* ``s`` *of the log-likelihood, at the best fit of the
limiting process, is above 0. It is the only one, but for combinations of the
covariates that are the same in every stretch watched.*

*Proof.* For every real ``s`` the log-likelihood is ::

    l = sum over events of [log h(x) + alpha + s z(x) + beta'Z]
        - sum over the stretches of the integral of
          h(t) exp(alpha + s z(t) + beta'Z)

a linear function less integrals of exponentials of linear ones: concave in
``(alpha, s, beta)``. Along a direction ``(da, ds, dbeta)`` with ``ds != 0``
the exponent changes at all times of a stretch but one at most, as ``z`` is
nowhere level, so there ``l`` is strictly concave. Let ``g(s)`` be the
greatest ``l`` over ``alpha`` and ``beta`` at ``s``: it is concave, and
``g(0)`` is the value of the best limiting process. The slope of ``l`` in
``s`` there, ``D``, is that of a tangent plane that is level in ``alpha`` and
``beta``, so ``l <= g(0) + s D`` everywhere.

*If* ``D <= 0``: ``l <= g(0)`` for every ``s > 0``. And ``l`` comes as near to
``g(0)`` as one likes, as ``s`` falls to 0 with the best ``alpha`` and
``beta`` of the limit. If some point with ``s > 0`` had ``l = g(0)``, then on
the way to it from the best limiting process, along which ``ds != 0``, a
strictly concave ``l`` would be above ``g(0)``, which it is not. So the least
upper bound is not reached.

*If* ``D > 0``: some points with ``s > 0`` have ``l > g(0)``. Take a direction
along which ``l`` does not go to minus infinity. Then ``da + ds z(t) +
dbeta'Z`` is not above 0 anywhere watched (an integral would grow as an
exponential), so not at an event, and not below 0 at an event either. An event
ends a stretch of its own item, and earlier in it, for ``ds > 0``, ``z`` is
higher and the sum above 0. So ``ds <= 0``. If ``ds = 0`` the direction is one
of the limiting process: as that has a best fit, the exponent is 0 all over
what was watched, and nothing changes. So from a point with ``s > 0`` and ``l
> g(0)`` every direction with ``ds >= 0`` that changes anything leads to minus
infinity. The points with ``s >= 0`` and ``l`` at least that are then closed
and bounded (but for the directions that change nothing), and ``l`` has a
highest value on them. It is above ``g(0)``, so ``s > 0``. By strict concavity
there is one ``s``, and at it one rate for every item. QED.

**Theorem 2.** *Let every item be watched over the same stretch ``W``, with
covariates that do not change, and the events have known times or be counted
over intervals. Then the covariates and the shape* ``s`` *are decided each by
itself, for any baseline ``exp(alpha) g_s(t)``. Where the model without
covariates has no best fit to the events of all items together, the model with
covariates has none.*

*Proof.* With ``N`` events, and ``alpha`` at its best, the log-likelihood is a
constant plus ``B(beta) + P(s)``, where ::

    B = sum over events of beta'Z - N log(sum over items of exp(beta'Z))
    P = sum over events of log g_s(x), or of the log of the integral of g_s
        over the interval that it was counted in,
        - N log(the integral of g_s over W)

and ``P`` is the same function without covariates. If it has no highest value,
every ``(s, beta)`` is beaten by one with the same ``beta``. QED.

For the three models above ``P`` is strictly concave (Lemma 3 of the page on
the growth models has the counts), so its slope at the limit, the failures'
mean time (or square of it) against the limit's, decides that end. At the
other ``P`` rises for ever if every event was counted in the first interval
watched.

**Theorem 3.** *(MusaOkumoto,* ``g_s = 1 / (1 + s t)``, ``s > 0``.*) Let the
hypotheses of Theorem 2 hold, with known times ``x``, and* ``W`` *from ``a`` to
``b``. If for every ``y`` in* ``(a, b]`` *the mean of* ``max(y - x, 0)`` *over
the events is at most* ``(y - a)^2 / (2 (b - a))``, *its mean over a time drawn
evenly from ``W``, there is no best fit.*

*Proof.* ``log(1 + s t)`` rises with ``t`` and is concave, so on ``W`` it is a
constant plus a mix, with weights not below 0, of the functions ``min(t, y) = y
- max(y - t, 0)`` for ``y`` in ``(a, b]``. So its mean over the events is at
least its mean ``E`` over ``W``. By Jensen's inequality ``E[log(1 + s t)] >
-log E[1 / (1 + s t)]``, strictly, as ``t`` is not constant. Together ``P(s) =
-sum log(1 + s x) - N log E[1 / (1 + s t)] - N log(b - a)`` is below ``-N
log(b - a) = P(0)``. Theorem 2. QED.

At ``y = b`` the condition says that the failures' mean time is not before the
middle. It is enough and not exact. Between two failures the difference is a
line less a parabola, highest where the slopes agree.

Where the limiting process has no best fit, a covariate separates, and that is
refused for itself (:mod:`._separation`). Without covariates ``D > 0`` says
that the failures' mean time is before the one that the limit gives them.

*In the code* the limit's fit is a Poisson regression, solved by Newton's
method, and the sign of ``D`` is taken as known where ``D`` is beyond an
allowance for what is left of the score and for rounding. That is an estimate
of the error and no bound on it. A tie within it is not decided: the fit is
made, and compared with the limit. (An event at the first instant that its
item was watched, which Theorem 1 leaves out, is refused with the data.)

**What this does not settle.** A tie; counts over intervals where the items
were watched over different stretches (the log of an integral is convex in
``s``), a frailty, ``MusaOkumoto`` but for Theorem 3 and ``InflectionS``,
whose log-likelihoods are not concave, and right truncation. There the fit is
made, and compared with the limit after (:func:`stopped_at_a_limit`): where it
is no better the model says so with a warning, which is what the search found
and no proof.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.parametric._no_best_fit import (
    LIMIT_MARGIN,
    exact_history,
)
from surpyval.recurrent.parametric.software_growth import limit_centroids
from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.no_maximum import warn_no_maximum

#: A slope of the log-likelihood in the shape, per event and in the spread
#: of what the shape multiplies, that is a tie: the rounding of the times
#: (and of their logs). A maximum so near the edge has a shape of that order.
_TIE = 1e-13
#: The ends of what was watched, in a data split
_ENDS = ("x_o", "x_right", "x_left", "x_i_r")


def slope_from(
    v: npt.NDArray,
    span: npt.NDArray,
    moment: npt.NDArray,
    Z: npt.NDArray,
    Z_events: npt.NDArray,
) -> tuple[float, float, float] | None:
    """The slope of the log-likelihood in ``s`` at ``s = 0``, for the rate
    ``h(t) exp(alpha + s z(t) + beta'Z)`` with the best ``alpha`` and ``beta``
    there; what is left of its error; and how large a slope is a tie, by the
    rounding of the times. ``v`` is ``z`` at the events, and ``span`` and
    ``moment`` are the integrals of ``h`` and of ``h z`` over each stretch. At
    ``s = 0`` that is a Poisson regression of the events on the spans; ``None``
    where it is not solved."""
    middle, spread = Z.mean(axis=0), Z.std(axis=0)
    varies = spread > 0
    X = np.column_stack(
        [np.ones(len(Z)), (Z - middle)[:, varies] / spread[varies]]
    )
    at = np.column_stack(
        [np.ones(len(v)), (Z_events - middle)[:, varies] / spread[varies]]
    )
    # (a full set of columns: a combination of the others changes nothing)
    _, held, V = finite_svd(X, full_matrices=False)
    basis = V[held > 1e-10 * held[0]].T
    X, at = X @ basis, at @ basis
    theta = finite_lstsq(
        X, np.full(len(X), np.log(v.size / span.sum())), rcond=None
    )[0]
    seen = at.sum(axis=0)
    for _ in range(200):
        rate = np.exp(X @ theta) * span
        score = seen - X.T @ rate
        information = (X.T * rate) @ X
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            return None
        # (a rate that jumps more than e**2 is stepped towards)
        theta = theta + step / max(1.0, 0.5 * float(np.max(np.abs(X @ step))))
        if np.max(np.abs(X @ step)) < 1e-13:
            break
    rate = np.exp(X @ theta)
    slope = float(v.sum() - rate @ moment)
    # How far off the best rate can still be, and what it is worth
    score = seen - X.T @ (rate * span)
    off = finite_lstsq((X.T * (rate * span)) @ X, score, rcond=None)[0]
    error = 10.0 * abs(float((X.T @ (rate * moment)) @ off))
    widest = float(np.max(np.abs(moment / span)))
    return slope, error, _TIE * v.size * widest


def _sign(slope: float, allowed: float) -> bool | None:
    """Whether ``slope`` is above 0; ``None`` where it is within ``allowed`` of
    it, or no number."""
    if not abs(slope) > allowed:
        return None
    return slope > 0


def rises_from_the_limit(dist: Any, watched: Any) -> bool | None:
    """Whether the log-likelihood of the growth model ``dist`` with covariates
    rises from its best limiting process, on ``watched`` data
    (``_separation.Watched``) with every event at a known time. By the first
    theorem there is a best fit exactly where it does. ``None`` where it
    cannot be told."""
    p, m = dist._limit_power, dist._limit_moment
    clock = getattr(dist, "_curve_times", None)
    start, end, events = watched.start, watched.end, watched.events
    if clock is not None:
        start, end, events = clock(start), clock(end), clock(events)
    some = end > start
    if not some.any():
        return None
    start, end = start[some], end[some]
    last = float(end.max())
    w, y, x = start / last, end / last, events / last
    span = (y**p - w**p) / p
    moment = -(y ** (p + m) - w ** (p + m)) / (p + m)
    found = slope_from(
        -(x**m), span, moment, watched.Z[some], watched.Z_events
    )
    return None if found is None else _sign(found[0], found[1] + found[2])


def settled(dist: Any, watched: Any) -> str | None:
    """What the theorems say of the baseline ``dist`` with covariates, on
    ``watched`` data that no covariate separates: ``"best"``, there is a best
    fit; ``"limit"``, there is none, as the likelihood rises to the limit of
    the growth model; or ``"first"``, there is none, as every event was
    counted in the first interval watched. ``None`` where they do not tell
    (of any other baseline too)."""
    line = bool(
        getattr(dist, "_mean_time_decides", False)
        and getattr(dist, "_limit_power", None) is not None
    )
    said = {True: "best", False: "limit", None: None}
    if watched.same is None:
        exact = line and watched.exact
        return said[rises_from_the_limit(dist, watched)] if exact else None
    if not hasattr(dist, "_near_limits"):
        return None
    s = dist._on_clock(watched.same)
    if dist._likelihood_edge(s) == "first":
        return "first"
    if line:
        m = dist._limit_moment
        seen, limit = limit_centroids(s, dist._limit_power, m)
        last = max(float(np.max(s[k], initial=0.0)) for k in _ENDS)
        return said[_sign(limit - seen, _TIE * last**m)]
    history = exact_history(s)
    if getattr(dist, "_excess_decides", False) and history is not None:
        start, end, events = history
        if _no_less_late(events, float(start.min()), float(end.max())):
            return "limit"
    return None


def _no_less_late(x: npt.NDArray, a: float, b: float) -> bool:
    """The condition of Theorem 3, for failures at ``x`` of items watched from
    ``a`` to ``b``."""
    x = (np.sort(x) - a) / (b - a)
    N = x.size
    low, high = x, np.append(x[1:], 1.0)
    before = np.arange(1, N + 1)
    # (from one failure to the next, with so many before)
    y = np.clip(before / N, low, high)
    excess = (before * y - np.cumsum(x)) / N - 0.5 * y**2
    # (a tie is not told from the rounding of the times)
    return bool(np.all(excess < -_TIE))


def stopped_at_a_limit(
    dist: Any,
    neg_ll: Callable[[npt.NDArray], Any],
    params: npt.NDArray,
    data: Any,
    what: str,
    watched: Any = None,
) -> bool:
    """Whether a search over the growth model ``dist`` ended no higher than a
    limit of the model, with a warning where it did. ``params`` are all the
    model's, the baseline's first; the rest are kept as the baseline goes
    towards each limit, with the events that it expects by the end held.
    ``data`` are the recurrent data, or the rows of a ``fit_tvc``. Where they
    settle by the theorem that there is a best fit (``watched``, of a fit
    without frailty), the search is not doubted."""
    if watched is not None and settled(dist, watched) == "best":
        return False
    near = getattr(dist, "_near_limits", None)
    if near is None:
        return False
    k = len(dist.parameter_names)
    start, end = _ends_watched(data)
    with np.errstate(all="ignore"):
        here = float(neg_ll(params))
        for name, limit in near(params[:k], start, end):
            there = float(neg_ll(np.r_[limit, params[k:]]))
            if there <= here + LIMIT_MARGIN:
                break
        else:
            return False
    warn_no_maximum(
        f"the search of the {what} found nothing likelier than a limit of "
        f"the {dist.name} baseline that none of its curves reaches, "
        f"{name}. That is what the search found and no proof: "
        "the likelihood can have a peak elsewhere",
        "The reported parameters are only where the search stopped, and "
        "their standard errors and bounds mean nothing",
        "fit an HPP, CrowAMSAA or CoxLewis baseline and compare them with "
        "aic(); or test for longer",
    )
    return True


def _ends_watched(data: Any) -> tuple[float, float]:
    """The first time that any item was watched, and the last."""
    if isinstance(data, dict):
        return float(np.min(data["xl"])), float(np.max(data["xr"]))
    s = data.split_for_nhpp_likelihood()
    starts = [s[k] for k in ("x_o_prev", "x_right_prev", "x_left_prev")]
    ends = [s[k] for k in _ENDS]
    return (
        float(np.min(np.concatenate([*starts, s["x_i_l"]]))),
        float(np.max(np.concatenate(ends))),
    )
