r"""Whether an excess hazard likelihood has a highest point, and whether a fit
is it.

With the coefficients held the log-likelihood is a sum over the intervals of

.. math::
    \ell_k(\lambda) = \sum_{\text{events in } k} n_i \log(p_i + \lambda r_i)
    - \lambda \sum_i n_i D_{ik} r_i , \qquad r_i = e^{\beta' Z_i},

``p`` the population's rate at the event and ``D`` the time watched in the
interval (and a constant). Each is concave in its own rate. So the highest
value ``P(beta)`` at any coefficients is known, with rates best at 0 where
``sum n_i r_i / p_i`` over the interval's events is no more than ``sum n_i
D_ik r_i``. In the coefficients it need not be concave: ``log(p + e^eta)`` is
convex in ``eta``, and there can be two peaks.

**Rates of their own** (:func:`separate`). With no covariates, or with one
interval and covariates that only name groups, each interval (or group) has a
rate ``h`` that no other shares, and the log-likelihood is a sum of concave
functions of one number each. Let ``s = sum n_i / p_i - T`` be a cell's slope
at ``h = 0``, ``T`` its time watched. Its best rate is 0 where ``s <= 0``, and
otherwise the one root of its slope: above 0, and finite, as the slope is at
most (its events) / ``h - T``.

- No covariates: the best answer exists always, a rate of 0 included.
- Groups, every best rate above 0: it exists, as the rates of the groups give
  back ``lambda`` and ``beta``.
- Groups, every best rate 0: it is ``lambda = 0``, where no coefficient has an
  effect (:func:`no_excess`).
- Groups, some at 0 and some above: no ``lambda e^{beta'Z}`` is 0 in one group
  and not in another, and the best rates are the only best ones, as each
  concave function has one highest point (its slope falls, strictly where
  there are events, and is ``-T < 0`` where there are none). So there is no
  best answer: :func:`separated` finds it, and the fit is refused.

**Any covariates, no excess** (:func:`no_excess`). If the slope at 0 of every
interval and every distinct row of covariates is at most 0, then so is every
``sum r_i (n_i / p_i - n_i D_ik)``, whatever the coefficients, and every rate
is best at 0.

**Concave data** (:func:`concave`, :func:`ceiling_of`). Where every event has
``p = 0`` or ``p D >= 1``, each interval's part is concave in ``(log lambda_k,
beta)`` together. Its highest value over ``log lambda_k`` is then concave in
``beta``, the limit at a rate of 0 included, and the whole, with those rates at
their best, is a concave function ``Q`` of the other log rates and ``beta``.
An interval is best at 0 at a ``beta`` exactly where its slope there, ``sum n_i
r_i / p_i - sum n_i D_ik r_i``, is not above 0; where that holds of every
interval the fit has at 0, ``Q`` is the log-likelihood of the others and a
constant. So its tangent planes at such points lie above ``Q`` everywhere, and
give the ceiling. (That an interval is best at 0 at the fit alone proves
nothing: its events have to be concave too. An interval best at 0 whatever the
coefficients adds a constant to ``Q``, and its events are asked nothing.)

**Covariates that separate** (:func:`separated`). Take the units of one row of
covariates in one interval together. If their slope at a rate of 0 is not above
0, their part of the log-likelihood falls as their excess hazard rises, from
any value. So let a direction of the log rates and coefficients move no such
group with a slope above 0, and none of the others up. Going along it never
lowers the log-likelihood. Suppose too that in some interval every group moves
down or has a slope above 0, with one of each kind. A best answer has a rate
above 0 there: at 0 the log-likelihood would rise by a rate just above it far
enough along. And with it above 0, a step along the direction raises the
log-likelihood, as the group that moves down has a slope below 0 and time
watched. So there is no best answer. (Intervals whose rate is best at 0
whatever the coefficients take no part.)

**One covariate** (:class:`OneCovariate`). ``P`` is a function of one number:

1. *A ceiling over an interval* ``b0 - h`` to ``b0 + h``. At each ``lambda``
   the terms of the events are convex in ``b``, and ``-e^{b z}`` lies below its
   tangent at ``b0``. What the two make is convex in ``b``, so highest at an
   end, and there it is concave in each ``lambda_k``. ``lambda_k`` can take in
   a multiple ``e^{b m}``, so that the covariate is measured from the mean of
   it over the time watched and the tangent is level.
2. *A ceiling past* ``B``. Measure the covariate in each interval from its
   largest value ``z*`` among the units watched there. Every other ``r`` is at
   most its value at ``B``, and leaving out the others' time only raises it.
3. *The limit* as ``b`` grows is ``P`` of the units at ``z*`` alone, plus the
   logs of the population's rates at the other events. As ``log(p + u) <=
   log p + u / p``, ``P`` is not above it from any ``B`` on where the slopes at
   0 of the lower values of ``z``, weighted by their ``r``, add to no more than
   0.

A best answer exists where the fit is above both limits. It does not where
``P`` is below the higher of them everywhere.

Each highest value over a rate is bounded, not searched for: ``log(p + u) <=
log c + (p + u) / c - 1`` for any ``c > 0``, and the ``c`` are scaled until the
slope in the rate is not above 0 (:func:`_highest`). What rounding can do to
the sums is added.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    ceiling,
    inverse_root,
    not_below_rounding,
)
from surpyval.utils.no_maximum import AT_A_MAXIMUM
from surpyval.utils.no_maximum_proof import Model, prove, rows_of

#: The page with the proofs, and the theorems of the line of one coefficient
PAGE = "proofs/additive_distributional"
_LINE = "E6, E7 and E8"
#: The rounding allowed for in a sum, as a share of its terms' sizes.
_ROUNDING = 64.0 * float(np.finfo(float).eps)
#: How far a slope at a rate of 0 has to be from 0, as a share of its terms, to
#: say which side it is on.
_CLEAR = 1e-9
#: The most intervals looked at before giving up.
_MOST = 4000
#: The most intervals looked at together.
_AT_ONCE = 64
#: The most numbers in one array of them.
_LARGEST = 2_000_000


class Cells(NamedTuple):
    """The best rates of cells that share none."""

    #: Each cell's best rate, and its slope at a rate of 0 as -1, 0 (not told
    #: apart from 0) or 1.
    rates: npt.NDArray
    side: npt.NDArray
    #: The most that the log-likelihood at ``rates`` can be below its highest.
    short: float


def _slopes_at_0(
    p: npt.NDArray, n: npt.NDArray, of: npt.NDArray, T: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The slope in its rate at 0 of each of ``T.size`` cells, and on which
    side of 0 it is, clear of rounding. ``p`` and ``n`` are the population's
    rates and the counts of the events, each in the cell ``of``."""
    with np.errstate(divide="ignore"):
        up = np.bincount(of, weights=n / p, minlength=T.size)
    slope = up - T
    clear = _CLEAR * (up + T)
    with np.errstate(invalid="ignore"):
        side = np.where(slope > clear, 1, np.where(slope < -clear, -1, 0))
    return slope, np.where(np.isinf(up), 1, side)


def cells(
    p: npt.NDArray, n: npt.NDArray, of: npt.NDArray, T: npt.NDArray
) -> Cells:
    """The best rate of each cell, on its own (the module's first part)."""
    _, side = _slopes_at_0(p, n, of, T)
    rates, short = np.zeros(T.size), 0.0
    for j in range(T.size):
        if side[j] < 0:
            continue
        pj, nj = p[of == j], n[of == j]

        def slope(h: float, pj: Any = pj, nj: Any = nj, j: int = j) -> Any:
            part = nj / (pj + h)
            size = float(part.sum()) + T[j]
            return float(part.sum()) - T[j], _ROUNDING * size, part

        if side[j] == 0:
            # (best at 0, or so near it that nothing is lost: the slope only
            # falls, and is 0 by the time that it has come down by this much)
            rise = _CLEAR * 2 * T[j]
            bend = float(np.sum(nj / pj**2))
            short += rise**2 / bend if bend > 0 else 0.0
            continue
        # The slope is at most (events) / h - T, and falls as h rises
        low, high = 0.0, float(nj.sum()) / T[j]
        h = high
        for _ in range(200):
            g, _, part = slope(h)
            if g > 0:
                low = h
            else:
                high = h
            step = h + g / float(np.sum(part / (pj + h)))
            new = step if low < step < high else 0.5 * (low + high)
            if abs(new - h) <= 4e-16 * h:
                break
            h = new
        rates[j] = h
        # By concavity the highest point is within the bracket, and the rise
        # to it at most the slope here times the way there
        for width in (1e-12, 1e-9, 1e-6, 1e-3):
            (g, e, _), (a, ea, _), (b, eb, _) = (
                slope(h * f) for f in (1.0, 1.0 - width, 1.0 + width)
            )
            if a > ea and b < -eb:
                short += (abs(g) + e) * h * width
                break
        else:
            short = np.inf
    return Cells(rates, side, short)


class Separate(NamedTuple):
    """An excess hazard likelihood whose rates share nothing."""

    #: What :func:`cells` found, a cell to an interval, or to a group.
    found: Cells
    #: The distinct rows of the covariates, one to a cell; ``None`` where the
    #: cells are intervals.
    groups: "npt.NDArray | None"

    @property
    def exists(self) -> "bool | None":
        """Whether there is a best answer; ``None`` where some group has more
        events than expected, and the slope of another at a rate of 0 is not
        told apart from 0: at exactly 0 its best rate is 0, and there is
        none."""
        if self.groups is None:
            return True
        side = self.found.side
        if not (side > 0).any():
            return True
        return None if (side == 0).any() else not (side < 0).any()


def separate(problem: Any) -> "Separate | None":
    """The fit as rates that share nothing, where it is that."""
    event = problem.event > 0
    p, n = problem.lam_P[event], problem.n[event]
    if np.any(problem.D.sum(axis=1)[event] == 0):
        # (an event at once: no rate is high enough)
        return None
    if problem.Z.shape[1] == 0:
        found = cells(p, n, problem.k[event], problem.at_risk)
        return Separate(found, None)
    if problem.K > 1:
        return None
    groups, of = _groups(problem.Z)
    if len(groups) != groups.shape[1] + 1:
        return None
    design = np.column_stack([np.ones(len(groups)), groups])
    size = np.max(np.abs(design), axis=0)
    if not np.linalg.cond(design / size) < 1e8:
        return None
    T = np.bincount(of, weights=problem.n * problem.D[:, 0])
    return Separate(cells(p, n, of[event], T), groups)


def _groups(Z: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    rows, of = np.unique(Z, axis=0, return_inverse=True)
    return rows, np.asarray(of).reshape(-1)


def parameters(rates: npt.NDArray, groups: npt.NDArray) -> npt.NDArray:
    """The baseline's log rate and the coefficients that give each of the
    ``groups`` its own of ``rates``, all above 0."""
    middle = groups.mean(axis=0)
    size = np.max(np.abs(groups - middle), axis=0)
    design = np.column_stack([np.ones(len(groups)), (groups - middle) / size])
    found = np.linalg.solve(design, np.log(rates))
    beta = found[1:] / size
    return np.concatenate([[found[0] - middle @ beta], beta])


def _table(problem: Any) -> tuple[npt.NDArray, ...]:
    """The distinct rows of the covariates, the group of each unit, and by
    interval and group the time watched and the side of 0 on which the slope
    at a rate of 0 is."""
    event = problem.event > 0
    groups, of = _groups(problem.Z)
    K, G = problem.K, len(groups)
    T = np.zeros((K, G))
    for k in range(K):
        spent = problem.n * problem.D[:, k]
        T[k] = np.bincount(of, weights=spent, minlength=G)
    at = problem.k[event] * G + of[event]
    _, side = _slopes_at_0(
        problem.lam_P[event], problem.n[event], at, T.ravel()
    )
    return groups, of, T, side.reshape(K, G)


def no_excess(problem: Any) -> npt.NDArray:
    """Which intervals have a best rate of 0 whatever the coefficients: those
    in which no row of covariates has more events, each weighted by one over
    the population's rate, than time watched.

    A row whose two sums are not told apart counts as one with no more: an
    excess there could add ``(2 _CLEAR T)^2 / sum(n / p^2)`` at most, less than
    ``1e-17`` an event."""
    side = _table(problem)[3]
    return np.all(side <= 0, axis=1)


class Separated(NamedTuple):
    """Data proven to have no best answer."""

    proof: Any
    rows: Any
    #: How many columns of the rows are intervals, before the covariates.
    intervals: int


def separated(problem: Any, gone: npt.NDArray) -> "Separated | None":
    """Whether the covariates leave the likelihood without a highest point (the
    module's second part), with the intervals ``gone`` left out."""
    if gone.all() or not problem.Z.shape[1]:
        return None
    groups, _, T, side = _table(problem)
    live = np.flatnonzero(~gone)
    k, g = np.nonzero(T[live] > 0)
    # (a slope not told apart from 0 is held still too, and shows no excess)
    still, more = side[live][k, g] >= 0, side[live][k, g] > 0
    intervals = (k[:, None] == np.arange(1, live.size)).astype(float)
    rows = rows_of(
        np.ones(k.size),
        np.where(still, 1.0, np.inf),
        np.column_stack([intervals, groups[g]]),
    )
    proof = prove(rows, Model(True, spread=False))
    if proof.along is None:
        return None
    move = rows.Z @ proof.along[2:] + proof.along[0]
    falls = move < -_CLEAR * float(np.max(np.abs(move)))
    for j in range(live.size):
        here = k == j
        if (
            np.any(here & falls)
            and np.any(here & more)
            and np.all((falls | still)[here])
        ):
            return Separated(proof, rows, live.size - 1)
    return None


def concave(problem: Any) -> bool:
    """Whether each unit's part of the log-likelihood is concave in its log
    excess hazard, ``log(p + e^eta) - D e^eta`` at an event: its second
    derivative is ``e^eta (p / (p + e^eta)^2 - D)``, never above 0 if ``p`` is
    0 or ``p D >= 1``. The log-likelihood is then concave in the log rates and
    the coefficients together."""
    event = problem.event > 0
    p = problem.lam_P[event]
    D = problem.D[event, problem.k[event]]
    return bool(np.all((p == 0) | (p * D >= 1.0 + _ROUNDING)))


def slopes_at_0(problem: Any, gamma: npt.NDArray) -> npt.NDArray:
    """On which side of 0 the slope of the log-likelihood in each interval's
    rate is at a rate of 0, at the coefficients ``gamma`` (of ``problem.Zs``):
    -1, 0 (not told apart from 0) or 1."""
    event = problem.event > 0
    risk = problem.n * _shares(problem.Zs @ gamma)
    return _slopes_at_0(
        problem.lam_P[event], risk[event], problem.k[event], risk @ problem.D
    )[1]


def _shares(score: npt.NDArray) -> npt.NDArray:
    """``exp(score)`` with the largest 1."""
    return np.exp(score - np.max(score, initial=-np.inf))


def ceiling_of(
    neg_ll: Any,
    jac: Any,
    hess: Any,
    x: npt.NDArray,
    inside: Any = lambda v: True,
) -> "float | None":
    """The most that a concave log-likelihood can be above its value at
    ``x``. ``inside`` says at which points ``neg_ll`` is minus that
    log-likelihood: the planes are laid at such points alone."""
    with np.errstate(all="ignore"):
        S = inverse_root(hess(x))
        if S is None:
            return None
        gap = ceiling(lambda v: -np.asarray(jac(v)), x, S, inside)
    return None if gap is None else not_below_rounding(gap, float(neg_ll(x)))


def _best_rates(
    p: npt.NDArray, a: npt.NDArray, n: npt.NDArray, T: npt.NDArray
) -> npt.NDArray:
    """Close to where ``sum n log(p + u a) - u T`` is highest over ``u >= 0``,
    a row of ``a`` at a time."""
    # Newton's method on the slope, kept where it is defined. In 1 / u the
    # slope of a sum of n a / (p + u a) is nearly level: a few steps do
    u = float(n.sum()) / T
    with np.errstate(all="ignore"):
        for _ in range(12):
            part = a / (p + u[:, None] * a)
            g = part @ n - T
            step = g / (part**2 @ n)
            new = np.where(step > -u, u + step, 0.25 * u)
            still = np.abs(new - u) <= 1e-13 * u
            u = np.where(np.isfinite(new), new, u)
            if still.all():
                break
    return u


def _highest(
    p: npt.NDArray,
    a: npt.NDArray,
    n: npt.NDArray,
    T: npt.NDArray,
    loose: float = 1.0,
) -> npt.NDArray:
    """No less than the highest ``sum n log(p + u a) - u T`` over ``u >= 0``,
    a row of ``a`` (and entry of ``T``, above 0) at a time. ``a`` is out by
    ``loose`` roundings at most.

    For any ``c > 0``, ``log(p + u a) <= log c + (p + u a) / c - 1``. With
    ``c`` of ``p + u a`` at some ``u``, times ``s >= 1`` where that is what
    makes ``sum n a / c <= T``, the bound falls in ``u``: it is highest at 0.
    """
    events = float(n.sum())
    if not events:
        return np.zeros(len(a))
    u = _best_rates(p, a, n, T)
    with np.errstate(all="ignore"):
        # (at 0 the c are the population's own rates, where they are above 0)
        u = np.where(u > 1e-300, u, 0.0)
        c = p + u[:, None] * a
        rate = (a / c) @ n
        s = np.maximum(1.0, rate / T * (1.0 + _ROUNDING * loose))
        logs = np.log(c)
        top = logs @ n + events * np.log(s) + (p / c) @ n / s - events
        size = np.abs(logs) @ n + events * (2.0 * loose + np.abs(np.log(s)))
    top = top + _ROUNDING * size
    return np.where(np.isfinite(top), top, np.inf)


class Verdict(NamedTuple):
    """What is proven of a fit."""

    #: Whether there is a best answer; ``None`` where that is not known.
    exists: "bool | None"
    #: The most that the fit can be below the best, where it is proven that
    #: there is one and that it is within ``PROVEN_WITHIN``.
    gap: "float | None"
    #: Why, or what is missing, in words.
    reason: str


class Look(NamedTuple):
    """The log-likelihood at some coefficients, its rates near their best."""

    levels: npt.NDArray
    #: The log rates in the units of ``problem.to_search``, ``-inf`` for one
    #: best at 0: a row to each row of coefficients.
    log_rates: npt.NDArray


def look(problem: Any, gammas: npt.NDArray) -> Look:
    """The log-likelihood at each row of ``gammas``, coefficients of
    ``problem.Zs``. Each level is one that some rates have, so never above the
    highest."""
    event = problem.event > 0
    levels = np.full(len(gammas), -float(problem.n @ problem.H_P))
    rates = np.full((len(gammas), problem.K), -np.inf)
    at_once = max(1, _LARGEST // max(1, problem.n.size))
    for first in range(0, len(gammas), at_once):
        now = slice(first, first + at_once)
        score = gammas[now] @ problem.Zs.T
        for k in range(problem.K):
            here = event & (problem.k == k)
            watched = problem.D[:, k] > 0
            shift = score[:, watched].max(axis=1)
            r = np.exp(score[:, watched] - shift[:, None])
            T = r @ (problem.n * problem.D[:, k])[watched]
            p, n = problem.lam_P[here], problem.n[here]
            if not n.size:
                continue
            a = np.exp(score[:, here] - shift[:, None])
            u = _best_rates(p, a, n, T)
            with np.errstate(all="ignore"):
                at_u = np.log(p + u[:, None] * a) @ n - u * T
                at_0 = float(np.log(p) @ n)
                better = at_u > at_0
                levels[now] += np.where(better, at_u, at_0)
                rates[now, k] = np.where(better, np.log(u) - shift, -np.inf)
    return Look(levels, rates)


#: How far off each coefficient is looked at, in units of its covariate's
#: spread.
_OFF = np.array(
    [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 32.0]
)


class Elsewhere(NamedTuple):
    """Coefficients at which the log-likelihood is higher than at a fit."""

    gamma: npt.NDArray
    log_rates: npt.NDArray
    level: float
    #: Whether it is no peak, but where the look ended.
    far: bool


def elsewhere(
    problem: Any, gamma: npt.NDArray, level: float
) -> "Elsewhere | None":
    """The highest peak found on a look along each coefficient, from the
    coefficients ``gamma`` of a fit and from 0, where it is higher than the
    fit's ``level``; else a higher point where the look ended (``far``), and
    ``None`` where there is neither. It proves nothing: it is where to search
    again."""
    size = gamma.size
    if not size:
        return None
    steps = np.concatenate([-_OFF[::-1], [0.0], _OFF])
    lines = [np.zeros(size)]
    if size > 1 and np.any(gamma != 0):
        lines.append(gamma)
    here = float(look(problem, gamma[None, :]).levels[0])
    peak, end = (here, gamma), (-np.inf, gamma)
    for middle in lines:
        for j in range(size):
            grid = np.tile(middle, (steps.size, 1))
            grid[:, j] = steps
            seen = look(problem, grid).levels

            def fall(at: float, grid: Any = grid, j: int = j) -> float:
                point = grid[0].copy()
                point[j] = at
                return -float(look(problem, point[None, :]).levels[0])

            for i in range(steps.size):
                before = seen[i - 1] if i else -np.inf
                after = seen[i + 1] if i + 1 < steps.size else -np.inf
                if seen[i] < before or seen[i] <= after:
                    continue
                if i in (0, steps.size - 1):
                    if seen[i] > end[0]:
                        end = (float(seen[i]), grid[i])
                    continue
                at, high = steps[i], float(seen[i])
                found = minimize_scalar(
                    fall,
                    bounds=(steps[i - 1], steps[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-4},
                )
                if -found.fun > high:
                    at, high = float(found.x), -float(found.fun)
                if high > peak[0]:
                    point = middle.copy()
                    point[j] = at
                    peak = (high, point)
    far = not peak[0] > level + PROVEN_WITHIN
    high, point = end if far else peak
    if not high > level + PROVEN_WITHIN:
        return None
    rates = look(problem, point[None, :]).log_rates[0]
    return Elsewhere(point, rates, high, far)


class OneCovariate:
    """The log-likelihood with one covariate, its rates at their best: a
    function ``P`` of the coefficient alone (the module's third part), in units
    of the covariate's spread."""

    def __init__(self, problem: Any) -> None:
        z = problem.Zs[:, 0]
        event = problem.event > 0
        self.constant = -float(problem.n @ problem.H_P)
        # (rounding of the sum above is the same at the fit)
        self.parts = []
        for k in range(problem.K):
            here = event & (problem.k == k)
            watched = problem.D[:, k] > 0
            at, of = np.unique(z[watched], return_inverse=True)
            T = np.bincount(of, weights=(problem.n * problem.D[:, k])[watched])
            self.parts.append(
                (problem.lam_P[here], problem.n[here], z[here], at, T)
            )

    def over(self, middle: npt.NDArray, half: npt.NDArray) -> npt.NDArray:
        """A ceiling on ``P`` over ``middle - half`` to ``middle + half``."""
        out = np.full((middle.size, 2), self.constant)
        for p, n, z, at, T in self.parts:
            # The time's weights at the middle, their largest 1
            score = middle[:, None] * at
            shift = score.max(axis=1)
            r = np.exp(score - shift[:, None])
            total = r @ T
            m = (r @ (T * at)) / total
            # (the tangent's slope is 0 but for the rounding of the mean)
            far = float(np.max(np.abs(at)))
            loose = 1.0 + far * float(np.max(np.abs(middle) + half))
            low = total * (1.0 - _ROUNDING * loose * (1.0 + far * half))
            for j, way in enumerate((-1.0, 1.0)):
                a = np.exp(
                    middle[:, None] * z
                    - shift[:, None]
                    + way * half[:, None] * (z - m[:, None])
                )
                out[:, j] += _highest(p, a, n, low, loose)
        return out.max(axis=1)

    def past(self, end: float) -> float:
        """A ceiling on ``P`` from ``end`` on, away from 0 on its side."""
        way, out = np.sign(end), self.constant
        for p, n, z, at, T in self.parts:
            top = np.max(way * at)
            T_top = T[way * at == top]
            a = np.exp(abs(end) * (way * z - top))
            loose = 1.0 + abs(end) * float(np.max(np.abs(at)))
            out += float(_highest(p, a[None, :], n, T_top, loose)[0])
        return out

    def end(self, way: float, level: float, start: float) -> "float | None":
        """An end past which ``P`` is below ``level`` on the side ``way``."""
        end = way * max(4.0, start)
        while not self.past(end) < level:
            end *= 1.5
            if abs(end) > 1e6:
                return None
        return end

    def limit(self, way: float) -> "_Limit":
        """What ``P`` tends to on the side ``way`` (the module's third
        step)."""
        top, least, end, below = self.constant, self.constant, 0.0, True
        for p, n, z, at, T in self.parts:
            first = np.max(way * at)
            on = way * z == first
            time = float(T[way * at == first][0])
            with np.errstate(divide="ignore"):
                logs, pull = n[~on] * np.log(p[~on]), n[~on] / p[~on]
            rest = float(logs.sum())
            slack = _ROUNDING * float(np.abs(logs).sum())
            best = cells(
                p[on], n[on], np.zeros(on.sum(), dtype=int), np.array([time])
            )
            h = float(best.rates[0])
            with np.errstate(divide="ignore"):
                own = n[on] * np.log(p[on] + h)
            slack += _ROUNDING * (float(np.abs(own).sum()) + h * time)
            there = float(own.sum()) - h * time + rest
            least += there - slack
            top += there + slack + best.short
            # The slopes at 0 of the lower values, nearest first
            order = np.argsort(-(way * at))[1:]
            lower, spent = (way * at)[order], T[order]
            if not lower.size:
                continue
            of = np.searchsorted(-lower, -(way * z[~on]))
            up = np.bincount(of, weights=pull, minlength=lower.size)
            spare = spent[0] - up[0] - _CLEAR * (spent[0] + up[0])
            more = np.maximum(up[1:] - spent[1:] * (1.0 - _CLEAR), 0.0)
            if not spare > 0:
                below = False
            elif more.any():
                away = float(lower[0] - lower[1:][more > 0].max())
                end = max(end, float(np.log(more.sum() / spare)) / away)
        return _Limit(least, top, end if below else None)


class _Limit(NamedTuple):
    """The limit of ``P`` on one side."""

    #: No more, and no less, than it.
    least: float
    top: float
    #: How far off ``P`` is proven to stay below it, from there on; ``None``
    #: where that is not shown.
    end: "float | None"


def _covered(f: OneCovariate, floor: float, low: float, high: float) -> bool:
    """Whether ``P`` is proven to be at most ``floor`` from ``low`` to
    ``high``."""
    if not low < high:
        return True
    at_once = max(
        1, min(_AT_ONCE, _LARGEST // max(len(p[0]) + 1 for p in f.parts))
    )
    edges = np.linspace(low, high, 17)
    todo = [(a, b) for a, b in zip(edges[:-1], edges[1:])]
    seen = 0
    while todo:
        now, todo = todo[-at_once:], todo[:-at_once]
        seen += len(now)
        if seen > _MOST:
            return False
        a, b = np.array(now).T
        middle = 0.5 * (a + b)
        # (the halves taken wide enough to hold both ends)
        half = 0.5 * (b - a) * (1.0 + 1e-12) + 1e-15 * np.abs(middle)
        for j in np.flatnonzero(~(f.over(middle, half) <= floor)):
            if not a[j] < middle[j] < b[j]:
                return False
            todo += [(a[j], middle[j]), (middle[j], b[j])]
    return True


def one_covariate(problem: Any, level: float, at: float) -> Verdict:
    """What is proven of a fit with one covariate, of the log-likelihood
    ``level``, its coefficient ``at`` (in units of the covariate's spread)."""
    f = OneCovariate(problem)
    limits = [f.limit(way) for way in (-1.0, 1.0)]
    far = max(limit.top for limit in limits)
    if far < level:
        low, high = (f.end(way, level, 2.0 * abs(at)) for way in (-1.0, 1.0))
        if low is None or high is None:
            return Verdict(True, None, _FAR)
        if _covered(f, level + PROVEN_WITHIN, low, high):
            return Verdict(True, PROVEN_WITHIN, "")
        return Verdict(True, None, _MORE)
    # Is it lower than the higher limit everywhere?
    least = max(limit.least for limit in limits)
    ends: "list[float | None]" = []
    for way, limit in zip((-1.0, 1.0), limits):
        if limit.end is not None:
            ends.append(way * (limit.end + 1.0))
        elif limit.top < least:
            ends.append(f.end(way, least, 2.0 * abs(at)))
        else:
            ends.append(None)
    low, high = ends
    if low is not None and high is not None and _covered(f, least, low, high):
        return Verdict(False, None, _LIMIT)
    return Verdict(None, None, _LIMIT)


def maximum_exists(model: Any) -> "tuple[bool | None, str, str] | None":
    """``maximum_exists`` of an excess hazard ``model``: decided where its
    rates share nothing, or no interval has more events than expected, and
    ``False`` where the covariates separate the units."""
    from .excess_hazard import _Problem

    if model.__dict__.get("_data") is None or model.rate_table is None:
        return None
    kept = model._data.Z.shape[1]
    kept = np.array(
        [j for j in range(kept) if np.ptp(model._data.Z[:, j]) > 0], int
    )
    # (the columns that were aliased for the data's sake, not a rate of 0's)
    if not np.all(model.rates == 0):
        kept = np.setdiff1d(np.arange(model.coef.size), model.aliased)
    problem = _Problem(model.rate_table, model._data, model.breaks, kept)
    gone = no_excess(problem)
    if gone.all():
        return (
            True,
            "no interval has more events than the rates explain",
            f"{PAGE}: Theorem E2",
        )
    if separated(problem, gone) is not None:
        return (
            False,
            "the covariates separate the units with more events than the "
            "population's rates explain from the others",
            f"{PAGE}: Theorem E4",
        )
    apart = separate(problem)
    if apart is not None and apart.exists:
        return (
            True,
            "every group's excess hazard has a best value of its own",
            f"{PAGE}: Theorem E3",
        )
    return None


def maximum_check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of an excess hazard ``model``."""
    found = check(model)
    at_fit = model.maximum_gap is not None
    theorem = f"{PAGE}: Theorems " + ("E2, E3 and E5" if at_fit else _LINE)
    if found.gap is not None:
        answer = MaximumCheck.proven(found.gap, "by ceilings over every value")
        return replace(answer, theorem=theorem)
    if found.exists:
        return replace(MaximumCheck.exists(found.reason), theorem=theorem)
    if found.exists is False:
        return replace(MaximumCheck.none(found.reason), theorem=theorem)
    return MaximumCheck.not_known(found.reason)


def check(model: Any) -> Verdict:
    """What is proven of the fitted ``model``: more than at the fit, for which
    this can take as long again."""
    from .excess_hazard import _Problem

    if model.maximum_gap is not None:
        return Verdict(True, model.maximum_gap, "")
    if model.maximum not in AT_A_MAXIMUM:
        return Verdict(None, None, "the search did not end at a maximum")
    kept = np.setdiff1d(np.arange(model.coef.size), model.aliased)
    if kept.size != 1:
        return Verdict(None, None, _SEVERAL)
    problem = _Problem(model.rate_table, model._data, model.breaks, kept)
    at = float(model.coef[kept[0]] * problem.sd[0])
    return one_covariate(problem, -model._neg_ll, at)


#: What is missing, or what rules a best answer out.
_SEVERAL = (
    "with several covariates the coefficients can run off in more ways than "
    "have been looked at, and the log-likelihood can have several peaks"
)
_FAR = "the log-likelihood is nearly level far away"
_MORE = "a higher peak could not be ruled out"
_LIMIT = (
    "the log-likelihood is as high where the coefficient runs off to infinity"
)
