r"""Proof that a Cox fit with a shared gamma frailty is the maximum over every
variance (``CoxFrailty``), made on request: it takes a few times as long as
the fit.

**The likelihood.** With :math:`\nu = 1 / \theta`, :math:`\omega_g` the
log-frailties and :math:`D_g` the failures of a group, the fit's integrated
log-likelihood (``cox_frailty``'s module docstring) at the best coefficients
and frailties for each :math:`\nu` is

.. math::
    \ell(\nu) = \underbrace{\max_{\beta, \omega} \Big[ PL(\beta, \omega) -
    \nu \sum_g (e^{\omega_g} - 1 - \omega_g) \Big]}_{P(\nu)} +
    \underbrace{\sum_g c_{D_g}(\nu)}_{C(\nu)},

.. math::
    c_D(\nu) = \ln \frac{\Gamma(D + \nu)}{\Gamma(\nu)} + \nu \ln \nu -
    (D + \nu) \ln (D + \nu) + D.

(At the maximum the slopes in :math:`\omega` add up to :math:`\nu \sum_g (1 -
e^{\omega_g}) = 0`, as the partial likelihood does not change where every
:math:`\omega_g` moves alike. So :math:`\sum_g e^{\omega_g}` is the number of
groups there, and the two ways to write the penalty agree.)

**One peak at each variance.** The partial likelihood, with Breslow's or
Efron's ties, is concave in :math:`(\beta, \omega)`, and so is the penalty.
The slope and the second derivative at one point bound it everywhere
(:meth:`_Solver.top`).

**One number is left.** What is maximised is linear in :math:`\nu`, so ``P``
is convex, and it falls, as the penalty is never above 0. ``C`` is concave:
its second derivative is :math:`\psi'(D + \nu) - \psi'(\nu) + 1 / \nu - 1 /
(D + \nu)`, and :math:`\psi'(\nu) - 1 / \nu` falls. It rises to 0. So the
chords and tangents of ``_variance_proof`` bound the log-likelihood between
two solved values of :math:`\nu`.

**A variance without end.** A log partial likelihood is never above 0 (each
failure adds the log of a share of its risk set, or less with ties). So
:math:`\ell(\nu) \le C(\nu)`, which goes to minus infinity as :math:`\nu \to
0`, as :math:`\ln \nu` for each group with a failure. Hence *where the
coefficients have a maximum at some variance, the variance has a best value,
0 or finite, always*. For the ceiling :math:`P(0)` is bounded more closely,
by the maximum of the partial likelihood over the coefficients and an effect
for each group with a failure, without the units of the others: leaving a
unit out of a risk set only raises the likelihood (:func:`_free_groups`).

**A variance next to 0.** The partial likelihood lies below its tangent plane
at the Cox fit without a frailty, :math:`(\hat\beta, 0)`, whose slope is 0 in
:math:`\beta` and :math:`r_g = D_g - A_g` in :math:`\omega_g`: the failures of
the group less those expected. So for :math:`\nu > \max(-r_g)`

.. math::
    P(\nu) \le PL(\hat\beta, 0) + \sum_g \max_\omega \big[ r_g \omega - \nu
    (e^\omega - 1 - \omega) \big] = PL(\hat\beta, 0) + \sum_g \big[ (\nu +
    r_g) \ln (1 + r_g / \nu) - r_g \big],

which is again convex in :math:`\nu`, known for every one, and right to first
order in :math:`\theta`: with ``C`` the slope at 0 is :math:`\tfrac12 \sum_g
(r_g^2 - D_g)`. Where that is below 0 no frailty is better than any variance
up to the one where this stops being enough (:func:`_beside_none`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import digamma, gammaln

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

from ..proportional_hazards.cox_likelihood import CoxInformation
from ._variance_proof import Ceiling, Known, _radius, _shortfall, cell_tops
from .cox_frailty import _conjugate_gradients, _CoxFrailtyEM, _group_sums

_EPS = float(np.finfo(float).eps)
_MOST_SOLVES = 600
#: The most values of nu that are tried without a proven answer. A group whose
#: failures come before all the others' has an effect that runs off as nu falls
#: to 0, and then there may be none next to 0.
_MOST_MISSED = 12
#: The most groups whose effects are bounded together: past them the bound of a
#: variance without end is 0.
_MOST_GROUPS = 1500
#: The most groups whose whole second derivative is formed at every step.
_MOST_IN_FULL = 200


def known_part(D: npt.NDArray) -> Known:
    """``C`` and its slope."""
    sizes, counts = np.unique(D[D > 0], return_counts=True)

    def value(nu: npt.NDArray) -> npt.NDArray:
        out = np.zeros(nu.shape)
        for d, k in zip(sizes, counts):
            if d == round(d) and d <= 64:
                step = np.arange(int(d))
                rising = np.sum(np.log1p(step / nu[:, None]), axis=1)
            else:
                rising = gammaln(d + nu) - gammaln(nu) - d * np.log(nu)
            out += k * (rising - (d + nu) * np.log1p(d / nu) + d)
        return out

    def slope(nu: npt.NDArray) -> npt.NDArray:
        out = np.zeros(nu.shape)
        for d, k in zip(sizes, counts):
            if d == round(d) and d <= 64:
                step = np.arange(int(d))
                rising = np.sum(1.0 / (nu[:, None] + step), axis=1)
            else:
                rising = digamma(d + nu) - digamma(nu)
            out += k * (rising - np.log1p(d / nu))
        return out

    # (each term is worked out from numbers of the size of d or of
    # nu ln nu, whichever way)
    exact = np.all((sizes == np.round(sizes)) & (sizes <= 64))
    size = 4.0 * float(np.sum(counts * (sizes + 1.0)))

    def lost(nu: npt.NDArray) -> npt.NDArray:
        more = 0.0 if exact else D.size * np.abs(gammaln(nu))
        return 64.0 * _EPS * (size + more + np.abs(value(nu)))

    return Known(value, slope, lost)


class _Solver:
    """The penalised partial likelihood of a fit, solved at any ``nu``."""

    def __init__(self, em: _CoxFrailtyEM) -> None:
        self.em = em
        self.D = em.D
        self.at_risk = np.asarray(em.w) > 0
        # The root of the coefficients' information at the last point solved
        self.root = np.zeros((0, 0))
        self.state: dict[float, tuple[npt.NDArray, npt.NDArray]] = {}
        # What rounding can take from a sum over the rows
        self.rounding = (64.0 + len(em.x)) * _EPS

    def solve(self, nu: float) -> "tuple[float, float, float, float]":
        """``P(nu)``, the most that is proven of it, and the slope left at
        the point found and the range of the logs there, in standard
        errors."""
        em = self.em
        near, state = 1.0, (em.cox_beta, np.zeros(em.G))
        if self.state:
            near = min(self.state, key=lambda k: abs(np.log(k / nu)))
            state = self.state[near]
        # Straight there from a value of nu nearby, else in steps of a
        # factor of 5: the frailties spread as nu falls
        steps = int(abs(np.log(near / nu)) / np.log(5.0)) + 1
        found = None
        for at in near * (nu / near) ** (np.arange(1, steps + 1) / steps):
            found = em.newton(1.0 / at, *state)
            if found is None and em.G <= _MOST_IN_FULL:
                found = _newton_in_full(em, float(at), *state)
            if found is None:
                return -np.inf, np.inf, np.inf, np.inf
            state = found
        beta, log_u = state
        self.state[nu] = state
        f, jac = em.partial_likelihood(log_u[em.inv])
        value = -f(beta) - nu * float(np.sum(np.expm1(log_u) - log_u))
        return self.top(nu, beta, log_u, value, jac)

    def top(
        self,
        nu: float,
        beta: npt.NDArray,
        log_u: npt.NDArray,
        value: float,
        jac: Any,
    ) -> "tuple[float, float, float, float]":
        r"""The certificate at a point. With ``M`` minus the second
        derivative there, ``C`` its block of the frailties and ``B`` the
        cross block, ``M^{-1}`` is at most

        .. math::
            y' M^{-1} y \le \frac{1}{\nu u_g} + w' S^{-1} w, \qquad
            w = z - B' C^{-1} e_g, \quad S = A - B' C^{-1} B

        for a row's :math:`y = (z, e_g)`, as :math:`C \ge \nu
        \,\mathrm{diag}(u)`. The logs range over at most twice the root of
        its largest value, and the penalty's third derivative is its second
        times less than that."""
        em, D = self.em, self.D
        u = np.exp(log_u)
        offset = log_u[em.inv]
        A_g = em.group_hazard(beta, offset)
        g_omega = D - u * A_g + nu * (1.0 - u)
        lost = self.rounding * (D + u * A_g + nu * (1.0 + u))
        diag_least = nu * u
        square = float(np.sum((np.abs(g_omega) + lost) ** 2 / diag_least))
        reach = 1.0 / diag_least[em.inv]
        if em.p:
            info = CoxInformation(
                em.x,
                em.c,
                em.w,
                em._lin(beta) + offset,
                em.tie_method,
                sets=em.sets,
            )
            inv_t = em.inv[info.order]
            penalty = diag_least
            diag = (
                np.bincount(em.inv, weights=info.q, minlength=em.G) + penalty
            )

            def C(y: npt.NDArray) -> npt.NDArray:
                out = _group_sums(inv_t, info.apply_sorted(y[inv_t]), em.G)
                return out + penalty[:, None] * y

            score, block = jac(beta)
            MZ = info.apply_sorted(em.Z[info.order])
            Bt = _group_sums(inv_t, MZ, em.G)
            X = _conjugate_gradients(C, Bt, diag)
            if X is None:
                return value, np.inf, np.inf, np.inf
            schur = np.atleast_2d(block) - Bt.T @ X
            try:
                root = np.linalg.cholesky(0.5 * (schur + schur.T))
            except np.linalg.LinAlgError:
                return value, np.inf, np.inf, np.inf
            self.root = root
            w = np.linalg.solve(root, (em.Z - X[em.inv]).T)
            by_row = np.sum(w**2, axis=0)
            reach = reach + by_row
            left = np.linalg.solve(root, -np.atleast_1d(score) - X.T @ g_omega)
            # (the rounding of the scores: a sum over the failures)
            most = float(np.sqrt(by_row.max()))
            size = self.rounding * 2.0 * float(D.sum()) * most
            square += (float(np.linalg.norm(left)) + size) ** 2
            if not size * most < 0.01:
                return value, np.inf, np.inf, np.inf
        length = float(np.sqrt(square))
        R = 2.0 * float(np.sqrt(reach[self.at_risk].max()))
        gap = float(_shortfall(np.array(length), np.array(R)))
        size = float(D.sum()) * (1.0 + float(np.abs(log_u).max()))
        size += abs(value) + nu * float(np.sum(np.expm1(log_u) - log_u))
        return value, value + gap + self.rounding * size, length, R


def _in_full(
    em: _CoxFrailtyEM, beta: npt.NDArray, log_u: npt.NDArray
) -> "tuple[float, npt.NDArray, npt.NDArray]":
    """The log partial likelihood, its slope in the coefficients and then
    the log-frailties, and minus its second derivative."""
    G, p, offset = em.G, em.p, log_u[em.inv]
    f, jac = em.partial_likelihood(offset)
    slope = em.D - np.exp(log_u) * em.group_hazard(beta, offset)
    info = CoxInformation(
        em.x,
        em.c,
        em.w,
        em._lin(beta) + offset,
        em.tie_method,
        sets=em.sets,
    )
    inv_t = em.inv[info.order]
    full = np.empty((p + G, p + G))
    each = info.apply_sorted((inv_t[:, None] == np.arange(G)).astype(float))
    full[p:, p:] = _group_sums(inv_t, each, G)
    if p:
        score, block = jac(beta)
        MZ = info.apply_sorted(em.Z[info.order])
        cross = _group_sums(inv_t, MZ, G)
        full[p:, :p], full[:p, p:] = cross, cross.T
        full[:p, :p] = np.atleast_2d(block)
        slope = np.r_[-np.atleast_1d(score), slope]
    return -f(beta), slope, 0.5 * (full + full.T)


def _newton_in_full(
    em: _CoxFrailtyEM, nu: float, beta: npt.NDArray, log_u: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """:meth:`_CoxFrailtyEM.newton` with the whole second derivative, for a
    ``nu`` so small that the frailties span many powers of ten."""
    p, at = em.p, np.arange(em.p, em.p + em.G)

    def penalised(beta: npt.NDArray, log_u: npt.NDArray) -> tuple:
        value, slope, full = _in_full(em, beta, log_u)
        value -= nu * float(np.sum(np.expm1(log_u) - log_u))
        slope[p:] -= nu * np.expm1(log_u)
        full[at, at] += nu * np.exp(log_u)
        return value, slope, full

    value, slope, full = penalised(beta, log_u)
    for _ in range(100):
        unit = 1.0 / np.sqrt(np.diag(full))
        try:
            step = unit * np.linalg.solve(
                unit[:, None] * full * unit, unit * slope
            )
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None
        t = 1.0 / max(1.0, float(np.abs(step[p:]).max()) / 3.0)
        for _ in range(30):
            new = penalised(beta + t * step[:p], log_u + t * step[p:])
            if new[0] >= value - 1e-13 * (1.0 + abs(value)):
                break
            t *= 0.5
        else:
            return None
        beta, log_u = beta + t * step[:p], log_u + t * step[p:]
        value, slope, full = new
        if t == 1.0 and float(np.abs(step).max()) < 1e-7:
            return beta, log_u
    return None


def _free_groups(em: _CoxFrailtyEM, beta: npt.NDArray) -> float:
    r"""The most of the partial likelihood over the coefficients and an
    effect for each group with a failure, which has no frailty's penalty:
    at least :math:`P(0)`. 0 where no less is proven.

    Newton's method finds it with a penalty that is next to nothing. The
    slope and the second derivative without it bound it from there, as in
    :meth:`_Solver.top`, but in full: a number that is added to every effect
    changes nothing, so its square is taken off the function, which leaves
    the maximum as it is."""
    keep = em.D[em.inv] > 0
    inv = np.unique(em.inv[keep], return_inverse=True)[1]
    G = int(inv.max()) + 1
    if G > _MOST_GROUPS:
        return 0.0
    own = _CoxFrailtyEM(
        em.x[keep], em.Z[keep], em.c[keep], em.w[keep], inv, G, em.tie_method
    )
    state = beta, np.zeros(G)
    for nu in (1.0, 1e-2, 1e-4):
        found = own.newton(1.0 / nu, *state)
        if found is None:
            return 0.0
        state = found
    beta, log_u = state
    value, slope, full = _in_full(own, beta, log_u)
    diagonal = np.arange(own.p, own.p + G)
    full[own.p :, own.p :] += np.mean(full[diagonal, diagonal]) / G
    try:
        root = np.linalg.cholesky(0.5 * (full + full.T))
    except np.linalg.LinAlgError:
        return 0.0
    # The rows by what they are: their covariates, and their group's 1
    unit = np.linalg.solve(root, np.eye(own.p + G))
    rows = own.Z @ unit[:, : own.p].T + unit[:, own.p :].T[inv]
    reach = float(np.sqrt(np.max(np.sum(rows**2, axis=1))))
    lost = (64.0 + len(own.x)) * _EPS * 2.0 * float(own.D.sum()) * reach
    length = float(np.linalg.norm(unit @ slope)) + lost
    if not lost * reach < 0.01:
        return 0.0
    gap = float(_shortfall(np.array(length), np.array(2.0 * reach)))
    top = (
        value
        + gap
        + (64.0 + len(own.x))
        * _EPS
        * (abs(value) + float(own.D.sum()) * (1.0 + np.abs(log_u).max()))
    )
    return min(top, 0.0) if np.isfinite(top) else 0.0


def _beside_none(
    known: Known,
    D: npt.NDArray,
    r: npt.NDArray,
    none: float,
    limit: float,
) -> "tuple[float, float]":
    """The least ``nu`` down to which the plane at the fit without a
    frailty, of the value ``none`` and the slopes ``r``, keeps the
    log-likelihood at ``limit`` or below, and the most that it leaves it;
    ``inf`` where it does not at any."""
    total = float(np.sum(r**2))
    if none + 1e-7 > limit:
        return np.inf, np.inf
    # From here on (1 + t) ln (1 + t) - t <= t^2, and C <= 0
    far = max(1e8 * (total + 1.0), 10.0 * float(np.abs(r).max()))
    least = max(float(np.max(-r)), 0.0)
    slope = 0.5 * abs(total - float(D.sum()))
    ratio = float(np.clip(slope / (total + D.sum()), 1e-4, 1.0)) ** 0.5
    ratio = 1.0 + float(np.clip(ratio, 0.02, 0.5))
    # Coarse where the 1e-6 allowed covers a chord, fine below
    fine = min(1e5 * (total + 1.0), far)
    nu = [np.geomspace(fine, far, 40)]
    low = max(1.001 * least, 1e-3)
    if low < fine:
        count = int(np.ceil(np.log(fine / low) / np.log(ratio))) + 1
        nu.insert(0, np.geomspace(low, fine, min(count, 4000)))
    grid = np.unique(np.concatenate(nu))
    values, times = np.unique(r, return_counts=True)
    P = np.empty(grid.size)
    for k in range(0, grid.size, 200):
        at = grid[k : k + 200, None]
        t = values / at
        P[k : k + 200] = ((at + values) * np.log1p(t) - values) @ times
    lost = 64.0 * _EPS * (np.abs(r).sum() + abs(none))
    tops = cell_tops(
        known, grid[:-1], grid[1:], none + P[:-1] + lost, none + P[1:] + lost
    )
    good = tops <= limit
    start = 0 if good.all() else int(np.flatnonzero(~good)[-1]) + 1
    if start >= grid.size - 1:
        return np.inf, np.inf
    # (past the last of them nothing is above ``none`` by more than r^2 / nu)
    past = none + total / far + lost
    return float(grid[start]), max(float(tops[start:].max()), past)


def cox_ceiling(
    em: _CoxFrailtyEM,
    theta: float,
    best: float,
    most_solves: int = _MOST_SOLVES,
) -> Ceiling:
    """The most that the integrated log-likelihood of the data of ``em`` can
    be above ``best``, its value at the fit with the variance ``theta``,
    over every variance; given up past ``most_solves`` solved ones."""
    solver, D = _Solver(em), em.D
    if np.any(D[D > 0] < 1.0):
        return Ceiling(None, reason="a group with less than one failure")
    known = known_part(D)
    limit = best + 0.9 * PROVEN_WITHIN
    # -- the fit without a frailty
    beta0, neg_pl = em.m_step(em.cox_beta, np.zeros(len(em.x)))
    none = -neg_pl
    if none > best + PROVEN_WITHIN:
        return Ceiling(None, (0.0, beta0, none - best), "lower")
    r = D - em.group_hazard(beta0, np.zeros(len(em.x)))
    first, beside = _beside_none(known, D, r, none, limit)
    if not np.isfinite(first):
        return Ceiling(None, reason="next to a variance of 0")
    solved: dict[float, float] = {}
    better: list[tuple[float, float]] = []
    missed: list[float] = []
    tilt = [0.0]

    def P(nu: float) -> float:
        if nu not in solved:
            value, top, length, R = solver.solve(nu)
            total = value + float(known.value(np.array([nu]))[0])
            if total > best + PROVEN_WITHIN:
                better.append((total - best, nu))
            if nu == first and em.p and np.isfinite(top):
                # The slope that is left in the coefficients at the Cox fit
                # tilts the plane there. What is as good as the fit at any
                # variance up to this one is so with the penalty of this
                # one too, and is within ``room`` of the point found
                room = _radius(max(top - limit, 0.0), length, R)
                _, jac = em.partial_likelihood(np.zeros(len(em.x)))
                score = np.atleast_1d(jac(beta0)[0])
                spare = room * float(
                    np.linalg.norm(np.linalg.solve(solver.root, score))
                ) + abs(float(score @ (solver.state[nu][0] - beta0)))
                tilt.append(spare)
                if not spare < 0.05 * PROVEN_WITHIN:
                    solved[nu] = np.inf
                    return np.inf
            # (never above 0, solved or not)
            if not np.isfinite(top):
                missed.append(nu)
            solved[nu] = min(top, 0.0)
        return solved[nu]

    # -- a variance without end
    solved[0.0] = _free_groups(em, beta0)
    end = 0.0
    P(first)
    cells = [(end, first)]
    if theta > 0 and 1.0 / theta < first:
        cells = _ladder(solver, known, P, 1.0 / theta, end, first)
    # (and what the slope left in the coefficients may add to the plane)
    top = beside + max(tilt)
    while cells:
        if better:
            by, nu = max(better)
            return Ceiling(None, (1.0 / nu, solver.state[nu][0], by), "lower")
        if len(missed) > _MOST_MISSED:
            return Ceiling(None, reason="the groups' own effects run off")
        if len(solved) > most_solves:
            return Ceiling(None, reason="too many intervals")
        low = np.array([a for a, _ in cells])
        high = np.array([b for _, b in cells])
        tops = cell_tops(
            known,
            low,
            high,
            np.array([P(a) for a in low]),
            np.array([P(b) for b in high]),
        )
        left = []
        for (a, b), t in zip(cells, tops):
            if t <= limit:
                top = max(top, float(t))
                continue
            if not np.isfinite(t) or b - a < 1e-9 * b or b < 1e-12:
                return Ceiling(None, reason="a variance that is not solved")
            middle = float(np.sqrt(a * b)) if a > 0 else 0.1 * b
            P(middle)
            left += [(a, middle), (middle, b)]
        cells = left
    if better:
        by, nu = max(better)
        return Ceiling(None, (1.0 / nu, solver.state[nu][0], by), "lower")
    return Ceiling(not_below_rounding(max(top - best, 0.0), best), at=best)


def _ladder(
    solver: _Solver,
    known: Known,
    P: Any,
    nu: float,
    end: float,
    first: float,
) -> "list[tuple[float, float]]":
    """Intervals that widen away from the fit at ``nu``, as far as the
    chords allow."""
    h = 1e-3 * nu
    solver.solve(nu)

    def slope(at: float) -> float:
        solver.solve(at)
        log_u = solver.state[at][1]
        return -float(np.sum(np.expm1(log_u) - log_u))

    around = np.array([nu - h, nu + h])
    try:
        bend = (slope(nu + h) - slope(nu - h)) / (2 * h)
    except KeyError:
        return [(end, first)]
    pair = known.slope(around)
    net = float(pair[0] - pair[1]) / (2 * h) - bend
    if not bend > 0:
        return [(end, first)]
    grow = 1.0 + float(np.clip(1.5 * np.sqrt(max(net, 0) / bend), 0.1, 3.0))
    d = min(np.sqrt(3e-6 / bend), 0.1 * nu)
    points = [nu - 0.5 * d, nu + 0.5 * d]
    step = 0.5 * d
    while nu + step * grow < first and len(points) < _MOST_SOLVES:
        step *= grow
        points.append(nu + step)
    step = 0.5 * d
    while step * grow < 0.95 * nu and len(points) < _MOST_SOLVES:
        step *= grow
        points.append(nu - step)
    points = sorted(p for p in points if end < p < first)
    edges = [end, *points, first]
    return list(zip(edges[:-1], edges[1:]))


def prove_cox(model: Any) -> Ceiling:
    """Whether a ``CoxFrailty`` fit with a gamma frailty is proven to be the
    maximum of its integrated likelihood over the variance, the coefficients
    and the frailties (:func:`cox_ceiling`)."""
    data = getattr(model, "_fit_data", None)
    if model.family != "gamma" or data is None:
        return Ceiling(None, reason="not a proven kind of fit")
    if data["theta"] is not None:
        return Ceiling(None, reason="the variance was given")
    if not np.isfinite(model.log_likelihood):
        return Ceiling(None, reason="the fit has no log-likelihood")
    kept = np.flatnonzero(np.isfinite(model.beta))
    Z = np.asarray(data["Z"], dtype=float)[:, kept]
    w = np.asarray(data["n"], dtype=float)
    Z = Z - (w @ Z) / w.sum() if kept.size else Z
    em = _CoxFrailtyEM(
        data["x"],
        Z,
        data["c"],
        w,
        data["inv"],
        int(np.max(data["inv"])) + 1,
        model.tie_method,
    )
    em.cox_beta = np.asarray(model.beta, dtype=float)[kept]
    with np.errstate(all="ignore"):
        return cox_ceiling(em, float(model.theta), model.log_likelihood)
