r"""Whether a ``RecurrentCoxFrailty`` fit is proven to be the maximum of its
marginal likelihood, over every baseline, coefficient and variance.

The argument is that of :mod:`surpyval.utils.frailty_proof`: at each variance
the log-likelihood is concave in ``(log h, beta)``, and the best point at one
variance gives a ceiling at every other. Two things differ, as there is a
parameter to each event time.

**How far a point is from the best at its variance.** Tangent planes would
need one more than there are parameters. Let ``H`` be minus the second
derivative at the point, and :math:`\lambda` the length there of the Newton
step. A row ``j`` at risk at the jump ``k`` adds :math:`e^{w \cdot \phi}` to
its cluster's cumulative intensity, with ``w`` one at ``k`` and ``Z_j``. Over a
step of length ``r`` no :math:`\log A_g` moves by more than :math:`rW`, with
``W`` the most that :math:`\sqrt{w' H^{-1} w}` can be, and the second
derivative of the log-likelihood by no more than a factor :math:`e^{\pm rWC}`.
Here ``C`` is 4 and the most that the logarithm of :math:`V_g`, minus the
second derivative of a cluster's :math:`\psi` in :math:`\log A_g`, moves with
:math:`\log A_g`. So where :math:`2 \lambda W C` is a half or less, the best is
within :math:`2 \lambda` of the point and at most :math:`\lambda^2` above it.
``W`` is bounded from below ``H``: its block of the jumps is at least the
diagonal of :math:`h_k \sum_g R_{kg} V_g / A_g`.

**The ceiling at the best point itself.** The point is not quite the best one,
and its :math:`m_g` are those of the best to a factor :math:`e^{\pm 2 \lambda
W}`. What that can add to a ceiling is worked out and added.

**A variance that runs off.** The events of a cluster are among the terms of
its cumulative intensity, and the sum of ``n`` terms is at least ``n`` times
their geometric mean. So the likelihood with a rate for each cluster is at
most :math:`\prod n_g^{-n_g}` (with Efron's ties, times :math:`m^m / m!` for
``m`` events at one time), whatever the data, and there is a maximum at a
finite variance wherever the coefficients have one.

The best of it is worked out as the others are, where Newton's method finds
it. Either is far above the best at a variance of 100 or so. With the size of
the frailty taken into the baseline (gamma: :math:`B = \theta A`), the best
log-likelihood is a function of :math:`\theta` alone that falls, :math:`T`,
and the best of a sum of terms linear in :math:`a = 1 / \theta` (gamma) or
convex in it (log-normal: the log of an integral of :math:`e^{-a w^2 / 2}`),
which is convex in ``a``. So between a variance where the best is known and
one where only the bound above is, the second part is below the line between
the two. With that, and the ceiling taken there, a variance is found past which
nothing is as good as the fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import gammaln

from surpyval.recurrent.regression._cox_frailty_engine import (
    CoxFrailtyEngine,
    State,
    frailty_terms,
)
from surpyval.utils.frailty_proof import (
    Ceilings,
    Family,
    Gamma,
    LogNormal,
    Verdict,
    prove,
)
from surpyval.utils.no_maximum import PASSED_CHECKS

#: Above this a Newton step is not the last.
_CLOSE = 1e-9
_LAWS: dict = {"gamma": Gamma, "lognormal": LogNormal}


class _Counts:
    """The clusters' events, as the laws read them. The points are the
    parameters ``(log h, beta)``."""

    def __init__(self, n: NDArray) -> None:
        self.n, self.G = n, n.size
        self.most = float(n.max(initial=0.0))
        self.k = np.arange(int(self.most), dtype=float)
        self.whole = n.astype(int)
        self.size = max(1.0, float(n.sum()), float(n.size))

    @staticmethod
    def at(phi: NDArray) -> NDArray:
        return phi


class CoxFamily(Family):
    """The marginal likelihood of ``engine``, a point at a time. A ceiling
    keeps what its law's does, then by how much each ``log m`` may be off
    and the slope of that in the variance."""

    def __init__(self, engine: CoxFrailtyEngine) -> None:
        super().__init__(_Counts(engine.D))
        self.engine = engine
        self.law = _LAWS[engine.family](self.h)

    def _state(self, phi: NDArray, theta: float) -> State:
        K = self.engine.K
        return State(phi[:K], phi[K:], float(theta))

    def value(self, points: NDArray, of: NDArray) -> NDArray:
        K = self.engine.K
        return np.array(
            [
                self.engine.value(phi[:K], phi[K:], float(t))
                for phi, t in zip(points, of[:, 0])
            ]
        )

    def ceilings(self, phi: NDArray, theta: NDArray) -> "Ceilings | None":
        out = [self._one(self._state(p, t)) for p, t in zip(phi, theta)]
        if any(part is None for part in out):
            return None
        return Ceilings(*(np.array(part) for part in zip(*out)))

    def _one(self, state: State) -> "tuple | None":
        for _ in range(6):
            state = self.engine.newton(state)
            if not np.isfinite(state.loglik):
                return None
            found = self._length(state)
            if found is None:
                return None
            length, reach, ratio = found
            off = 2.0 * length * reach
            # (and no ``m`` moves by a hundredth, which the constants use)
            if length <= _CLOSE and off * ratio <= 0.5 and off <= 0.005:
                break
        else:
            return None
        A = self.engine.exposure(state)
        theta = state.theta
        _, pa, _, pt, _, _ = frailty_terms(
            self.h.n, A, theta, self.engine.family
        )
        m = -pa * A
        steep = float(np.sum(np.abs(self.h.n - m) * m + _change(m)))
        if self.engine.family == "gamma":
            kept = m
        else:
            half = 0.5 * self.h.G / theta if theta > 0 else 0.0
            kept = np.r_[pt.sum() + half, m]
        phi = np.r_[state.eta, state.beta]
        return (theta, phi, state.loglik, length**2, np.r_[kept, off, steep])

    def _length(self, state: State) -> "tuple[float, float, float] | None":
        """The length of the Newton step at ``state``; the most, ``W``, that
        a step of length 1 moves the log of a cluster's cumulative
        intensity; and ``C``."""
        engine, theta = self.engine, state.theta
        try:
            s = engine._system(state, False)
            solved = s["solve"](np.column_stack([s["g_eta"], s["cross"]]))
            J = solved[:, 1:]
            size2 = float(s["g_eta"] @ solved[:, 0])
            far = 0.0
            if engine.p:
                schur = s["block"] - s["cross"].T @ J
                root = cho_factor(0.5 * (schur + schur.T), lower=True)
                left = s["g_e"] - s["cross"].T @ solved[:, 0]
                size2 += float(left @ cho_solve(root, left))
                inverse = cho_solve(root, np.eye(engine.p))

                def longest(rows: NDArray) -> float:
                    form = np.einsum("ij,jk,ik->i", rows, inverse, rows)
                    return float(np.sqrt(form.max(initial=0.0)))

                far = longest(engine.Z) + longest(J)
        except (np.linalg.LinAlgError, ValueError):
            return None
        risk, _, A = engine._exposure(state.eta, state.beta)
        _, pa, paa, _, _, _ = frailty_terms(self.h.n, A, theta, engine.family)
        some = A > 0
        m = -pa * A
        V = np.where(some, m - A**2 * paa, 1.0)
        if not np.all(V > 0):
            return None
        ratio = 1.0
        if engine.family != "gamma" and theta > 0:
            ratio = float(np.max(_change(1.01 * m[some]) / V[some]))
        share = np.where(some, V / np.where(some, A, 1.0), 0.0)
        least = np.exp(state.eta) * (engine.risk_by_cluster(risk) @ share)
        if not np.all(least > 0):
            return None
        reach = float(np.sqrt(1.0 / least.min() + far**2))
        # (a sum that rounding took below 0 is 0)
        return float(np.sqrt(max(size2, 0.0))), reach, 4.0 + 1.5 * ratio

    def above(self, c: Ceilings, at: NDArray) -> NDArray:
        kept, off, steep = c.mixed[:, :-2], c.mixed[:, -2:-1], c.mixed[:, -1:]
        out = self.law.above(c._replace(mixed=kept), at)
        t, n = c.theta[:, None], self.h.n
        if self.engine.family == "gamma":
            # The derivative of J in log m is m log(m / (1 + (n - m) theta))
            wide = np.zeros(at.shape)
            for row, (m, one, by) in enumerate(zip(kept, t[:, 0], off[:, 0])):
                here = 1.0 + (n - m) * one
                there = 1.0 + np.outer(at[row], n - m)
                near = 2.1 * by * m * np.maximum(one, at[row])[:, None]
                clear = np.all(near <= np.minimum(here, there), axis=1)
                part = np.abs(np.log(np.where(there > 0, there, 1.0) / here))
                wide[row] = np.where(
                    clear, 1.01 * by * ((part + 1.4) @ m), np.inf
                )
        else:
            wide = 2.0 * off * steep * np.abs(at - t)
            for zero in np.flatnonzero(c.theta == 0):
                m, s = kept[zero, 1:], at[zero][:, None]
                share = np.minimum(s, 0.25 / np.where(m > 0, m, 1.0))
                loose = np.where(share < 0.9, (1.0 - share) ** -2.0, np.inf)
                part = m * s * (1.0 + np.abs(n - m) + m * s) + s
                wide[zero] = 10.0 * off[zero, 0] * (part * loose).sum(axis=1)
        wide = np.where(np.isnan(wide), np.inf, wide)
        return out + np.maximum(wide[:, :-1], wide[:, 1:])

    def bend(self, c: Ceilings) -> NDArray:
        return self.law.bend(c._replace(mixed=c.mixed[:, :-2]))

    def furthest(self, here: Ceilings, start: float) -> "float | None":
        off = self.runs_off(here.phi[0])
        assert off is not None
        last = super().furthest(here, start)
        if last is None:
            return None
        theta = max(2.0 * float(here.theta[0]), 1.0)
        phi = here.phi
        while theta < last:
            c = self.ceilings(phi, np.array([theta]))
            if c is None:
                break
            if self._falls_from(c, off, start, last):
                return theta
            theta, phi = 4.0 * theta, c.phi
        return last

    def _falls_from(
        self, c: Ceilings, off: float, start: float, last: float
    ) -> bool:
        """Whether the log-likelihood is below ``start`` at every variance
        from that of ``c`` to ``last``, by the lines between what is known
        of its convex part at the first and at any later one."""
        grid = np.geomspace(c.theta[0], last, 400)
        bound = off + self.far(grid)
        if self.engine.family == "gamma":
            steps = np.cumsum(np.log1p(np.outer(grid, self.h.k)), axis=1)
            table = np.column_stack([np.zeros(grid.size), steps])
            T = table[:, self.h.whole].sum(axis=1)
            T = T - self.h.n.sum() * np.log(grid)
        else:
            T = -0.5 * self.h.G * np.log(grid)
        # The convex part: known at the first, bounded at the others
        convex = bound - T
        if self.engine.family == "gamma":
            convex[:] = off - float(np.sum(_n_log_n(self.h.n)))
        convex[0] = float(c.value[0] + c.short[0]) - T[0]
        a = 1.0 / grid
        slope = (convex[1:] - convex[0]) / (a[0] - a[1:])
        lines = convex[0] + slope[:, None] * (a[0] - a)
        # (a line holds from the first to its own end)
        ends = np.maximum(lines[:, :-1], lines[:, 1:])
        cell = np.arange(grid.size - 1)
        ends = np.where(cell <= cell[:, None], ends, np.inf)
        # (T and the bound fall: highest at the first end of each stretch)
        height = np.minimum(T[:-1] + ends.min(axis=0), bound[:-1])
        # (and its own ceiling, as far as that goes)
        own = self.above(c, grid[None])[0] + float(c.value[0] + c.short[0])
        height = np.minimum(height, own)
        return bool(np.all(height < start))

    def runs_off(self, phi: NDArray) -> "float | None":
        engine, n = self.engine, self.h.n[self.h.n > 0]
        tied = np.bincount(engine.step_time).astype(float)
        off = float(np.sum(tied * np.log(tied) - gammaln(tied + 1.0)))
        off -= engine.constant + float(_n_log_n(n).sum())
        best = _own_rates(engine, phi)
        if best is not None:
            off = min(off, best - engine.constant)
        if engine.family == "gamma":
            return off + float(_n_log_n(n).sum())
        return off + float(gammaln(n).sum())

    def far(self, theta: NDArray) -> NDArray:
        return self.law.far(theta)


def _own_rates(engine: CoxFrailtyEngine, phi: NDArray) -> "float | None":
    """A ceiling on the log-likelihood with a rate for each cluster, by
    Newton's method from ``phi``; ``None`` where none is found.

    It does not change with the jumps of one part of the data, if no cluster
    with an event was at risk in two, nor with the coefficient of a covariate
    that is the same all through each such cluster: one jump of each part,
    and those coefficients, are held."""
    K, Z, of = engine.K, engine.Z, engine.g
    rows = np.flatnonzero((engine.D[of] > 0) & (engine.b > engine.a))
    if rows.size * K > 4_000_000 or not rows.size:
        return None
    clusters, first, g = np.unique(
        of[rows], return_index=True, return_inverse=True
    )
    n, Z = engine.D[clusters], Z[rows]
    varies = np.any(Z != Z[first][g], axis=0)
    Z = Z[:, varies]
    steps = np.arange(K)
    at_risk = (
        (engine.a[rows, None] <= steps) & (steps < engine.b[rows, None])
    ).astype(float)
    place = np.full(len(engine.Z), -1)
    place[rows] = np.arange(rows.size)
    tied = place[engine.rows] >= 0
    at_risk[place[engine.rows[tied]], engine.steps[tied]] -= engine.less[tied]
    links = np.zeros((clusters.size, K))
    np.add.at(links, g, at_risk)
    # Its slope is 0 where each cluster's events are shared out over the jumps
    # that it was at risk at, and the jumps' events over the clusters. The
    # events as they fell are one way. A jump and a cluster that no exchange
    # from there brings together have no share of each other in any: they are
    # in different strong components of the exchanges. Without them (the
    # value can only be higher) there is a best point
    owns = np.zeros(links.shape, dtype=bool)
    failed = (engine.b[rows] > 0) & (engine.event[rows])
    last = np.searchsorted(engine.times, engine.end[rows[failed]])
    for k, cluster in zip(last, g[failed]):
        owns[cluster, engine.step_time == k] = (
            links[cluster, engine.step_time == k] > 0
        )
    C = clusters.size
    arcs = np.zeros((C + K, C + K), dtype=bool)
    arcs[C:, :C] = (links > 0).T
    arcs[:C, C:] = owns
    _, strong = connected_components(csr_matrix(arcs), connection="strong")
    at_risk = at_risk * (strong[g][:, None] == strong[C:])
    links = links * (strong[:C, None] == strong[C:])
    # The parts, by the first jump of each
    part = steps.copy()
    for held in links > 0:
        part[np.isin(part, part[held])] = part[held].min()
    free = np.r_[part != steps, np.ones(Z.shape[1], dtype=bool)]
    S = np.r_[engine.d, engine.S[varies]]
    x = np.r_[phi[:K], phi[K:][varies]]

    def at(x: NDArray, slopes: bool) -> tuple:
        mass = at_risk * np.exp(x[:K] + (Z @ x[K:])[:, None])
        A = np.bincount(g, mass.sum(axis=1), minlength=n.size)
        value = float(S @ x - n @ np.log(A))
        if not slopes:
            return (value if np.isfinite(value) else -np.inf,)
        mass *= (n / A)[g][:, None]
        of_rows = mass.sum(axis=1)
        mean = np.zeros((n.size, K + Z.shape[1]))
        np.add.at(mean, g, np.column_stack([mass, of_rows[:, None] * Z]))
        cross = mass.T @ Z
        whole = np.block(
            [
                [np.diag(mass.sum(axis=0)), cross],
                [cross.T, Z.T @ (of_rows[:, None] * Z)],
            ]
        )
        minus = whole - mean.T @ (mean / n[:, None])
        return value, S - mean.sum(axis=0), minus[np.ix_(free, free)]

    for _ in range(200):
        value, slope, minus = at(x, True)
        if not np.isfinite(value):
            return None
        if not free.any():
            return value
        try:
            root = cho_factor(0.5 * (minus + minus.T), lower=True)
            step = np.asarray(cho_solve(root, slope[free]))
        except (np.linalg.LinAlgError, ValueError):
            return None
        length = float(np.sqrt(max(slope[free] @ step, 0.0)))
        if length < _CLOSE:
            inverse = cho_solve(root, np.eye(len(step)))
            k = int(np.count_nonzero(free[:K]))
            far = np.einsum("ij,jk,ik->i", Z, inverse[k:, k:], Z)
            reach = np.sqrt(np.max(np.diag(inverse)[:k], initial=0.0))
            reach += np.sqrt(max(far.max(initial=0.0), 0.0))
            fine = 2.0 * length * reach * 5.0 <= 0.5
            return value + length**2 if fine else None
        t, level = 1.0, 64.0 * np.finfo(float).eps * max(1.0, abs(value))
        for _ in range(40):
            new = x.copy()
            new[free] += t * step
            if at(new, False)[0] >= value - level:
                break
            t /= 2.0
        else:
            return None
        x = new
    return None


def _n_log_n(n: NDArray) -> NDArray:
    return n * np.log(np.where(n > 0, n, 1.0))


def _change(m: NDArray) -> NDArray:
    """The most that the derivative of ``V``, minus the second derivative of
    a cluster's log-normal ``psi`` in ``log A``, can be, for a mean ``m`` of
    ``x = u A`` given the data.

    ``V`` is ``E x - Var x``, and its derivative ``E x - 3 Var x`` and the
    third central moment of ``x``. Neither ``V`` nor the derivative of
    ``E x^2``, which is ``2 E x^2 - Cov(x^2, x)``, is below 0 (``x`` rises
    with ``A``). So ``Var x <= m``, ``E x^2 <= m + m^2`` and ``E x^3 <= (2 +
    m) (m + m^2)``."""
    two = m + m**2
    return 4.0 * m + (2.0 + m) * two + 3.0 * m * two + 2.0 * m**3


def prove_cox_frailty(
    engine: CoxFrailtyEngine, state: State, given: bool = False
) -> Verdict:
    """What is proven of the maximum ``state`` of ``engine``: over every
    variance, or at its own where that was ``given``."""
    family = CoxFamily(engine)
    phi = np.r_[state.eta, state.beta]
    if not given:
        return prove(family, phi, state.theta)
    with np.errstate(all="ignore"):
        here = family.ceilings(phi[None], np.array([state.theta]))
        start = engine.value(state.eta, state.beta, state.theta)
    if here is None:
        return Verdict(None, None, "no ceiling at the fit's variance")
    gap = float(here.value[0] + here.short[0]) - start
    return Verdict(max(gap, 0.0) if gap <= 1e-6 else None, None, "", 1)


def _engine_of(model: Any) -> "tuple[CoxFrailtyEngine, State, Any] | str":
    """The likelihood of a fitted ``RecurrentCoxFrailtyModel``, its maximum
    and the spread that its covariates were scaled by, or why there is
    none."""
    from surpyval.recurrent.regression.recurrent_cox_frailty import _scaled

    rows, solution = model._rows, model._solution
    if rows is None or solution is None:
        return "the model was restored without its data"
    if model.maximum not in PASSED_CHECKS:
        return "the fit did not pass its checks"
    kept = np.flatnonzero(~np.isnan(np.asarray(model.beta, dtype=float)))
    Z, _, sd = _scaled(rows["Z"], kept)
    code = rows["cluster"]
    engine = CoxFrailtyEngine(
        rows["xl"],
        rows["xr"],
        rows["c"],
        Z,
        code,
        int(code.max()) + 1,
        model.family,
        model.tie_method,
    )
    eta, beta = solution
    return engine, State(eta, beta, float(model.theta)), sd


def check_recurrent_cox_frailty(model: Any) -> Verdict:
    """:func:`prove_cox_frailty` of a fitted ``RecurrentCoxFrailtyModel``:
    whether it is the maximum over every variance. ``better``, if there is
    any, is ``(beta, theta)`` in the model's own units. It takes one to a few
    times as long as the fit."""
    found = _engine_of(model)
    if isinstance(found, str):
        return Verdict(None, None, found)
    engine, state, sd = found
    told = prove_cox_frailty(engine, state, given=model.theta_given)
    if told.better is None:
        return told
    phi, theta = told.better
    better = np.array(model.beta, dtype=float)
    better[~np.isnan(better)] = phi[engine.K :] / sd
    return told._replace(better=(better, theta))


def cox_frailty_has_maximum(model: Any) -> "tuple[bool | None, str]":
    """Whether the likelihood of a fitted ``RecurrentCoxFrailtyModel`` has a
    maximum on its data, and why: ``True``, or ``None`` where it is not
    known."""
    found = _engine_of(model)
    if isinstance(found, str):
        return None, found
    engine, state, _ = found
    with np.errstate(all="ignore"):
        # (at one variance a best point and a strictly concave likelihood say
        # that no direction leaves it level or rising: nor does one at any)
        some = CoxFamily(engine).ceilings(
            np.r_[state.eta, state.beta][None], np.array([state.theta])
        )
    if some is None:
        return None, "the coefficients may run off"
    return True, (
        "the likelihood falls away as the baseline, a coefficient or the "
        "variance runs off"
    )
