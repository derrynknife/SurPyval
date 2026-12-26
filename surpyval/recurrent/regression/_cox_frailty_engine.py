"""The likelihood of ``RecurrentCoxFrailty`` and its maximum.

Each row ``j`` is at risk over ``(xl, xr]`` in cluster ``g(j)``. With the
baseline's jumps ``h_k`` at the event times as parameters, a cluster's
cumulative intensity at frailty 1 is

.. math::
    A_g = \\sum_{j \\in g} e^{\\beta' Z_j} [H_0(xr_j) - H_0(xl_j)],

and with ``D_g`` its events and ``I(D, A) = E[u^D e^{-uA}]`` over the
frailty the marginal log-likelihood is

.. math::
    \\sum_k d_k \\log h_k + \\sum_{\\text{events}} \\beta' Z
    + \\sum_g \\log I(D_g, A_g).

There is no term for the time before a row starts. An item that enters
late was not selected by its events (an event does not remove it), so its
frailty at entry is still a draw from the frailty distribution. A
single-event time that enters late is there only because it survived to
its entry, which does say something of its frailty: that likelihood is
divided by ``E[e^{-u H(entry)}]``, and this one is not.

Ties. Breslow's: one jump per event time, ``d_k`` events on it. Efron's:
the ``m`` events at one time are ``m`` jumps of one event each, and a row
that has its event there is at risk of the ``l``-th (from 0) with weight
``1 - l/m``. The maximum over the jumps at ``theta = 0`` is then Efron's
partial likelihood, and at ``theta > 0`` the fit is that of the penalised
partial likelihood with Efron's ties, as ``CoxFrailty``'s.

At a given ``theta`` the log-likelihood is concave in ``(log h, beta)``.
For the gamma ``log I`` is minus a log-sum-exp; for the log-normal it is
the log of the integral over ``log u`` of a function log-concave in all of
them together, which is log-concave in the rest. So Newton's method with
step halving finds the one maximum. The jumps' block of the information is
a diagonal less a matrix of rank at most the number of clusters, solved by
the smaller of the two systems.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

#: The frailty distributions.
FAMILIES = ("gamma", "lognormal")
#: The largest frailty variance searched. The best one is finite (see
#: ``_cox_frailty_proof``), and nearly always below 100, where the grid ends;
#: where the likelihood still rises there the grid goes on, by steps of a
#: factor of 4.
THETA_MAX = 1e8
_LOG_MIN, _LOG_MAX = float(np.log(1e-6)), float(np.log(THETA_MAX))
_GRID = np.log(
    [1e-6, 1e-3, 0.02, 0.07, 0.2, 0.5, 1.2, 3.0, 8, 25, 100]
).tolist()
_MAX_ITER = 200
_HALVINGS = 40
#: Half the Newton decrement (the rise in log-likelihood a full step
#: promises) below which that step is the last: the next would be of the
#: order of its square.
_LAST_STEP = 1e-9
#: The log-normal rule: nodes, the furthest apart they can be, and how far
#: the log-integrand falls at its ends.
_NODES = 201
_STEP = 0.25
_DROP = 42.0


def _tail_series(z: npt.NDArray, terms: int = 14) -> tuple:
    """``g(z) = (log(1 + z) - z / (1 + z)) / z^2`` and its derivative, by
    their series where ``z`` is small."""
    g, dg = np.empty(z.shape), np.empty(z.shape)
    small = z < 1e-2
    s, b = z[small], z[~small]
    k = np.arange(terms)
    coef = (-1.0) ** k * (k + 1) / (k + 2)
    g[small] = np.polynomial.polynomial.polyval(s, coef)
    dg[small] = np.polynomial.polynomial.polyval(s, (k * coef)[1:])
    g[~small] = (np.log1p(b) - b / (1 + b)) / b**2
    dg[~small] = 1.0 / (b * (1 + b) ** 2) - 2.0 * g[~small] / b
    return g, dg


def _gamma_terms(D: npt.NDArray, A: npt.NDArray, t: float) -> tuple:
    top = int(D.max(initial=0.0))
    k = np.arange(top)
    whole = D.astype(int)

    def upto(values: npt.NDArray) -> npt.NDArray:
        return np.r_[0.0, np.cumsum(values)][whole]

    z = t * A
    psi = upto(np.log1p(k * t)) - D * np.log1p(z) - np.log1p(z) / t
    psi_a = -(1 + t * D) / (1 + z)
    psi_aa = t * (1 + t * D) / (1 + z) ** 2
    g, dg = _tail_series(z)
    psi_t = upto(k / (1 + k * t)) - D * A / (1 + z) + A**2 * g
    psi_tt = -upto((k / (1 + k * t)) ** 2) + D * (A / (1 + z)) ** 2 + A**3 * dg
    psi_at = (A - D) / (1 + z) ** 2
    return psi, psi_a, psi_aa, psi_t, psi_at, psi_tt


def _lognormal_terms(D: npt.NDArray, A: npt.NDArray, t: float) -> tuple:
    """By a trapezoid rule in ``w = log u`` about the integrand's mode, out
    to where it has fallen by ``e^-42``: the integral and, with the same
    nodes, the posterior moments its derivatives are."""

    def h(w: npt.NDArray) -> npt.NDArray:
        return D * w - A * np.exp(w) - w**2 / (2 * t)

    w = np.zeros(D.size)
    for _ in range(500):
        rate = A * np.exp(w)
        step = np.clip((D - rate - w / t) / (rate + 1 / t), -1.0, 1.0)
        w = w + step
        if np.all(np.abs(step) <= 1e-12 * (1 + np.abs(w))):
            break
    top = h(w)
    scale = 1.0 / np.sqrt(A * np.exp(w) + 1 / t)
    ends = []
    for sign in (-1.0, 1.0):
        far = 4.0 * scale
        for _ in range(200):
            short = top - h(w + sign * far) < _DROP
            if not short.any():
                break
            far = np.where(short, 1.3 * far, far)
        ends.append(w + sign * far)
    lo, hi = ends
    # (a wide range, of a large variance, takes more of them)
    count = int(np.nanmax(hi - lo, initial=0.0) / _STEP) + 1
    count = min(max(count, _NODES), 20_001)
    nodes = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, count)
    # (an integrand that far out is 0, not 0 times infinity)
    u = np.exp(np.minimum(nodes, 700.0))
    log_f = D[:, None] * nodes - A[:, None] * u - nodes**2 / (2 * t)
    p = np.exp(log_f - top[:, None])
    total = p.sum(axis=1)
    psi = (
        top
        + np.log(total * (hi - lo) / (count - 1))
        - 0.5 * np.log(2 * np.pi * t)
    )
    p = p / total[:, None]

    def mean(v: npt.NDArray) -> npt.NDArray:
        return np.sum(p * v, axis=1)

    # The score of the N(0, theta) density in theta, and its derivative
    s = nodes**2 / (2 * t**2) - 1 / (2 * t)
    ds = -(nodes**2) / t**3 + 1 / (2 * t**2)
    m_u, m_s = mean(u), mean(s)
    du, dv = u - m_u[:, None], s - m_s[:, None]
    return psi, -m_u, mean(du**2), m_s, -mean(du * dv), mean(dv**2) + mean(ds)


def frailty_terms(
    D: npt.NDArray, A: npt.NDArray, theta: float, family: str
) -> tuple:
    """Each cluster's ``psi = log E[u^D e^{-uA}]`` and its derivatives:
    ``(psi, psi_A, psi_AA, psi_theta, psi_A_theta, psi_theta_theta)``.
    ``-psi_A`` is its frailty's mean given its history and ``psi_AA`` the
    variance.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent.regression._cox_frailty_engine import (
    ...     frailty_terms,
    ... )
    >>> D, A = np.array([3.0]), np.array([2.0])
    >>> # the gamma's posterior mean, (D + 1 / theta) / (A + 1 / theta)
    >>> float(-frailty_terms(D, A, 0.5, "gamma")[1][0])
    1.25
    """
    if theta <= 0:
        zero = np.zeros(A.shape)
        return -A, -np.ones(A.shape), zero, zero, zero, zero
    # (a numpy number, whose powers overflow to inf where a float's raise)
    t = np.float64(theta)
    if family == "gamma":
        return _gamma_terms(D, A, t)
    return _lognormal_terms(D, A, t)


class State:
    """A point ``(eta = log h, beta, theta)`` and what the last Newton
    search left there."""

    def __init__(
        self, eta: npt.NDArray, beta: npt.NDArray, theta: float
    ) -> None:
        self.eta, self.beta, self.theta = eta, beta, theta
        self.loglik = -np.inf
        self.converged = False


class CoxFrailtyEngine:
    """The marginal likelihood of start-stop rows with a frailty per
    cluster, the baseline's jumps profiled out.

    ``Z`` is centred and scaled by the caller, ``g`` is each row's cluster
    (0 to ``G - 1``), and log-likelihoods are less the constant that makes
    them the partial likelihood at ``theta = 0``.
    """

    def __init__(
        self,
        xl: npt.NDArray,
        xr: npt.NDArray,
        c: npt.NDArray,
        Z: npt.NDArray,
        g: npt.NDArray,
        G: int,
        family: str,
        tie_method: str,
    ) -> None:
        self.Z, self.g, self.G, self.family = Z, g, G, family
        self.p = Z.shape[1]
        event = c == 0
        #: Which rows are events, and where each row ends
        self.event, self.end = event, xr
        self.times, deaths = np.unique(xr[event], return_counts=True)
        self.D = np.bincount(g[event], minlength=G).astype(float)
        self.S = Z[event].sum(axis=0)
        efron = tie_method == "efron"
        size = deaths if efron else np.ones(deaths.size, dtype=int)
        first = np.r_[0, np.cumsum(size)]
        self.K = K = int(first[-1])
        #: Each jump's event time, and its events
        self.step_time = np.repeat(np.arange(deaths.size), size)
        self.d = np.ones(K) if efron else deaths.astype(float)
        self.a = first[np.searchsorted(self.times, xl, side="right")]
        self.b = first[np.searchsorted(self.times, xr, side="right")]
        rows, steps, less = [], [], []
        if efron:
            at = np.searchsorted(self.times, xr[event])
            for j, k in zip(np.flatnonzero(event), at):
                if deaths[k] > 1:
                    order = np.arange(1, deaths[k])
                    rows.append(np.full(order.size, j))
                    steps.append(first[k] + order)
                    less.append(order / deaths[k])
        none = np.zeros(0, dtype=int)
        self.rows = np.concatenate([none, *rows])
        self.steps = np.concatenate([none, *steps])
        self.less = np.concatenate([np.zeros(0), *less])
        self.constant = float(np.sum(self.d * np.log(self.d) - self.d))

    # -- sums over the rows at risk -----------------------------------------
    def to_rows(self, h: npt.NDArray) -> npt.NDArray:
        """Each row's cumulative baseline over its own interval."""
        H = np.r_[0.0, np.cumsum(h)]
        out = H[self.b] - H[self.a]
        if self.rows.size:
            out = out - np.bincount(
                self.rows, self.less * h[self.steps], minlength=out.size
            )
        return out

    def to_steps(self, V: npt.NDArray) -> npt.NDArray:
        """The sum of ``V``'s rows (``n x q``) at risk at each jump."""
        out = np.zeros((self.K + 1, V.shape[1]))
        np.add.at(out, self.a, V)
        np.subtract.at(out, self.b, V)
        out = np.cumsum(out, axis=0)[: self.K]
        if self.rows.size:
            np.subtract.at(out, self.steps, self.less[:, None] * V[self.rows])
        return out

    def risk_by_cluster(self, risk: npt.NDArray) -> npt.NDArray:
        """``R``, ``K x G``: each cluster's risk weight at each jump."""
        G, size = self.G, (self.K + 1) * self.G
        flat = np.bincount(self.a * G + self.g, risk, minlength=size)
        flat = flat - np.bincount(self.b * G + self.g, risk, minlength=size)
        out = np.cumsum(flat.reshape(self.K + 1, G), axis=0)[: self.K]
        if self.rows.size:
            np.subtract.at(
                out,
                (self.steps, self.g[self.rows]),
                self.less * risk[self.rows],
            )
        return out

    # -- the likelihood -----------------------------------------------------
    def _exposure(self, eta: npt.NDArray, beta: npt.NDArray) -> tuple:
        risk = np.exp(self.Z @ beta)
        H = self.to_rows(np.exp(eta))
        return risk, H, np.bincount(self.g, risk * H, minlength=self.G)

    def exposure(self, state: State) -> npt.NDArray:
        """Each cluster's cumulative intensity at frailty 1."""
        return self._exposure(state.eta, state.beta)[2]

    def value(
        self, eta: npt.NDArray, beta: npt.NDArray, theta: float
    ) -> float:
        with np.errstate(all="ignore"):
            A = self._exposure(eta, beta)[2]
            if not np.all(np.isfinite(A)) or np.any(A < 0):
                return -np.inf
            psi = frailty_terms(self.D, A, theta, self.family)[0]
            out = float(self.d @ eta + self.S @ beta + psi.sum())
        return out - self.constant if np.isfinite(out) else -np.inf

    def em_jumps(self, state: State) -> npt.NDArray:
        """Breslow's jumps with each cluster's posterior mean frailty at
        ``state`` as its weight (the EM step), on the log scale."""
        risk, _, A = self._exposure(state.eta, state.beta)
        u = -frailty_terms(self.D, A, state.theta, self.family)[1]
        return np.log(self.d) - np.log(
            self.to_steps((u[self.g] * risk)[:, None])[:, 0]
        )

    def start(self, beta: npt.NDArray) -> State:
        """The Cox model's baseline at ``beta``."""
        state = State(np.log(self.d), np.asarray(beta, dtype=float), 0.0)
        state.eta = self.em_jumps(state)
        return state

    def _system(self, state: State, log_theta: bool) -> dict:
        """The gradient at ``state`` and the pieces of the information:
        the jumps' block (through ``solve``), the block of ``beta`` (and
        ``log theta`` with ``log_theta``) and the cross block."""
        theta, p = state.theta, self.p
        risk, H, A = self._exposure(state.eta, state.beta)
        h = np.exp(state.eta)
        _, pa, paa, pt, pat, ptt = frailty_terms(self.D, A, theta, self.family)
        R = self.risk_by_cluster(risk)
        weight = pa[self.g] * risk
        expected = -h * (R @ pa)
        B = np.zeros((self.G, p))
        np.add.at(B, self.g, (risk * H)[:, None] * self.Z)
        cross = -h[:, None] * (
            R @ (paa[:, None] * B) + self.to_steps(weight[:, None] * self.Z)
        )
        block = -(B.T @ (paa[:, None] * B)) - self.Z.T @ (
            (weight * H)[:, None] * self.Z
        )
        g_e = self.S + self.Z.T @ (weight * H)
        if log_theta:
            pt, pat, ptt = (
                theta * pt,
                theta * pat,
                theta**2 * ptt + theta * pt,
            )
            cross = np.column_stack([cross, -h * (R @ pat)])
            side = -(B.T @ pat)
            block = np.block(
                [
                    [block, side[:, None]],
                    [side[None, :], np.array([[-ptt.sum()]])],
                ]
            )
            g_e = np.r_[g_e, pt.sum()]
        return {
            "g_eta": self.d - expected,
            "g_e": g_e,
            "solve": self._jump_solver(R, h, expected, paa),
            "cross": cross,
            "block": block,
        }

    def _jump_solver(
        self,
        R: npt.NDArray,
        h: npt.NDArray,
        delta: npt.NDArray,
        paa: npt.NDArray,
    ) -> Any:
        """The solver of the jumps' information, ``diag(delta) - U U'``
        with ``U = diag(h) R diag(sqrt(psi_AA))``."""
        if not np.any(paa > 0):
            return lambda b: b / delta[:, None]
        U = h[:, None] * R * np.sqrt(np.maximum(paa, 0.0))
        if self.K <= self.G:
            whole = cho_factor(np.diag(delta) - U @ U.T, lower=True)
            return lambda b: cho_solve(whole, b)
        scaled = U / delta[:, None]
        small = cho_factor(np.eye(self.G) - U.T @ scaled, lower=True)

        def solve(b: npt.NDArray) -> npt.NDArray:
            own = b / delta[:, None]
            return own + scaled @ cho_solve(small, U.T @ own)

        return solve

    # -- the maximum --------------------------------------------------------
    def newton(
        self,
        state: State,
        free_beta: bool = True,
        log_theta: bool = False,
        max_iter: int = _MAX_ITER,
    ) -> State:
        """The maximum from ``state`` over the jumps, ``beta`` (unless
        held) and, with ``log_theta``, ``theta``."""
        p = self.p
        out = State(state.eta.copy(), state.beta.copy(), state.theta)
        value = self.value(out.eta, out.beta, out.theta)
        for _ in range(max_iter):
            with np.errstate(all="ignore"):
                try:
                    move, rise = self._move(out, free_beta, log_theta)
                except (np.linalg.LinAlgError, ValueError):
                    break
            if not np.isfinite(rise) or rise < 0:
                break
            last = rise < _LAST_STEP
            t = 1.0
            for _ in range(_HALVINGS):
                eta = out.eta + t * move[: self.K]
                beta = out.beta + t * move[self.K : self.K + p]
                theta = out.theta
                if log_theta:
                    theta *= float(np.exp(np.clip(t * move[-1], -3.0, 3.0)))
                new = self.value(eta, beta, theta)
                if new >= value or (last and np.isfinite(new)):
                    break
                t /= 2
            else:
                break
            out.eta, out.beta, out.theta, value = eta, beta, theta, new
            if last:
                out.converged = True
                break
        out.loglik = value
        return out

    def _move(
        self, state: State, free_beta: bool, log_theta: bool
    ) -> tuple[npt.NDArray, float]:
        s = self._system(state, log_theta)
        keep = np.r_[
            np.full(self.p, free_beta), np.full(int(log_theta), True)
        ].astype(bool)
        cross = s["cross"][:, keep]
        solved = s["solve"](np.column_stack([s["g_eta"], cross]))
        J = solved[:, 1:]
        d_e = np.zeros(keep.size)
        if keep.any():
            schur = s["block"][np.ix_(keep, keep)] - cross.T @ J
            np.linalg.cholesky((schur + schur.T) / 2)  # a maximum's sign
            d_e[keep] = np.linalg.solve(
                (schur + schur.T) / 2,
                s["g_e"][keep] - cross.T @ solved[:, 0],
            )
        d_eta = solved[:, 0] - J @ d_e[keep]
        rise = 0.5 * float(s["g_eta"] @ d_eta + s["g_e"][keep] @ d_e[keep])
        return np.r_[d_eta, d_e], rise

    def at_theta(self, state: State, theta: float) -> State:
        """The maximum at ``theta`` from ``state``."""
        return self.newton(State(state.eta, state.beta, float(theta)))

    def maximise(self, null: State) -> tuple[State, bool]:
        """The maximum over ``theta`` too, from the model without frailty,
        and whether the search ran to the largest ``theta``. ``theta = 0``
        where no other is better."""
        solved: list[State] = []
        best, last = 0, null
        grid = list(_GRID)
        for k, log_theta in enumerate(grid):
            last = self.at_theta(last, np.exp(log_theta))
            solved.append(last)
            if last.loglik > solved[best].loglik:
                best = k
            elif last.loglik < solved[best].loglik - 20.0:
                break
            if best == k == len(grid) - 1 and log_theta < _LOG_MAX:
                # (the loop goes on to what is added)
                grid.append(min(log_theta + float(np.log(4.0)), _LOG_MAX))
        lower = grid[max(best - 1, 0)]
        upper = grid[min(best + 1, len(grid) - 1)]

        def bounded(tol: float) -> State:
            res = minimize_scalar(
                lambda v: -self.at_theta(solved[best], np.exp(v)).loglik,
                bounds=(lower, upper),
                method="bounded",
                options={"xatol": tol},
            )
            return self.at_theta(solved[best], np.exp(res.x))

        near = bounded(1e-2)
        top = near.loglik
        found = self.newton(near, log_theta=True)
        inside = lower - 1.0 <= np.log(found.theta) <= upper + 1.0
        if not (found.converged and inside and found.loglik >= top - 1e-9):
            found = bounded(1e-8)
        if found.loglik <= null.loglik + 1e-9 or found.theta < 2e-6:
            return null, False
        return found, bool(_LOG_MAX - np.log(found.theta) < 1e-3)

    # -- what the maximum says ----------------------------------------------
    def information(self, state: State, log_theta: bool) -> "tuple | None":
        """At ``state``: the solver of the jumps' block, ``J`` (the solve
        of the cross block) and the covariance of ``(beta[, log theta])``
        with the jumps profiled out; ``None`` where the information is
        not positive definite."""
        with np.errstate(all="ignore"):
            try:
                s = self._system(state, log_theta)
                J = s["solve"](s["cross"])
                schur = s["block"] - s["cross"].T @ J
                schur = (schur + schur.T) / 2
                if schur.size:
                    np.linalg.cholesky(schur)
                cov = np.linalg.inv(schur)
            except (np.linalg.LinAlgError, ValueError):
                return None
        if not np.all(np.isfinite(cov)):
            return None
        return s["solve"], J, cov

    def gradient(self, state: State) -> tuple[npt.NDArray, float]:
        """The log-likelihood's gradient in ``beta`` and ``theta`` at the
        jumps of ``state`` (the profile's, where they maximise it)."""
        risk, H, A = self._exposure(state.eta, state.beta)
        _, pa, _, pt, _, _ = frailty_terms(self.D, A, state.theta, self.family)
        if state.theta <= 0:
            # (the limit at 0 of either family's, sum D = sum A at the
            # jumps' maximum)
            pt = ((self.D - A) ** 2 - self.D) / 2
        return (
            self.S + self.Z.T @ (pa[self.g] * risk * H),
            float(np.sum(pt)),
        )
