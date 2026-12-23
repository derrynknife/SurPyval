"""
A second look at a likelihood-ratio bound on a regression's quantile whose
search came to rest far out (``FarEnd``).

On truncated data the region can go on without end, and the search then
stops at any number on its way; or go on past a gap, values that are
rejected, that the search stepped over, and a bound ends at the gap (an
interval is one piece). The quantile is held at values out from the
estimate's and the other parameters refitted.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.search import central_gradient
from surpyval.univariate._lr_outline import subtraction_lost

#: The values looked at, from the estimate's (in the log of the quantile).
WALK = np.concatenate([np.arange(0.5, 12.0, 0.5), np.arange(12.0, 41.0, 4.0)])
#: How many likelihoods a side is looked at with before it is left as not
#: settled: some 20 seconds. Six samples of 11 units took up to 11,000.
_BUDGET = 30_000

#: Where ``widely`` starts from: how far each coordinate is moved, in parts
#: of its way from the estimate.
_PARTS = (0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 4.0, -4.0)

#: A deviance and the point it is at.
_Refit = tuple[float, npt.NDArray]


class _GaveUp(Exception):
    """A side has asked for more than its ``_BUDGET``."""


class FarEnd:
    """The side ``way`` (1 upper, -1 lower) of the bound on ``psi_of``, a
    function of the parameters, over the region at ``crit`` of
    ``searches``, whose ``free`` parameters are searched."""

    def __init__(
        self,
        searches: Any,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        way: float,
    ) -> None:
        self.s, self.psi_of, self.free = searches, psi_of, free
        self.crit, self.way = crit, way
        self.coords = searches._lr_coords()[0]
        self.u_hat = searches._lr_ray_excess(free, crit)[1]
        self.scale = searches._lr_wald_factor(free)
        self.nll_hat = searches._lr_reference_nll()
        #: The points inside the region: value, deviance and place
        self.path = [(self.psi(self.u_hat), 0.0, self.u_hat)]
        self.left = _BUDGET
        data = searches.surv_data
        window = np.isfinite(data.x_tl) & np.isfinite(data.x_tr)
        self.window = (data.x_tl[window], data.x_tr[window])
        self.rows, self.n = data.Z_t[window], data.n_t[window]

    def theta_of(self, u: npt.NDArray) -> npt.NDArray:
        theta = np.array(self.s.params, dtype=float)
        theta[self.free] = [
            self.coords[j].from_u(v) for j, v in zip(self.free, u)
        ]
        return theta

    def psi(self, u: npt.NDArray) -> float:
        return self.psi_of(self.theta_of(u))

    def _lost(self, theta: npt.NDArray) -> bool:
        """Whether the windows' probabilities have lost their digits: a
        regression's likelihood takes each from ``ff`` alone."""
        if not self.n.size:
            return False
        ff = self.s.fitted.model.ff
        low, high = (ff(t, self.rows, *theta) for t in self.window)
        never = np.full(self.n.shape, np.inf)
        return subtraction_lost(low, high, never, never, self.n)

    def deviance(self, u: npt.NDArray) -> float:
        """The deviance at ``u``; infinity where it is rounding error (well
        below the estimate's own, or a window's digits lost)."""
        self.left -= 1
        if self.left < 0:
            raise _GaveUp
        theta = self.theta_of(u)
        d = 2.0 * (self.s._lr_raw_neg_ll(theta) - self.nll_hat)
        return np.inf if d < -1e-3 or self._lost(theta) else float(d)

    def refit(self, at: float, start: npt.NDArray) -> _Refit:
        """The least deviance with the function held at ``at``, by its
        slopes from ``start``."""
        from scipy.optimize import minimize

        def f(z: npt.NDArray) -> float:
            return self.deviance(start + self.scale @ z)

        def held(z: npt.NDArray) -> float:
            return self.psi(start + self.scale @ z) - at

        found = minimize(
            f,
            np.zeros(len(self.free)),
            jac=lambda z: central_gradient(f, z),
            method="SLSQP",
            constraints={
                "type": "eq",
                "fun": held,
                "jac": lambda z: central_gradient(held, z),
            },
            options={"maxiter": 200, "ftol": 1e-9},
        )
        ok = np.isfinite(found.fun) and abs(held(found.x)) < 1e-6
        return (
            float(found.fun) if ok else np.inf,
            start + self.scale @ found.x,
        )

    def best(self, at: float, more: Sequence[npt.NDArray] = ()) -> _Refit:
        """The best refit at ``at`` from the nearest point of the path and
        from ``more``, or else on from the last two; and from the estimate
        where those are rejected."""
        near = min(self.path, key=lambda p: abs(p[0] - at))
        starts = [near[2], *more]
        if not more and len(self.path) > 1:
            (a, _, u_a), (b, _, u_b) = self.path[-2:]
            if a != b:
                starts.append(u_b + (u_b - u_a) * (at - b) / (b - a))
        low = min((self.refit(at, u) for u in starts), key=lambda t: t[0])
        if not low[0] <= self.crit:
            low = min(low, self.refit(at, self.u_hat), key=lambda t: t[0])
        return low

    def widely(self, at: float, low: _Refit) -> _Refit:
        """``low``, a rejected refit at ``at``, or a better one. The
        likelihood can have several valleys far out, and a refit by its
        slopes stays in the one it starts in: a value is rejected only
        where searches without them are rejected too, from around the one
        found, each coordinate moved by half and by all of its way from
        the estimate. The coordinate that the function moves with most is
        solved for."""
        from scipy.optimize import minimize

        u = low[1]
        pivot = int(np.argmax(np.abs(central_gradient(self.psi, u))))
        rest = [j for j in range(len(u)) if j != pivot]

        def on(v: npt.NDArray) -> npt.NDArray | None:
            w = u.copy()
            w[rest] = v
            for _ in range(8):
                off = self.psi(w) - at
                if abs(off) < 1e-9 * max(1.0, abs(at)):
                    return w
                h = 1e-4 * max(1.0, abs(w[pivot]))
                w[pivot] += h
                rise = (self.psi(w) - at - off) / h
                w[pivot] -= h + off / rise
            return None

        def f(v: npt.NDArray) -> float:
            w = on(v)
            d = np.nan if w is None else self.deviance(w)
            return d if np.isfinite(d) else np.inf

        for j in rest:
            far = abs(u[j] - self.u_hat[j]) + abs(self.scale[j, j])
            for part in _PARTS:
                start = u.copy()
                start[j] += part * far
                found = minimize(
                    f,
                    start[rest],
                    method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-7},
                )
                w = on(found.x)
                if w is not None and found.fun < low[0]:
                    low = (float(found.fun), w)
                if low[0] <= self.crit:
                    return low
        return low

    def between(self, at: float, low: _Refit) -> float:
        """The value at which the deviance passes ``crit``, between the
        last point of the path and ``at``, rejected (``low``): bracketed by
        ``best``, and the value just past it then looked at ``widely``,
        which can put the end further out."""
        while True:
            (a, d_a, _), (b, (d_b, u_b)) = self.path[-1], (at, low)
            for n in range(60):
                if abs(b - a) <= 1e-9:
                    break
                # (on the line between the two; every third time halfway)
                part = (self.crit - d_a) / (d_b - d_a) if n % 3 else 0.5
                v = a + (b - a) * min(max(part, 1e-4), 1 - 1e-4)
                d, u = min(
                    self.best(v), self.best(v, [u_b]), key=lambda t: t[0]
                )
                if d > self.crit:
                    b, d_b, u_b = v, d, u
                else:
                    a, d_a = v, d
                    self.path.append((v, d, u))
            v = b + 0.01 * self.way
            d, u = self.widely(v, self.best(v, [u_b]))
            if d > self.crit:
                return float(a)
            self.path.append((v, d, u))

    def find(self, stop: float) -> tuple[float | None, bool]:
        """The first value out from the estimate's that the region does not
        reach, or ``None`` where it reaches every one looked at; and
        whether the region is seen to have an end: that one, or ``stop``,
        where the search came to rest."""
        if self.scale is None:
            return None, False
        with np.errstate(all="ignore"):
            try:
                return self._find(stop)
            except _GaveUp:
                return None, False

    def _find(self, stop: float) -> tuple[float | None, bool]:
        psi_hat = self.path[0][0]
        for step in WALK:
            at = psi_hat + self.way * float(step)
            low = self.best(at)
            if low[0] > self.crit:
                low = self.widely(at, low)
            if not np.isfinite(low[0]):
                break
            if low[0] > self.crit:
                return self.between(at, low), True
            self.path.append((at, *low))
        d, u = self.best(stop)
        if not abs(d - self.crit) <= 1e-3 * self.crit:
            return None, False
        self.path.append((stop, d, u))
        past = stop + self.way
        d = self.widely(past, self.best(past))[0]
        return None, bool(np.isfinite(d) and d > self.crit)
