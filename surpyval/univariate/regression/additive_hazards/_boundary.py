"""The last steps of an additive hazards fit that ends on the boundary of
its support.

The cumulative hazard and the hazard cannot be negative at an observation
(``AdditiveHazardsFitter._outside_support``). Where the likelihood would go
on rising past that limit its maximum is on it, and a search that only
meets the limit as a wall stops wherever it hits: on one set of 30 units it
was 0.6 short in the log-likelihood in one unit of time and not in another
(#2043). Along the limit the likelihood has an ordinary maximum, which
sequential quadratic programming finds: ``H`` and ``h`` at the observations
are the constraints, with their derivatives (Nocedal & Wright 2006, ch. 18).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from autograd import grad, hessian, jacobian, value_and_grad
from scipy.optimize import OptimizeResult, minimize

#: The share of the baseline's cumulative hazard (or hazard) that is left at
#: the observations held on the limit: inside it by less than the search's
#: own checks can see, and by more than rounding.
_LEFT = 1e-9
#: How often the search starts again from its own answer.
_TIMES = 3


def least_share(fitter: Any, data: Any, params: Any) -> tuple[float, float]:
    """The least share of the baseline's ``H`` (or ``h``, at an observed
    time) that the covariates leave at an observed point of ``data``, and
    the time of that point; ``(inf, nan)`` with none."""
    k = fitter.k_dist
    worst = (onp.inf, onp.nan)
    with onp.errstate(all="ignore"):
        for x, Z, observed in fitter._observed_points(data):
            pairs = [(fitter.Hf, fitter.Hf_dist)]
            if observed:
                pairs.append((fitter.hf, fitter.hf_dist))
            for f, f0 in pairs:
                v = onp.asarray(f(x, Z, *params), dtype=float).ravel()
                v0 = onp.broadcast_to(
                    onp.asarray(f0(x, *params[:k]), dtype=float).ravel(),
                    v.shape,
                )
                share = onp.where(v0 > 0, v / v0, onp.inf)
                i = int(onp.argmin(share))
                if share[i] < worst[0]:
                    worst = (float(share[i]), float(onp.ravel(x)[i]))
    return worst


class _Limits:
    """``H`` and ``h`` at the observed points less the share ``_LEFT`` of
    the baseline's, as the constraints of the search, and their derivatives
    in the parameters."""

    def __init__(self, fitter: Any, data: Any) -> None:
        self.k = int(fitter.k_dist)
        self.parts = []
        for x, Z, observed in fitter._observed_points(data):
            x = onp.asarray(x, dtype=float).ravel()
            Z = onp.asarray(Z, dtype=float)
            self.parts.append((fitter.Hf_dist, x, x[:, None] * Z))
            if observed:
                self.parts.append((fitter.hf_dist, x, Z))

    def value(self, params: npt.NDArray) -> npt.NDArray:
        base, beta = params[: self.k], params[self.k :]
        out = [
            (1 - _LEFT) * onp.asarray(f(x, *base), dtype=float) + A @ beta
            for f, x, A in self.parts
        ]
        return onp.concatenate(out)

    def slope(self, params: npt.NDArray) -> npt.NDArray:
        base = params[: self.k]
        rows = []
        for f, x, A in self.parts:
            of_base = (1 - _LEFT) * _in_the_parameters(f, x, base)
            rows.append(onp.hstack([of_base, A]))
        return onp.vstack(rows)


def _in_the_parameters(f: Any, x: npt.NDArray, base: Any) -> npt.NDArray:
    """The derivative of ``f(x, *base)`` in each of ``base``, ``(n, k)``:
    in one pass over parameters given for each ``x`` where the function
    takes them so."""
    n, k = x.size, len(base)
    each = onp.broadcast_to(onp.asarray(base, dtype=float), (n, k))
    try:
        out = onp.asarray(
            grad(lambda b: np.sum(f(x, *[b[:, j] for j in range(k)])))(
                onp.array(each)
            )
        )
        if out.shape == (n, k) and onp.all(onp.isfinite(out)):
            return out
    except (TypeError, ValueError, IndexError):
        pass
    whole = jacobian(lambda b: f(x, *b))(onp.asarray(base, dtype=float))
    return onp.asarray(whole, dtype=float).reshape(n, k)


def along_the_limit(
    fitter: Any,
    data: Any,
    neg_ll: Callable,
    free_ll: Callable,
    params_of: Callable,
    free: list[int],
    start: npt.NDArray,
    n_obs: float,
) -> Any:
    """The maximum of the likelihood with every observation inside the
    support, from ``start``, as an optimiser's result, or ``None`` where
    none higher is found. ``neg_ll(u)`` is the fit's likelihood in the
    coordinates it searches, ``params_of(u)`` its parameters (``free`` those
    that move, in the order of ``u``) and ``free_ll(params)`` the likelihood
    without the limit. The unit of each coordinate is the likelihood's own,
    so the answer does not depend on the unit of time."""
    limits = _Limits(fitter, data)
    of_u = value_and_grad(lambda u: free_ll(params_of(u)) / n_obs)
    each = grad(lambda u: np.sum(np.array(params_of(u))[np.array(free)]))
    u0 = onp.asarray(start, dtype=float)
    best = float(neg_ll(u0))
    found = None
    with onp.errstate(all="ignore"):
        try:
            curve = hessian(lambda u: free_ll(params_of(u)) / n_obs)(u0)
        except (TypeError, ValueError):
            return None
        curve = onp.abs(onp.diag(onp.asarray(curve, dtype=float)))
        usable = onp.isfinite(curve) & (curve > 0)
        unit = onp.where(usable, 1 / onp.sqrt(onp.where(usable, curve, 1)), 1)

        def slope(u: npt.NDArray) -> npt.NDArray:
            params = onp.asarray(params_of(u), dtype=float)
            return limits.slope(params)[:, free] * onp.asarray(each(u)) * unit

        size = onp.linalg.norm(slope(u0), axis=1)
        size = onp.where(onp.isfinite(size) & (size > 0), size, 1.0)
        for _ in range(_TIMES):
            at = u0

            def value(y: npt.NDArray, at: Any = at) -> tuple:
                v, g = of_u(at + unit * y)
                g = onp.asarray(g, dtype=float) * unit
                if onp.isfinite(v) and onp.all(onp.isfinite(g)):
                    return float(v), g
                return 1e10, onp.zeros(y.size)

            def left(y: npt.NDArray, at: Any = at) -> npt.NDArray:
                params = onp.asarray(params_of(at + unit * y), dtype=float)
                return onp.nan_to_num(limits.value(params) / size, nan=-1.0)

            def left_slope(y: npt.NDArray, at: Any = at) -> npt.NDArray:
                return onp.nan_to_num(slope(at + unit * y) / size[:, None])

            res = minimize(
                value,
                onp.zeros(u0.size),
                jac=True,
                method="SLSQP",
                constraints={"type": "ineq", "fun": left, "jac": left_slope},
                options={"ftol": 1e-12, "maxiter": 200},
            )
            u = at + unit * onp.asarray(res.x, dtype=float)
            v = float(neg_ll(u))
            if not (onp.isfinite(v) and v < best):
                break
            gained = best - v
            best, u0 = v, u
            found = OptimizeResult(x=u, fun=v, success=True)
            if gained < 1e-9 * n_obs:
                break
    return found
