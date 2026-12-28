"""The limit of a location and scale family on data that are all truncated on
one side, for the likelihood-ratio bounds of its parameters.

Where every unit has an entry time (``tl``), only the shape of the law past the
entries counts. As the location runs off below them, that shape tends to an
exponential law of the time (of its log, for a LogNormal, a Weibull or a
LogLogistic: a Pareto) at some rate ``k``: for the Normal with ``sigma``
growing as the root of the distance, for the Logistic at ``sigma = 1 / k``.
Where every unit has an exit time (``tr``) the same is so above them. The
likelihood tends to the exponential law's, so where that is within a bound's
level the parameters that run off have no end on that side
(``ParametricProblem.limit_nlls``). The walk alone gave up on the way, at a
number of its own.

That is Theorem 1 of ``docs/proofs/truncated.rst`` (case 2a, and the end of its
proof), with the units' entries as different as they are: the density past an
entry tends to the exponential one uniformly on bounded sets, so every unit's
term tends to its own at once. A unit without an entry time may be there if it
was found failed: its chance tends to 1.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

#: What the limit's log-likelihood is lowered by, as a share of it: more than
#: its rounding, so that a side is never called open for that alone.
_ROUNDING = 1e-11

#: By the sign of ``k``, the sides of the parameters that run to the limit, as
#: ``(index, direction)``. The scale grows without end where the tail on that
#: side falls faster than an exponential one; elsewhere it tends to ``1 / k``.
_SIDES: dict[str, dict[int, tuple]] = {
    "Normal": {1: ((0, -1.0), (1, 1.0)), -1: ((0, 1.0), (1, 1.0))},
    "Gumbel": {1: ((0, -1.0), (1, 1.0)), -1: ((0, 1.0),)},
    "GumbelLEV": {1: ((0, -1.0),), -1: ((0, 1.0), (1, 1.0))},
    "Logistic": {1: ((0, -1.0),), -1: ((0, 1.0),)},
    # (alpha, and beta, which is 1 over the scale of the log)
    "Weibull": {1: ((0, -1.0), (1, -1.0)), -1: ((0, 1.0),)},
    "LogLogistic": {1: ((0, -1.0),), -1: ((0, 1.0),)},
}
_SIDES["LogNormal"] = _SIDES["Normal"]
_OF_LOG = ("LogNormal", "Weibull", "LogLogistic")


def _log_chance(k: float, low: Any, high: Any) -> Any:
    """The log of the integral of ``exp(-k y)`` from ``low`` to ``high``, one
    of which may be infinite."""
    a = k * low if k > 0 else k * high
    width = high - low
    size = abs(k) * width
    with np.errstate(all="ignore"):
        share = np.where(size < 1e-8, size, -np.expm1(-size))
        return -a + np.log(share) - np.log(abs(k))


def _exponential_nll(
    x: Any, c: npt.NDArray, n: npt.NDArray, t: npt.NDArray, log: bool
) -> Callable[[float], float]:
    """The negative log-likelihood of the exponential law in the windows, as
    a function of its rate."""
    low, high = x if isinstance(x, tuple) else (x, x)
    exact = c == 0
    jacobian = 0.0
    if log:
        jacobian = float(np.sum(n[exact] * np.log(low[exact])))
        with np.errstate(all="ignore"):
            low, high = np.log(low), np.log(high)
            t = np.log(np.maximum(t, 0.0))
    start = np.where(c == -1, t[:, 0], low)
    end = np.where(c == 1, t[:, 1], high)
    # (from one place, so that nothing large cancels)
    ref = float(np.median(np.where(np.isfinite(low), low, high)))
    y, start, end, t = low - ref, start - ref, end - ref, t - ref
    # Found failed with no entry time, or running with no exit time
    before = (c == -1) & ~np.isfinite(t[:, 0])
    after = (c == 1) & ~np.isfinite(t[:, 1])

    def nll(k: float) -> float:
        with np.errstate(all="ignore"):
            seen = np.where(exact, -k * y, _log_chance(k, start, end))
            window = _log_chance(k, t[:, 0], t[:, 1])
            sure = before if k > 0 else after
            part = np.where(sure, 0.0, seen - window)
            total = float(np.sum(n * part)) - jacobian
        return -total if np.isfinite(total) else np.inf

    return nll


def tail_limit_nlls(neg_ll: Any, params: Any, data: Any, dist: Any) -> dict:
    """The least negative log-likelihood of the exponential laws that ``dist``
    tends to on ``data``, by the side of a parameter that runs to them;
    empty where there is none: a unit without a window on that side that did
    not fail before it, or a likelihood ``neg_ll`` that is not the
    distribution's own."""
    # (it imports this module's own users)
    from .distributions._limits import plain_likelihood

    sides = _SIDES.get(dist.name)
    if sides is None or not plain_likelihood(dist, neg_ll, params, data):
        return {}
    t = np.asarray(data.t, dtype=float)
    late, early = np.isfinite(t[:, 0]), np.isfinite(t[:, 1])
    if dist.name in _OF_LOG:
        late &= t[:, 0] > 0
    c = np.asarray(data.c)
    late, early = late | (c == -1), early | (c == 1)
    x = np.asarray(data.x, dtype=float)
    ends = (x[:, 0], x[:, 1]) if x.ndim == 2 else x
    n = np.asarray(data.n, dtype=float)
    if getattr(data, "w", None) is not None:
        return {}
    out: dict = {}
    for sign, there in ((1, late), (-1, early)):
        if not np.all(there):
            continue
        nll = _exponential_nll(ends, c, n, t, dist.name in _OF_LOG)
        known = np.concatenate([x[c == 0].ravel(), x[c == 2].ravel()])
        if dist.name in _OF_LOG:
            known = np.log(known[known > 0])
        wide = float(np.ptp(known)) if known.size else 0.0
        if not wide > 0:
            continue
        # The least over the rate: a look along its log, then a line search
        logs = np.linspace(-14.0, 9.0, 47) - np.log(wide)
        at = np.array([nll(sign * float(np.exp(u))) for u in logs])
        j = int(np.argmin(at))
        if not np.isfinite(at[j]):
            continue
        best = minimize_scalar(
            lambda u, sign=sign: nll(sign * float(np.exp(u))),
            bounds=(logs[max(j - 1, 0)], logs[min(j + 1, len(logs) - 1)]),
            method="bounded",
            options={"xatol": 1e-9},
        )
        least = min(float(best.fun), float(at[j]))
        least += _ROUNDING * max(abs(least), float(np.sum(n)))
        for side in sides[sign]:
            out[side] = min(out.get(side, np.inf), least)
    return out


#: How far a start for the profile is looked for: the points along the free
#: parameter, on a scale whose steps grow with the distance from the data
_LOOK = 36


def tail_starts(searches: Any, theta: Any, idx: int) -> list:
    """A start for the profile of parameter ``idx`` at its value in
    ``theta``: the least over the other one, from a look along it. The
    searches move by the estimate's standard errors, and those of a fit that
    ran off towards the exponential law are many times the data's range:
    nearer in they stopped short of the least, and read a crossing there or
    none. Only where there is such a law (``tail_limit_nlls``)."""
    limits = searches._lr_family_limits()
    dist = searches.dist
    if dist.name not in _SIDES or not limits:
        return []
    log = dist.name in _OF_LOG
    x = np.asarray(searches.surv_data.x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    with np.errstate(all="ignore"):
        y = np.log(x[x > 0]) if log else x
    middle, wide = float(np.median(y)), float(np.ptp(y))
    if not wide > 0:
        return []
    at = np.array(theta, dtype=float)
    positive = log and dist.name != "LogNormal"

    def put(j: int, u: float) -> Any:
        th = at.copy()
        th[j] = u
        return th

    if idx == 0:
        # The spread, by its log: from the data's to the location's distance
        held = float(np.log(at[0])) if positive else float(at[0])
        top = np.log(wide + abs(held - middle)) + 3.0
        looks = np.linspace(np.log(wide) - 6.0, top, _LOOK)
        turn = -1.0 if positive else 1.0

        def there(u: float) -> Any:
            return put(1, float(np.exp(turn * u)))

    else:
        # The location: near the data, and out on the side it runs off to
        side = max(d for i, d in limits if i == 0)
        looks = np.linspace(-3.0, 16.0, _LOOK)

        def there(u: float) -> Any:
            v = middle + side * wide * float(np.sinh(u))
            return put(0, float(np.exp(v)) if positive else v)

    def nll(u: float) -> float:
        value = float(searches._lr_raw_neg_ll(there(u)))
        return value if np.isfinite(value) else np.inf

    with np.errstate(all="ignore"):
        values = [nll(float(u)) for u in looks]
        j = int(np.argmin(values))
        if not np.isfinite(values[j]):
            return []
        best = minimize_scalar(
            nll,
            bounds=(looks[max(j - 1, 0)], looks[min(j + 1, _LOOK - 1)]),
            method="bounded",
            options={"xatol": 1e-8},
        )
    return [there(float(best.x if best.fun <= values[j] else looks[j]))]
