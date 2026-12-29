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

from ._tail_region import TailRegion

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


def _laws(data: Any, dist: Any) -> list[tuple[int, float]]:
    """The exponential laws that ``dist`` tends to on ``data``, each as the
    side (1 where every unit has an entry time and the location runs down, -1
    where every one has an exit time) and its least negative log-likelihood:
    none where a unit has no window on that side and did not fail before
    it."""
    t = np.asarray(data.t, dtype=float)
    late, early = np.isfinite(t[:, 0]), np.isfinite(t[:, 1])
    log = dist.name in _OF_LOG
    if log:
        late &= t[:, 0] > 0
    c = np.asarray(data.c)
    late, early = late | (c == -1), early | (c == 1)
    x = np.asarray(data.x, dtype=float)
    ends = (x[:, 0], x[:, 1]) if x.ndim == 2 else x
    n = np.asarray(data.n, dtype=float)
    if getattr(data, "w", None) is not None:
        return []
    out = []
    for sign, there in ((1, late), (-1, early)):
        if not np.all(there):
            continue
        nll = _exponential_nll(ends, c, n, t, log)
        # (the times of units still running too: one failure is enough)
        known = x[np.isfinite(x)]
        if log:
            known = np.log(known[known > 0])
        wide = float(np.ptp(known)) if known.size else 0.0
        if not wide > 0:
            continue
        # The least over the rate: a look along its log, then a line search.
        # (Groups in windows of their own can be 1e6 of its lengths apart.)
        logs = np.linspace(-14.0, 20.0, 103) - np.log(wide)
        at = np.array([nll(sign * float(np.exp(u))) for u in logs])
        j = int(np.argmin(at))
        if not np.isfinite(at[j]):
            continue
        best = minimize_scalar(
            lambda u, sign=sign, nll=nll: nll(sign * float(np.exp(u))),
            bounds=(logs[max(j - 1, 0)], logs[min(j + 1, len(logs) - 1)]),
            method="bounded",
            options={"xatol": 1e-9},
        )
        least = min(float(best.fun), float(at[j]))
        least += _ROUNDING * max(abs(least), float(np.sum(n)))
        out.append((sign, least))
    return out


def tail_limit_nlls(neg_ll: Any, params: Any, data: Any, dist: Any) -> dict:
    """The least negative log-likelihood of the exponential laws that ``dist``
    tends to on ``data`` (``_laws``), by the side of a parameter that runs to
    them; empty where there is none, or a likelihood ``neg_ll`` that is not
    the distribution's own."""
    # (it imports this module's own users)
    from .distributions._limits import plain_likelihood

    sides = _SIDES.get(dist.name)
    if sides is None or not plain_likelihood(dist, neg_ll, params, data):
        return {}
    out: dict = {}
    for sign, least in _laws(data, dist):
        for side in sides[sign]:
            out[side] = min(out.get(side, np.inf), least)
    return out


#: How far a start for the profile is looked for: the points along the free
#: parameter, on a scale whose steps grow with the distance from the data
_LOOK = 36
#: ... and how much higher than the lowest one still counts as it
_AS_LOW = 1e-8


def tail_start(
    searches: Any, value: float, idx: int
) -> tuple[float, float] | None:
    """The least negative log-likelihood with parameter ``idx`` at ``value``
    that a look along the other parameter finds, and that one's value there.
    The searches move by the estimate's standard errors, and those of a fit
    that ran off towards the exponential law are many times the data's range:
    nearer in they stopped short of the least, and read a crossing there or
    none. ``None`` where there is no such law (``tail_limit_nlls``)."""
    limits = searches._lr_family_limits()
    dist = searches.dist
    if dist.name not in _SIDES or not limits:
        return None
    log = dist.name in _OF_LOG
    x = np.asarray(searches.surv_data.x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    with np.errstate(all="ignore"):
        y = np.log(x[x > 0]) if log else x
    middle, wide = float(np.median(y)), float(np.ptp(y))
    if not wide > 0:
        return None
    positive = log and dist.name != "LogNormal"

    if idx == 0:
        # The spread, by its log: from the data's to the location's distance
        held = float(np.log(value)) if positive else value
        top = np.log(wide + abs(held - middle)) + 3.0
        looks = np.linspace(np.log(wide) - 6.0, top, _LOOK)
        turn = -1.0 if positive else 1.0

        def there(u: float) -> float:
            return float(np.exp(turn * u))

    else:
        # The location: near the data, and out on the side it runs off to
        ways = {d for i, d in limits if i == 0}
        side = max(ways)
        looks = np.linspace(-3.0, 16.0, _LOOK)
        if len(ways) > 1:
            looks = np.linspace(-16.0, 16.0, 2 * _LOOK - 9)

        def there(u: float) -> float:
            v = middle + side * wide * float(np.sinh(u))
            return float(np.exp(v)) if positive else v

    def nll(u: float) -> float:
        theta = np.full(2, value)
        theta[1 - idx] = there(u)
        out = float(searches._lr_raw_neg_ll(theta))
        return out if np.isfinite(out) else np.inf

    with np.errstate(all="ignore"):
        values = np.array([nll(float(u)) for u in looks])
        if not np.isfinite(np.min(values)):
            return None
        # (the nearest as low: level all the way out, the last is the lowest
        # by rounding alone, and a walk stops where a parameter is that far)
        low = np.flatnonzero(values <= np.min(values) + _AS_LOW)
        j = int(low[np.argmin(np.abs(looks[low]))]) if idx else int(low[0])
        best = minimize_scalar(
            nll,
            bounds=(looks[max(j - 1, 0)], looks[min(j + 1, looks.size - 1)]),
            method="bounded",
            options={"xatol": 1e-8},
        )
    if best.fun <= values[j]:
        return float(best.fun), there(float(best.x))
    return float(values[j]), there(float(looks[j]))


def region_of(searches: Any) -> TailRegion | None:
    """The region's measure (``_tail_region``), kept; ``None`` where the
    family tends to no exponential law on these data."""
    if (
        not searches._lr_family_limits()
        or searches.dist.name not in _SIDES
        or len(searches.params) != 2
        or searches._user_fixed_idx()
    ):
        return None
    key = (
        np.asarray(searches.params, dtype=float).tobytes(),
        id(searches.surv_data),
    )
    kept = searches.__dict__.get("_lr_tail_region")
    if kept is None or kept[0] != key:
        name = searches.dist.name
        inverse = name in ("Weibull", "LogLogistic")
        kept = (key, TailRegion(searches, name in _OF_LOG, inverse))
        searches.__dict__["_lr_tail_region"] = kept
    return kept[1] if kept[1].wide > 0 else None


def allows_a_law(searches: Any, crit: float) -> bool:
    """Whether ``crit`` allows an exponential law that the family tends to:
    the region has no end then."""
    limits = searches._lr_family_limits().values()
    best = searches._lr_reference_nll()
    return any(2.0 * (nll - best) < crit for nll in limits)
