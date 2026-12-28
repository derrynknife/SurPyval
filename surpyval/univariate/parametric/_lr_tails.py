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
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize_scalar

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


class _Law(NamedTuple):
    """An exponential law that a family tends to on some data."""

    #: 1 where every unit has an entry time (the location runs down), -1
    #: where every one has an exit time
    sign: int
    #: The negative log-likelihood as a function of the rate, and the log of
    #: the rate at its least
    nll: Callable[[float], float]
    log_rate: float
    least: float
    #: The middle and the range of the times (of their logs)
    middle: float
    wide: float


def _laws(data: Any, dist: Any) -> list[_Law]:
    """The exponential laws that ``dist`` tends to on ``data``: none where a
    unit has no window on that side and did not fail before it."""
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
        # The least over the rate: a look along its log, then a line search
        logs = np.linspace(-14.0, 9.0, 47) - np.log(wide)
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
        lower = best.fun <= at[j]
        least = float(best.fun if lower else at[j])
        least += _ROUNDING * max(abs(least), float(np.sum(n)))
        rate = float(best.x if lower else logs[j])
        out.append(_Law(sign, nll, rate, least, float(np.median(known)), wide))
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
    for law in _laws(data, dist):
        for side in sides[law.sign]:
            out[side] = min(out.get(side, np.inf), law.least)
    return out


#: How far out the members are that a function is looked at along, in units of
#: the scale of the exponential law, and the most that the log of a time may be
_FAR_OUT = 480.0
_MOST_LOG = 600.0


def _member(name: str, law: _Law, rate: float, size: float) -> npt.NDArray:
    """A member on the way of Theorem 1 to the exponential law at ``rate``,
    with its location ``size`` or more of that law's scales away."""
    turned = {"Gumbel": "GumbelLEV", "GumbelLEV": "Gumbel"}
    kind = {"LogNormal": "Normal", "LogLogistic": "Logistic"}.get(name, name)
    kind = "Gumbel" if name == "Weibull" else kind
    if law.sign < 0:
        kind = turned.get(kind, kind)
    spread, away = size / rate, size
    if kind == "Normal":
        away = size * size
    elif kind == "Gumbel":
        away = size * np.log(size)
    else:
        spread = 1.0 / rate
    place = law.middle - law.sign * away / rate
    if name in ("Weibull", "LogLogistic"):
        return np.array([np.exp(place), 1.0 / spread])
    return np.array([place, spread])


def _ways_out(searches: Any, crit: float) -> list[list[npt.NDArray]]:
    """Members on the way to each exponential law that the critical value
    ``crit`` allows, at the least, the most and the best rate that it does,
    where the sides of the parameters that run to it have no end. Kept."""
    kept = searches.__dict__.setdefault("_lr_ways_out", {})
    key = (np.asarray(searches.params, dtype=float).tobytes(), float(crit))
    if key in kept:
        return kept[key]
    out: list[list[npt.NDArray]] = []
    dist = searches.dist
    if searches._lr_family_limits() and dist.name in _SIDES:
        most = searches._lr_reference_nll() + crit / 2.0
        for law in _laws(searches.surv_data, dist):
            sides = _SIDES[dist.name][law.sign]
            if not law.least < most or any(
                np.isfinite(v) and v != 0.0
                for v in (
                    searches._lr_param_side(i, crit, d) for i, d in sides
                )
            ):
                continue

            def over(u: float, law: _Law = law) -> float:
                nll = law.nll(law.sign * float(np.exp(u)))
                return min(nll, 1e300) - most

            rates = [law.log_rate]
            for way in (-1.0, 1.0):
                step = 0.25
                while step < 64.0 and over(law.log_rate + way * step) < 0:
                    step *= 2.0
                if step < 64.0:
                    u = brentq(over, law.log_rate, law.log_rate + way * step)
                    # (inside: a rate that the level allows)
                    rates.append(u - way * 1e-6 * abs(u - law.log_rate))
            for u in rates:
                rate, size = float(np.exp(u)), _FAR_OUT
                if dist.name in ("Weibull", "LogLogistic"):
                    # (as far as a double holds alpha)
                    room = _MOST_LOG * rate
                    size = min(size, room)
                    if dist.name == "Weibull" and law.sign > 0:
                        size = min(size, room / np.log(max(room, 3.0)))
                if size >= 16.0:
                    sizes = size * np.array([0.125, 0.25, 0.5, 1.0])
                    out.append(
                        [_member(dist.name, law, rate, v) for v in sizes]
                    )
    kept[key] = out
    return out


def open_ends(
    searches: Any,
    psi: Callable[[npt.NDArray], float],
    crit: float,
    ends: tuple[float, float],
) -> tuple[bool, bool]:
    """Whether the bounds of a function ``psi`` of the parameters have no end
    below, and above, as it runs off to that end of its scale (``ends``) along
    the members that tend to an exponential law which ``crit`` allows
    (``_ways_out``). Every quantile does, to the side that the location runs
    off to: its distance from the location is less than the location's own."""
    low = high = False
    if not crit > 0:
        return low, high
    unit = 1.0
    if not max(map(abs, ends)) < 1e3:
        # (its own scale, and not the log or the logit)
        unit = float(np.ptp(np.asarray(searches.surv_data.x, dtype=float)))
    with np.errstate(all="ignore"):
        for way in _ways_out(searches, crit):
            v = np.array([float(psi(theta)) for theta in way])
            if np.isnan(v).any():
                continue
            v = np.clip(v, *ends)
            low |= bool(v[-1] == ends[0])
            high |= bool(v[-1] == ends[1])
            steps = np.diff(v)
            # (each time twice as far out: it goes on by as much, or more;
            # one that comes to rest goes on by less)
            grows = np.all(np.abs(steps[1:]) >= 0.95 * np.abs(steps[:-1]))
            if grows and abs(v[-1] - v[0]) > unit:
                low |= bool(np.all(steps < 0))
                high |= bool(np.all(steps > 0))
    return low, high


#: How far a start for the profile is looked for: the points along the free
#: parameter, on a scale whose steps grow with the distance from the data
_LOOK = 36
#: ... and how much higher than the lowest one still counts as it
_AS_LOW = 1e-8
#: The most steps, each half as long again as the last, out to a crossing
_STEPS = 60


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


def crossing(
    searches: Any, idx: int, crit: float, direction: float
) -> float | None:
    """Where the profile of parameter ``idx`` first reaches ``crit`` on a side
    that the engine left open: by the look along the other parameter
    (:func:`tail_start`), in steps of the data's range. The engine's walk goes
    by the standard errors of a fit that ran off, and does not trust the
    crossing it finds within a step of thousands of ranges. ``None`` where
    there is none in reach."""
    if not searches._lr_family_limits() or len(searches.params) != 2:
        return None
    log = searches.dist.name in _OF_LOG
    x = np.asarray(searches.surv_data.x, dtype=float).ravel()
    x = x[np.isfinite(x) & ((x > 0) | (not log))]
    unit = 1.0 if idx else float(np.ptp(np.log(x) if log else x))
    coord = searches._lr_coords()[0][idx]
    ref = searches._lr_reference_nll()
    if not unit > 0:
        return None

    def above(u: float) -> float:
        found = tail_start(searches, float(coord.from_u(u)), idx)
        out = np.nan if found is None else 2.0 * (found[0] - ref) - crit
        # (brentq takes no infinite value)
        return min(out, 1e300)

    at, step = float(coord.to_u(searches.params[idx])), 0.25 * unit
    if not above(at) < 0:
        return None
    for _ in range(_STEPS):
        there = at + direction * step
        if not coord.ends[0] < there < coord.ends[1]:
            return None
        if not above(there) < 0:
            break
        at, step = there, 1.5 * step
    else:
        return None
    # The first of them, where the profile turns within the step
    points = np.linspace(at, there, 9)
    for a, b in zip(points, points[1:]):
        end = above(b)
        if np.isnan(end):
            return None
        if end >= 0:
            break
    root = float(brentq(above, a, b, xtol=1e-12 * unit, rtol=1e-14))
    if not all(abs(above(root + s * 1e-6 * unit)) < 1e-3 for s in (-1, 1)):
        return None
    return float(coord.from_u(root))
