r"""The laws that a GeneralizedGamma tends to on units seen through windows,
and members next to them.

On the log ``v`` of the age, a GeneralizedGamma's density is proportional to

.. math::
    \exp(a v - b e^{p v}), \qquad p = Q / \sigma, \quad a = 1 / (Q \sigma),
    \quad b = Q^{-2} e^{-p \mu} > 0,

``a`` and ``p`` of the sign of ``Q``, and that is all that a unit seen through
a window tells: the chance of a range is its share of the window's integral.
So the family can run off to any law that has such an integral over every
window and is a limit of these:

- ``b`` at 0: a density that is a power of the age inside the windows, with
  the other failures before or after every age in the data;
- ``p`` without end: such a power cut off at an age, falling from the cut on
  (``Q`` to minus infinity) or rising up to it (``Q`` to infinity). The power
  can be that of failures equally likely at every log age, where the windows
  that the law reaches have an end on its open side. Without windows it cannot
  (``distributions/_cut_off_laws``);
- ``a`` at 0, ``p`` held: ``exp(-b e^(p v))``, failures equally likely at every
  log age but for a soft end, of windows that are closed on the other side.

In a window without an end on the side where such a law has no end to its
integral, the failures are all out there: a unit still running has a chance of
1, and one that failed none. (A level law has none on either side:
:func:`_level_law`.)

(A law that gathers the failures at ages of the data has a likelihood of 0
where the failures at known ages differ.) A fit that is no more likely than
the best of these is not the maximum. They are found by a grid and a search
from its best, so that none is above the one found is not proven."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize, minimize_scalar
from scipy.special import exp1, ndtri, xlog1py, xlogy

from surpyval.utils.aliases import is_own
from surpyval.utils.no_maximum import estimates_only_active

from ._truncated_maximum import Rows, truncated_rows
from .ordinary_peak import is_ordinary_peak

#: The rows that a grid is looked at on, at most.
_FEW_ROWS = 500
#: How far below the best law a member next to it may be: less than what the
#: fitter calls equal.
_NEXT_TO = 1e-7

#: The logs of how steep a soft end may be, in the ages' stretch: beyond them
#: it is a cut or a power, and not told from one.
_ENDS = (-2.5, 14.0)
#: The shapes that a look goes through on each side of 0, how far out what it
#: ends at is believed, and the corners of the triangle that it starts from.
_SHAPES = (0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5, 8.0, 12.0, 20.0)
_FAR = 1e3
_CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

ADVICE = (
    "the data, seen through their windows, do not tell the distribution from "
    "that law: fit a family with fewer parameters, such as surpyval.Weibull "
    "or surpyval.LogNormal, or fix Q with `fixed={'Q': ...}`"
)


class Law(NamedTuple):
    """A law that the family tends to: its log-likelihood, its ``kind``
    (``"power"``, ``"cut"`` or ``"soft"``), the ``side`` its open end is on (1
    for a density that starts at ``at``, -1 for one that ends there), the
    ``power`` of the age that the density of the log age is proportional to,
    how ``steep`` a soft end is (``|p|``), and of a level law without an end
    the share of the failures that is ``later`` than the data."""

    log_likelihood: float
    kind: str
    side: int
    at: float = 0.0
    power: float = 0.0
    steep: float = 0.0
    later: float = 0.5

    def above(self, value: float) -> bool:
        """Whether a log-likelihood of ``value`` is above the law's by more
        than a member beside it can round to."""
        return value > self.log_likelihood + 1e-6 * max(1.0, abs(value) / 1e3)

    def in_words(self) -> str:
        """It, to follow "tends to"."""
        level = abs(self.power) < 1e-6
        rate = f"a density proportional to x**{self.power - 1.0:.4g}"
        if level:
            rate = "failures equally likely at every log age"
        if self.kind == "power":
            where = "before" if self.side > 0 else "after"
            where = "before and after" if level else where
            return (
                f"{rate} inside the windows, with the other failures {where} "
                "every age in the data"
            )
        cut = float(np.exp(self.at))
        way = "from" if self.side > 0 else "up to"
        off = "falling" if self.side > 0 else "growing"
        if self.kind == "soft":
            return (
                f"{rate} inside the windows {way} about x = {cut:.6g} (sigma "
                f"growing and Q {off} without bound)"
            )
        end = ""
        if level:
            end = (
                " to the window's end"
                if self.side > 0
                else (" from the window's start")
            )
        return (
            f"{rate} inside the windows {way} x = {cut:.6g}{end} (Q {off} "
            "without bound)"
        )


def _mirrored(rows: Rows) -> Rows:
    return Rows(-rows.end, -rows.start, -rows.tr, -rows.tl, rows.n, rows.exact)


def _log_ages(dist: Any, data: Any) -> Rows | None:
    """The rows on the log age, or ``None`` where this module knows no best
    law of them: without windows, with fewer than two different failures at
    known ages, or with one at an end of its own window (where the likelihood
    has no bound)."""
    if type(dist).__name__ != "GeneralizedGamma_" or not is_own(dist):
        return None
    rows = truncated_rows(dist, data)
    if rows is None or not len(rows.n):
        return None
    ages = rows.start[rows.exact]
    if not len(ages) or not np.ptp(ages) > 0:
        return None
    if np.any((ages <= rows.tl[rows.exact]) | (ages >= rows.tr[rows.exact])):
        return None

    def log(v: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.where(np.isneginf(v), v, np.log(np.maximum(v, 0.0)))

    return Rows(
        log(rows.start),
        log(rows.end),
        log(rows.tl),
        log(rows.tr),
        rows.n,
        rows.exact,
    )


def _log_power_mass(
    power: float, low: npt.NDArray, high: npt.NDArray
) -> npt.NDArray:
    """The log of the integral of ``exp(power v)`` from ``low`` to ``high``:
    minus infinity of an empty range, infinite where there is none."""
    wide = high - low
    if power == 0:
        return np.where(wide > 0, np.log(np.maximum(wide, 0.0)), -np.inf)
    size = abs(power)
    top = np.where(wide > 0, high if power > 0 else low, 0.0)
    area = -np.expm1(-size * np.maximum(wide, 0.0)) / size
    return np.where(wide > 0, power * top + np.log(area), -np.inf)


def _log_e1(s: npt.NDArray) -> npt.NDArray:
    """The log of the exponential integral ``E_1`` at ``e^s``."""
    small, far = s < -35.0, s > 6.0
    z = np.exp(np.clip(s, -35.0, 6.0))
    near = np.log(exp1(z))
    # (its first terms, which are all that a double holds there)
    near = np.where(
        small, np.log(-np.euler_gamma - np.minimum(s, -35.0)), near
    )
    big = np.exp(np.clip(s, 6.0, 700.0))
    # (its continued fraction, to 1 part in 10^10 from 400 on)
    late = -big - np.log(big + 1 - 1 / (big + 3 - 4 / (big + 5)))
    return np.where(far, late, near)


def _log_soft_mass(
    steep: float, at: float, low: npt.NDArray, high: npt.NDArray
) -> npt.NDArray:
    """That of ``exp(-e^(steep (v - at)))``, with ``low`` above minus
    infinity."""
    first, last = steep * (low - at), steep * (high - at)
    # (both ends where the first terms hold: the difference as it is)
    level = last < -35.0
    first_e1, last_e1 = _log_e1(first), _log_e1(last)
    inside = high > low
    gone = np.where(inside & ~level, last_e1 - first_e1, -1.0)
    mass = first_e1 + np.log(-np.expm1(gone)) - np.log(steep)
    wide = np.where(inside, high - low, 1.0)
    mass = np.where(level, np.log(wide), mass)
    return np.where(inside, mass, -np.inf)


def _worth(
    rows: Rows,
    log_density: Callable[[npt.NDArray], npt.NDArray],
    log_mass: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
) -> float:
    """The log-likelihood of a law on the log age. Minus infinity where it has
    no such integral over a window."""
    exact, others = rows.exact, ~rows.exact
    with np.errstate(all="ignore"):
        window = log_mass(rows.tl, rows.tr)
        seen = np.empty(len(rows.n))
        # (the density of the age, not of its log)
        ages = rows.start[exact]
        seen[exact] = log_density(ages)
        seen[others] = log_mass(rows.start[others], rows.end[others])
        # (nothing of the law is in the window, whose units then fail at the
        # end of it that is the nearer to the law: not told apart here)
        terms = np.where(np.isfinite(window), seen - window, -np.inf)
        # A window without an end, on the side where the law has no end to its
        # integral: all of its failures are out there
        terms = np.where(
            np.isposinf(window),
            np.where(np.isposinf(seen), 0.0, -np.inf),
            terms,
        )
        value = float(np.sum(rows.n * terms))
    return value if np.isfinite(value) else -np.inf


def _of_power(rows: Rows, power: float, cut: float) -> float:
    """The log-likelihood of ``exp(power v)`` from ``cut`` on."""

    def log_mass(low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
        return _log_power_mass(power, np.maximum(low, cut), high)

    return _worth(
        rows, lambda v: np.where(v >= cut, power * v, -np.inf), log_mass
    )


def _best(
    value: Callable[[float], float], grid: npt.NDArray
) -> tuple[float, float]:
    """``(value, place)`` of the highest ``value``: that of ``grid``, improved
    between its neighbours."""
    values = [value(float(q)) for q in grid]
    k = int(np.argmax(values))
    if not np.isfinite(values[k]):
        return -np.inf, float(grid[k])
    found = minimize_scalar(
        lambda q: -value(float(q)),
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-9},
    )
    if -found.fun > values[k]:
        return float(-found.fun), float(found.x)
    return values[k], float(grid[k])


def _powers(wide: float) -> npt.NDArray:
    """The powers, 0 or below, of a grid on ages ``wide`` apart."""
    return np.r_[-np.geomspace(300.0, 0.03, 25), 0.0] / wide


def _cut_law(rows: Rows, wide: float) -> Law:
    """The best power that starts at a cut and falls, or is level."""
    first = float(np.min(rows.start[rows.exact]))

    def at(cut: float) -> tuple[float, float]:
        return _best(lambda m: _of_power(rows, m, cut), _powers(wide))

    best, power = at(first)
    cut = first
    ends = (rows.end < rows.tr) & ~rows.exact
    if ends.any():
        # (else the likelihood only rises with the cut, up to the first
        # failure: every other range is open there)
        top = min(first, float(np.min(rows.end[ends])))
        value, q = _best(
            lambda q: at(top - wide * float(np.exp(q)))[0],
            np.linspace(-9.0, 2.0, 12),
        )
        if value > best:
            cut = top - wide * float(np.exp(q))
            best, power = at(cut)
    return Law(best, "cut", 1, cut, power)


def _power_law(rows: Rows, wide: float) -> Law:
    """The best power without a cut that falls, or is level."""
    level, later = _level_law(rows)
    value, power = _best(
        lambda m: _of_power(rows, m, -np.inf) if m else level, _powers(wide)
    )
    return Law(value, "power", 1, 0.0, power, later=later)


def _level_law(rows: Rows) -> tuple[float, float]:
    """The log-likelihood of failures equally likely at every log age, and the
    share of them that is later than every age in the data.

    The integral of such a law has no end on either side, and members near it
    have nearly all of their failures before the data or after it, in any
    shares: a LogNormal with a spread ``s`` that grows and a place ``z s``. A
    unit without a window tells on which side it is, with one share for all
    of them, so the best is the share of those still running. (A unit whose
    window has no end on one side has a chance of 1 there, whatever that
    share is.)"""
    unseen = np.isneginf(rows.tl) & np.isposinf(rows.tr)
    value = _of_power(rows.where(~unseen), 0.0, -np.inf)
    late = unseen & np.isposinf(rows.end) & np.isfinite(rows.start)
    early = unseen & np.isneginf(rows.start) & np.isfinite(rows.end)
    if np.any(unseen & ~late & ~early):
        return -np.inf, 0.5
    after, before = float(rows.n[late].sum()), float(rows.n[early].sum())
    if not after + before > 0:
        return value, 0.5
    share = after / (after + before)
    value += float(xlogy(after, share) + xlog1py(before, -share))
    return value, share


def _soft_law(rows: Rows, wide: float) -> Law | None:
    """The best ``exp(-b e^(-|p| v))``, with an end below; ``None`` where the
    data have none."""
    # (on the mirror image)
    turned = _mirrored(rows)

    def value(data: Rows, steep: float, at: float) -> float:
        return _worth(
            data,
            lambda v: -np.exp(np.minimum(steep * (v - at), 700.0)),
            lambda low, high: _log_soft_mass(steep, at, low, high),
        )

    every = max(1, len(turned.n) // _FEW_ROWS)
    few = turned.where(np.arange(len(turned.n)) % every == 0)
    seen = turned.start[turned.exact]
    grid = [
        (float(p), float(t))
        for p in np.linspace(np.log(0.3), np.log(300.0), 12)
        for t in np.linspace(seen.min() - wide, seen.max() + wide, 25)
    ]
    looks = [value(few, float(np.exp(p)) / wide, t) for p, t in grid]
    k = int(np.argmax(looks))
    if not np.isfinite(looks[k]):
        return None

    def lost(at: npt.NDArray) -> float:
        p = float(np.clip(at[0], *_ENDS))
        found = value(turned, float(np.exp(p)) / wide, float(at[1]))
        return -found if np.isfinite(found) else 1e300

    end = minimize(
        lost,
        grid[k],
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-9, "maxfev": 400},
    )
    steep = float(np.exp(np.clip(end.x[0], *_ENDS))) / wide
    return Law(-float(end.fun), "soft", 1, -float(end.x[1]), 0.0, steep)


def best_law(dist: Any, data: Any) -> Law | None:
    """The best of the laws that a GeneralizedGamma tends to on truncated
    ``data``; ``None`` for another family, and where none is known."""
    rows = _log_ages(dist, data)
    if rows is None:
        return None
    ages = np.concatenate([rows.start, rows.end])
    wide = float(np.ptp(ages[np.isfinite(ages)]))
    # (the density of an age is that of its log, over the age)
    jacobian = float(np.sum((rows.n * rows.start)[rows.exact]))
    found = []
    for side, turned in ((1, rows), (-1, _mirrored(rows))):
        for law in (
            _cut_law(turned, wide),
            _power_law(turned, wide),
            _soft_law(turned, wide),
        ):
            if law is None or not np.isfinite(law.log_likelihood):
                continue
            found.append(
                law._replace(
                    log_likelihood=law.log_likelihood - jacobian,
                    side=side,
                    at=side * law.at,
                    power=side * law.power,
                    later=law.later if side > 0 else 1.0 - law.later,
                )
            )
    return max(found, default=None)


def _value(dist: Any, data: Any, params: Any) -> float:
    with np.errstate(all="ignore"):
        value = -float(dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0))
    return value if np.isfinite(value) else -np.inf


def _on_the_way(law: Law, wide: float) -> list[npt.NDArray]:
    """Members ever nearer to ``law``, as ``(mu, sigma, Q)``."""
    out = []
    # (a level law is where the power falls to 0)
    slope = max(abs(law.power), 1e-11 / wide)
    for far in (1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11):
        if law.kind == "power":
            spread = far * wide
            if not law.power:
                # (to a double's last digits where all of them are on one side)
                share = min(max(law.later, 1e-15), 1.0 - 1e-15)
                out.append([float(ndtri(share)) * spread, spread, 0.0])
                continue
            # A LogNormal far to the side: a slope of (mu - v) / sigma^2
            out.append([-law.side * slope * spread**2, spread, 0.0])
        elif law.kind == "cut":
            Q = -law.side * far
            out.append([law.at, 1.0 / (slope * far), Q])
        else:
            small = 1.0 / (far * wide)
            q = small / law.steep
            mu = law.at - law.side * float(np.log(q)) / law.steep
            out.append([mu, (small * law.steep) ** -0.5, -law.side * q**-0.5])
    return [np.array(member, dtype=float) for member in out]


def member_beside(dist: Any, data: Any, law: Law) -> npt.NDArray | None:
    """The first member on the way to ``law`` that is as likely, to
    ``_NEXT_TO``, or the most likely that rounding leaves."""
    ages = np.log(np.asarray(data.x_o, dtype=float))
    best, at = -np.inf, None
    for member in _on_the_way(law, float(np.ptp(ages))):
        value = _value(dist, data, member)
        if value > law.log_likelihood + _NEXT_TO:
            # (its last digits are lost)
            continue
        if value > best:
            best, at = value, member
        if value > law.log_likelihood - _NEXT_TO:
            break
    return at


class Seen(NamedTuple):
    """Where a look over the family by the data ended: the highest
    log-likelihood, its member, and all of the ends, the highest first."""

    log_likelihood: float
    member: npt.NDArray
    ends: list[tuple[float, npt.NDArray]]


def look(dist: Any, data: Any) -> Seen:
    """The highest likelihood at each ``Q`` of a grid, and
    searches from the peaks along it."""
    ages = np.log(np.asarray(data.x_o, dtype=float))
    wide = float(np.ptp(ages))

    furthest = np.log(_FAR * wide)

    def lost(z: npt.NDArray, Q: float) -> float:
        # (further out than this the windows' chances have lost their digits,
        # and what is left can look more likely than any member)
        if not (z[1] < furthest and abs(Q) < _FAR):
            return 1e300
        at = (z[0], float(np.exp(z[1])), Q)
        found = _value(dist, data, at)
        return -found if np.isfinite(found) else 1e300

    def best_at(Q: float, near: npt.NDArray, steps: int) -> Any:
        return minimize(
            lost,
            near,
            args=(Q,),
            method="Nelder-Mead",
            options={
                "xatol": 1e-4,
                "fatol": 1e-6,
                "maxfev": steps,
                "initial_simplex": near + 0.15 * wide * _CORNERS,
            },
        )

    places = [
        np.array([mu, np.log(share * wide)])
        for mu in np.quantile(ages, [0.0, 0.25, 0.5, 0.75, 1.0])
        for share in (0.03, 0.1, 0.3, 1.0)
    ]
    # (each from the data, not from its neighbour: at a given Q the
    # likelihood can also rise to a power of the age as mu runs off)
    along = {}
    for Q in [0.0, *_SHAPES, *(-q for q in _SHAPES)]:
        near = min(places, key=lambda z: lost(z, Q))
        along[Q] = best_at(Q, near, 60)
    shapes = sorted(along)
    values = [-float(along[Q].fun) for Q in shapes]
    ends = []
    for k in range(1, len(shapes) - 1):
        # (where it is level mu runs off to a power of the age at every Q)
        if not values[k] > max(values[k - 1], values[k + 1]) + 1e-6:
            continue
        mu, log_sigma = along[shapes[k]].x
        end = minimize(
            lambda z: lost(z[:2], float(z[2])),
            [mu, log_sigma, shapes[k]],
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-10, "maxfev": 300},
        )
        if end.fun < 1e300:
            place = np.array([end.x[0], np.exp(end.x[1]), end.x[2]])
            ends.append((-float(end.fun), place))
    if not ends:
        return Seen(-np.inf, np.array([*along[0.0].x, 0.0]), [])
    ends.sort(key=lambda end: -end[0])
    return Seen(*ends[0], ends)


def runs_to_a_law(
    dist: Any, data: Any, neg_ll: float, memo: dict | None
) -> tuple[int, ...]:
    """The positions of the parameters that run off, where a search of
    truncated ``data`` stopped, unverified and at ``neg_ll``, no higher than
    the best law, and no member seen is higher than that; none elsewhere.
    ``memo`` is kept across the starts of one fit. (A bootstrap's refit, which
    starts at the fit, is not looked further for.)"""
    law = _kept(memo, "windowed_law", best_law, dist, data)
    if law is None or law.above(-neg_ll):
        return ()
    if estimates_only_active():
        return (2,)
    seen = _kept(memo, "seen", look, dist, data)
    return () if law.above(seen.log_likelihood) else (2,)


def start_above(
    dist: Any, data: Any, neg_ll: float, memo: dict | None
) -> npt.NDArray | None:
    """Where to search on from after a search of truncated ``data`` that did
    not end at a peak, but at ``neg_ll``: the highest member seen; or where
    the best law is above that, the highest ordinary peak seen, whatever
    ``neg_ll``, or else a member beside the law. ``None`` where that is no
    higher."""
    law = _kept(memo, "windowed_law", best_law, dist, data)
    if law is None:
        return None
    if estimates_only_active():
        seen = Seen(-np.inf, np.zeros(3), [])
    else:
        seen = _kept(memo, "seen", look, dist, data)
    value, member = seen.log_likelihood, seen.member
    if not law.above(value):
        for end, place in seen.ends:
            below = law.log_likelihood - end
            if below > 1e-6 and is_ordinary_peak(
                dist, data, place, 0.0, 1.0, below
            ):
                return place
        beside = member_beside(dist, data, law)
        if beside is None:
            return None
        value, member = _value(dist, data, beside), beside
        if memo is not None:
            memo["beside"] = beside
    return member if value > -neg_ll + 1e-9 * max(1.0, abs(neg_ll)) else None


def is_beside(params: npt.ArrayLike, memo: dict | None) -> bool:
    """Whether a search is to start at the member beside the best law that
    :func:`start_above` gave: it has nowhere to go from there."""
    beside = None if memo is None else memo.get("beside")
    return beside is not None and np.allclose(params, beside, rtol=1e-9)


def _kept(
    memo: dict | None, name: str, work: Callable[..., Any], *of: Any
) -> Any:
    if memo is None:
        return work(*of)
    if name not in memo:
        memo[name] = work(*of)
    return memo[name]
