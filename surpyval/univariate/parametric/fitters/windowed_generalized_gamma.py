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
from scipy.special import exp1

from surpyval.utils.aliases import is_own

from ._truncated_maximum import Rows, truncated_rows

#: The rows that a grid is looked at on, at most.
_FEW_ROWS = 500
#: How far below the best law a member next to it may be: less than what the
#: fitter calls equal.
_NEXT_TO = 1e-7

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
    and how ``steep`` a soft end is (``|p|``)."""

    log_likelihood: float
    kind: str
    side: int
    at: float = 0.0
    power: float = 0.0
    steep: float = 0.0

    def above(self, value: float) -> bool:
        """Whether a log-likelihood of ``value`` is above the law's by more
        than a member beside it can round to."""
        return value > self.log_likelihood + 1e-6 * max(1.0, abs(value) / 1e3)

    def in_words(self) -> str:
        """It, to follow "tends to"."""
        rate = f"x**{self.power - 1.0:.4g}"
        if self.kind == "power":
            where = "before" if self.side > 0 else "after"
            return (
                f"a density proportional to {rate} inside the windows, with "
                f"the other failures {where} every age in the data"
            )
        cut = float(np.exp(self.at))
        way = "from" if self.side > 0 else "up to"
        off = "falling" if self.side > 0 else "growing"
        if self.kind == "soft":
            return (
                f"a density proportional to 1/x inside the windows {way} "
                f"about x = {cut:.6g} (sigma growing and Q {off} without "
                "bound)"
            )
        return (
            f"a density proportional to {rate} inside the windows {way} x = "
            f"{cut:.6g} (Q {off} without bound)"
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
    value, power = _best(lambda m: _of_power(rows, m, -np.inf), _powers(wide))
    return Law(value, "power", 1, 0.0, power)


def _soft_law(rows: Rows, wide: float) -> Law | None:
    """The best ``exp(-b e^(-|p| v))``, with an end below; ``None`` where a
    window has no end above."""
    if not np.all(np.isfinite(rows.tr)):
        return None
    # (on the mirror image, whose windows have an end below)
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
        # (steeper than this it is a cut, and not told from one)
        p = min(float(at[0]), 14.0)
        found = value(turned, float(np.exp(p)) / wide, float(at[1]))
        return -found if np.isfinite(found) else 1e300

    end = minimize(
        lost,
        grid[k],
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-9, "maxfev": 400},
    )
    steep = float(np.exp(min(float(end.x[0]), 14.0))) / wide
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
            # A LogNormal far to the side: a slope of (mu - v) / sigma^2
            spread = far * wide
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


def highest_seen(dist: Any, data: Any) -> tuple[float, npt.NDArray]:
    """``(log-likelihood, member)``: the highest that a look over the family
    by the data comes to, from the best of a grid for each sign of ``Q``."""
    ages = np.log(np.asarray(data.x_o, dtype=float))
    wide = float(np.ptp(ages))
    members = [
        np.array([mu, share * wide, Q])
        for mu in np.quantile(ages, [0.0, 0.25, 0.5, 0.75, 1.0])
        for share in (0.05, 0.2, 0.6, 2.0)
        for Q in (-8.0, -3.0, -1.0, 0.0, 1.0, 3.0, 8.0)
    ]
    looks = np.array([_value(dist, data, member) for member in members])

    def lost(z: npt.NDArray) -> float:
        at = (z[0], float(np.exp(min(z[1], 50.0))), z[2])
        found = _value(dist, data, at)
        return -found if np.isfinite(found) else 1e300

    best, where = -np.inf, members[0]
    for sign in (-1, 0, 1):
        of_sign = [i for i, m in enumerate(members) if np.sign(m[2]) == sign]
        k = max(of_sign, key=lambda i: looks[i])
        if not np.isfinite(looks[k]):
            continue
        mu, sigma, Q = members[k]
        end = minimize(
            lost,
            [mu, np.log(sigma), Q],
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-8, "maxfev": 400},
        )
        if -float(end.fun) > best:
            best = -float(end.fun)
            where = np.array([end.x[0], np.exp(end.x[1]), end.x[2]])
    return best, where


def runs_to_a_law(
    dist: Any, data: Any, neg_ll: float, memo: dict | None
) -> tuple[int, ...]:
    """The positions of the parameters that run off, where a search of
    truncated ``data`` stopped, unverified and at ``neg_ll``, no higher than
    the best law, and no member seen is higher than that; none elsewhere.
    ``memo`` is kept across the starts of one fit."""
    law = _kept(memo, "windowed_law", best_law, dist, data)
    if law is None or law.above(-neg_ll):
        return ()
    seen = _kept(memo, "highest_seen", highest_seen, dist, data)[0]
    return () if law.above(seen) else (2,)


def start_above(
    dist: Any, data: Any, neg_ll: float, memo: dict | None
) -> npt.NDArray | None:
    """Where to search on from after a search of truncated ``data`` that did
    not end at a peak, but at ``neg_ll``: the highest member seen, or where
    the best law is above that, one beside it. ``None`` where neither is
    higher."""
    law = _kept(memo, "windowed_law", best_law, dist, data)
    if law is None:
        return None
    seen, member = _kept(memo, "highest_seen", highest_seen, dist, data)
    if not law.above(seen):
        beside = member_beside(dist, data, law)
        if beside is None:
            return None
        seen, member = _value(dist, data, beside), beside
    return member if seen > -neg_ll + 1e-9 * max(1.0, abs(neg_ll)) else None


def _kept(
    memo: dict | None, name: str, work: Callable[..., Any], *of: Any
) -> Any:
    if memo is None:
        return work(*of)
    if name not in memo:
        memo[name] = work(*of)
    return memo[name]
