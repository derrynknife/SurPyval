"""A second look at a likelihood-ratio bound on truncated data (#2100).

Truncation can leave a likelihood nearly level along a long path towards a
simpler model that the family only tends to (a power law, as a ``Weibull``'s
``beta`` falls to 0), or give it a second, lower rise out there. The shared
search starts at the estimate and stops at the first extreme on its way, so
it can leave out a part of the region.

Here each parameter's profile is followed from the estimate as far as it
goes, past the first crossing of the critical value (once for a fit, kept).
With two parameters the slice of the region at each of its points is then
measured across, which gives the boundary of every piece of the region the
profiles pass, and a function's extreme over it (``RegionOutline``). With
three or more (a regression) the profiles' points inside the region are where
one more search for the extreme starts (``RegionValleys``).

A bound that is short of a point of the region found so is taken out to it
(``EstimateAtOneHalf._cb_lr_psi_bounds``). Every other bound is left as it
is, to the last bit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize, minimize_scalar

#: A profile is followed no further once its deviance is above this: far
#: past every level's critical value (39.8 at ``alpha_ci=1e-10``, 6.6 at
#: the last tested one).
_HIGH = 40.0
#: How little a profile must still change, in deviance, over its last
#: ``_LEVEL_STEPS`` points to have reached its limit.
_LEVEL = 1e-7
_LEVEL_STEPS = 4
#: How far from its limit a level profile may then move before its digits
#: are lost.
_LOST = 1e-4
#: The most points on a profile to one side of the estimate.
_MOST = 80
#: How far beyond a bound a point of the region must be for the bound to be
#: short: this share of its distance from the estimate, less than the 0.1% a
#: bound may be out by, and more than the searches' own tolerances.
SHORT = 1e-4
_NOISE = 2e-6
#: How many times the estimate a value is that says only "no end".
_NO_END = 1e6
#: An end of a search coordinate (a log) beyond this is the doubles' own; a
#: profile is followed no further than ``_REACH`` from the estimate, where a
#: function of the parameters (their squares, say) is still a double.
_DOUBLES = 500.0
_REACH = 340.0
#: The deviance has lost its digits where moving a parameter by 1e-12 of
#: itself (of its log beyond 1) moves it by more than this.
_ROUNDING = 1e-5
_HAIR = 1e-12
_AS_LOW = 1e-2
#: And where the probabilities of the data's windows leave it more in doubt
#: than this (``subtraction_lost``), looked at past ``_BY`` from the
#: estimate in some search coordinate.
_WINDOW = 1e-3
_BY = 5.0
#: The same for the profiles of three parameters or more, whose every point
#: is a search of its own, and the fall in deviance still to come at which
#: such a point is solved: they only say where to start.
_VALLEY_HIGH = 15.0
_VALLEY_LEVEL = 1e-6
_VALLEY_MOST = 40
_SMALL = 1e-5
#: A regression's bound this far from the estimate on the search's scale, a
#: log (a factor of 5e21), stands for one with no end, and is not confirmed.
_LONG_WAY = 50.0
#: How many standard errors from the estimate a profile's last point inside
#: the region is, for the function's extreme to be looked for from it too.
_FAR_OUT = 8.0
#: How many times as far as the bound, to the other side of the estimate, the
#: function can be there. (It was 1.7 at most where the search from there
#: found more on every processor, and 8 to 700 where it took up to 20 s.)
_OTHER_SIDE = 5.0
#: A function that grows by less than this for each unit of a parameter's
#: search coordinate (a log's, a factor of e) is not said to have no end.
_GROWS = 1e-2
#: The values of each parameter that the line of a function's value is looked
#: for at (``_rejected_value``), and how many of its lowest points are
#: followed down.
_LINE = 61
_LOWEST = 6
_GOLDEN = 0.5 * (3.0 - np.sqrt(5.0))

Point = tuple[float, float, float]


def _far(value: float, centre: float) -> bool:
    """Whether ``value`` is so far from the estimate's, ``centre``, that it
    says only that there is no end: on a scale that is not a log (a
    location's), a million times ``centre`` or more."""
    return abs(value - centre) > _NO_END * max(1.0, abs(centre))


def _slack(bound: float, centre: float) -> float:
    """How far past ``bound`` a point is still taken as at it (``SHORT``),
    for a function that is ``centre`` at the estimate; without limit for a
    bound that says there is no end (``_far``)."""
    if not np.isfinite(centre) or _far(bound, centre):
        return np.inf
    return max(SHORT * abs(bound - centre), _NOISE * max(1.0, abs(bound)))


def within_reach(
    box: list[tuple[Any, Any]], u_hat: npt.ArrayLike, coords: list
) -> tuple[list[tuple[float, float]], list[tuple[bool, bool]]]:
    """The ``box`` of the search coordinates held to ``_REACH`` of the
    estimate ``u_hat`` where they are logs, and which of its ends are not
    ones the data or the parameters' declared bounds set but where the
    doubles, or this reach, run out."""
    out, open_ends = [], []
    for (low, high), u, coord in zip(box, np.asarray(u_hat), coords):
        low = -np.inf if low is None else float(low)
        high = np.inf if high is None else float(high)
        a, b = low, high
        if coord.kind != "identity":
            a, b = max(low, u - _REACH), min(high, u + _REACH)
        out.append((float(a), float(b)))
        open_ends.append(
            (a > low or low < -_DOUBLES, b < high or high > _DOUBLES)
        )
    return out, open_ends


def no_wider(sd: Any, coords: list) -> npt.NDArray:
    """The standard errors ``sd`` in the search coordinates, as steps to
    start with: brought down together until none of a log is above 1. (Data
    that barely determine a fit can give one of 18, a factor of 1e8.)"""
    logs = [s for s, c in zip(sd, coords) if c.kind != "identity"]
    return np.asarray(sd, dtype=float) / max(1.0, *logs, 0.0)


def at_an_end(
    v: float, ends: tuple[float, float], is_open: tuple[bool, bool]
) -> bool:
    """Whether a search coordinate ``v`` has run out (``within_reach``):
    within 10, a factor of 2e4, of an end that is open."""
    return bool(
        (is_open[0] and v <= ends[0] + 10.0)
        or (is_open[1] and v >= ends[1] - 10.0)
    )


def lost_its_digits(
    f: Callable[[npt.NDArray], float], u: npt.ArrayLike
) -> bool:
    """Whether the deviance ``f`` at the search coordinates ``u`` is only
    known to more than ``_ROUNDING``, by moving each by ``_HAIR``."""
    u = np.asarray(u, dtype=float)
    d = f(u)
    for k in range(len(u)):
        for sign in (1.0, -3.0):
            v = u.copy()
            v[k] += sign * _HAIR * max(1.0, abs(v[k]))
            if not abs(f(v) - d) <= _ROUNDING * max(1.0, abs(d)):
                return True
    return False


def subtraction_lost(
    ff_low: npt.NDArray,
    ff_high: npt.NDArray,
    sf_low: npt.NDArray | None,
    sf_high: npt.NDArray | None,
    n: npt.NDArray,
) -> bool:
    """Whether the probabilities of windows, ``n`` observations to each, are
    known too poorly for the deviance to be right to ``_WINDOW``: each is a
    difference of two values of ``ff``, or of ``sf``, at its ends, whichever
    are smaller (of ``ff`` where ``sf`` is not given), and has lost the
    digits that the two share. (A nudge of the parameters does not show it
    once the difference is a few units in the last place.)"""
    with np.errstate(all="ignore"):
        apart, size = ff_high - ff_low, ff_high
        if sf_low is not None and sf_high is not None:
            by_sf = sf_low < ff_high
            apart = np.where(by_sf, sf_low - sf_high, apart)
            size = np.where(by_sf, sf_low, size)
        error = 2.0 * n * np.finfo(float).eps * size / np.abs(apart)
    return not float(np.sum(error)) <= _WINDOW


def _nearer(
    f: Callable[[npt.NDArray], float], u: npt.NDArray, hat: npt.NDArray, k: int
) -> npt.NDArray | None:
    """A point with its digits in place of ``u``, which has lost them
    (``lost_its_digits``): with parameter ``k`` as there and the others
    nearer the estimate ``hat``, where the deviance ``f`` is as low to
    within ``_AS_LOW``; ``None`` for none. Towards a limit the least
    deviance is as far out as the doubles go, for a gain of nothing."""
    level = f(u) + _AS_LOW
    for _ in range(8):
        u = 0.5 * (u + hat) + 0.5 * (u[k] - hat[k]) * np.eye(len(u))[k]
        if not f(u) <= level:
            return None
        if not lost_its_digits(f, u):
            return u
    return None


def stays_inside(w: list[float], d: list[float], crit: float) -> bool:
    """Whether a profile that ends at the last of its points, where the
    doubles run out, is inside the region at ``crit`` there
    and stays inside: its deviance rises, from half as far out, by less
    than half of what is left to ``crit``. ``w`` are the points' distances
    from the estimate and ``d`` their deviances."""
    if len(w) < 3 or not d[-1] < crit:
        return False
    half = float(np.interp(0.5 * w[-1], w, d))
    return 2.0 * abs(d[-1] - half) < crit - d[-1]


def _profile_slope(f: Callable[[float], float], eps: float) -> float:
    """The slope at 0 of the deviance ``f`` along one parameter, the others
    held at the least there, so the profile's; 0 where it is rounding, and
    so another at a step four times as long."""
    a, b = (float((f(e) - f(-e)) / (2.0 * e)) for e in (eps, 4.0 * eps))
    return a if abs(a - b) <= 0.5 * max(abs(a), abs(b)) else 0.0


def _may_rise(
    a: tuple[float, float, float], b: tuple[float, float, float], crit: float
) -> bool:
    """Whether a profile may rise above ``crit`` between two neighbouring
    points inside the region, ``a`` and ``b``, each ``(w, deviance,
    slope)``: by where the tangents at the two meet, or else by the cubic
    through both, with as much again to spare."""
    (w0, d0, s0), (w1, d1, s1) = (a, b) if a[0] <= b[0] else (b, a)
    size, high = w1 - w0, max(d0, d1)
    if not (size > 0 and np.isfinite(s0) and np.isfinite(s1)):
        return False
    if s0 > 0 > s1:
        top = d0 + s0 * (d1 - d0 - s1 * size) / (s0 - s1)
    elif s0 * s1 > 0:
        t = np.linspace(0.0, 1.0, 21)
        cubic = (
            (1 + 2 * t) * (1 - t) ** 2 * d0
            + t**2 * (3 - 2 * t) * d1
            + size * t * (1 - t) * ((1 - t) * s0 - t * s1)
        )
        top = float(np.max(cubic))
    else:
        return False
    return bool(top > high and 2.0 * top - high > crit)


def _top_between(
    f: Callable[[float], float],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    crit: float,
) -> tuple[float, float] | None:
    """A point ``w`` between the neighbours ``a`` and ``b`` of a profile
    ``f`` (see ``_may_rise``) where it is above ``crit``, with its value;
    ``None`` where its highest is not."""
    if not _may_rise(a, b, crit):
        return None
    found: list[tuple[float, float]] = []

    def down(w: float) -> float:
        found.append((float(w), f(float(w))))
        if found[-1][1] > crit:
            raise StopIteration
        return -found[-1][1]

    try:
        minimize_scalar(
            down,
            bounds=(min(a[0], b[0]), max(a[0], b[0])),
            method="bounded",
            options={"xatol": 1e-4 * abs(b[0] - a[0]), "maxiter": 25},
        )
    except StopIteration:
        return found[-1]
    return None


class _Run:
    """Consecutive points of one parameter's profile inside the region:
    ``w`` its values, ``v`` the other parameter's there, and ``across`` the
    slice's ends, below and above ``v``. ``ends`` says whether each end is a
    crossing of the critical value (else the profile ended there)."""

    def __init__(self, k: int, w: list[float], v: list[float]) -> None:
        self.k = k
        self.w = w
        self.v = v
        self.across: list[tuple[float, float]] = []
        self.ends = [True, True]


class RegionOutline:
    """The outline of the region of ``searches`` (likelihood-ratio searches
    with the two free parameters ``free``) at any level."""

    def __init__(self, searches: Any, free: list[int]) -> None:
        self.searches = searches
        self.free = free
        coords, limits = searches._lr_coords()
        self.coords = [coords[j] for j in free]
        self.theta = np.array(searches.params, dtype=float)
        self.nll = searches._lr_reference_nll()
        self.u_hat = [c.to_u(self.theta[j]) for c, j in zip(self.coords, free)]
        self.box, self.open_ends = within_reach(
            searches._lr_box(self.coords, [limits[j] for j in free]),
            self.u_hat,
            self.coords,
        )
        cov = searches._lr_wald_cov()
        sd = [0.1, 0.1]
        if cov is not None:
            with np.errstate(all="ignore"):
                for k, (c, j) in enumerate(zip(self.coords, free)):
                    s = float(np.sqrt(cov[j, j])) / c.slope(self.theta[j])
                    if np.isfinite(s) and s > 0:
                        sd[k] = s
        self.sd = no_wider(sd, self.coords)
        self._profiles: list[list[Point]] | None = None
        # The sides (parameter, direction) whose profile reached the end of
        # a parameter's range or of the likelihood's digits (``at_an_end``,
        # ``lost_its_digits``), and how many points it had
        self._out: dict[tuple[int, float], int] = {}
        # Whether the deviance has been asked for where the data's windows
        # have lost their digits
        self.lost = False
        self._runs: dict[float, list[_Run]] = {}
        self._seen: dict[float, list[list[Point]]] = {}

    # -- the likelihood ----------------------------------------------------
    def theta_of(self, u: Any) -> npt.NDArray:
        theta = self.theta.copy()
        for j, c, value in zip(self.free, self.coords, u):
            theta[j] = c.from_u(value)
        return theta

    def deviance(self, k: int, w: float, v: float) -> float:
        """The deviance with parameter ``k`` at ``w``, the other at ``v``."""
        for value, (low, high) in ((w, self.box[k]), (v, self.box[1 - k])):
            if not low <= value <= high:
                return np.inf
        u = (w, v) if k == 0 else (v, w)
        theta = self.theta_of(u)
        if max(
            abs(u[0] - self.u_hat[0]), abs(u[1] - self.u_hat[1])
        ) > _BY and self.searches._lr_windows_lost(theta):
            self.lost = True
            return np.inf
        d = 2.0 * (self.searches._lr_neg_ll(theta) - self.nll)
        return d if np.isfinite(d) else np.inf

    def least(self, k: int, w: float, v: float, h: float) -> tuple[float, Any]:
        """The least deviance with parameter ``k`` at ``w`` over the other,
        from ``v`` in steps of ``h``: where it is, and its value."""

        def f(at: float) -> float:
            return self.deviance(k, w, at)

        a, b, c = v - h, v, v + h
        fa, fb, fc = f(a), f(b), f(c)
        for _ in range(60):
            if fb <= fa + _LEVEL and fb <= fc + _LEVEL:
                # (or level: the least may be as far out as the doubles go)
                break
            h *= 1.6
            if fa < fc:
                a, b, c, fa, fb, fc = a - h, a, b, f(a - h), fa, fb
            else:
                a, b, c, fa, fb, fc = b, c, c + h, fb, fc, f(c + h)
        if not np.isfinite(fb):
            return b, np.inf
        for _ in range(60):
            if c - a <= 1e-5 * max(1.0, abs(b) * 1e-6) or (
                max(fa, fc) - fb < 1e-11 * max(1.0, abs(self.nll))
            ):
                break
            # the parabola through the three, else a golden section
            p, q = (b - a) * (fb - fc), (b - c) * (fb - fa)
            x = np.nan
            if np.isfinite(p) and np.isfinite(q) and p != q:
                x = b - 0.5 * ((b - a) * p - (b - c) * q) / (p - q)
            wide, narrow = max(b - a, c - b), min(b - a, c - b)
            if not a < x < c or abs(x - b) < 1e-9 or wide > 20.0 * narrow:
                x = b + _GOLDEN * ((c - b) if c - b > b - a else (a - b))
            fx = f(x)
            if fx <= fb:
                if x > b:
                    a, fa = b, fb
                else:
                    c, fc = b, fb
                b, fb = x, fx
            elif x > b:
                c, fc = x, fx
            else:
                a, fa = x, fx
        return b, fb

    # -- the profiles --------------------------------------------------------
    def profiles(self) -> list[list[Point]]:
        """Each parameter's profile, ``(w, v, deviance)`` in the order of
        ``w``, followed both ways from the estimate."""
        if self._profiles is None:
            self._profiles = []
            for k in (0, 1):
                down = self._follow(k, -1.0)
                up = self._follow(k, 1.0)
                at = (self.u_hat[k], self.u_hat[1 - k], 0.0)
                self._profiles.append([*down[::-1], at, *up])
        return self._profiles

    def _follow(self, k: int, direction: float) -> list[Point]:
        """Parameter ``k``'s profile from the estimate on one side: in
        steps that grow by 1.3, until it is above ``_HIGH`` or has
        levelled off, and from there in steps that double, to the end of
        either parameter's range, while it stays level (a function can go
        on changing there after the likelihood has stopped)."""
        points: list[Point] = [(self.u_hat[k], self.u_hat[1 - k], 0.0)]
        step, h = 0.4 * self.sd[k], 0.2 * self.sd[1 - k]
        end = self.box[k][0 if direction < 0 else 1]
        level = None
        for _ in range(_MOST):
            w0, v0, d0 = points[-1]
            if w0 == end:
                self._out.setdefault((k, direction), len(points))
                break
            w = w0 + direction * step
            if direction * (w - end) > 0:
                w = end
            v = v0
            if len(points) > 1:
                w1, v1, _ = points[-2]
                v = v0 + (v0 - v1) * (w - w0) / (w0 - w1)
            low, high = self.box[1 - k]
            v = min(max(v, low), high)
            if not self.deviance(k, w, v) < self.deviance(k, w, v0) - _SMALL:
                v = v0  # (along a level stretch, no further out than needed)
            self.lost = False
            v, d = self.least(k, w, v, h)
            if at_an_end(v, self.box[1 - k], self.open_ends[1 - k]):
                # The other parameter is at the end of its range: the points
                # from here on are the region's, but no longer the profile's
                self._out.setdefault((k, direction), len(points))
            if not np.isfinite(d) or (
                level is not None and abs(d - level) > _LOST
            ):
                if self.lost:
                    self._out.setdefault((k, direction), len(points))
                break

            def f(u: npt.NDArray) -> float:
                return self.deviance(k, u[0], u[1])

            if lost_its_digits(f, (w, v)):
                hat = np.array([self.u_hat[k], self.u_hat[1 - k]])
                near = _nearer(f, np.array([w, v]), hat, 0)
                if near is None:
                    self._out.setdefault((k, direction), len(points))
                    break
                v, d = float(near[1]), f(near)
            points.append((w, v, d))
            if d > _HIGH:
                break
            if level is not None:
                step *= 2.0
                continue
            last = [p[2] for p in points[-_LEVEL_STEPS:]]
            if (
                len(last) == _LEVEL_STEPS
                and max(last) - min(last) < _LEVEL
                and abs(w - self.u_hat[k]) > 8.0 * self.sd[k]
            ):
                level = d
            far = abs(w - self.u_hat[k])
            step = min(1.3 * step, max(8.0, 24.0 * self.sd[k], 0.3 * far))
        return points[1:]

    # -- the region at a level ------------------------------------------------
    def _with_gaps(self, crit: float) -> list[list[Point]]:
        """The profiles with a point above ``crit`` added wherever one rises
        above it between two neighbours inside the region (``_may_rise``):
        the steps are long, and can pass over a gap."""
        if crit not in self._seen:
            self._seen[crit] = [
                self._gaps_in(k, profile, crit)
                for k, profile in enumerate(self.profiles())
            ]
        return self._seen[crit]

    def _gaps_in(
        self, k: int, profile: list[Point], crit: float
    ) -> list[Point]:
        h, eps = 0.2 * self.sd[1 - k], 1e-4 * self.sd[k]

        def sloped(p: Point) -> tuple[float, float, float]:
            # (the other parameter's own share of it is 0 at the least)
            w, v, d = p
            slope = _profile_slope(lambda e: self.deviance(k, w + e, v), eps)
            return w, d, slope

        out = profile[:1]
        last = None
        for a, b in zip(profile, profile[1:]):
            now = None
            if max(a[2], b[2]) <= crit:
                last = last or sloped(a)
                now = sloped(b)
                across: dict[float, float] = {}

                def f(w: float) -> float:
                    share = (w - a[0]) / (b[0] - a[0])
                    v = a[1] + share * (b[1] - a[1])
                    across[w], d = self.least(k, w, v, h)
                    return d

                top = _top_between(f, last, now, crit)
                if top is not None:
                    out.append((top[0], across[top[0]], top[1]))
            out.append(b)
            last = now
        return out

    def runs(self, crit: float) -> list[_Run]:
        """The stretches of the two profiles inside the region at ``crit``,
        with the region's slice at each point."""
        if crit not in self._runs:
            found = []
            for k, profile in enumerate(self._with_gaps(crit)):
                inside = [i for i, p in enumerate(profile) if p[2] <= crit]
                while inside:
                    n = 1
                    while n < len(inside) and inside[n] == inside[0] + n:
                        n += 1
                    found.append(self._run(k, profile, inside[:n], crit))
                    inside = inside[n:]
            self._runs[crit] = found
        return self._runs[crit]

    def _run(
        self, k: int, profile: list[Point], at: list[int], crit: float
    ) -> _Run:
        points = [profile[i][:2] for i in at]
        run = _Run(k, [], [])
        for side, i, out in ((0, at[0], at[0] - 1), (1, at[-1], at[-1] + 1)):
            if not 0 <= out < len(profile):
                run.ends[side] = False
                continue
            end = self._crossing(k, profile[i], profile[out], crit)
            points = [end, *points] if side == 0 else [*points, end]
        run.w = [p[0] for p in points]
        run.v = [p[1] for p in points]
        run.across = [self.slice(k, w, v, crit) for w, v in points]
        return run

    def _crossing(
        self, k: int, inside: Point, outside: Point, crit: float
    ) -> tuple[float, float]:
        """The point of the profile between two of its neighbours where the
        deviance is ``crit``, on the inside to within 1e-6."""
        (a, va, da), (b, vb, db) = inside, outside
        h = max(abs(vb - va) * 0.1, 1e-4 * self.sd[1 - k])
        for _ in range(40):
            if crit - da < 1e-7 or abs(b - a) < 1e-12 * max(1.0, abs(a)):
                break
            s: float = (np.sqrt(crit) - np.sqrt(max(da, 0.0))) / (
                np.sqrt(db) - np.sqrt(max(da, 0.0))
            )
            s = min(max(float(s), 0.05), 0.95)
            w = a + s * (b - a)
            v, d = self.least(k, w, va + s * (vb - va), h)
            if d <= crit:
                a, va, da = w, v, d
            else:
                b, vb, db = w, v, d
        return a, va

    def slice(
        self, k: int, w: float, v: float, crit: float
    ) -> tuple[float, float]:
        """The ends of the region's slice at ``w`` around ``v``, to within
        1e-3 of the parameter's standard error."""
        h = 0.5 * self.sd[1 - k]
        near = 1e-3 * self.sd[1 - k]
        return (
            self._edge(k, w, v, crit, -1.0, h, near),
            self._edge(k, w, v, crit, 1.0, h, near),
        )

    def _edge(
        self,
        k: int,
        w: float,
        v: float,
        crit: float,
        sign: float,
        h: float,
        xtol: float,
    ) -> float:
        """The end of the slice at ``w`` on the side ``sign`` of ``v``, a
        point of the region, found from ``v`` in steps that start at ``h``
        and solved to ``xtol``. Solved for the root of the deviance, which
        is near linear there."""
        root = np.sqrt(crit)

        def f(at: float) -> float:
            d = self.deviance(k, w, at)
            return float(np.sqrt(min(max(d, 0.0), 1e12)) - root)

        near, f_near = v, f(v)
        if not f_near < 0.0:
            return v
        limit = self.box[1 - k][0 if sign < 0 else 1]
        for _ in range(60):
            far = near + sign * h
            if sign * (far - limit) >= 0:
                far = limit
            f_far = f(far)
            if f_far > 0.0:
                # (far out the deviance can jump, which takes more steps than
                # the 100 of old; where it is after 1000 is looked at next)
                out, _ = brentq(
                    f,
                    near,
                    far,
                    xtol=xtol,
                    rtol=1e-12,
                    maxiter=1000,
                    full_output=True,
                    disp=False,
                )
                # (on the inside)
                for back in (0.0, 1.0, 4.0):
                    if f(out - sign * back * xtol) <= 0.0:
                        return out - sign * back * xtol
                return near
            near, f_near = far, f_far
            if far == limit:
                break
            h *= 2.0
        return near

    def open_side(self, k: int, direction: float, crit: float) -> bool:
        """Whether the interval on parameter ``k`` (of the free ones) has no
        end on the side ``direction``: its profile stays inside the region
        as far as doubles go (``stays_inside``)."""
        side = self.profiles()[k]
        if (k, direction) not in self._out:
            return False
        side = side if direction > 0 else side[::-1]
        side = [p for p in side if direction * (p[0] - self.u_hat[k]) >= 0]
        side = side[: self._out[k, direction]]
        if not max(p[2] for p in side) < crit:
            return False
        last = direction * side[-1][0]
        side = [
            p
            for p in self._with_gaps(crit)[k][:: 1 if direction > 0 else -1]
            if direction * self.u_hat[k] <= direction * p[0] <= last
        ]
        d = [p[2] for p in side]
        w = [abs(p[0] - self.u_hat[k]) for p in side]
        return max(d) < crit and stays_inside(w, d, crit)

    def before_a_gap(
        self, k: int, side: int, bound: float, crit: float
    ) -> float | None:
        """The end of the interval on parameter ``k`` on ``side`` (0 lower,
        1 upper) where ``bound`` is past values that are rejected, in a
        piece of the region they cut off; else ``None``. It is the crossing
        of the profile's stretch about the estimate, where a value just past
        it is rejected whatever the other parameter
        (``_rejected``) and another piece lies beyond."""
        sign, hat = (-1.0, 1.0)[side], self.u_hat[k]
        ends, beyond = [], []
        for run in self.runs(crit):
            if run.k == k:
                reach = [run.w[0], run.w[-1]]
                about = run.w[0] <= hat <= run.w[-1]
            else:
                values = [v for across in run.across for v in across]
                reach = [min(values), max(values)]
                about = run.w[0] <= self.u_hat[1 - k] <= run.w[-1]
            if run.k == k and about:
                if not run.ends[side]:
                    return None
                ends.append(reach[side])
            elif not about:
                beyond.append(sign * reach[1 - side])
        if not ends:
            return None
        end = ends[0]
        past = end + sign * max(SHORT * abs(end - hat), _NOISE)
        if not (sign * (bound - past) > 0 and beyond):
            return None
        if min(beyond) > sign * past and self._rejected(k, past, crit):
            return float(end)
        return None

    def _rejected(self, k: int, w: float, crit: float) -> bool:
        """Whether the deviance is above ``crit`` with parameter ``k`` at
        ``w`` whatever the other: at its least from the lowest points of a
        scan over every value of it the profiles met, and between them."""
        met = [
            p[0] if j != k else p[1]
            for j in (0, 1)
            for p in self.profiles()[j]
        ]
        low, high = min(met), max(met)
        values = np.unique([*met, *np.linspace(low, high, 200)])
        d = np.array([self.deviance(k, w, v) for v in values])
        inner = np.r_[np.inf, d, np.inf]
        lows = (d <= inner[:-2]) & (d <= inner[2:]) & np.isfinite(d)
        h = 0.2 * self.sd[1 - k]
        return bool(np.any(lows)) and all(
            self.least(k, w, v, h)[1] > crit for v in values[lows]
        )

    # -- a function over it ------------------------------------------------
    def beyond(
        self,
        psi: Callable[[npt.NDArray], float],
        crit: float,
        bounds: tuple[float, float],
    ) -> tuple[tuple[float, bool] | None, tuple[float, bool] | None]:
        """For each side of ``bounds`` on ``psi(theta)`` (``nan`` for one not
        asked for): the outline's own bound and whether its search closed,
        where that is further out, else ``None``. Pieces of the region count
        where their values join those between the bounds."""

        def at(k: int, w: float, v: float) -> float:
            return psi(self.theta_of((w, v) if k == 0 else (v, w)))

        centre = psi(self.theta)
        low, high = (centre if np.isnan(b) else b for b in bounds)
        joined, _ = self._joined(self._spans(at, crit), low, high)
        out: list = [None, None]
        for side, (sign, bound) in enumerate(zip((-1.0, 1.0), bounds)):
            if not np.isfinite(bound):
                continue
            best, closed = bound, True
            slack = _slack(bound, centre)
            for _, _, run, values in joined:
                for s in (0, 1):
                    found = self._extreme(
                        run, s, values[s], sign, bound + sign * slack, crit, at
                    )
                    if found is not None and sign * (found[0] - best) > 0:
                        best, closed = found
            if sign * (best - bound) > slack:
                out[side] = (best, closed and not _far(best, centre))
        return out[0], out[1]

    def _spans(
        self, at: Callable[[int, float, float], float], crit: float
    ) -> list:
        """The values of the function ``at`` over each run of the region at
        ``crit``: ``(least, greatest, run, values)``, the last along each of
        its two edges."""
        spans = []
        for run in self.runs(crit):
            values = [
                [
                    at(run.k, w, v)
                    for w, v in zip(run.w, [a[s] for a in run.across])
                ]
                for s in (0, 1)
            ]
            flat = [v for row in values for v in row if not np.isnan(v)]
            if flat:
                spans.append((min(flat), max(flat), run, values))
        return spans

    @staticmethod
    def _joined(spans: list, low: float, high: float) -> tuple[list, list]:
        """The ``spans`` whose values join those from ``low`` to ``high``,
        directly or by way of others, and those that do not."""
        joined: list = []
        rest = spans
        while True:
            more = [s for s in rest if s[0] <= high and s[1] >= low]
            if not more:
                return joined, rest
            joined += more
            rest = [s for s in rest if not any(s is m for m in more)]
            low = min(low, *(s[0] for s in more))
            high = max(high, *(s[1] for s in more))

    def function_before_a_gap(
        self,
        psi: Callable[[npt.NDArray], float],
        crit: float,
        bounds: tuple[float, float],
    ) -> tuple[float | None, float | None]:
        """As ``before_a_gap``, for the ``bounds`` on a function: for each
        side, the furthest value of the pieces whose values join the
        estimate's, where the bound is past it in a piece whose values do
        not, or as far past it again as it is from the estimate, and a value
        just past it is rejected wherever the function has it
        (``_rejected_value``); else ``None``. A run that goes from one piece
        to another between two of its points hides the gap from it."""

        def at(k: int, w: float, v: float) -> float:
            return psi(self.theta_of((w, v) if k == 0 else (v, w)))

        centre = psi(self.theta)
        joined, apart = self._joined(self._spans(at, crit), centre, centre)
        out: list = [None, None]
        if not joined or not all(all(s[2].ends) for s in joined):
            # (a profile that ended inside the region, where the likelihood
            # has lost its digits, can go on to any value)
            return None, None
        for side, (sign, bound) in enumerate(zip((-1.0, 1.0), bounds)):
            if np.isnan(bound):
                continue
            end = max(sign * s[side] for s in joined)
            # (or so far past it that the outline can lack the piece)
            far = sign * bound > end + abs(end - sign * centre)
            if not far and not any(sign * s[1 - side] > end for s in apart):
                continue
            closed = True
            for _, _, run, values in joined:
                for s in (0, 1):
                    # (each local extreme: at a tip of the piece the
                    # function can turn between two points of it)
                    found = self._extreme(
                        run, s, values[s], sign, -sign * np.inf, crit, at
                    )
                    if found is not None and sign * found[0] >= end:
                        end, closed = sign * found[0], found[1]
            slack = _slack(sign * end, centre)
            if (
                closed
                and np.isfinite(slack)
                and sign * bound > end + slack
                and self._rejected_value(psi, sign * end + sign * slack, crit)
            ):
                out[side] = sign * end
        return out[0], out[1]

    def _rejected_value(
        self, psi: Callable[[npt.NDArray], float], value: float, crit: float
    ) -> bool:
        """Whether the deviance is above ``crit`` wherever the function
        ``psi`` is ``value``: at its least along that line, found at each of
        many values of either parameter as far as the profiles went, and
        between the lowest of them. ``False`` where it is not known at one of
        them."""
        nodes = []
        for k in (0, 1):
            met = [p[k != j] for j in (0, 1) for p in self.profiles()[j]]
            low, high = (
                float(np.arcsinh((v - self.u_hat[k]) / self.sd[k]))
                for v in (min(met), max(met))
            )
            steps = np.sinh(np.linspace(low, high, _LINE))
            at = self.u_hat[k] + self.sd[k] * steps
            nodes.append(np.unique(at))
        met_it, self.lost = False, False

        def over(a: float, b: float) -> float:
            return psi(self.theta_of((a, b))) - value

        grid = np.array([[over(a, b) for b in nodes[1]] for a in nodes[0]])
        for k in (0, 1):
            here, across = nodes[k], nodes[1 - k]
            rows = grid if k == 0 else grid.T

            def on_line(w: float, a: float, b: float) -> float:
                # (the deviance where the line is between ``a`` and ``b``)
                def f(v: float) -> float:
                    return over(w, v) if k == 0 else over(v, w)

                fa, fb = f(a), f(b)
                if not fa * fb < 0:
                    return np.inf
                v, run = brentq(
                    f, a, b, xtol=1e-9, full_output=True, disp=False
                )
                # (not known, where the search did not settle on the line)
                return (
                    self.deviance(k, w, float(v)) if run.converged else np.inf
                )

            found: list[tuple[float, int, int]] = []
            for i, (w, row) in enumerate(zip(here, rows)):
                for at_j in np.flatnonzero(row[:-1] * row[1:] < 0):
                    j = int(at_j)
                    d = on_line(w, across[j], across[j + 1])
                    if not crit < d < np.inf:
                        # (inside; or the likelihood has lost its digits
                        # there, and shows nothing)
                        return False
                    found.append((d, i, j))
            met_it = met_it or bool(found)
            for d, i, j in sorted(found)[:_LOWEST]:
                a = float(across[max(j - 2, 0)])
                b = float(across[min(j + 3, len(across) - 1)])
                low, high = (
                    here[max(i - 1, 0)],
                    here[min(i + 1, len(here) - 1)],
                )
                best = minimize_scalar(
                    lambda w: min(on_line(w, a, b), 1e10),
                    bounds=(low, high),
                    method="bounded",
                    options={"xatol": 1e-7 * max(1.0, abs(here[i]))},
                )
                if best.fun <= crit:
                    return False
        # (a value met nowhere is not shown to be rejected)
        return met_it and not self.lost

    def _extreme(
        self,
        run: _Run,
        s: int,
        values: list[float],
        sign: float,
        past: float,
        crit: float,
        at: Callable[[int, float, float], float],
    ) -> tuple[float, bool] | None:
        """The extreme of the function along edge ``s`` of ``run``, polished
        between the points about it, for each of its local extremes that can
        be beyond ``past``."""
        y = [sign * v if not np.isnan(v) else -np.inf for v in values]
        n = len(y)
        best = None
        for i in range(n):
            left = y[i - 1] if i else -np.inf
            right = y[i + 1] if i + 1 < n else -np.inf
            if y[i] < left or y[i] < right or not np.isfinite(y[i]):
                continue
            spread = max(
                [abs(y[i] - q) for q in (left, right) if np.isfinite(q)]
                or [0.0]
            )
            if y[i] + spread <= sign * past:
                continue
            open_end = (i == 0 and not run.ends[0]) or (
                i == n - 1 and not run.ends[1]
            )
            value, w, v = y[i], run.w[i], run.across[i][s]
            if not open_end:
                polished = self._polish(run, s, i, y, sign, crit, at)
                if polished[0] > value:
                    value, w, v = polished
            if best is None or value > best[0]:
                # (at the end of a parameter's range, or in a slice cut off
                # there, short of the critical value, the function may go on)
                k = run.k
                out = at_an_end(w, self.box[k], self.open_ends[k]) or (
                    at_an_end(v, self.box[1 - k], self.open_ends[1 - k])
                )
                cut = self.deviance(k, w, v) <= 0.99 * crit
                best = (value, not (open_end or out or cut))
        return None if best is None else (sign * best[0], best[1])

    def _polish(
        self,
        run: _Run,
        s: int,
        i: int,
        y: list[float],
        sign: float,
        crit: float,
        at: Callable[[int, float, float], float],
    ) -> tuple[float, float, float]:
        """The greatest of ``sign`` times the function along edge ``s`` of
        ``run`` between the neighbours of its point ``i`` (values ``y``), and
        where it is: the values of the run's parameter and of the other."""
        a, b, c = max(i - 1, 0), i, min(i + 1, len(run.w) - 1)
        edges = [q[s] for q in run.across]
        k, side = run.k, (-1.0, 1.0)[s]
        h = 0.1 * self.sd[1 - k]
        xtol = 1e-8 * max(1.0, abs(edges[i]))

        def f(w: float) -> float:
            edge = float(np.interp(w, run.w, edges))
            v = float(np.interp(w, run.w, run.v))
            start, step = v, h
            inner = edge - 0.1 * (edge - v)
            if self.deviance(k, w, inner) < crit:
                start, step = inner, abs(edge - inner) * 1.2 + 1e-9
            elif not self.deviance(k, w, v) < crit:
                start, d = self.least(k, w, v, h)
                if not d <= crit:
                    return -np.inf
            last = self._edge(k, w, start, crit, side, step, xtol)
            reached[w] = last
            y = sign * at(k, w, last)
            return y if not np.isnan(y) else -np.inf

        reached: dict[float, float] = {}
        lo, hi = run.w[a], run.w[c]
        x, fx = run.w[b], f(run.w[b])
        known = sorted({(run.w[a], y[a]), (x, fx), (run.w[c], y[c])})
        for _ in range(20):
            n = [q[0] for q in known].index(x)
            new = np.nan
            if 0 < n < len(known) - 1:
                (p, fp), (r, fr) = known[n - 1], known[n + 1]
                t1, t2 = (x - p) * (fx - fr), (x - r) * (fx - fp)
                if np.isfinite(t1) and np.isfinite(t2) and t1 != t2:
                    new = x - 0.5 * ((x - p) * t1 - (x - r) * t2) / (t1 - t2)
                lo, hi = p, r
            else:
                lo = known[max(n - 1, 0)][0]
                hi = known[min(n + 1, len(known) - 1)][0]
            size = max(hi - x, x - lo)
            if not lo < new < hi or abs(new - x) < 1e-3 * size:
                new = x + _GOLDEN * (hi - x if hi - x >= x - lo else lo - x)
            f_new = f(new)
            known = sorted([*known, (new, f_new)])
            gain = f_new - fx
            if gain > 0:
                x, fx = new, f_new
            if abs(gain) < 1e-9 * max(1.0, abs(fx)):
                break
        return fx, x, reached.get(x, edges[i])


def _slope(f: Callable[[npt.NDArray], float], z: npt.NDArray) -> npt.NDArray:
    """The gradient of ``f`` at ``z``, by central differences."""
    e = 1e-5 * np.eye(len(z))
    g = np.array([(f(z + v) - f(z - v)) / 2e-5 for v in e])
    return np.where(np.isfinite(g), g, 0.0)


class RegionValleys:
    """The points of the region of ``searches`` (likelihood-ratio searches
    with the free parameters ``free``) along its parameters' profiles, at
    any level."""

    def __init__(self, searches: Any, free: list[int]) -> None:
        self.searches = searches
        self.free = free
        coords, limits = searches._lr_coords()
        self.coords = [coords[j] for j in free]
        self.theta = np.array(searches.params, dtype=float)
        self.nll = searches._lr_reference_nll()
        self.u_hat = np.array(
            [c.to_u(self.theta[j]) for c, j in zip(self.coords, free)]
        )
        self.box, self.open_ends = within_reach(
            searches._lr_box(self.coords, [limits[j] for j in free]),
            self.u_hat,
            self.coords,
        )
        cov = searches._lr_wald_cov_u(coords, free, self.theta)
        p = len(free)
        if cov is None or not np.all(np.isfinite(cov)):
            cov = 0.01 * np.eye(p)
        self.cov = cov
        self.sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        self._profiles: list[list[tuple[npt.NDArray, float]]] | None = None
        self._gaps: dict[float, list[list[bool]]] = {}
        # The sides (parameter, direction) whose profile reached the end of
        # a parameter's range or of the likelihood's digits (``at_an_end``,
        # ``lost_its_digits``), and how many points it had
        self._out: dict[tuple[int, float], int] = {}
        # Whether the deviance has been asked for where the data's windows
        # have lost their digits
        self.lost = False

    def theta_of(self, u: npt.NDArray) -> npt.NDArray:
        theta = self.theta.copy()
        for j, c, value in zip(self.free, self.coords, u):
            theta[j] = c.from_u(value)
        return theta

    def deviance(self, u: npt.NDArray) -> float:
        for value, (low, high) in zip(u, self.box):
            if not low <= value <= high:
                return np.inf
        theta = self.theta_of(u)
        if np.max(
            np.abs(u - self.u_hat)
        ) > _BY and self.searches._lr_windows_lost(theta):
            self.lost = True
            return np.inf
        d = 2.0 * (self.searches._lr_neg_ll(theta) - self.nll)
        return float(d) if np.isfinite(d) else np.inf

    def least(
        self, k: int, u: npt.NDArray, H: npt.NDArray
    ) -> tuple[npt.NDArray, float, npt.NDArray]:
        """The least deviance with parameter ``k`` held, from ``u``: where
        it is, its value, and the inverse curvature there in the scaled
        coordinates, which the search starts from (``H``)."""
        on = [j for j in range(len(u)) if j != k]
        scale = self.sd[on]

        def f(z: npt.NDArray) -> float:
            full = u.copy()
            full[on] = u[on] + scale * z
            return min(self.deviance(full), 1e10)

        z, fz = np.zeros(len(on)), f(np.zeros(len(on)))
        g = None
        for _ in range(30):
            if g is None:
                g = _slope(f, z)
            step = -H @ g
            fall = float(-g @ step)
            if not np.all(np.isfinite(step)) or fall <= 0.0:
                H, step = np.eye(len(z)), -g
                fall = float(g @ g)
            if fall < _SMALL:
                break
            size = 1.0
            for _ in range(25):
                new = f(z + size * step)
                if new <= fz - 1e-4 * size * fall:
                    break
                size *= 0.35
            else:
                break
            moved = size * step
            z, fz = z + moved, new
            g_new = _slope(f, z)
            y = g_new - g
            along = float(y @ moved)
            if along > 1e-12:
                left = np.eye(len(z)) - np.outer(moved, y) / along
                H = left @ H @ left.T + np.outer(moved, moved) / along
            g = g_new
        full = u.copy()
        full[on] = u[on] + scale * z
        return full, fz, H

    def profiles(self) -> list[list[tuple[npt.NDArray, float]]]:
        if self._profiles is None:
            self._profiles = [
                self._follow(k, d)
                for k in range(len(self.free))
                for d in (-1.0, 1.0)
            ]
        return self._profiles

    def _follow(
        self, k: int, direction: float
    ) -> list[tuple[npt.NDArray, float]]:
        points = [(self.u_hat, 0.0)]
        on = [j for j in range(len(self.free)) if j != k]
        # (the inverse Hessian of the deviance with parameter k held)
        held = (
            self.cov[np.ix_(on, on)]
            - np.outer(self.cov[on, k], self.cov[k, on]) / self.cov[k, k]
        )
        H = 0.5 * held / np.outer(self.sd[on], self.sd[on])
        step = 0.7 * no_wider(self.sd, self.coords)[k]
        end = self.box[k][0 if direction < 0 else 1]
        for _ in range(_VALLEY_MOST):
            u0, _ = points[-1]
            w = u0[k] + direction * step
            if direction * (w - end) >= 0:
                self._out.setdefault((k, direction), len(points))
                break
            if len(points) > 1:
                u1 = points[-2][0]
                start = u0 + (u0 - u1) * (w - u0[k]) / (u0[k] - u1[k])
            else:
                start = u0 + self.cov[:, k] / self.cov[k, k] * (w - u0[k])
            start[k] = w
            if len(points) > 1 and any(
                at_an_end(v, ends, is_open)
                for v, ends, is_open in zip(start, self.box, self.open_ends)
            ):
                self._out.setdefault((k, direction), len(points))
                start = np.clip(start, *np.transpose(self.box))
            still = u0.copy()
            still[k] = w
            if not self.deviance(start) < self.deviance(still) - _SMALL:
                start = still  # (no further out than needed)
            self.lost = False
            u, d, H = self.least(k, start, H)
            if not d < 1e9:
                if self.lost:
                    self._out.setdefault((k, direction), len(points))
                break
            if lost_its_digits(self.deviance, u):
                near = _nearer(self.deviance, u, self.u_hat, k)
                if near is None:
                    self._out.setdefault((k, direction), len(points))
                    break
                u, d = near, self.deviance(near)
            points.append((u, d))
            if d > _VALLEY_HIGH:
                break
            last = [q[1] for q in points[-4:]]
            if (
                len(last) == 4
                and max(last) - min(last) < _VALLEY_LEVEL
                and abs(w - self.u_hat[k]) > 8.0 * self.sd[k]
            ):
                break
            far = abs(w - self.u_hat[k])
            step = min(1.5 * step, max(8.0, 24.0 * self.sd[k], 0.3 * far))
        return points[1:]

    def _gap_after(self, crit: float) -> list[list[bool]]:
        """For each profile, whether it rises above ``crit`` between each
        of its points and the one before (the estimate, for the first),
        both inside the region: the steps can pass over a gap."""
        if crit not in self._gaps:
            self._gaps[crit] = [
                self._gaps_in(n // 2, profile, crit)
                for n, profile in enumerate(self.profiles())
            ]
        return self._gaps[crit]

    def _gaps_in(
        self, k: int, profile: list[tuple[npt.NDArray, float]], crit: float
    ) -> list[bool]:
        unit = np.eye(len(self.u_hat))[k]
        H = np.eye(len(self.free) - 1)

        def sloped(p: tuple[npt.NDArray, float]) -> tuple[float, float, float]:
            u, d = p
            slope = _profile_slope(
                lambda e: self.deviance(u + e * unit), 1e-4 * self.sd[k]
            )
            return float(u[k]), d, slope

        out = []
        last = None
        at = [(self.u_hat, 0.0), *profile]
        for a, b in zip(at, profile):
            now, gap = None, False
            if max(a[1], b[1]) <= crit:
                last = last or sloped(a)
                now = sloped(b)

                def f(w: float) -> float:
                    share = (w - a[0][k]) / (b[0][k] - a[0][k])
                    u = a[0] + share * (b[0] - a[0])
                    return self.least(k, u, H)[1]

                gap = _top_between(f, last, now, crit) is not None
            out.append(gap)
            last = now
        return out

    def open_side(self, k: int, direction: float, crit: float) -> bool:
        """As ``RegionOutline.open_side``. A guess at the next point can leave
        the range of another parameter long before the profile does: the
        search from there then comes back, and the profile goes on. So what
        came after must stay inside too."""
        n = 2 * k + (direction > 0)
        side = self.profiles()[n]
        if (k, direction) not in self._out:
            return False
        d = [0.0, *(p[1] for p in side)]
        w = [0.0, *(abs(p[0][k] - self.u_hat[k]) for p in side)]
        # (the points before it ran out, or a guess did)
        cut = self._out[k, direction]
        return (
            max(d) < crit
            and stays_inside(w[:cut], d[:cut], crit)
            and stays_inside(w, d, crit)
            and not any(self._gap_after(crit)[n][: cut - 1])
        )

    def beyond(
        self,
        psi: Callable[[npt.NDArray], float],
        crit: float,
        bounds: tuple[float, float],
    ) -> tuple[tuple[float, bool] | None, tuple[float, bool] | None]:
        """As ``RegionOutline.beyond``: for each side, a search for the
        function's extreme from the point of the profiles inside the region
        where it is furthest out, and from the last one inside of each profile
        that went far: where the likelihood is a long and narrow valley, the
        last digits of the refits decide which profile follows it, and the
        function can be larger near the estimate than on the valley's first
        stretch. (Not where the function is there many times as far to the
        other side as the bound is to this one: the search comes back from it
        slowly, and to the same place.) A stretch of a profile past a rise
        above ``crit`` may be of another piece of the region: it counts only
        where the function comes back to the bound within it."""
        # (the function there, the point, whether it is past a rise, and
        # whether its profile ends at it)
        found: list[tuple[float, npt.NDArray, bool, bool]] = []
        far_out = []
        for profile, gaps in zip(self.profiles(), self._gap_after(crit)):
            past = False
            before = len(found)
            for n, (u, d) in enumerate(profile):
                past = past or gaps[n]
                if d > crit:
                    past = True
                    continue
                value = psi(self.theta_of(u))
                if np.isfinite(value):
                    found.append((value, u, past, n == len(profile) - 1))
            if len(found) > before and np.any(
                np.abs(found[-1][1] - self.u_hat) > _FAR_OUT * self.sd
            ):
                far_out.append(found[-1])
        centre = psi(self.theta)
        out: list = [None, None]
        for side, (sign, bound) in enumerate(zip((-1.0, 1.0), bounds)):
            if not np.isfinite(bound):
                continue
            gone = self._no_end(psi, crit, sign, bound)
            if gone is not None:
                # (seen to go on that far, and taken to beyond it)
                out[side] = (sign * np.inf, gone > _LONG_WAY)
                continue
            slack = _slack(bound, centre)
            starts = []
            gap = abs(bound - centre)
            for other in (False, True):
                points = [q for q in found if q[2] == other]
                if points:
                    top = max(points, key=lambda q: sign * q[0])
                    starts.append(top)
                    starts += [
                        q
                        for q in far_out
                        if q[2] == other
                        and q is not top
                        and sign * (q[0] - centre) > -_OTHER_SIDE * gap
                    ]
            for value, u, other, last in starts:
                now = bound if out[side] is None else out[side][0]
                if other and sign * (value - now) > slack:
                    # (whether its values come back to the bound, before
                    # its far end is looked for: out there a value of the
                    # function can take a tenth of a second)
                    back, _ = self._climb(psi, crit, -sign, u)
                    if sign * (back - now) > slack:
                        continue
                best, converged = self._climb(psi, crit, sign, u)
                if not sign * (best - now) > slack:
                    continue
                closed = (
                    converged
                    and not last
                    and abs(best - centre) < _LONG_WAY
                    and not _far(best, centre)
                ) and not any(
                    at_an_end(v, ends, is_open)
                    for v, ends, is_open in zip(u, self.box, self.open_ends)
                )
                out[side] = (best, closed)
        return out[0], out[1]

    def _no_end(
        self,
        psi: Callable[[npt.NDArray], float],
        crit: float,
        sign: float,
        bound: float,
    ) -> float | None:
        """How far from the estimate ``psi`` is seen to go on the side
        ``sign``, by the profile or by the search that ended at ``bound``,
        where it is taken to have no end, else ``None``: past ``bound``
        (or anywhere, where ``bound`` is so far out that it stands for no
        end, ``_LONG_WAY``) it grows without slowing along a profile that
        stays inside the region, its deviance falling or levelling off, to
        where a parameter or the likelihood runs out of doubles
        (``open_side``). A function that tends to a value there slows, and
        one that ends far out has a deviance that goes on rising."""
        centre, gone = psi(self.theta), None
        searched = abs(bound - centre)
        for k in range(len(self.free)):
            for way in (-1.0, 1.0):
                if not self.open_side(k, way, crit):
                    continue
                profile = self.profiles()[2 * k + (way > 0)]
                last = profile[: self._out[k, way] - 1][-3:]
                if len(last) < 3:
                    continue
                w = [abs(u[k] - self.u_hat[k]) for u, _ in last]
                v = [sign * psi(self.theta_of(u)) for u, _ in last]
                d = [p[1] for p in last]
                first, second = np.diff(v) / np.diff(w)
                before, now = np.diff(d) / np.diff(w)
                if (
                    (v[-1] > sign * bound or searched > _LONG_WAY)
                    and min(first, second) > _GROWS
                    and second > 0.5 * first
                    and now <= max(_SMALL, 0.5 * before)
                    and d[-1] + 2.0 * (d[-1] - d[-2]) < crit
                ):
                    gone = max(gone or 0.0, searched, v[-1] - sign * centre)
        return gone

    def goes_on(
        self, psi: Callable[[npt.NDArray], float], crit: float, sign: float
    ) -> bool:
        """Whether a profile was left where its deviance is level inside the
        region (``_follow``) with ``psi`` still going out on the side
        ``sign``, and no slower: nothing there says that it has an end."""
        for n, profile in enumerate(self.profiles()):
            k, last = n // 2, profile[-4:]
            if (
                (k, 1.0 if n % 2 else -1.0) in self._out
                or len(last) < 4
                or max(d for _, d in profile) > crit
                or np.ptp([d for _, d in last]) >= _VALLEY_LEVEL
                or any(self._gap_after(crit)[n])
            ):
                continue
            w = [abs(u[k] - self.u_hat[k]) for u, _ in last]
            v = [sign * psi(self.theta_of(u)) for u, _ in last]
            first, second, third = np.diff(v) / np.diff(w)
            if min(first, second, third) > _GROWS and third > 0.5 * first:
                return True
        return False

    def _climb(
        self,
        psi: Callable[[npt.NDArray], float],
        crit: float,
        sign: float,
        u: npt.NDArray,
    ) -> tuple[float, bool]:
        """The extreme of ``psi`` on the side ``sign`` over the region that
        a constrained search from its point ``u`` reaches, always a value it
        has inside the region, and whether the search converged."""
        scale = self.sd

        def f(z: npt.NDArray) -> float:
            v = -sign * psi(self.theta_of(u + scale * z))
            return float(v) if np.isfinite(v) else 1e10

        def g(z: npt.NDArray) -> float:
            return max(crit - self.deviance(u + scale * z), -1e6)

        self.lost = False
        z = np.zeros(len(u))
        best = -f(z)
        for _ in range(4):
            res = minimize(
                f,
                z,
                jac=lambda z: _slope(f, z),
                method="SLSQP",
                constraints=[
                    {"type": "ineq", "fun": g, "jac": lambda z: _slope(g, z)}
                ],
                options={"ftol": 1e-9, "maxiter": 60},
            )
            if not np.all(np.isfinite(res.x)):
                return sign * best, False
            # the last point inside the region on the line to the answer
            low, high = (1.0, 1.0) if g(res.x) >= 0.0 else (0.0, 1.0)
            while high - low > 1e-12:
                mid = 0.5 * (low + high)
                if g(z + mid * (res.x - z)) >= 0.0:
                    low = mid
                else:
                    high = mid
            new = z + low * (res.x - z)
            gain = -f(new) - best
            if gain > 0.0:
                z, best = new, -f(new)
            if gain < 1e-7 * max(1.0, abs(best)):
                # (not where it was stopped by lost digits)
                return sign * best, not self.lost
        return sign * best, False
