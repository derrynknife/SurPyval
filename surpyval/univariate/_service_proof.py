"""Data on which the likelihood of :mod:`service_ageing
<surpyval.univariate.service_ageing>` is proven to have no maximum.

Three facts, each a proof and not a sign, and looked for before the search
(what follows is that a fit *is* the maximum, or that ``theta`` runs to 0):

1. **One effective age.** Where some rate puts every exact failure at one
   effective age, with every other row consistent with a failure there, a
   life of two parameters can be concentrated ever more tightly at that age
   and the density of each failure grows without limit. With one failure,
   or failures alike in age and services, a rate that puts the others on
   the right side of it is enough; with two kinds of failure, the
   difference of their effective ages changes sign between two rates, so
   it is 0 at one between them. (The Exponential can't concentrate.)
2. **The exponential rate, every failure at the longest gap.** With ``m``
   the longest time since a service of any row, ``exp(b m) / b`` bounds
   what any gap adds, and the life's scale can grow with it. A failure at
   ``m`` then contributes ``log r - log scale = log b`` and a constant,
   and an item still running no less than a constant. With every failure
   there the sum rises like ``log b`` as ``b`` grows. The same holds for a
   power rate with ``theta`` held below ``m`` as ``p`` grows.
3. **The power rate, a failure at the longest gap.** With ``theta`` and
   ``p`` both free let ``(m / theta)^p = sqrt(p)`` and ``p`` grow. No gap
   adds more than ``m sqrt(p) / (p + 1)`` to an effective age, which goes
   to 0, and the density of a failure at ``m`` rises by
   ``log(1 + sqrt(p))``: no limit, whatever the other rows. The likelihood
   can still have a peak inside, which is then the estimate, as for a
   distribution with an offset.

**That a fit is the maximum** is shown as for two clocks, by the ceilings of
:mod:`~surpyval.univariate._profile_proof`:

- *The exponential rate.* The log of an effective age is that of a sum of
  integrals of ``exp(b s)``, whose slope in ``b`` is a mean of ``s`` and whose
  bend is a variance: it bends up. A failure adds ``b s_i - y_i``, which bends
  down. ``b`` to infinity: :meth:`Exponentially._to_infinity`. ``b`` to minus
  infinity: ``|b| v`` rises to the number of the gaps, and what is left falls
  as ``b sum n s_i + R log |b|``.
- *A power rate with* ``p`` *held.* An effective age is linear in ``kappa =
  (ref / theta)^p``: the ages of two clocks. Its ends are fits of their own,
  no effect (which the model has) and an age of nothing but the rate's rise
  (which it does not: where that is highest there is no maximum).

Not proven: late entry, no exact failure, a Gamma with rows that are not exact
failures, ``theta`` held with ``p`` free, and both free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate._equivalence_proof import (
    TwoClocks,
    Units,
    rises_to_infinity,
)
from surpyval.univariate._profile_proof import (
    NO_PATH,
    SLACK,
    Existence,
    Nodes,
    Path,
    Rows,
    Verdict,
    as_it_is,
    ceilings,
    climbed,
    concave_verdict,
    from_z,
    lowest,
    rows_of,
    settle,
    slopes,
    to_z,
)
from surpyval.univariate._service_data import ServiceData
from surpyval.univariate._service_rate import to_natural
from surpyval.utils.aliases import canonical_name
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fitted_anyway,
    no_maximum_refusal,
)

if TYPE_CHECKING:
    from surpyval.univariate.service_ageing import ServiceAgeingFitter

_Array = npt.NDArray

#: How clear of a tie two effective ages must be for a proof to use their
#: order, relative to their size.
_CLEAR = 1e-9


def refuse_no_maximum(
    fitter: ServiceAgeingFitter,
    d: ServiceData,
    shape: str,
    fixed: dict[str, float],
) -> str | None:
    """Raise :class:`NoFiniteMaximumError` where the likelihood is proven
    to have no maximum, and none to report. Where it is proven to have no
    upper limit but may have a peak (fact 3), the refusal to give if the
    search finds none; else ``None``."""
    name = fitter.name
    if d.i_obs.size == 0:
        return None
    since = d.since[d.i_obs]
    at_longest = since >= d.longest
    exact = d.i_left.size == 0 and d.i_int.size == 0
    m = d.longest
    grows = (shape == "exponential" and "b" not in fixed) or (
        shape == "power"
        and "p" not in fixed
        and "theta" in fixed
        and fixed["theta"] < m
    )
    refusal = None
    if canonical_name(fitter.dist) != "Exponential":
        refusal = _one_effective_age(name, d, shape, fixed)
    if refusal is None and grows and exact and at_longest.all():
        what = "b" if shape == "exponential" else "p"
        refusal = no_maximum_refusal(
            name,
            f"every failure came {m:.6g} after a service, the longest time "
            f"since one in the data, so {what} can grow without end: a rate "
            "that shoots up just there explains the data ever better",
            "If failures are only found at a service, they happened between "
            "two of them: give each as an interval (c = 2), x its [lower, "
            f"upper]. Otherwise hold {what} with fixed={{'{what}': ...}}, or "
            "give the fit failures at other times since a service",
            wrong="has no upper limit",
        )
    if refusal is not None:
        if fitted_anyway():
            return None
        raise NoFiniteMaximumError(refusal)
    if shape == "power" and not fixed and at_longest.any():
        return no_maximum_refusal(
            name,
            f"a failure came {m:.6g} after a service, the longest time since "
            "one in the data, so a rate that shoots up just there explains "
            "that failure ever better as p grows, and the search found no "
            "peak short of that",
            "Hold p with fixed={'p': 1} (a rate that rises in a straight "
            "line), or use rate='exponential'",
            wrong="has no upper limit",
        )
    return None


def _cores(
    d: ServiceData, shape: str, fixed: dict[str, float]
) -> list[list[tuple]]:
    """Paths of rates, each in small steps, on which fact 1 is looked
    for."""
    if shape == "exponential":
        if "b" in fixed:
            return [[(fixed["b"],)]]
        most = 20.0 / d.longest
        return [[(b,) for b in np.linspace(-most, most, 161)]]
    kappas = [0.0, *np.geomspace(1e-4, 1e4, 80)]
    powers = [fixed["p"]] if "p" in fixed else np.geomspace(0.25, 8.0, 11)
    if "theta" in fixed:
        ratio = np.log(d.ref / fixed["theta"])
        return [[(float(np.exp(p * ratio)), float(p)) for p in powers]]
    return [[(float(k), float(p)) for k in kappas] for p in powers]


def _one_effective_age(
    name: str, d: ServiceData, shape: str, fixed: dict[str, float]
) -> str | None:
    """Fact 1: the refusal, or ``None``."""
    kinds: dict[tuple, int] = {}
    for i in d.i_obs:
        kinds.setdefault((d.x[i], *d.services[i]), int(i))
        if len(kinds) > 2:
            return None
    alike = list(kinds.values())

    def ages(core: tuple) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.asarray(d.ages(shape, core), dtype=float)

    def holds(core: tuple) -> bool:
        """Whether every other row allows a failure at the age that the
        failures have at this rate."""
        v = ages(core)
        at = v[alike[0]]
        if not np.isfinite(v).all():
            return False
        slack = _CLEAR * at
        same = [_kind(d, i) in kinds for i in range(d.x.size)]
        right = all(v[i] < at - slack or same[i] for i in d.i_right)
        left = all(v[i] > at + slack for i in d.i_left)
        inside = all(
            v[i] > at + slack and v[p] < at - slack
            for i, p in zip(d.i_int, d.p_int)
        )
        entered = all(
            v[p] < at - slack
            for i, p in zip(d.i_tl, d.p_tl)
            if d.c[i] != 1 or same[i]
        )
        return right and left and inside and entered

    where = None
    for path in _cores(d, shape, fixed):
        if len(alike) == 1:
            where = next((q for q in path if holds(q)), None)
        else:
            where = _tie(ages, alike, path)
            if where is not None and not holds(where):
                where = None
        if where is not None:
            break
    if where is None:
        return None
    failures = int(np.sum(d.n[d.i_obs]))
    many = "the only failure" if failures == 1 else "every failure"
    return no_maximum_refusal(
        name,
        f"some rate of ageing puts {many} at one effective age, with every "
        "other item on the right side of it, so a life ever more "
        "concentrated there explains the data ever better",
        "Give the fit more failures, at different ages and different times "
        f"since a service (it has {failures})",
        wrong="has no upper limit",
    )


def _kind(d: ServiceData, i: int) -> tuple:
    return (d.x[i], *d.services[i])


def _tie(ages: Any, alike: list[int], path: list[tuple]) -> tuple | None:
    """A rate on the path between two that order the two failures'
    effective ages differently, found by bisection."""

    def ahead(core: tuple) -> float:
        v = ages(core)
        with np.errstate(all="ignore"):
            return float(np.log(v[alike[0]]) - np.log(v[alike[1]]))

    values = [ahead(q) for q in path]
    for a, b, fa, fb in zip(path, path[1:], values, values[1:]):
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if min(fa, fb) < -_CLEAR and max(fa, fb) > _CLEAR:
            for _ in range(200):
                mid = tuple((p + q) / 2.0 for p, q in zip(a, b))
                if mid in (a, b):
                    break
                fm = ahead(mid)
                if (fm > 0) == (fa > 0):
                    a = mid
                else:
                    b = mid
            return a
    return None


# -- the fit is the maximum: the exponential rate -----------------------------
class Exponentially(Path):
    """The log effective age of each point as the rate ``b`` of an
    exponential rate of ageing moves, ``b`` per longest gap in the data. It
    is the log of a sum of integrals of ``exp(b s)``, so it bends up."""

    #: The best value found, in units of one over the longest gap
    best = 0.0

    def __init__(self, rows: Rows, d: ServiceData, points: _Array) -> None:
        self.rows = rows
        order = np.lexsort((d.gap, d.point))
        gap, point = d.gap[order] / d.longest, d.point[order]
        # Gaps alike within a point are taken once, with their number
        new = np.concatenate(
            [[True], (np.diff(gap) != 0) | (np.diff(point) != 0)]
        )
        many = np.diff(np.concatenate([np.flatnonzero(new), [gap.size]]))
        gap, point = gap[new], point[new]
        first = np.searchsorted(point, points)
        size = np.searchsorted(point, points, side="right") - first
        self.at = np.concatenate([[0], np.cumsum(size)[:-1]])
        self.which = np.repeat(np.arange(points.size), size)
        where = np.arange(size.sum()) - self.at[self.which]
        where += first[self.which]
        self.gap, self.many = gap[where], many[where]
        self.unique, self.back = np.unique(self.gap, return_inverse=True)
        self.count = np.add.reduceat(self.many, self.at)
        self.longest = np.maximum.reduceat(self.gap, self.at)
        self.since = (d.since[points] / d.longest)[: rows.exact]
        self.n = rows.n[: rows.exact]
        self._known: dict[float, tuple[_Array, _Array]] = {}

    def _of(self, b: _Array) -> tuple[_Array, _Array]:
        """The log ages, and their slopes in ``b``."""
        known = self._known
        ask = np.array([v for v in b.tolist() if v not in known])
        if ask.size:
            y, slope = self._work_out(ask)
            if len(known) * y.shape[1] > 20_000_000:
                known = self._known = {}
                if ask.size < b.size:
                    return self._work_out(b)
            known.update(zip(ask.tolist(), zip(y, slope)))
        rows = [known[v] for v in b.tolist()]
        return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def _work_out(self, b: _Array) -> tuple[_Array, _Array]:
        g = self.unique
        x = b[:, None] * g
        small = np.abs(x) < 0.05
        x2 = x * x
        safe = np.where(small, 1.0, x)
        size = np.abs(safe)
        rest = -np.expm1(-size)
        # The log of the integral of exp(b s) up to g, and its slope over g:
        # the mean of s / g with the weights exp(b s)
        part = np.log(g) + np.where(
            small,
            x / 2.0
            + x2 / 24.0
            - x2**2 / 2880.0
            + x2**3 / 181440.0
            - x2**4 / 9676800.0,
            np.maximum(safe, 0.0) + np.log(rest / size),
        )
        mean = np.where(
            small,
            0.5
            + x
            * (1.0 / 12.0 - x2 / 720.0 + x2**2 / 30240.0 - x2**3 / 1209600.0),
            np.where(safe > 0, 1.0 / rest, 1.0 - 1.0 / rest) - 1.0 / safe,
        )
        part = part[:, self.back]
        top = np.maximum.reduceat(part, self.at, axis=1)
        w = self.many * np.exp(part - top[:, self.which])
        total = np.add.reduceat(w, self.at, axis=1)
        w *= (mean * g)[:, self.back]
        slope = np.add.reduceat(w, self.at, axis=1) / total
        return top + np.log(total), slope

    def ages(self, q: _Array) -> tuple[_Array, None, _Array]:
        y, _ = self._of(q)
        e = self.rows.exact
        return y, None, (q[:, None] * self.since - y[:, :e]) @ self.n

    def half(self, nodes: Nodes, y: _Array, q: _Array, to: _Array) -> _Array:
        y_to, _ = self._of(to)
        _, slope = self._of(q)
        none = np.zeros(q.size)
        S, size = as_it_is(nodes.pull, y)
        first = ceilings(self.rows, nodes, S, none, size)
        step = to - q
        S, size = lowest(nodes.pull, y, slope * step[:, None], y_to - y)
        # (C bends down)
        rise = (self.since - slope[:, : self.rows.exact]) @ self.n * step
        return np.maximum(first, ceilings(self.rows, nodes, S, rise, size))

    def to_end(self, nodes: Nodes, y: _Array, q: _Array, up: bool) -> _Array:
        none = np.zeros(1)
        if up:
            return self._to_infinity(nodes, float(q[0]))
        # log(|b| v) rises to the log of the number of gaps, and C falls
        # by the time since a service, less log |b|
        if not (q[0] < 0 and -q[0] * (self.since @ self.n) >= self.n.sum()):
            return np.array([np.inf])
        rest = np.log(self.count) - (y + np.log(-q)[:, None])
        S, size = lowest(nodes.pull, y, 0.0 * y, np.maximum(rest, 0.0))
        return ceilings(self.rows, nodes, S, none, size)

    def _to_infinity(self, nodes: Nodes, b: float) -> _Array:
        """The highest ceiling at any rate above ``b``.

        With ``m_i`` the longest of a point's gaps (``M_i`` of them), its log
        age is ``b m_i - log b + e_i``, and ``e_i`` stays between ``log(M_i
        (1 - exp(-b m_i)))`` and the log of ``M_i`` and the other gaps'
        ``exp(-b (m_i - g))``, both taken where the range starts. So ``S`` is
        at least ``A + b T``, ``T = sum pull_i m_i``, and ``C`` at most a
        constant and ``R log b + b D``, ``D = sum n (s_i - m_i)`` over the
        failures, 0 or less. What is left to bound is, for an Exponential,
        ``-b T + R log b + b D``, which falls from where ``T - D >= R / b``;
        and for the others ``-R log(A + b T) + R log b + b D``, with the slope
        ``R A / (b (A + b T)) + D``. It falls all the way if that is not above
        0 at the start; and where ``D = 0`` it goes one way, to ``-R log T``.
        (A Gamma's ``G(d)`` is at most ``-1 - log d``, which is the same.)"""
        none = np.array([np.inf])
        if not b > 0 or not nodes.found[0]:
            return none
        if self.rows.shape == "pair":
            return self._pair_to_infinity(nodes, b)
        rows, pull = self.rows, nodes.pull[0]
        failures = slice(None, rows.exact)
        most = self.longest
        low, high = self._what_is_left(b)
        # (about one point's gap: the pulls add up to 0, and gaps all alike
        # are then a T of exactly 0)
        apart = most - most[0]
        T = float(pull @ apart)
        D = float(self.n @ (self.since - most[failures]))
        A = float(np.sum(np.where(pull > 0, pull * low, pull * high)))
        size = float(np.max(np.abs(low)) + np.max(np.abs(high)))
        A -= float(nodes.loose[0]) * size
        T -= float(nodes.loose[0]) * float(np.max(np.abs(apart)))
        fixed = float(nodes.base[0] + nodes.slack[0] - self.n @ low[failures])
        # (as the ceilings do, it leaves out the C of the node)
        fixed -= float(self.ages(np.array([b]))[2][0])
        R = rows.failures
        if rows.shape == "one":
            if R / b > T - D:
                return none
            return np.array([fixed - A - b * T + R * np.log(b) + b * D])
        if rows.shape == "gamma":
            A += float(nodes.base[0])
            fixed -= float(nodes.base[0])
        S = A + b * T
        if not S > 0 or T < 0:
            return none
        fixed += R * np.log(R) - R
        here = fixed - R * np.log(S / b) + b * D
        if D == 0:
            if not T > 0:
                return none
            return np.array([max(here, fixed - R * np.log(T))])
        return np.array([here]) if R * A / (b * S) + D <= 0 else none

    def _what_is_left(self, b: float) -> tuple[_Array, _Array]:
        """What ``log v - b m + log b`` is between, at any rate above ``b``."""
        most = self.longest
        less = np.exp(b * (self.gap - most[self.which]))
        high = np.log(np.add.reduceat(self.many * less, self.at))
        alike = self.gap == most[self.which]
        top = np.add.reduceat(self.many * alike, self.at)
        return np.log(top) + np.log(-np.expm1(-b * most)), high

    def _pair_to_infinity(self, nodes: Nodes, b: float) -> _Array:
        """The same with no exact failure: both of a pair's ``S`` are at
        least ``A + b T``, and the ceiling falls as either rises."""
        low, high = self._what_is_left(b)
        pull = nodes.pull[0]
        T = pull @ (self.longest - self.longest[0])
        if not np.all(T >= 0):
            return np.array([np.inf])
        y = b * (self.longest - self.longest[0])
        S, size = lowest(
            nodes.pull,
            (y + low)[None],
            np.zeros((1, y.size)),
            (high - low)[None],
        )
        return ceilings(self.rows, nodes, S, np.zeros(1), size)

    def between(self, one: _Array, two: _Array) -> _Array:
        a, b = one - self.best, two - self.best
        near, far = np.minimum(np.abs(a), np.abs(b)), np.maximum(
            np.abs(a), np.abs(b)
        )
        root = np.where(near == 0, 0.75 * far, np.sqrt(near * far))
        side = np.where(a >= 0, 1.0, -1.0)
        same = (a >= 0) | (b <= 0)
        return np.where(same, self.best + side * root, 0.5 * (one + two))

    def further(self, q: float, up: bool) -> float | None:
        q = max(2.0 * q, q + 4.0) if up else min(2.0 * q, q - 4.0)
        return q if abs(q) < 1e6 else None

    def grid(self, theta: _Array, shape: float) -> _Array:
        """Where the life is fitted first."""
        y, slope = self._of(np.array([self.best]))
        z = (self.rows.X @ theta)[None, :] + shape * y
        pull = np.abs(self.rows.n * slopes(self.rows, z))
        width = np.maximum(self.longest, 1e-3) ** 2 / 12.0
        bend = float(
            np.sum((shape * pull) @ width) + self.n @ width[: self.n.size]
        )
        first = min(np.sqrt(SLACK / max(bend, 1e-300)), 0.1)
        if not first > 0:
            first = 0.01
        far = first * 2.7 ** np.arange(
            1 + int(np.ceil(np.log(12.0 / first) / np.log(2.7)))
        )
        return np.unique(self.best + np.concatenate([-far, [0.0], far]))


def _points(dist: Any, d: ServiceData) -> tuple[Rows, _Array] | None:
    """The rows as the proof takes them, and which of the data's points each
    of theirs is; ``None`` where the ceiling does not serve."""
    if d.i_tl.size:
        return None
    # (an interval that opens at age 0 is a row found failed)
    opens = d.x_lo[d.i_int] == 0
    kinds = {
        "exact": d.i_obs,
        "right": d.i_right,
        "left": np.concatenate([d.i_left, d.i_int[opens]]),
        "interval": d.i_int[~opens],
    }
    made = rows_of(canonical_name(dist), kinds, d.n)
    if made is None:
        return None
    rows, points, lower = made
    points = points.copy()
    points[lower] = d.p_int[~opens]
    return rows, points


def path_of(dist: Any, d: ServiceData, b: float) -> Exponentially | None:
    """The path of the data at the rate ``b``; ``None`` where the ceiling
    does not serve."""
    made = _points(dist, d)
    if made is None:
        return None
    rows, points = made
    path = Exponentially(rows, d, points)
    path.best = b * d.longest
    if rows.interval:
        fewer, kept = rows.without_intervals()
        path.relaxed = Exponentially(fewer, d, points[kept])
        path.relaxed.best = path.best
    return path


def power_path_of(
    dist: Any, d: ServiceData, kappa: float, p: float
) -> tuple[TwoClocks, Units] | None:
    """The path of ``kappa`` for a power rate with ``p`` held. An effective
    age is ``sum g + kappa sum g (g / ref)^p / (p + 1)``: that is two clocks,
    ``kappa`` the ``k`` of them, and a failure's rate ``1 + kappa (s /
    ref)^p``."""
    made = _points(dist, d)
    if made is None:
        return None
    rows, points = made
    gap = d.gap / d.ref
    size = d.since.size
    h = np.bincount(d.point, gap, size)
    s = np.bincount(d.point, gap ** (p + 1.0) / (p + 1.0), size)
    units = Units(float(np.max(h)), float(np.max(s)))
    h, s = h[points] / units.h, s[points] / units.s
    w = (d.since[points[: rows.exact]] / d.ref) ** p * units.h / units.s
    best = units.inner(kappa)
    path = TwoClocks(rows, h, s, best, w)
    if not (np.all(h > 0) and np.all(s > 0) and np.all(w > 0)):
        return None
    if rows.interval:
        fewer, kept = rows.without_intervals()
        path.relaxed = TwoClocks(fewer, h[kept], s[kept], best, w)
    return path, units


def judge_power(
    name: str, dist: Any, d: ServiceData, own: _Array, kappa: float, p: float
) -> Verdict:
    """What is proven of a fit with a power rate whose ``p`` was held, of
    the distribution's parameters ``own`` and ``kappa``."""
    made = power_path_of(dist, d, kappa, p)
    if made is None:
        return Verdict()
    path, units = made
    family = canonical_name(dist)

    def shift(q: float) -> float:
        return units.shift(q) + float(np.log(d.ref))

    with np.errstate(all="ignore"):
        theta, s = to_z(family, own, np.empty(0), path.rows, shift(path.best))
        found = settle(path, path.best, theta, s)
        if found.gap is None:
            if rises_to_infinity(path, found.value - PROVEN_WITHIN):
                return Verdict(refusal=_no_ageing_without_gaps(name))
            if found.at_end or found.better is None:
                return Verdict()
        if found.better is None:
            return Verdict(gap=found.gap)
        q, theta, s = found.better
        own, _ = from_z(family, theta, s, path.rows, shift(q))
    natural = to_natural("power", (units.outer(q), p), d.ref)
    return Verdict(better=np.concatenate([own, natural]))


def _no_ageing_without_gaps(name: str) -> str:
    return no_maximum_refusal(
        name,
        "it rises all the way as theta, in the rate of ageing since a "
        "service, goes to 0: just after a service an item hardly ages at "
        "all, beside what it does later",
        "Check the service times, hold p at another value, or use "
        "rate='exponential'",
    )


def _exponential(d: ServiceData, rate: float, b: float) -> Verdict:
    """The proof for an Exponential life with an exponential rate, of
    failures and units running, with late entry or without: ``R a + b sum n
    s_i - exp(a) V(b)``, ``a`` the log of the life's rate and ``V`` the
    integral of ``exp(b s)`` over the time every item was watched. That bends
    up in its log, so the last term is minus the exponential of a function
    that bends up in ``a`` and ``b`` together, and the whole is concave."""
    if d.i_obs.size == 0:
        return Verdict()
    m = d.longest
    gap, inverse = np.unique(d.gap / m, return_inverse=True)
    n = np.concatenate([d.n, np.zeros(d.i_int.size), -d.n[d.i_tl]])
    weight = np.bincount(np.ravel(inverse), n[d.point], gap.size)
    R = float(np.sum(d.n[d.i_obs]))
    ages = float(d.n[d.i_obs] @ d.since[d.i_obs]) / m
    # Nodes over each gap: the integral of a smooth function of s
    x, w = np.polynomial.legendre.leggauss(12)
    s = gap[:, None] * 0.5 * (x + 1.0)
    w = 0.5 * w * gap[:, None] * weight[:, None]

    def moments(t: _Array) -> _Array:
        by = w * np.exp(t[0] + t[1] * s)
        return np.array([by.sum(), (by * s).sum(), (by * s * s).sum()])

    def fun(t: _Array) -> tuple[float, _Array]:
        V = moments(t)
        value = R * t[0] + t[1] * ages - V[0]
        return float(value), np.array([R - V[0], ages - V[1]])

    def information(t: _Array) -> _Array:
        V = moments(t)
        return np.array([[V[0], V[1]], [V[1], V[2]]])

    if not abs(b * m) < 8.0:
        # (twelve nodes are exact to 1e-15 up to there)
        return Verdict()
    return concave_verdict(
        fun,
        information,
        np.array([np.log(rate * m), b * m]),
        lambda t: bool(abs(t[1]) < 8.5),
        lambda t: np.array([np.exp(t[0]) / m, t[1] / m]),
    )


def judge(
    dist: Any,
    d: ServiceData,
    own: _Array,
    b: float,
    held: bool,
) -> Verdict:
    """What is proven of a fit with an exponential rate, of the
    distribution's parameters ``own`` and ``b`` (``held`` where it was)."""
    family = canonical_name(dist)
    if family == "Exponential" and not (held or d.i_left.size or d.i_int.size):
        concave = _exponential(d, float(own[0]), b)
        if concave.gap is not None or concave.better is not None:
            return concave
    path = path_of(dist, d, b)
    if path is None:
        return Verdict()
    shift = float(np.log(d.longest))
    with np.errstate(all="ignore"):
        theta, s = to_z(family, own, np.empty(0), path.rows, shift)
        found = settle(path, path.best, theta, s, held)
        if found.better is None:
            return Verdict(gap=found.gap)
        q, theta, s = found.better
        own, _ = from_z(family, theta, s, path.rows, shift)
    return Verdict(better=np.append(own, q / d.longest))


def maximum_exists(
    fitter: ServiceAgeingFitter,
    d: ServiceData,
    shape: str,
    fixed: dict[str, float],
) -> Existence:
    """Whether the log-likelihood of a life that ages since a service has a
    highest value, with no fit made first."""
    dist = fitter.dist
    try:
        endless = refuse_no_maximum(fitter, d, shape, fixed)
    except NoFiniteMaximumError as refused:
        return Existence(False, str(refused))
    if endless is not None:
        return Existence(False, endless)
    path: Path | None = None
    if shape == "exponential" and not fixed:
        path = path_of(dist, d, 0.0)
    elif shape == "power" and list(fixed) == ["p"]:
        made = power_path_of(dist, d, 1.0, fixed["p"])
        path = None if made is None else made[0]
    else:
        return Existence(None, "only one free number of the rate is covered")
    if path is None:
        return Existence(None, NO_PATH)
    done = climbed(path)
    if done is None:
        return Existence(None, "the life could be fitted at no rate")
    found, _ = done
    if found.gap is not None:
        return Existence(True)
    if isinstance(path, TwoClocks) and rises_to_infinity(
        path, found.value - PROVEN_WITHIN
    ):
        return Existence(False, _no_ageing_without_gaps(fitter.name))
    return Existence(None, "the ceilings did not settle every rate")
