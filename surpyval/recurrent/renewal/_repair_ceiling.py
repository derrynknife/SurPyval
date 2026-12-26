r"""How high the likelihood of a repair model with a Weibull life can be, over
every repair and every life at once.

**The likelihood.** Between two failures the hazard is ``k t**(b - 1)`` at the
item's age ``t``, which goes from ``v`` to ``v + x`` over a gap ``x``. ``v`` is
a polynomial in one number ``q`` with no negative coefficient, none of it left
at ``q = 0``: the Kijima ``q``, and ``1 - rho`` for ARA with any memory
(there up to 1). ``k`` is best at the ``N`` failures over the integral, which
leaves

.. math::
    P(q, b) = (b - 1) \sum_{failures} \ln(v + x) - N \ln \sum_{rows}
    \int_v^{v + x} t^{b - 1} dt + N \ln N - N .

Where covariates put the items in groups, each with a scale of its own, ``P``
is the sum of the groups' own, at the same ``q`` and ``b``. All that is said
of ``P`` below is said of each group's and adds up: the slopes, their bounds,
and the concavity.

**At one q** it is concave in ``b``. Its slope there is ``N E[L] - sum L(v +
x)``, with ``L`` the log of a fixed time over ``t`` and ``E`` the mean over the
integrals, taken together as one law of ``t``. So a slope above 0 at ``b1`` and
one below 0 at ``b2`` have the best ``b`` between them.

**Along q** the best over ``b``, ``p(q)``, has the slope

.. math::
    (b - 1) \Big( \sum_{failures} \frac{v'}{v + x} - N E[v' / t] \Big)

at that best ``b`` (the envelope theorem: ``b`` is one point, and ``P`` is
smooth in both).

**A cell** is a range of ``q``. Every piece above is monotone. ``v`` and
``v'`` rise with ``q``, and so does ``d ln v / d ln q``. In a row, the law of
``t`` has the density ``t**(b - 1)`` on ``[v, v + x]``: a larger ``b`` or ``v``
makes ``t`` larger, in that every chance of being above a value rises (of a
range of one density that moves right; and by the ratio of the densities, for
``b``). So the mean of a falling function of ``t`` falls with both. A row's
integral, in units of a time ``T`` that no age in the cell passes, falls with
``b``, and rises with ``v`` for ``b`` above 1 and falls below. The mean of ``v
/ t`` rises with ``q`` and falls with ``b``. The values at the ends of the
cell therefore bound every piece, and those the slopes. A cell is done with

- where the slope in ``q`` has one sign: ``p`` is highest at an end of it; or
- where the value at its middle, and the largest slope times half its width,
  is nowhere above the fit by more than is allowed.

What is left is cut up. (Close to a peak the slope is small, and so is the
width of the cells that hold it: a few hundred cells are enough.)

**q without end** (Kijima). ``v`` nears ``a q**d``, with ``d`` the failures
before (Kijima II) or 1 (I), so ``P`` tends to minus infinity unless ``c = (b
- 1) ln q`` stays bounded. There ``b`` tends to 1, and the likelihood to that
of gaps of a constant rate, ``k exp(c d)``, whose highest value ``F(c)`` is
concave in ``c``: call it ``B``. Past ``ln q = s``, with ``K`` a bound on the
slope in ``b`` that ``c`` leaves out, ``P <= F(c) + |c| K / s`` for ``b``
within 1/2 of 1 (:func:`tail_ceiling`); where that is below ``F(0)`` at the
ends, the value for ``b = 1``, the best ``b`` is within them, by concavity. So
past some ``q`` nothing is more than a little above ``B``. Where the fit is
not above ``B``, the slope of ``p`` from there on is that of ``-(b - 1) D /
s``, ``D`` the slope in ``b`` at the limit, and its sign settles whether ``p``
nears ``B`` from below, all the way, or from above (:func:`tail_way`).

So the likelihood has a maximum where some ``p(q)`` is above ``B``, or it
nears ``B`` from above, and none where ``p`` is below ``B`` everywhere: then
``B`` is its least upper bound, and nothing reaches it.

**No failure after a repair** (Kijima). The later rows only take away. For ``b
<= 1`` they take less the larger ``q`` is, and nothing in the limit: the least
upper bound is that of the first gaps alone, and is not reached. For ``b >=
1`` they take least at ``q = 0``. So there is a maximum where the renewal
process of ``b >= 1`` reaches the bound for ``b <= 1``, and otherwise none.

**A failure at the instant of another** (``x = 0``) has the hazard at the age
``v`` itself. As ``q`` goes to 0 so does ``v``, and for any ``b`` below 1 the
hazard there grows without limit, while the integrals stay as they are: the
likelihood has no upper limit, and nothing below is asked of such data. (A
fit at an ordinary peak of it is a local maximum.)

**One age.** ``b`` runs off only where some ``q`` gives every failure the same
age ``t``, and no row a higher one (:func:`one_age_at`): the likelihood then
has no upper limit. Otherwise, at every ``q``, ``P`` falls without end as ``b``
grows, evenly near that ``q``, and as ``b`` falls to 0 (the integral of an
item's first gap then grows as ``1 / b``, whatever ``q``). With ``q`` in ``[0,
1]``, a closed range, that is all there is: ARA has a maximum on all other
data.

Rounding: every slope and value is widened by a share (:func:`_share`) of the
size of the sums it is made of.

These are Theorems 3 to 11 of ``docs/proofs/repair.rst``, proven there.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.renewal._no_maximum import ROUNDING
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum_proof import exactly

Array = npt.NDArray

_EPS = 0.5 * float(np.finfo(float).eps)
#: The most cells looked at before a proof is given up.
_BUDGET = 20000
#: The logs of q past which the tail is tried to be bounded.
_TOPS = (
    *(3.0, 5.0, 8.0, 14.0, 25.0, 45.0, 80.0, 150.0, 300.0, 600.0),
    *(1200.0, 2400.0, 5000.0, 10000.0),
)
#: The log of q below which it is one cell, with 0, at first.
_LOW = -7.0
#: The row evaluations a round of cells aims at.
_SHARE = 3000


# -- one row's law of t, with s = ln((v + x) / t) / delta on [0, 1] -----------


def _phi(z: Array) -> Array:
    """``(1 - exp(-z)) / z``: 1 at 0, 0 at infinity."""
    out = -np.expm1(-z) / z
    return np.where(z == 0, 1.0, out)


def _depth(z: Array) -> Array:
    """``z`` times the mean of ``s`` under the density ``exp(-z s)``."""
    y = z * z
    out = np.where(
        np.abs(z) < 0.1,
        z / 2 - y * (1 / 12 - y * (1 / 720 - y * (1 / 30240 - y / 1209600))),
        1.0 - z / np.expm1(z),
    )
    return np.where(z == np.inf, 1.0, out)


def _square_depth(z: Array) -> Array:
    """``z**2`` times the mean of ``s**2`` (it only places the steps)."""
    out = np.where(
        np.abs(z) < 1e-2, z * z / 3, 2.0 - (z * z + 2 * z) / np.expm1(z)
    )
    return np.where(z == np.inf, 2.0, out)


class Ends(NamedTuple):
    """The logs of the ages at the ends of the gaps, those of the ratios to
    the ages at their starts, and the logs of these."""

    top: Array
    delta: Array
    log_delta: Array


class Ages(NamedTuple):
    """The logs of the ages ``v`` that the gaps start from, and of their
    slopes in ``q``, at each log of ``q`` (a row each)."""

    log_v: Array
    log_slope: Array
    log_q: Array


def _share(ends: tuple[Ends, ...], shape: Array, repairs: float) -> Array:
    """What sums over the rows of a cell are widened by for rounding, of their
    size. ``repairs`` is one more than the most repairs before a row, squared
    for a slope in ``q``. The count behind the 1024 is Theorem 14 of
    ``docs/proofs/repair.rst``."""
    size = np.zeros(shape.size)
    for at in ends:
        began = np.where(np.isinf(at.delta), 0.0, at.top - at.delta)
        for logs in (at.top, began, at.log_delta):
            known = np.where(np.isfinite(logs), np.abs(logs), 0.0)
            size = np.maximum(size, np.max(known, axis=1))
    rows = ends[0].top.shape[1]
    much = 1.0 + shape + np.abs(np.log(shape))
    share = _EPS * (1024.0 * repairs * much * (1.0 + size) + 8.0 * rows)
    # (the count leaves out products of two errors)
    return np.where(share < 1e-3, share, np.inf)


def _part(t: Any, k: int, i: int) -> Any:
    return type(t)(*(x[i * k : (i + 1) * k] for x in t))


def _ends(log_x: Array, log_v: Array) -> Ends:
    delta = np.where(np.isneginf(log_x), 0.0, np.logaddexp(0.0, log_x - log_v))
    new = np.isneginf(log_v)
    delta = np.where(new & np.isfinite(log_x), np.inf, delta)
    # (a gap next to nothing beside its age keeps its size in the log)
    ratio = log_x - log_v
    log_delta = np.where(ratio < -37.0, ratio, np.log(delta))
    return Ends(np.where(new, log_x, log_v + delta), delta, log_delta)


def _log_mass(at: Ends, b: Array, log_T: Array) -> Array:
    """The log of the integral of ``(t / T)**(b - 1)`` over the row, over
    ``T``."""
    inner = np.where(
        np.isinf(at.delta),
        -np.log(b),
        at.log_delta + np.log(_phi(b * at.delta)),
    )
    return b * (at.top - log_T) + inner


def _inverse(at: Ends, b: Array) -> Array:
    """The mean of ``(v + x) / t``: infinite from age 0 for ``b <= 1``."""
    out = _phi((b - 1) * at.delta) / _phi(b * at.delta)
    new = np.where(b > 1, b / (b - 1), np.inf)
    return np.where(np.isinf(at.delta), new, out)


def _averages(
    low: Array, high: Array, least: Array, most: Array, about: Array
) -> tuple[Array, Array]:
    """The least and the most that the mean of values between ``least`` and
    ``most`` can be, with weights between ``low`` and ``high`` (a row each);
    ``about`` is any number, best near the mean."""
    c = about[:, None]
    up = np.sum(
        high * np.maximum(most - c, 0) - low * np.maximum(c - most, 0), axis=1
    )
    down = np.sum(
        low * np.maximum(least - c, 0) - high * np.maximum(c - least, 0),
        axis=1,
    )
    few, many = low.sum(axis=1), high.sum(axis=1)
    return (
        about + np.where(down > 0, down / many, down / few),
        about + np.where(up > 0, up / few, up / many),
    )


def _widened(
    low: Array,
    high: Array,
    least: Array,
    most: Array,
    about: Array,
    share: Array,
    lean: float = 0.0,
) -> tuple[Array, Array]:
    """The same of numbers of at least 0 that rounding can have moved by a
    ``share``, and ``least`` and ``most`` by that of ``lean`` as well: widened
    before the means are taken, as a mean can move by more than they do."""
    w = np.minimum(share, 1.0)[:, None]
    return _averages(
        low * (1.0 - w),
        high * (1.0 + w),
        least - w * (lean + least),
        most + w * (lean + most),
        about,
    )


# -- the data -----------------------------------------------------------------


class Group(NamedTuple):
    rows: Any
    f: Array
    N: float


class History:
    """The gaps of the items (rows grouped by item, in order), of which the
    last of an item alone may be censored, with ages of the ``kind`` ``"i"``
    or ``"ii"`` (Kijima) or ``"ara"`` with memory ``m``, in units of a time of
    their own (:attr:`shift`). ``exact`` are the gaps as fractions, where they
    are not decimals as they were written, and ``group`` names each row's
    group, where the items of each have a scale of their own."""

    def __init__(
        self,
        gap: npt.ArrayLike,
        failed: npt.ArrayLike,
        item: npt.ArrayLike,
        kind: str,
        m: float = 1,
        exact: list | None = None,
        group: npt.ArrayLike | None = None,
    ) -> None:
        given = np.asarray(gap, dtype=float)
        fails = np.asarray(failed, dtype=bool)
        item = np.asarray(item)
        n = given.size
        start = np.r_[True, item[1:] != item[:-1]]
        first = np.maximum.accumulate(np.where(start, np.arange(n), 0))
        self.exact = given.tolist() if exact is None else exact
        self.fails = fails
        self.position = np.arange(n) - first
        # (a row that ends as it began was not watched)
        self.kept = np.flatnonzero(fails | (given > 0))
        self.f = fails[self.kept]
        self.N = float(self.f.sum())
        each = np.zeros(n, dtype=int) if group is None else np.asarray(group)
        #: Each row's group, of the items that share a scale
        self.group = each
        #: For each group with a failure: its rows among those kept, which of
        #: these are failures, and how many are
        self.groups: list[Group] = []
        names = np.unique(each[self.kept])
        for name in names:
            rows: Any = slice(None)
            if names.size > 1:
                rows = np.flatnonzero(each[self.kept] == name)
            f = self.f[rows]
            if f.any():
                self.groups.append(Group(rows, f, float(f.sum())))
        unit = float(np.exp(np.log(given[given > 0]).mean()))
        self.gap = given / unit
        #: What the log-likelihood in these units is above the one asked for
        self.shift = self.N * float(np.log(unit))
        self.unit = unit
        longest = int(self.position.max(initial=0))
        self.steps = [
            np.flatnonzero(self.position == k) for k in range(1, longest + 1)
        ]
        # (item by item: a difference of running totals loses digits)
        self.before = np.zeros(n)
        for later in self.steps:
            self.before[later] = self.before[later - 1] + self.gap[later - 1]
        with np.errstate(divide="ignore"):
            self.log_gap = np.log(self.gap)
            self.log_before = np.log(self.before)
        self.log_x = self.log_gap[self.kept]
        self.kind = kind
        self.memory = 1.0 if kind == "i" else float(m)
        if kind == "ii":
            self.memory = np.inf
        #: The last power of q in each row's age
        self.degree = np.minimum(self.position, self.memory).astype(int)
        self.top_place = longest
        self.full = self.memory >= longest

    def ages(self, log_q: npt.ArrayLike) -> Ages:
        th = np.asarray(log_q, dtype=float)[:, None]
        k = self.kept
        if self.memory == 1:
            slope = self.log_before[k]
            log_v = np.where(np.isneginf(slope), -np.inf, th + slope)
            slope = np.broadcast_to(slope, log_v.shape)
            return Ages(log_v, slope, th[:, 0])
        shape = (th.shape[0], self.gap.size)
        log_v, log_slope = np.full(shape, -np.inf), np.full(shape, -np.inf)
        if self.full:
            # v = q (v before + x before)
            order = np.zeros(shape)
            for rows in self.steps:
                was = log_v[:, rows - 1]
                age = np.logaddexp(was, self.log_gap[rows - 1])
                log_v[:, rows] = th + age
                share = np.where(np.isneginf(was), 0.0, np.exp(was - age))
                grown = 1.0 + order[:, rows - 1] * share
                order[:, rows] = grown
                log_slope[:, rows] = age + np.log(grown)
            return Ages(log_v[:, k], log_slope[:, k], th[:, 0])
        # Horner's rule, from the last power down (q is at most 1 here)
        q = np.exp(th)
        rows = np.flatnonzero(self.position > 0)
        degree = self.degree[rows]
        value = np.zeros((th.shape[0], rows.size))
        slope = np.zeros_like(value)
        for j in range(int(degree.max()), 0, -1):
            a = np.where(
                degree == j,
                self.before[rows - j + 1],
                np.where(degree > j, self.gap[rows - j], 0.0),
            )
            slope = value + a + q * slope
            value = q * (value + a)
        log_v[:, rows], log_slope[:, rows] = np.log(value), np.log(slope)
        return Ages(log_v[:, k], log_slope[:, k], th[:, 0])


# -- the likelihood, with the scale at its best -------------------------------


class Point(NamedTuple):
    value: Array
    slope: Array
    curve: Array


class Profile:
    """``P(q, b)`` of the ``history``, at points and over cells of ``q``;
    ``fixed`` is ``b`` where it is known (a Rayleigh's 2)."""

    def __init__(self, history: History, fixed: float | None = None) -> None:
        self.h, self.fixed = history, fixed
        self.f, self.N = history.f, history.N

    def ends(self, log_q: npt.ArrayLike) -> tuple[Ages, Ends]:
        ages = self.h.ages(log_q)
        return ages, _ends(self.h.log_x, ages.log_v)

    def at(self, at: Ends, shape: Array) -> Point:
        """The value, with the slope in ``b`` and minus the second
        derivative."""
        b = shape[:, None]
        value = slope = curve = np.zeros(shape.size)
        for rows, f, N in self.h.groups:
            own = Ends(*(x[:, rows] for x in at))
            log_T = own.top.max(axis=1, keepdims=True)
            logs = _log_mass(own, b, log_T)
            size = logs.max(axis=1, keepdims=True)
            mass = np.exp(logs - size)
            total = mass.sum(axis=1)
            short = log_T - own.top
            fails = short[:, f].sum(axis=1)
            z = b * own.delta
            d1, d2 = _depth(z) / b, _square_depth(z) / b**2
            m1 = np.sum(mass * (short + d1), axis=1) / total
            m2 = np.sum(mass * (short * (short + 2 * d1) + d2), axis=1) / total
            level = np.log(N) - 1.0 - log_T[:, 0] - np.log(total) - size[:, 0]
            value = value + N * level - (shape - 1) * fails
            slope = slope + N * m1 - fails
            curve = curve + N * (m2 - m1 * m1)
        return Point(value, slope, curve)

    def best_shape(
        self, at: Ends, guess: Array, steps: int = 200, tol: float = 1e-3
    ) -> Array:
        """The best ``b`` at each point, near enough (Newton's method inside
        a bracket)."""
        b = np.array(guess, dtype=float)
        if self.fixed is not None:
            return np.full(b.size, self.fixed)
        low, high = np.zeros(b.size), np.full(b.size, np.inf)
        live = np.arange(b.size)
        for _ in range(steps):
            _, g, info = self.at(Ends(*(x[live] for x in at)), b[live])
            now = b[live]
            low[live] = np.where(g > 0, now, low[live])
            high[live] = np.where(g > 0, high[live], now)
            new = np.clip(now + g / info, now / 4, now * 4)
            half = np.where(
                np.isfinite(high[live]),
                0.5 * (low[live] + high[live]),
                4 * now,
            )
            inside = (new > low[live]) & (new < high[live])
            new = np.where(inside | (g == 0), new, half)
            b[live] = new
            live = live[(np.abs(new - now) > tol * now) & (new < 1e12)]
            if not live.size:
                break
        return b

    def shape_slope(self, one: Ends, two: Ends, shape: Array) -> tuple:
        """The least and the most that the slope in ``b`` is at ``shape``, for
        ``q`` from one end of the cell to the other."""
        b = shape[:, None]
        low_s = high_s = np.zeros(shape.size)
        share = _share((one, two), shape, self.h.top_place + 1.0)
        for rows, f, N in self.h.groups:
            x = Ends(*(t[:, rows] for t in one))
            y = Ends(*(t[:, rows] for t in two))
            log_T = y.top.max(axis=1, keepdims=True)
            m1, m2 = _log_mass(x, b, log_T), _log_mass(y, b, log_T)
            size = np.maximum(m1, m2).max(axis=1, keepdims=True)
            m1, m2 = np.exp(m1 - size), np.exp(m2 - size)
            # (a weight too small to hold is no less than 0, and below this)
            low, high = np.minimum(m1, m2), np.maximum(m1, m2) + 1e-300
            L1 = log_T - x.top + _depth(b * x.delta) / b
            L2 = log_T - y.top + _depth(b * y.delta) / b
            both = m1 + m2
            about = np.sum(both * 0.5 * (L1 + L2), axis=1) / both.sum(axis=1)
            least, most = _widened(low, high, L2, L1, about, share, 1.0)
            most_f = (log_T - x.top)[:, f].sum(axis=1)
            least_f = (log_T - y.top)[:, f].sum(axis=1)
            pad = share * (N * (most + 1.0) + most_f)
            low_s = low_s + N * least - most_f - pad
            high_s = high_s + N * most - least_f + pad
        return low_s, high_s

    def most_at(self, one: Ends, two: Ends, b: float) -> Array:
        """What ``P`` is nowhere above at the shape ``b``, for ``q`` from one
        end of the cell to the other."""
        shape = np.full(one.top.shape[0], b)
        total = np.zeros(shape.size)
        for rows, f, N in self.h.groups:
            x = Ends(*(t[:, rows] for t in one))
            y = Ends(*(t[:, rows] for t in two))
            log_T = y.top.max(axis=1, keepdims=True)
            logs = [_log_mass(t, shape[:, None], log_T) for t in (x, y)]
            low = np.minimum(*logs)
            size = low.max(axis=1, keepdims=True)
            mass = np.log(np.exp(low - size).sum(axis=1)) + size[:, 0]
            # (b - 1) times the fewest, or the most, that the failures lack
            short = (log_T - (y if b >= 1 else x).top)[:, f].sum(axis=1)
            part = N * (np.log(N) - 1.0 - log_T[:, 0] - mass)
            total = total + part - (b - 1) * short
        return total + self.error(two, shape, total)

    def repair_slope(
        self,
        ages: tuple[Ages, Ages],
        ends: tuple[Ends, Ends],
        shapes: tuple[Array, Array],
        log_unit: Array,
    ) -> tuple[Array, Array]:
        """The least and the most that the slope of ``P`` in ``q`` is, times
        ``exp(log_unit)`` (or, where ages outrun the gaps, that in the log of
        ``q``, which is no less than it at the cell's low end), for ``q`` in
        the cell and ``b`` between the two ``shapes``."""
        (a1, a2), (one, two) = ages, ends
        b1, b2 = shapes[0][:, None], shapes[1][:, None]
        unit = log_unit[:, None]

        def pick(cond: Array, x: Ends, y: Ends) -> Ends:
            return Ends(*(np.where(cond, s, t) for s, t in zip(x, y)))

        moves = ~np.isneginf(a2.log_slope)
        # which slope to take: in the log of q ages hardly move where they
        # are far longer than the gaps, in q itself where they are shorter
        count = np.maximum(moves.sum(axis=1), 1)
        mean = np.sum(np.where(moves, np.minimum(one.delta, 9.0), 0.0), axis=1)
        aged = (mean / count < 0.7) & (log_unit == a1.log_q)
        on = aged[:, None]
        by_q1, by_q2 = a1.log_q[:, None], a2.log_q[:, None]
        r1 = np.where(
            on,
            np.exp(a1.log_slope + by_q1 - one.top),
            np.exp(a1.log_slope + unit - two.top),
        )
        r2 = np.where(
            on,
            np.exp(a2.log_slope + by_q2 - two.top),
            np.exp(a2.log_slope + unit - one.top),
        )
        i1 = _inverse(pick(on, one, two), b2)
        i2 = _inverse(pick(on, two, one), b1)
        # (a gap of 0 has no weight, whatever its slope)
        counts = moves & (self.h.log_x > -np.inf)
        g1 = np.where(counts, r1 * i1, 0.0)
        g2 = np.where(counts, r2 * i2, 0.0)
        ends_low, ends_high = pick(b2 >= 1, one, two), pick(b1 >= 1, two, one)
        least_g = most_g = np.zeros(log_unit.size)
        share = np.maximum(
            *(
                _share((one, two), b, (self.h.top_place + 1.0) ** 2)
                for b in shapes
            )
        )
        for rows, f, N in self.h.groups:
            log_T = two.top[:, rows].max(axis=1, keepdims=True)
            low = _log_mass(Ends(*(x[:, rows] for x in ends_low)), b2, log_T)
            high = _log_mass(Ends(*(x[:, rows] for x in ends_high)), b1, log_T)
            size = high.max(axis=1, keepdims=True)
            low, high = np.exp(low - size), np.exp(high - size) + 1e-300
            v1, v2 = g1[:, rows], g2[:, rows]
            about = np.sum(low * v1, axis=1) / low.sum(axis=1)
            least, most = _widened(low, high, v1, v2, about, share)
            most = np.where(np.isnan(most), np.inf, most)
            least = np.where(np.isnan(least), 0.0, least)
            f1 = r1[:, rows][:, f].sum(axis=1)
            f2 = r2[:, rows][:, f].sum(axis=1)
            least_g = least_g + (f1 - N * most) - share * (f1 + N * most)
            most_g = most_g + (f2 - N * least) + share * (f2 + N * about)
        e1, e2 = shapes[0] - 1, shapes[1] - 1
        four = np.array([e1 * least_g, e1 * most_g, e2 * least_g, e2 * most_g])
        s1, s2 = four.min(axis=0), four.max(axis=0)
        unknown = np.isnan(four).any(axis=0)
        return np.where(unknown, -np.inf, s1), np.where(unknown, np.inf, s2)

    def error(self, at: Ends, shape: Array, value: Array) -> Array:
        """What rounding can have made of a value."""
        log_T = np.abs(at.top).max(axis=1)
        own = 16.0 * _EPS * (np.abs(value) + self.N * log_T * (2 + shape))
        own = own + 16.0 * _EPS * abs(self.h.shift)
        share = _share((at,), shape, self.h.top_place + 1.0)
        return own + share * self.N * (2 + np.log(self.N))

    def steepest(self, at: Ends, shape: Array, slope: Array) -> Array:
        """The most that the size of the slope in ``b`` can be, where ``slope``
        was worked out."""
        log_T = at.top.max(axis=1, keepdims=True)
        fails = (log_T - at.top)[:, self.f].sum(axis=1)
        size = np.abs(slope)
        share = _share((at,), shape, self.h.top_place + 1.0)
        return size + share * (size + 2.0 * fails + self.N)

    def best_at(self, log_q: npt.ArrayLike) -> tuple[Array, Array, Array]:
        """``p`` at each log of ``q``: its value, the most it can be, and
        ``b``."""
        with np.errstate(all="ignore"):
            _, at = self.ends(log_q)
            b = self.best_shape(at, np.full(at.top.shape[0], 1.5), tol=1e-12)
            value, slope, _ = self.at(at, b)
            most = value + self.error(at, b, value)
            if self.fixed is None:
                room = 1e-5 * b
                holds = (self.shape_slope(at, at, b - room)[0] > 0) & (
                    self.shape_slope(at, at, b + room)[1] < 0
                )
                most = np.where(
                    holds, most + self.steepest(at, b, slope) * room, np.inf
                )
        # (a failure at age 0 where the hazard is 0 there)
        return value, np.where(np.isneginf(value), -np.inf, most), b


# -- the cells ----------------------------------------------------------------


class Ceiling(NamedTuple):
    """What :func:`ceiling` found, in the units of the history."""

    #: Nothing in the range is above this; infinite where that is not shown.
    top: float
    #: The highest value met, and where: the log of ``q``, and ``b``.
    best: float
    log_q: float
    shape: float
    #: How many cells it took.
    cells: int


def ceiling(
    p: Profile,
    high: float,
    target: float,
    within: float = PROVEN_WITHIN,
    budget: int = _BUDGET,
    low: float = -np.inf,
) -> Ceiling:
    """A ceiling of ``p(q)`` from ``q = exp(low)`` (0, if not given) to
    ``exp(high)``, where it is no more than ``within`` above the higher of
    ``target`` and what is met on the way."""
    if np.isneginf(low):
        edges = np.linspace(min(_LOW, high - 7.0), high, 25)
        A, B = np.r_[-np.inf, edges[:-1]], edges
    else:
        edges = np.linspace(low, high, 25)
        A, B = edges[:-1], edges[1:]
    guess: Array | None = None
    # the ends of the range are points like any other
    value, most, b0 = p.best_at([low, high])
    j = int(np.argmax(value))
    best = (float(value[j]), (low, high)[j], float(b0[j]))
    top, used = -np.inf, 0
    rising: list[float] = []
    falling: list[float] = []
    while A.size:
        used += A.size
        if used > budget:
            return Ceiling(np.inf, *best, used)
        new = np.isneginf(A)
        k, middle = A.size, np.where(new, B - np.log(2.0), 0.5 * (A + B))
        with np.errstate(all="ignore"):
            ages, ends = p.ends(np.r_[middle, B, A])
            at, two, one = (_part(ends, k, i) for i in range(3))
            if guess is None:
                b = p.best_shape(at, np.full(k, 1.5))
            else:
                b = p.best_shape(at, guess, steps=8, tol=1e-3)
            value, slope, info = p.at(at, b)
            j = int(np.nanargmax(value))
            if value[j] > best[0]:
                best = float(value[j]), float(middle[j]), float(b[j])
            if p.fixed is None:
                r1, r2 = p.shape_slope(one, two, b)
                down = 1.3 * np.maximum(-r1, 0) / info
                up = 1.3 * np.maximum(r2, 0) / info
                b1 = b - np.fmin(down, 0.7 * b) - 1e-9 * b
                b2 = b + np.fmin(up, 9 * b) + 1e-9 * b
                held = (p.shape_slope(one, two, b1)[0] > 0) & (
                    p.shape_slope(one, two, b2)[1] < 0
                )
            else:
                b1 = b2 = b
                held = np.ones(k, dtype=bool)
            s1, s2 = p.repair_slope(
                (_part(ages, k, 2), _part(ages, k, 1)),
                (one, two),
                (b1, b2),
                np.where(new, B, A),
            )
            up_, down_ = held & (s1 > 0), held & (s2 < 0)
            # half the width, in units of exp(log_unit)
            half = np.where(new, 0.5, np.exp(B - A) - np.exp(0.5 * (B - A)))
            most = value + p.error(at, b, value)
            if p.fixed is None:
                most = most + p.steepest(at, b, slope) * (b2 - b1)
            most = most + half * np.maximum(np.abs(s1), np.abs(s2))
        level = max(target, best[0]) + within
        done = held & ~up_ & ~down_ & (most <= level)
        if np.any(done):
            top = max(top, float(most[done].max()))
        rising += B[up_].tolist()
        falling += A[down_].tolist()
        left = ~(up_ | down_ | done)
        if not np.any(left):
            break
        A, B, b = A[left], B[left], b[left]
        if np.any(B - A < 1e-12 * np.maximum(1.0, np.abs(B))):
            return Ceiling(np.inf, *best, used)
        m = max(2, min(8, _SHARE // (A.size * p.f.size)))
        start = np.where(np.isneginf(A), B - m, A)
        cuts = start[:, None] + (B - start)[:, None] * np.linspace(0, 1, m + 1)
        cuts[:, 0], cuts[:, -1] = A, B
        A, B, guess = (
            cuts[:, :-1].ravel(),
            cuts[:, 1:].ravel(),
            np.repeat(b, m),
        )
    # A cell on which p rises is no higher than its high end, and that is in
    # the next one, unless p falls there or the range ends
    peaks = set(rising) & {*falling, high}
    if low in falling:
        peaks.add(low)
    if peaks:
        where = sorted(peaks)
        value, most, b0 = p.best_at(where)
        j = int(np.argmax(value))
        if value[j] > best[0]:
            best = float(value[j]), float(where[j]), float(b0[j])
        top = max(top, float(most.max()))
    return Ceiling(top, *best, used)


# -- q without end ------------------------------------------------------------


class Limit(NamedTuple):
    """The law that a ``q`` running off tends to: gaps of a constant rate,
    ``exp(c d)`` of the first ones'."""

    #: The best ``c``, and the log-likelihood there: no less than ``B``, and
    #: (``found``) no more
    c: float
    value: float
    found: float
    #: The slope in ``b`` there with ``c`` held (``D``).
    drift: float
    #: ``F(c)``, its slope, minus its second derivative and the weights.
    F: Callable[[float], tuple[float, float, float, Array]]
    #: Each row's power of ``q``, and the log of what multiplies it.
    d: Array
    log_a: Array


def _highest(F: Callable, lean: float) -> float:
    """Where the concave ``F(c) + lean c`` is highest (Newton's method)."""
    c = 0.0
    for _ in range(300):
        _, g, info, _ = F(c)
        step = float(np.clip((g + lean) / info, -2, 2)) if info > 0 else 0.0
        c += step
        if abs(step) < 1e-13 * max(1.0, abs(c)):
            break
    return c


def limit_law(h: History) -> Limit | None:
    """The law at infinity of a Kijima model; ``None`` where ``c`` has no best
    value."""
    k = h.kept
    d = h.degree[k].astype(float)
    log_a = np.where(
        d > 0, h.log_before[k - np.maximum(h.degree[k], 1) + 1], 0.0
    )
    X = h.gap[k]
    some = X > 0
    pull = float(d[h.f].sum())
    reach = sum(
        g.N * d[g.rows][some[g.rows]].max(initial=0.0) for g in h.groups
    )
    least = sum(
        g.N * d[g.rows][some[g.rows]].min(initial=np.inf) for g in h.groups
    )
    if not least < pull < reach:
        return None

    def F(c: float) -> tuple[float, float, float, Array]:
        weight = np.zeros(d.size)
        value, slope, info = c * pull, pull, 0.0
        for rows, _, N in h.groups:
            own = d[rows]
            e = c * own
            w = X[rows] * np.exp(e - e.max())
            total = w.sum()
            w = w / total
            m = float(w @ own)
            weight[rows] = w
            value += N * float(np.log(N / total) - e.max() - 1.0)
            slope -= N * m
            info += N * float(w @ (own - m) ** 2)
        return value, slope, info, weight

    c = _highest(F, 0.0)
    value, g, _, w = F(c)
    # B is to be a ceiling of F: by concavity, no more than |g| near above it
    near = 1e-6 * (1.0 + abs(c))
    if not F(c - near)[1] > 0 > F(c + near)[1]:
        return None
    found, value = value, value + abs(g) * near
    log_x = np.where(some, h.log_x, 0.0)
    inner = np.where(d > 0, log_a, log_x - 1.0)
    drift = float(np.where(d > 0, log_a, log_x)[h.f].sum())
    for rows, _, N in h.groups:
        drift -= N * float(w[rows] @ inner[rows])
    return Limit(c, value, found, drift, F, d, log_a)


class _Bends(NamedTuple):
    """For ``ln q >= top`` and ``b`` within ``e`` of 1: bounds on each row's
    mean of ``ln(t / q**d)``, on that of its end, and on ``ln(1 + (v + x - a
    q**d) / (a q**d))``, all of which close in as ``q`` grows."""

    low: Array
    high: Array
    end_low: Array
    end_high: Array
    over: Array


def _bends(h: History, lim: Limit, top: float, e: float) -> _Bends:
    log_x = np.where(np.isneginf(h.log_x), 0.0, h.log_x)
    new = lim.d == 0
    with np.errstate(all="ignore"):
        end = _ends(h.log_x, h.ages([top]).log_v).top[0]
        over = np.where(new, 0.0, end - lim.d * top - lim.log_a)
    over = np.maximum(over, 0.0) + 1e-12 * (1 + lim.d * top)
    return _Bends(
        np.where(new, log_x - 1 / (1 - e), lim.log_a),
        np.where(new, log_x - 1 / (1 + e), lim.log_a + over),
        np.where(new, log_x, lim.log_a),
        np.where(new, log_x, lim.log_a + over),
        over,
    )


def tail_ceiling(h: History, lim: Limit, top: float) -> float:
    """What ``p(q)`` is nowhere above for ``ln q >= top``."""
    e = 0.5
    some = h.log_x > -np.inf
    t = _bends(h, lim, top, e)
    up, down = -float(t.end_low[h.f].sum()), float(t.end_high[h.f].sum())
    for rows, _, N in h.groups:
        up += N * float(t.high[rows][some[rows]].max())
        down -= N * float(t.low[rows][some[rows]].min())
    K = max(up, down, 0.0)
    flat = lim.F(0.0)[0]
    out = flat
    for sign in (1.0, -1.0):
        lean = K / top
        value, slope, _, _ = lim.F(sign * e * top)
        # (with room for rounding in both)
        size = 1.0 + abs(flat) + abs(value) + K * e + h.N
        room = 1e-10 * size
        if not (
            sign * slope + lean < -1e-10 * h.N * (1.0 + lim.d.max())
            and value + K * e < flat - room
        ):
            return np.inf
        c = _highest(lim.F, sign * lean)
        if sign * c > 0:
            out = max(out, lim.F(c)[0] + lean * abs(c))
    return out + 1e-10 * (1 + abs(out) + h.N)


def tail_way(h: History, lim: Limit, top: float) -> str | None:
    """``"up"`` or ``"down"`` where ``p`` is proven to rise, or to fall, all
    the way from ``ln q = top`` on; ``None`` where neither is."""
    d, f = lim.d, h.f
    if lim.c == 0 or lim.drift == 0:
        return None
    _, _, info, w = lim.F(lim.c)
    some = h.log_x > -np.inf
    # how far from c the best (b - 1) ln q can be: a slope of 1 in b, and what
    # b - 1 does to the rows' integrals, each move it by 1 / ln q
    log_t = np.where(d > 0, lim.log_a, np.where(some, h.log_x - 1.0, 0.0))
    moved = 0.0
    for rows, _, N in h.groups:
        own, far = d[rows], np.abs(log_t[rows]) + 1.0
        moved += N * float(w[rows] @ (np.abs(own - w[rows] @ own) * far))
    half = 1.5 * (abs(lim.drift) + abs(lim.c) * moved) / (info * top) + 1e-9
    c1, c2 = lim.c - half, lim.c + half
    e = max(abs(c1), abs(c2)) / top
    if c1 * c2 <= 0 or e > 0.5:
        return None
    t, X = _bends(h, lim, top, e), h.gap[h.kept]
    # how far e takes a row's integral from the gap, times q's power
    off = e * np.maximum(np.abs(t.low), np.abs(t.high))

    def total(c: float, reach: float, least: Array, most: Array) -> tuple:
        """The groups' means, each times its failures, added up."""
        low_sum = high_sum = 0.0
        for rows, _, N in h.groups:
            x = c * d[rows]
            mass = X[rows] * np.exp(x - x.max())
            by = np.exp(off[rows] + reach * d[rows])
            low, high = (mass / by)[None], (mass * by)[None]
            under, over = least[rows][None], most[rows][None]
            about = np.sum(low * 0.5 * (under + over), axis=1) / low.sum()
            a = _averages(low, high, under, over, about)
            low_sum += N * float(a[0][0])
            high_sum += N * float(a[1][0])
        return low_sum, high_sum

    least, most = total(lim.c, half, t.low, t.high)
    D1 = float(t.end_low[f].sum()) - most
    D2 = float(t.end_high[f].sum()) - least
    if D1 * D2 <= 0:
        return None
    # (room for rounding, in what the signs below are read from)
    far = max(float(np.abs(x).max()) for x in (t.low, t.high, d))
    room = 1e-10 * h.N * (1.0 + far)
    if min(abs(D1), abs(D2)) < room:
        return None
    failures = float(d[f].sum())
    H1 = failures - total(c1, 0.0, d, d)[1]
    H2 = failures - total(c2, 0.0, d, d)[0]
    # the slope in b is above 0 at c1 and below 0 at c2, from top on
    # (and so for every larger q, as H1 is above 0 and H2 below)
    H1, H2 = H1 - room, H2 + room
    if not (H1 > 0 > H2 and top * H1 + D1 > room > -room > top * H2 + D2):
        return None
    # what of the slope in q is not the slope in b's falls faster than 1/ln q
    rest = h.N * float((d * np.expm1(t.over)).max())
    if not min(abs(D1), abs(D2)) / top > 2 * rest:
        return None
    return "up" if lim.c * D1 < 0 else "down"


# -- what the data say by themselves ------------------------------------------


def one_age_at(h: History, highest: float) -> Fraction | None:
    """The ``q``, from 0 to ``highest``, at which every failure of a group is
    at one age and no row of the group ends at a higher one, in exact
    arithmetic (of the gaps as the decimals that the ages were written as);
    ``None`` where there is none. Ages that differ by less than the rounding of
    those given are the same one.

    An item's first gap starts at age 0, so that age is every first failure's.
    A second failure is at ``q x1 + x2``, which leaves one ``q``; with no
    second failure the ages are lowest at ``q = 0``."""
    fails, place, group = h.fails, h.position, h.group.tolist()
    first = np.flatnonzero(fails & (place == 0)).tolist()
    ages: dict = {}
    gaps = [exactly(v) for v in h.exact]
    longest = max(
        sum(gaps[r - int(place[r]) : r + 1]) for r in range(len(gaps))
    )
    close = Fraction(ROUNDING) * longest
    for r in first:
        if abs(ages.setdefault(group[r], gaps[r]) - gaps[r]) > close:
            return None
    q = Fraction(0)
    second = np.flatnonzero(fails & (place == 1))
    if second.size:
        r = int(second[0])
        q = (ages[group[r]] - gaps[r]) / gaps[r - 1]
        if abs(q) * gaps[r - 1] <= close:
            q = Fraction(0)
    # (a repair that makes an item older takes the rounding with it)
    close *= 1 + abs(q)
    if q < 0 or q > highest:
        return None
    v = Fraction(0)
    for r in range(len(gaps)):
        k = int(h.degree[r])
        if k == 0:
            v = Fraction(0)
        elif h.memory == 1:
            v = q * sum(gaps[r - int(place[r]) : r], Fraction(0))
        elif h.full:
            v = q * (v + gaps[r - 1])
        else:
            start = r - int(place[r])
            v = q**k * sum(gaps[start : r - k + 1], Fraction(0))
            v += sum((q**j * gaps[r - j] for j in range(1, k)), Fraction(0))
        if group[r] not in ages:
            continue
        over = v + gaps[r] - ages[group[r]]
        if over > close or (fails[r] and over < -close):
            return None
    return q
