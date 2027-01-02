r"""Proof that a fitted growth curve is the most likely there is, whatever
the number of peaks: a ceiling over every shape at once.

The models here have a scale and one shape. With the scale at its best the
log-likelihood of ``N`` events is, but for a constant,

.. math::
    P(s) = \sum_i \log g_s(x_i) + \sum_k n_k \log \int_{I_k} g_s
           - N \log \sum_j \int_{W_j} g_s,

the ``x_i`` the events with a time, the ``n_k`` those counted in an interval
``I_k``, the ``W_j`` all that was watched and ``g_s`` the rate at the shape
``s``, to any scale. With ``s`` chosen as below, ``g_s(t)`` is log-convex in
``s`` at every ``t``. So is any integral of it over ``t`` (a sum of
log-convex functions is one). Hence

.. math::
    P(s) = C(s) - D(s), \qquad C, D \text{ convex}.

**A cell.** On an interval of shapes ``C`` lies below its chord and ``D``
above its tangent at the middle. So ``P`` lies below a straight line, whose
higher end is a ceiling for the whole interval. It is above ``P`` by a term
in the square of the interval's length, so intervals that are halved where
their ceiling is too high are soon done. Nothing is asked of ``P`` itself: it
may have any number of peaks.

**The shapes.** For ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``,
``CrowAMSAA``, ``Duane`` and ``CoxLewis`` ``g_s(t) = h(t) exp(s z(t))``, ``s``
at or above 0, with

================  ===========  ==============  =======================
Model             ``z``        ``h(t) dt``     ``s``
================  ===========  ==============  =======================
Goel-Okumoto      ``-t``       ``dt``          ``b``
Yamada            ``-t``       ``t dt``        ``b``
Rayleigh          ``-t**2/2``  ``t dt``        ``1 / c**2``
Crow, Duane       ``log t``    ``dt / t``      ``beta`` (``alpha``)
Cox-Lewis         ``-t, t``    ``dt``          ``-beta``, or ``beta``
================  ===========  ==============  =======================

(a Cox-Lewis has two half-lines of shapes). For ``MusaOkumoto`` ``g`` is ``1 /
(1 + s t)`` for ``s = lambda0 theta`` from 0 to one over the last time, and
``1 / (s + t)`` for ``s = 1 / (lambda0 theta)`` from 0 to the last time: both
are log-convex.

**The near end**, ``s = 0``, is a rate that no parameters have (a constant
one, one that rises in proportion to time, or ``c / t``), or for Cox-Lewis
the constant one, that some do. ``P`` is continuous there, so the first cell
is closed. Only where a ``c / t`` is watched from time 0 is it not, and there

- the power law's ``beta`` from 0 to some ``s``: with ``beta`` times each
  integral in place of it, the integrals from 0 are ``r**beta``, and ``m log
  beta`` is left for the ``m`` events that are not counted from 0. Every part
  is monotone in ``beta`` or linear, and its greatest value is taken alone;
- Musa-Okumoto's ``s = 1 / (lambda0 theta)`` from 0 to some ``s``: likewise,
  or by the sign of the slope of ``P``, below.

**The far end**, ``s`` from some ``S`` on. The slope of ``log`` of an integral
is the mean of ``z`` under ``g_s``, which only rises with ``s``, and is at
most the greatest ``z`` there. So

.. math::
    P'(s) \le \sum_i z(x_i) + \sum_k n_k \max_{I_k} z - N\, M(S),
    \qquad s \ge S,

``M`` the mean of ``z`` over all that was watched. Where the right side is not
above 0, ``P`` is nowhere higher than at ``S``. It comes to that unless every
event was counted in an interval that begins (or ends, where ``z`` rises) at
the very first (last) time any system was watched. Then with ``J`` systems
watched from there, ``P(s) <= -N log(J q(S))``, ``q(S)`` the share of the
curve's rise after that time that comes within the shortest of their watches:
it grows with ``s``, and the ceiling falls to the limit in which the curve
does it all at once.

**That there is a best curve** follows where the ceilings of the first cell
and of the far end are below the fit: ``P`` is continuous on the closed
interval between them, and has its greatest value there.

**Rounding.** Each ceiling is raised by ``_ROUNDING`` last places of the sum
of the sizes of all the terms in it.

**Least squares.** The squared distance of ``a F_s`` to the mean cumulative
function ``y``, ``a`` at its best, is ``sum(y**2) - exp(2 Q)`` with ``Q(s) =
log sum(y F_s) - log(sum(F_s**2)) / 2``. ``F_s`` is ``g_s`` integrated from 0,
log-convex in ``s``, and so are the two sums. ``Q`` is again convex less
convex, and the same cells prove a least-squares fit.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

#: The last places of the sum of its terms' sizes that a ceiling is raised by.
_ROUNDING = 32.0 * float(np.finfo(float).eps)
#: The most cells looked at.
_CELLS = 1500
#: How far out the far end is looked for (powers of 2 of the shape, in units
#: of one over the last time).
_FAR = 60


class Value(NamedTuple):
    """A convex function at some shapes, its slope there, and the sum of the
    sizes of the terms that it was added up from."""

    at: NDArray
    slope: NDArray
    size: NDArray


def gap_of(top: float, value: float, size: float) -> float | None:
    """How far above ``value``, a fit's log-likelihood, that of any model can
    be, for a ceiling ``top`` over them all and terms of the ``size``. The fit
    is one of them: a ceiling below it is not of the same likelihood, and
    proves nothing (``None``)."""
    if not top > value - PROVEN_WITHIN:
        return None
    return not_below_rounding(max(top - value, 0.0), size)


class Watch(NamedTuple):
    """What the likelihood needs of the data, in units of ``last``."""

    #: The events with a time.
    x: NDArray
    #: The intervals with events counted in them, and how many.
    low: NDArray
    high: NDArray
    counts: NDArray
    #: The stretches watched, the same ones together, and how many of each.
    start: NDArray
    end: NDArray
    times: NDArray
    #: The least power of 2 that no time is after.
    last: float

    @property
    def n(self) -> float:
        """The number of events."""
        return float(self.x.size + self.counts.sum())


def watch_of(s: dict) -> Watch | None:
    """The :class:`Watch` of the data split ``s``
    (``split_for_nhpp_likelihood``), its times on the model's own clock;
    ``None`` where an item is in the data because it failed (right
    truncation), and where there is no event."""
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return None

    def joined(*keys: str) -> NDArray:
        return np.concatenate([np.asarray(s[k], dtype=float) for k in keys])

    low, high = joined("x_left_prev", "x_i_l"), joined("x_left", "x_i_r")
    count = joined("n_left", "n_i")
    x = joined("x_o")
    begins = np.concatenate([low, joined("x_o_prev", "x_right_prev")])
    ends = np.concatenate([high, x, joined("x_right")])
    seen = count > 0
    if not x.size and not seen.any():
        return None
    # Where one stretch ends as another begins, the two go on as one: what is
    # left are the starts and the ends of the time watched, which are paired
    # in order (how they are paired does not change the sum over them).
    times, at = np.unique(np.concatenate([begins, ends]), return_inverse=True)
    net = np.bincount(at[: begins.size], minlength=times.size)
    net = net - np.bincount(at[begins.size :], minlength=times.size)
    if not np.any(net):
        return None
    start = np.repeat(times, np.maximum(net, 0))
    end = np.repeat(times, np.maximum(-net, 0))
    pairs, many = np.unique(
        np.column_stack([start, end]), axis=0, return_counts=True
    )
    # (a power of 2, by which times are divided without rounding: a watch
    # that starts late is short beside them)
    last = 2.0 ** np.ceil(np.log2(float(end.max())))
    return Watch(
        x / last,
        low[seen] / last,
        high[seen] / last,
        count[seen],
        pairs[:, 0] / last,
        pairs[:, 1] / last,
        many.astype(float),
        last,
    )


# ---------------------------------------------------------------------------
# The rates h(t) exp(s z(t))
# ---------------------------------------------------------------------------
def _on(clock: str, t: NDArray) -> NDArray:
    """``z`` at the times ``t``."""
    if clock == "log":
        with np.errstate(divide="ignore"):
            return np.log(t)
    if clock == "square":
        return -0.5 * t * t
    return t if clock == "rising" else -t


def _between(clock: str, low: NDArray, high: NDArray) -> NDArray:
    """How far ``z`` goes from the time ``low`` to ``high``."""
    if clock == "log":
        with np.errstate(divide="ignore"):
            return np.log1p((high - low) / low)
    if clock == "square":
        return 0.5 * (high - low) * (high + low)
    return high - low


def _moments(v: NDArray, most: int) -> list[NDArray]:
    """``integral of y**p exp(-v y)`` over ``y`` from 0 to 1, for ``p`` from
    0 to ``most`` (2 or less), ``v`` at or above 0."""
    near = v < 1.0
    small, large = np.where(near, v, 0.0), np.where(near, 1.0, v)
    fall = np.exp(-large)
    closed = [
        -np.expm1(-large) / large,
        (1.0 - (1.0 + large) * fall) / large**2,
        (2.0 - (2.0 + 2.0 * large + large**2) * fall) / large**3,
    ]
    out = []
    for p in range(most + 1):
        series, term = np.zeros(v.shape), np.ones(v.shape)
        for j in range(20):
            series = series + term / (j + p + 1)
            term = term * -small / (j + 1)
        out.append(np.where(near, series, closed[p]))
    return out


def tilted(
    s: NDArray, top: NDArray, width: NDArray, weighted: bool
) -> tuple[NDArray, NDArray]:
    """The log of ``integral of h exp(s z)`` over a stretch of ``z`` of the
    length ``width`` (it may be infinite) up to ``top``, for each ``s`` (rows)
    and stretch (columns), and its slope in ``s``, the mean of ``z``. ``h`` is
    1, or ``-z`` (``weighted``)."""
    s = s[:, None]
    far = np.isinf(width)
    span = np.where(far, 1.0, width)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(far, 1.0, s * span)
        parts = _moments(v, 2 if weighted else 1)
        if far.any():
            # (from 0 to infinity: p! / s**(p + 1))
            parts = [
                np.where(far, whole / s ** (p + 1), part)
                for p, (whole, part) in enumerate(zip((1.0, 1.0, 2.0), parts))
            ]
        # The integrals of y**p exp(-s y), y the distance below ``top``
        cut = [part * span ** (p + 1) for p, part in enumerate(parts)]
        if not weighted:
            mean = np.where(cut[0] > 0, cut[1] / cut[0], 0.0)
            return s * top + np.log(cut[0]), top - mean
        low = -top
        whole = low * cut[0] + cut[1]
        second = low * low * cut[0] + 2.0 * low * cut[1] + cut[2]
        return s * top + np.log(whole), -second / whole


class Tilted:
    """The shapes ``s >= 0`` of a rate ``h(t) exp(s z(t))``: ``C`` and ``D``
    (the module's docstring), and the ceilings of the two ends."""

    def __init__(self, watch: Watch, clock: str, weighted: bool) -> None:
        def on(t: NDArray) -> NDArray:
            return _on(clock, t)

        self.weighted, self.n, self.clock = weighted, watch.n, clock
        #: Whether the curve bends down (it levels off as ``s`` grows)
        self.falls = clock in ("falling", "square")
        self.x = on(watch.x)
        self.sum_x = float(np.sum(self.x))
        self.size_x = float(np.sum(np.abs(self.x)))
        self.exact = watch.x.size
        self.count, self.times = watch.counts, watch.times
        ends = on(watch.low), on(watch.high)
        self.top = np.maximum(*ends)
        self.width = _between(clock, watch.low, watch.high)
        ends = on(watch.start), on(watch.end)
        self.all_top = np.maximum(*ends)
        self.all_width = _between(clock, watch.start, watch.end)
        #: Whether ``s = 0`` has no value (``c / t`` watched from time 0)
        self.open = bool(np.any(np.isinf(self.all_width)))
        #: The unit of ``s``: one over how far ``z`` goes
        reach = np.where(np.isinf(self.all_width), 1.0, self.all_width)
        self.unit = 1.0 / float(max(reach.max(), 1e-300))
        #: The greatest size of ``z``, and so of the means of it
        most = np.concatenate([self.all_top, self.all_top - reach])
        self.most = float(np.max(np.abs(most)))

    def values(self, s: NDArray) -> tuple[Value, Value]:
        """``C`` and ``D`` at the shapes ``s``."""
        c, slope = s * self.sum_x, np.full(s.shape, self.sum_x)
        size = s * self.size_x
        if self.count.size:
            logs, means = tilted(s, self.top, self.width, self.weighted)
            c = c + logs @ self.count
            slope = slope + means @ self.count
            size = size + (np.abs(logs) + 1.0) @ self.count
        logs, means = tilted(s, self.all_top, self.all_width, self.weighted)
        most = np.max(logs, axis=1)
        parts = np.exp(logs - most[:, None]) * self.times
        whole = np.sum(parts, axis=1)
        d = self.n * (most + np.log(whole))
        return Value(c, slope, size), Value(
            d,
            self.n * np.sum(parts * means, axis=1) / whole,
            np.abs(d) + self.n * (1.0 + s * np.max(np.abs(self.all_top))),
        )

    def beyond(self, s: float) -> float:
        """A ceiling of ``P`` for every shape from ``s`` on (``inf`` for
        none)."""
        C, D = self.values(np.array([s]))
        steepest = self.sum_x + float(self.count @ self.top)
        close = _ROUNDING * (abs(steepest) + self.size_x + abs(D.slope[0]))
        if steepest - float(D.slope[0]) < -close:
            return float(C.at[0] - D.at[0])
        first = self.all_top.max()
        if self.exact or np.any(self.top < first):
            return np.inf
        # Every event was counted in an interval at that end
        there = self.all_top == first
        shortest = np.min(self.all_width[there])
        logs, _ = tilted(
            np.array([s]),
            np.array([first, first]),
            np.array([shortest, np.inf]),
            self.weighted,
        )
        share = float(logs[0, 0] - logs[0, 1])
        return -self.n * (float(np.log(self.times[there].sum())) + share)

    def before(self, s: float) -> float:
        """A ceiling of ``P`` for every shape from 0 to ``s``, for the ``log``
        clock where some system was watched from time 0."""
        from_0 = np.isinf(self.width)
        left = self.count[~from_0]
        linear = self.sum_x + float(self.count[from_0] @ self.top[from_0])
        value = max(0.0, s * linear)
        value += (self.exact + float(left.sum())) * float(np.log(s))
        if left.size:
            # (convex: at one end or the other)
            ends, _ = tilted(
                np.array([0.0, s]),
                self.top[~from_0],
                self.width[~from_0],
                self.weighted,
            )
            value += float(np.max(ends @ left))
        begun = np.isinf(self.all_width)
        least = np.exp(np.minimum(0.0, s * self.all_top[begun]))
        return value - self.n * float(np.log(least @ self.times[begun]))


# ---------------------------------------------------------------------------
# Musa-Okumoto: 1 / (1 + s t) and 1 / (s + t)
# ---------------------------------------------------------------------------
def late_mean(z: NDArray) -> NDArray:
    """``integral of y / (1 + z y)**2`` over ``y`` from 0 to 1."""
    near = z < 0.1
    small, large = np.where(near, z, 0.0), np.where(near, 1.0, z)
    series, term = np.zeros(z.shape), np.ones(z.shape)
    for j in range(18):
        series = series + term * (j + 1) / (j + 2)
        term = term * -small
    closed = (np.log1p(large) - large / (1.0 + large)) / large**2
    return np.where(near, series, closed)


class Bent:
    """The shapes ``s >= 0`` of the rate ``1 / (1 + s t)``."""

    open, unit, falls, most = False, 1.0, True, 1.0

    def __init__(self, watch: Watch) -> None:
        self.watch, self.n = watch, watch.n

    @staticmethod
    def _logs(
        s: NDArray, low: NDArray, high: NDArray
    ) -> tuple[NDArray, NDArray]:
        """The log of the rate's integral over each stretch, and its
        slope."""
        s, width = s[:, None], high - low
        at = 1.0 + s * low
        z = s * width / at
        near = np.where(z > 0, z, 1.0)
        rise = np.where(z > 0, np.log1p(near) / near, 1.0) * width / at
        fall = low * width / (at * (1.0 + s * high))
        fall = fall + (width / at) ** 2 * late_mean(z)
        return np.log(rise), -fall / rise

    def _events(self, s: NDArray) -> tuple[NDArray, NDArray]:
        sx = s[:, None] * self.watch.x
        return -np.log1p(sx), -self.watch.x / (1.0 + sx)

    def values(self, s: NDArray) -> tuple[Value, Value]:
        """``C`` and ``D`` at the shapes ``s``."""
        w = self.watch
        logs, slopes = self._events(s)
        c, slope = np.sum(logs, axis=1), np.sum(slopes, axis=1)
        size = np.sum(np.abs(logs), axis=1)
        if w.counts.size:
            logs, slopes = self._logs(s, w.low, w.high)
            c = c + logs @ w.counts
            slope = slope + slopes @ w.counts
            size = size + (np.abs(logs) + 1.0) @ w.counts
        logs, slopes = self._logs(s, w.start, w.end)
        most = np.max(logs, axis=1)
        parts = np.exp(logs - most[:, None]) * w.times
        whole = np.sum(parts, axis=1)
        d = self.n * (most + np.log(whole))
        return Value(c, slope, size), Value(
            d,
            self.n * np.sum(parts * slopes, axis=1) / whole,
            np.abs(d) + self.n,
        )

    def falls_from_a_tie(self) -> float:
        """A shape up to which ``P`` is proven to fall from 0 on, where its
        slope there is 0 or just below, as it is where the events' mean time is
        just that of a constant rate (0 for none).

        That the slope is not above 0 is worked out in fractions. Then ``P``
        falls as far as its second derivative is below 0. That of the log of an
        integral of ``g = 1 / (1 + s t)`` is ``2 E(t**2 g**2) - E(t g)**2``,
        ``E`` the mean with the weights ``g``. From 0 to ``h``, ``g`` is from
        ``1 / (1 + h)`` to 1 at every time, so the means are within factors of
        ``1 + h`` of those of a constant rate."""
        w = self.watch
        if w.x.size + w.low.size + w.start.size > 2000:
            return 0.0

        def exact(times: NDArray) -> list[Fraction]:
            return [Fraction(float(t)) for t in times]

        seen = sum(exact(w.x), Fraction(0))
        for a, b, n in zip(exact(w.low), exact(w.high), exact(w.counts)):
            seen += n * (a + b) / 2
        length = area = Fraction(0)
        for a, b, n in zip(exact(w.start), exact(w.end), exact(w.times)):
            length += n * (b - a)
            area += n * (b * b - a * a) / 2
        if seen * length < Fraction(self.n) * area:
            return 0.0

        def moments(a: NDArray, b: NDArray) -> tuple[NDArray, NDArray]:
            return (a + b) / 2.0, (a * a + a * b + b * b) / 3.0

        one, two = moments(w.low, w.high)
        span = (w.end - w.start) * w.times
        whole = [part @ span / span.sum() for part in moments(w.start, w.end)]
        for h in 2.0 ** -np.arange(3.0, 15.0):
            more = 1.0 + h
            rise = float(w.x @ w.x)
            rise += float((2.0 * two * more - (one / more**2) ** 2) @ w.counts)
            fall = 2.0 * whole[1] / more**3 - (whole[0] * more) ** 2
            if rise < self.n * float(fall) * (1.0 - 1e-12):
                return float(h)
        return 0.0


class Steep(Bent):
    """The shapes ``s >= 0`` of the rate ``1 / (s + t)``."""

    def __init__(self, watch: Watch) -> None:
        super().__init__(watch)
        self.open = bool(np.any(watch.start == 0))
        with np.errstate(divide="ignore"):
            self.most = float(1.0 / watch.start.min())

    @staticmethod
    def _logs(
        s: NDArray, low: NDArray, high: NDArray
    ) -> tuple[NDArray, NDArray]:
        s = s[:, None]
        rise = np.log1p((high - low) / (s + low))
        return np.log(rise), -(high - low) / ((s + low) * (s + high)) / rise

    def _events(self, s: NDArray) -> tuple[NDArray, NDArray]:
        far = s[:, None] + self.watch.x
        return -np.log(far), -1.0 / far

    def before(self, s: float) -> float:
        """A ceiling of ``P`` for every shape from 0 to ``s``, where some
        system was watched from time 0."""
        w = self.watch
        from_0, begun = w.low == 0, w.start == 0
        many, left = float(w.counts[from_0].sum()), w.counts[~from_0]
        J, shortest = float(w.times[begun].sum()), float(w.end[begun].min())
        least = float(np.log1p(shortest / s))
        # 1. By the slope of P in s: that of -D is at least ``up``, and those
        # of the events at least minus ``down``, times s in both
        rest = float(np.log(w.end[~begun] / w.start[~begun]) @ w.times[~begun])
        up = self.n * shortest / (s + shortest)
        up /= float(np.log1p(1.0 / s)) + rest / J
        down = s * float(np.sum(1.0 / w.x))
        if left.size:
            low, high = w.low[~from_0], w.high[~from_0]
            down += s * float((1.0 / low) @ left)
        if many:
            down += many / float(np.log1p(w.high[from_0].min() / s))
        if up > down * (1.0 + 1e-12):
            C, D = self.values(np.array([s]))
            return float(C.at[0] - D.at[0])
        # 2. Each part at its greatest
        value = -float(np.sum(np.log(w.x)))
        if left.size:
            value += float(np.log(np.log(high / low)) @ left)
        value += many * float(np.log(np.log1p(1.0 / s) / least))
        value -= (self.n - many) * float(np.log(least))
        return value - self.n * float(np.log(J))


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------
class Closeness:
    """``Q`` of the squared error, over the shapes of ``chart`` (one of the
    classes above): the log of the regression of ``y`` on the curve, whose
    square is what the curve takes off ``sum(y**2)``."""

    def __init__(self, chart: Any, t: NDArray, y: NDArray) -> None:
        self.chart, self.t, self.y = chart, t, y
        self.unit, self.n, self.most = chart.unit, 1.0, chart.most
        self.level = isinstance(chart, Tilted) and chart.clock == "log"
        #: (the power law's curve is ``t**s``, 1 everywhere at ``s = 0``)
        self.open = chart.open and not self.level

    def _curves(self, s: NDArray) -> tuple[NDArray, NDArray]:
        """The log of the curve at each time, and its slope in ``s``."""
        chart, t = self.chart, self.t
        if self.level:
            logs = np.log(t)
            return s[:, None] * logs, np.broadcast_to(logs, (s.size, t.size))
        if isinstance(chart, Tilted):
            z = _on(chart.clock, t)
            return tilted(
                s,
                np.maximum(z, 0.0),
                _between(chart.clock, np.zeros(t.size), t),
                chart.weighted,
            )
        return chart._logs(s, np.zeros(t.size), t)

    def values(self, s: NDArray) -> tuple[Value, Value]:
        """``C`` and ``D`` at the shapes ``s``."""
        logs, slopes = self._curves(s)
        out = []
        for weight, power in ((self.y, 1.0), (np.ones(self.t.size), 2.0)):
            most = np.max(logs, axis=1)
            parts = np.exp(power * (logs - most[:, None])) * weight
            whole = np.sum(parts, axis=1)
            at = most + np.log(whole) / power
            out.append(
                Value(
                    at,
                    np.sum(parts * slopes, axis=1) / whole,
                    1.0 + np.abs(at) + s,
                )
            )
        return out[0], out[1]

    def _shares(self, s: float) -> NDArray:
        """The curve over what it rises to: in all where it bends down, by
        the last time where it bends up."""
        shape = np.array([s])
        logs, _ = self._curves(shape)
        if isinstance(self.chart, Tilted) and self.chart.falls:
            whole, _ = tilted(
                shape, np.zeros(1), np.array([np.inf]), self.chart.weighted
            )
        else:
            whole = np.max(logs, axis=1, keepdims=True)
        return np.exp(logs[0] - whole[0])

    def beyond(self, s: float) -> float:
        """A ceiling of ``Q`` for every shape from ``s`` on."""
        share = self._shares(s)
        if self.chart.falls:
            return self._levelling(share)
        # The shares before the last time fall to 0
        last = float(np.sum(self.t == self.t.max()))
        return float(np.log(self.y @ share)) - 0.5 * float(np.log(last))

    def before(self, s: float) -> float:
        """A ceiling of ``Q`` for every shape from 0 to ``s``, of ``1 / (s +
        t)``."""
        return self._levelling(self._shares(s))

    def _levelling(self, share: NDArray) -> float:
        """The ceiling where the shares rise from ``share`` to 1."""
        return float(np.log(self.y.sum()) - 0.5 * np.log(share @ share))


# ---------------------------------------------------------------------------
# The cover
# ---------------------------------------------------------------------------
class Chart(NamedTuple):
    """A half-line, or a stretch, of shapes."""

    of: Any
    #: The last shape (``inf`` for a half-line).
    upto: float
    #: Whether the shape 0 is of no curve of the model (a limit).
    limit: bool


class Cover(NamedTuple):
    """What :func:`cover` found."""

    #: The greatest ceiling of all.
    top: float
    #: The greatest at the ends that no parameters are at.
    ends: float
    #: A chart and a shape with a higher value than was asked about.
    better: tuple[int, float] | None


def cover(
    charts: list[Chart],
    value: float,
    margin: float,
    near: tuple[int, float] | None = None,
) -> Cover | None:
    """A ceiling of ``P`` over every shape of ``charts``, not above ``value +
    margin``, nor above ``value`` at the ends that are no curve of the model;
    or a shape where ``P`` is more than ``value + margin``; or ``None``,
    where neither was found. ``near`` is the chart and the shape that has
    ``value``, about: the first cells are placed around it."""
    top = ends = -np.inf
    for k, chart in enumerate(charts):
        at = near[1] if near is not None and near[0] == k else None
        found = _cover_one(chart, value, margin, at)
        if found is None:
            return None
        if found.better is not None:
            return found._replace(better=(k, found.better[1]))
        top, ends = max(top, found.top), max(ends, found.ends)
    return Cover(top, ends, None)


def _around(of: Any, s: float, margin: float) -> NDArray:
    """Ends of cells around a peak at ``s``, about as long as each can be: at
    the peak a ceiling is above ``P`` by ``K h**2 / 2``, ``h`` half the
    cell's length and ``K`` the curvatures of ``C`` and ``D`` together, and
    ``P`` falls by half the difference of the two times the square of the
    distance. (They only say where the cells are first.)"""
    step = max(1e-4 * s, 1e-7 * of.unit)
    C, D = of.values(np.array([max(s - step, 0.0), s + step]))
    c, d = np.diff(C.slope)[0], np.diff(D.slope)[0]
    if not (d > c >= 0):
        return np.zeros(0)
    width = s + step - max(s - step, 0.0)
    first = 1.2 * float(np.sqrt(margin * width / (c + d)))
    grow = 1.0 + 1.4 / (1.0 + float(np.sqrt((c + d) / (d - c))))
    count = np.log(max(s, of.unit) / first) / np.log(grow)
    if not 0 < count < 200:
        return np.zeros(0)
    out = first * grow ** np.arange(int(count) + 1)
    return np.concatenate([s - out[::-1], s + out])


def _cover_one(
    chart: Chart,
    value: float,
    margin: float,
    near: float | None = None,
    start: float = 0.0,
) -> Cover | None:
    """:func:`cover` of one chart, from the shape ``start`` on."""
    of, unit = chart.of, chart.of.unit
    first, last = start, chart.upto
    top = ends = -np.inf
    if of.open:
        first = unit if last == np.inf else last
        for _ in range(12):
            ends = of.before(first)
            if ends < value - _slack(value):
                break
            first = first**2 if first < 0.5 else 0.25 * first
            if first < 1e-300:
                return None
        else:
            return None
    if last == np.inf:
        for k in range(_FAR):
            last = max(first, unit) * 2.0**k
            far = of.beyond(last)
            if far < value - _slack(value):
                break
        else:
            return None
        ends = max(ends, far)
    top = ends
    # From the near end in steps that double
    edges = [first]
    step = max(first, 0.5 * min(unit, last))
    while edges[-1] + step < last:
        edges.append(edges[-1] + step)
        step = edges[-1]
    edges.append(last)
    if near is not None:
        around = _around(of, near, margin)
        if around.size:
            lo, hi = around[[0, -1]]
            edges = [e for e in edges if not lo < e < hi or e in (first, last)]
            inside = (around > first) & (around < last)
            edges = sorted({*edges, *around[inside].tolist()})
    a, b = np.array(edges[:-1]), np.array(edges[1:])
    ends_at = of.values(np.array(edges))[0]
    ca, cb = ends_at.at[:-1], ends_at.at[1:]
    size_a, size_b = ends_at.size[:-1], ends_at.size[1:]
    seen = 0
    while a.size:
        seen += a.size
        if seen > _CELLS:
            return None
        mid = 0.5 * (a + b)
        C, D = of.values(mid)
        here = C.at - D.at
        best = int(np.argmax(here))
        if here[best] > value + margin:
            return Cover(top, ends, (0, float(mid[best])))
        half = 0.5 * (b - a)
        ceiling = np.maximum(ca + D.slope * half, cb - D.slope * half) - D.at
        size = np.maximum(size_a, size_b) + D.size + np.abs(D.slope) * half
        ceiling = ceiling + _ROUNDING * size
        # The near end is a limit: nothing there may be as high as the fit
        most = np.full(a.size, value + margin)
        at_end = (a == 0) & chart.limit
        most[at_end] = value - _slack(value)
        done = ceiling <= most
        if done.any():
            top = max(top, float(ceiling[done].max()))
            if (done & at_end).any():
                ends = max(ends, float(ceiling[done & at_end].max()))
        left = ~done
        if np.any(left & (mid <= a)):
            return None
        a, mid, b = a[left], mid[left], b[left]
        ca, cm, cb = ca[left], C.at[left], cb[left]
        size_a, size_m, size_b = size_a[left], C.size[left], size_b[left]
        a, b = np.append(a, mid), np.append(mid, b)
        ca, cb = np.append(ca, cm), np.append(cm, cb)
        size_a, size_b = np.append(size_a, size_m), np.append(size_m, size_b)
    return Cover(top, ends, None)


def _slack(value: float) -> float:
    """What a limit has to be below ``value`` by, to be told from it."""
    return _ROUNDING * (1.0 + abs(value))


def below_the_near_ends(charts: list[Chart]) -> bool:
    """Whether ``P`` is proven to be below its greatest value at the shape 0
    of a chart, where that is a limit, at every shape of every chart: the
    limit is then more likely than any curve."""
    values = [
        float(np.subtract(*(v.at[0] for v in chart.of.values(np.zeros(1)))))
        for chart in charts
        if chart.limit and not chart.of.open
    ]
    if not values or not np.isfinite(max(values)):
        return False
    value = max(values)
    for chart in charts:
        start = 0.0
        if chart.limit and not chart.of.open:
            start = _falling(chart)
        found = _cover_one(chart, value, -2.0 * _slack(value), None, start)
        if found is None or found.better is not None:
            return False
    return True


def _falling(chart: Chart) -> float:
    """A shape up to which ``P`` is proven to fall from 0 on (0 for none):
    on a stretch from 0 the slope of ``C`` is at most that at its far end,
    and that of ``D`` at least that at 0."""
    of = chart.of
    steps = min(of.unit, chart.upto) * 2.0 ** -np.arange(0.0, 40.0, 2.0)
    slopes, D = of.values(steps)[0], of.values(np.zeros(1))[1]
    rounding = _ROUNDING * (slopes.size + D.size[0] + of.n) * of.most
    falls = np.flatnonzero(slopes.slope - D.slope[0] < -rounding)
    if falls.size:
        return float(steps[falls[0]])
    return of.falls_from_a_tie() if type(of) is Bent else 0.0
