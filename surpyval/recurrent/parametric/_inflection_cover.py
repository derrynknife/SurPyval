r"""Proof that an ``InflectionS`` fit is the best there is: a ceiling over
both of its shapes, ``b`` and ``psi``.

Times are in units of the last one. With ``a`` at its best the log-likelihood
is, as for the models with one shape (``_shape_cover``), a sum of the logs of
the rate ``g`` at the failures and of its integral over the intervals they were
counted in, less ``N`` times the log of its integral over all that was watched.
The shapes are covered by triangles, in two charts.

**The late chart**, ``psi >= 1``: ``b`` and ``m = log(psi)``, both at or above
0. With ``L(t) = log(exp(b t) + exp(m))``, which is convex in ``(b, m)``,

.. math::
    \log g(t) = b t - 2 L(t), \qquad
    \log \int_l^r g = b l + \log\frac{e^{b (r - l)} - 1}{b} - L(l) - L(r),

and the log of ``(exp(b w) - 1) / b``, an integral of ``exp(b y)``, is convex.

**The early chart**, all ``psi`` from -1 to 1 and some above. ``g`` is ``1 /
y**2`` for a ``y`` with ``y'' = \beta y``, ``\beta = b**2 / 4``. Scaled to 1 at
the first time ``s`` that any system was watched it is, with ``u = t - s``,

.. math::
    y = C(u) + \sigma S(u), \quad C = \cosh(\sqrt\beta u), \quad
    S = \sinh(\sqrt\beta u) / \sqrt\beta, \qquad
    \int_l^r g = \frac{S(r - l)}{y(l)\, y(r)} .

The chart is ``(\beta, \sigma)``, ``\sigma >= 0``. (``psi <= 1`` is a slope
``y'(0) >= 0``, so ``\sigma >= 0``; ``psi > -1`` is ``y(0) > 0``, or ``\sigma <
\sqrt\beta \coth(\sqrt\beta s)``.) At ``\beta = 0`` the rate is ``1 / (1 +
\sigma u)**2``, or constant: nothing is singular there. ``log y`` and ``log S``
are *concave* in ``(\beta, \sigma)`` together: on a line ``(\beta_0 + z
\beta_1, \sigma_0 + z \sigma_1)`` ``y(u)`` is an entire function of ``z``, of
order 1/2, and 0 only where some ``v`` with ``v'' = \beta v``, ``v'(0) = \sigma
v(0)`` and ``v(u) = 0`` has

.. math::
    \int |v'|^2 + \beta_0 \int |v|^2 + \sigma_0 |v(0)|^2
    + z \left(\beta_1 \int |v|^2 + \sigma_1 |v(0)|^2\right) = 0 .

The first three terms are real and above 0, so ``z`` is real. A function of
order below 1 with real zeros only is a product of ``1 - z / z_k``, whose log
is concave between them. (``S`` is the same with ``v(0) = 0``.)

**A cell.** So the log of ``g`` at a time, and of each integral, is a convex
function plus a concave one. On a triangle the first is below the plane through
its values at the corners and the second below its tangent plane at the middle:
an upper plane; the other way round there is a lower one. The log of the sum
over what was watched is at least that of the lower planes' exponentials, which
is convex, and so at least its own tangent plane. All together the
log-likelihood is below a plane, whose highest corner is the ceiling. It is
above it by a term in the square of the triangle's size.

**Beyond the charts.**

- *A steep curve*, ``b >= B``. ``g`` falls from its peak ``\mu`` at least as
  ``4 exp(-b |t - \mu|)`` does, and over a system's own watch of the length
  ``w`` its integral is at least that from the point ``\mu'`` of the watch
  nearest to ``\mu``. So a failure at ``x`` adds at most ``\log(4 b c / (1 -
  e^{-b w / 2})) - b |x - \mu'|``, with ``c = max(1, 1 / (4 (1 - exp(-b
  x))))``, which is for ``psi < 0``; and an interval at a distance ``d`` from
  ``\mu'`` a count times the lesser of 0 and the same without ``b`` and with
  ``d``. In ``\mu`` that is piecewise linear, so it is greatest at one of the
  bends, and it falls with ``b`` from ``B`` on if ``B`` is at least the
  number of failures over their least sum of distances.
- *A late one*, ``m >= b + M``. With ``e = exp(-M)`` the log-likelihood is at
  most that of the exponentially rising rate, plus ``2 N \log(1 + e)``. The
  rising rate is covered on its own (``_shape_cover``).
- *An early one*, ``\sigma`` from some value on, where a system was watched
  from ``s = 0``: every ``y`` is at least ``\sigma S``, so the ``N'`` failures
  that were not counted from 0 cost ``log(\sigma)`` each. The rest is greatest
  at one end of ``\beta``.

**That there is a best curve** follows where the ceilings of all that no curve
of the model reaches are below the fit: ``b = 0``, ``psi = -1`` and what is
beyond the charts.

**No best curve.** The likelihood can be highest at ``b = 0``, where the rate
is ``1 / (1 + \sigma u)**2`` and no curve of the model is. It is then shown to
fall in ``\beta`` near its highest place there, and to be lower everywhere
else. The slope of ``log y`` in ``\beta`` falls with ``\beta``, as ``log y`` is
concave, and with ``\sigma``: its slope in that has the sign of ``u - S C``,
which is not above 0. That of ``log S`` falls with ``\beta`` too. So on a
triangle the slope of each part has its bounds at two corners of the rectangle
around it, that starts at ``\beta = 0``.

Or it is highest for the exponentially rising rate, ``q = 1 / \psi = 0``. In
``q``, a failure adds ``-2 \log(1 + q e^{b x})`` and an integral ``-\log(1 + q
e^{b l}) - \log(1 + q e^{b r})``, whose slopes are the ``-e^{b t} / (1 + q e^{b
t})``: smaller in size as ``q`` grows and larger as ``b`` does. So on a
rectangle that starts at ``q = 0`` they have their bounds at two corners too.

**Least squares.** The curve is ``F(t) = S(t) / y(t)``, ``s = 0``, or in the
late chart ``(exp(b t) - 1) / b`` over ``exp(L(t))``. The log of ``sum(y_i
F_i)`` is below that of the upper planes' exponentials, which is convex, so
below the plane through its corners; that of ``sum(F_i**2)`` is above the lower
planes'. The same cells do.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

from ._shape_cover import (
    _ROUNDING,
    Chart,
    Tilted,
    Watch,
    _moments,
)
from ._shape_cover import cover as cover_line
from ._shape_cover import watch_of

#: The most triangles looked at, and the most numbers in a table of them.
_CELLS = 400_000
_TABLE = 400_000
#: How many places of the grid of each chart a least-squares search is run
#: from.
_CLIMBS = 4


# ---------------------------------------------------------------------------
# The functions that are convex or concave, with their slopes
# ---------------------------------------------------------------------------
class Late:
    """The chart ``(b, m)``, ``m = log(psi)``."""

    convex = True

    @staticmethod
    def knots(z: NDArray, t: NDArray) -> tuple[NDArray, NDArray]:
        """``L`` at the times ``t`` (columns), and its two slopes."""
        b, m = z[:, :1], z[:, 1:]
        gap = b * t - m
        share = 1.0 / (1.0 + np.exp(-gap))
        slopes = np.stack([t * share, 1.0 - share], axis=-1)
        return np.logaddexp(b * t, m), slopes

    @staticmethod
    def spans(z: NDArray, w: NDArray) -> tuple[NDArray, NDArray]:
        """The log of ``(exp(b w) - 1) / b``, and its slopes."""
        v = z[:, :1] * w
        # (from the far end: the integral of exp(-b y), y from 0 to w)
        zero, one = _moments(v, 1)
        slope = w - w * one / zero
        return (
            v + np.log(w * zero),
            np.stack([slope, np.zeros_like(slope)], axis=-1),
        )

    @staticmethod
    def line(z: NDArray, t: NDArray) -> NDArray:
        return z[:, :1] * t


def _swing(beta: NDArray, u: NDArray) -> tuple[NDArray, ...]:
    """``C``, ``S`` and the slope of ``S`` in ``beta``, each over
    ``exp(sqrt(beta) u)``, and the log of that."""
    k = np.sqrt(beta)[:, None]
    v = k * u
    fall = np.exp(-2.0 * v)
    C = 0.5 * (1.0 + fall)
    S = u * _moments(2.0 * v, 0)[0]
    # (u C - S) / (2 beta), by its series where that has no digits
    near = v < 0.5
    square = np.where(near, v, 0.0) ** 2
    series, term = np.zeros_like(v), np.ones_like(v)
    for j in range(1, 11):
        term = term / ((2 * j) * (2 * j + 1))
        series = series + j * term * square ** (j - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(
            near,
            u**3 * series * np.exp(-v),
            (u * C - S) / (2.0 * np.where(near, 1.0, k * k)),
        )
    return C, S, slope, v


class Early:
    """The chart ``(beta, sigma)``."""

    convex = False

    @staticmethod
    def knots(z: NDArray, u: NDArray) -> tuple[NDArray, NDArray]:
        """``log y`` at the times ``u`` since the first watch, and its two
        slopes."""
        C, S, by_beta, v = _swing(z[:, 0], u)
        sigma = z[:, 1:]
        y = C + sigma * S
        slopes = np.stack([(0.5 * u * S + sigma * by_beta) / y, S / y], -1)
        return v + np.log(y), slopes

    @staticmethod
    def spans(z: NDArray, w: NDArray) -> tuple[NDArray, NDArray]:
        """``log S`` over the lengths ``w``, and its slopes."""
        _, S, by_beta, v = _swing(z[:, 0], w)
        slope = by_beta / S
        return v + np.log(S), np.stack([slope, np.zeros_like(slope)], -1)

    @staticmethod
    def line(z: NDArray, t: NDArray) -> NDArray:
        return np.zeros((len(z), t.size))


# ---------------------------------------------------------------------------
# A plane above the likelihood on each triangle
# ---------------------------------------------------------------------------
def _planes(
    chart: Any, kind: str, cells: NDArray, at: NDArray
) -> tuple[NDArray, NDArray]:
    """The planes of the functions ``kind`` of ``chart`` at the times ``at``:
    their values at the corners of ``cells`` (cells, corners, times) of the one
    that lies above (that through the corners, of a convex function; its
    tangent plane at the middle, of a concave one), and of the one below."""
    function = getattr(chart, kind)
    middle = np.mean(cells, axis=1)
    value, slope = function(middle, at)
    away = cells - middle[:, None]
    tangent = value[:, None] + np.einsum("kij,ktj->kit", away, slope)
    corners = function(cells.reshape(-1, 2), at)[0]
    corners = corners.reshape(len(cells), 3, at.size)
    if chart.convex:
        return corners, tangent
    return tangent, corners


class _Shapes:
    """What the two charts share: the triangles, and how they are halved."""

    def __init__(self, chart: Any, times: NDArray, weight: NDArray) -> None:
        self.chart, self.times, self.weight = chart, times, weight

    def ceilings(self, cells: NDArray) -> tuple[NDArray, NDArray]:
        """A ceiling over each of ``cells``, and the value at its middle."""
        raise NotImplementedError

    def falls(self, cells: NDArray) -> NDArray:
        """Whether what is covered is proven to fall in ``beta``, from 0 on,
        over each of ``cells``."""
        return np.zeros(len(cells), dtype=bool)

    def halved(self, cells: NDArray) -> NDArray:
        """Each of ``cells`` in two, across the side along which the functions
        bend most."""
        middle = np.mean(cells, axis=1)
        slope = self.chart.knots(middle, self.times)[1]
        sides = np.roll(cells, -1, axis=1) - cells
        bend = np.einsum("kij,ktj->kit", sides, slope) ** 2 @ self.weight
        if self.chart.convex:
            # (the bend of L is that of a logistic curve: its own slope says
            # nothing past the middle)
            b, m = middle[:, :1], middle[:, 1:]
            share = 1.0 / (1.0 + np.exp(m - b * self.times))
            along = sides[..., :1] * self.times - sides[..., 1:]
            bend = np.einsum(
                "kit,kt->ki",
                along**2,
                (share * (1.0 - share) + 1e-3) * self.weight,
            )
            # (and that of the integrals' own part, in b alone)
            bend = bend + 0.05 * np.sum(self.weight) * sides[..., 0] ** 2
        side, rows = np.argmax(bend, axis=1), np.arange(len(cells))
        p, q = cells[rows, side], cells[rows, (side + 1) % 3]
        r, mid = cells[rows, (side + 2) % 3], 0.5 * (p + q)
        return np.concatenate(
            [np.stack([p, mid, r], axis=1), np.stack([mid, q, r], axis=1)]
        )


class Likely(_Shapes):
    """The log-likelihood over one chart, of ``watch``, whose times are
    measured from ``zero``."""

    def __init__(self, chart: Any, watch: Watch, zero: float) -> None:
        self.watch, self.n = watch, watch.n
        # Every time once, with its weight among the failures
        starts = [watch.low, watch.start]
        ends = [watch.x, watch.high, watch.end]
        parts = [watch.x, watch.low, watch.high]
        weights = [np.full(watch.x.size, 2.0), watch.counts, watch.counts]
        times = np.unique(np.concatenate([*starts, *ends]))
        weight = np.zeros(times.size)
        for part, value in zip(parts, weights):
            np.add.at(weight, np.searchsorted(times, part), value)
        super().__init__(chart, times - zero, weight + 1e-3)
        self.events = weight
        self.lined = float(np.sum(watch.x) + watch.low @ watch.counts)
        self.first = np.searchsorted(times, watch.start)
        self.last = np.searchsorted(times, watch.end)
        self.begin = watch.start
        self.width = watch.end - watch.start
        self.span = watch.high - watch.low

    def ceilings(self, cells: NDArray) -> tuple[NDArray, NDArray]:
        w, chart = self.watch, self.chart
        above, below = _planes(chart, "knots", cells, self.times)
        corners = cells.reshape(-1, 2)

        def line(t: NDArray) -> NDArray:
            return chart.line(corners, t).reshape(len(cells), 3, -1)

        # The knots come with a minus: their lower planes are above
        upper = -(below @ self.events)
        size = np.abs(below) @ self.events
        if w.counts.size:
            spans, _ = _planes(chart, "spans", cells, self.span)
            upper = upper + spans @ w.counts
            size = size + np.abs(spans) @ w.counts
        lined = line(np.ones(1))[..., 0] * self.lined
        upper, size = upper + lined, size + np.abs(lined)
        _, spans = _planes(chart, "spans", cells, self.width)
        lower = spans + line(self.begin)
        lower = lower - above[..., self.first] - above[..., self.last]
        lower = lower + np.log(w.times)
        centre = np.mean(lower, axis=1)
        most = np.max(centre, axis=1)
        share = np.exp(centre - most[:, None])
        whole = np.sum(share, axis=1)
        log_whole = most + np.log(whole)
        move = np.einsum("kij,kj->ki", lower - centre[:, None], share)
        plane = upper - self.n * (log_whole[:, None] + move / whole[:, None])
        size = size + self.n * (2.0 + np.max(np.abs(lower), axis=2))
        ceiling = np.max(plane + _ROUNDING * size, axis=1)
        return ceiling, self.value(np.mean(cells, axis=1))

    def falls(self, cells: NDArray) -> NDArray:
        """Whether the likelihood is proven to fall in ``beta``, from 0 to the
        farthest corner of each of ``cells`` of the early chart, at every
        ``sigma`` of it (the docstring's "No best curve")."""
        if self.chart.convex:
            least = np.exp(-np.min(cells[..., 1], axis=1))
            b = cells[..., 0]
            return self.sinks(np.min(b, axis=1), np.max(b, axis=1), least)
        w = self.watch
        far = np.max(cells[..., 0], axis=1)
        low, high = np.min(cells[..., 1], axis=1), np.max(
            cells[..., 1], axis=1
        )
        zero = np.zeros(len(cells))
        near = self.chart.knots(np.column_stack([zero, low]), self.times)
        away = self.chart.knots(np.column_stack([far, high]), self.times)
        # The slope of log y falls with both beta and sigma
        most, least = near[1][..., 0], away[1][..., 0]
        rise = -(least @ self.events)
        if w.counts.size:
            spans = self.chart.spans(np.column_stack([zero, low]), self.span)
            rise = rise + spans[1][..., 0] @ w.counts
        # Each watch's share of all that is expected, at most
        above, below = _planes(self.chart, "knots", cells, self.times)
        over, under = _planes(self.chart, "spans", cells, self.width)
        over = over - below[..., self.first] - below[..., self.last]
        under = under - above[..., self.first] - above[..., self.last]
        top, bottom = np.max(over, axis=1), np.min(under, axis=1)
        level = np.max(bottom, axis=1, keepdims=True)
        whole = np.sum(np.exp(bottom - level) * w.times, axis=1)
        share = np.exp(top - level) * w.times / whole[:, None]
        if w.times.size == 1:
            share = np.ones_like(share)
        spans = self.chart.spans(np.column_stack([far, low]), self.width)
        part = most[:, self.first] + most[:, self.last] - spans[1][..., 0]
        drop = self.n * np.sum(share * part, axis=1)
        return rise + drop < -1e-11 * (np.abs(rise) + drop)

    def sinks(self, low: NDArray, high: NDArray, q: NDArray) -> NDArray:
        """Whether the likelihood is proven to fall in ``1 / psi`` from 0, the
        exponentially rising rate, to ``q``, for each ``b`` from ``low`` to
        ``high`` (the docstring's "No best curve")."""
        w = self.watch

        def each(b: NDArray, q: NDArray, t: NDArray) -> NDArray:
            grown = np.exp(b[:, None] * t)
            return grown / (1.0 + q[:, None] * grown)

        def rise(b: NDArray, q: NDArray) -> NDArray:
            logs = Late.spans(b[:, None], self.width)[0]
            logs = logs + b[:, None] * self.begin + np.log(w.times)
            for t in (w.start, w.end):
                logs = logs - np.log1p(q[:, None] * np.exp(b[:, None] * t))
            return np.exp(logs)

        zero = np.zeros(low.size)
        down = each(low, q, self.times) @ self.events
        share = np.ones((low.size, 1))
        if w.times.size > 1:
            share = rise(high, zero)
            share = share / np.sum(rise(low, q), axis=1)[:, None]
        up = each(high, zero, w.start) + each(high, zero, w.end)
        up = self.n * np.sum(share * up, axis=1)
        return down * (1.0 - 1e-11) > up

    def value(self, z: NDArray) -> NDArray:
        """The log-likelihood at each row of ``z``."""
        w, chart = self.watch, self.chart
        knots = chart.knots(z, self.times)[0]
        out = -(knots @ self.events)
        out = out + chart.line(z, np.ones(1))[:, 0] * self.lined
        if w.counts.size:
            out = out + chart.spans(z, self.span)[0] @ w.counts
        logs = chart.spans(z, self.width)[0] + chart.line(z, self.begin)
        logs = logs - knots[:, self.first] - knots[:, self.last]
        logs = logs + np.log(w.times)
        most = np.max(logs, axis=1)
        whole = np.sum(np.exp(logs - most[:, None]), axis=1)
        return out - self.n * (most + np.log(whole))


class Close(_Shapes):
    """``Q`` of the squared error (``_shape_cover``) over one chart, of the MCF
    ``y`` at the times ``t`` (over the last, and above 0)."""

    def __init__(self, chart: Any, t: NDArray, y: NDArray) -> None:
        super().__init__(chart, t, np.ones(t.size))
        self.y = y

    def ceilings(self, cells: NDArray) -> tuple[NDArray, NDArray]:
        above, below = _planes(self.chart, "knots", cells, self.times)
        spans, under = _planes(self.chart, "spans", cells, self.times)
        upper, lower = spans - below, under - above
        most = np.max(upper, axis=2)
        shares = np.exp(upper - most[..., None])
        first = most + np.log(shares @ self.y)
        centre = np.mean(lower, axis=1)
        top = np.max(centre, axis=1)
        share = np.exp(2.0 * (centre - top[:, None]))
        whole = np.sum(share, axis=1)
        move = np.einsum("kij,kj->ki", lower - centre[:, None], share)
        second = (top + 0.5 * np.log(whole))[:, None] + move / whole[:, None]
        size = 2.0 + np.max(np.abs(spans) + np.abs(below) + np.abs(above), 2)
        ceiling = np.max(first - second + _ROUNDING * size, axis=1)
        return ceiling, self.value(np.mean(cells, axis=1))

    def value(self, z: NDArray) -> NDArray:
        logs = self.chart.spans(z, self.times)[0]
        logs = logs - self.chart.knots(z, self.times)[0]
        logs = logs - np.max(logs, axis=1, keepdims=True)
        F = np.exp(logs)
        return np.log(F @ self.y) - 0.5 * np.log(np.sum(F * F, axis=1))


# ---------------------------------------------------------------------------
# The cover
# ---------------------------------------------------------------------------
class Found(NamedTuple):
    """The greatest ceiling; or a chart and a place with a higher value than
    was asked about; or neither."""

    top: float | None
    better: tuple[Any, NDArray] | None
    #: How many triangles were looked at.
    seen: int = 0


def cover(
    of: _Shapes,
    cells: NDArray,
    value: float,
    margin: float,
    first: float,
    most: int = _CELLS,
    falling: bool = False,
) -> Found:
    """A ceiling over the triangles ``cells`` of the chart of ``of``, at most
    ``value + margin``, and below ``value`` where no curve of the model is: the
    side ``b = 0``, and in the early chart ``psi <= -1``, for data that were
    first watched at the time ``first``. With ``falling``, ``value`` is the
    highest at ``beta = 0``, and what is shown is that it is lower
    everywhere else."""
    top, seen = -np.inf, 0
    table = max(1, _TABLE // of.times.size)
    slack = _ROUNDING * (1.0 + abs(value))
    late = of.chart.convex
    while len(cells):
        if not late and first > 0:
            # Beyond psi = -1: sigma above sqrt(beta) coth(sqrt(beta) first),
            # which is concave in beta, so below its tangent
            beta = np.mean(cells[..., 0], axis=1)
            C, S, by_beta, _ = _swing(beta, np.array([first]))
            ratio = (C / S)[:, 0]
            slope = 0.5 * first - ratio * (by_beta / S)[:, 0]
            line = ratio[:, None] + slope[:, None] * (
                cells[..., 0] - beta[:, None]
            )
            cells = cells[np.any(cells[..., 1] <= line * (1 + 1e-12), axis=1)]
            if not len(cells):
                break
        seen += len(cells)
        if seen > most:
            return Found(None, None, seen)
        parts = [
            of.ceilings(cells[k : k + table])
            for k in range(0, len(cells), table)
        ]
        ceiling = np.concatenate([part[0] for part in parts])
        middle = np.concatenate([part[1] for part in parts])
        centre = np.mean(cells, axis=1)
        limit = np.any(cells[..., 0] == 0, axis=1)
        inside = np.ones(len(cells), dtype=bool)
        if not late and first > 0:
            C, S, *_ = _swing(cells[..., 0].ravel(), np.array([first]))
            edge = (C / S).reshape(len(cells), 3)
            limit |= np.any(cells[..., 1] >= edge * (1 - 1e-12), axis=1)
            C, S, *_ = _swing(centre[:, 0], np.array([first]))
            inside = centre[:, 1] < (C / S)[:, 0] * (1 - 1e-9)
        if not np.any(np.isfinite(middle)):
            return Found(None, None, seen)
        best = int(np.argmax(np.where(inside, middle, -np.inf)))
        if inside[best] and middle[best] > value + max(margin, slack):
            return Found(None, (of.chart, centre[best]), seen)
        limit |= falling
        done = ceiling <= np.where(limit, value - slack, value + margin)
        top = max(top, float(np.max(ceiling[done], initial=-np.inf)))
        cells = cells[~done]
        if falling and len(cells):
            cells = cells[~of.falls(cells)]
        if len(cells):
            cells = of.halved(of.halved(cells))
    return Found(top, None, seen)


# ---------------------------------------------------------------------------
# What is beyond the charts
# ---------------------------------------------------------------------------
class Own(NamedTuple):
    """The failures and the counts, each a stretch ``(low, high)`` (of no
    length, for a failure) with the start and the end of its system's own
    watch, all over the last time."""

    low: NDArray
    high: NDArray
    counts: NDArray
    timed: NDArray
    start: NDArray
    end: NDArray


def own_of(data: Any, s: dict, last: float) -> Own:
    """The :class:`Own` of ``data``, whose split on the model's clock is
    ``s``."""
    kinds = (
        ("x_o_prev", "x_o", "mask_o"),
        ("x_right_prev", "x_right", "mask_right"),
        ("x_left_prev", "x_left", "mask_left"),
        ("x_i_l", "x_i_r", "mask_i"),
    )
    item = np.unique(np.asarray(data.i), return_inverse=True)[1]
    start, end, who, count, timed = (np.zeros(0) for _ in range(5))
    for low, high, mask in kinds:
        size = np.size(s[high])
        n = {"x_left": s["n_left"], "x_i_r": s["n_i"]}.get(high)
        start = np.append(start, np.asarray(s[low], dtype=float))
        end = np.append(end, np.asarray(s[high], dtype=float))
        who = np.append(who, item[s[mask]] if size else [])
        count = np.append(
            count, float(high == "x_o") * np.ones(size) if n is None else n
        )
        timed = np.append(timed, float(high == "x_o") * np.ones(size))
    # Each system's stretches in order; one that goes on from the one before
    # it is of the same watch
    order = np.lexsort((end, start, who))
    start, end, who = start[order], end[order], who[order]
    new = np.append(True, (who[1:] != who[:-1]) | (start[1:] != end[:-1]))
    group = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    begins, ends = start[first], end[np.append(first[1:], who.size) - 1]
    count, exact = count[order], timed[order] > 0
    seen = count > 0
    return Own(
        np.where(exact, end, start)[seen] / last,
        end[seen] / last,
        count[seen],
        exact[seen],
        begins[group][seen] / last,
        ends[group][seen] / last,
    )


def steep(own: Own, b: float) -> float:
    """A ceiling for every curve with at least this ``b`` (``inf`` for
    none)."""
    width = own.end - own.start
    with np.errstate(divide="ignore", over="ignore"):
        early = np.maximum(1.0, -0.25 / np.expm1(-b * own.low))
        reach = np.log(4.0 * early) - np.log(-np.expm1(-0.5 * b * width))
    reach = np.where(own.low > 0, reach, np.inf)
    counted = ~own.timed
    # Where the greatest value can be: at the bends in the peak's place
    bends = [own.low, own.high, own.start, own.end]
    if counted.any():
        far = np.minimum(reach[counted] / b, 1.0)
        bends += [own.low[counted] - far, own.high[counted] + far]
    at = np.unique(np.concatenate(bends))[:, None]
    near = np.clip(at, own.start, own.end)
    away = np.maximum(0.0, np.maximum(own.low - near, near - own.high))
    timed = away[:, own.timed]
    many = timed.shape[1]
    if many:
        if not float(np.min(np.sum(timed, axis=1))) * b >= many:
            return np.inf
    with np.errstate(invalid="ignore"):
        value = np.sum(reach[own.timed] - b * timed, axis=1)
        rest = np.where(
            np.isinf(reach[counted]),
            0.0,
            reach[counted] - b * away[:, counted],
        )
    value = value + many * np.log(b)
    value = value + np.minimum(0.0, rest) @ own.counts[counted]
    return float(np.max(value))


def early_tail(watch: Watch, sigma: float, beta: float) -> float:
    """A ceiling for ``sigma`` at or above ``sigma`` in the early chart, and
    its ``beta`` at most ``beta``, where some system was watched from 0."""
    begun = watch.start == 0
    shortest = float(np.min(watch.end[begun]))
    C, S, *_ = _swing(np.array([beta]), np.array([shortest]))
    later = watch.low > 0
    many = watch.x.size + float(watch.counts[later].sum())
    value = -2.0 * float(np.sum(np.log(watch.x)))
    # (the integral of 1 / S**2, greatest at beta = 0)
    value += float(
        np.log(1.0 / watch.low[later] - 1.0 / watch.high[later])
        @ watch.counts[later]
    )
    value += watch.n * float(np.log1p((C / S)[0, 0] / sigma))
    value -= watch.n * float(np.log(watch.times[begun].sum()))
    return value - many * float(np.log(sigma))


# ---------------------------------------------------------------------------
# The proofs
# ---------------------------------------------------------------------------
def _place(b: float, psi: float, first: float) -> tuple[Any, NDArray]:
    """The chart and the place in it of the shapes ``b`` (over the last time)
    and ``psi``."""
    if psi >= 1.0:
        return Late, np.array([b, np.log(psi)])
    beta = 0.25 * b * b
    sigma = 0.5 * b * (1.0 - psi) / (1.0 + psi)
    C, S, *_ = _swing(np.array([beta]), np.array([first]))
    here = (beta * S + sigma * C) / (C + sigma * S)
    return Early, np.array([beta, float(here[0, 0])])


def _back(chart: Any, z: NDArray, first: float) -> tuple[float, float]:
    """``b`` and ``psi`` at the place ``z``."""
    if chart is Late:
        return float(z[0]), float(np.exp(z[1]))
    beta, sigma = z
    C, S, *_ = _swing(np.array([beta]), np.array([first]))
    slope = float(((sigma * C - beta * S) / (C - sigma * S))[0, 0])
    b = 2.0 * float(np.sqrt(beta))
    return b, (0.5 * b - slope) / (0.5 * b + slope)


def triangles(across: NDArray, up: NDArray) -> NDArray:
    """The rectangles of a grid, each in two triangles."""
    a, b = np.arange(across.size - 1), np.arange(up.size - 1)
    i, j = (v.ravel() for v in np.meshgrid(a, b, indexing="ij"))

    def corner(di: int, dj: int) -> NDArray:
        return np.column_stack([across[i + di], up[j + dj]])

    one, two = corner(0, 0), corner(1, 1)
    return np.concatenate(
        [
            np.stack([one, corner(1, 0), two], axis=1),
            np.stack([one, corner(0, 1), two], axis=1),
        ]
    )


def _steps(last: float) -> NDArray:
    """0, and places a factor of 4 apart up to ``last``."""
    out = last * 4.0 ** -np.arange(0.0, max(2.0, np.log(last) / np.log(4) + 2))
    return np.append(0.0, out[::-1])


def _late_cells(b: float, beyond: float) -> NDArray:
    """The triangles of the late chart: ``m`` up to ``b + beyond``."""
    across, share = _steps(b), np.linspace(0.0, 1.0, 5)
    grid = triangles(across, share)
    grid[..., 1] *= grid[..., 0] + beyond
    return grid


def prove_inflection(
    dist: Any, data: Any, params: Any, most: int = _CELLS
) -> tuple[float | None, NDArray | None] | None:
    """The most that the log-likelihood of any ``InflectionS`` on ``data`` (an
    ``EventHistoryData``) can be above that of ``params``, and ``None``; or
    ``None`` and the parameters of one that is more likely by over 1e-6; or
    ``(None, None)`` where neither was shown. ``None`` for another model, or
    right-truncated data. ``dist`` can run on testing effort.

    Examples
    --------
    >>> from surpyval.recurrent import InflectionS
    >>> from surpyval.recurrent.parametric._inflection_cover import (
    ...     prove_inflection,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x = [4, 9, 12, 14, 17, 19, 21, 24, 28, 35, 40]
    >>> data = handle_xicn(x, c=[0] * 10 + [1], as_recurrent_data=True)
    >>> model = InflectionS.fit(data)
    >>> gap, better = prove_inflection(InflectionS, data, model.params)
    >>> 0 <= gap < 1e-6, better is None
    (True, True)
    """
    setup = _setup(dist, data)
    if setup is None:
        return None
    base, watch, own, first, likely = setup
    a, b, psi = (float(v) for v in params)
    with np.errstate(all="ignore"):
        chart, place = _place(b * watch.last, psi, first)
        rise = base.cif(watch.end * watch.last, a, b, psi)
        rise = rise - base.cif(watch.start * watch.last, a, b, psi)
        off = float(rise @ watch.times) / watch.n - 1.0
        value = float(likely[chart].value(place[None])[0])
        value -= watch.n * (off - float(np.log1p(off)))
        if not np.isfinite(value):
            return None, None
        regions = _regions(watch, own, value, first)
        if regions is None:
            return None, None
        top, cells = regions
        for chart in (Late, Early):
            found = cover(
                likely[chart], cells[chart], value, PROVEN_WITHIN, first, most
            )
            if found.better is not None:
                return None, _params_of(base, watch, *found.better, first)
            if found.top is None:
                return None, None
            top = max(top, found.top)
    size = 4.0 * watch.n + abs(value)
    return not_below_rounding(max(top - value, 0.0), size), None


def _setup(dist: Any, data: Any) -> Any:
    """What a proof needs of the data: the plain model, the watch, each
    failure's own, the first time watched and the likelihood on each chart;
    ``None`` where they are not judged."""
    if not is_inflection(dist):
        return None
    s = dist._on_clock(data.split_for_nhpp_likelihood())
    watch = watch_of(s)
    if watch is None:
        return None
    if np.any(watch.start < 0) or np.any(watch.x == 0):
        return None
    first = float(watch.start.min())
    likely = {
        Late: Likely(Late, watch, 0.0),
        Early: Likely(Early, watch, first),
    }
    own = own_of(data, s, watch.last)
    return getattr(dist, "base", dist), watch, own, first, likely


def no_best_inflection(dist: Any, data: Any, most: int = _CELLS) -> bool:
    """Whether it is proven that no ``InflectionS`` on ``data`` is as likely
    as a limit: that as ``b`` falls to 0, the rate ``1 / (k + t)**2`` with its
    best ``k``, or an exponentially rising rate."""
    setup = _setup(dist, data)
    if setup is None:
        return False
    _, watch, own, first, likely = setup
    with np.errstate(all="ignore"):
        sigma = np.append(0.0, np.exp(np.linspace(-15.0, 25.0, 321)))
        if first > 0:
            sigma = sigma[sigma < 1.0 / first]
        for _ in range(8):
            places = np.column_stack([np.zeros(sigma.size), sigma])
            value = np.nan_to_num(likely[Early].value(places), nan=-np.inf)
            k = int(np.argmax(value))
            near = sigma[max(k - 1, 0)], sigma[min(k + 1, sigma.size - 1)]
            sigma = np.linspace(*near, 33)
        if not np.isfinite(value[k]):
            return False
        rising = _highest_rise(
            Chart(Tilted(watch, "rising", False), np.inf, False)
        )
        highest = max(float(value[k]), rising)
        regions = _regions(
            watch, own, highest, first, likely[Late], rising == highest
        )
        if regions is None:
            return False
        for chart in (Early, Late):
            found = cover(
                likely[chart],
                regions[1][chart],
                highest,
                0.0,
                first,
                most,
                True,
            )
            if found.top is None:
                return False
    return True


def best_inflection_exists(dist: Any, data: Any, params: Any) -> bool | None:
    """``True`` where the ``InflectionS`` with ``params`` is more likely on
    ``data`` than everything that the model tends to and never is: a rate ``1 /
    (k + t)**2`` (a constant one too), an exponentially rising one, ``psi`` at
    -1, and a jump. The likelihood is continuous between them, so it has a
    highest point then. ``None`` where that is not so, or not judged.

    Examples
    --------
    >>> from surpyval.recurrent import InflectionS
    >>> from surpyval.recurrent.parametric._inflection_cover import (
    ...     best_inflection_exists,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x = [4, 9, 12, 14, 17, 19, 21, 24, 28, 35, 40]
    >>> data = handle_xicn(x, c=[0] * 10 + [1], as_recurrent_data=True)
    >>> best_inflection_exists(InflectionS, data, [11.7, 0.13, 7.0])
    True
    """
    setup = _setup(dist, data)
    if setup is None:
        return None
    _, watch, own, first, likely = setup
    with np.errstate(all="ignore"):
        chart, place = _place(float(params[1]) * watch.last, params[2], first)
        value = float(likely[chart].value(place[None])[0])
        goal = value - 1e-9 * (1.0 + abs(value))
        beta = np.append(0.0, np.geomspace(1e-8, 1e10, 721))
        edges = [np.zeros((1, 2))]
        sigma = np.append(0.0, np.exp(np.linspace(-15.0, 25.0, 641)))
        if first > 0:
            C, S, *_ = _swing(beta, np.array([first]))
            edges.append(np.column_stack([beta, (C / S)[:, 0]]))
            sigma = sigma[sigma < 1.0 / first]
        edges.append(np.column_stack([0.0 * sigma, sigma]))
        # (a grid of each edge, with what a step of it can hide)
        for edge in edges:
            found = np.nan_to_num(likely[Early].value(edge), nan=-np.inf)
            k = int(np.argmax(found))
            beside = found[max(k - 1, 0) : k + 2]
            some = float(np.max(found) - np.min(beside)) if k else 0.0
            if not found[k] + min(some, 1.0) < goal:
                return None
        rising = Chart(Tilted(watch, "rising", False), np.inf, False)
        if not _highest_rise(rising) < goal:
            return None
        b = 4.0
        while not steep(own, b) < goal:
            b *= 2.0
            if b > 1e6:
                return None
        if first == 0:
            if not (watch.x.size or np.any(watch.low > 0)):
                return None
            far = 1e3 * (1.0 + b)
            while not early_tail(watch, far, 0.25 * b * b) < goal:
                far *= 1e3
                if far > 1e40:
                    return None
    return True


def is_inflection(dist: Any) -> bool:
    from .clocks import EffortClock
    from .inflection_s import InflectionS

    base = dist.base if type(dist) is EffortClock else dist
    return type(base) is type(InflectionS)


def _regions(
    watch: Watch,
    own: Own,
    value: float,
    first: float,
    late: Likely | None = None,
    rises: bool = False,
) -> tuple[float, dict[Any, NDArray]] | None:
    """The triangles that both charts have to be covered with, and the
    greatest ceiling of what is beyond them, which is below ``value``; or
    ``None`` where that has none. With ``rises``, ``value`` is that of the best
    exponentially rising rate, and what is beyond the ``late`` chart is below
    it where it falls from each such rate, or that rate is less likely."""
    goal = value - 1e-9 * (1.0 + abs(value))
    b = 4.0
    while not (top := steep(own, b)) < goal:
        b *= 2.0
        if b > 1e6:
            return None
    if rises:
        assert late is not None
        beyond = _sinking(watch, late, value, b)
        if beyond is None:
            return None
        return _with_early(watch, value, goal, top, b, beyond, first)
    # The exponentially rising rate
    rising = Chart(Tilted(watch, "rising", False), np.inf, False)
    highest = _highest_rise(rising)
    if not highest < goal:
        return None
    between = 0.5 * (highest + goal)
    risen = cover_line([rising], between, 0.0)
    if risen is None or risen.better is not None:
        return None
    share = float(np.expm1(0.4 * (value - between) / watch.n))
    beyond = max(1.0, -float(np.log(share)))
    top = max(top, between + 2.0 * watch.n * float(np.log1p(np.exp(-beyond))))
    return _with_early(watch, value, goal, top, b, beyond, first)


def _sinking(
    watch: Watch, late: Likely, value: float, last: float
) -> float | None:
    """An ``M`` such that every curve of the late chart with ``b`` up to
    ``last`` and ``m >= b + M`` is less likely than ``value``, that of the best
    exponentially rising rate."""
    rate = Tilted(watch, "rising", False)
    for beyond in (4.0, 8.0, 14.0, 20.0):
        edge = np.linspace(0.0, last, 33)
        a, b = edge[:-1], edge[1:]
        gain = 2.0 * watch.n * float(np.log1p(np.exp(-beyond)))
        for _ in range(40):
            # A ceiling of the rising rate from a to b (``_shape_cover``)
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            D = rate.values(mid)[1]
            ends = [rate.values(at)[0].at for at in (a, b)]
            top = np.maximum(
                ends[0] + D.slope * half, ends[1] - D.slope * half
            )
            size = 4.0 * (np.abs(ends[1]) + np.abs(D.at)) + D.size
            top = top - D.at + _ROUNDING * size
            left = ~(top + gain < value)
            left &= ~late.sinks(a, b, np.exp(-beyond - a))
            if not left.any():
                return beyond
            a, b = np.append(a[left], mid[left]), np.append(mid[left], b[left])
            if a.size > 4000:
                break
    return None


def _with_early(
    watch: Watch,
    value: float,
    goal: float,
    top: float,
    b: float,
    beyond: float,
    first: float,
) -> tuple[float, dict[Any, NDArray]] | None:
    """:func:`_regions`, once the late chart's is known."""
    beta = 0.25 * b * b
    if first > 0:
        C, S, *_ = _swing(np.array([beta]), np.array([first]))
        sigma = float((C / S)[0, 0]) * (1.0 + 1e-9)
    else:
        if not (watch.x.size or np.any(watch.low > 0)):
            return None
        sigma = 4.0
        while not (tail := early_tail(watch, sigma, beta)) < goal:
            sigma *= 4.0
            if sigma > 1e12:
                return None
        top = max(top, tail)
    if not top < value:
        return None
    return top, {
        Late: _late_cells(b, beyond),
        Early: triangles(_steps(beta), _steps(sigma)),
    }


def _highest_rise(chart: Chart) -> float:
    from ._growth_proof import _highest

    return _highest(chart)


def _params_of(
    base: Any, watch: Watch, chart: Any, z: NDArray, first: float
) -> NDArray | None:
    """The parameters at a place, ``a`` at its best."""
    b, psi = _back(chart, z, first)
    b = b / watch.last
    rise = base.cif(watch.end * watch.last, 1.0, b, psi)
    rise = rise - base.cif(watch.start * watch.last, 1.0, b, psi)
    params = np.array([watch.n / float(rise @ watch.times), b, psi])
    usable = np.all(np.isfinite(params)) and params[0] > 0 and psi > -1
    return params if usable else None


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------
def steep_steps(t: NDArray, y: NDArray, b: float) -> float:
    """A ceiling of ``Q`` for every curve with at least this ``b``, on the MCF
    ``y`` at the times ``t``, all different and in order.

    Such a curve is a step at some ``\\mu``. Take the time nearest to it: the
    curve can have any share ``h`` of its rise there. A time before it is at
    least half the gap ``d`` between the two from ``\\mu``, where the share is
    at most ``exp(-b d / 2)``, and one after it at least ``(1 - exp(-b t)) /
    (1 + exp(-b d / 2))``. The best ``h`` is known. By the last time the shares
    before it are at most ``2 exp(-b d / 2) / (1 - exp(-b))`` of the curve's
    value there."""
    best = -np.inf
    level = -np.expm1(-b * t)
    for k in range(t.size):
        near = np.exp(-0.5 * b * np.abs(t - t[k]))
        if k == t.size - 1:
            some = y[:k] @ np.minimum(1.0, 2.0 * near[:k] / level[k])
            return max(best, float(np.log(y[k] + some)))
        after = float(np.sum((level[k + 1 :] / (1.0 + near[k + 1 :])) ** 2))
        rest = float(y[:k] @ near[:k] + np.sum(y[k + 1 :]))
        h = min(1.0, float(y[k]) * after / rest)
        value = np.log(rest + y[k] * h) - 0.5 * np.log(after + h * h)
        best = max(best, float(value))
    return best


def prove_closest_inflection(
    dist: Any, data: Any, params: Any, most: int = _CELLS
) -> tuple[float | None, NDArray | None] | None:
    """:func:`prove_inflection` for a least-squares fit: the most that the
    squared distance of any curve to the MCF can be below that of ``params``,
    at most ``CLOSE_WITHIN`` of the MCF's sum of squares; or the parameters of
    a closer curve.

    Examples
    --------
    >>> from surpyval.recurrent import InflectionS
    >>> from surpyval.recurrent.parametric._inflection_cover import (
    ...     prove_closest_inflection,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn([80, 90, 95, 100], as_recurrent_data=True)
    >>> model = InflectionS.fit(data, how="MSE")
    >>> less, closer = prove_closest_inflection(
    ...     InflectionS, data, model.params
    ... )
    >>> 0 <= less < 1e-7, closer is None
    (True, True)
    """
    from ._growth_proof import CLOSE_WITHIN

    if not is_inflection(dist):
        return None
    setup = _mcf_of(dist, data)
    if setup is None:
        return None
    t, y, last = setup
    base = getattr(dist, "base", dist)
    a, b, psi = (float(v) for v in params)
    square = float(y @ y)
    with np.errstate(all="ignore"):
        error = float(np.sum((base.cif(t * last, a, b, psi) - y) ** 2))
        if not np.isfinite(error) or error >= square:
            return None, None
        value = 0.5 * float(np.log(square - error))
        margin = 0.5 * CLOSE_WITHIN * square / (square - error)
        found = _closest_cover(t, y, value, margin, most)
        if found.better is not None:
            b, psi = _back(*found.better, 0.0)
            curve = base.cif(t * last, 1.0, b / last, psi)
            a = float((curve @ y) / (curve @ curve))
            closer = np.array([a, b / last, psi])
            usable = np.all(np.isfinite(closer)) and psi > -1
            return None, closer if usable else None
        if found.top is None:
            return None, None
        less = error - (square - float(np.exp(2.0 * found.top)))
    return max(less, 0.0), None


def _mcf_of(dist: Any, data: Any) -> tuple[NDArray, NDArray, float] | None:
    """The times after 0 on the model's clock, over the last, the MCF there,
    and that last time; ``None`` where they cannot be judged."""
    if np.isfinite(np.asarray(data.tr, dtype=float)).any():
        return None
    q, r, d = data.to_xrd()
    y, t = np.cumsum(d / r), np.asarray(dist._curve_times(q), dtype=float)
    after = t > 0
    if np.any(t < 0) or not after.any() or not y[-1] > 0:
        return None
    t, y = t[after], y[after]
    if np.any(np.diff(t) <= 0):
        return None
    return t / t[-1], y, float(t[-1])


def _closest_cover(
    t: NDArray, y: NDArray, value: float, margin: float, most: int
) -> Found:
    """The cover of ``Q``: every curve, by the ceilings beyond the charts and
    then the charts."""
    from ._shape_cover import Closeness

    none = Found(None, None)
    goal = value - 1e-10
    b = 4.0
    while not (top := steep_steps(t, y, b)) < goal:
        b *= 2.0
        if b > 1e6:
            return none
    beta = 0.25 * b * b
    # A late one: the rising rate's curve, but for a factor
    empty, one = np.zeros(0), np.ones(1)
    whole = Watch(empty, empty, empty, empty, np.zeros(1), one, one, 1.0)
    rising = Chart(
        Closeness(Tilted(whole, "rising", False), t, y), np.inf, False
    )
    highest = _highest_rise(rising)
    if not highest < goal:
        return none
    between = 0.5 * (highest + goal)
    risen = cover_line([rising], between, 0.0)
    if risen is None or risen.better is not None:
        return none
    beyond = max(1.0, -float(np.log(np.expm1(0.8 * (value - between)))))
    top = max(top, between + float(np.log1p(np.exp(-beyond))))
    # An early one: the shares rise to 1 with sigma, and fall with beta
    C, S, *_ = _swing(np.array([beta]), t)
    bend, sigma = (C / S)[0], 4.0
    while True:
        share = 1.0 / (1.0 + bend / sigma)
        tail = float(np.log(y.sum()) - 0.5 * np.log(share @ share))
        if tail < goal:
            break
        sigma *= 4.0
        if sigma > 1e12:
            return none
    top = max(top, tail)
    seen = 0
    for chart, cells in (
        (Late, _late_cells(b, beyond)),
        (Early, triangles(_steps(beta), _steps(sigma))),
    ):
        found = cover(Close(chart, t, y), cells, value, margin, 0.0, most)
        seen += found.seen
        if found.top is None:
            return found._replace(seen=seen)
        top = max(top, found.top)
    return Found(top, None, seen)


def closest_hyperbola(dist: Any, q: NDArray, mcf: NDArray) -> float | None:
    """The least squared error, to ``mcf`` at the times ``q``, of what the
    model ``dist`` tends to as ``b`` falls to 0, ``c t / (k + t)``; ``None``
    where it is not judged.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import InflectionS
    >>> from surpyval.recurrent.parametric._inflection_cover import (
    ...     closest_hyperbola,
    ... )
    >>> t = np.array([1.0, 2.0, 5.0])
    >>> closest_hyperbola(InflectionS, t, 3 * t / (2 + t)) < 1e-12
    True
    """
    after = q > 0
    if not is_inflection(dist) or not after.any() or not mcf[-1] > 0:
        return None
    t, y = np.asarray(dist._curve_times(q[after]), dtype=float), mcf[after]
    line = Close(Early, t / t.max(), y)
    sigma = np.append(0.0, np.geomspace(1e-6, 1e9, 400))
    with np.errstate(all="ignore"):
        for _ in range(8):
            value = line.value(np.column_stack([0.0 * sigma, sigma]))
            k = int(np.nanargmax(value))
            ends = sigma[max(k - 1, 0)], sigma[min(k + 1, sigma.size - 1)]
            sigma = np.linspace(*ends, 33)
    before = float(np.sum(mcf[~after] ** 2))
    return float(y @ y) - float(np.exp(2.0 * value[k])) + before


def closest(
    dist: Any, q: NDArray, mcf: NDArray
) -> tuple[float, NDArray] | None:
    """The squared error and the parameters of the closest curve of ``dist``
    found to ``mcf`` at the times ``q``, by a grid of both charts and a search
    from its best places; ``None`` where they are not judged.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import InflectionS
    >>> from surpyval.recurrent.parametric._inflection_cover import closest
    >>> q, mcf = np.array([80.0, 90, 95, 100]), np.arange(1.0, 5)
    >>> error, params = closest(InflectionS, q, mcf)
    >>> round(error, 5), params.round(4)
    (0.0112, array([1.29480e+01, 8.57000e-02, 1.17491e+04]))
    """
    if not is_inflection(dist):
        return None
    t = np.asarray(dist._curve_times(q), dtype=float)
    after = t > 0
    if np.any(t < 0) or not after.any() or not mcf[-1] > 0:
        return None
    t, y, last = t[after], mcf[after], float(t.max())
    t = t / last
    b = np.geomspace(0.02, 2000.0, 60)
    places = np.concatenate(
        [np.linspace(0.0, 1.0, 41) * b[:, None], b[:, None] + [2, 5, 10, 20]],
        axis=1,
    )
    grids = {
        Late: np.stack([np.broadcast_to(b[:, None], places.shape), places], 2),
        Early: np.stack(
            np.meshgrid(
                np.geomspace(1e-6, 1e6, 49),
                np.append(0.0, np.geomspace(1e-3, 1e5, 49)),
                indexing="ij",
            ),
            axis=2,
        ),
    }
    found = []
    with np.errstate(all="ignore"):
        for chart, grid in grids.items():
            of = Close(chart, t, y)
            flat, table = grid.reshape(-1, 2), max(1, _TABLE // t.size)
            value = np.concatenate(
                [
                    of.value(flat[k : k + table])
                    for k in range(0, len(flat), table)
                ]
            )
            value = np.where(np.isfinite(value), value, -np.inf)
            value = value.reshape(grid.shape[:2])
            around = maximum_filter(value, size=3, mode="nearest")
            peak = np.argwhere((value == around) & np.isfinite(value))
            order = np.argsort(value[tuple(peak.T)])[::-1][:_CLIMBS]
            found += [
                (float(value[i, j]), of, grid[i, j]) for i, j in peak[order]
            ]
        # (part of the way from the few best, and all of it from the best)
        found = sorted(found, key=lambda one: -one[0])[:_CLIMBS]
        found = [_climbed(*one, 60) for one in found]
        _, of, z = _climbed(*max(found, key=lambda one: one[0]), 600)
        chart = of.chart
        b_, psi = _back(chart, z, 0.0)
        curve = getattr(dist, "base", dist).cif(t * last, 1.0, b_ / last, psi)
        a = float((curve @ y) / (curve @ curve))
        error = float(np.sum((a * curve - y) ** 2))
    params = np.array([a, b_ / last, psi])
    if not (np.all(np.isfinite(params)) and a > 0 and psi > -1):
        return None
    before = float(np.sum(mcf[~after] ** 2))
    return error + before, params


def _climbed(
    value: float, of: Close, z: NDArray, most: int
) -> tuple[float, Close, NDArray]:
    """The place that a simplex search of ``most`` steps reaches from ``z``,
    where ``of`` has the ``value``, in the same form."""

    def back(u: NDArray) -> NDArray:
        return np.array([np.exp(u[0]), u[1] * u[1]])

    def loss(u: NDArray) -> float:
        found = float(of.value(back(u)[None])[0])
        return -found if np.isfinite(found) else 1e300

    start = np.array([np.log(z[0]), np.sqrt(z[1])])
    size = np.array([[0, 0], [0.1, 0], [0, 0.1 * (1.0 + start[1])]])
    res = minimize(
        loss,
        start,
        method="Nelder-Mead",
        options={
            "xatol": 1e-9,
            "fatol": 1e-15,
            "maxiter": most,
            "initial_simplex": start + size,
        },
    )
    if -res.fun > value:
        return -float(res.fun), of, back(res.x)
    return value, of, z
