r"""The counts of the G1 renewal process, calculated from the lifetime's
CDF.

Let ``r = 1 + q`` and let the ``k``-th gap be ``r**(k - 1) X_k`` with
``X_k`` independent lifetimes of CDF ``F``. ``S_n`` is the time of event
``n``, ``F_n`` its CDF and ``M(x) = sum_n F_n(x)`` the expected number of
events by ``x``. Two equations give everything here:

.. math::
    F_{n+1}(x) = \int_{[0, x]} F_n(x - y)\, dF(y / r^n), \qquad F_1 = F,

for any ``r > 0``, and, as the process after its first event is a copy of
itself stretched by ``r``,

.. math::
    M(x) = F(x) + \int_{[0, x]} M\left(\frac{x - y}{r}\right) dF(y),

used for ``r >= 1``, where ``(x - y) / r`` never passes ``x``, so that
``M`` is found from left to right in one pass however many events there
are.

**The rule.** On an even grid of step ``h`` the function under the
integral is taken as linear between the nodes, and is integrated against
``dF`` exactly: with ``A_l`` the average of ``F`` over ``[l h, (l + 1)
h]``, the weight of the node ``l`` steps back is ``A_l - A_{l-1}``. Only
the CDF is needed, never a density, so a density that is infinite at 0 (a
Weibull shape below 1) needs nothing special: the rule is of second order
where ``F`` is smooth, and of order ``1 + b`` where ``F`` starts as
``x**b``.

**The accuracy.** Each grid is combined with the one of half its cells,
``fine + (fine - coarse) / 3``, which cancels the leading error where the
rule is of second order and does no harm where it is not. The number of
cells is doubled until the values change by at most ``TOL``: those of ``M``
at every node of the finer grid past the first quarter, so between the
coarser one's nodes too (there ``M - F``, which is smoother than ``M``, is
read by monotone cubic interpolation), and those of the ``F_n`` at the
time asked for. As the
order is above 1, the error left is smaller than that change. If it does
not settle within ``MAX_CELLS`` cells there is a warning with the last
change.

**The grids.** Values near the start of a grid settle slowly, so a time is
answered by the grid that ends within a factor of 4 above it: the grids
end at ``4**k`` times the lifetime's median. The grids of ``M`` past the
median start from the values of the one before, so a horizon of thousands
of lifetimes needs no finer grid. The grids do not depend on the times
asked for, so neither does the answer at any of them.

A **discrete** lifetime (whole-number gaps) has a step function for ``F``.
Its gaps are rounded down to the grid, which can only bring events
forward, by less than a step each, so the counts settle from above on the
right-continuous answer. With ``r = 1`` a step of 1 is exact.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.fft import irfft, next_fast_len, rfft
from scipy.interpolate import PchipInterpolator

#: The largest change on doubling the cells: of a probability, and of an
#: expected count (relative to the count where it is above 1).
TOL = 1e-6
#: The fewest and the most cells of a grid.
MIN_CELLS = 128
MAX_CELLS = 2**16
#: The most events followed one at a time.
MAX_EVENTS = 20_000
#: A probability below which further events are left out.
_NEGLIGIBLE = 1e-13
#: What the ``F_n`` may still have to fall, with ``r < 1``, when their limit
#: is taken.
_REST = 1e-7
#: The ratio between the ends of successive grids.
_RATIO = 4
_GL_X, _GL_W = np.polynomial.legendre.leggauss(3)
_X = 0.5 * (_GL_X + 1.0)
_W = 0.5 * _GL_W
_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)
_PANEL_X = 0.5 * (_GL_X + 1.0)
_PANEL_W = 0.5 * _GL_W
#: The probabilities whose quantiles cut the lifetime into the panels its
#: CDF is integrated on: close together at both ends and even between.
_CUTS = np.unique(
    np.r_[
        0.0,
        0.5 ** np.arange(4.0, 48.0),
        np.arange(1, 32) / 32,
        1.0 - 0.5 ** np.arange(4.0, 48.0),
        1.0,
    ]
)
# The first cell is integrated on cells halving towards 0, this many.
_LEVELS = 40


class Lifetime:
    """The lifetime as the solvers take it: its CDF at any time (``cdf``),
    whether it is ``discrete``, the least time it can take (``start``),
    the chance it ever ends (``ever``, below 1 for a lifetime some units
    survive for good) and a typical time (``scale``)."""

    def __init__(self, model: Any) -> None:
        self.model = model
        dist = getattr(model, "dist", None)
        self.discrete = bool(getattr(dist, "discrete", False))
        self.name = getattr(dist, "name", "lifetime")
        if self._ff(np.array([-1e-300]))[0] > 0:
            raise ValueError(
                f"This {self.name} lifetime can be negative, so its times "
                "between events are not all positive and the events have no "
                "order to count them in. Use a lifetime distribution on "
                "times from 0 up."
            )
        self.ever = float(self._ff(np.array([np.inf]))[0])
        if self.discrete:
            # Whole numbers: the first that has any probability
            m = 1
            while self.cdf(np.array([float(m)]))[0] <= 0 and m < 2**40:
                m *= 2
            some = self.cdf(np.arange(min(m, 2**20) + 1.0)) > 0
            self.start = float(np.argmax(some)) if some.any() else float(m)
            self.scale = 1.0
            return
        with np.errstate(all="ignore"):
            self.start = max(float(model.qf(0.0)), 0.0)
            scale = float(model.qf(0.5 * self.ever))
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError(
                f"The median of the {self.name} lifetime is {scale:g}, so "
                "its counts cannot be calculated; use "
                "method='simulation' in mcf."
            )
        self.scale = scale
        with np.errstate(all="ignore"):
            cuts = np.asarray(model.qf(_CUTS * self.ever), dtype=float)
        cuts = np.unique(np.r_[0.0, cuts[np.isfinite(cuts) & (cuts > 0)]])
        self._cuts = cuts
        parts = self._panel(cuts[:-1], cuts[1:])
        self._area = np.r_[0.0, np.cumsum(parts)]
        # The narrowest of the panels in the body, which cells have to be
        # well inside for a rule of few points to do in each
        self._narrow = float(
            np.min(np.diff(cuts)[np.diff(self.cdf(cuts)) > 0.01 * self.ever])
        )

    def _panel(self, a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
        """The integral of ``F`` over each ``(a, b)``."""
        u = a[:, None] + (b - a)[:, None] * _PANEL_X[None, :]
        F = self.cdf(u.ravel()).reshape(u.shape)
        out: npt.NDArray = (F @ _PANEL_W) * (b - a)
        return out

    def area(self, u: npt.NDArray) -> npt.NDArray:
        """The integral of ``F`` from 0 to each ``u``."""
        k = np.searchsorted(self._cuts, u, side="right") - 1
        out: npt.NDArray = self._area[k] + self.ever * (u - self._cuts[k])
        inside = k < self._cuts.size - 1
        k = k[inside]
        out[inside] = self._area[k] + self._panel(self._cuts[k], u[inside])
        return out

    def _ff(self, x: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            F = np.asarray(self.model.ff(x), dtype=float)
        if np.any(np.isnan(F)):
            raise ValueError(
                f"The {self.name} lifetime's ff is not a number at "
                f"x = {np.asarray(x)[np.isnan(F)][0]:g}, so the counts "
                "cannot be calculated; use method='simulation' in mcf."
            )
        return np.clip(F, 0.0, 1.0)

    def cdf(self, x: npt.NDArray) -> npt.NDArray:
        """``F(x)`` for ``x >= 0``."""
        if self.discrete:
            # (the package's discrete ff joins the whole numbers by a
            # smooth curve; the lifetime itself takes them only)
            x = np.floor(x * (1 + 1e-12))
        return self._ff(x)

    def infinite_after(self, r: float) -> float:
        """The time after which the expected count is infinite: ``inf``
        for ``r >= 1``, and where some gaps never end (each event is then
        the last with at least that probability); otherwise the earliest
        that the events can pile up, ``start / (1 - r)``."""
        if r >= 1 or self.ever < 1:
            return np.inf
        return self.start / (1.0 - r)

    def averages(self, stretch: float, h: float, n: int) -> npt.NDArray:
        """The average of ``F(y / stretch)`` over each of the ``n`` cells
        of width ``h``."""
        if h / stretch > 0.25 * self._narrow:
            edges = self.area(h / stretch * np.arange(n + 1))
            whole: npt.NDArray = np.diff(edges) * stretch / h
            return whole
        a = h * np.arange(1, n)
        u = (a[:, None] + h * _X[None, :]).ravel() / stretch
        out = np.empty(n)
        out[1:] = self.cdf(u).reshape(n - 1, _X.size) @ _W
        hi = 0.5 ** np.arange(_LEVELS)
        lo = 0.5 * hi
        u = (lo[:, None] + (hi - lo)[:, None] * _X[None, :]).ravel()
        first = self.cdf(u * h / stretch).reshape(_LEVELS, _X.size) @ _W
        out[0] = first @ (hi - lo)
        return out

    def weights(
        self, stretch: float, h: float, n: int
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``(w, end)``: the integral of ``G(x_i - y) dF(y / stretch)``
        over ``[0, x_i]`` is ``sum_{l < i} w[l] G[i - l] + end[i] G[0]``
        (``n + 1`` entries each)."""
        w = np.zeros(n + 1)
        if self.discrete:
            top = np.floor(n * h / stretch * (1 + 1e-12)) + 1
            m = np.arange(0.0, top + 1)
            mass = np.diff(self.cdf(m), prepend=0.0)
            cell = np.floor(stretch * m / h * (1 + 1e-12)).astype(int)
            near = cell <= n
            np.add.at(w, cell[near], mass[near])
            return w, w
        A = self.averages(stretch, h, n)
        at_zero = self.cdf(np.zeros(1))[0]
        w[0] = A[0]
        w[1:n] = np.diff(A)
        end = np.empty(n + 1)
        end[0] = at_zero
        nodes = self.cdf(h * np.arange(1, n + 1) / stretch)
        end[1:] = nodes - A
        return w, end


def _warn(what: str, change: float, cells: int, tol: float = TOL) -> None:
    from surpyval.utils.warnings import caller_stacklevel

    warnings.warn(
        f"The {what} did not settle to its accuracy ({tol:g}) within "
        f"{cells} grid cells: the last doubling changed it by up to "
        f"{change:.2g}, so take it as accurate to about that. The lifetime "
        "changes very fast for the time asked for (a steep shape, or whole "
        "numbers stretched by 1 + q); mcf's method='simulation' is the "
        "alternative for an expected count.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _level(x: float, scale: float) -> int:
    """The ``k`` of the grid that answers the time ``x``: the least with
    ``scale * 4**k >= x``."""
    k = int(np.ceil(np.log(x / scale) / np.log(_RATIO)))
    while scale * float(_RATIO) ** k < x:
        k += 1
    while scale * float(_RATIO) ** (k - 1) >= x:
        k -= 1
    return k


def _by_level(x: npt.NDArray, scale: float) -> dict[int, npt.NDArray]:
    """The positions of the (positive, finite) times ``x`` that each grid
    answers."""
    levels = np.array([_level(float(v), scale) for v in x], dtype=int)
    return {int(k): np.flatnonzero(levels == k) for k in np.unique(levels)}


def _apart(now: npt.NDArray, before: npt.NDArray) -> float:
    """The largest difference, relative where the value is above 1."""
    size = np.maximum(1.0, np.abs(now))
    return float(np.max(np.abs(now - before) / size, initial=0.0))


def _settle(
    solve: Callable[[int], Any],
    change: Callable[[Any, Any], float],
    what: str,
    tol: float = TOL,
) -> Any:
    """``solve(cells)`` with the cells doubled until ``change(now,
    before)`` is at most ``tol``."""
    cells = MIN_CELLS
    before = solve(cells)
    while True:
        cells *= 2
        now = solve(cells)
        moved = change(now, before)
        if moved <= tol:
            return now
        if 2 * cells > MAX_CELLS:
            _warn(what, moved, cells, tol)
            return now
        before = now


def _combined(fine: npt.NDArray, coarse: npt.NDArray) -> npt.NDArray:
    """The values at the coarse grid's nodes with the leading (second
    order) error of the two grids cancelled, kept non-decreasing."""
    at = fine[::2]
    out: npt.NDArray = np.maximum.accumulate(at + (at - coarse) / 3.0)
    return np.maximum(out, 0.0)


def _read(H: float, values: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
    """The non-decreasing function with ``values`` at even nodes from 0 to
    ``H``, at the times ``x``."""
    nodes = np.linspace(0.0, H, values.size)
    # (values that are 0 but for rounding overflow its ratios of slopes)
    with np.errstate(all="ignore"):
        out: npt.NDArray = PchipInterpolator(nodes, values)(x)
    return out


def _read_step(h: float, values: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
    """The step function with ``values`` at ``0, h, ...``, at ``x``."""
    cell = np.floor(x / h * (1 + 1e-12)).astype(int)
    out: npt.NDArray = values[np.minimum(cell, values.size - 1)]
    return out


# -- the expected count, r >= 1 ---------------------------------------------


def _march(
    life: Lifetime,
    r: float,
    H: float,
    n: int,
    before: npt.NDArray | None,
) -> npt.NDArray:
    """``M - F``, the expected number of events after the first, at the
    ``n + 1`` nodes of a grid ending at ``H``, from left to right;
    ``before`` is it on the grid ending at ``H / 4``, or ``None`` to start
    from 0."""
    h = H / n
    w, end = life.weights(1.0, h, n)
    M = np.zeros(n + 1)
    # G[j] = M(j h / r), kept back to front (G[j] at place n - j) so that
    # each sum is over two runs of memory
    back = np.zeros(n + 1)
    F = life.cdf(h * np.arange(n + 1))
    place = np.arange(n + 1) / r
    low = np.minimum(place.astype(int), np.arange(n + 1))
    share = place - low
    if life.discrete:
        low = np.floor(place * (1 + 1e-12)).astype(int)
        share = np.zeros(n + 1)
    M[0] = F[0] / (1.0 - F[0]) if F[0] < 1 else np.inf
    back[n] = M[0]
    start = 1
    if before is not None:
        start = n // _RATIO + 1
        M[:start] = F[:start] + _read(
            1.0, before, np.arange(start) * _RATIO / n
        )
        j = np.arange(1, start)
        back[n - j] = (1 - share[j]) * M[low[j]] + share[j] * M[
            np.minimum(low[j] + 1, n)
        ]
    for i in range(start, n + 1):
        rest = F[i] + np.dot(w[1:i], back[n - i + 1 : n]) + end[i] * M[0]
        k, s = low[i], share[i]
        # G[i] is known part + own * M[i]
        if k == i:
            known, own = 0.0, 1.0
        elif k == i - 1:
            known, own = (1 - s) * M[k], s
        else:
            known, own = (1 - s) * M[k] + s * M[k + 1], 0.0
        M[i] = (rest + w[0] * known) / (1.0 - w[0] * own)
        back[n - i] = known + own * M[i]
    return np.maximum.accumulate(np.maximum(M - F, 0.0))


def _expected_grid(
    life: Lifetime, r: float, k: int, before: npt.NDArray | None
) -> npt.NDArray:
    """``M - F`` on the grid ending at ``scale * 4**k``, settled."""
    H = life.scale * float(_RATIO) ** k

    kept = {MIN_CELLS // 2: _march(life, r, H, MIN_CELLS // 2, before)}

    def solve(n: int) -> npt.NDArray:
        kept[n] = _march(life, r, H, n, before)
        return _combined(kept[n], kept.pop(n // 2))

    def change(now: npt.NDArray, last: npt.NDArray) -> float:
        nodes = np.linspace(0.25, 1.0, 3 * ((now.size - 1) // 4) + 1)
        return _apart(now[-nodes.size :], _read(1.0, last, nodes))

    out: npt.NDArray = _settle(solve, change, "expected count")
    return out


def _expected_forward(life: Lifetime, r: float, x: npt.NDArray) -> npt.NDArray:
    """``M`` at the positive finite times ``x``, for ``r >= 1`` and a
    continuous lifetime."""
    out = np.empty(x.size)
    groups = _by_level(x, life.scale)
    M: npt.NDArray | None = None
    for k in range(min(0, min(groups)), max(groups) + 1):
        if k < 0 and k not in groups:
            continue
        if k <= 0:
            # A start of its own; past its quarter, no lower than the end
            # of the grid below
            M = _expected_grid(life, r, k, None)
            below = float(_expected_grid(life, r, k - 1, None)[-1])
            quarter = (M.size - 1) // _RATIO
            M[quarter:] = np.maximum(M[quarter:], below)
        else:
            M = _expected_grid(life, r, k, M)
        if k in groups:
            at = groups[k]
            H = life.scale * float(_RATIO) ** k
            out[at] = life.cdf(x[at]) + _read(H, M, x[at])
    return out


def _expected_whole(life: Lifetime, x: npt.NDArray) -> npt.NDArray:
    """``M`` for a discrete lifetime with ``r = 1``: exact on the whole
    numbers."""
    n = int(np.floor(x.max() * (1 + 1e-12)))
    if n < 1:
        F0 = float(life.cdf(np.zeros(1))[0])
        return np.full(x.size, F0 / (1.0 - F0))
    later = _march(life, 1.0, float(n), n, None)
    return life.cdf(x) + _read_step(1.0, later, x)


# -- the time of event n, any r > 0 -----------------------------------------


def _times(life: Lifetime, r: float, h: float, n: int) -> Any:
    """``F_1, F_2, ...`` at the ``n + 1`` nodes, one at a time."""
    size = next_fast_len(2 * n + 2, real=True)
    F = life.cdf(h * np.arange(n + 1))
    k = 1
    while True:
        yield F
        if k == 1 or r != 1:
            w, end = life.weights(r**k, h, n)
            w_hat = rfft(w, size)
        new = irfft(w_hat * rfft(F, size), size)[: n + 1]
        # (the last weight of each sum is end's, not w's)
        new += (end - w) * F[0]
        # A CDF, and no more likely by any time than the event before
        F = np.minimum(np.clip(np.maximum.accumulate(new), 0.0, 1.0), F)
        k += 1


def _table(
    life: Lifetime, r: float, H: float, n: int, x: float, top: int | None
) -> npt.NDArray:
    """``P(N(x) >= k)`` for ``k = 0, 1, 2, ...`` from grids of ``n`` and
    ``n / 2`` cells ending at ``H``. It ends where the rest is negligible;
    its last value is then the probability of infinitely many events, 0
    unless they can pile up by ``x``. ``top`` ends it at that many events
    instead.
    """
    at = np.array([x])
    table = [1.0, float(life.cdf(at)[0])]
    grids = [_times(life, r, H / n, n)]
    if not life.discrete:
        grids.append(_times(life, r, 2 * H / n, n // 2))
    before, moved = [next(g) for g in grids], np.inf
    piles_up = x > life.infinite_after(r)
    while table[-1] >= _NEGLIGIBLE and top != len(table) - 1:
        if len(table) > MAX_EVENTS:
            raise ValueError(
                f"More than {MAX_EVENTS} events are likely by {x:g}, too "
                "many to follow one at a time. Ask for a shorter time, or "
                "for the expected number alone, mcf(x)."
            )
        now = [next(g) for g in grids]
        if life.discrete:
            table.append(float(_read_step(H / n, now[0], at)[0]))
        else:
            F = np.minimum(_combined(now[0], now[1]), 1.0)
            table.append(min(float(_read(H, F, at)[0]), table[-1]))
        if r < 1:
            # Every F_n falls to its limit by a constant factor an event,
            # in the end: stop once what is left to fall is negligible,
            # over the whole grid, and leave it out of the limit
            fall = float(np.max(before[0] - now[0]))
            if fall < _NEGLIGIBLE:
                # (0 where they cannot pile up: a coarse grid's gaps, rounded
                # down, may never add up to x)
                table.append(table[-1] if piles_up else 0.0)
                return np.array(table)
            ratio = fall / moved if np.isfinite(moved) else 1.0
            left = fall * ratio
            if piles_up and ratio < 1 and left < _REST * (1 - ratio):
                last = (table[-2] - table[-1]) * ratio / (1 - ratio)
                table.append(max(table[-1] - last, 0.0))
                return np.array(table)
            moved = fall
        before = now
    if top is None:
        table[-1] = 0.0
    return np.array(table)


def at_least(
    life: Lifetime, r: float, x: float, top: int | None = None
) -> npt.NDArray:
    """``P(N(x) >= k)`` for ``k = 0, 1, 2, ...`` at one positive, finite
    time ``x`` (see :func:`_table`). Each time is settled by itself, so
    its answer does not depend on the others asked for."""
    H = life.scale * float(_RATIO) ** _level(x, life.scale)

    def change(now: npt.NDArray, last: npt.NDArray) -> float:
        size = max(now.size, last.size)
        a, b = (np.pad(t, (0, size - t.size), "edge") for t in (now, last))
        moved = _apart(a, b)
        if top is None and a[-1] == b[-1] == 0:
            # (and the expected number, their sum)
            total = a[1:].sum(keepdims=True), b[1:].sum(keepdims=True)
            moved = max(moved, _apart(*total))
        return moved

    out: npt.NDArray = _settle(
        lambda n: _table(life, r, H, n, x, top),
        change,
        "distribution of the number of events",
    )
    return out


def expected_count(life: Lifetime, r: float, x: npt.NDArray) -> npt.NDArray:
    """``M(x)``, the expected number of events by each time of the 1-D
    ``x`` (``nan`` where it is ``nan``, 0 before 0). The caller has
    refused the times after ``life.infinite_after(r)``."""
    out = np.where(np.isnan(x), np.nan, 0.0)
    if np.any(x >= 0):
        F0 = float(life.cdf(np.zeros(1))[0])
        out[x >= 0] = F0 / (1.0 - F0) if F0 < 1 else np.inf
    ever = life.ever
    out[np.isposinf(x)] = ever / (1.0 - ever) if ever < 1 else np.inf
    at = (x > 0) & np.isfinite(x)
    if np.any(at):
        if life.discrete and r == 1:
            out[at] = _expected_whole(life, x[at])
        elif r >= 1 and not life.discrete:
            out[at] = _expected_forward(life, r, x[at])
        else:
            # The sum of the F_n, where it is finite
            out[at] = [at_least(life, r, float(v))[1:].sum() for v in x[at]]
    return out


class Numbers:
    """The chance of each number of events of a new unit as a function of the
    time, ``P(N(z) >= 1, 2, ...)``, for ``r < 1`` and a continuous lifetime:
    whole grids of the ``F_n``, each kept once found, for averages over many
    times."""

    #: The largest change of a probability on doubling the cells, and the
    #: most cells; past them it is good to ``NEAR``, or given up.
    TOL, CELLS, NEAR = 1e-6, 2**12, 1e-4
    #: A chance that is taken as none, or as all.
    NONE = 1e-9

    def __init__(self, life: Lifetime, r: float) -> None:
        self.life, self.r = life, r
        self._grids: dict[int, npt.NDArray] = {}
        #: The first grid by whose start infinitely many are certain.
        self._certain: float = np.inf

    def _rows(self, H: float, n: int) -> npt.NDArray:
        """``F_1, F_2, ...`` (rows) at the even nodes from 0 to ``H``, the
        last row their limit, the chance of infinitely many."""
        grids = [
            _times(self.life, self.r, H / n, n),
            _times(self.life, self.r, 2 * H / n, n // 2),
        ]
        piles_up = H > self.life.infinite_after(self.r)
        rows: list[npt.NDArray] = []
        moved = np.inf
        while True:
            now = np.minimum(_combined(next(grids[0]), next(grids[1])), 1.0)
            rows.append(now if not rows else np.minimum(now, rows[-1]))
            if rows[-1][-1] <= self.NONE or len(rows) > MAX_EVENTS:
                break
            if len(rows) == 1:
                continue
            step = rows[-2] - rows[-1]
            fall = float(step.max())
            ratio = fall / moved if np.isfinite(moved) else 1.0
            if piles_up and (
                fall <= self.NONE
                or (ratio < 1 and fall * ratio < _REST * (1 - ratio))
            ):
                rest = step * ratio / (1 - ratio) if ratio < 1 else 0.0
                rows.append(np.maximum(rows[-1] - rest, 0.0))
                return np.array(rows)
            moved = fall
        if len(rows) > MAX_EVENTS:
            raise ValueError("too many events to follow one at a time")
        rows.append(np.zeros(rows[-1].size))
        return np.array(rows)

    def _grid(self, k: int) -> npt.NDArray:
        """The rows on the grid that ends at ``scale * 4**k``, settled."""
        found = self._grids.get(k)
        if found is not None:
            return found
        H = self.life.scale * float(_RATIO) ** k
        cells = MIN_CELLS
        last = self._rows(H, cells)
        while True:
            cells *= 2
            now = self._rows(H, cells)
            size = max(len(now), len(last))
            a, b = (
                np.pad(t, ((0, size - len(t)), (0, 0)), "edge")
                for t in (now[:, ::2], last)
            )
            # (what is nearer to 0 is for the grids below)
            moved = float(np.abs(a - b)[:, cells // 16 :].max())
            if moved <= self.TOL:
                break
            if 2 * cells > self.CELLS:
                if moved <= self.NEAR:
                    break
                raise ValueError("the chances did not settle")
            last = now
        self._grids[k] = now
        return now

    def average(self, z: npt.NDArray, w: npt.NDArray) -> npt.NDArray:
        """The sum of ``w`` times the chance of at least 1, 2, ... events by
        the times ``z``; the last, of infinitely many."""
        out = np.zeros(1)
        some = z > 0
        z, w = z[some], w[some]
        k = np.ceil(np.log(z / self.life.scale) / np.log(_RATIO)).astype(int)
        for j in np.unique(k):
            at, mass = z[k == j], w[k == j]
            if j >= self._certain:
                out = out + mass.sum()
                continue
            rows = self._grid(int(j))
            n = rows.shape[1] - 1
            if rows[-1][n // _RATIO] >= 1.0 - self.NONE:
                self._certain = min(self._certain, int(j))
            # Cubic between the nodes: the weights each of them has in all.
            x = at / (self.life.scale * float(_RATIO) ** int(j)) * n
            low = np.clip(x.astype(int), 1, n - 2)
            s = x - low
            each = (
                -s * (s - 1) * (s - 2) / 6,
                (s + 1) * (s - 1) * (s - 2) / 2,
                -(s + 1) * s * (s - 2) / 2,
                (s + 1) * s * (s - 1) / 6,
            )
            nodes = np.zeros(n + 1)
            for step, share in enumerate(each):
                nodes += np.bincount(low - 1 + step, mass * share, n + 1)
            more = rows @ nodes
            size = max(len(out), len(more))
            out = np.r_[out, np.full(size - len(out), out[-1])]
            out[: len(more)] += more
            out[len(more) :] += more[-1]
        return out


# -- the time the events pile up at, r < 1 ----------------------------------


class PileUp:
    """The distribution of ``S_inf``, the total of every gap, for
    ``r < 1`` and a lifetime that always ends: the limit of ``F_n``.

    The gaps after event ``n`` add up to ``r**n`` times another ``S_inf``,
    so ``F_n`` nears its limit by a constant factor an event. The
    remainder is taken from the last two steps once it is below ``REST``;
    what that leaves out is about its square."""

    #: The remainder at which the limit is taken from the last steps.
    REST = 3e-3
    #: The largest change of a probability on doubling the cells.
    TOL = 1e-4
    #: The most events followed: a ``q`` nearer 0 than about 0.001 needs
    #: more, and is given up.
    EVENTS = 6_000

    def __init__(self, life: Lifetime, r: float) -> None:
        self.life, self.r = life, r
        self._grids: dict[int, npt.NDArray] = {}

    def _limit(self, h: float, n: int) -> npt.NDArray:
        before, moved = np.ones(n + 1), np.inf
        for F in _times(self.life, self.r, h, n):
            fall = before - F
            size = float(fall.max())
            ratio = size / moved if np.isfinite(moved) else 1.0
            if ratio < 1 and size * ratio / (1 - ratio) < self.REST:
                out: npt.NDArray = F - fall * ratio / (1 - ratio)
                return np.maximum.accumulate(np.clip(out, 0, 1))
            before, moved = F, size
        raise AssertionError("unreachable")  # pragma: no cover

    def _grid(self, k: int) -> npt.NDArray:
        """The CDF at even nodes from 0 to ``scale * 4**k``."""
        if k not in self._grids:
            H = self.life.scale * float(_RATIO) ** k

            def solve(n: int) -> npt.NDArray:
                fine = self._limit(H / n, n)
                coarse = self._limit(2 * H / n, n // 2)
                return np.minimum(_combined(fine, coarse), 1.0)

            def change(now: npt.NDArray, last: npt.NDArray) -> float:
                nodes = np.linspace(0.0, 1.0, now.size)
                return _apart(now, _read(1.0, last, nodes))

            self._grids[k] = _settle(
                solve, change, "pile-up time's distribution", self.TOL
            )
        return self._grids[k]

    @property
    def available(self) -> bool:
        """Whether few enough events are needed to find it."""
        return bool(
            -np.log(self.REST * (1 - self.r)) < -self.EVENTS * np.log(self.r)
        )

    def ff(self, x: float) -> float:
        """``P(S_inf <= x)``."""
        if not self.available:
            return np.nan
        if not 0 < x < np.inf:
            return float(x > 0)
        k = _level(x, self.life.scale)
        H = self.life.scale * float(_RATIO) ** k
        return float(_read(H, self._grid(k), np.array([x]))[0])

    def qf(self, p: float) -> float:
        """The time by which ``S_inf`` has passed with probability
        ``p``."""
        if not self.available:
            return np.nan
        k = _level(self.life.scale / (1 - self.r), self.life.scale)
        while self._grid(k)[-1] < p:
            k += 1
        while self._grid(k - 1)[-1] >= p:
            k -= 1
        F = self._grid(k)
        fine = np.linspace(0.0, 1.0, 8 * (F.size - 1) + 1)
        at = _read(1.0, F, fine)
        i = int(np.searchsorted(at, p))
        low, high = at[i - 1], at[i]
        share = (p - low) / (high - low)
        H = self.life.scale * float(_RATIO) ** k
        return float(H * (fine[i - 1] + share * (fine[i] - fine[i - 1])))
