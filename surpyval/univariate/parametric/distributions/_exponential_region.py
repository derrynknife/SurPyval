"""The likelihood-ratio region of an Exponential with an offset on truncated
lives, worked out from its formula (#2043).

With the offset ``g`` and the rate ``r``, a unit seen from its entry ``tl``
to its exit ``tr`` has its life in the window from ``a = max(tl, g)`` to
``tr``, and by the lack of memory only the times since ``a`` count. The
log-likelihood is::

    d log r  -  r E(g)
      -  sum log(1 - exp(-r (tr - a)))       over the units with an exit
      +  sum log(1 - exp(-r (end - start)))  over the lives known to be in
                                             an interval that ends

with ``d`` the number of exact lives, and ``E(g)`` the time from ``a`` to
the life, or to the start of its interval, in all.

Two things follow, and the shared searches met both in silence:

- **It does not depend on the offset below the least entry time.** Where the
  level allows one offset there it allows them all, and what falls with the
  offset (a quantile, the mean, ``sf``) has no lower end. The search stopped
  on the way, at about -3e7 or, from a fit near the first life, beside it.
- **It has a kink at every entry time,** where a search can stop.

At a given offset it has one peak in the rate, so the rates that the level
allows are those between two roots. Every end of a bound is then an extreme
over the offset alone. It is looked for between each entry time and the
next, and on the part below them all by its limit there.

With zero inflation, and every window opening after 0 (or none), the
likelihood is this one times that of the share at 0, and the extremes are
over that share as well (``ZeroInflatedRegion``). A limited share, with an
end to every window, is in no part of the likelihood, and any goes with the
rates and offsets that the lives allow (``LimitedShareRegion``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize_scalar

from surpyval.utils.warnings import caller_stacklevel

#: Where the offsets between two kinks are looked at, as shares of the way.
#: The ones right beside a kink tell the slope there, and so whether there is
#: a peak before the next. At most how many offsets that makes, and how often
#: the part round each peak among them is cut again, into how many.
_SHARES = np.array([0, 1e-4, 1 / 16, *np.arange(1, 8) / 8, 15 / 16, 1 - 1e-4])
_OFFSETS = 1000
_ZOOMS, _ZOOM = 8, 13
#: ... and how many terms of the likelihood that may come to, all told.
_TERMS = 300_000
#: The logs of the rates searched, about that of one over the mean time:
#: a rate at the lower one is 0.
_LOW, _HIGH = -36.0, 40.0
#: How far, relative to it, the log-likelihood here may be from the fit's.
_SAME = 1e-7
#: The two ends of a range, the least and the greatest.
_BOTH = (-1.0, 1.0)
#: How many shares of zeros are looked at before the best is refined.
_SHARES_OF_ZEROS = 17


def _log1mexp(z: npt.NDArray) -> npt.NDArray:
    """``log(1 - exp(-z))``, minus infinity where ``z`` is not positive."""
    z = np.maximum(z, 0.0)
    return np.where(
        z > 0.7, np.log1p(-np.exp(-np.maximum(z, 0.7))), np.log(-np.expm1(-z))
    )


def _fallen(z: npt.NDArray) -> npt.NDArray:
    """``1 - z / (exp(z) - 1)``, how far the slope of ``log(1 - exp(-z))``
    in ``log z`` is below its 1 at 0."""
    z = np.clip(z, 0.0, 700.0)
    near = z / 2.0 - z**2 / 12.0 + z**4 / 720.0
    big = np.maximum(z, 1e-2)
    return np.where(z < 1e-2, near, 1.0 - big / np.expm1(big))


def _summits(
    f: Callable, g: npt.NDArray, height: npt.NDArray, drop: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The peaks of ``f`` between the offsets ``g``, where it is ``height``:
    the best offset found at each and its height, for those that can come
    within ``drop`` of the greatest."""
    padded = np.concatenate([[-np.inf], height, [-np.inf]])
    # (the first offset of a level stretch stands for it)
    k = np.flatnonzero((height > padded[:-2]) & (height >= padded[2:]))
    at, best = g[k], height[k]
    low, high = g[np.maximum(k - 1, 0)], g[np.minimum(k + 1, len(g) - 1)]
    # How much higher the peak can be: on each side, by no more than the
    # slope on the other goes on to
    wide = np.concatenate([[1.0], np.diff(g), [1.0]])
    left, right = wide[k], wide[k + 1]
    rise = np.maximum(
        (best - padded[k]) / left * right,
        (best - padded[k + 2]) / right * left,
    )
    for _ in range(_ZOOMS):
        go = rise > 1e-11 * np.abs(best)
        go &= best + rise >= best.max(initial=-np.inf) - drop
        go = np.flatnonzero(go)
        if not go.size:
            break
        near = np.linspace(low[go], high[go], _ZOOM, axis=1)
        here = f(near.ravel()).reshape(near.shape)
        j = np.argmax(here, axis=1)
        row = np.arange(len(go))
        low[go] = near[row, np.maximum(j - 1, 0)]
        high[go] = near[row, np.minimum(j + 1, _ZOOM - 1)]
        top = here[row, j]
        better = top > best[go]
        at[go] = np.where(better, near[row, j], at[go])
        best[go] = np.where(better, top, best[go])
        # (from the point beyond it at an end of the part)
        i = np.clip(j, 1, _ZOOM - 2)
        a, b, c = here[row, i - 1], here[row, i], here[row, i + 1]
        more = b + np.maximum(b - a, b - c) - top
        rise[go] = np.where(np.isnan(more), np.inf, more)
    return at, best


def _closer(g: npt.NDArray, *parts: npt.NDArray) -> npt.NDArray:
    """The offsets ``g`` with those of ``_SHARES`` between the first and the
    last of each of the ``parts``."""
    more = [p[0] + (p[-1] - p[0]) * _SHARES for p in parts if len(p) > 1]
    return np.unique(np.concatenate([g, *more]))


def _crossing(f: Callable, low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
    """Where ``f`` crosses 0 between ``low`` and ``high``, one for one: by
    the Illinois rule, and by halves where that is slow. Where it has one
    sign at both, the end at which it is nearer to 0. The value is on the
    side of ``low``."""
    a, b = low.copy(), high.copy()
    fa, fb = f(a), f(b)
    none = np.sign(fa) == np.sign(fb)
    b = np.where(none, np.where(np.abs(fa) <= np.abs(fb), a, b), b)
    a = np.where(none, b, a)
    last = np.zeros(a.shape)
    for k in range(80):
        if not (np.abs(b - a) > 1e-14 * np.maximum(1.0, np.abs(a))).any():
            break
        with np.errstate(all="ignore"):
            at = b - fb * (b - a) / (fb - fa)
        middle = (a + b) / 2.0
        inside = (at - a) * (at - b) < 0
        at = np.where(inside & (k % 4 != 3), at, middle)
        value = f(at)
        with_a = np.sign(value) == np.sign(fa)
        fb = np.where(with_a & (last > 0), fb / 2.0, fb)
        fa = np.where(~with_a & (last < 0), fa / 2.0, fa)
        a, fa = np.where(with_a, at, a), np.where(with_a, value, fa)
        b, fb = np.where(with_a, b, at), np.where(with_a, fb, value)
        last = np.where(with_a, 1.0, -1.0)
    return a


def _total_above(at: npt.NDArray, n: npt.NDArray) -> Callable:
    """The function of ``g`` that is the sum of ``n * max(at - g, 0)``."""
    order = np.argsort(at)
    at, n = at[order], n[order]
    count = np.append(np.cumsum(n[::-1])[::-1], 0.0)
    total = np.append(np.cumsum((n * at)[::-1])[::-1], 0.0)

    def above(g: npt.NDArray) -> npt.NDArray:
        k = np.searchsorted(at, g, side="right")
        return total[k] - g * count[k]

    return above


def _merged(*columns: npt.NDArray) -> tuple[npt.NDArray, ...]:
    """The rows of ``columns`` that differ, the last of them (counts) added
    up over the same ones."""
    rows, which = np.unique(
        np.column_stack(columns[:-1]), axis=0, return_inverse=True
    )
    n = np.bincount(np.ravel(which), weights=columns[-1], minlength=len(rows))
    return (*rows.T, n)


class OffsetRegion:
    """The offsets and rates that a level allows (the module's docstring),
    for the lives ``x``, ``c``, ``n`` and ``t`` of a ``SurpyvalData``. All
    times are held from the first life or interval's end, ``self.top``."""

    def __init__(self, data: Any) -> None:
        x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
        n = np.asarray(data.n, dtype=float)
        first, last = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
        entry, leave = np.asarray(data.t, dtype=float).T
        # The interval of each life: [first, last] exact, or up to the exit
        # where it is censored, or from the entry
        last = np.where(c == 1, leave, np.minimum(last, leave))
        start = np.where(c == -1, entry, first)
        #: The offsets go up to the first exact life, and to the first end
        #: of an interval, which none reaches
        self.top = float(np.min(last[c != 1], initial=np.inf))
        self.reached = bool(np.any((c == 0) & (last == self.top)))
        entry, leave = entry - self.top, leave - self.top
        start, last = start - self.top, last - self.top
        self.entry = entry
        self.exact = float(n[c == 0].sum())
        # (a start at the entry itself is no time, and is left out: near the
        # end of an interval the rate is so great that rounding would count)
        since = np.isfinite(start) & (start != entry)
        starts = _total_above(start[since], n[since])
        both = np.isfinite(entry) & since
        entries = _total_above(entry[both], n[both])
        self.exposure = lambda g: starts(g) - entries(g)
        ends = np.isfinite(leave)
        self.windows = _merged(entry[ends], leave[ends], n[ends])
        held = (c != 0) & np.isfinite(last)
        self.intervals = _merged(start[held], last[held], entry[held], n[held])
        kinks = np.concatenate([entry, start[c != 0], [0.0]])
        kinks = np.unique(kinks[np.isfinite(kinks) & (kinks <= 0)])
        self.kinks = kinks
        #: The entry time below which the offset does not count
        lowest = float(entry.min())
        self.flat = lowest if np.isfinite(lowest) and lowest < 0 else None
        self.scale = float(np.log(n.sum() / max(self._time(), 1e-300)))
        #: The log-likelihood of the fit, the greatest where it is greater
        #: than what is found here (``offset_region``)
        self.fitted = -np.inf
        #: The hazard ratio of the units to the model's, known, and the log
        #: of the rate where that is held; ``r`` is the units' own rate
        self.hr = 1.0
        self.held: float | None = None
        #: The one offset there is, of a model with none to fit
        self.only: npt.NDArray | None = None
        self._within: dict[float, Any] = {}
        self._peaks: dict[bytes, tuple[npt.NDArray, npt.NDArray]] = {}

    def _time(self) -> float:
        low = self.flat if self.flat is not None else self.kinks.min()
        size = float(self.exposure(np.array([min(low, 0.0)]))[0])
        width = self.windows[1].max(initial=0.0) - min(low, 0.0)
        return size if size > 0 else max(width, 1e-300)

    def _widths(self, g: npt.NDArray) -> tuple[npt.NDArray, ...]:
        """At the offsets ``g``: the exposure, and the width of each window
        and of each interval in it."""
        entry, leave, _ = self.windows
        windows = leave - np.maximum(entry, g[:, None])
        start, last, entry, _ = self.intervals
        intervals = last - np.maximum(start, np.maximum(entry, g[:, None]))
        return self.exposure(g), windows, intervals

    def _height(self, at: tuple, u: npt.NDArray) -> npt.NDArray:
        """The log-likelihood at the logs ``u`` of the rates, at the offsets
        that the widths ``at`` (``_widths``) are of."""
        r = np.exp(u)
        out = self.exact * u - r * at[0]
        if at[1].size:
            out = out - _log1mexp(r[:, None] * at[1]) @ self.windows[-1]
        if at[2].size:
            out = out + _log1mexp(r[:, None] * at[2]) @ self.intervals[-1]
        return np.where(np.isnan(out), -np.inf, out)

    def _slope(self, at: tuple, u: npt.NDArray) -> npt.NDArray:
        """The derivative of ``_height`` in ``u``. Its terms at a rate of 0
        are counted first: where they come to 0 the rest says which way the
        likelihood goes there, and was lost in their rounding."""
        r = np.exp(u)
        n_windows, n_intervals = self.windows[-1], self.intervals[-1]
        count = self.exact - n_windows.sum() + n_intervals.sum()
        out = count - r * at[0]
        if at[1].size:
            out = out + _fallen(r[:, None] * at[1]) @ n_windows
        if at[2].size:
            out = out - _fallen(r[:, None] * at[2]) @ n_intervals
        return out

    def log_lik(self, g: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
        """The log-likelihood at the offsets ``g`` and the logs ``u`` of the
        rates, one for one."""
        return self._height(self._widths(g), u)

    def peak(self, g: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The log of the best rate at each offset, and its log-likelihood,
        kept."""
        key = g.tobytes()
        if key not in self._peaks:
            at = self._widths(g)
            low = np.full(g.shape, self.scale + _LOW)
            high = np.full(g.shape, self.scale + _HIGH)
            if self.held is not None:
                u = np.full(g.shape, self.held)
            elif at[1].size or at[2].size:
                u = _crossing(lambda u: self._slope(at, u), low, high)
            else:
                u = np.clip(np.log(self.exact / at[0]), low, high)
            self._peaks[key] = u, self._height(at, u)
        return self._peaks[key]

    def rates(
        self, g: npt.NDArray, least: float
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The least and the greatest rate at each offset with a
        log-likelihood of ``least`` or more; ``nan`` where there is none."""
        best, top = self.peak(g)
        at = self._widths(g)
        allowed = top >= least
        if self.held is not None:
            rate = np.where(allowed, np.exp(best), np.nan)
            return rate, rate

        def over(u: npt.NDArray) -> npt.NDArray:
            # (held to a finite number, for the straight lines)
            return np.maximum(self._height(at, u) - least, -1e6)

        ends = []
        for side, end in ((-1.0, _LOW), (1.0, _HIGH)):
            out = np.full(g.shape, self.scale + end)
            out = side * np.maximum(side * out, side * best)
            out = np.where(allowed, out, best)
            whole = over(out) >= 0
            found = _crossing(over, best, np.where(whole, best, out))
            ends.append(np.exp(np.where(whole, out, found)))
            if side < 0:
                ends[0] = np.where(whole & allowed, 0.0, ends[0])
        return (
            np.where(allowed, ends[0], np.nan),
            np.where(allowed, ends[1], np.nan),
        )

    def offsets(self) -> npt.NDArray:
        """The offsets looked at, up to 0, the greatest: each kink, and
        those between it and the next."""
        kinks = self.kinks
        terms = self.windows[-1].size + self.intervals[-1].size
        most = min(_OFFSETS, max(_TERMS // max(terms, 1), 20 * len(_SHARES)))
        most = most // len(_SHARES)
        if len(kinks) > most:
            pick = np.linspace(0, len(kinks) - 1, most).round().astype(int)
            kinks = kinks[np.unique(pick)]
        if self.flat is None:
            # (no end below: on by doubled steps)
            span = max(-kinks.min(), np.exp(-self.scale))
            kinks = np.append(-span * 2.0 ** np.arange(40, -1, -1), kinks)
            kinks = np.unique(kinks)
        between = kinks[:-1, None] + np.diff(kinks)[:, None] * _SHARES
        g = np.append(between.ravel(), kinks[-1])
        if not self.reached and len(kinks) > 1:
            # Up to an end that is not reached
            step = kinks[-1] - kinks[-2]
            near = kinks[-1] - step * 0.5 ** np.arange(5, 40)
            g = np.unique(np.append(g[:-1], near))
        return g

    def within(self, drop: float) -> tuple[list[npt.NDArray], float] | None:
        """The offsets looked at that a drop of ``drop`` from the greatest
        log-likelihood allows, with the ends of their range: the ones joined
        to the best of them first, then every other piece (lives known only
        to be in an interval can make some); and the least log-likelihood
        allowed. Kept."""
        if drop not in self._within:
            self._within[drop] = self._pieces(drop)
        return self._within[drop]

    def _pieces(self, drop: float) -> tuple[list[npt.NDArray], float] | None:
        if self.only is not None:
            most = float(self.peak(self.only)[1][0])
            self.best = most, float(self.only[0])
            return [self.only], max(most, self.fitted) - drop
        g = self.offsets()
        height = self.peak(g)[1]
        # (each piece of the region has a peak: every one is looked for)
        peaks = _summits(lambda g: self.peak(g)[1], g, height, drop)[0]
        if not peaks.size:
            return None
        g = np.unique(np.append(g, peaks))
        height = self.peak(g)[1]
        k = int(np.argmax(height))
        #: The greatest log-likelihood found, and its offset
        self.best = float(height[k]), float(g[k])
        least = float(max(height[k], self.fitted) - drop)
        inside = np.concatenate([[False], height >= least, [False]])
        # (the first offset of each piece, and the one after its last)
        starts = np.flatnonzero(inside[1:] & ~inside[:-1])
        stops = np.flatnonzero(inside[:-1] & ~inside[1:])
        pieces: list[npt.NDArray] = []
        for first, stop in zip(starts, stops):
            ends = []
            if first > 0:
                ends.append(self._end(g[first], g[first - 1], least))
            if stop < len(g):
                ends.append(self._end(g[stop - 1], g[stop], least))
            piece = np.unique(np.append(g[first:stop], ends))
            # (its ends are where the rates close in: closer there as well)
            piece = _closer(piece, piece[:2], piece[-2:])
            pieces.insert(0 if first <= k < stop else len(pieces), piece)
        return (pieces, least) if inside[k + 1] else None

    def _end(self, into: float, out: float, least: float) -> float:
        """The end of a piece between the offsets ``into``, in it, and
        ``out``, not."""
        for _ in range(60):
            middle = (into + out) / 2.0
            if self.peak(np.array([middle]))[1][0] >= least:
                into = middle
            else:
                out = middle
        return into

    def to_the_top(self, piece: npt.NDArray) -> bool:
        """Whether ``piece`` goes on to the end of an interval, which no
        offset reaches: the rate is then without end, the time from the
        offset to the end coming to 0 as fast."""
        return not self.reached and bool(piece[-1] == self.offsets()[-1])


class ZeroInflatedRegion:
    """The region of a model with a share ``f0`` of zeros beside the lives.

    A unit whose window opens after 0 has ``1 - f0`` in its likelihood and
    in its window's probability alike, so the share is only in that of the
    zeros and of the units with no window. The log-likelihood is ``lives``'s
    (an ``OffsetRegion``, of the offset and the rate) plus::

        zeros * log(f0)  +  whole * log(1 - f0)

    with ``whole`` the number of units with no window that are not zeros.
    What a share leaves of the drop that the level allows is the lives'."""

    def __init__(
        self, lives: OffsetRegion, zeros: float, whole: float
    ) -> None:
        self.lives, self.zeros, self.whole = lives, zeros, whole
        self.held: float | None = None
        n = zeros + whole
        #: The best share (any will do where nothing depends on it)
        self.share = zeros / n if n > 0 else 0.0
        self.within = lives.within

    def log_share(self, f0: float) -> float:
        """The part of the log-likelihood that is the share's."""
        out = self.zeros * np.log(f0) if self.zeros else 0.0
        return float(out + (self.whole * np.log1p(-f0) if self.whole else 0))

    def shares(self, drop: float) -> tuple[float, float]:
        """The least and the greatest share that ``drop`` allows."""
        if self.held is not None:
            return self.held, self.held
        least = self.log_share(self.share) - drop

        def over(f0: float) -> float:
            return self.log_share(f0) - least

        low, high = 0.0, 1.0
        if self.zeros:
            # (the other term is no more than 0)
            low = float(np.exp(least / self.zeros))
        if self.whole:
            high = float(-np.expm1(least / self.whole))
        if self.zeros and self.whole:
            low = brentq(over, low, self.share, xtol=1e-15)
            high = brentq(over, self.share, high, xtol=1e-15)
        return low, high

    def bounds(
        self, kind: str, at: Any, drop: float
    ) -> tuple[float, float] | None:
        """``bounds`` for this region; ``None`` too before 0, where the
        zeros are still to come, and for lives in more than one piece."""
        if at is not None and np.isnan(float(at)):
            return np.nan, np.nan
        timed = kind in ("sf", "ff", "Hf", "hf", "df", "mrl")
        if timed and (at < 0 or (at == 0 and kind in ("hf", "df"))):
            return None
        if kind == "f0":
            return self.shares(drop)
        if kind in ("gamma", "failure_rate", "hf", "mrl"):
            # (the lives' alone, and the best share leaves them the most)
            return bounds(self.lives, kind, at, drop)
        if kind not in ("sf", "ff", "Hf", "df", "mean", "qf"):
            return None
        allowed = self.lives.within(drop)
        if allowed is None or len(allowed[0]) > 1:
            return None
        if kind == "qf" and not 0 <= float(at) < 1:
            return None
        low, high = self.shares(drop)
        # The quantile is 0 up to the share, and jumps there to the lives'
        parts = [(low, high, False)]
        if kind == "qf":
            p, parts = float(at), []
            if low < p or low == p == 0.0:
                parts.append((low, min(p, high), True))
            if high >= p:
                parts.append((max(low, p), high, False))
        offsets = allowed[0][0]
        found = [self._over(kind, at, drop, part, offsets) for part in parts]
        return min(one[0] for one in found), max(one[1] for one in found)

    def _over(
        self,
        kind: str,
        at: Any,
        drop: float,
        part: tuple[float, float, bool],
        offsets: npt.NDArray,
    ) -> tuple[float, float]:
        """``bounds`` over the shares from ``part[0]`` to ``part[1]``, and
        the ``offsets`` of the lives' region."""
        low, high, past = part
        best = self.log_share(self.share) if self.held is None else 0.0

        def ends(f0: float, sides: tuple[float, ...] = _BOTH) -> npt.NDArray:
            if f0 >= 1.0:
                # (the share's limit: every unit is a zero)
                full = {"ff": 1.0, "Hf": np.inf}.get(kind, 0.0)
                return np.array([full, full])
            left = drop
            if self.held is None:
                left -= best - self.log_share(f0)
            left = max(left, 0.0)
            return self._at_share(kind, at, f0, left, past, sides)

        grid = self._grid(kind, at, drop, low, high, offsets)
        values = np.array([ends(f0) for f0 in grid])
        # (the lives keep what they find: of the grid alone, not of the
        # shares on the way to each end, which are never asked for again)
        kept = dict(self.lives._within), dict(self.lives._peaks)
        out = []
        for j, side in enumerate(_BOTH):
            heights = side * values[:, j]
            heights = np.where(np.isnan(heights), -np.inf, heights)
            k = int(np.argmax(heights))
            top = float(heights[k])
            if np.isfinite(top) and len(grid) > 1:

                def short(f0: float, j: int = j, side: float = side) -> float:
                    value = -side * float(ends(f0, (side,))[j])
                    return np.inf if np.isnan(value) else value

                near = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
                refined = minimize_scalar(
                    short,
                    bounds=near,
                    method="bounded",
                    options={"xatol": 1e-6 * (high - low)},
                )
                top = max(top, -float(refined.fun))
            out.append(side * top)
        self.lives._within, self.lives._peaks = kept
        return out[0], out[1]

    def _grid(
        self,
        kind: str,
        at: Any,
        drop: float,
        low: float,
        high: float,
        g: npt.NDArray,
    ) -> npt.NDArray:
        """The shares looked at from ``low`` to ``high``. A part of the
        lives' region where the value is another (the offsets below every
        entry, or up to the time asked for) may be open to a few of them
        only, next to the best, and is looked at by itself."""
        grids = [np.linspace(low, high, _SHARES_OF_ZEROS)]
        lives, parts = self.lives, []
        if lives.flat is not None:
            parts.append(lives.flat)
        if kind not in ("qf", "mean"):
            parts.append(float(at) - lives.top)
        heights = lives.peak(g)[1]
        for upto in parts if self.held is None else []:
            here = lives.peak(np.array([min(upto, g[-1])]))[1][0]
            here = np.max(heights[g <= upto], initial=here)
            left = drop - (max(lives.best[0], lives.fitted) - float(here))
            left -= 1e-9 * (1.0 + drop)
            if 0 < left < drop:
                grids.append(np.linspace(*self.shares(left), _SHARES_OF_ZEROS))
        grid = np.unique(np.concatenate(grids))
        return grid[(grid >= low) & (grid <= high)]

    def _at_share(
        self,
        kind: str,
        at: Any,
        f0: float,
        left: float,
        past: bool,
        sides: tuple[float, ...],
    ) -> npt.NDArray:
        """The least and the greatest value (of ``sides``) at the share
        ``f0``, with a drop of ``left`` for the lives; ``past``, for a
        quantile, where its probability is past the share."""

        def lives(at: Any, kind: str = kind) -> npt.NDArray:
            found = bounds(self.lives, kind, at, left, sides)
            return np.array([np.nan, np.nan] if found is None else found)

        if kind != "qf":
            own = lives(at)
            if kind == "ff":
                return f0 + (1.0 - f0) * own
            if kind == "Hf":
                return own - np.log1p(-f0)
            return (1.0 - f0) * own
        # It is the lives' quantile where that is above 0. Where they can
        # fail before 0, the zeros come after those that do
        p, alive = float(at), 1.0 - f0
        before = np.full(2, np.inf)
        if p < alive:
            before = lives(p / alive)
        out = np.minimum(before, 0.0)
        if past:
            out = np.maximum(out, lives(min((p - f0) / alive, p)))
        return out


class LimitedShareRegion:
    """The region of a model of which a share ``p`` ever fails, where the
    window of every unit has an end: each was seen because it failed in it,
    ``p`` is in the likelihood and in the window's probability alike, and
    any share above 0 is allowed at any level. With a share of 1 a function
    is that of the ``lives`` (an ``OffsetRegion``); its other end is that of
    a share next to 0, with no failure."""

    #: The end of each function with no failure: its side, and the value
    _NONE = {
        "sf": (1, 1.0),
        "ff": (0, 0.0),
        "Hf": (0, 0.0),
        "hf": (0, 0.0),
        "df": (0, 0.0),
        "qf": (1, np.inf),
        "mean": (1, np.inf),
        "mrl": (1, np.inf),
    }

    def __init__(self, lives: OffsetRegion) -> None:
        self.lives = lives
        self.within = lives.within

    def bounds(
        self, kind: str, at: Any, drop: float
    ) -> tuple[float, float] | None:
        """``bounds`` for this region."""
        if kind == "lfp_p":
            return 0.0, 1.0
        found = bounds(self.lives, kind, at, drop)
        if found is None or kind not in self._NONE or np.isnan(found).any():
            return found
        if kind == "qf" and float(at) == 0:
            # (where the lives start, whatever share of them fails)
            return found
        side, value = self._NONE[kind]
        ends = list(found)
        ends[side] = value
        return ends[0], ends[1]


def _functions(
    kind: str, at: Any
) -> tuple[Callable, float | None, tuple[float, ...]] | None:
    """The function ``kind`` at ``at`` of the offset and the rate; the time
    it is at, if any; and its values as the offset runs to minus infinity
    with any rate held (``nan`` for the rate itself)."""
    inf = np.inf
    if kind == "gamma":
        return lambda g, r: g, None, (-inf,)
    if kind == "failure_rate":
        return lambda g, r: r, None, ()
    if kind == "mean":
        return lambda g, r: g + 1.0 / r, None, (-inf,)
    if kind == "qf":
        p = float(at)
        if not 0 <= p < 1:
            return None
        far = -np.log1p(-p)
        return (
            lambda g, r: g + (far / r if far > 0 else 0.0 * r),
            None,
            (-inf,),
        )
    t = float(at)
    if t == -inf:
        # (before every offset, and their limit too)
        found = _functions(kind, -1e300)
        return None if found is None else (found[0], None, ())

    def cumulative(g: npt.NDArray, r: npt.NDArray) -> npt.NDArray:
        return r * np.maximum(t - g, 0.0)

    if kind == "Hf":
        return cumulative, t, (inf,)
    if kind == "sf":
        return lambda g, r: np.exp(-cumulative(g, r)), t, (0.0,)
    if kind == "ff":
        return lambda g, r: -np.expm1(-cumulative(g, r)), t, (1.0,)
    if kind == "hf":
        return lambda g, r: np.where(t >= g, r, 0.0), t, ()
    if kind == "df":
        return (
            lambda g, r: np.where(t >= g, r * np.exp(-cumulative(g, r)), 0.0),
            t,
            (0.0,),
        )
    if kind == "mrl":
        return lambda g, r: np.maximum(g - t, 0.0) + 1.0 / r, t, ()
    return None


def _at_the_top(kind: str, time: float | None) -> tuple[float, ...]:
    """The values of the function ``kind`` at ``time`` (from the first end
    of an interval) that it goes to as the offset goes to that end and the
    rate grows without limit (``OffsetRegion.to_the_top``)."""
    if kind == "failure_rate":
        return (np.inf,)
    if kind == "mrl":
        return (max(-(time or 0.0), 0.0),)
    if kind in ("gamma", "qf", "mean"):
        return (0.0,)
    if time is None or time < 0:
        return ()
    if time == 0:
        return (np.inf,) if kind in ("hf", "df") else ()
    ends = {"sf": 0.0, "ff": 1.0, "Hf": np.inf, "hf": np.inf, "df": 0.0}
    return (ends[kind],)


#: The region of the model's likelihood, one of the three.
Region = OffsetRegion | ZeroInflatedRegion | LimitedShareRegion


def bounds(
    region: Region,
    kind: str,
    at: Any,
    drop: float,
    sides: tuple[float, ...] = _BOTH,
) -> tuple[float, float] | None:
    """The least and the greatest value of the function ``kind`` at ``at``
    over the offsets and rates whose log-likelihood is no more than
    ``drop`` below the greatest; ``None`` for a function not known here.
    Of ``sides``, -1 is the least and 1 the greatest: one that is not asked
    for is ``nan`` (of a region in one piece)."""
    if not isinstance(region, OffsetRegion):
        return region.bounds(kind, at, drop)
    if at is not None and np.isnan(float(at)):
        return np.nan, np.nan
    allowed = region.within(drop)
    if allowed is None:
        return None
    pieces, least = allowed
    if len(pieces) > 1:
        # (which of them join is told from both ends)
        sides = _BOTH
    ranges = [
        _range(region, piece, least, kind, at, sides) for piece in pieces
    ]
    if any(one is None for one in ranges):
        return None
    low, high = ranges[0]  # type: ignore[misc]
    # The values are one range as far as those of the pieces overlap
    left = [one for one in ranges[1:] if one is not None]
    while True:
        joined = [a for a in left if a[0] <= high and a[1] >= low]
        if not joined:
            return low, high
        left = [a for a in left if a not in joined]
        low = min(low, *(a[0] for a in joined))
        high = max(high, *(a[1] for a in joined))


def _range(
    region: OffsetRegion,
    offsets: npt.NDArray,
    least: float,
    kind: str,
    at: Any,
    sides: tuple[float, ...] = _BOTH,
) -> tuple[float, float] | None:
    """``bounds`` over the piece ``offsets`` of the region alone."""
    shift = region.top
    if kind in ("sf", "ff", "Hf", "hf", "df", "mrl"):
        at = float(at) - shift
    found = _functions(kind, at)
    if found is None:
        return None
    f, time, limits = found
    flat = region.flat is not None and offsets[0] <= region.flat
    if not flat:
        limits = ()
    if region.held is None and region.to_the_top(offsets):
        limits = (*limits, *_at_the_top(kind, time))
    if time is not None and time < offsets[-1] and (flat or time > offsets[0]):
        # (on either side of the time, where the function has a corner; the
        # flat part goes on below the offsets looked at)
        beside = np.nextafter(time, [-np.inf, np.inf])
        before = np.append(offsets[offsets < time][-1:], beside[0])
        after = np.append(beside[1], offsets[offsets > time][:1])
        offsets = np.append(offsets, [time, *beside])
        offsets = _closer(offsets, before, after)
    moves = kind in ("gamma", "qf", "mean")

    def values(g: npt.NDArray) -> npt.NDArray:
        low, high = region.rates(g, least)
        rates = [low, high]
        if kind == "df" and time is not None:
            with np.errstate(divide="ignore"):
                peak = 1.0 / np.maximum(time - g, 0.0)
            rates.append(np.clip(peak, low, high))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.array([f(g, r) for r in rates], dtype=float)

    ends = []
    size = region.hr if kind == "failure_rate" else 1.0
    for side in _BOTH:
        if side not in sides:
            ends.append(np.nan)
            continue

        def height(g: npt.NDArray, side: float = side) -> npt.NDArray:
            here = side * values(g)
            return np.where(np.isnan(here), -np.inf, here).max(axis=0)

        peaks = _summits(height, offsets, height(offsets), 0.0)[1]
        best = peaks.max(initial=-np.inf)
        best = max([best, *(side * v for v in limits)])
        ends.append(side * best / size + (shift if moves else 0.0))
    return ends[0], ends[1]


def warn_left_out(region: Region, model: Any, drop: float) -> None:
    """Warn that the level leaves the fit itself out: it stopped short of
    the greatest likelihood, which the bounds are measured from
    (``OffsetRegion.within`` has found it), by more than ``drop``."""
    short = float(model._neg_ll)
    if isinstance(region, ZeroInflatedRegion):
        share = region.share if region.held is None else region.held
        short += region.log_share(share)
    lives = region if isinstance(region, OffsetRegion) else region.lives
    top, at = lives.best
    short += top
    if short <= drop:
        return
    rate = float(np.exp(lives.peak(np.array([at]))[0][0])) / lives.hr
    warnings.warn(
        "The fit stopped short of the greatest likelihood, by more than this "
        f"level allows (a deviance of {2 * short:.4g} for {2 * drop:.4g}). "
        "The likelihood-ratio bound is measured from there, a gamma of "
        f"{at + lives.top:.6g} and a failure_rate of {rate:.6g}, and can "
        "leave the estimate out. Fit again from those values with init=.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def offset_region(model: Any) -> Region | None:
    """The region of a fitted ``Exponential`` ``model`` with an offset, kept;
    ``None`` for one it does not hold for: lives without truncation (whose
    ends the searches find), a limited share or zero inflation whose
    likelihood does not part (``_without_zeros``), a held offset, and where
    the likelihood here is not the fit's. And of one with a limited share
    whose likelihood does not have it, with no offset too."""
    limited = model.lfp and not model.zi and _share_is_free(model)
    if not (model.offset or limited) or (model.lfp and not limited):
        return None
    if model.offset and model._is_fixed_param("gamma"):
        return None
    data = model.surv_data
    t = np.asarray(data.t, dtype=float)
    if not np.isfinite(t).any() or not np.isin(data.c, (-1, 0, 1, 2)).all():
        return None
    key = (id(data), float(model.gamma), float(model.params[0]))
    # (with the model's own searches, which are not saved with it)
    held = model._lr_searches().__dict__
    kept = held.get("_offset_region_kept")
    if kept is None or kept[0] != key:
        kept = (key, _region_of(model))
        held["_offset_region_kept"] = kept
    return kept[1]


def _share_is_free(model: Any) -> bool:
    """Whether the limited share of ``model`` is in no part of its
    likelihood (``LimitedShareRegion``): the window of every unit has an end,
    and the share is not held. A known hazard ratio does not leave it so."""
    ends = np.asarray(model.surv_data.t, dtype=float)[:, 1]
    held = model._is_fixed_param(model.lfp_name)
    return bool(np.isfinite(ends).all()) and not held and model.hr == 1


def _without_zeros(model: Any) -> tuple[Any, float, float] | None:
    """The data of a zero-inflated ``model`` without its zeros, with how many
    of those there are and how many of the rest have no window; ``None``
    where a window, or what is known of a life, can hold the zeros' mass
    with others: the likelihood is then not one of the share times one of
    the lives. A known hazard ratio changes the share as well."""
    data = model.surv_data
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    n, t = np.asarray(data.n, dtype=float), np.asarray(data.t, dtype=float)
    if model.hr != 1:
        return None
    first = x if x.ndim == 1 else x[:, 0]
    whole = np.isneginf(t[:, 0]) & np.isposinf(t[:, 1])
    after = t[:, 0] > 0
    zero = (c == 0) & (first == 0)
    parts = np.where(
        c == -1, after, (c == 0) | ((c == 1) & (first >= 0)) | (first > 0)
    )
    if not (np.where(zero, whole, parts & (whole | after))).all():
        return None
    lives = ~zero
    rest = SimpleNamespace(x=x[lives], c=c[lives], n=n[lives], t=t[lives])
    if not np.isfinite(rest.t).any():
        return None
    return rest, float(n[zero].sum()), float(n[lives & whole].sum())


def _region_of(model: Any) -> Region | None:
    data, counts = model.surv_data, (0.0, 0.0)
    if model.zi:
        found = _without_zeros(model)
        if found is None:
            return None
        data, counts = found[0], found[1:]
    with np.errstate(all="ignore"):
        region = OffsetRegion(data)
        if not np.isfinite(region.top):
            return None
        if not model.offset:
            region.only, region.flat = np.array([-region.top]), None
        region.hr = float(model.hr)
        rate = np.log(np.asarray(model.params[:1], dtype=float) * region.hr)
        if model._is_fixed_param("failure_rate"):
            region.held = float(rate[0])
        here = region.log_lik(
            np.array([float(model.gamma) - region.top]), rate
        )[0]
    region.fitted = float(here)
    out: Region = region
    if model.lfp:
        out = LimitedShareRegion(region)
    if model.zi:
        out = ZeroInflatedRegion(region, *counts)
        with np.errstate(all="ignore"):
            here += out.log_share(float(model.f0))
        if model._is_fixed_param("f0"):
            out.held = float(model.f0)
    nll = float(model._neg_ll)
    same = abs(here + nll) <= _SAME * max(1.0, abs(nll))
    return out if same else None
