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
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel

#: Into how many parts the offsets between two kinks are cut, at most how
#: many offsets that makes, and how often the part round the best of them is
#: cut again, into how many.
_PARTS = 8
_OFFSETS = 600
_ZOOMS, _ZOOM = 6, 21
#: ... and how many terms of the likelihood that may come to, all told.
_TERMS = 300_000
#: The logs of the rates searched, about that of one over the mean time:
#: a rate at the lower one is 0.
_LOW, _HIGH = -36.0, 25.0
#: How far, relative to it, the log-likelihood here may be from the fit's.
_SAME = 1e-7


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
        since = np.isfinite(start)
        starts = _total_above(start[since], n[since])
        # (a start at the entry itself is no time)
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
        most = min(_OFFSETS, max(_TERMS // max(terms, 1), 20 * _PARTS))
        most = most // _PARTS
        if len(kinks) > most:
            pick = np.linspace(0, len(kinks) - 1, most).round().astype(int)
            kinks = kinks[np.unique(pick)]
        if self.flat is None:
            # (no end below: on by doubled steps)
            span = max(-kinks.min(), np.exp(-self.scale))
            kinks = np.append(-span * 2.0 ** np.arange(40, -1, -1), kinks)
            kinks = np.unique(kinks)
        share = np.arange(_PARTS) / _PARTS
        between = kinks[:-1, None] + np.diff(kinks)[:, None] * share
        g = np.append(between.ravel(), kinks[-1])
        if not self.reached and len(kinks) > 1:
            # Up to an end that is not reached
            step = kinks[-1] - kinks[-2]
            near = kinks[-1] - step * 0.5 ** np.arange(3, 40)
            g = np.unique(np.append(g[:-1], near))
        return g

    def within(self, drop: float) -> tuple[npt.NDArray, float] | None:
        """The offsets looked at that a drop of ``drop`` from the greatest
        log-likelihood allows, joined to the best of them, with the ends of
        their range; and the least log-likelihood allowed. Kept."""
        if drop not in self._within:
            self._within[drop] = self._joined(drop)
        return self._within[drop]

    def _joined(self, drop: float) -> tuple[npt.NDArray, float] | None:
        g = self.offsets()
        _, height = self.peak(g)
        k = int(np.argmax(height))
        if not np.isfinite(height[k]):
            return None
        top, at_top = height[k], g[k]
        if 0 < k < len(g) - 1:
            # (the peak between two of them)
            low, high = g[k - 1], g[k + 1]
            for _ in range(_ZOOMS):
                near = np.linspace(low, high, _ZOOM)
                at = self.peak(near)[1]
                j = int(np.argmax(at))
                low, high = near[max(j - 1, 0)], near[min(j + 1, _ZOOM - 1)]
                if at[j] > top:
                    top, at_top = at[j], near[j]
        #: The greatest log-likelihood found, and its offset
        self.best = float(top), float(at_top)
        least = float(max(top, self.fitted) - drop)
        inside = height >= least
        first = k - int(np.argmin(np.append(inside[: k + 1][::-1], False)))
        last = k + int(np.argmin(np.append(inside[k:], False)))
        kept = g[first + 1 : last]
        if kept.size == 0:
            return None
        ends = []
        for outer, inner in ((first, first + 1), (last, last - 1)):
            if not 0 <= outer < len(g):
                continue
            out, into = g[outer], g[inner]
            for _ in range(60):
                middle = (out + into) / 2.0
                if self.peak(np.array([middle]))[1][0] >= least:
                    into = middle
                else:
                    out = middle
            ends.append(into)
        return np.unique(np.append(kept, ends)), least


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


def bounds(
    region: OffsetRegion, kind: str, at: Any, drop: float
) -> tuple[float, float] | None:
    """The least and the greatest value of the function ``kind`` at ``at``
    over the offsets and rates whose log-likelihood is no more than
    ``drop`` below the greatest; ``None`` for a function not known here."""
    allowed = region.within(drop)
    if allowed is None:
        return None
    offsets, least = allowed
    shift = region.top
    if kind in ("sf", "ff", "Hf", "hf", "df", "mrl"):
        at = float(at) - shift
    found = _functions(kind, at)
    if found is None:
        return None
    f, time, limits = found
    flat = region.flat is not None and offsets[0] <= region.flat
    if time is not None and time < offsets[-1] and (flat or time > offsets[0]):
        # (on either side of the time, where the function has a corner; the
        # flat part goes on below the offsets looked at)
        beside = np.nextafter(time, [-np.inf, np.inf])
        offsets = np.unique(np.append(offsets, [time, *beside]))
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

    at_all = values(offsets)
    ends = []
    size = region.hr if kind == "failure_rate" else 1.0
    for side in (-1.0, 1.0):
        height = side * at_all
        height = np.where(np.isnan(height), -np.inf, height).max(axis=0)
        k = int(np.argmax(height))
        best = float(height[k])
        low = offsets[max(k - 1, 0)]
        high = offsets[min(k + 1, len(offsets) - 1)]
        for _ in range(_ZOOMS if np.isfinite(best) else 0):
            near = np.linspace(low, high, _ZOOM)
            here = side * values(near)
            here = np.where(np.isnan(here), -np.inf, here).max(axis=0)
            j = int(np.argmax(here))
            best = max(best, float(here[j]))
            low, high = near[max(j - 1, 0)], near[min(j + 1, _ZOOM - 1)]
        if flat:
            best = max([best, *(side * v for v in limits)])
        ends.append(side * best / size + (shift if moves else 0.0))
    return ends[0], ends[1]


def warn_left_out(region: OffsetRegion, model: Any, drop: float) -> None:
    """Warn that the level leaves the fit itself out: it stopped short of
    the greatest likelihood, which the bounds are measured from
    (``OffsetRegion.within`` has found it), by more than ``drop``."""
    top, at = region.best
    short = top + float(model._neg_ll)
    if short <= drop:
        return
    rate = float(np.exp(region.peak(np.array([at]))[0][0])) / region.hr
    warnings.warn(
        "The fit stopped short of the greatest likelihood, by more than this "
        f"level allows (a deviance of {2 * short:.4g} for {2 * drop:.4g}). "
        "The likelihood-ratio bound is measured from there, a gamma of "
        f"{at + region.top:.6g} and a failure_rate of {rate:.6g}, and can "
        "leave the estimate out. Fit again from those values with init=.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def offset_region(model: Any) -> OffsetRegion | None:
    """The region of a fitted offset ``Exponential`` ``model``, kept;
    ``None`` for one it does not hold for: lives without truncation (whose
    ends the searches find), a limited failure population, zero inflation, a
    held offset, and where the likelihood here is not the fit's."""
    if (
        not model.offset
        or model.lfp
        or model.zi
        or model._is_fixed_param("gamma")
    ):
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


def _region_of(model: Any) -> OffsetRegion | None:
    with np.errstate(all="ignore"):
        region = OffsetRegion(model.surv_data)
        if not np.isfinite(region.top):
            return None
        region.hr = float(model.hr)
        rate = np.log(np.asarray(model.params[:1], dtype=float) * region.hr)
        if model._is_fixed_param("failure_rate"):
            region.held = float(rate[0])
        here = region.log_lik(
            np.array([float(model.gamma) - region.top]), rate
        )[0]
    region.fitted = float(here)
    nll = float(model._neg_ll)
    same = abs(here + nll) <= _SAME * max(1.0, abs(nll))
    return region if same else None
