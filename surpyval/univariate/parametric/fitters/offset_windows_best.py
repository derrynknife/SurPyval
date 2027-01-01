r"""The best Weibull with an offset among those with a shape of 1 or more, on
data in windows: with right truncation (``tr``), with late entry (``tl``)
beside ranges, or both.

It is found by a search and then shown to be the best by a walk over cells of
every offset and every such shape (:mod:`.offset_windows`), with bounds for
all shapes past some number and for a law level over all ages
(:mod:`.offset_windows_edges`). A cell that the best can be on is cut, until no
law on any is higher than the one found by more than a millionth. Nothing is
looked at point by point: the bounds are of whole cells.

Where the best of them is a limit that no Weibull reaches, it is named. Those
are (``docs/proofs/offsets_mixtures.rst``, Theorem 11h):

- the offset running off: a *Gumbel*;
- the offset at the first failure, with a shape of 1: an *Exponential* from
  there; and
- where every unit known to have failed has a window that ends, the scale
  running off too. What is left then is how the chance is shared out within
  each window: as a power of the age since the offset, or growing by the same
  factor over equal times, or evenly from the offset on.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric._maximum_exists import LAST_DIGITS
from surpyval.utils.enclosures import (
    Iv,
    choose,
    iv_exp,
    iv_log,
    trusted,
)

from ._truncated_maximum import Rows, first_known, rows_of
from .concave import family_of
from .offset_windows import (
    Cells,
    WindowRows,
    _log_chance,
    best_scale,
    ceiling,
    plain_etas,
    read_rows,
)
from .offset_windows_edges import (
    closes_at_first,
    corner,
    large_shapes,
    one_age,
)

Array = npt.NDArray

#: How much may be left open above the best found, in log-likelihood
_OPEN = 8e-7
#: How much work a fit and a request for a check may take: cells times rows
#: (a unit is some 10 microseconds)
IN_A_FIT, ON_REQUEST = 180_000, 2_000_000
#: The fewest cells that it takes as a rule: with too many rows for that
#: nothing is begun
_FEWEST = 700
#: How many of these are looked at in one go
_AT_ONCE = 60_000
#: The offsets that the strips run between, as shares of the way from one at
#: the first failure (0) to one far before the data (1), and the shapes that
#: the cells do, as multiples of about the best one at each offset
_STRIPS = np.array([1, 0.85, 0.7, 0.55, 0.4, 0.28, 0.18, 0.1, 0.05, 0.02, 0])
_SHAPES = np.array([0, 0.5, 0.8, 1.25, 1.8])
#: How far beyond the last of these it may take until no shape is as good
_PAST = np.array([0.7, 1.7, 3.2, 5.7, 10, 18, 38, 98, 300, 1e3, 1e4])


class WindowsBest(NamedTuple):
    """What was found of the offset Weibulls with a shape of 1 or more."""

    #: The most that the log-likelihood of any is, or infinity where that was
    #: not settled, with why
    most: float
    why: str = ""
    #: The best found: ``"Weibull"``, or the name of a limit (``LIMITS``), its
    #: log-likelihood and, for a Weibull, its offset, scale and shape
    name: str = ""
    level: float = -np.inf
    params: "npt.NDArray | None" = None
    #: How many cells were looked at
    cells: int = 0
    #: Whether no law of any shape is the best, which ``why`` is about
    nothing: bool = False

    @property
    def settled(self) -> bool:
        """Whether that is known to be the best, to within a millionth."""
        return self.most < np.inf


#: The limits that no Weibull with an offset and a shape of 1 or more reaches
LIMITS = {
    "Exponential": "Exponential from the first failure on, which is reached "
    "as the offset closes on that age with a shape of 1",
    "Gumbel": "Gumbel, the law that a Weibull tends to as its offset runs "
    "off",
    "power": "law whose density in each window goes as a power of the age "
    "since an offset, which is what is left as the scale (alpha) runs off",
    "growth": "law whose density in each window grows by the same factor over "
    "equal times, which is what is left as the offset and the scale run off",
    "level": "law that is level within each window from an offset on, which "
    "is what is left as the scale (alpha) runs off at a shape of 1",
}


def windowed_rows(data: Any) -> Rows:
    """The rows of ``data`` that say something of a law with an offset."""
    # (a law placed freely along the ages: their distance from 0 says nothing)
    return rows_of(data, (-np.inf, np.inf), rounding=LAST_DIGITS)


def is_windowed(data: Any) -> bool:
    """Whether ``data`` have windows that the methods for one without an end,
    or with failures and running units alone, do not take."""
    tl, tr = np.asarray(data.tl), np.asarray(data.tr)
    if np.any(np.isfinite(tr)):
        return True
    return bool(np.any(np.isfinite(tl)) and np.any(~np.isin(data.c, (0, 1))))


def best_in_windows(
    dist: Any,
    data: Any,
    hr: float = 1.0,
    work: int = ON_REQUEST,
    until: float = np.inf,
) -> "WindowsBest | None":
    """The best Weibull (``dist``) with an offset and a shape of 1 or more on
    ``data``, or the limit that is better than all of them; ``None`` for
    another family. The offset is below the first age by which a unit is known
    to have failed, and below ``until``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters import offset_windows_best
    >>> x = [12, 15, 17, 18, 19, 20, 21, 22, 23, 25]
    >>> tr = [20, 30, 22, 31, 24, 29, 35, 33, 27, 40]
    >>> data = SurpyvalData(x, tr=tr)
    >>> found = offset_windows_best.best_in_windows(Weibull, data)
    >>> found.name, found.most - found.level < 1e-6
    ('Weibull', True)
    """
    if family_of(dist) != "Weibull_" or not trusted():
        return None
    given = windowed_rows(data)
    rows = read_rows(
        given.tl, given.start, given.end, given.tr, given.n, given.exact
    )
    known = np.isfinite(given.end)
    if not np.any(known):
        return WindowsBest(np.inf, "no unit is known to have failed")
    first = float(np.min(given.end[known]))
    # (a unit whose range is its whole window is not among the rows, but the
    # offset is before the end of it)
    until = min(until, first_known(data), first)
    ran = float(np.max(given.start))
    if np.all(given.end == given.tr) and ran < until:
        # (an offset in between: every unit is sure to run until it, and every
        # failure to be by the end of its window)
        at = np.array([0.5 * (ran + until), until - ran, 1.0])
        return WindowsBest(0.0, "", "Weibull", 0.0, at)
    # (without an age after the first failure, that one explains all: just
    # before it, unless a unit was still running then, or just after it,
    # unless one found failed by then would have been seen later too)
    touch = bool(
        np.any(~given.exact & (given.start == first))
        and np.any((given.end == first) & (given.tr > first))
    )
    one = one_age(rows) if rows is not None else None
    if rows is None and (np.any(given.exact) or not touch):
        one = True
    if one:
        why = (
            "one age explains every row, and the closer the failures gather "
            "about it, as the shape grows, the higher is the likelihood"
        )
        if np.any(given.exact):
            why += ", without limit"
        return WindowsBest(np.inf, why, nothing=True)
    if rows is None or one is None:
        why = "one age explains every row, and it is on the end of a range"
        return WindowsBest(np.inf, why)
    closes = closes_at_first(rows) if until == first else False
    if closes is not False:
        why = "a unit failed at the first known age, and was seen only if by "
        why += "then"
        if closes:
            why += ", and the likelihood rises without limit as the offset "
            why += "closes on that age"
        return WindowsBest(np.inf, why, nothing=bool(closes))
    if _FEWEST * rows.size > work:
        why = "there are too many rows for the work allowed"
        return WindowsBest(np.inf, why)
    found = _Walk(rows, until if until < first else None).best(work)
    if until < first and found.s >= _place(rows, until) * (1 - 1e-9):
        why = "the nearer the offset comes to the end of the window of a unit "
        why += f"that is known to have failed by then ({until:g}), the higher "
        why += "is the likelihood"
        return WindowsBest(np.inf, why)
    # (the density was in units of ``rows.unit``)
    unit = float(np.sum(rows.nx)) * iv_log(Iv(rows.unit))
    level = float((Iv(found.level) - unit).mid)
    params = None
    if found.name == "Weibull":
        params = _as_weibull(rows, found.s, found.c, found.a, hr)
        # (far from 0 it can be rounded onto the first known failure)
        params[0] = min(params[0], np.nextafter(until, -np.inf))
        level = float(level_at(given, params, hr).lo)
    most = np.inf
    if np.isfinite(found.most):
        most = float((Iv(found.most) - unit).hi)
    return WindowsBest(most, found.why, found.name, level, params, found.cells)


def _place(rows: WindowRows, gamma: float) -> float:
    """The ``s`` of an offset."""
    return rows.unit / (rows.middle - gamma)


def _as_weibull(
    rows: WindowRows, s: float, c: float, a: float, hr: float
) -> Array:
    """The offset, the scale and the shape."""
    beta = 1.0 + c / s
    alpha = rows.unit / s * np.exp((np.log(hr) - a) / beta)
    return np.array([rows.middle - rows.unit / s, alpha, beta])


def level_at(rows: Rows, params: npt.ArrayLike, hr: float = 1.0) -> Iv:
    """The log-likelihood of a Weibull with an offset (``gamma, alpha,
    beta``), with what rounding can have done to it; minus infinity where it
    gives a row no chance.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters import offset_windows_best
    >>> data = SurpyvalData([2, 3, 4], tr=[5, 6, 7])
    >>> rows = offset_windows_best.windowed_rows(data)
    >>> level = offset_windows_best.level_at(rows, [1.0, 2.0, 2.0])
    >>> round(float(level.mid), 6)
    -3.767141
    """
    gamma, alpha, beta = (float(v) for v in np.asarray(params, dtype=float))
    with np.errstate(all="ignore"):
        return _level_at(rows, gamma, alpha, beta, hr)


def _level_at(
    rows: Rows, gamma: float, alpha: float, beta: float, hr: float
) -> Iv:
    def log_hazard(t: Array) -> "tuple[Iv, Array]":
        """The log of the cumulative hazard at ``t``, and where it is 0."""
        none = ~(t > gamma)
        ok = ~none & np.isfinite(t)
        age = Iv(np.where(ok, t, gamma + 1.0)) - gamma
        age = choose(ok, age, Iv(1.0))
        return beta * (iv_log(age) - iv_log(Iv(alpha))) + log_hr, none

    log_hr = iv_log(Iv(float(hr)))
    exact = rows.exact
    at = [log_hazard(v) for v in (rows.tl, rows.start, rows.end, rows.tr)]
    if np.any(at[2][1]):
        return Iv(-1e308)

    def size(v: "tuple[Iv, Array]") -> Iv:
        log = Iv(np.minimum(v[0].lo, 700.0), np.minimum(v[0].hi, 700.0))
        return choose(v[1], Iv(0.0), iv_exp(log))

    low, p, q, high = (size(v) for v in at)
    shut = np.isfinite(rows.tr)
    runs = np.isposinf(rows.end)
    lived = choose(rows.start == rows.tl, Iv(0.0), p - low)
    across = choose(runs | exact, Iv(1.0), q - p).clip(low=0.0)
    window = choose(shut, high - low, Iv(1.0)).clip(low=0.0)
    age = choose(exact, Iv(np.where(exact, rows.start, 1.0)) - gamma, Iv(1.0))
    density = at[1][0] + iv_log(Iv(beta)) - iv_log(age)
    chance = choose(runs, Iv(0.0), _log_chance(iv_log(across)))
    seen = choose(shut, _log_chance(iv_log(window)), Iv(0.0))
    total = choose(exact, density, chance) - lived - seen
    return (Iv(rows.n) * total).sum()


class _Best(NamedTuple):
    """What a walk found: the law at ``s``, ``c`` and the log of the scale
    ``a``, in the units of the rows."""

    most: float
    why: str
    name: str
    level: float
    s: float
    c: float
    a: float
    cells: int


class _Plain:
    """The log-likelihood at the best scale, in plain numbers."""

    def __init__(self, rows: WindowRows) -> None:
        r = self.rows = rows
        self.d = rows.d.mid
        self.failures = float(np.sum(r.nx))
        sizes = [r.nx.size, r.nr.size, r.nu.size, r.nr.size]
        sizes += sizes[:2]
        part = np.repeat([0, 0, 0, 1, 2, 2], sizes)
        use = np.concatenate(
            [
                np.ones(r.nx.size, bool),
                (r.rp != r.rl) & (r.rp >= 0),
                np.ones(r.nu.size + r.nr.size, bool),
                r.xr >= 0,
                r.rr >= 0,
            ]
        )
        n = np.concatenate([r.nx, r.nr, r.nu, r.nr, r.nx, r.nr])[use]
        part = part[use]
        self.lo = np.concatenate([r.xl, r.rl, r.ul, r.rp, r.xl, r.rl])[use]
        self.hi = np.concatenate([r.x, r.rp, r.up, r.rq, r.xr, r.rr])[use]
        self.before = np.where(part == 0, n, 0.0)
        self.across = np.where(part == 1, n, 0.0) - np.where(part == 2, n, 0.0)

    def y(self, s: Array) -> Array:
        """``y`` of every age at each of ``s``: minus infinity where the
        offset is past it."""
        u = s[:, None] * self.d
        flat = np.abs(u) < 1e-5
        small = self.d * (1 - u / 2 + u * u / 3)
        big = np.log(np.maximum(1 + u, 0.0)) / np.where(flat, 1, s[:, None])
        return np.where(flat, small, big)

    def at(self, s: Array, c: Array) -> "tuple[Array, Array, Array]":
        """The log-likelihood, the log of the best scale and whether that is
        none at all, at each of ``s`` and ``c``."""
        with np.errstate(all="ignore"):
            b = (c + s)[:, None]
            y = self.y(s)
            hi = y[:, self.hi]
            gap = hi - np.where(self.lo < 0, -np.inf, y[:, self.lo])
            w = b * gap
            flat = np.where(w < 1e-8, 1 - w / 2, -np.expm1(-w) / w)
            first = np.where(np.isposinf(gap), -np.log(b), np.log(gap * flat))
            dead = np.isneginf(hi)
            log = np.where(dead, -800.0, b * hi + first)
            before = np.where(dead, 0.0, self.before)
            across = np.where(dead, 0.0, self.across)
            a, none = best_scale(log, before, across, self.failures)
            v = np.exp(np.minimum(log + a, 600.0))
            small = v < 1e-8
            chance = np.where(small, log + a - v / 2, np.log(-np.expm1(-v)))
            out = np.sum(across * chance - before * v, axis=1)
            out = out + self.failures * a[:, 0]
            # (the rest of the way down to no hazard at all: see ``none``)
            slope = across * plain_etas(v)[0] - before * v
            slope = self.failures + np.sum(slope, axis=1)
            out = np.where(none[:, 0], out + np.maximum(-slope, 0.0), out)
            if self.failures:
                x = y[:, self.rows.x] @ self.rows.nx
                out = out + np.where(c == 0, 0.0, c * x)
            # (the scale was the hazard's own multiplier)
            return np.where(np.isnan(out), -np.inf, out), a[:, 0], none[:, 0]


class _Walk:
    """The search for the best and the walk that shows it to be."""

    def __init__(self, rows: WindowRows, until: "float | None") -> None:
        self.rows, self.plain = rows, _Plain(rows)
        #: The last of the offsets: at the first known failure, or ``until``
        self.end = rows.end if until is None else _place(rows, until)
        self.last = self.end * (1 - 1e-12)
        r = rows
        #: Whether a unit that was watched from the start failed at a known age
        #: or between two (else ``b = 0`` is taken with the hazard's own scale)
        self.from_start = bool(
            np.any(r.xl < 0) or np.any((r.rl < 0) & (r.rp >= 0))
        )
        self.cells = 0
        #: Whether no shape was found past which every law is lower
        self.endless = False

    def ceiling(self, cells: Cells, **how: Any) -> Any:
        self.cells += cells.size
        return ceiling(self.rows, cells, not self.from_start, **how)

    def best(self, work: int) -> _Best:
        """The best, if ``work`` is enough to settle that."""
        start: "tuple[Array, Array]" = self._grid()
        why = ""
        most = np.inf
        for _ in range(4):
            s, c, level = self._climb(*start)
            settled = self._walk(s, c, level, work)
            if isinstance(settled, tuple):
                # (a higher law than the one found)
                start = (np.array([settled[0]]), np.array([settled[1]]))
                why = "higher ones were found again and again"
                continue
            most, why = settled, ""
            if most == np.inf:
                why = "it was not settled in the work allowed"
                if self.endless:
                    why = "no shape was found past which every law is lower"
            break
        value, a, none = self.plain.at(np.array([s]), np.array([c]))
        return _Best(
            most,
            why,
            self._name(s, c, bool(none[0])),
            float(value[0]),
            s,
            c,
            # (from the hazard's multiplier to that of ``H``)
            float(a[0]) - float(np.log(c + s)),
            self.cells,
        )

    def _name(self, s: float, c: float, none: bool) -> str:
        if none:
            if c == 0:
                return "level"
            return "power" if s > 0 else "growth"
        if s == 0:
            return "Gumbel"
        if c == 0 and s > self.end * (1 - 1e-9):
            return "Exponential"
        return "Weibull"

    def _grid(self) -> "tuple[Array, Array]":
        """Where to climb from: the tops of a coarse grid. (Nothing is claimed
        of it.) It sets the line of about the best ``c`` at each ``s`` too."""
        rows, end = self.rows, self.end
        u = [1, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.12, 0.07]
        u += [0.03, 0.01, 1e-3, 1e-5]
        s = end * (1 - np.array(u))
        seen = np.concatenate([rows.x, rows.rq, rows.rp[rows.rp >= 0]])
        with np.errstate(all="ignore"):
            y = self.plain.y(s)[:, seen]
            self.spread = np.nanstd(np.where(np.isfinite(y), y, np.nan), 1)
            ages = self.plain.y(s)[:, rows.first :]
        # (the failures can all be at one age)
        self.spread = np.maximum(self.spread, 0.02 * np.ptp(ages, axis=1))
        k = [0, 0.05, 0.15, 0.3, 0.5, 0.75, 1, 1.3, 1.7, 2.2, 3, 4, 6]
        c = np.array(k) / self.spread[:, None]
        # (not a law level over all ages)
        c[0, 0] = 1e-3 * c[0, 1]
        at = np.broadcast_to(s[:, None], c.shape)
        value = self.plain.at(at.ravel(), c.ravel())[0].reshape(c.shape)
        self.grid = s
        self.ridge = np.maximum(
            c[np.arange(len(s)), np.argmax(value, axis=1)], 0.3 / self.spread
        )
        pad = np.pad(value, 1, constant_values=-np.inf)
        top = np.isfinite(value) & (value > np.max(value) - 20)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                beside = pad[1 + i : 1 + i + s.size, 1 + j : 1 + j + len(k)]
                top &= value >= beside
        return at[top], c[top]

    def _slopes(self, s: Array, c: Array) -> "tuple[Array, Array]":
        """The slope and the second derivatives of the log-likelihood at the
        best scale, in ``s`` and ``c``, in plain numbers."""
        one = np.ones_like(s)
        cells = Cells(s, s, s, c, c, c, one, 0 * one, 0 * one, 0 * one)
        found = self.ceiling(cells, follow=True)
        # (nan where two ages come out as one: no step is taken from there)
        with np.errstate(all="ignore"):
            D = np.stack([v.mid for v in found.slopes], -1)
            ss, se, ee = (v.mid for v in found.bends)
        return D, np.stack([np.stack([ss, se], -1), np.stack([se, ee], -1)], 1)

    def _climb(self, s: Array, c: Array) -> "tuple[float, float, float]":
        """The highest place that Newton steps from any of these come to."""
        s, c = np.array(s, dtype=float), np.array(c, dtype=float)
        value = self.plain.at(s, c)[0]
        open_ = np.ones(s.size, bool)
        for _ in range(40):
            k = np.flatnonzero(open_)
            D, K = self._slopes(s[k], c[k])
            for i, j in enumerate(k):
                step = self._step(s[j], c[j], D[i], K[i])
                t = 0.25 ** np.arange(12)
                s_ = np.clip(s[j] + t * step[0], 0.0, self.last)
                c_ = np.maximum(c[j] + t * step[1], 0.0)
                c_ = np.where((s_ == 0) & (c_ == 0), 1e-3, c_)
                new = self.plain.at(s_, c_)[0]
                good = np.flatnonzero(new >= value[j])
                if not good.size:
                    open_[j] = False
                    continue
                g = good[0]
                small = abs(s_[g] - s[j]) < 1e-13 * self.end
                small = small and abs(c_[g] - c[j]) < 1e-13 * (1 + c[j])
                open_[j] = not (
                    small or (g == 0 and new[g] - value[j] < 1e-12)
                )
                s[j], c[j], value[j] = s_[g], c_[g], new[g]
            # (those well below the highest do not matter)
            open_ &= value > np.max(value) - 20
            if not np.any(open_):
                break
        top = int(np.argmax(value))
        return float(s[top]), float(c[top]), float(value[top])

    def _step(self, s: float, c: float, D: Array, K: Array) -> Array:
        """A step uphill, within the offsets and the shapes."""
        out = np.zeros(2)
        free = np.array(
            [
                not ((s <= 0 and D[0] < 0) or (s >= self.last and D[0] > 0)),
                not (c <= 0 and D[1] < 0),
            ]
        )
        if not (np.any(free) and np.all(np.isfinite(D + K))):
            return out
        bend, way = np.linalg.eigh(K[np.ix_(free, free)])
        size = np.abs(bend)
        size = np.maximum(size, 1e-8 * np.max(size) + 1e-300)
        out[free] = way @ ((way.T @ D[free]) / size)
        return out

    def _about(
        self, s: float, c: float, target: float
    ) -> "tuple[Array, Array] | None":
        """The largest of some boxes about the best that nothing on is above
        ``target``, with its line: ``None`` where none was shown."""
        if s >= self.last:
            return None
        line = 0.3 / float(np.interp(s, self.grid, self.spread))
        D, K = (v[0] for v in self._slopes(np.array([s]), np.array([c])))
        if not (np.all(np.isfinite(D + K)) and K[1, 1] < 0):
            return None
        turn, e = 0.0, 0.0
        if c > 0:
            turn, line, e = -K[0, 1] / K[1, 1], c, 1.0
        bent = K[0, 0] - (K[0, 1] ** 2 / K[1, 1] if c > 0 else 0.0)
        h_s = min(1 / np.sqrt(max(-bent, 1e-12)), self.end)
        h_e = 1 / np.sqrt(-K[1, 1]) / line
        f = np.array([1.5, 1, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05])
        f = np.concatenate([f, f[3:] / 10, f[3:] / 100])
        one = np.ones_like(f)
        box = Cells(
            np.maximum(s - f * h_s, 0.0),
            np.minimum(s + f * h_s, self.last),
            s * one,
            np.maximum(e - f * h_e, 0.0),
            e + f * h_e,
            e * one,
            (line - turn * s) * one,
            turn * one,
            0 * one,
            0 * one,
        )
        up = np.minimum(box.A + turn * box.s1, box.A + turn * box.s2) > 0
        box = box.pick(up)
        good = np.flatnonzero(self.ceiling(box, follow=True).top <= target)
        if not good.size:
            return None
        k = good[0]
        return np.array([v[k] for v in box[:2] + box[3:5]]), np.array(
            [box.A[k], box.B[k]]
        )

    def _first_cells(
        self, s: float, c: float, target: float
    ) -> "Array | None":
        """Cells that together with the box about the best, and the shapes
        past theirs, are every offset and every shape: a row each, of ``s1, s2,
        e1, e2, A, B, C, D``."""
        box = self._about(s, c, target)
        edges = self.end * (1 - _STRIPS)
        if box is not None:
            b1, b2, e1, e2 = box[0]
            edges = edges[(edges < b1) | (edges > b2)]
            edges = np.unique([*edges, b1, b2, 0.0, self.end])
        s1, s2 = edges[:-1], edges[1:]
        ridge = np.interp(0.5 * (s1 + s2), self.grid, self.ridge)
        A, B = self._lines(s1, s2, ridge, 1.0)
        mid = np.zeros(s1.size, bool)
        if box is not None:
            mid = (s1 >= b1) & (s2 <= b2)
            A[mid], B[mid] = box[1]
        # (the cells of larger shapes follow lines of their own)
        low = [_SHAPES] * s1.size
        if box is not None:
            around = np.unique([0.0, 0.6 * e1, e1, e2, 1.6 * e2])
            low = [around if k else _SHAPES for k in mid]
        last = np.array([v[-1] for v in low])
        C, D = last * A, last * B
        A_, B_ = self._lines(s1, s2, ridge, 8.0)
        # (C and D are rounded: the cells before go on to where they begin)
        joint = [
            ((Iv(C) + Iv(D) * Iv(v)) / (Iv(A) + Iv(B) * Iv(v))).hi
            for v in (s1, s2)
        ]
        low = [
            np.append(e[:-1], max(e[-1], one, two))
            for e, one, two in zip(low, *joint)
        ]
        past = self._past(s1, s2, (A_, B_, C, D), target)
        if past is None:
            return None
        out = []
        for i in range(s1.size):
            for e, line in (
                (low[i], (A[i], B[i], 0.0, 0.0)),
                (_doubled(past[i]), (A_[i], B_[i], C[i], D[i])),
            ):
                for k in range(e.size - 1):
                    if mid[i] and line[2] == 0 and e[k] == e1:
                        continue
                    out.append((s1[i], s2[i], e[k], e[k + 1], *line))
        return np.array(out)

    def _lines(
        self, s1: Array, s2: Array, c: Array, times: float
    ) -> "tuple[Array, Array]":
        """The lines that the cells of some strips follow, through ``c`` in the
        middle of each: those on which the hazard grows at the same rate at the
        place where the law of ``times`` that ``c`` has its failures, at the
        best scale. All that is near there changes little along them."""
        ages = self.rows.d.mid[self.rows.first :]
        s = 0.5 * (s1 + s2)
        _, a, none = self.plain.at(s, times * c)
        b = times * c + s
        with np.errstate(all="ignore"):
            y = (np.log(b) - a) / b
            place = np.where(s * y > 1e-9, np.expm1(s * y) / s, y)
        place = np.where(none | np.isnan(place), ages[-1], place)
        place = np.clip(place, np.mean(ages[:2]), ages[-1])
        A = c / (1.0 + s * place)
        return A, A * place

    def _past(
        self, s1: Array, s2: Array, line: "tuple[Array, ...]", target: float
    ) -> "Array | None":
        """For each strip an ``e`` past which no shape is above ``target``."""
        out = np.zeros(s1.size)
        for e in _PAST:
            k = np.flatnonzero(out == 0)
            if not k.size:
                break
            # (b is linear in s on a strip: least at one of its ends)
            A, B, C, D = (Iv(v[k]) for v in line)
            ends = [
                (Iv(v[k]) + C + D * Iv(v[k]) + e * (A + B * Iv(v[k]))).lo
                for v in (s1, s2)
            ]
            least = np.minimum(*ends)
            self.cells += 20 * k.size
            top = large_shapes(self.rows, s1[k], s2[k], least)
            out[k] = np.where(top <= target, e, 0.0)
        return out if np.all(out > 0) else None

    def _walk(
        self, s: float, c: float, level: float, work: int
    ) -> "float | tuple[float, float]":
        """The most that any law is, infinite where that was not settled in
        ``work``, or a place that is higher than ``level``."""
        target = level + _OPEN
        cells = self._first_cells(s, c, target)
        self.endless = cells is None
        if cells is None:
            return np.inf
        size = max(self.rows.size, 20)
        while len(cells):
            if (self.cells + len(cells)) * size > work:
                return np.inf
            s1, s2, e1, e2, *line = cells.T
            box = Cells(
                s1, s2, 0.5 * (s1 + s2), e1, e2, 0.5 * (e1 + e2), *line
            )
            at = np.minimum(box.s, self.last), box.c
            value = self.plain.at(*at)[0]
            top = int(np.argmax(value))
            if value[top] > target:
                return float(at[0][top]), float(at[1][top])
            most, by_s, by_e, near = self._tops(box)
            keep = ~(most <= target)
            cells = _cut(
                cells[keep],
                by_s[keep],
                by_e[keep],
                np.where(near[keep] > 0, most[keep] - target, np.inf),
                self.end,
            )
        return target

    def _tops(self, box: Cells) -> Array:
        """The most on each cell, how much of it each side adds, and whether
        the best scale is near."""
        out = np.full((4, box.size), np.inf)
        level = (box.s1 == 0) & (box.e1 == 0) & (box.C == 0)
        if self.from_start and np.any(level):
            self.cells += int(np.sum(level))
            out[0, level] = corner(self.rows, box.pick(level))
        rest = np.flatnonzero(~level)
        groups = [(rest, False)]
        if not self.from_start:
            groups.append((np.flatnonzero(level), True))
        step = max(_AT_ONCE // max(self.rows.size, 1), 8)
        for which, is_corner in groups:
            for k in range(0, which.size, step):
                some = which[k : k + step]
                found = self.ceiling(box.pick(some), corner=is_corner)
                out[0, some] = found.top
                out[1, some], out[2, some] = found.by_s, found.by_e
                out[3, some] = found.near
        return out


def _doubled(last: float) -> Array:
    """From 0 to ``last``, by steps that double."""
    steps = np.array([0.0, 0.7, 1.7, 3.2])
    more = steps[-1] * 2.0 ** np.arange(1, 1 + max(np.log2(last), 0))
    steps = np.append(steps, more)
    return np.append(steps[steps < last], last)


def _cut(
    cells: Array, by_s: Array, by_e: Array, over: Array, end: float
) -> Array:
    """The cells in two, across the side that adds more to what they can be,
    or in four where each side alone adds much of what they are ``over``."""
    s1, s2, e1, e2 = cells.T[:4]
    known = np.isfinite(by_s) & np.isfinite(by_e)
    wide = (s2 - s1) / (end - s1) > (e2 - e1) / (e2 + 0.3)
    in_s = np.where(known, by_s > by_e, wide)
    both = ~known | (np.minimum(by_s, by_e) > 0.3 * over)
    in_s, in_e = in_s | both, ~in_s | both
    out = []
    mid_s, mid_e = 0.5 * (s1 + s2), 0.5 * (e1 + e2)
    for i in (0, 1):
        for j in (0, 1):
            keep = (in_s | (i == 0)) & (in_e | (j == 0))
            new = cells.copy()
            if i:
                new[:, 0] = mid_s
            else:
                new[:, 1] = np.where(in_s, mid_s, s2)
            if j:
                new[:, 2] = mid_e
            else:
                new[:, 3] = np.where(in_e, mid_e, e2)
            out.append(new[keep])
    return np.concatenate(out)
