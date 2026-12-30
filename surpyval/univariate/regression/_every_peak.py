r"""Every peak of a regression's likelihood on truncated data, where it has one
best value of all the other parameters at each shape or spread.

The regressions here have a ``z`` that is linear in the covariates: the log of
the hazard of a Weibull or a Gumbel, or the place of a normal law. Hold the
shape. Each row is then a function of one number, its own level :math:`s_i =
x_i' k`, and the likelihood has one highest point in ``k`` or none (the pages
named are in ``docs/proofs``)

- for a normal law, whatever the rows and their windows are
  (``ph_one_curve``, Theorem 7);
- for a Weibull or a Gumbel where no window ends (its Theorem 2);
- for those where windows end, at each shape at which its inequality (3)
  holds for each row of covariates that the data have (its Theorem 4);
- for those with any rows and windows, where the data have as many different
  rows of covariates as there are coefficients, a constant among them (its
  Theorem 6): each group has its own level, and the curve is the sum of the
  groups'.

So all the peaks are those of a curve in one number, however many covariates
there are. It is followed as that of one sample is
(:mod:`~surpyval.univariate.parametric.fitters._one_curve`), with a climb over
``k`` at each shape in the place of one over a rate: Newton's steps on a
concave function, from what was best at the shape before. Where none of the
four holds nothing is said. A shape at which a climb does not arrive is left
out. Of many rows some are followed, and all are climbed with only about the
humps that those have beside the fit's own.

An Exponential and a Rayleigh have no shape to follow: theirs are looked for
along the coefficients (:mod:`._along_a_coefficient`).
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog, minimize_scalar
from scipy.special import erf

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric._other_peaks import (
    OtherPeak,
    how_far_below,
)
from surpyval.univariate.parametric._other_peaks import (
    warn_if_left_out as _warn_if_left_out,
)
from surpyval.univariate.parametric._other_peaks import warn_of_a_near_one
from surpyval.univariate.parametric.fitters import _one_curve as one
from surpyval.univariate.parametric.fitters._one_curve import (
    Along,
    Curve,
    Top,
)
from surpyval.univariate.parametric.fitters._truncated_limits import higher
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows
from surpyval.univariate.parametric.fitters.concave import (
    Coordinates,
    with_coefficients,
)
from surpyval.utils.aliases import canonical_name

from ._along_a_coefficient import (
    SHAPES,
    groups_of,
    held_rows,
    one_peak_by,
    peaks_along,
    value_at,
)
from ._covering import _ENTERS, _bounded, _life, _log_linear, _Terms, _times
from ._no_maximum import read_rows
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    ACCELERATED_LIFE,
    PROPORTIONAL_HAZARD,
)

Array = npt.NDArray
_ROOT, _ROOT_2PI = float(np.sqrt(0.5)), float(np.sqrt(2.0 * np.pi))
_HALF_PI = float(np.sqrt(0.5 * np.pi))

#: The regressions, and the law of one sample that each is at a covariate.
_LAWS = {
    (PROPORTIONAL_HAZARD, "Weibull"): "Weibull_",
    (PROPORTIONAL_HAZARD, "Gumbel"): "Gumbel_",
    (ACCELERATED_FAILURE_TIME, "Weibull"): "Weibull_",
    (ACCELERATED_FAILURE_TIME, "LogNormal"): "LogNormal_",
    (ACCELERATED_LIFE, "Normal"): "Normal_",
    (ACCELERATED_LIFE, "LogNormal"): "LogNormal_",
}
_NORMAL = ("Normal_", "LogNormal_")

#: Newton's steps at one shape, at most, and the halvings of one.
_STEPS, _HALVES = 80, 40
#: How many places of the grid the first climbs are apart: a power of 2.
_APART = 8
#: The most that a row's level moves in one step.
_REACH = 20.0
#: How far below the fit's a peak may be to be looked for.
_FAR = 30.0
#: How far below its highest a climb may end, as a share of the size of the
#: log-likelihood: Newton's last step squares it.
_NEAR = 1e-9
#: Of more rows than ``_MANY`` about ``_SOME`` say where the humps are.
_MANY, _SOME = 1000, 1000
#: Where the top of a hump of some of the rows is looked for with all: this
#: many places of the grid either way.
_ABOUT = 4
#: How far below the fit's, for each unit, some of many rows are followed.
_TOO_LOW = 0.25
_TOP = {"xatol": 1e-6, "maxiter": 40}
#: What keeps a step finite, beside a second derivative of 1.
_HELD = 1e-11
#: The log-likelihood at which every row is all but certain.
_LEVEL_AT_0 = 1e-6
#: What two sizes that are equal may differ by from rounding.
_ROUNDED = 1e-12


class _NotKnown(ArithmeticError):
    """The likelihood is not known to have one best rest at a shape, or it was
    not reached."""


class _Fell(_NotKnown):
    """One climb did not arrive: nothing is known of its shape alone."""


class _Climb:
    """The curve of a regression, as ``follow`` of ``_one_curve`` gives that
    of a sample: called with a curve and some ``b``. ``X`` has the row of
    covariates of each unit, a 1 first."""

    def __init__(
        self, curve: Curve, X: Array, near: "_Climb | None" = None
    ) -> None:
        self.curve, self.X = curve, X
        #: The curve of some of the rows, from whose best to climb.
        self.near = near
        self.group: Array
        self.normal = curve.family in _NORMAL
        #: What was best at each ``b`` so far, and the value there: minus
        #: infinity where the climb did not arrive.
        self.best: "dict[float, Array]" = {}
        self.value: "dict[float, float]" = {}
        #: The value below which two climbs, one further out than the other,
        #: end the way there.
        self.least = -np.inf
        #: Where to begin.
        self.first: "dict[float, Array]" = {}
        #: The highest value at any ``b`` of the first call, the grid.
        self.highest: "float | None" = None
        shut = np.isfinite(curve.closes)
        self.by_group = False
        #: The groups' levels at each ``b`` of the last call.
        self.last: "tuple[Array, Array] | None" = None
        #: The units in the order of their rows of covariates, and where
        #: each different row begins in it.
        self.kinds: "tuple[Array, Array] | None" = None
        if self.normal or not shut.any():
            return
        seen, group = np.unique(X, axis=0, return_inverse=True)
        self.group = group = np.ravel(group)
        if len(seen) == X.shape[1]:
            self.by_group = True
            self.levels = np.linalg.inv(seen)
            self.groups = [self._of(group == j) for j in range(len(seen))]
        else:
            order = np.argsort(group, kind="stable")
            first = np.searchsorted(group[order], np.arange(len(seen)))
            self.kinds = order, first

    def _by_kind(self, each: Array) -> Array:
        """The sums of the columns of ``each``, a unit's each, over the units
        with each different row of covariates. (There may be as many rows as
        units: a table of the one by the other had 3 GB for 20,000.)"""
        assert self.kinds is not None
        order, first = self.kinds
        return np.add.reduceat(each[:, order], first, axis=1)

    def _of(self, keep: Array) -> Curve:
        """The rows of one group, as a sample of their own."""
        rows: Any = (
            v[keep] if isinstance(v, np.ndarray) else v for v in self.curve
        )
        return Curve(*rows)._replace(density=0.0)

    def __call__(self, curve: Curve, b: npt.ArrayLike) -> Along:
        b = np.atleast_1d(np.asarray(b, dtype=float))
        with np.errstate(all="ignore"):
            if self.by_group:
                along = self._sum_of_groups(b)
            else:
                along = self._one_climb(b)
        if self.highest is None:
            self.highest = float(np.max(along.value))
        return along

    def grid(self, here: float) -> Array:
        """The ``b`` to look at: those of ``_one_curve``, up to where no
        member can be as good as ``here``, the fit's value, less ``_FAR``.
        All of them where some rule gives every unit an age that its row
        allows: there may be no such place."""
        curve = self.curve
        b = one._grid(curve)
        if self.by_group or self.kinds is not None:
            return b
        missed = self._missed()
        if not missed > 0:
            return b
        with np.errstate(all="ignore"):
            most = self._ceiling(b[:, None], missed)
        near = np.flatnonzero(~(most < here - _FAR))
        # (with a place more, as a hump is looked for between two)
        return b[: near[-1] + 3] if len(near) else b

    def some(self) -> "_Climb":
        """The curve of about ``_SOME`` of the rows: every so many of each
        kind in their order, that of the ages, which carry the units of the
        rest."""
        curve = self.curve
        kinds = [
            curve.exact,
            np.isfinite(curve.start),
            np.isfinite(curve.end),
            np.isfinite(curve.opens),
            np.isfinite(curve.closes),
        ]
        kind = np.packbits(np.array(kinds), axis=0)[0].astype(int)
        if self.by_group:
            kind = kind * len(self.groups) + self.group
        apart = int(np.ceil(len(kind) / _SOME))
        n = np.zeros(len(kind))
        for one_kind in np.unique(kind):
            of_it = np.flatnonzero(kind == one_kind)
            first = min(apart, len(of_it)) // 2
            kept = of_it[first::apart]
            units = np.sum(curve.n[of_it]) / np.sum(curve.n[kept])
            n[kept] = curve.n[kept] * units
        keep = n > 0
        rows = self._of(keep)._replace(n=n[keep], density=curve.density)
        return _Climb(rows, self.X[keep])

    def known(self, grid: Array) -> Array:
        """The ``grid`` without the shapes at which a climb did not arrive."""
        along = self(self.curve, grid)
        if self.by_group:
            return grid
        arrived = np.isfinite(along.log_k)
        fell = ~arrived[
            np.argmax(arrived) : len(grid) - np.argmax(arrived[::-1])
        ]
        if 2 * np.sum(fell) >= len(fell):
            raise _NotKnown("few climbs arrive")
        return grid[arrived]

    def top(self, b: float, apart: float) -> "float | None":
        """The shape of the peak about ``b``, looked for ``apart`` either way
        in its log; ``None`` where the curve has none inside."""
        if self.by_group:

            def off(at: float) -> float:
                return -float(self(self.curve, np.exp([at])).value[0])

        else:

            def off(at: float) -> float:
                self._climb(np.exp([at]))
                return -self.value[float(np.exp(at))]

        low, high = np.log(b) - apart, np.log(b) + apart
        with np.errstate(all="ignore"):
            found = minimize_scalar(
                off, bounds=(low, high), method="bounded", options=_TOP
            )
        at = float(np.exp(found.x))
        edge = 0.02 * (high - low)
        inside = low + edge < found.x < high - edge
        return at if inside and at in self.best else None

    def _missed(self) -> float:
        """The least, over the rules ``x' c`` for the (log) age, of the most by
        which one misses a row (``ph_one_curve``, before Lemma 2)."""
        curve, X = self.curve, self.X
        begins, ends = curve.start > curve.opens, curve.end < curve.closes
        # v_a - x' c <= m where the row starts inside, x' c - v_b <= m where
        # it ends inside
        A = np.concatenate([-X[begins], X[ends]])
        up = np.concatenate([-curve.start[begins], curve.end[ends]])
        A = np.column_stack([A, -np.ones(len(A))])
        cost = np.append(np.zeros(X.shape[1]), 1.0)
        found = linprog(cost, A, up, bounds=(None, None), method="highs")
        if not found.success:
            return 0.0
        # (the rule found misses by this; a hair less for rounding)
        return float(found.fun) - 1e-7

    def _ceiling(self, b: Array, missed: float) -> Array:
        """What no member at each ``b`` (a column) is above, each missing some
        row by ``missed``: Lemma 2 of ``ph_one_curve`` for a law with a
        hazard, Lemma 3 and Theorem 7b (a) for a normal one."""
        curve = self.curve
        exact, n = curve.exact, curve.n
        begins, ends = curve.start > curve.opens, curve.end < curve.closes
        late = curve.before
        if self.normal:
            early = np.where(ends, curve.closes - curve.end, 0.0)
            d = np.where(exact, np.minimum(late, early), np.inf)
            half = _HALF_PI * erf(np.where(exact, d, 1.0) * b * _ROOT) / b
            each = np.where(exact, -np.log(half), 0.0)

            def off(d: Array) -> Array:
                more = np.maximum(np.log(_ROOT_2PI / (b * d)), 0.0)
                more += np.maximum(np.log(2.0 / d), 0.0)
                return more - 0.375 * (b * d) ** 2

            by_start = off(np.minimum(missed, np.where(begins, late, np.inf)))
            by_end = off(np.minimum(missed, np.where(ends, early, np.inf)))
        else:
            share = -np.expm1(-b * np.where(begins, late, 1.0))
            each = np.where(exact, np.log(b) - 1.0 - np.log(share), 0.0)
            grown = np.exp(np.minimum(b * missed, 700.0)) * share
            more = np.maximum(np.log(b), 0.0)
            by_start = np.where(grown >= 1.0, more + b * missed - grown, each)
            by_end = more - b * missed
        by_start = np.where(begins, by_start, -np.inf)
        by_end = np.where(ends, by_end, -np.inf)
        off_by = n * (np.maximum(by_start, by_end) - each)
        return (
            np.sum(n * each, axis=1) + np.max(off_by, axis=1) + curve.density
        )

    def begin_at(self, a: float, slope: float, g: Array) -> None:
        """Begin the climbs at the member with ``z = a + slope y + g'Z``, the
        fit's: :meth:`params` the other way."""
        b = slope * self.curve.wide
        place = a + slope * self.curve.middle
        k = np.append(place, g)
        k = -k if self.normal else k + np.append(np.log(b), 0.0 * g)
        if b > 0 and np.all(np.isfinite(k)):
            self.first = {float(b): k}

    def params(self, back: Any) -> Any:
        """``params_at`` of a regression, whose own parameters ``back`` gives
        of ``z = a + b y + g'Z``."""

        def at(curve: Curve, b: float, log_k: float) -> Array:
            k = self.best[b]
            slope = b / curve.wide
            if self.normal:
                a, g = -k[0] - slope * curve.middle, -k[1:]
            else:
                a, g = k[0] - slope * curve.middle - np.log(b), k[1:]
            with np.errstate(all="ignore"):
                return np.asarray(back(float(a), slope, g), dtype=float)

        return at

    # -- as many groups as coefficients ---------------------------------------

    def _sum_of_groups(self, b: Array) -> Along:
        found = [one.follow(rows, b) for rows in self.groups]
        levels = np.array([each.log_k for each in found])
        self.last = (b, levels)
        value = np.sum([each.value for each in found], axis=0)
        # (where one group's rate has no best the likelihood has no top)
        known = np.all(np.isfinite(levels), axis=0)
        k = self.levels @ np.where(known, levels, 0.0)
        for j in np.flatnonzero(known):
            self.best[float(b[j])] = k[:, j]
        return Along(
            np.where(known, k[0], -np.inf), value + self.curve.density
        )

    def limit(self, grid: Array) -> "tuple[float, Array] | None":
        """Where the curve is highest at a shape at which some group's rate
        has no best value: that height, which no member reaches, and how
        ``k`` runs off on the way there. A unit that is in the data only
        because it failed by some age says nothing of the rate once failures
        are rare."""
        if not self.by_group or len(grid) < 3:
            return None
        b = grid
        for _ in range(one._ROUNDS):
            along = self(self.curve, b)
            i = int(np.argmax(along.value))
            if i in (0, len(b) - 1):
                return None
            b = np.linspace(b[i - 1], b[i + 1], one._ACROSS)
        assert self.last is not None
        gone = np.isinf(self.last[1][:, i])
        if not gone.any():
            return None
        way = np.where(gone, np.sign(self.last[1][:, i]), 0.0)
        return float(along.value[i]), self.levels @ way

    # -- a concave function at each shape -------------------------------------

    def _one_climb(self, b: Array) -> Along:
        """The first shapes one after another, outwards from the middle and
        ``_APART`` places from each other; then those half way between, all
        together, and so on."""
        new = np.arange(len(b))
        if not self.best and self.near is None:
            first = next(iter(self.first), 1.0)
            middle = int(np.argmin(np.abs(np.log(b / first))))
            for way in (
                range(middle, len(b), _APART),
                range(middle - _APART, -1, -_APART),
            ):
                low = 0
                for j in way:
                    self._climb(b[j : j + 1])
                    # (far out every step of all the rows takes long)
                    low = (
                        low + 1 if self.value[float(b[j])] < self.least else 0
                    )
                    if low == 2:
                        out = b[j + 1 :] if way.step > 0 else b[:j]
                        self.value.update(dict.fromkeys(out.tolist(), -np.inf))
                        break
            apart = _APART
            while apart > 1:
                apart //= 2
                at = np.arange((middle % apart) if apart > 1 else 0, len(b))
                at = at[(at - middle) % apart == 0]
                self._climb(self._missing(b[at]))
        self._climb(self._missing(b[new]))
        value = np.array([self.value[one] for one in b.tolist()])
        log_k = np.array(
            [
                self.best[one][0] if one in self.best else -np.inf
                for one in b.tolist()
            ]
        )
        return Along(log_k, value)

    def _missing(self, b: Array) -> Array:
        """Those of ``b`` that are not done, each once."""
        return np.array(sorted({one for one in b.tolist()} - set(self.value)))

    def _start(self, b: Array) -> Array:
        """Where to climb from at each ``b``: on the line through the shapes
        done on either side, or the two nearest, in what gathers at both ends
        (:meth:`_size`)."""
        best = self.best
        if not best:
            best = self.first if self.near is None else self.near.best
        if not best:
            # (every unit at the middle of the ages)
            curve = self.curve
            ages = np.concatenate([curve.start, curve.end])
            middle = float(np.median(ages[np.isfinite(ages)]))
            k = np.zeros((len(b), self.X.shape[1]))
            k[:, 0] = b * middle if self.normal else -b * middle
            return k
        done = np.array(sorted(best))
        k = np.array([best[one] for one in done.tolist()])
        k = k / self._size(done)[:, None]
        if len(done) == 1:
            return self._size(b)[:, None] * k
        i = np.clip(np.searchsorted(done, b), 1, len(done) - 1)
        low, high = np.log(done[i - 1]), np.log(done[i])
        share = np.clip((np.log(b) - low) / (high - low), -1.0, 2.0)[:, None]
        return self._size(b)[:, None] * (k[i - 1] + share * (k[i] - k[i - 1]))

    def _size(self, b: Array) -> Array:
        """What the levels grow as: as the shape does, and for a normal law
        towards a spread without an end as the spread does."""
        return b + 1.0 / b if self.normal else b + 1.0

    def _climb(self, b: Array) -> None:
        """The highest point at each of ``b``, and its value, in ``best`` and
        ``value``."""
        each = max(one._AT_ONCE // len(self.X), 1)
        for i in range(0, len(b), each):
            some = b[i : i + each]
            try:
                k, value = self._climb_at(some, self._start(some))
            except _Fell:
                if len(some) == 1:
                    self.value[float(some[0])] = -np.inf
                    continue
                for at in some:
                    self._climb(np.array([at]))
                continue
            for at, one_k, one_value in zip(some.tolist(), k, value):
                self.best[at], self.value[at] = one_k, float(one_value)

    def _climb_at(self, b: Array, k: Array) -> "tuple[Array, Array]":
        """Newton's steps at each of ``b``, from the lines of ``k``."""
        X, n = self.X, self.curve.n
        sizes = self._sizes(b)
        if sizes is not None:
            # (at the best, what the units ran through before their ranges
            # is worth no more than their number)
            ran = np.max(k @ X.T + sizes[0], axis=1)
            k = np.array(k)
            k[:, 0] -= np.maximum(ran - np.log(np.sum(n)), 0.0)
        value, slope, bend = self._rows(b, k @ X.T, sizes)
        if not np.all(np.isfinite(value)):
            raise _Fell("no value to start from")
        out, best = np.array(k), np.array(value)
        left = np.arange(len(b))
        for _ in range(_STEPS):
            rise = (n * slope) @ X
            H = np.einsum("mi,ij->mij", n * bend, X)
            H = np.einsum("mij,il->mjl", H, X)
            unit = np.sqrt(np.einsum("mjj->mj", H))
            if not (np.all(unit > 0) and np.all(np.isfinite(unit))):
                raise _Fell("level in a coefficient")
            H = H / (unit[:, :, None] * unit[:, None, :])
            # (far off few units may count: the step is still a rise)
            H += _HELD * np.eye(X.shape[1])
            try:
                step = np.linalg.solve(H, (rise / unit)[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                raise _Fell("level in a mix of them") from None
            step = step / unit
            gain = 0.5 * np.sum(rise * step, axis=1)
            moves = step @ X.T
            far = np.max(np.abs(moves), axis=1)
            level = k @ X.T
            reach = np.maximum(_REACH, 2.0 * np.max(np.abs(level), axis=1))
            share = np.minimum(1.0, reach / np.maximum(far, 1e-300))
            share = np.where(gain > 0, share, 0.0)
            size = 1.0 + np.abs(value)
            there = (value, slope, bend)
            for _ in range(_HALVES):
                there = self._rows(b, level + share[:, None] * moves, sizes)
                worse = ~(there[0] >= value - _ROUNDED * size)
                if not worse.any():
                    break
                share = np.where(worse, 0.25 * share, share)
            else:
                share = np.where(worse, 0.0, share)
                there = self._rows(b, level + share[:, None] * moves, sizes)
            k = k + share[:, None] * step
            value, slope, bend = there
            near = gain <= _NEAR * size
            if np.any((share == 0) & ~near):
                raise _Fell("a climb that does not rise")
            done = near & ((share == 0) | (share == 1))
            out[left[done]], best[left[done]] = k[done], value[done]
            if done.all():
                return out, best
            left, b, k = left[~done], b[~done], k[~done]
            value, slope, bend = value[~done], slope[~done], bend[~done]
            if sizes is not None:
                sizes = tuple(v[~done] for v in sizes)
        raise _Fell("a climb that does not arrive")

    def _sizes(self, b: Array) -> Any:
        """The logs of what each unit ran through at each ``b``, for a law
        with a hazard. Where windows end, inequality (3) of ``ph_one_curve``
        is asked: that for each row of covariates twice what its units ran
        through before their ranges is no less than what the windows that end
        have beyond the range."""
        if self.normal:
            return None
        sizes = one._sizes(self.curve, b[:, None])
        if self.kinds is None:
            return sizes
        before, across, window = sizes
        shut = np.isfinite(window)
        ends = np.where(shut, window, -np.inf)
        inside = np.where(shut & np.isfinite(across), across, -np.inf)
        most = np.max(np.maximum(ends, before), axis=1, keepdims=True)
        beyond = np.exp(ends - most) - np.exp(inside - most)
        ran = 2.0 * np.exp(before - most)
        by_group = self._by_kind(self.curve.n * (beyond - ran))
        slack = _ROUNDED * self._by_kind(self.curve.n * (beyond + ran))
        if np.any(by_group > slack):
            raise _NotKnown("windows that end long after the failures")
        return sizes

    def _rows(
        self, b: Array, s: Array, sizes: Any
    ) -> "tuple[Array, Array, Array]":
        """The log-likelihood at each ``b`` with the units at the levels in
        its line of ``s``, and the slope of each unit's share in its level and
        minus its second derivative."""
        curve, at = self.curve, b[:, None]
        exact = curve.exact
        if self.normal:
            value = one._normal_value(curve, at, s)
            slope = np.where(exact, at * one._finite(curve.start) - s, 0.0)
            # (the variance of a whole normal law is 1)
            bend = np.ones_like(s)
            seen = np.isfinite(curve.opens) | np.isfinite(curve.closes)
            for which, low, high, span, sign in (
                (~exact, curve.start, curve.end, curve.across, 1.0),
                (seen, curve.opens, curve.closes, curve.window, -1.0),
            ):
                if which.any():
                    mean, variance = one._mean_and_variance(
                        at * low[which] - s[:, which],
                        at * high[which] - s[:, which],
                        at * span[which],
                    )
                    slope[:, which] += sign * mean
                    bend[:, which] -= variance if sign > 0 else 1.0 - variance
            return value, slope, np.maximum(bend, 0.0)
        value = one._value(curve, at, s, sizes)
        before, across, window = sizes
        ran = np.exp(np.minimum(s + before, 600.0))
        slope, bend = np.where(exact, 1.0, 0.0) - ran, ran
        ranged = np.isfinite(across) & ~exact
        shut = np.isfinite(window)
        for which, span, sign in ((ranged, across, 1.0), (shut, window, -1.0)):
            if which.any():
                first, second = one._slopes(s + np.where(which, span, 0.0))
                slope = slope + sign * np.where(which, first, 0.0)
                bend = bend - sign * np.where(which, second, 0.0)
        return value, slope, bend


def _rows_of(view: Any, terms: _Terms) -> "tuple[Rows, Array]":
    """The rows of the data as a sample's, and their covariates."""
    rows = read_rows(
        view.data, terms.Z, view.distribution.support, times=_times(view)
    )
    factor = np.ones(len(rows.n)) if rows.times is None else rows.times
    opens = np.where(rows.opens > rows.start, rows.opens * factor, -np.inf)
    if terms.log and not rows.start > -np.inf:
        opens = np.where(opens > 0, opens, -np.inf)
    closes = np.where(np.isfinite(rows.closes), rows.closes * factor, np.inf)
    start = np.where(rows.has_low, rows.low * factor, opens)
    end = np.where(rows.has_high, rows.high * factor, closes)
    end = np.where(rows.exact, start, end)
    made = Rows(start, end, opens, closes, rows.n, rows.exact)
    return made, rows.Z


def _is_proven_already(family: str, rows: Rows) -> bool:
    """Whether the kinds of the rows alone leave one peak at most
    (``truncated_regressions``, Theorem 10)."""
    if np.all(np.isinf(rows.tl)) and np.all(np.isinf(rows.tr)):
        return True
    if family in _NORMAL:
        return bool(rows.exact.all())
    running = ~rows.exact & np.isposinf(rows.end)
    return bool(np.all(rows.exact | running) and np.all(np.isinf(rows.tr)))


class Peaks(list):
    """The peaks of a regression, the highest first, each a ``Top``; and the
    ``highest`` value of the curve, which can be at one of its ends."""

    highest: float = np.inf
    #: The curve's highest value where no member has it, or minus infinity;
    #: and which of the parameters run off there: whether the baseline's scale
    #: does, and the columns of the coefficients that do.
    limit: float = -np.inf
    runs_off: "tuple[bool, list[int]]" = (False, [])
    #: Whether the curve is highest at its start, where the law is level over
    #: all the ages, and the fit has gone there.
    level: bool = False
    #: Whether the fit's own value is one that a member can have at its shape:
    #: not where rounding has lost the chance of a row.
    fit_stands: bool = True
    #: Whether a fit at a lower one may go on to a higher: along coefficients
    #: only where a best answer is proven to exist, and else it is told of it.
    to_go_to: bool = True
    #: Whether what the likelihood comes to at the ends of the curve is known
    #: too: not along coefficients.
    ends: bool = True
    #: A place that is no peak where the likelihood is higher than at any of
    #: them, on its way up to a limit.
    beyond: "Top | None" = None
    #: Whether another search may find what this one did not, and the
    #: log-likelihood at some parameters, for what that finds to be checked by.
    look_too: bool = False
    value_at: "Callable[[Any], float] | None" = None


#: The log of what the hazard of a baseline of ``SHAPES`` adds up to by the
#: age 1, of its one parameter; and back.
_LEVELS: "dict[str, tuple[Callable, Callable]]" = {
    "Exponential": (anp.log, anp.exp),
    "Rayleigh": (
        lambda sigma: -anp.log(2.0) - 2.0 * anp.log(sigma),
        lambda a: anp.exp(-0.5 * (a + anp.log(2.0))),
    ),
}
_ON_THE_LEVEL = (PROPORTIONAL_HAZARD, ACCELERATED_FAILURE_TIME)


def _worth(name: str, kind: str) -> float:
    """What a coefficient of such a regression is times, in the log of the
    hazard."""
    sign, scaled = _ENTERS[kind]
    return sign * (SHAPES[name] if scaled else 1.0)


def _with_a_held_shape(name: str, view: Any) -> "_Terms | None":
    """``_log_linear`` for a baseline of ``SHAPES``: ``a`` is its level."""
    if view.kind not in _ON_THE_LEVEL:
        return None
    params, k = view.params, view.k_dist
    keep = np.setdiff1d(np.arange(params.size - k), view.aliased)
    (level, back_to), by = _LEVELS[name], _worth(name, view.kind)

    def back(a: float, b: float, g: Array) -> Array:
        out = np.array(params)
        out[0], out[k + keep] = back_to(a), g / by
        return out

    Z = np.asarray(view.data.Z, dtype=float)[:, keep]
    a, g = float(level(params[0])), by * params[k + keep]
    return _Terms("", False, False, Z, a, 0.0, g, back)


def held_shape_coordinates(
    kind: str, fitter: Any, data: Any, p: int, fixed: "dict[int, float]"
) -> "Coordinates | None":
    """The coordinates in which the likelihood of a regression with a baseline
    of ``SHAPES`` and ``p`` coefficients is concave on ``data``, with the
    parameters ``fixed`` (by position) held at their values: the level and the
    coefficients (``ph_one_curve``, Theorems 2, 4 and 9), or what the hazard
    of each group of units with the same covariates adds up to by the age 1
    (its Theorem 6). ``None`` where neither is known to serve."""
    name = canonical_name(fitter.dist) or ""
    Z = np.asarray(data.Z, dtype=float)
    if name not in SHAPES or kind not in _ON_THE_LEVEL or Z.shape[1] != p:
        return None
    params = np.ones(1 + p)
    view = SimpleNamespace(
        distribution=fitter.dist,
        kind=kind,
        data=data,
        params=params,
        k_dist=1,
        aliased=np.zeros(0, dtype=int),
    )
    with np.errstate(all="ignore"):
        terms = _with_a_held_shape(name, view)
        assert terms is not None
        rows, Z = _rows_of(view, terms)
        X = np.column_stack([np.ones(len(Z)), Z])
        held = held_rows(rows, X, SHAPES[name]) if len(Z) else None
        why = None if held is None else one_peak_by(held)
    (level, back_to), by = _LEVELS[name], _worth(name, kind)
    if why == "levels":
        base = Coordinates(
            frozenset(),
            (),
            lambda p: anp.array([level(p[0])]),
            lambda t: anp.array([back_to(t[0])]),
            {0: lambda v: ((1.0,), float(level(v)))},
        )
        return with_coefficients(base, 1, p, False)
    if why != "groups" or fixed:
        return None
    seen = groups_of(X)[0]
    if np.linalg.matrix_rank(seen) <= p:
        return None
    inverse = np.linalg.inv(seen)

    def to(params: Any) -> Any:
        k = anp.concatenate([anp.array([level(params[0])]), by * params[1:]])
        return anp.exp(anp.dot(seen, k))

    def back(t: Any) -> Any:
        k = anp.dot(inverse, anp.log(t))
        return anp.concatenate([anp.array([back_to(k[0])]), k[1:] / by])

    return Coordinates(frozenset(), tuple(range(1 + p)), to, back, {})


def _along_coefficients(
    name: str, view: Any, terms: _Terms, arrived: bool
) -> "Peaks | None":
    """:func:`peaks_of` for a baseline of ``SHAPES``."""
    if np.all(np.isinf(np.asarray(view.data.t, dtype=float)[:, 1])):
        return None
    rows, Z = _rows_of(view, terms)
    if not len(rows.n) or not Z.shape[1]:
        return None
    middle = np.median(Z, axis=0)
    unit = np.max(np.abs(Z - middle), axis=0, initial=0.0)
    if not np.all(unit > 0):
        return None
    X = np.column_stack([np.ones(len(Z)), (Z - middle) / unit])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    assert terms.back is not None
    own = terms.back

    def params(k: Array) -> Array:
        g = k[1:] / unit
        return np.asarray(own(k[0] - float(middle @ g), 0.0, g), dtype=float)

    g = np.asarray(terms.g, dtype=float)
    k = np.append(terms.a + float(middle @ g), g * unit)
    seen = peaks_along(rows, X, SHAPES[name], k, arrived, params)
    if seen is None:
        return None
    found = Peaks(seen.tops)
    found.highest, found.to_go_to = seen.highest, seen.exists
    found.ends, found.beyond = False, seen.beyond
    found.look_too = not (seen.one or seen.exists)
    if view.kind in _ON_THE_LEVEL:
        level, by = _LEVELS[name][0], _worth(name, view.kind)
        held = held_rows(rows, X, SHAPES[name])
        assert held is not None
        columns = view.k_dist + np.setdiff1d(
            np.arange(view.params.size - view.k_dist), view.aliased
        )

        def value(params: Any) -> float:
            params = np.asarray(params, dtype=float)
            g = by * params[columns]
            first = float(level(params[0])) + float(middle @ g)
            return value_at(held, np.append(first, g * unit))

        found.value_at = value
    return found


def _middle_and_unit(Z: Array) -> tuple[Array, Array]:
    """What the climbs take each covariate about and in units of: its middle,
    and a power of 2 that makes it of the size of 1, so that whole numbers stay
    as far apart as they are (0 for one that does not vary)."""
    middle = np.median(Z, axis=0)
    unit = np.max(np.abs(Z - middle), axis=0, initial=0.0)
    with np.errstate(divide="ignore"):
        return middle, np.exp2(np.round(np.log2(unit)))


def _climb_on(
    curve: Curve, Z: Array, terms: _Terms
) -> "tuple[_Climb, Callable] | None":
    """The climbs along ``curve``, beginning at the fit of ``terms``, and what
    gives the model's parameters of a member (:meth:`_Climb.params`); ``None``
    where the data do not determine every coefficient."""
    middle, unit = _middle_and_unit(Z)
    if not np.all(unit > 0):
        return None
    X = np.column_stack([np.ones(len(Z)), (Z - middle) / unit])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    climb = _Climb(curve, X)
    g = np.asarray(terms.g, dtype=float)
    climb.begin_at(terms.a + float(middle @ g), terms.b, g * unit)
    own = terms.back

    def back(a: float, b: float, g: Array) -> Array:
        g = g / unit
        return own(a - float(middle @ g), b, g) if own else np.array([np.nan])

    return climb, climb.params(back)


def climb_of(
    kind: str, model: Any, terms: _Terms
) -> "tuple[_Climb, Callable] | None":
    """The climbs of a fitted ``model`` of ``kind``, from it on, and what gives
    its parameters of a member; ``None`` where its law has no such curve."""
    family = _LAWS.get((kind, canonical_name(model.distribution) or ""))
    if family is None:
        return None
    rows, Z = _rows_of(model, terms)
    curve = one.curve_from(family, rows) if len(rows.n) else None
    return None if curve is None else _climb_on(curve, Z, terms)


def peaks_of(
    kind: str,
    fitter: Any,
    data: Any,
    params: Array,
    fixed: Any,
    pmap: "dict[str, int]",
    arrived: bool = True,
) -> "Peaks | None":
    """The peaks of the likelihood of a regression of ``kind`` on ``data``;
    ``None`` where the likelihood, or a search along it, is not covered
    (a peak more is never to take a fit with it). ``params`` are some of the
    fitter's, in the coordinates of ``data.Z``, and ``fixed`` those held: only
    coefficients that the data cannot determine may be. ``pmap`` has the place
    of each coefficient."""
    name = canonical_name(fitter.dist) or ""
    family = _LAWS.get((kind, name))
    aliased = getattr(fixed, "aliased", ())
    free = set(fixed) - set(aliased)
    if kind == ACCELERATED_LIFE:
        free -= {fitter.life_parameter}
        if aliased:
            return None
    if (family is None and name not in SHAPES) or free:
        return None
    k = fitter.k_dist
    params = np.asarray(params, dtype=float)
    view = SimpleNamespace(
        distribution=fitter.dist,
        model=fitter,
        kind=kind,
        data=data,
        params=params,
        k_dist=k,
        dist_params=params[:k],
        phi_params=params[k:],
        aliased=np.array([pmap[name] for name in aliased], dtype=int),
        center=0.0,
    )
    try:
        with np.errstate(all="ignore"):
            if _bounded(view):
                return None
            if kind == ACCELERATED_LIFE:
                terms = _life(view)
            elif name in SHAPES:
                terms = _with_a_held_shape(name, view)
            else:
                terms = _log_linear(view)
            if terms is None or terms.back is None:
                return None
            if family is None:
                found = _along_coefficients(name, view, terms, arrived)
                units = float(np.sum(data.n))
                if not found or not _are_its_own(fitter, data, found, units):
                    return None
                return found
            rows, Z = _rows_of(view, terms)
            if not len(rows.n) or _is_proven_already(family, rows):
                return None
            curve = one.curve_from(family, rows)
            if curve is None:
                return None
            made = _climb_on(curve, Z, terms)
            if made is None:
                return None
            climb, params_of = made
            here = -float(fitter.neg_ll(data, *params))
            here = here if np.isfinite(here) else -np.inf
            if len(Z) > _MANY:
                fit = Top(params, here) if arrived else None
                at = terms.b * curve.wide
                found = _of_many(climb, fit, at, here, params_of)
                own_too = _are_its_own(fitter, data, found, len(Z))
                return found if own_too else None
            grid = climb.grid(here)
            grid = climb.known(grid)
            found = Peaks(one.every_peak(curve, climb, params_of, grid))
            limit = climb.limit(grid)
            at = terms.b * curve.wide
            most = float(climb(curve, [at]).value[0]) if at > 0 else -np.inf
            size = 1e-6 * (1.0 + abs(most))
            found.fit_stands = not (np.isfinite(most) and here > most + size)
            start = 2.0 * float(grid[0])
            if not found and terms.b * curve.wide <= start:
                found.level = int(np.argmax(climb(curve, grid).value)) == 0
    except (ArithmeticError, ValueError):
        return None
    if limit is not None:
        middle, unit = _middle_and_unit(Z)
        way = limit[1][1:] / unit
        size = 1e-9 * float(np.max(np.abs(limit[1])))
        place = abs(limit[1][0] - float(middle @ way)) > size
        columns = np.setdiff1d(np.arange(np.shape(data.Z)[1]), view.aliased)
        moved = np.abs(limit[1][1:]) > size
        found.limit = limit[0]
        found.runs_off = (place, columns[moved].tolist())
    found.highest = np.inf if climb.highest is None else climb.highest
    if not _are_its_own(fitter, data, found, float(np.sum(data.n))):
        return None
    return found


def _of_many(
    climb: _Climb, fit: "Top | None", at: float, here: float, params: Any
) -> Peaks:
    """The peaks of many rows: the ``fit``, at the shape ``at``, and each that
    a hump of some of the rows (:meth:`_Climb.some`) leads to, but for the hump
    that the fit is on. All of the rows are only climbed with there. A fit that
    did not arrive at a peak is ``None``, and ``here`` its value."""
    near = climb.some()
    near.first = climb.first
    near.least = here - _TOO_LOW * float(np.sum(climb.curve.n))
    if near.by_group != climb.by_group:
        raise _NotKnown("a group is left out")
    grid = near.known(near.grid(here))
    along = near(near.curve, grid)
    value = along.value
    humps = one._humps(value, np.isfinite(along.log_k))
    found = Peaks([] if fit is None else [fit])
    if fit is not None and humps:
        i = int(np.argmin(np.abs(np.log(grid / at))))
        while 0 < i < len(grid) - 1:
            up = i - 1 + int(np.argmax(value[i - 1 : i + 2]))
            if up == i:
                break
            i = up
        humps = [j for j in humps if abs(i - j) > 1]
    climb.near = near
    apart = _ABOUT * np.log(10.0) / one._A_DECADE
    shapes = [] if fit is None else [at]
    for j in humps:
        b = climb.top(float(grid[j]), apart)
        if b is None or np.any(np.abs(np.log(np.array(shapes) / b)) < 1e-3):
            continue
        shapes.append(b)
        found.append(
            Top(
                params(climb.curve, b, 0.0),
                float(climb(climb.curve, [b]).value[0]),
            )
        )
    found.sort(key=lambda top: -top.log_likelihood)
    if found and humps and int(np.argmax(value)) in humps:
        found.highest = found[0].log_likelihood
    return found


def _are_its_own(
    fitter: Any, data: Any, found: "list[Top]", units: float
) -> bool:
    """Whether the fitter's own likelihood is what each peak has here: the two
    are one, or nothing here is about the fit."""
    for top in found:
        if not np.all(np.isfinite(np.asarray(top.params))):
            return False
        with np.errstate(all="ignore"):
            own = -float(fitter.neg_ll(data, *top.params))
        size = 1.0 + abs(top.log_likelihood) + units
        if not abs(own - top.log_likelihood) <= 1e-6 * size:
            return False
    return True


def only_near(peaks: "Peaks | None", neg_ll: float) -> bool:
    """Whether the likelihood of a fit with ``neg_ll`` only comes near its
    highest value, on the way to what no member is: that is above every one of
    ``peaks``, and no lower than the fit."""
    if peaks is None or not np.isfinite(peaks.limit + neg_ll):
        return False
    level = _NEAR * (1.0 + abs(neg_ll))
    heights = [-neg_ll, *(top.log_likelihood for top in peaks)]
    return peaks.limit >= max(heights) - level


def higher_than(
    peaks: "Peaks | None", neg_ll: float, arrived: bool, within: float
) -> "list[Top]":
    """Those of ``peaks`` that a fit with ``neg_ll`` is to go on to, the
    highest first: higher by more than ``within``, and, if the fit's own search
    did not arrive at a peak (``arrived``), with no end of the curve higher
    still. A value that is not finite, or that no member has, is no answer."""
    if not peaks:
        return []
    least = -neg_ll + within
    if not (np.isfinite(neg_ll) and peaks.fit_stands):
        least, arrived = -np.inf, False
    if not arrived:
        least = max(least, peaks.highest - within)
    return [top for top in peaks if top.log_likelihood > least]


def knows_the_ends(peaks: "Peaks | None") -> bool:
    """Whether the search for ``peaks`` says what the likelihood comes to as
    the parameters run off, so that no other check of that is to be asked.
    Peaks of no curve, as those of a second look, have no ``highest``."""
    return (
        peaks is not None and peaks.ends and bool(np.isfinite(peaks.highest))
    )


def higher_place(
    peaks: "Peaks | None", neg_ll: float, within: float
) -> "Top | None":
    """Where the likelihood is higher, by more than ``within``, than at the
    peak that a fit with ``neg_ll`` is at: a peak, or else a place on the way
    to a limit."""
    if not peaks:
        return None
    higher = higher_than(peaks, neg_ll, True, within)
    if higher:
        return higher[0]
    beyond = peaks.beyond
    if beyond is None or not beyond.log_likelihood > within - neg_ll:
        return None
    return beyond


def to_go_on_to(
    peaks: "Peaks | None", neg_ll: float, arrived: bool, within: float
) -> "list[Top]":
    """:func:`higher_than`, where a fit may go there: one whose search arrived
    at no peak may in any case."""
    if not peaks or (arrived and not peaks.to_go_to):
        return []
    return higher_than(peaks, neg_ll, arrived, within)


def goes_on(peaks: "Peaks | None", further: float, before: float) -> bool:
    """Whether a search that ended at the negative log-likelihood ``further``
    has done better than the one ``before``."""
    stands = np.isfinite(before) and (peaks is None or peaks.fit_stands)
    return bool(further < before - 1e-6 if stands else np.isfinite(further))


def keep_other_peaks(
    model: Any,
    peaks: "Peaks | None",
    params: Array,
    neg_ll: float,
    moved: "Callable[[Array], Array]",
    unit: float,
) -> None:
    """Keep on ``model`` those of ``peaks`` that its fit is not at
    (``other_peaks``), and warn of one that is nearly as high. ``params`` and
    ``neg_ll`` are the fit's, in the coordinates of ``peaks``; ``moved`` takes
    those to the model's, and ``unit`` is what the weights as given make of a
    unit of the log-likelihood."""
    model._optima_of = np.array(model.params, dtype=float)
    if not peaks or model.maximum == "no finite maximum":
        return
    if -_LEVEL_AT_0 <= neg_ll <= _LEVEL_AT_0:
        # (every row is all but certain: the humps are of rounding)
        return
    others = []
    apart = one.others(list(peaks), params, -neg_ll)
    if apart or (len(peaks) == 1 and not higher(neg_ll_of(peaks), neg_ll)):
        # (the fit is at one of them)
        model._n_optima = 1 + len(apart)
    for top in apart:
        with np.errstate(all="ignore"):
            at = np.asarray(moved(np.array(top.params)), dtype=float)
        at[np.isnan(np.asarray(model.params, dtype=float))] = np.nan
        below = how_far_below(-neg_ll, top.log_likelihood)
        if below is None:
            # (above the fit, which is not at the highest)
            below = -neg_ll - top.log_likelihood
        others.append(OtherPeak(at, below * unit))
    model._other_peaks = tuple(others)
    if all(peak.below >= 0 for peak in others):
        # (a fit that is not at the highest has been told so)
        warn_of_a_near_one(model, **_estimated(model))


def neg_ll_of(peaks: "Peaks") -> float:
    """The negative log-likelihood of the highest."""
    return -float(peaks[0].log_likelihood)


def _estimated(model: Any) -> dict:
    """What the two warnings are given of a regression: the names of the
    parameters that were estimated, the fit's values of them, and how a peak's
    are read. (Not the place that stands for the life of an accelerated life
    model, nor a coefficient that the data cannot determine.)"""
    names = model.parameter_names
    known = ~np.isnan(np.asarray(model.params, dtype=float))
    here = [
        i
        for i, name in enumerate(names)
        if known[i] and name not in (*model.fixed, model.life_parameter)
    ]
    return {
        "names": [names[i] for i in here],
        "params": np.asarray(model.params, dtype=float)[here],
        "at": lambda peak: np.asarray(peak.params)[here],
    }


def warn_if_left_out(
    model: Any,
    bounds: npt.ArrayLike,
    values: "Callable[[Any], Any]",
    what: str,
    alpha_ci: float,
    bound: str,
) -> None:
    """:func:`surpyval.univariate.parametric._other_peaks.warn_if_left_out`,
    for a regression."""
    if not model.other_peaks:
        return
    shown = _estimated(model)
    _warn_if_left_out(
        model,
        bounds,
        values,
        what,
        alpha_ci,
        bound,
        rebuilt=lambda peak: model.with_params(
            np.where(np.isnan(peak.params), 0.0, peak.params)
        ),
        names=shown["names"],
        at=shown["at"],
    )
