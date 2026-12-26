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
four holds, or a climb does not arrive, nothing is said.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters import _one_curve as one
from surpyval.univariate.parametric.fitters._one_curve import (
    Along,
    Curve,
    Top,
)
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows
from surpyval.utils.aliases import canonical_name

from ._covering import _bounded, _life, _log_linear, _Terms, _times
from ._no_maximum import read_rows
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    ACCELERATED_LIFE,
    PROPORTIONAL_HAZARD,
)

Array = npt.NDArray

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
#: The most that a row's level moves in one step.
_REACH = 20.0
#: How far below its highest a climb may end, as a share of the size of the
#: log-likelihood: Newton's last step squares it.
_NEAR = 1e-9
#: What two sizes that are equal may differ by from rounding.
_ROUNDED = 1e-12


class _NotKnown(ArithmeticError):
    """The likelihood is not known to have one best rest at a shape, or it was
    not reached."""


class _Climb:
    """The curve of a regression, as ``follow`` of ``_one_curve`` gives that
    of a sample: called with a curve and some ``b``. ``X`` has the row of
    covariates of each unit, a 1 first."""

    def __init__(self, curve: Curve, X: Array) -> None:
        self.curve, self.X = curve, X
        self.normal = curve.family in _NORMAL
        seen, group = np.unique(X, axis=0, return_inverse=True)
        group = np.ravel(group)
        #: What was best at each ``b`` so far.
        self.best: "dict[float, Array]" = {}
        #: The highest value at any ``b`` of the first call, the grid.
        self.highest: "float | None" = None
        shut = np.isfinite(curve.closes)
        self.by_group = False
        self.shares: "Array | None" = None
        if self.normal or not shut.any():
            return
        if len(seen) == X.shape[1]:
            self.by_group = True
            self.levels = np.linalg.inv(seen)
            self.groups = [self._of(group == j) for j in range(len(seen))]
        else:
            self.shares = (group == np.arange(len(seen))[:, None]).astype(
                float
            )

    def _of(self, keep: Array) -> Curve:
        """The rows of one group, as a sample of their own."""
        rows = (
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
        value = np.sum([each.value for each in found], axis=0)
        # (where one group's rate has no best the likelihood has no top)
        known = np.all(np.isfinite(levels), axis=0)
        k = self.levels @ np.where(known, levels, 0.0)
        for j in np.flatnonzero(known):
            self.best[float(b[j])] = k[:, j]
        return Along(
            np.where(known, k[0], -np.inf), value + self.curve.density
        )

    # -- a concave function at each shape -------------------------------------

    def _one_climb(self, b: Array) -> Along:
        """Each ``b`` from what was best at the nearest done: outwards from
        the middle of those that are new."""
        order = np.arange(len(b))
        if not self.best:
            middle = int(np.argmin(np.abs(np.log(b))))
            order = np.r_[middle:-1:-1, middle + 1 : len(b)]
        log_k, value = np.empty(len(b)), np.empty(len(b))
        for j in order:
            at = float(b[j])
            k, value[j] = self._climb(at, self._start(at))
            self.best[at], log_k[j] = k, k[0]
        return Along(log_k, value)

    def _start(self, b: float) -> Array:
        """Where to climb from: ``k / b``, which gathers as ``b`` grows, on
        the line through the two nearest shapes done."""
        if not self.best:
            return self._first(b)
        done = np.array(list(self.best))
        apart = np.abs(np.log(done / b))
        near = np.argsort(apart, kind="stable")[:2]
        first = float(done[near[0]])
        k = self.best[first] / first
        if len(near) > 1:
            second = float(done[near[1]])
            share = np.log(b / first) / np.log(first / second)
            if abs(share) <= 1.5:
                k = k + share * (k - self.best[second] / second)
        return b * k

    def _first(self, b: float) -> Array:
        """At the first shape: every unit at the middle of the ages."""
        curve = self.curve
        ages = np.concatenate([curve.start, curve.end])
        middle = float(np.median(ages[np.isfinite(ages)]))
        k = np.zeros(self.X.shape[1])
        k[0] = b * middle if self.normal else -b * middle
        return k

    def _climb(self, b: float, k: Array) -> "tuple[Array, float]":
        """The highest point at ``b`` and its value."""
        at = np.array([[b]])
        sizes: Any = None
        if not self.normal:
            sizes = one._sizes(self.curve, at)
            self._one_highest(sizes)
        X, n = self.X, self.curve.n
        value, slope, bend = self._rows(at, X @ k, sizes)
        if not np.isfinite(value):
            raise _NotKnown("no value to start from")
        size = 1.0 + abs(value)
        for _ in range(_STEPS):
            rise = X.T @ (n * slope)
            H = X.T @ ((n * bend)[:, None] * X)
            unit = np.sqrt(np.diag(H))
            if not (np.all(unit > 0) and np.all(np.isfinite(unit))):
                raise _NotKnown("level in a coefficient")
            try:
                step = np.linalg.solve(H / np.outer(unit, unit), rise / unit)
            except np.linalg.LinAlgError:
                raise _NotKnown("level in a mix of them") from None
            step = step / unit
            left = 0.5 * float(rise @ step)
            moves = X @ step
            share = min(1.0, _REACH / max(float(np.abs(moves).max()), 1e-300))
            level = X @ k
            for _ in range(_HALVES):
                there = self._rows(at, level + share * moves, sizes)
                if there[0] >= value - _ROUNDED * size:
                    break
                share *= 0.25
            else:
                # (no better point along a rising line: at the rounding)
                if left <= _NEAR * size:
                    return k, value
                raise _NotKnown("a climb that does not rise")
            k = k + share * step
            value, slope, bend = there
            size = 1.0 + abs(value)
            if share == 1.0 and 0.0 <= left <= _NEAR * size:
                return k, value
        raise _NotKnown("a climb that does not arrive")

    def _one_highest(self, sizes: tuple) -> None:
        """Ask inequality (3) of ``ph_one_curve`` where windows end: that for
        each row of covariates twice what its units ran through before their
        ranges is no less than what the windows that end have beyond the
        range."""
        if self.shares is None:
            return
        before, across, window = (v[0] for v in sizes)
        shut = np.isfinite(window)
        ends = np.where(shut, window, -np.inf)
        inside = np.where(shut & np.isfinite(across), across, -np.inf)
        most = max(float(np.max(ends)), float(np.max(before)))
        beyond = np.exp(ends - most) - np.exp(inside - most)
        ran = 2.0 * np.exp(before - most)
        by_group = self.shares @ (self.curve.n * (beyond - ran))
        slack = _ROUNDED * (self.shares @ (self.curve.n * (beyond + ran)))
        if np.any(by_group > slack):
            raise _NotKnown("windows that end long after the failures")

    def _rows(
        self, b: Array, s: Array, sizes: Any
    ) -> "tuple[float, Array, Array]":
        """The log-likelihood with each row at its level ``s``, and the slope
        of each row in it and minus its second derivative."""
        curve, at = self.curve, s[None, :]
        exact = curve.exact
        if self.normal:
            value = float(one._normal_value(curve, b, at)[0])
            z = b[0, 0] * one._finite(curve.start) - s
            slope, bend = np.where(exact, z, 0.0), np.ones(len(s))
            seen = np.isfinite(curve.opens) | np.isfinite(curve.closes)
            for which, low, high, span, sign in (
                (~exact, curve.start, curve.end, curve.across, 1.0),
                (seen, curve.opens, curve.closes, curve.window, -1.0),
            ):
                if which.any():
                    mean, variance = one._mean_and_variance(
                        b[0, 0] * low[which] - s[which],
                        b[0, 0] * high[which] - s[which],
                        b[0, 0] * span[which],
                    )
                    slope[which] += sign * mean
                    # (a normal law has 1 where it is whole)
                    bend[which] -= sign * variance
                    if sign < 0:
                        bend[which] += 2.0 * variance - 1.0
            return value, slope, np.maximum(bend, 0.0)
        value = float(one._value(curve, b, at, sizes)[0])
        before, across, window = (v[0] for v in sizes)
        ran = np.exp(np.minimum(s + before, 600.0))
        slope, bend = np.where(exact, 1.0, 0.0) - ran, ran
        ranged = np.isfinite(across) & ~exact
        shut = np.isfinite(window)
        for which, span, sign in ((ranged, across, 1.0), (shut, window, -1.0)):
            if which.any():
                first, second = one._slopes(s[which] + span[which])
                slope[which] += sign * first
                bend[which] -= sign * second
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
    if family in _NORMAL:
        return bool(rows.exact.all())
    running = ~rows.exact & np.isposinf(rows.end)
    return bool(np.all(rows.exact | running) and np.all(np.isinf(rows.tr)))


class Peaks(list):
    """The peaks of a regression, the highest first, each a ``Top``; and the
    ``highest`` value of the curve, which can be at one of its ends."""

    highest: float = np.inf


def peaks_of(
    kind: str,
    fitter: Any,
    data: Any,
    params: Array,
    fixed: Any,
    pmap: "dict[str, int]",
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
    if family is None or free:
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
            life = kind == ACCELERATED_LIFE
            terms = _life(view) if life else _log_linear(view)
            if terms is None or terms.back is None:
                return None
            rows, Z = _rows_of(view, terms)
            if not len(rows.n) or _is_proven_already(family, rows):
                return None
            curve = one.curve_from(family, rows)
            if curve is None:
                return None
            # (each covariate about its middle and of the size of 1)
            middle = np.median(Z, axis=0)
            unit = np.max(np.abs(Z - middle), axis=0, initial=0.0)
            if not np.all(unit > 0):
                return None
            X = np.column_stack([np.ones(len(Z)), (Z - middle) / unit])
            if np.linalg.matrix_rank(X) < X.shape[1]:
                return None

            def back(a: float, b: float, g: Array) -> Array:
                g = g / unit
                return terms.back(a - float(middle @ g), b, g)

            climb = _Climb(curve, X)
            found = Peaks(one.every_peak(curve, climb, climb.params(back)))
    except (ArithmeticError, ValueError):
        return None
    found.highest = np.inf if climb.highest is None else climb.highest
    if not _are_its_own(fitter, data, found, float(np.sum(data.n))):
        return None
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
