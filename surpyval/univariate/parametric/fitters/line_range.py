r"""How far the lines through the most likely curves lie apart.

A probability plot through Turnbull's estimate (``how="MPP"``,
``heuristic="Turnbull"``) needs the curve. Truncated data can have many that
are all the most likely (``nonparametric/_best_range.py``), and then there are
as many lines. ``solve=True`` works out how far their parameters reach. The
theorems are in ``docs/proofs/nonparametric.rst`` (47 to 49). They are worked
out there, and Lean has not checked them.

*The points.* There is one for each age at which some best curve has failures,
but for the last if all have failed by then. The range is over the curves with
failures at every one of these ages, and their limits. (A plot leaves out an
age without failures, so its line jumps where a step becomes 0.)

*Their heights.* On the paper of a family with the standard law :math:`G` a
chance :math:`1 - e^{-H}` is drawn at the height :math:`\psi(H) = G^{-1}(1 -
e^{-H})`. It is concave in :math:`H` if the hazard of :math:`G` does not fall,
as for the smallest and largest extreme values, the logistic and the normal law
(Theorem 47). :math:`H` at an age is a sum of the steps :math:`u`, and the best
curves are all the :math:`u \ge 0` with :math:`M u = b`. With right truncation
the same is read from the last age to the first, and the two laws of extreme
values change places.

*The two numbers.* The slope is :math:`\sum a_i \psi(H_i)`, and the line meets
the height 0 at :math:`\bar x - \bar \psi` / slope. Every parameter is a rising
or falling function of one of the two.

*The search* (:func:`_Search.most`, Theorem 49). That no best curve has a slope
above :math:`G`, or meets 0 beyond :math:`\mu`, says that a sum :math:`\sum c_i
\psi(H_i)` is never above a number. In a box of the :math:`H_i` each
:math:`\psi(H_i)` is under its tangents and over its chord, and the highest sum
is then a linear program, whose multipliers give a bound. Where that does not
settle it the box is cut in two.

*Ends that are not there* (Theorem 48). The slope has no upper limit if some
best curves have next to no failures by the first of the ages, or next to none
left after a later one. Both are seen from the linear programs."""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.nonparametric._best_range import (
    BestCurves,
    NoRange,
    Steps,
    mirrored,
)
from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.maximum_check import MaximumCheck

if TYPE_CHECKING:
    import pandas as pd

_Array = npt.NDArray
_EPS = float(np.finfo(float).eps)
#: The ends are found to this share of the slope, and of the spread of the ages
#: (on the paper)
NEAR = 1e-6
#: The most linear programs that are solved for one end
MOST_PROGRAMS = 3000
#: A step that no best curve has above this is 0 in all of them
_NO_STEP = 1e-7
#: A cumulative hazard that can come down to this can come to 0
_ZERO = 1e-9
#: The rows of a box are let out by this share, so that one that is next to a
#: point is not taken for empty
_LET_OUT = 1e-9
#: Below this a height is held by the end of its box, and by no tangent
_SMALL = 1e-7
_LP = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


class Paper(NamedTuple):
    """The height :math:`\\psi` at a cumulative hazard, its slope and its
    inverse."""

    height: Callable[[_Array], _Array]
    slope: Callable[[_Array], _Array]
    #: The slope far out
    far: float


def _smallest() -> Paper:
    return Paper(np.log, lambda H: 1.0 / H, 0.0)


def _largest() -> Paper:
    def far_left(H: _Array) -> _Array:
        # -log(1 - e^-H), by the form that keeps its digits
        H = np.minimum(H, 700.0)
        return np.where(
            H < 0.7, -np.log(-np.expm1(-H)), -np.log1p(-np.exp(-H))
        )

    def slope(H: _Array) -> _Array:
        # (far out the two factors are e^H and e^-H)
        near = np.minimum(H, 700.0)
        out = 1.0 / (np.expm1(near) * far_left(H))
        return np.where(H > 30.0, 1.0 + 0.5 * np.exp(-near), out)

    return Paper(
        lambda H: np.where(
            H > 30.0,
            H - 0.5 * np.exp(-np.minimum(H, 700.0)),
            -np.log(far_left(H)),
        ),
        slope,
        1.0,
    )


def _logistic() -> Paper:
    return Paper(
        lambda H: H + np.log(-np.expm1(-H)),
        lambda H: -1.0 / np.expm1(-H),
        1.0,
    )


def _normal() -> Paper:
    from scipy.special import ndtri_exp

    def slope(H: _Array) -> _Array:
        z = ndtri_exp(-np.asarray(H, dtype=float))
        return np.exp(0.5 * z * z + 0.5 * np.log(2.0 * np.pi) - H)

    return Paper(lambda H: -ndtri_exp(-np.asarray(H, dtype=float)), slope, 0.0)


#: Why such a fit has no confidence bounds
UNSETTLED = (
    "the data do not settle the line of this probability plot (many Turnbull "
    "curves are all the most likely), and those of a resample do not either"
)

#: By the family: its paper, that for data read from the last age on, and
#: whether its parameters are a scale and a shape (the exponential of where the
#: line meets 0, and the slope) or a place and a spread (that, and 1 / slope)
_FAMILIES = {
    "Weibull": (_smallest, _largest, True),
    "Gumbel": (_smallest, _largest, False),
    "GumbelLEV": (_largest, _smallest, False),
    "LogLogistic": (_logistic, _logistic, True),
    "Logistic": (_logistic, _logistic, False),
    "Normal": (_normal, _normal, False),
    "LogNormal": (_normal, _normal, False),
}


class NoLineRange(ValueError):
    """The range of the lines is not known; the message says why."""


class End(NamedTuple):
    """One end of a range."""

    #: That of a line, or what the lines come near to
    value: float
    #: What no line is beyond
    bound: float
    #: Whether a line is there
    reached: bool


class LineRange(NamedTuple):
    """The ranges of a line's parameters, for ``model.solution.range()``."""

    names: tuple[str, ...]
    lower: npt.NDArray
    upper: npt.NDArray
    #: What no best line is below, and above
    at_least: npt.NDArray
    at_most: npt.NDArray
    lower_reached: npt.NDArray
    upper_reached: npt.NDArray
    #: Why an end is not there, in words
    why: str = ""
    many: bool = True

    @classmethod
    def one_line(cls, names: Any, params: npt.ArrayLike) -> LineRange:
        """The range where the data settle the line."""
        at = np.array(params, dtype=float)
        yes = np.ones(len(at), dtype=bool)
        return cls(tuple(names), at, at, at, at, yes, yes, "", False)

    def table(self, at: "npt.ArrayLike | None" = None) -> "pd.DataFrame":
        """The ends as a table, a row for each parameter."""
        import pandas as pd

        if at is not None:
            raise ValueError(
                "`at` takes ages, for the range of a Turnbull curve: "
                "solution.range() of a line is of its parameters. Leave `at` "
                "out."
            )
        columns = self._fields[1:7]
        return pd.DataFrame(
            {name: getattr(self, name) for name in columns},
            index=pd.Index(self.names, name="parameter"),
        )

    def in_words(self) -> str:
        """One line for a print."""
        if not self.many:
            return "one best curve, and one line"
        return "the data do not settle the line: " + self._each()

    def _each(self) -> str:
        return ", ".join(
            f"{name} {low:.4g} to {high:.4g}"
            for name, low, high in zip(self.names, self.lower, self.upper)
        )

    def warning(self, params: npt.NDArray) -> str:
        """What a fit says."""
        own = ", ".join(f"{n} = {p:.4g}" for n, p in zip(self.names, params))
        return (
            "These data do not settle the line: many curves are all the most "
            "likely, and each has a line of its own. Over them the "
            f"parameters are {self._each()}. "
            + (f"{self.why} " if self.why else "")
            + f"The model's own ({own}) are those of one of these curves, "
            "chosen by a rule and not by the data. See "
            "model.solution.range(), or use how='MLE', which needs no such "
            "curve."
        )

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"names": list(self.names), "why": self.why}
        out["many"] = self.many
        for name in self._fields[1:7]:
            out[name] = np.asarray(getattr(self, name)).tolist()
        return out

    @classmethod
    def from_dict(cls, saved: dict) -> LineRange:
        kinds = [float] * 4 + [bool] * 2
        ends = {
            name: np.array(saved[name], dtype=kind)
            for name, kind in zip(cls._fields[1:7], kinds)
        }
        return cls(
            names=tuple(saved["names"]),
            why=str(saved["why"]),
            many=bool(saved["many"]),
            **ends,
        )


class _Curves(NamedTuple):
    """All the best curves as steps ``u >= 0`` with ``M u = b``, and the
    points that a plot draws through each, in an order in which the cumulative
    hazards rise."""

    M: _Array
    b: _Array
    #: How far ``b`` can be from the best curves' own
    off: _Array
    #: The most that each step can be (infinite for one that is free)
    most: _Array
    #: The cumulative hazard at each point, as the sum of steps
    V: _Array
    #: The ages of the points
    ages: _Array
    #: Whether the data are read from the last age to the first
    back: bool
    #: The pieces given that the steps, and the last of them, are of
    pieces: _Array

    def masses(self, u: _Array, K: int) -> _Array:
        """The curve ``u`` as masses on the ``K`` pieces given."""
        S = np.exp(-np.append(0.0, np.cumsum(u)))
        out = np.zeros(K)
        out[self.pieces[: len(S)]] = S - np.append(S[1:], 0.0)
        return out


def _steps_of(best: BestCurves) -> "tuple[Any, int, bool]":
    """The one group of :class:`BestCurves` with more than one curve, how many
    pieces that nothing holds are on its side, and whether it is read from the
    end."""
    kinds = [group.kind for group in best.split.groups]
    told = [k for k, kind in enumerate(kinds) if kind != "free"]
    if len(told) == 1:
        k = told[0]
        # (the pieces of no window are before one that runs to the end)
        if kinds[k] == "left" and k == len(kinds) - 1:
            return best.steps[k], k, False
        if kinds[k] in ("left", "right"):
            both = best.split.groups[k].rows
            assert both is not None
            right = bool(np.all(both.wl == 0))
            if right and k == 0:
                steps = best.steps[k]
                if kinds[k] == "left":
                    # (one window for all: it can be read from either end)
                    steps = Steps(mirrored(both), best.one[k][::-1])
                return steps, len(kinds) - 1, True
    raise NoLineRange(
        "nothing in the data compares the units of some groups with the "
        "others, so that each group can have any share of the failures, and "
        "how far the lines reach is not worked out for such data"
    )


def curves_to_draw(best: Any, bounds: _Array) -> "tuple[_Curves, _Array]":
    """:class:`_Curves` of ``best`` (``_best_range.BestCurves``), whose pieces
    end at ``bounds[1:]``, and the steps of the curve that stands for them
    all (:func:`_middle`)."""
    steps, spare, back = _steps_of(best)
    width = spare + steps.last
    M = np.hstack([np.zeros((len(steps.b), spare)), steps.M])
    most = np.append(np.full(spare, np.inf), steps.most)
    can = _can_fall(M, steps.b, np.append(np.zeros(spare), steps.u), most)
    u = _middle(M, steps.b, can)
    # The ages at which the pieces end, from the side that is read first
    ends = []
    for g, group in enumerate(best.split.groups):
        stops = np.append(group.starts[1:], best._end(group))
        ends.append(best.split.pieces[stops - 1])
    whole = np.concatenate(ends)
    at = np.append(bounds, np.inf)[whole + 1]
    falls = np.append(can > 0, True)
    V, ages = [], []
    pieces = len(at)
    for k in range(width + 1):
        if not falls[k]:
            continue
        if back:
            # What has failed by the end of the piece is what the curve, read
            # from the end, has left at its start
            hazard, age = np.arange(width) < k, at[pieces - 1 - k]
        else:
            hazard, age = np.arange(width) <= k, at[k]
        if (
            not (hazard[:width] & (can > 0)).any()
            or (not back and k == width)
            or not np.isfinite(age)
        ):
            # (in every best curve all have failed by then, which has no
            # height on the paper)
            continue
        V.append(hazard.astype(float))
        ages.append(age)
    shape = (len(V), width)
    curves = _Curves(
        M, steps.b, steps.off, most, np.array(V).reshape(shape),
        np.array(ages), back, whole[::-1] if back else whole,
    )  # fmt: skip
    return curves, u


def _program(
    goal: _Array,
    M: _Array,
    b: _Array,
    A: "_Array | None" = None,
    top: "_Array | None" = None,
    bounds: Any = (0, None),
) -> Any:
    """``linprog``, for the highest ``goal @ x``."""
    from scipy.optimize import linprog

    return linprog(
        -goal, A, top, M, b, bounds=bounds, method="highs", options=_LP
    )


def _can_fall(M: _Array, b: _Array, u: _Array, most: _Array) -> _Array:
    """Steps of a best curve with a fall wherever some best curve has one, and
    0 where none has."""
    width = len(u)
    free = ~np.isfinite(most)
    u = np.where(free, np.log(2.0), u)
    found, rounds = u > _NO_STEP, [u]
    for _ in range(width):
        left = np.flatnonzero(~found)
        if not len(left):
            break
        # (each counts up to what would show it, so that many show at once)
        goal = np.append(np.zeros(width), np.ones(len(left)))
        rows = np.zeros((len(left), width + len(left)))
        k = np.arange(len(left))
        rows[k, left], rows[k, width + k] = -1.0, 1.0
        size = max(float(np.max(u)), 1e-3)
        answer = _program(
            goal,
            np.hstack([M, np.zeros((len(M), len(left)))]),
            b,
            rows,
            np.zeros(len(left)),
            [(0, None)] * width + [(0, 0.01 * size)] * len(left),
        )
        if answer.status != 0:
            raise NoLineRange("a linear program for the curves failed")
        new = np.maximum(answer.x[:width], 0.0)
        shown = ~found & (new > _NO_STEP)
        if not shown.any():
            break
        found |= shown
        rounds.append(new)
    mean = np.mean(rounds, axis=0)
    return np.where(found, mean, 0.0)


def _middle(M: _Array, b: _Array, inside: _Array) -> _Array:
    """The best curve that stands for all: of these the one that is the most
    likely if, at each age at which some best curve has failures, two more
    units had been watched: one that failed there and one that outlived it (or,
    read from the last age on, one that failed before it). There is one such
    curve, it has failures at each of these ages, and it depends on the data
    alone (Theorem 48 (d)). ``inside`` is any best curve with failures
    there."""
    on = np.flatnonzero(inside > 0)
    u = inside[on].astype(float)
    A = M[:, on]
    _, size, W = finite_svd(A, full_matrices=True)
    rank = int(np.sum(size > 1e-9 * max(float(size.max(initial=0.0)), 1e-300)))
    N = W[rank:].T
    # (the curve given can be a rounding off the best ones)
    u = u + finite_lstsq(A, b - A @ u, rcond=1e-9)[0]

    def height(v: _Array) -> float:
        if np.any(v <= 0):
            return -np.inf
        return float(np.sum(np.log(-np.expm1(-v)) - v))

    high = height(u)
    for _ in range(200):
        if not N.shape[1]:
            break
        slope = N.T @ (1.0 / np.expm1(u) - 1.0)
        bend = N.T @ (N / (4.0 * np.sinh(u / 2.0) ** 2)[:, None])
        step = N @ finite_lstsq(bend, slope, rcond=1e-15)[0]
        share = 1.0
        down = step < 0
        if down.any():
            share = min(1.0, 0.95 * float(np.min(-u[down] / step[down])))
        while share > 1e-12 and height(u + share * step) < high:
            share /= 2.0
        new = u + share * step
        there = height(new)
        if there < high:
            break
        moved = float(np.max(np.abs(new - u) / u))
        u, high = new, there
        if moved < 1e-13:
            break
    out = np.zeros(len(inside))
    out[on] = u
    return out


class _Box(NamedTuple):
    low: _Array
    high: _Array


class _Search:
    """The ends of the slope, and of the place where the line meets 0."""

    def __init__(
        self, curves: _Curves, x: _Array, paper: Paper, inside: _Array
    ) -> None:
        self.curves, self.paper = curves, paper
        self.inside = inside
        # (read from the end the ages fall: the line is turned half round,
        # which leaves its slope as it is)
        self.x = -x if curves.back else x
        self.n = len(x)
        self.mean = float(np.mean(self.x))
        self.a = self.x - self.mean
        self.a = self.a / float(self.a @ self.a)
        self.spread = float(np.ptp(self.x))
        self.free = ~np.isfinite(curves.most)
        #: The curves met that are the furthest, by the end
        self.shown: dict[str, _Array] = {}
        self.box = self._whole()
        with np.errstate(all="ignore"):
            self.edge = [paper.height(end) for end in self.box]
        #: Where the steps that are free first count
        self.from_ = [
            int(np.argmax(curves.V[:, k] > 0))
            for k in np.flatnonzero(self.free)
            if curves.V[:, k].any()
        ]

    # -- the curves ---------------------------------------------------------

    def _whole(self) -> _Box:
        """What the cumulative hazards can be over all the best curves."""
        V, most = self.curves.V, self.curves.most
        low, high = np.zeros(self.n), np.full(self.n, np.inf)
        for i in range(self.n):
            for sign in (1.0, -1.0):
                goal = sign * V[i]
                if sign > 0 and np.any(goal[self.free] > 0):
                    continue
                found = _program(goal, self.curves.M, self.curves.b)
                if found.status != 0:
                    raise NoLineRange("a linear program for the curves failed")
                y = -found.eqlin.marginals
                left = goal - self.curves.M.T @ y
                left = np.maximum(left, 0.0) + 64.0 * _EPS * (
                    1.0 + np.abs(self.curves.M).T @ np.abs(y)
                )
                left[self.free] = 0.0
                top = float(
                    self.curves.b @ y
                    + self.curves.off @ np.abs(y)
                    + left[~self.free] @ most[~self.free]
                )
                if sign > 0:
                    high[i] = top * (1.0 + 64.0 * _EPS)
                else:
                    low[i] = -top * (1.0 - 64.0 * _EPS)
        low = np.maximum.accumulate(np.where(low < _ZERO, 0.0, low))
        high = np.minimum.accumulate(high[::-1])[::-1]
        return _Box(low, high)

    def line(self, u: _Array) -> "tuple[float, float] | None":
        """The slope, and where the line meets 0, of the curve ``u``."""
        H = self.curves.V @ u
        if not np.all(H > 0) or not np.all(np.isfinite(H)):
            return None
        y = self.paper.height(H)
        slope = float(self.a @ y)
        if not np.isfinite(slope):
            return None
        if slope <= 0:
            return 0.0, np.nan
        return slope, self.mean - float(np.mean(y)) / slope

    def near(self, u: _Array) -> "list[_Array]":
        """The curve ``u``, and some a little off it towards one with failures
        at every age, for where ``u`` has none at the first."""
        H = self.curves.V @ u
        if np.all(H > 0):
            return [u]
        return [
            (1.0 - share) * u + share * self.inside
            for share in (1e-2, 1e-4, 1e-7)
        ]

    def limits(self) -> "list[float]":
        """Where the lines meet 0 as the hazard at the first ages goes to 0, or
        that from some age on goes up without an end (Theorem 48 (c))."""
        out = []
        for j in range(1, self.n):
            if self.box.low[j - 1] > 0:
                break
            # (the first j alone, if the next can stay above 0)
            V = self.curves.V
            found = _program(
                np.where(self.free, 0.0, V[j]),
                np.vstack([self.curves.M, V[j - 1]]),
                np.append(self.curves.b, 0.0),
            )
            spare = np.any(self.free & (V[j] > V[j - 1]))
            if found.status == 0 and (-found.fun > _NO_STEP or spare):
                out.append(self.mean - j / self.n / float(self.a[:j].sum()))
        for j in self.from_:
            if j > 0:
                share = (self.n - j) / self.n
                out.append(self.mean - share / float(self.a[j:].sum()))
        return out

    # -- the bound in a box -------------------------------------------------

    def _rows(self, box: _Box, cuts: "list[list[float]]") -> Any:
        """The linear program of a box: the steps and the heights, held by the
        rows ``A (u, y) <= top`` (Theorem 49 (a)). And the rows that are
        tangents, with their point and ages, the chords, and the rows
        of the box."""
        V, n = self.curves.V, self.n
        low, high = box
        width = V.shape[1]
        height, slope = self.paper.height, self.paper.slope
        A: list[_Array] = []
        top: list[float] = []
        tangents: list[tuple[int, float]] = []
        chords: dict[int, int] = {}
        held: dict[tuple[int, int], int] = {}

        def add(u: _Array, y: "list[tuple[int, float]]", t: float) -> None:
            row = np.append(u, np.zeros(n))
            for i, v in y:
                row[width + i] = v
            A.append(row)
            top.append(t + (_LET_OUT * (1.0 + abs(t)) if y else 0.0))

        for i in range(n):
            if high[i] <= _SMALL:
                # (so steep there that the height is held by its end alone)
                row = float(height(high[i : i + 1])[0])
                tangents.append((i, np.inf))
                add(np.zeros(width), [(i, 1.0)], row)
                continue
            at = np.array(sorted(set(cuts[i])))
            rise, over = slope(at), height(at)
            for t, r, h in zip(at, rise, over):
                tangents.append((i, float(t)))
                add(-r * V[i], [(i, 1.0)], float(h - r * t))
        for i in range(n):
            if high[i] < np.inf:
                held[i, 1] = len(A)
                add(V[i], [], float(high[i]) * (1.0 + _LET_OUT))
            if low[i] <= 0:
                continue
            held[i, -1] = len(A)
            add(-V[i], [], -float(low[i]) * (1.0 - _LET_OUT))
            base = float(height(low[i : i + 1])[0])
            chord = self.paper.far
            if high[i] < np.inf:
                chord = 0.0
                if high[i] > low[i] * (1.0 + 1e-12):
                    up = float(height(high[i : i + 1])[0]) - base
                    chord = up / float(high[i] - low[i])
            # (under the chord, whatever its rounding)
            chord *= 1.0 - 1e-12
            chords[i] = len(A)
            add(chord * V[i], [(i, -1.0)], chord * float(low[i]) - base)
        for i in range(n - 1):
            add(np.zeros(width), [(i, 1.0), (i + 1, -1.0)], 0.0)
            more = V[i + 1] - V[i]
            if low[i] > 0:
                r = float(slope(low[i : i + 1])[0]) * (1.0 + 1e-12)
                add(-r * more, [(i, -1.0), (i + 1, 1.0)], 0.0)
            if high[i + 1] < np.inf:
                r = float(slope(high[i + 1 : i + 2])[0]) * (1.0 - 1e-12)
                add(r * more, [(i, 1.0), (i + 1, -1.0)], 0.0)
        return np.array(A), np.array(top), tangents, chords, held

    def _bound(self, c: _Array, program: Any, found: Any) -> float:
        """A number that ``c @ psi(H)`` is above for no curve of the box, by
        the multipliers of the program: weak duality, rounding counted
        (Theorem 49 (b))."""
        A, top, tangents, chords, held = program
        width = self.curves.V.shape[1]
        pay = np.maximum(-found.ineqlin.marginals, 0.0)
        pay[pay < 4.0 * _EPS] = 0.0
        y = -found.eqlin.marginals
        own: dict[int, int] = {}
        for row, (i, t) in enumerate(tangents):
            if i not in own or pay[row] > pay[own[i]]:
                own[i] = row
        # The heights have no ends of their own, so that what is left of each
        # has to be 0. It is put on a tangent
        left = c - A[:, width:].T @ pay
        least = 32.0 * _EPS * (1.0 + np.abs(c))
        for i in np.flatnonzero(np.abs(left) > least).tolist():
            there = pay[own[i]] + left[i]
            pay[own[i]] = max(there, 0.0)
            if there < 0 and i in chords:
                pay[chords[i]] -= there
        left = c - A[:, width:].T @ pay
        # A free step may not gain. Some of a tangent is changed for one
        # further out, which rises less
        most = self.curves.most
        extra = 0.0
        gain = -(A[:, :width].T @ pay)
        gain -= self.curves.M.T @ y
        size = np.abs(A[:, :width]).T @ pay
        size = size + np.abs(self.curves.M).T @ np.abs(y)
        gain += 32.0 * _EPS * size
        spare = pay.copy()
        for k in np.flatnonzero(self.free).tolist():
            if gain[k] <= 0:
                continue
            paid = self._paid(
                float(gain[k]), k, spare, top, tangents, own, held
            )
            if paid is None:
                return np.inf
            cost, i, row, used = paid
            extra += cost
            spare[row] -= used
            gain -= gain[k] * self.curves.V[i]
        tied = ~self.free
        bound = float(top @ pay) + float(self.curves.b @ y) + extra
        bound += float(self.curves.off @ np.abs(y))
        bound += float(np.maximum(gain[tied], 0.0) @ most[tied])
        # (heights come from a library, good to some units of the last place)
        size_ = float((np.abs(top) + 1.0) @ pay + self.curves.b @ np.abs(y))
        tall = 1.0 + float(np.max(np.abs(top)))
        bound += 128.0 * _EPS * size_
        # (what is left of a height is paid for by the most that it can be off
        # 0, where it has ends)
        out = np.abs(left) > least
        for i in np.flatnonzero(out).tolist():
            ends = np.array([self.edge[0][i], self.edge[1][i]])
            if not np.all(np.isfinite(ends)):
                return np.inf
            bound += float(abs(left[i]) * np.max(np.abs(ends)))
        return bound + float(np.abs(left[~out]).sum()) * tall

    def _paid(
        self,
        gain: float,
        k: int,
        pay: _Array,
        top: _Array,
        tangents: Any,
        own: "dict[int, int]",
        held: "dict[tuple[int, int], int]",
    ) -> "tuple[float, int, int, float] | None":
        """What it costs to take the ``gain`` off the free step ``k``, by a
        change of the multipliers ``pay`` at one height: by its box, or by some
        of its tangent given for one further out, which rises less. With which
        height it is, and the multiplier that is used up, and by how much."""
        best: "tuple[float, int, int, float] | None" = None
        for i in np.flatnonzero(self.curves.V[:, k] > 0).tolist():
            row, used = own[i], 0.0
            if (i, 1) in held:
                cost = gain * float(top[held[i, 1]])
            elif (i, -1) in held and pay[held[i, -1]] >= gain:
                row, used = held[i, -1], gain
                cost = -gain * float(top[row])
            elif np.isfinite(t := tangents[own[i]][1]):
                two = np.array([t, 1e6 * (1.0 + t)])
                r, h = self.paper.slope(two), self.paper.height(two)
                less = float(r[0] - r[1])
                if less <= 0 or gain / less > pay[row]:
                    continue
                used, base = gain / less, h - r * two
                cost = used * float(base[1] - base[0])
            else:
                continue
            if best is None or cost < best[0]:
                best = cost, i, row, used
        return best

    def _relaxed(
        self, c: _Array, box: _Box, enough: float
    ) -> "tuple[float, _Array | None, _Array]":
        """The bound of ``c @ psi(H)`` in a box, a curve there, and how much
        each height is out at it. The tangents are laid where the program
        needs them, until the bound is ``enough`` or they are not at fault."""
        cuts: list[list[float]] = []
        H = self.curves.V @ self.inside
        for i in range(self.n):
            ends = [float(v) for v in (box.low[i], box.high[i])]
            at = [v for v in ends if 0 < v < np.inf]
            inside = float(np.clip(H[i], ends[0], min(ends[1], 1e300)))
            cuts.append(at + [inside] if inside > 0 else at or [1.0])
        bound, u, out = np.inf, None, np.zeros(self.n)
        for _ in range(12):
            program = self._rows(box, cuts)
            A, top = program[:2]
            goal = np.append(np.zeros(len(self.free)), c)
            M = np.hstack(
                [self.curves.M, np.zeros((len(self.curves.b), self.n))]
            )
            ends_ = [(0, None)] * len(self.free) + [(None, None)] * self.n
            found = _program(goal, M, self.curves.b, A, top, ends_)
            self.programs += 1
            if found.status != 0:
                # (what the solver says of a box is not taken on trust)
                empty, there = self._is_empty(box)
                if empty:
                    return -np.inf, None, out
                plain = self._plain(c, box)
                return min(bound, plain), there if u is None else u, out
            bound = min(bound, self._bound(c, program, found))
            u = np.maximum(found.x[: len(self.free)], 0.0)
            y = found.x[len(self.free) :]
            H = self.curves.V @ u
            with np.errstate(all="ignore"):
                out = c * (y - self.paper.height(H))
            # (at a hazard of 0 the height is minus infinity)
            out = np.where(H > 0, out, np.where(c != 0, np.inf, 0.0))
            if bound <= enough:
                break
            high = (c > 0) & (out > 0.02 * max(bound - enough, 0.0)) & (H > 0)
            need = [
                i
                for i in np.flatnonzero(high).tolist()
                if box.high[i] > _SMALL
                and H[i] > 1e-3 * min(cuts[i])
                and min(abs(H[i] - t) / t for t in cuts[i]) > 1e-9
            ]
            if not need:
                break
            for i in need:
                cuts[i].append(float(H[i]))
        return bound, u, out

    def _plain(self, c: _Array, box: _Box) -> float:
        """A bound in a box from the two ends of each height alone."""
        with np.errstate(all="ignore"):
            ends = np.array([self.paper.height(end) for end in box])
            each = np.where(c == 0, 0.0, c * ends).max(axis=0)
        bound = float(each.sum())
        return np.inf if np.isnan(bound) else bound + 1e-9 * (1 + abs(bound))

    def _is_empty(self, box: _Box) -> "tuple[bool, _Array | None]":
        """Whether no best curve is in a box, shown by multipliers as a bound
        is: what the least is by which its ends have to be let out for one to
        be in it. And that curve."""
        V, curves = self.curves.V, self.curves
        ended = np.isfinite(box.high)
        A = np.vstack([V[ended], -V])
        top = np.append(box.high[ended], -box.low)
        goal = np.append(np.zeros(V.shape[1]), -1.0)
        found = _program(
            goal,
            np.hstack([curves.M, np.zeros((len(curves.b), 1))]),
            curves.b,
            np.hstack([A, -np.ones((len(A), 1))]),
            top,
        )
        if found.status != 0:
            return False, None
        there = np.maximum(found.x[:-1], 0.0)
        pay = np.maximum(-found.ineqlin.marginals, 0.0)
        pay[pay < 4.0 * _EPS] = 0.0
        y = -found.eqlin.marginals
        pay = pay / max(float(pay.sum()), 1.0)
        for k in np.flatnonzero(self.free):
            # (a free step may not gain: a rounding is taken off the lower
            # ends that it is in)
            gain = float(-(A[:, k] @ pay))
            gain += 32.0 * _EPS * float(np.abs(A[:, k]) @ pay)
            if gain <= 0:
                continue
            lower = np.where(A[:, k] < 0, pay, 0.0)
            row = int(np.argmax(lower))
            if lower[row] < 2.0 * gain:
                return False, there
            pay[row] -= 2.0 * gain
        gain = -(A.T @ pay) - curves.M.T @ y
        gain += 32.0 * _EPS * (np.abs(A).T @ pay)
        gain += 32.0 * _EPS * (np.abs(curves.M).T @ np.abs(y))
        if np.any(gain[self.free] > 0):
            return False, there
        tied = ~self.free
        less = float(top @ pay + curves.b @ y + curves.off @ np.abs(y))
        less += float(np.maximum(gain[tied], 0.0) @ curves.most[tied])
        less += 128.0 * _EPS * float(np.abs(top) @ pay + curves.b @ np.abs(y))
        return less < 0, there

    def _cut(self, c: _Array, box: _Box, u: _Array, out: _Array) -> Any:
        """The box in two, at the height that is the most out under its
        chord."""
        wide = box.high > np.maximum(box.low * (1.0 + 1e-9), 1e-300)
        bare = (box.low <= 0) & (self.curves.V @ u <= 0)
        gap = np.where(wide & ((c < 0) | bare), out, -np.inf)
        if not np.any(gap > 0):
            if not np.any(wide):
                return None
            # (nothing says where: the one that is open the widest)
            with np.errstate(all="ignore"):
                open_ = self.paper.height(box.high) - self.paper.height(
                    box.low
                )
            gap = np.where(wide, open_, -np.inf)
        i = int(np.argmax(gap))
        low, high = float(box.low[i]), float(box.high[i])
        at = float(self.curves.V[i] @ u)
        if low <= 0:
            # (nearer to 0 faster and faster)
            top = min(high, 0.1)
            at = min(0.5 * at, 0.5 * high) if at > 0 else top**1.5
        elif high == np.inf:
            at = 4.0 * max(at, low)
        else:
            # (as the heights are: by the ratio)
            part = np.log(at / low) / np.log(high / low) if at > low else 0.0
            at = low * (high / low) ** float(np.clip(part, 0.2, 0.8))
        if not low < at < high:
            return None
        k = np.arange(self.n)
        under = np.where(k <= i, np.minimum(box.high, at), box.high)
        over = np.where(k >= i, np.maximum(box.low, at), box.low)
        return _Box(box.low, under), _Box(over, box.high)

    def most(
        self,
        goal: Callable[[], "tuple[_Array, float]"],
        look: Callable[[_Array], None],
    ) -> float:
        """How much ``c @ psi(H)`` can be above the number ``r``, over all the
        best curves, with ``c, r = goal()``: at most 0 where the search came to
        its end. ``look`` is shown each curve met, and may move the goal
        outwards, by which no box that was done with has to be looked at
        again."""
        self.programs = 0
        count = itertools.count()
        heap: list[Any] = [(-np.inf, next(count), self.box)]
        while heap and self.programs < MOST_PROGRAMS:
            before, _, box = heapq.heappop(heap)
            c, r = goal()
            bound, u, out = self._relaxed(c, box, r)
            if u is not None:
                for v in self.near(u):
                    look(v)
            c, r = goal()
            if bound <= r:
                continue
            parts = None if u is None else self._cut(c, box, u, out)
            if parts is None:
                # (too narrow to cut)
                heapq.heappush(heap, (before, next(count), box))
                break
            for part in parts:
                heapq.heappush(heap, (-bound, next(count), part))
        if not heap:
            return 0.0
        c, r = goal()
        worst = 0.0
        for _, _, box in heap:
            bound = self._relaxed(c, box, r)[0]
            worst = max(worst, bound - r)
        return worst

    # -- the ends -----------------------------------------------------------

    def slopes(self) -> "tuple[End, End]":
        """The lowest and the highest slope."""
        found = {"u": self.inside, "low": self.line(self.inside)}
        assert found["low"] is not None
        low = high = found["low"][0]

        def lower(u: _Array) -> None:
            nonlocal low
            line = self.line(u)
            if line is not None and line[0] < low:
                low, self.shown["level"] = line[0], u

        def higher(u: _Array) -> None:
            nonlocal high
            line = self.line(u)
            if line is not None and line[0] > high:
                high, self.shown["steep"] = line[0], u

        if 0 in self.from_:
            # Theorem 48 (b): less and less as the free step rises
            least = 0.0
            if self.paper.far > 0:
                # (that step says nothing of the slope of the hazards)
                goal = self.a @ self.curves.V
                goal = np.where(
                    np.abs(goal) < 1e-12 * np.abs(goal).max(), 0, goal
                )
                out = _program(-goal, self.curves.M, self.curves.b)
                if out.status != 0:
                    raise NoLineRange("a linear program for the line failed")
                least = self.paper.far * max(float(out.fun), 0.0)
            least = least if least > 1e-9 * low else 0.0
            bottom = End(least, least * (1.0 - 1e-9), False)
        elif self._can_be_level():
            bottom = End(0.0, 0.0, False)
        else:
            over = self.most(lambda: (-self.a, -low * (1.0 - NEAR)), lower)
            # (a slope is never below 0)
            least = max(low * (1.0 - NEAR) - over, 0.0)
            bottom = End(low, least, True)
        if self.steep():
            return bottom, End(np.inf, np.inf, False)
        over = self.most(lambda: (self.a, high * (1.0 + NEAR)), higher)
        return bottom, End(high, high * (1.0 + NEAR) + over, True)

    def steep(self) -> bool:
        """Whether the slope has no upper limit (Theorem 48 (a))."""
        return bool(self.box.low[0] <= 0 or any(j > 0 for j in self.from_))

    def _same(self) -> "tuple[_Array, _Array]":
        """The curves with no failures between the first point and the last."""
        V = self.curves.V
        M = np.vstack([self.curves.M, V[-1] - V[0]])
        return M, np.append(self.curves.b, 0.0)

    def _can_be_level(self) -> bool:
        """Whether some best curves have next to no failures after the first
        age: the line of these is next to level."""
        M, b = self._same()
        found = _program(np.zeros(M.shape[1]), M, b)
        return bool(found.status == 0)

    def places(self, least_slope: float) -> "tuple[End, End]":
        """The first and the last place at which a line meets 0."""
        own = self.line(self.inside)
        assert own is not None
        ends: dict[float, End] = {}
        limits = self.limits()
        open_ = {-1.0: 0 in self.from_, 1.0: False}
        if least_slope <= 0 and 0 not in self.from_:
            M, b = self._same()
            for sign in (-1.0, 1.0):
                # (a level line above 0 meets it at minus infinity)
                found = _program(-sign * self.curves.V[0], M, b)
                if found.status != 0:
                    continue
                H = np.array([-sign * -found.fun])
                over = float(self.paper.height(np.maximum(H, 1e-300))[0])
                open_[sign] = bool(-sign * over > 1e-9)
        for sign in (-1.0, 1.0):
            if open_[sign]:
                ends[sign] = End(sign * np.inf, sign * np.inf, False)
                continue
            best = [own[1]]
            edge = max((sign * v for v in limits), default=-np.inf)

            def look(u: _Array, sign: float = sign, best: Any = best) -> None:
                line = self.line(u)
                if line is not None and sign * line[1] > sign * best[0]:
                    best[0] = line[1]
                    self.shown["first" if sign < 0 else "last"] = u

            def goal(
                sign: float = sign, best: Any = best, edge: float = edge
            ) -> "tuple[_Array, float]":
                far = max(sign * best[0], edge) + NEAR * self.spread
                c = 1.0 / self.n + (sign * far - self.mean) * self.a
                return -sign * c, 0.0

            over = self.most(goal, look)
            value = max(sign * best[0], edge)
            bound = value + NEAR * self.spread
            if over > 0:
                bound += over / least_slope if least_slope > 0 else np.inf
            ends[sign] = End(
                sign * value, sign * bound, bool(sign * best[0] >= edge)
            )
        return ends[-1.0], ends[1.0]


#: What ``maximum_check()`` says of such a fit
_NO_PROOF = MaximumCheck.not_known(
    "the data do not settle the line: it is one of many that go through the "
    "most likely curves, and model.solution.range() says how far they reach"
)


def best_lines(model: Any, rows: tuple) -> "dict[str, Any] | None":
    """What a fit with ``solve=True`` ends with where many curves of the
    ``rows`` are the most likely: the parameters of the line through the one
    that stands for all (:func:`_middle`), and the range. ``None`` where there
    is one such curve. Refused, with the reason, where the range is not
    known."""
    from surpyval.univariate.nonparametric import _curve_range
    from surpyval.univariate.nonparametric._turnbull_npmle import (
        NOT_UNIQUE,
        UNDETERMINED,
    )
    from surpyval.univariate.nonparametric.turnbull import _not_settled

    x, c, n, t = rows
    data = {"x": x, "c": c, "n": n, "t": t}
    out, said = _curve_range.best_one(data)
    if out["npmle"] == UNDETERMINED:
        raise _refused(_not_settled(said["npmle_reason"], said["free"]))
    if out["npmle"] != NOT_UNIQUE:
        return None
    dist, info = model.dist, model.fitting_info
    if info["rr"] != "y":
        raise _refused(
            "it is worked out for rr='y' alone, the distances from the line "
            "along the axis of the chance. Use rr='y', the default"
        )
    if info["on_d_is_0"]:
        raise _refused(
            "it is worked out for the ages of failures alone. Leave "
            "on_d_is_0 out"
        )
    if info["turnbull_estimator"] == "Nelson-Aalen":
        raise _refused(
            "it is that of the lines through the most likely curves "
            "themselves, and turnbull_estimator='Nelson-Aalen' asks for "
            "another curve. Use turnbull_estimator='Kaplan-Meier'"
        )
    if dist.name not in _FAMILIES or model.zi or model.lfp:
        raise _refused(
            f"it is worked out for {', '.join(_FAMILIES)}, with no option "
            "such as zi"
        )
    try:
        best = _curve_range.curves_of(data, out)
        found, ages, H, back = line_range(dist, best, out["bounds"])
    except (NoRange, NoLineRange) as why:
        raise _refused(str(why)) from None
    if found is None:
        return {"_few": ages}
    papers = _FAMILIES[dist.name]
    paper = (papers[1] if back else papers[0])()
    with np.errstate(all="ignore"):
        y = paper.height(H) * (-1.0 if back else 1.0)
        line = np.polyfit(dist.mpp_x_transform(ages), y, 1)
    params = np.array(dist.unpack_rr(line, "y"), dtype=float)
    # (the line is drawn through a best curve, and not through one that is
    # worked out from it)
    info["turnbull_estimator"] = "Kaplan-Meier"
    return {
        "params": params,
        "gamma": 0.0,
        "_line_range": found,
        "_proof": _NO_PROOF,
    }


def _refused(why: str) -> ValueError:
    return ValueError(
        "solve=True gives the range that the line has over all the most "
        f"likely curves, and for this fit it is not known: {why}. Or use "
        "how='MLE', which needs no such curve."
    )


def line_range(dist: Any, best: Any, bounds: _Array) -> Any:
    """The :class:`LineRange` of ``dist`` over the curves ``best``, and the
    ages, the cumulative hazards at them of the curve that stands for them
    all, and whether those are read from the last age to the first."""
    curves, inside = curves_to_draw(best, bounds)
    with np.errstate(all="ignore"):
        x = np.asarray(dist.mpp_x_transform(curves.ages), dtype=float)
    shown = np.isfinite(x)
    curves = curves._replace(V=curves.V[shown], ages=curves.ages[shown])
    if len(np.unique(curves.ages)) < 2:
        return None, curves.ages, np.zeros(0), curves.back
    family = _FAMILIES[dist.name]
    paper = (family[1] if curves.back else family[0])()
    scale_shape = family[2]
    search = _Search(curves, x[shown], paper, inside)
    with np.errstate(all="ignore"):
        low, high = search.slopes()
        first, last = search.places(low.bound)
    if curves.back:
        first, last = (
            End(-end.value, -end.bound, end.reached) for end in (last, first)
        )
    place, slope = (first, last), (low, high)
    if scale_shape:
        place = tuple(_through(np.exp, end) for end in place)  # type: ignore
    else:
        slope = tuple(  # type: ignore[assignment]
            _through(lambda v: 1.0 / v if v > 0 else np.inf, end)
            for end in (high, low)
        )
    both = (place, slope)
    ends: dict[str, Any] = {
        name: np.array([getattr(pair[k], what) for pair in both])
        for name, what, k in (
            ("lower", "value", 0),
            ("upper", "value", 1),
            ("at_least", "bound", 0),
            ("at_most", "bound", 1),
            ("lower_reached", "reached", 0),
            ("upper_reached", "reached", 1),
        )
    }
    why = _why(search, curves, dist.parameter_names[1], scale_shape)
    found = LineRange(names=tuple(dist.parameter_names), why=why, **ends)
    return found, curves.ages, curves.V @ inside, curves.back


def _through(f: Callable[[float], float], end: End) -> End:
    return End(float(f(end.value)), float(f(end.bound)), end.reached)


def _why(search: _Search, curves: _Curves, name: str, shape: bool) -> str:
    """Why the slope has no upper limit, if so, for a reader of the fit."""
    if not search.steep():
        return ""
    ages, back = curves.ages, curves.back
    runs = f"{name} has no upper limit" if shape else f"{name} can come to 0"
    if search.box.low[0] <= 0:
        which = "survivors past" if back else "failures at"
        which += f" {ages[0]:.4g}"
    else:
        j = min(j for j in search.from_ if j > 0)
        which = "failures at" if back else "survivors past"
        which += f" {ages[j]:.4g}"
    return (
        f"Some of these curves have next to no {which}, and the fewer there "
        f"are the steeper the line: so {runs}."
    )
