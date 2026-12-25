"""The likelihood-ratio bounds of a competing-risks regression whose causes
all have hazards that are constant in time and linear in the parameters:
additive on an Exponential baseline (``ExponentialAH``).

The likelihood is the product of the causes', each concave in its own rate
and coefficients within the limits of its support, so it is concave in all of
them together, and the likelihood region is convex
(``additive_hazards._linear_region``). At a covariate row the hazard of a
cause is a linear function of its parameters, and so is their sum, whose
extremes are those of the all-cause cumulative hazard. The incidence of a
cause with the hazard ``a``, beside others that add up to ``b``,

.. math::
    F(t) = a \\, \\frac{1 - e^{-(a + b) t}}{a + b},

rises with ``a`` and falls with ``b``. So its greatest over the region is on
the edge towards a high ``a`` and a low ``b``, and its least on the opposite
one. The edge between two directions is swept, a convex programme for each
point (:class:`Incidence`).

The searches of the other models walk the region from the estimate. A cause
that never failed in a group has its estimate on the limit of its support,
which they could not leave: with 15 lives in each of two groups, an upper
bound was the estimate, 0.181, for 0.310.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval.univariate.regression.additive_hazards._boundary import (
    warn_no_search_from_the_boundary,
    warn_ratio_on_the_boundary,
)
from surpyval.univariate.regression.additive_hazards._linear_region import (
    Edge,
    LinearRegion,
    baseline_is_constant,
    linear_region,
)
from surpyval.utils.warnings import caller_stacklevel

#: The directions, between two linear functions, from whose furthest points
#: the highest is looked for.
_DIRECTIONS = 13


class Together(LinearRegion):
    """The likelihood region of independent ``parts``, the
    :class:`LinearRegion` of each, over the parameters of all in turn; where
    the hazard of none is below 0 at a covariate row, ``row[k]`` what the
    ``k``-th part's reads of its parameters."""

    def __init__(
        self, parts: list[LinearRegion], row: list[npt.NDArray]
    ) -> None:
        sizes = np.cumsum([0] + [part.estimate.size for part in parts])
        frees = np.cumsum([0] + [part.free.size for part in parts])
        places = list(zip(parts, sizes, frees))

        def spread(rows: list[npt.NDArray], at: Any, total: int) -> Any:
            out = np.zeros((sum(len(r) for r in rows), total))
            first = 0
            for r, start in zip(rows, at):
                out[first : first + len(r), start : start + r.shape[1]] = r
                first += len(r)
            return out

        def stacked(name: str) -> tuple[npt.NDArray, npt.NDArray]:
            each = [getattr(part, name) for part in parts]
            return (
                spread([rows for rows, _ in each], frees, int(frees[-1])),
                np.concatenate([offset for _, offset in each]),
            )

        self.estimate = np.concatenate([part.estimate for part in parts])
        self.free = np.concatenate([p.free + size for p, size, _ in places])
        self.failed, self.ended = stacked("failed"), stacked("ended")
        self.n_failed = np.concatenate([part.n_failed for part in parts])
        self.n_ended = np.concatenate([part.n_ended for part in parts])
        self.lived = np.concatenate([part.lived for part in parts])
        self.n_lived = float(sum(part.n_lived for part in parts))
        #: What each part's hazard at the row reads of every parameter
        self.reads = spread(
            [np.atleast_2d(r) for r in row], sizes, int(sizes[-1])
        )
        hazards = self.reads @ self.estimate
        #: Whether the estimate is outside the support at the row
        self.outside = hazards.min() < -1e-9 * np.max(np.abs(hazards))
        rows, offset = stacked("limits")
        held = self.estimate.copy()
        held[self.free] = 0.0
        length = np.linalg.norm(self.reads[:, self.free], axis=1)
        some = length > 0
        self.limits = (
            np.vstack(
                [rows, self.reads[some][:, self.free] / length[some, None]]
            ),
            np.append(offset, (self.reads[some] @ held) / length[some]),
        )
        self.start = self._raised(places)
        self.usable = self.start is not None
        self.top = self.log_likelihood(self.estimate[self.free])[0]
        self._found, self._none = {}, set()

    def _raised(self, places: list) -> npt.NDArray | None:
        """A point with every limit clear: each part's own, its rate raised
        until its hazard at the row is; or as one region's is found."""
        rows, offset = self.limits
        v = np.concatenate([part.start for part, _, _ in places])
        theta = self.estimate.copy()
        theta[self.free] = v
        for (part, _, first), hazard in zip(places, self.reads @ theta):
            if part.free.size and part.free[0] == 0 and not hazard > 0:
                v[first] += 2 * abs(hazard) + abs(v[first])
        if np.all(rows @ v + offset > 0):
            return v
        return self._inside_support()


class Incidence(Edge):
    """The incidence by ``t`` of a cause with the hazard ``cause'theta``
    beside others that add up to ``others'theta``, or less it (``way`` 1 or
    -1), over the edge of ``region`` on which it is greatest."""

    def __init__(
        self,
        region: Together,
        cause: npt.NDArray,
        others: npt.NDArray,
        t: float,
        way: int,
        crit: float,
    ) -> None:
        def value(theta: npt.NDArray) -> tuple[float, tuple[float, float]]:
            a = max(float(cause @ theta), 0.0)
            b = max(float(others @ theta), 0.0)
            share, falls = _share(a + b, t)
            return way * a * share, (share + a * falls, -a * falls)

        super().__init__(
            region,
            way * cause,
            -way * others,
            value,
            crit,
            np.zeros(cause.size),
        )

    def greatest(self) -> float:
        """The greatest value; ``nan`` where it is not found. Along the edge
        the function rises for as long as its slope is ahead of the direction
        in which the point is the furthest."""
        turns = np.sin(np.linspace(0, 0.5 * np.pi, _DIRECTIONS)) ** 2
        points = [self.at(float(turn)) for turn in turns]
        best = max(points)[0]
        if np.any(np.isnan([value for value, _ in points])):
            return np.nan
        ahead = [slope - turn for turn, (_, slope) in zip(turns, points)]
        for i in range(len(turns) - 1):
            if ahead[i] > 0 > ahead[i + 1]:
                top = brentq(
                    lambda turn: np.nan_to_num(self.at(turn)[1] - turn),
                    float(turns[i]),
                    float(turns[i + 1]),
                    xtol=1e-10,
                )
                best = max(best, self.at(top)[0])
        return best


def _share(rate: float, t: float) -> tuple[float, float]:
    """``(1 - exp(-rate t)) / rate`` and its slope in ``rate``."""
    x = rate * t
    if np.isinf(t):
        with np.errstate(divide="ignore"):
            return (1 / rate, -1 / rate**2) if rate > 0 else (np.inf, -np.inf)
    if x < 1e-4:
        return t * (1 - x / 2 + x**2 / 6), -(t**2) * (0.5 - x / 3 + x**2 / 8)
    gone = -np.expm1(-x)
    return gone / rate, (x * np.exp(-x) - gone) / rate**2


class ConstantHazards:
    """The likelihood-ratio bounds of ``model``, a competing-risks
    regression, from ``parts``: each cause's :class:`LinearRegion`, and the
    point its covariates are measured from."""

    def __init__(self, model: Any, parts: list) -> None:
        self.model, self.parts = model, parts

    def _bounds(
        self,
        t: npt.NDArray,
        rows: npt.NDArray,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The bound at each (time, row) pair on cause ``event``'s cumulative
        incidence or the all-cause ``sf``, ``ff`` or ``Hf``. ``nan`` at a row
        where the estimate of a cause's hazard is below 0, outside the model's
        support."""
        model = self.model
        asked = bound
        alpha_ci, bound = signed_side(alpha_ci, bound)
        crit = critical_value(alpha_ci, bound)
        want = (bound != "upper", bound != "lower")
        if on == "sf":
            want = want[::-1]
        if on == "cif":
            est = np.asarray(model.cif(t, rows, event), dtype=float)
        else:
            est = np.asarray(model.Hf(t, rows), dtype=float)
        out = np.full((t.size, 2), np.nan)
        regions: dict[bytes, Together] = {}
        failed, outside = [], 0
        for j in np.flatnonzero(~np.isnan(est)):
            region = regions.get(rows[j].tobytes())
            if region is None:
                region = Together(self._parts(), self._reads(rows[j]))
                regions[rows[j].tobytes()] = region
            if region.outside:
                outside += 1
                continue
            if region.usable:
                out[j] = self._at(region, float(t[j]), event, on, crit, want)
            if np.any(np.isnan(out[j][list(want)])):
                failed.append(float(t[j]))
        if on == "sf":
            out = np.exp(-out[:, ::-1])
        elif on == "ff":
            out = -np.expm1(-out)
        if not np.all(np.isnan(out)):
            warn_ratio_on_the_boundary(
                (f"of cause {k!r}", model.models[k]) for k in model.causes
            )
        if outside:
            warnings.warn(
                f"The likelihood-ratio bound is nan at {outside} of the "
                f"{t.size} points: the hazard of a cause, rate + beta'Z, is "
                "estimated below 0 at the covariate row, which is outside "
                "the model's support. Ask at covariates like those of the "
                "data, or fit a proportional hazards model (ExponentialPH), "
                "whose hazard is positive everywhere.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        if failed:
            warnings.warn(
                "The likelihood-ratio bound could not be found at x = "
                f"{sorted(set(failed))}; nan is returned there. "
                "method='wald' gives a bound in its place.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        if asked == "two-sided":
            return out
        return out[:, 0] if bound == "lower" else out[:, 1]

    def _parts(self) -> list[LinearRegion]:
        return [region for region, _ in self.parts]

    def _reads(self, row: npt.NDArray) -> list[npt.NDArray]:
        """What each cause's hazard at the covariate ``row`` reads of its
        parameters."""
        return [
            part.reads_h([1.0], np.asarray(row, dtype=float) - center)[0]
            for part, center in self.parts
        ]

    def _at(
        self,
        region: Together,
        t: float,
        event: Any,
        on: str,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """The least and the greatest incidence of ``event`` by ``t``, or
        all-cause cumulative hazard there."""
        if t <= 0:
            return 0.0, 0.0
        if on != "cif":
            low, high = region.ends(region.reads.sum(axis=0), crit, want)
            return _of_time(low, t), _of_time(high, t)
        k = list(self.model.causes).index(event)
        cause = region.reads[k]
        others = region.reads.sum(axis=0) - cause
        low = high = np.nan
        if want[0]:
            # (exactly 0 where the cause's hazard can be)
            none = region.most(-cause, crit) >= 0
            edge = Incidence(region, cause, others, t, -1, crit)
            low = 0.0 if none else 0.0 - edge.greatest()
        if want[1]:
            high = Incidence(region, cause, others, t, 1, crit).greatest()
        return low, high


def _of_time(rate: float, t: float) -> float:
    rate = max(rate, 0.0) if not np.isnan(rate) else rate
    return 0.0 if rate == 0 else rate * t


def constant_hazards(model: Any) -> ConstantHazards | None:
    """:class:`ConstantHazards` of a competing-risks regression, or ``None``
    where a cause's hazard is not linear and constant in time, its likelihood
    is not concave (units seen only if they failed before a time) or it keeps
    no data."""
    parts = []
    for k in model.causes:
        m = model.models[k]
        additive = getattr(m, "_is_additive", None)
        if not (callable(additive) and additive()):
            return None
        try:
            search = lr_search(m, reported=False)
        except ValueError:
            return None
        region = linear_region(search)
        if region is None or not baseline_is_constant(region.baseline):
            return None
        center = 0.0 if search.center is None else np.asarray(search.center)
        parts.append((region, center))
    return ConstantHazards(model, parts)


def stuck_on_the_boundary(model: Any) -> bool:
    """Whether a cause of a competing-risks regression that has no
    :class:`ConstantHazards` is an additive hazards fit on the boundary of
    its support, from which the search over every cause's parameters does not
    get away, with a warning (``warn_no_search_from_the_boundary``)."""
    return warn_no_search_from_the_boundary(
        ((f"of cause {k!r}", model.models[k]) for k in model.causes),
        "cause",
        "Fit every cause with ExponentialAH, for which they are found exactly",
    )
