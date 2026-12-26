"""The likelihood-ratio region of a ``ChangePoint`` fit, for the bounds
on a function of its parameters.

The region of a change-point model is long and curved: a slower base
curve with a small ``ratio`` fits nearly as well as a faster one with a
large ``ratio``, and the shared search, which starts from the region's
boundary along straight rays from the estimate, can stop part of the way
along it (#1922: 1.175 for an upper bound of 1.493 at 99%).

One direction of the region is known in closed form. With the shape of
the curve held (its other parameters and ``ratio``), the failures of a
Poisson process expected over the observation, ``M``, scale with one
amplitude, and the log-likelihood is ``n log M - M`` plus a constant: its
maximum is at ``M = n``, and it is ``d`` below that where

    r - 1 - log(r) = d / n,      r = M / n,

whose two roots are ``-W(-exp(-1 - d / n))``, ``W`` the two real branches
of Lambert's function (Cook and Lawless 2007, section 3.2, for the
profile over the amplitude). A function's extreme over the region is then
the extreme, over the shape alone, of the function at one of those two
roots. It is smooth and has no constraint: at the edge of the region the
two roots meet, and move apart as a square root inwards, so the extreme
is inside.

Once a fit, ``ChangePointRegion`` follows the best shape at each value of
each of the shape's parameters, outwards from the estimate. It works the
function out along those paths and searches from its peaks by the simplex
method of Nelder and Mead. Where that is further out than the shared
search's own answer, the shared search runs once more from there. The
further answer is the bound, and the check after the search is as it is
for every other model.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import lambertw

from surpyval._likelihood_ratio.check import instead_text, side_text
from surpyval._likelihood_ratio.search import (
    critical_value,
    signed_side,
)
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval.utils.own_law import known_class
from surpyval.utils.warnings import caller_stacklevel

#: By a base model's class: the position of the parameter that scales it
#: (the other parameters held), and the parameters at which its cumulative
#: intensity is ``c`` times that at ``p``.
_AMPLITUDE: dict[str, tuple[int, Callable[[npt.NDArray, float], Any]]] = {
    "GoelOkumoto": (0, lambda p, c: (p[0] * c, *p[1:])),
    "YamadaDelayedS": (0, lambda p, c: (p[0] * c, *p[1:])),
    "RayleighDefects": (0, lambda p, c: (p[0] * c, *p[1:])),
    "InflectionS": (0, lambda p, c: (p[0] * c, *p[1:])),
    "HPP": (0, lambda p, c: (p[0] * c, *p[1:])),
    "Duane": (1, lambda p, c: (p[0], p[1] * c, *p[2:])),
    "CrowAMSAA": (0, lambda p, c: (p[0] * c ** (-1.0 / p[1]), *p[1:])),
    "CoxLewis": (0, lambda p, c: (p[0] + np.log(c), *p[1:])),
    "MusaOkumoto": (1, lambda p, c: (p[0] * c, p[1] / c, *p[2:])),
}

#: The simplex search is started again from where it ended, at most this
#: many times, until that moves the function out by less than ``_GAIN``.
_RESTARTS = 4
_GAIN = 1e-6
#: The point given to the shared search is this share of the critical
#: value inside the region, so that rounding does not put it outside.
_INSIDE = 1e-10
#: The path along a coordinate of the shape (``_path``) goes this far from
#: the estimate in it, and its steps grow from a third of the Wald standard
#: error (at most ``_STEP``) by this factor past four of them.
_REACH = 9.0
_STEP = 0.25
#: A search over the shape goes no further than this past the paths in any
#: coordinate: further out the curve is its limit to 1e-8, and a difference
#: of two cumulative intensities has lost its digits.
_LIMIT = 11.0
#: How small the ``1 + psi`` of an ``InflectionS`` can be for its likelihood
#: to keep seven digits, ``psi`` itself being a double.
_RESOLVED = 1e-9
#: The least share of the cumulative intensity that must fall inside the
#: observation, for the difference to keep eight digits.
_MOVED = 1e-8
#: A path ends this far from the estimate even where the deviance has not
#: changed, and a step longer than ``_STEP`` changes it by less than this.
_FARTHEST = 80.0
_FLAT = 0.1
_GROWTH = 1.15
#: How many places of the grid an ``InflectionS`` is climbed from.
_CLIMBS = 4
#: How many points of a path a function is worked out at, at most.
_LOOK = 14


#: Lambert's function's branches of the two roots, below 1 and above it.
_BRANCHES = np.array([0, -1])


def _kind(base: Any) -> str:
    """The class of the package that a base model is of; ``""`` for one with
    a law of the user's own."""
    return known_class(base).rstrip("_")


class _Log:
    """The logarithm as a search coordinate (``_LRCoord``'s methods)."""

    def to_u(self, value: float) -> float:
        return float(np.log(max(value, 1e-307)))

    def from_u(self, u: float) -> float:
        return float(np.exp(u))

    def slope(self, value: float) -> float:
        return float(value)


_LOG = _Log()


class _OverAmplitude:
    """The likelihood of ``fitter`` on the data split ``s``
    (``split_for_nhpp_likelihood``, none right truncated) maximised over
    the amplitude of its cumulative intensity: ``top(theta)`` gives the
    negative log-likelihood there and ``c``, how many times the
    cumulative intensity at ``theta`` has that amplitude. The constant is
    that of ``neg_ll``, read at ``params``."""

    def __init__(
        self,
        fitter: Any,
        s: dict,
        neg_ll: Callable[[npt.NDArray], float],
        params: npt.NDArray,
    ) -> None:
        def joined(*keys: str) -> npt.NDArray:
            return np.concatenate(
                [np.asarray(s[k], dtype=float).ravel() for k in keys]
            )

        self.fitter = fitter
        self.x = joined("x_o")
        # (the stretches with a count of failures come first)
        self.starts = joined(
            "x_left_prev", "x_i_l", "x_o_prev", "x_right_prev"
        )
        self.ends = joined("x_left", "x_i_r", "x_o", "x_right")
        self.counts = joined("n_left", "n_i")
        self.n = float(self.x.size + self.counts.sum())
        self.inflected = _kind(fitter.base) == "InflectionS"
        self.constant = 0.0
        _, c = self.top(params)
        # (at params, M is n / c, not n)
        here = self.n / c - self.n * (1.0 + np.log(1.0 / c))
        self.constant = neg_ll(params) - here - self.top(params)[0]

    def top(self, theta: npt.NDArray) -> tuple[float, float]:
        """The least negative log-likelihood over the amplitude at the
        shape of ``theta``, and its ``c`` (the class's docstring)."""
        upto = self.fitter.cif(self.ends, *theta)
        span = upto - self.fitter.cif(self.starts, *theta)
        if self.inflected and not 1 + theta[2] > _RESOLVED:
            return np.inf, np.nan
        # (a curve that is flat over the whole observation has no amplitude)
        mean = float(np.sum(span))
        # (nor has one the digits to say it has moved: a power law's cumulative
        # intensity from a later start, as its shape goes to 0)
        if not (np.isfinite(mean) and mean > _MOVED * float(np.max(upto))):
            return np.inf, np.nan
        c = self.n / mean
        if not np.isfinite(c):
            # (so steep a power law that the whole count underflows)
            return np.inf, np.nan
        ll = float(np.sum(self.fitter.log_iif(self.x, *theta)))
        if self.counts.size:
            counted = span[: self.counts.size]
            seen = self.counts > 0
            ll += float(np.sum(self.counts[seen] * np.log(counted[seen])))
        return self.constant - ll - self.n * np.log(c) + self.n, c


def _shapes(kind: str, last: float) -> list[tuple]:
    """A coarse grid of the base model ``kind``'s parameters over the
    shapes of its curve, its amplitude at 1, for data that run to
    ``last``."""
    times = np.geomspace(0.03, 30.0, 13)
    if kind == "CrowAMSAA":
        return [(1.0, b) for b in np.geomspace(0.1, 10.0, 13)]
    if kind == "Duane":
        return [(b, 1.0) for b in np.geomspace(0.1, 10.0, 13)]
    if kind == "CoxLewis":
        rates = np.geomspace(0.3, 30.0, 7)
        return [(0.0, b / last) for b in (*-rates[::-1], *rates)]
    if kind == "RayleighDefects":
        return [(1.0, last / b) for b in times]
    if kind == "MusaOkumoto":
        return [(b / last, 1.0) for b in times]
    if kind == "InflectionS":
        late = (-0.999, -0.9, 0.0, 3.0, 30.0, 1000.0)
        return [(1.0, b / last, psi) for b in times[::2] for psi in late]
    if kind == "HPP":
        return [(1.0,)]
    return [(1.0, b / last) for b in times]


def _climbed(
    over: _OverAmplitude, grid: list[npt.NDArray], nlls: list[float]
) -> npt.NDArray:
    """The most likely ``InflectionS`` curve reached from the best
    ``_CLIMBS`` places of ``grid`` with no two of them next to each
    other."""

    def curve(at: npt.NDArray) -> npt.NDArray:
        return np.array([1.0, np.exp(at[0]), np.expm1(at[1]), np.exp(at[2])])

    def nll(at: npt.NDArray) -> float:
        # (a rise with no end is followed on from there by the fit)
        value = over.top(curve(at))[0] if at[1] < 12.0 else np.inf
        return value if np.isfinite(value) else np.inf

    places = np.array(
        [[np.log(g[1]), np.log1p(g[2]), np.log(g[3])] for g in grid]
    )
    starts: list[npt.NDArray] = []
    for k in np.argsort(nlls):
        far = [np.max(np.abs(places[k] - s)) > 1.2 for s in starts]
        if np.isfinite(nlls[k]) and all(far):
            starts.append(places[k])
        if len(starts) == _CLIMBS:
            break
    best = grid[int(np.argmin(nlls))], min(nlls)
    for start in starts:
        res = minimize(
            nll,
            start,
            method="Nelder-Mead",
            options={
                "initial_simplex": start
                + 0.4 * np.vstack([np.zeros(3), np.eye(3)]),
                "xatol": 1e-3,
                "fatol": 1e-6,
                "maxiter": 300,
            },
        )
        if res.fun < best[1]:
            best = curve(res.x), float(res.fun)
    return best[0]


def best_on_grid(fitter: Any, data: Any) -> tuple | None:
    """``(log-likelihood, parameters)`` of the most likely curve over a
    coarse grid of the base curve's shapes (``_shapes``) and of ``ratio``,
    each at its best amplitude; ``None`` where that has no closed form
    (right-truncated data, or a base model of the user's own). An
    ``InflectionS``, whose peaks can be 0.02 apart in height with a level
    stretch between them, is climbed from the best few places."""
    kind = _kind(fitter.base)
    split = data.split_for_nhpp_likelihood()
    if (
        kind not in _AMPLITUDE
        or np.size(split["sel_to"])
        or np.size(split["gap_to"])
    ):
        return None
    neg_ll = fitter.create_negll_func(data)
    last = max(
        float(np.max(split[k]))
        for k in ("x_left", "x_i_r", "x_o", "x_right")
        if np.size(split[k])
    )
    grid = [
        np.array([*shape, ratio])
        for shape in _shapes(kind, last)
        for ratio in np.exp(np.linspace(-4.0, 4.0, 17))
    ]
    with np.errstate(all="ignore"):
        over = _OverAmplitude(fitter, split, lambda theta: 0.0, grid[0])
        over.constant = 0.0
        tops = [over.top(theta) for theta in grid]
        nlls = [nll if np.isfinite(nll) else np.inf for nll, _ in tops]
        best = grid[int(np.argmin(nlls))]
        if kind == "InflectionS":
            best = _climbed(over, grid, nlls)
        scaled = _AMPLITUDE[kind][1]
        params = np.array(scaled(best, over.top(best)[1]), dtype=float)
        value = -float(neg_ll(params))
    if not (np.isfinite(value) and np.all(np.isfinite(params))):
        return None
    return value, params


class ChangePointRegion(LikelihoodRegion):
    """``LikelihoodRegion`` of a ``ChangePoint`` fit whose bounds on a
    function of the parameters also start from the function's extreme over
    the region as found over the shape of the curve alone (the module's
    docstring)."""

    #: The base model's entry of ``_AMPLITUDE``, and the likelihood
    #: maximised over the amplitude.
    _scaling: tuple[int, Callable[[npt.NDArray, float], Any]]
    _amplitude: _OverAmplitude

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        ends: tuple[float, float],
        box: list[tuple[Any, Any]],
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None = None,
        unsettled: set[float] | None = None,
    ) -> tuple[float, float]:
        """``LikelihoodRegion._cb_lr_psi_bounds``, and each side searched
        once more from the extreme over the shape (``_extreme_over_shape``)
        where that is further out, or where the side is not settled or not
        found. The further of the two answers is the bound, so none is nearer
        the estimate than the shared search's own."""

        def shared(low: bool, up: bool, points: list, unsure: set) -> tuple:
            return super(ChangePointRegion, self)._cb_lr_psi_bounds(
                psi_of,
                free,
                crit,
                low,
                up,
                ends,
                box,
                seeds,
                [*(trace or []), *points] if points else trace,
                unsettled=unsure,
            )

        unsure: set[float] = set()
        found = list(shared(want_lower, want_upper, [], unsure))
        psi_hat = float(psi_of(self.params))
        upper = found[1] if want_upper else np.inf
        if want_lower and not want_upper and found[0] == -np.inf:
            # (a lower end with no limit can be one that is lost too, which
            # only the other side shows)
            upper = shared(False, True, [], set())[1]
        lost = (want_lower and found[0] > psi_hat) or upper < psi_hat
        if lost:
            # (an end on the other side of the estimate, as the shared search
            # can give where a parameter ran off: neither is one, and the
            # bounds are those found over the shape, not confirmed)
            found = [psi_hat, psi_hat]
            unsure = {-1.0, 1.0}
        for k, (side, want) in enumerate(
            ((-1.0, want_lower), (1.0, want_upper))
        ):
            # (nan: the shared search found nothing to start from, as where a
            # shape is flat over the data)
            missed = bool(np.isnan(found[k]))
            if not (want and (missed or np.isfinite(found[k]))):
                continue
            value, point = self._extreme_over_shape(psi_of, free, crit, side)
            gain = side * (value - found[k])
            if point is None or not (
                missed
                or gain > _GAIN * max(1.0, abs(found[k]))
                or side in unsure
            ):
                continue
            if lost:
                found[k] = float(value)
                continue
            again: set[float] = set()
            end = shared(side < 0, side > 0, [point], again)[k]
            if missed and np.isnan(end):
                again.add(side)
            # (the point is in the region itself, whatever the shared
            # search makes of it)
            end = side * np.fmax(side * end, side * value)
            if missed or side * (end - found[k]) >= 0:
                found[k] = float(end)
                unsure.discard(side)
                unsure |= again
        if unsettled is not None:
            unsettled |= unsure
        return found[0], found[1]

    #: Whether the base curve is a power law.
    _power_law = False

    def runs_off(self, crit: float) -> str | None:
        """What a bound at ``crit`` warns of where the region of a power
        law runs on towards a shape of 0 (``None`` where it does not): on
        left-truncated data the likelihood levels off there, while the
        scale runs to 0 or infinity, and a function's end can be at a limit
        that no search reaches, or at a scale that is no double."""
        if not self._power_law:
            return None
        with np.errstate(all="ignore"):
            # (from the shape furthest out at which the curve can be told)
            path = [p for p in self._paths()[1] if np.isfinite(p[1])]
            off = path[0][1] < crit or any(
                dev < crit and not self._representable(self._best_scaled(s))
                for s, dev in path
            )
        if not off:
            return None
        return "whose region runs on towards a power law of shape 0"

    def _best_scaled(self, s: npt.NDArray) -> npt.NDArray:
        """The parameters at the shape ``s`` with its best amplitude."""
        theta = self._at_shape(s)
        c = self._amplitude.top(theta)[1]
        return np.array(self._scaling[1](theta, c), dtype=float)

    def _extreme_over_shape(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        side: float,
    ) -> tuple[float, npt.NDArray | None]:
        """The most extreme value of ``psi_of`` over the region on ``side``,
        and the point of the region's boundary, in the search coordinates,
        it is at; ``nan`` and ``None`` where there is none to find (a
        critical value of 0, or a function with no end on that side of the
        region).

        The function is worked out along the path of the best shape at
        each ``ratio``, and at each value of the base curve's own shape
        (``_paths``), where that is inside the region, and a
        search over the shape runs from each of its peaks there. The
        region can be in more than one piece: a further one counts where
        its values and those found so far overlap, as the interval is the
        values joined to the estimate's."""
        nothing = (np.nan, None)
        if not crit > 0:
            return nothing
        coords, _ = self._lr_coords()
        with np.errstate(all="ignore"):
            furthest = self._furthest_of(psi_of, crit, side)
            if furthest is None:
                return nothing
            best: tuple[float, npt.NDArray | None] = (np.inf, None)
            for piece in self._pieces(crit):
                losses = [furthest(s) for s, _ in piece]
                if any(loss[0] == -np.inf for loss in losses):
                    return nothing
                starts = _peaks([-loss[0] for loss in losses])
                starts += _over_the_flat(starts, piece, losses)
                here = min(
                    (self._refined(furthest, *piece[k]) for k in starts),
                    key=lambda f: f[0],
                    default=best,
                )
                if here[0] == -np.inf:
                    return nothing
                if best[1] is not None and not here[0] < best[0]:
                    continue
                if best[1] is not None:
                    # the piece's nearest value, on its other side
                    other = self._furthest_of(psi_of, crit, -side)
                    near = min(
                        (other(s)[0] for s, _ in piece) if other else [np.inf]
                    )
                    if not near <= -best[0]:
                        continue
                best = here
        loss, theta = best
        if theta is None or not np.isfinite(loss):
            return nothing
        u = np.array([coords[j].to_u(theta[j]) for j in free])
        return (-side * loss, u) if np.all(np.isfinite(u)) else nothing

    def _shape(self) -> list[int]:
        """The parameters of the curve's shape, by position; ``ratio`` is
        the last."""
        at = self._scaling[0]
        return [j for j in range(len(self.params)) if j != at]

    def _shape_coords(self) -> list:
        """The search coordinate of each parameter: the shared search's, but
        the plain logarithm of a positive one, whose own there can lose its
        range where the estimate ran off (its standard error is then
        1e15)."""
        coords, _ = self._lr_coords()
        return [
            _LOG if (lo, hi) == (0, None) else coord
            for coord, (lo, hi) in zip(coords, self._bounds)
        ]

    def _at_shape(self, s: npt.NDArray) -> npt.NDArray:
        """The parameters at the shape ``s`` (search coordinates), the
        amplitude's the estimate's."""
        coords = self._shape_coords()
        theta = self.params.copy()
        for j, v in zip(self._shape(), s):
            theta[j] = coords[j].from_u(v)
        return theta

    def _paths(self) -> list[list[tuple[npt.NDArray, float]]]:
        """For ``ratio`` and then each other coordinate of the shape: the
        shape of least deviance at each of a ladder of its values,
        followed outwards from the estimate, each from the one before, and
        its deviance. (The region of left-truncated failures of a power law
        runs on in its shape at every ``ratio``.) Kept: they depend on the
        fit alone."""
        kept = self.__dict__.get("_lr_shape_paths")
        if kept is None:
            k = len(self._shape())
            kept = [self._path(j) for j in (k - 1, *range(k - 1))]
            nll = self._lr_reference_nll()
            s, _ = min(
                (point for path in kept for point in path), key=lambda p: p[1]
            )
            res = minimize(
                lambda s: self._amplitude.top(self._at_shape(s))[0],
                s,
                method="Nelder-Mead",
                options={
                    "initial_simplex": np.vstack(
                        [s, s + 0.5 * np.diag(self._shape_steps())]
                    ),
                    "xatol": 1e-4,
                    "fatol": 1e-9,
                },
            )
            less = 2.0 * (nll - float(res.fun))
            if less > _GAIN:
                # (the fit is not the maximum: every deviance is from there)
                nll -= less / 2.0
                kept = [[(s, dev + less) for s, dev in path] for path in kept]
            self.__dict__["_lr_shape_nll"] = nll
            self.__dict__["_lr_shape_paths"] = kept
        return kept

    def _least_nll(self) -> float:
        """The negative log-likelihood the deviances are measured from: the
        shared search's, or less where a path met less."""
        self._paths()
        return self.__dict__["_lr_shape_nll"]

    def _path(self, j: int) -> list[tuple[npt.NDArray, float]]:
        """The path along coordinate ``j`` of the shape (``_paths``)."""
        coords = self._shape_coords()
        s_hat = np.array(
            [coords[i].to_u(self.params[i]) for i in self._shape()]
        )
        nll_hat = self._lr_reference_nll()
        size = self._shape_steps()
        others = np.delete(np.arange(s_hat.size), j)
        sides: list[list] = []
        for way in (-1.0, 1.0):
            out: list = []
            s, gone, moved, last = s_hat, 0.0, 0.0, 0.0
            step = float(min(_STEP, size[j] / 3.0))
            # (a stretch over which the deviance does not change, as from an
            # estimate that ran off, is crossed in growing steps, and does
            # not count towards the reach)
            while moved < _REACH and gone < _FARTHEST:
                at = s.copy()
                at[j] = s_hat[j] + way * (gone + step)

                def nll(v: npt.NDArray, at: npt.NDArray = at) -> float:
                    x = at.copy()
                    x[others] = v
                    return self._amplitude.top(self._at_shape(x))[0]

                v = at[others]
                if v.size:
                    v = minimize(
                        nll,
                        v,
                        method="Nelder-Mead",
                        options={
                            "initial_simplex": np.vstack(
                                [v, v + 0.5 * np.diag(size[others])]
                            ),
                            "xatol": np.inf,
                            "fatol": 1e-3,
                            "maxiter": 100 * v.size,
                        },
                    ).x
                dev = 2.0 * (nll(v) - nll_hat)
                if step > _STEP and not abs(dev - last) < _FLAT:
                    # (the end of the flat stretch, stepped over)
                    step = max(_STEP, 0.5 * step)
                    continue
                gone += step
                flat = abs(dev - last) < 0.01 * _FLAT
                moved += 0.0 if flat and step >= _STEP else step
                if flat and step >= _STEP:
                    step = min(16.0 * _STEP, 1.5 * step)
                elif gone > 4.0 * size[j]:
                    step = min(_STEP, _GROWTH * step)
                s, last = at.copy(), dev
                s[others] = v
                out.append((s, dev))
                if not np.isfinite(dev):
                    break
            sides.append(out)
        return [*sides[0][::-1], (s_hat, 0.0), *sides[1]]

    def _pieces(self, crit: float) -> list[list[tuple]]:
        """The runs of each path inside the region at ``crit``, those that
        hold the estimate first: ``(shape, steps)`` for each point (at
        most ``_LOOK`` a path), the steps a simplex starts with there: the
        way to the next point, and the region's width across it in each
        other coordinate."""
        coords = self._shape_coords()
        s_hat = np.array(
            [coords[j].to_u(self.params[j]) for j in self._shape()]
        )
        found = []
        for path in self._paths():
            inside = [dev < crit for _, dev in path]
            dev = np.array([dev for _, dev in path])
            # (of a flat stretch, its ends are enough)
            flat = np.append(np.abs(np.diff(dev)) < 0.01 * _FLAT, False)
            same = flat & np.append(False, flat[:-1])
            runs: list[list[int]] = []
            for k, there in enumerate(inside):
                if there and k and inside[k - 1]:
                    runs[-1].append(k)
                elif there:
                    runs.append([k])
            middle = next(
                k for k, (s, _) in enumerate(path) if np.array_equal(s, s_hat)
            )
            told = [
                [k for k in run if not same[k]] or run[-1:] for run in runs
            ]
            every = max(1, int(np.ceil(sum(map(len, told)) / _LOOK)))
            for run in told:
                some = {*run[::every], run[-1], *({middle} & set(run))}
                points = [
                    (path[k][0], self._steps(path, k, crit))
                    for k in sorted(some)
                ]
                found.append((middle not in run, points))
        pieces = [points for _, points in sorted(found, key=lambda f: f[0])]
        limit = self._next_to_a_hyperbola(crit)
        return [*pieces, limit] if limit else pieces

    def _next_to_a_hyperbola(self, crit: float) -> list[tuple]:
        """Shapes of an ``InflectionS`` inside the region with ``b`` next to 0
        and ``(1 + psi) / b`` from a tenth of the last time to 1e4 times it (a
        constant rate), and the steps a simplex starts with there: an end is
        often in that limit, and the paths from a fit with a large ``psi`` do
        not go there."""
        if not self._amplitude.inflected:
            return []
        coords = self._shape_coords()
        last = float(np.max(self._amplitude.ends))
        steps = np.array([[1.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.3]])
        b = np.log(1e-6 / last)
        nll_hat = self._least_nll()
        found = []
        for k in np.log(last * np.geomspace(0.1, 1e4, 11)):
            for ratio in np.linspace(-2.0, 2.0, 9):
                shape = np.exp(b), np.expm1(b + k), np.exp(ratio)
                s = np.array(
                    [coords[j].to_u(v) for j, v in zip(self._shape(), shape)]
                )
                nll = self._amplitude.top(self._at_shape(s))[0]
                if 2.0 * (nll - nll_hat) < crit:
                    found.append((s, steps))
        return found

    def _steps(self, path: list, k: int, crit: float) -> npt.NDArray:
        """The first steps of a simplex at the path's point ``k``, one a
        row (``_pieces``)."""
        s, dev = path[k]
        towards = path[k + 1] if k + 1 < len(path) else path[k - 1]
        if k and not towards[1] < path[k - 1][1]:
            towards = path[k - 1]
        rows = [0.5 * (towards[0] - s)]
        size = self._shape_steps()
        nll_hat = self._least_nll()
        along = int(np.argmax(np.abs(rows[0]) / size))
        for j in np.delete(np.arange(s.size), along):
            step = size[j]
            for _ in range(30):
                at = s.copy()
                at[j] += step
                nll = self._amplitude.top(self._at_shape(at))[0]
                if 2.0 * (nll - nll_hat) < crit:
                    break
                step *= 0.5
            rows.append(step * np.eye(s.size)[j])
        return np.array(rows)

    def _furthest_of(
        self,
        psi_of: Callable[[npt.NDArray], float],
        crit: float,
        side: float,
    ) -> Callable[[npt.NDArray], tuple] | None:
        """The function of a shape that gives how far out on ``side``
        ``psi_of`` is over the amplitudes inside the region there, negated
        (what is minimised; ``inf`` where none is inside), and the point.

        Every function bounded rises, or falls, with the amplitude at any
        shape, so it is worked out at one of the two amplitudes only: the
        one that is further out at the estimate's shape. ``None`` where it
        is the same at both."""
        scaled = self._scaling[1]
        nll_hat = self._least_nll()
        inside = crit * (1.0 - _INSIDE)
        top, n = self._amplitude.top, self._amplitude.n

        def ends(theta: npt.NDArray, branches: Any) -> list | None:
            nll, c = top(theta)
            # (a better maximum than the paths met does not widen the interval)
            left = inside - max(2.0 * (nll - nll_hat), 0.0)
            if not left >= 0:
                return None
            w = -np.exp(-1.0 - left / (2.0 * n))
            return [
                np.array(scaled(theta, c * r), dtype=float)
                for r in -lambertw(w, branches).real
            ]

        pair = ends(self.params, _BRANCHES)
        if pair is None:
            return None
        low, high = (side * psi_of(theta) for theta in pair)
        if low == high or np.isnan(low) or np.isnan(high):
            return None
        branch = _BRANCHES[[int(high > low)]]

        shapes = np.array([s for path in self._paths() for s, _ in path])
        least = shapes.min(axis=0) - _LIMIT
        most = shapes.max(axis=0) + _LIMIT

        def furthest(s: npt.NDArray) -> tuple[float, npt.NDArray | None]:
            if np.any(s < least) or np.any(s > most):
                return np.inf, None
            found = ends(self._at_shape(s), branch)
            if found is None or not self._representable(found[0]):
                return np.inf, None
            value = side * float(psi_of(found[0]))
            if np.isnan(value) or (side < 0 and value == np.inf):
                # (an intensity of 0, whose logarithm is -inf, is a curve that
                # has overflowed, not a region with no lower end)
                return np.inf, None
            return -value, found[0]

        return furthest

    def _representable(self, theta: npt.NDArray) -> bool:
        """Whether every parameter is a number inside its range: a power
        law's scale overflows, or is 0, as its shape goes to 0, and a
        function there is not the model's."""
        return bool(np.all(np.isfinite(theta))) and all(
            (lo is None or v > lo) and (hi is None or v < hi)
            for v, (lo, hi) in zip(theta, self._bounds)
        )

    def _refined(
        self, furthest: Callable, s: npt.NDArray, steps: npt.NDArray
    ) -> tuple[float, npt.NDArray | None]:
        """The least of ``furthest`` searched for from the shape ``s``."""
        best = furthest(s)
        for _ in range(_RESTARTS):
            res = minimize(
                lambda s: furthest(s)[0],
                s,
                method="Nelder-Mead",
                options={
                    "initial_simplex": np.vstack([s, s + steps]),
                    "xatol": 1e-4,
                    "fatol": 0.1 * _GAIN,
                    "maxiter": 200 * s.size,
                },
            )
            if not res.fun < best[0]:
                break
            gain = best[0] - res.fun
            s, best = np.asarray(res.x), furthest(res.x)
            if gain < _GAIN or best[0] == -np.inf:
                break
        return best

    def _shape_steps(self) -> npt.NDArray:
        """The Wald standard error of each coordinate of the shape, at most
        1 (1/2 without a covariance)."""
        shape = self._shape()
        cov = self._lr_wald_cov()
        steps = np.full(len(shape), 0.5)
        if cov is not None:
            coords = self._shape_coords()
            wald = np.sqrt(np.diag(cov))[shape] * np.abs(
                [1.0 / coords[j].slope(self.params[j]) for j in shape]
            )
            fine = np.isfinite(wald) & (wald > 0)
            steps[fine] = np.minimum(wald[fine], 1.0)
        return steps


def _peaks(values: list[float]) -> list[int]:
    """The positions of the peaks of ``values``, the ends' included, the
    highest three of them."""
    padded = np.concatenate([[-np.inf], values, [-np.inf]])
    at = [
        k
        for k in range(len(values))
        if np.isfinite(values[k])
        and padded[k + 1] >= padded[k]
        and padded[k + 1] >= padded[k + 2]
    ]
    return sorted(at, key=lambda k: -values[k])[:3]


def _over_the_flat(
    peaks: list[int], piece: list[tuple], losses: list[tuple]
) -> list[int]:
    """The positions next to a peak that are more than 1 from it with
    nearly its value: the other end of a stretch that is flat, where the
    furthest place can be (from the peak's own end a simplex sees no way to
    go)."""
    out: list[int] = []
    for k in peaks:
        for j in (k - 1, k + 1):
            if (
                0 <= j < len(piece)
                and j not in (*peaks, *out)
                and np.max(np.abs(piece[j][0] - piece[k][0])) > 1.0
                and abs(losses[j][0] - losses[k][0]) < _FLAT
            ):
                out.append(j)
    return out


def change_point_region(model: Any, *args: Any, **kwargs: Any) -> Any:
    """The searches over the likelihood of ``model``, a ``ChangePoint``
    fit (``LikelihoodRegion``'s arguments): a ``ChangePointRegion``, or
    the plain ``LikelihoodRegion`` where the log-likelihood is not ``n log
    M - M`` in the amplitude (right-truncated data) or the amplitude of the
    base model is not known (one of the user's own), whose bounds on a
    function say that they can stop short (``warn_may_stop_short``)."""
    from surpyval.utils.model_data import event_data

    scaling = _AMPLITUDE.get(_kind(model.dist.base))
    s = event_data(model).split_for_nhpp_likelihood()
    why = None
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        why = "to right-truncated data"
    elif scaling is None:
        why = f"on a base model of its own ({model.dist.base.name})"
    if why is not None or scaling is None:
        plain: Any = LikelihoodRegion(*args, **kwargs)
        plain.may_stop_short = why
        return plain
    region: Any = ChangePointRegion(*args, **kwargs)
    region._scaling = scaling
    region._power_law = _kind(model.dist.base) in (
        "CrowAMSAA",
        "Duane",
    )
    with np.errstate(all="ignore"):
        region._amplitude = _OverAmplitude(
            model.dist, s, region.neg_ll, region.params
        )
    return region


def warn_may_stop_short(region: Any, alpha_ci: float, bound: str) -> None:
    """Warn that a likelihood-ratio bound on a function of a change-point
    fit can stop short of its region, which is long and curved (#1922):
    where the shared search found it alone (``change_point_region`` gives
    the reason), or where the region has no end in the curve's shape
    (``ChangePointRegion.runs_off``)."""
    if bound != "two-sided" and alpha_ci == 0.5:
        # (the region is the fit)
        return
    why = getattr(region, "may_stop_short", None)
    if isinstance(region, ChangePointRegion):
        why = region.runs_off(critical_value(*signed_side(alpha_ci, bound)))
    if why is None:
        return
    warnings.warn(
        f"The likelihood-ratio bound{side_text(alpha_ci, bound)} of this "
        f"change-point fit {why} can stop short of its region: the values "
        "the data do not reject lie along a curve that the search does "
        f"not always follow to its end. {instead_text()}.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )
