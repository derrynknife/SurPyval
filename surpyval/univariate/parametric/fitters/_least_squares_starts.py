r"""Where else a least-squares search can start.

The sum of squares between a distribution's chance of failure and the
plotted points has more than one valley when the points are few: one law
can rise slowly through all of them, and another steeply through two or
three with the rest near 0 and 1. A search ends in the valley it starts
in, and a start made for the likelihood is often in the higher one.

:func:`deeper_start` looks for a lower valley. It evaluates many laws at
once, takes the few lowest that differ, goes down from all of them
together, and gives the lowest point if it is below the one that a search
reached. The laws are

- a grid of ``_GRID`` spreads by ``_GRID`` positions, from laws almost flat
  over the points to ones that rise within a fortieth of their range, each
  placed from before the points to after them; and
- the laws through each two of up to ``_POINTS`` of the points. A steep
  valley lies between two ages that no grid tells apart, and the law
  through both points is in it.

Going down from several before one is chosen is what finds the valley: the
lowest law of the grid is often on the side of a higher one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from .squares_in_a_window import Seen, chance_of_many

_GRID = 12
_POINTS = 12
#: How many laws are gone down from
_STARTS = 16
#: Laws whose chances of failure all lie this close are one start
_ALIKE = 0.05
_STEPS = 30
#: A step down that gains less than this share is the last, and so is one
#: that finds nothing lower with this much damping
_GAIN = 1e-5
_STUCK = 1e2
#: An offset's distances below the first age, in units of the points' range
_OFFSETS = (0.02, 0.15, 0.6, 2.5)
#: More plotted points than this are thinned for the look
_MOST_POINTS = 200
#: A sum of squares lower by less than this share, or than ``_NONE``, is
#: the same valley's
_LOWER = 1e-6
_NONE = 1e-12

_Array = npt.NDArray[np.float64]


def _weakest(p: _Array) -> _Array:
    """The quantile of the smallest extreme value law."""
    return np.log(-np.log1p(-p))


def _strongest(p: _Array) -> _Array:
    return -np.log(-np.log(p))


class _Law(NamedTuple):
    """How a family is placed over the points: by its median and its slope
    ``b``, on the age or its log, as ``z = b (y - median) + z(1/2)``."""

    #: Whether ``y`` is the log of the age, or its logit, or the age
    scale: str
    #: ``z`` by the chance of failure
    quantile: Callable[[_Array], _Array]
    #: The parameters by the median ``m`` and the slope ``b``. (Near it,
    #: where the family has no such line: they are only starts.)
    params: Callable[..., tuple]
    #: Values to try of the parameters after the first two
    more: tuple[tuple[float, ...], ...] = ()
    #: Laws that the grid leaves out, by the ages
    beside: Callable[[_Array], tuple] | None = None


_LOG_LOG_2 = float(np.log(np.log(2.0)))


def _gompertz(m: _Array, b: _Array) -> tuple:
    # H(m) = log(2) = rate (exp(shape m) - 1) / shape
    return b, np.log(2.0) * b / np.expm1(b * m)


def _falling_gompertz(x: _Array) -> tuple:
    """Laws whose hazard falls, or rises little, by the last age: their
    share of units that never fail leaves many of them no median."""
    last = float(np.max(x))
    by_last = np.geomspace(0.05, 20.0, _GRID)
    bend = np.sinh(np.linspace(-np.arcsinh(12.0), np.arcsinh(3.0), _GRID))
    h, k = (v.ravel() for v in np.meshgrid(by_last, bend))
    # (H at the last age, and the shape in units of it; none is 0)
    return k / last, h * (k / last) / np.expm1(k)


def _beta(m: _Array, b: _Array) -> tuple:
    p = special.expit(m)
    size = b**2 / (p * (1.0 - p)) + b
    return p * size, (1.0 - p) * size


def _negative_binomial(m: _Array, b: _Array) -> tuple:
    mean = np.maximum(np.exp(m) - 0.5, 0.05)
    p = np.clip(mean / (np.exp(m) / b) ** 2, 0.02, 0.98)
    return mean * p / (1.0 - p), p


def _expo_weibull(m: _Array, b: _Array, mu: float) -> tuple:
    # F(m) = (1 - exp(-at))^mu, whose slope at m grows as ``at`` does
    at = -np.log1p(-(0.5 ** (1.0 / mu)))
    b = b / max(at, 1.0)
    return np.exp(m - np.log(at) / b), b


_LAWS: dict[str, _Law] = {
    "Weibull_": _Law(
        "log", _weakest, lambda m, b: (np.exp(m - _LOG_LOG_2 / b), b)
    ),
    "LogNormal_": _Law("log", special.ndtri, lambda m, b: (m, 1.0 / b)),
    "LogLogistic_": _Law("log", special.logit, lambda m, b: (np.exp(m), b)),
    "Normal_": _Law("age", special.ndtri, lambda m, b: (m, 1.0 / b)),
    "Logistic_": _Law("age", special.logit, lambda m, b: (m, 1.0 / b)),
    "Gumbel_": _Law(
        "age", _weakest, lambda m, b: (m - _LOG_LOG_2 / b, 1.0 / b)
    ),
    "GumbelLEV_": _Law(
        "age", _strongest, lambda m, b: (m + _LOG_LOG_2 / b, 1.0 / b)
    ),
    "Gamma_": _Law(
        "log",
        special.ndtri,
        lambda m, b: (b**2, special.gammaincinv(b**2, 0.5) / np.exp(m)),
    ),
    "BirnbaumSaunders_": _Law(
        "log", special.ndtri, lambda m, b: (1.0 / b, np.exp(m))
    ),
    "InverseGaussian_": _Law(
        "log",
        special.ndtri,
        lambda m, b: (np.exp(m) * (1.0 + 0.5 / b**2), np.exp(m) * b**2),
    ),
    "Gompertz_": _Law("age", _weakest, _gompertz, beside=_falling_gompertz),
    "Beta_": _Law("logit", special.ndtri, _beta),
    "DiscreteWeibull_": _Law(
        "log",
        _weakest,
        lambda m, b: (np.exp(-np.log(2.0) * np.exp(-b * m)), b),
    ),
    "NegativeBinomial_": _Law("log", special.ndtri, _negative_binomial),
    "BetaGeometric_": _Law(
        "log", special.ndtri, lambda m, b: (b**2, b**2 * np.exp(m))
    ),
    "Exponential_": _Law(
        "log", _weakest, lambda m, b: (np.log(2.0) / np.exp(m),)
    ),
    "Rayleigh_": _Law(
        "log", _weakest, lambda m, b: (np.exp(m) / np.sqrt(np.log(4.0)),)
    ),
    "Geometric_": _Law(
        "log", _weakest, lambda m, b: (-np.expm1(-np.log(2.0) / np.exp(m)),)
    ),
    "Poisson_": _Law("log", special.ndtri, lambda m, b: (np.exp(m),)),
    "ExpoWeibull_": _Law(
        "log", _weakest, _expo_weibull, ((0.2, 1.0, 5.0, 200.0),)
    ),
    "GeneralizedGamma_": _Law(
        "log",
        special.ndtri,
        lambda m, b, q: (m, 1.0 / b),
        ((-1.0, 0.1, 1.0),),
    ),
    "GeneralizedF_": _Law(
        "log",
        special.ndtri,
        lambda m, b, q, p: (m, 1.0 / b),
        ((-1.0, 0.1, 1.0), (0.1, 1.0)),
    ),
}


def _on_scale(scale: str, x: _Array) -> _Array:
    if scale == "log":
        return np.log(x)
    return special.logit(x) if scale == "logit" else x


def _range(y: _Array) -> float:
    """The range of ``y``, or, where it has one value, its size."""
    return float(np.ptp(y)) or float(np.max(np.abs(y))) or 1.0


def _placed(law: _Law, y: _Array, ff: _Array) -> tuple[_Array, _Array]:
    """The medians and slopes of the grid's laws, and of those through two
    points, over points at ``y`` with chances of failure ``ff``."""
    low, wide = float(np.min(y)), _range(y)
    b = np.geomspace(0.3, 40.0, _GRID)[:, None] / wide
    m = low - 3.0 / b + (wide + 6.0 / b) * np.linspace(0.0, 1.0, _GRID)
    m, b = m.ravel(), np.repeat(b.ravel(), _GRID)
    chosen = np.unique(
        np.linspace(0, y.size - 1, min(y.size, _POINTS)).round().astype(int)
    )
    i, j = (chosen[k] for k in np.triu_indices(chosen.size, 1))
    # (a chance of 0 or 1 is only a law's limit)
    z = law.quantile(np.clip(ff, 0.02, 0.98))
    slope = (z[j] - z[i]) / (y[j] - y[i])
    up = np.isfinite(slope) & (slope > 0)
    i, slope = i[up], slope[up]
    middle = float(law.quantile(np.array(0.5)))
    return (
        np.concatenate([m, y[i] + (middle - z[i]) / slope]),
        np.concatenate([b, slope]),
    )


def _more(law: _Law) -> Iterator[tuple[float, ...]]:
    grids = np.meshgrid(*law.more) if law.more else []
    if not grids:
        yield ()
        return
    yield from zip(*(grid.ravel().tolist() for grid in grids))


def _laws(law: _Law, x: _Array, ff: _Array) -> _Array:
    """The parameters of every law to look at, a row each."""
    m, b = _placed(law, _on_scale(law.scale, x), ff)
    rows = []
    for more in _more(law):
        params = law.params(m, b, *more)
        rows.append(
            np.column_stack([*params, *(np.full(m.size, v) for v in more)])
        )
    if law.beside is not None:
        rows.append(np.column_stack(law.beside(x)))
    return np.concatenate(rows)


class _Coordinates:
    """The free parameters as unbounded numbers: the log of a parameter's
    distance from its one bound, its logit between two, or itself."""

    def __init__(self, bounds: Any, held: dict[int, float]) -> None:
        self.bounds = [
            tuple(None if v is None else float(v) for v in pair)
            for pair in bounds
        ]
        self.held = held
        self.free = [k for k in range(len(self.bounds)) if k not in held]

    def of(self, params: _Array) -> _Array:
        columns = []
        for k in self.free:
            low, high = self.bounds[k]
            value = params[:, k]
            if low is not None and high is not None:
                columns.append(special.logit((value - low) / (high - low)))
            elif low is not None:
                columns.append(np.log(value - low))
            elif high is not None:
                columns.append(np.log(high - value))
            else:
                columns.append(value)
        return np.column_stack(columns)

    def params(self, u: _Array) -> _Array:
        params = np.empty((u.shape[0], len(self.bounds)))
        for k, value in self.held.items():
            params[:, k] = value
        for column, k in enumerate(self.free):
            low, high = self.bounds[k]
            free = u[:, column]
            if low is not None and high is not None:
                params[:, k] = low + (high - low) * special.expit(free)
            elif low is not None:
                params[:, k] = low + np.exp(free)
            elif high is not None:
                params[:, k] = high - np.exp(free)
            else:
                params[:, k] = free
        return params


def _down(
    chance: Callable[[_Array], _Array],
    ff: _Array,
    u: _Array,
    least_gain: float = _GAIN,
) -> tuple[_Array, _Array]:
    """Go down from every row of ``u`` at once, by the Levenberg-Marquardt
    method with differences for the derivatives: where each ended, and its
    sum of squares."""
    rows, size = u.shape
    # A parameter with no bound has the units of the data, and can lie so
    # far from 0 that a small step from it is lost in its last digits
    step = np.maximum(
        1e-7 * np.ptp(u, axis=0),
        8.0 * np.spacing(np.max(np.abs(u), axis=0)),
    )
    off = chance(u) - ff
    squares = np.sum(off**2, axis=1)
    damping = np.full(rows, 1e-2)
    eye = np.eye(size)
    going = np.isfinite(squares)
    for _ in range(_STEPS):
        k = np.flatnonzero(going)
        if k.size == 0:
            break
        ahead = u[k][:, None, :] + step * eye
        taken = np.einsum("rjj->rj", ahead - u[k][:, None, :])
        slope = np.stack(
            [
                (chance(ahead[:, j]) - ff - off[k]) / taken[:, j : j + 1]
                for j in range(size)
            ],
            axis=2,
        )
        slope = np.where(np.abs(slope) < 1e100, slope, 0.0)
        # In units in which each parameter's own curvature is 1, so that
        # the damping, which is kept above 0, leaves no system singular
        unit = np.sqrt(np.sum(slope**2, axis=1))
        unit = np.where(unit > 0, unit, 1.0)
        slope = slope / unit[:, None, :]
        normal = np.einsum("rij,rik->rjk", slope, slope)
        normal = normal + damping[k, None, None] * eye
        down = np.einsum("rij,ri->rj", slope, off[k])
        moved = (
            u[k] - np.linalg.solve(normal, down[:, :, None])[:, :, 0] / unit
        )
        new = chance(moved) - ff
        lower = np.sum(new**2, axis=1)
        better = lower < squares[k]
        # Done where a step taken gains nothing more, or none can be found
        gain = np.where(better, squares[k] - lower, 0.0)
        still = np.where(
            better,
            gain > least_gain * squares[k] + 1e-3 * _NONE,
            damping[k] < _STUCK,
        )
        at = k[better]
        u[at], off[at], squares[at] = moved[better], new[better], lower[better]
        damping[k] = np.maximum(
            damping[k] * np.where(better, 0.1, 10.0), 1e-10
        )
        going[k] = still
    return u, squares


def _look(
    dist: Any,
    law: _Law,
    coordinates: _Coordinates,
    offset: int,
    x: _Array,
    ff: _Array,
    least_gain: float,
    seen: "Seen | None" = None,
) -> tuple[_Array, _Array]:
    """The coordinates of the lowest points found from the starts, and
    their sums of squares; of points ``seen`` through windows, where it is
    given."""

    def chance(u: _Array) -> _Array:
        return _chance(dist, coordinates.params(u), offset, x, seen)

    none = np.empty((0, len(coordinates.free))), np.empty(0)
    u = coordinates.of(_candidates(law, dist, x, ff, coordinates, offset))
    u = np.unique(u[np.all(np.isfinite(u), axis=1)], axis=0)
    if u.shape[0] == 0:
        return none
    values = chance(u)
    squares = np.sum((values - ff) ** 2, axis=1)
    starts: list[int] = []
    for k in np.argsort(squares):
        if not np.isfinite(squares[k]) or len(starts) == _STARTS:
            break
        apart = np.abs(values[starts] - values[k])
        if np.all(np.max(apart, axis=1, initial=0.0) > _ALIKE):
            starts.append(int(k))
    if not starts:
        return none
    return _down(chance, ff, u[starts], least_gain)


def _chance(
    dist: Any,
    params: _Array,
    offset: int,
    x: _Array,
    seen: "Seen | None" = None,
) -> _Array:
    """The chance of failure by each age of ``x`` under each row of
    ``params``; given their windows, of points ``seen`` through them."""
    # (near the smallest number held a product of two rounds to 0, and with
    # it the chance of failure)
    size = np.abs(params)
    lost = np.any((size > 0) & ((size < 1e-200) | (size > 1e200)), axis=1)
    params = np.where(lost[:, None], np.nan, params)
    if seen is not None:
        return chance_of_many(dist, seen, params, offset)
    ages = x - params[:, :1] if offset else x
    out = dist.ff(ages, *params[:, offset:].T[:, :, None])
    return np.asarray(out, dtype=float)


def laws_over(
    model: Any, x: npt.NDArray, ff: npt.NDArray, params: npt.ArrayLike
) -> _Array:
    """The parameters (an offset first) of the laws of the model's family to
    start a search from over the points ``(x, ff)``, a row each, with those
    that are fixed at their values in ``params``. No rows for a distribution
    whose laws are not known here."""
    dist, offset = model.dist, int(model.offset)
    law = _LAWS.get(type(getattr(dist, "dist", dist)).__name__)
    at = np.asarray(params, dtype=float)
    if law is None:
        return np.empty((0, at.size))
    held = {int(k): float(at[k]) for k in model.fitting_info["fixed_idx"]}
    coordinates = _Coordinates(model.bounds, held)
    with np.errstate(all="ignore"):
        rows = _candidates(
            law,
            dist,
            np.asarray(x, dtype=float),
            np.asarray(ff, dtype=float),
            coordinates,
            offset,
        )
        # (those inside the bounds)
        inside = np.all(np.isfinite(coordinates.of(rows)), axis=1)
    return np.unique(rows[inside], axis=0)


def deeper_start(
    model: Any,
    x: npt.NDArray,
    ff: npt.NDArray,
    params: npt.ArrayLike,
    reached: float,
    seen: "Seen | None" = None,
) -> _Array | None:
    """The parameters (an offset first) of a member with a sum of squares
    below ``reached``, over the points ``(x, ff)``, from which to search
    again; ``None`` where the look finds none, and for a distribution whose
    laws are not known here. ``params`` are those that a search reached,
    the fixed ones among them. ``seen`` are the points with their windows,
    where they have some."""
    dist, offset = model.dist, int(model.offset)
    law = _LAWS.get(type(getattr(dist, "dist", dist)).__name__)
    if law is None:
        return None
    at = np.asarray(params, dtype=float)
    held = {int(k): float(at[k]) for k in model.fitting_info["fixed_idx"]}
    coordinates = _Coordinates(model.bounds, held)
    if not coordinates.free:
        return None
    x, ff = np.asarray(x, dtype=float), np.asarray(ff, dtype=float)
    points, chances = x, ff
    if x.size > _MOST_POINTS:
        few = np.linspace(0, x.size - 1, _MOST_POINTS).round().astype(int)
        points, chances = x[few], ff[few]
        thinned = None if seen is None else seen.some(few)
    else:
        thinned = seen
    with np.errstate(all="ignore"):
        u, squares = _look(
            dist, law, coordinates, offset, points, chances, _GAIN, thinned
        )
        if squares.size == 0:
            return None
        found = coordinates.params(u)
        if points is not x:
            off = _chance(dist, found, offset, x, seen) - ff
            squares = np.sum(off**2, axis=1)
    squares = np.where(np.isfinite(squares), squares, np.inf)
    k = int(np.argmin(squares))
    if np.isfinite(reached):
        reached -= max(_LOWER * reached, _NONE)
    if squares[k] >= reached or not np.all(np.isfinite(found[k])):
        return None
    return found[k]


#: What a family tends to as its offset falls without bound, for those
#: that do not say so themselves (``_offset_limit_family``)
_FAR_BELOW = {
    "InverseGaussian_": "Normal",
    "BirnbaumSaunders_": "Normal",
    "Gompertz_": "Gumbel",
}


def limit_family(
    dist: Any,
    offset: bool,
    x: npt.NDArray,
    ff: npt.NDArray,
    seen: "Seen | None" = None,
) -> tuple[float, str, str] | None:
    r"""The least sum of squares over the points ``(x, ff)`` of another
    family that ``dist`` tends to and no member reaches, which it is (to
    follow "where") and what to fit instead; ``None`` where none is known.

    - With an offset that falls without bound, a LogNormal, a Gamma, an
      InverseGaussian or a BirnbaumSaunders tends to a Normal, a
      LogLogistic to a Logistic and a Weibull or a Gompertz to a Gumbel
      (``_offset_limit_family``, ``_FAR_BELOW``).
    - An ExpoWeibull whose ``mu`` grows without bound, with ``beta``
      falling to 0, tends to
      :math:`\exp(-(x/x_0)^{-k})`: near :math:`(x/\alpha)^\beta = T`, with
      ``mu`` :math:`e^T`, :math:`(1 - e^{-(x/\alpha)^\beta})^\mu` is
      :math:`\exp(-e^{T - (x/\alpha)^\beta})`, and the exponent is
      ``-T beta log(x / x0)`` to first order.

    Of points ``seen`` through windows only the first are known here.
    """
    x, ff = np.asarray(x, dtype=float), np.asarray(ff, dtype=float)
    outside = 0.0
    limit: Any = None
    if offset:
        family = getattr(dist, "_offset_limit_family", None)
        if family is not None:
            limit = family()
        if limit is None and type(dist).__name__ in _FAR_BELOW:
            from surpyval.univariate import parametric

            limit = getattr(parametric, _FAR_BELOW[type(dist).__name__])
        if limit is None:
            return None
        what = f"gamma falls without bound and it is a {limit.name}"
        advice = f"fit surpyval.{limit.name}"
    elif type(dist).__name__ == "ExpoWeibull_" and seen is None:
        from surpyval.univariate.parametric import GumbelLEV

        limit = GumbelLEV
        inside = x > 0
        outside = float(np.sum(ff[~inside] ** 2))
        x, ff = np.log(x[inside]), ff[inside]
        what = "mu grows without bound and the log of the age is a GumbelLEV"
        advice = "fit surpyval.GumbelLEV to the logs of the data"
    else:
        return None
    law = _LAWS.get(type(limit).__name__)
    if law is None or x.size == 0:
        return None
    coordinates = _Coordinates(limit.bounds, {})
    with np.errstate(all="ignore"):
        squares = _look(limit, law, coordinates, 0, x, ff, 1e-13, seen)[1]
    squares = squares[np.isfinite(squares)]
    if squares.size == 0:
        return None
    return float(np.min(squares)) + outside, what, advice


def _candidates(
    law: _Law,
    dist: Any,
    x: _Array,
    ff: _Array,
    coordinates: _Coordinates,
    offset: int,
) -> _Array:
    """The parameters of the laws to look at, with those that are fixed at
    their values; with an offset, for each of ``_OFFSETS``."""
    low, high = getattr(dist, "dist", dist).support
    found = []
    if offset:
        # (an offset lies below the first failure)
        first = float(coordinates.bounds[0][1] or 0.0)
        wide = _range(x)
        gammas = [first - gap * wide for gap in _OFFSETS]
        if 0 in coordinates.held:
            gammas = [coordinates.held[0]]
    else:
        gammas = [0.0]
    for gamma in gammas:
        y = x - gamma
        inside = (y > low) & (y < high)
        if np.unique(y[inside]).size == 0:
            continue
        rows = _laws(law, y[inside], ff[inside])
        if offset:
            rows = np.column_stack([np.full(len(rows), gamma), rows])
        found.append(rows)
    if not found:
        return np.empty((0, len(coordinates.bounds)))
    rows = np.concatenate(found)
    for k, value in coordinates.held.items():
        rows[:, k] = value
    return rows
