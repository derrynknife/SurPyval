"""A fit with limits that the user gave to its coefficients (``phi_bounds``),
taken to the best of the values allowed.

The search goes by the log of a coefficient's distance from its limit, so it
creeps up on one for ever, and where the limits are narrow in the covariate's
units it can stop where it began. :func:`best_within` goes on from there by
Newton's method in the coefficients themselves, some of them held on a limit.
One is let go again where the likelihood rises as it comes off. So it ends at a
peak inside the limits, or where every coefficient on a limit would rather be
past it: the slope says that, with the others at their best there, and no
distance has to be called near. Newton's steps do not depend on the units."""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric.fitters.runaway import search_derivatives
from surpyval.utils.no_maximum import maximum_warnings_quiet
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

_Array = npt.NDArray

#: The most steps, and the most that a baseline parameter's log moves in one.
_STEPS, _FARTHEST = 60, 3.0
#: How much of the log-likelihood a further step may promise at the end.
_LEFT = 1e-12
#: The largest standard error of an answer: a likelihood that is level so far
#: has none. A baseline parameter's is of its log, or as a share of one that is
#: large (a scale in hours has a large one); a coefficient's in units of one
#: over its covariate's range.
_WIDEST = 1e3

#: The longest last step, in the same units. What a step promises is told from
#: the size of the likelihood, and on the tail of a rising one with ten million
#: units that is next to nothing; but each step is as long as the last there,
#: about 1, and at a peak it is next to nothing too.
_STILL = 1e-2
#: The shortest step on such a tail: ``exp(beta'Z)`` levels off by ``e`` in a
#: unit of what the coefficients make of the rows, or more slowly.
_ON_A_TAIL = 0.5


class Within(NamedTuple):
    """What :func:`best_within` came to."""

    params: _Array
    #: Minus the log-likelihood there
    neg_ll: float
    #: The coefficients on a limit, by position: 1 on the upper, -1 the lower
    on: dict[int, int]


def units_of(Z: Any, count: int) -> _Array:
    """The size of each of ``count`` coefficients: one over the range of its
    covariate, or 1 where they are not one for each."""
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[1] != count or not len(Z):
        return np.ones(count)
    wide = np.ptp(Z, axis=0)
    return np.where(wide > 0, 1.0 / np.where(wide > 0, wide, 1.0), 1.0)


def off_the_limits(params: _Array, bounds: Any, k: int, Z: Any) -> _Array:
    """``params`` with a coefficient (from position ``k`` on) that is on a
    limit moved a little inside, where the search can start: the log of its
    distance from the limit is finite there.

    Examples
    --------
    >>> from surpyval.univariate.regression._user_bounds import off_the_limits
    >>> bounds = ((0, None), (-1, 2))
    >>> off_the_limits([3.0, 2.0], bounds, 1, [[0.0], [1.0]]).tolist()
    [3.0, 1.999]
    """
    out = np.array(params, dtype=float)
    units = units_of(Z, out.size - k)
    for i in range(k, out.size):
        low, high = _ends(bounds[i])
        step = 1e-3 * min(units[i - k], high - low)
        if out[i] == low:
            out[i] = low + step
        elif out[i] == high:
            out[i] = high - step
    return out


def near_a_limit(params: _Array, bounds: Any, k: int, Z: Any) -> list[int]:
    """The coefficients (numbered from 0) so near a limit that the search, by
    the log of the distance, can take it for a peak."""
    units = units_of(Z, len(params) - k)
    near = []
    for j, (value, bound) in enumerate(zip(params[k:], bounds[k:])):
        low, high = _ends(bound)
        if min(value - low, high - value) < 1e-2 * min(units[j], high - low):
            near.append(j)
    return near


def run_off_still(
    verdict: Any, params: _Array, bounds: Any, k: int, Z: Any
) -> list[int]:
    """The coefficients of ``verdict.runaway`` but for those at a limit,
    where anything else of the fit ran off."""
    near = near_a_limit(params, bounds, k, Z)
    rest = [j for j in verdict.runaway if j not in near]
    return rest if rest or verdict.baseline else list(verdict.runaway)


def _ends(bound: Any) -> tuple[float, float]:
    low, high = bound
    return (
        -np.inf if low is None else float(low),
        np.inf if high is None else float(high),
    )


def best_within(
    neg_ll: Any,
    params: _Array,
    bounds: Any,
    k: int,
    maps: tuple[Any, Any],
    held: "tuple[int, ...]",
    Z: Any,
    tail: "dict[int, bool] | None" = None,
) -> "Within | None":
    """The best parameters near ``params`` with each coefficient (from
    position ``k`` on) inside its ``bounds`` or on one of them, for ``neg_ll``
    of all the parameters; ``None`` where the steps come to none.

    ``maps`` take the parameters to the search's scale, one by one, and back:
    the baseline's are searched on it. Those ``held``, by position, stay.

    A dictionary ``tail`` is given the coefficients, numbered from 0, that the
    likelihood is level in at the start: ``True`` where the first step is still
    a unit long or so (later ones are of rounding), ``False`` where rounding
    is all there is. From where next to nothing is left to gain, and with no
    answer, that is a likelihood that levels off towards a limit far away."""
    transform, natural = maps
    params = np.asarray(params, dtype=float)
    size = params.size
    coefficient = np.arange(size) >= k
    units = np.r_[np.ones(k), units_of(Z, size - k)]
    ends = np.array([_ends(b) for b in bounds], dtype=float)
    low = np.where(coefficient, ends[:, 0], -np.inf) / units
    high = np.where(coefficient, ends[:, 1], np.inf) / units
    with np.errstate(all="ignore"):
        begin = np.asarray(transform(params), dtype=float)
    # (a map of the search's takes a coefficient at 0 to something finite)
    begin = np.where(coefficient, 0.0, begin)
    free = np.array([i for i in range(size) if i not in held], dtype=int)

    def whole(u: Any) -> Any:
        """All the parameters, of the free ones in their own scale."""
        full: Any = np.where(coefficient, params / units, begin)
        for j, i in enumerate(free):
            full = anp.where(np.arange(size) == i, u[j], full)
        own = natural(anp.where(coefficient, inside, full))
        out = anp.where(coefficient, full * units, own)
        fixed = np.isin(np.arange(size), held)
        return anp.where(fixed, params, out)

    # Something that every map back is finite at, for the coefficients
    inside = np.zeros(size)

    def fun(u: Any) -> Any:
        return neg_ll(*whole(u))

    def value(u: _Array) -> float:
        with np.errstate(all="ignore"), ignoring_warnings():
            found = float(fun(u))
        return found if np.isfinite(found) else np.inf

    u = np.where(coefficient, params / units, begin)[free]
    low, high = low[free], high[free]
    u = np.clip(u, low, high)
    here = value(u)
    if not np.isfinite(here):
        return None
    on = np.zeros(free.size, dtype=int)
    base = ~coefficient[free]
    rows = np.asarray(Z, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != size - k:
        # (not one coefficient for each covariate: each by itself)
        rows = np.vstack([np.zeros(size - k), np.eye(size - k)])
    rows = (rows * units[k:])[:, free[~base] - k]
    for turn in range(_STEPS):
        derivatives = search_derivatives(fun, u)
        if derivatives is None:
            return None
        H, g = derivatives
        if not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
            return None
        move = np.flatnonzero(on == 0)
        step, promised, errors = _newton(H, g, move)
        if tail is not None and turn == 0:
            found = _level(H, g, u, base, rows)
            tail.update({int(free[j]) - k: rises for j, rises in found})
        if promised <= _LEFT * max(1.0, abs(here)):
            # (at the best with these held: is one of them better let go?)
            wrong = (on != 0) & (g * on > 0)
            if wrong.any():
                on[np.argmax(np.where(wrong, np.abs(g), -1.0))] = 0
                continue
            size_of = np.maximum(1.0, np.abs(u[move]))
            size_of = np.where(base[move], size_of, 1.0)
            if np.any(errors > _WIDEST * size_of) or np.any(
                np.abs(step[move]) > _STILL * size_of
            ):
                return None
            full = np.asarray(whole(u), dtype=float)
            for j in np.flatnonzero(on):
                # (exactly the number that was given)
                full[free[j]] = ends[free[j], 1 if on[j] > 0 else 0]
            sides = {int(free[j]): int(on[j]) for j in np.flatnonzero(on)}
            return Within(full, value_of(neg_ll, full), sides)
        # (as a share of a value that is large: a positive parameter's scale
        # is its own there, and it can have orders of magnitude to go)
        shares = np.abs(step) / np.maximum(1.0, np.abs(u))
        far = float(np.max(shares[base], initial=0.0))
        step = step * min(1.0, _FARTHEST / far if far > 0 else 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(
                step > 0,
                (high - u) / step,
                np.where(step < 0, (low - u) / step, np.inf),
            )
        first = int(np.argmin(room))
        most = min(1.0, float(room[first]))
        slope = float(g @ step)
        scale = most
        while scale > 1e-12 * most or scale == most:
            new = np.clip(u + scale * step, low, high)
            there = value(new)
            if there <= here + 1e-4 * scale * slope + 1e-15 * abs(here):
                break
            scale *= 0.4
            if scale < 1e-12:
                return None
        else:
            return None
        if scale == most and most < 1.0:
            on[first] = 1 if step[first] > 0 else -1
            new[first] = high[first] if step[first] > 0 else low[first]
        u, here = new, there
    return None


def _level(H: _Array, g: _Array, u: _Array, base: _Array, Z: _Array) -> list:
    """The coefficients that a likelihood with the derivatives ``H`` and ``g``
    at ``u`` is level in, each with whether Newton's step still goes on in it.

    A step, and a standard error, is measured by what it does from one row of
    ``Z`` (in the coefficients' units) to another. On a tail the rows go on
    parting; at a long thin peak, of two covariates that are nearly the same,
    the coefficients move far, make up for each other and no row feels it.

    A baseline parameter above 1 (``base``) is taken by its log, as the search
    has one below 1 already: a scale that runs off with a coefficient does so
    by the exponential of it."""
    by = np.where(base & (u > 1.0), u, 1.0)
    H = H * np.outer(by, by) + np.diag(np.where(by != 1.0, by * g, 0.0))
    step = _newton(H, by * g, np.arange(u.size))[0][~base]
    theirs = np.flatnonzero(~base)
    if np.ptp(Z @ step) > _ON_A_TAIL:
        long = np.abs(step) >= min(_ON_A_TAIL, np.max(np.abs(step)))
        return [(j, True) for j in theirs[long]]
    scale = np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))
    values, axes = np.linalg.eigh(H / np.outer(scale, scale))
    ways = (axes / scale[:, None])[~base]
    felt = np.ptp(Z @ ways, axis=0)
    # (a bend below 1e-12 is of rounding: a tail, or two covariates that are
    # the same to that, which make up for each other)
    apart = felt > 1e-3 * (np.ptp(Z, axis=0) @ np.abs(ways))
    errors = np.where(
        values > 1e-12,
        felt / np.sqrt(np.maximum(values, 1e-12)),
        np.where(apart, np.inf, 0.0),
    )
    return [(j, False) for j in theirs if np.any(errors > _WIDEST)]


def value_of(neg_ll: Any, params: _Array) -> float:
    """``neg_ll`` at ``params``, infinite where it is not a number."""
    with np.errstate(all="ignore"), ignoring_warnings():
        found = float(neg_ll(*params))
    return found if np.isfinite(found) else np.inf


def _newton(
    H: _Array, g: _Array, move: _Array
) -> tuple[_Array, float, _Array]:
    """Newton's step downhill in the coordinates ``move``, what it promises,
    and their standard errors (infinite where nothing curves up)."""
    step = np.zeros(g.size)
    if not move.size:
        return step, 0.0, np.zeros(0)
    inner, slope = H[np.ix_(move, move)], g[move]
    scale = np.sqrt(np.maximum(np.abs(np.diag(inner)), 1e-300))
    values, axes = np.linalg.eigh(inner / np.outer(scale, scale))
    along = axes.T @ (slope / scale)
    curved = np.maximum(np.abs(values), 1e-10)
    step[move] = -(axes @ (along / curved)) / scale
    promised = float(np.sum(along**2 / curved))
    if values[0] <= 1e-12:
        # (no peak here, however flat)
        return step, max(promised, 0.0), np.full(move.size, np.inf)
    errors = np.sqrt(np.sum(axes**2 / values, axis=1)) / scale
    return step, promised, errors


def warn_on_its_bounds(
    said: list[str], fit: str, whose: str, model: str
) -> None:
    """The warning of a ``fit`` that ended on the bounds ``said`` (``["b >=
    0"]``), those of ``whose`` ``phi_bounds``, by its ``model``."""
    if maximum_warnings_quiet():
        return
    names = " and ".join(each.split(" ")[0] for each in said)
    one = len(said) == 1
    warnings.warn(
        "{} ends on {} you gave: {} (phi_bounds of the "
        "{}). The likelihood is higher outside {}, so {} {} the "
        "best of the values allowed and no estimate of {} own. The fit has "
        "no standard errors or Wald bounds: use method='lr', which gives the "
        "range that the data and the bound{} allow. Widen {} if a value "
        "outside can make sense; if none can, these data go against what the "
        "{} assumes.".format(
            fit,
            "a bound" if one else "bounds",
            " and ".join(said),
            whose,
            "it" if one else "them",
            names,
            "is" if one else "are",
            "its" if one else "their",
            "" if one else "s",
            "it" if one else "them",
            model,
        ),
        stacklevel=caller_stacklevel(),
    )
