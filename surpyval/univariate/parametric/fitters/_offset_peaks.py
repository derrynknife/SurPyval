"""The peaks of an offset model's likelihood on the two sides of an entry
time (#2043).

A life seen only because it lasted to its entry time ``t`` is counted by its
survival past ``t``. An offset beyond ``t`` puts every failure after it, so
that survival is 1 and says nothing, and one before it does not. The
likelihood has a kink where the offset meets ``t``, and it can have a peak on
each side. A search that stops at one says nothing of the other.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

from surpyval.univariate.parametric.fitters import (
    Gradient,
    minimize_with_gradient,
)
from surpyval.univariate.parametric.fitters._truncated_limits import higher
from surpyval.utils.warnings import ignoring_warnings

#: The most BFGS iterations of a search with the offset held.
_ITERATIONS = 100
#: The slope that such a search stops at for a reading, which only has to say
#: where a valley is.
_SLOPE = 1e-2
#: The offset's distance below the first failure, in that of an entry time,
#: at the first two readings past that time (and before it, one over the
#: first), and how each of the others is to the last, in and out.
_PAST, _HALF, _FOURFOLD = (0.98, 0.9), 0.5, 4.0
#: The least distance it comes to, in that of the last entry time, and the
#: most, in the range of the data. (Nearer, the likelihood is on its way up
#: to where it is unbounded, and further on its way to the family's limit.)
_NEAREST, _FURTHEST = 1e-3, 10.0
#: How far (in deviance) above the lowest the readings are followed, and a
#: difference between two that is not rounding.
_RISE, _LEVEL = 4.0, 1e-6
#: How near the fit a valley's lowest reading is still looked into.
_NEAR = 0.1


def held_minimum(
    fun: Callable[..., Any],
    args: tuple,
    u: npt.NDArray,
    gtol: float = 1e-5,
) -> "tuple[float, npt.NDArray] | None":
    """The least of ``fun(u, *args)`` that a BFGS search over the search
    vector's other parameters finds from ``u``, its offset (first) held, and
    where; ``None`` where it is not finite."""
    head = u[:1]

    def held(v: Any) -> Any:
        return fun(np.concatenate([head, v]), *args)

    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            f, at = float(held(u[1:])), u[1:]
            res = minimize_with_gradient(
                held,
                at,
                jac=Gradient(held),
                method="BFGS",
                options={"maxiter": _ITERATIONS, "gtol": gtol},
            )
            if np.isfinite(res.fun) and not f < float(res.fun):
                f, at = float(res.fun), res.x
        except (ValueError, ArithmeticError, TypeError):
            return None
    return (f, np.concatenate([head, at])) if np.isfinite(f) else None


def _readings(start: float, last: float, end: float) -> list[float]:
    """The logs of the offset's distances below the first failure that the
    likelihood is read at, on the way from the first entry time that is met,
    ``start`` below it, over the last, ``last`` below it, to ``end``: each
    half the one before (four times it on the way out), with those of
    ``_PAST`` where the last entry time is passed."""
    inward = end < start
    way, past = (-1.0, np.log(_PAST)) if inward else (1.0, -np.log(_PAST[:1]))
    step = np.log(_HALF if inward else _FOURFOLD)
    steps = np.arange(np.ceil(np.log(end / start) / step))
    down = np.log(start) + past[0] + step * steps
    near = np.log(last) + past
    apart = down[
        (way * (near[0] - down) > 0.1) | (way * (down - near[-1]) > 0.1)
    ]
    return sorted((float(v) for v in np.r_[apart, near]), reverse=inward)


def higher_peak(
    model: Any,
    fun: Callable[..., Any],
    args: tuple,
    u_full: npt.NDArray,
    neg_ll: float,
) -> "tuple[npt.NDArray, float] | None":
    """The parameters of a member that is more likely than ``neg_ll``, next
    to a peak with the offset on the other side of an entry time than that
    of the fit at ``u_full`` (its search vector), and its negative
    log-likelihood; or ``None``.

    The likelihood is read at offsets ever further from the fit's, the other
    parameters at their best for each. A peak is a valley of those readings:
    it falls and rises again. One that goes on falling is on its way up to
    where the likelihood is unbounded, or to the family's limit, and is not
    one.
    """
    info = model.fitting_info
    free = [i for i in range(len(u_full)) if i not in set(info["fixed_idx"])]
    high = model.bounds[0][1]
    if not model.offset or not free or free[0] != 0 or high is None:
        return None
    natural = np.array(info["inv_trans"](u_full), dtype=float)
    entries = np.asarray(model.surv_data.t, dtype=float)[:, 0]
    gaps = high - entries[np.isfinite(entries) & (entries < high)]
    here = high - natural[0]
    nearer, further = gaps[gaps < here], gaps[gaps > here]

    def reading(
        log_gap: float, start: npt.NDArray
    ) -> "tuple[float, npt.NDArray] | None":
        """The likelihood with the offset ``exp(log_gap)`` before the first
        failure, the others searched for from ``start``'s."""
        values = natural.copy()
        values[0] = high - np.exp(log_gap)
        u = start.copy()
        u[0] = np.asarray(info["transform"](values), dtype=float)[0]
        if not np.isfinite(u[0]):
            return None
        return held_minimum(fun, args, u, _SLOPE)

    at = np.array(u_full, dtype=float)[free]
    found = []
    if nearer.size:
        last = float(nearer.min())
        way = _readings(float(nearer.max()), last, _NEAREST * last)
        found.append(_valley(reading, way, last, at, neg_ll))
    if further.size:
        x = np.asarray(model.surv_data.x, dtype=float)
        last = float(further.max())
        end = max(_FURTHEST * float(np.ptp(x[np.isfinite(x)])), 20.0 * last)
        way = _readings(float(further.min()), last, end)
        found.append(_valley(reading, way, last, at, neg_ll))
    peaks = [one for one in found if one is not None]
    if not peaks:
        return None
    value, u = min(peaks, key=lambda one: one[0])
    if not higher(value, neg_ll):
        return None
    full = np.array(u_full, dtype=float)
    full[free] = u
    return np.array(info["inv_trans"](full), dtype=float), value


def _valley(
    reading: Callable[..., Any],
    way: list[float],
    last: float,
    start: npt.NDArray,
    neg_ll: float,
) -> "tuple[float, npt.NDArray] | None":
    """The lowest point of the valleys of ``reading`` over the distances
    ``way`` (``_readings``, over a last entry time at ``last``) that come
    near ``neg_ll``, its value first; ``None`` where there is none."""
    found: list[tuple[float, float, npt.NDArray]] = []
    inward = way[-1] < way[0]
    for log_gap in way:
        read = reading(log_gap, found[-1][2] if found else start)
        if read is None:
            break
        found.append((log_gap, *read))
        if 2.0 * (read[0] - min(f for _, f, _ in found)) > _RISE:
            break
        # Past the last entry time the likelihood is that of lives seen from
        # the start: one valley, before it rises on the way to the corner.
        # (Where it rises from that time on, there is none.) Before the
        # first, a hump next to the entry time comes before the valley
        clear = [f for where, f, _ in found if where < np.log(last)]
        if inward and len(clear) > 1 and clear[-1] - clear[-2] > _LEVEL:
            break
    best = None
    for (before, f0, _), (_, f, at), (after, f1, _) in zip(
        found, found[1:], found[2:]
    ):
        if not (f <= f0 and f < f1 and f < neg_ll + _NEAR):
            continue
        place = minimize_scalar(
            _value(reading, at),
            bounds=sorted((before, after)),
            method="bounded",
            options={"xatol": 1e-3},
        )
        read = reading(float(place.x), at) if place.fun < f else (f, at)
        if read is not None and (best is None or read[0] < best[0]):
            best = read
    return best


def _value(
    reading: Callable[..., Any], start: npt.NDArray
) -> Callable[[float], float]:
    """The value alone of ``reading``, from ``start``; ``inf`` for none."""

    def value(log_gap: float) -> float:
        read = reading(log_gap, start)
        return np.inf if read is None else read[0]

    return value
