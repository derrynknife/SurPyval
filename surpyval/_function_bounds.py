"""Confidence bounds on functions of a fitted model's parameters, by each
of the package's kinds, for a model that has no bounds of its own on them:
a quantile, a mean, a rate, a survival probability.

One quantity at one point is a number ``g(theta)``. It is bounded on a
``Scale``, where its range has no ends (the log of a time or a rate, the
log of the cumulative hazard for a survival probability), and carried
back, so a bound is always a value the quantity can take:

- ``"wald"``: the estimate and a normal quantile of its delta-method
  standard error (Meeker and Escobar 1998, section 8.4), from the
  covariance of the parameters;
- ``"lr"``: the extremes of ``g`` over the parameters that the
  likelihood-ratio test does not reject (Meeker and Escobar 1998, section
  8.3; Venzon and Moolgavkar 1988), by the package's one search,
  :func:`~surpyval._likelihood_ratio.profile.profile_bounds`;
- ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals of ``g``
  over the model's bootstrap refits (Efron and Tibshirani 1993, ch. 13 and
  14), by :class:`~surpyval.univariate._refit_bounds.RefitBounds`;
- ``"parametric_bootstrap"``: the percentile interval over refits to data
  simulated from the fit.

The model says where these come from (:class:`Source`).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.utils.linalg import bound_signs, delta_method_se
from surpyval.utils.validation import warn_outside_unit_interval
from surpyval.utils.warnings import caller_stacklevel


class Scale(NamedTuple):
    """The scale a quantity is bounded on: ``to`` takes the quantity's
    value there, and ``back`` gives what is reported, which falls as the
    quantity rises where ``falls``. A value with no finite place on the
    scale is its own bound where it is ``certain`` (a survival of 1 before
    anything can fail), and has none otherwise (an infinite life). ``own``,
    where each value has a scale of its own, gives that of the values at
    some positions."""

    to: Callable[[npt.NDArray], npt.NDArray]
    back: Callable[[npt.NDArray], npt.NDArray]
    falls: bool = False
    certain: bool = True
    own: Callable[[npt.NDArray], Scale] | None = None

    def of(self, at: npt.NDArray) -> Scale:
        """The scale of the values at the positions ``at``."""
        return self if self.own is None else self.own(at)


def _same(v: npt.NDArray) -> npt.NDArray:
    return v


#: A quantity of any sign: as it is.
PLAIN = Scale(_same, _same)
#: One that is never negative: its log.
LOG = Scale(np.log, np.exp)
#: A probability: its log-odds.
LOGIT = Scale(
    lambda v: np.log(v) - np.log1p(-v), lambda v: 1 / (1 + np.exp(-v))
)
#: The survival, failure probability and cumulative hazard, each from the
#: cumulative hazard, on its log (so that the three agree).
FROM_HAZARD = {
    "Hf": LOG,
    "sf": Scale(np.log, lambda v: np.exp(-np.exp(v)), falls=True),
    "ff": Scale(np.log, lambda v: -np.expm1(-np.exp(v))),
}


def time_scale(method: str, typical: npt.ArrayLike) -> Scale:
    """The scale of a time that some parameters make infinite, or 0 (a
    quantile or mean life of a model whose units need not all fail): its
    log for the Wald bound, and otherwise ``typical / (typical + t)``,
    which runs from 1 at a time of 0 to 0 at an infinite one, so that a
    likelihood ratio or a resample can reach either, and go past it
    (``past`` of :func:`function_bounds`). ``typical`` is a time of the size
    of the data's, or one for each value: its own estimate, so that its
    bound does not depend on which others are asked with it (percentiles
    are interpolated on the scale). One that is infinite, or not above 0,
    has the median of the others."""
    if method == "wald":
        return Scale(np.log, np.exp, certain=False)
    each = np.array(typical, dtype=float).reshape(-1)
    known = np.isfinite(each) & (each > 0)
    each[~known] = np.median(each[known]) if known.any() else 1.0
    if np.ndim(typical) == 0:
        return _share_of_time(each[0])
    return _shares_of_time(each)


def _shares_of_time(each: npt.NDArray) -> Scale:
    return _share_of_time(each)._replace(
        own=lambda at: _shares_of_time(each[at])
    )


def _share_of_time(typical: Any) -> Scale:
    def back(u: npt.NDArray) -> npt.NDArray:
        # (a search ends within some 1e-12 of an end of the scale)
        u = np.where(u < 1e-12, 0.0, np.minimum(u, 1.0))
        size = typical[:, None] if np.ndim(typical) and u.ndim > 1 else typical
        return size * (1.0 - u) / u

    return Scale(
        lambda t: np.where(np.isposinf(t), 0.0, typical / (typical + t)),
        back,
        falls=True,
        certain=False,
    )


def past_the_ends(
    energy: npt.NDArray, at_zero: npt.ArrayLike, at_infinity: npt.ArrayLike
) -> npt.NDArray:
    """How far past infinity, or 0, the time is at which a cumulative hazard
    should reach ``energy``, where it only ever reaches ``at_infinity``, or
    is past it at the start already, at ``at_zero`` (``past`` of
    :func:`function_bounds`)."""
    most = np.nan_to_num(np.asarray(at_infinity, dtype=float), nan=np.inf)
    first = np.nan_to_num(np.asarray(at_zero, dtype=float), nan=0.0)
    return np.where(most < energy, 1 - most / energy, 1 - energy / first)


def past_a_mean(Hf: Callable[[npt.NDArray], npt.NDArray]) -> float:
    """How far past infinity a mean is: a survival that falls as a power of
    the time has one only where the power is above 1."""
    late = Hf(np.array([1e60, 1e90]))
    return float(1 - (late[1] - late[0]) / np.log(1e30))


def life_scale(method: str, start: float, typical: npt.ArrayLike) -> Scale:
    """The scale of a time to failure from ``start`` on, some ``typical``
    size of it: :func:`time_scale`, or the time itself where it can be
    negative."""
    if start < 0:
        return PLAIN._replace(certain=False)
    return time_scale(method, typical)


def mean_life(
    sf: Callable[[npt.NDArray], npt.NDArray],
    Hf: Callable[[npt.NDArray], npt.NDArray],
    start: float,
    middle: Callable[[], float],
) -> float:
    """The mean of a life with the survival ``sf`` and cumulative hazard
    ``Hf``, both of an array of times, from ``start`` on: the area under
    ``sf``, asked for many times at once (30 times faster than one at a
    time, for the thousands of means of a likelihood-ratio search).
    ``middle()`` is its median, asked for where ``start`` is below 0: the
    area under ``1 - sf`` before it counts against the mean."""
    from surpyval.univariate.regression.tvc_path import integrate_life

    if start >= 0:
        return start + integrate_life(sf, start, Hf)
    median = middle()
    if not np.isfinite(median):
        return median

    def gone(back: npt.NDArray) -> npt.NDArray:
        return -np.expm1(-Hf(median - back))

    return (
        median
        + integrate_life(sf, median, Hf)
        - integrate_life(gone, 0.0, lambda back: -np.log(gone(back)))
    )


def within_one(p: npt.ArrayLike) -> npt.NDArray:
    """The probabilities ``p``, ``nan`` where they are not strictly between
    0 and 1: outside with a warning, and at 0 and 1, which are the ends of
    the support and are not bounded."""
    u = np.asarray(p, dtype=float).reshape(-1)
    u = np.where(warn_outside_unit_interval(u), np.nan, u)
    return np.where((u > 0) & (u < 1), u, np.nan)


class Source(NamedTuple):
    """What a fitted model gives its bounds: its estimated parameters
    ``params``, and what each kind needs, asked for only by that kind (so
    each can refuse for its own reason): ``covariance()`` in the same
    parameters, 0 in the row and column of one that is held;
    ``region()``, its likelihood as a ``LikelihoodRegion`` in them; and
    ``resampled(value, asked)``, the bootstrap interval ``asked`` for
    (:class:`Resampled`) of ``value(theta)`` over the parameters of its
    refits (:func:`over_refits` makes one of a ``RefitBounds``)."""

    params: npt.NDArray
    covariance: Callable[[], npt.NDArray]
    region: Callable[[], Any]
    resampled: Callable[..., npt.ArrayLike] | None = None


class Resampled(NamedTuple):
    """A bootstrap interval asked for: its ``method``, level, side, number
    of refits and seed, and the values' ``names`` (or ``None``)."""

    method: str
    alpha_ci: float
    bound: str
    n_boot: Any
    random_state: Any
    names: Any


def over_refits(
    refits: Callable[[], Any], of: Callable[[Any], npt.NDArray]
) -> Callable[..., npt.ArrayLike]:
    """:class:`Source`'s ``resampled`` for a model whose bootstrap is a
    ``RefitBounds``, ``refits()``, with ``of(fit)`` the parameters of a
    refit."""

    def resampled(
        value: Callable[[npt.NDArray], npt.NDArray],
        estimate: npt.NDArray,
        asked: Resampled,
    ) -> npt.ArrayLike:
        kept = refits()
        fits = kept.refits(asked.n_boot, asked.random_state)
        fits.warn(
            advice="treat the bounds as rough, and compare them with "
            "method='lr', which needs no refits"
        )
        return kept.interval(
            asked.method,
            lambda fit: value(of(fit)),
            estimate,
            asked.alpha_ci,
            asked.bound,
            asked.n_boot,
            asked.random_state,
            fits,
            names=asked.names,
        )

    return resampled


def function_bounds(
    source: Source,
    value: Callable[[npt.NDArray, npt.NDArray], npt.ArrayLike],
    size: int,
    scale: Scale,
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any = 1000,
    random_state: Any = None,
    names: Any = None,
    past: Callable[[npt.NDArray, npt.NDArray], npt.ArrayLike] | None = None,
) -> npt.NDArray:
    """The ``method`` bounds of ``size`` values, on ``scale``:
    ``value(theta, at)`` gives those at the positions ``at`` for the
    parameters ``theta``. ``(size, 2)`` for ``bound="two-sided"``, else
    ``(size,)``.

    Where the value has no finite place on its scale both bounds are the
    estimate, or ``nan`` with a warning where that is not certain
    (:class:`Scale`); where the estimate is ``nan``, so are they. ``names``
    name the values in a warning.

    On a :func:`time_scale`, a time that is infinite at the estimate, or 0,
    is so at every parameter about it too, and a search that starts there
    has nothing to climb: it would give the estimate for a bound, however
    short a time the data allow. ``past(theta, at)`` is how far past the end
    such a time is, 0 where it is just reached (a quantile at ``p``: how far
    ``p`` is above the chance of ever failing), so that the values go on
    changing there. Every one of them is the same infinite, or 0, time in
    what is reported."""
    theta = np.asarray(source.params, dtype=float)
    every = np.arange(size)

    def psi(th: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            v = np.asarray(value(th, at), dtype=float)
            out = scale.of(at).to(v)
            ends = np.isposinf(v) | (v == 0)
            if past is None or method == "wald" or not ends.any():
                return out
            out = np.array(out, dtype=float)
            far = np.asarray(past(th, at[ends]), dtype=float)
            out[ends] += np.where(v[ends] == 0, far, -far)
            return out

    hat = psi(theta, every)
    two = bound == "two-sided"
    side = bound
    if scale.falls and not two:
        side = {"lower": "upper", "upper": "lower"}[bound]
    out = np.repeat(hat[:, None], 2 if two else 1, axis=1)
    at = np.flatnonzero(np.isfinite(hat))
    if not scale.certain and np.isinf(hat).any():
        lost = np.flatnonzero(np.isinf(hat))
        out[lost] = np.nan
        _warn_undefined(
            lost.size,
            size,
            names,
            lost,
            "the estimate is infinite, or 0, and has no variance on the log "
            "scale of the bound",
        )
    if at.size:
        if method == "wald":
            found = _wald(source, psi, hat, at, alpha_ci, side, names)
        elif method == "lr":
            found = _ratio(source, psi, at, alpha_ci, side, bound)
        else:
            assert source.resampled is not None
            named = None if names is None else [names[int(k)] for k in at]
            asked = Resampled(
                method, alpha_ci, side, n_boot, random_state, named
            )
            found = np.asarray(
                source.resampled(lambda th: psi(th, at), hat[at], asked),
                dtype=float,
            ).reshape(at.size, -1)
        out[at] = found
    with np.errstate(all="ignore"):
        out = scale.back(out)
    if not two:
        return out[:, 0]
    return out[:, ::-1] if scale.falls else out


def _wald(
    source: Source,
    psi: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    hat: npt.NDArray,
    at: npt.NDArray,
    alpha_ci: float,
    side: str,
    names: Any,
) -> npt.NDArray:
    theta = np.asarray(source.params, dtype=float)
    covariance = np.array(source.covariance(), dtype=float)
    # A parameter with no variance (one on an edge of its range, an aliased
    # coefficient) leaves a bound only to the values that do not depend on
    # it: the next failure of a unit never repaired, whatever repairs do.
    unknown = np.isnan(np.diag(covariance)) & ~np.isnan(covariance).all()
    covariance[unknown, :] = covariance[:, unknown] = 0.0
    moves = np.zeros(at.size, dtype=bool)
    for k in np.flatnonzero(unknown):
        moves |= _depends_on(int(k), psi, theta, hat, at)
    free = np.flatnonzero(np.any(covariance != 0, axis=0))

    def of_free(moved: npt.NDArray) -> npt.NDArray:
        th = theta.copy()
        th[free] = moved
        return psi(th, at)

    if free.size:
        with np.errstate(all="ignore"):
            se = delta_method_se(
                of_free,
                theta[free],
                covariance[np.ix_(free, free)],
                scale_free=True,
            )
    else:
        se = np.full(at.size, np.nan)
    se[moves] = np.nan
    tail, signs = bound_signs(alpha_ci, side)
    lost = ~np.isfinite(se)
    if lost.any():
        _warn_undefined(
            int(lost.sum()),
            at.size,
            names,
            at[lost],
            "the variance of the estimate, from the inverse of the "
            "information, is not positive there (an estimate at an edge of "
            "its parameters' range, or one that the data barely determine)",
        )
    return hat[at, None] + signs * ndtri(1.0 - tail) * se[:, None]


def _depends_on(
    k: int,
    psi: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    theta: npt.NDArray,
    hat: npt.NDArray,
    at: npt.NDArray,
) -> npt.NDArray:
    """Which of the values ``psi(theta, at)`` change with the parameter
    ``k``, or cannot be had beside its estimate."""
    same = np.zeros(at.size, dtype=bool)
    changed = np.zeros(at.size, dtype=bool)
    for step in (0.01, -0.01):
        moved = theta.copy()
        moved[k] += step * max(1.0, abs(theta[k]))
        found = np.asarray(psi(moved, at), dtype=float)
        same |= found == hat[at]
        changed |= np.isfinite(found) & (found != hat[at])
    return changed | ~same


def _warn_undefined(
    count: int, of: int, names: Any, which: npt.NDArray, why: str
) -> None:
    """The warning of ``count`` Wald bounds, of ``of``, that are ``nan``."""
    named = "" if names is None else f" ({', '.join(_named(names, which))})"
    warnings.warn(
        f"The Wald bound of {count} of {of} values{named} is undefined, and "
        f"nan: {why}. method='lr', where the model has it, does not need "
        "the variance.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _named(names: Any, which: npt.NDArray, most: int = 5) -> list[str]:
    """The ``names`` of the values ``which``, the first few."""
    found = [str(names[int(k)]) for k in which[:most]]
    return found + ["..."] if which.size > most else found


def _ratio(
    source: Source,
    psi: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    at: npt.NDArray,
    alpha_ci: float,
    side: str,
    asked: str,
) -> npt.NDArray:
    region = source.region()
    rows = []
    for k in at:
        one = np.array([k])

        def of(th: npt.NDArray, one: npt.NDArray = one) -> float:
            return float(psi(th, one)[0])

        with bound_as_asked(asked):
            rows.append(profile_bounds(region, of, alpha_ci, side))
    return np.array(rows, dtype=float)
