r"""The chance that an item never fails: a joint model's survival at an
infinite age.

An item with the path parameters ``b`` outlives every age with the chance
``exp(-H(inf | b))``. Where its marker levels off or carries it towards
failure, and where the marker only follows the log of age, ``H(inf | b)`` is
infinite: the item fails in the end. Where the marker carries it away from
failure for good (a straight line that falls, with an effect above 0) the
cumulative hazard has a limit. The survival at an infinite age is the average
of ``exp(-H(inf | b))`` over the item's paths, given its readings and its
survival to its age now.

It is not taken from a very late finite age: the paths still running there
are cut off so sharply that the average over them is no longer accurate, and
a survival that is on its way to 0 slowly (items that differ much in their
hazard) looks as if it had levelled off. At a late age ``X`` instead the
average is over the paths of the items still running, each times the chance
that it runs for ever from there, ``exp(-(H(inf | b) - H(X | b)))``
(:func:`log_outlives`):

.. math::
    S(\infty) = S(X)\, E\big[e^{-(H(\infty \mid b) - H(X \mid b))}
    \mid T > X\big],

which holds at any ``X``.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from surpyval.utils.warnings import caller_stacklevel

from ._laplace import sigma_points
from ._likelihood import (
    JointArrays,
    Model,
    _path_params,
    cause_thetas,
    log_hazard,
    log_integrals,
    log_integrand,
)
from ._predict_nodes import DROP, integrals, placed

#: The late ages tried in turn, as multiples of the model's ``alpha`` past
#: the item's age: the first from which the items still running run for ever.
#: (Later the average over the paths is up to 3% out itself.)
LATE = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
#: That is: this share of them. The chance of never failing is then within
#: 0.15%, on 377 random sets of two varying parameters whose lives differ by
#: up to four factors of e a standard deviation (median 1e-7, 0.02% where up
#: to one and a half). With three it is as the ordinary rule is (0.05% to
#: 0.8% on five sets).
SURE = 0.99
#: Where fewer than this share of them do at the last of those ages, and the
#: chance is above that, it may be more than 0.1% out.
ENOUGH = 0.95
SEEN = 1e-12
#: The points along a hazard so steep are this much closer together than an
#: ordinary prediction's, which are up to 1% out here (1e-4 with these). For
#: more than two varying parameters it is the rule across the slope that is
#: the coarser, and they are as they are.
CLOSER = 3.0
#: The earlier ages tried in turn, likewise: the first by which nearly every
#: item that fails has failed, all but this chance.
EARLIER = (5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1e3, 1e4, 1e5)
REST = 1e-7
#: The log of a hazard (per unit of log age) that ends an item, and of one
#: that is nothing.
ENDS = float(np.log(745.0))
NOTHING = -45.0
#: A survival whose log is below this is 0 in a double.
GONE = 745.0
#: How far on a path's hazard is looked at, in units of log age: from the
#: late age to 1e31 times it.
FURTHER = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 72.0])
#: The pieces of it that a hazard that dies away slowly is integrated over,
#: each by Gauss and Legendre's rule.
PIECE = 0.5
_X, _W = np.polynomial.legendre.leggauss(8)
#: The nodes times ages worked out at once, at most.
PART = 50_000


def log_outlives(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    b: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """``-(H(inf | b) - H(t | b))`` at the points ``b`` ``(N, K, q)``, ``(N,
    K)``: the log of the chance that an item still running at ``t`` never
    fails. 0 where its hazard has died away by then, ``-inf`` where it
    fails in the end."""
    params = np.asarray(_path_params(theta, model.layout, arrays.Z, b))
    out = np.empty(params.shape[:2])
    size = max(1, PART // (len(t) * FURTHER.size))
    with np.errstate(all="ignore"):
        for lo in range(0, params.shape[1], size):
            some = slice(lo, lo + size)
            out[:, some] = _outlives(theta, model, arrays, params[:, some], t)
    return out


def _outlives(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    params: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    aft = model.layout.survival == "AFT"
    if aft:
        from . import _aft

        thetas = [theta]
    else:
        thetas = cause_thetas(theta, model.layout)

    def log_rate(v: npt.NDArray, at: npt.NDArray, rows: Any) -> npt.NDArray:
        """The log of the hazard (AFT: of the rate of ageing) per unit of
        log age, ``v`` past the log of ``t``."""
        s = t[rows, None] * np.exp(v)
        items = arrays.take(rows)
        path, c = model.path, model.centre
        total = np.full(at.shape[:2] + v.shape, -np.inf)
        for th in thetas:
            if aft:
                log_h = _aft._log_rate(th, path, at, items, s, c)
            else:
                log_h = log_hazard(th, path, at, items, s, c)
            total = np.logaddexp(total, np.asarray(log_h))
        return _filled(total + np.log(s)[:, None, :])

    every = np.arange(len(t))
    far = log_rate(FURTHER, params, every)
    # falling still at the last ages, or gone: the integral has a limit
    settles = (far[..., -1] < far[..., -2]) | np.isneginf(far[..., -1])
    # (AFT: the age still to be used up has no such cap)
    ends = ~settles if aft else ~settles | (far.max(axis=-1) > ENDS)
    left = np.where(ends, np.inf, 0.0)
    slow = ~ends & (far.max(axis=-1) > NOTHING)
    for i in np.flatnonzero(slow.any(axis=1)):
        which = np.flatnonzero(slow[i])
        for some in np.array_split(which, 1 + len(which) // 40):
            left[i, some] = _still(log_rate, params[i : i + 1, some], int(i))
    if not aft:
        return -left
    log_a = _aft.log_age(theta, model.path, params, arrays, t, model.centre)
    more = np.exp(
        _aft._log_H0_between(
            np.asarray(log_a), np.log(left), theta, np.ones(len(t), bool)
        )
    )
    return -np.where(left > 0, more, 0.0)


def _filled(log_rate: npt.NDArray) -> npt.NDArray:
    """``log_rate`` with the ages at which it is not a number (two infinite
    terms of opposite sign) given its value at the last age before."""
    lost = np.isnan(log_rate)
    if lost.any():
        for k in range(1, log_rate.shape[-1]):
            log_rate[..., k] = np.where(
                lost[..., k], log_rate[..., k - 1], log_rate[..., k]
            )
    return log_rate


def _still(log_rate: Any, params: npt.NDArray, row: int) -> npt.NDArray:
    """The integral over log age of the hazard of some paths of the item
    ``row``, ``(1, K, P)``, from the late age on: piece by piece, and past
    the last as the power of age it then follows."""
    edges = np.arange(0.0, FURTHER[-1], PIECE)
    v = (edges[:, None] + PIECE * (_X + 1.0) / 2.0).ravel()
    rows = np.array([row])
    values = np.exp(log_rate(v, params, rows)[0])
    weight = np.tile(_W * PIECE / 2.0, len(edges))
    last = log_rate(FURTHER[-2:], params, rows)[0]
    slope = (last[:, 1] - last[:, 0]) / (FURTHER[-1] - FURTHER[-2])
    rest = np.where(np.isneginf(last[:, 1]), 0.0, -np.exp(last[:, 1]) / slope)
    return values @ weight + rest


def at_infinity(
    theta: dict,
    model: Model,
    items: Callable[[npt.NDArray], JointArrays],
    age: float,
    scale: float,
    warn: bool = True,
) -> tuple[float, float]:
    """``(late, log_sf)``: the log of the chance that the item still running
    at ``age`` never fails, ``-inf`` where it fails in the end, and a late
    age by which nearly every item that fails has: the one of :data:`LATE`
    after that the chance is taken from (the last where it fails in the
    end). ``items(times)``: the item's
    arrays, a row for each of the ages ``times``. ``warn``: say so where the
    chance may be more than 0.1% out."""
    late, log_sf = age, -np.inf
    said: list[Callable[[], None]] = []
    for multiple, after in zip(LATE, LATE[1:] + LATE[-1:]):
        further = age + multiple * scale
        try:
            saying: list[Callable[[], None]] = []
            log_sf_late, log_ever = _from(
                theta, model, items, np.array([age, further]), saying.append
            )
        except np.linalg.LinAlgError:
            # (Laplace's approximation, with no peak to be taken at there)
            log_sf_late, log_ever = -np.inf, -np.inf
        if not log_sf_late > -GONE:
            # below the least double, whatever is left of it: 0, or the
            # chance found from an earlier age
            if not np.isfinite(log_sf):
                late = age + LATE[-1] * scale
            return late, log_sf
        late, log_sf = age + after * scale, log_sf_late + log_ever
        said = saying
        if log_ever > np.log(SURE):
            break
    else:
        if warn and log_ever < np.log(ENOUGH) and log_sf > np.log(SEEN):
            warnings.warn(
                "The chance that this item never fails, "
                f"{np.exp(log_sf):.3g}, may be more than 0.1% out: items "
                "like it differ so much in their hazard that many of those "
                f"still running at {LATE[-1]:g} times alpha fail later. "
                "Take it as approximate, and check the spread of the path's "
                "parameters and the marker's effect.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
    # (of the age it is taken from, not of each that was tried)
    if warn and log_sf > np.log(SEEN):
        for what in said:
            what()
    return late, log_sf


def _from(
    theta: dict,
    model: Model,
    items: Callable[[npt.NDArray], JointArrays],
    times: npt.NDArray,
    say: Callable[[Callable[[], None]], None],
) -> tuple[float, float]:
    """The log of the survival from the first of the two ages ``times`` to
    the second, and of the chance of never failing from there. ``say`` is
    given what would say that they may be out."""
    many = items(times)
    zero = np.zeros(2)
    log_I = np.empty(2)
    log_ever = -np.inf
    if model.layout.q <= 2:
        model = dataclasses.replace(model, closer=CLOSER)
    with np.errstate(all="ignore"):
        model, parts = placed(theta, model, many, times, warn=say)
        for rows, nodes in parts:
            here = nodes()
            some = many.take(rows)
            log_I[rows] = log_integrals(
                theta, model, some, here, times[rows], zero[rows], True
            )
            for k in np.flatnonzero(rows == 1):
                one = many.take(np.array([1]))
                if isinstance(here, tuple):
                    b, log_w = here[0][k : k + 1], here[1][k : k + 1]
                    log_p = log_integrand(
                        theta,
                        model,
                        one,
                        (b, log_w),
                        times[1:],
                        zero[1:],
                        True,
                    )[0]
                else:
                    points, w = sigma_points(here)
                    b, log_p = points[k : k + 1], np.log(w)
                near = log_p > np.max(log_p) - DROP
                ever = log_outlives(theta, model, one, b[:, near], times[1:])[
                    0
                ]
                log_ever = float(
                    logsumexp(log_p[near] + ever) - logsumexp(log_p[near])
                )
    return float(log_I[1] - log_I[0]), log_ever


def failed_by(
    theta: dict,
    model: Model,
    items: Callable[[npt.NDArray], JointArrays],
    age: float,
    scale: float,
    last: float,
    end: float | None = None,
) -> float:
    """An age by which the item has failed, if it fails by ``last``, but for
    a chance of :data:`REST`: the first of ``age`` plus :data:`EARLIER`
    times ``scale``, or ``last``. ``end``: its survival to ``last``, where
    known."""
    if not last > age + EARLIER[0] * scale:
        return last

    def sf(t: float) -> float:
        times = np.array([age, t])
        with np.errstate(all="ignore"):
            model_t, parts = placed(theta, model, items(times), times)
            log_I = integrals(
                theta, model_t, items(times), list(parts), times, np.zeros(2)
            )
            return float(np.exp(log_I[1] - log_I[0]))

    end = sf(last) if end is None else end
    for multiple in EARLIER:
        early = age + multiple * scale
        if early >= last:
            break
        if sf(early) - end <= REST:
            return early
    return last
