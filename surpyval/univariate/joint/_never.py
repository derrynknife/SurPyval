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

The same serves a finite age far past ``X`` (:meth:`Forever.log_sf_hf`), with
the hazard from ``X`` to it, integrated in log age, in place of the hazard for
ever: from a thousand times ``alpha`` on, where nearly every item still
running at ``X`` runs for ever.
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
#: The multiple of ``alpha`` past the item's age from which a finite age is
#: taken from an earlier one: up to there the ordinary rule is close. The
#: survival steps there by the ordinary rule's error, up to 9e-7 of itself
#: where the hazard follows the marker's value, and so may rise by as much;
#: from there on it falls, to the chance of never failing.
FROM = 1e3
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
_WHY = (
    "items like it differ so much in their hazard that many of those still "
    "running at {:g} times alpha fail later. Take it as approximate, and "
    "check the spread of the path's parameters and the marker's effect."
)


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


def _clocks(theta: dict, model: Model) -> list[dict]:
    """The parameters of each of the clocks a path is followed on: an
    accelerated model's failure modes each have one, whose ages used up do
    not add up as their hazards do; the modes' hazards are followed as one."""
    if model.layout.survival == "AFT":
        return cause_thetas(theta, model.layout)
    return [theta]


def _log_rate(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    params: npt.NDArray,
    t: npt.NDArray,
    v: npt.NDArray,
) -> npt.NDArray:
    """The log of the hazard (AFT: of the rate of ageing) per unit of log
    age, at the ages ``t exp(v)``: ``(N, K, A)``. ``theta``: one of
    :func:`_clocks`."""
    s = t[:, None] * np.exp(v)
    path, c = model.path, model.centre
    total = np.full(params.shape[:2] + v.shape, -np.inf)
    if model.layout.survival == "AFT":
        from . import _aft

        total = np.asarray(_aft._log_rate(theta, path, params, arrays, s, c))
    else:
        for th in cause_thetas(theta, model.layout):
            log_h = log_hazard(th, path, params, arrays, s, c)
            total = np.logaddexp(total, np.asarray(log_h))
    return _filled(total + np.log(s)[:, None, :])


def _outlives(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    params: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    out = np.zeros(params.shape[:2])
    for clock in _clocks(theta, model):
        out = out + _outlives_one(clock, model, arrays, params, t)
    return out


def _outlives_one(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    params: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """:func:`log_outlives` by one of :func:`_clocks`."""
    aft = model.layout.survival == "AFT"
    far = _log_rate(theta, model, arrays, params, t, FURTHER)
    # falling still at the last ages, or gone: the integral has a limit
    settles = (far[..., -1] < far[..., -2]) | np.isneginf(far[..., -1])
    # (AFT: the age still to be used up has no such cap)
    ends = ~settles if aft else ~settles | (far.max(axis=-1) > ENDS)
    left = np.where(ends, np.inf, 0.0)
    slow = ~ends & (far.max(axis=-1) > NOTHING)
    for i in np.flatnonzero(slow.any(axis=1)):
        which = np.flatnonzero(slow[i])
        one = np.array([i])
        for some in np.array_split(which, 1 + len(which) // 40):
            left[i, some] = _still(
                theta, model, arrays.take(one), params[one][:, some], t[one]
            )
    return -_more(theta, model, arrays, params, t, left)


def _more(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    params: npt.NDArray,
    t: npt.NDArray,
    left: npt.NDArray,
) -> npt.NDArray:
    """The cumulative hazard from ``t`` of paths with ``left`` still to
    come: itself, or for AFT that of the baseline over so much more age."""
    if model.layout.survival != "AFT":
        return left
    from . import _aft

    log_a = _aft.log_age(theta, model.path, params, arrays, t, model.centre)
    more = np.exp(
        _aft._log_H0_between(
            np.asarray(log_a), np.log(left), theta, np.ones(len(t), bool)
        )
    )
    return np.where(left > 0, more, 0.0)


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


def _still(
    theta: dict,
    model: Model,
    item: JointArrays,
    params: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """The integral over log age of the hazard of some paths of one item,
    ``(1, K, P)``, from the late age ``t`` on: piece by piece, and past the
    last as the power of age it then follows."""
    edges = np.arange(0.0, FURTHER[-1], PIECE)
    v = (edges[:, None] + PIECE * (_X + 1.0) / 2.0).ravel()
    values = np.exp(_log_rate(theta, model, item, params, t, v)[0])
    weight = np.tile(_W * PIECE / 2.0, len(edges))
    last = _log_rate(theta, model, item, params, t, FURTHER[-2:])[0]
    slope = (last[:, 1] - last[:, 0]) / (FURTHER[-1] - FURTHER[-2])
    rest = np.where(np.isneginf(last[:, 1]), 0.0, -np.exp(last[:, 1]) / slope)
    return values @ weight + rest


@dataclasses.dataclass
class Running:
    """The paths an item may still be running on at the age ``start``: the
    points ``b`` ``(1, K, q)`` and the logs of their shares; the log of its
    survival to ``start``; and that of the share that never fails."""

    theta: dict
    model: Model
    item: JointArrays
    start: float
    b: npt.NDArray
    log_p: npt.NDArray
    log_sf: float
    log_ever: float
    #: What says that the integrals these were taken from may be out.
    said: list[Callable[[], None]]

    def log_sf_hf(self, x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The logs of the survival to the ages ``x``, finite and from
        ``start`` on, and of the hazard there. A few ages at a time, each
        lot from where the last left the paths."""
        order = np.argsort(x)
        v = np.log(np.asarray(x, dtype=float)[order] / self.start)
        params = np.asarray(
            _path_params(self.theta, self.model.layout, self.item.Z, self.b)
        )
        t = np.array([self.start])
        ahead = np.append(FURTHER[FURTHER < v[-1]], v[-1])
        out = np.empty((2, len(v)))
        clocks = _clocks(self.theta, self.model)
        with np.errstate(all="ignore"):
            slow = [self._slow(clock, params, t, ahead) for clock in clocks]
            left = [np.zeros(len(self.log_p)) for _ in clocks]
            size = max(1, 10 * PART // len(self.log_p))
            before = 0.0
            for lo in range(0, len(v), size):
                ends = v[lo : lo + size]
                each = [
                    self._to(ends, before, *one, params, t)
                    for one in zip(clocks, left, slow)
                ]
                left = [so_far for so_far, _, _ in each]
                H = sum(more for _, more, _ in each)
                log_h = np.logaddexp.reduce([own for _, _, own in each])
                still = self.log_p[:, None] - H
                log_ever = logsumexp(still, axis=0)
                out[0, lo : lo + size] = self.log_sf + log_ever
                out[1, lo : lo + size] = (
                    logsumexp(still + log_h, axis=0) - log_ever
                )
                before = ends[-1]
        back = np.empty_like(out)
        back[:, order] = out
        return back[0], back[1]

    def _slow(
        self,
        theta: dict,
        params: npt.NDArray,
        t: npt.NDArray,
        ahead: npt.NDArray,
    ) -> npt.NDArray:
        """Which paths' rate by the clock ``theta`` is not nothing at the
        ages ``ahead``."""

        def most(some: npt.NDArray) -> npt.NDArray:
            rate = _log_rate(theta, self.model, self.item, some, t, ahead)
            return rate[0].max(axis=-1)

        return self._over_paths(most, params, len(ahead)) > NOTHING

    def _over_paths(
        self, f: Callable[[Any], Any], params: npt.NDArray, each: int
    ) -> npt.NDArray:
        """``f`` of some of the paths ``params`` at a time, ``each`` ages of
        each, put together."""
        size = max(1, PART // each)
        return np.concatenate(
            [
                f(params[:, lo : lo + size])
                for lo in range(0, params.shape[1], size)
            ]
        )

    def _to(
        self,
        ends: npt.NDArray,
        before: float,
        theta: dict,
        left: npt.NDArray,
        slow: npt.NDArray,
        params: npt.NDArray,
        t: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """By the clock ``theta`` (:func:`_clocks`), the hazard (AFT: the
        ageing) of each path from ``start`` to the last of ``ends``, logs of
        age past ``start``, with ``left`` of it to ``before``; and at each
        the cumulative hazard since ``start`` and the log of the hazard."""
        model, item = self.model, self.item
        inside = np.arange(
            np.floor(before / PIECE) + 1.0, np.ceil(ends[-1] / PIECE)
        )
        edges = np.unique(np.concatenate([[before], inside * PIECE, ends]))
        width = np.diff(edges)
        nodes = (edges[:-1, None] + width[:, None] * (_X + 1.0) / 2.0).ravel()
        so_far = np.zeros((len(left), len(edges)))
        if slow.any() and len(width):

            def pieces(some: npt.NDArray) -> npt.NDArray:
                rate = _log_rate(theta, model, item, some, t, nodes)[0]
                each = np.exp(rate).reshape(some.shape[1], len(width), -1)
                return each @ _W * width / 2.0

            found = self._over_paths(pieces, params[:, slow], len(nodes))
            so_far[slow, 1:] = np.cumsum(found, axis=1)
        so_far = left[:, None] + so_far
        at = so_far[:, np.searchsorted(edges, ends)]
        rate = self._over_paths(
            lambda some: _log_rate(theta, model, item, some, t, ends)[0],
            params,
            len(ends),
        )
        log_h = rate - ends - np.log(self.start)
        H = at
        if model.layout.survival == "AFT":
            from . import _aft

            H = np.stack(
                [
                    _more(theta, model, item, params, t, each[None])[0]
                    for each in at.T
                ],
                axis=1,
            )
            used = _aft.log_age(
                theta, model.path, params, item, t, model.centre
            )
            log_a = np.logaddexp(np.asarray(used)[0][:, None], np.log(at))
            log_h = np.asarray(_aft._log_h0(log_a, theta)) + log_h
        return so_far[:, -1], H, log_h


@dataclasses.dataclass
class Forever:
    """An item running at ``age`` in the end: ``log_sf``, the log of the
    chance that it never fails, ``-inf`` where it fails in the end;
    ``late``, an age by which nearly every item that fails has; and the
    paths it may be running on at the late age that is taken from (``None``
    where it fails in the end). ``rough``: many of those still running then
    fail later, and the chance may be more than 0.1% out. ``gone``: an age by
    which its survival is below the least double (``inf`` where none is).
    ``said``: what says that the integrals the chance was taken from may be
    out."""

    age: float
    scale: float
    late: float
    log_sf: float
    running: Running | None = None
    rough: bool = False
    gone: float = np.inf
    said: list[Callable[[], None]] = dataclasses.field(default_factory=list)

    def never(self) -> float:
        """``log_sf``, saying so where it may be more than 0.1% out."""
        if self.rough:
            warnings.warn(
                "The chance that this item never fails, "
                f"{np.exp(self.log_sf):.3g}, may be more than 0.1% out: "
                f"{_WHY.format(LATE[-1])}",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        if self.log_sf > np.log(SEEN):
            for what in self.said:
                what()
        return self.log_sf

    def covers(self, x: npt.NDArray) -> npt.NDArray:
        """Which of the ages ``x`` are finite and taken from ``running``."""
        x = np.asarray(x, dtype=float)
        if self.running is None:
            return np.zeros(x.shape, dtype=bool)
        first = max(self.age + FROM * self.scale, self.running.start)
        return np.isfinite(x) & (x > first)

    def log_sf_hf(self, x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The logs of the survival and of the hazard at ages ``x`` it
        :meth:`covers`, saying so where the survival may be more than 0.1%
        out."""
        running = self.running
        assert running is not None
        log_sf, log_hf = running.log_sf_hf(x)
        if np.min(log_sf) < running.log_sf + np.log(ENOUGH):
            warnings.warn(
                "The survival of this item past the age "
                f"{running.start:.4g} may be more than 0.1% out: "
                f"{_WHY.format(LATE[-1])}",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        for what in running.said:
            what()
        return log_sf, log_hf


def at_infinity(
    theta: dict,
    model: Model,
    items: Callable[[npt.NDArray], JointArrays],
    age: float,
    scale: float,
) -> Forever:
    """The item still running at ``age`` in the end (:class:`Forever`): from
    the first of the late ages :data:`LATE` past which hardly an item still
    running fails, or the last; its ``late`` is the one after that.
    ``items(times)``: the item's arrays, a row for each of the ages
    ``times``."""
    late, log_sf = age + LATE[-1] * scale, -np.inf
    running, gone = None, np.inf
    # (of the age it is taken from, not of each that is tried)
    said: list[Callable[[], None]] = []
    for multiple, after in zip(LATE, LATE[1:] + LATE[-1:]):
        try:
            further = _from(
                theta, model, items, np.array([age, age + multiple * scale])
            )
        except np.linalg.LinAlgError:
            # (Laplace's approximation, with no peak to be taken at there)
            running = None
            break
        if not further.log_sf > -GONE:
            # below the least double, whatever is left of it: 0, or the
            # chance found from an earlier age
            running, gone = None, further.start
            break
        running, said = further, further.said
        log_sf = running.log_sf + running.log_ever
        if np.isfinite(log_sf):
            late = age + after * scale
        if running.log_ever > np.log(SURE):
            break
    rough = running is not None and running.log_ever < np.log(ENOUGH)
    if rough and not log_sf > np.log(SEEN):
        running, rough = None, False
    return Forever(age, scale, late, log_sf, running, rough, gone, said)


def _from(
    theta: dict,
    model: Model,
    items: Callable[[npt.NDArray], JointArrays],
    times: npt.NDArray,
) -> Running:
    """The item running at the first of the two ages ``times`` as it may be
    at the second."""
    many = items(times)
    one = many.take(np.array([1]))
    zero = np.zeros(2)
    log_I = np.empty(2)
    said: list[Callable[[], None]] = []
    if model.layout.q <= 2:
        model = dataclasses.replace(model, closer=CLOSER)
    with np.errstate(all="ignore"):
        model, parts = placed(theta, model, many, times, warn=said.append)
        for rows, nodes in parts:
            here = nodes()
            some = many.take(rows)
            log_I[rows] = log_integrals(
                theta, model, some, here, times[rows], zero[rows], True
            )
            for k in np.flatnonzero(rows == 1):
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
                b, log_p = b[:, near], log_p[near] - logsumexp(log_p[near])
        ever = log_outlives(theta, model, one, b, times[1:])[0]
        log_ever = float(logsumexp(log_p + ever)) if len(log_p) else -np.inf
    log_sf = float(log_I[1] - log_I[0])
    start = float(times[1])
    return Running(theta, model, one, start, b, log_p, log_sf, log_ever, said)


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
