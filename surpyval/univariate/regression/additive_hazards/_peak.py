r"""Whether an additive hazards fit is the highest of those whose baseline is
no more concentrated than a stated amount, for the baselines of a location and
a spread.

The likelihood of these models has no highest point on most data: the baseline
can concentrate at the last failure (:mod:`._ridge`). The fit is a peak on the
way. This module covers failures at known times and units still running,
watched from 0, with a Gumbel, Normal or Logistic baseline, or one of those of
the log time (Weibull, LogNormal, LogLogistic). With ``y`` the time or its log,
``z = a + s y`` and ``s > 0`` one over the spread (a Weibull's shape), the
baseline has the cumulative hazard ``H(z)`` and the hazard ``u = s h(z) J``,
``h = H'`` and ``J`` one, or one over the time. The log-likelihood is

.. math::
    \sum_{failures} n_i \log(u_i + \beta'Z_i) - \sum_i n_i \{H(z_i) + x_i
    \beta'Z_i\}

1. *A ceiling at every* ``(a, s)``. ``log v <= m v - 1 - log m`` for any ``m >
   0``. Take the ``m_i`` of the failures so that ``sum n_i m_i Z_i = sum n_i
   x_i Z_i`` (the one over the hazards at the best ``beta`` at some ``(a, s)``
   are), and ``beta`` drops out. What is left is above the log-likelihood at
   every ``(a, s)`` and ``beta``, and touches its highest value there:

   .. math::
       \sum_{failures} n_i (m_i u_i(a, s) - 1 - \log m_i) - \sum_i n_i H(z_i)

2. *Over a box.* ``log u`` is ``log s + log h(z)`` and a constant. The hazards
   of the three laws have concave logs, so it is below its tangent and ``u``
   below the exponential of that. ``H`` is convex, as the hazards rise, so
   ``-H`` is below its tangent. Both are convex in ``(a, s)``, so over a box
   their sum is highest at a corner.
3. *Far down*, ``a <= A``: ``u`` rises with ``a`` and ``H >= 0``, so the
   ceiling with the ``u`` at ``A``, each at its largest over the box's
   ``s``, and no ``H``, holds for all of it.
4. *Far up*, ``a >= A``: the ceiling of 1, with the ``m`` found at ``A``, falls
   with ``a`` from there on. For a Gumbel it is a constant and ``e^{a - A}``
   times a number that has to be below 0. For the others its slope is at most
   ``sum n m J s sup h' - sum n h(z)``, with ``h' <= 1`` for a Normal and at
   most ``e^{-z}`` and a quarter for a Logistic, and the ``h(z)`` at their
   least, at ``A``.

So a strip ``s_1 <= s <= s_2``, with every ``a`` and ``beta``, is covered by
boxes. Strips are taken from the fit both ways: down to ``s = 0``, a baseline
that no longer tells times apart, and up until one is met with that is not
below the fit. That is where the likelihood without a limit begins to be the
higher.

*There is a peak.* The strips cover ``0 <= s <= B``, and the fit is higher than
everything at ``s = 0`` and at ``s = B`` (lines, covered in the same way). On
the strip between, far ``a`` and far ``beta`` are lower too. So the
log-likelihood has a highest point on it, which is not at its ends: a peak, no
more than the tolerance above the fit.

Not covered: units found failed by a time or between two, late entry and
windows (their parts are not concave in ``beta`` and bounded as above), the
Gamma, whose shape is no spread, and data in which a hazard of 0 at a unit
still running holds the fit: a group in which nobody failed, say, whose
coefficient only that limit stops. (The support is left out here: with fewer
limits the ceiling is no lower.)

For a Weibull or a Gompertz there can be a ceiling over every shape
(:mod:`._shape_ceiling`), and :func:`maximum_check` asks for that first.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils import box_proof
from surpyval.utils import enclosures as en
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import PASSED_CHECKS
from surpyval.utils.weights import as_weighted

from ..kinds import ADDITIVE_HAZARD
from ._exists import PAGE, SHAPES, searched
from ._shape_ceiling import (
    FALLING,
    RISING,
    WEIBULL,
    Rows,
    best_at,
    check_shapes,
    log_likelihood,
)
from ._shape_ceiling import rows_of as rows_from_0

_ROUNDING = 64.0 * float(np.finfo(float).eps)
_HALF_LOG_2PI = 0.5 * float(np.log(2.0 * np.pi))
#: The most boxes looked at in one strip before giving up, and the most numbers
#: in an array of them.
_MOST = 4000
_LARGEST = 400_000
#: How much wider the spread is taken at a time, and the most, in all, that a
#: baseline is taken to be more concentrated than the fit's.
_STRIDE = 1.15
#: The log of the least hazard: its square is still a number.
_LEAST = -320.0
_FARTHEST = 20.0


class Law(NamedTuple):
    """A baseline of a location and a spread."""

    #: ``log h``, its slope, ``H`` and ``h`` at ``z``.
    terms: Callable
    #: The most that ``h'`` is from ``z`` on; ``None`` for a Gumbel.
    bends: "Callable | None"
    #: From the parameters to the ``(a, s)`` of ``z = a + s y``.
    line: Callable
    #: Whether ``y`` is the log time.
    log: bool


def _gumbel(z: npt.NDArray) -> tuple:
    e = np.exp(np.minimum(z, 700.0))
    return z, np.ones_like(z), e, e


def _logistic(z: npt.NDArray) -> tuple:
    log_h, H = -np.logaddexp(0.0, -z), np.logaddexp(0.0, z)
    return log_h, np.exp(-H), H, np.exp(log_h)


def _normal(z: npt.NDArray) -> tuple:
    log_sf = log_ndtr(-z)
    log_h = -0.5 * z**2 - _HALF_LOG_2PI - log_sf
    h = np.exp(log_h)
    return log_h, np.maximum(h - z, 0.0), -log_sf, h


def _of_shape(p: npt.NDArray) -> tuple[float, float]:
    return -p[1] * np.log(p[0]), p[1]


def _of_spread(p: npt.NDArray) -> tuple[float, float]:
    return -p[0] / p[1], 1.0 / p[1]


def _logistic_bends(z: npt.NDArray) -> npt.NDArray:
    return np.minimum(0.25, np.exp(-np.maximum(z, 0.0)))


_LAWS = {
    "Weibull_": Law(_gumbel, None, _of_shape, True),
    "Gumbel_": Law(_gumbel, None, _of_spread, False),
    "LogLogistic_": Law(_logistic, _logistic_bends, _of_shape, True),
    "Logistic_": Law(_logistic, _logistic_bends, _of_spread, False),
    "LogNormal_": Law(_normal, np.ones_like, _of_spread, True),
    "Normal_": Law(_normal, np.ones_like, _of_spread, False),
}


class Dual(NamedTuple):
    """The ``m`` of the module's first step, a row to each of some hazards: no
    less than some that balance exactly, which have the constant."""

    m: npt.NDArray
    beta: npt.NDArray
    #: The highest value of what ``beta`` moves, nearly; the constant of the
    #: ceiling; and what its rounding, and that of the balance, can cost it.
    value: npt.NDArray
    constant: npt.NDArray
    cost: npt.NDArray


class Data:
    """The rows of the module's words."""

    def __init__(
        self,
        law: Law,
        x: npt.NDArray,
        failed: npt.NDArray,
        n: npt.NDArray,
        Z: npt.NDArray,
    ) -> None:
        self.law, self.n, self.failed = law, n, failed
        y = np.log(x) if law.log else x
        self.middle = float(n[failed] @ y[failed] / n[failed].sum())
        self.unit = float(np.max(np.abs(y - self.middle))) or 1.0
        self.y = (y - self.middle) / self.unit
        log_J = -np.log(x) if law.log else np.zeros(x.size)
        self.log_Js = log_J - np.log(self.unit)
        self.log_J = self.log_Js[failed]
        self.size, self.as_given = np.max(np.abs(Z), axis=0), Z
        Z = Z / self.size
        self.x, self.rows = x, Z
        self.Z, self.nf = Z[failed], n[failed]
        self.T = (n * x) @ Z
        #: Coefficients to start from, where some are known.
        self.hint: "npt.NDArray | None" = None
        self.T_size = (n * np.abs(x)) @ np.abs(Z)

    def place(self, params: npt.NDArray) -> npt.NDArray:
        """``(a, s)`` in the units of ``y`` here."""
        a, s = self.law.line(params)
        return np.array([a + s * self.middle, s * self.unit])

    def dual(self, u: npt.NDArray, start: "npt.NDArray | None" = None) -> Dual:
        """The best ``beta`` with the baseline hazards ``u`` at the failures (a
        row of them for each), and the multipliers there."""
        Z, n, T = self.Z, self.nf, self.T
        M, p = len(u), Z.shape[1]
        beta = np.zeros((M, p))
        products = (Z[:, :, None] * Z[:, None, :]).reshape(len(n), -1)
        value = np.log(u) @ n
        # The best start: no coefficients, the fit's, or a box's around this
        for other in (self.hint, start):
            if other is None:
                continue
            there = np.broadcast_to(other, beta.shape)
            h = u + there @ Z.T
            new = np.log(np.where(h > 0, h, np.nan)) @ n - there @ T
            better = new > value
            beta[better], value[better] = there[better], new[better]
        h = u + beta @ Z.T
        step = np.zeros_like(beta)
        for _ in range(80):
            grad = (n / h) @ Z - T
            curve = ((n / h**2) @ products).reshape(M, p, p)
            size = np.sqrt(np.einsum("mjj->mj", curve))
            curve = curve / size[:, :, None] / size[:, None, :]
            curve = np.where(np.isfinite(curve), curve, 0.0)
            curve = curve + 1e-13 * np.eye(p)
            step = np.linalg.solve(curve, (grad / size)[:, :, None])[:, :, 0]
            gain = np.einsum("mj,mj->m", step, grad / size)
            step = step / size
            move = gain > 1e-18 * (1.0 + np.abs(value))
            if not move.any():
                break
            # (as far as nine tenths of the way to a hazard of 0)
            rise = step @ Z.T
            rate = 0.9 / np.maximum(np.max(-rise / h, axis=1), 0.9)
            for _ in range(40):
                rows = np.flatnonzero(move)
                if not rows.size:
                    break
                there = beta[rows] + rate[rows, None] * step[rows]
                new_h = u[rows] + there @ Z.T
                new = np.where(
                    np.all(new_h > 0, axis=1),
                    np.log(np.maximum(new_h, 1e-300)) @ n - there @ T,
                    -np.inf,
                )
                old = value[rows]
                good = new >= old + 1e-4 * rate[rows] * gain[rows]
                good |= (gain[rows] < 1e-9 * (1.0 + np.abs(old))) & (
                    new >= old - 1e-12 * (1.0 + np.abs(old))
                )
                done = rows[good]
                beta[done], value[done] = there[good], new[good]
                h[done] = new_h[good]
                move[done] = False
                rate[rows[~good]] *= 0.3
        # The multipliers along their tangents, to where they balance
        m = 1.0 / h - (step @ Z.T) / h**2
        left = np.abs((n * m) @ Z - T)
        left += _ROUNDING * ((n * np.abs(m)) @ np.abs(Z) + self.T_size)
        # What is left is taken up by a change of the m, found and counted
        # twice over
        v = n * np.maximum(m, 0.0) ** 2
        A = (v @ products).reshape(M, p, p)
        size = np.sqrt(np.einsum("mjj->mj", A))
        A = A / size[:, :, None] / size[:, None, :]
        A = np.where(np.isfinite(A), A, 0.0)
        sound = np.linalg.eigvalsh(A)[:, 0] > 1e-10
        A[~sound] = np.eye(p)
        push = np.einsum("mjk,mk->mj", np.abs(np.linalg.inv(A)), left / size)
        # (an inverse of a matrix of a condition below 1e11 is out by less)
        push = 1.001 * push
        change = v * ((push / size) @ np.abs(Z).T)
        sound &= np.all(m > 0, axis=1) & np.all(change < 0.01 * n * m, axis=1)
        with np.errstate(all="ignore"):
            logs = np.log(m)
            cost = 1.02 * np.sum(change / m, axis=1)
            constant = -(1.0 + logs) @ n
            cost += _ROUNDING * ((1.0 + np.abs(logs)) @ n)
        cost = np.where(sound, cost, np.inf)
        return Dual(m + change / n, beta, value, constant, cost)

    def at(self, middle: npt.NDArray) -> tuple:
        """The baseline at rows of ``(a, s)``: ``u`` and the slope of ``log
        h`` at the failures, and ``H`` and ``h`` at every unit."""
        z = middle[:, :1] + middle[:, 1:] * self.y
        log_h, bend, H, h = self.law.terms(z)
        some = self.failed
        with np.errstate(divide="ignore"):
            log_s = np.log(middle[:, 1:])
        # (raising a hazard next to 0 can only raise the ceiling)
        u = np.exp(np.maximum(log_h[:, some] + log_s + self.log_J, _LEAST))
        return u, bend[:, some], H, h

    def ranges(self) -> tuple:
        """``y``, ``log J`` and the covariates, a row a unit, and ``T``, as
        ranges that hold them: worked out from the times and covariates as
        given, with the rounding of each step."""
        x = en.constant(self.x)
        y = en.log(x) if self.law.log else x
        log_J = -en.log(x) if self.law.log else en.constant(0.0 * self.x)
        y = (y - self.middle) / self.unit
        log_J = log_J - en.log(en.constant(self.unit))
        Z = [
            en.constant(column) / size
            for column, size in zip(self.as_given.T, self.size)
        ]
        T = [(z * x * self.n).sum() for z in Z]
        return y, log_J, Z, T

    def supports(
        self, at: npt.NDArray, within: npt.NDArray, beta: npt.NDArray
    ) -> bool:
        """Whether every unit's hazard and cumulative hazard are above 0 for
        ``(a, log s)`` within ``within[:2]`` of ``at``, and coefficients within
        the rest of ``beta``."""
        a, s = at[0] - within[0], np.exp(at[1] - within[1])
        z = a + np.minimum(s * self.y, s * np.exp(2 * within[1]) * self.y)
        z = z - _ROUNDING * (1.0 + np.abs(z))
        log_h, _, H, _ = self.law.terms(z)
        added = self.rows @ beta - np.abs(self.rows) @ within[2:]
        added = added - _ROUNDING * (np.abs(self.rows) @ np.abs(beta))
        u = np.exp(log_h + np.log(s) + self.log_Js)
        few = 1.0 - _ROUNDING * (1.0 + np.abs(log_h))
        least = np.minimum(u * few + added, H * few + self.x * added)
        return bool(np.all(least > 0))

    def over(
        self,
        middle: npt.NDArray,
        half: npt.NDArray,
        start: "npt.NDArray | None" = None,
        onwards: bool = False,
    ) -> tuple[npt.NDArray, Dual, npt.NDArray]:
        """A ceiling over each box ``middle`` and ``half`` of ``(a, s)``, or
        (``onwards``) over every ``a`` from its middle on; what it was made
        with; and the highest log-likelihood at the middle, nearly."""
        with np.errstate(all="ignore"):
            u, bend, H, h = self.at(middle)
            found = self.dual(u, start)
            n, y, some = self.n, self.y, self.failed
            weight = self.nf * found.m * u
            spent, rate, slope = H @ n, h @ n, (h * y) @ n
            out = np.full(len(middle), -np.inf)
            for way in itertools.product((-1.0, 1.0), repeat=2):
                da, ds = (half * np.array(way)).T
                along = (ds / middle[:, 1])[:, None] + bend * (
                    da[:, None] + ds[:, None] * y[some]
                )
                top = np.sum(weight * np.exp(along), axis=1)
                size = top + spent + np.abs(da) * rate
                size += np.abs(ds) * ((h * np.abs(y)) @ n)
                top = top - spent - da * rate - ds * slope
                out = np.maximum(out, top + _ROUNDING * size)
            if onwards:
                out = np.where(
                    self._falls(middle, half, found.m, out), out, np.inf
                )
            out = out + found.constant + found.cost
            value = found.value - spent
        return np.where(np.isfinite(out), out, np.inf), found, value

    def _falls(
        self,
        middle: npt.NDArray,
        half: npt.NDArray,
        m: npt.NDArray,
        top: npt.NDArray,
    ) -> npt.NDArray:
        """Whether the ceiling falls with ``a`` from the middle on (the
        module's fourth step), ``top`` being it without its constant."""
        if self.law.bends is None:
            return top < 0
        least = middle[:, :1] + np.minimum(
            (middle[:, 1:] - half[:, 1:]) * self.y,
            (middle[:, 1:] + half[:, 1:]) * self.y,
        )
        most = (middle[:, 1] + half[:, 1])[:, None]
        up = m * np.exp(self.log_J) * most
        up = (up * self.law.bends(least[:, self.failed])) @ self.nf
        return up < (self.law.terms(least)[3] @ self.n) * (1.0 - 1e-9)

    def below(self, a: float, low: float, high: float) -> float:
        """A ceiling over every place from ``a`` down (the third step)."""
        with np.errstate(all="ignore"):
            z = a + np.maximum(low * self.y, high * self.y)[self.failed]
            log_h = self.law.terms(z)[0]
            log_u = log_h + np.log(high) + self.log_J
            u = np.exp(np.maximum(log_u, _LEAST))[None, :]
            found = self.dual(u)
            top = float((found.m * u)[0] @ self.nf)
            top += float(found.constant[0] + found.cost[0])
        return top if np.isfinite(top) else np.inf


def _strip(
    data: Data, floor: float, about: float, low: float, high: float
) -> bool:
    """Whether every fit with ``low <= s <= high`` is proven to be at most
    ``floor``; ``about`` is an ``a`` near the best."""
    middle, half = 0.5 * (low + high), 0.5 * (high - low) * (1 + 1e-12)
    ends = []
    for way in (-1.0, 1.0):
        step = 1.0
        while True:
            a = about + way * step
            if way < 0:
                most = data.below(a, low, high)
            else:
                box = np.array([[a, middle]]), np.array([[0.0, half]])
                most = float(data.over(*box, onwards=True)[0][0])
            if most <= floor:
                break
            step *= 1.6
            if step > 400.0 + 10.0 * high:
                return False
        ends.append(a)
    centre = np.array([0.5 * (ends[0] + ends[1]), middle])
    width = np.array([0.5 * (ends[1] - ends[0]) * (1 + 1e-12), half])
    at_once = max(1, min(256, _LARGEST // data.n.size))
    todo: list = [(centre, width, None)]
    seen = 0
    while todo:
        now, todo = todo[-at_once:], todo[:-at_once]
        seen += len(now)
        if seen > _MOST:
            return False
        places, halves = (np.array(part) for part in list(zip(*now))[:2])
        known = [part[2] for part in now]
        start = None if known[0] is None else np.array(known)
        top, found, value = data.over(places, halves, start)
        if np.nanmax(value) > floor:
            return False
        for j in np.flatnonzero(~(top <= floor)):
            # (in ``z``, across the ages; and as a share of ``s``)
            size = halves[j] * [1.0, 1.0 + 1.0 / places[j, 1]]
            i = int(np.argmax(size))
            if not halves[j, i] > 1e-10:
                return False
            less = halves[j].copy()
            less[i] *= 0.5 * (1.0 + 1e-12)
            for way in (-0.5, 0.5):
                place = places[j].copy()
                place[i] += way * halves[j, i]
                todo.append((place, less, found.beta[j]))
    return True


class Peak(NamedTuple):
    """What is proven of a fit."""

    #: Whether there is a peak in the range below, no more than ``gap`` above
    #: the fit; ``None`` where that is not known.
    exists: "bool | None"
    #: The most that the log-likelihood can be above the fit's, at any
    #: location and coefficients, with a baseline no more concentrated than
    #: ``up_to``; ``None`` where that is not proven of any range that holds
    #: the fit.
    gap: "float | None"
    #: The shape (a Weibull's or LogLogistic's) or the scale up to which that
    #: is so, from a flat baseline: at least the ``shape``, at most the
    #: ``scale``.
    up_to: "float | None"
    #: What is missing, in words.
    reason: str = ""


def look(data: Data, level: float, place: npt.NDArray) -> Peak:
    """:class:`Peak` of a fit of the log-likelihood ``level`` at ``place``
    (``up_to`` is an ``s``)."""
    a, s = float(place[0]), float(place[1])
    floor = level + PROVEN_WITHIN

    def shifted(at: float) -> float:
        # (the best ``a`` at another ``s`` keeps the last times where they are)
        return a + (s - at) * float(np.max(data.y))

    low, high = s / _STRIDE**0.5, s * _STRIDE**0.5
    if not _strip(data, floor, a, low, high):
        return Peak(None, None, None, _NOT_HERE)
    while low > 0:
        # (the last strip is all that is left down to 0)
        after = low / _STRIDE if low > 0.05 * s else 0.0
        if not _strip(data, floor, a, after, low):
            return Peak(None, None, None, _FLAT)
        low = after
    known, stride = high, _STRIDE
    while known < _FARTHEST * s and stride > 1.005:
        after = known * stride
        if _strip(data, floor, shifted(known), known, after):
            known = after
        else:
            stride = stride**0.5
    under = level - 1e-9 * max(1.0, abs(level))
    ends = (0.0, 1e-9 * s), (known, known)
    peak = all(
        _strip(data, under, shifted(end[1]), *end) for end in reversed(ends)
    )
    return Peak(True if peak else None, PROVEN_WITHIN, known)


_NOT_HERE = "a higher fit with nearly the same baseline could not be ruled out"
_FLAT = "a higher fit with a flatter baseline could not be ruled out"
_GIVEN = "a parameter is held at a value, or the covariates are centred"
_HELD = "a unit's hazard of 0 holds the fit, and is not looked at here"
_OTHER = (
    "for this baseline, or rows such as these (found failed, entered late, or "
    "seen through windows), no ceiling is known"
)


def data_of(fitter: Any, data: Any, free: "list[int]") -> "Data | None":
    """The rows of a fit, where it is one of those covered. ``free`` are the
    parameters that were searched."""
    law = _LAWS.get(family_of(fitter.dist))
    k = int(fitter.k_dist)
    if law is None or not set(range(k)) <= set(free) or len(free) == k:
        return None
    n = np.asarray(data._likelihood_counts(), dtype=float)
    kept = n > 0
    c = np.asarray(data.c)[kept]
    t = np.asarray(data.t, dtype=float)[kept]
    if (
        not np.all(np.isin(c, (0, 1)))
        or not np.any(c == 0)
        or np.any(np.isfinite(t) & (t != fitter.dist.support[0]))
    ):
        return None
    x = np.asarray(data.x, dtype=float)
    x = (x[:, 0] if x.ndim == 2 else x)[kept]
    if not np.all(x > 0):
        return None
    Z = np.asarray(data.Z, dtype=float)[kept][:, [j - k for j in free[k:]]]
    if not np.all(np.max(np.abs(Z), axis=0) > 0):
        return None
    return Data(law, x, c == 0, n[kept], Z)


def check_model(model: Any) -> Peak:
    """What is proven of a fitted additive hazards ``model``: more than at its
    fit, for which this can take many times as long."""
    if model.maximum not in (*PASSED_CHECKS, "local maximum"):
        return Peak(None, None, None, "the search did not end at a peak")
    if model.held_at is not None:
        return Peak(None, None, None, _HELD)
    params = np.asarray(model.params, dtype=float)
    fitted = searched(model)
    if fitted is None or fitted[1]:
        return Peak(None, None, None, _GIVEN)
    free = fitted[0]
    data = data_of(model.model, model.data, free)
    if data is None:
        return Peak(None, None, None, _OTHER)
    k = int(model.model.k_dist)
    data.hint = params[[j for j in free if j >= k]] * data.size
    # (the model's numbers have the weights as given, and the data's a mean
    # of 1: ``utils.weights.as_weighted``)
    n, w = model.data.n, model.data.w
    level = -float(model._neg_ll) / as_weighted(1.0, n, w)
    found = look(data, level, data.place(params[:k]))
    found = found._replace(gap=as_weighted(found.gap, n, w))
    if found.up_to is None:
        return found
    s = found.up_to / data.unit
    shape = data.law.line is _of_shape
    return found._replace(up_to=s if shape else 1.0 / s)


def _softplus_pair(z: Any) -> tuple:
    return -en.softplus(-z), en.softplus(z)


def _normal_pair(z: Any) -> tuple:
    H = -en.log_ndtr(-z)
    return z.square() * -0.5 - _HALF_LOG_2PI + H, H


#: ``log h`` and ``H`` as :mod:`~surpyval.utils.enclosures` has them.
_ENCLOSED = {
    _gumbel: lambda z: (z, en.exp(z)),
    _logistic: _softplus_pair,
    _normal: _normal_pair,
}


def distance_of(model: Any) -> "float | None":
    """How far a peak can be from the fit at most, in standard errors
    (``utils.box_proof.local_maximum``); ``None`` where none is proven.

    Of its list for the author of a proof: ``terms`` is the log-likelihood in
    the unit's own numbers but for a constant, with ``(a, log s)`` and the
    coefficients times each covariate's size for parameters, one to one with
    the model's; what is made of the data is made with ranges
    (:meth:`Data.ranges`); no parameter has an end; and it is a local proof,
    so that nothing is asked outside."""
    fitted = searched(model)
    if model.held_at is not None or fitted is None or fitted[1]:
        return None
    free, params = fitted[0], np.asarray(model.params, dtype=float)
    data = data_of(model.model, model.data, free)
    if data is None:
        return None
    k = int(model.model.k_dist)
    a, s = data.place(params[:k])
    beta = params[[j for j in free if j >= k]] * data.size
    law, failed = _ENCLOSED[data.law.terms], np.flatnonzero(data.failed)
    y, log_J, Z, T = data.ranges()

    def terms(p: Any) -> Any:
        # (a, log s, and the coefficients)
        s = en.exp(p[1])
        _, H = law(p[0] + s * y)
        log_h, _ = law(p[0] + s * y[failed])
        hazard = en.exp(log_h + p[1] + log_J[failed])
        out = [-(H * data.n)]
        for j in range(beta.size):
            hazard = hazard + p[2 + j] * Z[j][failed]
            out.append(p[2 + j] * -T[j])
        return [en.log(hazard) * data.nf, *out]

    with np.errstate(all="ignore"):
        at = np.r_[a, np.log(s), beta]
        found = box_proof.local_maximum(terms, at)
        if found is None or found.within is None:
            return None
        if not data.supports(at[:2], np.asarray(found.within), beta):
            # (the ball is not all inside the model's support)
            return None
    return float(found.radius)


def _over_every_shape(model: Any) -> "MaximumCheck | None":
    """What the ceiling over every shape of a Weibull or a Gompertz says of
    a fit: that it is the best, or a better one; ``None`` where neither."""
    rows = rows_from_0(model)
    fitted = searched(model)
    if isinstance(rows, str) or fitted is None or fitted[1]:
        return None
    found = check_shapes(model)
    if found.gap is not None:
        why = "no shape, scale and coefficients are above a ceiling"
        weibull = rows.law is WEIBULL
        if rows.e is not None:
            # (where every unit entered late, a Weibull's likelihood can have
            # its upper limit at a shape of 0, less than the gap above it)
            last = weibull and bool(np.all(rows.e > 0))
            return replace(
                MaximumCheck.proven(found.gap, why, None if last else True),
                theorem=f"{SHAPES}: "
                + ("Theorem 17" if last else "Theorems 15 and 17"),
            )
        answer = MaximumCheck.proven(found.gap, why)
        named = "Theorems 5 and 6" if weibull else "Theorem 10"
        return replace(answer, theorem=f"{SHAPES}: {named}")
    if found.reason != "higher" or found.shape is None:
        return None
    return _better(model, rows, found.shape)


def _better(model: Any, rows: Rows, s: float) -> "MaximumCheck | None":
    """The best at the shape ``s`` (a Gompertz's: the growth of its hazard),
    where it is above the fit."""
    last, weibull = float(np.max(rows.x)), rows.law is WEIBULL
    if not weibull:
        rows = rows._replace(law=RISING if s >= 0 else FALLING)
    at = s if weibull else abs(s) * last
    best = best_at(rows, at)
    if best is None:
        return None
    # (the parameters, and the baseline's cumulative hazard at ``last`` by
    # them; that of a falling hazard with late entry is times ``lag``, as it
    # is counted from the first entry)
    lag = 1.0
    if weibull:
        with np.errstate(all="ignore"):
            scale = float(last * np.exp(-np.log(best[0]) / np.float64(s)))
        if not 0 < scale < np.inf:
            # (a shape too near 0 for its scale to be a number)
            return None
        first, t = [scale, s], float((last / scale) ** s)
    else:
        per = last if s == 0 else float(np.expm1(s * last)) / s
        if s < 0 and rows.e is not None:
            lag = float(np.exp(s * np.min(rows.e)))
        rate = float(best[0]) / per / lag
        first, t = [s, rate], rate * per
    beta = best[1:]
    there = log_likelihood(rows, at, t * lag, beta).lo
    unit = as_weighted(1.0, model.data.n, model.data.w)
    own = -float(model._neg_ll)
    by = float(there) * unit - own - 1e-9 * max(abs(own), 1.0)
    if not by > 0:
        return None
    return MaximumCheck.beaten(
        np.r_[first, beta], by, "the likelihood is higher at another shape"
    )


def maximum_check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of an additive hazards ``model``."""
    if getattr(model, "kind", None) != ADDITIVE_HAZARD:
        return MaximumCheck.not_known("")
    everywhere = _over_every_shape(model)
    if everywhere is not None:
        return everywhere
    distance = distance_of(model)
    found = check_model(model)
    if distance is None:
        why = found.reason or "no peak could be proven beside the fit"
        return MaximumCheck.not_known(why)
    if found.up_to is None:
        answer = MaximumCheck.peak(
            distance, f"there is a peak beside the fit; {found.reason}"
        )
        return replace(answer, theorem=f"{PAGE}: Theorem A10")
    named = "scale of at least"
    if _LAWS[family_of(model.model.dist)].line is _of_shape:
        named = "shape of at most"
    answer = MaximumCheck.peak(
        distance,
        f"no fit in that range is more than {found.gap:.3g} higher",
        region=f"with a baseline {named} {found.up_to:.4g}",
    )
    return replace(answer, theorem=f"{PAGE}: Theorems A6, A7, A8 and A10")
