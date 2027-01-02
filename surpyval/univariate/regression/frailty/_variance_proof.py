r"""Proof that a shared gamma frailty fit is the maximum: a ceiling on the
log-likelihood over every variance and every value of the other parameters.

**The likelihood.** Let a row ``m`` of group ``g`` have the cumulative hazard
:math:`e^{y_m'\phi}` given a frailty of 1, linear in the parameters
:math:`\phi` on the log scale: for a Weibull baseline :math:`\phi = (a, b,
\beta)`, :math:`y = (1, \ln x, Z)`, with the shape ``b`` and :math:`a = -b \ln
\alpha`; for an Exponential the same with ``b = 1``. With several causes a
unit has one such row for each cause. With :math:`D_g` the failures of a
group, :math:`\nu = 1 / \theta`, and :math:`a' = a - \ln \nu` for ``a``
(for each cause), the log-likelihood is, up to a constant,

.. math::
    \ell(\phi, \nu) = \underbrace{\sum_g \ln \frac{\Gamma(D_g +
    \nu)}{\Gamma(\nu)}}_{C(\nu)} + \underbrace{\sum_{\text{failures}} (\ln b
    + y'\phi) - \sum_g (D_g + \nu) \ln\Big(1 + \sum_{m \in g}
    e^{y_m'\phi}\Big)}_{J(\phi, \nu)}.

**One peak at each variance.** The log of a sum of exponentials is convex,
so ``J`` is concave in :math:`\phi`. A slope and a second derivative at one
point then bound it everywhere (:func:`_shortfall`).

**One number is left.** ``J`` is linear in :math:`\nu`, so :math:`P(\nu) =
\max_\phi J(\phi, \nu)` is a maximum of linear functions: it is *convex*, and
lies below its chords. ``C`` is concave (:math:`\psi'` falls), and lies below
its tangents. So between two solved values of :math:`\nu` no parameters have a
higher log-likelihood than the highest point of a chord plus a tangent
(:func:`cell_tops`). The interval is halved where that is not low enough.

**A variance without end** (:math:`\nu \to 0`) is the interval from 0, where
:math:`P(0)` is the maximum over :math:`\phi` of :math:`J(\phi, 0)`, which is
approached as :math:`a' \to \infty`: each group is then compared within
itself, and the 1 in the logarithm is gone. If that is finite then ``C``
takes the log-likelihood to minus infinity, as :math:`\ln \nu` for each group
with a failure, and the best variance is finite. It is not finite where the
failures of every group come at the group's last age (or a covariate puts
them there): nothing is proven then.

**A variance next to 0** (:math:`0 \le \theta \le \theta_1`). At fixed
:math:`\phi` (now with ``a`` itself), and :math:`H_g = \sum_m e^{y_m'\phi}`,
the slope of the log-likelihood in :math:`\theta` is at most

.. math::
    F(\phi) = \sum_g \Big[\tfrac12 D_g (D_g - 1)
    - \frac{D_g H_g}{1 + \theta_1 H_g} + \tfrac12 H_g^2\Big]

everywhere in it. The parameters that can be as good as the fit are in a ball
around the best ones without a frailty, and ``F`` is bounded in that ball, so
the log-likelihood is at most that without a frailty plus
:math:`\theta_1 \max(F, 0)` (:func:`_near_zero`). A smaller bound gives a
smaller ball, and so on. Where ``F`` ends below 0, *no frailty is better than
any variance up to* :math:`\theta_1`, and where the intervals beyond are below
it too, than any variance.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import digamma, gammaln

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding
from surpyval.utils.no_maximum import NoFiniteMaximumError

_EPS = float(np.finfo(float).eps)
#: Rounding allowed for in a sum, in last places of the sum of its terms'
#: sizes.
_ROUNDING = 64.0 * _EPS
#: The most Newton steps of a solve, the most rounds of halving, and the most
#: intervals: past them nothing is proven.
_NEWTON = 60
_ROUNDS = 40
_MOST_CELLS = 2000


class Atoms:
    """The rows of a fit, each a cumulative hazard that is the exponential of
    something linear in the parameters."""

    def __init__(
        self,
        Y: npt.NDArray,
        offset: npt.NDArray,
        group: npt.NDArray,
        D: npt.NDArray,
        linear: npt.NDArray,
        shapes: "dict[int, float]",
        levels: npt.NDArray,
        flat: npt.NDArray,
        own: float = 0.0,
    ) -> None:
        """``Y`` the rows, ``offset`` the log of each one's known factor,
        ``group`` its group, ``D`` each group's failures, ``linear`` the
        failures' sum of ``y``, ``shapes`` the columns whose log each of so
        many failures adds, ``levels`` the columns of 1s (``a``, one for
        each cause), ``flat`` those that are held at 0 for a variance without
        end, as they then change nothing, and ``own`` the failures' sum of
        ``offset``."""
        order = np.argsort(group, kind="stable")
        self.Y, self.offset = Y[order], offset[order]
        self.group = group[order]
        self.G, self.d = D.size, Y.shape[1]
        self.starts = np.searchsorted(self.group, np.arange(self.G))
        self.D = D.astype(float)
        self.linear = linear
        self.shape_at = np.array(sorted(shapes), dtype=int)
        self.shape_n = np.array([shapes[j] for j in sorted(shapes)])
        self.levels, self.flat, self.own = levels, flat, own
        self.events = float(np.abs(linear[levels]).sum())
        # What rounding can take from a sum over the rows, as a share of
        # the sum of its terms' sizes
        self.rounding = (64.0 + len(Y)) * _EPS
        self.pairs = self.Y[:, :, None] * self.Y[:, None, :]
        self.pairs = self.pairs.reshape(len(self.Y), -1)

    def solve(
        self,
        start: npt.NDArray,
        weight: npt.NDArray,
        one: float = 1.0,
        scale: "npt.NDArray | None" = None,
        free: "npt.NDArray | None" = None,
        fit: "npt.NDArray | float" = np.nan,
    ) -> "Solved":
        r"""The maxima over :math:`\phi`, one for each row of ``weight``, of
        ``sum_failures (ln b + y'phi) - sum_g weight_g ln(one + sum_m
        exp(y_m'phi))``; with ``scale``, a number for each problem, of ``...
        - sum_g sum_m exp(y_m'phi)`` where it is 0. ``free`` are the columns
        that are moved, the others staying at 0. A maximum well below
        ``fit`` is not worked out to the last digit."""
        free = np.arange(self.d) if free is None else free
        phi = np.array(start, dtype=float)
        exponential = scale is not None
        state = list(self._terms(phi, weight, one, exponential))
        weight = np.broadcast_to(weight, (len(phi), self.G))
        fit = np.broadcast_to(np.asarray(fit, dtype=float), (len(phi),))
        left = np.arange(len(phi))
        for _ in range(_NEWTON):
            value, slope, info, size, _ = (a[left] for a in state)
            pick = np.ix_(np.arange(left.size), free, free)
            step = _solve(info[pick], slope[:, free])
            with np.errstate(invalid="ignore"):
                square = np.sum(step * slope[:, free], axis=1)
                near = 1e-3 * np.clip(np.nan_to_num(fit[left] - value), 0, 0.1)
                todo = np.isfinite(square) & (square > near + 1e-16)
            if not todo.any():
                break
            left, value, size = left[todo], value[todo], size[todo]
            full = np.zeros((left.size, self.d))
            full[:, free] = step[todo]
            # A step that keeps every shape above 0, and is not so long that
            # the second derivative says nothing about its end
            far = np.max(np.abs(full @ self.Y.T), axis=1)
            t = 1.0 / np.maximum(1.0, far / 4.0)
            if self.shape_at.size:
                at = phi[left][:, self.shape_at]
                ratio = np.max(-full[:, self.shape_at] / at, axis=1)
                t = np.minimum(t, 0.5 / np.maximum(ratio, 0.5))
            for _ in range(40):
                trial = phi[left] + t[:, None] * full
                new = self._terms(trial, weight[left], one, exponential)
                worse = ~(new[0] >= value - self.rounding * size)
                if not worse.any():
                    break
                t = np.where(worse, 0.5 * t, t)
            better = ~worse
            left = left[better]
            if not left.size:
                break
            phi[left] = trial[better]
            for old, found in zip(state, new):
                old[left] = found[better]
        value, slope, info, size, pull = state
        return self._certified(phi, value, slope, info, size, pull, free)

    def _terms(
        self,
        phi: npt.NDArray,
        weight: npt.NDArray,
        one: float,
        exponential: bool,
    ) -> "tuple[npt.NDArray, ...]":
        """The values, slopes, minus second derivatives and the sizes of the
        terms of the functions of :meth:`solve`, at a row of ``phi``
        each."""
        with np.errstate(all="ignore"):
            u = phi @ self.Y.T + self.offset
            if exponential:
                p = np.exp(u)
                per_row = p
                logs = np.add.reduceat(p, self.starts, axis=1)
                spread = None
            else:
                top = np.maximum.reduceat(u, self.starts, axis=1)
                if one:
                    top = np.maximum(top, 0.0)
                e = np.exp(u - top[:, self.group])
                S = np.add.reduceat(e, self.starts, axis=1)
                S = S + one * np.exp(-top)
                logs = top + np.log(S)
                p = e / S[:, self.group]
                per_row = p * weight[:, self.group]
                m = np.add.reduceat(
                    p[:, :, None] * self.Y, self.starts, axis=1
                )
                spread = np.einsum("kg,kgi,kgj->kij", weight, m, m)
            b = phi[:, self.shape_at]
            event = phi @ self.linear + np.log(b) @ self.shape_n
            pay = logs if exponential else weight * logs
            value = event - pay.sum(axis=1)
            slope = self.linear - per_row @ self.Y
            slope[:, self.shape_at] += self.shape_n / b
            info = (per_row @ self.pairs).reshape(-1, self.d, self.d)
            if spread is not None:
                info = info - spread
            info[:, self.shape_at, self.shape_at] += self.shape_n / b**2
            size = (
                np.abs(phi) @ np.abs(self.linear)
                + np.abs(np.log(b)) @ self.shape_n
                + np.abs(pay).sum(axis=1)
                + 1.0
            )
            value = np.where(np.all(b > 0, axis=1), value, -np.inf)
            pull = per_row.sum(axis=1) + self.events
        return value, slope, info, size, pull

    def _certified(
        self,
        phi: npt.NDArray,
        value: npt.NDArray,
        slope: npt.NDArray,
        info: npt.NDArray,
        size: npt.NDArray,
        pull: npt.NDArray,
        free: npt.NDArray,
    ) -> "Solved":
        S = _inverse_roots(info[np.ix_(np.arange(len(phi)), free, free)])
        with np.errstate(all="ignore"):
            length = np.linalg.norm(
                np.einsum("kij,ki->kj", S, slope[:, free]), axis=1
            )
            reach = np.sqrt(
                np.max(
                    np.sum((self.Y[:, free] @ S) ** 2, axis=2),
                    axis=1,
                    initial=0.0,
                )
            )
            # Along a direction of length 1 the logs run over a range of at
            # most twice the reach (the 1's stays at 0), and ln b curves
            # as 1 / (1 + r t)^2 >= exp(-2 r t)
            for j, at in enumerate(free):
                if at in self.shape_at:
                    r = np.linalg.norm(S[:, j, :], axis=1) / phi[:, at]
                    reach = np.maximum(reach, r)
            R = 2.0 * reach
            # The slope is a sum of terms each at most the reach times its
            # weight, and so is the second derivative with its square
            lost = self.rounding * (pull + 2.0 * self.shape_n.sum() + 1.0)
            length = length + lost * reach
            # (which may be less than it was worked out by that share)
            share = lost * reach**2
            less = np.sqrt(np.maximum(1.0 - share, 0.5))
            length, R = length / less, R / less
            gap = _shortfall(length, R)
            known = np.isfinite(value) & (share < 0.01)
            top = np.where(known, value + gap + self.rounding * size, np.inf)
        top = np.where(np.isnan(top), np.inf, top)
        return Solved(phi, value, top, S, length, R)


class Solved(NamedTuple):
    """The maxima of :meth:`Atoms.solve`."""

    phi: npt.NDArray
    value: npt.NDArray
    #: No parameters give more than this; ``inf`` where that is not proven
    top: npt.NDArray
    #: One standard error in every direction, and the slope and the range
    #: of the logs in it
    S: npt.NDArray
    length: npt.NDArray
    R: npt.NDArray


def _solve(A: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """``A^-1 b`` for each of a stack; ``nan`` where that fails."""
    if not A.shape[1]:
        return np.zeros_like(b)
    try:
        return np.linalg.solve(A, b[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        out = np.full_like(b, np.nan)
        for k in range(len(A)):
            try:
                out[k] = np.linalg.solve(A[k], b[k])
            except np.linalg.LinAlgError:
                pass
        return out


def _inverse_roots(A: npt.NDArray) -> npt.NDArray:
    """``S`` with ``S S' = A^-1`` for each of a stack; ``nan`` where ``A``
    is not positive definite."""
    out = np.full_like(A, np.nan)
    if not A.shape[1]:
        return out
    try:
        return np.swapaxes(np.linalg.inv(np.linalg.cholesky(A)), 1, 2)
    except np.linalg.LinAlgError:
        for k in range(len(A)):
            try:
                out[k] = np.linalg.inv(np.linalg.cholesky(A[k])).T
            except np.linalg.LinAlgError:
                pass
        return out


def _shortfall(length: Any, R: Any) -> npt.NDArray:
    """The most that a function can be above its value at a point, where
    its slope there is ``length`` and along every direction its curvature,
    1 there, falls no faster than ``exp(-R t)``
    (``maximum_proof.log_sum_exp_shortfall``); ``inf`` where that is not
    bounded."""
    y = length * R
    with np.errstate(all="ignore"):
        series = 0.5 * length**2 * (1.0 + y / 3.0 + y**2 / 5.0)
        full = (y + (1.0 - y) * np.log1p(-y)) / R**2
        gap = np.where(y < 1e-3, series, full)
    return np.where(y < 1.0, gap, np.inf)


def _radius(drop: float, length: float, R: float) -> float:
    """How far from a point a function as in :func:`_shortfall` can still
    be no more than ``drop`` below its value there."""

    def left(t: float) -> float:
        fall = (
            (np.expm1(-R * t) + R * t) / R**2
            if R * t > 1e-4
            else (0.5 * t**2 * (1.0 - R * t / 3.0))
        )
        return length * t - fall + drop

    if not length * R < 1.0:
        return np.inf
    high = 1e-8
    while left(high) > 0:
        high *= 2.0
        if high > 1e8:
            return np.inf
    low = 0.5 * high
    for _ in range(12):
        t = 0.5 * (low + high)
        low, high = (t, high) if left(t) > 0 else (low, t)
    return high


def _rising(D: npt.NDArray, nu: npt.NDArray) -> npt.NDArray:
    """``C(nu)``."""
    out = np.zeros(nu.shape)
    sizes, counts = np.unique(D[D > 0], return_counts=True)
    for d, n in zip(sizes, counts):
        if d == round(d) and d <= 64:
            k = np.arange(int(d))
            out += n * np.sum(np.log(nu[:, None] + k), axis=1)
        else:
            out += n * (gammaln(d + nu) - gammaln(nu))
    return out


def _rising_slope(D: npt.NDArray, nu: npt.NDArray) -> npt.NDArray:
    out = np.zeros(nu.shape)
    sizes, counts = np.unique(D[D > 0], return_counts=True)
    for d, n in zip(sizes, counts):
        if d == round(d) and d <= 64:
            k = np.arange(int(d))
            out += n * np.sum(1.0 / (nu[:, None] + k), axis=1)
        else:
            out += n * (digamma(d + nu) - digamma(nu))
    return out


class Known(NamedTuple):
    """A concave function of ``nu`` that is known: its value, its slope,
    and what rounding can take from its value."""

    value: Callable[[npt.NDArray], npt.NDArray]
    slope: Callable[[npt.NDArray], npt.NDArray]
    lost: Callable[[npt.NDArray], npt.NDArray]


def _rising_part(D: npt.NDArray) -> Known:
    def lost(nu: npt.NDArray) -> npt.NDArray:
        return _ROUNDING * np.abs(_rising(D, nu))

    return Known(
        lambda nu: _rising(D, nu), lambda nu: _rising_slope(D, nu), lost
    )


def cell_tops(
    known: Known,
    low: npt.NDArray,
    high: npt.NDArray,
    P_low: npt.NDArray,
    P_high: npt.NDArray,
) -> npt.NDArray:
    """The most that ``C + P`` can be with ``nu`` between ``low`` and
    ``high``, for ``C`` concave and ``known`` and ``P`` convex and at most
    ``P_low`` and ``P_high`` at the ends: the chord of ``P`` plus a tangent
    of ``C``, which both lie above them. Any tangent will do; the best
    touches where the two slopes cancel."""
    chord = (P_high - P_low) / (high - low)
    a, b = np.maximum(low, 1e-3 * high), high.copy()
    for _ in range(12):
        mid = np.sqrt(a * b)
        rising = known.slope(mid) + chord > 0
        a, b = np.where(rising, mid, a), np.where(rising, b, mid)
    at = np.sqrt(a * b)
    slope, C = known.slope(at), known.value(at)
    ends = np.maximum(P_low + slope * (low - at), P_high + slope * (high - at))
    size = np.abs(P_low) + np.abs(P_high) + np.abs(slope) * at
    return C + ends + known.lost(at) + _ROUNDING * size


class _Slope:
    """The most that the log-likelihood rises for each unit of ``theta``
    below some value, in a ball of other parameters: with ``H`` the
    cumulative hazard of a group, the sum over the groups of ``rest - pull H
    / (1 + damp H) + push H^2 / 2``. For the gamma frailty ``rest`` is
    ``D (D - 1) / 2``, ``pull`` is ``D``, ``damp`` the largest variance and
    ``push`` 1: ``F``."""

    def __init__(
        self,
        atoms: Atoms,
        phi: npt.NDArray,
        S: npt.NDArray,
        damp: float,
        rest: "npt.NDArray | None" = None,
        pull: "npt.NDArray | None" = None,
        push: "npt.NDArray | float" = 1.0,
    ) -> None:
        A, D = atoms, atoms.D
        self.rest = 0.5 * D * (D - 1.0) if rest is None else rest
        self.pull = D if pull is None else pull
        self.push, self.damp = push, damp
        self.starts = A.starts
        self.e = np.exp(A.Y @ phi + A.offset)
        H = np.add.reduceat(self.e, A.starts)
        less = 1.0 + damp * H
        terms = self.rest, -self.pull * H / less, 0.5 * push * H**2
        self.at = float(sum(t.sum() for t in terms))
        self.at += A.rounding * float(sum(np.abs(t).sum() for t in terms))
        by_H = push * H - self.pull / less**2
        self.rise = float(np.linalg.norm(((by_H[A.group] * self.e) @ A.Y) @ S))
        self.reach = np.linalg.norm(A.Y @ S, axis=1)

    def within(self, radius: float) -> float:
        """The most of it within ``radius``, by its slope at the centre and
        the most it can curve in the ball. Along a direction there, a
        cumulative hazard ``e`` grows to at most ``e exp(reach radius)``;
        ``H^2 / 2`` curves by ``H'^2 + H H''``, and ``-H / (1 + t H)`` by
        ``2 t H'^2 / (1 + t H)^3`` less a multiple of ``H'' >= 0``."""
        if not np.isfinite(radius):
            return np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            e = self.e * np.exp(self.reach * radius)
            total = np.add.reduceat(e, self.starts)
            first = np.add.reduceat(e * self.reach, self.starts)
            second = np.add.reduceat(e * self.reach**2, self.starts)
            curve = np.sum(
                (self.push + 2.0 * self.pull * self.damp) * first**2
                + self.push * total * second
            )
            out = self.at + self.rise * radius + 0.5 * radius**2 * curve
        return float(out) if np.isfinite(out) else np.inf


def _near_zero(
    atoms: Atoms,
    none: Solved,
    most: npt.NDArray,
    target: float,
    allowed: float,
) -> "tuple[float, float] | None":
    """The largest of the variances ``most`` for which the log-likelihood is
    proven to be nowhere more than ``allowed`` above ``target`` at any
    variance up to it, and the most that it is proven to be there (or
    ``target``, if that is more); ``None`` where that is so for none.
    ``none`` is the solved fit without a frailty."""
    nu = 1.0 / most
    start = np.repeat(none.phi, most.size, axis=0)
    start[:, atoms.levels] -= np.log(nu)[:, None]
    # In place of a group's term its value with D = 0 at the largest
    # variance: nowhere lower, as ln(1 + t H) / t falls with t
    above = atoms.solve(start, np.repeat(nu[:, None], atoms.G, axis=1))
    C = _rising(atoms.D, nu)
    room = target + allowed - float(none.top[0])
    for k, t in enumerate(most):
        top = float(above.top[k] + C[k])
        if not np.isfinite(top):
            continue
        if top <= target + allowed:
            return float(t), top
        centre = above.phi[k].copy()
        centre[atoms.levels] += np.log(nu[k])
        slope = _Slope(atoms, centre, above.S[k], float(t))
        radius = _radius(
            top - target, float(above.length[k]), float(above.R[k])
        )
        most_rise = slope.within(radius)
        slope = _Slope(atoms, none.phi[0], none.S[0], float(t))
        for _ in range(60):
            drop = float(none.top[0]) - target + t * most_rise
            if most_rise <= 0 or not np.isfinite(drop):
                break
            radius = _radius(
                max(drop, 0.0), float(none.length[0]), float(none.R[0])
            )
            new = min(slope.within(radius), most_rise)
            if new > most_rise - 1e-3 * abs(most_rise):
                break
            most_rise = new
        if t * max(most_rise, 0.0) <= room:
            return float(t), float(none.top[0]) + t * max(most_rise, 0.0)
    return None


#: Why a fit is of a kind that has no proof here, and is not compared with
#: the best without a frailty either
OTHER_KIND = (
    "there is no proof for late entry, inspected units or this law of the "
    "frailty"
)
OTHER_BASELINE = (
    "there is no proof for a baseline other than the Weibull and Exponential"
)
NOT_COMPARED = (OTHER_KIND, OTHER_BASELINE)


class Ceiling(NamedTuple):
    """What :func:`ceiling` found."""

    #: The most that the log-likelihood is above the fit's anywhere;
    #: ``None`` where that is not proven
    gap: "float | None"
    #: ``theta`` and the parameters of a point higher than the fit, and by
    #: how much, where one was met
    better: "tuple[float, Any, float] | None" = None
    #: Why nothing is proven
    reason: str = ""
    #: The log-likelihood at the fit, without the terms that hold no
    #: parameter
    at: float = np.nan


def ceiling(
    atoms: Atoms,
    phi: npt.NDArray,
    theta: float,
    most_cells: int = _MOST_CELLS,
) -> Ceiling:
    """The most that the log-likelihood of ``atoms`` can be above its value
    at ``phi`` and ``theta`` (0 for no frailty), over every variance and all
    parameters; given up past ``most_cells`` intervals."""
    A, D = atoms, atoms.D
    if not np.all(D == np.round(D)) or not D.any():
        return Ceiling(None, reason="the counts are not whole numbers")
    none = without(A, phi)
    if not np.isfinite(none.top[0]):
        return Ceiling(None, reason="the fit without a frailty is not proven")
    total = float(D.sum())
    if theta > 0:
        here = phi[None, :].copy()
        here[:, A.levels] += np.log(theta)
        nu0 = np.array([1.0 / theta])
        best = float(
            A._terms(here, D[None, :] + nu0[:, None], 1.0, False)[0][0]
            + _rising(D, nu0)[0]
        )
    else:
        best = float(
            A._terms(phi[None, :], np.zeros((1, A.G)), 1.0, True)[0][0]
        )
    allowed = 0.9 * PROVEN_WITHIN
    slope = _Slope(A, none.phi[0], none.S[0], 0.0)
    if none.value[0] > best + PROVEN_WITHIN and none.length[0] < 1.0:
        return Ceiling(
            None, (0.0, none.phi[0], float(none.value[0] - best)), "lower"
        )
    room = best - float(none.value[0])
    reaches = _first_reach(A, none, room, theta)
    near = _near_zero(A, none, reaches, best, allowed)
    if near is None:
        return Ceiling(None, reason="next to a variance of 0")
    first, beside = near
    # -- the intervals of nu, from 0 to 1 / first
    endless = _endless(A, phi)
    if not np.isfinite(endless):
        return Ceiling(None, reason="a variance without end")
    nu = _grid(A, phi, theta, 1.0 / first, abs(slope.at), total)
    known = _rising_part(D)
    P, better = _solve_at(A, phi, theta, nu, best)
    nu, P = np.r_[0.0, nu], np.r_[endless, P]
    top = beside
    low, high, Pl, Ph = nu[:-1], nu[1:], P[:-1], P[1:]
    cells = low.size
    for _ in range(_ROUNDS):
        if better is not None:
            return Ceiling(None, better, "lower")
        tops = cell_tops(known, low, high, Pl, Ph)
        done = tops <= best + allowed
        top = max(top, float(np.max(tops[done], initial=-np.inf)))
        if done.all():
            return Ceiling(max(top - best, 0.0), at=best)
        low, high, Pl, Ph = (a[~done] for a in (low, high, Pl, Ph))
        middle = np.where(low > 0, np.sqrt(low * high), 0.1 * high)
        cells += middle.size
        if cells > most_cells or np.any(high - low < 1e-9 * high):
            break
        Pm, better = _solve_at(A, phi, theta, middle, best)
        low, high = np.r_[low, middle], np.r_[middle, high]
        Pl, Ph = np.r_[Pl, Pm], np.r_[Pm, Ph]
    return Ceiling(None, better, "too many intervals")


def without(atoms: Atoms, phi: npt.NDArray) -> Solved:
    """The best fit without a frailty, looked for from ``phi``."""
    e = np.exp(atoms.Y @ phi + atoms.offset)
    start = phi[None, :].copy()
    start[:, atoms.levels] += np.log(atoms.D.sum() / e.sum())
    return atoms.solve(start, np.zeros((1, atoms.G)), scale=np.ones(1))


def _endless(atoms: Atoms, phi: npt.NDArray) -> float:
    """The most of ``P(0)``; ``inf`` where that is not bounded."""
    free = np.flatnonzero(~atoms.flat)
    start = phi[None, :].copy()
    start[:, atoms.flat] = 0.0
    top = atoms.solve(start, atoms.D[None, :], one=0.0, free=free).top[0]
    if not atoms.shape_at.size:
        # A failure's hazard is one of those in its group's sum
        top = min(top, -atoms.own + atoms.rounding * abs(atoms.own))
    return float(top)


def _first_reach(
    atoms: Atoms, none: Solved, room: float, theta: float
) -> npt.NDArray:
    """Variances, falling, up to which :func:`_near_zero` may succeed."""
    slope = _Slope(atoms, none.phi[0], none.S[0], 0.0)
    s, K = slope.at, max(slope.rise, 1e-12)
    if room > 0 and theta > 0:
        # s t + K^2 t^2 / 2 < room
        up = max(s, 0.0)
        t = min((np.sqrt(up**2 + 2.0 * room * K**2) - up) / K**2, theta / 2)
    else:
        t = 1.2 * abs(s) / K**2
    t = float(np.clip(t, 1e-9, 10.0))
    # The bound on the slope itself is loose over a wide range
    while t > 1e-9:
        at = _Slope(atoms, none.phi[0], none.S[0], t).at
        if t * at <= 0.5 * max(room, 0.0) and (room > 0 or at < 0.5 * s):
            break
        t *= 0.6
    return t * 0.4 ** np.arange(5.0)


def _solve_at(
    atoms: Atoms,
    phi: npt.NDArray,
    theta: float,
    nu: npt.NDArray,
    best: float,
) -> "tuple[npt.NDArray, tuple[float, npt.NDArray, float] | None]":
    """The least that is proven of ``P`` at each ``nu`` from above, and a
    point higher than the fit if one is met."""
    start = np.repeat(phi[None, :], nu.size, axis=0)
    start[:, atoms.levels] -= np.log(nu)[:, None]
    C = _rising(atoms.D, nu)
    weight = atoms.D[None, :] + nu[:, None]
    solved = atoms.solve(start, weight, fit=best - C)
    values = solved.value + C
    k = int(np.argmax(np.where(np.isfinite(values), values, -np.inf)))
    if values[k] > best + PROVEN_WITHIN:
        point = solved.phi[k].copy()
        point[atoms.levels] += np.log(nu[k])
        return solved.top, (float(1.0 / nu[k]), point, float(values[k] - best))
    return solved.top, None


def _grid(
    atoms: Atoms,
    phi: npt.NDArray,
    theta: float,
    last: float,
    slope: float,
    total: float,
) -> npt.NDArray:
    """Where to solve first, up to ``last``: as far apart as the chords
    allow, near enough."""
    A, D = atoms, atoms.D
    out = [last]
    if theta <= 0:
        t = 1.0 / last
        while t < 20.0:
            t *= 1.0 + float(np.clip(np.sqrt(6 * slope * t / total), 0.05, 2))
            out.append(1.0 / t)
        return np.unique(out)
    nu = 1.0 / theta
    here = phi[None, :].copy()
    here[:, A.levels] -= np.log(nu)
    # The second derivatives of P and of C at the fit
    info = A._terms(here, D[None, :] + nu, 1.0, False)[2]
    e = np.exp(here[0] @ A.Y.T + A.offset)
    p = e / (1.0 + np.add.reduceat(e, A.starts))[A.group]
    m = p @ A.Y
    bend = float(m @ _solve(info, m[None, :])[0])
    h = 1e-4 * nu
    pair = _rising_slope(D, np.array([nu - h, nu + h]))
    net = float((pair[0] - pair[1]) / (2 * h)) - bend
    if not (bend > 0 and net > 0):
        net = 1e-2 * abs(bend)
    grow = 1.0 + float(np.clip(1.5 * np.sqrt(net / bend), 0.05, 3.0))
    d = np.sqrt(3e-6 / bend)
    d = min(d, 0.1 * nu)
    out += [nu - 0.5 * d, nu + 0.5 * d]
    step = 0.5 * d
    while nu + step < last:
        step *= grow
        out.append(nu + step)
        if len(out) > 400:
            break
    step = 0.5 * d
    while step * grow < 0.95 * nu:
        step *= grow
        out.append(nu - step)
        if len(out) > 800:
            break
    points = np.unique(out)
    return points[points <= last]


class Cause(NamedTuple):
    """One cause of failure of a fit: its baseline's name and parameters,
    and its coefficients, of the ``columns`` of ``Z``."""

    name: str
    params: npt.NDArray
    beta: npt.NDArray
    columns: npt.NDArray


class Layout:
    """The rows of a fit as :class:`Atoms`, and its parameters in their
    coordinates.

    ``cause`` is the number of the cause each row failed from, below 0 for a
    row still running, ``n`` its count and ``inv`` its group. The log ages
    and the covariates are taken from their means."""

    def __init__(
        self,
        x: npt.NDArray,
        cause: npt.NDArray,
        n: npt.NDArray,
        Z: npt.NDArray,
        inv: npt.NDArray,
        causes: "list[Cause]",
    ) -> None:
        self.causes = causes
        log_x = np.log(x)
        self.middle = float(log_x.mean())
        self.means = Z.mean(axis=0) if Z.size else np.zeros(Z.shape[1])
        N, G = x.size, int(inv.max()) + 1
        D = np.bincount(inv, weights=n * (cause >= 0), minlength=G)
        failed = D[inv] > 0
        # The covariates that are the same in all the rows of each group
        # with a failure
        first = np.zeros(G, dtype=int)
        first[inv[::-1]] = np.arange(N)[::-1]
        same = np.all((Z == Z[first[inv]])[failed], axis=0)
        width = sum(1 + self._shaped(k) + k.columns.size for k in causes)
        rows, offsets, linear, own = [], [], np.zeros(width), 0.0
        shapes: dict[int, float] = {}
        levels, flat = [], np.zeros(width, dtype=bool)
        at = 0
        self.first_of: list[int] = []
        for k, one in enumerate(causes):
            Y = np.zeros((N, width))
            offset = np.log(n)
            self.first_of.append(at)
            levels.append(at)
            Y[:, at] = 1.0
            died = n * (cause == k)
            j = at + 1
            if self._shaped(one):
                Y[:, j] = log_x - self.middle
                shapes[j] = float(died.sum())
                j += 1
            else:
                offset = offset + log_x
            Y[:, j : j + one.columns.size] = (Z - self.means)[:, one.columns]
            if k == 0:
                # Moved alike for every cause these change nothing where the
                # variance has no end
                flat[at] = True
                for m, column in enumerate(one.columns):
                    flat[j + m] = same[column] and all(
                        column in other.columns for other in causes
                    )
            linear += died @ Y
            own += float(died @ offset)
            rows.append(Y)
            offsets.append(offset)
            at = j + one.columns.size
        # The failures' sum of -ln x of the Weibull's density, and of ln n
        # that is in no density
        self.constant = -float(
            sum(
                (n * (cause == k)) @ log_x
                for k, one in enumerate(causes)
                if self._shaped(one)
            )
        )
        self.atoms = Atoms(
            np.vstack(rows),
            np.concatenate(offsets),
            np.tile(inv, len(causes)),
            D,
            linear,
            shapes,
            np.array(levels),
            flat,
            own,
        )

    @staticmethod
    def _shaped(cause: Cause) -> bool:
        return cause.name == "Weibull"

    def to_phi(self) -> npt.NDArray:
        """The fit's parameters as :class:`Atoms` has them."""
        out = []
        for one in self.causes:
            at_means = float(self.means[one.columns] @ one.beta)
            if self._shaped(one):
                alpha, b = one.params
                level = b * (self.middle - np.log(alpha))
                out += [level + at_means, b, *one.beta]
            else:
                out += [np.log(one.params[0]) + at_means, *one.beta]
        return np.array(out, dtype=float)

    def from_phi(
        self, phi: npt.NDArray
    ) -> "list[tuple[npt.NDArray, npt.NDArray]]":
        """Each cause's parameters and coefficients at ``phi``."""
        out = []
        for one, at in zip(self.causes, self.first_of):
            j = at + 1 + self._shaped(one)
            beta = phi[j : j + one.columns.size]
            level = phi[at] - float(self.means[one.columns] @ beta)
            if self._shaped(one):
                b = phi[at + 1]
                alpha = np.exp(self.middle - level / b)
                out.append((np.array([alpha, b]), beta))
            else:
                out.append((np.array([np.exp(level)]), beta))
        return out


#: The baselines whose cumulative hazard is the exponential of something
#: linear in the parameters.
LINEAR_BASELINES = ("Weibull", "Exponential")


def proven_name(dist: Any) -> str:
    """The name of a baseline that the proofs are about, and ``""`` for any
    other: a law of the user's own can bear the name of one of them. A model
    that was pickled has a copy of the baseline; one that somebody put a
    function on, a hazard of their own, is no copy."""
    import surpyval
    from surpyval.utils.aliases import is_own

    for name in LINEAR_BASELINES:
        own = getattr(surpyval, name)
        if dist is own or (
            type(dist) is type(own)
            and dist.name == name
            and is_own(dist)
            and not any(callable(value) for value in vars(dist).values())
        ):
            return name
    return ""


#: What a proof may cost in a fit: about a fifth of it. A longer one is made
#: on request.
MOST_ROWS_IN_A_FIT = 400
MOST_CELLS_IN_A_FIT = 300


def prove_gamma(
    x: npt.NDArray,
    cause: npt.NDArray,
    n: npt.NDArray,
    Z: npt.NDArray,
    inv: npt.NDArray,
    causes: "list[Cause]",
    theta: float,
    neg_ll: float,
    in_fit: bool = False,
) -> Ceiling:
    """Whether a gamma frailty fit to failures and running units, without
    late entry, is the maximum: :func:`ceiling` for the fit whose rows are
    given as for :class:`Layout`, whose baselines and coefficients are
    ``causes``, whose variance is ``theta`` and whose negative
    log-likelihood is ``neg_ll``. A higher point, where one is met, has each
    cause's parameters and coefficients. A proof that would take more than
    about a fifth of the fit's time is not made ``in_fit``."""
    if any(one.name not in LINEAR_BASELINES for one in causes):
        return Ceiling(None, reason=OTHER_BASELINE)
    if in_fit and x.size * len(causes) > MOST_ROWS_IN_A_FIT:
        return Ceiling(None, reason="too many rows for a fit")
    # A unit watched for no time says nothing
    seen = (n > 0) & ((x > 0) | (cause >= 0))
    if not np.all(x[seen] > 0):
        return Ceiling(None, reason="a failure at age 0")
    x, cause, n, Z = x[seen], cause[seen], n[seen], Z[seen]
    inv = np.unique(inv[seen], return_inverse=True)[1]
    layout = Layout(x, cause, n, Z, inv, causes)
    phi = layout.to_phi()
    if not np.all(np.isfinite(phi)):
        return Ceiling(None, reason="the fit has a parameter without end")
    with np.errstate(all="ignore"):
        found = ceiling(
            layout.atoms,
            phi,
            theta,
            MOST_CELLS_IN_A_FIT if in_fit else _MOST_CELLS,
        )
    if found.better is not None:
        t, point, by = found.better
        return found._replace(better=(t, layout.from_phi(point), by))
    if found.gap is None:
        return found
    # The two ways to the log-likelihood differ by rounding
    short = found.at + layout.constant + neg_ll
    gap = found.gap + abs(short)
    if gap > PROVEN_WITHIN:
        return Ceiling(None, reason="rounding")
    return found._replace(gap=not_below_rounding(gap, neg_ll))


def watched(
    x: npt.NDArray, tl: "npt.NDArray | None", names: "list[str]"
) -> "npt.NDArray | None":
    """The ages in whose place the time that each unit was watched does,
    where every row is divided by its own survival to entry given the frailty
    (``entry_selects="units"``): under constant hazards, ``names`` all
    Exponential, the likelihood holds no more of an age than that. ``None``
    where it is not so."""
    if tl is None:
        return x
    if any(name != "Exponential" for name in names):
        return None
    return x - np.maximum(tl, 0.0)


def without_is_higher(
    x: npt.NDArray,
    failed: npt.NDArray,
    n: npt.NDArray,
    Z: npt.NDArray,
    inv: npt.NDArray,
    cause: Cause,
    neg_ll: float,
) -> Ceiling:
    """Whether the best fit without a frailty is higher than one of any
    family to failures and running units, whose negative log-likelihood is
    ``neg_ll``: ``better`` is it, if so. (A likelihood can have a peak at 0
    beside the one that a search finds.)"""
    seen = (n > 0) & ((x > 0) | failed)
    if cause.name not in LINEAR_BASELINES or not np.all(x[seen] > 0):
        return Ceiling(None, reason=OTHER_BASELINE)
    x, failed, n, Z, inv = (a[seen] for a in (x, failed, n, Z, inv))
    inv = np.unique(inv, return_inverse=True)[1]
    layout = Layout(x, np.where(failed, 0, -1), n, Z, inv, [cause])
    atoms, phi = layout.atoms, layout.to_phi()
    if not np.all(np.isfinite(phi)):
        return Ceiling(None, reason="the fit has a parameter without end")
    with np.errstate(all="ignore"):
        none = without(atoms, phi)
    by = float(none.value[0]) + layout.constant + neg_ll
    if none.length[0] < 1e-3 and by > PROVEN_WITHIN:
        point = layout.from_phi(none.phi[0])
        return Ceiling(None, (0.0, point, by), "lower")
    return Ceiling(None, reason="proven on request only")


def tied_at_the_end(
    x: npt.NDArray, failed: npt.NDArray, n: npt.NDArray, inv: npt.NDArray
) -> int:
    r"""How many groups have failures together at one age, where that proves
    that a Weibull baseline with a gamma, lognormal or positive stable
    frailty has no maximum on failures ``failed`` and units still running;
    0 where nothing is proven.

    It is where in every group with a failure all of them are at the
    group's last age, :math:`x_g`, and there are more failures than such
    groups. Leave the coefficients at 0, let the shape ``b`` grow, and the
    spread of the log-frailty ``v`` with it. A group with ``D`` failures
    among ``m`` units has, with :math:`H = (x_g / \alpha)^b`, at least the
    likelihood

    .. math::
        (b / x_g)^D \; E\big[(e^v H)^D \exp(-m e^v H)\big].

    What is averaged is above a number that does not change where
    :math:`v` is within 1 of :math:`-b \ln (x_g / \alpha)`.

    - A lognormal's ``v`` with the standard deviation ``b`` has there a
      density of a constant over ``b``.
    - A gamma's with the variance ``b``, and :math:`\alpha` below every age,
      has there a density of about :math:`\alpha / (x_g b)`.
    - For the positive stable with the index ``1 / b`` the average is at
      least that of the term :math:`c_{D,1}` of ``families.
      positive_stable_log_integral``, a constant over ``b``, as :math:`H^{1
      / b} = x_g / \alpha`.

    So the group has at least a constant times :math:`b^{D - 1}`. One
    without a failure keeps at least a constant: the chance that ``v`` is
    below :math:`-b \ln (x_g / \alpha)`. All together have a constant
    times ``b`` to the power of the failures less the groups that have one,
    which grows without end. (With several causes, all Weibull, the same
    shape and scale for each give the same with ``m`` times their number.)
    """
    G = int(inv.max()) + 1
    last = np.full(G, -np.inf)
    np.maximum.at(last, inv[n > 0], x[n > 0])
    died = failed & (n > 0)
    if not np.all(x[died] == last[inv[died]]):
        return 0
    D = np.bincount(inv[died], weights=n[died], minlength=G)
    if not np.sum(D[D > 0] - 1.0) > 1e-9:
        return 0
    return int(np.sum(D > 1))


def tied_words(
    x: npt.NDArray,
    failed: npt.NDArray,
    n: npt.NDArray,
    inv: npt.NDArray,
    family: str,
    instead: str,
) -> "tuple[str, str] | None":
    """What :func:`tied_at_the_end` proves of a Weibull, in words, and what
    to do, ``instead`` being what else can be fitted; ``None`` where it
    proves nothing."""
    if family not in ("gamma", "lognormal", "positive_stable"):
        return None
    tied = tied_at_the_end(x, failed, n, inv)
    if not tied:
        return None
    return (
        "in every group with a failure, all of its failures are at the "
        "group's last age, and {} group{} two or more there together. No "
        "difference is left within the groups, so the likelihood keeps "
        "increasing as the Weibull shape and the spread of the frailty grow "
        "without end".format(tied, " has" if tied == 1 else "s have"),
        "where a row's count n is of units that share no frailty, give each "
        f"unit a group of its own; {instead}",
    )


def refuse_tied(words: "tuple[str, str]") -> None:
    """Refuse (:class:`NoFiniteMaximumError`) what ``words``
    (:func:`tied_words`) say has no maximum."""
    what, advice = words
    raise NoFiniteMaximumError(
        f"No finite maximum: {what}, and it has no peak at a usual variance "
        f"either. {advice[0].upper()}{advice[1:]}."
    )
