r"""Proof that an InverseGaussian fitted to units found failed by an age, or
between two, is the maximum over every parameter value there is.

An InverseGaussian age is the time ``t`` at which a Brownian path with
drift ``v`` first reaches the level ``h``, with :math:`v = \sqrt\lambda /
\mu` and :math:`h = \sqrt\lambda`; its density is

.. math:: f(t) = \frac{h}{\sqrt{2 \pi}} \, t^{-3/2} \exp\left(v h -
    \frac{h^2}{2 t} - \frac{v^2 t}{2}\right) .

In ``(v, h)`` an exact failure is concave, and so is a unit still running
(``fitters.concave``). A range of ages is not.

**1. What a range can lack.** Let ``P`` be the chance of a range ``I``. Then

.. math:: \frac{\partial^2 \log P}{\partial v^2} \le 0, \quad
    \frac{\partial^2 \log P}{\partial h^2} \le 0, \quad
    0 \le \frac{\partial^2 \log P}{\partial v \, \partial h} \le 1 .

So along any ``(dv, dh)`` the second derivative is at most ``2 dv dh``, and at
most 0 where the two differ in sign: at most :math:`(dv + dh)^2 / 2`. In any
unit of time, therefore, :math:`\log P - (v + h)^2 / 4` is concave.

*Why.* With ``E``, ``Var`` and ``Cov`` those of the law given ``I``, the three
are :math:`v^2 Var(t) - E(t)`, :math:`h^2 Var(1/t) - E(1/t) - 1/h^2` and
:math:`1 + h v \, Cov(t, 1/t)`. The covariance is not above 0, which is the
last "at most 1". Each of the rest says that a function ``N`` of the ends of
the range is not below 0:

- *(a)* :math:`N = P \, (E(t) - v^2 Var(t))`;
- *(b)* :math:`N = P \, (1/h^2 + E(1/t) - h^2 Var(1/t))`;
- *(c)* :math:`N = P \, (1/(h v) + Cov(t, 1/t))`.

Fix one end and move the other out. ``N`` starts at 0, and its slope is the
density at the moving end ``z`` times

- *(a)* ``z - v^2 (z - E(t))^2`` (moving up);
- *(b)* ``1/h^2 + s - h^2 (s - E(1/t))^2`` at ``s = 1/z`` (``s`` moving up);
- *(c)* ``1/(h v) - |z - E(t)| |1/z - E(1/t)|`` (moving up or down).

Each changes sign once, from above 0 to below it, so that ``N`` is not below
0 in between if it is not at the far end. There, (a) is a unit still running
and (b) one found failed by an age: its chance is log-concave in ``h`` because
the time to reach a sum of levels is a sum of independent times, whose
likelihood ratio rises with ``h``. For (c) the other end is moved out next, to
the whole law, where ``N`` is 0.

*Once*, because of these, each between the ends ``a`` and ``b`` of the range,
with ``F`` its chance, ``f`` the density at the end that moves and ``u = F/f``:

.. math:: \text{(up)} \quad (b - E(t)) \Big(\frac{1}{u} + \frac{1}{2b}\Big)
    \le 1, \quad (E(1/t) - 1/b) \Big(\frac{b^2}{u} - \frac{b}{2}\Big) \le 1

.. math:: \text{(down)} \quad (E(t) - a) \Big(\frac{1}{u} -
    \frac{1}{2a}\Big) \le 1, \quad (1/a - E(1/t)) \Big(\frac{a^2}{u} +
    \frac{a}{2}\Big) \le 1

The first says that :math:`(b - E(t))^2 / b` rises with ``b``, for (a). The
fourth, in ``s = 1/t``, does the same for (b), where ``1/h^2`` only helps. The
sum of the first two says that the product in (c) rises with ``b``, and that
of the last two that it falls with ``a``.

Each is shown in one way. The left factor times ``F`` is an integral of the
chance over the range (:math:`\int_a^b F(a, z) \, dz` for the first); it is
at most :math:`F^2 / (f + F / (2b))`, or the like, because both are 0 for an
empty range and the second changes faster. That is a quadratic in ``u`` that
is not below 0. For the first it is

.. math:: 1 + u \Big(\frac{1}{b} - \frac{h^2}{2 b^2} + \frac{v^2}{2}\Big) +
    \frac{u^2}{4 b^2} \ge 0 ,

which holds as ``u`` is at most ``b`` over the slope of :math:`\log(z f(z))` in
:math:`\log z` at ``b``, where that is above 0: the slope falls with ``z``. The
second and the fourth go the same way. The third needs the sharper
:math:`u \le a \int_1^\infty s^{-3/2} e^{-d (s - 1)} ds \le 2 a (1 + d -
\sqrt{d^2 + 2 d})`, with :math:`d = v^2 a / 2 - h^2 / (2 a)` above 0.
(``research/best_answer/gamma_beta`` has every step.)

**2. A ceiling over one number.** With ``m`` the weight of the ranges, ``L - m
w^2 / 4`` is concave in ``(v, h)``, with :math:`w = v + h`, and so is its
highest value at each ``w``, over ``v`` from 0 to ``w``. Its values at a grid
of ``w`` bound it by lines, and the rest is as for the Gamma
(``fitters.gamma_proof``, 3). At ``v = 0`` the mean is infinite: not a member.
A bound over it holds for members, but the highest value could be there, and
no member the best. So with units still running (without any the likelihood
rises from every such law) the fit has to be above the best of those laws. An
age is then :math:`h^2 / Z^2` with ``Z`` normal, and :math:`\log Z^2` has a
log-concave density: the log-likelihood is concave in :math:`\log h`, and lines
through a few values of it are above it everywhere.

**3. Far out** the known part has no upper limit. There every range is bounded
by a concave function instead: with ``b`` its last age and ``a`` its first,

.. math:: \log P \le - \frac{(h - v b)_+^2}{2 b}, \qquad
    \log P \le \log \frac{(b - a) h}{\sqrt{2 \pi} a^{3/2}} -
    \frac{(h - v b)_+^2}{2 b} - \frac{(v a - h)_+^2}{2 a},

the first as :math:`\Phi(-z) \le e^{-z^2/2}/2` twice, the second as the density
is highest where :math:`(h - v t)^2 / t` is lowest. Where the highest value of
that sum falls from one ``w`` to the next, and is below the fit, it is below it
beyond as well.

With the mean held ``v = h`` in units of it, and the log-likelihood along that
line takes the place of the highest value at each ``w``.

The sums carry a bound on their rounding, which is added to every ceiling.

*Not covered:* rows seen through windows.

The theorems and their proofs are in ``docs/proofs/gamma_beta_gompertz.rst``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.maximum_proof import not_below_rounding

from .gamma_proof import At, Best, best_at, held_at, under_lines

_Array = npt.NDArray

#: The most that the log of a chance is rounded by, as a share of its size or
#: of 1, whichever is more
_ROUNDING = 2e-13

#: What rounding can do to a term, as a share of its size
_LAST = 64.0 * float(np.finfo(float).eps)

#: What is allowed above the fit, of the 1e-6 that a proof may leave
_ALLOWED = 8e-7

#: The most chances that the proof of one fit takes, about a fifth of the time
#: of the fit
AT_A_FIT = 40_000

#: The most values of ``w`` looked at
_MOST = 3000

#: The first ones: their distance from the fit grows by this much at a time at
#: most
_GROWTH = 2.2

_LOG_ROOT_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _log1mexp(log: _Array) -> _Array:
    """``log(1 - e^x)`` for ``x`` below 0."""
    return np.where(log > -0.7, np.log(-np.expm1(log)), np.log1p(-np.exp(log)))


class _Tail(NamedTuple):
    """The logs of the chance of a failure by each age and after it, the
    slope of the first chance in ``c``, over ``phi(a)``, with the size of its
    terms, its second derivative over ``phi(a)``, and the log of ``phi(a)``."""

    below: _Array
    above: _Array
    slope: _Array
    size: _Array
    bend: _Array
    log_phi: _Array
    #: The size of the arguments (that beyond which the second term is)
    args: _Array
    #: How far the log of ``phi(a)`` moves for a last place of them
    moved: _Array
    #: What rounding has in ``above`` where it is a difference: of 1 and the
    #: chance ``below``, or of two Mills' ratios
    lost: _Array


def _tail(x: _Array, v: _Array, h: _Array) -> _Tail:
    from surpyval.univariate.parametric.distributions.inverse_gaussian import (
        _mills,
        _mills_gap,
    )

    root = np.sqrt(x)
    a, b = v * root - h / root, v * root + h / root
    log_phi = -0.5 * a * a - _LOG_ROOT_2PI
    # exp(2 v h) times the chance beyond b, over phi(a)
    mills = np.asarray(_mills(b), dtype=float)
    below = np.logaddexp(special.log_ndtr(a), log_phi + np.log(mills))
    up = a > 0
    at, apart = np.where(up, a, 1.0), np.where(up, 2.0 * h / root, 1.0)
    gap = np.asarray(_mills_gap(at, apart))
    above = np.where(up, log_phi + np.log(gap), 0.0)
    above = np.where(up, above, _log1mexp(np.minimum(below, -1e-300)))
    below = np.where(up, _log1mexp(np.minimum(above, -1e-300)), below)
    # (the two ratios are at most 1.26; close together they are not used)
    apart = np.where(apart < 0.5 * at, np.inf, gap)
    lost = _LAST * np.where(up, 1.26 / apart, np.exp(-above))
    first, second = (h - v) * mills, 1.0 / root
    in_v, in_h = 2.0 * h * mills - root, 2.0 * v * mills - second
    bend = 0.25 * (
        2.0 * h * in_v
        - 4.0 * (mills + h * in_h)
        + 2.0 * v * in_h
        - 2.0 * a / x
    )
    return _Tail(
        below,
        above,
        first + second,
        np.abs(first) + second,
        bend,
        log_phi,
        b,
        (1.0 + np.abs(a)) * b,
        lost,
    )


class Rows(NamedTuple):
    """The rows of a fit, in units of its mean: sums over the exact failures
    (their weight, that over their ages, and the sum of the ages), and the
    ages of the others."""

    exact: float
    over: float
    ages: float
    right: _Array
    n_right: _Array
    left: _Array
    n_left: _Array
    low: _Array
    high: _Array
    n_between: _Array
    #: Whether the ranges are taken by their concave bounds (3)
    bounded: bool = False

    @property
    def tails(self) -> int:
        """How many chances one point takes."""
        return self.right.size + self.left.size + 2 * self.low.size

    @property
    def ranges(self) -> float:
        """The weight of the ranges."""
        return float(np.sum(self.n_left) + np.sum(self.n_between))

    def within(self, w: _Array, c: _Array) -> _Array:
        """``c = v - h`` kept where ``v`` is not below 0 and ``h`` above it."""
        return np.clip(c, -w[:, None], w[:, None] * (1.0 - 1e-12))

    def longest(self, w: _Array) -> _Array:
        """The longest step in ``c``."""
        return 2.0 * w

    def look(self, w: _Array, c: _Array) -> At:
        """The log-likelihood at each ``w = v + h``, with its ``c = v -
        h``."""
        v, h = 0.5 * (w + c[:, 0]), 0.5 * (w - c[:, 0])
        n = self.exact
        value, slope, curve = np.zeros((3, w.size))
        rounding, loose = np.full(w.size, _LAST), np.zeros(w.size)
        own = 0.25 * (self.over + 2.0 * n + self.ages)
        if n:
            squares = (h * h * self.over, -2.0 * h * v * n, v * v * self.ages)
            size = sum(np.abs(term) for term in squares)
            value = n * np.log(h) - 0.5 * sum(squares)
            slope = -0.5 * n / h + 0.5 * (
                h * (self.over + n) - v * (self.ages + n)
            )
            curve = -0.25 * n / h**2 - own
            rounding = rounding + _LAST * (n * np.abs(np.log(h)) + size)
            loose = _LAST * (n / h + w * (self.over + 2.0 * n + self.ages))
        v1, h1 = v[:, None], h[:, None]

        def add(
            count: _Array,
            log: _Array,
            ends: Any,
            care: Any = 1.0,
            lost: Any = 0.0,
        ) -> None:
            """Rows with the terms ``log``, by the ends of their ranges."""
            nonlocal value, slope, curve, rounding, loose
            first = second = size = moved = np.zeros_like(log)
            for sign, tail in ends:
                part = np.exp(tail.log_phi - log)
                first = first + sign * part * tail.slope
                second = second + sign * part * tail.bend
                size = size + part * tail.size * (
                    care * _ROUNDING * (1.0 + np.abs(tail.log_phi))
                    + _LAST * tail.moved
                    + lost
                )
                # (the chance moves by the density at ``a`` times its
                # argument's last place, and the second term by no more)
                moved = moved + 4.0 * part * tail.args
            value = value + log @ count
            slope = slope + first @ count
            curve = curve + (second - first * first) @ count
            rounding = (
                rounding
                + (
                    care * _ROUNDING * np.maximum(np.abs(log), 1.0)
                    + _LAST * (moved + np.abs(log))
                    + lost
                )
                @ count
            )
            loose = loose + size @ count

        if self.right.size:
            tail = _tail(self.right, v1, h1)
            add(self.n_right, tail.above, ((-1.0, tail),), 1.0, tail.lost)
        if self.bounded:
            more = self._bounds(v1, h1)
            value, slope = value + more[0], slope + more[1]
            curve, rounding = curve + more[2], rounding + more[3]
            loose = loose + more[4]
        else:
            if self.left.size:
                tail = _tail(self.left, v1, h1)
                add(self.n_left, tail.below, ((1.0, tail),))
            if self.low.size:
                early, late = (_tail(x, v1, h1) for x in (self.low, self.high))
                # From the smaller tail
                upper = early.above < late.below
                near = np.where(upper, early.above, late.below)
                beyond = np.where(upper, late.above, early.below) - near
                rest = -np.expm1(np.minimum(beyond, -1e-300))
                log = near + np.log(rest)
                care = 3.0 * np.maximum(np.abs(near), 1.0) / rest
                lost = np.where(upper, early.lost + late.lost, 0.0) / rest
                ends = ((1.0, late), (-1.0, early))
                add(self.n_between, log, ends, care, lost)
        # At the edge v = 0 the top is there where the slope is not above 0
        edge = (c[:, 0] <= -w) & (slope <= -loose)
        return At(
            value,
            rounding,
            slope[:, None],
            loose[:, None],
            curve[:, None, None],
            np.where(edge, np.inf, own)[:, None, None],
        )

    def _bounds(self, v: _Array, h: _Array) -> "tuple[_Array, ...]":
        """The concave bounds of the ranges: their sum, its first and second
        derivatives in ``c``, and the rounding of it and of the first."""
        a = np.concatenate([np.zeros(self.left.size), self.low])
        b = np.concatenate([self.left, self.high])
        n = np.concatenate([self.n_left, self.n_between])
        inside = a > 0
        safe = np.where(inside, a, 1.0)
        late = np.maximum(h - v * b, 0.0)
        early = np.where(inside, np.maximum(v * a - h, 0.0), 0.0)
        log = np.where(
            inside,
            np.log((b - a) / safe**1.5) - _LOG_ROOT_2PI + np.log(h),
            0.0,
        )
        value = log - 0.5 * late**2 / b - 0.5 * early**2 / safe
        slope = (
            np.where(inside, -0.5 / h, 0.0)
            + 0.5 * late * (1.0 + b) / b
            - 0.5 * early * (1.0 + a) / safe
        )
        curve = (
            np.where(inside, -0.25 / h**2, 0.0)
            - 0.25 * (late > 0) * (1.0 + b) ** 2 / b
            - 0.25 * (early > 0) * (1.0 + a) ** 2 / safe
        )
        size = (h + v * b) ** 2 / b + np.where(
            inside, (h + v * a) ** 2 / safe, 0
        )
        return (
            value @ n,
            slope @ n,
            curve @ n,
            _LAST * ((1.0 + np.abs(log) + size) @ n),
            _LAST * ((np.abs(slope) + (h + v * b) * (1.0 + b) / b) @ n),
        )

    def could_add(self, at: At) -> _Array:
        """The most that another ``c`` adds: the exact failures' second
        derivative has a part that is the same at every ``c``."""
        own = at.own[:, 0, 0]
        slope = np.abs(at.slope[:, 0]) + at.slope_rounding[:, 0]
        with np.errstate(all="ignore"):
            rise = np.where(np.isinf(own), 0.0, 0.5 * slope**2 / own)
        return np.where(own > 0, rise, np.inf)


def rows_of(data: Any, unit: float) -> "Rows | None":
    """The rows of ``data`` (a ``SurpyvalData``), in the ``unit`` of time;
    ``None`` with a window."""
    if np.any(data.tl_unique > 0) or np.any(np.isfinite(data.tr_unique)):
        return None

    def once(ages: Any, counts: Any) -> "tuple[_Array, _Array]":
        ages = np.asarray(ages, dtype=float) / unit
        counts = np.asarray(counts, dtype=float)
        some = (counts > 0) & (ages > 0)
        at, where = np.unique(ages[some], return_inverse=True)
        return at, np.bincount(where, weights=counts[some], minlength=at.size)

    x, n = np.asarray(data.x_o, dtype=float) / unit, data.n_o
    low, high = (np.asarray(t, dtype=float) for t in (data.x_il, data.x_ir))
    n_i = np.asarray(data.n_i, dtype=float)
    # (an interval from 0 that has no end says nothing)
    early, late = (low <= 0) & np.isfinite(high), np.isinf(high)
    middle = ~(early | late) & (n_i > 0)
    if np.any(x <= 0):
        return None
    return Rows(
        float(np.sum(n)),
        float(np.sum(n / x)),
        float(np.sum(n * x)),
        *once(
            np.concatenate([data.x_r, low[late]]),
            np.concatenate([data.n_r, n_i[late]]),
        ),
        *once(
            np.concatenate([data.x_l, high[early]]),
            np.concatenate([data.n_l, n_i[early]]),
        ),
        low[middle] / unit,
        high[middle] / unit,
        n_i[middle],
    )


def above_the_fit(
    rows: Rows, ratio: float, most: float = np.inf, mean_held: bool = False
) -> "float | None":
    """The most that the log-likelihood of ``rows``, in units of the mean of
    a fit whose ``lam / mu`` is ``ratio``, can be above the fit's, at any
    parameter values; ``None`` where the ceiling is not within
    :data:`_ALLOWED` of it, or would take more than ``most`` chances."""
    if not (np.isfinite(ratio) and ratio > 0):
        return None
    with np.errstate(all="ignore"):
        return _above(rows, 2.0 * float(np.sqrt(ratio)), most, mean_held)


def _above_the_edge(rows: Rows, at: float, fit: float, most: float) -> bool:
    """Whether every law with an infinite mean is below ``fit``, by at most
    ``most`` chances: ``at`` is a ``w`` to start from."""
    if not rows.right.size:
        return True
    logs = np.log(at) + np.arange(-3.0, 4.0)
    known = held_at(rows, np.zeros(0), np.zeros((0, 1)))
    for _ in range(40):
        if (known.looks + logs.size) * rows.tails > most:
            return False
        w = np.exp(logs)
        known = known.with_(held_at(rows, w, -w[:, None]))
        if np.max(known.least) >= fit:
            return False
        logs = np.log(known.k)
        low, high = known.least, known.most
        every = np.ones(logs.size, dtype=bool)
        js = np.arange(logs.size - 1)
        cells = under_lines(logs, js, low, high, every, np.zeros_like)
        wanted = [0.5 * (logs[1:] + logs[:-1])[~(cells < fit)]]
        if not (high[0] < fit and low[1] >= high[0]):
            wanted.append(logs[:1] - 2.0)
        if not (high[-1] < fit and low[-2] >= high[-1]):
            wanted.append(logs[-1:] + 2.0)
        logs = np.concatenate(wanted)
        if not logs.size:
            return True
    return False


def _above(
    rows: Rows, at: float, most: float, mean_held: bool
) -> "float | None":
    ranges = rows.ranges

    def highest(rows: Rows, w: _Array, guess: _Array) -> Best:
        if not mean_held:
            return best_at(rows, w, guess, fit)
        return held_at(rows, w, np.zeros((w.size, 1)))

    def known(w: _Array) -> _Array:
        """The known part, rounded up."""
        return 0.25 * ranges * w * w * (1.0 + _LAST)

    first_look = rows.look(np.array([at]), np.zeros((1, 1)))
    fit = float(first_look.value[0] - first_look.rounding[0])
    if not np.isfinite(fit):
        return None
    near = 0.02
    best = highest(
        rows, at * np.exp(near * np.array([-1.0, 0, 1])), np.zeros((3, 1))
    )
    p = best.least
    bend = float((2.0 * p[1] - p[0] - p[2]) / near**2)
    if not (bend > 0 and best.most[1] - fit <= _ALLOWED):
        return None
    pull = bend + ranges * at * at
    ratio = min(_GROWTH, 1.0 + 0.9 * float(np.sqrt(bend / pull)))
    away = [float(np.sqrt(1.5 * _ALLOWED / pull))]
    while away[-1] < min(6.0 / np.sqrt(bend), 2.0):
        away.append(away[-1] * ratio)
        if len(away) > _MOST:
            return None
    steps = np.array(away)
    logs = np.concatenate([-steps[::-1], steps])
    far: "Best | None" = None
    for _ in range(60):
        new = at * np.exp(logs)
        new = new[~np.isin(new, best.k)]
        if (best.looks + new.size + 1) * rows.tails > most:
            return None
        share = np.interp(new, best.k, best.c[:, 0] / best.k)
        best = best.with_(highest(rows, new, (share * new)[:, None]))
        w = best.k
        slack = 2.0 * _LAST * ranges * w * w
        low, high = best.least - known(w), best.most - known(w) + slack
        cells = under_lines(
            w,
            np.arange(w.size - 1),
            low,
            high,
            np.ones(w.size, dtype=bool),
            known,
        )
        first = max(
            best.most[0], high[0] - (low[1] - high[0]) / (w[1] - w[0]) * w[0]
        )
        # Far out: by the concave bounds of the ranges (section 3)
        far = highest(rows._replace(bounded=True), w[-2:], best.c[-2:])
        falls = far.most[1] <= far.least[0] and far.most[1] < fit
        logs = np.log(w / at)
        wanted = [0.5 * (logs[1:] + logs[:-1])[~(cells - fit <= _ALLOWED)]]
        if not first < fit:
            wanted.append(logs[:1] - 1.2)
        if not falls:
            wanted.append(logs[-1:] + 0.7)
        logs = np.concatenate(wanted)
        if not logs.size:
            spare = most - best.looks * rows.tails
            if not (mean_held or _above_the_edge(rows, at, fit, spare)):
                return None
            return max(float(np.max(cells)) - fit, 0.0)
        if (
            w.size + logs.size > _MOST
            or np.max(np.abs(logs)) > 100.0
            or np.min(np.diff(w) / w[1:]) < 1e-12
        ):
            return None
    return None


def gap(
    data: Any,
    params: npt.ArrayLike,
    most: float = np.inf,
    mean_held: bool = False,
) -> "float | None":
    """The most that the log-likelihood of an InverseGaussian on ``data`` (a
    ``SurpyvalData``) can be above that at ``params``, at any others, where it
    is shown to be no more than 1e-6, by at most ``most`` chances; ``None``
    where that is not shown, or a unit was seen through a window. With
    ``mean_held``, at any other ``lam``.

    Examples
    --------
    >>> from surpyval import InverseGaussian, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters import (
    ...     inverse_gaussian_proof
    ... )
    >>> data = SurpyvalData([1, 2, 3, 4, 6, 6], [0, 0, -1, 0, 1, -1])
    >>> mu, lam = InverseGaussian.fit(data).params
    >>> inverse_gaussian_proof.gap(data, [mu, lam]) < 1e-6
    True
    >>> print(inverse_gaussian_proof.gap(data, [1.02 * mu, lam]))
    None
    """
    mu, lam = (float(p) for p in np.asarray(params, dtype=float))
    if not (np.isfinite(mu) and np.isfinite(lam) and mu > 0 and lam > 0):
        return None
    rows = rows_of(data, mu)
    if rows is None:
        return None
    short = above_the_fit(rows, lam / mu, most, mean_held)
    return None if short is None else not_below_rounding(short, 0.0)
