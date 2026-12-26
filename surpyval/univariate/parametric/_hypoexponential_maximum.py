r"""Proof that a Hypoexponential fit with two stages is the maximum, over every
pair of rates (the fit's own not too far apart, below), for ages seen exactly
or censored in any way, without windows.

The rates are :math:`\mu (1 - c)` and :math:`\mu (1 + c)`, with
:math:`\mu > 0` and :math:`0 \le c < 1` (two rates in either order are one
law). With :math:`z = \mu x` the density and the chance of outliving ``x`` are

.. math::
    f(x) = \mu (1 - c^2) \, e^{-z} \, \frac{\sinh(c z)}{c}, \qquad
    S(x) = e^{-z} \Big(\cosh(c z) + \frac{\sinh(c z)}{c}\Big),

and at ``c = 0`` those of a Gamma with the shape 2.

**1. One** ``c`` **at a time.** The log-likelihood is concave in
:math:`\log\mu`. The life is :math:`X / \mu`, and the log of the density of
:math:`v = \log X` is :math:`v - e^v + \log\sinh(c e^v)` and a constant, with
the second derivative :math:`w \coth w - w^2 / \sinh^2 w - w / c` at :math:`w
= c e^v`. As ``c`` is at most 1 that is at most

.. math::
    \frac{2 w}{e^{2w} - 1} - \frac{4 w^2 e^{2w}}{(e^{2w} - 1)^2} \le 0,

which is :math:`1 - e^{-2w} \le 2w`. So the density of ``v`` is log-concave,
and so is every row's probability in :math:`\log\mu` (Prekopa 1973).

**2. Every** ``c``. The profile over :math:`\mu` is bounded by
:mod:`._chord_ceiling`, which asks how fast the log-likelihood can bend down
in ``c`` with :math:`\mu` held. :math:`\sinh(cz) / (cz)` is the mean of
:math:`e^{czs}` for ``s`` even over (-1, 1), and :math:`e^z S` a mix of such
exponentials with positive weights, so the logs of both are convex in ``c``:
a unit still running never bends down. A failure bends by no more than
:math:`\log(1 - c^2)`,

.. math:: -\frac{2 (1 + c^2)}{(1 - c^2)^2},

whatever :math:`\mu` and its age are, and so does one whose age is only known
to be in a range (the second derivative of the log of an integral is the mean
of the integrand's plus a variance).

**3. Next to** ``c = 1`` the faster rate runs off and an Exponential of the
slower one is left. With :math:`\varepsilon` the slower rate over the faster
and :math:`\lambda` the slower, the density is

.. math::
    \frac{\lambda}{1 - \varepsilon} \big(e^{-\lambda x} -
    e^{-\lambda x / \varepsilon}\big) \le \frac{\lambda e^{-\lambda x}}
    {1 - \varepsilon},

so each row's probability is at most :math:`1 / (1 - \varepsilon)` times the
Exponential's, and ``n`` units' log-likelihood is at most the best
Exponential's and :math:`-n \log(1 - \varepsilon)`. A fit above the
Exponential is so above every pair of rates up to some
:math:`\varepsilon > 0`, and there is a maximum. (On exact failures and
running units there always is one: ``_maximum_exists``.)

**What is not proven.** Fits whose rates are far apart: ``K`` grows with the
square of their ratio, and the points of the ceiling run out
(:data:`_MOST_POINTS`) from a ratio of some thousands, or of some hundreds with
many failures. The larger rate then hardly shows in the data. Three stages or
more, which leave two numbers or more once :math:`\mu` is taken out. Windows:
the chance of being seen divides, and the log-likelihood is then not known to
be concave in :math:`\log\mu`.

*Rounding.* Every sum is of positive numbers but the difference that a left
censored row and an interval take, whose loss of digits is counted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import _chord_ceiling

_Array = npt.NDArray

#: The rounding allowed for, in units of the last place of a row's terms.
_ULPS = 16.0
#: Newton steps for the best mean rate at a ``c``
_STEPS = 60
#: A step that gains no more than this ends the search
_NEAR = 1e-5
#: How many ``c`` to give up at
_MOST_POINTS = 3000


def _phi(y: _Array) -> _Array:
    """``(1 - exp(-y)) / y``, 1 at 0."""
    v = np.where(y > 0, y, 1.0)
    return np.where(y > 0, -np.expm1(-v) / v, 1.0)


class _Rows:
    """Failures at known ages, running units, and ranges of ages (from 0 for
    a unit found failed), with their weights."""

    def __init__(self, start: _Array, end: _Array, n: _Array) -> None:
        exact, running = start == end, np.isposinf(end)
        between = ~(exact | running)
        self.n = float(np.sum(n))
        self.failures = float(np.sum(n[~running]))

        def grouped(x: _Array, n: _Array) -> "tuple[_Array, _Array]":
            values, of = np.unique(x, return_inverse=True)
            return values, np.bincount(of, n, minlength=values.size)

        self.x, self.n_x = grouped(end[exact], n[exact])
        self.r, self.n_r = grouped(start[running], n[running])
        self.low, self.high = np.maximum(start[between], 0.0), end[between]
        self.n_between = np.asarray(n[between], dtype=float)
        ages = np.concatenate([self.x, self.r, self.low, self.high])
        #: The best log mean rate found at each c
        self.found: "dict[float, float]" = {}
        # (somewhere to look first: two stages in the mean age)
        self.first = float(np.log(2.0 / np.mean(ages[ages > 0])))

    # -- at given c and log mu ----------------------------------------------

    @staticmethod
    def _parts(c: _Array, s: _Array, x: _Array) -> tuple:
        """At each ``c`` and log mean rate, for the ages ``x`` (above 0): the
        logs of the density and of the chance of outliving them, and the
        first and second derivatives in ``s`` of the first."""
        z = np.exp(s)[:, None] * x
        slow = z * (1.0 - c)[:, None]
        y = 2.0 * c[:, None] * z
        shape = _phi(y)
        log_f = 2.0 * s[:, None] + (np.log1p(-c) + np.log1p(c))[:, None]
        log_f = log_f - slow + np.log(x) + np.log(shape)
        log_s = -slow + np.log(0.5 * (1.0 + np.exp(-y)) + z * shape)
        # (the slope of log(phi) in log(y) is y / (e^y - 1) - 1)
        with np.errstate(over="ignore", invalid="ignore"):
            D = np.where(y > 0, y / np.expm1(np.where(y > 0, y, 1.0)), 1.0)
        first = 1.0 - slow + D
        second = -slow + D * (1.0 - 1.0 / shape)
        return log_f, log_s, first, second, slow

    def at(
        self, c: _Array, s: _Array
    ) -> tuple[_Array, _Array, _Array, _Array]:
        """The log-likelihood at each ``c`` and log mean rate, its slope and
        second derivative in the second, and what rounding can take from
        it."""
        value, slope, second, off = np.zeros((4, c.size))
        if self.x.size:
            log_f, _, first, bend, slow = self._parts(c, s, self.x)
            value += log_f @ self.n_x
            slope += first @ self.n_x
            second += bend @ self.n_x
            size = np.abs(log_f) + slow + np.abs(np.log(self.x))
            off += (size + 2.0 * np.abs(s)[:, None] + 1.0) @ self.n_x
        if self.r.size:
            log_f, log_s, first, _, slow = self._parts(c, s, self.r)
            # (S falls by x f for each unit of s)
            u = self.r * np.exp(log_f - log_s)
            value += log_s @ self.n_r
            slope -= u @ self.n_r
            second -= (u * first + u * u) @ self.n_r
            off += (1.0 + slow) @ self.n_r
        if self.high.size:
            ends = []
            for x in (self.low, self.high):
                # (nothing changes at an age of 0)
                known = x > 0
                log_f, log_s, first, _, slow = self._parts(
                    c, s, np.where(known, x, 1.0)
                )
                fall = np.where(known, x * np.exp(log_f), 0.0)
                alive = np.where(known, np.exp(log_s), 1.0)
                ends.append((alive, fall, fall * first, slow * known))
            (S0, a0, b0, _), (S1, a1, b1, slow) = ends
            chance = S0 - S1
            u = (a1 - a0) / chance
            n = self.n_between
            value += np.log(np.maximum(chance, 0.0)) @ n
            slope += u @ n
            second += ((b1 - b0) / chance - u * u) @ n
            off += ((1.0 + slow) * (1.0 + S0 / chance)) @ n
        return value, slope, second, _ULPS * np.finfo(float).eps * off

    # -- the profile ---------------------------------------------------------

    def profile(self, c: _Array) -> _Array:
        """The highest log-likelihood at each ``c``, from above."""
        c = np.asarray(c, dtype=float)
        if self.found:
            at = np.array(sorted(self.found))
            s = np.interp(c, at, [self.found[v] for v in at.tolist()])
        else:
            s = np.full(c.size, self.first)
        live = np.arange(c.size)
        for _ in range(_STEPS):
            _, slope, second, _ = self.at(c[live], s[live])
            step = np.where(second < 0, -slope / second, np.sign(slope))
            step = np.clip(np.nan_to_num(step), -1.0, 1.0)
            s[live] += step
            # (twice what is left to gain; the step after it leaves the
            # square of that)
            live = live[~(np.abs(slope * step) < _NEAR)]
            if not live.size:
                break
        for v, best in zip(c.tolist(), s.tolist()):
            self.found[v] = best
        return self._above(c, s)

    def _above(self, c: _Array, s: _Array) -> _Array:
        """A ceiling over every mean rate from near the best one, ``s``: the
        log-likelihood is below its tangent there, as far as a point on the
        other side of the top, beyond which it falls."""
        value, slope, second, off = self.at(c, s)
        aside = 2.0 * np.abs(slope / second) + 1e-5 / np.sqrt(-second)
        way = np.where(slope >= 0, 1.0, -1.0)
        _, across, _, off_across = self.at(c, s + way * aside)
        top = value + off + np.abs(slope) * aside
        sure = (across * way <= 0) & np.isfinite(top + off_across)
        return np.where(sure, top, np.inf)

    def bend(self, c0: _Array, c1: _Array) -> _Array:
        """``K`` over ranges of ``c`` from ``c0`` to ``c1``."""
        fall = (1.0 - c1) * (1.0 + c1)
        return self.failures * 2.0 * (1.0 + c1**2) / fall**2 * (1.0 + 1e-9)

    def exponential(self) -> "tuple[float, float]":
        """The log-likelihood of the best Exponential, from above, and its
        rate."""

        def at(s: float) -> tuple[float, float, float, float]:
            """Its value, slope and second derivative at a log rate, and the
            rounding."""
            rate = np.exp(s)
            x, r = rate * self.x, rate * self.r
            value = float(self.n_x @ (s - x)) - float(self.n_r @ r)
            slope = float(self.n_x @ (1.0 - x)) - float(self.n_r @ r)
            second = -float(self.n_x @ x) - float(self.n_r @ r)
            off = float(self.n_x @ (abs(s) + x + 1.0) + self.n_r @ r)
            if self.high.size:
                low, wide = rate * self.low, rate * (self.high - self.low)
                gone = -np.expm1(-wide)
                odds = wide * np.exp(-wide) / gone
                n = self.n_between
                value += float(n @ (np.log(gone) - low))
                slope += float(n @ (odds - low))
                bend = odds * (1.0 - wide / gone)
                second += float(n @ (bend - low))
                off += float(n @ (1.0 + np.abs(np.log(gone)) + low))
            return value, slope, second, off

        s = self.first
        for _ in range(_STEPS):
            _, slope, second, _ = at(s)
            step = float(np.clip(-slope / second, -1.0, 1.0))
            s += step
            if abs(step) < 1e-10:
                break
        value, slope, second, off = at(s)
        aside = 2.0 * abs(slope / second) + 1e-5 / np.sqrt(-second)
        across = at(s + (aside if slope >= 0 else -aside))[1]
        if not across * slope <= 0:
            return np.inf, float(np.exp(s))
        off *= _ULPS * float(np.finfo(float).eps)
        return value + off + abs(slope) * aside, float(np.exp(s))


def beats_an_exponential(
    start: _Array, end: _Array, n: _Array
) -> "tuple[bool, float, float]":
    """Whether some two rates are found more likely than the best
    Exponential, on ranges of ages from ``start`` to ``end``, some with an
    end and some with a start: then there is a maximum (step 3). With it the
    Exponential's log-likelihood and its rate, which the fit has to beat
    where none is found.

    Examples
    --------
    Found failed between 2.2 and 4.3, and three still running:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric._hypoexponential_maximum import (
    ...     beats_an_exponential,
    ... )
    >>> start = np.array([2.2, 1.5, 3.8, 1.2])
    >>> end = np.array([4.3, np.inf, np.inf, np.inf])
    >>> beats_an_exponential(start, end, np.ones(4))[0]
    True
    """
    rows = _Rows(start, end, n)
    with np.errstate(all="ignore"):
        best, rate = rows.exponential()
        c = np.concatenate(
            [np.linspace(0, 0.9, 19), 1 - np.geomspace(0.05, 1e-3, 12)]
        )
        rows.profile(c)
        s = np.array([rows.found[v] for v in c.tolist()])
        value, _, _, off = rows.at(c, s)
        found = bool(np.any(value - off > best))
    return found, best, rate


def _rows(surv_data: Any) -> "_Rows | None":
    """The rows of a ``SurpyvalData``; ``None`` where some have windows, or
    are not covered."""
    from ._maximum_exists import failure_ranges
    from .distributions.hypoexponential import Hypoexponential

    if np.any(np.asarray(surv_data.tl, dtype=float) > 0) or np.any(
        np.isfinite(np.asarray(surv_data.tr, dtype=float))
    ):
        return None
    rows = failure_ranges(Hypoexponential, surv_data)
    failed = np.isfinite(rows.end)
    # (some unit failed, and some lasted past some age)
    if not np.any(failed) or not np.any(np.isfinite(rows.start)):
        return None
    if np.any(rows.end <= 0):
        return None
    return _Rows(rows.start, rows.end, rows.weight)


def shortfall(surv_data: Any, params: npt.ArrayLike) -> "float | None":
    """How far the log-likelihood at ``params``, the two rates, is below the
    highest at any two, at most; ``None`` where that is not shown to be
    within ``PROVEN_WITHIN``, or for another number of stages.

    Examples
    --------
    >>> from surpyval import Hypoexponential, SurpyvalData
    >>> from surpyval.univariate.parametric._hypoexponential_maximum import (
    ...     shortfall,
    ... )
    >>> data = SurpyvalData([2, 3, 5, 9, 14], c=[0, 0, 0, 0, 1])
    >>> model = Hypoexponential.fit(data, stages=2)
    >>> shortfall(data, model.params) < 1e-6
    True
    >>> print(shortfall(data, [0.1, 0.5]))
    None
    """
    rates = np.asarray(params, dtype=float)
    if rates.size != 2 or not np.all(np.isfinite(rates) & (rates > 0)):
        return None
    rows = _rows(surv_data)
    if rows is None:
        return None
    slow, fast = np.sort(rates)
    c = float((fast - slow) / (fast + slow))
    s = float(np.log(0.5 * slow + 0.5 * fast))
    if not c < 1:
        return None
    with np.errstate(all="ignore"):
        value, _, _, off = rows.at(np.array([c]), np.array([s]))
        fit = float(value[0] - off[0])
        # The least ratio of the rates that can reach the fit
        ratio = -np.expm1(-(fit - rows.exponential()[0]) / rows.n)
        if not (np.isfinite(ratio) and 0 < ratio <= 1):
            return None
        most = (1.0 - ratio * (1 - 1e-9)) / (1.0 + ratio * (1 - 1e-9))
        rows.found[c] = s
        points = np.concatenate(
            [
                _chord_ceiling.points_about(c, 0.0, most),
                1.0 - np.geomspace(1.0 - most, 1.0, 24),
            ]
        )
        points = np.unique(np.clip(points, 0.0, most))
        top = _chord_ceiling.ceiling(
            rows.profile,
            rows.bend,
            points,
            fit + 0.9 * PROVEN_WITHIN,
            _MOST_POINTS,
        )
    return None if top is None else max(top - fit, 0.0)
