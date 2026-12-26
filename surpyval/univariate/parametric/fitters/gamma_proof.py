r"""Proof that a Gamma fitted to any censoring is the maximum, with or without
covariates on its life.

Write ``k`` for the shape, ``r`` for the rate and :math:`v = \log(r / k)`,
minus the log of the mean life: a linear predictor :math:`v = x' c` where
covariates act on the life. A row is the range :math:`(x_1, x_2]` in which its
failure time lies, with the ``y`` below the log of the time.

**1. What is not concave is a function of k alone.** In the coordinates ``k``
and :math:`u = k c` an exact failure at ``x`` adds

.. math::
    A(k) + w - k e^{w / k} - \log x, \quad w = k \log x + x' u, \quad
    A(k) = k \log k - \log \Gamma(k)

and any other row, with the same change of variable from the time to ``w``
(:math:`dw = k \, dx / x`),

.. math::
    \log \int_{x_1}^{x_2} f = A(k) - \log k + \log
    \int_{k \log x_1 + x'u}^{k \log x_2 + x'u} \exp(w - k e^{w / k}) \, dw .

:math:`k e^{w / k}` is the perspective of :math:`e^w`, and so convex in ``w``
and ``k`` together. The ends of the integral are linear in ``(k, u)``. So the
integrand, 0 outside them, is log-concave in ``(w, k, u)``, and so is its
integral over ``w`` (Prekopa 1973): the last term is concave. An end at 0 or
infinity is one that is not there. With the weight ``n`` of all rows and
``m`` of the censored ones the log-likelihood is therefore

.. math:: L(k, u) = Q(k, u) + n A(k) - m \log k, \quad Q \text{ concave}.

**2. Where the known part is concave.** Its second derivative is
:math:`(m - n s(k)) / k^2` with :math:`s(k) = k^2 \psi'(k) - k`. From
:math:`\psi'(k) = \int_0^\infty e^{-k t} t / (1 - e^{-t}) \, dt`,

.. math::
    s(k) = \int_0^\infty e^{-z} z \, h(z / k) \, dz, \quad
    h(t) = \frac{1}{1 - e^{-t}} - \frac{1}{t},

and ``h`` rises from 1/2 at 0 to 1. So ``s`` falls from 1, next to a shape of
0, to 1/2. *With at least as many exact failures as censored rows, by weight,*
:math:`m \le n / 2`, *the log-likelihood is concave* in ``(k, u)``, and tangent
planes prove a fit (``utils.maximum_proof``). With fewer it is concave for
shapes up to the ``k*`` at which :math:`s(k^*) = m / n`, and beyond it the
known part is convex.

**3. A ceiling over the shape** (:func:`above_the_fit`), for fewer. Let
``P(k)`` be the highest log-likelihood at the shape ``k``, over every ``c``.
The highest value over ``u`` of a function concave in ``(k, u)`` is concave in
``k``. So

- on :math:`(0, k^*]` ``P`` is concave;
- everywhere :math:`q(k) = P(k) - H(k)` is, with :math:`H(k) = n (A(k) - k) -
  m \log k` the known part (a linear term is no matter), which is convex and
  falls on :math:`[k^*, \infty)`: its slope there rises to 0.

A concave function is below the line through its values at two shapes, beyond
them on either side. So its values at a grid of shapes bound it between any
two neighbours, by the lines from the two on the left and from the two on the
right. Beyond ``k*`` what bounds ``P`` there is the lower of two lines plus a
convex function: it is highest at an end, or where the lines cross. Below
``k*`` it is the lower of the lines. Beyond the last shape ``K`` the line has
to fall or be level, and as ``H`` falls the bound is highest at ``K``. Below
the first shape: ``P`` is concave there, and falls towards 0 as soon as the
line through two shapes on the way does. (With no exact failure ``k*`` is 0 and
``H`` tends to 0 there: the bound is highest at 0 or at the first shape.) A
gap between two shapes in which the ceiling is above the fit is halved. Before
the first shape and beyond the last it has to be *below* the fit: then ``P``
has its highest value between the two, at a member, and there is a best one.

**4. At one shape** the log-likelihood is concave in ``c`` (the log of a Gamma
age has a log-concave density), and ``P(k)`` is bounded from below by its value
at any ``c``, and from above by that value and what the slope ``g`` there can
still add. Where every row's ``v`` has moved by at most ``d``, each row's
second derivative in ``v`` has a least size ``W`` (:func:`_least_bends`), and
together they give a matrix :math:`M = \sum n W x x'`. The rise is then at most
:math:`g' M^{-1} g / 2`, if the ``c`` in :math:`(c - c_0)' M (c - c_0) \le 4 g'
M^{-1} g` keep every row within ``d``: on its edge the bound is back at the
value it started from, and a concave function is lower still beyond. ``M`` has
to be well away from singular. Without covariates the exact failures do, or a
second point with a slope of the other sign: nothing is above the tangent at
the first between the two.

The sums carry a bound on their rounding (:data:`_ROUNDING` of each term),
which is added to every ceiling and taken from every value it is compared with.
Many different ages are summed in a few hundred groups, each by a Taylor sum
with a bound on what it leaves out (:func:`_add_grouped`).

*Where it stops.* A fit makes the proof within a limit of work, about a fifth
of its own time: enough for tens of thousands of units with an age each, but
some samples of thousands that were all inspected once are left to
:func:`gap`. Rounding can use up the 1e-6 for failures known to a millionth of
their age, and at shapes above some 1e6.

*Not covered:* rows seen through windows, whose probabilities divide the
likelihood, and a known hazard ratio.

The theorems and their proofs are in ``docs/proofs/gamma_beta_gompertz.rst``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.maximum_proof import not_below_rounding

_Array = npt.NDArray

#: The most that the log of a tail is rounded by, as a share of its size or of
#: 1, whichever is more (measured against 40 digits: 1e-14).
_ROUNDING = 1e-13

#: A few last places
_LAST = 8.0 * float(np.finfo(float).eps)

#: What is allowed above the fit, of the 1e-6 that a proof may leave
_ALLOWED = 8e-7

#: The most tails that the proof of one fit takes, about a fifth of the
#: time of the fit (some 0.2 microseconds each)
AT_A_FIT = 45_000

#: The same for a regression, whose fit takes some five times as long
AT_A_REGRESSION = 150_000

#: The most shapes looked at
_MOST_SHAPES = 1500

#: The first shapes: their distance from the fit in logs grows by this much
#: at a time at most
_GROWTH = 2.2


def known_part(k: _Array) -> _Array:
    """``k log k - k - log Gamma(k)``, by Stirling's series where the terms
    would cancel."""
    k = np.asarray(k, dtype=float)
    far = k > 20.0
    near = np.where(far, 1.0, k)
    i = 1.0 / np.where(far, k, 1.0)
    i2 = i * i
    series = i * (
        1 / 12 - i2 * (1 / 360 - i2 * (1 / 1260 - i2 * (1 / 1680 - i2 / 1188)))
    )
    return np.where(
        far,
        -0.5 * np.log(2.0 * np.pi * i) - series,
        near * np.log(near) - near - special.gammaln(near),
    )


def turning_shape(exact: float, censored: float) -> float:
    """``k*``: the shape up to which ``n A(k) - m log k`` is concave, with
    the weight ``exact`` of the failures at known ages and that of the
    ``censored`` rows; rounded down.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.gamma_proof import (
    ...     turning_shape,
    ... )
    >>> turning_shape(5, 5), turning_shape(0, 5)
    (inf, 0.0)
    >>> round(turning_shape(2, 3), 6)
    1.556452
    """
    if censored <= exact:
        return np.inf
    share = censored / (censored + exact)
    if exact <= 0 or share >= 1.0:
        return 0.0

    def over(k: float) -> bool:
        # (k^2 trigamma(k) - k, whose digits cancel for a large k)
        if k > 1e4:
            return 0.5 + 1.0 / (6.0 * k) > share
        return k * k * float(special.polygamma(1, k)) - k > share

    low, high = 1e-300, 1.0
    if not over(1e-12):
        return 0.0
    low = 1e-12
    while over(high):
        low, high = high, high * 4.0
        if high > 1e12:
            return low
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if over(middle) else (low, middle)
    return low * (1.0 - 1e-6)


def _far(t: _Array) -> _Array:
    """``e^t - 1 - t``."""
    small = np.abs(t) < 1e-2
    series = (
        0.5 * t * t * (1 + t / 3 * (1 + t / 4 * (1 + t / 5 * (1 + t / 6))))
    )
    return np.where(small, series, np.expm1(t) - t)


class Rows(NamedTuple):
    """The rows of a fit, in the log of the time (about any origin), with
    their weights and designs: one line of ``X`` for each, a column of ones
    where there are no covariates."""

    exact: _Array
    n_exact: _Array
    X_exact: _Array
    right: _Array
    n_right: _Array
    X_right: _Array
    left: _Array
    n_left: _Array
    X_left: _Array
    low: _Array
    high: _Array
    n_between: _Array
    X_between: _Array
    #: Running units and those found failed whose ages were grouped
    late: "Grouped | None" = None
    early: "Grouped | None" = None
    #: The rows before that, for the shapes at which the groups leave out too
    #: much, by how high the log-likelihood is at the fit (until that is
    #: known, as at the fit)
    whole: "Rows | None" = None
    level: float = -np.inf

    def grouped(self, shape: float) -> "Rows":
        """The same rows with many different ages grouped (no covariates),
        in groups narrow beside the spread of a law of the ``shape``."""
        widest = 0.04 * max(shape, 1.0) ** -0.5
        rows = self._replace(whole=self)
        none, lines = np.zeros(0), np.zeros((0, 1))
        if rows.right.size > _GROUPED_FROM:
            late = _group(rows.right, rows.n_right, widest)
            rows = rows._replace(
                right=none, n_right=none, X_right=lines, late=late
            )
        if rows.left.size > _GROUPED_FROM:
            early = _group(rows.left, rows.n_left, widest)
            rows = rows._replace(
                left=none, n_left=none, X_left=lines, early=early
            )
        return self if rows.late is None and rows.early is None else rows

    @property
    def weight(self) -> "tuple[float, float]":
        """Of the exact failures, and of the censored rows."""
        counts = [self.n_right, self.n_left, self.n_between]
        counts += [g.powers[0] for g in (self.late, self.early) if g]
        return float(np.sum(self.n_exact)), float(
            sum(np.sum(n) for n in counts)
        )

    @property
    def tails(self) -> int:
        """How many tails one shape takes."""
        groups = [g.middle.size for g in (self.late, self.early) if g]
        ages = self.right.size + self.left.size + 2 * self.low.size
        return ages + sum(groups)

    def look(self, k: _Array, c: _Array) -> "At":
        """The log-likelihood at the shapes ``k``, each with its ``c``."""
        at = _evaluate(self, k, c)
        if self.whole is None:
            return at
        below = self.level - at.value
        rough = ~(at.rounding <= np.maximum(2e-9, 1e-4 * below))
        if not np.any(rough):
            return at
        exact = _evaluate(self.whole, k[rough], c[rough])
        for mine, other in zip(at[:6], exact[:6]):
            mine[rough] = other
        tails = self.whole.tails * int(np.sum(rough))
        return at._replace(more=-(-tails // max(self.tails, 1)))

    def could_add(self, at: "At") -> _Array:
        """The most that any other ``c`` adds to it (:func:`_could_add`)."""
        return _could_add(self, at)

    def within(self, k: _Array, c: _Array) -> _Array:
        """``c`` kept to the values it can have: any."""
        return c

    def longest(self, k: _Array) -> _Array:
        """The longest step in ``c``: at a small shape the log of an age is
        spread by 1 over the shape."""
        return 2.0 * np.maximum(1.0 / k, 0.5)


def rows_of(
    data: Any,
    design: "_Array | None" = None,
    shift: "_Array | None" = None,
) -> Rows:
    """The rows of ``data`` (a ``SurpyvalData``), with a line of the
    ``design`` for each row of it, and what is known to add to each one's
    ``v``."""
    n_rows = len(data.c)
    X = np.ones((n_rows, 1)) if design is None else np.asarray(design)
    more = np.zeros(n_rows) if shift is None else np.asarray(shift)

    def kind(name: str, *times: Any) -> list:
        n = np.asarray(getattr(data, "n_" + name), dtype=float)
        mask = getattr(data, "mask_" + name)
        logs = [np.log(np.asarray(x, dtype=float)) + more[mask] for x in times]
        lines = X[mask]
        if design is None and n.size > 1:
            # Equal ages once
            at, where = np.unique(np.array(logs), axis=1, return_inverse=True)
            n = np.bincount(where.ravel(), weights=n)
            logs, lines = list(at), np.ones((n.size, 1))
        # A unit running at age 0, and an interval from 0 with no end, say
        # nothing: their chance is 1
        says = np.ones(n.size, dtype=bool)
        if name == "r":
            says = logs[0] > -np.inf
        elif name == "i":
            says = (logs[0] > -np.inf) | (logs[1] < np.inf)
        counts = (n > 0) & says
        return [v[counts] for v in (*logs, n, lines)]

    with np.errstate(divide="ignore"):
        rows = Rows(
            *kind("o", data.x_o),
            *kind("r", data.x_r),
            *kind("l", data.x_l),
            *kind("i", data.x_il, data.x_ir),
        )
    last = np.isposinf(rows.high)
    if np.any(last):
        # An interval with no end is a unit still running at its start
        n, lines = rows.n_between, rows.X_between
        rows = rows._replace(
            right=np.concatenate([rows.right, rows.low[last]]),
            n_right=np.concatenate([rows.n_right, n[last]]),
            X_right=np.concatenate([rows.X_right, lines[last]]),
            low=rows.low[~last],
            high=rows.high[~last],
            n_between=n[~last],
            X_between=lines[~last],
        )
    first = np.isneginf(rows.low)
    if not np.any(first):
        return rows
    # An interval from 0 is a unit found failed by its end
    n, lines = rows.n_between, rows.X_between
    return rows._replace(
        left=np.concatenate([rows.left, rows.high[first]]),
        n_left=np.concatenate([rows.n_left, n[first]]),
        X_left=np.concatenate([rows.X_left, lines[first]]),
        low=rows.low[~first],
        high=rows.high[~first],
        n_between=n[~first],
        X_between=lines[~first],
    )


#: The terms of the Taylor sum of a group of ages (:class:`Grouped`)
_TERMS = 9

#: More different ages than this, running or found failed, are grouped
_GROUPED_FROM = 130


class Grouped(NamedTuple):
    """Running units, or units found failed, by groups of close ages, without
    covariates: for each its middle (in the log of the age), half its width,
    and the sums of the weights times the powers of the distance from the
    middle, the last of its size."""

    middle: _Array
    half: _Array
    powers: _Array
    last: _Array


def _group(y: _Array, n: _Array, widest: float) -> Grouped:
    """The ages ``y`` in a hundred groups of one width or more, none wider
    than ``widest``, and more for the far ones."""
    low, high = np.quantile(y, [0.02, 0.98])
    width = max(min(float(high - low) / 100.0, widest), 1e-12)
    where = np.unique(np.floor((y - low) / width), return_inverse=True)[1]
    count = int(np.max(where)) + 1
    least, most = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(least, where, y)
    np.maximum.at(most, where, y)
    middle = 0.5 * (least + most)
    off = y - middle[where]
    powers = np.array(
        [np.bincount(where, n * off**m, count) for m in range(_TERMS)]
    )
    last = np.bincount(where, n * np.abs(off) ** _TERMS, count)
    return Grouped(middle, 0.5 * (most - least) + 1e-15, powers, last)


def _derivatives(a: Any, rho: Any, z: Any, side: float) -> list:
    """``a`` and its derivatives in ``v`` up to the one of order ``_TERMS -
    1``, by ``a' = a (rho + side a)`` and ``rho' = -z = -z'``."""
    out = [a]
    for m in range(_TERMS - 1):
        total = 0.0
        for j in range(m + 1):
            other = (rho if m == j else -z) + side * out[m - j]
            total = total + special.comb(m, j, exact=True) * out[j] * other
        out.append(total)
    return out


def _add_grouped(total: Any, group: Grouped, c: _Array, upper: bool) -> None:
    r"""Add the rows of ``group`` to ``total`` (a ``_Sum``), from one tail
    each.

    The log ``l`` of a tail at an age a distance ``d`` from the middle is its
    Taylor sum there and a rest of at most :math:`|d|^M / M!` times the most
    that the derivative of order :math:`M` is in between. With ``a`` the size
    of its slope and :math:`\rho = k - z`, :math:`a' = a (\rho + a)` for a
    unit running and :math:`a (\rho - a)` for one found failed, so that every
    derivative is a polynomial in ``a``, ``rho`` and ``z``. The same recursion
    in upper bounds of their sizes bounds the derivatives over the group. In
    it ``z`` is at most its value at the end; and :math:`0 \le \rho + a \le
    \max(k, 1)` for a unit running, :math:`0 \le a - \rho \le z` for one
    found failed (the log of a tail is concave, and :math:`a \le z + \max(1 -
    k, 0)`, :math:`a \le k`), so ``a`` is at most its value at the middle times
    the exponential of that bound times half the width."""
    k = total.k[:, None]
    t = c + group.middle
    chance, density = _tail(k, t, upper)
    a, z = np.exp(density - chance), k * np.exp(t)
    side = 1.0 if upper else -1.0
    slopes = _derivatives(a, k - z, z, side)
    # l itself, then its derivatives
    series = [chance] + [-side * s for s in slopes]
    end = z * np.exp(group.half)
    rate = np.maximum(k, 1.0) if upper else end
    size = a * np.exp(group.half * rate)
    # The recursion in sizes, with the bound of rho + side a itself
    tops = [size]
    for m in range(_TERMS - 1):
        grown = 0.0
        for j in range(m + 1):
            other = rate if m == j else end + tops[m - j]
            grown = grown + special.comb(m, j, exact=True) * tops[j] * other
        tops.append(grown)
    factorial = special.factorial(np.arange(_TERMS + 1))
    value = slope = curve = 0.0
    for m in range(_TERMS):
        power = group.powers[m] / factorial[m]
        value = value + series[m] @ power
        slope = slope + series[m + 1] @ power
        if m + 2 <= _TERMS:
            curve = curve + series[m + 2] @ power
    n = group.powers[0]
    left_out = tops[-1] @ (group.last / factorial[_TERMS])
    # (the slope's rest without its last term is bounded by the same
    # derivative and one power less, an even one, and so is that term)
    wide = group.powers[_TERMS - 1] / factorial[_TERMS - 1]
    slope_out = 2.0 * (tops[-1] @ wide)
    # What rounding has in the terms: the size of each as a sum of products
    # that are all taken as positive, times the share by which a product of up
    # to m of the slopes ``a`` can be off, with ``z`` and ``rho`` a few last
    # places and the distance of ``v + y`` off
    off = _LAST * (total.size_c + total.farthest)
    logs = np.maximum(np.abs(chance), 1.0)
    share = _ROUNDING * (logs + np.maximum(np.abs(density), 1.0))
    share = share + (k + z + a) * off
    sizes = [a]
    for m in range(_TERMS - 1):
        grown = 0.0
        for j in range(m + 1):
            other = sizes[m - j] + (k + z if m == j else z)
            grown = grown + special.comb(m, j, exact=True) * sizes[j] * other
        sizes.append(grown)
    noise = noise_of_slope = 0.0
    for m in range(_TERMS):
        power = group.half**m / factorial[m]
        if m:
            noise = noise + (m + 1) * sizes[m - 1] * power
        noise_of_slope = noise_of_slope + (m + 2) * sizes[m] * power
    rounding = (_ROUNDING * logs + a * off + share * noise) @ n + left_out
    loose = (share * noise_of_slope) @ n + slope_out
    total.value += value
    total.rounding += rounding
    total.slope[:, 0] += slope
    total.slope_rounding[:, 0] += loose
    total.curve[:, 0, 0] += curve


class At(NamedTuple):
    """The log-likelihood at a number of shapes and ``c``, one of each."""

    value: _Array
    #: The most that rounding has in it
    rounding: _Array
    slope: _Array
    #: The most that rounding has in each slope
    slope_rounding: _Array
    curve: _Array
    #: The part of ``-curve`` that the exact failures have; with covariates,
    #: what ``-curve`` is at least while no row's ``v`` moves by more than
    #: ``move``
    own: _Array
    #: Work beside one look at each, in looks
    more: int = 0
    move: "_Array | None" = None


#: An age, times the rate, below which the chance of an earlier failure is the
#: first term of its series, ``z^k / Gamma(k + 1)``, to a share ``z`` of it
_FIRST_TERM = 1e-30


def _tail(k: _Array, t: _Array, upper: bool) -> "tuple[_Array, _Array]":
    """For each shape (a line) the logs of the chance above ``k e^t``, or
    below it, and of the density there of the log time."""
    from surpyval.univariate.parametric.distributions.gamma import Gamma

    shapes = np.broadcast_to(k, t.shape)
    z = shapes * np.exp(t)
    log = Gamma.log_sf if upper else Gamma.log_ff
    tail = np.asarray(log(z.ravel(), shapes.ravel(), 1.0)).reshape(t.shape)
    early = z < _FIRST_TERM
    if np.any(early):
        # (z itself can be too small for a number, next to a shape of 0)
        below = np.minimum(
            k * (np.log(k) + t) - special.gammaln(k + 1.0), -1e-300
        )
        if upper:
            below = np.log(-np.expm1(below))
        tail = np.where(early, below, tail)
    return tail, known_part(k) - k * _far(t)


class _Sum:
    """The log-likelihood as the rows are added up (:class:`At`)."""

    def __init__(self, rows: Rows, k: _Array, c: _Array) -> None:
        size, d = c.shape
        self.value = np.zeros(size)
        self.rounding = np.zeros(size)
        self.slope = np.zeros((size, d))
        self.slope_rounding = np.zeros((size, d))
        self.curve = np.zeros((size, d, d))
        ages = [rows.exact, rows.right, rows.left, rows.low, rows.high]
        ages += [g.middle for g in (rows.late, rows.early) if g]
        self.farthest = 1.0 + max(
            (float(np.max(np.abs(y))) for y in ages if y.size), default=0.0
        )
        self.size_c = np.max(np.abs(c), axis=1)[:, None]
        self.k = k

    def add(
        self,
        X: _Array,
        n: _Array,
        log: _Array,
        ends: "tuple[tuple[_Array, _Array, _Array], ...]",
        curve: _Array,
        care: "_Array | None" = None,
    ) -> None:
        """Rows of weight ``n`` with the terms ``log``, each rounded by at
        most ``care`` (by default its size, or 1) times :data:`_ROUNDING`.
        Each of the ``ends`` of their ranges has its part in the slope in
        ``v``, that part's own logarithmic slope, and the log of the density
        that it came from; ``curve`` is the second derivative."""
        if care is None:
            care = np.maximum(np.abs(log), 1.0)
        # How far v + y, a sum, can be from what it stands for
        off = _LAST * (self.size_c * np.sum(np.abs(X), axis=1) + self.farthest)
        slope = np.zeros_like(log)
        moved = np.zeros_like(log)
        loose = np.zeros_like(log)
        for part, bends, density in ends:
            slope = slope + part
            moved = moved + np.abs(part) * off
            loose = loose + np.abs(part) * (
                _ROUNDING * (np.maximum(np.abs(density), 1.0) + care)
                + np.abs(bends) * off
            )
        self.value += log @ n
        self.rounding += (care * _ROUNDING + moved) @ n
        self.slope += (slope * n) @ X
        self.slope_rounding += (loose * n) @ np.abs(X)
        self.curve += _squares(X, curve * n)


class _Bends(NamedTuple):
    """The rows of one kind as :func:`_least_bends` needs them."""

    kind: str
    X: _Array
    n: _Array
    #: The age times the rate (the later one of an interval), the size of the
    #: slope in ``v``, and what multiplies it in the second derivative (for an
    #: interval, all of that)
    z: _Array
    a: _Array
    q: _Array
    #: The most that rounding has in ``a``, as a share, and in ``q``
    loose: _Array
    loose_q: _Array
    #: How wide an interval is, in ``z``
    wide: "_Array | float" = 0.0


def _least_bends(row: _Bends, k: _Array, d: _Array) -> _Array:
    r"""The least size of the second derivatives of the rows in ``v`` wherever
    it has moved by at most ``d``, at the shapes ``k``. Here ``U`` is a Gamma
    of shape ``k`` and rate 1, and :math:`z = k e^{v + y}`.

    - *Failed at a known age:* ``z``, at least :math:`z e^{-d}`.
    - *Running:* ``a q``, with ``a`` the density of the log age over the
      chance of a later failure and :math:`q = a + k - z = E(U - z | U > z)`,
      the mean life left (by parts). :math:`a' = a q`, and ``q`` goes one way
      from ``k`` to 1, as the hazard of a Gamma does. So ``a`` is at least
      :math:`a e^{-d \max(k, 1)}`. From :math:`q' = a q - z`, ``q`` is at least
      :math:`q - z (e^d - 1)` and 1 where it falls (``k`` above 1), and
      :math:`q e^{-d a}` and ``k`` where it rises.
    - *Found failed:* ``a q``, with ``a`` the density over the chance of an
      earlier failure and :math:`q = a + z - k = E(z - U | U < z)`, between 0
      and ``z``; it rises, as the chance is log-concave in the age. From
      :math:`a' = -a q` and :math:`q' = z - a q`, ``a`` is at least :math:`a
      e^{-d z e^d}` and ``q`` at least :math:`q - z (1 - e^{-d})`.
    - *Found failed within an interval:* :math:`W = E(U) - V`, with ``V`` the
      variance of ``U`` given that it is in the interval. Its derivative is
      :math:`W - 2 V + \kappa`, with :math:`\kappa` the third central moment.
      With ``w`` the most that the interval is wide, in ``z``, :math:`V \le
      w^2 / 4` and :math:`|\kappa| \le w V`. So ``W`` falls either way by at
      most itself and :math:`C = (2 + w) w^2 / 4` a unit of ``v``, and is at
      least :math:`W e^{-d} - C (1 - e^{-d})`.
    """
    less = -np.expm1(-d)
    if row.kind == "exact":
        return row.z * (1.0 - row.loose) * (1.0 - less)
    a = row.a * (1.0 - row.loose)
    q = row.q - row.loose_q
    if row.kind == "right":
        falls = np.maximum(q - row.z * np.expm1(d), 1.0)
        rises = np.maximum(q * np.exp(-d * row.a), k)
        q = np.where(k >= 1.0, falls, rises)
        # (not above what it is here)
        q = np.minimum(q, np.maximum(row.q, 0.0))
        out = a * np.exp(-d * np.maximum(k, 1.0)) * q
    elif row.kind == "left":
        out = a * np.exp(-d * row.z * np.exp(d)) * (q - row.z * less)
    else:
        w = row.wide * np.exp(d)
        out = q * (1.0 - less) - 0.25 * w * w * (2.0 + w) * less
    return np.where(np.isfinite(out), np.maximum(out, 0.0), 0.0)


def _far_enough(total: _Sum, kinds: "list[_Bends]") -> _Array:
    """For each shape how far a ``v`` can move in the bound on the rise: a
    little more than it would with the second derivatives as they are."""
    out = np.full(len(total.value), _MOVE)
    for j in range(out.size):
        root = _root(-total.curve[j])
        if root is None:
            continue
        g = np.abs(root @ total.slope[j])
        g = g + np.abs(root) @ total.slope_rounding[j]
        reach = max(
            float(np.max(np.sum((row.X @ root.T) ** 2, axis=1)))
            for row in kinds
        )
        out[j] = np.clip(2.5 * np.sqrt((g @ g) * reach), 1e-9, _MOVE)
    return out


#: The least pivot of a matrix that is told from a singular one, as a share of
#: its diagonal
_PIVOT = 1e-8


def _root(M: _Array) -> "_Array | None":
    """``R`` with ``R' R`` the inverse of ``M``; ``None`` where ``M`` is
    singular, or could be but for rounding."""
    try:
        factor = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.diag(factor) ** 2 > _PIVOT * np.diag(M)):
        return None
    return np.linalg.inv(factor)


def _evaluate(rows: Rows, k: _Array, c: _Array) -> At:
    """The log-likelihood (less the logs of the exact failures' ages, which
    are the same at every parameter value) and its derivatives in ``c``."""
    k1 = k[:, None]
    total = _Sum(rows, k, c)
    own = np.zeros_like(total.curve)
    several = c.shape[1] > 1
    kinds: "list[_Bends]" = []

    def off(X: _Array) -> _Array:
        """The most that rounding has in ``v + y``."""
        size = total.size_c * np.sum(np.abs(X), axis=1)
        return _LAST * (size + total.farthest)

    def tail(t: _Array, upper: bool) -> "tuple[_Array, _Array]":
        return _tail(k1, t, upper)

    def end(density: _Array, chance: _Array, t: _Array, sign: float) -> Any:
        """The density of the log age over the chance of the range, at one
        end of it, for :meth:`_Sum.add`."""
        part = sign * np.exp(density - chance)
        return part, -k1 * np.expm1(t), density

    if rows.exact.size:
        t = c @ rows.X_exact.T + rows.exact
        z = k1 * np.exp(t)
        log = known_part(k)[:, None] - k1 * _far(t)
        one = np.ones_like(z)
        parts = ((k1 * one, 0.0 * one, one), (-z, one, one))
        total.add(rows.X_exact, rows.n_exact, log, parts, -z)
        own = -total.curve
        if several:
            X = rows.X_exact
            kinds.append(
                _Bends("exact", X, rows.n_exact, z, z, one, 2 * off(X), 0 * z)
            )
    for y, n, X, upper in (
        (rows.right, rows.n_right, rows.X_right, True),
        (rows.left, rows.n_left, rows.X_left, False),
    ):
        if y.size:
            t = c @ X.T + y
            chance, density = tail(t, upper)
            only = end(density, chance, t, -1.0 if upper else 1.0)
            a, rise = only[0], only[1]
            total.add(X, n, chance, (only,), a * (rise - a))
            if several:
                z, a, moved = k1 * np.exp(t), np.abs(a), off(X)
                logs = 2.0 + np.abs(chance) + np.abs(density)
                loose = _ROUNDING * logs + np.abs(rise) * moved
                q = a + rise if upper else a - rise
                loose_q = a * loose + (z + k1 + a) * (moved + _LAST)
                kinds.append(
                    _Bends(
                        *("right" if upper else "left", X, n),
                        *(z, a, q, loose, loose_q),
                    )
                )
    for group, upper in ((rows.late, True), (rows.early, False)):
        if group is not None:
            _add_grouped(total, group, c, upper)
    if rows.low.size:
        first = c @ rows.X_between.T + rows.low
        last = first + (rows.high - rows.low)
        below_1, density_1 = tail(first, False)
        above_1 = tail(first, True)[0]
        below_2, density_2 = tail(last, False)
        above_2 = tail(last, True)[0]
        # From the smaller tail
        upper_ = above_1 < below_2
        near = np.where(upper_, above_1, below_2)
        beyond = np.where(upper_, above_2, below_1) - near
        rest = -np.expm1(np.minimum(beyond, -1e-300))
        chance = near + np.log(rest)
        care = 3.0 * np.maximum(np.abs(near), 1.0) / rest
        one_, two = (
            end(density_1, chance, first, -1.0),
            end(density_2, chance, last, 1.0),
        )
        slope = one_[0] + two[0]
        bend = one_[0] * one_[1] + two[0] * two[1] - slope * slope
        total.add(
            rows.X_between, rows.n_between, chance, (one_, two), bend, care
        )
        if several:
            X, moved = rows.X_between, off(rows.X_between)
            z = k1 * np.exp(last)
            loose = 0.0 * z
            for part, rise, density in (one_, two):
                share = _ROUNDING * (1.0 + np.abs(density) + care)
                share = share + np.abs(rise) * moved
                sizes = np.abs(rise) + 2.0 * (np.abs(one_[0]) + two[0])
                loose += np.abs(part) * (
                    share * sizes + (z + k1) * (moved + _LAST)
                )
            wide = z * -np.expm1(rows.low - rows.high) * (1.0 + 1e-9)
            wide = wide + z * _LAST
            kinds.append(
                _Bends(
                    *("between", X, rows.n_between),
                    *(z, 0.0 * z, -bend, 0.0 * z, loose, wide),
                )
            )
    move = None
    if several and kinds:
        move = _far_enough(total, kinds)
        own = np.zeros_like(total.curve)
        for row in kinds:
            own += _squares(
                row.X, _least_bends(row, k1, move[:, None]) * row.n
            )
    return At(
        total.value,
        total.rounding,
        total.slope,
        total.slope_rounding,
        total.curve,
        own,
        0,
        move,
    )


def _squares(X: _Array, weight: _Array) -> _Array:
    """``X' diag(w) X`` for each row ``w`` of ``weight``."""
    if X.shape[1] == 1:
        return (weight @ (X * X))[:, :, None]
    return np.einsum("ji,ia,ib->jab", weight, X, X, optimize=True)


#: The most that a ``v`` may move in the bound on ``P(k)``
_MOVE = 0.5


def _could_add(rows: Rows, at: At) -> _Array:
    """The most that the log-likelihood at each shape is above its value,
    over every ``c``, by the rows' second derivatives; infinite where they do
    not tell."""
    size, d = at.slope.shape
    out = np.full(size, np.inf)
    if d == 1:
        if not rows.exact.size:
            return out
        own = at.own[:, 0, 0] * np.exp(-_MOVE) * (1.0 - 1e-9)
        slope = np.abs(at.slope[:, 0]) + at.slope_rounding[:, 0]
        with np.errstate(all="ignore"):
            moved = 2.0 * slope / own * np.max(np.abs(rows.X_exact))
            rise = 0.5 * slope**2 / own
        # (one that underflowed, to -0.0 at that, says nothing)
        return np.where((own > 0) & (moved <= _MOVE), rise, np.inf)
    if at.move is None:
        return out
    X = np.concatenate(
        [rows.X_exact, rows.X_right, rows.X_left, rows.X_between]
    )
    for j in range(size):
        # (the last digits of M itself, which only scale the answer: what
        # rounding has in the root is that over the least pivot)
        root = _root(at.own[j] * (1.0 - 1e-6))
        if root is None:
            continue
        g = np.abs(root @ at.slope[j]) + np.abs(root) @ at.slope_rounding[j]
        length = float(np.sqrt(g @ g))
        reach = float(np.max(np.sum((X @ root.T) ** 2, axis=1))) ** 0.5
        if 2.0 * length * reach <= at.move[j]:
            out[j] = 0.5 * length**2
    return out


class Best(NamedTuple):
    """Shapes, the ``c`` found for each, and ``P`` between two values."""

    k: _Array
    c: _Array
    least: _Array
    most: _Array
    #: How many points were looked at for them all
    looks: int

    def with_(self, other: "Best") -> "Best":
        joined = [np.concatenate(pair) for pair in zip(self[:4], other[:4])]
        order = np.argsort(joined[0], kind="stable")
        k, c, least, most = (v[order] for v in joined)
        return Best(k, c, least, most, self.looks + other.looks)


#: How far beyond the top the points go, by what the log-likelihood falls
_BEYOND = 2e-9

#: The most Newton steps at one shape
_STEPS = 40


def best_at(rows: Any, k: _Array, c: _Array, fit: float) -> Best:
    """The best ``c`` at each shape, from the guess ``c``, near enough by how
    far the log-likelihood there is below the ``fit``'s. ``rows`` has the
    log-likelihood, concave in ``c`` at each shape: :class:`Rows`, or another
    family's."""
    size, d = c.shape
    c = rows.within(k, c.copy())
    best = c.copy()
    least = np.full(size, -np.inf)
    most = np.full(size, np.inf)
    care = np.zeros(size)
    bracket = _Bracket.none(size) if d == 1 else None
    todo = np.arange(size)
    looks = 0
    longest = rows.longest(k)
    for count in range(_STEPS):
        at = rows.look(k[todo], c[todo])
        looks += todo.size + at.more
        known = np.isfinite(at.value) & np.all(np.isfinite(at.slope), axis=1)
        value = np.where(known, at.value, -np.inf)
        low = np.where(known, at.value - at.rounding, -np.inf)
        better = low > least[todo]
        least[todo] = np.where(better, low, least[todo])
        best[todo] = np.where(better[:, None], c[todo], best[todo])
        care[todo] = np.where(better, at.rounding, care[todo])
        most[todo] = np.fmin(
            most[todo],
            np.where(known, value + rows.could_add(at) + at.rounding, np.inf),
        )
        step = _steps(at, longest[todo])
        to = c[todo] + step
        if bracket is not None:
            # (Newton's own points, but for one in four)
            to, top = bracket.take(
                todo, c[todo, 0], at, known, to[:, 0], count
            )
            most[todo] = np.fmin(most[todo], top)
        enough = 1e-8 + 1e-3 * np.maximum(fit - most[todo], 0.0)
        enough = enough + 4.0 * care[todo]
        keep = (most[todo] - least[todo] > enough) & np.all(
            np.isfinite(to), axis=1
        )
        todo = todo[keep]
        if not todo.size:
            break
        c[todo] = rows.within(k[todo], to[keep])
    # (two bounds that cross are both wrong)
    most = np.where(most >= least, most, np.inf)
    return Best(k, best, least, most, looks)


def held_at(rows: Any, k: _Array, c: _Array) -> Best:
    """:func:`best_at` with a parameter held, where that leaves the one ``c``
    at each shape."""
    at = rows.look(k, c)
    known = np.isfinite(at.value)
    least = np.where(known, at.value - at.rounding, -np.inf)
    most = np.where(known, at.value + at.rounding, np.inf)
    return Best(k, c, least, most, k.size)


class _Bracket(NamedTuple):
    """For each shape, without covariates, the two points nearest to the top
    on either side of it: where, how high (an upper bound) and how steep."""

    at: _Array
    height: _Array
    slope: _Array

    @classmethod
    def none(cls, size: int) -> "_Bracket":
        return cls(
            np.tile([[-np.inf], [np.inf]], size),
            np.zeros((2, size)),
            np.zeros((2, size)),
        )

    def take(
        self,
        js: _Array,
        c: _Array,
        at: At,
        known: _Array,
        to: _Array,
        count: int,
    ) -> "tuple[_Array, _Array]":
        """Take note of the points ``c``; the next ones, ``to`` where that is
        between the two, and the most that the function can be: it is below
        its tangents at both, which cross between them (at one in four of the
        next points, by their ``count``)."""
        g, loose = at.slope[:, 0], at.slope_rounding[:, 0]
        for side, there in (
            (0, known & (g > loose)),
            (1, known & (g < -loose)),
        ):
            j = js[there]
            self.at[side, j] = c[there]
            self.height[side, j] = (at.value + at.rounding)[there]
            self.slope[side, j] = (np.abs(g) + loose)[there]
        (a, b), (va, vb), (ga, gb) = (v[:, js] for v in self)
        width = b - a
        with np.errstate(all="ignore"):
            share = (vb - va + gb * width) / ((ga + gb) * width)
            top = va + ga * width * np.clip(share, 0.0, 1.0)
            # (whichever tangent is lower at either end holds too)
            top = np.fmin(top, np.fmin(va + ga * width, vb + gb * width))
        both = np.isfinite(width)
        top = np.where(both, np.where(width > 0, top, np.fmin(va, vb)), np.inf)
        # (at a point that is not known: towards the last one that is)
        with np.errstate(all="ignore"):
            middle = 0.5 * (a + b)
            near = np.where(np.isfinite(a), a, b)
            lost = near + 0.25 * (c - near)
        inside = np.isfinite(to) & (to > a) & (to < b)
        if count > 2:
            # (still on its way to the first point on the other side, or with
            # far to go between two: Newton's steps are of 1 each where the
            # function falls as an exponential does)
            way = np.sign(to - c) * 2.0 ** (count - 2)
            to = np.where(both | (np.abs(to - c) > np.abs(way)), to, c + way)
            if count % 4 == 2:
                to = np.where(both & (width > 2.0), middle, to)
            inside = np.isfinite(to) & (to > a) & (to < b)
        if count % 4 == 3:
            meet = a + np.clip(share, 0.05, 0.95) * width
            to = np.where(np.isfinite(meet), meet, to)
        nearer = np.where(both, middle, lost)
        return np.where(inside, to, nearer)[:, None], top


def _steps(at: At, longest: _Array) -> _Array:
    """Newton's steps, none longer than ``longest``."""
    H = -at.curve
    with np.errstate(all="ignore"):
        if H.shape[1] == 1:
            # (a little beyond the top, for a slope of the other sign that is
            # more than rounding)
            step = at.slope / H[:, 0]
            step = step + np.copysign(np.sqrt(_BEYOND / H[:, 0]), step)
        else:
            step = np.full_like(at.slope, np.nan)
            for j in range(len(H)):
                try:
                    step[j] = np.linalg.solve(H[j], at.slope[j])
                except np.linalg.LinAlgError:
                    continue
        size = np.max(np.abs(step), axis=1) / longest
        return step / np.maximum(size, 1.0)[:, None]


def under_lines(
    k: _Array,
    js: _Array,
    least: _Array,
    most: _Array,
    ok: _Array,
    add: Any,
) -> _Array:
    """The most that a function can be between the shapes ``k[js]`` and
    ``k[js + 1]``: the sum of ``add``, which is convex there, and one that is
    concave on the shapes ``ok``, where it is between ``least`` and ``most``
    and so below the line through its values at the two shapes on the left,
    and below that through the two on the right."""
    a, b = k[js], k[js + 1]
    before, after = np.maximum(js - 1, 0), np.minimum(js + 2, k.size - 1)
    with np.errstate(all="ignore"):
        up = (most[js] - least[before]) / (a - k[before])
        down = (least[after] - most[js + 1]) / (k[after] - b)
        # A line that there is not, or that says nothing, is infinite
        left = (js >= 1) & ok[before] & ok[js] & np.isfinite(up)
        right = (js + 2 < k.size) & ok[after] & ok[js + 1] & np.isfinite(down)
        left_a = np.where(left, most[js], np.inf)
        left_b = np.where(left, most[js] + up * (b - a), np.inf)
        right_a = np.where(right, most[js + 1] - down * (b - a), np.inf)
        right_b = np.where(right, most[js + 1], np.inf)
        top = np.maximum(
            np.minimum(left_a, right_a) + add(a),
            np.minimum(left_b, right_b) + add(b),
        )
        # Where they cross
        share = (right_a - left_a) / ((right_a - left_a) + (left_b - right_b))
        inner = left & right & (share > 0) & (share < 1)
        share = np.where(inner, share, 0.0)
        at = a + share * (b - a)
        height = np.where(inner, left_a + share * (left_b - left_a), -np.inf)
        return np.maximum(top, height + add(at))


def _ceilings(
    best: Best, exact: float, censored: float, turn: float
) -> "tuple[_Array, tuple[float, float]]":
    """The most that ``P`` can be between each two neighbouring shapes
    (section 3), and before the first and beyond the last."""
    n = exact + censored
    k, low, high = best.k, best.least, best.most

    def known(at: _Array) -> _Array:
        """``H``, and its rounding."""
        return (
            n * known_part(at)
            - censored * np.log(at)
            + 4e-15 * n * (1.0 + np.abs(np.log(at)))
        )

    H = known(k)
    slack = 8e-15 * n * (1.0 + np.abs(np.log(k)))
    q_low, q_high = low - H - slack, high - H + slack
    curved = k >= turn
    out = np.full(k.size - 1, np.inf)
    js = np.nonzero(curved[:-1])[0]
    every = np.ones(k.size, dtype=bool)
    if js.size:
        out[js] = under_lines(k, js, q_low, q_high, every, known)
    flat = k <= turn
    js = np.nonzero(flat[1:])[0]
    if js.size:
        out[js] = under_lines(k, js, low, high, flat, np.zeros_like)
    first = last = np.inf
    if exact <= 0:
        # (H is 0 at a shape of 0)
        slope = (q_low[1] - q_high[0]) / (k[1] - k[0])
        first = max(high[0], q_high[0] - slope * k[0] + 4e-15 * n)
    elif flat[1] and low[1] >= high[0]:
        first = high[0]
    if curved[-1] and q_high[-1] <= q_low[-2]:
        last = high[-1]
    elif turn == np.inf and high[-1] <= low[-2]:
        # (beyond a k* that there is, only a falling q bounds P)
        last = high[-1]
    return out, (float(first), float(last))


def gap(
    data: Any, params: npt.ArrayLike, most: float = np.inf
) -> "float | None":
    """The most that the log-likelihood of a Gamma on ``data`` (a
    ``SurpyvalData``) can be above that at ``params``, its shape and its
    rate, at any others, where it is shown to be no more than 1e-6, by at
    most ``most`` evaluations of a tail; ``None`` where that is not shown, or
    a unit was seen through a window.

    Examples
    --------
    >>> from surpyval import Gamma, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.gamma_proof import gap
    >>> data = SurpyvalData([3, 5, 6, 6.5, 7, 8], [0, 0, 1, 1, 1, 1])
    >>> model = Gamma.fit(data)
    >>> gap(data, model.params) == model.maximum_gap <= 1e-6
    True
    """
    if _windowed(data):
        return None
    alpha, beta = (float(v) for v in np.asarray(params, dtype=float))
    if not (alpha > 0 and beta > 0):
        return None
    rows = rows_of(data)
    c = [np.log(beta / alpha)]
    short = above_the_fit(rows.grouped(alpha), alpha, c, most)
    return None if short is None else not_below_rounding(short, 0.0)


def _windowed(data: Any) -> bool:
    """Whether a unit was seen through a window."""
    return bool(
        np.any(data.tl_unique > 0) or np.any(np.isfinite(data.tr_unique))
    )


class Lives(NamedTuple):
    """A fitted Gamma regression whose log mean life is linear in its
    coefficients."""

    shape: float
    #: A line for each row of the data
    design: _Array
    #: The coefficients of ``v``, minus the log of the mean life
    c: _Array
    #: What is known to add to each row's ``v``
    shift: "_Array | None" = None


def regression_gap(
    data: Any,
    lives: Lives,
    log_likelihood: float,
    most: float = np.inf,
) -> "float | None":
    """:func:`gap` for a regression, of which the fit has the
    ``log_likelihood``: ``None`` too where that is not the one worked out
    here from ``lives``."""
    if _windowed(data) or not np.isfinite(lives.shape):
        return None
    rows = rows_of(data, lives.design, lives.shift)
    c = np.asarray(lives.c, dtype=float)
    if not np.all(np.isfinite(c)) or not lives.shape > 0:
        return None
    with np.errstate(all="ignore"):
        at = _evaluate(rows, np.array([lives.shape]), c[None])
        here = float(at.value[0]) - float(data.n_o @ np.log(data.x_o))
    if not abs(here - log_likelihood) <= 1e-9 * max(1.0, abs(here)):
        return None
    short = above_the_fit(rows, lives.shape, c, most)
    return None if short is None else not_below_rounding(short, here)


def above_the_fit(
    rows: Rows, shape: float, c: npt.ArrayLike, most: float = np.inf
) -> "float | None":
    """The most that the log-likelihood of ``rows`` can be above its value at
    the ``shape`` and the coefficients ``c`` of ``log(rate / shape)``, at any
    parameter values; ``None`` where the ceiling is not within
    :data:`_ALLOWED` of it, or would take more than ``most`` tails.

    Examples
    --------
    Two failures and four units still running:

    >>> from surpyval import Gamma, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.gamma_proof import (
    ...     above_the_fit, rows_of,
    ... )
    >>> data = SurpyvalData([3, 5, 6, 6.5, 7, 8], [0, 0, 1, 1, 1, 1])
    >>> alpha, beta = Gamma.fit(data).params
    >>> import numpy as np
    >>> above_the_fit(rows_of(data), alpha, [np.log(beta / alpha)]) < 1e-6
    True
    >>> off = [np.log(1.01 * beta / alpha)]
    >>> print(above_the_fit(rows_of(data), alpha, off))
    None
    """
    exact, censored = rows.weight
    c = np.atleast_1d(np.asarray(c, dtype=float))
    if not (np.isfinite(shape) and shape > 0 and np.all(np.isfinite(c))):
        return None
    with np.errstate(all="ignore"):
        return _above(rows, float(shape), c, exact, censored, most)


def _above(
    rows: Rows,
    shape: float,
    c: _Array,
    exact: float,
    censored: float,
    most: float,
) -> "float | None":
    turn = turning_shape(exact, censored)
    at = rows.look(np.array([shape]), c[None])
    fit = float(at.value[0] - at.rounding[0])
    if not np.isfinite(fit):
        return None
    if rows.whole is not None:
        rows = rows._replace(level=fit)
    # How the profile bends next to the fit, in the log of the shape
    near = 0.02
    start = best_at(
        rows,
        shape * np.exp(np.array([-near, 0.0, near])),
        np.repeat(c[None], 3, axis=0),
        fit,
    )
    p = start.least
    bend = float((2.0 * p[1] - p[0] - p[2]) / near**2)
    if not (bend > 0 and start.most[1] - fit <= _ALLOWED):
        return None
    n = exact + censored
    s = shape * shape * float(special.polygamma(1, shape)) - shape
    pull = bend + max(censored - n * s, 0.0)
    if shape < turn:
        pull = bend
    first = float(np.sqrt(1.5 * _ALLOWED / pull))
    ratio = min(_GROWTH, 1.0 + 0.9 * float(np.sqrt(bend / pull)))
    # As far as the profile is some way below the fit, near enough
    steps = [first]
    end = min(6.0 / np.sqrt(bend), 3.0)
    while steps[-1] < end:
        steps.append(steps[-1] * ratio)
        if len(steps) > _MOST_SHAPES:
            return None
    away = np.array(steps)
    logs = np.concatenate([-away[::-1], away])
    middle = np.log(shape)
    known = start
    if 0 < turn < np.inf:
        at_turn = np.log(turn)
        logs = np.concatenate(
            [logs, at_turn - middle - np.array([0.0, 0.01, 0.1])]
        )
    logs = np.unique(logs)
    logs = logs[np.min(np.abs(logs[:, None] - [-near, 0, near]), axis=1) > 0]
    for _ in range(40):
        # (the points looked at so far, and one more for each new shape)
        if (known.looks + logs.size + 1) * rows.tails > most:
            return None
        new = np.exp(middle + logs)
        if 0 < turn < np.inf:
            new[np.abs(new / turn - 1.0) < 1e-12] = turn
        known = known.with_(best_at(rows, new, _guess(rows, known, new), fit))
        cells, outer = _ceilings(known, exact, censored, turn)
        cells = cells - fit
        k = known.k
        high = ~(cells <= _ALLOWED)
        logs = np.log(k) - middle
        wanted = [0.5 * (logs[1:] + logs[:-1])[high]]
        reach = 1.2
        if not outer[0] < fit:
            wanted.append(logs[:1] - reach)
        if not outer[1] < fit:
            wanted.append(logs[-1:] + reach)
        logs = np.concatenate(wanted)
        if not logs.size:
            return max(float(np.max(cells)), 0.0)
        if (
            k.size + logs.size > _MOST_SHAPES
            or np.any(np.abs(logs + middle) > 600.0)
            or np.min(np.diff(k) / k[1:]) < 1e-9
        ):
            return None
    return None


def _guess(rows: Rows, known: Best, k: _Array) -> _Array:
    """A ``c`` for each new shape from those of the shapes known: ``k c`` is
    close to linear in ``k``, next to 0 too."""
    u = known.k[:, None] * known.c
    j = np.clip(np.searchsorted(known.k, k) - 1, 0, known.k.size - 2)
    share = ((k - known.k[j]) / (known.k[j + 1] - known.k[j]))[:, None]
    guess = (u[j] * (1.0 - share) + u[j + 1] * share) / k[:, None]
    last = max(
        (float(np.max(y)) for y in (rows.exact, rows.right) if y.size),
        default=np.inf,
    )
    if guess.shape[1] == 1 and np.isfinite(last):
        # (from a rate far too high Newton's steps are of 1 each)
        guess = np.minimum(guess, (np.log(2.0 + 50.0 / k) - last)[:, None])
    return guess
