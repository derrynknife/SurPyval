r"""Proof that a Gompertz fitted to any censoring, with or without late entry,
is the maximum over every parameter value there is.

Write the hazard as :math:`e^{\theta + s x}`, ``s`` the shape and ``theta`` the
log of the rate, and :math:`W(a, b) = \int_a^b e^{s t} dt`, so that the hazard
between two ages adds up to :math:`e^\theta W`.

**1. What is not concave is a function of s alone.** A unit first seen at
``e`` (or at 0) adds

- *failed at x*: :math:`\theta + s x - e^\theta W(e, x)`;
- *running at x*: :math:`- e^\theta W(e, x)`;
- *found failed between a and b* (``a`` is ``e`` for a unit found failed by
  ``b``): :math:`- e^\theta W(e, a) + m(z)`, with

.. math::
    m(z) = \log(1 - e^{-e^z}), \quad
    z = \theta + \log W(a, b) = \theta + s a + \log(b - a) + g(s (b - a)),
    \quad g(u) = \log \frac{e^u - 1}{u} .

:math:`e^\theta W` is an integral of exponentials of linear functions, and so
convex. ``g`` is the log of the mean of :math:`e^{u t}` over ``t`` in (0, 1),
and convex too. ``m`` rises, is concave, and :math:`m'(z) = h / (e^h - 1)`,
with :math:`h = e^z`, is below 1. The second derivative of :math:`m(z)` is
:math:`m''` times a square plus :math:`m' (b - a)^2 g''` in ``s`` alone: at
most :math:`(b - a)^2 g''`. So :math:`m(z) - g(s (b - a))` is concave, and

.. math:: L(\theta, s) = Q(\theta, s) + G(s), \quad Q \text{ concave}, \quad
    G(s) = \sum_{\text{found failed}} g(s (b - a)) .

``L`` itself need not be concave, and it can have two peaks.

**2. A ceiling over the shape.** At one shape ``L`` is concave in ``theta``.
Let ``P(s)`` be its highest value there. ``Q``'s highest value over ``theta``,
:math:`P - G`, is concave in ``s``: its values at a grid of shapes bound it
between them by lines, and ``G`` is convex and known. The rest is as for the
Gamma (``fitters.gamma_proof``, 3).

**3. The two ends.** The slope of ``G`` rises from 0 to :math:`\sum (b - a)`.
Beyond the last shape the line plus ``G`` is convex, and falls for ever where
the line's slope and that sum are below 0 together: it is highest at the last
shape. Before the first shape the same holds where the line rises.

It does not where every row is left or right censored and no unit entered
late: ``L`` then tends to that of the flat law, the same chance of failure at
every age, as ``s`` falls. There, for every ``s`` below the first shape ``S``,
the hazard adds up by any of the ages to between :math:`(1 - \epsilon) \Lambda`
and :math:`\Lambda`, its sum over all time, with :math:`\epsilon = e^{S x_1}`
and ``x_1`` the youngest age. So with ``F`` units found failed and ``R``
running ones,

.. math:: L \le \max_\Lambda \; F \log(1 - e^{-\Lambda}) - R (1 - \epsilon)
    \Lambda = F \log p + R' \log(1 - p), \quad R' = R (1 - \epsilon), \;
    p = \frac{F}{F + R'} .

Before the first shape and beyond the last the ceiling has to be *below* the
fit, and so the flat law's own likelihood (:math:`\epsilon = 0`) is: then the
highest value is that of a member.

With the rate held ``theta`` is, and ``L`` along that line takes the place of
the profile. Before the first shape no row found failed, and no density of an
exact failure with its hazard left out, is likelier than at that shape, as the
hazard falls with the shape at every age; a unit running adds at most 0.

The sums carry a bound on their rounding, which is added to every ceiling.

*Not covered:* windows that end.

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

#: What rounding can do to a term, as a share of its size
_LAST = 64.0 * float(np.finfo(float).eps)

#: What is allowed above the fit, of the 1e-6 that a proof may leave
_ALLOWED = 8e-7

#: The most terms that the proof of one fit works out, about a fifth of the
#: time of the fit
AT_A_FIT = 400_000

#: The most shapes looked at
_MOST_SHAPES = 1500

#: The first shapes: their distance from the fit grows by this much at a time
#: at most
_GROWTH = 2.2


def _mean_exp(u: _Array) -> _Array:
    """``(1 - e^-u) / u`` for ``u`` from 0 up."""
    small = u < 1e-8
    return np.where(
        small, 1.0 - 0.5 * u, -np.expm1(-u) / np.where(small, 1.0, u)
    )


def _log_mean(u: _Array) -> _Array:
    """``g(u) = log((e^u - 1) / u)``."""
    return np.maximum(u, 0.0) + np.log(_mean_exp(np.abs(u)))


class Rows(NamedTuple):
    """The rows of a fit, in units of the last age. The parameter of each
    shape is ``c = theta + max(s, 0)``, the log of the hazard at whichever of
    0 and the last age it is the higher."""

    #: The weight of the exact failures and the sum of their ages
    exact: float
    ages: float
    #: Ages at which the hazard summed from 0 is taken off, with the weight of
    #: each (that at which a unit was first seen has it added)
    until: _Array
    n_until: _Array
    #: Those found failed
    low: _Array
    high: _Array
    n_between: _Array
    #: The last age
    unit: float

    @property
    def tails(self) -> int:
        """How many terms one shape takes."""
        return self.until.size + self.low.size

    def _summed(self, s: _Array, c: _Array, ages: _Array) -> _Array:
        """The hazard summed up to each of the ``ages`` (in one exponential:
        far out that at the last age has no number, and those before do)."""
        ahead = np.maximum(s, 0.0) * (ages - 1.0)
        return ages * _mean_exp(np.abs(s) * ages) * np.exp(c + ahead)

    def look(self, s: _Array, c: _Array) -> At:
        """The log-likelihood at the shapes ``s``, each with its ``c``."""
        s1, c1 = s[:, None], c[:, :1]
        up = np.maximum(s, 0.0)
        theta = c[:, 0] - up
        parts = self._summed(s1, c1, self.until)
        size = parts @ np.abs(self.n_until)
        taken = parts @ self.n_until
        linear = self.exact * theta + s * self.ages
        value = linear - taken
        slope = self.exact - taken
        curve = -taken
        rounding = self.exact * (np.abs(c[:, 0]) + 2.0 * np.abs(s)) + size * (
            4.0 + np.abs(c[:, 0]) + np.abs(s)
        )
        loose = size * (4.0 + np.abs(c[:, 0]) + np.abs(s))
        if self.low.size:
            width = self.high - self.low
            z = (
                c1
                + np.log(width * _mean_exp(np.abs(s1) * width))
                + np.where(s1 >= 0, s1 * (self.high - 1.0), s1 * self.low)
            )
            h = np.exp(z)
            # m, m' and m''
            log = np.where(h < 1e-8, z - 0.5 * h, np.log(-np.expm1(-h)))
            safe = np.minimum(h, 700.0)
            first = np.where(
                h < 1e-8,
                1.0 - 0.5 * h,
                safe / np.expm1(np.maximum(safe, 1e-9)),
            )
            first = np.where(h > 700.0, 0.0, first)
            second = first * (1.0 - safe - first)
            second = np.where(h < 1e-4, -0.5 * safe * first, second)
            n = self.n_between
            value = value + log @ n
            slope = slope + first @ n
            curve = curve + second @ n
            moved = first * (4.0 + np.abs(c1) + 2.0 * np.abs(s1)) + np.abs(log)
            rounding = rounding + moved @ n
            loose = loose + (first * (4.0 + np.abs(c1) + 2.0 * np.abs(s1))) @ n
        return At(
            value,
            _LAST * (rounding + 1.0),
            slope[:, None],
            _LAST * loose[:, None],
            curve[:, None, None],
            np.maximum(taken, 0.0)[:, None, None],
        )

    def could_add(self, at: At) -> _Array:
        """The most that another ``c`` adds: the hazard taken off falls by at
        most ``exp(-1/2)`` where ``c`` moves by at most 1/2."""
        own = at.own[:, 0, 0] * np.exp(-0.5)
        slope = np.abs(at.slope[:, 0]) + at.slope_rounding[:, 0]
        with np.errstate(all="ignore"):
            rise, moved = 0.5 * slope**2 / own, 2.0 * slope / own
        return np.where((own > 0) & (moved <= 0.5), rise, np.inf)

    def within(self, s: _Array, c: _Array) -> _Array:
        """``c`` kept to the values it can have: any."""
        return c

    def longest(self, s: _Array) -> _Array:
        """The longest step in ``c``: at a shape far from 0 the hazards at
        two ages differ by as many e-folds."""
        return 2.0 + 0.5 * np.abs(s)

    def known(self, s: _Array) -> _Array:
        """``G``, rounded up."""
        s = np.asarray(s, dtype=float)
        width = self.high - self.low
        terms = _log_mean(s[..., None] * width)
        weight = float(np.sum(self.n_between))
        return terms @ self.n_between + _LAST * weight * (1.0 + np.abs(s))


def rows_of(data: Any) -> "Rows | None":
    """The rows of ``data`` (a ``SurpyvalData``); ``None`` where a window
    ends, or there is no age above 0."""
    if np.any(np.isfinite(data.tr_unique)):
        return None
    arrays = {
        name: np.asarray(getattr(data, name), dtype=float)
        for name in (
            *("x_o", "n_o", "x_r", "n_r", "x_l", "n_l"),
            *("x_il", "x_ir", "n_i", "tl_unique", "n_t_unique"),
        )
    }
    low = np.concatenate([np.zeros(arrays["x_l"].size), arrays["x_il"]])
    high = np.concatenate([arrays["x_l"], arrays["x_ir"]])
    n_between = np.concatenate([arrays["n_l"], arrays["n_i"]])
    low = np.maximum(low, 0.0)
    # An interval that has no end is a unit still running at its start
    open_ = np.isinf(high)
    entry = np.maximum(arrays["tl_unique"], 0.0)
    until = np.concatenate(
        [arrays["x_o"], arrays["x_r"], low[open_], low[~open_], entry]
    )
    n_until = np.concatenate(
        [
            *(arrays["n_o"], arrays["n_r"]),
            *(n_between[open_], n_between[~open_]),
            -arrays["n_t_unique"],
        ]
    )
    low, high, n_between = (v[~open_] for v in (low, high, n_between))
    some = n_between > 0
    low, high, n_between = low[some], high[some], n_between[some]
    unit = float(max(np.max(until, initial=0.0), np.max(high, initial=0.0)))
    if not (np.isfinite(unit) and unit > 0) or np.any(high <= low):
        return None
    at, where = np.unique(until, return_inverse=True)
    n_at = np.bincount(where.ravel(), weights=n_until)
    keep = (at > 0) & (n_at != 0)
    if low.size > 1:
        ends, where = np.unique(
            np.array([low, high]), axis=1, return_inverse=True
        )
        n_between = np.bincount(where.ravel(), weights=n_between)
        low, high = ends
    return Rows(
        float(np.sum(arrays["n_o"])),
        float(arrays["n_o"] @ arrays["x_o"]) / unit,
        at[keep] / unit,
        n_at[keep],
        low / unit,
        high / unit,
        n_between,
        unit,
    )


def _flat_bound(rows: Rows, first: float) -> float:
    """The most that ``L`` can be at any shape below ``first``, where every
    row is found failed by an age or running at one, from the start."""
    if (
        rows.exact > 0
        or first >= 0
        or np.any(rows.low > 0)
        or np.any(rows.n_until < 0)
        or not rows.low.size
    ):
        return np.inf
    youngest = min(
        float(np.min(rows.high)), float(np.min(rows.until, initial=np.inf))
    )
    # (each running unit's sum is at least this share of all of it)
    share = -np.expm1(first * youngest)
    share = share * (1.0 - 1e-12)
    failed = float(np.sum(rows.n_between))
    running = float(np.sum(rows.n_until)) * share
    p = failed / (failed + running)
    most = failed * np.log(p) + special.xlogy(running, 1.0 - p)
    return float(most + _LAST * (failed + running))


def _held_bound(rows: Rows, first: float, theta: float) -> float:
    """The most that ``L`` can be at any shape below ``first``, with the
    rate held."""
    c = theta + max(first, 0.0)
    summed = rows._summed(np.array(first), np.array(c), rows.high)
    with np.errstate(divide="ignore"):
        log = np.log(-np.expm1(-summed))
    exact = rows.exact * theta + first * rows.ages
    size = rows.exact * abs(theta) + abs(first) * rows.ages
    size += float(rows.n_between @ (1.0 + np.abs(log))) * (1.0 + abs(c))
    return float(exact + rows.n_between @ log + _LAST * (size + abs(first)))


def _ceilings(rows: Rows, best: Best) -> "tuple[_Array, tuple[float, float]]":
    """The most that ``P`` can be between each two neighbouring shapes, and
    before the first and beyond the last."""
    s, low, high = best.k, best.least, best.most
    G = rows.known(s)
    slack = 2.0 * _LAST * float(np.sum(rows.n_between)) * (1.0 + np.abs(s))
    q_low, q_high = low - G - slack, high - G + slack
    js = np.arange(s.size - 1)
    every = np.ones(s.size, dtype=bool)
    out = under_lines(s, js, q_low, q_high, every, rows.known)
    first = last = np.inf
    if (q_low[1] - q_high[0]) / (s[1] - s[0]) > 0:
        first = high[0]
    first = min(first, _flat_bound(rows, float(s[0])))
    widths = float(rows.n_between @ (rows.high - rows.low)) * (1.0 + 1e-12)
    if (q_high[-1] - q_low[-2]) / (s[-1] - s[-2]) + widths < 0:
        last = high[-1]
    return out, (float(first), float(last))


def above_the_fit(
    rows: Rows,
    params: npt.ArrayLike,
    most: float = np.inf,
    met: "dict | None" = None,
    rate_held: bool = False,
) -> "float | None":
    """The most that the log-likelihood of ``rows`` can be above its value at
    ``params``, the shape and the rate, at any others; ``None`` where the
    ceiling is not within :data:`_ALLOWED` of it, or would take more than
    ``most`` terms. Where it meets a more likely member, on the way to
    another peak, that one's parameters are put in ``met`` as ``"higher"``.

    Examples
    --------
    >>> from surpyval import Gompertz, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.gompertz_proof import (
    ...     above_the_fit, rows_of,
    ... )
    >>> data = SurpyvalData([3, 5, 6, 6.5, 7, 8], [0, -1, 0, 1, 1, 1])
    >>> shape, rate = Gompertz.fit(data).params
    >>> above_the_fit(rows_of(data), [shape, rate]) < 1e-6
    True
    >>> print(above_the_fit(rows_of(data), [shape, 1.02 * rate]))
    None
    """
    shape, rate = (float(v) for v in np.asarray(params, dtype=float))
    if not (np.isfinite(shape) and np.isfinite(rate) and rate > 0):
        return None
    s = shape * rows.unit
    c = np.array([[np.log(rate * rows.unit) + max(s, 0.0)]])
    with np.errstate(all="ignore"):
        met = {} if met is None else met
        return _above(rows, s, c, most, met, rate_held)


def _above(
    rows: Rows,
    shape: float,
    c: _Array,
    most: float,
    met: dict,
    rate_held: bool,
) -> "float | None":
    theta = c[0, 0] - max(shape, 0.0)

    def best(s: _Array, guess: _Array) -> Best:
        if not rate_held:
            return best_at(rows, s, guess, fit)
        return held_at(rows, s, (theta + np.maximum(s, 0.0))[:, None])

    at = rows.look(np.array([shape]), c)
    fit = float(at.value[0] - at.rounding[0])
    if not np.isfinite(fit):
        return None
    # How the profile bends next to the fit
    near, bend, known = 0.1, -1.0, None
    for _ in range(6):
        shapes = shape + near * np.array([-1.0, 0.0, 1.0])
        known = best(shapes, np.repeat(c, 3, axis=0))
        p = known.least
        bend = float((2.0 * p[1] - p[0] - p[2]) / near**2)
        if near**2 * bend > 1e-4:
            break
        near *= 5.0
    if known is None or not bend > 0 or known.most[1] - fit > _ALLOWED:
        return None
    G = rows.known(known.k)
    pull = bend + max(float(G[0] + G[2] - 2.0 * G[1]) / near**2, 0.0)
    ratio = min(_GROWTH, 1.0 + 0.9 * float(np.sqrt(bend / pull)))
    away = [float(np.sqrt(1.5 * _ALLOWED / pull))]
    while away[-1] < 6.0 / np.sqrt(bend):
        away.append(away[-1] * ratio)
        if len(away) > _MOST_SHAPES:
            return None
    steps = np.array(away)
    new = np.concatenate([shape - steps[::-1], shape + steps])
    for _ in range(60):
        new = new[~np.isin(new, known.k)]
        if (known.looks + new.size + 1) * rows.tails > most:
            return None
        known = known.with_(best(new, _guess(known, new)))
        k = known.k
        top = int(np.argmax(known.least))
        if known.least[top] - fit > _ALLOWED:
            log_rate = float(known.c[top, 0]) - max(float(k[top]), 0.0)
            met["higher"] = np.array([k[top], np.exp(log_rate)]) / rows.unit
            return None
        cells, (first, last) = _ceilings(rows, known)
        if rate_held:
            first = min(first, _held_bound(rows, float(k[0]), theta))
        wanted = [0.5 * (k[1:] + k[:-1])[~(cells - fit <= _ALLOWED)]]
        reach = k[-1] - k[0]
        if not first < fit:
            wanted.append(k[:1] - reach)
        if not last < fit:
            wanted.append(k[-1:] + reach)
        new = np.concatenate(wanted)
        if not new.size:
            return max(float(np.max(cells)) - fit, 0.0)
        if (
            k.size + new.size > _MOST_SHAPES
            or np.max(np.abs(new)) > 1e9
            or np.min(np.diff(k)) < 1e-12 * np.max(np.abs(k))
        ):
            return None
    return None


def _guess(known: Best, s: _Array) -> _Array:
    """A ``c`` for each new shape, on the lines through those known."""
    j = np.clip(np.searchsorted(known.k, s) - 1, 0, known.k.size - 2)
    share = (s - known.k[j]) / (known.k[j + 1] - known.k[j])
    return known.c[j] + share[:, None] * (known.c[j + 1] - known.c[j])


def gap(
    data: Any,
    params: npt.ArrayLike,
    most: float = np.inf,
    met: "dict | None" = None,
    rate_held: bool = False,
) -> "float | None":
    """The most that the log-likelihood of a Gompertz on ``data`` (a
    ``SurpyvalData``) can be above that at ``params``, at any others, where it
    is shown to be no more than 1e-6, by at most ``most`` terms; ``None``
    where that is not shown, or a window ends. ``met`` is
    :func:`above_the_fit`'s. With ``rate_held``, at any other shape."""
    rows = rows_of(data)
    if rows is None:
        return None
    short = above_the_fit(rows, params, most, met, rate_held)
    return None if short is None else not_below_rounding(short, 0.0)
