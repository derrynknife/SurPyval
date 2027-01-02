r"""Whether truncated data leave a location-scale family's likelihood with a
maximum: what the rows settle before a fit, and otherwise the log-likelihood
that a fit has to beat.

Each unit failed at some age from ``start`` to ``end``, and is only in the
data because it failed inside its window, from ``tl`` to ``tr``. On the log of
the ages (Weibull, LogNormal, LogLogistic) or the ages themselves (Normal,
Logistic, Gumbel, GumbelLEV) a family is :math:`z = (y - m) / s`, ``z`` having
one fixed density with a concave log. As ``m`` and ``s`` run off to the ends
of their ranges, the law inside the windows can only tend to one of three:

- **one age**: every failure at one age, as ``s`` falls to 0;
- **flat**: the failures inside a window equally likely all over it, and the
  others before every age in the data or after them, as ``s`` grows;
- **power**: a density of :math:`e^{-hy}` inside the windows (a power of the
  age, for the families on its log), as ``m`` runs off to one side.

The log-likelihood then ends no higher than the best of the three on the data,
:func:`number_to_beat`. Where all three rule some row out, that is minus
infinity, and there is a maximum: :func:`settled` tells from the rows alone.
Where it is finite there is a maximum exactly when some member of the family
reaches it, so a fit below it is not the maximum.
"""

from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize
from scipy.special import erfcx, log_expit, log_ndtr, logit, ndtri

from surpyval.univariate.parametric._maximum_exists import ROUNDING as SAME_AGE
from surpyval.univariate.parametric._maximum_exists import (
    Answer,
    LimitLaw,
    range_in_words,
    rounding_share,
    same_age,
    spread_of_any_share,
    spread_parameter,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.no_maximum import (
    late_entry_advice,
    no_maximum_refusal,
    one_age_refusal,
    one_time_refusal,
    touching_refusal,
)

#: The families of a location and a scale: the law of ``z``, whether they are
#: on the log of the age, and whether the scale runs off with the location on
#: the way to a power law that falls, and to one that rises. (Where it does
#: not, it tends to the length over which the law falls by ``e``.)
_FAMILIES = {
    "Normal_": ("normal", False, True, True),
    "LogNormal_": ("normal", True, True, True),
    "Logistic_": ("logistic", False, False, False),
    "LogLogistic_": ("logistic", True, False, False),
    "Gumbel_": ("smallest", False, True, False),
    "Weibull_": ("smallest", True, True, False),
    "GumbelLEV_": ("largest", False, False, True),
}

#: How much higher (relative) a log-likelihood must be to count as higher
#: than a limit's.
_MARGIN = 1e-9

#: What a unit's log-likelihood can be off by: some digits of terms up to
#: about 40. (With 30 million units in a row a limit was 5e-8 off.)
_ROUNDING = 1e-14


class Rows(NamedTuple):
    """The rows of the data that say something of the law, a row a unit (or
    ``n`` of them): one whose range fills its window does not.

    An end of the family's support is infinite here, so that a range or a
    window with an infinite end has none on that side. ``exact`` marks the
    failures at a known age, whose range is that one age."""

    start: npt.NDArray
    end: npt.NDArray
    tl: npt.NDArray
    tr: npt.NDArray
    n: npt.NDArray
    exact: npt.NDArray

    def where(self, keep: npt.NDArray) -> "Rows":
        """The rows that ``keep`` marks."""
        return Rows(*(v[keep] for v in self))


def rows_of(
    data: Any,
    support: tuple[float, float],
    discrete: bool = False,
    rounding: float = SAME_AGE,
) -> Rows:
    """The ranges and windows of ``data`` (a ``SurpyvalData``) for a family
    with ``support``. Ranges are cut to their windows: a unit running at 5
    with a ``tr`` of 9 has the range 5 to 9. A ``discrete`` family's count of
    ``k`` is a failure between ``k - 1`` and ``k``. ``rounding`` is the share
    of the ages' size that is rounding (:func:`_same_ages`)."""
    rows, says = _every_row(data, support, discrete)
    return _same_ages(rows.where(says), rounding)


def first_known(data: Any) -> float:
    """The first age by which a unit is known to have failed, a unit still
    running by the end of its window; infinite where there is none. The units
    that say nothing, as their range is their whole window, count as well: a
    law under which they could not have been seen is not one for the data.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters._truncated_maximum import (
    ...     first_known,
    ... )
    >>> first_known(SurpyvalData([1, 4, 6], c=[1, 0, 0], tr=[3, 9, 9]))
    3.0
    """
    rows = _every_row(data, (-np.inf, np.inf), False)[0]
    return float(np.min(rows.end[rows.n > 0], initial=np.inf))


def _every_row(
    data: Any, support: tuple[float, float], discrete: bool
) -> tuple[Rows, npt.NDArray]:
    """All the rows of ``data``, as :func:`rows_of` reads them, and which of
    them say something."""
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    exact = c == 0
    if discrete:
        low, exact = np.where(exact, low - 1.0, low), np.zeros(len(c), bool)
    start = np.where(c == -1, -np.inf, low)
    end = np.where(c == 1, np.inf, high)
    tl, tr = (np.asarray(v, dtype=float) for v in (data.tl, data.tr))
    start, tl = (np.where(v <= support[0], -np.inf, v) for v in (start, tl))
    end, tr = (np.where(v >= support[1], np.inf, v) for v in (end, tr))
    start, end = np.maximum(start, tl), np.minimum(end, tr)
    n = np.asarray(data._likelihood_counts(), dtype=float)
    says = (exact | (start > tl) | (end < tr)) & (n > 0)
    return Rows(start, end, tl, tr, n, exact), says


def _same_ages(rows: Rows, rounding: float) -> Rows:
    """``rows`` with the latest start and the earliest end made the same age
    where they differ by rounding alone, as data without windows are read
    (``_maximum_exists.meeting_time``): bin edges worked out as a width times a
    count differ in the last digit, and then only seem to rule out a law with
    every failure there. By how much is a share ``rounding`` of the ages
    (``_maximum_exists.same_age``), less for a family placed freely along them
    than for one on their log (``_maximum_exists.rounding_share``): in
    nanoseconds since 1970, a millisecond is 6e-13 of an age."""
    latest, earliest = _shared_age(rows)
    if not (np.isfinite(earliest) and earliest < latest < np.inf):
        return rows
    ages = np.concatenate(rows[:4])
    if not same_age(latest, earliest, ages, rounding):
        return rows
    near = (rows.start > earliest) & (rows.start <= latest)
    start = np.where(near, earliest, rows.start)
    return rows._replace(
        start=start, end=np.where(rows.exact, start, rows.end)
    )


def _shared_age(rows: Rows) -> tuple[float, float]:
    """``(latest, earliest)``: the latest start of a range that starts inside
    its window, and the earliest end of one that ends inside it. An age from
    the first to the second, if there is any, explains every row: with all
    the failures there, a range that contains it has them all, and so has
    one that reaches the end of its window on the side where the age is."""
    late, early = rows.start > rows.tl, rows.end < rows.tr
    return (
        float(np.max(rows.start[late], initial=-np.inf)),
        float(np.min(rows.end[early], initial=np.inf)),
    )


def settled(rows: Rows) -> bool | None:
    """Whether the rows alone settle that the likelihood has a maximum:
    ``True`` where it has one, ``False`` where it has none and ``None`` where
    they do not say. Only comparisons of the ages as given: no rounding.

    There is one where these four hold, each ruling out one limit:

    1. some unit with no lower window limit was running at some age (else a
       power law with the other failures before every age);
    2. some unit with no upper window limit had failed by some age (the same,
       after every age);
    3. some unit was running at one age and had failed by another, in a
       window with no limit on one side at least (the flat law);
    4. no single age explains every row (one age).

    There is none where one age explains every row, with some failure exact or
    some room about the age: gathering there, the family raises every row to
    a probability of 1, or an exact failure's density without end. Ranges
    that only touch at an age prove nothing: a window can raise a row's
    probability above its share of the failures there."""
    if not len(rows.n):
        return None
    latest, earliest = _shared_age(rows)
    if latest <= earliest:
        return False if rows.exact.any() or latest < earliest else None
    ran, failed = np.isfinite(rows.start), np.isfinite(rows.end)
    no_start, no_end = np.isinf(rows.tl), np.isinf(rows.tr)
    if (
        (no_start & ran).any()
        and (no_end & failed).any()
        and (ran & failed & (no_start | no_end)).any()
    ):
        return True
    return None


def spread_out_fits(rows: Rows) -> str:
    """Where the failures seen outside every window lie, ``"before"`` or
    ``"after"`` the ages in the data, if a law spread ever wider explains
    every row; ``""`` if it does not.

    It does where no unit is known to have failed between two ages, no row
    has a window with both limits, and the units without a window all had
    failed, or all were running: every row's probability tends to 1. No
    member gets there, as each leaves some probability outside every range
    that says something, so the likelihood has no maximum."""
    ran, failed = np.isfinite(rows.start), np.isfinite(rows.end)
    limited = np.isfinite(rows.tl) & np.isfinite(rows.tr)
    if not len(rows.n) or (ran & failed).any() or limited.any():
        return ""
    free = np.isinf(rows.tl) & np.isinf(rows.tr)
    if not (free & failed).any():
        return "after"
    return "" if (free & ran).any() else "before"


class Limit(NamedTuple):
    """The best log-likelihood of a family's limits on the data, and which
    limit has it: ``"one age"``, ``"flat"`` or ``"power"`` (``side`` is 1 for
    a density that falls, the family's failures mostly before the ages in the
    data, and -1 for one that rises), or ``""`` where none is left. ``at`` is
    the share of the failures before the one age, or before the flat law's
    windows, and the power law's ``h``, on the scale of :func:`_scaled`.
    ``rounding`` is what the log-likelihoods can be off by: each unit's, in
    its last digits, times the units, or what the search for ``h`` can be
    short by, if that is more. ``passed`` says that the rows prove
    some member more likely than the limit (:func:`failures_came`), if by
    too little to see: there is a maximum then, whatever a fit makes of it."""

    log_likelihood: float
    kind: str = ""
    side: int = 0
    at: float = 0.0
    rounding: float = 0.0
    passed: bool = False

    def beaten_by(self, value: float) -> bool:
        """Whether a member of log-likelihood ``value`` is more likely than
        the limit, beyond what the fitter treats two answers as equal
        within: a maximum is, and shows that there is one."""
        best = self.log_likelihood
        if not np.isfinite(best):
            return best < 0 and value > best
        margin = _MARGIN * max(1.0, abs(best)) + self.rounding
        return bool(value > best + margin)


def _shares(before: float, after: float) -> float:
    """The best log-likelihood of ``before`` units on one side of an age and
    ``after`` on the other."""
    total = before + after
    return sum(k * float(np.log(k / total)) for k in (before, after) if k > 0)


class Spans(NamedTuple):
    """The lengths between the ends of each row, on the scaled rows' scale:
    from the start of its window to the start of its range (``late``), across
    the range, from the end of the range to the end of the window (``early``)
    and across the window. Each is taken from the two ages themselves, as two
    that are close keep no digits of their difference once they are scaled."""

    late: npt.NDArray
    across: npt.NDArray
    early: npt.NDArray
    window: npt.NDArray

    def where(self, keep: npt.NDArray) -> "Spans":
        """Those of the rows that ``keep`` marks."""
        return Spans(*(v[keep] for v in self))


class _Scaled(NamedTuple):
    """The rows on the family's scale, in units of the spread of their finite
    ends (``wide``) from the ``middle`` of them, the lengths between them,
    and the log of the density of an age over that of the scaled one, summed
    over the exact failures."""

    rows: Rows
    spans: Spans
    middle: float
    wide: float
    density: float


#: How many times the ages an end is that is far beyond them: for a search,
#: and for a proof, which reads every end and loses only the digits of the
#: ages beside it (at 1e9 seven of sixteen are left)
_FAR_OFF, FAR_FOR_A_PROOF = 1e4, 1e9


def _in_sight(ends: list, far: float) -> npt.NDArray:
    """The finite ones of the rows' ends (start, end, and those of the
    window), without those that are far beyond every row's nearer end, as
    1e18 written for no end: measured from the middle between them the ages
    2 and 5 have no digits left (#2515)."""
    seen = np.concatenate([v[np.isfinite(v)] for v in ends])
    near = np.fmin(
        *(np.where(np.isfinite(v), np.abs(v), np.inf) for v in ends[:2])
    )
    size = float(np.max(near[np.isfinite(near)], initial=0.0))
    close = seen[np.abs(seen) <= far * size]
    return close if len(close) and np.ptp(close) > 0 else seen


def _scaled(rows: Rows, logs: bool, far: float = _FAR_OFF) -> _Scaled:
    """``rows`` on the scale of a family, on the logs of the ages with
    ``logs``; ends more than ``far`` times the ages away are no part of the
    scale."""
    ends = list(rows[:4])
    with np.errstate(divide="ignore", invalid="ignore"):
        if logs:
            ends = [np.where(np.isinf(v), v, np.log(v)) for v in ends]
        seen = _in_sight(ends, far)
        middle = float(np.min(seen)) / 2.0 + float(np.max(seen)) / 2.0
        wide = float(np.ptp(seen))
        unit = wide or 1.0

        def span(low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
            length = high - low
            if logs:
                length = np.where(
                    np.isinf(length), np.inf, np.log1p(length / low)
                )
            # (two ends that are both infinite are one)
            return np.where(low == high, 0.0, length) / unit

        start, end, tl, tr = rows[:4]
        spans = Spans(
            span(tl, start), span(start, end), span(end, tr), span(tl, tr)
        )
    exact, n = rows.exact, rows.n
    density = -float(np.sum(n[exact])) * float(np.log(unit))
    if logs:
        density -= float(np.sum(n[exact] * ends[0][exact]))
    start, end, tl, tr = ((v - middle) / unit for v in ends)
    scaled = Rows(start, end, tl, tr, n, exact)
    return _Scaled(scaled, spans, middle, wide, density)


#: Below this ``t`` the functions of ``_mean_from_start`` and ``_log_length``
#: are their series: the next term is below 1e-16.
_SMALL = 1e-2


def _log_length(h: float | npt.NDArray, wide: npt.NDArray) -> npt.NDArray:
    """The log of the integral of ``exp(-h u)`` for ``u`` from 0 to ``wide``,
    ``h`` above 0 where that is infinite."""
    t = h * wide
    small = np.abs(t) < _SMALL
    safe = np.where(small, 1.0, t)
    series = -t / 2.0 + t**2 / 24.0 - t**4 / 2880.0 + t**6 / 181440.0
    ended = np.where(np.isinf(wide), 1.0, wide)
    exactly = np.where(
        np.isinf(wide),
        -np.log(np.where(h == 0, 1.0, np.abs(h))),
        # (the larger end taken out of a density that rises)
        np.log(ended)
        + np.maximum(-safe, 0.0)
        + np.log(-np.expm1(-np.abs(safe)) / np.abs(safe)),
    )
    return np.where(small, np.log(ended) + np.where(small, series, 0), exactly)


def _mean_from_start(h: float, wide: npt.NDArray) -> npt.NDArray:
    """The mean of ``u`` under the density ``exp(-h u)`` from 0 to
    ``wide``, ``h`` above 0 where that is infinite."""
    t = h * wide
    small = np.abs(t) < _SMALL
    safe = np.where(small, 1.0, t)
    series = 0.5 - t / 12.0 + t**3 / 720.0 - t**5 / 30240.0
    ended = np.where(np.isinf(wide), 1.0, wide)
    exactly = np.where(
        np.isinf(wide),
        1.0 / (h or 1.0),
        # (1 / expm1 is 0 for t large, and -1 for t very negative)
        ended * (1.0 / safe - 1.0 / np.expm1(np.minimum(safe, 700.0))),
    )
    return np.where(small, ended * np.where(small, series, 0), exactly)


def _power_law(
    rows: Rows, spans: Spans, side: int
) -> tuple[float, float, float]:
    """The best log-likelihood of the densities ``exp(-side h y)``, ``h``
    above 0, inside the windows, the family's other failures before every age
    in the data (``side`` 1) or after them (-1); minus infinity where they
    rule some row out, or where ``h`` falls to 0 (the flat law's, which
    counts it). And that ``h``, and the most that the value can be short of
    the highest.

    ``rows`` are the scaled ones and ``spans`` theirs. The log-likelihood is
    concave in ``h``: a row's second derivative is the variance of the law
    inside the row's range less that inside its window, which is the wider.
    So it lies below its tangents: between two ``h`` at which the slope has
    turned it is no higher than at the first by the slope there times the
    distance."""
    # (the same law, mirrored, for one that rises)
    outside = np.isinf(rows.tl if side > 0 else rows.tr)
    held = np.isinf(rows.start if side > 0 else rows.end)
    if (outside & ~held).any() or outside.all():
        return -np.inf, 0.0, 0.0
    n, exact = rows.n[~outside], rows.exact[~outside]
    late, wide, early, window = spans.where(~outside)
    if side < 0:
        late = early

    def slope(q: float) -> float:
        h = float(np.exp(q))
        mean = late + np.where(exact, 0.0, _mean_from_start(h, wide))
        return float(np.sum(n * (_mean_from_start(h, window) - mean)))

    with np.errstate(all="ignore"):
        # From the h of an open window, outwards until the slope turns
        first = float(np.log(np.sum(n) / np.sum(n * late)))
        at = first if np.isfinite(first) else 0.0
        step = 2.0 if slope(at) > 0 else -2.0
        while (slope(at + step) > 0) == (step > 0):
            at += step
            if abs(at) > 60.0:  # (no h, or ages a double cannot tell apart)
                return -np.inf, 0.0, 0.0
        q = float(brentq(slope, *sorted((at, at + step)), xtol=1e-8))
        h, apart = float(np.exp(q)), 1e-7
        while not slope(q - apart) >= 0 >= slope(q + apart):
            apart *= 10.0
        low, high = np.exp(q - apart), np.exp(q + apart)
        value = np.where(exact, 0.0, _log_length(h, wide)) - h * late
        best = float(np.sum(n * (value - _log_length(h, window))))
        return best, h, slope(q - apart) * float(high - low)


def number_to_beat(rows: Rows, logs: bool) -> Limit:
    """The highest log-likelihood that a location-scale family, on the logs
    of the ages with ``logs``, can end at as its parameters run off
    (:class:`Limit`): minus infinity where there is a maximum whatever the
    fit, infinity where the likelihood has no upper limit.

    Not for a ``GumbelLEV`` with an exact failure at the end of its own
    window (:func:`at_own_end`)."""
    best = max(limits_of(rows, logs), key=lambda limit: limit.log_likelihood)
    digits = _ROUNDING * float(np.sum(rows.n))
    return best._replace(rounding=max(best.rounding, digits))


def limits_of(rows: Rows, logs: bool) -> list[Limit]:
    """The limits that :func:`number_to_beat` is the best of, one of minus
    infinity among them."""
    if not len(rows.n):
        return [Limit(-np.inf)]
    exact, n = rows.exact, rows.n
    found = [Limit(-np.inf)]
    latest, earliest = _shared_age(rows)
    if latest <= earliest:
        if exact.any():
            return [Limit(np.inf, "one age")]
        ends = float(np.sum(n[(rows.end < rows.tr) & (rows.end == earliest)]))
        at_start = (rows.start > rows.tl) & (rows.start == latest)
        starts = float(np.sum(n[at_start]))
        if latest < earliest:
            found.append(Limit(0.0, "one age"))
        else:
            share = ends / (ends + starts)
            found.append(Limit(_shares(ends, starts), "one age", 0, share))
    scaled, spans, _, wide, density = _scaled(rows, logs)
    if not wide > 0:
        return found
    start, end, tl, tr = scaled[:4]
    ran, failed = np.isfinite(start), np.isfinite(end)
    no_start, no_end = np.isinf(tl), np.isinf(tr)
    if not (ran & failed & (no_start | no_end)).any():
        inside, free = ~(no_start | no_end), no_start & no_end
        length = np.where(exact, 1.0, spans.across)[inside]
        flat = float(np.sum(n[inside] * np.log(length / spans.window[inside])))
        before = float(np.sum(n[free & failed]))
        after = float(np.sum(n[free & ran]))
        flat += _shares(before, after) + density
        share = before / (before + after) if before + after > 0 else 0.5
        found.append(Limit(flat, "flat", 0, share))
    for side in (1, -1):
        value, h, short = _power_law(scaled, spans, side)
        found.append(Limit(value + density, "power", side, h, short))
    return found


def at_own_end(rows: Rows) -> bool:
    """Whether some exact failure is at the very end of its own window. There
    a ``GumbelLEV``'s density given the window grows with the distance from
    its mode, not with the log of it, and the limits above do not bound the
    likelihood."""
    return bool((rows.exact & (rows.end == rows.tr)).any())


# The log-likelihood of a member, far out too
# -------------------------------------------

#: Gauss-Legendre points and weights on (0, 1): enough for the hazards below,
#: whose singularities are 2.4 or more from an interval of length 1.
_AT, _WEIGHT = np.polynomial.legendre.leggauss(12)
_AT, _WEIGHT = (_AT + 1.0) / 2.0, _WEIGHT / 2.0


def _log1mexp(d: npt.NDArray) -> npt.NDArray:
    """``log(1 - exp(-d))`` for ``d`` at or above 0."""
    return np.where(d < 0.7, np.log(-np.expm1(-d)), np.log1p(-np.exp(-d)))


class _Law(NamedTuple):
    """The law of ``z``: the logs of its density and survival function, and
    for ``z`` at or above 0 its log hazard and how much the logs of its
    survival function and density change from ``z`` to ``z + t``, ``t`` at or
    above 0, each to its own relative precision however large ``z`` is or
    small ``t``. And the ``z`` that a share is below."""

    log_density: Callable
    log_above: Callable
    log_hazard: Callable
    survival_change: Callable
    density_change: Callable
    quantile: Callable


def _integrated(log_hazard: Callable, change: Callable) -> Callable:
    """The change of the log survival by ``change``, and by the integral of
    the hazard for ``t`` below 1, where a difference loses its digits."""

    def survival_change(z: npt.NDArray, t: npt.NDArray) -> npt.NDArray:
        z, t = np.broadcast_arrays(z, t)
        out = np.array(change(z, t), dtype=float)
        near = t < 1.0
        if near.any():
            zn, tn = z[near], t[near]
            hazards = np.exp(log_hazard(zn[:, None] + tn[:, None] * _AT))
            out[near] = -tn * (hazards @ _WEIGHT)
        return out

    return survival_change


_ROOT2 = float(np.sqrt(2.0))
_LOG_ROOT_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _normal_log_hazard(z: npt.NDArray) -> npt.NDArray:
    return 0.5 * np.log(2.0 / np.pi) - np.log(erfcx(z / _ROOT2))


def _largest_log_hazard(z: npt.NDArray) -> npt.NDArray:
    u = np.exp(-z)
    # (expm1(u) / u is 1 where u is 0)
    return -np.log(np.where(u > 0, np.expm1(u) / np.where(u > 0, u, 1), 1))


def _largest_log_above(z: npt.NDArray) -> npt.NDArray:
    u = np.exp(-z)
    small = u < 1e-300
    return np.where(small, -z, np.log(-np.expm1(-np.where(small, 1.0, u))))


def _logistic_change(z: npt.NDArray, t: npt.NDArray) -> npt.NDArray:
    below = np.exp(log_expit(z))
    near = -np.log1p(below * np.expm1(np.minimum(t, 1.0)))
    far = -t - np.log(below + np.exp(log_expit(-z) - t))
    return np.where(t < 1.0, near, far)


def _smallest_change(z: npt.NDArray, t: npt.NDArray) -> npt.NDArray:
    # (exp(z) can be infinite, where only t = 0 leaves any survival)
    return np.where(t == 0, 0.0, -np.exp(z) * np.expm1(t))


_LAWS = {
    "normal": _Law(
        lambda z: -0.5 * z**2 - _LOG_ROOT_2PI,
        lambda z: log_ndtr(-z),
        _normal_log_hazard,
        _integrated(
            _normal_log_hazard,
            lambda z, t: (
                -t * (z + t / 2.0)
                + np.log(erfcx((z + t) / _ROOT2) / erfcx(z / _ROOT2))
            ),
        ),
        lambda z, t: -t * (z + t / 2.0),
        ndtri,
    ),
    "logistic": _Law(
        lambda z: log_expit(z) + log_expit(-z),
        lambda z: log_expit(-z),
        log_expit,
        _logistic_change,
        lambda z, t: (
            -t - 2.0 * (np.log1p(np.exp(-z - t)) - np.log1p(np.exp(-z)))
        ),
        logit,
    ),
    "smallest": _Law(
        lambda z: z - np.exp(z),
        lambda z: -np.exp(z),
        lambda z: z,
        _smallest_change,
        lambda z, t: t + _smallest_change(z, t),
        lambda p: np.log(-np.log1p(-p)),
    ),
    "largest": _Law(
        lambda z: -z - np.exp(-z),
        _largest_log_above,
        _largest_log_hazard,
        _integrated(
            _largest_log_hazard,
            lambda z, t: _largest_log_above(z + t) - _largest_log_above(z),
        ),
        lambda z, t: -t - np.exp(-z) * np.expm1(-t),
        lambda p: -np.log(-np.log(p)),
    ),
}

#: The law of ``-z`` for each.
_MIRROR = {
    "normal": "normal",
    "logistic": "logistic",
    "smallest": "largest",
    "largest": "smallest",
}


def _from_tail(law: _Law, z: npt.NDArray, t: npt.NDArray) -> npt.NDArray:
    """The log of the probability from ``z``, at or above 0, to ``z + t``."""
    out = np.array(law.log_above(z), dtype=float)
    ends = np.isfinite(t)
    out[ends] += _log1mexp(-law.survival_change(z[ends], t[ends]))
    return out


def _log_mass(
    laws: tuple[_Law, _Law],
    low: npt.NDArray,
    high: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """The log of the probability from ``low`` to ``high``, ``t`` further on,
    under the first of ``laws``, the second being its mirror image."""
    law, mirror = laws
    out = np.zeros(len(t))
    upper = low >= 0
    lower = ~upper & (high <= 0)
    out[upper] = _from_tail(law, low[upper], t[upper])
    out[lower] = _from_tail(mirror, -high[lower], t[lower])
    # About the mode: by the integral of the density where it is short
    short = ~upper & ~lower & (t < 1.0)
    points = low[short, None] + t[short, None] * _AT
    density = np.exp(law.log_density(points)) @ _WEIGHT
    out[short] = np.log(t[short]) + np.log(density)
    long = ~upper & ~lower & ~short
    outside = np.exp(mirror.log_above(-low[long]))
    out[long] = np.log1p(-outside - np.exp(law.log_above(high[long])))
    return out


def _given_the_window(
    law: _Law, z: npt.NDArray, t: tuple[npt.NDArray, ...], exact: npt.NDArray
) -> npt.NDArray:
    """The log of the probability of each range given its window, or of an
    ``exact`` failure's density, from the start of the window, ``z`` at or
    above 0. ``t`` holds the lengths from there to the start of the range,
    from that to its end and across the window."""
    to_start, across, window = t
    out = np.empty(len(z))
    at, late = z[exact], to_start[exact]
    out[exact] = law.log_hazard(at) + law.density_change(at, late)
    out[~exact] = law.survival_change(z[~exact], to_start[~exact])
    ends = ~exact & np.isfinite(across)
    from_start = law.survival_change(z[ends] + to_start[ends], across[ends])
    out[ends] += _log1mexp(-from_start)
    limited = np.isfinite(window)
    inside = law.survival_change(z[limited], window[limited])
    out[limited] -= _log1mexp(-inside)
    return out


def _member_terms(
    name: str, rows: Rows, spans: Spans, m: npt.NDArray, s: npt.NDArray
) -> npt.NDArray:
    """Each row's log-likelihood at the location ``m`` and scale ``s``, two
    columns, on the scale of ``rows``, whose lengths are ``spans``."""
    laws = _LAWS[name], _LAWS[_MIRROR[name]]
    shape = np.broadcast_shapes(m.shape, rows.start.shape)
    out = np.empty(shape)
    upper, lower = rows.tl >= m, rows.tr <= m

    def of(mask: npt.NDArray, *values: npt.NDArray) -> list[npt.NDArray]:
        return [np.broadcast_to(v, shape)[mask] for v in values]

    # A window in the upper tail, one in the lower, mirrored, and the others
    late, across, early, window = spans
    if upper.any():
        size, at, tl, exact = of(upper, s, m, rows.tl, rows.exact)
        lengths = tuple(v / size for v in of(upper, late, across, window))
        out[upper] = _given_the_window(
            laws[0], (tl - at) / size, lengths, exact
        )
    if lower.any():
        size, at, tr, exact = of(lower, s, m, rows.tr, rows.exact)
        lengths = tuple(v / size for v in of(lower, early, across, window))
        out[lower] = _given_the_window(
            laws[1], (at - tr) / size, lengths, exact
        )
    about = ~(upper | lower)
    if about.any():
        size, at, exact = of(about, s, m, rows.exact)
        low, high, first, last = (
            (v - at) / size for v in of(about, *rows[:4])
        )
        inside, whole = (v / size for v in of(about, across, window))
        terms = np.array(laws[0].log_density(low), dtype=float)
        part = ~exact
        terms[part] = _log_mass(laws, low[part], high[part], inside[part])
        part = np.isfinite(first) | np.isfinite(last)
        terms[part] -= _log_mass(laws, first[part], last[part], whole[part])
        out[about] = terms
    return out - np.where(rows.exact, np.log(s), 0.0)


def _log_hazard_over(
    laws: tuple[_Law, _Law],
    low: npt.NDArray,
    high: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray:
    """The log of the cumulative hazard from ``low`` to ``high``, ``t``
    further on, under the first of ``laws``, the second being its mirror
    image: to its own relative precision however far out either is, from the
    survival's own change in the upper tail and from the probability that is
    passed below it."""
    law = laws[0]
    out = np.where(t > 0, np.inf, -np.inf)
    ends = (t > 0) & (high < np.inf)
    upper, lower = ends & (low >= 0), ends & (low < 0)
    out[upper] = np.log(-law.survival_change(low[upper], t[upper]))
    alive = law.log_above(low[lower])
    passed = _log_mass(laws, low[lower], high[lower], t[lower]) - alive
    share = np.exp(passed)
    hazard = np.where(
        share < 0.5,
        -np.log1p(-np.minimum(share, 0.5)),
        alive - law.log_above(high[lower]),
    )
    out[lower] = np.where(share < 1e-16, passed, np.log(hazard))
    return out


#: The log of a chance that is nothing beside 1, in doubles.
_NEXT_TO_NONE = -40.0


def _terms_with_ratio(
    name: str,
    rows: Rows,
    spans: Spans,
    m: npt.NDArray,
    s: npt.NDArray,
    hr: float,
) -> npt.NDArray:
    """:func:`_member_terms` with a known hazard ratio ``hr``: the cumulative
    hazard is ``hr`` times as large everywhere. So the mirror image of a law
    is not the law of the mirrored ages, and each row is told by its hazards:
    to the start of its range, across that, and across its window."""
    laws = _LAWS[name], _LAWS[_MIRROR[name]]
    shape = np.broadcast_shapes(m.shape, rows.start.shape)
    size, at = (np.broadcast_to(v, shape).ravel() for v in (s, m))
    start, end, tl, tr = (
        (np.broadcast_to(v, shape).ravel() - at) / size for v in rows[:4]
    )
    late, across, _, window = (
        np.broadcast_to(v, shape).ravel() / size for v in spans
    )
    exact = np.broadcast_to(rows.exact, shape).ravel()

    def log_failed(*over: npt.NDArray) -> npt.NDArray:
        """The log of the chance to fail over it, alive at its start."""
        log_hazard = np.log(hr) + _log_hazard_over(laws, *over)
        # (the two are one where the hazard is below the least double)
        failed = _log1mexp(np.exp(log_hazard))
        return np.where(log_hazard < -700.0, log_hazard, failed)

    out = -hr * np.exp(_log_hazard_over(laws, tl, start, late))
    out -= log_failed(tl, tr, window)
    part = ~exact
    out[part] += log_failed(start[part], end[part], across[part])
    z = start[exact]
    out[exact] += np.log(hr) + np.where(
        z >= 0,
        laws[0].log_hazard(z),
        laws[0].log_density(z) - laws[0].log_above(z),
    )
    out = out.reshape(shape) - np.where(rows.exact, np.log(s), 0.0)
    # Where next to none have failed by the end of the window the ratio
    # cancels, and the logs of the chances, which can be of the size of 1e12
    # there, are not to be subtracted from one another
    few = (laws[1].log_above(-tr) < _NEXT_TO_NONE).reshape(shape)
    if few.any():
        out[few] = _member_terms(name, rows, spans, m, s)[few]
    return out


#: The most terms (members times rows) of a log-likelihood held at once.
_AT_ONCE = 200_000


def log_likelihood_of(
    name: str,
    rows: Rows,
    places: npt.ArrayLike,
    spreads: npt.ArrayLike,
    hr: float = 1.0,
) -> npt.NDArray:
    """The log-likelihood of ``rows`` at each location in ``places`` and
    scale in ``spreads`` of the family ``name`` (a key of ``_FAMILIES``; on
    the logs of the ages for the families that are), with a known hazard
    ratio ``hr``.

    A probability inside a window is worked out from the window's end nearer
    to the mode, and never as a difference of two that agree in most of their
    digits, so it holds however far out the member is. The package's own
    likelihood is made for a member near the data: a Weibull of shape 4e-16
    came out 0.54 too high, above every law it could tend to."""
    law, logs = _FAMILIES[name][:2]
    scaled, spans, middle, wide, density = _scaled(rows, logs)
    wide = wide or 1.0
    m, s = np.broadcast_arrays(
        (np.atleast_1d(np.asarray(places, dtype=float)) - middle) / wide,
        np.atleast_1d(np.asarray(spreads, dtype=float)) / wide,
    )
    out = np.empty(len(m))
    # (a few members at a time, where the rows are many)
    each = max(_AT_ONCE // max(len(scaled.n), 1), 1)
    with np.errstate(all="ignore"):
        for k in range(0, len(m), each):
            some = slice(k, k + each), None
            members = law, scaled, spans, m[some], s[some]
            terms = (
                _member_terms(*members)
                if hr == 1
                else _terms_with_ratio(*members, hr)
            )
            out[k : k + each] = np.sum(scaled.n * terms, axis=1) + density
    return np.where(np.isnan(out), -np.inf, out)


# The families, and what a fit asks
# ---------------------------------


def _law_behind(dist: Any) -> str:
    """The key of ``_FAMILIES`` for ``dist``: its own, or that of the law
    whose failures a discrete one counts in whole steps; ``""`` for any other
    distribution."""
    if not is_own(dist):
        return ""
    name = type(dist).__name__
    if name == "DiscreteWeibull_":
        return "Weibull_"
    if name == "DiscretizedFitter":
        name = type(dist.dist).__name__
    return name if name in _FAMILIES else ""


def truncated_rows(dist: Any, data: Any) -> Rows | None:
    """The rows of ``data`` as ``dist`` reads them, or ``None`` where no
    window has a limit inside its support."""
    low, high = (float(v) for v in dist.support)
    tl, tr = np.asarray(data.tl, float), np.asarray(data.tr, float)
    if not (((tl > low) & np.isfinite(tl)) | (tr < high)).any():
        return None
    behind = _law_behind(dist)
    freely = behind != "" and not _FAMILIES[behind][1]
    rounding = rounding_share("age" if freely else "log")
    return rows_of(data, (low, high), dist.discrete, rounding)


def rows_that_say(dist: Any, data: Any) -> npt.NDArray:
    """Which rows of ``data`` those of :func:`truncated_rows` are."""
    low, high = (float(v) for v in dist.support)
    return _every_row(data, (low, high), dist.discrete)[1]


def place_and_spread(dist: Any, params: npt.ArrayLike) -> tuple[float, float]:
    """The location and scale of a member of a location-scale family, on the
    scale of :func:`log_likelihood_of`, from its ``params``."""
    first, second = (float(v) for v in np.asarray(params, dtype=float))
    with np.errstate(all="ignore"):
        if type(dist).__name__ == "DiscreteWeibull_":
            return -float(np.log(-np.log(first))) / second, 1.0 / second
        if _law_behind(dist) in ("Weibull_", "LogLogistic_"):
            return float(np.log(first)), 1.0 / second
    return first, second


def params_at(dist: Any, place: float, spread: float) -> npt.NDArray:
    """The ``params`` of the member at ``place`` and ``spread``; a scale too
    small for a float is nan."""
    with np.errstate(all="ignore"):
        if type(dist).__name__ == "DiscreteWeibull_":
            shape = 1.0 / spread
            return np.array([np.exp(-np.exp(-place * shape)), shape])
        if _law_behind(dist) in ("Weibull_", "LogLogistic_"):
            scale = np.exp(place)
            return np.array([scale if scale > 0 else np.nan, 1.0 / spread])
    return np.array([place, spread])


def _units_beside(rows: Rows) -> tuple[float, float]:
    """Where the ranges meet at one age: the units that failed by then, and
    those that failed after it."""
    latest, earliest = _shared_age(rows)
    before = (rows.end < rows.tr) & (rows.end == earliest)
    after = (rows.start > rows.tl) & (rows.start == latest)
    return float(np.sum(rows.n[before])), float(np.sum(rows.n[after]))


def _share_before(rows: Rows) -> float:
    """The share of those units (:func:`_units_beside`) that failed by
    then."""
    before, after = _units_beside(rows)
    return before / (before + after)


def _only_touch(rows: Rows) -> bool:
    """Whether the ranges only meet at one age ``c``, where ``u`` units' end
    and ``v`` others' start, in a way that leaves the likelihood without a
    maximum.

    Take a range ``(p, c]`` with the window ``(l, r]``. Its probability
    given the window is at most that of ``(l, c]``. That only rises where
    the window starts earlier, as :math:`(x - e) / (y - e) \\le x / y` for
    :math:`x \\le y`, and where it ends earlier, though not before ``c``.
    A range that starts at ``c`` is the mirror image. So where one window
    ``(l*, r*]`` starts no later and ends no later than those of the ranges
    that end at ``c``, and starts no earlier and ends no earlier than those
    of the ranges that start there, no law gives any of them more than it
    has in that window. The likelihood is then at most that of ``u`` units
    failing by ``c`` and ``v`` after it, whose best is the shares ``u`` and
    ``v`` are of the units.

    Failures gathering at the age tend to those shares, whatever the
    windows. None of the family has them if some step above gives anything
    away: another row, which each member gives less than 1, or a range or a
    window that is not all of its side of ``c`` or not that window. Without
    a window at all the one window is the whole line."""
    latest, earliest = _shared_age(rows)
    if rows.exact.any() or latest != earliest:
        return False
    ends = (rows.end < rows.tr) & (rows.end == earliest)
    starts = (rows.start > rows.tl) & (rows.start == latest)
    first, last = np.max(rows.tl[starts]), np.max(rows.tr[starts])
    if (rows.tl[ends] < first).any() or (rows.tr[ends] < last).any():
        return False
    whole = (rows.tl == first) & (rows.tr == last)
    whole &= np.where(ends, rows.start == first, rows.end == last)
    return bool((~(ends | starts) | ~whole).any())


def _outgrows(rows: Rows, hr: float = 1.0, logs: bool = False) -> bool:
    """Whether the likelihood of a ``GumbelLEV`` has no upper limit for an
    exact failure at the end ``x`` of its own window (:func:`at_own_end`), or
    with ``logs`` that of a Frechet, a ``GumbelLEV`` on the log of the ages.

    Put the mode at the earliest end ``e`` of a range that ends inside its
    window, and let the scale ``s`` fall to 0. The density at ``x`` given the
    window is then :math:`e^{(e - x) / s} / s`, and a range that starts at
    ``p`` after ``e`` loses a factor of :math:`e^{-(p - e) / s}`, or
    :math:`e^{-(p - l) / s}` where its window starts at ``l`` after ``e``;
    ``e`` explains all the others. So the log-likelihood grows as the sum of
    those exponents, where it is above 0. Where it is 0 it grows as the log
    of ``1 / s``, once for each exact failure. (A known hazard ratio ``hr``
    raises the survival function to that power, and multiplies the exponents
    of what is lost: the density at ``x`` given the window is the same, as
    there nearly every unit survives.)"""
    gain, net = _net_gain(rows, hr, logs)
    if not gain > 0:
        return False
    if abs(net) > 1e-9 * gain:
        return net > 0
    e, gains, x, losses, p, start = _at_the_mode(rows, hr)
    return _no_less(gains, np.full(len(x), e), x, losses, p, start, logs)


def _at_the_mode(rows: Rows, hr: float) -> tuple:
    """For :func:`_outgrows`: ``e``, the counts and ages of the failures at
    their own windows' ends before it, and the counts, starts and windows'
    starts of the ranges that start after it."""
    _, e = _shared_age(rows)
    own = rows.exact & (rows.end == rows.tr) & (rows.end < e)
    late = (rows.start > rows.tl) & (rows.start > e)
    start = np.maximum(rows.tl, e)[late]
    ages = rows.end[own], hr * rows.n[late], rows.start[late], start
    return e, rows.n[own], *ages


def _net_gain(rows: Rows, hr: float, logs: bool) -> tuple[float, float]:
    """What the failures of :func:`_at_the_mode` gain, times ``s``, and that
    less what the ranges there lose; ``(0, 0)`` where there is no gain."""
    e, gains, x, losses, p, start = _at_the_mode(rows, hr)
    if np.isinf(e) or not len(x):
        return 0.0, 0.0
    if logs:
        gain = float(np.sum(gains * np.log(e / x)))
        return gain, gain - float(np.sum(losses * np.log(p / start)))
    gain = float(np.sum(gains * (e - x)))
    return gain, gain - float(np.sum(losses * (p - start)))


#: The most units whose gain and loss are compared in exact arithmetic
_MOST_COUNTED = 1000


def _no_less(
    gains: npt.NDArray,
    e: npt.NDArray,
    x: npt.NDArray,
    losses: npt.NDArray,
    p: npt.NDArray,
    start: npt.NDArray,
    logs: bool,
) -> bool:
    """Whether the sum of ``gains (e - x)`` is no less than that of
    ``losses (p - start)``, exactly, for ages as given: at 1, 2 and 3 both
    are 1, and rounding must not settle it. With ``logs`` the ages are their
    logs, and the powers of the ages are compared. ``False`` where there are
    too many units, or no whole numbers of them, to tell."""
    counts = np.concatenate([gains, losses])
    if np.sum(counts) > _MOST_COUNTED:
        return False
    if logs and not np.all(counts == np.round(counts)):
        return False
    sides = []
    for n, high, low in ((gains, e, x), (losses, p, start)):
        total = Fraction(1) if logs else Fraction(0)
        for k, a, b in zip(n.tolist(), high.tolist(), low.tolist()):
            if logs:
                total *= (Fraction(a) / Fraction(b)) ** int(k)
            else:
                total += Fraction(k) * (Fraction(a) - Fraction(b))
        sides.append(total)
    return sides[0] >= sides[1]


def _gathers_before(
    rows: Rows, tied: float = 0.0, failed: float = 1.0
) -> bool:
    """Whether the likelihood has no upper limit for an exact failure at the
    end ``x`` of its own window (:func:`at_own_end`), for a family whose law
    can start at any age, with a finite density after it.

    Take ``x`` the earliest such failure, and a law that starts there, in the
    limit where a density that rises to ``x`` at the rate ``r``, ever faster,
    has ever less of the failures. Given a failure by ``x``, its density at
    ``x`` is ``r``, without end. Every range that reaches past ``x`` keeps
    its chance, and one whose window ends by ``x`` has it all where it
    reaches that end. So the log-likelihood rises without end where no range
    ends before ``x`` inside its window. (Where the earliest such end ``e``
    is after ``x`` the law can start between the two.)

    Where ``e`` is ``x`` itself, units known only to have failed by ``x``
    each lose the log of ``r`` that each failure at its own end gains
    (``failed`` times it), and exact failures at ``x`` in longer windows lose
    ``tied`` times it: the gains must be the more.

    There is a limit in every other case for the GeneralizedGamma and the
    GeneralizedF, whose density on the log of the age is log-concave. Its
    rate given a failure by then, ``r``, falls with the age and is above the
    density's own slope, so a range that ends at ``e`` before ``x`` loses
    ``r(x) (x - e)`` at least where the failure at ``x`` gains the log of
    ``r(x)``."""
    own = rows.exact & (rows.end == rows.tr)
    if not own.any():
        return False
    x = float(np.min(rows.end[own]))
    _, e = _shared_age(rows)
    if x != e:
        return x < e
    here = rows.end == x
    inside = here & (rows.end < rows.tr)
    gained = float(np.sum(rows.n[here & own]))
    lost = tied * float(np.sum(rows.n[inside & rows.exact]))
    lost += failed * float(np.sum(rows.n[inside & ~rows.exact]))
    return gained > lost * (1.0 + 1e-9)


#: The families whose law can start at the failure itself: how many times the
#: log of the distance to it an exact failure there in a longer window loses,
#: and a unit known only to have failed by then (:func:`_gathers_before`).
_STARTS_AT = {
    "Uniform_": (0.0, 1.0),
    "Exponential_": (0.0, 1.0),
    "Rayleigh_": (1.0, 2.0),
}


def own_end_proves_none(
    dist: Any,
    data: Any,
    offset: bool = False,
    lfp: bool = False,
    hr: float = 1.0,
) -> str | None:
    """What the refusal of ``data`` says, where a failure at the very end of
    its own window (``x`` equal to its ``tr``) proves that the likelihood of
    ``dist`` rises without end; ``None`` where it does not, or for a family
    this does not know.

    - ``GeneralizedGamma`` and ``GeneralizedF``: :func:`_gathers_before`,
      as they tend to a power law that starts at any age;
    - a ``Uniform``, and an ``Exponential`` or a ``Rayleigh`` with an
      ``offset``: the same, with the start of the support for that of the
      law, so no window may end before it;
    - ``ExpoWeibull``: it tends to every Frechet as ``beta`` falls to 0 and
      ``mu`` grows, so :func:`_outgrows` on the logs of the ages;
    - ``GumbelLEV``: :func:`_outgrows`.

    With a limited share (``lfp``) the fit has every one of those laws too,
    as the share tends to 1, and an ``offset`` leaves the order of the ages
    as it is. A family with an offset that this does not know (a Weibull) can
    have no upper limit on any data, and its fits say so."""
    name = type(dist).__name__
    ends = np.asarray(data.tr, dtype=float)
    if dist.discrete or not np.isfinite(ends).any() or not is_own(dist):
        return None
    starts = name in _STARTS_AT and (offset or name == "Uniform_")
    anywhere = name in ("GeneralizedGamma_", "GeneralizedF_")
    extreme = name in ("ExpoWeibull_", "GumbelLEV_") and not offset
    if not (starts or anywhere or extreme):
        return None
    free = offset or name in ("Uniform_", "GumbelLEV_")
    rows = rows_of(data, (-np.inf, np.inf) if free else (0.0, np.inf))
    if not at_own_end(rows):
        return None
    x = float(np.min(rows.end[rows.exact & (rows.end == rows.tr)]))
    if starts:
        counted = np.asarray(data._likelihood_counts(), dtype=float) > 0
        if np.min(ends[counted]) < x or not _gathers_before(
            rows, *_STARTS_AT[name]
        ):
            return None
        way = "its support starts ever closer to that time"
    elif anywhere:
        if not _gathers_before(rows):
            return None
        way = (
            "the distribution tends to one that starts there, which still "
            "explains every other observation"
        )
    else:
        if not _outgrows(rows, hr, name == "ExpoWeibull_"):
            return None
        e = _shared_age(rows)[1]
        way = f"the failures gather at {e:g}, later than that time"
    return no_maximum_refusal(
        dist.name,
        f"a failure at the end of its own window (x and its tr both {x:g}) "
        f"raises it without end as {way}",
        "Give such a failure as an interval that ends there, or give its "
        "window's true end if that is later",
    )


#: The families whose hazard, on their scale, rises, is strictly convex and
#: has a concave log, which :func:`failures_came` is proven for.
_HAZARD_RISES = ("Normal_", "LogNormal_", "Gumbel_", "Weibull_")

#: How far from the middle of the time watched the failures' mean must be, as
#: a share of the ages' spread, for the data to say on which side it is: more
#: than the sums can be off by.
_APART = 1e-9


def failures_came(rows: Rows, logs: bool) -> str:
    r"""``"early"`` where exact failures and running units that all entered
    late leave the likelihood of a family of ``_HAZARD_RISES``, on the logs
    of the ages with ``logs``, with no maximum because the failures came
    early; ``"late"`` where they came late, and it has one unless one age
    explains every row (:func:`settled`); ``""`` for other rows, and for a
    tie.

    With ``y`` the age (its log), ``n(v)`` units watched at ``v`` and ``a(v)``
    the hazard in ``y``, the log-likelihood is

    .. math::
        \sum_{\text{failures}} \log a(y) - \int n(v)\, a(v)\, dv .

    A Gumbel's and a Weibull's hazard is :math:`e^{y/s}` times a constant,
    and a Normal's and a LogNormal's rises, is strictly convex and has a
    concave log too (Sampford 1953). So where the failures' mean ``y`` is no
    later than the middle ``m`` of the time watched (the mean of ``v`` with
    weight ``n(v)``), the mean of ``log a`` over the failures is at most
    ``log a(m)``, which is below the log of ``A``, the mean of ``a`` with
    weight ``n(v)``. With ``d`` failures and a time ``T`` watched, the whole
    is then below ``d log A - T A``, and that is at most ``d log(d / T) - d``:
    what the law with a constant hazard in ``y`` has, which none of the family
    is and all tend to as they spread out. (A known hazard ratio multiplies
    ``a``, and changes nothing here.)

    Where the mean is later there is a maximum. Of the limits of the family
    these rows leave only that law, if one age does not explain them all. And
    near it some members are more likely. Far out ``log a`` is ``log(d / T) +
    e (y - m)`` for a small ``e > 0``, and terms that are smaller still, so
    the log-likelihood is the law's plus ``e`` times ``d`` times what the
    mean is above ``m`` by: more than the law's, if by less than a fit's
    tolerance where the two means are close.

    A tie is left alone, within what the ages and the sums can be off by: the
    ages are taken from the first of them, and divided by their spread."""
    ran = np.isfinite(rows.start) & (rows.exact | np.isinf(rows.end))
    if not (
        rows.exact.any()
        and ran.all()
        and np.isfinite(rows.tl).all()
        and np.isinf(rows.tr).all()
    ):
        return ""
    y, entry, seen = rows.start, rows.tl, rows.start - rows.tl
    first, size = float(np.min(entry)), float(np.max(np.abs([y, entry])))
    y, entry = y - first, entry - first
    if logs:
        # (from the ages' own differences: logs of ages close together, and
        # far from 1, keep few digits of theirs)
        y, entry = np.log1p(y / first), np.log1p(entry / first)
        seen, size = np.log1p(seen / rows.tl), 1.0
    wide = float(np.max(y))
    seen = rows.n * seen / wide
    middle = np.sum(seen * (y + entry)) / (2.0 * np.sum(seen))
    mean = np.average(y[rows.exact], weights=rows.n[rows.exact])
    # what the last digits of the ages as given can move either mean by
    digits = 8.0 * np.finfo(float).eps * size
    if abs(mean - middle) > _APART * wide + digits:
        return "late" if mean > middle else "early"
    return ""


#: The families that :func:`one_entry_came` is proven for.
_ONE_ENTRY = ("Logistic_", "LogLogistic_")


def _entered_at_one(rows: Rows) -> bool:
    """Whether the rows are failures at known ages and running units, one
    failure at least, that all entered at one age and in no window that
    ends."""
    ran = np.isfinite(rows.start) & (rows.exact | np.isinf(rows.end))
    return bool(
        rows.exact.any()
        and ran.all()
        and np.isfinite(rows.tl).all()
        and np.isinf(rows.tr).all()
        and np.ptp(rows.tl) == 0
    )


def _since_entry(rows: Rows, logs: bool) -> npt.NDArray:
    """The times from the entry, of the logs of the ages with ``logs`` (from
    the ages' own differences, as in :func:`failures_came`)."""
    since = rows.start - rows.tl
    return np.log1p(since / rows.tl) if logs else since


def best_with_spread_held(
    dist: Any, data: Any, params: npt.ArrayLike
) -> npt.NDArray | None:
    """The best member of a Logistic or a LogLogistic with the spread of
    ``params``, on failures and running units that all entered at one age;
    ``None`` for other data, and where that spread has no best member.

    With the slope ``a`` held and a failure counted twice, the chances to
    live on from the entry to where each unit was last seen sum to the number
    of units at the best place, and at no other (step 1 of Theorem 7a of
    ``docs/proofs/truncated.rst``): the sum falls as ``c``, the log odds to
    have failed by the entry, rises. There is one just where ``a`` is above
    the slope that :func:`one_entry_came` gives. A search can stop short of
    it where ``c`` is large and the likelihood nearly level."""
    behind = _law_behind(dist)
    rows = truncated_rows(dist, data) if behind in _ONE_ENTRY else None
    if rows is None or not _entered_at_one(rows):
        return None
    logs = _FAMILIES[behind][1]
    slope = 1.0 / place_and_spread(dist, params)[1]
    if not 0 < slope < np.inf:
        return None
    gone = slope * _since_entry(rows, logs)
    twice = rows.n * np.where(rows.exact, 2.0, 1.0)
    units = float(np.sum(rows.n))

    def over(c: float) -> float:
        lasts = -np.logaddexp(log_expit(-c), log_expit(c) + gone)
        return float(np.sum(twice * np.exp(lasts)) / units - 1.0)

    # (past 36 a double cannot tell the chance to have failed from 1)
    low, high = -1.0, 36.0
    while over(low) < 0 and low > -1e6:
        low *= 2.0
    if not over(low) > 0 > over(high):
        return None
    c = float(brentq(over, low, high))
    entry = float(np.log(rows.tl[0]) if logs else rows.tl[0])
    return params_at(dist, entry - c / slope, 1.0 / slope)


def one_entry_came(rows: Rows, logs: bool) -> tuple[str, float]:
    r"""For a Logistic, or a LogLogistic with ``logs``, on exact failures and
    running units that all entered at one age: ``"early"`` where the
    likelihood has no maximum, as no member is as likely as the law with a
    constant hazard after the entry (in the log of the age with ``logs``);
    ``"late"`` where there is one, unless one age explains every row
    (:func:`settled`); ``""`` for other rows and for a tie. And the slope
    ``a`` up to which no member with that slope held has a best place.

    With ``t`` the time from the entry (of the logs), ``d`` failures and
    ``T`` the sum of all ``t``, the best constant hazard is ``H = d / T``. A
    failure counts twice in ``W(a)``, the sum of :math:`e^{-a t}`, which falls
    to the number of units at one ``a``. There is a maximum just where ``H``
    is above that (Theorem 7a of ``docs/proofs/truncated.rst``), which is
    ``W(H)`` below the number of units. It says nothing with a known hazard
    ratio."""
    if not _entered_at_one(rows):
        return "", np.nan
    t = _since_entry(rows, logs)
    size = 1.0 if logs else float(np.max(np.abs(rows.start)))
    units, twice = np.sum(rows.n), rows.n * np.where(rows.exact, 2.0, 1.0)
    best = np.sum(rows.n[rows.exact]) / np.sum(rows.n * t)

    def over(a: float) -> float:
        return float(np.sum(twice * np.exp(-a * t)) / units - 1.0)

    # What rounding can do to ``apart``. Each ``t`` is within ``4 eps size`` of
    # its own (the ages as given are off by half a digit, their difference
    # and its log by a few more), so ``best`` is within that times ``best *
    # units / d`` of itself, relatively. As ``a t e^(-a t) <= 1 / e``, a share
    # moves by at most ``best`` times what ``t`` does, and by the relative
    # change of ``best``. A failure counts twice, and the sums themselves
    # round by a few digits for each row: less than ``_APART`` up to a
    # million rows. Nearer than all of that is a tie, of which nothing is said.
    eps = float(np.finfo(float).eps)
    failed = np.sum(rows.n[rows.exact])
    digits = 16.0 * eps * size * best * (1.0 + units / failed)
    apart = over(best)
    if not abs(apart) > _APART + digits:
        return "", np.nan
    top = best
    while over(top) > 0:
        top *= 2.0
    return "late" if apart < 0 else "early", float(brentq(over, 0.0, top))


#: The other families that can gather their failures at any time, with a
#: hazard past it, and one backwards in time before it, that grow without end
#: as they do. So a time that explains every row (:func:`settled`) leaves them
#: with no maximum as well. So do ranges that only touch (:func:`_only_touch`),
#: as they gather with any share of the failures before the time. Nothing else
#: is proven here of their truncated data, which are fitted, and the search
#: says what it finds.
_GATHER = (
    "BirnbaumSaunders_",
    "InverseGaussian_",
    "Gamma_",
    "Beta_",
    "Gompertz_",
)


def windows_prove_none(dist: Any, data: Any, hr: float = 1.0) -> Answer | None:
    """Whether truncated ``data`` prove that the likelihood of ``dist``, of a
    location-scale family or a discrete one made of it, has no maximum: why,
    and the simpler law that a fit made all the same runs to, where there is
    one (``_maximum_exists.Answer``). ``None`` where they do not, for any
    other distribution, and for data without windows. The data must lie
    inside the support. (Of any other distribution, only units all looked at
    once, at one age, are read (:func:`_why_level`), and of ``_GATHER`` one
    time that explains every row or that all their ranges touch.)

    Every reason but the last holds row by row, by comparisons of the ages
    alone; that one, :func:`failures_came`, compares two means of them, or
    :func:`one_entry_came` two sums. All but the last of these hold with a
    known hazard ratio ``hr`` too: it only raises the survival function of
    every law to a power."""
    rows = truncated_rows(dist, data)
    if rows is None or not is_own(dist):
        return None
    refusal = _why_level(dist, rows)
    if refusal is not None:
        return Answer(refusal=refusal, level=True)
    behind = _law_behind(dist)
    if not behind:
        if type(dist).__name__ in _GATHER:
            spread = spread_of_any_share(dist)
            if settled(rows) is False:
                return Answer(refusal=_one_time_explains(dist, rows, spread))
            if _only_touch(rows):
                # (with the law that a fit made all the same runs to)
                level = _shares(*_units_beside(rows))
                gathers = LimitLaw(level, "failures that gather at one age")
                return Answer(_why_touching(dist, rows, spread), gathers)
        return None
    refusal = _why_none(dist, behind, rows, hr)
    if refusal is not None:
        # (with no row that says more than its window, all fit equally well)
        return Answer(refusal=refusal, level=not len(rows.n))
    refusal = _why_simpler(dist, behind, rows, hr)
    if refusal is None:
        return None
    return Answer(refusal, limit_to_beat(dist, data))


def _why_none(dist: Any, behind: str, rows: Rows, hr: float) -> str | None:
    """What the refusal of ``rows`` says, where they leave a fit nowhere to
    go: many answers are equally good, or the likelihood rises without end;
    ``None`` elsewhere."""
    name, spread = dist.name, spread_parameter(behind)
    if not len(rows.n):
        return no_maximum_refusal(
            name,
            "every observation only says that a unit failed inside its own "
            f"truncation window, which every {name} explains equally well",
            "Provide observations that say more: failures at a known time, "
            "or units known to have failed, or still running, by a time "
            "inside their windows",
            wrong="has no single best answer",
        )
    if settled(rows) is False:
        return _one_time_explains(dist, rows, spread)
    if behind == "GumbelLEV_" and _outgrows(rows, hr):
        return no_maximum_refusal(
            name,
            "a failure at the end of its own window (x equal to its tr) "
            f"raises it without end as {spread} falls to 0",
            "Give such a failure as an interval that ends there, or fix "
            f"{spread} with `fixed={{'{spread}': ...}}`",
        )
    return None


def _one_time_explains(dist: Any, rows: Rows, spread: str) -> str:
    """The refusal of ``rows`` that one time explains (:func:`settled`)."""
    latest, earliest = _shared_age(rows)
    when = range_in_words(
        latest, earliest, "value" if dist.discrete else "time"
    )
    if latest == earliest or (dist.discrete and earliest == latest + 1):
        when = f"{earliest:g}"
    return one_time_refusal(dist.name, when, spread)


def _why_touching(dist: Any, rows: Rows, spread: str) -> str:
    """The refusal of ``rows`` that only touch (:func:`_only_touch`)."""
    at, share = _shared_age(rows)[0], _share_before(rows)
    return touching_refusal(dist.name, at, share, spread, dist.discrete)


def _why_simpler(
    dist: Any, behind: str, rows: Rows, hr: float = 1.0
) -> str | None:
    """What the refusal of ``rows`` says, where a law that no member reaches
    explains them as well as any could; ``None`` elsewhere."""
    spread, logs = spread_parameter(behind), _FAMILIES[behind][1]
    if behind in _HAZARD_RISES and failures_came(rows, logs) == "early":
        rate = "a rate that falls as one over the age"
        return no_maximum_refusal(
            dist.name,
            "every unit entered late, and the failures came no later than at "
            f"{rate if logs else 'a constant rate'}, so the likelihood keeps "
            f"increasing as the {dist.name} spreads out without end",
            late_entry_advice(
                "watched from the start (without a tl)",
                f"fix {spread} with `fixed={{'{spread}': ...}}`",
            ),
        )
    if behind in _ONE_ENTRY and hr == 1:
        came, slope = one_entry_came(rows, logs)
        if came == "early":
            return _why_one_entry(dist, spread, logs, slope)
    if _only_touch(rows):
        return _why_touching(dist, rows, spread)
    side = spread_out_fits(rows)
    if not side:
        return None
    return no_maximum_refusal(
        dist.name,
        "no unit is known to have failed between two times, and a "
        "distribution spread ever wider, with nearly all of its failures "
        f"{side} every time in the data, explains the data ever better, and "
        f"no {dist.name} reaches that limit",
        "Provide a failure at a known time, or between two known ones",
    )


def _why_one_entry(dist: Any, spread: str, logs: bool, slope: float) -> str:
    """The refusal of rows that :func:`one_entry_came` calls early."""
    rate = "a rate that falls as one over the age" if logs else "a constant"
    if not logs:
        rate += " rate"
    place = "alpha falls to 0" if logs else "mu falls without end"
    # (the slope is beta itself, and 1 / sigma. A twentieth further on: just
    # past it the best place is far out, and a search does not end there)
    slope *= 1.05
    held = f"above {slope:.4g}" if logs else f"below {1.0 / slope:.4g}"
    return no_maximum_refusal(
        dist.name,
        f"every unit entered at the same age, and {rate} from there on "
        f"explains the failures better than any {dist.name} does, so the "
        f"likelihood keeps increasing as {place}",
        late_entry_advice(
            "watched from the start (without a tl)",
            f"fix {spread} at a value {held} with "
            f"`fixed={{'{spread}': ...}}`",
        ),
    )


def windows_decide(
    dist: Any,
    data: Any,
    offset: bool,
    lfp: bool,
    zi: bool,
    fixed: dict[str, float] | None,
) -> bool:
    """Whether truncated ``data`` are read for a maximum, whatever their
    count of distinct failure times: the rows and windows say more.

    With the rows of :func:`settled`:

    - those of a location-scale family, and of a discrete one made of it,
      are. Where they prove that there is no maximum the fit is refused
      (:func:`windows_prove_none`), and where they prove nothing it is
      held to :func:`number_to_beat`;
    - with a limited share (``lfp``) or zero inflation (``zi``) they are
      where the rows that neither can explain settle a maximum: all but the
      units still running without an upper window limit, for the share, and
      but the zeros and the units found failed without a lower one, for the
      inflation. (A dropped row adds at most 0 to the log-likelihood.)
    - units all looked at once, at one age, are for every family that they
      leave without a single best answer (:func:`_why_level`);
    - those of ``_GATHER`` are, and refused where one age explains them all;
    - a Gompertz's are, and refused where one age explains them all or their
      ranges only touch at one; where some unit without an upper window limit
      had failed by an age, and was running at an earlier one after its entry,
      there is a maximum, and elsewhere the fit is held to the best of its
      limits (``windowed_gompertz.limit_of``).

    Everything else is left to the checks of data without windows: ``False``.
    """
    if offset or fixed:
        return False
    rows = truncated_rows(dist, data)
    if rows is None or not is_own(dist):
        return False
    behind, name = _law_behind(dist), type(dist).__name__
    if behind and (lfp or zi):
        if lfp:
            rows = rows.where(np.isfinite(rows.end) | np.isfinite(rows.tr))
        if zi:
            rows = rows.where(np.isfinite(rows.start) | np.isfinite(rows.tl))
        unlimited = behind == "GumbelLEV_" and at_own_end(rows)
        return settled(rows) is True and not unlimited
    if behind:
        return True
    if lfp or zi:
        return False
    if _why_level(dist, rows) is not None:
        return True
    return name in _GATHER


def _why_level(dist: Any, rows: Rows) -> str | None:
    """What the refusal of ``rows`` says where every one only tells on which
    side of one age, the same for all, a unit seen through one window, the
    same for all, failed; ``None`` elsewhere, and for a family that does not
    leave such data without a single best answer.

    The likelihood then depends on one number alone, the chance ``p`` of a
    failure by the age for a unit of that window, and is highest where ``p``
    is the share that had failed. A family of two parameters that can gather
    its failures at any time takes ``p`` as near to 1 and to 0 as wanted, by
    gathering in the window before the age and after it, and so on a whole
    curve of them ``p`` is the share. So does a NegativeBinomial, whose
    failures fall ever faster as its mean falls to 0, and rise ever faster as
    ``r`` and the mean grow. A BetaGeometric's only fall, which leaves ``p``
    above what evenly spread failures have it where the window ends. A share
    above that is had on a whole curve too (``docs/proofs/counts.rst``,
    Theorem 26a); one that is not is had by none, and left to the fit. (A
    known hazard ratio raises the survival function to a power, and changes
    none of this.)"""
    spread = spread_of_any_share(dist)
    at, earliest = _shared_age(rows)
    if not spread or at != earliest:
        return None
    before = (rows.start == rows.tl) & (rows.end == at)
    after = (rows.start == at) & (rows.end == rows.tr)
    window = float(rows.tl[0]), float(rows.tr[0])
    if not (
        (before | after).all()
        and (rows.tl == window[0]).all()
        and (rows.tr == window[1]).all()
    ):
        return None
    if type(dist).__name__ == "BetaGeometric_" and np.isfinite(window[1]):
        low = max(window[0], 0.0)
        even = (at - low) / (window[1] - low)
        if not _share_before(rows) > even + 1e-9:
            return None
    return one_age_refusal(dist.name, at, _share_before(rows), spread, window)


def best_limit(dist: Any, data: Any) -> Limit | None:
    """:func:`number_to_beat` for ``dist`` on truncated ``data``, or
    ``None`` for data without windows and for a distribution that is not of
    a location-scale family."""
    behind = _law_behind(dist)
    rows = truncated_rows(dist, data) if behind else None
    if rows is None:
        return None
    known, logs = settled(rows), _FAMILIES[behind][1]
    if known:
        return Limit(-np.inf)
    limit = number_to_beat(rows, logs)
    if known is None and behind in _HAZARD_RISES:
        limit = limit._replace(passed=failures_came(rows, logs) == "late")
    return limit


def limit_to_beat(
    dist: Any,
    surv_data: Any,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
) -> LimitLaw | None:
    """:func:`best_limit` as ``_maximum_exists.limit_to_beat`` gives it for
    data without windows: the law that a fit of truncated data has to beat to
    be a maximum. ``None`` where the rows prove that there is one, and for a
    fit with an option, a distribution of no location-scale family and data
    without windows, where this module knows no such law.

    A fit that is not above it is not the maximum. One that is proves that
    there is a maximum, only where :func:`limits_bound` holds."""
    if offset or lfp or zi or fixed:
        return None
    if type(dist).__name__ == "Gompertz_" and is_own(dist):
        # (imported here: it imports this module)
        from .windowed_gompertz import limit_to_beat as of_gompertz

        return of_gompertz(dist, surv_data)
    limit = best_limit(dist, surv_data)
    if limit is None or limit.passed or limit.log_likelihood == -np.inf:
        return None
    if _FAMILIES[_law_behind(dist)][1]:
        flat, power = "log age", "as a power of the age"
    else:
        flat, power = "age", "exponentially with the age"
    way, where = ("falls", "before") if limit.side > 0 else ("rises", "after")
    what = {
        "one age": "failures that all gather at one age",
        "flat": f"a law whose failures are equally likely at every {flat} "
        "inside a window",
        "power": f"a density that {way} {power} inside the windows, with "
        f"the other failures {where} every age in the data",
    }[limit.kind]
    # (what the sums round by counts against the fit)
    return LimitLaw(
        limit.log_likelihood + limit.rounding,
        what,
        "the data do not tell the distribution from that law, seen through "
        "their windows: it needs more failures at known times, or units "
        "seen through wider windows",
    )


def far_out(
    dist: Any, data: Any, log_likelihood: float = -np.inf
) -> dict[str, str]:
    """What a fit of ``dist`` to truncated ``data`` is told of the maximum
    (``known`` and ``advice`` of ``warn_unverified`` and
    ``warn_nearly_level``), where the rows prove that there is one but a law
    that no member reaches is all but as likely (``Limit.passed``); nothing
    elsewhere, nor for a fit whose ``log_likelihood`` is above that law's."""
    limit = best_limit(dist, data)
    if limit is None or not limit.passed or limit.beaten_by(log_likelihood):
        return {}
    behind = _law_behind(dist)
    spread, logs = spread_parameter(behind), _FAMILIES[behind][1]
    rate = "a rate that falls as one over the age"
    advice = late_entry_advice(
        "watched from the start (without a tl)",
        f"fix {spread} with `fixed={{'{spread}': ...}}`",
    )
    return {
        "known": "Every unit entered late, and the failures came later than "
        f"at {rate if logs else 'a constant rate'}, so there is a maximum, "
        "but it can be far from the data, where the likelihood is nearly "
        "level",
        "advice": advice[0].lower() + advice[1:],
    }


def limits_bound(dist: Any, data: Any) -> bool:
    """Whether no member of ``dist`` far out is more likely than
    :func:`best_limit`, so that one that is proves that there is a maximum:
    always, but for a ``GumbelLEV`` with a failure :func:`at_own_end` whose
    density is not known to be outweighed (:func:`_outweighed`)."""
    rows = truncated_rows(dist, data)
    return not (
        _law_behind(dist) == "GumbelLEV_"
        and rows is not None
        and at_own_end(rows)
        and not _outweighed(rows)
    )


def _outweighed(rows: Rows, hr: float = 1.0) -> bool:
    """Whether the exact failures at the ends of their own windows gain less
    than the other rows lose, for a ``GumbelLEV`` whose scale ``s`` falls to
    0, wherever its mode ``m`` is.

    With the mode at ``m`` such a failure at ``x`` before it gains ``(m - x)
    / s``, a range that starts after ``m`` loses what :func:`_outgrows` says,
    and one that ends before ``m`` inside its window loses the exponential of
    such a term, which nothing makes up for. So ``m`` is at most the earliest
    end ``e`` of those, or as near to it as a multiple of ``s``. Up to there
    the gains rise with ``m`` and the losses fall, so the sum is greatest at
    ``e``, and where it is below 0 there, the log-likelihood falls without
    end as ``s`` does. Without a gain it falls too, as each exact failure
    adds the log of ``1 / s`` alone, and with one no age explains every row
    (:func:`settled` has refused those), so some row loses a multiple of
    ``1 / s``."""
    gain, net = _net_gain(rows, hr, False)
    return not gain > 0 or net < -1e-9 * gain


def runs_off(dist: Any, limit: Limit) -> tuple[int, ...]:
    """The positions of the parameters of ``dist`` that run off on the way
    to ``limit``."""
    if limit.kind == "one age":
        return (1,)
    counts = type(dist).__name__ == "DiscreteWeibull_"
    if limit.kind == "flat":
        # (a DiscreteWeibull's q is its share of failures in the first step)
        return (1,) if counts else (0, 1)
    falls, rises = _FAMILIES[_law_behind(dist)][2:]
    return (0, 1) if (falls if limit.side > 0 else rises) else (0,)


def likelihood_at(
    dist: Any, data: Any, params: npt.ArrayLike, hr: float = 1.0
) -> float:
    """The log-likelihood of truncated ``data`` at the ``params`` of
    ``dist``, with the known hazard ratio ``hr``, by
    :func:`log_likelihood_of`; nan where :func:`best_limit` is ``None``."""
    behind = _law_behind(dist)
    rows = truncated_rows(dist, data) if behind else None
    if rows is None:
        return np.nan
    place, spread = place_and_spread(dist, params)
    if not (np.isfinite(place) and 0 < spread < np.inf):
        return -np.inf
    return float(log_likelihood_of(behind, rows, place, spread, hr)[0])


#: The rows that a coarse look by the data is taken on, the most evaluations
#: that a member of it is followed uphill for, and the rows above which fewer
#: members on the way to a limit are looked at.
_FEW_ROWS, _FEW_STEPS, _MANY_ROWS = 40, 60, 10_000


#: How the log density of each law of ``z`` changes with ``z``.
_DENSITY_SLOPE: dict[str, Callable] = {
    "normal": lambda z: -z,
    "logistic": lambda z: 1.0 - 2.0 * np.exp(log_expit(z)),
    "smallest": lambda z: 1.0 - np.exp(z),
    "largest": lambda z: np.exp(-z) - 1.0,
}


def _level_with_ratio(
    law: str, slope: npt.NDArray, falls: float, hr: float, near: npt.NDArray
) -> npt.NDArray:
    """The ``z`` at which the log density of a law whose hazard is ``hr``
    times that of ``law`` falls by ``falls`` for each unit of ``y``, ``z``
    changing by ``slope`` for each. It falls faster the larger ``z`` is, so it
    is found by halving, from a range about ``near``, that of the law itself.
    """

    def too_slow(z: npt.NDArray) -> npt.NDArray:
        own = _LAWS[law]
        log_hazard = np.where(
            z >= 0,
            own.log_hazard(np.maximum(z, 0.0)),
            own.log_density(z) - own.log_above(z),
        )
        change = _DENSITY_SLOPE[law](z) + (1.0 - hr) * np.exp(log_hazard)
        return -slope * change < falls

    reach = (np.abs(near) + 50.0) * max(hr, 1.0 / hr)
    low, high = -reach, reach
    for _ in range(100):
        middle = (low + high) / 2.0
        slow = too_slow(middle)
        low, high = np.where(slow, middle, low), np.where(slow, high, middle)
    return (low + high) / 2.0


def _on_the_way(
    law: str, limit: Limit, age: float, steps: int, hr: float = 1.0
) -> tuple:
    """``(slope, level)`` of members ``z = slope y + level`` of a family with
    the known hazard ratio ``hr`` on the way to ``limit``, ``steps`` of them
    from far out to next to the data, for ages ``y`` scaled to lie within half
    a unit of 0. ``age`` is the one age."""
    step = np.geomspace(1e-5, 3.0, steps)
    if limit.kind != "power":
        slope = step if limit.kind == "flat" else 3.0 / step
        shares = np.clip(limit.at, [[1e-9], [1e-4], [0.02]], 1.0)
        shares = np.minimum(shares, [[1 - 1e-9], [1 - 1e-4], [0.98]])
        if hr != 1:
            # (the family's own survival is that to the power 1 / hr)
            shares = -np.expm1(np.log1p(-shares) / hr)
        level = _LAWS[law].quantile(shares) - np.where(
            limit.kind == "flat", 0.0, slope * age
        )
        slope, level = np.broadcast_arrays(slope, level)
        return slope.ravel(), level.ravel()
    h, side = limit.at, limit.side
    if hr != 1:
        # (a density that falls as that of the ratio's law does far out, and
        # one that rises, where next to none have failed, as the law's own)
        own = limit._replace(at=h / hr if side > 0 else h)
        slope, level = _on_the_way(law, own, age, steps)
        return slope, _level_with_ratio(law, slope, side * h, hr, level)
    # The level where the log density falls by h for each unit of y
    if law == "normal":
        return step, side * h / step
    if law == "logistic":
        slope = h * (1.0 + step)
        return slope, side * 2.0 * np.arctanh(1.0 / (1.0 + step))
    if (law == "smallest") == (side > 0):
        return step, side * np.log1p(h / step)
    return h * (1.0 + step), side * np.log1p(1.0 / step)


def member_above(
    dist: Any,
    data: Any,
    value: float = -np.inf,
    limit: Limit | None = None,
    climb: bool = True,
    hr: float = 1.0,
) -> npt.NDArray | None:
    """The ``params`` of a member of ``dist``, a location-scale family, more
    likely on truncated ``data`` than every law that the family tends to, and
    than a log-likelihood of ``value``, if a look on the way to the best of
    those laws and by the data finds one: the likelihood then has a maximum,
    at least as high. ``None`` where none was found, which proves nothing,
    and for any other distribution. ``limit`` is :func:`best_limit`, where it
    is known, and ``hr`` the known hazard ratio of the units.

    With ``climb`` the best member seen is followed uphill where it is not
    above them itself. That is nearly all of the time that a look takes which
    finds nothing: 17 ms on 100 rows, against 1.5. Asked with the lower of
    the two peaks of 29 samples, the look found the way to the higher in 24
    without it, and in 27 with it."""
    behind = _law_behind(dist)
    rows = truncated_rows(dist, data) if behind else None
    if rows is None:
        return None
    law, logs = _FAMILIES[behind][:2]
    if limit is None:
        limit = number_to_beat(rows, logs)
    scaled, _, middle, wide, _ = _scaled(rows, logs)
    if not wide > 0 or limit.log_likelihood == np.inf:
        return None
    if value > limit.log_likelihood:
        beaten = limit._replace(log_likelihood=value).beaten_by
    else:
        beaten = limit.beaten_by

    def likelihoods(at: Rows, slope: Any, level: Any) -> npt.NDArray:
        slope, level = np.atleast_1d(slope), np.atleast_1d(level)
        with np.errstate(all="ignore"):
            places = middle - wide * level / slope
            return log_likelihood_of(behind, at, places, wide / slope, hr)

    # By the data: the best few on some of the rows
    slopes, places = np.meshgrid(
        np.geomspace(0.2, 300, 12), np.linspace(-1, 1, 15)
    )
    slope, level = slopes.ravel(), (-slopes * places).ravel()
    some = np.linspace(0, len(rows.n) - 1, _FEW_ROWS).astype(int)
    few = rows if len(rows.n) <= _FEW_ROWS else rows.where(some)
    best = np.argsort(-likelihoods(few, slope, level))[:3]
    slope, level = slope[best], level[best]
    if limit.kind:
        with np.errstate(all="ignore"):
            steps = 12 if len(rows.n) <= _MANY_ROWS else 4
            way = _on_the_way(law, limit, _shared_age(scaled)[0], steps, hr)
        slope, level = np.append(slope, way[0]), np.append(level, way[1])
        if hr != 1 and limit.kind == "power":
            # (with a ratio the density bends more, so where most ages lie to
            # one side of the middle, those that fit it at their mean are
            # more likely)
            seen = np.where(
                np.isfinite(scaled.start), scaled.start, scaled.end
            )
            mean = float(np.average(seen, weights=rows.n))
            slope = np.append(slope, way[0])
            level = np.append(level, way[1] - way[0] * mean)
    found = likelihoods(rows, slope, level)
    k = int(np.argmax(found))
    first = (slope[k], level[k])
    if not beaten(float(found[k])):
        if not climb:
            return None
        # (a grid can miss the top of a peak that is just above the limit)
        if value == -np.inf:
            k = int(np.argmax(found[:3]))
            first = (slope[k], level[k])
        if not np.isfinite(found[k]) or len(rows.n) > _MANY_ROWS:
            return None
        size = max(1.0, 0.1 * abs(first[1]))

        def at(u: npt.NDArray) -> tuple[float, float]:
            return first[0] * np.exp(u[0]), first[1] + size * u[1]

        top = minimize(
            lambda u: -likelihoods(rows, *at(u))[0],
            np.zeros(2),
            method="Nelder-Mead",
            options={"maxfev": _FEW_STEPS},
        )
        if not beaten(-float(top.fun)):
            return None
        first = at(top.x)
    place = middle - wide * first[1] / first[0]
    params = params_at(dist, float(place), float(wide / first[0]))
    return params if np.isfinite(params).all() else None


# -- what the regressions take of this (``regression/_rare_groups.py``) -------

FAMILIES, ROUNDING = _FAMILIES, _ROUNDING
law_behind = _law_behind
log_length = _log_length
member_terms = _member_terms
scaled_rows = _scaled
