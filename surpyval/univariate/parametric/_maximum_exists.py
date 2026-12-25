r"""Whether a one-sample likelihood has a maximum, read from the data.

Each row is read as the range of failure times it allows: a failure is
its own time, a unit still running at ``x`` is everything after it, a
unit found failed at ``x`` everything up to it, and an interval is
itself. A discrete family's ``k`` is the interval ``(k - 1, k]`` of the
continuous law behind it. Two tests on those ranges then decide, before
any search, whether the likelihood has a maximum.

**Test 1, one failure time** (:func:`meeting_time`). If one time lies in
every row's range (the latest start is not after the earliest end), the
law can gather ever more tightly around it, and there is no maximum: with
an exact failure there the density has no upper limit; without one the
likelihood is at most :math:`F(c)^{N_1} (1 - F(c))^{N_2}`, with
:math:`N_1` units whose range ends at the time ``c`` and :math:`N_2`
whose range starts there, which laws gathered at ``c`` approach and none
reaches (unless every row is censored at ``c`` itself, when a whole curve
of laws shares the best value).

**Test 2, left and right censored rows only** (:func:`chance_rises`). The
likelihood stays finite as the law flattens towards the same chance of
failure at every age, :math:`N_1 / N` units found failed. It rises from
that flat law exactly when the units found failed have a higher mean
``y`` than those found working, ``y`` the log age (the age itself for the
families on the whole real line, ``log(x / (1 - x))`` for the Beta).

For the families whose log-likelihood is concave in ``a`` and ``b`` of
``z = a + b y`` (Weibull, LogNormal, LogLogistic, Normal, Logistic,
Gumbel, GumbelLEV, and the DiscreteWeibull), it has a highest point,
with ``b > 0``, exactly when both tests pass, and no other peak: the only
directions along which such a likelihood never falls are those test 1
finds, and the only finite edge, ``b = 0``, is the flat law of test 2.

The Gamma, the Beta and the Gompertz have the same two ways out (gather
at one time, or flatten), and their likelihood falls to minus infinity
along the second where a row is an exact failure or an interval, so there
test 1 alone decides.

On left and right censored rows only, test 2 is exact for the Gamma and
the Beta too. The density of ``y`` is log-concave, so ``log F`` and
``log(1 - F)`` are concave in ``y`` and lie below their tangents where
``F = N_1 / N``. Those add up to at most ``g N`` times the difference of
the two mean ``y`` (``g`` the density there) above the flat law's
log-likelihood: with no rise, no member is above it. (A known hazard
ratio changes the law. For the first families its density stays
log-concave, or in the family, and the tests stand. For the Gamma and the
Beta it need not, and without a rise a member can be above the flat law:
there only flat data prove that there is no maximum, as below.)

The Gompertz has a maximum there where the share found failed at the
youngest age is below the share over all ages (:func:`fewest_first`): on
its way to the flat law only the chance at the youngest age is left to
move, and lowering it is then a gain. *Flat data* prove that there is
none (:func:`is_flat`): where the share found failed among the units
inspected up to an age is never below the share over all ages, no law of
any kind has a higher likelihood than the flat one, by the concavity of
the logarithm and a summation by parts. What neither settles is left to
the fit, which must then beat the flat law (:func:`limit_to_beat`). No
rise is not a refusal: there can be a maximum all the same.

Ages that differ only by rounding count as the same (:data:`ROUNDING`,
:data:`LAST_DIGITS`): bin edges worked out as a width times a count differ
in the last digit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import (
    flat_law_refusal,
    one_age_refusal,
    one_time_refusal,
    touching_refusal,
)

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

#: Two ages closer than this share of their size are the same age. So are
#: the ends of two intervals closer than this share of the narrower one's
#: width: an edge at 0 has no size of its own, and ``0.1 * 3 - 0.3`` is
#: 5.6e-17.
ROUNDING = 1e-12

#: The same for a law placed freely along the ages (a Normal), for which
#: their distance from 0 says nothing: nanoseconds since 1970 an hour
#: apart differ by 2e-6 of their size, and a millisecond apart by 6e-13.
#: There only the last digits held are rounding.
LAST_DIGITS = 4.0 * float(np.finfo(float).eps)


class _Family(NamedTuple):
    """How the tests read a family."""

    #: The scale on which test 2 averages the ages, where it is exact
    scale: str | None
    #: The parameter that sets the spread, which a refusal says to fix
    spread: str
    #: Whether no rise proves that there is no maximum (test 2)
    settles: bool = True


# Keyed by the fitter's class, not by its name: a ``CustomDistribution``
# may be called "Gompertz" and be another law.
_FAMILIES = {
    "Weibull_": _Family("log", "beta"),
    "LogNormal_": _Family("log", "sigma"),
    "LogLogistic_": _Family("log", "beta"),
    "DiscreteWeibull_": _Family("log", "beta"),
    "Normal_": _Family("age", "sigma"),
    "Logistic_": _Family("age", "sigma"),
    "Gumbel_": _Family("age", "sigma"),
    "GumbelLEV_": _Family("age", "sigma"),
    "Gamma_": _Family("log", "alpha"),
    "Beta_": _Family("logit", "alpha"),
    "Gompertz_": _Family(None, "shape"),
}


def spread_parameter(family: str) -> str:
    """The parameter that sets the spread of ``family`` (its fitter's class,
    by name), which a refusal says to fix."""
    return _FAMILIES[family].spread


class LimitLaw(NamedTuple):
    """A simpler law that a fit can run to and that none of the family's
    members reaches."""

    log_likelihood: float
    #: What it is, to follow "towards"
    what: str
    #: What to do where the fit does not beat it
    advice: str = ""
    #: What the reported parameters are then; by default, only where the
    #: search stopped
    reported: str = (
        ", the standard errors and the bounds are where the search stopped "
        "and are meaningless"
    )

    def beaten_by(self, log_likelihood: float) -> bool:
        """Whether a fit's log-likelihood is above the law's by more than
        rounding. Such a fit proves that there is a maximum; one that is
        not above it is not the maximum."""
        slack = 1e-9 * max(1.0, abs(self.log_likelihood))
        return bool(log_likelihood > self.log_likelihood + slack)


class Answer(NamedTuple):
    """What the data say about the maximum: that there is none
    (``refusal``, the reason), that they do not settle it (``limit``, the
    law that the fit has to beat), or, with neither, that there is one.

    With both there is none, and ``limit`` is the law that the fit would
    run to. The user's own fit is refused. One made on their behalf by a
    caller that reads its ``maximum`` (a bootstrap's refit, ``fit_best``;
    ``quiet_maximum_warnings``) is made, and ends as "no finite maximum"
    next to that law: a bootstrap that left such resamples out would lose
    the end of its bounds that they reach."""

    refusal: str | None = None
    limit: LimitLaw | None = None


class Ranges(NamedTuple):
    """Each informative row's range of failure times and its weight."""

    start: npt.NDArray
    end: npt.NDArray
    weight: npt.NDArray

    @property
    def one_sided(self) -> bool:
        """Every row is left or right censored."""
        return bool(np.all(np.isneginf(self.start) | np.isposinf(self.end)))


def failure_ranges(dist: Any, surv_data: SurpyvalData) -> Ranges:
    """The rows of ``surv_data`` as ranges of failure times of ``dist``.

    A range that reaches an end of the support is open on that side, and
    a row whose range is the whole support (a unit running at age 0, one
    found failed by the age at which a Beta ends) says nothing: its
    probability is 1 under every law, and it is left out."""
    from ._fit_inputs import _row_sets

    start, end, c = _row_sets(surv_data)
    if dist.discrete:
        start = np.where(c == 0, start - 1.0, start)
    low, high = getattr(dist, "dist", dist).support
    start = np.where(start <= low, -np.inf, start)
    end = np.where(end >= high, np.inf, end)
    says = ~(np.isneginf(start) & np.isposinf(end))
    weight = np.asarray(surv_data.n, dtype=float)
    # A weighted likelihood's rows count by their weights
    if surv_data.likelihood_weights is not None:
        weight = weight * surv_data.likelihood_weights
    return Ranges(start[says], end[says], weight[says])


def rounding_share(scale: str | None) -> float:
    """The share of the ages' size that is rounding, by the scale on
    which a family places its law."""
    return LAST_DIGITS if scale == "age" else ROUNDING


def meeting_time(
    rows: Ranges, rounding: float = ROUNDING
) -> tuple[float, float] | None:
    """Test 1: ``(latest start, earliest end)`` where one failure time
    lies in every row's range, or where the ranges only touch at one;
    ``None`` where no time does. The latest start is above the earliest
    end only where the two differ by rounding, a share ``rounding`` of
    their size (or ``ROUNDING`` of the narrower interval's width)."""
    if rows.start.size == 0:
        return -np.inf, np.inf
    last, first = float(np.max(rows.start)), float(np.min(rows.end))
    if last <= first:
        return last, first
    size = max(abs(first), abs(last))
    # (an exact failure has no width, and a censored row has no end)
    meet = (rows.end == first) | (rows.start == last)
    width = float(np.min((rows.end - rows.start)[meet]))
    allowed = rounding * size
    if np.isfinite(width):
        allowed = max(allowed, ROUNDING * width)
    return (last, first) if last - first <= allowed else None


#: What test 2 averages
_MEAN = {
    "age": "mean age",
    "log": "mean log age",
    "logit": "mean log(x / (1 - x))",
}


def _transformed(scale: str, x: npt.NDArray) -> npt.NDArray:
    if scale == "age":
        return x
    return np.log(x) if scale == "log" else np.log(x) - np.log1p(-x)


def _mean_ages(scale: str, rows: Ranges) -> tuple[float, float, float]:
    """The mean ``y`` of the units found failed and of those found
    working, on left and right censored rows, and the difference between
    them that rounding can make."""
    failed = np.isneginf(rows.start)
    y_failed = _transformed(scale, rows.end[failed])
    y_working = _transformed(scale, rows.start[~failed])
    size = float(max(np.max(np.abs(y_failed)), np.max(np.abs(y_working))))
    near = 0.0
    if scale == "age":
        # Means are taken from the lowest age, and their rounding is by
        # the ages' distances from it
        near = float(min(np.min(y_failed), np.min(y_working)))
        spread = max(np.max(y_failed), np.max(y_working)) - near
        rounding = ROUNDING * float(spread) + LAST_DIGITS * size
    else:
        # An age's relative rounding is its log's absolute one
        rounding = ROUNDING * max(size, 1.0)
    return (
        near + float(np.average(y_failed - near, weights=rows.weight[failed])),
        near
        + float(np.average(y_working - near, weights=rows.weight[~failed])),
        rounding,
    )


def chance_rises(scale: str, rows: Ranges) -> bool:
    """Test 2, on rows that are all left or right censored: whether the
    likelihood rises from the flat law, which is whether the units found
    failed have a higher mean ``y`` than those found working. A difference
    within the rounding of the means is none."""
    failed, working, rounding = _mean_ages(scale, rows)
    return failed - working > rounding


def fewest_first(rows: Ranges) -> bool:
    """Whether the share found failed at the youngest age is below the
    share over all ages, on left and right censored rows."""
    failed = np.isneginf(rows.start)
    age = np.where(failed, rows.end, rows.start)
    youngest = age - np.min(age) <= ROUNDING * abs(np.min(age))
    units = np.sum(rows.weight)
    # Counts are whole numbers, whose products are exact here
    below = np.sum(rows.weight[youngest & failed]) * units - np.sum(
        rows.weight[failed]
    ) * np.sum(rows.weight[youngest])
    return bool(below < -1e-14 * units**2)


def is_flat(rows: Ranges) -> bool:
    """Whether left and right censored rows are flat: at no age is the
    share found failed, among the units inspected up to it, below the
    share over all ages. No law then does better than the same chance of
    failure at every age."""
    failed = np.isneginf(rows.start)
    age = np.where(failed, rows.end, rows.start)
    order = np.argsort(age, kind="stable")
    age, failed, weight = age[order], failed[order], rows.weight[order]
    # Each age once, at its last row
    last = np.append(np.diff(age) > ROUNDING * np.abs(age[1:]), True)
    failures = np.cumsum(weight * failed)
    units = np.cumsum(weight)
    # Counts are whole numbers, whose products are exact here
    below = failures[last] * units[-1] - failures[-1] * units[last]
    return bool(np.all(below >= -1e-14 * units[-1] ** 2))


def flat_law(rows: Ranges) -> LimitLaw:
    """The best law with the same chance of failure at every age, on left
    and right censored rows."""
    failed = float(np.sum(rows.weight[np.isneginf(rows.start)]))
    total = float(np.sum(rows.weight))
    working = total - failed
    return LimitLaw(
        failed * float(np.log(failed / total))
        + working * float(np.log(working / total)),
        f"the same chance of failure, {failed / total:.3g}, at every age",
        "every observation is left or right censored and they show no "
        "clear rise in the chance of failure with age; a fit needs exact "
        "failure times or intervals, or units inspected at ages that tell "
        "early failures from late ones",
    )


def range_in_words(low: float, high: float, one: str) -> str:
    """The times in (``low``, ``high``], or the whole numbers from
    ``low`` to ``high`` (``one`` is "time" or "value"), in words."""
    if not np.isfinite(high):
        return f"any {one} after {low:g}"
    if not np.isfinite(low):
        return f"any {one} up to {high:g}"
    return f"any {one} in ({low:g}, {high:g}]"


def _one_time(
    dist: Any, rows: Ranges, spread: str, rounding: float = ROUNDING
) -> Answer | None:
    """Why there is no maximum where one time explains every row
    (:func:`meeting_time`), else ``None``."""
    met = meeting_time(rows, rounding)
    if met is None:
        return None
    last, first = met
    if last < first:
        span = range_in_words(
            last, first, "value" if dist.discrete else "time"
        )
        if dist.discrete and first == last + 1.0:
            span = f"{first:g}"
        return Answer(refusal=one_time_refusal(dist.name, span, spread))
    # The ranges meet at one time only: some end there and some start
    # there (an exact failure does both)
    ends, starts = rows.end <= last, rows.start >= first
    if np.any(ends & starts):
        why = one_time_refusal(dist.name, f"{first:g}", spread)
        return Answer(refusal=why)
    below = float(np.sum(rows.weight[ends]))
    above = float(np.sum(rows.weight[starts]))
    share = below / (below + above)
    if rows.one_sided and np.all(ends | starts):
        return Answer(refusal=one_age_refusal(dist.name, first, share, spread))
    return Answer(
        refusal=touching_refusal(
            dist.name, first, share, spread, dist.discrete
        ),
        limit=LimitLaw(
            below * float(np.log(share)) + above * float(np.log1p(-share)),
            f"one gathered at {first:g}, with {share:.3g} of its mass just "
            "below it and the rest just above",
        ),
    )


def covered(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
    hr: float = 1.0,
) -> _Family | None:
    """How these tests read ``dist``, or ``None`` for a fit they do not
    cover: another family, or one with an offset, a limited failure
    population, zero inflation, a fixed parameter or truncated rows."""
    if offset or lfp or zi or fixed:
        return None
    base = getattr(dist, "dist", dist)
    family = _FAMILIES.get(type(base).__name__)
    low, high = base.support
    if base is not dist and not np.isposinf(high):
        # (a Discretize of a Beta has the one value 1)
        return None
    tl = np.asarray(surv_data.tl, dtype=float)
    tr = np.asarray(surv_data.tr, dtype=float)
    if family is None or np.any(tl > low) or np.any(tr < high):
        return None
    if hr != 1 and type(base).__name__ in ("Gamma_", "Beta_"):
        return family._replace(settles=False)
    return family


def read_data(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
    hr: float = 1.0,
) -> Answer | None:
    """What the data, which must lie inside the support, say about
    whether the maximum-likelihood fit of ``dist`` (with the known hazard
    ratio ``hr``) has a maximum (:class:`Answer`); ``None`` for a fit that
    is not :func:`covered`."""
    family = covered(dist, surv_data, offset, lfp, zi, fixed, hr)
    if family is None:
        return None
    rows = failure_ranges(dist, surv_data)
    gathers = _one_time(
        dist, rows, family.spread, rounding_share(family.scale)
    )
    if gathers is not None:
        return gathers
    if not rows.one_sided:
        return Answer()
    limit = flat_law(rows)
    if (
        fewest_first(rows)
        if family.scale is None
        else chance_rises(family.scale, rows)
    ):
        return Answer()
    if family.scale is not None and family.settles:
        failed, working, _ = _mean_ages(family.scale, rows)
        shown = (
            f"the units found failed have a {_MEAN[family.scale]} of "
            f"{failed:.4g}, not above the {working:.4g} of those found "
            "working"
        )
    elif is_flat(rows):
        shown = (
            "the share found failed among the units inspected up to an age "
            "is never below the share over all ages"
        )
    else:
        return Answer(limit=limit)
    why = flat_law_refusal(dist.name, shown, limit.what, family.spread)
    return Answer(refusal=why, limit=limit)


def limit_to_beat(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
    hr: float = 1.0,
) -> LimitLaw | None:
    """The simpler law that a maximum-likelihood fit has to beat to be a
    maximum, where the data do not settle whether there is one, or show
    that there is none and the fit was made all the same
    (:class:`Answer`); ``None`` where there is one, or where no such law
    is known. The one comparison to make after a fit::

        limit = limit_to_beat(dist, surv_data)
        if limit is not None and not limit.beaten_by(log_likelihood):
            ...  # no finite maximum was found: never "verified"

    (``log_likelihood`` as the fit searches it, with a weighted fit's
    weights scaled to sum to the units.)"""
    answer = read_data(dist, surv_data, offset, lfp, zi, fixed, hr)
    return None if answer is None else answer.limit
