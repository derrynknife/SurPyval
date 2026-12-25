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

**Other families** turn into a simpler law at an edge, and have a maximum
where the likelihood rises from each such law and every other way out
loses it all. ``_edge_laws`` fits those laws and has the slopes.

- BirnbaumSaunders: test 1, and a rise from both edges. Exact: the
  log-likelihood is concave in ``1 / (alpha sqrt(beta))`` and
  ``sqrt(beta) / alpha``.
- InverseGaussian: test 1, and a rise from an infinite mean. Exact for
  exact failures and running units, where the log-likelihood is concave
  in ``sqrt(lam) / mu`` and ``sqrt(lam)``. With other rows a rise proves
  a maximum, and no rise proves nothing.
- Exponential, Rayleigh, Poisson and Geometric: exact, with a maximum
  where some row's range ends and some row's starts after the first
  possible value: their one parameter only moves the mass later. A
  Poisson of counts that are all 0, and a Geometric of values that are
  all 1, are fitted all the same, and held to their limit: the estimate
  stands for it (a mean of 0), and a bound on the other side is right (no
  events in ten units bound the mean from above).
- NegativeBinomial and BetaGeometric: as the Geometric, and a rise from
  the simpler law (the Poisson, the Geometric), and from a law whose
  units fail at 1 or never, where none is known to have failed after 1.
  Rises prove a maximum. Flat data prove none, as above, and so does no
  rise from the Poisson on complete data (Aragon, Eberly and Eberly
  1992). Otherwise the fit runs, and has to beat both laws: there can be
  a maximum without a rise.
- Hypoexponential with two stages, exact failures and running units: one
  failure is enough. The density is at most the smaller rate, so that
  rate cannot run off, and every unit gains as the larger one comes back
  from infinity.

Ages that differ only by rounding count as the same (:data:`ROUNDING`,
:data:`LAST_DIGITS`): bin edges worked out as a width times a count differ
in the last digit.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import (
    edge_law_refusal,
    flat_law_refusal,
    one_age_refusal,
    one_time_refusal,
    touching_refusal,
)

from . import _edge_laws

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
    """How tests 1 and 2 read a family."""

    #: The scale on which test 2 averages the ages, where it is exact
    scale: str | None
    #: The parameter that sets the spread, which a refusal says to fix
    spread: str
    #: Whether no rise proves that there is no maximum (test 2)
    settles: bool = True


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


def _two_ways_out(family: _Family, dist: Any, rows: Ranges) -> Answer:
    """The families that can gather at one time or flatten."""
    gathers = _one_time(
        dist, rows, family.spread, rounding_share(family.scale)
    )
    if gathers is not None:
        return gathers
    if not rows.one_sided:
        return Answer()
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
        shown = _FLAT
    else:
        return Answer(limit=flat_law(rows))
    return _flat(dist, rows, shown, family.spread)


_FLAT = (
    "the share found failed among the units inspected up to an age is never "
    "below the share over all ages"
)


def _flat(dist: Any, rows: Ranges, shown: str, spread: str) -> Answer:
    limit = flat_law(rows)
    if dist.discrete:
        shown += " (a failure at 1 is one found failed by 1)"
    why = flat_law_refusal(dist.name, shown, limit.what, spread)
    return Answer(refusal=why, limit=limit)


def _birnbaum_saunders(dist: Any, rows: Ranges) -> Answer:
    gathers = _one_time(dist, rows, "alpha")
    if gathers is not None:
        return gathers
    advice = (
        "Fit another family (the LogNormal is close to it), or fix alpha "
        "with `fixed={'alpha': ...}`"
    )
    edge = _edge_laws.half_never_fail(rows)
    if not edge.rises:
        # Next to 0, beside the root of the ages, the best law of this
        # edge is where the two edges meet
        ages = np.concatenate([rows.start, rows.end])
        corner = 1e-6 * float(np.min(ages[np.isfinite(ages)])) ** 0.5
        law = (
            "a law under which half of the units fail at once and the rest "
            "never (alpha growing without bound)"
            if edge.value < corner
            else "a law under which half of the units never fail (alpha and "
            "beta growing without bound)"
        )
    else:
        edge = _edge_laws.half_fail_at_once(rows)
        if edge.rises:
            return Answer()
        law = (
            "a law under which half of the units fail at once (alpha growing "
            "without bound and beta falling to 0)"
        )
    return Answer(
        refusal=edge_law_refusal(dist.name, law, "", advice),
        limit=LimitLaw(edge.log_likelihood, law),
    )


def _inverse_gaussian(dist: Any, rows: Ranges) -> Answer:
    gathers = _one_time(dist, rows, "lam")
    if gathers is not None:
        return gathers
    edge = _edge_laws.infinite_mean(rows)
    if edge.rises:
        return Answer()
    law = (
        "an InverseGaussian with an infinite mean (mu growing without bound, "
        f"lam = {edge.value**2:.4g})"
    )
    why = (
        "too many units outlasted the failures for the data to bound the mean"
    )
    advice = (
        "watch more of the units until they fail, fit another family (the "
        "LogNormal is close to it), or fix mu with `fixed={'mu': ...}`"
    )
    refusal = None
    if np.all((rows.start == rows.end) | np.isposinf(rows.end)):
        refusal = edge_law_refusal(
            dist.name, law, why, advice[0].upper() + advice[1:]
        )
    return Answer(refusal, LimitLaw(edge.log_likelihood, law, advice))


#: Where the one parameter runs as the mass moves before every observation
_RUNS_EARLY = {
    "Exponential_": "failure_rate growing without bound",
    "Rayleigh_": "sigma falling to 0",
    "Poisson_": "mu falling to 0",
    "Geometric_": "p rising to 1",
}


def _bounded_on_one_side(dist: Any, rows: Ranges) -> Answer | None:
    """Why there is no maximum where a law with all of its mass at the
    start of the support, or after every observation, explains every row,
    else ``None``."""
    base = getattr(dist, "dist", dist)
    first = float(base.support[0]) + float(dist.discrete)
    runs = _RUNS_EARLY.get(type(base).__name__, "")
    if np.all(np.isneginf(rows.start)):
        what = (
            f"every observation allows a failure at {first:g}, the first "
            "possible value"
            if dist.discrete
            else "no observation shows that a unit lasted past any age"
        )
        law = f"one with all of its mass at {first:g}"
        law += f" ({runs})" if runs else ""
        why = edge_law_refusal(
            dist.name,
            law,
            what,
            "Provide a failure later than that, or a unit still running "
            "(right censored, c = 1) at a later one",
        )
        return Answer(refusal=why, limit=LimitLaw(0.0, law))
    if np.all(np.isposinf(rows.end)):
        why = edge_law_refusal(
            dist.name,
            "one with all of its mass after every observation",
            "no unit is known to have failed",
            "Provide at least one failure, exact or in an interval",
        )
        return Answer(refusal=why)
    return None


def _moves_only(dist: Any, rows: Ranges) -> Answer:
    """The families whose one parameter moves the mass later or earlier,
    and the Hypoexponential with two stages, which cannot gather."""
    return _bounded_on_one_side(dist, rows) or Answer()


def _count(parameter: str, dist: Any, rows: Ranges) -> Answer:
    """The Poisson and the Geometric, fitted where every row allows the
    first possible value."""
    if not np.all(np.isneginf(rows.start)):
        return _moves_only(dist, rows)
    first = float(dist.support[0]) + 1.0
    end = _RUNS_EARLY[type(dist).__name__]
    side = "an upper" if first == 0 else "a lower"
    method = "exact" if first == 0 and np.all(rows.end == first) else "lr"
    return Answer(
        limit=LimitLaw(
            0.0,
            f"one with all of its mass at {first:g} ({end})",
            f"every observation allows a {first:g}, so the data give "
            f"{parameter} {side} bound only: param_cb({parameter!r}, "
            f"method={method!r}) works it out",
            " and its standard error stand for that limit",
        )
    )


def _dispersed_counts(poisson: bool, dist: Any, rows: Ranges) -> Answer:
    """The NegativeBinomial (``poisson``) and the BetaGeometric."""
    beyond = _bounded_on_one_side(dist, rows)
    if beyond is not None:
        return beyond
    spread = "r" if poisson else "a"
    if rows.one_sided:
        ages = np.where(np.isneginf(rows.start), rows.end, rows.start)
        if np.all(ages == ages[0]):
            share = float(
                np.sum(rows.weight[np.isneginf(rows.start)])
                / np.sum(rows.weight)
            )
            return Answer(
                refusal=one_age_refusal(dist.name, ages[0], share, spread)
            )
        if is_flat(rows):
            return _flat(dist, rows, _FLAT, spread)
    if poisson:
        edge = _edge_laws.poisson_law(rows)
        law = (
            f"a Poisson of x - 1 with mean {edge.value:.4g} (r growing "
            "without bound)"
        )
        advice = "use Poisson on x - 1"
    else:
        edge = _edge_laws.geometric_law(rows)
        law = (
            f"a Geometric with p = {edge.value:.4g} (a and b growing "
            "without bound)"
        )
        advice = "use Geometric"
    if edge.rises and (
        not rows.one_sided or _edge_laws.rises_from_one_or_never(rows)
    ):
        return Answer()
    limit = LimitLaw(edge.log_likelihood, law, advice)
    counts = rows.end - np.where(np.isneginf(rows.start), 0.0, rows.start)
    if poisson and np.all(counts == 1.0):
        return Answer(
            limit=limit,
            refusal=edge_law_refusal(
                dist.name,
                law,
                "the counts vary no more than a Poisson's (their variance, "
                "divided by n, is not above the mean of x - 1)",
                "Use Poisson on x - 1, or fix r with `fixed={'r': ...}`",
            ),
        )
    limits = [limit, *([flat_law(rows)] if rows.one_sided else [])]
    return Answer(limit=max(limits, key=lambda law: law.log_likelihood))


_Reader = Callable[[Any, Ranges], Answer]

_GAMMA = _Family("log", "alpha")
_BETA = _Family("logit", "alpha")

# Keyed by the fitter's class, not by its name: a ``CustomDistribution``
# may be called "Gompertz" and be another law.

#: The families that can gather at one time or flatten
_FAMILIES = {
    "Weibull_": _Family("log", "beta"),
    "LogNormal_": _Family("log", "sigma"),
    "LogLogistic_": _Family("log", "beta"),
    "DiscreteWeibull_": _Family("log", "beta"),
    "Normal_": _Family("age", "sigma"),
    "Logistic_": _Family("age", "sigma"),
    "Gumbel_": _Family("age", "sigma"),
    "GumbelLEV_": _Family("age", "sigma"),
    "Gamma_": _GAMMA,
    "Beta_": _BETA,
    "Gompertz_": _Family(None, "shape"),
}


def spread_parameter(family: str) -> str:
    """The parameter that sets the spread of ``family`` (its fitter's class,
    by name), which a refusal says to fix."""
    return _FAMILIES[family].spread


_READERS: dict[str, _Reader] = {
    **{
        name: partial(_two_ways_out, family)
        for name, family in _FAMILIES.items()
    },
    "Exponential_": _moves_only,
    "Rayleigh_": _moves_only,
    "Poisson_": partial(_count, "mu"),
    "Geometric_": partial(_count, "p"),
    "BirnbaumSaunders_": _birnbaum_saunders,
    "InverseGaussian_": _inverse_gaussian,
    "Hypoexponential_": _moves_only,
    "NegativeBinomial_": partial(_dispersed_counts, True),
    "BetaGeometric_": partial(_dispersed_counts, False),
}

#: The readers whose slopes are those of the family itself, with no
#: hazard ratio on it. (The others' answers hold for any known ratio.)
_NO_HAZARD_RATIO = {
    "BirnbaumSaunders_",
    "InverseGaussian_",
    "Hypoexponential_",
    "NegativeBinomial_",
    "BetaGeometric_",
}


def covered(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
    hr: float = 1.0,
) -> _Reader | None:
    """How ``dist``'s data are read, or ``None`` for a fit they do not
    cover: another family, or one with an offset, a limited failure
    population, zero inflation, a fixed parameter or truncated rows."""
    if offset or lfp or zi or fixed:
        return None
    base = getattr(dist, "dist", dist)
    name = type(base).__name__
    if hr != 1 and name in _NO_HAZARD_RATIO:
        return None
    if name == "Hypoexponential_" and not (
        base is dist
        and dist.k == 2
        and np.all(np.isin(np.asarray(surv_data.c), (0, 1)))
    ):
        # (the rule was not tried on more stages or other rows)
        return None
    if base is not dist and not np.isposinf(base.support[1]):
        # (a Discretize of a Beta has the one value 1)
        return None
    low, high = base.support
    tl = np.asarray(surv_data.tl, dtype=float)
    tr = np.asarray(surv_data.tr, dtype=float)
    if np.any(tl > low) or np.any(tr < high):
        return None
    reader = _READERS.get(name)
    if hr != 1 and name in ("Gamma_", "Beta_"):
        # No rise does not settle these with a hazard ratio
        family = _GAMMA if name == "Gamma_" else _BETA
        return partial(_two_ways_out, family._replace(settles=False))
    return reader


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
    reader = covered(dist, surv_data, offset, lfp, zi, fixed, hr)
    if reader is None:
        return None
    return reader(dist, failure_ranges(dist, surv_data))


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
