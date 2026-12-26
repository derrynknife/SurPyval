"""How many events a renewal model expects, and whether that number is
finite: ``RenewalModel``'s ``mcf``, ``count`` and ``infinite_count_test``,
and the results of the last two."""

from __future__ import annotations

import math
import textwrap
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial
from itertools import permutations
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval.recurrent._counts import CountDistribution, read_duration
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.renewal import _g1_counts, _repair_counts
from surpyval.recurrent.simulation import (
    MAX_EVENTS_WARNING,
    SIMULATED_HISTORIES,
    RecurrenceSimulationMixin,
)
from surpyval.utils.model_data import event_data
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

_METHODS = ("exact", "simulation", "corrected")
#: Events of one history at which its simulation stops.
_MAX_EVENTS = 10_000
_COUNT_INSTEAD = (
    "Simulate histories with time_terminated_simulation_data(T, items=...) "
    "and count their events instead."
)
#: The probabilities whose pile-up times are reported.
_QUANTILES = (0.05, 0.5, 0.95)


@dataclass(frozen=True)
class GapTrendResult:
    """The part of :meth:`RenewalModel.infinite_count_test` that assumes
    no lifetime distribution: whether the gaps between a unit's events
    shrink or grow from one to the next.

    The statistic is the slope, within units, of the logarithm of a gap on
    its number. If ``q = 0`` the gaps of a unit could have come in any
    order, so the p-values are the share of the orders of the gaps, each
    unit's shuffled within it, with a slope at least as far down (up).

    Attributes
    ----------
    q : float
        The estimate of ``q`` from the slope, ``exp(slope) - 1``.
    p_shrinking, p_growing : float
        The one-sided p-values against ``q < 0`` and against ``q > 0``.
    n_gaps, n_units : int
        The complete gaps used, and the units they are from (those with
        two or more).
    n_orders : int
        The orders compared: every one there is, where that is no more
        than ``n_perm``; otherwise ``n_perm`` drawn at random.
    message : str
        Why there is no result, or a caution about it; empty otherwise.
    """

    q: float
    p_shrinking: float
    p_growing: float
    n_gaps: int
    n_units: int
    n_orders: int
    message: str = ""


@dataclass(frozen=True)
class InfiniteCountTestResult:
    """Whether a G1 renewal model's expected number of events ends up
    infinite, and how sure the data are of it
    (:meth:`RenewalModel.infinite_count_test`).

    Attributes
    ----------
    verdict : str
        ``"shrinking"`` (``q < 0`` is established at ``alpha_ci``, so the
        expected count is infinite), ``"growing"`` (``q > 0`` is, so it is
        finite) or ``"not established"``.
    conclusion : str
        The verdict in a sentence.
    q : float
        The fitted ``q``.
    q_interval : numpy.ndarray
        Its two-sided Wald interval at ``alpha_ci``.
    p_shrinking, p_growing : float
        The one-sided likelihood-ratio p-values: of ``q >= 0`` against
        ``q < 0``, and of ``q <= 0`` against ``q > 0``.
    alpha_ci : float
        The level of each one-sided test.
    infinite_after : float
        The time after which the fitted model's expected count is
        infinite: 0 for a lifetime that can be as short as you like,
        ``inf`` where the count is always finite.
    horizon : float
        The time ``pile_up_probability`` is for.
    pile_up_probability : float
        The probability, at the fitted values, that all of a unit's
        (infinitely many) events have happened by ``horizon``.
    pile_up_mean : float
        The mean time they pile up at, ``mean / -q``; ``inf`` where they
        never do.
    pile_up_quantiles : dict
        The times they have piled up by with probabilities 0.05, 0.5 and
        0.95.
    gap_trend : GapTrendResult
        The test that assumes no lifetime distribution.
    """

    verdict: str
    conclusion: str
    q: float
    q_interval: np.ndarray
    p_shrinking: float
    p_growing: float
    alpha_ci: float
    infinite_after: float
    horizon: float
    pile_up_probability: float
    pile_up_mean: float
    pile_up_quantiles: dict[float, float]
    gap_trend: GapTrendResult

    def __repr__(self) -> str:
        title = "Will the expected number of events be infinite?"
        lines = [
            title,
            "=" * len(title),
            "q                   : {:.4g} ({:g}% interval {:.4g} to "
            "{:.4g})".format(
                self.q, 100 * (1 - self.alpha_ci), *self.q_interval
            ),
            f"p-value, q < 0      : {self.p_shrinking:.3g} "
            "(likelihood ratio, one-sided)",
            f"p-value, q > 0      : {self.p_growing:.3g}",
        ]
        gaps = self.gap_trend
        if np.isfinite(gaps.p_shrinking):
            lines += [
                "No distribution assumed (order of the gaps):",
                f"    q               : {gaps.q:.4g}",
                f"    p-value, q < 0  : {gaps.p_shrinking:.3g}",
                f"    p-value, q > 0  : {gaps.p_growing:.3g}",
            ]
        if np.isfinite(self.pile_up_mean) or np.isfinite(
            self.pile_up_quantiles[0.5]
        ):
            lines += [
                "Events pile up at   : mean {:.4g}; 5%, 50%, 95%: {}".format(
                    self.pile_up_mean,
                    ", ".join(
                        f"{t:.4g}" for t in self.pile_up_quantiles.values()
                    ),
                ),
                f"    by {self.horizon:<13.6g}: probability "
                f"{self.pile_up_probability:.3g}",
            ]
        notes = [gaps.message] if gaps.message else []
        if np.isnan(self.pile_up_probability):
            notes.append(
                "q is so close to 0 that the pile-up time takes too many "
                "events to follow; only its mean is given."
            )
        lines += [
            textwrap.fill(text, width=70, subsequent_indent="      ")
            for text in [f"Conclusion: {self.conclusion}"]
            + ["Note: " + note for note in notes]
        ]
        return "\n".join(lines)


def gap_trend(
    gaps: "list[npt.NDArray]",
    n_perm: int,
    random_state: Any,
    alpha_ci: float = 0.05,
) -> GapTrendResult:
    """The permutation test of the slope of ``log(gap)`` on its number,
    from each unit's complete gaps in order (see
    :class:`GapTrendResult`).

    A unit watched to a fixed time needs no correction: the chance of its
    gaps ``x_1, ..., x_n`` and of no other event before the end ``T`` is
    ``f(x_1) ... f(x_n) S(T - x_1 - ... - x_n)``, the same in any order,
    so the complete gaps can still have come in any order, given their
    number. The last, unfinished, gap is left out."""
    if any(np.any(g <= 0) for g in gaps):
        raise ValueError(
            "Some gaps between events are 0 (tied event times within a "
            "unit): the trend in the gaps is read from their logarithms. "
            "Combine tied events, or separate them in time."
        )
    used = [np.log(g) for g in gaps if g.size >= 2]
    n_gaps = int(sum(g.size for g in used))
    if not used:
        return GapTrendResult(
            np.nan,
            np.nan,
            np.nan,
            0,
            0,
            0,
            "no unit has two complete gaps, so their order says nothing.",
        )
    place = [np.arange(g.size) - (g.size - 1) / 2 for g in used]
    slope = sum(float(p @ g) for p, g in zip(place, used))
    spread = sum(float(p @ p) for p in place)
    orders = 1
    for g in used:
        orders *= math.factorial(g.size) if g.size <= 20 else n_perm + 1
        if orders > n_perm:
            break
    drawn = orders > n_perm
    if drawn:
        rng = as_generator(random_state)
        found = np.zeros(n_perm)
        for p, g in zip(place, used):
            # (a block at a time: a long unit's shuffles are large)
            block = max(1, 2_000_000 // g.size)
            for at in range(0, n_perm, block):
                rows = min(block, n_perm - at)
                shuffled = rng.permuted(np.tile(g, (rows, 1)), axis=1)
                found[at : at + rows] += shuffled @ p
    else:
        found = np.zeros(1)
        for p, g in zip(place, used):
            each = np.array([p @ np.array(o) for o in permutations(g)])
            found = np.add.outer(found, each).ravel()
    slack = 1e-9 * (1.0 + abs(slope))
    # (the data's own order counts as one of those drawn)
    down = (np.sum(found <= slope + slack) + drawn) / (found.size + drawn)
    up = (np.sum(found >= slope - slack) + drawn) / (found.size + drawn)
    message = ""
    if not drawn and 1 / orders >= alpha_ci:
        message = (
            f"the gaps have only {orders} orders, so the test of their "
            f"order cannot reach a p-value below {1 / orders:.2g}."
        )
    return GapTrendResult(
        float(np.expm1(slope / spread)),
        float(down),
        float(up),
        n_gaps,
        len(used),
        int(found.size),
        message,
    )


class NewUnitCount(CountDistribution):
    """
    The distribution of the number of events of a new unit in its first
    ``duration``, at a model's parameters (:meth:`RenewalModel.count`).

    For an array of durations, each is its own period from new, not a
    running total: ``duration``, ``mean``, ``infinite`` and ``finite_mean``
    have the shape of the durations, ``pmf(k)``, ``cdf(k)`` and
    ``quantile(p)`` that shape followed by the shape of ``k`` or ``p``, and
    ``interval`` a last ``[lower, upper]`` axis.

    Infinitely many events can fit in the period, with the probability
    ``infinite``, for G1 with ``q < 0`` and Kijima II with ``q > 1`` and a
    hazard that keeps rising (and they are certain to where a longest
    possible lifetime is used up). The probabilities of every finite number
    then add up to 1 less that, ``mean`` is ``inf``, ``finite_mean`` is the
    expected number without them, and a ``quantile`` past the finite
    numbers' share is ``inf``.

    The probabilities are followed event by event until what is left is
    below 1e-13, which is taken as 0 (where there can be infinitely many,
    until what the finite numbers still lack is below about 1e-7). A period
    with a thousand
    events can take the best part of a minute; the ``mean`` is found on its
    own, at once.

    Attributes
    ----------
    duration : float or numpy.ndarray
        The period's length, from new.
    mean : float or numpy.ndarray
        The expected number of events, as ``mcf`` gives it; ``inf`` where
        it is infinite.
    """

    def __init__(
        self,
        duration: Any,
        mean: "list[float]",
        at_least: "Callable[[float], npt.NDArray]",
    ) -> None:
        """``mean`` of each period, and ``at_least(x)``, the probabilities
        of at least 0, 1, 2, ... events in the first ``x``."""
        self.duration = duration
        self._periods = np.shape(duration)
        self.mean = self._shaped(mean)
        self._source = at_least

    @cached_property
    def _at_least(self) -> "list[npt.NDArray]":
        """Each period's probabilities of at least 0, 1, 2, ... events."""
        return [self._source(float(x)) for x in np.ravel(self.duration)]

    @cached_property
    def _tables(self) -> Any:  # type: ignore[override]
        # (worked out when first asked for: the mean needs none of it)
        return [(t[:-1] - t[1:], 1.0 - t[1:]) for t in self._at_least]

    @property
    def infinite(self) -> Any:
        """The probability of infinitely many events, of the shape of the
        periods."""
        return self._shaped([float(t[-1]) for t in self._at_least])

    @property
    def finite_mean(self) -> Any:
        """The expected number of events where it is finite: the mean of
        the finite numbers, leaving out the units with infinitely many. It
        is ``mean`` where ``infinite`` is 0, and ``nan`` where infinitely
        many are certain, or a finite number less likely than 0.001: too
        few units are then left to tell."""
        from surpyval.recurrent.renewal._ahead_counts import LEAST_FINITE

        def one(mean: float, chance: npt.NDArray) -> float:
            if np.isfinite(mean):
                return float(mean)
            finite = 1.0 - float(chance[-1])
            some = float((chance[1:] - chance[-1]).sum())
            return some / finite if finite > LEAST_FINITE else float("nan")

        return self._shaped(
            [one(*each) for each in zip(np.ravel(self.mean), self._at_least)]
        )

    def _past(self, cdf: npt.NDArray) -> float:
        return float(cdf[-1])

    def __repr__(self) -> str:
        interval = np.asarray(self.interval(0.1))
        none, infinite = self.pmf(0), np.asarray(self.infinite)
        mean, rest = np.asarray(self.mean), np.asarray(self.finite_mean)

        def line(at: tuple) -> str:
            lo, hi = interval[at]
            some = np.isinf(mean[at]) and np.isfinite(rest[at])
            text = (
                f"first {np.asarray(self.duration)[at]:g}: mean "
                f"{mean[at]:.4g}"
                + (f" ({rest[at]:.4g} if finite)" if some else "")
                + ", 90% predictive interval "
                f"{lo:g} to {hi:g}, P(none) {float(none[at]):.3g}"
            )
            if infinite[at] > 0:
                text += f", P(infinitely many) {float(infinite[at]):.3g}"
            return text

        if self._periods == ():
            return "Events of a new unit in its " + line(())
        return self._lines("Events of a new unit in", line)


class EventCountsMixin(RecurrenceSimulationMixin):
    """The expected number of events of a renewal model and the
    probabilities of each number (``_g1_counts``, ``_repair_counts`` and
    ``_memory_counts``)."""

    if TYPE_CHECKING:
        model: Any
        restoration: float
        kind: str
        kijima_type: Any

        def _family(self) -> str: ...
        def _check_fitted(self) -> None: ...
        def _repair_fits(self) -> Any: ...
        def param_cb(self, name: str, alpha_ci: float) -> Any: ...

    def _g1(self, asked: str, instead: str) -> _g1_counts.Lifetime:
        """The lifetime for the G1 calculations, refused for the other
        families."""
        if self._family() != "GeneralizedOneRenewal":
            raise ValueError(
                f"{asked} is only available for GeneralizedOneRenewal, "
                "whose process after a failure is a copy of itself, "
                "stretched, which is what the calculation uses. In this "
                f"{self.kind} model the next gap depends on the history "
                f"before it. {instead}"
            )
        return _g1_counts.Lifetime(self.model)

    def _check_count_reachable(self, events: int) -> None:
        """Refuse simulating an ARI model to a number of events that a
        system may never reach."""
        if self._family() == "ARI" and _repair_counts.can_stop(self, events):
            raise ValueError(
                "count-terminated simulation needs every sequence to reach "
                f"its {events + 1} events, but under this {self.kind} model "
                "one can stop failing for good: its baseline intensity "
                "does not keep rising, and once it is no more than the "
                "repairs have taken off nothing is left. Use "
                "time_terminated_simulation "
                "(or _data) to observe the sequences to a fixed time "
                "instead."
            )

    def _is_g1(self) -> bool:
        return self._family() == "GeneralizedOneRenewal"

    def _repair_times(self, x: npt.NDArray, asked: str) -> npt.NDArray:
        """Which of ``x`` need a calculation (above 0, not missing) for an
        ARA, ARI or ``GeneralizedRenewal`` model; an endless time is
        refused."""
        if np.any(np.isposinf(x)):
            raise ValueError(
                f"{asked} needs finite times for this {self.kind} model; "
                "got x = inf."
            )
        at: npt.NDArray = x > 0
        return at

    @property
    def infinite_from(self) -> float:
        """
        The time past which the expected number of failures of a new unit
        (``mcf``) is infinite: ``inf`` if it is finite at every time.

        With ``g`` the shortest lifetime possible and ``b`` the longest (0 and
        ``inf`` for a Weibull), it is

        - ``g / -q`` for a ``GeneralizedOneRenewal`` with ``q < 0``;
        - ``g`` for Kijima II with ``q > 1``, if the hazard rises as a power
          of the age or faster (a Weibull with ``beta > 1``);
        - ``b / q`` for Kijima I;
        - ``b / (1 - rho)**m`` for ``ARA`` with memory ``m``;
        - ``b`` for any of the last three with minimal repair (``q = 1`` or
          ``rho = 0``);
        - ``inf`` otherwise, and always for ``ARI``.

        So for a Weibull it is 0 or ``inf``: where it is 0 the expected
        number is infinite at every time after 0, however unlikely
        infinitely many failures are. ``count(x).infinite`` is how likely,
        and ``count(x).finite_mean`` (which ``plot`` draws) is the expected
        number without them.

        That is when the first units could have run away. When a typical one
        has is :meth:`asymptote`.

        Examples
        --------
        A life of 1 to 3, and gaps a fifth shorter after each repair: at the
        soonest the failures are at 1, 1.8, 2.44 and so on, up to 5.

        >>> import surpyval as sp
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> model = GeneralizedOneRenewal.from_params(
        ...     [1.0, 3.0], -0.2, dist=sp.Uniform
        ... )
        >>> model.infinite_from
        5.0
        >>> model.mcf(4.9).round(2)
        np.float64(2.63)
        """
        if self._is_g1():
            life = _g1_counts.Lifetime(self.model)
            return float(life.infinite_after(1.0 + float(self.restoration)))
        reason = _repair_counts.refusal(self)
        if reason:
            raise ValueError(
                f"infinite_from is not known for this {self.kind} model: "
                f"{reason}. mcf(x, method='simulation') averages simulated "
                "histories."
            )
        # (the calculations have the first time after ``g``, not ``g``)
        start = float(_repair_counts.infinite_from(self))
        return 0.0 if start < 1e-300 else start

    def asymptote(self, p: npt.ArrayLike = 0.5) -> Any:
        """
        The time at which a new unit's failures pile up: by which it has had
        infinitely many with probability ``p``. ``inf`` if they never do.

        Where each repair leaves a unit worse than the last did, its gaps
        shrink so fast that they have a finite sum, and its number of failures
        climbs to an asymptote there. Each unit has its own:

        - for a ``GeneralizedOneRenewal`` with ``q < 0`` it is the sum of
          gaps each ``1 + q`` times as long as the one before. With a life of
          mean ``mu`` and standard deviation ``sigma``, its mean is
          ``mu / -q`` and its standard deviation
          ``sigma / sqrt(1 - (1 + q)**2)``;
        - for Kijima II with ``q > 1`` and a hazard that keeps rising it has
          no formula, and is calculated;
        - for Kijima I and ``ARA`` there is none, unless the life has a
          longest value: it is then the same for every unit, and so for every
          ``p`` (``infinite_from``).

        Parameters
        ----------
        p : float or array_like
            The probability, between 0 and 1: 0.5 for the median unit.

        Returns
        -------
        float or numpy.ndarray
            The time, of the shape of ``p``, with an error of about 1e-3 in
            the probability. Kijima II takes some 5 to 30 seconds, and
            several minutes for a ``q`` just above 1, which has very many
            failures before it.

        Examples
        --------
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> model = GeneralizedOneRenewal.from_params([10, 2], -0.2)
        >>> round(model.asymptote(), 1)
        43.9
        >>> model.asymptote([0.05, 0.95]).round(1)
        array([32.3, 57.6])
        >>> GeneralizedOneRenewal.from_params([10, 2], 0.2).asymptote()
        inf
        """
        from surpyval.recurrent.renewal._ahead_counts import asymptote
        from surpyval.recurrent.renewal._repair_counts import (
            NoDirectCount,
            NotResolved,
        )

        at = np.asarray(p, dtype=float)
        if not np.all((at > 0) & (at < 1)):
            raise ValueError(
                f"p must be between 0 and 1, both left out; got {p!r}."
            )
        try:
            found = asymptote(self, at.ravel()).reshape(at.shape)
        except NoDirectCount as error:
            raise ValueError(
                f"asymptote is not available for this {self.kind} model: "
                f"{error}."
            ) from None
        except NotResolved:
            raise ValueError(
                "The asymptote could not be calculated: the repairs make so "
                "little difference that there are too many failures before "
                "it to follow, or the life has no finite variance."
            ) from None
        return float(found) if at.ndim == 0 else found

    def _infinite_at(self, x: npt.NDArray) -> npt.NDArray:
        """The times ``x`` at which the expected count is infinite."""
        if self._is_g1():
            life = _g1_counts.Lifetime(self.model)
            after = life.infinite_after(1.0 + float(self.restoration))
            return np.asarray(x > after)
        if _repair_counts.refusal(self):
            return np.zeros(x.shape, dtype=bool)
        start = _repair_counts.infinite_from(self)
        return np.asarray((x >= start) & np.isfinite(start))

    def _why_infinite(self) -> str:
        """What makes an expected count infinite."""
        if self._is_g1():
            return (
                f"q = {self.restoration:.4g} is below 0, so each gap is "
                "shorter than the one before, and infinitely many fit in a "
                "finite time"
            )
        if self._family() == "GeneralizedRenewal" and (
            self.kijima_type == "ii" and self.restoration > 1
        ):
            return (
                f"q = {self.restoration:.4g} is above 1, so each repair "
                "multiplies the virtual age, and with this lifetime's "
                "rising hazard infinitely many failures fit in a finite "
                "time"
            )
        return (
            "the lifetime has a longest possible value, and these "
            "repairs let the virtual age reach it, where the failures "
            "pile up"
        )

    def _refuse_infinite(self, x: npt.NDArray, asked: str) -> None:
        """Refuse times at which an ARA or ``GeneralizedRenewal`` model's
        expected count is infinite."""
        if not np.any(self._infinite_at(x)):
            return
        start = _repair_counts.infinite_from(self)
        since = f"from {start:.4g}" if start > 1e-300 else "after 0"
        raise ValueError(
            "This model's expected number of events is infinite at every "
            f"time {since}, so {asked} has no number to give: "
            f"{self._why_infinite()}. count(x) gives the probability of each "
            "number, which is finite; method='simulation' averages "
            "histories that are cut short once the gaps are tiny."
        )

    def _warn_infinite(self, x: npt.NDArray) -> None:
        """Say that the expected count is infinite at the times ``x``, and
        how likely that many events are by the last of them."""
        from surpyval.recurrent.renewal._ahead_counts import finite_part
        from surpyval.recurrent.renewal._repair_counts import (
            NoDirectCount,
            NotResolved,
        )

        last = float(np.max(x[np.isfinite(x)], initial=0.0))
        chance = ""
        if last > 0:
            try:
                # (at one level: how well it settles is count's to say)
                with ignoring_warnings():
                    found = finite_part(self, np.array([last]))
                    infinite, rest = (float(z[0]) for z in found)
            except (NoDirectCount, NotResolved):
                pass
            else:
                chance = f" By {last:.4g} that has the probability "
                chance += f"{infinite:.3g}"
                if np.isfinite(rest):
                    chance += (
                        ", and without it the expected number is "
                        f"{rest:.4g} (count(x).finite_mean)"
                    )
                chance += "."
        warnings.warn(
            "This model's expected number of events is infinite at "
            f"{x.size} of the times asked for: {self._why_infinite()}."
            f"{chance} count(x) gives the probability of each number, the "
            "median and limits. method='simulation' averages histories that "
            "are cut short once the gaps are tiny, so its answer depends on "
            "where.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def _settled(
        self, change: float, tol: float, what: str, instead: str
    ) -> None:
        """Warn if a calculation stopped before it settled."""
        if change <= tol:
            return
        moved = (
            f"the last refinements changed it by up to {change:.2g}, so take "
            "it as accurate to about that"
            if np.isfinite(change)
            else "it could not be refined once to check it"
        )
        warnings.warn(
            f"The {what} did not settle to its accuracy "
            f"({tol:g}): {moved}. The times asked for are long, the memory "
            "is long and the repairs weak, or the lifetime or baseline "
            f"changes very fast. {instead}",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def _repair_mcf(self, x: npt.NDArray) -> npt.NDArray:
        """The calculated expected count of an ARA, ARI or
        ``GeneralizedRenewal`` model."""
        asked = "mcf(method='exact')"
        reason = _repair_counts.refusal(self)
        if reason:
            raise ValueError(
                f"{asked} is not available here: {reason}. Use "
                "method='simulation' (the default here), or "
                "method='corrected', a simulation with its noise reduced."
            )
        at = self._repair_times(x, asked)
        out = np.where(np.isnan(x), np.nan, 0.0)
        if at.any():
            out[at], change = _repair_counts.expected_count(self, x[at])
            self._settled(
                change,
                _repair_counts.tolerance(self),
                "expected count",
                "method='simulation' is a check.",
            )
        return out

    def _corrected_mcf(
        self, x: npt.NDArray, items: int, random_state: Any
    ) -> npt.NDArray:
        """The simulated expected count, each history's count corrected
        with the cumulative intensity it was exposed to."""
        asked = "mcf(method='corrected')"
        if self._is_g1():
            raise ValueError(
                f"{asked} is for GeneralizedRenewal, ARA and ARI. This "
                "model's count is calculated with method='exact' (q >= 0), "
                "or simulated with method='simulation'."
            )
        if (
            isinstance(items, bool)
            or not isinstance(items, (int, np.integer))
            or items < 3
        ):
            raise ValueError(
                f"{asked} needs items to be a whole number of 3 or more, to "
                f"estimate the correction from; got {items!r}."
            )
        at = self._repair_times(x, asked)
        self._refuse_infinite(x, asked)
        out = np.where(np.isnan(x), np.nan, 0.0)
        if at.any():
            out[at], _, run = _repair_counts.corrected_simulation(
                self, x[at], int(items), random_state, _MAX_EVENTS
            )
            if run.hit_max_events:
                warnings.warn(
                    MAX_EVENTS_WARNING.format(_MAX_EVENTS),
                    stacklevel=caller_stacklevel(),
                )
        return out

    def _exact_mcf(self, x: npt.NDArray) -> npt.NDArray:
        infinite = self._infinite_at(x)
        if infinite.any():
            out = np.full(x.shape, np.inf)
            if not infinite.all():
                out[~infinite] = self._exact_mcf(x[~infinite])
            self._warn_infinite(x[infinite])
            return out
        if not self._is_g1():
            return self._repair_mcf(x)
        life = _g1_counts.Lifetime(self.model)
        return _g1_counts.expected_count(life, 1.0 + self.restoration, x)

    def _calculates(self, x: npt.NDArray) -> bool:
        """Whether ``mcf`` calculates the count at ``x`` when it is not
        told how to find it."""
        if self._is_g1():
            return True
        if _repair_counts.refusal(self):
            return False
        return not np.any(np.isposinf(x) & ~self._infinite_at(x))

    def _mcf_method(
        self,
        method: "str | None",
        items: "int | None",
        random_state: Any,
        x: npt.NDArray,
    ) -> str:
        """Which method ``mcf`` uses at ``x``, its options checked."""
        simulating = items is not None or random_state is not None
        if method is None:
            exact = not simulating and self._calculates(x)
            return "exact" if exact else "simulation"
        check_option("method", method, _METHODS)
        if method == "exact" and simulating:
            raise ValueError(
                "method='exact' simulates nothing, so it takes no items or "
                "random_state: leave them out, or use method='simulation'."
            )
        return method

    @keeps_query_shape
    def mcf(
        self,
        x: npt.ArrayLike,
        items: "int | None" = None,
        random_state: Any = None,
        *,
        method: "str | None" = None,
    ) -> Any:
        """
        The mean cumulative function (MCF): the expected number of events
        of a new unit by ``x``.

        It is calculated, to about 1e-6 (of the count, where that is above
        1), for any continuous lifetime distribution or baseline intensity
        (and any lifetime distribution of a
        :class:`GeneralizedOneRenewal`), or to about 2e-5 for :class:`ARA`
        and :class:`ARI` with a finite memory of 2 failures or more. A
        warning says so where that is not reached.

        It can be infinite, and then ``inf`` is what is given, with a
        warning that says how likely infinitely many events are (see the
        notes). :meth:`count` has the probability of each number, the
        median and limits there.

        Parameters
        ----------

        x : array_like
            Times at which to evaluate the MCF.
        items : int, optional
            Number of histories to simulate, 10,000 if not given. Giving
            it, or ``random_state``, asks for the simulation.
        random_state : int or numpy.random.Generator, optional
            Seed for a reproducible simulation.
        method : {"exact", "simulation", "corrected"}, optional
            ``"exact"`` calculates it, ``"simulation"`` simulates, and
            ``"corrected"`` simulates and corrects each history's count
            with the cumulative intensity it was exposed to (see the
            notes; not for ``GeneralizedOneRenewal``). If not given, it is
            calculated where that is possible and neither ``items`` nor
            ``random_state`` is given, and simulated otherwise.

        Returns
        -------

        numpy.ndarray
            The MCF at each value of ``x``.

        Raises
        ------

        ValueError
            For ``method="exact"`` where the count is not calculated (a
            discrete lifetime, but for ``GeneralizedOneRenewal``), and for
            ``"corrected"`` there and where the expected count is infinite.

        Warns
        -----

        UserWarning
            Where the expected count is infinite, with the probability of
            infinitely many events by the last time asked for and the
            expected number without them.

        Notes
        -----
        For ``GeneralizedOneRenewal`` with ``q < 0`` the gaps shrink so fast
        that infinitely many fit in a finite time. However small the chance
        of that, the expected number is infinite: at every ``x > 0``, or
        after ``g / -q`` for a lifetime of at least ``g`` (it is finite if
        a share of the lifetimes never ends). :meth:`infinite_count_test`
        tests ``q``. A Kijima II model with ``q > 1`` runs away in the same
        way if its lifetime's hazard keeps rising (a Weibull with a shape
        above 1, a Normal), and a lifetime with a longest value ``b`` has an
        infinite count from ``b / q`` on under Kijima I (``b / (1 -
        rho)**m`` for ``ARA`` with memory ``m``). A simulation there cuts
        each history short once its gaps are tiny, and its average depends
        on where.

        ``method="corrected"`` uses that a history's number of events
        ``N`` less the cumulative intensity ``L`` it was exposed to has
        mean 0, so ``N - b (N - L)`` has the mean of ``N`` for any ``b``.
        The ``b`` with the smallest variance is estimated from the
        histories at each time, which adds a bias of order ``1 / items``
        (below 0.1% of the count with 1000). For the same ``items`` its
        variance was 2 to more than 1000 times smaller in the models
        tried, least where the count is large and the repairs near
        perfect.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> model = GeneralizedOneRenewal.from_params([10, 2], 0.2)
        >>> model.mcf([10, 50, 200]).round(4)
        array([0.7184, 3.727 , 8.9348])
        >>> model.mcf([10, 50, 200], items=5000, random_state=1).round(2)
        array([0.72, 3.73, 8.93])

        Repairs with a memory of two failures, calculated and simulated:

        >>> from surpyval.recurrent import ARA
        >>> model = ARA.from_params([10, 2], 0.5, m=2)
        >>> model.mcf([10, 50]).round(3)
        array([ 0.864, 10.137])
        >>> model.mcf([10, 50], method="corrected", random_state=1).round(2)
        array([ 0.86, 10.15])
        """
        flat = np.atleast_1d(np.asarray(x, dtype=float))
        how = self._mcf_method(method, items, random_state, flat)
        items = SIMULATED_HISTORIES if items is None else items
        if how == "exact":
            try:
                return self._exact_mcf(flat)
            except _repair_counts.NotResolved:
                what = (
                    "The expected count could not be calculated: the times "
                    "asked for are too long, or the lifetime or baseline "
                    "changes too fast, for the largest grid used."
                )
                if method == "exact":
                    raise ValueError(
                        f"{what} Use method='simulation', or shorter times."
                    ) from None
                warnings.warn(
                    f"{what} It is simulated instead, with items={items}.",
                    UserWarning,
                    stacklevel=caller_stacklevel(),
                )
        if how == "corrected":
            return self._corrected_mcf(flat, items, random_state)
        return super().mcf(x, items=items, random_state=random_state)

    def plot(
        self,
        ax: Any = None,
        items: "int | None" = None,
        random_state: Any = None,
        *,
        method: "str | None" = None,
    ) -> Any:
        """
        Overlay the model's MCF on the empirical MCF of the fitted data.

        Parameters
        ----------

        ax : matplotlib axes, optional
            Axes to draw on. A new one is created if not provided.
        items, random_state, method : optional
            How the model's curve is found, as in :meth:`mcf`. Where the
            expected count is infinite, what is calculated is the expected
            number of the units with finitely many events
            (``count(x).finite_mean``).

        Returns
        -------

        matplotlib axes
            The axes with the plot.
        """

        def curve(x: npt.NDArray) -> npt.NDArray:
            how = self._mcf_method(method, items, random_state, x)
            if how == "exact" and self._infinite_at(x).any():
                return self._finite_curve(x)
            return self.mcf(
                x, items=items, random_state=random_state, method=method
            )

        return self._plot_with(ax, curve)

    def _finite_curve(self, x: npt.NDArray) -> npt.NDArray:
        """The expected number of events by each of the times ``x``, even and
        from 0, of the units with finitely many (to about 1e-3)."""
        from scipy.interpolate import PchipInterpolator

        from surpyval.recurrent.renewal._ahead_counts import finite_part

        few = np.linspace(0.0, float(x[-1]), 25)
        found = np.r_[0.0, finite_part(self, few[1:])[1]]
        known = np.isfinite(found)
        out = np.full(x.shape, np.nan)
        at = x <= few[known][-1]
        out[at] = PchipInterpolator(few[known], found[known])(x[at])
        return out

    def _repair_at_least(self, x: float) -> npt.NDArray:
        """The probabilities of at least 0, 1, 2, ... events of an ARA, ARI
        or ``GeneralizedRenewal`` model by ``x``."""
        try:
            found, change = _repair_counts.at_least(self, x)
        except _repair_counts.NotResolved:
            raise ValueError(
                "The probabilities could not be calculated: the duration "
                "is too long, or the lifetime or baseline changes too "
                f"fast, for the largest grid used. {_COUNT_INSTEAD}"
            ) from None
        tol = _repair_counts.tolerance(self, chances=True)
        self._settled(change, tol, "distribution of events", _COUNT_INSTEAD)
        return found

    def _repair_mean(self, x: float) -> float:
        """The expected number of events of the same models by ``x``."""
        if x >= _repair_counts.infinite_from(self):
            return np.inf
        try:
            return float(self._repair_mcf(np.array([x]))[0])
        except _repair_counts.NotResolved:
            raise ValueError(
                "The expected count could not be calculated: the duration "
                "is too long, or the lifetime or baseline changes too "
                f"fast, for the largest grid used. {_COUNT_INSTEAD}"
            ) from None

    def count(self, duration: npt.ArrayLike) -> NewUnitCount:
        """
        The distribution of the number of events of a new unit in its
        first ``duration``, at the model's parameters.

        Calculated for :class:`GeneralizedOneRenewal` at any ``q`` and any
        lifetime distribution, and for :class:`GeneralizedRenewal`,
        :class:`ARA` and :class:`ARI` with any continuous lifetime or
        baseline. It is accurate to about 1e-6, or 2e-5 where the next gap
        depends on more than the last failure (Kijima II, and a memory
        ``m`` of 2 or more), and 1e-4 where failures can run away to
        infinitely many under Kijima II, which can take a minute or more.

        This is over one **new** unit, from time 0, and the uncertainty in
        the fit is not in it. ``count`` on a Bayesian fit
        (:meth:`BayesianRenewal.count`) is over the *next* ``duration`` of
        the fitted units, from where each is now (or of new units, by
        ``age=``), with that uncertainty. A forecast of a fleet over
        calendar periods is :func:`surpyval.forecast`.

        Parameters
        ----------

        duration : float or array_like
            The period's length, from new. An array asks for several
            periods at once, each its own from new and not a running total.

        Returns
        -------

        NewUnitCount
            ``mean``, ``pmf(k)``, ``cdf(k)``, ``quantile(p)`` and
            ``interval(alpha_ci)``, as every ``count`` has, and
            ``infinite``, the probability of infinitely many events: above
            0 for G1 with ``q < 0`` and for Kijima II with ``q > 1`` and a
            hazard that keeps rising, and 1 past the time at which repairs
            have let a bounded lifetime's age reach its end; 0 otherwise.
            ``finite_mean`` is the expected number without them.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> model = GeneralizedOneRenewal.from_params([10, 2], 0.2)
        >>> first = model.count(20)
        >>> first.pmf([0, 1, 2, 3]).round(4)
        array([0.0183, 0.4243, 0.4581, 0.0933])
        >>> first.interval(0.1)
        (1.0, 3.0)
        >>> model.count([5, 10, 20]).mean.round(4)
        array([0.2279, 0.7184, 1.6445])

        With ``q`` below 0 the expected number is infinite, and the
        probabilities are not:

        >>> model = GeneralizedOneRenewal.from_params([10, 2], -0.2)
        >>> model.count(20)
        Events of a new unit in its first 20: mean inf (2.511 if finite), 90%
        predictive interval 1 to 5, P(none) 0.0183, P(infinitely many) 4.86e-05
        >>> model.count(20).pmf([0, 1, 2, 3]).round(4)
        array([0.0183, 0.2194, 0.3335, 0.2325])
        >>> round(model.count(20).finite_mean, 3)
        2.511
        """
        periods = read_duration(duration)
        each = [float(x) for x in np.ravel(periods)]
        if self._is_g1():
            life, r = _g1_counts.Lifetime(self.model), 1 + self.restoration
            after = life.infinite_after(r)
            x = np.array(each)
            mean = np.full(x.size, np.inf)
            mean[x <= after] = _g1_counts.expected_count(
                life, r, x[x <= after]
            )
            return NewUnitCount(
                periods,
                [float(m) for m in mean],
                partial(_g1_counts.at_least, life, r),
            )
        reason = _repair_counts.refusal(self)
        if reason:
            raise ValueError(
                f"count is not available for this {self.kind} model: "
                f"{reason}. {_COUNT_INSTEAD}"
            )
        return NewUnitCount(
            periods,
            [self._repair_mean(x) for x in each],
            self._repair_at_least,
        )

    def infinite_count_test(
        self,
        horizon: "float | None" = None,
        alpha_ci: float = 0.05,
        n_perm: int = 9999,
        random_state: Any = None,
    ) -> InfiniteCountTestResult:
        r"""
        Whether the expected number of events ends up infinite, and how
        sure the data are of it (:class:`GeneralizedOneRenewal` only).

        In the G1 process each gap is ``1 + q`` times as long as the one
        before, on average. With ``q < 0`` the gaps shrink so fast that
        infinitely many fit in a finite time, the pile-up time :math:`S`
        (of mean :math:`E[X] / (-q)`). It can come arbitrarily early if the
        lifetime can be arbitrarily short, so the expected count is
        infinite at every time after 0. With ``q >= 0`` it is always
        finite. So the question is whether ``q < 0``, and the answer has
        three parts:

        - the one-sided likelihood-ratio tests of ``q``, from the fit,
          each at level ``alpha_ci``: ``verdict`` is ``"shrinking"``,
          ``"growing"`` or ``"not established"``;
        - when it matters: the distribution of the pile-up time at the
          fitted values, and the probability that it is before
          ``horizon`` (the uncertainty in the fit is not in it);
        - a test that assumes no lifetime distribution: whether each
          unit's gaps are in shrinking (growing) order, against every
          other order of them (:class:`GapTrendResult`). It holds its
          level for units watched to a fixed time as for units watched to
          a number of events, and it has less power.

        The likelihood-ratio p-values are approximate and the order test's
        are not. In simulations at ``q = 0`` with a level of 5%, one unit
        of ten gaps was called shrinking 7% to 9% of the time; units
        watched to a fixed time with about four gaps each were called
        shrinking 2% to 3% of the time and growing 8% to 13%; and with
        twenty units watched for about 2.5 gaps each, each was 4% to 8%.
        With few gaps, look for the two tests to agree.

        **This is about the fitted model carried forward, not the data.**
        Any real record has a finite number of events. A ``"shrinking"``
        verdict says that the pattern in the data cannot go on for ever as
        the model has it; what happens near the pile-up time is not
        something the data show.

        A lifetime with a share that never ends (a ``Gompertz`` with a
        negative shape) stops the pile-up: a unit's events end at such a
        gap, and the expected count is finite at any ``q``. The
        ``conclusion`` says so.

        Parameters
        ----------
        horizon : float, optional
            The time to give the pile-up probability for. The end of the
            longest history in the data if not given.
        alpha_ci : float, optional
            The level of each one-sided test. Default 0.05.
        n_perm : int, optional
            The orders of the gaps to draw, where there are more than
            that. Default 9999.
        random_state : int or numpy.random.Generator, optional
            Seed for a reproducible draw of the orders.

        Returns
        -------
        InfiniteCountTestResult
            The verdict, the p-values, the pile-up time and the test on
            the order of the gaps.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> x = np.array([1, 2, 3, 4, 4.5, 5, 5.5, 5.7, 6])
        >>> model = GeneralizedOneRenewal.fit(x)
        >>> model.infinite_count_test(horizon=8, random_state=1)
        Will the expected number of events be infinite?
        ===============================================
        q                   : -0.173 (95% interval -0.2233 to -0.1195)
        p-value, q < 0      : 7.04e-05 (likelihood ratio, one-sided)
        p-value, q > 0      : 1
        No distribution assumed (order of the gaps):
            q               : -0.1775
            p-value, q < 0  : 0.0008
            p-value, q > 0  : 0.999
        Events pile up at   : mean 7.387; 5%, 50%, 95%: 6.516, 7.397, 8.226
            by 8            : probability 0.882
        Conclusion: shrinking gaps are established (q < 0). Carried forward,
              the model puts infinitely many events in a finite time, and its
              expected count is infinite after 0.
        """
        life = self._g1(
            "infinite_count_test",
            "Its expected count is not decided by the sign of one "
            "parameter; repair_test() tests the quality of its repairs.",
        )
        self._check_fitted()
        check_alpha_ci(alpha_ci)
        if (
            isinstance(n_perm, bool)
            or not isinstance(n_perm, (int, np.integer))
            or n_perm < 1
        ):
            raise ValueError(
                f"n_perm must be a whole number, 1 or more; got {n_perm!r}."
            )
        data = event_data(self)
        if horizon is None:
            horizon = float(np.max(data.x))
        elif not (np.ndim(horizon) == 0 and 0 < float(horizon) < np.inf):
            raise ValueError(
                f"horizon must be one time above 0; got {horizon!r}."
            )
        q = float(self.restoration)
        perfect, _ = self._repair_fits()
        z = np.sign(q) * np.sqrt(perfect.statistic)
        p_down, p_up = float(norm.cdf(z)), float(norm.sf(z))

        r = 1.0 + q
        after = life.infinite_after(r)
        mean, chance = np.inf, 0.0
        quantiles = dict.fromkeys(_QUANTILES, np.inf)
        if np.isfinite(after):
            pile = _g1_counts.PileUp(life, r)
            mean = float(self.model.mean()) / -q
            chance = pile.ff(float(horizon))
            quantiles = {p: pile.qf(p) for p in _QUANTILES}

        gaps = np.asarray(data.get_interarrival_times(), dtype=float)
        units, whole = np.asarray(data.i), np.asarray(data.c) == 0
        trend = gap_trend(
            [gaps[(units == u) & whole] for u in np.unique(units)],
            n_perm,
            random_state,
            alpha_ci,
        )
        if not perfect.available:
            verdict = "not available"
            conclusion = "not available: " + perfect.message + "."
        elif p_down < alpha_ci:
            verdict = "shrinking"
            conclusion = (
                "shrinking gaps are established (q < 0). Carried forward, "
                "the model puts infinitely many events in a finite time, "
                f"and its expected count is infinite after {after:.4g}."
            )
            if np.isinf(after):
                conclusion = (
                    "shrinking gaps are established (q < 0), but "
                    f"{1 - life.ever:.2g} of the lifetimes never end, which "
                    "stops the events: the expected count stays finite."
                )
        elif p_up < alpha_ci:
            verdict = "growing"
            conclusion = (
                "growing gaps are established (q > 0): the expected count "
                "is finite at every time."
            )
        else:
            verdict = "not established"
            conclusion = (
                "the data do not settle whether the gaps shrink or grow. "
                "The fitted q is {}, where the expected count {}.".format(
                    "below 0" if q < 0 else "0 or more",
                    (
                        "is finite"
                        if np.isinf(after)
                        else f"is infinite after {after:.4g}"
                    ),
                )
            )
        return InfiniteCountTestResult(
            verdict=verdict,
            conclusion=conclusion,
            q=q,
            q_interval=np.asarray(self.param_cb("q", alpha_ci)),
            p_shrinking=p_down,
            p_growing=p_up,
            alpha_ci=alpha_ci,
            infinite_after=after,
            horizon=float(horizon),
            pile_up_probability=chance,
            pile_up_mean=mean,
            pile_up_quantiles=quantiles,
            gap_trend=trend,
        )
