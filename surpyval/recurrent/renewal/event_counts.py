"""How many events a renewal model expects, and whether that number is
finite: ``RenewalModel``'s ``mcf``, ``count`` and ``infinite_count_test``,
and the results of the last two."""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from functools import cached_property
from itertools import permutations
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval.recurrent._counts import CountDistribution, read_duration
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.renewal import _g1_counts
from surpyval.recurrent.simulation import RecurrenceSimulationMixin
from surpyval.utils.model_data import event_data
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import check_option

_METHODS = ("exact", "simulation")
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
    running total: ``duration``, ``mean`` and ``infinite`` have the shape
    of the durations, ``pmf(k)``, ``cdf(k)`` and ``quantile(p)`` that shape
    followed by the shape of ``k`` or ``p``, and ``interval`` a last
    ``[lower, upper]`` axis.

    With ``q < 0`` infinitely many events can fit in the period, with the
    probability ``infinite``. The probabilities of every finite number then
    add up to 1 less that, ``mean`` is ``inf``, and so is a ``quantile``
    past the finite numbers' share.

    The probabilities are followed event by event until what is left is
    below 1e-13, which is taken as 0 (with ``q < 0``, until what the finite
    numbers still lack is below about 1e-7). A period with a thousand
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
        self, life: _g1_counts.Lifetime, r: float, duration: Any
    ) -> None:
        self.duration = duration
        self._periods = np.shape(duration)
        x = np.ravel(duration)
        after = life.infinite_after(r)
        mean = np.full(x.size, np.inf)
        mean[x <= after] = _g1_counts.expected_count(life, r, x[x <= after])
        self.mean = self._shaped([float(m) for m in mean])
        self._life, self._r = life, r

    @cached_property
    def _at_least(self) -> "list[npt.NDArray]":
        """Each period's probabilities of at least 0, 1, 2, ... events."""
        return [
            _g1_counts.at_least(self._life, self._r, float(x))
            for x in np.ravel(self.duration)
        ]

    @cached_property
    def _tables(self) -> Any:  # type: ignore[override]
        # (worked out when first asked for: the mean needs none of it)
        return [(t[:-1] - t[1:], 1.0 - t[1:]) for t in self._at_least]

    @property
    def infinite(self) -> Any:
        """The probability of infinitely many events, of the shape of the
        periods: 0 for ``q >= 0``."""
        return self._shaped([float(t[-1]) for t in self._at_least])

    def _past(self, cdf: npt.NDArray) -> float:
        return float(cdf[-1])

    def __repr__(self) -> str:
        interval = np.asarray(self.interval(0.1))
        none, infinite = self.pmf(0), np.asarray(self.infinite)

        def line(at: tuple) -> str:
            lo, hi = interval[at]
            text = (
                f"first {np.asarray(self.duration)[at]:g}: mean "
                f"{np.asarray(self.mean)[at]:.4g}, 90% predictive interval "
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
    probabilities of each number: calculated for the G1 process,
    simulated for the others."""

    if TYPE_CHECKING:
        model: Any
        restoration: float
        kind: str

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

    def _exact_mcf(self, x: npt.NDArray) -> npt.NDArray:
        life = self._g1(
            "mcf(method='exact')",
            "Use method='simulation', with more items for a smaller "
            "error (items=20000).",
        )
        r = 1.0 + float(self.restoration)
        after = life.infinite_after(r)
        if np.any(x > after):
            raise ValueError(
                "This model's expected number of events is infinite at "
                f"every time after {after:.4g}, so mcf(method='exact') has "
                f"no number to give: q = {self.restoration:.4g} is below "
                "0, each gap is shorter than the one before, and infinitely "
                "many fit in a finite time. count(x).pmf(k) gives the "
                "probability of k events by x, which is finite, and "
                "infinite_count_test() says how sure the data are that q "
                "is below 0. method='simulation' averages histories that "
                "are cut short once the gaps are tiny."
            )
        return _g1_counts.expected_count(life, r, x)

    def _mcf_method(
        self, method: "str | None", items: "int | None", random_state: Any
    ) -> str:
        """Which method ``mcf`` uses, its options checked."""
        simulating = items is not None or random_state is not None
        if method is None:
            exact = (
                not simulating
                and self._family() == "GeneralizedOneRenewal"
                and self.restoration >= 0
            )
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

        For :class:`GeneralizedOneRenewal` with ``q >= 0`` it is
        calculated, to about 1e-6 (of the count, where that is above 1),
        for any lifetime distribution. For the other models, and for
        ``q < 0``, it is estimated by simulating ``items`` histories to
        ``max(x)``.

        Parameters
        ----------

        x : array_like
            Times at which to evaluate the MCF.
        items : int, optional
            Number of histories to simulate, 1000 if not given. Giving it,
            or ``random_state``, asks for the simulation.
        random_state : int or numpy.random.Generator, optional
            Seed for a reproducible simulation.
        method : {"exact", "simulation"}, optional
            ``"exact"`` calculates it (``GeneralizedOneRenewal`` only) and
            ``"simulation"`` simulates. If not given, it is calculated
            where that is possible and neither ``items`` nor
            ``random_state`` is given.

        Returns
        -------

        numpy.ndarray
            The MCF at each value of ``x``.

        Raises
        ------

        ValueError
            For ``method="exact"`` where the expected count is infinite.
            With ``q < 0`` the gaps shrink so fast that infinitely many
            fit in a finite time, so it is infinite at every ``x > 0`` (or
            after ``g / -q`` for a lifetime of at least ``g``), unless a
            share of the lifetimes never ends. The probabilities of
            :meth:`count` are finite there, and :meth:`infinite_count_test`
            tests ``q``. The simulation there cuts each history short once
            its gaps are tiny, and its average depends on where.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> model = GeneralizedOneRenewal.from_params([10, 2], 0.2)
        >>> model.mcf([10, 50, 200]).round(4)
        array([0.7184, 3.727 , 8.9348])
        >>> model.mcf([10, 50, 200], items=5000, random_state=1).round(2)
        array([0.72, 3.73, 8.93])
        """
        if self._mcf_method(method, items, random_state) == "exact":
            return self._exact_mcf(np.atleast_1d(np.asarray(x, dtype=float)))
        return super().mcf(
            x,
            items=1000 if items is None else items,
            random_state=random_state,
        )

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
            How the model's curve is found, as in :meth:`mcf`.

        Returns
        -------

        matplotlib axes
            The axes with the plot.
        """
        return self._plot_with(
            ax,
            lambda x: self.mcf(
                x, items=items, random_state=random_state, method=method
            ),
        )

    def count(self, duration: npt.ArrayLike) -> NewUnitCount:
        """
        The distribution of the number of events of a new unit in its
        first ``duration``, at the model's parameters.

        Calculated to about 1e-6, for :class:`GeneralizedOneRenewal` at any
        ``q`` and any lifetime distribution.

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
            ``infinite``, the probability of infinitely many events, which
            is above 0 only for ``q < 0``.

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
        Events of a new unit in its first 20: mean inf, 90% predictive
        interval 1 to 5, P(none) 0.0183, P(infinitely many) 4.86e-05
        >>> model.count(20).pmf([0, 1, 2, 3]).round(4)
        array([0.0183, 0.2194, 0.3335, 0.2325])
        """
        life = self._g1(
            "count",
            "Simulate histories with time_terminated_simulation_data(T, "
            "items=...) and count their events instead.",
        )
        return NewUnitCount(
            life, 1.0 + float(self.restoration), read_duration(duration)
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
