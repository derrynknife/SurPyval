import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval import plotting
from surpyval.recurrent.inference import require_data
from surpyval.recurrent.nonparametric import NonParametricCounting
from surpyval.utils.model_data import event_data
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import label_axes

#: The histories (or futures of a unit) simulated where the caller does not
#: say how many: an average over them is out by about 1% of the spread of
#: one history's count.
SIMULATED_HISTORIES = 10_000

STALLED_WARNING = (
    "Some sequences came to near-zero interarrival times before reaching T: "
    "their events pile up towards a finite time (a possible asymptote, such "
    "as a G1 process with q < 0), so they were ended early at their last "
    "event."
)
#: A sequence whose time has not moved, to a double's precision, over this
#: many events in a row is piling up. One such gap says nothing: a lifetime
#: whose hazard is infinite at 0 has them (a Weibull of shape 0.1, one gap
#: in 40).
_STANDSTILL = 50
MAX_EVENTS_WARNING = (
    "Some sequences reached max_events ({}) before T; increase max_events or "
    "check the model parameters."
)
UNKNOWN_NEXT = (
    "the time to their next event could not be calculated, as at an age too "
    "large for the lifetime's hazard to be known there"
)


def warn_ended_early(run: "SimulatedSequences", stacklevel: int = 2) -> None:
    """Warn where sequences of ``run`` were ended because their events pile
    up or because their next one is unknown."""
    if run.stalled:
        warnings.warn(STALLED_WARNING, stacklevel=stacklevel + 1)
    if np.isfinite(run.lost_from):
        warnings.warn(
            f"Some sequences were ended early, the first at "
            f"{run.lost_from:.4g}: {UNKNOWN_NEXT}. The expected count after "
            "that time is given as nan.",
            stacklevel=stacklevel + 1,
        )


class SimulatedSequences:
    """
    The rows produced by :func:`simulate_sequences`, grouped by sequence and
    in time order within each: ``x`` the event (or end-of-observation)
    times, ``i`` the 0-based sequence index, ``c`` 0 for an event and 1 for
    the end-of-observation row at a sequence's ``close``. ``stalled`` and
    ``hit_max_events`` say whether any observed-to-``close`` sequence was
    ended early, and ``lost_from`` is the time from which one is unknown,
    ``inf`` if none is (see :func:`simulate_sequences`).
    """

    def __init__(
        self,
        x: np.ndarray,
        i: np.ndarray,
        c: np.ndarray,
        stalled: bool,
        hit_max_events: bool,
        lost_from: float = np.inf,
    ) -> None:
        self.x = x
        self.i = i
        self.c = c
        self.stalled = stalled
        self.hit_max_events = hit_max_events
        self.lost_from = lost_from

    def xicn(self) -> dict:
        """The rows as an ``xicn`` dict with 1-based item ids."""
        return {
            "x": self.x,
            "i": self.i + 1,
            "c": self.c,
            "n": np.ones(self.x.size, dtype=int),
        }


def open_uniforms(rng: np.random.Generator, size: int) -> np.ndarray:
    """``size`` uniforms on the open interval (0, 1): an exact 0 (a
    2**-53 chance per draw) would make ``-log(u)`` infinite."""
    u = rng.random(size)
    zero = u == 0.0
    while zero.any():
        u[zero] = rng.random(int(zero.sum()))
        zero = u == 0.0
    return u


def simulate_sequences(
    step: Callable,
    items: int,
    rng: np.random.Generator,
    close: "np.ndarray | None" = None,
    count: "np.ndarray | None" = None,
    tol: "float | None" = None,
    max_events: int = 10_000,
) -> SimulatedSequences:
    """
    Simulate ``items`` recurrent-event sequences together.

    Every sequence still running gets one event per round: the round draws
    one uniform per running sequence and asks ``step(idx, u)`` (from a
    model's ``_new_batch_sampler``) for their interarrival times at once, so
    a round costs a few array operations whatever the number of sequences.
    Because every running sequence has had the same number of events at the
    start of a round, a sampler can keep its history as one array per round.

    Each sequence is observed one of two ways:

    * to a fixed time, ``close[k]`` finite: events are drawn until one falls
      after ``close[k]``, and the sequence ends with an end-of-observation
      row (``c = 1``) at ``close[k]``. It ends early, at its last event, if
      its events are piling up towards a finite time or it reaches
      ``max_events``; ``stalled`` and ``hit_max_events`` record that it
      happened. The events are taken to be piling up once the last
      ``_STANDSTILL`` of them have not moved the time at all in double
      precision, which is the same in every time unit; or, with a ``tol``,
      at the first interarrival time below it. It also ends at its last
      event where ``step`` cannot say when the next one is (``nan``), and
      ``lost_from`` is the earliest time that happened.
    * to a fixed number of events, ``close[k]`` infinite (or ``close`` not
      given): exactly ``count[k]`` events are drawn, all observed.

    The uniforms are assigned round by round, so the draws for a given seed
    depend on how many sequences are simulated together.
    """
    close_arr = (
        np.full(items, np.inf)
        if close is None
        else np.asarray(close, dtype=float)
    )
    timed = np.isfinite(close_arr)
    count_arr = (
        np.zeros(items, dtype=int)
        if count is None
        else np.asarray(count, dtype=int)
    )
    if not np.all(timed | (count_arr >= 0)):
        raise ValueError("every sequence needs a close time or a count")

    running = np.zeros(items)
    n_events = np.zeros(items, dtype=int)
    unmoved = np.zeros(items, dtype=int)
    active = np.flatnonzero(timed | (count_arr > 0))
    stalled = hit_max = False
    lost_from = np.inf
    xs, ids, cs = [], [], []
    while active.size:
        gap = np.asarray(step(active, open_uniforms(rng, active.size)))
        lost = np.isnan(gap)
        if lost.any():
            if not np.all(timed[active[lost]]):
                raise ValueError(
                    f"{int(np.sum(lost & ~timed[active]))} of the {items} "
                    "sequences simulated to a number of events stopped "
                    f"short of it: {UNKNOWN_NEXT}. Simulate fewer events."
                )
            lost_from = min(lost_from, float(running[active[lost]].min()))
            active, gap = active[~lost], gap[~lost]
            if not active.size:
                break
        before = running[active]
        t = before + gap
        running[active] = t
        n_events[active] += 1
        is_timed = timed[active]
        over = ~is_timed & ~np.isfinite(t)
        if over.any():
            raise ValueError(
                f"{int(over.sum())} of the {items} sequences simulated to a "
                "number of events stopped short of it: their next event "
                "never comes under this model. Observe the sequences to a "
                "fixed time instead (time_terminated_simulation, or _data)."
            )
        past = is_timed & (t > close_arr[active])
        if tol is None:
            unmoved[active] = np.where(t == before, unmoved[active] + 1, 0)
            piling_up = unmoved[active] >= _STANDSTILL
        else:
            piling_up = gap < tol
        stall = is_timed & ~past & piling_up
        maxed = is_timed & ~past & ~stall & (n_events[active] >= max_events)
        counted = ~is_timed & (n_events[active] >= count_arr[active])
        xs.append(np.where(past, close_arr[active], t))
        ids.append(active)
        cs.append(past.astype(int))
        stalled = stalled or bool(stall.any())
        hit_max = hit_max or bool(maxed.any())
        active = active[~(past | stall | maxed | counted)]

    if not xs:
        empty = np.zeros(0)
        return SimulatedSequences(
            empty,
            empty.astype(int),
            empty.astype(int),
            stalled,
            hit_max,
            lost_from,
        )
    i = np.concatenate(ids)
    # Rounds are in time order, so a stable sort by sequence keeps each
    # sequence's rows in time order.
    order = np.argsort(i, kind="stable")
    return SimulatedSequences(
        np.concatenate(xs)[order],
        i[order],
        np.concatenate(cs)[order],
        stalled,
        hit_max,
        lost_from,
    )


def fit_mcf(xicn: dict) -> Any:
    """The nonparametric MCF of simulated sequences, without its variance
    (the simulations return the MCF alone)."""
    from surpyval.utils.recurrent_utils import handle_xicn

    # The singleton fitter instance (mypy sees the decorated class).
    fitter: Any = NonParametricCounting
    return fitter._point_estimate(handle_xicn(**xicn, as_recurrent_data=True))


class RecurrenceSimulationMixin:
    """
    Shared simulation machinery for fitted recurrent-event models.

    Every sequence is simulated by :func:`simulate_sequences`, which
    advances all of them together, one event per round. A model supplies
    the per-round draw through ``_new_batch_sampler``. The intensity models
    share the conditional inverse-CIF draw defined here; the only
    per-family difference is the extra arguments threaded into
    ``cif``/``inv_cif``: unconditional models pass none,
    proportional-intensity models pass the covariate vector (declared via
    ``_cif_args``). The renewal models supply their own sampler.
    """

    if TYPE_CHECKING:
        # The host model supplies these; declared rather than defined so a
        # model that forgets one still gets the AttributeError naming it.
        data: Any
        dist: Any
        params: Any

        def cif(self, x: Any, *args: Any) -> Any: ...
        def inv_cif(self, x: Any, *args: Any) -> Any: ...

    def _cif_args(self) -> tuple:
        """
        Extra positional arguments threaded into ``cif``/``inv_cif`` for each
        simulated sequence. Empty for unconditional models; the covariate
        vector for proportional-intensity models (which override this).
        """
        return ()

    def _new_batch_sampler(self, n: int) -> Callable:
        """
        Return ``step(idx, u) -> gaps`` for ``n`` sequences simulated
        together: it draws the next interarrival time of each sequence in
        ``idx`` from the uniforms ``u``, keeping every sequence's state
        (here the time of its last event) itself. See
        :func:`simulate_sequences` for how it is called.

        The next event is sampled by inverting the cumulative intensity
        conditional on the time of the previous event: a uniform ``u`` maps
        to the next event time ``inv_cif(cif(x_prev) - log(u))``. Any
        per-family arguments (e.g. the covariate vector) come from
        :meth:`_cif_args`.
        """
        cif_args = self._cif_args()
        x_prev = np.zeros(n)

        def step(idx: np.ndarray, u: np.ndarray) -> np.ndarray:
            prev = x_prev[idx]
            # Added on the cumulative-intensity scale. This used to go
            # through u * exp(-cif(x_prev)), which underflows to 0 once
            # the expected count passes about 745, so every later event
            # landed at inv_cif(inf).
            target = np.asarray(self.cif(prev, *cif_args), dtype=float)
            target = target - np.log(u)
            new = np.asarray(self.inv_cif(target, *cif_args), dtype=float)
            new = np.broadcast_to(new, prev.shape)
            x_prev[idx] = new
            return new - prev

        return step

    def _postprocess_simulated_model(self, model: Any) -> Any:
        """
        Adjust the fitted ``NonParametricCounting`` model in place before it is
        returned. A CoxLewis (log-linear) intensity has a non-zero baseline
        rate ``exp(alpha)`` at time zero that the simulated event counts do not
        carry, so it is added back to the MCF here. Other intensity models --
        and renewal models, which carry no top-level ``dist`` -- are left
        unchanged.
        """
        # The former Cox-Lewis mcf_hat correction was dead code (it
        # compared against the wrong name string) and would have been
        # wrong had it fired: cif(0) = 0 and the inverse-CIF sampler is
        # exact, so the simulated MCF needs no baseline offset (#288).
        return model

    def _check_count_reachable(self, events: int) -> None:
        """
        Refuse count termination for an intensity whose expected number
        of events over all time, ``cif(inf)``, is finite (a Cox-Lewis with
        ``beta < 0``): a sequence then has fewer than ``events + 1``
        events with positive probability, and is observed forever. (The
        renewal models, which have no ``cif``, check their own.)
        """
        if not hasattr(self, "cif"):
            return
        with np.errstate(all="ignore"):
            total = float(
                np.asarray(self.cif(np.inf, *self._cif_args()), dtype=float)
            )
        if not np.isfinite(total):
            return
        from scipy.stats import poisson

        short = float(poisson.cdf(events, total))
        raise ValueError(
            "count-terminated simulation needs the expected number of "
            "events to grow without bound, but this model's cumulative "
            "intensity levels off at cif(inf) = {:.4g} (a falling "
            "intensity). The number of events over all time is Poisson "
            "with that mean, so a sequence never reaches the {} events "
            "it is simulated to with probability {:.3g}. Use "
            "time_terminated_simulation (or _data) to observe the "
            "sequences to a fixed time instead.".format(
                total, events + 1, short
            )
        )

    def _simulate_count_xicn(
        self, events: int, items: int, random_state: "int | None"
    ) -> dict:
        """
        Simulate ``items`` count-terminated sequences and return the raw event
        data as an ``xicn`` dict (``events + 1`` exact events per sequence).
        """
        self._check_count_reachable(events)
        run = simulate_sequences(
            self._new_batch_sampler(items),
            items,
            as_generator(random_state),
            count=np.full(items, events + 1),
        )
        return run.xicn()

    def _simulate_to_time(
        self,
        T: float,
        items: int,
        tol: "float | None",
        max_events: int,
        random_state: "int | None",
    ) -> SimulatedSequences:
        """
        Simulate ``items`` time-terminated sequences. Each ends in a
        right-censored (c=1) row at ``T``, or an observed (c=0) row at its
        last event if it stalls, hits ``max_events`` or its next event is
        unknown. Warns in the latter cases.
        """
        run = simulate_sequences(
            self._new_batch_sampler(items),
            items,
            as_generator(random_state),
            close=np.full(items, float(T)),
            tol=tol,
            max_events=max_events,
        )
        warn_ended_early(run)
        if run.hit_max_events:
            warnings.warn(MAX_EVENTS_WARNING.format(max_events))
        return run

    def count_terminated_simulation_data(
        self, events: int, items: int = 1, random_state: "int | None" = None
    ) -> Any:
        """
        Simulate count-terminated recurrence data and return the raw events.

        Unlike :meth:`count_terminated_simulation` (which returns the fitted
        ``NonParametricCounting`` MCF), this returns the simulated event data
        itself, ready to be refitted or inspected via ``.x``/``.i``/``.c``/
        ``.n``.

        Parameters
        ----------

        events: int
            Each sequence is simulated to its ``events + 1``-th event (see
            the notes).
        items: int, optional
            Number of items (or sequences) to simulate. Default is 1.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible simulation.

        Returns
        -------

        SurpyvalData
            The simulated histories, one row per event and an end of
            observation row per item, each row's unit in ``i`` (items
            numbered from 1): ready to fit, or to read as ``x``, ``i``,
            ``c`` and ``n``.

        Raises
        ------

        ValueError
            If the model's expected number of events over all time,
            ``cif(inf)``, is finite (a Cox-Lewis with ``beta < 0``), or it
            is an ``ARI`` whose baseline falls: a sequence may then never
            reach its ``events + 1``-th event.

        Notes
        -----

        Count termination is a failure-terminated (Type II) scheme: each item
        is observed until its ``events + 1``-th event, so its observation
        window is the random time of that last event and every event is exact
        (``c = 0``). Parametric fits handle this correctly -- the
        interarrival/intensity likelihood ends at the last observed event and
        the MLE is consistent. The nonparametric MCF, however, is only reliable
        up to roughly ``events`` recurrences: beyond that the at-risk set is
        depleted and the curve is biased (which is why
        :meth:`count_terminated_simulation` trims to ``mcf_hat < events``). For
        a fixed-window observation scheme, use
        :meth:`time_terminated_simulation_data`, which right-censors each item
        at ``T``.
        """
        from surpyval.utils.recurrent_utils import handle_xicn

        xicn = self._simulate_count_xicn(events, items, random_state)
        return handle_xicn(**xicn).to_surpyval_data()

    def time_terminated_simulation_data(
        self,
        T: float,
        items: int = 1,
        tol: "float | None" = None,
        max_events: int = 10_000,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Simulate time-terminated recurrence data and return the raw events.

        Unlike :meth:`time_terminated_simulation` (which returns the fitted
        ``NonParametricCounting`` MCF), this returns the simulated event data
        itself, ready to be refitted or inspected via ``.x``/``.i``/``.c``/
        ``.n``. Each sequence is right-censored at ``T``.

        Parameters
        ----------

        T: float
            Time termination value.
        items: int, optional
            Number of items (or sequences) to simulate. Default is 1.
        tol: float, optional
            End a sequence at its first interarrival time below this value,
            in the model's time unit. By default a sequence is ended early
            only where its events pile up (see
            :meth:`time_terminated_simulation`).
        max_events: int, optional
            Hard per-sequence event cap that guarantees termination.
            Default is 10000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible simulation.

        Returns
        -------

        SurpyvalData
            The simulated histories, one row per event and an end of
            observation row per item, each row's unit in ``i`` (items
            numbered from 1): ready to fit, or to read as ``x``, ``i``,
            ``c`` and ``n``.
        """
        from surpyval.utils.recurrent_utils import handle_xicn

        run = self._simulate_to_time(T, items, tol, max_events, random_state)
        return handle_xicn(**run.xicn()).to_surpyval_data()

    def count_terminated_simulation(
        self, events: int, items: int = 1, random_state: "int | None" = None
    ) -> Any:
        """
        Simulate count-terminated recurrence data based on the fitted model.

        Parameters
        ----------

        events: int
            Each sequence is simulated to its ``events + 1``-th event, and
            the returned MCF is kept only where it is below ``events``
            (beyond that the items are dropping out of observation).
        items: int, optional
            Number of items (or sequences) to simulate. Default is 1.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible simulation. When ``None`` (default) the
            numpy global RNG is used.

        Returns
        -------

        NonParametricCounting
            An NonParametricCounting model built from the simulated data.

        Raises
        ------

        ValueError
            If the model's expected number of events over all time,
            ``cif(inf)``, is finite (a Cox-Lewis with ``beta < 0``), or it
            is an ``ARI`` whose baseline falls: a sequence may then never
            reach its ``events + 1``-th event. Use
            :meth:`time_terminated_simulation` for such a model.
        """
        xicn = self._simulate_count_xicn(events, items, random_state)

        model = fit_mcf(xicn)
        self._postprocess_simulated_model(model)
        mask = model.mcf_hat < events
        model.x = model.x[mask]
        model.mcf_hat = model.mcf_hat[mask]
        model.var = None
        return model

    def time_terminated_simulation(
        self,
        T: float,
        items: int = 1,
        tol: "float | None" = None,
        max_events: int = 10_000,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Simulate time-terminated recurrence data based on the fitted model.

        Parameters
        ----------

        T: float
            Time termination value.
        items: int, optional
            Number of items (or sequences) to simulate. Default is 1.
        tol: float, optional
            End a sequence at its first interarrival time below this value,
            in the model's time unit. By default a sequence is ended early
            only where its events pile up towards a time below T (a possible
            asymptote): where 50 of them in a row have not moved the time at
            all in double precision.
        max_events: int, optional
            Hard cap on the number of events simulated per sequence. This is
            the backstop that guarantees termination for sequences whose
            cumulative time cannot reach T. Default is 10000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible simulation. When ``None`` (default) the
            numpy global RNG is used.

        Returns
        -------

        NonParametricCounting
            An NonParametricCounting model built from the simulated data.

        Warnings
        --------

        A sequence is ended early at its last event, which is kept as an
        observed event (no censoring row at ``T``), if its events pile up
        (or an interarrival time falls below ``tol``, where one is given),
        it reaches ``max_events`` before T, or the time to its next event
        cannot be calculated; the MCF ends there in the last case. A warning
        is raised in each.
        """
        run = self._simulate_to_time(T, items, tol, max_events, random_state)
        model = fit_mcf(run.xicn())
        known = model.x <= run.lost_from
        if not known.all():
            model.x, model.mcf_hat = model.x[known], model.mcf_hat[known]
        self._postprocess_simulated_model(model)
        model.var = None
        return model

    @keeps_query_shape
    def mcf(
        self,
        x: ArrayLike,
        items: int = SIMULATED_HISTORIES,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Estimate the mean cumulative function (MCF) at ``x``.

        These models have no closed-form cumulative intensity, so the MCF is
        estimated by simulating ``items`` time-terminated sequences out to
        ``max(x)`` and reading off the nonparametric MCF. Increase ``items``
        for a smoother estimate; pass ``random_state`` for reproducibility.

        Parameters
        ----------

        x: array_like
            Times at which to evaluate the MCF.
        items: int, optional
            Number of sequences to simulate. Default is 10,000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible estimate.

        Returns
        -------

        numpy.ndarray
            The estimated MCF at each value of ``x``.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if x.size == 0:
            # Nothing to simulate to (the horizon is the largest time).
            return np.empty(0)
        # A missing time is NaN in the answer and plays no part in the
        # horizon: it made the horizon NaN, and the simulation empty
        # ("'x' cannot be empty", #382).
        known = x[~np.isnan(x)]
        if known.size == 0:
            return np.full(x.shape, np.nan)
        np_model = self.time_terminated_simulation(
            float(known.max()), items=items, random_state=random_state
        )
        return np_model.mcf(x)

    def plot(
        self,
        ax: Any = None,
        items: int = SIMULATED_HISTORIES,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Overlay the simulated MCF on the empirical MCF of the fitted data.

        Parameters
        ----------

        ax: matplotlib axes, optional
            Axes to draw on. A new one is created if not provided.
        items: int, optional
            Number of sequences to simulate for the model MCF. Default is
            10,000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible model curve.

        Returns
        -------

        matplotlib axes
            The axes with the plot.
        """
        return self._plot_with(
            ax, lambda x: self.mcf(x, items=items, random_state=random_state)
        )

    def _plot_with(self, ax: Any, mcf: Callable) -> Any:
        """The empirical MCF of the fitted data with the model's, ``mcf``
        of an array of times, over it."""
        require_data(self, "plot")
        x, r, d = event_data(self).to_xrd()
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        x_plot = np.linspace(0, float(event_data(self).x.max()), 200)
        plotting.observed_and_fitted(
            ax,
            (x, (d / r).cumsum()),
            (x_plot, mcf(x_plot)),
            observed_label="Observed MCF",
            fitted_label="Model MCF",
        )
        label_axes(ax, getattr(self, "unit", None), "Mean cumulative function")
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax
