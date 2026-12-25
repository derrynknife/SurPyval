"""
Model-validation diagnostics for fitted parametric recurrent models.

Everything here rests on the time-rescaling theorem: if events follow an
NHPP with cumulative intensity ``L(t)``, then the transformed event times
``L(t_1) < L(t_2) < ...`` follow a unit-rate homogeneous Poisson process.
Three consequences are used:

- the rescaled interarrival times ``L(t_k) - L(t_{k-1})`` are iid Exp(1)
  (cumulative-hazard residuals), so ``1 - exp(-e)`` are iid U(0, 1)
  (probability-integral-transform residuals). Only complete gaps are
  returned; an item's final gap is censored when its window closes before
  an event, and dropping it biases the returned residuals low;
- the observed count minus the expected count over each item's window is a
  martingale evaluated at the window close (martingale residuals);
- conditional on the number of events an item has in its observation
  window, the normalised transforms ``[L(t) - L(entry)] / [L(close) -
  L(entry)]`` are iid U(0, 1), which a Cramer-von Mises statistic tests
  (the construction behind Crow's power-law goodness-of-fit test,
  generalised to any fitted intensity).

The functions take the fitted model's ``EventHistoryData`` plus its CIF,
and are exposed as methods on ``ParametricRecurrenceModel``.
"""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval.recurrent.parametric._no_best_fit import run_offs_kept
from surpyval.utils.model_data import as_event_history, event_data
from surpyval.utils.rng import as_generator
from surpyval.utils.validation import check_option, option_error
from surpyval.utils.warnings import ignoring_warnings


def _validate_diagnostic_data(data: Any, what: str) -> None:
    """
    The diagnostics need exact event times: interval-censored (2D ``x`` or
    ``c == 2``) and left-censored (``c == -1``) observations cannot be
    placed in time, so they are rejected with an explanation; so is
    right-truncated data, a selection the diagnostics do not account for
    (#924).
    """
    from surpyval.utils.recurrent_utils import refuse_right_truncation

    refuse_right_truncation(data, what)
    if data.x.ndim != 1:
        raise ValueError(
            "{} requires exact event times; interval-censored data is not "
            "supported.".format(what)
        )
    if np.any((data.c != 0) & (data.c != 1)):
        raise ValueError(
            "{} requires exact event times; left- or interval-censored "
            "rows (c = -1 or c = 2) are not supported.".format(what)
        )


#: The public name of :func:`_validate_diagnostic_data` (the diagnostics
#: of ``diagnose()`` refuse the same data).
validate_diagnostic_data = _validate_diagnostic_data


def _per_item_windows(data: Any) -> list:
    """
    Group the data by item and resolve each item's observation window.

    Returns a list with one entry per (sorted-unique) item:
    ``(item, events, entry, close, explicit_close)`` where ``item`` is the
    item identifier, ``events`` are the item's observed event times (sorted,
    repeated per their counts ``n``), ``entry`` is its observation start (its
    finite left-truncation bound, else 0), ``close`` is the time its window
    closes (its finite right-truncation bound, else its right-censoring row,
    else its last event) and ``explicit_close`` says whether that close was
    given by the data (``tr`` or a ``c = 1`` row) or inferred from the last
    event (failure-truncated).
    """
    items = []
    for item in np.unique(data.i):
        mask = data.i == item
        x, c, n = data.x[mask], data.c[mask], data.n[mask]
        events = np.sort(np.repeat(x[c == 0], n[c == 0].astype(int)))
        entry = float(data.tl[mask][0])
        entry = entry if np.isfinite(entry) else 0.0

        if np.any(c == 1):
            close, explicit_close = float(x[c == 1].max()), True
        elif events.size:
            close, explicit_close = float(events[-1]), False
        else:
            continue
        items.append((item, events, entry, close, explicit_close))
    return items


def item_windows(data: Any) -> list:
    """
    Each item's observation window, as :func:`_per_item_windows` gives it:
    ``(item, events, entry, close, explicit_close)`` per item. Exact event
    times only (interval- and left-censored rows are refused).
    """
    data = as_event_history(data)  # a model.data, rows with units i
    _validate_diagnostic_data(data, "This method")
    return _per_item_windows(data)


def _as_item_cif(cif: Any) -> Callable:
    """
    Normalise the ``cif`` argument of the diagnostics into a factory that
    maps an item identifier to that item's CIF callable. A plain callable
    (the unconditional model's ``cif``) is reused for every item; a mapping
    of ``item -> callable`` (a regression model's per-item, covariate-scaled
    CIF) is looked up per item.
    """
    if callable(cif):
        return lambda item: cif
    return lambda item: cif[item]


def cumulative_hazard_residuals(data: Any, cif: Any) -> np.ndarray:
    """
    Rescaled interarrival times ``cif(t_k) - cif(t_{k-1})`` for every
    observed event (with ``t_0`` each item's entry time), pooled across
    items in sorted-item then time order. Under the fitted model the
    complete gaps are Exp(1), but each time-truncated item's final,
    censored gap is not returned, and that selection pulls the returned
    values below Exp(1) on average (see the model ``residuals`` methods).

    ``cif`` is either a single callable used for every item (an unconditional
    model) or an ``item -> callable`` mapping (a regression model, whose
    intensity is scaled per item by ``exp(Z'beta)``).
    """
    data = as_event_history(data)  # a model.data, rows with units i
    _validate_diagnostic_data(data, "Residuals")
    item_cif = _as_item_cif(cif)
    residuals = []
    for item, events, entry, _, _ in _per_item_windows(data):
        if events.size == 0:
            continue
        transformed = item_cif(item)(np.concatenate([[entry], events]))
        residuals.append(np.diff(transformed))
    if not residuals:
        raise ValueError("No observed events; no residuals to compute.")
    return np.concatenate(residuals)


def martingale_residuals(data: Any, cif: Any) -> np.ndarray:
    """
    Per-item martingale residuals: the observed event count minus the
    expected count ``cif(close) - cif(entry)`` over the item's observation
    window, one per sorted-unique item. Positive values mean the item had
    more events than the model expects.

    ``cif`` is either a single callable or an ``item -> callable`` mapping
    (see :func:`cumulative_hazard_residuals`).
    """
    data = as_event_history(data)  # a model.data, rows with units i
    _validate_diagnostic_data(data, "Residuals")
    item_cif = _as_item_cif(cif)
    residuals = []
    for item, events, entry, close, _ in _per_item_windows(data):
        cif_i = item_cif(item)
        expected = float(cif_i(close) - cif_i(entry))
        residuals.append(events.size - expected)
    return np.array(residuals)


def residuals_of(
    kind: str,
    gaps: Callable[[], np.ndarray],
    martingale: Callable[[], np.ndarray],
) -> np.ndarray:
    """The ``residuals(kind)`` of a recurrent model: its rescaled gaps
    (``'cumulative_hazard'``), their transform ``1 - exp(-e)``
    (``'pit'``), or its martingale residuals, from the callables that
    compute them."""
    if kind in ("cumulative_hazard", "pit"):
        e = gaps()
        if kind == "pit":
            return 1.0 - np.exp(-e)
        return e
    elif kind == "martingale":
        return martingale()
    raise option_error(
        "kind", kind, ("cumulative_hazard", "pit", "martingale")
    )


def intensity_residuals(data: Any, cif: Any, kind: str) -> np.ndarray:
    """:func:`residuals_of` for an intensity model, ``cif`` as for
    :func:`cumulative_hazard_residuals`."""
    return residuals_of(
        kind,
        lambda: cumulative_hazard_residuals(data, cif),
        lambda: martingale_residuals(data, cif),
    )


class GoodnessOfFitResult:
    """
    Result of the Cramer-von Mises goodness-of-fit test
    (:meth:`ParametricRecurrenceModel.cramer_von_mises`).

    Attributes
    ----------
    statistic : float
        The Cramer-von Mises statistic ``C^2_M`` of the pooled
        conditionally-uniform transforms of the event times.
    p_value : float
        Parametric-bootstrap p-value: the proportion of statistics from
        data simulated (and refitted) under the fitted model that are at
        least as large as the observed one.
    n_boot : int
        The number of successful bootstrap replicates behind ``p_value``.
    n_events : int
        The number of (transformed) event times in the statistic.
    n_systems : int
        The number of systems (items) in the data.

    Examples
    --------
    Is a constant failure rate (``HPP``) consistent with these failure
    times of one system? The p-value comes from a parametric bootstrap:

    >>> from surpyval.recurrent import HPP
    >>> x = [10, 19, 27, 34, 40, 45, 49, 52, 54]
    >>> result = HPP.fit(x).cramer_von_mises(n_boot=99, random_state=0)
    >>> round(result.statistic, 4)
    0.1872
    >>> result.n_events, result.n_systems
    (8, 1)
    >>> bool(result.p_value > 0.05)
    True
    """

    def __init__(
        self,
        statistic: float,
        p_value: float,
        n_boot: int,
        n_events: int,
        n_systems: int,
    ) -> None:
        self.statistic = statistic
        self.p_value = p_value
        self.n_boot = n_boot
        self.n_events = n_events
        self.n_systems = n_systems

    def __repr__(self) -> str:
        title = "Cramer-von Mises Goodness-of-Fit Test"
        return "\n".join(
            [
                title,
                "=" * len(title),
                "Null hypothesis  : events follow the fitted intensity",
                f"Statistic        : {self.statistic:.6g}",
                "p-value          : {p:.6g} ({n} bootstrap samples)".format(
                    p=self.p_value, n=self.n_boot
                ),
            ]
        )


def _conditional_uniforms(data: Any, cif: Any) -> tuple[np.ndarray, int]:
    """
    The conditionally-uniform transforms behind the Cramer-von Mises
    statistic, pooled across items. For a time-truncated item every event
    contributes ``[cif(t) - cif(entry)] / [cif(close) - cif(entry)]``; for
    a failure-truncated item the last event is the (random) window close,
    so the remaining events are normalised by the transform at that last
    event and it is itself excluded (Crow's ``M = N - 1`` convention).

    ``cif`` is either a single callable or an ``item -> callable`` mapping
    (see :func:`cumulative_hazard_residuals`).
    """
    item_cif = _as_item_cif(cif)
    u = []
    n_systems = 0
    for item, events, entry, close, explicit_close in _per_item_windows(data):
        n_systems += 1
        cif_i = item_cif(item)
        used = events if explicit_close else events[:-1]
        if used.size == 0:
            continue
        span = float(cif_i(close) - cif_i(entry))
        if span <= 0:
            continue
        u.append((cif_i(used) - cif_i(entry)) / span)
    if not u:
        raise ValueError(
            "No usable event times for the Cramer-von Mises statistic."
        )
    return np.concatenate(u), n_systems


def trend_test(
    data: Any,
    test: str = "laplace",
    alternative: str = "two-sided",
    *,
    alpha_ci: float = 0.05,
) -> Any:
    """
    Trend test for recurrent-event data: the null hypothesis is that the
    events follow a *homogeneous* Poisson process (no trend), so it checks
    whether the data warranted a time-varying intensity at all. The
    statistic uses only the event times and windows, not the fitted model,
    so it is shared by the parametric and proportional-intensity models.
    Each item is tested on its own window ``(entry, close]``, so delayed
    entry (left truncation) is allowed (#575).
    """
    data = as_event_history(data)  # a model.data, rows with units i
    from surpyval.recurrent.tests import laplace, mil_hdbk_189c

    _validate_diagnostic_data(data, "trend_test")
    tests = {"laplace": laplace, "mil_hdbk_189c": mil_hdbk_189c}
    check_option("test", test, tests)

    x, i, T, tl = [], [], {}, {}
    for item_id, (_, events, entry, close, explicit_close) in enumerate(
        _per_item_windows(data)
    ):
        if not explicit_close:
            # Failure-truncated: the last event is the truncation point,
            # exactly as the standalone tests treat T=None data.
            events = events[:-1]
        x.extend(events)
        i.extend([item_id] * events.size)
        T[item_id] = close
        tl[item_id] = entry
    return tests[test](
        x, i=i, T=T, tl=tl, alternative=alternative, alpha_ci=alpha_ci
    )


def cvm_statistic(u: ArrayLike) -> float:
    """
    The Cramer-von Mises statistic ``1/(12M) + sum_j (u_(j) -
    (2j - 1)/(2M))^2`` of a sample ``u`` against the standard uniform.
    """
    u = np.sort(np.asarray(u, dtype=float))
    m = u.size
    j = np.arange(1, m + 1)
    return float(1.0 / (12.0 * m) + np.sum((u - (2 * j - 1) / (2 * m)) ** 2))


def _renewal_conditional_uniforms(
    data: Any, increments: np.ndarray
) -> tuple[np.ndarray, int]:
    """
    The conditionally-uniform transforms behind the Cramer-von Mises statistic
    for a renewal / virtual-age process, which has no marginal cumulative
    intensity: the compensator ``Lambda(t_k)`` is the running sum of the
    per-interval rescaled increments (``increments`` aligned with ``data``
    rows), and conditional on the number of events the normalised transforms
    ``Lambda(t_k) / Lambda(close)`` are iid U(0, 1). A failure-truncated item's
    last event is its (random) window close, so it is excluded and the rest are
    normalised by the transform there (Crow's ``M = N - 1`` convention); a
    right-censored item uses all its events, normalised by the compensator at
    the censoring time.
    """
    increments = np.asarray(increments, dtype=float)
    c = np.asarray(data.c)
    u = []
    n_systems = 0
    for item in np.unique(data.i):
        mask = data.i == item
        cumulative = np.cumsum(increments[mask])
        c_item = c[mask]
        n_systems += 1
        close = float(cumulative[-1])
        if np.any(c_item == 1):
            used = cumulative[c_item == 0]
        else:
            used = cumulative[:-1]
        if used.size == 0 or close <= 0:
            continue
        u.append(used / close)
    if not u:
        raise ValueError(
            "No usable event times for the Cramer-von Mises statistic."
        )
    return np.concatenate(u), n_systems


def _cvm_pvalue(
    data: Any,
    payload: Any,
    simulate_refit: Callable,
    n_boot: int,
    random_state: "int | None",
    uniforms: Callable = _conditional_uniforms,
) -> "GoodnessOfFitResult":
    """
    Shared Cramer-von Mises core: the observed statistic comes from the
    conditionally-uniform transforms of ``data`` under ``payload`` (computed
    by ``uniforms(data, payload)``); the p-value is a parametric bootstrap
    driven by ``simulate_refit(rng)``, which simulates one dataset from the
    fitted model, refits it, and returns ``(sim_data, refit_payload)`` (or
    raises to signal a failed replicate). ``uniforms`` is
    :func:`_conditional_uniforms` for the intensity models (``payload`` is a
    per-item CIF) and :func:`_renewal_conditional_uniforms` for the renewal
    models (``payload`` is the per-interval rescaled increments).
    """
    _validate_diagnostic_data(data, "The Cramer-von Mises test")
    u, n_systems = uniforms(data, payload)
    observed = cvm_statistic(u)

    rng = as_generator(random_state)
    statistics: list = []
    failures = 0
    while len(statistics) < n_boot and failures < 2 * n_boot:
        try:
            # The optimiser explores extreme parameter values on its way to
            # the optimum; the resulting numerical warnings are routine, and
            # over hundreds of refits they would swamp the console.
            with ignoring_warnings(RuntimeWarning):
                sim_data, refit_payload = simulate_refit(rng)
                u_b, _ = uniforms(sim_data, refit_payload)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            failures += 1
            continue
        statistics.append(cvm_statistic(u_b))

    if not statistics:
        raise ValueError(
            "All bootstrap refits failed; cannot compute a p-value."
        )
    if failures:
        warnings.warn(
            "{} bootstrap replicate(s) failed and were resampled or "
            "dropped.".format(failures)
        )

    stats_arr = np.asarray(statistics)
    p_value = float(
        (1.0 + np.sum(stats_arr >= observed)) / (stats_arr.size + 1.0)
    )
    return GoodnessOfFitResult(
        statistic=observed,
        p_value=p_value,
        n_boot=int(stats_arr.size),
        n_events=int(u.size),
        n_systems=n_systems,
    )


def _simulate_window(
    rng: Any,
    entry: float,
    close: float,
    span: float,
    e0: float,
    inv_cif: Callable,
) -> tuple[np.ndarray, float]:
    """
    Simulate one item's window from the fitted intensity: the event count over
    ``[entry, close]`` is Poisson with mean ``span`` and the times are the
    inverse-CIF images of ``e0 + span * U`` for iid uniforms ``U``. Returns the
    sorted event times and the (right-censoring) window close.
    """
    count = rng.poisson(span) if span > 0 else 0
    times = np.sort(inv_cif(e0 + span * rng.uniform(size=count)))
    return times, close


def _simulate_windows(
    rng: Any,
    windows: list,
    mass: Callable,
    inv_cif: Callable,
    Z_of: "Callable | None" = None,
) -> Any:
    """
    One bootstrap data set for the Cramer-von Mises test of an intensity
    model: each item's window (``windows``, as :func:`_per_item_windows`)
    simulated by :func:`_simulate_window`, item by item in order, where
    ``mass(item, entry, close)`` gives ``(e0, span)``, the cumulative
    intensity at entry and over the window, and ``inv_cif(item)`` the
    inverse cumulative intensity. With ``Z_of(item)``, each item's
    covariate row, the data carries ``Z``. Raises ``ValueError`` for fewer
    than two simulated events (too few to refit).
    """
    from surpyval.utils.event_history_data import EventHistoryData

    x_b, i_b, c_b, tl_b, Z_b = [], [], [], [], []
    for item_id, (item, _, entry, close, _) in enumerate(windows):
        e0, span = mass(item, entry, close)
        times, close = _simulate_window(
            rng, entry, close, span, e0, inv_cif(item)
        )
        count = times.size
        x_b.extend([*times, close])
        i_b.extend([item_id] * (count + 1))
        c_b.extend([0] * count + [1])
        tl_b.extend([entry] * (count + 1))
        if Z_of is not None:
            Z_b.extend([Z_of(item)] * (count + 1))
    if (np.asarray(c_b) == 0).sum() < 2:
        raise ValueError("too few simulated events to refit")
    sim_data = EventHistoryData(
        np.asarray(x_b, dtype=float),
        np.asarray(i_b),
        np.asarray(c_b),
        np.ones(len(x_b), dtype=int),
        tl=np.asarray(tl_b, dtype=float),
    )
    if Z_of is not None:
        sim_data.Z = np.asarray(Z_b, dtype=float)
    return sim_data


def cramer_von_mises(
    model: Any, n_boot: int = 1000, random_state: "int | None" = None
) -> "GoodnessOfFitResult":
    """
    Cramer-von Mises goodness-of-fit test of a fitted parametric recurrent
    model; see :meth:`ParametricRecurrenceModel.cramer_von_mises` for the
    user-facing documentation.

    Parametric bootstrap: simulate each item's window from the fitted model
    (conditional on the fitted intensity the event count in a window is
    Poisson and the times are iid with density proportional to the intensity),
    refit, and recompute the statistic -- so the p-value accounts for the
    parameters having been estimated. Failure-truncated items are approximated
    by a window fixed at their last observed event.
    """
    data = event_data(model)
    if not hasattr(model.dist, "inv_cif"):
        raise ValueError(
            "The Cramer-von Mises test requires an invertible CIF; {} does "
            "not define inv_cif.".format(model.dist.name)
        )
    windows = _per_item_windows(data)

    def mass(item: Any, entry: float, close: float) -> tuple:
        span = float(model.cif(close) - model.cif(entry))
        return model.cif(entry), span

    def simulate_refit(rng: Any) -> tuple:
        sim_data = _simulate_windows(
            rng, windows, mass, lambda item: model.inv_cif
        )
        with run_offs_kept():
            refit = model.dist._fit_from_recurrent_data(sim_data)
        return sim_data, refit.cif

    return _cvm_pvalue(data, model.cif, simulate_refit, n_boot, random_state)


def cramer_von_mises_regression(
    model: Any, n_boot: int = 1000, random_state: "int | None" = None
) -> "GoodnessOfFitResult":
    """
    Cramer-von Mises goodness-of-fit test of a fitted proportional-intensity
    regression model; see
    :meth:`ProportionalIntensityModel.cramer_von_mises` for the user-facing
    documentation. Each item's window is simulated and its transforms are
    computed under its own covariate-scaled intensity ``Lambda_0 exp(Z'beta)``,
    and the bootstrap refits the full regression model per replicate.
    """
    data = event_data(model)
    if not hasattr(model.dist, "inv_cif"):
        raise ValueError(
            "The Cramer-von Mises test requires an invertible CIF; {} does "
            "not define inv_cif.".format(model.dist.name)
        )
    Z_by_item = {
        item: np.asarray(data.Z[data.i == item][0], dtype=float)
        for item in np.unique(data.i)
    }
    item_cif = model._item_cif_map()
    windows = _per_item_windows(data)

    def mass(item: Any, entry: float, close: float) -> tuple:
        e0 = float(model.cif(entry, Z_by_item[item]))
        return e0, float(model.cif(close, Z_by_item[item])) - e0

    def inv_cif(item: Any) -> Callable:
        return lambda x, Z=Z_by_item[item]: model.inv_cif(x, Z)

    def simulate_refit(rng: Any) -> tuple:
        sim_data = _simulate_windows(
            rng, windows, mass, inv_cif, Z_of=Z_by_item.__getitem__
        )
        # The fit warned once of an aliased column (#502); its refits, on
        # the same covariates, do not repeat it.
        from surpyval.univariate.regression._aliasing import collect_aliased

        with collect_aliased(), run_offs_kept():
            refit = model._fitter._fit_from_recurrent_data(
                sim_data, model._fitter_dist
            )
        refit_cif = {
            it: (
                lambda x, r=refit, Z=sim_data.Z[sim_data.i == it][0]: r.cif(
                    np.asarray(x, dtype=float), Z
                )
            )
            for it in np.unique(sim_data.i)
        }
        return sim_data, refit_cif

    return _cvm_pvalue(data, item_cif, simulate_refit, n_boot, random_state)


def renewal_resimulation(model: Any) -> Any:
    """``simulate(rng)``: the fitted imperfect-repair model's data drawn
    again, each item the way it was observed, for a parametric bootstrap
    (the Cramer-von Mises test's, and ``method='parametric_bootstrap'``'s
    bounds). It raises ``ValueError`` for a draw that cannot be observed
    as the data were (a sequence that stalls or hits the event cap
    before its close) or that has fewer than 2 events to refit."""
    from surpyval.utils.recurrent_utils import handle_xicn

    data = event_data(model)
    # How each item was observed drives its resimulation: an item whose
    # last row is an end-of-observation (c=1) row was watched to that fixed
    # time (time truncated); otherwise it was watched until its last event
    # (failure truncated), and its event count is what was fixed. The
    # bootstrap used to resimulate every item failure-truncated, which
    # misrepresents a fixed-window item's random event count.
    schemes = []
    for item in np.unique(data.i):
        mask = data.i == item
        c_item = data.c[mask]
        count = int((c_item == 0).sum())
        close = float(data.x[mask][-1]) if c_item[-1] == 1 else None
        schemes.append((count, close))

    # A failure-truncated item was watched until its count-th event, so
    # exactly that many are drawn, all exact. A time-truncated item was
    # watched to a fixed close, so events are drawn until the next one would
    # fall after it and the item ends in an end-of-observation (c=1) row
    # there -- its event count is random, as it was in the data.
    closes = np.array(
        [np.inf if close is None else close for _, close in schemes]
    )
    counts = np.array(
        [count if close is None else 0 for count, close in schemes]
    )

    Z = model._items_covariates()

    def simulate(rng: Any) -> Any:
        from surpyval.recurrent.simulation import simulate_sequences

        run = simulate_sequences(
            model._items_sampler(len(schemes)),
            len(schemes),
            rng,
            close=closes,
            count=counts,
        )
        # A time-truncated sequence whose interarrival times collapse (the
        # model heading for infinitely many events before its close) or
        # that reaches the event cap cannot be observed to its close: the
        # bootstrap counts the replicate as failed.
        if run.stalled or run.hit_max_events or np.isfinite(run.lost_from):
            raise ValueError(
                "simulated sequence did not reach its observation close"
            )
        x_b, i_b, c_b = run.x, run.i + 1, run.c
        if int(np.sum(np.asarray(c_b) == 0)) < 2:
            raise ValueError("too few simulated events to refit")
        sim_data = handle_xicn(
            np.asarray(x_b, dtype=float),
            np.asarray(i_b),
            np.asarray(c_b),
            # (each item with its own covariates, in a regression)
            Z=None if Z is None else Z[np.asarray(run.i, dtype=int)],
            as_recurrent_data=True,
        )
        return sim_data

    return simulate


def cramer_von_mises_renewal(
    model: Any, n_boot: int = 1000, random_state: "int | None" = None
) -> "GoodnessOfFitResult":
    """
    Cramer-von Mises goodness-of-fit test of a fitted renewal / virtual-age
    imperfect-repair model; see :meth:`RenewalModel.cramer_von_mises` for the
    user-facing documentation.

    These processes have no marginal cumulative intensity, so the transforms
    use the compensator built from each interval's rescaled increment (the
    conditional-intensity residual). The bootstrap resimulates every item
    from the fitted model the way it was observed, refits the full
    imperfect-repair model, and recomputes the statistic -- so the p-value
    accounts for the restoration and lifetime / intensity parameters having
    been estimated.
    It is therefore markedly slower than the residual diagnostics (each
    replicate is a multi-start optimisation).
    """
    data = event_data(model)
    fitter = model._fitter
    increments = fitter._rescaled_increments(model, data)
    resimulate = renewal_resimulation(model)

    def simulate_refit(rng: Any) -> tuple:
        sim_data = resimulate(rng)
        refit = fitter._refit(model, sim_data)
        refit_increments = refit._fitter._rescaled_increments(refit, sim_data)
        return sim_data, refit_increments

    return _cvm_pvalue(
        data,
        increments,
        simulate_refit,
        n_boot,
        random_state,
        uniforms=_renewal_conditional_uniforms,
    )
