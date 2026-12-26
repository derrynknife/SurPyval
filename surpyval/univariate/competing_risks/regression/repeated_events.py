"""The Fine-Gray estimating equation for events that repeat.

Fine and Gray's (1999) model of a competing risk keeps the units that
failed from another cause in the risk set, with the weight ``G(t-) /
G(x_i-)`` (``G`` the distribution of the censoring), so that the
coefficients act on the cumulative incidence: the mean number, 0 or 1, of
events of interest by ``t``. Ghosh and Lin (2002) do the same for events
that can happen many times until a terminal event: a unit that had the
terminal event stays in the risk set with that weight, having no more
events, and the coefficients act on the mean number of events by ``t``.
The weighted risk sets, the partial likelihood, its search and the
influence of the estimated censoring distribution are therefore those of
:mod:`.fine_gray`, and this module holds only what is different: a unit's
events are not its row in the risk set, but any number of times before its
end, and a unit is still at risk after one.

The functions take one row per unit. Times are only compared, so a caller
settles ties by the numbers it gives; where the terminal events at a time
come before the ends of observation there, number them so.

References
----------
- Fine & Gray (1999), "A proportional hazards model for the
  subdistribution of a competing risk", JASA 94(446).
- Ghosh & Lin (2002), "Marginal regression models for recurrent and
  terminal events", Statistica Sinica 12, 663-688.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.regression._aliasing import expand
from surpyval.univariate.regression.proportional_hazards.cox_ph import (
    warn_monotone,
)
from surpyval.utils.ipcw import censoring_survival, step_left_limit
from surpyval.utils.linalg import safe_inv
from surpyval.utils.no_maximum import warn_unverified

from .fine_gray import (
    _breslow_baseline,
    _censoring_martingale,
    _censoring_residuals,
    _cumsum,
    _event_residuals,
    _Part,
    _risk_set_sums,
    _risk_set_weights,
    _risk_sets,
    _RiskSets,
    _search_coefficients,
    subdistribution_rows,
)


class Histories(NamedTuple):
    """Units with events that repeat, until a terminal event or the end of
    observation: each unit's ``end``, whether the terminal event is what
    ended it, its covariates ``Z``, and each event's unit (its position
    among the units) and time."""

    end: npt.NDArray
    terminal: npt.NDArray
    Z: npt.NDArray
    event_unit: npt.NDArray
    event_time: npt.NDArray


class RepeatedFit(NamedTuple):
    """What :func:`fit_repeated` gives: the coefficients (``nan`` for an
    ``aliased`` one), the baseline's times and values at the covariates
    ``center``, each unit's influence on the coefficients (a row per unit
    and a column per coefficient, ``nan`` for one without a finite
    estimate), what the search reached, and the most that the weighted
    partial likelihood can be below its maximum, where that is proven."""

    beta: npt.NDArray
    aliased: npt.NDArray
    center: npt.NDArray
    times: npt.NDArray
    baseline: npt.NDArray
    influence: npt.NDArray
    maximum: str
    maximum_gap: float | None = None


def _risk(h: Histories) -> _Part:
    """The weighted risk sets at the events' times: every unit under
    observation, and every unit that had the terminal event before."""
    n = np.ones(h.end.size)
    g_times, g_vals = censoring_survival(h.end, ~h.terminal)
    G_x = step_left_limit(g_times, g_vals, h.end, before=1.0)
    none = np.zeros(h.end.size, dtype=bool)
    sets = _risk_sets(h.end, n, none, h.terminal, G_x, g_times, g_vals)
    times, d = np.unique(h.event_time, return_counts=True)
    sets = sets._replace(
        times=times,
        d=d.astype(float),
        start=np.searchsorted(h.end[sets.order], times, side="left"),
        G_t=step_left_limit(g_times, g_vals, times, before=1.0),
    )
    return _Part(sets.order, sets)


def start_stop_rows(h: Histories, cols: npt.NDArray) -> tuple:
    """The histories as rows the exact test of a run-off reads
    (:func:`_compared`): one for each stretch up to an event, and one
    for the stretch after the last. A unit's events at one time are one
    row: whether the likelihood has a maximum does not depend on how many
    there are."""
    units = np.arange(h.end.size)
    once = np.unique(np.column_stack([h.event_unit, h.event_time]), axis=0)
    unit = np.r_[once[:, 0].astype(int), units]
    # (the row to the end comes after an event at that time)
    last = np.r_[np.zeros(len(once)), np.ones(units.size)]
    x = np.r_[once[:, 1], h.end]
    order = np.lexsort((last, x, unit))
    unit, x, last = unit[order], x[order], last[order] == 1
    first = np.r_[True, unit[1:] != unit[:-1]]
    entry = np.where(first, -np.inf, np.r_[-np.inf, x[:-1]])
    dead = last & h.terminal[unit]
    # A stretch of no length holds no event time, but the terminal event
    # at the time of an event keeps its unit at risk after it.
    keep = (x > entry) | dead
    rows = (x, h.Z[unit][:, cols], ~last, dead, np.ones(x.size), None, entry)
    return tuple(v if v is None else v[keep] for v in rows)


def _compared(h: Histories, cols: npt.NDArray) -> tuple:
    """:func:`start_stop_rows` as ``_runoff_of_cause`` compares the rows."""
    x, Z, event, dead, n, strata, entry = start_stop_rows(h, cols)
    return subdistribution_rows(Z, x, event, dead, n, strata, entry)


def fit_repeated(
    h: Histories, center: bool = False, robust: bool = True
) -> RepeatedFit:
    """
    The solution of Ghosh and Lin's (2002) estimating equation with
    inverse probability of censoring weights,

        sum_i int (Z_i - Zbar(t)) dN_i(t) = 0,

    ``Zbar(t)`` the mean covariate of the risk set at ``t``, each unit
    ``i`` in it weighted by ``W_i(t) exp(beta'Z_i)``: ``W_i(t)`` is 1 up
    to the unit's end and, after a terminal event at ``x_i``, ``G(t-) /
    G(x_i-)``; ``G`` is the Kaplan-Meier of the ends of observation. The
    baseline is ``sum dN(t) / sum_i W_i(t) exp(beta'Z_i)`` (Breslow's).

    A unit's influence on the coefficients is ``A^-1 (eta_i + psi_i)``:
    ``A`` minus the derivative of the equation, ``eta_i`` the unit's own
    term with the weights held, ``sum_i int W_i(t) (Z_i - Zbar(t))
    (dN_i(t) - exp(beta'Z_i) dmu_0(t))``, and ``psi_i`` what it adds
    through its place in ``G`` (``fine_gray._censoring_residuals``). With
    ``robust`` false it is left out (``nan``).

    The left side is the gradient of the weighted log partial likelihood,

        sum_i int (beta'Z_i - log sum_k W_k(t) exp(beta'Z_k)) dN_i(t).

    The weights come from the ends of observation alone, before the
    coefficients are fitted, and none is negative, so it is concave in
    them, a sum of terms each linear less the log of a sum of
    exponentials, and its maximum is proven as ``CoxPH``'s and
    ``FineGray``'s are. The proof holds the weights as estimated: it says
    that no other coefficients solve this equation, not that ``G`` is
    right.

    ``center`` keeps the baseline at the covariates' mean over the units;
    otherwise it is moved to ``Z = 0``. Warns of a coefficient with no
    finite estimate and of a search that stopped short.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.competing_risks.regression.repeated_events \
import (
    ...     Histories,
    ...     fit_repeated,
    ... )
    >>> fit = fit_repeated(
    ...     Histories(
    ...         end=np.array([6.0, 9.0, 4.0, 8.0]),
    ...         terminal=np.array([True, False, True, False]),
    ...         Z=np.array([[0.0], [0.0], [1.0], [1.0]]),
    ...         event_unit=np.array([0, 1, 2, 2, 3]),
    ...         event_time=np.array([5.0, 7.0, 1.0, 3.0, 2.0]),
    ...     )
    ... )
    >>> fit.beta.round(3)
    array([0.405])
    """
    part = _risk(h)
    n = np.ones(h.end.size)
    mean = h.Z.mean(axis=0)
    Z = h.Z - mean
    p = Z.shape[1]
    found = _search_coefficients(
        n,
        [part],
        Z,
        h.Z,
        [Z[h.event_unit].sum(axis=0)],
        float(h.event_time.size),
        lambda cols: _compared(h, cols),
        prove=bool(
            np.all(part.sets.G_t >= 0)
            and np.all(part.sets.competing_over_G >= 0)
        ),
    )
    if found.runaway:
        warn_monotone(
            str(found.runaway),
            found.proportion,
            advice="remove the covariate, or merge its level with another",
        )
    elif found.maximum == "unverified":
        warn_unverified(
            "The proportional means fit",
            advice="check the covariates for near-collinear columns",
        )
    kept = found.kept
    beta = np.asarray(found.res.x, dtype=float)
    full = np.zeros(p)
    full[kept] = beta
    times, baseline = _breslow_baseline(
        part, Z, n, full, None if center else mean, h.Z
    )
    influence = np.full((h.end.size, kept.size), np.nan)
    if robust and found.derivatives is not None:
        information = found.derivatives[0]
        if np.all(np.isfinite(information)):
            with np.errstate(divide="ignore", invalid="ignore"):
                influence = _score_influence(h, part, Z[:, kept], beta)[
                    0
                ] @ safe_inv(information)
    influence[:, found.off] = np.nan
    whole = np.full((h.end.size, p), np.nan)
    whole[:, kept] = influence
    return RepeatedFit(
        expand(beta, kept, p),
        found.aliased,
        mean if center else np.zeros(p),
        times,
        baseline,
        whole,
        found.maximum,
        found.gap,
    )


def _score_influence(
    h: Histories, part: _Part, Z: npt.NDArray, beta: npt.NDArray
) -> tuple:
    """Each unit's influence on the estimating equation, ``eta_i + psi_i``
    of :func:`fit_repeated`, in the units' own order, with what the
    baseline's influence is made of (``fine_gray._event_residuals``)."""
    at, sets = part.rows, part.sets
    n = np.ones(at.size)
    none = np.zeros(at.size, dtype=bool)
    # Without events of their own the units' residuals are what they were
    # expected to have; each event is then added to its unit's.
    risk, _, dH, mean, resid = _event_residuals(
        Z[at], beta, sets, n, None, none, h.end[at]
    )
    resid = resid + _censoring_residuals(
        Z[at], risk, sets, n, ~h.terminal[at], h.end[at], dH, mean
    )
    out = np.zeros_like(resid)
    out[at] = resid
    k = np.searchsorted(sets.times, h.event_time)
    np.add.at(out, h.event_unit, Z[h.event_unit] - mean[k])
    return out, risk, dH, mean


def log_mean_influence(
    h: Histories,
    fit: RepeatedFit,
    times: npt.NDArray,
    z0: npt.NDArray,
) -> npt.NDArray:
    """
    Each unit's influence on the log of the mean number of events by each
    of ``times`` at the covariates ``z0``, ``log mu_0(t) + beta'z0``: one
    row per unit, one column per time (0 where the mean is 0).

    A unit moves the baseline directly, by its events and its place in
    the risk sets, ``int_0^t (dN_i - W_i exp(beta'Z_i) dmu_0) / S0``;
    through the coefficients, ``-int_0^t Zbar dmu_0`` times its influence
    on them; and through ``G`` in the weights, as in
    ``fine_gray._cif_log_hazard_influence``.
    """
    part = _risk(h)
    kept = np.flatnonzero(np.isfinite(fit.beta))
    center = h.Z.mean(axis=0)
    Z = (h.Z - center)[:, kept]
    beta = fit.beta[kept]
    psi = fit.influence[:, kept]
    if not kept.size:
        # Every coefficient aliased: the baseline is all there is
        Z = psi = np.zeros((h.end.size, 1))
        beta = np.zeros(1)
    _, risk, dH, mean = _score_influence(h, part, Z, beta)
    at, sets = part.rows, part.sets
    S0 = _risk_set_sums(risk, sets)
    k = np.searchsorted(sets.times, h.event_time)
    z = (np.asarray(z0, dtype=float) - center)[kept]
    z = z if kept.size else np.zeros(1)
    censored = ~h.terminal[at]
    out = np.zeros((h.end.size, np.size(times)))
    for j, t in enumerate(np.ravel(times)):
        upto = sets.times <= t
        H0 = float(dH[upto].sum())
        if not H0 > 0:
            continue
        step = np.where(upto, dH / S0, 0.0)
        L = -risk * _risk_set_weights(step, sets)
        L += _through_censoring(step, risk, sets, censored, h.end[at])
        own = np.zeros(h.end.size)
        own[at] = L
        np.add.at(own, h.event_unit, np.where(upto[k], 1.0 / S0[k], 0.0))
        own -= psi @ (dH[upto] @ mean[upto])
        out[:, j] = own / H0 + psi @ z
    return out


def _through_censoring(
    step: npt.NDArray,
    risk: npt.NDArray,
    sets: _RiskSets,
    censored: npt.NDArray,
    end: npt.NDArray,
) -> npt.NDArray:
    """Each unit's influence on the baseline through the estimated ``G``
    (the units in time order), ``step`` the baseline's increments over
    the risk sets' sums: the integral against its censoring martingale of
    ``q(u) / Y(u)``, ``q(u)`` the weight that the units gone before ``u``
    carry at the later event times, times ``step`` there."""
    times = np.unique(end[censored])
    if not times.size:
        return np.zeros(end.size)
    before = np.r_[0.0, _cumsum(sets.competing_over_G * risk)]
    after = np.r_[_cumsum((step * sets.G_t)[::-1])[::-1], 0.0]
    q = (
        before[np.searchsorted(end, times, side="left")]
        * after[np.searchsorted(sets.times, times, side="left")]
    )
    return _censoring_martingale(
        q[:, None], times, np.ones(end.size), censored, end
    )[:, 0]


__all__: list[Any] = [
    "Histories",
    "RepeatedFit",
    "fit_repeated",
    "log_mean_influence",
]
