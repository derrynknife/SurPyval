"""
The mean cumulative function (MCF) of recurrent events whose histories a
terminal event can end.

A machine is repaired until it is scrapped; a patient is readmitted until
death. After the terminal event no more events can happen, so the mean
number of events per unit by time :math:`t` is less than the MCF that
treats the terminal event as the end of observation, which is the mean for
units kept from ever having it. The estimator here is Ghosh and Lin's
(2000), which weights the rate of events among the units still at risk by
the probability of being there.

Reference
---------
Ghosh, D. and Lin, D. Y. (2000), "Nonparametric analysis of recurrent
events and death", Biometrics 56, 554-562.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.nonparametric.mcf import (
    _MCF_RANGE,
    NonParametricCounting,
    _observation_origin,
)
from surpyval.serialisation import ARRAY, FLOAT, Field, SerialisableMixin
from surpyval.univariate.nonparametric._support import (
    SUPPORT,
    check_support,
)
from surpyval.univariate.nonparametric.nonparametric import NonParametric
from surpyval.utils.dataframe import (
    column_arguments,
    frame_column,
    require_frame,
)
from surpyval.utils.no_bayes import STEP_FUNCTION, refuses_fit_bayes
from surpyval.utils.recurrent_data import (
    accepts_terminal_surpyval_data,
    notes_text,
    terminal_event_rows,
    unit_ends,
)
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    reject_unsupported_nonparametric,
)
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import NO_LIKELIHOOD, check_bound_method
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import (
    names_its_missing_bounds,
    refuses_other_letters,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from surpyval.utils.surpyval_data import SurpyvalData

#: The most (unit, time) cells of the influence functions held at once.
_CELLS = 2_000_000


@dataclass(frozen=True)
class _Histories:
    """Each unit's history on the grid of the distinct observed times.

    A unit is at risk at the grid times ``lo`` to ``hi``: after its entry,
    up to and including the end of its observation."""

    ids: list
    grid: npt.NDArray
    entry: npt.NDArray
    #: The grid position after the entry, and that of the end.
    lo: npt.NDArray
    hi: npt.NDArray
    #: 1 where the terminal event ended the history.
    delta: npt.NDArray
    #: Each recurrent event's unit and grid position.
    event_unit: npt.NDArray
    event_at: npt.NDArray
    origin: float

    @property
    def n_units(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class _Steps:
    """The estimate at each grid time, and what it is made of: ``r`` units
    at risk, ``d`` recurrent events, ``ended`` terminal events, and
    ``before`` the terminal survival just before the time."""

    r: npt.NDArray
    d: npt.NDArray
    ended: npt.NDArray
    before: npt.NDArray
    mcf: npt.NDArray


def _ratio(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
    """``a / b``, 0 where ``b`` is 0."""
    return np.divide(a, b, out=np.zeros(len(b)), where=b > 0)


def _estimate(h: _Histories, w: npt.NDArray | None = None) -> _Steps:
    """The Ghosh-Lin estimate, each unit counted ``w`` times (once by
    default): the point estimate, its bootstrap refits (whole numbers)
    and, by its derivatives, the influence functions all come from this
    one formula."""
    m = h.grid.size
    if w is None:
        w = np.ones(h.n_units, dtype=np.int64)
    joins = np.bincount(h.lo, weights=w, minlength=m + 1)
    leaves = np.bincount(h.hi + 1, weights=w, minlength=m + 1)
    r = np.cumsum(joins - leaves)[:m]
    d = np.bincount(h.event_at, weights=w[h.event_unit], minlength=m)
    ended = np.bincount(h.hi, weights=w * h.delta, minlength=m)
    survival = np.cumprod(np.where(r > 0, 1.0 - _ratio(ended, r), 1.0))
    before = np.r_[1.0, survival[:-1]]
    return _Steps(r, d, ended, before, np.cumsum(before * _ratio(d, r)))


def _influence(
    h: _Histories, s: _Steps, units: npt.NDArray | None = None
) -> npt.NDArray:
    """The influence of each unit on the estimate at each grid time,
    ``(units, times)``: the derivative of :func:`_estimate` in the unit's
    weight. The rows sum to zero, and the sum of their squares is the
    variance (the infinitesimal jackknife).

    With :math:`Y` at risk, :math:`dD` the terminal events and
    :math:`d\\hat{R}, d\\hat{\\mu}` the steps of the event rate and of the
    estimate, unit :math:`i` has

    .. math::
        \\psi_i(t) = \\sum_{u \\le t} \\frac{\\hat{S}(u-)}{Y(u)}
        \\big(dN_i(u) - Y_i(u)\\, d\\hat{R}(u)\\big)
        - \\sum_{u \\le t} d\\hat{\\mu}(u) \\sum_{v < u}
        \\frac{dD_i(v) - Y_i(v)\\, dD(v) / Y(v)}{Y(v) - dD(v)}.

    The first sum is the recurrent events' part (the Lawless-Nadeau
    deviations, where no terminal event happens); the second the terminal
    events', through the Kaplan-Meier estimate. Where every unit at risk
    has the terminal event, ``Y = dD``, the survival is 0 from there on
    whatever the weights, and that time adds nothing."""
    m = h.grid.size
    if units is None:
        units = np.arange(h.n_units)
    k = units.size
    at = np.arange(m)
    risk = (at >= h.lo[units, None]) & (at <= h.hi[units, None])
    # The recurrent events' part: the unit's events less those expected.
    position = np.full(h.n_units, -1)
    position[units] = np.arange(k)
    mine = position[h.event_unit] >= 0
    events = np.bincount(
        position[h.event_unit[mine]] * m + h.event_at[mine],
        minlength=k * m,
    ).reshape(k, m)
    steps = _ratio(s.before, s.r) * (events - risk * _ratio(s.d, s.r))
    # The terminal events' part, through the survival before each time.
    left = _ratio(np.ones(m), s.r - s.ended)
    log_s = -(risk * (_ratio(s.ended, s.r) * left))
    log_s[np.arange(k), h.hi[units]] += h.delta[units] * left[h.hi[units]]
    log_s = np.cumsum(log_s, axis=1)
    d_mu = s.before * _ratio(s.d, s.r)
    steps[:, 1:] -= log_s[:, :-1] * d_mu[1:]
    return np.cumsum(steps, axis=1)


def _influence_blocks(h: _Histories, s: _Steps) -> Iterator[npt.NDArray]:
    """:func:`_influence` of every unit, a block of units at a time."""
    block = max(1, _CELLS // h.grid.size)
    for start in range(0, h.n_units, block):
        units = np.arange(start, min(start + block, h.n_units))
        yield _influence(h, s, units)


def _variance(h: _Histories, s: _Steps) -> npt.NDArray:
    """The sum over the units of their squared influences."""
    out = np.zeros(h.grid.size)
    for psi in _influence_blocks(h, s):
        out += np.sum(psi**2, axis=0)
    return out


def _curve(
    x: npt.NDArray,
    mcf_hat: npt.NDArray,
    var: npt.NDArray | None,
    origin: float,
) -> NonParametricCounting:
    """An MCF estimate with these values, whose methods (the steps, the
    bounds, the support, the plot) the model here uses."""
    # (The name is the fitter, an instance: the class is its type.)
    fitted: Any = type(NonParametricCounting)
    curve = fitted()
    curve.x, curve.mcf_hat, curve.var = x, mcf_hat, var
    curve.origin = origin
    return curve


def _resampled(h: _Histories, resample: Resample) -> Any:
    """The curve of the units drawn, at the times of their own rows."""
    w = np.bincount(resample.drawn, minlength=h.n_units)
    s = _estimate(h, w)
    seen = np.zeros(h.grid.size, dtype=bool)
    seen[h.hi[w > 0]] = True
    seen[h.event_at[w[h.event_unit] > 0]] = True
    return _curve(h.grid[seen], s.mcf[seen], None, h.origin)


def _needed(i: Any, c: Any, terminal: Any, without: str) -> None:
    """The three arguments that tell the units' histories apart
    (``without`` the model of data without a terminal event)."""
    if i is None:
        raise ValueError(
            "'i' is needed: the unit each row belongs to. The variance "
            "compares units, so give each unit's rows its id."
        )
    if c is None:
        raise ValueError(
            "'c' is needed: 0 on a recurrent event, 1 on the row that "
            "closes a unit's observation (its end, or its terminal event)."
        )
    if terminal is None:
        raise ValueError(
            "'terminal' is needed: 1 on the row that closes a unit's "
            "observation where the terminal event closed it, 0 where the "
            "observation simply ended (or a dict {unit: 0 or 1}). Where "
            f"no terminal event is possible, use {without}."
        )


def read_histories(
    x: Any,
    i: Any,
    c: Any,
    terminal: Any,
    n: Any = None,
    tl: Any = None,
    model: str = "TerminalMCF",
    without: str = "NonParametricCounting",
) -> tuple[_Histories, npt.NDArray]:
    """The units' histories from the arrays ``TerminalMCF.fit`` takes,
    checked, and the time each unit's observation ended. ``model`` is the
    fit the refusals name, and ``without`` its counterpart for data
    without a terminal event.

    Examples
    --------
    >>> from surpyval.recurrent.nonparametric.terminal_mcf import (
    ...     read_histories,
    ... )
    >>> h, end = read_histories(
    ...     [2, 6, 3, 8], [1, 1, 2, 2], [0, 1, 0, 1], {1: 1, 2: 0}
    ... )
    >>> h.n_units, h.delta.tolist(), end.tolist()
    (2, [1, 0], [6.0, 8.0])
    """
    _needed(i, c, terminal, without)
    data = handle_xicn(x, i, c, n, tl=tl)
    reject_unsupported_nonparametric(data, model)
    if data.x.ndim == 2:
        raise ValueError(
            f"'x' must be one time per row: {model} takes exact "
            "event times and ends of observation, not intervals."
        )
    times = np.asarray(x, dtype=float)
    unit, flag = (np.broadcast_to(np.asarray(v), times.shape) for v in (i, c))
    ids, inv = np.unique(unit, return_inverse=True)
    end, delta = unit_ends(
        times, flag.astype(int), terminal, ids, inv.reshape(-1)
    )
    grid = np.unique(times)
    entry = data.item_observation_windows()[0]
    event = data.c == 0
    histories = _Histories(
        ids=data.ids,
        grid=grid,
        entry=entry,
        lo=np.searchsorted(grid, entry, side="right"),
        hi=np.searchsorted(grid, end),
        delta=delta.astype(np.int64),
        event_unit=data.item_rows()[1][event],
        event_at=np.searchsorted(grid, data.x[event]),
        origin=_observation_origin(data),
    )
    return histories, end


def _warn_no_weight(h: _Histories, s: _Steps) -> None:
    """Warn where the terminal survival falls to 0 before the last events:
    with delayed entry, a time at which every unit then at risk had the
    terminal event leaves the later events no weight."""
    dead = np.flatnonzero((s.r > 0) & (s.ended == s.r))
    if dead.size == 0 or dead[0] + 1 >= h.grid.size:
        return
    k = int(dead[0])
    later = int(np.sum(h.lo > k))
    lost = int(s.d[k + 1 :].sum())
    warnings.warn(
        f"The terminal survival falls to 0 at x = {h.grid[k]:g}, where the "
        f"{int(s.r[k])} unit(s) then at risk all had the terminal event, "
        f"though {later} unit(s) entered later (tl): their {lost} recurrent "
        "event(s) add nothing to the MCF, which is flat from there. Few "
        "units are under observation at early times. Estimate the MCF from "
        "a later time instead: leave out the units whose history ended by "
        "then and raise the others' tl to it.",
        stacklevel=caller_stacklevel(),
    )


@refuses_fit_bayes(
    "TerminalMCF",
    STEP_FUNCTION,
    "Use JointFrailty, the parametric model of events and a terminal event, "
    "with fit and its bounds.",
)
@names_its_missing_bounds
class TerminalMCF(SerialisableMixin):
    """
    The non-parametric mean cumulative function (MCF) of recurrent events
    whose histories a terminal event (scrapping, death) can end: Ghosh and
    Lin's (2000) estimate of the mean number of events per unit by time
    :math:`t`, units that have had the terminal event included, with no
    more events after it.

    .. math::
        \\hat{\\mu}(t) = \\sum_{u \\le t} \\hat{S}(u-)
        \\frac{dN(u)}{Y(u)},

    with :math:`dN(u)` the recurrent events at :math:`u`, :math:`Y(u)` the
    units at risk (under observation and without the terminal event) and
    :math:`\\hat{S}` the Kaplan-Meier survival of the terminal event. It
    does not assume that the recurrent and the terminal events are
    independent of each other; the end of observation (``terminal=0``)
    must be independent of both.

    **Which estimate to use.** ``NonParametricCounting`` treats the
    terminal event as the end of observation. It estimates the mean number
    of events a unit would have if it were kept from the terminal event,
    and that only if the terminal event is independent of the recurrences;
    it is the one to use where histories end for reasons that have nothing
    to do with the unit. ``TerminalMCF`` estimates how many events units
    actually have, which is what the cost of a fleet over its life is
    made of; it is never larger. A low ``TerminalMCF`` can come from few
    events or from early terminal events, so read it with
    ``terminal_survival``. ``JointFrailty`` is the parametric model of the
    same data (it takes the same arrays): it says how the terminal event
    depends on the recurrences, takes covariates and extrapolates, at the
    price of Weibull baselines and a frailty distribution. ``mcf_diff``
    compares the estimates of two groups, and ``GhoshLin`` is the
    regression on covariates of the mean estimated here.

    **How the data are given** (as for ``JointFrailty``). The rows of each
    unit ``i`` are its recurrent events (``c = 0``) and one row that
    closes its observation (``c = 1``), with ``terminal`` 1 on that row
    where the terminal event closed it and 0 where observation simply
    stopped. ``fit(data)`` takes a ``SurpyvalData`` with units, in which
    the terminal event is an event row with ``a = 1``.

    **Ties.** At one time the recurrent events come first, then the
    terminal events, then the ends of observation: a recurrent event at
    its unit's terminal event counts in full (weighted by the survival
    just before it), and a unit whose observation ends at a time is at
    risk for both kinds of event there, as in the Kaplan-Meier estimate.

    **Variance.** The sum over the units of their squared influences on
    the estimate (the infinitesimal jackknife), those on the terminal
    survival included. It assumes no Poisson process and lets a unit's
    events and its terminal event depend on each other. With no terminal
    events it is the Lawless-Nadeau variance.

    Attributes
    ----------
    x : numpy.ndarray
        The observed times, of events and of ends of observation.
    r, d : numpy.ndarray
        The units at risk and the recurrent events at each ``x`` (a fitted
        model only; not saved).
    mcf_hat, var : numpy.ndarray
        The estimate at each ``x``, and its variance.

    Examples
    --------
    Three pumps: the first scrapped at 6, after two repairs, the others
    still running at 8 and 10:

    >>> from surpyval.recurrent import NonParametricCounting, TerminalMCF
    >>> x = [2, 5, 6, 3, 8, 7, 9, 10]
    >>> i = [1, 1, 1, 2, 2, 3, 3, 3]
    >>> c = [0, 0, 1, 0, 1, 0, 0, 1]
    >>> terminal = [0, 0, 1, 0, 0, 0, 0, 0]
    >>> model = TerminalMCF.fit(x, i=i, c=c, terminal=terminal)
    >>> model.mcf([5, 7, 10]).round(3)
    array([1.   , 1.333, 2.   ])
    >>> model.terminal_survival.sf([5, 7]).round(3)
    array([1.   , 0.667])

    The estimate for pumps never scrapped is higher:

    >>> NonParametricCounting.fit(x, i=i, c=c).mcf([5, 7, 10])
    array([1. , 1.5, 2.5])
    """

    #: What ``fit(data)`` made of the data's terminal flags ``a``, shown by
    #: the repr; empty for a fit from arrays.
    notes: tuple = ()

    x: npt.NDArray
    r: npt.NDArray
    d: npt.NDArray
    mcf_hat: npt.NDArray
    var: npt.NDArray
    #: Where observation begins: time 0, or the earliest entry before it.
    origin: float = 0.0
    #: The ``(lower, upper)`` interval the MCF is defined on, set by
    #: :meth:`set_support`; ``None`` (the default) when it is not set.
    support: tuple[float, float] | None = None
    _histories: _Histories | None = None
    #: The first recurrent event at which one unit alone was at risk, from
    #: which every bound is NaN (as ``NonParametricCounting.lone_from``);
    #: ``None`` where two or more were at every event.
    lone_from: float | None = None
    _terminal: NonParametric

    # -- serialisation -----------------------------------------------------

    _model_tag = "TerminalMCF"
    _model_kind = "an MCF with a terminal event"
    _dict_notes = """
        The step arrays ``mcf`` and ``mcf_cb`` read (the times ``x``, the
        estimate ``mcf_hat`` and its variance ``var``) and the
        Kaplan-Meier model of the terminal event. The data is not stored,
        so a restored model has no bootstrap bounds.
    """
    _fields = (
        Field("x", ARRAY),
        Field("mcf_hat", ARRAY),
        Field("var", ARRAY),
        Field("origin", FLOAT, default=0.0),
        Field("lone_from", FLOAT, optional=True),
        Field(
            "terminal_survival",
            get=lambda model: model._terminal.to_dict(),
            restore=lambda model, d: setattr(
                model,
                "_terminal",
                NonParametric.from_dict(d["terminal_survival"]),
            ),
        ),
        SUPPORT,
    )

    def __repr__(self) -> str:
        title = "Non-Parametric Recurrence SurPyval Model"
        lines = [
            title,
            "=" * len(title),
            "Model            : Mean cumulative function with a terminal "
            "event (Ghosh-Lin)",
        ]
        h = self._histories
        if h is not None:
            ended = int(h.delta.sum())
            lines.append(
                "Data             : {} unit{}: {} recurrent event{}, {} "
                "terminal event{}".format(
                    h.n_units,
                    "" if h.n_units == 1 else "s",
                    h.event_at.size,
                    "" if h.event_at.size == 1 else "s",
                    ended,
                    "" if ended == 1 else "s",
                )
            )
        lines.append(
            "MCF at last time : {:.6g} at t = {:.6g}".format(
                float(self.mcf_hat[-1]), float(self.x[-1])
            )
        )
        return "\n".join(lines) + notes_text(self)

    @property
    def terminal_survival(self) -> NonParametric:
        """The Kaplan-Meier model of the time to the terminal event, the
        ends of observation right censored."""
        self._terminal.unit = self.unit
        return self._terminal

    @property
    def data(self) -> SurpyvalData | None:
        """The fitted histories as a ``SurpyvalData`` with units ``i``, the
        terminal event an event row with ``a = 1``, which ``fit(data)``
        takes; ``None`` for a model restored without its data."""
        h = self._histories
        if h is None:
            return None
        rows = np.r_[h.event_unit, np.arange(h.n_units)]
        x = h.grid[np.r_[h.event_at, h.hi]]
        a = np.r_[np.zeros(h.event_at.size), h.delta]
        c = np.r_[np.zeros(h.event_at.size), 1 - h.delta].astype(int)
        tl = h.entry[rows] if np.isfinite(h.entry).any() else None
        return terminal_event_rows(x, c, a, np.asarray(h.ids)[rows], tl=tl)

    @property
    def _mcf_curve(self) -> Any:
        """The estimate as the plain MCF's class, for its methods."""
        curve = _curve(self.x, self.mcf_hat, self.var, self.origin)
        curve.support = self.support
        curve.unit = self.unit
        curve.lone_from = self.lone_from
        h = self._histories
        if h is not None:
            curve._bootstrap_source = Resampling(
                np.ones(h.n_units), functools.partial(_resampled, h)
            )
        return curve

    # -- the functions -----------------------------------------------------

    def set_support(self, lower: float, upper: float) -> TerminalMCF:
        """
        Give the MCF an explicit support, ``[lower, upper]``: 0 from
        ``lower`` to the origin, the value at the last observed time from
        there to ``upper``, and NaN outside, for :meth:`mcf` and
        :meth:`mcf_cb` (see ``NonParametricCounting.set_support``).

        Carrying the last value says that no events happen after the last
        observed time. The data say so themselves where the terminal event
        ended the last history, so that the terminal survival is 0.

        Parameters
        ----------
        lower : float
            The lower end of the support; at most the origin.
        upper : float
            The upper end; at least the last observed time, and above
            ``lower``.

        Returns
        -------
        TerminalMCF
            The model itself, so the call can be chained.

        Examples
        --------
        >>> from surpyval.recurrent import TerminalMCF
        >>> model = TerminalMCF.fit(
        ...     [2, 5, 6, 3, 8], i=[1, 1, 1, 2, 2], c=[0, 0, 1, 0, 1],
        ...     terminal={1: 1, 2: 1},
        ... )
        >>> model.mcf([5, 20])
        array([1.5, nan])
        >>> model.set_support(0, 100).mcf([5, 20])
        array([1.5, 1.5])
        """
        curve = self._mcf_curve
        self.support = check_support(
            lower, upper, curve._origin(), float(self.x.max()), _MCF_RANGE
        )
        return self

    def mcf(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        """
        The estimated mean number of recurrent events per unit by ``x``.

        Parameters
        ----------
        x : array like
            The times at which to evaluate the MCF.
        interp : str, optional
            ``"step"`` (the default) for the right-continuous step
            estimate, or ``"linear"`` to interpolate linearly between the
            observed times (from 0 at the origin).

        Returns
        -------
        numpy array
            The MCF at each ``x``: 0 before the first event, NaN before
            the origin and after the last observed time (see
            :meth:`set_support`).
        """
        return self._mcf_curve.mcf(x, interp=interp)

    def mcf_cb(
        self,
        x: npt.ArrayLike,
        bound: str = "two-sided",
        interp: str = "step",
        *,
        alpha_ci: float = 0.05,
        bound_type: str = "log",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds for the MCF at the query times ``x``.

        Parameters
        ----------
        x : array like
            The times at which to compute the bounds.
        bound : str, optional
            ``"two-sided"`` (the default), ``"upper"`` or ``"lower"``.
        interp : str, optional
            ``"step"`` (the default) or ``"linear"``, as for :meth:`mcf`.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Defaults to 0.05.
            Keyword only, as are the arguments after it.
        bound_type : str, optional
            ``"log"`` (the default) for Wald bounds on the log scale,
            :math:`\\hat{\\mu} e^{\\pm z \\sqrt{V} / \\hat{\\mu}}`, which
            stay positive, or ``"plain"`` for
            :math:`\\hat{\\mu} \\pm z \\sqrt{V}`.
        method : ('wald', 'bootstrap'), str, optional
            ``'wald'`` (the default) is the normal approximation with the
            variance of the units' influence functions (see the class
            description). ``'bootstrap'`` draws the units with replacement
            ``n_boot`` times, each with its whole history, refits the MCF
            (the terminal survival with it) and takes the percentile
            interval of the refits at each ``x``; ``bound_type`` does not
            apply to it, and a model restored from a dictionary, without
            its data, refuses it. ``'lr'`` is refused: there is no
            likelihood to profile.
        n_boot : int, optional
            The number of bootstrap resamples (1000).
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling.

        Returns
        -------
        ConfidenceBounds or numpy array
            Two-sided, ``[lower, upper]`` on the last axis, labelled;
            one-sided, the bound itself. 0 before the first event and NaN
            where :meth:`mcf` is; NaN too, with a warning, where every
            unit had had the same number of events and so the variance,
            told from how the units differ, is 0, and from the first
            recurrent event at which one unit alone is still at risk
            (``lone_from``), whose events tell nothing of how the units
            differ.

        Notes
        -----
        The Wald bounds take the variance of the units' influence
        functions with the normal quantile, and are too narrow with few
        units. In a simulation of the coordinating review (events at rate
        0.8, a terminal event at hazard 0.08, ends uniform over (5, 12),
        ages 3 and 8), the 95% bounds held 0.761 and 0.728 of the time with
        3 units, 0.850 and 0.849 with 5, 0.911 and 0.906 with 10 and 0.937
        and 0.936 with 30. A jackknife variance with Student's t on the
        count of the units still watched, as ``NonParametricCounting``'s
        default, is not built for it yet.

        Examples
        --------
        >>> from surpyval.recurrent import TerminalMCF
        >>> model = TerminalMCF.fit(
        ...     [2, 5, 6, 3, 8, 7, 9, 10], i=[1, 1, 1, 2, 2, 3, 3, 3],
        ...     c=[0, 0, 1, 0, 1, 0, 0, 1], terminal={1: 1, 2: 0, 3: 0},
        ... )
        >>> bounds = model.mcf_cb(7)
        >>> print(bounds.lower.round(3), bounds.upper.round(3))
        0.894 1.989
        """
        check_alpha_ci(alpha_ci)
        refused = None
        if self._histories is None:
            refused = (
                "the bootstrap refits the data the model was fitted to, "
                "which this model does not carry (from_dict)",
                "method='wald' (the default)",
            )
        method = check_bound_method(
            self,
            "mcf_cb",
            method,
            ("wald",) if refused else ("wald", "bootstrap"),
            lr=NO_LIKELIHOOD,
            bootstrap=refused,
        )
        return self._mcf_curve.mcf_cb(
            x,
            bound,
            interp,
            alpha_ci=alpha_ci,
            bound_type=bound_type,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )

    def plot(
        self,
        *,
        alpha_ci: float = 0.05,
        plot_bounds: bool = True,
        ax: Axes | None = None,
        start: float = 0.0,
    ) -> Axes:
        """
        Plot the MCF as a step function, with its Wald bounds. The
        arguments are keyword only, as ``NonParametricCounting.plot``'s:
        the bounds' ``alpha_ci``, whether to draw them, the axes to draw
        on (the current ones by default) and the time the plot starts
        from. ``terminal_survival.plot()`` draws the terminal event's
        survival.

        Returns
        -------
        matplotlib Axes
        """
        check_alpha_ci(alpha_ci)
        return self._mcf_curve.plot(
            alpha_ci=alpha_ci, plot_bounds=plot_bounds, ax=ax, start=start
        )

    # -- fitting -----------------------------------------------------------

    @classmethod
    @takes_unit
    @accepts_terminal_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        i: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        terminal: Any = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | float | None = None,
    ) -> TerminalMCF:
        """
        Fit the MCF of recurrent events with a terminal event.

        Parameters
        ----------
        x : array like or SurpyvalData
            The times of the recurrent events and of the end of each
            unit's observation, pooled over the units. Or a
            ``SurpyvalData`` with units ``i`` holding the whole of the
            data, the terminal event marked by ``a = 1`` on its event row;
            the other data arguments are then left out, and the model's
            ``notes`` say what was made of a flag that was not given.
        i : array like
            The unit each row belongs to.
        c : array like
            0 on a recurrent event, 1 on the one row per unit that closes
            its observation. Counts in intervals (``c`` of -1 or 2) are
            refused.
        terminal : array like or dict
            1 on a unit's closing row (``c = 1``) where the terminal event
            closed its observation, 0 where observation simply stopped;
            0 on every event row. Or a dict ``{unit: 0 or 1}``.
        n : array like, optional
            The number of events in each row, as for
            ``NonParametricCounting``: 1 on every row (repeat the row for
            simultaneous events). Defaults to 1.
        tl : array like or scalar, optional
            Each unit's delayed entry: a scalar for every unit, one value
            per row (the same on a unit's rows) or one per unit in the
            sorted order of the ids. A unit is at risk of both kinds of
            event only after its ``tl``; it is in the data because it had
            not had the terminal event by then. Where every unit enters
            after a time, the MCF counts the events from then on of units
            without the terminal event at that time.

        Returns
        -------
        TerminalMCF
            The fitted estimate.

        Examples
        --------
        The arrays ``JointFrailty`` takes fit both models:

        >>> from surpyval.recurrent import JointFrailty, TerminalMCF
        >>> truth = JointFrailty.from_params(
        ...     recurrent=(10.0, 1.2), terminal=(20.0, 1.5), theta=0.5,
        ...     alpha=1.0,
        ... )
        >>> rows = truth.random(200, end=15.0, random_state=1)
        >>> model = TerminalMCF.fit(**rows)
        >>> model.mcf([5, 10, 15]).round(2), truth.mcf([5, 10, 15]).round(2)
        (array([0.37, 0.8 , 1.12]), array([0.4 , 0.81, 1.13]))
        """
        histories, end = read_histories(x, i, c, terminal, n, tl)
        return cls._from_histories(histories, end)

    @classmethod
    def _from_histories(cls, h: _Histories, end: npt.NDArray) -> TerminalMCF:
        from surpyval.univariate.nonparametric import KaplanMeier

        steps = _estimate(h)
        _warn_no_weight(h, steps)
        out = cls()
        out.x = h.grid
        out.r = steps.r.astype(np.int64)
        out.d = steps.d.astype(np.int64)
        out.mcf_hat = steps.mcf
        out.var = _variance(h, steps)
        out.origin = h.origin
        # (from there a lone unit's influence stops growing, and an
        # interval would keep its width as the estimate rises)
        lone = np.flatnonzero((steps.d > 0) & (steps.r == 1))
        out.lone_from = float(h.grid[lone[0]]) if lone.size else None
        out._histories = h
        out._terminal = KaplanMeier.fit(
            end,
            c=1 - h.delta,
            tl=h.entry if np.isfinite(h.entry).any() else None,
        )
        return out

    @classmethod
    @refuses_other_letters()
    @column_arguments("x", "i", "c", "terminal", "n", "tl")
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        i_col: str,
        c_col: str,
        terminal_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        *,
        a_col: str | None = None,
        **fit_options: Any,
    ) -> TerminalMCF:
        """
        Fit to an event log held in the columns of a
        :class:`pandas.DataFrame`, as ``JointFrailty.fit_from_df`` reads
        it.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log: one row per recurrent event and one per unit
            closing its observation.
        x_col, i_col, c_col, terminal_col : str
            The columns of ``x``, ``i``, ``c`` and ``terminal``. Give
            ``terminal_col`` or ``a_col``, not both.
        n_col, tl_col : str, optional
            The columns of the counts and of each unit's entry.
        a_col : str, optional
            In place of ``terminal_col``: the column of terminal flags of
            the data model, 1 on the event row (``c = 0``) of a unit's
            terminal event, 0 on its recurrent events, with a row
            ``c = 1`` at the end of the record of a unit that had none.
            A blank on a unit's last event reads as 1, which the model's
            ``notes`` say.
        **fit_options
            ``unit``.

        Returns
        -------
        TerminalMCF
            The model :meth:`fit` returns.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import TerminalMCF
        >>> log = pd.DataFrame({
        ...     "hours": [2, 5, 6, 3, 8],
        ...     "pump": ["A", "A", "A", "B", "B"],
        ...     "end": [0, 0, 1, 0, 1],
        ...     "scrapped": [0, 0, 1, 0, 0],
        ... })
        >>> model = TerminalMCF.fit_from_df(
        ...     log, "hours", "pump", "end", "scrapped"
        ... )
        >>> model.mcf([3, 6])
        array([1. , 1.5])
        """
        df = require_frame(df)
        if (terminal_col is None) == (a_col is None):
            raise TypeError(
                "Give terminal_col (1 on the row c = 1 that closes a "
                "unit's observation where the terminal event closed it) or "
                "a_col (1 on the event row of the terminal event), one of "
                "the two."
            )
        x = frame_column(df, x_col, "x_col", time=True)
        i = frame_column(df, i_col, "i_col")
        c = frame_column(df, c_col, "c_col")
        tl = (
            None
            if tl_col is None
            else frame_column(df, tl_col, "tl_col", time=True)
        )
        if a_col is not None:
            if n_col is not None:
                raise TypeError(
                    "n_col is not read with a_col: each row is one event; "
                    "repeat the row for simultaneous events."
                )
            frame_column(df, a_col, "a_col")
            data = terminal_event_rows(
                x.astype(float),
                c,
                df[a_col].to_numpy(dtype=float, na_value=np.nan),
                i,
                tl=None if tl is None else tl.astype(float),
            )
            return cls.fit(data, **fit_options)
        return cls.fit(
            x,
            i=i,
            c=c,
            terminal=frame_column(df, terminal_col, "terminal_col"),
            n=None if n_col is None else frame_column(df, n_col, "n_col"),
            tl=tl,
            **fit_options,
        )
