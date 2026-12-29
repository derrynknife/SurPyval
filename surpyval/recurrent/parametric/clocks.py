"""Intensity models on another clock: testing effort in place of time,
and a detection rate that changes at a point in time.

Both are one idea. A growth model's curve ``Lambda(t)`` supposes steady
testing; where the testing is not steady, the same curve holds on a clock
``u(t)`` that runs with the testing:

.. math::
    \\Lambda(t) = \\Lambda_0(u(t)), \\qquad
    \\lambda(t) = \\lambda_0(u(t))\\, u'(t).

- :class:`EffortClock`: ``u`` is the cumulative testing effort ``W(t)``
  (tester hours, test cases run), given as a table of effort per period
  or as a curve (Yamada, Ohtera and Narihisa 1986).
- :class:`ChangePoint`: ``u`` is time itself up to ``tau`` and runs at
  ``ratio`` times the speed after it, so every rate of the model is
  multiplied by ``ratio`` from ``tau`` on (for Goel-Okumoto, Zhao's 1993
  change-point model: ``b`` becomes ``ratio * b``). The curve is
  continuous at ``tau`` and keeps its total.

Each wraps any intensity model (``GoelOkumoto``, ``YamadaDelayedS``,
``MusaOkumoto``, ``CrowAMSAA``, ...) and is itself an intensity fitter,
whose ``fit`` returns the ``ParametricRecurrenceModel`` the others do.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as onp
from autograd.numpy.numpy_boxes import ArrayBox
from numpy.typing import ArrayLike
from scipy.optimize import curve_fit, minimize_scalar

import surpyval.utils.boxed_numpy as np
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.parametric.counting_process import (
    Boxable,
    exact_bounds_of,
    law_name,
)
from surpyval.utils.event_history_data import refuses_unmodelled_data
from surpyval.utils.model_data import event_data
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    reached,
)
from surpyval.utils.own_law import known_class
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.rng import as_generator
from surpyval.utils.surpyval_data import refuses_surpyval_data_with
from surpyval.utils.validation import ask_for_99_percent, warn_past_tested
from surpyval.utils.warnings import collecting_warnings, ignoring_warnings

from ._change_point_proof import no_best_change, prove_change
from ._change_point_search import ChangeTimes, failures
from ._no_best_fit import run_offs_are_kept
from ._rising_change_proof import likelier_change, rises_first
from .hpp import HPP
from .nhpp_fitter import NHPPFitter
from .software_growth import (
    LIMIT_MARGIN,
    GrowthNHPPFitter,
    _power_law_limit,
    _warn_at_the_limit,
    fit_against_limits,
    limit_centroids,
    refuse_late,
)

#: How much more likely a curve must be, in log-likelihood, for a fit to
#: move to its peak (``ChangePoint._at_the_higher_peak``).
_HIGHER = 1e-6
#: The ``psi`` past which a fit is tried nearer its limit, and the gain in
#: log-likelihood for which it is (``_towards_the_limit``).
_LARGE_PSI = 100.0
_NEARER = 1e-8

#: The entries of the likelihood's split of the data that are times
_TIME_KEYS: tuple[str, ...] = (
    "x_o",
    "x_o_prev",
    "x_right",
    "x_right_prev",
    "x_left",
    "x_left_prev",
    "x_i_l",
    "x_i_r",
    "sel_from",
    "sel_to",
    "gap_from",
    "gap_to",
)


# ---------------------------------------------------------------------------
# Testing effort
# ---------------------------------------------------------------------------
class EffortTable:
    """
    Testing effort by period: ``amounts[k]`` of effort (tester hours,
    test cases run) spent evenly over the period that ends at
    ``ends[k]`` (the first starts at 0). After the last period the
    effort goes on at the last period's rate.

    Parameters
    ----------
    ends : array_like
        The end of each period, increasing, each above 0.
    amounts : array_like
        The effort spent in each period: at least 0 (effort cannot be
        taken back), and not all 0.

    Examples
    --------
    >>> from surpyval.recurrent import EffortTable
    >>> effort = EffortTable([1, 2, 3], [10, 30, 20])
    >>> effort.cumulative([0.5, 2.0, 2.5, 4.0]).tolist()
    [5.0, 40.0, 50.0, 80.0]
    >>> effort.rate([0.5, 1.5]).tolist()
    [10.0, 30.0]
    """

    def __init__(self, ends: ArrayLike, amounts: ArrayLike) -> None:
        self.ends = onp.atleast_1d(onp.asarray(ends, dtype=float))
        self.amounts = onp.atleast_1d(onp.asarray(amounts, dtype=float))
        if self.ends.ndim != 1 or self.ends.shape != self.amounts.shape:
            raise ValueError(
                "ends and amounts must be flat and of one length (a "
                "period's end and its effort); got {} and {}".format(
                    self.ends.shape, self.amounts.shape
                )
            )
        starts = onp.concatenate([[0.0], self.ends[:-1]])
        if not onp.all(onp.isfinite(self.ends) & (self.ends > starts)):
            raise ValueError(
                "ends must be the periods' ends in increasing order, the "
                "first above 0; got {}".format(self.ends[:6])
            )
        bad = ~(onp.isfinite(self.amounts) & (self.amounts >= 0))
        if onp.any(bad):
            raise ValueError(
                "amounts must each be at least 0: effort is spent, never "
                "taken back, so cumulative effort cannot fall. Got {} in "
                "period(s) {}. Give the effort of each period, not a "
                "running total.".format(
                    self.amounts[bad][:5], (onp.flatnonzero(bad) + 1)[:5]
                )
            )
        if not self.amounts.sum() > 0:
            raise ValueError("amounts are all 0: no testing was done.")
        self._edges = onp.concatenate([[0.0], self.ends])
        self._total = onp.concatenate([[0.0], onp.cumsum(self.amounts)])
        self._rates = self.amounts / (self.ends - starts)

    def cumulative(self, t: Any) -> Any:
        """The effort spent by time ``t``."""
        t = onp.asarray(t, dtype=float)
        inside = onp.interp(t, self._edges, self._total)
        beyond = onp.maximum(t - self.ends[-1], 0.0) * self._rates[-1]
        return inside + beyond

    def rate(self, t: Any) -> Any:
        """The effort per unit time at ``t`` (that of the period ``t`` is
        in; a time on a boundary belongs to the period it ends)."""
        t = onp.asarray(t, dtype=float)
        k = onp.searchsorted(self.ends, t, side="left")
        return self._rates[onp.minimum(k, self._rates.size - 1)]

    def inverse(self, w: Any) -> Any:
        """The earliest time by which the effort ``w`` has been spent
        (``inf`` for effort never reached)."""
        w = onp.asarray(w, dtype=float)
        k = onp.searchsorted(self._total, w, side="left")
        k = onp.clip(k, 1, self._rates.size)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t = (
                self._edges[k - 1]
                + (w - self._total[k - 1]) / self._rates[k - 1]
            )
            beyond = self.ends[-1] + (w - self._total[-1]) / self._rates[-1]
        t = onp.where(w > self._total[-1], beyond, t)
        return onp.where(w <= 0, 0.0, t)

    def to_spec(self) -> dict:
        return {
            "kind": "EffortTable",
            "ends": self.ends.tolist(),
            "amounts": self.amounts.tolist(),
        }


#: WeibullEffort.fit given event data: its rows are periods of effort.
_NOT_EVENT_DATA = (
    "WeibullEffort.fit takes a table of testing effort, not event data: "
    "ends, the end time of each period, and amounts, the effort spent in "
    "it (as EffortTable(ends, amounts)). To fit failures on an effort "
    "clock, fit the events with EffortClock(base, effort).fit(data)."
)


@refuses_fit_bayes(
    "WeibullEffort",
    "it is a curve through the effort of each period, fitted by least "
    "squares: there is no likelihood",
    "Use fit; an intensity model on that clock has a Bayesian fit, as "
    "CrowAMSAA.fit_bayes: EffortClock(CrowAMSAA, effort).",
)
class WeibullEffort:
    """
    A Weibull-type curve of cumulative testing effort, ``W(t) = N (1 -
    exp(-beta t**m))``: ``N`` the effort that will be spent in all,
    rising slowly, then fast, then levelling off (for ``m > 1``).

    Parameters
    ----------
    N, beta, m : float
        Each above 0.

    Examples
    --------
    >>> from surpyval.recurrent import WeibullEffort
    >>> effort = WeibullEffort(100.0, 0.02, 2.0)
    >>> effort.cumulative([0.0, 5.0, 10.0]).round(2).tolist()
    [0.0, 39.35, 86.47]
    >>> curve = WeibullEffort.fit([2, 4, 6, 8, 10], [8, 20, 24, 18, 9])
    >>> round(curve.N, 1), round(curve.m, 2)
    (84.0, 2.11)
    """

    def __init__(self, N: float, beta: float, m: float) -> None:
        for name, value in (("N", N), ("beta", beta), ("m", m)):
            if not (onp.isfinite(value) and value > 0):
                raise ValueError(
                    f"{name} must be a number above 0; got {value!r}"
                )
        self.N, self.beta, self.m = float(N), float(beta), float(m)

    @classmethod
    @refuses_surpyval_data_with(_NOT_EVENT_DATA, argument="ends")
    def fit(cls, ends: ArrayLike, amounts: ArrayLike) -> WeibullEffort:
        """The curve through a table of effort by period (as
        :class:`EffortTable`'s), by least squares on the cumulative
        effort at the periods' ends."""
        table = EffortTable(ends, amounts)
        total = table._total[1:]
        span = float(table.ends[-1])

        def curve(t: Any, log_n: float, log_beta: float, log_m: float) -> Any:
            return onp.exp(log_n) * -onp.expm1(
                -onp.exp(log_beta) * (t / span) ** onp.exp(log_m)
            )

        with ignoring_warnings():
            fitted, _ = curve_fit(
                curve,
                table.ends,
                total,
                p0=[onp.log(1.2 * total[-1]), 0.5, 0.3],
                maxfev=20000,
            )
        m = float(onp.exp(fitted[2]))
        return cls(
            float(onp.exp(fitted[0])),
            float(onp.exp(fitted[1])) / span**m,
            m,
        )

    def cumulative(self, t: Any) -> Any:
        t = onp.asarray(t, dtype=float)
        return -self.N * onp.expm1(-self.beta * t**self.m)

    def rate(self, t: Any) -> Any:
        t = onp.asarray(t, dtype=float)
        with onp.errstate(divide="ignore", invalid="ignore"):
            return (
                self.N
                * self.beta
                * self.m
                * t ** (self.m - 1.0)
                * onp.exp(-self.beta * t**self.m)
            )

    def inverse(self, w: Any) -> Any:
        share = onp.asarray(w, dtype=float) / self.N
        with onp.errstate(divide="ignore", invalid="ignore"):
            t = (
                -onp.log1p(-onp.where(share < 1, share, 0.0)) / self.beta
            ) ** (1.0 / self.m)
        return onp.where(share < 1, t, onp.inf)

    def spent(self, start: Any, end: Any) -> Any:
        """The effort spent between ``start`` and ``end``: ``W(end) -
        W(start)``, worked out so that it keeps its digits where the
        curve has levelled off (a difference of two values near ``N``
        would lose them)."""
        start = onp.asarray(start, dtype=float)
        end = onp.asarray(end, dtype=float)
        with onp.errstate(over="ignore", invalid="ignore"):
            return (
                self.N
                * onp.exp(-self.beta * start**self.m)
                * -onp.expm1(-self.beta * (end**self.m - start**self.m))
            )

    def to_spec(self) -> dict:
        return {
            "kind": "WeibullEffort",
            "N": self.N,
            "beta": self.beta,
            "m": self.m,
        }


def _effort_from_spec(spec: dict) -> Any:
    if spec["kind"] == "EffortTable":
        return EffortTable(spec["ends"], spec["amounts"])
    return WeibullEffort(spec["N"], spec["beta"], spec["m"])


def _check_base(base: Any, what: str) -> None:
    from .spline_nhpp import refuse_spline

    refuse_spline(base, what)
    needed = ("cif", "iif", "log_iif", "inv_cif", "parameter_names", "bounds")
    if isinstance(base, (EffortClock, ChangePoint)) or not all(
        hasattr(base, a) for a in needed
    ):
        raise ValueError(
            "{} takes an intensity model to put on its clock: GoelOkumoto, "
            "YamadaDelayedS, InflectionS, MusaOkumoto, CrowAMSAA, Duane, "
            "CoxLewis or HPP; got {!r}".format(what, base)
        )


class _ClockFitter(NHPPFitter):
    """An intensity model whose time is another's, through a clock."""

    base: Any
    can_rise_again = True

    def _clock(self, x: Any, *extra: Any) -> tuple:
        """``(u(x), u'(x))``."""
        raise NotImplementedError

    def _unclock(self, u: Any, *extra: Any) -> Any:
        raise NotImplementedError

    def _split(self, params: tuple) -> tuple:
        k = len(self.base.parameter_names)
        return params[:k], params[k:]

    def cif(self, x: Boxable, *params: Boxable) -> Boxable:
        own, extra = self._split(params)
        return self.base.cif(self._clock(x, *extra)[0], *own)

    def iif(self, x: Boxable, *params: Boxable) -> Boxable:
        own, extra = self._split(params)
        u, speed = self._clock(x, *extra)
        return self.base.iif(u, *own) * speed

    def log_iif(self, x: Boxable, *params: Boxable) -> Boxable:
        own, extra = self._split(params)
        u, speed = self._clock(x, *extra)
        with onp.errstate(divide="ignore"):
            return self.base.log_iif(u, *own) + np.log(speed)

    def inv_cif(self, N: Boxable, *params: Boxable) -> Boxable:
        own, extra = self._split(params)
        return self._unclock(self.base.inv_cif(N, *own), *extra)

    def _clock_span(self, start: Any, x: Any, *extra: Any) -> tuple:
        """Where the stretch from ``start`` to ``start + x`` starts on the
        model's clock, and how long it is there: ``(u(start),
        u(start + x) - u(start))``. The base model's curve is smooth on
        that clock, where this one's intensity jumps with the clock's
        speed (at a period's end, at ``tau``)."""
        u_start = self._clock(start, *extra)[0]
        return u_start, self._clock(start + x, *extra)[0] - u_start


class EffortClock(_ClockFitter):
    """
    An intensity model run on cumulative testing effort in place of
    time: ``Lambda(t) = Lambda_0(W(t))``, where ``Lambda_0`` is the
    model's curve and ``W(t)`` the effort spent by ``t``. With
    ``GoelOkumoto`` this is the testing-effort model of Yamada, Ohtera
    and Narihisa, ``a (1 - exp(-b W(t)))``: ``b`` is then the detection
    rate per unit of effort. The model's parameters keep their names and
    meanings, on the effort scale.

    Use it where the testing was not steady (a team that grew, a holiday,
    a final push): the growth models read a week with little testing as a
    week with few faults left.

    Parameters
    ----------
    base : intensity fitter
        ``GoelOkumoto``, ``YamadaDelayedS``, ``InflectionS``,
        ``MusaOkumoto``, ``CrowAMSAA``, ``Duane``, ``CoxLewis`` or
        ``HPP``.
    effort : EffortTable, WeibullEffort or tuple
        The effort spent over time: a table of effort per period (an
        :class:`EffortTable`, or ``(ends, amounts)`` for one), or a
        :class:`WeibullEffort` curve. Effort cannot fall: a negative
        amount is refused.

    Notes
    -----
    The returned object is a fitter: its ``fit`` takes the data the base
    model's does, in time (not effort), and returns a
    ``ParametricRecurrenceModel`` whose ``cif``, ``iif``, bounds,
    ``remaining_faults``, ``time_to_intensity`` and ``release_time`` are
    in time. An exact failure time in a period with no effort has no
    likelihood, and is refused.

    References
    ----------
    Yamada, S., Ohtera, H. and Narihisa, H. (1986), "Software
    reliability growth models with testing-effort", IEEE Transactions on
    Reliability R-35(1), 19-23.

    Examples
    --------
    Failures counted in six weeks of testing, with the tester hours of
    each week:

    >>> import numpy as np
    >>> from surpyval.recurrent import EffortClock, GoelOkumoto
    >>> weeks = np.arange(6.0)
    >>> x = np.column_stack([weeks, weeks + 1])
    >>> hours = [40, 120, 160, 160, 80, 40]
    >>> on_effort = EffortClock(GoelOkumoto, (weeks + 1, hours))
    >>> model = on_effort.fit(x, c=[2] * 6, n=[6, 15, 14, 9, 3, 1])
    >>> model.params.round(4).tolist()
    [58.8584, 0.0028]
    >>> round(float(model.remaining_faults(6.0)), 1)
    10.9
    """

    def __init__(self, base: Any, effort: Any) -> None:
        _check_base(base, "EffortClock")
        if isinstance(effort, (tuple, list)) and len(effort) == 2:
            effort = EffortTable(*effort)
        if not all(
            hasattr(effort, a) for a in ("cumulative", "rate", "inverse")
        ):
            raise ValueError(
                "effort must be an EffortTable, a WeibullEffort or a pair "
                "(ends, amounts) of a table of effort per period; got "
                "{!r}".format(effort)
            )
        self.base = base
        self.effort = effort
        self.name = f"{base.name} on effort"
        self.parameter_names = list(base.parameter_names)
        self.bounds = tuple(base.bounds)
        self.has_scale = getattr(base, "has_scale", False)
        self.support = (0.0, onp.inf)
        self.total_parameter = getattr(base, "total_parameter", None)
        # What the refusals of data with no best fit read of a model
        if isinstance(base, NHPPFitter):
            self._shape_parameter = base._shape_parameter
            self._sooner = base._sooner
            self._curve_edges = base._curve_edges
        if isinstance(base, GrowthNHPPFitter):
            self._limit_power = base._limit_power
            self._limit_moment = base._limit_moment
            self._reciprocal_limit = base._reciprocal_limit
            self._mean_time_decides = base._mean_time_decides
            self._excess_decides = base._excess_decides
            self._limit_name = base._limit_name.replace("time", "effort")
            self._edge = base._edge

    def _repr_name(self) -> str:
        return f"EffortClock({type(self.base).__name__.rstrip('_')})"

    _clock_note = (
        " (Here the model runs on testing effort, not time: the failures "
        "are compared by the effort spent when each was found.)"
    )

    def _clock(self, x: Any, *extra: Any) -> tuple:
        return self.effort.cumulative(x), self.effort.rate(x)

    def _unclock(self, u: Any, *extra: Any) -> Any:
        return self.effort.inverse(u)

    def _clock_span(self, start: Any, x: Any, *extra: Any) -> tuple:
        spent = getattr(self.effort, "spent", None)
        if spent is None:
            return super()._clock_span(start, x)
        return self.effort.cumulative(start), spent(start, start + x)

    def to_spec(self) -> dict:
        return {
            "kind": "EffortClock",
            "base": law_name(self.base),
            "effort": self.effort.to_spec(),
        }

    def _check_identified(self, data: Any, how: str = "MLE") -> None:
        s = data.split_for_nhpp_likelihood()
        idle = onp.asarray(self.effort.rate(s["x_o"]), dtype=float) <= 0
        if onp.any(idle):
            raise ValueError(
                "{} failure time(s) fall where the effort's rate is 0 (the "
                "first at {:g}): a failure cannot be found with no "
                "testing, so the likelihood is 0. Check the effort table "
                "against the failure times, or give that period its "
                "effort.".format(int(idle.sum()), float(s["x_o"][idle][0]))
            )
        # The base model's own rules, on the effort clock
        super()._check_identified(data, how)
        if isinstance(self.base, GrowthNHPPFitter) and how == "MLE":
            refuse_late(self, data)

    def _likelihood_edge(self, s: dict) -> str | None:
        if not isinstance(self.base, NHPPFitter):
            return None
        return self.base._likelihood_edge(s)

    def _limits_to_beat(self, s: dict) -> list[float]:
        if not isinstance(self.base, NHPPFitter):
            return []
        speeds = float(onp.sum(onp.log(self.effort.rate(s["x_o"]))))
        limits = self.base._limits_to_beat(self._on_clock(s))
        return [limit + speeds for limit in limits]

    def _curve_times(self, q: onp.ndarray) -> onp.ndarray:
        return onp.asarray(self.effort.cumulative(q), dtype=float)

    def _on_clock(self, s: dict) -> dict:
        """The likelihood's split of the data with its times as effort."""
        return {
            k: (self._curve_times(v) if k in _TIME_KEYS else v)
            for k, v in s.items()
        }

    def _mean_times(self, data: Any) -> tuple | None:
        s = data.split_for_nhpp_likelihood()
        power = self.base._limit_power
        if power is None or onp.size(s["sel_to"]) or onp.size(s["gap_to"]):
            return None
        return limit_centroids(
            self._on_clock(s), power, self.base._limit_moment
        )

    def _no_growth(self, seen: float | None, limit: float | None) -> str:
        return (
            self.base._no_growth(seen, limit)
            .replace("mean time", "mean effort")
            .replace("mean squared time", "mean squared effort")
            .replace("test for longer", "test for more effort")
            + self._clock_note
        )

    def _near_limits(
        self, params: onp.ndarray, start: float, end: float
    ) -> list[tuple[str, onp.ndarray]]:
        near = getattr(self.base, "_near_limits", None)
        ends = self._curve_times(onp.array([start, end], dtype=float))
        if near is None:
            return []
        return [
            (name.replace("time", "effort"), limit)
            for name, limit in near(params, *ends.tolist())
        ]

    def _no_growth_curve(self) -> str:
        return (
            self.base._no_growth_curve().replace(
                "test for longer", "test for more effort"
            )
            + self._clock_note
        )

    def _too_steep(self) -> str:
        return self.base._too_steep() + self._clock_note

    def _default_start(self, data: Any, x_unique: Any, mcf_hat: Any) -> Any:
        if not hasattr(self.base, "_default_start"):
            # HPP: the events over the effort, in place of over the time
            last = float(onp.max(x_unique))
            rate = _plain_fit(self.base, data).params
            return rate * last / float(self.effort.cumulative(last))
        return self.base._default_start(
            data, onp.asarray(self.effort.cumulative(x_unique)), mcf_hat
        )

    def _search_units(self, data: Any) -> onp.ndarray:
        """The base model's own units, for the efforts at the times."""
        return _base_units(self.base, self.effort.cumulative(data.x))

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        how: str = "MLE",
        init: Any = None,
        frailty: str | None = None,
        cluster: Any = None,
        nested: bool = False,
    ) -> Any:
        fit = super()._fit_from_recurrent_data
        growth = isinstance(self.base, GrowthNHPPFitter)
        if not growth or frailty is not None or cluster is not None or nested:
            return fit(data, how, init, frailty, cluster, nested)
        # As the model's own fit, against its limits, here powers of the
        # effort.
        return fit_against_limits(self, data, how, init, fit)

    def _limit_log_likelihoods(self, data: Any) -> list[float]:
        """The greatest log-likelihood of each limit of a growth model
        on this clock: the base model's limit, ``c u**p``, on the effort
        ``u`` (none for a base model with no limit)."""
        if not isinstance(self.base, GrowthNHPPFitter):
            return []
        s = data.split_for_nhpp_likelihood()
        with onp.errstate(divide="ignore"):
            speeds = onp.sum(onp.log(self.effort.rate(s["x_o"])))
        s = self._on_clock(s)
        return [
            float(_power_law_limit(s, p) + speeds)
            for p in self.base._limits(s)
        ]


# ---------------------------------------------------------------------------
# A change point
# ---------------------------------------------------------------------------
class ChangePoint(_ClockFitter):
    """
    An intensity model whose rates change at a time ``tau``: the model's
    clock runs at ``ratio`` times its speed from ``tau`` on,

    .. math::
        \\Lambda(t) = \\Lambda_0(t) \\text{ for } t \\le \\tau, \\qquad
        \\Lambda(t) = \\Lambda_0(\\tau + \\rho\\,(t - \\tau))
        \\text{ after},

    with ``rho`` the parameter ``ratio``. For ``GoelOkumoto`` the
    detection rate ``b`` becomes ``ratio * b`` after ``tau`` (Zhao's
    change-point model); the total number of faults is unchanged and the
    curve is continuous at ``tau``. ``ratio = 1`` is no change. Use it
    for a known change in the testing (a new team, a new test strategy),
    or to look for one.

    Parameters
    ----------
    base : intensity fitter
        ``GoelOkumoto``, ``YamadaDelayedS``, ``InflectionS``,
        ``MusaOkumoto``, ``CrowAMSAA``, ``Duane``, ``CoxLewis`` or
        ``HPP``.
    tau : float, optional
        The time of the change; a failure at ``tau`` counts before it. By
        default it is estimated: the time of the greatest likelihood that
        leaves at least 3 failures on each side. The likelihood jumps at
        each failure, so it is worked out for a change just after each
        failure and for one just before the next: one of the two is the best
        of its stretch for each of these models (one of your own is searched
        in between too). A change just before a failure is the last number
        below the failure's time (``numpy.nextafter(105.0, 0.0)`` is
        104.99999999999999). For a constant rate (``HPP``) all of it is in
        closed form, and the estimate exact. For another model on more than
        200 stretches between failures, the best curves are searched for at
        some of them, every stretch is read at the curves in between, and
        those that come near the highest are searched too. (That takes about
        2 seconds for 1,000 failures and 10 to 30 for 5,000, but for
        ``InflectionS`` 15 seconds for 1,000.) Estimating ``tau`` needs exact
        failure times (not counts in periods) of one system.

    Notes
    -----
    The returned object is a fitter with the base model's parameters and
    ``ratio``; its ``fit`` returns a ``ParametricRecurrenceModel``, which
    carries ``change_point`` (a dict with ``tau``, and for an estimated
    ``tau`` the ``candidates`` looked at, two for each stretch between
    failures, their ``log_likelihood`` and the log-likelihood with no
    change, ``None`` where the model has no fit without one).

    With ``tau`` estimated, ``maximum`` is ``"verified"`` for ``HPP`` (a
    constant rate) and ``"not proven"`` for ``GoelOkumoto``, ``CoxLewis``,
    ``YamadaDelayedS``, ``RayleighDefects`` and ``InflectionS``: the best that
    a search of every stretch has found. For all of these but the last
    ``maximum_check()`` proves the estimate the best of all parameters and of
    all times that leave 3 failures on each side, which takes about as long as
    the fit. (With ``tau`` given, the fits of the first two are proven as they
    are made, and the next two on request.) For ``MusaOkumoto``,
    ``CrowAMSAA`` and ``Duane`` it is ``"local maximum"``, as their
    likelihood has no highest point where
    ``tau`` is unknown, whatever the data: it rises without limit for a
    change just before a failure as ``ratio`` goes to infinity, a burst at
    that instant. The estimate is the best peak with a ``ratio`` below
    1,000. So it is for ``InflectionS`` where more failures share one time
    than come after it.

    An estimated ``tau`` is not a parameter of the fitted model: its
    ``covariance()``, Wald bounds and ``aic()`` take ``tau`` as given, so
    the bounds are narrower, and the ``aic()`` lower by 2, than they would
    be with ``tau`` counted.
    :func:`change_point_cb` bounds an estimated ``tau`` and
    :func:`change_point_test` tests for no change.

    References
    ----------
    Zhao, M. (1993), "Change-point problems in software and hardware
    reliability", Communications in Statistics: Theory and Methods
    22(3), 757-768.

    Examples
    --------
    >>> from surpyval.recurrent import (
    ...     ChangePoint, GoelOkumoto, change_point_cb)
    >>> truth = ChangePoint(GoelOkumoto, tau=30.0).from_params(
    ...     [80, 0.01, 4.0])
    >>> truth.cif([30.0, 60.0]).round(2)
    array([20.73, 62.15])
    >>> d = truth.time_terminated_simulation_data(100.0, random_state=1)
    >>> model = ChangePoint(GoelOkumoto).fit(d.x, c=d.c)
    >>> round(model.change_point["tau"], 1)
    30.4
    >>> model.params.round(3).tolist()
    [88.937, 0.009, 4.577]
    >>> change_point_cb(model).round(1).tolist()
    [26.3, 30.7]
    """

    def __init__(self, base: Any, tau: float | None = None) -> None:
        _check_base(base, "ChangePoint")
        if tau is not None and not (onp.isfinite(tau) and tau > 0):
            raise ValueError(
                f"tau is the time of the change, above 0; got {tau!r}"
            )
        self.base = base
        self.tau = None if tau is None else float(tau)
        self.name = f"{base.name} with a change point"
        self.parameter_names = [*base.parameter_names, "ratio"]
        self.bounds = (*base.bounds, (0, None))
        self.has_scale = getattr(base, "has_scale", False)
        self.support = (0.0, onp.inf)
        self.total_parameter = getattr(base, "total_parameter", None)
        # a constant rate with a change in it is one step, up or down
        self.can_rise_again = base is not HPP

    def _repr_name(self) -> str:
        return f"ChangePoint({type(self.base).__name__.rstrip('_')})"

    def _tau(self) -> float:
        if self.tau is None:
            raise ValueError(
                "This ChangePoint has no tau (it is to be estimated by "
                "fit): give ChangePoint(model, tau=...) to use its "
                "functions or from_params."
            )
        return self.tau

    def _clock(self, x: Any, *extra: Any) -> tuple:
        tau, ratio = self._tau(), extra[0]
        after = x > tau
        # autograd's where only where a derivative is being taken
        boxed = isinstance(x, ArrayBox) or isinstance(ratio, ArrayBox)
        where = np.where if boxed else onp.where
        return (
            where(after, tau + ratio * (x - tau), x),
            where(after, ratio, 1.0),
        )

    def _unclock(self, u: Any, *extra: Any) -> Any:
        tau, ratio = self._tau(), extra[0]
        return np.where(u > tau, tau + (u - tau) / ratio, u)

    def to_spec(self) -> dict:
        return {
            "kind": "ChangePoint",
            "base": law_name(self.base),
            "tau": self.tau,
        }

    def from_params(self, params: ArrayLike, **kwargs: Any) -> Any:
        self._tau()
        model = super().from_params(params, **kwargs)
        model.change_point = {"tau": self.tau}
        return model

    def _default_start(self, data: Any, x_unique: Any, mcf_hat: Any) -> Any:
        return onp.append(_base_start(self.base, data, x_unique, mcf_hat), 1.0)

    def _search_units(self, data: Any) -> onp.ndarray:
        """The base model's own units, and 1 for ``ratio``."""
        return onp.append(_base_units(self.base, data.x), 1.0)

    def _closed_form_mle(self, data: Any) -> onp.ndarray | None:
        """The exact MLE of ``ChangePoint(HPP, tau)``, as ``HPP`` has its
        own: on each side of ``tau`` the failures over the time observed
        there,

        .. math::
            \\hat\\lambda = \\frac{n_{\\le\\tau}}{E_{\\le\\tau}}, \\qquad
            \\hat\\rho = \\frac{n_{>\\tau} / E_{>\\tau}}{\\hat\\lambda},

        the likelihood being ``n log(lambda) + n_> log(rho) - lambda
        (E_<= + rho E_>)``. The search agreed with it to only about 1e-5.
        ``None`` for any other base model, and for counts in periods or
        right truncation, whose terms do not split at ``tau`` this way
        (they are searched)."""
        if exact_bounds_of(self.base) != "HPP":
            return None
        s = data.split_for_nhpp_likelihood()
        if any(
            onp.size(s[k]) for k in ("x_left", "x_i_l", "sel_to", "gap_to")
        ):
            return None
        tau = self._tau()
        ends = (s["x_o"], s["x_right"])
        starts = (s["x_o_prev"], s["x_right_prev"])

        def exposure(part: Any) -> float:
            return float(
                sum(
                    onp.sum(part(onp.asarray(b, dtype=float)))
                    - onp.sum(part(onp.asarray(a, dtype=float)))
                    for a, b in zip(starts, ends)
                )
            )

        before = exposure(lambda t: onp.minimum(t, tau))
        after = exposure(lambda t: onp.maximum(t - tau, 0.0))
        n_after = int(onp.sum(onp.asarray(s["x_o"]) > tau))
        n_before = onp.size(s["x_o"]) - n_after
        if not (n_before and n_after and before > 0 and after > 0):
            return None
        rate = n_before / before
        return onp.array([rate, (n_after / after) / rate])

    def _limit_log_likelihood(self, data: Any, ratio: float) -> float:
        """The greatest log-likelihood of the limit of the model at the
        edge of its parameters: the base model's limit, ``c u**p``, on
        this clock, ``u`` running ``ratio`` times as fast after
        ``tau`` (for ``p = 1``, a constant rate that changes at
        ``tau``). Maximised over ``c`` in closed form and over the
        ratio by a search from ``ratio``."""
        s = data.split_for_nhpp_likelihood()
        late = int(onp.sum(s["x_o"] > self._tau()))
        best = -onp.inf
        for p in self.base._limit_powers():

            def loss(log_ratio: float, p: int = p) -> float:
                rho = float(onp.exp(log_ratio))
                clocked = {
                    k: (self._clock(v, rho)[0] if k in _TIME_KEYS else v)
                    for k, v in s.items()
                }
                with onp.errstate(all="ignore"):
                    value = _power_law_limit(clocked, p) + late * log_ratio
                return -value if onp.isfinite(value) else 1e300

            start = float(onp.log(ratio))
            res = minimize_scalar(
                loss, bracket=(start - 0.5, start + 0.5), tol=1e-10
            )
            best = max(best, -float(min(res.fun, loss(start))))
        return best

    def _check_beats_limit(
        self, data: Any, model: Any, ends: Any = None
    ) -> None:
        """Refuse a fit that does not beat the model's limit where no change
        is proven to be as likely as that, and warn elsewhere: the search
        then ran to the edge of the parameters, and stopped anywhere. ``ends``
        are the stretches that an estimated ``tau`` was chosen from."""
        if not isinstance(self.base, GrowthNHPPFitter):
            return
        if not self.base._limit_powers():
            return
        limit = self._limit_log_likelihood(data, float(model.params[-1]))
        if model.maximum_gap is not None:
            return
        if _log_likelihood(model) > limit + LIMIT_MARGIN:
            return
        named = f"{self.base._limit_name} on each side of the change at tau = "
        named += f"{self._tau():g}, at different levels"
        constant = self.base._limit_powers() == (1,)
        if not run_offs_are_kept() and not no_best_change(
            self.base, data, ends, None if ends is not None else self._tau()
        ):
            model.maximum = "no finite maximum"
            advice = "test for longer, until the failures slow"
            if constant:
                advice = (
                    "fit ChangePoint(HPP, tau=...), a constant rate that "
                    f"changes at tau, or {advice}"
                )
            _warn_at_the_limit(self, named, advice)
            return
        raise NoFiniteMaximumError(
            self.base._no_growth(None, None)
            + f" (With a change the limit is {named}."
            + (
                " ChangePoint(HPP, tau=...) fits that: a constant rate that "
                "changes at tau."
                if constant
                else ""
            )
            + ")"
        )

    def _check_no_burst(self, s: dict) -> None:
        """Refuse a ``CoxLewis`` on one system whose failures up to ``tau``
        are all at ``tau``. With ``b = v p / (tau - s)`` its log-likelihood
        rises as ``n1 log(v)`` with ``v``: a rate that rises to a burst at that
        instant (docs/proofs/growth.rst)."""
        from ._change_point_region import _kind

        x, tau = onp.asarray(s["x_o"], dtype=float), self._tau()
        if (
            _kind(self.base) != "CoxLewis"
            or onp.size(s["n_i"])
            or onp.size(s["n_left"])
            or onp.size(s["sel_to"])
            or onp.size(s["gap_to"])
            or x.min() < tau
        ):
            return
        starts = onp.concatenate([s["x_o_prev"], s["x_right_prev"]])
        ends = onp.concatenate([s["x_o"], s["x_right"]])
        if onp.sum(ends - starts) > ends.max() - starts.min() + 1e-9 * tau:
            # (more than one system)
            return
        raise NoFiniteMaximumError(
            f"The {self.name} model has no maximum-likelihood fit to these "
            f"data: every failure up to tau = {tau:g} is at tau itself, so "
            "the likelihood rises without limit as beta grows, a burst of "
            "failures at that instant. Put the change before them (tau="
            "numpy.nextafter(tau, 0) counts them after it) if there are "
            "earlier failures, or fit CoxLewis or ChangePoint(HPP, tau=...)."
        )

    def _check_identified(self, data: Any, how: str = "MLE") -> None:
        """Refuse a ``tau`` with no failure on one of its sides: the
        likelihood then has no maximum in ``ratio``."""
        tau = self._tau()
        s = data.split_for_nhpp_likelihood()
        counted = [
            (s["x_left_prev"], s["x_left"], s["n_left"]),
            (s["x_i_l"], s["x_i_r"], s["n_i"]),
        ]
        before = int(onp.sum(s["x_o"] <= tau))
        after = int(onp.sum(s["x_o"] > tau))
        for lo, hi, n in counted:
            n = onp.asarray(n, dtype=float)
            before += int(onp.sum(n[onp.asarray(lo, dtype=float) < tau]))
            after += int(onp.sum(n[onp.asarray(hi, dtype=float) > tau]))
        if before and after:
            if how == "MLE" and not run_offs_are_kept():
                self._check_no_burst(s)
            return
        last = max(
            (float(onp.max(s[k])) for k in _TIME_KEYS if onp.size(s[k])),
            default=0.0,
        )
        raise ValueError(
            "tau = {:g} has no failure {} it (the data run to {:g}), so "
            "the change in the rate, ratio, has no estimate: {}. Give a "
            "tau with failures on both sides, or fit the {} model "
            "itself.".format(
                tau,
                "after" if before else "before",
                last,
                (
                    "a tau beyond the data leaves the model as it is"
                    if tau >= last
                    else "the likelihood keeps rising as ratio goes to "
                    + ("0" if before else "infinity")
                ),
                self.base.name,
            )
        )

    def _ceiling_of(self, data: Any, params: Any) -> tuple | None:
        """As the base class's, at this ``tau`` (``_change_point_proof``)."""
        value = -float(self.create_negll_func(data)(params))
        tau = self._tau()
        if rises_first(self.base):
            # (its proof is made on request; here only a better curve is
            # looked for)
            better = likelier_change(self.base, data, value, tau)
            return None if better is None else (None, better)
        found = prove_change(
            self.base, data, value, tau=tau, fit=(tau, params)
        )
        if found is None or found[1] is None:
            return found
        return None, found[1][1]

    def _at_the_higher_peak(self, data: Any, fit: Any, init: Any) -> Any:
        """The maximum likelihood fit ``fit(data, "MLE", init)``, or where
        the best of a grid of curves (``_change_point_region.best_on_grid``)
        is more likely, the fit from there.

        The likelihood can have two peaks (a slow curve that speeds up at
        ``tau``, and a fast one that slows down), and the search starts from
        no change: on 5 counts from CoxLewis it stopped 0.50 below the
        other in log-likelihood, and on others where the likelihood is
        0."""
        from ._change_point_region import best_on_grid

        with collecting_warnings() as said:
            model = fit(data, "MLE", init)
        with onp.errstate(all="ignore"):
            least = _log_likelihood(model) + _HIGHER
            found = best_on_grid(self, data)
            if found is not None and not found[0] <= least:
                with collecting_warnings() as again:
                    other = fit(data, "MLE", found[1])
                if not _log_likelihood(other) <= least:
                    model, said = other, again
            for start in _towards_the_limit(model):
                with collecting_warnings() as again:
                    try:
                        other = fit(data, "MLE", start)
                    except ValueError:
                        continue
                # (one that the check cannot tell for a maximum, so far out,
                # is no better to have)
                if other.maximum in PASSED_CHECKS and (
                    _log_likelihood(other) > _log_likelihood(model) + _NEARER
                ):
                    model, said = other, again
                    break
        for w in said:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        return model

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        how: str = "MLE",
        init: Any = None,
        frailty: str | None = None,
        cluster: Any = None,
        nested: bool = False,
    ) -> Any:
        if frailty is not None or cluster is not None or nested:
            raise ValueError(
                "A change-point fit takes no frailty: fit the model "
                "itself with frailty=, or the change point without it."
            )
        if self.tau is not None:
            if how != "MLE":
                model = super()._fit_from_recurrent_data(data, how, init)
            else:
                model = _checked_against_limit(
                    self,
                    data,
                    lambda: self._at_the_higher_peak(
                        data,
                        super(ChangePoint, self)._fit_from_recurrent_data,
                        init,
                    ),
                )
            model.change_point = {"tau": self.tau}
            return model
        if how != "MLE":
            raise ValueError(
                "tau is estimated by maximum likelihood: how='MSE' needs "
                "ChangePoint(model, tau=...)."
            )
        return _estimate_tau(self.base, data, init)


def _towards_the_limit(model: Any) -> list:
    """Parameters nearer the limit of a fit with an ``InflectionS`` that is
    still more likely with a larger ``psi`` (its ``a`` with it: a rise that
    does not end); none for another. The search can stop on that slope, at
    a ``psi`` of 3,000 on one processor and of 1e11 on another, and the
    likelihood-ratio search finds nothing from the first."""
    params = onp.array(model.params, dtype=float)
    if known_class(model.dist.base).rstrip("_") != "InflectionS" or not (
        params[2] > _LARGE_PSI
    ):
        return []
    least = _log_likelihood(model) + _NEARER
    starts = [params * [k, 1.0, k, 1.0] for k in (1e3, 1e7)]
    return [s for s in starts if -float(model._neg_ll(s)) > least]


def _log_likelihood(model: Any) -> float:
    return -float(model._neg_ll(onp.asarray(model.params, dtype=float)))


def _base_units(base: Any, times: Any) -> onp.ndarray:
    """The unit of each of the base model's parameters in the search
    (``NHPPFitter._search_units``), for data at ``times`` on its clock."""
    if not hasattr(base, "_search_units"):  # (HPP, a closed form)
        return onp.ones(len(base.parameter_names))
    return onp.asarray(base._search_units(SimpleNamespace(x=times)))


def _base_start(base: Any, data: Any, x_unique: Any, mcf_hat: Any) -> Any:
    """Where the base model's own search starts (its fit, for HPP,
    which has no search)."""
    if hasattr(base, "_default_start"):
        return base._default_start(data, x_unique, mcf_hat)
    return onp.asarray(_plain_fit(base, data).params, dtype=float)


def _plain_fit(base: Any, data: Any) -> Any:
    with ignoring_warnings():
        return base._fit_from_recurrent_data(data)


def _estimate_tau(base: Any, data: Any, init: Any) -> Any:
    failures(data)
    try:
        plain = _plain_fit(base, data)
        start, no_change = plain.params, _log_likelihood(plain)
    except ValueError:
        # The model has no fit without a change (a detection rate that
        # rose can leave no growth overall): start as its fit does.
        x_unique, r, d = data.to_xrd()
        start = _base_start(base, data, x_unique, onp.cumsum(d / r))
        no_change = None
    if init is not None and onp.size(init) != len(base.parameter_names) + 1:
        raise ValueError(
            "init must have {} values ({}, ratio); got {}.".format(
                len(base.parameter_names) + 1,
                ", ".join(base.parameter_names),
                onp.size(init),
            )
        )
    search = ChangeTimes(base, data, start, init)
    tau, params, _, taus, values = search.best()
    # the fit at the chosen time, with a fit's checks and warnings
    chosen = ChangePoint(base, tau=tau)
    model = _checked_against_limit(
        chosen,
        data,
        lambda: chosen._fitted(data, "MLE", params, searched=True),
        search.stretches,
    )
    if not search._closed:
        # (its gap is that at this time alone: of all times it is
        # maximum_check() that gives one)
        model.maximum_gap = None
        if model.maximum == "verified":
            model.maximum = reached(True)
    if model.maximum in PASSED_CHECKS and model.maximum_gap is None:
        # (at this tau; that no other time has a higher peak is not proven,
        # and for some models it is known that there is no highest)
        model._no_highest_point = search.no_highest_point
        model.maximum = (
            "local maximum" if search.no_highest_point else reached(True)
        )
    model.change_point = {
        "tau": tau,
        "candidates": taus,
        "log_likelihood": values,
        "estimated": True,
        "no_change_log_likelihood": no_change,
    }
    return model


def _checked_against_limit(
    fitter: Any, data: Any, fit: Any, ends: Any = None
) -> Any:
    """``fit()``'s model, refused where it does not beat the model's
    limit (:meth:`ChangePoint._check_beats_limit`). The fit's warnings
    are held until the check passes: where it refuses, the search ran to
    the edge of the parameters, which the refusal says, and a warning
    that it found no verified maximum there (given or not, by where the
    search stopped) would only repeat it."""
    with collecting_warnings() as caught:
        model = fit()
    fitter._check_beats_limit(data, model, ends)
    for w in caught:
        if model.maximum == "no finite maximum" and (
            "did not reach a verified maximum" in str(w.message)
        ):
            continue  # (what the check has said of it is more)
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return model


def _estimated(model: Any, what: str) -> dict:
    info = getattr(model, "change_point", None)
    if not info or not info.get("estimated") or event_data(model) is None:
        raise ValueError(
            "{} is for a model fitted with its change point estimated: "
            "ChangePoint(model).fit(x) with no tau. This model's tau was "
            "given (or it was not fitted to data).".format(what)
        )
    return info


def _jump_cut_off(alpha_ci: float) -> float:
    """How far twice the log-likelihood can be below its highest at the true
    time of a change, ``alpha_ci`` of the time at most, in large samples:
    ``-2 log(1 - sqrt(1 - alpha))``.

    Near the change the likelihood ratio of another time to the true one is
    a walk with a jump at each failure, on either side. It is a martingale
    where the failures are the true rate's, so its logarithm gets above ``m``
    with a chance of ``exp(-m)`` at most (Ville's inequality), whatever the
    two rates, and of just that on the side where it rises between the
    failures. So the highest of the two sides is below ``m`` with a chance of
    ``(1 - exp(-m))**2`` at least; and that is the chance in the limit of a
    small change (Yao 1987, Hansen 2000)."""
    return float(-2.0 * onp.log(-onp.expm1(0.5 * onp.log1p(-alpha_ci))))


def change_point_cb(model: Any, alpha_ci: float = 0.05) -> onp.ndarray:
    """
    Likelihood-ratio bounds on an estimated change point: the earliest
    and the latest time at which the log-likelihood is within half the
    cut-off :math:`-2 \\log(1 - \\sqrt{1 - \\alpha})` of its highest: 7.35 at
    95% and 5.94 at 90%. (The usual quantile of chi-squared, 3.84 at 95%,
    is for a likelihood that is smooth in the parameter. This one jumps at
    each failure, and an interval by it held the true time in 84%.)

    A bound is at a failure, or where the likelihood crosses the level
    between two. The times within the cut-off need not be one stretch: a
    second, weaker candidate for the change widens the bounds to take it
    in. ``model.change_point`` has the ``candidates`` and their
    ``log_likelihood`` to look at. For ``CrowAMSAA``, ``Duane`` and
    ``MusaOkumoto`` a bound can, now and then, leave out times inside the
    stretch next to it where the likelihood is as high.

    With many failures the interval holds the true time at least as often
    as its level says, whatever the size of the change and the base model.
    (Where the data barely show the change that argument does not hold; the
    interval is then very wide, and still held the true time.) In
    samples it was measured on 1,000 simulated histories of each design:

    - a constant rate that changes once, by a factor of 1.5 to 3, with
      about 40 failures or 300: in 96% to 98% at 95%, and 93% to 95% at 90%;
    - with few failures on one side (rates of 0.1 and 1.5 a day for 100
      days): in 78% at 95%. A change with fewer than 3 failures on one side
      is never in the interval, as the fit does not look for one, and a
      fifth of these were. Where the estimate or a bound leaves only 3 or 4
      failures on a side, the change can be nearer that end: watch for
      longer, or give ``tau`` from a record of what was changed;
    - a base model with a trend of its own needs more failures (measured on
      about 450 histories): with about 57 from ``GoelOkumoto``, 92% at 95%;
      with about 40 from ``CrowAMSAA``, 84% at 95%, and 88% at 99%.

    Parameters
    ----------
    model : ParametricRecurrenceModel
        A fit of ``ChangePoint(base).fit(x)`` (``tau`` estimated).
    alpha_ci : float, optional
        The total tail probability. Default 0.05.

    Returns
    -------
    numpy.ndarray
        ``[earliest, latest]``.

    Examples
    --------
    >>> from surpyval.recurrent import (
    ...     ChangePoint, GoelOkumoto, change_point_cb)
    >>> truth = ChangePoint(GoelOkumoto, tau=30.0).from_params(
    ...     [80, 0.01, 4.0])
    >>> d = truth.time_terminated_simulation_data(100.0, random_state=1)
    >>> model = ChangePoint(GoelOkumoto).fit(d.x, c=d.c)
    >>> change_point_cb(model).round(1).tolist()
    [26.3, 30.7]
    """
    check_alpha_ci(alpha_ci)
    info = _estimated(model, "change_point_cb")
    warn_past_tested(alpha_ci, "lr", instead=ask_for_99_percent)
    level = _log_likelihood(model) - 0.5 * _jump_cut_off(alpha_ci)
    search = ChangeTimes(
        model.dist.base, event_data(model), model.params[:-1], model.params
    )
    # the two ends of each stretch between failures, and the estimate
    values = search.exact_near(
        level, info["candidates"], info["log_likelihood"]
    )
    times = onp.append(info["candidates"], info["tau"])
    inside = onp.append(values >= level, True)
    bounds = []
    for end in (onp.min, onp.max):
        found = float(end(times[inside]))
        # Where the likelihood is still above the level at one time of a
        # stretch and below it at the stretch's far end, it crosses between
        # them.
        for stretch in search.stretches:
            far = float(end(stretch))
            if stretch[0] <= found <= stretch[1] and far != found:
                if search.at(onp.array([far]))[0][0] < level:
                    found = search.crossing(far, found, level)
        bounds.append(found)
    return onp.array(bounds)


def change_point_test(
    model: Any, n_boot: int = 999, random_state: Any = None
) -> dict:
    """
    A test of "no change" against a change at an unknown time.

    The statistic is twice the gain in log-likelihood of the
    change-point fit over the model without one. With the time of the
    change estimated it does not follow a chi-squared distribution (the
    time is not defined when there is no change), so its p-value is by
    parametric bootstrap: data are simulated from the fit *without* a
    change over the same observation, both models are fitted again as
    they were to the data (the change point estimated afresh), and the
    p-value is the share of simulated statistics at least as large as
    the one observed, counting the observed one.

    Where the model has no fit without a change (a growth model on
    failures that, taken together, show no growth), there is nothing to
    test against, and the call is refused saying so.

    Parameters
    ----------
    model : ParametricRecurrenceModel
        A fit of ``ChangePoint(base).fit(x)`` (``tau`` estimated).
    n_boot : int, optional
        The simulated data sets. Default 999, so the p-value is a
        multiple of 0.001. Each takes as long as the fit did.
    random_state : int or numpy.random.Generator, optional
        The seed, for a reproducible p-value.

    Returns
    -------
    dict
        ``"statistic"``, ``"p_value"``, ``"n_boot"`` (the simulated data
        sets used), ``"skipped"`` (those on which a fit was refused, left
        out), ``"tau"`` and ``"ratio"``.

    Examples
    --------
    The NTDS failures (Jelinski and Moranda 1972): a constant rate, or
    one that changed?

    >>> import numpy as np
    >>> from surpyval.recurrent import HPP, ChangePoint, change_point_test
    >>> days = np.cumsum([9, 12, 11, 4, 7, 2, 5, 8, 5, 7, 1, 6, 1,
    ...                   9, 4, 1, 3, 3, 6, 1, 11, 33, 7, 91, 2, 1])
    >>> model = ChangePoint(HPP).fit(days)
    >>> model.change_point["tau"]
    105.0
    >>> out = change_point_test(model, n_boot=19, random_state=1)
    >>> round(out["statistic"], 2), out["p_value"]
    (13.15, 0.05)
    """
    from surpyval.recurrent import diagnostics

    _estimated(model, "change_point_test")
    if not (isinstance(n_boot, (int, onp.integer)) and n_boot >= 19):
        raise ValueError(
            "n_boot is the number of simulated data sets, a whole number "
            f"of at least 19; got {n_boot!r}"
        )
    base, data = model.dist.base, event_data(model)
    try:
        plain = _plain_fit(base, data)
    except ValueError as err:
        raise ValueError(
            "There is no fit without a change to test against: the {} "
            "model itself is refused on these data ({}) So the data are "
            "not this model's with no change; whether the change-point "
            "model describes them is for aic() against other models (HPP, "
            "CrowAMSAA) and compare_predictions.".format(
                base.name, str(err).split(": ", 1)[0] + "."
            )
        ) from err
    statistic = 2.0 * (_log_likelihood(model) - _log_likelihood(plain))
    rng = as_generator(random_state)
    windows = diagnostics._per_item_windows(data)

    def mass(item: Any, entry: float, close: float) -> tuple:
        start = float(plain.cif(entry))
        return start, float(plain.cif(close)) - start

    larger, used, skipped = 0, 0, 0
    for _ in range(n_boot):
        sim = diagnostics._simulate_windows(
            rng, windows, mass, lambda item: plain.inv_cif
        )
        try:
            null = _plain_fit(base, sim)
            changed = ChangeTimes(base, sim, null.params).best()[2]
        except ValueError:
            skipped += 1
            continue
        used += 1
        larger += 2.0 * (changed - _log_likelihood(null)) >= statistic
    return {
        "statistic": float(statistic),
        "p_value": (1 + larger) / (1 + used),
        "n_boot": used,
        "skipped": skipped,
        "tau": float(model.change_point["tau"]),
        "ratio": float(model.params[-1]),
    }


def clock_from_spec(spec: dict) -> Any:
    """The clock fitter a saved model names (``to_spec``)."""
    from surpyval.recurrent.serialisation import intensity_dist_by_name

    base = intensity_dist_by_name(spec["base"])
    if spec["kind"] == "EffortClock":
        return EffortClock(base, _effort_from_spec(spec["effort"]))
    if spec["kind"] == "ChangePoint":
        return ChangePoint(base, tau=spec["tau"])
    raise ValueError(f"Unknown clock {spec['kind']!r} in a saved model")
