"""A Poisson process whose intensity has no given shape: the log of its
cumulative intensity is a restricted cubic spline in the log of time.

The spline is the one of Royston and Parmar's (2002) survival model, on the
same basis (:mod:`surpyval.utils.splines`) and with the same rules for its
knots (``RoystonParmar``). With no interior knots it is a straight line,
and the process the power law of ``CrowAMSAA``.

The fit
-------
Write ``s`` for the spline, linear in its coefficients, and ``u`` for the
log of time. A failure at ``t`` adds ``s(u) + log s'(u) - u`` to the
log-likelihood, and a system watched to ``T`` takes away ``exp(s(log T))``.
Both are concave in the coefficients, and so is what a count over an
interval adds, the log of ``exp(A) - exp(B)`` for ``A`` and ``B`` linear in
them. A system watched from a later start gives back ``exp(s)`` at that
start, which is convex. So where every system is watched from time 0 the
log-likelihood is concave, a peak of it is its maximum, and the fit is
proven to be that (:mod:`surpyval.utils.maximum_proof`); with late entry it
is not known to be. Covariates add a linear term to ``s``, and change nothing;
nor does a frailty at a given variance (:mod:`surpyval.utils.frailty_proof`).

The likelihood reads the slope ``s'`` at the failures alone. Between them
the best spline can fall, where the intensity would be negative: such a fit
is refused, as the coefficients are of no process. The set of splines that
rise everywhere is convex, so where the best of all splines falls somewhere,
the best that rises is one that stops rising at a point, on the edge of the
set, where no bound of this package holds.

Where no system is watched from time 0 there can be no best spline. Take
``s = log(M) + q / M`` for a spline ``q`` that rises: as ``M`` grows the
expected events of a stretch, ``exp(s(b)) - exp(s(a))``, tend to ``q(b) -
q(a)``, and the intensity to ``q'(u) / t``. So the likelihood tends to that
of a process whose cumulative intensity is ``q`` itself, not its exponential
(for a power law, the rate ``c / t``). That likelihood is concave in ``q``
and has its own best. A system watched from 0 would have ``M`` events before
the first failure, which stops it. With late entry the likelihood can have
more than one peak, so the search starts from several places, and where nothing
it finds is likelier than the limit the fit warns that it has found no
maximum: that is no proof that there is none. With no interior knots and exact
times there is one (``_no_best_fit``, as for ``CrowAMSAA``), and the data are
refused.

The other way to run off needs knots that were given. Where they are not at
the first and the last failure the spline can fall without bound before the
failures begin, also with every system watched from time 0. The fit is then
not verified, and its warning names it.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as onp
import numpy.typing as npt
from autograd import hessian, value_and_grad
from autograd.tracer import getval
from scipy.special import gammaincc, gammaln

import surpyval.utils.boxed_numpy as np
from surpyval.recurrent.parametric._no_best_fit import (
    LIMIT_MARGIN,
    power_law_edge,
    run_offs_are_kept,
)
from surpyval.recurrent.parametric.counting_process import Boxable
from surpyval.recurrent.parametric.next_failure_answers import (
    upper_gamma_fraction,
)
from surpyval.recurrent.parametric.nhpp_fitter import (
    NHPPFitter,
    nhpp_log_likelihood,
)
from surpyval.univariate.parametric.royston_parmar import (
    FallingCurveError,
    check_knots,
    place_knots,
)
from surpyval.utils.event_history_data import refuses_unmodelled_data
from surpyval.utils.maximum_proof import prove
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    quiet_maximum_warnings,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.splines import natural_cubic_basis, natural_cubic_bends
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    import pandas as pd

    from surpyval.utils.event_history_data import EventHistoryData

#: A spline whose slope is somewhere below this share of its mean slope
#: over the knots, where a search inside the splines that rise stopped
#: without a peak, has stopped at their edge.
_AT_THE_EDGE = 1e-2

#: A spline that rises by less than this from the first knot to the last is
#: on its way to the limit of the module's notes.
_LEVEL = 1e-2

_FEWER = (
    "Fit with fewer knots: SplineNHPP(knots={}), say. With knots=0 it is "
    "the power law of CrowAMSAA"
)


#: The Gauss-Legendre rule of ``_up_to``, on [0, 1]; the
#: expected failures ahead at which it cuts its range; and the longest
#: piece, on the log of the time
_NODES, _WEIGHTS = onp.polynomial.legendre.leggauss(20)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS
_CUTS = onp.array([0.25, 1.0, 3.0, 7.0, 12.0, 20.0, 30.0, 45.0])
_PIECE = 1.0

#: The shapes of the power laws, and how far from the limit the splines, that
#: a search with late entry also starts from (``_other_starts``).
_SHAPES = (3.0, 10.0, 30.0)
_LEVELS = (0.3, 1.0, 3.0, 10.0)


def _warn_run_off(what: str) -> None:
    """Warn that the search of the fit ``what`` found nothing likelier than
    the limit of the module's notes."""
    warn_no_maximum(
        f"the search of the {what} found no spline likelier than a limit "
        "that no spline reaches, where it flattens and its level grows "
        "without bound (gamma_1 to 0, gamma_0 to infinity): no system was "
        "watched from time 0, so nothing in the data holds the level. That "
        "is what the search found and no proof: the likelihood can have a "
        "peak elsewhere",
        "The reported coefficients are only where the search stopped, and "
        "their standard errors and bounds mean nothing (the expected events "
        "of a stretch watched are near those of the limit)",
        "give a system's record from time 0 if there is one, fit fewer "
        "knots, or fit CoxLewis or GoelOkumoto, whose rates can start high "
        "and fall; where you know a likelier curve, start the search there "
        "with init=",
    )


def event_times(data: Any) -> npt.NDArray:
    """The times of the events of ``data`` (an ``EventHistoryData``), from
    which knots are placed: an event counted over an interval at the middle
    of it."""
    x, c = onp.asarray(data.x, dtype=float), onp.asarray(data.c)
    n = onp.asarray(data.n).astype(int)
    if x.ndim == 1:
        x = onp.column_stack([x, x])
    entry = onp.maximum(onp.asarray(data.tl, dtype=float), 0.0)
    low = onp.where(c == -1, entry, x[:, 0])
    middle = onp.where(c == 0, x[:, 1], 0.5 * (low + x[:, 1]))
    seen = (c != 1) & (n > 0)
    return onp.repeat(middle[seen], n[seen])


def event_times_of_rows(rows: dict) -> npt.NDArray:
    """:func:`event_times` of the start-stop rows of a ``fit_tvc``."""
    c, n = onp.asarray(rows["c"]), onp.asarray(rows["n"]).astype(int)
    low = onp.asarray(rows["xl"], dtype=float)
    high = onp.asarray(rows["xr"], dtype=float)
    seen = (c != 1) & (n > 0)
    middle = onp.where(c == 0, high, 0.5 * (low + high))
    return onp.repeat(middle[seen], n[seen])


def refuse_spline(dist: Any, model: str) -> None:
    """Refuse a ``SplineNHPP`` as the intensity of ``model``, which takes
    the others."""
    if isinstance(dist, SplineNHPP):
        raise ValueError(
            f"{model} does not take SplineNHPP: it is not built for an "
            "intensity whose knots the data place. Use CrowAMSAA, Duane or "
            "CoxLewis; or fit SplineNHPP itself, or as the baseline of "
            "ProportionalIntensityNHPP."
        )


@refuses_fit_bayes(
    "SplineNHPP",
    NO_TARGET,
    "Use CrowAMSAA.fit_bayes, whose intensity is a power of time, or fit "
    "and its bounds.",
)
class SplineNHPP(NHPPFitter):
    """
    A non-homogeneous Poisson process whose intensity follows the data: the
    log of the cumulative intensity is a restricted cubic spline in the log
    of time,

    .. math::
        \\log \\Lambda(t) = s(\\log t; \\gamma)
        = \\gamma_0 + \\gamma_1 u + \\sum_j \\gamma_{j+1} v_j(u),
        \\qquad u = \\log t,

    with intensity :math:`\\lambda(t) = \\Lambda(t)\\, s'(u) / t`. A power law
    (``CrowAMSAA``) can only rise or only fall; this can fall and rise again,
    as the failure rate of a system with early faults that wears out does.
    With no interior knots it is the power law itself, with ``beta =
    gamma_1`` and ``alpha = exp(-gamma_0 / gamma_1)``.

    ``SplineNHPP(knots=2)`` makes a fitter, with the ``fit`` of the other
    intensity models (late entry, counts between inspections, ``frailty=``),
    and is a ``baseline=`` of ``ProportionalIntensityNHPP``. The fitted
    model's ``dist`` is a ``SplineNHPP`` with the knots of the fit.

    Parameters
    ----------
    knots : int or array_like, optional
        How many knots lie between the first and the last failure (2), at
        equally spaced quantiles of the logs of the failure times; or the
        knots themselves, in **log time**, the two boundary knots included
        (as ``RoystonParmar.fit`` takes them). Beyond the boundary knots the
        spline is a straight line.

    Notes
    -----
    *How many knots.* Each lets the intensity bend once more. The number is
    not chosen by the fit: bounds take the model as given, and after a
    choice made from the same data they would be too narrow, with nothing to
    say so. :meth:`compare` fits a few numbers of knots and lists their AIC.
    Too few miss a sharp bend, and no bound tells: on data drawn from the
    bathtub :math:`3 (t/50)^{1/2} + 5 (t/50)^4` (400 systems to time 50, 150
    data sets) the mean fitted intensity was off the true one by up to 41%
    with 2 knots, 18% with 3 and 7% with 5, at the times 2, 5, 10, 20, 30, 40
    and 48.

    *Beyond the last failure* the spline is a straight line in log time, so
    a forecast is that of a power law whose shape is the slope at the last
    knot, which the last few failures decide. It is a guess about the
    future that the data say little about; the bounds take it as given, and
    ``surpyval.forecast`` and ``expected_events`` warn where they go there.

    *A spline that falls.* The cumulative intensity cannot fall. The
    likelihood holds the slope above 0 at the failures only, and with many
    knots for few failures, or a long gap between them, the best spline can
    fall in between. The fit then refuses, and says to use fewer knots.

    *The maximum.* With every system watched from time 0 the log-likelihood
    is concave, and with the knots among the failures, where ``fit`` places
    them, the fit is proven to be its maximum (``maximum`` is
    ``"verified"``). Knots given well before the first failure can leave it
    no maximum, and the fit is then not called verified. So it is with
    covariates that stay as they are, and with a gamma, lognormal or inverse
    Gaussian frailty of one level. With late entry, or covariates that change,
    it is ``"not proven"``: with late entry there can be
    more than one peak, and the search starts from several places. Where
    no system at all was watched from time 0 the likelihood can also rise
    without end as the spline flattens; where the search found nothing
    likelier than that the fit warns, and ``maximum`` is ``"no finite
    maximum"``. (With ``knots=0`` and exact times it is proven that there is
    none, and the data are refused, as ``CrowAMSAA`` refuses them.)

    *Bounds* of every kind are given the knots: they hold for a curve with
    knots where the fit has them, and leave out that other data would place
    them elsewhere. The bootstraps too refit on the knots of the fit. A
    resample whose best spline falls has no refit and is left out, so on
    small data the bootstrap's bounds are of a selection of the resamples
    (10 of 50 were left out on the data below); the warning counts them, and
    ``method="lr"`` needs none.

    References
    ----------
    Royston, P. and Parmar, M. K. B. (2002), "Flexible parametric
    proportional-hazards and proportional-odds models for censored survival
    data, with application to prognostic modelling and estimation of
    treatment effects", Statistics in Medicine 21(15), 2175-2197.

    Examples
    --------
    Six machines watched for 1,000 hours, with failures early and late:

    >>> from surpyval.recurrent import CrowAMSAA, SplineNHPP
    >>> x = [5, 21, 402, 811, 958, 1000, 12, 95, 733, 902, 1000,
    ...      2, 48, 640, 871, 989, 1000, 31, 150, 780, 940, 1000,
    ...      9, 60, 550, 850, 1000, 17, 270, 700, 925, 975, 1000]
    >>> i = [1] * 6 + [2] * 5 + [3] * 6 + [4] * 5 + [5] * 5 + [6] * 6
    >>> c = [int(t == 1000) for t in x]
    >>> model = SplineNHPP(knots=2).fit(x, i, c)
    >>> model.iif([10, 200, 900]).round(4)
    array([0.0365, 0.0011, 0.0054])
    >>> model.maximum
    'verified'
    >>> bool(model.aic() < CrowAMSAA.fit(x, i, c).aic())
    True
    """

    can_rise_again = True
    _shape_parameter = "gamma_1"
    _sooner = "gamma_1 falls to 0"

    def __init__(self, knots: "int | npt.ArrayLike" = 2) -> None:
        self.name = "Spline NHPP"
        self.has_scale = True
        self.support = (0.0, onp.inf)
        #: The knots in log time, boundary knots included; ``None`` until
        #: the data place them.
        self.knots: "npt.NDArray | None" = None
        whole = isinstance(knots, (int, onp.integer))
        if whole and not isinstance(knots, bool):
            count = int(knots)  # type: ignore[arg-type]
            if count < 0:
                raise ValueError(
                    "knots is how many knots lie between the first and the "
                    f"last failure, 0 or more; got {count}."
                )
            self.n_knots = count
        elif onp.ndim(knots) == 0:
            raise ValueError(
                "knots is a whole number of knots between the first and the "
                "last failure, or the knots in log time, boundary knots "
                f"included; got {knots!r}."
            )
        else:
            self._place(check_knots(knots))
            self.n_knots = len(knots) - 2  # type: ignore[arg-type]
        self.parameter_names = [f"gamma_{j}" for j in range(self.n_knots + 2)]
        self.bounds = (
            (None, None),
            (0, None),
            *[(None, None)] * self.n_knots,
        )

    def _repr_name(self) -> str:
        return f"SplineNHPP({self.n_knots} interior knots)"

    # -- the knots ---------------------------------------------------------

    def _place(self, knots: npt.NDArray) -> None:
        self.knots = knots
        #: ``_lowest_slope``'s last answer, and the coefficients it was of
        self._slope_kept: "tuple | None" = None
        self._last = float(knots[-1])
        # The basis and its slope at the last knot: a line from there on
        self._end = natural_cubic_basis(knots[-1:], knots)[0]
        self._end_slope = natural_cubic_basis(knots[-1:], knots, deriv=1)[0]
        # The slope of the spline is a quadratic between two knots, so it is
        # known from its values at both and halfway
        a, b = knots[:-1], knots[1:]
        self._slopes = [
            natural_cubic_basis(at, knots, deriv=1)
            for at in (a, 0.5 * (a + b), b)
        ]

    def _placed(self) -> npt.NDArray:
        if self.knots is None:
            raise ValueError(
                f"SplineNHPP(knots={self.n_knots}) has no knots until fit "
                "places them at the data's failure times. Use the fitted "
                "model, or give the knots in log time, boundary knots "
                "included: SplineNHPP(knots=np.log([10, 100, 1000]))."
            )
        return self.knots

    def _for_events(self, times: npt.NDArray) -> "SplineNHPP":
        """This fitter with its knots placed at the event times ``times``;
        itself where they were given."""
        if self.knots is not None:
            return self
        times = onp.asarray(times, dtype=float)
        times = times[times > 0]
        distinct = onp.unique(times).size
        needed = self.n_knots + 2
        advice = (
            _FEWER.format(max(self.n_knots - 1, 0))
            + ", which does not need them"
            if self.n_knots
            else "Use CrowAMSAA, or HPP for a constant rate"
        )
        if distinct < needed:
            raise ValueError(
                f"SplineNHPP(knots={self.n_knots}) needs at least {needed} "
                f"distinct failure times, to place {needed} knots; the data "
                f"have {distinct}. {advice}."
            )
        knots = place_knots(times, self.n_knots)
        if onp.unique(knots).size < needed:
            raise ValueError(
                f"The {needed} knots of SplineNHPP(knots={self.n_knots}) fall "
                "on one another, as many failures share a time (the knots "
                f"are at {onp.exp(knots).round(4).tolist()}). {advice}, or "
                "give the knots yourself, in log time."
            )
        return SplineNHPP(knots)

    @property
    def _printed_note(self) -> str:  # type: ignore[override]
        if self.knots is None:
            return ""
        at = ", ".join(f"{t:.4g}" for t in onp.exp(self.knots))
        return f"\nKnots (in time)     : {at}"

    def _warn_beyond(self, latest: npt.ArrayLike) -> None:
        end = float(onp.exp(self._placed()[-1]))
        beyond = float(onp.max(onp.r_[onp.ravel(latest), -onp.inf]))
        if not beyond > end * (1 + 1e-12):
            return
        warnings.warn(
            f"This forecast goes to age {beyond:.6g}, past the last knot of "
            f"the spline, {end:.6g} (the last failure, unless the knots were "
            "given). From there on the model is a power law whose shape is "
            "the spline's slope at that knot, which the last few failures "
            "decide: the data say little about whether the trend goes on so, "
            "and the interval does not allow for it. Compare it with "
            "CrowAMSAA's forecast, and forecast a short way ahead.",
            stacklevel=caller_stacklevel(),
        )

    # -- the functions of time ---------------------------------------------

    def _sum(self, u: npt.NDArray, params: Sequence, deriv: int) -> Any:
        """The spline of log time ``u``, or its slope, at ``params``: past
        the last knot by its line, whose cubes would lose all their digits
        there."""
        knots = self._placed()
        near = onp.minimum(u, self._last)
        bends = natural_cubic_bends(near, knots, deriv)
        out = params[1] * (near if deriv == 0 else onp.ones_like(near))
        if deriv == 0:
            out = out + params[0]
        for weight, bend in zip(params[2:], bends):
            out = out + weight * bend
        if deriv or not onp.any(u > self._last):
            return out
        slope = sum(p * float(b) for p, b in zip(params, self._end_slope))
        beyond = u > self._last
        # (0 times an infinite time is not a number)
        far = onp.where(beyond, u - self._last, 0.0)
        return out + np.where(beyond, far * slope, 0.0)

    def _lowest_slope(self, params: Any) -> tuple[float, float]:
        """The lowest slope of the spline in log time, and the time where it
        is: exact, as the slope is a quadratic between two knots, and
        constant beyond them."""
        knots = self._placed()
        gamma = onp.array([float(getval(p)) for p in params])
        # (every cif asks, and a search of the mean to the next failure
        # asks it some dozens of times at one set of coefficients)
        key = gamma.tobytes()
        kept = self._slope_kept
        if kept is not None and kept[0] == key:
            return kept[1]
        q0, qm, q1 = (basis @ gamma for basis in self._slopes)
        a, b = 2.0 * (q0 + q1 - 2.0 * qm), 4.0 * qm - 3.0 * q0 - q1
        with onp.errstate(all="ignore"):
            t = onp.where(a > 0, -b / (2.0 * a), 0.0)
            t = onp.where((t > 0) & (t < 1), t, 0.0)
        values = onp.concatenate([q0 + t * (b + a * t), q1[-1:]])
        if not onp.all(onp.isfinite(values)):
            found = -onp.inf, float(onp.exp(knots[0]))
        else:
            k = int(onp.argmin(values))
            at = onp.r_[knots[:-1] + t * onp.diff(knots), knots[-1]][k]
            found = float(values[k]), float(onp.exp(at))
        self._slope_kept = key, found
        return found

    def _rises(self, params: Any) -> bool:
        return self._lowest_slope(params)[0] > 0

    def cif(self, x: Boxable, *params: Boxable) -> Boxable:
        if not self._rises(params):
            return onp.full(onp.shape(x), onp.nan)
        return self._cif(x, *params)

    def _cif(self, x: Any, *params: Any) -> Any:
        """``cif``, of coefficients that may be of no process."""
        x = onp.asarray(x, dtype=float)
        started = x > 0
        u = onp.log(onp.where(started, x, 1.0))
        none = onp.where(onp.isnan(x), onp.nan, 0.0)
        return np.where(started, np.exp(self._sum(u, params, 0)), none)

    def iif(self, x: Boxable, *params: Boxable) -> Boxable:
        if not self._rises(params):
            return onp.full(onp.shape(x), onp.nan)
        x = onp.asarray(x, dtype=float)
        with onp.errstate(all="ignore"):
            u = onp.log(x)
            started = x > 0
            at = onp.where(started, u, 0.0)
            here = np.exp(self._sum(at, params, 0) - at)
            here = here * self._sum(at, params, 1)
            # At time 0, the limit: that of a power law of shape gamma_1
            first = np.exp(params[0]) * params[1]
            base = onp.where(started, 1.0, onp.where(x == 0, 0.0, onp.nan))
            zero = first * base ** (params[1] - 1)
        return np.where(started, here, zero)

    def log_iif(self, x: Boxable, *params: Boxable) -> Boxable:
        if not self._rises(params):
            return onp.full(onp.shape(x), onp.nan)
        return self._log_iif(x, *params)

    def _log_iif(self, x: Any, *params: Any) -> Any:
        with onp.errstate(divide="ignore"):
            u = onp.log(onp.asarray(x, dtype=float))
        return self._sum(u, params, 0) + np.log(self._sum(u, params, 1)) - u

    def inv_cif(self, N: Boxable, *params: Boxable) -> Boxable:
        knots = self._placed()
        N = onp.asarray(N, dtype=float)
        gamma = [float(getval(p)) for p in params]
        if not self._rises(gamma):
            return onp.full(N.shape, onp.nan)
        with onp.errstate(all="ignore"):
            target = onp.log(N)
        at = onp.asarray(self._sum(knots, gamma, 0))
        end = float(onp.dot(self._end_slope, gamma))
        with onp.errstate(all="ignore"):
            below = (target - gamma[0]) / gamma[1]
            above = knots[-1] + (target - at[-1]) / end
        out = onp.where(target <= at[0], below, above)
        inside = (target > at[0]) & (target < at[-1])
        if onp.any(inside):
            y = target[inside]
            k = onp.searchsorted(at, y, side="right") - 1
            low, high = knots[k], knots[k + 1]
            u = 0.5 * (low + high)
            # Newton's steps, kept inside a bracket that shrinks: the spline
            # rises, so its value says on which side the root is
            for _ in range(200):
                off = self._sum(u, gamma, 0) - y
                low = onp.where(off < 0, u, low)
                high = onp.where(off < 0, high, u)
                step = u - off / self._sum(u, gamma, 1)
                held = (step > low) & (step < high)
                new = onp.where(held, step, 0.5 * (low + high))
                done = onp.abs(new - u) <= 4e-16 * onp.maximum(1.0, onp.abs(u))
                u = new
                if onp.all(done):
                    break
            out[inside] = u
        with onp.errstate(over="ignore"):
            return onp.exp(out)

    def _mean_ahead(self, now: float, params: Any) -> "float | None":
        """The mean time to the next failure of a unit of age ``now``
        (``a``), the integral of :math:`\\exp(-[\\Lambda(a + x) -
        \\Lambda(a)])` over all ``x``; ``None`` at parameters of no
        process.

        Past the last knot the process is a power law, whose share is in
        closed form (:meth:`_log_tail`), however slowly it rises there: a
        likelihood-ratio region can hold slopes at which the mean is 1e20
        times the data's times, past any stretch a quadrature can be laid
        over. Up to the last knot the integral is by one Gauss-Legendre
        rule, evaluated at all its points in one call of the spline, on the
        log of the time, ``v``, where the spline is a cubic between knots
        and an integrand with a power-law start is smooth: :math:`t = a
        e^v`, or :math:`t = e^v` for a unit of age 0. The range is cut at
        the knots, where the cubic changes, and where the expected failures
        ahead pass each of :data:`_CUTS`, and no piece is longer than
        :data:`_PIECE`. Below :math:`e^{-40}` of the first cut the
        integrand is taken as constant: that stretch is 4e-18 of the
        integral at most."""
        if not self._rises(params):
            return None
        params = [float(p) for p in params]
        base = float(self._cif(now, *params))
        end = float(onp.exp(self._placed()[-1]))
        tail = self._log_tail(max(now, end), base, params)
        with onp.errstate(over="ignore"):
            beyond = float(onp.exp(tail))
        return beyond + (self._up_to(now, end - now, base, params))

    def _log_tail(self, start: float, base: float, params: list) -> float:
        """The log of the integral of :math:`\\exp(-[\\Lambda(t) - b])`
        over ``t`` from ``start``, at or past the last knot, to infinity
        (``b`` the count ``base``). There :math:`\\Lambda(t) = u (t /
        T)^\\beta` (``T`` the start, ``u`` its count, ``beta`` the
        spline's slope), so it is :math:`(T / \\beta) u^{-1/\\beta}
        e^b \\Gamma(1 / \\beta, u)`."""
        slope = float(onp.dot(self._end_slope, params))
        count = float(self._cif(start, *params))
        if not onp.isfinite(count):
            return -onp.inf
        shape = 1.0 / slope
        share = float(gammaincc(shape, count))
        if share > 1e-290:
            upper = gammaln(shape) + onp.log(share)
            return float(
                onp.log(start * shape) - shape * onp.log(count) + upper + base
            )
        # A count far past the shape, where the share underflows. u^(-1 /
        # beta) is left out, as it cancels: it passes the largest double
        # from a count of about 1,100 at a slope of 0.01
        fraction = upper_gamma_fraction(shape, count)
        return float(
            onp.log(start * shape) + onp.log(fraction) + (base - count)
        )

    def _up_to(
        self, now: float, end: float, base: float, params: list
    ) -> float:
        """The integral of the next failure's survival function over the
        time ahead up to ``end``, the last knot (:meth:`_mean_ahead`)."""
        if not end > 0:
            return 0.0
        with onp.errstate(all="ignore"):
            levels = self.inv_cif(base + _CUTS, *params) - now
            knots = onp.exp(self._placed()) - now
        cuts = onp.r_[levels, knots, end]
        cuts = onp.unique(cuts[(cuts > 0) & (cuts <= end)])
        shift = now if now > 0 else 1.0
        # (v of a time x ahead: log(1 + x / a), or log x at age 0)
        ends = onp.log1p(cuts / now) if now > 0 else onp.log(cuts)
        low = ends[0] - 40.0
        if now > 0:
            low = max(low, 0.0)
        edges = onp.r_[low, ends]
        widths = onp.diff(edges)
        parts = onp.maximum(onp.ceil(widths / _PIECE).astype(int), 1)
        step = onp.repeat(widths / parts, parts)
        first = onp.repeat(edges[:-1], parts)
        which = onp.arange(parts.sum()) - onp.repeat(
            onp.cumsum(parts) - parts, parts
        )
        v = (first + which * step)[:, None] + step[:, None] * _NODES
        if now > 0:
            x, dx = now * onp.expm1(v), now * onp.exp(v)
            below = now * onp.expm1(low)
        else:
            x = dx = shift * onp.exp(v)
            below = onp.exp(low)
        with onp.errstate(all="ignore"):
            values = onp.exp(-(self._cif(now + x, *params) - base)) * dx
            start = onp.exp(-(self._cif(now + below, *params) - base))
        return float(below * start + onp.sum(step * (values @ _WEIGHTS)))

    def _slope_rows(self, at: "npt.NDArray | None" = None) -> npt.NDArray:
        """The spline's slope at the logs of times ``at`` (by default 25
        between each pair of knots), as rows that multiply the coefficients:
        a spline that rises has all of them above 0 (each a linear
        condition, so the splines that rise are a convex set). Beyond the
        boundary knots the slope is that at them."""
        knots = self._placed()
        if at is None:
            at = onp.concatenate(
                [onp.linspace(a, b, 25) for a, b in zip(knots, knots[1:])]
            )
        return natural_cubic_basis(at, knots, deriv=1)

    # -- the fit -----------------------------------------------------------

    def _said_to_fall(self, params: Any) -> str:
        """Why the coefficients ``params`` are of no process."""
        lowest, where = self._lowest_slope(params)
        return (
            f"the spline's slope in log time is {lowest:.3g} at time "
            f"{where:.4g} (it must be above 0 everywhere), so the cumulative "
            f"intensity would {'decrease' if lowest < 0 else 'stop rising'} "
            "there"
        )

    def _rise(self, params: Any) -> float:
        """How far the spline rises from the first knot to the last."""
        ends = self._placed()[[0, -1]]
        low, high = self._sum(ends, [float(p) for p in params], 0)
        return float(high - low)

    def _is_flat(self, params: Any) -> bool:
        return self._rise(params) < _LEVEL

    def _ran_to_its_limit(self, params: Any, passed: bool) -> bool:
        """Whether a search inside the splines that rise ended where the
        spline has flattened, on its way to the limit of the module's notes,
        and warn that it did. One that stopped at the edge of the splines
        that rise, without a peak, is refused."""
        lowest = self._lowest_slope(params)[0]
        knots = self._placed()
        rise = self._rise(params)
        if rise < _LEVEL:
            _warn_run_off("spline intensity with covariates or a frailty")
            return True
        mean = rise / float(knots[-1] - knots[0])
        if passed or lowest > _AT_THE_EDGE * mean:
            return False
        if run_offs_are_kept():
            raise FallingCurveError(
                "the best spline is at the edge of those that rise"
            )
        raise FallingCurveError(
            "The best spline for these data is on the edge of those that are "
            f"a cumulative intensity: {self._said_to_fall(params)}. "
            f"{_FEWER.format(max(self.n_knots - 1, 0))}."
        )

    def from_params(self, params: npt.ArrayLike, *args: Any, **kw: Any) -> Any:
        self._placed()
        values = onp.asarray(params, dtype=float)
        if values.shape != (len(self.parameter_names),):
            raise ValueError(
                f"params must have {len(self.parameter_names)} values, "
                f"{', '.join(self.parameter_names)}; got shape "
                f"{values.shape}."
            )
        if not onp.all(onp.isfinite(values)):
            raise ValueError(f"params must be finite; got {values.tolist()}.")
        if not self._rises(values):
            raise FallingCurveError(
                "These coefficients are not a cumulative intensity: "
                f"{self._said_to_fall(values)}. Leave this draw out (and "
                "count it); if many draws are left out, the spline has more "
                "knots than the data support: fit with fewer knots."
            )
        return super().from_params(values, *args, **kw)

    from_params.__doc__ = NHPPFitter.from_params.__doc__

    def _search_units(self, data: Any) -> npt.NDArray:
        knots = self._placed()
        bends = natural_cubic_bends(knots[-1:], knots)
        size = [1.0 / max(abs(float(b[0])), 1e-300) for b in bends]
        return onp.array([1.0, 1.0, *size])

    def _power_law(self, data: Any) -> npt.NDArray:
        """The power law through the events' number and mean log time, as
        coefficients: a spline that rises, for any data."""
        times = event_times(data)
        times = times[times > 0]
        entry, end = data.item_observation_windows()
        end = onp.minimum(onp.asarray(end, dtype=float), 1e300)
        last = float(end.max())
        spread = float(onp.mean(onp.log(last / times)))
        shape = min(max(1.0 / spread if spread > 0 else 1.0, 0.1), 10.0)
        entry = onp.maximum(onp.asarray(entry, dtype=float), 0.0)
        watched = onp.sum((end / last) ** shape - (entry / last) ** shape)
        level = onp.log(times.size / max(float(watched), 1e-300))
        first = level - shape * onp.log(last)
        return onp.r_[first, shape, onp.zeros(self.n_knots)]

    def _default_start(
        self, data: Any, x_unique: npt.NDArray, mcf_hat: npt.NDArray
    ) -> npt.NDArray:
        return self._power_law(data)

    def parameter_initialiser(self, x: npt.ArrayLike) -> npt.NDArray:
        return onp.r_[0.0, 1.0, onp.zeros(self.n_knots)]

    def create_negll_func(self, data: Any) -> Any:
        s = data.split_for_nhpp_likelihood()
        if onp.size(s["sel_to"]) or onp.size(s["gap_to"]):
            return super().create_negll_func(data)
        # The likelihood's own terms, from the basis at the data's times
        # worked out once
        exact = _Likelihood(self, s, onp.ones(len(self.parameter_names)))

        def negll_func(params: npt.ArrayLike) -> float:
            if not self._rises(params):
                return onp.nan
            return exact.value(np.array(params))

        return negll_func

    def _any_spline(self, data: Any) -> tuple[Any, Any]:
        """The negative log-likelihood of any spline that rises at the
        events, whatever it does between them, in units of the coefficients'
        own (:meth:`_search_units`): its value with its gradient, and its
        second derivative."""
        s = data.split_for_nhpp_likelihood()
        units = self._search_units(data)
        if not (onp.size(s["sel_to"]) or onp.size(s["gap_to"])):
            exact = _Likelihood(self, s, units)
            return exact.both, exact.curved

        def neg_ll(v: Any) -> Any:
            p = [v[j] * units[j] for j in range(units.size)]
            return -nhpp_log_likelihood(
                lambda x: self._cif(x, *p), lambda x: self._log_iif(x, *p), s
            )

        return value_and_grad(neg_ll), hessian(neg_ll)

    def _rows(self, times: Any, deriv: int = 0) -> npt.NDArray:
        """The basis at ``times`` above 0, or its slope: what the spline is
        a sum of, by the coefficients."""
        knots = self._placed()
        u = onp.log(onp.asarray(times, dtype=float))
        near = onp.minimum(u, knots[-1])
        out = natural_cubic_basis(near, knots, deriv)
        return out if deriv else out + (u - near)[:, None] * self._end_slope

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        how: str = "MLE",
        init: "npt.ArrayLike | None" = None,
        frailty: "str | None" = None,
        cluster: Any = None,
        nested: bool = False,
    ) -> Any:
        if how == "MSE":
            raise ValueError(
                "SplineNHPP is fitted by maximum likelihood: least squares on "
                "the mean cumulative function (how='MSE') would follow its "
                "steps. Leave out 'how'."
            )
        if self.knots is None:
            return self._for_events(
                event_times(data)
            )._fit_from_recurrent_data(
                data, how, init, frailty, cluster, nested
            )
        return super()._fit_from_recurrent_data(
            data, how, init, frailty, cluster, nested
        )

    _fit_from_recurrent_data.__doc__ = (
        NHPPFitter._fit_from_recurrent_data.__doc__
    )

    def _fitted(
        self,
        data: "EventHistoryData",
        how: str,
        init: "npt.ArrayLike | None",
        searched: bool = False,
    ) -> Any:
        from surpyval.utils.recurrent_utils import validate_nhpp_data

        validate_nhpp_data(data, self)
        self._check_determined(data)
        s = data.split_for_nhpp_likelihood()
        edge = power_law_edge(s) if self.n_knots == 0 else None
        if edge is not None and not run_offs_are_kept():
            # (a proof, for a power law)
            raise NoFiniteMaximumError(self._no_maximum(edge, s))
        (both, curved), units = self._any_spline(data), self._search_units(
            data
        )
        starts = [self._power_law(data)]
        if init is not None:
            given = onp.atleast_1d(onp.asarray(init, dtype=float))
            if given.shape != starts[0].shape:
                raise ValueError(
                    f"init must have {starts[0].size} values "
                    f"({', '.join(self.parameter_names)}); got {given.size}."
                )
            starts.append(given)
        starts += self._other_starts(data)
        best = units * _best(both, curved, [v / units for v in starts])
        if not self._rises(best):
            # (the rule and the error of the Royston-Parmar fits, whose
            # splines have the same slope)
            error = FallingCurveError(
                # (one text for all of a bootstrap's refits, which it counts)
                "the best spline falls somewhere, so it is no cumulative "
                "intensity"
                if run_offs_are_kept()
                else "The best spline for these data is not a cumulative "
                f"intensity: {self._said_to_fall(best)}. "
                f"{_FEWER.format(max(self.n_knots - 1, 0))}."
            )
            error.neg_ll = float(both(best / units)[0])
            raise error
        off = self._runs_off(data, -float(both(best / units)[0]))
        with quiet_maximum_warnings():
            model = super()._fitted(data, how, best, searched=True)
        if off:
            model.maximum = "no finite maximum"
            if not run_offs_are_kept():
                _warn_run_off("Spline NHPP fit")
            return model
        # (a bootstrap's refits are not proven)
        proven = (
            None if run_offs_are_kept() else self._prove(data, model.params)
        )
        if proven is not None:
            model.maximum, model.maximum_gap = "verified", proven
        elif (
            not run_offs_are_kept()
            and self._knots_outside(data)
            and self._is_concave(data)
        ):
            # (one peak at most, and the search is not proven to be at it)
            model.maximum = "unverified"
        if model.maximum == "unverified":
            self._warn_unverified(data)
        return model

    def _knots_outside(self, data: Any) -> bool:
        """Whether the knots are not the first failure to the last."""
        first, last = self._placed()[[0, -1]]
        seen = onp.log(event_times(data))
        return bool(first < seen.min() - 1e-9 or last < seen.max() - 1e-9)

    def _warn_unverified(self, data: Any) -> None:
        """Warn that the search did not reach a peak, naming the way it can
        have run off where the knots given are not among the failures."""
        if not self._knots_outside(data):
            warn_unverified("The Spline NHPP fit")
            return
        warn_unverified(
            "The Spline NHPP fit",
            "the knots given are not at the first and the last failure, and "
            "the spline can then fall without bound before the failures "
            "begin",
            "leave the knots to the fit (SplineNHPP(knots=2), say), or give "
            "knots from the first failure to the last",
        )

    def _other_starts(self, data: Any) -> list:
        """More coefficients to search from, where the likelihood is not
        known to have one peak (late entry, right truncation): steeper and
        flatter power laws, and splines on the way to the limit of the
        module's notes, which has the shape of a likely curve."""
        s = data.split_for_nhpp_likelihood()
        truncated = onp.size(s["sel_to"]) or onp.size(s["gap_to"])
        entry, end = (
            onp.asarray(side, dtype=float)
            for side in data.item_observation_windows()
        )
        if not (truncated or onp.any(entry > 0)):
            return []
        watched = onp.isfinite(end)
        entry, end = onp.maximum(entry[watched], 0.0), end[watched]
        events = event_times(data).size
        shapes = [onp.r_[0.0, k, onp.zeros(self.n_knots)] for k in _SHAPES]
        if not truncated and onp.all(entry > 0):
            limit = self._limit(s, data)
            if limit is not None:
                shapes += [onp.r_[0.0, limit[1] / size] for size in _LEVELS]
        out = []
        begun = entry > 0
        for shape in shapes:
            # its level: as many events expected as were seen
            top = self._rows(end) @ shape
            gone = onp.zeros(end.size)
            gone[begun] = self._rows(entry[begun]) @ shape
            high = float(onp.max(top, initial=0.0))
            with onp.errstate(all="ignore"):
                expected = onp.sum(
                    onp.exp(top - high)
                    - onp.where(begun, onp.exp(gone - high), 0.0)
                )
                shape[0] = onp.log(events / expected) - high
            if onp.isfinite(shape[0]):
                out.append(shape)
        return out

    def _other_peaks(self, data: Any) -> list:
        """The best two peaks of the likelihood away from its limit, without
        covariates or a frailty: where another model's search over this
        baseline starts again if it ran off. (Its own searches from every
        other start would each take thousands of steps toward the limit.)"""
        (both, curved), units = self._any_spline(data), self._search_units(
            data
        )
        found: dict = {}
        for start in self._other_starts(data):
            at = _newton(both, curved, start / units)
            with onp.errstate(all="ignore"):
                value = float(both(at)[0])
            if not onp.isfinite(value):
                continue
            here = at * units
            if self._rises(here) and not self._is_flat(here):
                found.setdefault(round(value, 6), here)
        if not found:
            # A peak can be there with the covariates or the frailty alone:
            # one steep power law, which is where most of them are near
            return self._other_starts(data)[1:2]
        return [found[value] for value in sorted(found)[:2]]

    def _limit(self, s: dict, data: Any) -> "tuple | None":
        """The highest log-likelihood that the data tend to as the spline
        flattens (the module's notes), with the coefficients of its spline
        but the constant; ``None`` where that spline falls, which is no
        limit of splines that rise."""
        limit = _Limit(self, s, self._search_units(data))
        start = limit.start()
        if start is None:
            return None
        best = _newton(limit.both, limit.curved, start)
        shape = best * limit.units
        if not min(float(onp.min(b[:, 1:] @ shape)) for b in self._slopes) > 0:
            return None
        return -limit.both(best)[0], shape

    def _runs_off(self, data: Any, reached: float) -> bool:
        """Whether the log-likelihood ``reached`` is no higher than the one
        the data tend to as the spline flattens (the module's notes)."""
        s = data.split_for_nhpp_likelihood()
        if onp.size(s["sel_to"]) or onp.size(s["gap_to"]):
            return False
        entry = onp.asarray(data.item_observation_windows()[0], dtype=float)
        if not onp.all(entry > 0):
            return False
        limit = self._limit(s, data)
        return limit is not None and reached <= limit[0] + LIMIT_MARGIN

    def _is_peak(self, data: Any, params: npt.NDArray) -> bool:
        both, curved = self._any_spline(data)
        at = params / self._search_units(data)
        with onp.errstate(all="ignore"):
            value, slope = both(at)
            H = onp.asarray(curved(at), dtype=float)
        if not (onp.isfinite(value) and onp.all(onp.isfinite(H))):
            return False
        try:
            w, V = onp.linalg.eigh(0.5 * (H + H.T))
        except onp.linalg.LinAlgError:
            return False
        if not w[0] > 1e-13 * w[-1]:
            return False
        # What a Newton step would still gain
        return float(onp.sum((V.T @ slope) ** 2 / w)) / 2 < 1e-9

    def _check_determined(self, data: Any) -> None:
        """Refuse data that cannot tell the coefficients: where some change
        of them leaves the intensity as it is at every event, and the
        cumulative intensity at both ends of every watch."""
        s = data.split_for_nhpp_likelihood()

        def rows(times: Any, deriv: int) -> npt.NDArray:
            times = onp.unique(onp.asarray(times, dtype=float))
            return self._rows(times[times > 0], deriv)

        keys = ["x_o", "x_o_prev", "x_right", "x_right_prev"]
        keys += ["x_left", "x_left_prev", "x_i_l", "x_i_r"]
        design = onp.vstack(
            [rows(s[key], 0) for key in keys] + [rows(s["x_o"], 1)]
        ) * self._search_units(data)
        rank = onp.linalg.matrix_rank(design, tol=1e-9 * len(design) ** 0.5)
        if rank < design.shape[1]:
            raise ValueError(
                f"The data do not tell the {design.shape[1]} coefficients of "
                "the spline apart: there are too few failure times for its "
                f"knots, at {onp.exp(self._placed()).round(4).tolist()}. "
                f"{_FEWER.format(max(self.n_knots - 1, 0))}."
            )

    @staticmethod
    def _is_concave(data: Any) -> bool:
        """Whether the likelihood is concave (the module's notes): every
        system watched from time 0, and nothing right truncated."""
        s = data.split_for_nhpp_likelihood()
        entry = onp.asarray(data.item_observation_windows()[0], dtype=float)
        truncated = onp.size(s["sel_to"]) or onp.size(s["gap_to"])
        return not (truncated or onp.any(entry > 0))

    def _prove(self, data: Any, params: npt.NDArray) -> "float | None":
        """The most the log-likelihood can be below its maximum at
        ``params``, where that is proven (the module's notes): with every
        system watched from time 0."""
        if not self._is_concave(data):
            return None
        (both, curved), units = self._any_spline(data), self._search_units(
            data
        )

        def fun(v: npt.NDArray) -> tuple:
            value, slope = both(v)
            return -float(value), -onp.asarray(slope, dtype=float)

        proof = prove(
            fun,
            lambda v: onp.asarray(curved(v), dtype=float),
            onp.asarray(params, dtype=float) / units,
            lambda v: self._rises(v * units),
        )
        return proof.short_by if proof.holds and not proof.moved else None

    # -- choosing the knots ------------------------------------------------

    @classmethod
    def compare(
        cls,
        *args: Any,
        knots: Sequence[int] = (0, 1, 2, 3, 4, 5),
        **kwargs: Any,
    ) -> "pd.DataFrame":
        """
        Fit a few numbers of knots to the same data and list how well each
        does. The rest of the arguments are those of :meth:`fit`.

        The model with the lowest AIC is the one to prefer by that measure.
        Its bounds do **not** allow for the choice: they take the number of
        knots as given, so after a choice from the same data they are
        somewhat too narrow.

        Parameters
        ----------
        *args, **kwargs
            The data and options, as for :meth:`fit`.
        knots : sequence of int, optional
            The numbers of interior knots to try (0 to 5). Keyword only.

        Returns
        -------
        pandas.DataFrame
            One row per number of knots: ``parameters``, ``log_likelihood``,
            ``aic`` and ``bic`` (NaN where the data refuse it), and ``note``,
            why they did.

        Examples
        --------
        >>> from surpyval.recurrent import SplineNHPP
        >>> x = [5, 21, 402, 811, 958, 1000, 12, 95, 733, 902, 1000,
        ...      2, 48, 640, 871, 989, 1000, 31, 150, 780, 940, 1000]
        >>> i = [1] * 6 + [2] * 5 + [3] * 6 + [4] * 5
        >>> c = [int(t == 1000) for t in x]
        >>> table = SplineNHPP.compare(x, i, c, knots=(0, 2))
        >>> table["parameters"].tolist()
        [2, 4]
        >>> int(table["aic"].idxmin())
        2
        """
        import pandas as pd

        rows = []
        for count in knots:
            row: dict = {"parameters": int(count) + 2, "note": ""}
            fitter = cls(int(count))
            try:
                model = fitter.fit(*args, **kwargs)
                row["log_likelihood"] = float(model.log_likelihood)
                row["aic"], row["bic"] = float(model.aic()), float(model.bic())
            except ValueError as error:
                row["note"] = str(error)
            rows.append(row)
        columns = ["parameters", "log_likelihood", "aic", "bic", "note"]
        index = pd.Index([int(k) for k in knots], name="knots")
        return pd.DataFrame(rows, index=index, columns=columns)

    # -- saving ------------------------------------------------------------

    def to_spec(self) -> dict:
        """What a saved model holds of its process."""
        return {"kind": "SplineNHPP", "knots": self._placed().tolist()}


class _Likelihood:
    """The negative log-likelihood of a spline on the data split ``s``, with
    its derivatives written out: the spline is a sum by its coefficients, so
    each term is a function of one or two such sums."""

    def __init__(self, dist: Any, s: dict, units: npt.NDArray) -> None:
        def rows(times: Any, deriv: int = 0) -> npt.NDArray:
            return dist._rows(times, deriv) * units

        events = onp.asarray(s["x_o"], dtype=float)
        self.slopes = rows(events, 1)
        self.linear = rows(events).sum(axis=0)
        self.level = -float(onp.sum(onp.log(events)))
        pieces = [
            (s["x_o_prev"], s["x_o"]),
            (s["x_right_prev"], s["x_right"]),
            (s["x_left_prev"], s["x_left"]),
            (s["x_i_l"], s["x_i_r"]),
        ]
        # The stretches watched end where the next begins, so most of their
        # ends cancel
        starts = onp.concatenate([onp.asarray(p[0], float) for p in pieces])
        ends = onp.concatenate([onp.asarray(p[1], float) for p in pieces])
        times, where = onp.unique(
            onp.concatenate([starts, ends]), return_inverse=True
        )
        sign = onp.r_[-onp.ones(starts.size), onp.ones(ends.size)]
        times_watched = onp.bincount(where.reshape(-1), sign)
        kept = (times_watched != 0) & (times > 0)
        self.watched, self.times = times_watched[kept], rows(times[kept])
        # The counts over intervals
        low = onp.concatenate([onp.asarray(p[0], float) for p in pieces[2:]])
        high = onp.concatenate([onp.asarray(p[1], float) for p in pieces[2:]])
        n = onp.r_[
            onp.asarray(s["n_left"], float), onp.asarray(s["n_i"], float)
        ]
        self.level -= float(onp.sum(gammaln(n + 1)))
        seen = n > 0
        self.n, low, high = n[seen], low[seen], high[seen]
        self.high = rows(high)
        begun = low > 0
        self.across = self.high.copy()
        self.across[begun] -= rows(low[begun])
        self.begun = begun

    def _counts(self, v: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """For each count, how far the spline rises over its interval, and
        ``1 / (exp(rise) - 1)`` (0 for one that begins at time 0)."""
        rise = onp.where(self.begun, self.across @ v, onp.inf)
        with onp.errstate(over="ignore", divide="ignore"):
            return rise, 1.0 / onp.expm1(rise)

    def value(self, v: Any) -> Any:
        """The value alone, for coefficients ``v`` of a spline that rises
        everywhere (or what autograd puts in their place)."""
        out = self.level + np.dot(self.linear, v)
        out = out + np.sum(np.log(np.dot(self.slopes, v)))
        out = out - np.dot(self.watched, np.exp(np.dot(self.times, v)))
        if self.n.size:
            rise = np.dot(self.across, v)
            some = np.log(-np.expm1(-np.where(self.begun, rise, 1.0)))
            some = np.where(self.begun, some, 0.0)
            out = out + np.dot(self.n, np.dot(self.high, v) + some)
        return -out

    def both(self, v: npt.NDArray) -> tuple[float, npt.NDArray]:
        slope = self.slopes @ v
        rise, r = self._counts(v)
        if onp.any(slope <= 0) or onp.any(rise <= 0):
            return onp.inf, onp.full(v.size, onp.nan)
        expected = self.watched * onp.exp(self.times @ v)
        value = self.level + self.linear @ v + onp.sum(onp.log(slope))
        value -= onp.sum(expected)
        value += self.n @ (self.high @ v + onp.log(-onp.expm1(-rise)))
        slopes = self.linear + (1.0 / slope) @ self.slopes
        slopes = slopes - expected @ self.times
        slopes = slopes + self.n @ self.high + (self.n * r) @ self.across
        return -float(value), -slopes

    def curved(self, v: npt.NDArray) -> npt.NDArray:
        scaled = self.slopes / (self.slopes @ v)[:, None]
        expected = self.watched * onp.exp(self.times @ v)
        _, r = self._counts(v)
        out = scaled.T @ scaled + (self.times.T * expected) @ self.times
        return out + (self.across.T * (self.n * r * (1.0 + r))) @ self.across


class _Limit:
    """The negative log-likelihood of a process whose cumulative intensity
    is a spline itself, up to a constant that no stretch shows: what a
    ``SplineNHPP`` tends to where no system is watched from time 0."""

    def __init__(self, dist: Any, s: dict, units: npt.NDArray) -> None:
        exact = _Likelihood(dist, s, units)
        self.units = units[1:]
        self.slopes, self.across = exact.slopes[:, 1:], exact.across[:, 1:]
        self.expected = (exact.watched @ exact.times)[1:]
        self.level, self.n = exact.level, exact.n

    def start(self) -> "npt.NDArray | None":
        """The rate ``c / t`` with as many events as were seen."""
        events = len(self.slopes) + float(onp.sum(self.n))
        if not self.expected[0] > 0:
            return None
        return onp.r_[
            events / self.expected[0], onp.zeros(self.expected.size - 1)
        ]

    def both(self, v: npt.NDArray) -> tuple[float, npt.NDArray]:
        slope, gained = self.slopes @ v, self.across @ v
        if onp.any(slope <= 0) or onp.any(gained <= 0):
            return onp.inf, onp.full(v.size, onp.nan)
        value = self.level + onp.sum(onp.log(slope)) - self.expected @ v
        value += self.n @ onp.log(gained)
        up = (1.0 / slope) @ self.slopes - self.expected
        return -float(value), -(up + (self.n / gained) @ self.across)

    def curved(self, v: npt.NDArray) -> npt.NDArray:
        a = self.slopes / (self.slopes @ v)[:, None]
        b = self.across / (self.across @ v)[:, None]
        return a.T @ a + (b.T * self.n) @ b


def _best(both: Any, curved: Any, starts: list) -> npt.NDArray:
    """The best of the points that Newton's method leads to from the
    ``starts`` with a likelihood (the first is one)."""
    found, lowest = starts[0], onp.inf
    for start in starts:
        at = _newton(both, curved, start)
        with onp.errstate(all="ignore"):
            value = float(both(at)[0])
        if value < lowest:
            found, lowest = at, value
    return found


def _newton(both: Any, curved: Any, start: npt.NDArray) -> npt.NDArray:
    """Where the function with the value and gradient ``both`` is lowest, by
    Newton's method from ``start``: steps that do not lower it are shortened,
    and where it does not curve up (as with late entry it need not) the step
    leans to the steepest descent."""
    at = onp.array(start, dtype=float)
    with onp.errstate(all="ignore"):
        value, slope = both(at)
        if not onp.isfinite(value):
            return at
        for _ in range(500):
            H = onp.asarray(curved(at), dtype=float)
            if not onp.all(onp.isfinite(H)):
                break
            try:
                w, V = onp.linalg.eigh(0.5 * (H + H.T))
            except onp.linalg.LinAlgError:
                # (numbers near the largest there are, on a run-off)
                break
            w = onp.maximum(
                onp.abs(w), 1e-12 * max(float(abs(w).max()), 1e-300)
            )
            step = -(V @ ((V.T @ slope) / w))
            gain = -float(slope @ step)
            if not gain > 1e-22 * max(1.0, abs(float(value))):
                break
            size, moved = 1.0, False
            for _ in range(60):
                trial = at + size * step
                new = both(trial)
                if (
                    onp.isfinite(new[0])
                    and new[0] <= value - 1e-4 * size * gain
                ):
                    moved = True
                    break
                size *= 0.5
            if not moved:
                # (the gain is below the rounding of the value: a last whole
                # step, by the slope alone)
                trial = at + step
                new = both(trial)
                if onp.isfinite(new[0]) and (
                    onp.linalg.norm(new[1]) < onp.linalg.norm(slope)
                ):
                    at = trial
                break
            at, (value, slope) = trial, new
    return at
