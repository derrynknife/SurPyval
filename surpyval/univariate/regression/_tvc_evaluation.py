"""A fitted parametric regression model along a time-varying covariate.

``TVCEvaluationMixin`` holds the time-varying-covariate evaluation for
:class:`~surpyval.univariate.regression.parametric_regression_model.ParametricRegressionModel`,
which inherits it: ``Hf_tvc``, ``sf_tvc``, ``mean_tvc`` and ``cb_tvc``
along a step-valued covariate schedule or a continuous covariate path, for
the proportional hazards, additive hazards, proportional odds,
accelerated failure time and accelerated life families (#172).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import autograd.numpy as np
import numpy as _np
import numpy.typing as npt

from surpyval.utils.aliases import canonical_name
from surpyval.utils.errors import NotAvailable
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._count_life import (
    check_count_schedule,
    is_discrete,
    refuse_on_counts,
)
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    ACCELERATED_LIFE,
    ADDITIVE_HAZARD,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

if TYPE_CHECKING:
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

# How many steps a path is cut into, about, for a look at a bound along it,
# and the most stretches between its breakpoints that one has.
_CUT_INTO, _MOST_STRETCHES = 8, 24

# The cumulative hazard past which a survival (1e-13) no longer moves a
# mean: mean_tvc looks for a brief change of a path up to there.
_FELT_HAZARD = 30.0

# The most halvings qf_tvc takes to find a bracket's left end inside an
# additive model's support: enough to close any bracket to adjacent floats.
_LEFT_END_STEPS = 2200

# The most halvings qf_tvc takes to find where an additive hazard along a
# path first falls to 0 (_rise_end).
_RISE_END_STEPS = 200


def _infinite_mean_text(
    life: str, at: float, sf_end: float, before: float
) -> str:
    """What ``mean_tvc`` says of a mean that is infinite: the survival,
    ``sf_end`` where the integration stopped at ``at`` and ``before`` at a
    sixteenth of the time to there, still falls (too slowly), or has
    levelled off."""
    if sf_end < (1 - 1e-6) * before:
        return (
            "The survival along this path falls too slowly for the mean "
            "{} to be finite: it is still {:.4g} at t = {:.4g}, and falls no "
            "faster than 1 / t there (as a log-logistic life with a shape "
            "of 1 or less does). inf is returned; the median, "
            "qf_tvc(0.5, ...), is finite where half of the units "
            "fail.".format(life, sf_end, at)
        )
    return (
        "The survival along this path has not fallen to 0: it is still "
        "{:.4g} at t = {:.4g}, so a fraction of units never fails along it "
        "(the hazard dies away, or an additive hazard turns negative) and "
        "the mean {} is infinite; inf is returned, as a univariate model's "
        "mean() does for a limited-failure population. sf_tvc gives the "
        "survival along the path.".format(sf_end, at, life)
    )


def _held_for_good(path: Any) -> bool:
    """Whether ``path`` is a schedule of one row, as ``mean`` asks for."""
    from .tvc_schedule import StepSchedule

    return (
        isinstance(path, StepSchedule)
        and path.period is None
        and len(path.edges) == 2
    )


class TVCEvaluationMixin:
    """The time-varying-covariate evaluation of a
    :class:`ParametricRegressionModel`, which inherits this mixin.

    Separated from ``ParametricRegressionModel`` to keep the evaluation
    along a covariate path in one place; every method here reads the
    fitted model through the attributes and helpers
    ``ParametricRegressionModel`` (and its ``InferenceMixin``) defines.
    """

    if TYPE_CHECKING:
        # Supplied by ParametricRegressionModel, the one class that
        # inherits this mixin. Declared rather than defined so the methods
        # below type check without the mixin pretending to own them.
        k_dist: int
        kind: str
        distribution: ParametricFitter
        model: Any
        center: npt.NDArray | None

        @property
        def life_parameter(self) -> str | None: ...
        def _eval_params(self) -> npt.NDArray: ...
        def _n_covariates(self) -> int: ...
        def _is_accelerated_life(self) -> bool: ...
        def _is_additive(self) -> bool: ...

        def _centred(
            self, Z: npt.ArrayLike, center: npt.NDArray | None = None
        ) -> Any: ...

        def _without_rounding(
            self, rows_c: npt.NDArray, params: Any, center: Any = None
        ) -> npt.NDArray: ...

        def _warn_negative_hazard(self, count: int, size: int) -> None: ...

        def _check_inference(self) -> None: ...

        def _inference_state(
            self,
        ) -> tuple[npt.NDArray, npt.NDArray | None, npt.NDArray]: ...

        def _sf_bounds(
            self,
            H_of: Any,
            sf_of: Any,
            params: npt.NDArray,
            cov: npt.NDArray,
            shape: tuple,
            on: str,
            alpha_ci: float,
            bound: str,
        ) -> npt.NDArray: ...

    # Families whose survival along a step-valued covariate path has an exact
    # closed form. Proportional hazards, additive hazards and proportional
    # odds have a hazard that depends only on the time and the *current*
    # covariate, so the cumulative hazard is a sum of per-segment increments
    # of the constant-covariate ``Hf``; accelerated failure time instead
    # accumulates an *accelerated age* over the segments and then evaluates the
    # baseline once. Accelerated life does the same (cumulative exposure,
    # with the rate 1 / L(Z)) where its life parameter scales time; a
    # location life parameter is refused (see ``_check_tvc_evaluable``).
    _TVC_ADDITIVE_KINDS = (
        PROPORTIONAL_HAZARD,
        ADDITIVE_HAZARD,
        PROPORTIONAL_ODDS,
    )
    _TVC_EVALUABLE_KINDS = (
        PROPORTIONAL_HAZARD,
        ADDITIVE_HAZARD,
        PROPORTIONAL_ODDS,
        ACCELERATED_FAILURE_TIME,
        ACCELERATED_LIFE,
    )
    #: The accelerated-life distributions whose life parameter is a scale
    #: of time (Weibull ``alpha``, the Exponential and Gamma rates
    #: ``1 / L``, LogNormal's ``exp(mu)``): S(t | V) = S_1(t / L(V)), with
    #: S_1 the distribution at unit life, so a changing stress accumulates
    #: an age ``int du / L(V(u))`` (#172).
    _TVC_SCALE_LIFE = ("Weibull", "Exponential", "Gamma", "LogNormal")

    def _check_tvc_evaluable(self) -> None:
        """Refuse a family with no form along a covariate path."""
        if self.kind not in self._TVC_EVALUABLE_KINDS:
            raise NotAvailable(
                "time-varying-covariate evaluation is defined for the "
                "proportional-hazards, additive-hazards, proportional-odds, "
                "accelerated-failure-time and accelerated-life families "
                "(this model is '{}'). Fit one of them, or use sf(x, Z), "
                "which takes covariates that do not change.".format(self.kind)
            )
        name = self.distribution.name
        if self._is_accelerated_life() and canonical_name(
            self.distribution
        ) not in (self._TVC_SCALE_LIFE):
            raise NotAvailable(
                "An Accelerated Life model is evaluated along a changing "
                "stress by cumulative exposure, S(t) = S_1(int_0^t du / "
                "L(V(u))), which needs a life parameter that scales time "
                "({} only). The {} life parameter '{}' is a location: a "
                "change of stress shifts the distribution rather than "
                "rescaling time, so there is no accumulated age to carry "
                "from one stress to the next. Fit a scale-life "
                "distribution (e.g. AcceleratedLife(Weibull, ...)) or an "
                "accelerated failure time model for this.".format(
                    ", ".join(self._TVC_SCALE_LIFE),
                    name,
                    self.life_parameter,
                )
            )

    def _tvc_scales_time(self) -> bool:
        """Whether the covariate rescales time along a path (AFT, and
        accelerated life), rather than setting the current hazard."""
        return self.kind in (ACCELERATED_FAILURE_TIME, ACCELERATED_LIFE)

    def _tvc_theta(
        self, theta: tuple | None
    ) -> tuple[npt.NDArray, npt.NDArray | None]:
        """``(params, center)`` to evaluate a path at: ``theta``, or the
        model's own (``cb_tvc`` passes those of ``_inference_state``)."""
        if theta is None:
            return self._eval_params(), self.center
        return theta

    def _tvc_rows(self, params: Any, Z: npt.ArrayLike, center: Any) -> Any:
        """The covariate rows ``Z`` of a path about ``center``, as the
        hazard at ``params`` reads them: an additive effect negative by
        rounding alone is none (``_without_rounding``)."""
        return self._without_rounding(self._centred(Z, center), params, center)

    def _starts_below_0(self, origin: float, zc: npt.NDArray) -> bool:
        """Whether an additive hazard is below 0 at ``origin``, for the
        covariate row ``zc`` there: one just below it is above 0 again
        before the first time an integral from there reads."""
        with np.errstate(all="ignore"):
            h = self.model.hf(np.array([origin]), zc, *self._eval_params())
        return bool(np.any(np.asarray(h, dtype=float) < 0))

    def _tvc_rate(self, Zc: npt.NDArray, params: npt.NDArray) -> npt.NDArray:
        """The rate at which a covariate row (already centred) ages a unit:
        AFT's ``phi = exp(beta'z)``, and an accelerated life model's
        ``1 / L(z)``. One value per row."""
        Zc = np.atleast_2d(np.asarray(Zc, dtype=float))
        phi_params = params[self.k_dist :]
        with np.errstate(all="ignore"):
            if self._is_accelerated_life():
                rate = 1.0 / np.asarray(
                    self.model.phi(Zc, *phi_params), dtype=float
                )
            else:
                rate = np.asarray(
                    self.model._phi(Zc, *phi_params), dtype=float
                )
        rate = rate.ravel()
        if rate.size == 1 and Zc.shape[0] != 1:
            rate = np.full(Zc.shape[0], float(rate[0]))
        return rate

    def _tvc_segments(
        self, schedule: Any, t_max: float, lo: float = 0.0
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """
        Materialise ``schedule`` from ``lo`` (:meth:`_tvc_reach`, the
        earliest time the answer depends on) to ``t_max``.
        """
        from .tvc_schedule import segments_from

        return segments_from(schedule, lo, t_max)

    def _tvc_steps(
        self,
        xq: npt.NDArray,
        Z: Any,
        xl: Any,
        given: float | None,
        center: Any,
    ) -> tuple[tuple | None, bool]:
        """The starts, ends and covariates (less ``center``) of the steps
        along which ``Hf_tvc`` measures from the start of the baseline's
        support, or from the age ``given``, up to the last of ``xq``, and
        whether the covariates are these steps: a ``CovariatePath`` that is
        not made of any is cut into some. No steps where it measures from 0
        on a baseline defined below that, or for too long a path."""
        from .tvc_path import CovariatePath

        times = xq[np.isfinite(xq)]
        below = self._tvc_real_line()
        if not times.size or (below and not self._tvc_from_minus_inf()):
            return None, False
        schedule, last, exact = self._to_schedule(Z, xl), np.max(times), True
        if isinstance(schedule, CovariatePath):
            start = given if below else max(schedule.start, 0.0)
            if start is None or last <= start:
                return None, False
            stretches = schedule._n_breakpoints(last) + 1
            if stretches > _MOST_STRETCHES:
                return None, False
            each = max(_CUT_INTO // stretches, 2)
            path, cut = schedule, schedule.to_steps
            schedule = cut(last, steps=each, start=start)
            # (one made of steps comes back as these, however it is cut)
            again = cut(last, steps=each + 1, start=start)
            same = np.array_equal(schedule.edges, again.edges)
            exact = same and not path._unmarked
            first = start
        else:
            first = self._tvc_reach(schedule, times)
        starts, ends, rows = self._tvc_segments(schedule, float(last), first)
        rows = np.asarray(rows, dtype=float)
        rows = rows if center is None else rows - center
        return (starts, ends, rows), exact

    def _tvc_real_line(self) -> bool:
        """Whether the baseline is defined below 0 (Normal, Gumbel,
        Logistic): survival is then measured from ``-inf`` (#952)."""
        return float(self.distribution.support[0]) < 0

    def _tvc_from_minus_inf(self) -> bool:
        """Whether the answer depends on the covariate back to ``-inf``:
        proportional hazards and proportional odds on a baseline defined
        below 0, whose hazard at every time depends on the covariate then.
        Accelerated failure time and additive hazards measure the
        covariate's effect from 0 (#952)."""
        return self._tvc_real_line() and self.kind in (
            PROPORTIONAL_HAZARD,
            PROPORTIONAL_ODDS,
        )

    def _tvc_reach(self, schedule: Any, times: npt.NDArray) -> float:
        """
        The earliest time the answer at ``times`` depends on the
        covariate, which ``schedule`` must start at or before (#930,
        #952): 0 for a baseline starting at 0; ``-inf`` for proportional
        hazards and odds on a baseline defined below 0; and 0, or the
        earliest of ``times`` below it, for accelerated failure time and
        additive hazards there, which measure the covariate's effect
        from 0.
        """
        if not self._tvc_real_line():
            return 0.0
        start = schedule.start
        if self._tvc_from_minus_inf():
            if start > -np.inf:
                raise ValueError(
                    f"The covariates start at {start:g}, but this model's "
                    f"baseline ({self.distribution.name}) is defined below "
                    "0, so its survival at any time depends on the "
                    "covariate at every earlier time, back to -inf. Give "
                    "their value since -inf, e.g. "
                    f"StepSchedule.from_changepoints([-np.inf, {start:g}, "
                    "...], ...), or ask for survival given an age at or "
                    f"after {start:g} (given=...), which depends on the "
                    "covariate from then on only."
                )
            return -np.inf
        known = times[np.isfinite(times)]
        lo = min(0.0, float(np.min(known))) if known.size else 0.0
        if start > lo:
            raise ValueError(
                f"The covariates start at {start:g}, after {lo:g}, the "
                "earliest time asked about: this model measures the "
                "covariate's effect from 0, so a time before 0 needs the "
                f"covariate from that time on. Give their values from "
                f"{lo:g} or earlier."
            )
        return lo

    def _tvc_check_path(
        self, path: Any, xq: npt.NDArray, given: float | None
    ) -> None:
        """Refuse a CovariatePath that starts after a time the answer
        depends on the covariate at (#952, #957): ``-inf`` for proportional
        hazards and odds on a baseline defined below 0 (but given an age),
        and each time before 0 asked about (after ``given``) for every
        family there."""
        if not self._tvc_real_line():
            return
        name = self.distribution.name
        start = path.start
        if self._tvc_from_minus_inf() and given is None:
            if start > -np.inf:
                raise ValueError(
                    f"This model's baseline ({name}) is defined below 0, so "
                    "its survival depends on the covariate back to -inf, "
                    f"but this path starts at {start:g}. Give one with a "
                    "value at every time (CovariatePath.from_callable), or "
                    "a StepSchedule starting at -inf, or ask for survival "
                    f"given an age at or after {start:g} (given=...), "
                    "which depends on the covariate from then on only."
                )
            return
        # Survival given an age is certain at and before it, whatever the
        # covariate; after it, it depends on the covariate from the age on
        # (or, measured from 0, from the earlier of the age and 0).
        counted = np.isfinite(xq) & (xq < 0)
        if given is not None:
            counted &= xq > given
        needed = [*xq[counted].tolist()]
        if given is not None and given < 0:
            needed.append(float(given))
        if needed and min(needed) < start:
            raise ValueError(
                f"A time before 0 ({min(needed):g}) on this model's "
                f"baseline ({name}) depends on the covariate from then on, "
                f"but this path starts at {start:g}. Give one that starts "
                "at or before that time."
            )

    @staticmethod
    def _tvc_check_age(age: float | None, name: str) -> None:
        """Refuse a conditioning age of ``+inf`` (#1652): no time is after
        it, so survival given it is not defined."""
        if age is not None and np.isposinf(float(age)):
            raise ValueError(
                f"{name}=inf: survival given an age of inf is not defined, "
                "as no time comes after it. Give a finite age, or leave "
                f"'{name}' out to measure from the start."
            )

    def _tvc_given(
        self, Z: Any, xl: npt.ArrayLike | None, given: float | None
    ) -> tuple[Any, npt.ArrayLike | None]:
        """``(Z, xl)`` for survival given the age ``given``: for a family
        whose hazard at a time depends only on the covariate then (not
        accelerated failure time or life, whose age at ``given`` depends
        on the covariate before it), the covariates need only start at or
        before ``given`` (#962), and are held back from their start."""
        if self._tvc_scales_time():
            return Z, xl
        from .tvc_schedule import given_covariates

        names = getattr(self, "feature_names", None)
        return given_covariates(Z, xl, names, given)

    def _to_schedule(self, Z: Any, xl: npt.ArrayLike | None) -> Any:
        """
        Coerce the ``sf_tvc`` covariate argument into a
        :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule` and
        check its covariate count against the fitted model.
        """
        from .tvc_schedule import as_covariate_path

        schedule = as_covariate_path(
            Z, xl, getattr(self, "feature_names", None)
        )
        # Columns of Z (an accelerated life model's life-model parameters
        # are not one per column).
        if not hasattr(schedule, "segments"):
            refuse_on_counts(
                self.distribution,
                "Evaluation along a CovariatePath",
                "a covariate changes from count to count, not between "
                "them. Give a StepSchedule that changes at whole counts.",
            )
        n_cov = self._n_covariates()
        if schedule.p != n_cov:
            raise ValueError(
                "the {} has {} covariate(s) but the model was fit with "
                "{}".format(
                    "schedule" if hasattr(schedule, "segments") else "path",
                    schedule.p,
                    n_cov,
                )
            )
        return schedule

    @keeps_query_shape
    def Hf_tvc(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None = None,
        start: float | None = None,
    ) -> npt.NDArray:
        r"""
        Cumulative hazard for a covariate following a path ``Z(t)``: a step
        schedule, or a continuously varying path; with ``start``, the
        cumulative hazard between that age and each ``x``.

        For the proportional-hazards, additive-hazards and proportional-odds
        families the hazard at time :math:`t` depends only on :math:`t` and
        the covariate value *at* :math:`t`, so along a piecewise constant path
        the cumulative hazard is exactly the sum of the per-segment increments
        of the constant-covariate cumulative hazard

        .. math::
            H\bigl(x \mid Z(\cdot)\bigr)
            = \sum_{\text{seg } (a, b]} \bigl[\,H(b, z) - H(a, z)\,\bigr] .

        For proportional odds, with :math:`\phi = e^{\beta' z}` multiplying the
        survival odds, the hazard is
        :math:`h(t \mid z) = h_0(t) / (F_0(t) + \phi S_0(t))` and its integral
        at constant :math:`z` is
        :math:`H(t, z) = H_0(t) - \ln\phi + \ln(F_0(t) + \phi S_0(t))
        = -\ln S(t \mid z)`, so each segment contributes
        :math:`\ln[S(a \mid z) / S(b \mid z)]`. On entering a segment the
        hazard switches to the new covariate's PO hazard; the survival does
        not jump to the new covariate's PO curve. The first segment is held
        back to the bottom of the baseline's support (for a baseline defined
        below zero, such as ``Logistic``, the value in force at time zero is
        taken to apply before it too), so the result is the unconditional
        survival.

        For accelerated failure time the covariate rescales time, so the path
        accumulates an *accelerated age*
        :math:`\psi(x) = \sum_{\text{seg}} e^{\beta' z}\,(b - a)` and the
        cumulative hazard is the baseline evaluated there,
        :math:`H(x \mid Z(\cdot)) = H_0(\psi(x))`. An accelerated life model
        whose life parameter scales time (Weibull ``alpha``, the Exponential
        and Gamma rates, LogNormal's ``exp(mu)``) does the same with the rate
        :math:`1 / L(z)` and the distribution at unit life, Nelson's
        cumulative exposure; one whose life parameter is a location (Normal,
        Gumbel, Logistic) raises a ``ValueError``. Either way a
        single constant segment reduces exactly to ``Hf(x, Z)``.

        Along a
        :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`, a
        covariate that changes continuously, the same hazards are
        integrated: :math:`H(x) = \int_0^x h(u \mid Z(u))\, du`, and for
        accelerated failure time
        :math:`\psi(x) = \int_0^x e^{\beta' Z(u)}\, du` (Nelson's cumulative
        exposure). For proportional odds the hazard is that of the current
        covariate, :math:`h_0(t) / (F_0(t) + \phi(Z(t)) S_0(t))`: the limit
        of the step sum above, and the model ``fit_tvc`` fits. The integral
        is by adaptive Gauss-Kronrod quadrature to a relative error of about
        ``1e-10``; where that is not reached, one ``RuntimeWarning`` says at
        how many query times. The type of ``Z`` picks the method: a
        ``StepSchedule`` is always summed exactly.

        The path is measured from time zero: a schedule or path starting
        after zero is refused (nothing says what the covariate was before
        it), and the part of one before zero is ignored (the value in force
        at zero applies from there). Any time is a valid query, zero and
        below included: a constant path gives ``Hf(x, Z)`` there too.

        At ``x = inf`` along a ``CovariatePath`` the hazard (the rate of
        ageing, for AFT) is integrated to infinity from the last finite
        time asked: ``inf`` where the integral diverges, the usual case,
        and its limit where it converges (a covariate that shuts the
        hazard off), so that ``sf_tvc`` gives 0 or the fraction that never
        fails. A hazard still falling too slowly to tell which, and a
        periodic path whose hazard dies away, refuse ``inf`` with a
        ``ValueError`` saying so. The finite times of the same query are
        evaluated as they would be without it.

        Parameters
        ----------
        x : array_like
            Times at which to evaluate the cumulative hazard.
        Z : StepSchedule, CovariatePath or array_like
            The covariate path -- a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`,
            a :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`,
            or an array of per-segment covariate rows (with ``xl`` giving the
            segment start times).
        xl : array_like, optional
            Segment start times, required only when ``Z`` is an array.
        start : float, optional
            An age to measure from: the cumulative hazard between
            ``start`` and each ``x``, :math:`H(x) - H(\text{start})`, and
            0 at and before it. It is ``-log sf_tvc(x, Z, given=start)``:
            along a ``CovariatePath`` the hazard is integrated from
            ``start`` on, so nothing is subtracted, and for proportional
            hazards and odds and additive hazards ``Z`` need only start by
            then. :meth:`qf_tvc` inverts it.

        Returns
        -------
        ndarray
            The cumulative hazard at each ``x`` (from ``start`` when
            supplied).

        Examples
        --------
        An exponential proportional hazards model along a stress ramp
        ``Z(t) = 0.1 t``, whose cumulative hazard is
        :math:`\lambda (e^{0.1 \beta t} - 1) / (0.1 \beta)`:

        >>> import numpy as np
        >>> from surpyval import CovariatePath, ExponentialPH
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.uniform(0, 2, (300, 1))
        >>> x = rng.exponential(10 * np.exp(-0.7 * Z[:, 0]))
        >>> model = ExponentialPH.fit(x, Z)
        >>> lam, beta = model.params
        >>> ramp = CovariatePath.from_points([0, 10], [0.0, 1.0])
        >>> t = np.array([2.0, 5.0, 10.0])
        >>> H = model.Hf_tvc(t, ramp)
        >>> exact = lam * np.expm1(0.1 * beta * t) / (0.1 * beta)
        >>> bool(np.allclose(H, exact, rtol=1e-12, atol=0))
        True

        From an age of 4, the cumulative hazard is the difference of the
        two integrals from 0:

        >>> H4 = model.Hf_tvc(t, ramp, start=4.0)
        >>> bool(np.allclose(H4[1:], H[1:] - model.Hf_tvc(4.0, ramp)))
        True
        >>> float(H4[0])
        0.0
        """
        self._tvc_check_age(start, "start")
        if start is None:
            H, falls, accuracy = self._hf_tvc(x, Z, xl)
            self._warn_tvc(H, falls, accuracy)
            self._warn_missed_change(x, H, Z, None, accuracy)
            return H
        H, falls, accuracy, outside = self._hf_tvc_from(x, Z, xl, start)
        self._warn_tvc(H, falls, accuracy)
        self._warn_missed_change(x, H, Z, start, accuracy)
        if outside and not falls:
            self._warn_negative_hazard(1, 1)
        return H

    def _hf_tvc_from(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None,
        given: float | None,
    ) -> tuple[npt.NDArray, int, tuple | None, bool]:
        """``H(x) - H(given)`` along the path, 0 at and before ``given``
        (``H(x)`` without it), as ``sf_tvc`` takes it: the values, the
        falling-hazard count and the quadrature's accuracy (as
        :meth:`_hf_tvc`), and whether ``given`` is outside an additive
        model's support, where every value is ``nan`` (#828)."""
        from .tvc_path import CovariatePath
        from .tvc_schedule import less_at_given

        g = None if given is None else float(given)
        xq = np.atleast_1d(np.asarray(x, dtype=float))
        if g is not None and np.isnan(g):
            # A missing conditioning age: nothing is known (as Cox).
            self._to_schedule(Z, xl)
            return np.full(xq.shape, np.nan), 0, None, False
        Z, xl = self._tvc_given(Z, xl, g)
        # Along a path the hazard is integrated from given on; a step
        # schedule subtracts H(given).
        from_given = isinstance(Z, CovariatePath) and g is not None
        H, falls, accuracy = self._hf_tvc(x, Z, xl, g if from_given else None)
        if (
            self._is_additive()
            and g is not None
            and np.isnan(self._hf_tvc(g, Z, xl)[0]).any()
        ):
            # Survival given an age outside an additive model's support,
            # where it is not a distribution, is undefined (#828).
            return np.full(np.shape(H), np.nan), falls, accuracy, True
        if not from_given:
            # H(given) is 0 at or below 0, unless the baseline has mass
            # below 0 (then it is -log of the survival to given).
            H = less_at_given(H, g, lambda t: self._hf_tvc(t, Z, xl)[0])
        if g is not None:
            # H(x) - H(given) is no cumulative hazard at or before the
            # age: survival to there is certain (#523).
            H = np.where(xq <= g, 0.0, H)
        return H, falls, accuracy, False

    def _warn_tvc(
        self,
        H: npt.NDArray,
        falls: int,
        accuracy: tuple[int, int, float, str] | None,
    ) -> None:
        """The warnings of ``sf_tvc`` / ``Hf_tvc``: a falling additive
        hazard (#376), and a quadrature that missed its target
        (#172)."""
        if falls:
            self._warn_negative_hazard(falls, H.size)
        if accuracy is not None:
            from .tvc_path import warn_missed_target

            missed, total, worst, limit = accuracy
            warn_missed_target(missed, total, worst, limit, self._tvc_rtol)

    def _warn_missed_change(
        self,
        x: npt.ArrayLike,
        H: npt.NDArray,
        path: Any,
        given: float | None,
        accuracy: Any = None,
        theta: tuple | None = None,
    ) -> None:
        """Warn where a brief change of ``path``, given as a function of
        time, was missed whole: where the cumulative hazard ``H`` a call has
        computed (from ``given``), at the largest finite time of ``x``,
        differs from the one on a mesh cut beforehand into many equal panels
        (:func:`~.tvc_path.finely_cut`). Once a public call, and not where
        the quadrature has already said that it missed its target
        (``accuracy``). It never changes an answer, and never raises."""
        from .tvc_path import CovariatePath, warn_brief_change

        if not isinstance(path, CovariatePath) or not path._checked:
            return
        if accuracy is not None:
            return
        xq = np.asarray(x, dtype=float).ravel()
        Hq = np.asarray(H, dtype=float).ravel()
        low = 0.0 if given is None else max(float(given), 0.0)
        ok = np.isfinite(xq) & np.isfinite(Hq) & (xq > low)
        if not ok.any():
            return
        at = int(np.argmax(np.where(ok, xq, -np.inf)))
        missed = self._tvc_missed(
            float(xq[at]), float(Hq[at]), path, given, theta
        )
        if missed is not None:
            end, found, read, _ = missed
            what = f"the cumulative hazard to t = {end:.4g}"
            warn_brief_change(what, found, read)

    def _warn_mean_missed_change(
        self,
        mean: float,
        times: npt.NDArray,
        H: npt.NDArray,
        path: Any,
        given: float | None,
        said: bool,
    ) -> None:
        """As :meth:`_warn_missed_change`, for a ``mean`` along ``path``:
        where one reading of the path misses a change, the mean is computed
        again along the finely cut path, as its own many readings may have
        found it. The first of them, the cumulative hazards ``H`` at
        ``times``, says how far to look: closely up to where 95% have
        failed, and to where the survival no longer moves the mean.
        ``said``: another warning has said that the mean is off, or infinite.
        """
        from .tvc_path import _CHECK_RTOL, warn_brief_change

        if said or not path._checked or not np.isfinite(mean):
            return
        near, end = (
            float(np.max(times[H <= level], initial=0.0))
            for level in (3.0, _FELT_HAZARD)
        )
        if not end > max(0.0 if given is None else given, 0.0):
            return
        missed = self._tvc_missed(end, None, path, given, None, near)
        if missed is None:
            return
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                read = float(self.mean_tvc(missed[3], given=given))
        except Exception:
            return
        if not abs(read - mean) <= _CHECK_RTOL * abs(mean):
            what = "the mean" if given is None else "the mean residual life"
            warn_brief_change(what, mean, read)

    def _tvc_missed(
        self,
        end: float,
        found: float | None,
        path: Any,
        given: float | None,
        theta: tuple | None,
        near: float = 0.0,
    ) -> tuple[float, float, float, Any] | None:
        """Where the cumulative hazard ``found`` along ``path`` to ``end``
        (one reading of the path, if it is ``None``) differs from the one
        along the path finely cut: the time compared at, the two, and the
        cut path (cut as finely to ``near`` as to ``end``). ``None`` where
        they agree, or cannot be compared."""
        from .tvc_path import _CHECK_PERIODS, _CHECK_RTOL, as_cut, finely_cut

        # (the accelerated age at given depends on the path before it)
        low = 0.0 if given is None or self._tvc_scales_time() else given
        period = path.period
        if period is not None and end > _CHECK_PERIODS * period:
            # The first periods stand for all of them
            end, given, found = _CHECK_PERIODS * period, None, None
        told = found
        while True:
            try:
                with ignoring_warnings(), np.errstate(all="ignore"):
                    cut = finely_cut(path, max(low, 0.0), end, near)
                    if told is None:
                        plain = as_cut(path, cut)
                        H = self._hf_tvc([end], plain, None, given, theta)[0]
                        found = float(H[0])
                    H = self._hf_tvc([end], cut, None, given, theta)[0]
                    read = float(H[0])
            except Exception:
                # (a path that cannot be read at the further times, say: the
                # call's own answer stands)
                return None
            assert found is not None
            if not np.isfinite(found) or abs(
                read - found
            ) <= _CHECK_RTOL * max(abs(read), abs(found)):
                return None
            if not path._read.older:
                break
            # What a check before this one read may be of a function that
            # has changed since: only what is read anew is told
            path._read.forget()
        return end, found, read, cut

    def _hf_tvc(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None,
        given: float | None = None,
        theta: tuple | None = None,
        frozen: dict | None = None,
    ) -> tuple[npt.NDArray, int, tuple | None]:
        """The cumulative hazard along the path, the number of query
        times at which an additive hazard fell (a negative ``H`` or a
        negative segment increment, #376) -- 0 for the other families --
        and, for a ``CovariatePath`` whose quadrature missed its target,
        ``(missed, total, worst)`` (else ``None``). ``given`` is used only
        for a ``CovariatePath``: ``H`` is then integrated from ``given``,
        ``H(x) - H(given)``.

        ``theta`` is ``(params, center)`` to evaluate at instead of the
        model's own. ``frozen`` is a dict that keeps a path's quadrature
        mesh: an empty one gets the mesh of this call (under
        ``"edges"``), and one holding a mesh is integrated on it with no
        refinement, so that a function of the parameters is smooth in
        them (``cb_tvc``'s delta method, #172)."""
        from .tvc_path import CovariatePath

        self._check_tvc_evaluable()
        xq = np.atleast_1d(np.asarray(x, dtype=float))
        schedule = self._to_schedule(Z, xl)
        # A missing query time has no value (NaN); the others are
        # evaluated as usual.
        missing = np.isnan(xq)
        if missing.all():
            return np.full(xq.shape, np.nan), 0, None
        if isinstance(schedule, CovariatePath):
            # Integrated, not summed.
            return self._tvc_hf_path(xq, schedule, given, theta, frozen)
        # From the earliest time the answer depends on (#952). A horizon
        # at or below it materialises the one segment in force there.
        lo = self._tvc_reach(schedule, xq[~missing])
        t_max = float(np.max(xq[~missing]))
        from_zero = self._tvc_real_line() and not self._tvc_from_minus_inf()
        # Measured from 0, the segments cover 0 too.
        starts, ends, Zseg = self._tvc_segments(
            schedule, max(t_max, 0.0) if from_zero else t_max, lo
        )
        if is_discrete(self.distribution):
            check_count_schedule(starts, self.distribution.name)
        xq_eval = np.where(missing, t_max, xq)

        falls = np.zeros(xq.shape[0], dtype=bool)
        if from_zero:
            # Accelerated failure time and additive hazards on a baseline
            # defined below 0: the covariate's effect is measured from 0,
            # before it as well as after.
            H = self._tvc_hf_from_zero(
                xq_eval, starts, ends, Zseg, falls, theta
            )
        elif self.kind in self._TVC_ADDITIVE_KINDS:
            H = self._tvc_hf_additive(
                xq_eval, starts, ends, Zseg, falls, theta
            )
        else:
            H = self._tvc_hf_aft(xq_eval, starts, ends, Zseg, theta)
        if self._is_additive():
            falls |= H < 0
        falls &= ~missing
        # Outside an additive model's support (a hazard that fell before
        # x, or H < 0) the value is nan (#828).
        return np.where(missing | falls, np.nan, H), int(falls.sum()), None

    #: The relative accuracy the quadrature along a ``CovariatePath``
    #: aims for on the cumulative hazard (private: tests change it).
    _tvc_rtol: float = 1e-10

    def _tvc_hf_path(
        self,
        xq: npt.NDArray,
        path: Any,
        given: float | None,
        theta: tuple | None = None,
        frozen: dict | None = None,
    ) -> tuple[npt.NDArray, int, tuple | None]:
        r"""
        The cumulative hazard along a continuously varying ``path`` (#172),
        less its value at ``given`` when that is supplied; the values and
        counts, ``theta`` and ``frozen`` are as for :meth:`_hf_tvc`.

        After 0 the hazard (for AFT and accelerated life, the rate at which
        the unit ages) is integrated over panels by
        :func:`~.tvc_path.integrate_panels`, and summed outward from
        ``given`` (or 0): nothing is subtracted for a baseline that starts
        at 0. Before 0, on such a baseline, nothing has happened. On one
        defined below 0 (#957) the path is integrated below 0 too
        (:meth:`_tvc_path_below`): back to each time asked about before
        0, and, for proportional hazards and odds, back to ``-inf``.

        Along a periodic path the age a time-scaling family accumulates
        over a whole period is the same every period, so only one period
        is integrated: :math:`\psi(t) = k\,\Psi_P + \psi(t - kP)` with
        :math:`k = \lfloor t / P \rfloor` (#172, the periodic shortcut). A
        hazard family has no such shortcut: its baseline ages.
        """
        from .tvc_path import (
            integrate_panels,
            missed_target,
            path_mesh,
            sum_between,
        )

        self._tvc_check_path(path, xq, given)
        aft = self._tvc_scales_time()
        missing = np.isnan(xq)
        xe = np.where(missing, 0.0, xq)
        n = xq.shape[0]
        g_pos = given is not None and given > 0
        # t = inf (#1652): the value at a finite time t_top, and the
        # integral from there to infinity added below.
        top = np.isposinf(xe)
        if top.any():
            t_top = self._tvc_top(path, xe[~top], given, theta)
            xe = np.where(top, t_top, xe)

        # H at min(x, 0), at 0 and at min(given, 0): the one segment in
        # force at 0, [0, 0], of the step sum.
        z0 = np.asarray(path._values(np.zeros(1), left=False), dtype=float)
        g_low = min(given, 0.0) if given is not None else 0.0
        low_t = np.concatenate([np.minimum(xe, 0.0), [0.0, g_low]])
        falls_low = np.zeros(low_t.shape, dtype=bool)
        seg = (np.zeros(1), np.zeros(1), z0.reshape(1, -1))
        if aft:
            H_low = self._tvc_hf_aft(low_t, *seg, theta)
        else:
            H_low = self._tvc_hf_additive(low_t, *seg, falls_low, theta)
        H_x_low, H_at0, H_g_low = H_low[:n], H_low[n], H_low[n + 1]
        falls = falls_low[:n].copy()
        below_accuracy = None
        short: tuple[float, str] | None = None
        if self._tvc_real_line():
            # Before 0 along the path itself (#957), in place of the value
            # at 0 held there.
            G_x, G_g, T, fell, below_accuracy, short = self._tvc_path_below(
                path, xe, missing, given, theta, frozen
            )
            neg = xe < 0
            if aft:
                # The accelerated age, measured from 0, is -G before it.
                H_x_low = np.where(neg, self._aft_H0(-G_x, theta), H_x_low)
                if given is not None and given < 0:
                    H_g_low = float(self._aft_H0(np.array([-G_g]), theta)[0])
            else:
                if self._tvc_from_minus_inf():
                    # H at 0 is the hazard integrated from -inf.
                    H_at0 = T
                H_x_low = np.where(neg, H_at0 - G_x, H_at0)
                H_g_low = H_at0 - G_g
            # Before 0 the value held at 0 is replaced by the path's own
            # integral, so whether it fell there is the path's to say
            # (and H < 0 is checked on the final value below).
            falls = np.where(neg, False, falls) | fell

        points = xe[xe > 0]
        if g_pos:
            points = np.append(points, given)
        if points.size == 0:
            # Every time is at or before 0.
            H_full = H_x_low
            H = H_full if given is None else H_full - H_g_low
            accuracy = None
        else:
            ex = np.maximum(xe, 0.0)
            period = path.period
            # The periodic shortcut: integrate one period only.
            whole = aft and period is not None and np.max(points) > period

            def split(t: npt.NDArray) -> tuple:
                # Whole periods, and the time into the last one.
                k = np.floor(t / period)
                return k, np.clip(t - k * period, 0.0, period)

            if whole:
                k_x, r_x = split(ex)
                inner = np.append(r_x[r_x > 0], period)
                if g_pos:
                    inner = np.append(inner, split(np.array([given]))[1])
                inner = inner[inner > 0]
            else:
                inner = points
            if frozen is not None and "edges" in frozen:
                mesh, rounds = frozen["edges"], 0
            else:
                # The model's own time scale, where the hazard can sit
                # however far out the query is.
                params, center = self._tvc_theta(theta)
                scale = self._tvc_time_scale(
                    0.0, self._tvc_rows(params, z0, center), params
                )
                mesh, rounds = path_mesh(path, np.unique(inner), scale), None
            res = integrate_panels(
                self._path_panel_terms(path, theta),
                mesh,
                self._tvc_rtol,
                max_rounds=rounds,
                rounding=self._tvc_rounding(theta),
            )
            if frozen is not None and "edges" not in frozen:
                frozen["edges"] = res["edges"]
            edges, value = res["edges"], res["value"]

            def age(t: npt.NDArray) -> npt.NDArray:
                # The integral from 0 to each t (the accelerated age, for
                # a family that scales time).
                if not whole:
                    return sum_between(edges, value, 0.0, t)
                k, r = split(t)
                cycle = sum_between(edges, value, 0.0, np.array([period]))
                return k * cycle[0] + sum_between(edges, value, 0.0, r)

            from_0 = age(ex)
            beyond = 0.0
            short_beyond = None
            if top.any():
                beyond, fell_beyond, short_beyond = self._tvc_path_to_infinity(
                    path, t_top, theta, frozen
                )
                from_0 = np.where(top, from_0 + beyond, from_0)
                falls |= top & fell_beyond
            if aft:
                # The accelerated age, through the baseline once.
                H_full = np.where(xe > 0, self._aft_H0(from_0, theta), H_x_low)
                H = H_full
                if given is not None:
                    if g_pos:
                        psi_g = age(np.array([float(given)]))
                        H = H_full - self._aft_H0(psi_g, theta)[0]
                    else:
                        H = H_full - H_g_low
                origin = 0.0
                if whole:
                    # Each value carries a whole period's integral (but
                    # for those in the first period, where this is
                    # conservative).
                    reach = np.full(ex.shape, float(period))
                else:
                    reach = np.maximum(ex, given) if g_pos else ex
            else:
                # H(x) = A(x) + int_0^max(x, 0) h, with A(x) the step
                # value at min(x, 0) (0 for a baseline that starts at 0).
                A_x = np.where(xe > 0, H_at0, H_x_low)
                H_full = A_x + from_0
                origin = float(given) if given is not None and g_pos else 0.0
                H = H_full
                if given is not None:
                    A_g = H_at0 if g_pos else H_g_low
                    H = (A_x - A_g) + sum_between(edges, value, origin, ex)
                    H = np.where(top, H + beyond, H)
                reach = ex
                if self._is_additive():
                    # A negative hazard at a node before x (#376).
                    fell = sum_between(
                        edges, res["flag"], 0.0, ex, signed=False
                    )
                    falls |= fell > 0
            accuracy = _worse(
                missed_target(res, origin, reach, self._tvc_rtol, missing),
                _short_of_tail(
                    short_beyond,
                    from_0 if aft else H,
                    missing,
                    self._tvc_rtol,
                    top,
                ),
            )
        accuracy = _worse(accuracy, below_accuracy)
        accuracy = _worse(
            accuracy, _short_of_tail(short, H_full, missing, self._tvc_rtol)
        )
        if self._is_additive():
            falls |= H_full < 0
        falls &= ~missing
        # As for a step schedule: nan outside the support (#828).
        return (
            np.where(missing | falls, np.nan, H),
            int(falls.sum()),
            accuracy,
        )

    def _tvc_top(
        self,
        path: Any,
        finite: npt.NDArray,
        given: float | None,
        theta: tuple | None,
    ) -> float:
        """The finite time a query at ``t = inf`` is integrated to
        infinity from (#1652): the last of the ``finite`` times asked (or
        the conditioning age), so that the panels of those times are the
        ones of a query without ``inf``; failing one after 0, the model's
        time scale."""
        known = finite[finite > 0]
        if given is not None and given > 0:
            known = np.append(known, given)
        if known.size:
            return float(np.max(known))
        params, center = self._tvc_theta(theta)
        z0 = path._values(np.zeros(1), left=False)
        return self._tvc_time_scale(
            0.0, self._tvc_rows(params, z0, center), params
        )

    def _tvc_path_to_infinity(
        self,
        path: Any,
        t_top: float,
        theta: tuple | None,
        frozen: dict | None,
    ) -> tuple[float, bool, tuple[float, str] | None]:
        r"""
        The hazard (for AFT and accelerated life, the rate of ageing)
        along ``path`` integrated from ``t_top`` to infinity, for a query
        at ``t = inf`` (#1652), by
        :func:`~.tvc_path.integrate_rate_to_infinity`: finite where it
        converges, ``inf`` where it diverges (``-inf`` for an additive
        hazard that stays negative); whether an additive hazard is
        negative anywhere it was evaluated; and, for a finite integral
        that stopped short of the accuracy target, its estimated error and
        the limit that stopped it (else ``None``). A path along which it cannot
        be told whether the integral converges is refused, naming why.
        ``frozen`` keeps the panels of a convergent integral, as for
        :meth:`_hf_tvc`.

        Along a periodic path the integrand oscillates without end; what
        is integrated is its average over a period,
        :func:`~.tvc_path.period_average`, which does not, and whose
        integral diverges with the path's (the baseline changes slowly
        beside the covariate): a divergent one gives ``inf`` (or
        ``-inf``); one that converges is refused, as its sum over the
        periods is not computed.
        """
        from .tvc_path import (
            _TAIL_KNOTS,
            integrate_on,
            integrate_rate_to_infinity,
            period_average,
        )

        M = self.model
        params, center = self._tvc_theta(theta)
        aft = self._tvc_scales_time()
        what = "rate of ageing" if aft else "hazard"
        periodic = path.period is not None
        negative = [False]

        def rate(u: npt.NDArray, at: npt.NDArray | None = None) -> npt.NDArray:
            # At the times u, with the covariate read at the times at
            # (the same, or the phase in the period).
            u = np.asarray(u, dtype=float)
            zc = self._tvc_rows(
                params, path._values(u if at is None else at), center
            )
            if aft:
                f = self._tvc_rate(zc, params)
            else:
                with np.errstate(all="ignore"):
                    f = np.asarray(M.hf(u, zc, *params), dtype=float)
                f = np.broadcast_to(f.ravel(), u.shape)
            if np.any(f < 0):
                negative[0] = True
            return f

        def integrand(t: npt.NDArray) -> npt.NDArray:
            if periodic:
                return period_average(rate, path, t)
            return rate(t)

        def knots(t_max: float) -> npt.NDArray:
            # As for mean_tvc, up to _TAIL_KNOTS of them; none for the
            # average over a period, which is smooth.
            if periodic or path._n_breakpoints(t_max) > _TAIL_KNOTS:
                return np.empty(0)
            return path.breakpoints(t_max)

        if frozen is not None and "to_inf" in frozen:
            kept = frozen["to_inf"]
            if isinstance(kept, float):
                # Not finite at the fitted parameters: held.
                return kept, False, None
            return integrate_on(integrand, t_top, kept), negative[0], None

        zc = self._tvc_rows(
            params, path._values(np.array([t_top]), left=False), center
        )
        scale = max(self._tvc_time_scale(t_top, zc, params), t_top)
        reached: list = []
        short: list[tuple[float, str]] = []
        value, tail = integrate_rate_to_infinity(
            integrand,
            t_top,
            scale,
            self._tvc_rtol,
            knots,
            reached,
            unmarked=path._unmarked and not periodic,
            short=short,
        )
        if tail is not None:
            raise ValueError(
                f"x = inf: the {what} along this path is still falling at "
                f"t = {tail[0]:.4g} (it is {tail[1]:.4g} there), too slowly "
                "to tell whether its integral to infinity converges, so "
                "the cumulative hazard and survival at t = inf cannot be "
                "computed. Leave inf out of 'x' and ask for a large finite "
                "time instead."
            )
        if periodic and np.isfinite(value):
            raise ValueError(
                f"x = inf: the {what} along this periodic path dies away, "
                "so its integral to infinity converges, but its sum over "
                "the infinitely many periods is not computed, so the "
                "cumulative hazard and survival at t = inf cannot be "
                "given. Leave inf out of 'x' and ask for a large finite "
                "time instead."
            )
        if frozen is not None:
            frozen["to_inf"] = (
                np.unique(np.concatenate(reached))
                if np.isfinite(value)
                else float(value)
            )
        missed = short[0] if short and np.isfinite(value) else None
        return float(value), negative[0], missed

    def _tvc_path_below(
        self,
        path: Any,
        xe: npt.NDArray,
        missing: npt.NDArray,
        given: float | None,
        theta: tuple | None,
        frozen: dict | None,
    ) -> tuple:
        """
        The parts of the integral along ``path`` before 0, on a baseline
        defined below 0 (#957): ``G_x``, the hazard (for AFT, the ageing
        rate) integrated from each time ``xe`` before 0 up to 0 (0 for the
        others); ``G_g``, the same from ``given``; ``T``, for proportional
        hazards and odds without ``given``, the hazard integrated from
        ``-inf`` to 0 (0 otherwise, where it cancels); whether, for
        additive hazards, the hazard is negative between a time and 0;
        the quadrature's accuracy, as for :meth:`_hf_tvc`; and, where
        ``T`` stopped short of its target, its estimated error and the
        limit that stopped it (else ``None``).

        The part to a time before 0 is the panel quadrature of the part
        after 0 reflected (``s = -u``); the part from ``-inf`` the
        integral to infinity ``mean_tvc`` uses, reflected. It converges
        because the hazard of these baselines dies away below 0; along a
        path that grows without limit going back in time it may not, and
        is refused. Along a periodic path with more breakpoints than a
        stretch of that integral takes, the part from ``-inf`` is taken
        one period at a time instead (:meth:`_tvc_tail_by_periods`, #1664).
        """
        from .tvc_path import (
            _TAIL_FIRST,
            _TAIL_KNOTS,
            integrate_on,
            integrate_panels,
            integrate_to_infinity,
            mirrored,
            missed_target,
            path_mesh,
            sum_between,
        )

        n = xe.shape[0]
        s_x = np.where(~missing & (xe < 0), -xe, 0.0)
        s_g = -float(given) if given is not None and given < 0 else 0.0
        g_neg = s_g > 0
        points = s_x[s_x > 0]
        if g_neg:
            points = np.append(points, s_g)
        params, center = self._tvc_theta(theta)
        z0 = np.asarray(path._values(np.zeros(1), left=False), dtype=float)
        zc0 = self._tvc_rows(params, z0, center)
        scale = self._tvc_time_scale(0.0, zc0, params)
        mirror = mirrored(path)
        G_x, G_g = np.zeros(n), 0.0
        fell = np.zeros(n, dtype=bool)
        accuracy = None
        if points.size:
            base = self._path_panel_terms(path, theta)

            def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
                # The panel [a, b] of s is [-b, -a] of the path's time.
                return base(-b, -a)

            if frozen is not None and "below" in frozen:
                mesh, rounds = frozen["below"], 0
            else:
                mesh, rounds = (
                    path_mesh(mirror, np.unique(points), scale),
                    None,
                )
            res = integrate_panels(
                terms,
                mesh,
                self._tvc_rtol,
                max_rounds=rounds,
                rounding=self._tvc_rounding(theta),
            )
            if frozen is not None and "below" not in frozen:
                frozen["below"] = res["edges"]
            edges, value = res["edges"], res["value"]
            G_x = sum_between(edges, value, 0.0, s_x)
            if g_neg:
                G_g = float(sum_between(edges, value, 0.0, np.array([s_g]))[0])
            if self._is_additive():
                # A negative hazard between the time and 0 (#376).
                fell = sum_between(edges, res["flag"], 0.0, s_x, False) > 0
            accuracy = missed_target(res, 0.0, s_x, self._tvc_rtol, missing)
        T = 0.0
        short: list[tuple[float, str]] = []
        if self._tvc_from_minus_inf() and given is None:
            M = self.model

            def hazard(s: npt.NDArray) -> npt.NDArray:
                # The hazard at -s along the path.
                u = -np.asarray(s, dtype=float)
                with np.errstate(all="ignore"):
                    h = M.hf(
                        u,
                        self._tvc_rows(params, path._values(u), center),
                        *params,
                    )
                return np.broadcast_to(np.asarray(h, float).ravel(), u.shape)

            def knots(t_max: float) -> npt.NDArray:
                # Counted before they are built. More than twice the
                # stretch's limit up to t_max are more than the limit
                # within the stretch (each is 16 times the last), which
                # leaves them to refinement anyway.
                if mirror._n_breakpoints(t_max) > 2 * _TAIL_KNOTS:
                    return np.empty(0)
                return mirror.breakpoints(t_max)

            kept = (
                set() if frozen is None else {"tail", "periods"} & set(frozen)
            )
            refit = not kept
            if refit:
                fast = mirror.period is not None and (
                    mirror._n_breakpoints(scale * 2.0**_TAIL_FIRST)
                    > _TAIL_KNOTS
                )
            else:
                # The route the mesh was kept for.
                fast = "periods" in kept
            tail = None
            if fast:
                # A periodic path too fast for its breakpoints to be
                # panel edges (#1664): one period at a time.
                T, by_periods = self._tvc_tail_by_periods(
                    path, mirror, scale, theta, frozen
                )
                if by_periods is not None:
                    short.append(by_periods)
            elif frozen is not None and not refit:
                T = integrate_on(hazard, 0.0, frozen["tail"])
            else:
                reached: list = []
                T, tail = integrate_to_infinity(
                    hazard,
                    0.0,
                    scale,
                    self._tvc_rtol,
                    knots,
                    reached,
                    unmarked=path._unmarked,
                    short=short,
                )
                if frozen is not None and tail is None and np.isfinite(T):
                    frozen["tail"] = np.unique(np.concatenate(reached))
            if refit and (tail is not None or not np.isfinite(T)):
                raise ValueError(
                    "The hazard along this path does not die away "
                    "going back in time (it is still "
                    f"{tail[1] if tail else np.inf:.4g} at "
                    f"{-tail[0] if tail else -np.inf:g}), so its "
                    "integral from -inf does not converge: the model "
                    "would have every unit fail before any time. A "
                    "covariate that grows without limit going back in "
                    "time does this; give the path a limit before 0."
                )
        return G_x, G_g, T, fell, accuracy, short[0] if short else None

    def _tvc_tail_by_periods(
        self,
        path: Any,
        mirror: Any,
        scale: float,
        theta: tuple | None,
        frozen: dict | None,
    ) -> tuple[float, tuple[float, str] | None]:
        r"""
        The hazard integrated from ``-inf`` to 0 along a periodic path
        (``mirror`` is its reflection, :func:`.tvc_path.mirrored`), one
        period at a time (#1664), for a path that repeats too often for
        its breakpoints to be panel edges out to where the hazard dies
        away.

        In ``s = -u``, period ``j`` contributes
        :math:`F_j = \int_0^P h(-(jP + r) \mid Z(-r))\,dr`: one period's
        covariate pattern on the baseline shifted by ``jP`` (Cook and
        Lawless 2007, sections 2.2 and 6). The first ``J`` periods, and
        :math:`F_J, \dots, F_{J+5}`, are integrated by the panel
        quadrature on their breakpoints. The rest, :math:`\sum_{j \ge J}
        F_j`, is Gregory's formula (:func:`.tvc_path.gregory_sum`): the
        integral of :math:`F` over the shift, which is one period's
        cumulative hazard with the covariate frozen at each point,

        .. math::
            \frac{1}{P} \int_{JP}^{(J+1)P} H\bigl(-s \mid Z(-s)\bigr)\, ds ,

        and end corrections from the differences of the :math:`F_j`. Each
        difference is smaller than the last by the ratio of the period to
        the time over which the hazard changes, which is small here: the
        path is fast because its period is short against that time. Where
        the last correction is above the accuracy target, ``J`` grows,
        within the panel limit. Returns the integral, and, for the warning,
        the size of the last correction where that limit stopped it above
        the target, or the quadrature's estimated error where its own
        limits did, with the limit's name (else ``None``).

        Memory and work grow with the breakpoints in one period, not with
        the number of periods. ``frozen`` keeps ``J`` and both meshes, as
        :meth:`_hf_tvc` does, for ``cb_tvc``.
        """
        from .tvc_path import (
            _GREGORY,
            _NODES,
            _PANEL_CAP,
            _TAIL_KNOTS,
            gregory_sum,
            hidden_error,
            inside_ends,
            integrate_panels,
            path_mesh,
            sum_between,
        )

        M = self.model
        params, center = self._tvc_theta(theta)
        period = float(mirror.period)
        rtol = self._tvc_rtol
        base = self._path_panel_terms(path, theta)

        def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
            # The panel [a, b] of s is [-b, -a] of the path's time.
            return base(-b, -a)

        def cumulative(a: npt.NDArray, b: npt.NDArray) -> tuple:
            # H(-s | Z(-s)), the cumulative hazard with the covariate held
            # at its value at -s, at the Kronrod nodes of each panel.
            m = a.shape[0]
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            u = -(mid[:, None] + half[:, None] * _NODES[None, :]).ravel()

            def held(u: npt.NDArray) -> npt.NDArray:
                with np.errstate(all="ignore"):
                    H = M.Hf(
                        u,
                        self._tvc_rows(params, path._values(u), center),
                        *params,
                    )
                H = np.broadcast_to(np.asarray(H, float).ravel(), u.shape)
                return H.reshape(m, -1)

            H = held(u)
            out = np.zeros(m), H, np.abs(H), np.zeros(m, dtype=bool)
            if not path._unmarked:
                return out
            ends = held(-inside_ends(a, b).ravel())
            return *out, hidden_error(a, b, H, ends)

        # One period's breakpoints, its ends included.
        pattern = np.unique(np.concatenate([[0.0, period], mirror._knots]))
        per_period = pattern.size - 1
        k = len(_GREGORY)
        plan = None if frozen is None else frozen.get("periods")
        if plan is not None:
            J, rounds = plan["J"], 0
        else:
            J, rounds = max(16, _TAIL_KNOTS // per_period), None
        while True:
            ends = period * np.arange(J, J + k + 1)
            if plan is None:
                mesh = path_mesh(mirror, ends, scale)
                one = np.unique(np.concatenate([ends[0] + pattern, ends[:2]]))
                one = one[(one >= ends[0]) & (one <= ends[1])]
            else:
                mesh, one = plan["edges"], plan["period"]
            res = integrate_panels(terms, mesh, rtol, max_rounds=rounds)
            at = sum_between(res["edges"], res["value"], 0.0, ends)
            res_one = integrate_panels(
                cumulative, one, rtol, max_rounds=rounds
            )
            rest, err = gregory_sum(
                np.diff(at), float(np.sum(res_one["value"])) / period
            )
            T = float(at[0]) + rest
            # (on a kept plan the call that made it has said so)
            short = plan is None and err > rtol * abs(T)
            grown = (4 * J + k + 1) * per_period
            if not short or grown > _PANEL_CAP // 4:
                break
            J *= 4
        if frozen is not None and plan is None:
            frozen["periods"] = {
                "J": J,
                "edges": res["edges"],
                "period": res_one["edges"],
            }
        if short:
            return T, (err, "periods")
        if plan is None:
            # The first J periods' own quadrature
            io = int(np.searchsorted(res["edges"], ends[0]))
            left = float(np.sum(res["err"][:io]))
            if left > max(rtol * abs(T), float(np.sum(res["noise"][:io]))):
                return T, (left, res["limit"])
        return T, None

    def _aft_H0(
        self, psi: npt.NDArray, theta: tuple | None = None
    ) -> npt.NDArray:
        """The baseline cumulative hazard at accelerated ages ``psi``: the
        AFT baseline, or an accelerated life model's distribution at unit
        life (its life parameter set to ``L = 1``). (An age of 0 makes a
        log-time baseline evaluate log(0) = -inf on its way to the correct
        H = 0.)"""
        params = self._tvc_theta(theta)[0]
        dist = np.array(params[: self.k_dist], dtype=float)
        if self._is_accelerated_life():
            slot = self.model.param_map[self.model.life_parameter]
            dist[slot] = self.model.param_transform(1.0)
        with np.errstate(divide="ignore"):
            return np.asarray(
                self.model.Hf_dist(np.asarray(psi, dtype=float), *dist),
                dtype=float,
            ).ravel()

    def _path_panel_terms(self, path: Any, theta: tuple | None = None) -> Any:
        """
        The family's ``panel_terms(a, b)`` for
        :func:`~.tvc_path.integrate_panels`: on each panel ``[a, b]`` the
        exact increment with the covariate frozen at the panel's midpoint
        value ``zbar``, and at the 15 Kronrod nodes the correction
        integrand -- the hazard along the path less the hazard at ``zbar``
        (for AFT and accelerated life, the ageing rate ``phi(Z(u)) -
        phi(zbar)``) -- its size, for the rounding floor, and (for AH)
        whether the hazard is negative at a node. The correction is 0
        where the path is flat. Along a function of time the panels'
        :func:`~.tvc_path.hidden_error` follows, from the correction just
        inside each panel's ends (#1918).
        """
        from .tvc_path import _NODES, hidden_error, inside_ends

        M = self.model
        params, center = self._tvc_theta(theta)
        aft = self._tvc_scales_time()
        additive = self._is_additive()
        starts_at_0 = float(self.distribution.support[0]) >= 0

        def flat(values: Any, n: int) -> npt.NDArray:
            arr = np.asarray(values, dtype=float)
            if arr.size == 1 and n != 1:
                return np.full(n, float(arr.ravel()[0]))
            return arr.reshape(n)

        def terms(a: npt.NDArray, b: npt.NDArray) -> tuple:
            m, k = a.shape[0], _NODES.shape[0]
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            u = (mid[:, None] + half[:, None] * _NODES[None, :]).ravel()
            if path._unmarked:
                # The panels' ends too, after the nodes
                u = np.concatenate([u, inside_ends(a, b).ravel()])
            n = u.shape[0]
            zu = self._tvc_rows(params, path._values(u), center)
            # (the middle node is the midpoint)
            zbar = zu[k // 2 : m * k : k]
            zrep = np.repeat(zbar, k, axis=0)
            if path._unmarked:
                zrep = np.concatenate([zrep, np.repeat(zbar, 2, axis=0)])
            with np.errstate(all="ignore"):
                if aft:
                    along = self._tvc_rate(zu, params)
                    frozen = self._tvc_rate(zrep, params)
                    exact = self._tvc_rate(zbar, params) * (b - a)
                else:
                    along = flat(M.hf(u, zu, *params), n)
                    frozen = flat(M.hf(u, zrep, *params), n)
                    # The first panel of a baseline that starts at 0 has
                    # H(0) = 0 (a log-time baseline would say log(0)).
                    first = (a == 0) & starts_at_0
                    hi = flat(M.Hf(b, zbar, *params), m)
                    lo = flat(M.Hf(np.where(first, b, a), zbar, *params), m)
                    exact = hi - np.where(first, 0.0, lo)
                both = along - frozen
            g, ends = both[: m * k].reshape(m, k), both[m * k :]
            along = along[: m * k].reshape(m, k)
            scale = np.abs(along)
            if additive:
                flag = (along < 0).any(axis=1)
            else:
                flag = np.zeros(m, dtype=bool)
            if not path._unmarked:
                return exact, g, scale, flag
            hidden = hidden_error(a, b, g, ends.reshape(m, 2))
            return exact, g, scale, flag, hidden

        return terms

    def _tvc_rounding(self, theta: tuple | None = None) -> float:
        """The error in an additive hazard that is rounding beside the
        model's own hazard (``_ROUNDING_SHARE`` of one over the time the
        baseline's cumulative hazard takes to grow by 1); 0 for the other
        families, whose hazard does not come to 0 with the covariate."""
        from .tvc_path import _ROUNDING_SHARE

        if not self._is_additive():
            return 0.0
        params, _ = self._tvc_theta(theta)
        none = np.zeros((1, len(params) - self.k_dist))
        return _ROUNDING_SHARE / self._tvc_time_scale(0.0, none, params)

    def _tvc_hf_additive(
        self,
        xq: npt.NDArray,
        starts: npt.NDArray,
        ends: npt.NDArray,
        Zseg: npt.NDArray,
        falls: npt.NDArray | None = None,
        theta: tuple | None = None,
    ) -> npt.NDArray:
        """
        Cumulative hazard along a step path for the families whose hazard
        depends only on the time and the current covariate (PH, AH, PO):
        telescoping sum of the model's ``Hf`` increment on each segment, the
        last clipped at the query time.
        """
        params, center = self._tvc_theta(theta)
        support_lo = float(self.distribution.support[0])
        linear = self._tvc_linear(params, center, Zseg)
        if linear is not None:
            return self._tvc_hf_additive_batched(
                xq, starts, ends, linear, support_lo, falls
            )
        H = np.zeros(xq.shape[0], dtype=float)
        for i, (a, b, z) in enumerate(zip(starts, ends, Zseg)):
            zrow = self._tvc_rows(
                params, np.asarray(z, dtype=float).reshape(1, -1), center
            )
            # Query times before 0 fall in the first segment when the
            # baseline is defined there.
            upper = np.clip(xq, min(a, support_lo) if i == 0 else a, b)
            # A query time of 0 makes a log-time baseline (LogNormal,
            # LogLogistic) evaluate log(0) = -inf on its way to the correct
            # H = 0; that is not worth a warning.
            with np.errstate(divide="ignore"):
                hi = np.asarray(
                    self.model.Hf(upper, zrow, *params), dtype=float
                ).ravel()
                # The first segment runs from the bottom of the support,
                # where H = 0. Subtracting H(0, z) instead would, for a
                # baseline defined below zero (Normal, Gumbel, Logistic),
                # give the survival conditional on reaching 0, not sf(x, Z).
                if i == 0:
                    lo = np.zeros(1)
                else:
                    lo = np.asarray(
                        self.model.Hf(np.array([a]), zrow, *params),
                        dtype=float,
                    ).ravel()
            if falls is not None and self._is_additive():
                # A negative increment: the additive hazard fell in this
                # segment before the query time (#376).
                falls |= (hi - lo) < 0
            H = H + (hi - lo)
        return H

    def _tvc_linear(
        self, params: npt.NDArray, center: npt.NDArray | None, Zseg: Any
    ) -> tuple | None:
        """
        ``(eta, params_1)`` to evaluate every segment of a step path in
        one call of the model's ``Hf`` (or ``_phi``), where the model reads
        a covariate row only through its linear predictor
        ``eta = beta' (z - c)``: each segment's ``eta`` (an ``(n, 1)``
        column), and the parameters with the coefficients replaced by a
        single 1. ``Hf(x, eta, *params_1)`` is then ``Hf(x, z, *params)``
        number for number: ``eta`` is the dot product the model takes of
        that one row (the same call, row by row), and ``eta * 1`` is
        exact, where a dot product of all the rows at once could round
        differently from one row's. ``None`` for a model that reads the
        row otherwise (a covariate function of your own, an accelerated
        life model's life model), which is evaluated a segment at a time.
        """
        from ._fit_skeleton import LogLinearPhi
        from .accelerated_failure_time.aft_fitter import AFTFitter
        from .additive_hazards.additive_hazards_fitter import (
            AdditiveHazardsFitter,
        )
        from .proportional_hazards.proportional_hazards_fitter import (
            ProportionalHazardsFitter,
        )
        from .proportional_odds.proportional_odds_fitter import (
            ProportionalOddsFitter,
        )

        model = self.model
        kind = type(model)
        if kind.Hf is ProportionalHazardsFitter.Hf:
            linear = (
                getattr(model, "phi", None) is LogLinearPhi.phi
                and kind._scaled is ProportionalHazardsFitter._scaled
                and kind._log_phi is ProportionalHazardsFitter._log_phi
                and kind._phi_off is ProportionalHazardsFitter._phi_off
            )
        elif kind.Hf is ProportionalOddsFitter.Hf:
            linear = (
                kind.log_sf is ProportionalOddsFitter.log_sf
                and kind._phi is ProportionalOddsFitter._phi
            )
        elif kind.Hf is AdditiveHazardsFitter.Hf:
            linear = kind._beta_Z is AdditiveHazardsFitter._beta_Z
        elif kind.Hf is AFTFitter.Hf:
            linear = kind._phi is AFTFitter._phi
        else:
            linear = False
        if not linear or self._is_accelerated_life():
            return None
        params = np.asarray(params, dtype=float)
        rows = self._tvc_rows(
            params,
            np.asarray(Zseg, dtype=float).reshape(len(Zseg), -1),
            center,
        )
        beta = np.array(tuple(params[self.k_dist :]))
        if rows.shape[1] != beta.shape[0]:
            return None
        rows = np.ascontiguousarray(rows, dtype=float)
        eta = np.array(
            [np.dot(rows[k : k + 1], beta)[0] for k in range(rows.shape[0])],
            dtype=float,
        ).reshape(-1, 1)
        return eta, (*params[: self.k_dist], 1.0)

    def _tvc_hf_additive_batched(
        self,
        xq: npt.NDArray,
        starts: npt.NDArray,
        ends: npt.NDArray,
        linear: tuple,
        support_lo: float,
        falls: npt.NDArray | None,
    ) -> npt.NDArray:
        """:meth:`_tvc_hf_additive` with the model's ``Hf`` called once for
        every segment (see :meth:`_tvc_linear`); the segments' increments
        are then added in their order, as one at a time."""
        eta, params_1 = linear
        n_seg, n_q = len(starts), xq.shape[0]
        starts = np.asarray(starts, dtype=float)
        ends = np.asarray(ends, dtype=float)
        # Query times before 0 fall in the first segment when the baseline
        # is defined there.
        floors = starts.copy()
        floors[0] = min(starts[0], support_lo)
        upper = np.clip(xq[None, :], floors[:, None], ends[:, None])
        # One call: each segment's clipped query times, then the starts of
        # the segments after the first (the first runs from the bottom of
        # the support, where H = 0).
        at = np.concatenate([upper.ravel(), starts[1:]])
        rows = np.concatenate([np.repeat(eta, n_q, axis=0), eta[1:]], axis=0)
        with np.errstate(divide="ignore"):
            values = np.asarray(
                self.model.Hf(at, rows, *params_1), dtype=float
            ).ravel()
        hi = values[: n_seg * n_q].reshape(n_seg, n_q)
        lo = values[n_seg * n_q :]
        H = np.zeros(n_q, dtype=float)
        additive = falls is not None and self._is_additive()
        for i in range(n_seg):
            step = hi[i] - (np.zeros(1) if i == 0 else lo[i - 1 : i])
            if additive:
                # A negative increment: the additive hazard fell in this
                # segment before the query time (#376).
                falls |= step < 0
            H = H + step
        return H

    def _tvc_hf_from_zero(
        self,
        xq: npt.NDArray,
        starts: npt.NDArray,
        ends: npt.NDArray,
        Zseg: npt.NDArray,
        falls: npt.NDArray,
        theta: tuple | None = None,
    ) -> npt.NDArray:
        r"""
        Cumulative hazard along a step path for accelerated failure time
        and additive hazards on a baseline defined below 0, which measure
        the covariate's effect from 0 (#952): the accelerated age
        :math:`\psi(x) = \int_0^x \phi(Z(u))\, du` and the additive
        :math:`H(x) = H_0(x) + \int_0^x \beta' Z(u)\, du`, negative
        integrals for ``x < 0``. The segments cover 0 and every query
        time; on each, the model's own constant-covariate form gives the
        part between 0 and the query time (clipped to the segment).
        """
        params, center = self._tvc_theta(theta)
        aft = self._tvc_scales_time()
        total = np.zeros(xq.shape[0], dtype=float)
        H0 = None
        for a, b, z in zip(starts, ends, Zseg):
            zrow = self._tvc_rows(
                params, np.asarray(z, dtype=float).reshape(1, -1), center
            )
            # The part of this segment between 0 and each query time.
            at_x = np.clip(xq, a, b)
            at_0 = float(np.clip(0.0, a, b))
            if aft:
                rate = float(self._tvc_rate(zrow, params)[0])
                total = total + rate * (at_x - at_0)
                continue
            hi = np.maximum(at_x, at_0)
            lo = np.minimum(at_x, at_0)
            H_hi = np.asarray(self.model.Hf(hi, zrow, *params), float).ravel()
            H_lo = np.asarray(self.model.Hf(lo, zrow, *params), float).ravel()
            # A negative increment over the part covered: the hazard fell
            # there (#376).
            falls |= (H_hi - H_lo) < 0
            total = total + np.where(at_x >= at_0, 1.0, -1.0) * (H_hi - H_lo)
            if H0 is None and a <= 0.0 <= b:
                # H at 0, where the covariate's effect is 0.
                H0 = float(
                    np.ravel(self.model.Hf(np.zeros(1), zrow, *params))[0]
                )
        if aft:
            return self._aft_H0(total, theta)
        return total + (0.0 if H0 is None else H0)

    def _tvc_hf_aft(
        self,
        xq: npt.NDArray,
        starts: npt.NDArray,
        ends: npt.NDArray,
        Zseg: npt.NDArray,
        theta: tuple | None = None,
    ) -> npt.NDArray:
        r"""
        Cumulative hazard along a step path for accelerated failure time
        and accelerated life.

        The covariate rescales time by ``phi(z) = exp(beta'z)`` (for
        accelerated life ``1 / L(z)``), so each segment contributes
        ``phi(z) * (width)`` of *accelerated age*. The accumulated age
        ``psi(x)`` is then fed once through the baseline cumulative hazard
        ``H0`` (for accelerated life, the distribution at unit life). This
        is exact for a step covariate and reduces to ``Hf(x, Z)`` for a
        single constant segment.
        """
        params, center = self._tvc_theta(theta)
        psi = np.zeros(xq.shape[0], dtype=float)
        support_lo = float(self.distribution.support[0])
        linear = self._tvc_linear(params, center, Zseg)
        if linear is not None:
            # Every segment's rate in one call (see _tvc_linear).
            eta, params_1 = linear
            rates = self._tvc_rate(eta, np.asarray(params_1, dtype=float))
        for i, (a, b, z) in enumerate(zip(starts, ends, Zseg)):
            if linear is not None:
                rate = float(rates[i])
            else:
                zrow = self._tvc_rows(
                    params, np.asarray(z, dtype=float).reshape(1, -1), center
                )
                rate = float(self._tvc_rate(zrow, params)[0])
            # Query times before 0 fall in the first segment when the
            # baseline is defined there (a negative age, as sf(x, Z)).
            width = np.clip(xq, min(a, support_lo) if i == 0 else a, b) - a
            psi = psi + rate * width
        return self._aft_H0(psi, theta)

    @keeps_query_shape
    def sf_tvc(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
    ) -> npt.NDArray:
        r"""
        Survival for a covariate that follows a path ``Z(t)``: a step
        (piecewise-constant) schedule, or a continuously varying path.

        With a time-varying covariate the survival depends on the whole
        covariate path, not one fixed vector. This is exact along a step path
        for the proportional-hazards, additive-hazards, proportional-odds and
        accelerated-failure-time families: ``S(x) = exp(-H(x))`` with ``H`` the
        per-segment accumulation in :meth:`Hf_tvc` (a cumulative-hazard sum for
        PH/AH/PO, an accelerated-age sum fed through the baseline for AFT).
        Along a
        :class:`~surpyval.univariate.regression.tvc_path.CovariatePath` the
        same quantities are integrated by quadrature, to a relative error of
        about ``1e-10`` on ``H`` (see :meth:`Hf_tvc`). A constant path gives
        ``sf(x, Z)``. An accelerated life model follows cumulative exposure
        where its life parameter scales time, and raises
        a ``ValueError`` where it is a location (see :meth:`Hf_tvc`).
        :meth:`cb_tvc` bounds this survival and :meth:`mean_tvc` integrates
        it.

        Parameters
        ----------
        x : array_like
            Times at which to evaluate survival.
        Z : StepSchedule, CovariatePath or array_like
            The covariate path. A
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
            (built from change-points, intervals, a cyclic pattern, or a
            step-valued expression), a
            :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`
            (a covariate that changes continuously), or an array of
            per-segment covariate rows with ``xl`` giving the segment start
            times.
        xl : array_like, optional
            Segment start times, required only when ``Z`` is an array.
        given : float, optional
            If supplied, return the *conditional* survival given the item has
            survived to age ``given``:
            ``S(x | given) = exp(-(H(x) - H(given)))`` for ``x > given``,
            and 1 for ``x <= given`` (survival to those times is certain).
            Along a ``CovariatePath`` the hazard is integrated from
            ``given`` on, so nothing is subtracted. For proportional
            hazards and odds and additive hazards this depends on the
            covariate from ``given`` on only, so ``Z`` need only start by
            then (#962); for accelerated failure time and life the age
            reached by ``given`` depends on it before too. A ``nan``
            ``given`` gives ``nan``.

        Returns
        -------
        ndarray
            Survival at each ``x`` (conditional on ``given`` when supplied).

        Examples
        --------
        A proportional-odds model whose covariate switches from 0 to 1 at
        ``t = 6``: before the switch the survival is that of ``Z = 0``, after
        it the hazard is that of ``Z = 1``.

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPO
        >>> from surpyval.univariate.regression import StepSchedule
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(0.5 * Z[:, 0])
        >>> model = WeibullPO.fit(x, Z)
        >>> sched = StepSchedule.from_changepoints([0, 6], [[0.0], [1.0]])
        >>> model.sf_tvc([4, 8, 12], sched).round(4)
        array([0.7721, 0.5698, 0.4292])
        >>> model.sf([4, 8, 12], [[0]]).round(4)
        array([0.7721, 0.4937, 0.2809])

        Along a covariate ramped from 0 to 1 over the first 10 time units,
        and conditional on survival to 4:

        >>> from surpyval import CovariatePath
        >>> ramp = CovariatePath.from_points([0, 10], [0.0, 1.0])
        >>> model.sf_tvc([4, 8, 12], ramp).round(4)
        array([0.8195, 0.6331, 0.471 ])
        >>> model.sf_tvc([2, 4, 8, 12], ramp, given=4).round(4)
        array([1.    , 1.    , 0.7725, 0.5747])
        """
        self._tvc_check_age(given, "given")
        H, falls, accuracy, outside = self._hf_tvc_from(x, Z, xl, given)
        self._warn_tvc(H, falls, accuracy)
        self._warn_missed_change(x, H, Z, given, accuracy)
        if outside and not falls:
            self._warn_negative_hazard(1, 1)
        return np.exp(-H)

    def _edges_of_a_fall(
        self,
        steady: bool,
        start: float,
        zc: npt.NDArray,
        params: Any,
        below: bool = False,
    ) -> Any:
        """The panel edges over the fall of the survival past ``start`` at
        the one row ``zc``, for :meth:`mean_tvc`'s integral, where the
        lives are close together (``_knots_of_a_fall``): the panels' own
        edges, at powers of 2, can step over it. ``below``, those over the
        fall of ``F`` from 0 back. ``None`` for a wider fall, and along a
        path that is not ``steady`` (held at one row for good)."""
        from ._prediction import _knots_of_a_fall

        if not steady:
            return None

        def at_the_row(t: npt.NDArray) -> npt.NDArray:
            with np.errstate(all="ignore"):
                if below:
                    return _np.ravel(self.model.ff(-t, zc, *params))
                return _np.ravel(self.model.sf(t, zc, *params))

        return _knots_of_a_fall(at_the_row, start)

    def mean_tvc(
        self,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
    ) -> float:
        r"""
        The mean life along a covariate path ``Z(t)`` (a step schedule or
        a continuously varying path, as for :meth:`sf_tvc`), or, with
        ``given``, the mean *residual* life of a unit that has survived to
        that age along it.

        .. math::
            \text{mean} = \int_0^\infty S(t)\, dt, \qquad
            \text{mrl}(g) = \int_g^\infty S(t \mid g)\, dt .

        The outer integral is adaptive Gauss-Kronrod on panels graded
        geometrically from the start, and its nodes are simply more query
        times of :meth:`sf_tvc`: each round of refinement is one pass along
        the path, not an integral per node. A step schedule is integrated
        as the matching piecewise-constant path, whose survival is its step
        sum to rounding. For a baseline defined below zero (``Normal``,
        ``Gumbel``, ``Logistic``) the mean without ``given`` also takes off
        :math:`\int_{-\infty}^0 F(t)\, dt`, which depends on the covariate
        back to ``-inf``: it needs a schedule or path from ``-inf`` (#952,
        #957), for additive hazards a ``StepSchedule`` with one value
        before 0.

        A path can stop units from failing: a hazard that dies away (a
        stress driven to a level with no failures, an additive hazard
        driven to 0) leaves the survival levelling off above 0. A fraction
        of units then never fails and the mean is infinite: ``inf`` is
        returned, with a warning that gives the survival where the
        integration stopped, as a univariate model's ``mean()`` returns
        ``inf`` for a limited-failure population. The mean is infinite as
        well where the survival does fall to 0 but no faster than
        :math:`1 / t` (a log-logistic baseline with a shape of 1 or less),
        and the warning then says that. An additive hazard can
        also turn negative, and survival rise above 1 (#376): the mean is
        then infinite as well, or undefined (``nan``, with a warning)
        where the failure probability before time 0 grows without
        limit.

        Parameters
        ----------
        Z : StepSchedule, CovariatePath or array_like
            The covariate path, as for :meth:`sf_tvc`.
        xl : array_like, optional
            Segment start times, required only when ``Z`` is an array.
        given : float, optional
            An age survived to: the mean remaining life from it. ``Z``
            need only start by then, as for :meth:`sf_tvc`. A ``nan``
            ``given`` gives ``nan``.

        Returns
        -------
        float
            The mean (residual) life along the path.

        Examples
        --------
        At a constant covariate the mean of a Weibull proportional hazards
        model is that of a Weibull with scale
        :math:`\alpha e^{-\beta z / \gamma}` (shape :math:`\gamma`):

        >>> import numpy as np
        >>> from scipy.special import gamma
        >>> from surpyval import CovariatePath, StepSchedule, WeibullPH
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.uniform(0, 1, (200, 1))
        >>> x = 100 * rng.weibull(2, 200) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> alpha, shape, beta = model.params
        >>> exact = alpha * np.exp(-beta * 0.5 / shape) * gamma(1 + 1 / shape)
        >>> mean = model.mean_tvc(StepSchedule.constant([0.5]))
        >>> bool(np.isclose(mean, exact, rtol=1e-9))
        True

        Along a stress ramped from 0 to 1 over 50 hours the mean lies
        between those at the two ends, and a unit that has survived the
        ramp has less left:

        >>> ramp = CovariatePath.from_points([0, 50], [0.0, 1.0])
        >>> round(model.mean_tvc(ramp), 2)
        58.92
        >>> round(model.mean_tvc(StepSchedule.constant([0.0])), 2)
        101.32
        >>> round(model.mean_tvc(StepSchedule.constant([1.0])), 2)
        51.42
        >>> round(model.mean_tvc(ramp, given=50), 2)
        24.07
        """
        from .tvc_path import (
            _TAIL_KNOTS,
            CovariatePath,
            integrate_to_infinity,
            step_path,
        )

        self._check_tvc_evaluable()
        refuse_on_counts(
            self.distribution,
            "mean_tvc",
            "sum sf_tvc over the counts 0, 1, 2, ..., or use mean(Z) for a "
            "constant covariate.",
        )
        self._tvc_check_age(given, "given")
        g = None if given is None else float(given)
        Z, xl = self._tvc_given(Z, xl, g)
        path = self._to_schedule(Z, xl)
        if g is not None and np.isnan(g):
            return np.nan
        real_line = self._tvc_real_line()
        additive = self._is_additive()
        if real_line and g is None:
            # The mean takes off the area under F before 0, which depends
            # on the covariate back to -inf (#952, #957).
            name = self.distribution.name
            if path.start > -np.inf:
                raise ValueError(
                    f"The mean on a baseline defined below 0 ({name}) "
                    "depends on the covariate back to -inf, but it starts "
                    f"at {path.start:g}: give it from -inf (a "
                    "CovariatePath.from_callable, or a StepSchedule from "
                    "-inf), or ask for the mean residual life given an age "
                    "(given=...)."
                )
            if additive and (
                isinstance(path, CovariatePath) or path.edges[1] <= 0
            ):
                raise ValueError(
                    "The mean of an additive hazards model on a baseline "
                    f"defined below 0 ({name}) along a path that changes "
                    "before 0 is not provided: give a StepSchedule whose "
                    "value before 0 is the one in force at 0, or ask for "
                    "the mean residual life given an age (given=...)."
                )
        # On a baseline defined below 0 a schedule is summed exactly, from
        # -inf as needed; elsewhere it is integrated as the matching path.
        schedule = None
        steady = _held_for_good(path)
        if not isinstance(path, CovariatePath):
            if g is not None:
                self._tvc_reach(path, np.array([g]))
            if real_line:
                schedule = path
            path = step_path(path)
        origin = 0.0 if g is None else g
        # What the passes along the path warn of, gathered into one
        # warning each.
        seen = {"falls": 0, "points": 0, "missed": 0, "total": 0}
        worst: list = []
        # The times and cumulative hazards of the first pass, which says how
        # far to look for a brief change (``_warn_mean_missed_change``)
        first: list[tuple[npt.NDArray, npt.NDArray]] = []

        def H_along(t: npt.NDArray, given: float | None) -> tuple:
            t = np.asarray(t, dtype=float)
            if schedule is None:
                return self._tvc_hf_path(t, path, given)
            H, falls, _ = self._hf_tvc(t, schedule, None)
            if given is not None:
                H_g, f_g, _ = self._hf_tvc(np.array([given]), schedule, None)
                H, falls = H - H_g[0], falls + f_g
            return H, falls, None

        def sf_at(t: npt.NDArray) -> npt.NDArray:
            H, falls, accuracy = H_along(t, g)
            seen["falls"] += falls
            seen["points"] += H.size
            first.append((np.asarray(t, dtype=float), H))
            del first[1:]
            if accuracy is not None:
                seen["missed"] += accuracy[0]
                seen["total"] += accuracy[1]
                worst.append(accuracy[2:])
            with np.errstate(over="ignore"):
                # A falling additive hazard can send sf above 1 without
                # limit: the mean is then infinite (below).
                return np.exp(-H)

        params, center = self._tvc_theta(None)
        zc = self._tvc_rows(
            params,
            path._values(np.array([max(origin, 0.0)]), left=False),
            center,
        )
        scale = self._tvc_time_scale(origin, zc, params)

        def knots(t_max: float) -> npt.NDArray:
            # The path's kinks and jumps as outer panel edges, unless it
            # repeats too often for that to help.
            if path._n_breakpoints(t_max) > _TAIL_KNOTS:
                return np.empty(0)
            return path.breakpoints(t_max)

        value, tail = integrate_to_infinity(
            sf_at,
            origin,
            scale,
            self._tvc_rtol,
            self._edges_of_a_fall(steady, origin, zc, params) or knots,
            settled=np.inf,
        )
        if g is None and real_line:
            # Less the area under F before 0 along the path (for additive
            # hazards, where the value at 0 holds, checked above).

            def ff_below(t: npt.NDArray) -> npt.NDArray:
                if not additive:
                    H, falls, accuracy = H_along(-np.asarray(t, float), None)
                    seen["falls"] += falls
                    if accuracy is not None:
                        seen["missed"] += accuracy[0]
                        seen["total"] += accuracy[1]
                        worst.append(accuracy[2:])
                    return -np.expm1(-H)
                with np.errstate(all="ignore"):
                    F = np.asarray(
                        self.model.ff(-t, zc, *params), dtype=float
                    ).ravel()
                    # An additive model's support starts where H reaches
                    # 0: nothing has failed before it, so F is 0 there
                    # (#828). A hazard negative before 0 (beta'Z < 0) is
                    # outside the support, and leaves no mean.
                    H = np.ravel(self.model.Hf(-t, zc, *params))
                    h = np.ravel(self.model.hf(-t, zc, *params))
                if np.any((h < 0) & (H >= 0)):
                    seen["falls"] += 1
                return np.where(H < 0, 0.0, F)

            below, below_tail = integrate_to_infinity(
                ff_below,
                0.0,
                scale,
                self._tvc_rtol,
                self._edges_of_a_fall(steady, 0.0, zc, params, below=True),
            )
            value -= below
            if below_tail is not None:
                # F does not fall away before 0: an additive hazard that
                # is negative there (#376) makes it grow without limit.
                value = np.nan
        seen["falls"] += int(additive and self._starts_below_0(origin, zc))
        if seen["falls"]:
            # Somewhere along the path the model is outside its support
            # (nan there, #828): it is not a distribution, and has no mean.
            self._warn_negative_hazard(seen["falls"], seen["points"])
            return np.nan
        if seen["missed"]:
            from .tvc_path import warn_missed_target

            rel = max(w[0] for w in worst)
            limit = (
                "panels"
                if any(w[1] == "panels" for w in worst)
                else max(worst)[1]
            )
            warn_missed_target(
                seen["missed"],
                seen["total"],
                rel,
                limit,
                self._tvc_rtol,
            )
        said = bool(seen["missed"] or tail)
        self._warn_mean_missed_change(float(value), *first[0], path, g, said)
        if tail is not None:
            at, sf_end = tail
            before = sf_at(np.array([origin + (at - origin) / 16]))[0]
            life = "residual life" if g is not None else "life"
            warnings.warn(
                _infinite_mean_text(life, at, sf_end, before),
                stacklevel=caller_stacklevel(),
            )
            return np.inf
        if np.isnan(value):
            warnings.warn(
                "The mean is undefined: before time 0, where the "
                "covariate's value at 0 holds, the failure probability of "
                "this additive hazards model grows without limit (its "
                "hazard is negative there), so the area it takes off the "
                "mean does not converge; nan is returned. The mean "
                "residual life (given=) avoids the times before 0.",
                stacklevel=caller_stacklevel(),
            )
        return float(value)

    @keeps_query_shape
    def qf_tvc(
        self,
        p: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None = None,
        start: float | None = None,
    ) -> npt.NDArray:
        r"""
        The age by which a fraction ``p`` of units has failed along a
        covariate path ``Z(t)`` (a step schedule or a continuously varying
        path, as for :meth:`sf_tvc`); with ``start``, the age by which a
        fraction ``p`` of the units still working at ``start`` has failed.

        This is the inverse of :meth:`Hf_tvc`: the age :math:`x` past
        ``start`` at which the cumulative hazard from ``start`` reaches
        :math:`-\ln(1 - p)`,

        .. math::
            H(x \mid Z(\cdot)) - H(\text{start} \mid Z(\cdot)) = -\ln(1 - p),

        so that ``sf_tvc(qf_tvc(p, Z, start=a), Z, given=a)`` is ``1 - p``.
        With ``p`` drawn uniformly this draws a unit's life along the path
        (inverse-transform sampling), one call for any number of draws.

        Along a ``CovariatePath`` (or a step schedule, taken as the
        matching piecewise-constant path) the path is integrated once, on
        the adaptive quadrature panels :meth:`Hf_tvc` uses, out to where the
        cumulative hazard passes the largest target; each value is then
        found inside its own panel, where the cumulative hazard is
        monotone, without integrating from 0 again. Each age is solved in
        ``x`` to a few ulps (a bracketed root with Brent's tolerance, and
        no tolerance on ``H``), so the cumulative hazard there meets the
        target to :meth:`Hf_tvc`'s own accuracy: the quadrature's, a
        relative error of about ``1e-10`` of ``H`` from 0, and one
        ``RuntimeWarning`` says if that is not reached. No float ``x``
        does better than one ulp of ``x`` times the hazard there, which
        can be the larger where the hazard is steep; and with ``start``,
        where ``H`` past it is a difference (a time-scaling family, or a
        baseline defined below 0), a target far below ``H(start)`` is met
        to the rounding of ``H(start)``, not of the target. Additive
        hazards, a time-scaling family on a repeating path, and a baseline
        defined below 0 without a ``start`` at or after 0 are solved by
        repeated calls to :meth:`Hf_tvc` instead (to the same accuracy,
        more slowly); for additive hazards, whose hazard can be negative,
        the answer is the first age at which the target is reached. From
        ``-inf`` on such a baseline an additive model's ``H`` is below 0
        (outside its support, ``nan``) until it starts to rise from 0,
        and the answers are found after that, with no warning; one is
        ``nan``, with the warning, only where ``H`` jumps from ``nan`` to
        above the target, past a hazard that fell.

        Where the hazard along the path dies away, so the survival levels
        off above ``1 - p``, that fraction never fails and the answer is
        ``inf`` (as a limited-failure population's quantile is).

        Parameters
        ----------
        p : array_like
            Failure probabilities in ``[0, 1]`` (``0`` gives ``start``, ``1``
            gives ``inf``; ``nan`` gives ``nan``).
        Z : StepSchedule, CovariatePath or array_like
            The covariate path, as for :meth:`sf_tvc`.
        xl : array_like, optional
            Segment start times, required only when ``Z`` is an array.
        start : float, optional
            An age survived to, as ``given`` in :meth:`sf_tvc`: the
            quantile of the remaining life's end, an age past ``start``.
            Without it the life is measured from 0 (for a baseline defined
            below 0, from ``-inf``).

        Returns
        -------
        ndarray
            The age at each ``p``.

        Examples
        --------
        An exponential proportional hazards model along a stress that
        climbs as ``Z(t) = 0.1 t`` has
        :math:`H(t) = \lambda (e^{0.1 \beta t} - 1) / (0.1 \beta)`, which
        inverts in closed form:

        >>> import numpy as np
        >>> from surpyval import CovariatePath, ExponentialPH
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.uniform(0, 2, (300, 1))
        >>> x = rng.exponential(10 * np.exp(-0.7 * Z[:, 0]))
        >>> model = ExponentialPH.fit(x, Z)
        >>> lam, beta = model.params
        >>> ramp = CovariatePath.from_callable(lambda t: 0.1 * t)
        >>> p = np.array([0.1, 0.5, 0.9])
        >>> t = model.qf_tvc(p, ramp)
        >>> exact = np.log1p(-np.log1p(-p) * 0.1 * beta / lam) / (0.1 * beta)
        >>> bool(np.allclose(t, exact, rtol=1e-9, atol=0))
        True

        A unit that has survived to 4 along the ramp:

        >>> t4 = model.qf_tvc(p, ramp, start=4.0)
        >>> bool(np.allclose(model.sf_tvc(t4, ramp, given=4.0), 1 - p))
        True
        """
        from .tvc_path import CovariatePath, step_path

        self._check_tvc_evaluable()
        refuse_on_counts(
            self.distribution,
            "qf_tvc",
            "read the first count at which 1 - sf_tvc reaches p, or use "
            "qf(p, Z) for a constant covariate.",
        )
        pq = np.atleast_1d(np.asarray(p, dtype=float))
        known = ~np.isnan(pq)
        if np.any((pq[known] < 0) | (pq[known] > 1)):
            raise ValueError(
                "p must be a failure probability in [0, 1]; got values "
                "from {:g} to {:g}.".format(
                    float(np.min(pq[known])), float(np.max(pq[known]))
                )
            )
        self._tvc_check_age(start, "start")
        g = None if start is None else float(start)
        if g is not None and np.isnan(g):
            self._to_schedule(Z, xl)
            return np.full(pq.shape, np.nan)
        Zg, xlg = self._tvc_given(Z, xl, g)
        path = self._to_schedule(Zg, xlg)
        real_line = self._tvc_real_line()
        origin = g if g is not None else (-np.inf if real_line else 0.0)
        out = np.full(pq.shape, np.nan)
        out[known & (pq == 0)] = origin
        out[known & (pq == 1)] = np.inf
        solve = known & (pq > 0) & (pq < 1)
        if not solve.any():
            return out
        target = -np.log1p(-pq[solve])
        aft = self._tvc_scales_time()
        panels = (
            not self._is_additive()
            and (g is not None and g >= 0 or not real_line)
            and not (aft and path.period is not None)
        )
        if panels:
            if not isinstance(path, CovariatePath):
                path = step_path(path)
            out[solve] = self._qf_tvc_panels(target, path, max(origin, 0.0))
        else:
            out[solve] = self._qf_tvc_calls(target, Z, xl, g, path)
        self._warn_missed_change(out[solve], target, path, g)
        return out

    def _qf_tvc_horizon(
        self, path: Any, origin: float
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """The model's time scale at ``origin`` (a first horizon) and the
        path's value there, centred, and the model's parameters."""
        params, center = self._tvc_theta(None)
        zc = self._tvc_rows(
            params, path._values(np.array([origin]), left=False), center
        )
        return self._tvc_time_scale(origin, zc, params), zc, params

    def _qf_tvc_panels(
        self, target: npt.NDArray, path: Any, origin: float
    ) -> npt.NDArray:
        """The ages past ``origin`` (at or after 0) at which the cumulative
        hazard along ``path`` from ``origin`` reaches ``target``, found
        panel by panel (see :meth:`qf_tvc`)."""
        from ._tvc_inverse import bracketed_root, inverse_cubic
        from .tvc_path import (
            _evaluate_panels,
            integrate_panels,
            missed_target,
            path_mesh,
            sum_between,
        )

        aft = self._tvc_scales_time()
        scale, _, _ = self._qf_tvc_horizon(path, origin)
        terms = self._path_panel_terms(path)
        rtol = self._tvc_rtol
        top = float(np.max(target))
        # Out to where H from the origin passes the largest target, a
        # factor of 2^6 further each time; past 2^200 time scales the
        # hazard has died away.
        reach = 4.0 * scale
        while True:
            horizon = origin + reach
            points = np.unique(np.array([origin, horizon]))
            points = points[points > 0]
            res = integrate_panels(terms, path_mesh(path, points, scale), rtol)
            edges, value = res["edges"], res["value"]
            io = int(np.searchsorted(edges, origin))
            after = edges[io:]
            # The integral from 0 to each edge from the origin on (the
            # accelerated age for a family that scales time), and H from
            # the origin there.
            I_edge = sum_between(edges, value, 0.0, after)
            if aft:
                H0_origin = self._aft_H0(np.array([I_edge[0]]))[0]
                H_edge = self._aft_H0(I_edge) - H0_origin
            else:
                H_edge = sum_between(edges, value, origin, after)
            if H_edge[-1] >= top or reach > scale * 2.0**200:
                break
            reach *= 64.0
        out = np.full(target.shape, np.inf)
        # The first edge at which H reaches each target (H is monotone).
        H_run = _np.maximum.accumulate(np.nan_to_num(H_edge, nan=-np.inf))
        j = np.searchsorted(H_run, target, side="left")
        found = j < after.size
        if not found.any():
            return out
        jf = j[found]
        # The panel ending at that edge, [a, b].
        jf = np.maximum(jf, 1)
        a, b = after[jf - 1], after[jf]
        base_I, base_H = I_edge[jf - 1], H_edge[jf - 1]
        tgt = target[found]

        def H_in(x: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
            # H from the origin at x, within the panel [a, x].
            part = _evaluate_panels(terms, a[rows], x)[0]
            if aft:
                return self._aft_H0(base_I[rows] + part) - H0_origin
            return base_H[rows] + part

        def residual(x: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
            return H_in(x, rows) - tgt[rows]

        # H at a grid of points across each panel, in one pass: a narrow
        # bracket, and a first guess inside it good enough that one more
        # pass usually confirms it (finer for a few values, where the
        # passes, not their size, are the cost).
        n_sub = int(np.clip(2048 // a.size, 16, 128))
        frac = np.arange(1, n_sub) / n_sub
        xs = a[:, None] + (b - a)[:, None] * frac[None, :]
        rows = np.repeat(np.arange(a.size), n_sub - 1)
        Hs = H_in(xs.ravel(), rows).reshape(xs.shape)
        xs = np.column_stack([a, xs, b])
        Hs = np.column_stack([base_H, Hs, H_edge[jf]])
        Hs_run = _np.maximum.accumulate(np.nan_to_num(Hs, nan=-np.inf), axis=1)
        k = np.clip((Hs_run < tgt[:, None]).sum(axis=1), 1, n_sub)
        idx = np.arange(a.size)
        lo, hi = xs[idx, k - 1], xs[idx, k]
        x0 = inverse_cubic(xs, Hs_run, k, tgt)
        x = bracketed_root(
            residual,
            lo,
            hi,
            Hs[idx, k - 1] - tgt,
            Hs[idx, k] - tgt,
            x0=x0,
        )
        out[found] = x
        # The quadrature's accuracy at the panels the values sit in.
        accuracy = missed_target(
            res, origin, b, rtol, np.zeros(b.shape, dtype=bool)
        )
        self._warn_tvc(out, 0, accuracy)
        return out

    def _qf_tvc_calls(
        self,
        target: npt.NDArray,
        Z: Any,
        xl: npt.ArrayLike | None,
        g: float | None,
        path: Any,
    ) -> npt.NDArray:
        """As :meth:`_qf_tvc_panels`, by repeated calls to
        :meth:`_hf_tvc_from`: a bracket on a geometric grid of ages, then
        the same bracketed solver (see :meth:`qf_tvc`)."""
        from ._tvc_inverse import bracketed_root

        real_line = self._tvc_real_line()
        origin = 0.0 if g is None else g
        from .tvc_path import CovariatePath, step_path

        # Along a CovariatePath an additive model's negative-hazard flag
        # accumulates from 0, so H is nan from its first fall on; a step
        # schedule flags only within the segment the time falls in.
        accumulates = isinstance(path, CovariatePath)
        if not accumulates:
            path = step_path(path)
        scale, _, _ = self._qf_tvc_horizon(path, max(origin, path.start, 0.0))
        steps = scale * 2.0 ** np.arange(-60.0, 201.0)
        state: dict[str, Any] = {"falls": [], "accuracy": None}

        def H_at(x: npt.NDArray) -> npt.NDArray:
            H, falls, accuracy, outside = self._hf_tvc_from(x, Z, xl, g)
            # One covariate row is asked about: the ages at which it falls
            # (all of them when the age given is outside the support).
            if outside:
                state["falls"].append(np.asarray(x, dtype=float))
            elif falls:
                state["falls"].append(np.asarray(x)[np.isnan(H)])
            if accuracy is not None:
                state["accuracy"] = accuracy
            return H

        # The bracket doubles outward from the origin until it holds every
        # target (bracket expansion), so the path is integrated no further
        # than the answer needs, not to 2^200 time scales either way, where
        # a periodic path has more panels than memory holds (#1627): up
        # until H reaches the largest target, and, from -inf on a real
        # line, down until it is below the smallest or the path starts.
        grid = np.array([origin])
        H_grid = H_at(grid)

        def reached(H: npt.NDArray) -> float:
            return float(np.max(np.nan_to_num(H, nan=-np.inf)))

        if g is None and real_line:
            down = origin - steps
            if path.start > -np.inf:
                # Down to where the path starts, at the furthest.
                down = np.append(down[down > path.start], path.start)
            for t in down:
                if reached(H_grid[:1]) < np.min(target):
                    break
                grid = np.insert(grid, 0, t)
                H_grid = np.insert(H_grid, 0, H_at(np.array([t])))
        # Up from the origin, geometrically, and from where the baseline's
        # support starts if that is later (H is flat until then, so the
        # origin's grid alone can step over all of the rise before a fall
        # of the path), with the path's knots from there: one repetition
        # of them for a path that repeats.
        base = max(origin, float(self.distribution.support[0]))
        knots_to = np.inf if path.period is None else base + path.period
        up_grid = np.unique(
            np.concatenate(
                [
                    origin + steps,
                    base + steps,
                    path._edges_between(base, knots_to)[:-1],
                ]
            )
        )
        for t in up_grid[up_grid > origin]:
            if reached(H_grid) >= np.max(target):
                break
            grid = np.append(grid, t)
            H_grid = np.append(H_grid, H_at(np.array([t])))
            if accumulates and self._is_additive() and np.isnan(H_grid[-1]):
                # An additive hazard has gone negative along the path: H
                # is nan from there on, so no later age reaches a target.
                break
        # An additive hazard can fall to 0 between two ages of the grid, and
        # all of the rise of H before it be stepped over.
        grid, H_grid = self._qf_tvc_rise_ends(
            grid,
            H_grid,
            path,
            accumulates,
            max(origin, 0.0),
            target,
            H_at,
            state,
        )
        out = np.full(target.shape, np.inf)
        unfound = 0
        if np.isnan(H_grid).all():
            out[:] = np.nan
        else:
            H_run = _np.maximum.accumulate(np.nan_to_num(H_grid, nan=-np.inf))
            j = np.searchsorted(H_run, target, side="left")
            found = (j < grid.size) & (j > 0)
            if np.any(j == 0):
                # Reached before the earliest age the path covers.
                raise ValueError(
                    "A fraction p = {:.4g} of units has failed by t = {:g}, "
                    "where this path starts: the age asked for is earlier, "
                    "and depends on the covariate before then. Give the "
                    "path from earlier (from -inf, e.g. "
                    "CovariatePath.from_callable), or ask from an age "
                    "(start=...).".format(
                        float(-np.expm1(-np.min(target))), float(grid[0])
                    )
                )
            if found.any():
                jf = j[found]
                tgt = target[found]
                a, b = grid[jf - 1], grid[jf]
                H_a, H_b = H_grid[jf - 1], H_grid[jf]
                # A left end outside the support (H nan: on a real line
                # from -inf, H is below 0 until it starts to rise): step
                # left from the first finite age, b, until H is below the
                # target, halving the step each time it lands outside the
                # support again. It is not found where H jumps from nan
                # to above the target (a hazard that fell): nan.
                outside = np.isnan(H_a)
                lo = a.copy()
                for _ in range(_LEFT_END_STEPS):
                    rows = np.flatnonzero(outside)
                    mid = 0.5 * (lo[rows] + b[rows])
                    keep = (mid > lo[rows]) & (mid < b[rows])
                    rows, mid = rows[keep], mid[keep]
                    if rows.size == 0:
                        break
                    H_mid = H_at(mid)
                    inside = ~np.isnan(H_mid)
                    left = inside & (H_mid < tgt[rows])
                    right = inside & ~left
                    a[rows[left]], H_a[rows[left]] = mid[left], H_mid[left]
                    b[rows[right]], H_b[rows[right]] = mid[right], H_mid[right]
                    lo[rows[~inside]] = mid[~inside]
                    outside[rows[left]] = False
                solved = ~np.isnan(H_a)
                unfound = int(np.sum(~solved))
                st, ts = np.flatnonzero(solved), tgt[solved]

                def residual(x: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
                    return H_at(x) - ts[rows]

                ages = np.full(tgt.shape, np.nan)
                if st.size:
                    ages[st] = bracketed_root(
                        residual, a[st], b[st], H_a[st] - ts, H_b[st] - ts
                    )
                out[found] = ages
        fell = np.concatenate([np.zeros(0), *state["falls"]])
        if g is None and real_line and fell.size:
            # From -inf, H is nan before it starts to rise from 0: ages
            # before the first with a finite H are outside the support,
            # not where a hazard fell.
            finite = grid[~np.isnan(H_grid)]
            if finite.size:
                fell = fell[fell > finite.min()]
        if fell.size or unfound:
            self._warn_negative_hazard(1, 1)
        self._warn_tvc(out, 0, state["accuracy"])
        return out

    def _qf_tvc_rise_ends(
        self,
        grid: npt.NDArray,
        H_grid: npt.NDArray,
        path: Any,
        accumulates: bool,
        first: float,
        target: npt.NDArray,
        H_at: Any,
        state: dict[str, Any],
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The ages ``grid`` of :meth:`_qf_tvc_calls` and the cumulative
        hazards there, with the ages added at which an additive hazard
        falls to 0 between two of them, where the cumulative hazard stops
        rising: those that reach a target which neither of the two does.
        Where one reaches every target, the ages tried past it are no part
        of the answers, and are left out of ``state["falls"]``. No other
        family's hazard falls below 0: its grid is returned as it is.

        The grid holds the path's knots, so between two of its ages the
        path is one segment (past the first repetition of a path that
        repeats, it may be more). Along a ``CovariatePath``
        (``accumulates``) H is ``nan`` past the first fall, so only the
        first zero of the hazard counts; along a step schedule each one
        can."""
        if not self._is_additive():
            return grid, H_grid
        params, center = self._tvc_theta(None)

        def h(t: npt.NDArray, left: bool) -> npt.NDArray:
            # The hazard along the path, before (``left``) or after a jump
            zc = self._tvc_rows(params, path._values(t, left=left), center)
            with np.errstate(all="ignore"):
                out = np.asarray(self.model.hf(t, zc, *params), dtype=float)
            return np.broadcast_to(out.ravel(), t.shape)

        def negative(t: float) -> bool:
            return bool(h(np.array([t]), True)[0] < 0)

        top = float(np.max(target))
        after = h(grid[:-1], False)
        before = h(grid[1:], True)
        falls = (before < 0) | (accumulates & np.isnan(H_grid[1:]))
        falls &= (after >= 0) & (grid[:-1] >= first)
        falls &= ~np.isnan(H_grid[:-1])
        ends: list[tuple[int, float, float]] = []
        run = _np.maximum.accumulate(np.nan_to_num(H_grid, nan=-np.inf))
        for i in np.flatnonzero(falls):
            if run[i] >= top:
                break
            found = _rise_end(
                float(grid[i]), float(grid[i + 1]), negative, H_at, accumulates
            )
            if found is not None:
                t, H = found
                passed = max(run[i], np.nan_to_num(H_grid[i + 1], nan=-np.inf))
                if np.any((target > passed) & (target <= H)):
                    ends.append((int(i) + 1, t, H))
                    if H >= top:
                        state["falls"] = [f[f <= t] for f in state["falls"]]
                        break
            if accumulates:
                break
        if ends:
            at, ages, H_ends = zip(*ends)
            grid = np.insert(grid, at, ages)
            H_grid = np.insert(H_grid, at, H_ends)
        return grid, H_grid

    def _tvc_time_scale(
        self, origin: float, zc: npt.NDArray, params: npt.NDArray
    ) -> float:
        """A time scale for the integral to infinity from ``origin``: how
        long the cumulative hazard takes to grow by 1 with the covariate
        held at ``zc`` (a power of 2; 1 where it never does)."""
        u = 2.0 ** np.arange(-60, 61)
        with np.errstate(all="ignore"):
            t = np.append(origin + u, origin)
            H = np.asarray(self.model.Hf(t, zc, *params), dtype=float)
            H = np.broadcast_to(H.ravel(), t.shape)
            grown = H[:-1] - H[-1]
        ok = np.isfinite(grown) & (grown >= 1.0)
        return float(u[np.argmax(ok)]) if ok.any() else 1.0

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb_tvc(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the survival, failure probability or
        cumulative hazard along a covariate path ``Z(t)``: a step schedule
        or a continuously varying path, as for :meth:`sf_tvc`.

        The bounds are those of :meth:`cb`, carried along the path. With
        ``method="wald"`` (the default), a Wald bound on the baseline
        family's probability-plot scale, formed from the cumulative hazard
        of :meth:`Hf_tvc`, its standard error propagated from the fitted
        parameter covariance by the delta method. With ``method="lr"``,
        the likelihood-ratio bound of :meth:`cb`: at each ``x`` the extreme
        of the function along the path over the likelihood region of all
        the parameters (#617), about a second a time where the Wald bound
        takes milliseconds; it needs the data the model was fitted to.
        With ``method="bootstrap"``, the percentile interval, and with
        ``method="bca"`` the BCa interval (each as for :meth:`cb`), over
        the case bootstrap refits of :meth:`cb` (with the same ``n_boot``
        and integer ``random_state`` it reuses them); not for
        a model fitted to time-varying covariates, whose resamples would
        need each subject's covariate path.
        Either way ``ff`` and ``Hf`` follow from the same bound, so the
        three agree with each other, and a constant path gives :meth:`cb`
        with the same ``method``.

        Along a
        :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`
        the integral is taken on a quadrature mesh adapted at the fitted
        parameters and then held fixed, so the function differentiated (or
        searched) is smooth in the parameters. The Wald bound's cost is
        ``2k + 1`` evaluations along the path for ``k`` parameters.

        With ``given`` the bounds are on the conditional survival
        :math:`S(x \mid \text{survived to } g)` of :meth:`sf_tvc`: 1, with
        no width, at and before ``given``.

        Parameters
        ----------
        x : array_like
            Times at which to bound the function.
        Z : StepSchedule, CovariatePath or array_like
            The covariate path, as for :meth:`sf_tvc`.
        xl : array_like, optional
            Segment start times, required only when ``Z`` is an array.
        given : float, optional
            Condition on survival to this age, as for :meth:`sf_tvc`. A
            ``nan`` ``given`` gives ``nan``.
        on : {'sf', 'ff', 'Hf'}, optional
            The function to bound (``'R'`` and ``'F'`` are accepted for
            ``'sf'`` and ``'ff'``). Default ``'sf'``. The hazard and the
            density along a path are not bounded.
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default), ``'lr'``, ``'bootstrap'`` or
            ``'bca'``, as above and as for :meth:`cb` (``'lr'`` also as
            ``'likelihood'``, ``'likelihood-ratio'`` or ``'profile'``).
        n_boot : int, optional
            The number of bootstrap refits (``method='bootstrap'`` or
            ``'bca'`` only). Default 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap (``method='bootstrap'`` or
            ``'bca'`` only), as for :meth:`cb`.

        Returns
        -------
        numpy array
            The confidence bound(s) on ``on`` at each ``x``: the query's
            shape, with ``[lower, upper]`` on a last axis for two-sided
            bounds.

        Examples
        --------
        A proportional hazards model along a stress ramped from 0 to 1 over
        50 hours:

        >>> import numpy as np
        >>> from surpyval import CovariatePath, WeibullPH
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.uniform(0, 1, (200, 1))
        >>> x = 100 * rng.weibull(2, 200) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> ramp = CovariatePath.from_points([0, 50], [0.0, 1.0])
        >>> model.sf_tvc([40, 80], ramp).round(4)
        array([0.771 , 0.1911])
        >>> model.cb_tvc([40, 80], ramp).round(4)
        array([[0.7243, 0.8109],
               [0.1256, 0.267 ]])

        A constant path gives the ordinary bounds:

        >>> flat = CovariatePath.from_points([0], [0.5])
        >>> bool(np.allclose(model.cb_tvc([40, 80], flat),
        ...                  model.cb(np.array([40, 80]), [0.5])))
        True
        """
        check_alpha_ci(alpha_ci)
        from ._bootstrap import bound_method, function_bounds, tvc_refits
        from ._likelihood_ratio import (
            cb_tvc_lr,
            lr_search,
            warn_on_the_boundary,
        )
        from .tvc_path import CovariatePath

        method = bound_method(self, "cb_tvc", method, bca=True)
        lr = method == "lr"
        self._check_inference()
        check_option(
            "on",
            on,
            ("sf", "R", "ff", "F", "Hf"),
            "cb_tvc bounds the survival, failure probability and cumulative "
            "hazard along a path, not the hazard or the density.",
        )
        check_option("bound", bound, BOUNDS)
        self._check_tvc_evaluable()
        warn_past_tested(alpha_ci, method)
        xq: npt.NDArray = np.atleast_1d(np.asarray(x, dtype=float))
        shape = xq.shape + ((2,) if bound == "two-sided" else ())
        self._tvc_check_age(given, "given")
        g = None if given is None else float(given)
        if (g is not None and np.isnan(g)) or xq.size == 0:
            # A missing conditioning age: nothing is known (as sf_tvc).
            self._to_schedule(Z, xl)
            return np.full(shape, np.nan)
        Z, xl = self._tvc_given(Z, xl, g)
        on_path = isinstance(Z, CovariatePath)
        # In the parameterisation of the centred fit when there is one, as
        # for cb (#463).
        if lr:
            search = lr_search(self, reported=False)
            params, center = search.params, search.center
        elif method in ("bootstrap", "bca"):
            # The refits are of the model's own parameters, each with the
            # covariate point of its baseline.
            fits = tvc_refits(self, n_boot, random_state)
            params, center = self._eval_params(), self.center
        else:
            params, center, cov = self._inference_state()
        # The path's mesh, adapted at the fitted parameters and then held.
        frozen: dict = {}

        def H_of(p: npt.NDArray, at: Any = None) -> npt.NDArray:
            theta = (p, center if at is None else at)
            if on_path or g is None:
                H = self._hf_tvc(xq, Z, xl, g, theta, frozen)[0]
            else:
                H = (
                    self._hf_tvc(xq, Z, xl, None, theta)[0]
                    - self._hf_tvc(g, Z, xl, None, theta)[0]
                )
            if g is not None:
                # Survival to x <= g is certain (as sf_tvc, #523).
                H = np.where(xq <= g, 0.0, H)
            return H

        # The estimate first: it adapts the mesh, and gives sf_tvc's
        # warnings (a falling additive hazard, a missed target).
        H, falls, accuracy = self._hf_tvc(
            xq, Z, xl, g if on_path else None, (params, center), frozen
        )
        self._warn_tvc(H, falls, accuracy)
        self._warn_missed_change(
            xq, H, Z, g if on_path else None, accuracy, (params, center)
        )
        if lr:
            steps, exact = self._tvc_steps(xq, Z, xl, g, center)

            def H_exactly(p: npt.NDArray) -> npt.NDArray:
                """(on a mesh of its own)"""
                return self._hf_tvc(xq, Z, xl, g, (p, center), {})[0]

            found = cb_tvc_lr(
                search,
                xq,
                H_of,
                H_of(params),
                on,
                alpha_ci,
                bound,
                g,
                steps,
                None if exact else H_exactly,
            )
            warn_on_the_boundary(self, found)
            return found
        if method in ("bootstrap", "bca"):
            on = {"R": "sf", "F": "ff"}.get(on, on)
            return function_bounds(
                self, fits, H_of, on, alpha_ci, bound, method
            )
        out = self._sf_bounds(
            H_of,
            lambda p: np.exp(-H_of(p)),
            params,
            cov,
            xq.shape,
            on,
            alpha_ci,
            bound,
        )
        if self._is_additive():
            from .additive_hazards._path_support import warn_path_past_support

            warn_path_past_support(
                self,
                xq,
                Z,
                xl,
                g,
                frozen.get("edges"),
                out,
                params,
                center,
                cov,
                alpha_ci,
                bound,
            )
        return out


def _rise_end(
    lo: float,
    hi: float,
    negative: Any,
    H_at: Any,
    first_only: bool,
) -> tuple[float, float] | None:
    """The age in ``(lo, hi)`` at which an additive hazard, not negative
    at ``lo``, first falls to 0, and the cumulative hazard there; ``None``
    where there is none to be found.

    ``negative(t)`` says whether the hazard at ``t`` is below 0: its zero
    is found by bisection to the last float before it. With ``first_only``
    (a ``CovariatePath``) ``H_at`` is ``nan`` past any fall, so where it is
    at that zero, or the hazard at ``hi`` is above 0 again, there is an
    earlier fall: ``hi`` comes in by halves until it is inside it."""
    for _ in range(_RISE_END_STEPS):
        if negative(hi):
            a, b = lo, hi
            while a < (mid := 0.5 * (a + b)) < b:
                a, b = (a, mid) if negative(mid) else (mid, b)
            H = float(H_at(np.array([a]))[0])
            if not np.isnan(H):
                return a, H
            hi = a
        if not first_only:
            return None
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            return None
        if negative(mid) or np.isnan(H_at(np.array([mid]))[0]):
            hi = mid
        else:
            lo = mid
    return None


def _short_of_tail(
    short: tuple[float, str] | None,
    H: npt.NDArray,
    missing: npt.NDArray,
    rtol: float,
    holds: npt.NDArray | None = None,
) -> tuple[int, int, float, str] | None:
    """The accuracy ``(missed, total, worst, limit)`` of the cumulative
    hazards ``H`` (or accelerated ages), each of them, or those that
    ``holds`` picks, holding a part from ``-inf`` or to ``inf`` that
    stopped ``short`` of its target: its estimated error and the limit that
    stopped it (``None`` where it met the target). As
    :func:`~.tvc_path.missed_target` gives it."""
    if short is None:
        return None
    err, limit = short
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(missing, 0.0, err / np.abs(H))
    if holds is not None:
        rel = np.where(holds, rel, 0.0)
    missed = rel > rtol
    if not missed.any():
        return None
    total = int((~missing).sum())
    return int(missed.sum()), total, float(rel[missed].max()), limit


def _worse(a: tuple | None, b: tuple | None) -> tuple | None:
    """The worse of two quadrature accuracies ``(missed, total, worst,
    limit)`` of the same query times (None where the target was met)."""
    if a is None or b is None:
        return a if b is None else b
    limit = max(a, b, key=lambda accuracy: accuracy[2])[3]
    if "panels" in (a[3], b[3]):
        limit = "panels"
    return (max(a[0], b[0]), a[1], max(a[2], b[2]), limit)
