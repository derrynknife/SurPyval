"""
Parametric additive hazards regression.

Where the semi-parametric ``AdditiveHazards`` (Lin & Ying) leaves the baseline
hazard unspecified, this fits a fully *parametric* additive hazards model,

.. math::
    h(x \\mid Z) = h_0(x;\\,\\theta) + \\beta' Z

with a parametric baseline hazard :math:`h_0(x;\\theta)` (Weibull,
Exponential, ...) estimated jointly with the risk-difference coefficients
:math:`\\beta` by maximum likelihood. Because the covariate effect is additive
(a constant integrates to :math:`x\\,\\beta'Z`), the cumulative hazard is

.. math::
    H(x \\mid Z) = H_0(x;\\,\\theta) + x\\,\\beta' Z .

This is the additive-scale companion to the parametric proportional hazards
models (``WeibullPH`` and friends), and gives a smooth, extrapolatable
version of what the semi-parametric ``AdditiveHazards`` estimates.

A caveat inherent to additive hazards: nothing constrains
:math:`h_0(x;\\theta) + \\beta' Z > 0`. The likelihood needs :math:`\\log h`
at every observed failure, so the optimiser only accepts parameters that keep
the hazard positive there: a non-positive hazard at a failure is a barrier,
not a failure of the fit. When the data would prefer a negative hazard -- a
strongly protective covariate -- the fit ends pressed against that barrier,
with the hazard nearly zero at one failure, ``beta`` held there and the
baseline distorted to compensate. Such a fit is returned with a warning (the
fit raises only if the optimiser cannot end at a finite likelihood at all).
The model is a distribution only where both the hazard and the cumulative
hazard are non-negative: its support at a covariate row starts where
:math:`H(x \\mid Z)` reaches 0. For a row with :math:`\\beta' Z > 0` on a
baseline over the whole real line (Normal, Gumbel, Logistic) that is below 0,
and the model is a distribution from there on; for a protective row on a
baseline that starts at 0 the hazard can be negative at first. The fit keeps
every observed point inside the support -- :math:`H \\ge 0` at every time,
interval bound and finite truncation time, and :math:`h \\ge 0` at the times
and bounds -- since the likelihood would otherwise rise without limit by
putting ``sf`` above 1 at the data (#828). A bound where the life's own window
starts or ends, as the 0 of :math:`(0, x]`, is no observation of the life, and
is held as a truncation time is (``_window_ends``). A fit that ends against
that limit (:math:`H = 0` at an observation: that unit's support starts there)
is returned with a warning, the time of that observation its ``held_at``, and
its standard errors are approximate: the maximum is on the boundary, as a
threshold's is at the smallest observation, and not a stationary point. The
likelihood is climbed along the boundary to it (``_boundary``, #2190); where
no maximum is found there, the warning says that the fit may be short of one,
and its ``maximum`` is ``"unverified"``. On an Exponential or a Rayleigh
baseline the maximum is proven, there and inside the support (``_proof``). A
prediction
(``sf``, ``Hf``, ``qf``, ``cb``, ``random``, the time-varying ``sf_tvc``, ...)
outside the support is ``nan``, with one ``RuntimeWarning`` (#376), and so is
``mean`` where the model is not a distribution along the way. When covariate
effects are strongly protective a proportional hazards model, whose exponential
form keeps the hazard positive by construction, is the safer choice.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd import hessian, jacobian
from autograd.tracer import getval
from scipy.optimize import OptimizeResult, minimize

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.distributions.exponential import (
    Exponential,
)
from surpyval.univariate.parametric.fitters import (
    Gradient,
    is_local_minimum,
    preconditioned_bfgs,
    verify_or_polish,
)
from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    flat_of,
    prove_in,
    rate_coordinates,
)
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
)
from surpyval.univariate.regression._aliasing import (
    collect_aliased,
    dataframe_covariates,
)
from surpyval.utils.aliases import canonical_name, is_own
from surpyval.utils.covariates import coefficient_floor, in_age_units
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    UNPROVEN,
    NoFiniteMaximumError,
    estimates_only_active,
    reached,
    reason_of,
    warn_as_of_ours,
    warn_local_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.silent_rows import telling
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.weights import as_weighted

from .._along_the_shape import shape_to_follow
from .._covariate_link import CovariateLink
from .._fit_skeleton import (
    HazardIdentitiesMixin,
    LogLinearPhi,
    SearchVerdict,
    _gradient,
    assemble_regression_model,
    below_floats,
    finished_answer,
    free_baseline,
    free_coefficients,
    free_parameters,
    gain_tol,
    held_to_a_limit,
    inside_and_known,
    judge_search,
    keep_information,
    make_objective,
    prepare_regression_fit,
    prove_verdict,
    say_verdict,
    search_derivatives,
    uniform_draws,
    unless_level,
)
from .._no_maximum import (
    COVARIATES,
    refusal_wanted,
    refuse_unlimited_rate,
)
from .._prediction import baseline_kind, ph_model_named
from .._rare_groups import rarer_hazards
from .._regression_fitter import RegressionFitter
from ..kinds import ADDITIVE_HAZARD
from ..parametric_regression_model import ParametricRegressionModel
from ..regression_data import truncation_window
from ..tvc_fit import TVCFitMixin
from . import _other_shapes
from ._boundary import along_the_limit, held_at, least_share
from ._earlier_ridge import gathers_last, rises_earlier
from ._linear_region import concave
from ._proof import level_at, prove
from ._ridge import Ridge, find_ridge
from ._window_ends import interval_ends

#: The most log-likelihood that rounding of the parameters may cost a fit
#: that is taken for the maximum: each estimate is then within 0.05 standard
#: errors.
_LOST = 1e-3

#: What a fit on a boundary says too, where its search did not find it to be
#: the maximum there.
_STOPPED_SHORT = (
    " The fit may also have stopped short of the maximum: a fit from another "
    "start (init=) with a lower neg_ll() is better."
)

#: The baselines on the whole line, and which of their parameters run on as
#: the hazard tends to a constant ``r``: a Normal's with ``sigma**2 = -mu /
#: r``, a Gumbel's with ``mu = -sigma log(r sigma)``, a Logistic's and a
#: GumbelLEV's with ``sigma = 1 / r``.
_TO_A_CONSTANT = {
    "Normal_": ("mu", "sigma"),
    "Gumbel_": ("mu", "sigma"),
    "Logistic_": ("mu",),
    "GumbelLEV_": ("mu",),
}


#: Why a fit has no start (:meth:`AdditiveHazardsFitter._prepared`).
_ONLY_A_LIMIT = (
    "Every unit entered late: a Weibull's likelihood can then be highest only "
    "in the limit of a shape of 0, which is no Weibull."
)


def _middle(x: Any) -> float:
    """The mean of the ages, or of the finite ends of those between two."""
    ages = np.asarray(x, dtype=float)
    return float(np.mean(ages[np.isfinite(ages)]))


def _no_effect(Z: Any) -> npt.NDArray:
    """A coefficient of 0 for each covariate."""
    return np.zeros(np.shape(Z)[1] if np.ndim(Z) == 2 else 1)


def _typical_time(data: SurpyvalData) -> float:
    """The median of the data's finite positive times (interval ends
    included), 1 where there are none: the unit of time a rate's
    coefficient is searched in."""
    x = np.asarray(getval(data.x), dtype=float).ravel()
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.median(x)) if x.size else 1.0


class _OverBudget(Exception):
    """The search on the exact gradient ran out of its budget."""


class _BudgetedGradient(Gradient):
    """The :class:`Gradient` of ``fun``, raising ``_OverBudget`` when
    asked at more than ``budget`` points."""

    def __init__(self, fun: Any, budget: int) -> None:
        super().__init__(fun)
        self.budget = budget
        self.spent = 0

    def value_and_grad(self, x: npt.ArrayLike, *args: Any) -> tuple:
        self.spent += 1
        if self.spent > self.budget:
            raise _OverBudget
        return super().value_and_grad(x, *args)


def _if_it_goes_on(
    fun: Callable,
    verdict: SearchVerdict,
    coefs: "list[tuple[int, int]]",
    n_obs: float,
    floor: npt.ArrayLike,
) -> SearchVerdict:
    """``verdict``, "unverified" where it names coefficients alone as running
    off, and none does: with each at twice its value, and the others searched
    again, the likelihood is lower. Beside a baseline at the edge of its
    family (a rate of 1e-22), where the derivatives are rounding, a
    coefficient of an ordinary size could seem to."""
    if not verdict.no_maximum or verdict.baseline or not verdict.runaway:
        return verdict
    at = np.asarray(verdict.res.x, dtype=float)
    for pos in [p for p, number in coefs if number in verdict.runaway]:
        rest = np.delete(np.arange(at.size), pos)

        def beyond(v: Any, pos: int = pos) -> Any:
            whole = [v[k - (k > pos)] for k in range(at.size) if k != pos]
            whole.insert(pos, 2.0 * at[pos])
            return fun(np.array(whole))

        if not np.isfinite(beyond(at[rest])):
            return verdict  # (off the edge of the model: nothing is known)
        with ignoring_warnings():
            res = preconditioned_bfgs(
                beyond,
                at[rest],
                jac=Gradient(beyond),
                floor=np.asarray(floor)[rest],
                obj_scale=n_obs,
            )
        if not float(res.fun) > float(verdict.res.fun) + _LOWER:
            return verdict
    return verdict._replace(maximum="unverified", runaway=[])


#: How much lower, in nats, the likelihood has to be past where a coefficient
#: stopped, for it not to be running off.
_LOWER = 1e-2


#: The most steps of a polish (BFGS) that begins where another used up its own
#: (200 a parameter). As many again take as long again, and most gain nothing.
_LAST_STEPS = 50
#: A polish that these took further than this, in nats, was not at its end: it
#: is made again with scipy's own number.
_STILL_RISING = 1e-6
#: What a search says that used up its steps.
_USED_UP = "Maximum number of iterations has been exceeded."


def _steps_after(res: Any) -> "int | None":
    """The steps of a polish from where the search ``res`` ended: ``None`` for
    scipy's own number."""
    return _LAST_STEPS if getattr(res, "message", "") == _USED_UP else None


class AdditiveHazardsFitter(
    HazardIdentitiesMixin,
    TVCFitMixin,
    RegressionFitter,
):
    """
    Parametric additive hazards fitter: the covariates add a constant
    risk difference to a parametric baseline hazard,

    .. math::
        h(x \\mid Z) = h_0(x) + \\beta' Z, \\qquad
        H(x \\mid Z) = H_0(x) + x\\, \\beta' Z.

    Use the pre-built instances (``WeibullAH``, ``ExponentialAH``, ...) or
    the ``AH`` factory. The model is a distribution where the hazard and
    its integral are non-negative, and the fit keeps every observed point
    there (#828): when the data press against that limit -- the hazard
    nearly zero at a failure, or ``H`` zero at an observation -- the fit
    ends on the boundary and warns. Predictions outside the support are
    ``nan``. A proportional hazards model, which keeps the hazard positive
    by construction, is the safer choice for strongly protective
    covariates.

    With a baseline that can concentrate at one time (every one of
    SurPyval's of two parameters or more), the likelihood can have no
    highest point: see :doc:`/regression/parametric`. The fit is then the
    interior estimate, a local maximum, and the model's ``maximum`` is
    ``"local maximum"``.

    Where every row has an entry time, a baseline on the whole line (the
    Normal, the Gumbel, the GumbelLEV and the Logistic) can run off below
    the data, towards a constant hazard. A fit no higher than that of
    ``ExponentialAH``, whose baseline is a constant hazard, is on its way
    there: it warns, and its ``maximum`` is ``"no finite maximum"``.
    """

    #: The ``repr`` (#614)
    fitter_kind = "additive hazards fitter"
    name_suffix = "AH"

    def __init__(self, name: str, dist: Any) -> None:
        self.name = name
        self._take_distribution(dist)

    # -- covariate-aware distribution functions (x, Z, *params) -----------

    def _beta_Z(self, Z: Numeric, beta: tuple[Boxable, ...]) -> Boxable:
        return np.dot(Z, np.array(beta))

    def hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Hazard rate :math:`h_0(x) + \\beta' Z` at ``x`` for covariates
        ``Z``; ``params`` are the distribution parameters followed by the
        coefficients.
        """
        dist_params = np.array(params[: self.k_dist])
        beta = params[self.k_dist :]
        return self.hf_dist(x, *dist_params) + self._beta_Z(Z, beta)

    def Hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Cumulative hazard :math:`H_0(x) + x \\beta' Z` at ``x`` for
        covariates ``Z``; ``params`` as for :meth:`hf`. At ``x = inf`` it
        is the limit: ``H_0(inf)`` where :math:`\\beta' Z = 0`; otherwise
        ``inf`` where the limiting hazard :math:`h_0(\\infty) + \\beta' Z`
        is positive, ``-inf`` where it is negative (outside the support),
        and ``nan`` where it is exactly 0 (the limit then depends on more
        than the hazard).
        """
        # H(x | Z) = H_0(x) + integral_0^x beta'Z ds = H_0(x) + x * beta'Z.
        dist_params = np.array(params[: self.k_dist])
        beta = params[self.k_dist :]
        bz = self._beta_Z(Z, beta)
        times = onp.asarray(getval(x), dtype=float)
        at_inf = onp.isposinf(times)
        if onp.any(at_inf):
            return self._Hf_at_inf(x, at_inf, bz, dist_params)
        # Nothing has happened by 0, whatever the parameters, on a baseline
        # whose support starts there, but the second derivatives of its H_0
        # can be nan at 0 (a Weibull's holds 0 ** (beta - 2)): a life
        # written as from 0, with tl=0 or as (0, x], then had no exact
        # derivatives, and its fit could end short on the boundary. (Not
        # for a derivative in x, whose value there is the hazard's.)
        at_0 = times == 0
        if (
            onp.any(at_0)
            and self.dist.support[0] == 0
            and getval(x) is x
            and onp.all(self.Hf_dist(0.0, *getval(dist_params)) == 0)
        ):
            x_in = onp.where(at_0, 1.0, times)
            H = self.Hf_dist(x_in, *dist_params) + x_in * bz
            return np.where(at_0, 0.0, H)
        return self.Hf_dist(x, *dist_params) + x * bz

    def _Hf_at_inf(
        self, x: Numeric, at_inf: Any, bz: Boxable, dist_params: Any
    ) -> Boxable:
        """``Hf`` where some ``x`` is ``+inf``: there it is the limit of
        ``H_0(x) + x beta'Z``, not ``inf - inf`` (nan) for a row with
        ``beta'Z < 0`` (#1944). ``H_0`` grows like ``x h_0(inf)`` (its
        slope is the hazard), so ``H(x | Z)`` grows like
        ``x (h_0(inf) + beta'Z)``: ``+inf`` where that limiting hazard is
        positive, ``-inf`` (outside the support, so ``nan`` in a model's
        predictions) where it is negative, and ``H_0(inf)`` where
        ``beta'Z`` is 0. Where it is exactly 0 and ``beta'Z`` is not, the
        limit depends on more than the hazard's: ``nan``."""
        x_fin = np.where(at_inf, 1.0, x)
        H = self.Hf_dist(x_fin, *dist_params) + x_fin * bz
        with onp.errstate(all="ignore"):
            b = onp.asarray(getval(bz), dtype=float)
            p = onp.asarray(getval(dist_params), dtype=float)
            slope = onp.asarray(self.hf_dist(onp.inf, *p), dtype=float) + b
            H0 = onp.asarray(self.Hf_dist(onp.inf, *p), dtype=float)
            limit = onp.where(
                b == 0,
                H0,
                onp.where(
                    slope > 0,
                    onp.inf,
                    onp.where(slope < 0, -onp.inf, onp.nan),
                ),
            )
        return np.where(at_inf, limit, H)

    # sf/ff/df and the log identities come from HazardIdentitiesMixin;
    # when the additive hazard is driven non-positive its log_df is nan
    # and the optimiser rejects that point (see the module docstring).

    # mpp transforms are the identity (probability plotting is not used for
    # these models, but the interface is kept consistent with the other
    # regression fitters).
    def mpp_y_transform(self, y: Numeric, *params: Boxable) -> Numeric:
        return y

    def mpp_inv_y_transform(self, y: Numeric, *params: Boxable) -> Numeric:
        return y

    def _neg_ll_anywhere(self, data: SurpyvalData, params: Any) -> Boxable:
        """The likelihood without the limit to the support."""
        return super().neg_ll(data, *params)

    def _without_limits(self, data: SurpyvalData) -> Callable[[Any], Any]:
        """The likelihood of ``data`` without the limits of the support, as
        a function of the parameters. The rows that say nothing are left out
        of it (``utils.silent_rows``), and of nothing else: their hazard is
        still not below 0."""
        return functools.partial(self._neg_ll_anywhere, telling(data, self))

    def neg_ll(self, data: SurpyvalData, *params: Boxable) -> Boxable:
        value = super().neg_ll(data, *params)
        # Every observed point must lie inside the model's support, where
        # it is a distribution: H(x | Z) >= 0 and h(x | Z) >= 0 (#828).
        # Nothing else keeps it there. The likelihood rises without limit
        # as H falls below 0 at an observation (sf above 1), and the fit
        # used to go there: on a baseline over the whole real line with sf
        # up to 1e22 at the data, and on the regression test fixture with
        # sf above 1 at one or two observations for the Weibull, LogNormal
        # and Gamma baselines. NaN is the barrier the fit already uses for
        # a hazard that is not positive at a failure.
        if self._outside_support(data, [getval(p) for p in params]):
            return value * np.nan
        return value

    def _observed_points(self, data: SurpyvalData) -> list[tuple]:
        """The points of ``data`` that must be inside the support, as
        ``(x, Z, observed)``: the times and interval bounds, and the ends
        of the windows (where the hazard must also be non-negative), and
        their starts (where only the cumulative hazard is checked: a window
        may open where the hazard of a protective row is still negative, as
        at 0), an interval's bound that is one of them included
        (:mod:`._window_ends`). A hazard below 0 before a window ends would
        lower the chance to fail in it, to 0 at last, and the likelihood has
        no upper limit there (#2409). A row that says nothing of the life
        still has a hazard, and is among them (``utils.silent_rows``)."""
        data = getattr(data, "given", data)
        points = [
            (data.x_o, data.Z_o, True),
            (data.x_r, data.Z_r, True),
            (data.x_l, data.Z_l, True),
            *interval_ends(data, float(self.dist.support[0])),
        ]
        if data.x_tl.size:
            for bound, closes in ((data.x_tl, False), (data.x_tr, True)):
                finite = np.isfinite(bound)
                if finite.any():
                    points.append((bound[finite], data.Z_t[finite], closes))
        return [p for p in points if np.size(p[0])]

    def _outside_support(self, data: SurpyvalData, params: Any) -> bool:
        """Whether an observed point of ``data`` is outside the model's
        support at ``params``: ``H < 0`` there, or ``h < 0`` at a time or
        an interval's bound."""
        with np.errstate(all="ignore"):
            for x, Z, observed in self._observed_points(data):
                H = np.asarray(self.Hf(x, Z, *params), dtype=float)
                if np.any(H < 0):
                    return True
                if observed and np.any(
                    np.asarray(self.hf(x, Z, *params), dtype=float) < 0
                ):
                    return True
        return False

    #: A fit is on the support boundary where H (or h, at an observed
    #: time) is below this fraction of the baseline's at an observed point:
    #: the covariate term has cancelled the baseline there. Fits pressed
    #: against the boundary leave about 1e-8 of it; one inside it, far more
    #: (the smallest share on the regression test fixture's interior fits
    #: is 0.15).
    SUPPORT_BOUNDARY_FRACTION = 1e-6

    def _warn_if_on_support_boundary(
        self,
        data: SurpyvalData,
        params: npt.NDArray,
        held: float | None = None,
        find: Callable[[], Ridge | None] = lambda: None,
        shown: Callable[[Ridge], bool] = lambda ridge: False,
    ) -> float | None:
        """Warn when the fit ends on the boundary of the model's support,
        and return the time of the observation that holds it there
        (``None`` for a fit inside it).

        The limits H >= 0 and h >= 0 at the observed points (``neg_ll``)
        bind wherever the unconstrained likelihood would rise by putting
        sf above 1 at the data. The maximum is then on that boundary, as
        a threshold parameter's is at the smallest observation, and not a
        stationary point, so the search's own checks would read a fit there
        as one with no finite maximum, and the standard errors from the
        information there are approximate.

        ``held`` is the time of the observation that holds the fit there,
        where it is known to be a maximum along the boundary
        (:meth:`_derivative_free`, :meth:`_proven`); without it the fit may
        have stopped short of one, and the warning says so. ``find`` looks
        for the ridge along which the likelihood has no highest point
        (``_ridge``): the fit is then a local maximum at most, and the
        warning says that too, and that there is no highest point where
        ``shown`` says that the ridge is one in exact numbers.
        """
        at, short = held, ""
        if at is None:
            share, at = least_share(self, data, params)
            if not share < self.SUPPORT_BOUNDARY_FRACTION:
                return None
            short = _STOPPED_SHORT
        top = "The maximum is on the boundary, as a threshold's is at the "
        top += "smallest observation, not at a stationary point"
        ridge = find()
        if ridge is not None:
            what = (
                "the likelihood of this data has no highest point, as it rises"
                if shown(ridge)
                else "it is not known whether the likelihood of this data has "
                "a highest point, as it seems to rise"
            )
            top = (
                "The fit is on the boundary, at a local maximum at most: "
                f"{what} without limit where the baseline's failures all come "
                f"at the last failure, x = {ridge.x_star:.4g}. The fit is not "
                "at a stationary point"
            )
            short = short and (
                " It may also have stopped short of the local maximum: "
                "compare a fit from another start (init=)."
            )
        warnings.warn(
            "The additive hazards fit ended on the boundary of the model's "
            "support: at the observation x = {:.4g} the covariate term "
            "cancels the baseline, so H(x | Z) (or the hazard) is 0 there "
            "and that unit's support starts at it. Without that limit the "
            "likelihood would rise further by putting sf above 1 at the "
            "data. {}, so the standard errors and Wald bounds are "
            "approximate.{} A proportional hazards model{} has no such "
            "boundary.".format(at, top, short, ph_model_named(self.dist)),
            stacklevel=caller_stacklevel(),
        )
        return at

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        *params: float,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` samples for each covariate row of ``Z`` by numerically
        inverting the (monotone) cumulative hazard over the baseline's
        whole support: on a baseline over the whole real line a share
        ``ff(0)`` of the draws is below 0. A draw outside the model's
        support (where the hazard or its integral is negative, so the model
        is not a distribution) is ``nan``, with one warning (#828).

        Returns the draws and a 2-D array of the covariate row each was
        drawn at, row by row -- the same contract as the proportional
        hazards ``random``. ``random_state`` seeds the draw: ``None`` (the
        default) draws from numpy's global generator, so
        ``np.random.seed`` reproduces it; an int or a
        ``numpy.random.Generator`` gives a stream of its own.

        Examples
        --------
        A Normal baseline puts ``ff(0)`` of the mass below 0, and the same
        share of the draws falls there:

        >>> import numpy as np
        >>> from surpyval import NormalAH
        >>> np.random.seed(0)
        >>> x, _ = NormalAH.random(100000, [[1.0]], 10.0, 4.0, 0.05)
        >>> round(float(np.mean(x < 0)), 4)
        0.0062
        >>> NormalAH.ff(np.array([0.0]), np.array([[1.0]]), 10.0, 4.0, 0.05)
        array([0.00620967])
        """
        dist_params = np.array(params[: self.k_dist])
        beta = np.array(params[self.k_dist :])
        # One row per covariate vector, as in the PH sampler. This used to
        # ravel ``Z`` into a single vector, so several rows failed with a
        # shape mismatch and one row came back as a 1-D ``Z``.
        Z_arr = np.atleast_2d(np.asarray(Z, dtype=float))
        # One stream for every row (an int seed would otherwise restart
        # and give every row the same uniforms).
        rng = None if random_state is None else as_generator(random_state)
        x = []
        Z_out = []
        for row in Z_arr:
            U = uniform_draws(size, rng)
            x.append(self._invert_cumulative_hazard(U, row, dist_params, beta))
            Z_out.append(np.tile(row, (size, 1)))
        x_all, Z_all = np.concatenate(x), np.vstack(Z_out)
        with np.errstate(all="ignore"):
            outside = (np.asarray(self.hf(x_all, Z_all, *params)) < 0) | (
                np.asarray(self.Hf(x_all, Z_all, *params)) < 0
            )
        if outside.any():
            warnings.warn(
                "The additive hazard h_0(x) + beta'Z or its integral "
                "H(x | Z) is negative at {} of the {} draws: they are "
                "outside the model's support for those covariates, where "
                "it is not a distribution, and are nan.".format(
                    int(outside.sum()), outside.size
                ),
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
            x_all = np.where(outside, np.nan, x_all)
        return x_all, Z_all

    def _invert_cumulative_hazard(
        self,
        U: npt.NDArray,
        row: npt.NDArray,
        dist_params: npt.NDArray,
        beta: npt.NDArray,
    ) -> npt.NDArray:
        """The draws at one covariate row from the uniforms ``U``: the
        times at which
        ``H_0(x) + x beta'Z`` reaches ``-log U``, found by bracketing and
        bisection.

        The search covers the baseline's whole support, as the
        proportional hazards sampler's quantile function does: on a
        baseline over the whole real line (Normal, Gumbel, Logistic)
        ``H(0 | Z) = H_0(0)`` is positive, and the draws with ``-log U``
        below it -- a share ``ff(0)`` of them -- are negative times. The
        search below 0 stops where the hazard ``h_0(x) + beta'Z`` turns
        negative (``beta'Z < 0``), where the model is not a distribution;
        those draws are searched above 0 instead.
        """
        bz = float(np.dot(row, beta))
        target = -np.log(U)

        def cum_haz(xv: npt.NDArray) -> npt.NDArray:
            return self.Hf_dist(xv, *dist_params) + xv * bz

        # H(0 | Z) = H_0(0), which is 0 for a baseline on [0, inf) (whose
        # log-density may divide by zero there, which is harmless).
        with np.errstate(all="ignore"):
            down = target < float(cum_haz(np.zeros(1))[0])
        lo = np.where(down, -1.0, 0.0)
        hi = np.where(down, 0.0, 1.0)
        for _ in range(200 if down.any() else 0):
            above = down & (cum_haz(lo) >= target)
            if not np.any(above):
                break
            negative = above & (self.hf_dist(lo, *dist_params) + bz < 0)
            down &= ~negative
            lo = np.where(negative, 0.0, lo)
            hi = np.where(negative, 1.0, hi)
            above &= ~negative
            hi = np.where(above, lo, hi)
            lo = np.where(above, lo * 2.0, lo)
        for _ in range(200):
            below = ~down & (cum_haz(hi) < target)
            if not np.any(below):
                break
            hi = np.where(below, hi * 2.0, hi)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            below = cum_haz(mid) < target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    # -- positivity boundary ------------------------------------------------

    #: The share of the information about ``beta`` a single failure must
    #: carry, and the fraction of its baseline hazard its hazard must be
    #: below, for the fit to count as held at the positivity boundary (see
    #: ``_warn_if_on_positivity_boundary``).
    BOUNDARY_INFORMATION_SHARE = 0.5
    BOUNDARY_HAZARD_FRACTION = 0.25
    #: Gradients the search on the exact gradient may take before the fit
    #: falls back to its derivative-free search (see ``_gradient_first``).
    GRADIENT_FIRST_BUDGET = 400

    def _warn_if_on_positivity_boundary(
        self,
        data: SurpyvalData,
        params: npt.NDArray,
        converged: bool = True,
    ) -> bool:
        """Warn when the fit is held at the positivity boundary, and say
        whether it did; and that it may have stopped short of the maximum,
        where the search did not end at one (``converged``).

        Each failure contributes ``log h`` to the likelihood, so a hazard
        driven towards zero at one of them is a barrier: with a strongly
        protective covariate the optimiser stops against it, with ``beta``
        pinned by the one failure whose hazard it may not cross and the
        baseline bent to compensate. That result has a finite likelihood
        and used to be returned silently.

        The barrier shows in the observed information. ``H`` is linear in
        ``beta``, so the information about ``beta`` is the sum over failures
        of ``Z Z' / h^2``; at an interior optimum it is spread over many
        failures, while at the barrier the failure whose hazard is nearly
        zero supplies most of it. In simulations boundary fits put well over
        half of it on one failure, and fits to genuinely additive data with
        a positive hazard a small fraction (below a third at a hundred
        failures, falling as the sample grows). In a handful of failures
        one of them can carry half the information anyway, so the failure
        must also have had most of its baseline hazard cancelled -- the
        boundary fits simulated kept at most a seventh of it.
        """
        event = np.asarray(data.c) == 0
        x = np.asarray(data.x)
        x = (x[:, 0] if x.ndim == 2 else x)[event]
        Z = np.asarray(data.Z)[event]
        with np.errstate(all="ignore"):
            h = np.asarray(self.hf(x, Z, *params), dtype=float)
            h0 = np.asarray(
                self.hf_dist(x, *params[: self.k_dist]), dtype=float
            )
            info = np.where(h > 0, (Z**2).sum(axis=1) / h**2, 0.0)
        # Only a failure whose hazard the covariates pushed well below the
        # baseline can be pressed against zero.
        protected = (h > 0) & (h < self.BOUNDARY_HAZARD_FRACTION * h0)
        total = info.sum()
        if not np.any(protected) or not np.isfinite(total) or total <= 0:
            return False
        i = int(np.argmax(np.where(protected, info, -np.inf)))
        if info[i] / total <= self.BOUNDARY_INFORMATION_SHARE:
            return False
        warnings.warn(
            "The additive hazards fit ended on the positivity boundary: "
            "the fitted hazard h_0(x) + beta'Z at the observed failure "
            "x = {:.4g} is {:.3g}, {:.2%} of the baseline hazard there, "
            "and that one failure carries {:.0%} of the information "
            "about beta. The covariate effect is too protective for the "
            "additive model to fit without the hazard nearly vanishing, "
            "so beta sits at the boundary and the baseline is "
            "distorted.{} A proportional hazards model{} keeps "
            "the hazard positive by construction.".format(
                x[i],
                h[i],
                h[i] / h0[i],
                info[i] / total,
                "" if converged else _STOPPED_SHORT,
                ph_model_named(self.dist),
            ),
            stacklevel=caller_stacklevel(),
        )
        return True

    def _search_floor(
        self, data: SurpyvalData, size: int, coefs: list, fixed: dict
    ) -> npt.NDArray:
        """Each component's least unit for the search and its check.

        A coefficient in its own covariate's units (#577) and in the
        unit of time: ``beta'Z`` is a rate, so a change of ``1 /
        (range(Z_j) T)`` in a coefficient, ``T`` the data's typical time
        (:func:`_typical_time`), moves the cumulative hazard by about 1
        there. With a floor of 1 whatever the unit, a fit to times in
        millionths of the unit (coefficients of about 1e5) stopped at
        its start, every coefficient 0, and called that a maximum; and
        in seconds or millions of the unit the search could not verify
        its answer. A baseline parameter with no bound (a location, in
        the unit of time) has the univariate fits' floor, the data's
        spread capped at 1 (``search_floor``). Every other component
        keeps 1.
        """
        floor = coefficient_floor(size, coefs, data.Z)
        unit = _typical_time(data)
        for pos, _ in coefs:
            floor[pos] = floor[pos] / unit
        x = np.asarray(getval(data.x), dtype=float).ravel()
        x = x[np.isfinite(x)]
        spread = float(np.std(x)) if x.size > 1 else 0.0
        for pos, name in free_baseline(self, fixed):
            low, upp = self.bounds[self.param_map[name]]
            if low is None and upp is None and spread > 0:
                floor[pos] = min(spread, 1.0)
        # A Gompertz's shape is a rate, and has the ages' unit (#2374), but on
        # right-truncated data (as in ``fit_log_linear``)
        if np.any(np.isfinite(np.asarray(data.t, dtype=float)[:, 1])):
            return floor
        at = [self.param_map[name] for _, name in free_baseline(self, fixed)]
        own = in_age_units(np.ones(size), self.dist, at, x)
        return np.where(own != 1.0, own, floor)

    @staticmethod
    def _gradient_first(
        fun: Any,
        true_neg_ll: Any,
        init: npt.ArrayLike,
        n_obs: float,
        floor: float | npt.ArrayLike = 1.0,
    ) -> tuple[Any, bool]:
        """A search on the likelihood's exact gradient first, as the AFT
        and PO fits do (#499), and whether its answer is a verified
        maximum of the likelihood.

        The fit began with Nelder-Mead and then TNC on finite differences,
        2.3 s for a WeibullAH at 10 000 rows against 0.36 s for the
        WeibullPH, whose search uses the exact gradient (#515). This runs
        the first rung of the proportional hazards ladder, BFGS in the
        units maximum likelihood searches in (``preconditioned_bfgs``),
        from ``init``, inside the valid region (the default, ``beta = 0``,
        is the baseline alone, whose hazard is positive): the penalty in
        ``fun`` keeps every accepted step there, as the line search backs
        off a step that crosses the barrier. The answer is kept only when
        it is a verified maximum -- zero gradient and positive-definite
        Hessian of the unpenalised likelihood (``is_local_minimum``). A
        fit that ends on the positivity boundary, or whose likelihood has
        no maximum, is neither, and the caller runs its derivative-free
        search as before; the later rungs of the ladder are not run, as
        they only cost time there.

        The search has a budget of ``GRADIENT_FIRST_BUDGET`` gradients.
        An ordinary fit takes 10 to 85; on a likelihood with no maximum
        the line searches chase the runaway coefficient with thousands
        (3500 on 70 rows, ten times the whole old fit), and the answer
        could never be verified anyway.

        ``floor`` is each component's least unit for the search and the
        check (``coefficient_floor``, #577).
        """
        start: npt.NDArray = np.asarray(init, dtype=float)
        if (
            not np.isfinite(true_neg_ll(start))
            or _gradient(fun, start) is None
        ):
            return None, False
        # The value and the gradient from one pass (#593)
        budgeted = _BudgetedGradient(
            fun, AdditiveHazardsFitter.GRADIENT_FIRST_BUDGET
        )

        with ignoring_warnings(message="Output seems independent"):
            # The penalty is constant outside the valid region, and
            # autograd says so for any gradient taken there.
            try:
                res = preconditioned_bfgs(
                    fun,
                    start,
                    jac=budgeted,
                    options={"maxiter": 1000},
                    floor=floor,
                    obj_scale=n_obs,
                )
            except _OverBudget:
                return None, False
            if not np.isfinite(res.fun):
                return None, False
            verified = is_local_minimum(
                true_neg_ll,
                jacobian(true_neg_ll),
                hessian(true_neg_ll),
                res.x,
                floor=floor,
                obj_scale=n_obs,
            )
        return (res, True) if verified else (None, False)

    #: Where the search has come this near the boundary of the support (as
    #: ``SUPPORT_BOUNDARY_FRACTION``), its last steps are taken along it.
    NEAR_THE_BOUNDARY = 1e-3

    def _search(
        self,
        data: SurpyvalData,
        fun: Any,
        true_neg_ll: Any,
        init: npt.ArrayLike,
        n_obs: float,
        floor: npt.ArrayLike,
        params: tuple[Any, list[int], Any],
    ) -> tuple[Any, bool, float | None]:
        """The search on the gradient (:meth:`_gradient_first`), and where
        that finds no verified maximum the one without
        (:meth:`_derivative_free`), as that gives its answer. One that stops
        on its way is made again from where it did, its steps in the units of
        that place, and the higher answer is taken."""
        res, converged = self._gradient_first(
            fun, true_neg_ll, init, n_obs, floor=floor
        )
        if converged:
            return res, True, None
        search = functools.partial(
            self._derivative_free,
            data,
            fun,
            true_neg_ll,
            n_obs=n_obs,
            floor=floor,
            params=params,
        )
        found = search(init=init)
        if found[1] or found[2] is not None:
            return found
        try:
            again = search(init=found[0].x, steps=_steps_after(found[0]))
        except (TypeError, ValueError, ArithmeticError):
            return found
        ended, now = float(found[0].fun), float(true_neg_ll(again[0].x))
        return again if now < ended - gain_tol(ended) else found

    def _derivative_free(
        self,
        data: SurpyvalData,
        fun: Any,
        true_neg_ll: Any,
        init: npt.ArrayLike,
        n_obs: float,
        floor: npt.ArrayLike,
        params: tuple[Any, list[int], Any],
        steps: int | None = None,
    ) -> tuple[Any, bool, float | None]:
        """The search where the gradient's found no verified maximum
        (:meth:`_gradient_first`): its answer, whether that is a verified
        maximum, and, where it is a maximum on the boundary of the support
        instead, the time of the observation that holds it there.

        The derivative-free steps stop anywhere on that boundary, so the
        likelihood is then climbed along it (``_boundary.along_the_limit``).
        What that finds is taken only where it is a maximum, on the boundary
        (``_boundary.held_at``) or inside it: on a likelihood with no highest
        point the climb can run off instead, and the fit stays where the
        steps before it stopped. ``params`` is the parameters as a function
        of the search's coordinates, which of them move, and their bounds.
        ``steps`` is the most that each polish takes, for scipy's own
        number, unless it was still rising after them."""
        params_of, free, bounds = params
        free_ll = self._without_limits(data)

        def polished(
            res: Any, steps: "int | None" = steps
        ) -> tuple[Any, bool]:
            polish = functools.partial(
                verify_or_polish, fun, res, n_obs, true_neg_ll, floor=floor
            )
            found, verified = polish(steps=steps)
            if (
                steps is not None
                and not verified
                and _steps_after(found) is not None
                and float(res.fun) - float(found.fun) > _STILL_RISING
            ):
                return polish()
            return found, verified

        def climbed(
            res: Any, steps: "int | None" = steps
        ) -> tuple[Any, bool, float | None]:
            found = along_the_limit(
                self, data, true_neg_ll, free_ll, params_of, free, res.x, n_obs
            )
            best = res if found is None else found
            at = held_at(
                self,
                data,
                free_ll,
                params_of(best.x),
                free,
                bounds,
                floor,
                n_obs,
            )
            if at is not None:
                return best, False, at
            if found is not None:
                inside, verified = polished(found, steps)
                if verified:
                    return inside, True, None
            return res, False, None

        res = minimize(fun, init, method="Nelder-Mead")
        share, _ = least_share(self, data, params_of(res.x))
        tried = None
        if share < self.NEAR_THE_BOUNDARY:
            best, verified, at = climbed(res)
            if verified or at is not None:
                return best, verified, at
            tried = res.x
        res = minimize(fun, res.x, method="TNC")
        # TNC's result was never checked: a Gamma baseline stopped at
        # alpha ~ 1e-282 on a "linear search failed", silently (#427).
        res, converged = polished(res)
        if converged or (tried is not None and np.array_equal(res.x, tried)):
            return res, converged, None
        # (short of the boundary too: the climb's steps are in the
        # likelihood's own units, and the first ones stop at a coefficient
        # tiny beside 1)
        return climbed(res, _steps_after(res) or steps)

    def _absorbs(self, center: bool, fixed: Any) -> "Callable | None":
        """:meth:`_rate_absorbs` where a level hazard is searched."""
        free = self.dist.parameter_names[0] not in (fixed or {})
        if baseline_kind(self.dist) != "Exponential" or not free:
            return None
        return functools.partial(self._rate_absorbs, center)

    def _from_the_middle(self, middle: float) -> "npt.NDArray | None":
        """The baseline's parameters for three ages about ``middle``, as far
        apart as it takes them; ``None`` where it has none."""
        for apart in (0.2, 0.02):
            step = apart * (abs(middle) or 1.0)
            ages = SurpyvalData(middle + step * np.arange(-1.0, 2.0))
            try:
                with ignoring_warnings():
                    return self.dist._fit_from_surpyval_data(ages).params
            except ValueError:
                continue
        return None

    def _say_of_ours(self, known: Exception) -> None:
        """Warn of a fit by a user's own class of what is ``known`` of ours."""
        said = "in this regression the likelihood has no maximum on this data"
        warn_as_of_ours(
            canonical_name(self.dist) or self.dist.name,
            f"{said}: {reason_of(str(known))}",
            self._repr_name(),
            "model",
        )

    def _prepared(
        self, prepare: Callable, init: Any, fixed: Any, given: tuple
    ) -> tuple:
        """What ``prepare`` gives a fit from ``init``. Where it refuses the
        start of a Weibull for which every unit entered late, the search
        starts at the highest peak over the shapes, and the refusal stays only
        where there is none: the Weibull's own fit to the ages, where the
        search starts, can run off to a scale of 0 when the regression has a
        highest point. A start of the user's own, a parameter held and ages
        between two ends keep the refusal as it is. ``given`` are the ages,
        covariates and windows.

        Data that a theorem about ours refuses are fitted by a user's own
        class, with a warning."""
        x, Z, t = given
        # (nothing is read of them before ``prepare`` has checked them)
        try:
            return prepare(init=init)
        except NoFiniteMaximumError as known:
            if is_own(self) or init is not None or fixed:
                raise
            start = self._from_the_middle(_middle(x))
            if start is None:
                raise
            self._say_of_ours(known)
            return prepare(init=np.r_[start, _no_effect(Z)])
        except ValueError as error:
            if not (
                "not finite at the initial" in str(error)
                and init is None
                and not fixed
                and family_of(self.dist) == "Weibull_"
                and np.ndim(x) == 1
                and np.all(np.isfinite(np.asarray(x, dtype=float)))
                and t is not None
                and np.all(np.asarray(t, dtype=float)[:, 0] > 0)
            ):
                raise
            refusal = f"{error} {_ONLY_A_LIMIT}"
        # (a level hazard and no coefficients: always a member)
        level = np.r_[_middle(x), 1.0, _no_effect(Z)]
        data, prep = prepare(init=level)
        looked = _other_shapes.rows_from(self, data, prep[6], prep[2])
        there = None
        if looked is not None:
            rows, moving = looked
            there = _other_shapes.higher_peak(rows, level[moving], -np.inf)
        if there is None:
            raise ValueError(refusal)
        whole = _other_shapes.all_of(there, moving)
        # (in the search's coordinates, of what is searched alone)
        free = free_parameters(self, prep[6], prep[2])
        return data, (prep[3](whole)[free], *prep[1:])

    def _at_another_shape(
        self,
        data: SurpyvalData,
        fun: Any,
        true_neg_ll: Any,
        found: tuple[Any, bool, float | None],
        n_obs: float,
        floor: npt.ArrayLike,
        params: tuple[Any, Any, list[int], Any],
        fixed: dict,
        pmap: dict,
    ) -> tuple[tuple[Any, bool, float | None] | None, float | None]:
        """The answer of a search from a higher peak over the shapes than the
        one ``found``, where there is one (``_other_shapes``: with late entry,
        on a Weibull or a Gompertz baseline, up to ``MOST_UNITS`` units, or
        any number if the search left a doubt), as :meth:`_derivative_free`'s;
        ``None`` where there is none. And how much higher the likelihood is
        there, where the search did not end at a peak and the first answer
        stays.

        It is taken only at finite parameters that nothing near them, of what
        the model allows, is above (``_other_shapes.is_peak``): inside the
        support or on its boundary. One that the search's own checks do not
        settle (at a shape next to 0 the scale is a number like 1e-20) is
        taken as not verified. ``params`` is as :meth:`_proven`'s. A
        bootstrap's refits go the same way."""
        to_search, params_of, free, bounds = params
        looked = _other_shapes.rows_from(self, data, fixed, pmap)
        if looked is None:
            return self._from_the_edges(
                data,
                true_neg_ll,
                found,
                lambda start: self._search(
                    data,
                    fun,
                    true_neg_ll,
                    start,
                    n_obs,
                    floor,
                    (params_of, free, bounds),
                ),
                params,
                fixed,
            )
        rows, moving = looked
        doubt = not found[1] and found[2] is None
        if rows.x.size > _other_shapes.MOST_UNITS and not doubt:
            return None, None
        here = np.asarray(params_of(found[0].x), dtype=float)[moving]
        level = -float(true_neg_ll(found[0].x))
        if not (np.all(np.isfinite(here)) and np.isfinite(level)):
            return None, None
        there = _other_shapes.higher_peak(rows, here, level)
        if there is None:
            return None, None
        whole = _other_shapes.all_of(there, moving)
        start = np.asarray(to_search(whole), dtype=float)[free]
        rise = -float(true_neg_ll(start)) - level
        if not rise > 0:
            return None, None
        res, converged = self._gradient_first(
            fun, true_neg_ll, start, n_obs, floor=floor
        )
        held = None
        if not converged:
            res, converged, held = self._derivative_free(
                data,
                fun,
                true_neg_ll,
                start,
                n_obs,
                floor,
                (params_of, free, bounds),
            )
        end = np.asarray(params_of(res.x), dtype=float)[moving]
        height = -float(true_neg_ll(res.x))
        if height > level and _other_shapes.is_peak(rows, end, height):
            return (res, converged, held), None
        return None, rise

    def _from_the_edges(
        self,
        data: SurpyvalData,
        true_neg_ll: Any,
        found: tuple[Any, bool, float | None],
        search: Callable[[npt.NDArray], tuple[Any, bool, float | None]],
        params: tuple[Any, Any, list[int], Any],
        fixed: dict,
    ) -> tuple[tuple[Any, bool, float | None] | None, float | None]:
        """:meth:`_at_another_shape` with a Gompertz baseline on right-
        truncated data, whose likelihood need not be concave at a shape. The
        highest peak is often on the edge of the support, where the hazard is
        0 as a window ends, and one inside hides it: so the ``search`` is made
        again from next to the two edges that the covariates can lead to
        (:meth:`_edges`). The highest of their answers, where it is a maximum
        and above the one ``found``."""
        to_search, params_of, free, _ = params
        reach = shape_to_follow(self.dist, data, fixed)
        level = float(true_neg_ll(found[0].x))
        if reach is None or not np.isfinite(level):
            return None, None
        best, rise, highest = None, None, level - _other_shapes.HIGHER
        own = np.asarray(params_of(found[0].x), dtype=float)
        for edge in self._edges(data, reach[0], own[self.k_dist :]):
            start = np.asarray(to_search(edge), dtype=float)[free]
            if not np.isfinite(true_neg_ll(start)):
                continue
            answer = search(start)
            height = float(true_neg_ll(answer[0].x))
            if not height < highest:
                continue
            highest = height
            if answer[1] or answer[2] is not None:
                best, rise = answer, None
            else:
                rise = level - height
        return best, rise

    def _edges(
        self, data: SurpyvalData, unit: float, coefs: npt.NDArray
    ) -> "list[npt.NDArray]":
        """The parameters of a Gompertz baseline whose hazard falls by e^2
        over the windows, in all about as many failures as were seen, with
        the coefficients along ``coefs``, and the other way, as far as the
        hazard is above 0 at every observed point, but for one part in
        2,000."""
        shape = -2.0 * unit
        ages = np.concatenate([np.ravel(data.x_o), np.ravel(data.x_r)])
        counts = np.concatenate([np.ravel(data.n_o), np.ravel(data.n_r)])
        if not (np.any(data.n_o) and np.any(coefs)):
            return []
        exposed = float(counts @ self.Hf_dist(ages, shape, 1.0))
        rate = 0.5 * float(np.sum(data.n_o)) / exposed
        out = []
        for way in (coefs, -coefs):
            share = np.concatenate(
                [
                    -(np.asarray(Z) @ way) / self.hf_dist(x, shape, rate)
                    for x, Z, observed in self._observed_points(data)
                    if observed
                ]
            )
            if np.max(share) > 0:
                far = 0.9995 / float(np.max(share))
                out.append(np.r_[shape, rate, far * way])
        return out

    def _proven(
        self,
        data: SurpyvalData,
        neg_ll: Any,
        res: Any,
        n_obs: float,
        floor: npt.ArrayLike,
        params: tuple[Any, Any, list[int], Any],
    ) -> tuple[Any, bool, float | None, float | None] | None:
        """The answer ``res`` of the search proven to be the maximum over
        every parameter value (``_proof.prove``), where the hazard is linear
        in the parameters: the answer, taken to the maximum where it was more
        than 1e-6 short of it, whether it is there, the most it can still be
        short by, and the time of the observation that holds it on the
        boundary of the support (``None`` inside it). ``None`` with no proof.
        Rounding of the parameters themselves can cost more than 1e-6, with a
        covariate of 1e9 and up, say: the most is ``None`` then, and with more
        than ``_LOST`` the answer is not taken for the maximum. ``params``
        is as :meth:`_derivative_free`'s, after the parameters' way to the
        search's coordinates."""
        to_search, params_of, free, bounds = params
        here = np.asarray(params_of(res.x), dtype=float)
        found = prove(self, data, here, free, float(neg_ll(res.x)))
        if found is None:
            return None
        there, held = found.params, found.held
        gap, arrived, level = found.gap, True, found.level
        if there is not here:
            x = np.asarray(to_search(there), dtype=float)[free]
            there = np.asarray(params_of(x), dtype=float)
            moved = OptimizeResult(x=x, fun=float(neg_ll(x)), success=True)
            if not moved.fun < float(neg_ll(res.x)):
                return None
            res = moved
            # (there and back through the search's scale: proven as it is)
            found = prove(self, data, there, free, res.fun)
            near = found is not None and found.params is there
            gap = found.gap if found is not None and near else None
            now = min(-res.fun, level_at(self, data, there, free))
            arrived = level - now <= _LOST
        if not held:
            return res, arrived, gap, None
        free_ll = self._without_limits(data)
        at = held_at(self, data, free_ll, there, free, bounds, floor, n_obs)
        if at is None:
            _, at = least_share(self, data, there)
        return res, arrived, gap, at

    def _proven_in_windows(
        self,
        neg_ll: Any,
        res: Any,
        converged: bool,
        data: SurpyvalData,
        maps: tuple[Callable, Callable],
        free: list[int],
    ) -> tuple[SearchVerdict | None, bool]:
        """:meth:`_proven` of what that does not cover: lives seen only if
        they ended before some time, on a constant baseline, whose
        likelihood is concave with them too (``concave.rate_coordinates``;
        a Rayleigh's need not be), and a maximum that is not on the edge of
        the model. The verdict on the answer ``res`` with its proof;
        ``None`` for any other, with whether that is an answer that passed
        the checks (``converged``) and whose proof failed."""
        if family_of(self.dist) != "Exponential_" or concave(data):
            return None, False
        state = reached(converged)
        rows = onp.asarray(data.Z, dtype=float)
        verdict = prove_verdict(
            neg_ll,
            SearchVerdict(res, state, search_derivatives(neg_ll, res.x), []),
            self,
            lambda params, held: rate_coordinates(rows, params, held),
            data,
            maps,
            free,
        )
        if verdict.gap is None:
            return None, converged and verdict.maximum == "unverified"
        return verdict, False

    def _constant_as_high(
        self, data: SurpyvalData, fixed: dict, neg_ll: float
    ) -> float | None:
        """The negative log-likelihood of ``data`` with a constant baseline
        hazard, where that is not above the fit's own ``neg_ll`` and the
        baseline tends to a constant hazard; ``None`` for any other fit.

        Where every row has an entry time, only the hazard from there on
        is in the likelihood, and that of a baseline on the whole line
        tends to any constant as its location runs off below the data
        (``_TO_A_CONSTANT``). So the likelihood comes as near as one likes
        to every value it has with a constant baseline, which none of the
        family's members has. A fit that is not above the highest of those
        is on its way there, and is not a maximum. (A constant hazard has
        no origin of time, so times before 0 are counted from the first
        entry.)"""
        if (
            family_of(self.dist) not in _TO_A_CONSTANT
            or estimates_only_active()
            or any(name in fixed for name in self.dist.parameter_names)
        ):
            return None
        windows = onp.asarray(data.t, dtype=float)
        if not onp.all(onp.isfinite(windows[:, 0])):
            return None
        origin = min(float(windows[:, 0].min()), 0.0)
        with ignoring_warnings(), collect_aliased():
            try:
                fit = AdditiveHazardsFitter.create(Exponential).fit(
                    onp.asarray(data.x, dtype=float) - origin,
                    onp.asarray(data.Z),
                    c=data.c,
                    n=data.n,
                    t=windows - origin,
                    fixed=dict(fixed) or None,
                    w=data.w,
                )
            except ValueError:
                return None
        level = float(fit.neg_ll())
        near = as_weighted(gain_tol(neg_ll), data.n, data.w)
        if (
            fit.maximum == "no finite maximum"
            or not as_weighted(neg_ll, data.n, data.w) >= level - near
        ):
            return None
        return level

    def _say_constant_as_high(
        self, data: SurpyvalData, params: npt.NDArray, level: float
    ) -> None:
        """Warn that the likelihood has no finite maximum, as the baseline
        tends to a constant hazard (:meth:`_constant_as_high`), whose
        negative log-likelihood is ``level``."""
        names = _TO_A_CONSTANT[family_of(self.dist)]
        at = dict(zip(self.dist.parameter_names, params, strict=False))
        one = len(names) == 1
        before_0 = float(onp.min(onp.asarray(data.t, dtype=float)[:, 0])) < 0
        warn_no_maximum(
            "every row has an entry time, so the data show the baseline's "
            "hazard only from there on, and the likelihood keeps increasing "
            f"as the {self.dist.name} baseline's "
            + " and ".join(f"{name} ({at[name]:.4g})" for name in names)
            + f" run{'s' if one else ''} on, towards a constant hazard, "
            "which none of the family's members has (its log-likelihood, "
            f"{-level:.7g}, is at least as high as this fit's)",
            "The fit stopped where the increase became too small to follow, "
            f"and the reported {' and '.join(names)}, "
            + (
                "its standard error and its bounds"
                if one
                else "their standard errors and their bounds"
            )
            + " are meaningless",
            "use ExponentialAH, whose baseline is a constant hazard"
            + (", with the times counted from the first entry" * before_0),
        )

    def _say_short(
        self,
        data: SurpyvalData,
        params: npt.NDArray,
        free: list[int],
        center: bool,
        reason: str | None = None,
    ) -> None:
        """Warn that the search did not reach a verified maximum, for the
        ``reason`` given or, where it is proven, that the likelihood is
        highest with no rate at all."""
        advice = {}
        if self._highest_at_no_rate(data, params, free):
            reason = (
                "the likelihood is highest where the rate, the hazard at "
                f"{'the covariate means' if center else 'Z = 0'}, is 0, "
                "which is not in the model"
            )
            advice["advice"] = (
                "a covariate's effect is too large for an additive model, so "
                "try a proportional hazards model"
                if center
                else "fit with center=True, whose rate is the hazard at the "
                "covariate means"
            )
        warn_unverified("The additive hazards fit", reason, **advice)

    def _highest_at_no_rate(
        self, data: SurpyvalData, params: npt.NDArray, free: list[int]
    ) -> bool:
        """Whether it is proven that the likelihood of a constant baseline
        is highest where its rate is 0, which the model does not reach.

        With the rate held at 0 the likelihood is concave in the
        coefficients, and has a proven maximum. Where it falls there as the
        rate rises, it is higher than anywhere in the model: a concave
        function lies below its tangent plane, which is level in the
        coefficients and falls in the rate. (The slope in the rate is known
        to 0.0014 of the root of its information, as the maximum is within
        1e-6; a hundredth is asked for.)"""
        params = onp.asarray(params, dtype=float)
        if family_of(self.dist) != "Exponential_" or 0 not in free:
            return False
        rows = onp.asarray(data.Z, dtype=float)
        hazards = params[0] + rows @ params[1:]
        if not params[0] < 1e-3 * hazards.max() or len(free) < 2:
            return False
        held = {i: params[i] for i in range(params.size) if i not in free}
        held[0] = 0.0
        start = params.copy()
        start[0] = 0.0
        known = rate_coordinates(rows, params, held, no_rate=True)

        negative = self._without_limits(data)

        found = prove_in(
            negative,
            (known.to, known.back, inside_and_known(known, self, data)),
            flat_of(params.size, [known.held[i](v) for i, v in held.items()]),
            start,
        )
        if found is None or not found[0].holds:
            return False
        rise = float(jacobian(negative)(found[1])[0])
        bend = float(hessian(negative)(found[1])[0, 0])
        return bool(bend > 0 and rise > 0.01 * bend**0.5)

    def _rate_absorbs(
        self, center: bool, data: SurpyvalData, fixed: dict
    ) -> bool:
        """Whether the Exponential baseline's rate takes in a constant
        among the covariates of ``data`` (#2049): whether the best fit
        with the constant is one without it.

        The hazard is ``rate + beta'Z``, and a constant moves the rate
        alone, but the rate is above 0. The fit about the covariate means
        has the mean hazard for its rate, which is above 0 whatever the
        coefficients, so it always takes the constant in. It gives the
        hazard at ``Z = 0``: above 0, that is the rate of the same fit
        about ``Z = 0``. At or below 0 (covariates far from 0, say) no
        rate is, and the constant's coefficient is needed. It is kept too
        where the centred fit is not a verified maximum."""
        if center:
            return True
        with ignoring_warnings(), collect_aliased():
            try:
                fit = self.fit(
                    data.x,
                    np.asarray(data.Z),
                    c=data.c,
                    n=data.n,
                    t=data.t,
                    fixed=dict(fixed) or None,
                    center=True,
                    w=data.w,
                )
            except ValueError:
                return False
        params = np.asarray(fit._eval_params(), dtype=float)
        at_0 = params[0] - params[1:] @ np.asarray(fit.center, dtype=float)
        return fit.maximum in PASSED_CHECKS and bool(at_0 > 0)

    # -- factory ----------------------------------------------------------

    @staticmethod
    def create(distribution: Any) -> AdditiveHazardsFitter:
        """
        Create a parametric additive hazards fitter for the given
        distribution.

        Parameters
        ----------
        distribution : ParametricFitter
            A surpyval parametric distribution (e.g. ``Weibull``,
            ``Exponential``).

        Returns
        -------
        AdditiveHazardsFitter
            A configured fitter with a ``.fit(x, Z, ...)`` method.
        """
        return AdditiveHazardsFitter(f"{distribution.name}AH", distribution)

    # -- fitting ----------------------------------------------------------

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
    ) -> ParametricRegressionModel:
        """
        Fit the parametric additive hazards model by maximum likelihood.

        Parameters
        ----------

        x : array_like
            The observed event times.
        Z : array_like
            The covariate matrix (one row per observation). Rows with a
            missing or infinite covariate are dropped, with a warning.
            On the Exponential baseline a constant column, or the last of
            several that add up to one, is aliased, as in the other
            regressions: the baseline's rate is a constant too. (Not
            where the fit needs it, the hazard at ``Z = 0`` being
            negative without it, nor where the fit without it is not a
            verified maximum.)
        c : array_like, optional
            The censoring indicators (0 observed, 1 right, -1 left, 2
            interval).
        n : array_like, optional
            The count of observations at each time.
        t : array_like, optional
            Truncation bounds: an (N, 2) array of the left and right
            truncation times of each observation.
        tl, tr : array_like or float, optional
            The left / right truncation times of each observation (or one
            for every observation), the columns of ``t``, which they
            replace (#662).
        init : array_like, optional
            Initial parameter values (baseline parameters followed by the
            covariate coefficients).
        fixed : dict, optional
            Parameters to hold fixed, by name.
        center : bool, optional
            ``False`` (the default) fits ``h_0(x) + beta'Z``, the baseline
            at ``Z = 0``. ``True`` fits ``h_0(x) + beta'(Z - center)``, the
            baseline at the covariate means (stored as ``model.center``),
            with ``init`` and ``fixed`` read there too. The two are
            different models: ``h_0`` plus a constant is not a hazard of
            the baseline's family (and for the Exponential the positivity
            bound moves), so, unlike the log-linear families, the additive
            model is never centred by default.
            About the means nothing is left of a constant column, nor of
            one of the indicators of every group, so its coefficient is
            aliased there (``nan``, with a warning), where the fit at
            ``Z = 0`` can estimate it.

        w : array_like or float, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``). The fit maximises the weighted
            (pseudo) likelihood and ``covariance()``, behind every Wald
            bound, is the robust (sandwich) covariance, as R's
            ``survreg(..., weights = w, robust = TRUE)``; the
            likelihood-ratio bounds and the information criteria refuse,
            and the bootstrap bounds resample the units with their
            weights (see :doc:`/Weighted Data`).

        Returns
        -------

        ParametricRegressionModel
            The fitted model. Warns if the fit ends on the boundary of its
            support (the hazard or its integral 0 at an observation) or on
            the positivity boundary (the hazard nearly zero at an observed
            failure), and raises if the optimiser cannot reach a finite
            likelihood.

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullAH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> c = np.zeros(100)
        >>> model = WeibullAH.fit(x=x, Z=Z, c=c)
        >>> model.params.round(3)
        array([9.332, 1.851, 0.086])
        """
        t = truncation_window(x, t, tl, tr)
        data, prep = self._prepared(
            functools.partial(
                prepare_regression_fit,
                self,
                x,
                Z,
                c,
                n,
                t,
                fixed=fixed,
                phi_bounds=LogLinearPhi.phi_bounds,
                phi_param_map=LogLinearPhi.make_param_map,
                center=center,
                w=w,
                absorbs=self._absorbs(center, fixed),
            ),
            init,
            fixed,
            (x, Z, t),
        )
        # Centred only with center=True (no ``kind``): the additive term
        # beta'Z does not reparameterise away from its origin, as the
        # baseline plus a constant leaves the baseline's family (#463).
        init, bounds, pmap, transform, inv_trans, const, fixed = prep[:7]
        centring = prep[7]
        bounded = False
        rate = family_of(self.dist) == "Exponential_" and is_own(self)
        if rate and refusal_wanted():
            Z_raw = np.asarray((centring.raw if centring else data).Z)
            names = sorted(pmap, key=pmap.__getitem__)
            cols = [j for j, name in enumerate(names) if name not in fixed]
            bounded = refuse_unlimited_rate(
                data,
                Z_raw[:, cols],
                (centring.center if centring else np.zeros(len(names)))[cols],
                self.dist.parameter_names[0] not in fixed,
                [names[j] for j in cols],
            )

        with np.errstate(all="ignore"):

            true_neg_ll = make_objective(self, data, inv_trans, const)

            def fun(params: npt.NDArray) -> Boxable:
                # Where the additive hazard goes non-positive the log-
                # likelihood is genuinely -inf; return a large finite penalty
                # (not a solver constraint) so the optimisers, the gradient
                # search too, stay where the model is valid rather than
                # stalling on nan gradients. The initial guess (beta = 0) has
                # the strictly-positive baseline hazard, so it is valid.
                val = true_neg_ll(params)
                return val if np.isfinite(val) else 1e15

            n_obs = float(np.sum(data.n))
            coefs = free_coefficients(self, fixed, pmap)
            floor = self._search_floor(data, np.size(init), coefs, fixed)
            free = free_parameters(self, fixed, pmap)
            res, converged, held = self._search(
                data,
                fun,
                true_neg_ll,
                init,
                n_obs,
                floor,
                (lambda u: inv_trans(const(u)), free, bounds),
            )
            other, rise = self._at_another_shape(
                data,
                fun,
                true_neg_ll,
                (res, converged, held),
                n_obs,
                floor,
                (transform, lambda u: inv_trans(const(u)), free, bounds),
                fixed,
                pmap,
            )
            if other is not None:
                res, converged, held = other
            if converged:
                res, converged = finished_answer(
                    true_neg_ll, res, n_obs, floor
                )
            gap, settled, denied = None, False, False
            if not estimates_only_active():
                proven = self._proven(
                    data,
                    true_neg_ll,
                    res,
                    n_obs,
                    floor,
                    (transform, lambda u: inv_trans(const(u)), free, bounds),
                )
                if proven is not None:
                    res, settled, gap, held = proven
                    converged, held = settled, held if settled else None
                else:
                    seen, denied = self._proven_in_windows(
                        true_neg_ll,
                        res,
                        converged,
                        data,
                        (transform, lambda u: inv_trans(const(u))),
                        free,
                    )
                    if seen is not None:
                        res, gap = seen.res, seen.gap
                        converged, settled, held = True, True, None

            params = inv_trans(const(res.x))

            # The penalty above can leave the optimiser at the edge of the
            # valid region; recompute the unpenalised likelihood and fail if
            # it is not finite (the additive hazard could not be kept
            # positive at the optimum).
            final_neg_ll = float(true_neg_ll(res.x))
        if not np.isfinite(final_neg_ll):
            raise ValueError(
                "The additive hazards fit could not keep the hazard "
                "h_0(x) + beta'Z positive at every observed time. A "
                "proportional hazards model{} keeps the hazard "
                "positive by construction and may be more appropriate for "
                "this data.".format(ph_model_named(self.dist))
            )
        # One warning: a likelihood with no finite maximum in a coefficient
        # (a level with no events drives it to -inf, the likelihood rising
        # linearly, #392) says so, and that is why the fit also ends on the
        # boundary or unverified. Otherwise a fit on the boundary of the
        # support, or at the positivity boundary, says so in its own words,
        # and any other that is not a maximum says that.
        find = functools.partial(
            find_ridge, self, data, params, set(range(len(params))) - set(free)
        )
        moved = [j - self.k_dist for j in free if j >= self.k_dist]
        given = any(v == v and v != 0 for v in fixed.values())

        def shown(ridge: Ridge) -> bool:
            # (measured from their means the covariates are rounded; and a
            # user's own class or law can have any likelihood)
            if given or center or not is_own(self):
                return False
            start = float(self.dist.support[0])
            return gathers_last(data, start, ridge, moved)

        at = None
        level = self._constant_as_high(data, fixed, final_neg_ll)
        if level is None and (held is not None or not settled):
            at = self._warn_if_on_support_boundary(
                data, params, held, find, shown
            )
        if level is not None:
            verdict = SearchVerdict(
                res,
                "no finite maximum",
                None,
                [],
                _TO_A_CONSTANT[family_of(self.dist)],
            )
        elif at is not None or settled:
            # On the boundary, at its maximum (``held``) or short of it,
            # which the search's checks take for a likelihood still rising
            # (said in its own words); or settled, which they cannot better.
            verdict = SearchVerdict(
                res,
                reached(settled or held is not None, proven=gap is not None),
                search_derivatives(true_neg_ll, res.x),
                [],
            )
        else:
            verdict = judge_search(
                true_neg_ll, res, coefs, init, n_obs, verified=converged
            )
            verdict = _if_it_goes_on(true_neg_ll, verdict, coefs, n_obs, floor)
            verdict = unless_level(
                true_neg_ll, verdict, data, self.dist, COVARIATES
            )
            if bounded and verdict.no_maximum:
                # (the search stopped on the edge of the model: no
                # coefficient that the data determine runs off)
                verdict = verdict._replace(
                    maximum="unverified", runaway=[], baseline=()
                )
                converged = False
            reason = below_floats(self, data, params)
            if reason is not None and verdict.maximum in PASSED_CHECKS:
                verdict = verdict._replace(maximum="unverified")
                warn_unverified("The additive hazards fit", reason)
        ran_off = False
        if level is None and at is None and gap is None:
            # (a scale that runs off as failures become rare: #2400)
            judged = verdict.maximum
            verdict = held_to_a_limit(
                verdict._replace(
                    res=OptimizeResult(x=res.x, fun=final_neg_ll)
                ),
                data,
                self,
                fixed,
                bounds[self.k_dist :],
                lambda: rarer_hazards(self, data, params),
                # (one that is out of floats has said so)
                unverified_too=below_floats(self, data, params) is None,
            )._replace(res=res)
            ran_off = verdict.maximum != judged
        maximum = verdict.maximum
        no_maximum = verdict.no_maximum
        if denied and maximum in PASSED_CHECKS:
            maximum = "unverified"
            self._say_short(data, params, free, center, UNPROVEN)
        if level is not None:
            self._say_constant_as_high(data, params, level)
        elif verdict.no_maximum or ran_off:
            say_verdict(
                verdict,
                dist=getattr(self.dist, "name", ""),
                values=dict(zip(self.param_map, params)),
                data=data,
            )
        elif (
            at is None
            and not self._warn_if_on_positivity_boundary(
                data, params, converged
            )
            and not converged
        ):
            # (one held by the barrier says so in its own words)
            self._say_short(data, params, free, center)
        lost = set(range(len(params))) - set(free)
        if (maximum == "not proven" and is_own(self)) and (
            find() is not None
            or rises_earlier(self, data, params, lost) is not None
        ):
            # The likelihood has no highest point (``_ridge``,
            # ``_earlier_ridge``)
            maximum = "local maximum"

        if rise is not None and maximum == "not proven":
            maximum = "local maximum"
            warn_local_maximum(
                "the log-likelihood is higher by about "
                f"{as_weighted(rise, data.n, data.w):.3g} at another shape, "
                "where the search ended at no peak",
                "The estimates are those of the peak that it reached first",
                "see `maximum_check()` for the other parameters",
            )

        # beta'Z is added to the hazard: the link has no multiplier phi.
        reg_model = CovariateLink("Additive [beta'Z]", pmap)

        model = assemble_regression_model(
            self,
            ADDITIVE_HAZARD,
            reg_model,
            data,
            res,
            params,
            bounds,
            pmap,
            fixed,
            neg_ll=final_neg_ll,
            centring=centring,
        )
        model.maximum = maximum
        model.maximum_gap = as_weighted(gap, data.n, data.w)
        model.held_at = at
        # The exact information for the model's covariance (#392).
        keep_information(
            model,
            no_maximum,
            verdict.derivatives,
            inv_trans,
            const,
            res.x,
            centring,
        )
        return model
