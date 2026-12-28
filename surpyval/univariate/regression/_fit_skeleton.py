"""Shared ``fit()`` plumbing for the parametric regression families.

PH, AFT, PO and (parametric) AH used to carry five copy-pasted versions
of the same skeleton — data prep, the #251 param-map offset merge,
``bounds_convert``, optimisation, and model assembly — which had already
drifted (different optimiser ladders, only some families setting
``dist_params``/``phi_params``). The skeleton now lives here once; each
family supplies only its optimiser strategy and covariate-link object
(#295). The Accelerated Life parameter-substitution fitter remains
separate: its life-model parameter juggling does not fit this shape.
"""

import contextlib
import copy
import functools
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from autograd import elementwise_grad, jacobian
from autograd.differential_operators import make_vjp
from autograd.tracer import isbox
from scipy.optimize import OptimizeResult, minimize

from surpyval.univariate.parametric.fitters import (
    Gradient,
    bounds_convert,
    is_local_minimum,
    minimize_with_gradient,
    preconditioned_bfgs,
)
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    best_limit,
    runs_off,
)
from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    flat_of,
    in_the_set,
    prove_in,
    regression_coordinates,
    spline_coordinates,
)
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.univariate.parametric.fitters.gamma_proof import (
    AT_A_REGRESSION,
    Lives,
    regression_gap,
)
from surpyval.univariate.parametric.fitters.runaway import (  # noqa: F401
    LOG_MAX,
    at_rest,
    rises_on,
    rises_straight,
    runaway_coefficients,
    runaways_in_units,
    search_derivatives,
)
from surpyval.univariate.parametric.parametric_fitter import Boxable, Numeric
from surpyval.utils import (
    check_covariate_rows,
    finite_covariate_mask,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.covariates import (
    coefficient_floor,
    coefficient_names,
    in_age_units,
)
from surpyval.utils.fitter_repr import FitterRepr, baseline_name
from surpyval.utils.linalg import finite_pinv
from surpyval.utils.maximum_check import existence
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    UNPROVEN,
    NoFiniteMaximumError,
    estimates_only_active,
    forget_no_maximum,
    maximum_warnings_quiet,
    no_maximum_said,
    reached,
    warn_local_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.numeric import solve_bracketed
from surpyval.utils.rng import as_generator
from surpyval.utils.rows_as_read import known_to_have_failed
from surpyval.utils.silent_rows import telling
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.weights import as_weighted

from . import _direct_logistic, _direct_weibull
from ._aliasing import (
    Rows,
    aliased_columns,
    constant_columns,
    fit_columns,
    warn_aliased,
)
from ._baseline_profile import filled_derivatives, to_log, walk_profile
from ._count_life import is_discrete
from ._covariate_link import CovariateLink
from ._covered import (
    best_start,
    closes_on_one_age,
    nothing_bounded,
    rises_without_limit,
)
from ._covering import shown_to_exist
from ._every_peak import (
    Peaks,
    Top,
    goes_on,
    held_shape_coordinates,
    higher_place,
    keep_other_peaks,
    knows_the_ends,
    only_near,
    peaks_of,
    to_go_on_to,
)
from ._far_start import (
    STARTS_INSIDE,
    FarStart,
    can_begin_below,
    constant_hazard,
    far_start,
    inside_starts,
    is_far,
    law_of,
    without_windows,
)
from ._grouped_ages import grouped_coordinates, lost_quietly
from ._likelihood import tail_is_known
from ._log_age import name_of_ours
from ._no_maximum import (
    COVARIATES,
    LIFE,
    SEARCHED_TWICE,
    Answer,
    baseline_start,
    covariates_separate,
    one_look_start,
    own_search,
    refusal_wanted,
    refuse_level,
    refuse_no_maximum,
)
from ._ran_off import names_of
from ._rare_groups import (
    Better,
    RareGroups,
    as_failures_become_rare,
    better_answer,
    log_likelihood_with_care,
)
from ._robust import note_source_rows
from ._second_peak import HIGHER, higher_peak, in_logs, is_truncated
from ._user_bounds import (
    best_within,
    near_a_limit,
    off_the_limits,
    run_off_still,
    warn_on_its_bounds,
)
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)
from .parametric_regression_model import ParametricRegressionModel


class LogLinearPhi(CovariateLink):
    """The ``exp(beta'Z)`` covariate link shared by PH, AFT and PO —
    previously defined inline in at least seven places (#295).

    ``name`` must match the family's serialisation tag exactly (PH
    historically uses ``e^`` where AFT/PO use ``exp``), so it is a
    constructor argument.
    """

    #: The two historical serialisation names for this link: PH models
    #: are serialised with ``e^``, AFT and PO with ``exp``. Both spell
    #: the same function.
    NAME_E = "Log Linear [e^(beta'Z)]"
    NAME_EXP = "Log Linear [exp(beta'Z)]"

    def __init__(self, name: str, phi_param_map: dict[str, int]) -> None:
        super().__init__(name, phi_param_map)

    @staticmethod
    def phi(Z: Numeric, *params: Boxable) -> Boxable:
        # A coefficient running off on separated data makes beta'Z large;
        # exp overflows to inf, the right limit (survival 0), and must not
        # leak numpy's raw overflow warning (principle 22).
        with np.errstate(over="ignore"):
            return np.exp(np.dot(Z, np.array(params)))

    @staticmethod
    def phi_bounds(Z: npt.NDArray) -> tuple:
        return ((None, None),) * Z.shape[1]

    @staticmethod
    def make_param_map(
        Z: npt.NDArray, taken: "Iterable[str]" = ()
    ) -> dict[str, int]:
        """One coefficient per column of ``Z``, named by its column where
        the fit has the names (:func:`._aliasing.fit_columns`), else
        ``coef_j``, unique among themselves and ``taken`` (the baseline's
        parameters; :func:`~surpyval.utils.covariates.coefficient_names`,
        #614)."""
        return coefficient_map(Z, taken)


def coefficient_map(
    Z: npt.NDArray, taken: "Iterable[str]" = ()
) -> dict[str, int]:
    """:meth:`LogLinearPhi.make_param_map`: one coefficient per column of
    ``Z``, by name, with its column's number (#614)."""
    names = coefficient_names(Z.shape[1], fit_columns(), taken)
    return {name: j for j, name in enumerate(names)}


def per_column_map(pmap: dict, p: int) -> bool:
    """Whether the covariate parameters ``pmap`` were named by a custom
    ``phi_param_map`` the way coefficients were named before v0.23,
    ``beta_j`` for column ``j`` of ``p``: a custom link that names them so
    is treated, as it was, as one coefficient per column."""
    return pmap == {f"beta_{j}": j for j in range(p)}


def split_log_linear(
    fitter: Any, x: Numeric, Z: Numeric, params: tuple
) -> "tuple[Numeric, tuple, Boxable]":
    """``(x, dist_params, phi)`` for a covariate-function evaluation of
    the AFT and PO fitters: ``x`` as a 1-D float array, the distribution
    parameters (the first ``fitter.k_dist`` of ``params``) and the
    multiplier ``fitter._phi(Z, *coefficients)`` for ``Z`` read as rows.
    The parameters stay autograd values, so the likelihood built from
    them can be differentiated; and so do ages that are one, for the slope
    in them (``parametric._since_entry``)."""
    x = np.atleast_1d(x if isbox(x) else np.asarray(x, dtype=float))
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    k = fitter.k_dist
    return x, params[:k], fitter._phi(Z, *params[k:])


def make_objective(
    fitter: Any, data: SurpyvalData, inv_trans: Callable, const: Callable
) -> Callable:
    """The optimiser objective every regression fitter used to build
    inline: the fitter's negative log-likelihood evaluated in the
    transformed (unconstrained, fixed-parameters-removed) search space.

    A ``functools.partial`` of a module-level function rather than a
    closure, so the accelerated life model, which keeps it as ``fun``,
    pickles (#573). The rows that say nothing about the life are left out
    (``utils.silent_rows``).
    """
    return functools.partial(
        _objective, fitter, telling(data, fitter), inv_trans, const
    )


def _objective(
    fitter: Any,
    data: SurpyvalData,
    inv_trans: Callable,
    const: Callable,
    params: npt.NDArray,
) -> Boxable:
    """``make_objective``'s objective at ``params``."""
    return fitter.neg_ll(data, *inv_trans(const(params)))


class BaselineInversionMixin:
    """The time at which a fitter's parametric baseline (``self.dist``)
    reaches a cumulative hazard: the step every inverse-transform sampler
    of the log-linear families (PH, AFT, PO) ends with."""

    dist: Any

    def _invert_cumulative_hazard(
        self, h: npt.NDArray, dist_params: npt.NDArray
    ) -> npt.NDArray:
        """
        The times at which the baseline cumulative hazard reaches ``h``.

        ``S(x|Z) = S0(x)^phi``, so a draw ``U`` of the survival is reached
        where ``H0(x) = -log(U) / phi``. Through the quantile function that
        is ``qf(1 - exp(-h))``; for a very small hazard multiplier ``h`` is
        so large that ``1 - exp(-h)`` rounds to 1 and ``qf`` returns
        ``inf``, although the time is finite. Those draws are solved on
        ``log H0(x) = log h`` directly, all at once (#585: a ``brentq``
        per draw took 2.4 s for 2000 draws), to ``rtol=1e-12``. A draw
        whose time is beyond the largest float (the bracket doubles to
        ``inf``) is ``inf``, as ``qf`` gives; the search raised there.
        On a discrete baseline each is the first count to reach ``h``.
        """
        h = np.asarray(h, dtype=float)
        with onp.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out = np.asarray(
                self.dist.qf(-np.expm1(-h), *dist_params), dtype=float
            )
        lost = np.flatnonzero(~np.isfinite(out) & np.isfinite(h))
        if lost.size:
            out = out.copy()
            solved = self._solve_log_cumulative_hazard(
                onp.log(h[lost]), dist_params
            )
            if is_discrete(self.dist):
                solved = onp.ceil(solved)
            out[lost] = solved
        return out

    def _solve_log_cumulative_hazard(
        self, target: npt.NDArray, dist_params: npt.NDArray
    ) -> npt.NDArray:
        """The times at which ``log H0(x)`` reaches each ``target``: each
        upper bracket doubles from the baseline median (or 1) until it is
        reached, the lower end half of it; then all are solved together."""

        def gap(t: npt.NDArray, sel: Any) -> npt.NDArray:
            with onp.errstate(all="ignore"):
                H = onp.asarray(self.dist.Hf(t, *dist_params), dtype=float)
                return onp.log(H) - target[sel]

        start = float(self.dist.qf(0.5, *dist_params))
        upper = onp.full(target.shape, max(start, 1.0))
        reached = onp.zeros(target.shape, dtype=bool)
        active = onp.arange(target.size)
        for _ in range(2000):
            if not active.size:
                break
            hit = gap(upper[active], active) >= 0
            reached[active[hit]] = True
            active = active[~hit]
            with onp.errstate(over="ignore"):
                upper[active] *= 2.0
            active = active[onp.isfinite(upper[active])]
        out = onp.full(target.shape, onp.inf)
        k = onp.flatnonzero(reached)
        hi = upper[k]
        lo = onp.where(hi > start, hi / 2.0, 0.0)
        g_lo, g_hi = gap(lo, k), gap(hi, k)
        out[k] = onp.where(g_lo == 0, lo, hi)
        open_ = (g_lo < 0) & (g_hi > 0)
        if open_.any():
            sel = k[open_]
            out[sel] = solve_bracketed(
                lambda t, s: gap(t, sel[s]),
                lo[open_],
                hi[open_],
                g_lo[open_],
                g_hi[open_],
                xtol=1e-300,
                rtol=1e-12,
            )
        return out


class MirroredDistributionAttrs(FitterRepr):
    """Class-level declarations for the attributes
    :func:`mirror_distribution` sets, so a fitter that inherits this
    alongside its other mixins has them visible to the type checker; and
    the fitter's ``repr``, ``WeibullAFT: accelerated failure time fitter
    (Weibull baseline)`` (#614)."""

    dist: Any
    k_dist: int
    bounds: tuple
    support: tuple
    parameter_names: list
    param_map: dict
    #: The end of the public name of a family's fitter after its
    #: distribution's, for a fitter without a ``name`` (``WeibullAFT``).
    name_suffix: str = ""

    def _repr_name(self) -> str:
        name = getattr(self, "name", None)
        if isinstance(name, str) and name:
            return name
        return str(getattr(self.dist, "name", "")) + self.name_suffix

    def _repr_details(self) -> "list[str]":
        return baseline_name(self)


def mirror_distribution(fitter: Any, distribution: Any) -> None:
    """Copy a distribution's metadata onto a regression fitter.

    Every parametric regression fitter starts by mirroring the same six
    attributes of its underlying distribution -- ``dist``, ``k_dist``,
    ``bounds``, ``support``, ``parameter_names`` and the name-to-index
    ``param_map`` -- and each family's ``__init__`` carried the block
    verbatim. The ``*_dist`` method aliases stay with each family: which
    ones it needs depends on which identities it implements.
    """
    fitter.dist = distribution
    fitter.k_dist = len(distribution.parameter_names)
    fitter.bounds = distribution.bounds
    fitter.support = distribution.support
    fitter.parameter_names = distribution.parameter_names
    fitter.param_map = {
        v: i for i, v in enumerate(distribution.parameter_names)
    }


class HazardIdentitiesMixin:
    """The standard survival identities in terms of ``Hf``/``hf``.

    Any fitter defining ``Hf(x, Z, *params)`` and ``hf(x, Z, *params)``
    gets ``sf``/``ff``/``df`` and their logs from here instead of
    carrying its own copy (#297). ``ff`` uses ``-expm1(-H)``, which
    stays accurate when ``H`` is tiny (the deep left tail), and
    ``log_df = log(h) - H`` avoids exponentiating and re-logging. For
    additive-hazard models the hazard can be driven non-positive, in
    which case ``log_df`` is nan and the optimiser rejects the point, so
    the fit stays where the hazard is positive at every failure.
    """

    def mpp_x_transform(self, x: Numeric, gamma: Boxable = 0) -> Boxable:
        # Probability-plot x axis: a location shift is the only x
        # transform any of these hazard-based fitters uses.
        return x - gamma

    if TYPE_CHECKING:
        # The host class supplies these; declared rather than defined so
        # a fitter that forgets one gets the AttributeError that names
        # it (the same pattern as ParametricFitter's contract block).
        def Hf(self, x: Any, Z: Any, *params: Any) -> Any: ...
        def hf(self, x: Any, Z: Any, *params: Any) -> Any: ...

    def sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Survival function at ``x`` for covariates ``Z``,
        :math:`R(x \\mid Z) = e^{-H(x \\mid Z)}`.

        ``params`` are the distribution parameters followed by the
        covariate coefficients, in the order of a fitted model's
        ``params``. A fitted model's own ``sf(x, Z)`` supplies them.
        """
        return np.exp(-self.Hf(x, Z, *params))

    def ff(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Failure (CDF) function at ``x`` for covariates ``Z``,
        :math:`F(x \\mid Z) = 1 - e^{-H(x \\mid Z)}`. ``params`` as for
        :meth:`sf`.
        """
        return -np.expm1(-self.Hf(x, Z, *params))

    def df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Density at ``x`` for covariates ``Z``,
        :math:`f(x \\mid Z) = h(x \\mid Z) e^{-H(x \\mid Z)}`. ``params`` as
        for :meth:`sf`.

        Far in the upper tail, where :math:`H` is so large that
        :math:`e^{-H}` underflows to 0, the density is 0, also where the
        hazard itself has overflowed to ``inf`` (a large Weibull shape, or
        a covariate far from 0): it is not ``inf * 0`` (#714).
        """
        h = self.hf(x, Z, *params)
        sf = np.exp(-self.Hf(x, Z, *params))
        # The families here have h(x) e^{-H(x)} -> 0 as H(x) -> inf (a
        # Weibull's is beta / x * H e^{-H}): an overflowed hazard next to
        # an underflowed survival is a density of 0.
        gone = np.isposinf(h) & (sf == 0)
        if not np.any(gone):
            return h * sf
        with np.errstate(invalid="ignore"):
            return np.where(gone, 0.0, h * sf)

    def log_sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return -self.Hf(x, Z, *params)

    def log_ff(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return np.log(self.ff(x, Z, *params))

    def log_df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return np.log(self.hf(x, Z, *params)) - self.Hf(x, Z, *params)


# -- covariate centring (#463) ------------------------------------------------
#
# A log-linear link evaluates exp(beta'Z), which on a covariate far from 0
# (a year, a date as a day count) overflows at the optimiser's first trial
# steps, and the fit wandered off to a wrong answer silently (a WeibullPH
# beta of 0.0247 instead of 0.907 with 2000 added to the covariate).
#
# ``fit(..., center=True)`` fits on Z - center, center the n-weighted
# covariate means, as CoxPH does (#459), and the model keeps its baseline
# there (``model.center``): exp(beta'(Z - center)) stays near 1 on the data
# whatever the covariates' origin. That works for every family and link.
#
# By default the baseline is reported at Z = 0, as it always was. For the
# family/link pairs below, centring is an exact reparameterisation -- the
# model with its baseline at the centre is the model with its baseline at
# Z = 0, with the baseline parameters moved by the linear predictor at the
# centre, s = beta'center -- so the fit still runs on centred covariates,
# and its parameters are mapped back to Z = 0, where they must be
# representable (else the fit says so, and points to ``center=True``).
# Each entry maps the distribution parameters at the centre to those at
# Z = 0 (the map with -s is its inverse) and names the parameters it moves.
#
# - PH, H(x | Z) = exp(beta'Z) H0(x): H0 at Z = 0 is exp(-s) times H0 at
#   the centre -- a scale change for Weibull, Rayleigh and Exponential, a
#   change of rate for Gompertz, a location shift for Gumbel (H0 =
#   exp((x - mu) / sigma)). DiscreteWeibull (H0 = -x^beta log q) and
#   Geometric (H0 = -x log(1 - p)) are the same on whole counts.
# - AFT, H(x | Z) = H0(exp(beta'Z) x): time at Z = 0 is time at the
#   centre scaled by exp(s), so any scale family maps (a scale parameter
#   times exp(s), a rate times exp(-s), a log-time location plus s, and
#   both location and scale times exp(s) for a distribution on the whole
#   line).
# - PO, S/F(x | Z) = exp(beta'Z) S/F_0(x): the survival odds at Z = 0 are
#   exp(-s) times those at the centre, a scale change for LogLogistic
#   (odds (x / alpha)^-beta) and a location shift for Logistic (odds
#   exp(-(x - mu) / sigma)).
#
# Every other pair (LogNormal, Gamma, Normal or Logistic PH, and PO with
# any baseline but those two) is not closed under the change: the model
# with its baseline at the covariate means is a different model from the
# one with its baseline at 0, with a different maximum likelihood. By
# default those are fitted at Z = 0 as they always were, on the
# covariates as given, as are the additive hazards models, whose term
# beta'Z has no exp to overflow. On covariates far from 0 such a fit may
# fail; ``center=True`` is the way round it.


def origin_entry(kind: str | None, dist: Any) -> Any:
    """The :data:`ORIGIN_MAPS` entry of ``kind`` with the built-in
    distribution ``dist``, or ``None``. A distribution of the user's own has
    none, whatever its name: the maps read the built-in's parameters in the
    built-in's order, which a custom one named ``"Gompertz"`` (H = nu
    (e^{bx} - 1), parameters ``nu, b``) does not share."""
    return ORIGIN_MAPS.get((kind or "", name_of_ours(dist)))


def _ph_weibull(p: Any, s: Any) -> list:
    return [p[0] * np.exp(s / p[1]), p[1]]


def _rate_down(p: Any, s: Any) -> list:
    return [p[0] * np.exp(-s)]


def _survives_count_1(p: Any, s: Any) -> list:
    return [np.exp(np.exp(-s) * np.log(p[0])), *p[1:]]


def _fails_on_a_count(p: Any, s: Any) -> list:
    return [-np.expm1(np.exp(-s) * np.log1p(-p[0]))]


def _first_scale_up(p: Any, s: Any) -> list:
    return [p[0] * np.exp(s), *p[1:]]


def _both_scale_up(p: Any, s: Any) -> list:
    return [p[0] * np.exp(s), p[1] * np.exp(s)]


ORIGIN_MAPS: "dict[tuple[str, str], tuple[tuple[int, ...], Callable]]" = {
    (PROPORTIONAL_HAZARD, "Weibull"): ((0,), _ph_weibull),
    (PROPORTIONAL_HAZARD, "Exponential"): ((0,), _rate_down),
    (PROPORTIONAL_HAZARD, "DiscreteWeibull"): ((0,), _survives_count_1),
    (PROPORTIONAL_HAZARD, "Geometric"): ((0,), _fails_on_a_count),
    (PROPORTIONAL_HAZARD, "Rayleigh"): (
        (0,),
        lambda p, s: [p[0] * np.exp(s / 2.0)],
    ),
    (PROPORTIONAL_HAZARD, "Gompertz"): (
        (1,),
        lambda p, s: [p[0], p[1] * np.exp(-s)],
    ),
    (PROPORTIONAL_HAZARD, "Gumbel"): (
        (0,),
        lambda p, s: [p[0] + p[1] * s, p[1]],
    ),
    (ACCELERATED_FAILURE_TIME, "Weibull"): ((0,), _first_scale_up),
    (ACCELERATED_FAILURE_TIME, "Exponential"): ((0,), _rate_down),
    (ACCELERATED_FAILURE_TIME, "Rayleigh"): ((0,), _first_scale_up),
    (ACCELERATED_FAILURE_TIME, "LogLogistic"): ((0,), _first_scale_up),
    (ACCELERATED_FAILURE_TIME, "ExpoWeibull"): ((0,), _first_scale_up),
    (ACCELERATED_FAILURE_TIME, "Gamma"): (
        (1,),
        lambda p, s: [p[0], p[1] * np.exp(-s)],
    ),
    (ACCELERATED_FAILURE_TIME, "LogNormal"): (
        (0,),
        lambda p, s: [p[0] + s, p[1]],
    ),
    (ACCELERATED_FAILURE_TIME, "Gompertz"): (
        (0, 1),
        lambda p, s: [p[0] * np.exp(-s), p[1] * np.exp(-s)],
    ),
    (ACCELERATED_FAILURE_TIME, "InverseGaussian"): ((0, 1), _both_scale_up),
    (ACCELERATED_FAILURE_TIME, "BirnbaumSaunders"): (
        (1,),
        lambda p, s: [p[0], p[1] * np.exp(s)],
    ),
    (ACCELERATED_FAILURE_TIME, "GeneralizedF"): (
        (0,),
        lambda p, s: [p[0] + s, *p[1:]],
    ),
    (ACCELERATED_FAILURE_TIME, "GeneralizedGamma"): (
        (0,),
        lambda p, s: [p[0] + s, *p[1:]],
    ),
    (ACCELERATED_FAILURE_TIME, "Normal"): ((0, 1), _both_scale_up),
    (ACCELERATED_FAILURE_TIME, "Logistic"): ((0, 1), _both_scale_up),
    (ACCELERATED_FAILURE_TIME, "Gumbel"): ((0, 1), _both_scale_up),
    (ACCELERATED_FAILURE_TIME, "GumbelLEV"): ((0, 1), _both_scale_up),
    # The spline baselines (RoystonParmarRegression): a constant in the
    # linear predictor is a shift of the spline's intercept, down for
    # log H and up for the logit of F (PO multiplies the survival odds).
    (PROPORTIONAL_HAZARD, "RoystonParmar"): (
        (0,),
        lambda p, s: [p[0] - s, *p[1:]],
    ),
    (PROPORTIONAL_ODDS, "RoystonParmar"): (
        (0,),
        lambda p, s: [p[0] + s, *p[1:]],
    ),
    (PROPORTIONAL_ODDS, "LogLogistic"): (
        (0,),
        lambda p, s: [p[0] * np.exp(-s / p[1]), p[1]],
    ),
    (PROPORTIONAL_ODDS, "Logistic"): (
        (0,),
        lambda p, s: [p[0] - p[1] * s, p[1]],
    ),
}

#: The hint every refusal below ends with.
_CENTER_HINT = (
    "Fit with center=True to report the baseline at the covariate means "
    "(model.center) instead, or move the covariates nearer 0."
)


def _runaway_clause(
    runaway: "list[int] | None",
    baseline: "tuple[str, ...]",
    dist: str,
    at_means: "tuple[str, ...]" = (),
    survivors: bool = True,
) -> "tuple[str, str]":
    """``(what, advice)`` for the refusal of :meth:`Centring.finish`: the
    coefficients (their numbers) and the baseline's parameters (their
    names, #714) the search found running off. Those of ``at_means``
    (parameters the move to Z = 0 shifts) are said to run on at the
    covariate means, where the search ran: the model reports them at
    Z = 0, where they may not (#777). ``survivors``:
    :func:`has_survivors`."""
    parts, advice = [], []
    if runaway:
        why = " (a covariate that separates the events from the survivors)"
        parts.append(
            "coefficient(s) {} grow without bound{}".format(
                runaway, why if survivors else ""
            )
        )
        advice.append("remove or coarsen the covariate")
    dist = dist or "distribution"
    same = tuple(name for name in baseline if name not in at_means)
    moved = tuple(name for name in baseline if name in at_means)
    if same:
        parts.append(
            "the {} baseline's {} run{} on, towards a limit of the family "
            "that none of its members reaches".format(
                dist, ", ".join(same), "s" if len(same) == 1 else ""
            )
        )
    if moved:
        parts.append(
            "the {} baseline's {} at the covariate means, where the fit "
            "runs, run{} on".format(
                dist, ", ".join(moved), "s" if len(moved) == 1 else ""
            )
        )
    if baseline:
        advice.append("compare the fits with other baselines")
    return ", and as ".join(parts), " or ".join(advice)


def _named(i: int, names: "tuple[str, ...]") -> str:
    """The name of parameter ``i`` of a fit whose baseline's parameters are
    ``names``: a coefficient after them, by its number."""
    if i < len(names):
        return names[i]
    return f"coefficient {i - len(names)}"


def _plain(values: npt.ArrayLike) -> str:
    """Values for a message, plainly (no numpy repr): ``[1.5, 2e+04]``."""
    return "[{}]".format(
        ", ".join(f"{float(v):.4g}" for v in np.ravel(np.asarray(values)))
    )


def _pairs(names: "tuple[str, ...]", values: npt.ArrayLike) -> str:
    """``alpha = 2, beta = 1.5``: named values for a message."""
    flat = np.ravel(np.asarray(values, dtype=float))
    return ", ".join(
        f"{name} = {float(v):.4g}" for name, v in zip(names, flat)
    )


class BaselineAtOriginError(ValueError):
    """A fit's baseline at covariates of 0 is past the largest number there
    is, although the fit at the covariates' means is a good one."""


def baseline_at_origin_error(
    what: str,
    center: npt.ArrayLike,
    lp_center: float,
    log_ratio: float,
    why: str = "",
    lp: "npt.ArrayLike | None" = None,
    hint: str = _CENTER_HINT,
) -> ValueError:
    """The refusal of a semi-parametric baseline fitted at the covariate
    means that cannot be moved to ``Z = 0`` (#463): the ``what`` (``"baseline
    hazard"``, ...) at ``Z = 0`` is ``exp(log_ratio)`` times that at the
    ``center``, where the linear predictor is ``lp_center``, and over- or
    underflows. ``why`` adds a reason in brackets. Cox, the semi-parametric
    proportional odds model and Fine-Gray raise it; the parametric fits'
    :meth:`Centring.finish` has its own, as their baseline moves through
    its parameters.

    ``lp`` are the linear predictors ``beta'Z`` of the rows as given,
    passed where the move itself is representable: where one is too
    large for ``exp`` (``LOG_MAX``), the refusal says that instead of
    blaming the move (#777). ``hint``
    ends it: by default, to fit with ``center=True``."""
    rows = np.ravel(np.asarray(lp, dtype=float)) if lp is not None else []
    far = [v for v in rows if not abs(v) < LOG_MAX]
    if far:
        return ValueError(
            "The {} at Z = 0 cannot be represented for these covariates: "
            "exp(beta'Z) on the covariates as given over- or underflows "
            "(beta'Z reaches {:.4g}; at their means, {}, it is "
            "{:.4g}){}. {}".format(
                what,
                max(far, key=abs),
                _plain(center),
                lp_center,
                why,
                hint,
            )
        )
    return ValueError(
        "The {} at Z = 0 cannot be represented for these covariates: their "
        "means are {} and the linear predictor there is beta'center = "
        "{:.4g}, so the baseline at Z = 0 is exp({:.4g}) times that at the "
        "means, which over- or underflows{}. {}".format(
            what,
            _plain(center),
            lp_center,
            log_ratio,
            why,
            hint,
        )
    )


def covariate_center(Z: npt.ArrayLike, n: npt.ArrayLike) -> npt.NDArray:
    """The ``n``-weighted mean of the covariate rows, where a centred fit
    puts its baseline (#459, #463).

    Every regression fit centres on it where it can: ``exp(beta'Z)`` then
    stays near 1 for the rows of the data instead of overflowing on a
    column far from 0 (a year, a date as a day count). The Cox partial
    likelihood depends on the covariates only through their differences
    within a risk set, so its coefficients are unchanged; with
    ``center=True`` the model keeps its baseline at this point and
    predicts with ``exp(beta'(Z - center))``, as R's ``coxph``, lifelines
    and scikit-survival do (for start-stop data R's mean is over the
    interval rows, as here).
    """
    Z_arr = np.asarray(Z, dtype=float)
    n_arr = np.asarray(n, dtype=float).reshape(-1)
    return np.dot(n_arr, Z_arr) / n_arr.sum()


class Centring:
    """A fit on the centred covariates ``Z - center``.

    With ``move`` (a map of :data:`ORIGIN_MAPS`) the fitted parameters are
    moved to ``Z = 0`` afterwards: ``to_origin`` moves a full parameter
    vector (distribution parameters, then coefficients) from the centre to
    ``Z = 0``, and ``from_origin`` back. Without, the model keeps its
    baseline at the centre (``fit(..., center=True)``).
    """

    #: The data as given (uncentred covariates), which the fitted model
    #: keeps; set by :func:`prepare_regression_fit`.
    raw: "SurpyvalData | None" = None
    #: The units, where ``raw`` holds stretches of their lives.
    units: "SurpyvalData | None" = None
    #: Whether ``e^(beta'Z)`` multiplies the odds (:meth:`_odds_are_lost`).
    odds: bool = False

    def __init__(
        self,
        center: npt.NDArray,
        k_dist: int,
        move: "Callable | None" = None,
        moved: "tuple[int, ...]" = (),
    ):
        self.center = np.asarray(center, dtype=float)
        self.k_dist = k_dist
        self._move = move
        #: The baseline's parameters (their indices) that ``move`` moves.
        self.moved = moved

    @classmethod
    def plan(
        cls,
        fitter: Any,
        kind: "str | None",
        Z: npt.NDArray,
        n: npt.NDArray,
        fixed: dict,
        center: bool = False,
    ) -> "Centring | None":
        """The centring of a fit, or ``None`` to fit on ``Z`` as given.

        ``center=True`` always centres, and keeps the baseline there.
        Otherwise the fit is centred only where the baseline maps back to
        ``Z = 0`` exactly (``kind`` names the log-linear family) and it
        matters: not for covariates whose means are already 0, nor where
        ``fixed`` holds a baseline parameter the map moves (a value fixed
        at ``Z = 0`` is not a fixed value at the centre)."""
        if np.size(Z) == 0:
            return None
        if center:
            return cls(covariate_center(Z, n), fitter.k_dist)
        entry = origin_entry(kind, fitter.dist)
        if entry is None:
            return None
        moved, move = entry
        if any(fitter.parameter_names[i] in fixed for i in moved):
            return None
        mean = covariate_center(Z, n)
        if not np.all(np.isfinite(mean)) or not np.any(mean):
            return None
        planned = cls(mean, fitter.k_dist, move, moved)
        planned.odds = kind == PROPORTIONAL_ODDS
        return planned

    @property
    def maps_back(self) -> bool:
        """Whether the fitted baseline is moved to ``Z = 0``."""
        return self._move is not None

    def _shifted(self, params: Any, sign: float) -> Any:
        dist = params[: self.k_dist]
        beta = params[self.k_dist :]
        s = sign * np.dot(beta, self.center)
        assert self._move is not None
        return np.concatenate([np.array(self._move(dist, s)), beta])

    def to_origin(self, params: Any) -> Any:
        """The parameters with the baseline at the centre moved to Z = 0."""
        return self._shifted(params, 1.0)

    def from_origin(self, params: Any) -> Any:
        """The parameters with the baseline at Z = 0 moved to the centre."""
        return self._shifted(params, -1.0)

    def _odds_are_lost(self, params: npt.NDArray) -> bool:
        """Whether ``e^(beta'Z)`` is outside the normal range of a double at
        some row of the data as given, for a model that multiplies the odds
        by it. Such a baseline is not reported at ``Z = 0``: its functions
        take ``e^(beta'Z)`` from its log there, and not all that is made of
        them does (the draws of some baselines, the bounds)."""
        if not self.odds or self.raw is None:
            return False
        limits = np.finfo(float)
        phi = np.exp(np.dot(self.raw.Z, params[self.k_dist :]))
        return not np.all((phi >= limits.tiny) & (phi <= limits.max))

    def finish(
        self,
        params_c: npt.NDArray,
        neg_ll_c: float,
        raw_neg_ll: Callable,
        bounds: tuple,
        dist_name: str = "",
        runaway: "list[int] | None" = None,
        baseline: "tuple[str, ...]" = (),
        names: "tuple[str, ...]" = (),
        verified: bool = True,
        ours: bool = True,
        told: bool = False,
    ) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray | None]":
        """``(params, center, jacobian)`` of the fitted model.

        A baseline kept at the centre is returned as fitted, with
        ``jacobian`` ``None``. Otherwise the parameters of the centred fit
        ``params_c`` are moved to ``Z = 0``, which must be representable:
        the moved values finite and inside their bounds, and the
        log-likelihood of the data as given, ``raw_neg_ll``, reproducing
        the centred fit's ``neg_ll_c`` (it overflows otherwise --
        ``exp(beta'Z)`` on the raw covariates -- or loses the precision the
        fit had); a ``ValueError`` says so if not. The model then has a
        zero centre, and ``jacobian``, the derivative of the move, carries
        the covariance over. ``runaway`` names the coefficients the search
        found running off, and ``baseline`` the baseline's parameters,
        where it found any: the refusal then says that there is no finite
        maximum (:class:`NoFiniteMaximumError`; #634, #714), not to move
        the covariates. ``verified`` says whether the search reached a
        maximum at all: where it did not, the refusal says that first. Of a
        model of the user's own (not ``ours``) nothing is proven, and that
        its search ran off is a plain ``ValueError``. With ``told`` the
        caller warns of what the search saw: a fit that ran off, whose moved
        parameters are in their range and give a likelihood, is then given
        and not refused, though they have not every digit of it (a scale of
        1e-15 has none of its location's rounding).

        The refusal names the baseline's parameters by ``names`` (the
        family's, in order). It quotes them where the fit ran, at the
        covariate means, and at ``Z = 0`` only where they are
        representable there; a parameter the move shifts that the search
        found running on is said to run on at the means (#777).
        """
        params_c = np.asarray(params_c, dtype=float)
        if not self.maps_back:
            return params_c, self.center, None
        k = self.k_dist
        names = tuple(names) or tuple(f"parameter {i}" for i in range(k))
        reason = ""
        kept = told and ours and bool(runaway or baseline)
        with np.errstate(all="ignore"):
            params_0 = np.asarray(self.to_origin(params_c), dtype=float)
            out = [
                i
                for i, (value, (lower, upper)) in enumerate(
                    zip(params_0, bounds)
                )
                # (a coefficient can be at a limit that was given)
                if not np.isfinite(value)
                or (i < k or value not in (lower, upper))
                and (
                    (lower is not None and not value > lower)
                    or (upper is not None and not value < upper)
                )
            ]
            if out:
                reason = (
                    "its {} would be out of range (beyond floating point "
                    "or the parameter's bounds), so the model's values "
                    "there cannot be computed".format(
                        ", ".join(_named(i, names) for i in out)
                    )
                )
            else:
                ll_0 = float(raw_neg_ll(*params_0))
                # (a fit that ran off is told as that, and has no values)
                lost = not (runaway or baseline) and self._odds_are_lost(
                    params_0
                )
                if lost or not (
                    np.isfinite(ll_0)
                    and (
                        kept
                        or abs(ll_0 - neg_ll_c)
                        <= 1e-8 * max(1.0, abs(neg_ll_c))
                    )
                ):
                    reason = (
                        "its parameters, {}, do not reproduce the fit's "
                        "likelihood on the covariates as given: exp(beta'Z) "
                        "over- or underflows there, or the move loses the "
                        "precision the fit had".format(
                            _pairs(names, params_0[:k])
                        )
                    )
            if not reason:
                J = np.asarray(jacobian(self.to_origin)(params_c), float)
                if not np.all(np.isfinite(J)):
                    reason = (
                        "its parameters are {}, but the derivative of the "
                        "move, which carries the covariance there, is not "
                        "finite".format(_pairs(names, params_0[:k]))
                    )
        if reason:
            s = float(np.dot(params_c[k:], self.center))
            at_means = tuple(names[i] for i in self.moved if i < len(names))
            where = (
                "The baseline at Z = 0 cannot be represented for these "
                "covariates. The fit runs at their means, {}, where the "
                "linear predictor is beta'center = {:.4g} and the {} "
                "baseline has {}; moved to Z = 0, {}.".format(
                    _plain(self.center),
                    s,
                    dist_name or "distribution",
                    _pairs(names, params_c[:k]),
                    reason,
                )
            )
            if not (runaway or baseline):
                if verified:
                    raise BaselineAtOriginError(f"{where} {_CENTER_HINT}")
                raise ValueError(
                    "The maximum-likelihood search did not reach a verified "
                    "maximum, and the data may have none. Where it stopped "
                    f"the fit cannot be reported: {where[0].lower()}"
                    f"{where[1:]} Fit with center=True to see it at the "
                    "covariate means, give a starting point with init=, or "
                    "fit fewer covariates or another baseline."
                )
            # What the fit says where the point that its search stopped at
            # can be moved there: how far it runs hangs on the processor
            what, advice = _runaway_clause(
                runaway,
                baseline,
                dist_name,
                at_means,
                has_survivors(self.raw if self.units is None else self.units),
            )
            raise (NoFiniteMaximumError if ours else ValueError)(
                f"No finite maximum: the search found the likelihood "
                f"increasing as {what}. {where} Fit with center=True to have "
                "the model at the covariate means, with a warning saying so, "
                f"or {advice}."
            )
        return params_0, np.zeros_like(self.center), J


def centred_copy(data: SurpyvalData, center: npt.NDArray) -> SurpyvalData:
    """A shallow copy of ``data`` whose covariates are ``Z - center``."""
    out = copy.copy(data)
    out.add_covariates(np.asarray(data.Z, dtype=float) - center)
    return out


def uniform_draws(size: int, random_state: Any = None) -> npt.NDArray:
    """``size`` uniform draws on ``(0, 1)`` for the inverse-transform
    samplers (``random``) of the regression fitters.

    ``random_state=None`` draws from numpy's global generator, as these
    samplers always have, so ``np.random.seed`` reproduces a draw (and
    gives the same draws as before ``random_state`` existed). Anything
    else is a stream of its own (:func:`surpyval.utils.rng.as_generator`)
    that neither depends on nor advances the global one.
    """
    if random_state is None:
        return np.random.uniform(0, 1, size)
    return as_generator(random_state).uniform(0, 1, size)


def draws_by_row(
    size: int,
    Z: npt.ArrayLike,
    random_state: Any,
    invert: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
) -> "tuple[npt.NDArray, npt.NDArray]":
    """``size`` inverse-transform draws at each covariate row of ``Z``:
    ``invert(U, row)`` turns uniform draws ``U`` (each the survival
    probability the draw is to have) into times. Returns the draws and the
    row each was drawn at, row by row, as every regression ``random``
    does. One stream serves every row, so an int seed does not restart
    and give each row the same uniforms."""
    Z_arr = np.atleast_2d(np.asarray(Z, dtype=float))
    rng = None if random_state is None else as_generator(random_state)
    x = []
    Z_out = []
    for row in Z_arr:
        x.append(np.asarray(invert(uniform_draws(size, rng), row), float))
        Z_out.append(np.tile(row, (size, 1)))
    if not x:
        return np.zeros(0), np.zeros((0, Z_arr.shape[1]))
    return np.concatenate(x), np.vstack(Z_out)


class FixedWithAliased(dict):
    """The ``fixed`` of a fit, with the aliased coefficients (#476) held
    at 0 among them; ``aliased`` names those, which the fitted model
    reports as ``nan`` rather than as fixed. ``absorbed`` says that the
    baseline's rate took in a constant among them (``absorbs`` of
    :func:`alias_coefficients`)."""

    aliased: "tuple[str, ...]" = ()
    absorbed: bool = False


def alias_coefficients(
    fitter: Any,
    kind: "str | None",
    Z: npt.NDArray,
    n: npt.NDArray,
    fixed: dict,
    pmap: dict,
    per_column: bool = True,
    absorbs: "Callable[[], bool] | None" = None,
    center: bool = False,
) -> dict:
    """``fixed`` with the coefficients the data cannot determine held at
    0 and named, with one warning (#476; see :mod:`._aliasing`).

    Only where each coefficient multiplies one column of ``Z``
    (``per_column``: the ``j``-th of ``pmap`` for column ``j``). A
    constant column is aliased where the family has an intercept -- where
    adding a constant to the linear predictor moves the baseline
    parameters and nothing else (:data:`ORIGIN_MAPS`, a scale family, as
    R's ``survreg`` and ``lm`` treat an intercept), and none of the parameters
    it moves is fixed -- and otherwise only a column of zeros is. (With the
    baseline's scale held at its value where every covariate is 0, an
    indicator for each group says how far each is from that, and all of them
    are determined.) Columns whose coefficient the caller fixed are
    offsets, left out.

    With ``center`` the model is one of the columns less their means, so
    those are judged, whatever the family: a constant column is one of
    zeros there, and two whose sum is constant (an indicator of each of two
    groups) are each the other's negative.

    ``absorbs`` is given for a family whose baseline takes in a constant
    only while a parameter of it stays in its range (an additive hazards
    model on the Exponential baseline, whose rate is above 0). It is
    asked only where the columns hold a constant, and says whether the
    fit without it is the same fit (#2049).
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[1] == 0 or Z.shape[0] == 0:
        return fixed
    p = Z.shape[1]
    names = sorted(pmap, key=pmap.__getitem__)
    if not per_column or sorted(pmap.values()) != list(range(p)):
        return fixed
    free = np.array([j for j in range(p) if names[j] not in fixed])
    if free.size == 0:
        return fixed
    n = np.asarray(n, dtype=float).reshape(-1)
    Zf = Z[:, free]

    def found(centred: bool) -> npt.NDArray:
        Zi = Zf - covariate_center(Zf, n) if centred else Zf
        constant = constant_columns(Zf) if centred else np.all(Zf == 0, axis=0)
        gram = Zi.T @ (n[:, None] * Zi)
        rows = Rows(Zf, intercept=centred)
        return free[aliased_columns(gram, rows, constant)]

    entry = origin_entry(kind, fitter.dist)
    baseline = list(getattr(fitter, "param_map", {}))
    intercept = entry is not None and not (
        fixed and any(baseline[i] in fixed for i in entry[0])
    )
    if any(name in fixed for name in baseline):
        # (the rate that would take a constant in)
        absorbs = None
    aliased = found(intercept or center)
    if center:
        # (an Exponential's rate takes in a constant about the means)
        intercept = intercept or absorbs is not None
    elif absorbs is not None and not intercept:
        within = found(True)
        if within.size > aliased.size and absorbs():
            intercept, aliased = True, within
    if aliased.size == 0:
        return fixed
    scale = "scale" if absorbs is None else "rate"
    warn_aliased(
        aliased,
        (
            f"they are constant (the baseline distribution's {scale} is the "
            "model's intercept) or a linear combination of the other "
            "columns"
            if intercept
            else (
                "they are constant (center=True takes each column's mean "
                "from it, which leaves nothing of a constant one) or a "
                "linear combination of the other columns and a constant"
                if center
                else "they are all zero or a linear combination of the "
                "other columns"
            )
        ),
    )
    held = tuple(names[j] for j in aliased.tolist())
    out = FixedWithAliased({**fixed, **{name: 0.0 for name in held}})
    out.aliased = held
    out.absorbed = absorbs is not None and intercept
    return out


def _rate_shift(p: Any, s: Any) -> list:
    """The rate of an additive hazards model's Exponential baseline at
    ``Z = 0``, from the one at the covariate means: the ``Centring`` map
    where the rate has taken in a constant (:func:`alias_coefficients`)."""
    return [p[0] - s]


def check_baseline_support(fitter: Any, data: SurpyvalData) -> None:
    """Refuse times outside the support of the fitter's baseline
    distribution (#565), with the univariate fits' check and wording
    (``OutsideSupportError``, a ``ValueError``), and also a censored time
    below the support's lower end: a Weibull, Gamma or Exponential AFT
    took a negative censored time, and its likelihood's derivatives were
    nan there. A baseline on the whole line (Normal, Gumbel, Logistic)
    refuses nothing.

    A discrete baseline takes whole counts only (#2236), as the discrete
    distributions do."""
    if is_discrete(fitter.dist):
        fitter.dist._check_offset_and_grid(data, False)
    # (a cured share changes nothing of where the failures can be)
    dist = getattr(fitter, "_failures_from", fitter.dist)
    check = getattr(dist, "_check_inside_support", None)
    if check is not None:
        check(data, every_row=True)


def regression_rows(
    fitter: Any,
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: "npt.ArrayLike | None",
    n: "npt.ArrayLike | None",
    t: "npt.ArrayLike | None",
    w: "npt.ArrayLike | float | None",
) -> SurpyvalData:
    """The rows of a fit with their covariates, in their one order, those
    with a missing covariate left out (with a warning)."""
    data = SurpyvalData(x, c, n, t, group_and_sort=False, w=w)
    # A one-dimensional Z is a single covariate (one value per row), as
    # the Cox, accelerated-life and other fitters already read it.
    Z_in = Z if hasattr(Z, "ndim") else np.asarray(Z)
    if getattr(Z_in, "ndim", 2) == 1:
        Z = np.asarray(Z_in).reshape(-1, 1)
    rows_given, Z_given = len(data), Z
    data, Z = drop_nonfinite_covariates(data, Z)
    order = canonical_order(data, Z)
    if np.any(order != np.arange(order.size)):
        data, Z = data[order], Z[order]
    data.add_covariates(Z)
    note_source_rows(data, rows_given, Z_given, order)
    # After the rows with a missing covariate are dropped (principle 3)
    check_baseline_support(fitter, data)
    return data


def prepare_regression_fit(
    fitter: Any,
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: "npt.ArrayLike | None",
    n: "npt.ArrayLike | None",
    t: "npt.ArrayLike | None",
    init: "npt.ArrayLike | None",
    fixed: "dict[str, float] | None",
    phi_bounds: "Callable[[npt.NDArray], tuple] | tuple",
    phi_param_map: "Callable[[npt.NDArray], dict] | dict",
    phi_init: "Callable[[npt.NDArray], npt.NDArray] | None" = None,
    kind: "str | None" = None,
    center: bool = False,
    w: "npt.ArrayLike | float | None" = None,
    absorbs: "Callable[[SurpyvalData, dict], bool] | None" = None,
    solved: bool = False,
) -> tuple[SurpyvalData, tuple]:
    """Common head of every parametric-regression ``fit``.

    Returns ``(data, fun_builder_inputs)`` where the second element is the
    tuple ``(init_t, bounds, pmap, transform, inv_trans, const, fixed,
    centring)`` — everything the family's optimiser step and the
    final assembly need. ``phi_bounds``/``phi_param_map``/``phi_init`` may
    be callables of the covariate array or static values.

    ``kind`` names a log-linear family (``PROPORTIONAL_HAZARD``, ...),
    whose fit runs on centred covariates where its baseline maps back to
    ``Z = 0`` exactly, and ``center=True`` centres any family and keeps the
    baseline at the covariate means (:class:`Centring`). ``data`` is then
    the centred copy the objective uses, an ``init`` given at ``Z = 0`` is
    moved to the centre, and ``centring`` (else ``None``) keeps the data as
    given for :func:`assemble_regression_model`.

    ``absorbs(data, fixed)`` says, for a family that needs it, whether the
    baseline takes in a constant among the covariates
    (:func:`alias_coefficients`). With ``solved`` the fit is that of the
    likelihood alone, and is worked out here where it needs no search
    (:func:`_without_a_search`): ``data._direct``, which is then the start.
    """
    data = regression_rows(fitter, x, Z, c, n, t, w)

    fixed = {} if fixed is None else fixed
    Z_data = np.asarray(data.Z)
    # One coefficient per column, each named by its column or ``coef_j``
    # (#614), or a custom link's own parameters.
    if phi_param_map is LogLinearPhi.make_param_map:
        pmap = coefficient_map(Z_data, fitter.param_map)
        per_column = True
    else:
        pmap = (
            phi_param_map(Z_data) if callable(phi_param_map) else phi_param_map
        )
        per_column = per_column_map(pmap, Z_data.shape[1])
    fixed = alias_coefficients(
        fitter,
        kind,
        Z_data,
        data.n,
        fixed,
        pmap,
        per_column,
        None if absorbs is None else functools.partial(absorbs, data, fixed),
        center,
    )
    centring = Centring.plan(fitter, kind, Z_data, data.n, fixed, center)
    if centring is None and getattr(fixed, "absorbed", False):
        # The rate at Z = 0 stands for itself and the constant, which can
        # take it below 0 though the best fit does not. Its range is not an
        # edge of the model, so the fit, and the bounds after it, are
        # worked out about the means, where the rate is the mean hazard.
        mean = covariate_center(Z_data, data.n)
        if np.any(mean):
            centring = Centring(mean, fitter.k_dist, _rate_shift, (0,))
    raw = data
    if centring is not None:
        centring.raw = data
        data = centred_copy(data, centring.center)

    def default_init() -> npt.NDArray:
        from surpyval.utils.no_maximum import quiet_maximum_warnings
        from surpyval.utils.weights import few_effective_said_later

        if kind is not None and answer.looked_at_once:
            names = sorted(pmap, key=pmap.__getitem__)
            found = one_look_start(
                kind,
                name_of_ours(fitter.dist),
                data,
                np.asarray(data.Z, dtype=float),
                [j for j, name in enumerate(names) if name not in fixed],
            )
            if found is not None:
                return found
        if (
            kind is not None
            and not fixed
            and name_of_ours(fitter.dist) in STARTS_INSIDE
        ):
            inside = inside_starts(kind, fitter.dist, data)
            if inside:
                data._inside = inside
                return inside[0][0]

        # The regression warns of few effective units itself, once, and
        # says what its own search reached: the start's fit does not
        # (principle 22).
        with few_effective_said_later(), quiet_maximum_warnings():
            free = not any(name in fixed for name in fitter.param_map)
            # (a family that is not checked starts as its baseline fits,
            # but for a baseline held where its own fit has it free)
            wanted = refuse and not (kind is None and free)
            base = baseline_start(fitter.dist, data, wanted, fixed)
        ps = base.params
        data._guessed = getattr(base, "_guessed", False)
        if callable(phi_init):
            init_phi = phi_init(Z_data)
        else:
            init_phi = np.zeros(Z_data.shape[1])
        return np.array([*ps, *init_phi])

    bounds = (
        *fitter.bounds,
        *(phi_bounds(Z_data) if callable(phi_bounds) else phi_bounds),
    )
    # The covariate coefficients sit after the distribution parameters in
    # the packed parameter vector, so their map indices must be offset by
    # the number of distribution parameters — otherwise
    # ``fixed={"coef_0": v}`` silently pins the first *distribution*
    # parameter instead (#251).
    param_map = {
        **fitter.param_map,
        **{k: v + len(fitter.param_map) for k, v in pmap.items()},
    }
    check_fixed_and_init(fixed, init, param_map)
    answer, refuse = Answer(), refusal_wanted()
    if refuse:
        asked = functools.partial(
            refuse_no_maximum,
            fitter,
            kind,
            raw,
            Z_data,
            fixed,
            pmap,
            per_column,
            covariate_center(Z_data, raw.n) if center else None,
        )
        if nothing_bounded(phi_bounds, Z_data):
            answer = asked()
        else:
            # (what runs off along a coefficient has no limit to stop at, so
            # no refusal. That there is a maximum without limits does not
            # prove one between them, but then a search that seems to run off
            # is not believed, and the fit is "unverified")
            with contextlib.suppress(NoFiniteMaximumError):
                answer = Answer(exists=asked().exists)
    data._answer = answer

    transform, inv_trans, const, fixed_idx, not_fixed = bounds_convert(
        data.x, bounds, fixed, param_map
    )
    data._direct = direct = (
        _without_a_search(
            kind or "",
            fitter,
            data,
            fixed,
            (transform, inv_trans, const),
            free_parameters(fitter, fixed, pmap),
        )
        if solved and nothing_bounded(phi_bounds, Z_data)
        else None
    )
    user_init = init is not None and len(np.atleast_1d(init)) > 0
    if not user_init:
        init = (
            default_init()
            if direct is None
            else inv_trans(const(direct.res.x))
        )
    elif centring is None or not centring.maps_back:
        init = np.array(init)
    else:
        # A user's ``init`` has its baseline at Z = 0, as a fitted model
        # reports it; the search runs with the baseline at the centre.
        with np.errstate(all="ignore"):
            init = centring.from_origin(np.asarray(init, dtype=float))

    # (a start on a limit, as a bootstrap's refits have, is where the search
    # cannot move)
    start = np.asarray(init, dtype=float)
    init = off_the_limits(start, bounds, fitter.k_dist, Z_data)
    with np.errstate(all="ignore"):
        init_t = transform(init)[not_fixed]
    init_t = finite_start(
        make_objective(fitter, data, inv_trans, const),
        init_t,
        (lambda: transform(default_init())[not_fixed]) if user_init else None,
    )
    return data, (
        init_t,
        bounds,
        pmap,
        transform,
        inv_trans,
        const,
        fixed,
        centring,
    )


def canonical_order(data: SurpyvalData, Z: npt.ArrayLike) -> npt.NDArray:
    """The rows of ``data`` (with covariates ``Z``) sorted by every column:
    time, censoring, truncation, covariates and count, in that order.

    A fit runs on its rows in this order, so that it is the same, to the
    last digit, whatever order they are given in (#728). In the order
    given, the sums of the likelihood rounded differently, the search
    stopped elsewhere, and on data with no finite maximum the verdict
    could follow: a level with only censored rows gave "No finite
    maximum" in one order and "unverified" in another, and a refusal of a
    baseline at Z = 0 in a third. Rows equal in every column contribute
    the same terms, so their order among themselves does not matter.

    The count is the last key, as in ``canonical_rows`` (the
    semi-parametric fits' order), so data with counts sort as their rows
    expanded one per unit do (#777)."""
    rows = len(data)
    x = np.asarray(data.x, dtype=float).reshape(rows, -1)
    t = np.asarray(data.t, dtype=float).reshape(rows, -1)
    keys = [
        np.asarray(data.n, dtype=float),
        *np.asarray(Z, dtype=float).reshape(rows, -1).T[::-1],
        *t.T[::-1],
        np.asarray(data.c, dtype=float),
        *x.T[::-1],
    ]
    return np.lexsort(keys)


def drop_nonfinite_covariates(
    data: SurpyvalData, Z: npt.ArrayLike
) -> tuple[SurpyvalData, npt.NDArray]:
    """Check ``Z`` against the data and drop the rows with a non-finite
    covariate from both, with a warning saying how many.

    A NaN covariate makes the likelihood nan wherever the coefficients are
    evaluated, so the optimisers never moved and the fit came back at its
    starting values (with ``res.success`` False and no warning); Cox,
    Lin-Ying and Buckley-James already dropped such rows. A ``Z`` with the
    wrong number of rows is refused by name rather than failing as an
    ``IndexError`` inside the observation-type split. ``Z`` is read as
    floats, so a ``None`` in a list is a missing value too: it was kept as
    an object array, and the fit failed after the drop with a TypeError.
    """
    Z_arr = np.asarray(Z, dtype=float)
    check_covariate_rows(Z_arr, len(data))
    mask = finite_covariate_mask(Z_arr)
    if mask.all():
        return data, Z_arr
    return data[mask], Z_arr[mask]


def check_fixed_and_init(
    fixed: "dict[str, float] | None",
    init: "npt.ArrayLike | None",
    param_map: dict[str, int],
    always_fixed: "dict[str, float] | None" = None,
) -> None:
    """Refuse ``fixed``/``init`` values that cannot describe this model.

    ``param_map`` maps every parameter name (distribution parameters, then
    covariate coefficients) to its position. Each mistake used to surface
    as an unrelated error from deep inside the transforms: a ``KeyError``
    for an unknown name, "zero-size array" when nothing was left to fit,
    and a ``zip()`` length error for an ``init`` of the wrong length.
    ``always_fixed`` holds parameters the fitter pins itself (the
    accelerated-life placeholder), which count towards "nothing to fit".
    """
    names = sorted(param_map, key=param_map.__getitem__)
    fixed = {} if fixed is None else fixed
    unknown = [k for k in fixed if k not in param_map]
    if unknown:
        raise ValueError(
            "Unknown parameter(s) {} in `fixed`; this model's parameters "
            "are {}.".format(unknown, names)
        )
    if len({**(always_fixed or {}), **fixed}) >= len(param_map):
        raise ValueError(
            "Every parameter is fixed, so there is nothing to fit. Build "
            "the model from known parameters instead, or leave at least "
            "one parameter free."
        )
    if init is not None and len(np.atleast_1d(init)) > 0:
        if len(np.atleast_1d(init)) != len(param_map):
            raise ValueError(
                "`init` has {} value(s) but the model has {} parameters "
                "({}), in that order.".format(
                    len(np.atleast_1d(init)), len(param_map), names
                )
            )


#: A negative log-likelihood above this has too few digits left for a search
#: to see which way it falls (a unit's share of it changes in the sixth
#: decimal place and later ones)
_NO_WAY_DOWN = 1e10


def finite_start(
    fun: Callable,
    init_t: npt.ArrayLike,
    default_init_t: "Callable[[], npt.NDArray] | None",
) -> npt.NDArray:
    """A starting point at which the objective ``fun`` is finite.

    Every optimiser rung starts from ``init_t``, and none of them can move
    off a start where the negative log-likelihood is ``inf`` or ``nan``:
    Nelder-Mead sees the same non-finite value at every vertex and stops,
    returning the start unchanged -- which the fitters then reported as
    the fitted parameters. A user-supplied ``init`` that lands there (a
    fitted parameter vector from another family, say, with the
    coefficients of the opposite sign) falls back to the default start,
    with a warning; if that is non-finite too the fit cannot begin, and
    says so instead of returning a model that was never fitted. A start where
    it is finite but past ``_NO_WAY_DOWN`` falls back the same way, if the
    likelihood of the default start is higher.
    """
    start: npt.NDArray = np.asarray(init_t)
    with np.errstate(all="ignore"):
        here = float(fun(start))
        finite = np.isfinite(here)
        if finite and (default_init_t is None or here < _NO_WAY_DOWN):
            return start
        if default_init_t is not None:
            alt = default_init_t()
            there = fun(alt)
            if np.isfinite(there) and not (finite and here <= there):
                is_what = f"{-here:.3g}" if finite else "not finite"
                warnings.warn(
                    f"The log-likelihood is {is_what} at the supplied "
                    "`init`, so the fit cannot start there; starting from "
                    "the default initial values instead.",
                    stacklevel=caller_stacklevel(),
                )
                return alt
            if finite:
                return start
    raise ValueError(
        "The log-likelihood is not finite at the initial parameter values, "
        "so the fit cannot start. Supply an `init` at which the model gives "
        "every observation a positive likelihood."
    )


def require_finite_fit(neg_ll: float) -> None:
    """Refuse to return a model whose fitted log-likelihood is not finite.

    Reached only if every optimiser rung failed to find a finite point
    (``finite_start`` guarantees the start was one), so the parameters
    are not an estimate of anything.
    """
    if not np.isfinite(neg_ll):
        raise ValueError(
            "The fit did not converge: the log-likelihood is not finite at "
            "the parameters the optimiser returned."
        )


def assemble_regression_model(
    fitter: Any,
    kind: str,
    reg_model: Any,
    data: SurpyvalData,
    res: Any,
    params: npt.ArrayLike,
    bounds: tuple,
    pmap: dict,
    fixed: dict,
    neg_ll: "float | None" = None,
    centring: "Centring | None" = None,
    raw_neg_ll: "Callable | None" = None,
    runaway: "list[int] | None" = None,
    baseline: "tuple[str, ...]" = (),
    verified: bool = True,
) -> ParametricRegressionModel:
    """Common tail of every parametric-regression ``fit``.

    With a ``centring``, ``data`` and ``params`` are those of the centred
    fit: the model keeps the data as given, and its parameters and
    ``center`` are placed by :meth:`Centring.finish`, which checks them
    against the likelihood of the data as given, ``raw_neg_ll(*params)``
    (by default ``fitter.neg_ll`` of ``centring.raw``); ``runaway`` and
    ``baseline``, the coefficients and the baseline's parameters the
    search found running off, and ``verified``, whether it reached a
    maximum, for its refusal.
    """
    require_finite_fit(float(res.fun) if neg_ll is None else neg_ll)
    fit_centring = None
    center = np.zeros(np.shape(data.Z)[1])
    if centring is not None and centring.raw is not None:
        raw = centring.raw
        params_c = np.asarray(params, dtype=float)
        params, center, J = centring.finish(
            params_c,
            float(res.fun) if neg_ll is None else neg_ll,
            (
                (lambda *p: fitter.neg_ll(raw, *p))
                if raw_neg_ll is None
                else raw_neg_ll
            ),
            bounds,
            fitter.dist.name,
            runaway,
            baseline,
            tuple(getattr(fitter, "parameter_names", ())[: centring.k_dist]),
            verified,
            is_own(fitter),
        )
        if J is not None:
            fit_centring = (params_c, centring.center, J)
        data = raw
    check_fitted = getattr(fitter.dist, "check_fitted", None)
    if check_fitted is not None:
        # (a spline baseline can fit best where it is no distribution)
        check_fitted(
            np.asarray(params, dtype=float)[: fitter.k_dist],
            float(res.fun) if neg_ll is None else neg_ll,
        )
    model = ParametricRegressionModel()
    model.center = center
    model._fit_centring = fit_centring
    model.distribution_param_map = fitter.param_map
    model.phi_param_map = pmap
    model.model = fitter
    model.reg_model = reg_model
    model.kind = kind
    model.distribution = fitter.dist
    model.dist = fitter.dist
    params_arr = np.array(params)
    aliased = getattr(fixed, "aliased", ())
    for name, value in fixed.items():
        # As given: on its way through the search's scale and back a value
        # held can change in its last digit
        i = fitter.param_map.get(name)
        i = fitter.k_dist + pmap[name] if i is None else i
        if np.isclose(params_arr[i], value, rtol=1e-12, atol=0.0):
            params_arr[i] = value
    if aliased:
        # Reported as nan, R's NA (#476); the model predicts with 0.
        params_arr = np.array(params_arr, dtype=float)
        params_arr[[fitter.k_dist + pmap[name] for name in aliased]] = np.nan
    model.params = params_arr
    model.dist_params = np.array(params_arr[: fitter.k_dist])
    model.phi_params = np.array(params_arr[fitter.k_dist :])
    model.res = res
    model.optimizer = getattr(res, "optimizer", None)
    model._neg_ll = float(res.fun) if neg_ll is None else neg_ll
    model.fixed = {k: v for k, v in fixed.items() if k not in aliased}
    model.k_dist = fitter.k_dist
    # Estimated parameters only: a parameter held at a value by ``fixed``
    # costs the model nothing in AIC/BIC.
    model.k = len(bounds) - len(fixed)
    model.data = data
    mark_weighted(model, data)
    return model


def mark_weighted(model: Any, data: SurpyvalData) -> None:
    """Mark ``model``, fitted to ``data``, as weighted where ``data``
    carries weights ``w``: its effective sample size (with the warning
    below 20) and its log-likelihood reported with the weights as given.
    Nothing where ``data`` is unweighted."""
    if data.w is None:
        return
    from surpyval.utils.weights import (
        effective_sample_size,
        warn_if_few_effective,
    )

    model.weighted = True
    model.effective_n = effective_sample_size(data.n, data.w)
    warn_if_few_effective(data.n, data.w)
    # The search used the weights scaled to sum to the units
    # (``likelihood_weights``); the value is reported with the weights
    # as given, as R's ``survreg`` reports it.
    model._neg_ll = as_weighted(model._neg_ll, data.n, data.w)


def optimise_ph(
    fun: Callable,
    init_t: npt.NDArray,
    quiet: bool = False,
    floor: "float | npt.ArrayLike" = 1.0,
) -> Any:
    """Preconditioned BFGS on the analytic gradient, TNC as the fallback.

    The historical ladder was ``minimize(fun, init_t)`` followed by TNC
    kept unconditionally. Three things were wrong with it (#328).

    ``fun`` closes over ``regression_neg_ll``, which is written in
    ``autograd.numpy`` and is therefore differentiable -- but no ``jac``
    was passed, so scipy fell back to a two-point finite difference and
    paid ``p + 1`` extra objective evaluations per gradient. That is
    what made the fit slow down as the covariate count rose.

    Nor was the search preconditioned, so PH inherited the scale
    sensitivity ``preconditioned_bfgs`` was written to cure: on a Weibull
    PH at data scale 1e6 the old ladder settled 1.5 nats of
    log-likelihood short of the optimum, which is a different fitted
    model, not a tolerance artefact.

    Finally TNC's answer was returned whether or not it had succeeded --
    a rung of the ladder that could only ever be an improvement was
    allowed to be a regression. ``optimise_nm_tnc``, immediately below,
    already guarded against that.

    The rungs now stop at the first success, matching the univariate MLE
    ladder, and the derivative-free rung remains for the fits where the
    gradient is unusable (a distribution whose autograd derivative goes
    nan on the way, most often).

    A result that is not verifiably an optimum is flagged
    ``stopped_short``, and warned of unless ``quiet`` (the caller then
    warns through :func:`finish_search`). ``floor`` is BFGS's least unit
    per component (:func:`coefficient_floor`).
    """
    # The value and the gradient from one pass (#593)
    jac = Gradient(fun)

    best = None
    for method in ("BFGS", "TNC", "Nelder-Mead"):
        x0 = init_t if best is None else best.x
        if method == "BFGS":
            res = preconditioned_bfgs(
                fun, x0, jac=jac, options={"maxiter": 1000}, floor=floor
            )
        elif method == "TNC":
            res = minimize_with_gradient(
                fun, x0, (), jac, method="TNC", options={"maxfun": 1000}
            )
        else:
            res = without_slopes(fun, init_t)

        if not np.isfinite(res.fun) or np.isnan(res.x).any():
            continue
        if best is None or res.fun < best.fun:
            best = res
        if res.success:
            break

    if best is None:
        # Every rung produced a nan; hand back the last one so the caller
        # sees a failed OptimizeResult rather than a None (and
        # ``require_finite_fit`` refuses it).
        return res
    if not best.success and not _is_stationary(
        _gradient(fun, best.x), best.fun
    ):
        # BFGS routinely stops on "precision loss" at the optimum itself;
        # only a point where the gradient is not zero is a failure.
        best.stopped_short = True
        if not quiet:
            warn_if_not_converged(best)
    return best


class _Endless(Exception):
    """A search met a likelihood without end."""


def without_slopes(fun: Callable, x0: npt.NDArray) -> Any:
    """Nelder-Mead on ``fun`` from ``x0``, ended where ``fun`` is -inf.

    Far out in a likelihood that only rises its numbers can be infinite,
    where a truncated law has no chance left in its window. No other point is
    then lower, and the search used to go on around that one to its last step,
    4,000 looks at the dearest of points, for an answer that is not finite and
    is not taken."""

    def look(x: npt.NDArray) -> Any:
        value = fun(x)
        if np.isneginf(value):
            raise _Endless(np.array(x, dtype=float))
        return value

    try:
        return minimize(
            look, x0, method="Nelder-Mead", options={"maxiter": 1000}
        )
    except _Endless as found:
        return OptimizeResult(
            x=found.args[0],
            fun=-np.inf,
            success=False,
            message="The likelihood is infinite where the search went",
        )


def warn_if_not_converged(res: Any) -> None:
    """Say so when no optimiser rung converged (``warn_unverified``).

    The best point found is still returned, but not silently: it used to
    come back with ``res.success`` False and nothing said, which is how a
    nan covariate passed off the starting values as a fit.
    """
    if not res.success:
        warn_unverified(
            "The maximum-likelihood search",
            "the optimiser reported: {}".format(str(res.message).rstrip(".")),
        )


# -- no finite maximum (#392) -------------------------------------------------
#
# The check itself, Newton's along each coefficient's profile, is
# ``runaway_coefficients`` in ``surpyval.univariate.parametric.fitters.
# runaway``, shared with the univariate maximum-likelihood fit (#584).


#: What the warning says (through :func:`warn_no_maximum`), with the
#: coefficients' numbers.
NO_MAXIMUM_RISES = (
    "the likelihood keeps increasing as coefficient(s) {} grow without bound"
)
NO_MAXIMUM_WHAT = NO_MAXIMUM_RISES + (
    ", so the estimate is infinite (a covariate separates the events "
    "from the survivors, as one level with no events does)"
)
NO_MAXIMUM_CONSEQUENCE = (
    "The fit stopped where the increase became too small to follow, and "
    "the reported value, its standard error and its bounds are meaningless"
)
NO_MAXIMUM_ADVICE = (
    "consider removing or coarsening the covariate, or a penalised fit"
)
#: What the warning says where the baseline distribution's own parameters
#: run off (#634), with the family and the parameters (and their values).
NO_MAXIMUM_BASELINE_WHAT = (
    "the {} baseline's {} run{} on, towards a limit of the family that "
    "none of its members reaches"
)
NO_MAXIMUM_BASELINE_ADVICE = (
    "a baseline distribution that contains the limit may describe the "
    "data: compare the fits with other baselines (a WeibullPO whose alpha "
    "runs off tends to PO(LogLogistic), say)"
)
#: What it advises in place of that where a covariate is far from 0 and the
#: data are shown to be separated: the baseline is not at fault.
NO_MAXIMUM_SEPARATED_ADVICE = (
    "a covariate separates the events from the survivors, as one level with "
    "no events does, so nothing holds the baseline, which is the life at "
    "Z = 0: " + NO_MAXIMUM_ADVICE
)
#: What it advises before that where a covariate is far from 0.
NO_MAXIMUM_FAR_ADVICE = (
    "a covariate is far from 0, and so are the data from the baseline, which "
    "is the life at Z = 0: use fit(..., center=True), which has the baseline "
    "at the covariate means"
)


def has_survivors(data: Any) -> bool:
    """Whether any unit of ``data`` was still running at the end of its
    watch: with none, no covariate separates the failures from the rest.
    (``True`` where the data are not at hand.)"""
    if data is None:
        return True
    # (the rows of a frailty fit have no right truncation, and so no ``t``)
    t = getattr(data, "t", None)
    return not np.all(known_to_have_failed(data.c, t))


#: What it says where units that are in the data only because they failed by
#: some age fit the best as failures become rare, with what runs off.
_RARE = (
    "the likelihood comes near its highest value only as failures become rare "
    "in a group of units that are in the data because they failed by some "
    "age; such units say nothing of the scale then, and there is no best "
    "value of {}"
)
_RARE_ADVICE = (
    "the shape is all that these data tell of that group: add units that "
    "were watched whether they failed or not, or hold its scale (`fixed`)"
)


def _no_maximum_message(
    verdict: "SearchVerdict",
    dist: str = "",
    values: "dict | None" = None,
    survivors: bool = True,
    far: bool = False,
) -> "tuple[str, str]":
    """``(what, advice)`` of the "No finite maximum" warning for
    ``verdict``: its coefficients, its baseline's parameters (with their
    ``values`` by name, where given), or both. ``survivors``:
    :func:`has_survivors`; ``far``: as for :func:`say_verdict`."""
    if verdict.reason in (_RARE, _STILL_ROSE):
        told = (values or {}) if verdict.reason == _STILL_ROSE else {}
        off = [
            f"{name} ({float(told[name]):.4g})" if name in told else name
            for name in verdict.baseline
        ]
        if verdict.runaway:
            off.append(f"coefficient(s) {verdict.runaway}")
        what = verdict.reason.format(" and ".join(off))
        return what, (
            _RARE_ADVICE if verdict.reason == _RARE else _LOOK_ELSEWHERE
        )
    if not verdict.runaway and not verdict.baseline:
        # (proven from the data, and not seen by the search)
        what = "these data are proven to have none"
        return what, NO_MAXIMUM_ADVICE
    # (The joint fits of competing risks give no data, and keep the reason: a
    # unit that failed of another cause did survive this one.)
    says = NO_MAXIMUM_WHAT if survivors else NO_MAXIMUM_RISES
    what = says.format(verdict.runaway)
    ran_off = verdict.reason == _RAN_OFF
    if not verdict.baseline and not ran_off:
        return what, NO_MAXIMUM_ADVICE
    values = values or {}
    named = ", ".join(
        f"{name} ({float(values[name]):.4g})" if name in values else name
        for name in verdict.baseline
    )
    if ran_off:
        named = f"the {dist or 'distribution'} baseline's {named}"
        if verdict.runaway:
            coefs = f"coefficient(s) {verdict.runaway}"
            named = f"{coefs} and {named}" if verdict.baseline else coefs
        return _RAN_OFF.format(named), _BELOW_A_LAW_ADVICE
    one = len(verdict.baseline) == 1
    clause = NO_MAXIMUM_BASELINE_WHAT.format(
        dist or "distribution", named, "s" if one else ""
    )
    first = f"{NO_MAXIMUM_FAR_ADVICE}; " if far else ""
    if not verdict.runaway:
        return (
            "the likelihood keeps increasing as " + clause,
            first + NO_MAXIMUM_BASELINE_ADVICE,
        )
    return (
        f"{what}, and as {clause}",
        f"{first}{NO_MAXIMUM_ADVICE}; {NO_MAXIMUM_BASELINE_ADVICE}",
    )


def free_coefficients(
    fitter: Any, fixed: dict, pmap: dict
) -> "list[tuple[int, int]]":
    """``(position, number)`` of each covariate coefficient that is not
    ``fixed``: its position in the search vector of
    :func:`prepare_regression_fit` (the free parameters, distribution
    parameters first, in ``bounds_convert``'s order) and its number in the
    model's ``phi_params``."""
    k_dist = len(fitter.param_map)
    free = free_parameters(fitter, fixed, pmap)
    return [(pos, i - k_dist) for pos, i in enumerate(free) if i >= k_dist]


def free_baseline(fitter: Any, fixed: dict) -> "list[tuple[int, str]]":
    """``(position, name)`` of each of the baseline distribution's
    parameters that is not ``fixed``, its position in the search vector
    (they lead it), for the no-maximum check (:func:`judge_search`,
    #634)."""
    names = [name for name in fitter.param_map if name not in fixed]
    return list(enumerate(names))


def free_parameters(fitter: Any, fixed: dict, pmap: dict) -> "list[int]":
    """The index, among all the model's parameters (distribution parameters
    first, then the coefficients in ``pmap``'s order), of each that is not
    ``fixed``, in the order of the search vector."""
    names = [*fitter.param_map, *sorted(pmap, key=pmap.__getitem__)]
    return [i for i, name in enumerate(names) if name not in fixed]


def one_sided_positions(
    bounds: "tuple | list", free: "Iterable[int]"
) -> "tuple[int, ...]":
    """The positions in the search vector of the free parameters (``free``,
    their indices into ``bounds``, as ``bounds_convert``'s ``not_fixed``)
    that have exactly one bound, which ``bounds_convert`` searches as the
    log of their distance from it within a unit and linearly beyond: the
    no-maximum check judges them on the log scale throughout
    (``runaways_in_units``, #628)."""
    return tuple(
        pos
        for pos, i in enumerate(free)
        if (bounds[i][0] is None) != (bounds[i][1] is None)
    )


class SearchVerdict(NamedTuple):
    """What a regression fit's search reached (:func:`judge_search`)."""

    #: The optimiser's answer, polished where it was not verified.
    res: Any
    #: The model's ``maximum``: ``"verified"``, ``"unverified"``, ``"no
    #: finite maximum"`` or, for an objective autograd cannot
    #: differentiate whose optimiser reported success, ``"unknown"``.
    maximum: str
    #: The Hessian and gradient of the objective at ``res.x``
    #: (:func:`search_derivatives`), for :func:`keep_information`.
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None"
    #: The numbers of the coefficients with no finite maximum.
    runaway: "list[int]"
    #: The names of the baseline distribution's parameters with no finite
    #: maximum (#634).
    baseline: "tuple[str, ...]" = ()
    #: The most the log-likelihood can be below its maximum, where that is
    #: proven (:func:`prove_verdict`).
    gap: "float | None" = None
    #: Why an ``"unverified"`` answer is, where it is not the optimiser's
    #: own report that says so.
    reason: "str | None" = None
    #: Whether the data prove that there is a maximum: a search that is
    #: ``"unverified"`` is then all that fell short.
    exists: bool = False

    @property
    def no_maximum(self) -> bool:
        return self.maximum == "no finite maximum"


def verdict_limits(
    verdict: SearchVerdict,
    params: npt.ArrayLike,
    param_map: dict,
    names: "list[str] | None" = None,
    is_coefficient: "Callable[[int], bool] | None" = None,
    moved: "Callable[[list[int]], set[int]] | None" = None,
) -> "dict[int, float]":
    """``{index: limit}`` of a refit's parameters where ``verdict`` found
    a run-off (#1684), by their index in the model's ``params`` (the
    baseline's, in ``param_map``'s order, then the coefficients).

    Separation is a property of the linear predictor (Albert & Anderson
    1984; Heinze & Schemper 2001): it runs off in covariate coefficients
    (by default those after the baseline's; ``is_coefficient(index)``
    where given), and with them, where the covariate's origin lies
    outside the group that keeps its failures, in the baseline parameter
    the linear predictor acts on, the one the origin moves
    (``moved(coefficients named)``, a set of indices). Where the run-off
    names only such parameters, each named coefficient's limit is the
    infinity on the side of its sign (``surpyval._bootstrap.at_limit``,
    #1683; ``nan`` at exactly 0), which does not depend on the
    covariate's units or origin; a named origin-moved parameter is
    ``nan`` alone (it runs off at the reported ``Z = 0``); and the
    others keep their values, the limiting model's estimate. Where it
    names any other parameter (a covariate-free shape, an offset, a life
    model's), no source defines the limit of the run-off, so the refit
    has no value of any parameter: every one is ``nan``. A run-off named
    rather than numbered (the distributional fit's) is found in the
    model's parameter ``names``. Empty unless the verdict is "no finite
    maximum"."""
    if not verdict.no_maximum:
        return {}
    k_dist = len(param_map)
    names = list(names or ())
    values = np.asarray(params, dtype=float)
    named = []
    for j in list(verdict.runaway) + list(verdict.baseline):
        if isinstance(j, str):
            if j in param_map:
                named.append(int(param_map[j]))
            elif j in names:
                named.append(names.index(j))
        else:
            named.append(k_dist + int(j))
    if not named:
        return {}

    def coefficient(i: int) -> bool:
        return is_coefficient(i) if is_coefficient else i >= k_dist

    coefficients = [i for i in named if coefficient(i)]
    origin = moved(coefficients) if moved and coefficients else set()
    if not all(i in coefficients or i in origin for i in named):
        return {i: float("nan") for i in range(values.size)}
    out: "dict[int, float]" = {}
    for i in named:
        value = float(values[i]) if i < values.size else float("nan")
        out[i] = (
            float(np.copysign(np.inf, value))
            if i in coefficients and np.isfinite(value) and value != 0
            else float("nan")
        )
    return out


#: The most log-likelihood an answer that passes the checks may be short of
#: the maximum of its quadratic model (``newton_gain``), whatever the number
#: of rows (#634): what a proven one is within. Of 8,140 ordinary fits of 20
#: to 100,000 rows none was further off once finished (:func:`newton_finish`).
GAIN_TOL = PROVEN_WITHIN
#: From how far off an answer is finished: Newton's method takes it the rest
#: of the way, and it is judged by :func:`gain_tol` where that ends.
FINISH_FROM = 1e-3


def gain_tol(f: float) -> float:
    """``GAIN_TOL``, or the rounding of a log-likelihood of size ``f`` where
    that is more (:func:`rounding_of`: from some 7e7, a sample of tens of
    millions of rows), as no search can come nearer."""
    return max(GAIN_TOL, rounding_of(f))


def rounding_of(f: float) -> float:
    """How far off by rounding a log-likelihood of size ``f`` can be."""
    return 64.0 * float(np.finfo(float).eps) * max(1.0, abs(f))


def newton_gain(
    x: npt.ArrayLike,
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    keep: "list[int]",
    one_sided: "tuple[int, ...]" = (),
) -> float:
    """How much the log-likelihood rises from ``x`` to the maximum of its
    quadratic model, ``g' H^-1 g / 2`` (the Newton decrement), on the
    components ``keep``, each parameter with one bound (``one_sided``) on
    the log scale of its distance from it, where its run is a straight
    line (as :func:`runaways_in_units` judges it); ``inf`` where the
    Hessian is not positive definite.

    A likelihood very flat in one direction passes the gradient test far
    from its maximum: a WeibullPO was "verified" 0.006 below its maximum
    with alpha 14 times short of it (#634). The gain is in nats whatever
    the units of the parameters, and at an ordinary maximum it is below
    1e-11."""
    step = _newton_step(x, derivatives, keep, one_sided)
    if step is None:
        return float("inf")
    return step[1]


def _newton_step(
    x: npt.ArrayLike,
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    keep: "list[int]",
    one_sided: "tuple[int, ...]" = (),
) -> "tuple[npt.NDArray, float] | None":
    """The Newton step from ``x`` and its gain (:func:`newton_gain`), as
    the point it reaches: the components ``keep`` moved, each parameter
    with one bound (``one_sided``) on the log scale of its distance from
    it, the others linearly. ``None`` where the Hessian is not positive
    definite."""
    H, g = derivatives
    at = np.asarray(x, dtype=float)
    log = np.zeros(at.size, dtype=bool)
    log[list(one_sided)] = True
    linear = log & (at >= 0.0)
    # The chain rule to u = log1p(x) where the map is linear (x >= 0)
    d1 = np.where(linear, at + 1.0, 1.0)
    d2 = np.where(linear, at + 1.0, 0.0)
    with np.errstate(all="ignore"):
        H_u = np.outer(d1, d1) * H + np.diag(g * d2)
        g_u = d1 * g
        H_u, g_u = H_u[np.ix_(keep, keep)], g_u[keep]
        if not (np.all(np.isfinite(H_u)) and np.all(np.isfinite(g_u))):
            return None
        try:
            L = np.linalg.cholesky(0.5 * (H_u + H_u.T))
        except np.linalg.LinAlgError:
            return None
        w = np.linalg.solve(L, g_u)
        du = -np.linalg.solve(L.T, w)
        # From u back to the search's own scale: x = expm1(u) on the
        # linear side of a one-sided map, u itself on its log side
        u = np.where(linear, np.log1p(np.maximum(at, 0.0)), at)[keep] + du
        moved = np.array(at, dtype=float)
        moved[keep] = np.where(
            log[keep], np.where(u >= 0.0, np.expm1(u), u), u
        )
    return moved, float(0.5 * np.dot(w, w))


def is_verified(
    x: npt.ArrayLike,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    n_obs: float,
    held: "tuple[int, ...]" = (),
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
    within: float = GAIN_TOL,
) -> bool:
    """Whether ``x`` is a verified minimum of the objective whose Hessian
    and gradient there are ``derivatives`` (:func:`search_derivatives`):
    the test of ``is_local_minimum``, per observation (``n_obs``) and in
    units of ``max(|x|, floor)`` (:func:`coefficient_floor`), on the
    components of ``x`` other than ``held`` -- a parameter at a boundary of
    its space, whose own condition the caller has checked -- and not
    differentiating again; and the log-likelihood ``within`` so many nats
    (``GAIN_TOL``) of the maximum of its quadratic model
    (:func:`newton_gain`, with the parameters with one bound,
    ``one_sided``, on their log scale), which a likelihood very flat in one
    direction can be far from while its gradient passes (#634)."""
    if derivatives is None:
        return False
    H, g = derivatives
    at = np.asarray(x, dtype=float)
    keep = [i for i in range(at.size) if i not in held]
    sub = np.ix_(keep, keep)
    floors = np.broadcast_to(np.asarray(floor, dtype=float), at.shape)
    if not is_local_minimum(
        lambda _: 0.0,  # (only the derivatives are read)
        lambda _: g[keep],
        lambda _: H[sub],
        at[keep],
        floor=floors[keep],
        obj_scale=n_obs,
    ):
        return False
    return newton_gain(at, derivatives, keep, one_sided) <= within


def _nothing_left(
    res: Any,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    held: "tuple[int, ...]",
    one_sided: "tuple[int, ...]",
) -> bool:
    """Whether ``res`` has arrived: a maximum of its quadratic model, with
    nothing left to gain (:func:`newton_gain`, within :func:`gain_tol`),
    whatever the size of the gradient."""
    if derivatives is None:
        return False
    moving = [i for i in range(np.size(res.x)) if i not in held]
    gain = newton_gain(res.x, derivatives, moving, one_sided)
    return gain <= gain_tol(res.fun)


def judge_search(
    fun: Callable,
    res: Any,
    coefs: "list[tuple[int, int]]",
    start: "npt.ArrayLike | None" = None,
    n_obs: float = 1.0,
    verified: "bool | None" = None,
    held: "tuple[int, ...]" = (),
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
    baseline: "list[tuple[int, str]] | tuple" = (),
    walk: bool = True,
    known: "dict | None" = None,
) -> SearchVerdict:
    """What the optimiser's answer ``res`` for the objective ``fun``, from
    ``start``, is (principles 12 and 13), without a word: a likelihood with
    no finite maximum in a coefficient (``coefs`` as
    :func:`free_coefficients` gives them; see :func:`runaway_coefficients`)
    or in a parameter of the baseline distribution (``baseline``, their
    ``(position, name)`` pairs, :func:`free_baseline`: a WeibullPO's alpha
    running to infinity, towards the log-logistic proportional odds model,
    #634), else a verified maximum or not.

    ``verified`` is the caller's own verdict, where it has checked the
    answer itself (``verify_or_polish``); otherwise the answer is checked
    here, with the Hessian and gradient the no-maximum check and the
    covariance need anyway (:func:`is_verified`, ``held`` left out), and an
    answer that is not verified is polished with BFGS in the units maximum
    likelihood searches in (``preconditioned_bfgs``) and checked again, as
    ``verify_or_polish`` does. A fit that stopped short (as
    :func:`optimise_ph` and :func:`optimise_nm_tnc` flag it with
    ``quiet=True``) is usually rescued that way; an ordinary fit is already
    verified and is not touched. An objective autograd cannot differentiate
    keeps the optimiser's verdict: ``"unverified"`` if it stopped short, else
    ``"unknown"``. One not verified by then that had stopped on a slope, where
    a parameter seemed to run off, is taken on by Newton's method, and where
    that ends decides (:func:`_taken_on`). ``floor`` is each component's least
    unit for the check and the polish (:func:`coefficient_floor`), and
    ``one_sided`` the positions of the parameters with one bound
    (:func:`one_sided_positions`), which the no-maximum check judges on the log
    scale (:func:`runaways_in_units`). An answer still not verified has the
    profiles of the baseline's parameters with one bound walked
    (:func:`_walk_baseline`, #710), or, where ``walk`` is false, is judged by
    what is left to gain, with the derivatives that overflow there taken by
    differences. An answer verified here is taken the rest of the way to the
    maximum, to 1e-9 nats (1e-11 an observation), by Newton's method
    (:func:`newton_finish`, #746). ``known`` keeps what was found to run off at
    each point, for a caller that asks of the same one again.

    Where the baseline runs off, a coefficient is named with it only if the
    likelihood needs it to (:func:`_only_needed`)."""
    verdict = _judged(
        fun,
        res,
        coefs,
        start,
        n_obs,
        verified,
        held,
        floor,
        one_sided,
        baseline,
        walk,
        known,
    )
    return _only_needed(fun, verdict, coefs, start, n_obs, floor)


#: How far apart, in nats, the likelihood may end with a coefficient held and
#: without, and still be said to come to the same. (A search stops up to 1e-3
#: short of a limit that it nears as one over the square of a scale.)
_AS_HIGH = 1e-2
#: The most steps of a search for that.
_HELD_STEPS = 50


def _only_needed(
    fun: Callable,
    verdict: SearchVerdict,
    coefs: "list[tuple[int, int]]",
    start: "npt.ArrayLike | None",
    n_obs: float,
    floor: "float | npt.ArrayLike",
) -> SearchVerdict:
    """``verdict`` without the coefficients that need not run off. As a
    baseline runs off the likelihood can go to its limit whatever a coefficient
    is (units that all entered late, under a scale that goes to 0): its profile
    is then level, and whether it seems to run off as well is of rounding. So
    each, held at no effect (0: a search can begin far out on the run-off), has
    the others searched again, and is named unless the likelihood comes to the
    same. (Where it goes higher than the search did, it has no limit that the
    search had reached, and where that stopped says nothing of the
    coefficient.)

    Where that is so of several, they are held together as well: one can run
    off in the place of another (two covariates, neither of which is 0 for any
    unit that survived), and then which of them did is of the search. If the
    likelihood does not come to the same without them all, each that takes it
    there without the rest of them is named; or all are, if none does."""
    if not (verdict.no_maximum and verdict.runaway and verdict.baseline):
        return verdict
    at = np.asarray(verdict.res.x, dtype=float)
    begun = np.zeros(at.size) if start is None else np.asarray(start, float)
    unit = np.broadcast_to(np.asarray(floor, dtype=float), at.shape)
    ended = float(verdict.res.fun)

    def level(held: "list[int]") -> bool:
        """Whether the likelihood comes to the same with ``held`` at 0."""
        return _comes_to(fun, ended, held, begun, at, n_obs, unit)

    ran = [(pos, k) for pos, k in coefs if k in verdict.runaway]
    spare = [pos for pos, _ in ran if level([pos])]
    if len(spare) > 1 and not level(spare):
        carry = [pos for pos in spare if level([q for q in spare if q != pos])]
        spare = [pos for pos in spare if carry and pos not in carry]
    return verdict._replace(runaway=[k for pos, k in ran if pos not in spare])


def _comes_to(
    fun: Callable,
    ended: float,
    still: "list[int]",
    begun: npt.NDArray,
    at: npt.NDArray,
    n_obs: float,
    unit: npt.NDArray,
) -> bool:
    """Whether the least of ``fun`` with the positions ``still`` held at 0 is
    ``ended``, to ``_AS_HIGH``: as a search from ``at`` finds, where it ended,
    or, if that comes to no such place, one from ``begun``. Each has
    ``_HELD_STEPS``: where a coefficient need not run off, the likelihood is
    level in it, and the search has next to nowhere to go; one that has not
    got there by then is taken not to."""
    free = np.setdiff1d(np.arange(at.size), still)

    def of_the_rest(v: Any) -> Any:
        whole: list = [0.0] * at.size
        for k, j in enumerate(free):
            whole[j] = v[k]
        return fun(np.array(whole))

    for place in (at, begun):
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(message="Output seems independent"),
        ):
            try:
                found = preconditioned_bfgs(
                    of_the_rest,
                    place[free],
                    (),
                    Gradient(of_the_rest),
                    options={"maxiter": _HELD_STEPS},
                    floor=unit[free],
                    obj_scale=n_obs,
                )
            except (TypeError, ValueError, ArithmeticError):
                continue
        if not np.isfinite(found.fun):
            continue
        if float(found.fun) <= ended + _AS_HIGH:
            # (there, or higher than the likelihood was: then it had not
            # reached its limit)
            return bool(float(found.fun) >= ended - _AS_HIGH)
    return False


#: How far to either side of where a parameter seems to run off its profile is
#: looked at (:func:`_at_a_peak`), in the units of ``runaways_in_units``
_LOOK_ASIDE = 2.0
#: ... and by how much of it the likelihood has to be lower there: more than
#: its rounding
_LOWER = 1e-9


def _at_a_peak(
    fun: Callable,
    res: Any,
    ran: "list[int]",
    n_obs: float,
    unit: npt.NDArray,
    one_sided: "tuple[int, ...]",
) -> bool:
    """Whether the likelihood is lower on both sides of ``res.x`` along the
    profile of each parameter ``ran`` that seemed to run off there: then it is
    an ordinary peak, whatever its curvature was read as. The curvature is of
    rounding, or worse, where a parameter is far out only as a covariate is far
    from 0 (a WeibullPO's alpha of 6e90 beside a covariate near 30, #2532).
    What a search over the others may not have found yet is allowed for by the
    most that Newton's method has left to gain."""
    at = np.asarray(res.x, dtype=float)
    ended = float(res.fun)
    if at.size < 2 or not np.isfinite(ended):
        return False
    lower = ended + _LOWER * max(1.0, abs(ended))

    def falls(j: int, way: float) -> bool:
        there = at.copy()
        if j in one_sided and at[j] >= 0.0:
            there[j] = np.expm1(np.log1p(at[j]) + way * _LOOK_ASIDE)
        else:
            there[j] += way * _LOOK_ASIDE * max(abs(at[j]), unit[j])
        free = np.setdiff1d(np.arange(at.size), [j])

        def of_the_rest(v: Any) -> Any:
            whole: list = list(there)
            for k, i in enumerate(free):
                whole[i] = v[k]
            return fun(np.array(whole))

        found = preconditioned_bfgs(
            of_the_rest,
            at[free],
            (),
            Gradient(of_the_rest),
            options={"maxiter": _HELD_STEPS},
            floor=unit[free],
            obj_scale=n_obs,
        )
        slopes = search_derivatives(of_the_rest, found.x)
        if slopes is None or not np.isfinite(found.fun):
            return False
        bend, slope = slopes
        size = np.maximum(np.abs(found.x), unit[free])
        bend, slope = np.outer(size, size) * bend, size * slope
        if not (np.all(np.isfinite(bend)) and np.all(np.isfinite(slope))):
            return False
        if not np.linalg.eigvalsh(bend)[0] > 0.0:
            return False
        left = float(slope @ np.linalg.solve(bend, slope))
        return bool(float(found.fun) - left > lower)

    with (
        np.errstate(all="ignore"),
        ignoring_warnings(),
    ):
        try:
            return all(falls(j, way) for j in ran for way in (1.0, -1.0))
        except (TypeError, ValueError, ArithmeticError):
            return False


def _judged(
    fun: Callable,
    res: Any,
    coefs: "list[tuple[int, int]]",
    start: "npt.ArrayLike | None" = None,
    n_obs: float = 1.0,
    verified: "bool | None" = None,
    held: "tuple[int, ...]" = (),
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
    baseline: "list[tuple[int, str]] | tuple" = (),
    walk: bool = True,
    known: "dict | None" = None,
) -> SearchVerdict:
    """:func:`judge_search`, with all that seems to run off."""
    if not (np.isfinite(res.fun) and np.all(np.isfinite(res.x))):
        # No answer to judge (``require_finite_fit`` refuses it)
        return SearchVerdict(res, "unverified", None, [])
    positions = [pos for pos, _ in coefs] + [pos for pos, _ in baseline]
    unit = np.broadcast_to(np.asarray(floor, dtype=float), np.shape(res.x))

    known = {} if known is None else known
    # What seemed to run off from where a search stopped on its way up,
    # which says nothing of what is ahead (``at_rest``): the point, the
    # positions, and the names
    on_the_way: list = []

    def out_by(js: list, x: npt.NDArray, before: npt.NDArray) -> float:
        """How many units further out the parameters ``js`` are at ``x``."""
        return _further_out(
            before[js], x[js], unit[js], np.isin(js, one_sided)
        )

    def running_off(res: Any, derivatives: Any) -> "SearchVerdict | None":
        asked = [res.x, start, *(derivatives or ())]
        point = tuple(
            None if v is None else np.asarray(v).tobytes() for v in asked
        )
        if point not in known:
            known[point] = runaways_in_units(
                fun, res.x, positions, start, derivatives, floor, one_sided
            )
        runaway = known[point]
        if not runaway:
            return None
        numbers = [coefs[k][1] for k in runaway if k < len(coefs)]
        names = tuple(
            baseline[k - len(coefs)][1] for k in runaway if k >= len(coefs)
        )
        if not (
            at_rest(res.x, derivatives[1], floor, n_obs)
            or any(
                rises_on(fun, res.x, positions[k], derivatives, floor)
                or (
                    (k < len(coefs) or positions[k] in one_sided)
                    and rises_straight(
                        fun, res.x, positions[k], derivatives, floor, one_sided
                    )
                )
                for k in runaway
            )
        ):
            js = [
                positions[k]
                for k in runaway
                if k < len(coefs) or positions[k] in one_sided
            ]
            on_the_way[:] = [np.array(res.x, dtype=float), js, numbers, names]
            return None
        if _at_a_peak(
            fun,
            res,
            [positions[k] for k in runaway],
            n_obs,
            unit,
            one_sided,
        ):
            return None
        return SearchVerdict(
            res, "no finite maximum", derivatives, numbers, names
        )

    derivatives = search_derivatives(fun, res.x)
    off = running_off(res, derivatives)
    if off is not None:
        return off
    finish = verified is None
    if verified is None:
        if derivatives is None:
            stopped = getattr(res, "stopped_short", False)
            state = "unverified" if stopped else "unknown"
            return SearchVerdict(res, state, None, [])
        verified = is_verified(
            res.x, derivatives, n_obs, held, floor, one_sided, FINISH_FROM
        )
        if not verified:
            res, derivatives, verified = _polish(
                fun, res, derivatives, n_obs, held, floor, one_sided
            )
            if on_the_way or (not verified and baseline):
                # The polish follows a baseline parameter's run-off
                # further than the search did (a WeibullPO's alpha from
                # 2e9 on), where its profile shows it (#634), and goes on
                # from a search that had stopped on its way
                before = tuple(on_the_way)
                off = running_off(res, derivatives)
                if off is None and before and not verified:
                    # Stuck on a slope, not on its way: where Newton's method
                    # arrives from there decides
                    begun, *seen = before
                    js, numbers, names = (
                        # (what seemed to run off at either point)
                        type(one)(dict.fromkeys([*one, *other]))
                        for one, other in zip(seen, on_the_way[1:])
                    )
                    res, derivatives, verified = _taken_on(
                        fun,
                        res,
                        derivatives,
                        lambda x: out_by(js, x, begun) >= _FAR_ON,
                        n_obs,
                        held,
                        floor,
                        one_sided,
                    )
                    if not verified:
                        on_the_way.clear()
                        off = running_off(res, derivatives)
                        if off is None and on_the_way:
                            # (and what seems to only where it ended: which
                            # of a shape and the coefficient on one ridge with
                            # it shows at a point is of rounding)
                            js, numbers, names = (
                                type(one)(dict.fromkeys([*one, *other]))
                                for one, other in zip(
                                    (js, numbers, names), on_the_way[1:]
                                )
                            )
                    out = out_by(js, np.asarray(res.x), begun)
                    if (
                        off is None
                        and not verified
                        and out >= _WENT_ON
                        and (
                            out >= _FAR_ON
                            or not _nothing_left(
                                res, derivatives, held, one_sided
                            )
                        )
                    ):
                        # It rose all along and is a good way on: no finite
                        # maximum, unless it has arrived where nothing is
                        # left to gain, at a maximum too sharp for its
                        # gradient to show it
                        off = SearchVerdict(
                            res,
                            "no finite maximum",
                            derivatives,
                            numbers,
                            names,
                        )
                if off is not None:
                    return off
    if finish and verified and derivatives is not None:
        # The rest of the way to the maximum, where a flat direction
        # left the answer short of it (#746)
        res, derivatives, verified = finished(
            fun, res, derivatives, n_obs, held, floor, one_sided
        )
    if not walk and not verified and derivatives is not None:
        # (what is left to gain says it: a gradient that is large in units of
        # the parameters' sizes is next to nothing across so thin a ridge)
        there = filled_derivatives(fun, res.x, floor)
        verified = _nothing_left(res, there, held, one_sided)
    if walk and not verified and derivatives is not None:
        # A baseline shape or scale on its way to a limit of the family,
        # or a fit stopped short of a maximum where the Hessian cannot be
        # had: its profile, walked (#710)
        walked = _walk_baseline(
            fun,
            res,
            derivatives,
            coefs,
            n_obs,
            held,
            floor,
            one_sided,
            baseline,
            finish,
        )
        if walked is not None:
            return walked
    if verified and derivatives is not None:
        far = _far_run_off(
            fun, res, derivatives, coefs, floor, one_sided, baseline
        )
        if far is not None:
            return far
    return SearchVerdict(res, reached(verified), derivatives, [])


def inside_and_known(
    known: Any, fitter: Any, data: SurpyvalData
) -> "Callable[[npt.NDArray], bool]":
    """The convex set of ``known`` coordinates, less the points at which a
    row's probability is not known (``tail_is_known``): a row at the floor of
    its probability gives no slope to go by. The proof asks this of the
    answer, of every point it takes a slope at, and of the corners of the
    region that is left for the maximum."""

    def inside(t: npt.NDArray) -> bool:
        if not in_the_set(known.positive, t):
            return False
        return tail_is_known(fitter, data, PROVEN_WITHIN, *known.back(t))

    return inside


def _gamma_lives(
    kind: str, fitter: Any, data: SurpyvalData
) -> "Callable[[npt.NDArray, dict], Lives | None] | None":
    """The lives of a Gamma accelerated failure time regression at its
    parameters, for :func:`prove_verdict`; ``None`` for any other."""
    if (kind, family_of(fitter.dist)) != (
        "Accelerated Failure Time",
        "Gamma_",
    ):
        return None
    Z = np.asarray(data.Z, dtype=float)

    def lives(params: npt.NDArray, held: dict) -> "Lives | None":
        if min(held, default=2) < 2:
            return None
        shape, rate = params[:2]
        # (a coefficient held adds what is known to each row)
        kept = [j for j in range(Z.shape[1]) if 2 + j not in held]
        known = [i - 2 for i in held]
        design = np.column_stack([np.ones(len(Z)), Z[:, kept]])
        c = np.concatenate([[np.log(rate / shape)], params[2:][kept]])
        shift = Z[:, known] @ params[2:][known] if held else None
        return Lives(float(shape), design, c, shift)

    return lives


def _log_linear_coordinates(
    kind: str,
    fitter: Any,
    data: SurpyvalData,
    params: npt.NDArray,
    held: dict,
) -> Any:
    """The coordinates in which the likelihood of a log-linear regression
    is concave, for :func:`prove_verdict`."""
    from .royston_parmar_regression import SplineBaseline

    dist = fitter.dist
    if type(dist) is SplineBaseline:
        return spline_coordinates(dist.knots, dist.scale, data, params, held)
    k_coef = params.size - fitter.k_dist
    known = regression_coordinates(kind, dist, data, k_coef, held)
    if known is None:
        known = grouped_coordinates(kind, dist, data, k_coef, held)
    if known is None:
        known = held_shape_coordinates(kind, fitter, data, k_coef, held)
    return known


#: What is said of an answer at which a row's probability is not known.
_BELOW_FLOATS = (
    "at it an interval- or left-censored row, or a truncation window, has a "
    "probability too small for floating point, so the likelihood there is "
    "not known. Another answer is likely to fit better: fit without init=, "
    "or with one nearer to that row, and check that the row is right"
)


def at_known_tail(
    verdict: SearchVerdict,
    fitter: Any,
    data: SurpyvalData,
    params: npt.ArrayLike,
) -> SearchVerdict:
    """``verdict``, "unverified" with the reason where a row of ``data`` is
    so far down the lower tail at the answer, ``params``, that its
    probability is not known (``tail_is_known``): the checks that the answer
    passed were made of a likelihood that is not the data's. Every fit that
    takes interval- or left-censored rows or windows asks this before it
    says what it reached (a fit of exact and running units, as a frailty or
    a time-varying one, has no such row)."""
    if verdict.maximum not in (*PASSED_CHECKS, "unverified"):
        return verdict
    if below_floats(fitter, data, params) is None:
        return verdict
    return verdict._replace(
        maximum="unverified", reason=_BELOW_FLOATS, gap=None
    )


def below_floats(
    fitter: Any, data: SurpyvalData, params: npt.ArrayLike
) -> "str | None":
    """What to say of an answer at which :func:`at_known_tail` finds such a
    row; ``None`` for any other."""
    with np.errstate(all="ignore"):
        at = np.asarray(params, dtype=float)
        known = tail_is_known(fitter, data, PROVEN_WITHIN, *at)
    return None if known else _BELOW_FLOATS


def prove_verdict(
    fun: Callable,
    verdict: SearchVerdict,
    fitter: Any,
    coordinates_of: "Callable[[npt.NDArray, dict], Any]",
    data: SurpyvalData,
    maps: "tuple[Callable, Callable]",
    free: "list[int]",
    quiet: bool = False,
    lives_of: "Callable[[npt.NDArray, dict], Lives | None] | None" = None,
) -> SearchVerdict:
    """``verdict``, with its answer proven to be the maximum of the
    likelihood, over every parameter value there is, where the likelihood of
    ``fitter`` is concave on ``data``: in the coordinates
    ``coordinates_of(params, held)`` of its parameters, ``params`` at the
    answer, with those ``held`` (by position) at their values
    (``parametric.fitters.concave``); as it is, where that is ``None``.

    ``maps`` are the search's ``(transform, natural)``: from the
    parameters to its scale, one by one, and from the search vector to all
    the parameters; ``free`` the positions of those searched. An answer
    more than 1e-6 short is taken there by Newton's method, whatever the
    search said of it, and one without a proof is ``"unverified"`` where it
    passed the checks. A bootstrap's refit that passes them is left at
    that: only its estimates are used. With ``quiet`` one that passed the
    checks stays what they say where the proof is lost. ``lives_of`` gives a
    Gamma regression's lives at its parameters and those held, for the proof
    of a fit with too few failures for a concave likelihood
    (``parametric.fitters.gamma_proof``), which leaves the answer where it
    is. Where a row is so far down the lower tail that its probability is not
    known, nothing is proven, and the answer has passed no check worth the
    name: ``"unverified"``."""
    if verdict.reason == _LEVEL:
        # (one of many with the highest likelihood there is)
        return verdict
    data = telling(data, fitter)
    if verdict.maximum in PASSED_CHECKS and estimates_only_active():
        return verdict
    transform, natural = maps
    x = np.asarray(verdict.res.x, dtype=float)
    if not np.all(np.isfinite(x)):
        return verdict
    with np.errstate(all="ignore"):
        params = np.asarray(natural(x), dtype=float)
    verdict = at_known_tail(verdict, fitter, data, params)
    held = {i: params[i] for i in range(params.size) if i not in free}
    known = coordinates_of(params, held)
    if known is None or not free:
        if lives_of is None or verdict.maximum not in PASSED_CHECKS:
            return verdict
        lives = lives_of(params, held)
        gap = (
            None
            if lives is None
            else regression_gap(
                data, lives, -float(verdict.res.fun), AT_A_REGRESSION
            )
        )
        if gap is None:
            return verdict
        return verdict._replace(maximum="verified", gap=gap)
    covariance = None
    if verdict.derivatives is not None:
        with np.errstate(all="ignore"):
            try:
                J = np.atleast_2d(jacobian(natural)(x))
                covariance = J @ np.linalg.inv(verdict.derivatives[0]) @ J.T
            except np.linalg.LinAlgError:
                pass

    proven = prove_in(
        lambda p: fitter.neg_ll(data, *p),
        (known.to, known.back, inside_and_known(known, fitter, data)),
        flat_of(params.size, [known.held[i](v) for i, v in held.items()]),
        params,
        covariance,
    )
    if proven is None or not proven[0].holds:
        if verdict.maximum not in PASSED_CHECKS or quiet or known.quiet:
            return verdict
        return verdict._replace(maximum="unverified", reason=UNPROVEN)
    proof, values = proven
    res, derivatives = verdict.res, verdict.derivatives
    if proof.moved:
        with np.errstate(all="ignore"):
            x = np.asarray(transform(values), dtype=float)[free]
            res = copy.copy(res)
            res.x, res.fun, res.success = x, float(fun(x)), True
        derivatives = search_derivatives(fun, x)
    return SearchVerdict(res, "verified", derivatives, [], (), proof.short_by)


#: A verified answer with a baseline parameter of one bound further than
#: this many e-folds from it has that parameter's profile walked (#728).
FAR_EFOLDS = 50.0


def _far_run_off(
    fun: Callable,
    res: Any,
    at_res: "tuple[npt.NDArray, npt.NDArray]",
    coefs: "list[tuple[int, int]]",
    floor: "float | npt.ArrayLike",
    one_sided: "tuple[int, ...]",
    baseline: "list[tuple[int, str]] | tuple",
) -> "SearchVerdict | None":
    """The "no finite maximum" of :func:`judge_search` for an answer
    ``res`` that its derivatives (``at_res``) verify, where a baseline
    parameter with one bound, more than ``FAR_EFOLDS`` from it, runs to
    it on its profile (``walk_profile``); else ``None``.

    So far out, the derivatives can be rounding: a LogNormalPH whose sigma
    runs to 0 with a coefficient (the hazard rising from 0 at a
    threshold) rises by 1e-9 nats over the 7 e-folds from 1e-80 to
    1e-83, where log_ndtr's derivatives are rounding, and a search that
    stopped at 1e-80 passed the test of a maximum there, though one that
    stopped at 1e-83 did not (its Hessian overflowed) and walked the
    profile to the limit. A maximum that far out (a WeibullPO's alpha at
    1e-141) is found on its walk and stays as it was."""
    for pos, _ in baseline:
        if pos not in one_sided:
            continue
        if abs(to_log(float(res.x[pos]))) <= FAR_EFOLDS:
            continue
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(message="Output seems independent"),
        ):
            found = walk_profile(fun, res.x, pos, one_sided, floor)
        if found is not None and found.kind == "run-off":
            return SearchVerdict(
                res,
                "no finite maximum",
                at_res,
                [number for at, number in coefs if at in found.running],
                tuple(name for at, name in baseline if at in found.running),
            )
    return None


def _walk_baseline(
    fun: Callable,
    res: Any,
    at_res: "tuple[npt.NDArray, npt.NDArray]",
    coefs: "list[tuple[int, int]]",
    n_obs: float,
    held: "tuple[int, ...]",
    floor: "float | npt.ArrayLike",
    one_sided: "tuple[int, ...]",
    baseline: "list[tuple[int, str]] | tuple",
    finish: bool = True,
) -> "SearchVerdict | None":
    """The verdict of :func:`judge_search` on an answer ``res`` it has
    not verified (the derivatives there ``at_res``), from the profile of
    each of the baseline's parameters with one bound (``walk_profile``,
    #710): "no finite maximum" where the likelihood rises along one to a
    limit of the family, naming it and the parameters that run off with
    it; "verified" where the profile has a maximum and the search,
    finished from there (as :func:`_polish` does), reaches a verified
    maximum -- unless ``finish`` is false, for a caller whose model is
    built from ``res`` already (the accelerated life fit). ``None`` where
    the profiles say neither (the answer stays unverified)."""
    for pos, _ in baseline:
        if pos not in one_sided:
            continue
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(message="Output seems independent"),
        ):
            found = walk_profile(fun, res.x, pos, one_sided, floor)
        if found is None:
            continue
        if found.kind == "run-off":
            return SearchVerdict(
                res,
                "no finite maximum",
                at_res,
                [number for at, number in coefs if at in found.running],
                tuple(name for at, name in baseline if at in found.running),
            )
        if not finish:
            continue
        # The profile's maximum, or the answer itself where that is no
        # better (a maximum whose Hessian autograd cannot give)
        best = found.res if found.res.fun < res.fun else res
        start = OptimizeResult(
            x=np.array(best.x, dtype=float),
            fun=float(best.fun),
            success=True,
            nit=0,
        )
        polished, derivatives, verified = _polish(
            fun,
            start,
            search_derivatives(fun, start.x),
            n_obs,
            held,
            floor,
            one_sided,
        )
        if verified and derivatives is not None:
            polished, derivatives, verified = finished(
                fun, polished, derivatives, n_obs, held, floor, one_sided
            )
        else:
            # Its Hessian by differences where autograd's overflows (the
            # model's covariance is then computed as before)
            verified = is_verified(
                polished.x,
                filled_derivatives(fun, polished.x, floor),
                n_obs,
                held,
                floor,
                one_sided,
                gain_tol(polished.fun),
            )
            if not verified:
                continue
        return SearchVerdict(polished, reached(verified), derivatives, [])
    return None


#: How many units further out a search has to take a parameter that seemed
#: to run off, for the likelihood to be seen to rise on
#: (:func:`_further_out`): a factor of 20 in what a coefficient multiplies,
#: or in a shape or a scale. The searches of the registry that were stopped
#: short went on by half a unit at most.
_WENT_ON = 3.0
#: Where a climb after one stops (:func:`_climbed`): a maximum this far on
#: would have been a factor of 1e13 away.
_FAR_ON = 30.0
#: Past how many units a coefficient's way is measured by itself: with ages
#: nearly on one law a proportional hazards model's are as large as the shape,
#: which is in the thousands at a maximum that is there, and a unit is
#: nothing. One that is far on is half as large again at least.
_LARGE = 60.0


def _further_out(
    before: npt.NDArray,
    after: npt.NDArray,
    unit: npt.NDArray,
    log: npt.NDArray,
) -> float:
    """How far the parameters went on from ``before`` to ``after``, the most
    of any: away from 0 in its ``unit`` (of one past ``_LARGE`` of them, in
    that part of itself), or, for one with one bound (``log``), in e-folds
    either way (as :func:`runaways_in_units` measures them)."""

    def folds(x: npt.NDArray) -> npt.NDArray:
        return np.where(x >= 0.0, np.log1p(np.maximum(x, 0.0)), x)

    way = np.where(before == 0.0, np.sign(after), np.sign(before))
    out = np.where(
        log,
        np.abs(folds(after) - folds(before)),
        (after - before) * way / np.maximum(unit, np.abs(before) / _LARGE),
    )
    return float(np.max(out, initial=0.0))


#: The most steps of :func:`_climbed`.
_CLIMB = 200


def _climbed(
    fun: Callable,
    res: Any,
    far: "Callable[[npt.NDArray], bool]",
    floor: "float | npt.ArrayLike" = 1.0,
) -> Any:
    """``res`` taken on by Newton's method in every parameter together, the
    directions in which the likelihood curves up turned round, for as long as
    it rises and is not ``far`` on. A search that learns the curvature as it
    goes stops on the side of a narrow ridge: with a shape of 54 a scale a
    hundredth off its best is on a steep slope, and the rise along the ridge,
    on which the shape runs off, is a thousandth of that. The derivatives are
    taken at the points the climb comes to alone, as a step too long can have
    none, and it ends at the last that has them."""
    x, now = np.asarray(res.x, dtype=float), float(res.fun)
    with np.errstate(all="ignore"), ignoring_warnings():
        found = search_derivatives(fun, x)
        for _ in range(_CLIMB):
            if found is None or not _usable(found):
                break
            H, g = found
            size = np.sqrt(np.abs(np.diag(H)))
            size = np.where(
                size > 0, 1.0 / size, np.broadcast_to(floor, x.shape)
            )
            try:
                bend, ways = np.linalg.eigh(H * np.outer(size, size))
            except np.linalg.LinAlgError:
                break
            bent = np.maximum(np.abs(bend), 1e-12 * np.max(np.abs(bend)))
            along = ways.T @ (g * size)
            step = -size * (ways @ (along / bent))
            if not float(np.sum(along**2 / bent)) > FINE_GAIN:
                break
            share, there = 1.0, float(fun(x + step))
            while not there < now and share > 1e-9:
                share *= 0.5
                there = float(fun(x + share * step))
            if not there < now:
                break
            found = search_derivatives(fun, x + share * step)
            if found is None or not _usable(found):
                break
            x, now = x + share * step, there
            if far(x):
                break
    if not now < res.fun:
        return res
    out = copy.copy(res)
    out.x, out.fun = x, now
    return out


def _usable(derivatives: "tuple[npt.NDArray, npt.NDArray]") -> bool:
    """Whether a Hessian and a gradient are all of numbers."""
    return all(bool(np.all(np.isfinite(d))) for d in derivatives)


def _taken_on(
    fun: Callable,
    res: Any,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    far: "Callable[[npt.NDArray], bool]",
    n_obs: float,
    held: "tuple[int, ...]",
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
) -> "tuple[Any, tuple[npt.NDArray, npt.NDArray] | None, bool]":
    """``(res, derivatives, verified)`` after a climb from ``res``
    (:func:`_climbed`) and, where that ends neither at a maximum nor
    ``far`` on, a polish from there (:func:`_polish`: on a slope that turns,
    the climb's steps can stay a few units long)."""
    risen = _climbed(fun, res, far, floor)
    if risen is res:
        return res, derivatives, False
    derivatives = search_derivatives(fun, risen.x)
    verified = is_verified(
        risen.x, derivatives, n_obs, held, floor, one_sided, FINISH_FROM
    )
    if verified or far(risen.x):
        return risen, derivatives, verified
    return _polish(fun, risen, derivatives, n_obs, held, floor, one_sided)


def _polish(
    fun: Callable,
    res: Any,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    n_obs: float,
    held: "tuple[int, ...]",
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
) -> "tuple[Any, tuple[npt.NDArray, npt.NDArray] | None, bool]":
    """``(res, derivatives, verified)`` after a BFGS polish of ``res``,
    kept where it is no worse (see :func:`judge_search`)."""
    with (
        np.errstate(all="ignore"),
        ignoring_warnings(message="Output seems independent"),
    ):
        try:
            polish = preconditioned_bfgs(
                fun, res.x, (), Gradient(fun), floor=floor, obj_scale=n_obs
            )
        except (TypeError, ValueError, ArithmeticError):
            polish = None
    if (
        polish is not None
        and np.all(np.isfinite(polish.x))
        and np.isfinite(polish.fun)
        and polish.fun <= res.fun
    ):
        res = polish
        derivatives = search_derivatives(fun, res.x)
    return (
        res,
        derivatives,
        is_verified(
            res.x, derivatives, n_obs, held, floor, one_sided, FINISH_FROM
        ),
    )


#: A verified answer is taken by Newton's method until the log-likelihood
#: is within this many nats of the maximum of its quadratic model
#: (``newton_gain``), or this many per observation if more, or within the
#: rounding of the log-likelihood (:func:`newton_finish`, #746). (The
#: searches stop an ordinary fit of 2000 rows 1e-8 nats short, of 20,000
#: rows 1e-7: a Newton step more for each was 15-25% of the fit's time,
#: for a change a thousandth of a standard error.) Never more than
#: ``PROVEN_WITHIN``, the 1e-6 that a proven fit is within: 1e-11 for each
#: of 300,000 rows is three times that.
FINE_GAIN = 1e-9
FINE_GAIN_PER_OBS = 1e-11
#: The most Newton steps :func:`newton_finish` takes.
FINISH_STEPS = 10


def newton_finish(
    fun: Callable,
    res: Any,
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    n_obs: float,
    held: "tuple[int, ...]" = (),
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
    fine: "float | None" = None,
) -> "tuple[Any, tuple[npt.NDArray, npt.NDArray]]":
    """``(res, derivatives)``: the verified answer ``res``, taken the rest
    of the way to its maximum by Newton's method (each parameter with one
    bound on the log scale of its distance from it, as ``newton_gain``
    measures the gain), until the gain left is within ``fine`` nats (by
    default ``FINE_GAIN``, or ``FINE_GAIN_PER_OBS`` for each of ``n_obs``
    observations, if more, but at most ``PROVEN_WITHIN``) or the rounding
    of the log-likelihood (all the way, with ``fine=0``); each step is
    kept only where it lowers ``fun``, halved up to ten times, and the
    answer only where it is still verified.

    An answer that passes may be ``FINISH_FROM`` nats (1e-3) short of the
    maximum, which is far where the likelihood is very flat in one
    direction: a WeibullPO with alpha near its limit (#583's draw 207,
    alpha 8.8e30) stopped 3e-5 nats short of its maximum (alpha 1.16e31),
    and where it stopped followed the row order (#746). An ordinary fit
    is usually that close already and is not touched."""
    keep = [i for i in range(np.size(res.x)) if i not in held]
    x = np.asarray(res.x, dtype=float)
    f = float(res.fun)
    at = derivatives
    steps = 0
    tol = max(FINE_GAIN, FINE_GAIN_PER_OBS * n_obs) if fine is None else fine
    tol = min(tol, PROVEN_WITHIN)
    with (
        np.errstate(all="ignore"),
        ignoring_warnings(message="Output seems independent"),
    ):
        for _ in range(FINISH_STEPS):
            step = _newton_step(x, at, keep, one_sided)
            if step is None:
                break
            point, gain = step
            if gain <= max(tol, rounding_of(f)):
                break
            moved = None
            for _ in range(11):
                try:
                    f_point = float(fun(point))
                except (TypeError, ValueError, ArithmeticError):
                    break
                if np.all(np.isfinite(point)) and f_point < f:
                    moved = point, f_point
                    break
                point = 0.5 * (x + point)
            if moved is None:
                break
            derivs = search_derivatives(fun, moved[0])
            if derivs is None:
                break
            (x, f), at = moved, derivs
            steps += 1
    if not steps or not is_verified(
        x, at, n_obs, held, floor, one_sided, FINISH_FROM
    ):
        return res, derivatives
    out = copy.copy(res)
    out.x, out.fun = x, f
    return out, at


def finish_by_slopes(
    fun: Callable,
    res: Any,
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    one_sided: "tuple[int, ...]" = (),
) -> "tuple[Any, tuple[npt.NDArray, npt.NDArray]]":
    """``(res, derivatives)``: the answer ``res``, at the maximum to the
    rounding of the log-likelihood, taken on by Newton steps for as long as
    the gain left, read from the slopes alone, falls (three at most). The
    slopes have digits left there: a parameter of a tiny unit can still be
    where they are far from 0 in units of 1."""
    keep = list(range(np.size(res.x)))
    out = res
    for _ in range(3):
        step = _newton_step(out.x, derivatives, keep, one_sided)
        if step is None:
            break
        point, gain = step
        there = search_derivatives(fun, point)
        if (
            there is None
            or not newton_gain(point, there, keep, one_sided) < 0.5 * gain
        ):
            break
        out = copy.copy(res)
        out.x, out.fun, derivatives = point, float(fun(point)), there
    return out, derivatives


def finished(
    fun: Callable,
    res: Any,
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    n_obs: float,
    held: "tuple[int, ...]" = (),
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
    fine: "float | None" = None,
) -> "tuple[Any, tuple[npt.NDArray, npt.NDArray], bool]":
    """``(res, derivatives, verified)``: the answer ``res``, within
    ``FINISH_FROM`` of the maximum, taken the rest of the way
    (:func:`newton_finish`), and whether it is then within :func:`gain_tol`
    of it."""
    res, derivatives = newton_finish(
        fun, res, derivatives, n_obs, held, floor, one_sided, fine
    )
    within = gain_tol(float(res.fun))
    return (
        res,
        derivatives,
        is_verified(res.x, derivatives, n_obs, held, floor, one_sided, within),
    )


def finished_answer(
    fun: Callable,
    res: Any,
    n_obs: float,
    floor: "float | npt.ArrayLike" = 1.0,
) -> "tuple[Any, bool]":
    """:func:`finished` for an answer ``res`` that another check has passed
    (``is_local_minimum``), as it is where its derivatives cannot be had."""
    derivatives = search_derivatives(fun, res.x)
    if derivatives is None or not np.all(np.isfinite(derivatives[0])):
        return res, True
    res, _, verified = finished(fun, res, derivatives, n_obs, floor=floor)
    return res, verified


#: Why a fit that others equal is not the maximum, where it is not refused.
_LEVEL = "laws of different spreads fit the data equally well"


def unless_level(
    fun: Callable,
    verdict: SearchVerdict,
    data: SurpyvalData,
    dist: Any,
    words: Any,
) -> SearchVerdict:
    """``verdict``, of a fit that is not one of many with the highest
    likelihood there is (``_no_maximum.refuse_level``). Along the curve of
    those the profiles have no curvature, as those of a parameter that has
    run far off have none, and :func:`judge_search` took it for that: "the
    likelihood keeps increasing" was said of a value that it had reached.
    Such a fit is refused, or, where a refusal is not wanted, "unverified":
    its parameters are one choice of many."""
    if not refuse_level(data, dist, fun, verdict.res.x, words):
        return verdict
    return verdict._replace(
        maximum="unverified", runaway=[], baseline=(), reason=_LEVEL
    )


def _with_what_is_known(
    assembled: "Callable[[SearchVerdict], ParametricRegressionModel]",
    verdict: SearchVerdict,
) -> "tuple[ParametricRegressionModel, SearchVerdict]":
    """The model that ``assembled`` makes of ``verdict``, and the verdict,
    put right as :func:`with_the_answer` does by what every quick proof says
    of the data once there is a model to ask it of: a fit is never told to
    have no finite maximum where ``model.maximum_exists`` is true (#2532)."""
    model = assembled(verdict)
    if not verdict.no_maximum:
        return model, verdict
    model.maximum = verdict.maximum
    if not existence(model).exists:
        return model, verdict
    verdict = verdict._replace(
        maximum="unverified", runaway=[], baseline=(), exists=True
    )
    return assembled(verdict), verdict


def with_the_answer(
    fun: Callable,
    verdict: SearchVerdict,
    data: SurpyvalData,
    fitter: Any,
    fixed: dict,
) -> SearchVerdict:
    """``verdict`` put right by what the check before the search proved of
    the data (``data._answer``, an
    :class:`~surpyval.univariate.regression._no_maximum.Answer`): where
    there is a maximum, a search that ran off is "unverified", not "no
    finite maximum"; and where the laws can run to one that none of the
    family is, and the data do not settle whether one of the family is
    better (``answer.to_beat``), a fit no higher than that limit is not a
    maximum."""
    if verdict.gap is not None:
        # (a fit solved without a search, proven to be the maximum)
        return verdict
    words = LIFE if hasattr(fitter, "life_model") else COVARIATES
    verdict = unless_level(fun, verdict, data, fitter.dist, words)
    answer = getattr(data, "_answer", None)
    if answer is None or verdict.reason == _LEVEL:
        return verdict
    if answer.exists:
        verdict = verdict._replace(exists=True)
        if verdict.no_maximum:
            return verdict._replace(
                maximum="unverified", runaway=[], baseline=()
            )
    limit = answer.to_beat
    if (
        limit is None
        or verdict.maximum not in PASSED_CHECKS
        or verdict.res.fun < limit - 1e-9 * max(1.0, abs(limit))
    ):
        return verdict
    return verdict._replace(
        maximum="no finite maximum",
        baseline=tuple(name for _, name in free_baseline(fitter, fixed)),
    )


#: Why a fit that is level with a limit of its baseline is not the maximum,
#: where some parameters are better.
_PAST_THE_BEST = (
    "it stopped level with a law that no {} is, on the way to ever rarer "
    "failures or an ever wider spread, and other parameters are better: the "
    "baseline without covariates is, by {:.3g} in log-likelihood"
)


#: What is told of a fit that is on its way to such a law, with what runs off:
#: it is not the best, and no more is known.
_RAN_OFF = (
    "the search ran off with {}, towards a limit of the family that none of "
    "its members reaches, and the fit is no better than that limit; whether "
    "other parameters are better is not known"
)
_LOOK_ELSEWHERE = (
    "fit it again from another start (`init`), consider removing or "
    "coarsening the covariate, or add units seen through wider windows"
)
#: What is told of a truncated fit whose search alone says that it ran off,
#: with what did.
_STILL_ROSE = (
    "the search ran off with {}, and the likelihood of these truncated data "
    "still rose where it stopped; whether other parameters are better is not "
    "known"
)
#: What is told of a fit at a peak that such a law is above, and what to do.
_BELOW_A_LAW = (
    "a law that the {} baseline only tends to, and none of the family is, is "
    "{:.3g} higher in log-likelihood"
)
#: The same, where the law is one of a regression, with failures that are rare
#: without limit at some covariates and not at others.
_BELOW_A_LAW_OF_GROUPS = (
    "a law that the regression with the {} baseline only tends to, as "
    "failures become rare without limit at some covariates and not at others, "
    "is {:.3g} higher in log-likelihood"
)
_BELOW_A_LAW_CONSEQUENCE = (
    "The estimates, their standard errors and their bounds are of the fit's "
    "own peak, and these data tell hardly anything of the baseline's scale"
)
_BELOW_A_LAW_ADVICE = (
    "add units that were watched whether they failed or not, or compare the "
    "fits with other baselines"
)
#: How far below such a law, as a share of the size of the log-likelihood, a
#: fit still is on its way there.
_ON_THE_WAY = 1e-6


def _no_bounds(bounds: "Sequence[tuple[Any, Any]]") -> bool:
    """Whether no coefficient is kept on one side of a number."""
    return all(low is None and high is None for low, high in bounds)


def held_to_a_limit(
    verdict: SearchVerdict,
    data: SurpyvalData,
    fitter: Any,
    fixed: dict,
    coefficient_bounds: "Sequence[tuple[Any, Any]]" = (),
    groups: "Callable[[], RareGroups | None] | None" = None,
    unverified_too: bool = False,
) -> SearchVerdict:
    """``verdict`` on a fit of truncated data that passed the checks, held to
    the laws that its baseline tends to as its parameters run off (#2400). The
    regression tends to them as well, with its coefficients at 0, and no
    member is one, so a fit no higher than the best of them is not the maximum
    (``_truncated_maximum.best_limit``). Units that are in the data only
    because they failed by some age say nothing of the scale once failures are
    rare, and the likelihood is so level on the way there that a search passes
    every check. A fit well below such a law is at a peak of its own, a
    ``"local maximum"``.

    Nothing is said where the law may be out of reach: with a parameter of the
    baseline held, a coefficient held at another value than 0, or
    ``coefficient_bounds`` that leave out 0.

    With coefficients other than 0 the scale can run off at some covariates
    alone, and some baselines run off to laws of their own: ``groups`` gives
    the best such law (:mod:`~surpyval.univariate.regression._rare_groups`),
    and the fit is held to it where it is the higher. It is asked for only
    where nothing is held and no coefficient has bounds.

    A fit that passed the checks but for a proof of one peak
    (:func:`prove_verdict`) is held to the laws too, as level ground on the
    way to one is where such a proof fails; well below them it is at no peak,
    and stays ``"unverified"``. With ``unverified_too`` that goes for any fit
    that is: ground so level that the slope left is rounding passes the checks
    on one processor and not on another."""
    unproven = verdict.maximum == "unverified" and (
        unverified_too or verdict.reason == UNPROVEN
    )
    if not (verdict.maximum in PASSED_CHECKS or unproven):
        return verdict
    if verdict.gap is not None:
        return verdict
    if any(value != 0 for value in fixed.values()) or any(
        name in fixed for name in fitter.param_map
    ):
        return verdict
    if any(
        (low is not None and low > 0) or (high is not None and high < 0)
        for low, high in coefficient_bounds
    ):
        return verdict
    limit = best_limit(fitter.dist, data)
    if limit is not None and (
        limit.passed
        or limit.kind not in ("flat", "power")
        or not np.isfinite(limit.log_likelihood)
    ):
        limit = None
    some = None
    if groups is not None and not fixed and _no_bounds(coefficient_bounds):
        some = groups()
        if some is not None and (
            limit is None or limit.beaten_by(some.limit.log_likelihood)
        ):
            limit = some.limit
        else:
            some = None
    value = -float(verdict.res.fun)
    if limit is None or limit.beaten_by(value):
        return verdict
    name = getattr(fitter.dist, "name", "")
    below = limit.log_likelihood - value
    if below > _ON_THE_WAY * max(1.0, abs(value)):
        if unproven:
            return verdict
        in_groups = some is not None and bool(some.coefficients)
        words = _BELOW_A_LAW_OF_GROUPS if in_groups else _BELOW_A_LAW
        reason = words.format(name, as_weighted(below, data.n, data.w))
        return verdict._replace(maximum="local maximum", reason=reason)
    with ignoring_warnings():
        try:
            alone = fitter.dist._fit_from_surpyval_data(data)
            better = -float(alone.neg_ll()) / as_weighted(1.0, data.n, data.w)
        except ValueError:
            better = -np.inf
    if limit.beaten_by(better):
        return verdict._replace(
            maximum="unverified",
            reason=_PAST_THE_BEST.format(name, better - value),
        )
    if verdict.exists:
        return verdict._replace(maximum="unverified")
    names = [name for _, name in free_baseline(fitter, fixed)]
    if some is not None:
        return verdict._replace(
            maximum="no finite maximum",
            runaway=list(some.coefficients),
            baseline=tuple(names[i] for i in some.baseline),
            reason=_RAN_OFF,
        )
    return verdict._replace(
        maximum="no finite maximum",
        baseline=tuple(names[i] for i in runs_off(fitter.dist, limit)),
        reason=_RAN_OFF,
    )


#: How much higher than a fit that ran off, or is below a limit, an answer has
#: to be to be taken for it: a search that creeps on over level ground gains
#: up to 2.5e-5, and comes to no other answer.
_WORTH_A_MOVE = 1e-4


#: How far, as a share of its size, a log-likelihood of the package's may be
#: from the same worked out with care: far out its rows' chances can be lost
#: to rounding, and it reads as higher than it is.
_READS_THE_SAME = 1e-6


def _back_from_a_limit(
    verdict: SearchVerdict,
    better: "Callable[[], Better | None]",
    judged_whole: "Callable[[npt.NDArray], SearchVerdict | None]",
    with_care: "Callable[[SearchVerdict], float]",
) -> SearchVerdict:
    """The ``better`` answer for a fit that ran off or came to a peak below a
    limit (:func:`~surpyval.univariate.regression._rare_groups.better_answer`),
    or ``verdict`` where there is none (#2400).

    ``judged_whole`` is the whole judgement of it, the limits included, and
    only an answer that passes is taken: a fit does not move from one way off
    to another. It takes seconds, so it is asked once at most, and not for
    what is no higher. Nothing is taken where the package's own likelihood
    does not read as it does ``with_care``, in the fit or in the answer."""
    if not (verdict.no_maximum or verdict.maximum == "local maximum"):
        return verdict
    found = better()
    ours = -float(verdict.res.fun)
    if (
        found is None
        or not found.log_likelihood > ours + _WORTH_A_MOVE
        or not _reads_the_same(ours, found.before)
    ):
        return verdict
    higher = judged_whole(found.params)
    if (
        higher is None
        or higher.maximum not in PASSED_CHECKS
        or not -float(higher.res.fun) > ours + _WORTH_A_MOVE
        or not _reads_the_same(-float(higher.res.fun), with_care(higher))
    ):
        return verdict
    return higher


def _reads_the_same(ours: float, careful: float) -> bool:
    """Whether two readings of one log-likelihood agree
    (``_READS_THE_SAME``)."""
    return abs(ours - careful) <= _READS_THE_SAME * max(1.0, abs(careful))


def say_verdict(
    verdict: SearchVerdict,
    what: str = "The maximum-likelihood search",
    dist: str = "",
    values: "dict | None" = None,
    data: Any = None,
    seen: bool = False,
    far: bool = False,
    separated: "Callable[[], bool] | None" = None,
) -> None:
    """The one warning for a :class:`SearchVerdict` that is not a verified
    maximum: "No finite maximum", naming the coefficients and the
    parameters of the ``dist`` baseline (with their ``values``, by name,
    where given), or that ``what`` (the search, as the subject of a
    sentence) did not reach a verified maximum, with what the optimiser
    reported if it stopped short of one (:func:`optimise_ph`). Where
    the ``data`` fitted, if given, have no survivors (:func:`has_survivors`)
    it says what runs off and not why: late entry does it too. With
    ``seen`` it says that this is what the search saw, and not proven. With
    ``far`` (a covariate far from 0, and a baseline at Z = 0 that is another
    model at the covariate means) it names ``center=True`` where the baseline
    ran off, alone or with a coefficient. ``separated``, where given, says
    whether the covariates are shown to separate the units: the reason of a
    coefficient that ran off is given only if they do, and with ``far`` it is
    given of a baseline that ran off alone too."""
    if verdict.no_maximum:
        survivors = has_survivors(data)
        if verdict.runaway and survivors and separated is not None:
            survivors = separated()
        message, advice = _no_maximum_message(
            verdict, dist, values, survivors, far
        )
        # (the coefficient may come to rest where the baseline runs off)
        if far and verdict.baseline and not verdict.runaway and survivors:
            if separated is not None and separated():
                advice = NO_MAXIMUM_SEPARATED_ADVICE
        if seen:
            message += ". That is what the search saw, and it is not proven"
        warn_no_maximum(message, NO_MAXIMUM_CONSEQUENCE, advice)
    elif verdict.maximum == "unverified":
        res = verdict.res
        reason = verdict.reason
        if getattr(res, "stopped_short", False) and not res.success:
            reason = "the optimiser reported: {}".format(
                str(getattr(res, "message", "")).rstrip(".")
            )
        known = None
        if verdict.exists:
            known = "The data have a best answer, but it is not shown that "
            known += "this is it"
            known += f" ({reason})" if reason else ""
        warn_unverified(what, reason, known=known)
    elif verdict.maximum == "local maximum" and verdict.reason:
        warn_local_maximum(
            verdict.reason, _BELOW_A_LAW_CONSEQUENCE, _BELOW_A_LAW_ADVICE
        )


def finish_search(
    fun: Callable,
    res: Any,
    coefs: "list[tuple[int, int]]",
    start: "npt.ArrayLike | None" = None,
    n_obs: float = 1.0,
    verified: "bool | None" = None,
    what: str = "The maximum-likelihood search",
    held: "tuple[int, ...]" = (),
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
    baseline: "list[tuple[int, str]] | tuple" = (),
    dist: str = "",
    values: "dict | None" = None,
    data: Any = None,
) -> SearchVerdict:
    """:func:`judge_search`, then its one warning (:func:`say_verdict`),
    for a fit whose model does not depend on the polish (or is built after
    it), with ``floor``, ``one_sided`` and ``baseline`` as there, and
    ``dist``, ``values`` and ``data`` as for :func:`say_verdict`. Returns the
    verdict: its ``res``, its ``maximum`` for the model, and the Hessian
    and gradient of ``fun`` at ``res.x`` (``None`` where autograd cannot
    take them), for :func:`keep_information`."""
    verdict = judge_search(
        fun,
        res,
        coefs,
        start,
        n_obs,
        verified,
        held,
        floor,
        one_sided,
        baseline,
    )
    say_verdict(verdict, what, dist, values, data)
    return verdict


#: A baseline parameter moved to Z = 0 that moves, there, less than this
#: fraction of the run-off's largest component along it (in the units of
#: ``runaways_in_units``) stays where it is at Z = 0 (#760): about 1e-5
#: of it where every event is at Z = 0, and as much as the coefficients
#: where the baseline there runs on with them.
ORIGIN_STILL = 1e-2


def _units(
    x: npt.NDArray, floor: "float | npt.ArrayLike", one_sided: tuple
) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray]":
    """``(u, size, log)``: the search vector ``x`` in the units of
    ``runaways_in_units`` (``u / size``), each parameter with one bound
    (``one_sided``, the mask ``log``) as the log of its distance from
    it."""
    log = np.zeros(x.size, dtype=bool)
    log[list(one_sided)] = True
    u = np.where(log & (x >= 0.0), np.log1p(np.abs(x)), x)
    unit = np.where(
        log, 1.0, np.broadcast_to(np.asarray(floor, dtype=float), x.shape)
    )
    return u, np.maximum(np.abs(u), unit), log


def _still_at_origin(
    verdict: SearchVerdict,
    centring: "Centring",
    names: "list[tuple[int, int, str]]",
    free: "list[int]",
    maps: "tuple[Callable, Callable, Callable]",
    floor: "float | npt.ArrayLike",
    one_sided: "tuple[int, ...]",
) -> "set[str]":
    """The ``names`` (``(index, position, name)`` of baseline parameters
    the move to Z = 0 shifts) that stay where they are at Z = 0 along the
    run-off: the Newton step at the answer, taken in the units of
    ``runaways_in_units``, where its run-off part dominates, moves each
    of them at Z = 0 by less than ``ORIGIN_STILL`` of its largest
    component (see :func:`baseline_at_origin`)."""
    if verdict.derivatives is None:
        return set()
    transform, inv_trans, const = maps
    H, g = verdict.derivatives
    x = np.asarray(verdict.res.x, dtype=float)
    u, size, log = _units(x, floor, one_sided)
    linear = log & (x >= 0.0)
    d1 = size * np.where(linear, x + 1.0, 1.0)
    d2 = size**2 * np.where(linear, x + 1.0, 0.0)
    H_v = np.outer(d1, d1) * H + np.diag(g * d2)
    if not (np.all(np.isfinite(H_v)) and np.all(np.isfinite(g))):
        return set()
    step = -finite_pinv(H_v, hermitian=True) @ (d1 * g)
    largest = float(np.max(np.abs(step)))
    if not (np.isfinite(largest) and largest > 0.0):
        return set()
    h = 1e-6 / largest

    def at_origin(v: npt.NDArray) -> npt.NDArray:
        w = size * v
        point = np.where(log & (w >= 0.0), np.expm1(w), w)
        moved = centring.to_origin(np.asarray(inv_trans(const(point))))
        return np.asarray(transform(moved), dtype=float)[free]

    ahead, behind = at_origin(u / size + h * step), at_origin(
        u / size - h * step
    )
    if not (np.all(np.isfinite(ahead)) and np.all(np.isfinite(behind))):
        return set()
    u_a, size_a, _ = _units(ahead, floor, one_sided)
    u_b, _, _ = _units(behind, floor, one_sided)
    return {
        name
        for _, pos, name in names
        if abs(u_a[pos] - u_b[pos]) / size_a[pos] < ORIGIN_STILL * 2e-6
    }


def baseline_at_origin(
    verdict: SearchVerdict,
    fitter: Any,
    centring: "Centring | None",
    params_c: npt.NDArray,
    start: npt.NDArray,
    coefs: "list[tuple[int, int]]",
    fixed: dict,
    pmap: dict,
    maps: "tuple[Callable, Callable, Callable]",
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
) -> SearchVerdict:
    """``verdict`` naming only the baseline parameters that run off at
    ``Z = 0``, for a fit with no finite maximum whose baseline is moved
    there from the covariate means (``centring``) (#760).

    The search runs on centred covariates, where a parameter that the
    move shifts (``centring.moved``, a location or scale) runs off with
    the coefficients whenever they do and the covariate means are not 0.
    With every event at Z = 0, a LogisticPO's mu at the means runs on with
    the coefficients, while its mu at Z = 0, which the model reports, is
    the finite 6.941. Where there are no events at Z = 0 the baseline
    there runs on too (a WeibullPH's alpha to 0 along a coefficient of
    1/T). Such a parameter is left unnamed where both say it stays where
    it is at Z = 0: the run-off's direction (:func:`_still_at_origin`),
    and the check of :func:`judge_search` made as the model has it, at
    Z = 0 (on the objective of the data as given, from the fit's
    ``start`` and its answer ``params_c`` moved there, in the search's
    units: ``maps`` are the ``(transform, inv_trans, const)`` of
    ``bounds_convert`` for the parameters ``fixed`` and coefficients
    ``pmap``), which must find the same coefficients running off."""
    if not (
        verdict.no_maximum
        and verdict.runaway
        and centring is not None
        and centring.maps_back
        and centring.raw is not None
    ):
        return verdict
    transform, inv_trans, const = maps
    free = free_parameters(fitter, fixed, pmap)
    baseline = free_baseline(fitter, fixed)
    names = [
        (i, pos, name)
        for pos, name in baseline
        for i in centring.moved
        if fitter.parameter_names[i] == name and name in verdict.baseline
    ]
    if not names:
        return verdict
    positions = [pos for pos, _ in coefs] + [pos for pos, _ in baseline]
    with (
        np.errstate(all="ignore"),
        ignoring_warnings(message="Output seems independent"),
    ):
        try:
            still = _still_at_origin(
                verdict, centring, names, free, maps, floor, one_sided
            )
            if not still:
                return verdict
            at = np.asarray(
                transform(centring.to_origin(params_c)), dtype=float
            )[free]
            begin = np.asarray(
                transform(centring.to_origin(inv_trans(const(start)))),
                dtype=float,
            )[free]
            found = runaways_in_units(
                make_objective(fitter, centring.raw, inv_trans, const),
                at,
                positions,
                begin,
                None,
                floor,
                one_sided,
            )
        except (
            TypeError,
            ValueError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ):
            return verdict
    numbers = [coefs[k][1] for k in found if k < len(coefs)]
    if not set(verdict.runaway).issubset(numbers):
        return verdict
    running = {baseline[k - len(coefs)][1] for k in found if k >= len(coefs)}
    return verdict._replace(
        baseline=tuple(
            name
            for name in verdict.baseline
            if name not in still or name in running
        )
    )


def natural_information(
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    to_natural: Callable,
    t: npt.ArrayLike,
) -> "npt.NDArray | None":
    """The Hessian of the negative log-likelihood in the natural
    parameters, from its Hessian ``H_t`` and gradient ``g_t`` in the
    search space (``derivatives``, at ``t``), where ``to_natural`` maps the
    search vector to the natural free parameters one coordinate at a time,
    ``p = phi(t)``. By the chain rule ``g_t = phi' g_p`` and ``H_t = D H_p D
    + diag(g_p phi'')``, ``D = diag(phi')``, which is inverted exactly (to
    rounding).

    ``None`` where it cannot serve as an observed information, so that the
    covariance is computed as before, from a numerical Hessian: ``H_t`` or
    ``H_p`` not finite or not positive definite -- a parameter the
    likelihood does not depend on (a frailty variance at its limit of 0,
    where ``phi'`` is 0 too), or a flat direction."""
    if derivatives is None:
        return None
    H_t, g_t = derivatives
    t = np.asarray(t, dtype=float)
    if not (np.all(np.isfinite(H_t)) and np.all(np.isfinite(g_t))):
        return None
    try:
        # The search-space Hessian first: where it is not positive
        # definite the covariance stays as it was.
        np.linalg.cholesky(H_t)
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(message="Output seems independent"),
        ):
            # phi' and, from the same trace, phi'' (each coordinate's map
            # depends on that coordinate alone).
            vjp, d1 = make_vjp(elementwise_grad(to_natural))(t)
            d2 = np.asarray(vjp(np.ones_like(t)), dtype=float)
            d1 = np.asarray(d1, dtype=float)
            g_p = g_t / d1
            H_p = (H_t - np.diag(g_p * d2)) / np.outer(d1, d1)
        if not np.all(np.isfinite(H_p)):
            return None
        H_p = 0.5 * (H_p + H_p.T)
        np.linalg.cholesky(H_p)
    except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None
    return H_p


def keep_information(
    model: Any,
    no_maximum: bool,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    inv_trans: Callable,
    const: Callable,
    t: npt.ArrayLike,
    centring: "Centring | None",
    on_bounds: bool = False,
    solved: "tuple[npt.NDArray, npt.NDArray] | None" = None,
) -> None:
    """Give ``model`` the exact observed information of its fit: the
    natural-space Hessian of the free parameters (:func:`natural_information`)
    at the parameters and covariate centre its covariance is computed at
    (``ParametricRegressionModel._inference_state``), which
    ``_observed_covariance`` then uses instead of a numerical Hessian.
    ``derivatives`` are those of the search objective at ``t``, whose
    natural parameters are ``inv_trans(const(t))``, and ``centring`` that
    of the fit. Not for a fit whose likelihood has no maximum
    (``no_maximum``), whose covariance stays as it was, nor where those
    parameters are not exactly the ones the model computes its covariance
    at. A fit that ends ``on_bounds`` of its coefficients has none that says
    anything of a spread: ``nan``. A fit ``solved`` without a search has the
    information itself, and its inverse."""
    unknown = derivatives is None and solved is None
    if (no_maximum or unknown) and not on_bounds:
        return
    names = model.parameter_names
    held = model._held()
    free = np.array([i for i, name in enumerate(names) if name not in held])
    if model._fit_centring is not None:
        p_hat = model._fit_centring[0]
    else:
        p_hat = model._eval_params()
    center = None if centring is None else centring.center
    if on_bounds:
        none = np.full((free.size, free.size), np.nan)
        model._information = (model._covariance_point(p_hat, center), none)
        return
    with np.errstate(all="ignore"):
        at = np.asarray(inv_trans(const(t)), dtype=float)
    if not np.array_equal(at, np.asarray(p_hat, dtype=float)):
        return
    if solved is not None:
        model._information = (
            model._covariance_point(p_hat, center),
            solved[0],
        )
        model._solved_covariance = solved[1]
        return
    H_p = natural_information(
        derivatives, lambda u: inv_trans(const(u))[free], t
    )
    if H_p is None:
        return
    model._information = (model._covariance_point(p_hat, center), H_p)


def optimise_nm_tnc(
    fun: Callable,
    init_t: npt.NDArray,
    quiet: bool = False,
    floor: "float | npt.ArrayLike" = 1.0,
) -> Any:
    """AFT/PO's historical ladder: Nelder-Mead, then TNC kept only on
    success -- and, when that ladder has not reached a stationary point,
    the gradient-based :func:`optimise_ph` ladder from where it stopped.

    Nelder-Mead runs out of iterations on the harder fits (four
    covariates on 34 tires, say), and TNC can then fail as well, or report
    success where the gradient is plainly not zero; either way the fit
    used to come back tenths of a nat short of the maximum, silently. A
    converged fit is returned exactly as before. ``quiet`` as for
    :func:`optimise_ph`.

    When autograd can differentiate the objective, the gradient ladder of
    :func:`optimise_ph` runs first, and its answer is kept when it is a
    verified optimum. Nelder-Mead was the bulk of an AFT or PO fit: 436
    derivative-free evaluations on a 5-covariate Weibull AFT, where the
    gradient ladder needs a few dozen and reaches the same maximum 4-6x
    sooner (#499). A result it cannot verify falls through to the ladder
    below, unchanged. ``floor`` is passed to :func:`optimise_ph`.
    """
    if _gradient(fun, init_t) is not None:
        fast = optimise_ph(fun, init_t, quiet=True, floor=floor)
        stopped_short = getattr(fast, "stopped_short", False)
        if np.isfinite(fast.fun) and not stopped_short:
            return fast
    res = without_slopes(fun, init_t)
    res2 = minimize(fun, res.x, method="TNC")
    best = res2 if res2.success else res
    g = _gradient(fun, best.x)
    if g is None:
        # An objective autograd cannot differentiate: the optimiser's
        # verdict is all there is.
        best.stopped_short = not best.success
        if not quiet:
            warn_if_not_converged(best)
        return best
    if best.success and _is_stationary(g, best.fun):
        return best
    # (optimise_ph warns if it cannot converge, unless quiet.)
    polished = optimise_ph(fun, best.x, quiet, floor)
    if np.isfinite(polished.fun) and polished.fun <= best.fun:
        return polished
    best.stopped_short = getattr(polished, "stopped_short", False)
    return best


def _gradient(fun: Callable, x: npt.NDArray) -> "npt.NDArray | None":
    """The autograd gradient of ``fun`` at ``x``, or ``None`` where it is
    unavailable (an objective written with in-place numpy) or not finite
    (a distribution whose derivative goes nan)."""
    try:
        with np.errstate(all="ignore"):
            g = np.asarray(jacobian(fun)(x), dtype=float)
    except (TypeError, ValueError):
        return None
    return g if np.all(np.isfinite(g)) else None


def _is_stationary(g: "npt.NDArray | None", f: float) -> bool:
    """Whether the gradient ``g`` is small next to the objective value
    ``f`` -- so a reported success really is an optimum. With no usable
    gradient the optimiser's own verdict stands."""
    if g is None:
        return True
    return bool(np.max(np.abs(g), initial=0.0) <= 1e-2 * max(1.0, abs(f)))


def _look_for_higher(
    fitter: Any,
    data: SurpyvalData,
    verdict: SearchVerdict,
    coefs: "list[tuple[int, int]]",
    logs: "tuple[int, ...]",
    natural: Callable[[npt.NDArray], Any],
    elsewhere: "Callable[[], SearchVerdict | None]",
) -> "tuple[npt.NDArray, float] | None":
    """A point of the search on truncated data with a higher likelihood than
    the peak that ``verdict`` stopped at, and by how much
    (``_second_peak.higher_peak``); ``elsewhere`` is one more search, from
    another start."""
    if verdict.derivatives is None:
        return None
    spread = np.std(np.asarray(data.Z, dtype=float), axis=0)
    # (a custom ``phi``'s parameters need not be one per column)
    units = {
        k: float(spread[j]) if j < len(spread) and spread[j] > 0 else 1.0
        for k, j in coefs
    }
    found = higher_peak(
        lambda u: in_logs(fitter, data, *natural(u)),
        verdict.res.x,
        verdict.derivatives[0],
        units,
        logs,
    )
    other = elsewhere()
    if other is not None and other.maximum in PASSED_CHECKS:
        gain = float(verdict.res.fun - other.res.fun)
        if gain > (HIGHER if found is None else found[1]):
            found = np.asarray(other.res.x, dtype=float), gain
    return found


def _say_higher_peak(
    model: ParametricRegressionModel,
    data: SurpyvalData,
    verdict: SearchVerdict,
    look: "Callable[[], tuple[npt.NDArray, float] | None]",
    natural: Callable[[npt.NDArray], Any],
    centring: "Centring | None",
    peaks: "Peaks | None" = None,
) -> bool:
    """``look`` for a higher peak of the likelihood than a verified fit to
    truncated data stopped at (:func:`_look_for_higher`), and where there is
    one say so, call the fit's ``maximum`` ``"local maximum"`` (#2101) and
    return ``True``. The estimates stay: the other peak can describe the data
    only inside the window they were seen in. Not looked for where no one is
    told (``quiet_maximum_warnings``, ``estimates_only``: a bootstrap's
    refits), nor where the ``peaks`` are known, the fit is at the highest and
    another search has nothing to add (``Peaks.look_too``). A fit that a law
    its baseline tends to is above is at a peak too
    (:func:`held_to_a_limit`)."""
    below_a_law = verdict.maximum == "local maximum"
    if (
        not (verdict.maximum in PASSED_CHECKS or below_a_law)
        or verdict.gap is not None
        or maximum_warnings_quiet()
        or estimates_only_active()
        or not is_truncated(model.data, model.distribution.support)
    ):
        return False
    neg_ll = float(verdict.res.fun)
    place = higher_place(peaks, neg_ll, HIGHER)
    if below_a_law and peaks and place is peaks.beyond:
        # (on the way to that law, or as good as)
        return False
    if place is not None:
        # (one that the search from it did not arrive at)
        gain = neg_ll + place.log_likelihood
        return say_local(model, place.params, gain, data, centring)
    if peaks and not peaks.look_too:
        return False
    found = look()
    if found is None:
        return False
    values, gain = found
    with np.errstate(all="ignore"):
        values = np.asarray(natural(values), dtype=float)
        if peaks and peaks.value_at is not None:
            # (far out the search's own can be of chances lost to rounding)
            gain = neg_ll + peaks.value_at(values)
    if not gain > HIGHER:
        return False
    return say_local(model, values, gain, data, centring)


def say_local(
    model: ParametricRegressionModel,
    values: npt.NDArray,
    gain: float,
    data: SurpyvalData,
    centring: "Centring | None",
) -> bool:
    """Say of a fit to truncated data that its likelihood is higher, by
    ``gain``, at the parameters ``values`` (in the coordinates of the search),
    and call its ``maximum`` ``"local maximum"``; ``False`` where those cannot
    be given."""
    gain = as_weighted(gain, data.n, data.w)
    with np.errstate(all="ignore"):
        if centring is not None and centring.maps_back:
            values = np.asarray(centring.to_origin(values), dtype=float)
    if not np.all(np.isfinite(values)):
        return False
    init = ", ".join(f"{v:.6g}" for v in values)
    model.maximum = "local maximum"
    warn_local_maximum(
        "the likelihood of these truncated data rises to more than one "
        "place, and from another start it is higher (the log-likelihood is "
        f"{gain:.3g} higher at the init below, and may be more beyond it)",
        "The estimates reported, their standard errors and their bounds are "
        "of the lower peak, near where the search starts",
        f"fit it again with init=[{init}] and compare the two (that fit may "
        "not settle), or fit a model with fewer parameters",
    )
    return True


#: How much higher than the law that a second start is made from an answer in
#: doubt can be: far out, where the rows' probabilities are lost, a likelihood
#: can read as thousands higher.
_BETTER = 2.0
#: How much higher the likelihood must be somewhere that no search reached for
#: the user to be told.
_MISSED = 0.01
#: What is told then, by how much; and what to do, where the same baseline at
#: the covariate means is better, and where it is not.
_TOO_FAR = (
    "a covariate is far from 0, and a baseline that at Z = 0 is too far from "
    "the data to be fitted there describes them better, by about {:.3g} in "
    "log-likelihood: use "
)
_CENTRE = (
    "fit(..., center=True), which has the baseline at the covariate means"
)
_THE_LAW = "{}, which that model comes to be there"
#: What is told of a fit that settled nowhere, where that does and is better.
_FAR_OFF = (
    "a covariate is far from 0, and a baseline at the covariate means "
    "describes the data better, by {:.3g} in log-likelihood: use "
    "fit(..., center=True)"
)
#: What is told of a fit far from 0 where a law that its family does not come
#: near has no maximum, and is higher.
_MAY_RUN_OFF = (
    "a covariate is far from 0, and {} has no finite maximum on these data, "
    "as where nobody at one level of a covariate has failed: this model can "
    "have none either, or this fit can be its maximum"
)


def _can_be_moved(
    centring: "Centring | None",
    fitter: Any,
    params: npt.ArrayLike,
    verdict: SearchVerdict,
) -> bool:
    """Whether the model at ``params``, on centred covariates, has the same
    likelihood with its baseline moved to ``Z = 0``: one far out may not, and a
    fit that is there already is not left for it."""
    if centring is None or not centring.maps_back:
        return True
    with np.errstate(all="ignore"):
        at = np.asarray(centring.to_origin(np.asarray(params)), dtype=float)
        there = float(fitter.neg_ll(centring.raw, *at))
    here = float(verdict.res.fun)
    return bool(abs(there - here) <= 1e-9 * max(1.0, abs(here)))


def _from_another(
    searched: Callable,
    transform: Callable,
    params: "npt.ArrayLike | None",
    verdict: SearchVerdict,
    start: npt.NDArray,
) -> "tuple[SearchVerdict, npt.NDArray]":
    """``(verdict, start)`` of a fit searched from ``params`` too (if any):
    the answer from there and its start, where it passes the checks or runs
    off, and is higher, else those given. Of one that did not arrive, what a
    search from there saw run off as high up as it (``_MISSED``) is said."""
    if params is None:
        return verdict, start
    second = np.asarray(transform(np.asarray(params)), dtype=float)
    other = searched(second)
    if (
        other.maximum != "unverified"
        and other.res.fun < verdict.res.fun - GAIN_TOL
    ):
        return other, second
    if (
        other.no_maximum
        and verdict.maximum == "unverified"
        and other.res.fun < verdict.res.fun + _MISSED
    ):
        verdict = verdict._replace(
            maximum="no finite maximum",
            runaway=other.runaway,
            baseline=other.baseline,
        )
    return verdict, start


def _from_a_level_hazard(
    fitter: Any,
    kind: str,
    data: SurpyvalData,
    fixed: "dict[str, float]",
    phi_bounds: Any,
    maps: "tuple[Callable, Callable]",
    searched_for: "list[int]",
    searches: "tuple[Callable, Callable]",
    verdict: SearchVerdict,
    start: npt.NDArray,
    moved: list,
) -> "tuple[SearchVerdict, npt.NDArray]":
    """``(verdict, start)`` of a Gompertz whose search settled nowhere,
    searched again from next to the exponential law that it contains
    (:func:`constant_hazard`), or, with the baseline held, from where the
    search ended, its steps in the units of that place: the answer from there
    where it is an ordinary peak, and higher, and else those given. Whatever
    else the second search comes to, or fails in, is left. ``searches`` are
    the optimiser, and what is said of its answer. That takes ten times as long
    on the way to a limit, for the walk of the profiles, and so is asked in
    full only of an answer that is higher and seems a peak without.
    ``maps`` go to the search's scale and back, and ``moved`` gets an entry
    where the answer is the second's (:func:`fit_log_linear`)."""
    if name_of_ours(fitter.dist) != "Gompertz" or not nothing_bounded(
        phi_bounds, data.Z
    ):
        return verdict, start
    transform, natural = maps
    try:
        level = constant_hazard(kind, fitter.dist, data, fixed)
        if level is None:
            level = np.asarray(natural(verdict.res.x), dtype=float)
        second = np.asarray(transform(level), dtype=float)[searched_for]
        optimised, judged = searches
        least = float(verdict.res.fun) - GAIN_TOL
        res = optimised(second)
        if not float(res.fun) < least:
            return verdict, start
        if judged(res, second, walk=False).maximum not in PASSED_CHECKS:
            return verdict, start
        other = judged(res, second)
    except (TypeError, ValueError, ArithmeticError):
        return verdict, start
    if other.maximum not in PASSED_CHECKS or not (
        float(other.res.fun) < least
    ):
        return verdict, start
    moved.append(other)
    return other, second


#: How far a baseline has run off, in the logs of its parameters (the log of
#: the odds of one below 1), where a search from a guess and one from its
#: limit are told apart: three decades.
_THREE_DECADES = 7.0
#: How near two run-offs end to be taken for one, in the log-likelihood.
_SAME_HEIGHT = 1e-4


def _from_its_own(
    searched: Callable,
    second: npt.NDArray,
    logs: Callable[[npt.NDArray], npt.NDArray],
    verdict: SearchVerdict,
    start: npt.NDArray,
) -> "tuple[SearchVerdict, npt.NDArray]":
    """``(verdict, start)`` of a fit searched from ``second`` too, where the
    search of its baseline alone stopped (``logs`` gives the baseline's
    parameters so): the more likely of the two, with what was said of it.
    Where that had run off, or the first search did, and the baseline is
    still about as far off, nothing on the way tells a peak from the limit.
    Of an answer from there no peak is said then: it runs off if either
    search saw that, else it is unverified. The first is said to run off only
    where the second did so, at the same height (``_SAME_HEIGHT``)."""
    other = searched(second)
    guess = logs(start)

    def off(found: SearchVerdict, to: npt.NDArray) -> bool:
        # whether it is at least about as far from the guess as ``to``
        way = logs(to) - guess
        gone = logs(np.asarray(found.res.x)) - guess
        far = gone * np.sign(way) > 0.5 * np.abs(way)
        return bool(np.any((np.abs(way) > _THREE_DECADES) & far))

    def as_seen(best: SearchVerdict, by: SearchVerdict) -> SearchVerdict:
        return best._replace(
            maximum=by.maximum, runaway=by.runaway, baseline=by.baseline
        )

    if other.res.fun < verdict.res.fun - GAIN_TOL:
        ran = verdict.no_maximum and bool(verdict.baseline)
        if other.maximum in PASSED_CHECKS and (
            off(other, second) or (ran and off(other, verdict.res.x))
        ):
            if verdict.no_maximum:
                other = as_seen(other, verdict)
            else:
                other = other._replace(maximum="unverified")
        return other, second
    if (
        verdict.maximum in PASSED_CHECKS
        and off(verdict, second)
        and other.no_maximum
        and other.baseline
        and other.res.fun < verdict.res.fun + _SAME_HEIGHT
    ):
        verdict = as_seen(verdict, other)
    return verdict, start


def _searched_twice(
    fitter: Any,
    data: Any,
    searched: Callable,
    maps: "tuple[Callable, Callable]",
    free: Any,
    fixed: dict,
    so_far: "tuple[npt.NDArray, SearchVerdict, npt.NDArray]",
) -> "tuple[SearchVerdict, npt.NDArray]":
    """``(verdict, start)`` of a fit of a family of ``SEARCHED_TWICE`` whose
    start was guessed, or whose search failed, searched from where the search
    of its baseline alone stops too (:func:`_from_its_own`); of any other as
    it is. ``so_far`` holds the parameters begun from, the verdict and its
    start; ``maps`` go to the scale of the search and back."""
    began, verdict, start = so_far
    guessed = getattr(data, "_guessed", None)
    if (
        guessed is None
        or name_of_ours(fitter.dist) not in SEARCHED_TWICE
        or any(name in fixed for name in fitter.param_map)
        or not (guessed or verdict.maximum not in PASSED_CHECKS)
    ):
        return verdict, start
    # (the more likely of the two ways off is reported)
    own = own_search(fitter.dist, data)
    if own is None or not np.any(own != began[: own.size]):
        return verdict, start
    transform, natural = maps
    begin = np.append(own, began[own.size :])

    def logs(u: npt.NDArray) -> npt.NDArray:
        params = np.asarray(natural(u), dtype=float)
        out = np.log(params[: own.size])
        for i, (_, top) in enumerate(fitter.dist.bounds):
            if top is not None:
                out[i] -= np.log(top - params[i])
        return out

    second = np.asarray(transform(begin), dtype=float)[free]
    return _from_its_own(searched, second, logs, verdict, start)


#: The most steps of :func:`_by_newton`, in all its rounds: a search that came
#: to a peak took 64 at most.
_NEWTON_STEPS = 100


def _by_newton(
    fun: Callable, x: npt.NDArray, floor: "float | npt.ArrayLike"
) -> "OptimizeResult | None":
    """The search for a minimum of ``fun`` from ``x`` by Newton's method in a
    region that it trusts (``trust-exact``: Conn, Gould & Toint, "Trust-Region
    Methods", 2000), with the exact derivatives and each parameter in units of
    its own size, at least ``floor``. With a covariate far from 0 the baseline
    at ``Z = 0`` and the coefficient move together along a ridge a thousand
    times as long as it is wide, on which a search that learns the curvature as
    it goes stops, or takes the ridge for a likelihood without a maximum.
    ``None`` where the derivatives cannot be had."""
    size = np.maximum(np.abs(x), floor)
    kept: dict = {}

    def at(u: npt.NDArray) -> "tuple[npt.NDArray, npt.NDArray]":
        key = u.tobytes()
        if key not in kept:
            found = search_derivatives(fun, u * size)
            if found is not None and not np.all(np.isfinite(found[0])):
                # (a scale of 1e-160 has a second derivative that overflows)
                found = filled_derivatives(fun, u * size, floor)
            if found is None or not all(np.all(np.isfinite(d)) for d in found):
                raise ArithmeticError("no derivatives")
            kept.clear()
            kept[key] = found
        return kept[key]

    def value(u: npt.NDArray) -> float:
        f = float(fun(u * size))
        return f if np.isfinite(f) else 1e300

    best = None
    u = x / size
    left = _NEWTON_STEPS
    while left > 0:
        # Each round in the units of the curvature where it starts, so that
        # the region trusted is as long as the ridge there
        try:
            curve, along = np.linalg.eigh(at(u)[0] * np.outer(size, size))
            units = along / np.sqrt(np.maximum(np.abs(curve), 1e-8))
            start = u
            found = minimize(
                lambda v: value(start + units @ v),
                np.zeros(u.size),
                jac=lambda v: units.T @ (at(start + units @ v)[1] * size),
                hess=lambda v: units.T
                @ (at(start + units @ v)[0] * np.outer(size, size))
                @ units,
                method="trust-exact",
                options={
                    "maxiter": left,
                    "gtol": 1e-6,
                    "initial_trust_radius": 1.0,
                },
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            break
        left -= max(int(found.nit), 1)
        gained = np.inf if best is None else best.fun - found.fun
        if best is None or gained > 0.0:
            u = start + units @ found.x
            best = OptimizeResult(
                x=u * size, fun=float(found.fun), success=True
            )
        if not gained > FINE_GAIN:
            break
    return best


#: How far a fit may be below one of a family that it contains, as a limit.
_NO_WORSE = 1e-6


def _along_the_ridge(
    fun: Callable,
    verdict: SearchVerdict,
    on: "OptimizeResult | None",
    judged: Callable[[Any], SearchVerdict],
    law: "Callable[[], FarStart | None]",
    coefs: "list[tuple[int, int]]",
    floor: "float | npt.ArrayLike",
) -> SearchVerdict:
    """What Newton's method comes to, on the ridge that a covariate far from
    0 makes of the likelihood, from where the search with ``verdict`` stopped
    (``on``, :func:`_by_newton`): that where it is higher and stands, else
    ``verdict``."""
    if on is None or not on.fun < verdict.res.fun:
        return verdict
    further = judged(on)
    if verdict.maximum == "no finite maximum":
        # Along a ridge a search can stop so. Where a coefficient does run
        # off, Newton's method follows it until nothing is left to gain, as at
        # a peak; but the data do not determine it there, and the law close by
        # has no peak either
        there = filled_derivatives(fun, further.res.x, floor)
        close = None if _determined(there, coefs, floor) else law()
        if close is not None and not close.peak:
            return verdict
    if verdict.maximum in PASSED_CHECKS and (
        further.maximum not in PASSED_CHECKS
    ):
        return verdict
    return further


def _from_inside(
    fun: Callable,
    searched: Callable,
    transform: Callable,
    starts: "list[tuple[npt.NDArray, npt.NDArray]]",
) -> "tuple[SearchVerdict, npt.NDArray]":
    """The answer of a family that contains others, from their fits
    (:func:`~._far_start.inside_starts`), and its start: searched from the
    likeliest, and from any that the answer so far is below, so that it is no
    worse than one of them."""
    best: "tuple[SearchVerdict, npt.NDArray] | None" = None
    for pair in starts:
        there = float(fun(np.asarray(transform(pair[1]), dtype=float)))
        for point in pair:
            if best is not None and not (
                there < float(best[0].res.fun) - _NO_WORSE
            ):
                break
            start = np.asarray(transform(point), dtype=float)
            verdict = searched(start)
            if best is None or verdict.res.fun < best[0].res.fun:
                best = verdict, start
    assert best is not None
    return best


def _searched_again(
    fun: Callable,
    searched: Callable,
    transform: Callable,
    far: FarStart,
    verdict: SearchVerdict,
    start: npt.NDArray,
    name: str,
) -> "tuple[SearchVerdict, npt.NDArray, float | None]":
    """``(verdict, start, better)`` of a fit whose covariates are far from
    0, searched from ``far`` too: the answer from there and its start, where
    it is higher, else those given. One that does not pass the checks is taken
    where it is not much higher than the law that ``far`` was made from
    (``_BETTER``). ``better`` is by how much the likelihood is higher where
    neither search got: at ``far`` itself, or, where that is out of floating
    point's reach, as near to it as the family can be followed. Where the law
    has no maximum (nobody at one level has failed, say) and the family comes
    higher on its way there, the answer has none either, wherever the search
    ended. The likelihood of the law itself (``name``) says that only of a
    family that is like it. Of another, which may never come near it, a higher
    one leaves the answer "unverified"."""
    if not far.peak and verdict.no_maximum:
        return _with_the_law(verdict, far), start, None
    least = far.neg_ll - _BETTER
    there, off = (far.deep, far.off) if far.deep > least else (np.inf, 0.0)
    for params in (far.params, far.tip):
        if params is None:
            continue
        second = np.asarray(transform(params), dtype=float)
        value = float(fun(second))
        if not np.isfinite(value):
            continue
        if params is far.params and value > least:
            there, off = value, 0.0
        other = searched(second)
        near = other.maximum in PASSED_CHECKS or float(other.res.fun) > least
        if near and other.res.fun < verdict.res.fun:
            verdict, start = other, second
        break
    answer = float(verdict.res.fun)
    if not far.peak:
        # (``off``: the family can be that much lower than was read)
        reached = min(there + off, far.neg_ll if far.like else np.inf)
        if answer - reached > _MISSED:
            verdict = verdict._replace(
                maximum="no finite maximum",
                runaway=list(far.runs),
                baseline=(),
            )
        elif answer - far.neg_ll > _MISSED:
            verdict = verdict._replace(
                maximum="unverified",
                runaway=[],
                baseline=(),
                reason=_MAY_RUN_OFF.format(name),
            )
        return _with_the_law(verdict, far), start, None
    better = answer - there
    return verdict, start, better if better > max(_MISSED, off) else None


def _with_the_law(
    verdict: SearchVerdict, far: "FarStart | None"
) -> SearchVerdict:
    """``verdict``, where the law that the family comes to be far out
    (``far``) has no maximum and is as likely as an answer that did not
    arrive: then that has none either, and what runs off is what does in the
    law. Where the search stopped on its way there, and so what it could say
    of it, depends on the processor."""
    if far is None or far.peak or not far.like or verdict.runaway:
        return verdict
    if verdict.maximum not in ("unverified", "no finite maximum"):
        return verdict
    if far.neg_ll > float(verdict.res.fun) + GAIN_TOL:
        return verdict
    return SearchVerdict(
        verdict.res, "no finite maximum", verdict.derivatives, list(far.runs)
    )


def _law_runs_off(far: "FarStart | None") -> bool:
    return far is not None and not far.peak


def _determined(
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    coefs: "list[tuple[int, int]]",
    floor: "float | npt.ArrayLike",
) -> bool:
    """Whether the data determine every coefficient (``coefs``) at a point with
    these ``derivatives``: a standard error of at most 5 units of ``floor``,
    one over the covariate's range (:func:`coefficient_floor`)."""
    if derivatives is None:
        return False
    H = derivatives[0]
    units = np.broadcast_to(np.asarray(floor, dtype=float), len(H))
    try:
        spread = np.diag(np.linalg.inv(H * np.outer(units, units)))
    except np.linalg.LinAlgError:
        return False
    each = spread[[pos for pos, _ in coefs]]
    return bool(np.all((each > 0.0) & (each < 25.0)))


def _said_of_far(
    verdict: SearchVerdict,
    better: "float | None",
    law: "Callable[[], FarStart | None]",
    walked: Callable,
    centred: Callable,
    data: SurpyvalData,
    name: str,
) -> SearchVerdict:
    """``verdict`` on a fit whose covariates are far from 0, with what to do:
    one that is not the best there is, by ``better``
    (:func:`_searched_again`), or that settled nowhere, is "unverified",
    unless the baseline's profile (``walked``) shows that it runs off, and a
    law like it (``law``) does not say that the coefficients do not.
    ``centred`` fits the same model with its baseline at the covariate means,
    which is named only where it is better, and otherwise ``name``, that of the
    regression that the model comes to be."""
    if better is None and verdict.maximum in PASSED_CHECKS:
        return verdict
    if maximum_warnings_quiet() or estimates_only_active():
        # (a refit: no one reads why)
        if better is None:
            return verdict
        return verdict._replace(maximum="unverified", runaway=[], baseline=())
    if better is None:
        found = walked()
        unsure = verdict.reason == _MAY_RUN_OFF.format(name)
        if found.maximum in PASSED_CHECKS and not unsure:
            return found
        if found.no_maximum:
            far = law() if found.runaway else None
            if far is None or not (far.peak and far.like):
                return found
        verdict = found._replace(maximum="unverified", runaway=[], baseline=())
        if unsure:
            return verdict._replace(reason=_MAY_RUN_OFF.format(name))
    scale = as_weighted(1.0, data.n, data.w)
    gain = np.nan
    with ignoring_warnings():
        try:
            other = centred(
                data.x, data.Z, c=data.c, n=data.n, t=data.t, w=data.w
            )
            if other.maximum in (*PASSED_CHECKS, "local maximum"):
                gain = float(verdict.res.fun) * scale - other.neg_ll()
        except ValueError:
            pass
    if better is not None:
        reason = _TOO_FAR.format(better * scale) + (
            _CENTRE if gain > 0.0 else _THE_LAW.format(name)
        )
    elif gain > 0.0:
        reason = _FAR_OFF.format(gain)
    else:
        return verdict
    return verdict._replace(
        maximum="unverified", runaway=[], baseline=(), reason=reason
    )


def _from_the_best(
    searched: Callable,
    transform: Callable,
    params: "npt.ArrayLike | None",
    verdict: SearchVerdict,
    start: npt.NDArray,
    closes: "Callable[[npt.NDArray], bool]",
) -> "tuple[SearchVerdict, npt.NDArray, tuple[float, npt.NDArray] | None]":
    """:func:`_from_another`, from the best that a look over every baseline
    met; and, where the likelihood is higher with a baseline that ``closes``
    on one age, by how much and where. An ordinary peak is not left for one
    that does, or for one that ran off: the first is there only as a covariate
    is far from 0."""
    if params is None:
        return verdict, start, None
    second = np.asarray(transform(np.asarray(params)), dtype=float)
    other = searched(second)
    gain = float(verdict.res.fun - other.res.fun)
    settled = verdict.maximum in PASSED_CHECKS
    if other.maximum in PASSED_CHECKS:
        if not gain > GAIN_TOL:
            return verdict, start, None
        if not closes(np.asarray(other.res.x, dtype=float)):
            return other, second, None
        beside = (gain, np.asarray(other.res.x, dtype=float))
        return verdict, start, beside if settled and gain > HIGHER else None
    if settled:
        return verdict, start, None
    verdict, start = _from_another(
        lambda _: other, transform, params, verdict, start
    )
    return verdict, start, None


def _no_more_than_local(
    model: ParametricRegressionModel,
    beside: "tuple[float, npt.NDArray] | None",
    natural: "Callable[[npt.NDArray], Any]",
    data: SurpyvalData,
) -> None:
    """Call the fitted ``model`` a local maximum where its likelihood has no
    upper limit, or is higher with a baseline that closes on one age
    (``beside``, of :func:`_from_the_best`). Of that it warns, and keeps those
    parameters for ``maximum_check``."""
    # (a search that settled nowhere stays "unverified": it found no peak)
    if model.maximum in PASSED_CHECKS and (
        not estimates_only_active() and rises_without_limit(model)
    ):
        model.maximum, model._no_highest_point = "local maximum", True
    if beside is None or (
        model.maximum not in (*PASSED_CHECKS, "local maximum")
    ):
        return
    gain, at = beside
    model.maximum = "local maximum"
    model._higher_point = np.asarray(natural(at), dtype=float)
    warn_local_maximum(
        "the log-likelihood is {:.3g} higher with a baseline that closes on "
        "one age (its failures all but at once), which is there only as a "
        "covariate is far from 0: the baseline is the life at Z = 0".format(
            as_weighted(gain, data.n, data.w)
        ),
        "The estimates reported are those of the ordinary peak",
        "use fit(..., center=True), which has the baseline at the covariate "
        "means; maximum_check() gives the higher point",
    )


def _between_the_limits(
    fitter: Any,
    data: SurpyvalData,
    verdict: SearchVerdict,
    bounds: Any,
    pmap: "dict[str, int]",
    maps: "tuple[Callable, Callable, Callable]",
    searched_for: "list[int]",
    searched: Callable,
) -> "tuple[SearchVerdict, list[str], npt.NDArray | None, float | None]":
    """The search's ``verdict`` between limits that the user gave to the
    coefficients, taken to the best of the values allowed (:func:`best_within`)
    where it is in doubt or near one; what it says of a fit that ends on some,
    ``["b >= 0"]``, and its parameters and ``neg_ll`` then. ``maps`` go to the
    search's scale, and back from that of the parameters ``searched_for`` and
    of all."""
    transform, natural, inv_trans = maps
    k = fitter.k_dist
    found = np.asarray(natural(verdict.res.x), dtype=float)
    settled = verdict.maximum in PASSED_CHECKS and not near_a_limit(
        found, bounds, k, data.Z
    )
    tail: dict[int, bool] = {}
    within = best_within(
        functools.partial(fitter.neg_ll, data),
        found,
        bounds,
        k,
        (transform, inv_trans),
        tuple(set(range(k + len(pmap))) - set(searched_for)),
        data.Z,
        tail,
    )
    if settled and (within is not None or not tail):
        return verdict, [], None, None
    if settled:
        # Level from there to the limit, which is far off: the search takes
        # that for a peak (#2380). (Unless the data are known to have one)
        known = getattr(data, "_answer", None)
        rising = [j for j, rises in tail.items() if rises]
        if known is not None and known.exists:
            rising = []
        verdict = verdict._replace(
            maximum="no finite maximum" if rising else "unverified",
            runaway=rising,
            baseline=(),
            gap=None,
        )
        return verdict, [], None, None
    level = 1e-9 * max(1.0, abs(float(verdict.res.fun)))
    if within is None or within.neg_ll > verdict.res.fun + level:
        return verdict, [], None, None
    if within.on:
        names = {k + number: name for name, number in pmap.items()}
        said = [
            f"{names[i]} {'<=' if side > 0 else '>='} {within.params[i]:.6g}"
            for i, side in sorted(within.on.items())
        ]
        verdict = verdict._replace(
            maximum=reached(True), runaway=[], baseline=(), gap=None
        )
        return verdict, said, within.params, within.neg_ll
    if verdict.maximum not in PASSED_CHECKS:
        # A peak inside the limits, that the search did not come to
        start = np.asarray(transform(within.params), dtype=float)
        other = searched(start[searched_for])
        if other.maximum == "unverified" and (
            abs(other.res.fun - within.neg_ll) <= level
        ):
            # (it is there, and the steps in the coefficients themselves found
            # nothing left to gain and a curve down every way; by the log of
            # the distance from a limit a slope of rounding can look steep)
            other = other._replace(maximum=reached(True))
        if other.maximum in PASSED_CHECKS and (
            other.res.fun <= verdict.res.fun + level
        ):
            verdict = other
    return verdict, [], None, None


def say_and_keep_peaks(
    model: ParametricRegressionModel,
    peaks: "Peaks | None",
    params: npt.NDArray,
    verdict: SearchVerdict,
    data: SurpyvalData,
) -> None:
    """Of a model whose covariates are not centred: say that one of its
    ``peaks`` is higher than the fit (one that the search from it did not
    arrive at), and keep the others with the model."""
    fun = float(verdict.res.fun)
    higher = higher_place(peaks, fun, HIGHER)
    if verdict.maximum in PASSED_CHECKS and higher is not None:
        gain = fun + higher.log_likelihood
        say_local(model, higher.params, gain, data, None)
    keep_other_peaks(
        model, peaks, params, fun, np.asarray, as_weighted(1.0, data.n, data.w)
    )


def peaks_at(
    kind: str,
    fitter: Any,
    data: SurpyvalData,
    fixed: dict,
    pmap: dict,
    verdict: SearchVerdict,
    params: npt.NDArray,
) -> "Peaks | None":
    """Every peak, where they can be found (``_every_peak.peaks_of``), with
    the fit of ``verdict`` at ``params``; ``None`` for a likelihood that the
    data give no best value."""
    if verdict.gap is not None:
        return None
    arrived = verdict.maximum in PASSED_CHECKS
    return peaks_of(
        kind, fitter, data, np.asarray(params, float), fixed, pmap, arrived
    )


def to_the_highest(
    verdict: SearchVerdict,
    peaks: "Peaks | None",
    start: Callable[[npt.NDArray], npt.NDArray],
    arrived_from: "Callable[[npt.NDArray], SearchVerdict | None]",
) -> "tuple[npt.NDArray | None, SearchVerdict]":
    """The answer of a search from the highest of the ``peaks`` that one
    arrives at, with the start of that search (``start`` of the peak's
    parameters). ``arrived_from(start)`` is the answer, ``None`` where it
    cannot be reported. ``None`` and ``verdict`` where no other is higher."""
    for top in to_go_on_to(
        peaks,
        float(verdict.res.fun),
        verdict.maximum in PASSED_CHECKS,
        GAIN_TOL,
    ):
        there = start(np.asarray(top.params))
        higher = arrived_from(there)
        if (
            higher is not None
            and higher.maximum in PASSED_CHECKS
            and goes_on(peaks, higher.res.fun, verdict.res.fun)
        ):
            return there, higher
    return None, verdict


class _Seen(NamedTuple):
    """What a fit of a log-linear family looks for higher peaks with."""

    fitter: Any
    kind: str
    data: SurpyvalData
    fixed: dict
    pmap: dict
    coefs: "list[tuple[int, int]]"
    logs: "tuple[int, ...]"
    centring: "Centring | None"
    transform: Callable[[npt.ArrayLike], npt.ArrayLike]
    natural: Callable[[npt.NDArray], Any]
    searched: Callable[[npt.NDArray], SearchVerdict]
    #: The judgement of what a search came to, and where it began
    arrived_at: Callable[[Any, npt.NDArray], SearchVerdict]
    #: The objective of the search
    fun: Callable[[npt.NDArray], Any]
    #: One more start (all the parameters), or ``None``
    beside: "Callable[[], npt.NDArray | None]"

    def highest(
        self,
        verdict: SearchVerdict,
        init_t: npt.NDArray,
        proven: Callable[[SearchVerdict], SearchVerdict],
    ) -> "tuple[SearchVerdict, npt.NDArray, Peaks | None]":
        """The fit at the highest peak that is known, where its search began,
        and the peaks. They are those of a fit with no limits on its
        coefficients."""
        peaks = peaks_at(
            self.kind,
            self.fitter,
            self.data,
            self.fixed,
            self.pmap,
            verdict,
            self.natural(verdict.res.x),
        )
        there, higher = to_the_highest(
            verdict, peaks, self.start, self.arrived_from
        )
        if there is not None:
            verdict, init_t = proven(higher), there
        if peaks is None:
            verdict, peaks = self.again(verdict)
        verdict = _said_of_peaks(
            verdict, peaks, self.fitter, self.data, self.fixed
        )
        return verdict, init_t, peaks

    def rare_groups(
        self, verdict: SearchVerdict, peaks: "Peaks | None"
    ) -> "Callable[[], RareGroups | None] | None":
        """What gives the limits near ``verdict`` as failures become rare at
        some covariates; ``None`` where the ``peaks`` are those of a curve
        that has its ends too."""
        if knows_the_ends(peaks):
            return None
        there = np.asarray(self.natural(verdict.res.x), dtype=float)
        return lambda: as_failures_become_rare(
            self.kind, self.fitter.dist, self.data, there
        )

    def start(self, params: npt.NDArray) -> npt.NDArray:
        """The point of the search at the fit's ``params``."""
        free = free_parameters(self.fitter, self.fixed, self.pmap)
        return np.asarray(self.transform(params), dtype=float)[free]

    def arrived_from(self, there: npt.NDArray) -> "SearchVerdict | None":
        """The answer of a search from ``there``, where it passes the checks
        and can be reported."""
        return self.reportable(self.searched(there))

    def reportable(self, higher: SearchVerdict) -> "SearchVerdict | None":
        """``higher`` where it passes the checks and can be reported."""
        if higher.maximum not in PASSED_CHECKS or not _can_be_moved(
            self.centring, self.fitter, self.natural(higher.res.x), higher
        ):
            return None
        return higher

    def elsewhere(self) -> "SearchVerdict | None":
        """The answer of a search from ``beside``."""
        start = self.beside()
        if start is None:
            return None
        with np.errstate(all="ignore"):
            return self.searched(
                np.asarray(self.transform(start), dtype=float)
            )

    def look(
        self, verdict: SearchVerdict
    ) -> "tuple[npt.NDArray, float] | None":
        """A point higher than the peak of ``verdict``
        (:func:`_look_for_higher`)."""
        return _look_for_higher(
            self.fitter,
            self.data,
            verdict,
            self.coefs,
            self.logs,
            self.natural,
            self.elsewhere,
        )

    def again(
        self, verdict: SearchVerdict
    ) -> "tuple[SearchVerdict, Peaks | None]":
        """The higher peak that a second look finds on truncated data shown
        to have a best answer, with the two peaks; ``verdict`` itself and
        ``None`` where the data are not such, or it finds none."""
        given = self.data if self.centring is None else self.centring.raw
        if (
            verdict.gap is not None
            or verdict.maximum not in PASSED_CHECKS
            or not is_truncated(self.data, self.fitter.dist.support)
            or not (
                verdict.exists
                or shown_to_exist(
                    self.kind,
                    self.fitter,
                    given,
                    self.natural(verdict.res.x),
                    self.fixed,
                )
            )
        ):
            return verdict, None
        # The data have a best answer: a higher peak is nearer to it
        other = self.look(verdict)
        higher = None if other is None else self.arrived_from(other[0])
        if higher is None or not goes_on(
            None, higher.res.fun, verdict.res.fun
        ):
            return verdict, None
        return higher._replace(exists=True), self.peaks_of(higher, verdict)

    def peaks_of(self, *verdicts: SearchVerdict) -> Peaks:
        """The places of these ``verdicts``, the highest first. (They are of
        no curve, and tell nothing of the ends.)"""
        peaks = Peaks(
            Top(
                np.asarray(self.natural(one.res.x), float),
                -float(one.res.fun),
            )
            for one in verdicts
        )
        peaks.ends = False
        return peaks

    def held(
        self,
        verdict: SearchVerdict,
        init_t: npt.NDArray,
        peaks: "Peaks | None",
        proven: Callable[[SearchVerdict], SearchVerdict],
        bounds: "Sequence[tuple[Any, Any]]",
        unlimited: bool,
    ) -> "tuple[SearchVerdict, npt.NDArray, Peaks | None]":
        """``verdict`` held to the limits of the likelihood
        (:func:`held_to_a_limit`), or the better answer of a fit that they
        show to be none (:meth:`back_from_a_limit`; not where the
        coefficients are not ``unlimited``), with where its search began and
        the two peaks if one is left for the other."""

        def whole(one: SearchVerdict) -> SearchVerdict:
            return held_to_a_limit(
                one,
                self.data,
                self.fitter,
                self.fixed,
                bounds[self.fitter.k_dist :],
                self.rare_groups(one, peaks),
            )

        verdict = whole(verdict)
        if not unlimited:
            return verdict, init_t, None
        moved, left = self.back_from_a_limit(
            verdict, peaks, lambda higher: whole(proven(higher))
        )
        if moved is not verdict:
            init_t = np.asarray(moved.res.x, dtype=float)
        return moved, init_t, left

    def back_from_a_limit(
        self,
        verdict: SearchVerdict,
        peaks: "Peaks | None",
        whole: Callable[[SearchVerdict], SearchVerdict],
    ) -> "tuple[SearchVerdict, Peaks | None]":
        """:func:`_back_from_a_limit` of a fit with nothing held and no limits
        on its coefficients, and the two peaks where one is left for a higher
        one. ``whole`` is all that is asked of an answer that passed the
        checks, the limits included. Not where the ``peaks`` are those of a
        curve that has its ends too."""
        if self.fixed or knows_the_ends(peaks):
            return verdict, None

        def asked(ask: Callable, one: SearchVerdict) -> Any:
            at = np.asarray(self.natural(one.res.x), dtype=float)
            return ask(self.kind, self.fitter.dist, self.data, at)

        def judged(params: npt.NDArray) -> "SearchVerdict | None":
            start = self.start(params)
            value = float(self.fun(start))
            if not value < verdict.res.fun:
                return None
            found = OptimizeResult(x=start, fun=value, success=True)
            higher = self.reportable(self.arrived_at(found, start))
            return None if higher is None else whole(higher)

        moved = _back_from_a_limit(
            verdict,
            lambda: asked(better_answer, verdict),
            judged,
            lambda one: asked(log_likelihood_with_care, one),
        )
        if moved is verdict or verdict.no_maximum:
            return moved, None
        # (a peak of its own, if not the highest)
        return moved, self.peaks_of(moved, verdict)


def _said_of_peaks(
    verdict: SearchVerdict,
    peaks: "Peaks | None",
    fitter: Any,
    data: SurpyvalData,
    fixed: dict,
) -> SearchVerdict:
    """``verdict`` with what the ``peaks`` tell of a fit that none of them
    is: laws of every spread fit as well, or failures became rare. Where they
    do not tell of the ends (``None``, or those along coefficients), that only
    the search says that a fit to truncated data ran off."""
    if peaks is None or not peaks.ends:
        answer = getattr(data, "_answer", None)
        if (
            verdict.no_maximum
            and verdict.reason is None
            and (verdict.runaway or verdict.baseline)
            and (answer is None or answer.to_beat is None)
            and is_truncated(data, fitter.dist.support)
        ):
            return verdict._replace(reason=_STILL_ROSE)
        return verdict
    if verdict.exists:
        return verdict
    free = tuple(name for _, name in free_baseline(fitter, fixed))
    if peaks.level:
        return verdict._replace(maximum="no finite maximum", baseline=free)
    if only_near(peaks, float(verdict.res.fun)):
        place, columns = peaks.runs_off
        return verdict._replace(
            maximum="no finite maximum",
            runaway=columns,
            baseline=free[:1] if place else (),
            reason=_RARE,
        )
    return verdict


def _say_on_bounds(on_bounds: "list[str]", fitter: Any) -> None:
    """The warning of a fit that ended on limits of its own, if it did."""
    if on_bounds:
        warn_on_its_bounds(
            on_bounds,
            "The proportional hazards fit",
            f"{getattr(fitter, 'phi_name', 'covariate')} link",
            "link",
        )


def _search_units(
    fitter: Any, data: Any, coefs: list, free: list, log_linear: bool
) -> npt.NDArray:
    """The floor of each of the ``free`` parameters' units in the search."""
    # Each coefficient searched and judged in its own covariate's units
    # (#577); a custom ``phi``'s parameters need not be one per column.
    floor = (
        coefficient_floor(len(free), coefs, data.Z)
        if log_linear
        else np.ones(len(free))
    )
    # And a Gompertz's shape in the ages' (#2373), but for right-truncated
    # data, whose likelihood can have two peaks (#2385): there the unit can
    # decide which of them the search comes to.
    if not np.any(np.isfinite(np.asarray(data.t, dtype=float)[:, 1])):
        floor = in_age_units(floor, fitter.dist, free, data.x)
    return floor


def _without_a_search(
    kind: str,
    fitter: Any,
    data: SurpyvalData,
    fixed: dict,
    maps: "tuple[Callable, Callable, Callable]",
    free: "list[int]",
) -> "SearchVerdict | None":
    """The answer of a fit whose likelihood is solved by Newton's steps
    (``_direct_weibull``, ``_direct_logistic``), proven to be the maximum;
    ``None`` for any other fit, and where the likelihood there is not what
    the solution says: some function of the family was replaced. ``maps`` are
    the ``transform``, ``inv_trans`` and ``const`` of the search, and ``free``
    the positions of the parameters searched: a coefficient that is not is of
    a covariate that the others say already, and 0."""
    if not set(fixed) <= set(getattr(fixed, "aliased", ())):
        return None
    transform, inv_trans, const = maps
    k = fitter.k_dist
    kept = [i - k for i in free if i >= k]
    found = _direct_weibull.solve(kind, fitter.dist, data, kept)
    if found is None:
        found = _direct_logistic.solve(kind, fitter.dist, data, kept)
    if found is None:
        return None
    with np.errstate(all="ignore"):
        x = np.asarray(transform(found.params), dtype=float)[free]
        if not np.all(np.isfinite(x)):
            return None
        value = float(make_objective(fitter, data, inv_trans, const)(x))
    size = max(abs(value), float(np.sum(data.n)), 1.0)
    if not (np.isfinite(value) and abs(value - found.neg_ll) <= 1e-8 * size):
        return None
    res = OptimizeResult(
        x=x,
        fun=value,
        success=True,
        status=0,
        message="Newton's steps ended at the one peak of the likelihood.",
        nit=found.evaluations - 1,
        nfev=found.evaluations,
        optimizer=DIRECT,
        solved=(found.information, found.covariance),
    )
    return SearchVerdict(res, "verified", None, [], (), found.gap)


def fit_log_linear(
    fitter: Any,
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: "npt.ArrayLike | None",
    n: "npt.ArrayLike | None",
    t: "npt.ArrayLike | None",
    init: "npt.ArrayLike | None",
    fixed: "dict[str, float] | None",
    center: bool,
    *,
    kind: str,
    optimiser: Callable,
    reg_model: Callable[[dict], Any],
    phi_bounds: "Callable[[npt.NDArray], tuple] | tuple" = (
        LogLinearPhi.phi_bounds
    ),
    phi_param_map: "Callable[[npt.NDArray], dict] | dict" = (
        LogLinearPhi.make_param_map
    ),
    phi_init: "Callable[[npt.NDArray], npt.NDArray] | None" = None,
    log_linear: bool = True,
    w: "npt.ArrayLike | float | None" = None,
    moved: "list | None" = None,
) -> ParametricRegressionModel:
    """The whole ``fit`` of the PH, AFT and PO families (#238, #302).

    Prepares the data and the search (:func:`prepare_regression_fit`),
    maximises the likelihood with ``optimiser`` (:func:`optimise_ph` or
    :func:`optimise_nm_tnc`, called with ``quiet=True``), builds the model
    of ``kind`` (:func:`assemble_regression_model`) with the covariate
    link ``reg_model(pmap)``, then warns of anything wrong with the search
    and keeps the exact information (#392). ``log_linear=False`` (a custom
    PH ``phi``) fits without the move of the baseline to ``Z = 0``, which
    only the log-linear link has (#463; :class:`Centring`). Each family
    keeps its own ``fit`` signature and docstring and calls this. With a list
    ``moved`` a second search is made where one is known to help
    (:func:`_from_a_level_hazard`), and the list has an entry where its answer
    was taken.
    """
    data, prep = prepare_regression_fit(
        fitter,
        x,
        Z,
        c,
        n,
        t,
        init,
        fixed,
        phi_bounds,
        phi_param_map,
        phi_init,
        kind=kind if log_linear else None,
        center=center,
        w=w,
        solved=log_linear,
    )
    (
        init_t,
        bounds,
        pmap,
        transform,
        inv_trans,
        const,
        fixed,
        centring,
    ) = prep

    coefs = free_coefficients(fitter, fixed, pmap)
    searched_for = free_parameters(fitter, fixed, pmap)
    floor = _search_units(fitter, data, coefs, searched_for, log_linear)
    with np.errstate(all="ignore"):

        fun = make_objective(fitter, data, inv_trans, const)

        # (a covariate far from 0 makes the likelihood a ridge)
        ridge = (
            log_linear
            and centring is None
            and not fixed
            and is_far(kind, np.asarray(data.Z, dtype=float))
        )

        def searched(start: npt.NDArray) -> SearchVerdict:
            return arrived_at(
                optimiser(fun, start, quiet=True, floor=floor), start
            )

        def arrived_at(res: Any, start: npt.NDArray) -> SearchVerdict:
            # What the search reached (#392), its answer polished where it
            # was not a verified maximum; said once the model is built.
            verdict = judged(res, start)
            if not ridge:
                return verdict
            return _along_the_ridge(
                fun,
                verdict,
                _by_newton(fun, res.x, floor),
                lambda on: judged(on, start),
                law,
                coefs,
                floor,
            )

        ran_off: dict = {}

        def judged(
            res: Any, start: npt.NDArray, walk: bool = not ridge
        ) -> SearchVerdict:
            return judge_search(
                fun,
                res,
                coefs,
                start,
                float(np.sum(data.n)),
                floor=floor,
                one_sided=one_sided_positions(
                    bounds, free_parameters(fitter, fixed, pmap)
                ),
                baseline=free_baseline(fitter, fixed),
                # (it takes seconds so far from the data: once, at the end)
                walk=walk,
                known=ran_off,
            )

        began = np.asarray(inv_trans(const(init_t)), dtype=float)

        @functools.cache
        def law() -> "FarStart | None":
            return far_start(kind, fitter.dist, data, began[: fitter.k_dist])

        inside = getattr(data, "_inside", None)
        direct = getattr(data, "_direct", None)
        verdict, init_t = (
            (direct or searched(init_t), init_t)
            if direct is not None or inside is None
            else _from_inside(fun, searched, transform, inside)
        )
        verdict, init_t = _searched_twice(
            fitter,
            data,
            searched,
            (transform, lambda u: inv_trans(const(u))),
            free_parameters(fitter, fixed, pmap),
            fixed,
            (began, verdict, init_t),
        )
        better = beside = None
        odds = kind == PROPORTIONAL_ODDS
        below = log_linear and not fixed and can_begin_below(fitter.dist, data)

        def among_the_data() -> "npt.NDArray | None":
            near = without_windows(fitter.dist, data) if below else None
            if near is None:
                return None
            return np.append(near, np.zeros(len(init_t) - near.size))

        if below and verdict.maximum not in PASSED_CHECKS:
            # (whatever start was given: the fit is then no worse)
            verdict, init_t = _from_another(
                searched, transform, among_the_data(), verdict, init_t
            )
            settled = verdict.maximum in PASSED_CHECKS
            if odds and centring is None and not settled:
                far = law()
                verdict, init_t = _from_another(
                    searched,
                    transform,
                    None if far is None else far.params,
                    verdict,
                    init_t,
                )
        if (
            log_linear
            and moved is not None
            and direct is None
            and verdict.maximum not in PASSED_CHECKS
        ):
            verdict, init_t = _from_a_level_hazard(
                fitter,
                kind,
                data,
                fixed,
                phi_bounds,
                (transform, lambda u: inv_trans(const(u))),
                searched_for,
                (
                    lambda u: optimise_ph(fun, u, quiet=True, floor=floor),
                    judged,
                ),
                verdict,
                init_t,
                moved,
            )
        if direct is None and ridge and init is None and inside is None:
            far = law()
            if far is not None:
                verdict, init_t, better = _searched_again(
                    fun,
                    searched,
                    transform,
                    far,
                    verdict,
                    init_t,
                    law_of(kind, fitter.dist)[1],
                )
            before = float(verdict.res.fun)
            if nothing_bounded(phi_bounds, data.Z):
                verdict, init_t, beside = _from_the_best(
                    searched,
                    transform,
                    best_start(kind, fitter.dist, data),
                    verdict,
                    init_t,
                    lambda u: closes_on_one_age(
                        fitter.dist, inv_trans(const(u)), data.x
                    ),
                )
            if better is not None:
                # (what is left of it)
                better -= before - float(verdict.res.fun)
                better = better if better > _MISSED else None
        # What the check before the search knows of the data, then the
        # proof, which can still take the answer to a maximum
        verdict = with_the_answer(fun, verdict, data, fitter, fixed)
        # A coefficient at a limit that the user gave has not run off (#2352)
        unlimited = nothing_bounded(phi_bounds, data.Z)
        on_bounds: list[str] = []
        params = neg_ll = None
        if not unlimited:
            verdict, on_bounds, params, neg_ll = _between_the_limits(
                fitter,
                data,
                verdict,
                bounds,
                pmap,
                (transform, lambda u: inv_trans(const(u)), inv_trans),
                free_parameters(fitter, fixed, pmap),
                searched,
            )
        # (its steps know of no limits on the coefficients: with some, only
        # from a peak inside them, which is then the only one)
        inside_them = verdict.maximum in PASSED_CHECKS and not on_bounds

        read = telling(data, fitter)

        def proven(verdict: SearchVerdict) -> SearchVerdict:
            return prove_verdict(
                fun,
                verdict,
                fitter,
                lambda params, held: _log_linear_coordinates(
                    kind, fitter, read, params, held
                ),
                data,
                (transform, lambda u: inv_trans(const(u))),
                free_parameters(fitter, fixed, pmap),
                quiet=lost_quietly(kind, fitter.dist),
                lives_of=_gamma_lives(kind, fitter, data),
            )

        def answered(higher: SearchVerdict) -> SearchVerdict:
            return proven(with_the_answer(fun, higher, data, fitter, fixed))

        seen = _Seen(
            fitter,
            kind,
            data,
            fixed,
            pmap,
            coefs,
            tuple(
                one_sided_positions(
                    bounds, free_parameters(fitter, fixed, pmap)
                )
            ),
            centring,
            transform,
            lambda u: inv_trans(const(u)),
            searched,
            arrived_at,
            fun,
            # (only of proportional odds has such a fit been seen to end at a
            # peak below its data)
            among_the_data if odds else lambda: None,
        )
        peaks = left = None
        if log_linear and direct is None and (unlimited or inside_them):
            verdict = proven(verdict)
            if unlimited:
                verdict, init_t, peaks = seen.highest(
                    verdict, init_t, answered
                )
            # (of the answer that is kept)
            verdict, init_t, left = seen.held(
                verdict, init_t, peaks, answered, bounds, unlimited
            )
        if (
            ridge
            and not on_bounds
            and verdict.gap is None
            and not (verdict.no_maximum and _law_runs_off(law()))
        ):
            verdict = _said_of_far(
                verdict,
                better,
                law,
                lambda: judged(verdict.res, init_t, walk=True),
                functools.partial(fitter.fit, center=True),
                data,
                law_of(kind, fitter.dist)[1],
            )
        res = verdict.res

    if params is None:
        params = inv_trans(const(res.x))
    if not nothing_bounded(phi_bounds, data.Z) and verdict.runaway:
        # (a coefficient at its limit goes nowhere: the rest runs off)
        verdict = verdict._replace(
            runaway=run_off_still(
                verdict, params, bounds, fitter.k_dist, data.Z
            )
        )

    def assembled(verdict: SearchVerdict) -> ParametricRegressionModel:
        return assemble_regression_model(
            fitter,
            kind,
            reg_model(pmap),
            data,
            res,
            params,
            bounds,
            pmap,
            fixed,
            neg_ll=neg_ll,
            centring=centring,
            runaway=verdict.runaway,
            baseline=verdict.baseline,
            verified=verdict.maximum != "unverified",
        )

    model, verdict = _with_what_is_known(assembled, verdict)
    # The baseline's run-offs as the model has it, at Z = 0 (#760)
    verdict = baseline_at_origin(
        verdict,
        fitter,
        centring,
        params,
        init_t,
        coefs,
        fixed,
        pmap,
        (transform, inv_trans, const),
        floor,
        one_sided_positions(bounds, free_parameters(fitter, fixed, pmap)),
    )
    # After the model is built (which may refuse the data), one
    # warning for what the search found (#392).
    forget_no_maximum()
    _say_on_bounds(on_bounds, fitter)
    model.maximum = verdict.maximum
    told = _say_higher_peak(
        model,
        data,
        verdict,
        lambda: seen.look(verdict),
        lambda u: inv_trans(const(u)),
        centring,
        peaks,
    )
    if not told:
        say_verdict(
            verdict,
            dist=getattr(fitter.dist, "name", ""),
            values=dict(zip(fitter.param_map, model.params)),
            data=data,
            far=(
                not center
                and not (centring is not None and centring.maps_back)
                and is_far(kind, np.asarray(data.Z, dtype=float))
            ),
            separated=lambda: covariates_separate(
                data, [i for _, i in coefs], fitter.dist.support
            ),
        )
    model._no_maximum_said = no_maximum_said()
    model.maximum_gap = as_weighted(verdict.gap, data.n, data.w)

    keep_other_peaks(
        model,
        peaks if left is None else left,
        np.asarray(params, dtype=float),
        float(verdict.res.fun),
        (
            centring.to_origin
            if centring is not None and centring.maps_back
            else np.asarray
        ),
        as_weighted(1.0, data.n, data.w),
    )
    _no_more_than_local(model, beside, lambda u: inv_trans(const(u)), data)
    # What ran off, at its limit, for a bootstrap's refits (#1684)
    origin = origin_entry(kind, fitter.dist)
    model._runaway = verdict_limits(
        verdict,
        model.params,
        fitter.param_map,
        moved=lambda named: set(origin[0]) if origin else set(),
    )
    model._ran_off = names_of(model._runaway, model.parameter_names)
    # The exact information for the model's covariance (#392).
    keep_information(
        model,
        verdict.no_maximum,
        verdict.derivatives,
        inv_trans,
        const,
        res.x,
        centring,
        bool(on_bounds),
        getattr(res, "solved", None),
    )
    return model
