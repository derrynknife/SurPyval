"""Imperfect-repair models with covariates: the generalized renewal
(Kijima I and II), ARA, ARI and G1 models with each item's intensity
multiplied by ``exp(beta'Z)``.

In the virtual-age models an item's conditional intensity is the plain
model's at its virtual age, ``h(v + x)`` for a gap ``x`` from the virtual age
``v``, times ``exp(beta'Z)``. Covariates do not change the virtual age: a
repair takes the same share off the age whatever they are. So a gap
contributes ``log h(v + x) + beta'Z - exp(beta'Z) (H(v + x) - H(v))``
(without the first two terms where it is censored), which is the plain
model's term (``VirtualAgeLikelihood``) with two more, and everything that
needs only the virtual ages is the plain fitters' own: the ages, the search,
the simulation.

ARI has no virtual age: a repair takes ``R``, a share of the past
intensities, off the baseline intensity. The factor multiplies the whole
reduced intensity, ``exp(beta'Z) (lambda_0(t) - R)``. Multiplying the
baseline alone is the same model, since ``R`` is a sum of the item's own
past baseline intensities and takes the factor with them (only a covariate
that changed between two failures would tell the two apart).

In G1 the ``j``-th gap is a lifetime of the baseline stretched by ``(1 +
q)**j``. Its hazard is multiplied by ``exp(beta'Z)``: whether the lifetime
is given proportional hazards before or after it is stretched is the same.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import autograd.numpy as anp
import numpy as np
from autograd import elementwise_grad, jacobian
from numpy.typing import ArrayLike

from surpyval import Weibull
from surpyval.recurrent.inference import bic_sample_size, check_alpha_ci
from surpyval.recurrent.parametric._no_best_fit import run_offs_are_kept
from surpyval.recurrent.parametric.cox_lewis import CoxLewis
from surpyval.recurrent.parametric.crow_amsaa import CrowAMSAA
from surpyval.recurrent.parametric.duane import Duane
from surpyval.recurrent.parametric.hpp import HPP
from surpyval.recurrent.regression.nhpp_proportional_intensity import (
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.regression.proportional_intensity import (
    ProportionalIntensityModel,
    alias_covariates,
)
from surpyval.recurrent.renewal._derivatives import (
    intensity_derivatives,
    lifetime_derivatives,
    negated,
)
from surpyval.recurrent.renewal._g1_proof import G1Problem
from surpyval.recurrent.renewal._no_maximum import (
    RunOff,
    refuse_no_repair,
    run_off,
)
from surpyval.recurrent.renewal._repair_proof import (
    EndsOfRepair,
    repair_problem,
)
from surpyval.recurrent.renewal._search import renewal_search
from surpyval.recurrent.renewal.ara import ARA
from surpyval.recurrent.renewal.ari import (
    ARI,
    _active_until,
    _event_layout,
    _plain,
    _Reductions,
)
from surpyval.recurrent.renewal.event_counts import (
    InfiniteCountTestResult,
    NewUnitCount,
)
from surpyval.recurrent.renewal.fit_mixin import RenewalFitMixin
from surpyval.recurrent.renewal.generalized_one_renewal import (
    GeneralizedOneRenewal,
    _outside_open_bounds,
)
from surpyval.recurrent.renewal.generalized_renewal import (
    GeneralizedRenewal,
    VirtualAgeLikelihood,
)
from surpyval.recurrent.renewal.renewal_model import (
    RenewalModel,
    UnitStates,
    event_positions,
)
from surpyval.serialisation import (
    dict_numbers,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.regression._aliasing import (
    collect_aliased,
    dataframe_covariates,
    expand,
    fit_columns,
)
from surpyval.univariate.regression._fit_skeleton import Centring, origin_entry
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.univariate.regression.kinds import PROPORTIONAL_HAZARD
from surpyval.univariate.regression.regression_data import named_covariates
from surpyval.utils.aliases import canonical_name
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import coefficient_floor, coefficient_names
from surpyval.utils.dataframe import RecurrentRegressionDataFrameMixin
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.event_history_data import (
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.linalg import scale_free_hessian
from surpyval.utils.model_data import event_data
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    gap_entry,
    no_maximum_refusal,
    restored_gap,
    restored_maximum,
    warn_no_maximum,
)
from surpyval.utils.pickling import Rebuilt
from surpyval.utils.recurrent_data import accepts_recurrent_surpyval_data
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    measure_from_entry,
    reject_gapped_observation,
    validate_intensity_model,
    validate_lifetime_dist,
    validate_memory,
    validate_nhpp_data,
    validate_renewal_censoring,
    validate_renewal_times,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import takes_unit
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings, warn_no_covariance

#: As ``ORIGIN_MAPS`` for the baseline intensities ARI takes: the indices
#: of the parameters that move, and the parameters of the baseline times
#: ``exp(-s)``.
_INTENSITY_ORIGINS: dict[type, tuple[tuple[int, ...], Callable]] = {
    type(CrowAMSAA): ((0,), lambda p, s: [p[0] * anp.exp(s / p[1]), p[1]]),
    type(Duane): ((1,), lambda p, s: [p[0], p[1] * anp.exp(-s)]),
    type(CoxLewis): ((0,), lambda p, s: [p[0] - s, p[1]]),
    type(HPP): ((0,), lambda p, s: [p[0] * anp.exp(-s)]),
}


def baseline_origin(dist: Any) -> Any:
    """What moves the baseline ``dist``, a lifetime distribution or one
    of ARI's baseline intensities, to that of its hazard (or intensity)
    times ``exp(-s)``: ``(indices moved, map(params, s))``, or ``None``
    for a life that is then not of the same family."""
    return _INTENSITY_ORIGINS.get(type(dist)) or origin_entry(
        PROPORTIONAL_HAZARD, dist
    )


def _uncounted(dist: Any) -> Any:
    """What ``validate_renewal_times`` reads of the life ``dist``, without
    its number of parameters: the plain fits refuse data with fewer distinct
    times between failures than that, some of which have a best fit. These
    models refuse on a proof (``_no_maximum``)."""
    return SimpleNamespace(name=dist.name, support=dist.support)


def renewal_centring(dist: Any, center: np.ndarray) -> Centring | None:
    """The move of ``[restoration, *life, *coefficients]`` between
    covariates measured from ``center`` and from 0, or ``None`` where the
    life ``dist`` is not of the same family at another origin (a
    LogNormal's hazard times a constant is no LogNormal's): the parametric
    PH regressions' (``ORIGIN_MAPS``), past the restoration parameter,
    which the origin does not move."""
    entry = baseline_origin(dist)
    if entry is None:
        return None
    moved, move = entry
    return Centring(
        center,
        1 + len(dist.parameter_names),
        lambda p, s: [p[0], *move(p[1:], s)],
        tuple(1 + k for k in moved),
    )


class ProportionalVirtualAgeLikelihood:
    """The log-likelihood of gaps from their virtual ages with each row's
    intensity multiplied by ``exp(beta'Z)``: ``plain``'s terms, those of
    the same gaps without covariates (a ``VirtualAgeLikelihood``), and
    what the factor adds to them, ``beta'Z`` for a failure and
    ``(exp(beta'Z) - 1) log(S(v + x) / S(v))`` for every row."""

    def __init__(self, plain: VirtualAgeLikelihood, Z: np.ndarray) -> None:
        self.plain = plain
        self.Z = Z
        self.failed = (plain.c == 0).astype(float)
        # Every gap as a survived one, for log(S(v + x) / S(v))
        self.survived = VirtualAgeLikelihood(
            plain.gap, np.ones(plain.c.size), plain.fresh, plain.aged
        )

    def __call__(self, dist: Any, params: Any, age: Any, beta: Any) -> Any:
        lp = anp.dot(self.Z, beta)
        rows = self.plain.rows(dist, params, age) + self.failed * lp
        with np.errstate(all="ignore"):
            survived = self.survived.rows(dist, params, age)
            return anp.sum(rows + anp.expm1(lp) * survived)

    def value_and_grad(
        self,
        terms: Any,
        params: Any,
        age: np.ndarray,
        age_slope: np.ndarray,
        beta: np.ndarray,
    ) -> tuple[float, float, np.ndarray] | None:
        """``VirtualAgeLikelihood.value_and_grad`` with the covariates:
        its last array holds the slopes in ``params``, then those in
        ``beta``."""
        plain = self.plain.rows_and_slopes(terms, params, age)
        survived = self.survived.rows_and_slopes(terms, params, age)
        if plain is None or survived is None:
            return None
        with np.errstate(all="ignore"):
            lp = self.Z @ beta
            more = np.expm1(lp)
            ll = float(
                np.sum(plain[0] + self.failed * lp + more * survived[0])
            )
            d_r = float(np.dot(plain[1] + more * survived[1], age_slope))
            d_p = [np.sum(a + more * b) for a, b in zip(plain[2], survived[2])]
            d_beta = self.Z.T @ (self.failed + np.exp(lp) * survived[0])
            grad = np.r_[d_p, d_beta]
        if not (
            np.isfinite(ll) and np.isfinite(d_r) and np.all(np.isfinite(grad))
        ):
            return None
        return ll, d_r, grad


class ProportionalGapLikelihood:
    """The G1 log-likelihood with each gap's hazard multiplied by
    ``exp(beta'Z)``: the ``j``-th gap ``x`` of an item (``j = 0, 1, ...``)
    is read on the baseline's own time axis, ``y = x / (1 + q)**j``, where
    it contributes ``exp(beta'Z) log S(y)``, and, for a failure, ``log
    h(y) + beta'Z - j log(1 + q)`` too.

    ``inf`` stands for no likelihood at ``q <= -1`` or on the life's
    bounds, as in ``GeneralizedOneRenewal``."""

    def __init__(self, data: Any, dist: Any, Z: np.ndarray) -> None:
        self.gap = np.asarray(data.get_interarrival_times(), dtype=float)
        self.j = event_positions(data.i).astype(float)
        self.failed = np.asarray(data.c) == 0
        self.dist = dist
        self.Z = Z

    def scaled_times(self, q: float) -> np.ndarray:
        """Every gap on the baseline's time axis."""
        return self.gap * np.exp(-self.j * np.log1p(q))

    def _outside(self, params: Any) -> bool:
        return bool(
            not params[0] > -1
            or _outside_open_bounds(params[1:], self.dist.bounds)
        )

    def __call__(self, params: Any, beta: Any) -> Any:
        """The log-likelihood at ``params = [q, *life]`` and ``beta``."""
        if self._outside(params):
            return -np.inf
        o, r = self.failed, ~self.failed
        life = params[1:]
        lp = anp.dot(self.Z, beta)
        ll = 0.0
        with np.errstate(all="ignore"):
            log_scale = self.j * anp.log1p(params[0])
            y = self.gap * anp.exp(-log_scale)
            if np.any(o):
                ll = ll + anp.sum(
                    self.dist.log_df(y[o], *life)
                    - log_scale[o]
                    + lp[o]
                    + anp.expm1(lp[o]) * self.dist.log_sf(y[o], *life)
                )
            if np.any(r):
                ll = ll + anp.sum(
                    anp.exp(lp[r]) * self.dist.log_sf(y[r], *life)
                )
        return ll if anp.isfinite(ll) else -np.inf

    def value_and_grad(
        self, terms: Any, params: np.ndarray, beta: np.ndarray
    ) -> tuple[float, float, np.ndarray] | None:
        """The log-likelihood, its slope in ``q`` and its slopes in the
        life's parameters, then ``beta``, from the life's hand-written
        derivatives ``terms``; ``None`` where they do not reach."""
        q, life = float(params[0]), params[1:]
        with np.errstate(all="ignore"):
            log_scale = self.j * np.log1p(q)
            y = self.gap * np.exp(-log_scale)
            if self._outside(params) or not np.all(y > 0):
                return None
            lp = self.Z @ beta
            more = np.expm1(lp)
            end, end_dt, end_dp = terms.log_end(y, life, self.failed)
            surv, surv_dt, surv_dp = terms.log_sf(y, life)
            slope = -self.j / (1.0 + q)
            ll = float(
                np.sum(end + self.failed * (lp - log_scale) + more * surv)
            )
            d_q = float(
                np.sum(slope * (y * (end_dt + more * surv_dt) + self.failed))
            )
            d_p = [np.sum(a + more * b) for a, b in zip(end_dp, surv_dp)]
            grad = np.r_[d_p, self.Z.T @ (self.failed + np.exp(lp) * surv)]
        if not (
            np.isfinite(ll) and np.isfinite(d_q) and np.all(np.isfinite(grad))
        ):
            return None
        return ll, d_q, grad


class ProportionalReducedIntensityLikelihood:
    """The ARI log-likelihood with each item's reduced intensity
    multiplied by ``exp(beta'Z)``: a row contributes ``-exp(beta'Z)
    (Lambda_0(x) - Lambda_0(x_prev) - R (x - x_prev))``, with ``R`` the
    reduction in force before it, and a failure ``log(lambda_0(x) - R) +
    beta'Z`` too.

    ``inf`` stands for no likelihood: where the reduced intensity would be
    0 or less at a failure. Under a falling baseline it can reach 0 after an
    item's last failure. It is 0 from there on, and the row then ends at
    that time (``ARI`` has it so)."""

    def __init__(
        self, data: Any, baseline: Any, m: int | float, Z: np.ndarray
    ) -> None:
        self.x = np.asarray(data.x, dtype=float)
        prev, self.failed, position, self.in_force = _event_layout(data)
        self.reductions = _Reductions(position, m)
        # Lambda_0 is 0 where an item starts: left out, since autograd's
        # second derivative of a power law there is nan (as ``ARI`` has it)
        self.started = np.flatnonzero(prev != 0)
        self.start = prev
        self.prev = prev[self.started]
        self.baseline = baseline
        self.Z = Z
        # The rows over which the intensity can reach 0
        self.spells = np.flatnonzero(~self.failed & (self.in_force >= 0))

    def _ends(self, base: Any, active: np.ndarray) -> np.ndarray:
        """Where each row's intensity ends: its time, or that at which the
        reduction ``active`` has taken all of it."""
        ends, rows = self.x.copy(), self.spells
        ends[rows] = _active_until(
            lambda t: self.baseline.iif(t, *base),
            self.start[rows],
            self.x[rows],
            active[rows],
        )
        return ends

    def _traced_ends(self, base: Any, active: Any) -> Any:
        """:meth:`_ends` with its derivatives. The intensity is 0 at an end
        before the row's own, so the gradient does not see it move, but the
        second derivatives do: a Newton step from the end found, its slope
        held, is that end with its derivative."""
        values, taken = [_plain(p) for p in base], _plain(active)
        ends = self._ends(values, taken)
        moving = np.flatnonzero((ends < self.x) & (ends > self.start))
        if not moving.size:
            return ends
        at = ends[moving]
        slope = elementwise_grad(lambda t: self.baseline.iif(t, *values))(at)
        step = (self.baseline.iif(at, *base) - active[moving]) / slope
        place = np.full(ends.size, moving.size)
        place[moving] = np.arange(moving.size)
        return ends - anp.concatenate([step, np.zeros(1)])[place]

    def __call__(self, params: Any, beta: Any) -> Any:
        """The log-likelihood at ``params = [rho, *baseline]`` and
        ``beta``."""
        rho, base = params[0], params[1:]
        with np.errstate(all="ignore"):
            lam = self.baseline.iif(self.x[self.failed], *base)
            R = self.reductions(lam, rho)
            acting = self.in_force >= 0
            active = (
                anp.where(acting, R[self.in_force], 0.0)
                if np.any(acting)
                else np.zeros(self.x.size)
            )
            left = lam - active[self.failed]
            if not np.all(_plain(left) > 0):
                return -np.inf
            factor = anp.exp(anp.dot(self.Z, beta))
            until = self._traced_ends(base, active)
            ends = self.baseline.cif(until, *base) - active * (
                until - self.start
            )
            return (
                anp.sum(anp.log(left))
                + anp.sum(anp.dot(self.Z[self.failed], beta))
                - anp.sum(factor * ends)
                + anp.sum(
                    factor[self.started] * self.baseline.cif(self.prev, *base)
                )
            )

    def value_and_grad(
        self, terms: Any, params: np.ndarray, beta: np.ndarray
    ) -> tuple[float, float, np.ndarray] | None:
        """The log-likelihood, its slope in ``rho`` and its slopes in the
        baseline's parameters, then ``beta``, from the baseline's
        hand-written derivatives ``terms``; ``None`` where there is no
        likelihood or they are not finite. The reductions are linear in
        the intensities at the failures, as in ``ARI``'s own."""
        rho, base = float(params[0]), params[1:]
        failed, acting = self.failed, self.in_force >= 0
        with np.errstate(all="ignore"):
            lam, lam_dp = terms.iif(self.x[failed], base)
            R = self.reductions.apply(lam, rho, 0)
            active = np.where(acting, R[self.in_force], 0.0)
            left = lam - active[failed]
            if not np.all(left > 0):
                return None
            factor = np.exp(self.Z @ beta)
            until = self._ends(base, active)
            gap = until - self.start
            cif, cif_dp = terms.cif(until, base)
            before, before_dp = terms.cif(self.prev, base)
            grown = cif - active * gap
            grown[self.started] -= before
            ll = float(
                np.sum(np.log(left))
                + np.sum(self.Z[failed] @ beta)
                - np.dot(factor, grown)
            )
            # d ll / d active, then d ll / d R
            d_active = factor * gap
            d_active[failed] -= 1.0 / left
            d_R = np.bincount(
                self.in_force[acting],
                weights=d_active[acting],
                minlength=lam.size,
            )
            d_rho = float(np.dot(d_R, self.reductions.apply(lam, rho, 1)))
            d_lam = 1.0 / left + self.reductions.transpose(d_R, rho, 0)
            weight = factor[self.started]
            d_p = [
                np.dot(d_lam, dl) - np.dot(factor, dx) + np.dot(weight, db)
                for dl, dx, db in zip(lam_dp, cif_dp, before_dp)
            ]
            grad = np.r_[d_p, self.Z.T @ (failed - factor * grown)]
        if not (
            np.isfinite(ll)
            and np.isfinite(d_rho)
            and np.all(np.isfinite(grad))
        ):
            return None
        return ll, d_rho, grad


def _problem_of(data: Any, dist: Any, ages: tuple, Z: np.ndarray) -> Any:
    """What is known of a fit with the ages ``(kind, m)`` of its model
    (``_repair_proof``)."""
    found = repair_problem(data, dist, ages, Z)
    if found is None and canonical_name(dist) == "Weibull":
        return EndsOfRepair(data, dist, ages, Z)
    return found


class ProportionalLife:
    """The life ``dist`` with each row's hazard multiplied by
    ``exp(beta'Z)``, as ``RenewalFitMixin``'s search reads a lifetime: its
    parameters are the life's and then the coefficients, and its fit to
    the gaps is the parametric proportional hazards regression. With the
    restoration held, the renewal likelihood is that regression's on gaps
    left truncated at their virtual ages, so the plain fits' starts, and
    their check of a life that runs off, carry over.

    ``runs_off`` is why the data have no maximum, where that is proven and
    they are fitted all the same (``_no_maximum.run_off``)."""

    def __init__(
        self,
        dist: Any,
        Z: np.ndarray,
        names: list[str],
        runs_off: RunOff | None = None,
    ) -> None:
        self.runs_off = runs_off
        #: The most the fit can be below the maximum, where that is proven
        self.maximum_gap: float | None = None
        self.dist = dist
        self.Z = Z
        self.name = dist.name
        self.parameter_names = [*dist.parameter_names, *names]
        self.bounds = [*dist.bounds, *[(None, None)] * len(names)]

    def fit(self, x: Any, c: Any, n: Any, tl: Any = None) -> Any:
        if self.Z.shape[1] == 0:
            return self.dist.fit(x, c, n, tl=tl)
        from surpyval.univariate.regression import PH

        return PH(self.dist).fit(x, self.Z, c, n, tl=tl)

    def _parameter_initialiser(self, data: Any) -> np.ndarray:
        life = np.asarray(self.dist._parameter_initialiser(data), dtype=float)
        return np.r_[life, np.zeros(self.Z.shape[1])]


class RenewalRegressionModel(RenewalModel):
    """
    A fitted imperfect-repair model with covariates: the model
    ``ProportionalIntensityRenewal``, ``ProportionalIntensityARA``,
    ``ProportionalIntensityARI`` and ``ProportionalIntensityG1Renewal``
    return.

    It is a :class:`~surpyval.recurrent.RenewalModel` whose intensity is
    multiplied, for each item, by ``exp(beta'Z)`` of its covariates ``Z``.
    ``model`` is the baseline lifetime distribution (that of an item with
    ``Z = 0``; for ARI its baseline intensity), ``restoration`` (``q`` or
    ``rho``) the repair, the same for every item, and ``coeffs`` the
    coefficients ``beta``: one more unit of a covariate multiplies the
    intensity by ``exp(coefficient)``.
    ``params`` holds them all, in the order of ``parameter_names``. A
    coefficient the data cannot determine is ``nan`` and listed in
    :attr:`aliased`.

    ``mcf``, ``count`` and the simulation methods take one item's
    covariates ``Z`` beside their other arguments. The predictions of each
    unit's next failures use the fitted items' own covariates; for other
    units give them to :meth:`states`.

    Examples
    --------
    Four pumps, repaired at each failure and watched to 60 months; two of
    them pump an abrasive liquid (``Z = 1``):

    >>> import numpy as np
    >>> from surpyval.recurrent import ProportionalIntensityRenewal
    >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
    ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
    >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
    >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
    >>> Z = [0] * 8 + [1] * 14
    >>> model = ProportionalIntensityRenewal.fit(x, Z, i, c)
    >>> model.parameter_names
    ['q', 'alpha', 'beta', 'coef_0']

    The expected number of failures in 60 months of a pump with each
    liquid:

    >>> model.mcf(60, [0]).round(2), model.mcf(60, [1]).round(2)
    (np.float64(3.43), np.float64(6.29))
    """

    #: The covariates' coefficients, ``nan`` where aliased.
    coeffs: np.ndarray
    #: The covariates' column names (``fit_from_df`` or a DataFrame
    #: ``Z``), which name the coefficients; ``None`` for an array ``Z``.
    feature_names: "list[str] | None"
    #: The covariates' origin the fit was made at (0 where aliased), at
    #: which the information is computed; ``None`` for a fit at 0.
    _center: "np.ndarray | None" = None
    #: The most that the log-likelihood can be below its maximum, where the
    #: fit is proven to be it (``maximum`` is ``"verified"``, for the G1
    #: process with a Weibull or Exponential baseline); ``None`` elsewhere.
    maximum_gap: "float | None" = None

    def __init__(
        self,
        baseline: RenewalModel,
        coeffs: ArrayLike,
        feature_names: "list[str] | None" = None,
    ) -> None:
        # The plain model at Z = 0, with its Kijima type or memory
        self.__dict__.update(vars(baseline))
        self.kind = f"Proportional Intensity {baseline.kind}"
        self.coeffs = np.atleast_1d(np.asarray(coeffs, dtype=float))
        self.feature_names = feature_names

    # -- parameters --------------------------------------------------------

    @property
    def _life_kind(self) -> str:
        """What the life is with the restoration held (the run-off
        warning's words)."""
        return f"{self.model.dist.name} proportional hazards"

    def _regression_fitter(self) -> Any:
        return _FITTERS[self._family()]

    def _options(self) -> dict:
        """The fit's discrete option: the Kijima type or the memory (the
        G1 process has none)."""
        family = self._family()
        if family == "GeneralizedRenewal":
            return {"kijima": self.kijima_type}
        return {} if family == "GeneralizedOneRenewal" else {"m": self.m}

    def _coefficient_names(self) -> list[str]:
        return coefficient_names(
            self.coeffs.size,
            self.feature_names,
            super()._parameter_names(),
        )

    def _parameter_names(self) -> list:
        return [*super()._parameter_names(), *self._coefficient_names()]

    def _parameter_bounds(self) -> list:
        return [
            *super()._parameter_bounds(),
            *[(None, None)] * self.coeffs.size,
        ]

    @property
    def params(self) -> np.ndarray:
        """Every parameter of the model, in the order of
        ``parameter_names``: the restoration parameter, the baseline
        life's, then the coefficients (``nan`` where aliased)."""
        return np.r_[
            float(self.restoration),
            np.asarray(self.model.params, dtype=float),
            self.coeffs,
        ]

    @property
    def aliased(self) -> np.ndarray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine: a constant column (where the baseline life's scale
        takes it in, as a Weibull's does) or a combination of the others.
        Their coefficients are ``nan``, and predictions take them as
        0."""
        return np.flatnonzero(np.isnan(self.coeffs))

    def _coef(self) -> np.ndarray:
        return np.where(np.isnan(self.coeffs), 0.0, self.coeffs)

    #: One unit's covariate vector, checked: the proportional-intensity
    #: models' reading of it.
    _unit_covariates: Any = ProportionalIntensityModel._unit_covariates
    #: ... and the rows paired with the times of a query
    _query_rows: Any = ProportionalIntensityModel._query_rows

    def with_params(self, params: ArrayLike) -> RenewalRegressionModel:
        """
        The same model at other parameters: the repair model, baseline
        life, Kijima type or memory, covariates' names and unit are kept.

        Parameters
        ----------
        params : array_like
            A flat vector in the order of ``covariance_names``: the
            restoration parameter, the baseline life's parameters, the
            coefficients. The value given for an aliased coefficient is
            ignored (it stays ``nan``).

        Returns
        -------
        RenewalRegressionModel
            A model built from parameters, without data or likelihood.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityARA
        >>> model = ProportionalIntensityARA.from_params(
        ...     [10.0, 2.0], [0.7], 0.4, m=2)
        >>> model.with_params([0.5, 12.0, 2.0, 0.6]).params
        array([ 0.5, 12. ,  2. ,  0.6])
        """
        names = self.covariance_names
        values = np.array(params, dtype=float)
        if values.shape != (len(names),):
            raise ValueError(
                "params must be a flat vector of {} values in the order "
                "of covariance_names {}; got shape {}".format(
                    len(names), names, np.shape(params)
                )
            )
        k = values.size - self.coeffs.size
        aliased = k + self.aliased
        values[aliased] = 0.0
        self._check_with_params(values)
        values[aliased] = np.nan
        fitter = self._regression_fitter()
        out = fitter.from_params(
            values[1:k],
            values[k:],
            float(values[0]),
            **{fitter._life_argument: self.model.dist},
            **self._options(),
        )
        out.feature_names = self.feature_names
        unit = getattr(self, "unit", None)
        if unit is not None:
            out.unit = unit
        return out

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the fitted model to a plain, JSON-serialisable dict:
        that of :meth:`RenewalModel.to_dict
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.to_dict>`
        with the coefficients (``"coeffs"``) and the covariates' names
        (``"feature_names"``). The covariance is stored, the data and the
        likelihood are not: the likelihood, the information criteria, the
        repair test and the likelihood-ratio and bootstrap bounds need a
        refit, and say so.

        See Also
        --------
        from_dict, to_json, from_json
        """
        out = self._dict_entries()
        out["model"] = "RenewalRegressionModel"
        out["coeffs"] = self.coeffs.tolist()
        out["feature_names"] = self.feature_names
        out.update(gap_entry(self.maximum_gap))
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> RenewalRegressionModel:
        """
        Rebuild the model from a :meth:`to_dict` dictionary; it predicts
        and simulates identically to the original.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(
            model_dict,
            "RenewalRegressionModel",
            "an imperfect-repair model with covariates",
        )
        out = cls(
            RenewalModel._plain_from_dict(model_dict),
            dict_numbers(model_dict, "coeffs"),
            model_dict.get("feature_names"),
        )
        out.how = model_dict.get("how", "from_params")
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out._restore_covariance(model_dict, out.params)
        return out

    def _given_params(self) -> list:
        return [
            *super()._given_params(),
            *zip(self._coefficient_names(), self.coeffs),
        ]

    # -- inference ---------------------------------------------------------

    @says_its_state
    def covariance(self) -> np.ndarray:
        """
        Approximate covariance of the parameters, in the order of
        ``parameter_names``: the inverse of the numerical Hessian of the
        negative log-likelihood at the maximum. An aliased coefficient has
        a ``nan`` row and column, and so has a restoration parameter on
        the edge of its range (a ``q`` of 0, a ``rho`` of 0 or 1), the
        others' then being those of the model with it held there
        (``param_cb(method="lr")`` gives its interval).

        The Hessian is taken with the covariates measured from their
        means, where the baseline and the coefficients are least
        correlated, and carried to ``Z = 0``.
        """
        if not hasattr(self, "_neg_ll") and self._saved_covariance is not None:
            return np.array(self._saved_covariance, dtype=float)
        self._check_fitted()
        mle = self._mle_values()
        free = self._estimated()
        if self._edge_value() is not None:
            free[0] = False
        centring = (
            None
            if self._center is None
            else renewal_centring(self.model.dist, self._center)
        )
        at = mle if centring is None else centring.from_origin(mle)

        def neg_ll(values: np.ndarray) -> float:
            theta = np.array(at, dtype=float)
            theta[free] = values
            if centring is not None:
                theta = centring.to_origin(theta)
            return self._neg_ll(theta)

        out = np.full((mle.size, mle.size), np.nan)
        H = scale_free_hessian(neg_ll, at[free])
        try:
            if not np.all(np.isfinite(H)):
                raise np.linalg.LinAlgError
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            warn_no_covariance()
            return out
        if centring is not None:
            J = jacobian(centring.to_origin)(at)[np.ix_(free, free)]
            cov = J @ cov @ J.T
        out[np.ix_(free, free)] = cov
        return out

    def _refit(self, data: Any) -> RenewalRegressionModel:
        """The model refitted to resampled ``data``, as the
        proportional-intensity models' bootstraps refit: a draw in which a
        coefficient the fit estimates is not determined is left out, or
        lacks that coefficient where its column is all 0."""
        from surpyval.recurrent.regression._bounds import checked

        return checked(
            self,
            self._regression_fitter()._refit(self, data),
            data.Z,
            coefficients=lambda model: model.coeffs,
        )

    def _restricted_starts(self, which: str) -> list[np.ndarray]:
        return [self._mle_values()[1:]]

    def _restricted_maximum(
        self, value: float, starts: list[np.ndarray]
    ) -> tuple[float, np.ndarray]:
        """The plain model's, searched as the fit is: with the covariates
        measured from the fit's origin, over the estimated
        coefficients."""
        kept = np.flatnonzero(~np.isnan(self.coeffs))
        found = self._regression_fitter()._fit_restricted(
            event_data(self),
            self.model.dist,
            float(value),
            [np.asarray(start, dtype=float) for start in starts],
            kept,
            self._center,
            self._options(),
        )
        failed = np.inf, np.full(self._mle.size - 1, np.nan)
        if found is None:
            return failed
        k = len(self.model.dist.parameter_names)
        params = np.r_[found[:k], expand(found[k:], kept, self.coeffs.size)]
        at = np.where(np.isnan(params), 0.0, params)
        with np.errstate(all="ignore"):
            fun = float(self._neg_ll(np.r_[value, at]))
        if not np.isfinite(fun):
            return failed
        return fun, params

    # -- units and simulation ----------------------------------------------

    def _plain_at(self, ratio: float) -> RenewalModel:
        """The plain renewal model of an item whose covariates multiply
        its intensity by ``ratio``: the baseline life with its hazard
        multiplied by it, and the same repair."""
        dist = self.model.dist
        params = np.asarray(self.model.params, dtype=float)
        entry = baseline_origin(dist)
        if entry is not None:
            # (a Weibull's hazard times a constant is a Weibull's)
            life = dist.from_params(
                [float(p) for p in entry[1](params, -np.log(ratio))]
            )
        else:
            life = dist.from_params(params.tolist(), hr=float(ratio))
        out = self._regression_fitter()._plain_model(
            life, self.restoration, **self._options()
        )
        unit = getattr(self, "unit", None)
        if unit is not None:
            out.unit = unit
        return out

    def _at(self, Z: ArrayLike) -> RenewalModel:
        """The plain renewal model of one item with covariates ``Z``."""
        return self._plain_at(
            float(np.exp(self._unit_covariates(Z) @ self._coef()))
        )

    def _rows_of_units(self, Z: Any, units: int) -> np.ndarray:
        """The covariates of ``units`` units: a row each, or one for
        all."""
        p = self.coeffs.size
        rows = np.asarray(named_covariates(Z, self.feature_names), dtype=float)
        if rows.ndim == 0 or (rows.ndim == 1 and p > 1):
            rows = rows.reshape(1, -1)
        elif rows.ndim == 1:
            rows = rows.reshape(-1, 1)
        if rows.ndim != 2 or rows.shape[1] != p or len(rows) not in (1, units):
            raise ValueError(
                "Z must have one covariate row of {} value(s) for each of "
                "the {} unit(s), or one row for all of them; got shape "
                "{}".format(p, units, np.shape(Z))
            )
        if not np.all(np.isfinite(rows)):
            raise ValueError(
                "Z has a missing (NaN) or infinite value; every covariate "
                "of a unit is needed to predict its failures."
            )
        return rows

    def _ratios(self, Z: Any, units: int) -> np.ndarray:
        """``exp(beta'Z)`` for each of ``units`` units."""
        rows = self._rows_of_units(Z, units)
        return np.broadcast_to(np.exp(rows @ self._coef()), (units,)).copy()

    def _items_covariates(self) -> np.ndarray:
        data = event_data(self)
        _, first = np.unique(np.asarray(data.i), return_index=True)
        return np.asarray(data.Z, dtype=float)[first]

    def _ratio_sampler(
        self, ratios: np.ndarray, states: UnitStates | None = None
    ) -> Callable:
        """The plain models' sampler for sequences whose intensities are
        multiplied by ``ratios``: the sequences of one ratio are one plain
        model's (``_plain_at``), stepped together."""
        levels, group = np.unique(ratios, return_inverse=True)
        group = group.reshape(-1)
        position = np.empty(group.size, dtype=int)
        steps = []
        for g, ratio in enumerate(levels):
            members = np.flatnonzero(group == g)
            position[members] = np.arange(members.size)
            plain = self._plain_at(float(ratio))
            steps.append(
                plain._new_batch_sampler(members.size)
                if states is None
                else plain._state_sampler(members.size, states.take(members))
            )
        if len(steps) == 1:
            return steps[0]

        def step(idx: np.ndarray, u: np.ndarray) -> np.ndarray:
            out = np.empty(idx.size)
            of = group[idx]
            for g in np.unique(of):
                rows = of == g
                out[rows] = steps[g](position[idx[rows]], u[rows])
            return out

        return step

    def _items_sampler(self, n: int) -> Callable:
        return self._ratio_sampler(self._ratios(self._items_covariates(), n))

    def _state_sampler(self, n: int, states: UnitStates) -> Callable:
        assert states.intensity_ratio is not None
        return self._ratio_sampler(states.intensity_ratio, states)

    def _units_covariates(self, age: ArrayLike | None, Z: Any) -> np.ndarray:
        if age is None:
            if Z is not None:
                raise ValueError(
                    "Z goes with units given by age or failures; the "
                    "fitted data's items have their own covariates, so "
                    "leave it out."
                )
            return self._items_covariates()
        if Z is None:
            raise ValueError(
                "Units given by their age need their covariates: give Z, "
                "with one row per unit (or one for all)."
            )
        return self._rows_of_units(Z, np.size(age))

    def _units_after(self, histories: tuple, covariates: Any) -> UnitStates:
        states = super()._units_after(histories, covariates)
        ratios = self._ratios(covariates, states.now.size)
        return replace(states, intensity_ratio=ratios)

    def _states(self, age: ArrayLike | None = None, Z: Any = None) -> Any:
        if age is not None and Z is None:
            raise ValueError(
                "Units given by their age need their covariates: give "
                "states=model.states(age, Z=...), with one row of Z per "
                "unit, in place of age."
            )
        histories = self._histories(age)
        return self._units_after(histories, self._units_covariates(age, Z))

    @wald_needs_a_maximum
    def next_failure_sf_cb(
        self,
        x: ArrayLike,
        age: ArrayLike | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        *,
        Z: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_sf`, the chance that each
        unit runs a further ``x`` from now without a failure, given its
        history and its covariates.

        The bounds of :meth:`RenewalModel.next_failure_sf_cb
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.next_failure_sf_cb>`,
        with the coefficients uncertain too. The fitted data's items have
        their own covariates; units given by ``age`` have ``Z``.

        Parameters
        ----------
        x : array_like
            Times ahead of now (at least 0).
        age : array_like, optional
            Units that have run this long since new without a failure, in
            place of the fitted data's items.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca', 'parametric_bootstrap'}
            The kind of bound, as for the plain model. ``"wald"`` by
            default.
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.
        Z : array_like, optional
            The covariates of the units given by ``age``: one row per unit,
            or one for all (keyword only).

        Returns
        -------
        numpy.ndarray
            One row per unit, one column per ``x`` where it is not a
            scalar, with a last axis of 2 for two-sided bounds.

        Examples
        --------
        The chance that a new unit survives 5, for two values of the
        covariate:

        >>> import numpy as np
        >>> from surpyval.recurrent import ProportionalIntensityRenewal
        >>> x = [4, 9, 12, 5, 8, 12, 2, 5, 6, 9, 12, 3, 4, 8, 10, 12]
        >>> i = [1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> Z = np.isin(i, [3, 4]).astype(float)
        >>> model = ProportionalIntensityRenewal.fit(x, Z, i=i, c=c)
        >>> new = {"age": [0.0, 0.0], "Z": [[0.0], [1.0]]}
        >>> model.next_failure_sf_cb(5.0, **new, method="lr").round(3)
        array([[0.054, 0.687],
               [0.   , 0.108]])
        """
        check_alpha_ci(alpha_ci)
        method = self._next_failure_kind(
            "next_failure_sf_cb", alpha_ci, bound, method
        )
        return self._sf_bounds(
            x, age, Z, method, alpha_ci, bound, n_boot, random_state
        )

    @wald_needs_a_maximum
    def next_failure_qf_cb(
        self,
        p: ArrayLike,
        age: ArrayLike | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        *,
        Z: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_qf`, the time ahead of now
        by which each unit fails with probability ``p``, given its history
        and its covariates: those of :meth:`RenewalModel.next_failure_qf_cb
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.next_failure_qf_cb>`,
        with the coefficients uncertain too.

        ``Z`` (keyword only) and the rest are as for
        :meth:`next_failure_sf_cb`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import ProportionalIntensityRenewal
        >>> x = [4, 9, 12, 5, 8, 12, 2, 5, 6, 9, 12, 3, 4, 8, 10, 12]
        >>> i = [1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4]
        >>> c = [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> Z = np.isin(i, [3, 4]).astype(float)
        >>> model = ProportionalIntensityRenewal.fit(x, Z, i=i, c=c)
        >>> new = {"age": [0.0, 0.0], "Z": [[0.0], [1.0]]}
        >>> model.next_failure_qf_cb(0.5, **new, method="lr").round(2)
        array([[3.2 , 6.09],
               [2.06, 3.48]])
        """
        check_alpha_ci(alpha_ci)
        method = self._next_failure_kind(
            "next_failure_qf_cb", alpha_ci, bound, method
        )
        return self._qf_bounds(
            p, age, Z, method, alpha_ci, bound, n_boot, random_state
        )

    def _resolve_states(
        self, age: ArrayLike | None, states: UnitStates | None
    ) -> UnitStates:
        out = super()._resolve_states(age, states)
        if out.intensity_ratio is None:
            raise ValueError(
                "states has no covariates: make it with this model's "
                "states(..., Z=...)."
            )
        return out

    def states(
        self,
        age: ArrayLike | None = None,
        *,
        failures: list | None = None,
        now: ArrayLike | None = None,
        Z: Any = None,
    ) -> UnitStates:
        """
        Units' current states, for ``next_failure_sf``,
        ``next_failure_hf``, ``next_failure_qf``, ``next_failure_random``
        (their ``states=``) and :meth:`advance`, as
        :meth:`RenewalModel.states
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.states>`,
        with the units' covariates.

        Parameters
        ----------
        age : array_like, optional
            Units that have run this long since new without a failure.
        failures : list of array_like, optional
            Units with these failure times so far instead.
        now : array_like, optional
            With ``failures``, the time now for each unit; by default its
            last failure.
        Z : array_like, optional
            The units' covariates: one row per unit, or one for all.
            Needed with ``age`` or ``failures``. The fitted data's items
            (the default) have their own.

        Returns
        -------
        UnitStates
            One entry per unit; ``intensity_ratio`` is its
            ``exp(beta'Z)``.

        Examples
        --------
        The chance that a unit new at 0 survives 5, for two values of the
        covariate:

        >>> from surpyval.recurrent import ProportionalIntensityRenewal
        >>> model = ProportionalIntensityRenewal.from_params(
        ...     [10.0, 2.0], [0.7], 0.5)
        >>> units = model.states([0.0, 0.0], Z=[[0.0], [1.0]])
        >>> model.next_failure_sf(5.0, states=units).round(4)
        array([0.7788, 0.6044])
        """
        if failures is None:
            if now is not None:
                super().states(age, now=now)  # (its refusal)
            return self._states(age, Z)
        if Z is None:
            raise ValueError(
                "Units given by their failures need their covariates: "
                "give Z, one row per unit (or one for all)."
            )
        out = super().states(age, failures=failures, now=now)
        return replace(out, intensity_ratio=self._ratios(Z, out.now.size))

    def advance(
        self, states: UnitStates, x: ArrayLike, failed: ArrayLike = True
    ) -> UnitStates:
        out = super().advance(states, x, failed)
        return replace(out, intensity_ratio=states.intensity_ratio)

    advance.__doc__ = RenewalModel.advance.__doc__

    @keeps_query_shape
    def mcf(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        items: int | None = None,
        random_state: Any = None,
        *,
        method: str | None = None,
    ) -> Any:
        """
        The mean cumulative function (the expected number of failures by
        each time) of a new item with covariates ``Z``.

        It is calculated as :meth:`RenewalModel.mcf
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.mcf>` is
        without covariates, or simulated where that is asked for. Where the
        expected number is infinite it is ``inf``, with a warning.

        Parameters
        ----------
        x : array_like
            Times at which to evaluate it.
        Z : array_like
            One item's covariate vector, or a row for each time in ``x``
            (or several rows, with one time), as ``cif(x, Z)`` of the
            proportional-intensity models takes them.
        items : int, optional
            Number of sequences to simulate, for each distinct row (10,000
            where it is simulated). Giving it simulates.
        random_state : int or numpy.random.Generator, optional
            Seed for a reproducible simulation (an int is each row's, so
            rows are compared on common random numbers). Giving it
            simulates.
        method : {"exact", "simulation", "corrected"}, optional
            How to find it (keyword only): calculated, by simulation, or by
            a simulation with its noise reduced. By default calculated
            where it can be and nothing about a simulation is given.

        Returns
        -------
        numpy.ndarray
            The MCF at each value of ``x``.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityRenewal
        >>> model = ProportionalIntensityRenewal.from_params(
        ...     [10.0, 2.0], [0.7], 0.5)
        >>> model.mcf([10, 20], [1.0]).round(4)
        array([1.6048, 5.1893])
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        rows = np.atleast_2d(np.asarray(self._query_rows(x, Z), dtype=float))
        options = {
            "items": items,
            "random_state": random_state,
            "method": method,
        }
        complete = np.isfinite(rows).all(axis=1)
        if len(rows) == 1:
            return (
                self._at(rows[0]).mcf(x, **options)
                if complete[0]
                else np.full(x.size, np.nan)
            )
        out = np.full(len(rows), np.nan)
        for row in np.unique(rows[complete], axis=0):
            of = complete & (rows == row).all(axis=1)
            # Over every time, so that a row's answer does not depend on
            # which rows it is asked with
            found = self._at(row).mcf(x, **options)
            out[of] = found if x.size == 1 else found[of]
        return out

    def count(  # type: ignore[override]
        self, duration: ArrayLike, Z: ArrayLike
    ) -> NewUnitCount:
        """
        The distribution of the number of failures of a new item with
        covariates ``Z`` in its first ``duration``, at the model's
        parameters, as :meth:`RenewalModel.count
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.count>` has
        it.

        Parameters
        ----------
        duration : float or array_like
            The period's length, from new; an array asks for several.
        Z : array_like
            The item's covariate vector.

        Returns
        -------
        NewUnitCount
            With ``mean``, ``pmf(k)``, ``cdf(k)``, ``quantile(p)``,
            ``interval(alpha_ci)`` and ``infinite``.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityRenewal
        >>> model = ProportionalIntensityRenewal.from_params(
        ...     [10.0, 2.0], [0.7], 0.5)
        >>> model.count(10, [1.0]).pmf([0, 1, 2]).round(4)
        array([0.1335, 0.3801, 0.3009])
        """
        return self._at(Z).count(duration)

    def asymptote(  # type: ignore[override]
        self, Z: ArrayLike, p: ArrayLike = 0.5
    ) -> Any:
        """
        The time by which a new item with covariates ``Z`` has had
        infinitely many failures with probability ``p``, ``inf`` if it never
        has, as :meth:`RenewalModel.asymptote
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.asymptote>`
        has it.

        Parameters
        ----------
        Z : array_like
            The item's covariate vector.
        p : float or array_like
            The probability, between 0 and 1: 0.5 for the median item.

        Returns
        -------
        float or numpy.ndarray
            The time, of the shape of ``p``.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityG1Renewal
        >>> model = ProportionalIntensityG1Renewal.from_params(
        ...     [10.0, 2.0], [0.7], -0.2)
        >>> round(model.asymptote([0.0]), 1), round(model.asymptote([1.0]), 1)
        (43.9, 31.0)
        """
        return self._at(Z).asymptote(p)

    def infinite_count_test(  # type: ignore[override]
        self,
        Z: ArrayLike,
        horizon: float | None = None,
        alpha_ci: float = 0.05,
        n_perm: int = 9999,
        random_state: Any = None,
    ) -> InfiniteCountTestResult:
        """
        Whether the gaps between failures shrink so that the expected
        number of failures ends up infinite, for the G1 process
        (:meth:`RenewalModel.infinite_count_test
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.infinite_count_test>`).

        The tests are of the trend ``q``, which every item shares; the time
        at which the failures pile up is that of an item with covariates
        ``Z``. The other arguments are as without covariates.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityG1Renewal
        >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
        ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
        >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
        >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
        >>> Z = [0] * 8 + [1] * 14
        >>> model = ProportionalIntensityG1Renewal.fit(x, Z, i, c)
        >>> model.infinite_count_test([1], random_state=1).verdict
        'growing'
        """  # noqa: E501
        check_alpha_ci(alpha_ci)
        asked = copy(self)
        if self._is_g1():
            self._check_fitted()
            # (the fits of the test are this model's)
            self._repair_fits()
            asked._repair_fit_cache = self._repair_fit_cache
            asked.model = self._at(Z).model
        return RenewalModel.infinite_count_test(
            asked, horizon, alpha_ci, n_perm, random_state
        )

    def count_terminated_simulation(  # type: ignore[override]
        self,
        events: int,
        Z: ArrayLike,
        items: int = 1,
        random_state: int | None = None,
    ) -> Any:
        """Simulate ``items`` items with covariates ``Z``, each to its
        ``events + 1``-th failure, and return their non-parametric MCF, as
        :meth:`RenewalModel.count_terminated_simulation
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.count_terminated_simulation>`.
        """  # noqa: E501
        return self._at(Z).count_terminated_simulation(
            events, items=items, random_state=random_state
        )

    def time_terminated_simulation(  # type: ignore[override]
        self,
        T: float,
        Z: ArrayLike,
        items: int = 1,
        tol: float | None = None,
        max_events: int = 10_000,
        random_state: int | None = None,
    ) -> Any:
        """Simulate ``items`` items with covariates ``Z``, each watched to
        the time ``T``, and return their non-parametric MCF, as
        :meth:`RenewalModel.time_terminated_simulation
        <surpyval.recurrent.renewal.renewal_model.RenewalModel.time_terminated_simulation>`.
        """  # noqa: E501
        return self._at(Z).time_terminated_simulation(
            T,
            items=items,
            tol=tol,
            max_events=max_events,
            random_state=random_state,
        )

    def count_terminated_simulation_data(  # type: ignore[override]
        self,
        events: int,
        Z: ArrayLike,
        items: int = 1,
        random_state: int | None = None,
    ) -> Any:
        """:meth:`count_terminated_simulation`'s simulated histories (a
        ``SurpyvalData`` with units ``i``) in place of their MCF."""
        return self._at(Z).count_terminated_simulation_data(
            events, items=items, random_state=random_state
        )

    def time_terminated_simulation_data(  # type: ignore[override]
        self,
        T: float,
        Z: ArrayLike,
        items: int = 1,
        tol: float | None = None,
        max_events: int = 10_000,
        random_state: int | None = None,
    ) -> Any:
        """:meth:`time_terminated_simulation`'s simulated histories (a
        ``SurpyvalData`` with units ``i``) in place of their MCF."""
        return self._at(Z).time_terminated_simulation_data(
            T,
            items=items,
            tol=tol,
            max_events=max_events,
            random_state=random_state,
        )

    def plot(
        self,
        ax: Any = None,
        items: int | None = None,
        random_state: Any = None,
        Z: Any = None,
        *,
        method: str | None = None,
    ) -> Any:
        """
        Overlay the MCF of an item with covariates ``Z`` on the empirical
        MCF of the fitted data (which takes no account of the covariates).

        Parameters
        ----------
        ax : matplotlib axes, optional
            Axes to draw on. A new one is created if not provided.
        items, random_state, method : optional
            How the model's curve is found, as in :meth:`mcf`.
        Z : array_like, optional
            One item's covariate vector; by default the items' mean.

        Returns
        -------
        matplotlib axes
            The axes with the plot.
        """
        self._check_has_data("plot")
        row = self._items_covariates().mean(axis=0) if Z is None else Z
        plain = self._at(row)
        plain.data = event_data(self)
        return plain.plot(
            ax, items=items, random_state=random_state, method=method
        )


class ProportionalRenewalFitter(
    RecurrentRegressionDataFrameMixin, RenewalFitMixin
):
    """What the imperfect-repair regressions share: each is the fitter
    ``_base`` with its intensity multiplied by ``exp(beta'Z)``."""

    fitter_kind = "imperfect repair regression fitter"

    #: The plain fitter, whose virtual ages, simulation and restoration
    #: parameter (its name, range, starts and value next to perfect
    #: repair) this is.
    _base: Any
    _restoration: tuple
    _fit_from_recurrent_data: Callable
    #: What :func:`~surpyval.recurrent.renewal._repair_proof.repair_problem`
    #: calls the model with given options, where it knows it
    _ages: Callable | None = None
    #: The name of ``fit``'s argument for the baseline
    _life_argument = "dist"

    def _judge_maximum(
        self, data: Any, dist: Any, neg_ll: Callable, params: Any, *args: Any
    ) -> tuple:
        """The plain fits', where the data are not proven to have no
        maximum."""
        if dist.runs_off is not None:
            return params, "no finite maximum", dist.runs_off
        params, maximum, said = super()._judge_maximum(
            data, dist, neg_ll, params, *args
        )
        dist.maximum_gap = getattr(neg_ll, "maximum_gap", None)
        return params, maximum, said

    @staticmethod
    def _warn_run_off(model: Any, said: Any) -> None:
        """The plain fits', or why the data have no maximum
        (``RunOff``)."""
        if not isinstance(said, RunOff):
            RenewalFitMixin._warn_run_off(model, said)
            return
        advice = said.advice
        warn_no_maximum(
            f"of the {model.kind} likelihood, {said.why}",
            "The reported parameters are where the search stopped, and "
            "their standard errors and bounds are meaningless",
            advice[0].lower() + advice[1:],
        )

    def _family(self) -> str:
        """The plain model's family."""
        return type(self._base).__name__

    def _more_starts(
        self,
        data: Any,
        dist: Any,
        neg_ll: Callable,
        baseline: np.ndarray | None,
        missing: list,
        n_coefs: int,
    ) -> list:
        """Further starts of the search, for the repairs ``missing`` at
        which the baseline's own fit has no likelihood (ARI's)."""
        return []

    def _plain_model(
        self, life: Any, restoration: float, **options: Any
    ) -> RenewalModel:
        return self._base._make_model(life, restoration, *options.values())

    def create_negll_func(
        self, data: Any, dist: Any, Z: np.ndarray, **options: Any
    ) -> Callable:
        """The negative log-likelihood of ``[restoration, *life,
        *coefficients]`` for the rows' covariates ``Z``."""
        plain = self._base.create_negll_func(data, dist, **options)
        k = 1 + len(dist.parameter_names)
        log_likelihood = ProportionalVirtualAgeLikelihood(
            plain.log_likelihood, Z
        )

        def negll_func(params: np.ndarray) -> float:
            return -log_likelihood(
                dist, params[1:k], plain.virtual_ages(params[0]), params[k:]
            )

        negll_func.virtual_ages = plain.virtual_ages  # type: ignore
        negll_func.search_floor = self._search_floor(k, Z)  # type: ignore
        terms = lifetime_derivatives(dist)
        if terms is not None:

            def value_and_grad(params: np.ndarray) -> tuple:
                ages, slopes = plain.ages_and_slopes(float(params[0]))
                found = log_likelihood.value_and_grad(
                    terms, params[1:k], ages, slopes, params[k:]
                )
                return negated(found, negll_func, params)

            negll_func.value_and_grad = value_and_grad  # type: ignore
        return negll_func

    @staticmethod
    def _search_floor(k: int, Z: np.ndarray) -> np.ndarray:
        """The search's units: 1 for the first ``k`` parameters, and each
        coefficient's own covariate's."""
        return coefficient_floor(
            k + Z.shape[1], [(k + j, j) for j in range(Z.shape[1])], Z
        )

    def _built_neg_ll(self, data: Any, dist: Any, options: dict) -> Callable:
        """The likelihood of the data as given, as the model keeps it."""
        return self.create_negll_func(
            data, dist, np.asarray(data.Z, dtype=float), **options
        )

    def _rescaled_increments(self, model: Any, data: Any) -> np.ndarray:
        """The plain model's rescaled increments, each multiplied by its
        item's ``exp(beta'Z)``."""
        ratio = np.exp(np.asarray(data.Z, dtype=float) @ model._coef())
        return ratio * self._base._rescaled_increments(model, data)

    def _refit(self, model: Any, data: Any) -> Any:
        """Refit this model family on ``data`` with the same life and
        options, without repeating the fit's warning of its aliased
        columns."""
        with collect_aliased():
            return self._fit_from_recurrent_data(
                data,
                **{self._life_argument: model.model.dist},
                **model._options(),
            )

    def _user_init(
        self,
        init: ArrayLike | None,
        names: list[str],
        kept: np.ndarray,
        n_columns: int,
    ) -> np.ndarray | None:
        """A given ``init`` checked, without its aliased coefficients:
        ``kept`` are the columns, of ``n_columns``, it estimates."""
        if init is None:
            return None
        values = np.atleast_1d(np.asarray(init, dtype=float))
        if values.shape != (len(names),):
            raise ValueError(
                "init must have {} values ([{}]); got {}.".format(
                    len(names), ", ".join(names), values.size
                )
            )
        first = len(names) - n_columns
        return values[np.r_[np.arange(first), first + kept]]

    def _check_baseline(self, dist: Any) -> None:
        """Refuse a baseline the model does not take."""
        validate_lifetime_dist(dist, type(self).__name__)

    def _check_times(self, data: Any, dist: Any) -> None:
        """Refuse times (from each item's entry) the baseline has no
        likelihood for."""
        validate_renewal_times(data, _uncounted(dist), type(self).__name__)

    def _warn_unidentified(self, dist: Any) -> None:
        """Warn of a baseline that does not identify the repair."""
        self._warn_if_memoryless(
            dist, self._restoration[0], "ProportionalIntensityHPP"
        )

    def _fit_regression(
        self, data: Any, dist: Any, init: ArrayLike | None, **options: Any
    ) -> RenewalRegressionModel:
        name = type(self).__name__
        self._check_baseline(dist)
        validate_renewal_censoring(data.c, name)
        reject_gapped_observation(data, name)
        data = measure_from_entry(data, name)
        label, bounds, starts, renewal = self._restoration
        refuse_no_repair(data, name, label)
        self._check_times(data, dist)

        Z = np.asarray(data.Z, dtype=float)
        feature_names = fit_columns()
        # A constant column is the baseline's scale, where it has one
        scaled = baseline_origin(dist) is not None
        aliased = alias_covariates(Z, intercept=scaled)
        estimated = np.setdiff1d(np.arange(Z.shape[1]), aliased)
        life_names = [label, *dist.parameter_names]
        coefs = coefficient_names(Z.shape[1], feature_names, life_names)
        k = len(life_names)

        # The search runs on covariates measured from their means where
        # the baseline moves back to Z = 0 exactly: exp(beta'Z) stays near
        # 1 on the data, wherever the covariates' origin is.
        center = np.zeros(Z.shape[1])
        if scaled:
            center[estimated] = Z[:, estimated].mean(axis=0)
        centring = renewal_centring(dist, center[estimated])
        Z_fit = (Z - center)[:, estimated]
        neg_ll = self.create_negll_func(data, dist, Z_fit, **options)
        start = self._user_init(
            init, [*life_names, *coefs], estimated, Z.shape[1]
        )
        if start is not None:
            start = self._inside_bounds(
                start, [bounds, *dist.bounds, *[(None, None)] * estimated.size]
            )
            if centring is not None:
                start = centring.from_origin(start)
        names = [coefs[j] for j in estimated]
        runs_off = run_off(
            data, dist, estimated, names, scaled, self._family(), label
        )
        if (
            runs_off is not None
            and refusal_wanted()
            and not run_offs_are_kept()
        ):
            raise NoFiniteMaximumError(
                no_maximum_refusal(name, runs_off.why, runs_off.advice)
            )
        if runs_off is None and self._ages is not None:
            ages = self._ages(options)
            self._known_maximum(
                neg_ll, lambda: _problem_of(data, dist, ages, Z_fit), name
            )
        baseline_start = self._default_start(
            lambda: np.asarray(
                self._initial_dist_params(data, dist), dtype=float
            ),
            init,
            neg_ll,
            lambda: self._seed(data, dist),
        )
        life = ProportionalLife(dist, Z_fit, names, runs_off)
        res, params = self._fit_restoration_ml(
            data,
            neg_ll,
            bounds,
            label,
            life,
            starts,
            (
                None
                if baseline_start is None
                else np.r_[baseline_start, np.zeros(estimated.size)]
            ),
            start,
            renewal_restoration=renewal,
            more_starts=lambda missing: self._more_starts(
                data, dist, neg_ll, baseline_start, missing, estimated.size
            ),
        )
        raw = Rebuilt(self._built_neg_ll, (data, dist, options))
        if centring is not None:
            params = self._at_origin(
                centring, params, neg_ll, raw, estimated, runs_off is not None
            )
        coeffs = expand(params[k:], estimated, Z.shape[1])
        self._warn_unidentified(dist)
        out = RenewalRegressionModel(
            self._plain_model(
                dist.from_params([float(p) for p in params[1:k]]),
                float(params[0]),
                **options,
            ),
            coeffs,
            feature_names,
        )
        if centring is not None:
            out._center = center
        self._attach_inference(out, raw, out.params, res, data)
        out.maximum_gap = life.maximum_gap
        return out

    def _fit_restricted(
        self,
        data: Any,
        dist: Any,
        value: float,
        starts: list[np.ndarray],
        kept: np.ndarray,
        center: np.ndarray | None,
        options: dict,
    ) -> np.ndarray | None:
        """``[*life, *coefficients of kept]``, at ``Z = 0``, that
        maximise the likelihood with the restoration held at ``value``,
        searched from ``starts``; ``None`` where no search reached a
        finite likelihood.

        That likelihood is the proportional hazards regression's of the
        gaps from their virtual ages (``ProportionalLife``): its fit is
        tried too where the search does not end at a verified maximum."""
        Z = np.asarray(data.Z, dtype=float)
        centring = None
        if center is not None:
            Z = Z - center
            centring = renewal_centring(dist, center[kept])
        whole: Any = self.create_negll_func(data, dist, Z[:, kept], **options)
        k = len(dist.parameter_names)

        def neg_ll(params: Any) -> Any:
            return whole(anp.concatenate([anp.array([value]), params]))

        neg_ll.search_floor = whole.search_floor[1:]  # type: ignore
        hand = getattr(whole, "value_and_grad", None)
        if hand is not None:

            def value_and_grad(params: np.ndarray) -> tuple:
                fun, grad = hand(np.r_[value, params])
                return fun, grad[1:]

            neg_ll.value_and_grad = value_and_grad  # type: ignore

        life = ProportionalLife(dist, Z[:, kept], [f"coef_{j}" for j in kept])
        transform, inv_trans = self._bounds_transform(
            data.x, life.bounds, life.parameter_names
        )
        n_obs = max(float(bic_sample_size(data)), 1.0)
        search = renewal_search(neg_ll, life.bounds, n_obs, inv_trans)
        free = np.r_[np.arange(k), k + kept]
        points = []
        with ignoring_warnings(), np.errstate(all="ignore"):
            for start in starts:
                at = np.r_[value, start[free]]
                if centring is not None:
                    at = np.asarray(centring.from_origin(at), dtype=float)
                if np.isfinite(neg_ll(at[1:])):
                    res = search.minimize(transform(at[1:]))
                    points.append(
                        self._polish_unverified(
                            neg_ll, inv_trans(res.x), life.bounds, n_obs
                        )
                    )
            if not any(
                self._verified_maximum(neg_ll, p, life.bounds, n_obs)
                for p in points
            ):
                try:
                    given = self._life_data(data, whole, value)
                    assert given is not None
                    x, c, n, tl = given
                    points.append(
                        np.asarray(life.fit(x, c, n, tl=tl).params, float)
                    )
                except Exception:
                    pass
            points = [p for p in points if np.isfinite(neg_ll(p))]
            if not points:
                return None
            best = min(points, key=neg_ll)
            if centring is not None:
                best = np.asarray(
                    centring.to_origin(np.r_[value, best]), dtype=float
                )[1:]
        return best

    @staticmethod
    def _at_origin(
        centring: Centring,
        params: np.ndarray,
        neg_ll: Callable,
        raw: Callable,
        estimated: np.ndarray,
        runs_off: bool,
    ) -> np.ndarray:
        """``params``, fitted to the centred covariates, with the baseline
        moved to ``Z = 0``; refused where it cannot be represented
        there."""
        k = centring.k_dist
        with np.errstate(all="ignore"):
            moved = np.asarray(centring.to_origin(params), dtype=float)
            fitted = float(neg_ll(params))
            p = raw.args[0].Z.shape[1]  # type: ignore[attr-defined]
            full = np.zeros(k + p)
            full[:k] = moved[:k]
            full[k + estimated] = moved[k:]
            at_origin = (
                float(raw(full)) if np.all(np.isfinite(full)) else np.nan
            )
        if abs(at_origin - fitted) <= 1e-8 * max(1.0, abs(fitted)):
            return moved
        if runs_off:
            raise NoFiniteMaximumError(
                "The fit has no finite maximum, and the baseline at Z = 0 "
                "ran off with it."
            )
        raise ValueError(
            "The baseline life at Z = 0 cannot be represented for these "
            "covariates: their means are [{}], and there exp(beta'Z) is "
            "exp({:.4g}). Move the covariates nearer 0 (subtract a typical "
            "value from each column of Z) and fit again.".format(
                ", ".join(f"{v:.4g}" for v in centring.center),
                float(params[k:] @ centring.center),
            )
        )


@singleton_fitter
@refuses_fit_bayes(
    "ProportionalIntensityRenewal",
    NO_TARGET,
    "Use GeneralizedRenewal.fit_bayes, the same repair without covariates, or "
    "fit and its bounds.",
)
class ProportionalIntensityRenewal(ProportionalRenewalFitter):
    """
    The generalized renewal process (Kijima I and II) with covariates:
    imperfect repair, and an intensity that each item's covariates
    multiply.

    In words: items are repaired at each failure, and each repair leaves
    them somewhere between as good as new and as bad as old, as in
    :class:`~surpyval.recurrent.GeneralizedRenewal`; and some items fail
    more often than others because of something known about them, such as
    their make, load or environment. Given its history, an item's
    intensity a time ``x`` after its last repair is

    .. math::
        \\lambda(x \\mid v, Z) = h(v + x)\\, e^{\\beta' Z}

    with ``h`` the hazard of the lifetime distribution ``dist``, ``v`` the
    virtual age the repairs have left it (``v_n = v_{n-1} + q x_n`` for
    ``kijima="i"``, ``q (v_{n-1} + x_n)`` for ``"ii"``) and ``Z`` its
    covariates. The restoration factor ``q`` is the same for every item:
    0 as good as new, 1 as bad as old.

    With ``q = 0`` it is the proportional hazards regression of the times
    between failures (``PH(dist)``), and with ``q = 1`` a proportional
    intensity Poisson process (for a Weibull,
    ``ProportionalIntensityNHPP`` with ``baseline=CrowAMSAA``); the
    model's ``repair_test()`` tests both.

    The covariates are fixed for each item. A model whose covariates
    change during an item's history is not offered: use
    ``ProportionalIntensityNHPP.fit_tvc`` (minimal repair) or
    ``AndersenGill``.

    Examples
    --------
    Four pumps, repaired at each failure and watched to 60 months; two of
    them pump an abrasive liquid (``Z = 1``):

    >>> from surpyval.recurrent import ProportionalIntensityRenewal
    >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
    ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
    >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
    >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
    >>> Z = [0] * 8 + [1] * 14
    >>> model = ProportionalIntensityRenewal.fit(x, Z, i, c)
    """

    _ages = staticmethod(lambda options: (options["kijima"], 1.0))
    _base: Any = GeneralizedRenewal
    _restoration = ("q", (0, None), (0.0001, 1.0, 2.0), 0.0001)

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        dist: Any = Weibull,
        kijima: str = "i",
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """:meth:`fit` on a prepared ``EventHistoryData`` with
        covariates."""
        self._base._resolve_virtual_age_function(kijima)
        return self._fit_regression(data, dist, init, kijima=kijima)

    @ambiguous_item_ids("a regression's fit(x, Z, c, n)")
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        dist: Any = Weibull,
        kijima: str = "i",
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """
        Fit the generalized renewal model with covariates by maximum
        likelihood.

        Parameters
        ----------

        x : array_like
            The event times, pooled over items (each row belongs to the
            item named in ``i``), measured from the start of each item's
            life. Or a ``SurpyvalData`` with each row's unit ``i`` and
            covariates, which holds the data: ``fit(data)``.
        Z : array_like or dict
            Covariates: a matrix with one row per row of ``x`` (a 1-D
            array is a single covariate), or a ``{item: covariates}``
            dict. They describe the item, so they must be the same on
            every row of an item; an item whose rows differ is refused by
            name.
        i : array_like, optional
            Identity of the item each row belongs to. Defaults to all rows
            belonging to one item.
        c : array_like, optional
            Censoring indicators: 0 an observed failure, 1 the
            right-censored end of an item's observation. Other codes raise
            a ``ValueError``. Defaults to all observed.
        n : array_like, optional
            The number of events each row stands for: 1 for every row
            (repeat a row for simultaneous events).
        tl : array_like or scalar, optional
            Delayed entry: the time each item's observation began. The
            item is taken to be **as new at entry**, and its times count
            from there, as in ``GeneralizedRenewal.fit``.
        dist : object, optional
            The baseline lifetime distribution, that of an item with
            ``Z = 0``. Default is Weibull.
        kijima : {'i', 'ii'}, optional
            Whether a repair acts on the age gained since the last one
            (``"i"``, the default) or on the whole accumulated age
            (``"ii"``).
        init : list, optional
            Initial parameters ``[q, *dist parameters, *coefficients]``.

        Returns
        -------

        RenewalRegressionModel
            The fitted model.

        Notes
        -----
        A covariate column that is constant (where the baseline's scale
        takes it in: a Weibull, Exponential, Rayleigh, Gompertz or Gumbel
        life) or a combination of the others has no estimate: its
        coefficient is ``nan``, with a warning. With another life (a
        LogNormal, say) the baseline at ``Z = 0`` is not one of the same
        family at another origin, so the model, and its fit, depend on
        where the covariates' 0 is: code them so that ``Z = 0`` is an
        item of interest, with values near 0.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityRenewal
        >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
        ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
        >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
        >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
        >>> Z = [0] * 8 + [1] * 14
        >>> model = ProportionalIntensityRenewal.fit(x, Z, i, c)
        """
        data = handle_xicn(x, i, c, n, tl=tl, Z=Z)
        return self._fit_from_recurrent_data(data, dist, kijima, init)

    @takes_unit
    def from_params(
        self,
        params: ArrayLike,
        coeffs: ArrayLike,
        q: float,
        kijima: str = "i",
        dist: Any = Weibull,
    ) -> RenewalRegressionModel:
        """
        Build the model from given parameters, for simulation and
        prediction.

        Parameters
        ----------

        params : list
            The baseline lifetime distribution's parameters.
        coeffs : list
            The covariates' coefficients.
        q : float
            The restoration factor, at least 0.
        kijima : {'i', 'ii'}, optional
            The Kijima type. Default is "i".
        dist : object, optional
            The baseline lifetime distribution. Default is Weibull.

        Returns
        -------

        RenewalRegressionModel
            The model.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityRenewal
        >>> model = ProportionalIntensityRenewal.from_params(
        ...     [10.0, 2.0], [0.7], 0.5)
        >>> model.mcf([10, 20], [1.0], items=200, random_state=1)
        array([1.625, 5.355])
        """
        self._base._resolve_virtual_age_function(kijima)
        plain = self._base.from_params(params, q, kijima=kijima, dist=dist)
        return RenewalRegressionModel(plain, checked_coefficients(coeffs))


@singleton_fitter
@refuses_fit_bayes(
    "ProportionalIntensityARA",
    NO_TARGET,
    "Use ARA.fit_bayes, the same repair without covariates, or "
    "fit and its bounds.",
)
class ProportionalIntensityARA(ProportionalRenewalFitter):
    """
    The arithmetic reduction of age (ARA) imperfect-repair model with
    covariates: :class:`~surpyval.recurrent.ARA` with each item's
    intensity multiplied by its covariates.

    Given its history, an item's intensity a time ``x`` after its last
    repair is

    .. math::
        \\lambda(x \\mid v, Z) = h(v + x)\\, e^{\\beta' Z}

    with ``h`` the hazard of the lifetime distribution ``dist``, ``v`` the
    virtual age the repairs have left it (each takes the share ``rho`` off
    the age, over the last ``m`` failures) and ``Z`` its covariates. The
    repair efficiency ``rho`` is the same for every item: 1 as good as
    new, 0 as bad as old. ``m = 1`` is
    :class:`~surpyval.recurrent.ProportionalIntensityRenewal` with
    ``kijima="i"`` and ``m = numpy.inf`` with ``kijima="ii"``, at ``q = 1 -
    rho``.

    The covariates are fixed for each item.

    Examples
    --------
    >>> from surpyval.recurrent import ProportionalIntensityARA
    >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
    ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
    >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
    >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
    >>> Z = [0] * 8 + [1] * 14
    >>> model = ProportionalIntensityARA.fit(x, Z, i, c, m=2)
    """

    _ages = staticmethod(lambda options: ("ara", float(options["m"])))
    _base: Any = ARA
    _restoration = ("rho", (0, 1), (0.1, 0.5, 0.9), 0.99)

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        dist: Any = Weibull,
        m: int | float = 1,
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """:meth:`fit` on a prepared ``EventHistoryData`` with
        covariates."""
        validate_memory(m)
        return self._fit_regression(data, dist, init, m=m)

    @ambiguous_item_ids("a regression's fit(x, Z, c, n)")
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        dist: Any = Weibull,
        m: int | float = 1,
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """
        Fit the ARA model with covariates by maximum likelihood.

        Parameters
        ----------

        x, Z, i, c, n, tl
            The data, as for ``ProportionalIntensityRenewal.fit``: event
            times pooled over items, a covariate row for each (the same on
            every row of an item), the items, 1 for the end of an item's
            observation, and delayed entry (as new at entry).
        dist : object, optional
            The baseline lifetime distribution, that of an item with
            ``Z = 0``. Default is Weibull.
        m : int or float, optional
            Memory of the ARA model; a positive integer or ``numpy.inf``.
            Default is 1 (equivalent to Kijima-I).
        init : list, optional
            Initial parameters ``[rho, *dist parameters,
            *coefficients]``.

        Returns
        -------

        RenewalRegressionModel
            The fitted model.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityARA
        >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
        ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
        >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
        >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
        >>> Z = [0] * 8 + [1] * 14
        >>> model = ProportionalIntensityARA.fit(x, Z, i, c, m=2)
        """
        data = handle_xicn(x, i, c, n, tl=tl, Z=Z)
        return self._fit_from_recurrent_data(data, dist, m, init)

    @takes_unit
    def from_params(
        self,
        params: ArrayLike,
        coeffs: ArrayLike,
        rho: float,
        m: int | float = 1,
        dist: Any = Weibull,
    ) -> RenewalRegressionModel:
        """
        Build the model from given parameters, for simulation and
        prediction.

        Parameters
        ----------

        params : list
            The baseline lifetime distribution's parameters.
        coeffs : list
            The covariates' coefficients.
        rho : float
            The repair efficiency in ``[0, 1]``.
        m : int or float, optional
            Memory of the ARA model; a positive integer or ``numpy.inf``.
        dist : object, optional
            The baseline lifetime distribution. Default is Weibull.

        Returns
        -------

        RenewalRegressionModel
            The model.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityARA
        >>> model = ProportionalIntensityARA.from_params(
        ...     [10.0, 2.0], [0.7], 0.4, m=2)
        >>> model.params
        array([ 0.4, 10. ,  2. ,  0.7])
        """
        plain = self._base.from_params(params, rho, m=m, dist=dist)
        return RenewalRegressionModel(plain, checked_coefficients(coeffs))


@singleton_fitter
@refuses_fit_bayes(
    "ProportionalIntensityARI",
    NO_TARGET,
    "Use ARI.fit_bayes, the same repair without covariates, or "
    "fit and its bounds.",
)
class ProportionalIntensityARI(ProportionalRenewalFitter):
    """
    The arithmetic reduction of intensity (ARI) imperfect-repair model
    with covariates: :class:`~surpyval.recurrent.ARI` with each item's
    intensity multiplied by its covariates.

    Given its history, an item's intensity at time ``t``, after ``n``
    failures at ``T_1, ..., T_n``, is

    .. math::
        \\lambda(t \\mid Z) = e^{\\beta' Z} \\Big[\\lambda_0(t) - \\rho
        \\sum_{j=0}^{\\min(m, n) - 1} (1 - \\rho)^j
        \\lambda_0(T_{n-j})\\Big]

    with ``lambda_0`` the baseline intensity, ``baseline``, and ``Z`` its
    covariates. One more unit of a covariate multiplies the intensity of an
    item with the same failure times by ``exp(coefficient)``. The repair
    efficiency ``rho`` is the same for every item: 0 is minimal repair (a
    proportional-intensity Poisson process, ``ProportionalIntensityNHPP``)
    and 1 the most an ARI repair can do, which is not a renewal process.

    The factor multiplies the whole reduced intensity. Multiplying only the
    baseline is the same model: each reduction is a sum of the item's own
    past intensities, which carry the same factor, so it comes out of the
    bracket.

    The covariates are fixed for each item (with one that changed, the two
    readings above would differ). A model whose covariates change during an
    item's history is not offered: use ``ProportionalIntensityNHPP.fit_tvc``
    (minimal repair) or ``AndersenGill``.

    Examples
    --------
    >>> from surpyval.recurrent import ProportionalIntensityARI
    >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
    ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
    >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
    >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
    >>> Z = [0] * 8 + [1] * 14
    >>> model = ProportionalIntensityARI.fit(x, Z, i, c, m=2)
    >>> model.parameter_names
    ['rho', 'alpha', 'beta', 'coef_0']
    """

    _base: Any = ARI
    # (Minimal repair has a likelihood whatever the baseline: a start next
    # to it, so that one start always does.)
    _restoration = ("rho", (0, 1), (0.001, 0.1, 0.5, 0.9), None)
    _life_argument = "baseline"

    def _check_baseline(self, dist: Any) -> None:
        name = type(self).__name__
        validate_intensity_model(dist, name)
        if type(dist) not in _INTENSITY_ORIGINS:
            raise ValueError(
                "{}'s baseline must be CrowAMSAA, Duane, CoxLewis or HPP; "
                "got {}. Use one of these, or ARI without covariates.".format(
                    name, getattr(dist, "name", repr(dist))
                )
            )

    def _check_times(self, data: Any, dist: Any) -> None:
        validate_nhpp_data(data, dist)

    def _warn_unidentified(self, dist: Any) -> None:
        """Nothing to warn of: a constant baseline is reduced too."""

    def _plain_model(
        self, life: Any, restoration: float, **options: Any
    ) -> RenewalModel:
        return self._base._make_model(
            life.dist, life.params, restoration, options["m"]
        )

    @staticmethod
    def _initial_dist_params(data: Any, dist: Any) -> np.ndarray:
        """The baseline's own fit (minimal repair), without the
        covariates."""
        return ProportionalIntensityNHPP._baseline_start(data, dist)

    def _more_starts(
        self,
        data: Any,
        dist: Any,
        neg_ll: Callable,
        baseline: np.ndarray | None,
        missing: list,
        n_coefs: int,
    ) -> list:
        """``ARI``'s further starts, with no effect of the covariates."""
        none = np.zeros(n_coefs)
        found = self._base._more_starts(
            data,
            dist,
            lambda params: neg_ll(np.r_[params, none]),
            baseline,
            missing,
        )
        return [np.r_[start, none] for start in found]

    def create_negll_func(
        self, data: Any, dist: Any, Z: np.ndarray, **options: Any
    ) -> Callable:
        """The negative log-likelihood of ``[rho, *baseline,
        *coefficients]`` for the rows' covariates ``Z``."""
        k = 1 + len(dist.parameter_names)
        likelihood = ProportionalReducedIntensityLikelihood(
            data, dist, options["m"], Z
        )

        def negll_func(params: np.ndarray) -> float:
            return -likelihood(params[:k], params[k:])

        floor = self._search_floor(k, Z)
        # (Every baseline it takes has them.)
        terms: Any = intensity_derivatives(dist)
        if hasattr(terms, "search_floor"):
            floor[1:k] = terms.search_floor(likelihood.x)
        negll_func.search_floor = floor  # type: ignore

        def value_and_grad(params: np.ndarray) -> tuple:
            found = likelihood.value_and_grad(terms, params[:k], params[k:])
            return negated(found, negll_func, params)

        negll_func.value_and_grad = value_and_grad  # type: ignore
        return negll_func

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        baseline: Any = CrowAMSAA,
        m: int | float = 1,
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """:meth:`fit` on a prepared ``EventHistoryData`` with
        covariates."""
        validate_memory(m)
        return self._fit_regression(data, baseline, init, m=m)

    @ambiguous_item_ids("a regression's fit(x, Z, c, n)")
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        baseline: Any = CrowAMSAA,
        m: int | float = 1,
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """
        Fit the ARI model with covariates by maximum likelihood.

        Parameters
        ----------

        x, Z, i, c, n, tl
            The data, as for ``ProportionalIntensityRenewal.fit``: event
            times pooled over items, a covariate row for each (the same on
            every row of an item), the items, 1 for the end of an item's
            observation, and delayed entry (as new at entry).
        baseline : object, optional
            The baseline intensity, that of an item with ``Z = 0`` before
            its first failure: ``CrowAMSAA`` (the default), ``Duane``,
            ``CoxLewis`` or ``HPP``.
        m : int or float, optional
            Memory of the ARI model; a positive integer or ``numpy.inf``.
            Default is 1.
        init : list, optional
            Initial parameters ``[rho, *baseline parameters,
            *coefficients]``.

        Returns
        -------

        RenewalRegressionModel
            The fitted model.

        Notes
        -----
        An intensity cannot be negative. With a baseline that falls with
        time, the repairs can take off all that is left of it: the intensity
        is then 0 from there on and the item fails no more, as in ``ARI``.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityARI, CoxLewis
        >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
        ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
        >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
        >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
        >>> Z = [0] * 8 + [1] * 14
        >>> model = ProportionalIntensityARI.fit(
        ...     x, Z, i, c, baseline=CoxLewis)
        """
        # Before the data, as ``ARI.fit`` does
        self._check_baseline(baseline)
        data = handle_xicn(x, i, c, n, tl=tl, Z=Z)
        return self._fit_from_recurrent_data(data, baseline, m, init)

    @takes_unit
    def from_params(
        self,
        baseline_params: ArrayLike,
        coeffs: ArrayLike,
        rho: float,
        m: int | float = 1,
        baseline: Any = CrowAMSAA,
    ) -> RenewalRegressionModel:
        """
        Build the model from given parameters, for simulation and
        prediction.

        Parameters
        ----------

        baseline_params : list
            The baseline intensity's parameters.
        coeffs : list
            The covariates' coefficients.
        rho : float
            The repair efficiency in ``[0, 1]``.
        m : int or float, optional
            Memory of the ARI model; a positive integer or ``numpy.inf``.
        baseline : object, optional
            The baseline intensity. Default is ``CrowAMSAA``.

        Returns
        -------

        RenewalRegressionModel
            The model.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityARI
        >>> model = ProportionalIntensityARI.from_params(
        ...     [10.0, 2.0], [0.7], 0.4, m=2)
        >>> model.params
        array([ 0.4, 10. ,  2. ,  0.7])
        """
        self._check_baseline(baseline)
        plain = self._base.from_params(
            baseline_params, rho, m=m, baseline=baseline
        )
        return RenewalRegressionModel(plain, checked_coefficients(coeffs))


@singleton_fitter
@refuses_fit_bayes(
    "ProportionalIntensityG1Renewal",
    NO_TARGET,
    "Use GeneralizedRenewal.fit_bayes, another model of repair, without "
    "covariates, or fit and its bounds.",
)
class ProportionalIntensityG1Renewal(ProportionalRenewalFitter):
    """
    The G1 renewal (geometric) process with covariates:
    :class:`~surpyval.recurrent.GeneralizedOneRenewal` with a proportional
    hazard on each time between failures.

    An item's ``j``-th gap (``j = 0, 1, ...`` counts its failures so far)
    is a lifetime of the baseline ``dist`` stretched by ``(1 + q)**j``. A
    time ``x`` after its last failure its intensity is

    .. math::
        \\lambda_j(x \\mid Z) = \\frac{1}{(1 + q)^j}\\,
        h_0\\!\\left(\\frac{x}{(1 + q)^j}\\right) e^{\\beta' Z}

    with ``h_0`` the hazard of ``dist`` and ``Z`` the item's covariates.

    What a coefficient means: of two items with the same number of failures
    so far and the same time since the last one, the item with one more
    unit of the covariate has ``exp(coefficient)`` times the hazard. It is
    a hazard ratio for the gap under way. It is not the ratio of the items'
    expected numbers of failures, nor of their times between failures. With
    a Weibull baseline of shape ``k`` the covariate multiplies every gap by
    ``exp(-coefficient / k)``, so the expected number of failures by time
    ``t`` is that of the baseline item by ``t exp(coefficient / k)``.

    The trend ``q`` is the same for every item: a positive ``q`` is
    improvement, a negative one deterioration, and ``q = 0`` a renewal
    process, the proportional hazards regression of the times between
    failures (``PH(dist)``), which ``repair_test()`` tests. G1 has no
    minimal repair.

    The covariates are fixed for each item. A model whose covariates change
    during an item's history is not offered: use
    ``ProportionalIntensityNHPP.fit_tvc`` or ``AndersenGill``.

    Examples
    --------
    >>> from surpyval.recurrent import ProportionalIntensityG1Renewal
    >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
    ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
    >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
    >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
    >>> Z = [0] * 8 + [1] * 14
    >>> model = ProportionalIntensityG1Renewal.fit(x, Z, i, c)
    >>> model.parameter_names
    ['q', 'alpha', 'beta', 'coef_0']
    """

    _base: Any = GeneralizedOneRenewal
    _restoration = ("q", (-1, None), (0.0001, 1.0, 2.0), 0.0001)

    def _judge_maximum(
        self, data: Any, dist: Any, neg_ll: Callable, params: Any, *args: Any
    ) -> tuple:
        """With a Weibull, Exponential or Rayleigh baseline the model is a
        proportional hazards regression whose maximum can be proven
        (``_g1_proof``): that is the answer, and how far it can be from
        the highest is kept. (Not for a bootstrap's refits, whose estimates
        alone are used.)"""
        dist.maximum_gap = None
        if dist.runs_off is None and refusal_wanted():
            problem = G1Problem(
                data.get_interarrival_times(),
                event_positions(data.i),
                np.asarray(data.c) == 0,
                dist.dist,
                dist.Z,
            )
            at = np.asarray(params, dtype=float)
            for _ in range(2):
                gap, better = problem.settle(at, -float(neg_ll(at)))
                if gap is not None:
                    dist.maximum_gap = gap
                    return at, "verified", None
                if better is None:
                    break
                at = better
        return super()._judge_maximum(data, dist, neg_ll, params, *args)

    def _check_baseline(self, dist: Any) -> None:
        super()._check_baseline(dist)
        self._base._check_dist_eligible(dist)

    def _check_times(self, data: Any, dist: Any) -> None:
        validate_renewal_times(
            data,
            _uncounted(dist),
            type(self).__name__,
            every_gap_from_new=True,
        )

    def _warn_unidentified(self, dist: Any) -> None:
        """Nothing to warn of: an Exponential gap is stretched too."""

    def create_negll_func(  # type: ignore[override]
        self, data: Any, dist: Any, Z: np.ndarray
    ) -> Callable:
        """The negative log-likelihood of ``[q, *life, *coefficients]``
        for the rows' covariates ``Z``."""
        k = 1 + len(dist.parameter_names)
        likelihood = ProportionalGapLikelihood(data, dist, Z)

        def negll_func(params: np.ndarray) -> float:
            return -likelihood(params[:k], params[k:])

        # The times whose proportional hazards likelihood this is at a
        # given q (``RenewalFitMixin._life_data``)
        negll_func.scaled_times = likelihood.scaled_times  # type: ignore
        negll_func.search_floor = self._search_floor(k, Z)  # type: ignore
        terms = lifetime_derivatives(dist)
        if terms is not None:

            def value_and_grad(params: np.ndarray) -> tuple:
                found = likelihood.value_and_grad(
                    terms, params[:k], params[k:]
                )
                return negated(found, negll_func, params)

            negll_func.value_and_grad = value_and_grad  # type: ignore
        return negll_func

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        dist: Any = Weibull,
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """:meth:`fit` on a prepared ``EventHistoryData`` with
        covariates."""
        return self._fit_regression(data, dist, init)

    @ambiguous_item_ids("a regression's fit(x, Z, c, n)")
    @dataframe_covariates
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        dist: Any = Weibull,
        init: ArrayLike | None = None,
    ) -> RenewalRegressionModel:
        """
        Fit the G1 renewal process with covariates by maximum likelihood.

        Parameters
        ----------

        x, Z, i, c, n, tl
            The data, as for ``ProportionalIntensityRenewal.fit``: event
            times pooled over items, a covariate row for each (the same on
            every row of an item), the items, 1 for the end of an item's
            observation, and delayed entry (as new at entry).
        dist : object, optional
            The baseline lifetime distribution, that of the first gap of an
            item with ``Z = 0``: one of times of at least 0. Default is
            Weibull.
        init : list, optional
            Initial parameters ``[q, *dist parameters, *coefficients]``.

        Returns
        -------

        RenewalRegressionModel
            The fitted model.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityG1Renewal
        >>> x = [12, 25, 41, 60, 18, 33, 47, 60,
        ...      8, 15, 21, 30, 38, 49, 60, 5, 14, 24, 31, 43, 52, 60]
        >>> i = [1] * 4 + [2] * 4 + [3] * 7 + [4] * 7
        >>> c = [0, 0, 0, 1] * 2 + [0, 0, 0, 0, 0, 0, 1] * 2
        >>> Z = [0] * 8 + [1] * 14
        >>> model = ProportionalIntensityG1Renewal.fit(x, Z, i, c)
        """
        data = handle_xicn(x, i, c, n, tl=tl, Z=Z)
        return self._fit_from_recurrent_data(data, dist, init)

    @takes_unit
    def from_params(
        self,
        params: ArrayLike,
        coeffs: ArrayLike,
        q: float,
        dist: Any = Weibull,
    ) -> RenewalRegressionModel:
        """
        Build the model from given parameters, for simulation and
        prediction.

        Parameters
        ----------

        params : list
            The baseline lifetime distribution's parameters.
        coeffs : list
            The covariates' coefficients.
        q : float
            The restoration factor, above -1.
        dist : object, optional
            The baseline lifetime distribution. Default is Weibull.

        Returns
        -------

        RenewalRegressionModel
            The model.

        Examples
        --------
        >>> from surpyval.recurrent import ProportionalIntensityG1Renewal
        >>> model = ProportionalIntensityG1Renewal.from_params(
        ...     [10.0, 2.0], [0.7], 0.2)
        >>> model.params
        array([ 0.2, 10. ,  2. ,  0.7])
        """
        plain = self._base.from_params(params, q, dist=dist)
        return RenewalRegressionModel(plain, checked_coefficients(coeffs))


def checked_coefficients(coeffs: ArrayLike) -> np.ndarray:
    """``coeffs`` as a flat array: at least one, none infinite (``nan``
    is an aliased one)."""
    values = np.atleast_1d(np.asarray(coeffs, dtype=float))
    if values.ndim != 1 or values.size == 0 or np.any(np.isinf(values)):
        raise ValueError(
            "coeffs must be the covariates' coefficients, one finite "
            f"number each; got {coeffs!r}. Without covariates use "
            "GeneralizedRenewal, GeneralizedOneRenewal, ARA or ARI."
        )
    return values


#: The regression of each plain family.
_FITTERS: dict[str, Any] = {
    "GeneralizedRenewal": ProportionalIntensityRenewal,
    "ARA": ProportionalIntensityARA,
    "ARI": ProportionalIntensityARI,
    "GeneralizedOneRenewal": ProportionalIntensityG1Renewal,
}
