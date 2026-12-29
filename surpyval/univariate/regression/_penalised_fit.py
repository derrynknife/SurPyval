"""``fit_penalised`` for the parametric regression families (proportional
hazards, accelerated failure time, proportional odds): the objective, the
solver and the reasons a penalised model has no standard errors are in
:mod:`surpyval.univariate.regression._penalised`."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad as ag_grad
from autograd import hessian as ag_hessian
from scipy.optimize import OptimizeResult

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric.fitters import bounds_convert
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import penalised_entry
from surpyval.utils.no_maximum import reached, warn_unverified
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.units import takes_unit

from ._covariate_link import CovariateLink
from ._no_maximum import (
    PENALISED,
    UNPENALISED,
    baseline_start,
    refusal_wanted,
    refuse_no_maximum,
)
from ._penalised import PenalisedObjective, penalised_fit
from .parametric_regression_model import ParametricRegressionModel


def fit_parametric_penalised(
    fitter: Any,
    kind: str,
    link: CovariateLink,
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    t: npt.ArrayLike | None,
    penalizer: Any,
    l1_ratio: float,
    standardise: bool,
    tol: float,
    w: npt.ArrayLike | float | None = None,
    units: tuple[npt.NDArray, npt.NDArray] | None = None,
    penalty_groups: Any = None,
) -> ParametricRegressionModel:
    """The penalised fit of a parametric regression ``fitter`` of family
    ``kind``, whose covariates enter through ``link`` (its
    ``phi_param_map`` filled in here). With weights ``w`` the likelihood
    is the weighted one (each row's term times ``n w``, the weights
    scaled to sum to the units, ``SurpyvalData.likelihood_weights``),
    ``N`` the number of units and the standardisation weighted by ``n
    w`` the same way: the objective is ``-l_w / N_w`` plus the penalty,
    whatever the scale of ``w``. ``units``, ``(Z, n)`` with one row per
    unit (subject), gives ``N`` and the standardisation where the rows
    are not the units (the start-stop rows of ``fit_tvc_penalised``);
    ``None`` takes them over the rows."""
    from ._fit_skeleton import (
        assemble_regression_model,
        below_floats,
        canonical_order,
        check_baseline_support,
        coefficient_map,
        drop_nonfinite_covariates,
    )
    from .proportional_hazards.cox_separation import unpenalised

    data = SurpyvalData(x, c, n, t, group_and_sort=False, w=w)
    Z_arr = np.asarray(Z, dtype=float)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)
    data, Z_arr = drop_nonfinite_covariates(data, Z_arr)
    order = canonical_order(data, Z_arr)
    if np.any(order != np.arange(order.size)):
        data, Z_arr = data[order], Z_arr[order]
    data.add_covariates(Z_arr)
    check_baseline_support(fitter, data)

    p = Z_arr.shape[1]
    # The rows' weights in N and the standardisation: their counts, times
    # their sampling weights scaled to sum to the units where weighted
    row_weights = np.asarray(data.n, dtype=float)
    if data.w is not None:
        row_weights = row_weights * data.likelihood_weights
    k = fitter.k_dist
    if refusal_wanted():
        penalised = set(range(p)) - set(unpenalised(penalizer, p))
        if len(penalised) < p:
            refuse_no_maximum(
                fitter,
                kind,
                data,
                Z_arr,
                {},
                coefficient_map(Z_arr, fitter.param_map),
                True,
                None,
                penalised,
                UNPENALISED,
            )
    bounds = (*fitter.bounds, *(((None, None),) * p))
    built: dict[str, Any] = {}

    def build(scale: npt.NDArray, N: float) -> PenalisedObjective:
        # The likelihood of the covariates divided by their scale, over N.
        scaled = intervals_from_the_support(fitter, data)
        scaled.add_covariates(Z_arr / scale)
        pmap = built["pmap"] = coefficient_map(Z_arr, fitter.param_map)
        param_map = {
            **fitter.param_map,
            **{nm: j + k for nm, j in pmap.items()},
        }
        transform, inv_trans, const, _, _ = bounds_convert(
            data.x, bounds, None, param_map
        )
        built["inv_trans"], built["const"] = inv_trans, const
        from surpyval.utils.weights import few_effective_said_later

        with np.errstate(all="ignore"), few_effective_said_later():
            baseline = baseline_start(
                fitter.dist, data, refusal_wanted(), words=PENALISED
            ).params
        init = np.array([*baseline, *np.zeros(p)], dtype=float)
        init_t = np.asarray(transform(init), dtype=float)

        def objective(theta: Any) -> Any:
            return fitter.neg_ll(scaled, *inv_trans(const(theta))) / N

        gradient = ag_grad(objective)
        curvature = ag_hessian(objective)
        return PenalisedObjective(
            lambda th: float(objective(anp.asarray(th))),
            lambda th: np.asarray(gradient(anp.asarray(th)), dtype=float),
            lambda th: np.asarray(curvature(anp.asarray(th)), dtype=float),
            init_t,
        )

    Z_units, n_units = (Z_arr, row_weights) if units is None else units
    fit = penalised_fit(
        build,
        Z_units,
        n_units,
        np.arange(k, k + p),
        penalizer,
        l1_ratio,
        standardise,
        tol,
        penalty_groups,
    )
    res, scale = fit.result, fit.penalty.scale
    inv_trans, const = built["inv_trans"], built["const"]
    pmap = built["pmap"]
    params = np.array(inv_trans(const(res.x)), dtype=float)
    params[k:] = params[k:] / scale
    with np.errstate(all="ignore"):
        neg_ll = float(fitter.neg_ll(data, *params))
    if not np.isfinite(neg_ll):
        raise ValueError(
            "The penalised fit did not reach a finite likelihood; check "
            "the data, or use a larger `penalizer`."
        )
    link.phi_param_map = pmap
    model = assemble_regression_model(
        fitter,
        kind,
        link,
        data,
        OptimizeResult(x=res.x, fun=res.fun, success=res.verified),
        params,
        bounds,
        pmap,
        {},
        neg_ll=neg_ll,
    )
    model.penalty = fit.penalty
    reason = below_floats(fitter, data, params)
    passed = res.verified and reason is None
    model.maximum = reached(passed)
    if not passed:
        warn_unverified("The penalised fit", reason)
    return model


def intervals_from_the_support(fitter: Any, data: SurpyvalData) -> Any:
    """A copy of ``data`` for the penalised objective, with each interval
    that starts at (or below) the lower end of the baseline's support
    written as the left-censored row it is: ``F(xr) - F(lower)`` is
    ``F(xr)``, and each left truncation at (or below) that end written as
    none: ``1 - F(lower)`` is 1. The likelihood is the same, but its
    second derivatives at ``F(0)`` of a Weibull are ``0 * log(0)**2``,
    nan, and the solver's Newton steps and its check of the maximum need
    the Hessian (a delayed entry ``tl = 0`` left every such fit
    "unverified")."""
    lower = float(fitter.dist.support[0])
    c = np.asarray(data.c)
    x = np.asarray(data.x, dtype=float)
    t = np.asarray(data.t, dtype=float)
    from_lower = np.zeros(c.shape, dtype=bool)
    entry_at_lower = np.zeros(c.shape, dtype=bool)
    if np.isfinite(lower):
        if x.ndim == 2:
            from_lower = (c == 2) & (x[:, 0] <= lower)
        entry_at_lower = np.isfinite(t[:, 0]) & (t[:, 0] <= lower)
    if not (from_lower.any() or entry_at_lower.any()):
        return copy.copy(data)
    if from_lower.any():
        x = x.copy()
        x[from_lower, 0] = x[from_lower, 1]
        c = np.where(from_lower, -1, c)
    if entry_at_lower.any():
        t = t.copy()
        t[entry_at_lower, 0] = -np.inf
    return SurpyvalData(x, c, data.n, t, group_and_sort=False, w=data.w)


class PenalisedFitMixin:
    """``fit_penalised`` for a parametric regression fitter; the family
    sets ``_penalised_kind`` and, where its covariate link is not
    ``exp(beta'Z)`` under the name ``NAME_EXP``, ``_penalised_link``."""

    _penalised_kind: str

    def _penalised_link(self) -> CovariateLink:
        from ._fit_skeleton import LogLinearPhi

        return LogLinearPhi(LogLinearPhi.NAME_EXP, {})

    fit_penalised = penalised_entry(
        "_fit_penalised",
        "call fit(..., penalizer=...); its default was penalizer=0.1",
    )

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def _fit_penalised(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        tol: float = 1e-10,
        w: npt.ArrayLike | float | None = None,
        penalty_groups: Any = None,
    ) -> ParametricRegressionModel:
        """
        Fit the model with a ridge, lasso or elastic-net penalty on the
        covariate coefficients (the baseline distribution's parameters
        are not penalised): for many covariates, or correlated ones.

        The fit minimises the negative log-likelihood divided by the
        number of units ``N`` (the sum of ``n``) plus

        .. math::
            \\sum_j \\lambda_j \\left( \\frac{1 - a}{2} b_j^2
            + a |b_j| \\right),

        with :math:`\\lambda_j` the ``penalizer`` and :math:`a` the
        ``l1_ratio``, as lifelines' ``penalizer`` and ``l1_ratio`` and
        glmnet's ``lambda`` and ``alpha``. A lasso or elastic-net penalty
        sets some coefficients exactly to 0: the L1 part is minimised
        exactly (each coefficient the difference of two non-negative
        parts, by L-BFGS-B, then Newton steps on those not at 0 with the
        optimality conditions of those at 0 checked), not smoothed.
        ``model.maximum`` is ``"not proven"`` when those conditions hold.

        Every kind of censoring and truncation of :meth:`fit` is taken:
        left, right and interval censoring, and truncation on the left,
        the right or both. ``N`` counts the rows, weighted by ``n`` (and
        by the weights ``w``, if given).
        The model predicts as any fitted model does, but has no
        covariance, standard errors, confidence bounds or p-values:
        penalised estimates are biased towards 0 by design, and
        intervals from the penalised curvature would not have their
        stated coverage; those calls raise an error that says so (its
        ``summary()`` shows them as ``nan``).

        Parameters
        ----------
        x, Z, c, n, t, tl, tr : array_like
            As for :meth:`fit`.
        penalizer : float or array_like, optional
            :math:`\\lambda`: one value, or one per column of ``Z`` (0
            leaves a coefficient unpenalised). Default 0.1.
        l1_ratio : float, optional
            :math:`a`, from 0 (ridge, the default) to 1 (lasso).
        standardise : bool, optional
            ``True`` (the default) penalises the coefficients of the
            covariates divided by their standard deviations
            (count-weighted, divisor ``N``, as glmnet), so the penalty
            does not depend on their units; the coefficients are reported
            on the covariates' own scale either way. The divisor is
            ``N``, not ``N - 1`` (lifelines'), because the objective is
            glmnet's, the mean negative log-likelihood plus the penalty;
            lifelines' standard deviations are larger by
            :math:`\\sqrt{N / (N - 1)}` (0.5% at ``N = 100``, 5% at ``N =
            10``), so its penalty is that much stronger. To reproduce a
            lifelines fit, divide the covariates by their ``ddof=1``
            standard deviations yourself and pass ``standardise=False``.
        tol : float, optional
            The optimality tolerance on the gradient of the objective.
        w : array_like, optional
            Sampling, propensity or censoring weights, one positive
            number per row (or one for every row). Each row's term in
            the log-likelihood is multiplied by ``n * w``, ``N`` is
            :math:`N_w = \\sum n w` and the standardisation weights the
            rows by ``n * w`` (divisor :math:`N_w`, glmnet's
            ``weights``), so ``w`` and ``c * w`` give the same fit.
            Whole-number weights give the fit of the rows repeated
            (counts ``n``). As every penalised fit, a weighted one has no
            standard errors or bounds, and its ``aic`` and ``bic`` are
            refused, as for every weighted fit.
        penalty_groups : array_like or dict, optional
            Groups of columns that enter or leave together: see
            ``penalty_groups`` of :meth:`fit`, and
            :mod:`~surpyval.univariate.regression._group_penalty`.

        Returns
        -------
        ParametricRegressionModel
            The fitted model, with ``penalty`` recording the
            ``penalizer`` (per column), ``l1_ratio``, ``standardise`` and
            the columns' ``scale``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullAFT
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(200, 5))
        >>> x = 10 * rng.weibull(2, 200) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullAFT.fit(x, Z, penalizer=0.05, l1_ratio=1)
        >>> model.params[2:].round(3)
        array([ 0.446, -0.035, -0.007,  0.   ,  0.   ])
        """
        from .regression_data import truncation_window

        t = truncation_window(x, t, tl, tr)
        return fit_parametric_penalised(
            self,
            self._penalised_kind,
            self._penalised_link(),
            x,
            Z,
            c,
            n,
            t,
            penalizer,
            l1_ratio,
            standardise,
            tol,
            w,
            penalty_groups=penalty_groups,
        )
