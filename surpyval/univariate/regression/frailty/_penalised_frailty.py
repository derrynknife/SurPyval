"""The penalised shared-frailty fit, ``FrailtyFitter.fit_penalised`` (see
:mod:`surpyval.univariate.regression._penalised` for the objective, the
solver and why a penalised model has no standard errors).

The search is on the parameters the unpenalised fit searches (the
baseline's on their unconstrained scales, the coefficients, and
``log theta``). ``theta = 0``, the model without a shared frailty, is at
``log theta = -inf``, which no search reaches: where the search heads
there, the fit is also made with ``theta`` held at 0 (the penalised
proportional hazards fit of the same baseline), and the smaller penalised
objective is kept. At ``theta = 0`` the optimality conditions are those
of the coefficients and the baseline, with the objective not falling as
``theta`` leaves 0 (a bound's condition: the derivative in ``theta`` at
least 0).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad as ag_grad
from autograd import hessian as ag_hessian

import surpyval.utils.boxed_numpy as anp
from surpyval.utils.covariates import coefficient_names, in_age_units
from surpyval.utils.no_maximum import reached, warn_unverified
from surpyval.utils.no_maximum_proof import rows_of
from surpyval.utils.surpyval_data import SurpyvalData

from .._aliasing import fit_columns
from .._fit_skeleton import check_baseline_support, origin_entry
from .._no_maximum import (
    FRAILTY,
    UNPENALISED,
    baseline_start,
    refusal_wanted,
    refuse_separated,
)
from .._penalised import PenalisedObjective, Penalty, penalised_fit
from ..kinds import PROPORTIONAL_HAZARD
from ..proportional_hazards.cox_separation import unpenalised
from ._entry_interval import warn_ran_off
from .frailty_fitter import _AUTOGRAD, GroupedRows, _make_transforms
from .frailty_model import FrailtyModel

#: Below this the search is taken to head for ``theta = 0``, and the fit
#: with ``theta`` held there is made too (whichever is smaller is kept).
_NEAR_ZERO = 1e-3

#: How far ``theta`` leaves 0 for the check that the objective does not
#: fall there (its natural unit being 1), as the unpenalised fit's check.
_STEP_OFF_ZERO = 1e-6


def fit_frailty_penalised(
    fitter: Any,
    rows: GroupedRows,
    penalizer: Any,
    l1_ratio: Any,
    standardise: Any,
    tol: float,
) -> FrailtyModel:
    """:meth:`FrailtyFitter.fit_penalised`."""
    Zm, c, w, labels = rows.Z, rows.c, rows.w, rows.labels
    assert Zm is not None
    check_baseline_support(fitter, rows.surpyval_data())
    data = rows.fit_data(Zm, fitter.dist.support, fitter.family)
    k = fitter.k_dist
    p = Zm.shape[1]
    coefs = coefficient_names(
        p, fit_columns(), [*fitter.dist.parameter_names, "theta"]
    )
    free = unpenalised(penalizer, p)
    if free.size and refusal_wanted():
        # As FrailtyFitter.fit, of the coefficients the penalty leaves alone
        begins = fitter.dist.support[0]
        refuse_separated(
            rows_of(*rows.ends(begins), Zm[:, free], w, start=begins),
            origin_entry(PROPORTIONAL_HAZARD, fitter.dist) is not None,
            [coefs[j] for j in free],
            UNPENALISED,
        )
    to_search, from_search = _make_transforms(fitter.dist, k)
    # A Gompertz's shape is searched in the ages' unit (#2374)
    unit = in_age_units(np.ones(k + p + 1), fitter.dist, range(k), rows.x)

    def to_nat(u: Any, p: int, ops: Any = None) -> Any:
        return from_search(u * unit, p, ops)

    alone = SurpyvalData(rows.x, c, w, rows.truncation(), group_and_sort=True)
    found = baseline_start(fitter.dist, alone, refusal_wanted(), words=FRAILTY)
    base = np.asarray(found.params, dtype=float)
    start = to_search(np.concatenate([base, np.zeros(p), [0.5]]), p) / unit
    index = np.arange(k, k + p)

    def neg_ll(Zs: npt.NDArray, nat: Any) -> Any:
        return fitter._neg_ll_of(nat, {**data, "Z": Zs}, p, _AUTOGRAD)

    def builder(fun: Any, first: npt.NDArray) -> Any:
        # penalised_fit's builder of the objective fun, started at first
        def build(scale: npt.NDArray, N: float) -> PenalisedObjective:
            Zs = Zm / scale

            def f(u: Any) -> Any:
                return fun(Zs, u) / N

            gradient, curvature = ag_grad(f), ag_hessian(f)
            return PenalisedObjective(
                lambda u: float(f(anp.asarray(u))),
                lambda u: np.asarray(gradient(anp.asarray(u)), dtype=float),
                lambda u: np.asarray(curvature(anp.asarray(u)), dtype=float),
                first,
            )

        return build

    def interior(Zs: npt.NDArray, u: Any) -> Any:
        return neg_ll(Zs, to_nat(u, p, _AUTOGRAD))

    def at_zero(Zs: npt.NDArray, u: Any) -> Any:
        # theta held at 0 (the group terms are then -H exactly, the
        # proportional hazards likelihood)
        nat = to_nat(anp.concatenate([u, anp.zeros(1)]), p, _AUTOGRAD)
        return neg_ll(Zs, anp.concatenate([nat[:-1], anp.zeros(1)]))

    options = (penalizer, l1_ratio, standardise, tol)
    with np.errstate(all="ignore"):
        fit = penalised_fit(builder(interior, start), Zm, w, index, *options)
    res, penalty = fit.result, fit.penalty
    u_hat = np.asarray(res.x, dtype=float)
    theta = float(np.exp(u_hat[-1]))
    verified = bool(res.verified)
    if theta < _NEAR_ZERO or not verified:
        with np.errstate(all="ignore"):
            edge = penalised_fit(
                builder(at_zero, u_hat[:-1]), Zm, w, index, *options
            )
        slack = 1e-12 * max(1.0, abs(float(res.fun)))
        if np.isfinite(edge.result.fun) and (
            edge.result.fun <= res.fun + slack or not np.isfinite(res.fun)
        ):
            u_edge = np.asarray(edge.result.x, dtype=float)
            scale = edge.penalty.scale
            N = float(np.sum(w))
            here = float(at_zero(Zm / scale, u_edge)) / N
            off = float(
                interior(
                    Zm / scale,
                    np.concatenate([u_edge, [np.log(_STEP_OFF_ZERO)]]),
                )
            )
            # The objective must not fall as theta leaves 0.
            rises = off / N >= here - 1e-12 * max(1.0, abs(here))
            res = edge.result
            u_hat = np.concatenate([u_edge, [-np.inf]])
            theta = 0.0
            verified = bool(res.verified and rises)
            # theta, held at 0, is counted as the unpenalised fit counts
            # it: one parameter.
            penalty = Penalty(
                edge.penalty.penalizer,
                edge.penalty.l1_ratio,
                edge.penalty.standardise,
                scale,
                edge.penalty.effective_df + 1.0,
            )
    scale = penalty.scale
    nat = np.asarray(to_nat(np.r_[u_hat[:-1], 0.0], p), dtype=float)
    dist_params = nat[:k]
    beta = nat[k : k + p] / scale
    params = np.concatenate([dist_params, beta, [theta]])
    neg_ll_value = float(fitter._neg_ll_of(params, data, p))
    # (the coefficients, and so the penalty, as they are)
    off = fitter._ran_off(
        lambda u: interior(Zm / scale, u),
        np.maximum(u_hat, np.r_[np.full(k + p, -np.inf), np.log(1e-12)]),
        params,
        data,
        p,
    )
    if off is not None:
        warn_ran_off(off)
    elif not verified:
        warn_unverified("The penalised frailty fit")

    n_groups = labels.shape[0]
    post = fitter._posterior_frailties(params, data, p)

    model = FrailtyModel()
    model.family = fitter.family
    model.dist = fitter.dist
    model.dist_params = np.asarray(dist_params, float)
    model.beta = np.asarray(beta, float)
    model.theta = theta
    model.k_dist = k
    model.group_labels = list(labels)
    model.frailties = {str(lab): float(v) for lab, v in zip(labels, post)}
    model._covariance = None
    model.parameter_names = [*fitter.dist.parameter_names, *coefs, "theta"]
    model.k = len(model.parameter_names)
    model.n_obs = c.shape[0]
    model.n_events = int((c != 1).sum())
    model.n_events_weighted = float(w[c != 1].sum())
    model.n_obs_weighted = float(w.sum())
    model.n_groups = n_groups
    model._neg_ll = neg_ll_value
    model.maximum = (
        "no finite maximum" if off is not None else reached(verified)
    )
    model.penalty = penalty
    model._fit_data = data
    model.entry_selects = rows.entry_selects
    return model
