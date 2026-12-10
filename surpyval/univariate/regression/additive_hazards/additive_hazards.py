"""
Lin & Ying (1994) semi-parametric additive hazards model.

The model puts the covariates on the *hazard* scale additively, rather than
multiplicatively as Cox's proportional hazards does:

.. math::
    \\lambda(t \\mid Z) = \\lambda_0(t) + \\beta' Z

so ``beta_j`` is the change in the absolute hazard (a risk *difference*) per
unit of covariate ``j``, constant over time. The baseline hazard
``lambda_0(t)`` is left completely unspecified (semi-parametric).

Unlike Cox PH, the coefficient estimator is **closed form** -- no iterative
optimisation and no convergence concerns. Writing ``Ybar(t)`` for the
covariate mean over the risk set at time ``t``, Lin & Ying's estimating
equation solves to

.. math::
    \\hat\\beta = A^{-1} b, \\quad
    A = \\sum_i \\int_0^\\tau Y_i(t)\\,\\{Z_i - \\bar Z(t)\\}^{\\otimes 2}
    \\,dt, \\quad
    b = \\sum_i \\int_0^\\tau \\{Z_i - \\bar Z(t)\\}\\,dN_i(t)

where ``Y_i`` is the at-risk indicator and ``N_i`` the event counting
process. Both ``A`` (a time integral over the risk sets) and ``b`` (a sum
over the event times) are accumulated in closed form, and the variance comes
from the Lin & Ying sandwich ``A^{-1} B A^{-1}`` with
``B = sum_i int {Z_i - Zbar}^{2} dN_i``.

A caveat inherent to the model (not this implementation): an additive hazard
can go negative when ``beta'Z`` is sufficiently negative, so the fitted
cumulative hazard need not be monotone and the implied survival can exceed 1.
This is a known property of additive-hazards models; the raw estimates are
returned without clamping.

Reference
---------
Lin, D. Y. and Ying, Z. (1994), "Semiparametric analysis of the additive
risk model", Biometrika 81, 61-71.
"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
)
from surpyval.utils.dataframe import check_columns
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import safe_inv
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import no_covariance_error

from .._aliasing import aliased_columns, constant_columns, expand, warn_aliased
from .._concordance import ConcordanceMixin
from .._penalised import PenalisedModelMixin
from .._prediction import (
    STEP_QF_TOL,
    ConditionalSurvivalMixin,
    paired_probabilities,
    quantiles_by_inversion,
)
from .._summary import coefficient_names, coefficient_table
from ..life_at import (
    AtCovariatesMixin,
    checked_params,
    draws_by_quantile,
    rebuilt,
)
from ..regression_data import (
    FrameDesign,
    LinearPredictorMixin,
    NoLikelihoodMixin,
    prepare_Z,
    restore_covariate_meta,
    semi_parametric_inputs,
    serialise_covariate_meta,
)

if TYPE_CHECKING:
    import pandas as pd


def _validate(
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    x_arr, c_arr, n_arr, _, Z_arr = semi_parametric_inputs(
        x,
        Z,
        c,
        n,
        censoring=(
            "The additive hazards model supports only observed (c=0) and "
            "right-censored (c=1) data."
        ),
    )
    if np.any(x_arr < 0):
        # The estimating equations integrate over the risk sets from time
        # 0; a negative time fed a negative width into that integral.
        raise ValueError(
            "The additive hazards model integrates the hazard from time 0; "
            "all times must be non-negative."
        )
    if not np.any(c_arr == 0):
        raise ValueError(
            "The additive hazards model needs at least one event (c=0); "
            "with every observation censored the coefficients are not "
            "estimable."
        )
    return x_arr, c_arr, n_arr, Z_arr


def _aliased(
    A: npt.NDArray, Z: npt.NDArray, n: npt.NDArray, x: npt.NDArray
) -> npt.NDArray:
    """The columns whose coefficients the data cannot determine (#476),
    to be aliased (see :mod:`surpyval.univariate.regression._aliasing`).

    ``A`` is the integrated risk-set covariate scatter, singular in the
    direction of a column that does not vary within the risk sets beyond
    a combination of the others: a constant column (the baseline hazard
    absorbs it, as Cox's does), a single observation, or collinear
    columns. The yardstick of a column's scatter is what ``A`` would hold
    if every risk set had the data's spread: its exposure-weighted
    variance times the exposure ``sum(n * x)``. (Such a design was
    refused with a ``ValueError``, and before that the pseudo-inverse
    returned ``beta = 0`` without a word.)
    """
    exposure = n * x
    total = exposure.sum()
    if not total > 0:
        return np.arange(Z.shape[1])
    Zc = Z - (exposure @ Z) / total
    spread = exposure @ Zc**2
    return aliased_columns(A, Z.shape[0], constant_columns(Z), spread)


class _Sums(NamedTuple):
    """The risk-set sums of Lin and Ying's estimating equations: the
    distinct exit times and each row's place among them, the number at
    risk ``S0`` and the risk-set covariate means ``Zbar`` at each, the
    widths of the intervals between them, ``A`` and ``b`` (the estimate
    solves ``A beta = b``), and the events, per row and per time."""

    unique_x: npt.NDArray
    bucket: npt.NDArray
    S0: npt.NDArray
    Zbar: npt.NDArray
    widths: npt.NDArray
    A: npt.NDArray
    b: npt.NDArray
    w_event: npt.NDArray
    d_at: npt.NDArray


def _estimating_equations(
    x: npt.NDArray, c: npt.NDArray, n: npt.NDArray, Z: npt.NDArray
) -> _Sums:
    """The sums of Lin and Ying's estimating equations on the checked
    rows (:func:`_validate`)."""
    p = Z.shape[1]
    # Group observations by their exit time. The risk-set sums S0/S1/S2
    # at each unique time are reverse cumulative sums of the per-time
    # totals (all subjects with exit time >= u_j are at risk at u_j).
    unique_x = np.unique(x)
    m = unique_x.size
    bucket = np.searchsorted(unique_x, x)

    nZ = n[:, None] * Z
    nZZ = n[:, None, None] * (Z[:, :, None] * Z[:, None, :])

    S0_at = np.bincount(bucket, weights=n, minlength=m)
    S1_at = np.zeros((m, p))
    np.add.at(S1_at, bucket, nZ)
    S2_at = np.zeros((m, p, p))
    np.add.at(S2_at, bucket, nZZ)

    S0 = np.cumsum(S0_at[::-1])[::-1]
    S1 = np.cumsum(S1_at[::-1], axis=0)[::-1]
    S2 = np.cumsum(S2_at[::-1], axis=0)[::-1]
    Zbar = S1 / S0[:, None]

    # A = integral over t of V(t) dt, with V(t) the risk-set covariate
    # scatter about its mean. V and the risk set are constant on each
    # interval (u_{j-1}, u_j], so the integral is a width-weighted sum
    # (lower limit 0).
    widths = np.diff(np.concatenate([[0.0], unique_x]))
    V = S2 - (S1[:, :, None] * S1[:, None, :]) / S0[:, None, None]
    A = (V * widths[:, None, None]).sum(axis=0)

    # b = sum over events of (Z_event - Zbar(t_event)); events aggregated
    # per unique time so ties share one Zbar.
    is_event = c == 0
    w_event = n * is_event
    d_at = np.bincount(bucket, weights=w_event, minlength=m)
    E1_at = np.zeros((m, p))
    np.add.at(E1_at, bucket, w_event[:, None] * Z)
    b = (E1_at - d_at[:, None] * Zbar).sum(axis=0)
    return _Sums(unique_x, bucket, S0, Zbar, widths, A, b, w_event, d_at)


def _baseline(
    sums: _Sums, kept: npt.NDArray, beta_k: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The baseline at the coefficients ``beta_k`` (of the columns
    ``kept``): its increments ``d / S0``, the cumulative hazard ``H0`` on
    the grid of exit times and the covariate-mean drift there."""
    # Baseline cumulative hazard on the event-time grid: the Breslow-type
    # step sum minus the accumulated covariate-mean drift.
    with np.errstate(invalid="ignore", divide="ignore"):
        dLambda = np.where(sums.S0 > 0, sums.d_at / sums.S0, 0.0)
    Lambda = np.cumsum(dLambda)
    G = np.cumsum(sums.Zbar[:, kept] * sums.widths[:, None], axis=0)
    H0 = Lambda - G @ beta_k
    # The covariate-mean drift beta'Zbar(t) is a rate, constant on each
    # interval (u_{j-1}, u_j] of the risk-set grid; Hf integrates it
    # continuously between grid times. Reading H0 as a step (the drift
    # accrued only at the grid times) made predictions between event
    # times depend on how the covariates were centred.
    drift = sums.Zbar[:, kept] @ beta_k
    return dLambda, H0, drift


class AdditiveHazardsModel(
    ParameterBoundsMixin,
    PenalisedModelMixin,
    AtCovariatesMixin,
    ConditionalSurvivalMixin,
    NoLikelihoodMixin,
    LinearPredictorMixin,
    ConcordanceMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    """
    A fitted Lin & Ying additive hazards model, returned by
    :meth:`AdditiveHazards.fit`.

    The covariate effect is additive on the hazard, so the prediction
    methods use ``h(t | Z) = h0(t) + beta'Z`` and the cumulative
    ``H(t | Z) = H0(t) + t * beta'Z``.

    Examples
    --------
    On the Rossi recidivism data each coefficient is an excess hazard of
    arrest per week, per unit of the covariate:

    >>> from surpyval import AdditiveHazards
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> x, c = df["week"].values, 1 - df["arrest"].values
    >>> Z = df[["fin", "age", "prio"]].values
    >>> model = AdditiveHazards.fit(x, Z, c=c)
    >>> model.beta.round(4)
    array([-0.002 , -0.0003,  0.0007])
    >>> model.p_values.round(4)
    array([0.0725, 0.0004, 0.0083])
    >>> model.sf([20, 52], [1, 25, 3]).round(4)
    array([0.9269, 0.7725])
    """

    # Populated by ``fit`` / ``fit_from_df``.
    feature_names: list[str] | None = None
    #: Covariates of the wrong width are refused by name (#657).
    _CHECKS_WIDTH = True
    formula: str | None = None
    _model_spec: object = None

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: each covariate's
        column (a formula, ``fit_from_df`` or a DataFrame ``Z``), else
        ``coef_0``, ``coef_1``, ... (#614), as in the parametric
        regression models."""
        return coefficient_names(self, len(self.params))

    # Fitted quantities set by ``AdditiveHazards.fit``.
    beta: npt.NDArray
    params: npt.NDArray
    #: The coefficients' covariance, ``covariance()`` (#605).
    _covariance: npt.NDArray | None
    #: The coefficients' standard errors, ``standard_errors()``.
    _se: npt.NDArray
    p_values: npt.NDArray
    x: npt.NDArray
    h0: npt.NDArray
    H0: npt.NDArray
    #: ``beta'Zbar(t)`` on each interval ``(x[j-1], x[j]]`` of the grid (the
    #: last value is held beyond it). ``None`` on a model restored from a
    #: dict written before it was stored; ``Hf`` then reads ``H0`` as a step.
    drift: npt.NDArray | None = None
    _A: npt.NDArray
    _b: npt.NDArray
    #: The rows fitted ``(x, c, n, Z)``, for ``concordance``; not saved.
    _fit_data: tuple | None = None
    #: Lin and Ying's estimator solves its estimating equations, a linear
    #: system, rather than maximising a likelihood: ``"not applicable"``
    #: (one of ``MAXIMUM_STATES``, ``surpyval.utils.no_maximum``).
    maximum: str = "not applicable"
    #: The family (``"Additive Hazards"``) and ``"Semi-Parametric"``, which the
    #: printout shows and ``to_dict`` stores.
    kind: str
    parameterization: str
    #: The unit of time a penalised fit (``fit_penalised``) penalised the
    #: coefficients in: the count-weighted mean follow-up. ``None`` for the
    #: unpenalised fit.
    time_scale: float | None = None

    def __init__(self) -> None:
        self.kind = "Additive Hazards"
        self.parameterization = "Semi-Parametric"

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        Z_arr = np.asarray(self._prepare_Z(Z), dtype=float)
        return Z_arr.reshape(x.size, -1) @ self._coef()

    def _concordance_data(self) -> tuple | None:
        return getattr(self, "_fit_data", None)

    _ALIASED_WHY = (
        "a constant column, which the baseline hazard absorbs, or a "
        "linear combination of the others"
    )
    _ALIASED_ALSO = ", as are their standard errors and p-values"
    _NO_LIKELIHOOD_WHY = (
        "Lin and Ying's estimator solves linear estimating equations; "
        "there is no likelihood to maximise"
    )

    def _prepare_Z(self, Z: npt.ArrayLike | pd.DataFrame) -> npt.NDArray:
        # One row per prediction, as the model's functions index it: a
        # 1-D Z of a one-covariate model is one value per row (#657), as
        # for the other models (it was read as one row of that width).
        return covariate_rows(
            super()._prepare_Z(Z), np.asarray(self.beta).shape[0]
        )

    def __repr__(self) -> str:
        out = (
            "Semi-Parametric Regression SurPyval Model"
            + "\n========================================="
            + "\nType                : Additive Hazards"
            + "\nKind                : Lin-Ying"
            + "\nParameterization    : Semi-Parametric"
            + "\nParameters          :\n"
        )
        for name, p in zip(self.parameter_names, self.beta):
            out += f"   {name}  :  {p}\n"
        if self.penalty is not None:
            out += self._penalty_printout().lstrip("\n") + "\n"
        return out

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise this fitted Lin-Ying additive-hazards model to a plain,
        JSON-serialisable dict.

        The baseline is nonparametric, so what is stored is the coefficients
        ``beta`` and the fitted baseline step arrays (event times ``x`` and the
        baseline hazard ``h0`` / cumulative hazard ``H0``), along with the
        parameter covariance so the restored model can still report standard
        errors. Everything needed for ``hf``/``Hf``/``sf``/``ff``/``df`` (and
        ``se``/``cov``) round-trips exactly. The internal estimating-equation
        matrices (``_A``, ``_b``) are not stored.

        See Also
        --------
        from_dict, to_json, from_json
        """
        out: dict[str, Any] = {
            "model": "AdditiveHazardsModel",
            "beta": np.asarray(self.beta, dtype=float).tolist(),
            "params": np.asarray(self.params, dtype=float).tolist(),
            "x": np.asarray(self.x, dtype=float).tolist(),
            "h0": np.asarray(self.h0, dtype=float).tolist(),
            "H0": np.asarray(self.H0, dtype=float).tolist(),
            # The key every model's dict stores it under (#605).
            "covariance": self._stored_covariance().tolist(),
            "se": np.asarray(self._se, dtype=float).tolist(),
        }
        if getattr(self, "p_values", None) is not None:
            out["p_values"] = np.asarray(self.p_values, dtype=float).tolist()
        if self.drift is not None:
            out["drift"] = np.asarray(self.drift, dtype=float).tolist()
        out.update(self._penalty_entry())
        if self.time_scale is not None:
            out["time_scale"] = float(self.time_scale)
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    def _stored_covariance(self) -> npt.NDArray:
        """The covariance :meth:`to_dict` stores: ``nan`` for a model
        built with :meth:`with_params`, which has none."""
        if self._covariance is None:
            p = np.asarray(self.beta).shape[0]
            return np.full((p, p), np.nan)
        return np.asarray(self._covariance, dtype=float)

    @classmethod
    def from_dict(cls, model_dict: dict) -> AdditiveHazardsModel:
        """
        Rebuild a Lin-Ying additive-hazards model from a :meth:`to_dict`
        dictionary.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(
            model_dict, "AdditiveHazardsModel", "an additive-hazards model"
        )
        out = cls()
        out.beta = np.array(model_dict["beta"], dtype=float)
        out.params = np.array(model_dict["params"], dtype=float)
        out.x = np.array(model_dict["x"], dtype=float)
        out.h0 = np.array(model_dict["h0"], dtype=float)
        out.H0 = np.array(model_dict["H0"], dtype=float)
        # "cov" is the key of a dict written before v0.23.
        out._covariance = np.array(
            model_dict.get("covariance", model_dict.get("cov")), dtype=float
        )
        out._se = np.array(model_dict["se"], dtype=float)
        if "p_values" in model_dict:
            out.p_values = np.array(model_dict["p_values"], dtype=float)
        if "drift" in model_dict:
            out.drift = np.array(model_dict["drift"], dtype=float)
        out._restore_penalty(model_dict)
        if "time_scale" in model_dict:
            out.time_scale = float(model_dict["time_scale"])
        restore_covariate_meta(out, model_dict)
        return out

    def _h0_at(self, x: npt.NDArray) -> npt.NDArray:
        # Right-continuous step lookup of the baseline (cumulative) hazard at
        # each time in ``x``; zero before the first event time.
        idx = np.searchsorted(self.x, x, side="right") - 1
        return idx

    def _h0_rate(
        self, x: npt.NDArray, bandwidth: float | None = None
    ) -> npt.NDArray:
        # Kernel-smoothed (Ramlau-Hansen) baseline hazard *rate* from the
        # increments of the corrected baseline cumulative hazard H0 (the
        # raw self.h0 = d/S0 jumps include the covariate-mean drift and
        # are dimensionless besides -- adding such a jump to the rate
        # beta'Z was dimensionally incoherent and asymptotically dropped
        # the baseline from hf/df entirely, #277).
        if bandwidth is None:
            spread = float(np.std(self.x)) if self.x.size > 1 else 0.0
            scale = max(abs(float(np.mean(self.x))), 1.0)
            if spread <= 1e-8 * scale:
                # All event times (nearly) coincident relative to the time
                # scale: the normal-reference rule collapses to the floor
                # and hf returns Dirac spikes; fall back to a bandwidth on
                # the scale of the times themselves (#289).
                spread = scale
            bandwidth = max(
                1.06 * spread * max(self.x.size, 2) ** (-1 / 5), 1e-12
            )
        dH0 = np.diff(np.concatenate([[0.0], self.H0]))
        u = (x[:, None] - self.x[None, :]) / bandwidth
        kern = np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u**2), 0.0)
        return (kern * dH0[None, :]).sum(axis=1) / bandwidth

    def _baseline_H(self, x: npt.NDArray) -> npt.NDArray:
        """The baseline ``H0`` at ``x`` (at most the last grid time): the
        step at the last grid time at or before ``x``, less the drift
        accrued since."""
        idx = self._h0_at(x)
        last = self.x.size - 1
        H0 = np.where(idx < 0, 0.0, self.H0[np.clip(idx, 0, last)])
        if self.drift is not None:
            # The drift accrued since the last grid time at or before x, at
            # the rate of the interval x lies in (the last one beyond the
            # grid).
            since = x - np.where(idx < 0, 0.0, self.x[np.clip(idx, 0, last)])
            H0 = H0 - since * self.drift[np.clip(idx + 1, 0, last)]
        return H0

    def _cumulative_hazard(
        self, x: npt.NDArray, Z: npt.ArrayLike | pd.DataFrame
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``(H*, H)`` at the times ``x``: the Lin-Ying estimate
        ``H(x | Z) = H0(x) + x beta'Z`` and its running maximum from time
        0, ``H*(x) = max(0, max_{0 <= s <= x} H(s | Z))``, the cumulative
        hazard the model predicts with (#376)."""
        rows = self._prepare_Z(Z)
        # Rows and times paired, as for the other models (#488, #657)
        check_paired_rows(x.size, rows.shape[0], grid=False)
        bz = np.broadcast_to(
            np.asarray(rows @ self._coef(), dtype=float), x.shape
        )
        # Past the last observed time there is no risk set: hold (#400).
        x_held = np.where(x > self.x[-1], self.x[-1], x)
        # H(t | Z) = H0(t) + integral_0^t beta'Z ds = H0(t) + t * beta'Z.
        H = self._baseline_H(x_held) + x_held * bz
        # H is linear between the grid times and jumps up (by d / S0) at
        # them, so its maximum over [0, x] is at x or at a grid time at or
        # before x, from the left or the right. Both have the slope x_j in
        # beta'Z, so the larger of the two baseline values is kept.
        grid = self.x
        before = np.concatenate([[0.0], grid[:-1]])
        left = self._baseline_H(before) - (grid - before) * (
            self.drift if self.drift is not None else 0.0
        )
        top = np.maximum(self.H0, left)
        idx = self._h0_at(x_held)
        running = np.full(x.shape, -np.inf)
        values, which = np.unique(bz, return_inverse=True)
        which = np.ravel(which)
        for k, value in enumerate(values):
            at = np.flatnonzero((which == k) & (idx >= 0))
            peaks = np.maximum.accumulate(top + grid * value)
            running[at] = peaks[idx[at]]
        H_star = np.maximum(np.maximum(running, H), 0.0)
        # Nothing happens before time 0, where the covariate effect starts
        # (a missing time or covariate stays nan).
        H_star = np.where(x <= 0, 0.0, H_star)
        return H_star, H

    @keeps_query_shape
    def hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        bandwidth: float | None = None,
    ) -> npt.NDArray:
        """
        Hazard rate ``h0(t) + beta'Z`` with a kernel-smoothed baseline,
        floored at 0, and 0 where the cumulative hazard :meth:`Hf` is
        held (see there).

        The semiparametric baseline is a step cumulative hazard, so the
        rate requires smoothing (Epanechnikov kernel over the increments;
        ``bandwidth`` defaults to a normal-reference rule on the event
        times). Estimates near the boundaries of the observed time range
        are attenuated by kernel truncation. Past the last observed time
        the estimate holds (see :meth:`Hf`), so the hazard there is 0, as
        it is at and before time 0.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        H_star, H = self._cumulative_hazard(x, Z)
        rate = self._h0_rate(x, bandwidth) + (
            self._prepare_Z(Z) @ self._coef()
        )
        # A negative rate is not a hazard; nor is one where Hf is held.
        rate = np.where((rate < 0) | (H < H_star), 0.0, rate)
        # A NaN time is 0 in no kernel, so the rate would be beta'Z there.
        rate = np.where(np.isnan(H_star), np.nan, rate)
        return np.where((x > self.x[-1]) | (x <= 0), 0.0, rate)

    @keeps_query_shape
    def Hf(
        self, x: npt.ArrayLike, Z: npt.ArrayLike | pd.DataFrame
    ) -> npt.NDArray:
        """
        Cumulative hazard at ``x`` for covariates ``Z`` (one row, or one
        row per ``x``): the Lin-Ying estimate ``H(x | Z) = H0(x) + x *
        beta'Z``, held at its running maximum from time 0. The baseline
        ``H0`` jumps by ``d / S0`` at each event time and, between the
        grid times, falls continuously by the covariate-mean drift
        ``beta' Zbar(t)`` (so ``H0`` is not 0 before the first event
        unless the covariates are centred there). The prediction
        ``H(x | Z)`` is the same however the covariates are centred.

        Nothing constrains the additive hazard ``h0(t) + beta'Z`` to be
        positive, so the estimate can fall -- between the event times, or
        for a covariate row whose hazard the model takes below 0 -- and
        ``exp(-H)`` would be a survival that rises, and exceeds 1. The
        prediction is therefore the smallest non-decreasing cumulative
        hazard at or above the estimate and 0:
        ``max(0, max_{0 <= s <= x} H(s | Z))``. It is the estimate
        wherever the estimate is at its running maximum, and flat (a
        hazard of 0) where it is not; ``sf`` stays in ``[0, 1]`` and never
        increases (#376). The estimate is consistent for a
        non-decreasing truth, and so is its running maximum.

        Before time 0, where the covariate effect starts, ``Hf`` is 0;
        past the last observed time there is no risk set to estimate
        anything from, so ``Hf`` holds its value there, as the other
        semi-parametric estimates do (#400).
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._cumulative_hazard(x, Z)[0]

    @keeps_query_shape
    def sf(
        self, x: npt.ArrayLike, Z: npt.ArrayLike | pd.DataFrame
    ) -> npt.NDArray:
        """Survival ``exp(-Hf(x, Z))``, in ``[0, 1]`` and non-increasing
        (see :meth:`Hf`)."""
        return np.exp(-self.Hf(x, Z))

    @keeps_query_shape
    def ff(
        self, x: npt.ArrayLike, Z: npt.ArrayLike | pd.DataFrame
    ) -> npt.NDArray:
        """Failure probability ``1 - sf(x, Z)``."""
        return -np.expm1(-self.Hf(x, Z))

    @keeps_query_shape
    def df(
        self, x: npt.ArrayLike, Z: npt.ArrayLike | pd.DataFrame
    ) -> npt.NDArray:
        """Density ``hf(x, Z) * sf(x, Z)``, with the smoothed hazard."""
        return self.hf(x, Z) * self.sf(x, Z)

    @keeps_query_shape
    def qf(
        self, p: npt.ArrayLike, Z: npt.ArrayLike | pd.DataFrame
    ) -> npt.NDArray:
        """
        The quantile function: the first time at which the predicted
        failure probability ``ff(x, Z)`` reaches ``p`` (#662), ``nan``
        where it never does -- the curve is held after the last observed
        time, above ``1 - p`` where the data end censored. The median life
        of a unit with covariates ``Z`` is ``qf(0.5, Z)``.

        The cumulative hazard :meth:`Hf` never decreases, rising both
        between the event times and in jumps at them, so the quantile is
        found by bisection to a relative ``1e-12``, and is an event time
        where the curve jumps past ``p`` there. ``Z`` is paired with
        ``p`` as :meth:`sf` pairs it with ``x``: one row for every ``p``,
        or one ``p`` for every row. A probability outside [0, 1] gives
        ``nan``, with a warning.

        Examples
        --------
        >>> from surpyval import AdditiveHazards
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = AdditiveHazards.fit(x, df[["fin", "prio"]].values, c=c)
        >>> b10 = model.qf(0.1, [[0, 0], [1, 0], [0, 10]])
        >>> b10.round(2)
        array([27.  , 46.  , 10.79])
        >>> model.ff(b10, [[0, 0], [1, 0], [0, 10]]).round(3)
        array([0.103, 0.103, 0.1  ])
        """
        rows = covariate_rows(
            prepare_Z(Z, self.feature_names, self._model_spec),
            np.asarray(self.beta).shape[0],
        )
        u, rows, _ = paired_probabilities(p, rows)
        end = float(self.x[-1])
        out = quantiles_by_inversion(
            lambda t, k: self.Hf(t, rows[k]),
            u,
            (0.0, end),
            np.full(u.shape, end / 2),
        )
        # Not reached by the last time, where the curve is held: never.
        last = self.ff(np.full(u.shape, end), rows) if u.size else u
        target = np.maximum(u - STEP_QF_TOL, np.finfo(float).tiny)
        out = np.where(last >= target, out, np.nan)
        # A jump past p at an event time is found to within the bisection's
        # tolerance of it: it is that time.
        if self.x.size and out.size:
            idx = np.clip(np.searchsorted(self.x, out), 0, self.x.size - 1)
            near = np.abs(self.x[idx] - out) <= 1e-9 * np.abs(self.x[idx])
            out = np.where(near, self.x[idx], out)
        return out

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The coefficient table (#662), in the layout of ``CoxPH``'s
        :meth:`summary`: each coefficient (an excess hazard per unit of
        its covariate) with its Lin-Ying sandwich standard error, a
        two-sided ``1 - alpha_ci`` Wald interval, the Wald statistic ``z``
        and its p-value (:attr:`p_values`). ``exp(coef)`` and its bounds
        are ``nan``: an additive effect is not a ratio, as for the
        parametric additive hazards models. An aliased coefficient is
        ``nan`` throughout.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            One row per covariate, with the columns of ``CoxPH``'s
            :meth:`summary`.

        Examples
        --------
        >>> from surpyval import AdditiveHazards
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]
        >>> model = AdditiveHazards.fit_from_df(
        ...     df, x_col="week", c_col="censored", Z_cols=["fin", "age"]
        ... )
        >>> model.summary()[["coef", "se(coef)", "p"]].round(4)
                     coef  se(coef)       p
        covariate
        fin       -0.0018    0.0011  0.0918
        age       -0.0003    0.0001  0.0002
        """
        return coefficient_table(
            self.parameter_names,
            np.asarray(self.beta, dtype=float),
            np.asarray(self._se, dtype=float),
            alpha_ci,
            exp=False,
            p=getattr(self, "p_values", None),
        )

    def standard_errors(self) -> npt.NDArray:
        """Standard errors of the coefficients (Lin-Ying sandwich), the
        square roots of the diagonal of :meth:`covariance`. They were the
        attribute ``se`` before v0.23."""
        self._require_covariance()
        return self._se

    def covariance(self) -> npt.NDArray:
        """Covariance matrix of the coefficients (Lin-Ying sandwich)."""
        return self._require_covariance()

    def _require_covariance(self) -> npt.NDArray:
        """The covariance, refused for a penalised fit and for a model
        built by with_params."""
        self._refuse_if_penalised()
        if self._covariance is None:
            raise no_covariance_error(
                "it was built from coefficients with with_params; use the "
                "fitted model's"
            )
        return self._covariance

    # -- with_params, random -----------------------------------------------

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows (and columns) of :meth:`covariance`: the
        coefficients, :attr:`parameter_names`."""
        return list(self.parameter_names)

    def _declared_bounds(self) -> list:
        """Each coefficient is unbounded."""
        return [(None, None)] * len(self.covariance_names)

    def _estimates(self) -> npt.NDArray:
        """The fitted coefficients, in the order of
        :attr:`covariance_names` (an aliased one is ``nan``)."""
        return np.array(self.params, dtype=float)

    #: ``(kept, G, Zbar)``: the columns with a coefficient, and, on the
    #: grid ``x``, the integral of the risk-set covariate means from 0
    #: and the means themselves, in those columns. The baseline at other
    #: coefficients is ``H0 = Lambda - G @ beta`` (the drift ``Zbar @
    #: beta``), linear in them; computed from the fitted rows once, and
    #: kept by :meth:`with_params`.
    _baseline_parts: tuple | None = None

    def _beta_baseline(self) -> tuple:
        parts = self._baseline_parts
        if parts is not None:
            return parts
        if self._fit_data is None or self.drift is None:
            raise ValueError(
                "with_params re-estimates the baseline at the new "
                "coefficients from the risk sets of the data fitted to, "
                "which a model restored from a dict does not keep. Call it "
                "on the fitted model, or refit."
            )
        x, _, n, Z = self._fit_data
        # As the fit computes them (AdditiveHazards_.fit).
        unique_x = np.unique(x)
        m, p = unique_x.size, Z.shape[1]
        bucket = np.searchsorted(unique_x, x)
        S0_at = np.bincount(bucket, weights=n, minlength=m)
        S1_at = np.zeros((m, p))
        np.add.at(S1_at, bucket, n[:, None] * Z)
        S0 = np.cumsum(S0_at[::-1])[::-1]
        S1 = np.cumsum(S1_at[::-1], axis=0)[::-1]
        Zbar = S1 / S0[:, None]
        widths = np.diff(np.concatenate([[0.0], unique_x]))
        kept = np.flatnonzero(~np.isnan(np.asarray(self.beta, dtype=float)))
        G = np.cumsum(Zbar[:, kept] * widths[:, None], axis=0)
        parts = (kept, G, Zbar[:, kept])
        self._baseline_parts = parts
        return parts

    def with_params(self, params: npt.ArrayLike) -> AdditiveHazardsModel:
        """
        The same model with other coefficients, and the baseline Lin and
        Ying's estimator gives at them.

        The baseline cumulative hazard is the Breslow-type sum less the
        covariate-mean drift, ``H0(t) = Lambda(t) - beta' G(t)``, linear
        in the coefficients; the rebuilt model has that baseline at the
        new ``beta``, so ``with_params(beta)`` is what the fit would
        predict had it estimated ``beta``. The covariate names, formula
        and its encoding of a DataFrame are kept.

        Parameters
        ----------
        params : array like
            The coefficients, in the order of :attr:`covariance_names`:
            a draw from :meth:`covariance`, say. An aliased coefficient
            stays ``nan`` (taken as 0).

        Returns
        -------
        AdditiveHazardsModel
            A model without the data or the covariance: ``covariance``,
            ``standard_errors`` and ``concordance`` refuse; its
            ``with_params`` works (it keeps what the baseline needs).

        Raises
        ------
        ValueError
            For a vector of the wrong length; or on a model restored from
            a dict, which does not keep the risk sets the baseline is
            re-estimated from.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import AdditiveHazards
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = AdditiveHazards.fit(x, df[["fin", "prio"]].values, c=c)
        >>> same = model.with_params(model._estimates())
        >>> bool(same.sf(52, [1, 2]) == model.sf(52, [1, 2]))
        True
        >>> model.with_params([0.0, 0.0]).sf(52, [1, 2]).round(4)
        np.float64(0.737)
        """
        values = checked_params(params, self.covariance_names)
        kept, G, Zbar = self._beta_baseline()
        fitted = np.asarray(self.beta, dtype=float)
        values[np.isnan(fitted)] = np.nan
        out = rebuilt(
            self, ("_covariance", "_se", "p_values", "_A", "_b", "_fit_data")
        )
        out.beta = values
        out.params = values.copy()
        out.H0 = self.H0 + G @ (fitted[kept] - values[kept])
        out.drift = Zbar @ values[kept]
        out._covariance = None
        out._se = np.full(values.shape, np.nan)
        out.p_values = np.full(values.shape, np.nan)
        return out

    def random(
        self,
        size: int,
        Z: npt.ArrayLike | pd.DataFrame,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` lifetimes for each covariate row of ``Z``, by
        inverting :meth:`qf`: a uniform ``U``, the survival the draw is to
        have, gives ``qf(1 - U, Z)``, as every regression's ``random``
        draws. The curve is held after the last observed time; a draw it
        never reaches is ``inf`` (the unit outlives the data), as often as
        ``sf`` at the last time says. ``random_state`` seeds the draw:
        ``None`` (the default) draws from numpy's global generator; an int
        or a ``numpy.random.Generator`` gives a stream of its own.

        Returns the draws and a 2-D array of the covariate row each was
        drawn at, row by row.

        Examples
        --------
        >>> from surpyval import AdditiveHazards
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = AdditiveHazards.fit(x, df[["fin", "prio"]].values, c=c)
        >>> draws, rows = model.random(4, [[0, 10]], random_state=1)
        >>> draws.round(2)
        array([inf,  6., inf,  6.])
        """
        return draws_by_quantile(self, size, self._prepare_Z(Z), random_state)


@refuses_fit_bayes(
    "AdditiveHazards",
    NO_FINITE_BASELINE,
    "Use ExponentialAH.fit_bayes or WeibullAH.fit_bayes, the "
    "additive hazards model with a parametric baseline, whose "
    "coefficients are hazards per unit of a covariate as these are.",
)
class AdditiveHazards_(FitterRepr):
    """
    The Lin & Ying semi-parametric additive hazards model: the covariates
    *add* a constant risk difference to a baseline hazard that is left to
    the data,

    .. math::
        h(x \\mid Z) = h_0(x) + \\beta' Z.

    The coefficients have a closed-form estimate (no iteration) with a
    sandwich variance. ``AdditiveHazards`` is an instance of this class;
    its ``fit`` returns an
    :class:`~surpyval.univariate.regression.additive_hazards.additive_hazards.AdditiveHazardsModel`.
    For a parametric baseline see the ``AH`` family.
    """

    #: The ``repr`` (#614)
    fitter_kind = "semi-parametric additive hazards fitter"

    @penalty_argument("_fit_penalised")
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
    ) -> AdditiveHazardsModel:
        """
        Fit the Lin & Ying additive hazards model.

        Parameters
        ----------

        x : array-like
            The observed event/censoring times.
        Z : array-like
            The covariate matrix (one row per observation). Rows with a
            missing or infinite covariate are dropped, with a warning. A
            column that does not vary within the risk sets beyond a
            combination of the others (a constant column, a single
            observation, or a linear combination of the other columns) is
            aliased, as in :class:`~surpyval.CoxPH`: its coefficient is
            ``nan`` (``model.aliased`` lists it), the others are those of
            the fit without it, predictions take it as 0, and one warning
            names it. Data with no event and negative times raise a
            ``ValueError``.
        c : array-like, optional
            Censoring flags: 0 observed (event), 1 right-censored. Defaults
            to all observed.
        n : array-like, optional
            Multiplicity (counts) for each row. Defaults to 1 each.

        Returns
        -------

        AdditiveHazardsModel
            The fitted model, carrying ``beta``, standard errors, the
            coefficient covariance, p-values, and the baseline hazard.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import AdditiveHazards
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.binomial(1, 0.5, (300, 1)).astype(float)
        >>> x = rng.exponential(1 / (0.1 + 0.05 * Z[:, 0]))
        >>> c = (x > 15).astype(int)  # follow-up ends at 15
        >>> x = np.minimum(x, 15)
        >>> model = AdditiveHazards.fit(x, Z, c=c)
        >>> model.beta.round(4), model.standard_errors().round(4)
        (array([0.0291]), array([0.0162]))
        >>> model.sf([5, 10], [[1]]).round(4)
        array([0.4465, 0.2387])
        """
        x, c, n, Z = _validate(x, Z, c, n)
        p = Z.shape[1]
        sums = _estimating_equations(x, c, n, Z)
        unique_x, bucket, Zbar = sums.unique_x, sums.bucket, sums.Zbar
        A, b, w_event = sums.A, sums.b, sums.w_event

        # A coefficient the data cannot determine is aliased (#476): the
        # estimating equations are solved for the other columns, which is
        # the fit without it, and it is reported as nan.
        aliased = _aliased(A, Z, n, x)
        kept = np.setdiff1d(np.arange(p), aliased)
        if aliased.size:
            warn_aliased(
                aliased,
                "they do not vary within the risk sets beyond a "
                "combination of the other columns (a constant column, "
                "which the baseline hazard absorbs, or a linear "
                "combination of the others)",
            )
        A_k = A[np.ix_(kept, kept)]
        A_inv = safe_inv(A_k) if kept.size else np.zeros((0, 0))
        beta_k = A_inv @ b[kept]

        # Lin-Ying sandwich variance: B = sum over events of the centered
        # outer product {Z_i - Zbar(t_i)}^2.
        Z_centered = (Z - Zbar[bucket])[:, kept]
        B = np.einsum("i,ij,ik->jk", w_event, Z_centered, Z_centered)
        cov_k = A_inv @ B @ A_inv
        with np.errstate(invalid="ignore", divide="ignore"):
            se_k = np.sqrt(np.diag(cov_k))
            z_score = beta_k / se_k
            p_values = expand(2.0 * (1.0 - norm.cdf(np.abs(z_score))), kept, p)
        beta = expand(beta_k, kept, p)
        se = expand(se_k, kept, p)
        cov = np.full((p, p), np.nan)
        cov[np.ix_(kept, kept)] = cov_k

        dLambda, H0, drift = _baseline(sums, kept, beta_k)

        model = AdditiveHazardsModel()
        model.beta = copy(beta)
        model.params = copy(beta)
        model._covariance = cov
        model._se = se
        model.p_values = p_values
        model.x = unique_x
        model.h0 = dLambda
        model.H0 = H0
        model.drift = drift
        model._A = A
        model._b = b
        # The rows fitted, for ``concordance`` (#512).
        model._fit_data = (x, c, n, Z)
        return model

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
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tol: float = 1e-10,
        w: npt.ArrayLike | float | None = None,
    ) -> AdditiveHazardsModel:
        """
        Fit the Lin and Ying model with a ridge, lasso or elastic-net
        penalty on the coefficients: for many covariates, or correlated
        ones.

        Lin and Ying's estimating equation, ``A beta = b``, is the
        gradient of the quadratic loss
        :math:`L(\\beta) = \\tfrac12 \\beta' A \\beta - b' \\beta`, so
        the penalised fit minimises

        .. math::
            \\frac{1}{N} L(\\beta) + \\sum_j \\lambda_j \\left(
            \\frac{1 - a}{2} \\tau s_j^2 \\beta_j^2 + a s_j |\\beta_j|
            \\right),

        with :math:`N` the number of units (the sum of ``n``), :math:`s_j`
        the standard deviation of covariate ``j`` (1 with
        ``standardise=False``), :math:`\\lambda_j` the ``penalizer`` and
        :math:`a` the ``l1_ratio``. This is the penalised fit of
        Gorst-Rasmussen and Scheike (2012), which R's ``ahaz::ahazpen``
        computes for the lasso: the same as the penalised fits of the
        other models, with the loss in place of the negative
        log-likelihood. With no penalty it is the fit of :meth:`fit`.

        A coefficient here is a rate (an excess hazard per unit of time),
        so a penalty on its size depends on the unit of time. The lasso
        part does not: the loss and the L1 penalty both scale with the
        unit, so a fit in days is the fit in years, its coefficients
        divided by 365.25. The ridge part would, so it is put on the
        coefficients in the unit :math:`\\tau` (``model.time_scale``), the
        count-weighted mean of ``x``: a fit in days is then the fit in
        years for every ``l1_ratio``.

        The model predicts as the fit's does, but has no covariance,
        standard errors or p-values: penalised estimates are biased
        towards 0 by design, and intervals from them would not have their
        stated coverage; those calls raise an error that says so
        (``summary()`` shows them as ``nan``). There is no likelihood, so
        no ``aic`` or ``bic`` either, as for :meth:`fit`.

        Parameters
        ----------
        x, Z, c, n : array_like
            As for :meth:`fit`.
        penalizer : float or array_like, optional
            :math:`\\lambda`: one value, or one per column of ``Z`` (0
            leaves a coefficient unpenalised). Default 0.1.
        l1_ratio : float, optional
            :math:`a`, from 0 (ridge, the default) to 1 (lasso).
        standardise : bool, optional
            ``True`` (the default) penalises the coefficients of the
            covariates divided by their standard deviations (count-
            weighted, divisor ``N``), so the penalty does not depend on
            their units; the coefficients are reported on the covariates'
            own scale either way.
        tol : float, optional
            The optimality tolerance on the gradient of the objective.
        w : None
            Weights are refused: :meth:`fit` takes none either.

        Returns
        -------
        AdditiveHazardsModel
            The fitted model, with ``penalty`` (the ``penalizer`` per
            column, ``l1_ratio``, ``standardise``, the columns' ``scale``
            and the effective degrees of freedom) and ``time_scale``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import AdditiveHazards
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(300, 4))
        >>> x = rng.exponential(1 / (0.2 + 0.05 * Z[:, 0] + 0.05))
        >>> model = AdditiveHazards.fit(
        ...     x, Z, penalizer=0.1, l1_ratio=1
        ... )
        >>> model.beta.round(4)
        array([0.0167, 0.    , 0.    , 0.    ])
        """
        from .._penalised import (
            PenalisedObjective,
            penalised_fit,
            refuse_weights,
        )

        refuse_weights(w)
        x, c, n, Z = _validate(x, Z, c, n)
        p = Z.shape[1]
        sums = _estimating_equations(x, c, n, Z)
        # The coefficients are rates: penalised in the unit of the mean
        # follow-up, the fit does not depend on the unit of time.
        tau = float(n @ x / n.sum())
        if not tau > 0:
            tau = 1.0

        def build(scale: npt.NDArray, N: float) -> PenalisedObjective:
            # The loss on the covariates divided by their scale and the
            # times by tau, over N.
            A_s = sums.A / (tau * np.outer(scale, scale)) / N
            b_s = sums.b / scale / N
            return PenalisedObjective(
                lambda v: float(0.5 * v @ A_s @ v - b_s @ v),
                lambda v: A_s @ v - b_s,
                lambda v: A_s,
                np.zeros(p),
            )

        fit = penalised_fit(
            build,
            Z,
            n,
            np.arange(p),
            penalizer,
            l1_ratio,
            standardise,
            tol,
        )
        res = fit.result
        if not res.verified:
            from surpyval.utils.no_maximum import warn_unverified

            warn_unverified("The penalised additive hazards fit")
        beta = fit.coefficients / tau
        dLambda, H0, drift = _baseline(sums, np.arange(p), beta)

        model = AdditiveHazardsModel()
        model.beta = beta.copy()
        model.params = beta.copy()
        model._covariance = None
        model._se = np.full(p, np.nan)
        model.p_values = np.full(p, np.nan)
        model.x = sums.unique_x
        model.h0 = dLambda
        model.H0 = H0
        model.drift = drift
        model._A = sums.A
        model._b = sums.b
        model._fit_data = (x, c, n, Z)
        model.penalty = fit.penalty
        model.time_scale = tau
        model.maximum = "verified" if res.verified else "unverified"
        return model

    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
    ) -> AdditiveHazardsModel:
        """
        Fit the additive hazards model from a pandas DataFrame, retaining the
        covariate names for prediction (see :meth:`fit` for the model).
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        check_columns(df, x_col=x_col, c_col=c_col, n_col=n_col)
        design = FrameDesign(df, Z_cols, formula)
        return design.fit(
            self.fit,
            design.column(x_col),
            design.Z,
            c=design.column(c_col),
            n=design.column(n_col),
        )


AdditiveHazards = AdditiveHazards_()
