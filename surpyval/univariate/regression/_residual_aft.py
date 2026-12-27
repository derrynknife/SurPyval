"""
The predictions of a semi-parametric accelerated-failure-time model whose
error distribution is the Kaplan-Meier estimate of its residuals.

Buckley-James and the rank-based (Gehan and log-rank) estimators fit the
same model,

.. math::
    \\log T = -\\beta' Z + \\varepsilon ,

with the distribution of :math:`\\varepsilon` left unspecified, and differ
only in how they estimate :math:`\\beta`. Once it is estimated, each
predicts from the (Efron tail-corrected) Kaplan-Meier estimate of the
residuals :math:`e_i = \\log x_i + \\beta' Z_i`:
``sf(t | Z) = S_eps(log t + beta'Z)``. This base class holds those
predictions, so the two models give them in one way.

A host class sets ``beta`` (in the accelerated-failure sign: a positive
coefficient shortens life), ``params``, ``_resid`` and ``_resid_surv``
(the sorted residuals and the survival at each) and ``_data``, the fitted
``(Y, delta, Z, w)`` or ``None``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import SerialisableMixin
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.utils.shapes import covariate_rows, keeps_query_shape

from ._concordance import ConcordanceMixin
from ._prediction import (
    ConditionalSurvivalMixin,
    paired_probabilities,
    step_quantiles,
)
from ._resampled_curves import ResampledCurvesMixin
from ._summary import coefficient_names
from .regression_data import LinearPredictorMixin, NoLikelihoodMixin

# How far below a residual Kaplan-Meier step a query's residual may round
# and still be at the step, relative to max(|r|, 1) (see ``_resid_sf``).
RESID_ROUNDING = 1e-12


def residual_km(
    e: npt.NDArray, delta: npt.NDArray, w: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """
    Weighted Kaplan-Meier of the residuals with an Efron tail-correction.

    Returns the sorted unique residual values, the (right-continuous) survival
    at each, and the probability mass (jump) the estimator places at each.
    Forcing the largest residual to be an event makes the estimator proper, so
    the jumps sum to one and conditional expectations above any point are
    finite.
    """
    order = np.argsort(e, kind="mergesort")
    e = e[order]
    delta = delta[order].astype(float).copy()
    w = w[order].astype(float)

    # Efron tail-correction: the largest residual(s) act as an event.
    delta[e == e[-1]] = 1.0

    uniq, first_idx = np.unique(e, return_index=True)
    w_cum = np.concatenate([[0.0], np.cumsum(w)])
    total = w_cum[-1]
    # At-risk weight for each unique time (residuals >= that time).
    r = total - w_cum[first_idx]

    d = np.zeros(uniq.shape[0])
    grp = np.searchsorted(uniq, e)
    np.add.at(d, grp, np.where(delta == 1.0, w, 0.0))

    with np.errstate(divide="ignore", invalid="ignore"):
        surv = np.cumprod(1.0 - d / r)
    surv = np.clip(surv, 0.0, 1.0)
    s_prev = np.concatenate([[1.0], surv[:-1]])
    jumps = s_prev - surv
    return uniq, surv, jumps


def step_survival(
    resid: npt.NDArray, surv: npt.NDArray, r: npt.NDArray
) -> npt.NDArray:
    """The right-continuous survival with values ``surv`` from each of the
    sorted residuals ``resid`` on, at ``r``. A residual within
    :data:`RESID_ROUNDING` of a step is at the step: a time is mapped to its
    residual by ``log t + beta'Z``, and ``qf``'s time ``exp(r_k - beta'Z)``
    mapped back lands an ulp either side of ``r_k``, depending on how numpy's
    exp and log round (its AVX2 and AVX-512 kernels differ). Landing below
    it, ``ff(qf(p))`` was the step before p for one random query in ten, and
    on CI's runners in #662's test. 1e-12 on the log scale is 1e-12 relative
    in time."""
    tol = RESID_ROUNDING * np.maximum(np.abs(r), 1.0)
    idx = np.searchsorted(resid, r + tol, side="right") - 1
    return np.where(idx < 0, 1.0, surv[np.clip(idx, 0, len(surv) - 1)])


class ResidualCurve:
    """The survival a coefficient vector ``beta`` predicts from the rows
    ``(Y, delta, Z, w)``, as far as they determine it: the Kaplan-Meier of
    the residuals, without the model's convention that the largest is an
    event. Where that one is censored, the curve from it on is ``nan``."""

    def __init__(
        self,
        beta: npt.NDArray,
        Y: npt.NDArray,
        delta: npt.NDArray,
        Z: npt.NDArray,
        w: npt.NDArray,
        maximum: str = "not applicable",
    ) -> None:
        self.beta = np.asarray(beta, dtype=float)
        self.maximum = maximum
        self._coef = np.where(np.isnan(self.beta), 0.0, self.beta)
        e = Y + Z @ self._coef
        self._resid, self._surv, _ = residual_km(e, delta, w)
        last = e == np.max(e)
        self._end = np.inf if np.all(delta[last] == 1) else float(np.max(e))

    def _curve_coefficients(self) -> npt.NDArray:
        return self.beta

    def _curve_known(self, x: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        after = x > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log(np.where(after, x, 1.0)) + rows @ self._coef
            out = np.where(
                after, step_survival(self._resid, self._surv, r), 1.0
            )
            past = after & (r >= self._end - RESID_ROUNDING * abs(self._end))
        return np.where(past | np.isnan(r) | np.isnan(x), np.nan, out)

    def _curve_steps(self, row: npt.NDArray) -> npt.NDArray:
        with np.errstate(over="ignore"):
            return np.exp(self._resid - row @ self._coef)


class ResidualAFTModel(
    ResampledCurvesMixin,
    ConditionalSurvivalMixin,
    NoLikelihoodMixin,
    LinearPredictorMixin,
    ConcordanceMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    """The predictions shared by the semi-parametric AFT models that read
    a residual Kaplan-Meier (see the module docstring)."""

    beta: npt.NDArray
    params: npt.NDArray
    _resid: npt.NDArray
    _resid_surv: npt.NDArray
    _data: tuple | None

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: each covariate's
        column (a formula, ``fit_from_df`` or a DataFrame ``Z``), else
        ``coef_0``, ``coef_1``, ... (#614), as in the parametric
        regression models."""
        return coefficient_names(self, len(self.params))

    # -- bounds on the curves (_resampled_curves.py) ----------------------

    _CURVE_ALTERNATIVE = "WeibullAFT.fit(x, Z), whose bounds need no refits"
    _CURVE_NO_WALD = (
        "the errors' estimated distribution moves with the coefficients, and "
        "no variance of the two together is built",
        "method='bootstrap'",
    )
    _CURVE_NO_LR = (
        "the estimator solves an equation and has no likelihood",
        "method='bootstrap'",
    )

    def _resampling(self) -> Resampling:
        """The case bootstrap of the data the model was fitted to."""
        raise NotImplementedError

    def __getstate__(self) -> dict:
        # (the refits are drawn again where they are needed)
        state = dict(self.__dict__)
        state.pop("_refit_bounds", None)
        return state

    def _curve_has_data(self) -> bool:
        return self._data is not None

    def _curve_known(self, x: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        """The survival as far as the data determine it
        (:class:`ResidualCurve`)."""
        assert self._data is not None
        curve = ResidualCurve(self.beta, *self._data)
        return curve._curve_known(x, rows)

    def _curve_refits(self) -> RefitBounds:
        """The case bootstrap's refits, each its :class:`ResidualCurve`,
        kept while the coefficients are as they are."""
        point = np.nan_to_num(np.asarray(self.beta, dtype=float))
        kept = self.__dict__.get("_refit_bounds")
        if kept is not None and kept.point == point.tobytes():
            return kept
        assert self._data is not None
        Y, delta, Z, _ = self._data

        def resampling() -> Resampling:
            rs = self._resampling()

            def refit(resample: Resample) -> ResidualCurve:
                fit, k = rs.refit(resample), resample.drawn
                return ResidualCurve(
                    getattr(fit, "beta", fit),
                    Y[k],
                    delta[k],
                    Z[k],
                    np.ones(k.size),
                    getattr(fit, "maximum", "not applicable"),
                )

            return Resampling(rs.counts, refit)

        out = RefitBounds(resampling, point)
        self.__dict__["_refit_bounds"] = out
        return out

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        # ``beta`` has the sign of the parametric fits' coefficients: a
        # positive one shortens life, so the linear predictor is the risk
        Z_arr = np.asarray(self._prepare_Z(Z), dtype=float)
        return Z_arr.reshape(x.size, -1) @ self._coef()

    def _concordance_data(self) -> tuple | None:
        if self._data is None:
            return None
        Y, delta, Z, w = self._data
        return np.exp(Y), (delta == 0).astype(int), w, Z

    def _resid_sf(self, r: npt.NDArray) -> npt.NDArray:
        # Right-continuous residual survival at query points ``r``.
        return step_survival(self._resid, self._resid_surv, r)

    def _linear_predictor(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        """``beta'Z`` for each time in ``x``: ``Z`` is one covariate vector
        (used at every time) or one row per time, paired in the order
        given, as for the other regression models (#426)."""
        Z_arr = np.asarray(self._prepare_Z(Z), dtype=float)
        p = self.beta.size
        if Z_arr.ndim == 0:
            Z_arr = Z_arr.reshape(1)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(1, -1)
        if Z_arr.ndim != 2 or Z_arr.shape[1] != p:
            raise ValueError(
                "Z must be one covariate vector of length {} or one such "
                "row per time; got an array of shape {}.".format(
                    p, np.shape(Z)
                )
            )
        if Z_arr.shape[0] not in (1, x.size):
            raise ValueError(
                "Z has {} covariate rows but there are {} times; give one "
                "covariate vector, or one row per time.".format(
                    Z_arr.shape[0], x.size
                )
            )
        # An aliased coefficient (nan, #476) is predicted with as 0.
        return Z_arr @ np.where(np.isnan(self.beta), 0.0, self.beta)

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, Z: npt.ArrayLike) -> npt.NDArray:
        """Survival ``P(T > x | Z) = S_eps(log x + beta'Z)``; ``Z`` is one
        covariate vector (used at every time) or one row per time in
        ``x``, paired in the order given."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        # beta is the accelerated-failure (negated) slope, so the residual
        # r = log t - gamma'Z = log t + beta'Z. At and below time 0 nothing
        # has failed: survival 1 (log(0) = -inf gives that already, but
        # warned, and a negative time gave nan).
        positive = x > 0
        with np.errstate(divide="ignore"):
            r = np.log(np.where(positive, x, 1.0)) + self._linear_predictor(
                x, Z
            )
        # A missing covariate (a DataFrame row with a nan) gives nan, as in
        # the other families; the residual lookup read it as the last step
        # (survival 0). So does a missing time, which ``positive`` read as
        # "not after time 0" (survival 1).
        out = np.where(positive, self._resid_sf(r), 1.0)
        return np.where(np.isnan(r) | np.isnan(x), np.nan, out)

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, Z: npt.ArrayLike) -> npt.NDArray:
        """Failure probability ``1 - sf(x, Z)``; ``Z`` as for
        :meth:`sf`."""
        return 1.0 - self.sf(x, Z)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, Z: npt.ArrayLike) -> npt.NDArray:
        """Cumulative hazard ``-log sf(x, Z)``; ``Z`` as for
        :meth:`sf`."""
        with np.errstate(divide="ignore"):
            # 0.0 - log: where sf is 1, -log(1) is -0.0 (#746).
            return 0.0 - np.log(self.sf(x, Z))

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: npt.ArrayLike) -> npt.NDArray:
        """
        The quantile function: the first time at which the predicted
        failure probability ``ff(x, Z)`` reaches ``p`` (#662). The
        residual Kaplan-Meier's tail is corrected (its largest residual is
        an event), so it reaches 0 and every ``p`` in [0, 1] has a
        quantile, even where the data end censored. It is
        :math:`e^{q_\\epsilon(p) - \\beta' Z}`, :math:`q_\\epsilon` the
        residual Kaplan-Meier's quantile, taken as the non-parametric
        ``qf`` takes it (a curve within ``1e-9`` of ``p`` reaches it).
        ``Z`` is paired with ``p`` as :meth:`sf` pairs it with ``x``. A
        probability outside [0, 1] gives ``nan``, with a warning.

        Examples
        --------
        >>> from surpyval import BuckleyJames
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = BuckleyJames.fit(x, df[["fin", "age", "prio"]].values, c=c)
        >>> rows = [[0, 25, 3], [1, 25, 3], [0, 25, 10]]
        >>> b10 = model.qf(0.1, rows)
        >>> b10.round(2)
        array([21.71, 28.33, 14.38])
        >>> model.ff(b10, rows).round(3)
        array([0.102, 0.102, 0.102])
        """
        rows = covariate_rows(
            np.asarray(self._prepare_Z(Z), dtype=float), self.beta.size
        )
        u, rows, _ = paired_probabilities(p, rows)
        lp = self._linear_predictor(np.empty(u.size), rows)
        resid = step_quantiles(
            (1.0 - np.asarray(self._resid_surv, dtype=float))[None, :],
            self._resid,
            u,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(resid - lp)
