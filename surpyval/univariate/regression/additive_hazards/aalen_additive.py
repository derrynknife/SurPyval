r"""
Aalen's non-parametric additive hazards model.

Each covariate adds to the hazard an amount that may change with time,

.. math::
    h(t \mid Z) = b_0(t) + b_1(t) Z_1 + \dots + b_p(t) Z_p,

with nothing assumed about the shape of any ``b_j(t)``. What the data
determine well are the *cumulative* regression functions
:math:`B_j(t) = \int_0^t b_j(s)\,ds`: at each event time the increments
are a least-squares fit of the events on the covariates of the units at
risk,

.. math::
    dB(t) = (X' Y X)^{-1} X' dN(t),

with ``X`` the rows at risk (a leading column of ones for the baseline
``B_0``), ``Y`` their counts and ``dN`` the events, and the variance of
``B(t)`` is the optional variation
:math:`\sum_{s \le t} (X'YX)^{-1} X' \mathrm{diag}(dN) X (X'YX)^{-1}`.
A slope of ``B_j`` is the covariate's excess hazard per unit at that
time; a ``B_j`` that bends shows an effect that changes. The model
contains the Lin and Ying model (:class:`~surpyval.AdditiveHazards`, a
straight ``B_j``) as the special case of constant effects.

With weights ``w`` it is built from each unit's martingale residuals, and
from the counts where one unit makes most of its own fitted hazard
(:func:`_robust_covariance`; ``docs/proofs/aalen_weights.rst``).

The estimate is R's ``timereg::aalen`` (with ``robust = 0``) and
lifelines' ``AalenAdditiveFitter`` (without penalties). It stops before
the first event time at which ``X' Y X`` is singular: too few units are
at risk to separate the covariates.

References
----------
Aalen, O. O. (1989), "A linear regression model for the analysis of life
times", Statistics in Medicine 8, 907-925.

Martinussen, T. and Scheike, T. H. (2006), Dynamic Regression Models for
Survival Data, Springer, chapter 5.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval._bootstrap import (
    Resample,
    Resampling,
    check_n_boot,
    percentile_interval,
)
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    ARRAY,
    FLOAT,
    INT,
    INTS,
    NAN,
    Field,
    SerialisableMixin,
    Weighted,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression.regression_data import COVARIATE_META
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.removed_names import RemovedName, removed_arguments
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    canonical_bound_method,
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
)
from surpyval.utils.ways_out import names_its_missing_bounds
from surpyval.utils.weights import (
    check_weights,
    effective_sample_size,
    refuse_weighted,
    warn_if_few_effective,
)

from .._aliasing import (
    aliased_columns,
    constant_columns,
    warn_aliased,
    warn_not_estimated,
)
from .._concordance import ConcordanceMixin
from .._early_stop import beyond, warn_if_stopped
from .._fit_skeleton import draws_by_row
from .._prediction import (
    ConditionalSurvivalMixin,
    paired_probabilities,
    step_draws,
    step_quantiles,
    unique_rows,
)
from .._risk_set_least_squares import RiskSetLeastSquares, from_the_middle
from .._summary import coefficient_names, coefficient_table
from ..proportional_hazards._cox_bootstrap import (
    coefficient_draws,
    curve_draws,
    on_scale,
)
from ..proportional_hazards._curve_variance import (
    ADDITIVE_BOUND_TYPES,
    survival_bounds,
)
from ..regression_data import (
    NoLikelihoodMixin,
    check_covariate_width,
    prepare_Z,
    semi_parametric_inputs,
)

if TYPE_CHECKING:
    import pandas as pd

#: The name of the baseline's column of ``B``.
BASELINE = "baseline"

_BOUNDS = ("two-sided", "lower", "upper")
_ON = ("sf", "R", "ff", "F", "Hf")
_ON_ALIASES = {"R": "sf", "F": "ff"}


#: How far below its running maximum, relative to it (or to 1, if larger), an
#: estimated cumulative hazard has to be to have fallen.
_LEVEL = 1e-10


def _validate(
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    tl: npt.ArrayLike | None,
    rows: tuple = (),
) -> tuple[npt.NDArray, ...]:
    x_arr, c_arr, n_arr, tl_arr, Z_arr, *extra = semi_parametric_inputs(
        x,
        Z,
        c,
        n,
        tl,
        rows=rows,
        censoring=(
            "Aalen's additive model supports only observed (c=0) and "
            "right-censored (c=1) data; for left or interval censored "
            "data fit a parametric additive hazards model (e.g. "
            "surpyval.WeibullAH)."
        ),
        truncation=(
            "Aalen's additive model takes left truncation (delayed entry) "
            "only: 'tl' must be one entry time per row, not a [tl, tr] "
            "pair."
        ),
    )
    if np.any(x_arr < 0) or np.any(tl_arr[np.isfinite(tl_arr)] < 0):
        raise ValueError(
            "Aalen's additive model integrates the hazard from time 0; "
            "every time 'x' and entry time 'tl' must be non-negative."
        )
    if not np.any(c_arr == 0):
        raise ValueError(
            "Aalen's additive model needs at least one event (c=0); with "
            "every observation censored nothing can be estimated."
        )
    # (with the weights, less the rows dropped for a missing covariate)
    return (x_arr, c_arr, n_arr, tl_arr, Z_arr, *extra)


def _check_penalty(penalizer: Any) -> float:
    try:
        value = float(penalizer)
    except (TypeError, ValueError):
        value = np.nan
    if not (np.isfinite(value) and value >= 0):
        raise ValueError(
            "'penalizer' must be a finite number at or above 0 (0, "
            "the default, is no penalty); got {!r}.".format(penalizer)
        )
    return value


def _estimate(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
    penalty: npt.NDArray,
    w: npt.NDArray | None = None,
) -> tuple[RiskSetLeastSquares, npt.NDArray, npt.NDArray]:
    """The least-squares fit at each event time, to the first at which
    ``X'YX + P`` is singular (``RiskSetLeastSquares``, in the covariates' own
    units), the increments ``dB`` there and the increments of the covariance
    of ``B``. With weights ``w`` each row counts ``n w`` (``Y`` and ``dN``
    both), and the increments of the covariance are not used (see
    :func:`_robust_covariance`)."""
    m = n if w is None else n * w
    at_risk = RiskSetLeastSquares(x, tl, m, Z, np.unique(x[c == 0]), penalty)
    return (at_risk, *at_risk.increments(x, c, m))


#: The leverage above which a unit's failure is given the variance of its
#: count, and not that of its residual: beyond a half the unit has more of a
#: say in its own fitted hazard than all others at risk have together
_OWN_SAY = 0.5


def _seen_by_nobody_else(
    failed: npt.NDArray,
    U: npt.NDArray,
    leverage: npt.NDArray,
    fitted: npt.NDArray,
) -> npt.NDArray:
    """Which of the units that ``failed`` at one time the residuals say too
    little of, of the rows ``U`` at risk then: one whose own ``leverage`` is
    above :data:`_OWN_SAY` (1 where no other tells of its covariates), or
    several that fail together where no survivor tells of theirs, which make
    up most of their hazard ``fitted``. (Not those of a great weight that fail
    together while a light unit like them survives: their residuals leave
    out most of the variance still.)"""
    margin = _OWN_SAY + 1e-9  # (two units alike have a half, to rounding)
    alone = failed & (leverage > margin)
    together = failed & ~alone & (fitted > margin)
    if np.any(together):
        rows = np.flatnonzero(together)
        left = U[~failed]
        if left.shape[0]:
            told = finite_lstsq(left.T, U[rows].T)[0]
            off = np.max(np.abs(left.T @ told - U[rows].T), axis=0)
            size = np.max(np.abs(U[rows]), axis=1)
            rows = rows[off > 1e-9 * size]
        alone[rows] = True
    return alone


def _robust_covariance(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    w: npt.NDArray,
    tl: npt.NDArray,
    at_risk: RiskSetLeastSquares,
    dB: npt.NDArray,
) -> npt.NDArray:
    r"""The robust covariance of ``B`` at each event time of a weighted
    fit: ``sum_i n_i psi_i(t) psi_i(t)'``, with each unit's influence

    .. math::
        \psi_i(t) = \sum_{s \le t} (X'WYX + P)^{-1} X_i w_i
        \left(dN_i(s) - Y_i(s) X_i' dB(s)\right),

    its martingale residuals mapped as the increments of ``B`` are (R's
    ``timereg::aalen(..., weights = w, robust = 1)``, ``robvar.cum``).
    The weights cancel between ``w_i`` and the inverse, so the covariance
    does not depend on their scale. (In the units of ``at_risk``, as
    ``dB``.)

    The residual of a unit that fails with a leverage ``h`` in its own fit
    is ``1 - h``, whatever the data are: 0 for one alone at its covariates,
    and next to it for a unit of a great weight among few. So the squares of
    the residuals leave out ``h`` of the variance of that failure (#2504).
    Where that is most of it (:func:`_seen_by_nobody_else`) the failure of
    unit ``j`` has instead the variance of its count, as in a fit without
    weights,

    .. math::
        w_j^2 (X'WYX + P)^{-1} X_j X_j' (X'WYX + P)^{-1},

    and is left out of the residuals. It is the optional variation of the
    increment, given who is at risk and the weights (Theorem 3 of
    ``docs/proofs/aalen_weights.rst``)."""
    q = at_risk.U.shape[1]
    psi = np.zeros((x.size, q))
    event = c == 0
    out = np.zeros((at_risk.times.size, q, q))
    counted = np.zeros((q, q))
    for k, t in enumerate(at_risk.times):
        rows = np.flatnonzero((tl < t) & (x >= t))
        failed, U = event[rows] & (x[rows] == t), at_risk.U[rows]
        fitted = U @ dB[k]
        residual = failed - fitted
        added = at_risk.influence(k, rows)
        leverage = w[rows] * np.sum(U * added, axis=1)
        alone = _seen_by_nobody_else(failed, U, leverage, fitted)
        if np.any(alone):
            g = w[rows][alone][:, None] * added[alone]
            many = n[rows][alone][:, None]
            counted += (many * g).T @ g
            residual = (failed & ~alone) - U @ (dB[k] - np.sum(many * g, 0))
            if not np.any(failed & ~alone):
                residual = np.zeros(rows.size)
        psi[rows] += (w[rows] * residual)[:, None] * added
        V = (n[:, None] * psi).T @ psi
        if np.any(counted):
            V += counted
        out[k] = 0.5 * (V + V.T)
    return out


def _epanechnikov(u: npt.NDArray) -> npt.NDArray:
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u**2), 0.0)


def _default_bandwidth(times: npt.NDArray) -> float:
    """A normal-reference bandwidth on the event times, as the Lin-Ying
    model's smoothed hazard takes (``1.06 sd m^(-1/5)``), on the scale of
    the times where they (nearly) coincide."""
    spread = float(np.std(times)) if times.size > 1 else 0.0
    scale = max(abs(float(np.mean(times))) if times.size else 1.0, 1.0)
    if spread <= 1e-8 * scale:
        spread = scale
    return max(1.06 * spread * max(times.size, 2) ** (-1 / 5), 1e-12)


@names_its_missing_bounds
class AalenAdditiveModel(
    DiagnoseMixin,
    ConditionalSurvivalMixin,
    NoLikelihoodMixin,
    ConcordanceMixin,
    SerialisableMixin,
):
    r"""
    A fitted Aalen additive hazards model, returned by
    :meth:`AalenAdditive.fit <surpyval.AalenAdditive>`.

    The model is ``h(t | Z) = b_0(t) + b(t)'Z`` with every ``b_j`` left
    to the data. ``B`` holds the cumulative regression functions
    :math:`B_j(t) = \int_0^t b_j(s) ds` at the event times ``x``, a
    column per term: the baseline first, then each covariate. A
    covariate's ``B_j(t)`` is the extra cumulative hazard a unit with one
    more unit of it has accumulated by ``t``; its slope is the extra
    hazard at ``t``.

    The predictions follow from ``B``: the cumulative hazard of a unit
    with covariates ``Z`` is ``H(t | Z) = B_0(t) + B(t)'Z`` (see
    :meth:`Hf` for how a falling estimate is handled), its survival
    ``exp(-H)``, and its hazard rate the kernel-smoothed slope
    (:meth:`smoothed_coefficients`).

    Examples
    --------
    On the Rossi recidivism data each covariate adds to the weekly hazard
    of arrest; by week 52 each prior conviction (``prio``) has added
    about 0.037 to the cumulative hazard, and financial aid has taken
    about 0.10 from it:

    >>> from surpyval import AalenAdditive
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> df["censored"] = 1 - df["arrest"]
    >>> model = AalenAdditive.fit_from_df(
    ...     df, x_col="week", c_col="censored", Z_cols=["fin", "age", "prio"]
    ... )
    >>> model.summary()[["coef", "se(coef)", "p"]].round(4)
                 coef  se(coef)       p
    covariate
    baseline   0.6315    0.1167  0.0000
    fin       -0.1037    0.0584  0.0758
    age       -0.0152    0.0041  0.0002
    prio       0.0366    0.0140  0.0091
    >>> model.sf(52, [[0, 25, 3], [1, 25, 3]]).round(3)
    array([0.697, 0.772])
    """

    _optimises = "estimating equations"

    #: The event times at which ``B`` is estimated.
    x: npt.NDArray
    #: The cumulative regression functions at ``x``, ``(len(x), 1 + p)``:
    #: the baseline's, then each covariate's (``nan`` for an aliased one).
    B: npt.NDArray
    #: The variances of ``B`` (the optional variation; the robust one for
    #: a weighted fit), as ``B``.
    B_var: npt.NDArray
    #: The covariance matrix of each row of ``B``, ``(len(x), 1 + p, 1 +
    #: p)``, for the bounds on a unit's prediction.
    _B_cov: npt.NDArray
    #: Where predictions are taken from, if some covariate is far from 0
    #: for its range: that one's median (0 for the others), ``B`` there
    #: (its first column is then the cumulative hazard of a unit there, not
    #: at 0) and its covariance.
    _middle: npt.NDArray | None = None
    _B_middle: npt.NDArray | None = None
    _B_cov_middle: npt.NDArray | None = None
    #: The ridge penalty the fit took (0 for none).
    penalizer: float = 0.0
    #: The name of ``penalizer`` before v0.27, removed in v0.28.
    coef_penalty = RemovedName("use 'penalizer'", "0.28")
    #: The aliased covariate columns (#476).
    _aliased: npt.NDArray
    #: The rows fitted ``(x, c, n, tl, Z)``, for ``concordance`` and the
    #: resampling tests; not saved.
    _fit_data: tuple | None = None
    #: Their weights, where the fit had them; not saved.
    _fit_weights: npt.NDArray | None = None
    #: Where the fit stopped before the last event time (``X'YX``
    #: singular beyond it: too few units at risk to separate the
    #: covariates), else ``nan``; every prediction beyond it is ``nan``.
    stopped_at: float = float("nan")
    #: Aalen's estimator is a least-squares fit at each event time, not
    #: the maximum of a likelihood.
    maximum: str = "not applicable"
    kind: str
    parameterization: str
    feature_names: list[str] | None = None
    formula: str | None = None
    _model_spec: object = None
    #: Whether the fit took sampling weights ``w``; its variances are then
    #: the robust ones.
    weighted: bool = False
    #: Kish's effective sample size of a weighted fit (``None`` without
    #: weights).
    effective_n: float | None = None

    _NO_LIKELIHOOD_WHY = (
        "Aalen's estimator is a least-squares fit at each event time; "
        "there is no likelihood to maximise"
    )

    def __init__(self) -> None:
        self.kind = "Aalen Additive"
        self.parameterization = "Non-Parametric"

    # -- names and covariates ---------------------------------------------

    @property
    def parameter_names(self) -> list[str]:
        """The covariates' names, one per column of ``Z``: the columns of
        a formula, ``fit_from_df`` or a DataFrame ``Z``, else ``coef_0``,
        ``coef_1``, ... as in the other regression models."""
        return coefficient_names(self, int(self.B.shape[1]) - 1)

    @property
    def term_names(self) -> list[str]:
        """The names of the columns of ``B``: ``"baseline"``, then
        :attr:`parameter_names`."""
        return [BASELINE] + self.parameter_names

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose effects the data cannot determine
        (#476): a constant column, which the baseline absorbs, or a
        linear combination of the others. Their columns of ``B`` are
        ``nan``, and predictions take them as 0."""
        return np.asarray(self._aliased, dtype=int)

    def _rows(self, Z: Any) -> npt.NDArray:
        """The design rows ``[1, Z]`` of covariates as the predictions
        take them, an aliased column as 0."""
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        p = int(self.B.shape[1]) - 1
        check_covariate_width(Zp, self.parameter_names)
        rows = np.asarray(covariate_rows(Zp, p), dtype=float)
        if self.aliased.size:
            rows = rows.copy()
            rows[:, self.aliased] = 0.0
        return np.column_stack([np.ones(rows.shape[0]), rows])

    def _coefficients(self) -> npt.NDArray:
        """``B`` with an aliased column as 0."""
        return np.where(np.isnan(self.B), 0.0, self.B)

    def _design(self, rows: npt.NDArray) -> npt.NDArray:
        """The design rows ``[1, Z]`` taken from the middle of the covariates
        that are far from 0 (:attr:`_middle`), for :meth:`_curves`. From 0
        the digits that tell one unit from another are lost: with a date in
        days, all after the sixth."""
        if self._middle is None:
            return rows
        return np.column_stack([rows[:, 0], rows[:, 1:] - self._middle])

    def _curves(self) -> tuple[npt.NDArray, npt.NDArray]:
        """The curves that predictions are made of, and their covariance,
        for :meth:`_design`'s rows, an aliased column as 0."""
        B, cov = self.B, self._B_cov
        if self._B_middle is not None and self._B_cov_middle is not None:
            B, cov = self._B_middle, self._B_cov_middle
        return (
            np.where(np.isnan(B), 0.0, B),
            np.where(np.isnan(cov), 0.0, cov),
        )

    def __repr__(self) -> str:
        out = (
            "Non-Parametric Regression SurPyval Model"
            + "\n========================================"
            + "\nType                : Additive Hazards"
            + "\nKind                : Aalen"
            + "\nParameterization    : Non-Parametric"
        )
        if self.penalizer:
            out += f"\nPenalizer (ridge)   : {self.penalizer:g}"
        if self.weighted:
            out += (
                "\nWeights             : effective sample size "
                f"{self.effective_n:.4g}; robust covariance"
            )
        if np.isfinite(self.stopped_at):
            out += (
                f"\nStopped at          : t = {self.stopped_at:g} (too few "
                "at risk after it; predictions there are nan)"
            )
        if self.x.size:
            out += f"\nCumulative effects at t = {self.x[-1]:g}:\n"
            for name, b in zip(self.term_names, self.B[-1]):
                out += f"   {name}  :  {b}\n"
        return out

    # -- the cumulative regression functions ------------------------------

    def _beyond(self, t: npt.NDArray) -> npt.NDArray:
        """Whether each time is after the fit stopped short of the data
        (see :attr:`stopped_at`)."""
        return beyond(t, self.stopped_at)

    def _index(self, x: npt.NDArray) -> npt.NDArray:
        """The row of ``B`` in force at each time (right-continuous), -1
        before the first event time."""
        return np.searchsorted(self.x, x, side="right") - 1

    def _check_terms(self, terms: Any) -> npt.NDArray:
        names = self.term_names
        if terms is None:
            return np.arange(len(names))
        out = []
        for t in [terms] if isinstance(terms, (str, int)) else terms:
            if isinstance(t, str) and t in names:
                out.append(names.index(t))
            elif isinstance(t, (int, np.integer)) and 0 <= t < len(names):
                out.append(int(t))
            else:
                raise ValueError(
                    "Unknown term {!r}; the terms are {} (or their "
                    "positions 0 to {}).".format(t, names, len(names) - 1)
                )
        return np.asarray(out, dtype=int)

    def cumulative_coefficients(
        self, x: npt.ArrayLike | None = None, terms: Any = None
    ) -> pd.DataFrame:
        """
        The cumulative regression functions ``B_j(t)`` as a table: one row
        per time (the event times, or ``x``), one column per term
        (:attr:`term_names`). ``B`` is a step function, 0 before the first
        event time and held after the last.

        Parameters
        ----------
        x : array like, optional
            The times. Defaults to the event times :attr:`x`.
        terms : str, int or list, optional
            The terms to include, by name or position. Defaults to all.

        Returns
        -------
        pandas.DataFrame
            Indexed by time.
        """
        import pandas as pd

        t = self.x if x is None else np.atleast_1d(np.asarray(x, float))
        cols = self._check_terms(terms)
        values = self._B_at(t)[:, cols]
        return pd.DataFrame(
            values,
            index=pd.Index(t, name="time"),
            columns=[self.term_names[j] for j in cols],
        )

    def _B_at(self, t: npt.NDArray) -> npt.NDArray:
        idx = self._index(t)
        if self.B.shape[0] == 0:
            out = np.zeros((t.size, self.B.shape[1]))
        else:
            out = np.where(
                (idx >= 0)[:, None], self.B[np.clip(idx, 0, None)], 0.0
            )
        out[np.isnan(t) | self._beyond(t)] = np.nan
        return out

    def _B_var_at(self, t: npt.NDArray) -> npt.NDArray:
        idx = self._index(t)
        if self.B.shape[0] == 0:
            out = np.zeros((t.size, self.B.shape[1]))
        else:
            out = np.where(
                (idx >= 0)[:, None], self.B_var[np.clip(idx, 0, None)], 0.0
            )
        out[np.isnan(t) | self._beyond(t)] = np.nan
        return out

    def cumulative_coefficients_cb(
        self,
        x: npt.ArrayLike | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        terms: Any = None,
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the cumulative regression functions
        ``B_j(t)``, one per time and term.

        ``method='wald'`` (the default) is ``B_j(t) +/- z se``, with the
        optional-variation standard error (R's ``timereg::aalen``
        ``var.cum`` with ``robust = 0``; lifelines'
        ``confidence_intervals_``), or, for a fit with weights ``w``, the
        robust standard error (``robvar.cum`` of ``timereg::aalen(...,
        weights = w, robust = 1)``).

        ``method='bootstrap'`` is the case bootstrap's percentile interval
        (Efron 1981; Davison and Hinkley 1997, sections 3.5 and 5.2; for
        this model, Martinussen and Scheike 2006, section 5.3), the units
        drawn and the model refitted as for :meth:`cb`'s
        (``n_boot`` resamples, 1000 if left out, seeded by
        ``random_state``): the bounds at each time are the ``alpha_ci /
        2`` and ``1 - alpha_ci / 2`` levels of the refits' ``B_j`` there,
        each the ``(n_boot + 1) p``-th smallest. A refit's value is
        missing, and left out of that time's interval, where it has none,
        as for :meth:`cb`: past where its fit stopped (its ``X'YX``
        singular after some time, :attr:`stopped_at`), for a term it could
        not estimate (counted in one warning), or past its own last
        observed time. A value missing in more than half of the kept
        refits has its bound refused (``nan``, with a warning). Past the
        model's last time the bounds are those at it, as ``B`` holds its
        value. A fit with weights ``w`` refuses it, as does a model
        restored by ``from_dict``.

        There is no likelihood-ratio bound: the estimates are
        least-squares ones (Aalen 1989), not maximum-likelihood ones.

        Parameters
        ----------
        x : array like, optional
            The times. Defaults to the event times :attr:`x`.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : ('two-sided', 'lower', 'upper'), optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        terms : str, int or list, optional
            The terms, as :meth:`cumulative_coefficients` takes them.
        method : ('wald', 'bootstrap'), optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000 if left out); refused with the Wald bound.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``;
            refused with the Wald bound.

        Returns
        -------
        numpy array
            ``(len(x), len(terms))``, with a last axis of 2 for two-sided
            bounds.

        Examples
        --------
        >>> from surpyval import AalenAdditive
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static().iloc[:120]
        >>> model = AalenAdditive.fit(
        ...     df["week"], df[["fin", "prio"]], c=1 - df["arrest"]
        ... )
        >>> model.cumulative_coefficients_cb(52, terms="prio").round(4)
        array([[[0.0026, 0.0897]]])
        >>> model.cumulative_coefficients_cb(
        ...     52, terms="prio", method="bootstrap", n_boot=50,
        ...     random_state=1,
        ... ).shape
        (1, 1, 2)
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, _BOUNDS)
        method = self._check_cb_method(method, "cumulative_coefficients_cb")
        t = self.x if x is None else np.atleast_1d(np.asarray(x, float))
        cols = self._check_terms(terms)
        if method == "bootstrap":
            out = self._bootstrap_cumulative_cb(
                t, cols, alpha_ci, bound, n_boot, random_state
            )
        else:
            refuse_unused_bootstrap_options(n_boot, random_state, method)
            B = self._B_at(t)[:, cols]
            se = np.sqrt(self._B_var_at(t)[:, cols])
            if bound == "two-sided":
                z = norm.isf(alpha_ci / 2)
                out = np.stack([B - z * se, B + z * se], axis=-1)
            else:
                z = norm.isf(alpha_ci)
                out = B - z * se if bound == "lower" else B + z * se
        # An aliased column's cumulative coefficient (nan in B) has no
        # bound by any method, before the first event time too: its
        # entries are nan, with one warning naming it.
        held = np.isin(np.asarray(cols) - 1, self.aliased)
        if held.any():
            out = np.array(out, dtype=float)
            out[:, held] = np.nan
            warn_not_estimated([self.term_names[j] for j in cols[held]])
        return out

    def _bootstrap_cumulative_cb(
        self,
        t: npt.NDArray,
        cols: npt.NDArray,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``cumulative_coefficients_cb(method='bootstrap')`` (see
        :meth:`cumulative_coefficients_cb`)."""
        assert self._fit_data is not None
        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        # Past the model's last time B holds its value there.
        q = np.minimum(t, float(np.max(self._fit_data[0])))
        # (a term is a column of B: the baseline, then each covariate)
        names = [self.term_names[j] for j in cols]
        draws = coefficient_draws(
            self._resampling(),
            q,
            n_boot,
            random_state,
            lambda fit: fit._B_at(q)[:, cols],
            lambda fit: np.isin(cols - 1, fit.aliased),
            lambda fit: float(np.max(fit._fit_data[0])),
            names,
            np.isin(cols - 1, self.aliased),
        )
        estimate = self._B_at(t)[:, cols]
        out = percentile_interval(
            draws.reshape(draws.shape[0], -1),
            alpha_ci,
            bound,
            estimate.ravel(),
            nan_skip=True,
            instead="method='wald'",
            alternative="method='wald'",
            names=[f"{n} at {s:g}" for s in t for n in names],
        )
        out = out.reshape(estimate.shape + out.shape[1:])
        nan = np.isnan(estimate)
        if bound == "two-sided":
            nan = nan[..., None]
        return np.where(nan, np.nan, out)

    def smoothed_coefficients(
        self,
        x: npt.ArrayLike,
        bandwidth: float | None = None,
        terms: Any = None,
    ) -> pd.DataFrame:
        r"""
        The regression functions ``b_j(t)`` themselves, the slopes of
        ``B_j``: each covariate's excess hazard per unit at time ``t``.
        They are estimated by smoothing the increments of ``B`` with an
        Epanechnikov kernel (Ramlau-Hansen),

        .. math::
            \hat b_j(t) = \frac{1}{w} \sum_k K\left(\frac{t - t_k}{w}
            \right) \Delta B_j(t_k), \quad K(u) = \tfrac34 (1 - u^2),

        which is lifelines' ``smoothed_hazards_(bandwidth)`` divided by
        the bandwidth ``w`` (lifelines leaves the division out, so the two
        agree at ``w = 1``). Within a bandwidth of either end of the event
        times the kernel runs out of data and the estimate is pulled
        towards 0.

        Parameters
        ----------
        x : array like
            The times.
        bandwidth : float, optional
            The kernel's half-width ``w``, in the units of time. Defaults
            to the normal-reference rule ``1.06 sd m^(-1/5)`` on the ``m``
            event times. A wider bandwidth gives a smoother, more biased
            estimate.
        terms : str, int or list, optional
            The terms, as :meth:`cumulative_coefficients` takes them.

        Returns
        -------
        pandas.DataFrame
            Indexed by time, a column per term.
        """
        import pandas as pd

        t = np.atleast_1d(np.asarray(x, dtype=float))
        cols = self._check_terms(terms)
        values = self._smoothed(t, bandwidth)[:, cols]
        return pd.DataFrame(
            values,
            index=pd.Index(t, name="time"),
            columns=[self.term_names[j] for j in cols],
        )

    def _smoothed(
        self,
        t: npt.NDArray,
        bandwidth: float | None,
        B: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """The kernel-smoothed slopes of ``B`` (the model's by default)."""
        B = self.B if B is None else B
        if bandwidth is None:
            bandwidth = _default_bandwidth(self.x)
        else:
            try:
                bw = float(bandwidth)
            except (TypeError, ValueError):
                bw = float("nan")
            if not (np.isfinite(bw) and bw > 0):
                raise ValueError(
                    "'bandwidth' must be a positive number of time units; "
                    "got {!r}.".format(bandwidth)
                )
            bandwidth = bw
        dB = np.diff(np.concatenate([np.zeros((1, B.shape[1])), B]), axis=0)
        # (each distinct time once, sorted: a row of a matrix product can
        # differ in its last digit by where it stands among the others)
        t, which = np.unique(t, return_inverse=True)
        u = (t[:, None] - self.x[None, :]) / bandwidth
        with np.errstate(invalid="ignore"):
            return (_epanechnikov(u) @ dB / bandwidth)[which.ravel()]

    # -- prediction ---------------------------------------------------------

    def _cumulative_hazard(
        self, x: npt.NDArray, Z: Any
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """``(H*, H, rows, x)`` at the times ``x``: the estimate ``H(x | Z) =
        B_0(x) + B(x)'Z``, its running maximum from 0 (floored at 0), the
        cumulative hazard the model predicts with, and the design rows
        (:meth:`_design`), paired with ``x``, and the times, one per
        row."""
        rows = self._rows(Z)
        check_paired_rows(x.size, rows.shape[0], grid=False)
        if x.size == 1 and rows.shape[0] > 1:
            # One time for every row
            x = np.repeat(x, rows.shape[0])
        rows = np.broadcast_to(rows, (x.size, rows.shape[1]))
        rows, (B, _) = self._design(rows), self._curves()
        idx = self._index(x)
        uniq, which = unique_rows(rows)
        if B.shape[0] == 0 or x.size == 0:
            zero = np.where(np.isnan(x) | self._beyond(x), np.nan, 0.0)
            return zero, zero, rows, x
        grid = B @ uniq.T  # (k, distinct rows)
        peaks = np.maximum.accumulate(np.maximum(grid, 0.0), axis=0)
        at = np.clip(idx, 0, None)
        H = np.where(idx >= 0, grid[at, which], 0.0)
        H_star = np.where(idx >= 0, peaks[at, which], 0.0)
        bad = np.isnan(x) | np.isnan(rows).any(axis=1) | self._beyond(x)
        H = np.where(bad, np.nan, H)
        H_star = np.where(bad, np.nan, H_star)
        # Nothing happens at or before time 0.
        H_star = np.where(x <= 0, 0.0, H_star)
        return H_star, H, rows, x

    def _covariate_width(self) -> int:
        """The number of covariate columns the predictions take."""
        return int(self.B.shape[1]) - 1

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """
        The cumulative hazard at ``x`` of a unit with covariates ``Z``
        (one row for every ``x``, or one row per ``x``): the estimate
        ``H(x | Z) = B_0(x) + B(x)'Z``, held at its running maximum from
        time 0.

        Nothing keeps the additive hazard ``b_0(t) + b(t)'Z`` positive, so
        the estimate can fall -- for a covariate row whose hazard the model
        takes below 0, or by chance -- and ``exp(-H)`` would be a survival
        that rises and exceeds 1. As for the Lin-Ying model
        (:meth:`AdditiveHazardsModel.Hf
        <surpyval.univariate.regression.additive_hazards.additive_hazards.AdditiveHazardsModel.Hf>`),
        the prediction is the smallest non-decreasing cumulative hazard at
        or above both the estimate and 0: ``max(0, max_{s <= x} H(s |
        Z))``. It is the estimate wherever the estimate is at its running
        maximum. R's ``timereg`` and lifelines return the estimate itself,
        which is the same wherever it does not fall.

        ``H`` is a step function: 0 before the first event time, a step at
        each event time, and held after the last time ``B`` is estimated
        at (there is no one left at risk to estimate it from).
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._cumulative_hazard(x, Z)[0]

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """Survival ``exp(-Hf(x, Z))``, in ``[0, 1]`` and non-increasing
        (see :meth:`Hf`)."""
        return np.exp(-self.Hf(x, Z))

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """Failure probability ``1 - sf(x, Z)``."""
        return -np.expm1(-self.Hf(x, Z))

    @keeps_query_shape
    def hf(
        self, x: npt.ArrayLike, Z: Any, bandwidth: float | None = None
    ) -> npt.NDArray:
        """
        The hazard rate ``b_0(t) + b(t)'Z``, from the kernel-smoothed
        regression functions (:meth:`smoothed_coefficients`, whose
        ``bandwidth`` it takes), floored at 0, and 0 where :meth:`Hf` is
        held: before time 0, after the last event time, and where the
        estimate is below its running maximum.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        H_star, H, rows, x = self._cumulative_hazard(x, Z)
        if self.B.shape[0] == 0:
            return np.where(np.isnan(H_star), np.nan, 0.0)
        b = self._smoothed(x, bandwidth, self._curves()[0])
        rate = np.sum(np.where(np.isnan(b), 0.0, b) * rows, axis=1)
        with np.errstate(invalid="ignore"):
            # (an estimate that stays level is below its maximum by its last
            # digit half the time, and is not held)
            held = H_star - H > _LEVEL * np.maximum(H_star, 1.0)
            rate = np.where((rate < 0) | held, 0.0, rate)
        rate = np.where((x > self.x[-1]) | (x <= 0), 0.0, rate)
        rate = np.where(self._beyond(x), np.nan, rate)
        return np.where(np.isnan(H_star), np.nan, rate)

    @keeps_query_shape
    def df(
        self, x: npt.ArrayLike, Z: Any, bandwidth: float | None = None
    ) -> npt.NDArray:
        """Density ``hf(x, Z) * sf(x, Z)``, with the smoothed hazard."""
        return self.hf(x, Z, bandwidth=bandwidth) * self.sf(x, Z)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """
        The quantile function: the first event time at which the predicted
        failure probability ``ff(x, Z)`` reaches ``p``, ``nan`` where it
        never does (the curve is held after the last event time, above
        ``1 - p`` where the data end censored). ``Z`` is paired with ``p``
        as :meth:`sf` pairs it with ``x``. A probability outside [0, 1]
        gives ``nan``, with a warning.
        """
        rows = self._rows(Z)[:, 1:]
        u, rows, _ = paired_probabilities(p, rows)
        if not self.x.size or not u.size:
            return np.full(u.shape, np.nan)
        F = np.vstack([self.ff(self.x, rows[k]) for k in range(rows.shape[0])])
        return step_quantiles(F, self.x, u)

    def random(
        self, size: int, Z: Any, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` lifetimes for each covariate row of ``Z`` from the
        fitted model, by inverse transform on its step survival curve: a
        draw ``U`` of the survival is the first event time at which the
        predicted cumulative hazard :meth:`Hf` (the estimate held at its
        running maximum, so non-decreasing) reaches ``-log(U)``.

        The estimate stops at the last event time, where the curve is
        above 0 when the data end censored; a draw beyond it is ``inf``
        (the unit outlives the data), as often as ``sf`` at the last
        time says. Where the fit stopped short of the data
        (:attr:`stopped_at`), a draw beyond the stop is ``nan``: what
        happens after it is unknown. A missing covariate gives ``nan``
        draws. ``random_state`` seeds the draw: ``None`` (the default)
        draws from numpy's global generator, so ``np.random.seed``
        reproduces it; an
        int or a ``numpy.random.Generator`` gives a stream of its own.

        Returns the draws and a 2-D array of the covariate row each was
        drawn at, row by row, as the other regressions' ``random``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import AalenAdditive
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]
        >>> model = AalenAdditive.fit_from_df(
        ...     df, x_col="week", c_col="censored", Z_cols=["fin", "prio"]
        ... )
        >>> draws, rows = model.random(5, [[0, 10]], random_state=1)
        >>> draws
        array([inf, 10., inf, 10., inf])
        >>> model.sf(52, [0, 10]).round(3)
        np.float64(0.526)
        >>> draws, _ = model.random(10000, [[0, 10]], random_state=1)
        >>> float(np.isinf(draws).mean())
        0.523
        """
        rows = self._rows(Z)[:, 1:]

        def invert(U: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
            H = self.Hf(self.x, row) if self.x.size else np.zeros(0)
            out = step_draws(H, self.x, U)
            # A draw past where the fit stopped is unknown, not "outlived".
            if np.isfinite(self.stopped_at):
                out = np.where(np.isinf(out), np.nan, out)
            return out

        return draws_by_row(size, rows, random_state, invert)

    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
        bound_type: str = "mixed",
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on a unit's predicted ``sf``, ``ff``
        or ``Hf``. The standard error of ``H(x | Z) = B_0(x) + B(x)'Z`` is
        ``sqrt(X' C(x) X)``, ``X = [1, Z]`` and ``C`` the optional-variation
        covariance of ``B`` (the robust covariance for a fit with weights
        ``w``); the bound is a Wald bound about the predicted ``Hf`` on the
        scale ``bound_type``, inside ``[0, 1]`` for ``sf`` and ``ff``, which
        are taken from it. Before the first event both bounds are 0. Where
        the estimate has not risen above 0 since, those of ``Hf`` are from 0
        to ``e z`` standard errors (``z`` of them by ``"log-log"`` and
        ``"log"``).

        ``method='bootstrap'`` is the case bootstrap's percentile interval
        instead (Efron 1981; Efron and Tibshirani 1993, ch. 13; for this
        model, Martinussen and Scheike 2006, section 5.3, resampling the
        units): the units (a row of count ``n`` is ``n`` units), each with
        its time, censoring, entry and covariates, are drawn with
        replacement ``n_boot`` times, the model is refitted to each
        resample with the same ``penalizer``, and the bounds at each time
        are the ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of the
        refits' ``on`` there, each the ``(n_boot + 1) p``-th smallest. A
        refit's value is missing, and left out of that time's interval,
        where it has none: past where its fit stopped
        (:attr:`stopped_at`), where ``Z`` uses a coefficient it could not
        estimate (counted in one warning), or past its own last
        observed time (no unit is at risk there). Past the model's last
        time the bounds are those at it, as the curve holds its value. A
        fit with weights ``w`` refuses it (a weighted bootstrap is not
        built), naming ``'wald'``, as does a model restored by
        ``from_dict``.

        There is no likelihood-ratio bound: the estimates are least-squares
        ones (Aalen 1989), not maximum-likelihood ones.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like
            The covariates, paired with ``x`` as :meth:`sf` pairs them.
        on : ('sf', 'ff', 'Hf'), optional
            The function to bound (``'R'`` and ``'F'`` are aliases of
            ``'sf'`` and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : ('two-sided', 'lower', 'upper'), optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : ('wald', 'bootstrap'), optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000 if left out); refused with the Wald bound.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``;
            refused with the Wald bound.
        bound_type : {'mixed', 'log-log', 'log', 'plain'}, optional
            The scale of the Wald bound. ``'log-log'`` bounds ``log H``,
            ``'log'`` bounds ``H`` and ``'plain'`` the survival; ``'mixed'``
            (the default) takes the survival's upper end from ``'log'`` and
            its lower end from ``'log-log'``, held where the estimate is below
            ``z`` standard errors, as log-log's own then falls to 0.
            It does not apply to the bootstrap.

        Returns
        -------
        numpy array
            The bounds, with the shape of ``x`` (and a last axis of 2 for
            two-sided bounds).
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, _ON)
        on = _ON_ALIASES.get(on, on)
        check_option("bound", bound, _BOUNDS)
        check_option("bound_type", bound_type, ADDITIVE_BOUND_TYPES)
        method = self._check_cb_method(method)
        if method == "bootstrap":
            return self._bootstrap_cb(
                x, Z, on, alpha_ci, bound, n_boot, random_state
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        x_arr = np.asarray(x, dtype=float)
        shape = x_arr.shape
        t = np.atleast_1d(x_arr).ravel()
        H_star, _, rows, t = self._cumulative_hazard(t, Z)
        if t.size != x_arr.size:
            shape = t.shape
        se = self._H_se(t, rows)
        z = norm.isf(alpha_ci / 2 if bound == "two-sided" else alpha_ci)
        lo, hi = survival_bounds(H_star, se, z, bound_type)
        if bound != "two-sided":
            # The side of H that gives the side asked for: sf falls as H
            # rises, so a lower bound on sf is an upper bound on H.
            up = (bound == "upper") != (on == "sf")
            lo = hi = hi if up else lo
        out = _from_H(lo, hi, on, bound)
        if bound == "two-sided":
            return out.reshape(shape + (2,))
        return out.reshape(shape)[()]

    def _check_cb_method(self, method: Any, name: str = "cb") -> str:
        """The ``method`` of ``cb`` (or of the bound method ``name``):
        ``'wald'``, or ``'bootstrap'`` where the model can be refitted
        (its data, no weights)."""
        if self.weighted and (
            canonical_bound_method(method, ("wald", "bootstrap"))
            == "bootstrap"
        ):
            raise refuse_weighted(
                f"{name}(method='bootstrap')",
                "a weighted bootstrap of Aalen's additive model is not "
                "built",
                "Use method='wald' (the default), whose covariance is the "
                "robust one.",
            )
        reason = (
            None
            if getattr(self, "_fit_data", None) is not None
            else (
                "the bootstrap refits the data the model was fitted to, "
                "which a model restored by from_dict does not keep",
                "method='wald' (the default), or refit the model",
            )
        )
        return check_bound_method(
            self,
            name,
            method,
            ("wald",) if reason else ("wald", "bootstrap"),
            lr=(
                "the cumulative regression functions are least-squares "
                "estimates (Aalen 1989; Martinussen and Scheike 2006, "
                "ch. 5), not maximum-likelihood ones, so there is no "
                "likelihood ratio to invert"
            ),
            bootstrap=reason,
        )

    def _resampling(self) -> Resampling:
        """The case bootstrap (:mod:`surpyval._bootstrap`): the units drawn
        with replacement, each with its time, censoring, entry and
        covariates, and the model refitted to each resample with the same
        ``penalizer``."""
        assert self._fit_data is not None
        x, c, n, tl, Z = self._fit_data
        penalizer = self.penalizer

        def refit(resample: Resample) -> AalenAdditiveModel:
            keep = resample.counts > 0
            return AalenAdditive.fit(
                x[keep],
                Z[keep],
                c=c[keep],
                n=resample.counts[keep].astype(float),
                tl=tl[keep],
                penalizer=penalizer,
            )

        return Resampling(n, refit)

    def _bootstrap_cb(
        self,
        x: npt.ArrayLike,
        Z: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """``cb(method='bootstrap')`` (see :meth:`cb`)."""
        assert self._fit_data is not None
        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        x_arr = np.asarray(x, dtype=float)
        shape = x_arr.shape
        t = np.atleast_1d(x_arr).ravel()
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        check_covariate_width(Zp, self.parameter_names)
        p = int(self.B.shape[1]) - 1
        rows = np.asarray(covariate_rows(Zp, p), dtype=float)
        check_paired_rows(t.size, rows.shape[0], grid=False)
        if t.size == 1 and rows.shape[0] > 1:
            t = np.repeat(t, rows.shape[0])
            shape = t.shape
        rows = np.broadcast_to(rows, (t.size, p))
        # Past the model's last time the curve holds its value there.
        q = np.minimum(t, float(np.max(self._fit_data[0])))
        draws = curve_draws(
            self._resampling(),
            q,
            rows != 0,
            on,
            n_boot,
            random_state,
            lambda fit: fit._cumulative_hazard(q, rows)[0],
            lambda fit: np.isin(np.arange(p), fit.aliased),
            lambda fit: float(np.max(fit._fit_data[0])),
            list(self.parameter_names),
            np.isin(np.arange(p), self.aliased),
        )
        estimate = on_scale(self._cumulative_hazard(q, rows)[0], on)
        out = percentile_interval(
            draws,
            alpha_ci,
            bound,
            estimate,
            nan_skip=True,
            instead="method='wald'",
            alternative="method='wald'",
        )
        return out.reshape(shape + out.shape[1:])

    def _H_se(self, t: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        idx = self._index(t)
        if self.B.shape[0] == 0:
            return np.zeros(t.shape)
        _, C = self._curves()
        C_at = C[np.clip(idx, 0, None)]
        var = np.einsum("ij,ijk,ik->i", rows, C_at, rows)
        var = np.where(idx >= 0, var, 0.0)
        return np.sqrt(np.maximum(var, 0.0))

    # -- summaries and tests ------------------------------------------------

    def summary(
        self, alpha_ci: float = 0.05, at: float | None = None
    ) -> pd.DataFrame:
        """
        The cumulative effects at one time, in the layout of the other
        regression models' :meth:`summary`: for each term (the baseline,
        then each covariate) ``B_j(at)``, its optional-variation standard
        error (robust for a fit with weights ``w``), a two-sided ``1 -
        alpha_ci`` Wald interval, and the Wald statistic ``z`` and its
        p-value, a test that the covariate has
        added nothing to the cumulative hazard by ``at``. ``exp(coef)`` is
        ``nan``: an additive effect is not a ratio. For how the effects
        change over time see :meth:`cumulative_coefficients` and
        :meth:`plot`, and for a test that an effect is constant,
        :meth:`constant_effects_test`.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.
        at : float, optional
            The time. Defaults to the last event time at which ``B`` is
            estimated.

        Returns
        -------
        pandas.DataFrame
            One row per term.
        """
        check_alpha_ci(alpha_ci)
        if at is None:
            at = float(self.x[-1]) if self.x.size else 0.0
        try:
            t = np.atleast_1d(np.asarray(at, dtype=float))
        except (TypeError, ValueError):
            t = np.array([np.nan])
        if t.size != 1 or not np.isfinite(t[0]) or t[0] < 0:
            raise ValueError(
                "'at' must be one finite time at or after 0 (the time "
                f"origin); got {at!r}."
            )
        return coefficient_table(
            self.term_names,
            self._B_at(t)[0],
            np.sqrt(self._B_var_at(t)[0]),
            alpha_ci,
            exp=False,
        )

    def constant_effects_test(
        self, n_sim: int = 1000, random_state: Any = None
    ) -> pd.DataFrame:
        r"""
        Tests that each term's effect is constant in time: that
        ``B_j(t)`` is a straight line through 0, as in the Lin-Ying model
        (:class:`~surpyval.AdditiveHazards`). The statistics are R's
        ``timereg::aalen`` "test for time invariant effects": the largest
        distance of ``B_j`` from the straight line to its last value,

        .. math::
            KS_j = \sup_{t \le \tau} \left|B_j(t) - \tfrac{t}{\tau}
            B_j(\tau)\right|,

        (Kolmogorov-Smirnov) and its integrated square (Cramér-von Mises,
        summed over the event times). Their null distributions are
        simulated by multiplying each event's contribution to the
        increments of ``B`` by a standard normal draw (the multiplier
        method of Martinussen and Scheike 2006, section 5.3, on the
        counting processes): ``n_sim`` draws, each a pass over the event
        times, so the cost grows with units times event times times
        ``n_sim``. Each draw's variance is the optional variation
        :attr:`B_var`. The p-value is the share of draws at least as large
        as the observed statistic; p-values from different seeds differ by
        about ``sqrt(p (1 - p) / n_sim)``.

        The draws multiply the events (``dN``) rather than the martingale
        residuals (``dN - Y X dB``): the residuals are those of a
        least-squares fit, and where few units are at risk (near the last
        event time, which anchors the statistic) they are close to 0 and
        the null is far too narrow. In simulations with a constant effect
        the residual draws rejected 44% of the time at the 5% level with
        100 units, 21% with 300 and 8% with 1000. These draws reject at
        about the level with 300 units or more, and less often than the
        level (0.5% to 3.5%) with 100: the test is conservative there.

        Parameters
        ----------
        n_sim : int, optional
            The number of simulated draws. Default 1000, as ``timereg``.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the draws. ``None`` draws from numpy's global
            generator.

        Returns
        -------
        pandas.DataFrame
            One row per term: ``KS``, ``KS p``, ``CvM`` and ``CvM p``.

        Raises
        ------
        WeightedRefusal
            For a fit with weights ``w``: the simulated null is that of
            an unweighted fit.
        """
        import pandas as pd

        if self.weighted:
            raise refuse_weighted(
                "constant_effects_test()",
                "its null distribution is simulated from the events of an "
                "unweighted fit, and a version for sampling weights has "
                "not been built or checked",
                "Use the robust bands of model.plot() or "
                "model.cumulative_coefficients_cb() to judge whether each "
                "B_j(t) is a straight line, or fit the model to the "
                "data without w.",
            )
        if self._fit_data is None:
            raise ValueError(
                "constant_effects_test() needs the data the model was "
                "fitted to, which a model restored from a dict does not "
                "keep; refit it with AalenAdditive.fit."
            )
        if not (isinstance(n_sim, (int, np.integer)) and n_sim >= 1):
            raise ValueError(
                "'n_sim' must be a whole number of draws, at least 1; got "
                "{!r}.".format(n_sim)
            )
        rng = as_generator(random_state)
        W = self._resampled(int(n_sim), rng)  # (n_sim, k, q)
        B = self._coefficients()
        ks_obs, cvm_obs = _invariance_statistics(self.x, B[None])
        ks_sim, cvm_sim = _invariance_statistics(self.x, W)
        with np.errstate(invalid="ignore"):
            ks_p = np.mean(ks_sim >= ks_obs[0], axis=0)
            cvm_p = np.mean(cvm_sim >= cvm_obs[0], axis=0)
        table = pd.DataFrame(
            {
                "KS": ks_obs[0],
                "KS p": ks_p,
                "CvM": cvm_obs[0],
                "CvM p": cvm_p,
            },
            index=pd.Index(self.term_names, name="term"),
        )
        table.loc[np.isnan(self.B[0]) if self.B.size else [], :] = np.nan
        return table

    def _resampled(
        self, n_sim: int, rng: np.random.Generator, middle: bool = False
    ) -> npt.NDArray:
        """``n_sim`` draws of the resampled process ``W(t)`` at the event
        times: each unit's events, mapped as the increments of ``B`` are
        (``(X'YX + P)^{-1} X_i dN_i``), times a standard normal draw (a
        row of ``n`` units carries ``sqrt(n)`` times one), so that each
        draw's variance is the optional variation ``B_var``.

        Not the martingale residuals ``dN_i - Y_i X_i dB``: they are the
        residuals of the least-squares fit at each event time, which
        nearly vanish where the risk set is small, and the draws then
        understate the variance there (most of all at the last event
        time, which anchors the statistics), so that the test rejected a
        constant effect far too often with a few hundred units.

        With ``middle`` those of the curves that predictions are made of
        (:meth:`_curves`)."""
        x, c, n, tl, Z = self._fit_data  # type: ignore[misc]
        columns = np.setdiff1d(np.arange(Z.shape[1]), self.aliased)
        kept = np.r_[0, 1 + columns]
        # The least squares of the fit again, with its penalty.
        penalty = self._penalty_vector(Z)[kept]
        at_risk, _, _ = _estimate(x, c, n, tl, Z[:, columns], penalty)
        G = rng.standard_normal((n_sim, x.size)) * np.sqrt(n)[None, :]
        W = np.zeros((n_sim, self.x.size, self.B.shape[1]))
        running = np.zeros((n_sim, kept.size))
        event = c == 0
        for k, t in enumerate(self.x):
            rows = np.flatnonzero(event & (x == t))
            running = running + G[:, rows] @ at_risk.influence(k, rows)
            W[:, k, kept] = running
        W[:, :, kept] = W[:, :, kept] @ at_risk.units.back.T
        if not middle and self._middle is not None:
            # (a draw of B_0 is that of the curve at the middle, less the
            # rest of the way to 0)
            W[:, :, 0] -= W[:, :, 1:] @ self._middle
        return W

    def _penalty_vector(self, Z: npt.NDArray) -> npt.NDArray:
        """The ridge penalty on each term: ``penalizer`` times each
        covariate's variance (so the penalty does not depend on its
        units), none on the baseline."""
        x, c, n, tl, _ = self._fit_data  # type: ignore[misc]
        return _penalties(Z, n, self.penalizer)

    def plot(
        self,
        terms: Any = None,
        alpha_ci: float = 0.05,
        smoothed: bool = False,
        bandwidth: float | None = None,
        axes: Any = None,
    ) -> Any:
        """
        Plot each term's cumulative regression function ``B_j(t)`` as a
        step with its pointwise ``1 - alpha_ci`` band, one panel per term
        -- a straight line through 0 is a constant effect, a bend an
        effect that changes -- or, with ``smoothed=True``, the smoothed
        slopes ``b_j(t)`` (:meth:`smoothed_coefficients`).

        Parameters
        ----------
        terms : str, int or list, optional
            The terms to draw. Defaults to all.
        alpha_ci : float, optional
            The band's total tail probability (not drawn with
            ``smoothed``). Default 0.05.
        smoothed : bool, optional
            Draw the smoothed ``b_j(t)`` instead. Default False.
        bandwidth : float, optional
            The smoothing bandwidth, as :meth:`smoothed_coefficients`.
        axes : matplotlib Axes or sequence of them, optional
            One axes per term. Without them a new figure is made.

        Returns
        -------
        numpy array of matplotlib Axes
            One per term.
        """
        check_alpha_ci(alpha_ci)
        import matplotlib.pyplot as plt

        from surpyval.plotting import BAND_ALPHA, INK, PALETTE

        cols = self._check_terms(terms)
        if axes is None:
            width = min(len(cols), 3)
            height = int(np.ceil(len(cols) / width))
            fig, grid = plt.subplots(
                height,
                width,
                figsize=(4.0 * width, 3.0 * height),
                squeeze=False,
                constrained_layout=True,
            )
            axs = grid.ravel()
            for ax in axs[len(cols) :]:
                ax.set_visible(False)
            axs = axs[: len(cols)]
        else:
            axs = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
            if axs.size != len(cols):
                raise ValueError(
                    "'axes' must hold one axes per term: {} terms, {} "
                    "axes.".format(len(cols), axs.size)
                )
        t = np.concatenate([[0.0], self.x])
        for ax, j in zip(axs, cols):
            name = self.term_names[j]
            if smoothed:
                grid_t = np.linspace(0.0, t[-1], 200)
                b = self._smoothed(grid_t, bandwidth)[:, j]
                ax.plot(grid_t, b, color=PALETTE[0])
                ax.set_ylabel("b(t), excess hazard per unit")
            else:
                B = np.concatenate([[0.0], self.B[:, j]])
                band = self.cumulative_coefficients_cb(
                    t, alpha_ci=alpha_ci, terms=[j]
                )[:, 0]
                ax.step(t, B, where="post", color=PALETTE[0])
                ax.fill_between(
                    t,
                    band[:, 0],
                    band[:, 1],
                    step="post",
                    color=PALETTE[0],
                    alpha=BAND_ALPHA,
                    linewidth=0,
                )
                ax.set_ylabel("B(t), cumulative effect")
            ax.axhline(0.0, color=INK["axis"], lw=0.8)
            ax.set_title(name)
            ax.set_xlabel("time")
        return axs

    # -- concordance --------------------------------------------------------

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        # The mean cumulative hazard over the ages of failure. At the last
        # of them alone it is mostly the noise of the last few units at
        # risk, and could rank the units backwards.
        rows, (B, _) = self._design(self._rows(Z)), self._curves()
        mean = B.mean(axis=0) if self.B.shape[0] else 0.0
        return np.broadcast_to(rows @ np.atleast_1d(mean), x.shape)

    def _concordance_data(self) -> tuple | None:
        if self._fit_data is None:
            return None
        x, c, n, _, Z = self._fit_data
        return (x, c, n, Z)

    # -- serialisation ------------------------------------------------------

    _model_tag = "AalenAdditiveModel"
    _model_kind = "an Aalen additive model"
    _dict_notes = """
        The event times, ``B``, its variances and covariances (and, with a
        covariate far from 0, those about its median, ``middle``), the
        penalty, the aliased columns and the covariates' names (or
        formula). Every prediction and bound round-trips exactly; the
        fitted rows, which :meth:`constant_effects_test` and
        :meth:`concordance` without data need, are not stored.
    """
    _fields = (
        Field("x", ARRAY),
        Field("B", ARRAY),
        Field("B_var", ARRAY),
        Field("B_cov", ARRAY, attr="_B_cov"),
        Field("n_terms", INT, get=lambda model: model.B.shape[1]),
        Field("middle", ARRAY, attr="_middle", optional=True),
        Field("B_middle", ARRAY, attr="_B_middle", optional=True),
        Field("B_cov_middle", ARRAY, attr="_B_cov_middle", optional=True),
        # "coef_penalty" is the key of a dict written before v0.27.
        Field("penalizer", FLOAT, default=0.0, old_keys=("coef_penalty",)),
        Field("aliased", INTS, attr="_aliased", get=lambda m: m.aliased),
        Field("stopped_at", NAN, default=np.nan),
        # Schema 4: a reader without weights would take the robust
        # variances for the optional variation.
        Weighted(),
        COVARIATE_META,
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> AalenAdditiveModel:
        q = values.pop("n_terms")
        k = values["x"].size
        values["B"] = values["B"].reshape(k, q)
        values["B_var"] = values["B_var"].reshape(k, q)
        values["_B_cov"] = values["_B_cov"].reshape(k, q, q)
        if values.get("_middle") is not None:
            values["_B_middle"] = values["_B_middle"].reshape(k, q)
            cov = values["_B_cov_middle"]
            values["_B_cov_middle"] = cov.reshape(k, q, q)
        return cls()


def _from_H(
    lo: npt.NDArray, hi: npt.NDArray, on: str, bound: str
) -> npt.NDArray:
    """Bounds on ``on`` from bounds ``[lo, hi]`` on ``H``: ``sf`` is
    decreasing in ``H``, so its lower bound is from ``hi``."""
    if on == "Hf":
        if bound == "two-sided":
            return np.stack([lo, hi], axis=-1)
        return lo
    if bound == "two-sided":
        if on == "sf":
            return np.stack([np.exp(-hi), np.exp(-lo)], axis=-1)
        return np.stack([-np.expm1(-lo), -np.expm1(-hi)], axis=-1)
    # One-sided: ``lo`` is the bound on H on the side cb chose.
    return np.exp(-lo) if on == "sf" else -np.expm1(-lo)


def _invariance_statistics(
    times: npt.NDArray, B: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The Kolmogorov-Smirnov and Cramér-von Mises distances of each
    ``B[s, :, j]`` (a step function at ``times``) from the straight line
    to its last value: the supremum over the steps' left and right
    values, and the square summed over the event times."""
    if times.size == 0:
        shape = (B.shape[0], B.shape[2])
        return np.full(shape, np.nan), np.full(shape, np.nan)
    tau = times[-1]
    line = (times / tau)[None, :, None] * B[:, -1:, :]
    right = B - line
    before = np.concatenate([np.zeros_like(B[:, :1]), B[:, :-1]], axis=1)
    left = before - line
    ks = np.maximum(np.abs(right).max(axis=1), np.abs(left).max(axis=1))
    widths = np.diff(np.concatenate([[0.0], times]))
    cvm = np.einsum("skj,k->sj", right**2, widths)
    return ks, cvm


def _penalties(
    Z: npt.NDArray,
    n: npt.NDArray,
    penalizer: float,
    w: npt.NDArray | None = None,
) -> npt.NDArray:
    """``penalizer`` times each covariate's variance (over the units,
    with ``n - 1`` degrees of freedom), and 0 for the baseline. With
    weights ``w`` the sum of squares is weighted (``n w``) about the
    weighted mean, over the same ``sum n - 1``: the penalty then grows
    with the weights as ``X'WYX`` does, so that the fit does not depend
    on their scale, and is the unweighted one at ``w = 1``."""
    total = float(n.sum())
    if penalizer == 0 or Z.shape[1] == 0:
        return np.zeros(Z.shape[1] + 1)
    m = n if w is None else n * w
    mean = (m @ Z) / float(m.sum())
    var = (m @ (Z - mean) ** 2) / max(total - 1.0, 1.0)
    return np.concatenate([[0.0], penalizer * var])


def _aliased(Z: npt.NDArray, n: npt.NDArray) -> npt.NDArray:
    """The columns of ``Z`` the fit cannot separate from the others or
    from the baseline: constant, or a linear combination of the others
    over the data (see :mod:`surpyval.univariate.regression._aliasing`)."""
    if Z.shape[1] == 0:
        return np.array([], dtype=int)
    total = float(n.sum())
    Zc = Z - (n @ Z) / total
    gram = (n[:, None] * Zc).T @ Zc
    return aliased_columns(gram, Z, constant_columns(Z))


@refuses_fit_bayes(
    "AalenAdditive",
    (
        "its baseline and every covariate's effect are cumulative functions "
        "of time estimated without a parametric form, so its likelihood has "
        "no fixed, finite set of parameters for the Bayesian engines to put "
        "priors on"
    ),
    "Use ExponentialAH.fit_bayes or WeibullAH.fit_bayes, the "
    "additive hazards model with a parametric baseline and effects "
    "that are constant in time.",
)
class AalenAdditive_(FitterRepr):
    r"""
    Aalen's non-parametric additive hazards model: each covariate adds to
    the hazard an amount that may change freely with time,

    .. math::
        h(x \mid Z) = b_0(x) + b(x)' Z.

    The fit estimates the cumulative regression functions :math:`B_j(x)
    = \int_0^x b_j`, a least-squares fit at each event time, with no
    iteration. ``AalenAdditive`` is an instance of this class; its
    ``fit`` returns an
    :class:`~surpyval.univariate.regression.additive_hazards.aalen_additive.AalenAdditiveModel`.
    For effects constant in time, see :class:`~surpyval.AdditiveHazards`
    (Lin and Ying), and for a parametric baseline the ``AH`` family.

    With weights ``w`` the bounds are built from the units' residuals. Where
    one unit makes most of its own fitted hazard, as at late ages, its failure
    has the variance of its count instead, and the bounds are wider there than
    those of R's ``timereg``.
    (Units of a great weight that fail at one time, while a light one with
    their covariates survives, still have bounds that are too narrow.)
    """

    fitter_kind = "non-parametric (Aalen) additive hazards fitter"

    @removed_arguments("0.28", coef_penalty="'penalizer'")
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        penalizer: float = 0.0,
        w: npt.ArrayLike | None = None,
    ) -> AalenAdditiveModel:
        """
        Fit Aalen's additive hazards model.

        Parameters
        ----------
        x : array like
            The times of the events and censorings, at or above 0.
        Z : array like
            The covariates, one row per observation. Rows with a missing
            or infinite covariate are dropped, with a warning. A constant
            column (which the baseline absorbs) or one that is a linear
            combination of the others is aliased: its column of ``B`` is
            ``nan`` (``model.aliased`` lists it), the others are those of
            the fit without it, predictions take it as 0, and one warning
            names it. A power of a covariate far from 0 for its range (the
            square of a date) is so nearly a line that it can be taken for
            one: subtract a constant first.
        c : array like, optional
            Censoring flags: 0 observed (an event), 1 right censored.
            Defaults to all observed. Left and interval censored data are
            refused.
        n : array like, optional
            The count of each row. Defaults to 1 each.
        tl : array like, optional
            Each row's entry time (left truncation): it is at risk on
            ``(tl, x]``. Defaults to 0.
        penalizer : float, optional
            A ridge penalty on the covariates' increments,
            ``dB = (X'YX + P)^{-1} X'dN`` with ``P`` the penalty times
            each covariate's variance (so the penalty does not depend on
            the covariates' units) and nothing on the baseline. It keeps
            the fit going where few units are at risk, at the price of
            shrinking the effects towards 0. Default 0, no penalty.
            lifelines' ``coef_penalizer`` is the same on standardised
            covariates, but penalises its intercept too. Named
            ``coef_penalty`` before v0.27 (removed in v0.28). With
            weights the covariates' variance is the weighted one, scaled
            with the weights (see :doc:`/Weighted Data`).
        w : array like, optional
            Sampling, propensity or censoring weights: how many units of
            the population each row stands for, one positive finite
            number per row (a scalar for every row). The increments are
            then weighted least squares, ``dB = (X'WYX + P)^{-1}
            X'W dN`` with ``W`` the weights times the counts, and the
            variance of ``B`` is always the robust one (each unit's
            martingale residuals, R's ``timereg::aalen(..., weights = w,
            robust = 1)``), which does not depend on the weights' scale.
            Where a unit fails that has more of a say in its own fitted
            hazard than all others at risk together, as at late ages, its
            residual is next to 0 whatever the data are: that failure then
            has the variance of its count, as in a fit without weights
            (unlike in R; see :doc:`/Weighted Data`).
            :meth:`~AalenAdditiveModel.constant_effects_test` refuses a
            weighted fit. The hazards have no digits left where weights of
            units at risk together are 1e18 or more apart. Defaults to no
            weights.

        Returns
        -------
        AalenAdditiveModel
            The fitted model.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import AalenAdditive
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.binomial(1, 0.5, (300, 1)).astype(float)
        >>> x = rng.exponential(1 / (0.1 + 0.05 * Z[:, 0]))
        >>> c = (x > 15).astype(int)  # follow-up ends at 15
        >>> x = np.minimum(x, 15)
        >>> model = AalenAdditive.fit(x, Z, c=c)
        >>> model.cumulative_coefficients([5, 10]).round(3)
              baseline  coef_0
        time
        5.0      0.562   0.340
        10.0     1.099   0.362

        The truth is ``B_0(t) = 0.1 t`` and ``B_1(t) = 0.05 t``.
        """
        if w is None:
            w_arr = None
            x, c, n, tl, Z = _validate(x, Z, c, n, tl)
        else:
            # Checked against the rows given, then dropped with the rows
            # that have a missing covariate.
            w_arr = check_weights(w, np.shape(np.atleast_1d(x))[0])
            x, c, n, tl, Z, w_arr = _validate(x, Z, c, n, tl, (w_arr,))
        penalty_value = _check_penalty(penalizer)
        tl = np.where(np.isfinite(tl), tl, 0.0)
        p = Z.shape[1]
        aliased = _aliased(Z, n if w_arr is None else n * w_arr)
        if aliased.size:
            warn_aliased(
                aliased,
                "they do not vary beyond a combination of the other "
                "columns (a constant column, which the baseline absorbs, "
                "or a linear combination of the others)",
            )
        kept_cols = np.setdiff1d(np.arange(p), aliased)
        kept = np.r_[0, 1 + kept_cols].astype(int)
        penalty = _penalties(Z, n, penalty_value, w_arr)[kept]
        at_risk, dB, dC = _estimate(
            x, c, n, tl, Z[:, kept_cols], penalty, w_arr
        )
        times, units = at_risk.times, at_risk.units
        k = times.size
        if w_arr is None:
            cov = np.cumsum(dC, axis=0)
        else:
            cov = _robust_covariance(x, c, n, w_arr, tl, at_risk, dB)

        def curves(back: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
            # From the covariates' own units to others
            B = np.full((k, p + 1), np.nan)
            B[:, kept] = np.cumsum(dB, axis=0) @ back.T
            C = np.full((k, p + 1, p + 1), np.nan)
            C[np.ix_(np.arange(k), kept, kept)] = back @ cov @ back.T
            return B, C

        model = AalenAdditiveModel()
        model.x = times
        model.B, model._B_cov = curves(
            from_the_middle(units.centre) @ units.back
        )
        model.B_var = np.diagonal(model._B_cov, axis1=1, axis2=2).copy()
        if units.centre.any():
            model._middle = np.zeros(p)
            model._middle[kept_cols] = units.centre
            model._B_middle, model._B_cov_middle = curves(units.back)
        model.penalizer = penalty_value
        model._aliased = aliased
        model._fit_data = (x, c, n, tl, Z)
        model.stopped_at = warn_if_stopped(
            "AalenAdditive",
            x,
            c,
            n,
            tl,
            times,
            "Use fewer covariates, a ridge penalty (penalizer=), or end "
            "the analysis at that time.",
        )
        if w_arr is not None:
            model.weighted = True
            model._fit_weights = w_arr
            model.effective_n = effective_sample_size(n, w_arr)
            warn_if_few_effective(n, w_arr)
        return model

    @removed_arguments("0.28", coef_penalty="'penalizer'")
    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        tl_col: str | None = None,
        penalizer: float = 0.0,
        w_col: str | None = None,
    ) -> AalenAdditiveModel:
        """
        Fit Aalen's additive hazards model from a pandas DataFrame,
        keeping the covariates' names for prediction and the tables (see
        :meth:`fit` for the model). Give the covariates as ``Z_cols`` or a
        ``formula`` (categorical columns get reference-level coding), the
        entry times, if any, as ``tl_col``, and sampling weights, if any,
        as ``w_col`` (the ``w`` of :meth:`fit`).
        """
        return fit_from_columns(self, locals(), design=True)


AalenAdditive = AalenAdditive_()
