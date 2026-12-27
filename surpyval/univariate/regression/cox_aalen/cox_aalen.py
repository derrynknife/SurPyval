r"""
The Cox-Aalen model: multiplicative Cox terms on an additive Aalen
baseline.

**In plain words.** Some covariates scale the hazard by a constant
factor, as in Cox's model (a hazard ratio); others add to it an amount
that may change with time, as in Aalen's additive model. The Cox-Aalen
model has both: the hazard of a unit is its additive part (a baseline
plus each additive covariate's time-varying excess) multiplied by
``exp(beta'Z)`` for the multiplicative covariates. With only the
intercept in the additive part it is Cox's model; with no multiplicative
covariates it is Aalen's.

**The model.** With additive covariates :math:`X_i` (a leading 1 for the
baseline) and multiplicative ones :math:`Z_i`,

.. math::
    h_i(t) = \{X_i' \alpha(t)\}\, e^{\beta' Z_i},

and what the data determine are :math:`\beta` and the cumulative
regression functions :math:`A(t) = \int_0^t \alpha(s)\, ds`.

**The estimating equations** (Scheike and Zhang 2002; Martinussen and
Scheike 2006, chapter 7). Write, at each event time :math:`t`, :math:`Y`
for the at-risk indicators, :math:`W = \mathrm{diag}(n_i Y_i
e^{\beta' Z_i})` and :math:`dN` for the events. For a given
:math:`\beta`, :math:`dA` is the weighted least-squares fit of the events
on the additive covariates,

.. math::
    d\hat A(t; \beta) = (X' W X)^{-1} X' dN(t),

and :math:`\beta` solves the score of the full likelihood with
:math:`d\hat A(\beta)` put in,

.. math::
    U(\beta) = \sum_t Z' \{I - W X (X'WX)^{-1} X'\}\, dN(t)
             = \sum_t \sum_i \{Z_i - \tilde Z_i(t)\}\, dN_i(t) = 0,
    \quad \tilde Z_i(t) = Z'WX (X'WX)^{-1} X_i .

With :math:`X = 1` this is Cox's partial-likelihood score with Breslow's
handling of ties, and :math:`d\hat A` is Breslow's baseline. It is solved
by Newton's method with the derivative

.. math::
    I(\beta) = -\frac{\partial U}{\partial \beta}
      = \sum_t \Big[ Z' D_a Z - Z'WX (X'WX)^{-1} X' D_a Z \Big],
    \quad D_a = \mathrm{diag}(w_i\, X_i' d\hat A(t)) ,

with :math:`w_i = n_i Y_i e^{\beta' Z_i}`. As in Aalen's model, the fit
stops before the first event time at which :math:`X'WX` is singular (too
few units at risk to separate the additive covariates).

**The variance.** :math:`U(\beta_0) = \sum_i \int \{Z_i - \tilde
Z_i\}\, dM_i` exactly (the :math:`dA` part of :math:`dN` is projected
out), a martingale, so :math:`\hat\beta - \beta \approx I^{-1} U` and

.. math::
    \widehat{\mathrm{Var}}(\hat\beta) = I^{-1} \Sigma I^{-\top}, \quad
    \Sigma = \sum_t \sum_i \{Z_i - \tilde Z_i\}^{\otimes 2}\,
             w_i X_i' d\hat A(t),

the predictable variation of the score (for :math:`X = 1`,
:math:`\Sigma = I` and this is the inverse of Cox's information).
``robust_covariance()`` replaces :math:`\Sigma` by
:math:`\sum_i n_i \varepsilon_i \varepsilon_i'`, :math:`\varepsilon_i =
\int \{Z_i - \tilde Z_i\} d\hat M_i` the score's martingale residuals (for
:math:`X = 1`, the Lin-Wei robust variance). For the cumulative
coefficients, :math:`\hat A(t) - A(t) \approx \sum_{s \le t} (X'WX)^{-1}
X' dM - P(t) (\hat\beta - \beta)` with :math:`P(t) = \sum_{s \le t}
(X'WX)^{-1} X' D_a Z`, so

.. math::
    \widehat{\mathrm{Var}}\, \hat A(t) = C(t) - K(t) I^{-\top} P(t)'
      - P(t) I^{-1} K(t)' + P(t)\, \widehat{\mathrm{Var}}(\hat\beta)\,
      P(t)',

with :math:`C(t) = \sum_{s \le t} (X'WX)^{-1} X' \mathrm{diag}(dN) X
(X'WX)^{-1}`, the optional variation that ``AalenAdditive`` reports, and
:math:`K(t) = \sum_{s \le t} (X'WX)^{-1} \sum_i X_i \{Z_i - \tilde
Z_i\}' w_i X_i' d\hat A`, the covariance of the two martingale terms
(0 for :math:`X = 1`). With :math:`X = 1` this is the Tsiatis variance
that ``CoxPH``'s curve bounds use; with no :math:`Z` it is Aalen's.

**When there is no finite coefficient.** Where the additive covariates
only divide the units into groups (none of them, a 0/1 column, the
indicators of a factor), :math:`\tilde Z_i(t)` is the weighted mean of
:math:`Z` over the units at risk in the group of :math:`i`, so
:math:`U(\beta)` is the score of Cox's partial likelihood (Breslow ties)
with a stratum for each group. That likelihood is concave: a finite root
exists exactly when no combination :math:`b'Z` of the covariates is the
highest of its group's risk set at every failure (and strictly so at
one), as when nothing failed in one group of units. The fit refuses such
data before the search, and names the covariates. With any other additive
covariate :math:`\tilde Z_i` is a regression's fitted value, which can lie
above every :math:`b'Z` at risk, and the equations can have a finite root
all the same; there the fit searches, and warns if the coefficients run
off. Where the additive part fits a covariate exactly at every event time,
:math:`Z_i - \tilde Z_i = 0` and nothing determines the coefficient: that
is refused too.

**Predictions.** The cumulative hazard of a unit is :math:`H(t) =
e^{\beta' Z} X' \hat A(t)`. Nothing keeps the additive part positive, so
:math:`X'\hat A(t)` can fall; as ``AalenAdditive`` does, the prediction
is its running maximum from time 0, floored at 0, so survival stays in
:math:`[0, 1]` and never rises. Bounds on a prediction are Wald bounds,
by the delta method from the variances above.

References: Scheike, T. H. and Zhang, M.-J. (2002) An additive-
multiplicative Cox-Aalen regression model. *Scandinavian Journal of
Statistics* 29, 75-88. Martinussen, T. and Scheike, T. H. (2006)
*Dynamic Regression Models for Survival Data*, Springer, chapter 7.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval._bootstrap import (
    Resample,
    Resampling,
    at_limit,
    bootstrap_draws,
    check_n_boot,
    check_refits,
    percentile_interval,
)
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    ARRAY,
    BOOL,
    INT,
    INTS,
    NAN,
    RAW,
    SCHEMA_CURVES_AT_THE_MIDDLE,
    Field,
    SerialisableMixin,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression.regression_data import COVARIATE_META
from surpyval.utils.dataframe import check_columns
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.quantile_bounds import (
    NO_BCA_QUANTILE,
    interval_of_quantiles,
    inverted_bounds,
    quantiles_of_draws,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

from .._aliasing import (
    aliased_bound,
    aliased_columns,
    aliased_rows,
    constant_columns,
    describe_columns,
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
from .._risk_set_least_squares import (
    OwnUnits,
    RiskSetLeastSquares,
    from_the_middle,
    own_units,
    risk_set_sums,
)
from .._summary import coefficient_names, coefficient_table
from ..proportional_hazards._cox_bootstrap import (
    coefficient_draws,
    curve_draws,
    on_scale,
    warn_unestimated,
)
from ..proportional_hazards._curve_variance import (
    ADDITIVE_BOUND_TYPES,
    survival_bounds,
)
from ..proportional_hazards.cox_separation import (
    describe_runoff,
    proven_runoff,
)
from ..regression_data import (
    FrameDesign,
    NoLikelihoodMixin,
    check_covariate_width,
    prepare_Z,
    semi_parametric_inputs,
)

if TYPE_CHECKING:
    import pandas as pd

#: The name of the baseline's column of ``A``.
BASELINE = "baseline"
_ON = ("sf", "R", "ff", "F", "Hf")
_ON_ALIASES = {"R": "sf", "F": "ff"}


def _validate(
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    tl: npt.ArrayLike | None,
) -> tuple[npt.NDArray, ...]:
    x_a, c_a, n_a, tl_a, Z_a = semi_parametric_inputs(
        x,
        Z,
        c,
        n,
        tl,
        censoring=(
            "The Cox-Aalen model supports only observed (c=0) and "
            "right-censored (c=1) data; for left or interval censored data "
            "fit CoxPH (whose full-likelihood route takes them) or a "
            "parametric regression such as WeibullPH."
        ),
        truncation=(
            "The Cox-Aalen model takes left truncation (delayed entry) "
            "only: 'tl' must be one entry time per row, not a [tl, tr] "
            "pair."
        ),
    )
    if np.any(x_a < 0) or np.any(tl_a[np.isfinite(tl_a)] < 0):
        raise ValueError(
            "The Cox-Aalen model integrates the hazard from time 0; every "
            "time 'x' and entry time 'tl' must be non-negative."
        )
    if not np.any((c_a == 0) & (n_a > 0)):
        raise ValueError(
            "CoxAalen needs at least one event (c=0); with every "
            "observation censored there is nothing to estimate."
        )
    tl_a = np.where(np.isfinite(tl_a), tl_a, 0.0)
    return x_a, c_a, n_a, tl_a, Z_a


def _additive_positions(additive: Any, p: int, names: list[str]) -> list:
    """The positions of the additive columns of ``Z``: ``additive`` is
    ``None`` (none), or column positions, or (with ``names``) column
    names."""
    if additive is None:
        return []
    items = [additive] if isinstance(additive, (str, int)) else additive
    out = []
    for a in items:
        if isinstance(a, str):
            if a not in names:
                raise ValueError(
                    f"additive names {a!r}, which is not a covariate; the "
                    f"covariates are {names}. Give the additive columns "
                    "by name with fit_from_df or a DataFrame Z, else by "
                    "position."
                )
            out.append(names.index(a))
        elif isinstance(a, (int, np.integer)) and 0 <= int(a) < p:
            out.append(int(a))
        else:
            raise ValueError(
                f"additive must name columns of Z, by position (0 to "
                f"{p - 1}) or by name; got {a!r}."
            )
    if len(set(out)) != len(out):
        raise ValueError(f"additive names a column twice: {additive!r}.")
    return sorted(out)


#: The least eigenvalue of ``X'YX``, scaled to a diagonal of ones, that
#: leaves 4 digits of its inverse.
_FEW_DIGITS = 1e4 * float(np.finfo(float).eps)


def _event_times(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    X: npt.NDArray,
) -> npt.NDArray:
    """The event times, up to the first at which ``X'YX`` is singular
    (``W`` has positive weights, so its rank does not depend on
    ``beta``), or at which its inverse, taken from its entries here
    (:func:`score_pieces`), would have fewer than 4 digits."""
    times = np.unique(x[(c == 0) & (n > 0)])
    at_risk = RiskSetLeastSquares(x, tl, n, X[:, 1:], times)
    few = np.flatnonzero(at_risk.least <= _FEW_DIGITS)
    return at_risk.times[: few[0] if few.size else None]


def score_pieces(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    X: npt.NDArray,
    Z: npt.NDArray,
    beta: npt.NDArray,
    times: npt.NDArray,
) -> dict:
    """Every per-event-time quantity of the estimating equations at
    ``beta`` (see the module docstring), with the weights scaled by
    ``exp(-shift)`` for range: ``dA`` (the scaled increments), ``L =
    Z'WX (X'WX)^{-1}``, the score ``U``, its derivative ``I``, its
    predictable variation ``S``, and the increments ``dC``, ``dK`` and
    ``dP`` of the variance of ``A`` (all as for the scaled ``A``); and
    ``cond``, the condition number of ``X'WX`` at each time."""
    q, p = X.shape[1], Z.shape[1]
    r = q + p
    eta = Z @ beta if p else np.zeros(x.size)
    shift = float(eta.max()) if p else 0.0
    w = n * np.exp(eta - shift)
    V = np.column_stack([X, Z])
    VV = V[:, :, None] * V[:, None, :]
    summed = risk_set_sums(x, tl, times)
    S_VV = summed(w[:, None, None] * VV)
    XVV = X[:, :, None, None] * VV[:, None, :, :]
    S_XVV = summed(w[:, None, None, None] * XVV)
    ev = (c == 0) & (n > 0) & (x <= (times[-1] if times.size else -np.inf))
    bucket = np.searchsorted(times, x[ev])
    E_V = np.zeros((times.size, r))
    np.add.at(E_V, bucket, n[ev][:, None] * V[ev])
    E_XX = np.zeros((times.size, q, q))
    np.add.at(E_XX, bucket, n[ev][:, None, None] * VV[ev][:, :q, :q])

    Ainv = np.linalg.inv(S_VV[:, :q, :q])
    cond = np.abs(S_VV[:, :q, :q]).sum(axis=1).max(axis=1)
    cond = cond * np.abs(Ainv).sum(axis=1).max(axis=1)
    dA = np.einsum("kab,kb->ka", Ainv, E_V[:, :q])
    L = np.einsum("kpa,kab->kpb", S_VV[:, q:, :q], Ainv)
    dU = E_V[:, q:] - np.einsum("kpa,ka->kp", L, E_V[:, :q])
    Sa = np.einsum("km,kmab->kab", dA, S_XVV)
    Sa_XX, Sa_XZ, Sa_ZZ = Sa[:, :q, :q], Sa[:, :q, q:], Sa[:, q:, q:]
    LS = np.einsum("kpa,kab->kpb", L, Sa_XZ)
    dI = Sa_ZZ - LS
    dS = (
        Sa_ZZ
        - LS
        - np.swapaxes(LS, 1, 2)
        + np.einsum("kpa,kab,kqb->kpq", L, Sa_XX, L)
    )
    dC = np.einsum("kab,kbc,kdc->kad", Ainv, E_XX, Ainv)
    dK = np.einsum(
        "kab,kbp->kap",
        Ainv,
        Sa_XZ - np.einsum("kab,kpb->kap", Sa_XX, L),
    )
    dP = np.einsum("kab,kbp->kap", Ainv, Sa_XZ)
    return {
        "shift": shift,
        "dA": dA,
        "L": L,
        "U": dU.sum(axis=0),
        "I": dI.sum(axis=0),
        "S": dS.sum(axis=0),
        "dC": dC,
        "dK": dK,
        "dP": dP,
        "cond": cond,
    }


def score(
    beta: npt.ArrayLike,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    X: npt.NDArray,
    Z: npt.NDArray,
    times: npt.NDArray | None = None,
) -> npt.NDArray:
    """The score :math:`U(\\beta)` of the module docstring, for the
    additive design ``X`` (with its column of ones) and multiplicative
    covariates ``Z``, over the event times ``times`` (all of them up to
    the first singular one when ``None``)."""
    times = _event_times(x, c, n, tl, X) if times is None else times
    beta = np.asarray(beta, dtype=float)
    return score_pieces(x, c, n, tl, X, Z, beta, times)["U"]


def _solve(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    X: npt.NDArray,
    Z: npt.NDArray,
    times: npt.NDArray,
    tol: float,
    max_iter: int,
) -> tuple[npt.NDArray, dict, int, bool]:
    """Newton's method on ``U(beta) = 0`` from 0, halving a step that
    does not reduce ``|U|``, or that takes the coefficients so far that
    the weights ``e^{beta'Z}`` leave ``X'WX`` singular in floating point;
    where no step is left, it stops there. Returns ``(beta, pieces,
    iterations, converged)``."""
    beta = np.zeros(Z.shape[1])
    pieces = score_pieces(x, c, n, tl, X, Z, beta, times)
    if Z.shape[1] == 0:
        return beta, pieces, 0, True
    at_start = pieces["cond"]

    def lost(cond: npt.NDArray) -> bool:
        """Whether the weights have left fewer than 4 digits of the
        inverse of X'WX at some time, and cost it at least 6: the score
        there is rounding."""
        few = ~(cond * np.finfo(float).eps <= 1e-4)
        return bool(np.any(few & ~(cond <= 1e6 * at_start)))

    for it in range(1, max_iter + 1):
        U, I_ = pieces["U"], pieces["I"]
        try:
            step = np.linalg.solve(I_, U)
        except np.linalg.LinAlgError:
            step = finite_lstsq(I_, U, rcond=None)[0]
        size = float(np.linalg.norm(U))
        t = 1.0
        while True:
            trial = beta + t * step
            try:
                new = score_pieces(x, c, n, tl, X, Z, trial, times)
                sound = not lost(new["cond"])
            except np.linalg.LinAlgError:
                sound = False
            nearer = sound and bool(np.linalg.norm(new["U"]) <= size)
            if nearer or t < 1e-8:
                break
            t *= 0.5
        full = np.max(np.abs(step)) / (1.0 + np.max(np.abs(beta)))
        if not sound or (not nearer and full > 1e-6):
            # No step is left, and this is no root (at one, rounding alone
            # keeps |U| from falling, and the whole step is tiny)
            return beta, pieces, it, False
        moved = np.max(np.abs(t * step))
        beta, pieces = trial, new
        if moved < tol * (1.0 + np.max(np.abs(beta))):
            return beta, pieces, it, True
    return beta, pieces, max_iter, False


def _robust_middle(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    X: npt.NDArray,
    Z: npt.NDArray,
    beta: npt.NDArray,
    times: npt.NDArray,
    pieces: dict,
) -> npt.NDArray:
    """``sum_i n_i eps_i eps_i'``, ``eps_i = int (Z_i - L X_i) dM_i`` with
    ``dM_i = dN_i - e^{beta'Z_i} X_i' dA``: the score's martingale
    residuals."""
    q, p = X.shape[1], Z.shape[1]
    e = np.exp(Z @ beta - pieces["shift"])
    dA, L = pieces["dA"], pieces["L"]
    zero_q = np.zeros((1, q))
    A_cum = np.vstack([zero_q, np.cumsum(dA, axis=0)])
    M = L[:, :, :, None] * dA[:, None, None, :]
    M_cum = np.concatenate([np.zeros((1, p, q, q)), np.cumsum(M, axis=0)])
    hi = np.searchsorted(times, x, side="right")
    lo = np.searchsorted(times, tl, side="right")
    dAi = A_cum[hi] - A_cum[np.minimum(lo, hi)]
    dMi = M_cum[hi] - M_cum[np.minimum(lo, hi)]
    comp = e[:, None] * (
        Z * np.einsum("ia,ia->i", X, dAi)[:, None]
        - np.einsum("ipab,ia,ib->ip", dMi, X, X)
    )
    k = np.searchsorted(times, x)
    is_event = (c == 0) & (k < times.size)
    is_event &= times[np.minimum(k, times.size - 1)] == x
    Lk = L[np.minimum(k, max(times.size - 1, 0))]
    jump = Z - np.einsum("ipa,ia->ip", Lk, X)
    eps = np.where(is_event[:, None], jump, 0.0) - comp
    return (n[:, None] * eps).T @ eps


def _aliased(Z: npt.NDArray, n: npt.NDArray) -> npt.NDArray:
    """The columns of ``Z`` the fit cannot separate: constant (the
    baseline absorbs it, in either part) or a linear combination of the
    other columns and the intercept."""
    if Z.shape[1] == 0:
        return np.array([], dtype=int)
    Zc = Z - (n @ Z) / float(n.sum())
    gram = (n[:, None] * Zc).T @ Zc
    return aliased_columns(gram, Z, constant_columns(Z))


#: A search has run off where the log hazard ratio between two units is
#: past ``FAR`` and the information left, along some combination of the
#: coefficients, is below ``_RUNOFF_INFO`` of what one failure can give (a
#: covariate's variance). As a coefficient runs off the information falls
#: like ``e^{-beta'Z}``, and rounding can stop the search from log hazard
#: ratios of about 17 on, at a point it would report as a root; at a
#: root some failure weighs against the others, which takes information.
FAR = 10.0
_RUNOFF_INFO = 1e-4

#: What to do about a covariate with no finite coefficient.
_RUNOFF_ADVICE = (
    "This happens when nothing failed in one group of units: merge the "
    "group with another, remove the column(s), or give the column(s) in "
    "additive=, where the effect of such a group is finite. With no "
    "additive covariates, CoxPH.fit(..., firth=True) keeps the "
    "coefficients finite."
)


#: The largest log hazard ratio, from a unit whose multiplicative
#: covariates are all 0 to one at their middle, whose exponential's square
#: (in the curves' variance) a float holds.
_HELD_AT_0 = 350.0

_NOT_HELD = (
    "CoxAalen's cumulative coefficients are those of a unit whose "
    "multiplicative covariates are all 0, and these are so far from 0 that a "
    "float cannot hold them: they are nan. The hazard ratios and every "
    "prediction are not affected. To have the curves, subtract a constant "
    "from those columns of Z and fit again."
)


def _at_0(
    A: npt.NDArray,
    cov: npt.NDArray,
    cross: npt.NDArray,
    beta: npt.NDArray,
    V: npt.NDArray,
    middle: tuple[npt.NDArray, npt.NDArray],
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The curves ``A``, their covariance ``cov`` and that with ``beta``,
    ``cross``, of a unit at 0, from those of one at the ``middle`` of the
    additive and the multiplicative covariates: with ``M`` the matrix of the
    first shift and ``m`` the second, ``A_0 = e^{-beta'm} M A``, by the delta
    method in ``A`` and ``beta`` (covariance ``V``). nan where no float holds
    them."""
    shift, m = from_the_middle(middle[0]), middle[1]
    away = float(beta @ m)
    if not abs(away) <= _HELD_AT_0:
        none = [np.full_like(v, np.nan) for v in (A, cov, cross)]
        return none[0], none[1], none[2]
    Dm = cross @ m
    cross = np.exp(-away) * (shift @ (cross - A[:, :, None] * (V @ m)))
    cov = cov + float(m @ V @ m) * A[:, :, None] * A[:, None, :]
    both = A[:, :, None] * Dm[:, None, :]
    cov = cov - both - np.swapaxes(both, 1, 2)
    cov = np.exp(-2.0 * away) * (shift @ cov @ shift.T)
    return np.exp(-away) * (A @ shift.T), cov, cross


def _units(
    Z: npt.NDArray, c: npt.NDArray, n: npt.NDArray, x: npt.NDArray, last: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The centre of each column of ``Z``, and the square root of the
    information it would have with every unit at risk at every event used
    (those up to ``last``): what its information is judged against."""
    centre = (n @ Z) / float(n.sum())
    spread = (n @ (Z - centre) ** 2) / float(n.sum())
    events = float(n[(c == 0) & (x <= last)].sum())
    return centre, np.sqrt(spread * events)


def additive_groups(X: npt.NDArray) -> npt.NDArray | None:
    """The group of each row, where the additive covariates only divide
    the units into groups (as many distinct rows of the design ``X`` as
    it has columns, each group then with an additive hazard of its own),
    else ``None``."""
    rows, which = np.unique(X, axis=0, return_inverse=True)
    return which.ravel() if rows.shape[0] == X.shape[1] else None


def _collapsed(
    info: npt.NDArray, unit: npt.NDArray, floor: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """The columns along which the derivative ``info`` of the score has
    fallen below ``floor`` of the information in the covariates' own
    units (``unit``, :func:`_units`), and the inverse of ``info`` over the
    other directions (the coefficients held along the collapsed ones)."""
    scale = np.outer(unit, unit)
    left, size, right = finite_svd(info / scale)
    low = ~(size > floor)
    off = np.flatnonzero(np.any(np.abs(left[:, low]) > 1e-3, axis=1))
    inverse = (right[~low].T / size[~low]) @ left[:, ~low].T / scale
    return off, inverse


def _undetermined(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    X: npt.NDArray,
    Z: npt.NDArray,
    times: npt.NDArray,
    groups: npt.NDArray | None,
) -> npt.NDArray:
    """The multiplicative covariates whose coefficient nothing in the
    data determines: at every failure the additive part fits the
    covariate exactly, so its score is 0 whatever the coefficients. The
    derivative of the score is then singular at every ``beta``: it is
    looked at at 0 and, where it is singular there, at two more, with the
    additive covariates standardised (or, for ``groups``, as the groups'
    indicators), which changes the rounding and nothing else."""
    centre, unit = _units(Z, c, n, x, times[-1])
    if groups is not None:
        Xs = np.eye(X.shape[1])[groups]
    else:
        shift, scale = X[:, 1:].mean(axis=0), X[:, 1:].std(axis=0)
        Xs = np.column_stack([X[:, 0], (X[:, 1:] - shift) / scale])
    p = Z.shape[1]
    reach = np.max(np.abs(Z - centre), axis=0)
    flat = np.zeros((p, 0))
    for step in (0.0, 0.5, -0.7):
        beta = step / reach / np.arange(1, p + 1)
        info = score_pieces(x, c, n, tl, Xs, Z - centre, beta, times)["I"]
        left, size, _ = finite_svd(info / np.outer(unit, unit))
        low = size <= _rounding(x.size)
        if not np.any(low):
            return np.zeros(0, dtype=int)
        flat = left[:, low] if step == 0.0 else flat
    # One column for each flat combination: the last it holds, as aliasing
    # takes the later of two collinear columns
    off = []
    for j in reversed(range(p)):
        k = int(np.argmax(np.abs(flat[j]))) if flat.shape[1] else 0
        if flat.shape[1] and abs(flat[j, k]) > 1e-6:
            off.append(j)
            rest = np.delete(flat, k, axis=1)
            flat = rest - np.outer(flat[:, k], rest[j] / flat[j, k])
    return np.array(sorted(off), dtype=int)


def _rounding(rows: int) -> float:
    """The relative size below which an information summed over ``rows``
    is rounding."""
    return max(1e-12, rows * float(np.finfo(float).eps))


def _raise_undetermined(columns: npt.NDArray, additive: bool) -> None:
    raise ValueError(
        "CoxAalen cannot determine the coefficient of covariate column(s) "
        f"{describe_columns(columns)} of Z: "
        + (
            "the additive covariates already account for it at every "
            "failure, among the units then at risk"
            if additive
            else "it does not vary among the units at risk at any failure"
        )
        + ", beyond a combination of the other columns, so the "
        "information matrix is singular. Remove the column(s)"
        + (", or make fewer covariates additive." if additive else ".")
    )


def _runoff(
    x: npt.NDArray,
    Z: OwnUnits,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    groups: npt.NDArray | None = None,
) -> tuple[npt.NDArray, bool] | None:
    """``proven_runoff`` of the covariates in units of their own, with the
    direction for them as they were given: what is said of it is said of
    those."""
    found = proven_runoff(x, Z.U[:, 1:], c, n, tl, groups)
    if found is None or found[1]:
        # (a column alone runs off whatever its unit)
        return found
    direction = found[0] / Z.size
    return direction / np.max(np.abs(direction)), False


def _refuse_runoff(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: OwnUnits,
    last: float,
    groups: npt.NDArray,
    columns: npt.NDArray,
) -> None:
    """Refuse data on which no finite coefficients solve the estimating
    equations, naming the covariates: where the additive covariates only
    divide the units into ``groups``, the separation of a Cox fit
    stratified by them (see the module docstring for the proof), over the
    event times used (those up to ``last``)."""
    used = np.where((c == 0) & (x <= last), 0, 1)
    found = _runoff(x, Z, used, n, tl, groups)
    if found is None:
        return
    direction, alone = found
    off = columns[np.flatnonzero(direction)]
    among = "the units at risk"
    if np.any(groups != groups[0]):
        among += " with the same additive covariates"
    raise NoFiniteMaximumError(
        "CoxAalen has no finite coefficient for covariate column(s) "
        f"{describe_columns(off)} of Z: "
        f"{describe_runoff(direction, alone, columns, among)}, so the "
        "coefficient(s) would run off to infinity. " + _RUNOFF_ADVICE
    )


def _at(beta: npt.NDArray) -> str:
    return ", ".join(f"{b:.4g}" for b in beta)


def _warn_runoff(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: OwnUnits,
    last: float,
    beta: npt.NDArray,
    off: npt.NDArray,
    steps: int,
    columns: npt.NDArray,
) -> None:
    """Say that the search ran off along the columns ``off``, and why
    where the data show it."""
    used = np.where((c == 0) & (x <= last), 0, 1)
    found = _runoff(x, Z, used, n, tl)
    why = ""
    if found is not None:
        why = " ({})".format(
            describe_runoff(*found, columns, "the units at risk")
        )
    warnings.warn(
        "CoxAalen found no finite coefficient for covariate column(s) "
        f"{describe_columns(columns[off])} of Z{why}: Newton's method ran "
        f"off, to {_at(beta[off])} after {steps} steps, and more steps would "
        "not settle it. The value reported is where it stopped and means "
        "nothing; its standard error is nan. " + _RUNOFF_ADVICE,
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


@names_its_missing_bounds
class CoxAalenModel(
    DiagnoseMixin,
    ConditionalSurvivalMixin,
    NoLikelihoodMixin,
    ConcordanceMixin,
    SerialisableMixin,
):
    r"""
    A fitted Cox-Aalen model, returned by :meth:`CoxAalen.fit
    <surpyval.CoxAalen>`: ``h(t | Z) = {X' alpha(t)} exp(beta' Z_m)``, the
    additive covariates ``X`` (a leading 1, then the columns named by
    ``additive``) with time-varying effects and the multiplicative ones
    ``Z_m`` (the other columns) with hazard ratios ``exp(beta)``.

    ``beta`` (and ``params``) are the multiplicative coefficients, one per
    entry of :attr:`parameter_names`; ``A`` holds the cumulative
    regression functions of the additive part at the event times ``x``, a
    column per entry of :attr:`term_names` (the baseline first), for a
    unit with ``Z_m = 0``. See the module docstring for the estimating
    equations and the variances.

    Examples
    --------
    On the Rossi recidivism data, with prior convictions acting on the
    hazard multiplicatively and financial aid additively:

    >>> from surpyval import CoxAalen
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> df["censored"] = 1 - df["arrest"]
    >>> model = CoxAalen.fit_from_df(
    ...     df, x_col="week", c_col="censored", Z_cols=["fin", "prio"],
    ...     additive=["fin"],
    ... )
    >>> model.parameter_names, model.term_names
    (['prio'], ['baseline', 'fin'])
    >>> model.summary()[["coef", "exp(coef)", "se(coef)", "p"]].round(4)
                coef  exp(coef)  se(coef)       p
    covariate
    prio       0.104     1.1096    0.0268  0.0001
    >>> model.cumulative_coefficients([26, 52]).round(4)
          baseline     fin
    time
    26.0    0.1129 -0.0383
    52.0    0.2627 -0.0872

    Each prior conviction multiplies the hazard of arrest by about 1.11;
    by week 52 financial aid has taken about 0.087 from the cumulative
    hazard.
    """

    _optimises = "estimating equations"

    #: The event times at which ``A`` is estimated.
    x: npt.NDArray
    #: The cumulative regression functions at ``x``, ``(len(x), q)``: those
    #: of a unit whose multiplicative covariates are 0, and ``nan`` where
    #: these are so far from 0 that no float holds them.
    A: npt.NDArray
    #: The multiplicative coefficients (``params`` and ``coef`` are the
    #: same array).
    beta: npt.NDArray
    params: npt.NDArray
    coef: npt.NDArray
    #: The positions in ``Z`` of the additive and multiplicative columns.
    additive: npt.NDArray
    multiplicative: npt.NDArray
    #: The covariance of each row of ``A`` (``(len(x), q, q)``) and of
    #: ``A`` with ``beta`` (``(len(x), q, p)``).
    _A_cov: npt.NDArray
    _A_beta_cov: npt.NDArray
    #: Where predictions are taken from, if some covariate is far from 0
    #: for its range: that one's median (0 for the others; an entry per
    #: column of ``Z``), and the three above for a unit there, not at 0.
    _middle: npt.NDArray | None = None
    _A_middle: npt.NDArray | None = None
    _A_cov_middle: npt.NDArray | None = None
    _A_beta_cov_middle: npt.NDArray | None = None
    _cov: npt.NDArray
    _robust_cov: npt.NDArray
    _aliased: npt.NDArray
    n_iter: int
    converged: bool
    #: Fitted by estimating equations (a likelihood score with the
    #: additive increments put in), not by maximising a likelihood.
    maximum: str = "not applicable"
    kind: str = "Cox-Aalen"
    parameterization: str = "Semi-Parametric"
    feature_names: list[str] | None = None
    formula: str | None = None
    _model_spec: object = None
    _fit_data: tuple | None = None
    #: Where the fit stopped before the last event time (``X'WX``
    #: singular beyond it), else ``nan``; every prediction beyond it is
    #: ``nan``.
    stopped_at: float = float("nan")
    #: The fit's ``tol`` and ``max_iter``, which the bootstrap's refits use.
    _fit_options: tuple = (1e-10, 100)
    #: The positions among the multiplicative coefficients of those the
    #: search ran off in (warned of at the fit), which the bootstrap takes
    #: at their limit.
    _ran_off: npt.NDArray = np.zeros(0, dtype=int)

    _NO_LIKELIHOOD_WHY = (
        "the Cox-Aalen model is fitted by estimating equations (the score "
        "with the additive increments, a least-squares fit, put in), not by "
        "maximising a likelihood"
    )

    # -- names and covariates ---------------------------------------------

    @property
    def _all_names(self) -> list[str]:
        width = int(self.additive.size + self.multiplicative.size)
        return coefficient_names(self, width)

    @property
    def parameter_names(self) -> list[str]:
        """The multiplicative covariates' names, one per entry of
        ``beta``."""
        names = self._all_names
        return [names[j] for j in self.multiplicative]

    @property
    def term_names(self) -> list[str]:
        """The names of the columns of ``A``: ``"baseline"``, then the
        additive covariates."""
        names = self._all_names
        return [BASELINE] + [names[j] for j in self.additive]

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose effects the data cannot determine:
        a constant column (which the baseline absorbs) or a linear
        combination of the others. Their entries of ``beta`` or columns of
        ``A`` are ``nan``, and predictions take them as 0."""
        return np.asarray(self._aliased, dtype=int)

    def _rows(self, Z: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The additive rows ``[1, Z_a]`` and multiplicative rows ``Z_m``
        of covariates as the predictions take them, aliased columns as
        0."""
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        width = int(self.additive.size + self.multiplicative.size)
        check_covariate_width(Zp, self._all_names)
        rows = np.asarray(covariate_rows(Zp, width), dtype=float)
        if self.aliased.size:
            rows = rows.copy()
            rows[:, self.aliased] = 0.0
        X = np.column_stack([np.ones(rows.shape[0]), rows[:, self.additive]])
        return X, rows[:, self.multiplicative]

    def _coef(self) -> npt.NDArray:
        return np.where(np.isnan(self.beta), 0.0, self.beta)

    def _design(
        self, X: npt.NDArray, Zm: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The rows of :meth:`_rows` taken from the middle of the covariates
        that are far from 0 (:attr:`_middle`), for :meth:`_curves`: from 0,
        ``e^{beta'Z}`` is no float for a date in days."""
        if self._middle is None:
            return X, Zm
        added = X[:, 1:] - self._middle[self.additive]
        X = np.column_stack([X[:, 0], added])
        return X, Zm - self._middle[self.multiplicative]

    def _curves(self) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """``A``, its covariance and that with ``beta``, for
        :meth:`_design`'s rows, an aliased column as 0."""
        found = self.A, self._A_cov, self._A_beta_cov
        if (
            self._A_middle is not None
            and self._A_cov_middle is not None
            and self._A_beta_cov_middle is not None
        ):
            found = self._A_middle, self._A_cov_middle, self._A_beta_cov_middle
        A, cov, cross = (np.where(np.isnan(v), 0.0, v) for v in found)
        return A, cov, cross

    def _held_at_0(self) -> bool:
        """Whether floats hold :attr:`A`, the curves of a unit whose
        multiplicative covariates are 0."""
        return self._middle is None or not np.isnan(self.A[:, 0]).any()

    def __repr__(self) -> str:
        lines = [
            "Semi-Parametric Regression SurPyval Model",
            "=========================================",
            "Type                : Cox-Aalen",
            "Kind                : additive (Aalen) baseline, "
            "multiplicative (Cox) covariates",
            f"Converged           : {self.converged} ({self.n_iter} iters)",
            "Multiplicative coefficients (exp = hazard ratio):",
        ]
        se = self.standard_errors()
        for nm, b, s in zip(self.parameter_names, self.beta, se):
            lines.append(f"   {nm:>10}  :  {b: .6f}  (se {s:.6f})")
        if self.x.size and not self._held_at_0():
            lines.append(
                "Cumulative additive effects: no float holds those of a unit "
                "with covariates of 0"
            )
        elif self.x.size:
            lines.append(f"Cumulative additive effects at t = {self.x[-1]:g}:")
            for nm, a in zip(self.term_names, self.A[-1]):
                lines.append(f"   {nm:>10}  :  {a: .6f}")
        return "\n".join(lines)

    # -- the multiplicative coefficients ----------------------------------

    def covariance(self) -> npt.NDArray:
        """The covariance of ``beta``: ``I^{-1} Sigma I^{-T}`` with
        ``Sigma`` the score's predictable variation (see the module
        docstring); the inverse of Cox's information when the additive
        part is the baseline alone."""
        return self._cov.copy()

    def robust_covariance(self) -> npt.NDArray:
        """The robust covariance of ``beta``: ``I^{-1} B I^{-T}``, ``B`` the
        sum of the outer products of the score's martingale residuals
        (for an intercept-only additive part, Lin and Wei's)."""
        return self._robust_cov.copy()

    def standard_errors(self, robust: bool = False) -> npt.NDArray:
        """The standard errors of ``beta``, from :meth:`covariance` (or
        :meth:`robust_covariance`); ``nan`` where a variance is not
        positive."""
        cov = self._robust_cov if robust else self._cov
        var = np.diag(cov)
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.where(var >= 0, var, np.nan))

    def summary(
        self, alpha_ci: float = 0.05, robust: bool = False
    ) -> pd.DataFrame:
        """
        The multiplicative coefficients' table, in the layout of
        ``CoxPH``'s :meth:`summary`: each coefficient, ``exp(coef)`` (its
        hazard ratio), the standard error (``robust`` for the robust
        one), a two-sided ``1 - alpha_ci`` Wald interval, ``z`` and its
        p-value. The additive part is in :meth:`cumulative_coefficients`.
        """
        check_alpha_ci(alpha_ci)
        return coefficient_table(
            self.parameter_names,
            self.beta,
            self.standard_errors(robust),
            alpha_ci,
        )

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        robust: bool = False,
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a multiplicative coefficient: for ``name``,
        its ``[lower, upper]`` (or the one bound); for ``None`` (the
        default), every coefficient's, one row each.

        ``method='wald'`` (the default) is ``beta -+ z se`` from
        :meth:`covariance` (``robust`` for :meth:`robust_covariance`).
        ``method='bootstrap'`` is the case bootstrap's percentile interval
        (Efron 1981; Efron and Tibshirani 1993, ch. 13; Davison and
        Hinkley 1997, sections 5.3.1 and 7.3): the units (a row of count
        ``n`` is ``n`` units) drawn with replacement ``n_boot`` times (1000
        if left out), the model refitted to each resample with the same
        additive covariates, ``tol`` and ``max_iter``, and the bounds the
        ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of the refits'
        coefficient, each the ``(n_boot + 1) p``-th smallest. A
        coefficient a resample cannot estimate (its covariate does not
        vary there) is missing in that refit, and counted in one warning;
        the refit is kept for the others. ``robust`` does not apply to
        it. A model restored by ``from_dict`` refuses it.

        There is no likelihood-ratio bound: no likelihood-ratio limit is
        proved for Scheike and Zhang's (2002) estimator (with the baseline
        alone additive, fit ``CoxPH`` for one).
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._check_method("param_cb", method)
        names = self.parameter_names
        if name is not None and name not in names:
            raise ValueError(
                f"Unknown coefficient {name!r}; this model's multiplicative "
                f"coefficients are {names}."
            )
        if name is not None:
            aliased = aliased_bound(
                self,
                name,
                bound,
                lambda: self._check_param_cb(method, n_boot, random_state),
            )
            if aliased is not None:
                # (a one-sided bound is a scalar here, as for the others)
                return aliased if bound == "two-sided" else aliased[0]
        if method == "bootstrap":
            out = self._bootstrap_param_cb(
                alpha_ci, bound, n_boot, random_state
            )
            if name is not None:
                return out[names.index(name)]
            return aliased_rows(self, out, names)
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        b = np.asarray(self.beta, dtype=float)
        se = self.standard_errors(robust)
        if bound == "two-sided":
            z = norm.isf(alpha_ci / 2)
            out = np.column_stack([b - z * se, b + z * se])
        else:
            z = norm.isf(alpha_ci)
            out = b - z * se if bound == "lower" else b + z * se
        if name is not None:
            return out[names.index(name)]
        return aliased_rows(self, out, names)

    def _check_param_cb(
        self, method: str, n_boot: Any, random_state: Any
    ) -> None:
        """Refuse what ``method`` refuses of a coefficient's bound, with
        nothing refitted: :meth:`param_cb` answers an aliased coefficient
        with ``nan`` after it."""
        if method == "bootstrap":
            check_refits(1000 if n_boot is None else n_boot, random_state)
        else:
            refuse_unused_bootstrap_options(n_boot, random_state, method)

    # -- the cumulative coefficients --------------------------------------

    def _beyond(self, t: npt.NDArray) -> npt.NDArray:
        """Whether each time is after the fit stopped short of the data
        (see :attr:`stopped_at`)."""
        return beyond(t, self.stopped_at)

    def _index(self, t: npt.NDArray) -> npt.NDArray:
        return np.searchsorted(self.x, t, side="right") - 1

    def _at(self, arr: npt.NDArray, t: npt.NDArray) -> npt.NDArray:
        """``arr`` (one entry per event time) in force at each of ``t``,
        0 before the first event time."""
        idx = self._index(t)
        shape = (t.size,) + arr.shape[1:]
        if arr.shape[0] == 0:
            return np.zeros(shape)
        out = arr[np.clip(idx, 0, None)]
        mask = (idx < 0).reshape((-1,) + (1,) * (arr.ndim - 1))
        return np.where(mask, 0.0, out)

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
        The cumulative regression functions of the additive part, ``A_j(t)``,
        as a table: one row per time (the event times, or ``x``), one
        column per term (:attr:`term_names`), for a unit with every
        multiplicative covariate at 0. A step function, 0 before the first
        event time and held after the last. Where these covariates are so far
        from 0 that no float holds it (a date in days), it is ``nan``, with a
        warning that says to subtract a constant; the predictions stand.
        """
        import pandas as pd

        t = self.x if x is None else np.atleast_1d(np.asarray(x, float))
        cols = self._check_terms(terms)
        if not self._held_at_0():
            warnings.warn(_NOT_HELD, stacklevel=caller_stacklevel())
        values = self._at(self.A, t)[:, cols]
        values[np.isnan(t) | self._beyond(t)] = np.nan
        return pd.DataFrame(
            values,
            index=pd.Index(t, name="time"),
            columns=[self.term_names[j] for j in cols],
        )

    @wald_needs_a_maximum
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
        of the additive part, ``A_j(t)``, one per time and term.

        ``method='wald'`` (the default) is ``A_j(t) +/- z se``, the
        standard error allowing for the estimated ``beta`` (see the module
        docstring).

        ``method='bootstrap'`` is the case bootstrap's percentile interval
        (Efron 1981; Davison and Hinkley 1997, sections 3.5 and 5.2), the
        units drawn and the model refitted as for :meth:`param_cb`
        (``n_boot`` resamples, 1000 if left out, seeded by
        ``random_state``): the bounds at each time are the ``alpha_ci /
        2`` and ``1 - alpha_ci / 2`` levels of the refits' ``A_j`` there,
        each the ``(n_boot + 1) p``-th smallest. A refit's value is
        missing, and left out of that time's interval, where it has none,
        as for :meth:`cb`: past where its fit stopped (its additive design
        singular after some time, :attr:`stopped_at`), for a term it could
        not estimate (counted in one warning), or past its own last
        observed time. A value missing in more than half of the kept
        refits has its bound refused (``nan``, with a warning). Past the
        model's last time the bounds are those at it, as ``A`` holds its
        value. A model restored by ``from_dict`` refuses it.

        There is no likelihood-ratio bound: no likelihood-ratio limit is
        proved for Scheike and Zhang's (2002) estimator.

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
        >>> from surpyval import CoxAalen
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static().iloc[:120]
        >>> model = CoxAalen.fit(
        ...     df["week"],
        ...     df[["fin", "age", "prio"]],
        ...     c=1 - df["arrest"],
        ...     additive=[0],
        ... )
        >>> model.cumulative_coefficients_cb(52).round(4)
        array([[[-0.2876,  1.0561],
                [-0.5458,  0.1991]]])
        >>> model.cumulative_coefficients_cb(
        ...     52, method="bootstrap", n_boot=50, random_state=1
        ... ).shape
        (1, 2, 2)
        """
        check_option("bound", bound, BOUNDS)
        method = self._check_method("cumulative_coefficients_cb", method)
        check_alpha_ci(alpha_ci)
        t = self.x if x is None else np.atleast_1d(np.asarray(x, float))
        cols = self._check_terms(terms)
        if not self._held_at_0():
            if method == "bootstrap":
                check_refits(1000 if n_boot is None else n_boot, random_state)
            else:
                refuse_unused_bootstrap_options(n_boot, random_state, method)
            warnings.warn(_NOT_HELD, stacklevel=caller_stacklevel())
            ends = (2,) if bound == "two-sided" else ()
            return np.full((t.size, cols.size) + ends, np.nan)
        if method == "bootstrap":
            out = self._bootstrap_cumulative_cb(
                t, cols, alpha_ci, bound, n_boot, random_state
            )
        else:
            refuse_unused_bootstrap_options(n_boot, random_state, method)
            A = self._cumulative_at(t)[:, cols]
            var = np.diagonal(self._at(self._A_cov, t), axis1=1, axis2=2)
            with np.errstate(invalid="ignore"):
                se = np.sqrt(np.maximum(var[:, cols], 0.0))
            if bound == "two-sided":
                z = norm.isf(alpha_ci / 2)
                out = np.stack([A - z * se, A + z * se], axis=-1)
            else:
                z = norm.isf(alpha_ci)
                out = A - z * se if bound == "lower" else A + z * se
        # An aliased additive column's cumulative coefficient (nan in A)
        # has no bound by any method, before the first event time too:
        # its entries are nan, with one warning naming it.
        column = np.r_[-1, np.asarray(self.additive, dtype=int)][cols]
        held = np.isin(column, self.aliased)
        if held.any():
            out = np.array(out, dtype=float)
            out[:, held] = np.nan
            warn_not_estimated([self.term_names[j] for j in cols[held]])
        return out

    def _cumulative_at(self, t: npt.NDArray) -> npt.NDArray:
        """``A`` at the times ``t``: ``nan`` at a ``nan`` time and past
        where the fit stopped (:attr:`stopped_at`)."""
        A = self._at(self.A, t)
        A[np.isnan(t) | self._beyond(t)] = np.nan
        return A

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
        # Past the model's last time A holds its value there.
        q = np.minimum(t, float(np.max(self._fit_data[0])))
        # (each term's column of Z: none for the baseline)
        column = np.r_[-1, np.asarray(self.additive, dtype=int)][cols]
        names = [self.term_names[j] for j in cols]
        draws = coefficient_draws(
            self._resampling(),
            q,
            n_boot,
            random_state,
            lambda fit: fit._cumulative_at(q)[:, cols],
            lambda fit: np.isin(column, fit.aliased),
            lambda fit: float(np.max(fit._fit_data[0])),
            names,
            np.isin(column, self.aliased),
        )
        estimate = self._cumulative_at(t)[:, cols]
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

    # -- predictions ------------------------------------------------------

    def _cumulative_hazard(self, x: npt.NDArray, Z: Any) -> tuple:
        """``(H*, H, X, Zm, x, risk)``: the estimate ``H = e^{beta'Zm}
        X'A(x)``, its running maximum from 0 floored at 0 (what the model
        predicts with), the rows paired with ``x`` (:meth:`_design`), the
        times, and ``e^{beta'Zm}``."""
        X, Zm = self._rows(Z)
        check_paired_rows(x.size, X.shape[0], grid=False)
        if x.size == 1 and X.shape[0] > 1:
            x = np.repeat(x, X.shape[0])
        X = np.broadcast_to(X, (x.size, X.shape[1]))
        Zm = np.broadcast_to(Zm, (x.size, Zm.shape[1]))
        (X, Zm), (A, _, _) = self._design(X, Zm), self._curves()
        risk = np.exp(Zm @ self._coef())
        if A.shape[0] == 0 or x.size == 0:
            zero = np.where(np.isnan(x), np.nan, 0.0)
            return zero, zero, X, Zm, x, risk
        uniq, which = unique_rows(X)
        grid = A @ uniq.T
        peaks = np.maximum.accumulate(np.maximum(grid, 0.0), axis=0)
        idx = self._index(x)
        at = np.clip(idx, 0, None)
        H = np.where(idx >= 0, grid[at, which], 0.0) * risk
        H_star = np.where(idx >= 0, peaks[at, which], 0.0) * risk
        bad = np.isnan(x) | np.isnan(X).any(axis=1) | np.isnan(risk)
        bad = bad | self._beyond(x)
        H = np.where(bad, np.nan, H)
        H_star = np.where(bad, np.nan, np.where(x <= 0, 0.0, H_star))
        return H_star, H, X, Zm, x, risk

    def _covariate_width(self) -> int:
        """The number of covariate columns the predictions take."""
        return int(self.additive.size + self.multiplicative.size)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """
        The cumulative hazard at ``x`` of a unit with covariates ``Z``
        (one row for every ``x``, or one row per ``x``): ``e^{beta'Z_m}``
        times the running maximum from time 0, floored at 0, of the
        additive part ``X'A(x)``. Nothing keeps the additive hazard
        positive, so its estimate can fall; as ``AalenAdditive`` does,
        the prediction is then held, so survival stays in [0, 1] and never
        rises. It is the estimate wherever the estimate is at its running
        maximum.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._cumulative_hazard(x, Z)[0]

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """Survival ``exp(-Hf(x, Z))``."""
        return np.exp(-self.Hf(x, Z))

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """Failure probability ``1 - sf(x, Z)``."""
        return -np.expm1(-self.Hf(x, Z))

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """
        The quantile function: the first event time at which ``ff(x, Z)``
        reaches ``p``, ``nan`` where it never does. ``Z`` is paired with
        ``p`` as :meth:`sf` pairs it with ``x``.
        """
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        width = int(self.additive.size + self.multiplicative.size)
        rows = np.asarray(covariate_rows(Zp, width), dtype=float)
        u, rows, _ = paired_probabilities(p, rows)
        if not self.x.size or not u.size:
            return np.full(u.shape, np.nan)
        F = np.vstack([self.ff(self.x, rows[k]) for k in range(rows.shape[0])])
        return step_quantiles(F, self.x, u)

    def random(
        self, size: int, Z: Any, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` lifetimes for each covariate row of ``Z``, by inverse
        transform on the step survival curve (see ``AalenAdditiveModel``'s
        ``random``); a draw beyond the last event time is ``inf``.
        Returns the draws and the row each was drawn at.
        """
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        width = int(self.additive.size + self.multiplicative.size)
        rows = np.asarray(covariate_rows(Zp, width), dtype=float)

        def invert(U: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
            H = self.Hf(self.x, row) if self.x.size else np.zeros(0)
            out = step_draws(H, self.x, U)
            # A draw past where the fit stopped is unknown, not "outlived".
            if np.isfinite(self.stopped_at):
                out = np.where(np.isinf(out), np.nan, out)
            return out

        return draws_by_row(size, rows, random_state, invert)

    def _H_se(
        self,
        t: npt.NDArray,
        X: npt.NDArray,
        Zm: npt.NDArray,
        H: npt.NDArray,
        risk: npt.NDArray,
    ) -> npt.NDArray:
        """The delta-method standard error of ``H = e^{beta'Zm} X'A(t)``."""
        _, C, D = self._curves()
        V = np.where(np.isnan(self._cov), 0.0, self._cov)
        g_A = risk[:, None] * X
        g_b = H[:, None] * Zm
        var = (
            np.einsum("ia,iab,ib->i", g_A, self._at(C, t), g_A)
            + 2 * np.einsum("ia,iap,ip->i", g_A, self._at(D, t), g_b)
            + np.einsum("ip,pq,iq->i", g_b, V, g_b)
        )
        var = np.where(self._index(t) >= 0, var, 0.0)
        return np.sqrt(np.maximum(var, 0.0))

    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "mixed",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on a unit's predicted ``sf``, ``ff`` or
        ``Hf``.

        ``method='wald'`` (the default): the delta-method standard error
        of the cumulative hazard (see the module docstring), on the scale
        ``bound_type``: ``"log-log"`` bounds ``log H``, ``"log"`` bounds
        ``log S`` and ``"plain"`` bounds ``S``, as for ``CoxPH.cb``;
        ``"mixed"`` (the default) takes the survival's upper end from
        ``"log"`` and its lower end from ``"log-log"``, held where the
        estimate is below ``z`` standard errors, as log-log's own then falls
        to 0. With the additive part the baseline alone the first three are
        ``CoxPH``'s bounds (Breslow ties). Where the estimated hazard has not
        risen above 0 the bounds of ``H`` are from 0 to ``e z`` standard
        errors (``z`` of them by ``"log-log"`` and ``"log"``).

        ``method='bootstrap'``: the case bootstrap's percentile interval,
        the units refitted as for :meth:`param_cb` (``n_boot`` resamples,
        1000 if left out, seeded by ``random_state``), the bounds at each
        time the ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of the
        refits' ``on`` there. A refit's value is missing, and left out of
        that time's interval, where it has none: past where its fit
        stopped (:attr:`stopped_at`), where ``Z`` uses a coefficient it
        could not estimate (counted in one warning), or past its own last
        observed time (no unit is at risk there). Past the model's
        last time the bounds are those at it, as the curve holds its
        value. ``bound_type`` does not apply to it.

        There is no likelihood-ratio bound: no likelihood-ratio limit is
        proved for Scheike and Zhang's (2002) estimator.
        """
        check_option("on", on, _ON)
        on = _ON_ALIASES.get(on, on)
        check_option("bound", bound, BOUNDS)
        check_option("bound_type", bound_type, ADDITIVE_BOUND_TYPES)
        method = self._check_method("cb", method)
        check_alpha_ci(alpha_ci)
        if method == "bootstrap":
            return self._bootstrap_cb(
                x, Z, on, alpha_ci, bound, n_boot, random_state
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        x_arr = np.asarray(x, dtype=float)
        shape = x_arr.shape
        t = np.atleast_1d(x_arr).ravel()
        H_star, H, X, Zm, t, risk = self._cumulative_hazard(t, Z)
        if t.size != x_arr.size:
            shape = t.shape
        # (of the estimate itself: with its running maximum in one term, the
        # band moved with the origin of a covariate where the estimate falls)
        se = self._H_se(t, X, Zm, H, risk)
        z = norm.isf(alpha_ci / 2 if bound == "two-sided" else alpha_ci)
        lo, hi = survival_bounds(H_star, se, z, bound_type)
        if bound != "two-sided":
            upper_H = (bound == "upper") != (on == "sf")
            lo = hi = hi if upper_H else lo
        if on == "sf":
            lo, hi = np.exp(-hi), np.exp(-lo)
        elif on == "ff":
            lo, hi = -np.expm1(-lo), -np.expm1(-hi)
        if bound == "two-sided":
            return np.stack([lo, hi], axis=-1).reshape(shape + (2,))
        return lo.reshape(shape)[()]

    # -- the bootstrap ----------------------------------------------------

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "mixed",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantile :meth:`qf` at covariates ``Z``:
        the time by which a fraction ``p`` of such units has failed.

        ``method="wald"`` (the default) reads them from the pointwise
        bounds of the survival curve, as Brookmeyer and Crowley (1982) do
        for the Kaplan-Meier: the times at which the interval of
        :meth:`cb` (on its ``bound_type``) holds ``1 - p``.
        ``method="bootstrap"`` is the percentile interval of the refits'
        own quantiles. An end that the data do not reach, as censoring can
        leave the upper one, is ``nan``: the interval is open there.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure.
        Z : array like or DataFrame
            The covariates: one row for every ``p``, or a row for each.
        alpha_ci, bound, bound_type, method, n_boot, random_state
            As for :meth:`cb`.

        Returns
        -------
        numpy array
            The bounds, in the shape of ``p``, with ``[lower, upper]`` on a
            last axis for a two-sided bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxAalen
        >>> rng = np.random.default_rng(1)
        >>> group = np.tile([0.0, 1.0], 100)
        >>> age = rng.normal(0, 1, 200)
        >>> rate = (0.5 + 0.5 * group) * np.exp(0.4 * age)
        >>> x = rng.exponential(size=200) / rate
        >>> model = CoxAalen.fit(
        ...     x, np.column_stack([group, age]), additive=[0]
        ... )
        >>> model.qf(0.5, [[0, 0], [1, 0]]).round(2)
        array([1.16, 0.57])
        >>> model.quantile_cb(0.5, [[0, 0], [1, 0]]).round(2)
        array([[0.79, 1.48],
               [0.42, 0.74]])
        """
        check_option("bound", bound, BOUNDS)
        check_option("bound_type", bound_type, ADDITIVE_BOUND_TYPES)
        method = self._check_method("quantile_cb", method)
        check_alpha_ci(alpha_ci)
        width = int(self.additive.size + self.multiplicative.size)
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        check_covariate_width(Zp, self._all_names)
        rows = np.asarray(covariate_rows(Zp, width), dtype=float)
        u, rows, _ = paired_probabilities(p, rows)
        uniq, which = unique_rows(rows)
        if method == "bootstrap":
            # (every row's curve from one set of refits)
            size = self.x.size
            curves = self._bootstrap_curves(
                np.tile(self.x, uniq.shape[0]),
                np.repeat(uniq, size, axis=0),
                "sf",
                n_boot,
                random_state,
            ).reshape(-1, uniq.shape[0], size)
            draws = np.full((curves.shape[0], u.size), np.nan)
            for k in range(uniq.shape[0]):
                at = which == k
                draws[:, at] = quantiles_of_draws(self.x, curves[:, k], u[at])
            return interval_of_quantiles(
                draws, u, alpha_ci, bound, "method='wald'"
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)

        def sf_bound(k: int, side: str, level: float) -> npt.NDArray:
            return self.cb(
                self.x,
                uniq[k],
                alpha_ci=level,
                bound=side,
                bound_type=bound_type,
            )

        return inverted_bounds(sf_bound, self.x, u, which, alpha_ci, bound)

    def _check_method(self, name: str, method: Any) -> str:
        """The ``method`` of ``cb`` and ``param_cb``: ``'wald'``, or
        ``'bootstrap'`` where the model holds its data."""
        reason = (
            None
            if self._fit_data is not None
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
                "the model is fitted by Scheike and Zhang's (2002) score "
                "equations, the additive part by least squares, and no "
                "likelihood-ratio limit is proved for that estimator "
                "(Martinussen and Scheike 2006, ch. 7, give Wald and "
                "resampling inference)",
                "method='wald' (the default); where the additive part is "
                "the baseline alone, fit CoxPH, whose bounds take "
                "method='lr'",
            ),
            bootstrap=reason,
            bca=(
                NO_BCA_QUANTILE
                if name == "quantile_cb" and reason is None
                else None
            ),
        )

    def _resampling(self) -> Resampling:
        """The case bootstrap (:mod:`surpyval._bootstrap`): the units drawn
        with replacement, each with its time, censoring, entry and
        covariates, and the model refitted to each resample with the same
        additive covariates, ``tol`` and ``max_iter``."""
        assert self._fit_data is not None
        x, c, n, tl, Z = self._fit_data
        additive = [int(j) for j in self.additive]
        tol, max_iter = self._fit_options

        def refit(resample: Resample) -> CoxAalenModel:
            keep = resample.counts > 0
            return CoxAalen._fit(
                x[keep],
                Z[keep],
                c[keep],
                resample.counts[keep].astype(float),
                tl[keep],
                additive,
                tol,
                max_iter,
                refuse=False,
            )

        return Resampling(n, refit)

    def _bootstrap_param_cb(
        self, alpha_ci: float, bound: str, n_boot: Any, random_state: Any
    ) -> npt.NDArray:
        """``param_cb(method='bootstrap')`` of every coefficient, one row
        each."""
        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        fits = bootstrap_draws(
            self._resampling(),
            # (a coefficient that ran off enters at its limit, #1683)
            lambda fit: at_limit(fit.beta, fit._ran_off),
            n_boot,
            random_state,
        )
        fits.warn(
            likelihood=False,
            advice="the resamples that fail are left out; if many are, use "
            "method='wald'",
        )
        draws = fits.values.reshape(-1, self.beta.size)
        # (an aliased coefficient, which the model itself does not
        # estimate, is not counted: param_cb says so of it)
        missing = np.sum(np.isnan(draws), axis=0)
        missing[np.isnan(self.beta)] = 0
        warn_unestimated(missing, draws.shape[0], self.parameter_names)
        return percentile_interval(
            draws,
            alpha_ci,
            bound,
            self.beta,
            nan_skip=True,
            instead="method='wald'",
            alternative="method='wald'",
        )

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
        x_arr = np.asarray(x, dtype=float)
        shape = x_arr.shape
        t = np.atleast_1d(x_arr).ravel()
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        check_covariate_width(Zp, self._all_names)
        width = int(self.additive.size + self.multiplicative.size)
        rows = np.asarray(covariate_rows(Zp, width), dtype=float)
        check_paired_rows(t.size, rows.shape[0], grid=False)
        if t.size == 1 and rows.shape[0] > 1:
            t = np.repeat(t, rows.shape[0])
            shape = t.shape
        rows = np.broadcast_to(rows, (t.size, width))
        # Past the model's last time the curve holds its value there.
        assert self._fit_data is not None
        q = np.minimum(t, float(np.max(self._fit_data[0])))
        draws = self._bootstrap_curves(q, rows, on, n_boot, random_state)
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

    def _bootstrap_curves(
        self,
        t: npt.NDArray,
        rows: npt.NDArray,
        on: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The refits' ``on`` at each time of ``t``, paired with the
        covariate ``rows``, a refit a row: ``nan`` past its own last time
        and where it could not estimate a coefficient that the row uses."""
        assert self._fit_data is not None
        width = rows.shape[1]
        return curve_draws(
            self._resampling(),
            t,
            rows != 0,
            on,
            check_n_boot(1000 if n_boot is None else n_boot),
            random_state,
            lambda fit: fit._cumulative_hazard(t, rows)[0],
            lambda fit: np.isin(np.arange(width), fit.aliased),
            lambda fit: float(np.max(fit._fit_data[0])),
            self._all_names,
            np.isin(np.arange(width), self.aliased),
        )

    # -- concordance ------------------------------------------------------

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        # the mean over the ages of failure, as AalenAdditive's
        (X, Zm), (A, _, _) = self._design(*self._rows(Z)), self._curves()
        mean = A.mean(axis=0) if A.shape[0] else np.zeros(X.shape[1])
        risk = (X @ mean) * np.exp(Zm @ self._coef())
        return np.broadcast_to(risk, x.shape)

    def _concordance_data(self) -> tuple | None:
        if self._fit_data is None:
            return None
        x, c, n, _, Z = self._fit_data
        return (x, c, n, Z)

    # -- serialisation ----------------------------------------------------

    _model_tag = "CoxAalenModel"
    _model_kind = "a Cox-Aalen model"
    _dict_notes = """
        The event times, ``A`` and its covariances (and, with a covariate
        far from 0, those about its median, ``middle``), ``beta`` and its
        covariances, the additive and multiplicative columns, the
        aliased columns and the covariates' names. Every prediction and
        bound round-trips; the fitted rows (for :meth:`concordance`
        without data) are not stored.
    """
    _fields = (
        Field("x", ARRAY),
        Field("A", ARRAY),
        Field("A_cov", ARRAY, attr="_A_cov"),
        Field("A_beta_cov", ARRAY, attr="_A_beta_cov"),
        Field("middle", ARRAY, attr="_middle", optional=True),
        Field("A_middle", ARRAY, attr="_A_middle", optional=True),
        Field("A_cov_middle", ARRAY, attr="_A_cov_middle", optional=True),
        Field(
            "A_beta_cov_middle",
            ARRAY,
            attr="_A_beta_cov_middle",
            optional=True,
        ),
        # Schema 8: a reader without ``middle`` would take the curves at 0
        # that no float holds for 0, and predict that nothing ever fails.
        Field(
            "middle_only",
            RAW,
            optional=True,
            get=lambda m: None if m._held_at_0() else True,
            since=SCHEMA_CURVES_AT_THE_MIDDLE,
            read=False,
        ),
        Field("beta", ARRAY),
        Field("covariance", ARRAY, attr="_cov"),
        Field("robust_covariance", ARRAY, attr="_robust_cov"),
        Field("additive", INTS),
        Field("multiplicative", INTS),
        Field("aliased", INTS, attr="_aliased", get=lambda m: m.aliased),
        Field("n_iter", INT),
        Field("converged", BOOL),
        Field("stopped_at", NAN, default=np.nan),
        COVARIATE_META,
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> CoxAalenModel:
        q, p = values["additive"].size + 1, values["multiplicative"].size
        k = values["x"].size
        values["A"] = values["A"].reshape(k, q)
        values["_A_cov"] = values["_A_cov"].reshape(k, q, q)
        values["_A_beta_cov"] = values["_A_beta_cov"].reshape(k, q, p)
        if values.get("_middle") is not None:
            for name, shape in (
                ("_A_middle", (k, q)),
                ("_A_cov_middle", (k, q, q)),
                ("_A_beta_cov_middle", (k, q, p)),
            ):
                values[name] = values[name].reshape(shape)
        beta = values["beta"].reshape(p)
        values["beta"] = values["params"] = values["coef"] = beta
        values["_cov"] = values["_cov"].reshape(p, p)
        values["_robust_cov"] = values["_robust_cov"].reshape(p, p)
        return cls()


@refuses_fit_bayes(
    "CoxAalen",
    NO_FINITE_BASELINE,
    "Use WeibullPH.fit_bayes for the multiplicative covariates (or "
    "RoystonParmarPH.fit_bayes, a spline baseline), or "
    "WeibullAH.fit_bayes for the additive ones.",
)
class CoxAalen_(FitterRepr):
    r"""
    The Cox-Aalen model (Scheike and Zhang 2002): multiplicative Cox terms
    acting on an additive Aalen baseline with time-varying effects,

    .. math::
        h(x \mid Z) = \{X' \alpha(x)\}\, e^{\beta' Z_m}.

    ``additive`` names the columns of ``Z`` in the additive part (with the
    baseline); the others are multiplicative. With none additive it is
    ``CoxPH`` (Breslow ties); with every column additive, ``AalenAdditive``.
    ``CoxAalen`` is an instance of this class; its ``fit`` returns a
    :class:`CoxAalenModel`.
    """

    fitter_kind = "semi-parametric Cox-Aalen fitter"

    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        additive: Any = None,
        tol: float = 1e-10,
        max_iter: int = 100,
    ) -> CoxAalenModel:
        """
        Fit the Cox-Aalen model.

        Parameters
        ----------
        x : array like
            The times of the events and censorings, at or above 0.
        Z : array like
            The covariates, one row per observation (both parts). Rows with
            a missing or infinite covariate are dropped, with a warning. A
            constant column, or one that is a linear combination of the
            others, is aliased: its coefficient (or column of ``A``) is
            ``nan``, predictions take it as 0, and one warning names it. A
            power of a covariate far from 0 for its range (the square of a
            date) is so nearly a line that it can be taken for one: subtract
            a constant first. A multiplicative column whose coefficient the
            data do not determine (the additive part accounts for it among
            the units at risk at every event) is refused by name.
        c : array like, optional
            Censoring flags: 0 observed (an event), 1 right censored.
            Defaults to all observed.
        n : array like, optional
            The count of each row. Defaults to 1 each.
        tl : array like, optional
            Each row's entry time (left truncation): it is at risk on
            ``(tl, x]``. Defaults to 0.
        additive : int, str or list, optional
            The columns of ``Z`` whose effects are additive and change with
            time, by position (or by name for a DataFrame ``Z``). The
            others are multiplicative (hazard ratios). Defaults to none:
            the additive part is the baseline alone, Cox's model.
        tol : float, optional
            Newton's method stops when a step moves every coefficient by
            less than ``tol`` (relative to their size, plus 1). Default
            1e-10.
        max_iter : int, optional
            The most Newton steps. Default 100.

        Returns
        -------
        CoxAalenModel
            The fitted model; a warning is raised if Newton's method did
            not converge.

        Raises
        ------
        ValueError
            If no finite coefficients exist, naming the covariates: with
            no additive covariates, or ones that only divide the units
            into groups (a 0/1 column, a factor's indicators), every
            failure has the highest (or lowest) value of a multiplicative
            covariate among the units at risk in its group, as when
            nothing failed in one group of units. With other additive
            covariates that does not prove it, so the fit searches, and
            warns if a coefficient runs off (its standard error is then
            ``nan``).

        Examples
        --------
        A binary covariate doubling the hazard, and a second adding 0.1 to
        it for the first two time units only:

        >>> import numpy as np
        >>> from surpyval import CoxAalen
        >>> rng = np.random.default_rng(5)
        >>> N = 2000
        >>> z, a = rng.binomial(1, 0.5, (2, N)).astype(float)
        >>> e = rng.exponential(size=N) / np.exp(np.log(2) * z)
        >>> early = 0.1 + 0.1 * a
        >>> t = np.where(e < 2 * early, e / early, 2 + (e - 2 * early) / 0.1)
        >>> c = (t > 8).astype(int)
        >>> model = CoxAalen.fit(np.minimum(t, 8), np.c_[z, a], c=c,
        ...                      additive=[1])
        >>> model.beta.round(2)
        array([0.71])
        >>> model.cumulative_coefficients([2, 6]).round(2)
              baseline  coef_1
        time
        2.0       0.22    0.18
        6.0       0.59    0.19

        The truth is ``beta = log 2 = 0.69``, ``A_0(t) = 0.1 t`` and
        ``A_1(t) = 0.1 min(t, 2)``.
        """
        names: list[str] = []
        if type(Z).__name__ == "DataFrame":
            names = [str(col) for col in getattr(Z, "columns")]
        width = int(np.shape(Z)[1]) if np.ndim(Z) == 2 else 1
        positions = _additive_positions(additive, width, names)
        return self._fit(x, Z, c, n, tl, positions, tol, max_iter)

    @dataframe_covariates
    def _fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None,
        n: npt.ArrayLike | None,
        tl: npt.ArrayLike | None,
        additive: list,
        tol: float,
        max_iter: int,
        refuse: bool = True,
    ) -> CoxAalenModel:
        """:meth:`fit`, with the additive columns by position. A bootstrap's
        refit does not ``refuse`` data with no finite coefficient: it is a
        draw of the estimator, whose curves tend to a limit as the
        coefficient runs off (:mod:`surpyval._bootstrap`)."""
        x_a, c_a, n_a, tl_a, Z_a = _validate(x, Z, c, n, tl)
        width = Z_a.shape[1]
        add = np.asarray(additive, dtype=int)
        mult = np.setdiff1d(np.arange(width), add)
        aliased = _aliased(Z_a, n_a)
        if aliased.size:
            warn_aliased(
                aliased,
                "they do not vary beyond a combination of the other "
                "columns (a constant column, which the baseline absorbs, "
                "or a linear combination of the others)",
            )
        add_k = np.setdiff1d(add, aliased)
        mult_k = np.setdiff1d(mult, aliased)
        # (each part in units of its own: a date in days, squared, leaves no
        # digits for what tells the units apart, and e^{beta'Z} no float)
        added, scaled = own_units(Z_a[:, add_k]), own_units(Z_a[:, mult_k])
        X = added.U
        Zm = scaled.U[:, 1:]
        times = _event_times(x_a, c_a, n_a, tl_a, X)
        if times.size == 0:
            raise ValueError(
                "CoxAalen could not estimate the additive part at any event "
                "time: too few units are at risk to separate the additive "
                "covariates. Make fewer of them additive."
            )
        stopped_at = warn_if_stopped(
            "CoxAalen",
            x_a,
            c_a,
            n_a,
            tl_a,
            times,
            "Make fewer covariates additive, or end the analysis at that "
            "time.",
        )
        last = float(times[-1])
        if mult_k.size:
            groups = additive_groups(X)
            rows = x_a, c_a, n_a, tl_a
            none = _undetermined(*rows, X, Zm, times, groups)
            if none.size:
                _raise_undetermined(mult_k[none], X.shape[1] > 1)
            if refuse and groups is not None:
                _refuse_runoff(*rows, scaled, last, groups, mult_k)
        beta_k, pieces, n_iter, converged = _solve(
            x_a, c_a, n_a, tl_a, X, Zm, times, tol, max_iter
        )
        off = np.zeros(0, dtype=int)
        I_inv = np.zeros((0, 0))
        if mult_k.size:
            _, unit = _units(Zm, c_a, n_a, x_a, last)
            # Run off: a hazard ratio beyond FAR between two units, and
            # less information left than _RUNOFF_INFO of one failure's
            far = np.ptp(Zm @ beta_k) > FAR
            floor = _rounding(x_a.size)
            if far:
                failures = n_a[(c_a == 0) & (x_a <= last)].sum()
                floor = max(floor, _RUNOFF_INFO / float(failures))
            off, I_inv = _collapsed(pieces["I"], unit, floor)
            if off.size and not far:
                raise ValueError(
                    "CoxAalen's information matrix is singular where its "
                    f"search ended ({_at((beta_k / scaled.size)[off])}), so "
                    "the data do not "
                    "settle the coefficient(s) of covariate column(s) "
                    f"{describe_columns(mult_k[off])} of Z. Remove the "
                    "column(s), or make fewer covariates additive."
                )
        if off.size:
            converged = False
            ran = beta_k / scaled.size
            _warn_runoff(*rows, scaled, last, ran, off, n_iter, mult_k)
        elif not converged:
            stuck = n_iter < max_iter
            warnings.warn(
                "CoxAalen's Newton's method "
                + (
                    f"stopped after {n_iter} steps, where no step brings "
                    "the score nearer 0"
                    if stuck
                    else f"did not converge in {max_iter} steps"
                )
                + "; returning the last estimate. "
                + ("" if stuck else "Raise max_iter, or ")
                + ("M" if stuck else "m")
                + "ake fewer covariates additive."
            )
        q, p = X.shape[1], Zm.shape[1]
        scale = np.exp(-pieces["shift"])
        A = np.cumsum(pieces["dA"], axis=0) * scale
        C = np.cumsum(pieces["dC"], axis=0) * scale**2
        K = np.cumsum(pieces["dK"], axis=0) * scale
        P = np.cumsum(pieces["dP"], axis=0) * scale
        if p:
            if not off.size:
                I_inv = np.linalg.inv(pieces["I"])
            V = I_inv @ pieces["S"] @ I_inv.T
            B = _robust_middle(
                x_a, c_a, n_a, tl_a, X, Zm, beta_k, times, pieces
            )
            V_rob = I_inv @ B @ I_inv.T
            KI = np.einsum("kap,pq->kaq", K, I_inv.T)
            A_cov = (
                C
                - np.einsum("kap,kbp->kab", KI, P)
                - np.einsum("kap,kbp->kab", P, KI)
                + np.einsum("kap,pq,kbq->kab", P, V, P)
            )
            AB = KI - np.einsum("kap,pq->kaq", P, V)
        else:
            V = V_rob = np.zeros((0, 0))
            A_cov, AB = C, np.zeros((times.size, q, 0))
        # From those units to the ones given, about the covariates' middle
        back, size = added.back, scaled.size
        A, A_cov, AB = A @ back.T, back @ A_cov @ back.T, back @ AB / size
        A_cov = 0.5 * (A_cov + np.swapaxes(A_cov, 1, 2))
        beta_k = beta_k / size
        V, V_rob = (v / np.outer(size, size) for v in (V, V_rob))
        about = (A, A_cov, AB)
        middle = np.zeros(width)
        middle[add_k], middle[mult_k] = added.centre, scaled.centre
        if middle.any():
            centres = added.centre, scaled.centre
            A, A_cov, AB = _at_0(A, A_cov, AB, beta_k, V, centres)
        for cov in (V, V_rob):
            cov[off, :] = cov[:, off] = np.nan

        # Back to every column, nan at the aliased ones.
        add_pos = np.r_[0, 1 + np.searchsorted(add, add_k)].astype(int)
        mult_pos = np.searchsorted(mult, mult_k).astype(int)
        Q, Pm, k = add.size + 1, mult.size, times.size

        def whole(
            A: npt.NDArray, cov: npt.NDArray, cross: npt.NDArray
        ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
            every = np.arange(k)
            out = np.full((k, Q), np.nan)
            out[:, add_pos] = A
            covs = np.full((k, Q, Q), np.nan)
            covs[np.ix_(every, add_pos, add_pos)] = cov
            crosses = np.full((k, Q, Pm), np.nan)
            crosses[np.ix_(every, add_pos, mult_pos)] = cross
            return out, covs, crosses

        model = CoxAalenModel()
        model.x = times
        model.A, model._A_cov, model._A_beta_cov = whole(A, A_cov, AB)
        if middle.any():
            model._middle = middle
            curves = whole(*about)
            model._A_middle, model._A_cov_middle = curves[:2]
            model._A_beta_cov_middle = curves[2]
        model.beta = np.full(Pm, np.nan)
        model.beta[mult_pos] = beta_k
        model.params = model.coef = model.beta
        model._cov = np.full((Pm, Pm), np.nan)
        model._cov[np.ix_(mult_pos, mult_pos)] = V
        model._robust_cov = np.full((Pm, Pm), np.nan)
        model._robust_cov[np.ix_(mult_pos, mult_pos)] = V_rob
        model.additive = add
        model.multiplicative = mult
        model._aliased = aliased
        model.n_iter = n_iter
        model.converged = converged
        model._ran_off = mult_pos[off]
        model._fit_data = (x_a, c_a, n_a, tl_a, Z_a)
        model._fit_options = (tol, max_iter)
        model.stopped_at = stopped_at
        return model

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        additive: Any = None,
        formula: str | None = None,
        tol: float = 1e-10,
        max_iter: int = 100,
    ) -> CoxAalenModel:
        """
        Fit the Cox-Aalen model from a pandas DataFrame. See :meth:`fit`;
        ``Z_cols`` or ``formula`` selects the covariates and ``additive``
        names those (among them) whose effects are additive.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        check_columns(df, x_col=x_col, c_col=c_col, n_col=n_col, tl_col=tl_col)
        design = FrameDesign(df, Z_cols, formula, drop_missing=True)
        names = list(design.feature_names or [])
        positions = _additive_positions(additive, len(names), names)
        return design.fit(
            self.fit,
            design.column(x_col),
            design.Z,
            c=design.column(c_col),
            n=design.column(n_col),
            tl=design.column(tl_col),
            additive=positions,
            tol=tol,
            max_iter=max_iter,
        )


CoxAalen = CoxAalen_()
