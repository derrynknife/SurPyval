r"""``CoxPH``'s full-likelihood route: the proportional hazards model with
a non-parametric maximum-likelihood (NPMLE) baseline, for data the partial
likelihood cannot take -- left- or interval-censored rows, right
truncation -- with one cause or several (cause-specific hazards).

``CoxPH.fit`` comes here when a row is left censored (``c = -1``),
interval censored (``c = 2``) or right truncated (finite ``tr``); exact
and right-censored data, with or without left truncation, keep the
partial likelihood. The fitted model is a :class:`CoxNPMLEModel`, and
its ``estimator`` says which route was taken (``"NPMLE"``).

The model
---------
Each cause :math:`k` has its own hazard,
:math:`\lambda_k(t \mid Z) = \lambda_{0k}(t)\, e^{\beta_k' Z}`, and the
probability of having had no event of any cause by :math:`t` is
:math:`S(t \mid Z) = \exp(-\sum_k \Lambda_k(t \mid Z))`. Each baseline is
a step function on the Turnbull intervals of the data, and all are
fitted together with the coefficients in one likelihood (see
``_cs_npmle``). Every row is used as it was seen: a failure from cause
:math:`k` somewhere in :math:`(l, r]` contributes the probability of
failing from cause :math:`k` there, :math:`\int_l^r S(t^- \mid Z)\,
d\Lambda_k(t \mid Z)`; a right-censored row :math:`S(l \mid Z)`; a
failure with no recorded cause (with ``masked="include"``) the sum over
the causes; and a row seen only because its event fell in its window
:math:`(t_l, t_r]` is divided by the probability of that,
:math:`S(t_l \mid Z) - S(t_r \mid Z)`.

The window uses the all-cause survival because delayed entry and right
truncation select units on their first event of *any* cause: a unit
enters at :math:`t_l` only if no event of any cause has happened by
then, and is in a right-truncated sample only if its event (of whichever
cause) happened by :math:`t_r`. This is the competing-risks truncated
likelihood of Hudgens, Satten and Longini (2001); truncation on one
cause's event alone is a different design and is not offered.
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
    bootstrap_covariance,
    bootstrap_draws,
    check_n_boot,
    check_refits,
    offered_alternative,
    percentile_interval,
)
from surpyval.serialisation import (
    ARRAY,
    BOOL,
    FLOAT,
    INT,
    Codec,
    Field,
    Maximum,
    SerialisableMixin,
    declared_from_dict,
    declared_to_dict,
    to_native,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.univariate.nonparametric._turnbull_npmle import (
    DOES_NOT_EXIST,
    EXISTS,
    NOT_UNIQUE,
)
from surpyval.univariate.regression.regression_data import COVARIATE_META
from surpyval.utils import xcnt_handler
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import (
    check_covariate_rows,
    finite_covariate_mask,
)
from surpyval.utils.linalg import finite_pinv, wald_bound_on_support
from surpyval.utils.no_maximum import reached, warn_no_maximum, warn_unverified
from surpyval.utils.rows_as_read import known_to_have_failed
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
    numeric_array,
)
from surpyval.utils.silent_rows import says_nothing
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import (
    wald_by_name_needs_a_maximum,
    wald_needs_a_maximum,
)
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

from .._aliasing import (
    aliased_bound,
    aliased_columns,
    constant_columns,
    warn_aliased,
)
from .._baseline_exists import (
    UNUSED,
    hazards_exist,
    unused_by_curve,
    unused_by_steps,
)
from .._baseline_runoff import atom_rows, curve_rows
from .._bootstrap import bound_method
from .._concordance import ConcordanceMixin
from .._fit_skeleton import LOG_MAX, baseline_at_origin_error, covariate_center
from .._global_test import lr_test_result
from .._prediction import (
    ConditionalSurvivalMixin,
    paired_probabilities,
    step_quantiles,
    unique_rows,
)
from .._step_mean import StepRestrictedMeanMixin
from .._summary import coefficient_names, coefficient_repr, coefficient_table
from ..life_at import AtCovariatesMixin, draws_by_quantile
from ..regression_data import (
    LinearPredictorMixin,
    check_covariate_width,
)
from ..semi_parametric_regression_model import hazard_steps
from . import _concave_baseline
from . import _cs_npmle as engine
from . import _profile_cover
from .cox_separation import LEAVE_OUT, refuse_if_separated

if TYPE_CHECKING:
    import pandas as pd

#: The profile likelihood's second differences step ``PROFILE_STEP /
#: sqrt(N)`` standard deviations of each covariate (as ``IntervalCoxPH``).
PROFILE_STEP = 1.0
#: The Newton decrement a profile-likelihood point is solved to: its value
#: is then within about 1e-9 of the maximum over the baselines, against
#: differences of order 0.1 at the curvature's step (a relative error of
#: about 1e-8 in a standard error).
PROFILE_TOL = 1e-9
COVARIANCE_METHODS = ("profile", "bootstrap")
MASKED = ("refuse", "include")
#: What each value of ``masked`` does, for its refusal.
MASKED_NOTE = (
    "'refuse' (the default) refuses a failure with no cause; 'include' "
    "counts it as a failure from some cause in its window."
)
#: What ``estimator`` says for each of ``CoxPH``'s routes (as
#: ``CompetingRisks`` says "Aalen-Johansen" or "NPMLE").
NPMLE = "NPMLE"
PARTIAL_LIKELIHOOD = "partial likelihood"
_CB_ON = ("sf", "ff", "Hf", "cif", "R", "F")


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def two_columns(x: Any) -> Any:
    """``x`` with a mix of single times and ``[left, right]`` pairs (a
    ragged list) as two columns, a single time ``t`` as ``[t, t]``; any
    other ``x`` as given."""
    if isinstance(x, (list, tuple)) and any(
        isinstance(v, (list, tuple, np.ndarray)) for v in x
    ):
        if not all(isinstance(v, (list, tuple, np.ndarray)) for v in x):
            return np.array(
                [
                    (
                        list(v)
                        if isinstance(v, (list, tuple, np.ndarray))
                        else [v, v]
                    )
                    for v in x
                ],
                dtype=float,
            )
    return x


def needs_full_likelihood(
    x: Any, c: Any, tr: Any, masked: str = "refuse"
) -> bool:
    """Whether ``CoxPH.fit`` must take the full-likelihood route: a left-
    or interval-censored row, an interval given as two different times, a
    masked cause to include, or a finite right-truncation time.

    The first filter is ``CompetingRisks``' own (``windowed_input``):
    data it reads as windows may hold such rows. Two-column ``x`` whose
    every pair is one time, with flags 0 and 1 only, is exact and
    right-censored data, and keeps the partial likelihood."""
    from surpyval.univariate.competing_risks.nonparametric._ic_data import (
        windowed_input,
    )

    if tr is not None and np.any(np.isfinite(np.asarray(tr, dtype=float))):
        return True
    x = two_columns(x)
    if not windowed_input(x, c, None, None, masked):
        return False
    if masked == "include":
        return True
    if c is not None:
        c_arr = np.asarray(c, dtype=object)
        if np.isin(c_arr, (-1, 2)).any():
            return True
    try:
        x_arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return False
    if x_arr.ndim == 2 and x_arr.shape[1] == 2:
        both = np.all(np.isfinite(x_arr), axis=1)
        return bool(np.any(both & (x_arr[:, 0] != x_arr[:, 1])))
    return False


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------
class _Rows:
    """The rows as the fit uses them: ``xl``, ``xr`` (``-inf`` for a
    left-censored row's lower end, ``inf`` for a right-censored row's
    upper end, equal for an exact time), ``cause`` (index; -1 for none),
    ``n``, ``tl``, ``tr`` and ``Z``."""

    def __init__(self, xl, xr, cause, n, tl, tr, Z):  # type: ignore
        self.xl = np.asarray(xl, dtype=float)
        self.xr = np.asarray(xr, dtype=float)
        self.cause = np.asarray(cause, dtype=np.int64)
        self.n = np.asarray(n, dtype=float)
        self.tl = np.asarray(tl, dtype=float)
        self.tr = np.asarray(tr, dtype=float)
        self.Z = np.asarray(Z, dtype=float)

    def subset(self, counts: npt.NDArray) -> _Rows:
        keep = counts > 0
        return _Rows(
            self.xl[keep],
            self.xr[keep],
            self.cause[keep],
            counts[keep].astype(float),
            self.tl[keep],
            self.tr[keep],
            self.Z[keep],
        )

    @property
    def c(self) -> npt.NDArray:
        return np.where(
            self.xl == self.xr,
            0,
            np.where(np.isinf(self.xr), 1, np.where(np.isinf(self.xl), -1, 2)),
        )


def _objects(e: Any, N: int) -> npt.NDArray:
    out = np.empty(N, dtype=object)
    vals = list(e) if not isinstance(e, np.ndarray) else list(e.ravel())
    if len(vals) != N:
        raise ValueError(
            f"e must have one cause per row: got {len(vals)} for {N} rows."
        )
    for i, v in enumerate(vals):
        out[i] = v
    return out


def parse(
    x: Any,
    Z: Any,
    c: Any,
    n: Any,
    tl: Any,
    tr: Any,
    e: Any,
    masked: str,
) -> tuple[_Rows, list, bool]:
    """Check and read the data of the full-likelihood route. Returns the
    rows, the causes (one ``None`` cause without ``e``) and whether the
    fit has a single, unnamed cause."""
    from surpyval.univariate.competing_risks.labels import ordered_labels
    from surpyval.utils.data_formats import missing_events

    check_option("masked", masked, MASKED, MASKED_NOTE)
    x = two_columns(x)
    if c is not None and x is not None and np.ndim(x) == 2:
        # A right-censored row may be written [xl, inf] and a left-censored
        # one [-inf, xr]: read as the time alone, as the handler wants it.
        x = numeric_array(x, "x").copy()
        flags = np.asarray(c)
        if flags.shape == (x.shape[0],):
            x[flags == 1, 1] = x[flags == 1, 0]
            x[flags == -1, 0] = x[flags == -1, 1]
    x_h, c_h, n_h, t_h = xcnt_handler(
        x, c, n, tl=tl, tr=tr, group_and_sort=False
    )
    c_arr = np.asarray(c_h).astype(int)
    x_arr = np.asarray(x_h, dtype=float)
    if x_arr.ndim == 1:
        x_arr = np.column_stack([x_arr, x_arr])
    n_arr = np.asarray(n_h, dtype=float)
    t_arr = np.asarray(t_h, dtype=float)
    N = c_arr.size
    single = e is None
    if single:
        cause_obj = np.empty(c_arr.size, dtype=object)
        cause_obj[c_arr != 1] = "event"
    else:
        cause_obj = _objects(e, N)
        missing = missing_events(cause_obj)
        cause_obj[missing] = None
        if c is None:
            c_arr = np.where(missing & (c_arr == 0), 1, c_arr)
    Z_arr = np.asarray(Z, dtype=float)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)
    elif Z_arr.ndim != 2:
        raise ValueError("Covariate matrix must be two dimensional")
    check_covariate_rows(Z_arr, N)
    mask = finite_covariate_mask(Z_arr) & (n_arr > 0)
    x_arr, c_arr, n_arr, t_arr, Z_arr, cause_obj = (
        a[mask] for a in (x_arr, c_arr, n_arr, t_arr, Z_arr, cause_obj)
    )
    missing = np.array([v is None for v in cause_obj], dtype=bool)
    suspended = (c_arr == 1) & ~missing
    if suspended.any():
        from surpyval.utils.warnings import named, warn_suspension_types

        cause_obj[suspended] = None
        missing |= suspended
        warn_suspension_types(
            int(suspended.sum()),
            "rows " + named(np.flatnonzero(suspended).tolist()),
        )
    unknown = (c_arr != 1) & missing
    if unknown.any() and masked == "refuse":
        k = int(unknown.sum())
        raise ValueError(
            f"{k} failure{'' if k == 1 else 's'} (c = 0, -1 or 2) with no "
            "cause in e (masked causes). Give each failure its cause, or "
            "pass masked='include' to count such a row as a failure from "
            "some cause in its window (this assumes whether the cause was "
            "recorded does not depend on which cause it was). A row that "
            "had not failed is right censored: c = 1."
        )
    if single:
        causes: list = [None]
    else:
        causes = ordered_labels(cause_obj[~missing])
    if (
        not np.any(known_to_have_failed(c_arr, t_arr))
        or not causes
        or (not single and not np.any(~missing))
    ):
        raise ValueError(
            "CoxPH needs at least one row whose event is observed or "
            "bracketed (c = 0, -1 or 2), with its cause in e for a "
            "competing-risks fit; with every row right censored there is "
            "no baseline to estimate."
        )
    index = {k: i for i, k in enumerate(causes)}
    cause = np.full(c_arr.size, -1, dtype=np.int64)
    for i in np.flatnonzero(~missing):
        cause[i] = 0 if single else index[cause_obj[i]]
    if np.any(np.isnan(x_arr[c_arr != -1, 0])) or np.any(
        np.isnan(x_arr[c_arr != 1, 1])
    ):
        raise ValueError("CoxPH needs a time on every row (no NaN).")
    xl = np.where(c_arr == -1, -np.inf, x_arr[:, 0])
    xr = np.where(c_arr == 1, np.inf, x_arr[:, 1])
    xr = np.where(c_arr == 0, xl, xr)
    tl_arr = np.where(np.isfinite(t_arr[:, 0]), t_arr[:, 0], -np.inf)
    tr_arr = np.where(np.isfinite(t_arr[:, 1]), t_arr[:, 1], np.inf)
    return (
        _Rows(xl, xr, cause, n_arr, tl_arr, tr_arr, Z_arr),
        causes,
        single,
    )


def _aliased(rows: _Rows) -> tuple[npt.NDArray, npt.NDArray]:
    """The columns the likelihood cannot determine, and each column's
    scale for the no-maximum check, per cause: the cause's informative
    rows times the column's variance (``(K, p)``)."""
    Z, n = rows.Z, rows.n
    Zc = Z - covariate_center(Z, n)
    gram = (Zc * n[:, None]).T @ Zc
    aliased = aliased_columns(gram, Z, constant_columns(Z))
    K = max(int(rows.cause.max()) + 1, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.diag(gram) / float(np.sum(n))
    informative = np.array(
        [
            float(np.sum(n[(rows.cause == k) | (rows.cause < 0)]))
            for k in range(K)
        ]
    )
    aliased = np.union1d(aliased, _unused(rows, K)).astype(int)
    return aliased, informative[:, None] * var[None, :]


def _unused(rows: _Rows, K: int) -> npt.NDArray:
    """The columns of which every coefficient is equally good, as they are the
    same in all the units compared (:mod:`.._baseline_exists`)."""
    s = engine.build(rows.xl, rows.xr, rows.cause, rows.n, rows.tl, rows.tr, K)
    if s.verdict != EXISTS:
        return np.zeros(0, dtype=int)
    N, end = rows.n.size, s.left.size - 1
    a, b = s.a[:N], s.b[:N]
    if K == 1 and s.a.size == N:
        return unused_by_curve(np.where(b < end, b + 1, 0), a, rows.Z)
    # (a unit still running depends on nothing past its age)
    ran = (rows.cause < 0) & (b == end)
    first, last = a.copy(), np.where(ran, a - 1, b)
    first[:] = 0
    window = s.row[N:]
    first[window] = s.a[N:]
    closes = s.b[N:] < end
    last[window[closes]] = np.maximum(last[window[closes]], s.b[N:][closes])
    return unused_by_steps(first, last, s.allowed, rows.Z)


class _Fit:
    """One maximisation of the likelihood on ``rows``."""

    def __init__(self, rows: _Rows, K: int, kept: npt.NDArray, tol: float):
        self.rows = rows
        self.K = K
        self.kept = kept
        self.tol = tol
        self.mean = covariate_center(rows.Z, rows.n)
        self.s = engine.build(
            rows.xl, rows.xr, rows.cause, rows.n, rows.tl, rows.tr, K
        )
        Zc = (rows.Z - self.mean)[:, kept]
        self.lik = engine.Likelihood(self.s, Zc)
        zero = np.zeros((K, kept.size))
        with np.errstate(all="ignore"):
            start = engine.profile(
                self.lik, zero, self.lik.start(), tol=PROFILE_TOL
            )
            self.solution = (
                engine.maximise(self.lik, start.theta, tol=tol)
                if kept.size
                else start
            )

    @property
    def beta(self) -> npt.NDArray:
        return self.lik.split(self.solution.theta)[0]

    @property
    def d(self) -> npt.NDArray:
        return self.lik.split(self.solution.theta)[1]

    def profile_value(self, beta: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            return engine.profile(
                self.lik, beta, self.solution.theta, tol=PROFILE_TOL
            ).value

    def schur(self) -> npt.NDArray:
        """The coefficients' information with the baselines' positive
        increments profiled out (the scale of the no-maximum check)."""
        nb = self.lik.n_beta
        H = self.solution.der.hess
        theta = self.solution.theta
        free = np.concatenate([np.zeros(nb, bool), theta[nb:] > 0])
        Hbb = H[:nb, :nb]
        Hbd = H[:nb][:, free]
        Hdd = H[np.ix_(free, free)]
        # The baselines need not be unique at the maximum (mass can move
        # between neighbouring atoms at no cost there), so the increments'
        # block can be singular: its pseudo-inverse profiles out the
        # directions the likelihood sees.
        try:
            inner = (
                finite_pinv(Hdd, rcond=1e-10, hermitian=True) @ Hbd.T
                if free.any()
                else 0.0
            )
        except np.linalg.LinAlgError:
            return np.full(Hbb.shape, np.nan)
        return -(Hbb - Hbd @ inner)

    def profile_information(self) -> npt.NDArray:
        """The negative Hessian of the profile log-likelihood over the
        coefficients (flattened by cause), by second differences of
        ``PROFILE_STEP / sqrt(N)`` standard deviations of each
        covariate."""
        rows, kept, K = self.rows, self.kept, self.K
        p = kept.size
        beta = self.beta.ravel()
        k = beta.size
        N = float(np.sum(rows.n))
        Zc = (rows.Z - self.mean)[:, kept]
        sd = np.sqrt(np.dot(rows.n, Zc**2) / N)
        h = np.tile(PROFILE_STEP / np.sqrt(N) / np.where(sd > 0, sd, 1.0), K)
        f0 = self.solution.value
        info = np.zeros((k, k))
        eye = np.eye(k)

        def at(b: npt.NDArray) -> float:
            return self.profile_value(b.reshape(K, p))

        for i in range(k):
            up = at(beta + h[i] * eye[i])
            down = at(beta - h[i] * eye[i])
            info[i, i] = -(up - 2.0 * f0 + down) / h[i] ** 2
            for j in range(i):
                ei, ej = h[i] * eye[i], h[j] * eye[j]
                pp = at(beta + ei + ej)
                pm = at(beta + ei - ej)
                mp = at(beta - ei + ej)
                mm = at(beta - ei - ej)
                info[i, j] = info[j, i] = -(pp - pm - mp + mm) / (
                    4.0 * h[i] * h[j]
                )
        return info


def _inverse(info: npt.NDArray) -> npt.NDArray:
    k = info.shape[0]
    if k == 0:
        return np.zeros((0, 0))
    if not np.all(np.isfinite(info)):
        return np.full((k, k), np.nan)
    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        cov = finite_pinv(info)
    bad = ~(np.diag(cov) > 0)
    cov[bad, :] = np.nan
    cov[:, bad] = np.nan
    return cov


def _runaway(fit: _Fit, scale: npt.NDArray) -> npt.NDArray:
    """The kept coefficients (cause by cause) whose information has
    fallen below ``1e-4`` of their scale: they have run away, the
    likelihood still rising as they grow. The information is the profile
    likelihood's, the baseline profiled out: at a converged maximum the
    Schur complement of the joint Hessian gives it exactly; where the
    search stopped short it does not (a run-off whose baseline block is
    near singular can show a sizeable Schur complement on a profile that
    is flat), so it is the profile's own curvature there."""
    info = np.diag(
        np.atleast_2d(
            fit.schur()
            if fit.solution.converged
            else fit.profile_information()
        )
    )
    d0 = np.asarray(scale, dtype=float)[:, fit.kept].ravel()
    return np.flatnonzero(
        (d0 > 0) & ~(np.nan_to_num(info, nan=0.0) > 1e-4 * d0)
    )


def _has_maximum(fit: _Fit) -> bool:
    """Whether the data are proven to have a maximum
    (:mod:`.._baseline_exists`)."""
    if fit.s.verdict != EXISTS:
        return False
    Z = fit.rows.Z[:, fit.kept]
    return hazards_exist(fit.s, fit.rows.n, Z) is True


def _check_maximum(
    fit: _Fit, scale: npt.NDArray, names: list, warn: bool = True
) -> str:
    """The model's ``maximum`` and, with ``warn``, one warning when it is
    not ``"not proven"`` (``IntervalCoxPH``'s rule: a coefficient whose
    information has fallen below ``1e-4`` of its scale has run away)."""
    sol = fit.solution
    kept = fit.kept
    if kept.size:
        collapsed = _runaway(fit, scale)
        # (a baseline hazard on its way to infinity can hide the information)
        if collapsed.size and not _has_maximum(fit):
            if warn:
                warn_no_maximum(
                    "the likelihood keeps increasing as coefficient(s) {} "
                    "grow without bound, so the estimate is infinite (the "
                    "covariate separates the early events from the late "
                    "ones, as a level with no events of a cause "
                    "does)".format([names[i] for i in collapsed]),
                    "The reported value, its standard error and its "
                    "p-value are meaningless",
                    "consider removing or coarsening the covariate",
                )
            return "no finite maximum"
    if not sol.converged:
        if warn:
            warn_unverified(
                "The CoxPH full-likelihood fit",
                "the projected Newton iteration stopped after {} step(s) "
                "without reaching its tolerance".format(sol.n_iter),
                "check the covariates for extreme values, or rescale them",
            )
        return "unverified"
    return reached(True)


def _names(causes: list, single: bool, cols: list) -> list:
    if single:
        return list(cols)
    return [f"{k}: {c}" for k in causes for c in cols]


def _warn_tau(tau: float) -> None:
    warnings.warn(
        "Every row is right truncated, so no unit could be seen to fail "
        f"after {tau:g} (the largest truncation time). How many units "
        "fail after that cannot be told from these data, so the fit "
        f"takes every unit to fail by {tau:g}, as the Turnbull estimate "
        "does: its curves are those of units known to fail by then, and "
        f"are nan after {tau:g}. Fit a parametric model to extrapolate.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


#: The ways out of data on which a covariate separates the units known to
#: have failed from those known to be running.
WAYS = (
    f"{LEAVE_OUT}; or keep it in a parametric fit with a penalty, which takes "
    "the same rows: WeibullPH.fit(..., penalizer=0.1)."
)


def _refuse_runoff(
    rows: _Rows, causes: list, single: bool, kept: npt.NDArray
) -> None:
    """Refuse ``rows`` where the coefficients (of one of the ``causes``) of
    the columns ``kept`` are proven to run off with the baseline
    (:mod:`.._baseline_runoff`, with its proof); right-truncated rows are
    left to the search."""
    if not kept.size or np.any(np.isfinite(rows.tr)):
        return
    K = len(causes)
    s = engine.build(rows.xl, rows.xr, rows.cause, rows.n, rows.tl, rows.tr, K)
    if s.verdict != EXISTS:
        return
    N, last = rows.cause.size, s.left.size - 1
    # The rows' own terms come first, then those of the windows
    a, b, cause = s.a[:N], s.b[:N], rows.cause
    enters = np.zeros(N, dtype=np.int64)
    enters[s.row[N:]] = s.a[N:]
    every = np.arange(N)
    for k in range(K):
        # Of a row that reaches the last atom, only what is recorded there
        # says anything: that its cause was k, where another could have been
        shared = int(s.allowed[:, last].sum()) > 1
        if K == 1 and not np.any(enters > 0):
            failed = b < last
            found_rows, rises = curve_rows(
                np.where(failed, b + 1, 0), a, rows.Z
            )
        else:
            mine = (cause == k) | ((cause < 0) & (b < last))
            stop = b if shared else np.where(b == last, last - 1, b)
            at = np.flatnonzero(mine & (stop >= a))
            other = np.flatnonzero((cause >= 0) & (cause != k))
            # (the last atom at which that cause can strike)
            until = np.array(
                [
                    np.flatnonzero(s.allowed[cause[i], : b[i] + 1])[-1]
                    for i in other
                ],
                dtype=np.int64,
            )
            found = atom_rows(
                (at, a[at], stop[at]),
                (every, enters, a - 1),
                rows.Z,
                s.allowed[k],
                # (one whose interval holds the last atom may lie in that)
                (cause[at] == k) & (stop[at] == b[at]) & (b[at] < last),
                (other, a[other], until),
                b[at],
            )
            if found is None:
                continue
            found_rows, rises = found
        refuse_if_separated(
            found_rows,
            WAYS if K == 1 else f"{LEAVE_OUT}.",
            "kp",
            kept,
            rises=rises,
            what="the likelihood",
            event="every unit known to have failed "
            + ("" if single else f"from cause {to_native(causes[k])!r} ")
            + "by some time",
            among="the units known to be running then",
        )


def _climb_on(fit: _Fit) -> bool:
    """Take the fit to a higher peak, where one is seen along the profile
    (:func:`._profile_cover.higher_peak`), for one cause without right
    truncation: with late entry the likelihood can have two. Whether it
    did."""
    best = fit.solution
    peak = _profile_cover.higher_peak(
        _concave_baseline.rows_of_structure(fit.s, fit.rows.n),
        fit.lik.Z,
        fit.beta,
        best.value,
    )
    if peak is None:
        return False
    theta = fit.lik.join(peak[0], peak[1][None, :])
    with np.errstate(all="ignore"):
        found = engine.maximise(fit.lik, theta, tol=fit.tol)
    if not found.value > best.value:
        return False
    fit.solution = found
    return True


def _proven_gap(fit: _Fit) -> float | None:
    """How far the fit can be below the maximum, where it is proven to be
    the maximum (:mod:`._concave_baseline`)."""
    rows = fit.rows
    if fit.K > 1 and not _concave_baseline.places_do_not_matter(
        rows.xl, rows.xr, rows.cause
    ):
        # (a baseline that rises elsewhere may be better)
        return None
    return _concave_baseline.shortfall(
        _concave_baseline.rows_of_structure(fit.s, fit.rows.n),
        fit.lik.Z,
        fit.beta,
        fit.d,
    )


def fit_npmle(
    rows: _Rows,
    causes: list,
    single: bool,
    tol: float = 1e-10,
    center: bool = False,
    feature_names: list | None = None,
    warn_tau: bool = True,
    inference: bool = True,
) -> CoxNPMLEModel:
    """Fit the full-likelihood model to ``rows`` (see the module notes)."""
    K = len(causes)
    p = rows.Z.shape[1]
    aliased, scale = _aliased(rows)
    kept = np.setdiff1d(np.arange(p), aliased)
    # (a constant column is the baseline's to absorb, and is said to be)
    unused = _unused(rows, K)
    unused = unused[~constant_columns(rows.Z)[unused]]
    if unused.size:
        warn_aliased(unused, UNUSED)
    others = np.setdiff1d(aliased, unused)
    if others.size:
        warn_aliased(
            others,
            "the likelihood does not depend on them beyond a combination "
            "of the other columns (a constant column, which the baselines "
            "absorb, or a linear combination of the others)",
        )
    _refuse_runoff(rows, causes, single, kept)
    fit = _Fit(rows, K, kept, tol)
    if fit.s.verdict == DOES_NOT_EXIST:
        raise ValueError(
            "The likelihood of these truncated data has no maximum: no "
            "unit at risk is known to survive past some time before a "
            "later entry, so the baseline there is not determined. Drop "
            "the rows that enter after that gap, or fit a parametric PH "
            "model (e.g. WeibullPH) instead."
        )
    if fit.s.verdict == NOT_UNIQUE:
        warn_unverified(
            "The CoxPH full-likelihood fit",
            "the truncated data leave part of the baseline undetermined "
            "(no unit is at risk across a gap between entries), so the "
            "baseline there is one of many with the same likelihood",
            "read the curves only where units were at risk",
        )
    if warn_tau and np.isfinite(fit.s.tau):
        _warn_tau(fit.s.tau)
    cols = coefficient_names(_Named(feature_names), p)
    names = _names(causes, single, [cols[i] for i in kept])
    gap = _proven_gap(fit) if fit.s.verdict == EXISTS else None
    if gap is None and fit.s.verdict == EXISTS and _climb_on(fit):
        gap = _proven_gap(fit)
    if gap is None:
        maximum = _check_maximum(fit, scale, names)
    else:
        maximum = reached(True, proven=True)
    if inference and kept.size and maximum != "no finite maximum":
        info = fit.profile_information()
    else:
        info = np.full((K * kept.size,) * 2, np.nan)
    cov_k = _inverse(info)
    beta_k = fit.beta
    with np.errstate(invalid="ignore", divide="ignore"):
        se_k = np.sqrt(np.diag(cov_k))
        p_k = 2.0 * norm.sf(np.abs(beta_k.ravel() / se_k))
    betas = np.full((K, p), np.nan)
    betas[:, kept] = beta_k
    flat_kept = (np.arange(K)[:, None] * p + kept[None, :]).ravel()
    cov = np.full((K * p, K * p), np.nan)
    cov[np.ix_(flat_kept, flat_kept)] = cov_k
    se = np.full(K * p, np.nan)
    se[flat_kept] = se_k
    pv = np.full(K * p, np.nan)
    pv[flat_kept] = p_k
    full = np.zeros((K, p))
    full[:, kept] = beta_k
    d = _baseline(fit.d, full, fit.mean, rows.Z, at_center=center)
    model = CoxNPMLEModel()
    model.causes = list(causes)
    model.single = bool(single)
    model.betas = betas
    model._se = se
    model._covariance = cov
    model.p_values = pv
    model.d = d
    model.left = np.asarray(fit.s.left, dtype=float)
    model.right = np.asarray(fit.s.right, dtype=float)
    model.allowed = np.asarray(fit.s.allowed, dtype=bool)
    model.report_lower = np.asarray(fit.s.report_lower, dtype=float)
    model.tau = float(fit.s.tau)
    ends = np.concatenate([rows.xl, rows.xr])
    model._last_age = float(np.max(ends[np.isfinite(ends)]))
    model.center = fit.mean if center else np.zeros(p)
    model.log_likelihood = float(fit.solution.value)
    model.n_iter = int(fit.solution.n_iter)
    model.maximum = maximum
    model.maximum_gap = gap
    if maximum == "no finite maximum":
        model._runaway = flat_kept[_runaway(fit, scale)]
    model._fit_data = rows
    model.tol = float(tol)
    if feature_names is not None:
        model.feature_names = list(feature_names)
    return model


class _Named:
    def __init__(self, names: list | None):
        self.feature_names = names


def _baseline(
    d: npt.NDArray,
    beta: npt.NDArray,
    mean: npt.NDArray,
    Z: npt.NDArray,
    at_center: bool,
) -> npt.NDArray:
    """The increments at the covariate means (``at_center``), else moved
    to ``Z = 0`` (refused where that over- or underflows)."""
    if at_center:
        return np.array(d, dtype=float)
    shift = -(beta @ mean)
    lp = Z @ beta.T
    if not (np.all(np.abs(shift) < LOG_MAX) and np.all(np.abs(lp) < LOG_MAX)):
        raise baseline_at_origin_error(
            "baseline hazard",
            mean,
            float(-shift[np.argmax(np.abs(shift))]),
            float(shift[np.argmax(np.abs(shift))]),
        )
    return d * np.exp(shift)[:, None]


#: Why ``cb(method="lr")`` is refused on the data of each regime of
#: :func:`curve_lr_regime` other than ``"root-n"``, and what to use.
_CURVE_LR_REFUSAL = {
    "root-n": (
        "its chi-square limit is proved for the Kaplan-Meier estimate "
        "(one cause, no covariate, no truncation term: Thomas and "
        "Grunkemeier 1975), and no theorem for the baseline at a point "
        "with an estimated covariate, a truncation term or several causes "
        "is confirmed",
        "method='bootstrap' (the default)",
    ),
    "current status": (
        "with current-status data the likelihood ratio at a point does "
        "not tend to chi-square; its limit D is proved for a "
        "distribution without covariates (Banerjee and Wellner 2001) and "
        "only conjectured for a model with them (Banerjee 2007, section "
        "4), so it has no critical value here",
        "method='bootstrap' (the default; it is not consistent for the "
        "current-status baseline, Sen, Banerjee and Woodroofe 2010), or "
        "param_cb(method='lr') for the coefficients",
    ),
    "interval": (
        "with left- or interval-censored rows that are not "
        "current-status data (case 2 or mixed censoring), or with "
        "truncation, no limit of the "
        "likelihood ratio at a point is published (Banerjee 2007, "
        "section 3, leaves case 2 open)",
        "method='bootstrap' (the default), or param_cb(method='lr') for "
        "the coefficients",
    ),
    "restored": (
        "a model restored from a dict keeps no data rows to profile",
        "method='bootstrap' on the fitted model, or refit",
    ),
}


#: Why the curve has no Wald bound, and what to use instead, by
#: :meth:`CoxNPMLEModel._curve_wald_regime` (#1650). Every refusal names
#: the bootstrap, the default.
_CURVE_WALD_REFUSAL = {
    "interval": (
        "with interval- or left-censored rows there is none, as the NPMLE "
        "baseline converges at the rate n^(1/3) and is not asymptotically "
        "normal at a point (Huang 1996; Zeng, Mao and Lin 2016 give a "
        "variance for the coefficients only)",
        "method='bootstrap' (the default); param_cb(method='wald') for the "
        "coefficients, or a parametric fit (e.g. WeibullPH) for Wald "
        "bounds on the curves",
    ),
    "covariate": (
        "with an estimated covariate and truncation the estimate of the "
        "baseline is root-n normal (Rennert and Xie 2022, Theorem 2), but "
        "no estimator of its variance is published (theirs, by the "
        "bootstrap, is for the coefficients)",
        "method='bootstrap' (the default); param_cb(method='wald') for the "
        "coefficients, or a parametric fit (e.g. WeibullPH) for Wald "
        "bounds on the curves",
    ),
    "censored": (
        "with right-censored rows under right truncation, reversing time "
        "makes the censoring left censoring, so the NPMLE has no closed "
        "form and its variance is not given by Keiding and Gill (1990) or "
        "Lagakos, Barraj and De Gruttola (1988), whose product-limit "
        "theory is for exact times",
        "method='bootstrap' (the default)",
    ),
    "covariate-untruncated": (
        "with an estimated covariate this fit's likelihood (with masked "
        "causes, or several causes) is not the partial likelihood, and no "
        "variance of its baseline at a point is built",
        "method='bootstrap' (the default); param_cb(method='wald') for the "
        "coefficients",
    ),
    "censored-untruncated": (
        "with right-censored rows and no truncation this fit is the "
        "Kaplan-Meier estimate, whose Greenwood (Wald) bound is "
        "KaplanMeier.fit(...).cb(); it is not built on this model",
        "method='lr' (Thomas and Grunkemeier's interval, where offered) "
        "or method='bootstrap' (the default)",
    ),
    "double": (
        "with both left and right truncation (double truncation) the "
        "NPMLE has no closed form (Efron and Petrosian 1999) and no "
        "variance estimator of the curve at a point is built",
        "method='bootstrap' (the default)",
    ),
    "causes": (
        "with several causes the product-limit form of the NPMLE does not "
        "hold",
        "method='bootstrap' (the default)",
    ),
    "restored": (
        "a model restored from a dict keeps no data rows for the variance",
        "method='bootstrap' on the fitted model, or refit",
    ),
}


def curve_lr_regime(rows: _Rows, single_curve: bool) -> str:
    """Which limit the likelihood ratio of the curve at a point has on
    these rows. ``"proved"``: every row exact or right censored and
    ``single_curve`` (one cause, no covariate the fit estimates, no
    truncation term in the likelihood), where the fit is the
    Kaplan-Meier estimate and the statistic is chi-square (Thomas and
    Grunkemeier 1975). ``"root-n"``: every row exact or right censored
    otherwise (covariates or truncation), where a chi-square limit is
    not verified. ``"current status"``: every row left or right censored
    at one inspection (``c = -1``, or an interval from 0 when no time is
    below 0, and ``c = 1``) and nothing truncated. ``"interval"``: the
    rest (case 2 or mixed interval censoring, or left or interval
    censoring with truncation)."""
    c = rows.c
    if np.all((c == 0) | (c == 1)):
        return "proved" if single_curve else "root-n"
    truncated = bool(np.isfinite(rows.tl).any() or np.isfinite(rows.tr).any())
    finite = np.concatenate([rows.xl, rows.xr])
    finite = finite[np.isfinite(finite)]
    from_zero = (
        (c == 2) & (rows.xl <= 0) & (finite.size == 0 or finite.min() >= 0)
    )
    left = (c == -1) | from_zero
    if not truncated and np.all(left | (c == 1)):
        return "current status"
    return "interval"


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------
def _npmle_covariance(model: Any) -> npt.NDArray:
    """The covariance a dictionary stores: ``nan`` where there is none."""
    P = model.params.size
    if model._covariance is None:
        return np.full((P, P), np.nan)
    return np.asarray(model._covariance, dtype=float)


def _native_labels(causes: Any) -> list:
    return [to_native(k) for k in causes]


def _cause_labels(causes: list) -> list:
    from surpyval.univariate.competing_risks.labels import label_from_native

    return [None if k is None else label_from_native(k) for k in causes]


def _flags(values: Any) -> list:
    return np.asarray(values, dtype=bool).tolist()


def _flag_array(values: list) -> npt.NDArray:
    return np.array(values, dtype=bool)


def _restore_neg_ll(model: Any, model_dict: dict) -> None:
    model.log_likelihood = -float(model_dict["_neg_ll"])
    model._neg_ll = float(model_dict["_neg_ll"])


@names_its_missing_bounds
class CoxNPMLEModel(
    AtCovariatesMixin,
    StepRestrictedMeanMixin,
    ConditionalSurvivalMixin,
    InformationCriteriaMixin,
    LinearPredictorMixin,
    ConcordanceMixin,
    SerialisableMixin,
):
    r"""
    A proportional hazards model fitted by ``CoxPH.fit`` through its full
    likelihood, with a non-parametric (NPMLE) baseline for each cause:
    the route ``CoxPH`` takes for left- or interval-censored rows and for
    right truncation. ``estimator`` is ``"NPMLE"``.

    With causes (``CoxPH.fit(..., e=causes)``) each cause has its own
    coefficients, ``betas[k]``, which multiply its own hazard
    (``exp(betas)`` are cause-specific hazard ratios), and ``cif`` gives
    each cause's cumulative incidence. Without ``e`` there is one cause,
    and the model reads as a plain Cox model: ``beta``, ``sf``, ``qf``.

    The baselines are step functions that can only rise within the
    Turnbull intervals of the data. Within an interval the data do not
    say when the events happened, so the curves are held at their value
    at the interval's start and move at its end, as ``Turnbull``'s does.
    Before the first time the survival is 1, and after the last it holds
    its last value -- except where every row is right truncated: then the
    data say nothing after the largest truncation time ``tau``, and every
    curve is ``nan`` there.

    Examples
    --------
    Inspections find each unit failed between two visits, with the cause
    of failure:

    >>> import numpy as np
    >>> from surpyval import CoxPH
    >>> x = [[0, 2], [0, 2], [2, 4], [2, 4], [4, 6], [4, 6], [6, 8],
    ...      [1, 3], [3, 5], [5, 7], [7, 9], [8, 8], [9, 9], [10, 10]]
    >>> c = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1]
    >>> e = ["wear", "crack", "wear", "wear", "crack", "wear", "crack",
    ...      "wear", "crack", "wear", "crack", None, None, None]
    >>> Z = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1]
    >>> model = CoxPH.fit(x, Z, c=c, e=e)
    >>> model.estimator
    'NPMLE'
    >>> model.parameter_names
    ['crack: coef_0', 'wear: coef_0']
    >>> model.cif([4, 9], [0], "wear").round(4)
    array([0.3648, 0.5158])
    """

    #: The name a refusal of a bound gives this model: the fitter that
    #: returns it, ``CoxPH`` (#1693, #1650).
    _bound_label = "CoxPH"

    #: How the model was fitted: ``"NPMLE"``, the full likelihood with
    #: non-parametric baselines (``CoxPH``'s partial-likelihood fits say
    #: ``"partial likelihood"``).
    estimator: str = NPMLE
    feature_names: list[str] | None = None
    formula: str | None = None
    _model_spec: Any = None
    causes: list
    single: bool
    betas: npt.NDArray
    _se: npt.NDArray
    _covariance: npt.NDArray | None
    p_values: npt.NDArray
    #: The increments of each cause's baseline cumulative hazard on each
    #: atom ``(causes, atoms)``, at ``center``; on the last atom, the
    #: weights of its split between the causes (its increment is
    #: infinite: every unit still event-free there fails there).
    d: npt.NDArray
    #: The atoms' time intervals ``(left, right]``.
    left: npt.NDArray
    right: npt.NDArray
    allowed: npt.NDArray
    report_lower: npt.NDArray
    tau: float = np.inf
    #: The last age at which a unit was seen, running or failed (``nan``
    #: for a model saved without it).
    _last_age: float = np.nan
    center: npt.NDArray | None = None
    n_iter: int = 0
    tol: float = 1e-10
    maximum: str = "unknown"
    #: The most that the log-likelihood can be below its maximum, where that
    #: is proven (``maximum`` is ``"verified"``); ``None`` otherwise.
    maximum_gap: float | None = None
    #: The coefficients (indices into ``params``) that ran away, where
    #: ``maximum`` is ``"no finite maximum"``.
    _runaway: npt.NDArray = np.array([], dtype=int)
    _fit_data: Any = None
    _lr_search: Any = None
    #: The refit the curve's likelihood-ratio bounds start from.
    _lr_fit: Any = None
    _boot: Any = None
    kind: str = "Proportional Hazards"
    parameterization: str = "Semi-Parametric"

    def __init__(self) -> None:
        self._boot = {}

    # -- names ----------------------------------------------------------

    @property
    def event_idx_map(self) -> dict:
        """Each cause's label and its row of ``betas``."""
        return {k: i for i, k in enumerate(self.causes)}

    @property
    def n_event_types(self) -> int:
        return len(self.causes)

    @property
    def beta(self) -> npt.NDArray:
        """The coefficients: ``betas[0]`` with one cause, else ``betas``
        flattened cause by cause (as ``params``)."""
        b = np.asarray(self.betas, dtype=float)
        return b[0].copy() if self.single else b.ravel()

    @property
    def params(self) -> npt.NDArray:
        """The coefficients, cause by cause, named by
        ``parameter_names``."""
        return np.asarray(self.betas, dtype=float).ravel()

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``: each covariate's column (else
        ``coef_j``), led by its cause's label with several causes
        (``"<cause>: <covariate>"``)."""
        cols = coefficient_names(self, np.shape(self.betas)[1])
        return _names(self.causes, self.single, cols)

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows (and columns) of :meth:`covariance`."""
        return list(self.parameter_names)

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficients the likelihood cannot
        determine (a constant column, which the baselines absorb, or a
        linear combination of the others): ``nan`` in every cause's
        ``betas``, and taken as 0 by the predictions."""
        b = np.atleast_2d(np.asarray(self.betas, dtype=float))
        return np.flatnonzero(np.isnan(b[0]))

    @property
    def x(self) -> npt.NDArray:
        """The times at which the curves can move: the atoms' finite
        right ends."""
        r = np.asarray(self.right, dtype=float)
        return np.unique(r[np.isfinite(r)])

    def _covariate_width(self) -> int:
        return int(np.shape(self.betas)[1])

    def _curve_ages(self, **given: Any) -> tuple[npt.NDArray, float]:
        # (every row right truncated: the curve is known to tau)
        last = float(np.fmax(self._last_age, self.x[-1]))
        return self.x, float(self.tau) if np.isfinite(self.tau) else last

    def _cause_index(self, event: Any) -> int:
        if self.single and event is None:
            return 0
        from surpyval.utils import validate_event

        if event is None:
            raise ValueError(
                "Name the cause: event one of " f"{list(self.causes)}."
            )
        validate_event(self.event_idx_map, event)
        return self.event_idx_map[event]

    # -- curves ---------------------------------------------------------

    def _Zc(self, Z: Any) -> npt.NDArray:
        Z_arr = np.asarray(self._prepare_Z(Z), dtype=float)
        p = np.shape(self.betas)[1]
        if Z_arr.ndim == 0:
            Z_arr = Z_arr.reshape(1, 1)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(1, -1) if Z_arr.size == p else Z_arr[:, None]
        return Z_arr - np.asarray(self._center(), dtype=float)

    def _beta0(self) -> npt.NDArray:
        return np.nan_to_num(np.asarray(self.betas, dtype=float), nan=0.0)

    def _curves(self, Zc: npt.NDArray) -> tuple:
        """At each centred row: each cause's mass on each atom, the
        survival after each atom, and each cause's cumulative hazard
        after each atom."""
        mass, S = engine.atom_masses(self._beta0(), self.d, Zc)
        with np.errstate(over="ignore", invalid="ignore"):
            r = np.exp(Zc @ self._beta0().T)
        u = r[:, :, None] * self.d[None, :, :]
        H = np.cumsum(u, axis=2)
        L = self.d.shape[1] - 1
        H[:, :, L] = np.where(
            u[:, :, L] > 0, np.inf, H[:, :, L - 1] if L else 0.0
        )
        return mass, S, H

    def _covariate_rows(self, Z: Any) -> npt.NDArray:
        """``Z`` as rows of the model's covariates; a ``Z`` of another
        width is refused (numpy's broadcast error otherwise)."""
        p = np.shape(self.betas)[1]
        prepared = self._prepare_Z(Z)
        check_covariate_width(prepared, coefficient_names(self, p))
        return covariate_rows(prepared, p)

    def _evaluate(
        self,
        what: str,
        x: npt.ArrayLike,
        Z: Any,
        event: Any,
        grid: bool,
    ) -> npt.NDArray:
        x_arr = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        if grid:
            rows = self._covariate_rows(Z)
        else:
            rows = self._covariate_rows(Z)
            if rows.shape[0] not in (1, x_arr.size):
                check_paired_rows(x_arr.size, rows.shape[0])
        uniq, which = unique_rows(rows)
        Zc = uniq - np.asarray(self._center(), dtype=float)
        mass, S, H = self._curves(Zc)
        right = np.asarray(self.right, dtype=float)
        order = np.argsort(right, kind="stable")
        # The number of atoms ending at or before each time.
        idx = np.searchsorted(right[order], x_arr, side="right")
        if what == "cif" or event is not None:
            k = self._cause_index(event)
        else:
            k = None

        def table() -> npt.NDArray:
            # values after each atom, (rows, m + 1) with a leading start
            m = right.size
            zeros = np.zeros((uniq.shape[0], 1))
            if what == "cif":
                cum = np.cumsum(mass[:, k, order], axis=1)
                return np.concatenate([zeros, cum], axis=1)
            if k is None:
                Sa = S[:, order]
                return np.concatenate([np.ones_like(zeros), Sa], axis=1)
            Hk = H[:, k, order]
            return np.concatenate([zeros, Hk], axis=1)[:, : m + 1]

        tab = table()
        if what == "cif":
            vals = tab
        elif k is None:
            S_tab = tab
            vals = {
                "sf": S_tab,
                "ff": 1.0 - S_tab,
                "Hf": _neglog(S_tab),
            }[what if what in ("sf", "ff", "Hf") else "sf"]
            if what == "df":
                prev = np.concatenate([S_tab[:, :1], S_tab[:, :-1]], axis=1)
                vals = prev - S_tab
            elif what == "hf":
                # The jumps of the causes' summed cumulative hazards, which
                # stay finite where S has underflowed to 0 (a difference of
                # -log S is inf - inf there). S is 0 after the last atom,
                # as atom_masses has it, so the sum is inf there.
                H_all = H.sum(axis=1)
                H_all[:, -1] = np.inf
                jumps = np.diff(H_all[:, order], prepend=0.0)
                vals = np.concatenate([np.zeros_like(jumps[:, :1]), jumps], 1)
        else:
            Hk = tab
            if what in ("sf", "ff", "df"):
                Sk = np.exp(-Hk)
                if what == "df":
                    prev = np.concatenate([Sk[:, :1], Sk[:, :-1]], axis=1)
                    vals = prev - Sk
                else:
                    vals = Sk if what == "sf" else 1.0 - Sk
            elif what == "hf":
                prev = np.concatenate([Hk[:, :1], Hk[:, :-1]], axis=1)
                with np.errstate(invalid="ignore"):
                    vals = np.where(
                        np.isinf(Hk) & np.isinf(prev), 0.0, Hk - prev
                    )
            else:
                vals = Hk
        if what in ("hf", "df"):
            # A zero step just after the last finite atom end: 0 strictly
            # after the last observed time, where Hf is flat (#1623,
            # #1626). An atom ending at inf keeps its jump at x = inf.
            ends = right[order]
            nf = int(np.isfinite(ends).sum())
            bx, steps = hazard_steps(ends[:nf], vals[:, 1 : nf + 1])
            vals = np.concatenate([vals[:, :1], steps, vals[:, nf + 1 :]], 1)
            idx = np.searchsorted(np.append(bx, ends[nf:]), x_arr, "right")
        if grid:
            out = vals[which][:, idx]
            bad = np.isnan(x_arr) | (x_arr > self.tau)
            out[:, bad] = np.nan
            return out
        # Row i with time i; a single row is used at every time, and a
        # single time for every row (#1989).
        out = vals[which, idx]
        return np.where(np.isnan(x_arr) | (x_arr > self.tau), np.nan, out)

    def _shaped(self, out: npt.NDArray, x: Any, grid: bool, Z: Any) -> Any:
        return out

    @keeps_query_shape
    def sf(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        The probability of no event of any cause by ``x`` at covariates
        ``Z`` (one row for every ``x``, one row per ``x``, or one ``x``
        for every row; a DataFrame for a model fitted from one),
        :math:`\\exp(-\\sum_k \\Lambda_k(x \\mid Z))`; with ``event``,
        that cause's net survival
        :math:`\\exp(-\\Lambda_k(x \\mid Z))`. ``grid=True`` evaluates
        every time for every row.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.sf([2, 5, 8], [[0], [1]], grid=True).round(3)
        array([[0.603, 0.027, 0.   ],
               [0.874, 0.384, 0.   ]])
        """
        return self._evaluate("sf", x, Z, event, grid)

    @keeps_query_shape
    def ff(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """``1 - sf``; arguments as for :meth:`sf`."""
        return self._evaluate("ff", x, Z, event, grid)

    @keeps_query_shape
    def Hf(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """The cumulative hazard: all causes' (``-log sf``) or, with
        ``event``, that cause's; ``inf`` once the baseline has spent all
        its mass. Arguments as for :meth:`sf`."""
        return self._evaluate("Hf", x, Z, event, grid)

    @keeps_query_shape
    def hf(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """The jump of :meth:`Hf` at the last time at or before ``x``: a
        step size, not a rate, as ``CoxPH``'s ``hf``. It is 0 strictly
        after the last observed time (the last finite atom end), where
        ``Hf`` is flat; at ``x = inf`` it is the jump of an atom ending
        there, as ``Hf(inf)`` is. Arguments as for :meth:`sf`."""
        return self._evaluate("hf", x, Z, event, grid)

    @keeps_query_shape
    def df(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """The drop of :meth:`sf` at the last time at or before ``x``: a
        probability mass, not a density, 0 strictly after the last
        observed time as :meth:`hf`. Arguments as for :meth:`sf`."""
        return self._evaluate("df", x, Z, event, grid)

    @keeps_query_shape
    def cif(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        The cumulative incidence of cause ``event`` at ``x`` and
        covariates ``Z``: the probability of failing from that cause by
        ``x`` while the others act, :math:`\\int_0^x S(t^- \\mid Z)\\,
        d\\Lambda_k(t \\mid Z)`. The causes' incidences sum to ``ff``.
        Arguments as for :meth:`sf`.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [0, 2], [2, 4], [2, 4], [4, 6], [4, 6], [6, 8],
        ...      [8, 8], [9, 9]]
        >>> c = [2, 2, 2, 2, 2, 2, 2, 1, 1]
        >>> e = ["a", "b", "a", "a", "b", "a", "b", None, None]
        >>> model = CoxPH.fit(x, [0, 1, 0, 1, 0, 1, 0, 1, 0], c=c, e=e)
        >>> bool(abs(model.cif(9, [1], "a") + model.cif(9, [1], "b")
        ...          - model.ff(9, [1])) < 1e-12)
        True
        """
        if event is None and not self.single:
            raise ValueError(
                f"Name the cause: cif(x, Z, event) with event one of "
                f"{list(self.causes)}."
            )
        return self._evaluate("cif", x, Z, event, grid)

    @keeps_query_shape
    def qf(
        self, p: npt.ArrayLike, Z: Any, *, grid: bool = False
    ) -> npt.NDArray:
        """
        The first time at which ``ff(x, Z)`` reaches ``p`` (``nan`` where
        it never does). ``Z`` is paired with ``p`` as :meth:`sf` pairs it
        with ``x``. A probability outside [0, 1] gives ``nan``, with a
        warning.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.qf(0.5, [[0], [1]])
        array([5., 5.])
        """
        rows = self._covariate_rows(Z)
        u, rows, shape = paired_probabilities(p, rows, grid)
        uniq, which = unique_rows(rows)
        times = self.x
        times = times[times <= self.tau]
        F = np.atleast_2d(self.ff(times, uniq, grid=True))
        out = step_quantiles(F[which], times, u)
        return out if shape is None else out.reshape(shape)

    def random(
        self, size: int, Z: Any, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` times to the first event (of any cause) for each
        covariate row of ``Z`` by inverting :meth:`qf`; a draw beyond the
        curve's end is ``inf``. Returns the draws and the row each was
        drawn at.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> draws, rows = model.random(4, [[0]], random_state=1)
        >>> draws
        array([5., 2., 5., 2.])
        """
        rows = self._covariate_rows(Z)
        return draws_by_quantile(self, size, rows, random_state)

    def phi(self, Z: Any, event: Any = None) -> npt.NDArray:
        """
        The hazard ratio of cause ``event`` (the only cause without
        ``e``) at ``Z`` against a unit at ``center``.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.phi([[1], [0]]).round(4)
        array([0.2654, 1.    ])
        """
        k = self._cause_index(event)
        with np.errstate(over="ignore"):
            return np.exp(self._Zc(Z) @ self._beta0()[k])

    def innermost_intervals(self, event: Any = None) -> dict:
        """
        The intervals cause ``event``'s mass can lie on, at the
        covariates ``center``: ``{"lower", "upper", "mass"}``. The data
        say only that each mass is somewhere in ``(lower, upper]``.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.innermost_intervals()["upper"]
        array([2., 3., 4., 5., 6., 8.])
        """
        k = self._cause_index(event)
        sel = np.asarray(self.allowed, dtype=bool)[k]
        mass, _, _ = self._curves(np.zeros((1, np.shape(self.betas)[1])))
        return {
            "lower": np.asarray(self.report_lower, dtype=float)[k, sel],
            "upper": np.asarray(self.right, dtype=float)[sel],
            "mass": mass[0, k, sel],
        }

    # -- model comparison -----------------------------------------------

    def _concordance_inputs(self, x: Any, c: Any, Z: Any) -> tuple:
        if not self.single:
            raise ValueError(
                "concordance ranks units by one risk, and with several "
                "causes a unit has one for each, which can rank the units "
                "differently. Score one cause at a time: "
                "surpyval.metrics.concordance_index(x, c, model.phi(Z, "
                "event=cause)), with c = 0 for a failure from that cause "
                "and 1 for every other row."
            )
        return super()._concordance_inputs(x, c, Z)

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        return self._Zc(Z) @ self._beta0()[0]

    def _concordance_data(self) -> tuple | None:
        # (left- and interval-censored rows are refused by their flags)
        rows = self._fit_data
        return None if rows is None else (rows.xl, rows.c, rows.n, rows.Z)

    def likelihood_ratio_test(self) -> dict:
        """
        The global likelihood-ratio test of the model: do the covariates,
        taken together, explain anything? It compares the fit with the one
        in which every coefficient is 0, the baselines alone,
        fitted afresh to the same rows: twice the gain in the
        log-likelihood is chi-squared on as many degrees of freedom as
        there are estimated coefficients when none has an effect, as for
        ``CoxPH``'s partial likelihood (the baselines profiled out;
        Murphy and van der Vaart 2000).

        Returns
        -------
        dict
            ``{"statistic", "df", "p_value", "log_likelihood",
            "log_likelihood_null"}``.

        Raises
        ------
        ValueError
            For a model restored with ``from_dict``, which does not carry
            the data, or one with no estimated coefficient.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> res = model.likelihood_ratio_test()
        >>> round(res["statistic"], 3), res["df"], round(res["p_value"], 3)
        (2.148, 1, 0.143)
        """
        rows = self._need_data("likelihood_ratio_test")
        none = np.zeros(0, dtype=int)
        null = _Fit(rows, len(self.causes), none, self.tol)
        return lr_test_result(
            self.log_likelihood, null.solution.value, self._ic_k()
        )

    def _ic_k(self) -> int:
        return int(np.isfinite(self.params).sum())

    def _ic_sample_size_from_data(self) -> float:
        if self._fit_data is not None:
            rows = self._fit_data
            t = np.column_stack([rows.tl, rows.tr])
            x = np.column_stack([rows.xl, rows.xr])
            return ic_sample_size(
                rows.c, rows.n, t=t, silent=says_nothing(x, rows.c, t)
            )
        return float(np.nan)

    # -- inference ------------------------------------------------------

    def _require_covariance(self) -> npt.NDArray:
        if self._covariance is None:
            raise no_covariance_error(
                "it was built without one; use the fitted model's"
            )
        return self._covariance

    @says_its_state
    def covariance(
        self,
        method: str = "profile",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        The covariance of ``params``. ``"profile"`` (the default): the
        inverse curvature of the profile likelihood, the baselines
        re-maximised at each point (as ``IntervalCoxPH``);
        ``"bootstrap"``: the covariance of ``n_boot`` refits to the rows
        resampled with replacement.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.covariance().round(4)
        array([[0.9779]])
        """
        check_option("method", method, COVARIANCE_METHODS)
        if method == "bootstrap":
            draws = self._bootstrap(n_boot, random_state)[0]
            P = draws.shape[1]
            cov = np.full((P, P), np.nan)
            kept = np.flatnonzero(np.isfinite(self.params))
            cov[np.ix_(kept, kept)] = bootstrap_covariance(
                draws[:, kept], [self.parameter_names[i] for i in kept]
            )
            return cov
        return self._require_covariance()

    @says_its_state
    def standard_errors(
        self,
        method: str = "profile",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """The square roots of the diagonal of :meth:`covariance` (same
        arguments)."""
        if method == "profile":
            self._require_covariance()
            return np.asarray(self._se, dtype=float)
        with np.errstate(invalid="ignore"):
            return np.sqrt(
                np.diag(self.covariance(method, n_boot, random_state))
            )

    def _estimates(self) -> npt.NDArray:
        return np.array(self.params, dtype=float)

    def _need_data(self, what: str) -> _Rows:
        if self._fit_data is None:
            raise ValueError(
                "{} needs the data the model was fitted to, which a model "
                "restored from a dict does not keep. Call it on the fitted "
                "model, or refit.".format(what)
            )
        return self._fit_data

    def _resampling(self) -> Resampling:
        """The case bootstrap of the rows the model was fitted to."""
        rows = self._need_data("The bootstrap")
        counts = np.asarray(rows.n, dtype=float)
        if not np.allclose(counts, np.round(counts)):
            raise ValueError(
                "The bootstrap resamples units, so the counts 'n' must be "
                "whole numbers; use method='profile' for fractional counts."
            )

        def refit(resample: Resample) -> CoxNPMLEModel:
            return _refit(self, rows.subset(resample.counts))

        return Resampling(np.round(counts), refit, multinomial=True)

    def _bootstrap(
        self,
        n_boot: Any,
        random_state: Any,
        advice: str = "treat the bootstrap as rough, or use method='profile'",
    ) -> tuple:
        """``n_boot`` case-bootstrap refits: their coefficients (one row
        each, ``nan`` where a refit failed) and models, kept for a repeat
        call with the same integer seed. ``advice`` is what the warning
        about them says to do: by default, for the coefficients."""
        n_boot = check_n_boot(n_boot)
        self._need_data("The bootstrap")
        key = None
        if isinstance(random_state, (int, np.integer)) and not isinstance(
            random_state, bool
        ):
            key = (n_boot, int(random_state))
            if key in self._boot:
                res, fits = self._boot[key]
                # (the refits are kept; what they were is said each time)
                fits.warn(advice=advice)
                return res
        fits = bootstrap_draws(
            self._resampling(),
            lambda m: at_limit(m.params, m._runaway),
            n_boot,
            random_state,
        )
        fits.warn(advice=advice)
        out = np.full((n_boot, self.params.size), np.nan)
        if fits.index.size:
            out[fits.index] = fits.values
        models: list = [None] * n_boot
        for b, m in zip(fits.index, fits.fits):
            models[b] = m
        res = (out, models)
        if key is not None:
            self._boot[key] = (res, fits)
        return res

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a coefficient: ``"wald"`` (the default,
        from the profile likelihood's curvature), ``"lr"`` (the profile
        likelihood-ratio interval, the baselines and other coefficients
        re-fitted) or ``"bootstrap"`` (the percentile interval of
        ``n_boot`` case-bootstrap refits).

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.param_cb("coef_0").round(4)
        array([-3.2649,  0.6115])
        """
        check_alpha_ci(alpha_ci)
        from .._likelihood_ratio import profile_bounds

        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        check_option("bound", bound, BOUNDS)
        method = bound_method(self, "param_cb", method)
        warn_past_tested(alpha_ci, method)
        aliased = aliased_bound(
            self,
            name,
            bound,
            lambda: self._check_param_cb(method, n_boot, random_state),
        )
        if aliased is not None:
            # (a one-sided bootstrap bound is 0-d here, the others (1,))
            if method == "bootstrap" and bound != "two-sided":
                return np.asarray(aliased[0])
            return aliased
        if method == "lr":
            return profile_bounds(self._lr_region(), name, alpha_ci, bound)
        idx = names.index(name)
        if method == "bootstrap":
            draws = self._bootstrap(n_boot, random_state)[0][:, idx]
            missing = np.isnan(draws)
            return percentile_interval(
                draws[~missing],
                alpha_ci,
                bound,
                estimate=self.params[idx],
                alternative=offered_alternative(
                    lambda m: bound_method(self, "param_cb", m), ("lr",)
                ),
                left_out=int(np.sum(missing)),
            )
        return wald_bound_on_support(
            float(self.params[idx]),
            float(self.covariance()[idx, idx]),
            None,
            None,
            alpha_ci,
            bound,
            name=name,
        )

    def _check_param_cb(
        self, method: str, n_boot: Any, random_state: Any
    ) -> None:
        """Refuse what ``method`` refuses of a coefficient's bound, with
        nothing refitted: :meth:`param_cb` answers an aliased coefficient
        with ``nan`` after it."""
        if method == "wald":
            self._require_covariance()
        elif method == "bootstrap":
            check_n_boot(n_boot)
            self._resampling()
            check_refits(n_boot, random_state)

    def _parameter_bounds(self) -> list[tuple[None, None]]:
        """The support of each coefficient: unbounded."""
        return [(None, None)] * self.params.size

    def _lr_region(self) -> Any:
        from .._likelihood_ratio import LikelihoodRegion

        rows = self._need_data("Likelihood-ratio bounds")
        params = np.nan_to_num(self.params, nan=0.0)
        point = params.tobytes()
        search = self._lr_search
        if search is not None and search.point == point:
            return search
        K, p = np.shape(self.betas)
        aliased_cols = np.flatnonzero(np.isnan(np.asarray(self.betas)[0]))
        kept = np.setdiff1d(np.arange(p), aliased_cols)
        fit = _Fit(rows, K, kept, 1e-10)
        theta0 = fit.solution.theta
        lik = fit.lik

        def neg_ll(flat: npt.NDArray) -> float:
            b = np.asarray(flat, dtype=float).reshape(K, p)[:, kept]
            with np.errstate(all="ignore"):
                return -float(
                    engine.profile(lik, b, theta0, tol=PROFILE_TOL).value
                )

        aliased = set(
            (np.arange(K)[:, None] * p + aliased_cols[None, :])
            .ravel()
            .tolist()
        )
        search = LikelihoodRegion(
            neg_ll,
            params,
            self.parameter_names,
            [(None, None)] * params.size,
            aliased,
            self._covariance,
            point,
        )
        self._lr_search = search
        return search

    def _curve_profile(
        self, t: float, z0: npt.NDArray, cause: int | None
    ) -> tuple[float, Any]:
        """The cumulative hazard at ``t`` at the covariate row ``z0`` (of
        ``cause``, or of every cause for ``None``) and its profile
        log-likelihood, ``a -> sup{l : Lambda(t | z0) = a}``
        (:func:`engine.maximise_on_curve`, on the likelihood with the
        covariates centred at ``z0``, where the constraint is linear in
        the increments). The fit is moved there first: the increments
        times ``exp(beta'(z0 - mean))``, the last atom's split weights
        rescaled so its reference cause's is 1, the same likelihood."""
        rows = self._need_data("Likelihood-ratio bounds")
        K, p = np.shape(self.betas)
        kept = np.flatnonzero(~np.isnan(np.asarray(self.betas)[0]))
        if self._curve_lr_regime() == "proved":
            # No truncation term: the windows only split the atoms (every
            # covered piece one, gaps between censorings included), so the
            # likelihood is taken without them, on the Kaplan-Meier atoms
            inf = np.full(rows.n.size, np.inf)
            rows = _Rows(
                rows.xl, rows.xr, rows.cause, rows.n, -inf, inf, rows.Z
            )
        fit = self._lr_fit
        if fit is None or fit.kept.size != kept.size:
            fit = self._lr_fit = _Fit(rows, K, kept, 1e-10)
        z0k = np.asarray(z0, dtype=float)[kept]
        lik = engine.Likelihood(fit.s, (rows.Z[:, kept] - z0k))
        beta, d = fit.beta, fit.d
        with np.errstate(over="ignore"):
            d = d * np.exp(beta @ (z0k - fit.mean[kept]))[:, None]
        if fit.s.ref >= 0:
            d[:, -1] = d[:, -1] / d[fit.s.ref, -1]
        theta0 = lik.join(beta, d)
        mask = engine.curve_mask(lik, t, cause)
        H = float(d[mask].sum())
        solved: list[tuple[float, npt.NDArray]] = [(H, theta0)]

        def profile(a: float) -> float:
            start = min(solved, key=lambda pair: abs(pair[0] - a))[1]
            with np.errstate(all="ignore"):
                sol = engine.maximise_on_curve(
                    lik, start, mask, a, tol=PROFILE_TOL
                )
            if not sol.converged:
                # a point below the maximum would be walked as if it were
                # the profile: nan, which profile_bounds reports
                return np.nan
            if np.isfinite(sol.value):
                solved.append((a, sol.theta))
            return sol.value

        return H, profile

    def _cb_lr(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """``cb(method="lr")``: at each time and covariate row, the
        profile likelihood-ratio interval on the cumulative hazard there,
        ``{a : 2[l_hat - sup{l : Lambda(t | z) = a}] <= chi2_1(1 -
        alpha_ci)}`` (``profile_bounds``, on ``a >= 0``), mapped to
        ``on``'s scale. Offered by ``cb`` only where the regime is
        ``"proved"`` (:func:`curve_lr_regime`); the tests call it on
        other data too."""
        from surpyval._likelihood_ratio.check import bound_as_asked
        from surpyval._likelihood_ratio.profile import profile_bounds

        from .._likelihood_ratio import LikelihoodRegion

        if on == "cif" and not self.single:
            raise ValueError(
                "cb(on='cif', method='lr') of a model with several causes "
                "is not built: the incidence is not a function of one "
                "cause's cumulative hazard, so its constraint is not "
                "linear. Use method='bootstrap' (the default), or "
                "on='Hf' with event= for that cause's cumulative hazard."
            )
        cause = (
            None if event is None and on != "cif" else self._cause_index(event)
        )
        point = np.asarray(getattr(self, on)(x, Z, event), dtype=float)
        x_arr = _times_of(x, point.shape).ravel()
        rows = self._covariate_rows(Z)
        if rows.shape[0] == 1:
            rows = np.repeat(rows, x_arr.size, axis=0)
        H_point = np.ravel(self.Hf(x, Z, event))
        H_point = np.broadcast_to(H_point, x_arr.shape)
        # sf falls as the cumulative hazard rises: its sides swap
        side = bound
        if on == "sf" and bound != "two-sided":
            side = "upper" if bound == "lower" else "lower"
        width = 2 if bound == "two-sided" else 1
        out = np.full((x_arr.size, width), np.nan)
        for i, t in enumerate(x_arr):
            z = rows[i]
            if np.isnan(t) or np.isnan(H_point[i]) or np.any(np.isnan(z)):
                continue
            H, profile = self._curve_profile(float(t), z, cause)
            if (
                not np.isfinite(H_point[i])
                or H_point[i] == 0.0
                and not (self._curve_mask_any(float(t), cause))
            ):
                # past the last atom (infinite) or before any (0): every
                # fit gives this value
                out[i] = H_point[i]
                continue
            ll = profile(H)
            h = 0.05 * H if H > 0 else 1e-3
            curv = -(profile(H + h) - 2.0 * ll + profile(max(H - h, 0.0)))
            curv /= h**2
            cov = (
                np.array([[1.0 / curv]])
                if np.isfinite(curv) and curv > 0
                else None
            )
            region = LikelihoodRegion(
                lambda v: -profile(float(v[0])),
                [H],
                ["Lambda(t)"],
                [(0.0, None)],
                set(),
                cov,
            )
            with bound_as_asked(bound):
                out[i] = profile_bounds(region, "Lambda(t)", alpha_ci, side)
        with np.errstate(over="ignore"):
            if on == "sf":
                out = np.exp(-out)
                if bound == "two-sided":
                    out = out[:, ::-1]
            elif on in ("ff", "cif"):
                out = -np.expm1(-out)
        shaped = out.reshape(point.shape + ((2,) if width == 2 else ()))
        return shaped[()] if shaped.ndim == 0 else shaped

    def _curve_lr_regime(self) -> str:
        """:func:`curve_lr_regime` of the fit's rows (``"restored"`` for
        a model with none): one cause, no coefficient estimated and no
        truncation term make the one curve whose limit is proved."""
        rows = self._fit_data
        if rows is None:
            return "restored"
        K = np.shape(self.betas)[0]
        s = engine.build(
            rows.xl, rows.xr, rows.cause, rows.n, rows.tl, rows.tr, K
        )
        single_curve = (
            K == 1
            and not np.isfinite(np.asarray(self.betas, dtype=float)).any()
            and not np.any(s.coef < 0)
        )
        return curve_lr_regime(rows, single_curve)

    def _curve_wald_regime(self) -> str:
        """Which rows have the Wald bound of the curve (#1650):
        ``"keiding-gill"`` where every row is exact, with one cause, no
        coefficient estimated and no left truncation, whatever the right
        truncation, so that the NPMLE is the product-limit estimator of
        the distribution in reversed time (Lynden-Bell 1971; Keiding and
        Gill 1990, Section 3); else the key of the refusal in
        :data:`_CURVE_WALD_REFUSAL`."""
        rows = self._fit_data
        if rows is None:
            return "restored"
        exact = rows.xl == rows.xr
        if not np.all(exact | np.isinf(rows.xr)) or np.any(rows.cause < -1):
            return "interval"
        events = rows.xl[exact & (rows.cause >= 0)]
        first = events.min() if events.size else np.inf
        # (a left truncation time below every event time cannot bind: the
        # NPMLE puts no mass there, so it truncates nothing)
        left = bool(np.any(np.isfinite(rows.tl) & (rows.tl >= first)))
        truncated = left or bool(np.isfinite(rows.tr).any())
        covariate = np.isfinite(np.asarray(self.betas, dtype=float)).any()
        if covariate:
            return "covariate" if truncated else "covariate-untruncated"
        if not np.all(exact):
            return "censored" if truncated else "censored-untruncated"
        if np.shape(self.betas)[0] != 1:
            return "causes"
        if left:
            return "double"
        return "keiding-gill"

    def _keiding_gill(self, t: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The product-limit estimate in reversed time of the
        distribution function at ``t`` and Greenwood's variance of its
        log: with ``s_j`` the event times, ``d_j`` the events at each and
        ``N_j = #{i : T_i <= s_j <= R_i}`` the units whose truncation
        window covers it (Lynden-Bell 1971),
        ``F(t) = prod_{s_j > t} (1 - d_j / N_j)`` and
        ``var log F(t) = sum_{s_j > t} d_j / (N_j (N_j - d_j))``
        (Keiding and Gill 1990, Section 3a and Theorem 5.1, by reversing
        time, Section 3b; Lagakos, Barraj and De Gruttola 1988). Below
        the first event time ``F`` is 0 (``N = d`` there: no mass lies
        below the least observation) and its variance ``inf``."""
        rows = self._fit_data
        assert rows is not None
        T, R, n = rows.xl, rows.tr, rows.n
        s = np.unique(T)
        d = np.array([n[T == u].sum() for u in s])
        N = np.array([n[(T <= u) & (u <= R)].sum() for u in s])
        with np.errstate(divide="ignore"):
            log_step = np.log1p(-d / N)
            green = d / (N * (N - d))
        later = s[None, :] > np.ravel(t)[:, None]
        log_F = np.where(later, log_step[None, :], 0.0).sum(axis=1)
        var = np.where(later, green[None, :], 0.0).sum(axis=1)
        return np.exp(log_F).reshape(np.shape(t)), var.reshape(np.shape(t))

    def _cb_wald(
        self, x: Any, Z: Any, on: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """``cb(method="wald")``: the delta-method interval of the
        distribution function on the log-log scale of the reversed-time
        survival ``F`` (as Kalbfleisch and Prentice's interval of a
        survival curve, R's ``conf.type="log-log"``), from
        :meth:`_keiding_gill`, mapped to ``on``. ``F`` of 0 (before the
        first event) or 1 (from the last up to the last determined time)
        is its own bound; where the curve is ``nan`` (past that time, or a
        ``nan`` covariate) so is the bound."""
        point = np.asarray(self.ff(x, Z), dtype=float)
        t = _times_of(x, point.shape)
        F, var = self._keiding_gill(t)
        z = norm.isf(alpha_ci / 2 if bound == "two-sided" else alpha_ci)
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.sqrt(var) / np.abs(np.log(F))
            lo = F ** np.exp(z * se)
            hi = F ** np.exp(-z * se)
        edge = (F <= 0.0) | (F >= 1.0)
        lo = np.where(edge, F, lo)
        hi = np.where(edge, F, hi)
        # (nan where the curve is: past its last determined time, or at a
        # row with a nan covariate)
        nan = np.isnan(t) | np.isnan(point)
        lo = np.where(nan, np.nan, lo)
        hi = np.where(nan, np.nan, hi)
        if on == "sf":
            lo, hi = 1.0 - hi, 1.0 - lo
        elif on == "Hf":
            with np.errstate(divide="ignore"):
                lo, hi = -np.log1p(-lo), -np.log1p(-hi)
        if bound == "two-sided":
            out = np.stack([lo, hi], axis=-1)
        else:
            out = lo if bound == "lower" else hi
        return out[()] if out.ndim == 0 else out

    def _curve_mask_any(self, t: float, cause: int | None) -> bool:
        """Whether some atom carries hazard of ``cause`` (every cause for
        ``None``) by ``t``."""
        ends = np.asarray(self.right, dtype=float) <= t
        ends[-1] = False
        allowed = np.asarray(self.allowed, dtype=bool) & ends[None, :]
        return bool(allowed.any() if cause is None else allowed[cause].any())

    @keeps_query_shape
    @wald_by_name_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Pointwise bounds on a curve at covariates ``Z``, by default the
        approximate bootstrap bounds: ``on="sf"`` (default), ``"ff"``,
        ``"Hf"`` or ``"cif"``
        (cause ``event``). ``Z`` is paired with ``x`` as :meth:`sf` pairs
        them. The rows are resampled ``n_boot`` times, the
        model refitted to each sample, and the bounds are the
        percentiles of the refitted curves. They are approximate: the
        NPMLE baseline converges more slowly than root-n, and for
        current-status data the plain bootstrap of it is known not to be
        consistent (Sen, Banerjee and Woodroofe 2010).

        ``method="wald"`` (#1650) is offered where every row is exact,
        with one cause, no coefficient estimated and no left truncation,
        whatever the right truncation: there the NPMLE is the
        product-limit estimator of the distribution in reversed time
        (Lynden-Bell 1971), :math:`\hat F(t) = \prod_{s_j > t} (1 -
        d_j / N_j)` with :math:`N_j = \#\{i : T_i \le s_j \le R_i\}`,
        root-n normal with Greenwood's variance
        :math:`\widehat{var} \log \hat F(t) = \sum_{s_j > t} d_j /
        (N_j (N_j - d_j))` (Keiding and Gill 1990, Section 3a and Theorem
        5.1, with time reversed as in Section 3b; Lagakos, Barraj and De
        Gruttola 1988). The interval is the delta method's on the log-log
        scale of :math:`\hat F` (R's ``conf.type="log-log"`` for the
        reversed-time curve), mapped to ``on``; before the first event
        time :math:`\hat F` is 0 and from the last up to the last
        determined time 1, each its own bound, and where the curve is
        ``nan`` so is the bound. A left truncation time below every event
        time truncates nothing and is allowed.
        (Keiding and Gill's "empty inner risk set", ``N_j = d_j`` within
        the data, has no maximum, and ``fit`` refuses it.) Elsewhere it is
        refused, naming the bootstrap:

        - with interval- or left-censored rows the NPMLE baseline
          converges at the rate n^(1/3) and is not asymptotically normal
          at a point (Huang 1996), and Zeng, Mao and Lin (2016) give a
          variance for the coefficients only;
        - with an estimated covariate and truncation the baseline is root-n
          normal (Rennert and Xie 2022, Theorem 2), but no estimator of its
          variance is published;
        - with right-censored rows under right truncation the censoring is
          left censoring in reversed time and the NPMLE has no closed form;
        - with left and right truncation together, or several causes.

        ``method="lr"``: the profile likelihood-ratio interval on the
        cumulative hazard at each time and covariate row,
        :math:`\{a : 2[\hat l - \sup\{l : \Lambda(t \mid z) = a\}]
        \le \chi^2_1(1 - \alpha)\}`, the baseline (and coefficients)
        re-maximised under the constraint
        (``_cs_npmle.maximise_on_curve``), mapped to ``on``'s scale. It
        is offered only where its chi-square limit is proved: every row
        exact or right censored, one cause, no covariate the fit
        estimates and no truncation term, where the fit is the
        Kaplan-Meier estimate and the interval is Thomas and
        Grunkemeier's (1975), ``KaplanMeier.cb(method="lr")``, within
        the data. (``CoxPH.fit`` comes here for such rows only with a
        truncation time, so in practice one past every time; without
        one it fits the partial likelihood, another model.) Elsewhere it
        is refused:

        - with an estimated covariate, a truncation term or several
          causes (exact and right-censored rows), no limit theorem for
          the baseline at a point is confirmed;
        - with current-status data the limit is Banerjee and Wellner's
          (2001) D without covariates, and only conjectured with them
          (Banerjee 2007, section 4);
        - with other interval censoring, or left or interval censoring
          with truncation, no limit is published.

        The refusals name the bootstrap and ``param_cb`` for the
        coefficients; the Wald one also a parametric fit (``WeibullPH``)
        for Wald bounds on the curves.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.cb(4, [0], n_boot=50, random_state=1).shape
        (2,)
        """
        check_option("on", on, _CB_ON)
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        regime = self._curve_lr_regime()
        wald_regime = self._curve_wald_regime()
        offered: tuple[str, ...] = ("bootstrap",)
        if regime == "proved":
            offered += ("lr",)
        if wald_regime == "keiding-gill":
            offered += ("wald",)
        method = check_bound_method(
            self,
            "cb",
            method,
            offered,
            wald=_CURVE_WALD_REFUSAL.get(wald_regime),
            lr=_CURVE_LR_REFUSAL.get(regime),
        )
        warn_past_tested(alpha_ci, method)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        if on == "cif":
            if event is None and not self.single:
                raise ValueError(
                    "Name the cause for on='cif': event one of "
                    f"{list(self.causes)}."
                )
        check_paired_rows(
            np.size(x), self._covariate_rows(Z).shape[0], grid=False
        )
        if method == "lr":
            return self._cb_lr(x, Z, event, on, alpha_ci, bound)
        if method == "wald":
            return self._cb_wald(x, Z, on, alpha_ci, bound)
        # The curves' other bounds, where the data have one; else the
        # coefficients', where there are any
        others = " or ".join(
            f"method={m!r}" for m in ("lr", "wald") if m in offered
        )
        advice = "treat the bounds as rough"
        if others:
            advice += f", or use {others}"
        elif np.isfinite(self.params).any():
            advice += ", or use param_cb for the coefficients"
        models = self._bootstrap(n_boot, random_state, advice)[1]
        draws = []
        for m in models:
            if m is None:
                continue
            with np.errstate(all="ignore"):
                draws.append(
                    np.asarray(getattr(m, on)(x, Z, event), dtype=float)
                )
        point = np.asarray(getattr(self, on)(x, Z, event), dtype=float)
        out = percentile_interval(
            np.reshape(draws, (len(draws),) + point.shape),
            alpha_ci,
            bound,
            estimate=point,
            nan_skip=True,
            instead=" or ".join(
                [f"method={m!r}" for m in ("wald", "lr") if m in offered]
                or ["an earlier time, which more of the refits reach"]
            ),
            alternative=others or None,
        )
        nan = np.isnan(point)
        if bound == "two-sided":
            nan = nan[..., None]
        return np.where(nan, np.nan, out)

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The coefficient table: one row per cause and covariate, with the
        coefficient, the cause-specific hazard ratio ``exp(coef)``, the
        profile likelihood's standard error, Wald intervals, ``z`` and
        its p-value.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> model.summary()[["coef", "exp(coef)", "se(coef)"]].round(4)
                     coef  exp(coef)  se(coef)
        covariate
        coef_0    -1.3267     0.2654    0.9889
        """
        check_alpha_ci(alpha_ci)
        return coefficient_table(
            self.parameter_names,
            self.params,
            np.asarray(self._se, dtype=float),
            alpha_ci,
            p=self.p_values,
        )

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state.pop("_lr_search", None)
        state.pop("_lr_fit", None)
        return state

    def __repr__(self) -> str:
        out = (
            "Semi-Parametric Regression SurPyval Model"
            + "\n========================================="
            + "\nType                : Proportional Hazards"
            + ("" if self.single else " (cause-specific)")
            + "\nEstimator           : NPMLE (full likelihood, baselines "
            "on the Turnbull intervals)"
        )
        if not self.single:
            out += f"\nCauses              : {list(self.causes)}"
        if np.isfinite(self.tau):
            out += (
                "\nObserved up to      : {:g} (every row right truncated; "
                "nan after)".format(self.tau)
            )
        out += (
            "\nCoefficients        : exp(coef) is the hazard ratio; Wald "
            "95% intervals from the profile likelihood\n"
        )
        return out + coefficient_repr(self.summary()) + "\n"

    # -- serialisation --------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the model to a JSON-serialisable dict; every prediction
        round-trips exactly (the fitted rows are not stored).

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.univariate.regression import CoxNPMLEModel
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> restored = CoxNPMLEModel.from_dict(model.to_dict())
        >>> bool(restored.sf(4, [1]) == model.sf(4, [1]))
        True
        """
        return declared_to_dict(self)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CoxNPMLEModel:
        """
        Rebuild a model from a :meth:`to_dict` dictionary.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.univariate.regression import CoxNPMLEModel
        >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7],
        ...      [1, 4], [2, 6], [5, 9]]
        >>> c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
        >>> model = CoxPH.fit(x, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], c=c)
        >>> CoxNPMLEModel.from_dict(model.to_dict()).beta.round(4)
        array([-1.3267])
        """
        return declared_from_dict(cls, model_dict)

    _model_tag = "CoxNPMLEModel"
    _model_kind = "a proportional hazards model with an NPMLE baseline"
    _fields = (
        Field("estimator", read=False),
        Field("causes", Codec(_native_labels, _cause_labels)),
        Field("single", BOOL),
        Field("betas", ARRAY),
        Field("se", ARRAY, attr="_se"),
        Field("covariance", ARRAY, attr="_covariance", get=_npmle_covariance),
        Field("p_values", ARRAY),
        Field("d", ARRAY),
        Field("left", ARRAY),
        Field("right", ARRAY),
        Field("allowed", Codec(_flags, _flag_array)),
        Field("report_lower", ARRAY),
        # (inf is written as null in strict JSON; its record restores it)
        Field("tau", Codec(float, float, null=np.inf), default=np.inf),
        Field("last_age", FLOAT, attr="_last_age", default=np.nan),
        Field("center", ARRAY, get=lambda model: model._center()),
        Field(
            "_neg_ll",
            get=lambda model: -float(model.log_likelihood),
            restore=_restore_neg_ll,
        ),
        Field(
            "ic_n",
            FLOAT,
            get=lambda model: model._ic_sample_size(),
            restore=lambda model, d: setattr(
                model, "_ic_n", model._restored_ic_n(d)
            ),
        ),
        Field("n_iter", INT, default=0),
        Field("tol", FLOAT, default=1e-10),
        Maximum(),
        COVARIATE_META,
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> CoxNPMLEModel:
        K, p = values["betas"].shape
        values["_covariance"] = values["_covariance"].reshape(K * p, K * p)
        for name in ("d", "allowed", "report_lower"):
            values[name] = values[name].reshape(K, -1)
        return cls()


def _times_of(x: npt.ArrayLike, shape: tuple) -> npt.NDArray:
    """The time of each point of a curve of ``shape`` at ``x``: ``x``
    itself, or, where one time is used for several covariate rows, that
    time once per row, whatever the shape it was given in."""
    t = np.asarray(x, dtype=float)
    return np.broadcast_to(t.reshape(()) if t.size == 1 else t, shape)


def _neglog(S: npt.NDArray) -> npt.NDArray:
    with np.errstate(divide="ignore"):
        return 0.0 - np.log(S)


def _refit(model: CoxNPMLEModel, rows: _Rows) -> CoxNPMLEModel:
    """``model`` refitted to ``rows`` (a bootstrap sample), at the same
    centre convention, with no warnings of its own."""
    K = len(model.causes)
    present = np.unique(rows.cause[rows.cause >= 0])
    if present.size < K:
        raise ValueError("a cause has no failure in the sample")
    refit = fit_npmle(
        rows,
        model.causes,
        model.single,
        tol=model.tol,
        center=bool(np.any(model._center())),
        feature_names=model.feature_names,
        warn_tau=False,
        inference=False,
    )
    refit._covariance = None
    return refit
