"""
Buckley-James semi-parametric accelerated-failure-time regression.

The accelerated-failure-time model writes the (log) lifetime as a linear
function of the covariates plus an error term with an *unspecified*
distribution,

.. math::
    \\log T = \\beta' Z + \\varepsilon ,

so it is the accelerated-time counterpart of Cox proportional hazards (which
leaves the baseline *hazard* unspecified). Buckley & James (1979) fit it under
right-censoring by iterating two steps until the coefficients stop moving:

1. **Impute.** Replace each censored log-time by its conditional expectation
   given that it exceeds the censoring time, estimated from the Kaplan-Meier
   distribution of the current residuals ``e_i = log T_i - beta'Z_i``.
2. **Re-fit.** Update ``beta`` by (weighted) least squares of the imputed
   responses on the covariates.

Only the slope is identified from the least-squares step; the location of the
errors is carried by the residual distribution, so predictions use the
residual Kaplan-Meier directly. Coefficients are reported in surpyval's
accelerated-failure sign convention -- a *positive* coefficient accelerates
failure (shortens life), matching ``WeibullAFT`` and the proportional-hazards
models -- which is the negative of the textbook ``log T = gamma'Z + eps``
slope. Prediction is therefore ``S(t | Z) = S_eps(log t + beta'Z)``.

The residual Kaplan-Meier is given an Efron tail-correction (its largest
residual is treated as an event) so it is a proper distribution and the
conditional means in step 1 are always finite.

The imputed values change by a jump where two residuals change places, so the
equations need not have a solution, and the iteration can go round a cycle
instead of settling -- a known feature of the estimator. Of a cycle of two
values the middle is reported, with ``converged=False``, unless the middle is
itself a solution or lies where the equations jump from one side of 0 to the
other. A warning says how far apart the values are where that is more than
0.01 standard errors.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval.utils.validation import check_bound_method

if TYPE_CHECKING:
    import pandas as pd

from surpyval._bootstrap import (
    Resample,
    Resampling,
    bootstrap_draws,
    check_refits,
    warn_end_refits,
)
from surpyval.serialisation import ARRAY, BOOL, INT, Field, rows_codec
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression.regression_data import COVARIATE_META
from surpyval.utils.data_summary import data_summary
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import bound_signs, percentile_bounds
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import BOUNDS, check_alpha_ci, check_option
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds, who_takes

from .._aliasing import (
    aliased_bound,
    aliased_columns,
    aliased_rows,
    constant_columns,
    expand,
    warn_aliased,
)
from .._residual_aft import RESID_ROUNDING  # noqa: F401 (kept importable)
from .._residual_aft import ResidualAFTModel
from .._residual_aft import residual_km as _residual_km
from .._summary import coefficient_table
from ..regression_data import (
    canonical_rows,
    semi_parametric_inputs,
)


def impute_censored(
    Y: npt.NDArray, delta: npt.NDArray, Zbeta: npt.NDArray, w: npt.NDArray
) -> npt.NDArray:
    """
    Buckley-James imputed responses. Observed (``delta == 1``) rows keep their
    value; each censored row is replaced by ``Zbeta_i + E[e | e > e_i]``, the
    conditional mean of the residual above its censored value under the
    residual Kaplan-Meier. Where nothing lies above (the largest residual) the
    censored value is kept.
    """
    e = Y - Zbeta
    uniq, surv, jumps = _residual_km(e, delta, w)

    # Reverse cumulative sum of the jump-weighted residual values: at index j,
    # sum_{k > j} jumps[k] * uniq[k].
    contrib = (jumps * uniq)[::-1]
    tail_above = np.concatenate([np.cumsum(contrib)[::-1][1:], [0.0]])

    idx = np.searchsorted(uniq, e)
    s_at = surv[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        cond_mean = np.where(s_at > 0, tail_above[idx] / s_at, np.nan)

    imputed = Zbeta + cond_mean
    # Observed rows, and censored rows with no mass above, keep the raw value.
    keep = (delta == 1.0) | ~np.isfinite(imputed)
    return np.where(keep, Y, imputed)


def weighted_slope(
    Z: npt.NDArray, Y: npt.NDArray, w: npt.NDArray
) -> npt.NDArray:
    """Weighted least-squares slope of ``Y`` on ``Z`` with the intercept
    profiled out by centring (the location stays in the residuals)."""
    wsum = w.sum()
    Zbar = (w[:, None] * Z).sum(axis=0) / wsum
    Ybar = (w * Y).sum() / wsum
    Zc = Z - Zbar
    A = (w[:, None] * Zc).T @ Zc
    b = (w * (Y - Ybar))[None, :] @ Zc
    return np.linalg.solve(A, b.ravel())


def aliased_design_columns(Z: npt.NDArray, w: npt.NDArray) -> npt.NDArray:
    """The columns whose coefficients the least-squares step cannot
    determine (#476), to be aliased (see
    :mod:`surpyval.univariate.regression._aliasing`).

    The slope is fitted with the intercept profiled out, so a constant
    column (or any column of a single observation) is that intercept, and
    a column that is a linear combination of the others adds nothing to
    them: the centred Gram matrix is singular in their direction. Such a
    design escaped as a bare ``LinAlgError: Singular matrix``, and was
    then refused with a ``ValueError``; it is aliased, as R's ``lm``
    aliases it.
    """
    Zc = Z - (w[:, None] * Z).sum(axis=0) / w.sum()
    gram = (w[:, None] * Zc).T @ Zc
    return aliased_columns(gram, Z, constant_columns(Z))


def bj_covariance(
    Y: npt.NDArray,
    delta: npt.NDArray,
    Z: npt.NDArray,
    w: npt.NDArray,
    gamma: npt.NDArray,
) -> npt.NDArray | None:
    """Buckley and James's (1979) covariance of the slope ``gamma``:
    least squares on the observed (``delta == 1``) rows alone,

    .. math::
        \\hat\\sigma^2 \\Big[\\sum_{u} w_i (Z_i - \\bar Z_u)
        (Z_i - \\bar Z_u)'\\Big]^{-1}, \\qquad
        \\hat\\sigma^2 = \\frac{\\sum_u w_i (e_i - \\bar e_u)^2}
        {n_u - p - 1},

    the sums over the observed rows, ``e = Y - gamma'Z`` the residuals,
    the bars their (weighted) means, ``n_u`` the number observed and
    ``p`` the number of slopes. It is R ``rms::bj``'s ``var`` (the
    slopes' block). Lai and Ying (1991) showed that it is not a
    consistent estimate of the estimator's variance: it is offered as
    the method defined, and its coverage is what it is.

    Returns ``None`` where it does not exist: fewer than ``p + 2``
    observed, or the observed rows' covariates not of full rank.
    """
    u = (delta == 1) & (w > 0)
    wu = w[u]
    nu = float(wu.sum())
    p = Z.shape[1]
    if nu - p - 1 <= 0:
        return None
    e = Y[u] - Z[u] @ gamma
    sigma2 = float(wu @ (e - wu @ e / nu) ** 2) / (nu - p - 1)
    Zc = Z[u] - (wu @ Z[u]) / nu
    A = (wu[:, None] * Zc).T @ Zc
    # Full rank judged as the fit judges aliasing: each column scaled by
    # its spread, so that its units do not matter
    if aliased_columns(A, Z[u], constant_columns(Z[u])).size:
        return None
    return sigma2 * np.linalg.inv(A)


#: The values of a cycle that are no further apart than this, in standard
#: errors, are not warned of: ``converged`` is False all the same
_QUIET_BELOW = 0.01


class _Iteration(NamedTuple):
    """How the Buckley-James iteration ended."""

    #: The slopes reported
    beta: npt.NDArray
    n_iter: int
    #: Whether they solve the equations, to the tolerance, or lie where these
    #: jump over 0
    converged: bool
    #: The slopes that it went round, one to a row, where it went round a
    #: cycle and did not converge
    cycle: "npt.NDArray | None"


def _fit_beta(
    Y: npt.NDArray,
    delta: npt.NDArray,
    Z: npt.NDArray,
    w: npt.NDArray,
    tol: float,
    max_iter: int,
) -> _Iteration:
    """Run the Buckley-James iteration. Of a cycle of two values the middle is
    taken (and of a longer one, or of none, the last value), and it is told
    whether that is a solution."""

    def step(beta: npt.NDArray) -> npt.NDArray:
        # one round, less the slopes it began from: 0 at a solution
        return (
            weighted_slope(Z, impute_censored(Y, delta, Z @ beta, w), w) - beta
        )

    beta = weighted_slope(
        Z, Y, w
    )  # least squares ignoring censoring, as a start
    history = [beta]
    for it in range(1, max_iter + 1):
        imputed = impute_censored(Y, delta, Z @ beta, w)
        beta_new = weighted_slope(Z, imputed, w)
        if np.linalg.norm(beta_new - beta) < tol:
            return _Iteration(beta_new, it, True, None)
        # Two-cycle detection: the new iterate matches the one before last.
        if len(history) >= 2 and np.linalg.norm(beta_new - history[-2]) < tol:
            ends = np.array([beta_new, beta])
            middle = 0.5 * (beta_new + beta)
            if _solves(step, middle, ends[0] - ends[1], tol):
                return _Iteration(middle, it, True, None)
            return _Iteration(middle, it, False, ends)
        history.append(beta_new)
        beta = beta_new
    # A longer cycle: the last value is that of some rounds before
    gone = np.linalg.norm(np.array(history[:-1]) - beta, axis=1)
    same = np.flatnonzero(gone < tol)
    cycle = np.array(history[same[-1] + 1 :]) if same.size else None
    return _Iteration(beta, it, False, cycle)


def _solves(
    step: Callable[[npt.NDArray], npt.NDArray],
    beta: npt.NDArray,
    along: npt.NDArray,
    tol: float,
) -> bool:
    """Whether ``beta`` solves the equations, ``step(beta) = 0``, to ``tol``,
    or they jump over 0 there: whether 0 is on the line, to ``tol``, between
    what ``step`` is at ``tol`` to either side of it ``along`` a direction."""
    if np.linalg.norm(step(beta)) < tol:
        return True
    by = tol * along / np.linalg.norm(along)
    a, b = step(beta - by), step(beta + by)
    way = b - a
    size = float(way @ way)
    share = min(max(-float(a @ way) / size, 0.0), 1.0) if size > 0 else 0.0
    return bool(np.linalg.norm(a + share * way) < tol)


def _warn_not_converged(
    found: _Iteration, kept: npt.NDArray, se: "npt.NDArray | None"
) -> None:
    """Say how the iteration ended without a solution: how far apart the
    values of a cycle are, in each case of the coefficient that moves most
    for its standard error ``se`` (of the ``kept`` columns). Nothing is said
    of a cycle within ``_QUIET_BELOW`` of a standard error."""
    what = "BuckleyJames did not converge: "
    others = "WeibullAFT or LogNormalAFT, which have a likelihood to maximise."
    if found.cycle is None:
        warnings.warn(
            f"{what}after max_iter={found.n_iter} rounds the coefficients "
            "still move, and the last ones are reported. A larger max_iter "
            "may settle it, but the equations need not have a solution; "
            f"otherwise fit {others}",
            stacklevel=caller_stacklevel(),
        )
        return
    apart = np.ptp(found.cycle, axis=0)
    usable = se is not None and bool(np.all((se > 0) & np.isfinite(se)))
    if usable and se is not None and np.all(apart <= _QUIET_BELOW * se):
        return
    j = int(np.argmax(apart / se if usable else apart))
    size = f"{apart[j]:.2g} apart in coef_{kept[j]}"
    if usable and se is not None:
        size += f" ({apart[j] / se[j]:.2g} of its standard error)"
    count = len(found.cycle)
    values, taken = (
        ("back and forth between two values", "their middle is reported")
        if count == 2
        else (
            f"round a cycle of {count} values",
            "the last of them is reported",
        )
    )
    warnings.warn(
        f"{what}after {found.n_iter} rounds the coefficients go {values}, "
        f"up to {size}, and {taken}. None of these solves the equations, "
        "which need not have a solution. It matters little where the values "
        "are a small part of a standard error apart; otherwise fit "
        f"{others}",
        stacklevel=caller_stacklevel(),
    )


@names_its_missing_bounds
class BuckleyJamesModel(ResidualAFTModel):
    """
    A fitted Buckley-James accelerated-failure-time model.

    Predictions use the residual Kaplan-Meier: ``sf(t | Z) = S_eps(log t +
    beta'Z)``. ``coef`` are the covariate coefficients in surpyval's
    accelerated-failure convention: a positive coefficient accelerates failure
    (shortens life), matching ``WeibullAFT`` and the PH models.

    Examples
    --------
    On the Rossi recidivism data, where ``arrest`` is 1 for an arrest (so
    the censoring flag is ``1 - arrest``), prior convictions (``prio``)
    shorten the time to arrest and financial aid (``fin``) lengthens it:

    >>> from surpyval import BuckleyJames
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> x, c = df["week"].values, 1 - df["arrest"].values
    >>> Z = df[["fin", "age", "prio"]].values
    >>> model = BuckleyJames.fit(x, Z, c=c)
    >>> model.beta.round(4)
    array([-0.2663, -0.0253,  0.0588])
    >>> model.converged
    True
    >>> model.sf([20, 52], [1, 25, 3]).round(4)
    array([0.9444, 0.8113])
    """

    _optimises = "estimating equations"

    #: The name a refusal of a bound gives this model: the fitter that
    #: returns it (#1693), as ``KaplanMeier`` for a ``NonParametric``.
    _bound_label = "BuckleyJames"

    feature_names: list[str] | None = None
    formula: str | None = None
    _model_spec: Any = None
    #: Covariates of the wrong width are refused by name (#657).
    _CHECKS_WIDTH = True

    #: The covariate coefficients (``params`` and ``coef`` are the same
    #: array), in the accelerated-failure convention.
    beta: npt.NDArray
    params: npt.NDArray
    coef: npt.NDArray
    #: The residual Kaplan-Meier the predictions read: the sorted
    #: residuals and the survival at each.
    _resid: npt.NDArray
    _resid_surv: npt.NDArray
    #: The iterations the fit took, and whether they came to a solution of
    #: the estimating equations (or to where these jump over 0). The equations
    #: need not have one: the iteration then goes round a cycle. False with
    #: no warning: the values are less than 0.01 standard errors apart.
    n_iter: int
    converged: bool
    #: The Buckley-James estimator solves its estimating equations by
    #: iterated least squares rather than maximising a likelihood: ``"not
    #: applicable"`` (one of ``MAXIMUM_STATES``,
    #: ``surpyval.utils.no_maximum``); ``converged`` says how it ended.
    maximum: str = "not applicable"
    #: The fitted ``(Y, delta, Z, w)``, for ``param_cb`` and
    #: ``concordance``; ``None`` when not kept.
    _data: tuple | None

    def __init__(
        self,
        beta: npt.ArrayLike,
        resid: npt.NDArray,
        resid_surv: npt.NDArray,
        n_iter: int,
        converged: bool,
        data: tuple | None,
    ) -> None:
        self.beta = np.asarray(beta, dtype=float)
        self.params = self.beta
        self.coef = self.beta
        self._resid = resid
        self._resid_surv = resid_surv
        self.n_iter = n_iter
        self.converged = converged
        self._data = data  # (Y, delta, Z, w) for the bootstrap

    _ALIASED_WHY = (
        "a constant column, which is the intercept the fit profiles out, "
        "or a linear combination of the others"
    )
    _NO_LIKELIHOOD_WHY = (
        "the Buckley-James estimator iterates least squares on imputed "
        "log times, with the residual distribution left unspecified; "
        "there is no likelihood to maximise"
    )

    # -- serialisation -----------------------------------------------------

    _model_tag = "BuckleyJamesModel"
    _model_kind = "a Buckley-James model"
    _dict_notes = """
        Predictions use the residual Kaplan-Meier ``sf(t | Z) =
        S_eps(log t + beta'Z)``, so what is stored is the coefficients
        ``beta`` and the residual survival step arrays (``_resid`` and
        ``_resid_surv``). The fit data ``(Y, delta, Z, w)`` is stored
        too, so the restored model can still run :meth:`param_cb`.
    """
    _fields = (
        Field("beta", ARRAY),
        Field("resid", ARRAY, attr="_resid"),
        Field("resid_surv", ARRAY, attr="_resid_surv"),
        Field("n_iter", INT),
        Field("converged", BOOL),
        Field(
            "data",
            rows_codec("Y", "delta", "Z", "w"),
            attr="_data",
            optional=True,
            default=None,
        ),
        COVARIATE_META,
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> BuckleyJamesModel:
        return cls(
            values.pop("beta"),
            values.pop("_resid"),
            values.pop("_resid_surv"),
            values.pop("n_iter"),
            values.pop("converged"),
            values.pop("_data"),
        )

    def summary(
        self,
        alpha_ci: float = 0.05,
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> pd.DataFrame:
        """
        The coefficient table (#662), in the layout of ``CoxPH``'s
        :meth:`summary`: each coefficient (in the accelerated-failure
        convention, as ``WeibullAFT``'s) and ``exp(coef)``, the factor by
        which a unit of the covariate shortens the life. Buckley and
        James's own standard error is not consistent (Lai and Ying 1991;
        it is ``param_cb(method="wald")``), so ``se(coef)``, ``z`` and
        ``p`` are ``nan``; with ``n_boot`` the intervals are the percentile
        bootstrap intervals of :meth:`param_cb` (``n_boot`` refits,
        seeded by ``random_state``), else ``nan``.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.
        n_boot : int, optional
            The number of bootstrap refits for the intervals; ``None``
            (the default) gives none.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap.

        Returns
        -------
        pandas.DataFrame
            One row per covariate, with the columns of ``CoxPH``'s
            :meth:`summary`.

        Examples
        --------
        >>> from surpyval import BuckleyJames
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = BuckleyJames.fit(x, df[["fin", "age", "prio"]].values, c=c)
        >>> table = model.summary(n_boot=50, random_state=1)
        >>> list(table.index)
        ['coef_0', 'coef_1', 'coef_2']
        >>> bool((table["coef lower 95%"] < table["coef"]).all())
        True
        """
        check_alpha_ci(alpha_ci)
        beta = np.asarray(self.beta, dtype=float)
        nan = np.full(beta.shape, np.nan)
        table = coefficient_table(
            self.parameter_names, beta, nan, alpha_ci, p=nan
        )
        if n_boot is not None:
            bounds = self.param_cb(
                None, alpha_ci, n_boot=n_boot, random_state=random_state
            )
            level = f"{100 * (1 - alpha_ci):g}%"
            lower, upper = bounds[:, 0], bounds[:, 1]
            table["coef lower " + level] = lower
            table["coef upper " + level] = upper
            table["exp(coef) lower " + level] = np.exp(lower)
            table["exp(coef) upper " + level] = np.exp(upper)
        return table

    def param_cb(
        self,
        name: str | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        n_boot: int = 1000,
        random_state: Any = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Confidence bounds on the coefficients: the percentile bootstrap
        (the default) or Buckley and James's Wald bound.

        ``method="bootstrap"`` resamples the observations with
        replacement, refits, and takes percentiles of the refitted
        coefficients. Counts ``n`` are frequency weights, so the
        observations resampled are the rows expanded by their counts: the
        bounds are those of the data written out one row per observation.
        (This was ``bootstrap_ci`` until v0.30.)

        ``method="wald"`` is ``coef +/- z se`` with the standard errors of
        Buckley and James (1979), as R's ``rms::bj`` reports them: the
        least-squares variance of the observed rows alone (see
        :func:`bj_covariance`). Lai and Ying (1991) showed that this
        variance is not consistent for the estimator's, so these bounds
        need not reach their stated coverage; the bootstrap is the
        default for that reason. Where it does not exist (fewer than two
        more observed rows than coefficients, or covariates that are
        constant or collinear among the observed rows) the call refuses,
        naming the bootstrap.

        Parameters
        ----------
        name : str, optional
            A coefficient, one of :attr:`parameter_names`. ``None`` (the
            default) bounds every coefficient.
        alpha_ci : float, optional
            One minus the confidence level of the intervals. Default 0.05.
        bound : ('two-sided', 'lower', 'upper'), optional
            A one-sided bound puts all of ``alpha_ci`` on one side, so it
            is that end of the two-sided interval at ``2 * alpha_ci``.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the resampling. ``None`` (the default) draws from
            numpy's global generator, so ``np.random.seed`` reproduces it.
        method : ('bootstrap', 'wald'), str, optional
            The kind of bound, both described above; ``'bootstrap'`` is
            the default. ``'lr'`` (the estimator is not a
            maximum-likelihood estimate) is refused, with a ``ValueError``
            that says what to use instead.

        Returns
        -------
        numpy.ndarray
            For every coefficient, an ``(n_coef, 2)`` array of ``[lower,
            upper]`` bounds (``(n_coef,)`` one-sided); for one, its
            ``[lower, upper]`` (or the one bound).
        """
        method = check_bound_method(
            self,
            "param_cb",
            method,
            ("bootstrap", "wald"),
            lr=(
                "the estimator solves Buckley and James's (1979) "
                "estimating equation and is not a maximum-likelihood "
                "estimate, so there is no likelihood ratio to invert",
                "method='bootstrap' (the default), or fit a parametric AFT "
                "model (WeibullAFT, LogNormalAFT, ...) for a "
                "profile-likelihood interval",
            ),
        )
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        names = list(self.parameter_names)
        if name is not None and name not in names:
            raise ValueError(
                f"Unknown coefficient {name!r}; this model's coefficients "
                f"are {names}."
            )
        if name is not None:
            aliased = aliased_bound(
                self,
                name,
                bound,
                lambda: self._check_param_cb(
                    method, alpha_ci, bound, n_boot, random_state
                ),
            )
            if aliased is not None:
                # (a one-sided bound is a scalar here, as for the others)
                return aliased if bound == "two-sided" else aliased[0]
        if method == "wald":
            out = self._wald_bounds(alpha_ci, bound)
        else:
            boot = self._bootstrap_draws(n_boot, random_state)
            warn_end_refits(boot, alpha_ci, bound)
            out = np.asarray(percentile_bounds(boot, alpha_ci, bound))
        if name is not None:
            return out[names.index(name)]
        return aliased_rows(self, out, names)

    def _check_param_cb(
        self,
        method: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> None:
        """Refuse what ``method`` refuses of a coefficient's bound, with
        nothing refitted: :meth:`param_cb` answers an aliased coefficient
        with ``nan`` after it."""
        if method == "wald":
            self._wald_bounds(alpha_ci, bound)
        else:
            self._resampling()
            check_refits(n_boot, random_state)

    def _wald_bounds(self, alpha_ci: float, bound: str) -> npt.NDArray:
        """``param_cb(method="wald")``: ``coef +/- z se``, with Buckley
        and James's standard errors (:func:`bj_covariance`)."""
        if self._data is None:
            raise ValueError(
                "param_cb(method='wald') needs the fit data, which this "
                "model does not carry: refit the model."
            )
        Y, delta, Z, w = self._data
        kept = np.flatnonzero(~np.isnan(self.beta))
        cov = bj_covariance(Y, delta, Z[:, kept], w, -self.beta[kept])
        if cov is None:
            raise ValueError(
                "BuckleyJames.param_cb has no Wald bound for this fit: "
                "Buckley and James's variance needs at least two more "
                "observed (uncensored) rows than coefficients, and "
                "covariates that are neither constant nor collinear among "
                "the observed rows. Use "
                "method='bootstrap' (the default)."
            )
        se = np.full(self.beta.shape, np.nan)
        se[kept] = np.sqrt(np.diag(cov))
        alpha, signs = bound_signs(alpha_ci, bound)
        out = self.beta[:, None] + signs * norm.ppf(1 - alpha) * se[:, None]
        return out if bound == "two-sided" else out[:, 0]

    #: Removed in v0.31 (deprecated in v0.30).
    bootstrap_ci = RemovedName(
        "call param_cb(alpha_ci=..., n_boot=..., random_state=...), which "
        "gives the same bounds",
        "0.31",
    )

    def _resampling(self) -> Resampling:
        """The case bootstrap of the data the model was fitted to."""
        if self._data is None:
            raise ValueError(
                "param_cb needs the fit data, which this model does not "
                "carry: its bounds are the bootstrap's, from refits to it."
            )
        Y, delta, Z, w = self._data
        p = self.beta.size
        # The aliased columns (#476) are left out of every refit.
        kept = np.flatnonzero(~np.isnan(self.beta))
        Z = Z[:, kept]
        # The counts ``w`` are frequency weights: a row with count 3 is
        # three observations, as the fit itself treats it. The bootstrap
        # therefore resamples the *observations* -- the rows expanded by
        # their counts -- rather than the rows, which treated each count as
        # one cluster and gave intervals too wide for the data.

        def refit(resample: Resample) -> npt.NDArray:
            idx = resample.drawn
            g = _fit_beta(
                Y[idx], delta[idx], Z[idx], np.ones(idx.size), 1e-5, 100
            ).beta
            # Report in the accelerated-failure sign.
            return expand(-g, kept, p)

        return Resampling(w, refit)

    def _bootstrap_draws(self, n_boot: int, random_state: Any) -> npt.NDArray:
        """The coefficients of ``n_boot`` refits to resampled data."""
        fits = bootstrap_draws(
            self._resampling(), lambda beta: beta, n_boot, random_state
        )
        fits.warn(likelihood=False, advice="treat the bounds as rough")
        return fits.values

    def __repr__(self) -> str:
        lines = [
            "Buckley-James AFT SurPyval Model",
            "================================",
            "Kind                : Semi-Parametric AFT",
            f"Converged           : {self.converged} ({self.n_iter} iters)",
        ]
        if self._data is not None:
            # The data line (#508); the fit keeps the event flag, 1 for a
            # failure, and the counts; Y is the log time, whose distinct
            # values are the distinct times.
            Y, delta, _, w = self._data
            lines.append(
                "Data                : "
                + data_summary(1 - np.asarray(delta, dtype=int), w, x=Y)
            )
        lines += [
            "Coefficients (positive => accelerates failure):",
        ]
        for nm, b in zip(self.parameter_names, self.beta):
            lines.append(f"   {nm:>10}  :  {b: .6f}")
        return "\n".join(lines)


@refuses_fit_bayes(
    "BuckleyJames",
    (
        "it leaves the distribution of the errors unspecified (it is a "
        "least-squares estimating equation, not the likelihood of a model "
        "of the data), so there is nothing for a prior to multiply"
    ),
    "Use WeibullAFT.fit_bayes or LogNormalAFT.fit_bayes, the "
    "accelerated failure time model with a parametric error "
    "distribution, whose coefficients mean what these do.",
)
class BuckleyJames_(FitterRepr):
    """
    The Buckley-James semi-parametric accelerated failure time estimator:
    a least-squares regression of :math:`\\log x` on the covariates in
    which each right-censored time is replaced by its conditional
    expectation under the Kaplan-Meier estimate of the residual
    distribution, iterated to convergence. No baseline distribution is
    assumed.

    Coefficients are reported with the package's AFT sign: a *positive*
    coefficient shortens life (the textbook ``log T = gamma'Z + eps``
    slope is ``-beta``). ``BuckleyJames`` is an instance of this class;
    its ``fit`` returns a
    :class:`~surpyval.univariate.regression.buckley_james.buckley_james.BuckleyJamesModel`.
    """

    #: The ``repr`` (#614)
    fitter_kind = "semi-parametric accelerated failure time fitter"

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        tol: float = 1e-5,
        max_iter: int = 100,
    ) -> BuckleyJamesModel:
        """
        Fit the Buckley-James AFT model.

        Rows with a missing or infinite covariate are dropped, with a
        warning. A column that is constant across the observations (or a
        single observation) cannot be separated from the intercept, nor
        one that is a linear combination of the others from them: such a
        column is aliased, as in :class:`~surpyval.CoxPH`. Its coefficient
        is ``nan`` (``model.aliased`` lists it), the others are those of
        the fit without it, predictions take it as 0, and one warning
        names it. The rows are fitted sorted by every column (time,
        censoring, covariates, count), so the fit, and its bootstrap, is
        the same to the last digit whatever order they are given in.

        Parameters
        ----------
        x : array_like
            Observed (positive) times.
        Z : array_like
            Covariate matrix, one row per observation.
        c : array_like, optional
            Censoring flags: 0 observed, 1 right-censored. Left and interval
            censoring are not supported. Defaults to all observed.
        n : array_like, optional
            Counts per row (frequency weights). Defaults to 1.
        tol : float, optional
            Convergence tolerance on the coefficient step. Default 1e-5.
        max_iter : int, optional
            Maximum Buckley-James iterations. Default 100.

        Returns
        -------
        BuckleyJamesModel
            The fitted model. ``model.converged`` is ``False`` where the
            iteration did not come to a solution of the estimating equations:
            they need not have one, and it can go round a cycle. A warning
            says how far apart the values of the cycle are, or that they
            still move after ``max_iter`` rounds. False with no warning: the
            values are less than 0.01 standard errors apart.

        Examples
        --------
        Log-life falls by 0.5 per unit of the covariate; follow-up ends at
        12:

        >>> import numpy as np
        >>> from surpyval import BuckleyJames
        >>> rng = np.random.default_rng(2)
        >>> Z = rng.normal(size=(100, 1))
        >>> t = np.exp(2.0 - 0.5 * Z[:, 0] + rng.normal(0, 0.5, 100))
        >>> c = (t > 12).astype(int)
        >>> x = np.minimum(t, 12)
        >>> model = BuckleyJames.fit(x, Z, c=c)
        >>> model.beta.round(3)
        array([0.435])
        >>> model.param_cb(random_state=1).round(3)
        array([[0.341, 0.533]])
        >>> model.sf([5, 10], [0.0]).round(4)
        array([0.7366, 0.2693])
        """
        x_a, c_a, n_a, tl_a, Z_a = semi_parametric_inputs(
            x,
            Z,
            c,
            n,
            censoring=(
                "Buckley-James supports only observed (c=0) and "
                "right-censored (c=1) data. "
                + who_takes("inspected", "regression")
            ),
        )
        # The rows in one order, every column sorted, so the fit (and its
        # bootstrap, which resamples them) is the same whatever order they
        # are given in (#760)
        order = canonical_rows(x_a, c_a, n_a, tl_a, Z_a)
        x_a, c_a, n_a, Z_a = (a[order] for a in (x_a, c_a, n_a, Z_a))

        if np.any(x_a <= 0):
            raise ValueError(
                "Buckley-James models log(time); all times must be positive."
            )
        if not np.any((c_a == 0) & (n_a > 0)):
            # It reported converged=True with the least-squares slope of
            # the censoring times (#648).
            raise ValueError(
                "BuckleyJames needs at least one event (c=0); with every "
                "observation censored there is no residual distribution to "
                "estimate."
            )
        p = Z_a.shape[1]
        aliased = aliased_design_columns(Z_a, n_a)
        kept = np.setdiff1d(np.arange(p), aliased)
        if aliased.size:
            warn_aliased(
                aliased,
                "they are constant (the intercept, which the least-squares "
                "step profiles out) or a linear combination of the other "
                "columns",
            )
        Z_k = Z_a[:, kept]

        Y = np.log(x_a)
        delta = (c_a == 0).astype(float)
        # gamma is the textbook ``log T = gamma'Z + eps`` slope; report its
        # negative so a positive coefficient accelerates failure.
        if kept.size:
            found = _fit_beta(Y, delta, Z_k, n_a, tol, max_iter)
        else:
            # Every column aliased: nothing to iterate.
            found = _Iteration(np.zeros(0), 0, True, None)
        gamma = found.beta
        if not found.converged:
            cov = bj_covariance(Y, delta, Z_k, n_a, gamma)
            se = None if cov is None else np.sqrt(np.diag(cov))
            _warn_not_converged(found, kept, se)

        # Final residual distribution used for prediction.
        resid, resid_surv, _ = _residual_km(Y - Z_k @ gamma, delta, n_a)

        return BuckleyJamesModel(
            expand(-gamma, kept, p),
            resid,
            resid_surv,
            found.n_iter,
            found.converged,
            (Y, delta, Z_a, n_a),
        )

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        tol: float = 1e-5,
        max_iter: int = 100,
    ) -> BuckleyJamesModel:
        """
        Fit a Buckley-James model from a pandas DataFrame. See :meth:`fit` for
        the estimator; ``Z_cols`` or ``formula`` selects the covariates.

        Parameters
        ----------
        df : DataFrame
            The data.
        x_col : str
            The column of times.
        Z_cols : str or list of str, optional
            The covariate columns. Give either this or ``formula``.
        c_col, n_col : str, optional
            The censoring-flag and count columns.
        formula : str, optional
            A formula (formulaic syntax) for the covariates.
        tol, max_iter : optional
            As for :meth:`fit`.

        Returns
        -------
        BuckleyJamesModel
            The fitted model, which keeps the covariate names (or formula)
            so it predicts from DataFrame rows.
        """
        return fit_from_columns(self, locals(), design=True, drop_missing=True)


BuckleyJames = BuckleyJames_()

# Temporary aliases for the names these helpers had before they became
# public. Remove them once the open branches that import the old names have
# landed.
_aliased = aliased_design_columns
