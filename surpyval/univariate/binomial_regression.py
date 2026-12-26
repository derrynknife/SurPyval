r"""Binomial regression: failures out of demands, with covariates on the
probability of failing on a demand.

Each row is a group of demands (starts, actuations, firings, doses) made
under one set of conditions, with the number that failed. The failures of
a row are binomial with the row's demands and a probability ``p(z)`` that
depends on the row's covariates through a link,

.. math::

    g(p(z)) = \beta_0 + \beta' z, \qquad
    \text{failures} \sim \text{Binomial}(\text{demands}, p(z)),

with ``g`` the logit, the probit or the complementary log-log (the
probability links of the distributional regressions). It is the
generalised linear model of binomial data (McCullagh and Nelder 1989,
chapter 4), R's ``glm(cbind(failures, demands - failures) ~ ., family =
binomial(link))``. Without covariates it is the fit of
:data:`surpyval.Binomial`'s ``p`` (and of :data:`surpyval.Bernoulli` to the
same demands one at a time).

The engine (``fit_glm``, ``link_pieces``, ``_separated`` and the profile of
any linear function of the coefficients) works on rows of trials with a
design matrix and an offset, and knows nothing of demands: a discrete-time
hazard model on person-period rows (one Bernoulli trial a unit and
period, ``m = 1``, a column per period or a smooth baseline in ``X``) is
the same likelihood, and is meant to be fitted by it.

It imports no plotting library, and scipy only when called.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.serialisation import (
    FLOATS,
    LIST,
    SCHEMA_FIRTH_TRIALS,
    TOLIST,
    Field,
    SerialisableMixin,
    declared_from_dict,
    declared_to_dict,
)
from surpyval.univariate.trial_firth import FirthTrials
from surpyval.univariate.trial_newton import (
    climb,
    trial_curvature,
    trial_score,
)
from surpyval.univariate.trials_maximum import (
    binomial_shortfall,
    is_proven,
    separated_columns,
    state,
    warn_state,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.dataframe import fit_from_columns, named_columns
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.no_bayes import NO_TARGET, refuses_fit_bayes
from surpyval.utils.no_maximum import NoFiniteMaximumError, reached
from surpyval.utils.validation import (
    check_alpha_ci,
    check_bound_method,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds, refuses_arguments

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["BinomialRegression", "BinomialRegressionModel"]

#: The links: those of a probability in the distributional regressions.
LINKS = ("logit", "probit", "cloglog")
_BOUNDS = ("two-sided", "lower", "upper")
_CB_METHODS = ("wald", "lr", "parametric_bootstrap")
#: Why ``method="bootstrap"`` (the case bootstrap) is refused, and what to
#: use: its parametric bootstrap was called ``"bootstrap"`` before v0.34.
_NO_CASE_BOOTSTRAP = (
    "the case bootstrap (the demand rows resampled) is not built for it",
    "method='parametric_bootstrap' (failures simulated from the fit and "
    "refitted, conditional on the model), or method='lr'",
)
_ON = ("failure_probability", "reliability", "linear_predictor")
# The package's names for the same targets: the failure function and the
# survival function over the demands (docs/Conventions.rst).
_ON_ALIASES = {
    "ff": "failure_probability",
    "F": "failure_probability",
    "sf": "reliability",
    "R": "reliability",
}
_HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)
# Fisher scoring stops when the squared Newton decrement, the rise in
# the log-likelihood the next step promises, is below this.
_DECREMENT = 1e-20
_MAX_ITER = 200
# A profile bound runs to the end of the scale (a probability of 0 or 1,
# an infinite coefficient) when the deficit stays below the critical
# value this many doublings of the standard error out.
_MAX_DOUBLINGS = 40


# ---------------------------------------------------------------------------
# The engine: rows of trials, a design matrix and an offset.
# ---------------------------------------------------------------------------


def link_pieces(link: str, eta: npt.NDArray) -> tuple[npt.NDArray, ...]:
    """``(log p, log(1 - p), ratio, weight)`` at the linear predictors
    ``eta``: ``ratio = p'(eta) / (p (1 - p))``, by which the score of a
    row is ``ratio (y - m p)``, and ``weight = p'(eta)^2 / (p (1 - p))``,
    a trial's Fisher information about ``eta``. Each is worked out in
    the form that keeps its digits in both tails."""
    with np.errstate(invalid="ignore"):
        # A missing covariate's nan passes through as nan.
        return _pieces_of(link, np.asarray(eta, dtype=float))


def _pieces_of(link: str, eta: npt.NDArray) -> tuple[npt.NDArray, ...]:
    from scipy import special

    if link == "logit":
        log_p = -np.logaddexp(0.0, -eta)
        log_q = -np.logaddexp(0.0, eta)
        ratio = np.ones_like(eta)
        weight = np.exp(log_p + log_q)
    elif link == "probit":
        log_p = special.log_ndtr(eta)
        log_q = special.log_ndtr(-eta)
        log_phi = -0.5 * eta**2 - _HALF_LOG_2PI
        ratio = np.exp(log_phi - log_p - log_q)
        weight = np.exp(2.0 * log_phi - log_p - log_q)
    else:  # cloglog: p = 1 - exp(-exp(eta))
        e = np.exp(np.clip(eta, -700.0, 700.0))
        log_q = -e
        p = -np.expm1(-e)
        log_p = np.log(p)
        ratio = e / p
        weight = np.exp(2.0 * np.clip(eta, -700.0, 700.0) - e - log_p)
    return log_p, log_q, ratio, weight


def _log_choose(y: npt.NDArray, m: npt.NDArray) -> npt.NDArray:
    """``log C(m, y)``, the binomial likelihood's constant."""
    from scipy.special import gammaln

    return gammaln(m + 1.0) - gammaln(y + 1.0) - gammaln(m - y + 1.0)


def _row_log_likelihood(
    y: npt.NDArray, m: npt.NDArray, link: str, eta: npt.NDArray
) -> npt.NDArray:
    """Each row's binomial log-likelihood without its constant (a
    probability of 0 or 1 with no outcome against it adds 0)."""
    log_p, log_q, _, _ = link_pieces(link, eta)
    with np.errstate(invalid="ignore", over="ignore"):
        fail = np.where(y > 0, y * log_p, 0.0)
        work = np.where(m - y > 0, (m - y) * log_q, 0.0)
    return fail + work


def _log_likelihood(
    y: npt.NDArray, m: npt.NDArray, link: str, eta: npt.NDArray
) -> float:
    return float(np.sum(_row_log_likelihood(y, m, link, eta)))


def score_and_information(
    y: npt.NDArray, m: npt.NDArray, X: npt.NDArray, link: str, eta: Any
) -> tuple[npt.NDArray, npt.NDArray]:
    """The score ``X' s`` and the Fisher information ``X' W X`` of the
    coefficients at the linear predictors ``eta``."""
    log_p, _, ratio, weight = link_pieces(link, eta)
    s = ratio * (y - m * np.exp(log_p))
    W = m * weight
    return X.T @ s, X.T @ (W[:, None] * X)


def _start(
    y: npt.NDArray,
    m: npt.NDArray,
    X: npt.NDArray,
    link: str,
    off: npt.NDArray | float = 0.0,
) -> npt.NDArray:
    """R's start: each row's ``(y + 1/2) / (m + 1)`` on the link scale,
    least squares weighted by the demands."""
    from surpyval.univariate.regression.distributional._links import link as g

    with np.errstate(divide="ignore", invalid="ignore"):
        target = g(link, (y + 0.5) / (m + 1.0)) - off
    root = np.sqrt(m)
    return finite_lstsq(X * root[:, None], target * root, rcond=None)[0]


@np.errstate(all="ignore")
def fit_glm(
    y: npt.NDArray,
    m: npt.NDArray,
    X: npt.NDArray,
    link: str,
    offset: npt.NDArray | None = None,
    start: npt.NDArray | None = None,
) -> tuple[npt.NDArray, float, bool]:
    """Maximise the binomial log-likelihood (without its constant) of
    ``eta = offset + X b`` by Fisher scoring, halving a step that does
    not raise it, and where that does not converge by Newton's method
    (:mod:`~surpyval.univariate.trial_newton`). Returns ``(b, log-likelihood,
    converged)``: converged
    when the squared Newton decrement is below ``_DECREMENT``. On data
    with no finite maximum the coefficients run off and the search stops
    at ``_MAX_ITER`` steps, the probabilities close to their limits."""
    n, k = X.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    if k == 0:
        return np.zeros(0), _log_likelihood(y, m, link, off), True
    if start is None:
        b = _start(y, m, X, link, off)
    else:
        b = np.asarray(start, dtype=float).copy()
    first = b
    ll = _log_likelihood(y, m, link, off + X @ b)
    converged = False
    for _ in range(_MAX_ITER):
        score, info = score_and_information(y, m, X, link, off + X @ b)
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            step = finite_lstsq(info, score, rcond=None)[0]
        decrement = float(score @ step)
        if not np.isfinite(decrement):
            break
        if decrement < _DECREMENT:
            # The last step, from this close, squares the error left.
            b = b + step
            ll = _log_likelihood(y, m, link, off + X @ b)
            converged = True
            break
        t = 1.0
        while t > 1e-12:
            trial = b + t * step
            ll_trial = _log_likelihood(y, m, link, off + X @ trial)
            if ll_trial >= ll - 1e-13 * abs(ll):
                break
            t *= 0.5
        else:
            break
        b, ll = trial, ll_trial
    if not converged and np.all(np.isfinite(b)):
        # (the expected information can be far from the second derivative)
        found = _newton(y, m, X, link, off, (b, first))
        if found is not None:
            return *found, True
    return b, ll, converged


def _newton(
    y: npt.NDArray,
    m: npt.NDArray,
    X: npt.NDArray,
    link: str,
    off: npt.NDArray,
    starts: tuple,
) -> tuple[npt.NDArray, float] | None:
    """The maximum of :func:`fit_glm` and its log-likelihood by Newton's
    method (:mod:`~surpyval.univariate.trial_newton`), from the first of
    ``starts`` that leads there; ``None`` where none does."""

    def slopes(b: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        eta = off + X @ b
        W = trial_curvature(y, m, link, eta)
        return X.T @ trial_score(y, m, link, eta), X.T @ (W[:, None] * X)

    for at in starts:
        b, ll, converged = climb(
            lambda b: _log_likelihood(y, m, link, off + X @ b),
            slopes,
            lambda step: float(np.max(np.abs(X @ step))),
            at,
            _DECREMENT,
        )
        if converged:
            return b, ll
    return None


def fit_proven(
    y: npt.NDArray, m: npt.NDArray, X: npt.NDArray, link: str
) -> tuple[npt.NDArray, bool, bool]:
    """:func:`fit_glm`'s ``(b, converged)``, and whether ``b`` is proven to
    be the maximum. Far from it (a million trials in one row) the expected
    information can be all but 0, and the scoring stops there as if it had
    arrived; where its answer is not proven, that of Newton's method from
    there, or from 0, is taken if it is."""
    b, _, converged = fit_glm(y, m, X, link)
    if is_proven(binomial_shortfall(y, m, X, link, b)):
        return b, True, True
    if np.all(np.isfinite(b)):
        at = np.zeros(b.size)
        for start in (b, at):
            found = _newton(y, m, X, link, np.zeros(y.size), (start,))
            if found is not None and is_proven(
                binomial_shortfall(y, m, X, link, found[0])
            ):
                return found[0], True, True
    return b, converged, False


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _counts(failures: Any, demands: Any) -> tuple[npt.NDArray, npt.NDArray]:
    y = np.asarray(failures, dtype=float).ravel()
    m = np.asarray(demands, dtype=float).ravel()
    if y.size != m.size:
        raise ValueError(
            "failures and demands must have one entry per row, got "
            f"{y.size} failures and {m.size} demands."
        )
    if y.size == 0:
        raise ValueError(
            "failures and demands are empty: give at least one row."
        )
    return y, m


def _check_n_boot(n_boot: Any) -> None:
    """Refuse a number of bootstrap refits that is not one."""
    if not (isinstance(n_boot, (int, np.integer)) and n_boot >= 2):
        raise ValueError(
            f"n_boot must be a whole number of at least 2, got {n_boot!r}."
        )


def _covariates(Z: Any, rows: int) -> tuple[npt.NDArray, list[str] | None]:
    """``Z`` as a ``(rows, k)`` array, with its column names if it is a
    DataFrame."""
    names = None
    if Z is None:
        return np.zeros((rows, 0)), None
    if hasattr(Z, "columns"):
        names = [str(c) for c in Z.columns]
        Z = Z.to_numpy(dtype=float)
    elif hasattr(Z, "name") and hasattr(Z, "to_numpy"):
        names = [str(Z.name)]
        Z = Z.to_numpy(dtype=float)
    try:
        arr = np.asarray(Z, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "Z must hold numbers, one row per row of failures and "
            "demands; encode a categorical covariate as 0/1 columns."
        ) from None
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] != rows:
        raise ValueError(
            f"Z must have one row per row of failures and demands ({rows}),"
            f" got shape {arr.shape}."
        )
    return arr, names


def _check_counts(y: npt.NDArray, m: npt.NDArray) -> None:
    if np.any(m < 1) or np.any(m != np.round(m)):
        raise ValueError(
            "demands must be whole numbers of at least 1 (the demands "
            "made in each row); leave out the rows with no demands."
        )
    if np.any(y < 0) or np.any(y != np.round(y)) or np.any(y > m):
        raise ValueError(
            "failures must be whole numbers from 0 to the row's demands "
            "(the demands in each row that failed)."
        )


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------


def wald_summary(model: Any, alpha_ci: float) -> pd.DataFrame:
    """The ``summary()`` of a binomial or discrete-time regression: each
    parameter's estimate, standard error, Wald ``z``, two-sided p-value
    (R's ``summary.glm``) and Wald bounds at ``alpha_ci``."""
    import pandas as pd
    from scipy import stats

    check_alpha_ci(alpha_ci)
    se = model.standard_errors()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = model.params / se
    p = 2.0 * stats.norm.sf(np.abs(z))
    q = stats.norm.ppf(1.0 - alpha_ci / 2.0)
    level = f"{100 * (1 - alpha_ci):g}%"
    return pd.DataFrame(
        {
            "estimate": model.params,
            "se": se,
            "z": z,
            "p": p,
            f"lower {level}": model.params - q * se,
            f"upper {level}": model.params + q * se,
        },
        index=model.parameter_names,
    )


@names_its_missing_bounds
class BinomialRegressionModel(SerialisableMixin):
    r"""A fitted binomial regression: from
    :meth:`BinomialRegression.fit` or ``fit_from_df``.

    The probability that a demand fails at covariates ``z`` is
    ``p(z) = g^-1(intercept + beta'z)``.

    Attributes
    ----------
    link : str
        ``"logit"``, ``"probit"`` or ``"cloglog"``.
    params : numpy.ndarray
        The intercept, then a coefficient per covariate column (``nan``
        for an aliased one).
    parameter_names : list of str
        ``"intercept"``, then each column's name (``coef_j`` for an
        array).
    aliased : numpy.ndarray
        The indices of the columns of ``Z`` whose coefficients the data
        do not determine (a constant column, or one a combination of
        others): ``nan`` in ``params``, and taken as 0 in predictions.
    firth : bool
        Whether the fit is Firth's (``fit(..., firth=True)``): the estimates
        maximise the penalised likelihood, not the likelihood.
    log_likelihood : float
        The maximised binomial log-likelihood, with the constant
        :math:`\sum \log \binom{m}{y}` as R's ``logLik`` has it. After a
        Firth fit, the same at its estimates, where it is not at its
        maximum.
    penalised_log_likelihood : float or None
        After a Firth fit, its maximised penalised log-likelihood:
        ``log_likelihood`` plus half the log determinant of the Fisher
        information of ``params``. ``None`` otherwise.
    deviance, null_deviance : float
        Twice the log-likelihood below the saturated model's (each row its
        own probability), at the fit and with the intercept alone (each
        at Firth's estimates after a Firth fit).
    df_residual : int
        The rows less the estimated parameters.
    maximum : str
        ``"verified"``: proven to be the maximum. (The likelihood is
        concave, and data on which it has no finite maximum are refused.)
        ``"not proven"`` where the rounding is too coarse for the proof,
        and for a Firth fit, whose penalised likelihood need not be concave:
        it passed the checks at its answer, a maximum with every direction
        leading down, and the highest that the search found from several
        starts, but a higher one can exist.
    maximum_gap : float or None
        The most the log-likelihood can be below its maximum, at most
        0.000001; ``None`` where there is no proof.

    Examples
    --------
    >>> from surpyval import BinomialRegression
    >>> failures = [1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5]
    >>> demands = [120, 95, 140, 110, 80, 100, 130, 90, 150, 105, 85, 115]
    >>> temp = [20, 25, 30, 35, 40, 45, 20, 25, 30, 35, 40, 45]
    >>> model = BinomialRegression.fit(failures, demands, temp)
    >>> model.params.round(4)
    array([-6.3736,  0.0793])
    >>> model.failure_probability([20, 50]).round(4)
    array([0.0083, 0.0825])
    >>> model.cb(50, method="lr").round(4)
    array([0.0429, 0.1454])
    """

    def __init__(
        self,
        link: str,
        params: npt.ArrayLike,
        failures: npt.NDArray,
        demands: npt.NDArray,
        Z: npt.NDArray,
        names: list[str] | None,
        firth: bool = False,
    ) -> None:
        self.link = link
        self.firth = bool(firth)
        self.failures = np.asarray(failures, dtype=float)
        self.demands = np.asarray(demands, dtype=float)
        self.Z = np.asarray(Z, dtype=float).reshape(self.failures.size, -1)
        k = self.Z.shape[1]
        self.columns = (
            list(names)
            if names is not None
            else [f"coef_{j}" for j in range(k)]
        )
        self.parameter_names = ["intercept"] + self.columns
        self.params = np.asarray(params, dtype=float)
        if self.params.shape != (k + 1,):
            raise ValueError(
                f"params must hold the intercept and one coefficient per "
                f"column of Z ({k + 1} values), got {self.params.size}."
            )
        self.aliased = np.flatnonzero(np.isnan(self.params[1:]))
        self._kept = np.flatnonzero(~np.isnan(self.params[1:]))
        # The fit's own coordinates: the kept columns standardised, so the
        # scoring, the profiles and the bootstrap are scaled alike
        # whatever the covariates' units and origins (principle 6).
        Zk = self.Z[:, self._kept]
        self._mean = Zk.mean(axis=0) if Zk.size else np.zeros(0)
        self._sd = Zk.std(axis=0) if Zk.size else np.zeros(0)
        self._sd = np.where(self._sd > 0, self._sd, 1.0)
        self._X = np.column_stack(
            [np.ones(self.failures.size), (Zk - self._mean) / self._sd]
        )
        # b = T bs, from the standardised coefficients bs to the user's.
        p = self._kept.size + 1
        T = np.eye(p)
        T[1:, 1:] = np.diag(1.0 / self._sd)
        T[0, 1:] = -self._mean / self._sd
        self._T = T
        b = self.params[np.r_[0, self._kept + 1]]
        self._bs = np.linalg.solve(T, b)
        eta = self._X @ self._bs
        y, m = self.failures, self.demands
        const = float(np.sum(_log_choose(y, m)))
        self.log_likelihood = _log_likelihood(y, m, link, eta) + const
        saturated = _saturated(y, m) + const
        self.deviance = max(0.0, 2.0 * (saturated - self.log_likelihood))
        null_ll = self._null_log_likelihood()
        self.null_deviance = max(0.0, 2.0 * (saturated - null_ll - const))
        self.df_residual = int(y.size - p)
        score, info = score_and_information(y, m, self._X, link, eta)
        try:
            cov_s = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov_s = np.full((p, p), np.nan)
        self._cov_s = cov_s
        self.maximum_gap: float | None
        self.penalised_log_likelihood: float | None = None
        if self.firth:
            penalised = self._penalised
            assert penalised is not None
            # (the information of params, not of the standardised ones)
            self.penalised_log_likelihood = float(
                penalised.value(self._bs) + const + np.sum(np.log(self._sd))
            )
            self.maximum_gap = None
            self.maximum = reached(penalised.is_maximum(self._bs))
        else:
            self.maximum_gap = binomial_shortfall(
                y, m, self._X, link, self._bs
            )
            self.maximum = state(self.maximum_gap, score, cov_s)

    @property
    def _penalised(self) -> FirthTrials | None:
        """The penalised likelihood of a Firth fit, in the fit's own
        coordinates; ``None`` otherwise."""
        if not self.firth:
            return None
        return FirthTrials(self.failures, self.demands, self._X, self.link)

    def _null_log_likelihood(self) -> float:
        """The log-likelihood (without its constant) of the intercept
        alone, at its own estimate."""
        y, m, X = self.failures, self.demands, self._X[:, :1]
        if not self.firth:
            return fit_glm(y, m, X, self.link)[1]
        b, _ = FirthTrials(y, m, X, self.link).fit()
        return _log_likelihood(y, m, self.link, X @ b)

    # -- the parameters ---------------------------------------------------

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """The covariance of :attr:`params`: the inverse of the Fisher
        (expected) information, which R's ``vcov`` and ``summary.glm``
        report (for the logit link it equals the observed information);
        ``nan`` rows and columns for an aliased coefficient. A Firth fit's
        is that of the likelihood's information, without the penalty's, at
        its estimates, as Heinze and Schemper (2002) take it.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.covariance().round(5)
        array([[ 0.60632, -0.02324],
               [-0.02324,  0.00098]])
        """
        p = self.params.size
        out = np.full((p, p), np.nan)
        idx = np.r_[0, self._kept + 1]
        out[np.ix_(idx, idx)] = self._T @ self._cov_s @ self._T.T
        return out

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The square roots of the diagonal of :meth:`covariance`.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.standard_errors().round(4)
        array([0.7787, 0.0313])
        """
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self.covariance()))

    def neg_ll(self) -> float:
        """``-log_likelihood``, as on every fitted model (after a Firth
        fit, the likelihood's without the penalty).

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100])
        >>> round(model.neg_ll(), 4)
        8.0023
        """
        return -self.log_likelihood

    def aic(self) -> float:
        """Akaike's criterion, ``2k - 2 log L`` with ``k`` the estimated
        parameters (R's ``AIC``). Refused after a Firth fit, which does
        not maximise the likelihood.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100])
        >>> round(model.aic(), 4)
        18.0047
        """
        self._refuse_criterion("aic()")
        return float(2.0 * (self._kept.size + 1) - 2.0 * self.log_likelihood)

    def bic(self) -> float:
        """The Bayesian criterion, ``k log N - 2 log L`` with ``N`` the
        total demands (the trials). R's ``BIC`` takes ``N`` as the rows,
        which changes when the same demands are grouped differently.
        Refused after a Firth fit, as :meth:`aic` is.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100])
        >>> round(model.bic(), 4)
        21.7084
        """
        self._refuse_criterion("bic()")
        k = self._kept.size + 1
        return float(
            k * np.log(self.demands.sum()) - 2.0 * self.log_likelihood
        )

    def _refuse_criterion(self, name: str) -> None:
        """Refuse the information criterion ``name`` of a Firth fit."""
        if self.firth:
            from surpyval.univariate.regression.proportional_hazards.cox_firth import (  # noqa: E501
                FirthRefusal,
            )

            raise FirthRefusal(
                f"{name} is not available for a binomial regression fitted "
                "with firth=True: it maximises the penalised likelihood, "
                "which is not a likelihood to compare models by, and the "
                "likelihood is not at its maximum at the penalised "
                "estimate. Refit without firth for AIC and BIC where that "
                "fit has a maximum, or judge a covariate by whether its "
                "param_cb(name, method='lr') bounds hold 0."
            )

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """The coefficients with their standard errors, Wald ``z`` and
        two-sided p-values (R's ``summary.glm``) and Wald bounds,
        ``nan`` for an aliased one. Where a covariate separates the
        failures (a Firth fit), Wald's are poor: use
        ``param_cb(name, method="lr")``.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.summary().round(4)  # doctest: +NORMALIZE_WHITESPACE
                   estimate      se       z       p  lower 95%  upper 95%
        intercept   -4.1434  0.7787 -5.3212  0.0000    -5.6696    -2.6173
        coef_0       0.0686  0.0313  2.1934  0.0283     0.0073     0.1299
        """
        check_alpha_ci(alpha_ci)
        return wald_summary(self, alpha_ci)

    # -- predictions ------------------------------------------------------

    def _rows(self, Z: Any) -> tuple[npt.NDArray, tuple]:
        """The design rows ``[1, z]`` (kept columns) of ``Z`` and the
        shape of the result."""
        k = self.Z.shape[1]
        if Z is None:
            if k:
                raise ValueError(
                    f"Z is needed: the model has {k} covariate column(s) "
                    f"({', '.join(self.columns)})."
                )
            return np.ones((1, 1)), ()
        if hasattr(Z, "columns"):
            missing = [c for c in self.columns if c not in map(str, Z.columns)]
            if missing:
                raise ValueError(
                    f"Z is missing the column(s) {missing} the model was "
                    "fitted with."
                )
            Z = Z.rename(columns=str)[self.columns].to_numpy(dtype=float)
        arr = np.asarray(Z, dtype=float)
        if k == 1 and arr.ndim <= 1:
            shape = arr.shape
            arr = arr.reshape(-1, 1)
        elif arr.ndim == 1 and arr.size == k:
            shape = ()
            arr = arr.reshape(1, k)
        elif arr.ndim == 2 and arr.shape[1] == k:
            shape = (arr.shape[0],)
        else:
            raise ValueError(
                f"Z must have {k} column(s) ({', '.join(self.columns)}), "
                f"one row per prediction; got shape {arr.shape}."
            )
        rows = np.column_stack([np.ones(arr.shape[0]), arr[:, self._kept]])
        return rows, shape

    def _a(self, rows: npt.NDArray) -> npt.NDArray:
        """The linear functions, in the fit's own coordinates, that give
        the linear predictor at ``rows``."""
        return rows @ self._T

    def linear_predictor(self, Z: Any = None) -> Any:
        """``intercept + beta'z`` at each row of ``Z``.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.linear_predictor([10.0, 30.0]).round(4)
        array([-3.4573, -2.0851])
        """
        rows, shape = self._rows(Z)
        return _shaped(self._a(rows) @ self._bs, shape)

    def failure_probability(self, Z: Any = None, demands: Any = 1) -> Any:
        """The probability of at least one failure in ``demands`` demands
        at each row of ``Z``: ``1 - (1 - p(z))^demands``; with one demand
        (the default), ``p(z)`` itself. ``nan`` covariates give ``nan``.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.failure_probability([10.0, 30.0]).round(4)
        array([0.0306, 0.1106])
        >>> model.failure_probability(30.0, demands=10).round(4)
        np.float64(0.6901)
        """
        return self._on(self.linear_predictor(Z), demands, "failure")

    def reliability(self, Z: Any = None, demands: Any = 1) -> Any:
        """The probability that ``demands`` demands at each row of ``Z``
        all succeed, ``(1 - p(z))^demands``.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.reliability(30.0, demands=10).round(4)
        np.float64(0.3099)
        """
        return self._on(self.linear_predictor(Z), demands, "reliability")

    def _on(self, eta: Any, demands: Any, what: str) -> Any:
        d = np.asarray(demands, dtype=float)
        if np.any(d[np.isfinite(d)] < 0):
            raise ValueError("demands must be 0 or more.")
        _, log_q, _, _ = link_pieces(self.link, eta)
        with np.errstate(invalid="ignore"):
            log_r = d * log_q
        if what == "reliability":
            out = np.exp(log_r)
        else:
            out = -np.expm1(log_r)
        return out[()] if np.ndim(out) == 0 else out

    # -- bounds -----------------------------------------------------------

    @wald_needs_a_maximum
    def cb(
        self,
        Z: Any = None,
        demands: Any = 1,
        on: str = "failure_probability",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""Confidence bounds at each row of ``Z`` on the probability of
        a failure in ``demands`` demands (``on="failure_probability"``,
        the default), on the probability that they all succeed
        (``"reliability"``) or on the linear predictor
        (``"linear_predictor"``).

        Each is a monotone function of the linear predictor
        :math:`\eta = \beta_0 + \beta'z`, so every bound is the bound on
        :math:`\eta` carried through it, and stays in range.

        - ``method="wald"`` (the default): :math:`\hat\eta \pm z\,
          \mathrm{se}(\hat\eta)` from :meth:`covariance`.
        - ``method="lr"``: the likelihood-ratio bounds, the values of
          :math:`\eta` at which the profile log-likelihood is
          :math:`z^2 / 2` below its maximum; better than Wald's with few
          failures. A side the data leave open runs to 0 or 1. After a
          Firth fit, the profile of the *penalised* likelihood (Heinze
          and Schemper 2002), whose bounds are finite.
        - ``method="parametric_bootstrap"``: the parametric bootstrap's
          percentile bounds (Efron & Tibshirani 1993, section 6.5;
          Davison & Hinkley 1997, section 2.2), conditional on the
          model. Each of ``n_boot`` replicates draws every row's
          failures from the binomial with its demands and fitted
          probability and refits. A replicate with no finite maximum
          (no failures at all, say, with rare failures) is kept with its
          probabilities at their limits, and counted in one warning.
          After a Firth fit each refit is Firth's, and all are finite.

        Parameters
        ----------
        Z : array like or DataFrame, optional
            The covariate rows (none for a model without covariates).
        demands : float or array like, optional
            The number of demands, 1 by default.
        on : str, optional
            ``"failure_probability"`` (or ``"ff"``, ``"F"``),
            ``"reliability"`` (or ``"sf"``, ``"R"``) or
            ``"linear_predictor"``.
        alpha_ci : float, optional
            The bounds' total tail probability, 0.05 by default.
        bound : str, optional
            ``"two-sided"`` (a last axis ``[lower, upper]``), ``"lower"``
            or ``"upper"``.
        method : str, optional
            ``"wald"``, ``"lr"`` or ``"parametric_bootstrap"``.
            ``"bootstrap"`` is refused: it is the case bootstrap
            everywhere, which is not built here.
        n_boot : int, optional
            Keyword only: the bootstrap's replicates, 1000 by default.
        random_state : None, int or numpy.random.Generator, optional
            Keyword only: the bootstrap's seed; ``None`` draws from
            numpy's global generator.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.cb(30.0).round(4)
        array([0.064 , 0.1842])
        >>> model.cb(30.0, method="lr").round(4)
        array([0.0612, 0.1785])
        >>> model.cb(30.0, demands=10, on="reliability", bound="lower",
        ...          method="lr").round(4)
        np.float64(0.1621)
        """
        check_alpha_ci(alpha_ci)
        on = _ON_ALIASES.get(on, on)
        if on not in _ON:
            raise ValueError(
                f"on must be one of {_ON} (or 'ff', 'F', 'sf', 'R'), got "
                f"{on!r}."
            )
        rows, shape = self._rows(Z)
        lo, hi = self._eta_bounds(
            self._a(rows), alpha_ci, bound, method, n_boot, random_state, "cb"
        )
        lo, hi = _shaped(lo, shape), _shaped(hi, shape)
        if on == "linear_predictor":
            pair = (lo, hi)
        elif on == "failure_probability":
            pair = (
                self._on(lo, demands, "failure"),
                self._on(hi, demands, "failure"),
            )
        else:
            pair = (
                self._on(hi, demands, "reliability"),
                self._on(lo, demands, "reliability"),
            )
        return _pick(pair, bound)

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str | int,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on one parameter, named as in
        :attr:`parameter_names` (or its index): ``"wald"``, ``"lr"``
        (the profile likelihood's) or ``"parametric_bootstrap"`` bounds, as
        :meth:`cb` takes them. ``nan`` for an aliased coefficient, with a
        warning that says so, by every method.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> model.param_cb("coef_0", method="lr").round(4)
        array([0.0099, 0.1342])
        """
        check_alpha_ci(alpha_ci)
        if isinstance(name, (int, np.integer)) and not isinstance(name, bool):
            index = int(name)
            if not 0 <= index < self.params.size:
                raise ValueError(
                    f"name must be one of {self.parameter_names} or an "
                    f"index below {self.params.size}, got {name!r}."
                )
        elif name in self.parameter_names:
            index = self.parameter_names.index(name)
        else:
            raise ValueError(
                f"name must be one of {self.parameter_names}, got {name!r}."
            )
        if index > 0 and np.isnan(self.params[index]):
            if bound not in _BOUNDS:
                raise ValueError(
                    f"bound must be one of {_BOUNDS}, got {bound!r}."
                )
            # A method the model does not offer is refused first, by name;
            # then the aliased coefficient's nan, with one warning, the
            # same whatever the method (the coefficient of column
            # ``index - 1``, which ``aliased`` lists).
            method = self._checked_method(method, "param_cb")
            from surpyval._bootstrap import check_seed
            from surpyval.univariate.regression._aliasing import (
                aliased_bound,
            )

            def check() -> None:
                # (what the method's refits refuse, with none drawn)
                if method == "parametric_bootstrap":
                    _check_n_boot(n_boot)
                    check_seed(random_state)

            aliased = aliased_bound(
                self, self.parameter_names[index], bound, check
            )
            if aliased is not None:
                return aliased if bound == "two-sided" else aliased[0]
            nan = np.float64(np.nan)
            return np.array([nan, nan]) if bound == "two-sided" else nan
        e = np.zeros(self.params.size)
        e[index] = 1.0
        e = e[np.r_[0, self._kept + 1]]
        lo, hi = self._eta_bounds(
            (e @ self._T)[None, :],
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            "param_cb",
        )
        return _pick((lo[0], hi[0]), bound)

    def _checked_method(self, method: str, name: str) -> str:
        """``method`` for the bound method ``name``, checked against those
        the model offers, refused by name otherwise."""
        return check_bound_method(
            self, name, method, _CB_METHODS, bootstrap=_NO_CASE_BOOTSTRAP
        )

    def _eta_bounds(
        self,
        A: npt.NDArray,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
        name: str,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Lower and upper bounds on each linear function ``A @ bs``
        (one-sided at ``alpha_ci``, or two-sided at ``alpha_ci / 2`` a
        side), for the bound method ``name``."""
        from scipy import stats

        check_alpha_ci(alpha_ci)
        if bound not in _BOUNDS:
            raise ValueError(f"bound must be one of {_BOUNDS}, got {bound!r}.")
        method = self._checked_method(method, name)
        warn_past_tested(alpha_ci, method, depth=1)
        tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
        q = float(stats.norm.ppf(1.0 - tail))
        value = A @ self._bs
        finite = np.all(np.isfinite(A), axis=1)
        lo = np.full(A.shape[0], np.nan)
        hi = np.full(A.shape[0], np.nan)
        if method == "wald":
            se = np.sqrt(np.einsum("ij,jk,ik->i", A, self._cov_s, A))
            lo, hi = value - q * se, value + q * se
            lo[~finite] = hi[~finite] = np.nan
        elif method == "lr":
            # A one-sided bound above one half is the other side's bound
            # at 1 - alpha_ci: the pair is searched there and swapped.
            level, side = signed_side(alpha_ci, bound)
            crit = critical_value(level, side)
            for i in np.flatnonzero(finite):
                lo[i], hi[i] = self._profile(A[i], crit)
            if side != bound:
                lo, hi = hi, lo
        else:
            draws = self._bootstrap(n_boot, random_state)
            from surpyval._bootstrap import warn_end_refits

            values = draws @ A[finite].T
            warn_end_refits(values, alpha_ci, bound, default_rule=True)
            lo[finite] = np.quantile(values, tail, axis=0)
            hi[finite] = np.quantile(values, 1.0 - tail, axis=0)
        return lo, hi

    def _profile(self, a: npt.NDArray, crit: float) -> tuple[float, float]:
        """The likelihood-ratio bounds on ``a @ bs`` (see :func:`_profile`)."""
        return _profile(
            self.failures,
            self.demands,
            self._X,
            self.link,
            self._bs,
            self._cov_s,
            a,
            crit,
            self._penalised,
        )

    def _bootstrap(self, n_boot: int, random_state: Any) -> npt.NDArray:
        """``n_boot`` parametric bootstrap refits, in the fit's own
        coordinates."""
        from surpyval.utils.rng import as_generator

        _check_n_boot(n_boot)
        rng = as_generator(random_state)
        m, X, Zk = self.demands, self._X, self.Z[:, self._kept]
        together = np.zeros(m.size)
        p = -np.expm1(link_pieces(self.link, X @ self._bs)[1])
        out = np.empty((int(n_boot), X.shape[1]))
        open_ = 0
        for r in range(int(n_boot)):
            ys = rng.binomial(m.astype(np.int64), p).astype(float)
            if self.firth:
                drawn = FirthTrials(ys, m, X, self.link)
                out[r] = drawn.fit(self._bs, wide=False)[0]
                continue
            b, _, _ = fit_glm(ys, m, X, self.link, start=self._bs)
            out[r] = b
            open_ += (
                not ys.any()
                or np.array_equal(ys, m)
                or not is_proven(binomial_shortfall(ys, m, X, self.link, b))
                and separated_columns(ys, m, Zk, together) is not None
            )
        if open_:
            warnings.warn(
                f"{open_} of {n_boot} bootstrap refits had no finite "
                "maximum (their failures leave some probability at 0 or "
                "1, as with no failures at all); they are kept with their "
                "probabilities at those limits, so a bound may be 0 or 1. "
                "With so few failures, method='lr' is the bound to use.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return out

    # -- saving -----------------------------------------------------------

    def to_dict(self) -> dict:
        """A plain, JSON-ready dictionary of the model: its link, its
        parameters and the data it was fitted to (which the
        likelihood-ratio and bootstrap bounds refit).

        Examples
        --------
        >>> import surpyval
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0])
        >>> back = surpyval.from_dict(model.to_dict())
        >>> back.failure_probability(30.0).round(4)
        np.float64(0.1106)
        """
        return declared_to_dict(self)

    @classmethod
    def from_dict(cls, model_dict: dict) -> BinomialRegressionModel:
        """Rebuild a model from a :meth:`to_dict` dictionary.

        Examples
        --------
        >>> from surpyval import BinomialRegression, BinomialRegressionModel
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100])
        >>> back = BinomialRegressionModel.from_dict(model.to_dict())
        >>> back.params.round(4)
        array([-2.6391])
        """
        return declared_from_dict(cls, model_dict)

    _model_tag = "BinomialRegressionModel"
    _model_kind = "a binomial regression"
    _fields = (
        Field("link"),
        Field("params", FLOATS.numbers()),
        Field("parameter_names", LIST),
        Field("failures", FLOATS.numbers()),
        Field("demands", FLOATS.numbers()),
        Field("Z", TOLIST),
        # (left out of a maximum-likelihood fit's dictionary)
        Field(
            "firth",
            optional=True,
            get=lambda model: model.firth or None,
            since=SCHEMA_FIRTH_TRIALS,
        ),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> BinomialRegressionModel:
        link = values.pop("link")
        if link not in LINKS:
            raise ValueError(f"link must be one of {LINKS}, got {link!r}.")
        y = values.pop("failures")
        return cls(
            link,
            values.pop("params"),
            y,
            values.pop("demands"),
            values.pop("Z").reshape(y.size, -1),
            values.pop("parameter_names")[1:],
            bool(values.pop("firth", False)),
        )

    def __repr__(self) -> str:
        table = self.summary().round(6).to_string()
        fitted = ""
        if self.firth:
            fitted = (
                "Fitted by  : Firth's penalised likelihood (Jeffreys' prior),"
                " not maximum likelihood\n"
            )
        return (
            "Binomial Regression\n"
            "===================\n"
            f"Link       : {self.link}\n"
            f"{fitted}"
            f"Rows       : {self.failures.size} ({self.demands.sum():g} "
            f"demands, {self.failures.sum():g} failures)\n"
            f"Log-Like   : {self.log_likelihood:.6g}\n"
            f"Deviance   : {self.deviance:.6g} on {self.df_residual} "
            "degrees of freedom\n"
            f"{table}"
        )


def _profile(
    y: npt.NDArray,
    m: npt.NDArray,
    X: npt.NDArray,
    link: str,
    bs: npt.NDArray,
    cov_s: npt.NDArray,
    a: npt.NDArray,
    crit: float,
    penalised: FirthTrials | None = None,
) -> tuple[float, float]:
    """The values of ``a @ bs`` at which twice the profile
    log-likelihood's fall from its maximum is ``crit``: the
    coefficients held to ``a'b = t`` by writing them as ``t a / a'a``
    plus a free part orthogonal to ``a``, a fit with an offset.
    ``penalised``: the profile of a Firth fit's penalised likelihood
    (its information that of every coefficient, the held one too)."""
    from scipy.linalg import null_space
    from scipy.optimize import brentq

    t_hat = float(a @ bs)
    se = float(np.sqrt(a @ cov_s @ a))
    if not (np.isfinite(se) and se > 0):
        se = 1.0
    N = null_space(a[None, :])
    XN = X @ N
    along = X @ a / float(a @ a)
    if penalised is None:
        ll_hat = _log_likelihood(y, m, link, X @ bs)
    else:
        ll_hat = penalised.value(bs)
    start = {"u": N.T @ bs}
    # (a penalised profile can have two maxima at one ``t``, and the one
    # found depend on where the search came from: each ``t`` is asked once)
    known = {t_hat: -crit}

    def gap(t: float) -> float:
        if penalised is not None and t in known:
            return known[t]
        if penalised is None:
            u, ll, _ = fit_glm(
                y, m, XN, link, offset=t * along, start=start["u"]
            )
        else:
            u, ll = penalised.held(t * a / float(a @ a), N, start["u"])
        if np.all(np.isfinite(u)):
            start["u"] = u
        out = 2.0 * (ll_hat - ll) - crit
        known[t] = out = out if np.isfinite(out) else np.inf
        return out

    ends = []
    for side in (-1.0, 1.0):
        start["u"] = N.T @ bs
        step, inner = se, t_hat
        for _ in range(_MAX_DOUBLINGS):
            if gap(t_hat + side * step) >= 0:
                break
            inner = t_hat + side * step
            step *= 2.0
        else:
            ends.append(side * np.inf)
            continue
        outer = t_hat + side * step
        start["u"] = N.T @ bs
        lo, hi = sorted((inner, outer))
        ends.append(
            brentq(gap, lo, hi, xtol=1e-14 * (1.0 + abs(t_hat)), rtol=1e-15)
        )
    return ends[0], ends[1]


def _saturated(y: npt.NDArray, m: npt.NDArray) -> float:
    """The log-likelihood, without its constant, of each row its own
    probability ``y / m``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = y / m
        fail = np.where(y > 0, y * np.log(p), 0.0)
        work = np.where(m > y, (m - y) * np.log1p(-p), 0.0)
    return float(np.sum(fail + work))


def _shaped(values: npt.NDArray, shape: tuple) -> Any:
    out = np.asarray(values, dtype=float).reshape(shape)
    return out[()] if out.ndim == 0 else out


def _pick(pair: tuple, bound: str) -> Any:
    lo, hi = pair
    if bound == "lower":
        return lo
    if bound == "upper":
        return hi
    return np.stack([np.asarray(lo), np.asarray(hi)], axis=-1)


# ---------------------------------------------------------------------------
# The fitter
# ---------------------------------------------------------------------------


@refuses_fit_bayes(
    "BinomialRegression",
    NO_TARGET,
    "Use fit and its bounds.",
)
class BinomialRegression_:
    r"""Binomial regression of failures on demand: each row's failures
    out of its demands, with covariates on the probability that a demand
    fails through a ``logit`` (the default), ``probit`` or ``cloglog``
    link. The fit is maximum likelihood by Fisher scoring, R's
    ``glm(cbind(failures, demands - failures) ~ ., family =
    binomial(link))``; see :class:`BinomialRegressionModel` for what the
    fitted model gives, and every bound (``"wald"``, ``"lr"`` and
    ``"parametric_bootstrap"``) on its parameters and probabilities.

    Without covariates, the fitted probability is the failures over the
    demands, :data:`surpyval.Binomial`'s ``p``. With failures so rare
    that no row has any, the probability's maximum-likelihood estimate is
    0 and the fit refuses: :data:`surpyval.Bernoulli`'s exact
    (Clopper-Pearson) upper bound is the answer then, or
    ``fit(..., firth=True)``, whose penalised estimates are finite, and
    :func:`surpyval.pooled_rate` (``kind="probability"``) pools several
    sources' counts. The go/no-go fit of a stress threshold
    (:func:`surpyval.test_planning.sensitivity_fit`) is the probit or logit
    fit of one stress with the thresholds' distribution as its answer.

    Examples
    --------
    >>> from surpyval import BinomialRegression
    >>> failures = [1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5]
    >>> demands = [120, 95, 140, 110, 80, 100, 130, 90, 150, 105, 85, 115]
    >>> Z = [[20, 0], [25, 0], [30, 0], [35, 0], [40, 0], [45, 0],
    ...      [20, 1], [25, 1], [30, 1], [35, 1], [40, 1], [45, 1]]
    >>> model = BinomialRegression.fit(failures, demands, Z, link="cloglog")
    >>> model.params.round(4)
    array([-6.1279,  0.0789, -0.5551])
    >>> model.failure_probability([[45, 0], [45, 1]]).round(4)
    array([0.0731, 0.0426])
    """

    name = "BinomialRegression"

    #: ``w`` is an argument of the fits only to be refused
    _refuses_weights = True

    def __repr__(self) -> str:
        return "BinomialRegression: failures out of demands with covariates"

    @refuses_arguments(
        **dict.fromkeys(
            ("c", "t", "tl", "tr", "xl", "xr", "e", "i", "s", "a"),
            "Its data are failures out of demands, with no times. For times "
            "to failure with covariates use WeibullPH, WeibullAFT or CoxPH.",
        ),
        x="Give the failures and the demands of each row, fit(failures, "
        "demands, Z).",
        n="The demands of a row are its count: fit(failures, demands, Z).",
        penalizer="firth=True gives penalised estimates, finite where every "
        "row is all failures or none.",
    )
    def fit(
        self,
        failures: npt.ArrayLike,
        demands: npt.ArrayLike,
        Z: Any = None,
        link: str = "logit",
        w: Any = None,
        firth: bool = False,
    ) -> BinomialRegressionModel:
        """Fit the probability of failing on a demand to each row's
        failures and demands.

        Parameters
        ----------
        failures : array like
            The failures in each row (0 to its demands).
        demands : array like
            The demands in each row (whole numbers of at least 1).
        Z : array like or DataFrame, optional
            The covariates, one row per row (a 1-D array for one
            covariate). A DataFrame's column names name the coefficients.
            None fits the intercept alone.
        link : str, optional
            ``"logit"`` (the default), ``"probit"`` or ``"cloglog"``.
        w : array like, optional
            Weights: refused (not built), naming the models that take
            them; rows alike are one row with their failures and demands
            added.
        firth : bool, optional
            ``True`` fits by Firth's penalised likelihood (Firth 1993;
            Heinze and Schemper 2002): half the log determinant of the
            Fisher information, the log of Jeffreys' prior, is added to
            the log-likelihood. Its estimates are finite whatever the
            failures: with none, or with a covariate that separates them,
            where the likelihood has no maximum. Under the logit link it
            also removes the first-order bias of the maximum-likelihood
            estimates (R's ``logistf``); under the others it is Jeffreys'
            prior, finite but not bias-removing. Use ``method="lr"`` for
            its bounds, the penalised likelihood's profile. Defaults to
            ``False``, maximum likelihood.

        Returns
        -------
        BinomialRegressionModel

        Raises
        ------
        NoFiniteMaximumError
            (A ``ValueError``.) When it is proven that the likelihood has no
            finite maximum: no row has a failure (or every demand failed),
            or the covariates separate the rows without failures from the
            rest, so some probability runs to 0 or 1. The message names the
            covariates and says what to use instead. Not raised with
            ``firth=True``.

        Notes
        -----
        A row with a missing value (``nan`` failures, demands or
        covariate) is left out, with one warning giving the count. A
        covariate column the data do not determine (constant, or a
        combination of others) is aliased: ``nan`` in ``params``, with one
        warning, as R reports ``NA``.

        Examples
        --------
        >>> from surpyval import BinomialRegression
        >>> model = BinomialRegression.fit([3, 6, 11], [100, 100, 100],
        ...                                [10.0, 20.0, 30.0], link="probit")
        >>> model.params.round(4)
        array([-2.2086,  0.0327])

        No failure in one group: the likelihood has no maximum, and Firth's
        fit adds, for these two groups, a half to each count.

        >>> model = BinomialRegression.fit([0, 4], [20, 20], [0, 1],
        ...                                firth=True)
        >>> model.failure_probability([0, 1]).round(4)
        array([0.0238, 0.2143])
        >>> model.param_cb("coef_0", method="lr").round(4)
        array([0.0694, 7.3281])
        """
        if w is not None:
            from surpyval.utils.weights import refuse_unsupported_weights

            raise refuse_unsupported_weights(self)
        if link not in LINKS:
            raise ValueError(
                f"link must be one of {LINKS}, got {link!r}: logit is the "
                "default, probit the normal threshold's and cloglog the "
                "one whose coefficients are log hazard ratios per demand."
            )
        y, m = _counts(failures, demands)
        Zarr, names = _covariates(Z, y.size)
        bad = ~(np.isfinite(y) & np.isfinite(m) & np.all(np.isfinite(Zarr), 1))
        if bad.any():
            warnings.warn(
                f"{int(bad.sum())} of {y.size} rows have a missing value "
                "(nan failures, demands or covariate) and are left out of "
                "the fit; fill or remove them to use them.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
            y, m, Zarr = y[~bad], m[~bad], Zarr[~bad]
            if y.size == 0:
                raise ValueError(
                    "Every row has a missing value: no row is left to fit."
                )
        _check_counts(y, m)
        return _fit(y, m, Zarr, names, link, _flag(firth))

    def fit_from_df(
        self,
        df: pd.DataFrame,
        failures_col: str = "failures",
        demands_col: str = "demands",
        Z_cols: str | list[str] | None = None,
        link: str = "logit",
        w_col: str | None = None,
        firth: bool = False,
    ) -> BinomialRegressionModel:
        """Fit from a DataFrame: the failures, demands and covariate
        columns by name (``Z_cols``, none by default), as :meth:`fit`
        (which refuses weights, so ``w_col`` is refused too), with its
        ``link`` and ``firth``.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import BinomialRegression
        >>> df = pd.DataFrame({"failures": [3, 6, 11],
        ...                    "demands": [100, 100, 100],
        ...                    "temp": [10.0, 20.0, 30.0]})
        >>> model = BinomialRegression.fit_from_df(df, Z_cols=["temp"])
        >>> model.parameter_names
        ['intercept', 'temp']
        """
        if w_col is not None:
            from surpyval.utils.weights import refuse_unsupported_weights

            raise refuse_unsupported_weights(self, "fit_from_df", "w_col")
        if not Z_cols:
            Z_cols = None
        return fit_from_columns(self, locals(), read={"Z_cols": named_columns})


def _fit(
    y: npt.NDArray,
    m: npt.NDArray,
    Z: npt.NDArray,
    names: list[str] | None,
    link: str,
    firth: bool = False,
) -> BinomialRegressionModel:
    from surpyval.univariate.regression._aliasing import (
        aliased_columns,
        constant_columns,
    )

    k = Z.shape[1]
    kept = np.arange(k)
    if k:
        centred = Z - Z.mean(axis=0)
        gram = centred.T @ centred
        aliased = aliased_columns(gram, Z, constant_columns(Z))
        if aliased.size:
            shown = ", ".join(
                f"{j} ({names[j]!r})" if names else str(j)
                for j in aliased.tolist()
            )
            warnings.warn(
                f"Covariate column(s) {shown} of Z cannot be estimated: "
                "each is constant or a combination of the others. Their "
                "coefficients are aliased -- reported as nan, as R reports "
                "NA -- and the model is fitted on the other columns; "
                "predictions take them as 0. Remove the column(s) from Z "
                "to fit without this warning.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        kept = np.setdiff1d(np.arange(k), aliased)
    Zk = Z[:, kept]
    mean = Zk.mean(axis=0)
    sd = Zk.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    X = np.column_stack([np.ones(y.size), (Zk - mean) / sd])
    if firth:
        penalised = FirthTrials(y, m, X, link)
        bs, _ = penalised.fit(_start(y, m, X, link), np.zeros(X.shape[1]))
        return _model(link, bs, (mean, sd, kept), y, m, Z, names, True)
    if not y.any() or np.all(y == m):
        raise NoFiniteMaximumError(_no_maximum_message(y, m, []))
    bs, converged, proven = fit_proven(y, m, X, link)
    if not proven:
        moved = separated_columns(y, m, Zk, np.zeros(y.size))
        if moved is not None:
            ran = kept[moved].tolist()
            raise NoFiniteMaximumError(
                _no_maximum_message(
                    y, m, [names[j] if names else f"coef_{j}" for j in ran]
                )
            )
    if not (converged or proven):
        raise ValueError(
            "The binomial regression did not converge in "
            f"{_MAX_ITER} Fisher scoring steps, nor by Newton's "
            "method. Check the covariates for values far from the rest, "
            "or rescale them; or for one that all but separates the rows "
            "with no failures from the others, which is to be rounded, or "
            "its levels merged."
        )
    return _model(link, bs, (mean, sd, kept), y, m, Z, names, False)


def _model(
    link: str,
    bs: npt.NDArray,
    scaling: tuple[npt.NDArray, npt.NDArray, npt.NDArray],
    y: npt.NDArray,
    m: npt.NDArray,
    Z: npt.NDArray,
    names: list[str] | None,
    firth: bool,
) -> BinomialRegressionModel:
    """The model of the standardised coefficients ``bs``, of the columns
    ``kept`` of ``Z`` less their ``mean`` over their ``sd``."""
    mean, sd, kept = scaling
    params = np.full(Z.shape[1] + 1, np.nan)
    params[0] = bs[0] - float(np.sum(bs[1:] * mean / sd))
    params[kept + 1] = bs[1:] / sd
    model = BinomialRegressionModel(link, params, y, m, Z, names, firth)
    warn_state(
        model.maximum,
        (
            "Firth's penalised binomial regression"
            if firth
            else "The binomial regression"
        ),
    )
    return model


def _flag(firth: Any) -> bool:
    """``firth`` as given, refused where it is not True or False."""
    if not isinstance(firth, (bool, np.bool_)):
        raise ValueError(
            f"firth must be True (Firth's penalised likelihood) or False "
            f"(maximum likelihood), got {firth!r}."
        )
    return bool(firth)


def _no_maximum_message(y: npt.NDArray, m: npt.NDArray, ran: list[str]) -> str:
    """The refusal of data whose covariates ``ran`` separate the rows."""
    total = f"{y.sum():g} failures in {m.sum():g} demands"
    if not y.any():
        return (
            f"The binomial regression has no finite maximum: no row has a "
            f"failure ({total}), so the estimate of every probability is 0."
            " Bound the probability instead with the exact (Clopper-"
            "Pearson) upper bound, surpyval.Bernoulli.fit([0], n=[demands])"
            ".param_cb('p', bound='upper'), or pool several sources' "
            "counts with surpyval.pooled_rate(..., kind='probability'), or "
            "fit with firth=True (Firth's penalised likelihood), whose "
            "estimates are finite."
        )
    if np.all(y == m):
        return (
            f"The binomial regression has no finite maximum: every demand "
            f"failed ({total}), so the estimate of every probability is 1."
            " Bound it with surpyval.Bernoulli.fit([1], n=[demands])"
            ".param_cb('p', bound='lower'), or fit with firth=True (Firth's "
            "penalised likelihood), whose estimates are finite."
        )
    return (
        "The binomial regression has no finite maximum: the covariate(s) "
        f"{', '.join(repr(name) for name in ran)} "
        "separate the rows with no failures (or with every demand failed) "
        f"from the rest ({total}), so some probabilities run to 0 or 1 and "
        "their coefficients to infinity. Fit with firth=True (Firth's "
        "penalised likelihood), whose estimates and method='lr' bounds are "
        "finite, or merge the covariate levels that "
        "have no failures with others, or leave the separating covariate "
        "out, or fit those rows on their own with surpyval.Bernoulli's "
        "exact bound (param_cb)."
    )


#: The binomial regression fitter.
BinomialRegression = BinomialRegression_()
