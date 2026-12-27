"""How well a proportional hazards score separates subjects: Gönen and
Heller's concordance probability and Royston and Sauerbrei's D and R²_D.

Both read a model's linear predictor :math:`\\eta = \\beta' Z`, a higher
value meaning a higher hazard.

**Gönen and Heller's concordance** (2005) is the probability that, of two
subjects, the one with the higher risk score fails first. Under
proportional hazards that probability for one pair follows from the model
alone: the subject with hazard :math:`e^{\\eta_i}` fails before the one
with :math:`e^{\\eta_j}` with probability
:math:`1 / (1 + e^{\\eta_j - \\eta_i})`. Averaging it over every pair,

.. math::

    K = \\frac{2}{n (n - 1)} \\sum_{i < j}
        \\frac{1}{1 + e^{-|\\eta_i - \\eta_j|}},

needs no event times, so unlike Harrell's C it does not depend on how
much of the follow-up was censored, and it needs no censoring weights as
Uno's C does. A pair with equal scores counts one half, as R's
``CPE::phcpe`` and ``survival::royston`` count it; with few distinct
scores (one covariate of a few levels) that pulls :math:`K` towards 1/2,
and ``ties="exclude"`` averages over the pairs with different scores
instead: the probability, given that the model tells two subjects apart,
that it has them the right way round. It holds only as far as
the proportional hazards model does: check that first. The standard
error is Gönen and Heller's asymptotic one, from a smoothed version of
:math:`K` (each indicator replaced by a normal CDF of bandwidth
:math:`h = \\tfrac12 \\mathrm{sd}(\\eta)\\, n^{-1/3}`), with a term for
the variance of :math:`\\hat\\beta`, as ``CPE::phcpe(..., CPE.SE = TRUE)``
computes it. With tied pairs excluded, :math:`K` is a ratio of two means
over pairs, and the standard error is the ratio's by the delta method
(SurPyval's own derivation, checked by simulation, not ``CPE``'s): each
subject's influence on the ratio, and the same term for
:math:`\\hat\\beta`. No smoothing is needed, the pairs at the kink of
:math:`|\\eta_i - \\eta_j|` being left out.

**Royston and Sauerbrei's D** (2004) is the prognostic separation of the
score: rank the subjects by :math:`\\eta`, turn the ranks into expected
standard normal order statistics (Blom's
:math:`\\Phi^{-1}((r - 3/8) / (n + 1/4))`, tied scores sharing the mean of
theirs), fit a Cox model of the times on these normal scores, and scale
its coefficient by :math:`\\kappa = \\sqrt{8 / \\pi}`. D is then the log
hazard ratio between the two halves of a normally distributed score split
at its median; it depends on the score only through its ranks, so it is
unchanged by any monotone transform and can be computed on new data. Its
standard error is the Cox coefficient's times :math:`\\kappa`. From it,

.. math::

    R^2_D = \\frac{D^2 / \\kappa^2}{\\pi^2 / 6 + D^2 / \\kappa^2},

the share of the variation of the log hazard explained by the score, on
the scale of a model whose residual has the extreme-value variance
:math:`\\pi^2 / 6`.

References
----------
Gönen, M. and Heller, G. (2005), "Concordance probability and
discriminatory power in proportional hazards regression", Biometrika
92(4), 965-970.

Heller, G. and Mo, Q. (2016), "Estimating the concordance probability in a
survival analysis with a discrete number of risk groups", Lifetime Data
Analysis 22(2), 263-279.

Royston, P. and Sauerbrei, W. (2004), "A new measure of prognostic
separation in survival data", Statistics in Medicine 23(5), 723-748.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import expit, ndtr
from scipy.stats import norm

from surpyval.metrics.concordance import (
    CI_METHODS,
    _close,
    _finite,
    _interval,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.validation import check_option, validate_1d

__all__ = [
    "GonenHellerConcordance",
    "RoystonD",
    "gonen_heller_concordance",
    "royston_d",
]

#: Rows of pairs worked out at once: about this many pairs a block.
_BLOCK_PAIRS = 2_000_000

#: Royston and Sauerbrei's scale of D, ``sqrt(8 / pi)``.
KAPPA = float(np.sqrt(8.0 / np.pi))

#: The variance of the standard extreme-value (minimum) distribution.
_EV_VARIANCE = float(np.pi**2 / 6.0)


def _r2_of(d: float) -> float:
    """R²_D of a D."""
    s = (d / KAPPA) ** 2
    return float(s / (_EV_VARIANCE + s))


class GonenHellerConcordance(float):
    r"""Gönen and Heller's concordance probability of a proportional
    hazards score, from :func:`gonen_heller_concordance`: a ``float``, the
    estimate, that carries its standard error and interval.

    Attributes
    ----------
    estimate : float
        :math:`K`, the mean over every pair of subjects of the model's
        probability that the one with the higher score fails first (a
        pair with equal scores counting one half).
    se : float
        Gönen and Heller's asymptotic standard error, including the
        uncertainty of the coefficients.
    ci : tuple of float
        The ``1 - alpha`` interval: ``estimate -/+ z se``
        (``ci_method="normal"``) or that interval on the log-odds scale
        mapped back (``"logit"``).
    alpha : float
        The interval's significance level.
    ci_method : str
        ``"normal"`` or ``"logit"``.
    smoothed : float
        The smoothed estimate the standard error is worked out from.
    bandwidth : float
        The smoothing bandwidth, :math:`\tfrac12 \mathrm{sd}(\eta)
        n^{-1/3}`.
    n : int
        The number of subjects.
    untied_pairs : int or None
        With ``ties="exclude"`` and some pairs tied, how many were not,
        the pairs averaged over (``smoothed`` and ``bandwidth`` are then
        ``nan``); else ``None``.

    Examples
    --------
    >>> from surpyval.metrics import gonen_heller_concordance
    >>> Z = [[0.0], [1.0], [2.0], [3.0]]
    >>> res = gonen_heller_concordance(Z=Z, beta=[0.5], cov=[[0.04]])
    >>> round(res, 4), round(res.se, 4)
    (0.6912, 0.0602)
    """

    def __new__(cls, estimate: float, *args: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, estimate)

    def __init__(
        self,
        estimate: float,
        se: float,
        alpha: float,
        ci_method: str,
        smoothed: float,
        bandwidth: float,
        n: int,
        untied_pairs: int | None = None,
    ) -> None:
        self.estimate = float(estimate)
        self.se = float(se)
        self.alpha = alpha
        self.ci_method = ci_method
        self.ci = _interval(self.estimate, self.se, alpha, ci_method)
        self.smoothed = float(smoothed)
        self.bandwidth = float(bandwidth)
        self.n = n
        self.untied_pairs = untied_pairs

    def __repr__(self) -> str:
        return float.__repr__(self)

    def __str__(self) -> str:
        return float.__repr__(self)

    def __reduce__(self) -> Any:
        return (_restore, (type(self), float(self), self.__dict__))

    def summary(self) -> str:
        """The estimate, its standard error and interval, as text."""
        name = "Gönen and Heller's concordance probability"
        level = round(100 * (1 - self.alpha), 6)
        return (
            name
            + "\n"
            + "=" * len(name)
            + f"\nK                : {self.estimate:.6g}"
            + f"\nStd. error       : {self.se:.6g}"
            + "\n{:<17}: ".format(f"{level:g}% CI")
            + f"({self.ci[0]:.6g}, {self.ci[1]:.6g})"
            + f"\nSubjects         : {self.n}"
            + (
                ""
                if self.untied_pairs is None
                else f"\nUntied pairs     : {self.untied_pairs} of "
                f"{self.n * (self.n - 1) // 2} (tied ones left out)"
            )
        )

    def to_dict(self) -> dict:
        """The result as strict JSON (a non-finite number is ``None``)."""
        return {
            "metric": "gonen_heller_concordance",
            "estimate": _finite(self.estimate),
            "se": _finite(self.se),
            "ci": [_finite(self.ci[0]), _finite(self.ci[1])],
            "alpha": self.alpha,
            "ci_method": self.ci_method,
            "smoothed": _finite(self.smoothed),
            "bandwidth": _finite(self.bandwidth),
            "n": self.n,
            "untied_pairs": self.untied_pairs,
        }


class RoystonD(float):
    r"""Royston and Sauerbrei's D of a risk score, with its standard error
    and :math:`R^2_D`, from :func:`royston_d`: a ``float``, D, that carries
    the rest.

    Attributes
    ----------
    D : float
        The prognostic separation: :math:`\kappa` times the coefficient of
        a Cox model of the times on the normal scores of the ranked risk
        score, :math:`\kappa = \sqrt{8/\pi}`. 0 is no separation; a
        negative D is a score that ranks the subjects the wrong way round.
    se : float
        Its standard error, :math:`\kappa` times the Cox coefficient's.
    ci : tuple of float
        The ``1 - alpha`` interval of D, ``D -/+ z se``.
    r2 : float
        :math:`R^2_D = (D^2/\kappa^2) / (\pi^2/6 + D^2/\kappa^2)`, the
        explained variation (between 0 and 1).
    r2_ci : tuple of float
        The interval of :math:`R^2_D`, D's interval carried through the
        formula (from 0 when D's interval holds 0).
    alpha : float
        The intervals' significance level.
    n : int
        The number of subjects.
    events : int
        The number of events.

    Examples
    --------
    >>> from surpyval.metrics import royston_d
    >>> x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    >>> c = [0, 0, 1, 0, 0, 0, 1, 0, 0, 1]
    >>> risk = [0.4, 1.7, 0.2, -0.5, 1.1, 0.9, -0.3, -1.0, 0.6, 0.1]
    >>> res = royston_d(x, c, risk)
    >>> round(res.D, 4), round(res.se, 4), round(res.r2, 4)
    (0.8657, 0.8169, 0.1518)
    """

    def __new__(cls, D: float, *args: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, D)

    def __init__(
        self, D: float, se: float, alpha: float, n: int, events: int
    ) -> None:
        self.D = float(D)
        self.se = float(se)
        self.alpha = alpha
        z = norm.ppf(1 - alpha / 2)
        self.ci = (self.D - z * self.se, self.D + z * self.se)
        self.r2 = _r2_of(self.D)
        lo, hi = self.ci
        if lo <= 0 <= hi:
            self.r2_ci = (0.0, max(_r2_of(lo), _r2_of(hi)))
        else:
            ends = sorted((_r2_of(lo), _r2_of(hi)))
            self.r2_ci = (ends[0], ends[1])
        self.n = n
        self.events = events

    def __repr__(self) -> str:
        return float.__repr__(self)

    def __str__(self) -> str:
        return float.__repr__(self)

    def __reduce__(self) -> Any:
        return (_restore, (type(self), float(self), self.__dict__))

    def summary(self) -> str:
        """D, its standard error and interval, and R²_D, as text."""
        name = "Royston and Sauerbrei's D"
        level = round(100 * (1 - self.alpha), 6)
        label = "{:<17}: ".format(f"{level:g}% CI")
        return (
            name
            + "\n"
            + "=" * len(name)
            + f"\nD                : {self.D:.6g}"
            + f"\nStd. error       : {self.se:.6g}"
            + "\n"
            + label
            + f"({self.ci[0]:.6g}, {self.ci[1]:.6g})"
            + f"\nR2_D             : {self.r2:.6g}"
            + "\n"
            + label
            + f"({self.r2_ci[0]:.6g}, {self.r2_ci[1]:.6g})"
            + f"\nSubjects         : {self.n}"
            + f"\nEvents           : {self.events}"
        )

    def to_dict(self) -> dict:
        """The result as strict JSON (a non-finite number is ``None``)."""
        return {
            "metric": "royston_d",
            "D": _finite(self.D),
            "se": _finite(self.se),
            "ci": [_finite(self.ci[0]), _finite(self.ci[1])],
            "r2": _finite(self.r2),
            "r2_ci": [_finite(self.r2_ci[0]), _finite(self.r2_ci[1])],
            "alpha": self.alpha,
            "n": self.n,
            "events": self.events,
        }


def _restore(cls: Any, value: float, state: dict) -> Any:
    """A pickled result, rebuilt."""
    result = cls.__new__(cls, value)
    result.__dict__.update(state)
    return result


def _check_alpha(alpha_ci: float) -> None:
    if not 0 < alpha_ci < 1:
        raise ValueError(
            f"'alpha_ci' must be between 0 and 1 (got {alpha_ci!r}); "
            "0.05 gives a 95% interval"
        )


def _model_inputs(
    model: Any, Z: Any
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The design rows, coefficients and their covariance of a fitted
    Cox model, on ``Z`` or the rows it was fitted to."""
    from surpyval.univariate.regression.semi_parametric_regression_model import (  # noqa: E501
        SemiParametricRegressionModel,
    )
    from surpyval.utils.shapes import covariate_rows

    if not isinstance(model, SemiParametricRegressionModel):
        raise TypeError(
            "'model' must be a fitted CoxPH model (got {}). For another "
            "proportional hazards model, such as a parametric one, pass "
            "its covariates as Z=, its coefficients as beta= and their "
            "covariance as cov= instead.".format(type(model).__name__)
        )
    if model.is_stratified:
        raise ValueError(
            "Gönen and Heller's concordance is not available for a "
            "stratified Cox model: its strata have separate baselines, so "
            "the model gives no probability that a subject of one stratum "
            "fails before one of another. Pass each stratum's rows with "
            "Z=, beta= and cov= to score it on its own."
        )
    beta = np.asarray(model.beta, dtype=float).ravel()
    if Z is None:
        data = model._concordance_data()
        if data is None:
            raise ValueError(
                "This model does not keep the covariates it was fitted to "
                "(a model restored with from_dict, or one fitted with "
                "time-varying covariates): pass the rows to score as Z="
            )
        _, _, n, Z_fit = data
        rows = np.repeat(
            covariate_rows(np.asarray(Z_fit, dtype=float), beta.size),
            np.asarray(n, dtype=int),
            axis=0,
        )
    else:
        rows = covariate_rows(model._prepare_Z(Z), beta.size)
    cov = np.asarray(model.covariance(), dtype=float)
    if cov.shape != (beta.size, beta.size):
        raise ValueError(
            "This model has {} coefficients for {} covariates (a "
            "time-varying coefficient), so its score is not one linear "
            "predictor per subject: Gönen and Heller's concordance needs "
            "a proportional hazards model.".format(cov.shape[0], beta.size)
        )
    return rows, beta, cov


def _array_inputs(
    Z: Any, beta: Any, cov: Any
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    if Z is None or beta is None or cov is None:
        raise ValueError(
            "Pass a fitted CoxPH model as 'model', or the covariates 'Z', "
            "the coefficients 'beta' and their covariance 'cov' together "
            "(cov=np.zeros((p, p)) treats the coefficients as known)."
        )
    beta_arr = np.atleast_1d(np.asarray(beta, dtype=float)).ravel()
    p = beta_arr.size
    rows = np.asarray(Z, dtype=float)
    if rows.ndim == 1:
        rows = rows.reshape(-1, 1) if p == 1 else rows.reshape(1, -1)
    if rows.ndim != 2 or rows.shape[1] != p:
        raise ValueError(
            f"'Z' must have one column per coefficient: got shape "
            f"{rows.shape} for {p} coefficient(s) in 'beta'"
        )
    cov_arr = np.asarray(cov, dtype=float).reshape(
        (p, p) if np.size(cov) == p * p else np.shape(cov)
    )
    if cov_arr.shape != (p, p):
        raise ValueError(
            f"'cov' must be {p} by {p}, the coefficients' covariance: got "
            f"shape {np.shape(cov)}"
        )
    return rows, beta_arr, cov_arr


def _gh_sums(eta: npt.NDArray, h: float) -> dict:
    """The sums over every ordered pair Gönen and Heller's estimate and
    its variance are made of, a block of rows at a time."""
    n = eta.size
    step = max(1, _BLOCK_PAIRS // n)
    raw = smooth = smooth_sq = 0.0
    rows_u = np.empty(n)
    grad_w = np.empty(n)
    for start in range(0, n, step):
        stop = min(n, start + step)
        # d[i, j] = eta_j - eta_i
        d = eta[None, :] - eta[start:stop, None]
        p = expit(d)
        raw += float(np.where(d > 0, p, 1.0 - p).sum())
        cdf = ndtr(d / h)
        u = (1.0 - cdf) * (1.0 - p) + cdf * p
        smooth += float(u.sum())
        smooth_sq += float((u * u).sum())
        rows_u[start:stop] = u.sum(axis=1)
        dens = np.exp(-0.5 * (d / h) ** 2) / np.sqrt(2.0 * np.pi) / h
        g = dens * (2.0 * p - 1.0) + p * (1.0 - p) * (2.0 * cdf - 1.0)
        # sum_j g(eta_i - eta_j) = -sum_j g(d[i, j]), g being odd
        grad_w[start:stop] = -g.sum(axis=1)
    return {
        "raw": raw,
        "smooth": smooth,
        "smooth_sq": smooth_sq,
        "rows": rows_u,
        "grad_w": grad_w,
    }


def _score_groups(eta: npt.NDArray, size: float) -> npt.NDArray:
    """A code for each distinct score. Rounding can make the scores of
    equal rows differ in the last digits, by a few units in the last place
    of ``size``, the largest sum of the terms' sizes: sorted, a score
    within ``1e-13 size`` of the one before it is tied with it."""
    order = np.argsort(eta, kind="stable")
    apart = np.diff(eta[order]) > 1e-13 * size
    code = np.empty(eta.size, dtype=int)
    code[order] = np.concatenate([[0], np.cumsum(apart)])
    return code


def _untied(
    eta: npt.NDArray, rows: npt.NDArray, b: npt.NDArray, V: npt.NDArray
) -> tuple[float, float, int]:
    """``(K, its standard error, the untied pairs)``: Gönen and Heller's
    mean over the pairs with different scores.

    With ``p_ij = 1 / (1 + exp(-|eta_i - eta_j|))`` over the ``T`` untied
    pairs, ``K = sum p_ij / T``, a ratio of U-statistics. Subject ``i``
    moves it by ``psi_i = sum_j (p_ij - K) / T`` (over its untied ``j``),
    so sampling the subjects gives ``sum psi_i^2``, and the coefficients
    add ``g' V g``, ``g = sum p (1 - p) sign(eta_i - eta_j) (Z_i - Z_j) /
    T``."""
    n = eta.size
    code = _score_groups(eta, float((np.abs(rows) @ np.abs(b)).max()))
    step = max(1, _BLOCK_PAIRS // n)
    total, count, pull = np.empty(n), np.empty(n), np.empty(n)
    for start in range(0, n, step):
        stop = min(n, start + step)
        d = eta[start:stop, None] - eta[None, :]
        apart = code[start:stop, None] != code[None, :]
        p = expit(np.abs(d))
        total[start:stop] = np.where(apart, p, 0.0).sum(axis=1)
        count[start:stop] = apart.sum(axis=1)
        slope = p * (1.0 - p) * np.sign(d)
        pull[start:stop] = np.where(apart, slope, 0.0).sum(axis=1)
    pairs = float(count.sum()) / 2.0
    K = float(total.sum()) / 2.0 / pairs
    psi = (total - K * count) / pairs
    g = pull @ rows / pairs
    return K, float(np.sqrt(psi @ psi + g @ V @ g)), int(pairs)


def gonen_heller_concordance(
    model: Any = None,
    Z: Any = None,
    *,
    beta: npt.ArrayLike | None = None,
    cov: npt.ArrayLike | None = None,
    alpha_ci: float = 0.05,
    ci_method: str = "normal",
    ties: str = "half",
) -> GonenHellerConcordance:
    r"""Gönen and Heller's concordance probability of a proportional
    hazards model, with its asymptotic standard error.

    The mean over every pair of subjects of the model's probability that
    the one with the higher hazard fails first,
    :math:`K = \frac{2}{n(n-1)} \sum_{i<j} 1 / (1 + e^{-|\eta_i -
    \eta_j|})` with :math:`\eta = \beta' Z` (equal scores count one
    half). It uses the covariates alone, so it does not depend on the
    censoring, which Harrell's C does
    (:func:`~surpyval.metrics.concordance_index`); it is right only as
    far as the proportional hazards model is. See
    :mod:`surpyval.metrics.separation`.

    Parameters
    ----------
    model : CoxPH model, optional
        A fitted, unstratified ``CoxPH`` model: its coefficients, their
        covariance (:meth:`covariance`) and, without ``Z``, the rows it
        was fitted to (each repeated ``n`` times). For any other
        proportional hazards model pass ``Z``, ``beta`` and ``cov``.
    Z : array_like or DataFrame, optional
        The covariates of the subjects to score, one row each (a
        DataFrame for a model fitted with ``fit_from_df``).
    beta : array_like, optional
        Keyword only, without ``model``: the log hazard ratios, one per
        column of ``Z``.
    cov : array_like, optional
        Keyword only, with ``beta``: their covariance. A matrix of zeros
        treats the coefficients as known.
    alpha_ci : float, optional
        Keyword only: the significance level of the interval. Default
        ``0.05``.
    ci_method : {"normal", "logit"}, optional
        Keyword only: the interval on the probability scale (default) or
        on the log-odds scale mapped back, which stays inside (0, 1).
    ties : {"half", "exclude"}, optional
        Keyword only: a pair of equal scores counts one half (the default,
        as ``CPE::phcpe(fit)``), or is left out (the estimate of
        ``phcpe(fit, out.ties = TRUE)``; Heller and Mo 2016 discuss it).
        With no tied pair the two are the same.

    Returns
    -------
    GonenHellerConcordance
        The estimate, a ``float``, carrying ``se``, ``ci`` and the
        smoothed estimate the standard error is worked out from. The
        estimate and standard error are those of R's
        ``CPE::phcpe(fit, CPE.SE = TRUE)``; with tied pairs excluded the
        standard error is SurPyval's own (see
        :mod:`surpyval.metrics.separation`), and nothing is smoothed.

    Raises
    ------
    ValueError
        If fewer than two subjects are scored, or every score is the
        same (then :math:`K = 1/2` and has no standard error), or a
        covariate is missing, or the model is stratified.
    TypeError
        If ``model`` is not a fitted ``CoxPH`` model.

    Notes
    -----
    It takes every pair of subjects, :math:`O(n^2)` work: some seconds at
    10,000 subjects (fifty million pairs), in blocks of fixed memory.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.datasets import load_lung
    >>> from surpyval.metrics import gonen_heller_concordance
    >>> lung = load_lung().dropna(subset=["ph.ecog"])
    >>> lung["censored"] = 1 - lung["status"]  # status 1 is a death
    >>> cox = sp.CoxPH.fit_from_df(
    ...     lung, x_col="time", c_col="censored",
    ...     Z_cols=["age", "sex", "ph.ecog"],
    ... )
    >>> res = gonen_heller_concordance(cox)
    >>> round(res, 4), round(res.se, 4)
    (0.6243, 0.0212)

    A score of three or four levels ties most pairs:

    >>> ecog = sp.CoxPH.fit_from_df(
    ...     lung, x_col="time", c_col="censored", Z_cols=["ph.ecog"]
    ... )
    >>> round(gonen_heller_concordance(ecog), 4)
    0.5873
    >>> round(gonen_heller_concordance(ecog, ties="exclude"), 4)
    0.6387
    """
    check_option("ties", ties, ("half", "exclude"))
    _check_alpha(alpha_ci)
    check_option("ci_method", ci_method, CI_METHODS)
    if model is not None:
        if beta is not None or cov is not None:
            raise ValueError(
                "Pass either a fitted model or 'beta' and 'cov', not both: "
                "the model gives its own coefficients and covariance."
            )
        rows, b, V = _model_inputs(model, Z)
    else:
        rows, b, V = _array_inputs(Z, beta, cov)
    if not (np.isfinite(rows).all() and np.isfinite(b).all()):
        bad = int((~np.isfinite(rows)).any(axis=1).sum())
        raise ValueError(
            f"'Z' has {bad} row(s) with a missing (NaN) or infinite "
            "covariate, or 'beta' is not finite: drop those rows to "
            "score the rest"
        )
    n = rows.shape[0]
    if n < 2:
        raise ValueError(
            f"Gönen and Heller's concordance compares pairs of subjects: "
            f"got {n} row(s) in 'Z'"
        )
    eta = rows @ b
    h = 0.5 * float(np.std(eta, ddof=1)) * n ** (-1.0 / 3.0)
    if not h > 0:
        raise ValueError(
            "Every subject has the same score beta'Z, so every pair is a "
            "tie: the concordance probability is 1/2 and has no standard "
            "error. Score subjects whose covariates differ."
        )
    pairs = n * (n - 1.0)
    if ties == "exclude":
        K, error, untied = _untied(eta, rows, b, V)
        if untied < pairs / 2:
            return GonenHellerConcordance(
                K, error, alpha_ci, ci_method, np.nan, np.nan, n, untied
            )
    s = _gh_sums(eta, h)
    estimate = (s["raw"] - 0.5 * n) / pairs
    # The sums over unordered pairs i < j, in Gönen and Heller's terms.
    a = 0.5 * (s["smooth"] - 0.5 * n) / n
    upper_sq = 0.5 * (s["smooth_sq"] - 0.25 * n)
    scale2 = 2.0 / pairs
    term1 = scale2 * (float((s["rows"] ** 2).sum()) - 2.0 * upper_sq)
    term1 -= scale2 * (
        0.25 * n
        + 4.0 * a * (2.0 * n * a + 0.5 * n)
        - 4.0 * n * n * a * a / (n - 1.0)
    )
    term1 *= 2.0 / pairs
    grad = (2.0 / pairs) * (s["grad_w"] @ rows)
    term2 = float(grad @ V @ grad)
    se = float(np.sqrt(term1 + term2))
    smoothed = 2.0 * a / (n - 1.0)
    return GonenHellerConcordance(
        estimate, se, alpha_ci, ci_method, smoothed, h, n
    )


def _normal_scores(risk: npt.NDArray, tie_tol: float) -> npt.NDArray:
    """Blom's expected normal order statistics of the ranks of ``risk``,
    tied values sharing the mean of theirs. Sorted, a score within the
    tolerance of the one before it is tied with it."""
    n = risk.size
    z = norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    order = np.argsort(risk, kind="stable")
    ranked = risk[order]
    new = np.ones(n, dtype=bool)
    new[1:] = ~_close(ranked[1:], ranked[:-1], tie_tol)
    group = np.cumsum(new) - 1
    means = np.bincount(group, weights=z) / np.bincount(group)
    out = np.empty(n)
    out[order] = means[group]
    return out


def royston_d(
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    risk: npt.ArrayLike,
    n: npt.ArrayLike | None = None,
    *,
    tie_tol: float = 1e-8,
    alpha_ci: float = 0.05,
) -> RoystonD:
    r"""Royston and Sauerbrei's D, the prognostic separation of a risk
    score, with its standard error and the explained variation
    :math:`R^2_D`.

    The subjects are ranked by ``risk`` and the ranks turned into expected
    standard normal order statistics; D is :math:`\sqrt{8/\pi}` times the
    coefficient of a Cox model (Efron's ties) of the times on them, the
    log hazard ratio between the halves of the score split at its median.
    Only the ranks of the score count, so it takes any model's risk
    score: a linear predictor, a forest's cumulative hazard, a network's
    output. See :mod:`surpyval.metrics.separation`.

    Parameters
    ----------
    x : array_like
        Each subject's time (its event, or the time it was censored).
    c : array_like
        ``0`` an event, ``1`` right censored.
    risk : array_like
        Each subject's risk score, higher meaning an earlier event (for a
        ``CoxPH`` model ``numpy.log(model.phi(Z))``).
    n : array_like, optional
        The number of subjects in each row (each counted as its own
        subject). Default one each.
    tie_tol : float, optional
        Keyword only: scores within this of each other (or within 1e-9
        of their size) are tied and share their normal score, as in
        :func:`~surpyval.metrics.concordance_index`; ranked, a run of
        scores each tied with the next is one tie. It keeps subjects with
        the same covariates tied when rounding has made their linear
        predictors differ in the last bits. Default ``1e-8``.
    alpha_ci : float, optional
        Keyword only: the significance level of the intervals. Default
        ``0.05``.

    Returns
    -------
    RoystonD
        D, a ``float``, carrying ``se``, ``ci``, ``r2`` (:math:`R^2_D`)
        and ``r2_ci``. D, its standard error and :math:`R^2_D` are R's
        ``survival::royston(fit)``'s ``D``, ``se(D)`` and ``R.D`` (on new
        data R first refits the score to the new times, which reverses
        the ranks if it predicts them the wrong way round; here such a
        score has a negative D).

    Raises
    ------
    ValueError
        If the lengths differ, a time, score or count is missing, ``c``
        holds anything but 0 and 1, there is no event, or every score is
        the same.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.datasets import load_lung
    >>> from surpyval.metrics import royston_d
    >>> lung = load_lung().dropna(subset=["ph.ecog"])
    >>> x, c = lung["time"].values, 1 - lung["status"].values
    >>> Z = lung[["age", "sex", "ph.ecog"]].values
    >>> cox = sp.CoxPH.fit(x, Z, c=c)
    >>> res = royston_d(x, c, np.log(cox.phi(Z)))
    >>> round(res.D, 4), round(res.se, 4), round(res.r2, 4)
    (0.7396, 0.1377, 0.1155)
    """
    from surpyval import CoxPH

    _check_alpha(alpha_ci)
    if not tie_tol >= 0:
        raise ValueError(
            f"'tie_tol' must be 0 or more (got {tie_tol!r}); 0 ties only "
            "scores within 1e-9 of their size"
        )
    x_arr = validate_1d(x, "x")
    c_arr = validate_1d(c, "c")
    s = validate_1d(risk, "risk")
    n_arr = np.ones_like(x_arr) if n is None else validate_1d(n, "n")
    sizes = {len(x_arr), len(c_arr), len(s), len(n_arr)}
    if len(sizes) != 1:
        raise ValueError(
            "'x', 'c', 'risk' and 'n' must have one value per row: got "
            f"lengths {len(x_arr)}, {len(c_arr)}, {len(s)} and "
            f"{len(n_arr)}"
        )
    for name, arr in (("x", x_arr), ("risk", s), ("n", n_arr)):
        bad = int((~np.isfinite(arr)).sum())
        if bad:
            raise ValueError(
                f"'{name}' has {bad} missing (NaN) or infinite value(s): "
                "drop those rows to measure the rest"
            )
    if not np.isin(c_arr, (0, 1)).all():
        raise ValueError(
            "'c' must be 0 (event) or 1 (right censored): D fits a Cox "
            "model to exact and right-censored times. For left- or "
            "interval-censored times there is no D here; "
            "surpyval.metrics.d_calibration and score_predictions take "
            "other censoring."
        )
    if (n_arr < 0).any() or (n_arr != np.round(n_arr)).any():
        raise ValueError("'n' must be whole counts of 0 or more")
    counts = n_arr.astype(int)
    x_arr, c_arr, s = (np.repeat(a, counts) for a in (x_arr, c_arr, s))
    events = int((c_arr == 0).sum())
    if events == 0:
        raise ValueError(
            "D needs at least one event: every subject is censored"
        )
    if np.all(s == s[0]):
        raise ValueError(
            "Every subject has the same risk score, so it separates no "
            "one: D is 0 by definition. Score subjects that differ."
        )
    q = _normal_scores(s, tie_tol)
    try:
        fit = CoxPH.fit(x_arr, q.reshape(-1, 1), c=c_arr)
    except NoFiniteMaximumError:
        raise NoFiniteMaximumError(
            "D has no finite value on these data: each subject that has the "
            "event has the highest score (or each has the lowest) of all "
            "those still at risk, so the score separates them completely and "
            "the log hazard ratio that D is made of grows without bound. "
            "Compare such scores with surpyval.metrics.concordance_index, "
            "which is 1 (or 0) here, or score more subjects."
        ) from None
    b = float(np.asarray(fit.beta, dtype=float)[0])
    se = float(np.sqrt(fit.covariance()[0, 0]))
    return RoystonD(KAPPA * b, KAPPA * se, alpha_ci, x_arr.size, events)
