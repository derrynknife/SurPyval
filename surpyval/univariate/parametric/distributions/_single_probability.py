"""
The machinery shared by the two one-parameter probability models.

``Bernoulli`` and ``FixedEventProbability`` are different models -- a
coin flip over ``{0, 1}`` against a flat ``F(x) = p`` -- but their
*estimation* is the same problem: one probability ``p`` in ``(0, 1)``,
fitted from 0/1 observations by a weighted mean, with no offset,
limited-failure or zero-inflation structure. When the classes were split
in 0.20.0 that machinery was copied into both files verbatim; this mixin
is the single copy. Everything distributional -- ``sf``, ``ff``, the
supports, the docstrings that state each model's own convention -- stays
on the classes themselves.
"""

from __future__ import annotations

from typing import Any

import numpy as onp
import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric import uniform_draws
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    reject_structural_params,
)
from surpyval.utils.shapes import numeric_array
from surpyval.utils.surpyval_data import refuses_surpyval_data_with
from surpyval.utils.units import takes_unit
from surpyval.utils.ways_out import refuses_arguments

from ..parametric import Parametric


def _outcome_counts(n: Any, x: Any) -> Any:
    """The count of each outcome: whole numbers of 0 or more, one per
    outcome, not all 0 (an outcome seen no times is a count: ``fit([1,
    0], n=[0, 20])`` is no ones in 20). A negative or fractional count was
    summed into ``p`` as it was, and counts of 0 alone gave ``p = nan``."""
    n_arr = onp.atleast_1d(numeric_array(n, "n"))
    if n_arr.ndim == 2 and n_arr.shape[1] == 1:
        # A column of counts, as every other fit takes it (#485).
        n_arr = n_arr[:, 0]
    if n_arr.shape != (x.shape[0],):
        raise ValueError(
            f"'n' must be one count per row of 'x': got shape "
            f"{n_arr.shape} for {x.shape[0]} rows."
        )
    whole = onp.isfinite(n_arr) & (n_arr == onp.floor(n_arr)) & (n_arr >= 0)
    if not whole.all():
        raise ValueError(
            "'n', the count of each outcome, must be whole numbers of 0 or "
            f"more; got {n_arr[~whole][:5].tolist()}."
        )
    if n_arr.sum() == 0:
        raise ValueError(
            "'n' counts no outcome at all: at least one observation is "
            "needed."
        )
    return n_arr.astype(int)


class SingleProbabilityMixin:
    """``fit``/``from_params``/``entropy``/``random`` for a model whose
    single parameter is an event probability and whose data are 0/1."""

    # Provided by the host class's ParametricFitter initialisation.
    name: str

    def entropy(self, p: Boxable) -> Boxable:
        r"""The (Shannon) entropy of the 0/1 outcome,
        :math:`-(1 - p)\ln(1 - p) - p\ln p`, in nats."""
        return -(1 - p) * np.log1p(-p) - p * np.log(p)

    def random(
        self,
        size: int | tuple[int, ...],
        p: Boxable,
        *,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""

        Draws random samples from the distribution in shape `size`

        Parameters
        ----------

        size : integer or tuple of positive integers
            Shape or size of the random draw
        p : float
            The probability of the ``1`` outcome
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a draw of its own; ``None`` (the
            default) draws from numpy's global stream (see
            :meth:`ParametricFitter.random`).

        Returns
        -------

        random : scalar or numpy array
            Random values drawn from the distribution in shape `size`

        """
        U = uniform_draws(size, random_state)
        return (U <= p).astype(int)

    @refuses_arguments(
        how="The estimate is the proportion of events, which is the maximum "
        "likelihood estimate and the only one there is."
    )
    @takes_unit
    @refuses_surpyval_data_with(
        "The fit of an event's probability takes arrays, not a SurpyvalData, "
        "whose x is a time: give x the outcomes (0 or 1) and n how many "
        "times each was seen."
    )
    def fit(
        self, x: npt.ArrayLike, n: npt.NDArray | None = None
    ) -> Parametric:
        """
        Estimate ``p`` as the (count-weighted) proportion of ones.

        Parameters
        ----------
        x : array like
            The 0/1 outcomes; any other value raises a ``ValueError``.
        n : array like, optional
            The count of each outcome in ``x``, whole numbers. Defaults
            to one each. A count of 0 is an outcome seen no times
            (``fit([1, 0], n=[0, 20])`` is no ones in 20); counts that
            are all 0 are refused.

        Returns
        -------
        Parametric
            The fitted model, with ``params`` holding ``p``. Its
            ``param_cb("p")`` bounds ``p`` from the number of ones and of
            outcomes: ``method="exact"`` (the default, Clopper-Pearson),
            ``"wald"`` (logit scale), ``"lr"`` (likelihood ratio),
            ``"jeffreys"``, or ``"bootstrap"`` and ``"bca"`` (the trials
            resampled); see :func:`probability_bounds`. Its
            ``covariance()`` is the 1 x 1 matrix
            :math:`\\hat p (1 - \\hat p) / N`, ``nan`` when no outcome or
            every outcome is a one (see :func:`probability_covariance`).
            ``cb``, ``quantile_cb`` and ``mean_cb`` are not available: the
            model's uncertainty is that of ``p``.
        """
        x_arr = np.atleast_1d(x)
        if x_arr.shape[0] == 0:
            # As every fit says it (it gave p = nan with numpy's warning)
            raise ValueError(
                "'x' is empty: at least one observation is needed"
            )
        # Each observation must be a 0 or a 1 — elementwise, for any length
        # (the previous check broadcast x against the literal [0, 1], so any
        # input of length != 2 crashed and [1, 1] was rejected, #257).
        if not np.isin(x_arr, (0, 1)).all():
            raise ValueError("'x' must be either 0 or 1")
        n_arr = np.ones_like(x_arr) if n is None else _outcome_counts(n, x_arr)

        model = Parametric(self, "MLE", None, False, False, False)
        # The proportion is the maximum: the log-likelihood is concave in
        # it, and highest there over 0 to 1, the ends included
        model.maximum, model.maximum_gap = "verified", 0.0
        p = (x_arr * n_arr).sum() / n_arr.sum()
        model.params = np.array([p])
        # The bounds on p are computed from these (#580).
        model._event_counts = (
            float((x_arr * n_arr).sum()),
            float(n_arr.sum()),
        )
        # As from_dict sets it, so a fitted and a restored model agree.
        self._set_support(model, False)
        return model

    def _set_support(self, model: Parametric, offset: bool) -> None:
        """The support, as the host class sets it, and the covariance of
        ``p`` from the counts: ``fit`` and ``from_dict`` both come through
        here, so a model restored from a dict saved before the covariance
        was stored has it too."""
        super()._set_support(model, offset)  # type: ignore[misc]
        attach_probability_covariance(model, 0)

    def _probability_cb(
        self,
        model: Parametric,
        name: str,
        alpha_ci: float,
        bound: str,
        method: str | None,
        n_boot: Any = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """``model.param_cb`` for the probability (#580); see
        :func:`probability_bounds`."""
        if name != "p":
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of ['p']"
            )
        return probability_bounds(
            *event_counts(model),
            alpha_ci,
            bound,
            method,
            name,
            n_boot,
            random_state,
        )

    @takes_unit
    def from_params(
        self,
        params: npt.ArrayLike,
        gamma: Boxable | None = None,
        lfp_p: Boxable | None = None,
        f0: Boxable | None = None,
        hr: Boxable | None = None,
    ) -> Parametric:
        """Create a model from its event probability.

        Parameters
        ----------
        params : scalar
            The event probability, between 0 and 1.
        gamma, lfp_p, f0 : None
            Accepted so the signature matches
            :meth:`ParametricFitter.from_params`, and rejected: neither
            model has an offset, limited failure population or zero
            inflation. The probability is ``params``.
        """
        reject_structural_params(self.name, gamma, lfp_p, f0, hr)
        prob = float(np.squeeze(np.asarray(params)))

        if prob > 1:
            raise ValueError("'params' must be less than 1")

        if prob < 0:
            raise ValueError("'params' must be greater than 0")

        model = Parametric(self, "given parameters", None, False, False, False)
        model.params = np.atleast_1d(prob)
        self._set_support(model, False)
        return model


# -- bounds on the probability (#580) --------------------------------------


def event_counts(model: Parametric) -> tuple[float, float]:
    """``(events, trials)`` of a fitted probability model, or the one
    message for a model without them (built from its parameters, or
    restored from a dict written before they were saved)."""
    counts = getattr(model, "_event_counts", None)
    if counts is None:
        raise ValueError(
            "Bounds on the probability of a {} model come from the counts "
            "of events and trials it was fitted to, which this model does "
            "not have (it was built from its parameters, or restored from "
            "a dict saved before v0.23); refit it.".format(model.dist.name)
        )
    return counts


def probability_covariance(events: float, trials: float) -> float:
    r"""
    The variance of the estimated probability :math:`\hat p = k / N`, the
    inverse of the observed information at the estimate,

    .. math::
        \widehat{\mathrm{var}}(\hat p) = \frac{\hat p (1 - \hat p)}{N},

    the entry of ``covariance()`` for ``p`` of a fitted ``Bernoulli``,
    ``FixedEventProbability`` or ``Binomial``.

    ``nan`` when ``k = 0`` or ``k = N``: the formula gives 0 there, which
    would say the probability is known exactly after, say, no failures in
    20 demands. It is not, and no normal approximation describes its
    uncertainty at the edge, so the variance is undefined (as a Wald bound
    there is); ``param_cb("p")`` has the exact bounds.

    Parameters
    ----------
    events : float
        The number of events ``k`` (ones).
    trials : float
        The number of trials ``N``.

    Returns
    -------
    float
        The variance, or ``nan`` at :math:`\hat p = 0` or 1.

    Examples
    --------
    >>> from surpyval.univariate.parametric.distributions._single_probability import (
    ...     probability_covariance,
    ... )
    >>> probability_covariance(8, 10)
    0.016
    >>> probability_covariance(0, 20)
    nan
    """  # noqa: E501
    k, n = float(events), float(trials)
    if not 0 < k < n:
        return float("nan")
    p_hat = k / n
    return p_hat * (1.0 - p_hat) / n


def attach_probability_covariance(model: Parametric, index: int) -> None:
    """Set ``model``'s covariance from its event counts: the variance of
    ``p`` (:func:`probability_covariance`) at ``index``, and zeros for any
    other parameter (a Binomial's known number of trials), as a held
    parameter has. A model without counts (built from its parameters) is
    left without one, so ``covariance()`` refuses as it did."""
    counts = getattr(model, "_event_counts", None)
    if counts is None:
        return
    size = len(model.params)
    cov = np.zeros((size, size))
    cov[index, index] = probability_covariance(*counts)
    model._covariance = cov


#: The ways ``param_cb`` bounds a probability from its counts; the first,
#: ``"exact"`` (Clopper-Pearson), is the default, and the bound kind
#: ``"exact"`` of :func:`~surpyval.utils.validation.check_bound_method`.
PROBABILITY_CB_METHODS = (
    "exact",
    "wald",
    "lr",
    "jeffreys",
    "bootstrap",
    "bca",
)


def probability_bootstrap(
    events: float,
    trials: float,
    alpha_ci: float,
    bound: str,
    kind: str,
    n_boot: Any,
    random_state: Any,
    name: str = "p",
) -> npt.NDArray:
    r"""
    The case bootstrap of the estimated probability :math:`\hat p = k / N`:
    the ``N`` trials, ``k`` of them events, drawn with replacement
    ``n_boot`` times, and :math:`\hat p` refitted to each (Efron &
    Tibshirani 1993, ch. 6 and 13; Davison & Hinkley 1997, section 2.3).
    ``kind="bootstrap"`` is the percentile interval of the refits and
    ``"bca"`` the BCa interval, its acceleration from the jackknife on
    the trials, :math:`(1 - 2\hat p) / (6 \sqrt{N \hat p (1 - \hat p)})`
    (Efron & Tibshirani 1993, eq. 14.15).

    The refits' law is :math:`\mathrm{Binomial}(N, \hat p) / N`. At
    :math:`k = 0` or :math:`k = N` every resample is the sample, so the
    interval is the point :math:`\hat p`, with a warning that says so and
    points to the exact interval: the bootstrap has nothing to resample
    there.
    """
    import warnings

    from surpyval._bootstrap import (
        Resampling,
        bca_interval,
        bootstrap_draws,
        jackknife_acceleration,
        jackknife_draws,
        percentile_interval,
    )
    from surpyval.utils.validation import alpha_ci_error
    from surpyval.utils.warnings import caller_stacklevel

    if not 0 < alpha_ci < 1:
        raise alpha_ci_error(alpha_ci)
    k, n = int(events), int(trials)
    p_hat = np.array([k / n])
    if k in (0, n):
        warnings.warn(
            f"All {n} trials are {'non-events' if k == 0 else 'events'}, so "
            f"every bootstrap resample is the sample and the bootstrap "
            f"interval on {name} is the point {k / n:g}. Use "
            "method='exact' (the default), whose interval is not a point.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    rs = Resampling([n - k, k], lambda r: r.counts[1] / r.counts.sum())
    fits = bootstrap_draws(
        rs, lambda p: [p], n_boot, random_state, point=k in (0, n)
    )
    draws = fits.values.reshape(-1, 1)
    exact = "method='exact' (the default)"
    if kind == "bootstrap":
        out = percentile_interval(
            draws, alpha_ci, bound, p_hat, alternative=exact
        )
    else:
        jack, weights = jackknife_draws(rs, lambda p: [p])
        a = jackknife_acceleration(jack, weights)
        out = bca_interval(draws, p_hat, a, alpha_ci, bound, exact)
    return onp.atleast_1d(onp.asarray(out, dtype=float)[0])


def check_probability_method(method: str | None) -> str:
    """The check of ``method`` on a probability model's ``param_cb``,
    one for every parameter: an unknown value is refused by name with
    the methods there are (principle 2), a known parameter's too
    (``Binomial``'s ``n``, #1937). Returns it as
    :data:`PROBABILITY_CB_METHODS` spells it."""
    from surpyval.utils.validation import check_bound_method

    return check_bound_method(
        "param_cb of a probability model",
        "",
        method,
        PROBABILITY_CB_METHODS,
    )


def probability_bounds(
    events: float,
    trials: float,
    alpha_ci: float = 0.05,
    bound: str = "two-sided",
    method: str | None = None,
    name: str = "p",
    n_boot: Any = 1000,
    random_state: Any = None,
) -> npt.NDArray:
    r"""
    Confidence bound(s) on a binomial probability from ``events`` in
    ``trials``, the bounds ``param_cb`` gives the probability models.

    ``method``:

    - ``"exact"`` (the default, ``None``): Clopper and Pearson (1934), the
      ``Beta(k, N - k + 1)`` quantile at the tail probability below and
      the ``Beta(k + 1, N - k)`` quantile above; 0 below when ``k = 0`` and
      1 above when ``k = N``. It holds at least its level for any ``N``,
      and with no events its one-sided upper bound is
      :math:`1 - \alpha^{1/N}`, the complement of :func:`success_run`.
    - ``"wald"``: on the logit scale, from the information
      :math:`N / (\hat p (1 - \hat p))`; undefined (``nan``, with a
      warning) at :math:`\hat p = 0` or 1.
    - ``"lr"``: the values of :math:`p` whose deviance
      :math:`2[\ell(\hat p) - \ell(p)]` stays below the :math:`\chi^2_1`
      critical value; at :math:`\hat p = 0` the lower bound is 0 and the
      upper :math:`1 - e^{-c / (2N)}`.
    - ``"jeffreys"``: the equal-tailed interval of the posterior from
      Jeffreys' prior, the ``Beta(k + 1/2, N - k + 1/2)`` quantiles at the
      tail probability either side; 0 below when ``k = 0`` and 1 above when
      ``k = N`` (Brown, Cai and DasGupta, 2001). Narrower than the exact
      interval, with coverage close to its level on average over ``p``
      rather than at least its level at every ``p``. As R's
      ``binom::binom.confint(k, N, methods = "bayes", type = "central")``.
    - ``"bootstrap"`` and ``"bca"``: the case bootstrap of the trials,
      ``n_boot`` refits seeded by ``random_state``
      (:func:`probability_bootstrap`); the point :math:`\hat p`, with a
      warning, at ``k = 0`` or ``k = N``.
    """
    from scipy.optimize import brentq
    from scipy.special import xlog1py, xlogy
    from scipy.stats import beta, norm

    from surpyval.utils.linalg import (
        bound_signs,
        param_name,
        wald_bound_on_support,
        wald_undefined,
        warn_wald_undefined,
    )
    from surpyval.utils.validation import alpha_ci_error

    method = check_probability_method(method)
    alpha, signs = bound_signs(alpha_ci, bound)
    if not 0 < alpha_ci < 1:
        raise alpha_ci_error(alpha_ci)
    if method in ("bootstrap", "bca"):
        return probability_bootstrap(
            events,
            trials,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            name,
        )
    k, n = float(events), float(trials)
    p_hat = k / n

    if method == "wald":
        var = p_hat * (1.0 - p_hat) / n
        reason = wald_undefined(p_hat, var, 0, 1)
        if reason is not None:
            # -> probability_bounds -> _probability_cb -> param_cb -> caller
            warn_wald_undefined(param_name(name), reason)
            return np.full(signs.shape, np.nan)
        return wald_bound_on_support(p_hat, var, 0, 1, alpha_ci, bound, name)

    if method == "exact":
        lower = 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))
        upper = 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))
    elif method == "jeffreys":
        a, b = k + 0.5, n - k + 0.5
        lower = 0.0 if k == 0 else float(beta.ppf(alpha, a, b))
        upper = 1.0 if k == n else float(beta.isf(alpha, a, b))
    else:
        # The signed root of the deviance, decreasing in p, set to the
        # normal quantile: a one-sided bound at alpha is the two-sided one
        # at 2 alpha, the package's likelihood-ratio convention.
        z = float(norm.ppf(1 - alpha))

        def loglik(q: float) -> float:
            return float(xlogy(k, q) + xlog1py(n - k, -q))

        def signed_root(q: float) -> float:
            dev = max(2.0 * (loglik(p_hat) - loglik(q)), 0.0)
            return float(np.sign(p_hat - q) * np.sqrt(dev))

        def solve(target: float) -> float:
            lo, hi = 1e-300, 1.0 - 1e-16
            if signed_root(lo) <= target:
                return 0.0
            if signed_root(hi) >= target:
                return 1.0
            return brentq(
                lambda q: signed_root(q) - target,
                lo,
                hi,
                xtol=1e-300,
                rtol=1e-13,
            )

        lower, upper = solve(z), solve(-z)
    out = np.where(signs < 0, lower, upper)
    return out
