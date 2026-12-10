import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

# The finite-difference Hessian and the bound-sign helper live in
# ``surpyval.utils.linalg`` -- shared with the parametric-regression
# bounds machinery, which used to carry verbatim copies of them (the
# drift-prone pattern that produced #288).
from surpyval.univariate.information_criteria import (
    TermsCriteriaMixin,
    ic_sample_size,
)
from surpyval.utils.linalg import scale_free_hessian, wald_bound_on_support
from surpyval.utils.model_data import event_data
from surpyval.utils.validation import (
    alpha_ci_error,
    canonical_bound_method,
    check_bound_method,
)
from surpyval.utils.warnings import ignoring_warnings, warn_no_covariance


def check_alpha_ci(alpha_ci: Any) -> None:
    """
    Refuse an ``alpha_ci`` outside (0, 1) in a recurrent bound method
    (``cif_cb``, ``iif_cb``, ``mtbf_cb``, ``mcf_cb``, ``param_cb`` and the
    plots that draw them), with the package's one message. Outside (0, 1)
    the bounds came back reversed (``alpha_ci=1.5``), equal (1) or NaN
    (below 0), silently (#647).
    """
    if not (
        isinstance(alpha_ci, (int, float, np.integer, np.floating))
        and not isinstance(alpha_ci, bool)
        and 0 < alpha_ci < 1
    ):
        raise alpha_ci_error(alpha_ci)


def bic_sample_size(data: Any) -> float:
    """
    The sample size ``n`` of every recurrent model's BIC: the number of
    observed events -- exactly observed (``c=0``), left-censored (``c=-1``,
    events before ``x``) and interval-censored (``c=2``, events within
    ``[xl, xr]``), each row weighted by the number of events ``n`` it
    holds -- or, with none, the (weighted) number of rows. End-of-
    observation (``c=1``) rows are not events. This is the rule of every
    SurPyval BIC (:func:`surpyval.univariate.information_criteria.
    ic_sample_size`); the recurrent models used to count exact events only,
    and returned NaN without one.
    """
    return ic_sample_size(data.c, data.n)


def require_data(model: Any, what: str) -> None:
    """
    Raise an informative ``ValueError`` when ``model`` carries no data.

    Only a model fitted from data keeps it: one built from parameters
    (``from_params``) never had any, and one
    restored with ``from_dict`` / ``from_json`` does not store it. Every
    method that reads the fitted data (residuals, trend tests, goodness of
    fit, plots against the data) calls this first, so none of them fails
    with a bare ``AttributeError``.
    """
    if event_data(model) is None:
        raise ValueError(
            "{} requires a model fitted from data; models built from "
            "parameters (from_params) or restored "
            "with from_dict / from_json carry no data.".format(what)
        )


class LikelihoodInferenceMixin(TermsCriteriaMixin):
    """
    Likelihood-based inference for fitted recurrent-event models.

    The fitting routine must set ``_neg_ll`` (the negative log-likelihood in
    natural parameter space), ``_mle`` (the fitted parameter vector in that
    same space) and ``_n_obs`` (BIC's sample size, from
    :func:`bic_sample_size`). Models built with
    ``from_params`` (or by a non-likelihood method such as MSE) carry
    no likelihood and these methods raise.

    This is shared by every fitted recurrent model that has a likelihood: the
    renewal / imperfect-repair models (``RenewalModel``), the parametric
    intensity models (``ParametricRecurrenceModel``) and the proportional-
    intensity regression models (``ProportionalIntensityModel``). Only the
    parameter labelling differs between them, so subclasses supply
    :meth:`_parameter_names`; everything numeric (log-likelihood, AIC, BIC,
    covariance, standard errors) is computed here from ``_neg_ll``/``_mle``/
    ``_n_obs`` alone.

    Standard errors come from inverting a numerical Hessian of the negative
    log-likelihood (the observed Fisher information), taken with steps
    sized by the likelihood itself
    (:func:`~surpyval.utils.linalg.scale_free_hessian`), so they do not
    depend on the unit of time. When a parameter sits on
    a boundary (e.g. a repair parameter driven to its limit) the asymptotic
    normal approximation does not hold and the corresponding standard error is
    returned as NaN with a warning.

    A ``nan`` entry of ``_mle`` is a parameter that was not estimated: an
    aliased coefficient of a proportional-intensity regression (#502). It
    enters the likelihood as 0, is not counted in AIC and BIC, and has no
    variance (``nan``); the information is that of the other parameters.
    """

    # Supplied by the fitting routine (see the class docstring); declared
    # here so the checker knows their types on the host class.
    _neg_ll: Callable
    _mle: np.ndarray
    _n_obs: float
    _fitter: Any
    #: The parameter covariance a model restored with ``from_dict`` was
    #: saved with (``None`` without one): what its ``covariance()``,
    #: ``standard_errors()`` and Wald bounds are computed from, in place
    #: of the likelihood a fitted model holds.
    _saved_covariance: "np.ndarray | None" = None

    def _check_inference(self) -> None:
        """Refuse a model with neither a likelihood nor a saved
        covariance: what the covariance, the standard errors, the
        coefficient table and the Wald bounds need."""
        if self._saved_covariance is None:
            self._check_fitted()

    def _covariance_entry(self) -> "list | None":
        """The covariance as ``to_dict`` saves it: the fit's (``nan``
        where it could not be found), a restored model's saved one, or
        ``None`` for a model with no likelihood."""
        if not hasattr(self, "_neg_ll") and self._saved_covariance is None:
            return None
        return np.asarray(self._covariance_matrix()[0], dtype=float).tolist()

    def _restore_covariance(
        self, model_dict: dict, estimates: np.ndarray
    ) -> None:
        """Read the covariance :meth:`_covariance_entry` saved, if any,
        with the ``estimates`` it belongs to (in the order of
        :attr:`parameter_names`)."""
        from surpyval.serialisation import dict_numbers

        if model_dict.get("covariance") is None:
            # (no likelihood, or a dictionary saved before it was kept)
            return
        saved = dict_numbers(model_dict, "covariance", matrix=True)
        size = np.asarray(estimates).size
        if saved.shape != (size, size):
            raise ValueError(
                "The serialised 'covariance' must have one row and column "
                "per parameter ({}); got a matrix of shape {}.".format(
                    size, saved.shape
                )
            )
        self._saved_covariance = saved
        self._mle = np.asarray(estimates, dtype=float)

    def _check_fitted(self) -> None:
        if not hasattr(self, "_neg_ll"):
            if getattr(self, "how", None) == "MSE":
                reason = (
                    "a how='MSE' fit minimises squared error on the MCF "
                    "and has no likelihood; refit with how='MLE'."
                )
            elif self._saved_covariance is not None:
                reason = (
                    "this model was restored with from_dict / from_json, "
                    "which keeps the parameter covariance (so covariance(), "
                    "standard_errors(), summary() and the Wald bounds are "
                    "available) but not the data, so there is no "
                    "likelihood; refit it to the data for the likelihood "
                    "and the information criteria."
                )
            elif getattr(self, "how", None) == "MLE":
                # A fit restored with from_dict / from_json still says how
                # it was fitted (#663).
                reason = (
                    "this model was restored with from_dict / from_json "
                    "from a dictionary that holds no parameter covariance "
                    "(one saved by an earlier version), and "
                    "restored models carry no data, so no likelihood; "
                    "refit it to the data for bounds and standard errors."
                )
            else:
                reason = (
                    "models built from parameters (from_params) or "
                    "restored with from_dict / "
                    "from_json carry no data, so no likelihood."
                )
            raise ValueError(
                "Likelihood inference is only available for models fitted "
                "from data by maximum likelihood: " + reason
            )

    def _check_has_data(self, what: str) -> None:
        require_data(self, what)

    def _estimated(self) -> np.ndarray:
        """Which entries of ``_mle`` were estimated: all but an aliased
        coefficient's ``nan`` (#502)."""
        return ~np.isnan(np.asarray(self._mle, dtype=float))

    def _mle_values(self) -> np.ndarray:
        """``_mle`` with a parameter that was not estimated as 0, the value
        the likelihood takes it at."""
        mle = np.asarray(self._mle, dtype=float)
        return np.where(self._estimated(), mle, 0.0)

    def _parameter_names(self) -> list:
        """
        Names of the entries of ``_mle``, in order. Subclasses override this to
        label their parameters (e.g. the renewal models prepend the restoration
        parameter, the regression models append the covariate coefficients).
        """
        raise NotImplementedError

    @property
    def parameter_names(self) -> list:
        """
        The names of the model's parameters, in the order used by
        :meth:`covariance`, :meth:`standard_errors` and :meth:`param_cb`.
        A model built from parameters has them too.
        """
        return list(self._parameter_names())

    @property
    def log_likelihood(self) -> float:
        """
        The maximised log-likelihood of the fit. Raises ``ValueError`` for a
        model with no likelihood (built from parameters, or fitted by MSE).
        """
        self._check_fitted()
        return -float(self._neg_ll(self._mle_values()))

    def neg_ll(self) -> float:
        """
        The negative of the maximised log-likelihood, ``-log_likelihood``,
        as on every other fitted model (#572).
        """
        return -self.log_likelihood

    def _ic_k(self) -> float:
        """The parameter count of ``aic``, ``bic`` and ``aic_c``: the
        estimated parameters."""
        return int(self._estimated().sum())

    def _ic_terms(self) -> tuple[float, float]:
        """``(k, n)`` of ``aic``, ``bic`` and ``aic_c``: the estimated
        parameters and BIC's sample size (:func:`bic_sample_size`).
        Raises ``ValueError`` for a model with no likelihood (built from
        parameters, or fitted by MSE)."""
        self._check_fitted()
        return self._ic_k(), self._n_obs

    def covariance(self) -> np.ndarray:
        """
        Approximate parameter covariance matrix, ordered to match
        :attr:`parameter_names`. Computed as the inverse of the numerical
        Hessian of the negative log-likelihood at the MLE. A parameter
        that was not estimated (an aliased coefficient, #502) has a ``nan``
        row and column.
        """
        out, found = self._covariance_matrix()
        if not found:
            warn_no_covariance()
        return out

    def _covariance_matrix(self) -> tuple[np.ndarray, bool]:
        """:meth:`covariance` and whether the information could be
        evaluated and inverted (``nan`` where not), without the warning:
        for a caller that reports a missing covariance in its own way (a
        table's ``nan``, a saved model's ``null``)."""
        self._check_inference()
        if not hasattr(self, "_neg_ll"):
            saved = np.array(self._saved_covariance, dtype=float)
            kept = np.ix_(self._estimated(), self._estimated())
            return saved, bool(np.all(np.isfinite(saved[kept])))
        full = self._mle_values()
        n = full.size
        free = self._estimated()
        if free.all():
            H = scale_free_hessian(self._neg_ll, full)
        else:

            def neg_ll_free(values: np.ndarray) -> float:
                params = full.copy()
                params[free] = values
                return self._neg_ll(params)

            H = scale_free_hessian(neg_ll_free, full[free])
        out = np.full((n, n), np.nan)
        if not np.all(np.isfinite(H)):
            return out, False
        try:
            out[np.ix_(free, free)] = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return out, False
        return out, True

    def standard_errors(self) -> np.ndarray:
        """
        Standard errors of the fitted parameters (the square roots of the
        diagonal of :meth:`covariance`), ordered to match
        :attr:`parameter_names`. Entries are NaN where the variance is
        non-positive, which typically indicates a boundary optimum, and for
        a parameter that was not estimated (an aliased coefficient).
        """
        var = np.diag(self.covariance())
        with np.errstate(invalid="ignore"):
            se = np.sqrt(var)
        if np.any(~(var > 0) & self._estimated()):
            warnings.warn(
                "Some parameter variances are non-positive (the optimum may "
                "be at a boundary); their standard errors are NaN."
            )
        return se

    def _parameter_bounds(self) -> list:
        """
        Natural-space ``(lower, upper)`` bounds for each entry of ``_mle``,
        ordered to match :attr:`parameter_names`. Subclasses override this so
        :meth:`param_cb` can pick a transform that keeps the confidence bounds
        inside the parameter's support; the default is unbounded.
        """
        return [(None, None)] * self._mle.size

    def _param_cb_methods(self) -> tuple[str, ...]:
        """The kinds of bound :meth:`param_cb` offers, the default
        first; a model with another (an HPP's exact interval) adds it,
        with :meth:`_exact_param_cb`."""
        return ("wald",)

    def _exact_param_cb(
        self, name: str, alpha_ci: float, bound: str
    ) -> np.ndarray:
        raise NotImplementedError  # (only where _param_cb_methods has it)

    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
    ) -> np.ndarray:
        """
        Confidence bound(s) on a fitted parameter, mirroring the univariate
        ``Parametric.param_cb`` API.

        Wald bounds from the observed information, computed on a transformed
        scale chosen from the parameter's bounds so the result respects its
        support: log scale for one-sided-bounded parameters (e.g. a positive
        rate), logit scale for interval-bounded parameters (e.g. a repair
        efficiency in ``(0, 1)``), and the natural scale for unbounded ones.

        Parameters
        ----------

        name : str
            The parameter to bound; one of :attr:`parameter_names`.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : ('wald',), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            delta-method (normal-approximation) interval described above.
            ``'exact'``, for an ``HPP``'s rate only, is its exact interval
            (Garwood's for a time-terminated test, chi-square on ``2N``
            for a failure-terminated one; see ``iif_cb``). ``'lr'`` (a
            likelihood-ratio search is not built for it) and
            ``'bootstrap'`` (a bootstrap is not built for it) are refused,
            with a ``ValueError`` that says what to use instead.

        Returns
        -------

        numpy array
            The confidence bound(s) on the parameter.
        """
        offered = self._param_cb_methods()
        if canonical_bound_method(method, offered) == "exact":
            method = check_bound_method(self, "param_cb", method, offered)
            if name not in self.parameter_names:
                raise ValueError(
                    "Unknown parameter {!r}; expected one of {}".format(
                        name, self.parameter_names
                    )
                )
            return self._exact_param_cb(name, alpha_ci, bound)
        self._check_inference()
        check_bound_method(self, "param_cb", method, offered)
        check_alpha_ci(alpha_ci)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        idx = names.index(name)
        p_hat = float(self._mle[idx])
        var = float(self.covariance()[idx, idx])
        lower, upper = self._parameter_bounds()[idx]
        return wald_bound_on_support(
            p_hat, var, lower, upper, alpha_ci, bound, name=name
        )

    def summary(self, alpha_ci: float = 0.05) -> Any:
        """
        The fitted parameters with their standard errors and Wald
        intervals, one row per entry of :attr:`parameter_names`, as the
        renewal models' ``summary`` (#666).

        The intervals are those of :meth:`param_cb`: on the log scale for
        a positive parameter, on its own scale for an unbounded one (a
        regression coefficient). A parameter whose variance is not
        positive (an estimate on a boundary), or that was not estimated
        (an aliased coefficient), has ``nan`` for its standard error and
        interval.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Columns ``estimate``, ``se``, ``lower <level>`` and
            ``upper <level>``.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [1, 3, 5, 7, 2, 4, 9, 10, 1.5, 6]
        >>> i = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3]
        >>> c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1]
        >>> model = CrowAMSAA.fit(x, i, c)
        >>> model.summary().round(3)  # doctest: +NORMALIZE_WHITESPACE
               estimate     se  lower 95%  upper 95%
        alpha     3.272  1.632      1.231      8.695
        beta      0.995  0.367      0.483      2.052
        """
        import pandas as pd

        check_alpha_ci(alpha_ci)
        self._check_inference()
        with ignoring_warnings():
            # A boundary is reported in the table (nan), not warned.
            cov = self.covariance()
        level = f"{100 * (1 - alpha_ci):g}%"
        rows = []
        for k, (value, (lo, hi)) in enumerate(
            zip(np.asarray(self._mle, dtype=float), self._parameter_bounds())
        ):
            var = float(cov[k, k])
            if not (np.isfinite(value) and var > 0):
                rows.append([value, np.nan, np.nan, np.nan])
                continue
            with ignoring_warnings():
                cb = wald_bound_on_support(
                    float(value), var, lo, hi, alpha_ci, "two-sided"
                )
            rows.append([value, np.sqrt(var), cb[0], cb[1]])
        return pd.DataFrame(
            rows,
            index=self.parameter_names,
            columns=["estimate", "se", f"lower {level}", f"upper {level}"],
            dtype=float,
        )
