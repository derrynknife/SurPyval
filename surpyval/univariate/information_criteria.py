"""Shared information-criterion methods (#298).

``Parametric`` and ``ParametricRegressionModel`` carried near-identical
``neg_ll``/``aic``/``bic``/``aic_c`` implementations. They differed only
in how the fitted data is stored (an xcnt dict versus a ``SurpyvalData``
object), which the ``_ic_sample_size_from_data`` hook absorbs. ``_ic_k``
is the parameter count of the ``aic``/``bic`` penalty and (through
``_ic_k_aic_c``) of the small-sample correction: ``self.k`` by default,
and the number of *estimated* parameters for univariate parametric models,
which exclude the ones fixed at fit time. Regression models set ``self.k``
to their number of estimated parameters directly.

:func:`ic_sample_size` is the one definition of the sample size ``n`` of
BIC's :math:`k \\ln n` penalty and of AIC_c's correction, shared by every
model in the library that reports either -- univariate parametric,
Royston-Parmar, regression (including frailty and time-varying-covariate
fits), recurrent-event and copula models -- so their criteria count the
same data the same way.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.rows_as_read import known_to_have_failed


def ic_sample_size(
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    n_rows: "float | None" = None,
    t: "npt.ArrayLike | None" = None,
    silent: "npt.ArrayLike | None" = None,
) -> float:
    r"""The sample size ``n`` of BIC and of AIC_c's correction term.

    It is the number of *observed failures*: every observation that is not
    right-censored -- exact, left-censored (failed before ``x``) and
    interval-censored (failed within ``[xl, xr]``) -- weighted by its count
    ``n``. A right-censored unit has not failed and adds nothing
    (Volinsky and Raftery, 2000), unless it is in the data only because it
    failed by a right truncation: it is then known to have failed, in the
    interval ``(x, tr]``. For recurrent-event data the same codes
    count the
    observed events, with a left- or interval-censored row adding the
    number of events it holds. For joint (copula) data, where ``c`` has one
    column per series, a row counts when at least one of its series is not
    right-censored.

    When there is no observed failure the number of rows is used instead
    (weighted by ``n``, or ``n_rows`` when given, for data whose rows are
    not the units observed, such as time-varying-covariate episodes), so
    the criteria stay finite: :math:`\ln 0` made BIC :math:`-\infty`, and
    so the "best" model of any comparison.

    Parameters
    ----------
    c : array_like
        Censoring codes (``0`` exact, ``1`` right, ``-1`` left, ``2``
        interval), one per row, or one column per series for joint data.
    n : array_like
        The count (weight) of each row.
    n_rows : float, optional
        The fallback when there is no observed failure. Defaults to the
        weighted number of rows, ``sum(n)``.
    t : array_like, optional
        The truncation window of each row, ``[tl, tr]`` on the last axis.
    silent : array_like of bool, optional
        The rows that say nothing about the life
        (:mod:`surpyval.utils.silent_rows`): a unit found failed by its own
        ``tr``, or in a range as wide as its window. Without them the fit is
        the same, and they are not counted.

    Returns
    -------
    float
        The sample size.

    Examples
    --------
    >>> from surpyval.univariate.information_criteria import ic_sample_size
    >>> ic_sample_size([0, 1, 2, -1], [3, 5, 2, 1])
    6.0
    >>> ic_sample_size([1, 1], [3, 5])
    8.0
    >>> ic_sample_size([1, 1], [3, 5], t=[[0, 9], [0, float("inf")]])
    3.0
    >>> ic_sample_size([0, 2], [3, 5], silent=[False, True])
    3.0
    """
    weights = np.asarray(n, dtype=float)
    if silent is not None and not np.all(silent):
        weights = np.where(silent, 0.0, weights)
    failed = known_to_have_failed(c, t)
    if failed.ndim > 1:
        # A joint row is a failure observation if any series failed in it.
        failed = failed.reshape(failed.shape[0], -1).any(axis=1)
    n_failures = float(weights[failed].sum())
    if n_failures > 0:
        return n_failures
    return float(weights.sum()) if n_rows is None else float(n_rows)


def corrected_aic(aic: float, k: float, n: float) -> float:
    r"""The small-sample corrected AIC, ``aic + (2 k^2 + 2 k) / (n - k - 1)``.

    The one definition of AIC_c that every model reporting it uses (#605),
    with ``k`` the parameters penalised and ``n`` the sample size of
    :func:`ic_sample_size`. The correction only exists for
    :math:`n > k + 1`; otherwise the criterion is undefined and ``nan``
    is returned (the formula gives ``inf`` at :math:`n = k + 1`, and a
    value *below* ``aic`` for smaller :math:`n`, which would win a
    comparison).

    Examples
    --------
    >>> from surpyval.univariate.information_criteria import corrected_aic
    >>> corrected_aic(100.0, 2, 20)
    100.70588235294117
    >>> corrected_aic(100.0, 2, 3)
    nan
    """
    if n - k - 1 <= 0:
        return float("nan")
    return float(aic + (2 * k**2 + 2 * k) / (n - k - 1))


class InformationCriteriaMixin:
    """Log-likelihood based model-selection criteria.

    Requires the host class to set ``self.k`` (penalised parameter
    count) and ``self._neg_ll`` when fitted, and to implement
    ``_ic_sample_size_from_data`` returning :func:`ic_sample_size` of the
    data it was fitted to. A host whose sample size is not a function of
    the data it carries (a model restored without its data, or fitted to
    rows that are not the units observed) sets ``_ic_n`` instead.
    """

    # Set by the host class when fitted; annotated (not assigned) so the
    # hasattr-based caching below still works.
    k: int
    _neg_ll: float
    _bic: float
    _aic: float
    _aic_c: float
    # The stored sample size of the criteria, which takes precedence over
    # the data when set: restored by ``from_dict`` so a model saved without
    # its data reports the same ``bic``/``aic_c`` as the fitted one.
    _ic_n: "float | None" = None
    # Why a model has no log-likelihood where "fitted with data" is not
    # the reason (a model rescaled with ``rescale_time`` without its
    # data): the refusal of ``neg_ll`` and the criteria says this.
    _no_likelihood_reason: "str | None" = None

    def _ic_sample_size_from_data(self) -> float:
        raise NotImplementedError

    def _ic_sample_size(self) -> float:
        """The sample size of ``bic`` and ``aic_c``; see
        :func:`ic_sample_size`."""
        if self._ic_n is not None:
            return float(self._ic_n)
        return self._ic_sample_size_from_data()

    def _ic_sample_size_or_none(self) -> "float | None":
        """The sample size for ``to_dict``, or ``None`` when the model has
        neither data nor a stored value (built from parameters)."""
        try:
            return self._ic_sample_size()
        except ValueError:
            return None

    @staticmethod
    def _restored_ic_n(model_dict: dict) -> "float | None":
        """The ``ic_n`` a ``to_dict`` dictionary stored, if any."""
        value: Any = model_dict.get("ic_n")
        return None if value is None else float(value)

    def _ic_k(self) -> float:
        # The parameter count used in the aic and bic penalties.
        return self.k

    def _ic_k_aic_c(self) -> float:
        # The parameter count used in the aic_c correction term; the same
        # as the aic penalty it corrects unless a host overrides it.
        return self._ic_k()

    def neg_ll(self) -> float:
        r"""

        The negative log-likelihood for the model, if it was fit with the
        ``fit()`` method. Not available if fit with the ``from_params()``
        method.

        Returns
        -------

        neg_ll : float
            The negative log-likelihood of the model

        Examples
        --------

        >>> from surpyval import Weibull
        >>> import numpy as np
        >>> np.random.seed(1)
        >>> x = Weibull.random(100, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.neg_ll()
        262.52685642390634
        """
        # A model restored from a dict keeps its fitted negative
        # log-likelihood even when the data were not saved with it.
        if getattr(self, "_neg_ll", None) is not None:
            return self._neg_ll
        if getattr(self, "data", None) is None:
            if self._no_likelihood_reason is not None:
                raise ValueError(
                    f"No log-likelihood: {self._no_likelihood_reason}."
                )
            raise ValueError("Must have been fit with data")

        return self._neg_ll

    @property
    def log_likelihood(self) -> float:
        """The maximised log-likelihood, ``-neg_ll()``: a number, not a
        method, on every model that has one (#572, #605). Raises a
        ``ValueError`` where :meth:`neg_ll` does (a model not fitted to
        data)."""
        return -float(self.neg_ll())

    @log_likelihood.setter
    def log_likelihood(self, value: float) -> None:
        # A fitter that records the log-likelihood records the negative
        # log-likelihood, which the criteria read; their caches go.
        self._neg_ll = -float(value)
        for name in ("_aic", "_aic_c", "_bic"):
            self.__dict__.pop(name, None)

    def _refuse_ic(self, name: str) -> None:
        """Refuse an information criterion of a fit with weights ``w``,
        whose (pseudo) likelihood is not that of the data. A model with
        other fits that have no criteria (Firth's Cox fit) extends it."""
        if getattr(self, "weighted", False):
            from surpyval.utils.weights import refuse_information_criterion

            raise refuse_information_criterion(name)

    def bic(self) -> float:
        r"""

        The Bayesian Information Criterion (BIC) for the model, if it
        was fit with the ``fit()`` method. Not available if fit with the
        ``from_params()`` method.

        Returns
        -------

        bic : float
            The BIC of the model

        Examples
        --------

        >>> from surpyval import Weibull
        >>> import numpy as np
        >>> np.random.seed(1)
        >>> x = Weibull.random(100, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.bic()
        np.float64(534.2640532197888)

        References
        ----------

        `Bayesian Information Criterion for Censored Survival Models
        <https://www.jstor.org/stable/2677130>`_.

        Notes
        -----
        The sample size :math:`d` in the penalty :math:`k \ln d` is the
        number of observed failures: every unit whose failure was observed,
        exactly or within a left- or interval-censored window, weighted by
        its count; right-censored units add nothing, but for one that is in
        the data only because it failed by its ``tr``, which is known to
        have failed. Should that be zero,
        the number of units is used instead, so the criterion is always
        finite. Every model in SurPyval that reports a BIC counts
        :math:`d` this way (see "Information criteria" in the Parametric
        Estimation guide).
        """
        self._refuse_ic("bic()")
        if hasattr(self, "_bic"):
            return self._bic
        n_penalty = self._ic_sample_size()
        self._bic = self._ic_k() * np.log(n_penalty) + 2 * self.neg_ll()
        return self._bic

    def aic(self) -> float:
        r"""
        The Aikake Information Criterion (AIC) for the model, if it was
        fit with the ``fit()`` method. Not available if fit with the
        ``from_params()`` method.

        Returns
        -------

        aic : float
            The AIC of the model

        Examples
        --------

        >>> from surpyval import Weibull
        >>> import numpy as np
        >>> np.random.seed(1)
        >>> x = Weibull.random(100, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.aic()
        529.0537128478127
        """
        self._refuse_ic("aic()")
        if hasattr(self, "_aic"):
            return self._aic
        self._aic = 2 * self._ic_k() + 2 * self.neg_ll()
        return self._aic

    def aic_c(self) -> float:
        r"""
        The Corrected Aikake Information Criterion (AIC) for the model,
        if it was fit with the ``fit()`` method. Not available if fit with
        the ``from_params()`` method.

        Returns
        -------

        aic_c : float
            The Corrected AIC of the model

        Examples
        --------

        >>> from surpyval import Weibull
        >>> import numpy as np
        >>> np.random.seed(1)
        >>> x = Weibull.random(100, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.aic_c()
        529.1774241880189

        Notes
        -----
        The correction :math:`(2k^2 + 2k)/(N - k - 1)` uses the same
        sample size :math:`N` as :meth:`bic`: the number of observed
        failures (exact, left- or interval-censored, weighted by their
        counts), or the number of units when there is none. Right-censored
        units do not add to it. The correction only exists for
        :math:`N > k + 1`; otherwise the corrected criterion is undefined
        and ``nan`` is returned (the formula gave ``inf`` at
        :math:`N = k + 1`, and a value *below* ``aic()`` for smaller
        :math:`N`, which would have won a comparison).
        """
        self._refuse_ic("aic_c()")
        if hasattr(self, "_aic_c"):
            return self._aic_c
        self._aic_c = corrected_aic(
            self.aic(), self._ic_k_aic_c(), self._ic_sample_size()
        )
        return self._aic_c


class TermsCriteriaMixin:
    """``aic``, ``bic`` and ``aic_c`` from ``neg_ll()`` and the host's
    ``_ic_terms()``: ``(K, n)``, the parameters estimated and the sample
    size of :func:`ic_sample_size`. A host that cannot give them (a model
    with no likelihood) raises in ``_ic_terms``, which each criterion
    calls first."""

    def _ic_terms(self) -> tuple[float, float]:
        raise NotImplementedError

    def neg_ll(self) -> float:
        raise NotImplementedError

    def aic(self) -> float:
        """
        Akaike's information criterion, ``2 K + 2 neg_ll()`` (``2 K - 2 ln
        L``), with ``K`` the parameters estimated (over every cause or
        event type, for a model of several). Lower is better.
        """
        k_total, _ = self._ic_terms()
        return float(2 * k_total + 2 * self.neg_ll())

    def bic(self) -> float:
        """
        The Bayesian information criterion, ``K ln n + 2 neg_ll()``, with
        the ``K`` of :meth:`aic` and ``n`` the sample size every SurPyval
        BIC uses (:func:`ic_sample_size`): the observed failures or events,
        weighted by their counts, exact, left- and interval-censored, the
        last two adding the events they hold; right-censored units and
        end-of-observation rows add nothing, and with none observed it is
        the number of rows. For a model of several causes it is counted on
        the whole data, the sum of the causes' own counts: not the sum of
        the causes' BICs, which would charge each cause's parameters
        ``ln`` of its own cause's failures, a smaller penalty (what
        ``ParametricCompetingRisks.bic`` returned before v0.21). Lower is
        better.
        """
        k_total, n_total = self._ic_terms()
        return float(k_total * np.log(n_total) + 2 * self.neg_ll())

    def aic_c(self) -> float:
        """
        The small-sample corrected AIC, ``aic() + (2K^2 + 2K) / (n - K -
        1)``, with the ``K`` and ``n`` of :meth:`bic`; ``nan`` where ``n <=
        K + 1`` (:func:`corrected_aic`), as on every other model (#605).
        """
        k_total, n_total = self._ic_terms()
        return corrected_aic(self.aic(), k_total, n_total)


class SummedCriteriaMixin(TermsCriteriaMixin):
    """The likelihood and the information criteria of a model of several
    parts fitted one at a time (a cause's or an event type's model each),
    whose likelihood is the product of the parts': the competing-risks
    and cause-specific recurrent models.

    The host gives its parts, ``_parts()``, and ``_ic_terms()``: ``(K,
    n)``, the parameters estimated over every part and the sample size of
    the whole data (each part counts its own failures or events, so it
    is the sum of theirs). A host whose likelihood is not the parts' (a
    joint fit) overrides :meth:`neg_ll` and :meth:`aic`.
    """

    def _parts(self) -> list:
        raise NotImplementedError

    def neg_ll(self) -> float:
        """
        The negative log-likelihood of the whole model: the sum of its
        parts' (one model per cause or event type, whose likelihoods are
        separate factors). Raises the ``ValueError`` of a part where it
        has no likelihood (a ``how="MSE"`` fit, or a model restored with
        ``from_dict`` / ``from_json``).
        """
        return float(sum(model.neg_ll() for model in self._parts()))

    @property
    def log_likelihood(self) -> float:
        """The maximised log-likelihood of the whole model, ``-neg_ll()``:
        the sum of its parts' (#605)."""
        return -self.neg_ll()
