from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
from autograd import hessian, jacobian
from autograd.tracer import isbox
from numpy.typing import ArrayLike
from scipy.optimize import minimize, root

import surpyval.utils.boxed_numpy as anp
from surpyval.recurrent.inference import bic_sample_size
from surpyval.recurrent.parametric._bayes_fit import BayesFitMixin
from surpyval.recurrent.parametric.counting_process import (
    Boxable,
    CountingProcess,
    exact_bounds_of,
)
from surpyval.recurrent.parametric.nhpp_fitter import (
    log_one_minus_exp,
    nhpp_log_likelihood,
    poisson_count_sums,
)
from surpyval.recurrent.parametric.parametric_recurrence import (
    ParametricRecurrenceModel,
)
from surpyval.univariate.parametric.fitters import is_local_minimum
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.event_history_data import (
    EventHistoryData,
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.maximum_proof import concave_state
from surpyval.utils.no_maximum import reached, warn_unverified
from surpyval.utils.pickling import Rebuilt
from surpyval.utils.recurrent_data import accepts_recurrent_surpyval_data
from surpyval.utils.recurrent_utils import handle_xicn, validate_nhpp_data
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option


def _in_rate_space(neg_ll: Callable, params: ArrayLike) -> Any:
    """``neg_ll``, which takes ``log(rate)``, at the rate ``params``."""
    return neg_ll(np.log(np.asarray(params)))


@singleton_fitter
class HPP(BayesFitMixin, CountingProcess):
    """
    The homogeneous Poisson process: events at the constant rate
    ``lambda``, so :math:`\\Lambda(t) = \\lambda t`. Its maximum-likelihood
    rate is the number of events divided by the total time under
    observation. ``HPP`` is an instance of this class; ``fit`` and
    ``from_params`` return a ``ParametricRecurrenceModel``.

    Examples
    --------

    >>> from surpyval import Exponential
    >>> from surpyval.recurrent import HPP
    >>> import numpy as np
    >>> np.random.seed(1)
    >>> x = Exponential.random(10, 1e-3).cumsum()
    >>> model = HPP.fit(x)
    >>> print(model)
    Parametric Recurrence SurPyval Model
    ==================================
    Process             : Homogeneous Poisson Process
    Fitted by           : MLE
    Parameters          :
        lambda: 0.0023047023327236213
    >>> model.cif([1, 2, 3, 4, 5, 6])
    array([0.0023047 , 0.0046094 , 0.00691411, 0.00921881, 0.01152351,
           0.01382821])
    >>>
    >>> model.iif([1, 2, 3, 4, 5, 6])
    array([0.0023047, 0.0023047, 0.0023047, 0.0023047, 0.0023047, 0.0023047])
    >>>
    >>> model.inv_cif([1, 2, 3, 4, 5, 6])
    array([ 433.89551258,  867.79102516, 1301.68653774, 1735.58205032,
           2169.4775629 , 2603.37307548])
    """

    _exact_bounds_of = "HPP"

    #: The ``repr`` (#614)
    fitter_kind = "homogeneous Poisson process fitter"

    def __init__(self) -> None:
        self.parameter_names = ["lambda"]
        self.has_scale = True
        self.bounds = ((0, None),)
        # A constant rate is defined at any time, so an item observed from
        # a negative ``tl`` may have events at negative times (the support
        # check in the fit only restricts the power-law models).
        self.support = (-np.inf, np.inf)
        self.name = "Homogeneous Poisson Process"

    # The base contract is variadic (*params); HPP's one parameter
    # is named for clarity, which the checker flags as a narrower
    # override. The runtime call sites all pass positionally.
    def iif(  # type: ignore[override]
        self, x: Boxable, rate: Boxable
    ) -> Boxable:
        """
        Instantaneous intensity function (IIF) or the failure rate of the
        HPP model.

        Parameters
        ----------
        x : array_like
            The values at which IIF is evaluated.
        rate : float
            The rate parameter of the HPP model.

        Returns
        -------
        ndarray
            The IIF values at specified x.
        """
        # NaN at a missing time, like every other intensity (it was the
        # rate there, #382).
        return np.where(np.isnan(x), np.nan, 1.0) * rate

    # The base contract is variadic (*params); HPP's one parameter
    # is named for clarity, which the checker flags as a narrower
    # override. The runtime call sites all pass positionally.
    def log_iif(  # type: ignore[override]
        self, x: Boxable, rate: Boxable
    ) -> Boxable:
        """
        Natural logarithm of the instantaneous intensity function (IIF) of
        the HPP model.

        Parameters
        ----------
        x : array_like
            The values at which log(IIF) is evaluated.
        rate : float
            The rate parameter of the HPP model.

        Returns
        -------
        ndarray
            The log(IIF) values at specified x.
        """
        return np.log(rate) * np.where(np.isnan(x), np.nan, 1.0)

    # The base contract is variadic (*params); HPP's one parameter
    # is named for clarity, which the checker flags as a narrower
    # override. The runtime call sites all pass positionally.
    def cif(  # type: ignore[override]
        self, x: Boxable, rate: Boxable
    ) -> Boxable:
        """
        Cumulative intensity function (CIF) of the HPP model.

        Parameters
        ----------
        x : array_like
            The values at which CIF is evaluated.
        rate : float
            The rate parameter of the HPP model.

        Returns
        -------
        ndarray
            The CIF values at specified x.
        """
        return rate * (x if isbox(x) else np.array(x))

    def inv_cif(self, cif: Boxable, rate: Boxable) -> Boxable:
        """
        Inverse of the cumulative intensity function (CIF) of the HPP model.

        Parameters
        ----------
        cif : array_like
            The CIF values to be inverted.
        rate : float
            The rate parameter of the HPP model.

        Returns
        -------
        ndarray
            The inverted CIF values.
        """
        return np.array(cif) / rate

    def create_negll_func(self, data: EventHistoryData) -> Callable:
        # The pieces of the NHPP likelihood (#350): per censoring type, the
        # times and previous times, and the right-truncation window close.
        s = data.split_for_nhpp_likelihood()
        if exact_bounds_of(self) is None:
            # A subclass of the user's whose intensity is not the rate
            # (#2360): the likelihood is that of its own functions
            return lambda log_rate: -nhpp_log_likelihood(
                lambda x: self.cif(x, anp.exp(log_rate[0])),
                lambda x: self.log_iif(x, anp.exp(log_rate[0])),
                s,
            )

        # The HPP's cumulative intensity is rate * x, so every term of the
        # likelihood is the rate (or its log) times a sum the data fix: the
        # sums are taken once here, and evaluating the likelihood costs a
        # handful of scalar operations however large the data. The terms
        # of an absent censoring type are sums over empty arrays, 0.
        len_observed = len(s["x_o"])
        observed_time = (s["x_o_prev"] - s["x_o"]).sum()
        right_censored_time = (s["x_right_prev"] - s["x_right"]).sum()
        # Right truncation (#924): the windows over which each truncated
        # item is known to have failed (it is in the data because of it).
        selection_time = s["sel_to"] - s["sel_from"]
        gap_time = s["gap_to"] - s["gap_from"]

        # A left-censored count covers the item's window from its entry
        # (its first row, so the previous time is the entry: ``tl``, or
        # the origin 0), not from time 0 whatever ``tl`` says.
        x_left = s["x_left"] - s["x_left_prev"]
        n_left = s["n_left"]
        n_left_sum, n_log_x_left_sum, n_l_factorial_sum = poisson_count_sums(
            n_left, x_left
        )
        x_left_sum = x_left.sum()

        delta_xi = s["x_i_r"] - s["x_i_l"]
        x_interval_sum = delta_xi.sum()
        n_interval_sum, n_log_x_interval_sum, n_i_factorial_sum = (
            poisson_count_sums(s["n_i"], delta_xi)
        )

        def negll_func(log_rate: np.ndarray) -> float:
            rate = anp.exp(log_rate)
            ll = len_observed * log_rate + rate * observed_time
            ll += rate * right_censored_time
            ll -= anp.sum(log_one_minus_exp(rate * selection_time))
            ll += anp.sum(log_one_minus_exp(rate * gap_time))
            ll += (
                log_rate * n_left_sum
                + n_log_x_left_sum
                - rate * x_left_sum
                - n_l_factorial_sum
            )
            ll += (
                log_rate * n_interval_sum
                + n_log_x_interval_sum
                - rate * x_interval_sum
                - n_i_factorial_sum
            )

            return -ll[0]

        return negll_func

    @staticmethod
    def _searched(neg_ll: Callable, start: ArrayLike) -> np.ndarray:
        """The log of the rate at which ``neg_ll`` is least, searched for
        from ``start`` without its slope."""

        def fun(log_rate: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                value = float(neg_ll(log_rate))
            return value if np.isfinite(value) else 1e300

        return minimize(fun, start, method="Nelder-Mead").x

    @staticmethod
    def _log_rate_start(data: EventHistoryData) -> float:
        """The log of the events counted over the time watched, where
        the search for the rate starts: the maximum itself for data with
        no truncation, and in any case a rate in the data's unit of time.

        The search started at a rate of 1 in whatever unit the times
        were in. Its steps on the log of the rate are about -1 each from
        far above the maximum and overflow from far below it, so for
        times in millionths or millions of the unit (a rate of 7e4 or
        7e-8) the search stopped at its start, unverified, with a rate
        of 1."""
        s = data.split_for_nhpp_likelihood()
        events = len(s["x_o"]) + np.sum(s["n_left"]) + np.sum(s["n_i"])
        watched = (
            np.sum(s["x_o"] - s["x_o_prev"])
            + np.sum(s["x_right"] - s["x_right_prev"])
            + np.sum(s["x_left"] - s["x_left_prev"])
            + np.sum(s["x_i_r"] - s["x_i_l"])
        )
        with np.errstate(all="ignore"):
            start = float(np.log(events / watched))
        return start if np.isfinite(start) else 0.0

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: EventHistoryData,
        how: str = "MLE",
        init: ArrayLike | None = None,
    ) -> Any:
        """
        Fits the HPP model to recurrent data and returns the fitted model.

        Parameters
        ----------
        data : EventHistoryData
            The recurrent event data, as ``handle_xicn`` builds it.
            :meth:`fit` builds one from its arrays and calls this.
        how : str, optional
            Only ``"MLE"``; accepted so the HPP can stand wherever an NHPP
            baseline is fitted (for example ``CauseSpecificNHPP``).
        init : array_like, optional
            Initial parameter values for the optimization.

        Returns
        -------
        ParametricRecurrenceModel
            An object containing the fitted model and related information.
        """
        out = ParametricRecurrenceModel()
        out.dist = self
        out.data = data

        out.bounds = ((0, None),)
        out.support = (-np.inf, np.inf)
        out.name = "Homogeneous Poisson Process"
        check_option(
            "how",
            how,
            ("MLE",),
            "The HPP is fitted by maximum likelihood only.",
        )
        out.how = "MLE"
        validate_nhpp_data(data, self)

        neg_ll = self.create_negll_func(data)
        jac = jacobian(neg_ll)
        hess = hessian(neg_ll)

        if init is None:
            init = [self._log_rate_start(data)]
        else:
            init = np.atleast_1d(np.asarray(init, dtype=float))
            # The search runs on log(rate), so a start of 0 (or below) was
            # -inf / nan and came back as a rate of 0 with warnings.
            if init.shape != (1,) or not (
                np.isfinite(init[0]) and init[0] > 0
            ):
                raise ValueError(
                    "init must be one positive, finite rate, [rate]; got "
                    "{!r}".format(init.tolist())
                )
            init = np.log(init)

        if exact_bounds_of(self) is None:
            # (the slope can be 0 far from the best rate, so its likelihood
            # is searched first)
            init = self._searched(neg_ll, init)
        res = root(jac, init, jac=hess)
        out.res = res
        out.params = np.exp(res.x)
        # The root of the score is accepted as the maximum only where it
        # is one (a zero gradient and a positive curvature, per event).
        n_obs = bic_sample_size(data)
        verified = bool(
            np.all(np.isfinite(res.x))
            and is_local_minimum(
                neg_ll, jac, hess, res.x, obj_scale=max(float(n_obs), 1.0)
            )
        )
        if exact_bounds_of(self) is None:
            # (nor a flat stretch that a rate on its way to 0, or without
            # bound, has come to)
            verified = verified and all(
                neg_ll(res.x + step) > neg_ll(res.x) for step in (-30.0, 30.0)
            )
        out.maximum = reached(verified)
        split = data.split_for_nhpp_likelihood()
        if (
            verified
            and exact_bounds_of(self) is not None
            and not (split["sel_to"].size or split["gap_to"].size)
        ):
            # The events times the log of the rate, less the rate times the
            # time watched: concave in the log of the rate
            out.maximum, out.maximum_gap = concave_state(
                lambda log_rate: -jac(log_rate), res.x, hess(res.x)
            )
        if not verified:
            warn_unverified("The HPP fit")

        # ``neg_ll`` is parameterised by ``log_rate`` for a stable optimiser;
        # expose it in natural (rate) space so the shared likelihood-inference
        # machinery sees ``_neg_ll(_mle)`` with ``_mle`` the fitted rate.
        # (Kept as what it is built from, so the model pickles, #573.)
        out._neg_ll = functools.partial(
            _in_rate_space,
            Rebuilt(self.create_negll_func, (data,), built=neg_ll),
        )
        out._mle = np.asarray(out.params, dtype=float)
        out._n_obs = n_obs

        return out

    @ambiguous_item_ids("fit(x, c, n, t)")
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        self,
        x: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        t: ArrayLike | None = None,
        tl: ArrayLike | None = None,
        tr: ArrayLike | None = None,
        init: ArrayLike | None = None,
        windows: dict | None = None,
    ) -> Any:
        """
        Fits the HPP model to the provided data and returns the fitted model.

        Parameters
        ----------
        x : array_like
            The event times, pooled over items (each row belongs to the item
            named in ``i``), measured from the start of each item's life.
            Or a ``SurpyvalData`` with each row's unit ``i``, which
            holds the data: ``fit(data)``, with the other data
            arguments left out. Its rows are read as each unit's
            history (gaps as ``windows``, covariates that change
            within a unit by ``fit_tvc`` where the model has one),
            and the model's ``notes`` say what was made of the
            terminal flags ``a``.
        i : array_like, optional
            Identity of the item each row belongs to. Defaults to all rows
            belonging to one item.
        c : array_like, optional
            Censoring indicators: 0 an observed event, 1 the right-censored
            end of an item's observation (the time it was last seen), -1
            left-censored and 2 interval-censored counts (with ``n``).
            Defaults to all observed.
        n : array_like, optional
            Number of events in each row: a count on a left- or
            interval-censored row (``c=-1`` or ``c=2``). An exact event
            (``c=0``) and an end-of-observation row (``c=1``) stand for one,
            so ``n > 1`` there is refused: repeat the row for simultaneous
            events. Defaults to 1.
        t : array_like, optional
            (N, 2) array of [left, right] truncation bounds per observation.
        tl : array_like or scalar, optional
            Left truncation (delayed entry) time of each item: a scalar for
            every item, one value per row (the same on every row of an
            item), or one value per item, in the sorted order of the item
            ids (``np.unique(i)``; read per row when there are as many rows
            as items).
        tr : array_like or scalar, optional
            Right truncation time of each item, given like ``tl``: the item
            is in the data because it had failed by then, and its likelihood
            is divided by the chance of that. It is not the end of the
            item's observation, which is a ``c=1`` row.
        init : array_like, optional
            Initial parameter estimates for the optimization.
        windows : dict, optional
            Gapped (multi-window) observation: a mapping ``{item: [(start,
            end), ...]}`` giving each item's disjoint observation windows.
            When given, every row in ``x`` must be an observed event (``c=0``);
            the windows supply the end-of-window censoring rows. Mutually
            exclusive with ``t``/``tl``/``tr``.

        Returns
        -------
        ParametricRecurrenceModel
            The fitted model.

        Examples
        --------
        Two systems, each observed to t = 60 (the ``c=1`` rows), with nine
        failures between them: the rate is 9 / 120.

        >>> from surpyval.recurrent import HPP
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> model = HPP.fit(x, i=i, c=c)
        >>> model.params
        array([0.075])
        """
        data = handle_xicn(
            x,
            i,
            c,
            n,
            t=t,
            tl=tl,
            tr=tr,
            as_recurrent_data=True,
            windows=windows,
        )
        return self._fit_from_recurrent_data(data, init=init)

    @takes_unit
    def from_params(self, params: ArrayLike) -> ParametricRecurrenceModel:
        """
        Create an HPP model from a known rate, without fitting.

        Parameters
        ----------
        params : array_like
            ``[rate]``, the constant event rate.

        Returns
        -------
        ParametricRecurrenceModel
            A model with the given rate, for prediction and simulation.

        Examples
        --------
        >>> from surpyval.recurrent import HPP
        >>> model = HPP.from_params([0.1])
        >>> model.cif([10, 20])
        array([1., 2.])
        """
        params = np.atleast_1d(np.asarray(params, dtype=float))
        if params.shape != (1,) or not params[0] > 0:
            raise ValueError("an HPP takes one positive rate, [rate]")
        model = ParametricRecurrenceModel()
        model.params = params
        model.dist = self
        model.bounds = ((0, None),)
        model.support = (-np.inf, np.inf)
        model.name = "Homogeneous Poisson Process"
        model.how = "from_params"
        return model
