from __future__ import annotations

from collections.abc import Callable
from typing import Any

from numpy.typing import ArrayLike
from scipy.optimize import OptimizeResult, minimize
from scipy.special import gammaln

import surpyval.utils.boxed_numpy as np
from surpyval.recurrent._bounded import unconstraining_maps
from surpyval.recurrent._convergence import better_result
from surpyval.recurrent.inference import bic_sample_size
from surpyval.recurrent.parametric._bayes_fit import BayesFitMixin
from surpyval.recurrent.parametric._best_shape import closest_shape
from surpyval.recurrent.parametric._growth_proof import (
    another_best,
    prove_shape,
)
from surpyval.recurrent.parametric._no_best_fit import (
    LIMIT_MARGIN,
    least_squares_edge,
    least_squares_message,
    likelihood_message,
    limits_of_counts,
    run_offs_are_kept,
    run_offs_kept,
)
from surpyval.recurrent.parametric._ours_behind import (
    level_with_ours,
    warn_as_ours_would,
)
from surpyval.recurrent.parametric.counting_process import (
    _LAW,
    IntensityModel,
    _FromTheLaw,
)
from surpyval.recurrent.parametric.parametric_recurrence import (
    ParametricRecurrenceModel,
)
from surpyval.univariate.parametric.fitters import verify_or_polish
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.event_history_data import (
    EventHistoryData,
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.intensity_proof import (
    beyond_a_float,
    held_by_the_model,
    prove_intensity,
)
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    estimates_only_active,
    reached,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.own_law import formula
from surpyval.utils.pickling import Rebuilt
from surpyval.utils.recurrent_data import accepts_recurrent_surpyval_data
from surpyval.utils.recurrent_utils import handle_xicn, validate_nhpp_data
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option

#: How much closer a curve must be, in squared error as a share of the
#: MCF's own sum of squares, for a least squares fit to move to it.
CLOSER = 1e-9

#: How many times a fit is searched for again from a better curve that its
#: proof came upon.
_ROUNDS = 3

#: The cumulative intensity past which a difference of two that are the same
#: number can hide 1e-9 of an expected event or more.
_LOST = 1e-9 / float(np.finfo(float).eps)


def nhpp_log_likelihood(
    cif: Callable,
    log_iif: Callable,
    s: dict,
    eta: dict | None = None,
) -> float:
    """The log-likelihood of an NHPP, for the plain and the
    proportional-intensity fitters (#350).

    ``s`` is the data split by ``EventHistoryData.
    split_for_nhpp_likelihood``, and ``cif`` and ``log_iif`` the baseline's
    cumulative and log instantaneous intensity at the current parameters,
    as functions of time. ``eta`` holds the linear predictor of each piece
    (``"o"``, ``"right"``, ``"left"``, ``"i"`` and ``"close"``) of a
    proportional-intensity model, whose intensity is the baseline's times
    ``exp(eta)``; ``None`` is the plain NHPP, whose observed term keeps its
    own order of operations, so its likelihood is unchanged to the last bit.

    The pieces of a censoring type that is absent are empty arrays, so
    their terms vanish from the sums with no branching, and no log of 0 is
    taken.
    """

    def scaled(delta: np.ndarray, key: str) -> np.ndarray:
        return delta if eta is None else np.exp(eta[key]) * delta

    def counted(
        n: np.ndarray, upto: np.ndarray, since: np.ndarray, key: str
    ) -> float:
        # A Poisson count n over the window, with mean delta (times
        # exp(eta)). A count of 0 has no log: the mean over its window can
        # be too small for a float, and 0 log(0) is no number. But where
        # that is the rounding of two large numbers, the mean is lost, and
        # with it the likelihood: that stays no number.
        delta = upto - since
        lost = (delta == 0) & (upto > _LOST)
        log_delta = np.log(np.where((n > 0) | lost, delta, 1.0))
        if eta is None:
            terms = n * log_delta - delta - gammaln(n + 1)
        else:
            terms = (
                n * eta[key]
                + n * log_delta
                - np.exp(eta[key]) * delta
                - gammaln(n + 1)
            )
        return terms.sum()

    # ll of directly observed
    x_o, x_o_prev = s["x_o"], s["x_o_prev"]
    if eta is None:
        ll = np.sum(log_iif(x_o) + cif(x_o_prev) - cif(x_o))
    else:
        delta_o = cif(x_o_prev) - cif(x_o)
        ll = (log_iif(x_o) + eta["o"] + (np.exp(eta["o"]) * delta_o)).sum()

    # ll of right censored
    ll += np.sum(scaled(cif(s["x_right_prev"]) - cif(s["x_right"]), "right"))

    # ll of left censored: the count over (entry, x]
    ll += counted(s["n_left"], cif(s["x_left"]), cif(s["x_left_prev"]), "left")

    # ll of interval censored
    ll += counted(s["n_i"], cif(s["x_i_r"]), cif(s["x_i_l"]), "i")

    # Right truncation (#924): each truncated item is in the data because
    # it failed in (entry, tr], so its likelihood is divided by the chance
    # of that; one seen to T < tr with no failure failed in (T, tr].
    ll -= np.sum(
        log_one_minus_exp(scaled(cif(s["sel_to"]) - cif(s["sel_from"]), "sel"))
    )
    ll += np.sum(
        log_one_minus_exp(scaled(cif(s["gap_to"]) - cif(s["gap_from"]), "gap"))
    )
    return ll


def log_one_minus_exp(delta: np.ndarray) -> np.ndarray:
    """``log(1 - exp(-delta))``, the log chance of at least one event of a
    Poisson count with mean ``delta``, without the loss of precision of
    the direct form for small ``delta``."""
    return np.log(-np.expm1(-delta))


def poisson_count_sums(
    n: np.ndarray, delta: np.ndarray
) -> tuple[float, float, float]:
    """The sums a constant-rate (HPP) likelihood needs from Poisson counts
    ``n`` over windows of length ``delta``: ``sum(n)``, ``sum(n log
    delta)`` and ``sum(log n!)``. With the intensity ``rate * phi`` the
    counts' log-likelihood is ``sum(n log phi) + log(rate) sum(n) + sum(n
    log delta) - rate sum(phi delta) - sum(log n!)``; the three sums are
    fixed by the data, so the plain and the proportional-intensity HPP take
    them once, before the search.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent.parametric.nhpp_fitter import (
    ...     poisson_count_sums,
    ... )
    >>> total, n_log_delta, log_factorials = poisson_count_sums(
    ...     np.array([2.0, 0.0, 3.0]), np.array([1.0, 2.0, 1.0])
    ... )
    >>> float(total), float(n_log_delta), round(float(log_factorials), 4)
    (5.0, 0.0, 2.4849)
    """
    return n.sum(), (n * np.log(delta)).sum(), gammaln(n + 1).sum()


def _check_least_squares_data(data: EventHistoryData) -> None:
    """Refuse what a least-squares fit to the MCF cannot use: right
    truncation, a selection the MCF has no term for, and left-censored
    counts, which it can only put at the end of their window. Both were
    read as if they were not there."""
    if np.isfinite(np.asarray(data.tr, dtype=float)).any():
        raise ValueError(
            "how='MSE' does not take right truncation (tr, or the right "
            "column of t): it fits the non-parametric MCF, which cannot "
            "account for items being in the data because they failed by "
            "tr. Use how='MLE', which does."
        )
    if np.any(np.asarray(data.c) == -1):
        raise ValueError(
            "how='MSE' does not take left-censored counts (c = -1): it fits "
            "the non-parametric MCF, which would place them at the end of "
            "their window. Use how='MLE', which counts them over it."
        )


class NHPPFitter(BayesFitMixin, IntensityModel):

    #: The ``repr`` (#614)
    fitter_kind = "non-homogeneous Poisson process fitter"
    name: str
    #: Natural-space parameter bounds, set by each concrete intensity model.
    bounds: tuple
    #: Whether the intensity can fall and then rise again, as it can on a
    #: clock (``ARI`` takes no such baseline).
    can_rise_again: bool = False

    @classmethod
    def _general_methods(cls) -> "tuple[type, ...]":
        return (_FromTheLaw, NHPPFitter)

    def create_negll_func(self, data: EventHistoryData) -> Callable:
        s = data.split_for_nhpp_likelihood()

        def negll_func(params: np.ndarray) -> float:
            return -nhpp_log_likelihood(
                lambda x: self.cif(x, *params),
                lambda x: self.log_iif(x, *params),
                s,
            )

        return negll_func

    def _default_start(
        self,
        data: EventHistoryData,
        x_unique: np.ndarray,
        mcf_hat: np.ndarray,
    ) -> np.ndarray:
        """The start of the least-squares search when no ``init`` is
        given: ``parameter_initialiser`` unless the model has a better one
        from the non-parametric MCF (``mcf_hat`` at ``x_unique``)."""
        return self.parameter_initialiser(data.x)

    def _search_units(self, data: EventHistoryData) -> np.ndarray:
        """The unit of each parameter in the space where the likelihood
        is searched and its maximum checked (1 for every parameter, the
        default; ``CoxLewis``'s ``beta``, a rate per unit time, has one
        over the longest time)."""
        return np.ones(len(self.parameter_names))

    #: The parameter that runs off where the likelihood has no maximum,
    #: for a message.
    _shape_parameter: str = ""
    #: How it does as the intensity moves to the start of the time watched.
    _sooner: str = ""
    #: What the log of the intensity is a straight line in, ``"time"`` or
    #: ``"log time"`` (``None`` for neither): its likelihood, with or without
    #: covariates, is then concave.
    _log_intensity_line: str | None = None
    #: The edges of ``_no_best_fit.least_squares_edge`` that this curve can
    #: run to as its parameters run off.
    _curve_edges: tuple[str, ...] = ()

    def _likelihood_edge(self, s: dict) -> str | None:
        """The way the likelihood runs off, with no maximum, on the data
        split ``s`` (``_no_best_fit``); ``None``, the default, where it
        does not or is not known to."""
        return None

    def _limits_to_beat(self, s: dict) -> list[float]:
        """The log-likelihoods that the data split ``s`` tends to as the
        parameters run off, where nothing before the search says that there
        is a maximum: for counts over intervals (``_no_best_fit``)."""
        return limits_of_counts(s, self._log_intensity_line)

    def _beats_its_limits(
        self, data: EventHistoryData, log_likelihood: float
    ) -> bool:
        """Whether a fit is more likely than any limit of the model on
        ``data`` (:meth:`_limits_to_beat`), and warn where it is not: no
        maximum was found."""
        limits = self._limits_to_beat(data.split_for_nhpp_likelihood())
        limit = max(limits, default=-np.inf)
        if log_likelihood > limit + LIMIT_MARGIN:
            return not level_with_ours(self, data, log_likelihood)
        warn_no_maximum(
            f"the {self.name} likelihood is no higher anywhere the search "
            f"went (log-likelihood {log_likelihood:.7g}) than in the limit "
            f"as {self._shape_parameter} runs off ({limit:.7g}), which no "
            f"{self.name} model reaches",
            f"The reported {' and '.join(self.parameter_names)} are only "
            "where the search stopped, and their standard errors and bounds "
            "mean nothing",
            "fit another model and compare them with aic(), or say with "
            "fit_bayes what the parameters can be (priors=); events counted "
            "over intervals say more in shorter ones",
        )
        return False

    #: What to add to a refusal by times on the model's own clock.
    _clock_note: str = ""

    def _curve_times(self, q: np.ndarray) -> np.ndarray:
        """The times ``q`` on the clock the curve runs on (as they are;
        ``EffortClock``'s is the effort spent)."""
        return q

    def _on_clock(self, s: dict) -> dict:
        """The likelihood's split ``s`` of the data with its times on the
        clock the curve runs on (:meth:`_curve_times`)."""
        return s

    def _edge_of(self, s: dict) -> str | None:
        """:meth:`_likelihood_edge`, where it is this law's."""
        edge = formula(self, _LAW, "_likelihood_edge")
        return None if edge is None else edge(s)

    def _check_identified(
        self, data: EventHistoryData, how: str = "MLE"
    ) -> None:
        """Refuse data on which the model has no best fit by ``how``,
        where that is proven (``_no_best_fit``): the search would stop
        anywhere on its way to the edge of the parameters."""
        if how == "MSE":
            self._check_least_squares(data)
            return
        s = self._on_clock(data.split_for_nhpp_likelihood())
        edge = self._edge_of(s)
        if edge is not None and not run_offs_are_kept():
            raise NoFiniteMaximumError(
                self._no_maximum(edge, s) + self._clock_note
            )

    def _no_maximum(self, edge: str, s: dict) -> str:
        """The refusal of the data split ``s``, whose likelihood runs off
        as ``edge`` says."""
        return likelihood_message(
            self.name, self._shape_parameter, edge, s, self._sooner
        )

    def _ran_off(self, data: EventHistoryData) -> bool:
        """Whether a fit in hand is a bootstrap's refit to data that
        :meth:`_check_identified` would refuse."""
        if not run_offs_are_kept():
            return False
        s = self._on_clock(data.split_for_nhpp_likelihood())
        return self._edge_of(s) is not None

    def _check_least_squares(self, data: EventHistoryData) -> None:
        """Refuse data that no curve of the model fits best by least
        squares."""
        q, r, d = data.to_xrd()
        edge = least_squares_edge(self._curve_times(q), d)
        if edge is not None and edge in self._curve_edges:
            level = float(np.sum(d / r))
            raise ValueError(
                least_squares_message(self.name, edge, level)
                + self._clock_note
            )

    def _closed_form_mle(self, data: EventHistoryData) -> np.ndarray | None:
        """The exact maximum-likelihood parameters where the model has a
        closed form for ``data``, else ``None`` (the default): the search
        is then run."""
        return None

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: EventHistoryData,
        how: str = "MLE",
        init: ArrayLike | None = None,
        frailty: str | None = None,
        cluster: Any = None,
        nested: bool = False,
    ) -> Any:
        """
        Fit the NHPP model from recurrent data using either Maximum Likelihood
        Estimation (MLE) or Mean Square Error (MSE) methods.

        Parameters
        ----------

        data: EventHistoryData
            The recurrent event data, as ``handle_xicn`` builds it.
            :meth:`fit` builds one from its arrays and calls this.
        how: str, optional
            Specifies the fitting method to use, either 'MLE' for Maximum
            Likelihood Estimation or 'MSE' for Mean Square Error, as for
            :meth:`fit`. Default is 'MLE'.
        init: array_like, optional
            Initial parameters for optimization. The default start is
            tried too, and the better fit kept.
        frailty: str, optional
            A shared frailty, as for :meth:`fit`.
        cluster: mapping or array_like, optional
            Each item's cluster, as for :meth:`fit`.
        nested: bool, optional
            A frailty of each item within its cluster's, as for :meth:`fit`.

        Returns
        -------

        ParametricRecurrenceModel
            An instance of the ParametricRecurrenceModel class containing the
            fitted model, estimated parameters, and other relevant attributes
            (a ``SharedFrailtyModel`` with ``frailty``).
        """
        check_option("how", how, ("MLE", "MSE"))
        if frailty is not None or cluster is not None or nested:
            return self._frailty_fit(data, how, init, frailty, cluster, nested)
        return self._fitted(data, how, init)

    def _is_peak(self, data: EventHistoryData, params: np.ndarray) -> bool:
        """Whether the parameters a search of the fitter's own found are a
        peak of the likelihood by its exact derivatives, which are surer than
        the differences the check takes otherwise."""
        return False

    def _fitted(
        self,
        data: EventHistoryData,
        how: str,
        init: ArrayLike | None,
        searched: bool = False,
    ) -> ParametricRecurrenceModel:
        """The fit to ``data``. With ``searched``, ``init`` is the maximum
        that a search of the caller's own has found: it is not searched for
        again, and checked all the same."""
        validate_nhpp_data(data, self)
        if how == "MSE":
            _check_least_squares_data(data)
        self._check_identified(data, how)
        x_unqiue, r, d = data.to_xrd()
        mcf_hat = np.cumsum(d / r)
        default_init = self._default_start(data, x_unqiue, mcf_hat)
        if init is None:
            param_init = default_init
        else:
            param_init = np.atleast_1d(np.asarray(init, dtype=float))
            if param_init.shape != (len(self.parameter_names),):
                raise ValueError(
                    "init must have {} values ({}); got {}.".format(
                        len(self.parameter_names),
                        ", ".join(self.parameter_names),
                        param_init.size,
                    )
                )

        # Both searches run on an unconstrained scale: with the bounds
        # given to the optimiser it clipped trial points onto them, and a
        # positive parameter of exactly 0 (Crow-AMSAA's alpha) divided by
        # zero in the intensity.
        to_natural, to_search = unconstraining_maps(list(self.bounds))
        # The likelihood's search and the check of its maximum run with
        # each coordinate in its parameter's unit (``_search_units``):
        # the check's differences are steps of 1e-7 of that, and a
        # Cox-Lewis beta of 1e-5 per hour, checked in units of 1, had its
        # slope differenced in steps of 1% of it; most fits on data in
        # tens of thousands of hours were called unverified (#760).
        units = np.asarray(self._search_units(data), dtype=float)

        def fun(u: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                value = np.sum(
                    (self.cif(x_unqiue, *to_natural(u)) - mcf_hat) ** 2
                )
            return float(value) if np.isfinite(value) else 1e300

        ll_func = self.create_negll_func(data) if how == "MLE" else None
        closed = formula(self, _LAW, "_closed_form_mle")
        exact = closed(data) if closed and how == "MLE" else None
        if exact is not None:
            assert ll_func is not None
            return self._closed_form_model(data, exact, ll_func, mcf_hat)

        def search_ll(u: np.ndarray) -> float:
            assert ll_func is not None
            with np.errstate(all="ignore"):
                value = ll_func(to_natural(u * units))
            return float(value) if np.isfinite(value) else 1e300

        def search(start: np.ndarray) -> OptimizeResult:
            # The least-squares fit, and for MLE the likelihood searched
            # from it
            res = minimize(fun, to_search(np.asarray(start, dtype=float)))
            if how == "MLE":
                res = minimize(search_ll, res.x / units, method="Nelder-Mead")
                # The least-squares curve can be one under which the failures
                # cannot happen (it levels off before the last of them), or
                # near a lower peak than the start is: where the search
                # ends below its start, it is run from there
                begin = to_search(np.asarray(start, dtype=float)) / units
                if not res.fun < 1e300 or search_ll(begin) < res.fun - 1e-6:
                    res = better_result(
                        res, minimize(search_ll, begin, method="Nelder-Mead")
                    )
            elif not res.success:
                # BFGS's finite-difference gradient can stop it at the
                # minimum with "precision loss" (Cox-Lewis, whose squared
                # errors span many orders of magnitude around it): finish
                # without a gradient, as the likelihood search does. The
                # simplex keeps its start, so this is never worse.
                res = minimize(fun, res.x, method="Nelder-Mead")
            return res

        if searched:
            u = to_search(param_init) / units
            res = OptimizeResult(x=u, fun=search_ll(u), success=True)
        else:
            res = search(param_init)
        # A start the user gave is followed by the default one, and the
        # better answer kept: from a start far from the optimum the search
        # can stay where it began -- Duane from alpha = 7.8e5, where the
        # intensity overflows -- and that was returned in silence (#429).
        if init is not None and not searched:
            res = better_result(res, search(default_init))
        if how == "MSE":
            # The squared error can have several dips (one early event, and
            # a curve that rises to it and levels off is a dip of its own),
            # and the search stops in the one it starts in: it is run from
            # the closest of many shapes too, where that is closer.
            found = closest_shape(self, x_unqiue, mcf_hat)
            if found is not None and found[0] < res.fun - CLOSER * np.sum(
                mcf_hat**2
            ):
                res = better_result(res, search(found[1]))
        what = "The {} fit".format(getattr(self, "name", "NHPP"))
        maximum, gap = "not applicable", None
        if how == "MLE":
            verified = searched and self._is_peak(data, param_init)
            res, maximum, gap = self._judged(
                data, res, units, (to_natural, to_search), search_ll, verified
            )
        elif not (res.success and res.fun < 1e300):
            warn_unverified(what)
        params = to_natural(res.x * units if how == "MLE" else res.x)

        model = ParametricRecurrenceModel()
        model.mcf_hat = mcf_hat
        model.res = res
        model.params = params
        model.data = data
        model.dist = self
        model.how = how
        model.maximum, model.maximum_gap = maximum, gap
        # The MLE objective is already in natural parameter space, so it serves
        # directly as the likelihood used for AIC/BIC/standard errors. The MSE
        # fit has no likelihood, so leave the inference attributes unset (the
        # inference methods then raise).
        if ll_func is not None:
            # Kept as what it is built from, so the model pickles (#573)
            model._neg_ll = Rebuilt(
                self.create_negll_func, (data,), built=ll_func
            )
            if np.any(units != 1.0):
                # The parameters' units, in which the maximum was checked
                # (as an ARI fit's likelihood carries them)
                model._neg_ll.search_floor = units  # type: ignore
            model._mle = np.asarray(params, dtype=float)
            model._n_obs = bic_sample_size(data)
        if maximum != "no finite maximum":
            warn_as_ours_would(self, data, how, params)
        return model

    def _judged(
        self,
        data: EventHistoryData,
        res: OptimizeResult,
        units: np.ndarray,
        maps: "tuple[Callable, Callable]",
        fun: Callable,
        verified: bool,
    ) -> "tuple[OptimizeResult, str, float | None]":
        """The search's answer ``res``, polished or replaced by a better one,
        with ``maximum`` and ``maximum_gap``. Nelder-Mead's tolerances are
        absolute, and its answer is accepted only as a verified maximum:
        polished where it is not one (the likelihood is in plain numpy, so by
        central differences), and said otherwise (principle 13)."""
        if not verified and res.fun < 1e300:
            res, verified = verify_or_polish(
                fun, res, bic_sample_size(data), numerical=True
            )
        ran_off, beyond, gap = self._ran_off(data), False, None
        if not ran_off and not (verified and estimates_only_active()):
            res, gap, beyond, passed = self._proven(
                data, res, units, maps, fun
            )
            if passed is not None:
                # (a search from a better curve has taken its place)
                verified = passed
        if gap is not None:
            return res, "verified", gap
        if ran_off or not self._beats_its_limits(data, -float(res.fun)):
            return res, "no finite maximum", None
        if not verified:
            what = "The {} fit".format(getattr(self, "name", "NHPP"))
            warn_unverified(what, **beyond_a_float(self, beyond))
        return res, reached(verified), None

    def _proven(
        self,
        data: EventHistoryData,
        res: OptimizeResult,
        units: np.ndarray,
        maps: "tuple[Callable, Callable]",
        fun: Callable,
    ) -> "tuple[OptimizeResult, float | None, bool, bool | None]":
        """The search's answer ``res``, and the most that its
        log-likelihood can be below the maximum where that is proven
        (``utils.intensity_proof``; ``None`` where it is not), taken there
        by Newton's method if it is further than 1e-6 from it; and whether
        there is a maximum that no parameters are at, in floating point
        (:func:`~surpyval.utils.intensity_proof.held_by_the_model`)."""
        to_natural, to_search = maps
        with np.errstate(all="ignore"):
            given = np.asarray(to_natural(res.x * units), dtype=float)
            found = prove_intensity(self, data, given)
        if found is None:
            res, gap, passed = self._proven_over_shapes(
                data, res, units, maps, fun
            )
            return res, gap, False, passed
        if found[1] is None:
            return res, None, False, None
        params, gap = found
        best = OptimizeResult(res)
        if not np.array_equal(params, given):
            best.x = to_search(params) / units
            best.fun, best.success = fun(best.x), True
        held = to_natural(best.x * units)
        if not held_by_the_model(params, held, best.fun, res.fun):
            return res, None, True, None
        return best, gap, False, None

    def _as_good(self, model: Any) -> np.ndarray | None:
        """Other parameters that are as likely as those of ``model``, a fit
        that is proven to be the best, where some are
        (``_growth_proof.another_best``)."""
        if not hasattr(model, "params"):
            return None  # (one fitted a cause at a time)
        return another_best(self, model)

    def _ceiling_of(
        self, data: EventHistoryData, params: np.ndarray
    ) -> "tuple[float | None, np.ndarray | None] | None":
        """How far below the best curve ``params`` can be, or a better curve,
        by a ceiling over them all (``_growth_proof.prove_shape``)."""
        return prove_shape(self, data, params)

    def _proven_over_shapes(
        self,
        data: EventHistoryData,
        res: OptimizeResult,
        units: np.ndarray,
        maps: "tuple[Callable, Callable]",
        fun: Callable,
    ) -> "tuple[OptimizeResult, float | None, bool | None]":
        """:meth:`_proven`, by a ceiling over every shape of the curve
        (``_growth_proof``), for the likelihoods that are not concave or not
        known to be. Where that finds a curve that is more likely, the search
        is run again from there; last comes whether what it then found passed
        the checks of a maximum (``None`` where it was not run)."""
        to_natural, to_search = maps
        passed = None
        for again in range(_ROUNDS, -1, -1):
            with np.errstate(all="ignore"):
                found = self._ceiling_of(data, to_natural(res.x * units))
            if found is None or found[1] is None:
                gap = None if found is None else found[0]
                return res, gap, passed
            if not again:
                break
            there = to_search(found[1]) / units
            other, checked = verify_or_polish(
                fun,
                minimize(fun, there, method="Nelder-Mead"),
                bic_sample_size(data),
                numerical=True,
            )
            if not other.fun < res.fun:
                break
            res, passed = other, checked
        return res, None, passed

    def _frailty_fit(
        self,
        data: EventHistoryData,
        how: str,
        init: ArrayLike | None,
        frailty: str | None,
        cluster: Any,
        nested: bool,
    ) -> Any:
        """The fit with a shared frailty (``frailty=``), or a nested one."""
        from surpyval.recurrent.shared_frailty import (
            FAMILIES,
            fit_shared_frailty,
        )

        if frailty is None and nested:
            raise ValueError(
                "nested=True gives each item a frailty within its cluster's, "
                "so it needs frailty='gamma' and 'cluster': give both, or "
                "leave out 'nested'."
            )
        if frailty is None:
            raise ValueError(
                "'cluster' names the clusters that share a frailty, so it "
                "needs 'frailty': give frailty='gamma' (or 'lognormal'), "
                "or leave out 'cluster'."
            )
        check_option("frailty", frailty, FAMILIES)
        if how != "MLE":
            raise ValueError(
                "A frailty fit is by maximum likelihood: how='MSE' has no "
                "frailty. Use how='MLE' (the default), or leave out "
                "'frailty'."
            )
        if nested:
            from surpyval.recurrent.nested_frailty import fit_nested_frailty

            return fit_nested_frailty(self, data, frailty, cluster, init)
        return fit_shared_frailty(self, data, frailty, cluster, init)

    def _closed_form_model(
        self,
        data: EventHistoryData,
        params: np.ndarray,
        ll_func: Callable,
        mcf_hat: np.ndarray,
    ) -> ParametricRecurrenceModel:
        """The fitted model at the closed-form MLE ``params``: exact,
        so a verified maximum, with no search (``res`` records the
        likelihood there)."""
        params = np.asarray(params, dtype=float)
        model = ParametricRecurrenceModel()
        model.mcf_hat = mcf_hat
        model.res = OptimizeResult(
            x=params,
            fun=float(ll_func(params)),
            success=True,
            message="closed-form maximum-likelihood estimate",
        )
        model.params = params
        model.data = data
        model.dist = self
        model.how = "MLE"
        model.maximum, model.maximum_gap = "verified", 0.0
        model._neg_ll = Rebuilt(self.create_negll_func, (data,), built=ll_func)
        model._mle = params
        model._n_obs = bic_sample_size(data)
        return model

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
        how: str = "MLE",
        init: ArrayLike | None = None,
        windows: dict | None = None,
        frailty: str | None = None,
        cluster: Any = None,
        nested: bool = False,
    ) -> Any:
        """
        Fit the NHPP model from the provided data. This function prepares the
        data to ensure that it is in the correct format for the fitting.

        Parameters
        ----------

        x: array_like
            The event times, pooled over items (each row belongs to the item
            named in ``i``), measured from the start of each item's life.
            The power-law models (``CrowAMSAA``, ``Duane``) are defined for
            times from 0 and need events at positive times; ``CoxLewis``
            also takes negative times inside a negative ``tl`` window.
            Data with no events, or with a single event and no observation
            after it, raise a ``ValueError``, as do data on which no
            parameters are the best by ``how`` (such as every event at the
            latest time any item was watched to), where that is proven;
            by maximum likelihood it is a
            :class:`~surpyval.utils.no_maximum.NoFiniteMaximumError`.
            Or a ``SurpyvalData`` with each row's unit ``i``, which
            holds the data: ``fit(data)``, with the other data
            arguments left out. Its rows are read as each unit's
            history (gaps as ``windows``, covariates that change
            within a unit by ``fit_tvc`` where the model has one),
            and the model's ``notes`` say what was made of the
            terminal flags ``a``.
        i: array_like, optional
            Identity of the item each row belongs to. Defaults to all rows
            belonging to one item.
        c: array_like, optional
            Censoring indicators: 0 an observed event, 1 the right-censored
            end of an item's observation (the time it was last seen), -1
            left-censored and 2 interval-censored counts (with ``n``).
            Defaults to all observed.
        n: array_like, optional
            Number of events in each row: a count on a left- or
            interval-censored row (``c=-1`` or ``c=2``). An exact event
            (``c=0``) and an end-of-observation row (``c=1``) stand for one,
            so ``n > 1`` there is refused: repeat the row for simultaneous
            events. Defaults to 1.
        t: array_like, optional
            (N, 2) array of [left, right] truncation bounds per observation.
        tl: array_like or scalar, optional
            Left truncation (delayed entry) time of each item; the
            observation of each item begins here. A scalar applies to every
            item; an array has one value per row (the same on every row of
            an item) or one value per item, in the sorted order of the item
            ids (``np.unique(i)``; read per row when there are as many rows
            as items).
        tr: array_like or scalar, optional
            Right truncation time of each item, given like ``tl``: the item
            is in the data because it had failed by then, and its likelihood
            is divided by the chance of that. It is not the end of the
            item's observation, which is a ``c=1`` row.
        how: str, optional
            Specifies the fitting method to use, either 'MLE' for Maximum
            Likelihood Estimation or 'MSE' for Mean Square Error (least
            squares between the model's cumulative intensity and the
            non-parametric MCF of the data). The MCF places a count in an
            interval (``c=2``) at the interval's midpoint. It has no place
            for right truncation (``tr``) or left-censored counts
            (``c=-1``), so 'MSE' refuses both, which 'MLE' takes. Default
            is 'MLE'; the MLE search starts from the MSE fit.
        init: array_like, optional
            Initial parameters for optimization. The default start is
            tried too, and the better fit kept.
        windows: dict, optional
            Gapped (multi-window) observation: a mapping ``{item: [(start,
            end), ...]}`` giving each item's disjoint observation windows,
            with unobserved gaps between them. When given, every row in ``x``
            must be an observed event (``c=0``); the windows supply the
            end-of-window censoring rows. Because event counts over disjoint
            windows are independent for an NHPP, each window is fitted as its
            own observation period. Mutually exclusive with ``t``/``tl``/
            ``tr``.
        frailty: str, optional
            Give each cluster of items an unobserved frailty that
            multiplies its intensity, for a fleet whose items differ by
            more than a Poisson process allows: ``'gamma'`` with mean 1
            and variance ``theta``, ``'lognormal'`` with ``log u ~ N(0,
            theta)``, ``'inverse_gaussian'`` with mean 1 and variance
            ``theta``, or ``'positive_stable'`` with index ``1 - theta``.
            ``theta`` is estimated with the intensity's
            parameters, and the fit is a
            :class:`~surpyval.recurrent.SharedFrailtyModel`. It needs at
            least two clusters and each event's time (no ``c=-1`` or
            ``c=2`` counts, no right truncation), by maximum likelihood.
            Default ``None``: no frailty.
        cluster: mapping or array_like, optional
            With ``frailty``, the items that share one: ``{item:
            cluster}``, or one label per row of ``x`` (the same on every
            row of an item). By default each item has its own.
        nested: bool, optional
            With ``frailty="gamma"`` and ``cluster``, give each item a frailty
            of its own within its cluster's: two variances,
            ``theta_cluster`` between the clusters and ``theta_item``
            between the items of one. The fit is a
            :class:`~surpyval.recurrent.NestedFrailtyModel`. It needs a
            cluster with at least two items. Default ``False``.

        Returns
        -------

        ParametricRecurrenceModel
            The fitted model (a ``SharedFrailtyModel`` with ``frailty``).

        Examples
        --------
        Two systems, each observed to t = 60 (the ``c=1`` rows), whose
        failures become less frequent over time (``beta < 1``):

        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
        >>> i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
        >>> c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        >>> model = CrowAMSAA.fit(x, i=i, c=c)
        >>> model.params
        array([7.82423499, 0.73833571])
        >>> model.cif(60)
        np.float64(4.5)
        """
        if cluster is not None and frailty is not None:
            from surpyval.recurrent.shared_frailty import cluster_of_items

            # Read against the rows as given, before they are sorted
            cluster = cluster_of_items(
                cluster,
                i,
                np.shape(x)[0] if np.ndim(x) else 1,
                " With a SurpyvalData or an EventHistoryData as x, give "
                "the mapping.",
            )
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
        return self._fit_from_recurrent_data(
            data, how, init, frailty, cluster, nested
        )

    @takes_unit
    def from_params(self, params: ArrayLike) -> ParametricRecurrenceModel:
        """
        Create a model instance directly from parameters without fitting.

        Parameters
        ----------

        params: array_like
            Parameters to be used directly to create the model.

        Returns
        -------

        ParametricRecurrenceModel
            An instance of the ParametricRecurrenceModel class initialized with
            the provided parameters.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> model = CrowAMSAA.from_params([10, 1.5])
        >>> model.cif([10, 20])
        array([1.        , 2.82842712])
        """
        model = ParametricRecurrenceModel()
        model.params = np.asarray(params)
        model.dist = self
        model.how = "from_params"
        return model


def start_from_baseline(data: EventHistoryData, dist: Any) -> np.ndarray:
    """Where another model's search over the baseline ``dist`` starts: the
    fit of ``dist`` alone to ``data``. Where that likelihood runs off it is
    where the search stopped, not a refusal (``run_offs_kept``): the other
    model's can have a maximum there, as the covariates' effects or the
    repairs' can be what the baseline alone runs off to follow."""
    with run_offs_kept():
        fit = dist._fit_from_recurrent_data(data)
    return np.asarray(fit.params, dtype=float)
