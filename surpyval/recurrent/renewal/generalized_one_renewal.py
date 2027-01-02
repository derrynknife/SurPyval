from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from autograd.tracer import isbox
from numpy.typing import ArrayLike
from scipy.optimize import minimize

import surpyval.utils.boxed_numpy as anp
from surpyval import Weibull
from surpyval.recurrent.inference import bic_sample_size
from surpyval.recurrent.renewal._bayes_fit import RenewalBayesMixin
from surpyval.recurrent.renewal._derivatives import (
    lifetime_derivatives,
    negated,
)
from surpyval.recurrent.renewal._g1_proof import G1Problem
from surpyval.recurrent.renewal._search import renewal_search
from surpyval.recurrent.renewal.fit_mixin import RenewalFitMixin
from surpyval.recurrent.renewal.renewal_model import (
    RenewalModel,
    conditional_gaps,
    event_positions,
)
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.event_history_data import (
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.no_maximum import quiet_maximum_warnings
from surpyval.utils.pickling import Rebuilt
from surpyval.utils.recurrent_data import accepts_recurrent_surpyval_data
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    measure_from_entry,
    reject_gapped_observation,
    validate_lifetime_dist,
    validate_renewal_censoring,
    validate_renewal_times,
    validate_restoration,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.units import takes_unit


@singleton_fitter
class GeneralizedOneRenewal(RenewalBayesMixin, RenewalFitMixin):
    """
    A class to handle the G1 renewal process of Kaminskiy and Krivtsov, in
    which the jth interarrival time is the underlying lifetime distribution
    scaled by ``(1 + q) ** j``.

    Because scaling a random variable by a factor ``cj`` is equivalent to
    evaluating the base distribution on a rescaled time axis
    (``S_j(x) = S0(x / cj)``), the model is well defined for any non-negative
    lifetime distribution and does not need to know which parameter is the
    scale. Distributions whose support includes negative values (e.g. Normal,
    Gumbel) are rejected, as scaled interarrival times would not be guaranteed
    positive.

    This *is* Lam's geometric process, reparameterised. Lam's geometric
    process takes the ``k``-th interarrival time (``k = 1, 2, ...``) as a base
    lifetime scaled so that ``a ** (k - 1) * X_k`` are i.i.d., with ratio
    ``a > 1`` a deteriorating (interarrivals shrinking) system, ``a < 1`` an
    improving one and ``a = 1`` an ordinary renewal process. Writing ``j = k -
    1``, the G1 scaling ``(1 + q) ** j`` matches ``a ** -j``, so the geometric-
    process ratio is ``a = 1 / (1 + q)`` (equivalently ``q = (1 - a) / a``).
    A negative ``q`` therefore corresponds to ``a > 1`` -- deterioration -- and
    a positive ``q`` to reliability growth; fit this model when you want the
    geometric process with a parametric lifetime distribution.

    The process has no closed-form intensity, but after its first event it is
    a copy of itself stretched by ``1 + q``, which gives an integral equation
    for the expected number of events. The fitted model's ``mcf`` solves it
    numerically, for any lifetime distribution, where ``q >= 0``; and
    ``count`` gives the distribution of the number of events by a time, at
    any ``q``. With ``q < 0`` the gaps shrink so fast that infinitely many fit
    in a finite time, so the expected count itself is infinite (at every time
    after 0, for a lifetime that can be arbitrarily short): ``mcf`` then
    gives ``inf`` with a warning, ``asymptote`` the time by which a unit's
    gaps have shrunk to nothing, and ``infinite_count_test`` says how sure the
    data are that ``q < 0``. The model can also simulate recurrence data,
    fitted to a ``NonParametricCounting`` model.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.recurrent import GeneralizedOneRenewal
    >>> import numpy as np
    >>>
    >>> x = np.array([1, 2, 3, 4, 4.5, 5, 5.5, 5.7, 6])
    >>>
    >>> model = GeneralizedOneRenewal.fit(x, dist=Weibull)
    >>> model
    G1 Renewal SurPyval Model
    =========================
    Distribution        : Weibull
    Fitted by           : MLE
    Restoration Factor  : -0.17301847850518184
    Parameters          : Wald 95% intervals
               estimate      se  lower 95%  upper 95%
        q        -0.173 0.02645    -0.2233    -0.1195
        alpha     1.392  0.2045      1.044      1.856
        beta      5.009   1.314      2.996      8.375
    Repair test: perfect repair (a renewal process) rejected: each time
          between failures is 0.827 times the one before (deterioration)
          (LR tests, q = 0: p = 0.000141)
    >>>
    >>> np.random.seed(0)
    >>> np_model = model.count_terminated_simulation(len(x), 5000)
    >>> np_model.mcf(np.array([1, 2, 3, 4, 5, 6]))
    array([0.1756    , 1.1906    , 2.293     , 3.6696    , 5.56849246,
           8.55720633])

    ``q`` is below 0, so the expected count is infinite, but the probability
    of 7, 8, ... events by time 6 is not:

    >>> model.count(6).pmf([7, 8, 9, 10, 11]).round(3)
    array([0.204, 0.215, 0.165, 0.108, 0.066])
    >>> model.infinite_count_test(random_state=1).verdict
    'shrinking'
    """

    @staticmethod
    def _build_sampler(model: Any, n: int, state: Any = None) -> Callable:
        if state is not None:
            return GeneralizedOneRenewal._state_sampler(model, state)
        base_params = model.model.params
        # (A life with a hazard ratio, an item's covariates', has a
        # quantile function of its own.)
        scaled_hazard = getattr(model.model, "hr", 1.0) != 1.0
        q = model.q
        j = np.zeros(n)

        def step(idx: np.ndarray, u: np.ndarray) -> np.ndarray:
            # The jth interarrival is the base lifetime scaled by (1 + q) ** j,
            # so its quantiles are the base quantiles multiplied by the same
            # factor.
            scale = (1.0 + q) ** j[idx]
            j[idx] += 1
            base = (
                model.model.qf(u)
                if scaled_hazard
                else model.model.dist.qf(u, *base_params)
            )
            return scale * np.asarray(base, dtype=float)

        return step

    @staticmethod
    def _state_sampler(model: Any, state: Any) -> Callable:
        """The sampler of sequences that start from units' current states
        (``UnitStates``): a unit with ``j`` failures that has run ``s``
        since the last has a next gap of ``(1 + q) ** j`` times the base
        lifetime's residual life from ``s / (1 + q) ** j``."""
        q = model.q
        j = np.array(state.failure_count, dtype=float)
        since = np.array(state.since_failure, dtype=float)

        def step(idx: np.ndarray, u: np.ndarray) -> np.ndarray:
            scale = (1.0 + q) ** j[idx]
            base_age = since[idx] / scale
            gap = scale * conditional_gaps(model.model, base_age, u)
            j[idx] += 1
            since[idx] = 0.0
            return gap

        return step

    def _make_model(self, underlying_model: Any, q: float) -> RenewalModel:
        return RenewalModel(
            underlying_model,
            q,
            "q",
            "Restoration Factor",
            "G1 Renewal",
            self._build_sampler,
            restoration_bounds=(-1, None),
        )

    def _rescaled_increments(self, model: Any, data: Any) -> np.ndarray:
        """
        Per-interval cumulative-hazard increments (time-rescaling residuals)
        for a fitted G1 renewal model. The ``j``-th interarrival of an item is
        the base lifetime scaled by ``(1 + q)^j``, so on the base time axis its
        residual is ``H(x_j / (1 + q)^j)``. Aligned with ``data`` rows; iid
        Exp(1) over the observed intervals under the fitted model.
        """
        q = model.q
        interarrival = np.asarray(data.get_interarrival_times(), dtype=float)
        scaled = interarrival / (1.0 + q) ** event_positions(data.i)
        return np.asarray(model.model.Hf(scaled), dtype=float)

    def _refit(self, model: Any, data: Any) -> Any:
        """Refit this model family on ``data`` with the same lifetime
        distribution; used by the Cramer-von Mises bootstrap."""
        return self._fit_from_recurrent_data(data, dist=model.model.dist)

    def create_negll_func(
        self,
        x: np.ndarray,
        i: np.ndarray,
        c: np.ndarray,
        n: np.ndarray,
        dist: Any,
    ) -> Callable:
        # The jth interarrival of an item (j = 0, 1, ...) is its row's
        # position within the item.
        x = np.asarray(x, dtype=float)
        n = np.asarray(n)
        j = event_positions(i)
        observed = np.asarray(c) == 0
        censored = np.asarray(c) == 1
        x_o, j_o, n_o = x[observed], j[observed], n[observed]
        x_r, j_r, n_r = x[censored], j[censored], n[censored]

        def negll_func(params: np.ndarray) -> float:
            q = params[0]
            dist_params = params[1:]
            # Nelder-Mead's box bounds clip trial points onto the closed
            # bounds, so the optimiser does evaluate q = -1 (every scale
            # (1 + q) ** j with j > 0 is zero) and distribution parameters
            # at their limits (a Weibull alpha of 0). The likelihood is zero
            # there, so say so with inf rather than dividing by zero.
            if not q > -1 or _outside_open_bounds(dist_params, dist.bounds):
                return np.inf
            # log((1 + q) ** j) in log space, so a q near -1 does not
            # underflow the scale to zero. (autograd's numpy where the
            # parameters are traced, for the exact gradient, #710.)
            xp = anp if isbox(params) else np
            log1p_q = xp.log1p(q)

            # Far from the optimum the rescaled times can still overflow
            # (x / c_j -> inf) and the densities underflow to zero. That
            # only happens where the likelihood is negligible, and a
            # non-finite total is returned as inf below, so the arithmetic
            # warnings on the way there carry no information.
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                # The jth interarrival is the base lifetime scaled by
                # cj = (1 + q) ** j. Scaling the random variable by cj is
                # equivalent to evaluating the base distribution on a
                # rescaled time axis: f_j(x) = f0(x / cj) / cj and
                # S_j(x) = S0(x / cj). Every event at once (#515).
                ll = 0.0
                if x_o.size:
                    log_cj = j_o * log1p_q
                    xj = x_o * xp.exp(-log_cj)
                    ll += xp.sum(
                        n_o * (dist.log_df(xj, *dist_params) - log_cj)
                    )
                if x_r.size:
                    xj = x_r * xp.exp(-(j_r * log1p_q))
                    ll += xp.sum(n_r * dist.log_sf(xj, *dist_params))
            if not xp.isfinite(ll):
                return np.inf
            return -ll

        def scaled_times(q: float) -> np.ndarray:
            # Every gap on the base time axis, x / (1 + q) ** j: at a
            # given q the likelihood is the life's of these, up to a
            # constant (``RenewalFitMixin._life_data``)
            return x * np.exp(-j * np.log1p(q))

        negll_func.scaled_times = scaled_times  # type: ignore
        terms = lifetime_derivatives(dist)
        if terms is None:
            return negll_func
        j_f = j.astype(float)
        weight = np.where(observed | censored, n, 0)

        def value_and_grad(params: np.ndarray) -> tuple:
            """``negll_func`` with its gradient, by hand (#728): the
            ``j``-th gap is read at ``x_j = x / (1 + q)**j``, whose slope
            in ``q`` is ``-j x_j / (1 + q)``."""
            q = float(params[0])
            dist_params = params[1:]
            if not q > -1 or _outside_open_bounds(dist_params, dist.bounds):
                return np.inf, np.zeros(len(params))
            found = None
            with np.errstate(all="ignore"):
                log_cj = j_f * np.log1p(q)
                xj = x * np.exp(-log_cj)
                if np.all(xj > 0):
                    end, end_dt, end_dp = terms.log_end(
                        xj, dist_params, observed
                    )
                    rows = end - np.where(observed, log_cj, 0.0)
                    slope = -j_f / (1.0 + q)
                    d_rows = end_dt * xj * slope + np.where(
                        observed, slope, 0.0
                    )
                    ll = float(np.dot(weight, rows))
                    d_q = float(np.dot(weight, d_rows))
                    d_p = np.array([np.dot(weight, d) for d in end_dp])
                    if (
                        np.isfinite(ll)
                        and np.isfinite(d_q)
                        and np.all(np.isfinite(d_p))
                    ):
                        found = (ll, d_q, d_p)
            return negated(found, negll_func, params)

        negll_func.value_and_grad = value_and_grad  # type: ignore
        return negll_func

    @staticmethod
    def _check_dist_eligible(dist: Any) -> None:
        """
        The G1 renewal process scales interarrival times by ``(1 + q) ** j``.
        For the scaled times to remain valid the base distribution must be a
        non-negative lifetime distribution; distributions with support over
        negative values (e.g. Normal, Gumbel) are not eligible.
        """
        validate_lifetime_dist(dist, "GeneralizedOneRenewal")
        if dist.support[0] < 0:
            raise ValueError(
                "{} has support {} which includes negative values; the G1 "
                "renewal process requires a non-negative lifetime "
                "distribution (e.g. Weibull, Exponential, Gamma, "
                "LogNormal).".format(dist.name, dist.support)
            )

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        dist: Any = Weibull,
        init: ArrayLike | None = None,
    ) -> RenewalModel:
        """
        Fit the generalized renewal model from recurrent data.

        Parameters
        ----------

        data : EventHistoryData
            Data containing the recurrence details.
            An item with delayed entry (a ``tl``) is taken to be as
            new at entry, with its times counted from there (see
            :meth:`fit`). A finite right truncation ``tr`` ends an
            item's observation there, as a ``c=1`` row at ``tr``
            would (#624).
        dist : Distribution, optional
            A surpyval distribution object. Default is Weibull.
        init : list, optional
            Initial parameters for the optimization algorithm.

        Returns
        -------

        RenewalModel
            A fitted renewal model.

        Example
        -------

        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> import numpy as np
        >>>
        >>> x = np.array([1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2])
        >>> c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 , 1])
        >>> i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
        >>>
        >>> model = GeneralizedOneRenewal.fit(x, i, c)
        >>> model
        G1 Renewal SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : MLE
        Restoration Factor  : 0.3402789091696592
        Parameters          : Wald 95% intervals
                   estimate     se  lower 95%  upper 95%
            q        0.3403 0.1398    0.09251     0.6442
            alpha     1.412 0.2624     0.9805      2.032
            beta      3.55 0.8432      2.229      5.655
        Repair test: perfect repair (a renewal process) rejected: each time
              between failures is 1.34 times the one before (improvement) (LR
              tests, q = 0: p = 0.0148)
        """
        self._check_dist_eligible(dist)
        validate_renewal_censoring(data.c, type(self).__name__)
        reject_gapped_observation(data, type(self).__name__)
        # Delayed entry: as new at entry (#615).
        data = measure_from_entry(data, type(self).__name__)
        validate_renewal_times(
            data,
            dist,
            type(self).__name__,
            every_gap_from_new=True,
        )
        self._refuse_unseen_repair(data, type(self).__name__, "q")

        neg_ll = self.create_negll_func(
            data.interarrival_times, data.i, data.c, data.n, dist
        )
        self._known_maximum(
            neg_ll,
            lambda: G1Problem(
                data.interarrival_times,
                event_positions(data.i),
                np.asarray(data.c) == 0,
                dist,
            ),
            type(self).__name__,
        )

        bounds = [(-1, None), *dist.bounds]
        n_obs = max(float(bic_sample_size(data)), 1.0)
        # The result is sensitive to the initial value of q.
        unbounded = getattr(neg_ll, "value_and_grad", None) is not None
        if unbounded:
            # The gradient search (#728), in the unbounded space the other
            # renewal fits search (``q > -1`` and the distribution's
            # bounds at infinity)
            transform, to_natural = self._bounds_transform(
                data.x, bounds, ["q", *dist.parameter_names]
            )
            search = renewal_search(neg_ll, bounds, n_obs, to_natural)

            def fit_once(x0: np.ndarray) -> Any:
                return search.minimize(transform(np.asarray(x0, dtype=float)))

            def polish(res: Any) -> Any:
                return search.simplex(res.x)

        else:
            # The G1 likelihood only needs ``q > -1``, so it is optimised
            # directly under simple box bounds rather than an unconstrained
            # transform.
            def to_natural(x: np.ndarray) -> np.ndarray:
                return x

            def fit_once(x0: np.ndarray) -> Any:
                return minimize(
                    neg_ll,
                    np.asarray(x0, dtype=float),
                    bounds=bounds,
                    method="Nelder-Mead",
                )

            def polish(res: Any) -> Any:
                return fit_once(res.x)

        def start() -> np.ndarray:
            # A start, its warnings held back (``_initial_dist_params``)
            with quiet_maximum_warnings(), by_a_search():
                return dist.fit(data.interarrival_times, data.c, data.n).params

        dist_params = self._default_start(
            start,
            init,
            neg_ll,
            lambda: self._seed(data, dist),
        )
        inits = None
        if dist_params is not None:
            inits = [[q_init, *dist_params] for q_init in (0.0001, 1.0, 2.0)]
        if init is not None:
            init = np.atleast_1d(np.asarray(init, dtype=float))
            if init.shape != (1 + len(dist.parameter_names),):
                raise ValueError(
                    "init must have {} values ([q, {}]); got {}.".format(
                        1 + len(dist.parameter_names),
                        ", ".join(dist.parameter_names),
                        init.size,
                    )
                )
            if unbounded:
                # (a start on a bound is at infinity there)
                init = self._inside_bounds(init, bounds)
        res = self._multistart(fit_once, inits, init, neg_ll, polish)
        params = self._polish_unverified(
            neg_ll, to_natural(res.x), bounds, n_obs
        )
        # What the answer is, for ``_attach_inference`` (#777)
        params, res.maximum, res.run_off = self._judge_maximum(
            data, dist, neg_ll, params, bounds, n_obs
        )
        res.maximum_gap = getattr(neg_ll, "maximum_gap", None)

        underlying_model = dist.from_params(list(params[1:]))
        q = params[0]
        out = self._make_model(underlying_model, q)
        # The likelihood kept as what it is built from, so the model
        # pickles (#573).
        neg_ll = Rebuilt(
            self.create_negll_func,
            (data.interarrival_times, data.i, data.c, data.n, dist),
            built=neg_ll,
        )
        self._attach_inference(out, neg_ll, params, res, data)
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
        dist: Any = Weibull,
        init: ArrayLike | None = None,
        tl: ArrayLike | None = None,
    ) -> RenewalModel:
        """
        Fit the generalized renewal model.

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
            Censoring indicators: 0 an observed failure, 1 the
            right-censored end of an item's observation. Other codes raise
            a ``ValueError``. Defaults to all observed.
        n : array_like, optional
            The number of events each row stands for. This model takes exact
            events (``c=0``) and end-of-observation rows (``c=1``), each of
            which stands for one, so every ``n`` is 1 (``n > 1`` is refused:
            repeat the row for simultaneous events). Defaults to 1.
        dist : object, optional
            A surpyval distribution object. Default is Weibull.
        init : list, optional
            Initial parameters for the optimization algorithm.
        tl : array_like or scalar, optional
            Delayed entry: the time each item's observation began, when
            its failures before then were not recorded (a scalar for every
            item; one value per row, the same on every row of an item; or
            one value per item, in the sorted order of the item ids,
            ``np.unique(i)``, read per row when there are as many rows as
            items).
            The item is taken to be **as new at entry** -- virtual age 0 at
            ``tl``, as after an overhaul -- so its times count from there
            and its history before entry plays no part. That is exact for
            an item renewed at entry and an assumption otherwise; the
            fitted model's ``data`` hold the times from entry.
            A negative ``tl`` (an entry age below 0, almost always a
            data error on an age scale) is used as given, with a
            ``UserWarning``.

        Returns
        -------

        RenewalModel
            A fitted renewal model.

        Example
        -------

        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> import numpy as np
        >>>
        >>> x = np.array([1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2])
        >>> c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 , 1])
        >>> i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
        >>>
        >>> model = GeneralizedOneRenewal.fit(x, i, c=c)
        >>> model
        G1 Renewal SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : MLE
        Restoration Factor  : 0.3402789091696592
        Parameters          : Wald 95% intervals
                   estimate     se  lower 95%  upper 95%
            q        0.3403 0.1398    0.09251     0.6442
            alpha     1.412 0.2624     0.9805      2.032
            beta      3.55 0.8432      2.229      5.655
        Repair test: perfect repair (a renewal process) rejected: each time
              between failures is 1.34 times the one before (improvement) (LR
              tests, q = 0: p = 0.0148)
        """
        data = handle_xicn(x, i, c, n, tl=tl)
        return self._fit_from_recurrent_data(data, dist=dist, init=init)

    #: The old name of :meth:`from_params` (removed in v0.30).
    fit_from_parameters = RemovedName("use 'from_params'", "0.30")

    def from_params(
        self, params: ArrayLike, q: float, dist: Any = Weibull
    ) -> RenewalModel:
        """
        Fit the generalized renewal model from given parameters.

        Parameters
        ----------

        params : list
            A list of parameters for the survival analysis distribution.
        q : float
            Restoration factor used in the G1 renewal model.
        dist : object, optional
            A surpyval distribution object. Default is Weibull.

        Returns
        -------

        RenewalModel
            A fitted renewal model.

        Example
        -------

        >>> from surpyval import Weibull
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>>
        >>> model = GeneralizedOneRenewal.from_params(
        ...     [10, 2],
        ...     0.2,
        ...     dist=Weibull
        ... )
        >>> model
        G1 Renewal SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : given parameters (not fitted)
        Restoration Factor  : 0.2
        Parameters          :
             alpha: 10
              beta: 2
        Repair test         : not available (no data)
        """
        self._check_dist_eligible(dist)
        validate_restoration(q, "q", (-1, None), open_lower=True)
        model = dist.from_params(params)
        return self._make_model(model, q)


def _outside_open_bounds(params: np.ndarray, bounds: Any) -> bool:
    """Whether any parameter is on or beyond its (open) bound; ``None``
    marks an unbounded side."""
    for p, (lower, upper) in zip(params, bounds):
        if (lower is not None and not p > lower) or (
            upper is not None and not p < upper
        ):
            return True
    return False
