import operator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval import plotting
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.recurrent import diagnostics
from surpyval.recurrent.inference import (
    LikelihoodInferenceMixin,
    check_alpha_ci,
)
from surpyval.recurrent.serialisation import (
    intensity_dist_by_name,
    saved_dist,
)
from surpyval.recurrent.simulation import RecurrenceSimulationMixin
from surpyval.serialisation import (
    ARRAY,
    Field,
    Maximum,
    SerialisableMixin,
)
from surpyval.utils.linalg import delta_method_se, log_transformed_cb
from surpyval.utils.model_data import RecurrentData, event_data
from surpyval.utils.no_maximum import maximum_line
from surpyval.utils.recurrent_data import notes_text
from surpyval.utils.removed_names import removed_value
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import label_axes
from surpyval.utils.validation import (
    BOUNDS,
    alpha_ci_error,
    canonical_bound_method,
    check_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.ways_out import names_its_missing_bounds

from .counting_process import exact_bounds_of
from .growth_answers import GrowthAnswersMixin
from .next_failure_answers import NextFailureAnswersMixin
from .release_time import ReleaseTimeMixin

# The bound on 1 / f that a bound on f gives.
OPPOSITE_BOUND = {"two-sided": "two-sided", "lower": "upper", "upper": "lower"}

# How the model was obtained, as the repr reports it.
_FITTED_BY = {
    "MLE": "MLE",
    "MSE": "MSE (least squares on the MCF)",
    "from_params": "given parameters (not fitted)",
}


#: The bounds of ``iif_cb`` and ``mtbf_cb``: ``"exact"`` is Crow's, for a
#: ``CrowAMSAA`` model, and the chi-square (Garwood) one of an ``HPP``.
_RATE_METHODS = ("wald", "exact")

#: The ``dist.name`` of the models with exact bounds on their intensity.
HPP_NAME = "Homogeneous Poisson Process"


#: Why a recurrence model other than these has no exact bound.
EXACT_REFUSAL = (
    "exact bounds are built for a CrowAMSAA model (Crow's) and an HPP "
    "(chi-square), not for this model"
)


def refuse_crow(where: str, method: Any) -> None:
    """Refuse ``method="crow"`` (any case), the name ``"exact"`` had on a
    ``CrowAMSAA`` model's ``mtbf_cb`` and ``iif_cb`` until v0.34, naming
    ``"exact"``. Not called where there is no Crow bound: there it is
    refused as any unknown value is."""
    if isinstance(method, str):
        removed_value(
            where,
            "method",
            method.lower(),
            {"crow": "exact"},
            "0.34",
            same="the same bound, Crow's",
        )


#: What the printout says of a model whose likelihood has no highest point.
_NO_HIGHEST_POINT = (
    "\nMaximum             : local. With the time of the change unknown, the "
    "likelihood"
    "\n                      has no highest point here: it rises without "
    "limit for a"
    "\n                      burst just before a failure. These are the "
    "usual"
    "\n                      estimates, and nothing is wrong with your data."
)


@names_its_missing_bounds
class ParametricRecurrenceModel(
    ReleaseTimeMixin,
    GrowthAnswersMixin,
    NextFailureAnswersMixin,
    ParameterBoundsMixin,
    DiagnoseMixin,
    SerialisableMixin,
    RecurrenceSimulationMixin,
    LikelihoodInferenceMixin,
):
    """
    A class for holding the parameters, data, and useful methods for a
    fitted parametric recurrence model. This is the result of the ``fit`` calls
    from the counting distributions.

    When fitted by maximum likelihood the model also carries the likelihood-
    inference behaviour (``log_likelihood``, ``aic``, ``bic``,
    ``standard_errors``) from :class:`LikelihoodInferenceMixin`. Models built
    by ``from_params`` or fitted by ``how="MSE"`` carry no likelihood, so those
    methods raise.

    Example
    -------

    >>> from surpyval import Exponential
    >>> from surpyval.recurrent import HPP
    >>> import numpy as np
    >>> np.random.seed(1)
    >>> x = Exponential.random(10, 1e-3).cumsum()
    >>> model = HPP.fit(x)
    """

    # What the fit made of the data it was given (from a SurpyvalData:
    # how the terminal flags a were read), shown by the repr; empty
    # for a fit from arrays.
    notes: tuple = ()

    # Populated by the fitters; declared for the type checker.
    dist: Any
    params: "np.ndarray"
    bounds: tuple
    support: tuple
    name: str
    #: The fitted histories as a SurpyvalData with units i
    #: (``_event_data`` keeps what the fits work on).
    data = RecurrentData()
    mcf_hat: "np.ndarray"
    how: str
    res: Any
    #: For a ``ChangePoint`` model: the time of the change, ``tau``, and
    #: for an estimated one the profile it was read from.
    change_point: dict
    #: What a maximum-likelihood fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``), as its warnings say; ``"not
    #: applicable"`` for a least-squares fit or a model built from its
    #: parameters, ``"unknown"`` for one restored from a dict saved
    #: without it.
    maximum: str = "not applicable"
    #: The most the log-likelihood can be below its maximum, where that is
    #: proven: 0 for a closed form. ``None`` where it is not.
    maximum_gap: "float | None" = None
    #: Whether the likelihood is known to have no highest point
    #: (``no_maximum.state_of_checks``): some ``ChangePoint`` models with
    #: ``tau`` estimated.
    _no_highest_point: bool = False

    # -- serialisation -----------------------------------------------------

    @property
    def _bound_label(self) -> str:
        # The name a refusal of a bound gives this model: the process
        # it was fitted by (CrowAMSAA, HPP, ...).
        return type(self.dist).__name__.strip("_")

    _model_tag = "ParametricRecurrenceModel"
    _model_kind = "a recurrence model"
    _dict_notes = """
        The intensity model is stateless, so only its name and the fitted
        ``params`` are stored; the reloaded model reproduces
        ``cif``/``iif``/``mcf``/``inv_cif`` exactly. A maximum-likelihood
        fit's parameter covariance is stored too (``"covariance"``), so the
        reloaded model gives the same ``covariance()``,
        ``standard_errors()``, ``summary()``, ``param_cb`` and Wald bounds
        (``cif_cb``, ``iif_cb``, ``mtbf_cb``). The data and the likelihood
        are not stored: the likelihood, the information criteria, the
        diagnostics and Crow's exact bounds (``method="exact"``) need a
        refit, and say so.
    """
    _fields = (
        Field("dist", get=lambda model: saved_dist(model.dist)),
        Field("params", ARRAY),
        Field(
            "how",
            get=lambda model: getattr(model, "how", "from_params"),
            default="from_params",
        ),
        # What the Wald bounds need (null for a model with no likelihood);
        # optional on reading.
        Field(
            "covariance",
            get=lambda model: model._covariance_entry(),
            restore=lambda model, d: model._restore_covariance(
                d, model.params
            ),
        ),
        Maximum(),
        Field(
            "no_highest_point",
            attr="_no_highest_point",
            get=lambda model: model._no_highest_point or None,
            optional=True,
        ),
        # An intensity model on another clock (EffortClock, ChangePoint) is
        # not stateless: its model's name, and the effort or the time of the
        # change.
        Field(
            "clock",
            get=lambda model: (
                model.dist.to_spec()
                if hasattr(model.dist, "to_spec")
                and hasattr(model.dist, "base")
                else None
            ),
            optional=True,
        ),
    )

    @classmethod
    def _from_fields(
        cls, values: dict[str, Any]
    ) -> "ParametricRecurrenceModel":
        out = cls()
        name, clock = values.pop("dist"), values.pop("clock", None)
        if clock is not None:
            from surpyval.recurrent.parametric.clocks import clock_from_spec

            out.dist = clock_from_spec(clock)
            if "tau" in clock:
                out.change_point = {"tau": out.dist.tau}
        else:
            out.dist = intensity_dist_by_name(name)
            if out.dist.name == HPP_NAME:
                # which HPP's fit sets on its model as well
                out.bounds = out.dist.bounds
                out.support = out.dist.support
                out.name = out.dist.name
        return out

    def _parameter_names(self) -> list:
        return list(self.dist.parameter_names)

    def _parameter_bounds(self) -> list:
        return list(self.dist.bounds)

    def __repr__(self) -> str:
        param_string = "\n".join(
            [
                f"{name:>10}" + ": " + str(p)
                for p, name in zip(self.params, self.dist.parameter_names)
            ]
        )
        return (
            "Parametric Recurrence SurPyval Model"
            + "\n=================================="
            + f"\nProcess             : {self.dist.name}"
            + getattr(self.dist, "_printed_note", "")
            + "\nFitted by           : "
            + _FITTED_BY.get(getattr(self, "how", "MLE"), "MLE")
            + "\nParameters          :\n"
            + param_string
            + (_NO_HIGHEST_POINT if self._no_highest_point else "")
            + maximum_line(self)
            + notes_text(self)
        )

    # Simulation uses the shared conditional inverse-CIF sampler and the
    # CoxLewis post-processing from RecurrenceSimulationMixin; this model is
    # unconditional, so it needs no extra cif args (_cif_args defaults to ()).

    @keeps_query_shape
    def cif(self, x: ArrayLike) -> np.ndarray:
        """
        Compute the cumulative incidence function (CIF) based on the fitted
        model. No need to pass parameters as it uses the parameters of the
        fitted model.

        Parameters
        ----------

        x: array_like
            Values at which to compute the CIF.

        Returns
        -------

        array_like
            Computed cumulative intensity function values.
        """
        x = np.array(x)
        return self.dist.cif(x, *self.params)

    # Narrows the mixin mcf (no simulation arguments): the fitted
    # model evaluates its own CIF directly.
    def mcf(self, x: ArrayLike) -> np.ndarray:
        """
        The mean cumulative function (MCF). For these counting processes the
        MCF equals the cumulative intensity, so this is a closed-form alias for
        :meth:`cif` (overriding the simulation-based estimate in the mixin).

        Parameters
        ----------

        x: array_like
            Values at which to compute the MCF.

        Returns
        -------

        array_like
            The MCF evaluated at ``x``.
        """
        return self.cif(x)

    @keeps_query_shape
    def iif(self, x: ArrayLike) -> np.ndarray:
        """
        Compute the intensity function based on the fitted model. No need to
        pass parameters as it uses the parameters of the fitted model.

        Parameters
        ----------

        x: array_like
            Values at which to compute the intensity.

        Returns
        -------

        array_like
            Computed instantaneous intensity functions values.
        """
        x = np.array(x)
        return self.dist.iif(x, *self.params)

    @keeps_query_shape
    def inv_cif(self, x: ArrayLike) -> np.ndarray:
        """
        The inverse of the cumulative intensity function: the time by which
        ``x`` events are expected.

        Parameters
        ----------

        x: array_like
            Expected numbers of events.

        Returns
        -------

        array_like
            The times at which the cumulative intensity reaches ``x``.
        """
        x = np.array(x)
        if hasattr(self.dist, "inv_cif"):
            return self.dist.inv_cif(x, *self.params)
        else:
            raise ValueError(f"Inverse cif undefined for {self.dist.name}")

    # -- the next event from a time t (minimal repair) ----------------------

    def _ages(self, age: "ArrayLike | None") -> np.ndarray:
        """The units' times now: ``age``, or the end of each fitted item's
        observation (in the order of its labels)."""
        if age is None:
            self._check_has_data("Prediction for the fitted items")
            item = np.asarray(event_data(self).i)
            x = np.asarray(event_data(self).x, dtype=float)
            x = x.reshape(item.size, -1).max(axis=1)
            # Each item's largest time, in the order of its sorted labels
            # (a maximum, so the same whatever order it is taken in).
            _, inverse = np.unique(item, return_inverse=True)
            ages = np.full(inverse.max() + 1, -np.inf)
            np.maximum.at(ages, inverse.reshape(-1), x)
            return ages
        now = np.atleast_1d(np.asarray(age, dtype=float)).reshape(-1)
        if not np.all(np.isfinite(now)) or np.any(now < 0):
            raise ValueError(
                "age must be finite times of at least 0 (each unit's time "
                "since new); got {}".format(
                    now[~(np.isfinite(now) & (now >= 0))][:5]
                )
            )
        return now

    @staticmethod
    def _ahead(x: ArrayLike) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        if not np.all(values[~np.isnan(values)] >= 0):
            raise ValueError(
                "x is time ahead of now, so it cannot be negative; got "
                "{}".format(values[values < 0][:5])
            )
        return values

    def next_failure_sf(
        self, x: ArrayLike, age: "ArrayLike | None" = None
    ) -> np.ndarray:
        """
        The chance that each unit runs a further ``x`` from its age
        without an event: the survival function of the time to its next
        event, :math:`\\exp(-[\\Lambda(t + x) - \\Lambda(t)])`.

        Each event of these processes is a minimal repair, so the time to
        the next one depends only on the time now :math:`t`, not on the
        events before it. The names and arguments are those of
        ``RenewalModel.next_failure_sf``, so either kind of model can be
        stepped forward the same way.

        Parameters
        ----------
        x : array_like
            Times ahead of now (at least 0).
        age : array_like, optional
            Each unit's time now (since new). By default the units are the
            fitted data's items, each at the end of its observation.

        Returns
        -------
        numpy.ndarray
            ``(units, len(x))``, one row per unit; ``(units,)`` for a
            scalar ``x``.

        Examples
        --------
        A Crow-AMSAA process with :math:`\\Lambda(t) = (t / 10)^{1.5}`:
        the chance of no event between 10 and 20 is
        :math:`e^{-(2^{1.5} - 1)}`:

        >>> from surpyval.recurrent import CrowAMSAA
        >>> model = CrowAMSAA.from_params([10, 1.5])
        >>> model.next_failure_sf(10.0, age=[0.0, 10.0]).round(4)
        array([0.3679, 0.1607])
        """
        values = self._ahead(x)
        now = self._ages(age)[:, None]
        flat = np.atleast_1d(values).reshape(-1)[None, :]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            gained = np.asarray(
                self.cif(now + flat), dtype=float
            ) - np.asarray(self.cif(now + 0.0 * flat), dtype=float)
            out = np.exp(-gained)
        return out[:, 0] if values.ndim == 0 else out

    def next_failure_hf(
        self, x: ArrayLike, age: "ArrayLike | None" = None
    ) -> np.ndarray:
        """
        Each unit's intensity a further ``x`` from its age, :math:`\\lambda(t
        + x)`: the hazard function of the time to its next event. See
        :meth:`next_failure_sf` for the arguments and the shape of the
        result.

        Examples
        --------
        >>> from surpyval.recurrent import HPP
        >>> HPP.from_params([0.1]).next_failure_hf(5.0, age=[0.0, 50.0])
        array([0.1, 0.1])
        """
        values = self._ahead(x)
        now = self._ages(age)[:, None]
        flat = np.atleast_1d(values).reshape(-1)[None, :]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out = np.broadcast_to(
                np.asarray(self.iif(now + flat), dtype=float),
                (now.shape[0], flat.shape[1]),
            )
        return out[:, 0] if values.ndim == 0 else out

    def next_failure_qf(
        self, p: ArrayLike, age: "ArrayLike | None" = None
    ) -> np.ndarray:
        """
        The time ahead of each unit's age by which it has its next event
        with probability ``p``: the quantile function of the time to its
        next event, :math:`\\Lambda^{-1}(\\Lambda(t) - \\log(1 - p)) - t`,
        the inverse of :meth:`next_failure_sf`. Found from the
        cumulative intensity, the time is exact to about the double's
        rounding of the age :math:`t` (an absolute error near
        :math:`10^{-16} t`), which a tiny gap after a long life carries.

        Parameters
        ----------
        p : array_like
            Probabilities in [0, 1]. ``p = 0`` gives 0 and ``p = 1``
            ``inf``; a value outside [0, 1] gives ``nan``, with a
            warning. Where the cumulative intensity is bounded (a falling
            Cox-Lewis intensity) a ``p`` it never reaches gives ``inf``:
            the unit may never have another event.
        age : array_like, optional
            Each unit's time now (since new). By default the units are the
            fitted data's items, each at the end of its observation.

        Returns
        -------
        numpy.ndarray
            ``(units, len(p))``, one row per unit; ``(units,)`` for a
            scalar ``p``.

        Examples
        --------
        For a homogeneous Poisson process the time to the next event is
        exponential whatever the age, :math:`-\\log(1 - p) / \\lambda`:

        >>> from surpyval.recurrent import HPP
        >>> HPP.from_params([0.1]).next_failure_qf(0.5, age=[0.0, 50.0])
        array([6.93147181, 6.93147181])
        """
        values = np.asarray(p, dtype=float)
        outside = warn_outside_unit_interval(values, "next_failure_qf")
        now = self._ages(age)
        flat = np.where(outside, np.nan, values).reshape(-1)
        out = self._next_gaps(now, flat[None, :])
        return out[:, 0] if values.ndim == 0 else out

    def next_failure_random(
        self,
        size: int,
        age: "ArrayLike | None" = None,
        *,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Draw each unit's time to its next event, ahead of its age:
        ``size`` draws per unit, each :meth:`next_failure_qf` at one
        uniform ``u`` (the uniforms fill the result row by row), i.e.
        :math:`\\Lambda^{-1}(\\Lambda(t) - \\log(1 - u)) - t`.

        Each event is a minimal repair, so a unit's next age is its age
        plus the draw: stepping ``age`` forward this way reproduces
        :meth:`time_terminated_simulation` in distribution.

        Parameters
        ----------
        size : int
            The number of draws for each unit.
        age : array_like, optional
            Each unit's time now (since new). By default the units are the
            fitted data's items, each at the end of its observation.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a reproducible draw (keyword only); by
            default one seeded from numpy's global stream, so
            ``np.random.seed`` makes the draw reproducible.

        Returns
        -------
        numpy.ndarray
            ``(units, size)``: one row per unit.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> model = CrowAMSAA.from_params([10, 1.5])
        >>> model.next_failure_random(3, age=[0.0, 100.0],
        ...                           random_state=1).round(3)
        array([[ 8.011, 20.824,  2.894],
               [ 6.165,  0.786,  1.157]])
        """
        try:
            count = operator.index(size)
        except TypeError:
            count = -1
        if count < 0:
            raise ValueError(
                "size is the number of draws for each unit, a whole number "
                f"of at least 0; got {size!r}"
            )
        now = self._ages(age)
        u = as_generator(random_state).random((now.size, count))
        return self._next_gaps(now, u)

    def _next_gaps(self, now: np.ndarray, p: np.ndarray) -> np.ndarray:
        """``(units, m)``: the quantiles ``p`` (broadcast to that shape)
        of the time to each unit's next event from the times ``now``."""
        p = np.broadcast_to(
            np.asarray(p, dtype=float), (now.size, np.shape(p)[1])
        )
        t = np.broadcast_to(now[:, None], p.shape)
        out = np.full(p.shape, np.nan)
        out[p == 0] = 0.0
        out[p == 1] = np.inf
        inside = (p > 0) & (p < 1)
        if inside.any():
            t_in = t[inside]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                target = np.asarray(self.cif(t_in), dtype=float) - np.log1p(
                    -p[inside]
                )
                reached = np.asarray(self.inv_cif(target), dtype=float)
            out[inside] = np.maximum(reached - t_in, 0.0)
        return out

    # -- with_params ---------------------------------------------------------

    @property
    def covariance_names(self) -> list[str]:
        """
        The names of the rows (and columns) of :meth:`covariance`, in its
        order, which :meth:`with_params` takes: the process's parameters,
        ``parameter_names``.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> CrowAMSAA.from_params([10, 1.5]).covariance_names
        ['alpha', 'beta']
        """
        return list(self.parameter_names)

    def _estimates(self) -> np.ndarray:
        """The parameters in the order of :attr:`covariance_names`."""
        return np.asarray(self.params, dtype=float)

    def with_params(self, params: ArrayLike) -> "ParametricRecurrenceModel":
        """
        The same process (and unit) at other parameters, as its
        ``from_params`` builds it: for drawing a fit's parameters from
        its covariance and carrying them into a prediction or
        simulation, say.

        Parameters
        ----------
        params : array_like
            A flat vector in the order of :attr:`covariance_names`, as a
            draw from :meth:`covariance` comes. A value outside the
            parameter's range (a negative Crow-AMSAA ``beta``) is
            refused.

        Returns
        -------
        ParametricRecurrenceModel
            A model built from parameters: no data, covariance or fitted
            likelihood, so data-based methods (bounds, diagnostics,
            prediction for the fitted items) are not available on it. A
            model fitted with weights becomes the plain process at these
            parameters.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> model = CrowAMSAA.from_params([10, 1.5])
        >>> model.with_params([20, 1.5]).cif([20, 40])
        array([1.        , 2.82842712])
        """
        names = self.covariance_names
        values = np.asarray(params, dtype=float)
        if values.shape != (len(names),):
            raise ValueError(
                "params must be a flat vector of {} values in the order "
                "of covariance_names {}; got shape {}".format(
                    len(names), names, np.shape(params)
                )
            )
        for name, value, (lo, hi) in zip(names, values, self.dist.bounds):
            if (
                not np.isfinite(value)
                or (lo is not None and value <= lo)
                or (hi is not None and value >= hi)
            ):
                raise ValueError(
                    f"{name} = {value:g} is outside its range "
                    f"({lo}, {hi}) for the {self.dist.name} process"
                )
        out = self.dist.from_params(values)
        unit = getattr(self, "unit", None)
        if unit is not None:
            out.unit = unit
        return out

    def residuals(self, kind: str = "cumulative_hazard") -> np.ndarray:
        """
        Residual diagnostics for the fitted model, from the time-rescaling
        theorem.

        Parameters
        ----------

        kind: {'cumulative_hazard', 'pit', 'martingale'}, optional
            ``'cumulative_hazard'`` returns the rescaled interarrival times
            ``cif(t_k) - cif(t_{k-1})`` of every observed event (pooled
            across items); see below for how far they are iid Exp(1).
            ``'pit'`` applies the probability integral transform
            ``1 - exp(-e)`` to those residuals (U(0, 1) under the same
            conditions).
            ``'martingale'`` returns one residual per (sorted-unique) item:
            its observed event count minus the count the model expects over
            its observation window; positive values mean the item saw more
            events than predicted.

            Only complete gaps (event to event) are returned. When an
            item's observation ends at a window close rather than at an
            event, its final gap is censored and left out, and that
            selection makes the returned residuals smaller than Exp(1) on
            average -- noticeably so with few events per item (a mean
            near 0.66 with about three events per item). So they are
            exactly iid Exp(1) only for failure-truncated items; otherwise
            read a Q-Q plot against Exp(1) with this downward bias in
            mind, or use ``cramer_von_mises``, which conditions on each
            item's window correctly.

        Returns
        -------

        numpy array
            The residuals.
        """
        self._check_has_data("residuals")
        return diagnostics.intensity_residuals(
            event_data(self), self.cif, kind
        )

    def trend_test(
        self,
        test: str = "laplace",
        alternative: str = "two-sided",
        *,
        alpha_ci: float = 0.05,
    ) -> Any:
        """
        Run a trend test on the data this model was fitted to.

        This is a convenience wrapper around the standalone tests in
        ``surpyval.recurrent.tests`` -- the null hypothesis is that the
        events follow a *homogeneous* Poisson process (no trend), so it
        checks whether the data warranted a time-varying intensity at all.
        The model's parameters play no part in the statistic.
        Each item is tested on its own observation window, from its entry
        (``tl``; 0 without one) to its close, so data with delayed entry is
        tested as it was fitted.

        Parameters
        ----------

        test: {'laplace', 'mil_hdbk_189c'}, optional
            The trend test to run. Default is 'laplace'.
        alternative: {'two-sided', 'increasing', 'decreasing'}, optional
            The alternative hypothesis. Default is 'two-sided'.
        alpha_ci: float, optional
            The significance level at which the result's ``trend`` is
            judged (default 0.05, keyword only): a trend is named only when
            ``p_value < alpha_ci``.

        Returns
        -------

        TrendTestResult
            The test result, carrying the statistic, p-value, the
            direction of the statistic and the trend concluded at
            ``alpha_ci``.
        """
        self._check_has_data("trend_test")
        return diagnostics.trend_test(
            event_data(self),
            test=test,
            alternative=alternative,
            alpha_ci=alpha_ci,
        )

    def cramer_von_mises(
        self, n_boot: int = 1000, random_state: "int | None" = None
    ) -> Any:
        """
        Cramer-von Mises goodness-of-fit test of the fitted intensity.

        Conditional on the number of events an item shows in its
        observation window, the transformed times ``[cif(t) - cif(entry)] /
        [cif(close) - cif(entry)]`` are iid U(0, 1) when the fitted
        intensity is the true one; the Cramer-von Mises statistic measures
        their departure from uniformity (for the power-law process this is
        the construction behind Crow's goodness-of-fit test). Because the
        parameters were estimated from the same data, the p-value is
        computed by a parametric bootstrap: data is simulated from the
        fitted model over the same observation windows, refitted, and the
        statistic recomputed. Failure-truncated items (no explicit window
        close) are approximated in the bootstrap by a window fixed at their
        last observed event.

        Parameters
        ----------

        n_boot: int, optional
            Number of bootstrap replicates for the p-value. Default is 1000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible p-value.

        Returns
        -------

        GoodnessOfFitResult
            The observed statistic and its bootstrap p-value.
        """
        # Data first: a restored or from_params model has neither data nor
        # likelihood, and the missing data is the more useful message; an
        # MSE fit has data but no likelihood to refit by.
        self._check_has_data("cramer_von_mises")
        self._check_fitted()
        return diagnostics.cramer_von_mises(
            self, n_boot=n_boot, random_state=random_state
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the fitted CIF at ``x``.

        By the delta method (the default): the variance of the fitted CIF
        is propagated from the parameter covariance (the inverse observed
        information) through the CIF's gradient, and the bounds are
        computed on the log scale -- the same construction as the default
        (``bound_type="log"``) bounds on the nonparametric MCF -- so they
        cannot go negative.

        Parameters
        ----------

        x: array_like
            Values at which to compute the confidence bounds.
        alpha_ci: float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound: {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            One of ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'``,
            ``'parametric_bootstrap'`` and ``'exact'``.
            The kind of bound. ``'wald'`` (the default) is the
            delta-method (normal-approximation) interval described above.
            ``'lr'``: the extreme of the CIF over the likelihood-ratio
            region of the parameters, the values whose likelihood is
            within half the chi-squared(1) quantile of the maximum (Cox
            and Hinkley 1974, section 9.3; Meeker and Escobar 1998,
            section 8.3). ``'bootstrap'`` and ``'bca'``: the percentile
            and BCa intervals of the CIF of the model refitted to
            resamples of the systems (see :meth:`param_cb`); refused for
            one system. ``'parametric_bootstrap'``: the percentile
            interval of the CIF of the model refitted to data simulated
            from the fit (see :meth:`param_cb`); one system has it, and it
            is conditional on the model. ``'exact'``, for an ``HPP`` only,
            is ``x`` times the bounds of its rate (see :meth:`iif_cb`).
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------

        numpy array
            The confidence bounds on the CIF.
        """
        check_alpha_ci(alpha_ci)
        if self._is_hpp_exact("cif_cb", method):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return self._hpp_exact_cb(
                lambda rate: rate * x, alpha_ci, bound, "cif_cb"
            )
        self._check_inference()
        method = self._bound_kind("cif_cb", method, self._param_cb_methods())
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if method == "lr":
            # (the cumulative intensity is 0 at 0 for every parameter)
            from . import _bounds

            return _bounds.lr_function_cb(
                self,
                lambda t, params: self.dist.cif(t, *params),
                x.reshape(-1),
                alpha_ci,
                bound,
                zero=lambda at: at == 0,
            )
        if method != "wald":
            return self._function_cb(
                lambda t, params: self.dist.cif(t, *params),
                x,
                alpha_ci,
                bound,
                method,
                n_boot,
                random_state,
            )
        se = delta_method_se(
            lambda params: self.dist.cif(x, *params),
            self._mle,
            self.covariance(),
            scale_free=True,
        )
        return log_transformed_cb(self.cif(x), se, alpha_ci, bound)

    @keeps_query_shape
    def mtbf(self, x: ArrayLike) -> np.ndarray:
        """
        The instantaneous mean time between failures at ``x``,
        ``1 / iif(x)``: the MTBF the process would show from ``x`` on if
        it stopped changing there. At the end of a reliability growth test
        this is the *demonstrated* MTBF. With several items it is the MTBF
        of one item.

        Parameters
        ----------

        x: array_like
            Values at which to compute the MTBF.

        Returns
        -------

        array_like
            The instantaneous MTBF.

        Examples
        --------

        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
        >>> c = [0] * 10 + [1]
        >>> model = CrowAMSAA.fit(x, c=c)
        >>> round(float(model.mtbf(2000.0)), 1)
        300.0
        """
        x = np.array(x)
        with np.errstate(divide="ignore"):
            return 1.0 / self.dist.iif(x, *self.params)

    @keeps_query_shape
    @wald_needs_a_maximum
    def iif_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the fitted intensity (``iif``) at ``x``.

        Parameters
        ----------

        x: array_like
            Values at which to compute the confidence bounds.
        alpha_ci: float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound: {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            One of ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'``,
            ``'parametric_bootstrap'`` and ``'exact'``.
            ``"wald"`` (default): the delta method on the log of the
            intensity, from the parameter covariance (the inverse observed
            information), as :meth:`cif_cb`; it cannot go negative.
            ``"lr"``, ``"bootstrap"``, ``"bca"`` and
            ``"parametric_bootstrap"``: as :meth:`cif_cb`'s, of the
            intensity. ``"exact"``: Crow's (1982) exact bounds, for
            a ``CrowAMSAA`` model at the end of its test only; the
            reciprocals of the :meth:`mtbf_cb` bounds (see there). For an
            ``HPP``,
            whose intensity is its rate at every ``x``, ``"exact"`` is the
            rate's exact interval from its ``N`` events in the total time
            ``T`` the items were observed: Garwood's (1936),
            ``chi2_a(2N) / 2T`` to ``chi2_(1-a)(2N + 2) / 2T`` (0 below
            for ``N = 0``), for a time-terminated test (every item's
            window closed by a ``c = 1`` row); ``chi2_a(2N) / 2T`` to
            ``chi2_(1-a)(2N) / 2T`` for a failure-terminated one (every
            item observed to its last event). Its coverage is at least
            the level (Garwood's, a discrete count's) or exactly it. A mix
            of the two designs, or interval or left censored counts, has
            none, and ``"exact"`` raises.
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------

        numpy array
            The confidence bounds on the intensity.

        Examples
        --------

        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
        >>> c = [0] * 10 + [1]
        >>> model = CrowAMSAA.fit(x, c=c)
        >>> model.iif_cb(2000.0, alpha_ci=0.2).round(5)
        array([0.00188, 0.00591])
        """
        method = self._rate_method("iif_cb", method)
        check_option("bound", bound, BOUNDS)
        check_alpha_ci(alpha_ci)
        warn_past_tested(alpha_ci, method)
        if method == "exact" and exact_bounds_of(self.dist) == "HPP":
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return self._hpp_exact_cb(
                lambda rate: rate * np.ones_like(x), alpha_ci, bound, "iif_cb"
            )
        if method == "exact":
            return self._reciprocal_cb(
                self._crow_mtbf_cb(x, alpha_ci, OPPOSITE_BOUND[bound]), bound
            )
        self._check_inference()
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if method != "wald":
            return self._function_cb(
                lambda t, params: self.dist.iif(t, *params),
                x,
                alpha_ci,
                bound,
                method,
                n_boot,
                random_state,
            )
        se = delta_method_se(
            lambda params: self.dist.iif(x, *params),
            self._mle,
            self.covariance(),
            scale_free=True,
        )
        return log_transformed_cb(self.iif(x), se, alpha_ci, bound)

    @keeps_query_shape
    @wald_needs_a_maximum
    def mtbf_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the instantaneous MTBF (:meth:`mtbf`) at
        ``x``. A lower bound on the MTBF is the reciprocal of an upper
        bound on the intensity, and the other way round; this method does
        the flipping, so ``bound="lower"`` is a lower bound on the MTBF.

        The deliverable of a reliability growth test is usually the lower
        bound on the *demonstrated* MTBF, ``mtbf_cb(T, bound="lower",
        method="exact")`` at the end of the test ``T``, compared with the
        requirement.

        Parameters
        ----------

        x: array_like
            Values at which to compute the confidence bounds. With
            ``method="exact"`` every value must be the end of the test.
        alpha_ci: float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound: {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            One of ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'``,
            ``'parametric_bootstrap'`` and ``'exact'``.
            ``"wald"`` (default): the reciprocals of the delta-method
            bounds of :meth:`iif_cb`, for any model and any ``x``;
            ``"lr"``, ``"bootstrap"``, ``"bca"`` and
            ``"parametric_bootstrap"`` are the reciprocals of
            :meth:`iif_cb`'s by the same method (each is unchanged by a
            monotone map of the quantity).

            ``"exact"``: the exact bounds of Crow (1982), which
            MIL-HDBK-189C tabulates, for a ``CrowAMSAA`` model fitted by
            maximum likelihood, at the end of the test only: ``M_hat * L``
            and ``M_hat * U``, with coefficients that depend only on the
            number of failures ``N`` and the level. Two designs have them:

            - *time terminated*: every item observed from 0 to the same
              time ``T`` (each ends in a ``c = 1`` row at ``T``, or the
              data are truncated at ``T``), with ``N >= 1`` failures in
              all. The bounds invert the test of the MTBF conditional on
              the sufficient statistic of the shape, so they are exact in
              the sense of a discrete test: they hold at least their
              level (with few failures, a lower bound at 90% covers about
              92% to 97% of the time). With ``N = 1`` the upper bound is
              infinite.
            - *failure terminated*: one item, observed to its ``N``-th
              failure (``N >= 2``) with no ``c = 1`` row. Then
              ``M_hat / M`` is a pivot (the product of independent
              Gamma(N) and Gamma(N - 1) variables over ``N^2``) and the
              bounds hold their level exactly.

            Other data (delayed entry, different end times, interval or
            left censoring, several failure-terminated items) have no
            exact bound, and ``"exact"`` raises; use ``"wald"``.

            For an ``HPP``, ``"exact"`` is the reciprocal of the exact
            bounds of its rate, at any ``x`` (see :meth:`iif_cb`).
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------

        numpy array
            The confidence bounds on the instantaneous MTBF.

        References
        ----------

        Crow, L. H. (1982), "Confidence interval procedures for the Weibull
        process with applications to reliability growth", Technometrics
        24(1), 67-72.

        MIL-HDBK-189C (2011), "Reliability Growth Management", Section 5.

        Examples
        --------

        A growth test of one prototype, stopped at 2000 hours. The 80%
        lower bound on the demonstrated MTBF, against a requirement of
        150 hours:

        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
        >>> c = [0] * 10 + [1]
        >>> model = CrowAMSAA.fit(x, c=c)
        >>> lower = model.mtbf_cb(2000.0, alpha_ci=0.2, bound="lower",
        ...                       method="exact")
        >>> round(float(lower), 1)
        196.9
        >>> round(float(model.mtbf_cb(2000.0, alpha_ci=0.2, bound="lower")), 1)
        205.9
        """
        method = self._rate_method("mtbf_cb", method)
        check_option("bound", bound, BOUNDS)
        check_alpha_ci(alpha_ci)
        warn_past_tested(alpha_ci, method)
        if method == "exact" and exact_bounds_of(self.dist) == "HPP":
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return self._hpp_exact_cb(
                lambda rate: np.ones_like(x) / rate,
                alpha_ci,
                bound,
                "mtbf_cb",
                rising=False,
            )
        if method == "exact":
            return self._crow_mtbf_cb(x, alpha_ci, bound)
        from surpyval._likelihood_ratio.check import bound_as_asked

        # (a warning names the side asked for on the MTBF)
        with bound_as_asked(bound):
            cb = self.iif_cb(
                x,
                alpha_ci,
                OPPOSITE_BOUND[bound],
                method,
                n_boot=n_boot,
                random_state=random_state,
            )
        return self._reciprocal_cb(cb, bound)

    def _rate_method(self, name: str, method: Any) -> str:
        """The ``method`` of ``iif_cb`` or ``mtbf_cb`` (``name``), checked:
        ``"wald"``, or ``"exact"`` for a ``CrowAMSAA`` model or an
        ``HPP``."""
        offered: tuple[str, ...] = ("wald",)
        if exact_bounds_of(self.dist) == "CrowAMSAA":
            offered = _RATE_METHODS
            refuse_crow(f"{self._bound_label}.{name}", method)
        elif exact_bounds_of(self.dist) == "HPP":
            offered = _RATE_METHODS
        if canonical_bound_method(method, offered) != "exact":
            # (so that the method a refusal names is one this model has)
            self._check_inference()
        return self._bound_kind(name, method, offered)

    def _bound_kind(
        self, name: str, method: Any, base: tuple[str, ...]
    ) -> str:
        """The ``method`` of the bound method ``name``, checked: the
        kinds of ``base`` (``"wald"``, and ``"exact"`` where the model has
        one), the likelihood ratio, and the case bootstrap over the
        systems (``"bootstrap"``, ``"bca"``), which one system refuses
        (D2)."""
        from surpyval.utils.model_data import event_data

        from ._bounds import (
            ONE_SYSTEM,
            ONE_SYSTEM_BCA,
            ONE_SYSTEM_FIX,
            one_system,
        )

        one = (
            self.how == "MLE"
            and event_data(self) is not None
            and one_system(self)
        )
        resampled = ("bootstrap", "bca", "parametric_bootstrap")
        asked = canonical_bound_method(method, base + ("lr",) + resampled)
        if asked in ("lr", "parametric_bootstrap") or (
            not one and asked in ("bootstrap", "bca")
        ):
            # The likelihood or the data, which a model restored from a
            # dict does not keep: refused, saying to refit
            self._check_fitted()
        simulated = self._parametric_bootstrap_refusal()
        offered = (
            base
            + ("lr",)
            + (() if one else ("bootstrap", "bca"))
            + (("parametric_bootstrap",) if simulated is None else ())
        )
        refusals: dict[str, Any] = {}
        if "exact" not in base:
            refusals["exact"] = EXACT_REFUSAL
        if one:
            fix = ONE_SYSTEM_FIX if simulated is None else ONE_SYSTEM[1]
            refusals["bootstrap"] = (ONE_SYSTEM[0], fix)
            refusals["bca"] = (ONE_SYSTEM_BCA[0], fix)
        if simulated is not None:
            refusals["parametric_bootstrap"] = simulated
        return check_bound_method(self, name, method, offered, **refusals)

    def _lr_instead(self) -> str | None:
        """What a likelihood-ratio bound's warning says to use on this
        fit: the resampled bounds ``_bound_kind`` offers it (the
        parametric bootstrap where it can simulate the data again, and
        the case bootstrap over the systems where there are several);
        ``None`` where it offers neither."""
        from surpyval.utils.model_data import event_data

        from ._bounds import one_system

        one = (
            self.how == "MLE"
            and event_data(self) is not None
            and one_system(self)
        )
        methods = []
        if self._parametric_bootstrap_refusal() is None:
            methods.append("method='parametric_bootstrap'")
        if not one:
            methods.append("method='bootstrap'")
        if not methods:
            return None
        return "Use " + " or ".join(methods)

    def _parametric_bootstrap_refusal(self) -> Any:
        """Why the parametric bootstrap is not offered (a fit not by
        maximum likelihood, or data it cannot simulate again), with what
        to use; ``None`` where it is."""
        from surpyval.recurrent import diagnostics
        from surpyval.utils.model_data import event_data

        if self.how != "MLE":
            return (
                "it refits the model by maximum likelihood to data "
                f"simulated from the fit, and this one was fitted by "
                f"how={self.how!r}",
                "method='wald'",
            )
        data = event_data(self)
        if data is None:
            # (the fitted-data refusal of _check_fitted says it first)
            return None
        if np.any(np.isfinite(np.asarray(data.tr, dtype=float))):
            return (
                "it simulates each window again as the data recorded it, "
                "and right-truncated data are a selection of the systems "
                "that the simulation would have to repeat",
                "method='wald' or method='lr'",
            )
        try:
            diagnostics.validate_diagnostic_data(data, "It")
        except ValueError as err:
            return (
                "it simulates the data again event by event, and "
                + str(err)[0].lower()
                + str(err)[1:].rstrip("."),
                "method='wald' or method='lr'",
            )
        return None

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches,
        which are rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_region_kept", None)
        return state

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound (``utils.wald_maximum``), where the
        model has the data for it. (A Cox-Lewis rate that has run off has
        been seen to give none.)"""
        answers = not str(self.dist.name).startswith("Cox-Lewis")
        return "method='lr'" if answers and hasattr(self, "_neg_ll") else ""

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bound(s) on a fitted parameter.

        Parameters
        ----------

        name : str
            The parameter to bound; one of :attr:`parameter_names`.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : str, optional
            One of ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'``,
            ``'parametric_bootstrap'`` and ``'exact'``.
            ``"wald"`` (the default): the delta method, from the observed
            information, on the log scale of a positive parameter (so the
            bounds stay in its range).

            ``"lr"``: the profile-likelihood interval, the values whose
            likelihood maximised over the other parameters is within the
            chi-squared(1) quantile of the maximum (Cox and Hinkley 1974,
            section 9.3; Rigdon and Basu 2000, section 5.3); where the
            profile stays inside the quantile to the end of the
            parameter's range, the bound is that end.

            ``"bootstrap"``: the percentile interval of the parameter
            refitted to resamples of the systems, each drawn with all its
            failures (Cook and Lawless 2007, section 3.6); ``"bca"``: the
            BCa interval of the same refits, with the acceleration from
            the jackknife over the systems. One system has no case
            bootstrap: its failures are one series, with no independent
            units to resample, and both are refused.

            ``"parametric_bootstrap"``: the percentile interval of the
            parameter refitted to data simulated from the fit (Efron and
            Tibshirani 1993, section 6.5; Davison and Hinkley 1997,
            section 2.2), each system's window as the data recorded it:
            to its closing time (a ``c = 1`` row), its count Poisson, or
            to its last failure, the same number of failures. It needs no
            independent units, so one system has it, and it is
            conditional on the model: on the fitted family being the one
            that made the data, and on the observation as recorded. It
            needs exact event times (interval or left censored counts,
            and right truncation, refuse it), and a fit by maximum
            likelihood.

            ``"exact"``: for an ``HPP`` only, the rate's exact interval
            (see :meth:`iif_cb`).

            A ``ChangePoint`` whose ``tau`` was estimated (from one
            system, which has no bootstrap) holds it at its estimate in
            every bound, the likelihood ratio too: the estimate of a
            change point
            converges at rate ``n``, faster than the others' root ``n``,
            so their limits are those with ``tau`` known (Hinkley 1970;
            Csörgő and Horváth 1997, ch. 1). The bounds do not reflect
            ``tau``'s own uncertainty; :func:`change_point_cb` bounds it.
        n_boot : int, optional
            The bootstrap's refits (``"bootstrap"``, ``"bca"`` and
            ``"parametric_bootstrap"`` only). Default 1000.
        random_state : optional
            The bootstrap's seed (see the conventions on seeds).

        Returns
        -------

        numpy array
            The confidence bound(s) on the parameter.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
        >>> c = [0] * 10 + [1]
        >>> model = CrowAMSAA.fit(x, c=c)
        >>> model.param_cb("beta").round(3)
        array([0.359, 1.239])
        >>> model.param_cb("beta", method="lr").round(3)
        array([0.334, 1.169])
        """
        check_alpha_ci(alpha_ci)
        if self._is_hpp_exact("param_cb", method):
            return super().param_cb(name, alpha_ci, bound, method)
        self._check_inference()
        method = self._bound_kind("param_cb", method, self._param_cb_methods())
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        warn_past_tested(alpha_ci, method)
        if method == "wald":
            return super().param_cb(name, alpha_ci, bound)
        from . import _bounds

        if method == "lr":
            return _bounds.lr_param_cb(self, name, alpha_ci, bound)
        k = names.index(name)
        if method == "parametric_bootstrap":
            out = _bounds.parametric_cb(
                self,
                lambda model: np.asarray(model.params, dtype=float)[k : k + 1],
                alpha_ci,
                bound,
                n_boot,
                random_state,
            )
            return np.atleast_1d(out[0])
        out = _bounds.bootstrap_cb(
            self,
            lambda model: np.asarray(model.params, dtype=float)[k : k + 1],
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        )
        return np.atleast_1d(out[0])

    def _function_cb(
        self,
        f: Any,
        x: Any,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> np.ndarray:
        """The ``"lr"``, ``"bootstrap"`` or ``"bca"`` bound(s) on the
        positive function ``f(x, params)`` at each of ``x``."""
        from . import _bounds

        x = np.atleast_1d(np.asarray(x, dtype=float)).reshape(-1)
        if method == "lr":
            return _bounds.lr_function_cb(self, f, x, alpha_ci, bound)
        if method == "parametric_bootstrap":
            return _bounds.parametric_cb(
                self,
                lambda model: f(x, np.asarray(model.params, dtype=float)),
                alpha_ci,
                bound,
                n_boot,
                random_state,
            )
        return _bounds.bootstrap_cb(
            self,
            lambda model: f(x, np.asarray(model.params, dtype=float)),
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        )

    def _param_cb_methods(self) -> tuple[str, ...]:
        """The kinds of :meth:`param_cb`: an HPP's rate has its exact
        (chi-square) interval too."""
        hpp = exact_bounds_of(self.dist) == "HPP"
        return _RATE_METHODS if hpp else ("wald",)

    def _exact_param_cb(
        self, name: str, alpha_ci: float, bound: str
    ) -> np.ndarray:
        """``param_cb(method="exact")`` of an HPP's rate."""
        return np.atleast_1d(
            self._hpp_exact_cb(lambda rate: rate, alpha_ci, bound, "param_cb")
        )

    def _is_hpp_exact(self, name: str, method: Any) -> bool:
        """Whether ``method`` asks an HPP's ``name`` for its exact bound
        (any other model's ``"exact"`` is left to its own check)."""
        return (
            exact_bounds_of(self.dist) == "HPP"
            and canonical_bound_method(method, _RATE_METHODS) == "exact"
        )

    def _hpp_exact_cb(
        self,
        value_of: Any,
        alpha_ci: float,
        bound: str,
        name: str,
        rising: bool = True,
    ) -> np.ndarray:
        """The exact bound of ``value_of(rate)``, monotone in an HPP's
        rate (rising with it, or not), at the ends of the rate's exact
        interval, :meth:`_hpp_exact_rate`. Two-sided bounds put ``[lower,
        upper]`` on a last axis."""
        from surpyval.utils.linalg import bound_signs

        check_option("bound", bound, BOUNDS)
        check_alpha_ci(alpha_ci)
        alpha, _ = bound_signs(alpha_ci, bound)
        low, high = self._hpp_exact_rate(alpha, name)
        if not rising:
            low, high = high, low
        with np.errstate(divide="ignore"):
            if bound == "lower":
                return np.asarray(value_of(low), dtype=float)
            if bound == "upper":
                return np.asarray(value_of(high), dtype=float)
            return np.stack(
                [
                    np.asarray(value_of(low), dtype=float),
                    np.asarray(value_of(high), dtype=float),
                ],
                axis=-1,
            )

    def _hpp_exact_rate(self, alpha: float, name: str) -> tuple:
        """The one-sided ``1 - alpha`` lower and upper bounds of an HPP's
        rate from ``N`` events in a total time ``T`` observed. Every
        item observed to a time fixed in advance (each window closed by a
        ``c = 1`` row): ``N`` is Poisson(``rate T``), and the bounds are
        Garwood's (1936), ``chi2_alpha(2N) / 2T`` (0 for ``N = 0``) and
        ``chi2_(1 - alpha)(2N + 2) / 2T``. Every item observed to its last
        event (failure terminated): ``2 rate T`` is chi-square on ``2N``
        degrees of freedom (the sum of ``N`` exponential gaps), and the
        bounds are its quantiles over ``2T`` (Cox and Lewis 1966, section
        2.3; MIL-HDBK-189C, section 5; Meeker and Escobar 1998, section
        16.4). A mix of the two has neither."""
        from scipy.stats import chi2

        what = f"{self._bound_label}.{name}(method='exact')"
        try:
            self._check_has_data(what)
        except ValueError as error:
            raise ValueError(
                f"{error} Use method='wald' (a restored model keeps its "
                "covariance)."
            ) from error
        try:
            windows = diagnostics.item_windows(event_data(self))
        except ValueError as error:
            raise ValueError(
                f"{what} needs exact event times and each item's "
                f"observation window: {error} Use method='wald'."
            ) from error
        T = float(sum(close - entry for _, _, entry, close, _ in windows))
        N = float(sum(events.size for _, events, _, _, _ in windows))
        explicit = {flag for _, _, _, _, flag in windows}
        if explicit == {True}:
            low = chi2.ppf(alpha, 2 * N) / (2 * T) if N > 0 else 0.0
            return low, chi2.ppf(1 - alpha, 2 * N + 2) / (2 * T)
        if explicit == {False}:
            q = chi2.ppf([alpha, 1 - alpha], 2 * N) / (2 * T)
            return float(q[0]), float(q[1])
        raise ValueError(
            f"{what} has no exact bound for these data: some items are "
            "observed to a time (a c = 1 row) and others to their last "
            "event, and the exact interval is for a test of one kind "
            "(time terminated: Garwood's; failure terminated: chi-square "
            "on 2N). Use method='wald'."
        )

    @staticmethod
    def _reciprocal_cb(cb: np.ndarray, bound: str) -> np.ndarray:
        """The bounds on ``1 / f`` from bounds on a positive ``f``
        (``cb`` computed with the opposite ``bound``): the reciprocals,
        with a two-sided pair's columns swapped."""
        with np.errstate(divide="ignore"):
            out = 1.0 / np.asarray(cb, dtype=float)
        return out[..., ::-1] if bound == "two-sided" else out

    def _crow_mtbf_cb(
        self, x: ArrayLike, alpha_ci: float, bound: str
    ) -> np.ndarray:
        """Crow's (1982) exact bounds on the demonstrated MTBF; see
        :meth:`mtbf_cb`."""
        from surpyval.utils.linalg import bound_signs

        from .crow_amsaa import (
            crow_failure_terminated_coefficients,
            crow_time_terminated_coefficients,
        )

        alpha, signs = bound_signs(alpha_ci, bound)
        if not 0.0 < alpha_ci < 1.0:
            raise alpha_ci_error(alpha_ci)
        self._check_has_data("Crow's exact bounds")
        self._check_fitted()
        T, n_events, terminated = self._crow_design()
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if not np.all(x == T):
            raise ValueError(
                "Crow's exact bounds are on the demonstrated MTBF at the end "
                f"of the test, x = {T:g}; for other times use method='wald'."
            )
        if terminated == "time":
            L, U = crow_time_terminated_coefficients(n_events, alpha)
        else:
            L, U = crow_failure_terminated_coefficients(n_events, alpha)
        coefficients = np.where(signs < 0, L, U)
        cb = self.mtbf(x)[..., None] * coefficients
        return cb if bound == "two-sided" else cb[..., 0]

    def _crow_design(self, for_projection: bool = False) -> tuple:
        """``(T, N, "time" | "failure")`` for data with an exact Crow
        bound, else a ValueError saying why there is none.

        ``for_projection``: the design for :meth:`CrowAMSAA.projection`,
        which has no ``method=`` and takes a time-terminated test only,
        so its message says that rather than offer ``method='wald'``
        (#663).
        """
        windows = diagnostics.item_windows(event_data(self))
        entries = {entry for _, _, entry, _, _ in windows}
        closes = {close for _, _, _, close, _ in windows}
        explicit = {flag for _, _, _, _, flag in windows}
        n_events = int(sum(events.size for _, events, _, _, _ in windows))
        reason = None
        if entries != {0.0}:
            reason = "some items enter after time 0 (delayed entry)"
        elif explicit == {True} and len(closes) == 1:
            if n_events >= 1:
                return closes.pop(), n_events, "time"
            reason = "there are no failures"
        elif explicit == {False} and len(windows) == 1:
            if n_events >= 2:
                return closes.pop(), n_events, "failure"
            reason = "a failure-terminated test needs at least 2 failures"
        elif explicit == {False}:
            reason = "several items are failure terminated"
        else:
            reason = "the items' observation does not end at one time"
        if for_projection:
            raise ValueError(
                "A growth projection needs a time-terminated test: every "
                "system run from 0 to the same end of test, T, each "
                "recorded with a c=1 row at T; here {}.".format(reason)
            )
        raise ValueError(
            "Crow's exact bounds need a time-terminated test "
            "(every item observed from 0 to the same time) or a failure-"
            "terminated test of one item; here {}. Use method='wald'.".format(
                reason
            )
        )

    # Narrows the mixin plot (bounds options) -- same known divergence.
    def plot(  # type: ignore[override]
        self,
        ax: Any = None,
        plot_bounds: bool = True,
        *,
        alpha_ci: float = 0.05,
    ) -> Any:
        """
        Plot the fitted CIF over the nonparametric MCF of the data used to
        fit it, with a delta-method confidence band around the fitted curve
        when the model carries a likelihood.

        Parameters
        ----------

        ax: matplotlib axes, optional
            An axes object to draw the plot on. Creates a new one if not
            provided.
        plot_bounds: bool, optional
            Whether to draw the confidence band around the fitted CIF.
            Ignored for models with no likelihood (``how="MSE"`` fits and
            ``from_params`` models). Default is True.
        alpha_ci: float, optional
            The total tail probability of the band: a
            ``1 - alpha_ci`` confidence band. Default is 0.05. Keyword
            only.

        Returns
        -------

        matplotlib axes
            An axes object with the plot.
        """
        check_alpha_ci(alpha_ci)
        self._check_has_data("plot")
        x, r, d = event_data(self).to_xrd()
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        x_plot = np.linspace(0, event_data(self).x.max(), 1000)

        band = None
        if plot_bounds and hasattr(self, "_neg_ll"):
            band = self.cif_cb(x_plot, alpha_ci=alpha_ci)
        plotting.observed_and_fitted(
            ax,
            (x, (d / r).cumsum()),
            (x_plot, self.cif(x_plot)),
            band,
            observed_label="Observed MCF",
            fitted_label=getattr(self.dist, "name", "Model"),
            band_label=f"{(1 - alpha_ci) * 100:g}% confidence band",
        )
        label_axes(ax, self.unit, "Mean cumulative function")
        ax.set_title(f"{getattr(self.dist, 'name', 'Model')} fit")
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax
