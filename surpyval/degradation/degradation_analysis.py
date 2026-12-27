"""Degradation analysis.

Classic (pseudo-failure-time) degradation analysis: a degradation
measurement is tracked over time on each unit, a
:class:`~surpyval.degradation.PathModel` is fitted to each unit's
measurements, each fitted path is extrapolated to the failure threshold
to get that unit's pseudo failure time, and a lifetime distribution is
fitted to the pseudo failure times. Units whose fitted path never
reaches the threshold are treated as right censored at their last
observed time; units already past the threshold at their first
measurement (the fitted path crossed at or before time zero) as left
censored at their first measurement time.

With ``acceleration="clock"`` the stress -- which may change during a
unit's test, as in a step-stress test -- speeds up the clock of every
unit's path: the path is the ordinary path model evaluated on the
reference-stress time the unit has aged, the pseudo failure times are
reference-stress lifetimes, and life under any stress profile follows from
the reference-stress life distribution. See :mod:`.step_stress`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from numbers import Number
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd

from surpyval.univariate.parametric import Weibull
from surpyval.univariate.regression import AFT
from surpyval.univariate.regression._aliasing import covariate_columns
from surpyval.univariate.regression.parametric_regression_model import (
    ParametricRegressionModel,
)
from surpyval.utils.dataframe import refuse_column_names
from surpyval.utils.distribution_argument import (
    require_distribution,
    which_was_meant,
)
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import finite_lstsq, psd_project, safe_inv
from surpyval.utils.no_maximum import (
    combined_maximum,
    reached,
    warn_unverified,
)
from surpyval.utils.readings_entry import readings_column, takes_readings
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option, option_error
from surpyval.utils.warnings import caller_stacklevel, named
from surpyval.utils.ways_out import public_name

from ._clock import stress_row
from ._measurements import validate_xy

# DegradationModel, RULPrediction and InducedFailureDistribution are
# re-exported: code imports them from this module.
from .degradation_model import (  # noqa: F401
    DegradationModel,
    _failure_side,
    _is_regression_fitter,
    _past_by,
)
from .path_models import (
    PATH_MODELS,
    PathModel,
    SplinePath,
    entry_time,
    get_path_model,
)
from .population import reml_estimate, reml_estimate_nonlinear
from .rul import InducedFailureDistribution, RULPrediction  # noqa: F401
from .step_stress import (
    clock_units,
    mixed_model_estimate,
    profile_least_squares,
)
from .stress import (
    LinkedPathModel,
    fixed_effect_names,
    stress_design,
    validate_links,
)

#: What a between-unit covariance on the boundary of the positive
#: semi-definite cone means, and what to do: the end of the warning both
#: population methods give when their estimate is singular.
#: What to do about a population fit that is not at a maximum.
_POPULATION_ADVICE = (
    "measure more units, or more often; choose a path with fewer parameters; "
    "or use population_method='moments', which has no search"
)

_BOUNDARY_CONSEQUENCE = (
    "a direction of between-unit variation is estimated as zero (a "
    "variance of zero, or a correlation of +-1 between path parameters). "
    "The standard errors and intervals that depend on the population "
    "parameters (path_param_cov and the bounds drawn from it) are "
    "unreliable there. More units, or a path model with fewer parameters, "
    "give the data a better chance to determine it"
)


@dataclass
class _UnitFits:
    """Each unit's path fit, and the sums the population estimates use."""

    path_params: npt.NDArray
    pseudo: npt.NDArray
    start: npt.NDArray
    last_time: npt.NDArray
    estimation_cov_sum: npt.NDArray
    link_params: npt.NDArray
    rss_total: Any = 0.0
    dof_total: int = 0
    y_by_unit: list = field(default_factory=list)
    x_by_unit: list = field(default_factory=list)
    design_by_unit: list = field(default_factory=list)
    link_design_by_unit: list = field(default_factory=list)
    link_estimation_covs: list = field(default_factory=list)


def _first_passages(
    path_model: PathModel,
    fits: _UnitFits,
    crossings: list,
    threshold: float,
    y: npt.NDArray,
) -> npt.NDArray:
    """Each unit's failure time where its path can cross the threshold
    more than once (``path_models.entry_time``), of its path's
    ``crossings``.

    Which side is the failed one is the units' vote. A unit whose path
    crosses one way after age 0 votes for the side it crosses to, whenever
    it does. One whose path crosses both ways votes by its readings: for
    the way of the first crossing between its first reading and its last,
    as a unit starts out working, so that crossing is its failure; or,
    with none between them, for the way its path moves from the first to
    the last. (Units first read past the threshold that recover within
    their readings are so read as starting out working: they are the mirror
    image of units that fail, which their readings cannot tell apart.) With
    no majority it is the threshold against the median reading, as for the
    paths that cross once (``_failure_side``)."""

    def level(t: float, row: npt.NDArray) -> float:
        return float(np.ravel(path_model.path(t, *row))[0])

    votes = 0.0
    for times, row, first, last in zip(
        crossings, fits.path_params, fits.start, fits.last_time
    ):
        times = np.sort(np.ravel(times))
        times = times[np.isfinite(times) & (times > 0)]
        if not times.size:
            continue
        # the path between its crossings, and past the last of them
        ends = np.concatenate([[0.0], times, [3.0 * times[-1]]])
        above = [
            level(t, row) > threshold for t in (ends[:-1] + ends[1:]) / 2.0
        ]
        ways = {
            float(b) - float(a)
            for a, b in zip(above[:-1], above[1:])
            if a != b
        }
        if len(ways) == 2:
            # (a path that only touches the threshold does not cross it)
            own = (first < times) & (times < last)
            own &= np.array(above[:-1]) != np.array(above[1:])
            if own.any():
                votes += 1.0 if above[int(np.argmax(own)) + 1] else -1.0
            else:
                votes += np.sign(level(last, row) - level(first, row))
        elif ways:
            votes += ways.pop()
    side = float(np.sign(votes))
    if side == 0:
        side = 1.0 if threshold >= float(np.median(y)) else -1.0
    return np.array(
        [
            float(entry_time(path_model, threshold, t, start, side, *row))
            for t, start, row in zip(crossings, fits.start, fits.path_params)
        ]
    )


class _Population(NamedTuple):
    """The moment estimate of the path-parameter population."""

    mean: npt.NDArray
    cov: npt.NDArray
    sample_cov: npt.NDArray
    measurement_var: Any
    was_clipped: bool


class DegradationAnalysis_(FitterRepr):
    """
    Pseudo-failure-time degradation analysis.

    Fits a degradation path model to each unit's measurements,
    extrapolates each fitted path to the failure ``threshold`` to
    obtain per-unit pseudo failure times, and fits a lifetime
    distribution to those times. Units whose fitted path never reaches
    the threshold at a positive finite time are right censored at their
    last observed time (with a warning); units already past the threshold
    at their first measurement -- the path crossed at or before time zero
    -- have failed by then and are left censored at their first
    measurement time (with a warning). The side of the threshold that
    counts as failed is read from the units whose paths cross it. A path
    that can cross it more than once (the quadratic and the spline) fails
    at its first passage into that side after age 0, or, where it is on
    the other side at the unit's first reading, after that reading. A unit
    whose path crosses only after its last reading fails at the
    extrapolated crossing by default (counted as "Extrapolated Units"),
    or is right censored at that reading with ``running="censor"`` or
    when listed in ``censored_units``.

    Examples
    --------

    >>> import numpy as np
    >>> from surpyval.degradation import DegradationAnalysis
    >>> # 4 units measured every 100 hours; degradation grows linearly
    >>> # at a different rate per unit; failure is defined at level 150.
    >>> x = np.tile(np.arange(100, 1100, 100), 4)
    >>> slopes = np.repeat([0.31, 0.28, 0.44, 0.37], 10)
    >>> i = np.repeat([1, 2, 3, 4], 10)
    >>> y = 10 + slopes * x
    >>> model = DegradationAnalysis.fit(x, y, i, threshold=150)
    >>> print(model)  # doctest: +ELLIPSIS
    Degradation Analysis SurPyval Model
    ===================================
    Path Model          : Linear
    Threshold           : 150.0
    Number of Units     : 4
    Censored Units      : 0
    Extrapolated Units  : 0
    Life Distribution   : Weibull
    Parameters          :
         alpha: 441.47...
          beta: 6.98...
    >>> model.pseudo_failure_times.round(4)
    array([451.6129, 500.    , 318.1818, 378.3784])
    """

    #: The ``repr`` (#614)
    fitter_kind = "degradation fitter"

    @takes_unit
    @takes_readings
    def fit(
        self,
        x: Any,
        y: npt.ArrayLike = None,  # type: ignore[assignment]
        i: npt.ArrayLike = None,  # type: ignore[assignment]
        threshold: float = None,  # type: ignore[assignment]
        path: str | PathModel = "linear",
        distribution: Any = Weibull,
        how: str = "MLE",
        population_method: str = "moments",
        Z: npt.ArrayLike | None = None,
        links: dict[str, str] | None = None,
        acceleration: str | None = None,
        stress_ref: npt.ArrayLike | None = None,
        running: str = "extrapolate",
        censored_units: npt.ArrayLike | None = None,
    ) -> DegradationModel:
        """
        Fit a degradation analysis model.

        Parameters
        ----------
        x : array like, Measurements or SurpyvalData
            Times at which the degradation measurements were taken; or
            the readings themselves, as a
            :class:`~surpyval.Measurements` (one measurement,
            ``{i: {x: value}}``) or a :class:`~surpyval.SurpyvalData`
            holding them as ``data.m``, with ``y``, ``i`` and ``Z`` left
            out. A SurpyvalData's covariates ``Z`` are each unit's
            stress, held over all its readings; its life times and
            censoring are not used (a unit fails where its path reaches
            ``threshold``). See "From measurements" in the degradation
            documentation.
        y : array like
            The degradation measurements (with arrays).
        i : array like
            The unit each measurement belongs to. Must have the same
            length as ``x`` and ``y`` (with arrays).
        threshold : float
            The degradation level at which a unit is defined to have
            failed. Required.
        path : str or PathModel, optional
            The degradation path model fitted to each unit: one of
            ``"linear"`` (default), ``"quadratic"``, ``"exponential"``,
            ``"offset-exponential"``, ``"power"``, ``"logarithmic"``,
            ``"lloyd-lipow"``, ``"gompertz"``, ``"michaelis-menten"``,
            a :class:`~surpyval.degradation.PathModel` instance, or
            ``"best"`` to fit every registered model to all units and
            select the one with the smallest AICc (the per-candidate
            scores are exposed as ``path_selection`` on the returned
            model; candidates that cannot be fitted to every unit are
            excluded).
        distribution : ParametricFitter, optional
            The lifetime distribution fitted to the pseudo failure
            times. Defaults to ``Weibull``.
        how : str, optional
            The method used to fit the lifetime distribution (passed
            to ``distribution.fit``). Defaults to ``"MLE"``.
        population_method : str, optional
            How the population path-parameter distribution
            (``path_param_mean``, ``path_param_cov``,
            ``measurement_var``) is estimated. ``"moments"`` (default)
            uses the two-stage noise-corrected sample moments;
            ``"reml"`` maximises the restricted marginal likelihood of
            the mixed model, which never needs clipping and is
            preferable with few units; both warn when the estimated
            covariance is singular (on the boundary: a variance of zero
            or a correlation of +-1). Linear-in-parameter paths (linear,
            quadratic, logarithmic, lloyd-lipow) are fitted as an exact
            linear mixed model; nonlinear paths (exponential, power,
            gompertz, ...) are fitted by the Lindstrom-Bates FOCE
            linearisation. Either way REML requires measurement noise
            (some unit with more measurements than path parameters).
        Z : array like, optional
            Stress covariates for accelerated degradation testing (ADT).
            When given, the life model is fitted as a *regression* on the
            pseudo failure times -- ``log(pseudo failure time) = f(Z) +
            noise`` -- so that life can be predicted at any stress. ``Z`` is
            aligned to ``x``/``y``/``i`` (one row per measurement) and must be
            constant within each unit (a unit is tested at a single stress);
            it is reduced to one covariate row per unit. If ``distribution``
            is already a regression fitter (e.g. ``AFT(Weibull)``,
            ``WeibullPH``, ``CoxPH``) it is used directly; a plain
            distribution (e.g. ``Weibull``) is wrapped in an accelerated
            failure time model, ``AFT(distribution)``. The returned model's
            prediction methods (``sf``, ``ff``, ``qf``, ``random`` ...) then
            take the stress vector ``Z`` at which to evaluate life.
        links : dict, optional
            Model the degradation *mechanism* against stress as well
            (requires ``Z``): the path parameters named here depend on
            the unit's stress, the rest do not. Each value is the link
            the parameter is modelled on -- ``"identity"`` (the
            parameter is linear in ``Z``) or ``"log"`` (its log is
            linear in ``Z``, so a rate with ``Z = 1/T`` follows an
            Arrhenius relationship and the parameter stays positive).
            Per unit, ``eta_i = D(z_i) gamma + u_i`` on the link scale
            with a between-unit random effect ``u_i ~ MVN(0, Sigma)``;
            ``gamma`` and ``Sigma`` are estimated by the same two-stage
            or REML route as the plain population, and stored as
            ``path_param_fixed`` (labelled by ``path_param_fixed_names``)
            and ``path_param_link_cov``. The life model is still the
            covariate regression on the pseudo failure times, so every
            prediction method works as without ``links``. For example
            ``links={"b": "log"}`` with the linear path lets the
            degradation rate ``b`` accelerate log-linearly with stress
            while the intercept ``a`` (the initial state) is common.
        acceleration : {None, "clock"}, optional
            ``"clock"`` models stress as speeding up the clock of every
            unit's path, which allows ``Z`` to change *during* a unit's
            test (a step-stress test) as well as between units. A unit
            at stress ``z`` ages ``AF(z) = exp(gamma' (z - stress_ref))``
            times faster than at the reference stress, and its path is
            the path model evaluated on the reference-stress time it has
            aged, ``tau(t) = integral of AF(z(s)) ds``. ``Z`` is then one
            row per measurement giving the stress applied over the
            interval that *ends* at that measurement (the first interval
            starts at time zero, so times must be non-negative). The path
            parameters, their population and the pseudo failure times
            are all on the reference-stress clock; ``distribution`` is
            fitted to those reference-stress lifetimes, and the
            prediction methods take the stress as ``Z`` (one stress row
            or a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`)
            to give life under any stress history,
            ``F(t) = F0(tau(t))``. The stress
            coefficients are stored as ``gamma``. With
            ``population_method="moments"`` they are estimated by
            profile least squares, which needs units whose stress changes
            during the test (a unit held at one stress can absorb any
            acceleration into its own path parameters); with ``"reml"``
            by the mixed model, which also uses the differences between
            units at different stresses. Cannot be combined with
            ``links`` or ``path="best"``.
        stress_ref : array like, optional
            The reference stress for ``acceleration="clock"`` (usually the
            use condition), one row. Defaults to the mean stress over the
            measurement intervals.
        running : {"extrapolate", "censor"}, optional
            What a unit still short of the threshold at its last reading,
            whose fitted path crosses only after that reading, counts as
            in the life fit. ``"extrapolate"`` (default): a failure at the
            extrapolated crossing, its pseudo failure time, as the
            pseudo-failure-time method takes every unit (Meeker and
            Escobar, 1998, section 13.7); the model's
            ``extrapolated`` marks these units and its summary counts
            them. ``"censor"``: right censored at its last reading, so
            the life fit uses only what was seen of it; a crossing within
            a unit's readings is a failure there either way. The
            extrapolation uses the paths' information, censoring does
            not (use it when the extrapolation is in doubt, a path model
            that may not hold past the readings).
        censored_units : array like, dict or "data", optional
            Units right censored whatever ``running`` says: units known
            to be still running whose paths cross only after their last
            reading, and units that failed another way (a hard failure,
            removal) while short of the threshold, whose failure at the
            threshold was never seen. A list censors each at its last
            reading. A dict, ``{unit: time}``, censors each at the time
            it was last known to be running, at or after its last reading
            (the study ended at 60, the last reading was at 52); a time
            of ``None`` is its last reading. ``"data"``, with ``x`` a
            :class:`~surpyval.SurpyvalData` holding the readings, reads
            the data's right-censored units (``c = 1``) as still running
            at their ``x``; its other rows are left to the threshold.
            Refused: a unit whose fitted path reaches the threshold by
            its last reading (it has failed by the threshold's
            definition); a time before the unit's last reading; a time
            at or past the path's crossing (by its path the unit failed
            unseen before then: give an earlier time, or leave the unit
            out to take the crossing as its failure); and a time with
            ``acceleration="clock"``, whose paths are on another clock.

        Returns
        -------
        DegradationModel
            The fitted degradation model, with the per-unit paths,
            pseudo failure times, and the fitted life model.
        """
        x_arr, y_arr, i_arr = self._handle_xyi(x, y, i)
        threshold = self._check_fit_arguments(
            threshold, population_method, i_arr, acceleration, stress_ref
        )
        check_option("running", running, ("extrapolate", "censor"))
        units = np.unique(i_arr)
        marked, censor_at = self._marked_units(censored_units, units)
        if acceleration == "clock" and np.isfinite(censor_at).any():
            raise ValueError(
                "censored_units gives unit(s) {} a time they were running "
                "at, and with acceleration='clock' the paths are on the "
                "reference-stress clock, which the stress after the last "
                "reading would set. List the units instead (censored at "
                "their last readings).".format(
                    units[np.isfinite(censor_at)].tolist()
                )
            )
        is_best = isinstance(path, str) and path.lower() == "best"
        if (
            isinstance(distribution, type)
            or not hasattr(distribution, "fit")
            or not _is_regression_fitter(distribution)
        ):
            require_distribution(distribution, "DegradationAnalysis.fit")
        elif Z is None:
            raise ValueError(
                f"{public_name(distribution, '')} is a regression, for units "
                "at different stresses, and no stress was given: give each "
                "unit's as Z, or a distribution."
                + which_was_meant(distribution, "distribution={}")
            )
        if acceleration == "clock":
            self._check_clock_arguments(Z, links, is_best, distribution, x_arr)

        path_selection = None
        if is_best:
            path_model, path_selection = self._select_path_model(
                x_arr, y_arr, i_arr, units
            )
        else:
            path_model = get_path_model(path)
        if isinstance(path_model, SplinePath) and not path_model.is_placed:
            if acceleration == "clock":
                raise ValueError(
                    "With acceleration='clock' the path is fitted on the "
                    "reference-stress time, which is not known before the "
                    "fit, so a spline's knots cannot be placed from the "
                    "measurement times: give them in that time, "
                    "SplinePath(knots=[...], boundary=(lo, hi))."
                )
            path_model = path_model.placed(x_arr)

        # Stage-3 accelerated degradation: stress speeds up every unit's
        # clock, and the path is fitted on the reference-stress time.
        x_path = x_arr
        Z_rows = gamma = z_ref = clock_population = None
        if acceleration == "clock":
            x_path, Z_rows, gamma, z_ref, clock_population = self._fit_clock(
                x_arr,
                y_arr,
                i_arr,
                units,
                Z,
                stress_ref,
                path_model,
                population_method,
            )

        # Stage-2 accelerated degradation: the path parameters depend on
        # stress, modelled on a link scale by a wrapped path model.
        Z_units = (
            None
            if Z is None or acceleration == "clock"
            else self._handle_Z(Z, i_arr, units)
        )
        linked: LinkedPathModel | None = None
        if links is not None:
            if Z_units is None:
                raise ValueError(
                    "links models the path parameters against stress, so "
                    "the stress covariates Z must be given too"
                )
            links = validate_links(path_model, links)
            linked = LinkedPathModel(path_model, links)

        # A bootstrap refit's units are the model's own (see
        # ``utils.refits.DEGRADATION_REFIT``, #522); not where the clock,
        # fitted to all the units, sets their times.
        from surpyval.utils.refits import DEGRADATION_REFIT

        refit = DEGRADATION_REFIT.get()
        kept = (
            refit["units"]
            if refit is not None and acceleration is None
            else None
        )
        fits = self._fit_unit_paths(
            x_path, y_arr, i_arr, units, path_model, threshold, linked, kept
        )

        population = self._moment_population(fits, len(units))
        if population.was_clipped and population_method == "moments":
            warnings.warn(
                "The noise-corrected between-unit covariance of the path "
                "parameters was not positive semi-definite (the estimation "
                "noise is comparable to the between-unit scatter); its "
                "negative eigenvalues were clipped to zero, so "
                + _BOUNDARY_CONSEQUENCE
                + "; population_method='reml' estimates it by restricted "
                "maximum likelihood instead, though it may also land on the "
                "boundary",
                stacklevel=caller_stacklevel(),
            )
        path_param_mean = population.mean
        path_param_cov = population.cov
        measurement_var = population.measurement_var

        reml_diagnostics: dict = {}
        # whether each likelihood fit of a population is at a maximum
        at_peak: list[bool] = []
        if population_method == "reml":
            path_param_mean, path_param_cov, measurement_var, found = (
                self._reml_population(
                    fits,
                    population,
                    path_model,
                    y_arr,
                    clock_population,
                    reml_diagnostics,
                )
            )
            at_peak.append(found)
            if clock_population is not None:
                at_peak.append(clock_population[4])

        path_param_fixed = None
        path_param_fixed_names = None
        path_param_link_cov = None
        link_diagnostics: dict = {}
        if linked is not None:
            assert Z_units is not None and links is not None
            path_param_fixed, path_param_link_cov, link_var, found = (
                self._fit_stress_population(
                    linked,
                    links,
                    Z_units,
                    fits.y_by_unit,
                    fits.x_by_unit,
                    fits.link_params,
                    fits.link_design_by_unit,
                    fits.link_estimation_covs,
                    measurement_var,
                    population_method,
                    diagnostics=link_diagnostics,
                )
            )
            path_param_fixed_names = fixed_effect_names(
                linked.parameter_names,
                path_model.parameter_names,
                links,
                Z_units.shape[1],
            )
            if population_method == "reml":
                # the stress-conditional model is the population model
                # of a linked fit; its noise estimate supersedes the
                # pooled one
                measurement_var = link_var
                at_peak.append(found)
        self._warn_reml_boundary(reml_diagnostics, link_diagnostics)

        pseudo_failure_times, c, extrapolated = self._censor_units(
            fits,
            path_model,
            threshold,
            y_arr,
            x_path,
            i_arr,
            units,
            running,
            marked,
            censor_at,
        )
        life_model = self._fit_life_model(
            distribution, how, pseudo_failure_times, c, Z_units, refit
        )

        model = DegradationModel(
            x=x_arr,
            y=y_arr,
            i=i_arr,
            units=units,
            threshold=threshold,
            path_model=path_model,
            path_params=fits.path_params,
            pseudo_failure_times=pseudo_failure_times,
            c=c,
            life_model=life_model,
            measurement_var=measurement_var,
            path_param_mean=path_param_mean,
            path_param_cov=path_param_cov,
            path_param_sample_cov=population.sample_cov,
            population_method=population_method,
            path_selection=path_selection,
            Z=Z_rows if acceleration == "clock" else Z_units,
            links=links,
            path_param_fixed=path_param_fixed,
            path_param_fixed_names=path_param_fixed_names,
            path_param_link_cov=path_param_link_cov,
            acceleration=acceleration,
            gamma=gamma,
            stress_ref=z_ref,
            running=running,
            censored_units=units[marked].tolist() if marked.any() else None,
            censored_at=(
                {
                    unit: float(time)
                    for unit, time in zip(units.tolist(), censor_at)
                    if np.isfinite(time)
                }
                or None
            ),
            extrapolated=extrapolated,
            maximum=combined_maximum(map(reached, at_peak)),
        )
        # Recorded so the bootstrap confidence bounds can rerun the pipeline
        # (with the selected path model held fixed) on resampled units.
        model._distribution = distribution
        model._how = how
        return model

    @takes_unit
    @takes_readings
    def fit_bayes(
        self,
        x: Any,
        y: npt.ArrayLike = None,  # type: ignore[assignment]
        i: npt.ArrayLike = None,  # type: ignore[assignment]
        threshold: float = None,  # type: ignore[assignment]
        path: str | PathModel = "linear",
        *,
        priors: Any = None,
        Z: npt.ArrayLike | None = None,
        links: dict[str, str] | None = None,
        acceleration: str | None = None,
    ) -> Any:
        """
        Fit the fleet by Bayes' rule: a posterior over how the units'
        paths vary and how the readings scatter, and predictions of life
        that carry all that a small fleet leaves unknown.

        In words: each unit's readings follow a line of its own, the lines
        vary from unit to unit, and a few units say only roughly by how
        much. :meth:`fit`'s ``predict_rul`` takes its estimates of that as
        known, so with few units its interval is too short; this one's is
        averaged over every fleet the readings and the priors allow. There
        is no life distribution here: a unit's life is when its path
        reaches ``threshold``.

        The posterior is computed exactly (the fleet's mean path in closed
        form, the other four parameters on a lattice that holds a spread of
        0 as any other value), in a few seconds.

        Parameters
        ----------
        x, y, i, threshold
            The readings and the failure level, as for :meth:`fit`. A unit
            may have a single reading.
        path : {'linear', 'logarithmic', 'lloyd-lipow'}, optional
            The path. The others are refused: they are not linear in their
            parameters, or have more than two.
        priors : dict, joint prior or list, optional
            A prior by parameter: ``a`` and ``b``, the mean path; ``sd_a``,
            ``sd_b`` and ``corr_a_b``, how the units vary; ``sd_noise``,
            the readings about a unit's path. For example ``{"sd_noise":
            prior.between(0.5, 2)}`` for a known gauge, or
            ``prior.from_model(earlier)``, an earlier fleet's
            ``fit_bayes``, whose readings then count with these (at
            ``weight=``). Those on ``a`` and ``b`` are normal. A parameter
            left out has a flat prior: on ``a``, ``b``, the standard
            deviations ``sd_a`` and ``sd_b`` themselves, the correlation
            and ``log sd_noise``. With those it takes three units, and a
            fit that the readings do not determine is refused.
        Z, links, acceleration
            Refused: there is no Bayesian fit of paths that depend on
            stress.

        Returns
        -------
        surpyval.degradation.path_bayes.BayesianDegradation

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> from surpyval.degradation import DegradationAnalysis
        >>> x = np.tile([100.0, 200.0, 300.0, 400.0], 3)
        >>> i = np.repeat(["A", "B", "C"], 4)
        >>> y = [41, 69, 101, 128, 35, 66, 92, 124, 40, 76, 109, 144]
        >>> model = DegradationAnalysis.fit_bayes(
        ...     x, y, i, threshold=450,
        ...     priors={"sd_b": sp.prior.between(0.005, 0.1)})
        >>> lo, hi = model.param_cri("b")
        >>> bool(0.2 < lo < hi < 0.4)
        True
        """
        if Z is not None or links is not None or acceleration is not None:
            raise ValueError(
                "DegradationAnalysis.fit_bayes has no fit of paths that "
                "depend on stress (Z, links, acceleration). Use "
                "WienerProcess.fit_bayes(..., Z=...) or "
                "GammaProcess.fit_bayes(..., Z=...), whose Bayesian fits "
                "do, or fit the units of one stress at a time."
            )
        from surpyval.degradation import path_bayes

        x_arr, y_arr, i_arr = self._handle_xyi(x, y, i)
        threshold = self._finite_threshold(threshold)
        return path_bayes.fit(
            x_arr, y_arr, i_arr, threshold, path, priors=priors
        )

    @takes_unit
    def fit_bayes_from_df(
        self,
        df: pd.DataFrame,
        x_col: str = "x",
        y_col: str | None = None,
        i_col: str = "i",
        Z_cols: str | list[str] | None = None,
        m_col: str | None = None,
        **fit_kwargs: Any,
    ) -> Any:
        """
        :meth:`fit_bayes` on a DataFrame of readings, one row each, the
        columns named as :meth:`fit_from_df` names them. The other
        arguments (``threshold``, ``path``, ``priors``) are
        :meth:`fit_bayes`'s, which refuses ``Z_cols``: it has no fit of
        paths that depend on stress.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.degradation import DegradationAnalysis
        >>> df = pd.DataFrame({
        ...     "hours": [100, 200, 300, 400] * 3,
        ...     "wear": [41, 69, 101, 128, 35, 66, 92, 124,
        ...              40, 76, 109, 144],
        ...     "unit": ["A"] * 4 + ["B"] * 4 + ["C"] * 4})
        >>> model = DegradationAnalysis.fit_bayes_from_df(
        ...     df, "hours", "wear", "unit", threshold=450)
        >>> model.parameter_names
        ['a', 'b', 'sd_a', 'sd_b', 'corr_a_b', 'sd_noise']
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        refuse_column_names(fit_kwargs, "x", "y", "i")
        y_col = readings_column(m_col, y_col)
        if Z_cols is not None:
            cols = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
            fit_kwargs["Z"] = df[cols].to_numpy()
        return self.fit_bayes(
            df[x_col].to_numpy(),
            df[y_col].to_numpy(),
            df[i_col].to_numpy(),
            **fit_kwargs,
        )

    @staticmethod
    def _finite_threshold(threshold: Any) -> float:
        """The threshold as a float, refused where it is not a finite
        number."""
        # a 0-d array (e.g. ``np.array(15.0)`` or a reduction's result) is a
        # number too; anything with a shape is not
        if isinstance(threshold, np.ndarray) and threshold.ndim == 0:
            threshold = threshold.item()
        if isinstance(threshold, Number):
            value = float(threshold)  # type: ignore[arg-type]
            if np.isfinite(value):
                return value
        raise ValueError("threshold must be a finite number")

    @staticmethod
    def _check_fit_arguments(
        threshold: float,
        population_method: str,
        i_arr: npt.NDArray,
        acceleration: str | None,
        stress_ref: Any,
    ) -> float:
        """Check ``fit``'s scalar options; the threshold as a float."""
        threshold = DegradationAnalysis_._finite_threshold(threshold)
        check_option(
            "population_method", population_method, ("moments", "reml")
        )

        units = np.unique(i_arr)
        if len(units) < 2:
            raise ValueError(
                "Degradation analysis requires at least 2 units; "
                "got {}".format(len(units))
            )

        if acceleration not in (None, "clock"):
            raise option_error("acceleration", acceleration, (None, "clock"))
        if acceleration is None and stress_ref is not None:
            raise ValueError(
                "stress_ref is the reference stress of acceleration='clock' "
                "and is only used with it"
            )
        return threshold

    @staticmethod
    def _fit_unit_paths(
        x_path: npt.NDArray,
        y_arr: npt.NDArray,
        i_arr: npt.NDArray,
        units: npt.NDArray,
        path_model: PathModel,
        threshold: float,
        linked: LinkedPathModel | None,
        kept: dict | None,
    ) -> _UnitFits:
        """Fit the path model to each unit, and each path's crossing.

        ``kept`` holds a bootstrap refit's earlier fits, keyed by a unit's
        measurements, and is filled with the ones made here.
        """
        n_params = len(path_model.parameter_names)
        fits = _UnitFits(
            path_params=np.empty((len(units), n_params)),
            pseudo=np.empty(len(units)),
            start=np.empty(len(units)),
            last_time=np.empty(len(units)),
            estimation_cov_sum=np.zeros((n_params, n_params)),
            link_params=np.empty((len(units), n_params)),
        )
        crossings: list[Any] = []
        for idx, unit in enumerate(units):
            mask = i_arr == unit
            x_unit, y_unit = x_path[mask], y_arr[mask]
            if len(np.unique(x_unit)) < n_params:
                raise ValueError(
                    "Unit {} needs measurements at {} or more distinct "
                    "times to fit the {} path model".format(
                        unit, n_params, path_model.name
                    )
                )
            key = (x_unit.tobytes(), y_unit.tobytes())
            if kept is not None and key in kept:
                params, crossing, rss, inv_jtj, jacobian = kept[key]
            else:
                params = path_model.fit(x_unit, y_unit)
                # (a path that can cross more than once gives them all;
                # which one is the failure is settled below)
                crossing = path_model._crossings(threshold, *params)
                if crossing is None:
                    crossing = path_model.inv_path(threshold, *params)
                residuals = y_unit - path_model.path(x_unit, *params)
                rss = residuals @ residuals
                jacobian = path_model.jacobian(x_unit, *params)
                inv_jtj = safe_inv(jacobian.T @ jacobian)
                if kept is not None:
                    kept[key] = (params, crossing, rss, inv_jtj, jacobian)
            fits.path_params[idx] = params
            crossings.append(crossing)
            fits.start[idx] = max(float(x_unit.min()), 0.0)
            fits.last_time[idx] = x_unit.max()

            fits.rss_total += rss
            fits.dof_total += len(x_unit) - n_params
            fits.estimation_cov_sum += inv_jtj
            fits.y_by_unit.append(y_unit)
            fits.x_by_unit.append(x_unit)
            fits.design_by_unit.append(jacobian)

            if linked is not None:
                # the same fit on the link scale, with the Jacobian
                # (and hence the estimation covariance) mapped there
                eta = linked.to_link(params)
                fits.link_params[idx] = eta
                link_jacobian = linked.jacobian(x_unit, *eta)
                fits.link_design_by_unit.append(link_jacobian)
                fits.link_estimation_covs.append(
                    safe_inv(link_jacobian.T @ link_jacobian)
                )
        if path_model._crossings(threshold, *fits.path_params[0]) is not None:
            fits.pseudo[:] = _first_passages(
                path_model, fits, crossings, threshold, y_arr
            )
        else:
            fits.pseudo[:] = crossings
        return fits

    @staticmethod
    def _moment_population(fits: _UnitFits, n_units: int) -> _Population:
        """The two-stage (Lu-Meeker) moment estimate of the population.

        The scatter of the per-unit estimates is Sigma + V_i, so
        subtracting the average estimation covariance leaves the
        between-unit covariance.
        """
        measurement_var = (
            fits.rss_total / fits.dof_total if fits.dof_total > 0 else 0.0
        )
        path_param_mean = fits.path_params.mean(axis=0)
        path_param_sample_cov = np.atleast_2d(
            np.cov(fits.path_params, rowvar=False, ddof=1)
        )
        mean_estimation_cov = (
            measurement_var * fits.estimation_cov_sum / n_units
        )
        path_param_cov, was_clipped = psd_project(
            path_param_sample_cov - mean_estimation_cov
        )
        return _Population(
            path_param_mean,
            path_param_cov,
            path_param_sample_cov,
            measurement_var,
            was_clipped,
        )

    @staticmethod
    def _reml_population(
        fits: _UnitFits,
        population: _Population,
        path_model: PathModel,
        y_arr: npt.NDArray,
        clock_population: tuple | None,
        diagnostics: dict,
    ) -> tuple[npt.NDArray, npt.NDArray, float, bool]:
        """``(mean, cov, measurement_var, at_peak)`` of the population by
        REML, and whether it is at a maximum of the likelihood.

        The moment estimates are the starting values; a
        linear-in-parameters path is an exact linear mixed model, a
        nonlinear one is fitted by FOCE linearisation. A clock fit has
        already estimated its population with its clock.
        """
        measurement_var = population.measurement_var
        noise_floor = np.finfo(float).eps * float(np.mean(y_arr**2))
        if not measurement_var > noise_floor:
            raise ValueError(
                "population_method='reml' requires measurement noise, "
                "but the pooled measurement variance is 0 (every unit's "
                "path fitted its measurements exactly, or no unit has "
                "more measurements than path parameters)"
            )
        if clock_population is not None:
            reml_mean, reml_cov, reml_var, converged, _ = clock_population
        elif path_model.linear_in_parameters:
            reml_mean, reml_cov, reml_var, converged = reml_estimate(
                fits.y_by_unit,
                fits.design_by_unit,
                population.cov,
                measurement_var,
                diagnostics=diagnostics,
            )
        else:
            reml_mean, reml_cov, reml_var, converged = reml_estimate_nonlinear(
                fits.y_by_unit,
                fits.x_by_unit,
                path_model,
                population.mean,
                population.cov,
                measurement_var,
                fits.path_params,
                diagnostics=diagnostics,
            )
        if not converged:
            warn_unverified(
                "The REML fit of the population of path parameters",
                advice=_POPULATION_ADVICE,
            )
        return reml_mean, reml_cov, reml_var, converged

    @staticmethod
    def _warn_reml_boundary(
        reml_diagnostics: dict, link_diagnostics: dict
    ) -> None:
        """Warn if a REML between-unit covariance is singular."""
        on_boundary = [
            name
            for name, diagnostics in (
                ("path_param_cov", reml_diagnostics),
                ("path_param_link_cov", link_diagnostics),
            )
            if diagnostics.get("on_boundary", False)
        ]
        if on_boundary:
            warnings.warn(
                "The REML estimate of the between-unit covariance of the "
                "path parameters ({}) is singular, on the boundary of the "
                "positive semi-definite cone, so ".format(
                    " and ".join(on_boundary)
                )
                + _BOUNDARY_CONSEQUENCE,
                stacklevel=caller_stacklevel(),
            )

    def _censor_units(
        self,
        fits: _UnitFits,
        path_model: PathModel,
        threshold: float,
        y_arr: npt.NDArray,
        x_path: npt.NDArray,
        i_arr: npt.NDArray,
        units: npt.NDArray,
        running: str,
        marked: npt.NDArray,
        censor_at: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """``(pseudo_failure_times, c, extrapolated)``: each unit's time,
        censoring, and whether its failure time is a crossing past its
        last reading.

        A unit whose path crosses the threshold at a positive time fails
        there; one already past it at its first measurement is left
        censored there, and one that never reaches it right censored at
        its last time (each with a warning). A unit whose crossing is
        past its last reading is right censored at that reading when it
        is ``marked`` (``censored_units``), or with ``running="censor"``
        when its last reading is short of the threshold. A marked unit
        with a finite ``censor_at`` is censored at that time instead of
        its last reading (refused before the reading, or at or past the
        path's crossing).
        """
        pseudo = fits.pseudo
        events = np.isfinite(pseudo) & (pseudo > 0)
        if not events.any():
            raise ValueError(
                "No unit's fitted degradation path reaches the threshold "
                "{} at a positive time, so there is no failure time to fit "
                "the life distribution to (a unit already past the "
                "threshold at its first measurement only bounds its "
                "failure time); check the threshold and the path "
                "model".format(threshold)
            )
        started = self._already_failed(
            path_model,
            fits.path_params,
            pseudo,
            events,
            threshold,
            y_arr,
            [x_path[i_arr == unit] for unit in units],
            units,
        )
        if started.any():
            warnings.warn(
                "The fitted degradation path(s) of unit(s) {} are already "
                "past the threshold {} at their first measurement (they "
                "crossed it at or before time zero); these units are "
                "treated as failed by then: left censored at their first "
                "measurement time".format(units[started].tolist(), threshold),
                stacklevel=caller_stacklevel(),
            )
        never = ~(events | started)
        if never.any():
            warnings.warn(
                "The fitted degradation path(s) of unit(s) {} never reach "
                "the threshold {}; these units are treated as right "
                "censored at their last observed time (or the time "
                "censored_units gives them)".format(
                    units[never].tolist(), threshold
                ),
                stacklevel=caller_stacklevel(),
            )

        first_time = np.array(
            [
                np.min(x_unit[x_unit > 0], initial=np.inf)
                for x_unit in (x_path[i_arr == unit] for unit in units)
            ]
        )
        pseudo_failure_times = np.where(
            events, pseudo, np.where(started, first_time, fits.last_time)
        )
        c = np.where(events, 0, np.where(started, -1, 1))

        beyond = events & (pseudo > fits.last_time)
        contradicted = marked & ((events & ~beyond) | started)
        if contradicted.any():
            raise ValueError(
                "censored_units lists unit(s) {} whose fitted paths reach "
                "the threshold {} by their last reading, so by the "
                "threshold they have failed (crossings at {}). Leave them "
                "out of censored_units, or check the threshold and the "
                "path model.".format(
                    units[contradicted].tolist(),
                    threshold,
                    np.round(pseudo_failure_times[contradicted], 6).tolist(),
                )
            )
        given = marked & np.isfinite(censor_at)
        self._check_running_at(
            given, censor_at, pseudo, events, fits.last_time, units, threshold
        )
        censor_time = np.where(given, censor_at, fits.last_time)
        # a unit whose path never reaches the threshold is censored at the
        # time it was known to be running at, where one was given
        pseudo_failure_times = np.where(
            never & given, censor_at, pseudo_failure_times
        )
        to_censor = marked & beyond
        if running == "censor" and beyond.any():
            side = _failure_side(
                path_model,
                fits.path_params[events],
                pseudo[events],
                threshold,
                y_arr,
            )
            last_reading = np.array(
                [
                    y_unit[np.argmax(x_unit)]
                    for x_unit, y_unit in zip(fits.x_by_unit, fits.y_by_unit)
                ]
            )
            to_censor |= beyond & (side * (last_reading - threshold) < 0)
        if to_censor.any():
            if not (events & ~to_censor).any():
                raise ValueError(
                    "Every unit whose fitted path reaches the threshold {} "
                    "does so only after its last reading, and all {} are "
                    "censored there ({}), so no failure time is left to "
                    "fit the life distribution to. Use "
                    "running='extrapolate' to take their extrapolated "
                    "crossings as failure times, or follow some units to "
                    "the threshold.".format(
                        threshold,
                        int(to_censor.sum()),
                        (
                            "censored_units"
                            if running == "extrapolate"
                            else "running='censor'"
                        ),
                    )
                )
            pseudo_failure_times = np.where(
                to_censor, censor_time, pseudo_failure_times
            )
            c = np.where(to_censor, 1, c)
        return pseudo_failure_times, c, beyond & ~to_censor

    @staticmethod
    def _check_running_at(
        given: npt.NDArray,
        censor_at: npt.NDArray,
        pseudo: npt.NDArray,
        events: npt.NDArray,
        last_time: npt.NDArray,
        units: npt.NDArray,
        threshold: float,
    ) -> None:
        """Refuse a "still running at" time before the unit's last
        reading, or at or past its path's crossing of the threshold
        (between the last reading and that time: by its path the unit
        failed unseen)."""
        early = given & (censor_at < last_time)
        if early.any():
            raise ValueError(
                "censored_units gives unit(s) {} as running at {}, before "
                "their last readings at {}. Give each a time at or after "
                "its last reading, or None to censor it there.".format(
                    units[early].tolist(),
                    censor_at[early].tolist(),
                    last_time[early].tolist(),
                )
            )
        crossed = given & events & (pseudo <= censor_at)
        if crossed.any():
            raise ValueError(
                "censored_units gives unit(s) {} as running at {}, but "
                "their fitted paths reach the threshold {} after their "
                "last readings and before then (at {}), so by their paths "
                "they failed unseen. Give each the latest time it is known "
                "to have been running before that crossing (None for its "
                "last reading), or leave it out of censored_units to take "
                "the crossing as its failure time; or check the threshold "
                "and the path model.".format(
                    units[crossed].tolist(),
                    censor_at[crossed].tolist(),
                    threshold,
                    np.round(pseudo[crossed], 6).tolist(),
                )
            )

    @staticmethod
    def _marked_units(
        censored_units: Any, units: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``(marked, censor_at)``: which of ``units`` ``censored_units``
        lists (all False when it is None), and the time each was given
        as running at (NaN where none: its last reading). A label with no
        readings is refused, and so is a time that is not a finite
        number."""
        marked = np.zeros(len(units), dtype=bool)
        censor_at = np.full(len(units), np.nan)
        if censored_units is None:
            return marked, censor_at
        if isinstance(censored_units, str) and censored_units == "data":
            raise ValueError(
                "censored_units='data' reads the censoring of a "
                "SurpyvalData holding the readings, given as x; with "
                "arrays, list the units still running (or give "
                "{unit: time} for the time each was last known to be "
                "running)."
            )
        if isinstance(censored_units, str):
            raise ValueError(
                "censored_units={!r}: give a list of units, a dict "
                "{{unit: time}}, or 'data' with x a SurpyvalData holding "
                "the readings (its right-censored units are then still "
                "running at their x).".format(censored_units)
            )
        if isinstance(censored_units, dict):
            items = list(censored_units.items())
        else:
            listed = np.atleast_1d(np.asarray(censored_units, dtype=object))
            items = [(label, None) for label in listed.tolist()]
        known = {unit: idx for idx, unit in enumerate(units.tolist())}
        missing = []
        bad = []
        for label, time in items:
            idx = known.get(label)
            if idx is None:
                missing.append(label)
                continue
            marked[idx] = True
            if time is None:
                continue
            if (isinstance(time, np.ndarray) and time.ndim == 0) or isinstance(
                time, np.generic
            ):
                time = time.item()
            if (
                not isinstance(time, (int, float))
                or isinstance(time, bool)
                or not np.isfinite(time)
            ):
                bad.append((label, time))
            else:
                censor_at[idx] = float(time)
        if bad:
            raise ValueError(
                "censored_units gives {} as the time(s) the unit(s) were "
                "running at; each must be a finite number (or None for "
                "the unit's last reading).".format(bad)
            )
        if missing:
            raise ValueError(
                "censored_units lists {} with no readings: give the labels "
                "the units have in i (the units are {}).".format(
                    missing, named(units.tolist())
                )
            )
        return marked, censor_at

    @staticmethod
    def _fit_life_model(
        distribution: Any,
        how: str,
        pseudo_failure_times: npt.NDArray,
        c: npt.NDArray,
        Z_units: npt.NDArray | None,
        refit: dict | None,
    ) -> Any:
        """The life model fitted to the pseudo failure times.

        A regression on the units' stresses when there are any (a plain
        distribution wrapped in ``AFT``); a bootstrap refit starts from
        the original fit's parameters.
        """
        from surpyval.utils.refits import warm_starts

        life_init = None if refit is None else refit.get("life_init")
        if Z_units is None and life_init is not None and how == "MLE":
            with warm_starts():
                return distribution.fit(
                    x=pseudo_failure_times, c=c, how=how, init=life_init
                )
        if Z_units is None:
            return distribution.fit(x=pseudo_failure_times, c=c, how=how)
        reg = (
            distribution
            if _is_regression_fitter(distribution)
            else AFT(distribution)
        )
        return reg.fit(x=pseudo_failure_times, Z=Z_units, c=c)

    @staticmethod
    def _already_failed(
        path_model: PathModel,
        path_params: npt.NDArray,
        pseudo: npt.NDArray,
        events: npt.NDArray,
        threshold: float,
        y_arr: npt.NDArray,
        x_by_unit: list[npt.NDArray],
        units: npt.NDArray,
    ) -> npt.NDArray:
        """
        Which units without a positive crossing are already past the
        threshold at their first positive measurement time.

        Such a unit's fitted path crossed at or before time zero: it has
        failed, and its failure time is known only to be before its first
        measurement (left censored there). Counting it as never reaching
        the threshold -- right censored at its last time -- would make the
        worst unit a survivor. A unit on the good side whose
        path moves away from the threshold still never reaches it.
        """
        started = np.zeros(len(units), dtype=bool)
        if events.all():
            return started
        side = _failure_side(
            path_model,
            path_params[events],
            pseudo[events],
            threshold,
            y_arr,
        )
        for idx in np.flatnonzero(~events):
            x_unit = x_by_unit[idx]
            positive = x_unit[x_unit > 0]
            if not _past_by(
                path_model, x_unit, path_params[idx], side, threshold
            )[0]:
                continue
            if not positive.size:
                raise ValueError(
                    "unit {} is already past the threshold {} at its "
                    "first measurement, but has no measurement at a "
                    "positive time by which its failure is known to have "
                    "happened".format(units[idx], threshold)
                )
            started[idx] = True
        return started

    @staticmethod
    def _check_clock_arguments(
        Z: Any,
        links: Any,
        is_best: bool,
        distribution: Any,
        x_arr: npt.NDArray,
    ) -> None:
        """The combinations ``acceleration="clock"`` does not support."""
        if Z is None:
            raise ValueError(
                "acceleration='clock' speeds up each unit's clock by its "
                "stress, so the stress covariates Z must be given"
            )
        if links is not None:
            raise ValueError(
                "links and acceleration='clock' cannot be combined: the clock "
                "model accelerates every path parameter's effect together, "
                "while links let stress change the path's shape. A shape "
                "change under a stress that varies during the test is not "
                "supported"
            )
        if is_best:
            raise ValueError(
                "path='best' is not supported with acceleration='clock'; "
                "choose the path model"
            )
        if _is_regression_fitter(distribution):
            raise ValueError(
                "With acceleration='clock' the life model is the "
                "reference-stress life distribution, fitted to the pseudo "
                "failure times on the reference-stress clock; stress enters "
                "through the clock, so pass a plain distribution (e.g. "
                "Weibull) rather than a regression fitter"
            )
        if (x_arr < 0).any():
            raise ValueError(
                "With acceleration='clock' the measurement times must be "
                "non-negative: every unit's clock starts at time zero"
            )

    @staticmethod
    def _fit_clock(
        x_arr: npt.NDArray,
        y_arr: npt.NDArray,
        i_arr: npt.NDArray,
        units: npt.NDArray,
        Z: Any,
        stress_ref: Any,
        path_model: PathModel,
        population_method: str,
    ) -> tuple[
        npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, tuple | None
    ]:
        """
        Estimate the accelerated clock of ``acceleration="clock"``.

        Returns ``(tau, Z_rows, gamma, stress_ref, population)``: every
        measurement's reference-stress time (aligned to ``x``), the
        validated stress rows, the stress coefficients on the scale of
        ``Z``, the reference stress, and -- for
        ``population_method="reml"`` -- the REML population
        ``(mu, Sigma, sigma2, converged)`` at that clock (``None`` for
        moments).
        """
        Z_rows = np.asarray(Z, dtype=float)
        if Z_rows.ndim == 1:
            Z_rows = Z_rows.reshape(-1, 1)
        if Z_rows.ndim != 2 or len(Z_rows) != len(x_arr):
            raise ValueError(
                "Z must have one row per measurement (same length as x, y "
                "and i); got shape {} for {} measurements".format(
                    np.shape(Z), len(x_arr)
                )
            )
        if Z_rows.shape[1] == 0 or not np.isfinite(Z_rows).all():
            raise ValueError(
                "Z must have at least one column and only finite values"
            )
        q = Z_rows.shape[1]

        # the stress over each measurement interval of positive length --
        # what the data can say about the acceleration
        dt = np.empty_like(x_arr)
        for unit in units:
            mask = np.flatnonzero(i_arr == unit)
            order = mask[np.argsort(x_arr[mask], kind="stable")]
            dt[order] = np.diff(np.concatenate([[0.0], x_arr[order]]))
        exposed = dt > 0
        z_int = Z_rows[exposed]
        design = np.column_stack([np.ones(len(z_int)), z_int])
        if len(z_int) == 0 or np.linalg.matrix_rank(design) < q + 1:
            raise ValueError(
                "the stress coefficients cannot be estimated: Z needs at "
                "least two distinct stress levels across the measurement "
                "intervals, and no covariate may be constant or a "
                "combination of the others"
            )
        within = np.vstack(
            [
                z_int[i_arr[exposed] == unit]
                - z_int[i_arr[exposed] == unit].mean(axis=0)
                for unit in units
                if (i_arr[exposed] == unit).any()
            ]
        )
        # on the scale of the stress spread, so round-off in the deviations
        # of a unit held at one stress does not count as a step
        scale = z_int.std(axis=0)
        stepped = (
            np.linalg.matrix_rank(
                within / scale, tol=1e-9 * np.sqrt(len(within))
            )
            == q
        )
        if population_method == "moments" and not stepped:
            raise ValueError(
                "With population_method='moments' the stress coefficients "
                "are estimated from units whose stress changes during the "
                "test -- a unit held at one stress absorbs any acceleration "
                "into its own path parameters -- and the stress does not "
                "change enough within units to identify them. Use "
                "population_method='reml', which also uses the differences "
                "between units tested at different stresses."
            )
        z_ref = (
            z_int.mean(axis=0)
            if stress_ref is None
            else stress_row(stress_ref, q)
        )
        data = clock_units(x_arr, y_arr, i_arr, units, Z_rows, z_ref, scale)

        if stepped:
            g = profile_least_squares(data, path_model, q)
        else:
            g = np.zeros(q)
        population = None
        if population_method == "reml":
            theta = np.array([path_model.fit(u.tau(g), u.y) for u in data])
            resid = np.concatenate(
                [
                    u.y - path_model.path(u.tau(g), *t)
                    for u, t in zip(data, theta)
                ]
            )
            dof = max(resid.size - theta.size, 1)
            sigma2_init = float(resid @ resid) / dof
            # Checked here, before the mixed-model clock estimate: without
            # noise (or with next to none) the variance components are not
            # identified, and the estimate wanders off (gamma 1.87 for a
            # true 2.0) with overflow warnings -- the REML noise check after
            # the fit would come too late.
            if not sigma2_init > 1e-8 * float(np.var(y_arr)):
                raise ValueError(
                    "population_method='reml' requires measurement noise, "
                    "but on the estimated clock the paths fit the "
                    "measurements (almost) exactly: noise variance {:.3g} "
                    "against a variance of the measurements of {:.3g}. Use "
                    "population_method='moments', which estimates the clock "
                    "by profile least squares (it needs units whose stress "
                    "changes during the test)".format(
                        sigma2_init, float(np.var(y_arr))
                    )
                )
            cov, _ = psd_project(np.atleast_2d(np.cov(theta, rowvar=False)))
            g, converged, population = mixed_model_estimate(
                data,
                path_model,
                g,
                theta,
                theta.mean(axis=0),
                cov,
                sigma2_init,
            )
            if not converged:
                warn_unverified(
                    "The mixed-model fit of the stress coefficients gamma",
                    advice=_POPULATION_ADVICE,
                )
            population = (*population, converged)

        tau = np.empty_like(x_arr)
        for unit, unit_data in zip(units, data):
            mask = np.flatnonzero(i_arr == unit)
            order = mask[np.argsort(x_arr[mask], kind="stable")]
            tau[order] = unit_data.tau(g)
        return tau, Z_rows, g / scale, z_ref, population

    @staticmethod
    def _fit_stress_population(
        linked: LinkedPathModel,
        links: dict[str, str],
        Z_units: npt.NDArray,
        y_by_unit: list,
        x_by_unit: list,
        link_params: npt.NDArray,
        link_design_by_unit: list,
        link_estimation_covs: list,
        measurement_var: float,
        population_method: str,
        diagnostics: dict | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray, float, bool]:
        """
        Estimate the stress-conditional population of link-scale path
        parameters, ``eta_i = D(z_i) gamma + u_i``.

        The two-stage estimate regresses the per-unit link-scale fits on
        their stress designs by least squares for ``gamma``, and takes
        the covariance of the residuals less the average link-scale
        estimation covariance (the Lu-Meeker correction) for ``Sigma``.
        With ``population_method="reml"`` that is the starting point of
        the mixed-model REML fit, exact for a linear-in-parameters
        linked path and by FOCE linearisation otherwise.

        Returns ``(gamma, Sigma, sigma2, at_peak)``: ``at_peak`` whether a
        REML fit is at a maximum of its likelihood.
        """
        n_units, n_params = link_params.shape
        designs = [
            stress_design(z, links, linked.base.parameter_names)
            for z in Z_units
        ]
        stacked = np.vstack(designs)
        gamma, *_ = finite_lstsq(stacked, link_params.ravel(), rcond=None)
        residuals = link_params - np.array([d @ gamma for d in designs])
        ddof = 1 if n_units > 1 else 0
        residual_cov = np.atleast_2d(
            np.cov(residuals, rowvar=False, ddof=ddof)
        )
        mean_estimation_cov = measurement_var * np.mean(
            link_estimation_covs, axis=0
        )
        link_cov, _ = psd_project(residual_cov - mean_estimation_cov)
        sigma2 = measurement_var
        converged = False

        if population_method == "reml":
            if linked.linear_in_parameters:
                a_by_unit = [
                    jac @ d for jac, d in zip(link_design_by_unit, designs)
                ]
                gamma, link_cov, sigma2, converged = reml_estimate(
                    y_by_unit,
                    link_design_by_unit,
                    link_cov,
                    measurement_var,
                    a_mat_list=a_by_unit,
                    diagnostics=diagnostics,
                )
            else:
                gamma, link_cov, sigma2, converged = reml_estimate_nonlinear(
                    y_by_unit,
                    x_by_unit,
                    linked,
                    gamma,
                    link_cov,
                    measurement_var,
                    link_params,
                    d_mat_list=designs,
                    diagnostics=diagnostics,
                )
            if not converged:
                warn_unverified(
                    "The REML fit of the stress-conditional population of "
                    "path parameters (path_param_fixed and "
                    "path_param_link_cov)",
                    advice=_POPULATION_ADVICE,
                )
        return gamma, link_cov, sigma2, converged

    @staticmethod
    def _select_path_model(
        x_arr: npt.NDArray,
        y_arr: npt.NDArray,
        i_arr: npt.NDArray,
        units: npt.NDArray,
    ) -> tuple[PathModel, dict[str, float]]:
        """
        Select the registered path model with the smallest AICc over
        all units' measurements.

        Every unit is fitted with every candidate; the residual sums
        of squares are pooled under a common Gaussian error variance,
        so a candidate's AICc is
        ``N ln(RSS/N) + 2k + 2k(k+1)/(N - k - 1)`` with
        ``k = n_units * n_params + 1``. Candidates that cannot be
        fitted to every unit (domain violations, too few distinct
        times, non-convergence, or too few total measurements for the
        AICc correction) are excluded and scored ``nan``.
        """
        n_total = len(x_arr)
        rss_floor = n_total * np.finfo(float).eps * float(np.mean(y_arr**2))
        scores: dict[str, float] = {}
        for candidate in PATH_MODELS.values():
            n_params = len(candidate.parameter_names)
            k = n_params * len(units) + 1
            if n_total - k - 1 < 1:
                scores[candidate.name] = np.nan
                continue
            rss = 0.0
            try:
                for unit in units:
                    mask = i_arr == unit
                    x_unit, y_unit = x_arr[mask], y_arr[mask]
                    if len(np.unique(x_unit)) < n_params:
                        raise ValueError("too few distinct times")
                    params = candidate.fit(x_unit, y_unit)
                    residuals = y_unit - candidate.path(x_unit, *params)
                    if not np.isfinite(residuals).all():
                        raise ValueError("non-finite fit")
                    rss += float(residuals @ residuals)
            except Exception:
                scores[candidate.name] = np.nan
                continue
            rss = max(rss, rss_floor)
            scores[candidate.name] = (
                n_total * np.log(rss / n_total)
                + 2.0 * k
                + 2.0 * k * (k + 1.0) / (n_total - k - 1.0)
            )

        # The paths not defined at t <= 0 (power, logarithmic, ...) are left
        # out when there are readings there -- the baseline at t = 0, most
        # often -- and say so rather than vanish from the comparison (#663).
        n_nonpositive = int(np.sum(x_arr <= 0))
        if n_nonpositive:
            left_out = []
            for candidate in PATH_MODELS.values():
                try:
                    candidate.check_data(x_arr, np.ones_like(x_arr))
                except ValueError:
                    left_out.append(candidate.name)
            if left_out:
                warnings.warn(
                    "path='best' left out the {} path(s): they need "
                    "strictly positive times, and {} measurement(s) are at "
                    "t <= 0. Drop the t = 0 rows to compare them too.".format(
                        ", ".join(left_out), n_nonpositive
                    ),
                    stacklevel=caller_stacklevel(),
                )

        finite = {
            name: score for name, score in scores.items() if np.isfinite(score)
        }
        if not finite:
            raise ValueError(
                "path='best' could not fit any registered path model to "
                "every unit's measurements"
            )
        best_name = min(finite, key=lambda name: finite[name])
        best_model = next(
            model for model in PATH_MODELS.values() if model.name == best_name
        )
        return best_model, scores

    @takes_unit
    def fit_from_df(
        self,
        df: pd.DataFrame,
        x_col: str = "x",
        y_col: str | None = None,
        i_col: str = "i",
        Z_cols: str | list[str] | None = None,
        m_col: str | None = None,
        **fit_kwargs: Any,
    ) -> DegradationModel:
        """
        Fit a degradation analysis model from a DataFrame.

        The column arguments end in ``_col`` (``_cols`` for a list), as in
        every ``fit_from_df`` (principle 21).

        Parameters
        ----------
        df : DataFrame
            DataFrame with the degradation data.
        x_col : str, optional
            Column of the measurement times. Defaults to ``"x"``.
        y_col, m_col : str, optional
            Column of the degradation measurements (the readings'
            values): ``m_col``, or its other name ``y_col``, as in
            ``Measurements.from_dataframe``; giving both is a TypeError.
            Defaults to ``"y"``.
        i_col : str, optional
            Column of the unit identifiers. Defaults to ``"i"``.
        Z_cols : str or list of str, optional
            Column(s) of the stress covariates for accelerated degradation
            testing. When given, the selected columns are passed as ``Z`` to
            :meth:`fit`, fitting a covariate (ADT) life model. Their names
            are recorded on the model as ``Z_cols`` (and kept by
            ``to_dict``), so every method that takes ``Z`` also takes a
            DataFrame and selects these columns by name.
        **fit_kwargs
            Remaining arguments passed to :meth:`fit`: ``threshold``
            (required), and optionally ``path``, ``distribution``,
            ``how``, ``population_method``, ``links``, ``acceleration``,
            ``stress_ref``, ``running`` and ``censored_units``.

        Returns
        -------
        DegradationModel
            The fitted degradation model.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        refuse_column_names(fit_kwargs, "x", "y", "i")
        y_col = readings_column(m_col, y_col)
        cols = None
        if Z_cols is not None:
            cols = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
            fit_kwargs["Z"] = df[cols].to_numpy()
        # The columns name the life model's coefficients (#614)
        with covariate_columns(cols):
            model = self.fit(
                df[x_col].to_numpy(),
                df[y_col].to_numpy(),
                df[i_col].to_numpy(),
                **fit_kwargs,
            )
        # The names are kept so the model reads a DataFrame Z by them;
        # without them it would refuse one and tell the user to fit with
        # fit_from_df -- which they had done.
        model.Z_cols = cols
        if cols is not None and isinstance(
            model.life_model, ParametricRegressionModel
        ):
            # so ``model.life_model`` reads a DataFrame by name too
            model.life_model.feature_names = cols
        return model

    @staticmethod
    def _handle_Z(
        Z: npt.ArrayLike, i_arr: npt.NDArray, units: npt.NDArray
    ) -> npt.NDArray:
        """
        Reduce a per-measurement covariate array to one row per unit.

        ``Z`` is aligned to the measurement arrays (one row per measurement,
        like ``x``/``y``/``i``); a unit is tested at a single stress, so ``Z``
        must be constant within each unit. Returns a ``(n_units, n_cov)`` array
        aligned to ``units``.
        """
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        if Z_arr.ndim != 2:
            raise ValueError("Z must be one or two dimensional")
        if len(Z_arr) != len(i_arr):
            raise ValueError(
                "Z must have one row per measurement (same length as x, y, "
                "and i); got {} rows for {} measurements".format(
                    len(Z_arr), len(i_arr)
                )
            )
        if not np.isfinite(Z_arr).all():
            raise ValueError("Z must contain only finite values")

        Z_units = np.empty((len(units), Z_arr.shape[1]))
        for idx, unit in enumerate(units):
            rows = Z_arr[i_arr == unit]
            if not np.allclose(rows, rows[0]):
                raise ValueError(
                    "Z must be constant within each unit (unit {} has "
                    "varying covariates); a unit is tested at a single "
                    "stress. For a step-stress test, where a unit's stress "
                    "changes during the test, fit with "
                    "acceleration='clock'".format(unit)
                )
            Z_units[idx] = rows[0]
        # With one stress level (or a constant covariate, or one that is a
        # combination of the others) the stress effect is confounded with
        # the intercept: the regression life fit would return an arbitrary
        # coefficient, and ``links`` would split the log rate into an
        # invented stress effect. The clock and process fitters refuse this
        # too.
        design = np.column_stack([np.ones(len(Z_units)), Z_units])
        if np.linalg.matrix_rank(design) < Z_units.shape[1] + 1:
            raise ValueError(
                "the stress effect cannot be estimated: Z needs at least two "
                "distinct stress levels across the units, and no covariate "
                "may be constant or a combination of the others. Without "
                "stress variation, fit without Z."
            )
        return Z_units

    @staticmethod
    def _handle_xyi(
        x: npt.ArrayLike, y: npt.ArrayLike, i: npt.ArrayLike
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        return validate_xy(x, y, i)


DegradationAnalysis = DegradationAnalysis_()
