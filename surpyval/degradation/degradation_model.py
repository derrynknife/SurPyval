"""The fitted degradation model.

:class:`DegradationModel` is what ``DegradationAnalysis.fit`` returns (see
:mod:`surpyval.degradation.degradation_analysis`): the per-unit fitted
paths, their pseudo failure times, the life distribution fitted to them
and, where fitted, the population of path parameters. It predicts the
degradation path, a unit's failure time and remaining life, and the life
distribution's functions and bounds.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.integrate import quad

from surpyval import plotting
from surpyval._function_bounds import within_one
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.parametric.parametric import Parametric
from surpyval.univariate.regression.parametric_regression_model import (
    ParametricRegressionModel,
)
from surpyval.univariate.regression.tvc_schedule import StepSchedule
from surpyval.utils.linalg import psd_precision, psd_root
from surpyval.utils.no_maximum import maximum_entry, restored_maximum
from surpyval.utils.quantile_bounds import inverted_curve
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import check_paired_rows, keeps_query_shape
from surpyval.utils.units import axis_label
from surpyval.utils.validation import (
    BOUNDS,
    alpha_ci_error,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

from ._bounds import (
    analytic_cb,
    bootstrap_cb,
    life_parameter_covariance,
    refuse_analytic,
)
from ._clock import (
    HistoryClock,
    StressClock,
    covariates_by_name,
    stress_row,
)
from ._linear_passage import LinearPassage, linear_passage
from ._measurements import validate_xy
from .path_models import (
    PathModel,
    first_passage,
    get_path_model,
    path_model_key,
)
from .rul import InducedFailureDistribution, RULPrediction
from .stress import LinkedPathModel, stress_design


def _optional_list(arr: npt.NDArray | None) -> list | None:
    """``to_dict`` helper: an optional array as a nested list."""
    return None if arr is None else np.asarray(arr, dtype=float).tolist()


def _optional_array(value: list | None) -> npt.NDArray | None:
    """``from_dict`` helper: the inverse of :func:`_optional_list`."""
    return None if value is None else np.array(value, dtype=float)


def _life_fitter(life_model: Any) -> Any:
    """The fitter that produced ``life_model``, for refitting it.

    A regression model keeps its regression fitter as ``model``; a plain
    parametric model's fitter is its ``dist``. ``None`` if neither is
    there.
    """
    fitter = getattr(life_model, "model", None)
    if fitter is not None and _is_regression_fitter(fitter):
        return fitter
    return getattr(life_model, "dist", None)


def _is_regression_fitter(fitter: Any) -> bool:
    """True if ``fitter.fit`` takes a covariate matrix ``Z`` (i.e. it is one of
    the regression fitters -- AFT, PH, PO, additive hazards, accelerated
    life)."""
    try:
        return "Z" in inspect.signature(fitter.fit).parameters
    except (TypeError, ValueError):
        return False


def _path_at(
    path_model: PathModel, t: float, params: npt.NDArray
) -> npt.NDArray:
    """
    The path at the time ``t`` for each row of ``params`` (one parameter
    vector per row). Built-in paths broadcast over parameter arrays; a
    custom path that does not is evaluated row by row.
    """
    params = np.atleast_2d(np.asarray(params, dtype=float))
    with np.errstate(all="ignore"):
        try:
            out = np.asarray(path_model.path(t, *params.T), dtype=float)
            if out.shape == (len(params),):
                return out
        except Exception:
            pass
        return np.array(
            [float(np.ravel(path_model.path(t, *row))[0]) for row in params]
        )


def _failure_side(
    path_model: PathModel,
    params: npt.NDArray,
    crossings: npt.NDArray,
    threshold: float,
    y: npt.NDArray,
) -> float:
    """
    The side of the threshold a failed unit is on: ``+1`` when degradation
    rises through the threshold (failure is ``y >= threshold``), ``-1``
    when it falls through it.

    Read from the direction in which the paths of the units that do cross
    (``params`` rows with positive ``crossings``) pass through the
    threshold -- the majority, by a forward difference just after each
    crossing. Without a majority, the threshold's position relative to the
    data decides (a threshold above the typical measurement is reached by
    rising).
    """
    signs = []
    for row, t in zip(np.atleast_2d(params), np.atleast_1d(crossings)):
        with np.errstate(all="ignore"):
            before = float(np.ravel(path_model.path(t, *row))[0])
            after = float(
                np.ravel(path_model.path(t * (1.0 + 1e-6) + 1e-12, *row))[0]
            )
        signs.append(np.sign(after - before))
    total = float(np.nansum(signs))
    if total != 0:
        return float(np.sign(total))
    return 1.0 if threshold >= float(np.median(y)) else -1.0


def _past_by(
    path_model: PathModel,
    x: npt.NDArray,
    params: npt.NDArray,
    side: float,
    threshold: float,
) -> npt.NDArray:
    """For each row of path parameters, whether the path is on the failed
    side of the threshold at a unit's first reading after time 0, of its
    reading times ``x``; or at a first reading at 0, for a path that can
    turn back out of it by the next."""
    positive = x[x > 0]
    at = [float(positive.min()) if positive.size else float(np.min(x))]
    rows = np.atleast_2d(params)
    if (
        np.min(x) <= 0
        and path_model._crossings(threshold, *rows[0]) is not None
    ):
        at.append(0.0)
    out = np.zeros(len(rows), dtype=bool)
    with np.errstate(invalid="ignore"):
        for t in at:
            out |= side * (_path_at(path_model, t, rows) - threshold) >= 0
    return out


def _quantiles(samples: npt.NDArray, q: list[float]) -> npt.NDArray:
    """
    ``np.quantile`` of samples that may hold ``inf`` (paths that never
    reach the threshold): a quantile reaching into the ``inf`` mass is
    ``inf``. Plain ``np.quantile`` interpolates ``inf - inf`` there and
    returns ``nan`` with a RuntimeWarning.
    """
    samples = np.asarray(samples, dtype=float)
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return np.full(len(q), np.inf)
    big = np.finfo(float).max
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.quantile(np.where(np.isposinf(samples), big, samples), q)
    # an interpolation that touches the stand-in exceeds every finite draw
    return np.where(out > finite.max(), np.inf, out)


@names_its_missing_bounds
class DegradationModel(SerialisableMixin):
    """
    A fitted degradation analysis model.

    This is the model object returned by
    :meth:`DegradationAnalysis.fit`. It holds the per-unit fitted
    degradation paths, the pseudo failure times extrapolated from them,
    and the lifetime distribution fitted to those pseudo failure times.
    The usual lifetime functions (``sf``, ``ff``, ``df``, ``hf``,
    ``Hf``, ``qf``, ``mean``, ``random``) are forwarded to the fitted
    life model, and the failure time of a new, partially observed unit
    can be estimated from its trajectory with
    :meth:`predict_failure_time` / :meth:`predict_remaining_life`.

    Parameters
    ----------
    x, y, i : ndarray
        The degradation data: measurement times, measurements, and the
        unit each measurement belongs to.
    units : ndarray
        The distinct unit identifiers.
    threshold : float
        The degradation level at which a unit is considered failed.
    path_model : PathModel
        The degradation path model fitted to each unit.
    path_params : ndarray
        Per-unit fitted path parameters, one row per entry of
        ``units``.
    pseudo_failure_times : ndarray
        Per-unit pseudo failure time: the extrapolated threshold
        crossing time; the unit's last observed time for a unit whose
        path never reaches the threshold; its first (positive)
        measurement time for a unit already past the threshold there.
    c : ndarray
        Per-unit censor flags: 0 where the fitted path crosses the
        threshold at a positive time, 1 (right censored) where it never
        reaches it, or where a crossing past the unit's last reading was
        censored there (``running="censor"`` or ``censored_units``), -1
        (left censored: failed before its first measurement) where the
        path is already past the threshold at the first measurement,
        having crossed at or before time zero.
    life_model : Parametric
        The lifetime distribution fitted to the pseudo failure times.
    measurement_var : float
        Pooled estimate of the measurement-error variance around the
        per-unit paths (the per-unit residual sums of squares over the
        total residual degrees of freedom). Zero when every unit has
        exactly as many measurements as path parameters.
    path_param_mean : ndarray
        Mean of the per-unit fitted path parameters: the estimated
        population mean path.
    path_param_cov : ndarray
        Noise-corrected estimate of the *between-unit* covariance of
        the true path parameters (Lu-Meeker two-stage): the sample
        covariance of the per-unit estimates minus the average
        least-squares estimation covariance, projected onto the
        positive semi-definite cone.
    path_param_sample_cov : ndarray
        The raw (uncorrected) sample covariance of the per-unit
        fitted path parameters. This overstates the between-unit
        variability because each per-unit estimate also carries
        least-squares estimation noise.
    population_method : str
        How the population estimates (``measurement_var``,
        ``path_param_mean``, ``path_param_cov``) were obtained:
        ``"moments"`` (two-stage correction) or ``"reml"``.
    path_selection : dict or None
        When fitted with ``path="best"``, the AICc score of every
        candidate path model (``nan`` for candidates that could not be
        fitted to every unit); ``None`` otherwise. The fitted
        ``path_model`` is the candidate with the smallest score. The
        keys are the models' display names (``"Offset Exponential"``),
        not the ``path=`` strings.
    Z : ndarray or None
        The stresses of an accelerated model: one row per unit (aligned
        to ``units``) for a model fitted with ``Z`` alone or with
        ``links``; for a step-stress (``acceleration="clock"``) model the
        stress rows as given, one per measurement (aligned to ``x``).
        ``None`` for a model fitted without stress.
    links : dict or None
        When the path parameters were modelled against stress
        (``links`` given to :meth:`DegradationAnalysis.fit`), the
        stress-dependent parameters and their links; ``None``
        otherwise. With ``links`` the population of path parameters is
        stress-conditional, on the link scale: ``eta_i = D(z_i) gamma
        + u_i`` with ``u_i ~ MVN(0, Sigma)`` and ``theta_i = h(eta_i)``.
    path_param_fixed : ndarray or None
        The fixed effects ``gamma`` of the stress-conditional population
        model, labelled by ``path_param_fixed_names``: for every path
        parameter its link-scale intercept, followed (for the
        stress-dependent ones) by its coefficient on each covariate.
    path_param_fixed_names : list of str or None
        Labels for ``path_param_fixed``: the link-scale parameter name
        (``"log(b)"`` for a log link) and ``"<name>:Z<j>"`` for the
        coefficient on covariate ``j``.
    path_param_link_cov : ndarray or None
        The between-unit covariance ``Sigma`` of the link-scale path
        parameters *given* the stress -- the scatter left after the
        stress effect is removed, unlike the pooled ``path_param_cov``
        which mixes the stress levels.
    acceleration : str or None
        ``"clock"`` when stress was modelled as speeding up the clock of
        every unit's path (``acceleration="clock"`` in
        :meth:`DegradationAnalysis.fit`); ``None`` otherwise. The path
        parameters, their population, the pseudo failure times and the
        life model are then all on the reference-stress clock, and ``Z``
        holds the stress rows aligned to ``x``.
    gamma : ndarray or None
        The stress coefficients of the clock: a unit at stress ``z`` ages
        ``exp(gamma' (z - stress_ref))`` times faster than at the
        reference stress.
    stress_ref : ndarray or None
        The reference stress of the clock.
    Z_cols : list of str or None
        The covariate columns of a model fitted with
        :meth:`DegradationAnalysis.fit_from_df`: every method that takes
        ``Z`` then also takes a DataFrame and selects these columns by
        name. ``None`` for a model fitted from arrays, which refuses a
        DataFrame.
    running : str
        How a unit short of the threshold at its last reading, whose path
        crosses after it, was counted: ``"extrapolate"`` (a failure at the
        crossing) or ``"censor"`` (censored at its last reading); see
        :meth:`DegradationAnalysis.fit`.
    censored_units : list or None
        The units given as ``censored_units`` to the fit (censored at
        their last reading, or at the time in ``censored_at``), or
        ``None``.
    censored_at : dict or None
        ``{unit: time}`` for the units of ``censored_units`` given a time
        they were still running at, after their last reading (censored
        there), or ``None`` where no unit was.
    extrapolated : ndarray of bool or None
        Per unit (aligned to ``units``): True where its failure time is
        a crossing extrapolated past its last reading, not seen within
        its readings. The summary counts them. ``None`` for a clock model
        restored from a dictionary saved before the flag was kept.
    maximum : str
        Whether the population fit, the likelihood that this model itself
        maximises, reached a maximum: ``"not proven"`` where it passes the
        checks at the point it reports, ``"unverified"`` where it does not
        (it warned), and ``"not applicable"`` with
        ``population_method="moments"``, which maximises none. For a path
        that is not linear in its parameters it is the likelihood of the
        last linearisation. The life distribution's own fit has its own:
        ``life_model.maximum``.

    Examples
    --------
    Eight units, each degrading linearly at its own rate and measured
    ten times, fail when the measurement reaches 450:

    >>> import numpy as np
    >>> from surpyval.degradation import DegradationAnalysis
    >>> rng = np.random.default_rng(1)
    >>> x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    >>> i = np.repeat(np.arange(8), 10)
    >>> a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    >>> b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    >>> y = a + b * x + rng.normal(0, 3.0, x.size)
    >>> model = DegradationAnalysis.fit(x, y, i, threshold=450)
    >>> model.pseudo_failure_times.round(1)
    array([1393.1, 1377.5, 1455.4, 1358.9, 1673.9, 1495.6, 1592.4, 1334. ])

    A Weibull is fitted to those, and the lifetime functions use it:

    >>> model.life_model.params.round(3)
    array([1515.035,   12.785])
    >>> model.sf([1200, 1500]).round(4)
    array([0.9505, 0.4147])
    """

    x: npt.NDArray
    y: npt.NDArray
    i: npt.NDArray
    units: npt.NDArray
    threshold: float
    path_model: PathModel
    path_params: npt.NDArray
    pseudo_failure_times: npt.NDArray
    c: npt.NDArray
    #: A plain ``Parametric`` life model, or the regression model
    #: for an accelerated (covariate) fit.
    life_model: Any
    measurement_var: float
    path_param_mean: npt.NDArray
    path_param_cov: npt.NDArray
    path_param_sample_cov: npt.NDArray
    population_method: str
    path_selection: dict[str, float] | None
    #: Per-unit covariates when fitted as an accelerated-degradation model
    #: (``Z`` given to :meth:`DegradationAnalysis.fit`); ``None`` otherwise.
    Z: npt.NDArray | None
    links: dict[str, str] | None
    path_param_fixed: npt.NDArray | None
    path_param_fixed_names: list[str] | None
    path_param_link_cov: npt.NDArray | None
    acceleration: str | None
    gamma: npt.NDArray | None
    stress_ref: npt.NDArray | None
    Z_cols: list[str] | None
    running: str
    censored_units: list | None
    censored_at: dict | None
    extrapolated: npt.NDArray | None
    maximum: str
    # Recorded after construction so the bootstrap bounds can rerun the fit.
    _distribution: Any
    _how: str

    def __init__(
        self,
        x: npt.NDArray,
        y: npt.NDArray,
        i: npt.NDArray,
        units: npt.NDArray,
        threshold: float,
        path_model: Any,
        path_params: npt.NDArray,
        pseudo_failure_times: npt.NDArray,
        c: npt.NDArray,
        life_model: Any,
        measurement_var: float,
        path_param_mean: npt.NDArray,
        path_param_cov: npt.NDArray,
        path_param_sample_cov: npt.NDArray,
        population_method: str,
        path_selection: dict | None = None,
        Z: npt.NDArray | None = None,
        links: dict[str, str] | None = None,
        path_param_fixed: npt.NDArray | None = None,
        path_param_fixed_names: list[str] | None = None,
        path_param_link_cov: npt.NDArray | None = None,
        acceleration: str | None = None,
        gamma: npt.ArrayLike | None = None,
        stress_ref: npt.ArrayLike | None = None,
        Z_cols: list[str] | None = None,
        running: str = "extrapolate",
        censored_units: list | None = None,
        censored_at: dict | None = None,
        extrapolated: npt.ArrayLike | None = None,
        maximum: str = "unknown",
    ) -> None:
        self.maximum = maximum
        self.x = x
        self.y = y
        self.i = i
        self.units = units
        self.threshold = threshold
        self.path_model = path_model
        self.path_params = path_params
        self.pseudo_failure_times = pseudo_failure_times
        self.c = c
        self.life_model = life_model
        self.measurement_var = measurement_var
        self.path_param_mean = path_param_mean
        self.path_param_cov = path_param_cov
        self.path_param_sample_cov = path_param_sample_cov
        self.population_method = population_method
        self.path_selection = path_selection
        self.Z = Z
        self.links = links
        self.path_param_fixed = path_param_fixed
        self.path_param_fixed_names = path_param_fixed_names
        self.path_param_link_cov = path_param_link_cov
        self.acceleration = acceleration
        self.gamma = _optional_array(
            None if gamma is None else np.atleast_1d(gamma).tolist()
        )
        self.stress_ref = _optional_array(
            None if stress_ref is None else np.atleast_1d(stress_ref).tolist()
        )
        self.Z_cols = None if Z_cols is None else list(Z_cols)
        self.running = running
        self.censored_units = (
            None if censored_units is None else list(censored_units)
        )
        self.censored_at = (
            None
            if not censored_at
            else {unit: float(time) for unit, time in censored_at.items()}
        )
        self.extrapolated = (
            None
            if extrapolated is None
            else np.asarray(extrapolated, dtype=bool)
        )
        self._unit_index = {unit: idx for idx, unit in enumerate(units)}

    # -- serialisation -----------------------------------------------------

    @staticmethod
    def _life_model_to_dict(life_model: Any) -> dict:
        out = life_model.to_dict()
        out["_life_class"] = (
            "ParametricRegressionModel"
            if isinstance(life_model, ParametricRegressionModel)
            else "Parametric"
        )
        return out

    @staticmethod
    def _life_model_from_dict(life_dict: dict) -> Any:
        life_dict = dict(life_dict)
        life_class = life_dict.pop("_life_class")
        if life_class == "ParametricRegressionModel":
            return ParametricRegressionModel.from_dict(life_dict)
        return Parametric.from_dict(life_dict)

    def to_dict(self) -> dict:
        """
        Serialise this fitted degradation model to a plain, JSON-serialisable
        dict.

        Everything needed to rebuild the model is stored: the raw measurement
        data, the path model (by name) and its per-unit fitted parameters, the
        pseudo failure times and censor flags, the fitted life model (its own
        ``to_dict``), and the population summaries. The restored model
        reproduces the life predictions and per-unit paths, and (because the
        raw data is kept) its bootstrap confidence bounds too.

        See Also
        --------
        from_dict, to_json, from_json
        """
        return stamp_schema(
            {
                "model": "DegradationModel",
                "x": np.asarray(self.x, dtype=float).tolist(),
                "y": np.asarray(self.y, dtype=float).tolist(),
                "i": np.asarray(self.i).tolist(),
                "units": np.asarray(self.units).tolist(),
                "threshold": float(self.threshold),
                # The registry key (what ``path=`` accepts), not the
                # display name: the two differ for some models
                # ("offset-exponential" vs "Offset Exponential").
                "path_model": path_model_key(self.path_model),
                "path_params": np.asarray(
                    self.path_params, dtype=float
                ).tolist(),
                "pseudo_failure_times": np.asarray(
                    self.pseudo_failure_times, dtype=float
                ).tolist(),
                "c": np.asarray(self.c).tolist(),
                "life_model": self._life_model_to_dict(self.life_model),
                "measurement_var": float(self.measurement_var),
                "path_param_mean": np.asarray(
                    self.path_param_mean, dtype=float
                ).tolist(),
                "path_param_cov": np.asarray(
                    self.path_param_cov, dtype=float
                ).tolist(),
                "path_param_sample_cov": np.asarray(
                    self.path_param_sample_cov, dtype=float
                ).tolist(),
                "population_method": self.population_method,
                "path_selection": self.path_selection,
                "Z": None if self.Z is None else np.asarray(self.Z).tolist(),
                "how": self._how,
                "links": None if self.links is None else dict(self.links),
                "path_param_fixed": _optional_list(self.path_param_fixed),
                "path_param_fixed_names": (
                    None
                    if self.path_param_fixed_names is None
                    else list(self.path_param_fixed_names)
                ),
                "path_param_link_cov": _optional_list(
                    self.path_param_link_cov
                ),
                **self._clock_dict(),
                **self._running_dict(),
                **maximum_entry(self.maximum),
                # only for a model fitted with named covariates, so other
                # dicts are unchanged (an older reader ignores the key)
                **({} if self.Z_cols is None else {"Z_cols": self.Z_cols}),
            }
        )

    def _running_dict(self) -> dict:
        """How units short of the threshold were counted, for
        :meth:`to_dict`: which units' failure times are extrapolated past
        their last reading, and ``running`` and ``censored_units`` where
        they are not the defaults (an older reader ignores the keys)."""
        out: dict = {}
        if self.extrapolated is not None:
            out["extrapolated"] = self.extrapolated.tolist()
        if self.running != "extrapolate":
            out["running"] = self.running
        if self.censored_units is not None:
            out["censored_units"] = np.asarray(self.censored_units).tolist()
        if self.censored_at is not None:
            # pairs, not a mapping: a unit's label need not be a string
            out["censored_at"] = [
                [np.asarray(unit).tolist(), time]
                for unit, time in self.censored_at.items()
            ]
        return out

    def _clock_dict(self) -> dict:
        """The clock's entries for :meth:`to_dict` (none for other models,
        whose dicts are unchanged)."""
        if self.acceleration is None:
            return {}
        return {
            "acceleration": self.acceleration,
            "gamma": _optional_list(self.gamma),
            "stress_ref": _optional_list(self.stress_ref),
        }

    @classmethod
    def from_dict(cls, model_dict: dict) -> DegradationModel:
        """
        Rebuild a degradation model from a :meth:`to_dict` dictionary.

        The path model is resolved by name (its ``PATH_MODELS`` key, or
        the display name that older dictionaries stored) and the life
        model by its own ``from_dict``; both are restricted to the known
        types.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(
            model_dict, "DegradationModel", "a degradation model"
        )
        Z = model_dict.get("Z")
        out = cls(
            x=np.array(model_dict["x"], dtype=float),
            y=np.array(model_dict["y"], dtype=float),
            i=np.array(model_dict["i"]),
            units=np.array(model_dict["units"]),
            threshold=float(model_dict["threshold"]),
            path_model=get_path_model(model_dict["path_model"]),
            path_params=np.array(model_dict["path_params"], dtype=float),
            pseudo_failure_times=np.array(
                model_dict["pseudo_failure_times"], dtype=float
            ),
            c=np.array(model_dict["c"]),
            life_model=cls._life_model_from_dict(model_dict["life_model"]),
            measurement_var=float(model_dict["measurement_var"]),
            path_param_mean=np.array(
                model_dict["path_param_mean"], dtype=float
            ),
            path_param_cov=np.array(model_dict["path_param_cov"], dtype=float),
            path_param_sample_cov=np.array(
                model_dict["path_param_sample_cov"], dtype=float
            ),
            population_method=model_dict["population_method"],
            path_selection=model_dict.get("path_selection"),
            Z=None if Z is None else np.array(Z, dtype=float),
            links=model_dict.get("links"),
            path_param_fixed=_optional_array(
                model_dict.get("path_param_fixed")
            ),
            path_param_fixed_names=model_dict.get("path_param_fixed_names"),
            path_param_link_cov=_optional_array(
                model_dict.get("path_param_link_cov")
            ),
            acceleration=model_dict.get("acceleration"),
            gamma=model_dict.get("gamma"),
            stress_ref=model_dict.get("stress_ref"),
            Z_cols=model_dict.get("Z_cols"),
            running=model_dict.get("running", "extrapolate"),
            censored_units=model_dict.get("censored_units"),
            censored_at=(
                None
                if model_dict.get("censored_at") is None
                else {
                    (tuple(unit) if isinstance(unit, list) else unit): time
                    for unit, time in model_dict["censored_at"]
                }
            ),
            extrapolated=model_dict.get("extrapolated"),
            maximum=restored_maximum(
                model_dict,
                (
                    "unknown"
                    if model_dict["population_method"] == "reml"
                    else "not applicable"
                ),
            ),
        )
        if out.extrapolated is None and out.acceleration is None:
            # saved before the flag was kept: a failure time past the
            # unit's last reading (the clock's times are not the readings')
            last = np.array([out.x[out.i == unit].max() for unit in out.units])
            out.extrapolated = (out.c == 0) & (out.pseudo_failure_times > last)
        # Recorded so bootstrap bounds can rerun the pipeline. The fitter is
        # not serialised as such, but the restored life model carries it:
        # a regression life model keeps its regression fitter (e.g.
        # ``WeibullPH`` or ``AFT(Weibull)``), a plain one its distribution.
        # Leaving this as None made every bootstrap refit fail after a
        # reload.
        out._distribution = _life_fitter(out.life_model)
        out._how = model_dict.get("how", "MLE")
        return out

    @property
    def is_accelerated(self) -> bool:
        """True when life depends on stress: the life model is a covariate
        (ADT) regression model, or stress accelerates the clock
        (``acceleration="clock"``)."""
        return self._is_clock or isinstance(
            self.life_model, ParametricRegressionModel
        )

    @property
    def _is_clock(self) -> bool:
        return self.acceleration == "clock"

    @property
    def _failure_side(self) -> float:
        """``+1`` if failure is degradation at or above the threshold,
        ``-1`` if at or below it (from the units that cross)."""
        events = self.c == 0
        return _failure_side(
            self.path_model,
            self.path_params[events],
            self.pseudo_failure_times[events],
            self.threshold,
            self.y,
        )

    @property
    def _start_time(self) -> float:
        """The earliest positive measurement time of the training data, on
        the path's clock: a path already past the threshold by then has
        failed "at time zero"."""
        if self._is_clock:
            taus = np.concatenate(
                [
                    self._unit_clock(unit, self.x[self.i == unit])
                    for unit in self.units
                ]
            )
        else:
            taus = np.asarray(self.x, dtype=float)
        positive = taus[taus > 0]
        return float(positive.min()) if positive.size else np.nan

    def _past_threshold(
        self, t_ref: float, params: npt.NDArray
    ) -> npt.NDArray:
        """For each row of path parameters, whether the path is already on
        the failed side of the threshold at the time ``t_ref``."""
        if not np.isfinite(t_ref):
            return np.zeros(len(np.atleast_2d(params)), dtype=bool)
        level = _path_at(self.path_model, t_ref, params)
        with np.errstate(invalid="ignore"):
            return self._failure_side * (level - self.threshold) >= 0

    def _past_by(self, x: npt.NDArray, params: npt.NDArray) -> npt.NDArray:
        """For each row of path parameters, whether a unit read at the
        times ``x`` had failed by its first reading (:func:`_past_by`)."""
        return _past_by(
            self.path_model, x, params, self._failure_side, self.threshold
        )

    def _passage(self, x: npt.NDArray, *params: Any) -> npt.NDArray:
        """The failure time of a unit read at the times ``x``, on the
        path's clock (``path_models.first_passage``)."""
        return first_passage(
            self.path_model,
            self.threshold,
            float(np.min(x)),
            lambda: self._failure_side,
            *params,
        )

    def acceleration_factor(self, Z: Any) -> float:
        """
        How much faster a unit ages at stress ``Z`` than at the reference
        stress: ``exp(gamma' (z - stress_ref))``, for a model fitted with
        ``acceleration="clock"``.

        A unit held at ``Z`` degrades along its path this many times
        faster, and a life at the reference stress divides by it to give
        the life at ``Z``.

        Parameters
        ----------
        Z : array like or DataFrame
            One stress row (``nan`` for a missing value gives ``nan``); a
            one-row DataFrame for a model fitted with ``fit_from_df``.
        """
        if not self._is_clock or self.gamma is None:
            raise ValueError(
                "acceleration_factor is defined for a model fitted with "
                "acceleration='clock'"
            )
        assert self.stress_ref is not None
        z = stress_row(self._covariates(Z), self.gamma.size, allow_nan=True)
        return float(np.exp(self.gamma @ (z - self.stress_ref)))

    def _covariates(self, Z: Any) -> Any:
        """``Z`` as an array: a DataFrame is read by the covariate names
        recorded by ``fit_from_df`` (and refused without them)."""
        return covariates_by_name(
            Z, self.Z_cols, "DegradationAnalysis.fit_from_df"
        )

    def _clock(self, Z: Any) -> StressClock:
        """The clock for stress ``Z`` (a row or a StepSchedule)."""
        if Z is None:
            raise ValueError(
                "This step-stress (acceleration='clock') model's life "
                "depends on stress; pass Z -- one stress row for a constant "
                "stress, or a StepSchedule for a stress profile."
            )
        assert self.gamma is not None
        return StressClock(
            self.acceleration_factor, self.gamma.size, self._covariates(Z)
        )

    def _unit_clock(self, unit: Any, t: npt.NDArray) -> npt.NDArray:
        """
        A training unit's reference-stress time at calendar times ``t``,
        from its recorded stress history; beyond its last measurement the
        last stress is held.
        """
        assert self.Z is not None
        mask = np.flatnonzero(self.i == unit)
        order = mask[np.argsort(self.x[mask], kind="stable")]
        x_unit = self.x[order]
        rates = np.array([self.acceleration_factor(z) for z in self.Z[order]])
        tau = np.cumsum(np.diff(np.concatenate([[0.0], x_unit])) * rates)
        knots_t = np.concatenate([[0.0], x_unit])
        knots_tau = np.concatenate([[0.0], tau])
        t = np.asarray(t, dtype=float)
        out = np.interp(t, knots_t, knots_tau)
        beyond = t > x_unit[-1]
        return np.where(beyond, tau[-1] + rates[-1] * (t - x_unit[-1]), out)

    def _unit_calendar_time(self, unit: Any, tau: float) -> float:
        """The calendar time at which a training unit's clock reads ``tau``
        (the inverse of :meth:`_unit_clock`)."""
        assert self.Z is not None
        mask = np.flatnonzero(self.i == unit)
        order = mask[np.argsort(self.x[mask], kind="stable")]
        x_unit = self.x[order]
        knots_t = np.concatenate([[0.0], x_unit])
        knots_tau = self._unit_clock(unit, knots_t)
        if tau <= knots_tau[-1]:
            return float(np.interp(tau, knots_tau, knots_t))
        rate = self.acceleration_factor(self.Z[order][-1])
        return float(x_unit[-1] + (tau - knots_tau[-1]) / rate)

    def _history_clock(
        self, x: npt.NDArray, Z: Any, Z_future: Any
    ) -> HistoryClock | None:
        """
        A new unit's clock for the trajectory methods: from its measured
        stress history ``Z`` and, after its last measurement, ``Z_future``.
        ``None`` for a model without a clock, which refuses both.
        """
        if not self._is_clock:
            if Z_future is not None:
                raise ValueError(
                    "Z_future is the stress from now on for a step-stress "
                    "(acceleration='clock') model; this model has no clock"
                )
            return None
        if Z is None:
            raise ValueError(
                "This step-stress (acceleration='clock') model needs the new "
                "unit's stress history: pass Z with one row per measurement "
                "(the stress over the interval ending at it, as at fit), or "
                "one row for a constant stress"
            )
        assert self.gamma is not None
        q = self.gamma.size
        Z_arr = np.asarray(self._covariates(Z), dtype=float)
        if Z_arr.size == q:
            Z_arr = np.tile(Z_arr.reshape(1, q), (len(x), 1))
        elif Z_arr.ndim == 1 and q == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        if Z_arr.shape != (len(x), q):
            raise ValueError(
                "Z must have one row of {} covariate(s) per measurement, or "
                "be a single row; got shape {} for {} measurements".format(
                    q, np.shape(Z), len(x)
                )
            )
        if not np.isfinite(Z_arr).all():
            raise ValueError("Z must contain only finite values")
        Z_future = self._covariates(Z_future)
        if Z_future is not None and not isinstance(Z_future, StepSchedule):
            # the stress this one unit will run at: a missing value is
            # refused, not carried through as nan
            stress_row(Z_future, q)
        if (x < 0).any():
            raise ValueError(
                "With a step-stress model the measurement times must be "
                "non-negative: the unit's clock starts at time zero"
            )
        return HistoryClock(x, Z_arr, self.acceleration_factor, q, Z_future)

    @property
    def _reg(self) -> ParametricRegressionModel:
        """The life model viewed as a regression model (accelerated only)."""
        return cast(ParametricRegressionModel, self.life_model)

    def _predict_Z(self, Z: Any) -> Any:
        """Validate the covariate argument for the prediction methods: an
        accelerated model needs a stress vector ``Z``; a plain model rejects
        one."""
        if self.is_accelerated:
            if Z is None:
                raise ValueError(
                    "This is an accelerated-degradation (covariate) model; "
                    "pass the covariate vector Z (the stress conditions) to "
                    "predict life."
                )
            return self._covariates(Z)
        if Z is not None:
            raise ValueError(
                "This degradation model has no covariates; do not pass Z."
            )
        return None

    def path(self, x: npt.ArrayLike, unit: Any) -> npt.NDArray:
        """
        Evaluate the fitted degradation path of ``unit`` at ``x``.

        For a step-stress (``acceleration="clock"``) model ``x`` is
        calendar time: the path is evaluated on the unit's
        reference-stress clock, from its recorded stress history (the last
        stress held beyond its last measurement).
        """
        if unit not in self._unit_index:
            raise ValueError(
                "unit {!r} is not one of the model's units; units holds "
                "the identifiers it was fitted with".format(unit)
            )
        idx = self._unit_index[unit]
        if self._is_clock:
            x = self._unit_clock(unit, np.asarray(x, dtype=float))
        return self.path_model.path(x, *self.path_params[idx])

    # -- the stress-conditional path population (``links``) ----------------

    def _stress_row(self, Z: Any, allow_nan: bool = False) -> npt.NDArray:
        """Validate one stress row for the stress-conditional population;
        ``allow_nan`` lets a missing value through (to give ``nan``)."""
        if (
            self.links is None
            or self.path_param_fixed is None
            or self.Z is None
        ):
            raise ValueError(
                "This model's path parameters were not modelled against "
                "stress, so there is no stress-conditional path population; "
                "fit with links (e.g. links={'b': 'log'}) alongside Z to get "
                "one."
            )
        if Z is None:
            raise ValueError(
                "This model's path parameters depend on stress; pass the "
                "stress vector Z at which to predict."
            )
        z = np.asarray(self._covariates(Z), dtype=float)
        if z.ndim == 2 and z.shape[0] == 1:
            z = z[0]
        z = np.atleast_1d(z)
        n_cov = self.Z.shape[1]
        if z.shape != (n_cov,):
            raise ValueError(
                "Z must be a single stress row with {} covariate(s), like one "
                "row of the Z the model was fitted with; got shape {}".format(
                    n_cov, z.shape
                )
            )
        if not np.isfinite(z[~np.isnan(z)] if allow_nan else z).all():
            raise ValueError("Z must contain only finite values")
        return z

    def _stress_prior(
        self, Z: Any, allow_nan: bool = False
    ) -> tuple[LinkedPathModel, npt.NDArray, npt.NDArray]:
        """The link-scale path population at stress ``Z``: the linked path
        model, the mean ``D(z) gamma`` and the covariance ``Sigma``."""
        z = self._stress_row(Z, allow_nan)
        assert self.links is not None and self.path_param_fixed is not None
        design = stress_design(z, self.links, self.path_model.parameter_names)
        mean = design @ np.asarray(self.path_param_fixed, dtype=float)
        cov = np.asarray(self.path_param_link_cov, dtype=float)
        return LinkedPathModel(self.path_model, self.links), mean, cov

    def path_param_link_mean(self, Z: Any) -> npt.NDArray:
        r"""
        Mean of the path parameters at stress ``Z``, on the link scale.

        For a model fitted with ``links`` this is
        :math:`D(z)\,\gamma` -- the population mean of the link-scale
        path parameters ``eta`` for a unit tested at stress ``Z``. The
        parameters are in path order, named like the intercepts in
        ``path_param_fixed_names`` (``"log(b)"`` for a log-linked
        ``b``). The between-unit covariance around it is
        ``path_param_link_cov``, the same at every stress.

        Parameters
        ----------
        Z : array like or DataFrame
            One stress row, with as many covariates as the model was
            fitted with (a one-row DataFrame for a model fitted with
            ``fit_from_df``). A missing (``nan``) covariate makes the
            parameters that depend on it ``nan``.

        Returns
        -------
        ndarray
            The link-scale mean path parameters at ``Z``.
        """
        return self._stress_prior(Z, allow_nan=True)[1]

    def path_param_median(self, Z: Any) -> npt.NDArray:
        r"""
        Median path parameters at stress ``Z``, on their natural scale.

        Each link is monotone and each link-scale parameter is normal,
        so mapping the link-scale mean through the links gives every
        parameter's population median exactly: :math:`h(D(z)\,\gamma)`.
        For a log-linked rate that is the geometric-mean rate at ``Z``
        (the rate's population mean is larger, by the log-normal
        factor). Evaluate the typical path at a stress with
        ``model.path_model.path(t, *model.path_param_median(Z))``.

        Parameters
        ----------
        Z : array like or DataFrame
            One stress row, with as many covariates as the model was
            fitted with (a one-row DataFrame for a model fitted with
            ``fit_from_df``). A missing (``nan``) covariate makes the
            parameters that depend on it ``nan``.

        Returns
        -------
        ndarray
            The median path parameters at ``Z``, in path order.
        """
        linked, mean, _ = self._stress_prior(Z, allow_nan=True)
        return linked.to_natural(mean)

    def predict_failure_time(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        Z: Any = None,
        Z_future: Any = None,
    ) -> float:
        """
        Estimate the failure time of a new unit from its (partial)
        degradation trajectory.

        Fits this model's path model to the new unit's measurements
        and extrapolates the fitted path to this model's failure
        threshold, exactly as was done for each unit during fitting.

        Parameters
        ----------
        x : array like
            Times at which the new unit's measurements were taken.
        y : array like
            The new unit's degradation measurements.
        Z : array like, optional
            For a step-stress (``acceleration="clock"``) model, required:
            the new unit's stress history, one row per measurement (the
            stress over the interval ending at it), or one row for a
            constant stress. The path is fitted on the unit's clock.
        Z_future : array like or StepSchedule, optional
            For a step-stress model, the stress from the last measurement on:
            one row, or a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
            whose time zero is the last measurement. Defaults to holding the
            last stress.

        Returns
        -------
        float
            The time at which the new unit's fitted path reaches the
            threshold. This can be smaller than the last observed time
            if the trajectory has already crossed the threshold. A
            trajectory already past the threshold at its first
            measurement returns the non-positive time at which its fitted
            path crossed (``0`` if the path is past the threshold
            throughout, and for a step-stress model, whose clock starts
            at zero). Returns ``nan`` (with a warning) if the fitted path
            never reaches the threshold.
        """
        x_arr, y_arr = self._handle_new_trajectory(x, y)
        if Z is not None and not self._is_clock:
            raise ValueError(
                "predict_failure_time takes Z only for a step-stress "
                "(acceleration='clock') model"
            )
        clock = self._history_clock(x_arr, Z, Z_future)
        path_x = x_arr if clock is None else clock.tau
        params = self.path_model.fit(path_x, y_arr)
        t = float(self._passage(path_x, *params))
        if not (np.isfinite(t) and t > 0):
            if (path_x > 0).any() and self._past_by(path_x, params)[0]:
                # Already past the threshold at its first measurement: the
                # fitted path crossed at or before time zero. A plain model
                # reports that (non-positive) crossing time; the clock of a
                # step-stress model starts at zero, so it reports 0.
                if clock is not None or not np.isfinite(t):
                    return 0.0
                return t
            warnings.warn(
                "The fitted degradation path of the new trajectory never "
                "reaches the threshold {}; returning nan".format(
                    self.threshold
                ),
                stacklevel=caller_stacklevel(),
            )
            return float("nan")
        if clock is not None:
            return float(clock.calendar(t))
        return t

    def predict_remaining_life(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        Z: Any = None,
        Z_future: Any = None,
    ) -> float:
        """
        Estimate the remaining life of a new unit from its (partial)
        degradation trajectory.

        This is :meth:`predict_failure_time` minus the new unit's last
        observed time. A negative value means the fitted path crossed
        the threshold before the last observation (the unit is
        predicted to have already failed); ``nan`` (with a warning)
        means the fitted path never reaches the threshold. ``Z`` and
        ``Z_future`` are as for :meth:`predict_failure_time`.
        """
        x_arr, y_arr = self._handle_new_trajectory(x, y)
        return self.predict_failure_time(
            x_arr, y_arr, Z=Z, Z_future=Z_future
        ) - float(x_arr.max())

    def predict_rul(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        *,
        Z: Any = None,
        Z_future: Any = None,
        alpha_ci: float = 0.05,
        n_samples: int = 10_000,
        random_state: int | None = None,
    ) -> RULPrediction:
        """
        Bayesian remaining-useful-life prediction for a new unit.

        The population distribution of path parameters estimated at
        fit time (``path_param_mean``, ``path_param_cov``) is used as
        a prior, the new unit's measurements as the likelihood (with
        the pooled ``measurement_var`` as the noise variance), and the
        Gaussian posterior of the unit's path parameters is pushed
        through the threshold crossing. The posterior
        is exact (conjugate) for path models that are linear in their
        parameters, and an iterated-linearisation (Laplace)
        approximation otherwise.

        For the ``Linear``, ``Logarithmic`` and ``LloydLipow`` paths
        (without ``links``) the failure time's distribution is known, and
        the medians, intervals and probabilities are calculated from it.
        For the others they are those of ``n_samples`` Monte Carlo draws.

        The population is taken as known, at its estimates. With few
        units it is not, and the interval is too short:
        ``DegradationAnalysis.fit_bayes`` gives one that averages over the
        population too.

        Compared to :meth:`predict_failure_time`, this shrinks short
        or noisy trajectories toward the population instead of
        trusting the raw extrapolation, works from a single
        measurement, and returns credible intervals. With many
        measurements the posterior concentrates on the least-squares
        fit and the two agree.

        Parameters
        ----------
        x : array like
            Times at which the new unit's measurements were taken.
            One or more measurements are required.
        y : array like
            The new unit's degradation measurements.
        Z : array like, optional
            The stress the new unit runs at. Required for a model whose
            path parameters were modelled against stress (fitted with
            ``links``): the prior is then the *stress-conditional*
            population, ``eta ~ N(D(z) gamma, Sigma)`` on the link
            scale, rather than the pooled population that mixes the
            stress levels. The posterior is taken on the link scale (so a
            log-linked rate stays positive) and pushed through the
            threshold crossing in the same way. Refused for a model
            without ``links``. For a step-stress
            (``acceleration="clock"``) model, required: the new unit's
            stress history, one row per measurement (the stress over the
            interval ending at it, as at fit), or one row for a constant
            stress. The posterior is then taken on the unit's clock
            against the reference-stress population, and each sampled
            reference-stress failure time is mapped back to calendar time
            along the unit's history and ``Z_future``.
        Z_future : array like or StepSchedule, optional
            For a step-stress model, the stress from the last measurement on:
            one row, or a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
            whose time zero is the last measurement. Defaults to holding the
            last stress. Refused for other models.
        alpha_ci : float, optional
            Significance level for the equal-tailed credible
            intervals, between 0 and 1. Defaults to 0.05 (95%
            intervals).
        n_samples : int, optional
            Number of Monte Carlo posterior samples (at least one), the
            result's ``samples``. Defaults to 10,000.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for reproducible sampling. ``None`` (the default)
            seeds from numpy's global RNG, so ``np.random.seed`` controls it.

        Returns
        -------
        RULPrediction
            Posterior medians, credible intervals, failure
            probabilities, and the parameter posterior.

        Examples
        --------
        Eight units with their own start and rate, then a new unit seen
        three times:

        >>> import numpy as np
        >>> from surpyval.degradation import DegradationAnalysis
        >>> rng = np.random.default_rng(1)
        >>> x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
        >>> i = np.repeat(np.arange(8), 10)
        >>> a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
        >>> b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
        >>> y = a + b * x + rng.normal(0, 3.0, x.size)
        >>> model = DegradationAnalysis.fit(x, y, i, threshold=450)
        >>> pred = model.predict_rul(
        ...     [100.0, 200.0, 300.0], [42.0, 71.0, 99.0], random_state=0
        ... )
        >>> round(pred.failure_time), round(pred.rul)
        (1473, 1173)
        >>> [round(v) for v in pred.failure_time_interval]
        [1394, 1563]
        """
        check_alpha_ci(alpha_ci)
        # a numerically-zero variance (exact path fits) makes the
        # posterior degenerate; compare against the scale of y
        noise_floor = np.finfo(float).eps * float(np.mean(self.y**2))
        if not self.measurement_var > noise_floor:
            raise ValueError(
                "predict_rul requires a positive measurement variance, but "
                "the fitted model's measurement_var is 0 (every training "
                "unit's path fitted its measurements exactly, or there were "
                "no residual degrees of freedom); use predict_failure_time "
                "instead"
            )
        if not 0.0 < float(alpha_ci) < 1.0:
            raise alpha_ci_error(alpha_ci)
        if int(n_samples) < 1:
            raise ValueError(
                "n_samples must be a positive integer, got {!r}".format(
                    n_samples
                )
            )
        x_arr, y_arr, _ = validate_xy(x, y)
        clock = self._history_clock(x_arr, Z, Z_future)
        path_x = x_arr if clock is None else clock.tau
        self.path_model.check_data(path_x, y_arr)

        linked: LinkedPathModel | None = None
        if clock is not None or (Z is None and self.links is None):
            posterior_mean, posterior_cov = self._path_posterior(
                path_x,
                y_arr,
                self.path_model,
                self.path_param_mean,
                self.path_param_cov,
            )
        else:
            # the stress-conditional population is the prior; the update
            # runs on the link scale
            linked, prior_mean, prior_cov = self._stress_prior(Z)
            posterior_mean, posterior_cov = self._path_posterior(
                x_arr, y_arr, linked, prior_mean, prior_cov
            )

        rng = as_generator(random_state)
        theta_samples = rng.multivariate_normal(
            posterior_mean, posterior_cov, size=n_samples
        )
        if linked is not None:
            theta_samples = linked.to_natural(theta_samples)
        try:
            failure_times = np.asarray(
                self._passage(path_x, *theta_samples.T),
                dtype=float,
            )
            if failure_times.shape != (n_samples,):
                raise ValueError("inv_path did not broadcast")
        except Exception:
            # custom path models need not broadcast over parameter
            # arrays; fall back to a per-sample loop
            failure_times = np.array(
                [
                    float(self._passage(path_x, *theta))
                    for theta in theta_samples
                ]
            )
        reaches = np.isfinite(failure_times) & (failure_times > 0)
        # A draw whose path is already past the threshold at the unit's
        # first measurement crossed it at or before time zero: it has
        # failed (an atom at time zero), not "never fails".
        started = np.zeros(n_samples, dtype=bool)
        if (path_x > 0).any() and not reaches.all():
            started[~reaches] = self._past_by(path_x, theta_samples[~reaches])
        failure_times = np.where(
            reaches, failure_times, np.where(started, 0.0, np.inf)
        )
        never = ~(reaches | started)
        if clock is not None:
            # reference-stress failure times to calendar time along the
            # unit's history and future stress
            failure_times = clock.calendar(failure_times)

        age = float(x_arr.max())
        quantiles = [0.5, alpha_ci / 2.0, 1.0 - alpha_ci / 2.0]
        # (a unit read only at time 0 has no reading that finds it failed)
        law = (
            self._exact_passage(posterior_mean, posterior_cov)
            if linked is None and (path_x > 0).any()
            else None
        )
        if law is None:
            at_quantiles = _quantiles(failure_times, quantiles)
            prob_failed = float((failure_times <= age).mean())
            prob_never_fails = float(never.mean())
        else:
            at_quantiles = law.qf(quantiles)
            if clock is not None:
                at_quantiles = clock.calendar(at_quantiles)
            prob_failed = float(law.ff([float(path_x.max())])[0])
            prob_never_fails = law.never
        ft_med, ft_lower, ft_upper = at_quantiles

        return RULPrediction(
            failure_time=float(ft_med),
            failure_time_interval=(float(ft_lower), float(ft_upper)),
            rul=float(ft_med - age),
            rul_interval=(float(ft_lower - age), float(ft_upper - age)),
            prob_failed=prob_failed,
            prob_never_fails=prob_never_fails,
            posterior_mean=posterior_mean,
            posterior_cov=posterior_cov,
            alpha_ci=alpha_ci,
            samples=failure_times,
        )

    def _exact_passage(
        self, mean: npt.NDArray, cov: npt.NDArray
    ) -> LinearPassage | None:
        """The failure time's exact law (on the path's clock) for normal
        path parameters, or ``None`` where there is none."""
        return linear_passage(
            self.path_model, mean, cov, self.threshold, self._failure_side
        )

    def _path_posterior(
        self,
        x: npt.NDArray,
        y: npt.NDArray,
        path_model: PathModel,
        prior_mean: npt.NDArray,
        prior_cov: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Gaussian posterior of a new unit's path parameters given a
        population prior ``N(prior_mean, prior_cov)`` and the unit's
        measurements.

        ``path_model`` is the model the prior is expressed in: the plain
        path model for the pooled population, or its link-scale
        :class:`LinkedPathModel` for a stress-conditional one. Exact for
        linear-in-parameter path models (one Gauss-Newton step is the
        conjugate update); iterated linearisation to the MAP otherwise.
        """
        prior_mean = np.asarray(prior_mean, dtype=float)
        # floor the prior covariance's eigenvalues so a clipped
        # (rank-deficient) covariance still gives a proper, very tight
        # prior in the deficient directions
        prior_precision = psd_precision(prior_cov, 1e-8, 0.0)
        noise_var = self.measurement_var

        theta = prior_mean.copy()
        precision = prior_precision
        max_iter = 1 if path_model.linear_in_parameters else 100
        for _ in range(max_iter):
            jacobian = path_model.jacobian(x, *theta)
            fitted = path_model.path(x, *theta)
            precision = prior_precision + jacobian.T @ jacobian / noise_var
            rhs = (
                prior_precision @ prior_mean
                + jacobian.T @ (y - fitted + jacobian @ theta) / noise_var
            )
            theta_new = np.linalg.solve(precision, rhs)
            if not np.isfinite(theta_new).all():
                raise ValueError(
                    "The linearised posterior update diverged for this "
                    "trajectory; the {} path model could not be updated "
                    "against the population prior".format(path_model.name)
                )
            if np.allclose(theta_new, theta, rtol=1e-10, atol=1e-12):
                theta = theta_new
                break
            theta = theta_new

        posterior_cov = np.linalg.inv(precision)
        posterior_cov = (posterior_cov + posterior_cov.T) / 2.0
        return theta, posterior_cov

    def _handle_new_trajectory(
        self, x: npt.ArrayLike, y: npt.ArrayLike
    ) -> tuple[npt.NDArray, npt.NDArray]:
        x_arr, y_arr, _ = validate_xy(x, y)
        n_params = len(self.path_model.parameter_names)
        if len(x_arr) < n_params or len(np.unique(x_arr)) < 2:
            raise ValueError(
                "The trajectory needs at least {} measurements at 2 or "
                "more distinct times to fit the {} path model".format(
                    n_params, self.path_model.name
                )
            )
        return x_arr, y_arr

    def _life_fn(self, name: str, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        # One dispatcher for the five distribution functions: the
        # accelerated model evaluates its regression at stress ``Z``, the
        # plain model evaluates its fitted life distribution. The named
        # methods below each carried this body verbatim.
        if self._is_clock:
            return self._clock_life_fn(name, x, Z)
        Z = self._predict_Z(Z)
        if self.is_accelerated:
            return getattr(self._reg, name)(x, Z)
        return getattr(self.life_model, name)(x)

    def _clock_life_fn(
        self, name: str, x: npt.ArrayLike, Z: Any
    ) -> npt.NDArray:
        """
        A life function under the stress ``Z`` for a step-stress model: the
        reference-stress life at the clock time ``tau(x)``. The density and
        hazard also carry the clock's rate at ``x`` (the ``AF`` of the
        stress in force).
        """
        clock = self._clock(Z)
        t = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.asarray(getattr(self.life_model, name)(clock.tau(t)))
        if name in ("df", "hf"):
            out = out * clock.rate_at(t)
        return out

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, Z: Any = None) -> npt.NDArray:
        """
        Survival function of the fitted life model.

        For an accelerated-degradation model (fitted with covariates) the
        stress vector ``Z`` at which to evaluate life is required. For a
        step-stress model (``acceleration="clock"``) ``Z`` is one stress row or
        a :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
        stress profile, and life is the reference-stress life at the clock
        time, ``S(t) = S0(tau(t))``; the same holds for every life method
        below.
        """
        return self._life_fn("sf", x, Z)

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, Z: Any = None) -> npt.NDArray:
        """CDF of the fitted life model (pass ``Z`` for accelerated models)."""
        return self._life_fn("ff", x, Z)

    @keeps_query_shape
    def df(self, x: npt.ArrayLike, Z: Any = None) -> npt.NDArray:
        """Density of the fitted life model (``Z`` for accelerated models)."""
        return self._life_fn("df", x, Z)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike, Z: Any = None) -> npt.NDArray:
        """Hazard rate of the fitted life model (``Z`` for accelerated)."""
        return self._life_fn("hf", x, Z)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, Z: Any = None) -> npt.NDArray:
        """Cumulative hazard of the life model (``Z`` for accelerated)."""
        return self._life_fn("Hf", x, Z)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: Any = None) -> npt.NDArray:
        """
        Quantile function of the fitted life model.

        Plain life models expose their own ``qf``; accelerated regression
        models do not, so the quantile at stress ``Z`` is obtained by
        numerically inverting the survival function, pairing each ``p``
        with a row of ``Z`` as :meth:`sf` pairs each ``x`` (a single row,
        or a single ``p``, is broadcast). For a step-stress model it is the
        calendar time at which the clock of ``Z`` reaches the
        reference-stress quantile, :math:`\\tau^{-1}(F_0^{-1}(p))`. A
        missing (``nan``) probability or covariate gives ``nan``, and a
        probability outside [0, 1] ``nan`` with a warning (#611).
        """
        if self._is_clock:
            clock = self._clock(Z)
            ref = np.atleast_1d(np.asarray(self.life_model.qf(p), dtype=float))
            return clock.inverse(ref)
        Z = self._predict_Z(Z)
        if self.is_accelerated:
            return self._reg_qf(p, Z)
        return self.life_model.qf(p)

    def mean(self, Z: Any = None) -> float:
        """
        Mean of the fitted life model.

        For an accelerated model the mean life at stress ``Z`` is obtained by
        integrating the survival function (the regression model has no closed
        ``mean``). For a step-stress model it is the reference-stress mean
        divided by the acceleration factor at a constant stress, and the
        integral of the survival function under a ``StepSchedule``.
        """
        if self._is_clock:
            return self._clock_mean(Z)
        Z = self._predict_Z(Z)
        if self.is_accelerated:
            return self._reg_mean(Z)
        return self.life_model.mean()

    def _clock_mean(self, Z: Any) -> float:
        """Mean life under ``Z`` for a step-stress model: the reference mean
        over ``AF`` at a constant stress, else the integral of ``sf`` (split
        at the profile's step times)."""
        clock = self._clock(Z)
        if clock.rate is not None:
            return float(self.life_model.mean()) / clock.rate
        upper = float(
            np.ravel(
                clock.inverse(np.atleast_1d(self.life_model.qf(1 - 1e-12)))
            )[0]
        )
        assert clock.schedule is not None
        edges = clock.schedule.edges
        points = edges[np.isfinite(edges) & (edges > 0) & (edges < upper)]
        val, _ = quad(
            lambda t: float(np.ravel(self.sf(t, Z))[0]),
            0.0,
            upper,
            points=points if points.size else None,
            limit=200,
        )
        return float(val)

    def random(
        self,
        size: int,
        Z: Any = None,
        random_state: int | None = None,
    ) -> npt.NDArray:
        """
        Random pseudo failure times from the fitted life model.

        For an accelerated model, ``size`` samples are drawn at stress ``Z`` by
        inverse-transform sampling of the fitted survival function (the
        regression models do not all expose ``random`` directly). For a
        step-stress model the reference-stress quantiles are carried to
        calendar time along the clock of ``Z``.

        Parameters
        ----------
        size : int
            Number of draws.
        Z : array like or StepSchedule, optional
            The stress, as for :meth:`sf`; required for an accelerated or
            step-stress model, refused otherwise.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for reproducible draws. ``None`` (the default)
            seeds from numpy's global RNG, so ``np.random.seed`` controls it.
        """
        if self._is_clock:
            clock = self._clock(Z)
            rng = as_generator(random_state)
            u = rng.uniform(size=size)
            return clock.inverse(
                np.asarray(self.life_model.qf(u), dtype=float)
            )
        Z = self._predict_Z(Z)
        if self.is_accelerated:
            rng = as_generator(random_state)
            u = rng.uniform(size=size)
            return self._reg_qf(u, Z)
        # Inverse-transform sampling like the branches above: the life
        # model's own ``random`` takes no seed, so ``random_state`` was
        # silently ignored for a plain model.
        rng = as_generator(random_state)
        u = rng.uniform(size=size)
        return np.asarray(self.life_model.qf(u), dtype=float)

    def induced_life(
        self,
        n_samples: int = 10_000,
        *,
        Z: Any = None,
        random_state: int | None = None,
    ) -> InducedFailureDistribution:
        """
        The population failure-time distribution induced by the path model
        (the Lu-Meeker approach), as a diagnostic complement to the
        pseudo-failure-time ``life_model``.

        Path parameters are drawn from the fitted population distribution
        ``theta ~ N(path_param_mean, path_param_cov)`` and each draw is pushed
        through the path model's ``inv_path(threshold)`` to a failure time.
        For the ``Linear``, ``Logarithmic`` and ``LloydLipow`` paths
        (without ``links``, and at a constant stress) that time's
        distribution is known, and the result's ``ff``, ``sf``, ``qf``,
        ``median`` and ``prob_never_fails`` are calculated from it, not from
        the draws.

        This derives the population life directly from the path model, rather
        than via each unit's noisy extrapolated failure time. Overlaying the
        returned distribution's ``ff`` on this model's own ``ff`` is a check
        that the two agree.

        For a path linear in its parameters :meth:`induced_ff` gives the
        induced failure probability in closed form, with bounds
        (:meth:`induced_cb`). Its number differs from this one: it is at
        the maximum-likelihood fit of the readings (here, the model's own
        moment or REML estimates), and it is the probability of being past
        the threshold at a time (here, of first passage);
        the two estimands agree for a path that does not come back from
        the failed side.

        Parameters
        ----------
        n_samples : int, optional
            Number of Monte-Carlo path-parameter draws. Default 10000.
        Z : array like, optional
            The stress to induce the life at. Required for a model whose
            path parameters were modelled against stress (fitted with
            ``links``): the draws are then ``eta ~ N(D(z) gamma, Sigma)``
            on the link scale, mapped through the links to path
            parameters. Refused for a model without ``links``, unless it
            is a step-stress (``acceleration="clock"``) model: then ``Z``
            is required, as one stress row or a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`,
            and each draw's
            reference-stress failure time is read along that stress's
            clock. The returned distribution records a constant stress
            row as its ``stress``; under a profile it records none.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a reproducible result. ``None`` (the default)
            seeds from numpy's global RNG, so ``np.random.seed`` controls it.

        Returns
        -------
        InducedFailureDistribution
            The induced failure-time distribution.

        Examples
        --------
        The induced median next to the pseudo-failure fit's:

        >>> import numpy as np
        >>> from surpyval.degradation import DegradationAnalysis
        >>> rng = np.random.default_rng(1)
        >>> x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
        >>> i = np.repeat(np.arange(8), 10)
        >>> a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
        >>> b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
        >>> y = a + b * x + rng.normal(0, 3.0, x.size)
        >>> model = DegradationAnalysis.fit(x, y, i, threshold=450)
        >>> induced = model.induced_life(random_state=0)
        >>> round(induced.median()), round(float(model.qf(0.5)))
        (1452, 1472)
        >>> round(induced.prob_never_fails, 6)
        0.0
        """
        if self._is_clock:
            return self._clock_induced_life(n_samples, random_state, Z)
        linked: LinkedPathModel | None = None
        stress: list[float] | None = None
        if Z is not None or self.links is not None:
            linked, mean, cov = self._stress_prior(Z)
            stress = self._stress_row(Z).tolist()
        elif self.is_accelerated:
            raise ValueError(
                "induced_life needs a single population of path parameters, "
                "but this accelerated (covariate) model's population pools "
                "every stress level. Fit with links (e.g. "
                "links={'b': 'log'}) alongside Z to model the path "
                "parameters against stress, then pass the stress Z here."
            )
        else:
            mean = np.asarray(self.path_param_mean, dtype=float)
            cov = np.asarray(self.path_param_cov, dtype=float)
        rng = as_generator(random_state)
        # Robust MVN sampling: symmetrise and clip the (possibly PSD-clipped)
        # covariance's eigenvalues to be non-negative before taking its root.
        root = psd_root(cov)
        z = rng.standard_normal((n_samples, mean.size))
        theta = mean + z @ root.T
        if linked is not None:
            theta = linked.to_natural(theta)

        t = self._induced_times(theta)
        law = self._exact_passage(mean, cov) if linked is None else None
        return InducedFailureDistribution(
            t, self.threshold, self.path_model.name, stress=stress, law=law
        )

    @keeps_query_shape
    def induced_ff(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""
        The failure probability induced by the path model, in closed form:
        the probability that a unit's degradation at ``x`` is past the
        threshold (Meeker & Escobar 1998, section 13.5.1, eq. 13.6; Lu &
        Meeker 1993),

        .. math::

            F(t) = \Phi\left(s \frac{x(t)^\top \mu - D_f}
            {\sqrt{x(t)^\top \Sigma x(t)}}\right),

        for a path linear in its parameters, ``D(t) = x(t)' theta`` with
        ``theta ~ N(mu, Sigma)`` over the units, and ``s`` +1 where failure
        is at or above the threshold, -1 where at or below. For a path
        monotone in time it is the probability of having crossed by ``x``.

        ``(mu, Sigma)`` are the maximum-likelihood fit of the linear mixed
        model of the readings, ``y_i ~ N(X_i mu, X_i Sigma X_i' + sigma^2
        I)``, refitted here whatever the model's ``population_method``
        (REML likelihoods are not comparable across the fixed effects, on
        which ``F`` depends: Verbeke & Molenberghs 2000, section 6.2), so
        :meth:`induced_cb` bounds this estimate.

        :meth:`induced_life` is the same idea for any path, and gives a
        different number for two reasons: another estimator (it draws from
        the model's own population estimates, by moments or REML, where
        this is the maximum-likelihood fit) and another estimand (first
        passage: a path past the threshold at the first reading has failed
        though it comes back, and one that never reaches it never fails,
        where this is the probability of being past the threshold at
        ``t``). For a path that does not come back from the failed side
        the two estimands are the same.

        Refused for a path not linear in its parameters (its degradation at
        a time is not normal, and ``F`` has no closed form; Meeker & Escobar
        1998, section 13.5.3, compute it by simulation, as
        :meth:`induced_life` does), for a model fitted with stress, and for
        readings with no measurement noise. A time at which the path's
        design is not finite (``Logarithmic`` at 0) gives ``nan``.

        Parameters
        ----------
        x : array like
            Times at which to evaluate ``F``.

        Returns
        -------
        numpy array
            ``F`` at each ``x``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DegradationAnalysis
        >>> rng = np.random.default_rng(1)
        >>> x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
        >>> i = np.repeat(np.arange(8), 10)
        >>> a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
        >>> b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
        >>> y = a + b * x + rng.normal(0, 3.0, x.size)
        >>> model = DegradationAnalysis.fit(x, y, i, threshold=450)
        >>> model.induced_ff([1200, 1500]).round(4)
        array([0.0021, 0.6693])
        """
        from ._induced_lr import induced_ff

        return induced_ff(self, x)

    @keeps_query_shape
    def induced_cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        n_boot: int = 1000,
        random_state: int | None = None,
    ) -> npt.NDArray:
        """
        Bounds on the failure probability induced by the path model
        (:meth:`induced_ff`), or on its survival.

        * ``'lr'`` (default): the extremes of ``F(t)`` over the parameters
          ``(mu, Sigma, sigma^2)`` whose deviance from the
          maximum-likelihood fit is at most the chi-squared critical value
          (Meeker & Escobar 1998, section 8.3.2). ``Sigma`` ranges over
          every positive semi-definite matrix, a singular one (a
          between-unit variance of 0) included.
        * ``'wald'``: the standardised value ``z`` (``F = Phi(z)``) plus or
          minus the normal quantile times its delta-method standard error,
          mapped by ``Phi``, so the bound stays in ``(0, 1)``. Refused
          where the fit's ``Sigma`` is singular: on the edge of its range
          the estimate is not asymptotically normal (Self & Liang 1987).
        * ``'bootstrap'``: the percentile interval over ``n_boot``
          resamples of the units (each with all its readings), each
          refitted by maximum likelihood (Davison & Hinkley 1997, section
          5.2.2). Refused where the fit's ``Sigma`` is singular: on the edge
          the percentile bootstrap is not consistent (Andrews 2000).
        * ``'bca'``: Efron's bias-corrected and accelerated (BCa) interval
          of the same refits (Efron 1987; Davison & Hinkley 1997, section
          5.3), the bias correction from the share of refits below the
          estimate, the acceleration from the jackknife over the units
          (the fit rerun with each unit left out). Refused where
          ``'bootstrap'`` is, for the same reason.

        Refused as :meth:`induced_ff` is.

        Parameters
        ----------
        x : array like
            Times at which to bound.
        on : {'sf', 'ff'}, optional
            The survival ``1 - F(t)`` (default) or ``F(t)`` (``'R'`` and
            ``'F'`` are accepted as aliases).
        alpha_ci : float, optional
            Total tail probability of the bound(s): a two-sided band has
            ``alpha_ci / 2`` in each tail. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'lr', 'wald', 'bootstrap', 'bca'}, optional
            The kind of bound, above. Default ``'lr'``.
        n_boot : int, optional
            Bootstrap resamples (``method='bootstrap'`` or ``'bca'``).
            Default 1000.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for the bootstrap resampling. ``None`` (the
            default) seeds from numpy's global RNG.

        Returns
        -------
        numpy array
            The bound(s) at each ``x``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DegradationAnalysis
        >>> rng = np.random.default_rng(1)
        >>> x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
        >>> i = np.repeat(np.arange(8), 10)
        >>> a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
        >>> b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
        >>> y = a + b * x + rng.normal(0, 3.0, x.size)
        >>> model = DegradationAnalysis.fit(x, y, i, threshold=450)
        >>> model.induced_cb(1500, on="ff").round(3)
        array([0.387, 0.879])
        """
        from ._induced_lr import check_induced, induced_cb

        check_option("on", on, ("sf", "R", "ff", "F"))
        check_option("bound", bound, BOUNDS)
        check_alpha_ci(alpha_ci)
        check_induced(self)
        given = method
        method = check_bound_method(
            self, "induced_cb", method, ("lr", "wald", "bootstrap", "bca")
        )
        warn_past_tested(alpha_ci, method)
        return induced_cb(
            self, x, on, alpha_ci, bound, method, n_boot, random_state, given
        )

    def _induced_times(self, theta: npt.NDArray) -> npt.NDArray:
        """
        Failure times (on the path's clock) of path-parameter draws, one
        per row of ``theta``: the threshold crossing where it is at a
        positive time (of a path that can cross more than once, the first
        passage from the earliest measurement time on); ``0`` for a draw
        already past the threshold at the earliest measurement time (it
        crossed at or before time zero -- an atom of failures at time
        zero); ``inf`` for a draw that never reaches the threshold.
        """
        columns: list[Any] = [theta[:, k] for k in range(theta.shape[1])]
        with np.errstate(all="ignore"):
            t: npt.NDArray = np.asarray(
                self._passage(np.array([self._start_time]), *columns),
                dtype=float,
            )
        reaches = np.isfinite(t) & (t > 0)
        started = np.zeros(len(t), dtype=bool)
        if not reaches.all():
            started[~reaches] = self._past_threshold(
                self._start_time, theta[~reaches]
            )
        return np.where(reaches, t, np.where(started, 0.0, np.inf))

    def _clock_induced_life(
        self, n_samples: int, random_state: Any, Z: Any
    ) -> InducedFailureDistribution:
        """The induced life of a step-stress model under the stress ``Z``:
        reference-stress failure times from the population of path
        parameters, read along the stress's clock."""
        clock = self._clock(Z)
        assert self.gamma is not None
        # the stress row this population is induced at; a missing value is
        # refused, as for the other methods that describe one unit
        stress = (
            None
            if clock.schedule is not None
            else stress_row(self._covariates(Z), self.gamma.size).tolist()
        )
        mean = np.asarray(self.path_param_mean, dtype=float)
        rng = as_generator(random_state)
        root = psd_root(np.asarray(self.path_param_cov, dtype=float))
        theta = mean + rng.standard_normal((n_samples, mean.size)) @ root.T
        tau = self._induced_times(theta)
        # at a constant stress the clock runs at one rate
        law = None
        if clock.rate is not None:
            law = self._exact_passage(mean, np.asarray(self.path_param_cov))
        return InducedFailureDistribution(
            clock.inverse(tau),
            self.threshold,
            self.path_model.name,
            stress=stress,
            law=law,
            rate=1.0 if clock.rate is None else float(clock.rate),
        )

    def _reg_qf(self, p: npt.ArrayLike, Z: Any) -> npt.NDArray:
        """
        Quantile function of an accelerated life model by bisection.

        Inverts the (monotone decreasing) survival function ``sf(t | Z) = 1 -
        p`` for each requested probability. Brackets are grown geometrically
        from the fitted pseudo-failure-time scale until they straddle the
        target, then bisected. Every probability is searched at once, each
        step evaluating ``sf`` on the array of those still searching (#585:
        a scalar search per probability called ``sf`` some 35 times per
        draw, and ``random(5000)`` took half a minute).
        """
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        # NaN, with a warning, outside [0, 1], as every model's qf (#611;
        # it raised).
        p_arr = np.where(warn_outside_unit_interval(p_arr), np.nan, p_arr)
        # one covariate row per probability, as ``sf`` pairs them with
        # ``x``; only the first row was used, whatever the others held
        Z_rows = np.asarray(Z, dtype=float)
        if Z_rows.ndim < 2:
            Z_rows = Z_rows.reshape(1, -1)
        try:
            p_arr, rows = np.broadcast_arrays(p_arr, np.arange(len(Z_rows)))
        except ValueError:
            raise ValueError(
                "qf pairs each probability with a row of Z: pass as many "
                "probabilities as rows, or one of either; got {} and "
                "{}".format(len(p_arr), len(Z_rows))
            ) from None
        scale = float(np.median(self.pseudo_failure_times))
        if not (np.isfinite(scale) and scale > 0):
            scale = 1.0
        # a missing probability or covariate gives nan (the bracket search
        # never met its target and returned inf); 0 and 1 are the ends
        missing = np.isnan(p_arr) | np.isnan(Z_rows).any(axis=1)[rows]
        out = np.where(p_arr <= 0.0, 0.0, np.inf)
        out[missing] = np.nan
        inner = np.flatnonzero(~missing & (p_arr > 0.0) & (p_arr < 1.0))
        if inner.size:
            Z_in = Z_rows[0] if len(Z_rows) == 1 else Z_rows[rows[inner]]
            out[inner] = self._invert_reg_sf(1.0 - p_arr[inner], Z_in, scale)
        return out

    def _invert_reg_sf(
        self, want: npt.NDArray, Z: npt.NDArray, scale: float
    ) -> npt.NDArray:
        """
        The times at which ``sf(t | Z)`` falls to ``want``, all at once.

        ``Z`` is one covariate row for every target, or a row per target.
        Each upper bracket starts at ``scale`` and doubles (the lower end
        following it) until ``sf`` there is at most the target, at most 200
        times (``inf`` if it never is); each bracket is then bisected until
        it is narrower than ``1e-10 * max(hi, 1)`` or 200 times.
        """
        one_row = Z.ndim == 1

        def sf_at(t: npt.NDArray, idx: npt.NDArray) -> npt.NDArray:
            z = Z if one_row else Z[idx]
            return np.asarray(self._reg.sf(t, z), dtype=float).ravel()

        lo = np.zeros(want.shape)
        hi = np.full(want.shape, scale)
        found = np.zeros(want.shape, dtype=bool)
        # grow the upper brackets until sf(hi) drops below the target
        active = np.arange(want.size)
        for _ in range(200):
            if not active.size:
                break
            reached = sf_at(hi[active], active) <= want[active]
            found[active[reached]] = True
            active = active[~reached]
            lo[active] = hi[active]
            hi[active] *= 2.0
        active = np.flatnonzero(found)
        for _ in range(200):
            if not active.size:
                break
            lo_a, hi_a = lo[active], hi[active]
            mid = 0.5 * (lo_a + hi_a)
            above = sf_at(mid, active) > want[active]
            lo_a = np.where(above, mid, lo_a)
            hi_a = np.where(above, hi_a, mid)
            lo[active], hi[active] = lo_a, hi_a
            active = active[hi_a - lo_a > 1e-10 * np.maximum(hi_a, 1.0)]
        return np.where(found, 0.5 * (lo + hi), np.inf)

    def _reg_mean(self, Z: Any) -> float:
        """
        Mean life of an accelerated model at stress ``Z``.

        ``E[T] = \\int_0^\\infty S(t | Z) dt`` by numerical integration over a
        grid that extends to a high survival quantile. ``nan`` for a
        missing covariate.
        """
        if np.isnan(np.asarray(Z, dtype=float)).any():
            return np.nan
        upper = float(np.ravel(self._reg_qf(0.999, Z))[0])
        if not np.isfinite(upper):
            upper = float(np.max(self.pseudo_failure_times)) * 100.0
        grid = np.linspace(0.0, upper, 4000)
        sf = np.asarray(self._reg.sf(grid, Z), dtype=float).ravel()
        return float(np.trapezoid(sf, grid))

    def life_parameter_covariance(self, method: str = "wald") -> npt.NDArray:
        """
        Covariance of the fitted life-model parameters, corrected for the
        first-stage (path-fit and extrapolation) uncertainty that the plain
        life-model MLE ignores.

        See :meth:`cb` for the two-stage rationale; ``method='wald'`` is
        the delta-method / generated-regressor correction
        ``H^{-1} + sum_i v_i (dphi/dt_i)(dphi/dt_i)'``.

        * A plain model: the life distribution's parameters, ordered as
          ``life_model.params``.
        * An accelerated-degradation (covariate) model: the regression life
          model's parameters, ordered as ``life_model.params`` (the
          distribution's, then the covariate coefficients); a parameter held
          fixed has a zero row and column and an aliased one ``nan``, as in
          ``life_model.covariance()``.
        * A step-stress (``acceleration="clock"``) model: the reference-stress
          life parameters followed by the stress coefficients ``gamma``. The
          pseudo failure times all share the estimated clock, so the
          first-stage term is the joint least-squares covariance of the clock
          and the path fits, and the clock's own uncertainty is the last
          block. Derived for ``population_method="moments"`` (the profile
          least-squares clock); a ``"reml"`` model raises
          a ``ValueError`` and points to the bootstrap.
        """
        return life_parameter_covariance(self, method=method)

    @keeps_query_shape
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: int | None = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the reliability of the fitted life model that
        account for the degradation analysis being a *two-stage* estimator.

        The pseudo failure times are extrapolated per-unit path fits, not
        observed failures, so ``life_model.cb`` -- which treats them as
        exact -- gives intervals that are too narrow. These bounds fold the
        first-stage (measurement + extrapolation) uncertainty back in.

        For an **accelerated-degradation (covariate) model** the bound is
        evaluated at a stress vector ``Z``. The Wald bound applies the
        generated-regressor correction to the regression life fit: each
        unit's pseudo-time variance enters through the derivative of the
        regression score at that unit's stress. For a **step-stress**
        (``acceleration="clock"``) model the Wald bound also carries the
        uncertainty of the estimated clock, which every pseudo failure time
        and every prediction under stress depends on (see
        :meth:`life_parameter_covariance`); it is derived for
        ``population_method="moments"`` only.

        Parameters
        ----------
        x : array like
            Times at which to evaluate the bound(s).
        Z : array like, optional
            Stress vector at which to evaluate the bound; required for an
            accelerated model, rejected for a plain one. For a step-stress
            (``acceleration="clock"``) model it is one stress row or a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`;
            its bootstrap resamples units with their stress histories and
            re-estimates the clock on each resample (with the model's
            ``population_method``, so a ``"reml"`` model's bootstrap takes
            correspondingly longer).
        on : {'sf', 'ff', 'Hf'}, optional
            The function to bound (``'R'`` and ``'F'`` are accepted as
            aliases of ``'sf'`` and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            Total tail probability of the bound(s): a two-sided band has
            ``alpha_ci / 2`` in each tail. Default 0.05 (a 95% band).
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'bootstrap', 'bca'}, optional
            ``'wald'`` (default) is a fast delta-method correction, in
            closed form with no refitting;
            ``'bootstrap'`` resamples units and reruns the whole pipeline
            (a slower, assumption-light cross-check), its percentile
            interval; ``'bca'`` is Efron's BCa interval of the same refits
            (Efron 1987), its acceleration from the jackknife over the
            units (the pipeline rerun with each unit left out). A
            step-stress model fitted with ``population_method="reml"``
            supports the bootstrap ones only.
        n_boot : int, optional
            Bootstrap resamples (``method='bootstrap'`` or ``'bca'``).
            Default 1000.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for the bootstrap resampling. ``None`` (the
            default) seeds from numpy's global RNG, so ``np.random.seed``
            controls it.

        Returns
        -------
        numpy array
            The confidence bound(s) on ``on`` at each ``x``.
        """
        check_option("on", on, ("sf", "R", "ff", "F", "Hf"))
        check_option("bound", bound, BOUNDS)
        check_alpha_ci(alpha_ci)
        method = self._bound_kind("cb", method)
        if self._is_clock:
            self._clock(Z)  # validates the stress
            Z = self._covariates(Z)
        else:
            Z = self._predict_Z(Z)
        if method == "wald":
            return analytic_cb(self, x, on, alpha_ci, bound, Z=Z)
        return bootstrap_cb(
            self,
            x,
            on,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            Z=Z,
            kind=method,
        )

    def _bound_kind(self, name: str, method: Any) -> str:
        """The kind of bound asked of the bound method ``name``; the
        likelihood ratio is refused, with the reason."""
        refuse_analytic(f"DegradationModel.{name}", method)
        return check_bound_method(
            self,
            name,
            method,
            ("wald", "bootstrap", "bca"),
            lr=(
                "the life model is fitted to pseudo failure times, a "
                "two-stage estimator with no joint likelihood to profile "
                "(Meeker & Escobar 1998, ch. 13, approximate degradation "
                "analysis); a likelihood-ratio "
                "bound of the life fit alone treats them as observed and is "
                "too narrow",
                "method='bootstrap', which reruns both stages, or the "
                "default Wald bound with its two-stage correction; for a "
                "path linear in its parameters fitted without stress, "
                "induced_cb bounds the failure probability induced by the "
                "path model by likelihood ratio",
            ),
        )

    def quantile_cb(
        self,
        p: npt.ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: int | None = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantiles :meth:`qf` of the life (the B10
        life at ``p=0.1``), which carry the error of both stages, as
        :meth:`cb` does.

        ``method="wald"`` (the default) reads them from :meth:`cb`'s
        two-stage bounds on the survival function: the times at which the
        bound on it is ``1 - p``. An upper end is ``inf`` where that bound
        never falls so far. ``method="bootstrap"`` and ``"bca"`` are the
        percentile and BCa intervals of the quantiles of the refits, both
        stages rerun on each resample of the units.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure; the bounds are ``nan`` at 0 and
            1, whose times are the ends of the support, and, with a
            warning, outside them.
        Z : array like, optional
            The stress, as for :meth:`qf`: one row for every ``p``, or a
            row for each.
        alpha_ci, bound, method, n_boot, random_state
            As for :meth:`cb`.

        Returns
        -------
        numpy array
            The bounds, one for each ``p``, with ``[lower, upper]`` on a
            last axis for a two-sided bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import DegradationAnalysis
        >>> rng = np.random.default_rng(1)
        >>> x = np.tile([0.0, 100.0, 200.0, 300.0], 12)
        >>> unit = np.repeat(np.arange(12), 4)
        >>> start, rate = rng.normal(5, 1, 12), rng.normal(0.1, 0.02, 12)
        >>> y = start[unit] + rate[unit] * x
        >>> model = DegradationAnalysis.fit(
        ...     x, y + rng.normal(0, 0.5, 48), unit, threshold=60.0
        ... )
        >>> model.qf([0.1, 0.5]).round(0)
        array([467., 565.])
        >>> model.quantile_cb([0.1, 0.5]).round(0)
        array([[369., 514.],
               [512., 599.]])
        """
        check_option("bound", bound, BOUNDS)
        check_alpha_ci(alpha_ci)
        method = self._bound_kind("quantile_cb", method)
        if self._is_clock:
            self._clock(Z)  # validates the stress
            Z = self._covariates(Z)
        else:
            Z = self._predict_Z(Z)
        shape = np.shape(p)
        u = within_one(p)
        rows = [Z]
        if self.is_accelerated and not self._is_clock:
            rows = list(np.atleast_2d(np.asarray(Z, dtype=float)))
            check_paired_rows(u.size, len(rows), grid=False, at="probability")
        if len(rows) > 1 and u.size == 1:
            u, shape = np.repeat(u, len(rows)), (len(rows),)
        if method != "wald":
            out = np.full(
                u.shape + ((2,) if bound == "two-sided" else ()), np.nan
            )
            ok = np.isfinite(u)
            if ok.any():
                paired = Z if len(rows) == 1 else np.asarray(rows)[ok]
                out[ok] = bootstrap_cb(
                    self,
                    u[ok],
                    "qf",
                    alpha_ci,
                    bound,
                    n_boot,
                    random_state,
                    Z=paired,
                    kind=method,
                )
            return out.reshape(shape + out.shape[1:])[()]
        life = self.life_model
        dist = life.dist if isinstance(life, Parametric) else life.distribution
        start = float(dist.support[0]) + float(
            getattr(life, "gamma", 0.0) or 0.0
        )
        ends = []
        for k in range(len(rows)):
            row = rows[k]
            some = u if len(rows) == 1 else u[k : k + 1]
            at = (some,) if row is None else (some, row)
            middle = np.ravel(self.qf(*at))
            half = float(np.ravel(self.qf(0.5, *at[1:]))[0])

            def sf_bound(
                t: float, side: str, level: float, row: Any = row
            ) -> float:
                return float(
                    np.ravel(analytic_cb(self, t, "sf", level, side, Z=row))[0]
                )

            typical = half - start if np.isfinite(start) else abs(half)
            ends.append(
                inverted_curve(
                    sf_bound,
                    middle,
                    some,
                    start,
                    typical if np.isfinite(typical) and typical > 0 else 1.0,
                    alpha_ci,
                    bound,
                )
            )
        found = np.concatenate(ends)
        return found.reshape(shape + found.shape[1:])[()]

    def plot(self, ax: Any = None) -> Any:
        """
        Plot the degradation data, the fitted per-unit paths (extended
        to each unit's pseudo failure time), and the failure threshold.

        Parameters
        ----------
        ax : matplotlib axes, optional
            An axes object to draw the plot on. Creates a new one if
            not provided.

        Returns
        -------
        matplotlib axes
            An axes object with the plot.
        """
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        themed = plotting.theme_enabled()
        # One colour a unit, in the palette's order, up to its eight; past
        # them the units are one colour (identity is not the point there,
        # and a ninth hue would not be told apart).
        many = len(self.units) > len(plotting.PALETTE)
        shared = plotting.next_color(ax) if (themed and many) else None
        for idx, unit in enumerate(self.units):
            mask = self.i == unit
            x_unit = self.x[mask]
            y_unit = self.y[mask]
            start, end = x_unit.min(), x_unit.max()
            if self.c[idx] == 0:
                pseudo = self.pseudo_failure_times[idx]
                if self._is_clock:
                    # the calendar time the unit's clock reaches its
                    # reference-stress failure time, holding its last stress
                    pseudo = self._unit_calendar_time(unit, pseudo)
                start, end = min(start, pseudo), max(end, pseudo)
            x_plot = np.linspace(start, end, 200)
            color = shared if many else plotting.next_color(ax)
            (line,) = ax.plot(
                x_plot,
                self.path(x_plot, unit),
                color=color,
                linewidth=1.4 if themed else 1,
                alpha=(0.6 if many else 0.9) if themed else 0.8,
            )
            ax.scatter(
                x_unit,
                y_unit,
                s=24 if themed else 12,
                color=line.get_color(),
                edgecolors=plotting.INK["surface"] if themed else None,
                linewidths=0.8 if themed else None,
                zorder=line.get_zorder() + 1,
            )

        ax.axhline(
            self.threshold,
            color=plotting.INK["primary"] if themed else "k",
            linestyle="--",
            linewidth=1.0 if themed else None,
            label="Threshold",
        )
        ax.set_xlabel(axis_label(self.unit))
        ax.set_ylabel("Degradation")
        if not ax.get_title():
            ax.set_title("Degradation paths")
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax

    def _extrapolated_repr(self) -> str:
        """The units whose failure time is a crossing past their last
        reading, for ``__repr__`` (nothing for a model restored from a
        dict that does not say)."""
        if self.extrapolated is None:
            return ""
        return f"\nExtrapolated Units  : {int(self.extrapolated.sum())}"

    def _left_censored_repr(self) -> str:
        """The units already failed at their first measurement, for
        ``__repr__`` (nothing when there are none)."""
        n_left = int((self.c == -1).sum())
        if n_left == 0:
            return ""
        return f"\nFailed Before Start : {n_left}"

    def _stress_repr(self) -> str:
        """The stress-conditional path population, for ``__repr__``."""
        if self.links is None or self.path_param_fixed is None:
            return ""
        assert self.path_param_fixed_names is not None
        link_string = ", ".join(
            f"{name}: {link}" for name, link in self.links.items()
        )
        effects = "\n".join(
            f"{name:>14}: {value}"
            for name, value in zip(
                self.path_param_fixed_names, self.path_param_fixed
            )
        )
        return (
            f"\nPath Stress Links   : {link_string}"
            "\nPath Fixed Effects  :\n" + effects
        )

    def _repr_head(self) -> str:
        """The first lines of the ``repr``, the same for every kind of
        life model: the path model, threshold and unit counts."""
        return (
            "Degradation Analysis SurPyval Model"
            "\n==================================="
            f"\nPath Model          : {self.path_model.name}"
            f"\nThreshold           : {self.threshold}"
            f"\nNumber of Units     : {len(self.units)}"
            f"\nCensored Units      : {int((self.c == 1).sum())}"
            f"{self._extrapolated_repr()}"
            f"{self._left_censored_repr()}"
        )

    def __repr__(self) -> str:
        if self._is_clock:
            assert self.gamma is not None and self.stress_ref is not None
            param_string = "\n".join(
                f"{name:>10}: {p}"
                for p, name in zip(
                    self.life_model.params,
                    self.life_model.dist.parameter_names,
                )
            )
            return (
                self._repr_head()
                + "\nAcceleration        : clock (step-stress)"
                "\nStress coefficients : "
                + np.array2string(self.gamma, precision=6)
                + "\nReference stress    : "
                + np.array2string(self.stress_ref, precision=6)
                + f"\nLife Distribution   : {self.life_model.dist.name} "
                "(reference stress)"
                "\nParameters          :\n" + param_string
            )
        if self.is_accelerated:
            names = self.life_model.parameter_names
            dist_name = self.life_model.distribution.name
            reg_name = self.life_model.reg_model.name
            param_string = "\n".join(
                f"{name:>10}: {p}"
                for name, p in zip(names, self.life_model.params)
            )
            return (
                self._repr_head() + f"\nLife Distribution   : {dist_name}"
                f" ({reg_name} covariates)"
                "\nParameters          :\n"
                + param_string
                + self._stress_repr()
            )
        param_string = "\n".join(
            [
                f"{name:>10}: {p}"
                for p, name in zip(
                    self.life_model.params,
                    self.life_model.dist.parameter_names,
                )
            ]
        )
        return (
            self._repr_head()
            + f"\nLife Distribution   : {self.life_model.dist.name}"
            "\nParameters          :\n" + param_string
        )
