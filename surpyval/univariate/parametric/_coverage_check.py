"""The coverage check a user runs on a fitted parametric model,
``Parametric.coverage_check`` (the maintainer's decision of 18 December
2026, DECISIONS.md).

The fitted model is taken as the truth. ``n_sim`` data sets are simulated
from it with the user's design (the same number of units and the same
censoring), the model is refitted to each with its own options, the bound
the user asked for is computed on each refit, and the share of the refits'
bounds that hold the fitted model's value is the coverage, with its Monte
Carlo standard error. It is the coverage *at the fitted parameters*, not at
the unknown true ones: near them if the fit is good and the coverage
changes slowly with the parameters, which is what a check can say. It does
not replace the package's own correctness tests.

The coverage is counted by the calibration studies' own engine
(:mod:`surpyval.utils._coverage`): one count for both.

Designs (``design=``)
---------------------
Detected from the data unless given:

- ``"complete"``: no censoring; each data set is ``N`` draws, ``N`` the
  data's units (the sum of the counts ``n``).
- ``"type1"``: every censored unit at one time ``T`` above every failure
  (a test stopped at a time): each draw past ``T`` is censored at ``T``.
- ``"type2"``: every censored unit at the last failure (a test stopped at
  its ``r``-th failure): each data set is its first ``r`` draws, the
  others censored at the ``r``-th.
- ``"random"``: anything else: each unit's censoring time is drawn from
  the Kaplan-Meier estimate of the censoring distribution (the reverse
  Kaplan-Meier: the censored units its events, the failures censored).
  Where that estimate does not reach 0 (the largest observation is a
  failure) the probability it leaves is put at the largest observed time,
  the end of follow-up: a unit still unfailed and uncensored then is
  censored there, as no follow-up past it was seen.
- A number: type I censoring at that time. An array of one censoring time
  per unit (``N`` of them): each unit censored at its own time
  (``"fixed"``).

Data with left or interval censoring or truncation, a weighted fit, a
limited-failure or zero-inflated model, a discrete or custom distribution
and a model without its data refuse, saying why and what to do instead.
"""

from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils._coverage import coverage_counts
from surpyval.utils.no_maximum import AT_A_MAXIMUM
from surpyval.utils.rng import as_generator
from surpyval.utils.validation import BOUNDS, check_alpha_ci, check_option
from surpyval.utils.warnings import caller_stacklevel, collecting_warnings

#: The function bounds, ``cb(x, on=...)``.
FUNCTIONS = ("sf", "ff", "Hf", "hf", "df")
#: What ``on=`` takes: a function (``cb``), a parameter (``param_cb``,
#: its name as ``x``), a quantile (``quantile_cb``, its probabilities as
#: ``x``) or the mean (``mean_cb``, no ``x``).
ON = FUNCTIONS + ("param", "quantile", "mean")
#: The censoring designs ``design=`` names (or a number, or one censoring
#: time per unit).
DESIGNS = ("complete", "type1", "type2", "random")
#: The kinds of data the check reproduces: complete and right-censored
#: rows, with counts.
DATA = ("complete", "right-censored")
#: The bound methods with fits of their own inside each replicate.
NESTED = ("bootstrap", "bca", "pivotal")
#: The estimated run time, in seconds, past which the check warns of its
#: cost after its first replicate (a nested bound always warns).
LONG_RUN = 60.0

#: What a refusal suggests where the check cannot reproduce the design.
INSTEAD = (
    "To check a coverage there, simulate data sets with model.random "
    "(or random_data), censor them as your study was, refit each and "
    "count the bounds that hold the model's value; or use a bootstrap "
    "bound (method='bootstrap'), which resamples the data as they are."
)


@dataclass(frozen=True, repr=False)
class CoverageCheck:
    """The result of :meth:`Parametric.coverage_check`: the coverage of a
    bound measured by simulating from the fitted model.

    Attributes
    ----------
    coverage : numpy.ndarray
        The share of the ``n_sim`` replicates whose bound held the fitted
        model's value, one entry per point of ``x`` (one for a parameter
        or the mean). A replicate whose refit or bound failed, or whose
        bound is ``nan``, is a miss: a bound the method did not produce
        did not cover.
    standard_error : numpy.ndarray
        The Monte Carlo standard error of each coverage,
        ``sqrt(c (1 - c) / n_sim)`` at the coverage ``c`` observed.
    nominal : float
        The level the bound is built for, ``1 - alpha_ci``.
    covered, below, above, nan_bounds : numpy.ndarray
        Counts of replicates, per point: the bound held the value; the
        whole bound lay below it (its upper end short); the whole bound
        lay above it (its lower end too high); the bound came back
        ``nan``. Replicates whose refit or bound raised are in
        ``failed`` and ``bound_failed``, not here; the six counts add up
        to ``n_sim``.
    failed : int
        Replicates whose simulation or refit raised: counted as misses.
    bound_failed : int
        Replicates whose refit succeeded and whose bound raised (on data
        like these the bound could not be computed, whether it refused
        them or failed numerically): counted as misses.
    unverified : int
        Replicates whose refit did not reach a verified maximum (it warned
        so): kept, as the user's own fit would be, and its bound counted.
    warned : int
        Replicates in which the refit or the bound warned.
    truth : numpy.ndarray
        The fitted model's value of what is bounded, per point.
    n_sim : int
        The replicates.
    n : int
        The units of each simulated data set.
    design : str
        The censoring design simulated: ``"complete"``, ``"type1"``,
        ``"type2"``, ``"random"`` or ``"fixed"``.
    censor_time : float or None
        The censoring time of a type I design; the failure count of a
        type II design is ``failures``.
    failures : int or None
        The failure a type II design stops at.
    on, x, method, alpha_ci, bound : the bound checked.
    fits : int
        The fits the check ran, about: a refit per replicate, plus a
        nested bound's own (``n_boot`` bootstrap refits, and for BCa the
        jackknife's one per unit; a pivotal bound's simulated fits).
    seconds : float
        The time the check took.
    note : str or None
        What the design assumes, where it assumes something the data do
        not show (a regression's random censoring, drawn independently of
        the covariates; a Royston-Parmar fit's knots).
    Z : numpy.ndarray or None
        A regression's covariate row the bound was checked at (``None``
        for the plain models, and for a parameter).
    observed_covariates : bool
        Whether the units were simulated at the data's covariate rows (a
        regression): the coverage is at those covariates.
    Z_names : list of str or None
        The names of the columns of ``Z`` (a regression's coefficients;
        ``None`` where ``Z`` is).

    Examples
    --------
    >>> import surpyval as surv
    >>> model = surv.Exponential.fit([3.1, 0.4, 2.2, 5.0, 1.7, 0.9, 2.6])
    >>> check = model.coverage_check("failure_rate", on="param",
    ...                              method="exact", n_sim=200,
    ...                              random_state=1)
    >>> check.design, check.n_sim, check.failed
    ('complete', 200, 0)
    >>> float(check.coverage[0]), float(check.nominal)
    (0.955, 0.95)
    """

    on: str
    x: Any
    method: str | None
    alpha_ci: float
    bound: str
    nominal: float
    design: str
    censor_time: float | None
    failures: int | None
    n: int
    n_sim: int
    truth: npt.NDArray
    coverage: npt.NDArray
    standard_error: npt.NDArray
    covered: npt.NDArray
    below: npt.NDArray
    above: npt.NDArray
    nan_bounds: npt.NDArray
    failed: int
    bound_failed: int
    unverified: int
    warned: int
    fits: int
    seconds: float
    note: str | None = None
    Z: npt.NDArray | None = None
    observed_covariates: bool = False
    Z_names: list[str] | None = None

    def _row_text(self) -> str:
        return _row_text(self)

    def __repr__(self) -> str:
        header = "Coverage Check"
        what = _describe(self.on, self.x)
        design = self.design
        if self.censor_time is not None:
            design += f" (censored at {self.censor_time:.6g})"
        if self.failures is not None:
            design += f" (stopped at failure {self.failures})"
        lines = [
            header,
            "=" * len(header),
            f"Bound            : {what}, {self.bound}, "
            f"method={self.method or 'default'}, alpha_ci={self.alpha_ci:g}",
            f"Nominal          : {self.nominal:.6g}",
            f"Design           : {design}, {self.n} units",
            f"Replicates       : {self.n_sim} ({self.failed} refits and "
            f"{self.bound_failed} bounds failed, "
            f"{self.unverified} unverified maxima)",
            *(
                [f"Covariate row    : {self._row_text()}"]
                if self.Z is not None
                else []
            ),
            *([f"Note             : {self.note}"] if self.note else []),
            (
                "Measured at the fitted parameters and the observed "
                "covariates, not the unknown true ones."
                if self.observed_covariates
                else "Measured at the fitted parameters, not the unknown "
                "true ones."
            ),
            "",
            "point          truth   coverage   MC se  below  above   nan",
        ]
        labels = _labels(self.on, self.x, self.truth.size)
        for k, label in enumerate(labels):
            lines.append(
                f"{label:<12} {self.truth[k]:>8.4g} {self.coverage[k]:>9.4f}"
                f" {self.standard_error[k]:>7.4f} {self.below[k]:>6d}"
                f" {self.above[k]:>6d} {self.nan_bounds[k]:>5d}"
            )
        return "\n".join(lines)


def _row_text(check: CoverageCheck) -> str:
    values = np.asarray(check.Z).ravel().tolist()
    names = check.Z_names
    if names is not None and len(names) == len(values):
        return ", ".join(f"{n}={v:.6g}" for n, v in zip(names, values))
    return str(values)


def _describe(on: str, x: Any) -> str:
    if on in FUNCTIONS:
        return f"cb(on={on!r})"
    if on == "param":
        return f"param_cb({x!r})"
    if on == "quantile":
        return "quantile_cb"
    return "mean_cb"


def _labels(on: str, x: Any, size: int) -> list[str]:
    if on in FUNCTIONS:
        return [f"x={v:.4g}" for v in np.atleast_1d(x)]
    if on == "quantile":
        return [f"p={v:.4g}" for v in np.atleast_1d(x)]
    if on == "param":
        return [str(x)]
    return ["mean"]


# -- what can be checked ----------------------------------------------------


def refusal(model: Any) -> str | None:
    """Why ``model``'s design cannot be reproduced by the check (a
    sentence saying what to do instead), or ``None`` where it can: the
    cheap question the bounds matrix asks of a model before it lists a
    cell as one a user can check. A parametric regression model is asked
    its own family's question
    (:mod:`surpyval.univariate.regression._coverage_check`)."""
    return _family(model).refusal(model)


def _plain_refusal(model: Any) -> str | None:
    """:func:`refusal` of a plain parametric model."""
    from . import _bootstrap
    from .parametric import is_custom_distribution

    if getattr(model.dist, "discrete", False) or is_custom_distribution(
        model.dist
    ):
        kind = (
            "a custom distribution"
            if is_custom_distribution(model.dist)
            else "a discrete distribution"
        )
        return (
            f"coverage_check does not yet simulate {kind}: its data are "
            "not the lifetimes and right-censoring the check reproduces. "
            + INSTEAD
        )
    data = getattr(model, "data", None)
    if data is None:
        return (
            "coverage_check needs the data the model was fitted to (their "
            "units and censoring are the design it simulates); this model "
            "was built from parameters, or restored from a dict saved "
            "without its data. Fit it to the data, or save it with "
            "to_dict(with_data=True). " + INSTEAD
        )
    if getattr(model, "weighted", False):
        return (
            "coverage_check does not simulate a weighted fit: the weights' "
            "design (a survey's, or inverse-probability weights) is not in "
            "the data. Use a bootstrap bound (method='bootstrap'), the case "
            "bootstrap of the weighted units."
        )
    if model.lfp or model.zi:
        which = "limited-failure (lfp=True)" if model.lfp else "zero-inflated"
        return (
            f"coverage_check does not yet simulate a {which} model: its "
            "never-failing or dead-on-arrival units need a design of their "
            "own. Use random_data to simulate it by hand and refit each "
            "data set, or a bootstrap bound (method='bootstrap')."
        )
    if model.method != "MLE" and model.method not in _bootstrap.REFIT_METHODS:
        return (
            f"coverage_check cannot refit a model fitted by "
            f"{model.method!r}; it refits by maximum likelihood or by "
            f"{', '.join(_bootstrap.REFIT_METHODS)}. " + INSTEAD
        )
    c = np.asarray(data["c"])
    x = np.asarray(data["x"], dtype=float)
    if x.ndim > 1 or np.isin(c, (-1, 2)).any():
        return (
            "coverage_check does not yet reproduce left- or "
            "interval-censored data: their inspection times are a design "
            "the data do not record. " + INSTEAD
        )
    t = np.asarray(data["t"], dtype=float).reshape(-1, 2)
    if np.isfinite(t).any():
        return (
            "coverage_check does not yet reproduce truncated data: how "
            "units entered the study is a design the data do not record. "
            + INSTEAD
        )
    n = np.asarray(data["n"], dtype=float)
    if not np.all(n == np.round(n)):
        return (
            "coverage_check needs whole counts n (units); this model's "
            "data have fractional counts. " + INSTEAD
        )
    return None


def _refuse_model(model: Any) -> None:
    reason = refusal(model)
    if reason is not None:
        raise ValueError(reason)


# -- the model's family -----------------------------------------------------


@dataclass(frozen=True)
class Family:
    """What the check needs of a family of models: why it cannot check
    one (``refusal``), the data's rows ``(x, c, n)`` the design is read
    from (``units``), the start of the support (``support_low``), one
    censoring time per unit put in the units' order (``unit_times``), a
    simulated data set (``simulate``), its refit (``refit``), what is
    bounded (``target``: ``(x, truth, bound_of)``), the fixed parameters
    (``fixed_names``), the note a result carries (``note``), and the bound
    keywords the check cannot pass on (``reserved``)."""

    refusal: Callable[[Any], str | None]
    units: Callable[[Any], tuple]
    support_low: Callable[[Any], float]
    unit_times: Callable[[Any, Any], Any]
    simulate: Callable[[Any, Any, np.random.Generator], tuple]
    refit: Callable[[Any, tuple], Any]
    target: Callable[[Any, str, Any, Any], tuple]
    fixed_names: Callable[[Any], set]
    note: Callable[[Any, Any], str | None]
    reserved: tuple[str, ...] = ()
    #: The covariate row a bound is checked at, for the result (none
    #: for the plain models, or a regression's parameter).
    covariate_row: Callable[[Any, str, Any], Any] = lambda model, on, Z: None
    #: Whether the family's data have covariates (held at their rows).
    covariates: bool = False
    #: The names of a covariate row's columns, for the result.
    covariate_names: Callable[[Any], Any] = lambda model: None


def _is_regression(model: Any) -> bool:
    """Whether ``model`` is a parametric regression's. Its class is looked
    up, not imported: every likelihood-ratio bound asks, and a model of a
    class that was never loaded cannot be. The import takes a second, and
    pandas and formulaic with it, for a plain Weibull."""
    module = sys.modules.get(
        "surpyval.univariate.regression.parametric_regression_model"
    )
    kind = getattr(module, "ParametricRegressionModel", None)
    return kind is not None and isinstance(model, kind)


def _family(model: Any) -> Family:
    """The check's family of ``model``: a parametric regression model's
    (its own module), or the plain parametric models'."""
    if _is_regression(model):
        from surpyval.univariate.regression._coverage_check import FAMILY

        return FAMILY
    return PLAIN


# -- the design -------------------------------------------------------------


@dataclass(frozen=True)
class _Design:
    """How each replicate's data are drawn: ``name``, the units ``n``,
    the type I time ``censor_time``, the type II ``failures``, the
    per-unit ``times`` of a fixed design, or the reverse Kaplan-Meier
    ``censoring`` (with ``tau``, where its leftover mass goes)."""

    name: str
    n: int
    censor_time: float | None = None
    failures: int | None = None
    times: npt.NDArray | None = None
    censoring: Any = None
    tau: float | None = None


def _units(model: Any) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    data = model.data
    x = np.asarray(data["x"], dtype=float)
    c = np.asarray(data["c"], dtype=int)
    n = np.asarray(data["n"], dtype=float).astype(int)
    return x, c, n


def _reverse_km(x: npt.NDArray, c: npt.NDArray, n: npt.NDArray) -> _Design:
    from surpyval import KaplanMeier

    keep = n > 0
    km = KaplanMeier.fit(x[keep], c=1 - c[keep], n=n[keep])
    return _Design(
        "random", int(n.sum()), censoring=km, tau=float(x[keep].max())
    )


def _detect(model: Any, fam: Family | None = None) -> _Design:
    """The design the data show (the module's docstring)."""
    x, c, n = (fam or _family(model)).units(model)
    total = int(n.sum())
    censored = (c == 1) & (n > 0)
    failed = (c == 0) & (n > 0)
    if not censored.any():
        return _Design("complete", total)
    times = np.unique(x[censored])
    if times.size == 1:
        last = x[failed].max() if failed.any() else -np.inf
        if times[0] > last:
            return _Design("type1", total, censor_time=float(times[0]))
        if times[0] == last:
            r = int(n[failed].sum())
            _warn_ambiguous(int(n[censored].sum()), float(times[0]), r)
            return _Design("type2", total, failures=r)
    return _reverse_km(x, c, n)


def _warn_ambiguous(censored: int, time_: float, r: int) -> None:
    """Every censored unit at the last failure: a test stopped at that
    failure (type II), or a test stopped at that time with a failure on
    it (type I). The check simulates type II, and says so."""
    warnings.warn(
        f"coverage_check: all {censored} censored units are at {time_:g}, "
        f"the time of the last failure, so the design is ambiguous: a test "
        f"stopped at its failure {r} (type II), or one stopped at time "
        f"{time_:g} with a failure on it (type I). It is simulated as type "
        f"II; pass design={time_:g} if the test stopped at a time, or "
        "design='type2' to say it was type II (and not be warned).",
        stacklevel=caller_stacklevel(),
    )


def _design(model: Any, design: Any, fam: Family | None = None) -> _Design:
    """The design to simulate: detected, named, or given as times."""
    fam = fam or _family(model)
    if design is None:
        return _detect(model, fam)
    x, c, n = fam.units(model)
    total = int(n.sum())
    if isinstance(design, str):
        check_option("design", design, DESIGNS)
        if design == "complete":
            return _Design("complete", total)
        if design == "random":
            return _reverse_km(x, c, n)
        if design == "type2":
            r = int(n[(c == 0)].sum())
            if r == 0:
                raise ValueError(
                    "design='type2' stops each data set at the data's "
                    "failure count, and the data have no failures; pass "
                    "design='type1', or the censoring times themselves."
                )
            return _Design("type2", total, failures=r)
        # type1
        if not (c == 1).any():
            raise ValueError(
                "design='type1' censors at the data's censoring time, and "
                "the data have no censored units; pass the censoring time "
                "itself as design=T."
            )
        return _Design("type1", total, censor_time=float(x[c == 1].max()))
    try:
        kind = np.asarray(design).dtype.kind
        values = np.asarray(design, dtype=float)
    except (TypeError, ValueError):
        kind, values = "O", None
    # numbers only: a bool (True is 1.0) or a string is not a time
    if values is None or kind not in "iuf" or np.isnan(values).any():
        raise ValueError(
            "design must be one of 'complete', 'type1', 'type2' or "
            "'random', a censoring time (type I), or one censoring time "
            f"per unit ({total}); got {design!r}."
        )
    if values.ndim != 0 and values.shape != (total,):
        raise ValueError(
            f"design: give one censoring time per unit, {total} (the "
            f"data's units, the sum of n); got an array of shape "
            f"{values.shape}."
        )
    low = fam.support_low(model)
    if not (values > low).all():
        raise ValueError(
            f"design: a censoring time must be above the start of the "
            f"model's support, {low:g} (a unit censored there is never "
            f"observed to fail); got {np.min(values):g}. Pass censoring "
            "times inside the support."
        )
    if np.isinf(values).all():
        # censored at infinity: nothing is censored
        return _Design("complete", total)
    if values.ndim == 0:
        return _Design("type1", total, censor_time=float(values))
    return _Design("fixed", total, times=fam.unit_times(model, values))


def _simulate(
    model: Any, design: _Design, rng: np.random.Generator
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """One data set ``(x, c, n)`` of the design, drawn from the model:
    the lifetimes first, then (for random censoring) the censoring
    times, from the replicate's own generator."""
    life = np.asarray(
        model.random(design.n, random_state=rng), dtype=float
    ).ravel()
    ones = np.ones(design.n)
    if design.name == "complete":
        return life, np.zeros(design.n, dtype=int), ones
    if design.name == "type2":
        r = int(design.failures or 0)
        if r >= design.n:
            return life, np.zeros(design.n, dtype=int), ones
        ordered = np.sort(life)
        return (
            np.r_[ordered[:r], ordered[r - 1]],
            np.r_[np.zeros(r, dtype=int), 1],
            np.r_[np.ones(r), design.n - r],
        )
    limit = censoring_times(design, rng)
    c = (life > limit).astype(int)
    return np.minimum(life, limit), c, ones


def censoring_times(design: _Design, rng: np.random.Generator) -> Any:
    """Each unit's censoring time under a type I, fixed or random design:
    for random censoring, one independent draw per unit from the reverse
    Kaplan-Meier, its leftover probability at ``tau``."""
    if design.name == "type1":
        return design.censor_time
    if design.name == "fixed":
        return design.times
    limit = np.asarray(
        design.censoring.random(design.n, random_state=rng), dtype=float
    )
    tau = float(design.tau if design.tau is not None else np.inf)
    return np.where(np.isfinite(limit), limit, tau)


# -- the bound --------------------------------------------------------------


def check_points(on: str, x: Any) -> npt.NDArray:
    """The times (or, for ``on="quantile"``, the probabilities) ``x``
    as a checked 1-D array."""
    name = "x" if on in FUNCTIONS else "x (the probabilities)"
    try:
        pts = np.atleast_1d(np.asarray(x, dtype=float))
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be numbers for on={on!r}; got {x!r}."
        ) from None
    if x is None or pts.ndim != 1 or pts.size == 0:
        raise ValueError(
            f"{name}: give the points to check, a number or a 1-D "
            f"array, for on={on!r}; got {x!r}."
        )
    if not np.isfinite(pts).all():
        raise ValueError(
            f"{name} must be finite numbers for on={on!r}; got {x!r}."
        )
    if on == "quantile" and not ((pts > 0) & (pts < 1)).all():
        raise ValueError(
            "x (the probabilities) must be strictly between 0 and "
            f"1 for on='quantile'; got {x!r}."
        )
    return pts


def _plain_target(
    model: Any, on: str, x: Any, Z: Any = None
) -> tuple[Any, npt.NDArray, Callable[..., Any]]:
    """``(x, truth, bound_of)``: the checked ``x`` as the bound takes it,
    the model's value of what is bounded, and ``bound_of(m, **kw)``, the
    bound of a model ``m``."""
    if on in FUNCTIONS or on == "quantile":
        pts = check_points(on, x)
        if on == "quantile":
            truth = np.asarray(model.qf(pts), dtype=float).reshape(-1)
            return pts, truth, lambda m, **kw: m.quantile_cb(pts, **kw)
        truth = np.asarray(getattr(model, on)(pts), dtype=float).reshape(-1)
        return pts, truth, lambda m, **kw: m.cb(pts, on=on, **kw)
    if on == "param":
        if not isinstance(x, str):
            raise ValueError(
                "x: name the parameter to check for on='param', one of "
                f"{_param_names(model)}; got {x!r}."
            )
        from . import _bootstrap

        if x in _bootstrap._fixed(model):
            raise ValueError(
                f"x: {x!r} is fixed (fixed= at fit), not estimated, so it has "
                "no bound to check. Check another parameter, or refit with "
                f"{x!r} free."
            )
        if x == "gamma" and model.offset:
            value = float(model.gamma)
        else:
            try:
                core, i = model._resolve_param_name(x)
            except ValueError as error:
                raise ValueError(
                    f"x: {error} (on='param' checks param_cb(x))."
                ) from None
            value = float(model.params[i])
        return (
            x,
            np.array([value]),
            lambda m, **kw: m.param_cb(x, **kw),
        )
    # the mean
    if x is not None:
        raise ValueError(
            f"x: on='mean' checks mean_cb, which takes no x; got {x!r}. "
            "Leave x out."
        )
    return (
        None,
        np.array([float(model.mean())]),
        lambda m, **kw: m.mean_cb(**kw),
    )


def _param_names(model: Any) -> list[str]:
    names = list(model.dist.parameter_names)
    if model.offset:
        names.insert(0, "gamma")
    return names


def _ends(out: Any, bound: str, size: int) -> tuple[npt.NDArray, npt.NDArray]:
    """A bound's output as ``(lower, upper)`` arrays of ``size``."""
    values = np.asarray(out, dtype=float)
    if bound == "two-sided":
        pair = values.reshape(-1, 2)
        lower, upper = pair[:, 0], pair[:, 1]
    elif bound == "lower":
        lower = values.reshape(-1)
        upper = np.full(lower.shape, np.inf)
    else:
        upper = values.reshape(-1)
        lower = np.full(upper.shape, -np.inf)
    if lower.size != size:  # pragma: no cover (a bound's shape changed)
        raise RuntimeError(
            f"coverage_check: the bound gave {lower.size} values for "
            f"{size} points"
        )
    return lower, upper


def _inner_fits(
    method: str | None, n_boot: int, units: int, options: dict
) -> int:
    """The fits a nested bound runs inside one replicate."""
    if method == "bootstrap":
        return int(n_boot)
    if method == "bca":
        return int(n_boot) + units
    if method == "pivotal":
        return int(options.get("n_sim", 9999))
    return 0


def _duration(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


def _check_n(name: str, value: Any, least: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < least
    ):
        raise ValueError(
            f"{name} must be a whole number of at least {least}; got "
            f"{value!r}."
        )
    return int(value)


_RESERVED = ("alpha_ci", "bound", "method", "random_state", "n_boot")

#: Exceptions a replicate never counts as a miss: they are errors in the
#: code (the package's or the caller's), not in the data, and a miss
#: would hide them. They propagate.
PROGRAMMING_ERRORS = (TypeError, AttributeError, NameError)

#: ``on``: the argument of a function bound that says which function;
#: coverage_check sets it, as it does the bound method's arguments before
#: ``alpha_ci`` (what is bounded: the times, a parameter's name, the
#: probabilities, the covariate row).
_ON_ARGUMENT = "on"

#: The bound method ``on`` calls, for the keywords it takes.
BOUND_METHOD = {
    **{f: "cb" for f in FUNCTIONS},
    "param": "param_cb",
    "quantile": "quantile_cb",
    "mean": "mean_cb",
}


def _bound_options(
    method: str | None,
    n_boot: int,
    bound_options: Any,
    on: str = "sf",
    owner: Any = None,
    reserved: tuple[str, ...] = (),
) -> dict:
    """The keywords every replicate's bound is called with, beyond the
    level and the side (its seed is added per replicate). A key the
    bound method (``BOUND_METHOD[on]`` of ``owner``, the model's class)
    does not take is refused, naming ``bound_options``; so is one of
    the arguments the check sets itself (what is bounded, and ``on``),
    and one of the family's ``reserved``."""
    options: dict[str, Any] = {}
    if bound_options is not None:
        if not isinstance(bound_options, dict):
            raise ValueError(
                "bound_options must be a dict of the bound's own "
                f"keywords (such as {{'n_sim': 999}}); got {bound_options!r}."
            )
        clash = sorted(set(bound_options) & set(_RESERVED))
        if clash:
            raise ValueError(
                f"bound_options: pass {', '.join(clash)} as coverage_check's "
                "own argument, not in bound_options."
            )
        import inspect

        if owner is None:
            from .parametric import Parametric

            owner = Parametric
        name = BOUND_METHOD[on]
        params = list(inspect.signature(getattr(owner, name)).parameters)
        params = [p for p in params if p != "self"]
        # what is bounded: the arguments before alpha_ci, and on
        bound_args = params[: params.index("alpha_ci")]
        if _ON_ARGUMENT in params:
            bound_args.append(_ON_ARGUMENT)
        takes = set(params) - {*_RESERVED, *bound_args, *reserved}
        target = sorted(str(k) for k in bound_options if k in bound_args)
        if target:
            raise ValueError(
                f"bound_options: {', '.join(target)} is what the check "
                f"bounds with {name}, set by coverage_check's own x, Z and "
                "on; pass it there, not in bound_options."
            )
        kept = sorted(str(k) for k in bound_options if k in reserved)
        if kept:
            raise ValueError(
                f"bound_options: {', '.join(kept)} cannot be passed on: it "
                "labels rows of your data, which the simulated data sets "
                "do not have. Leave it out."
            )
        unknown = sorted(str(k) for k in bound_options if k not in takes)
        if unknown:
            offered = (
                f"it takes {', '.join(sorted(takes))}"
                if takes
                else "it takes no further keywords"
            )
            raise ValueError(
                f"bound_options: {', '.join(unknown)} is not a keyword of "
                f"{name}, the bound on={on!r} checks; {offered} (beside "
                "coverage_check's own alpha_ci, bound, method, n_boot and "
                "random_state)."
            )
        options.update(bound_options)
    if method is not None:
        options["method"] = method
    if method in ("bootstrap", "bca"):
        options["n_boot"] = n_boot
    return options


# -- the check --------------------------------------------------------------


def _plain_refit(model: Any, sample: tuple) -> Any:
    return _refit(model, *sample)


def _refit(model: Any, x: Any, c: Any, n: Any) -> Any:
    from . import _bootstrap

    return model.dist.fit(
        x,
        c=c,
        n=n,
        offset=model.offset,
        fixed=_bootstrap._fixed(model) or None,
        **_bootstrap._method_options(model),
    )


def _replicate(
    model: Any,
    fam: Family,
    design: _Design,
    seed: np.random.SeedSequence,
    bound_of: Callable[..., Any],
    kwargs: dict,
    seeded: bool,
    size: int,
) -> tuple[npt.NDArray, npt.NDArray, str, str, str]:
    """One replicate's ``(lower, upper, status, first, error)``:
    ``status`` is ``"failed"`` (the simulation or the refit raised; the
    ends ``nan``), ``"bound_failed"`` (the bound raised on the refit; the
    ends ``nan``), ``"unverified"`` or ``"ok"``, with ``"+warned"`` where
    anything warned; ``first`` the error's message (or the first
    warning's), or ``""``; ``error`` the exception's type name, or ``""``.
    A ``PROGRAMMING_ERRORS`` exception propagates."""
    rng = np.random.default_rng(seed)
    nan = np.full(size, np.nan)
    first = ""
    error_type = ""
    fitted = False
    with collecting_warnings() as caught:
        with np.errstate(all="ignore"):
            try:
                sample = fam.simulate(model, design, rng)
                refit = fam.refit(model, sample)
                call = dict(kwargs)
                if seeded:
                    call["random_state"] = int(rng.integers(2**63 - 1))
                fitted = True
            except PROGRAMMING_ERRORS:
                raise
            except Exception as error:  # a failed refit: a counted miss
                lower, upper, status = nan, nan, "failed"
                error_type = type(error).__name__
                first = f"{error_type}: {error}"
            if fitted:
                try:
                    out = bound_of(refit, **call)
                    lower, upper = _ends(out, kwargs["bound"], size)
                    fitted_by = getattr(refit, "method", None) or getattr(
                        refit, "how", "MLE"
                    )
                    status = (
                        "unverified"
                        if fitted_by == "MLE"
                        and getattr(refit, "maximum", "verified")
                        not in AT_A_MAXIMUM
                        else "ok"
                    )
                except PROGRAMMING_ERRORS:
                    raise
                except Exception as error:  # the bound failed: a miss
                    lower, upper, status = nan, nan, "bound_failed"
                    error_type = type(error).__name__
                    first = f"{error_type}: {error}"
    if caught:
        status += "+warned"
        first = first or str(caught[0].message)
    return lower, upper, status, first, error_type


def coverage_check(
    model: Any,
    x: Any,
    on: str,
    alpha_ci: float,
    bound: str,
    method: str | None,
    n_sim: int,
    design: Any,
    n_boot: int,
    bound_options: Any,
    random_state: Any,
    Z: Any = None,
) -> CoverageCheck:
    """``Parametric.coverage_check`` and
    ``ParametricRegressionModel.coverage_check`` (see their docstrings):
    ``Z`` is the regression's covariate row."""
    on = {"R": "sf", "F": "ff"}.get(on, on)
    check_option("on", on, ON)
    check_option("bound", bound, BOUNDS)
    check_alpha_ci(alpha_ci)
    n_sim = _check_n("n_sim", n_sim, 2)
    n_boot = _check_n("n_boot", n_boot, 1)
    if method is not None and not isinstance(method, str):
        raise ValueError(
            "method must be the name of one of the bound's methods (such "
            f"as 'wald', 'lr' or 'bootstrap'), or None; got {method!r}."
        )
    fam = _family(model)
    _refuse_model(model)
    pts, truth, bound_of = fam.target(model, on, x, Z)
    if not np.isfinite(truth).all():
        raise ValueError(
            f"coverage_check: the fitted model's value of what is bounded "
            f"is not finite ({truth}), so no bound can cover it; choose "
            "other points x."
        )
    plan = _design(model, design, fam)
    options = _bound_options(
        method, n_boot, bound_options, on, type(model), fam.reserved
    )
    kwargs = {"alpha_ci": alpha_ci, "bound": bound, **options}
    seeded = method in NESTED
    # The bound on the model itself, first: it refuses what it does not
    # take (a method it does not have, an option it does not know) with
    # its own message, before anything is simulated.
    # Its warnings are the user's, about their own model's bound.
    check_kwargs = dict(kwargs)
    if seeded:
        check_kwargs["random_state"] = 0
    bound_of(model, **check_kwargs)

    root = np.random.SeedSequence(
        as_generator(random_state).integers(2**63 - 1, size=4)
    )
    seeds = root.spawn(n_sim)
    lower = np.empty((n_sim, truth.size))
    upper = np.empty((n_sim, truth.size))
    status: list[str] = []
    #: the first message of each kind: a failed refit, a failed bound, a
    #: warning
    said: dict[str, str] = {}
    #: the bound failures by exception type: (count, first message)
    by_type: dict[str, list] = {}
    fits = n_sim * (1 + _inner_fits(method, n_boot, plan.n, options))
    start = time.perf_counter()
    for k, seed in enumerate(seeds):
        began = time.perf_counter()
        lower[k], upper[k], s, first, error_type = _replicate(
            model, fam, plan, seed, bound_of, kwargs, seeded, truth.size
        )
        status.append(s)
        if first:
            said.setdefault(s.split("+")[0], first)
        if s.startswith("bound_failed"):
            by_type.setdefault(error_type, [0, first])[0] += 1
        if k == 1:
            # the second replicate's time: the first carries the warm-up
            _warn_cost(time.perf_counter() - began, n_sim, fits, method)
    seconds = time.perf_counter() - start

    refit_failed = np.array([s.startswith("failed") for s in status])
    bound_failed = np.array([s.startswith("bound_failed") for s in status])
    failed = refit_failed | bound_failed
    # a replicate produced a bound where it did not fail and some point's
    # bound is not nan
    all_nan = (np.isnan(lower) | np.isnan(upper)).all(axis=1) & ~failed
    if (failed | all_nan).all():
        first_said = said.get("failed") or said.get("bound_failed", "")
        text = (
            f"coverage_check: no replicate of the {n_sim} produced a bound "
            f"({int(refit_failed.sum())} refits and "
            f"{int(bound_failed.sum())} bounds raised, and "
            f"{int(all_nan.sum())} bounds were nan), so no coverage can "
            "be measured. "
        )
        if first_said:
            text += f"The first to raise said: {first_said!r}. "
        if refit_failed.any():
            text += (
                f"Check the design ({plan.name}): with too few failures a "
                "data set cannot be fitted. "
            )
        text += (
            "The bound may not exist for data like these: pass another "
            "method or design (design=), or simulate one data set with "
            "model.random, fit it and call the bound to see why."
        )
        raise ValueError(text)
    counts = coverage_counts(lower[~failed], upper[~failed], truth)
    hits = counts.hits
    coverage = np.asarray(hits / n_sim, dtype=float)
    row = fam.covariate_row(model, on, Z)
    result = CoverageCheck(
        on=on,
        x=pts,
        method=method,
        alpha_ci=float(alpha_ci),
        bound=bound,
        nominal=1.0 - float(alpha_ci),
        design=plan.name,
        censor_time=plan.censor_time,
        failures=plan.failures,
        n=plan.n,
        n_sim=n_sim,
        truth=truth,
        coverage=coverage,
        standard_error=np.sqrt(coverage * (1.0 - coverage) / n_sim),
        covered=hits,
        below=counts.below,
        above=counts.above,
        nan_bounds=counts.missing,
        failed=int(refit_failed.sum()),
        bound_failed=int(bound_failed.sum()),
        unverified=sum(s.startswith("unverified") for s in status),
        warned=sum(s.endswith("+warned") for s in status),
        fits=fits,
        seconds=seconds,
        note=fam.note(model, plan),
        Z=row,
        observed_covariates=fam.covariates,
        Z_names=None if row is None else fam.covariate_names(model),
    )
    _warn_misses(result, said, by_type)
    return result


def _warn_cost(first: float, n_sim: int, fits: int, method: Any) -> None:
    """After the second replicate (the first carries the warm-up): warn
    of a nested bound's cost, or of any run estimated past
    ``LONG_RUN``, from the second replicate's time."""
    estimate = first * n_sim
    if method not in NESTED and estimate <= LONG_RUN:
        return
    warnings.warn(
        f"coverage_check: {n_sim} replicates, about {fits} fits in all "
        f"(a refit per replicate"
        + (
            f", and the {method} bound's own fits inside each"
            if method in NESTED
            else ""
        )
        + f"); a replicate takes about {first:.2g} s, so the check should "
        f"take about {_duration(estimate)}. Interrupt it and pass a smaller "
        "n_sim (or n_boot) for a quicker, less precise check: the Monte "
        "Carlo standard error is sqrt(c (1 - c) / n_sim), 0.0154 at a "
        "coverage of 0.95 with n_sim=200.",
        stacklevel=caller_stacklevel(),
    )


def _warn_misses(
    result: CoverageCheck, said: dict[str, str], by_type: dict[str, list]
) -> None:
    """One warning, at the end, counting the replicates whose bound was
    not produced (counted as misses: refits and bounds that raised, and
    ``nan`` bounds), the bound failures by exception type with the first
    message of each, the refits not at a verified maximum (kept) and the
    replicates that warned."""
    nan = int(result.nan_bounds.max(initial=0))
    if not (
        result.failed
        or result.bound_failed
        or nan
        or result.unverified
        or result.warned
    ):
        return
    n_sim = result.n_sim
    text = "coverage_check: "
    parts = []
    if result.failed:
        parts.append(f"{result.failed} of {n_sim} replicates' refit raised")
    if result.bound_failed:
        parts.append(
            f"{result.bound_failed} of {n_sim} replicates' bound raised on "
            "the refit"
        )
    if nan:
        parts.append(
            f"{nan} of {n_sim} replicates gave a nan bound (at the point "
            "with the most)"
        )
    if parts:
        text += (
            " and ".join(parts) + "; each is counted as a miss, since a "
            "bound the method did not produce did not cover. "
        )
    if by_type:
        text += (
            "The bounds raised: "
            + "; ".join(
                f"{name} {count} times, first: {message!r}"
                for name, (count, message) in by_type.items()
            )
            + ". "
        )
    if result.unverified:
        text += (
            f"{result.unverified} of {n_sim} refits did not reach a "
            "verified maximum; their bounds are counted as computed. "
        )
    if result.warned:
        text += (
            f"{result.warned} of {n_sim} replicates' refit or bound warned. "
        )
    if "failed" in said:
        text += f"The first refit to fail said: {said['failed']!r}. "
    first_warning = next(
        (v for k, v in said.items() if k not in ("failed", "bound_failed")),
        "",
    )
    if first_warning and not ("failed" in said or "bound_failed" in said):
        text += f"The first replicate to warn said: {first_warning!r}. "
    if result.failed:
        text += (
            "Simulated data sets with few failures cause most refit "
            "failures: check the design (result.design). "
        )
    if result.bound_failed or nan:
        text += (
            "A bound that fails on many data sets of this design is one to "
            "be wary of here; check another method (method=) the same way. "
        )
    text += (
        "To see why, simulate one data set with model.random, fit it and "
        "call the bound."
    )
    warnings.warn(text, stacklevel=caller_stacklevel())


def _plain_units(model: Any) -> tuple:
    return _units(model)


def _plain_support_low(model: Any) -> float:
    return float(np.asarray(model.support, dtype=float)[0])


def _plain_unit_times(model: Any, values: Any) -> Any:
    return values


def _plain_fixed(model: Any) -> set:
    from . import _bootstrap

    return set(_bootstrap._fixed(model))


#: The plain parametric models' family of the check.
PLAIN = Family(
    refusal=_plain_refusal,
    units=_plain_units,
    support_low=_plain_support_low,
    unit_times=_plain_unit_times,
    # by name, so that a test's patch of the module's functions applies
    simulate=lambda model, design, rng: _simulate(model, design, rng),
    refit=lambda model, sample: _plain_refit(model, sample),
    target=_plain_target,
    fixed_names=_plain_fixed,
    note=lambda model, design: None,
)
