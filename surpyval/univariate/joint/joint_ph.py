"""The joint model fitter: :func:`JointPH` and ``WeibullJointPH`` (#891).

The hazard follows the marker's current value, its slope, the area under
it, or more than one (``link``)."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import hessian, jacobian, value_and_grad
from scipy.optimize import minimize

from surpyval.univariate.regression._aliasing import (
    aliased_columns,
    constant_columns,
    dataframe_covariates,
    fit_columns,
    warn_aliased,
)
from surpyval.univariate.regression._no_maximum import (
    NO_PENALTY,
    refusal_wanted,
    refuse_separated,
)
from surpyval.utils.covariates import finite_covariate_mask
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    reached,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.no_maximum_proof import Model as Law
from surpyval.utils.no_maximum_proof import prove, rows_of
from surpyval.utils.reading import as_array, possible, ranges
from surpyval.utils.readings_entry import markers_by_row, takes_joint_readings
from surpyval.utils.shapes import numeric_array
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import normalise_unit, takes_unit
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import (
    caller_stacklevel,
    collecting_warnings,
    ignoring_warnings,
    warn_no_covariance,
)

from ._bounds import FitData
from ._ends import (
    FARTHEST,
    LEVEL,
    OFF,
    STEEP,
    STEEPER,
    Straight,
    limit_of,
    warn_small_shapes,
)
from ._likelihood import (
    LINKS,
    MAX_VARYING,
    JointArrays,
    Layout,
    MarkerPaths,
    Model,
    PathFunction,
    at_their_modes,
    block_labels,
    check_integration,
    check_lag,
    check_random_effects,
    check_weight,
    neg_ll,
    path_jacobian,
    place,
    several_markers,
    varying_jacobian,
)
from ._markers import (
    completed,
    known,
    marker_start,
    read_enough,
    refuse_what_ties_modes,
    settled_marker_start,
    survival_stage,
    survival_start,
)
from ._ranges import MOST_VARYING, POINTS
from ._steep import can_be_steep
from .compare import LinkComparison, compare_links
from .joint_model import (
    HOWS,
    JointModel,
    covariate_parts,
    effect_name,
    parameter_names,
    path_formula,
    reported_log_alpha,
    reported_params,
    shareable,
    structure_words,
)

#: How far off the log-likelihood of a fit that passes its checks may be by
#: its integrals over age. By the grid over the path parameters it may be
#: further off (:data:`~._likelihood.GRID_LOST`): of 321 such fits of a dozen
#: items 14 were, by more than this, and by 0.02 at most.
_AGE_KNOWN = 1e-6
#: The most rounds of placing the nodes and searching from them, and the most
#: steps of one search. (A fit takes some tens of them. By nodes that are held
#: a likelihood can seem to rise without end, which 5,000 steps were spent on.)
_ROUNDS = 10
_STEPS = 1000
#: ... from it along the ways of :func:`_towards_an_end`, and from where those
#: ended, of the best of them and the most that are tried.
_STRAIGHT_ROUNDS = 40
_LAST_ROUNDS = 4
_LAST_STARTS = 3
#: The largest ``log alpha``, in size, of a model that is reported (a double
#: holds up to 709), and the most searches to find one that has it.
_ALPHA_LOG = 700.0
_ALPHA_ROUNDS = 20
#: How far one round goes with its nodes held where they are, at most, in
#: standard errors of a parameter (the whitening's), and by how much less the
#: next goes after one whose step was too long for its nodes. One of a fit
#: with late entry went 350,000 of them, in 5,000 steps that took minutes and
#: led nowhere.
_HELD_WITHIN = 50.0
_HELD_LESS = 5.0
#: Rounds stop once the log-likelihood moves less than this between them
#: (relative, with an absolute floor of the same in log-likelihood units).
_ROUND_TOL = 1e-10
#: A verified maximum's gradient, in standard errors of each parameter.
_GTOL = 1e-4

#: What a built-in path cannot give the hazard to follow, and why: the
#: Lloyd-Lipow path has no finite area from age 0, and its slope and the
#: logarithmic path's are unbounded at age 0 (the power path's is too for
#: a power below 1, which only the fit can tell: ``_check_power``).
_CANNOT_FOLLOW = {
    ("Lloyd-Lipow", "cumulative"): (
        "The Lloyd-Lipow path a - b / t has no finite area from age 0, so "
        "the hazard cannot follow its cumulative"
    ),
    ("Lloyd-Lipow", "slope"): (
        "The Lloyd-Lipow path a - b / t has the slope b / t^2, unbounded at "
        "age 0, so the hazard cannot follow its slope"
    ),
    ("Logarithmic", "slope"): (
        "The Logarithmic path a + b ln(t) has the slope b / t, unbounded at "
        "age 0, so the hazard cannot follow its slope"
    ),
}


def cannot_follow(path_model: Any, links: Any) -> list[str]:
    """Why the hazard cannot follow each of ``links`` of ``path_model``
    (a built-in path, or one on links), one reason a link; empty where it
    can follow them all."""
    name = str(getattr(getattr(path_model, "base", path_model), "name", ""))
    return [
        _CANNOT_FOLLOW[(name, link)]
        for link in links
        if (name, link) in _CANNOT_FOLLOW
    ]


#: The built-in paths whose value at age 0 is infinite, so the hazard
#: cannot follow their value with a lag (before the lag it follows the
#: value at age 0).
_INFINITE_AT_ZERO = {
    "Lloyd-Lipow": "The Lloyd-Lipow path a - b / t",
    "Logarithmic": "The Logarithmic path a + b ln(t)",
}


def _check_lag_at_zero(path_model: Any, links: Any, lag: float) -> None:
    """Refuse a lag on the value of a path whose value at age 0 is
    infinite: before the lag the hazard follows the value at age 0."""
    name = str(getattr(getattr(path_model, "base", path_model), "name", ""))
    if lag > 0 and "value" in links and name in _INFINITE_AT_ZERO:
        raise ValueError(
            f"{_INFINITE_AT_ZERO[name]} is infinite at age 0, and with a "
            "lag the hazard follows the value at age 0 until the lag has "
            "passed, so it cannot follow this path's value with a lag. "
            "Use lag=0, or a path that is finite at age 0, such as "
            "LinearPath, ExponentialPath or PowerPath."
        )


def _marker_lag_lines(lag: Any, weight: Any) -> list:
    """The fitter printout's lines of the lags and weights of several
    markers (one for all, or by marker)."""
    out = []
    if isinstance(lag, Mapping):
        said = [f"{m} {v:g}" for m, v in lag.items() if v > 0]
        if said:
            out.append("lag: " + ", ".join(said))
    elif lag > 0:
        out.append(f"lag: {lag:g}")
    if isinstance(weight, Mapping):
        said = [f"{m} {w[0]} {w[1]:g}" for m, w in weight.items() if w]
        if said:
            out.append("weight: " + ", ".join(said))
    elif weight is not None:
        out.append("weight: {} {:g}".format(*weight))
    return out


def _check_start_at_zero(fitter: Any, mu: npt.NDArray) -> None:
    """Refuse a lag on the value of a path (of one's own) whose value at
    age 0 is not finite at the average item's parameters ``mu``."""
    if fitter.lag <= 0 or "value" not in fitter.link:
        return
    with np.errstate(all="ignore"):
        at_zero = np.asarray(
            fitter.path_model.path(0.0, *np.asarray(mu, dtype=float)),
            dtype=float,
        )
    if not np.all(np.isfinite(at_zero)):
        raise ValueError(
            f"The {fitter.path_model.name} path is not finite at age 0 for "
            "the average item (the readings put it there), and with a lag "
            "the hazard follows the value at age 0 until the lag has "
            "passed. Use lag=0, or a path that is finite at age 0."
        )


def _instead(path_model: Any, survival: str, refused: Any) -> str:
    """What to use in place of the ``refused`` links of ``path_model``:
    the links it can take, and for the slope a path whose slope is finite
    at age 0."""
    usable = [
        link
        for link in LINKS
        if link not in refused
        and not cannot_follow(path_model, (link,))
        and not (survival == "AFT" and link == "cumulative")
    ]
    out = "Use link=" + " or ".join(repr(link) for link in usable)
    if "slope" in refused:
        return out + (
            ", or for the slope link a path whose slope is finite at age 0, "
            "such as LinearPath, QuadraticPath or ExponentialPath."
        )
    return out + ", or another path."


def _infinite_near_zero(survival: str) -> str:
    rate = "ageing rate" if survival == "AFT" else "failure rate"
    return (
        f"(near age 0 the {rate} would be infinite for every item whose "
        "slope has the sign of its effect)"
    )


def _check_power(fitter: Any, mu: npt.NDArray, found_by: str) -> None:
    """Refuse the slope link of a power path ``a t^b`` whose average
    item's power (from ``mu``, the path parameters' means on the path
    model's scale) is below 1: its slope ``a b t^(b - 1)`` is then
    unbounded at age 0, where the cumulative hazard starts."""
    path = fitter.path_model
    base = getattr(path, "base", path)
    if "slope" not in fitter.link or getattr(base, "name", None) != "Power":
        return
    mu = np.asarray(mu, dtype=float)
    natural = path.to_natural(mu) if path is not base else mu
    power = float(natural[list(base.parameter_names).index("b")])
    if power < 1.0:
        raise ValueError(
            "The power path a t^b has the slope a b t^(b - 1), unbounded at "
            f"age 0 for a power b below 1, and {found_by} the average "
            f"item's power at b = {power:.3g}, so the hazard cannot follow "
            f"its slope {_infinite_near_zero(fitter.survival)}. "
            + _instead(path, fitter.survival, ("slope",))
        )


@refuses_fit_bayes(
    "A joint model",
    (
        "its likelihood integrates every unit's random effects (by "
        "quadrature or Laplace's approximation), and a normal approximation "
        "of the posterior of the variance components on top of that is not "
        "one the Bayesian engines check"
    ),
    "Use fit and its bounds. A Bayesian fit of the lifetime alone, "
    "with covariates fixed for each unit, is WeibullPH.fit_bayes "
    "(or WeibullAFT.fit_bayes).",
)
class JointPHFitter(FitterRepr):
    """
    The joint model of a marker -- a measurement read repeatedly on each
    item, such as a vibration level, a wear or oil-debris reading, or a
    biomarker -- and the item's lifetime, the marker following a
    degradation path model and the survival part proportional hazards:
    built by :func:`JointPH`, ready-made as ``WeibullJointPH`` (a
    straight line). :meth:`fit` returns a
    :class:`~surpyval.univariate.joint.joint_model.JointModel`.
    """

    #: The ``repr`` (#614)
    fitter_kind = "joint model fitter"
    #: The survival part: the marker multiplies the hazard (``"PH"``), or
    #: speeds up the item's ageing (``"AFT"``, :class:`JointAFTFitter
    #: <surpyval.univariate.joint.joint_aft.JointAFTFitter>`).
    survival = "PH"
    #: A start for the path part (``mu``, ``Delta``, ``L``, ``sigma``)
    #: from another link's fit of the same data (``compare_links``).
    _path_start: dict | None = None
    #: The markers' names, for a model of several markers (``path_model``
    #: a dict of their path models); ``None`` for one marker.
    markers: list | None = None
    path_model: Any
    link: Any

    @property
    def takes_several_markers(self) -> bool:
        """Whether the fitter fits several markers (a SurpyvalData's
        named measurements are its markers)."""
        return self.markers is not None

    def __init__(
        self,
        distribution: Any,
        path_model: Any,
        varying: Any = None,
        link: Any = "value",
        lag: float = 0.0,
        weight: Any = None,
        random_effects: Any = None,
    ) -> None:
        from surpyval import Weibull
        from surpyval.degradation.path_models import LinearPath, PathModel

        if distribution is not Weibull:
            name = getattr(distribution, "name", type(distribution).__name__)
            raise ValueError(
                "The joint models have a Weibull baseline for now: "
                f"Joint{self.survival}(Weibull, path_model), or "
                f"WeibullJoint{self.survival}; got {name}."
            )
        if isinstance(path_model, Mapping):
            self._set_markers(
                distribution,
                path_model,
                varying,
                link,
                lag,
                weight,
                random_effects,
            )
            return
        if not isinstance(path_model, PathModel):
            raise ValueError(
                "path_model is a degradation path model, such as "
                "surpyval.degradation.LinearPath or QuadraticPath, or a "
                f"PathModel of your own; got {path_model!r}."
            )
        names = list(path_model.parameter_names)
        if varying is None and hasattr(path_model, "default_varying"):
            # a path that says which of its parameters differ between
            # items (a spline: its level and rate, the bends common)
            varying = tuple(path_model.default_varying)
        if varying is None:
            varying = tuple(names)
        if isinstance(varying, str):
            varying = (varying,)
        varying = tuple(varying)
        unknown = [v for v in varying if v not in names]
        if unknown or not varying or len(set(varying)) < len(varying):
            raise ValueError(
                "varying names the path parameters that vary between "
                f"items, at least one, each once, of {names}; got "
                f"{list(varying)}."
            )
        try:
            links = [link] if isinstance(link, str) else list(link)
        except TypeError:
            links = []
        if (
            not links
            or any(name not in LINKS for name in links)
            or len(set(links)) < len(links)
        ):
            raise ValueError(
                "link names what of the marker's path the hazard follows: "
                "'value' (its current value), 'slope' (its rate of change) "
                "or 'cumulative' (the area under it from age 0), or a "
                f"list of them, each once; got {link!r}."
            )
        self.link = tuple(name for name in LINKS if name in links)
        reasons = cannot_follow(path_model, self.link)
        if reasons:
            refused = [
                link
                for link in self.link
                if cannot_follow(path_model, (link,))
            ]
            said = "; ".join(reasons)
            if "slope" in refused:
                said += " " + _infinite_near_zero(self.survival)
            raise ValueError(
                said + ". " + _instead(path_model, self.survival, refused)
            )
        every = parameter_names(
            names, [n for n in names if n in varying], [], links=self.link
        )
        twice = sorted({n for n in every if every.count(n) > 1})
        if twice:
            raise ValueError(
                f"The {path_model.name} path's parameter names {twice} are "
                "also names of the joint model's other parameters; rename "
                "them in the path model."
            )
        self.lag = check_lag(lag)
        _check_lag_at_zero(path_model, self.link, self.lag)
        self.weight = check_weight(weight)
        if self.weight is not None and "cumulative" not in self.link:
            raise ValueError(
                "'weight' weights the accumulated exposure, the area "
                "under the marker's path that the 'cumulative' link "
                f"follows, and the link here is {list(self.link)!r}, "
                "which has no area to weight. Add the link "
                "(link='cumulative', or link=['value', 'cumulative']), or "
                "leave weight out."
            )
        self.dist = distribution
        self.path_model = path_model
        # in the path's order
        self.varying = tuple(n for n in names if n in varying)
        if random_effects is None:
            # the path's own default (a spline: its level and rate
            # correlated, each varying bend on its own), else every pair
            chooser = getattr(path_model, "default_random_effects", None)
            random_effects = (
                chooser(self.varying) if chooser is not None else "full"
            )
        self.random_effects = check_random_effects(
            random_effects, self.varying
        )
        plain = "".join(ch for ch in path_model.name if ch.isalnum())
        self.name = (
            f"{distribution.name}Joint{self.survival}"
            if path_model is LinearPath
            else f"{distribution.name}{plain}Joint{self.survival}"
        )

    def _set_markers(
        self,
        distribution: Any,
        path_models: Mapping,
        varying: Any,
        link: Any,
        lag: float,
        weight: Any,
        random_effects: Any,
    ) -> None:
        """The fitter of several markers (``path_model`` a dict
        ``{marker: path model}``)."""
        from ._multi import (
            MarkerSet,
            check_marker_dimension,
            check_markers,
            lag_of,
            marker_lags,
            marker_links,
            marker_random_effects,
            marker_varying,
            marker_weights,
        )

        names, models = check_markers(path_models)
        self.markers = names
        self.path_model = MarkerSet(names, models)
        self.varying = marker_varying(names, models, varying)
        check_marker_dimension(self.varying)
        self.link = marker_links(names, link)
        self.lag = marker_lags(names, lag)
        self.weight = marker_weights(names, weight, self.link)
        for name, model in zip(names, models):
            own = tuple(k for m, k in self.link if m == name)
            reasons = cannot_follow(model, own)
            if reasons:
                refused = [k for k in own if cannot_follow(model, (k,))]
                said = "; ".join(reasons)
                if "slope" in refused:
                    said += " " + _infinite_near_zero(self.survival)
                raise ValueError(
                    f"Marker {name!r}: "
                    + said
                    + ". "
                    + _instead(model, self.survival, refused)
                )
            _check_lag_at_zero(model, own, lag_of(self.lag, name))
        self.dist = distribution
        if random_effects is None:
            random_effects = "full"
        self.random_effects = check_random_effects(
            marker_random_effects(random_effects, self.varying), self.varying
        )
        self.name = f"{distribution.name}Joint{self.survival}"

    def _repr_details(self) -> list[str]:
        if self.markers is not None:
            out = [f"{self.dist.name} baseline"]
            for name, model in zip(self.markers, self.path_model.models):
                out.append(
                    "{}: {} path, {}".format(
                        name, model.name, path_formula(model)
                    )
                )
            out.append("varying: " + ", ".join(self.varying))
            if self.random_effects != "full":
                out.append(
                    "random effects: " + structure_words(self.random_effects)
                )
            out.append("link: " + ", ".join(f"{m} {k}" for m, k in self.link))
            out += _marker_lag_lines(self.lag, self.weight)
            return out
        names = list(self.path_model.parameter_names)
        out = [
            f"{self.dist.name} baseline",
            "{} path, {}".format(
                self.path_model.name, path_formula(self.path_model)
            ),
        ]
        if len(self.varying) < len(names):
            out.append("varying: " + ", ".join(self.varying))
        if self.random_effects != "full":
            out.append(
                "random effects: " + structure_words(self.random_effects)
            )
        if self.link != ("value",):
            out.append("link: " + ", ".join(self.link))
        if self.lag > 0:
            out.append(f"lag: {self.lag:g}")
        if self.weight is not None:
            out.append("weight: {} {:g}".format(*self.weight))
        return out

    @dataframe_covariates
    @takes_unit
    @takes_joint_readings
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        Z: npt.ArrayLike | None = None,
        markers: Any = None,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        marker_reference: float | None = None,
        path_covariates: Any = None,
        hazard_covariates: Any = None,
        i: npt.ArrayLike | None = None,
        m: Any = None,
        marker_unit: str | None = None,
        how: str = "MLE",
        integration: str | None = None,
        e: npt.ArrayLike | None = None,
        shared: Any = None,
    ) -> JointModel:
        """
        Fit the joint model of the marker and the lifetime by maximum
        likelihood (or, with ``how="two-stage"``, by the quick and
        approximate two-stage estimate).

        Each item's marker follows the fitter's path model with
        parameters of its own -- those that vary between items
        multivariate normal about means that its covariates shift, the
        rest common -- read with normal noise; its hazard is Weibull
        proportional hazards in the path's current, noise-free value (or
        its slope or the area under it: the fitter's ``link``) and its
        covariates. A :func:`~surpyval.univariate.joint.joint_aft.JointAFT`
        fitter's (``WeibullJointAFT``) has the accelerated survival part
        in their place: the path and the covariates speed up the item's
        ageing, and its survival is the Weibull's at the age it has used
        up. The varying parameters are integrated out of each
        item's likelihood by adaptive Gauss-Hermite quadrature (7 points
        a dimension, the nodes placed again at the new parameters until
        the log-likelihood stops moving; ``integration`` says on which
        nodes), and the likelihood is maximised
        with autograd's gradient; the covariance is the inverse of its
        Hessian. The fit starts from the path fitted to each item alone,
        the spread of those fits, and a survival fit with each item's
        predicted path.

        That start is also a fit of its own, ``how="two-stage"``: first
        each item's path from its readings alone, pulled towards the
        fleet's average where it has few readings, then a Weibull
        proportional hazards (or accelerated) fit of the lifetimes with
        each item's predicted path taken as a known covariate. It takes a
        fraction of a second, and it is biased: it forgets that each path
        is an estimate and that the readings stop when an item fails (in
        a simulation study, the marker's effect was 8% low with readings
        every six months, where the joint fit's was within 2.4%), and its
        standard errors (of the survival part only) are too small. It is
        for a first look and for comparison with the joint fit; the model
        says it is approximate (``how``), and has no likelihood to
        compare (``aic()``, ``bic()`` and ``neg_ll()`` are refused).

        The data are usually a :class:`~surpyval.SurpyvalData` of
        :class:`~surpyval.ItemLifetime` records with ``markers``:
        ``WeibullJointPH.fit(SurpyvalData.from_items(items))``. Items may
        be failed (``observed``), still running (``right_censored``),
        found failed at an inspection (``left_censored``: failed by that
        age) or between two (``interval_censored``), and may have come
        under observation late (``left_truncation``) or be in the data
        only because they failed by an age (``right_truncation``): the
        likelihood is then that of an item that reached its entry age and
        failed by its right truncation, over the population's paths. A
        covariate the data cannot determine (a constant, or a combination
        of others) is aliased: its coefficients are ``nan``, with one
        warning.

        Every covariate shifts every path parameter's mean and enters the
        hazard, unless ``path_covariates`` or ``hazard_covariates`` say
        otherwise: a condition may change how fast the marker rises
        without changing the risk at a given reading (path only), or the
        risk at a given reading without changing the marker (hazard
        only).

        Parameters
        ----------
        x : SurpyvalData or array_like
            The data, or each item's age at failure or censoring.
        c, n, t, tl, tr : array_like, optional
            As for every fit, with arrays: the censoring flag (0 failed, 1
            still running, -1 failed by ``x``, 2 failed in ``x``'s
            ``[lower, upper]`` row), the counts, and the truncation.
        Z : array_like, optional
            Each item's covariates, a row each (a DataFrame's columns name
            them). By default they shift every path parameter's mean and
            enter the hazard.
        markers : list of dict or Measurements
            With arrays: each item's readings, ``{age: value}`` (``{}``
            for none), in the rows' order; or a
            :class:`~surpyval.Measurements` of one measurement, matched
            to the rows by unit (``i``), never by position: an item with
            no readings has none, as ``{}``, and readings of a unit with
            no row are warned of and not used. Beside a SurpyvalData
            without readings, a Measurements is attached to it by its
            units (as ``data.m``). A reading known only to lie in a range
            is the range, ``(low, high)``, in place of the value:
            ``{240: (-np.inf, 2.8)}`` is one below a limit of 2.8 at age
            240. The likelihood then has the chance of a reading there. An
            item with one takes more points of the grid, so the fit takes
            longer (with a third of 100 items so, about 1.2 seconds for 0.4
            with two varying path parameters, and 80 to 140 for 30 with
            three, the most that may vary).
        marker_reference : float, optional
            The marker value at which ``alpha`` is reported (the
            baseline's item has its marker there). Default the mean
            reading. It changes ``alpha`` only. Refused where the hazard
            does not follow the marker's value (the fitter's ``link``).
        path_covariates : list of str or dict, optional
            The covariates that shift the path parameters' means
            (``a_<cov>``, ``b_<cov>``, ...): a list (each path parameter),
            or ``{path parameter: [covariate, ...]}`` (one left out is not
            shifted). Default every covariate; ``[]`` for none.
        hazard_covariates : list of str, optional
            The covariates in the hazard (``<cov>``). Default every
            covariate; ``[]`` for none. Each covariate must be in one part
            or both. Unnamed covariates are ``coef_0``, ``coef_1``, ...
        i : array_like, optional
            With arrays and ``markers`` a Measurements: each row's unit,
            one row per unit.
        m : Measurements, optional
            The other name of ``markers``, as ``SurpyvalData(..., m=...)``
            calls the readings; the same in every way. Giving both is a
            TypeError.
        marker_unit : str, optional
            The unit the marker is read in (``"mm/s"``, ``"ppm"``), a
            label kept as typed, as ``unit=`` is for the ages. Readings
            given as a ``Measurements`` with a unit (``units=``) give it
            themselves; a different one here is refused. The model keeps
            it as ``marker_unit`` and, with ``unit``, names what each
            link's effect is per (``effect_units``: a
            ``cumulative_effect`` is per ``(mm/s)·years``, say). A label
            only: nothing is converted.
        how : str, optional
            ``"MLE"`` (the default), the joint likelihood's maximum; or
            ``"two-stage"``, the approximate two-stage estimate (the
            paths from the readings alone, then the survival part with
            each item's predicted path as a known covariate): fast, but
            its estimates are biased, its survival part's standard errors
            are understated and its marker part has none.
        integration : {"grid", "pruned", "laplace"}, optional
            How each item's likelihood is integrated over its varying
            path parameters: ``"grid"``, on the full grid of 7 points in
            each (49 nodes for two, 343 for three, 2,401 for four,
            16,807 for five); ``"pruned"``, on that grid without its
            lowest-weight nodes, those that hold less than 1e-9 of its
            weight between them (2,321 nodes for four, 15,415 for five;
            none are left out for up to three); or ``"laplace"``, by
            Laplace's approximation, which has no grid: the integrand's
            height at each item's most likely parameters and its
            curvature there (``q^2 + q + 1`` evaluations for ``q``
            varying parameters: 21 for four, 43 for six). Default the
            full grid, the more accurate, up to five varying parameters,
            and Laplace's approximation beyond, where a grid is too
            large (it is refused there). Laplace's approximation is
            exact where the integrand is normal and close where each
            item has many readings; the fit warns where many items have
            few, and it does not take truncated items. The model keeps
            the choice as ``integration``; its predictions are on the
            same kind of grid, a Laplace fit's on the full grid up to
            five varying parameters and by Laplace's approximation
            beyond.
        e : array_like, optional
            The failure mode (event type, or cause) of each failure, any
            labels; ``None`` for an item still running. A SurpyvalData's
            event types (``ItemLifetime(..., event_type=...)``) are
            these. With two or more modes the model is of competing
            failure modes: each has a Weibull baseline, hazard
            coefficients and marker effects of its own
            (``"<mode>: alpha"``, ``"<mode>: beta"``, ``"<mode>:
            marker_effect"``, ...), so a reading may predict one way of
            failing and not another, and an item that fails by one mode
            is no longer at risk of the others; the marker part is one
            for all. The model's ``sf`` is the survival of every mode
            together. A failure of unknown mode has ``None``, exact or found
            at an inspection. With one mode, or none given, the model
            is that of one kind of failure. With several markers each
            mode has an effect of each marker's link of its own
            (``"<mode>: vibration.marker_effect"``, ...), so one marker
            may warn of a mode and another marker of another.
            In a ``JointAFT`` fitter each mode has an effective age of its own:
            its coefficients and effects set how fast the item uses up its life
            towards that mode. ``how="two-stage"`` fits each mode's survival
            part by itself, the other modes' failures as items still running;
            it takes failures at known ages by known modes and items still
            running, late entry (``tl``) included, and refuses the rest
            (intervals, unknown modes, right truncation and ``shared=``), which
            tie the modes together.
        shared : list of str, optional
            With failure modes: the survival parameters the modes have
            in common, one parameter each under its plain name:
            ``"beta"`` (the baselines' shape), a hazard covariate, or a
            link's effect (``"marker_effect"``, ``"slope_effect"``,
            ``"cumulative_effect"``; with several markers a marker's
            link's, ``"vibration.marker_effect"``, one marker's at a
            time). Default none: every mode has its own. The fit with
            an effect shared is nested in the fit without, so the
            likelihood-ratio test of the two
            (``model.likelihood_ratio_test(shared_model)``) asks whether
            the reading speaks to the modes differently.

        Returns
        -------
        JointModel
            The fitted model.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
        >>> rng = np.random.default_rng(3)
        >>> items = []
        >>> for k in range(60):
        ...     start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        ...     life = 100 * rng.weibull(2.0) * np.exp(-0.9 * (start - 2))
        ...     end = min(life, 120.0)
        ...     ages = np.arange(0.0, end, 10.0)
        ...     y = start + rate * ages + rng.normal(0, 0.2, ages.size)
        ...     outcome = "observed" if life < 120 else "right_censored"
        ...     items.append(
        ...         ItemLifetime(k, **{outcome: end},
        ...                      markers=dict(zip(ages, y)))
        ...     )
        >>> model = WeibullJointPH.fit(SurpyvalData.from_items(items))
        >>> model.maximum
        'not proven'
        >>> model.integration
        'grid'
        >>> quick = WeibullJointPH.fit(
        ...     SurpyvalData.from_items(items), how="two-stage"
        ... )
        >>> quick.how, quick.maximum
        ('two-stage', 'not applicable')

        Two failure modes, the marker a warning of the first only (a
        wear-out mode the reading follows, and a random one it does
        not):

        >>> rng = np.random.default_rng(11)
        >>> items = []
        >>> for k in range(120):
        ...     start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        ...     worn = 110 * rng.weibull(2.5) * np.exp(-0.4 * (start - 2))
        ...     other = 250 * rng.weibull(1.0)
        ...     end = min(worn, other, 120.0)
        ...     ages = np.arange(0.0, end, 10.0)
        ...     y = start + rate * ages + rng.normal(0, 0.2, ages.size)
        ...     if end < 120:
        ...         outcome = {"observed": end}
        ...         mode = "bearing" if worn < other else "seal"
        ...     else:
        ...         outcome, mode = {"right_censored": end}, None
        ...     items.append(
        ...         ItemLifetime(k, **outcome, event_type=mode,
        ...                      markers=dict(zip(ages, y)))
        ...     )
        >>> modes = WeibullJointPH.fit(SurpyvalData.from_items(items))
        >>> modes.causes
        ['bearing', 'seal']
        >>> modes.parameter_names[-3:]
        ['seal: alpha', 'seal: beta', 'seal: marker_effect']
        """
        check_option(
            "how",
            how,
            HOWS,
            "'MLE' fits the joint likelihood; 'two-stage' is the quick, "
            "approximate estimate.",
        )
        integration = check_integration(integration, len(self.varying))
        if self.markers is not None:
            return self._fit_markers(
                x,
                c,
                n,
                t,
                Z,
                markers,
                tl,
                tr,
                marker_reference,
                path_covariates,
                hazard_covariates,
                i,
                marker_unit,
                how,
                integration,
                e,
                shared,
            )
        reference = None
        if marker_reference is not None:
            try:
                reference = float(marker_reference)
            except (TypeError, ValueError):
                reference = np.nan
            if np.ndim(marker_reference) or not np.isfinite(reference):
                raise ValueError(
                    "'marker_reference' is the marker value at which alpha "
                    "is reported, one finite number; got "
                    f"{marker_reference!r}."
                )
        if reference is not None and "value" not in self.link:
            raise ValueError(
                "'marker_reference' is the marker value at which alpha is "
                "reported, for a hazard that follows the marker's value; "
                f"this one follows its {' and '.join(self.link)} (alpha "
                "is at a slope and an area of 0): leave it out."
            )
        marker_unit = normalise_unit(marker_unit)
        markers = markers_by_row(markers, i, x)
        records, counts, names = _records(x, c, n, t, tl, tr, Z, markers)
        parts = covariate_parts(
            list(self.path_model.parameter_names),
            names,
            path_covariates,
            hazard_covariates,
        )
        causes = _causes(e, records, counts)
        model = _fit(
            self,
            records,
            counts,
            names,
            reference,
            parts,
            integration,
            how,
            causes,
            _check_shared(shared, causes, parts[1], self.link),
        )
        model.marker_unit = marker_unit
        return model

    def _fit_markers(
        self,
        x: Any,
        c: Any,
        n: Any,
        t: Any,
        Z: Any,
        markers: Any,
        tl: Any,
        tr: Any,
        marker_reference: Any,
        path_covariates: Any,
        hazard_covariates: Any,
        i: Any,
        marker_unit: Any,
        how: str,
        integration: str,
        e: Any,
        shared: Any,
    ) -> JointModel:
        """:meth:`fit` of several markers."""
        from ._multi import checked_readings, rows_by_marker

        names = list(self.markers or [])
        valued = [m for m, k in self.link if k == "value"]
        references = {}
        if marker_reference is not None:
            if not isinstance(marker_reference, Mapping):
                raise ValueError(
                    "With several markers 'marker_reference' is a dict "
                    "{marker: value}, the value of each marker whose value "
                    f"the hazard follows ({valued!r}) at which alpha is "
                    f"reported; got {marker_reference!r}."
                )
            for name, value in marker_reference.items():
                if name not in valued:
                    raise ValueError(
                        f"'marker_reference' names {name!r}; it takes the "
                        "markers whose value the hazard follows, "
                        f"{valued!r}."
                    )
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    number = np.nan
                if np.ndim(value) or not np.isfinite(number):
                    raise ValueError(
                        f"'marker_reference'[{name!r}] is one finite "
                        f"number; got {value!r}."
                    )
                references[name] = number
        units = marker_units(marker_unit, names, markers, x)
        rows = rows_by_marker(markers_by_row(markers, i, x, names), names)
        records, counts, covariates = _records(
            x, c, n, t, tl, tr, Z, [{}] * len(rows)
        )
        readings = [
            checked_readings(r, rows[int(r.id)], names) for r in records
        ]
        parts = covariate_parts(
            list(self.path_model.parameter_names),
            covariates,
            path_covariates,
            hazard_covariates,
        )
        causes = _causes(e, records, counts)
        model = _fit(
            self,
            records,
            counts,
            covariates,
            references,
            parts,
            integration,
            how,
            causes,
            _check_shared(shared, causes, parts[1], self.link),
            readings=readings,
        )
        model.marker_unit = units
        return model

    def compare_links(
        self,
        *args: Any,
        links: Any = None,
        metric: str = "aic",
        marker: str | None = None,
        **kwargs: Any,
    ) -> LinkComparison:
        """
        Fit the joint model with each of several links to the same data
        and compare them: does the risk follow the marker's level, how
        fast it is changing, the exposure accumulated so far, or more
        than one?

        Each candidate has this fitter's baseline, path model and varying
        path parameters (its own ``link`` is not used) and is fitted as
        :meth:`fit` fits, to the data given here, so the log-likelihoods
        and criteria compare directly. The result ranks the links by
        ``metric`` (lower is better), with each one's difference from the
        best and its weight (``table``), and tests each nested pair, such
        as ``"value"`` against ``"value + slope"``, by the likelihood
        ratio (``likelihood_ratio_tests()``): see
        :class:`~surpyval.univariate.joint.compare.LinkComparison`. Links
        less than 2 apart are no real preference, and the simpler of them
        is the best (fewer parameters, then the level before the slope
        before the area). The table says each row in words
        (``reads_as``) and ``verdict`` the whole comparison, such as
        "Risk follows how fast the marker is changing. Adding the level
        does not improve the fit. ..."; ``to_dict()`` gives both as
        strict JSON. Which link a marker's risk follows is a question for
        each dataset, and this is the way to ask it.

        The value link is fitted first and the others start from its
        estimates of the path, which saves about a third of the time; a
        fit from that start that does not reach a verified maximum is made
        again from its own start, so each candidate is the maximum its
        own :meth:`fit` finds.

        A fit that is not a verified maximum is shown but neither ranked
        nor tested, with one warning naming it; a link that cannot be
        fitted is listed in ``failed`` with the reason, with one warning.
        A warning about the data that every fit gives is given once.

        Parameters
        ----------
        *args, **kwargs
            The data and the options, as :meth:`fit` takes them: a
            ``SurpyvalData`` of items with markers, or arrays with
            ``markers=``; ``Z``, ``path_covariates``,
            ``hazard_covariates``, ``unit``, ... A ``marker_reference`` is
            given to the links that follow the value only (it moves their
            ``alpha`` and nothing else).
        links : list, optional
            The links to compare, two or more, each a link (``"value"``,
            ``"slope"`` or ``"cumulative"``) or a list of them, each set
            once. Default the five: ``"value"``, ``"slope"``,
            ``"cumulative"``, ``["value", "slope"]`` and ``["value",
            "cumulative"]``, less those the path cannot take, with a
            warning: a logarithmic path, whose slope is unbounded at age 0,
            leaves out the two with the slope. A Lloyd-Lipow path, which
            also has no finite area from age 0, can take only the value,
            and is refused.
        metric : str, optional
            The criterion the links are ranked by: ``"aic"`` (default),
            ``"aic_c"`` or ``"bic"``.
        marker : str, optional
            With several markers, the one whose links are compared
            (needed): each candidate gives that marker the link compared
            and every other marker the links of this fitter, so the
            comparison asks what the hazard follows of that marker with
            the others' parts as they are. ``models`` and the table are
            by that marker's link, and ``verdict`` names it. A weight
            on the marker's exposure goes to the candidates that follow
            its area.

        Returns
        -------
        LinkComparison
            The fitted candidates (``models``, by the link's name, such as
            ``"value + slope"``), the ranking (``table``), the best fit
            (``best``, ``best_link``), ``likelihood_ratio_tests()``, the
            ``verdict`` in words and ``to_dict()``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
        >>> rng = np.random.default_rng(3)
        >>> items = []
        >>> for k in range(60):
        ...     start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        ...     life = 100 * rng.weibull(2.0) * np.exp(-0.9 * (start - 2))
        ...     end = min(life, 120.0)
        ...     ages = np.arange(0.0, end, 10.0)
        ...     y = start + rate * ages + rng.normal(0, 0.2, ages.size)
        ...     outcome = "observed" if life < 120 else "right_censored"
        ...     items.append(
        ...         ItemLifetime(k, **{outcome: end},
        ...                      markers=dict(zip(ages, y)))
        ...     )
        >>> data = SurpyvalData.from_items(items)
        >>> comparison = WeibullJointPH.compare_links(
        ...     data, links=["value", "slope", ["value", "slope"]]
        ... )
        >>> sorted(comparison.models)
        ['slope', 'value', 'value + slope']
        >>> list(comparison.table.columns[:4])
        ['k', 'log_likelihood', 'aic', 'aic_c']
        >>> comparison.best_label
        'value'
        >>> comparison.table.loc["slope", "reads_as"]
        'clearly worse'
        >>> comparison.verdict.split(". ")[1]
        'Adding the rate of change does not clearly improve the fit'
        >>> comparison.likelihood_ratio_tests()[["simpler", "richer", "df"]]
          simpler         richer  df
        0   value  value + slope   1
        1   slope  value + slope   1
        """
        if kwargs.get("how", "MLE") != "MLE":
            raise ValueError(
                "compare_links ranks the links by an information criterion "
                "and tests them by the likelihood ratio, which a two-stage "
                "fit has not (its two stages have no likelihood of the "
                "whole model): leave out how=, or compare two-stage fits "
                "by the accuracy of their predictions "
                "(surpyval.metrics.score_predictions)."
            )
        if self.markers is not None and marker not in self.markers:
            raise ValueError(
                "compare_links compares the links of one marker; this fitter "
                f"has several, {list(self.markers)!r}: name the one with "
                f"marker= (marker={self.markers[0]!r}); every other keeps "
                f"its links. Got marker={marker!r}."
            )
        if self.markers is None and marker is not None:
            raise ValueError(
                "'marker' names which of several markers' links to compare; "
                "this fitter has one marker: leave marker out."
            )
        return compare_links(
            self, args, kwargs, links=links, metric=metric, marker=marker
        )

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        markers_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        marker_reference: float | None = None,
        path_covariates: Any = None,
        hazard_covariates: Any = None,
        i_col: str | None = None,
        m: Any = None,
        marker_unit: str | None = None,
        how: str = "MLE",
        integration: str | None = None,
        e_col: str | None = None,
        shared: Any = None,
    ) -> JointModel:
        """
        Fit the joint model to a DataFrame of items, one row each: the
        age it failed or was censored (``x_col``), its readings
        (``markers_col``, a column holding each item's ``{age: value}``),
        and optionally its censoring flag, count, truncation and
        covariates (``c_col``, ``n_col``, ``tl_col``, ``tr_col``,
        ``Z_cols``, which name the model's covariates). An item found
        failed between two ages has them in ``xl_col`` and ``xr_col`` (in
        place of ``x_col``; ``c_col`` 2 for those rows). As :meth:`fit`
        otherwise, ``path_covariates`` and ``hazard_covariates`` naming
        which of ``Z_cols`` enter which part.

        The readings may instead be kept in a long frame of their own, one
        row per reading: build a :class:`~surpyval.Measurements` from it
        (``Measurements.from_dataframe(readings, i_col=..., x_col=...,
        m_col=...)``) and give it as ``m``, with ``i_col`` naming the
        column of each item's unit in ``df``; the readings are matched to
        the items by unit. ``m`` and ``markers_col`` are two ways of
        giving the readings: give one. ``marker_unit`` is the unit the
        readings are in, as for :meth:`fit` (from ``m``'s own unit where
        it has one), and ``how`` the way to fit, as for :meth:`fit`
        (``"two-stage"`` for the quick, approximate estimate).
        ``integration`` is how each item's integral is done, ``"grid"``,
        ``"pruned"`` or ``"laplace"``, as for :meth:`fit`. ``e_col`` names
        the column of each failure's mode (missing for an item still
        running), for a model of competing failure modes, and ``shared``
        the survival parameters the modes have in common, as for
        :meth:`fit`.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import WeibullJointPH
        >>> rng = np.random.default_rng(3)
        >>> rows = []
        >>> for k in range(60):
        ...     start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        ...     life = 100 * rng.weibull(2.0) * np.exp(-0.9 * (start - 2))
        ...     end = min(life, 120.0)
        ...     ages = np.arange(0.0, end, 10.0)
        ...     y = start + rate * ages + rng.normal(0, 0.2, ages.size)
        ...     rows.append({"age": end, "running": int(life >= 120),
        ...                  "site": k % 2, "readings": dict(zip(ages, y))})
        >>> df = pd.DataFrame(rows)
        >>> model = WeibullJointPH.fit_from_df(
        ...     df, x_col="age", markers_col="readings", c_col="running",
        ...     Z_cols=["site"],
        ... )
        >>> model.parameter_names[:4]
        ['a', 'a_site', 'b', 'b_site']
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        from surpyval.univariate.regression._aliasing import (
            covariate_columns,
        )
        from surpyval.utils.dataframe import check_columns

        check_columns(
            df,
            x_col=x_col,
            i_col=i_col,
            markers_col=markers_col,
            c_col=c_col,
            n_col=n_col,
            tl_col=tl_col,
            tr_col=tr_col,
            xl_col=xl_col,
            xr_col=xr_col,
            Z_cols=Z_cols,
            e_col=e_col,
        )
        if m is not None and markers_col is not None:
            raise TypeError(
                "m and markers_col are two ways of giving the readings: "
                "give one."
            )
        if m is None and markers_col is None:
            raise ValueError(
                "markers_col names the column of each item's readings, "
                "{age: value} (or give them as m=, a Measurements matched "
                "to the items by i_col): the joint model needs them."
            )
        if x_col is not None and (xl_col is not None or xr_col is not None):
            raise ValueError(
                "Give x_col, or xl_col and xr_col (an interval each), not "
                "both."
            )
        if x_col is not None:
            x = df[x_col].to_numpy(dtype=float)
        elif xl_col is not None and xr_col is not None:
            x = df[[xl_col, xr_col]].to_numpy(dtype=float)
        else:
            raise ValueError(
                "x_col names the column of each item's age at failure or "
                "censoring (or xl_col and xr_col, an interval's ends)."
            )
        names = None
        Z = None
        if Z_cols is not None:
            names = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
            Z = df[names].to_numpy(dtype=float)
        with covariate_columns(names, Z):
            return self.fit(
                x,
                c=None if c_col is None else df[c_col].to_numpy(),
                n=None if n_col is None else df[n_col].to_numpy(),
                tl=None if tl_col is None else df[tl_col].to_numpy(float),
                tr=None if tr_col is None else df[tr_col].to_numpy(float),
                Z=Z,
                markers=None if m is not None else list(df[markers_col]),
                marker_reference=marker_reference,
                path_covariates=path_covariates,
                hazard_covariates=hazard_covariates,
                i=None if i_col is None else list(df[i_col]),
                m=m,
                marker_unit=marker_unit,
                how=how,
                integration=integration,
                e=None if e_col is None else _labels(df[e_col]),
                shared=shared,
            )


def JointPH(
    distribution: Any,
    path_model: Any = None,
    varying: Any = None,
    link: Any = "value",
    lag: float = 0.0,
    weight: Any = None,
    random_effects: Any = None,
) -> JointPHFitter:
    """
    A joint model fitter of a marker and a lifetime: the marker follows
    the degradation ``path_model`` (``surpyval.degradation.LinearPath``
    by default; ``QuadraticPath``, ``ExponentialPath``, ... or a
    ``PathModel`` of one's own), and the hazard is proportional hazards
    on the baseline ``distribution`` (the Weibull for now, #891) in the
    path's current value, or in what ``link`` names. ``WeibullJointPH``
    is ``JointPH(Weibull, LinearPath)``.

    Parameters
    ----------
    distribution : ParametricFitter
        ``surpyval.Weibull``.
    path_model : PathModel or dict, optional
        The marker's path. Default ``LinearPath``. A dict ``{name: path
        model}`` is a model of several markers read on each item, each
        with its own path, varying parameters, noise and effects, their
        varying parameters correlated across the markers; ``varying``,
        ``link`` and ``random_effects`` may then be given by marker (a
        dict, or names ``"<marker>.<parameter>"``), ``random_effects``
        may be ``"by_marker"`` (correlated within each marker only), and
        the fit takes each row's readings as ``{name: {age: value}}`` (a
        ``Measurements`` of named measurements). Up to eight varying
        parameters over the markers: see "Several markers on one item"
        in the joint models' guide.
    varying : sequence of str, optional
        The path parameters that vary between items (their random
        effects, multivariate normal); the others are common to all
        items. Default all of them; for a ``SplinePath``, its ``level``
        and ``rate``. Up to five, each item's integral is on a grid by
        default; beyond five it is Laplace's approximation
        (``integration`` of :meth:`JointPHFitter.fit`).
    link : str or sequence of str, optional
        What of the marker's path the hazard follows: ``"value"`` (the
        default: its current value, so risk follows the level),
        ``"slope"`` (its rate of change: risk follows how fast it is
        changing) or ``"cumulative"`` (the area under it from age 0:
        risk follows the accumulated exposure), or a list of them, each
        with an effect of its own (``marker_effect``, ``slope_effect``,
        ``cumulative_effect``).
    lag : float or dict, optional
        How long after the marker the hazard follows it, in the
        lifetimes' unit of time (default 0: at once). With ``lag=200``
        the hazard at age ``t`` follows the path at ``t - 200``, so a
        reading today says what the risk will be 200 hours on. Before
        the lag has passed the hazard follows the path held at its age-0
        value: the value at age 0, a slope of 0 and an area of 0 (every
        link at ``max(t - lag, 0)``, the slope 0 before the lag). The lag
        is fixed, not estimated: the likelihood is not smooth in it. To
        choose one, fit each lag you have in mind and compare them by
        ``aic()`` (the same data, the same number of parameters). With
        several markers one number applies to every marker, and a dict
        ``{marker: lag}`` gives each its own (a marker left out at once,
        0).
    weight : tuple or dict, optional
        How much of the accumulated exposure (the ``"cumulative"`` link,
        which it needs) still counts, by how long ago it was. The
        default, ``None``, counts all of it equally: an hour of exposure
        ten years ago like one last week. ``("exponential", scale)``
        makes exposure fade: what was accumulated ``u`` ago counts
        ``exp(-u / scale)`` of what is accumulated now (damage that
        heals or is repaired), so the hazard follows
        :math:`\\int_0^t e^{-(t - s)/\\mathrm{scale}} m(s) ds`.
        ``("window", width)`` counts only the last ``width`` of it, the
        area under the path over ``(max(t - width, 0), t)``. The scale
        or width is in the lifetimes' unit of time and, like the lag, is
        fixed, not estimated: fit each one you have in mind and compare
        them by ``aic()``. With a ``lag`` the weighted exposure acts
        ``lag`` later (the weighted area at ``max(t - lag, 0)``). With
        several markers one weight applies to every marker with the
        ``"cumulative"`` link, and a dict ``{marker: weight}`` gives
        each its own (a marker left out unweighted).
        ``cumulative_effect`` is still per unit of the marker times a
        unit of age.
    random_effects : str or sequence, optional
        Which of the varying path parameters are correlated between
        items. ``"full"`` (the default, but for a spline's bends, below):
        every pair, a correlation each
        (``corr_a_b``, ...; three for three varying parameters, ten for
        five); ``"diagonal"``: none, each varying independently of the
        others; or blocks of names, such as ``[("a", "b"), ("c",)]``:
        those in a block are correlated with each other and with none
        outside it, every varying parameter in exactly one block. A
        correlation left out is 0, not estimated, and has no entry in
        ``params``, ``summary()`` or the saved model, so ``aic()`` counts
        the parameters estimated. With many varying parameters and a
        fleet too small to tell their correlations apart, fewer can be
        what makes the fit identifiable; nested structures compare by
        ``aic()`` or the likelihood ratio of the same data. For a
        ``SplinePath`` whose bends vary (``varying=("level", "rate",
        "s1")``), the default is a block of ``level`` and ``rate`` and
        each bend on its own: a bend's spread is told from few items'
        readings past its knot, too few to estimate its correlations
        with the rest as well.

    Returns
    -------
    JointPHFitter
        A fitter with a ``fit(data)`` method.

    Examples
    --------
    >>> from surpyval import JointPH, Weibull
    >>> from surpyval.degradation import QuadraticPath
    >>> JointPH(Weibull)  # doctest: +NORMALIZE_WHITESPACE
    WeibullJointPH: joint model fitter (Weibull baseline, Linear path,
    a + b t)
    >>> JointPH(Weibull, QuadraticPath, varying=("a", "b"))
    ... # doctest: +ELLIPSIS
    WeibullQuadraticJointPH: joint model fitter (..., varying: a, b)
    >>> JointPH(Weibull, link=["value", "slope"])
    ... # doctest: +ELLIPSIS
    WeibullJointPH: joint model fitter (..., link: value, slope)
    >>> JointPH(Weibull, lag=200.0)  # doctest: +ELLIPSIS
    WeibullJointPH: joint model fitter (..., lag: 200)
    >>> JointPH(Weibull, QuadraticPath, random_effects=[("a", "b"), "c"])
    ... # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
    WeibullQuadraticJointPH: joint model fitter (..., random effects:
    correlated in blocks {a, b}, {c})
    >>> JointPH(Weibull, link="cumulative", weight=("exponential", 0.5))
    ... # doctest: +ELLIPSIS
    WeibullJointPH: joint model fitter (..., weight: exponential 0.5)

    Two markers, the hazard following the value of each:

    >>> from surpyval.degradation import LinearPath
    >>> two = JointPH(
    ...     Weibull, {"vibration": LinearPath, "temperature": LinearPath}
    ... )
    >>> two.varying
    ('vibration.a', 'vibration.b', 'temperature.a', 'temperature.b')
    >>> two.link
    (('vibration', 'value'), ('temperature', 'value'))
    """
    if path_model is None:
        from surpyval.degradation.path_models import LinearPath

        path_model = LinearPath
    return JointPHFitter(
        distribution,
        path_model,
        varying,
        link,
        lag,
        weight,
        random_effects=random_effects,
    )


# -- the data ----------------------------------------------------------------


def _record_words(message: str, outcome: str) -> str:
    """Which of the fit's arguments the words of an item record's
    refusal (``ItemLifetime``'s field names) are, for those it uses."""
    words = (
        (outcome, f"its {outcome} age is 'x' with its flag 'c'"),
        ("left_truncation", "its left_truncation is 'tl'"),
        ("right_truncation", "its right_truncation is 'tr'"),
        ("marker", "its marker readings are 'markers'"),
    )
    said = [text for word, text in words if word in message]
    if not said and "outcome" in message:
        said = [f"its {outcome} age is 'x' with its flag 'c'"]
    return "; ".join(said) if said else "the arguments are 'x' and 'c'"


def _records(
    x: Any,
    c: Any,
    n: Any,
    t: Any,
    tl: Any,
    tr: Any,
    Z: Any,
    markers: Any,
) -> tuple[list, npt.NDArray, list[str]]:
    """The items as ItemLifetime records (which check each item's
    readings against its observation), their counts, and the covariates'
    names; what the fit cannot take is refused."""
    from surpyval.utils.item_lifetime import ItemLifetime

    x = numeric_array(x, "x")
    if x.ndim not in (1, 2) or (x.ndim == 2 and x.shape[1] != 2):
        raise ValueError(
            "'x' is each item's age at failure or censoring, or a [lower, "
            "upper] row each (interval censored items); got shape "
            f"{x.shape}."
        )
    rows = len(x)
    if c is None:
        # [lower, upper] rows: an interval where they differ
        c = (
            np.where(x[:, 0] == x[:, 1], 0, 2)
            if x.ndim == 2
            else np.zeros(rows, dtype=int)
        )
    c = np.asarray(c)
    if c.shape != (rows,):
        raise ValueError(f"'c' must hold one flag per item ({rows}).")
    unknown = set(np.unique(c).tolist()) - {0, 1, -1, 2}
    if unknown:
        raise ValueError(
            "'c' must be 0 (failed), 1 (still running), -1 (failed by "
            f"x) or 2 (failed in x's interval); got {sorted(unknown)}."
        )
    if x.ndim == 1 and np.any(c == 2):
        raise ValueError(
            "An interval censored item (c = 2) needs its [lower, upper]: "
            "give x as one [lower, upper] row per item (the same age twice "
            "for the others)."
        )
    if markers is None:
        raise ValueError(
            "The joint model needs the items' marker readings: fit a "
            "SurpyvalData of ItemLifetime records with markers "
            "(SurpyvalData.from_items([...])), or give markers=[{age: "
            "value, ...}, ...], one per item."
        )
    markers = list(markers)
    if len(markers) != rows:
        raise ValueError(
            f"'markers' must hold one {{age: value}} per item ({rows}); "
            f"got {len(markers)}."
        )
    n = np.ones(rows) if n is None else np.asarray(n, dtype=float)
    if n.shape != (rows,) or not (np.isfinite(n).all() and (n > 0).all()):
        raise ValueError(f"'n' must hold one count above 0 per item ({rows}).")
    if np.any(n != np.floor(n)):
        # (Conventions: a count, not a weight; 1.5 items were fitted)
        raise ValueError(
            "'n' must hold whole numbers: a count is the number of "
            "identical items, not a weight."
        )
    if t is not None:
        t = np.asarray(t, dtype=float)
        if t.shape != (rows, 2):
            raise ValueError(
                f"'t' must be the [left, right] truncation of each item, "
                f"shape ({rows}, 2)."
            )
        tl, tr = t[:, 0], t[:, 1]
    tl = (
        np.full(rows, -np.inf)
        if tl is None
        else np.broadcast_to(np.asarray(tl, dtype=float), (rows,))
    )
    tr = (
        np.full(rows, np.inf)
        if tr is None
        else np.broadcast_to(np.asarray(tr, dtype=float), (rows,))
    )
    names = fit_columns()
    if Z is not None:
        Z = np.asarray(Z, dtype=float)
        Z = Z[:, None] if Z.ndim == 1 else Z
        if Z.ndim != 2 or len(Z) != rows:
            raise ValueError(
                f"'Z' must hold one row of covariates per item ({rows})."
            )
        # an item with a missing covariate is left out, with one warning
        missing = ~finite_covariate_mask(Z)
        if names is None:
            names = [f"coef_{j}" for j in range(Z.shape[1])]
    else:
        missing = np.zeros(rows, dtype=bool)
        names = []
    names = [str(name) for name in names]
    outcome = {
        0: "observed",
        1: "right_censored",
        -1: "left_censored",
        2: "interval_censored",
    }
    records, counts = [], []
    for k in range(rows):
        if missing[k]:
            continue
        flag = int(c[k])
        if flag == 2:
            value: Any = [float(x[k, 0]), float(x[k, 1])]
        elif x.ndim == 1:
            value = float(x[k])
        else:
            value = float(x[k, 1] if flag == -1 else x[k, 0])
        try:
            record = ItemLifetime(
                k,
                **{outcome[flag]: value},
                left_truncation=(float(tl[k]) if np.isfinite(tl[k]) else None),
                right_truncation=(
                    float(tr[k]) if np.isfinite(tr[k]) else None
                ),
                covariates=None if Z is None else Z[k],
                markers=markers[k] or None,
            )
        except ValueError as error:
            # The record's refusal is in its own words: say which of the
            # fit's arguments the words it uses are (principle 2), and
            # only those, so that the refusal names the argument at fault.
            raise ValueError(
                f"{error} (Item {k} is row {k} of the data: "
                + _record_words(str(error), outcome[flag])
                + ".)"
            ) from None
        records.append(record)
        counts.append(n[k])
    if not records:
        raise ValueError("No items are left to fit.")
    return records, np.array(counts, dtype=float), names


def marker_units(given: Any, names: list, markers: Any, x: Any) -> Any:
    """The unit each of several markers is read in, ``{marker: unit}``
    (``None`` where no marker has one): ``given`` (a dict) and the
    readings' own units (a Measurements, given or held by the data),
    which must agree."""
    from surpyval.utils.measurements import Measurements
    from surpyval.utils.surpyval_data import SurpyvalData
    from surpyval.utils.units import same_unit

    if isinstance(given, str) and len(names) == 1:
        given = {names[0]: given}
    if given is not None and not isinstance(given, Mapping):
        raise ValueError(
            "With several markers 'marker_unit' is a dict {marker: unit}, "
            f"the unit each is read in; got {given!r}."
        )
    out: dict = {name: None for name in names}
    for name, unit in (given or {}).items():
        if name not in names:
            raise ValueError(
                f"'marker_unit' names {name!r}, which is not a marker; the "
                f"markers are {names!r}."
            )
        out[name] = normalise_unit(unit)
    held = None
    if isinstance(markers, Measurements):
        held = markers
    elif isinstance(x, SurpyvalData) and x.m is not None:
        held = x.m
    if held is not None:
        for name, unit in held.units.items():
            if name not in out or unit is None:
                continue
            if out[name] is None:
                out[name] = unit
            elif not same_unit(out[name], unit):
                raise ValueError(
                    f"Marker {name!r}'s readings are in {unit!r}, but "
                    f"marker_unit gives {out[name]!r}: a model is in the "
                    "unit of its readings (no conversion is made)."
                )
    return out if any(v is not None for v in out.values()) else None


def _labels(e: Any) -> npt.NDArray:
    """``e`` as an object array of labels, a missing one (``None``,
    ``nan``, pandas' ``NA``) as ``None``; a tuple label kept whole."""
    values = list(e)
    out = np.empty(len(values), dtype=object)
    for k, value in enumerate(values):
        missing = value is None
        if not missing and not isinstance(value, (str, tuple)):
            try:
                missing = bool(value != value)
            except (TypeError, ValueError):
                missing = True
        out[k] = None if missing else value
    return out


def _causes(e: Any, records: list, counts: npt.NDArray) -> tuple | None:
    """``(causes, index)``: the failure modes of ``e``, in order, and
    each record's (its index among them, -1 for an item still running);
    ``None`` where no event types are given, or one mode only (the model
    of one kind of failure); a failure with no mode (``None``) is of
    unknown mode, -1 too (its event flag tells it from a running item).
    What the fit of several modes cannot take is refused: a mode on an
    item still running."""
    from surpyval.univariate.competing_risks.labels import ordered_labels

    if e is None:
        return None
    if np.ndim(e) != 1:
        raise ValueError(
            "'e' is the failure mode (event type) of each item's failure, "
            "one label per item (None for an item still running); got "
            f"{np.ndim(e)} dimension(s)."
        )
    labels = _labels(e)
    rows = max(int(r.id) for r in records) + 1
    if len(labels) < rows:
        raise ValueError(
            f"'e' must hold one failure mode per item; got {len(labels)}."
        )
    mine = [labels[int(r.id)] for r in records]
    causes = ordered_labels(mine)
    if len(causes) < 2:
        unlabelled = sum(
            w
            for w, label, r in zip(counts, mine, records)
            if label is None and r.outcome != "right_censored"
        )
        if causes and unlabelled:
            warnings.warn(
                f"'e' names one failure mode ({causes[0]!r}) and "
                f"{unlabelled:g} failure(s) have none: with one mode there "
                "is nothing to tell apart, so every failure, labelled or "
                "not, is fitted as one kind of failure (the model without "
                "modes). Give the other failures' modes to fit modes.",
                stacklevel=caller_stacklevel(),
            )
        return None
    running = [r.outcome == "right_censored" for r in records]
    labelled = sum(
        w
        for w, label, r in zip(counts, mine, running)
        if r and label is not None
    )
    if labelled:
        raise ValueError(
            f"{labelled:g} item(s) still running (right censored) have a "
            "failure mode in 'e'. An item that has not failed has none: "
            "set their 'e' to None."
        )
    # A failure with no mode in 'e' (None) is a failure of unknown mode:
    # its likelihood is the sum over the modes of each mode's term, the
    # hazard of failing at all times the survival of every mode (exact),
    # or the chance of failing in its interval by any mode (inspected);
    # the index -1 says so (:func:`._likelihood.log_event_of`,
    # :func:`._likelihood.log_cause_fails_between`).
    index = np.array(
        [-1 if label is None else causes.index(label) for label in mine],
        dtype=int,
    )
    return causes, index


def _check_shared(
    shared: Any, causes: tuple | None, hazard: list, links: tuple
) -> tuple:
    """``shared`` as a tuple of names, refused unless each is a survival
    parameter the failure modes can have in common."""
    if shared is None:
        return ()
    names = [shared] if isinstance(shared, str) else list(shared)
    if not names:
        return ()
    if causes is None:
        raise ValueError(
            "'shared' names the survival parameters that failure modes "
            "have in common, and this fit has fewer than two modes (no "
            "'e', or one mode in it): leave 'shared' out."
        )
    allowed = shareable(list(hazard), links)
    if "alpha" in names:
        raise ValueError(
            "'shared' cannot hold 'alpha': each failure mode has its own "
            "scale (two modes with one alpha and one beta would be "
            f"equally likely at every age). It can hold {allowed!r}."
        )
    wrong = [name for name in names if name not in allowed]
    twice = sorted({name for name in names if names.count(name) > 1})
    if wrong or twice:
        raise ValueError(
            "'shared' names the survival parameters the failure modes "
            f"have in common, each once, from {allowed!r}; got "
            f"{wrong + twice!r}."
        )
    return tuple(name for name in allowed if name in names)


def _check_cause_counts(
    causes: list, index: npt.NDArray, counts: npt.NDArray, own: list
) -> dict:
    """The failures of each mode, ``{mode: count}``; refused where a
    mode has fewer failures than parameters of its own (``own``)."""
    found = {
        cause: float(np.sum(counts[index == k]))
        for k, cause in enumerate(causes)
    }
    short = {cause: n for cause, n in found.items() if n < len(own)}
    if short:
        listed = ", ".join(f"{c!r}: {n:g}" for c, n in short.items())
        raise ValueError(
            "Each failure mode needs at least as many failures as it has "
            f"parameters of its own ({len(own)}: {', '.join(own)}); the "
            f"data have {listed} (every mode: "
            + ", ".join(f"{c!r}: {n:g}" for c, n in found.items())
            + "). Merge a rare mode into another in 'e', share parameters "
            "between the modes (shared=), or leave 'e' out to fit every "
            "failure as one kind."
        )
    return found


def _lifetimes(records: list) -> tuple:
    """``(T, d, U, L, Rt)`` of the records: the age each left observation
    (the lower end of an interval: a left censored item's entry age, else
    0), the event flag, the upper end of an interval (``inf`` for
    none), the entry age (0 for none) and the right truncation (``inf``
    for none)."""
    T, d, U, L, Rt = [], [], [], [], []
    for r in records:
        entry = 0.0 if r.left_truncation is None else r.left_truncation
        if r.outcome == "interval_censored":
            T.append(float(r.value[0]))
            U.append(float(r.value[1]))
        elif r.outcome == "left_censored":
            # failed by its age, having reached its entry
            T.append(entry)
            U.append(float(r.value))
        else:
            T.append(float(r.value))
            U.append(np.inf)
        d.append(r.outcome == "observed")
        L.append(entry)
        Rt.append(np.inf if r.right_truncation is None else r.right_truncation)
    return (
        np.array(T, dtype=float),
        np.array(d, dtype=float),
        np.array(U, dtype=float),
        np.array(L, dtype=float),
        np.array(Rt, dtype=float),
    )


def _arrays(
    fitter: JointPHFitter, records: list, counts: Any, p: int
) -> tuple:
    """The items' arrays (covariates as given), their readings, and the
    checks of what the model needs."""
    T, d, U, L, Rt = _lifetimes(records)
    point = ~np.isfinite(U)
    at_or_below = int(np.sum(T[point] <= 0) + np.sum(U[~point] <= 0))
    if at_or_below:
        raise ValueError(
            "The joint model's ages start at 0 (a Weibull baseline): every "
            "item fails or is censored after 0, so 'x' must be above 0; "
            f"{at_or_below} item(s) are at or below 0."
        )
    if np.any(L < 0):
        raise ValueError(
            "The joint model's ages start at 0 (a Weibull baseline): every "
            "item comes under observation at 0 or later, so 'tl' "
            f"(left_truncation) must be 0 or more; {int(np.sum(L < 0))} "
            "item(s) are below 0."
        )
    Z = (
        np.array([r.covariates for r in records], dtype=float).reshape(-1, p)
        if p
        else np.zeros((len(records), 0))
    )
    ages = [
        np.array(list((r.markers or {}).keys()), dtype=float) for r in records
    ]
    values = [as_array((r.markers or {}).values()) for r in records]
    for a, v in zip(ages, values):
        if len(a):
            fitter.path_model.check_data(a, possible(v))
    if not (d.any() or np.isfinite(U).any()):
        raise ValueError(
            "The joint model needs at least one failure (observed, or "
            "found failed: left or interval censored): every item is still "
            "running."
        )
    P = len(fitter.path_model.parameter_names)
    q = len(fitter.varying)
    fitted = read_enough(
        fitter.path_model, known(fitter.path_model, q, ages, values)[0]
    )
    if fitted < q + 2:
        raise ValueError(
            f"The joint model needs marker readings at {P} or more ages "
            f"(the {fitter.path_model.name} path's parameters) on at least "
            f"{q + 2} items, to see how their paths differ; {fitted} "
            "item(s) have them" + _not_ranges(values) + "."
        )
    return T, d, L, Z, ages, values, U, Rt


def _not_ranges(values: list) -> str:
    """What to add where too few items have readings enough, if some of the
    ``values`` are ranges."""
    if not any(ranges(v).any() for v in values):
        return ""
    return (
        ", not counting the readings known only to be below a limit, or "
        "above one"
    )


def _check_ranges(values: list, q: int, integration: str, how: str) -> None:
    """Refuse a fit that does not take readings known as a range, where some
    of the ``values`` are."""
    count = int(sum(ranges(v).sum() for v in values))
    if not count:
        return
    what = f"{count} of the readings are known as a range"
    if how == "two-stage":
        raise ValueError(
            f"{what}, and a two-stage fit draws each item's path through its "
            'readings as numbers: fit with how="MLE" (the default), which '
            "takes a range for what it is."
        )
    if q > MOST_VARYING:
        raise ValueError(
            f"{what}, for which each item's likelihood is integrated on a "
            f"grid of {POINTS} points in each varying path parameter, too "
            f"many beyond {MOST_VARYING} of them ({q} vary here): name up to "
            f"{MOST_VARYING} in varying=(...), the rest common to all items."
        )
    if integration == "laplace":
        raise ValueError(
            f"{what}, which cut an item's likelihood off on one side, where "
            "Laplace's approximation takes it for a normal: use "
            "integration='grid' (the default)."
        )


def _marker_arrays(
    fitter: JointPHFitter,
    records: list,
    readings: list,
    counts: Any,
    p: int,
) -> tuple:
    """``(T, d, L, Z, U, Rt)`` of the records, and the checks of what a
    model of several markers needs: each marker's readings inside its
    path's domain, and read at as many ages as its path has parameters
    on enough items to see how they differ."""
    T, d, U, L, Rt = _lifetimes(records)
    point = ~np.isfinite(U)
    at_or_below = int(np.sum(T[point] <= 0) + np.sum(U[~point] <= 0))
    if at_or_below:
        raise ValueError(
            "The joint model's ages start at 0 (a Weibull baseline): every "
            "item fails or is censored after 0, so 'x' must be above 0; "
            f"{at_or_below} item(s) are at or below 0."
        )
    if np.any(L < 0):
        raise ValueError(
            "The joint model's ages start at 0 (a Weibull baseline): every "
            "item comes under observation at 0 or later, so 'tl' "
            f"(left_truncation) must be 0 or more; {int(np.sum(L < 0))} "
            "item(s) are below 0."
        )
    Z = (
        np.array([r.covariates for r in records], dtype=float).reshape(-1, p)
        if p
        else np.zeros((len(records), 0))
    )
    if not (d.any() or np.isfinite(U).any()):
        raise ValueError(
            "The joint model needs at least one failure (observed, or "
            "found failed: left or interval censored): every item is still "
            "running."
        )
    for k, (name, model) in enumerate(
        zip(fitter.markers or [], fitter.path_model.models)
    ):
        ages = [item[k][0] for item in readings]
        for item in readings:
            a, v = item[k]
            if len(a):
                try:
                    model.check_data(a, possible(v))
                except ValueError as error:
                    raise ValueError(f"Marker {name!r}: {error}") from None
        P = len(model.parameter_names)
        q = sum(1 for v in fitter.varying if v.split(".", 1)[0] == name)
        values = [item[k][1] for item in readings]
        fitted = read_enough(model, known(model, q, ages, values)[0])
        if fitted < q + 2:
            raise ValueError(
                f"The joint model needs readings of marker {name!r} at {P} "
                f"or more ages (its {model.name} path's parameters) on at "
                f"least {q + 2} items, to see how their paths differ; "
                f"{fitted} item(s) have them" + _not_ranges(values) + "."
            )
    return T, d, L, Z, U, Rt


def _marker_refs(
    markers: list, links: tuple, centres: list, zbar: Any, reference: dict
) -> tuple:
    """``refs`` (:func:`~.joint_model.reported_params`) of several
    markers: the centre and the reference of each link's term (a value's
    its marker's, 0 for a slope or an area)."""
    c = np.array(
        [centres[markers.index(m)] if k == "value" else 0.0 for m, k in links]
    )
    r = np.array(
        [reference[m] if k == "value" else 0.0 for m, k in links],
        dtype=float,
    )
    return (c, zbar, r)


def _with_placed_paths(fitter: JointPHFitter, readings: list) -> Any:
    """:func:`_with_placed_path` for several markers: each marker's path
    of joined pieces placed from its own readings' ages."""
    from ._multi import MarkerSet

    models = []
    changed = False
    for k, model in enumerate(fitter.path_model.models):
        base = getattr(model, "base", model)
        if not hasattr(base, "placed"):
            models.append(model)
            continue
        ages = [list(item[k][0]) for item in readings]
        pooled = np.array([a for item in ages for a in item], dtype=float)
        placed = base.placed(pooled)
        placed.check_readings([len(item) for item in ages])
        name = fitter.path_model.names[k]
        own = [
            v.split(".", 1)[1]
            for v in fitter.varying
            if v.split(".", 1)[0] == name
        ]
        placed.check_varying(ages, tuple(own))
        if placed is not base:
            changed = True
            model = (
                placed
                if base is model
                else type(model)(placed, dict(model.links))
            )
        models.append(model)
    if not changed:
        return fitter
    out = copy.copy(fitter)
    out.path_model = MarkerSet(fitter.path_model.names, models)
    return out


def _check_markers(
    fitter: JointPHFitter, mu: npt.NDArray, found_by: str
) -> None:
    """:func:`_check_power` and :func:`_check_start_at_zero` of the path,
    or of each marker's."""
    if fitter.markers is None:
        _check_power(fitter, mu, found_by)
        _check_start_at_zero(fitter, mu)
        return
    mu = np.asarray(mu, dtype=float)
    for name, model, piece in zip(
        fitter.markers, fitter.path_model.models, fitter.path_model.slices
    ):
        one = copy.copy(fitter)
        one.markers = None
        one.path_model = model
        one.link = tuple(k for m, k in fitter.link if m == name)
        from ._multi import lag_of, weight_of

        one.lag = lag_of(fitter.lag, name)
        one.weight = weight_of(fitter.weight, name)
        _check_power(one, mu[piece], found_by)
        _check_start_at_zero(one, mu[piece])


def _aliased(Z: npt.NDArray, w: npt.NDArray) -> npt.NDArray:
    """The covariate columns the data cannot determine: constant (the
    path means and the Weibull scale are intercepts), or combinations of
    others."""
    if Z.shape[1] == 0:
        return np.zeros(0, dtype=int)
    constant = constant_columns(Z)
    zc = Z - np.average(Z, axis=0, weights=w)
    gram = (zc * w[:, None]).T @ zc
    return aliased_columns(gram, Z, constant)


#: A path of one's own whose hazard integral over age, split at its
#: half, differs from the one rule over it by more than this (relative)
#: on the probe items gets the warning (:func:`_check_kinks`). The split
#: rule is far more accurate than the one, so the difference estimates
#: the one rule's error: a corner gives 1e-4 or more (7e-4 for a line
#: turning to rise 3 a year), as does a smooth but very steep or sudden
#: path (7.6e-3 for an exponential rising 8.9 times; 3.9e-3 for a
#: logistic step of 3 over 30 days); gentle smooth paths stay below it
#: (a quadratic rising steeply, 1.5e-6 at two years).
_KINK_TOL = 1e-5


def _own_paths(path: Any) -> list:
    """The path model of ``path`` (a :class:`PathFunction`) where it is a
    user's own, not the package's, with no ``breaks``: one whose kinks
    the fit cannot know of (a list, empty otherwise)."""
    out = []
    for part in [path.model]:
        base = getattr(part, "base", part)
        own = not type(base).__module__.startswith("surpyval.degradation")
        if own and not tuple(getattr(base, "breaks", ()) or ()):
            out.append(base)
    return out


def _check_kinks(model: Model, arrays: JointArrays, theta: dict) -> None:
    """Warn where a path of one's own (with no ``breaks``) seems to have
    a kink: on up to five items (those observed longest), each one's
    cumulative hazard to its age along its mean path, by the one rule
    and by the same rule on each half of the ages, differs by more than
    :data:`_KINK_TOL`. A corner in the path is where the rule loses its
    accuracy; naming it in ``breaks`` splits the integral there."""
    if model.layout.n_markers != 1 or not _own_paths(model.path):
        return
    from ._likelihood import log_cumhaz, log_cumhaz_between

    T = np.asarray(arrays.T, dtype=float)
    order = np.argsort(-T)[:5]
    order = order[T[order] > 0]
    if not order.size:
        return
    probe = arrays.take(order)
    layout = model.layout
    mu = np.asarray(theta["mu"], dtype=float)
    Delta = np.asarray(theta["Delta"], dtype=float)
    start: dict[str, Any] = dict(
        mu=mu,
        Delta=Delta,
        L=np.asarray(theta["L"], dtype=float),
        sigma=float(np.ravel(theta["sigma"])[0]),
        log_alpha=float(np.ravel(theta.get("log_alpha", 0.0))[0]),
        beta=float(np.ravel(theta.get("beta", 1.0))[0]),
        gamma=np.zeros(layout.p),
        zeta=np.zeros(layout.n_links) + 0.5,
    )
    if "log_alpha" not in theta:
        start["log_alpha"] = float(np.log(np.median(T[T > 0])))
    means = mu[None, :] + probe.Z @ Delta.T
    params = means[:, None, :]
    t = T[order]
    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            whole = np.exp(
                log_cumhaz(start, model.path, params, probe, t, model.centre)
            )[:, 0]
            first = np.exp(
                log_cumhaz(
                    start, model.path, params, probe, t / 2, model.centre
                )
            )[:, 0]
            second = np.exp(
                log_cumhaz_between(
                    start, model.path, params, probe, t / 2, t, model.centre
                )
            )[:, 0]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return
    off = np.abs((first + second) / whole - 1.0)
    off = off[np.isfinite(off)]
    if off.size and float(off.max()) > _KINK_TOL:
        name = _own_paths(model.path)[0].name
        warnings.warn(
            f"The rule that integrates the hazard over age loses accuracy "
            f"along the {name} path: on the items observed longest the "
            f"integral changes by {float(off.max()):.1g} of itself when "
            "split at half the age (an estimate of the rule's error; a "
            f"smooth, gentle path's is below {_KINK_TOL:g}). This comes "
            "of a corner in the path (its slope jumps) or a very steep or "
            "sudden change. Give the path's class a 'breaks' attribute "
            "with the ages of its corners, or ages through its steep part "
            "(breaks = (365.0,)): the integrals are then split there.",
            stacklevel=caller_stacklevel(),
        )


def _with_placed_path(fitter: JointPHFitter, records: list) -> JointPHFitter:
    """``fitter``, or a copy of it whose path has its knots placed from
    the records' reading ages: for a path made of joined pieces (a
    ``SplinePath``), which also refuses more knots than the items'
    readings support, and varying bends whose spread they cannot
    tell."""
    path: Any = fitter.path_model
    base = getattr(path, "base", path)
    if not hasattr(base, "placed"):
        return fitter
    ages = [list((r.markers or {}).keys()) for r in records]
    pooled = np.array([a for item in ages for a in item], dtype=float)
    placed = base.placed(pooled)
    placed.check_readings([len(item) for item in ages])
    placed.check_varying(ages, fitter.varying)
    if placed is base:
        return fitter
    out = copy.copy(fitter)
    if base is path:
        out.path_model = placed
    else:
        out.path_model = type(path)(placed, dict(path.links))
    return out


def _refuse_no_maximum(
    arrays: JointArrays,
    Z: npt.NDArray,
    names: list[str],
    causes: list | None,
) -> None:
    """Refuse items whose hazard covariates ``Z`` separate those that
    failed from those still running (``regression/_no_maximum.py``): by
    failure mode, where there are ``causes``.

    Given its path, an item lives longer as its linear predictor falls,
    whatever the path is, and the readings do not depend on it. So a
    direction that leaves every item that failed at a known age still, and
    moves none still running up, never lowers the integral over the paths
    either. That does not carry over to an item that entered late, or known
    of only because it failed: its likelihood is a ratio of two such
    integrals. Nothing is said of data with one."""
    if np.any(arrays.L > 0) or np.any(np.isfinite(arrays.Rt)):
        return
    exact, between = arrays.d > 0, np.isfinite(arrays.U)
    for k, cause in enumerate([None] if causes is None else causes):
        if causes is None:
            still, ranges = exact, between
        else:
            # A failure of unknown mode may be of this one, and one between
            # two ages is as likely as its mode's hazard is high
            still = (exact | between) & np.isin(arrays.e, (k, -1))
            ranges = np.zeros(len(still), dtype=bool)
        refuse_separated(
            rows_of(
                np.where(ranges & (arrays.T <= 0), 0.0, 1.0),
                np.where(still, 1.0, np.where(ranges, 2.0, np.inf)),
                Z,
                arrays.w,
            ),
            True,
            [n if cause is None else f"{cause}: {n}" for n in names],
            NO_PENALTY,
        )


def _refuse_exact_ages(
    arrays: JointArrays, Z: npt.NDArray, causes: list | None
) -> None:
    """Refuse items whose failure ages the hazard covariates ``Z`` and one
    Weibull law reproduce exactly, no item still running past its own.

    With no effect of the marker the joint likelihood is the readings' times
    that of a Weibull regression of the lifetimes, which has no upper limit
    then: it grows with ``beta``, every failure at its own age. So neither
    has the joint one. (An item's chance of being in the data only divides
    its likelihood by something below 1.) With ``causes``, whose laws have
    nothing in common, one of them is enough: an item that failed by another
    mode, or by one not known, is one still running to it."""
    exact, between = arrays.d > 0, np.isfinite(arrays.U)
    for k, cause in enumerate([None] if causes is None else causes):
        own = np.ones(len(exact), bool) if causes is None else arrays.e == k
        low = np.where(between & ~own, arrays.U, arrays.T)
        high = np.where(exact & own, arrays.T, np.inf)
        high = np.where(between & own, arrays.U, high)
        rows = rows_of(low, high, Z, arrays.w, opens=arrays.L)
        proof = prove(rows, Law(log_concave=not rows.windows))
        if proof.why != "law" or not rows.exact.any():
            continue
        them = "the covariates and one" if Z.shape[1] else "one"
        beta = "beta" if cause is None else f"the beta of {cause!r}"
        raise NoFiniteMaximumError(
            f"No finite maximum: {them} Weibull law reproduce"
            f"{'' if Z.shape[1] else 's'} every failure age exactly, so the "
            f"joint likelihood keeps increasing as {beta} grows without "
            "bound, whatever the readings say. Give more failures at "
            "different ages"
            + (
                ", or leave covariates out of the hazard "
                "(hazard_covariates=[...])."
                if Z.shape[1]
                else "."
            )
        )


def _refuse(
    arrays: JointArrays,
    Z: npt.NDArray,
    layout: Layout,
    names: list[str],
    causes: list | None,
    shared: Any,
) -> None:
    """Refuse items proven to leave the likelihood without a maximum
    (:func:`_refuse_no_maximum`, :func:`_refuse_exact_ages`), the
    covariates ``Z`` being ``names``; ``shared`` is what the failure modes
    ``causes`` have in common."""
    hazard = np.flatnonzero(layout.hazard)
    # (one that the failure modes have in common is left where it is)
    moving = [j for j in hazard if names[j] not in shared]
    _refuse_no_maximum(
        arrays, Z[:, moving], [names[j] for j in moving], causes
    )
    if not shared:
        _refuse_exact_ages(arrays, Z[:, hazard], causes)


def _refuse_shared_names(
    names: list, path_names: list[str], every: list[str]
) -> None:
    """Refuse covariates ``names`` that would share a name with another of
    the model's parameters, ``every``, on their own or as a shift of one of
    the path's parameters ``path_names``."""
    clash = sorted({a for a in names if every.count(a) > 1})
    clash += sorted(
        {a for a in names for b in path_names if every.count(f"{b}_{a}") > 1}
        - set(clash)
    )
    if clash:
        raise ValueError(
            f"Covariates named {clash!r} would share a parameter's name in "
            "the joint model; rename them."
        )


def _say_no_predictions(names: list, estimated: npt.NDArray) -> None:
    """Warn that a fit's predictions mean nothing, where one of its
    parameters ``names`` is reported as infinite, or an ``alpha`` as 0: a
    shape close to 0 takes ``alpha`` past the range of a double, at a
    likelihood that is finite."""
    past = [
        f"{n} is {v:g}"
        for n, v in zip(names, estimated)
        if not np.isfinite(v) or (v == 0 and n.endswith("alpha"))
    ]
    if not past:
        return
    warnings.warn(
        f"The joint fit's {', '.join(past)}, past the range of the numbers a "
        "computer holds, as its shape has run close to 0. Do not use its "
        "predictions: they are nan, or the same at every age. The data say "
        "too little of how the hazard changes with age. Fit fewer "
        "covariates, or collect data on more failures.",
        stacklevel=caller_stacklevel(),
    )


def _say_no_covariance(maximum: str) -> None:
    """Warn that a fit has no standard errors, unless what it says of its
    ``maximum`` has said so."""
    if maximum != "no finite maximum":
        warn_no_covariance()


def _fit(
    fitter: JointPHFitter,
    records: list,
    counts: npt.NDArray,
    names: list,
    reference: Any,
    parts: tuple,
    integration: str = "grid",
    how: str = "MLE",
    causes: tuple | None = None,
    shared: tuple = (),
    readings: Any = None,
    steep_end: bool = True,
) -> JointModel:
    """The joint fit of ``records`` (``counts`` of each), by ``how``
    (:data:`HOWS`); ``parts`` is ``(shifts, hazard)``, which covariates
    enter which part
    (:func:`~surpyval.univariate.joint.joint_model.covariate_parts`);
    ``causes`` is :func:`_causes`' (the failure modes and each record's)
    and ``shared`` the survival parameters they have in common. With
    several markers, ``readings`` holds each record's readings by marker
    (``_multi.checked_readings``) and ``reference`` is ``{marker:
    value}``. ``steep_end``: whether a fit that does not pass its checks
    looks for the limit of steeper hazards (:func:`_towards_steep`), which
    can take minutes."""
    several = fitter.markers is not None
    markers: list = list(fitter.markers or [])
    if several:
        fitter = _with_placed_paths(fitter, readings)
    else:
        fitter = _with_placed_path(fitter, records)
    path_model = fitter.path_model
    path_names = list(path_model.parameter_names)
    shifts, hazard = parts
    p_all = len(names)
    cause_names = None if causes is None else list(causes[0])
    every = parameter_names(
        path_names,
        list(fitter.varying),
        names,
        shifts,
        hazard,
        fitter.link,
        fitter.random_effects,
        cause_names,
        shared,
        fitter.markers,
    )
    _refuse_shared_names(names, path_names, every)
    channels = None
    if several:
        from ._multi import joined, marker_centres

        T, d, L, Z_all, U, Rt = _marker_arrays(
            fitter, records, readings, counts, p_all
        )
        each = [joined(item) for item in readings]
        ages = [a for a, _, _ in each]
        values = [v for _, v, _ in each]
        channels = [ch for _, _, ch in each]
    else:
        T, d, L, Z_all, ages, values, U, Rt = _arrays(
            fitter, records, counts, p_all
        )
    aliased = _aliased(Z_all, counts)
    if aliased.size:
        warn_aliased(
            aliased,
            "constant, or a combination of the others: the path means and "
            "the Weibull scale already hold a constant",
        )
    _check_ranges(values, len(fitter.varying), integration, how)
    # (what a start is found from, and the readings' mean)
    as_numbers, numbers = readings, values
    # (how many parameters of each marker vary)
    by_marker = [
        sum(1 for v in fitter.varying if v.split(".", 1)[0] == name)
        for name in markers
    ]
    if several:
        from ._multi import with_numbers

        as_numbers = with_numbers(path_model.models, by_marker, readings)
    else:
        numbers = completed(path_model, len(fitter.varying), ages, values)
    kept = np.setdiff1d(np.arange(p_all), aliased)
    Z = Z_all[:, kept]
    p = Z.shape[1]
    zbar = np.average(Z, axis=0, weights=counts) if p else np.zeros(0)
    if several:
        centres = marker_centres(
            path_model.models, by_marker, readings, counts
        )
        given: dict = dict(reference or {})
        reference = {
            name: given.get(name, centres[k])
            for k, name in enumerate(markers)
            if (name, "value") in fitter.link
        }
        refs = _marker_refs(markers, fitter.link, centres, zbar, reference)
        centre: Any = 0.0
    else:
        _, seen = known(path_model, len(fitter.varying), ages, values)
        read_w = np.concatenate(
            [np.full(len(v), w) for v, w in zip(seen, counts)]
        )
        centre = float(np.average(np.concatenate(seen), weights=read_w))
        reference = centre if reference is None else reference
        refs = (centre, zbar, reference)
    arrays = JointArrays.build(
        counts,
        T,
        d,
        L,
        Z - zbar,
        ages,
        values,
        U=U,
        Rt=Rt,
        e=None if causes is None else causes[1],
        channels=channels,
        n_markers=len(markers) if several else 1,
    )
    if integration == "laplace" and how == "MLE":
        _check_laplace(arrays, len(fitter.varying))
    kept_names = [names[j] for j in kept]
    by_cause = None
    cause_layout: dict = {}
    if causes is not None and cause_names is not None:
        kept_hazard = [cov for cov in kept_names if cov in hazard]
        own = [
            name
            for name in ["alpha", *shareable(kept_hazard, fitter.link)]
            if name not in shared
        ]
        by_cause = _check_cause_counts(cause_names, causes[1], counts, own)
        cause_layout = {
            "n_causes": len(cause_names),
            "shared_beta": "beta" in shared,
            "shared_hazard": [cov in shared for cov in kept_names],
            "shared_links": [effect_name(k) in shared for k in fitter.link],
        }
    layout = Layout(
        len(path_names),
        p,
        tuple(path_names.index(v) for v in fitter.varying),
        np.array(
            [[cov in shifts[n] for cov in kept_names] for n in path_names],
            dtype=bool,
        ).reshape(len(path_names), p),
        np.array([cov in hazard for cov in kept_names], dtype=bool),
        fitter.link,
        fitter.survival,
        block_labels(fitter.random_effects, fitter.varying),
        **cause_layout,
        n_markers=len(markers) if several else 1,
    )
    if refusal_wanted():
        _refuse(arrays, Z, layout, kept_names, cause_names, shared)
    path: Any
    if several:
        path = MarkerPaths(
            path_model, fitter.link, fitter.lag, fitter.weight, centres
        )
    else:
        path = PathFunction(path_model, fitter.link, fitter.lag, fitter.weight)
    model = Model(layout, path, centre, integration)
    # Starting values: each item's path alone, their spread (or, where
    # given, another link's fit of the same data: compare_links), then
    # the survival part on each item's predicted path
    theta = _given_path_start(fitter._path_start, layout)
    given_start = theta is not None
    if theta is None and several:
        from ._multi import marker_part_start

        theta = marker_part_start(model, arrays, as_numbers, Z - zbar, counts)
    if theta is None and layout.q > MAX_VARYING:
        # many parameters an item: the items' own fits are too wild for
        # their mean and covariance to start from
        theta = settled_marker_start(model, arrays, ages, numbers)
        given_start = True
    if theta is None:
        theta = marker_start(model, ages, numbers, Z - zbar, counts)
    _check_markers(fitter, theta["mu"], "the readings put")
    _check_kinks(model, arrays, theta)
    total = float(np.sum(counts))
    fit_model, path_u = model, None
    if how == "two-stage":
        u, value, cov_u, maximum = _two_stage(model, arrays, theta)
    else:
        with collecting_warnings() as first_warnings:
            try:
                u, value, cov_u, maximum = _from_the_lifetimes(
                    model, arrays, theta
                )
            except _NoStart:
                if given_start:
                    raise
                # the likelihood is not finite at the start from the
                # items' own fits: one more, from the settled start
                if several:
                    from ._multi import marker_part_start

                    theta = marker_part_start(
                        model,
                        arrays,
                        as_numbers,
                        Z - zbar,
                        counts,
                        settled=True,
                    )
                else:
                    theta = settled_marker_start(model, arrays, ages, numbers)
                u, value, cov_u, maximum = _from_the_lifetimes(
                    model, arrays, theta
                )
        fit_model, (u, value, cov_u, maximum), kept_warnings, path_u = (
            _followed_up(
                model,
                arrays,
                refs,
                (u, value, cov_u, maximum),
                list(first_warnings),
                steep_end,
            )
        )
        with collecting_warnings() as shape_warnings:
            warn_small_shapes(fit_model.layout, u, maximum, cause_names)
        kept_warnings += list(shape_warnings)
        if maximum in PASSED_CHECKS:
            # an edge of the spreads that is not held is not certified
            with collecting_warnings() as edge_warnings:
                maximum = _certified_off_the_edges(
                    fit_model, arrays, u, path_names
                )
            kept_warnings += list(edge_warnings)
        for caught in kept_warnings:
            warnings.warn_explicit(
                caught.message,
                caught.category,
                caught.filename,
                caught.lineno,
            )
        _check_markers(
            fitter, fit_model.layout.unpack(u)["mu"], "the fit puts"
        )
    at = fit_model.layout
    estimated = np.asarray(
        reported_params(at.unpack(u), at, refs), dtype=float
    )
    covariance = None
    if cov_u is not None:
        J = jacobian(lambda v: reported_params(at.unpack(v), at, refs))(u)
        with np.errstate(all="ignore"):  # a scale that has run off
            covariance = J @ cov_u @ J.T
        covariance = 0.5 * (covariance + covariance.T)
        if how == "two-stage":
            # stage one's moment estimates have no standard errors
            n_marker = len(estimated) - layout.n_survival
            covariance[:n_marker, :] = np.nan
            covariance[:, :n_marker] = np.nan
    else:
        _say_no_covariance(maximum)
    kept_covariates = list(kept_names)
    # every parameter, nan for an aliased covariate's
    full_names = parameter_names(
        path_names,
        list(fitter.varying),
        names,
        shifts,
        hazard,
        fitter.link,
        fitter.random_effects,
        cause_names,
        shared,
        fitter.markers,
    )
    kept_names = parameter_names(
        path_names,
        list(fitter.varying),
        kept_names,
        {n: [c for c in shifts[n] if c in kept_names] for n in path_names},
        [c for c in hazard if c in kept_names],
        fitter.link,
        fitter.random_effects,
        cause_names,
        shared,
        fitter.markers,
    )
    if fit_model is not model:
        # held on the boundary: the fit with the spreads at 0 common to
        # all items, its parameters in their places and those spreads
        # (and their correlations) 0, with no standard errors
        held = [path_names[j] for j in fit_model.layout.full_varying]
        fit_names = parameter_names(
            path_names,
            held,
            kept_covariates,
            {
                n: [c for c in shifts[n] if c in kept_covariates]
                for n in path_names
            },
            [c for c in hazard if c in kept_covariates],
            fitter.link,
            fitter.random_effects,
            cause_names,
            shared,
            fitter.markers,
        )
        estimated, covariance = _held_on_the_boundary(
            kept_names, fit_names, estimated, covariance
        )
    proportional = None
    if fit_model.layout.loaded is not None:
        proportional = _held_on_the_edge(
            fit_model.layout,
            path_names,
            list(fitter.varying),
            kept_names,
            estimated,
            covariance,
        )
    _say_no_predictions(kept_names, estimated)
    where = [full_names.index(name) for name in kept_names]
    params = np.full(len(full_names), np.nan)
    params[where] = estimated
    out = JointModel()
    out.dist = fitter.dist
    out.path_model = path_model
    out.varying = list(fitter.varying)
    out.random_effects_structure = fitter.random_effects
    out.params = params
    out.feature_names = list(names)
    out.aliased = aliased
    every_one = all(shifts[n] == list(names) for n in path_names) and list(
        hazard
    ) == list(names)
    # saved as None where every covariate is in both parts (as before)
    out.path_covariates = (
        None if every_one else {n: list(shifts[n]) for n in path_names}
    )
    out.hazard_covariates = None if every_one else list(hazard)
    out.parameter_names = full_names
    out.markers = None if not several else list(markers)
    out.link = tuple(fitter.link)
    out.lag = fitter.lag
    out.weight = fitter.weight
    out.survival = fitter.survival
    out.causes = cause_names
    out.shared = tuple(shared)
    out.n_events_by_cause = by_cause
    if several:
        out.marker_reference = dict(reference) or None
        out._centre = list(centres)
    else:
        out.marker_reference = (
            float(reference) if "value" in fitter.link else None
        )
        out._centre = centre
    out._zbar = zbar
    if covariance is not None:
        full_cov = np.full((len(full_names),) * 2, np.nan)
        full_cov[np.ix_(where, where)] = covariance
        out._covariance = full_cov
    out._neg_ll = float(value)
    out._proportional = proportional
    # the path part where it was found, a start for another link's fit
    # (on the boundary, the search off it: the spreads at 0 small)
    found = layout.unpack(u if path_u is None else path_u)
    out._path_start = {
        key: np.array(found[key], dtype=float)
        for key in ("mu", "Delta", "L", "sigma")
    }
    out.k = len(estimated)
    out.maximum = maximum
    out.how = how
    out.integration = integration
    out.n_items = total
    out.n_events = float(np.sum(np.maximum(d, np.isfinite(U)) * counts))
    out.n_readings = float(np.sum([len(a) * w for a, w in zip(ages, counts)]))
    # What the likelihood-ratio and bootstrap bounds refit from (not
    # saved by to_dict): the fit's arguments, the path as placed and the
    # marker reference as reported, so a refit's parameters are the same
    # quantities; and the items' arrays the likelihood is of
    out._fit_data = FitData(
        fitter=copy.deepcopy(fitter),
        records=list(records),
        counts=np.asarray(counts, dtype=float),
        names=list(names),
        reference=out.marker_reference,
        parts=parts,
        integration=integration,
        how=how,
        causes=causes,
        shared=tuple(shared),
        readings=None if readings is None else list(readings),
        arrays=arrays,
    )
    return out


#: A varying parameter whose spread between items moves no item's marker
#: by this fraction of the readings' noise sd, at any reading age, is
#: taken as at its lower bound, 0 (:func:`_spreads_at_zero`): so small a
#: spread is invisible in the readings.
_NO_SPREAD = 0.01

#: The spread of a parameter at 0 when the search starts off the
#: boundary (:func:`_on_the_boundary`): it moves an item's marker by at
#: most this fraction of the noise sd, above the 1% at which it is taken
#: as 0.
_OFF_START = 0.05

#: A spread whose own part moves no item's marker by this much of the
#: noise is at its edge in effect: the likelihood there is within about
#: (number of readings) * this^2 / 2 of the edge's, far below
#: :data:`_RISE_TOL` (:func:`_held_or_off`).
_AT_THE_EDGE = 1e-6

#: A search off the boundary must beat the fit on it by this much in
#: log-likelihood to be kept: less is round-off of the adaptive nodes,
#: and the fit on the boundary, with every other parameter's standard
#: error, is reported. Absolute, not relative to the log-likelihood: a
#: relative one is 0.1 at a log-likelihood of 1e5, a rise that would be
#: real.
_RISE_TOL = 1e-4


def _spread_reach(model: Model, arrays: JointArrays, theta: dict) -> Any:
    """How far one unit of each varying parameter moves an item's
    marker, in the noise sds of its readings, at most over the readings
    ``(q,)``: the path's derivative in it at each item's mean path
    (``mu`` and ``Delta`` of ``theta``), over the noise sd. 0 for a
    parameter no reading depends on."""
    layout = model.layout
    V = list(layout.varying)
    mu = np.asarray(theta["mu"], dtype=float)
    Delta = np.asarray(theta["Delta"], dtype=float)
    params = mu[None, :] + np.asarray(arrays.Z, dtype=float) @ Delta.T
    with np.errstate(all="ignore"):
        if several_markers(model.path):
            _, J = model.path.reading_jacobians(params, arrays)
            noise = np.asarray(
                model.path.noise(theta["sigma"], arrays), dtype=float
            )
        else:
            ages = np.where(arrays.mask, arrays.ages, 0.0)
            P = np.broadcast_to(params[:, None, :], ages.shape + (layout.P,))
            J = path_jacobian(model.path.model, ages, np.array(P))
            noise = np.full(ages.shape[1], float(np.ravel(theta["sigma"])[0]))
        moved = np.abs(
            varying_jacobian(np.asarray(J, dtype=float), layout, theta)
        ) / np.reshape(noise, (1, -1, 1))
    moved = np.where(arrays.mask[..., None] & np.isfinite(moved), moved, 0.0)
    if moved.size == 0:
        return np.zeros(len(V))
    return np.max(moved, axis=(0, 1))


def _spreads_at_zero(model: Model, arrays: JointArrays, u: Any) -> list:
    """The varying parameters (their places in ``model.layout.varying``)
    whose spread between items at the internal parameters ``u`` moves no
    item's marker by :data:`_NO_SPREAD` of the noise sd at any reading
    age: at their lower bound, 0. A parameter no reading depends on is
    not judged here."""
    theta = model.layout.unpack(np.asarray(u, dtype=float))
    L = np.asarray(theta["L"], dtype=float)
    sd = np.sqrt(np.sum(L**2, axis=1))
    reach = _spread_reach(model, arrays, theta)
    return [
        k
        for k in range(model.layout.q)
        if reach[k] > 0 and not sd[k] * reach[k] >= _NO_SPREAD
    ]


#: A spread whose loss (with its correlations) costs the log-likelihood
#: less than this is not told from 0 by the data at the 5% level (half
#: the 95% point of chi-squared on one degree of freedom): where a search
#: ends unverified, such spreads are tried at 0 (:func:`_on_the_boundary`).
_NOT_TOLD = 1.92


def _spreads_not_told_from_zero(
    model: Model, arrays: JointArrays, u: Any, value: float
) -> list:
    """The varying parameters (places in ``model.layout.varying``) whose
    spread, taken to (nearly) 0 with its correlations and every other
    parameter where it is at ``u`` (its negative log-likelihood
    ``value``), costs the log-likelihood less than :data:`_NOT_TOLD`:
    one likelihood a varying parameter, by the nodes placed there."""
    layout = model.layout
    theta = _theta_of(layout, u)
    L = np.asarray(theta["L"], dtype=float)
    D = L @ L.T
    out = []
    for k in range(layout.q):
        small = D.copy()
        small[k, :] = small[:, k] = 0.0
        small[k, k] = 1e-6 * D[k, k]
        try:
            trial = dict(theta, L=np.linalg.cholesky(small))
            v = layout.pack(trial)
            with np.errstate(all="ignore"), ignoring_warnings():
                placed, _ = place(v, model, arrays, (None, None))
                lost = float(neg_ll(v, model, arrays, placed)) - value
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        if np.isfinite(lost) and lost < _NOT_TOLD:
            out.append(k)
    return out


def _at_a_spread_of_zero(
    model: Model, arrays: JointArrays, u: Any, value: float, maximum: str
) -> tuple | None:
    """:func:`_on_the_boundary`'s answer where a spread is at 0 at the
    search's answer ``u`` (:func:`_spreads_at_zero`), or, the search
    unverified, is not told from 0 (:func:`_spreads_not_told_from_zero`);
    ``None`` where none is, or the answer stands."""
    if not model.layout.q:
        return None
    at_zero = _spreads_at_zero(model, arrays, u)
    if not at_zero and maximum not in PASSED_CHECKS:
        # a search stalled on its way to 0 stops short of it
        at_zero = _spreads_not_told_from_zero(model, arrays, u, value)
    if not at_zero:
        return None
    return _on_the_boundary(model, arrays, (u, value), at_zero)


def _with_varying(model: Model, keep: list) -> Model:
    """``model`` with only the varying parameters at the places ``keep``
    of its layout's varying ones: the others common to all items."""
    import dataclasses

    layout = model.layout
    nested = dataclasses.replace(
        layout,
        varying=tuple(layout.varying[k] for k in keep),
        blocks=tuple(layout.blocks[k] for k in keep),
    )
    return dataclasses.replace(model, layout=nested)


def _theta_of(layout: Layout, u: Any) -> dict:
    return {
        key: np.array(value, dtype=float)
        for key, value in layout.unpack(np.asarray(u, dtype=float)).items()
    }


def _project(theta: dict, keep: list) -> dict:
    """``theta`` with only the spread of the varying parameters at the
    places ``keep``: their covariance kept, the others' dropped."""
    out = dict(theta)
    L = np.asarray(theta["L"], dtype=float)
    D = (L @ L.T)[np.ix_(keep, keep)]
    out["L"] = np.linalg.cholesky(0.5 * (D + D.T)) if keep else D
    return out


def _embed(theta: dict, keep: list, q: int, sds: Any) -> dict:
    """``theta`` (of the varying parameters at the places ``keep``) with
    all ``q``: those not kept uncorrelated with every other, their sds
    ``sds`` (by place)."""
    out = dict(theta)
    L = np.zeros((q, q))
    L[np.ix_(keep, keep)] = np.asarray(theta["L"], dtype=float)
    for k in range(q):
        if k not in keep:
            L[k, k] = sds[k]
    out["L"] = L
    return out


def _maximised(
    model: Model, arrays: JointArrays, theta: dict, rounds: int | None = None
) -> Any:
    """:func:`_maximise`'s answer from ``theta`` with the warnings it
    gave, ``(answer, warnings)``; ``None`` where it cannot start."""
    with collecting_warnings() as caught:
        try:
            answer = _maximise(
                model, arrays, theta, on_an_edge=True, rounds=rounds
            )
        except (_NoStart, np.linalg.LinAlgError, ValueError):
            return None
    return answer, list(caught)


def _on_the_boundary(
    model: Model, arrays: JointArrays, first: tuple, at_zero: list
) -> tuple | None:
    """The fit where the spreads of the varying parameters ``at_zero``
    (places in ``model.layout.varying``) are at their lower bound, 0, at
    the first search's answer ``first`` ``(u, value)``.

    The search's scale for a spread is its log sd, so 0 is at minus
    infinity, where the likelihood is flat along it: a search can stall
    there short of the fit with that parameter common to all items, which
    is this model with the spread 0 (#1334). So: (1) the fit with those
    parameters common to all items (the nested model), from the first
    answer's other parameters, again while it puts another spread at 0;
    (2) a search of the whole model from that fit, those spreads small
    (:data:`_OFF_START`), which finds where the likelihood rises off the
    boundary. Where (2), or the first answer, beats (1) by more than
    :data:`_RISE_TOL`, the better of them is the fit (off the boundary);
    otherwise the fit is held on it: (1).

    Returns ``(fit_model, (u, value, cov_u, maximum), warnings,
    path_u)``: the model searched (the nested one where held on the
    boundary) with its answer and warnings, and ``path_u`` the whole
    model's internal parameters off the boundary (a start for another
    link's fit), or ``None`` where the nested fit cannot be made (the
    first answer then stands)."""
    layout = model.layout
    q = layout.q
    u1, v1 = first
    dropped = sorted(set(at_zero))
    theta = _theta_of(layout, u1)
    keep = [k for k in range(q) if k not in dropped]
    start = _project(theta, keep)
    while True:
        if not keep:
            return None
        nested = _with_varying(model, keep)
        got = _maximised(nested, arrays, start)
        if got is None:
            return None
        (u_n, v_n, cov_n, max_n), warned_n = got
        more = _spreads_at_zero(nested, arrays, u_n)
        if not more:
            break
        theta_n = _theta_of(nested.layout, u_n)
        start = _project(
            theta_n, [j for j in range(len(keep)) if j not in more]
        )
        keep = [k for j, k in enumerate(keep) if j not in more]
    # (2) off the boundary: the spreads at 0 small
    theta_n = _theta_of(nested.layout, u_n)
    reach = _spread_reach(model, arrays, theta_n)
    sds = np.where(reach > 0, _OFF_START / np.where(reach > 0, reach, 1.0), 0)
    off_start = _embed(theta_n, keep, q, sds)
    # the first answer's spreads at 0 in effect, by the noise they move
    theta_1 = _theta_of(layout, first[0])
    sd_1 = np.sqrt(np.sum(np.asarray(theta_1["L"], dtype=float) ** 2, axis=1))
    reach_1 = _spread_reach(model, arrays, theta_1)
    tiny = any(
        reach_1[k] > 0 and sd_1[k] * reach_1[k] < _AT_THE_EDGE for k in dropped
    )
    return _held_or_off(
        model,
        arrays,
        first,
        nested,
        got,
        layout.pack(off_start),
        "a spread of 0" if tiny else "",
    )


def _held_or_off(
    model: Model,
    arrays: JointArrays,
    first: tuple,
    nested: Model,
    got: tuple,
    off_u: npt.NDArray,
    at_the_edge: str = "",
) -> tuple | None:
    """:func:`_on_the_boundary`'s and :func:`_on_the_edge`'s choice
    between the fit on the boundary ``got`` (:func:`_maximised`'s answer
    for ``nested``) and the whole model off it: its search from the
    first answer ``first`` ``(u, value)`` where that already beats the
    fit on the boundary by :data:`_RISE_TOL` (it is off the boundary
    already), else from ``off_u`` (the fit on the boundary, stepped just
    off it). The best of the whole model's answers is kept where it beats
    the boundary's by :data:`_RISE_TOL`; otherwise the fit is held on the
    boundary. So the fit returned is never worse than any answer reached
    by more than :data:`_RISE_TOL`.

    ``at_the_edge`` names what of the first answer is in effect on the
    boundary (a spread moving no item's marker by :data:`_AT_THE_EDGE`
    of the noise; empty where nothing is). The likelihood is continuous
    there, so such an answer cannot beat the fit on the boundary by
    more than round-off: where it does, by more than
    :data:`_RISE_TOL`, it is an artefact of the arithmetic (as a spread
    below :func:`_resolved_spreads`), and the fit on the boundary is
    kept, with a warning."""
    u1, v1 = first
    (u_n, v_n, cov_n, max_n), warned_n = got
    above = v1 < v_n - _RISE_TOL
    if above and at_the_edge:
        warned = list(warned_n)
        with collecting_warnings() as caught:
            warnings.warn(
                f"The joint fit's search reached {at_the_edge} in effect at "
                f"its edge with a log-likelihood {v_n - v1:.3g} above the "
                "fit held on that edge, which cannot be: the likelihood is "
                "continuous there, so the gain is an artefact of the "
                "arithmetic (a spread too small for the integration to "
                "resolve). The fit held on the edge is reported.",
                stacklevel=2,
            )
        warned += list(caught)
        return nested, (u_n, v_n, cov_n, max_n), warned, off_u
    start = (
        _theta_of(model.layout, u1) if above else model.layout.unpack(off_u)
    )
    path_u = u1 if above else off_u
    off = _maximised(model, arrays, start)
    best = None
    if off is not None:
        (u_o, v_o, cov_o, max_o), warned_o = off
        path_u = u_o
        if np.isfinite(v_o):
            best = (v_o, (model, (u_o, v_o, cov_o, max_o), warned_o, None))
    if best is not None and best[0] < v_n - _RISE_TOL and best[0] <= v1:
        return best[1]
    if above:
        # the first answer is above the boundary: it stands
        return None
    return nested, (u_n, v_n, cov_n, max_n), warned_n, path_u


def _on_an_edge(
    model: Model, arrays: JointArrays, answer: tuple, kept: list
) -> tuple:
    """The fit from the search's ``answer`` ``(u, value, cov_u,
    maximum)`` (with its warnings ``kept``) once the edges of the items'
    spread are handled: ``(fit_model, answer, warnings, path_u)``.

    A spread between items whose sd is (nearly) 0 sits where the
    search's log-Cholesky scale puts it at minus infinity: the
    likelihood is flat along it there, the search can stall short of the
    fit with that parameter common to all items (#1334), and the spread
    has no Wald standard error. Such a fit is held on that boundary, or
    kept off it where the likelihood rises off it
    (:func:`_on_the_boundary`). Likewise a correlation of +-1 between two
    varying parameters, where the part of one's spread that the other's
    does not explain is at 0 on the same log scale: held on that edge of
    the valid covariance matrices, or kept off it
    (:func:`_on_the_edge`). A verified fit with every spread clear of
    both edges is left as it is. ``path_u`` is the whole model's
    internal parameters off the edges (``None``: ``u``'s)."""
    u, value, _, maximum = answer
    fit_model, path_u = model, None
    held_fit = _at_a_spread_of_zero(model, arrays, u, value, maximum)
    if held_fit is not None:
        fit_model, answer, kept, path_u = held_fit
        u, value, _, maximum = answer
    on_edge = _at_a_correlation_edge(fit_model, arrays, u, value, maximum)
    if on_edge is not None:
        edge_model, answer, kept, edge_u = on_edge
        if fit_model is model:
            path_u = edge_u
        fit_model = edge_model
    return fit_model, answer, kept, path_u


def _unexplained_spreads(
    model: Model, arrays: JointArrays, theta: dict
) -> npt.NDArray:
    """How far the part of each varying parameter's spread between items
    that the others' spreads do not explain moves an item's marker, in
    the noise sds of its readings, ``(q,)``: its sd given every other
    varying parameter, ``1 / sqrt((D^-1)_kk)`` for the spread ``D = L
    L^T``, times :func:`_spread_reach`'s reach. 0 where ``D`` is
    singular in that parameter. Unlike a Cholesky diagonal it does not
    depend on the order of the parameters, and it is near 0 on every
    edge of the valid spreads: a spread of 0, a correlation of +-1, or
    one parameter a linear combination of several others with no pair
    at +-1."""
    from scipy.linalg import solve_triangular

    L = np.asarray(theta["L"], dtype=float)
    reach = np.asarray(_spread_reach(model, arrays, theta), dtype=float)
    # a 0 on the diagonal (a spread exactly on an edge) as the least
    # positive number: the parameters it ties then come out at 0
    L = L + np.diag(np.where(np.diag(L) == 0.0, np.finfo(float).tiny, 0.0))
    with np.errstate(all="ignore"):
        L_inv = solve_triangular(L, np.eye(L.shape[0]), lower=True)
        given = 1.0 / np.sqrt(np.sum(L_inv**2, axis=0))
    return np.where(np.isfinite(given), given, 0.0) * reach


def _certified_off_the_edges(
    model: Model, arrays: JointArrays, u: Any, path_names: list
) -> str:
    """``"not proven"`` for a verified search's answer ``u`` of ``model``
    (after its edges are handled, :func:`_on_an_edge`) unless the items'
    spread there is in effect on an edge of the valid spreads that the
    fit has no way to hold: a varying parameter whose spread, given all
    the others', moves no item's marker by :data:`_NO_SPREAD` of the
    noise (:func:`_unexplained_spreads`; invisible in the readings, the
    rule a spread at 0 and a correlation of +-1 are held by), while
    neither its own spread nor its spread given any one other varying
    parameter is that small: one parameter a linear combination of
    several. Then ``"unverified"``, with a warning. Only a spread of 0
    and a correlation of +-1 are held (:func:`_on_the_boundary`,
    :func:`_on_the_edge`), and what they decided stands; on the other
    edges the gradient and the Hessian are worked out along a direction
    the readings do not resolve, so whether they pass is down to the
    platform's rounding and is not a certificate."""
    layout = model.layout
    if layout.q < 3:
        return reached(True)
    theta = _theta_of(layout, u)
    try:
        moved = _unexplained_spreads(model, arrays, theta)
        reach = np.asarray(_spread_reach(model, arrays, theta), dtype=float)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return reached(True)
    L = np.asarray(theta["L"], dtype=float)
    D = L @ L.T
    sd = np.sqrt(np.diag(D))
    on_it = []
    for k in range(layout.q):
        # a parameter no reading depends on has no reach: not judged;
        # a spread at 0, or a pair at +-1, is an edge the fit holds
        if not (reach[k] > 0 and moved[k] < _NO_SPREAD <= sd[k] * reach[k]):
            continue
        given_one = [
            sd[k] * reach[k] * np.sqrt(max(0.0, 1.0 - r * r))
            for j in range(layout.q)
            if j != k and sd[j] > 0
            for r in [float(np.clip(D[k, j] / (sd[k] * sd[j]), -1, 1))]
        ]
        if min(given_one, default=0.0) >= _NO_SPREAD:
            on_it.append(k)
    if not on_it:
        return reached(True)
    names = ", ".join(repr(path_names[layout.varying[k]]) for k in on_it)
    warn_unverified(
        "The joint fit",
        "the items' spread is on an edge of the valid spreads that is not "
        "held: the part of the spread of the path parameter(s) "
        f"{names} that the other varying parameters' do not explain moves "
        f"no item's marker by {_NO_SPREAD:g} of the noise sd, though no "
        "one other explains it (a linear combination of several)",
        "fit with fewer varying parameters (varying=(...)), and compare "
        "the two",
    )
    return "unverified"


def _closest_pair(model: Model, arrays: JointArrays, theta: dict) -> Any:
    """``(moved, k, j)``: of the correlated pairs of varying parameters
    (places in ``model.layout.varying``), the one where the part of
    ``k``'s spread between items that ``j``'s does not explain moves an
    item's marker the least, ``moved`` in the noise sds of its readings
    (``sd_k sqrt(1 - corr^2)`` times :func:`_spread_reach`'s reach of
    ``k``); of the two of a pair, ``k`` is the one whose spread moves
    the marker less. ``None`` where no pair is correlated."""
    layout = model.layout
    L = np.asarray(theta["L"], dtype=float)
    D = L @ L.T
    sd = np.sqrt(np.diag(D))
    reach = _spread_reach(model, arrays, theta)
    best = None
    for a, b in layout.lower:
        if not (sd[a] > 0 and sd[b] > 0) or reach[a] <= 0 or reach[b] <= 0:
            continue
        r = float(np.clip(D[a, b] / (sd[a] * sd[b]), -1.0, 1.0))
        if r == 0.0:
            continue
        k, j = (a, b) if sd[a] * reach[a] <= sd[b] * reach[b] else (b, a)
        moved = sd[k] * np.sqrt(max(0.0, 1.0 - r * r)) * reach[k]
        if best is None or moved < best[0]:
            best = (moved, k, j)
    return best


def _proportional_theta(theta: dict, k: int, j: int, small: float) -> dict:
    """``theta`` with the varying parameter at place ``k`` an exact
    multiple of the one at ``j`` about their means, but for a part of
    its own of sd ``small`` uncorrelated with every other: ``k``'s
    covariances those of ``j`` times ``D_kj / D_jj``."""
    L = np.asarray(theta["L"], dtype=float)
    D = L @ L.T
    lam = D[k, j] / D[j, j]
    out = D.copy()
    out[k, :] = out[:, k] = lam * D[j, :]
    out[k, k] = lam * lam * D[j, j] + small**2
    return dict(theta, L=np.linalg.cholesky(0.5 * (out + out.T)))


def _with_proportional(model: Model, k: int, j: int, sign: float) -> Model:
    """``model`` with the varying parameter at place ``k`` (of its
    layout's varying ones) an exact multiple of the one at ``j``
    (:attr:`Layout.loaded`)."""
    import dataclasses

    layout = model.layout
    keep = [i for i in range(layout.q) if i != k]
    nested = dataclasses.replace(
        layout,
        varying=tuple(layout.varying[i] for i in keep),
        blocks=tuple(layout.blocks[i] for i in keep),
        loaded=(layout.varying[k], keep.index(j), k, sign),
    )
    return dataclasses.replace(model, layout=nested)


def _at_a_correlation_edge(
    model: Model, arrays: JointArrays, u: Any, value: float, maximum: str
) -> tuple | None:
    """:func:`_on_the_edge`'s answer where a correlated pair of varying
    parameters is at a correlation of +-1 at the search's answer ``u``
    (``value``): the part of one's spread the other's does not explain
    moves no item's marker by :data:`_NO_SPREAD` of the noise sd
    (:func:`_closest_pair`); or, the search unverified, taking that part
    to (nearly) 0 costs the log-likelihood less than :data:`_NOT_TOLD`.
    ``None`` where no pair is, or the answer stands; and for a layout
    that already holds a pair."""
    layout = model.layout
    if layout.loaded is not None or not layout.lower:
        return None
    theta = _theta_of(layout, u)
    pair = _closest_pair(model, arrays, theta)
    if pair is None:
        return None
    moved, k, j = pair
    if not moved < _NO_SPREAD:
        if maximum in PASSED_CHECKS:
            return None
        # a search stalled on its way to the edge stops short of it
        L = np.asarray(theta["L"], dtype=float)
        sd_k = float(np.sqrt(np.sum(L[k] ** 2)))
        try:
            v = layout.pack(_proportional_theta(theta, k, j, 1e-3 * sd_k))
            with np.errstate(all="ignore"), ignoring_warnings():
                placed, _ = place(v, model, arrays, (None, None))
                lost = float(neg_ll(v, model, arrays, placed)) - value
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return None
        if not (np.isfinite(lost) and lost < _NOT_TOLD):
            return None
    return _on_the_edge(model, arrays, (u, value), k, j, moved < _AT_THE_EDGE)


def _on_the_edge(
    model: Model,
    arrays: JointArrays,
    first: tuple,
    k: int,
    j: int,
    on_it: bool = False,
) -> tuple | None:
    """The fit where the varying parameters at places ``k`` and ``j`` of
    ``model.layout.varying`` are perfectly correlated, at the first
    search's answer ``first`` ``(u, value)``: ``k`` an exact multiple of
    ``j`` about their means, the edge of the valid covariance matrices.

    The search's scale for the part of ``k``'s spread that ``j``'s does
    not explain is its log (the log of the Cholesky factor's diagonal),
    so the edge is at minus infinity, where the likelihood is flat along
    it: as at a spread of 0 (:func:`_on_the_boundary`), a search stalls
    there short of the fit on the edge. So: (1) the fit on the edge
    (:func:`_with_proportional`: ``k`` integrated with ``j``, not over),
    from the first answer's parameters; (2) a search of the whole model,
    from the first answer where that beats (1), else from (1) with that
    part small (:data:`_OFF_START`), which finds where the likelihood
    rises off the edge (:func:`_held_or_off`).

    Returns as :func:`_on_the_boundary`; ``None`` where the fit on the
    edge cannot be made, or the answer stands."""
    layout = model.layout
    u1, _ = first
    theta = _theta_of(layout, u1)
    L = np.asarray(theta["L"], dtype=float)
    D = L @ L.T
    keep = [i for i in range(layout.q) if i != k]
    lam = float(D[k, j] / D[j, j])
    if not (np.isfinite(lam) and lam != 0.0):
        return None
    nested = _with_proportional(model, k, j, float(np.sign(lam)))
    start = dict(_project(theta, keep), lam=lam)
    got = _maximised(nested, arrays, start)
    if got is None:
        return None
    from .joint_model import _loaded_spread

    # (2) off the edge: k with a small part of its own, uncorrelated
    theta_n = _theta_of(nested.layout, got[0][0])
    reach = _spread_reach(model, arrays, theta_n)[k]
    D = np.asarray(_loaded_spread(theta_n, nested.layout), dtype=float)
    D[k, k] += (_OFF_START / reach) ** 2
    off = {key: v for key, v in theta_n.items() if key != "lam"}
    try:
        off["L"] = np.linalg.cholesky(0.5 * (D + D.T))
    except np.linalg.LinAlgError:
        return None
    return _held_or_off(
        model,
        arrays,
        first,
        nested,
        got,
        layout.pack(off),
        "a correlation of +-1" if on_it else "",
    )


def _held_on_the_edge(
    layout: Layout,
    path_names: list,
    varying: list,
    names: list,
    estimated: npt.NDArray,
    covariance: npt.NDArray | None,
) -> tuple:
    """``(k, j)``, the names of the parameter held as a multiple of
    another (:attr:`Layout.loaded`) and of that one, with the reported
    ``estimated`` (named ``names``) and their ``covariance`` made exact
    in place: the correlation of the two exactly the multiple's sign,
    with no standard error (``nan``), and the held one's correlations
    with the others that sign times the other one's (as the fit on the
    edge has them, to rounding)."""
    j_path, place, _, _ = layout.loaded
    k_name = path_names[j_path]
    j_name = path_names[layout.varying[place]]
    sign = None
    for i, name in enumerate(names):
        pair = _pair_of(name, varying)
        if set(pair) == {k_name, j_name}:
            sign = float(np.sign(estimated[i]))
            estimated[i] = sign
            if covariance is not None:
                covariance[i, :] = covariance[:, i] = np.nan
    for i, name in enumerate(names):
        pair = _pair_of(name, varying)
        if k_name in pair and j_name not in pair and sign is not None:
            other = pair[0] if pair[1] == k_name else pair[1]
            twin = names.index(_corr_name(j_name, other, varying))
            estimated[i] = sign * estimated[twin]
    return (k_name, j_name)


def _pair_of(name: str, varying: list) -> tuple:
    """The two varying parameters of the correlation ``name``; empty
    where it is not one."""
    for i, a in enumerate(varying):
        for b in varying[i + 1 :]:
            if name == f"corr_{a}_{b}":
                return (a, b)
    return ()


def _corr_name(a: str, b: str, varying: list) -> str:
    first, second = sorted((a, b), key=varying.index)
    return f"corr_{first}_{second}"


def _held_on_the_boundary(
    names: list,
    fit_names: list,
    estimated: npt.NDArray,
    covariance: npt.NDArray | None,
) -> tuple:
    """The reported parameters ``estimated`` (named ``fit_names``, of the
    fit with some spreads at 0) and their ``covariance`` in the places of
    the whole model's ``names``: those spreads and their correlations 0,
    with no standard errors (``nan`` in the covariance)."""
    where = [names.index(name) for name in fit_names]
    out = np.zeros(len(names))
    out[where] = estimated
    cov = None
    if covariance is not None:
        cov = np.full((len(names),) * 2, np.nan)
        cov[np.ix_(where, where)] = covariance
    return out, cov


#: An item with at most this many readings has few for Laplace's
#: approximation, and a fit warns where more than this share of the
#: items have. From ``scripts/studies/joint_recovery/
#: laplace_few_readings.py``'s confirming run, its design and rule fixed
#: before it ran: of 20 fleets of pumps with noisy readings, 9% to 36% of
#: them read three times or fewer, every fleet with up to 15% so read was
#: within 0.074 of the full grid's standard errors, and the first one over
#: 0.1 had 16% (0.101).
_FEW_READINGS = 3
_FEW_SHARE = 0.15


def _check_laplace(arrays: JointArrays, q: int) -> None:
    """Refuse what Laplace's approximation is not for (truncated items),
    and warn where it is weak: many items with few readings."""
    on_a_grid = (
        "use integration='grid' (or 'pruned')"
        if q <= MAX_VARYING
        else f"name up to {MAX_VARYING} path parameters in varying=(...) "
        "and use integration='grid' (or 'pruned')"
    )
    truncated = int(np.sum(arrays.truncated))
    if truncated:
        raise ValueError(
            "integration='laplace' does not take truncated items "
            f"({truncated} here came under observation at an age, or are "
            "in the data because they failed by one): the chance of an "
            "item being in the data is an integral with no readings in "
            "it, which Laplace's approximation is not accurate for; "
            f"{on_a_grid}."
        )
    few = float(np.sum(arrays.w[arrays.n_read <= _FEW_READINGS]))
    total = float(np.sum(arrays.w))
    if few > _FEW_SHARE * total:
        warnings.warn(
            f"integration='laplace': {few:g} of the {total:g} items "
            f"({few / total:.0%}) have at most {_FEW_READINGS} readings. "
            "Laplace's approximation of an item's likelihood is off by a "
            "term of the order of one over its number of readings, more "
            "where the readings are noisy: on simulated fleets with "
            f"more than {_FEW_SHARE:.0%} of the items read so few times "
            "its estimates were up to 0.22 standard errors from the full "
            "grid's (0.4 with every item read so few times; the marker's "
            "effect the most). To be sure of them, "
            f"{on_a_grid}.",
            stacklevel=caller_stacklevel(),
        )


class _NoStart(ValueError):
    """The likelihood is not finite at a fit's starting values."""


#: The smallest own spread (Cholesky diagonal) of a varying parameter a
#: search may step to, relative to its value (the items' mean of it) and
#: to the spread that moves an item's marker by 1% of the noise
#: (:func:`_resolved_spreads`).
_RESOLVED_TO_VALUE = 1e-9
_RESOLVED_TO_REACH = 1e-8


def _resolved_spreads(
    model: Model, arrays: JointArrays, theta: dict
) -> npt.NDArray:
    """Each varying parameter's smallest own spread (its Cholesky
    diagonal) that the adaptive nodes resolve, ``(q,)``: 1e-9 of its
    mean value (``mu``, at the covariates' means: the scale a saved
    model is checked on, ``JointModel._check_resolved``), and 1e-8 of the
    spread that
    moves an item's marker by 1% of the noise (:data:`_NO_SPREAD` over
    its reach, :func:`_spread_reach`), whichever is larger. Below the
    first, the nodes' offsets from the mode fall to a few units of the
    last place of the parameter's value, the prior's term at them is
    lost to rounding, and the change of variables no longer cancels it:
    on a two-mode spline fixture a bend's spread of 1e-14 moved the
    log-likelihood by 0.003, 1e-16 by 2.3 and 1e-18 by 107. A search
    does not step there; a spread so small is at 0 (held there by
    :func:`_on_the_boundary`)."""
    layout = model.layout
    if not layout.q:
        return np.zeros(0)
    V = list(layout.varying)
    value = np.abs(np.asarray(theta["mu"], dtype=float)[V])
    try:
        reach = np.asarray(_spread_reach(model, arrays, theta), dtype=float)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        reach = np.zeros(len(V))
    by_reach = np.where(
        reach > 0,
        _RESOLVED_TO_REACH * _NO_SPREAD / np.where(reach > 0, reach, 1.0),
        0.0,
    )
    return np.maximum(_RESOLVED_TO_VALUE * value, by_reach)


#: The shape of the lifetimes' own regression above which they are nearly on
#: one Weibull law: the joint likelihood then has a peak at such a shape,
#: narrow in ``alpha`` and the covariates' coefficients, that a search from
#: anywhere else passes by. (Of 69 fits of such data that ended unverified 59
#: are higher from the regression, by up to 80, and 27 pass their checks.)
_NEARLY_ONE_LAW = 200.0


def _nearly_one_law(alone: dict) -> bool:
    """Whether the lifetimes are nearly on one Weibull law, by their own
    regression ``alone`` (:data:`_NEARLY_ONE_LAW`)."""
    return bool(np.max(alone["beta"]) > _NEARLY_ONE_LAW)


def _from_the_lifetimes(
    model: Model, arrays: JointArrays, theta: dict
) -> tuple:
    """:func:`_maximise`'s answer from the marker part ``theta`` and the
    lifetimes given each item's likely path (:func:`survival_start`); or from
    their own Weibull regression, with no effect of the marker, where they are
    nearly on one law; or, where the likelihood is not known there, from their
    own Weibull with no effect of anything. (On a few items whose marker
    nearly tells their failures apart the first runs off, to a shape of 1e10,
    and the search stayed there, at a log-likelihood of -11,000.)"""
    start = survival_start(model, arrays, theta, plain=True)
    if not _nearly_one_law(start):
        start = survival_start(model, arrays, theta)
    try:
        return _maximise(model, arrays, start)
    except _NoStart:
        start = survival_start(
            model, arrays, theta, plain=True, covariates=False
        )
        return _maximise(model, arrays, start)


def _followed_up(
    model: Model,
    arrays: JointArrays,
    refs: tuple,
    answer: tuple,
    kept: list,
    steep_end: bool,
) -> tuple:
    """The first search's ``answer`` with its warnings ``kept``, followed up
    as :func:`_on_an_edge` does and gives it; and, where it still has not
    passed the checks, from the lifetimes' own Weibull regression
    (:func:`_from_the_lifetimes_alone`) and, where that does not pass either,
    from the first answer towards the ends of the parameters
    (:func:`_towards_an_end`): the highest that they find.

    Where the lifetimes are nearly on one law it is left as it is: it is from
    that regression already. The ends took up to minutes a fit, for 0.4 more
    in the log-likelihood at most, and no other label. So is a fit at a
    maximum of a likelihood that is not known closely enough
    (:func:`_only_not_known`): other searches do not mend that."""
    # a spread at 0, or a correlation at +-1, held on its edge
    found = _on_an_edge(model, arrays, answer, kept)
    if found[1][3] not in PASSED_CHECKS and not _only_not_known(
        found[0], arrays, found[1]
    ):
        theta = _theta_of(found[0].layout, found[1][0])
        alone = survival_start(found[0], arrays, theta, plain=True)
        if _nearly_one_law(alone):
            return found
        other = _from_the_lifetimes_alone(model, arrays, found, alone)
        if other[1][3] in PASSED_CHECKS:
            found = other
        else:
            # (from where the first search ended: from ``other`` the way to
            # an end is another, and one sample missed its maximum on it)
            found = _to_an_end(arrays, found, steep_end)
            if other[1][1] < found[1][1]:
                if found[1][3] == "no finite maximum":
                    # (is the limit above this too?)
                    other = _to_an_end(arrays, other, steep_end)
                found = other
    fit_model, answer, kept, path_u = found
    answer, kept = _with_an_alpha(fit_model, arrays, refs, answer, kept)
    return fit_model, answer, kept, path_u


def _only_not_known(model: Model, arrays: JointArrays, answer: tuple) -> bool:
    """Whether an ``answer`` that has not passed the checks is at a maximum all
    the same, by a likelihood that is not known to :data:`_AGE_KNOWN`: the
    path has a corner that its class does not name, say."""
    u, cov_u = answer[0], answer[2]
    if cov_u is None:
        return False
    _, placed, _ = _evaluator(model, arrays, u)(u, (None, None))
    if placed is None or placed.error <= _AGE_KNOWN:
        return False

    def objective(v: Any, at: tuple) -> Any:
        return neg_ll(v, model, arrays, at)

    with np.errstate(all="ignore"):
        info = np.asarray(hessian(objective)(u, placed), dtype=float)
    _, grad, _, positive, flat = _check_maximum(
        u, placed, value_and_grad(objective), info
    )
    return (
        positive
        and flat
        and not _runaway_hazard_coefficients(
            objective, u, placed, model.layout, (info, grad)
        )
    )


def _from_the_lifetimes_alone(
    model: Model, arrays: JointArrays, found: tuple, alone: dict
) -> tuple:
    """``found``, the fit of :func:`_followed_up` so far ``(fit_model, answer,
    warnings, path_u)``, or the one from the lifetimes' own regression
    ``alone`` where that is higher. (It is a joint model too, with no effect of
    the marker, so a fit is no lower.)"""
    fit_model, answer, kept, path_u = found
    start = fit_model.layout.pack(alone)
    higher, said = _better(fit_model, arrays, start, answer, kept)
    if higher is answer:
        return found
    if fit_model is model and higher[3] not in PASSED_CHECKS:
        return _on_an_edge(model, arrays, higher, said)
    return fit_model, higher, said, path_u


def _to_an_end(arrays: JointArrays, found: tuple, steep_end: bool) -> tuple:
    """:func:`_towards_an_end` of a fit as :func:`_followed_up` has it."""
    fit_model, answer, kept, path_u = found
    answer, kept = _towards_an_end(fit_model, arrays, answer, kept, steep_end)
    return fit_model, answer, kept, path_u


def _run_off(layout: Layout, u: npt.NDArray) -> bool:
    """Whether a search is to go no further than the internal parameters
    ``u``: a ``log alpha`` there is past :data:`_ALPHA_LOG`, of an accelerated
    model, which is then on its way to a shape of 0, a curve without end in
    these coordinates (:mod:`._ends`), or of one with several causes of
    failure. (A model of proportional hazards has a maximum out there, and
    :func:`_with_an_alpha` finds one near it with an ``alpha``: for one cause
    of failure.)"""
    if layout.survival != "AFT" and layout.n_causes == 1:
        return False
    survival = np.asarray(u)[layout.size - layout.n_survival :]
    scales = survival[layout.cause_slots[:, 0]]
    return bool(np.any(np.abs(scales) > _ALPHA_LOG))


def _held_search(objective: Any, layout: Layout) -> Any:
    """The value and gradient of ``objective(u, placed)``, ``inf`` where
    :func:`_run_off` says that a search is to stop."""
    both = value_and_grad(objective)

    def search(u: npt.NDArray, placed: tuple) -> tuple:
        if _run_off(layout, u):
            return np.inf, np.zeros(np.size(u))
        return both(u, placed)

    return search


def _evaluator(model: Model, arrays: JointArrays, start: npt.NDArray) -> Any:
    """The likelihood by nodes placed at a point, for a search from the
    internal parameters ``start``: ``evaluated(u, starts)`` gives ``(value,
    placed, starts)``, the negative log-likelihood at ``u`` (``inf`` where
    the nodes cannot be placed, a varying parameter's own spread is below
    what they resolve, :func:`_resolved_spreads`, the hazard is too steep
    over an item's life, or in the path parameters, for its integrals to be
    known, or it is past where a search is to go, :func:`_run_off`), with
    the nodes and the modes."""
    layout = model.layout
    diagonal = layout.P + layout.n_shifts + np.arange(layout.q)
    # (a start below them is let be: the search only does not step down)
    floors = np.minimum(
        _resolved_spreads(model, arrays, _theta_of(layout, start)),
        np.exp(start[diagonal]),
    )

    def evaluated(u: npt.NDArray, starts: tuple) -> tuple:
        u = np.asarray(u, dtype=float)
        if np.any(np.exp(u[diagonal]) < floors) or _run_off(layout, u):
            return np.inf, None, starts
        try:
            with np.errstate(all="ignore"):
                placed, starts = place(u, model, arrays, starts)
                if placed.lost:
                    return np.inf, None, starts
                value = placed.value
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return np.inf, None, starts
        return (value if np.isfinite(value) else np.inf), placed, starts

    return evaluated


def _searched_straight(
    model: Model,
    arrays: JointArrays,
    u: npt.NDArray,
    line: Straight,
    curved: npt.NDArray | None = None,
) -> tuple | None:
    """A search from the internal parameters ``u`` in the coordinates of
    ``line`` (:class:`~._ends.Straight`): ``(u, value, settled, H)``, where it
    ended with the negative log-likelihood there, whether the likelihood is at
    a maximum over those coordinates, and its Hessian in them; ``None`` where
    it cannot start. With ``curved``, that is taken for the Hessian all the
    way: another shape's, as they hardly differ in these coordinates.
    The nodes of a steep hazard (:mod:`._steep`) leave the likelihood a
    little rough, so with them it is where there is less than
    :data:`~._ends.OFF` to gain (:func:`_to_gain`)."""

    def objective(v: Any, placed: tuple) -> Any:
        return neg_ll(line.to_u(v), model, arrays, placed)

    if model.steep:
        # (as finely over age as the start needs: the search does not go
        # through the coarser splits again at every step)
        _, first, _ = _evaluator(model, arrays, u)(
            np.asarray(line.to_u(line.from_u(u))), (None, None)
        )
        if first is None:
            return None
        model = model.split(first.finer)
    own = _evaluator(model, arrays, u)

    def evaluated(v: npt.NDArray, starts: tuple) -> tuple:
        with np.errstate(over="ignore"):
            u = np.asarray(line.to_u(v))
        return own(u, starts)

    v = line.from_u(u)
    value, placed, starts = evaluated(v, (None, None))
    if placed is None:
        return None
    search = value_and_grad(objective)
    curvature = hessian(objective) if curved is None else lambda *at: curved
    v, value, placed, _, converged = _descend(
        v,
        value,
        placed,
        starts,
        search,
        curvature,
        evaluated,
        rounds=_STRAIGHT_ROUNDS,
        rough=model.steep,
    )
    with np.errstate(all="ignore"):
        info = np.asarray(curvature(v, placed), dtype=float)
    _, grad, _, positive, flat = _check_maximum(v, placed, search, info)
    if model.steep:
        settled = _to_gain(info, grad) < OFF
    else:
        settled = converged and positive and flat
    return np.asarray(line.to_u(v)), value, settled, info


def _towards_an_end(
    model: Model,
    arrays: JointArrays,
    answer: tuple,
    kept: list,
    steep_end: bool = True,
) -> tuple:
    """The search's ``answer`` ``(u, value, cov_u, maximum)`` with its
    warnings ``kept``; where it has not passed the checks, once the ways to
    the ends of :mod:`._ends` are searched: ``(answer, warnings)``.

    The likelihood has a limit at each, on a curve that the search stalls on.
    So it is searched again in coordinates in which that is a straight line.
    Where this ends at a maximum, or at a higher likelihood, that is the
    answer. Otherwise it is searched at a small shape
    (:func:`_towards_no_shape`), and at ever steeper hazards
    (:func:`_towards_steep`, with ``steep_end``). Where it rises to a limit
    above every point that any of these searches met, the fit has no finite
    maximum as far as can be told, and says so. (It is no proof: a search can
    miss a maximum.)"""
    if answer[3] in PASSED_CHECKS or not Straight.of(model.layout):
        return answer, kept
    line = Straight(model.layout)
    best, least, starts = answer[0], answer[1], []
    again = _searched_straight(model, arrays, best, line)
    if again is not None and again[1] < least:
        best, least, starts = again[0], again[1], [again[0]]
        if again[2]:
            answer, kept = _better(model, arrays, best, answer, kept)
            if answer[3] in PASSED_CHECKS:
                return answer, kept
    ended = _towards_no_shape(model, arrays, best, least)
    if ended is None and steep_end:
        ended, higher = _towards_steep(model, arrays, best, least)
        starts = higher + starts
    if ended is not None:
        return ended
    # a higher likelihood, at a hazard that is steep and no more
    for start in starts[:_LAST_STARTS]:
        got = _better(model, arrays, start, answer, kept)
        if got[0] is not answer:
            return got
    return answer, kept


def _with_an_alpha(
    model: Model, arrays: JointArrays, refs: tuple, answer: tuple, kept: list
) -> tuple:
    """The search's ``answer`` with its warnings ``kept``, where the
    ``alpha`` reported of it (``refs``: :func:`~.joint_model.reported_params`)
    is a number that a double holds.

    ``log alpha`` goes as 1 over the shape, so at a maximum with a shape of
    1e-5 ``alpha`` is 0 or infinite, and a model with it says nothing of any
    age. The answer is then the highest likelihood at the smallest shape that
    leaves it a number, with a warning that says where the maximum is."""
    layout = model.layout

    def log_alpha(u: npt.NDArray) -> float:
        return float(reported_log_alpha(layout.unpack(u), layout, refs))

    if (
        not Straight.of(layout)
        or answer[3] == "no finite maximum"
        or abs(log_alpha(answer[0])) < _ALPHA_LOG
    ):
        return answer, kept
    u, value = answer[0], answer[1]
    top, size = Straight(layout).shape_of(u), log_alpha(u)
    shape, held = top, None
    for _ in range(_ALPHA_ROUNDS):
        # (``log alpha`` is near to in proportion to 1 over the shape)
        share = abs(log_alpha(u)) / _ALPHA_LOG
        if held is not None and 0.98 < share < 1.0:
            break
        shape *= share / 0.99
        held = _searched_straight(model, arrays, u, Straight(layout, shape))
        if held is None:
            return answer, kept
        u = held[0]
    if held is None or not abs(log_alpha(u)) < _ALPHA_LOG:
        return answer, kept
    where = "maximum" if answer[3] in PASSED_CHECKS else "highest point found"
    with collecting_warnings() as caught:
        warnings.warn(
            f"The joint likelihood's {where}, a log-likelihood of "
            f"{-value:.7g}, is at a shape beta of {top:.3g}, where alpha is "
            f"exp({size:.3g}): {'smaller' if size < 0 else 'larger'} than any "
            "number a computer holds. The parameters reported are the best "
            f"with an alpha that is a number, at beta = {shape:.3g} and a "
            f"log-likelihood of {-held[1]:.7g}, with no standard errors; "
            "alpha and beta mean nothing by themselves. The data say too "
            "little of how the hazard changes with age: fit fewer "
            "covariates, or collect data on more failures.",
            stacklevel=caller_stacklevel(),
        )
    return (u, held[1], None, "unverified"), list(caught)


def _better(
    model: Model,
    arrays: JointArrays,
    u: npt.NDArray,
    answer: tuple,
    kept: list,
) -> tuple:
    """``(answer, warnings)`` of the search from ``u``, or those given where
    its likelihood is no higher. ``u`` is where another search ended, or the
    lifetimes' own regression: one that is not at a maximum after a few rounds
    does not get there."""
    theta = _theta_of(model.layout, u)
    got = _maximised(model, arrays, theta, _LAST_ROUNDS)
    if got is not None and got[0][1] <= answer[1]:
        return got
    return answer, kept


def _no_maximum_at(
    u: npt.NDArray, value: float, what: str, consequence: str, advice: str
) -> tuple:
    """:func:`_towards_an_end`'s answer of no finite maximum, ``u`` the
    parameters reported, with its warning."""
    with collecting_warnings() as caught:
        warn_no_maximum(what, consequence, advice)
    return (u, value, None, "no finite maximum"), list(caught)


def _towards_no_shape(
    model: Model, arrays: JointArrays, best: npt.NDArray, least: float
) -> tuple | None:
    """Where the highest likelihood at each of three small shapes rises
    towards 0, to a limit above ``least`` (the negative log-likelihood at
    ``best``, the highest that a search has met): the answer of no finite
    maximum and its warnings. ``None`` otherwise."""
    at, found = best, []
    shapes = Straight(model.layout).small_shapes(best)
    for shape in shapes:
        held = _searched_straight(
            model, arrays, at, Straight(model.layout, shape)
        )
        if held is None or not held[2]:
            return None
        at = held[0]
        found.append(-held[1])
    limit = limit_of(found) if found else None
    if limit is None or not limit > -least:
        return None
    return _no_maximum_at(
        at,
        -found[-1],
        "the joint log-likelihood rises as the Weibull's shape beta goes "
        f"to 0, to {limit:.4f} in that limit; the highest found at any "
        f"shape is {max(found[-1], -least):.4f}. In the limit an item "
        "fails when its marker reaches a level of its own, whatever its "
        "age, and no Weibull joint model does that",
        f"The parameters reported are those at beta = {shapes[-1]:.3g}, "
        "with no standard errors; alpha, beta and the effects mean "
        "nothing by themselves",
        "fit WeibullJointPH, in which the marker multiplies the hazard, "
        "or collect data on more failures",
    )


def _towards_steep(
    model: Model, arrays: JointArrays, best: npt.NDArray, least: float
) -> tuple[tuple | None, list]:
    """The highest likelihood at each of ever steeper hazards
    (:data:`~._ends.STEEPER`), as long as it rises: ``(answer, starts)``.
    Where its limit (:func:`_steepest`) is above all of them, and above
    ``least`` (the negative log-likelihood at ``best``), the answer of no
    finite maximum with its warnings; otherwise ``None``, and where to search
    from for a likelihood that was higher than ``least``, the best first.

    By the usual nodes, and from where they end by those for a steep hazard
    (:mod:`._steep`): from :data:`~._ends.STEEP` on, or where a search by the
    usual ones does not settle."""
    if not can_be_steep(model, arrays):
        return None, []
    at, fine, found = best, replace(model, steep=True), []
    limit = None
    for shape in STEEPER:
        line = Straight(model.layout, shape)
        held = _searched_straight(model, arrays, at, line)
        if held is None or not held[2] or shape >= STEEP:
            # (it is quick from where the usual nodes end, and slow from the
            # last shape)
            start = at if held is None else held[0]
            held = _searched_straight(fine, arrays, start, line)
        if held is None:
            break
        at = held[0]
        found.append(held)
        if len(found) > 1 and held[1] > found[-2][1] + OFF:
            limit = None
            break
        if shape >= STEEP and held[2]:
            limit = _steepest(fine, arrays, held)
            if limit is not None and limit[2]:
                break
    if limit is not None:
        # (the usual nodes can be off by more than what is judged here)
        _, placed, _ = _evaluator(fine, arrays, best)(best, (None, None))
        away = least if placed is None else placed.value
        if limit[1] < away - OFF:
            return _steep_limit(fine, arrays, limit, -away), []
    higher = [held for held in found if held[1] < least - OFF]
    if not higher:
        return None, []
    higher.sort(key=lambda held: held[1])
    line = Straight(model.layout)
    free = _searched_straight(model, arrays, higher[0][0], line)
    if free is not None:
        higher.insert(0, free)
    return None, [held[0] for held in higher]


def _steepest(model: Model, arrays: JointArrays, held: tuple) -> tuple | None:
    """The highest likelihood at a hazard so steep that it is the limit's
    (:data:`~._ends.FARTHEST`), as :func:`_searched_straight` gives it, from
    what that gave, ``held``, at a shape: ``None`` where it is no higher than
    there, or not known. (Settled or not, the limit's highest is no lower.)

    The likelihood there at the same parameters is looked at first: where it
    is lower, the likelihood has a peak on the way, or is still to get
    there."""
    layout = model.layout
    for shape in FARTHEST:
        if not shape > Straight(layout).shape_of(held[0]):
            break
        line = Straight(layout, shape)
        there = np.asarray(line.to_u(line.from_u(held[0])))
        value, placed, _ = _evaluator(model, arrays, there)(
            there, (None, None)
        )
        if placed is None:
            continue
        if value > held[1] + OFF:
            return None
        found = _searched_straight(model, arrays, held[0], line, held[3])
        return None if found is None or not found[1] < held[1] else found
    return None


def _steep_limit(
    model: Model, arrays: JointArrays, limit: tuple, away: float
) -> tuple:
    """:func:`_towards_steep`'s answer where the likelihood rises to
    ``limit`` (:func:`_steepest`): its parameters, at the first shape at which
    they come near it. ``away`` is the log-likelihood that a search away from
    it ended at."""
    layout = model.layout
    u, value = limit[0], limit[1]
    for shape in sorted({*STEEPER, *FARTHEST}):
        if shape < STEEP:
            continue
        line = Straight(layout, shape)
        there = np.asarray(line.to_u(line.from_u(u)))
        near, placed, _ = _evaluator(model, arrays, there)(there, (None, None))
        if placed is not None and near < limit[1] + LEVEL:
            u, value = there, near
            break
    if layout.survival == "AFT":
        what = (
            "as the Weibull's shape beta grows",
            "the age it has used up reaches alpha",
        )
        nothing = "beta means nothing by itself, and alpha is that age"
    else:
        what = (
            "as the Weibull's shape beta grows with the effects and the "
            "coefficients in proportion",
            "its age, marker and covariates together reach one level",
        )
        nothing = (
            "alpha, beta, the coefficients and the effects mean nothing by "
            "themselves"
        )
    return _no_maximum_at(
        u,
        value,
        f"the joint log-likelihood rises {what[0]}, to {-limit[1]:.4f} in "
        f"that limit; the highest found away from it is {away:.4f}. In the "
        f"limit an item fails exactly when {what[1]}, and no Weibull joint "
        "model does that",
        "The parameters reported are those at beta = "
        f"{Straight(layout).shape_of(u):.3g}, with no standard errors; "
        + nothing,
        "fit fewer covariates, or collect data on more failures",
    )


def _maximise(
    model: Model,
    arrays: JointArrays,
    theta: dict,
    on_an_edge: bool = False,
    rounds: int | None = None,
) -> tuple:
    """The joint likelihood's maximum from the start ``theta``:
    ``(u, value, cov_u, maximum)``, the internal parameters, the negative
    log-likelihood there, their covariance (``None`` where the Hessian is
    not positive definite) and what the search reached (``"not proven"`` or
    ``"unverified"``, with a warning). ``on_an_edge``: a search made in
    handling an edge of the spread (:func:`_maximised`), whose rounds may
    take the fallback step (:func:`_descend`). ``rounds``: the most of them
    (:data:`_ROUNDS`)."""
    layout = model.layout
    u = layout.pack(theta)

    def objective(v: Any, placed: tuple) -> Any:
        return neg_ll(v, model, arrays, placed)

    search = _held_search(objective, layout)
    curvature = hessian(objective)
    evaluated = _evaluator(model, arrays, u)

    value, placed, starts = evaluated(u, (None, None))
    if placed is None:
        raise _NoStart(
            "The joint fit could not start: the likelihood is not finite, or "
            "not known, at its starting values (check the readings and the "
            "path model)."
        )
    u, value, placed, starts, converged = _descend(
        u,
        value,
        placed,
        starts,
        search,
        curvature,
        evaluated,
        on_an_edge,
        rounds,
    )

    def checked_at(v: npt.NDArray, at: tuple) -> tuple:
        """:func:`_check_maximum` at ``v`` by the nodes ``at``, and the
        held nodes' Hessian there, worked out once: the Hessian a maximum
        is checked by and the covariance taken from (the Laplace
        approximation's whitens by it, :func:`_laplace_curvature`), and
        the one the runaway check reads
        (:func:`_runaway_hazard_coefficients`)."""
        with np.errstate(all="ignore"):
            held = np.asarray(curvature(v, at), dtype=float)
        info = (
            _laplace_curvature(v, at, search, curvature, evaluated, held)
            if model.laplace
            else held
        )
        return _check_maximum(v, at, search, info), held

    (value, grad, cov_u, positive, flat), held = checked_at(u, placed)
    # A search can stop short of the maximum on the flat shelf where the
    # items' spread nears a correlation of +-1 (the log-scale Cholesky
    # diagonal reaches it only at -inf, and the gradient vanishes well
    # before): its answer is then not a verified maximum. Such an answer
    # gets one more search, from the same sds uncorrelated. A verified
    # answer from it is kept; otherwise the lower of the two. The first
    # answer's likelihood is not compared with a verified one: it is not
    # a maximum, and near a correlation of +-1 the adaptive nodes can be
    # far off (one fleet: 5099.8 by the nodes, 5197.8 by a grid integral,
    # against the maximum inside at 5159.0). A verified answer is kept as
    # it is, with no second search.
    inside = None
    if layout.q >= 2 and not (converged and positive and flat):
        inside = _uncorrelated(u, layout)
    if inside is not None and np.all(np.isfinite(inside)):
        retry_value, retry_placed, retry_starts = evaluated(
            inside, (None, None)
        )
        if retry_placed is not None and np.isfinite(retry_value):
            retry = _descend(
                inside,
                retry_value,
                retry_placed,
                retry_starts,
                search,
                curvature,
                evaluated,
                on_an_edge,
                rounds,
            )
            checked, retry_held = checked_at(retry[0], retry[2])
            sound = retry[4] and checked[3] and checked[4]
            lower = retry[1] < value - _ROUND_TOL * max(1.0, abs(value))
            if sound or lower:
                u, _, placed, starts, converged = retry
                value, grad, cov_u, positive, flat = checked
                held = retry_held
    verified = converged and positive and flat and np.all(np.isfinite(u))
    runaway = _runaway_hazard_coefficients(
        objective, u, placed, layout, (held, grad)
    )
    if verified and runaway:
        verified = False
    # The nodes at the answer are where each item's integrand is
    split = model.split(placed.finer)
    settled = at_their_modes(layout.unpack(u), split, arrays, starts)
    known = placed.error <= _AGE_KNOWN
    verified = verified and settled and known
    if not verified:
        reason = None
        if runaway:
            reason = (
                "the likelihood still rises along the hazard coefficient(s) "
                f"{runaway}: a covariate may separate the items that failed "
                "from those that did not"
            )
        elif not converged:
            reason = "the rounds of placing the nodes did not settle"
        elif not positive:
            reason = "the Hessian is not positive definite there"
        elif not flat:
            reason = "the gradient is not zero there"
        elif not settled:
            reason = (
                "the search for an item's own path parameters did not "
                "settle, so its part of the likelihood may be off"
            )
        elif not known:
            reason = (
                "the log-likelihood is known no better than to "
                f"{placed.error:.1g}: the hazard changes very steeply over "
                "an item's life, or the path has a corner that its class does "
                "not name ('breaks')"
            )
        warn_unverified("The joint fit", reason)
    return u, value, cov_u, reached(bool(verified))


def _two_stage(model: Model, arrays: JointArrays, theta: dict) -> tuple:
    """The two-stage estimate from stage one's marker part ``theta``:
    ``(u, value, cov_u, maximum)`` as :func:`_maximise` gives them.
    There is no likelihood of the whole model (``value`` is ``nan``);
    the covariance is stage two's, of the survival part alone (the
    marker part's entries 0, to be set to ``nan`` once reported), and
    ``maximum`` is ``"not applicable"``, or ``"unverified"``, with a
    warning, where stage two's search did not reach a verified maximum
    of its own likelihood."""
    refuse_what_ties_modes(model, arrays)
    theta, cov, reason = survival_stage(model, arrays, theta)
    u = model.layout.pack(theta)
    cov_u = None
    if cov is not None:
        k = cov.shape[0]
        cov_u = np.zeros((u.size, u.size))
        cov_u[-k:, -k:] = cov
    if reason is not None:
        warn_unverified(
            "Stage two of the two-stage fit (the survival part, each "
            "item's predicted path taken as known)",
            reason,
            "check the fit, or fit the joint likelihood (how='MLE')",
        )
        return u, np.nan, cov_u, "unverified"
    return u, np.nan, cov_u, "not applicable"


def _given_path_start(start: dict | None, layout: Layout) -> dict | None:
    """A copy of the path part ``start`` (``mu``, ``Delta``, ``L``,
    ``sigma``) where its shapes are this layout's; ``None`` otherwise."""
    if start is None:
        return None
    shapes = {
        "mu": (layout.P,),
        "Delta": (layout.P, layout.p),
        "L": (layout.q, layout.q),
        "sigma": (),
    }
    out = {key: np.array(start[key], dtype=float) for key in shapes}
    if any(out[key].shape != shape for key, shape in shapes.items()):
        return None
    return out


def _whitening(curvature: Any, u: npt.NDArray, placed: tuple) -> npt.NDArray:
    """``S`` with ``S' H S = I`` for the Hessian ``H`` at ``u`` (its
    inverse Cholesky factor), so the search sees each parameter in its
    standard errors; the diagonal where ``H`` is not positive definite."""
    with np.errstate(all="ignore"):
        H = np.asarray(curvature(u, placed), dtype=float)
    return _whitened_by(H)


def _whitened_by(H: npt.NDArray) -> npt.NDArray:
    """:func:`_whitening` by the Hessian ``H`` itself."""
    H = 0.5 * (H + H.T)
    if np.all(np.isfinite(H)):
        size = _equilibration(H)
        try:
            root = np.linalg.cholesky(H * np.outer(size, size))
            return size[:, None] * np.linalg.inv(root).T
        except np.linalg.LinAlgError:
            pass
    diag = np.diag(H) if np.all(np.isfinite(np.diag(H))) else np.ones(len(H))
    return np.diag(1.0 / np.sqrt(np.where(diag > 0, diag, 1.0)))


#: A curvature below this, in each parameter's own scale, is flat.
_FLAT = 1e-4


def _whitening_flat(
    curvature: Any, u: npt.NDArray, placed: tuple
) -> npt.NDArray:
    """:func:`_whitening` where the likelihood may be flat in a direction (a
    covariate that separates the items that failed): in the directions of the
    Hessian's eigenvectors, a flat one as at :data:`_FLAT`."""
    with np.errstate(all="ignore"):
        H = np.asarray(curvature(u, placed), dtype=float)
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        return _whitened_by(H)
    size = _equilibration(H)
    each, ways = np.linalg.eigh(H * np.outer(size, size))
    return size[:, None] * ways / np.sqrt(np.maximum(np.abs(each), _FLAT))


def _to_gain(H: npt.NDArray, grad: npt.NDArray) -> float:
    """What the log-likelihood has to gain, by its Hessian ``H`` (of its
    negative) and gradient, within a step of a parameter's own scale in a flat
    direction and by Newton's step in the others; ``inf`` where it curves
    up."""
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)) or not np.all(np.isfinite(grad)):
        return np.inf
    size = _equilibration(H)
    each, ways = np.linalg.eigh(H * np.outer(size, size))
    slope = np.abs(ways.T @ (size * grad))
    if each[0] < -_FLAT:
        return np.inf
    curved = each > _FLAT
    newton = 0.5 * slope**2 / np.where(curved, each, 1.0)
    return float(np.sum(np.where(curved, newton, slope)))


def _descend(
    u: npt.NDArray,
    value: float,
    placed: tuple,
    starts: tuple,
    search: Any,
    curvature: Any,
    evaluated: Any,
    on_an_edge: bool = False,
    rounds: int | None = None,
    rough: bool = False,
) -> tuple:
    """Rounds of search from ``u`` (its likelihood ``value`` by the
    nodes ``placed``): ``(u, value, placed, starts, converged)``.
    ``search`` and ``curvature`` are the likelihood's value and gradient
    and its Hessian by given nodes, ``evaluated`` the likelihood by nodes
    placed at a point (:func:`_evaluator`'s), ``rounds`` the most of them
    (:data:`_ROUNDS`). ``rough``: for a likelihood that is wanted to
    :data:`~._ends.OFF`, to a hundredth of that."""
    converged = False
    gtol, tol = (1e-4, 0.01 * OFF) if rough else (1e-7, 0.0)
    # (the nodes of a steep hazard move with it)
    within = np.inf if rough else _HELD_WITHIN
    for _ in range(_ROUNDS if rounds is None else rounds):
        # A search with the nodes held where they are, then the step it
        # proposes taken as far as the likelihood by nodes placed at the
        # new point improves on this one's (backtracking where not):
        # each round is a descent of the adaptive quadrature's likelihood.
        # (No further than the nodes can tell, though: items that entered
        # late are divided by the chance that they did, by nodes that are
        # held too, and that can fall towards 0 for ever further out.)
        S = (
            _whitening_flat(curvature, u, placed)
            if rough
            else _whitening(curvature, u, placed)
        )

        def whitened(v: npt.NDArray, u0: npt.NDArray = u) -> tuple:
            if np.max(np.abs(v), initial=0.0) > within:
                return np.inf, np.zeros_like(v)
            with np.errstate(all="ignore"):
                f, grad = search(u0 + S @ v, placed)
            if not np.isfinite(f) or not np.all(np.isfinite(grad)):
                return np.inf, np.zeros_like(v)
            return f, S.T @ grad

        with ignoring_warnings():
            result = minimize(
                whitened,
                np.zeros(u.size),
                jac=True,
                method="BFGS",
                options={"gtol": gtol, "maxiter": _STEPS},
            )
        step = result.x if np.all(np.isfinite(result.x)) else 0 * result.x
        trial, new_value, new_placed, new_starts, size, ok = _backtracked(
            u, value, placed, starts, S @ step, evaluated
        )
        if not ok and on_an_edge:
            # The search with the nodes held runs off to where they are
            # far from the integrand (near the edge of the valid spreads,
            # where it is flat along a log sd), and no part of its step
            # improves the likelihood with the nodes placed again
            # (:func:`_descent`). (Going on also from a round that has
            # settled, while the gradient is not zero, was tried and
            # dropped: on a two-mode spline fixture it drove a bend's sd
            # to 8e-20, where the nodes give a likelihood 107 too high.)
            tried = _descent(u, value, placed, starts, S, search, evaluated)
            if tried is not None:
                trial, new_value, new_placed, new_starts, size, ok, step = (
                    tried
                )
        moved = float(np.max(np.abs(size * step), initial=0.0))
        near = max(tol, _ROUND_TOL * max(1.0, abs(value)))
        settled = abs(value - new_value) <= near
        u, value, placed, starts = trial, new_value, new_placed, new_starts
        converged = settled and (rough or moved < 1e-3)
        too_long = size < 1.0 and (
            np.max(np.abs(step), initial=0.0) > within / _HELD_LESS
        )
        if too_long and within > 1.0:
            within /= _HELD_LESS
            converged = False
        elif converged or not ok:
            # (no part of the step improves: the next round would be this one)
            break
    return u, value, placed, starts, converged


def _descent(
    u: npt.NDArray,
    value: float,
    placed: tuple,
    starts: tuple,
    S: npt.NDArray,
    search: Any,
    evaluated: Any,
) -> tuple | None:
    """Where the gradient at ``u`` is not zero by the verification rule
    (above :data:`_GTOL` standard errors, the whitening ``S`` giving them:
    ``S S' = H^-1``), the step of minus the whitened gradient, ``-S S'
    g``, taken as far as it improves (:func:`_backtracked`):
    ``(u, value, placed, starts, size, ok, step)``, ``step`` in the
    whitened coordinates; ``None`` where the gradient is zero or no part
    of the step improves. With ``S' H S = I`` the step is ``-H^-1 g``,
    the Newton step of the held nodes' Hessian ``H`` (where ``H`` is not
    positive definite ``S`` is a diagonal scaling, and it is a scaled
    gradient step). Taken only in the searches made in handling an edge
    of the spread (``on_an_edge``), where the flat log scale stalls them;
    the first search ends as it always has."""
    with np.errstate(all="ignore"):
        _, grad = search(u, placed)
    grad = np.asarray(grad, dtype=float)
    se = np.sqrt(np.sum(S**2, axis=1))
    if not np.all(np.isfinite(grad)) or not (
        np.max(np.abs(grad) * se, initial=0.0) >= _GTOL
    ):
        return None
    descent = -(S.T @ grad)
    tried = _backtracked(u, value, placed, starts, S @ descent, evaluated)
    if not tried[5]:
        return None
    return (*tried, descent)


def _backtracked(
    u: npt.NDArray,
    value: float,
    placed: tuple,
    starts: tuple,
    delta: npt.NDArray,
    evaluated: Any,
) -> tuple:
    """The step ``delta`` from ``u`` taken as far as the likelihood by
    nodes placed at the new point improves on ``value`` (quartered until
    it does): ``(u, value, placed, starts, size, ok)``; where no step
    down to a millionth does, ``u`` itself (``ok`` false, ``size`` the
    last tried)."""
    size = 1.0
    while True:
        trial = u + size * delta
        new_value, new_placed, new_starts = evaluated(trial, starts)
        if new_value <= value + 1e-12 * max(1.0, abs(value)):
            return trial, new_value, new_placed, new_starts, size, True
        size /= 4.0
        if size < 1e-6:
            return u, value, placed, starts, size, False


def _runaway_hazard_coefficients(
    objective: Any,
    u: npt.NDArray,
    placed: tuple,
    layout: Any,
    derivatives: tuple | None = None,
) -> list:
    """The hazard covariates (by column) along whose coefficient the
    likelihood has no finite maximum near ``u`` (a level of a covariate
    with no failures runs its coefficient off to infinity): Newton's test
    along each coefficient's profile
    (:func:`~surpyval.univariate.parametric.fitters.runaway.runaway_coefficients`),
    with the nodes held where the fit placed them. Empty for a model of
    failure modes (whose coefficients are laid out per mode) or one with
    no hazard covariates. ``derivatives``, the Hessian and gradient there
    by the held nodes, where the caller has them."""
    if getattr(layout, "n_causes", 1) != 1 or not layout.n_hazard:
        return []
    from surpyval.univariate.parametric.fitters.runaway import (
        runaway_coefficients,
    )

    positions = layout.hazard_positions()
    unit = np.ones(np.size(u))
    if derivatives is not None and np.all(np.isfinite(derivatives[0])):
        # (the test is the same in any units but for rounding. At a shape of
        # 2e5 the curvature in log alpha is 1e21 times that in the direction
        # it is about, and a maximum was said to run off)
        H, grad = derivatives
        unit = _equilibration(H)
        derivatives = H * np.outer(unit, unit), grad * unit
    with ignoring_warnings(), np.errstate(all="ignore"):
        found = runaway_coefficients(
            lambda v: objective(v * unit, placed),
            u / unit,
            [pos for pos, _ in positions],
            derivatives=derivatives,
        )
    return [positions[k][1] for k in found]


def _check_maximum(
    u: npt.NDArray, placed: tuple, search: Any, info: npt.NDArray
) -> tuple:
    """``(value, grad, cov_u, positive, flat)`` at ``u`` by the nodes
    ``placed``, given the Hessian ``info`` there: the likelihood and its
    gradient, the inverse Hessian
    (``None`` where it is not positive definite), whether it is, and
    whether the gradient is zero in standard errors (below ``_GTOL``), or
    Newton's step is.
    The Hessian is judged and inverted in each parameter's own scale: a
    slope a second has a curvature 1e7 squared times one an hour's."""
    with np.errstate(all="ignore"):
        value, grad = search(u, placed)
    info = 0.5 * (info + info.T)
    cov_u, positive = None, False
    if np.all(np.isfinite(info)):
        own = _equilibration(info)
        scaled = info * np.outer(own, own)
        try:
            positive = bool(np.all(np.linalg.eigvalsh(scaled) > 0))
            cov_u = (
                np.linalg.inv(scaled) * np.outer(own, own)
                if positive
                else None
            )
        except np.linalg.LinAlgError:
            positive = False
    flat = False
    if cov_u is not None and np.all(np.isfinite(grad)):
        sd = np.sqrt(np.abs(np.diag(cov_u)))
        # (or no more than that to go, all of it together: at a shape of 1e5
        # a gradient is all but in the direction that the data fix)
        flat = bool(
            np.max(np.abs(grad) * sd) < _GTOL
            or 0 <= grad @ cov_u @ grad < _GTOL**2
        )
    return value, grad, cov_u, positive, flat


#: The step of the differences of a Laplace fit's gradient, in standard
#: errors of each parameter.
_LAPLACE_STEP = 5e-3


def _laplace_curvature(
    u: npt.NDArray,
    placed: tuple,
    search: Any,
    curvature: Any,
    evaluated: Any,
    held: npt.NDArray | None = None,
) -> npt.NDArray:
    """The Hessian at ``u`` of the Laplace approximation's negative
    log-likelihood: central differences of its gradient, each taken with
    the stencils placed at the point it is taken at (``evaluated``), so
    the modes' movement with the parameters is in it to every order. The
    steps are ``_LAPLACE_STEP`` standard errors by the held stencils'
    Hessian (``curvature``), which leaves the second-order terms of that
    movement out and so is not itself the answer. ``nan`` where a
    stencil cannot be placed. ``held``: that Hessian, where the caller
    has it."""
    S = (
        _whitening(curvature, u, placed)
        if held is None
        else _whitened_by(held)
    )
    modes_at = (placed[0].mode, None)
    k = u.size
    H = np.full((k, k), np.nan)
    for j in range(k):
        grads = []
        for sign in (1.0, -1.0):
            v = u + sign * _LAPLACE_STEP * S[:, j]
            _, at, _ = evaluated(v, modes_at)
            if at is None:
                return np.full((k, k), np.nan)
            with np.errstate(all="ignore"):
                grads.append(search(v, at)[1])
        H[:, j] = S.T @ (grads[0] - grads[1]) / (2.0 * _LAPLACE_STEP)
    inverse = np.linalg.inv(S)
    return inverse.T @ (0.5 * (H + H.T)) @ inverse


def _uncorrelated(u: npt.NDArray, layout: Layout) -> npt.NDArray:
    """``u`` with the items' spread made uncorrelated, each varying
    parameter's sd kept."""
    theta = layout.unpack(np.asarray(u, dtype=float))
    theta = {k: np.asarray(v, dtype=float) for k, v in theta.items()}
    L = theta["L"]
    theta["L"] = np.diag(np.sqrt(np.sum(L**2, axis=1)))
    return layout.pack(theta)


def _equilibration(H: npt.NDArray) -> npt.NDArray:
    """``1 / sqrt(H_ii)`` (1 where that is not positive and finite):
    the scaling that puts each parameter of ``H`` in its own units, so a
    factorisation or an eigenvalue test of ``H`` does not depend on how
    different their sizes are (on the unit of time)."""
    diag = np.diag(H)
    ok = np.isfinite(diag) & (diag > 0)
    return np.where(ok, 1.0 / np.sqrt(np.where(ok, diag, 1.0)), 1.0)


def search_space(model: JointModel, **data: Any) -> tuple:
    """``(f, u, n)``: the negative log-likelihood the fit of ``data`` (the
    fit's arguments) searches, ``f(u)``, by the adaptive nodes placed at
    the model's parameters; the model's point ``u`` in that space; and
    the number of items. For the checks that a fit's answer is a
    maximum (``tests/conformance``)."""
    lik, arrays, u = likelihood_parts(model, **data)
    placed, _ = place(u, lik, arrays, (None, None))

    def f(v: Any) -> Any:
        return neg_ll(v, lik, arrays, placed)

    return f, u, float(np.sum(arrays.w))


def likelihood_parts(model: JointModel, **data: Any) -> tuple:
    """``(lik, arrays, u)``: what the likelihood of ``data`` (the fit's
    arguments) is computed from (:func:`place`, :func:`neg_ll`) and the
    model's point in the search's space."""
    from .joint_aft import JointAFT

    factory = JointAFT if model.survival == "AFT" else JointPH
    # (an accelerated model has no accumulated exposure to weight)
    weighted = {} if model.weight is None else {"weight": model.weight}
    if model.markers is not None:
        return _marker_likelihood_parts(model, factory, weighted, data)
    fitter = factory(
        model.dist,
        model.path_model,
        model.varying,
        model.link,
        model.lag,
        **weighted,
        random_effects=model.random_effects_structure,
    )
    records, counts, names = _records(
        data["x"],
        data.get("c"),
        data.get("n"),
        data.get("t"),
        data.get("tl"),
        data.get("tr"),
        data.get("Z"),
        data["markers"],
    )
    names = list(model.feature_names)
    T, d, L, Z_all, ages, values, U, Rt = _arrays(
        fitter, records, counts, len(names)
    )
    Z = Z_all[:, model._kept] - model._zbar
    causes = _causes(data.get("e"), records, counts)
    arrays = JointArrays.build(
        counts,
        T,
        d,
        L,
        Z,
        ages,
        values,
        U=U,
        Rt=Rt,
        e=None if causes is None else causes[1],
    )
    layout = model._layout
    lik = model._likelihood_model()
    theta = model._theta()
    u = layout.pack({k: np.asarray(v, dtype=float) for k, v in theta.items()})
    return lik, arrays, u


def _marker_likelihood_parts(
    model: JointModel, factory: Any, weighted: dict, data: dict
) -> tuple:
    """:func:`likelihood_parts` of a model of several markers."""
    from ._multi import checked_readings, joined, rows_by_marker

    names = list(model.markers or [])
    links: dict = {name: [] for name in names}
    for name, link in model.link:
        links[name].append(link)
    fitter = factory(
        model.dist,
        dict(zip(names, model.path_model.models)),
        list(model.varying),
        links,
        model.lag,
        **weighted,
        random_effects=model.random_effects_structure,
    )
    rows = rows_by_marker(data["markers"], names)
    records, counts, _ = _records(
        data["x"],
        data.get("c"),
        data.get("n"),
        data.get("t"),
        data.get("tl"),
        data.get("tr"),
        data.get("Z"),
        [{}] * len(rows),
    )
    readings = [checked_readings(r, rows[int(r.id)], names) for r in records]
    p = len(model.feature_names)
    T, d, L, Z_all, U, Rt = _marker_arrays(
        fitter, records, readings, counts, p
    )
    Z = Z_all[:, model._kept] - model._zbar
    each = [joined(item) for item in readings]
    causes = _causes(data.get("e"), records, counts)
    arrays = JointArrays.build(
        counts,
        T,
        d,
        L,
        Z,
        [a for a, _, _ in each],
        [v for _, v, _ in each],
        U=U,
        Rt=Rt,
        e=None if causes is None else causes[1],
        channels=[ch for _, _, ch in each],
        n_markers=len(names),
    )
    layout = model._layout
    lik = model._likelihood_model()
    theta = model._theta()
    u = layout.pack({k: np.asarray(v, dtype=float) for k, v in theta.items()})
    return lik, arrays, u
