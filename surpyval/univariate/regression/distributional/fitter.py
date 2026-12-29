"""Distributional regression: covariates on every parameter.

``Distributional(Weibull)`` gives each parameter of the distribution its
own linear predictor and link,

.. math::
    g_k\\bigl(\\theta_k(z)\\bigr) = \\eta_k(z) = b_{k0} + s_k\\, x_k(z)' b_k,

so the covariates can move the scale *and* the shape (or the location and
the spread) of the life distribution. The sign ``s_k`` is SurPyval's
convention, that of its AFT models: a positive coefficient makes lives
shorter. It is -1 for a parameter whose increase makes every quantile
later (a scale, a location; the AFT model is the case with covariates on
the scale only, coefficient for coefficient) and +1 for one whose
increase makes every quantile earlier (a rate); a shape or spread that
moves some quantiles each way (a Weibull's shape, a ``sigma``) has no
direction of its own and keeps the link's sign, +1, so a positive
coefficient raises it. The likelihood is the regressions'
own (``regression_neg_ll``): every censoring, truncation and count of
SurPyval's data model, each row with its own parameters.

The fit runs on its own pipeline (no edit to the shared one), built from
the shared helpers with inputs per parameter: each parameter's columns
are checked for aliasing on their own (every parameter has an
intercept), each coefficient is searched and judged in its own column's
units, and the no-finite-maximum check sees every coefficient and every
parameter's intercept.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Collection, Mapping
from typing import Any, NamedTuple, cast

import numpy as onp
import numpy.typing as npt
from autograd import jacobian
from scipy.optimize import OptimizeResult

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters.concave import (
    flat_of,
    prove_in,
)
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    unboxed,
)
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
)
from surpyval.utils.aliases import canonical_name, family_name, is_own
from surpyval.utils.covariates import coefficient_floor
from surpyval.utils.linalg import finite_svd, fixed_order_dot
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    estimates_only_active,
    forget_no_maximum,
    no_maximum_said,
    reached,
)
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import refuses_other_letters
from surpyval.utils.weights import as_weighted, few_effective_said_later

from .._aliasing import (
    Rows,
    aliased_columns,
    constant_columns,
    dataframe_covariates,
    fit_columns,
    warn_aliased,
)
from .._covariate_link import CovariateLink
from .._fit_skeleton import (
    LOG_MAX,
    MirroredDistributionAttrs,
    SearchVerdict,
    at_known_tail,
    below_floats,
    canonical_order,
    centred_copy,
    check_baseline_support,
    check_fixed_and_init,
    covariate_center,
    drop_nonfinite_covariates,
    finite_start,
    judge_search,
    mark_weighted,
    mirror_distribution,
    natural_information,
    optimise_ph,
    require_finite_fit,
    say_verdict,
    search_derivatives,
    uniform_draws,
    unless_level,
    verdict_limits,
)
from .._likelihood import (
    OWN_FORMS,
    has_own,
    log_window,
    log_window_error,
    regression_neg_ll,
    support_start,
    tail_is_known,
)
from .._log_age import in_range
from .._no_maximum import (
    COVARIATES,
    DISTRIBUTION,
    PENALISED,
    PENALISED_DISTRIBUTION,
    SHARED_OUT,
    UNPENALISED,
    Words,
    baseline_start,
    read_rows,
    refusal_wanted,
    refuse_separated,
    refuse_separated_share,
    shares_reached,
)
from .._robust import note_source_rows
from ..kinds import DISTRIBUTIONAL
from ..regression_data import (
    DataFrameRegressionMixin,
    design_matrix_from_df,
    truncation_window,
)
from . import _by_groups, _concave, _links, _one_shape, _spread_lines
from ._few_looks import fit_at_the_shares, in_units, looks_alone, only_a_limit
from ._no_ceiling import has_no_ceiling

#: The distributions a distributional regression takes: continuous, with
#: a support that does not depend on the parameters, and every parameter
#: on the whole line or positive.
SUPPORTED = (
    "Exponential",
    "Rayleigh",
    "Weibull",
    "Gamma",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Gumbel",
    "GumbelLEV",
    "Logistic",
    "Beta",
    "ExpoWeibull",
    "GeneralizedF",
    "GeneralizedGamma",
    "Gompertz",
    "InverseGaussian",
    "BirnbaumSaunders",
)

#: The advice of a refusal of the parameters at Z = 0.
_ORIGIN_HINT = (
    "Fit with center=True to report the parameters at the covariate means "
    "(model.center) instead, or move the covariates nearer 0."
)

#: The value of each function at (and below) the start of the support.
_AT_SUPPORT_START = {
    "sf": 1.0,
    "ff": 0.0,
    "Hf": 0.0,
    "log_sf": 0.0,
    "log_ff": -np.inf,
}

#: The name of the covariate link a fitted model carries.
LINK_NAME = "Distributional"


def _check_distribution(distribution: Any) -> None:
    """Refuse a distribution the model is not defined for, saying why."""
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    name = getattr(distribution, "name", None)
    if not isinstance(distribution, ParametricFitter):
        raise ValueError(
            "Distributional takes a parametric distribution (Weibull, "
            "LogNormal, Gamma, ...); got {!r}. For a fitted model, pass its "
            "distribution (model.dist).".format(distribution)
        )
    # (a law of the user's own is searched by its own functions, #2360)
    if family_name(distribution) not in SUPPORTED or distribution.discrete:
        raise ValueError(
            "Distributional regression is not available for the {} "
            "distribution: it takes a continuous distribution whose support "
            "does not depend on its parameters, one of {}. For covariates "
            "on {}.".format(
                name,
                ", ".join(SUPPORTED),
                (
                    "lives in whole periods, use DiscreteTimeRegression"
                    if distribution.discrete
                    else "a single effect, use an AFT or PH model (e.g. "
                    f"AFT({name}))"
                ),
            )
        )


def _as_list(value: Any) -> list:
    if isinstance(value, (str, int, np.integer)):
        return [value]
    return list(value)


class DistributionalFitter(
    MirroredDistributionAttrs, DataFrameRegressionMixin
):
    """A regression fitter whose covariates move every parameter of its
    distribution, each through its own link; build one with
    :func:`Distributional`.

    The parameters are the distribution's at the reference row (``Z =
    0``, or the covariate means with ``center=True``), on their natural
    scale, then each parameter's coefficients on its link scale, named
    ``<parameter>_<column>``, with SurPyval's sign (:attr:`signs`): a
    positive coefficient on a scale or location means a shorter life,
    as in the AFT models.
    """

    fitter_kind = "distributional regression fitter"
    name_suffix = "Distributional"

    #: Each parameter's columns of ``Z`` (one integer array per
    #: parameter), set on the fitter a fitted model carries; ``None`` on
    #: a fitter not yet fitted.
    _positions: tuple[npt.NDArray, ...] | None = None
    #: The width of ``Z`` the positions are for.
    _width: int | None = None
    #: Each parameter's link.
    links: tuple[str, ...]
    #: The covariates and links the fitter was built with, the defaults
    #: of its ``fit``.
    _covariates: Mapping[str, Any] | None = None
    _links_given: Mapping[str, str] | None = None

    def __init__(
        self,
        distribution: Any,
        covariates: Mapping[str, Any] | None = None,
        links: Mapping[str, str] | None = None,
    ) -> None:
        self._check_distribution(distribution)
        mirror_distribution(self, distribution)
        self.name = distribution.name + self.name_suffix
        self._covariates = covariates
        self._links_given = links
        self.links = self._resolve_links(links)

    #: The check a distribution passes to be taken; a subclass with its
    #: own distributions replaces it.
    _check_distribution = staticmethod(_check_distribution)

    def _refuse_no_maximum(
        self,
        data: SurpyvalData,
        held: Collection[str],
        names: list[str],
        words: Words = COVARIATES,
    ) -> None:
        """Refuse data proven to have no maximum before the search
        (``regression/_no_maximum.py``): the covariates of a parameter that
        makes every life longer or shorter separate the failures from the
        units still running, or those of a share of the units do. ``held``
        are the parameters and coefficients (of ``names``) not searched."""
        dist = getattr(self.dist, "latency", self.dist)
        # (the lives are not in order of a generalised family's Q)
        # (nor is it known of a law of the user's own)
        known = canonical_name(dist) if is_own(dist) else ""
        effect = set(_links.EFFECT.get(known or "", {})) - {"Q"}
        Z = onp.asarray(data.Z, dtype=float)
        counted = onp.asarray(data._likelihood_counts(), dtype=float) > 0
        start = 0
        for name, cols in zip(self.parameter_names, self._require_positions()):
            called = names[start : start + cols.size]
            start += cols.size
            free = [j for j, coef in enumerate(called) if coef not in held]
            if not free:
                continue
            Zf = Z[:, cols[free]]
            called = [called[j] for j in free]
            rows = read_rows(data, Zf, dist.support)
            more = self._likelier(name, data)
            if more is None and rows.windows and name not in self._shortens:
                # (not known to hold)
                continue
            if more is None:
                # (a failure at 0 says nothing of the units that work)
                rows = rows.kept(~rows.exact | (rows.low > dist.support[0]))
                if name in effect or name in self._shortens:
                    refuse_separated(
                        rows,
                        name not in held,
                        called,
                        words,
                        windows=rows.windows,
                    )
            elif name not in held:
                rows_more, says = more
                says = says & counted
                refuse_separated_share(
                    rows_more[says], Zf[says], called, words
                )

    def _against_the_data(
        self,
        verdict: Any,
        links: tuple[str, ...],
        held: bool,
        data: SurpyvalData,
        params: npt.NDArray,
        names: list[str],
    ) -> Any:
        """``verdict`` on the answer ``params``, with what the data
        themselves show (``._no_ceiling``) of a law of its own with nothing
        ``held``. Where the likelihood has no upper limit, a peak that passed
        its checks is a local one, and a search that arrived at none was on its
        way up a spike, the scale running off to 0 at some of the failures;
        where it has one, no search ran off. ``names`` are the coefficients'.
        """
        if (
            held
            or hasattr(self.dist, "latency")
            or len(links) != 2
            or verdict.maximum not in _ASKED_OF_THE_DATA
        ):
            return verdict
        location, scale = self._require_positions()
        if verdict.no_maximum and np.union1d(location, scale).size > 1:
            # (there, it is only ever shown that there is none)
            return verdict
        slopes = params[len(params) - scale.size :]
        endless = has_no_ceiling(
            self.dist, links, (location, scale), data, slopes
        )
        if endless is None or endless == verdict.no_maximum:
            return verdict
        if not endless:
            return verdict._replace(
                maximum="unverified", runaway=[], baseline=()
            )
        if verdict.maximum == "not proven":
            return verdict._replace(maximum="local maximum")
        return verdict._replace(
            maximum="no finite maximum",
            runaway=names[len(names) - scale.size :],
            baseline=(),
        )

    def _concave(self, data: SurpyvalData, held: dict) -> Any:
        """The coordinates of the parameters not ``held`` in which the
        log-likelihood of ``data`` is concave (:class:`._concave.Concave`),
        or ``None`` where none are known."""
        found = _concave.life_alone(self, data, held)
        if found is None:
            found = _by_groups.coordinates_of(self, data, held)
        return found

    def _own_gap(
        self,
        data: SurpyvalData,
        held: dict,
        params: npt.NDArray,
        log_likelihood: float,
    ) -> float | None:
        """How far below the maximum the fit ``params`` is at most, where it
        is proven to be within 1e-6 in another way than by a concave
        log-likelihood (a Gamma's with few failures); else ``None``."""
        return _concave.gamma_gap(self, data, held, params, log_likelihood)

    def _inside(self, start: npt.NDArray) -> npt.NDArray:
        """The parameters ``start`` given to start from, with any at an end of
        its range that the search does not reach moved off it."""
        return start

    def _at_an_end(
        self,
        fun: Any,
        verdict: Any,
        data: SurpyvalData,
        held: dict,
        space: Any,
    ) -> Any:
        """The verdict on the best fit with a parameter at an end of its range
        that the model can take, where that is as likely as the one that the
        search made ``verdict`` of; ``None`` for none."""
        return None

    def _share_alone(
        self, data: SurpyvalData, held: dict, at: npt.NDArray
    ) -> Any:
        """The maximum of a cure model without covariates, where that is
        proven (:func:`._by_univariate.share_alone`)."""
        return None

    def _start(
        self,
        data: SurpyvalData,
        refuse: bool,
        held: dict,
        penalised: bool = False,
    ) -> npt.NDArray:
        """The parameters without covariates, to start from
        (``baseline_start``), some of them ``held``."""
        words = PENALISED_DISTRIBUTION if penalised else DISTRIBUTION
        if hasattr(self.dist, "latency"):
            words = PENALISED if penalised else COVARIATES
            with by_a_search():
                start = self.dist._fit_from_surpyval_data(data, held, words)
        else:
            start = baseline_start(self.dist, data, refuse, held, words)
        return start.params

    #: The parameters beside the latency's a rise of which makes every life
    #: shorter (longer) while a failure at a known age can fall.
    _shortens: tuple[str, ...] = ()

    def _likelier(
        self, name: str, data: SurpyvalData
    ) -> tuple[npt.NDArray, npt.NDArray] | None:
        """Which rows are the likelier the larger the share of the units
        ``name`` is, whatever the other parameters, and which rows it changes
        at all, the likelihood of the others of them falling with it;
        ``None`` where ``name`` is no such share."""
        return None

    def _other_starts(
        self, data: SurpyvalData, held: dict, space: Any, x: npt.NDArray
    ) -> list[npt.NDArray]:
        """Other starts of the search, given its answer ``x``, for a fit whose
        log-likelihood is known to have several peaks."""
        return []

    def _likelier_limit(
        self, data: SurpyvalData, space: Any, res: Any
    ) -> list[int]:
        """The coefficients (by number) that run off where a limit of the
        family is likelier than ``res``, the answer of a search that did not
        arrive: no maximum is known then. Empty where no limit is."""
        return []

    def _say_higher(self, higher: "_Higher") -> None:
        """The warning of a fit at a peak that the likelihood is above
        elsewhere."""
        from surpyval.utils.no_maximum import warn_local_maximum

        rise, there = higher.rise, higher.params
        if higher.vanishing:
            warn_local_maximum(
                f"the log-likelihood is higher by about {rise:.3g} at "
                "parameters with which the spread all but vanishes at some "
                "failures",
                "That is seldom what is meant, and the estimates are those of "
                "the ordinary peak",
                "keep them, or give the spread fewer covariates "
                "(`maximum_check()` gives the other parameters)",
            )
        elif there is not None and np.all(np.isfinite(there)):
            init = ", ".join(f"{v:.6g}" for v in there)
            warn_local_maximum(
                "the likelihood has another peak, higher by about "
                f"{rise:.3g} in log-likelihood",
                "The estimates, their standard errors and their bounds are of "
                "the lower one, where the search ended",
                f"fit it again with init=[{init}] and compare the two",
            )
        else:
            warn_local_maximum(
                "from other starts the search reaches a likelihood higher by "
                f"{rise:.3g}, with no maximum found there",
                "The estimates are those of the peak inside",
                "try another `init`, look at units at more ages, or leave "
                "covariates out",
            )

    def _shapes(self, data: SurpyvalData, held: dict) -> Any:
        """The fit as a function of its latency's shape
        (:class:`._one_shape.Shapes`), or ``None`` where that says nothing of
        the maximum."""
        return None

    def _refuse_after_search(
        self,
        data: SurpyvalData,
        held: dict,
        params: npt.NDArray,
        Z: npt.NDArray,
    ) -> bool:
        """Refuse data proven to have no maximum by a proof that starts from
        the free ``params`` at which the search ended. ``Z`` are the
        covariates as given (those of ``data`` are measured from their
        means). Where nothing is refused, whether the proof found a tie:
        whether there is a maximum is then a matter of rounding."""
        return False

    def _say_verdict(self, verdict: Any, values: dict, data: Any) -> None:
        """The one warning of a search that did not end at a verified
        maximum, for the ``data`` fitted."""
        say_verdict(verdict, dist=self.dist.name, values=values, data=data)

    def _model_class(self) -> Any:
        """The class of the model a fit returns."""
        from .model import DistributionalRegressionModel

        return DistributionalRegressionModel

    def __reduce__(self) -> Any:
        return (
            _rebuild_fitter,
            (self.dist, self.__getstate__(), type(self)),
        )

    def __getstate__(self) -> dict:
        return {
            "_positions": self._positions,
            "_width": self._width,
            "links": self.links,
            "_covariates": self._covariates,
            "_links_given": self._links_given,
        }

    # -- the specification ------------------------------------------------

    @property
    def signs(self) -> tuple[float, ...]:
        """The sign ``s_k`` of each parameter's coefficients,
        ``g_k(theta_k(z)) = g_k(theta_k) + s_k x_k' b_k``: -1 for a
        parameter whose increase makes lives longer (a scale, a location),
        so that a positive coefficient always means a shorter life, as in
        SurPyval's AFT models; +1 otherwise (a rate, or a shape or spread
        with no direction of its own). See :func:`._links.sign`."""
        return tuple(
            _links.sign(family_name(self.dist), name)
            for name in self.parameter_names
        )

    def _resolve_links(
        self, links: Mapping[str, str] | None
    ) -> tuple[str, ...]:
        links = dict(links or {})
        unknown = [k for k in links if k not in self.param_map]
        if unknown:
            raise ValueError(
                "Unknown parameter(s) {} in `links`; the {} distribution's "
                "parameters are {}.".format(
                    unknown, self.dist.name, list(self.parameter_names)
                )
            )
        out = []
        for name, bounds in zip(self.parameter_names, self.bounds):
            chosen = links.get(name, _links.default_link(bounds))
            allowed = _links.allowed_links(bounds)
            if chosen not in allowed:
                raise ValueError(
                    "links[{!r}] = {!r} is not available: {} has bounds {}, "
                    "and the link's inverse must stay inside them. Use one "
                    "of {}.".format(name, chosen, name, bounds, list(allowed))
                )
            out.append(chosen)
        return tuple(out)

    def _resolve_covariates(
        self,
        covariates: Mapping[str, Any] | None,
        p: int,
        names: list[str] | None,
    ) -> tuple[npt.NDArray, ...]:
        """Each parameter's columns of ``Z`` (``p`` of them, named
        ``names`` where the fit has names): every column on every
        parameter where ``covariates`` is ``None``; else the named
        parameters' columns, and none for the others."""
        if covariates is None:
            return tuple(np.arange(p) for _ in self.parameter_names)
        if not isinstance(covariates, Mapping):
            raise ValueError(
                "`covariates` is a dict from parameter name to its "
                "columns, e.g. {{'beta': [0]}}; got {!r}.".format(covariates)
            )
        unknown = [k for k in covariates if k not in self.param_map]
        if unknown:
            raise ValueError(
                "Unknown parameter(s) {} in `covariates`; the {} "
                "distribution's parameters are {}.".format(
                    unknown, self.dist.name, list(self.parameter_names)
                )
            )
        out = []
        for name in self.parameter_names:
            cols = []
            for col in _as_list(covariates.get(name, [])):
                if isinstance(col, str):
                    if names is None or col not in names:
                        raise ValueError(
                            "covariates[{!r}] names the column {!r}, but "
                            "the covariates have {}. Name columns with "
                            "fit_from_df (Z_cols) or a DataFrame Z; with an "
                            "array Z, give column numbers.".format(
                                name,
                                col,
                                (
                                    f"the columns {names}"
                                    if names is not None
                                    else "no column names"
                                ),
                            )
                        )
                    cols.append(names.index(col))
                elif isinstance(col, (int, np.integer)) and not isinstance(
                    col, bool
                ):
                    if not 0 <= int(col) < p:
                        raise ValueError(
                            "covariates[{!r}] has column {}, but Z has {} "
                            "column(s) (0 to {}).".format(name, col, p, p - 1)
                        )
                    cols.append(int(col))
                else:
                    raise ValueError(
                        "covariates[{!r}] holds {!r}: give column numbers "
                        "or column names.".format(name, col)
                    )
            if len(set(cols)) != len(cols):
                raise ValueError(
                    "covariates[{!r}] names a column more than once: "
                    "{}.".format(name, cols)
                )
            out.append(np.array(sorted(cols), dtype=int))
        return tuple(out)

    def _coefficient_names(self, names: list[str] | None) -> list[str]:
        """``<parameter>_<column>`` for every coefficient, parameter by
        parameter, the column by its name or ``coef_j``."""
        positions = self._require_positions()
        out = []
        for name, cols in zip(self.parameter_names, positions):
            for j in cols.tolist():
                col = (
                    names[j]
                    if names is not None and j < len(names)
                    else f"coef_{j}"
                )
                out.append(f"{name}_{col}")
        return out

    def _require_positions(self) -> tuple[npt.NDArray, ...]:
        if self._positions is None:
            raise ValueError(
                "This fitter has not been fitted: its functions take a "
                "fitted model's parameters. Call fit first and use the "
                "model's functions (model.sf(x, Z), ...)."
            )
        return self._positions

    def _bound(
        self,
        positions: tuple[npt.NDArray, ...],
        width: int,
        links: tuple[str, ...],
    ) -> DistributionalFitter:
        """A copy of this fitter for the model fitted with ``positions``
        (its ``fit`` refits with the same columns, as the bootstrap
        does)."""
        out = type(self).__new__(type(self))
        mirror_distribution(out, self.dist)
        out.name = self.name
        out.links = links
        out._links_given = dict(zip(self.parameter_names, links))
        out._positions = tuple(np.asarray(p, dtype=int) for p in positions)
        out._width = int(width)
        out._covariates = {
            name: cols.tolist()
            for name, cols in zip(self.parameter_names, out._positions)
        }
        return out

    # -- the model's functions ----------------------------------------------

    def _dist_params_at(self, Z: Numeric, params: Any) -> list:
        """The distribution's parameters at each row of ``Z`` (each an
        array with one value per row) for the model's ``params``."""
        positions = self._require_positions()
        Z_arr: Any = np.atleast_2d(np.asarray(Z, dtype=float))
        k = self.k_dist
        out = []
        start = k
        signs = self.signs
        for i, (cols, name) in enumerate(zip(positions, self.links)):
            base = params[i]
            m = cols.size
            if m == 0:
                out.append(base * np.ones(Z_arr.shape[0]))
                continue
            coefs = np.array(list(params[start : start + m]))
            start += m
            # Each row's sum in a fixed order (``fixed_order_dot``), so
            # that permuting the rows permutes the result exactly: a BLAS
            # product sums a row by where it sits (on Linux x86-64).
            shift = fixed_order_dot(Z_arr[:, cols], coefs)
            out.append(_links.move(name, base, signs[i] * shift))
        return out

    def _call(self, fn: str, x: Numeric, Z: Numeric, params: tuple) -> Any:
        dist_params = self._dist_params_at(Z, params)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        start = _AT_SUPPORT_START.get(fn)
        lower = float(self.support[0])
        if start is not None and np.isfinite(lower):
            at = x <= lower
            if np.any(at):
                # At or below the start of the support (a left truncation
                # at 0, the usual "no truncation"), the value is known
                # exactly; the distribution's formula there (0 ** beta)
                # has nan second derivatives, which took the exact
                # information and the verdict with them.
                inside = np.where(at, lower + 1.0, x)
                value = getattr(self.dist, fn)(inside, *dist_params)
                return np.where(at, start, value)
        return getattr(self.dist, fn)(x, *dist_params)

    def sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """Survival function at ``x`` for covariates ``Z``: the
        distribution's at each row's parameters. ``params`` are a fitted
        model's (``model.params``)."""
        return self._call("sf", x, Z, params)

    def ff(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """Failure function; as :meth:`sf`."""
        return self._call("ff", x, Z, params)

    def df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """Density; as :meth:`sf`."""
        return self._call("df", x, Z, params)

    def hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """Hazard rate; as :meth:`sf`."""
        return self._call("hf", x, Z, params)

    def Hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """Cumulative hazard; as :meth:`sf`."""
        return self._call("Hf", x, Z, params)

    def log_sf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return self._call("log_sf", x, Z, params)

    def log_ff(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return self._call("log_ff", x, Z, params)

    def log_df(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return self._call("log_df", x, Z, params)

    def _log_window(
        self,
        low: npt.NDArray,
        high: npt.NDArray,
        Z: npt.NDArray,
        *params: Boxable,
    ) -> Boxable:
        """The log probability of failing in each window ``(low, high]``
        (``_likelihood.log_window``). A distribution of units that may
        never fail, or fail at 0, takes it from its latency's
        (``window_from_latency``): a difference of its own functions has
        lost digits that the latency's still has, to the share or to the
        jump at 0."""
        at = self._dist_params_at(Z, params)
        from_latency = getattr(self.dist, "window_from_latency", None)
        functions = self._latency_at_rows(at)
        alone = log_window(low, high, functions, support_start(self))
        if from_latency is None:
            return alone
        return from_latency(alone, low, high, *at)

    def _log_window_error(
        self,
        low: npt.NDArray,
        high: npt.NDArray,
        Z: npt.NDArray,
        *params: float,
    ) -> npt.NDArray:
        """How far off :meth:`_log_window` can be by rounding: as far as the
        latency's window is, or less."""
        at = self._dist_params_at(Z, params)
        functions = self._latency_at_rows(at)
        off = log_window_error(low, high, functions, support_start(self))
        dist = getattr(self.dist, "latency", self.dist)
        fits = in_range(str(dist.name), low, [], at)
        fits &= in_range(str(dist.name), high, [], at)
        return np.where(fits, off, np.inf)

    def _latency_at_rows(self, at: Any) -> Any:
        """The functions, by name and at the rows asked, of the
        distribution that :meth:`_log_window` is worked out with: the
        latency's of units that may never fail or fail at 0, else its
        own. ``at`` is its parameters at every row."""
        own = getattr(self.dist, "window_from_latency", None) is None
        dist = self.dist if own else self.dist.latency
        given = at[: len(dist.parameter_names)]

        def named(name: str) -> Any:
            if name in OWN_FORMS:
                if not has_own(dist, OWN_FORMS[name]):
                    raise AttributeError(name)
                name = OWN_FORMS[name]
            fn = getattr(dist, name)
            return lambda x, rows: fn(x, *[p[rows] for p in given])

        return named

    def neg_ll(self, data: SurpyvalData, *params: Boxable) -> Boxable:
        """The negative log-likelihood of ``data`` (with covariates) at
        ``params``."""
        return regression_neg_ll(self, data, *params)

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        *params: float,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``size`` draws at each covariate row of ``Z``, row by row, and
        the row each was drawn at: the distribution's quantile function at
        uniform draws, with each row's parameters."""
        from surpyval.utils.rng import as_generator

        Z_arr = np.atleast_2d(np.asarray(Z, dtype=float))
        rng = None if random_state is None else as_generator(random_state)
        x, Z_out = [], []
        for row in Z_arr:
            dist_params = [
                float(np.ravel(v)[0])
                for v in self._dist_params_at(row, params)
            ]
            U = uniform_draws(size, rng)
            x.append(np.asarray(self.dist.qf(U, *dist_params), dtype=float))
            Z_out.append(np.tile(row, (size, 1)))
        return np.concatenate(x), np.vstack(Z_out)

    # -- fitting -----------------------------------------------------------

    @penalty_argument("_fit_penalised")
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        covariates: Mapping[str, Any] | None = None,
        links: Mapping[str, str] | None = None,
        w: npt.ArrayLike | float | None = None,
    ) -> Any:
        """
        Fit by maximum likelihood, with every censoring, truncation and
        count of SurPyval's data model, and optionally sampling,
        propensity or censoring weights ``w``.

        Parameters
        ----------
        x : array_like
            The times (an ``(N, 2)`` array of ``[lower, upper]`` for
            interval censored rows).
        Z : array_like or DataFrame
            The covariates, one row per observation (a 1-D array is one
            covariate). Rows with a missing or infinite covariate are
            dropped, with a warning.
        c, n, t, tl, tr : array_like, optional
            Censoring (0 observed, 1 right, -1 left, 2 interval), counts
            and truncation, as for every fit.
        init : array_like, optional
            Initial values, in the order of the model's ``params``.
        fixed : dict, optional
            Parameters to hold, by name: a coefficient held at 0 leaves
            its column out of that parameter.
        center : bool, optional
            ``False`` (the default) reports the distribution's parameters
            at ``Z = 0``; ``True`` at the covariate means
            (``model.center``).
        covariates : dict, optional
            Each parameter's columns of ``Z``, by number (or by name, for
            a DataFrame ``Z``): ``{"alpha": [0, 1], "beta": [0]}``. A
            parameter not named has none (its intercept only). Default:
            every column on every parameter.
        links : dict, optional
            A link per parameter, by name (``{"mu": "log"}``). The
            defaults are identity for a parameter on the whole line and
            log for a positive one; an identity link on a positive
            parameter is refused.
        w : array_like or float, optional
            Sampling, propensity or censoring weights, one positive
            finite weight per row (or one for every row), beside the
            counts ``n``. The estimates maximise the weighted
            log-likelihood (each row's term multiplied by ``n * w``) and
            the covariance is always the robust (sandwich) one; the
            likelihood-ratio bounds and test and the information criteria
            are refused; the bootstrap bounds resample the units with
            their weights. See "Weighted Data" in the user guide.

        Returns
        -------
        DistributionalRegressionModel

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> model.parameter_names
        ['alpha', 'beta', 'alpha_coef_0', 'beta_coef_0']
        """
        if covariates is None:
            covariates = self._covariates
        fitter_links = self._links_given if links is None else links
        link_names = self._resolve_links(fitter_links)
        t = truncation_window(x, t, tl, tr)
        data = SurpyvalData(x, c, n, t, group_and_sort=False, w=w)
        Z_in = Z if hasattr(Z, "ndim") else np.asarray(Z)
        if getattr(Z_in, "ndim", 2) == 1:
            Z = np.asarray(Z_in).reshape(-1, 1)
        rows_given, Z_given = len(data), Z
        data, Z = drop_nonfinite_covariates(data, Z)
        order = canonical_order(data, Z)
        if np.any(order != np.arange(order.size)):
            data, Z = data[order], Z[order]
        data.add_covariates(Z)
        # So robust_covariance(cluster=...) matches each label to its row
        note_source_rows(data, rows_given, Z_given, order)
        check_baseline_support(self, data)

        Z_data = np.asarray(data.Z, dtype=float)
        p = Z_data.shape[1]
        names = fit_columns()
        positions = self._resolve_covariates(covariates, p, names)
        bound = self._bound(positions, p, link_names)
        coef_names = bound._coefficient_names(names)
        K = self.k_dist
        all_names = [*self.parameter_names, *coef_names]
        param_map = {name: i for i, name in enumerate(all_names)}
        fixed = {} if fixed is None else dict(fixed)
        check_fixed_and_init(fixed, init, param_map)

        # Each coefficient's column, and its parameter
        column_of = np.concatenate([np.asarray(c, int) for c in positions])
        aliased = _alias(
            Z_data,
            data.n,
            positions,
            coef_names,
            fixed,
            column_of,
            # (with center=True a value is held at the covariates' means,
            # about which a constant column is one of zeros)
            np.array(
                [n in fixed and not center for n in self.parameter_names]
            ),
        )
        held = {**fixed, **{coef_names[j]: 0.0 for j in aliased}}

        refuse = refusal_wanted()
        if refuse:
            bound._refuse_no_maximum(data, held, coef_names)
            _by_groups.refuse(bound, data, held)

        center_vec = covariate_center(Z_data, data.n) if p else np.zeros(0)
        fixed_intercept = any(
            name in fixed and positions[k].size
            for k, name in enumerate(self.parameter_names)
        )
        if not center and fixed_intercept:
            # A parameter held at Z = 0 is not at the means: fit there.
            center_vec = np.zeros(p)
        if p and not np.all(np.isfinite(center_vec)):
            center_vec = np.zeros(p)
        moves = bool(p) and bool(np.any(center_vec))
        data_c = centred_copy(data, center_vec) if moves else data

        space = _SearchSpace(
            all_names, held, K, link_names, positions, center_vec, bound.signs
        )
        free, positions_free = space.free, space.positions_free

        def fun(tv: Any) -> Any:
            return bound.neg_ll(data_c, *space.to_natural(tv))

        def default_init() -> npt.NDArray:
            # The model warns of few effective units itself, once.
            with few_effective_said_later():
                base = self._start(data, refuse, held)
            return space.start(base)

        user_init = init is not None and len(np.atleast_1d(init)) > 0
        with np.errstate(all="ignore"):
            if user_init:
                nat = space.with_held(bound._inside(np.atleast_1d(init)))
                if moves and not center:
                    nat = np.asarray(space.shift(nat, 1.0), dtype=float)
                init_t = space.to_search(nat)
            else:
                init_t = default_init()
        init_t = finite_start(fun, init_t, default_init if user_init else None)

        coef_free = [
            (positions_free[K + j], j)
            for j in range(len(coef_names))
            if K + j in positions_free
        ]
        floor = coefficient_floor(
            len(init_t),
            [(pos, int(column_of[j])) for pos, j in coef_free],
            Z_data,
        )
        floor = _in_own_units(floor, space, init_t, coef_free, positions)
        baseline = [
            (positions_free[i], all_names[i])
            for i in range(K)
            if i in positions_free
        ]
        n_obs = float(np.sum(data.n))
        with np.errstate(all="ignore"):
            res = optimise_ph(fun, init_t, quiet=True, floor=floor)
            at_an_end = None
            if estimates_only_active():
                # (before the search is judged, which takes far longer)
                reach = SearchVerdict(res, reached(False), None, [])
                at_an_end = bound._at_an_end(fun, reach, data_c, held, space)
            verdict = at_an_end or judge_search(
                fun,
                res,
                coef_free,
                init_t,
                n_obs,
                floor=floor,
                one_sided=(),
                baseline=baseline,
            )
            if verdict.maximum not in PASSED_CHECKS:
                verdict = _unless_climbed(fun, verdict, floor)
            if verdict.maximum in PASSED_CHECKS and at_an_end is None:
                verdict = _joint_run_off(
                    fun, verdict, floor, coef_free, baseline
                )
            verdict, higher = (
                (at_an_end, None)
                if at_an_end
                else _settle(
                    bound,
                    fun,
                    verdict,
                    (data, data_c, Z_data),
                    held,
                    space,
                    refuse,
                    default_init if user_init else None,
                    lambda res, at: judge_search(
                        fun,
                        res,
                        coef_free,
                        at,
                        n_obs,
                        floor=floor,
                        one_sided=(),
                        baseline=baseline,
                    ),
                )
            )
        if verdict.runaway:
            # Named, not numbered: a coefficient per column per parameter
            verdict = verdict._replace(
                runaway=cast(
                    "list[int]", [coef_names[j] for j in verdict.runaway]
                )
            )
        res = verdict.res
        require_finite_fit(float(res.fun))
        with np.errstate(all="ignore"):
            params_c = np.asarray(space.to_natural(res.x), dtype=float)
        verdict = at_known_tail(verdict, bound, data_c, params_c)
        settled = bound._against_the_data(
            verdict, link_names, bool(held), data, params_c, coef_names
        )
        endless = settled.maximum == "local maximum" != verdict.maximum
        verdict = settled

        fit_centring = None
        model_center = np.zeros(p)
        if moves and center:
            params = params_c
            model_center = np.array(center_vec, dtype=float)
        elif moves:
            with np.errstate(all="ignore"):
                params = np.asarray(space.shift(params_c, -1.0), dtype=float)
            _check_origin(params, params_c, self, link_names, center_vec)
            J = np.asarray(
                jacobian(lambda v: space.shift(v, -1.0))(params_c),
                dtype=float,
            )
            fit_centring = (params_c, center_vec, J)
        else:
            params = params_c

        model = _assemble(
            bound,
            params,
            res,
            fixed,
            held,
            coef_names,
            aliased,
            data,
            model_center,
            fit_centring,
        )
        mark_weighted(model, data)
        forget_no_maximum()
        self._say_verdict(
            verdict, dict(zip(self.parameter_names, model.params)), data
        )
        model._no_maximum_said = no_maximum_said()
        if higher is not None:
            there = higher.params
            if there is not None and moves and not center:
                with np.errstate(all="ignore"):
                    there = np.asarray(space.shift(there, -1.0), dtype=float)
            rise = as_weighted(higher.rise, data.n, data.w)
            bound._say_higher(higher._replace(rise=rise, params=there))
        model.maximum = verdict.maximum
        model._no_highest_point = endless
        model.maximum_gap = as_weighted(verdict.gap, data.n, data.w)
        # What ran off, at its limit, for a bootstrap (#1684)
        # A covariate coefficient's linear predictor acts on its own
        # parameter: that baseline parameter is the one the origin moves
        base = list(self.parameter_names)
        k_dist = len(base)
        all_names = list(model.parameter_names)

        def acted_on(named: list) -> set:
            return {
                k
                for k, name in enumerate(base)
                for i in named
                if str(all_names[i]).startswith(f"{name}_")
            }

        model._runaway = verdict_limits(
            verdict,
            model.params,
            {name: k for k, name in enumerate(base)},
            all_names,
            is_coefficient=lambda i: i >= k_dist,
            moved=acted_on,
        )

        if not verdict.no_maximum and verdict.derivatives is not None:
            H_p = natural_information(
                verdict.derivatives,
                lambda u: space.to_natural(u)[np.array(free, dtype=int)],
                res.x,
            )
            if H_p is not None:
                at = params_c if (moves and not center) else params
                point_center = center_vec if moves else None
                model._information = (
                    model._covariance_point(at, point_center),
                    H_p,
                )
        return model

    fit_penalised = penalised_entry(
        "_fit_penalised",
        "call fit(..., penalizer=...); its default was penalizer=0.1",
    )

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def _fit_penalised(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        penalizer: Any = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        tol: float = 1e-10,
        w: npt.ArrayLike | float | None = None,
        covariates: Mapping[str, Any] | None = None,
        links: Mapping[str, str] | None = None,
    ) -> Any:
        """
        Fit with a ridge, lasso or elastic-net penalty on the covariate
        coefficients of every parameter (the intercepts, the
        distribution's parameters at ``Z = 0``, are not penalised).

        The objective is ``WeibullPH.fit_penalised``'s: the negative
        log-likelihood over ``N`` (the sum of ``n``) plus
        :math:`\\sum_j \\lambda_j ((1 - a) b_j^2 / 2 + a |b_j|)` over the
        coefficients of the covariates divided by their standard
        deviations (``standardise=True``). With covariates on the scale
        alone and its log link, a Weibull's fit is ``WeibullAFT``'s
        penalised fit, coefficient for coefficient (the scale's
        coefficients take the AFT sign, ``model.coefficient_signs``). The
        model has no covariance, standard errors, bounds or tests (they
        raise an error that says why).

        Parameters
        ----------
        x, Z, c, n, t, tl, tr, covariates, links
            As for :meth:`fit`.
        penalizer : float, array_like or dict, optional
            One value for every coefficient; one per column of ``Z`` (that
            column's coefficient on every parameter); or one per
            parameter, a dict ``{"beta": 0.5}`` whose values are one value
            or one per column that parameter takes. A parameter the dict
            does not name is not penalised. Default 0.1.
        l1_ratio : float, optional
            From 0 (ridge, the default) to 1 (lasso).
        standardise : bool, optional
            Penalise the coefficients of the standardised covariates
            (default ``True``).
        tol : float, optional
            The optimality tolerance on the gradient of the objective.
        w : array_like, optional
            Not taken yet: weights are refused.

        Returns
        -------
        DistributionalRegressionModel
            The fitted model, with ``penalty`` holding one entry per
            coefficient, in the order of the coefficients in ``params``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(300, 3))
        >>> x = 10 * np.exp(-0.5 * Z[:, 0]) * rng.weibull(1.5, 300)
        >>> model = WeibullDistributional.fit(
        ...     x, Z, penalizer={"alpha": 0.02, "beta": 0.2}, l1_ratio=1
        ... )
        >>> model.params[2:].round(3)
        array([ 0.496, -0.014,  0.009,  0.   ,  0.   ,  0.   ])
        """
        from .._penalised import (
            PenalisedObjective,
            penalised_fit,
            refuse_weights,
        )

        refuse_weights(w)
        if covariates is None:
            covariates = self._covariates
        fitter_links = self._links_given if links is None else links
        link_names = self._resolve_links(fitter_links)
        t = truncation_window(x, t, tl, tr)
        data = SurpyvalData(x, c, n, t, group_and_sort=False)
        Z_in = Z if hasattr(Z, "ndim") else np.asarray(Z)
        if getattr(Z_in, "ndim", 2) == 1:
            Z = np.asarray(Z_in).reshape(-1, 1)
        data, Z = drop_nonfinite_covariates(data, Z)
        order = canonical_order(data, Z)
        if np.any(order != np.arange(order.size)):
            data, Z = data[order], Z[order]
        data.add_covariates(Z)
        check_baseline_support(self, data)

        Z_data = np.asarray(data.Z, dtype=float)
        p = Z_data.shape[1]
        names = fit_columns()
        positions = self._resolve_covariates(covariates, p, names)
        bound = self._bound(positions, p, link_names)
        coef_names = bound._coefficient_names(names)
        K = self.k_dist
        all_names = [*self.parameter_names, *coef_names]
        column_of = np.concatenate(
            [np.zeros(0, int), *[np.asarray(c, int) for c in positions]]
        )
        if column_of.size == 0:
            raise ValueError(
                "A penalised fit needs at least one coefficient: no "
                "parameter takes a covariate (`covariates`). Fit the "
                "distribution alone, or give a parameter its columns."
            )
        pen = _coefficient_penalizer(
            penalizer, positions, self.parameter_names, p
        )
        if refusal_wanted():
            held = {coef for coef, size in zip(coef_names, pen) if size != 0}
            bound._refuse_no_maximum(data, held, coef_names, UNPENALISED)
        # One column per coefficient (its covariate), so each coefficient
        # is standardised by its own column's spread.
        Z_coef = Z_data[:, column_of]
        space = _SearchSpace(
            all_names, {}, K, link_names, positions, np.zeros(p), bound.signs
        )
        w_rows = np.asarray(data.n, dtype=float)

        def build(scale: npt.NDArray, N: float) -> PenalisedObjective:
            col_scale = np.ones(p)
            col_scale[column_of] = scale
            from .._penalised_fit import intervals_from_the_support

            scaled = intervals_from_the_support(self, data)
            scaled.add_covariates(Z_data / col_scale)

            def objective(tv: Any) -> Any:
                return bound.neg_ll(scaled, *space.to_natural(tv)) / N

            from autograd import grad as ag_grad
            from autograd import hessian as ag_hessian

            gradient = ag_grad(objective)
            curvature = ag_hessian(objective)
            with np.errstate(all="ignore"):
                base = self._start(data, refusal_wanted(), {}, True)
            return PenalisedObjective(
                lambda tv: float(objective(np.asarray(tv))),
                lambda tv: onp.asarray(gradient(np.asarray(tv)), dtype=float),
                lambda tv: onp.asarray(curvature(np.asarray(tv)), dtype=float),
                onp.asarray(space.start(base), dtype=float),
            )

        fit = penalised_fit(
            build,
            Z_coef,
            w_rows,
            onp.arange(K, K + column_of.size),
            pen,
            l1_ratio,
            standardise,
            tol,
        )
        res = fit.result
        with np.errstate(all="ignore"):
            params = onp.asarray(space.to_natural(res.x), dtype=float)
        params[K:] = fit.coefficients
        with np.errstate(all="ignore"):
            neg_ll = float(bound.neg_ll(data, *params))
        if not onp.isfinite(neg_ll):
            raise ValueError(
                "The penalised fit did not reach a finite likelihood; check "
                "the data, or use a larger `penalizer`."
            )
        model = _assemble(
            bound,
            params,
            OptimizeResult(x=res.x, fun=neg_ll, success=res.verified),
            {},
            {},
            coef_names,
            [],
            data,
            np.zeros(p),
            None,
        )
        model.penalty = fit.penalty
        reason = below_floats(bound, data, params)
        passed = res.verified and reason is None
        model.maximum = reached(passed)
        if not passed:
            from surpyval.utils.no_maximum import warn_unverified

            warn_unverified("The penalised fit", reason)
        return model

    @refuses_other_letters()
    def fit_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        formula: str | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        covariates: Mapping[str, Any] | None = None,
        formulas: Mapping[str, str] | None = None,
        links: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Fit from a pandas DataFrame, with the columns named.

        The covariates are given one of three ways: ``Z_cols`` (with
        ``covariates`` choosing each parameter's columns by name, default
        every column on every parameter); ``formula``, one formula on
        every parameter; or ``formulas``, a formula per parameter
        (``{"alpha": "load + temp", "beta": "load"}``; a parameter not
        named has its intercept only). The other arguments are those of
        :meth:`fit` and of every regression's ``fit_from_df``.

        Returns
        -------
        DistributionalRegressionModel
            The fitted model, which predicts from a DataFrame with the
            same columns.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> df = pd.DataFrame({"hours": x, "load": load})
        >>> model = WeibullDistributional.fit_from_df(
        ...     df, x_col="hours", formulas={"beta": "load"}
        ... )
        >>> model.parameter_names
        ['alpha', 'beta', 'beta_load']
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        if formulas is not None:
            if formula is not None or Z_cols is not None:
                raise ValueError(
                    "Give `formulas` (a formula per parameter) alone, not "
                    "with `formula` or `Z_cols`."
                )
            if covariates is not None:
                raise ValueError(
                    "`formulas` chooses each parameter's covariates; "
                    "`covariates` is for `Z_cols`. Give one of them."
                )
            formula, covariates = self._union_formula(df, formulas)
        elif covariates is not None and Z_cols is None:
            raise ValueError(
                "`covariates` chooses among the `Z_cols`; with a formula, "
                "give a formula per parameter with `formulas`."
            )
        target = self
        if covariates is not None or links is not None:
            target = type(self)(
                self.dist,
                covariates if covariates is not None else self._covariates,
                links if links is not None else self._links_given,
            )
        return DataFrameRegressionMixin.fit_from_df(
            target,
            df,
            x_col=x_col,
            Z_cols=Z_cols,
            c_col=c_col,
            n_col=n_col,
            tl_col=tl_col,
            tr_col=tr_col,
            xl_col=xl_col,
            xr_col=xr_col,
            formula=formula,
            init=init,
            fixed=fixed,
            center=center,
            **kwargs,
        )

    #: What ``fit_bayes`` hands to ``fit`` beside the data and ``fixed``.
    _bayes_fit_options = ("covariates", "links")

    @refuses_other_letters()
    @accepts_surpyval_data
    def fit_bayes(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        *,
        priors: Any = None,
        fixed: dict[str, float] | None = None,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """
        Fit the regression by Bayes' rule: priors on the distribution's
        parameters at the reference row and on every coefficient, times
        the likelihood ``fit`` uses, approximated by a normal at the
        posterior's peak (the Laplace engine, checked against the exact
        posterior by importance sampling; ``importance=True`` reweights
        its draws towards it). For the exact posterior, sample it with
        PyMC through ``surpyval.pymc``.

        The priors SurPyval chooses for parameters given none, each
        listed on the result (``default_priors``) and in its summary:

        - a coefficient on a log, logit, probit or complementary log-log
          link: ``Normal(0, 2.5 / sd)``, ``sd`` its covariate's standard
          deviation in the data (a change of 2.5 on the link's scale for
          one standard deviation of the covariate), the same whatever
          the covariate's unit and the unit of time;
        - a coefficient on the identity link of a parameter that is a
          time (the location ``mu`` of a Normal, Gumbel, GumbelLEV or
          Logistic): ``Normal(0, 2.5 s / sd)``, ``s`` the standard
          deviation of the data's times, so that it means the same in
          hours as in days; of a Gompertz's ``shape`` (one over a time),
          ``Normal(0, 2.5 / (s sd))``; of any other parameter (a
          location of log time, a shape with no unit), ``Normal(0, 2.5 /
          sd)``;
        - the distribution's own parameters at the reference row: flat
          on their unconstrained scales (the log of a positive
          parameter), allowed where the data determine them;
        - a zero-inflated model's ``f0`` (the probability of a failure
          at time 0 at the reference row): uniform on (0, 1);
        - a promotion-time cure model's ``theta`` (the ceiling of the
          cumulative hazard at the reference row): Exponential with rate
          1, under which the cure fraction ``exp(-theta)`` is uniform on
          (0, 1). It cannot be flat on its log scale
          (``prior.flat()``, refused): the model holds the model with no
          cure as ``theta`` goes to infinity, where the likelihood tends
          to a positive constant, so such a posterior has no finite
          mass.

        Every parameter is searched and drawn on its unconstrained scale
        and every link keeps its parameter in range, so no draw is
        outside the model and a credible interval of a probability stays
        inside (0, 1). Where the posterior is far from normal (a
        probability next to 0 or 1, a cure fraction that short follow-up
        hardly fixes, few failures for the number of coefficients) the
        approximation's own check says so: with a Pareto k above 0.7 the
        fit refuses, saying what to do; between 0.5 and 0.7 it is
        returned flagged "poor", which ``importance=True`` corrects. A
        cure model warns where follow-up was not shown to be long
        enough to identify the cure fraction (Maller and Zhou's check).

        Parameters
        ----------
        x, Z, c, n, t, tl, tr, fixed
            The data and fixed parameters, as for ``fit``.
        priors : dict, joint prior or list, optional
            A prior for each parameter it names: the distribution's
            (``alpha``, ``beta`` for a Weibull) and the coefficients by
            name (``alpha_coef_0``, ``beta_coef_0``).
        importance : bool, optional
            Reweight the normal's draws towards the exact posterior.
        method : {'auto', 'laplace', 'grid'}, optional
            ``'auto'`` is the Laplace approximation.
        covariates, links : dict, optional
            Each parameter's columns of ``Z`` and its link, as for
            ``fit``.

        Returns
        -------
        surpyval.bayes.BayesianRegression
            ``params`` (posterior medians), ``param_cri``, the
            predictive ``sf``/``ff``/``hf``/``Hf``/``qf`` and ``cri`` at
            covariates, ``quantile_cri``, ``compare``, ``summary``,
            ``waic``, ``loo``, ``diagnose`` and ``to_dict``. A
            zero-inflated fit's
            (:class:`~surpyval.bayes.regression.BayesianZeroInflated`)
            adds ``doa_probability`` and ``doa_cri``; a cure fit's
            (:class:`~surpyval.bayes.regression.BayesianMixtureCure`)
            ``cure_probability`` and ``cure_cri``.

        Not taken, each refused with what to use: weights ``w``, a
        penalty, ``init``, ``center`` and time-varying covariates.

        Examples
        --------
        A Weibull whose scale and shape both move with a covariate:

        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(150, 1))
        >>> x = sp.Weibull.random(150, 50.0, 2.0, random_state=2)
        >>> x = x * np.exp(-0.3 * Z[:, 0])
        >>> model = sp.Distributional(sp.Weibull).fit_bayes(x, Z)
        >>> model.parameter_names
        ['alpha', 'beta', 'alpha_coef_0', 'beta_coef_0']
        >>> sorted(model.default_priors)
        ['alpha_coef_0', 'beta_coef_0']
        >>> lo, hi = model.cri(40.0, [[0.0]])
        >>> bool(0 < lo < model.sf(40.0, [[0.0]]) < hi < 1)
        True
        """
        from surpyval.bayes.regression import fit as _fit

        return _fit(
            self,
            x,
            Z,
            c,
            n,
            t,
            priors=priors,
            fixed=fixed,
            tl=tl,
            tr=tr,
            importance=importance,
            method=method,
            **options,
        )

    @refuses_other_letters()
    def fit_bayes_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        *,
        priors: Any = None,
        importance: bool = False,
        method: str = "auto",
        **columns: Any,
    ) -> Any:
        """:meth:`fit_bayes` on the columns of a DataFrame, named as
        ``fit_from_df`` names them (``x_col``, ``Z_cols``, ``c_col``,
        ``n_col``, ``tl_col``, ``tr_col``, ``xl_col``, ``xr_col``); a
        coefficient is then named by its parameter and its covariate's
        column.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(1)
        >>> df = pd.DataFrame({"load": rng.normal(size=150)})
        >>> df["hours"] = sp.Weibull.random(150, 50.0, 2.0, random_state=2)
        >>> model = sp.Distributional(sp.Weibull).fit_bayes_from_df(
        ...     df, x_col="hours", Z_cols=["load"])
        >>> model.parameter_names
        ['alpha', 'beta', 'alpha_load', 'beta_load']
        """
        from surpyval.bayes.regression import fit_from_df as _fit_from_df
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        return _fit_from_df(
            self,
            _as_pandas(df),
            priors=priors,
            importance=importance,
            method=method,
            x_col=x_col,
            Z_cols=Z_cols,
            c_col=c_col,
            n_col=n_col,
            **{
                k: v
                for k, v in (
                    ("xl_col", xl_col),
                    ("xr_col", xr_col),
                    ("tl_col", tl_col),
                    ("tr_col", tr_col),
                )
                if v is not None
            },
            **columns,
        )

    def _union_formula(
        self, df: Any, formulas: Mapping[str, str]
    ) -> tuple[str, dict[str, list[str]]]:
        """One formula with every parameter's terms, and each
        parameter's columns of its expansion, by name."""
        if not isinstance(formulas, Mapping):
            raise ValueError(
                "`formulas` is a dict from parameter name to its formula, "
                "e.g. {'beta': 'load'}."
            )
        unknown = [k for k in formulas if k not in self.param_map]
        if unknown:
            raise ValueError(
                "Unknown parameter(s) {} in `formulas`; the {} "
                "distribution's parameters are {}.".format(
                    unknown, self.dist.name, list(self.parameter_names)
                )
            )
        sides: list[str] = []
        covariates: dict[str, list[str]] = {}
        for name, text in formulas.items():
            rhs = str(text).split("~")[-1].strip()
            if rhs in ("", "1"):
                covariates[name] = []
                continue
            sides.append(rhs)
            with ignoring_warnings():
                _, cols, _ = design_matrix_from_df(df, None, rhs)
            covariates[name] = list(cols)
        if not sides:
            raise ValueError(
                "Every formula in `formulas` is intercept-only; fit the "
                "distribution without covariates instead "
                "({}.fit).".format(self.dist.name)
            )
        union = " + ".join(f"({s})" for s in sides)
        with ignoring_warnings():
            _, union_cols, _ = design_matrix_from_df(df, None, union)
        union_cols = list(union_cols)
        for name, cols in covariates.items():
            missing = [col for col in cols if col not in union_cols]
            if missing:
                raise ValueError(
                    "The formula for {!r} expands to the column(s) {}, "
                    "which the formulas together code differently (an "
                    "interaction whose main effect another formula has). "
                    "Write the main effects into {!r}'s formula too.".format(
                        name, missing, name
                    )
                )
        return union, covariates


class _SearchSpace:
    """The search of a fit: the link-scale intercepts at the covariate
    centre and the coefficients that are not held (fixed or aliased),
    and the maps between it and the model's parameters."""

    def __init__(
        self,
        names: list[str],
        held: dict,
        k_dist: int,
        links: tuple[str, ...],
        positions: tuple[npt.NDArray, ...],
        center: npt.NDArray,
        signs: tuple[float, ...],
    ) -> None:
        self.n = len(names)
        self.names = names
        self.signs = signs
        self.k_dist = k_dist
        self.links = links
        self.positions = positions
        self.center = center
        self.free = [i for i, nm in enumerate(names) if nm not in held]
        self.positions_free = {i: pos for pos, i in enumerate(self.free)}
        self.values = np.zeros(self.n)
        self.held_index = [names.index(nm) for nm in held]
        for nm, v in held.items():
            self.values[names.index(nm)] = float(v)

    def to_natural(self, tv: Any) -> Any:
        """The model's parameters (at the centre) for the search vector."""
        entries = []
        for i in range(self.n):
            if i in self.positions_free:
                v = tv[self.positions_free[i]]
                if i < self.k_dist:
                    v = _links.inverse(self.links[i], v)
                entries.append(v)
            else:
                entries.append(self.values[i])
        return np.array(entries)

    def to_search(self, nat: npt.NDArray) -> npt.NDArray:
        out = np.array(nat, dtype=float)
        for i in range(self.k_dist):
            out[i] = _links.link(self.links[i], out[i])
        return out[self.free]

    def with_held(self, nat: npt.ArrayLike) -> npt.NDArray:
        out = np.array(nat, dtype=float)
        out[self.held_index] = self.values[self.held_index]
        return out

    def start(self, base: npt.ArrayLike) -> npt.NDArray:
        """The search vector at the distribution's parameters ``base``
        (those not held) and every free coefficient 0."""
        nat = np.array(self.values, dtype=float)
        for i in range(self.k_dist):
            if i in self.positions_free:
                nat[i] = float(np.asarray(base)[i])
        return self.to_search(nat)

    def shift(self, nat: Any, sign: float) -> Any:
        """``nat`` moved from the reference row to the centre
        (``sign=+1``) or back (``-1``)."""
        entries = [nat[i] for i in range(self.n)]
        start = self.k_dist
        for k in range(self.k_dist):
            cols = self.positions[k]
            if cols.size:
                coefs = nat[start : start + cols.size]
                s = self.signs[k] * np.dot(coefs, self.center[cols])
                entries[k] = _links.move(self.links[k], nat[k], sign * s)
                start += cols.size
        return np.array(entries)


def _in_own_units(
    floor: npt.NDArray,
    space: _SearchSpace,
    init_t: npt.NDArray,
    coef_free: list,
    positions: tuple,
) -> npt.NDArray:
    """``floor`` with each parameter on the identity link -- a location,
    in the unit of time -- and its coefficients measured in that
    parameter's starting size (its coefficients' floors multiplied by
    it), so the search is the same whatever the unit of time; a
    parameter on another link is dimensionless on it and keeps its
    floor."""
    floor = np.array(floor, dtype=float)
    with np.errstate(all="ignore"):
        nat = np.asarray(space.to_natural(init_t), dtype=float)
    owner = np.concatenate(
        [np.full(np.asarray(cols).size, k) for k, cols in enumerate(positions)]
    ).astype(int)
    for k in range(space.k_dist):
        size = abs(float(nat[k]))
        if space.links[k] != "identity" or not (np.isfinite(size) and size):
            continue
        if k in space.positions_free:
            floor[space.positions_free[k]] = size
        for pos, j in coef_free:
            if owner[j] == k:
                floor[pos] = floor[pos] * size
    return floor


def _assemble(
    bound: DistributionalFitter,
    params: npt.NDArray,
    res: Any,
    fixed: dict,
    held: dict,
    coef_names: list[str],
    aliased: list[int],
    data: SurpyvalData,
    center: npt.NDArray,
    fit_centring: tuple | None,
) -> Any:
    """The fitted model."""
    K = bound.k_dist
    model = bound._model_class()()
    model.center = center
    model._fit_centring = fit_centring
    model.distribution_param_map = dict(bound.param_map)
    pmap = {name: j for j, name in enumerate(coef_names)}
    model.phi_param_map = pmap
    model.model = bound
    model.reg_model = CovariateLink(_link_name(bound), pmap)
    model.kind = DISTRIBUTIONAL
    model.distribution = bound.dist
    model.dist = bound.dist
    reported = np.array(params, dtype=float)
    reported[[K + j for j in aliased]] = np.nan
    model.params = reported
    model.dist_params = np.array(reported[:K])
    model.phi_params = np.array(reported[K:])
    model.res = res
    model._neg_ll = float(res.fun)
    model.fixed = dict(fixed)
    model.k_dist = K
    model.k = K + len(coef_names) - len(held)
    model.data = data
    model.links = bound.links
    model._coefficient_signs = bound.signs
    model.covariate_positions = bound._require_positions()
    model._aliased_coefficients = np.array(sorted(aliased), dtype=int)
    model._width = int(np.shape(data.Z)[1])
    return model


def _coefficient_penalizer(
    penalizer: Any,
    positions: tuple[npt.NDArray, ...],
    parameter_names: list[str],
    p: int,
) -> npt.NDArray:
    """The ``penalizer`` of a distributional ``fit_penalised`` as one
    value per coefficient, in the order of the coefficients: a single
    value, one per column of ``Z`` (that column on every parameter), or
    a dict of one value (or one per its columns) per parameter."""
    if isinstance(penalizer, Mapping):
        unknown = sorted(set(penalizer) - set(parameter_names))
        if unknown:
            raise ValueError(
                "`penalizer` names {}, which {} not among the "
                "distribution's parameters {}.".format(
                    unknown,
                    "is" if len(unknown) == 1 else "are",
                    list(parameter_names),
                )
            )
        parts = []
        for name, cols in zip(parameter_names, positions):
            value = onp.asarray(penalizer.get(name, 0.0), dtype=float)
            if value.ndim == 0:
                value = onp.full(cols.size, float(value))
            if value.shape != (cols.size,):
                raise ValueError(
                    "`penalizer[{!r}]` must be one value or one per column "
                    "{} takes ({}); got shape {}.".format(
                        name, name, cols.size, value.shape
                    )
                )
            parts.append(value)
        return onp.concatenate(parts)
    value = onp.asarray(penalizer, dtype=float)
    if value.ndim == 0:
        return onp.full(sum(c.size for c in positions), float(value))
    if value.shape != (p,):
        raise ValueError(
            "`penalizer` must be one value, one per covariate column "
            "({}), or a dict of one per parameter; got shape {}.".format(
                p, value.shape
            )
        )
    return onp.concatenate([value[onp.asarray(c, int)] for c in positions])


def _rebuild_fitter(
    dist: Any, state: dict, cls: Any = None
) -> DistributionalFitter:
    cls = DistributionalFitter if cls is None else cls
    out: DistributionalFitter = cls.__new__(cls)
    mirror_distribution(out, dist)
    out.name = dist.name + cls.name_suffix
    for key, value in state.items():
        setattr(out, key, value)
    return out


def _link_name(fitter: DistributionalFitter) -> str:
    """``Distributional [log(alpha), log(beta)]``: the links."""
    parts = []
    for name, link in zip(fitter.parameter_names, fitter.links):
        parts.append(name if link == "identity" else f"{link}({name})")
    return "{} [{}]".format(LINK_NAME, ", ".join(parts))


def _alias(
    Z: npt.NDArray,
    n: npt.NDArray,
    positions: tuple[npt.NDArray, ...],
    coef_names: list[str],
    fixed: dict,
    column_of: npt.NDArray,
    held: npt.NDArray,
) -> list[int]:
    """The coefficients (their numbers) the data cannot determine, each
    parameter's columns checked on their own, with one warning naming their
    columns of ``Z``. A parameter is its own intercept, but for those
    ``held`` at a value at covariates of 0, which take in no constant."""
    if Z.shape[0] == 0:
        return []
    n = np.asarray(n, dtype=float).reshape(-1)
    out: list[int] = []
    start = 0
    for k, cols in enumerate(positions):
        numbers = np.arange(start, start + cols.size)
        start += cols.size
        free = np.array(
            [j for j in numbers if coef_names[j] not in fixed], dtype=int
        )
        if free.size == 0:
            continue
        Zf = Z[:, column_of[free]]
        if held[k]:
            constant, Zc = np.all(Zf == 0, axis=0), Zf
        else:
            constant = constant_columns(Zf)
            Zc = Zf - covariate_center(Zf, n)
        gram = Zc.T @ (n[:, None] * Zc)
        rows = Rows(Zf, intercept=not held[k])
        out += free[aliased_columns(gram, rows, constant)].tolist()
    if out:
        warn_aliased(
            sorted({int(column_of[j]) for j in out}),
            "they are constant (each parameter that is not fixed has its own "
            "intercept) or a linear combination of the other columns on the "
            "same parameter",
        )
    return sorted(out)


#: A direction of the search is walked when its curvature is below this
#: fraction of the largest (in units of each parameter's size), or where a
#: whole unit is worth less than ``PROVEN_WITHIN``: next to a likelihood of 1,
#: which no law has, every curvature is next to nothing, the largest too.
_FLAT = 1e-6
#: The steps of the walk along it, in those units.
_STEPS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
#: The steps a walk must keep rising for (to 8 units out).
_MIN_STEPS = 4


def _other_peaks(
    fun: Any, verdict: Any, starts: list, judge: Any
) -> "tuple[Any, float | None]":
    """The verdict of the highest answer that a search from ``starts`` or
    ``verdict``'s own reached, and how much higher the likelihood is than at
    it where that is known. Of two answers at a maximum the higher; an answer
    at a maximum is kept where the likelihood is higher at one that is none:
    it is then a ``"local maximum"``."""
    from autograd import value_and_grad
    from scipy.optimize import minimize

    best = float(verdict.res.fun)
    top, at = best, None
    slope = value_and_grad(fun)
    for start in starts:
        with ignoring_warnings():
            res = minimize(
                slope, start, jac=True, method="BFGS", options={"gtol": 1e-4}
            )
        if np.isfinite(res.fun) and float(res.fun) < top - 1e-6:
            top, at = float(res.fun), res.x
    if at is None:
        return verdict, None
    res = optimise_ph(fun, at, quiet=True)
    if not float(res.fun) <= top:
        # (the search from there is only to end it well)
        res.x, res.fun = at, top
    other = judge(res, at)
    rise = best - float(other.res.fun)
    if other.maximum in PASSED_CHECKS:
        return other, None
    if verdict.maximum not in PASSED_CHECKS:
        # (that the likelihood has none says more than that a search failed)
        said = "no finite maximum"
        keep = verdict.maximum == said and other.maximum != said
        return (verdict if keep else other), None
    if not rise > 1e-4:
        return verdict, None
    return verdict._replace(maximum="local maximum"), rise


def _prove_shapes(
    shapes: Any, fun: Any, verdict: Any, space: _SearchSpace
) -> Any:
    """:func:`_prove` where the log-likelihood is concave at each shape of the
    latency (``._one_shape``). A fit that is not at the highest peak is
    searched again from the best parameters of a shape found to be likelier."""
    free = np.array(space.free, dtype=int)
    for _ in range(3):
        res = verdict.res
        with np.errstate(all="ignore"):
            at = np.asarray(space.to_natural(res.x), dtype=float)
            found = _one_shape.prove(
                shapes.problem, float(at[1]), -float(res.fun)
            )
            if found.gap is not None:
                derivatives = verdict.derivatives
                if derivatives is None or verdict.maximum not in PASSED_CHECKS:
                    derivatives = search_derivatives(fun, res.x)
                return SearchVerdict(
                    res, "verified", derivatives, [], (), found.gap
                )
            if found.better is None:
                return verdict
            start = shapes.params_at(found.better)
            if start is None:
                return verdict
            full = np.array(space.values)
            full[free] = start
            again = optimise_ph(fun, space.to_search(full), quiet=True)
            if not float(again.fun) < float(res.fun):
                return verdict
            derivatives = search_derivatives(fun, again.x)
            verdict = SearchVerdict(again, reached(True), derivatives, [])
    return verdict


class _Higher(NamedTuple):
    """Where the likelihood is higher than at a fit that stays at its peak."""

    #: By how much, in log-likelihood
    rise: float
    #: Whether the spread all but vanishes there at some failures
    vanishing: bool = False
    #: The parameters, where the point is a peak like any other
    params: "npt.NDArray | None" = None


#: How many times the smallest spread at a failure the largest one is where it
#: is said to all but vanish. (Of an ordinary fit they are some times apart.)
_VANISHES = 100.0


def _vanishes(form: Any, slopes: npt.NDArray) -> bool:
    """Whether the spread with these ``slopes`` of its log all but vanishes at
    some failures, beside what it is at others. ``._no_ceiling`` asks the data
    whether it can do so without end; this asks it of one peak, where the data
    have a highest one."""
    failures = getattr(form.data, "failures", form.data)
    logs = failures.W @ (slopes * failures.size)
    return bool(np.ptp(logs) > np.log(_VANISHES))


def _judge_form(
    bound: DistributionalFitter,
    fun: Any,
    verdict: Any,
    data: SurpyvalData,
    held: dict,
    space: _SearchSpace,
    judge: Any,
) -> "tuple[Any, _Higher | None]":
    """``verdict`` with the proof of a law of a location and a spread, both on
    covariates (``._spread_lines``), where that is quick. Where the proof meets
    with a higher point, the answer stays where the search ended, as a
    ``"local maximum"``: most such points have a spread next to 0 at some
    failures, which is not what anyone means by the model (``._no_ceiling``).
    What a search from there finds is said, and ``maximum_check()`` gives the
    parameters. (The estimates are the same either way, so a bootstrap's
    refits are not asked.)"""
    if estimates_only_active() or hasattr(bound.dist, "latency"):
        return verdict, None
    form = _spread_lines.form_of(bound, data, held)
    if form is None or not form.quick:
        return verdict, None
    free = np.array(space.free, dtype=int)

    def slopes(x: Any) -> npt.NDArray:
        at = np.asarray(space.to_natural(x), dtype=float)[free]
        return form.slopes(at)

    res = verdict.res
    with np.errstate(all="ignore"):
        found = form.check(
            form.data,
            slopes(res.x),
            -float(res.fun),
            _spread_lines.AT_THE_FIT,
        )
        if found.gap is not None:
            derivatives = verdict.derivatives
            if derivatives is None or verdict.maximum not in PASSED_CHECKS:
                derivatives = search_derivatives(fun, res.x)
            proven = SearchVerdict(
                res, "verified", derivatives, [], (), found.gap
            )
            return proven, None
        if found.better is None or verdict.maximum not in PASSED_CHECKS:
            return verdict, None
        full = np.array(space.values)
        full[free] = form.fitted(found.better)
        there = np.asarray(space.to_search(full), dtype=float)
        top = float(fun(there))
        again = optimise_ph(fun, there, quiet=True)
        if not float(again.fun) <= top:
            again.x, again.fun = there, top
        other = judge(again, there)
        rise = float(res.fun) - float(other.res.fun)
        spike = _vanishes(form, slopes(other.res.x))
        params = np.asarray(space.to_natural(other.res.x), dtype=float)
    if not rise > 1e-4:
        return verdict, None
    ordinary = not spike and other.maximum in PASSED_CHECKS
    return (
        verdict._replace(maximum="local maximum"),
        _Higher(rise, spike, params if ordinary else None),
    )


def _prove(
    bound: DistributionalFitter,
    fun: Any,
    verdict: Any,
    data: SurpyvalData,
    held: dict,
    space: _SearchSpace,
) -> Any:
    """``verdict``, with its answer proven to be the maximum over every
    parameter value there is, where the log-likelihood of ``data`` is known to
    be concave (``._concave``) and the proof succeeds; as it is, otherwise. An
    answer more than 1e-6 short of the maximum is taken there. The fits of a
    bootstrap, whose estimates alone are used, are left as they are."""
    if estimates_only_active():
        return verdict
    x = np.asarray(verdict.res.x, dtype=float)
    if not np.all(np.isfinite(x)):
        return verdict
    shapes = bound._shapes(data, held)
    if shapes is not None:
        return _prove_shapes(shapes, fun, verdict, space)
    free = np.array(space.free, dtype=int)
    with np.errstate(all="ignore"):
        at = np.asarray(space.to_natural(x), dtype=float)
        found = bound._share_alone(data, held, at)
    if found is not None:
        res, derivatives = verdict.res, verdict.derivatives
        if found.moved or derivatives is None:
            full = np.array(space.values)
            full[: found.params.size] = found.params
            x = space.to_search(full)
            res = copy.copy(res)
            with np.errstate(all="ignore"):
                res.x, res.fun, res.success = x, float(fun(x)), True
                derivatives = search_derivatives(fun, x)
        return SearchVerdict(
            res, "verified", derivatives, [], (), found.short_by
        )
    where = bound._concave(data, held)
    if where is None:
        if verdict.maximum not in PASSED_CHECKS:
            return verdict
        gap = bound._own_gap(data, held, at, -float(verdict.res.fun))
        if gap is None:
            return verdict
        return verdict._replace(maximum="verified", gap=gap)

    def natural(v: Any) -> Any:
        return space.to_natural(v)[free]

    def neg_ll(p: Any) -> Any:
        full = [
            (
                p[space.positions_free[i]]
                if i in space.positions_free
                else space.values[i]
            )
            for i in range(space.n)
        ]
        value = bound.neg_ll(data, *full)
        at = [float(unboxed(v)) for v in full]
        # (a row at the floor of its probability gives no slope to go by)
        known = tail_is_known(bound, data, PROVEN_WITHIN, *at)
        return value if known else value * np.nan

    covariance = None
    with np.errstate(all="ignore"):
        if verdict.derivatives is not None:
            try:
                J = np.atleast_2d(jacobian(natural)(x))
                inverse = np.linalg.inv(verdict.derivatives[0])
                covariance = J @ inverse @ J.T
            except np.linalg.LinAlgError:
                pass
        at = np.asarray(natural(x), dtype=float)
        whole = _by_groups.prove_blocks(neg_ll, where, at, covariance)
        proven = (whole, at) if whole is not None else None
        proven = proven or prove_in(
            neg_ll,
            (where.to, where.back, where.inside),
            flat_of(free.size, []),
            at,
            covariance,
        )
    if proven is None or not proven[0].holds:
        return verdict
    proof, values = proven
    res, derivatives = verdict.res, verdict.derivatives
    if proof.moved:
        full = np.array(space.values)
        full[free] = values
        x = space.to_search(full)
        res = copy.copy(res)
        with np.errstate(all="ignore"):
            res.x, res.fun, res.success = x, float(fun(x)), True
            derivatives = search_derivatives(fun, x)
    return SearchVerdict(res, "verified", derivatives, [], (), proof.short_by)


def _settle(
    bound: DistributionalFitter,
    fun: Any,
    verdict: Any,
    rows: tuple[SurpyvalData, SurpyvalData, npt.NDArray],
    held: dict,
    space: _SearchSpace,
    refuse: bool,
    usual_start: Any,
    judge: Any,
) -> "tuple[Any, _Higher | None]":
    """What is made of the search's ``verdict``, and how much higher the
    likelihood is elsewhere where that is known (:func:`_other_peaks`,
    :func:`_judge_form`).
    ``rows`` are the data as given, with the covariates measured from their
    means, and the covariates as given; ``usual_start`` gives the start that
    was not used for the user's own.

    First whether the fit is one of many with the highest likelihood there is
    (``unless_level``): there is then no single one to prove. Of units each
    looked at once, a search that ran off can have missed a fit that reaches
    it (``._few_looks``), or one short of it. If not, the proof, else other
    starts, and what the data rule out: of such units it is not said that
    there is no maximum unless that is proven. A search from another start
    can end on a level too, so that is asked again of an answer that is a new
    one."""
    data, centred, Z = rows
    words = SHARED_OUT if hasattr(bound.dist, "latency") else DISTRIBUTION

    def level(verdict: Any) -> Any:
        about, at = in_units(bound, centred, space, fun, verdict.res.x)
        moved = verdict._replace(res=OptimizeResult(x=at, fun=verdict.res.fun))
        asked = unless_level(about, moved, data, bound.dist, words)
        return verdict if asked is moved else asked._replace(res=verdict.res)

    def only(verdict: Any) -> Any:
        about, at = in_units(bound, centred, space, fun, verdict.res.x)
        return _of_few_looks(bound, about, at, verdict, data, level)

    def unless_proven(verdict: Any) -> Any:
        """``verdict``, but that there is no maximum of units each looked at
        once only where that is proven: their likelihood is nearly level far
        away, so that a search ran off proves nothing (and what is proven is
        refused by now, unless the fit was asked for anyway)."""
        if (
            not verdict.no_maximum
            or not looks_alone(data)
            or only_a_limit(bound, data, held)
            or estimates_only_active()
            or (not refuse and _proven_none(bound, rows, held, space, verdict))
        ):
            return verdict
        return verdict._replace(
            maximum="unverified", runaway=[], baseline=(), reason=_RAN_OFF
        )

    found = only(verdict)
    near: list[npt.NDArray] = []
    if found is None and not estimates_only_active():
        x, near = fit_at_the_shares(bound, centred, space, fun)
        if x is not None:
            res = optimise_ph(fun, x, quiet=True)
            derivatives = search_derivatives(fun, res.x)
            other = SearchVerdict(res, reached(True), derivatives, [])
            # (reached, though more is not known of it)
            found = only(other) or other
    if found is not None:
        return found, None
    verdict, higher = _prove(bound, fun, verdict, centred, held, space), None
    if verdict.gap is None:
        before = verdict.res
        starts = bound._other_starts(centred, held, space, before.x)
        if starts and usual_start is not None:
            # (a start given is not trusted alone)
            starts.append(usual_start())
        starts = [*near, *starts]
        if near:
            # (or it would be kept beside a likelier answer that is less)
            verdict = unless_proven(verdict)
        verdict, rise = _other_peaks(fun, verdict, starts, judge)
        higher = None if rise is None else _Higher(rise)
        if verdict.res is not before:
            asked = level(verdict)
            if asked is not verdict:
                return asked, None
        if higher is None and bound._concave(centred, held) is None:
            verdict, higher = _judge_form(
                bound, fun, verdict, centred, held, space, judge
            )
    if verdict.gap is None:
        at_an_end = bound._at_an_end(fun, verdict, centred, held, space)
        if at_an_end is not None:
            return at_an_end, None
    if verdict.maximum == "unverified" and not estimates_only_active():
        off = bound._likelier_limit(centred, space, verdict.res)
        # (or of a fit asked for anyway, wherever its search stopped)
        if off or (
            not refuse and _proven_none(bound, rows, held, space, verdict)
        ):
            verdict = verdict._replace(
                maximum="no finite maximum", runaway=off
            )
    verdict = _refuse_or_tie(bound, verdict, centred, held, space, Z, refuse)
    verdict = unless_proven(verdict)
    return verdict, higher


#: Why a search that ran off is not said to show that there is no maximum.
_RAN_OFF = (
    "it ran off to parameters far away, where the likelihood of units each "
    "looked at once is nearly level"
)


def _proven_none(
    bound: DistributionalFitter,
    rows: tuple[SurpyvalData, SurpyvalData, npt.NDArray],
    held: dict,
    space: _SearchSpace,
    verdict: Any,
) -> bool:
    """Whether the data that a fit was asked of anyway (``fit_anyway``) are
    proven to have no maximum: whether they are refused otherwise."""
    data, centred, Z = rows
    at = np.asarray(space.to_natural(verdict.res.x), dtype=float)
    try:
        bound._refuse_no_maximum(data, held, space.names[space.k_dist :])
        bound._refuse_after_search(centred, held, at[space.free], Z)
    except NoFiniteMaximumError:
        return True
    return False


def _of_few_looks(
    bound: DistributionalFitter,
    fun: Any,
    at: npt.NDArray,
    verdict: Any,
    data: SurpyvalData,
    level: Any,
) -> Any:
    """``verdict`` of units each looked at once, where its fit gives every
    look the share that had failed: one of many such fits (``level``), or as
    likely as any law can make them, with nothing that runs off. ``None``
    where neither is known. (``fun`` and ``at`` are the likelihood and the fit
    in any coordinates of the search: ``in_units``.)"""
    asked = level(verdict)
    if asked is not verdict:
        return asked
    if verdict.derivatives is None or estimates_only_active():
        return None
    short = shares_reached(data, bound.dist, fun, at)
    if short is None:
        return None
    return SearchVerdict(
        verdict.res, "verified", verdict.derivatives, [], (), short
    )


def _refuse_or_tie(
    bound: DistributionalFitter,
    verdict: Any,
    data: SurpyvalData,
    held: dict,
    space: _SearchSpace,
    Z: npt.NDArray,
    refuse: bool,
) -> Any:
    """``verdict``, once data proven to have no maximum are refused (if
    ``refuse``). Where the proof finds a tie, a rise that the search saw is
    within its rounding, and does not say that there is no maximum."""
    if verdict.gap is not None or (estimates_only_active() and not refuse):
        return verdict
    at = np.asarray(space.to_natural(verdict.res.x), dtype=float)
    free = np.array(space.free, dtype=int)
    try:
        tie = bound._refuse_after_search(data, held, at[free], Z)
    except NoFiniteMaximumError:
        if refuse:
            raise
        return verdict
    if not (tie and verdict.no_maximum):
        return verdict
    return SearchVerdict(verdict.res, reached(True), verdict.derivatives, [])


def _profile_walk(
    fun: Any,
    x: npt.NDArray,
    e: npt.NDArray,
    size: npt.NDArray,
    steps: tuple[float, ...] = _STEPS,
) -> list[tuple[float, npt.NDArray]]:
    """The profile of ``fun`` along the direction ``e`` from ``x``: at each
    step, the minimum over the other directions (from the last step's
    answer), so the walk follows a curved valley rather than leaving it, and
    the point it is at."""
    from autograd import grad as _grad
    from scipy.optimize import minimize

    unit = e / np.linalg.norm(e / size)
    # The other directions, in units of each parameter's size
    basis = finite_svd((unit / size).reshape(1, -1))[2][1:].T
    other = basis * size[:, None]
    y = np.zeros(other.shape[1])
    out: list[tuple[float, npt.NDArray]] = []
    for s in steps:
        base = x + s * unit

        def g(v: Any, base: Any = base) -> Any:
            return fun(base + np.dot(other, v))

        with np.errstate(all="ignore"), ignoring_warnings():
            res = minimize(
                g, y, jac=_grad(g), method="BFGS", options={"maxiter": 200}
            )
        if not np.isfinite(res.fun):
            # Off the end of what can be evaluated: the walk so far
            return out
        y = res.x
        out.append((float(res.fun), base + other @ y))
    return out


#: The verdicts of a search that the data can overrule. (Not "verified",
#: which is proven, nor a local maximum beside a peak that is known.)
_ASKED_OF_THE_DATA = ("not proven", "unverified", "no finite maximum")
#: The most steps of the climb from where a search stopped, and what is left
#: to gain where it has arrived.
_CLIMB = 200
_ARRIVED = 1e-9
#: The least fall of the log-likelihood one standard error from a maximum
#: (0.5 where it is a parabola, 0.05 beside a long flat side; towards a
#: limit there is none).
_FALLS = 0.01


def _unless_climbed(fun: Any, verdict: Any, floor: Any) -> Any:
    """``verdict``, that the likelihood has no finite maximum or that the
    search stopped on its way, unless a climb from there arrives at one.

    The checks behind it (``runaways_in_units``) follow Newton's method along
    one parameter at a time from there. On a steep slope well short of the
    maximum that does not converge either: with a row of 1,700 units beside
    rows of one, the likelihood of an ordinary distributional fit has a ridge
    so narrow that the search stopped on its side, 32 below the top. So the
    climb goes on, by Newton's method in every parameter together, each
    direction of negative curvature turned round. It has arrived where nothing
    is left to gain and, one standard error from there either way along every
    axis of the curvature, the log-likelihood has fallen, the other directions
    at their best: a likelihood that rises towards a limit does not fall on
    that side. (It does along the straight line, where the ridge to the limit
    curves away from it: the standard error there is thousands of units.)"""
    if verdict.derivatives is None:
        return verdict
    x = np.asarray(verdict.res.x, dtype=float)
    now, derivatives = float(verdict.res.fun), verdict.derivatives
    with np.errstate(all="ignore"):
        for _ in range(_CLIMB):
            H, g = derivatives
            size = np.sqrt(np.abs(np.diag(H)))
            size = np.where(
                size > 0, 1.0 / size, np.broadcast_to(floor, x.shape)
            )
            Hu = H * np.outer(size, size)
            if not (np.all(np.isfinite(Hu)) and np.all(np.isfinite(g))):
                return verdict
            bend, ways = np.linalg.eigh(0.5 * (Hu + Hu.T))
            bent = np.maximum(np.abs(bend), 1e-14 * np.max(np.abs(bend)))
            along = ways.T @ (g * size)
            step = -size * (ways @ (along / bent))
            gain = float(np.sum(along**2 / bent))
            if gain < max(_ARRIVED, 64 * onp.finfo(float).eps * abs(now)):
                break
            share, there = 1.0, float(fun(x + step))
            while not there < now - 1e-4 * share * gain and share > 1e-10:
                share *= 0.5
                there = float(fun(x + share * step))
            if not there < now:
                # (nothing left that rounding does not hide)
                if gain < _FALLS:
                    break
                return verdict
            x, now = x + share * step, there
            found = search_derivatives(fun, x)
            if found is None:
                return verdict
            derivatives = found
        else:
            return verdict
        if not bend[0] > 0:
            return verdict
        for k in range(x.size):
            away, error = size * ways[:, k], 1.0 / float(np.sqrt(bend[k]))
            if not min(fun(x + error * away), fun(x - error * away)) > (
                now + _FALLS
            ):
                return verdict
            # (in steps that double, from one unit or less, to stay with it)
            halvings = range(max(1, int(np.ceil(np.log2(error)))), -1, -1)
            steps = tuple(error * 0.5**h for h in halvings)
            for sign in (1.0, -1.0):
                walked = _profile_walk(fun, x, sign * away, size, steps)
                if len(walked) < len(steps) or not (
                    walked[-1][0] > now + _FALLS
                ):
                    return verdict
    res = copy.copy(verdict.res)
    res.x, res.fun, res.success = x, now, True
    return SearchVerdict(res, reached(True), derivatives, [])


def _joint_run_off(
    fun: Any,
    verdict: Any,
    floor: Any,
    coefs: list[tuple[int, int]],
    baseline: list[tuple[int, str]],
    tries: int = 5,
) -> Any:
    """A verified answer that is not a maximum: the likelihood still rises,
    towards a limit, along a direction of several parameters at once.

    A group with no failures can have its scale and its shape (or its
    location and spread) run off together: the group's survival then
    reaches 1 so fast that the search stops on a plateau within 1e-9 nats
    of the supremum, its gradient zero to rounding, and the shared checks,
    which follow one parameter's profile at a time, call it a maximum.
    Each direction of near-zero curvature has its profile walked out both
    ways; where the likelihood along one never falls and is higher at the
    end, every parameter with a share of the direction is named as running
    off. (At a maximum the profile falls away on both sides, however flat.)

    A profile that rises and falls again has gone over a higher peak than
    the answer's. So the search first goes on from the highest point seen
    (``tries`` times at most), and what it arrives at is the answer. Where it
    does not arrive and nothing runs off, an answer known to be lower than
    another is ``"unverified"``."""
    if verdict.derivatives is None:
        return verdict
    H, _ = verdict.derivatives
    x = np.asarray(verdict.res.x, dtype=float)
    size = np.maximum(np.abs(x), np.broadcast_to(floor, x.shape))
    with np.errstate(all="ignore"):
        Hu = H * np.outer(size, size)
    if not np.all(np.isfinite(Hu)) or x.size < 2:
        return verdict
    w, V = np.linalg.eigh(0.5 * (Hu + Hu.T))
    top = float(np.max(np.abs(w)))
    f0 = float(verdict.res.fun)
    tol = 64 * np.finfo(float).eps * max(1.0, abs(f0))
    running: set = set()
    higher: tuple[float, Any] = (f0 - max(tol, PROVEN_WITHIN), None)
    bend = max(_FLAT * top, PROVEN_WITHIN)
    flat = [V[:, k] for k in np.flatnonzero(w <= bend)]
    # The flat directions, and each parameter with a share of one alone
    # (the valley a run-off follows can curve away from both)
    shares = [np.abs(d) >= 0.1 * np.max(np.abs(d)) for d in flat]
    alone = sorted(set().union(*(np.flatnonzero(m).tolist() for m in shares)))
    candidates = list(zip(flat, shares)) + [
        (np.eye(x.size)[i], np.eye(x.size, dtype=bool)[i]) for i in alone
    ]
    for (direction, share), sign in itertools.product(candidates, (1.0, -1.0)):
        walked = _profile_walk(fun, x, sign * direction * size, size)
        higher = min([higher, *walked], key=lambda step: step[0])
        # The walk until it first rises (far out, the inner search can
        # lose the valley): eight units out at least, never less likely
        # than the step before, and more likely than the answer at its
        # end. (Near a limit the gains are of the size of the inner
        # search's own error: a tenth of what is gained is no fall)
        kept: list = []
        for v, _ in walked:
            least = min([f0, *kept])
            if v > least + max(tol, 0.1 * (f0 - least)):
                break
            kept.append(v)
        if len(kept) >= _MIN_STEPS and kept[-1] < f0 - tol:
            running |= set(np.flatnonzero(share).tolist())
        if running and abs(f0) < PROVEN_WITHIN:
            # (next to a likelihood of 1: nothing higher is to be found)
            break
    if higher[1] is None:
        if not running:
            return verdict
    else:
        res = copy.copy(verdict.res)
        res.fun, res.x = higher
        there = _unless_climbed(
            fun,
            SearchVerdict(
                res, "unverified", search_derivatives(fun, res.x), []
            ),
            floor,
        )
        if there.maximum in PASSED_CHECKS and tries:
            return _joint_run_off(
                fun, there, floor, coefs, baseline, tries - 1
            )
        if there.maximum in PASSED_CHECKS or not running:
            return there
    numbers = [j for pos, j in coefs if pos in running]
    names = tuple(name for pos, name in baseline if pos in running)
    return SearchVerdict(
        verdict.res, "no finite maximum", verdict.derivatives, numbers, names
    )


def _check_origin(
    params: npt.NDArray,
    params_c: npt.NDArray,
    fitter: DistributionalFitter,
    links: tuple[str, ...],
    center: npt.NDArray,
) -> None:
    """Refuse a model whose parameters at ``Z = 0`` cannot be
    represented (a covariate far from 0, such as a year)."""
    K = fitter.k_dist
    bad = []
    for k in range(K):
        value = params[k]
        if not np.isfinite(value) or (links[k] == "log" and value <= 0):
            bad.append(fitter.parameter_names[k])
        elif links[k] == "log":
            ratio = np.log(value) - np.log(params_c[k])
            if not abs(ratio) < LOG_MAX:
                bad.append(fitter.parameter_names[k])
    if bad:
        raise ValueError(
            "The {} distribution's {} at Z = 0 cannot be represented for "
            "these covariates (their means are {}): the linear predictor "
            "moves {} out of range between the means and 0. {}".format(
                fitter.dist.name,
                ", ".join(bad),
                np.array2string(np.asarray(center, dtype=float), precision=4),
                "it" if len(bad) == 1 else "them",
                _ORIGIN_HINT,
            )
        )


def Distributional(
    distribution: Any,
    covariates: Mapping[str, Any] | None = None,
    links: Mapping[str, str] | None = None,
) -> DistributionalFitter:
    """
    A distributional regression fitter: the covariates move every
    parameter of ``distribution``, each through its own link (GAMLSS's
    model, on SurPyval's survival data).

    Parameters
    ----------
    distribution : ParametricFitter
        The distribution: Weibull, Gamma, LogNormal, LogLogistic,
        Exponential, Rayleigh, Normal, Gumbel, GumbelLEV, Logistic, Beta,
        ExpoWeibull, GeneralizedGamma, GeneralizedF, Gompertz,
        InverseGaussian or BirnbaumSaunders; or one of your own built on one
        of them (a subclass), whose own functions are then used. The sign of
        its coefficients is that of the one it is built on: a positive one on
        a scale lowers it, which is a shorter life only where a smaller scale
        is one in your distribution too.
    covariates : dict, optional
        The default of :meth:`DistributionalFitter.fit`'s
        ``covariates``: each parameter's columns.
    links : dict, optional
        The default of :meth:`DistributionalFitter.fit`'s ``links``.

    Returns
    -------
    DistributionalFitter

    Examples
    --------
    >>> from surpyval import Distributional, Weibull
    >>> Distributional(Weibull)
    WeibullDistributional: distributional regression fitter (Weibull baseline)
    >>> Distributional(Weibull).links
    ('log', 'log')
    """
    return DistributionalFitter(distribution, covariates, links)
