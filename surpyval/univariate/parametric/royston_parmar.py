import numpy.typing as npt

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.validation import check_bound_method, warn_past_tested
from surpyval.utils.wald_maximum import wald_needs_a_maximum

from . import _royston_bounds
from ._maximum_exists import failure_ranges, range_in_words
from ._residual_means import ResidualMeansMixin
from ._royston_life import life_left

"""
Royston-Parmar flexible parametric survival models.

A Royston-Parmar model replaces the *straight line* that a Weibull draws for
its log-cumulative-hazard against log time with a **restricted cubic spline**,
giving a fully parametric model with an arbitrarily flexible baseline shape --
smooth, differentiable, and extrapolable, unlike the step baseline of a Cox
fit, yet free of the rigid single shape a Weibull or log-normal imposes.

The model is defined on one of three link scales through

.. math::
    g\\bigl(S(t)\\bigr) = s(\\log t ; \\gamma),

with ``s`` a restricted cubic spline. The link ``g`` chooses the family:

* ``scale="hazard"`` -- :math:`g = \\log(-\\log S) = \\log H`, a
  proportional-hazards flexible model (``s`` with no internal knots is exactly
  a Weibull);
* ``scale="odds"`` -- :math:`g = \\operatorname{logit}(1 - S)`, a
  proportional-odds flexible model;
* ``scale="normal"`` -- :math:`g = \\Phi^{-1}(1 - S)`, a probit flexible model
  (no internal knots is exactly a log-normal).

Knots are placed at quantiles of the uncensored (event) log-times,
events that share a time all counted: the boundary
knots at their extremes, the internal knots at equally-spaced centiles. Beyond
the boundary knots the spline is linear (the "restricted" part), so the model
extrapolates with a Weibull-like tail. The number of knots -- set through
``df`` -- is the modelling choice; compare a few by AIC / BIC.

The likelihood supports the full SurpyvalData censoring/truncation surface:
observed, right-, left- and interval-censored observations, with left- and/or
right-truncation. Right-censored contribute ``log S``, left-censored
``log(1 - S)``, interval-censored ``log(S(l) - S(r))``, and truncation divides
each observation's contribution by ``S(t_l) - S(t_r)``.
"""

import contextlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from autograd.tracer import getval
from scipy.optimize import minimize
from scipy.special import ndtri as _ndtri

import surpyval.utils.boxed_numpy as anp
from surpyval.serialisation import (
    ARRAY,
    INT,
    NATIVE,
    Field,
    Maximum,
    SerialisableMixin,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.univariate.parametric.fitters import is_local_minimum
from surpyval.univariate.parametric.fitters.concave import (
    flat_of,
    prove_in,
    spline_coordinates,
)
from surpyval.univariate.parametric.parametric_fitter import log1mexp
from surpyval.utils.dataframe import UnivariateDataFrameMixin
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import (
    fixed_order_dot,
    numerical_gradient,
    scale_free_hessian,
    standard_errors_of,
)
from surpyval.utils.no_maximum import (
    UNPROVEN,
    NoFiniteMaximumError,
    estimates_only_active,
    fitted_anyway,
    maximum_warnings_quiet,
    reached,
    warn_unverified,
)
from surpyval.utils.numeric import solve_bracketed
from surpyval.utils.rng import as_generator
from surpyval.utils.rows_as_read import rows_as_read
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.silent_rows import says_nothing
from surpyval.utils.splines import natural_cubic_basis
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    no_covariance_error,
    option_error,
    warn_outside_unit_interval,
)
from surpyval.utils.ways_out import refuses_other_letters

if TYPE_CHECKING:
    import pandas as pd

SCALES = ("hazard", "odds", "normal")


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted-cubic-spline design matrix (Durrleman-Simon) at ``x``.

    Columns are ``[1, x, v_1(x), ..., v_m(x)]`` for the ``m`` internal knots
    (:func:`surpyval.utils.splines.natural_cubic_basis`, the basis
    ``SplinePath`` shares in another form).
    """
    return natural_cubic_basis(x, knots, form="durrleman-simon")


def rcs_deriv(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Derivative of the RCS basis with respect to ``x``."""
    return natural_cubic_basis(x, knots, deriv=1, form="durrleman-simon")


def place_knots(
    x_events: npt.ArrayLike,
    n_internal: int,
    n: "npt.ArrayLike | None" = None,
) -> np.ndarray:
    """Boundary + internal knots at equally spaced quantiles of the event
    log-times, each counted ``n`` times (once): events that share a time
    count as many times as there are of them, as in flexsurv."""
    lx = np.log(np.asarray(x_events, dtype=float))
    qs = np.linspace(0.0, 1.0, n_internal + 2)
    if n is None:
        return np.quantile(lx, qs)
    # The quantiles of the times written out n times each, without writing
    # them out
    order = np.argsort(lx, kind="stable")
    lx, last = lx[order], np.cumsum(np.asarray(n)[order])
    at = qs * (last[-1] - 1)
    low = np.floor(at)
    below = lx[np.searchsorted(last, low, side="right")]
    above = lx[
        np.searchsorted(last, np.minimum(low + 1, last[-1] - 1), side="right")
    ]
    return below + (at - low) * (above - below)


def check_knots(knots: Any) -> np.ndarray:
    """Knots given by the user (log time, the boundary knots included),
    sorted: the spline basis takes its boundary knots from the ends and
    its parameters follow the knots in order, so knots in another order
    describe the same spline only once sorted. Refuses fewer than two,
    a missing or infinite knot, and a repeated one."""
    try:
        k = np.asarray(knots, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(
            "`knots` must be numbers (log times, the boundary knots "
            "included); got {!r}.".format(knots)
        ) from None
    if k.size < 2:
        raise ValueError(
            "`knots` needs at least the two boundary knots (in log time); "
            "got {}. Pass more knots, or leave `knots` out and set "
            "`df`.".format(k.size)
        )
    if not np.all(np.isfinite(k)):
        raise ValueError(
            "`knots` must be finite log times; got {}. Knots are on the "
            "log scale: pass np.log of the times (each above 0).".format(
                k.tolist()
            )
        )
    if np.unique(k).size != k.size:
        raise ValueError(
            "`knots` must be distinct; got {} (log time). Remove the "
            "repeated knot.".format(k.tolist())
        )
    return np.sort(k)


def _scale_terms(eta: np.ndarray, scale: str) -> tuple[Any, ...]:
    """``(log S, log(-dS/deta))`` at linear predictor ``eta`` for a scale."""
    if scale == "hazard":
        log_S = -anp.exp(eta)
        return log_S, eta + log_S
    if scale == "odds":
        log_S = -anp.logaddexp(0.0, eta)  # log(1 / (1 + e^eta))
        log_1mS = eta + log_S  # log(e^eta / (1 + e^eta))
        return log_S, log_S + log_1mS
    if scale == "normal":
        # (scipy.stats is not loaded until it is needed)
        from autograd.scipy.stats import norm

        return norm.logsf(eta), norm.logpdf(eta)
    raise option_error("scale", scale, SCALES)


def _sf_from_eta(eta: np.ndarray, scale: str) -> Any:
    if scale == "hazard":
        return anp.exp(-anp.exp(eta))
    if scale == "odds":
        return 1.0 / (1.0 + anp.exp(eta))
    from autograd.scipy.stats import norm

    return norm.sf(eta)


def _log_ff_from_eta(eta: np.ndarray, scale: str) -> Any:
    """``log F``, to the digits of a double however small ``F`` is."""
    if scale == "hazard":
        # log(1 - e^-H) from H = e^eta, which is eta itself far down
        far = eta < -40.0
        return anp.where(far, eta, log1mexp(anp.exp(anp.where(far, 0, eta))))
    if scale == "odds":
        return -anp.logaddexp(0.0, -eta)
    from autograd.scipy.stats import norm

    return norm.logcdf(eta)


def _log_between(low: np.ndarray, high: np.ndarray, scale: str) -> Any:
    """``log(S(low) - S(high))`` of the linear predictors ``low`` below
    ``high``, both finite, from the logs of the tail the two are in: their
    difference loses its digits, and then is 0, where both are next to 1."""
    down = np.asarray(_sf_from_eta(getval(low), scale)) > 0.5
    # (each form only sees the rows it is for, for autograd's sake)
    parts: Any = 0.0
    for rows, log_of in (
        (down, lambda eta: _log_ff_from_eta(eta, scale)),
        (~down, lambda eta: _scale_terms(eta, scale)[0]),
    ):
        if rows.any():
            ends = log_of(low[rows]), log_of(high[rows])
            most, least = ends[::-1] if rows is down else ends
            part = most + log1mexp(most - least)
            place = np.zeros((rows.size, int(rows.sum())))
            place[np.flatnonzero(rows), np.arange(part.size)] = 1.0
            parts = parts + anp.dot(place, part)
    return parts


def _eta_of_probability(p: npt.NDArray, scale: str) -> npt.NDArray:
    """The linear predictor at which ``ff = p`` (``sf = 1 - p``), the
    inverse of ``_sf_from_eta``: ``-inf`` at ``p = 0``, ``inf`` at
    ``p = 1``."""
    if scale == "hazard":
        return np.log(-np.log1p(-p))
    if scale == "odds":
        return np.log(p) - np.log1p(-p)
    return _ndtri(p)


#: The link scale's functions under the names other packages import
#: (the Bayesian fits, :mod:`surpyval.bayes.spline`).
scale_terms = _scale_terms
sf_from_eta = _sf_from_eta
eta_of_probability = _eta_of_probability


def _fill(values: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """``values`` (one row per point ``inside``) at every point, 0 (to be
    overwritten) outside."""
    out = np.zeros((inside.size,) + values.shape[1:])
    out[inside] = values
    return out


def _lowest_slope(knots: np.ndarray, gamma: np.ndarray) -> tuple[float, float]:
    """The spline's lowest slope in log time over the whole line, and the
    log time where it is. Below the first knot the slope is ``gamma_1``,
    beyond the last a constant, and between two knots a quadratic in log
    time (the basis is cubic there), whose minimum is at an end of the
    stretch or at its vertex: exact, with no grid."""
    lowest, where = np.inf, float(knots[0])
    ends = np.array([knots[0], knots[-1]])
    for lx, s in zip(ends, rcs_deriv(ends, knots) @ gamma):
        if s < lowest:
            lowest, where = float(s), float(lx)
    for a, b in zip(knots[:-1], knots[1:]):
        pts = np.array([a, 0.5 * (a + b), b])
        quad_a, quad_b, _ = np.polyfit(pts, rcs_deriv(pts, knots) @ gamma, 2)
        if quad_a > 0:
            vertex = -quad_b / (2.0 * quad_a)
            if a < vertex < b:
                s = float((rcs_deriv(np.array([vertex]), knots) @ gamma)[0])
                if s < lowest:
                    lowest, where = s, float(vertex)
    return lowest, where


def falls(
    knots: np.ndarray, gamma: np.ndarray
) -> tuple[float, float, str] | None:
    """Whether the spline's coefficients ``gamma`` are no survival
    distribution, by its lowest slope in log time (:func:`_lowest_slope`,
    exact): ``(slope, time, what the cumulative hazard does there)``, or
    ``None`` where they are one. The spline must not fall anywhere, and must
    rise beyond both boundary knots. The one rule of ``with_params`` and of
    the fits; covariates that shift the spline leave its slope."""
    lowest, where = _lowest_slope(knots, gamma)
    at_end = where in (knots[0], knots[-1])
    if lowest < 0 or (at_end and lowest <= 0):
        does = "decrease" if lowest < 0 else "stop rising"
        return lowest, float(np.exp(where)), does
    return None


class FallingCurveError(ValueError):
    """A spline fit whose best coefficients are no survival distribution, or
    of no cumulative intensity (``SplineNHPP``): ``neg_ll`` is their negative
    log-likelihood, where it is known."""

    neg_ll: float = np.nan


_FALLING_ALLOWED: ContextVar[bool] = ContextVar(
    "surpyval_falling_spline_allowed", default=False
)


@contextlib.contextmanager
def falling_curve_allowed() -> Iterator[None]:
    """Inside, a spline fit whose best coefficients are no survival
    distribution is returned, its ``maximum`` ``"unverified"``, instead of
    refused: for a caller that only starts a search of its own from it (a
    regression, a Bayesian fit)."""
    token = _FALLING_ALLOWED.set(True)
    try:
        yield
    finally:
        _FALLING_ALLOWED.reset(token)


def refuse_falling(
    knots: np.ndarray, gamma: np.ndarray, neg_ll: float, given: bool | None
) -> bool:
    """Refuse a fit at ``gamma`` where it is no survival distribution
    (:func:`falls`), advising a smaller ``df``, or other ``knots`` where
    they were ``given``. Inside :func:`falling_curve_allowed` nothing is
    refused: returns whether it falls."""
    found = falls(knots, gamma)
    if found is None:
        return False
    if _FALLING_ALLOWED.get():
        return True
    slope, time, does = found
    fewer = (
        "Give fewer or other knots, further from that time"
        if given
        else "Fit with a smaller df (df=1 has no internal knot and cannot "
        "fall)"
    )
    # (the first 120 characters are the same for every such fit, so that a
    # bootstrap counts its refits refused for this as one cause)
    error = FallingCurveError(
        "The spline that fits these data best is not a survival "
        "distribution: its survival curve would rise with time in places. "
        f"Its cumulative hazard would {does} at time {time:.4g} (the "
        f"spline's slope in log time is {slope:.3g} there): the likelihood "
        "holds the curve up at the failures only, not between them. The "
        f"spline has more knots than the data support. {fewer}."
    )
    error.neg_ll = float(neg_ll)
    raise error


class RoystonParmarModel(
    ResidualMeansMixin,
    ParameterBoundsMixin,
    InformationCriteriaMixin,
    SerialisableMixin,
):
    """A fitted Royston-Parmar flexible parametric model.

    Carries the spline ``knots``, the coefficients ``params`` (``gamma``), the
    link ``scale``, and (for a maximum-likelihood fit) the coefficient
    covariance for confidence bounds. Exposes the usual distribution surface:
    :meth:`sf`, :meth:`ff`, :meth:`hf`, :meth:`Hf`, :meth:`df`, :meth:`qf`,
    :meth:`random`, :meth:`mean`, :meth:`mrl`, :meth:`rmst` and :meth:`cb`.

    Examples
    --------
    ``RoystonParmar.fit`` returns one. Here with one internal knot
    (``df=2``) on the Rossi recidivism data, where ``arrest`` is 1 for an
    arrest (so the censoring flag is ``1 - arrest``):

    >>> from surpyval import RoystonParmar
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> x, c = df["week"].values, 1 - df["arrest"].values
    >>> model = RoystonParmar.fit(x, c=c, df=2)
    >>> model.params.round(4)
    array([-6.965 ,  1.5595,  0.0405])
    >>> model.sf([20, 52]).round(4)
    array([0.9182, 0.7365])
    >>> model.cb([20, 52]).round(4)
    array([[0.8915, 0.9386],
           [0.6923, 0.7754]])
    """

    def __init__(self) -> None:
        self.scale = "hazard"
        self.knots = np.array([])
        self.params = np.array([])
        self._covariance: "np.ndarray | None" = None
        self.support = (0.0, np.inf)
        self.n = 0
        self.n_events = 0
        self._neg_ll = 0.0
        # The sample size of bic() (see ic_sample_size), from the data at
        # fit time.
        self._ic_n = 0.0
        # What the fit reached, one of ``MAXIMUM_STATES``
        # (``surpyval.utils.no_maximum``), as its warnings say; "unknown"
        # for a model restored from a dict saved without it.
        self.maximum = "unknown"
        # The most that the log-likelihood can be below its maximum, where
        # that is proven (``maximum`` is then "verified")
        self.maximum_gap: "float | None" = None
        # The negative log-likelihood of the spline coefficients the fit
        # minimised; not saved.
        self._objective: Any = None
        # The data of the fit (``fit``), for the likelihood-ratio and
        # bootstrap bounds; not saved by to_dict.
        self._data: Any = None

    def __getstate__(self) -> dict:
        # The kept likelihood-ratio searches and bootstrap refits hold
        # closures over the model; they are rebuilt where asked for.
        state = dict(self.__dict__)
        state.pop("_lr_search", None)
        state.pop("_refit_bounds", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: the spline
        coefficients ``gamma_0``, ``gamma_1``, ..., as the summary prints
        them."""
        return [f"gamma_{i}" for i in range(len(self.params))]

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows (and columns) of :meth:`covariance`, in
        its order: the spline coefficients ``gamma_0``, ``gamma_1``, ...,
        the same as :attr:`parameter_names` (every coefficient is
        estimated, and nothing else is). :meth:`with_params` takes a
        vector in this order.

        Examples
        --------
        >>> from surpyval import RoystonParmar, Weibull
        >>> x = Weibull.random(200, 10, 2, random_state=1)
        >>> RoystonParmar.fit(x, df=2).covariance_names
        ['gamma_0', 'gamma_1', 'gamma_2']
        """
        return list(self.parameter_names)

    def _declared_bounds(self) -> list:
        """Each spline coefficient is unbounded on its own (the spline
        must not fall, a joint constraint ``with_params`` checks)."""
        return [(None, None)] * len(self.parameter_names)

    def _estimates(self) -> np.ndarray:
        """The fitted coefficients in the order of
        :attr:`covariance_names` (a copy of ``params``)."""
        return np.array(self.params, dtype=float)

    def with_params(self, params: npt.ArrayLike) -> "RoystonParmarModel":
        """
        The same spline -- its knots, link ``scale`` and ``unit`` -- with
        other coefficients: for drawing a fit's coefficients from its
        covariance and carrying them into a prediction, say.

        The knots are the fit's (they were placed from its data, so they
        are part of the model, not of the coefficients). The model
        returned has no data, covariance or fitted likelihood, since those
        belong to the fit of the original coefficients: ``cb``,
        ``standard_errors``, ``neg_ll``, ``aic`` and ``bic`` are not
        available on it, while ``sf``, ``ff``, ``hf``, ``Hf``, ``df``,
        ``qf``, ``random`` and ``mean`` are. A fit with weights has none
        either: the model is just the spline at these coefficients.

        Parameters
        ----------
        params : array like
            The spline coefficients, one per knot, in the order of
            :attr:`covariance_names` (as a draw from :meth:`covariance`
            comes).

        Returns
        -------
        RoystonParmarModel
            A model built from the coefficients.

        Raises
        ------
        ValueError
            Where ``params`` has the wrong length or a value that is not
            finite, or where the coefficients are not a survival
            distribution: the spline must not fall anywhere in log time
            (its slope is the hazard's shape), and must rise beyond both
            boundary knots, or the cumulative hazard would decrease
            somewhere or the survival would not run from 1 to 0. A draw
            from the covariance of a fit to little data can do that; the
            message says where. Such a draw is to be left out (and
            counted); where many are, the spline has more knots than the
            data support, and a fit with a smaller ``df`` is the remedy.

        Examples
        --------
        >>> from surpyval import RoystonParmar
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = RoystonParmar.fit(x, c=c, df=2)
        >>> same = model.with_params(model._estimates())
        >>> bool((same.sf([20, 52]) == model.sf([20, 52])).all())
        True
        >>> other = model.with_params([-7.0, 1.6, 0.04])
        >>> other.sf([20, 52]).round(4)
        array([0.9112, 0.706 ])
        """
        names = self.covariance_names
        try:
            values = np.asarray(params, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                "'params' must be numbers, the spline coefficients {}; "
                "got {!r}.".format(names, params)
            ) from None
        if values.ndim != 1 or values.size != len(names):
            raise ValueError(
                "'params' must be a flat vector of {} spline coefficients, "
                "one per knot, in the order of covariance_names {}; got "
                "shape {}.".format(len(names), names, np.shape(values))
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"'params' must be finite; got {values.tolist()}."
            )
        knots = np.array(self.knots, dtype=float)
        found = falls(knots, values)
        if found is not None:
            raise ValueError(
                "These coefficients are not a survival distribution: the "
                "spline's slope in log time is {:.3g} at time {:.4g} (it "
                "must not fall anywhere, and must rise beyond the boundary "
                "knots), so the cumulative hazard would {} there. Leave "
                "this draw out (and count it); if many draws are left out, "
                "the spline has more knots than the data support: fit with "
                "a smaller df.".format(*found)
            )
        out = type(self)()
        out.scale = self.scale
        out.knots = knots
        out.params = values.copy()
        out.unit = self.unit
        out._neg_ll = None  # type: ignore[assignment]
        out._ic_n = None
        out.maximum = "not applicable"
        return out

    def _ic_sample_size_from_data(self) -> float:
        # Only a model built from coefficients has neither the data's
        # sample size nor a stored one.
        raise ValueError(
            "This information criterion needs the data the model was "
            "fitted to, which this model does not have (it was built from "
            "parameters)"
        )

    # -- linear predictor --------------------------------------------------

    # The spline at the query times, each time's sum in a fixed order
    # (``fixed_order_dot``), so permuting the query permutes the result
    # to the last bit.
    def _eta(self, t: np.ndarray) -> np.ndarray:
        B = rcs_basis(np.log(np.asarray(t, dtype=float)), self.knots)
        return fixed_order_dot(B, self.params)

    def _eta_deriv(self, t: np.ndarray) -> np.ndarray:
        B = rcs_deriv(np.log(np.asarray(t, dtype=float)), self.knots)
        return fixed_order_dot(B, self.params)

    # -- distribution functions -------------------------------------------

    @keeps_query_shape
    def sf(self, x: Any) -> np.ndarray:
        """Survival function at ``x``: 1 at and before time 0 (the spline
        is in ``log x``, which does not exist there, so this came back nan)
        and 0 at infinity, as in the likelihood."""
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            out = _sf_from_eta(self._eta(x), self.scale)
        out = np.where(x <= 0.0, 1.0, out)
        return np.where(np.isposinf(x), 0.0, out)

    @keeps_query_shape
    def ff(self, x: Any) -> np.ndarray:
        """Failure (CDF) function ``1 - sf(x)``."""
        return 1.0 - self.sf(x)

    @keeps_query_shape
    def Hf(self, x: Any) -> np.ndarray:
        """Cumulative hazard ``-log sf(x)``."""
        # + 0.0 turns the -0.0 of -log(1) at x <= 0 into 0.0
        with np.errstate(divide="ignore"):  # inf at infinity
            return -np.log(self.sf(x)) + 0.0

    @keeps_query_shape
    def hf(self, x: Any) -> np.ndarray:
        """Hazard rate ``df(x) / sf(x)``: 0 at and before time 0, and at
        infinity its limit along the spline, quietly.

        It is taken as one exponential of the logs of its terms, which
        keeps its value where the density and the survival have both
        underflowed in the tail (a 0/0 there, nan with a warning).
        Beyond the last knot the spline is linear in ``log x``, with
        slope ``s``, so on the hazard scale the hazard there is a
        Weibull's of shape ``s``, and its limit is ``inf`` for ``s > 1``,
        0 for ``s < 1`` and the constant itself for ``s = 1``; on the odds
        and normal scales it falls to 0, as a LogLogistic's and a
        LogNormal's do. Infinity was 0/0 too (#777)."""
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            eta = self._eta(x)
            log_S, log_negdS = _scale_terms(eta, self.scale)
            # log(-dS/deta / S): eta itself on the hazard scale, where S
            # underflows first
            log_ratio = eta if self.scale == "hazard" else log_negdS - log_S
            out = np.exp(log_ratio + np.log(self._eta_deriv(x)) - np.log(x))
        out = np.where(x <= 0.0, 0.0, out)
        if np.any(np.isposinf(x)):
            out = np.where(np.isposinf(x), self._hf_at_infinity(), out)
        return out

    def _hf_at_infinity(self) -> float:
        """The hazard's limit at infinity (see :meth:`hf`): the spline's
        slope in ``log x`` beyond the last knot, ``s``, is constant there
        (the restricted cubic spline is linear), read at that knot; nan
        for a spline that falls there, where the density is not
        defined."""
        last = self.knots[-1:]
        with np.errstate(all="ignore"):
            s = float((rcs_deriv(last, self.knots) @ self.params)[0])
            if not s >= 0.0:
                return np.nan
            if self.scale != "hazard" or s < 1.0:
                return 0.0
            if s > 1.0:
                return np.inf
            # s = 1: exp(eta(x) - log x), the same at every x past the knot
            eta = float((rcs_basis(last, self.knots) @ self.params)[0])
            return float(np.exp(eta - last[0]))

    @keeps_query_shape
    def df(self, x: Any) -> np.ndarray:
        """Density at ``x``, from the derivative of the spline."""
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            eta = self._eta(x)
            sp = self._eta_deriv(x)
            _, log_negdS = _scale_terms(eta, self.scale)
            out = np.exp(log_negdS + np.log(sp) - np.log(x))
        # Nothing fails at or before time 0 (nan there before), nor at
        # infinity; with sf = 1 there, hf and Hf are 0 too.
        return np.where((x <= 0.0) | np.isposinf(x), 0.0, out)

    @keeps_query_shape
    def qf(self, p: Any) -> np.ndarray:
        """Quantile function: the time at which ``ff(x) = p``; 0 at
        ``p = 0`` and ``inf`` at ``p = 1``.

        Solved for every probability at once on the link scale, where
        the spline is: the linear predictor that gives ``ff = p`` is
        found in log time, in closed form beyond the boundary knots
        (where the spline is a straight line) and between them by
        ``solve_bracketed``, to a relative precision of about ``1e-15``
        in time. A ``brentq`` per probability on ``sf`` took 1-3 s for
        2000 draws (#595), and lost precision for a ``p`` near 0, where
        ``sf`` rounds to 1."""
        p = np.asarray(p, dtype=float)
        out = np.full(p.shape, np.nan)
        # As for the other parametric models: NaN, with a warning, where
        # p is outside [0, 1]; the root finder raised a bare scipy error
        # (#576). A missing probability has a missing quantile; the root
        # finder raised on it (#382).
        outside = warn_outside_unit_interval(p)
        valid = ~np.isnan(p) & ~outside
        with np.errstate(divide="ignore"):
            target = _eta_of_probability(p[valid], self.scale)
        out[valid] = np.exp(self._log_time_of_eta(target))
        return out

    def _log_time_of_eta(self, target: npt.NDArray) -> npt.NDArray:
        """The log times at which the linear predictor reaches each
        ``target``. Beyond the boundary knots the spline is linear in log
        time with the slope it has at the knot, so those are closed form
        (a slope that is not positive never reaches them: NaN); between
        the knots they are solved together, by ``solve_bracketed``."""
        k_lo, k_hi = self.knots[0], self.knots[-1]
        ends = np.array([k_lo, k_hi])
        e_lo, e_hi = rcs_basis(ends, self.knots) @ self.params
        s_lo, s_hi = rcs_deriv(ends, self.knots) @ self.params
        out = np.full(target.shape, np.nan)
        below = target <= e_lo
        above = ~below & (target >= e_hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            if s_lo > 0:
                out[below] = k_lo + (target[below] - e_lo) / s_lo
            if s_hi > 0:
                out[above] = k_hi + (target[above] - e_hi) / s_hi
        inside = np.flatnonzero(~below & ~above)
        if inside.size:

            def gap(lx: npt.NDArray, sel: npt.NDArray) -> npt.NDArray:
                eta = fixed_order_dot(rcs_basis(lx, self.knots), self.params)
                return eta - target[inside[sel]]

            # Absolute in log time: relative in time.
            out[inside] = solve_bracketed(
                gap,
                np.full(inside.size, k_lo),
                np.full(inside.size, k_hi),
                e_lo - target[inside],
                e_hi - target[inside],
                xtol=4 * np.finfo(float).eps,
            )
        return out

    def random(self, size: int, *, random_state: Any = None) -> np.ndarray:
        """Draw ``size`` random lifetimes (by inverting ``ff``).

        ``random_state`` (an int or a ``numpy.random.Generator``) gives a
        draw of its own, which neither depends on nor advances numpy's
        global stream; ``None`` (the default) draws from the global
        stream, so ``np.random.seed`` reproduces it."""
        if random_state is None:
            u = np.random.uniform(0, 1, size)
        else:
            u = as_generator(random_state).uniform(0, 1, size)
        return self.qf(u)

    def mean(self, tau: "float | None" = None) -> float:
        """Mean life, by integrating the survival function; infinite where
        that falls no faster than ``1 / t``. With a horizon ``tau`` it is
        the mean of the life up to it, the estimate of :meth:`rmst`
        alone."""
        from surpyval.univariate.regression.tvc_path import integrate_life

        if tau is not None:
            t = self._rmst_horizons(tau, "mean")
            return float(self._rmst_values(t)[0])
        settled = life_left(self.params, self.knots, self.scale, 0.0)
        if settled is not None:
            return settled
        return integrate_life(self.sf, 0.0, self.Hf)

    @keeps_query_shape
    def mrl(self, x: Any) -> np.ndarray:
        r"""
        The mean residual life at the ages ``x``, the expected remaining
        life of a unit that has reached one,
        :math:`\int_x^\infty S(u)\, du / S(x)`: the :meth:`mean` at age 0,
        and infinite where that is. Like it, it takes the survival to 0
        along the straight line past the last event.

        Examples
        --------
        >>> from surpyval import RoystonParmar, Weibull
        >>> x = Weibull.random(200, 10, 2, random_state=1)
        >>> model = RoystonParmar.fit(x, df=2)
        >>> model.mrl([0, 5, 10]).round(1)
        array([9. , 5.4, 3.8])

        See Also
        --------
        mrl_cb : confidence bounds on it.
        """
        from surpyval.univariate.regression.tvc_path import integrate_life

        def log_sf(t: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                out = _scale_terms(self._eta(t), self.scale)[0]
            return np.where(t <= 0.0, 0.0, out)

        def left(age: float) -> float:
            settled = life_left(self.params, self.knots, self.scale, age)
            if settled is not None:
                return settled
            here = float(log_sf(np.array([age]))[0])
            if not np.isfinite(here):
                return np.nan
            return integrate_life(
                lambda more: np.exp(log_sf(age + more) - here),
                0.0,
                lambda more: here - log_sf(age + more),
            )

        ages = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        return np.array(
            [
                (
                    left(max(age, 0.0)) + max(-age, 0.0)
                    if np.isfinite(age)
                    else np.nan
                )
                for age in ages
            ]
        )

    def _rmst_values(self, taus: np.ndarray) -> np.ndarray:
        """The restricted means at ``taus``, the area under ``sf`` to each
        on panels graded towards 0."""
        from surpyval.univariate.regression.tvc_path import integrate_to

        return np.array([integrate_to(self.sf, tau) for tau in taus])

    def _bounds_of(self, *asked: Any) -> np.ndarray:
        """:func:`._royston_bounds._bounds_of` of this model."""
        return _royston_bounds._bounds_of(self, *asked)

    def _times(self) -> Any:
        data = self._data
        if data is None:
            return None
        return np.concatenate(rows_as_read(data.x, data.c, data.t)[:2])

    def _asked_bound(
        self, name: str, method: Any, alpha_ci: float, bound: str
    ) -> str:
        return self._bound_kind(name, method, alpha_ci, bound, depth=2)

    # -- confidence bounds -------------------------------------------------

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: Any,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """Confidence bound on a function, via the linear predictor.

        The bound is formed on the (unbounded) linear predictor ``eta`` and
        then pushed through the link, so ``sf`` / ``ff`` bounds stay in
        ``(0, 1)``: by the delta method (``method="wald"``, the default),
        its variance ``B Sigma B'`` from the covariance; by the profile
        likelihood ratio (``"lr"``), the extreme of ``eta`` over the
        likelihood-ratio region (Meeker & Escobar 1998, section 8.3.2); or
        by the case bootstrap's percentile or BCa interval
        (``"bootstrap"``, ``"bca"``: ``n_boot`` refits on the fit's knots
        and scale, seeded by ``random_state``).
        ``S`` is monotone decreasing in ``eta`` on every scale. At and
        before time 0, and at infinity, there is no spline (it is in
        ``log x``): both ends of the band are ``sf`` there, 1 and 0.

        Parameters
        ----------
        x : array like or scalar
            The times at which to bound the function.
        on : {'sf', 'ff', 'Hf'}, optional
            The function to bound (``'R'`` and ``'F'`` are aliases of
            ``'sf'`` and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]`` on the last axis; a
            one-sided bound at ``alpha_ci`` is the matching end of the
            two-sided bound at ``2 * alpha_ci``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.
        """
        method = check_bound_method(
            self, "cb", method, ("wald", "lr", "bootstrap", "bca")
        )
        check_alpha_ci(alpha_ci)
        cov = self.covariance() if method == "wald" else None
        check_option("on", on, ("sf", "R", "ff", "F", "Hf"))
        # An unknown bound (say 'both') used to be taken as 'upper' (#415).
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        asked = bound
        # ff = 1 - sf and Hf = -log(sf) decrease in sf, so their lower
        # bound is the transformed upper bound on sf, and vice versa. The
        # one-sided bounds used to return the other side (#415).
        if on in ("ff", "F", "Hf") and bound != "two-sided":
            bound = "upper" if bound == "lower" else "lower"
        x = np.atleast_1d(np.asarray(x, dtype=float))
        # The spline is in log x, which does not exist at or before time 0
        # (nor at infinity): there the band is the survival itself, 1 (0 at
        # infinity), as sf gives. It was nan (#760).
        inside = np.isfinite(x) & (x > 0.0)
        edge = np.where(np.isposinf(x), 0.0, np.where(np.isnan(x), x, 1.0))
        B = rcs_basis(np.log(np.where(inside, x, 1.0)), self.knots)
        eta = fixed_order_dot(B, self.params)
        # S falls as eta rises on every scale: the lower bound on S is
        # eta's upper bound, and S's two-sided bound is eta's reversed.
        side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        if method == "wald":
            assert cov is not None
            var = np.einsum("ij,jk,ik->i", B, cov, B)
            se = np.sqrt(np.maximum(var, 0.0))
            if side == "two-sided":
                z = _ndtri(1.0 - alpha_ci / 2.0)
                eta_b = np.column_stack([eta - z * se, eta + z * se])
            else:
                z = _ndtri(1.0 - alpha_ci)
                eta_b = eta + (z if side == "upper" else -z) * se
        elif method == "lr":
            from surpyval._likelihood_ratio.check import bound_as_asked

            with bound_as_asked(asked):
                eta_b = _royston_bounds.lr_eta(self, B[inside], alpha_ci, side)
            eta_b = _fill(
                eta_b if side == "two-sided" else eta_b[:, 0], inside
            )
        else:
            eta_b = _royston_bounds.boot_eta(
                self, B[inside], method, alpha_ci, side, n_boot, random_state
            )
            eta_b = _fill(eta_b, inside)
        band = _sf_from_eta(eta_b, self.scale)
        if side == "two-sided":
            band = band[:, ::-1]
        band[~inside] = (
            edge[~inside, None] if band.ndim == 2 else edge[~inside]
        )

        if on in ("sf", "R"):
            return band
        if on in ("ff", "F"):
            return 1.0 - (band[:, ::-1] if band.ndim == 2 else band)
        # 0.0 - log: where a bound is 1, -log(1) is -0.0 (#746).
        with np.errstate(divide="ignore"):  # inf where a bound is 0
            return 0.0 - np.log(band[:, ::-1] if band.ndim == 2 else band)

    def _bound_kind(
        self,
        name: str,
        method: Any,
        alpha_ci: float,
        bound: str,
        depth: int = 1,
    ) -> str:
        """The checks of a bound method, and its ``method``; ``depth`` is
        ``warn_past_tested``'s."""
        method = check_bound_method(
            self, name, method, ("wald", "lr", "bootstrap", "bca")
        )
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method, depth=depth)
        return method

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the quantile :meth:`qf` at each probability
        ``p`` (the B10 life at ``p=0.1``), on the log of the time.

        - ``method="wald"`` (the default): the delta method, from
          :meth:`covariance`.
        - ``"lr"``: the likelihood-ratio bound, the earliest and latest
          quantile over the coefficients that the data do not reject.
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of the quantiles of the refits, as for :meth:`cb`.

        Past the last event the spline is a straight line in log time, so
        a quantile there rests on that line as well as on the data.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure; the bounds are ``nan`` at 0 and
            1, whose times are 0 and infinite, and, with a warning, outside
            them.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The number of the bootstrap's refits (default 1000) and their
            seed.

        Examples
        --------
        >>> from surpyval import RoystonParmar, Weibull
        >>> x = Weibull.random(200, 10, 2, random_state=1)
        >>> model = RoystonParmar.fit(x, df=2)
        >>> model.quantile_cb([0.1, 0.5]).round(2)
        array([[3.05, 4.17],
               [7.72, 9.13]])
        >>> model.quantile_cb(0.1, bound="lower", method="lr").round(2)
        np.float64(3.07)
        """
        from surpyval._function_bounds import within_one

        check_alpha_ci(alpha_ci)
        method = self._bound_kind("quantile_cb", method, alpha_ci, bound)
        return _royston_bounds.quantile_cb(
            self,
            within_one(p),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )

    @wald_needs_a_maximum
    def mean_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on the :meth:`mean` life. The arguments are those
        of :meth:`quantile_cb`.

        The mean takes the survival to 0 along the straight line past the
        last event, so where many units outlast the data it rests on that
        line: a quantile inside the data, such as the median, does not. A
        mean that is infinite (on ``scale="odds"``, a survival that falls
        no faster than ``1 / t``) has no Wald bound: ``nan``, with a
        warning; ``"lr"`` and the bootstraps give its lower bound where the
        data allow a finite one.

        Returns
        -------
        numpy array or float
            ``[lower, upper]``, or the one bound asked for.

        Examples
        --------
        >>> from surpyval import RoystonParmar, Weibull
        >>> x = Weibull.random(200, 10, 2, random_state=1)
        >>> model = RoystonParmar.fit(x, df=2)
        >>> model.mean_cb().round(2)
        array([8.38, 9.64])
        """
        check_alpha_ci(alpha_ci)
        method = self._bound_kind("mean_cb", method, alpha_ci, bound)
        return _royston_bounds.mean_cb(
            self, method, alpha_ci, bound, n_boot, random_state
        )[0]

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
        Confidence bounds on one of the spline's coefficients, by its
        ``name`` in :attr:`parameter_names`. With ``df=1`` and
        ``scale="hazard"`` the model is a Weibull and ``gamma_1`` its shape;
        with more knots a coefficient is a part of a curve, and
        :meth:`cb` bounds the curve itself. The other arguments are those of
        :meth:`quantile_cb`.

        Returns
        -------
        numpy array
            ``[lower, upper]``, or the one bound, ``[value]``.

        Examples
        --------
        >>> from surpyval import RoystonParmar, Weibull
        >>> x = Weibull.random(200, 10, 2, random_state=1)
        >>> model = RoystonParmar.fit(x, df=1)
        >>> model.param_cb("gamma_1").round(3)
        array([1.857, 2.297])
        """
        check_alpha_ci(alpha_ci)
        if name not in self.parameter_names:
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of "
                f"{self.parameter_names}"
            )
        method = self._bound_kind("param_cb", method, alpha_ci, bound)
        return _royston_bounds.param_cb(
            self, name, method, alpha_ci, bound, n_boot, random_state
        )

    # -- information criteria (InformationCriteriaMixin) -------------------
    # neg_ll(), log_likelihood, aic(), aic_c() and bic(), the last two with
    # the sample size every SurPyval BIC uses (``_ic_n``, from the data at
    # fit time; see ic_sample_size).

    @property
    def k(self) -> int:  # type: ignore[override]
        return len(self.params)

    @says_its_state
    def covariance(self) -> np.ndarray:
        """The spline coefficients' covariance, in the order of ``params``
        (#605). It was an attribute before v0.23.

        Raises a ``ValueError`` where the model has none (its information
        was singular, or it was built from coefficients by
        :meth:`with_params`)."""
        if self._covariance is None:
            if self.maximum == "not applicable":
                raise no_covariance_error(
                    "it was built from coefficients, not fitted"
                )
            raise no_covariance_error()
        return np.asarray(self._covariance)

    @says_its_state
    def standard_errors(self) -> np.ndarray:
        """The spline coefficients' standard errors, the square roots of
        the diagonal of ``covariance()`` in the order of ``params``
        (``nan`` where a variance is not positive; #613).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import RoystonParmar, Weibull
        >>> x = Weibull.random(200, 10, 2, random_state=1)
        >>> model = RoystonParmar.fit(x, df=2)
        >>> model.standard_errors().shape
        (3,)
        """
        return standard_errors_of(self.covariance())

    def summary(self, alpha_ci: float = 0.05) -> "pd.DataFrame":
        """
        The coefficient table, in the layout of the regression models'
        :meth:`summary` (#662): each spline coefficient ``gamma_j`` with
        its standard error, a two-sided ``1 - alpha_ci`` Wald interval and
        the Wald ``z`` and p-value; ``exp(coef)`` and its bounds are
        ``nan`` (a spline coefficient is not a log ratio). Without a
        covariance the standard errors, intervals and tests are ``nan``.
        The text summary (scale, knots, likelihood) is the model's
        ``repr``.

        .. versionchanged:: 0.24
           Returns a ``DataFrame``; it returned the text ``repr`` prints.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            One row per coefficient, indexed by name.

        Examples
        --------
        >>> from surpyval import RoystonParmar, Weibull
        >>> x = Weibull.random(200, 10, 2, random_state=1)
        >>> model = RoystonParmar.fit(x, df=2)
        >>> list(model.summary().index)
        ['gamma_0', 'gamma_1', 'gamma_2']
        """
        check_alpha_ci(alpha_ci)
        from surpyval.univariate.regression._summary import (
            coefficient_table,
        )

        params = np.asarray(self.params, dtype=float)
        se = np.full(params.shape, np.nan)
        if self._covariance is not None:
            se = self.standard_errors()
        names = [f"gamma_{i}" for i in range(params.size)]
        table = coefficient_table(names, params, se, alpha_ci, exp=False)
        table.index.name = "name"
        return table

    def __repr__(self) -> str:
        lines = [
            "Royston-Parmar Flexible Parametric Model",
            "========================================",
            f"Scale               : {self.scale}",
            f"Knots (log-time)    : {np.round(self.knots, 4).tolist()}",
            f"Internal knots      : {len(self.knots) - 2}",
        ]
        if self._neg_ll is None:  # built from coefficients
            lines.append("Fitted              : no (given coefficients)")
        else:
            lines += [
                f"Observations        : {self.n}  (events {self.n_events})",
                f"log-likelihood      : {-self._neg_ll:.4f}",
                f"AIC / BIC           : {self.aic():.2f} / {self.bic():.2f}",
            ]
        lines.append("Coefficients        :")
        for i, g in enumerate(self.params):
            lines.append(f"    gamma_{i:<3}: {g:.6g}")
        return "\n".join(lines)

    # -- serialisation -----------------------------------------------------

    _model_tag = "RoystonParmarModel"
    _model_kind = "a Royston-Parmar model"
    _fields = (
        Field("scale"),
        Field("knots", ARRAY),
        Field("params", ARRAY),
        Field("n", INT, default=0),
        Field("n_events", INT, default=0),
        # None for a model built from coefficients (with_params)
        Field("_neg_ll", NATIVE.reading(float), default=0.0),
        Maximum(),
        Field(
            "ic_n",
            get=lambda model: model._ic_sample_size_or_none(),
            restore=lambda model, model_dict: model._restore_ic_n(model_dict),
        ),
        Field("covariance", ARRAY, attr="_covariance", optional=True),
    )

    def _restore_ic_n(self, model_dict: dict) -> None:
        if "ic_n" in model_dict:
            self._ic_n = self._restored_ic_n(model_dict)
        else:
            # Written before the sample size was stored: the exact failures
            # are the only failures the dict records.
            self._ic_n = ic_sample_size([0], [self.n_events], n_rows=self.n)


def _window_kinds(
    low: npt.NDArray, high: npt.NDArray, n: npt.NDArray
) -> "list[tuple]":
    """The windows that cut off some lives, by which ends they have: the
    ages at which they open and close (``None`` for no such end) and the
    units seen through them."""
    opens, closes = low > 0, np.isfinite(high)
    kinds = (
        (opens & ~closes, True, False),
        (~opens & closes, False, True),
        (opens & closes, True, True),
    )
    return [
        (low[at] if start else None, high[at] if end else None, n[at])
        for at, start, end in kinds
        if at.any()
    ]


class _SplineNegLL:
    """The negative log-likelihood of the spline coefficients ``g``.

    An object rather than a closure over the fit's basis matrices, so the
    fitted model, which keeps it as ``_objective``, pickles (#573). Each
    group of arrays is a kind of row (its basis matrices are ``None``
    when the data have none of that kind)."""

    def __init__(
        self,
        scale: str,
        knots: npt.NDArray,
        observed: tuple,
        right: tuple,
        left: tuple,
        interval: tuple,
        truncated: tuple,
    ) -> None:
        self.scale = scale
        self.knots = knots
        self.observed = observed
        self.right = right
        self.left = left
        self.interval = interval
        self.truncated = truncated

    def __call__(self, g: npt.NDArray) -> Any:
        scale, knots = self.scale, self.knots
        B_o, Bd_o, n_o, lx_o = self.observed
        B_r, n_r = self.right
        B_l, n_l = self.left
        B_il, B_ir, n_i = self.interval
        x_tl, x_tr, n_t = self.truncated
        ll = 0.0
        if B_o is not None:  # events: log f = log(-dS) + log s' - log t
            eta = B_o @ g
            sp = Bd_o @ g
            _, log_negdS = _scale_terms(eta, scale)
            ll = ll + anp.sum(n_o * (log_negdS + anp.log(sp) - lx_o))
        if B_r is not None:  # right-censored: log S
            log_S_r, _ = _scale_terms(B_r @ g, scale)
            ll = ll + anp.sum(n_r * log_S_r)
        if B_l is not None:  # left-censored: log F = log(1 - S)
            ll = ll + anp.sum(n_l * _log_ff_from_eta(B_l @ g, scale))
        if B_il is not None:  # interval-censored: log(S(l) - S(r))
            ll = ll + anp.sum(n_i * _log_between(B_il @ g, B_ir @ g, scale))
        if x_tl.size:  # truncation: divide by P(entry <= T <= exit)
            for low, high, n in _window_kinds(x_tl, x_tr, n_t):
                ends: list[Any] = [
                    None if x is None else rcs_basis(np.log(x), knots) @ g
                    for x in (low, high)
                ]
                if ends[1] is None:
                    log_p = _scale_terms(ends[0], scale)[0]
                elif ends[0] is None:
                    log_p = _log_ff_from_eta(ends[1], scale)
                else:
                    log_p = _log_between(ends[0], ends[1], scale)
                ll = ll - anp.sum(n * log_p)
        return -ll


def spline_objective(data: Any, knots: npt.NDArray, scale: str) -> Any:
    """The negative log-likelihood of the spline coefficients for
    ``data`` (a ``SurpyvalData``) on ``knots`` (log time) and ``scale``:
    what :meth:`RoystonParmar_.fit` minimises, and what a Bayesian fit
    multiplies its priors by."""
    x_o, n_o = data.x_o, data.n_o.astype(float)
    x_r, n_r = data.x_r, data.n_r.astype(float)
    x_l, n_l = data.x_l, data.n_l.astype(float)
    x_il, x_ir, n_i = data.x_il, data.x_ir, data.n_i.astype(float)
    x_tl, x_tr, n_t = data.x_tl, data.x_tr, data.n_t.astype(float)
    lx_o = np.log(x_o) if x_o.size else x_o
    B_o = rcs_basis(lx_o, knots) if x_o.size else None
    Bd_o = rcs_deriv(lx_o, knots) if x_o.size else None
    B_r = rcs_basis(np.log(x_r), knots) if x_r.size else None
    B_l = rcs_basis(np.log(x_l), knots) if x_l.size else None
    B_il = rcs_basis(np.log(x_il), knots) if x_il.size else None
    B_ir = rcs_basis(np.log(x_ir), knots) if x_ir.size else None
    return _SplineNegLL(
        scale,
        knots,
        (B_o, Bd_o, n_o, lx_o),
        (B_r, n_r),
        (B_l, n_l),
        (B_il, B_ir, n_i),
        (x_tl, x_tr, n_t),
    )


def _refuse_gathered(data: Any) -> None:
    """Refuse data that one failure time explains: every row's range holds
    it. The straight lines in log time are among the splines: the Weibulls
    on the hazard scale, the LogLogistics on the odds scale, the LogNormals
    on the normal one, whose refusal this is. As the line through 0 at that
    age steepens every unit's probability rises to 1 (given its window,
    where it was seen through one), or, of an exact failure there, without
    limit, so no coefficients have the highest likelihood. (Not where the
    caller reads what the fit
    reached from the model, or keeps such a refit at its limit.)"""
    if fitted_anyway() or maximum_warnings_quiet() or estimates_only_active():
        return
    rows = failure_ranges(
        SimpleNamespace(discrete=False, support=(0.0, np.inf)), data
    )
    if not rows.start.size:
        return
    last, first = float(np.max(rows.start)), float(np.min(rows.end))
    exact = bool(np.any(rows.start == rows.end))
    if not (last < first or (exact and last == first)):
        return
    span = range_in_words(last, first, "time") if last < first else f"{last:g}"
    raise NoFiniteMaximumError(
        "The Royston-Parmar likelihood has no maximum on this data: a single "
        f"failure time ({span}) is consistent with every observation, so a "
        "spline that rises ever more steeply there explains the data ever "
        "better. Provide observations that disagree about when the failures "
        "happened: units still running at an age (c=1) by which others had "
        "failed."
    )


def _prove(
    neg_ll: Any,
    data: Any,
    knots: npt.NDArray,
    scale: str,
    gamma: npt.NDArray,
    covariance: "npt.NDArray | None",
) -> "tuple[npt.NDArray, float | None, bool]":
    """The coefficients ``gamma`` that a search ended at, taken to the
    maximum of the likelihood where they are short of it; the most that
    they can be below it, where that is proven; and whether a proof was to
    be had, the likelihood being concave (``concave.spline_coordinates``),
    and failed. (None is tried for a refit whose estimates alone are
    used.)"""
    if estimates_only_active():
        return gamma, None, False
    known = spline_coordinates(knots, scale, data, gamma, {})
    if known is None:
        return gamma, None, False
    found = prove_in(
        neg_ll,
        (known.to, known.back, known.positive),
        flat_of(gamma.size, []),
        gamma,
        covariance,
    )
    if found is None or not found[0].holds:
        return gamma, None, True
    proof, there = found
    return there if proof.moved else gamma, proof.short_by, False


def _best_rising(
    neg_ll: Callable[[npt.NDArray], Any], knots: npt.NDArray, gamma: Any
) -> Any:
    """The best point found by a search that keeps to the coefficients that
    are survival distributions, for a fit whose search ended at ``gamma``,
    which is none: from the model with no internal knot, and from the last
    such point on the way from it to ``gamma``. Where it is at least as
    good as ``gamma`` that search had stopped short."""

    def kept(g: npt.NDArray) -> float:
        if falls(knots, g) is not None:
            return np.inf
        value = float(neg_ll(g))
        return value if np.isfinite(value) else np.inf

    def search(start: npt.NDArray) -> Any:
        found = minimize(
            kept,
            start,
            method="Nelder-Mead",
            options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9},
        )
        polish = minimize(neg_ll, found.x, method="BFGS")
        better = np.isfinite(polish.fun) and polish.fun <= found.fun
        return polish if better and falls(knots, polish.x) is None else found

    line = minimize(
        lambda two: kept(np.r_[two, np.zeros(knots.size - 2)]),
        [0.0, 1.0],
        method="Nelder-Mead",
        options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9},
    )
    straight = np.r_[line.x, np.zeros(knots.size - 2)]
    share = 1.0
    while share > 1e-6 and not np.isfinite(
        kept(straight + share * (gamma - straight))
    ):
        share *= 0.9
    starts = [straight, straight + share * (gamma - straight)]
    return min((search(s) for s in starts), key=lambda r: r.fun)


def _judge(
    neg_ll: Callable[[npt.NDArray], Any], gamma: npt.NDArray, n_obs: float
) -> tuple[npt.NDArray, bool]:
    """``(information, verified)`` at the coefficients ``gamma``."""
    with np.errstate(all="ignore"):
        steps = 1e-05 * np.maximum(np.abs(gamma), 1.0)
        # In steps found from the likelihood's own curvature: the
        # intercept moves by ``-gamma_1 log k`` when the times are
        # multiplied by ``k``, and in the fixed steps the spline
        # coefficients' standard errors moved by 8e-4 between times
        # in hours and in seconds.
        information = scale_free_hessian(neg_ll, gamma, fallback_step=steps)
        # Accepted as a maximum only where it is one: the gradient ~0
        # and the information (the Hessian the covariance inverts)
        # positive definite, per observation (principle 13).
        verified = is_local_minimum(
            neg_ll,
            lambda g: numerical_gradient(neg_ll, g, 1e-2 * steps),
            lambda g: information,
            gamma,
            obj_scale=max(n_obs, 1.0),
        )
    return information, bool(verified)


class RoystonParmar_(FitterRepr, UnivariateDataFrameMixin):
    """Fitter for :class:`RoystonParmarModel`. Use the singleton
    :data:`RoystonParmar`.

    The Royston-Parmar model is a restricted cubic spline in log time on
    the log cumulative hazard (``scale="hazard"``), log cumulative odds
    or probit scale: a smooth parametric survival curve whose flexibility
    is set by ``df``. ``df=1`` is a Weibull (on the hazard scale).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import RoystonParmar
    >>> rng = np.random.default_rng(0)
    >>> x = 10 * rng.weibull(2, 50)
    >>> model = RoystonParmar.fit(x, df=3)
    >>> model.sf([5, 10]).round(4)
    array([0.8029, 0.4131])
    """

    #: The ``repr`` (#614)
    fitter_kind = "flexible parametric (spline) fitter"

    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: Any = None,
        c: Any = None,
        n: Any = None,
        t: Any = None,
        xl: Any = None,
        xr: Any = None,
        tl: Any = None,
        tr: Any = None,
        df: int = 3,
        scale: str = "hazard",
        knots: Any = None,
    ) -> RoystonParmarModel:
        """Fit a Royston-Parmar model by maximum likelihood.

        Accepts the full SurpyvalData censoring/truncation surface: observed,
        right-, left- and interval-censored observations, with left- and/or
        right-truncation (delayed entry and right-truncated sampling).

        Parameters
        ----------
        x : array_like
            Observed times (strictly positive). For interval-censored rows the
            entry is a 2-element ``[left, right]`` pair (see ``c``).
        c : array_like, optional
            Censoring flags: ``0`` event, ``1`` right-censored, ``-1``
            left-censored, ``2`` interval-censored. Default all events.
        n : array_like, optional
            Observation weights / counts. Default 1.
        t : array_like, optional
            ``(m, 2)`` array of ``[left, right]`` truncation bounds per row.
            Mutually exclusive with ``tl`` / ``tr``.
        xl, xr : array_like, optional
            Left/right interval bounds for interval-censored data, as an
            alternative to passing 2-element ``x`` rows.
        tl, tr : array_like or scalar, optional
            Left- and right-truncation bounds. A scalar truncates every
            observation at that value.
        df : int, optional
            Degrees of freedom = number of spline terms beyond the intercept;
            ``df - 1`` internal knots. ``df = 1`` is a Weibull (``scale`` =
            hazard) or log-normal (``scale`` = normal). Default 3.
        scale : {"hazard", "odds", "normal"}, optional
            The link scale (proportional hazards, proportional odds, probit).
        knots : array_like, optional
            Explicit knot locations *on the log-time scale* (including the two
            boundary knots), overriding the quantile-based default. They
            are sorted (the spline parameters follow the sorted knots) and
            must be finite and distinct.

        Raises
        ------
        ValueError
            Among the refusals of the data: where the coefficients that
            fit best are not a survival distribution. The likelihood holds
            the spline's slope above 0 at the failures only, so with many
            knots for few failures the best curve can fall between them,
            and the survival would rise with time there. The message says
            when; fit with a smaller ``df``, or other ``knots``.
        """
        check_option("scale", scale, SCALES)

        from surpyval.utils.surpyval_data import SurpyvalData

        data = SurpyvalData(
            x=x,
            c=c,
            n=n,
            t=t,
            xl=xl,
            xr=xr,
            tl=tl,
            tr=tr,
            group_and_sort=True,
        )

        if np.any(data.x_min <= 0):
            raise ValueError(
                "Royston-Parmar requires strictly positive times in 'x'."
            )
        if not np.isfinite(data.x_o).all():
            # (it ended "failed to find a finite likelihood")
            raise ValueError(
                "Exactly observed values (c=0) must be finite in 'x'; an item "
                "that had not failed by the end of observation is right "
                "censored (c=1)."
            )

        # Per-type times and weights.
        x_o, n_o = data.x_o, data.n_o.astype(float)
        n_r = data.n_r.astype(float)
        x_l, n_l = data.x_l, data.n_l.astype(float)
        x_il, x_ir, n_i = data.x_il, data.x_ir, data.n_i.astype(float)

        # Right-censored-only data carries no finite MLE: at least one
        # observed event, left- or interval-censored row is needed to identify
        # the baseline.
        if (x_o.size + x_l.size + x_il.size) == 0:
            raise ValueError(
                "Royston-Parmar requires at least one event (or left- or "
                "interval-censored) observation; right-censored-only data is "
                "not identifiable."
            )

        _refuse_gathered(data)

        # Knots go on the exactly-observed event log-times when there are any,
        # else on whatever finite failure information the data provide.
        event_times, times_each = x_o, n_o
        if event_times.size == 0:
            event_times = np.concatenate([x_il, x_ir, x_l])
            times_each = np.concatenate([n_i, n_i, n_l])
            finite = np.isfinite(event_times)
            event_times, times_each = event_times[finite], times_each[finite]

        given = knots is not None
        if knots is None:
            n_internal = max(int(df) - 1, 0)
            n_distinct = np.unique(event_times).size
            if n_distinct < n_internal + 2:
                raise ValueError(
                    f"Royston-Parmar with df={df} needs at least "
                    f"{n_internal + 2} distinct event times to place "
                    f"{n_internal + 2} knots; the data have {n_distinct}. "
                    "Reduce df (df=1 fits a two-parameter model with no "
                    "internal knots) or pass explicit knots."
                )
            knots = place_knots(event_times, n_internal, times_each)
        else:
            knots = check_knots(knots)
        if np.unique(knots).size != len(knots):
            raise ValueError(
                "Royston-Parmar knots must be distinct; quantile placement "
                "over tied event times produced coincident knots "
                f"({np.exp(knots).tolist()} in time units). Reduce df or "
                "pass explicit knots."
            )
        n_params = len(knots)  # [1, x] + (len(knots) - 2) internal terms

        neg_ll = spline_objective(data, knots, scale)

        # Initialise from the Weibull/log-normal that the no-knot model is.
        init = np.zeros(n_params)
        init[1] = 1.0
        with np.errstate(all="ignore"):
            res = minimize(
                neg_ll,
                init,
                method="Nelder-Mead",
                options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9},
            )
            # The BFGS polish can diverge (e.g. from a boundary point on
            # doubly-truncated data); keep it only if it produced a finite
            # improvement over the Nelder-Mead result (#274).
            res_polish = minimize(neg_ll, res.x, method="BFGS")
            if np.isfinite(res_polish.fun) and res_polish.fun <= res.fun:
                res = res_polish
        if not np.isfinite(res.fun):
            raise ValueError(
                "Royston-Parmar optimisation failed to find a finite "
                "likelihood; the model may be unidentifiable for these data "
                "(check truncation bounds and df)."
            )
        gamma = res.x
        n_obs = float(n_o.sum() + n_r.sum() + n_l.sum() + n_i.sum())
        information, verified = _judge(neg_ll, gamma, n_obs)
        if (
            falls(knots, gamma) is not None
            and not _FALLING_ALLOWED.get()
            and (data.x_tl.size or not verified)
        ):
            # Is it the best point that falls, or a search that stopped
            # short of one that does not? (Without truncation the
            # log-likelihood is concave on every scale: a verified maximum
            # is the only one, and there is nothing to look for.)
            with np.errstate(all="ignore"):
                rising = _best_rising(neg_ll, knots, gamma)
            if rising.fun <= res.fun:
                res, gamma = rising, rising.x
                information, verified = _judge(neg_ll, gamma, n_obs)
        falling = refuse_falling(knots, gamma, float(res.fun), given)

        def inverse(information: npt.NDArray) -> "npt.NDArray | None":
            """The covariance, or ``None`` for none."""
            try:
                with np.errstate(all="ignore"):
                    cov = np.linalg.inv(information)
            except np.linalg.LinAlgError:
                return None
            return cov if np.isfinite(cov).all() else None

        covariance, gap, denied = inverse(information), None, False
        if not falling:
            with np.errstate(all="ignore"):
                gamma, gap, denied = _prove(
                    neg_ll, data, knots, scale, res.x, covariance
                )
            if gamma is not res.x:
                information, verified = _judge(neg_ll, gamma, n_obs)
                covariance = inverse(information)
        if gap is None and (denied or not verified):
            verified = False
            warn_unverified(
                "The Royston-Parmar fit", UNPROVEN if denied else ""
            )

        model = RoystonParmarModel()
        model.scale = scale
        model.knots = knots
        model.params = gamma
        model._covariance = covariance
        model.n = int(
            round(float(n_o.sum() + n_r.sum() + n_l.sum() + n_i.sum()))
        )
        model.n_events = int(round(float(n_o.sum())))
        model._neg_ll = float(res.fun if gamma is res.x else neg_ll(gamma))
        # (its lives start at 0)
        silent = says_nothing(data.x, data.c, data.t, start=0.0)
        model._ic_n = ic_sample_size(data.c, data.n, t=data.t, silent=silent)
        model.maximum = reached(
            verified and not falling, proven=gap is not None
        )
        model.maximum_gap = gap
        model._objective = neg_ll
        # The data, for the likelihood-ratio and bootstrap bounds (not
        # saved by to_dict)
        model._data = data
        return model

    @takes_unit
    @accepts_surpyval_data
    def fit_bayes(
        self,
        x: Any = None,
        c: Any = None,
        n: Any = None,
        t: Any = None,
        xl: Any = None,
        xr: Any = None,
        tl: Any = None,
        tr: Any = None,
        df: int = 3,
        scale: str = "hazard",
        knots: Any = None,
        *,
        priors: Any = None,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """
        Fit the Royston-Parmar model by Bayes' rule: priors on the
        spline coefficients times the likelihood ``fit`` uses, on the
        knots ``fit`` places (fixed from the data, or given),
        approximated by a normal at the posterior's peak (the Laplace
        engine) whose draws are reweighted by the exact posterior.

        In words: the baseline's shape is a smooth curve through a few
        knots, and the posterior says how uncertain that curve is. Not
        every set of coefficients is a survival curve: the spline must
        not fall anywhere in log time, or the cumulative hazard would
        decrease. The posterior is on the coefficients that are (it is
        0 elsewhere), so a draw of the normal that is not a survival
        curve gets no weight and is left out
        (``diagnostics["outside_model"]`` counts them). Where the
        posterior is cut off so close to its peak that the engine's
        check does not allow the reweighting, the fit refuses and says
        why (naming a smaller ``df`` where there is one).

        A spline coefficient given no prior is flat (over the survival
        curves). The coefficients have no unit: the same data in hours
        and in days give the same posterior, ``gamma_0`` moved by
        ``-gamma_1 log k`` for times multiplied by ``k``.

        Parameters
        ----------
        x, c, n, t, xl, xr, tl, tr, df, scale, knots
            The data and the spline, as for :meth:`fit`: every kind of
            censoring and truncation.
        priors : dict, joint prior or list, optional
            A prior for each coefficient it names (``"gamma_1"``).
        importance : bool, optional
            The Laplace engine's draws are always reweighted for this
            model (see above), whatever is passed.
        method : {'auto', 'laplace', 'grid'}, optional
            ``'auto'`` is the Laplace approximation; ``'grid'`` the
            exact posterior for up to three coefficients (``df`` of 1
            or 2).

        Returns
        -------
        surpyval.bayes.spline.BayesianRoystonParmar
            ``params`` (posterior medians), ``param_cri``, the
            predictive ``sf``/``ff``/``df``/``hf``/``Hf``/``qf``, ``cri``
            on each, ``quantile_cri``, ``random``, ``compare``,
            ``summary``, ``waic``, ``loo``, ``diagnose`` and ``to_dict``.

        Not taken, each refused with what to use: weights and
        penalties.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
        >>> type(model).__name__, model.method
        ('BayesianRoystonParmar', 'laplace')
        >>> lo, hi = model.cri(8.0, on="sf")
        >>> bool(0 < lo < model.sf(8.0) < hi < 1)
        True
        >>> model.param_cri("gamma_1").shape
        (2,)
        """
        from surpyval.bayes.spline import fit as _fit
        from surpyval.utils.surpyval_data import SurpyvalData

        for name in options:
            if name in ("w", "w_col"):
                raise ValueError(
                    "RoystonParmar.fit_bayes does not take weights (w): "
                    "the posterior of a weighted pseudo-likelihood is not "
                    "a posterior. Use counts n for identical units."
                )
            if name in ("penalizer", "l1_ratio"):
                raise ValueError(
                    f"RoystonParmar.fit_bayes does not take {name}: a "
                    "prior on a spline coefficient is the Bayesian "
                    "penalty (priors={'gamma_2': "
                    "surpyval.Normal.from_params([0, s])})."
                )
            raise ValueError(
                f"RoystonParmar.fit_bayes does not take {name}. It takes "
                "the data (x, c, n, t, xl, xr, tl, tr), df, scale, knots, "
                "priors, method and importance."
            )
        check_option("scale", scale, SCALES)
        data = SurpyvalData(
            x=x,
            c=c,
            n=n,
            t=t,
            xl=xl,
            xr=xr,
            tl=tl,
            tr=tr,
            group_and_sort=True,
        )
        return _fit(
            self,
            data,
            df=df,
            scale=scale,
            knots=knots,
            priors=priors,
            importance=importance,
            method=method,
        )

    @refuses_other_letters()
    def fit_bayes_from_df(
        self,
        df: Any,
        /,
        x_col: "str | None" = None,
        c_col: "str | None" = None,
        n_col: "str | None" = None,
        xl_col: "str | None" = None,
        xr_col: "str | None" = None,
        tl_col: Any = None,
        tr_col: Any = None,
        **fit_options: Any,
    ) -> Any:
        """
        :meth:`fit_bayes` on the columns of a ``pandas.DataFrame``,
        named as ``fit_from_df`` names them (``x_col``, ``c_col``,
        ``n_col``, ``xl_col``, ``xr_col``, ``tl_col``, ``tr_col``);
        every other option goes to :meth:`fit_bayes`. The frame is the
        first argument, by position: ``df=`` is the spline's degrees of
        freedom, as for :meth:`fit_bayes`.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> frame = pd.DataFrame({"hours": x})
        >>> model = sp.RoystonParmar.fit_bayes_from_df(
        ...     frame, x_col="hours", df=2)
        >>> model.parameter_names
        ['gamma_0', 'gamma_1', 'gamma_2']
        """
        from surpyval.bayes.fitting import columns_from_df
        from surpyval.utils.dataframe import as_pandas

        arrays = columns_from_df(
            as_pandas(df),
            fit_options,
            x_col,
            c_col,
            n_col,
            xl_col,
            xr_col,
            tl_col,
            tr_col,
        )
        return self.fit_bayes(**arrays, **fit_options)


RoystonParmar = RoystonParmar_()
