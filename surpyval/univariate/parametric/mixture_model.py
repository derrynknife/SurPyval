from __future__ import annotations

import functools
import numbers
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as onp
import numpy.typing as npt
from autograd import grad, hessian, jacobian, value_and_grad
from autograd.scipy.special import logsumexp as ag_logsumexp
from autograd.tracer import getval
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.special import ndtri as z

import surpyval.utils.boxed_numpy as np
from surpyval import Distribution
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.univariate.parametric.fitters import OPTIMUM_GTOL
from surpyval.univariate.parametric.fitters.no_ceiling import (
    mixture_has_no_ceiling,
)
from surpyval.utils.aliases import canonical_name
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.data_summary import data_summary
from surpyval.utils.dataframe import UnivariateDataFrameMixin
from surpyval.utils.distribution_argument import require_distribution
from surpyval.utils.linalg import (
    bound_signs,
    safe_inv,
    sf_link_bound,
    standard_errors_of,
    wald_bound_on_support,
    warn_wald_undefined,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    gap_entry,
    maximum_entry,
    maximum_line,
    quiet_maximum_warnings,
    reached,
    restored_gap,
    restored_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.rng import as_generator
from surpyval.utils.rows_as_read import rows_as_read
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.silent_rows import silent_rows
from surpyval.utils.solution import HasOptima, OptimaCount, Optimum
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.units import axis_label, normalise_unit, takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    CB_ON,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    option_error,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from . import _mixture_bounds, _mixture_optima, _mixture_starts
from ._mixture_proof import prove_mixture
from ._residual_means import ResidualMeansMixin
from ._since_entry import (
    ALIVE,
    FAILED,
    Ages,
    Life,
    added_up,
    parts_given_window,
)
from .probability_plotting import (
    adjust_heuristic,
    draw_probability_plot,
    probability_plot_data,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# The log-likelihood floor of one observation under one component: far
# below any log-likelihood an observation the component can explain has,
# and finite, so the EM objective stays finite (see
# ``MixtureModel._component_log_likelihood``).
LOG_FLOOR = -1e4

#: The curvature of the likelihood along its flattest direction, as a share
#: of that along its steepest, below which a mixture's fit says that the
#: data barely determine a component. Of 200 ordinary mixtures of two
#: (Weibull, Normal and Gumbel, 200 units) none was below it.
_BARELY = 1e-6


#: The printout's line for a fit whose likelihood has no upper limit,
#: whatever the data (``fitters.no_ceiling``).
_NO_HIGHEST_POINT = (
    "\nMaximum             : local. A mixture's likelihood has no highest"
    "\n                      point. These are the sensible estimates, and"
    "\n                      nothing is wrong with your data."
)

#: Past this cumulative hazard the rounding of ``H`` itself shows in the
#: components' shares of the survivors (``_component_hazards``).
_DEEP_HAZARD = 1e6

#: The values of ``MixtureModel.fit``'s ``em`` option.
EM_METHODS = ("plain", "squarem")

# What a fit keeps while it runs, and drops when it ends.
_FIT_CACHES = ("_Q_jac_cache", "_Q_value_and_grad_cache", "_log_resp_cache")


class _NonFiniteGradient(ArithmeticError):
    """An autograd gradient that is not finite, which L-BFGS-B would
    otherwise follow to the bounds."""


class _FitMethod:
    """``MixtureModel.fit`` as both an instance and a class method (#482).

    On a model (``MixtureModel(dist, m).fit(x)``) it fits in place, as it
    always has, and returns the model. On the class
    (``MixtureModel.fit(x, dist=Weibull, m=2)``) it builds the model from
    ``dist`` and ``m`` and fits it, the ``Dist.fit(x)`` form of every other
    fitter.
    """

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func
        functools.update_wrapper(self, func)  # type: ignore[arg-type]

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is not None:
            return functools.partial(self.func, obj)
        func = self.func

        @functools.wraps(func)
        def fit(
            x: npt.ArrayLike | None = None,
            c: npt.ArrayLike | None = None,
            n: npt.ArrayLike | None = None,
            t: npt.ArrayLike | None = None,
            tl: npt.ArrayLike | None = None,
            tr: npt.ArrayLike | None = None,
            xl: npt.ArrayLike | None = None,
            xr: npt.ArrayLike | None = None,
            *,
            dist: Any = None,
            m: int = 2,
            em: str = "plain",
            hr: float | None = None,
            solve: bool = False,
        ) -> Any:
            if isinstance(x, objtype):
                # ``MixtureModel.fit(model, x, ...)``: the unbound call of
                # the instance method, which worked before #482.
                return func(
                    x, c, n, t, tl, tr, xl, xr, em=em, hr=hr, solve=solve
                )
            if dist is None:
                raise ValueError(
                    "MixtureModel.fit needs `dist`, the distribution of "
                    "every component, e.g. "
                    "MixtureModel.fit(x, dist=surpyval.Weibull, m=2)"
                )
            _refuse_hr(hr)
            return func(
                objtype(dist=dist, m=m),
                x,
                c,
                n,
                t,
                tl,
                tr,
                xl,
                xr,
                em=em,
                hr=hr,
                solve=solve,
            )

        # Keep the docstring but show this signature (with ``dist`` and
        # ``m``), not the instance method's; and take ``unit=`` as every
        # fit does (#845).
        del fit.__wrapped__
        fit.__dict__.pop("__signature__", None)
        fit.__dict__.pop("_takes_unit", None)
        return takes_unit(accepts_surpyval_data(fit))


def _refuse_hr(hr: Any) -> None:
    """Refuse a hazard ratio other than 1: a mixture does not carry one."""
    from . import _hazard_ratio

    _hazard_ratio.refuse_unless_one(
        hr,
        "A MixtureModel",
        "the mixture with a hazard ratio over its whole survival is "
        "model.sf(t) ** hr (its hazard hr * model.hf(t)); to fit data "
        "with a known hazard ratio, fit one distribution with "
        "Dist.fit(..., hr=hr).",
    )


def _stack(values: list, n: int) -> npt.NDArray:
    """The components' values at ``n`` points as an ``(m, n)`` array (a
    component may give a scalar for one point)."""
    try:
        out = onp.array(values, dtype=float)
    except ValueError:  # ragged: a scalar beside arrays
        out = onp.empty(0)
    if out.shape != (len(values), n):
        out = onp.array(
            [onp.broadcast_to(onp.asarray(v, float), n) for v in values]
        )
    return out


class MixtureModel(
    ResidualMeansMixin,
    ParameterBoundsMixin,
    InformationCriteriaMixin,
    UnivariateDataFrameMixin,
    HasOptima,
    SerialisableMixin,
    Distribution,
):
    """
    A class for creating a Mixture Model fitter.

    This class implements a Mixture Model, which is a probabilistic model that
    combines multiple probability distributions to model complex data. Models
    can be fit with either the Expectation Maximisation (EM) algorithm or
    Maximum Likelihood Estimation (MLE). The EM algorithm is the default and
    is based on the paper found `here \
    <https://www.sciencedirect.com/science/article/pii/S0307904X12002545>`__.

    Parameters
    ----------

    dist : surpyval distribution
        The distribution to be used in the mixture model. Must be a
        surpyval distribution.

    m : int, optional
        The number of sub-distributions to be used in the mixture model,
        a whole number of at least 1. Defaults to 2.

    Examples
    --------
    Fit in one call, like any other fitter:

    >>> import surpyval as surv
    >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
    >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
    >>> wmm.w.round(3)
    array([0.618, 0.382])

    or build the (unfitted) model first and fit it, which returns the
    same model:

    >>> surv.MixtureModel(dist=surv.Weibull, m=2)
    Unfitted Parametric Mixture SurPyval Model (Weibull, m = 2)
    """

    # How ``fit`` runs the EM iterations (its ``em`` option), and
    # whether the M-step is solved to full precision (SQUAREM's).
    _em_method = "plain"
    _exact_m_step = False

    # The EM responsibilities (one row per component, one column per
    # observation) are internal to the fit, as the EM steps are (#605); the
    # public name ``p`` means a distribution's own parameter elsewhere, and
    # ``lfp_p`` the limited-failure proportion (#626). The public name was
    # removed in v0.25.
    p = RemovedName(
        "the EM responsibilities are internal to fit(); the weights are "
        "'w'",
        "0.25",
    )

    @property
    def parameter_names(self) -> list[str]:
        """The names of the columns of ``params``: the component
        distribution's ``parameter_names``. ``params`` has one row per
        component (``m`` rows); the weights are ``w``."""
        return list(self.dist.parameter_names)

    def __init__(self, dist: Any, m: int = 2) -> None:
        if isinstance(m, bool) or not isinstance(m, numbers.Integral) or m < 1:
            raise ValueError(
                "'m', the number of sub-distributions in the mixture, must "
                f"be a whole number of at least 1; got {m!r}"
            )
        require_distribution(dist, "MixtureModel", "MixtureModel({}, m)")
        self.m: int = m
        self.dist: Any = dist
        # These are None until ``fit`` runs and arrays afterwards, so the
        # honest annotation is the union -- and every use is downstream of
        # a fit. Narrowing them to the fitted type would be a lie before
        # the fit; narrowing to Optional would need an assert at each of
        # the thirty-odd uses without making anything safer, because
        # calling a predict method on an unfitted model is a contract
        # error the AttributeError already reports.
        self.data: Any = None
        self.params: Any = None
        self.w: Any = None
        self._resp: Any = None
        # The observed-data negative log-likelihood at the current
        # parameters, which the EM iteration tracks: the fitted one after
        # a fit (``neg_ll()``, ``log_likelihood``).
        self._neg_ll: Any = None
        #: What the fit reached, one of ``MAXIMUM_STATES``
        #: (``surpyval.utils.no_maximum``), as its warnings say:
        #: ``"local maximum"`` (a zero gradient and a positive-definite
        #: Hessian, but a component can shrink onto a failure whose time is
        #: known, where the likelihood grows without end), ``"not proven"``
        #: (the same, on data and of a family where none can),
        #: ``"verified"`` (a mixture of Exponentials, Rayleighs, Geometrics or
        #: Poissons that no other mixture, of any number of parts, is more
        #: likely than: ``_mixture_proof``),
        #: ``"unverified"`` or ``"no finite maximum"`` (a component collapsed
        #: onto a point mass); ``"unknown"`` before a fit, or for a model
        #: restored from a dict saved without it.
        self.maximum: str = "unknown"
        #: Whether that is ``"local maximum"`` because the likelihood has no
        #: upper limit, whatever the data (``fitters.no_ceiling``)
        self._no_highest_point: bool = False
        #: The most that the log-likelihood can be below its maximum, where
        #: that is proven; else ``None``
        self.maximum_gap: float | None = None

    # -- model comparison (#572) --------------------------------------------

    def __getstate__(self) -> dict:
        # The kept likelihood-ratio searches and bootstrap refits hold
        # closures over the model; they are rebuilt where asked for.
        state = dict(self.__dict__)
        state.pop("_lr_search", None)
        state.pop("_refit_bounds", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def _ic_k(self) -> int:
        """The number of free parameters: ``k`` per component and the
        ``m - 1`` free weights (they sum to one)."""
        return int(self.m * self.dist.k + self.m - 1)

    def _ic_sample_size_from_data(self) -> float:
        if self.data is None:
            raise ValueError("Must have been fit with data")
        return ic_sample_size(
            self.data.c,
            self.data.n,
            t=self.data.t,
            silent=silent_rows(self.data, self.dist),
        )

    @property
    def log_likelihood(self) -> float:
        """The maximised log-likelihood of the fit, ``-neg_ll()``, as on
        a parametric model.

        .. versionchanged:: 0.23
           It was a method, ``log_likelihood(params)``, giving one
           component's log-likelihood of each observation.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> round(wmm.log_likelihood, 4)
        -48.7105
        >>> round(wmm.aic(), 4), wmm.aic() == 2 * 5 - 2 * wmm.log_likelihood
        (107.4211, True)
        """
        return float(-self.neg_ll())

    @log_likelihood.setter
    def log_likelihood(self, value: float) -> None:
        # As every model's: it records the negative log-likelihood.
        mixin: Any = InformationCriteriaMixin
        mixin.log_likelihood.fset(self, value)

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise this fitted mixture model to a plain, JSON-serialisable dict.

        Stores the base distribution's name, the number of components ``m``,
        the per-component parameters and the mixing weights, so the reloaded
        model reproduces ``sf``/``ff``/``df``/``mean``/``random`` exactly. The
        fitted data and EM responsibilities are not stored; the fitted
        negative log-likelihood and the sample size of the information
        criteria are, so the restored model's :meth:`neg_ll`,
        ``log_likelihood``, :meth:`aic`, :meth:`aic_c` and :meth:`bic` are
        the fitted model's; and so is the parameters' covariance
        (``"theta_covariance"``, in the coordinates :meth:`covariance`
        describes), where the fit has one, so the restored model's
        :meth:`standard_errors`, :meth:`param_cb`, :meth:`cb` and
        :meth:`quantile_cb` are the fitted model's too.
        """
        from .parametric import is_custom_distribution

        out = {
            "model": "MixtureModel",
            "dist": self.dist.name,
            "m": int(self.m),
            "params": np.asarray(self.params, dtype=float).tolist(),
            "w": np.asarray(self.w, dtype=float).tolist(),
            **maximum_entry(self.maximum),
            **({"no_highest_point": True} if self._no_highest_point else {}),
            **gap_entry(self.maximum_gap),
        }
        # What the information criteria need, as ``Parametric`` stores it
        if self._neg_ll is not None:
            out["_neg_ll"] = float(self._neg_ll)
        ic_n = self._ic_sample_size_or_none()
        if ic_n is not None:
            out["ic_n"] = ic_n
        if self._n_optima is not None:
            out.update(self._optima_to_save())
        # The covariance of the search coordinates, so the restored
        # model's standard errors and Wald bounds are the fitted model's
        try:
            theta_cov = self._theta_covariance()
        except ValueError:
            pass
        else:
            out["theta_covariance"] = np.asarray(theta_cov, float).tolist()
        if is_custom_distribution(self.dist):
            # Resolved through the CustomDistribution registry on reading
            out["custom"] = True
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> MixtureModel:
        """Rebuild a mixture model from a :meth:`to_dict` dictionary.

        The restored model evaluates the mixture (``sf``, ``ff``, ``df``,
        ``hf``, ``qf``, ``cs``, ``mean``, ``random``) exactly, and has the
        fitted model's covariance where the dict stores it, but holds no
        data, so :meth:`plot` and :meth:`get_plot_data` raise. A mixture of a
        ``CustomDistribution`` or a ``Discretize`` distribution is read
        back as described in ``Parametric.from_dict``.
        """
        from .parametric import resolve_distribution

        require_model_tag(model_dict, "MixtureModel", "a mixture model")
        dist = resolve_distribution(
            model_dict["dist"], bool(model_dict.get("custom", False))
        )
        out = cls(dist=dist, m=int(model_dict["m"]))
        out.params = np.array(model_dict["params"], dtype=float)
        out.w = np.array(model_dict["w"], dtype=float)
        out.maximum = restored_maximum(model_dict)
        out._no_highest_point = bool(model_dict.get("no_highest_point"))
        out.maximum_gap = restored_gap(model_dict)
        if "_neg_ll" in model_dict:
            out._neg_ll = float(model_dict["_neg_ll"])
        out._ic_n = cls._restored_ic_n(model_dict)
        out._restore_optima(model_dict)
        out._fewest = float(model_dict.get("fewest_failures", onp.inf))
        out._other_peaks = tuple(
            _mixture_optima.MixturePeak(
                onp.array(peak["w"], dtype=float),
                onp.array(peak["params"], dtype=float),
                float(peak["below"]),
                float(peak["fewest_failures"]),
            )
            for peak in model_dict.get("other_peaks", ())
        )
        if "theta_covariance" in model_dict:
            out._theta_cov = np.array(
                model_dict["theta_covariance"], dtype=float
            )
        return out

    @classmethod
    @takes_unit
    def from_params(
        cls,
        dist: Any,
        params: npt.ArrayLike,
        w: npt.ArrayLike | None = None,
        *,
        w_logits: npt.ArrayLike | None = None,
        hr: float | None = None,
    ) -> MixtureModel:
        """
        A mixture of ``dist`` built from its components' parameters and
        weights, ready for ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf``,
        ``mean`` and ``random`` (#829).

        Parameters
        ----------
        dist : surpyval distribution
            The components' distribution.
        params : array like
            One row of ``dist``'s parameters per component, shape
            ``(m, k)``: ``params`` as a fitted mixture holds it.
        w : array like, optional
            The ``m`` weights: non-negative, summing to 1.
        w_logits : array like, optional
            The weights as ``m - 1`` log-ratios to the last one,
            ``log(w_j / w_{m-1})`` (or ``m`` logits of any origin), the
            coordinates the covariance is fitted in; in place of ``w``.
        hr : float, optional
            Refused unless 1: a mixture does not carry a hazard ratio.
            The mixture with one over its whole survival is
            ``model.sf(t) ** hr``.

        Returns
        -------
        MixtureModel
            A mixture built from parameters: it has no data, covariance or
            fitted likelihood.

        Examples
        --------
        >>> import surpyval as surv
        >>> mm = surv.MixtureModel.from_params(
        ...     surv.Weibull, [[10, 2], [50, 4]], [0.3, 0.7]
        ... )
        >>> mm.sf([5, 40]).round(4)
        array([0.9336, 0.4647])
        """
        _refuse_hr(hr)
        rows = np.atleast_2d(np.asarray(params, dtype=float))
        if rows.ndim != 2 or rows.shape[1] != dist.k:
            raise ValueError(
                "'params' must have one row of {} parameters ({}) per "
                "component; got shape {}".format(
                    dist.k,
                    ", ".join(dist.parameter_names),
                    np.shape(params),
                )
            )
        out = cls(dist=dist, m=rows.shape[0])
        out.params, out.w = rows, out._checked_weights(w, w_logits)
        for row in rows:
            # Each component checked as from_params checks a distribution
            dist.from_params(row)
        out.maximum = "unknown"
        return out

    def with_params(
        self,
        params: npt.ArrayLike,
        w: npt.ArrayLike | None = None,
        *,
        w_logits: npt.ArrayLike | None = None,
    ) -> MixtureModel:
        """
        The same mixture -- its ``dist`` and ``m`` -- with other component
        parameters and weights, as ``Parametric.with_params`` is for one
        distribution (#829): for drawing a fit's parameters from its
        covariance and propagating them, say.

        Parameters
        ----------
        params : array like
            The components' parameters: an ``(m, k)`` array as ``params``
            holds them, or a flat vector in the order of
            :attr:`covariance_names` -- each component's parameters in
            turn, then (optionally) the ``m`` weights, as a draw from
            :meth:`covariance` comes. (A draw there can take a weight
            below 0, which is refused; drawn as log-ratios, ``w_logits``,
            the weights are always valid.)
        w : array like, optional
            The weights, where ``params`` does not end with them. Without
            either, the weights are kept.
        w_logits : array like, optional
            The weights as log-ratios to the last one (see
            :meth:`from_params`), in place of ``w``.

        Returns
        -------
        MixtureModel
            A mixture built from parameters (see :meth:`from_params`).

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> other = wmm.with_params(wmm.params * [1.1, 1.0], w=[0.5, 0.5])
        >>> other.w, other.m, other.dist.name
        (array([0.5, 0.5]), 2, 'Weibull')
        >>> flat = list(other.params.ravel()) + list(other.w)
        >>> bool((wmm.with_params(flat).params == other.params).all())
        True
        """
        m, k = self.m, self.dist.k
        values = np.asarray(params, dtype=float)
        if values.ndim == 1 and values.size in (m * k, m * k + m):
            if values.size == m * k + m:
                if w is not None or w_logits is not None:
                    raise ValueError(
                        "'params' ends with the weights (it has {} "
                        "entries, as covariance_names); give 'w' or "
                        "'w_logits' only with the {} parameters".format(
                            values.size, m * k
                        )
                    )
                w = values[m * k :]
            values = values[: m * k].reshape(m, k)
        if np.shape(values) != (m, k):
            raise ValueError(
                "'params' must be of shape ({m}, {k}), or flat with {mk} "
                "entries (or {mkw} with the weights, in the order of "
                "covariance_names); got shape {got}".format(
                    m=m, k=k, mk=m * k, mkw=m * k + m, got=np.shape(params)
                )
            )
        if w is None and w_logits is None:
            if self.w is None:
                raise ValueError(
                    "an unfitted mixture has no weights to keep: give 'w'"
                )
            w = self.w
        return type(self).from_params(
            self.dist, values, w, w_logits=w_logits, unit=self.unit
        )

    def rescale_time(self, factor: float, *, unit: Any = None) -> MixtureModel:
        r"""
        The mixture on another clock: the same life with its time divided
        by ``factor``, whose survival function is
        :math:`R(\text{factor}\,t)`, as ``Parametric.rescale_time`` is for
        one distribution: each component is moved to the new clock (its
        times divided by ``factor``, its rates multiplied by it, the log
        of a time less ``log(factor)``, its shapes kept) and the weights
        are kept.

        The fit comes across as it is: the covariance by the delta method
        (exact), the data in the new unit, ``maximum``, and the
        log-likelihood, which rises by ``log(factor)`` for each exact
        observation. A mixture with no data (restored from a dict, or
        built from parameters) keeps its covariance but has no
        log-likelihood: its ``neg_ll``, ``aic`` and ``bic`` refuse, saying
        so.

        Parameters
        ----------
        factor : float
            The time on the model's clock for each unit of time on the new
            one, a finite number above 0: the fraction of the time a unit
            operates, or the number of the model's units in the new unit
            (24 hours in a day).
        unit : str, optional
            The unit label of the new mixture; without it the mixture's
            own is kept (right for a duty cycle); give it when ``factor``
            changes the unit.

        Returns
        -------
        MixtureModel
            A mixture of the same distribution, ``m`` and weights.

        Raises
        ------
        ValueError
            Where ``factor`` is not a finite number above 0, for an
            unfitted mixture, and for a component distribution whose time
            cannot be rescaled, saying what to do instead.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> slow = wmm.rescale_time(0.5)
        >>> (slow.params / wmm.params).round(6)
        array([[2., 1.],
               [2., 1.]])
        >>> bool(abs(slow.sf(20.0) - wmm.sf(10.0)) < 1e-12)
        True
        """
        from ._rescale_time import (
            NO_LIKELIHOOD,
            checked_factor,
            density_count,
            moved,
            time_roles,
        )

        d = checked_factor(factor)
        roles = time_roles(self.dist)
        if self.params is None or self.w is None:
            raise ValueError(
                "an unfitted mixture has no model to rescale: fit it "
                "first, or build one with MixtureModel.from_params"
            )
        new_unit = self.unit if unit is None else normalise_unit(unit)
        out = type(self).from_dict(self.to_dict())
        old = onp.asarray(self.params, dtype=float)
        rows, slopes = zip(*(moved(row, roles, d) for row in old))
        out.params = onp.array(rows)
        theta_cov = out.__dict__.get("_theta_cov")
        if theta_cov is not None:
            jac = onp.ones(len(theta_cov))
            jac[self.m - 1 :] = self._search_slopes(
                old, out.params, onp.array(slopes)
            )
            out._theta_cov = theta_cov * onp.outer(jac, jac)
        out._em_method = self._em_method
        out._exact_m_step = self._exact_m_step
        out._solved = self._solved
        out._optima_of = onp.array(out.params)
        out._other_peaks = tuple(
            peak._replace(
                params=onp.array(
                    [moved(row, roles, d)[0] for row in peak.params]
                )
            )
            for peak in self._other_peaks
        )
        out.unit = new_unit
        data = self.data
        if data is not None:
            out.data = SurpyvalData(
                x=onp.asarray(data.x, dtype=float) / d,
                c=data.c,
                n=data.n,
                t=onp.asarray(data.t, dtype=float) / d,
            )
            out._truncated = bool(onp.isfinite(out.data.t).any())
            if out._neg_ll is not None:
                count = density_count(data.x, data.c, data.n)
                out._neg_ll = float(out._neg_ll) - count * float(onp.log(d))
        elif out._neg_ll is not None:
            out._neg_ll = None
            out._no_likelihood_reason = NO_LIKELIHOOD
        return out

    def _search_slopes(
        self, old: npt.NDArray, new: npt.NDArray, slopes: npt.NDArray
    ) -> npt.NDArray:
        """The derivative of each parameter's search coordinate (see
        :meth:`_pack`) on the new clock with respect to its old one, the
        components' rows in turn: ``slope`` (the parameter's own) times
        the ratio of the coordinate's derivatives at the new and the old
        value. 1 for a parameter searched as the log of its distance from
        a bound of 0 and scaled, or for one shifted without bounds."""
        out = []
        for row_old, row_new, row_slope in zip(old, new, slopes):
            for p, q, s, (lo, hi) in zip(
                row_old, row_new, row_slope, self.dist.bounds
            ):
                if lo is not None and hi is not None:
                    ratio = ((p - lo) * (hi - p)) / ((q - lo) * (hi - q))
                elif lo is not None:
                    ratio = (p - lo) / (q - lo)
                elif hi is not None:
                    ratio = (hi - p) / (hi - q)
                else:
                    ratio = 1.0
                out.append(s * ratio)
        return onp.asarray(out, dtype=float)

    def _checked_weights(
        self, w: npt.ArrayLike | None, w_logits: npt.ArrayLike | None
    ) -> npt.NDArray:
        """The ``m`` weights from ``w`` or ``w_logits`` (exactly one),
        checked: non-negative and summing to 1, to rounding."""
        m = self.m
        if (w is None) == (w_logits is None):
            raise ValueError("give the weights as one of 'w' or 'w_logits'")
        if w_logits is not None:
            logits = np.asarray(w_logits, dtype=float).ravel()
            if logits.size == m - 1:
                logits = np.append(logits, 0.0)
            if logits.size != m or not np.all(np.isfinite(logits)):
                raise ValueError(
                    "'w_logits' must be {} finite log-ratios to the last "
                    "weight (or {} logits); got {}".format(
                        m - 1, m, np.asarray(w_logits).tolist()
                    )
                )
            return np.exp(logits - logsumexp(logits))
        weights = np.asarray(w, dtype=float).ravel()
        if (
            weights.size != m
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or abs(weights.sum() - 1.0) > 1e-9
        ):
            raise ValueError(
                "'w' must be {} non-negative weights summing to 1; got "
                "{}".format(m, np.asarray(w).tolist())
            )
        # Weights that already sum to 1 to rounding are kept as they are,
        # so with_params(...) keeps a fitted model's weights bit for bit:
        # dividing by a sum one ulp off 1 moves each by an ulp.
        if abs(weights.sum() - 1.0) <= 8 * m * np.finfo(float).eps:
            return weights.copy()
        return weights / weights.sum()

    def __repr__(self) -> str:
        if self.params is not None:
            param_string = "\n".join(
                [
                    f"{name:>10}: {p}"
                    for p, name in zip(
                        self.params.T, self.dist.parameter_names
                    )
                ]
            )
            weight_string = ",\n\t".join([str(w) for w in self.w])
            # Truncated data is fitted by direct maximisation, not EM; a
            # model restored by ``from_dict`` does not know how it was fit.
            fitted_by = {True: "MLE", False: "EM", None: "-"}[
                self._solved or getattr(self, "_truncated", None)
            ]
            peaks = ""
            if self._n_optima is not None:
                peaks = f"\nPeaks               : {self._peaks_in_print()}"
            out = (
                "Parametric Mixture SurPyval Model"
                "\n================================="
                f"\nDistribution        : {self.dist.name}"
                f"\nSub-Distributions   : {self.m}"
                f"\nFitted by           : {fitted_by}"
                f"{_NO_HIGHEST_POINT if self._no_highest_point else ''}"
                f"{maximum_line(self)}"
                f"{peaks}"
                f"{self._data_repr()}"
                f"\nWeights             : \n\t{weight_string}"
                f"\nParameters          :\n{param_string}"
            )

            return out
        else:
            return (
                "Unfitted Parametric Mixture SurPyval Model "
                f"({self.dist.name}, m = {self.m})"
            )

    def _data_repr(self) -> str:
        """The "Data" line of the printout (#508): the units the model was
        fitted to, weighted by ``n``, by kind of censoring and truncation;
        nothing for a model restored without its data."""
        data = self.data
        if data is None or getattr(data, "c", None) is None:
            return ""
        lower, upper = self.dist.support
        return "\nData                : " + data_summary(
            data.c, data.n, data.tl, data.tr, lower, upper, x=data.x
        )

    def _likelihood(self, params: Any) -> Any:
        """Per-observation likelihood of one component (no count powers:
        counts ``n`` enter the log-likelihood as multipliers -- raising the
        per-component likelihood to ``n`` *before* mixing is wrong, since
        ``sum_i w_i f_i^n != (sum_i w_i f_i)^n`` (#254)."""
        self._require_fit_data("_likelihood()")
        data = self.data
        like_o = self.dist.df(data.x_o, *params)
        like_r = self.dist.sf(data.x_r, *params)
        like_l = self.dist.ff(data.x_l, *params)
        like_i = np.exp(self._log_windows(params, data.x_il, data.x_ir))
        like = np.zeros(len(self.data.x))
        # The observation masks, not the raw codes: a censored row with a
        # finite truncation bound on its censored side is an interval
        # (#310, #544).
        like[data.mask_o] = like_o
        like[data.mask_r] = like_r
        like[data.mask_l] = like_l
        like[data.mask_i] = like_i
        return like

    def _component_log_likelihood(self, params: Any) -> Any:
        """Per-observation log-likelihood of one component, floored at
        ``LOG_FLOOR``.

        Formed from the distribution's log functions rather than as the
        log of :meth:`_likelihood`: a density or interval probability that
        underflows to 0 made ``log`` return -inf, a responsibility times
        -inf made the M-step objective infinite, and the optimiser
        stopped after one step (a two-Weibull mixture on interval data
        stalled 250 log-likelihood units short, with no warning). The
        floor keeps an observation a component cannot explain at a finite,
        heavily penalised value instead.
        """
        self._require_fit_data("_component_log_likelihood()")
        data = self.data
        dist = self.dist
        # Each kind of row in one piece, put back in the rows' order by
        # indexing rather than assignment, so that autograd can
        # differentiate it (the EM's M-step and the polish take its
        # gradient, #506). The kinds are the observation masks, not the raw
        # codes: a right-censored row with a finite ``tr`` is the interval
        # [x, tr] and a left-censored row with a finite ``tl`` is [tl, x]
        # (#310), and grouping by code lost them (#544).
        pieces = []
        with np.errstate(all="ignore"):
            if data.mask_o.any():
                pieces.append(dist.log_df(data.x_o, *params))
            if data.mask_r.any():
                pieces.append(dist.log_sf(data.x_r, *params))
            if data.mask_l.any():
                pieces.append(dist.log_ff(data.x_l, *params))
            if data.mask_i.any():
                pieces.append(self._log_windows(params, data.x_il, data.x_ir))
            out = np.concatenate(pieces)[self._row_order()]
            out = np.where(np.isnan(out), LOG_FLOOR, out)
        return np.maximum(out, LOG_FLOOR)

    def _log_windows(
        self, params: Any, lo: npt.NDArray, hi: npt.NDArray
    ) -> Any:
        """The log of one component's probability of each window ``(lo,
        hi]``, floored at ``LOG_FLOOR`` where it has none.

        Taken as the univariate fit takes it
        (``ParametricFitter._window_log_probs``): from the CDFs below the
        component's median, and in log space from the survival function
        above it, ``log S(lo) + log(1 - S(hi) / S(lo))``, where the CDFs
        are both near 1 and their difference had lost its digits (a
        window of probability 8e-11 deep in a BirnbaumSaunders'
        upper tail was 4.4e-9 too large). A bound at or below the
        support's lower edge, or infinite, is taken as its limit without
        being evaluated (its derivative could be NaN: a Weibull's ``(0 /
        alpha) ** beta`` for ``beta < 1``, #582).

        A window the component gives no probability at all (its log is
        ``-inf``) is evaluated again as the whole line, a log of 0 whose
        gradient is 0, and floored: its ``-inf`` would put a NaN into
        the gradient of the search. A row that every component floors so
        adds ``LOG_FLOOR`` under each, and nothing to the gradient; the
        fit warns with their count (:meth:`_warn_if_unexplained_rows`).

        For a very narrow window (a width about 1e-9 of its ends) the
        difference itself is formed from two values that agree to nine
        digits, so its log is good to about 1e-10 to 1e-8 relative on
        either branch.
        """
        dist = self.dist
        dist_params = [params[j] for j in range(dist.k)]
        extra = (0.0, 0.0, 1.0)
        fns = (dist.ff, dist.log_sf, dist.log_ff)
        with np.errstate(all="ignore"):
            out = dist._window_log_probs(
                dist._window_inputs(lo, hi, 0.0, dist_params),
                dist_params,
                extra,
                fns,
            )
            empty = ~onp.isfinite(getval(out))
            if not empty.any():
                return out
            lo = onp.where(empty, -onp.inf, lo)
            hi = onp.where(empty, onp.inf, hi)
            out = dist._window_log_probs(
                dist._window_inputs(lo, hi, 0.0, dist_params),
                dist_params,
                extra,
                fns,
            )
        return np.where(empty, LOG_FLOOR, out)

    def _row_order(self) -> npt.NDArray:
        """The index that puts the rows grouped by kind (exact, right,
        left, interval, as :meth:`_component_log_likelihood` builds
        them) back in
        the data's order."""
        data = self.data
        masks = (data.mask_o, data.mask_r, data.mask_l, data.mask_i)
        grouped = np.concatenate([np.flatnonzero(mask) for mask in masks])
        return np.argsort(grouped)

    def _log_resp(self, w: npt.NDArray, params: Any) -> Any:
        """``log w_i + log L_i`` for every component (rows) and
        observation (columns)."""
        with np.errstate(divide="ignore"):
            log_w = np.log(w)
        return np.array(
            [
                log_w[i] + self._component_log_likelihood(params[i])
                for i in range(self.m)
            ]
        )

    def _log_window_prob(self, params_i: npt.NDArray) -> Any:
        """The log of one component's probability of landing in each
        observation's truncation window ``(tl, tr]`` -- the per-component
        piece of the truncation correction, in log space as
        :meth:`_log_windows` takes it (a ``tl`` deep in the upper tail
        had been ``1 - F(tl)``)."""
        return self._log_windows(params_i, self.data.tl, self.data.tr)

    def neg_ll_of(self, w: npt.NDArray, params: Any) -> Any:
        """Observed negative log-likelihood of the mixture: counts multiply
        in the log domain, and truncated observations are conditioned on
        their window through the mixture probability of the window."""
        self._require_fit_data("neg_ll_of()")
        return self._neg_ll_from(self._log_resp(w, params), w, params)

    def _neg_ll_from(self, log_r: Any, w: Any, params: Any) -> Any:
        """:meth:`neg_ll_of` from ``log_r = _log_resp(w, params)``."""
        # log-sum-exp over the components, so the mixture density of an
        # observation is not lost to underflow in any one of them. In
        # autograd's functions, so the polish can differentiate it (#506).
        with np.errstate(all="ignore"):
            rows = ag_logsumexp(log_r, axis=0)
            ll = np.sum(self.data.n * rows)
            if self._truncated:
                # log sum_i w_i P_i(window), the mixture's probability of
                # each row's window, by log-sum-exp as the rows are
                log_win = np.array(
                    [
                        np.log(w[i]) + self._log_window_prob(params[i])
                        for i in range(self.m)
                    ]
                )
                windows = ag_logsumexp(log_win, axis=0)
                lost = self._windows_lost(getval(rows), getval(windows))
                if lost.any():
                    rows = np.where(lost, 0.0, rows - windows)
                    given = self._given_windows(lost, w, params)
                    return -(
                        np.sum(self.data.n * rows)
                        + np.sum(self.data.n[lost] * given)
                    )
                ll = ll - np.sum(self.data.n * windows)
        return -ll

    @staticmethod
    def _windows_lost(rows: npt.NDArray, windows: npt.NDArray) -> npt.NDArray:
        """The rows that no component explains, by their log-likelihoods
        ``rows``, in a window that the mixture gives next to no probability
        either, by its logs ``windows``.

        Such a row's is the floor, ``LOG_FLOOR``, and not its own, while its
        window's goes on falling: the difference is no probability. A life
        in an interval came out more likely than the window it lies in, and
        the search ran after it: of 360 random truncated mixtures five came
        back with a log-likelihood of 0 to 7e23 at parameters like 1e17, one
        of them after eight minutes. The row counts as the floor alone.

        (Unless a unit can do what it did given its window, by
        :meth:`_given_windows`, which then has its likelihood.)

        Only from where a window is within a hundredth of the floor: short
        of it the difference is still a penalty (100 or more a unit), which
        no search takes for an answer."""
        unexplained = rows <= LOG_FLOOR * (1.0 - 1e-9)
        return unexplained & (windows < 0.99 * LOG_FLOOR)

    def _given_windows(
        self, lost: npt.NDArray, w: npt.NDArray, params: Any
    ) -> Any:
        """The log-likelihood of each row in ``lost`` given its window, where
        both have next to no chance under every component: of a unit that
        entered long after the others failed, say, and was found failed
        (``_since_entry``). The log chance ``a_i`` of the window's edge under
        a component is a huge number there. Only its distance to the largest
        of them enters: with ``b_i`` the row's and ``e_i`` the window's log
        chance given the edge, the row's is ``sum w_i exp(a_i + b_i)`` over
        ``sum w_i exp(a_i + e_i)``. ``LOG_FLOOR`` where it has none so
        either."""
        data = self.data
        at = onp.flatnonzero(lost)
        x, c = data.x[at], data.c[at]
        low, high = (x, x) if x.ndim == 1 else x.T
        entry, end = data.t[at].T
        exact = c == 0
        ages = Ages(
            onp.where(c == -1, entry, low),
            onp.where(c == 1, end, high),
            entry,
            end,
        )
        dist, start = self.dist, float(self.dist.support[0])
        start = start if onp.isfinite(start) else -onp.inf

        def life(i: int) -> Life:
            own = [params[i][j] for j in range(dist.k)]

            def of(name: str) -> Callable[..., Any]:
                return lambda x, _: getattr(dist, name)(x, *own)

            return Life(of("log_df"), of("log_sf"), of("log_ff"), of("hf"))

        def edges(name: str, by: npt.NDArray, some: npt.NDArray) -> Any:
            """The log chance of the edge under each component, 0 where the
            window has none."""
            safe = onp.where(some, by, by[some][0]) if some.any() else None
            if safe is None:
                return onp.zeros((self.m, at.size))
            return np.array(
                [
                    np.where(some, getattr(life(i), name)(safe, at), 0.0)
                    for i in range(self.m)
                ]
            )

        out: Any = onp.full(at.size, LOG_FLOOR)
        taken = onp.zeros(at.size, dtype=bool)
        for way, name, by, some in (
            (ALIVE, "log_sf", entry, onp.isfinite(entry) & (entry > start)),
            (FAILED, "log_ff", end, onp.isfinite(end)),
        ):
            chances = edges(name, by, some & ~taken)
            top = onp.argmax(getval(chances), axis=0)
            columns = onp.arange(at.size)
            # (next to none under all of them, as the window is lost: with a
            # weight as small as 1e-300 the largest is not above this)
            here = onp.max(getval(chances), axis=0) < 0.5 * LOG_FLOOR
            here = here & some & ~taken & onp.isfinite(getval(chances)).any(0)
            if not here.any():
                continue
            taken = taken | here
            k = onp.flatnonzero(here)
            apart = chances - chances[top, columns]
            rows, windows = [], []
            for i in range(self.m):
                row, window = parts_given_window(
                    life(i),
                    Ages(*(v[k] for v in ages)),
                    k,
                    exact[k],
                    way,
                    start,
                )
                weight = np.log(w[i]) + np.maximum(apart[i][k], LOG_FLOOR)
                rows.append(weight + added_up(row, k.size, LOG_FLOOR))
                windows.append(weight + added_up(window, k.size, LOG_FLOOR))
            value = ag_logsumexp(np.array(rows), axis=0)
            value = value - ag_logsumexp(np.array(windows), axis=0)
            value = np.where(onp.isfinite(getval(value)), value, LOG_FLOOR)
            value = np.maximum(value, LOG_FLOOR)
            out = np.where(here, value[onp.cumsum(here) - 1], out)
        return out

    def _Q(self, params: Any) -> Any:
        """EM M-step objective: the (negative) expected complete-data
        log-likelihood over the component labels -- counts times
        responsibilities times each component's log-likelihood."""
        self._require_fit_data("_Q()")
        params = params.reshape(self.m, self.dist.k)
        total = 0.0
        for i in range(self.m):
            # Finite by construction (see _component_log_likelihood), so a
            # zero responsibility contributes exactly 0 and none inf.
            loglike = self._component_log_likelihood(params[i])
            total -= np.sum(self.data.n * self._resp[i] * loglike)
        return total

    def _expectation(self) -> Any:
        """EM E-step: set each observation's responsibilities ``_resp`` (the
        probability it belongs to each component, given the current fit)
        and the count-weighted mixing weights ``w``."""
        # Normalised in the log domain: dividing likelihoods that had all
        # underflowed to 0 gave 0/0 responsibilities (and the overflow
        # and invalid-value warnings of a discrete mixture).
        cached = self.__dict__.pop("_log_resp_cache", None)
        if (
            cached is not None
            and cached[0] is self.w
            and cached[1] is self.params
        ):
            # What the last EM iteration computed for its likelihood, at
            # these same weights and parameters (#589).
            log_r = cached[2]
        else:
            log_r = self._log_resp(self.w, self.params)
        with np.errstate(all="ignore"):
            self._resp = np.exp(log_r - logsumexp(log_r, axis=0))
        # Mixing weights are count-weighted responsibility totals.
        self.w = (self._resp * self.data.n).sum(axis=1) / self.data.n.sum()

    def _maximisation(self) -> Any:
        """EM M-step: refit every component's parameters by minimising
        :meth:`_Q` with the current responsibilities held fixed, on its
        exact (autograd) gradient (#506); finite differences of it were
        60% of a fit's time.

        ``Q`` and its gradient come from one autograd pass
        (``value_and_grad``), which computes the value anyway; scipy
        asking for them separately evaluated ``Q`` twice at every point,
        and ``Q`` at the start is the search's first evaluation (#589).
        Both are the same numbers as before, so the step is too.
        """
        bounds = self.dist.bounds * self.m
        x0 = self.params.ravel()
        jac = self._Q_jac()
        res = None
        with np.errstate(all="ignore"):
            if jac is not None:
                # A bound of 0 (a scale or shape) held just inside: the
                # gradient there is 0 / 0.
                inner = [(1e-10 if lo == 0 else lo, hi) for lo, hi in bounds]
                value_and_jac = self._Q_value_and_grad()
                at_x0: list = []

                def fun(p: npt.NDArray) -> Any:
                    q, g = value_and_jac(p)
                    g = np.asarray(g, dtype=float)
                    if not np.all(np.isfinite(g)):
                        raise _NonFiniteGradient
                    if not at_x0 and np.array_equal(p, x0):
                        at_x0.append(q)
                    return q, g

                try:
                    res = minimize(
                        fun,
                        x0,
                        jac=True,
                        bounds=inner,
                        options=self._m_step_options(),
                    )
                except _NonFiniteGradient:
                    res = None
                # Where the gradient breaks down (a component heading for
                # a point mass, whose shape runs off to 1e4 and beyond) or
                # the step makes Q worse, finite differences as before.
                if res is not None:
                    q0 = at_x0[0] if at_x0 else self._Q(x0)
                    slack = 1e-8 * max(1.0, abs(q0))
                    if not (
                        np.all(np.isfinite(res.x)) and res.fun <= q0 + slack
                    ):
                        res = None
            if res is None:
                res = minimize(self._Q, x0, bounds=bounds)
        self.params = res.x.reshape(self.m, self.dist.k)

    def _Q_jac(self) -> Callable[..., Any] | None:
        """The gradient of :meth:`_Q` by autograd, or ``None`` (finite
        differences) for a distribution autograd cannot differentiate."""
        # Kept for the fit in progress (``fit`` drops it: a closure would
        # stop the model being pickled); False where autograd fails.
        cached = self.__dict__.get("_Q_jac_cache")
        if cached is not None:
            return cached or None
        jac = grad(self._Q)
        try:
            with np.errstate(all="ignore"), ignoring_warnings():
                g = np.asarray(jac(self.params.ravel()), dtype=float)
            usable = bool(np.all(np.isfinite(g)))
        except Exception:
            usable = False
        self._Q_jac_cache = jac if usable else False
        return jac if usable else None

    def _m_step_options(self) -> dict:
        """L-BFGS-B's options in the M-step: scipy's defaults for plain
        EM, tight ones for SQUAREM (see :meth:`_squarem_steps`)."""
        if self._exact_m_step:
            return {"ftol": 1e-15, "gtol": 1e-10}
        return {}

    def _Q_value_and_grad(self) -> Callable[..., Any]:
        """:meth:`_Q` and its autograd gradient in one pass, kept for the
        fit in progress like :meth:`_Q_jac`."""
        cached = self.__dict__.get("_Q_value_and_grad_cache")
        if cached is None:
            cached = value_and_grad(self._Q)
            self._Q_value_and_grad_cache = cached
        return cached

    def _em_iteration(self) -> Any:
        """One EM iteration (:meth:`_expectation` then
        :meth:`_maximisation`), after which ``_neg_ll`` holds the observed
        negative log-likelihood."""
        self._expectation()
        self._maximisation()
        # Convergence is tracked on the observed likelihood, not the
        # M-step objective. Its log-responsibilities are the next E-step's.
        log_r = self._log_resp(self.w, self.params)
        self._log_resp_cache = (self.w, self.params, log_r)
        self._neg_ll = self._neg_ll_from(log_r, self.w, self.params)

    def _em(
        self, tol: float = 1e-10, max_iter: int = 1000, budget: int = 20
    ) -> str | None:
        """Fit by EM, polished by direct maximum likelihood (#506).

        EM moves linearly, and on a censored mixture it can crawl along a
        flat direction of the likelihood for all ``max_iter`` iterations
        (it stops when two iterations' negative log-likelihoods are within
        ``tol``), warning that it had not converged at what was already
        the maximum, after 17 s. So after ``budget`` iterations, or
        sooner where it converges, its answer is polished by BFGS on the
        observed likelihood with its exact gradient (``_polish``), and
        accepted when that is a verified maximum: a zero gradient and a
        positive-definite Hessian. Only if it is not does EM go on to
        ``max_iter``, polished again. Returns ``None`` for a verified
        maximum, else why it is not (for ``warn_unverified``, which
        :meth:`fit` gives unless the likelihood has no finite maximum).

        A mixture's likelihood has more than one maximum, so this short
        run is made from two starts where they differ (#582): the current
        weights and parameters (:meth:`_initialise_params`), and the split
        of :meth:`_failure_split_start`. The better is kept
        (:meth:`_better_start`) and, only if it is not verified, run on:
        by SQUAREM where ``fit`` was given ``em="squarem"``
        (:meth:`_squarem_steps`; #589). The short run is plain EM either
        way, so a fit verified after it is the same with either option.
        """
        verified, converged = self._em_from_starts(tol, budget)
        if verified:
            return None
        if not converged:
            converged = self._em_steps(
                tol, max_iter - budget, self._em_method == "squarem"
            )
            if self._polish():
                return None
        if not converged:
            return "EM reached its iteration limit"
        return "EM converged where the likelihood is not a verified maximum"

    def _em_from_starts(self, tol: float, budget: int) -> tuple[bool, bool]:
        """Up to ``budget`` EM iterations then the polish, from each start
        in turn, leaving the model at the better end point (see
        :meth:`_em`); whether that is a verified maximum, and whether its
        EM run converged."""
        starts = [(self.w, self.params)]
        other = self._failure_split_start()
        if other is not None and not np.allclose(other[1], self.params):
            starts.append(other)
        best: tuple | None = None
        for w, params in starts:
            self.w, self.params = w, params
            converged = self._em_steps(tol, budget)
            verified = self._polish()
            end = (verified, float(self._neg_ll), converged)
            if best is None or self._better_start(end, best[0]):
                best = (end, self.w, self.params, self._resp)
        assert best is not None
        (verified, loglike, converged), self.w, self.params, self._resp = best
        self._neg_ll = loglike
        return verified, converged

    def _better_start(self, end: tuple, best: tuple) -> bool:
        """Whether the end point ``end`` of a start, ``(verified,
        negative log-likelihood, converged)``, beats ``best``: a verified
        maximum beats one that is not (a likelihood that grows without
        bound as a component collapses onto a point mass is higher, and
        no answer), and otherwise the higher likelihood wins, by more than
        1e-6 per observation where both are verified -- so that two
        polishes of the same maximum, which agree to about that, keep the
        first start's (the fit as it was before #582)."""
        if end[0] != best[0]:
            return bool(end[0])
        margin = 1e-6 * float(np.sum(self.data.n)) if end[0] else 0.0
        return end[1] < best[1] - margin

    def _failure_split_start(self) -> tuple[npt.NDArray, Any] | None:
        """A second EM start (#582): the failures, by count, cut into
        ``m`` consecutive blocks, each component fitted to one block, and
        every survivor (right-censored row) given to the last.

        :meth:`_initialise_params` cuts the *rows* into blocks, survivors
        and all. On field data -- a few early failures, a long tail of
        survivors, counts per row -- that mixes the early failures with
        survivors, and the fit went to a different maximum: a 3%
        defective sub-population plus wear-out fitted as 26% with a
        1,000-year life. Here the first component starts on the earliest
        failures, with their share of the units as its weight, and the
        last component holds the survivors, which is the usual reliability
        shape (infant mortality plus wear-out). ``None`` where a block
        cannot be fitted (fewer than ``k + 1`` distinct failure rows for
        it).
        """
        data, m, k = self.data, self.m, self.dist.k
        failed = np.flatnonzero(data.c != 1)
        if len(failed) < m * (k + 1):
            return None
        cum = np.cumsum(data.n[failed])
        blocks = []
        start = 0
        for i in range(1, m):
            end = int(np.searchsorted(cum, cum[-1] * i / m)) + 1
            end = max(end, start + k + 1)
            blocks.append(failed[start:end])
            start = end
        if len(failed) - start < k + 1:
            return None
        survivors = np.flatnonzero(data.c == 1)
        blocks.append(np.concatenate([failed[start:], survivors]))
        params = np.zeros((m, k))
        w = np.zeros(m)
        try:
            with np.errstate(all="ignore"), ignoring_warnings():
                for i, rows in enumerate(blocks):
                    rows = np.sort(rows)
                    params[i] = self.dist.fit(
                        x=data.x[rows], c=data.c[rows], n=data.n[rows]
                    ).params
                    w[i] = data.n[rows].sum()
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None
        if not np.all(np.isfinite(params)):
            return None
        return w / w.sum(), params

    def _em_steps(
        self, tol: float, max_iter: int, accelerate: bool = False
    ) -> bool:
        """Up to ``max_iter`` EM iterations; whether two in a row came
        within ``tol`` of each other in the negative log-likelihood.
        ``accelerate`` runs them by :meth:`_squarem_steps`."""
        if max_iter < 1:
            return False
        if accelerate:
            self._exact_m_step = True
            try:
                return self._squarem_steps(tol, max_iter)
            finally:
                self._exact_m_step = False
        self._em_iteration()
        f0 = self._neg_ll
        for _ in range(max_iter - 1):
            self._em_iteration()
            f1 = self._neg_ll
            if np.abs(f0 - f1) <= tol:
                return True
            f0 = f1
        return False

    def _squarem_steps(self, tol: float, max_iter: int) -> bool:
        """Up to ``max_iter`` EM iterations accelerated by SQUAREM (#589;
        Varadhan and Roland, 2008, scheme S3); whether two EM iterations
        in a row came within ``tol`` of each other, as for plain EM.

        Each cycle takes two EM steps from ``theta0`` (in the coordinates
        of :meth:`_pack`), ``theta1`` and ``theta2``, and from
        ``r = theta1 - theta0`` and ``v = theta2 - theta1 - r``
        extrapolates to ``theta0 - 2 a r + a**2 v`` with
        ``a = -|r| / |v|`` (at most -1; ``a = -1`` is ``theta2``), then
        takes one EM step from there. Where that ends below ``theta2`` in
        likelihood (or cannot be evaluated), the cycle ends at ``theta2``
        instead, so no cycle does worse than two plain EM steps. Where EM
        crawls along a flat direction, the extrapolation takes the many
        small steps at once.

        The M-steps are solved to full precision here (``ftol`` 1e-15,
        ``gtol`` 1e-10, against scipy's 2.2e-9 and 1e-5): the
        extrapolation assumes the steps are those of one smooth map, and
        steps that stop at scipy's tolerances wander by more than EM's
        own progress near the maximum. With them, plain EM on a censored
        two-Weibull mixture also stalled 1.3e-4 below the maximum after
        1000 iterations; this reaches it in about 40.
        """
        used = 0
        while used < max_iter:
            theta0 = self._pack(self.w, self.params)
            self._em_iteration()
            f1, used = self._neg_ll, used + 1
            if used >= max_iter:
                return False
            theta1 = self._pack(self.w, self.params)
            self._em_iteration()
            f2, used = self._neg_ll, used + 1
            if np.abs(f1 - f2) <= tol:
                return True
            if used >= max_iter:
                return False
            state2 = (self.w, self.params, f2)
            theta2 = self._pack(self.w, self.params)
            r = theta1 - theta0
            v = theta2 - theta1 - r
            norm_v = float(np.sqrt(np.sum(v**2)))
            if not (np.all(np.isfinite(v)) and norm_v > 0):
                continue
            a = min(-float(np.sqrt(np.sum(r**2))) / norm_v, -1.0)
            if a == -1.0:
                continue
            try:
                with np.errstate(all="ignore"):
                    self.w, self.params = (
                        np.asarray(z, dtype=float)
                        for z in self._unpack(theta0 - 2 * a * r + a**2 * v)
                    )
                    self._em_iteration()
                ok = bool(np.isfinite(self._neg_ll) and self._neg_ll <= f2)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                ok = False
            used += 1
            if not ok:
                self.w, self.params, self._neg_ll = state2
                self.__dict__.pop("_log_resp_cache", None)
        return False

    def _pack(self, w: npt.NDArray, params: npt.NDArray) -> npt.NDArray:
        """The weights and parameters as the unconstrained vector the
        polish searches: ``m - 1`` log-ratios of the weights to the last
        one, then each component's parameters, a bounded one as the log
        of its distance from the bound (or the logit between two)."""
        w = np.asarray(w, dtype=float)
        free = []
        # A weight of 0 or a parameter on its bound maps to an infinite
        # coordinate, which the caller checks for.
        with np.errstate(all="ignore"):
            logits = np.log(w[:-1]) - np.log(w[-1])
            for row in np.asarray(params, dtype=float):
                for value, (lo, hi) in zip(row, self.dist.bounds):
                    if lo is not None and hi is not None:
                        u = (value - lo) / (hi - lo)
                        free.append(np.log(u) - np.log1p(-u))
                    elif lo is not None:
                        free.append(np.log(value - lo))
                    elif hi is not None:
                        free.append(np.log(hi - value))
                    else:
                        free.append(value)
        return np.concatenate([logits, np.array(free, dtype=float)])

    def _unpack(self, theta: Any) -> Any:
        """The inverse of :meth:`_pack` (autograd-differentiable): the
        weights by softmax, and the parameters back on their scale."""
        m, k = self.m, self.dist.k
        logits = np.concatenate([theta[: m - 1], np.zeros(1)])
        log_w = logits - ag_logsumexp(logits)
        rows = []
        for i in range(m):
            row = []
            for j, (lo, hi) in enumerate(self.dist.bounds):
                u = theta[m - 1 + i * k + j]
                if lo is not None and hi is not None:
                    row.append(lo + (hi - lo) / (1.0 + np.exp(-u)))
                elif lo is not None:
                    row.append(lo + np.exp(u))
                elif hi is not None:
                    row.append(hi - np.exp(u))
                else:
                    row.append(u)
            rows.append(row)
        return np.exp(log_w), np.array(rows)

    def _location_units(self, params: npt.NDArray) -> npt.NDArray:
        """The unit of each coordinate of :meth:`_pack`: 1 for a log, and
        its component's scale for a location (a Normal's ``mu``), the one
        kind of coordinate in the unit of time. A move of 1 in it is tiny
        for times in the millions and enormous for times in millionths."""
        bounds = [tuple(b) for b in self.dist.bounds]
        scales = [j for j, b in enumerate(bounds) if b == (0, None)]
        params = np.asarray(params, dtype=float)
        unit = np.ones(self.m - 1 + self.m * len(bounds))
        if len(scales) == 1:
            for j, b in enumerate(bounds):
                if b == (None, None):
                    unit[self.m - 1 + j :: len(bounds)] = params[:, scales[0]]
        return unit

    def _polish(self) -> bool:
        """Direct maximum likelihood from the current weights and
        parameters (#506): BFGS on the observed negative log-likelihood,
        in the unconstrained coordinates of :meth:`_pack` and on its
        autograd gradient, the answer kept where it is better. Whether
        the result is a verified maximum (``is_local_minimum``: a zero
        gradient and a positive-definite Hessian)."""
        from .fitters import is_local_minimum, preconditioned_bfgs

        def fun(theta: Any) -> Any:
            w, params = self._unpack(theta)
            return self.neg_ll_of(w, params)

        n_obs = float(np.sum(self.data.n))
        jac, hess = grad(fun), hessian(fun)
        x0 = self._pack(self.w, self.params)
        if not np.all(np.isfinite(x0)):
            # A weight of 0, or a parameter on its bound: no interior
            # point to polish from.
            return False
        floor = self._location_units(self.params)
        with np.errstate(all="ignore"), ignoring_warnings():
            try:
                f0 = float(fun(x0))
                res = preconditioned_bfgs(
                    fun, x0, (), jac, obj_scale=n_obs, floor=floor
                )
            except Exception:
                return False
            x = x0
            if np.all(np.isfinite(res.x)) and res.fun <= f0:
                x = res.x
                self.w, self.params = self._unpack(x)
                self.w = np.asarray(self.w, dtype=float)
                self.params = np.asarray(self.params, dtype=float)
                self._neg_ll = float(res.fun)
            try:
                return is_local_minimum(
                    fun,
                    jac,
                    hess,
                    x,
                    floor=self._location_units(self.params),
                    obj_scale=n_obs,
                )
            except Exception:
                return False

    def _initialise_params(self) -> Any:
        """The EM starting point: cut the (sorted) data into ``m``
        consecutive blocks, fit one component to each block, and weight
        the components equally."""
        splits_x = np.array_split(self.data.x, self.m)
        splits_c = np.array_split(self.data.c, self.m)
        splits_n = np.array_split(self.data.n, self.m)
        params = np.zeros(shape=(self.m, self.dist.k))

        for i in range(self.m):
            params[i, :] = self.dist.fit(
                x=splits_x[i], c=splits_c[i], n=splits_n[i]
            ).params
        self.params = params
        self.w = np.ones(shape=(self.m)) / self.m

    @staticmethod
    def fit_bayes(*args: Any, **kwargs: Any) -> Any:
        """
        Refuses: a mixture has no Bayesian fit in SurPyval.

        Its likelihood is the same whichever component is called the
        first (label switching), so its posterior has a peak for every
        numbering of the components, and neither a single normal (the
        Laplace approximation) nor the grid describes it. Sample it with
        PyMC through :func:`surpyval.pymc.mixture_likelihood`, which
        numbers the components in order of one parameter (by default
        the family's scale or location, component 0 the shortest-lived)
        so that the labels cannot switch.

        Examples
        --------
        >>> import surpyval as sp
        >>> sp.MixtureModel.fit_bayes(
        ...     [1, 2, 3], dist=sp.Weibull)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: A mixture has no fit_bayes: ...
        """
        raise ValueError(
            "A mixture has no fit_bayes: its likelihood is the same "
            "whichever component is called the first, so the posterior "
            "has a peak for every numbering of the components (label "
            "switching), which the Laplace approximation (one normal) and "
            "the grid cannot describe. Sample it with PyMC: "
            "surpyval.pymc.mixture_likelihood(dist, x=..., weights=w, "
            "alpha=..., beta=...) inside a pm.Model, which numbers the "
            "components in order of one parameter (by default the "
            "family's scale or location, so that component 0 has the "
            "shortest life: a Weibull's alpha increasing) so that the "
            "labels cannot switch; see 'Mixtures' in PyMC with SurPyval. "
            "For a "
            "cured fraction (a single component and units that never "
            "fail), dist.fit_bayes(..., lfp=True) or "
            "MixtureCure(dist).fit_bayes is the Bayesian fit."
        )

    @staticmethod
    def fit_bayes_from_df(*args: Any, **kwargs: Any) -> Any:
        """Refuses, as :meth:`fit_bayes` does."""
        try:
            MixtureModel.fit_bayes()
        except ValueError as error:
            said = str(error).replace("fit_bayes", "fit_bayes_from_df", 1)
            raise ValueError(said) from None

    @_FitMethod
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        *,
        em: str = "plain",
        hr: float | None = None,
        solve: bool = False,
    ) -> Any:
        """
        Fit the mixture to data.

        Call it on the class, ``MixtureModel.fit(x, ..., dist=Weibull,
        m=2)``, to build and fit a model in one step, as with every other
        fitter; or on a model built with ``MixtureModel(dist, m)``, which
        it fits in place. Either way it returns the fitted model, with the
        ``params`` (one row per sub-distribution) and mixing weights ``w``.
        Untruncated data is fitted by the EM algorithm; truncated data by
        direct maximisation of the truncated likelihood.

        Parameters
        ----------

        x : array like, optional
            Array of observations of the random variables. If x is
            :code:`None`, xl and xr must be provided.
        c : array like, optional
            Array of censoring flags. 0 is observed (the event, such as a
            failure, a death or a relapse, happened at ``x``), 1 is right
            censored (no event by ``x``), -1 is left censored (the event was
            before ``x``) and 2 is interval censored. A status column in which
            1 marks the event is the reverse: pass ``1 - status``. If not
            provided will assume all values are observed.
        n : array like, optional
            Array of counts for each x. If data is provided as counts, then
            this can be provided. If :code:`None` will assume each
            observation is 1.
        t : 2D-array like, optional
            2D array like of the left and right values at which the
            respective observation was truncated. If not provided it assumes
            that no truncation occurs.

        tl : array like or scalar, optional
            Values of left truncation for observations. If it is a scalar
            value assumes each observation is left truncated at the value.
            If an array, it is the respective 'late entry' of the observation

        tr : array like or scalar, optional
            Values of right truncation for observations. If it is a scalar
            value assumes each observation is right truncated at the value.
            If an array, it is the respective right truncation value for each
            observation

        xl : array like, optional
            Array like of the left array for 2-dimensional input of x. This
            is useful for data that is all intervally censored. Must be used
            with the :code:`xr` input.

        xr : array like, optional
            Array like of the right array for 2-dimensional input of x. This
            is useful for data that is all intervally censored. Must be used
            with the :code:`xl` input.
        dist : surpyval distribution
            The distribution of every component. Keyword only, and only on
            the class call (a model already has its ``dist``).
        m : int, optional
            The number of components (default 2). Keyword only, and only
            on the class call.
        em : {'plain', 'squarem'}, optional
            How the EM iterations run (keyword only). ``'plain'`` (the
            default) is the EM algorithm itself; ``'squarem'`` accelerates
            it with SQUAREM (Varadhan and Roland, 2008), which extrapolates
            along the path two EM steps take and keeps the result only
            where the likelihood is no lower than after those two steps.
            It needs far fewer iterations where EM crawls (a fit that
            cannot verify its maximum after the first 20, and runs on
            towards 1000), and ends at the same verified maximum where
            both reach one, to the precision of its verification; it may,
            like any change of path, reach a different local maximum.
            Truncated data is fitted directly, not by EM, and ignores it.
        hr : float, optional
            Refused unless 1 (keyword only): a mixture does not carry a
            hazard ratio. To fit data with a known one, fit a single
            distribution, ``Dist.fit(..., hr=hr)``.
        solve : bool, optional
            Whether to look for every peak of the likelihood (keyword only).
            A mixture's likelihood has several, as a rule, and the usual fit
            ends at one of them. With ``solve=True`` the search climbs from
            many starts, and ``model.solution.compare()`` lists every peak
            that it found, with how likely the data are at each. They are
            those that were found: nothing shows that there are no more.

            The fit is then the highest *ordinary* peak: one each of whose
            components rests on as many failures, or more, as it has numbers
            of its own, its parameters and its weight (three for a Weibull).
            A component that closes on two failures which happen to be close
            together makes a narrow peak, often the highest of all, that says
            nothing of the units still to come. Such peaks are listed with the
            others, and ``model.solution.pick(k)`` gives the model at any of
            them. Failures at the same known age count as one here.

            For a Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic or
            LogLogistic all starts climb at once, and two components take
            about a second or less. For another distribution each start is
            fitted by itself, and there are fewer of them. A bootstrap refits
            from the fit's own peak.

        Returns
        -------

        MixtureModel
            The fitted model (on a model, the model itself).

        Warns
        -----
        UserWarning
            "No finite maximum" when a component has collapsed onto a
            point mass (every row it explains is consistent with one time),
            where a mixture's likelihood grows without bound. With
            ``solve=True``, where no peak that was found is an ordinary one.

        Examples
        --------

        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17 ,17, 18, 19]
        >>> # A Weibull Mixture Model with 2 sub-distributions
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm
        Parametric Mixture SurPyval Model
        =================================
        Distribution        : Weibull
        Sub-Distributions   : 2
        Fitted by           : EM
        Maximum             : local. A mixture's likelihood has no highest
                              point. These are the sensible estimates, and
                              nothing is wrong with your data.
        Data                : 17 units: 17 events at 15 unique times
        Weights             :
                0.6184891886499861,
                0.381510811350014
        Parameters          :
             alpha: [ 6.32508961 17.37701969]
              beta: [ 1.83105154 12.01392721]

        Every peak that a search finds, side by side. Three of them have a
        component on two failures that are close together:

        >>> x = [11, 12, 14, 15, 19, 70, 73, 96, 136, 166, 182, 187, 195]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2, solve=True)
        >>> table = wmm.solution.compare(at=100).astype(float).round(2)
        >>> table.loc[["below_best", "fewest_failures", "sf(100)"]]
        optimum           fit     2     3     4     5     6
        below_best       0.00  1.82  3.33  5.01  5.02  6.50
        fewest_failures  4.99  3.94  3.76  1.86  1.88  1.61
        sf(100)          0.49  0.43  0.39  0.37  0.37  0.30
        """

        _refuse_hr(hr)
        check_option("em", em, EM_METHODS)
        data = SurpyvalData(x=x, c=c, n=n, t=t, tl=tl, tr=tr, xl=xl, xr=xr)

        # Count observations from the validated data so ``xl``/``xr``-only
        # input works (#254), and weigh by counts.
        if data.n.sum() < self.m * (self.dist.k + 1):
            raise ValueError("More parameters than data points")

        self.data = data
        self._em_method = em
        # A refit in place: the criteria are recomputed from the new fit
        self._ic_n = None
        self._solved = bool(solve)
        self._other_peaks, self._n_optima = (), None
        self._no_highest_point = False
        self.maximum, self.maximum_gap = "unknown", None
        for name in _mixture_optima.FOUND_SINCE:
            self.__dict__.pop(name, None)
        self._truncated = bool(np.isfinite(data.t).any())
        self._resp = np.ones(shape=(self.m, len(self.data.x))) / self.m

        self._initialise_params()

        if self._truncated:
            # The truncation correction couples the components through the
            # mixture window probability, so the label-based EM does not
            # apply; maximise the observed truncated likelihood directly,
            # and verify the answer as the EM path does (#254, #560).
            unverified = (
                None
                if self._direct_from_starts()
                else "the search's answer is not a verified maximum"
            )
        else:
            try:
                unverified = self._em()
            finally:
                # Closures and arrays of the fit in progress (a closure
                # would stop the model being pickled)
                for name in _FIT_CACHES:
                    self.__dict__.pop(name, None)
        if solve:
            unverified = _mixture_optima.solve(self, unverified)
        # One warning: a component collapsed onto a point mass has no
        # finite maximum, which is also why its search was not verified.
        # Nor is a fit verified where a component's parameter is not
        # determined by the data, however level the likelihood is there.
        # (one whose part has run off is next to a limit that is no mixture,
        # however near the slopes are to 0)
        if self._warn_if_lfp_limit():
            self.maximum = "no finite maximum"
        elif self._is_proven():
            self.maximum = reached(True, proven=True)
            self._warn_if_barely_determined()
        elif self._warn_if_point_mass():
            self.maximum = "no finite maximum"
        elif (unverified := unverified or self._undetermined()) is not None:
            self.maximum = "unverified"
            warn_unverified("The mixture fit", unverified, "check the fit")
        else:
            self._no_highest_point = mixture_has_no_ceiling(
                self.dist, data, self.m
            )
            self.maximum = (
                "local maximum" if self._no_highest_point else reached(True)
            )
            self._warn_if_barely_determined()
        self._warn_if_unexplained_rows()
        if solve:
            _mixture_optima.settle(self)
        return self

    # -- the peaks of the likelihood (``model.solution``) --------------------

    #: Whether the fit looked for every peak, those that it is not at, and the
    #: failures in its own component with the fewest
    _solved: bool = False
    _other_peaks: tuple = ()
    _fewest: float = onp.inf

    def _known_optima(self) -> OptimaCount:
        if self._n_optima is None:
            return OptimaCount(
                None,
                "not known",
                "the fit looks for others with solve=True",
            )
        why = "a search found them, and it can miss one"
        return OptimaCount(self._n_optima, "at least", why)

    def _optima_in_words(self) -> str:
        return _mixture_optima.in_words(self)

    def _peaks_in_print(self) -> str:
        gap = "\n" + " " * 22
        return (
            self._optima_in_words().replace(", ", "," + gap)
            + f",{gap}listed by solution.compare()"
        )

    def _weights_of_parts(self) -> npt.NDArray:
        return onp.array(self.w, dtype=float)

    def _other_optima(self) -> list[Optimum]:
        return [
            Optimum(peak.params, peak.below, 0.0, peak.w)
            for peak in self._other_peaks
        ]

    def _others_to_save(self) -> dict:
        if self._n_optima is None:
            return {}
        return {
            "fewest_failures": float(self._fewest),
            "other_peaks": [
                {
                    "w": onp.asarray(peak.w).tolist(),
                    "params": onp.asarray(peak.params).tolist(),
                    "below": float(peak.below),
                    "fewest_failures": float(peak.fewest),
                }
                for peak in self._other_peaks
            ],
        }

    def _compare_optima(self, at: npt.ArrayLike | None) -> Any:
        if self._n_optima is None:
            self._fewest = (
                onp.nan
                if self.data is None
                else _mixture_optima._fewest(self, self.w, self.params)
            )
        return _mixture_optima.compared(self, at)

    def _pick_optimum(self, k: int) -> MixtureModel:
        return _mixture_optima.picked(self, k)

    def _is_proven(self) -> bool:
        """Whether the fit is proven to be the most likely of all mixtures of
        its family (``_mixture_proof``): it is then at that maximum, to the
        last step of Newton's method."""
        found = prove_mixture(self.dist, self.data, self.w, self.params)
        if found is None:
            return False
        params = found.params.reshape(self.m, self.dist.k)
        with np.errstate(all="ignore"):
            neg_ll = float(self.neg_ll_of(found.w, params))
        if not neg_ll <= self._neg_ll + 1e-9 * max(1.0, abs(neg_ll)):
            # (it is not of this likelihood)
            return False
        self.w, self.params, self._neg_ll = found.w, params, neg_ll
        self.maximum_gap = found.short_by
        return True

    def _warn_if_unexplained_rows(self) -> None:
        """Warn, with the count, where the fitted mixture gives some rows
        probability 0 under every component (to double precision, even in
        log space): each such row contributes the floor ``LOG_FLOOR`` to
        the log-likelihood under every component, and nothing to its
        gradient, so the fit is the fit to the other rows. (A row one
        component explains is not counted: the mixture explains it.)"""
        data = self.data
        with np.errstate(all="ignore"):
            floored = np.array(
                [
                    np.asarray(
                        self._component_log_likelihood(self.params[i]), float
                    )
                    <= LOG_FLOOR
                    for i in range(self.m)
                ]
            )
        rows = floored.all(axis=0) & (data.n > 0)
        if rows.any() and self._truncated:
            # (nor one that is likely given its window)
            with np.errstate(all="ignore"):
                given = self._given_windows(rows, self.w, self.params)
            rows[np.flatnonzero(rows)[np.asarray(given) > LOG_FLOOR]] = False
        if not rows.any():
            return
        count, units = int(rows.sum()), int(data.n[rows].sum())
        warnings.warn(
            f"{count} row(s) ({units} observation(s)) have probability 0 "
            "under every component at the fitted parameters, even in log "
            f"space: each adds the floor {LOG_FLOOR:g} to the "
            "log-likelihood and nothing to its gradient, so the fit "
            "ignores them. Check those rows (a time outside every "
            "component's support, or a window far in every tail), or fit "
            "another distribution or more components.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def _warn_if_lfp_limit(self) -> bool:
        """Warn when a component has run off past the data (#650), and
        say whether one did.

        A component whose failures all lie beyond the last observation
        explains no failure: it only holds back a share of the units that
        never fail within the data, as a limited-failure proportion does.
        The likelihood then keeps rising as it moves further out, towards
        the limit where it never fails -- the other components with a
        limited-failure proportion -- which no member of the mixture
        reaches: a two-Weibull fit came back with a second component of
        scale 33,561 (the largest observation 1,150), shape 5.2 and weight
        0.09, as a verified maximum, 2e-8 below that limit.

        A component is that, here, when the likelihood with it replaced
        by one that never fails (survival 1 at every time) is at least as
        high as the fit's, to the verification's tolerance. One that
        explains a single failure loses its density there, which is
        never within that. Truncated data are not checked: a component
        that never fails has no probability in a window.
        """
        if self._truncated or self.m < 2:
            return False
        data = self.data
        never = np.where(data.mask_r, 0.0, LOG_FLOOR)
        with np.errstate(all="ignore"):
            log_r = self._log_resp(self.w, self.params)
            nll = float(self._neg_ll_from(log_r, self.w, self.params))
            for i in range(self.m):
                limit = np.array(log_r)
                limit[i] = np.log(self.w[i]) + never
                nll_limit = float(
                    self._neg_ll_from(limit, self.w, self.params)
                )
                if not nll_limit <= nll + OPTIMUM_GTOL * max(1.0, abs(nll)):
                    continue
                params = ", ".join(
                    f"{name} = {value:.4g}"
                    for name, value in zip(
                        self.dist.parameter_names, self.params[i]
                    )
                )
                warn_no_maximum(
                    f"mixture component {i} ({params}, weight "
                    f"{self.w[i]:.3g}) explains no failure: its failures "
                    "all lie beyond the data, and the likelihood keeps "
                    "increasing as it moves further out, towards the other "
                    "components with a limited-failure proportion of "
                    f"{1 - self.w[i]:.3g}, which no mixture reaches",
                    "Its parameters are where the search stopped and "
                    "describe nothing in the data",
                    "the data hold units that do not fail within them: fit "
                    "one component fewer with lfp=True (for two components, "
                    "dist.fit(x, c, lfp=True))",
                )
                return True
        return False

    def _warn_if_point_mass(self) -> bool:
        """Warn when a component has collapsed onto a point mass (#392),
        and say whether it did.

        A mixture's likelihood grows without bound as one component
        concentrates on a single time (a spike explaining a cluster of
        tied values while the others explain the rest), so a fit that
        heads there has no finite maximum and stops wherever the search
        gives up: with 10 of 20 rows at 3.0 a Weibull component came back
        with beta 8955, in silence.

        The criterion is the univariate one (``_point_mass_region``,
        which refuses such data for a single distribution), applied to
        the rows each component still explains -- those it gives a
        positive responsibility, to double precision. When one time is
        consistent with every one of them, the component is a spike. A
        component of an ordinary fit explains rows at several distinct
        times, and is never flagged.
        """
        region_of = getattr(self.dist, "_point_mass_region", None)
        if region_of is None:
            return False
        data = self.data
        log_r = self._log_resp(self.w, self.params)
        with np.errstate(all="ignore"):
            resp = np.exp(log_r - logsumexp(log_r, axis=0))
        for i in range(self.m):
            rows = (resp[i] > 0) & (data.n > 0)
            if not rows.any():
                continue
            explained = SurpyvalData(
                x=data.x[rows], c=data.c[rows], n=data.n[rows], t=data.t[rows]
            )
            region = region_of(explained, False, False)
            if region is None:
                continue
            params = ", ".join(
                f"{name} = {value:.4g}"
                for name, value in zip(
                    self.dist.parameter_names, self.params[i]
                )
            )
            explained_rows = int(data.n[rows].sum())
            warn_no_maximum(
                f"mixture component {i} ({params}) has collapsed onto a "
                f"point mass: a single time {region} is consistent with "
                f"every one of the {explained_rows} rows it explains, and "
                "a mixture's likelihood grows without bound as a "
                "component concentrates on one time",
                "The reported parameters and weights are meaningless",
                "a component is a point mass: the data hold a cluster of "
                "tied values; model that cluster separately, or fit fewer "
                "components",
            )
            return True
        return False

    def _direct_from_starts(self) -> bool:
        """Maximise a truncated mixture's likelihood from each start in
        turn, leaving the model at the best end point; whether that is a
        verified maximum.

        L-BFGS-B, on the parameters as they are, can leave the first
        start (:meth:`_initialise_params`) for the edge of a parameter's
        range, where the likelihood is level: a Gamma mixture ended at a
        shape of 5e-7, 15 below its maximum, or elsewhere as far below it
        on another processor. So the polish, on the log scale, is also
        run straight from that start, and from the split of
        :meth:`_failure_split_start`, the EM path's second start (#2043).
        With two components that last one is left out where the first two
        agree on a verified maximum; with three they can agree on one
        that is not the highest.

        The better end is that of :meth:`_better_start`, but a verified
        one does not replace a higher one that is not: the level edge
        itself can pass for a maximum, and the fit would lose its warning
        with its likelihood. An end that is on its way to that edge
        (:meth:`_runs_off`) is not verified.

        Two components that would end unverified, or barely determined, are
        climbed from the best pairs of a grid laid over the data too
        (:meth:`_from_the_grid`).
        """
        margin = 1e-6 * float(np.sum(self.data.n))
        start = (self.w, self.params)
        self._direct_mle()
        verified = self._polish() and not self._runs_off()
        end = (verified, float(self._neg_ll), True)
        best = (end, self.w, self.params)

        def try_from(w: npt.NDArray, params: Any) -> bool:
            """Polish from there, keep the better end, and say whether
            the two were the same verified maximum."""
            nonlocal best
            self.w, self.params = w, params
            self._neg_ll = float(self.neg_ll_of(w, params))
            verified = self._polish() and not self._runs_off()
            end = (verified, float(self._neg_ll), True)
            apart = end[1] - best[0][1]
            agree = end[0] and best[0][0] and abs(apart) <= margin
            if apart <= margin and self._better_start(end, best[0]):
                best = (end, self.w, self.params)
            return bool(agree)

        agree = try_from(*start)
        if self.m > 2 or not agree:
            other = self._failure_split_start()
            if other is not None and not np.allclose(other[1], start[1]):
                try_from(*other)
        (verified, self._neg_ll, _), self.w, self.params = best
        if self.m == 2 and not (
            verified
            and self._undetermined() is None
            and self._least_curved() is None
        ):
            verified = self._from_the_grid(verified, margin)
        return verified

    #: How many pairs of the grid's components are climbed from.
    _GRID_STARTS = 2

    def _from_the_grid(self, verified: bool, margin: float) -> bool:
        """Climb from the best pairs of a grid of components laid over the
        data (``_mixture_starts``), for a truncated mixture of two whose
        own starts end "unverified" or where the data barely determine a
        component, and keep an end that is higher than the model's (by
        ``margin`` where that is verified, so that the same peak reached
        again changes nothing); whether the model is then at a verified
        maximum (``verified`` where nothing better was found).

        Both of the other starts are cuts of the lives, and on 223 lives
        in bins, 169 of them in the first, they stopped 1.51 below a
        maximum that the best pair leads to (#2043). The likelihood is so
        level where they stopped that whether it is "verified" depends on
        the processor and the unit of time; that it is level does not. An
        end is taken only where it is verified, its parameters are
        determined, and no component has collapsed onto a point or narrowed
        to a needle on a few exact lives (``_mixture_starts.narrow``), where
        the likelihood has no upper limit.

        It is not a search for the highest peak. A fit that is verified at
        an ordinary lower one stays there, as "local maximum" allows, so
        other mixtures take no longer."""
        best = (verified, self._neg_ll, self.w, self.params)
        starts = _mixture_starts.two_component_starts(self, self._GRID_STARTS)
        for self.w, self.params in starts:
            with np.errstate(all="ignore"):
                self._neg_ll = float(self.neg_ll_of(self.w, self.params))
            most = best[1] - margin if best[0] else best[1]
            if not self._polish() or not self._neg_ll < most:
                continue
            with quiet_maximum_warnings():
                if (
                    _mixture_starts.narrow(self)
                    or self._runs_off()
                    or self._undetermined() is not None
                    or self._warn_if_point_mass()
                ):
                    continue
            best = (True, self._neg_ll, self.w, self.params)
        verified, self._neg_ll, self.w, self.params = best
        self.__dict__.pop("_theta_cov", None)  # (of the fit before)
        return verified

    def _runs_off(self) -> bool:
        """Whether a component of a truncated mixture is on its way to a
        limit of its parameters, or stopped on a slope nearly level:
        almost none of it lies in the lives' windows, and the data are
        fitted no worse, to rounding, with its parameters moved far along
        one of the :meth:`_long_moves`.

        The weights are moved with them, to hold each component's share
        of the windows, as only that share is seen. Towards such a limit
        (a Gamma's as its shape falls to 0) the likelihood has no
        maximum, but it is level enough to pass the verification: the
        gradient is 0 and the curvature rounding. So the likelihood
        itself is asked, as ``_Judge.falling_to_0`` does for one
        distribution. That little of a component lies in the windows says
        nothing alone: it can be at a true maximum. Nor does a move so far
        that a row's or a window's log probability is floored, whose
        likelihood is not the mixture's.
        """

        def window(params: npt.NDArray) -> float:
            return float(np.max(self._log_window_prob(params)))

        def no_worse(i: int, params_i: npt.NDArray, held: float) -> bool:
            rows = self._component_log_likelihood(params_i)
            if min(np.min(rows), window(params_i)) <= LOG_FLOOR:
                return False
            params = np.array(self.params, dtype=float)
            params[i] = params_i
            log_w = np.log(self.w)
            log_w[i] += held - window(params_i)
            w = np.exp(log_w - logsumexp(log_w))
            return bool(float(self.neg_ll_of(w, params)) <= level)

        with np.errstate(all="ignore"):
            f = float(self.neg_ll_of(self.w, self.params))
            level = f + 1e-12 * max(abs(f), 1.0)
            for i, params_i in enumerate(self.params):
                held = window(params_i)
                if held > np.log(1e-3):
                    continue
                for move in self._long_moves(params_i):
                    if all(no_worse(i, moved, held) for moved in move):
                        return True
        return False

    def _undetermined(self) -> str | None:
        """Why the data do not determine a parameter of a component, naming
        both, where the likelihood is level along it: it is within
        ``PROVEN_WITHIN`` as high (1e-6 in log-likelihood) with the
        parameter at a tenth and at a thousandth of its value, or at 10 and
        1000 times it, all else as it is. ``None`` for an ordinary fit.

        A component narrower than the inspections, with its failures in one
        interval, is such a one: however narrow it is, that interval holds
        them all. The likelihood is level to 1e-8 or better along its
        scale, so the gradient is 0 and the curvature positive, but by
        rounding, and a Gumbel component of scale 0.085 passed for a
        maximum with 0.02 fitting the data as well (better, by 2e-10)."""
        params_hat = np.array(self.params, dtype=float)
        names = self.dist.parameter_names
        with np.errstate(all="ignore"):
            level = float(self.neg_ll_of(self.w, params_hat)) + PROVEN_WITHIN

            def as_good(i: int, moved: dict[int, float]) -> bool:
                params = params_hat.copy()
                for j, by in moved.items():
                    params[i, j] *= by
                return bool(float(self.neg_ll_of(self.w, params)) <= level)

            positive = [
                j for j, b in enumerate(self.dist.bounds) if b == (0, None)
            ]
            # One at a time, and all of them together (a Gamma narrows
            # about its mean with its shape and its rate)
            moves = [[j] for j in positive]
            moves += [positive] if len(positive) > 1 else []
            for i in range(self.m):
                for move in moves:
                    for by in (0.1, 10.0):
                        if not all(
                            as_good(i, dict.fromkeys(move, by**power))
                            for power in (1, 3)
                        ):
                            continue
                        which = " and ".join(
                            f"{names[j]} ({params_hat[i, j]:.4g})"
                            for j in move
                        )
                        far = "smaller" if by < 1 else "larger"
                        return (
                            f"the data do not determine {which} of mixture "
                            f"component {i} (weight {self.w[i]:.3g}): they "
                            f"are fitted as well with it 1000 times {far}, "
                            "so its value and its standard error mean "
                            "nothing, as for a component narrower than the "
                            "inspection interval that its failures fall in"
                        )
        return None

    def _curvatures(self) -> tuple[npt.NDArray, npt.NDArray] | None:
        """The eigenvalues (least first) and eigenvectors of the observed
        information at the fit, in the coordinates of :meth:`_pack` with a
        location in units of its component's scale: the others are logs,
        so none depends on the unit of time. ``None`` where the fit has no
        covariance."""
        try:
            cov = self._theta_covariance()
        except ValueError:
            return None  # (asking for the covariance says why)
        unit = self._location_units(self.params)
        with np.errstate(all="ignore"):
            info = safe_inv(cov / unit[:, None] / unit[None, :])
        if not np.all(np.isfinite(info)):
            return None
        values, vectors = np.linalg.eigh((info + info.T) / 2)
        return values, vectors

    def _least_curved(self) -> npt.NDArray | None:
        """The direction along which the likelihood is nearly level, its
        curvature below ``_BARELY`` of the greatest; ``None`` where there is
        none, or no covariance to tell by."""
        found = self._curvatures()
        if found is None:
            return None
        values, directions = found
        if values[-1] <= 0 or values[0] >= _BARELY * values[-1]:
            return None
        return directions[:, 0]

    def _warn_if_barely_determined(self) -> None:
        """Warn where the likelihood has a highest point but is nearly
        level along some direction through it: its curvature there is
        below ``_BARELY`` of the greatest, in the coordinates of
        :meth:`_curvatures`, which do not depend on the unit of time. It
        names the parameters that move and their component.

        :meth:`_undetermined` asks of a scale on its own, all else held. A
        Gumbel component of scale 0.08 among inspections 2 apart can have
        its best place and be 0.04 lower in log-likelihood at a scale of
        0.01, once its location moves too: the standard error of the 0.08
        is 42, and nothing said so."""
        level = self._least_curved()
        if level is None:
            return
        # The coordinates: the m - 1 log-ratios of the weights, then each
        # component's parameters
        along = np.abs(level)[self.m - 1 :]
        moves = along.reshape(self.m, -1)
        i = int(np.argmax(np.max(moves, axis=1)))
        params = np.asarray(self.params, dtype=float)
        which = " and ".join(
            f"{name} ({params[i, j]:.4g})"
            for j, name in enumerate(self.dist.parameter_names)
            if moves[i, j] > 0.1 * np.max(moves[i])
        )
        warnings.warn(
            f"The data barely determine {which} of mixture component {i} "
            f"(weight {np.asarray(self.w)[i]:.3g}): the likelihood is "
            "nearly level along them, so quite other values fit almost as "
            "well and their standard errors mean little, as for a component "
            "narrower than the inspection interval that its failures fall "
            "in. Read the mixture's functions (sf, qf) rather than those "
            "parameters, or fit fewer components.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def _long_moves(self, params_i: npt.NDArray) -> list:
        """The ways a component can run off, each as the parameters to
        try, all of which must fit no worse: a positive parameter at a
        tenth and at a thousandth, or at 10 and 1000 times its value; and
        a location at half or twice its value with the scale by the root
        of that. The last holds ``mu / sigma**2``, all that a truncated
        LogNormal's or Normal's far tail depends on."""
        moves = []
        bounds = [tuple(b) for b in self.dist.bounds]
        for j, b in enumerate(bounds):
            for by in (0.1, 10.0):
                if b == (0, None):
                    move = [np.array(params_i, dtype=float) for _ in "12"]
                    move[0][j] *= by
                    move[1][j] *= by**3
                    moves.append(move)
        if bounds == [(None, None), (0, None)]:
            for by in (0.5, 2.0):
                moves.append([params_i * np.array([by, by**0.5])])
        return moves

    def _direct_mle(self) -> Any:
        """Directly maximise the observed (truncation-corrected) negative
        log-likelihood over the mixing weights (via softmax logits) and the
        component parameters."""
        k = self.dist.k

        def unpack(theta: npt.NDArray) -> Any:
            logits = np.append(theta[: self.m - 1], 0.0)
            logits = logits - logits.max()
            w = np.exp(logits)
            w = w / w.sum()
            params = theta[self.m - 1 :].reshape(self.m, k)
            return w, params

        def obj(theta: npt.NDArray) -> Any:
            w, params = unpack(theta)
            return self.neg_ll_of(w, params)

        bounds: list[tuple[float | None, float | None]] = [(None, None)] * (
            self.m - 1
        )
        for _ in range(self.m):
            for lo, hi in self.dist.bounds:
                lo_s = None if lo is None else (1e-10 if lo == 0 else lo)
                bounds.append((lo_s, hi))

        x0 = np.concatenate([np.zeros(self.m - 1), self.params.ravel()])
        with np.errstate(all="ignore"):
            res = minimize(obj, x0, bounds=bounds)
        self.w, self.params = unpack(res.x)
        self._neg_ll = float(res.fun)

    def mean(self, tau: float | None = None) -> Any:
        r"""
        The mean of the fitted mixture, :math:`\sum_{j} w_{j} E[X_{j}]`.

        Parameters
        ----------
        tau : float, optional
            A horizon: the mean of :math:`\min(T, \tau)`, the estimate of
            :meth:`rmst` alone. Left out, the whole mean.

        Returns
        -------
        float
            The weighted sum of the component means.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> round(float(wmm.mean()), 4)
        9.8294
        """
        if tau is not None:
            t = self._rmst_horizons(tau, "mean")
            return float(self._rmst_values(t)[0])
        mean = 0
        for i in range(self.m):
            mean += self.w[i] * self.dist.mean(*self.params[i])
        return mean

    def moment(self, n: int) -> float:
        r"""
        The ``n``-th moment of the fitted mixture about zero,
        :math:`\sum_{j} w_{j} E[X_{j}^{n}]`.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> round(float(wmm.moment(2)), 1)
        132.7
        """
        return float(
            sum(
                w * float(self.dist.moment(n, *row))
                for w, row in zip(self.w, self.params)
                if w > 0
            )
        )

    def var(self) -> float:
        r"""
        The variance of the fitted mixture,
        :math:`\sum_{j} w_{j} \{\mathrm{Var}(X_{j}) + (E[X_{j}] -
        \mu)^2\}` with :math:`\mu` its :meth:`mean`: that within the
        components and that between them.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> round(wmm.var(), 1)
        36.1
        """
        mean = float(self.mean())
        if not np.isfinite(mean):
            return mean
        return float(
            sum(
                w
                * (
                    float(self.dist._var(*row))
                    + (float(self.dist.mean(*row)) - mean) ** 2
                )
                for w, row in zip(self.w, self.params)
                if w > 0
            )
        )

    @keeps_query_shape
    def mrl(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""
        The mean residual life of the fitted mixture at the ages ``x``, the
        expected remaining life of a unit that has reached one,

        .. math::
            E[T - x \mid T > x] = \frac{\sum_{j} w_{j} S_{j}(x)\,
            \mathrm{MRL}_{j}(x)}{\sum_{j} w_{j} S_{j}(x)} :

        the components' averaged over the units still running. At age 0 of
        a lifetime it is the :meth:`mean`. It is ``nan`` at an age that no
        unit reaches.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.mrl([0, 10]).round(2)
        array([9.83, 6.02])

        See Also
        --------
        mrl_cb : confidence bounds on it.
        """
        t = onp.atleast_1d(onp.asarray(x, dtype=float)).ravel()
        with onp.errstate(all="ignore"):
            log_w = onp.log(onp.asarray(self.w, dtype=float))[:, None]
            alive = log_w + _stack(
                [self.dist.log_sf(t, *row) for row in self.params], t.size
            )
            each = _stack(
                [self.dist.mrl(t, *row) for row in self.params], t.size
            )
            total = logsumexp(alive, axis=0)
            here = alive > -onp.inf
            # (a component that none of the running units belongs to has no
            # say; one with an infinite mean decides, however few they are)
            out = onp.sum(
                onp.where(here, onp.exp(alive - total) * each, 0.0), axis=0
            )
            out[onp.any(here & onp.isposinf(each), axis=0)] = onp.inf
        out[onp.isnan(t) | (total == -onp.inf)] = onp.nan
        return out

    def _rmst_values(self, taus: npt.NDArray) -> npt.NDArray:
        """The restricted means at ``taus``: the components', weighted."""
        from .distributions.custom_distribution import CustomDistribution
        from .parametric import _RMST_CLOSED_FORM, _sf_area

        dist = self.dist
        closed = None
        if not isinstance(dist, CustomDistribution):
            closed = _RMST_CLOSED_FORM.get(canonical_name(dist))
        return onp.array(
            [
                (
                    onp.nan
                    if onp.isnan(tau)
                    else sum(
                        float(w) * _sf_area(dist, 0.0, tau, row, closed)
                        for w, row in zip(self.w, self.params)
                    )
                )
                for tau in taus
            ],
            dtype=float,
        )

    def _bounds_of(self, *asked: Any) -> npt.NDArray:
        """:func:`._mixture_bounds._bounds_of` of this mixture."""
        return _mixture_bounds._bounds_of(self, *asked)

    def _times(self) -> Any:
        data = self.data
        if data is None:
            return None
        return np.concatenate(rows_as_read(data.x, data.c, data.t)[:2])

    def _asked_bound(
        self, name: str, method: Any, alpha_ci: float, bound: str
    ) -> str:
        method = self._bound_method(name, method, bound)
        warn_past_tested(alpha_ci, method, depth=1)
        return method

    def random(
        self,
        size: int,
        *,
        random_state: Any = None,
    ) -> Any:
        """
        Draw random samples from the fitted mixture.

        The number drawn from each component is multinomial with the
        mixing weights ``w``, and the draws are shuffled together.

        Parameters
        ----------
        size : int
            The number of samples to draw.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a draw of its own, which neither depends
            on nor advances numpy's global stream (an int is
            ``np.random.default_rng(seed)``). ``None`` (the default)
            draws from numpy's global stream, so ``np.random.seed``
            reproduces it.

        Returns
        -------
        numpy array
            ``size`` values from the mixture, in random order.
        """
        # numpy's global stream (None), or one generator for every step.
        rng = None if random_state is None else as_generator(random_state)
        draw: Any = np.random if rng is None else rng
        sizes = draw.multinomial(size, self.w)
        rvs = np.zeros(size)
        s_last = 0
        for i, s in enumerate(sizes):
            rvs[s_last : s + s_last] = self.dist.random(
                s, *self.params[i, :], random_state=rng
            )
            s_last += s
        # Shuffles the data (inplace) so that the data is random
        draw.shuffle(rvs)
        return rvs

    @keeps_query_shape
    def df(self, x: Any) -> Any:
        """
        The probability density function of the fitted model.

        Parameters
        ----------

        x : array like
            The values at which the probability density function will be
            evaluated.

        Returns
        -------

        array like
            The probability density function evaluated at x.
        """
        x = np.asarray(x, dtype=float)
        df = np.zeros_like(x)
        for i in range(self.m):
            df += self.w[i] * self.dist.df(x, *self.params[i])
        return df

    @keeps_query_shape
    def ff(self, x: Any) -> Any:
        """
        The cumulative density function of the fitted model.

        Parameters
        ----------

        x : array like
            The values at which the cumulative density function will be
            evaluated.

        Returns
        -------

        array like
            The cumulative density function evaluated at x.
        """
        F = np.zeros_like(x)
        for i in range(self.m):
            F = F + self.w[i] * self.dist.ff(x, *self.params[i])
        return F

    @keeps_query_shape
    def sf(self, x: Any) -> Any:
        """
        The survival function of the fitted model.

        Parameters
        ----------

        x : array like
            The values at which the survival function will be evaluated.

        Returns
        -------

        array like
            The survival function evaluated at x.

        Notes
        -----
        The components' survival functions are summed, weighted, as
        ``ff`` and ``df`` sum theirs, rather than taken as ``1 - ff``:
        each keeps its precision far in the upper tail, so their sum does
        too, where ``1 - ff`` would round to 0 once the survival is below
        about 1e-16.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.sf([5, 15]).round(4)
        array([0.7043, 0.3264])
        """
        x = np.asarray(x, dtype=float)
        S = np.zeros_like(x)
        for i in range(self.m):
            S = S + self.w[i] * self.dist.sf(x, *self.params[i])
        return S

    def _component_hazards(
        self, x: npt.NDArray, rate: bool
    ) -> tuple[npt.NDArray, npt.NDArray | None] | None:
        """The mixture's cumulative hazard at the 1-d ``x``, and its hazard
        rate too if ``rate``, from one call of each component's ``Hf``
        (and ``hf``); ``None`` where these do not apply (a discrete
        distribution, or one without ``Hf`` / ``hf``), for the caller to
        use the survival functions instead.

        ``H`` is ``-log1p(-sum_i w_i F_i)`` while the mixture has failed
        less than half (each ``F_i = -expm1(-H_i)`` is accurate where it
        is small), and ``-log sum_i exp(log w_i - H_i)`` (summed in logs)
        beyond, which stays finite where every survival underflows. The
        hazard rate is ``sum_i pi_i h_i`` with ``pi_i = w_i S_i / S =
        exp(log w_i - H_i + H)``, the share of the survivors that come
        from component ``i``. Plain NumPy: nothing here is differentiated.
        """
        dist = self.dist
        if (
            getattr(dist, "discrete", False)
            or not callable(getattr(dist, "Hf", None))
            or (rate and not callable(getattr(dist, "hf", None)))
        ):
            return None
        n = x.size
        with onp.errstate(all="ignore"):
            H_i = _stack([dist.Hf(x, *row) for row in self.params], n)
            w = onp.asarray(self.w, dtype=float)[:, None]
            F = onp.sum(w * -onp.expm1(-H_i), axis=0)
            H = -onp.log1p(-F)
            far = ~(F < 0.5) & ~onp.isnan(F)
            if far.any():
                terms = onp.log(w) - H_i[:, far]
                top = onp.max(terms, axis=0)
                lse = top + onp.log(onp.sum(onp.exp(terms - top), axis=0))
                H[far] = -onp.where(onp.isfinite(top), lse, top)
            if not rate:
                return H, None
            h_i = _stack([dist.hf(x, *row) for row in self.params], n)
            share = w * onp.exp(H - H_i)
            deep = H > _DEEP_HAZARD
            if deep.any():
                # (H is good to a part in 1e16 of itself: the shares are
                # out by that much of H, unless they are made to add to 1)
                share[:, deep] /= onp.sum(share[:, deep], axis=0)
            h = onp.sum(onp.where(share > 0, share * h_i, 0.0), axis=0)
            h = onp.where(onp.isnan(H), onp.nan, h)
        return H, h

    @keeps_query_shape
    def Hf(self, x: Any) -> Any:
        """
        The cumulative hazard function of the fitted mixture, ``-log
        sf(x)``.

        It keeps its precision at both ends: where the mixture has failed
        less than half it is ``-log1p(-ff(x))``, with each component's
        failure probability taken from its own cumulative hazard
        (accurate where it is small); beyond, it is ``-log`` of the
        weighted sum of the components' survivals, summed in logs, so it
        stays finite far in the tail where the survival underflows. Each
        component's ``Hf`` is called once.

        Parameters
        ----------

        x : array like
            The values at which the cumulative hazard will be evaluated.

        Returns
        -------

        array like
            The cumulative hazard evaluated at x.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.Hf([5, 15]).round(4)
        array([0.3505, 1.1196])
        """
        x = np.asarray(x, dtype=float)
        fast = self._component_hazards(x, rate=False)
        if fast is not None:
            return fast[0]
        F = np.asarray(self.ff(x), dtype=float)
        S = np.asarray(self.sf(x), dtype=float)
        with np.errstate(all="ignore"):
            H = np.where(F < 0.5, -np.log1p(-F), -np.log(S))
            gone = (S == 0) & np.isfinite(x)
            if np.any(gone):
                xs = x[gone]
                log_w = np.log(self.w)[:, None]
                log_s = np.array(
                    [self.dist.log_sf(xs, *row) for row in self.params]
                )
                H[gone] = -logsumexp(log_w + log_s, axis=0)
        return H

    def cs(self, x: Any, given: Any) -> Any:
        """
        The conditional survival function of the fitted model.

        .. versionchanged:: 0.22
           The time already survived is ``given`` (it was ``X``), the
           name the regression models' ``sf_tvc(..., given=)`` uses.

        .. versionchanged:: 0.23
           ``X`` is removed.

        Parameters
        ----------

        x : array like
            The values at which the conditional survival function will be
            evaluated.

        given : array like
            The values at which the item is known to have survived to.

        Returns
        -------

        array like
            The conditional survival function evaluated at x given given:
            ``exp(-(Hf(x + given) - Hf(given)))``, from the cumulative
            hazard, so it stays exact where ``sf(given)`` underflows;
            ``nan`` only where ``Hf(given)`` is itself infinite.
        """
        # As arrays: ``x + given`` on a list concatenated (or raised) rather
        # than adding.
        x = np.asarray(x, dtype=float)
        given = np.asarray(given, dtype=float)
        H_given = np.asarray(self.Hf(given), dtype=float)
        H_end = np.asarray(self.Hf(x + given), dtype=float)
        with np.errstate(invalid="ignore"):
            out = np.exp(H_given - H_end)
        return np.where(np.isinf(H_given), np.nan, out)[()]

    @keeps_query_shape
    def hf(self, x: Any) -> Any:
        """
        The hazard function of the fitted mixture, ``df(x) / sf(x)``.

        It is computed as the components' hazards averaged over the
        survivors: ``sum_i pi_i h_i(x)``, where ``pi_i = w_i S_i(x) /
        S(x)`` is the share of the items still running at ``x`` that
        belong to component ``i``, found in logs from the components'
        cumulative hazards. So it stays finite and precise far in the
        upper tail, where the survival underflows, and calls each
        component's ``Hf`` and ``hf`` once.

        Parameters
        ----------

        x : array like
            The values at which the hazard function will be evaluated.

        Returns
        -------

        array like
            The hazard function evaluated at x.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.hf([5, 15]).round(4)
        array([0.1091, 0.1435])
        """
        x = np.asarray(x, dtype=float)
        both = self._hazard_and_rate(x)
        if both is None:
            return self._hf_from_densities(x)
        return both[1]

    def _hazard_and_rate(
        self, x: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray] | None:
        """``(Hf(x), hf(x))`` at the 1-d ``x`` from one pass over the
        components (see ``_component_hazards``), or ``None`` where that
        does not apply. The renewal models' simulations call it to take
        Newton steps on ``H``."""
        fast = self._component_hazards(x, rate=True)
        if fast is None:
            return None
        H, rate = fast
        assert rate is not None
        # Past every component's support (no survivors) the shares are
        # undefined: there it is the ratio of the sums, as before.
        empty = H == np.inf
        if np.any(empty):
            rate = onp.array(rate)
            rate[empty] = self._hf_from_densities(x[empty])
        return H, rate

    def _hf_from_densities(self, x: npt.NDArray) -> npt.NDArray:
        """``df(x) / sf(x)`` from the summed densities and survivals (in
        logs where the survival underflows), for a mixture whose
        components' hazards cannot be used directly."""
        sf = self.sf(x)
        with np.errstate(all="ignore"):
            hf = self.df(x) / sf
            gone = (sf == 0) & np.isfinite(x)
            if np.any(gone):
                xs = x[gone]
                log_w = np.log(self.w)[:, None]
                log_f = np.array(
                    [self.dist.log_df(xs, *row) for row in self.params]
                )
                log_s = np.array(
                    [self.dist.log_sf(xs, *row) for row in self.params]
                )
                hf[gone] = np.exp(
                    logsumexp(log_w + log_f, axis=0)
                    - logsumexp(log_w + log_s, axis=0)
                )
        return hf

    @keeps_query_shape
    def qf(self, p: Any) -> Any:
        """
        The quantile function of the fitted mixture: the time by which a
        fraction ``p`` has failed (the B10 life is ``qf(0.1)``).

        A mixture's failure function has no closed-form inverse, so the
        quantile is found numerically: it lies between the smallest and
        the largest of the components' quantiles at ``p``, and is the root
        of ``ff(t) = p`` between them (for a discrete distribution, the
        smallest ``t`` with ``ff(t) >= p``). ``qf(0)`` and ``qf(1)`` are
        the ends of the support. A probability outside [0, 1] gives NaN,
        with one warning, as the other models' ``qf`` (it is most often a
        percentage given for a probability: ``qf(10)`` for the B10 life);
        NaN gives NaN.

        Parameters
        ----------

        p : array like
            The probabilities, in [0, 1], at which to find the quantiles.

        Returns
        -------

        array like
            The quantiles, shaped as ``p``.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.qf([0.1, 0.5]).round(4)
        array([2.4519, 8.3201])
        """
        u = np.asarray(p, dtype=float)
        outside = warn_outside_unit_interval(u)
        q = np.full(u.shape, np.nan)
        with np.errstate(all="ignore"):
            comp = np.array(
                [
                    np.asarray(self.dist.qf(np.clip(u, 0, 1), *row), float)
                    for row in self.params
                ]
            ).reshape((self.m,) + u.shape)
        lo, hi = comp.min(axis=0), comp.max(axis=0)
        ok = ~outside & ~np.isnan(u)
        q = np.where(ok & (u == 0), lo, q)
        q = np.where(ok & (u == 1), hi, q)
        inner = np.flatnonzero(ok & (u > 0) & (u < 1))
        if getattr(self.dist, "discrete", False):
            for i in inner:
                q[i] = self._discrete_quantile(
                    float(u[i]), float(lo[i]), float(hi[i])
                )
        elif inner.size:
            q[inner] = self._invert_ff(u[inner], lo[inner], hi[inner])
        return q

    def _invert_ff(self, u: Any, a: Any, b: Any) -> Any:
        """The continuous mixture's quantiles at ``u`` (1-d, in (0, 1)),
        each in its bracket ``[a, b]`` of the components' quantiles.

        All of them at once: Newton steps with the density, a step that
        leaves the bracket replaced by bisection (geometric where the
        bracket is positive, so a wide one closes in relative terms), and
        the bracket tightened by the sign of each residual (#821). Above
        ``u = 1/2`` the residual is ``s - sf(t)`` with ``s = 1 - u``, which
        is exact there (Sterbenz) and keeps every digit of a small
        survival, where ``ff(t) - u`` would keep only those of 1 - 1e-16
        (the precision ``sf`` itself gained in #671); below it, ``ff(t) -
        u``, precise for a small ``u``."""
        u = np.asarray(u, float)
        a, b = np.array(a, float), np.array(b, float)
        upper = u > 0.5
        s = np.where(upper, 1.0 - u, u)
        eps = np.finfo(float).eps

        def middle(a: Any, b: Any) -> Any:
            with np.errstate(all="ignore"):
                return np.where(a > 0, np.sqrt(a * b), 0.5 * (a + b))

        t = middle(a, b)
        active = a < b
        with np.errstate(all="ignore"):
            for _ in range(200):
                idx = np.flatnonzero(active)
                if idx.size == 0:
                    break
                ti, up = t[idx], upper[idx]
                resid = np.empty(idx.size)
                if up.any():
                    resid[up] = s[idx][up] - np.asarray(self.sf(ti[up]), float)
                if (~up).any():
                    resid[~up] = (
                        np.asarray(self.ff(ti[~up]), float) - s[idx][~up]
                    )
                ai = np.where(resid < 0, ti, a[idx])
                bi = np.where(resid > 0, ti, b[idx])
                a[idx], b[idx] = ai, bi
                step = resid / np.asarray(self.df(ti), float)
                tn = ti - step
                bad = ~np.isfinite(tn) | (tn <= ai) | (tn >= bi)
                tn = np.where(bad, middle(ai, bi), tn)
                tol = 2 * eps * np.maximum(np.abs(ti), np.finfo(float).tiny)
                done = (
                    (resid == 0)
                    | (np.abs(tn - ti) <= tol)
                    | (bi - ai <= 2 * eps * np.abs(bi))
                )
                t[idx] = np.where(resid == 0, ti, tn)
                active[idx[done]] = False
        return t

    def _discrete_quantile(self, target: float, a: float, b: float) -> float:
        """The smallest integer ``k`` in ``[a, b]`` with ``ff(k) >=
        target``, by bisection (``ff(b) >= target`` there)."""
        a, b = float(np.floor(a)), float(np.ceil(b))
        while b - a > 1:
            mid = float(np.floor((a + b) / 2))
            if float(self.ff(mid)) >= target:
                b = mid
            else:
                a = mid
        return a if float(self.ff(a)) >= target else b

    # -- inference (#651) --------------------------------------------------

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows (and columns) of :meth:`covariance`, in
        its order, which :meth:`param_cb` takes: each component's
        parameters suffixed by the component's index (``alpha_0``,
        ``beta_0``, ``alpha_1``, ...: the rows of ``params`` in turn),
        then the weights ``w_0``, ..., ``w_{m-1}``.

        Examples
        --------
        >>> import surpyval as surv
        >>> surv.MixtureModel(surv.Weibull, 2).covariance_names
        ['alpha_0', 'beta_0', 'alpha_1', 'beta_1', 'w_0', 'w_1']
        """
        names = [
            f"{name}_{i}"
            for i in range(self.m)
            for name in self.dist.parameter_names
        ]
        return names + [f"w_{i}" for i in range(self.m)]

    def _declared_bounds(self) -> list:
        """The range of each entry of :meth:`_estimates`: each component's
        distribution's, then ``(0, 1)`` for each weight."""
        return list(self.dist.bounds) * self.m + [(0, 1)] * self.m

    def _estimates(self) -> npt.NDArray:
        """The fitted values in the order of :attr:`covariance_names`: the
        components' parameters row by row, then the weights, so
        ``with_params(model._estimates())`` is the mixture."""
        if self.params is None or self.w is None:
            raise ValueError("_estimates() needs a fitted mixture")
        return np.concatenate(
            [np.ravel(self.params), np.ravel(self.w)]
        ).astype(float)

    def _theta_covariance(self) -> npt.NDArray:
        """The inverse of the observed information in the unconstrained
        coordinates of :meth:`_pack` (the weights' log-ratios to the last
        one, then each component's parameters on the scale the polish
        searches), at the fitted maximum; computed once and kept."""
        cached = self.__dict__.get("_theta_cov")
        if cached is not None:
            return cached
        if self.params is None:
            raise ValueError("covariance() needs a fitted mixture")
        if self.data is None:
            raise no_covariance_error(
                "the dict this mixture was restored from has none, and the "
                "mixture does not carry the data to compute it from"
            )
        if self.maximum == "no finite maximum":
            raise no_covariance_error(
                "the fit has no finite maximum, so there is no observed "
                "information to invert"
            )
        theta = self._pack(self.w, self.params)
        if not np.all(np.isfinite(theta)):
            raise no_covariance_error(
                "a weight is 0 or a parameter is on its bound, where the "
                "likelihood is not regular"
            )

        def fun(th: Any) -> Any:
            w, params = self._unpack(th)
            return self.neg_ll_of(w, params)

        with np.errstate(all="ignore"), ignoring_warnings():
            info = np.asarray(hessian(fun)(theta), dtype=float)
            if not np.all(np.isfinite(info)):
                # autograd's second derivative can be NaN where the first
                # is finite: central differences of the gradient instead.
                jac = grad(fun)
                steps = 1e-5 * np.maximum(np.abs(theta), 1.0)
                cols = []
                for j, step in enumerate(steps):
                    e = np.zeros_like(theta)
                    e[j] = step
                    up = np.asarray(jac(theta + e), dtype=float)
                    down = np.asarray(jac(theta - e), dtype=float)
                    cols.append((up - down) / (2 * step))
                info = np.array(cols).T
        info = (info + info.T) / 2
        if not np.all(np.isfinite(info)):
            raise no_covariance_error(
                "the observed information is not finite at the fit"
            )
        cov = safe_inv(info)
        self._theta_cov = cov
        return cov

    def _natural(self, theta: Any) -> Any:
        """The parameters and weights, in the order of
        :attr:`covariance_names`, at the coordinates ``theta``."""
        w, params = self._unpack(theta)
        return np.concatenate([np.ravel(params), w])

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of the fitted parameters and weights, in the order
        of :attr:`covariance_names`: each component's parameters in turn
        (the rows of ``params``), then the ``m`` weights.

        It is the inverse of the observed information of the mixture's
        log-likelihood at the fitted maximum, taken in the coordinates
        the fit's final direct maximisation searches -- the weights as
        the ``m - 1`` log-ratios ``log(w_j / w_{m-1})`` (a softmax), each
        parameter with a bound as the log of its distance from it (the
        logit between two bounds) -- and carried to the parameters and
        weights by the delta method. As the weights sum to one, their
        block is singular: each of its rows sums to 0.

        Raises a ``ValueError`` where there is none: a mixture restored
        from a dict that does not store it (it carries no data), a fit
        with no finite maximum (a component collapsed onto a point mass),
        or one with a weight of 0 or a parameter on its bound.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.covariance().shape
        (6, 6)
        >>> bool(np.allclose(wmm.covariance()[4:, 4:].sum(axis=1), 0))
        True
        """
        cov_theta = self._theta_covariance()
        theta = self._pack(self.w, self.params)
        jac = np.atleast_2d(jacobian(self._natural)(theta))
        return jac @ cov_theta @ jac.T

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        The standard errors of the fitted parameters and weights, the
        square roots of the diagonal of :meth:`covariance`, in the order
        of :attr:`covariance_names`; ``nan`` where a variance is not
        positive. Raises the ``ValueError`` of :meth:`covariance` where
        the model has none.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.standard_errors().round(3)
        array([1.619, 0.589, 0.733, 5.275, 0.143, 0.143])
        """
        return standard_errors_of(self.covariance())

    def _bound_method(self, name: str, method: str | None, bound: str) -> str:
        """The bound a mixture's ``name`` is asked for: Wald (the
        default), likelihood-ratio, or the bootstrap's percentile or BCa
        interval (``_mixture_bounds``)."""
        check_option("bound", bound, BOUNDS)
        return check_bound_method(
            self, name, method, ("wald", "lr", "bootstrap", "bca")
        )

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        The confidence bound on one component's parameter or weight.

        ``method="wald"`` (the default) is as ``Parametric.param_cb``'s
        Wald bound: from the standard error of :meth:`standard_errors`,
        on a scale chosen from the parameter's support so the interval
        stays in it -- the log of a positive parameter, the logit of a
        weight -- or its own scale for an unbounded one. Where the
        variance is not positive the bound is ``nan``, with a warning
        saying why.

        ``method="lr"`` is the profile-likelihood bound: a component's
        parameter by its profile, a weight by the extreme of its logit
        over the likelihood-ratio region. As the likelihood does not
        change when the components are relabelled, where the data do not
        tell two components apart at that level the profile runs on into
        the other component's estimate, and the interval says so.

        ``method="bootstrap"`` and ``method="bca"`` are the percentile
        and BCa intervals of the case bootstrap: the units resampled
        ``n_boot`` times (seeded by ``random_state``) and the mixture
        refitted to each, each refit's components put in the order of
        the fit's (the permutation closest to them) before they are read
        (McLachlan & Peel 2000, section 2.16).

        Parameters
        ----------
        name : str
            The parameter, as :attr:`covariance_names` names it: a
            component's parameter suffixed by its index (``"alpha_0"``,
            ``"beta_1"``), or a weight (``"w_0"``).
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : str, optional
            ``"two-sided"`` (the default), ``"upper"`` or ``"lower"``.
        method : str, optional
            ``"wald"`` (``None``, the default, is it), ``"lr"``,
            ``"bootstrap"`` or ``"bca"``.
        n_boot : int, optional
            The number of bootstrap refits (``"bootstrap"`` and
            ``"bca"``). Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------
        numpy array
            ``[lower, upper]`` for a two-sided bound, else the one bound.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.param_cb("alpha_1").round(3)
        array([15.998, 18.875])
        >>> wmm.param_cb("w_0", bound="lower").round(3)
        array([0.375])
        """
        check_alpha_ci(alpha_ci)
        method = self._bound_method("param_cb", method, bound)
        names = self.covariance_names
        if name not in names:
            raise option_error("name", name, names)
        warn_past_tested(alpha_ci, method)
        if method == "lr":
            return _mixture_bounds.lr_param_cb(self, name, alpha_ci, bound)
        if method != "wald":
            return _mixture_bounds.boot_param_cb(
                self, name, method, alpha_ci, bound, n_boot, random_state
            )
        idx = names.index(name)
        n_params = self.m * self.dist.k
        lower: float | None
        upper: float | None
        if idx < n_params:
            p_hat = float(np.ravel(self.params)[idx])
            lower, upper = self.dist.bounds[idx % self.dist.k]
        else:
            p_hat = float(self.w[idx - n_params])
            lower, upper = 0.0, 1.0
        var = float(self.covariance()[idx, idx])
        return wald_bound_on_support(
            p_hat, var, lower, upper, alpha_ci, bound, name
        )

    def _mixture_fn(self, fn: str, x: Any, theta: Any) -> Any:
        """The mixture's ``fn`` (``"sf"``, ``"ff"`` or ``"df"``) at ``x``
        for the coordinates ``theta`` (autograd-differentiable)."""
        w, params = self._unpack(theta)
        out = 0.0
        for i in range(self.m):
            out = out + w[i] * getattr(self.dist, fn)(x, *params[i])
        return out

    def _delta_var(self, func: Callable[..., Any]) -> Any:
        """The delta-method variance of ``func(theta)`` at the fit, in the
        coordinates of :meth:`_theta_covariance`."""
        cov = self._theta_covariance()
        theta = self._pack(self.w, self.params)
        with np.errstate(all="ignore"):
            jac = np.atleast_2d(jacobian(func)(theta))
        var = np.einsum("ij,jk,ik->i", jac, cov, jac)
        # Rounding can leave a zero variance a hair below zero.
        scale = np.einsum("ij,jk,ik->i", abs(jac), abs(cov), abs(jac))
        return np.where((var < 0) & (var >= -1e-10 * scale), 0.0, var)

    def _delta_var_each(
        self, func_at: Callable[[Any], Callable[..., Any]], n: int
    ) -> Any:
        """``_delta_var`` of a function of ``n`` points, each point's
        variance its own: ``func_at(idx)`` is the function at the points
        ``idx``. A gradient that is not finite at one point (far in a
        tail) is ``0 * nan`` in every other point's reverse pass, so it
        made every variance ``nan`` (#710, as #652 for one distribution);
        those points are differentiated again one at a time, and only a
        point that overflows keeps its ``nan``."""
        var = np.array(self._delta_var(func_at(slice(None))), dtype=float)
        bad = ~np.isfinite(var)
        if n > 1 and bad.any():
            for i in np.flatnonzero(bad):
                var[i] = self._delta_var(func_at(slice(i, i + 1)))[0]
        return var

    def _sd(self, var: Any, x: Any, on: str) -> Any:
        """``sqrt(var)``, ``nan`` with one warning where there is none:
        where the variance is negative the covariance is not positive
        definite; where it is not finite while the covariance is, the
        function's derivatives overflowed at that ``x`` (far in a tail),
        and the message names that ``x`` rather than blaming the
        covariance (#710)."""
        var = np.asarray(var, dtype=float)
        bad = ~(var >= 0)
        where = np.broadcast_to(np.atleast_1d(x), var.shape)
        # A missing x is NaN in silence.
        warn = bad & ~np.isnan(where)
        if np.any(warn):
            overflow = warn & ~np.isfinite(var)
            if not np.all(np.isfinite(self._theta_covariance())):
                overflow = np.zeros_like(warn)
            singular = warn & ~overflow
            if np.any(singular):
                warn_wald_undefined(
                    f"{on} at x = {where[singular].tolist()}",
                    "its delta-method variance is negative or not finite, "
                    "so the parameter covariance is not positive definite",
                )
            if np.any(overflow):
                warn_wald_undefined(
                    f"{on} at x = {where[overflow].tolist()}",
                    f"the derivatives of {on} with respect to the "
                    "parameters overflow there (that x is too far in the "
                    "mixture's tail for double precision), so it has no "
                    "delta-method variance; the bounds at the other x are "
                    "computed on their own",
                )
        return np.sqrt(np.where(bad, np.nan, var))

    def _log_mixture(self, fn: str, x: Any, theta: Any) -> Any:
        """The log of the mixture's ``fn`` (``"sf"`` or ``"df"``) at
        ``x`` for the coordinates ``theta``: the log-sum-exp of the
        components' weighted logs (autograd-differentiable), finite far
        in the upper tail, where the sum itself underflows to 0."""
        w, params = self._unpack(theta)
        log_fn = getattr(self.dist, "log_" + fn)
        terms = [np.log(w[i]) + log_fn(x, *params[i]) for i in range(self.m)]
        return ag_logsumexp(np.stack(terms), axis=0)

    def _tail_fn(self, fn: str, x: Any, theta: Any, head: bool) -> Any:
        """The mixture's ``Hf`` or ``hf`` at ``x`` for the coordinates
        ``theta`` (autograd-differentiable), computed as is accurate there:
        where less than half has failed (``head``) ``Hf`` is
        ``-log1p(-ff)`` and ``hf`` is ``df / sf``; above, both are from the
        log-sum-exp of the components' weighted log survivals (and log
        densities), finite where the survival underflows and ``df / sf``
        is 0 / 0 (#710)."""
        if head:
            if fn == "Hf":
                return -np.log1p(-self._mixture_fn("ff", x, theta))
            return self._mixture_fn("df", x, theta) / self._mixture_fn(
                "sf", x, theta
            )
        log_sf = self._log_mixture("sf", x, theta)
        if fn == "Hf":
            return -log_sf
        return np.exp(self._log_mixture("df", x, theta) - log_sf)

    def _tail_var(self, fn: str, t: Any, g: Any, log: bool) -> Any:
        """The delta-method variance, each time's own, of ``fn``
        (``"Hf"`` or ``"hf"``; of its log with ``log``) at the times
        ``t``, where its fitted value ``g`` is positive and finite; 0
        elsewhere (the bound is the estimate there)."""
        var = np.zeros(t.shape)
        positive = (g > 0) & np.isfinite(g)
        head = np.asarray(self.ff(t), dtype=float) < 0.5
        for part in (head, ~head):
            idx = np.flatnonzero(part & positive)
            if idx.size == 0:
                continue
            ts, is_head = t[idx], bool(head[idx[0]])

            def func_at(sel: Any, ts: Any = ts, hd: bool = is_head) -> Any:
                tsel = ts[sel]

                def func(th: Any) -> Any:
                    value = self._tail_fn(fn, tsel, th, hd)
                    return np.log(value) if log else value

                return func

            var[idx] = self._delta_var_each(func_at, idx.size)
        return var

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
    ) -> npt.NDArray:
        r"""
        Confidence bounds of the ``on`` function at ``x``.

        ``method="lr"`` is the profile-likelihood bound, each ``x``'s the
        extreme of the function over the likelihood-ratio region: those
        on ``sf``, ``ff`` and ``Hf`` are one bound, on ``log Hf``; those on
        ``hf`` and ``df`` are on their logs. ``method="bootstrap"`` and
        ``method="bca"`` are the percentile and BCa intervals of the case
        bootstrap (``n_boot`` refits, seeded by ``random_state``), those
        on ``sf``, ``ff`` and ``Hf`` one interval on ``Hf``.

        ``method="wald"`` (the default) is by the delta method from
        :meth:`covariance`, as ``Parametric.cb``'s Wald bounds: those on
        ``sf``, ``ff`` and ``Hf`` are one bound on the log cumulative
        hazard, ``log(-log sf)`` (the "log-log" scale), which keeps them
        within their range; those on ``hf`` and ``df`` are on the log
        scale. Each ``x``'s
        bound is computed on its own. Where the delta-method variance is
        negative (the covariance is not positive definite) a bound is
        ``nan``, with a warning; where the function's derivatives overflow
        at an ``x`` far in the tail, that ``x``'s bound alone is ``nan``,
        with a warning naming it (#710). The ``Hf`` bound is formed from
        ``Hf`` itself and the ``hf`` bound from the mixture's own hazard,
        so both stay finite, and contain the estimate, past where ``sf``
        underflows.

        Parameters
        ----------
        x : array like or scalar
            The times at which to bound the function.
        on : ('sf', 'ff', 'Hf', 'hf', 'df'), optional
            The function to bound (``'R'`` and ``'F'`` are ``'sf'`` and
            ``'ff'``). Defaults to ``'sf'``.
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : ('two-sided', 'upper', 'lower'), optional
            Defaults to two-sided.
        method : ('wald', 'lr', 'bootstrap', 'bca'), optional
            Defaults to ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------
        numpy array
            The bound(s), shaped as ``x``; a two-sided bound adds a last
            ``[lower, upper]`` axis.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.cb([5, 15]).round(4)
        array([[0.4687, 0.8503],
               [0.1344, 0.5354]])
        """
        check_alpha_ci(alpha_ci)
        method = self._bound_method("cb", method, bound)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("on", on, CB_ON)
        warn_past_tested(alpha_ci, method)
        t = np.atleast_1d(np.asarray(x, dtype=float))
        if t.size == 0:
            return np.empty((0, 2) if bound == "two-sided" else (0,))
        if method == "lr":
            return _mixture_bounds.lr_cb(self, t, on, alpha_ci, bound)
        if method != "wald":
            return _mixture_bounds.boot_cb(
                self, t, on, method, alpha_ci, bound, n_boot, random_state
            )
        theta = self._pack(self.w, self.params)
        alpha, signs = bound_signs(alpha_ci, bound)
        k = signs * z(1 - alpha)
        if on == "Hf":
            # The sf band's scale, log(-log sf), is log Hf: the bound on
            # it from Hf itself stays finite, and contains the estimate,
            # far past where sf underflows (#710; it was [inf, inf]).
            H = np.asarray(self.Hf(t), dtype=float)
            with np.errstate(all="ignore"):
                var = self._tail_var("Hf", t, H, log=True)
                sd = self._sd(var, t, on)
                out = H[:, None] * np.exp(k * sd[:, None])
            out = np.where(((H == 0) | np.isinf(H))[:, None], H[:, None], out)
            return out if bound == "two-sided" else out[:, 0]
        if on in ("sf", "ff"):
            S = np.asarray(self._mixture_fn("sf", t, theta), dtype=float)
            F = np.asarray(self._mixture_fn("ff", t, theta), dtype=float)
            # The smaller of S and F, each accurate where it is small;
            # Var S = Var F, taken relative to it.
            left = F < 0.5
            small = np.where(left, F, S)
            unit = np.where(small > 0, small, 1.0)

            def func_at(idx: Any) -> Callable[..., Any]:
                ti, left_i, unit_i = t[idx], left[idx], unit[idx]

                def func(th: Any) -> Any:
                    value = np.where(
                        left_i,
                        -self._mixture_fn("ff", ti, th),
                        self._mixture_fn("sf", ti, th),
                    )
                    return value / unit_i

                return func

            with np.errstate(all="ignore"):
                var = self._delta_var_each(func_at, t.size)
            # Where S or F is below the normal range the bound is the edge
            # it is at (sf_link_bound), whatever its variance.
            var = np.where(small < np.finfo(float).tiny, 0.0, var)
            sd = unit * self._sd(var, t, on)
            return sf_link_bound(
                S, sd, alpha_ci, bound, "loglog", ff_hat=F, on=on
            )

        with np.errstate(all="ignore"):
            if on == "hf":
                # The mixture's own hazard: df / sf is 0 / 0 where sf
                # underflows (#710).
                g = np.asarray(self.hf(t), dtype=float)
                var = self._tail_var("hf", t, g, log=False)
            else:
                g = np.asarray(self._mixture_fn("df", t, theta), dtype=float)
                # Where the density is 0 or infinite the bound is the
                # estimate, whatever its variance.
                var = np.zeros(t.shape)
                idx = np.flatnonzero((g > 0) & np.isfinite(g))
                if idx.size:
                    ts = t[idx]

                    def density_at(sel: Any) -> Callable[..., Any]:
                        ti = ts[sel]
                        return lambda th: self._mixture_fn("df", ti, th)

                    var[idx] = self._delta_var_each(density_at, idx.size)
            sd = self._sd(var, t, on)
            out = g[:, None] * np.exp(k * (sd / g)[:, None])
        out = np.where((g == 0)[:, None], 0.0, out)
        return out if bound == "two-sided" else out[:, 0]

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self,
        p: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the quantile ``qf(p)``, the B-life at ``p``
        (the B10 life is ``p = 0.1``).

        ``method="lr"`` is the profile-likelihood bound, the extreme of
        the quantile over the likelihood-ratio region, found on its log
        above the support's start. ``method="bootstrap"`` and
        ``method="bca"`` are the percentile and BCa intervals of the
        refits' quantiles (``n_boot`` refits, seeded by
        ``random_state``).

        ``method="wald"`` (the default) is as ``Parametric.quantile_cb``'s
        Wald bound: the delta method on
        the log of the quantile above the support's start (the quantile
        itself for a distribution on the whole line), with the
        quantile's gradient implicit from ``ff(t) = p``, ``dt/dtheta =
        -(dF/dtheta) / f(t)``.

        Parameters
        ----------
        p : array like or scalar
            The probabilities, in (0, 1), whose quantiles are bounded;
            outside it the bound is ``nan``, with one warning (#626).
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : ('two-sided', 'upper', 'lower'), optional
            Defaults to two-sided.
        method : ('wald', 'lr', 'bootstrap', 'bca'), optional
            Defaults to ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------
        numpy array
            The bound(s), shaped as ``p``; a two-sided bound adds a last
            ``[lower, upper]`` axis.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.quantile_cb(0.1).round(3)
        array([1.203, 4.997])
        """
        check_alpha_ci(alpha_ci)
        method = self._bound_method("quantile_cb", method, bound)
        warn_past_tested(alpha_ci, method)
        probs = np.atleast_1d(np.asarray(p, dtype=float))
        if probs.size == 0:
            return np.empty((0, 2) if bound == "two-sided" else (0,))
        # As qf: NaN, with one warning, outside (0, 1) (#626).
        outside = warn_outside_unit_interval(
            probs, "quantile_cb", closed=False
        )
        ok = ~outside & ~np.isnan(probs)
        if not ok.all():
            out = np.full(
                probs.shape + ((2,) if bound == "two-sided" else ()), np.nan
            )
            if ok.any():
                out[ok] = self.quantile_cb(
                    probs[ok], alpha_ci, bound, method, n_boot, random_state
                )
            return out
        if method == "lr":
            return _mixture_bounds.lr_quantile_cb(self, probs, alpha_ci, bound)
        if method != "wald":
            return _mixture_bounds.boot_quantile_cb(
                self, probs, method, alpha_ci, bound, n_boot, random_state
            )
        t = np.asarray(self.qf(probs), dtype=float)
        dens = np.asarray(self.df(t), dtype=float)
        # The variance of F(t) at the fixed t, over f(t)^2: that of t.
        with np.errstate(all="ignore"):
            var = self._delta_var(lambda th: self._mixture_fn("ff", t, th)) / (
                dens**2
            )
        sd = self._sd(var, probs, "qf")
        lower = float(self.dist.support[0])
        alpha, signs = bound_signs(alpha_ci, bound)
        k = signs * z(1 - alpha)
        with np.errstate(all="ignore"):
            if np.isfinite(lower):
                out = lower + (t - lower)[:, None] * np.exp(
                    k * (sd / (t - lower))[:, None]
                )
            else:
                out = t[:, None] + k * sd[:, None]
        return out if bound == "two-sided" else out[:, 0]

    @keeps_query_shape
    @wald_needs_a_maximum
    def cs_cb(
        self,
        x: npt.ArrayLike,
        given: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        on: str = "sf",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the conditional survival :meth:`cs`: the
        chance that a unit that has reached the age ``given`` survives a
        further ``x`` (``on="ff"`` for the chance that it fails first,
        ``"Hf"`` for the cumulative hazard between the two ages, on whose
        log all three are bounded).

        Parameters
        ----------
        x : array like or scalar
            The further times.
        given : array like or scalar
            The ages reached, one for every ``x`` or one for each.
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : ('two-sided', 'upper', 'lower'), optional
            Defaults to two-sided.
        on : ('sf', 'ff', 'Hf'), optional
            What to bound (``'R'`` and ``'F'`` are accepted for ``'sf'``
            and ``'ff'``). Defaults to ``'sf'``.
        method : ('wald', 'lr', 'bootstrap', 'bca'), optional
            The kinds of :meth:`quantile_cb`. Defaults to ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------
        numpy array
            The bound(s), shaped as ``x``; a two-sided bound adds a last
            ``[lower, upper]`` axis.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.cs(5, 8).round(4)
        np.float64(0.7479)
        >>> wmm.cs_cb(5, 8).round(4)
        array([0.3568, 0.9214])
        """
        check_alpha_ci(alpha_ci)
        method = self._bound_method("cs_cb", method, bound)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("on", on, ("sf", "ff", "Hf"))
        warn_past_tested(alpha_ci, method)
        more, age = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(given, dtype=float)
        )
        return _mixture_bounds.cs_cb(
            self,
            np.ravel(more),
            np.ravel(age),
            on,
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
        Confidence bounds on the :meth:`mean` life of the mixture, on its
        log (on the mean itself for a distribution on the whole line). The
        arguments are those of :meth:`quantile_cb`.

        A mean that is infinite (a component whose survival falls no faster
        than ``1 / t``) can be finite over part of the parameters:
        ``"lr"`` and the bootstraps then give its lower bound, and the Wald
        bounds are ``nan``, with a warning.

        Returns
        -------
        numpy array or float
            ``[lower, upper]``, or the one bound asked for.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> wmm.mean_cb().round(2)
        array([ 7.35, 13.14])
        >>> wmm.mean_cb(bound="lower", method="lr").round(2)
        np.float64(7.52)
        """
        check_alpha_ci(alpha_ci)
        method = self._bound_method("mean_cb", method, bound)
        warn_past_tested(alpha_ci, method)
        return _mixture_bounds.mean_cb(
            self, method, alpha_ci, bound, n_boot, random_state
        )[0]

    def _require_fit_data(self, what: str) -> None:
        # The likelihood pieces also run mid-fit, before ``params`` is
        # set, so only the data is required; on a restored mixture they
        # used to fail with ``AttributeError: 'NoneType' ... 'n'``.
        if self.data is None:
            self._require_data(what)

    def _require_data(self, what: str) -> None:
        if self.params is None:
            raise ValueError(f"{what} needs a fitted mixture")
        if self.data is None:
            raise ValueError(
                f"{what} needs the data the mixture was fitted to, which a "
                "mixture restored with from_dict does not carry (to_dict "
                "stores only the parameters and weights)."
            )

    def get_plot_data(self, heuristic: str = "Fleming-Harrington") -> Any:
        """The plotting positions and fitted curve that :meth:`plot`
        draws, computed from the fitted data with ``heuristic``.

        As for :meth:`Parametric.get_plot_data`: ``x_`` and ``F`` are
        every row of the plotting positions, suspensions included,
        ``failed`` is a boolean mask of the rows that record a failure
        (the points :meth:`plot` draws), and ``x_censored`` holds the
        suspension times."""
        self._require_data("get_plot_data()")
        return probability_plot_data(
            dist=self.dist,
            ff=self.ff,
            x=self.data.x,
            c=self.data.c,
            n=self.data.n,
            t=self.data.t,
            heuristic=heuristic,
            params=self.params,
        )

    def plot(
        self,
        heuristic: str = "Fleming-Harrington",
        ax: Any = None,
        show_censored: bool = False,
        color: Any = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """
        A method to do a probability plot.

        The points are the failures, at their plotting positions; a
        suspension (right-censored unit) has no point of its own, as for
        :meth:`Parametric.plot`.

        Parameters
        ----------
        heuristic : {'Blom', 'Median', 'ECDF', 'Modal', 'Midpoint', 'Mean', \
            'Weibull', 'Benard', 'Exact', 'Beard', 'Hazen', 'Gringorten',\
            'None',\
            'Tukey', 'DPW', 'Fleming-Harrington', 'Kaplan-Meier',\
            'Nelson-Aalen', 'Filliben', 'Larsen', 'Turnbull'}, optional
            The method that the plotting point on the probability plot will
            be calculated. Default is "Fleming-Harrington".

        ax: matplotlib.axes.Axes, optional
            The axis onto which the plot will be created. Optional, if not
            provided a new axes will be created.

        show_censored : bool, optional
            Mark the suspension (right-censored) times with ticks along
            the time axis. Defaults to False.

        color : matplotlib color, optional
            The colour of the points and the fitted line. By default the
            next colour of the axes' colour cycle, so that models plotted
            on the same axes differ.

        label : str, optional
            The legend label of the fitted line.

        **kwargs
            Other keyword arguments for the fitted line (a
            ``matplotlib.lines.Line2D``).

        Returns
        -------
        matplotlib.axes.Axes
            a matplotlib axes containing the plot; the x label is "Time"
            unless the axes already have one.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
        >>> wmm = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2)
        >>> import matplotlib.pyplot as plt
        >>> fig, ax = plt.subplots()
        >>> ax = wmm.plot(ax=ax, label="two Weibulls")
        >>> ax.get_legend_handles_labels()[1]
        ['two Weibulls']
        >>> plt.close(fig)
        """
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        if self.params is None:
            raise ValueError("Can't plot model that failed to fit")
        self._require_data("plot()")

        heuristic = adjust_heuristic(self.data.c, self.data.t, heuristic)

        d = self.get_plot_data(heuristic=heuristic)

        return draw_probability_plot(
            ax,
            d,
            lambda x: self.dist.mpp_y_transform(x, *self.params),
            lambda x: self.dist.mpp_inv_y_transform(x, *self.params),
            title=f"{self.dist.name} Mixture Probability Plot",
            show_censored=show_censored,
            color=color,
            label=label,
            xlabel=axis_label(self.unit),
            **kwargs,
        )
