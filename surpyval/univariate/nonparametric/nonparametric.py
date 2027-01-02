from __future__ import annotations

import numbers
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval import plotting
from surpyval._bootstrap import (
    bootstrap_draws,
    check_n_boot,
    past_half,
    percentile_interval,
    warn_past_half,
)
from surpyval.distribution import NonParametricDistribution
from surpyval.serialisation import SerialisableMixin, stamp_schema
from surpyval.utils.data_summary import data_summary
from surpyval.utils.errors import NotAvailable
from surpyval.utils.no_maximum import (
    maximum_entry,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.quantile_bounds import (
    NO_BCA_QUANTILE,
    quantiles_of_bounds,
)
from surpyval.utils.record_predict import PredictsRecordsMixin
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.units import axis_label
from surpyval.utils.validation import (
    BOUNDS,
    PARAMETRIC_NOT_BUILT,
    canonical_bound_method,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import names_its_missing_bounds

from ._bands import BandsMixin
from ._curve_range import CurveRange
from ._scales import SCALES, survival_bound
from ._support import (
    check_support,
    interp_bound,
    interp_function,
    on_support,
    support_from_dict,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Round-off allowed when ``qf`` compares the estimated CDF with p (see
# there); the absolute tolerance ``_snap`` gives values of order one.
_QF_TOL = 1e-9

# The functions ``cb`` can bound ('R' and 'F' are aliases of 'sf' and 'ff').
_CB_ON = ("sf", "ff", "Hf", "R", "F")

# The pointwise interval types of ``cb``: the scale the normal interval is
# formed on ('log-log', 'plain' the survival itself, 'log' its
# logarithm, 'logit' its log-odds, 'arcsine' the arcsine of its square
# root), or a different variance ('peto', Peto's) or interval ('rothman',
# Rothman's Wilson-type). See ``cb``.
POINTWISE_BOUND_TYPES = (
    "log-log",
    "plain",
    "log",
    "logit",
    "arcsine",
    "peto",
    "rothman",
)
# The types whose bounds are always within [0, 1].
_UNIT_BOUND_TYPES = ("log-log", "log", "logit", "arcsine", "rothman")

# The estimates with an empirical-likelihood ``cb`` (``method='lr'``);
# Turnbull's, for current-status data, is decided by its data.
_EL_MODELS = ("Kaplan-Meier", "Nelson-Aalen", "Fleming-Harrington")

# Why a bound with no empirical-likelihood form refuses ``method='lr'``.


def _refit_quantile(fit: tuple, p: npt.NDArray) -> npt.NDArray:
    """The quantiles at ``p`` of a refit's step survival ``(x, R)``, by
    the rule of ``qf``: the first time at which ``F = 1 - R`` reaches
    ``p`` (up to round-off), and ``inf`` where it never does (the
    infimum of an empty set)."""
    x_b, R_b = fit
    target = np.maximum(p - _QF_TOL, np.finfo(float).tiny)
    idx = np.searchsorted(1.0 - np.asarray(R_b), target, side="left")
    x_padded = np.hstack([np.asarray(x_b, dtype=float), [np.inf]])
    return x_padded[np.minimum(idx, len(x_b))]


def _refit_area(fit: tuple, tau: float) -> float:
    """The area under a refit's step survival ``(x, R)`` from 0 to
    ``tau``, as ``mean(tau)`` computes it; NaN where ``tau`` is past the
    refit's last time and its estimate there is above zero, where the area
    is not estimable (as ``mean`` refuses it)."""
    x_b, R_b = fit
    x_b = np.asarray(x_b, dtype=float)
    R_b = np.asarray(R_b, dtype=float)
    if tau > x_b[-1] and R_b[-1] > 0:
        return np.nan
    xs = x_b[x_b < tau]
    times = np.hstack([[0.0], xs, [tau]])
    surv = np.hstack([[1.0], R_b[: xs.size]])
    return float(np.sum(np.diff(times) * surv))


def _current_status(data: dict) -> bool:
    """Whether a Turnbull estimate's data are current-status data: every
    row left (``c=-1``) or right (``c=1``) censored at one inspection
    time, with no truncation."""
    x = np.asarray(data["x"])
    c = np.asarray(data["c"])
    t = data.get("t")
    truncated = t is not None and bool(
        np.any(np.isfinite(np.asarray(t, dtype=float)))
    )
    return (
        x.ndim == 1
        and c.size > 0
        and bool(np.all((c == -1) | (c == 1)))
        and not truncated
    )


def pointwise_survival_bounds(
    R: npt.NDArray,
    var_log: npt.NDArray,
    r: Any,
    stat: npt.NDArray,
    bound_type: str,
) -> npt.NDArray:
    """The pointwise bounds of the survival estimate ``R`` whose log has
    the variance ``var_log`` (Greenwood's, for the Kaplan-Meier), with
    ``r`` at risk, at the normal deviate(s) ``stat``: a positive ``stat``
    gives the upper bound, a negative one the lower. Where the variance is
    zero the bounds are the estimate; where it is undefined (from the time
    the estimate reaches 0) they are NaN, for the caller to fill.

    The forms are those of R's ``survival::survfit(conf.type=...)`` ('log',
    'log-log', 'plain' (unclipped), 'logit',
    'arcsin') and of ``km.ci::km.ci(method=...)`` ('peto', 'rothman')."""
    sd = np.sqrt(var_log)
    if bound_type in SCALES:
        # On the scale's transform, shared with the bands and sf_diff.
        out = survival_bound(bound_type, R, stat * sd)
        if bound_type == "log":
            out = np.minimum(out, 1.0)
    elif bound_type == "peto":
        out = R + stat * R * np.sqrt((1.0 - R) / r)
    else:
        # Rothman's Wilson-type interval, with the effective sample size
        # n' = R (1 - R) / Var(R) and Var(R) = R^2 var_log.
        var_R = R**2 * var_log
        n_eff = R * (1.0 - R) / var_R
        z2 = stat**2
        out = (
            n_eff
            / (n_eff + z2)
            * (
                R
                + z2 / (2.0 * n_eff)
                + stat * np.sqrt(var_R + z2 / (4.0 * n_eff**2))
            )
        )
    # No variance, no interval: the bounds collapse onto the estimate.
    # (That is 1 before the first event; it is the estimate itself, not
    # 1, where float-noise counts in a Turnbull ladder were snapped to
    # zero events.) Peto's variance is zero where the estimate is 1.
    none = var_log == 0
    if bound_type == "peto":
        none = none | (R == 1)
    return np.where(none, R, out)


# ``cb`` took ``(x, on, bound, interp, alpha_ci, ...)`` where every other
# model's takes ``(x, on, alpha_ci, bound, ...)`` (#666). It takes the
# common order since v0.24; the old order, read with a warning in v0.24,
# was removed in v0.25, and a string third positional argument (a
# ``bound``) says so.
def _check_cb_order(alpha_ci: Any) -> None:
    if isinstance(alpha_ci, str):
        raise TypeError(
            f"cb() got {alpha_ci!r} as its third positional argument, "
            "alpha_ci: the old order cb(x, on, bound, ...) was removed in "
            "v0.25; the order is cb(x, on, alpha_ci, bound, ...), as in "
            "every model's. Pass bound by name, e.g. "
            "cb(x, 'sf', bound='lower')."
        )


# The ``interp`` values: the step estimate, and the interpolation kinds
# of ``interp_function`` ('cubic' is PCHIP, the rest scipy's interp1d).
_INTERP: tuple[str, ...] = ("step", "linear", "cubic", "nearest")
_INTERP += ("nearest-up", "zero", "slinear", "quadratic", "previous", "next")


def _check_bound(bound: str) -> None:
    # An unknown ``bound`` (e.g. 'both') used to reach the statistic's
    # if/elif chain and fail as an UnboundLocalError.
    check_option("bound", bound, BOUNDS)


def _check_interp(interp: str) -> None:
    # An unknown ``interp`` used to reach scipy, which raised
    # NotImplementedError (#416).
    check_option("interp", interp, _INTERP)


def warn_bounds_past_data(
    method: str, last: float, past: npt.NDArray, held: str = "sf"
) -> None:
    # The step ``sf`` (``held``: the competing-risks ``cif`` too) holds
    # its last value past the data, but the bounds say nothing there and
    # are NaN: said once per call, naming the range (#665), rather than
    # as a silent NaN.
    import warnings

    from surpyval.utils.warnings import caller_stacklevel

    shown = ", ".join(f"{float(v):g}" for v in past[:5])
    warnings.warn(
        "{}: the confidence bounds are NaN at x = {}{}, past the last "
        "observed value {:g}; the estimate says nothing about values "
        "beyond its data ({} there only holds its last value). Use "
        "set_support(lower, upper) to carry the bounds at the last "
        "value out to upper.".format(
            method, shown, ", ..." if past.size > 5 else "", last, held
        ),
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _maximum_unsaid(curve: Any) -> str:
    """The ``maximum`` of a saved ``curve`` that does not say it: only that of
    Kaplan and Meier maximises a likelihood."""
    return "unknown" if curve == "Kaplan-Meier" else "not applicable"


@names_its_missing_bounds
class NonParametric(
    BandsMixin,
    SerialisableMixin,
    NonParametricDistribution,
    PredictsRecordsMixin,
):
    """
    Result of ``.fit()`` method for every non-parametric
    surpyval distribution. This means that each of the
    methods in this class can be called with a model created
    from the ``NelsonAalen``, ``KaplanMeier``,
    ``FlemingHarrington``, or ``Turnbull`` estimators.

    Examples
    --------
    Ten items, two of them censored (``c=1``):

    >>> import numpy as np
    >>> from surpyval import KaplanMeier
    >>> x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    >>> c = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0])
    >>> model = KaplanMeier.fit(x, c)
    >>> model
    Non-Parametric SurPyval Model
    =============================
    Model            : Kaplan-Meier
    Data             : 10 units: 8 events at 8 unique times, 2 right censored
    >>> model.sf([2.5, 6]).round(4)
    array([0.8   , 0.4571])
    >>> model.cb([2.5, 6]).round(4)
    array([[0.4087, 0.9459],
           [0.143 , 0.7298]])
    """

    # Attributes populated by the fitter (``NonParametricFitter.fit`` /
    # ``from_xrd`` / ``fit_from_ecdf``). Declared here so static type
    # checkers know their types.
    x: npt.NDArray
    r: npt.NDArray
    d: npt.NDArray
    R: npt.NDArray
    F: npt.NDArray
    H: npt.NDArray
    model: str
    greenwood: npt.NDArray
    data: dict[str, Any]
    #: The ``(lower, upper)`` interval the estimate is defined on, set by
    #: :meth:`set_support`; ``None`` (the default) when it has not been set.
    support: tuple[float, float] | None = None
    # The sample size of ``band`` as ``to_dict`` stored it ("band_n"), for
    # a model restored without its data; see ``_band_sample_size``.
    _band_n: float | None = None
    # A Turnbull fit's interval- or left-censored and right-truncated
    # units as ``to_dict`` stored them ("interval_or_left_units",
    # "right_truncated_units"), for a model restored without its data: its
    # bands refuse where either is not 0 (#1682).
    _band_excluded: tuple[int, int] | None = None
    # The printout's "Data" line of a model restored without its data
    # (#508).
    _data_summary: str | None = None
    #: Whether the estimate was fitted with weights ``w``: its variance
    #: (``greenwood``) is then the robust (infinitesimal jackknife) one,
    #: and ``band`` and ``cb(method='bootstrap')`` refuse.
    weighted: bool = False
    #: The effective sample size of the weights, ``(sum n w)^2 / sum n
    #: w^2``, of a weighted fit; None otherwise.
    effective_n: float | None = None
    #: What the estimate is among all distributions, one of
    #: ``utils.no_maximum.MAXIMUM_STATES``. ``"verified"``: none gives the
    #: data a higher probability (``KaplanMeier``, and ``Turnbull`` with
    #: ``turnbull_estimator='Kaplan-Meier'``). ``"not proven"``: a peak, with
    #: no proof that there is no higher one (that ``Turnbull``, on censored
    #: units truncated on both sides). ``"no finite maximum"``: there is no
    #: most likely distribution, as the estimate reaches 0 before some units
    #: entered. ``"not applicable"``: the curve is not chosen to maximise a
    #: likelihood (Nelson-Aalen, Fleming-Harrington).
    maximum: str = "not applicable"
    #: The most that any distribution's log-likelihood can be above the
    #: estimate's, where ``maximum`` is ``"verified"``.
    maximum_gap: float | None = None
    # The range of the survival among the most likely curves, of a
    # ``Turnbull`` fit with ``solve=True``
    _curve_range: CurveRange | None = None

    def __repr__(self) -> str:
        out = (
            "Non-Parametric SurPyval Model"
            + "\n============================="
            + "\nModel            : {dist}"
        ).format(dist=self.model)

        if hasattr(self, "data"):
            if "estimator" in self.data:
                # Turnbull's EM gives expected counts of failures and units
                # at risk; ``turnbull_estimator`` is the estimator the
                # curve is then worked out from with those counts. It read
                # "Estimator : Fleming-Harrington", as if that, not
                # Turnbull, were the method.
                out += (
                    "\nCurve            : {estimator} on Turnbull's "
                    "expected counts"
                ).format(estimator=self.data["estimator"])
        data_line = self._data_repr()
        if data_line:
            out += "\nData             : " + data_line
        if self._curve_range is not None:
            out += "\nRange            : " + self._range_in_words()
        if self.weighted:
            bounds = (
                "bounds by cb(method='bootstrap')"
                if self._weighted_without_variance()
                else "robust variance"
            )
            out += (
                "\nWeights          : effective sample size "
                f"{self.effective_n:.4g}; {bounds}"
            )

        return out

    def _weighted_without_variance(self) -> bool:
        """Whether this is a weighted estimate with no variance formula (a
        weighted Turnbull estimate), whose bounds are the case
        bootstrap's."""
        return bool(self.weighted) and getattr(self, "greenwood", None) is None

    def _refuse_weighted_without_variance(self, what: str) -> None:
        """Refuse ``what``, a bound or test built on the variance, for a
        weighted estimate that has none, naming ``cb(method='bootstrap')``."""
        if self._weighted_without_variance():
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                what,
                "a weighted Turnbull estimate has no variance formula "
                "(Greenwood's would read the weights as units seen, and "
                "no robust variance of the weighted EM is built)",
                self._weighted_bootstrap_advice(what),
            )

    def _weighted_bootstrap_advice(self, what: str = "cb") -> str:
        """What a weighted Turnbull estimate's refusals of ``what`` say to
        use: its weighted case bootstrap (``what``'s own where it has one,
        else ``cb``'s), which refits the data, so a model that does not
        carry them is told how to get them back."""
        call = {
            "quantile_cb": "quantile_cb(p, method='bootstrap', "
            "random_state=seed)",
            "median_cb": "median_cb(method='bootstrap', random_state=seed)",
            "mean_cb": "mean_cb(tau, method='bootstrap', random_state=seed)",
            "rmst": "rmst(tau, method='bootstrap', random_state=seed)",
        }.get(what, "cb(x, method='bootstrap', random_state=seed)")
        advice = call + ", the weighted case bootstrap, for its bounds"
        if getattr(self, "data", None) is None or "x" not in self.data:
            return (
                "Its bounds are " + advice + ", which refits the data the "
                "model was fitted to: refit it, or restore it from "
                "to_dict(with_data=True)."
            )
        return "Use " + advice + "."

    def _lr_unavailable(self) -> tuple[str, str] | None:
        """Why this estimate has no empirical-likelihood (``method='lr'``)
        bound, and what to use instead; None where it has one: a
        Kaplan-Meier, Nelson-Aalen or Fleming-Harrington estimate with its
        counts, or a Turnbull estimate of current-status data."""
        if self.weighted:
            return (
                "the empirical likelihood counts units, and a weighted "
                "estimate's has not been defined",
                "method='wald' (the default), whose variance is the robust "
                "one",
            )
        if self.model == "Turnbull":
            data = getattr(self, "data", None)
            if data is None or "x" not in data:
                return (
                    "the likelihood ratio of a current-status Turnbull "
                    "estimate is computed from its data, which this model "
                    "does not carry",
                    "method='wald' (the default)",
                )
            if not _current_status(data):
                return (
                    "the likelihood-ratio bound of a Turnbull estimate is "
                    "Banerjee and Wellner's, for current-status data, given "
                    "as left (c=-1) and right (c=1) censored rows with no "
                    "truncation; for other interval-censored data the "
                    "statistic's limit is not known. The bootstrap is "
                    "offered, though it is known to be inconsistent for "
                    "this estimator",
                    "method='bootstrap'",
                )
            return None
        if (
            getattr(self, "r", None) is None
            or getattr(self, "d", None) is None
        ):
            return (
                "the empirical likelihood needs the numbers at risk and of "
                "events, which this model does not have (fit_from_ecdf)",
                "method='wald' (the default)",
            )
        if self.model not in _EL_MODELS:
            return (
                f"no empirical likelihood is defined for {self.model}",
                "method='wald' (the default)",
            )
        return None

    def _mean_lr_unavailable(self, name: str) -> tuple[str, str] | None:
        """Why this estimate has no empirical-likelihood bound of its
        (restricted) mean, and what to use instead; None where it has
        one: a Kaplan-Meier estimate, unweighted, of right-censored data
        with no truncation, that carries its data."""
        why = self._lr_unavailable()
        if why is not None:
            return why[0], "method='wald' (the default)"
        if self.model != "Kaplan-Meier":
            use = "method='wald' (the default)"
            if self.model != "Turnbull":
                # (right-censored data, which a Kaplan-Meier fit takes)
                use += (
                    ", or fit a KaplanMeier to the same data and use its "
                    f"{name}(method='lr')"
                )
            return (
                "the empirical likelihood of a mean here is of the masses "
                "of a distribution of right-censored data, whose maximum is "
                f"the Kaplan-Meier estimate (Zhou, Theorem 1), not the "
                f"{self.model}",
                use,
            )
        data = getattr(self, "data", None)
        if data is None or "x" not in data:
            return (
                "the empirical likelihood of a mean is computed from the "
                "data, which this model does not carry",
                "method='wald' (the default), or refit the model",
            )
        t = data.get("t")
        if t is not None:
            t = np.asarray(t, dtype=float)
            if np.any(t[..., 0] > 0) or np.any(np.isfinite(t[..., 1])):
                return (
                    "the empirical likelihood of a mean here is for "
                    "right-censored data, and these data are truncated",
                    "method='wald' (the default)",
                )
        return None

    def _mean_blocks(
        self, tau: float
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """The data as the empirical likelihood of the restricted mean to
        ``tau`` reads them (:func:`_empirical_likelihood.mean_bounds`):
        each event time's ``min(t, tau)``, its events, and the units
        censored at it or after it before the next event time (at a time
        with both, the events first). Units censored before the first
        event are left out: every distribution gives them survival 1.
        Units censored after the last event are the mass past it, a time
        of its own at ``tau`` (a ``tau`` past the data is refused while
        such units remain, as ``mean`` refuses it)."""
        x = np.ravel(np.asarray(self.data["x"], dtype=float))
        c = np.ravel(np.asarray(self.data["c"]))
        n = np.ravel(np.asarray(self.data["n"], dtype=float))
        times = np.unique(x)
        events = np.bincount(
            np.searchsorted(times, x[c == 0]),
            weights=n[c == 0],
            minlength=times.size,
        )
        censored = np.bincount(
            np.searchsorted(times, x[c == 1]),
            weights=n[c == 1],
            minlength=times.size,
        )
        g: list[float] = []
        d: list[float] = []
        after: list[float] = []
        for time, e, k in zip(times, events, censored):
            if e > 0:
                g.append(min(float(time), tau))
                d.append(float(e))
                after.append(0.0)
            if k > 0 and g:
                after[-1] += float(k)
        if after and after[-1] > 0:
            g.append(float(tau))
            d.append(after[-1])
            after[-1] = 0.0
            after.append(0.0)
        return np.array(g), np.array(d), np.array(after)

    def _rmst_lr(self, tau: float, alpha_ci: float) -> tuple[float, float]:
        """The empirical-likelihood interval of the restricted mean to
        ``tau`` (:func:`_empirical_likelihood.mean_bounds`), warning
        where a bound is the end of the values the data can give."""
        import warnings

        from scipy.stats import chi2

        from surpyval.utils.warnings import caller_stacklevel

        from . import _empirical_likelihood as el

        g, d, after = self._mean_blocks(tau)
        if g.size == 0:
            # No event: every unit outlives tau's horizon in every
            # distribution the data allow, so the restricted mean is tau.
            return float(tau), float(tau)
        lower, upper, edges = el.mean_bounds(
            g, d, after, chi2.isf(alpha_ci, 1)
        )
        if edges:
            warnings.warn(
                "The empirical-likelihood bound of the restricted mean to "
                f"tau = {tau:g} reached the {' and '.join(edges)} end of "
                "the values the data can give (the least and greatest "
                f"min(t, tau) at an event time, {np.min(g):g} and "
                f"{np.max(g):g}), to the float's precision, with the "
                "statistic still below the critical value "
                f"{chi2.isf(alpha_ci, 1):.4g} where it could be computed: "
                "that end is the bound. Use a larger alpha_ci, or "
                "method='wald'.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return lower, upper

    def _bootstrap_unavailable(
        self, name: str, method: Any
    ) -> tuple[str, str] | None:
        """Why this estimate has no case-bootstrap bound (``name`` with
        ``method='bootstrap'``), and what to use instead; None where it
        has one: a model that carries its data and (unless a Turnbull
        estimate) no weights. Asked for on a weighted Kaplan-Meier,
        Nelson-Aalen or Fleming-Harrington estimate, it is refused here
        as every bound of a weighted fit that is not built is
        (``WeightedRefusal``)."""
        if self.weighted and self.model != "Turnbull":
            if canonical_bound_method(method, ("bootstrap",)) == "bootstrap":
                from surpyval.utils.weights import refuse_weighted

                raise refuse_weighted(
                    f"{name}(method='bootstrap')",
                    "a weighted bootstrap of the estimate is not built yet",
                    "Use method='wald' (the default), whose variance is the "
                    "robust one.",
                )
            return (
                "a weighted bootstrap of the estimate is not built yet",
                "method='wald' (the default), whose variance is the robust "
                "one",
            )
        if getattr(self, "data", None) is None or "x" not in self.data:
            return (
                "the bootstrap refits the data the model was fitted to, "
                "which this model does not carry (from_xrd, fit_from_ecdf, "
                "or from_dict of a dictionary written without "
                "with_data=True)",
                (
                    "a refit, or the model restored from "
                    "to_dict(with_data=True)"
                    if self._weighted_without_variance()
                    else "method='wald' (the default)"
                ),
            )
        return None

    def _check_method(self, name: str, method: Any, lr: str = "curve") -> str:
        """The ``method`` check of the bounds of the estimate (``cb``,
        ``quantile_cb``, ``median_cb``, ``mean_cb``, ``rmst``): returns
        ``'wald'``, ``'lr'`` or ``'bootstrap'``. The empirical likelihood
        is offered where the estimate has one, of its curve or, with
        ``lr='mean'``, of its restricted mean; the case
        bootstrap where it can be run. A weighted Turnbull estimate, with
        no variance, has the bootstrap alone, and refuses the others in
        its own words, naming its own bootstrap."""
        if canonical_bound_method(method, ("wald", "lr")) in ("wald", "lr"):
            self._refuse_weighted_without_variance(name)
        if canonical_bound_method(method, ("wald",)) == "wald":
            return "wald"
        bootstrap = self._bootstrap_unavailable(name, method)
        why: str | tuple[str, str] | None = (
            self._mean_lr_unavailable(name)
            if lr == "mean"
            else self._lr_unavailable()
        )
        offered: tuple[str, ...] = ("wald",) if why else ("wald", "lr")
        if bootstrap is None:
            offered += ("bootstrap",)
        return check_bound_method(
            self,
            name,
            method,
            offered,
            lr=why,
            bootstrap=bootstrap,
            bca=(
                NO_BCA_QUANTILE
                if name in ("quantile_cb", "median_cb") and bootstrap is None
                else None
            ),
        )

    def _lr_survival_bounds(
        self,
        bound: str,
        alpha_ci: float,
        steps: npt.NDArray | None = None,
        given: float | None = None,
    ) -> npt.NDArray:
        """The empirical-likelihood bounds of the survival function at
        ``self.x``, as ``_R_cb`` lays out Wald's: ``[upper, lower]`` rows
        when two-sided, one row for one side. With ``steps``, only at those
        indices of ``self.x`` (NaN at the others): each is a search over
        every event before it. With ``given``, those of the survival from
        there on: the likelihood is a product over the event times, and the
        ones up to ``given`` do not bear on it.

        A one-sided bound at ``alpha_ci`` is the end of the two-sided
        interval at ``2 alpha_ci`` (the signed root of the statistic at
        the normal quantile, for the chi-squared limits): past 0.5 it is on
        the other side of the estimate."""
        from scipy.stats import chi2, norm

        from . import _empirical_likelihood as el

        two = bound == "two-sided"
        if self.model == "Turnbull":
            # (past 0.5, a one-sided bound is the other end of the
            # interval at 2 - 2 alpha_ci)
            level = 1.0 - alpha_ci if two else abs(1.0 - 2.0 * alpha_ci)
            q = el.d_quantile(level)
            data = self.data
            delta = (np.asarray(data["c"]) == -1).astype(float)
            at = self.x if steps is None else self.x[steps]
            f_low, f_up = el.current_status_bounds(
                np.ravel(data["x"]), delta, data["n"], at, q
            )
            lower = np.full(self.x.size, np.nan)
            upper = np.full(self.x.size, np.nan)
            where = slice(None) if steps is None else steps
            lower[where], upper[where] = 1.0 - f_up, 1.0 - f_low
        else:
            # (by the upper tail: 1 - alpha_ci loses alpha_ci's digits)
            q = chi2.isf(alpha_ci, 1) if two else norm.isf(alpha_ci) ** 2
            r, d = np.asarray(self.r, float), np.asarray(self.d, float)
            if given is not None:
                d = np.where(self.x > given, d, 0.0)
            if self.model == "Kaplan-Meier":
                lower, upper = el.km_bounds(r, d, q, steps)
            else:
                h_low, h_up = el.cumulative_hazard_bounds(
                    r,
                    d,
                    q,
                    ladder=self.model == "Fleming-Harrington",
                    steps=steps,
                )
                lower, upper = np.exp(-h_up), np.exp(-h_low)
        if two:
            return np.vstack([upper, lower])
        # One side: the lower end below 0.5, the upper end past it.
        if bound == "lower":
            return lower if alpha_ci < 0.5 else upper
        return upper if alpha_ci < 0.5 else lower

    def _data_repr(self) -> str:
        """The data the estimate was fitted to, in one line, for the
        printout (#508): units weighted by ``n``, by kind of censoring and
        truncation. A model restored without its data gives the line it
        was saved with."""
        data = getattr(self, "data", None)
        if not isinstance(data, dict) or "c" not in data or "x" not in data:
            return self._data_summary or ""
        x = np.asarray(data["x"], dtype=float)
        t = np.asarray(data.get("t", np.empty((0, 2))), dtype=float)
        # Times are non-negative in practice, where a truncation at 0
        # truncates nothing (as for a parametric model on (0, inf)).
        finite = x[np.isfinite(x)]
        lower = 0.0 if finite.size and finite.min() >= 0 else -np.inf
        if t.ndim != 2 or len(t) != len(np.asarray(data["c"])):
            return data_summary(data["c"], data.get("n"), x=x)
        return data_summary(
            data["c"], data.get("n"), t[:, 0], t[:, 1], lower=lower, x=x
        )

    def sf_range(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""
        The lowest and the highest survival at each age ``x`` among all the
        curves that are the most likely, for a ``Turnbull`` fit made with
        ``solve=True``.

        Truncated data can have many such curves. Each of them makes the data
        exactly as likely as the others, so nothing in the data chooses
        between them, and the model's own curve is one of many. The range says
        how much that matters at the ages that you need.

        It is not a confidence interval. Those say how far the estimate could
        be from the truth by the luck of the sample, and this what the sample
        leaves open.

        Parameters
        ----------
        x : array_like
            The ages.

        Returns
        -------
        numpy.ndarray
            The shape of ``x`` with a last axis of two: the lowest and the
            highest. They are the same where the data settle the survival.
            ``model.solution.range()`` says more of each end.

        Raises
        ------
        NotAvailable
            If the model was not fitted with ``Turnbull.fit(..., solve=True)``.

        Examples
        --------
        Of 55 units watched from 0 on 50 had failed by 12.5. Of 82 watched
        from 4 on 12 had failed by 6.5, and of 68 from 7.5 on 12 by 8.5:

        >>> import warnings
        >>> from surpyval import Turnbull
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     model = Turnbull.fit(
        ...         x=[12.5, 12.5, [4, 6.5], 6.5, [7.5, 8.5], 8.5],
        ...         c=[-1, 1, 2, 1, 2, 1],
        ...         n=[50, 5, 12, 70, 12, 56],
        ...         tl=[0, 0, 4, 4, 7.5, 7.5],
        ...         solve=True,
        ...     )
        >>> model.sf_range([4, 6.5, 8.5, 12.5]).round(4)
        array([[0.1293, 1.    ],
               [0.1104, 0.8537],
               [0.0909, 0.703 ],
               [0.0909, 0.0909]])
        """
        if self._curve_range is None:
            raise NotAvailable(
                "sf_range is of a Turnbull fit made with solve=True: fit with "
                "surpyval.Turnbull.fit(..., solve=True), which takes the same "
                "data."
            )
        return self._curve_range.at(x)

    def _range_table(self, at: npt.ArrayLike | None = None) -> Any:
        """The table of ``solution.range()``; ``None`` without one."""
        found = self._curve_range
        return None if found is None else found.table(at)

    def _range_in_words(self) -> str:
        found = self._curve_range
        return "" if found is None else found.in_words()

    def set_support(self, lower: float, upper: float) -> NonParametric:
        r"""
        Give the estimate an explicit support, ``[lower, upper]``.

        Without one, the estimate says nothing outside the observed
        values, and what its functions give there is a convention: the
        step functions start at their initial value and hold their last
        one, while the interpolated forms (``interp="linear"`` and so on)
        are NaN; the confidence bounds are the initial value before the
        first value (for the step estimate) and NaN, with a warning, after
        the last. With a support set, every
        function and every ``interp`` gives

        - in ``[lower, x[0])``, the value before the first observed value:
          ``sf`` 1, and ``ff``, ``Hf``, ``hf`` and ``df`` 0;
        - in ``(x[-1], upper]``, the value at the last observed value,
          carried (``hf`` and ``df`` keep their convention of the step
          containing x, the last one);
        - outside ``[lower, upper]``, NaN.

        ``cb`` (every ``method``) follows the same rule,
        collapsing onto the estimate's initial value before the first
        observed value and carrying the bounds at the last one. ``band``
        is unchanged: it is defined only between the first and last
        observed events. The bounds are kept by ``to_dict``.

        The variable need not be time: ``lower`` may be negative, and
        either bound may be infinite (``-np.inf`` or ``np.inf`` for no
        bound on that side).

        Parameters
        ----------

        lower : float
            The lower end of the support; at most the first observed
            value, ``x[0]``.
        upper : float
            The upper end of the support; at least the last observed
            value, ``x[-1]``, and above ``lower``.

        Returns
        -------

        model : NonParametric
            The model itself, so the call can be chained.

        Raises
        ------

        ValueError
            If a bound is NaN or not a number, ``lower`` is not below
            ``upper``, or the bounds do not contain the observed values.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5], c=[0, 0, 1, 0, 1])
        >>> model.sf([0.5, 3, 8], interp="linear")
        array([nan, 0.6, nan])
        >>> model = model.set_support(0, 10)
        >>> model.support
        (0.0, 10.0)
        >>> model.sf([-1, 0.5, 3, 8, 11], interp="linear")
        array([nan, 1. , 0.6, 0.3, nan])
        """
        self.support = check_support(
            lower,
            upper,
            float(self.x[0]),
            float(self.x[-1]),
            ("the first value of the estimate", "its last value"),
        )
        return self

    def _within_support(
        self,
        x: npt.ArrayLike,
        f: Callable[[npt.ArrayLike], npt.ArrayLike],
        start: float,
    ) -> npt.NDArray:
        """``f(x)``, restricted to the support when one is set (see
        :meth:`set_support` and :func:`on_support`)."""
        if self.support is None:
            return np.asarray(f(x))
        return on_support(
            self.support, float(self.x[0]), float(self.x[-1]), x, f, start
        )

    def _bounds_within_support(
        self,
        x: npt.ArrayLike,
        f: Callable[[npt.ArrayLike], npt.ArrayLike],
        start: float,
        interp: str = "step",
        method: str = "cb",
    ) -> npt.NDArray:
        """The confidence bounds ``f(x)``, as :meth:`_within_support`
        gives them with a support set. Without one they are NaN above the
        last observed value (and at a missing x), with a warning where
        the step ``sf`` has a value there (#665); below the first value
        the step estimate is exactly ``start`` (``sf`` 1), so its bounds
        collapse onto it, as ``sf`` gives (the interpolated forms are NaN
        there, as their ``sf`` is). ``cb`` (every ``method``)
        goes through here so that they agree outside the data:
        ``bootstrap_cb`` used to carry its step convention past the last
        value (#452)."""
        first, last = float(self.x[0]), float(self.x[-1])
        if self.support is not None:
            support = self.support
        elif interp == "step":
            support = (-np.inf, last)
            xf = np.atleast_1d(np.asarray(x, dtype=float))
            past = np.unique(xf[xf > last])
            if past.size:
                warn_bounds_past_data(method, last, past)
        else:
            support = (first, last)
        return on_support(support, first, last, x, f, start)

    def _of_other_curves(self) -> str:
        """What ``maximum_check()`` says of other curves as likely."""
        from ._existence import of_other_curves

        return of_other_curves(self)

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        r"""

        Survival (or Reliability) function with the
        non-parametric estimates from the data.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the survival
            function will be calculated.

        interp : str, optional
            How to evaluate between the estimate's time points: ``"step"``
            (the default, the right-continuous step function), ``"linear"``,
            ``"cubic"`` (a monotone PCHIP curve) or one of the other
            string kinds of :func:`scipy.interpolate.interp1d`
            (``"nearest"``, ``"nearest-up"``, ``"zero"``, ``"slinear"``,
            ``"quadratic"``, ``"previous"``, ``"next"``); any other value
            raises a ``ValueError``. The interpolated forms return NaN
            outside the range of the data, unless the model has bounds
            (see ``set_support``).

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the survival function at each x


        Examples
        --------
        >>> from surpyval import NelsonAalen
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = NelsonAalen.fit(x)
        >>> model.sf(2)
        np.float64(0.6376281516217733)
        >>> model.sf([1., 1.5, 2., 2.5])
        array([0.81873075, 0.81873075, 0.63762815, 0.63762815])
        """
        _check_interp(interp)
        return self._within_support(x, lambda q: self._sf(q, interp), 1.0)

    def _sf(self, x: npt.ArrayLike, interp: str) -> npt.NDArray:
        # ``sf`` without the support (see ``set_support``).
        x = np.atleast_1d(x)
        idx = np.argsort(x)
        rev = np.argsort(idx)
        x = x[idx]
        if interp == "step":
            idx = np.searchsorted(self.x, x, side="right") - 1
            R = self.R[idx]
            R = np.where(idx < 0, 1, R)
            R = np.where(np.isposinf(x), 0, R)
            # A missing time sorts past the last step; it has no value.
            R = np.where(np.isnan(x), np.nan, R)
        else:
            R = interp_function(self.x, self.R, kind=interp)(x)

        R = R[rev]
        return R

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        r"""

        CDF (failure or unreliability) function with the
        non-parametric estimates from the data

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which
            the failure function will be calculated.

        interp : str, optional
            How to evaluate between the estimate's time points: ``"step"``
            (the default, the right-continuous step function), ``"linear"``,
            ``"cubic"`` (a monotone PCHIP curve) or one of the other
            string kinds of :func:`scipy.interpolate.interp1d`
            (``"nearest"``, ``"nearest-up"``, ``"zero"``, ``"slinear"``,
            ``"quadratic"``, ``"previous"``, ``"next"``); any other value
            raises a ``ValueError``. The interpolated forms return NaN
            outside the range of the data, unless the model has bounds
            (see ``set_support``).

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at each x


        Examples
        --------
        >>> from surpyval import NelsonAalen
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = NelsonAalen.fit(x)
        >>> model.ff(2)
        np.float64(0.36237184837822667)
        >>> model.ff([1., 1.5, 2., 2.5])
        array([0.18126925, 0.18126925, 0.36237185, 0.36237185])
        """
        return 1 - self.sf(x, interp=interp)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        r"""

        The discrete hazard of the non-parametric estimate: the increment
        of the cumulative hazard ``H`` between consecutive requested points
        (for a single point, the increment of the step it falls in). It is
        a jump size, not an instantaneous rate, so it depends on how finely
        ``x`` is spaced; for a rate, use ``smoothed_hf``.

        Two conventions apply to an array ``x`` (taken in sorted order and
        returned in the order given): the first point has nothing before
        it to difference from and repeats the second point's value, and a
        zero increment (a gap in ``x`` with no failure) is replaced by the
        previous non-zero one. Where there is no previous non-zero
        increment, e.g. before the first failure, the result is NaN. With
        bounds set (see ``set_support``) it is 0 from ``lower`` to the first
        value and NaN outside the bounds, and the points outside take no
        part in the differences.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which
            the hazard increments will be calculated

        interp : str, optional
            How to evaluate between the estimate's time points: ``"step"``
            (the default, the right-continuous step function), ``"linear"``,
            ``"cubic"`` (a monotone PCHIP curve) or one of the other
            string kinds of :func:`scipy.interpolate.interp1d`
            (``"nearest"``, ``"nearest-up"``, ``"zero"``, ``"slinear"``,
            ``"quadratic"``, ``"previous"``, ``"next"``); any other value
            raises a ``ValueError``. The interpolated forms return NaN
            outside the range of the data, unless the model has bounds
            (see ``set_support``).

        Returns
        -------

        hf : scalar or numpy array
            The increment of the cumulative hazard at each x


        Examples
        --------
        >>> from surpyval import NelsonAalen
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = NelsonAalen.fit(x)
        >>> model.hf([1.5, 2.5, 3.5])
        array([0.25      , 0.25      , 0.33333333])
        """
        _check_interp(interp)
        return self._jumps_within_support(x, interp)[0]

    def _jumps_within_support(
        self, x: npt.ArrayLike, interp: str
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``(hf, df)`` at ``x``, restricted to the support when one is set
        (see :meth:`set_support`)."""
        x = np.atleast_1d(x)
        if self.support is None:
            return self._jumps(x, interp)
        # Only the points within the bounds are differenced (``Hf`` is 0
        # from ``lower`` and carried to ``upper``), and the increment is 0
        # before the first value.
        xf = np.asarray(x, dtype=float)
        lower, upper = self.support
        inside = (xf >= lower) & (xf <= upper)
        hf, df = np.full(xf.shape, np.nan), np.full(xf.shape, np.nan)
        if inside.any():
            hf[inside], df[inside] = self._jumps(xf[inside], interp)
        before = inside & (xf < self.x[0])
        hf[before], df[before] = 0.0, 0.0
        return hf, df

    def _jumps(
        self, x: npt.NDArray, interp: str
    ) -> tuple[npt.NDArray, npt.NDArray]:
        # ``hf`` and ``df`` without the bounds (see ``set_support``): the
        # increment of ``Hf`` and the drop in ``sf`` over the same step,
        # the one the conventions of ``hf`` pick for each point.
        if x.size == 0:
            # Nothing to difference (the first point below needs one).
            return np.empty(0), np.empty(0)
        missing = np.isnan(np.asarray(x, dtype=float))
        if missing.any():
            # A missing time has no value (NaN). The increments of the
            # others are the ones they have without it; the forward fill
            # below would otherwise copy a neighbour's increment into it.
            hf, df = np.full(x.shape, np.nan), np.full(x.shape, np.nan)
            if not missing.all():
                hf[~missing], df[~missing] = self._jumps(x[~missing], interp)
            return hf, df
        idx = np.argsort(x)
        rev = np.argsort(idx)
        x = x[idx]
        if x.size == 1:
            # The pairwise-difference construction below yields a single
            # zero for scalar input (nothing to backfill from), so hf()
            # and df() always returned NaN for scalars (#282). Use the
            # model's own step ladder instead: the discrete hazard
            # increment of the step containing x (forward-filled over
            # zero-increment censoring steps), matching what the array
            # path returns for the same point inside a grid.
            xs = np.atleast_1d(self.x)
            H = np.hstack([[0.0], self.Hf(xs, interp=interp)])
            S = np.hstack([[1.0], self.sf(xs, interp=interp)])
            pos = np.searchsorted(xs, x[0], side="right") - 1
        else:
            H = np.hstack(
                [self.Hf(x[0], interp=interp), self.Hf(x, interp=interp)]
            )
            S = np.hstack(
                [self.sf(x[0], interp=interp), self.sf(x, interp=interp)]
            )
        # Once a Kaplan-Meier estimate reaches zero, H is inf at every
        # later time and inf - inf is NaN: no new increment, which the
        # forward fill below treats like a zero one (the hazard of the
        # step containing x, here the infinite jump to zero).
        with np.errstate(invalid="ignore"):
            dH = np.diff(H)
        # step[i] is the step (from H[step] to H[step + 1]) whose increment
        # point i takes: its own, or the last non-zero one before it; -1
        # where there is none (NaN).
        has_jump = ~np.isnan(dH) & (dH != 0)
        if x.size == 1:
            below = np.flatnonzero(has_jump[: max(pos + 1, 0)])
            step = np.array([below[-1] if below.size else -1])
        else:
            candidate = np.where(has_jump, np.arange(dH.size), -1)
            # The first point has nothing before it to difference from
            # (its dH is 0) and repeats the second.
            candidate[0] = candidate[1]
            step = np.maximum.accumulate(candidate)
        ok = step >= 0
        s = np.where(ok, step, 0)
        hf = np.where(ok, dH[s], np.nan)
        # The drop in sf over that step: the probability the estimate puts
        # there. Finite where hf * sf was not: inf * 0 once a Kaplan-Meier
        # reaches zero (#408).
        df = np.where(ok, S[s] - S[s + 1], np.nan)
        return hf[rev], df[rev]

    @keeps_query_shape
    def df(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        r"""

        The probability the non-parametric estimate puts in each step of
        ``x``: the drop in ``sf`` over the step whose increment ``hf``
        gives, the one from the previous requested point (with the same
        conventions: the first point repeats the second, and a step with
        no failure takes the last one that had a failure before it). Like
        ``hf`` it is a jump size, not a density per unit of time, so it
        depends on how finely ``x`` is spaced; over a step with increment
        :math:`\Delta H` that starts at survival :math:`S` it is
        :math:`S(1 - e^{-\Delta H})`, which for small steps is close to
        :math:`h(x)e^{-H(x)}`.

        It stays finite where the estimate reaches zero: the step a
        Kaplan-Meier estimate takes to zero has an infinite ``hf``, but its
        probability is the survival just before it. (``df`` used to be
        computed as ``hf * exp(-Hf)``, which is ``inf * 0``, NaN, there.)

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the
            density will be calculated

        interp : str, optional
            How to evaluate between the estimate's time points: ``"step"``
            (the default, the right-continuous step function), ``"linear"``,
            ``"cubic"`` (a monotone PCHIP curve) or one of the other
            string kinds of :func:`scipy.interpolate.interp1d`
            (``"nearest"``, ``"nearest-up"``, ``"zero"``, ``"slinear"``,
            ``"quadratic"``, ``"previous"``, ``"next"``); any other value
            raises a ``ValueError``. The interpolated forms return NaN
            outside the range of the data, unless the model has bounds
            (see ``set_support``).

        Returns
        -------

        df : scalar or numpy array
            The probability of failing in the step of ``x`` at each x.

        Examples
        --------
        >>> from surpyval import KaplanMeier, NelsonAalen
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = NelsonAalen.fit(x)
        >>> model.df([1.5, 2.5, 3.5])
        array([0.18110261, 0.18110261, 0.18074761])
        >>> KaplanMeier.fit([1, 2, 3]).df([1.5, 2.5, 3.5])
        array([0.33333333, 0.33333333, 0.33333333])
        """
        _check_interp(interp)
        return self._jumps_within_support(x, interp)[1]

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, interp: str = "step") -> npt.NDArray:
        r"""

        Cumulative hazard with the non-parametric estimates
        from the data. This is calculated from the survival estimate:

        .. math::
            H(x) = -\ln (R(x))

        For the Nelson-Aalen and Fleming-Harrington estimators, which
        report :math:`R = e^{-H}`, this is exactly their summed hazard.
        For the Kaplan-Meier it is infinite once the estimate reaches zero.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the
            function will be calculated.

        interp : str, optional
            How to evaluate between the estimate's time points: ``"step"``
            (the default, the right-continuous step function), ``"linear"``,
            ``"cubic"`` (a monotone PCHIP curve) or one of the other
            string kinds of :func:`scipy.interpolate.interp1d`
            (``"nearest"``, ``"nearest-up"``, ``"zero"``, ``"slinear"``,
            ``"quadratic"``, ``"previous"``, ``"next"``); any other value
            raises a ``ValueError``. The interpolated forms return NaN
            outside the range of the data, unless the model has bounds
            (see ``set_support``).

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard at x

        Examples
        --------
        >>> from surpyval import NelsonAalen
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = NelsonAalen.fit(x)
        >>> model.Hf(2)
        np.float64(0.44999999999999996)
        >>> model.Hf([1., 1.5, 2., 2.5])
        array([0.2 , 0.2 , 0.45, 0.45])
        """
        _check_interp(interp)
        return self._within_support(x, lambda q: self._Hf(q, interp), 0.0)

    def _Hf(self, x: npt.ArrayLike, interp: str) -> npt.NDArray:
        # ``Hf`` without the bounds (see ``set_support``).
        sf = self._sf(x, interp)
        # -log(0) = inf is the documented value once sf reaches zero. 0.0
        # - log(sf), not -log(sf): where sf is 1 (before the first time)
        # the latter is -0.0 (#728).
        with np.errstate(divide="ignore"):
            return 0.0 - np.log(sf)

    @keeps_query_shape
    def cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        interp: str = "step",
        bound_type: str = "log-log",
        dist: str = "z",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""

        Pointwise confidence bounds of the ``on`` function at the
        ``alpha_ci`` level of significance. Can be the upper,
        lower, or two-sided confidence by changing value of ``bound``.
        The bound type can be the plain normal interval or the
        exponential (log(-log) transformed) one, using the normal ('z')
        statistic.

        The variance used is the one appropriate to the estimator with
        which the model was fitted: Greenwood's formula for Kaplan-Meier,
        Aalen's (Poisson) variance for Nelson-Aalen, and the tie-corrected
        variance for Fleming-Harrington. A Turnbull model uses the formula
        of its ``turnbull_estimator`` on the observed counts: a failure at
        a known age counts there, and a unit still running is at risk up to
        the age it was last seen at. A left- or interval-censored unit is
        spread over the pieces it may have failed in, as the estimate has
        it, as though that were known (an approximation; prefer
        ``method='bootstrap'`` there).

        The bounds hold at each ``x`` separately; for a band that holds
        over the whole curve at once use ``band``.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the confidence bounds
            will be calculated
        on : ('sf', 'ff', 'Hf'), optional
            The function on which the confidence bound will be calculated
            ('R' and 'F' are accepted for 'sf' and 'ff'); bounds on the
            density or the hazard rate are not available.
            Defaults to 'sf'. The bounds on 'ff' are one minus those on
            'sf', and those on 'Hf' are minus their logarithm; a two-sided
            result is always ``[lower, upper]`` for the function asked
            about.
        alpha_ci : scalar, optional
            The level of significance at which the bound will be computed.
            Defaults to 0.05.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Compute either the two-sided, upper or lower confidence bound(s).
            Defaults to two-sided. A one-sided bound puts all of
            ``alpha_ci`` on one side, so it equals the corresponding end
            of the two-sided interval at ``2 * alpha_ci``.
        interp : ('step', 'linear', 'cubic'), optional
            How to interpolate the values between observations. Survival
            statistics traditionally uses step functions, but can use
            interpolated values if desired. Defaults to step. Takes the
            values of ``sf``'s ``interp``.
        bound_type : str, optional
            How the interval is formed. Each is a normal (Wald) interval
            built on some scale and mapped back, with :math:`\hat\sigma^2`
            the variance of :math:`\log \hat R` (Greenwood's for the
            Kaplan-Meier) and :math:`z` the normal quantile:

            - 'log-log' (the default): on the log(-log) scale,
              :math:`\hat R^{\exp(\pm z \hat\sigma / \log \hat R)}`;
              R's ``conf.type="log-log"``. Within [0, 1]. (Called
              'exp' until v0.30; that name was removed in v0.31.)
            - 'plain': on the survival itself,
              :math:`\hat R \pm z \hat R \hat\sigma`; R's ``"plain"``
              (called 'normal' until v0.30),
              but not cut to [0, 1], so it can leave it, and it tends to
              undercover in small samples.
            - 'log': on the log scale, :math:`\hat R e^{\pm z
              \hat\sigma}`, the upper bound cut at 1; R's ``"log"``, the
              default of ``survival::survfit``.
            - 'logit': on the log-odds scale, :math:`\operatorname{logit}
              \hat R \pm z \hat\sigma / (1 - \hat R)`; R's ``"logit"``.
            - 'arcsine': on the arcsine-square-root scale,
              :math:`\arcsin\sqrt{\hat R} \pm \tfrac{z}{2} \hat\sigma
              \sqrt{\hat R / (1 - \hat R)}`, kept within
              :math:`[0, \pi/2]`; R's ``"arcsin"``, and the scale of
              ``band``'s default.
            - 'peto': the plain interval with Peto's variance,
              :math:`\hat R \pm z \hat R \sqrt{(1 - \hat R) / Y}`, with
              :math:`Y` the number at risk at the step's time, as R's
              ``km.ci(method="peto")``. Not cut to [0, 1]; not available
              for a weighted fit (Peto's variance counts units).
            - 'rothman': Rothman's (1978) Wilson-type (score) interval for
              a binomial proportion, with the effective sample size
              :math:`n' = \hat R (1 - \hat R) / \widehat{Var}(\hat R)`;
              R's ``km.ci(method="rothman")``. Within [0, 1].

            The transformed intervals ('log-log', 'log', 'logit',
            'arcsine') and 'rothman' cover better than 'plain' and 'peto'
            where the estimate is near 0 or 1 (see Klein and Moeschberger,
            Section 4.3, and Borgan and Liestøl, 1990).
        dist : ('z',), str, optional
            The statistic used for the bounds. Only the normal ('z') is
            supported, which is what the asymptotic theory of the estimator
            justifies. For small-sample or Turnbull bounds use
            ``method='bootstrap'``; for a simultaneous band use ``band``.
        method : ('wald', 'lr', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            normal-approximation interval on the scale ``bound_type`` gives
            (``method`` is the kind of bound, ``bound_type`` the scale of this
            one). ``'lr'`` is the empirical-likelihood (likelihood-ratio)
            interval, the values whose likelihood ratio statistic is within
            the critical value; ``bound_type`` does not apply to it (the
            interval is the same on every scale):

            - Kaplan-Meier: Thomas and Grunkemeier's (1975) interval (Owen
              2001, Section 6.2), the likelihood of the hazard jumps
              maximised subject to :math:`\prod_{t_j \le t} (1 - h_j) =
              s`, against :math:`\chi^2_1`; km.ci's
              ``method="grunkemeier"``. With no censoring it is the binomial
              likelihood ratio interval of the proportion surviving.
            - Nelson-Aalen: Pan and Zhou's (2002) Poisson empirical
              likelihood of the cumulative hazard, :math:`\sum_{t_j \le t}
              h_j = H`, against :math:`\chi^2_1`; emplik's
              ``emplikH1.test`` where no two events are tied and not at a
              last step where every unit at risk fails (emplik counts a tied
              time once, and holds such a jump of 1 out of the constraint).
            - Fleming-Harrington: the same on its tie ladder (``d`` tied
              events with ``r`` at risk as ``d`` steps with ``r``, ``r - 1``,
              ... at risk).
            - Turnbull, for current-status data alone (every row left or
              right censored, no truncation): Banerjee and Wellner's (2001)
              likelihood ratio interval of :math:`F(t)`, against the
              quantiles of their limit :math:`D`, tabled at the levels 0.25,
              0.5, 0.75, 0.8, 0.85, 0.9, 0.95 and 0.99 only (another level is
              refused). It is the interval of the nonparametric maximum
              likelihood estimate's :math:`F(t)` (the isotonic regression),
              computed from the data, not of the curve the model reports
              (``turnbull_estimator`` applied to the EM's counts), which can
              differ from it and so, at a low confidence, fall outside it.
              Below the first inspection time it is ``[1, 1]`` by the rule
              for every estimate (:math:`F` is not identified there). For
              other interval-censored data it is refused, naming
              ``'bootstrap'``; the bootstrap is known to be inconsistent
              for this estimator (Sen and Xu 2015; Sen, Banerjee and
              Woodroofe 2010 for the Grenander estimator, with the same
              cube-root limit), so its bounds are a guide only.

            Before the first event both bounds are 1 (on ``sf``); where the
            Kaplan-Meier estimate is 0 the lower bound is 0. A one-sided
            bound is the end of the two-sided interval at ``2 alpha_ci``. A
            weighted estimate refuses ``'lr'`` (its empirical likelihood is
            not defined), naming ``'wald'``.

            ``'bootstrap'`` is the case bootstrap's percentile interval
            (Efron 1981; Efron and Tibshirani 1993, ch. 13; Akritas 1986
            for the Kaplan-Meier): the units (a row with ``n = k`` is
            ``k`` units) are drawn with replacement ``n_boot`` times, the
            estimate is refitted to each resample with the same estimator
            (and, for a Turnbull estimate, its ``turnbull_estimator``,
            ``tol``, ``max_iter`` and ``turnbull_algorithm``), and the
            bounds at each ``x`` are the ``alpha_ci / 2`` and ``1 -
            alpha_ci / 2`` levels of the refits' survival there, each the
            ``(n_boot + 1) p``-th smallest (Davison and Hinkley 1997,
            section 5.2.2). These are the bounds ``bootstrap_cb`` gave
            (removed in v0.34). The percentile interval respects a
            monotone map (Efron and Tibshirani 1993, section 13.6), so the
            bounds on ``'ff'`` and ``'Hf'`` are those on ``'sf'`` mapped;
            ``bound_type`` and ``dist`` do not apply to it. With
            ``interp='step'`` the refits are read at ``x``; with another
            ``interp`` at the estimate's own times, and the bounds are
            interpolated between them as the other kinds are. A Turnbull
            estimate fitted with weights ``w`` has these bounds alone: the
            weighted case bootstrap, which draws the units by position,
            each with its weight, so a seed gives the same bounds at any
            scale of the weights. For interval- or left-censored data the
            bootstrap of the Turnbull estimate is not consistent (see
            ``'lr'`` above), so its bounds are a guide only. A weighted
            Kaplan-Meier, Nelson-Aalen or Fleming-Harrington estimate
            refuses it (a weighted bootstrap of it is not built), naming
            ``'wald'``, as does a model without its data (``from_xrd``,
            ``fit_from_ecdf``, or ``from_dict`` without
            ``with_data=True``).
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``.
            Defaults to 1000; more give smoother bounds, at a linear cost.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``.
            ``None`` (the default) seeds from numpy's global RNG.

        Returns
        -------

        cb : scalar or numpy array
            The value(s) of the upper, lower, or both confidence bound(s) of
            the selected function at x. For two-sided bounds the result has
            one row per value of x with the columns being the
            ``[lower, upper]`` bounds of the ``on`` function.

        Raises
        ------

        ValueError
            If ``on``, ``bound``, ``bound_type`` or ``dist`` is not one of
            the values listed above, or the model has no variance estimate
            (``fit_from_ecdf``).

        Notes
        -----

        If the last observation is an event (i.e. there is no right
        censoring) the Kaplan-Meier variance is undefined at, and after,
        that point. The bounds there are filled with the last finite
        upper bound and 0 for the lower bound, rather than NaN, so that
        bounds can be drawn up to the last observation. If no value has a
        finite bound (a single exact observation) the upper bound is the
        estimate itself, 0.

        Where the variance is zero (before the first failure) the bounds
        are the estimate, 1. Below the first observed value the step
        estimate is exactly its initial value (``sf`` 1), and so are both
        bounds (``[1, 1]`` on ``sf``, ``[0, 0]`` on ``ff`` and ``Hf``);
        the interpolated forms are NaN there, as their ``sf`` is. Above
        the last observed value the bounds are NaN, with a warning naming
        the values (the step ``sf`` only holds its last value there),
        unless the model has bounds (see ``set_support``): then they are
        the estimate's initial value from ``lower`` to the first value,
        the bounds at the last value carried from there to ``upper``, and
        NaN outside ``[lower, upper]``.

        Examples
        --------
        >>> from surpyval import NelsonAalen
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = NelsonAalen.fit(x)
        >>> model.cb([1., 1.5, 2., 2.5], bound='lower')
        array([0.35485348, 0.35485348, 0.2345113 , 0.2345113 ])
        >>> model.cb([1., 1.5, 2., 2.5])
        array([[0.24175891, 0.97222045],
               [0.24175891, 0.97222045],
               [0.16288538, 0.89441253],
               [0.16288538, 0.89441253]])

        The case bootstrap's percentile bounds, with a seed:

        >>> from surpyval import KaplanMeier
        >>> km = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8],
        ...                      c=[0, 1, 0, 0, 1, 0, 0, 1])
        >>> km.cb([2, 4, 6], method="bootstrap", n_boot=100, random_state=1)
        array([[0.625    , 1.       ],
               [0.1815625, 0.934375 ],
               [0.       , 0.75     ]])

        References
        ----------

        Klein, J. P. and Moeschberger, M. L. (2003), "Survival
        Analysis", 2nd ed., Sections 4.2 and 4.3.

        Borgan, Ø. and Liestøl, K. (1990), "A note on confidence intervals
        and bands for the survival function based on transformations",
        *Scandinavian Journal of Statistics*, 17(1), 35-41.

        Peto, R., Pike, M. C., Armitage, P., et al. (1977), "Design and
        analysis of randomized clinical trials requiring prolonged
        observation of each patient. II. Analysis and examples", *British
        Journal of Cancer*, 35(1), 1-39.

        Rothman, K. J. (1978), "Estimation of confidence limits for the
        cumulative probability of survival in life table analysis",
        *Journal of Chronic Diseases*, 31(8), 557-560.

        Thomas, D. R. and Grunkemeier, G. L. (1975), "Confidence interval
        estimation of survival probabilities for censored data", *Journal
        of the American Statistical Association*, 70(352), 865-871.

        Owen, A. B. (2001), *Empirical Likelihood*, Chapman & Hall/CRC,
        Chapter 6.

        Pan, X.-R. and Zhou, M. (2002), "Empirical likelihood ratio in
        terms of cumulative hazard function for censored data", *Journal
        of Multivariate Analysis*, 80(1), 166-188.

        Banerjee, M. and Wellner, J. A. (2001), "Likelihood ratio tests for
        monotone functions", *The Annals of Statistics*, 29(6), 1699-1731.

        Sen, B., Banerjee, M. and Woodroofe, M. (2010), "Inconsistency of
        bootstrap: the Grenander estimator", *The Annals of Statistics*,
        38(4), 1953-1977.

        Sen, B. and Xu, G. (2015), "Model based bootstrap methods for
        interval censored data", *Computational Statistics & Data
        Analysis*, 81.

        http://reliawiki.org/index.php/Non-Parametric_Life_Data_Analysis

        """
        _check_cb_order(alpha_ci)
        bound_type = self._scale_name("cb", bound_type)
        check_alpha_ci(alpha_ci)
        # The guard used to test ``on in []`` and so never fired: any other
        # ``on`` (e.g. 'hf') fell through to the survival bounds in
        # ``[upper, lower]`` order, i.e. with the lower above the upper.
        check_option(
            "on",
            on,
            _CB_ON,
            "Non-parametric bounds are not available on the density or "
            "the hazard rate ('df', 'hf').",
        )
        _check_bound(bound)
        _check_interp(interp)
        method = self._check_method("cb", method)
        warn_past_tested(alpha_ci, method)
        if method == "bootstrap":
            # bound_type and dist are the Wald interval's; still checked
            check_option("bound_type", bound_type, POINTWISE_BOUND_TYPES)
            check_option("dist", dist, ("z",))
            n_boot = check_n_boot(n_boot)
        # Bounded here too so that 'ff' and 'Hf' start at
        # 0.0, not at -log(1) = -0.0.
        return self._bounds_within_support(
            x,
            lambda q: self._cb(
                q,
                on,
                bound,
                interp,
                alpha_ci,
                bound_type,
                dist,
                method,
                n_boot,
                random_state,
                x,
            ),
            1.0 if on in ("sf", "R") else 0.0,
            interp,
            "cb",
        )

    def _cb(
        self,
        x: npt.ArrayLike,
        on: str,
        bound: str,
        interp: str,
        alpha_ci: float,
        bound_type: str,
        dist: str,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        asked: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        # ``cb`` without the bounds (see ``set_support``); ``asked`` is the
        # times as the caller gave them, not yet moved into the data's
        # range, for the bootstrap's warning.
        with np.errstate(all="ignore"):

            # Reverse for ff and F
            if on in ["ff", "F", "Hf"] and bound == "lower":
                bound = "upper"
            elif on in ["ff", "F", "Hf"] and bound == "upper":
                bound = "lower"

            if method == "bootstrap":
                # The percentile interval respects monotone maps
                # (Efron and Tibshirani 1993, section 13.6), so the
                # bounds on 'ff' and 'Hf' are those on 'sf', mapped.
                cb = self._bootstrap_survival_cb(
                    x,
                    bound,
                    interp,
                    alpha_ci,
                    n_boot,
                    random_state,
                    x if asked is None else asked,
                )
            else:
                cb = self._survival_cb(
                    x,
                    bound=bound,
                    interp=interp,
                    alpha_ci=alpha_ci,
                    bound_type=bound_type,
                    dist=dist,
                    method=method,
                )

            if (on == "ff") or (on == "F"):
                cb = 1.0 - cb

            elif on == "Hf":
                # 0.0 - log: where a bound is 1 (before the first
                # failure), -log(1) is -0.0 (#746).
                cb = 0.0 - np.log(cb)

            elif (on == "sf") or (on == "R"):
                if bound == "two-sided":
                    cb = np.fliplr(cb)

        return cb

    #: Removed in v0.31 (deprecated in v0.30).
    R_cb = RemovedName(
        "call cb(x, on='sf'), which takes the same arguments; its "
        "two-sided columns are [lower, upper], where R_cb's were "
        "[upper, lower]",
        "0.31",
    )

    def _display_name(self) -> str:
        """The estimator's name as a user writes it (``KaplanMeier``)."""
        model = getattr(self, "model", None)
        if isinstance(model, str) and model:
            return model.replace("-", "").replace(" ", "")
        return type(self).__name__.rstrip("_")

    def _scale_name(self, method: str, bound_type: Any) -> Any:
        """``bound_type`` by its name since v0.30 (see ``scale_name``)."""
        from ._scales import scale_name

        return scale_name(f"{self._display_name()}.{method}", bound_type)

    def _survival_cb(
        self,
        x: npt.ArrayLike,
        bound: str = "two-sided",
        interp: str = "step",
        alpha_ci: float = 0.05,
        bound_type: str = "log-log",
        dist: str = "z",
        method: str = "wald",
    ) -> npt.NDArray:
        """The bounds of the survival function, ``[upper, lower]`` when
        two-sided (as ``cb`` reverses them), within the support."""
        check_alpha_ci(alpha_ci)
        _check_bound(bound)
        _check_interp(interp)
        return self._bounds_within_support(
            x,
            lambda q: self._R_cb(
                q, bound, interp, alpha_ci, bound_type, dist, method
            ),
            1.0,
            interp,
            "cb",
        )

    def _R_cb(
        self,
        x: npt.ArrayLike,
        bound: str,
        interp: str,
        alpha_ci: float,
        bound_type: str,
        dist: str,
        method: str = "wald",
        curve: tuple[npt.NDArray, npt.NDArray | None] | None = None,
        given: float | None = None,
    ) -> npt.NDArray:
        # ``R_cb`` without the bounds (see ``set_support``). ``curve`` is
        # the survival and the variance of its log at ``self.x`` to bound
        # in place of the estimate's (``cs_cb``'s window, from ``given``).
        from scipy.stats import norm

        self._refuse_weighted_without_variance("cb")
        lr = method == "lr"

        check_option("bound_type", bound_type, POINTWISE_BOUND_TYPES)
        if bound_type == "peto" and self.weighted:
            raise ValueError(
                "bound_type='peto' is not available for a weighted fit: "
                "Peto's variance, S^2 (1 - S) / Y, counts the units at "
                "risk, Y, and has no weighted form. Use bound_type='log-log' "
                "(or another type), whose variance is the robust one."
            )
        _check_bound(bound)
        check_option(
            "dist",
            dist,
            ("z",),
            "The 't' option (Student-t with the at-risk count as degrees "
            "of freedom) has been removed: it had no asymptotic "
            "justification, was undefined at the last event, and widened "
            "bounds arbitrarily as the risk set shrank. For small-sample or "
            "Turnbull confidence bounds use method='bootstrap', and for a "
            "simultaneous band use `band`.",
        )
        R: npt.NDArray
        var_log: Any
        R, var_log = (
            (self.R, getattr(self, "greenwood", None))
            if curve is None
            else curve
        )
        if not lr and var_log is None:
            raise ValueError(
                "Model has no variance estimate so confidence bounds "
                + "cannot be computed. This occurs for models created "
                + "with 'fit_from_ecdf' since the at risk and death "
                + "counts are unknown."
            )

        confidence = 1.0 - alpha_ci

        with np.errstate(all="ignore"):

            x = np.atleast_1d(x)
            if bound in ["upper", "lower"]:
                stat = norm.ppf(1 - confidence, 0, 1)
                if bound == "upper":
                    stat = -stat
            elif bound == "two-sided":
                stat = norm.ppf((1 - confidence) / 2, 0, 1)
                stat = np.array([-1, 1]).reshape(2, 1) * stat

            if lr:
                # bound_type is the scale of a Wald interval; the
                # likelihood ratio interval is the same on every scale.
                # The step form reads only the steps x falls in.
                steps = None
                if interp == "step":
                    at = np.searchsorted(self.x, x, side="right") - 1
                    steps = np.unique(at[at >= 0])
                R_out = self._lr_survival_bounds(bound, alpha_ci, steps, given)
            else:
                R_out = pointwise_survival_bounds(
                    R,
                    var_log,
                    getattr(self, "r", None),
                    stat,
                    bound_type,
                )

            # Allows for confidence bound to be estimated up to the last value.
            # only used in event that there is no right censoring. When *no*
            # point on the curve has a finite bound (e.g. a single
            # observation), fall back to the point estimate rather than
            # propagating an all-NaN nanmin (#282).
            def _fill_upper(row: npt.NDArray) -> npt.NDArray:
                finite = np.isfinite(row)
                if finite.any():
                    return np.where(finite, row, row[finite].min())
                return np.asarray(R, dtype=float).copy()

            # Where the bounds are defined, before the fill below.
            defined = np.isfinite(R_out)
            if bound == "upper":
                R_out = _fill_upper(R_out)
            elif bound == "lower":
                R_out = np.where(np.isfinite(R_out), R_out, 0)
            else:
                R_out[0, :] = _fill_upper(R_out[0, :])
                R_out[1, :] = np.where(
                    np.isfinite(R_out[1, :]), R_out[1, :], 0
                )

            if interp == "step":
                idx = np.searchsorted(self.x, x, side="right") - 1
                if bound == "two-sided":
                    R_out = R_out[:, idx]
                    R_out = np.where(idx < 0, 1, R_out)
                else:
                    R_out = R_out[idx]
                    R_out = np.where(idx < 0, 1, R_out)

            else:
                unit = lr or bound_type in _UNIT_BOUND_TYPES
                if bound == "two-sided":
                    R_out = np.vstack(
                        [
                            interp_bound(
                                self.x,
                                self.R,
                                R_out[k],
                                defined[k],
                                x,
                                interp,
                                unit,
                            )
                            for k in (0, 1)
                        ]
                    )
                else:
                    R_out = interp_bound(
                        self.x, self.R, R_out, defined, x, interp, unit
                    )

            # A missing x, or one outside the observed values, is NaN (or
            # set by the support): ``R_cb`` only asks within them (see
            # ``_bounds_within_support``).
            if bound == "two-sided":
                R_out = R_out.T

        return R_out

    def random(
        self, size: int, random_state: int | None = None
    ) -> npt.NDArray:
        r"""
        Draws lifetimes from the fitted estimate. Each draw is
        ``qf(u)`` for one uniform ``u`` in (0, 1]: the first step time at
        which the estimated CDF reaches ``u``. So each step time is drawn
        with the probability the estimate puts there (the drop in ``sf``),
        and the draws follow the model's own ``sf`` exactly.

        Where the estimate does not reach zero (the last observation
        censored, say), the probability it leaves beyond its last time,
        ``sf`` there, is not placed anywhere in the data: those draws are
        ``inf``, a lifetime not observed to end within the data. This is
        the convention of a parametric model with a limited failure
        population, whose never-failing units also draw ``inf``.

        Parameters
        ----------

        size : int or tuple of ints
            The number (or shape) of random samples to draw.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for reproducible sampling. ``None`` (the default)
            seeds from numpy's global RNG, so ``np.random.seed`` controls it.
            Matches the ``random_state`` argument of ``cb`` and
            ``band``.

        Returns
        -------

        random : numpy array
            The drawn lifetimes: step times of the estimate, or ``inf``.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8],
        ...                         c=[0, 1, 0, 0, 1, 0, 0, 1])
        >>> round(model.sf(8).item(), 4)
        0.1944
        >>> draws = model.random(10_000, random_state=0)
        >>> float(np.isinf(draws).mean())  # the share left beyond 8
        0.1988
        """
        rng = as_generator(random_state)
        # One uniform per draw, in (0, 1] as qf requires; qf(u) is NaN
        # where the estimated CDF never reaches u, the mass the estimate
        # leaves beyond its last time, which is drawn as inf.
        u = 1.0 - rng.random(size)
        draws = np.asarray(self.qf(np.ravel(u)), dtype=float)
        draws = np.where(np.isnan(draws), np.inf, draws)
        return draws.reshape(np.shape(u))

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        r"""
        Quantile function of the non-parametric estimate. Returns the
        smallest observed value at which the estimated CDF reaches, or
        exceeds, the probability p. A CDF within 1e-9 of p counts as
        reaching it, so that round-off in the estimate does not move the
        quantile a step late: ``qf(ff(x))`` returns ``x`` at the steps.

        Parameters
        ----------

        p : array like or scalar
            The probabilities at which the quantile will be computed, in
            [0, 1].

        Returns
        -------

        q : numpy array
            The value(s) of the quantile at each p. NaN where the
            estimated CDF never reaches p (e.g. due to right censoring).

        Notes
        -----
        ``qf(0)`` is the first time at which the estimate steps, the
        start of its support as for a parametric model. A probability
        outside [0, 1] gives NaN with a warning, as every model's ``qf``
        does (#611; it raised a ``ValueError`` here); NaN gives NaN.

        .. versionchanged:: 0.23
           A probability outside [0, 1] gives NaN with a warning (it
           raised), and ``qf(0)`` is accepted.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = KaplanMeier.fit(x)
        >>> model.qf(0.5)
        np.float64(3.0)
        >>> model.qf([0.1, 0.5, 0.9])
        array([1., 3., 5.])
        """
        p = np.atleast_1d(p).astype(float)
        # NaN where p is outside [0, 1], with one warning, as for the
        # parametric models (#576, #611); it raised.
        p = np.where(warn_outside_unit_interval(p), np.nan, p)
        # F is a product (or exponentiated sum) of ratios, so where it
        # should equal p exactly it carries round-off: the Kaplan-Meier F
        # of 1..30 at 15 is 0.4999999999999999, and a Turnbull ladder is
        # only as exact as its EM tolerance. Comparing exactly put the
        # quantile one step late (median 16, not 15), so that qf(ff(x))
        # skipped x. A step within 1e-9 of p counts as reaching it -- the
        # same tolerance ``_snap`` uses for counts, and above the ~4e-10
        # by which a converged Turnbull ladder differs from the
        # Kaplan-Meier. The floor keeps a p below that tolerance from
        # matching the steps where F is still exactly 0.
        target = np.maximum(p - _QF_TOL, np.finfo(float).tiny)
        idx = np.searchsorted(self.F, target, side="left")
        x_padded = np.hstack([self.x.astype(float), [np.nan]])
        return x_padded[np.minimum(idx, len(self.x))]

    @property
    def median(self) -> float:
        r"""
        The median survival time; the smallest observed value at which
        the estimated CDF reaches, or exceeds, 0.5 (up to round-off, as
        for ``qf``). NaN if the estimate never reaches 0.5 (e.g. due to
        right censoring).

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> KaplanMeier.fit(np.arange(1, 31)).median
        np.float64(15.0)
        """
        return self.qf(0.5)

    @keeps_query_shape
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound_type: str = "log-log",
        dist: str = "z",
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence interval of the quantile at each probability p using
        the Brookmeyer-Crowley method: the interval is the set of times
        at which the pointwise confidence interval of the survival
        function contains 1 - p.

        Parameters
        ----------

        p : array like or scalar
            The probabilities at which the quantile interval will be
            computed, in [0, 1]. Outside it the interval is ``[nan, nan]``,
            with one warning, as ``qf`` gives (#626; it raised).
        alpha_ci : scalar, optional
            The level of significance at which the interval will be
            computed. Defaults to 0.05.
        bound_type : str, optional
            The type of the underlying pointwise survival bounds; any of
            ``cb``'s (default 'log-log').
        dist : ('z',), str, optional
            The statistic used in the underlying survival function
            bounds. Only the normal ('z') is supported.
        bound : ('two-sided', 'lower', 'upper'), str, optional
            The two-sided interval (default), or one one-sided bound at
            ``alpha_ci``: the end of the two-sided interval at
            ``2 alpha_ci``.
        method : ('wald', 'lr', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            Brookmeyer-Crowley interval described above, from the pointwise
            normal-approximation bounds on the survival function. ``'lr'``
            inverts the pointwise empirical-likelihood bounds of
            ``cb(..., method='lr')`` the same way: the times whose
            likelihood ratio interval of the survival function contains
            ``1 - p`` (for a current-status Turnbull estimate, Banerjee and
            Wellner's 2005 interval of the quantile). ``bound_type`` does
            not apply to it. ``'bootstrap'`` is the case bootstrap's
            percentile interval of the quantile (Efron 1981, for the
            Kaplan-Meier median; Efron and Tibshirani 1993, ch. 13): the
            units are drawn with replacement ``n_boot`` times, the
            estimate refitted to each, and the bounds are the
            ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of the
            refits' quantiles, each the ``(n_boot + 1) p``-th smallest. A
            refit whose estimate never reaches ``p`` has quantile ``inf``
            (the infimum of an empty set); an end at ``inf`` is the
            interval open on that side, NaN as for the other kinds.
            ``bound_type`` and ``dist`` do not apply to it. It is refused,
            naming ``'wald'``, by a weighted Kaplan-Meier, Nelson-Aalen or
            Fleming-Harrington estimate and by a model without its data,
            as ``cb``'s is.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000).
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``.

        Returns
        -------

        cb : numpy array
            Array of shape (len(p), 2) with the ``[lower, upper]``
            interval of the quantile for each p (shape ``(len(p),)`` for
            a one-sided bound). The upper limit is NaN where the relevant
            bound of the survival function never crosses 1 - p (i.e. the
            interval is open to the right).

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8],
        ...                         c=[0, 1, 0, 0, 1, 0, 0, 1])
        >>> model.quantile_cb([0.25, 0.5])
        array([[ 1.,  6.],
               [ 1., nan]])

        References
        ----------

        Brookmeyer, R. and Crowley, J. (1982), "A confidence interval for
        the median survival time", Biometrics 38, 29-41.

        Banerjee, M. and Wellner, J. A. (2005), "Confidence intervals for
        current status data", *Scandinavian Journal of Statistics*, 32(3),
        405-424.
        """
        method = self._check_method("quantile_cb", method)
        bound_type = self._scale_name("quantile_cb", bound_type)
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        if bound != "two-sided" and not alpha_ci < 0.5:
            raise ValueError(
                f"A one-sided bound takes alpha_ci below 0.5 (it is an end "
                f"of the two-sided interval at 2 alpha_ci); got {alpha_ci}."
            )
        p = np.atleast_1d(p).astype(float)
        outside = warn_outside_unit_interval(p, "quantile_cb")
        if method == "bootstrap":
            check_option("bound_type", bound_type, POINTWISE_BOUND_TYPES)
            check_option("dist", dist, ("z",))
            n_boot = check_n_boot(n_boot)
            undefined = outside | np.isnan(p)
            if p.size == 0:
                return np.empty((0, 2) if bound == "two-sided" else (0,))
            at = np.where(undefined, 0.5, p)
            fits = self._bootstrap_refits(
                lambda fit: _refit_quantile(fit, at), n_boot, random_state
            )
            fits.warn(likelihood=False, advice="treat the bounds as rough")
            draws = fits.values.reshape(-1, p.size)
            got = np.asarray(
                percentile_interval(draws, alpha_ci, bound), dtype=float
            )
            # An end at inf (the refits beyond it never reach p) is the
            # interval open on that side: NaN, as the other kinds give.
            got = np.where(np.isinf(got), np.nan, got)
            mask = undefined[:, None] if bound == "two-sided" else undefined
            return np.where(mask, np.nan, got)

        bounds = self.cb(
            self.x,
            on="sf",
            bound="two-sided",
            alpha_ci=alpha_ci if bound == "two-sided" else 2 * alpha_ci,
            bound_type=bound_type,
            dist=dist,
            method=method,
        )
        out = quantiles_of_bounds(
            self.x, bounds[:, 0], bounds[:, 1], np.where(outside, np.nan, p)
        )
        if bound == "two-sided":
            return out
        return out[:, 0] if bound == "lower" else out[:, 1]

    def median_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray | float:
        r"""
        Confidence interval of the median survival time, :attr:`median`:
        :meth:`quantile_cb` at ``p = 0.5``.

        In words: the interval holds every time at which the survival
        curve's own pointwise confidence interval still contains 50%.
        It starts where the lower survival bound first falls to 0.5 and
        ends where the upper survival bound first falls below it
        (Brookmeyer and Crowley 1982), so it needs no estimate of the
        density at the median, and it is not symmetric about it.

        Parameters
        ----------

        alpha_ci : scalar, optional
            The level of significance. Defaults to 0.05 (a 95% interval).
        bound : ('two-sided', 'lower', 'upper'), str, optional
            The two-sided interval (default), or one one-sided bound.
        bound_type : str, optional
            The scale of the pointwise survival bounds, any of
            :meth:`cb`'s; the default ``'log-log'`` is R's
            ``conf.type = "log-log"``, ``'log'`` R's default.
        method : ('wald', 'lr', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            Brookmeyer-Crowley interval of :meth:`quantile_cb`; ``'lr'`` its
            empirical-likelihood form; ``'bootstrap'`` the percentile
            interval of the refits' medians (see :meth:`quantile_cb`).
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000).
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``.

        Returns
        -------

        cb : numpy array or scalar
            The ``[lower, upper]`` interval, or the one bound asked for.
            The upper end is NaN where the upper survival bound never
            falls below 0.5 in the data (the interval is open to the
            right: R's ``survfit`` prints ``NA`` there); the median itself
            is NaN where the estimate never reaches 0.5.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit(
        ...     [5, 5, 8, 8, 9, 12, 13, 13, 16, 18, 23, 23, 27, 28, 30, 31,
        ...      33, 34, 43, 45, 45, 48, 161],
        ...     c=[0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
        ...        1, 0, 0, 1],
        ... )
        >>> model.median
        np.float64(27.0)
        >>> model.median_cb()
        array([13., 34.])
        >>> model.median_cb(bound_type="log")
        array([18., 45.])

        References
        ----------

        Brookmeyer, R. and Crowley, J. (1982), "A confidence interval for
        the median survival time", Biometrics 38, 29-41.
        """
        check_alpha_ci(alpha_ci)
        method = self._check_method("median_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        out = self.quantile_cb(
            0.5,
            alpha_ci=alpha_ci,
            bound_type=bound_type,
            bound=bound,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )
        out = np.asarray(out, dtype=float)
        return out if bound == "two-sided" else float(np.ravel(out)[0])

    def _survival_past_data(self, tau: float) -> float | None:
        """The survival estimate at the largest observed time when ``tau``
        is past it and the estimate there is above zero, so the area to
        ``tau`` is not estimable; None when the area is (``tau`` within
        the data, or the curve already at zero)."""
        last = float(np.max(self.x))
        if not tau > last:
            return None
        s_last = float(np.ravel(self.sf(last))[-1])
        return s_last if s_last > 0 else None

    def _warn_restricted_default(self, call: str, what: str = "mean") -> None:
        """Warn that ``call`` (``mean()``, ``mean_cb()`` or ``mrl(x)``,
        whose value is the restricted ``what``),
        given no ``tau``, stopped at the largest observed time while
        units were still at risk after it (the estimate there above
        zero): its value is restricted to the data, not the mean life,
        which the data do not identify.

        With the at-risk counts known, it is units left at risk after the
        last time that count, not the estimate: a Nelson-Aalen or
        Fleming-Harrington curve stays above zero when every unit has
        failed, and its area to the last failure leaves nothing out that
        the data could tell."""
        import warnings

        from surpyval.utils.warnings import caller_stacklevel

        last = float(np.max(self.x))
        s_last = float(np.ravel(self.sf(last))[-1])
        if not s_last > 0:
            return
        r = getattr(self, "r", None)
        d = getattr(self, "d", None)
        if r is not None and d is not None and np.size(r):
            r_arr = np.asarray(r, dtype=float)
            left = float(r_arr[-1] - np.asarray(d, dtype=float)[-1])
            if not left > 1e-9 * float(np.max(r_arr)):
                return
        warnings.warn(
            "{} is the restricted {} up to the largest observed time, "
            "{:g}: the survival estimate there is still {:.4g}, so {:.3g}% "
            "of the probability lies past the data, where the estimate is "
            "not defined, and the unrestricted {} is not identified. Pass "
            "tau to state the horizon (rmst(tau) gives the restricted mean "
            "with its bounds), or fit a parametric model (for example "
            "Weibull.fit) for the unrestricted one.".format(
                call, what, last, s_last, 100 * s_last, what
            ),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def mean(self, tau: float | None = None) -> float:
        r"""
        The (restricted) mean survival time: the area under the
        estimated survival function from 0 to tau.

        If the survival function reaches zero this is the mean of the
        estimated distribution. With right censoring the survival
        function does not reach zero and the unrestricted mean is
        undefined; the restricted mean up to tau (defaulting to the
        largest observed value) is reported instead, which is the
        standard restricted mean survival time (RMST), as R's
        ``survfit`` reports it. With ``tau`` left out, it warns then,
        giving the survival estimate at the largest observed time (the
        probability past the data that the area leaves out): pass ``tau``
        to ask for the restricted mean, or fit a parametric model for the
        mean life.

        Parameters
        ----------

        tau : scalar, optional
            The horizon up to which the survival function is
            integrated; must be non-negative. Defaults to the largest
            observed value, with a warning where the estimate there is
            above zero. A tau beyond the last observation is refused
            while the survival estimate there is above zero: the area past
            it is not estimable. Where the estimate has reached zero the
            area stops growing, and any tau is accepted.

        Returns
        -------

        mean : float
            The restricted mean survival time.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> model = KaplanMeier.fit(x)
        >>> model.mean()
        3.0000000000000004

        With seven of ten units still running at 1500, the estimate stops
        at 0.7 there. The area to 1500 is the restricted mean, asked for
        by its horizon; ``mean()`` without one gives the same number and
        warns that it is not the mean life:

        >>> running = KaplanMeier.fit(
        ...     [500, 800, 1200] + [1500] * 7, c=[0, 0, 0] + [1] * 7
        ... )
        >>> running.mean(tau=1500)
        1300.0
        """
        if np.min(self.x) < 0:
            raise ValueError(
                "Mean survival time requires non-negative observations"
            )
        if tau is None:
            self._warn_restricted_default("mean()")
            tau = np.max(self.x)
        # A negative horizon used to come back as the (negative) width of
        # [0, tau], i.e. mean(tau=-1) was -1.
        if not tau >= 0:
            raise ValueError(f"'tau' must be a non-negative number; got {tau}")
        # Holding the curve at its last value out to tau made the RMST
        # whatever tau was (mean(tau=1e6) of data running to 120 was in
        # the tens of thousands), as rmst_diff's two groups did.
        s_last = self._survival_past_data(tau)
        if s_last is not None:
            last = float(np.max(self.x))
            raise ValueError(
                "tau = {:g} is past the largest observed time, {:g}, where "
                "the survival estimate is still {:.3g}: the RMST beyond it "
                "is not estimable (holding the curve at its last value "
                "makes it whatever tau is). Use a tau at or below {:g}, or "
                "leave tau out for it.".format(tau, last, s_last, last)
            )

        xs = self.x[self.x < tau].astype(float)
        times = np.hstack([[0.0], xs, [tau]])
        surv = np.hstack([[1.0], self.R[: xs.size]])
        return float(np.sum(np.diff(times) * surv))

    def _check_bootstrap_tau(self, name: str, tau: float | None) -> None:
        """Refuse the bootstrap of the restricted mean to ``tau`` unless
        ``tau`` is strictly inside the data (the maintainer's ruling, 11
        Dec 2026): at or past the largest time, every resample that does
        not draw the units at the end has no restricted mean to ``tau``
        (as ``mean`` refuses it), a large share of them."""
        last = float(np.max(self.x))
        if tau is not None and tau < last:
            return
        got = (
            "no tau (the default is the largest time)"
            if tau is None
            else (f"tau = {tau:g}")
        )
        raise ValueError(
            f"The bootstrap bound of {name} needs 'tau' strictly inside "
            f"the data, below the largest time {last:g}; got {got}. A "
            "resample "
            "that does not draw the units at the end of the data has no "
            "restricted mean to such a tau, so the bootstrap is not "
            f"defined there. Pass a tau below {last:g} (as survRM2 "
            "requires of its tau); method='wald' (and, for a Kaplan-Meier "
            "estimate, method='lr') takes tau up to the largest time."
        )

    def mean_cb(
        self,
        tau: float | None = None,
        alpha_ci: float = 0.05,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Two-sided confidence interval of the (restricted) mean survival
        time, using the normal approximation with the standard variance
        estimate:

        .. math::
            \widehat{Var}(\hat{\mu}) = \sum_{i: x_i \leq \tau}
                A_i^2 v_i

        where :math:`A_i` is the area under the survival function from
        :math:`x_i` to :math:`\tau` and :math:`v_i` is the variance
        increment of the cumulative hazard at :math:`x_i` (e.g. the
        Greenwood increment for the Kaplan-Meier estimator).

        Parameters
        ----------

        tau : scalar, optional
            The horizon up to which the survival function is
            integrated. Defaults to the largest observed value (with a
            warning, as ``mean`` gives, where the estimate there is above
            zero); a tau past it is refused as ``mean`` refuses it.
        alpha_ci : scalar, optional
            The level of significance at which the interval will be
            computed. Defaults to 0.05.
        method : ('wald', 'lr', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            delta-method (normal-approximation) interval described above.
            ``'lr'``, for a Kaplan-Meier estimate of right-censored data
            with no truncation or weights (fitted here, with its data), is
            the empirical likelihood interval: the values :math:`\theta` of
            :math:`\int_0^\infty \min(t, \tau)\, dF(t)` whose censored-data
            empirical likelihood ratio :math:`-2 \log R(\theta)` is at most
            the chi-squared (1) quantile. :math:`R(\theta)` is the
            likelihood :math:`\prod dF(t_i)^{d_i} S(t_i)^{c_i}`, maximised
            over the distributions on the event times whose restricted mean
            is :math:`\theta`, over its maximum, the Kaplan-Meier (emplik's
            ``el.cen.EM2``). Its chi-squared (1) limit is Zhou's Theorem 1
            ("A Wilks theorem for the censored empirical likelihood of
            several means", University of Kentucky technical note, undated,
            ms.uky.edu/~mai/research/Note3.1.pdf), which assumes, as the
            Wald interval does, that the Kaplan-Meier mean's asymptotic
            variance is finite (Akritas' 2000 condition, :math:`\int g^2 /
            (1 - G)\, dF < \infty`, with :math:`g(t) = t` for the mean of a
            curve that reaches 0). Units censored after the last event are
            the mass past it, at :math:`g = \tau`, as emplik takes the
            largest observation to be an event. Where the statistic stays
            below the critical value to the end of the values the data can
            give, that end is the bound, with a warning. Another estimate
            refuses ``'lr'``, with a ``ValueError`` that says what to use
            instead.
            ``'bootstrap'`` is the case bootstrap's percentile interval of
            the restricted mean (Efron and Tibshirani 1993, ch. 13): the
            units are drawn with replacement ``n_boot`` times, the
            estimate refitted to each, and the bounds are the
            ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of the
            refits' areas to ``tau``. A resample whose data end before
            ``tau`` with its estimate above 0 has no area to ``tau`` (as
            ``mean`` refuses it); so ``tau`` must be strictly inside the
            data, below the largest time (as survRM2 requires; the default,
            the largest time, is refused, naming a ``tau`` to pass). A
            resample that still ends before ``tau`` with its estimate
            above 0 is left out, counted in a ``BootstrapRefitWarning``,
            and the bounds are those of the resamples that reach ``tau``.
            It is refused,
            naming ``'wald'``, by a weighted Kaplan-Meier, Nelson-Aalen or
            Fleming-Harrington estimate and by a model without its data.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000).
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``.

        Returns
        -------

        cb : numpy array
            The ``[lower, upper]`` interval of the (restricted) mean.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8],
        ...                         c=[0, 1, 0, 0, 1, 0, 0, 1])
        >>> model.mean_cb(tau=6)
        array([3.36776153, 5.92390514])
        """
        method = self._check_method("mean_cb", method, lr="mean")
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method == "bootstrap":
            self._check_bootstrap_tau("mean_cb", tau)
        if tau is None:
            # warned here, as mean() warns: rmst() names its horizon
            self._warn_restricted_default("mean_cb()")
            tau = float(np.max(self.x))
        r = self.rmst(
            tau=tau,
            alpha_ci=alpha_ci,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
        )
        return np.array([r["lower"], r["upper"]])

    def _rmst_variance(self, tau: float) -> float:
        r"""Variance of the restricted mean survival time up to ``tau``:

        .. math::
            \widehat{Var}(\hat{\mu}) = \sum_{i: x_i \leq \tau} A_i^2 v_i

        where :math:`A_i` is the area under the survival curve from
        :math:`x_i` to :math:`\tau` and :math:`v_i` the variance increment
        of the cumulative hazard (the Greenwood increment for Kaplan-Meier).
        """
        self._refuse_weighted_without_variance("The bounds of rmst and mean")
        if getattr(self, "greenwood", None) is None:
            raise ValueError(
                "Model has no variance estimate so confidence bounds "
                + "cannot be computed. This occurs for models created "
                + "with 'fit_from_ecdf' since the at risk and death "
                + "counts are unknown."
            )
        if self.weighted:
            return self._weighted_rmst_variance(tau)
        # Area under the survival curve from each observation to tau
        xs = self.x.astype(float)
        upper_t = np.minimum(np.hstack([xs[1:], [np.inf]]), tau)
        widths = np.clip(upper_t - np.minimum(xs, tau), 0, None)
        seg_area = widths * self.R
        # A[i] is the area from x[i] to tau
        A = np.cumsum(seg_area[::-1])[::-1]

        v = np.diff(np.hstack([[0.0], self.greenwood]))
        with np.errstate(all="ignore"):
            terms = np.where(A > 0, A**2 * v, 0.0)
        return float(np.sum(terms))

    def _weighted_rmst_variance(self, tau: float) -> float:
        """The robust variance of the restricted mean of a weighted fit,
        from each unit's influence on it (``_weighted``); it needs the
        data the model was fitted to."""
        from surpyval.univariate.nonparametric._weighted import (
            WeightedLadder,
        )

        data = getattr(self, "data", None) or {}
        if data.get("w") is None:
            raise ValueError(
                "The robust variance of the restricted mean of a weighted "
                "fit needs the data it was fitted to, which this restored "
                "model does not hold: save it with to_dict(with_data=True), "
                "or refit it."
            )
        ladder = WeightedLadder(
            data["x"], data["c"], data["n"], data["t"], data["w"]
        )
        R = np.exp(np.cumsum(ladder.log_sf_increments(self.model)))
        return ladder.area_variance(self.model, R, tau)

    def rmst(
        self,
        tau: float | None = None,
        alpha_ci: float = 0.05,
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> dict:
        r"""
        Restricted mean survival time up to ``tau`` with inference.

        Returns the RMST (area under the survival curve to ``tau``, as
        ``mean(tau)``), its standard error, and the two-sided normal
        confidence interval ``rmst +- z se``. The variance is

        .. math::
            \widehat{Var}(\hat{\mu}) = \sum_{i: x_i \leq \tau} A_i^2 v_i

        with :math:`A_i` the area under the curve from :math:`x_i` to
        :math:`\tau` and :math:`v_i` the increment of the estimator's
        variance of the cumulative hazard at :math:`x_i` (Greenwood's for
        the Kaplan-Meier). For a Turnbull model with left or interval
        censoring those increments spread each such unit over the pieces it
        may have failed in, as the estimate has it, so the standard error
        is approximate.

        Parameters
        ----------
        tau : scalar, optional
            Integration horizon; defaults to the largest observed value. A
            ``tau`` beyond it is refused while the survival estimate there
            is above zero, as ``mean`` refuses it.
        alpha_ci : scalar, optional
            Significance level for the interval (default 0.05).
        method : ('wald', 'lr', 'bootstrap'), str, optional
            The kind of bound. ``'wald'`` (the default) is the
            delta-method (normal-approximation) interval described above.
            ``'lr'``, for a Kaplan-Meier estimate of right-censored data
            with no truncation or weights (fitted here, with its data), is
            the empirical likelihood interval: the values :math:`\theta` of
            :math:`\int_0^\infty \min(t, \tau)\, dF(t)` whose censored-data
            empirical likelihood ratio :math:`-2 \log R(\theta)` is at most
            the chi-squared (1) quantile. :math:`R(\theta)` is the
            likelihood :math:`\prod dF(t_i)^{d_i} S(t_i)^{c_i}`, maximised
            over the distributions on the event times whose restricted mean
            is :math:`\theta`, over its maximum, the Kaplan-Meier (emplik's
            ``el.cen.EM2``). Its chi-squared (1) limit is Zhou's Theorem 1
            ("A Wilks theorem for the censored empirical likelihood of
            several means", University of Kentucky technical note, undated,
            ms.uky.edu/~mai/research/Note3.1.pdf), which assumes, as the
            Wald interval does, that the Kaplan-Meier mean's asymptotic
            variance is finite (Akritas' 2000 condition, :math:`\int g^2 /
            (1 - G)\, dF < \infty`, with :math:`g(t) = t` for the mean of a
            curve that reaches 0). Units censored after the last event are
            the mass past it, at :math:`g = \tau`, as emplik takes the
            largest observation to be an event. Where the statistic stays
            below the critical value to the end of the values the data can
            give, that end is the bound, with a warning. Another estimate
            refuses ``'lr'``, with a ``ValueError`` that says what to use
            instead.
            ``'bootstrap'`` is the case bootstrap's percentile interval of
            the restricted mean (Efron and Tibshirani 1993, ch. 13): the
            units are drawn with replacement ``n_boot`` times, the
            estimate refitted to each, and the bounds are the
            ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels of the
            refits' areas to ``tau``. A resample whose data end before
            ``tau`` with its estimate above 0 has no area to ``tau`` (as
            ``mean`` refuses it); so ``tau`` must be strictly inside the
            data, below the largest time (as survRM2 requires; the default,
            the largest time, is refused, naming a ``tau`` to pass). A
            resample that still ends before ``tau`` with its estimate
            above 0 is left out, counted in a ``BootstrapRefitWarning``,
            and the bounds are those of the resamples that reach ``tau``.
            It is refused,
            naming ``'wald'``, by a weighted Kaplan-Meier, Nelson-Aalen or
            Fleming-Harrington estimate and by a model without its data.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000).
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``.

        Returns
        -------
        dict
            ``{"rmst", "se", "lower", "upper", "tau"}``. With
            ``method='bootstrap'``, ``se`` is the bootstrap standard error,
            the refits' standard deviation (Efron and Tibshirani 1993,
            ch. 6).

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8],
        ...                         c=[0, 1, 0, 0, 1, 0, 0, 1])
        >>> res = model.rmst(tau=6)
        >>> print(round(res["rmst"], 4), round(res["se"], 4))
        4.6458 0.6521

        See Also
        --------
        surpyval.rmst_diff : compare the RMST of two groups.
        """
        method = self._check_method("rmst", method, lr="mean")
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        from scipy.stats import norm

        if method == "bootstrap":
            self._check_bootstrap_tau("rmst", tau)
        if tau is None:
            tau = float(np.max(self.x))
        mu = self.mean(tau=tau)
        if method == "bootstrap":
            n_boot = check_n_boot(n_boot)
            t = float(tau)
            fits = self._bootstrap_refits(
                lambda fit: _refit_area(fit, t), n_boot, random_state
            )
            fits.warn(likelihood=False, advice="treat the bounds as rough")
            areas = fits.values.reshape(-1)
            short = int(np.isnan(areas).sum())
            if past_half([short], areas.size)[0]:
                # Past half the kept refits, the bound is refused: the
                # engine's rule (#1752), with the residual rule below it.
                lr = (
                    ""
                    if self._mean_lr_unavailable("rmst")
                    else (" or method='lr'")
                )
                warn_past_half(
                    [short],
                    areas.size,
                    1,
                    f"a smaller tau, or method='wald'{lr}",
                    f"the restricted mean to tau = {t:g}",
                )
                return {
                    "rmst": mu,
                    "se": np.nan,
                    "lower": np.nan,
                    "upper": np.nan,
                    "tau": t,
                }
            if short:
                # A resample whose data end before tau, with its estimate
                # above 0 there, has no restricted mean to tau (as mean()
                # refuses it): left out and counted (the maintainer's
                # residual rule, 11 Dec 2026).
                from surpyval.utils.no_maximum import BootstrapRefitWarning

                warnings.warn(
                    BootstrapRefitWarning(
                        f"{short} of the {areas.size} bootstrap resamples "
                        f"end before tau = {t:g} with their estimate above "
                        "0, where the restricted mean to tau is not "
                        "estimable; they are left out, so the bounds are "
                        f"from the other {areas.size - short}, which reach "
                        "tau. Use a smaller tau to leave fewer out.",
                        n_boot=n_boot,
                        failed=short,
                    ),
                    stacklevel=caller_stacklevel(),
                )
            draws = areas[~np.isnan(areas)]
            lower, upper = percentile_interval(draws, alpha_ci)
            se = float(np.std(draws, ddof=1)) if draws.size >= 2 else np.nan
            return {
                "rmst": mu,
                "se": se,
                "lower": float(lower),
                "upper": float(upper),
                "tau": t,
            }
        se = float(np.sqrt(self._rmst_variance(tau)))
        if method == "lr":
            lower, upper = self._rmst_lr(float(tau), alpha_ci)
        else:
            z = norm.ppf(1 - alpha_ci / 2)
            lower, upper = mu - z * se, mu + z * se
        return {
            "rmst": mu,
            "se": se,
            "lower": lower,
            "upper": upper,
            "tau": float(tau),
        }

    def cs(
        self, x: npt.ArrayLike, given: npt.ArrayLike, interp: str = "step"
    ) -> npt.NDArray:
        r"""
        The conditional survival: the estimated probability that a unit
        that has survived to ``given`` survives a further ``x``,

        .. math::
            \hat S(x \mid given) = \frac{\hat S(x + given)}{\hat S(given)},

        as the parametric models' ``cs``. It is the estimate read from the
        units still at risk after ``given``: for the Kaplan-Meier, the
        product of the factors :math:`1 - d_i / r_i` over the failures in
        :math:`(given, given + x]`.

        Parameters
        ----------
        x : array like or scalar
            The further durations.
        given : array like or scalar
            The age (or ages) already survived; broadcast against ``x``.
        interp : ('step', 'linear', 'cubic'), optional
            As for :meth:`sf`. Defaults to 'step'.

        Returns
        -------
        cs : scalar or numpy array
            The conditional survival, shaped as ``x`` and ``given``
            broadcast together: ``nan`` where the estimate at ``given`` is
            0 (no unit is known to survive that long). Past the data, as
            :meth:`sf` there: with ``interp='step'`` (the default) the
            estimate holds its last value, and with ``'linear'`` or
            ``'cubic'`` it is ``nan`` where ``given + x`` is past the data.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8])
        >>> model.cs([0, 1, 2], 4)
        array([1.  , 0.75, 0.5 ])

        Past the last observation the step estimate holds its last value
        (here the last two units are censored, at 7 and 8), so surviving a
        further 20 is as likely as surviving a further 1; the interpolated
        forms give ``nan`` there:

        >>> censored = KaplanMeier.fit(
        ...     [1, 2, 3, 4, 5, 6, 7, 8], c=[0, 0, 0, 0, 0, 0, 1, 1]
        ... )
        >>> censored.cs([1, 20], 5)
        array([0.66666667, 0.66666667])
        >>> float(censored.cs(20, 5, interp="linear"))
        nan

        The median remaining life of a unit aged 4, the further time by
        which half the units still running at 4 have failed:

        >>> float(model.qf(1 - 0.5 * model.sf(4))) - 4
        2.0
        """
        _check_interp(interp)
        x_arr = np.asarray(x, dtype=float)
        g_arr = np.asarray(given, dtype=float)
        x_b, g_b = np.broadcast_arrays(x_arr, g_arr)
        scalar = x_b.ndim == 0
        flat_x = np.atleast_1d(x_b).ravel()
        flat_g = np.atleast_1d(g_b).ravel()
        num = np.asarray(self.sf(flat_x + flat_g, interp=interp), dtype=float)
        den = np.asarray(self.sf(flat_g, interp=interp), dtype=float)
        with np.errstate(all="ignore"):
            out = np.where(den > 0, num / den, np.nan)
        out = out.reshape(np.shape(x_b))
        return out[()] if scalar else out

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
        bound_type: str = "log-log",
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the conditional survival :meth:`cs`, or on
        the chance of failing in the next window: for a unit that has
        survived to ``given``, the chance it survives (``on="sf"``) or
        fails (``on="ff"``) within a further ``x``.

        The conditional survival is the estimate read from the units still
        at risk after ``given``,

        .. math::
            \hat S(x \mid given) = \frac{\hat S(given + x)}{\hat S(given)}
            = e^{-\Delta \hat H}, \qquad
            \Delta \hat H = \hat H(given + x) - \hat H(given),

        and its bounds are those :meth:`cb` gives for that estimate: at
        ``given`` before the first failure they are :meth:`cb`'s at
        ``x``.

        Parameters
        ----------

        x : array like or scalar
            The window lengths, at or above 0.
        given : array like or scalar
            The ages already survived, broadcast against ``x``.
        alpha_ci : scalar, optional
            The level of significance. Defaults to 0.05.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis. A
            one-sided bound is the end of the two-sided interval at
            ``2 * alpha_ci``.
        on : ('sf', 'ff', 'Hf'), str, optional
            ``'sf'`` (the default) bounds the conditional survival,
            ``'ff'`` the conditional failure probability ``1 - cs``,
            ``'Hf'`` the cumulative hazard over the window,
            :math:`\Delta H`. The bounds on ``'ff'`` are one minus those
            on ``'sf'``, and those on ``'Hf'`` minus their logarithm.
        method : ('wald', 'lr', 'bootstrap'), str, optional
            ``'wald'`` (the default) is :meth:`cb`'s normal interval on
            the scale ``bound_type`` gives, with the variance of
            :math:`\log \hat S(x \mid given)` the window's own: the terms
            of the estimator's variance over the failures in
            :math:`(given, given + x]` (the increments are independent),

            - Kaplan-Meier: Greenwood's sum over the window,
              :math:`\sum d_i / (r_i (r_i - d_i))` (Greenwood 1926;
              Kalbfleisch and Prentice 2002, section 1.4; Klein and
              Moeschberger 2003, section 4.2), which is Greenwood's
              variance of the Kaplan-Meier estimate of the units at risk
              after ``given``;
            - Nelson-Aalen: Aalen's :math:`\sum d_i / r_i^2` over the
              window (Aalen 1978);
            - Fleming-Harrington: its tie-corrected variance over the
              window;
            - a weighted estimate: the robust (infinitesimal jackknife)
              variance of the window's increment, :math:`\sum_i w_i^2
              (U_i(given + x) - U_i(given))^2`, with :math:`U_i` the
              influence of unit :math:`i` on :math:`\log \hat S` that
              ``cb``'s robust variance uses, and the counts of the failures
              in the window that it sets aside (:doc:`/Weighted Data`).

            A Turnbull estimate refuses it: on interval-censored data the
            numbers at risk and of events are the EM's fractional masses,
            not counts of units, and a Greenwood-type sum over them is not
            the variance of the window's increment; it names
            ``'bootstrap'``.

            ``'bootstrap'`` is the case bootstrap of :meth:`cs`, on the
            refits of ``cb(method='bootstrap')`` (see there; the same
            units drawn, the same estimator refitted): the percentile
            interval of the refits' conditional survival, mapped to
            ``'ff'`` and ``'Hf'``. A refit with no unit surviving to
            ``given`` has no conditional survival there and is left out;
            past half of the refits the bound is ``nan``, with a warning.
            For a Turnbull estimate of interval- or left-censored data the
            bootstrap is known to be inconsistent (Sen and Xu 2015; Sen,
            Banerjee and Woodroofe 2010), so its bounds are a guide only.
            A weighted Kaplan-Meier, Nelson-Aalen or Fleming-Harrington
            estimate refuses it, as ``cb`` does.

            ``'lr'`` is the empirical-likelihood interval of
            ``cb(method='lr')`` (Thomas and Grunkemeier 1975; Pan and Zhou
            2002) over the window alone: the likelihood is a product over
            the failure times, and those up to ``given`` do not bear on the
            survival from there on. With no censoring it is the binomial
            likelihood-ratio interval of the units alive at ``given`` that
            outlive the window. A Turnbull estimate refuses it (the
            statistic's limit is known at one inspection time, not for a
            ratio), as does a weighted estimate.
        n_boot : int, optional
            The number of bootstrap refits, with ``method='bootstrap'``.
            Defaults to 1000.
        random_state : int or numpy.random.Generator, optional
            The seed of the bootstrap's resamples.
        bound_type : str, optional
            The scale of the Wald interval, as :meth:`cb`'s (the default
            'log-log'); it does not apply to the bootstrap.

        Returns
        -------

        cb : scalar or numpy array
            The bound(s), shaped as the broadcast of ``x`` and ``given``,
            with ``[lower, upper]`` on a last axis of 2 when two-sided.
            A window with no failure in it gives the estimate itself (1 on
            ``'sf'``); where :meth:`cs` is ``nan`` (the estimate at
            ``given`` is 0), so is the bound. Where the window reaches a
            time at which every unit at risk fails (the Kaplan-Meier's
            variance is undefined), the bounds are filled as :meth:`cb`
            fills them; past the last observed value they are ``nan``, with
            a warning, unless the model has a support (``set_support``),
            as :meth:`cb`'s are. The step estimate only (``cs``'s default
            ``interp``).

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit(
        ...     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        ...     c=[0, 1, 0, 0, 1, 0, 0, 1, 0, 1],
        ... )

        The chance a unit aged 3 survives a further 3, and its bounds;
        and the chance it fails in that window:

        >>> round(float(model.cs(3, 3)), 4)
        0.6857
        >>> model.cs_cb(3, 3).round(4)
        array([0.2128, 0.9121])
        >>> model.cs_cb(3, 3, on="ff").round(4)
        array([0.0879, 0.7872])
        >>> model.cs_cb(3, 3, method="lr").round(4)
        array([0.2991, 0.9401])

        Before the first failure the bounds are ``cb``'s:

        >>> model.cs_cb(4, 0.5).round(4)
        array([0.2906, 0.8825])
        >>> model.cb(4.5).round(4)
        array([0.2906, 0.8825])

        The case bootstrap, seeded:

        >>> model.cs_cb(3, 3, method="bootstrap", random_state=1).round(4)
        array([0.2192, 1.    ])

        References
        ----------

        Greenwood, M. (1926), "The natural duration of cancer", *Reports
        on Public Health and Medical Subjects*, 33, 1-26.

        Aalen, O. (1978), "Nonparametric inference for a family of counting
        processes", *The Annals of Statistics*, 6(4), 701-726.

        Kalbfleisch, J. D. and Prentice, R. L. (2002), *The Statistical
        Analysis of Failure Time Data*, 2nd ed., Section 1.4.

        Klein, J. P. and Moeschberger, M. L. (2003), *Survival Analysis*,
        2nd ed., Sections 4.2 and 4.3.
        """
        _check_cb_order(alpha_ci)
        check_alpha_ci(alpha_ci)
        _check_bound(bound)
        check_option("on", on, ("sf", "ff", "Hf"))
        bound_type = self._scale_name("cs_cb", bound_type)
        check_option("bound_type", bound_type, POINTWISE_BOUND_TYPES)
        method = self._check_cs_method(method)
        warn_past_tested(alpha_ci, method)
        if method == "bootstrap":
            n_boot = check_n_boot(n_boot)
        xs, gs = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(given, dtype=float)
        )
        shape = xs.shape
        xs, gs = xs.reshape(-1), gs.reshape(-1)
        if np.any(xs < 0):
            raise ValueError(
                "cs_cb: a window x must be at or above 0 (the time after "
                f"given); got {xs[xs < 0].tolist()}."
            )
        two = bound == "two-sided"
        # The survival's side: 'ff' and 'Hf' fall as it rises.
        side = bound
        if on != "sf" and not two:
            side = "upper" if bound == "lower" else "lower"
        first, last = float(self.x[0]), float(self.x[-1])
        support = self.support or (-np.inf, last)
        past = np.unique((xs + gs)[xs + gs > last])
        if self.support is None and past.size:
            warn_bounds_past_data("cs_cb", last, past)
        if method == "bootstrap":
            weighted = bool(getattr(self, "weighted", False))
            fits = bootstrap_draws(
                self._case_resampling(weighted),
                None,
                n_boot,
                as_generator(random_state),
            )
            fits.warn(likelihood=False, advice="treat the bounds as rough")
        ladder = None
        if method == "wald" and self.weighted:
            ladder = self._weighted_ladder()
        # The survival's bounds, [upper, lower] when two-sided (as
        # ``_survival_cb`` gives them, for ``_cb``'s maps below).
        S = np.full((xs.size, 2) if two else xs.size, np.nan)
        with np.errstate(all="ignore"):
            cs = np.asarray(self.cs(xs, gs), dtype=float)
            for g in np.unique(gs[np.isfinite(gs)]):
                rows = gs == g
                ends = g + xs[rows]
                inside = (ends >= support[0]) & (ends <= support[1])
                read = (inside & (ends >= first) & ~np.isnan(cs[rows]))[inside]

                def window(
                    q: npt.NDArray, g: float = g, read: npt.NDArray = read
                ) -> npt.NDArray:
                    if method == "bootstrap":
                        # Only where the refits give the bound: its
                        # warnings are not of one that is nan or known
                        out = np.full(q.shape + ((2,) if two else ()), np.nan)
                        if read.any():
                            out[read] = self._cs_bootstrap(
                                fits.fits, q[read], g, alpha_ci, side
                            )
                        return out
                    curve = self._window_curve(g, ladder, method == "wald")
                    if curve is None:
                        return np.full(q.shape + ((2,) if two else ()), np.nan)
                    return self._R_cb(
                        q,
                        side,
                        "step",
                        alpha_ci,
                        bound_type,
                        "z",
                        method,
                        curve,
                        g,
                    )

                S[rows] = on_support(support, first, last, ends, window, 1.0)
            S[np.isnan(cs)] = np.nan
            if on == "ff":
                out = 1.0 - S
            elif on == "Hf":
                out = 0.0 - np.log(S)
            else:
                out = S[:, ::-1] if two else S
        return out.reshape(shape + ((2,) if two else ()))[()]

    def _check_cs_method(self, method: Any) -> str:
        """``cs_cb``'s ``method`` check: ``'wald'``, ``'lr'`` or
        ``'bootstrap'`` where the estimate has them (see ``cs_cb``)."""
        name = "cs_cb"
        # (None is the default, 'wald', which a Turnbull estimate refuses)
        method = "wald" if method is None else method
        bootstrap = self._bootstrap_unavailable(name, method)
        if self.model != "Turnbull":
            why = self._lr_unavailable()
            offered: tuple[str, ...] = ("wald",) if why else ("wald", "lr")
            if bootstrap is None:
                offered += ("bootstrap",)
            return check_bound_method(
                self, name, method, offered, lr=why, bootstrap=bootstrap
            )
        lr_why = (
            "the likelihood ratio's limit for interval-censored data is known "
            "for the survival at one inspection time (Banerjee and Wellner "
            "2001), not for the ratio of the survival at two"
        )
        wald_why = (
            "on interval-censored data the numbers at risk and of events "
            "are the EM's fractional masses, not counts of units, and a "
            "Greenwood-type sum over them is not the variance of the "
            "window's increment"
        )
        if bootstrap is not None:
            raise ValueError(
                f"Turnbull.cs_cb has no bound for this model: it has no Wald "
                f"bound ({wald_why}), and method='bootstrap' refits the data "
                "the model was fitted to, which this model does not carry. "
                "Use a refit, or the model restored from "
                "to_dict(with_data=True), with method='bootstrap'."
            )
        use = "method='bootstrap'"
        return check_bound_method(
            self,
            name,
            method,
            ("bootstrap",),
            wald=(wald_why, use),
            lr=(lr_why, use),
            exact=("no closed-form (exact) interval is built for it", use),
            parametric_bootstrap=(PARAMETRIC_NOT_BUILT, use),
        )

    def _weighted_ladder(self) -> Any:
        """The weighted ladder of the data (``_weighted``), for the robust
        variance of a window's increment."""
        from surpyval.univariate.nonparametric._weighted import (
            WeightedLadder,
        )

        data = getattr(self, "data", None) or {}
        if data.get("w") is None:
            raise ValueError(
                "The robust variance of the conditional survival of a "
                "weighted fit needs the data it was fitted to, which this "
                "restored model does not hold: save it with "
                "to_dict(with_data=True), or refit it."
            )
        return WeightedLadder(
            data["x"], data["c"], data["n"], data["t"], data["w"]
        )

    def _window_curve(
        self, given: float, ladder: Any = None, variance: bool = True
    ) -> tuple[npt.NDArray, npt.NDArray | None] | None:
        """The conditional survival ``S(t) / S(given)`` at each of the
        estimate's times and the variance of its log, the estimator's
        variance terms over ``(given, t]`` (1 and 0 up to ``given``; not
        without ``variance``); None where the estimate at ``given`` is 0."""
        idx = int(np.searchsorted(self.x, given, side="right")) - 1
        R = np.asarray(self.R, dtype=float)
        R_given = 1.0 if idx < 0 else float(R[idx])
        if not R_given > 0:
            return None
        after = self.x > given
        if not variance:
            return np.where(after, R / R_given, 1.0), None
        if getattr(self, "greenwood", None) is None:
            # (the refusal of a model with no variance, as cb's)
            self._R_cb(self.x[:1], "upper", "step", 0.05, "log-log", "z")
        if ladder is None:
            # Independent increments: the cumulative variance's difference.
            gw = np.asarray(self.greenwood, dtype=float)
            var = gw - (0.0 if idx < 0 else gw[idx])
        else:
            var = self._weighted_window_variance(idx, ladder)
        return np.where(after, R / R_given, 1.0), np.where(after, var, 0.0)

    def _weighted_window_variance(self, idx: int, ladder: Any) -> npt.NDArray:
        """The robust variance of ``log S(t) - log S(x[idx])`` at each of
        the estimate's times: ``sum_i n_i w_i^2 (U_i(t) - U_i(x[idx]))^2``
        and the counts of the failures set aside (``_weighted``); with
        ``idx`` -1 it is ``cb``'s."""
        # The estimate's times on the ladder's (-1: a set_lower_limit step)
        cols = np.searchsorted(ladder.x, self.x, side="right") - 1
        start = int(cols[idx]) if idx >= 0 else -1
        var = ladder.window_variance(self.model, start)
        return np.where(cols >= 0, var[cols], 0.0)

    @staticmethod
    def _cs_bootstrap(
        fits: list, q: npt.NDArray, given: float, alpha_ci: float, side: str
    ) -> npt.NDArray:
        """The percentile interval of the refits' ``S(q) / S(given)``,
        ``[upper, lower]`` when two-sided; a refit with ``S(given) = 0``
        is left out at that ``given``."""
        from ._bands import _step_value

        q = np.atleast_1d(np.asarray(q, dtype=float))
        num = np.array([_step_value(fit, q) for fit in fits]).reshape(
            len(fits), q.size
        )
        den = np.array(
            [_step_value(fit, np.array([given]))[0] for fit in fits]
        )
        draws = np.where(den[:, None] > 0, num / den[:, None], np.nan)
        out = percentile_interval(
            draws,
            alpha_ci,
            side,
            nan_skip=True,
            instead="method='wald', where the model offers it",
            names=[f"x = {v:g}" for v in q - given],
        )
        return out[:, ::-1] if side == "two-sided" else out

    @keeps_query_shape
    def mrl(self, x: npt.ArrayLike, tau: float | None = None) -> npt.NDArray:
        r"""
        The restricted mean residual life: the expected remaining life up
        to ``tau`` of a unit that has survived to age ``x``,

        .. math::
            \mathrm{MRL}_\tau(x) = E[\min(T, \tau) - x \mid T > x]
            = \frac{1}{\hat S(x)} \int_x^\tau \hat S(u)\, du ,

        the area under the estimated survival curve from ``x`` to ``tau``
        over the survival to ``x``. ``mrl(0)`` is the restricted mean,
        :meth:`mean`, when nothing fails at 0, and before 0 it is
        ``mean(tau) - x``. Where the estimate reaches zero by ``tau`` it is
        the mean residual life itself; with censoring it is restricted, as
        the RMST is, since the curve past the data is not estimated.

        Parameters
        ----------

        x : array like or scalar
            The ages survived to.
        tau : scalar, optional
            The horizon, as for :meth:`mean`: the largest observed time by
            default (with :meth:`mean`'s warning where the estimate there
            is above zero), and refused past it while the estimate there is
            above zero.

        Returns
        -------

        mrl : scalar or numpy array
            The restricted mean residual life at each ``x``, shaped as
            ``x``: ``nan`` where the estimate has fallen to 0 (no unit
            survives to ``x``) or ``x`` is missing, and otherwise 0 at and
            after ``tau`` (no time is left before it).

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5])
        >>> model.mrl([0, 2, 4.5])
        array([3. , 2. , 0.5])
        """
        t = np.atleast_1d(np.asarray(x, dtype=float))
        if tau is None:
            self._warn_restricted_default("mrl(x)", "mean residual life")
            tau = float(np.max(self.x))
        total = self.mean(tau=tau)
        out = np.full(t.shape, np.nan)
        survival = np.atleast_1d(np.asarray(self.sf(t), dtype=float))
        for i, t_i in enumerate(t):
            if np.isnan(t_i) or not survival[i] > 0:
                continue
            if t_i >= tau:
                out[i] = 0.0
            elif t_i < 0:
                # Nothing has failed before 0: the area from x to 0 is -x.
                out[i] = total - t_i
            else:
                out[i] = (total - self.mean(tau=t_i)) / survival[i]
        return out

    @keeps_query_shape
    def smoothed_hf(
        self, x: npt.ArrayLike, bandwidth: float | None = None
    ) -> npt.NDArray:
        r"""
        Kernel smoothed estimate of the hazard rate, using an
        Epanechnikov kernel over the increments of the cumulative
        hazard estimate:

        .. math::
            \hat{h}(t) = \frac{1}{b} \sum_{i} K\left (
                \frac{t - x_i}{b} \right ) \Delta \hat{H}(x_i)

        Contributions are renormalised near the boundaries of the
        observed range so the estimate is not biased downward where the
        kernel window extends past the data.

        This is a better estimate of the hazard rate than ``hf()``,
        which simply differences the cumulative hazard between the
        requested points.

        Parameters
        ----------

        x : array like or scalar
            The values at which the hazard rate will be estimated.
        bandwidth : scalar, optional
            The kernel bandwidth in the units of x. Defaults to a rough
            rule of thumb (one eighth of the observed range); for
            serious use choose by inspection or cross-validation. (A
            model with a single distinct value has no range to smooth
            over: the default raises and any bandwidth gives NaN.)

        Returns
        -------

        hf : numpy array
            The estimated hazard rate at each x. NaN outside the
            observed range, whether or not the model has bounds
            (``set_support``). An infinite jump (a Kaplan-Meier falling to
            zero at the last failure) is left out of the sum.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8],
        ...                         c=[0, 1, 0, 0, 1, 0, 0, 1])
        >>> model.smoothed_hf([3, 4, 5], bandwidth=2)
        array([0.13112971, 0.13495677, 0.17679619])

        References
        ----------

        Klein, J. P. and Moeschberger, M. L. (2003), "Survival
        Analysis", 2nd ed., Section 6.2.
        """
        x = np.atleast_1d(x).astype(float)

        with np.errstate(all="ignore"):
            dH = np.diff(np.hstack([[0.0], self.H]))
        dH = np.where(np.isfinite(dH), dH, 0.0)

        x_min = self.x.min()
        x_max = self.x.max()
        if bandwidth is None:
            if not x_max > x_min:
                # The default is a fraction of the range, which is zero
                # here; the message used to blame a bandwidth the caller
                # never passed.
                raise ValueError(
                    "The default bandwidth is one eighth of the observed "
                    "range, and this model has a single distinct value, so "
                    "there is no range to smooth over."
                )
            bandwidth = (x_max - x_min) / 8
        if not bandwidth > 0:
            raise ValueError(f"'bandwidth' must be positive; got {bandwidth}")

        u = (x[:, None] - self.x[None, :]) / bandwidth
        kern = np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0.0)
        h = (kern * dH).sum(axis=1) / bandwidth

        # Renormalise by the kernel mass that lies within the observed
        # range, correcting the downward bias near the boundaries. The
        # Epanechnikov CDF is (2 + 3v - v^3) / 4 on [-1, 1].
        def epa_cdf(v: npt.NDArray) -> npt.NDArray:
            v = np.clip(v, -1, 1)
            return (2 + 3 * v - v**3) / 4

        lo = (x - x_max) / bandwidth
        hi = (x - x_min) / bandwidth
        mass = epa_cdf(hi) - epa_cdf(lo)
        with np.errstate(all="ignore"):
            h = np.where(mass > 0, h / mass, np.nan)

        h = np.where((x < x_min) | (x > x_max), np.nan, h)
        return h

    def get_plot_data(self, plot_bounds: bool = True, **kwargs: Any) -> dict:
        r"""
        The values ``plot`` draws: the axis limits, the observed values
        ``x_``, the estimates ``R`` and ``F`` there, and the confidence
        bounds ``cbs`` from ``R_cb`` (the keyword arguments are passed to
        it). Returned as a dictionary for custom plotting. With
        ``plot_bounds=False`` the bounds are not computed and ``cbs`` is
        None, which is what a model without a variance estimate
        (``fit_from_ecdf``) needs.

        ``failed`` is a boolean mask over ``x_``, True where a failure is
        recorded (``d > 0``, or for a model from ``fit_from_ecdf``, which
        has no ``d``, where ``F`` steps up), as in a parametric model's
        ``get_plot_data``. ``plot`` draws the curve through every row.
        """
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        y_scale_min = 0
        y_scale_max = 1

        # x-axis
        x_min = min(0, np.min(self.x))
        x_max = np.max(self.x)

        diff = (x_max - x_min) / 10
        x_scale_min = x_min
        x_scale_max = x_max + diff

        # Only computed when wanted: a ``fit_from_ecdf`` model has no
        # variance, and ``plot(plot_bounds=False)`` used to raise on it.
        # A weighted Turnbull estimate has none either: its curve is drawn
        # without bounds (they are the bootstrap's, which needs a seed).
        if self._weighted_without_variance():
            plot_bounds = False
        if "bound_type" in kwargs:
            kwargs["bound_type"] = self._scale_name(
                "get_plot_data", kwargs["bound_type"]
            )
        cbs = self._survival_cb(self.x, **kwargs) if plot_bounds else None

        d = getattr(self, "d", None)
        if d is not None:
            failed = np.asarray(d) > 0
        else:
            failed = np.diff(np.asarray(self.F, dtype=float), prepend=0) > 0

        return {
            "x_scale_min": x_scale_min,
            "x_scale_max": x_scale_max,
            "y_scale_min": y_scale_min,
            "y_scale_max": y_scale_max,
            "cbs": cbs,
            "x_": self.x,
            "R": self.R,
            "F": self.F,
            "failed": failed,
        }

    def plot(self, ax: Axes | None = None, **kwargs: Any) -> Axes:
        r"""
        Creates a plot of the survival function.

        Two-sided confidence bounds are drawn as a shaded band in the
        same colour as the survival curve, and right censored
        observations are marked with ticks on the curve. Any keyword
        arguments not listed below (e.g. ``color`` or ``label``) are
        passed to the matplotlib plotting call for the survival curve;
        without ``color`` each call takes the next colour of the axes'
        colour cycle, so that several estimates on one axes differ.

        The axes are titled with the estimator (e.g. "Kaplan-Meier
        estimate"), the y axis is labelled "Survival probability", and the
        x axis "Time" unless it already has a label; change any of them
        with ``ax.set_title``, ``ax.set_ylabel`` or ``ax.set_xlabel``.

        Parameters
        ----------

        ax : matplotlib axis, optional
            The axis on which the plot will be drawn. Defaults to the
            current axis.
        plot_bounds : bool, optional
            Whether to draw the confidence bounds. Defaults to True.
        show_censors : bool, optional
            Whether to mark right censored observations on the curve.
            Defaults to marking them when the model holds its data; a
            model from ``from_xrd`` or ``fit_from_ecdf``, or one restored
            from a dictionary written without ``with_data=True``, is drawn
            without them, and ``show_censors=True`` raises a
            ``ValueError`` for it.
        interp : ('step', 'linear', 'cubic'), optional
            How to draw the curve between observations.
        bound, alpha_ci, bound_type, dist : optional
            Passed to the confidence bound calculation; see ``cb()``.

        Returns
        -------

        ax : matplotlib axis

        Examples
        --------
        >>> import matplotlib.pyplot as plt
        >>> from surpyval import KaplanMeier
        >>> fig, ax = plt.subplots()
        >>> ax = KaplanMeier.fit([1, 2, 3, 5, 8], c=[0, 1, 0, 0, 1]).plot(
        ...     ax=ax, label="A"
        ... )
        >>> ax = KaplanMeier.fit([2, 4, 6, 9, 12]).plot(ax=ax, label="B")
        >>> ax.get_title(), ax.get_xlabel(), ax.get_ylabel()
        ('Kaplan-Meier estimate', 'Time', 'Survival probability')
        >>> ax.get_legend_handles_labels()[1]
        ['A', 'B']
        >>> plt.close(fig)
        """
        check_alpha_ci(kwargs.get("alpha_ci", 0.05))
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        plot_bounds = kwargs.pop("plot_bounds", True)
        if self._weighted_without_variance():
            # (see ``get_plot_data``)
            plot_bounds = False
        show_censors = kwargs.pop("show_censors", None)
        interp = kwargs.pop("interp", "step")
        bound = kwargs.pop("bound", "two-sided")
        alpha_ci = kwargs.pop("alpha_ci", 0.05)
        bound_type = self._scale_name(
            "plot", kwargs.pop("bound_type", "log-log")
        )
        dist = kwargs.pop("dist", "z")

        _check_bound(bound)
        _check_interp(interp)
        # The censoring marks need the raw data. A restored Turnbull model
        # holds a ``data`` dict with only the estimator settings, so this
        # used to fail as ``KeyError: 'x'``.
        has_data = "x" in (getattr(self, "data", None) or {})
        if show_censors is None:
            show_censors = has_data
        elif show_censors and not has_data:
            raise ValueError(
                "Marking the censored observations needs the data the model "
                "was fitted with, which this model does not hold (a model "
                "from 'from_xrd' or 'fit_from_ecdf', or one restored from a "
                "dictionary written without to_dict(with_data=True)). Pass "
                "show_censors=False, or save the model with the data."
            )

        d = self.get_plot_data(
            plot_bounds=plot_bounds,
            interp=interp,
            bound=bound,
            alpha_ci=alpha_ci,
            bound_type=bound_type,
            dist=dist,
        )
        # MAKE THE PLOT
        # Set the y limits
        ax.set_ylim((d["y_scale_min"], d["y_scale_max"]))

        # Label it (#514): the estimator, and the axes' quantities
        ax.set_title(
            "Survival estimate"
            if self.model == "from_ecdf"
            else f"{self.model} estimate"
        )
        ax.set_ylabel("Survival probability")
        if not ax.get_xlabel():
            # "Time", or what the model's unit measures (#845)
            ax.set_xlabel(axis_label(self.unit))
        # The theme's next colour unless one is given
        color = plotting.next_color(ax, kwargs.pop("color", None))
        if color is not None:
            kwargs["color"] = color
        if plotting.theme_enabled():
            kwargs.setdefault("linewidth", plotting.LINE_WIDTH)
        if interp != "step":
            (line,) = ax.plot(d["x_"], d["R"], **kwargs)
        else:
            (line,) = ax.step(d["x_"], d["R"], where="post", **kwargs)
        color = line.get_color()

        if plot_bounds:
            cbs = d["cbs"]
            band_kwargs: dict[str, Any] = {
                "alpha": (
                    plotting.BAND_ALPHA if plotting.theme_enabled() else 0.3
                ),
                "color": color,
                "linewidth": 0,
            }
            if interp == "step":
                band_kwargs["step"] = "post"
            if np.ndim(cbs) == 2:
                ax.fill_between(d["x_"], cbs[:, 0], cbs[:, 1], **band_kwargs)
            elif interp == "step":
                ax.step(
                    d["x_"], cbs, where="post", color=color, linestyle="--"
                )
            else:
                ax.plot(d["x_"], cbs, color=color, linestyle="--")

        if show_censors:
            x_data = self.data["x"]
            c_data = self.data["c"]
            if np.ndim(x_data) == 1 and (c_data == 1).any():
                x_cens = x_data[c_data == 1]
                ax.plot(
                    x_cens,
                    self.sf(x_cens, interp=interp),
                    linestyle="",
                    marker="|",
                    markersize=10,
                    markeredgewidth=1.5,
                    color=color,
                )

        plotting.style_axes(ax)
        return ax

    @classmethod
    def fit_from_ecdf(
        cls, x: npt.ArrayLike, R: npt.ArrayLike
    ) -> NonParametric:
        r"""
        Wrap an existing survival curve, given as its values and the
        survival at each, as a non-parametric model, so that ``sf``,
        ``ff``, ``Hf``, ``qf``, ``mean`` and so on can be used with it.

        Without the numbers at risk and failing there is no variance, so
        the model has no ``cb``, ``band``, ``rmst`` or ``mean_cb`` (they
        raise a ``ValueError``), and no data for
        ``cb(method='bootstrap')``. It can still be plotted with
        ``plot(plot_bounds=False)``.

        ``x`` must be increasing (a repeated value is allowed) and ``R``
        non-increasing and within [0, 1]; a ``ValueError`` is raised
        otherwise.

        Parameters
        ----------

        x : array like
            The values at which the survival is known, in increasing
            order.
        R : array like
            The survival at each value of ``x``.

        Returns
        -------

        model : NonParametric
            A model whose ``model`` attribute is ``'from_ecdf'``.

        Examples
        --------
        >>> from surpyval import NonParametric
        >>> model = NonParametric.fit_from_ecdf([1, 2, 3], [0.8, 0.5, 0.1])
        >>> model.sf([1.5, 2.5])
        array([0.8, 0.5])
        >>> model.qf(0.5)
        np.float64(2.0)
        """
        # ``sf`` and ``qf`` search these arrays, so a curve given out of
        # order, or rising, silently gave wrong survival and quantiles.
        x_arr = np.asarray(x, dtype=float)
        R_arr = np.asarray(R, dtype=float)
        if x_arr.ndim != 1 or R_arr.ndim != 1:
            raise ValueError("'x' and 'R' must be one dimensional arrays")
        if x_arr.size == 0 or x_arr.shape != R_arr.shape:
            raise ValueError(
                "'x' and 'R' must be non-empty and the same length"
            )
        if np.isnan(x_arr).any() or np.isnan(R_arr).any():
            raise ValueError("'x' and 'R' cannot contain NaN values")
        if (np.diff(x_arr) < 0).any():
            raise ValueError("'x' must be in increasing order")
        if (np.diff(R_arr) > 0).any():
            raise ValueError(
                "'R' must be non-increasing: a survival curve cannot rise"
            )
        if (R_arr < 0).any() or (R_arr > 1).any():
            raise ValueError("'R' must be within [0, 1]")

        out = cls()
        out.model = "from_ecdf"
        out.R = R_arr
        out.x = x_arr
        out.F = 1 - out.R
        with np.errstate(all="ignore"):
            out.H = 0.0 - np.log(out.R)
        # Without r and d there is no variance estimate, and therefore
        # no confidence bounds, for the model.
        out.greenwood = None  # type: ignore[assignment]

        return out

    # The estimator ladder and derived curves that fully describe a fitted
    # model; everything the public methods need is a function of these.
    _SERIALIZED_ARRAYS = ("x", "r", "d", "R", "F", "H", "greenwood")

    @property
    def _bound_label(self) -> str:
        # The name a refusal of a bound gives this model: the estimator
        # it was fitted by (KaplanMeier, NelsonAalen, ...).
        return str(self.model).replace("-", "")

    def __setstate__(self, state: dict) -> None:
        """A model pickled before ``maximum`` was kept does not say what its
        fit reached."""
        self.__dict__.update(state)
        if "maximum" not in state:
            curve = state.get("turnbull_estimator", state.get("model"))
            self.__dict__["maximum"] = _maximum_unsaid(curve)

    def to_dict(self, with_data: bool = False) -> dict:
        r"""
        Serialize the fitted non-parametric model to a plain dictionary,
        mirroring the parametric ``to_dict``. The estimator ladder
        (``x``, ``r``, ``d``), the derived curves (``R``, ``F``, ``H``),
        the variance estimate (``greenwood``) and, for Turnbull models, the
        estimator name, the EM's ``tol`` and ``max_iter`` and, when it is
        not the EM, the ``turnbull_algorithm`` (as ``"algorithm"``, which
        makes the dictionary schema 2) are stored,
        which is everything the model's methods need to be reconstructed
        with :meth:`from_dict`.

        Parameters
        ----------

        with_data : bool, optional
            Also store the raw ``x``/``c``/``n``/``t`` data the model was
            fitted with (needed to reconstruct a model that can call
            ``cb(method='bootstrap')``). Defaults to False.
            ``to_json(path, with_data=True)`` writes this to a file.

        Returns
        -------

        model_dict : dict
            The serialized model. The Turnbull fitting diagnostics
            (``converged``, ``iters``, ``degenerate``, ``npmle``,
            ``exploitable_mass``) and the ``bounds``, ``R_upper`` and
            ``R_lower`` arrays are not stored; the ``support`` set by
            :meth:`set_support` is, when set, and so is the sample size of
            :meth:`band` (``"band_n"``, the number of items fitted) where
            it is not the largest risk set, as with left truncated data.
            Either makes the dictionary schema 2. A Turnbull model stores
            its numbers of interval- or left-censored and of
            right-truncated units (``"interval_or_left_units"``,
            ``"right_truncated_units"``), so a model restored without its
            data refuses :meth:`band` as the original does. It is strict
            JSON: the non-finite values (``H`` after the last death, an
            undefined Greenwood term, untruncated bounds in the data) are
            ``None``,
            recorded under ``"non_finite"`` and restored by
            :meth:`from_dict` (see :doc:`/surpyval.serialisation`).

        Examples
        --------
        >>> import surpyval
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5], c=[0, 1, 0, 0, 1])
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> restored.sf([2, 4])
        array([0.8       , 0.26666667])
        """
        out: dict[str, Any] = {"parameterization": "non-parametric"}
        out["model"] = self.model
        for attr in self._SERIALIZED_ARRAYS:
            value = getattr(self, attr, None)
            out[attr] = None if value is None else np.asarray(value).tolist()

        # The Turnbull settings travel with the model so that a restored
        # model's bootstrap refits as the original did.
        for key in ("estimator", "tol", "max_iter"):
            if key in getattr(self, "data", {}):
                out[key] = self.data[key]
        # The EM-ICM only where it was used: a reader without it refits
        # with the EM (the dictionary is then schema 2, #620).
        if getattr(self, "data", {}).get("algorithm", "EM") != "EM":
            out["algorithm"] = self.data["algorithm"]

        # Only when set: without it the dictionary is readable by v0.20.
        if self.support is not None:
            out["support"] = [float(v) for v in self.support]

        # The sample size of ``band``, only where a reader without it would
        # take a different one (the largest risk set, e.g. 37 for 60 items
        # half of which entered late; #451), as for the support. Up to
        # round-off: a Turnbull EM's largest risk set is N +- 3e-14.
        if getattr(self, "r", None) is not None:
            band_n = self._band_sample_size()
            if not np.isclose(band_n, np.max(self.r), rtol=1e-9, atol=0):
                out["band_n"] = band_n

        # A Turnbull fit's interval- or left-censored and right-truncated
        # units, counted, so a model restored without its data refuses the
        # bands as the original does (#1682). A reader without them offers
        # the bands, as it did: the schema is not raised.
        counts = self._band_excluded_units()
        if self.model == "Turnbull" and counts is not None:
            out["interval_or_left_units"] = counts[0]
            out["right_truncated_units"] = counts[1]

        if with_data and getattr(self, "data", None) is not None:
            data_dict: dict[str, Any] = {}
            for ch in ["x", "c", "n", "t"]:
                value = self.data.get(ch, None)
                data_dict[ch] = (
                    None if value is None else np.asarray(value).tolist()
                )
            if self.data.get("w") is not None:
                data_dict["w"] = np.asarray(self.data["w"]).tolist()
            out["data"] = data_dict
        if self.weighted:
            # Schema 4: a reader without weights would take the robust
            # variance for Greenwood's and offer the bands.
            out["weighted"] = True
            out["effective_n"] = self.effective_n
        if self.maximum != "not applicable":
            out.update(maximum_entry(self.maximum, self.maximum_gap))
        # The printout's "Data" line (#508), so a model restored without
        # its data prints the same.
        if self._data_repr():
            out["data_summary"] = self._data_repr()
        # Informational: a reader that predates it restores the same curve.
        if self._curve_range is not None:
            out["curve_range"] = self._curve_range.to_dict()

        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> NonParametric:
        r"""
        Reconstruct a fitted non-parametric model from a dictionary
        produced by :meth:`to_dict`. ``surpyval.from_dict`` does the same
        without needing to know which class wrote the dictionary.

        Parameters
        ----------

        model_dict : dict
            A dictionary written by :meth:`to_dict`.

        Returns
        -------

        model : NonParametric
            The restored model. Its curve, bounds, bands, quantiles and
            restricted mean match the original's; the bootstrap needs a
            dictionary written with ``with_data=True``.
        """
        if model_dict.get("parameterization") != "non-parametric":
            raise ValueError(
                "Must create a non-parametric model from a non-parametric "
                "model dict"
            )
        out = cls()
        out.model = model_dict["model"]
        for attr in cls._SERIALIZED_ARRAYS:
            value = model_dict.get(attr, None)
            if value is None:
                # ``greenwood`` is legitimately absent (no variance
                # estimate, e.g. ``fit_from_ecdf``); leave it as None so
                # the confidence-bound guards fire as they would on the
                # original model.
                if attr == "greenwood":
                    out.greenwood = None  # type: ignore[assignment]
            else:
                setattr(out, attr, np.asarray(value))

        # Turnbull models serialised before they carried ``H`` stored it
        # as None; derive it as the fitter does, so ``smoothed_hf`` works.
        if getattr(out, "H", None) is None and hasattr(out, "R"):
            with np.errstate(all="ignore"):
                out.H = 0.0 - np.log(out.R)

        if "data" in model_dict or "estimator" in model_dict:
            data: dict[str, Any] = {}
            raw = model_dict.get("data", {})
            for ch in ["x", "c", "n", "t", "w"]:
                value = raw.get(ch, None)
                if value is not None:
                    data[ch] = np.asarray(value)
            for key in ("estimator", "tol", "max_iter", "algorithm"):
                if key in model_dict:
                    data[key] = model_dict[key]
            out.data = data

        band_n = model_dict.get("band_n")
        if band_n is not None:
            if isinstance(band_n, bool) or not isinstance(
                band_n, numbers.Real
            ):
                raise ValueError(
                    "The serialised 'band_n' must be a number; got "
                    "{!r}.".format(band_n)
                )
            out._band_n = float(band_n)
        counts: list[Any] = []
        for key in ("interval_or_left_units", "right_truncated_units"):
            value = model_dict.get(key)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or value < 0
            ):
                raise ValueError(
                    "The serialised {!r} must be a whole number of at least "
                    "0; got {!r}.".format(key, value)
                )
            counts.append(value)
        if None not in counts:
            out._band_excluded = (int(counts[0]), int(counts[1]))
        out._data_summary = model_dict.get("data_summary")
        curve = model_dict.get("estimator", out.model)
        out.maximum = restored_maximum(model_dict, _maximum_unsaid(curve))
        out.maximum_gap = restored_gap(model_dict)
        if model_dict.get("weighted") is True:
            out.weighted = True
            out.effective_n = model_dict.get("effective_n")
        if model_dict.get("curve_range") is not None:
            out._curve_range = CurveRange.from_dict(model_dict["curve_range"])

        support = support_from_dict(model_dict)
        if support is not None:
            out.set_support(*support)

        return out


def rmst_diff(
    model_a: Any,
    model_b: Any,
    tau: float | None = None,
    alpha_ci: float = 0.05,
) -> dict:
    """
    Compare the restricted mean survival time (RMST) of two groups.

    The RMST-difference is the standard, assumption-light alternative to the
    hazard ratio when proportional hazards fails: it needs no PH assumption
    and reads directly as a difference in expected event-free time within the
    horizon ``tau``.

    Parameters
    ----------
    model_a, model_b : NonParametric or Parametric
        Two fitted models, one per group: non-parametric estimators (e.g.
        ``KaplanMeier.fit`` per group), which must carry a variance
        estimate (Greenwood), or parametric fits (e.g. ``Weibull.fit``
        per group), whose RMST and standard error are those of their
        :meth:`~surpyval.univariate.parametric.parametric.Parametric.rmst`
        (the delta method). The two may be one of each.
    tau : scalar, optional
        Common horizon. Defaults to the smaller of the two groups' largest
        observed times, so both survival curves are supported by data up to
        ``tau`` (the standard choice). A ``tau`` past a group's largest
        observed time is refused while that group's estimate is above zero
        there: the curve beyond it is not estimated, and holding it at its
        last value made the RMST, and the difference, what the horizon
        made them. (A curve that has reached zero is zero beyond, and
        needs no extrapolation.) A parametric fit extrapolates, so it
        allows any ``tau``; its default is its own largest observed time.
    alpha_ci : scalar, optional
        Significance level for the interval and test (default 0.05).

    Returns
    -------
    dict
        ``{"difference", "se", "lower", "upper", "p_value", "ratio",
        "rmst_a", "rmst_b", "tau"}``. ``difference`` is ``RMST_a - RMST_b``
        and ``ratio`` is ``RMST_a / RMST_b``; ``se`` is the square root of
        the sum of the two groups' variances (the groups are independent);
        ``lower`` and ``upper`` are ``difference +- z se``; ``p_value`` is
        the two-sided z-test of ``difference == 0``.

    Raises
    ------
    ValueError
        If either model has no variance estimate (``fit_from_ecdf``), or
        ``tau`` is past a group's largest observed time while its estimate
        is above zero there.

    Examples
    --------
    >>> import surpyval as sp
    >>> a = sp.KaplanMeier.fit([2, 3, 4, 5, 6, 7])
    >>> b = sp.KaplanMeier.fit([1, 2, 2, 3, 4, 5])
    >>> res = sp.rmst_diff(a, b)
    >>> print(res["tau"], round(res["difference"], 4), round(res["se"], 4))
    5.0 1.1667 0.7233
    >>> print(round(res["p_value"], 4))
    0.1067

    Parametric fits compare in the same way, with the delta method's
    standard errors:

    >>> wa = sp.Weibull.fit([2, 3, 4, 5, 6, 7])
    >>> wb = sp.Weibull.fit([1, 2, 2, 3, 4, 5])
    >>> res = sp.rmst_diff(wa, wb)
    >>> print(res["tau"], round(res["difference"], 4), round(res["se"], 4))
    5.0 1.2537 0.6694
    """
    check_alpha_ci(alpha_ci)
    from scipy.stats import norm

    def largest(model: Any) -> float:
        if isinstance(model, NonParametric):
            return float(np.max(model.x))
        return model._rmst_default_tau("rmst_diff")

    if tau is None:
        tau = float(min(largest(model_a), largest(model_b)))
    for name, model in (("model_a", model_a), ("model_b", model_b)):
        if not isinstance(model, NonParametric):
            continue
        s_last = model._survival_past_data(tau)
        if s_last is not None:
            raise ValueError(
                "tau = {:g} is past {}'s largest observed time, {:g}, where "
                "its survival estimate is still {:.3g}: the RMST beyond it "
                "is not estimable (holding the curve at its last value "
                "makes it whatever tau is). Use a tau at or below {:g}, the "
                "groups' common follow-up, or leave tau out for it.".format(
                    tau,
                    name,
                    float(np.max(model.x)),
                    s_last,
                    float(min(largest(model_a), largest(model_b))),
                )
            )

    def mean_and_variance(model: Any) -> tuple[float, float]:
        if isinstance(model, NonParametric):
            return model.mean(tau=tau), model._rmst_variance(tau)
        res = model.rmst(tau, alpha_ci)
        return res["rmst"], res["se"] ** 2

    mu_a, var_a = mean_and_variance(model_a)
    mu_b, var_b = mean_and_variance(model_b)

    diff = mu_a - mu_b
    se = float(np.sqrt(var_a + var_b))  # groups are independent
    z_crit = norm.ppf(1 - alpha_ci / 2)
    if se > 0:
        p_value = float(2.0 * (1.0 - norm.cdf(abs(diff) / se)))
    else:
        p_value = float("nan")

    return {
        "difference": float(diff),
        "se": se,
        "lower": float(diff - z_crit * se),
        "upper": float(diff + z_crit * se),
        "p_value": p_value,
        "ratio": float(mu_a / mu_b) if mu_b != 0 else float("nan"),
        "rmst_a": float(mu_a),
        "rmst_b": float(mu_b),
        "tau": float(tau),
    }
