r"""
Destructive degradation modelling.

In ordinary (repeated-measures) degradation testing each unit is measured many
times, tracing a path that is extrapolated to a failure threshold (see
:class:`~surpyval.degradation.DegradationAnalysis`). In a **destructive** test
the measurement *destroys* the specimen, so each unit yields exactly one
``(time, degradation)`` observation -- material/adhesive strength that can only
be read by breaking the specimen, insulation breakdown voltage, and so on. With
one point per unit there are no paths to fit; instead the *distribution of the
degradation as a function of time* is modelled directly and the failure-time
distribution induced from it.

Model
-----
The destructive measurement at time ``t`` follows a location-scale distribution
whose location moves with a transform of time,

.. math::
    Y \mid t \sim \mathrm{dist}\bigl(
    \text{loc} = \beta_0 + \beta_1\,\varphi(t),\ \text{scale} = \sigma\bigr),

with ``dist`` a surpyval location-scale distribution (``Normal`` for a
real-valued response, ``LogNormal`` for a positive one) and :math:`\varphi` a
time transform (``linear`` / ``log`` / ``sqrt`` / ``reciprocal``). Because the
fit is expressed through the distribution's own ``log_df`` / ``log_sf`` /
``log_ff``, censored measurements -- a strength below the test floor
(left-censored), a specimen that did not break at the maximum load
(right-censored) -- are handled by the ordinary ``c`` convention.

A unit fails when its degradation crosses the threshold ``D_f``. Reading that
off the fitted degradation distribution gives the induced lifetime
distribution:

* **increasing** degradation (wear/crack growth) -- ``F_T(t) = P(Y(t) > D_f)``;
* **decreasing** degradation (strength loss) -- ``F_T(t) = P(Y(t) < D_f)``.

This assumes the population ordering is preserved over time (only the location
moves), the standard destructive-degradation / degradation-distribution model
(Meeker & Escobar).
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Number
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult, minimize

from surpyval._bootstrap import (
    bootstrap_draws,
    jackknife_draws,
    warn_end_refits,
)
from surpyval.serialisation import (
    FLOAT,
    RAW,
    TOLIST,
    Codec,
    Field,
    Maximum,
    SerialisableMixin,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.univariate.parametric import LogNormal
from surpyval.univariate.parametric.fitters import verify_or_polish
from surpyval.univariate.parametric.parametric import resolve_distribution
from surpyval.utils.aliases import canonical_name
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.distribution_argument import require_distribution
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import finite_lstsq, percentile_bounds
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    estimates_only_active,
    no_maximum_refusal,
    reached,
    warn_no_maximum,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.surpyval_data import refuses_surpyval_data_with
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)

from ._destructive_proof import MANY, exists, verify
from ._maximum import refusal_wanted, verified_search
from ._measurements import validate_xy


# Time-transform bases phi(t). Named functions, not lambdas, so a fitted
# model, which keeps its basis, pickles (#573).
def _phi_linear(t: Any) -> Any:
    return t


def _phi_log(t: Any) -> Any:
    return np.log(t)


def _phi_sqrt(t: Any) -> Any:
    return np.sqrt(t)


def _phi_reciprocal(t: Any) -> Any:
    return 1.0 / t


# Time-transform bases phi(t): (callable, display name). The linear predictor
# is loc(t) = beta0 + beta1 * phi(t); the free parameters are the regression
# coefficients, so phi carries no parameters of its own.
_TRANSFORMS = {
    "linear": (_phi_linear, "t"),
    "log": (_phi_log, "log(t)"),
    "sqrt": (_phi_sqrt, "sqrt(t)"),
    "reciprocal": (_phi_reciprocal, "1/t"),
}

# Distributions whose response is positive; their location parameter acts on
# the log scale, so ordinary-least-squares initial values use log(y).
_LOG_RESPONSE = {"LogNormal", "LogLogistic"}

#: The location for the limit of a law as its location falls to 0
_NEXT_TO_0 = 1e-300

# Distributions whose location and sigma are not a location and a scale: how
# each changes with the unit of the response (its power of the unit), and the
# sigma to start a search from, given the means of the response at each time,
# in units of about 1, and the standard deviation of its log.
_UNITS: dict[str, tuple[float, float, Callable]] = {
    "Weibull": (1.0, 0.0, lambda mean, sd: np.pi / np.sqrt(6.0) / sd),
    "LogLogistic": (1.0, 0.0, lambda mean, sd: np.pi / np.sqrt(3.0) / sd),
    "Gamma": (0.0, -1.0, lambda mean, sd: 1.0 / (np.mean(mean) * sd**2)),
    "InverseGaussian": (1.0, 1.0, lambda mean, sd: np.mean(mean) / sd**2),
}


def _resolve_distribution(distribution: Any) -> Any:
    """
    The response distribution, given as the fitter or its name.

    A name resolves through the package's distribution registry (the same
    lookup the parametric models' ``from_dict`` uses), so every
    distribution ``fit`` accepts -- and hence every name ``to_dict`` can
    write -- reads back; only ``Normal`` and ``LogNormal`` used to, so a
    model fitted with, say, ``Logistic`` could be saved but not loaded.
    """
    if isinstance(distribution, str):
        return resolve_distribution(distribution)
    return distribution


def _in_unit(v: npt.NDArray, unit: npt.NDArray) -> npt.NDArray:
    """``(beta0, beta1, log sigma)`` taken from the search's own unit of the
    response to that of the data."""
    return np.r_[v[:2] * unit[:2], v[2] + unit[2]]


def _transform_ok(transform: str, x: npt.NDArray) -> bool:
    """Whether the time transform is finite at every time in ``x``."""
    with np.errstate(all="ignore"):
        return bool(np.isfinite(_TRANSFORMS[transform][0](x)).all())


def _warn_if_noise_free(model: Any, x: npt.NDArray) -> bool:
    """Warn when the fitted spread has collapsed onto the path (#392), and
    say whether it did.

    Measurements that lie exactly on a path ``loc(t)`` (noise-free
    readings, and censored ones on the right side of it) leave the
    likelihood without a finite maximum: it keeps increasing as ``sigma``
    shrinks, and the fit stopped where rounding error in the residuals
    finally stood in for noise (``sigma = 9.9e-16`` on ``y = exp(4 - 0.02
    x)``), in silence.

    The criterion: at every measurement time the fitted distribution's
    interquartile range is below ``sqrt(eps)`` (1.5e-8) of its median's
    size. A maximum of the likelihood fixes a parameter to only half the
    digits of a double (the log-likelihood is quadratic there, so a
    relative change ``d`` moves it by about ``d**2``), so a spread that
    small is 0 to the precision of the fit: the readings are on the path.
    Any real measurement noise is orders of magnitude larger.
    """
    times = np.unique(x)
    with np.errstate(all="ignore"):
        low = model.degradation_quantile(0.25, times)
        high = model.degradation_quantile(0.75, times)
        mid = np.abs(model.degradation_quantile(0.5, times))
        tight = np.abs(high - low) <= np.sqrt(np.finfo(float).eps) * mid
    if not np.all(tight):
        return False
    b0, b1 = model.beta
    path = f"{b0:.6g} + {b1:.6g}*{_TRANSFORMS[model.transform][1]}"
    warn_no_maximum(
        f"every measurement lies on the fitted path, location {path} "
        "(noise-free readings), so the likelihood keeps increasing as the "
        "scale sigma shrinks",
        f"The reported sigma = {model.sigma:.4g} (where the search "
        "stopped), its standard error and the bounds are meaningless",
        "the degradation is deterministic, every unit crossing the "
        "threshold at the same time; model it as such rather than with a "
        "response distribution",
    )
    return True


def _refusal(
    dist: Any, transform: str, x: npt.NDArray, y: npt.NDArray, c: npt.NDArray
) -> "tuple[str, NoFiniteMaximumError] | None":
    """Why there is no maximum with this ``transform``, where that is proven
    (``_destructive_proof``): in a word, and the error to raise."""
    found, why = exists(dist, transform, _TRANSFORMS[transform][0](x), x, y, c)
    if found is not False and why not in MANY:
        return None
    path = f"beta0 + beta1*{_TRANSFORMS[transform][1]}"
    wrong = "has no maximum"
    if why == "law" and np.sum(c == 0) == 1:
        said = (
            f"a path, {path}, goes through the one exact measurement and has "
            "every censored one on its side, so the likelihood keeps rising "
            "as the scale sigma tends to its limit"
        )
        advice = "Provide more exact measurements (c = 0)"
    elif why == "law":
        said = (
            f"every exact measurement lies on one path, {path} (noise-free "
            "readings), and no censored one speaks against it, so the "
            "likelihood keeps rising as the scale sigma tends to its limit"
        )
        advice = (
            "The degradation is deterministic, every unit crossing the "
            "threshold at the same time: model it as such, or provide the "
            "readings with more digits if they were rounded"
        )
    elif why == "one time":
        wrong = "has no single best answer"
        said = (
            "every unit was measured at the same time, so every path "
            f"{path} through the same level there fits equally well"
        )
        advice = "Provide measurements at a second time"
    elif why == "path":
        said = (
            f"the censored measurements let the path {path} run off: ever "
            "higher or steeper paths lower no measurement's probability and "
            "raise some"
        )
        advice = (
            "Provide exact measurements (c = 0) at more times, or check that "
            "c = 1 marks the measurements that are above y and c = -1 those "
            "that are below it"
        )
    elif why == "turn":
        said = (
            "every exact measurement was made at one time, and the path "
            f"{path} can turn about its value there: ever steeper paths lower "
            "no measurement's probability and raise some"
        )
        advice = "Provide exact measurements (c = 0) at a second time"
    elif why == "below":
        said = (
            "every measurement at the first or the last time is known only to "
            f"be below a level, and the path {path} that fits the others best "
            f"is at 0 there or below, where a {dist.name} response has no law"
        )
        advice = (
            "Provide exact measurements (c = 0) at that time, or use a "
            "response whose location can be any number, such as a LogNormal"
        )
    elif why == "level":
        wrong = "has no single best answer"
        said = (
            "every measurement is censored, at levels that lie on one path "
            f"{path}, so for every scale sigma there is a path that fits "
            "equally well"
        )
        advice = "Provide exact measurements (c = 0)"
    else:
        said = (
            "every measurement is censored, and the chance that one is below "
            "its level does not rise with the level"
        )
        advice = (
            "Provide exact measurements (c = 0), or check that c = 1 marks "
            "the measurements that are above y and c = -1 those below it"
        )
    return why, NoFiniteMaximumError(
        no_maximum_refusal(
            "destructive degradation", said, advice, wrong=wrong
        )
    )


def _name(distribution: Any) -> str:
    return distribution.name


def _scores(scores: dict) -> dict:
    return {str(k): float(v) for k, v in scores.items()}


def _data_lists(data: dict) -> dict:
    """The data a model keeps for its bootstrap, as lists."""
    return {
        "x": np.asarray(data["x"], dtype=float).tolist(),
        "y": np.asarray(data["y"], dtype=float).tolist(),
        "c": np.asarray(data["c"], dtype=int).tolist(),
    }


def _data_arrays(data: dict) -> dict:
    """:func:`_data_lists` read back."""
    return {
        "x": np.asarray(data["x"], dtype=float),
        "y": np.asarray(data["y"], dtype=float),
        "c": np.asarray(data["c"], dtype=int),
    }


class DestructiveDegradationModel(InformationCriteriaMixin, SerialisableMixin):
    """
    Result of :meth:`DestructiveDegradation.fit`.

    Exposes the induced *lifetime* distribution at the failure threshold
    (``sf`` / ``ff`` / ``Hf`` / ``hf`` / ``df`` / ``qf`` / ``mean`` /
    ``random``) plus the fitted *degradation* distribution over time
    (``degradation_quantile``). The fitted parameters
    are the location intercept and slope ``beta`` and the scale ``sigma``;
    ``maximum`` says what the fit reached (``"verified"``, with how far it
    can be below the maximum in ``maximum_gap``, ``"not proven"``,
    ``"unverified"`` or ``"no finite maximum"``; ``"not applicable"`` for a
    model built from its parameters).

    Examples
    --------
    Six units destroyed in a strength test at each of four ages; a unit
    has failed once its strength is below 20:

    >>> import numpy as np
    >>> from surpyval.degradation import DestructiveDegradation
    >>> rng = np.random.default_rng(1)
    >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
    >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
    >>> model = DestructiveDegradation.fit(x, y, threshold=20)

    The median strength at ages 10 and 50, and the probability a unit is
    still above the threshold at 50 and 80:

    >>> model.degradation_quantile(0.5, [10, 50]).round(3)
    array([45.674, 19.987])
    >>> model.sf([50, 80]).round(4)
    array([0.4956, 0.    ])
    """

    def __init__(
        self,
        distribution: Any,
        transform: str,
        direction: str,
        beta: npt.NDArray,
        sigma: float,
        threshold: float,
        data: dict | None,
        neg_ll: float,
        transform_scores: dict | None = None,
    ) -> None:
        self.distribution = distribution
        self.transform = transform  # name
        self._phi = _TRANSFORMS[transform][0]
        self.direction = direction  # "increasing" | "decreasing"
        self.beta = np.asarray(beta, dtype=float)  # [beta0, beta1]
        self.sigma = float(sigma)
        self.threshold = float(threshold)
        self.data = data  # dict of x, y, c (kept for bootstrap)
        self._neg_ll = float(neg_ll)
        self.k = self.beta.shape[0] + 1  # + sigma
        self.transform_scores = transform_scores
        # What the maximum-likelihood fit reached, one of
        # ``MAXIMUM_STATES`` (``surpyval.utils.no_maximum``), as its
        # warnings say: set by the fit; "not applicable" for a model built
        # from its parameters, "unknown" for one restored from a dict saved
        # without it (#564).
        self.maximum = "not applicable"
        #: The most that the log-likelihood can be above the fit's, where
        #: that is proven (``maximum == "verified"``)
        self.maximum_gap: float | None = None

    def __getstate__(self) -> dict:
        # The kept likelihood-ratio search holds a closure over the data;
        # it is rebuilt where asked for.
        state = dict(self.__dict__)
        state.pop("_lr_search", None)
        state.pop("_refit_bounds", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        # (a pickle written before it was kept)
        self.__dict__.setdefault("maximum_gap", None)

    def _maximum_exists(self) -> tuple[bool | None, str]:
        """Whether the likelihood that this model was fitted by has a
        highest point (``_destructive_proof``): ``True``; ``False``, proven,
        with the reason; or ``None``, not known, with what is missing."""
        if self.data is None:
            return None, "restored without its data"
        x, y, c = (np.asarray(self.data[key]) for key in ("x", "y", "c"))
        return exists(self.distribution, self.transform, self._phi(x), x, y, c)

    # -- degradation distribution over time -------------------------------

    def _loc(self, t: npt.ArrayLike) -> npt.NDArray:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return self.beta[0] + self.beta[1] * self._phi(t)

    def _path(self, t: npt.ArrayLike) -> tuple[npt.NDArray, npt.NDArray]:
        """The location at each time, and where it has come to its end.

        The location of a ``Weibull``, ``LogLogistic``, ``Gamma`` or
        ``InverseGaussian`` response is above 0, and a straight path can
        cross 0. The response's law tends to a limit as the location falls
        to 0 (all of it at 0, for these four), and that limit is the law
        from there on: the location is held at :data:`_NEXT_TO_0`."""
        loc = self._loc(t)
        bounds = getattr(self.distribution, "bounds", None)
        if not bounds or bounds[0][0] != 0:
            return loc, np.zeros(loc.shape, dtype=bool)
        ended = loc <= 0
        return np.where(ended, _NEXT_TO_0, loc), ended

    def _at_threshold(self, name: str, x: npt.ArrayLike) -> npt.NDArray:
        """``sf`` or ``ff`` of the response at the threshold, or the log of
        one, at each time ``x``; 0 or 1, exactly, where the path has ended."""
        loc, ended = self._path(x)
        fn = getattr(self.distribution, name)
        if not ended.any():
            return np.asarray(fn(self.threshold, loc, self.sigma), dtype=float)
        with np.errstate(all="ignore"):
            p = self.distribution.ff(self.threshold, _NEXT_TO_0, self.sigma)
        sure = (float(np.ravel(p)[0]) >= 0.5) == name.endswith("ff")
        if name.startswith("log"):
            limit = 0.0 if sure else -np.inf
        else:
            limit = 1.0 if sure else 0.0
        out = np.full(loc.shape, limit)
        if not ended.all():
            out[~ended] = fn(self.threshold, loc[~ended], self.sigma)
        return out

    def degradation_quantile(
        self, p: npt.ArrayLike, x: npt.ArrayLike
    ) -> npt.NDArray:
        """
        The ``p``-quantile of the destructive measurement at time ``x`` (the
        fitted degradation distribution ``dist(loc(x), sigma)``).

        Parameters
        ----------
        p : float or array_like
            Probability (or probabilities) in ``(0, 1)``.
        x : float or array_like
            Time(s) at which to read the degradation distribution; a
            scalar ``x`` gives a scalar result.
        """
        loc, ended = self._path(x)
        with np.errstate(all="ignore" if ended.any() else None):
            out = np.asarray(
                self.distribution.qf(p, loc, self.sigma), dtype=float
            )
        # (0 but for the location's own 1e-300)
        out = np.where(ended & (np.abs(out) < 1e-200), 0.0, out)
        return out[0] if np.ndim(x) == 0 else out

    def median_degradation(self, x: npt.ArrayLike) -> npt.NDArray:
        """Median destructive measurement at time ``x``."""
        return self.degradation_quantile(0.5, x)

    # -- induced lifetime distribution at the threshold -------------------

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        """Failure (CDF) of the lifetime induced by crossing the threshold."""
        # failed once degradation exceeds the threshold, or falls below it
        return self._at_threshold(
            "sf" if self.direction == "increasing" else "ff", x
        )

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """Reliability of the induced lifetime distribution, from the
        distribution's own survival (or failure, for increasing
        degradation), exact where ``ff`` rounds to 1."""
        return self._at_threshold(
            "sf" if self.direction == "decreasing" else "ff", x
        )

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike) -> npt.NDArray:
        """Cumulative hazard of the induced lifetime distribution, ``-log
        sf`` from the distribution's own log survival (or log failure, for
        increasing degradation), so it stays exact far into the tail,
        where ``sf`` underflows."""
        name = "log_sf" if self.direction == "decreasing" else "log_ff"
        with np.errstate(divide="ignore"):
            out = self._at_threshold(name, x)
        # 0.0 - log, not -log: where sf is 1, -log(1) is -0.0 (#746).
        return 0.0 - out

    @keeps_query_shape
    def df(self, x: npt.ArrayLike) -> npt.NDArray:
        """
        Density of the induced lifetime distribution (finite-difference of the
        CDF, or of the survival past the median, where the CDF nears 1 and
        its difference loses its digits; the closed form depends on the time
        transform).
        """
        x = np.asarray(x, dtype=float)
        # Steps of a millionth of the time (of 1e-6 at 0 only): steps of
        # at least 1e-6 were most of a time measured in millionths of the
        # unit, and the density moved with the unit.
        h = np.where(x != 0, np.abs(x), 1.0) * 1e-6
        lower = self.ff(x - h)
        change = np.where(
            lower > 0.5,
            self.sf(x - h) - self.sf(x + h),
            self.ff(x + h) - lower,
        )
        return change / (2.0 * h)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike) -> npt.NDArray:
        """
        Hazard of the induced lifetime distribution, ``df / sf`` (``inf``
        where no unit is left above the threshold).
        """
        sf = np.asarray(self.sf(x), dtype=float)
        df = np.asarray(self.df(x), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sf > 0, df / np.where(sf > 0, sf, 1.0), np.inf)

    #: The time range the quantile search covers, as ``log t``: the
    #: induced ``ff`` at its ends stands for its limits at 0 and infinity.
    _LOG_T_RANGE = (-700.0, 700.0)

    def _ff_limits(self) -> tuple[float, float]:
        """The induced ``ff`` at the ends of the time range (#666),
        refusing a fit whose ``ff`` falls with time: the fitted location
        moves away from the threshold, so the induced lifetime is not a
        distribution and has no quantiles."""
        lo, hi = np.exp(self._LOG_T_RANGE)
        with np.errstate(all="ignore"):
            f_lo, f_hi = np.asarray(self.ff([lo, hi]), dtype=float)
        if f_hi < f_lo:
            raise ValueError(
                "The fitted degradation moves away from the threshold "
                f"(slope {self.beta[1]:.6g} on {self.transform} time, "
                f"direction {self.direction!r}), so the probability of "
                "having crossed it falls with time: the induced lifetime "
                "is not a distribution, and has no quantiles, mean or "
                "random draws. Check the direction and the threshold."
            )
        return float(f_lo), float(f_hi)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """
        Quantile (inverse CDF) of the induced lifetime: the earliest time
        by which a fraction ``p`` of the units has crossed the threshold
        (#666). ``ff`` is monotone in time, so it is found by bisection.
        It is 0 for a ``p`` at or below the fraction already past the
        threshold at time 0 and ``inf`` for one the fit never reaches
        (``ff`` levelling off below 1, as with a ``reciprocal``
        transform); ``nan`` for a missing ``p``, and ``nan`` with a
        warning for one outside [0, 1], as every model's ``qf``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
        >>> model = DestructiveDegradation.fit(x, y, threshold=20)
        >>> model.qf([0.1, 0.5]).round(2)
        array([46.17, 49.97])
        """
        p = np.asarray(p, dtype=float)
        p = np.where(warn_outside_unit_interval(p), np.nan, p)
        f_lo, f_hi = self._ff_limits()
        out = np.where(p <= f_lo, 0.0, np.inf)
        inner = (p > f_lo) & (p <= f_hi) & (p < 1.0)
        out = np.where(np.isnan(p), np.nan, out)
        if inner.any():
            target = p[inner]
            a = np.full(target.shape, self._LOG_T_RANGE[0])
            b = np.full(target.shape, self._LOG_T_RANGE[1])
            # ``ff(exp(a)) < target <= ff(exp(b))`` throughout
            with np.errstate(all="ignore"):
                for _ in range(80):
                    mid = 0.5 * (a + b)
                    up = np.asarray(self.ff(np.exp(mid)), float) >= target
                    b = np.where(up, mid, b)
                    a = np.where(up, a, mid)
            out[inner] = np.exp(b)
        return out

    def mean(self) -> float:
        """
        Mean of the induced lifetime, the integral of ``sf`` (#666);
        ``inf`` when ``ff`` levels off below 1, so that some units never
        cross the threshold.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
        >>> model = DestructiveDegradation.fit(x, y, threshold=20)
        >>> round(model.mean(), 2)
        49.97
        """
        from scipy.integrate import quad

        _, f_hi = self._ff_limits()
        if f_hi < 1.0:
            return np.inf
        # Integrate where ``sf`` falls (between its extreme quantiles,
        # split at the interior ones), adding the stretch before it, where
        # ``sf`` is 1 to within the tail probability.
        qs = np.asarray(
            self.qf([1e-12, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1 - 1e-10]),
            dtype=float,
        )
        if not np.isfinite(qs[-1]):
            return np.inf
        edges = np.unique(qs)
        total = float(qs[0])
        for a, b in zip(edges[:-1], edges[1:]):
            val, _ = quad(
                lambda t: float(np.ravel(self.sf(t))[0]),
                float(a),
                float(b),
                limit=200,
            )
            total += val
        return total

    def random(
        self, size: int, random_state: int | None = None
    ) -> npt.NDArray:
        """
        Draw lifetimes from the induced lifetime distribution (#666), by
        inverting ``ff`` at uniform draws (:meth:`qf`): a draw is 0 for a
        unit already past the threshold at time 0, and ``inf`` for one
        that never crosses it.

        Parameters
        ----------
        size : int
            Number of draws.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for reproducible draws. ``None`` (the
            default) seeds from numpy's global RNG, so ``np.random.seed``
            controls it.
        """
        rng = as_generator(random_state)
        return np.asarray(self.qf(rng.uniform(size=size)), dtype=float)

    # -- information criteria (#711) --------------------------------------

    def _ic_sample_size_from_data(self) -> float:
        if self.data is None:
            raise ValueError(
                "This destructive degradation model was restored from a "
                "dict saved without its data, so it has no sample size for "
                "bic or aic_c; refit it to the data."
            )
        c = np.asarray(self.data["c"])
        return ic_sample_size(c, np.ones(c.shape[0]))

    def bic(self) -> float:
        """
        The Bayesian information criterion, ``k ln n + 2 neg_ll()``, with
        ``k = 3`` (the location's intercept and slope and the scale
        ``sigma``) and ``n`` the number of measurements that are not
        right-censored, the rule of every SurPyval BIC (all of them when
        every measurement is right-censored). Lower is better.

        Examples
        --------
        The same strength data fitted with a lognormal and a normal
        response (``neg_ll``, ``aic`` and ``bic`` rank them alike):

        >>> import numpy as np
        >>> from surpyval import Normal
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
        >>> lognormal = DestructiveDegradation.fit(x, y, threshold=20)
        >>> normal = DestructiveDegradation.fit(
        ...     x, y, threshold=20, distribution=Normal
        ... )
        >>> round(lognormal.bic(), 2), round(normal.bic(), 2)
        (112.14, 118.46)
        """
        return float(super().bic())

    # -- confidence bounds ------------------------------------------------

    @keeps_query_shape
    def cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        n_boot: int = 1000,
        random_state: int | None = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Confidence bounds on the induced lifetime function ``on``.

        ``method="bootstrap"`` (the default): units are resampled with
        replacement (each carrying its own ``(x, y, c)``) and the whole fit
        is rerun, folding the estimation uncertainty into the band.
        Percentile bounds are returned.

        ``method="bca"``: Efron's bias-corrected and accelerated (BCa)
        interval of the same refits (Efron 1987; Efron & Tibshirani 1993,
        ch. 14), its bias correction from the share of refits below the
        estimate, its acceleration from the jackknife over the same units
        (the fit rerun with each unit left out in turn).

        ``method="wald"`` and ``method="lr"``: with a location-scale
        degradation distribution the failure probability depends on the
        parameters only through the standardised distance to the threshold,
        ``z(t) = (h(D_f) - beta0 - beta1 phi(t)) / sigma`` (``h`` the log for
        a ``LogNormal`` response), so each is a bound on ``z(t)`` mapped
        through the distribution (Meeker & Escobar 1998, sections 21.3 and
        21.5): the Wald bound from the inverse observed information by the
        delta method, the likelihood-ratio bound the extreme of ``z(t)``
        over the likelihood-ratio region (section 8.3.2).

        Parameters
        ----------
        x : array_like
            Times at which to evaluate the bound(s).
        on : {'sf', 'ff', 'Hf'}, optional
            The lifetime function to bound (``'R'`` and ``'F'`` are
            accepted for ``'sf'`` and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            Total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis, with
            ``alpha_ci / 2`` in each tail. Default ``'two-sided'``.
        n_boot : int, optional
            Number of bootstrap resamples. Default 1000.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for the resampling. ``None`` (the default) seeds
            from numpy's global RNG, so ``np.random.seed`` controls it.
        method : {'bootstrap', 'wald', 'lr', 'bca'}, optional
            The kind of bound, as above. Default ``'bootstrap'``.
        """
        # 'R' and 'F' are the aliases every other ``cb`` takes; they
        # were refused here (#416).
        method = check_bound_method(
            self, "cb", method, ("bootstrap", "wald", "lr", "bca")
        )
        check_option("on", on, ("sf", "R", "ff", "F", "Hf"))
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if method not in ("bootstrap", "bca"):
            from . import _destructive_bounds

            return _destructive_bounds.cb(self, x, on, method, alpha_ci, bound)
        from ._destructive_bounds import resampling

        rs = resampling(self)
        fits = bootstrap_draws(
            rs, lambda m: getattr(m, on)(x), n_boot, random_state
        )
        draws = fits.values
        if not len(draws):
            raise RuntimeError("every bootstrap resample failed to fit")
        fits.warn(
            advice="treat the bounds as rough; more specimens, or more of "
            "them failing within the test, would settle them",
        )
        if method == "bootstrap":
            warn_end_refits(draws, alpha_ci, bound)
            return percentile_bounds(draws, alpha_ci, bound)
        from surpyval.univariate._refit_bounds import bca_bounds

        jack, weights = jackknife_draws(rs, lambda m: getattr(m, on)(x))
        estimate = getattr(self, on)(x)
        return bca_bounds(
            draws,
            estimate,
            jack,
            weights,
            alpha_ci,
            bound,
            alternative="method='lr'",
        )

    @property
    def parameter_names(self) -> list[str]:
        """The names of :attr:`params`, which :meth:`param_cb` takes: the
        intercept and slope of the location on the transformed time, and
        the scale."""
        return ["beta0", "beta1", "sigma"]

    @property
    def params(self) -> npt.NDArray:
        """The estimated parameters, ``[beta0, beta1, sigma]``."""
        return np.array([*self.beta, self.sigma], dtype=float)

    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        n_boot: int = 1000,
        random_state: Any = None,
        method: str = "wald",
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a parameter of the degradation, one of
        :attr:`parameter_names`: ``beta0`` or ``beta1``, or ``sigma`` (the
        Wald bound on its log).

        ``method`` is ``"wald"`` (the default), from the inverse observed
        information, or ``"lr"``, the profile likelihood (Meeker and Escobar
        1998, section 8.3), each with a location-scale degradation
        distribution; and for ``beta0`` and ``beta1`` also ``"bootstrap"``
        and ``"bca"``, which resample the specimens and refit.

        With few specimens every bound on ``sigma`` is too low and too
        narrow, as the maximum likelihood estimate of a spread is low: with
        a normal distribution, a 90% ``"wald"`` interval holds it 84% of the
        time with 20 specimens and 87% with 40, and an ``"lr"`` one 86% and
        88%. A resample repeats specimens, so its estimate is lower still,
        and a bootstrap's interval would hold it 69% of the time with 20 and
        77% with 40: none is offered.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
        >>> model = DestructiveDegradation.fit(x, y, threshold=20)
        >>> model.param_cb("beta1", method="wald").round(4)
        array([-0.0229, -0.0185])
        >>> model.param_cb("sigma", method="lr").round(4)
        array([0.0473, 0.0837])
        """
        check_alpha_ci(alpha_ci)
        check_option("name", name, tuple(self.parameter_names))
        method = self._check_bound(
            "param_cb", method, alpha_ci, bound, spread=name == "sigma"
        )
        from ._destructive_bounds import param_bound

        return param_bound(
            self, name, method, alpha_ci, bound, n_boot, random_state
        )

    @keeps_query_shape
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        n_boot: int = 1000,
        random_state: Any = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantiles :meth:`qf` of the induced life
        (the B10 life at ``p=0.1``), by the kinds of :meth:`cb`.

        The Wald bound is on the log of the time. A likelihood-ratio bound
        is ``inf`` above where the data do not rule out a degradation that
        never brings a fraction ``p`` to the threshold.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
        >>> model = DestructiveDegradation.fit(x, y, threshold=20)
        >>> model.quantile_cb(0.1, method="lr").round(2)
        array([43.25, 48.99])
        """
        check_alpha_ci(alpha_ci)
        method = self._check_bound("quantile_cb", method, alpha_ci, bound)
        u = np.asarray(p, dtype=float).reshape(-1)
        warn_outside_unit_interval(u, "quantile_cb", closed=False)
        # (0 and 1 are the ends of the support, which are not bounded)
        u = np.where((u > 0) & (u < 1), u, np.nan)
        from ._destructive_bounds import quantiles

        return self._life_bounds(
            lambda model: quantiles(model, u),
            [f"p = {v:g}" for v in u],
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )

    def mean_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        n_boot: int = 1000,
        random_state: Any = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        """
        Confidence bounds on :meth:`mean`, the mean of the induced life,
        as :meth:`quantile_cb` gives them on a quantile.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
        >>> model = DestructiveDegradation.fit(x, y, threshold=20)
        >>> model.mean_cb(method="wald").round(2)
        array([47.15, 52.95])
        """
        check_alpha_ci(alpha_ci)
        method = self._check_bound("mean_cb", method, alpha_ci, bound)
        return self._life_bounds(
            lambda model: model.mean(),
            ["the mean life"],
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
        )[0]

    def _check_bound(
        self,
        name: str,
        method: Any,
        alpha_ci: float,
        bound: str,
        spread: bool = False,
    ) -> str:
        """The kind of bound asked of the bound method ``name``; ``spread``
        is whether it is one on ``sigma``."""
        kinds: tuple[str, ...] = ("bootstrap", "wald", "lr", "bca")
        if name == "param_cb":
            kinds = ("wald", "lr", "bootstrap", "bca")
        refused = {}
        if spread:
            from ._destructive_bounds import has_a_scale

            kinds = ("wald", "lr")
            why = (
                "a resample repeats specimens, so its estimate of sigma is "
                "too low: a 90% interval held sigma 69% of the time with 20 "
                "specimens and 77% with 40",
                (
                    "method='wald' or method='lr'"
                    if has_a_scale(self)
                    else "the bounds on the life (cb, quantile_cb, mean_cb)"
                ),
            )
            refused = {"bootstrap": why, "bca": why}
        method = check_bound_method(self, name, method, kinds, **refused)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method, depth=1)
        check_alpha_ci(alpha_ci)
        return method

    def _life_bounds(
        self,
        function: Any,
        names: list,
        method: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The bounds of ``function(model)``, times of the induced life."""
        from surpyval._function_bounds import time_scale

        from . import _destructive_bounds as bounds_of

        # (refuses a fit whose life is not a distribution)
        hat = np.ravel(np.asarray(function(self), dtype=float))
        return bounds_of.bounds(
            self,
            lambda model: bounds_of.life(model, function, hat.size),
            hat.size,
            time_scale(method, hat),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            names,
        )

    # -- serialisation ----------------------------------------------------

    _model_tag = "DestructiveDegradationModel"
    _model_kind = "a destructive degradation model"
    _dict_notes = """
        The fit data ``(x, y, c)`` is stored along with the fitted
        parameters -- as ``DegradationModel`` stores its raw data -- so
        the restored model reproduces the original's predictions *and*
        its bootstrap :meth:`cb` (with the same ``random_state``,
        exactly). Dictionaries written before the fit data was stored
        still load; the model they give predicts, but its :meth:`cb`
        raises because there is no data to resample.
    """
    _fields = (
        Field("distribution", Codec(_name, _resolve_distribution)),
        Field("transform"),
        Field("direction"),
        Field("beta", TOLIST),
        Field("sigma", FLOAT),
        Field("threshold", FLOAT),
        # The key every model's dict stores it under (#605); "neg_ll" is
        # the key of a dict written before v0.23.
        Field("_neg_ll", FLOAT, default=np.nan, old_keys=("neg_ll",)),
        Field("transform_scores", Codec(_scores, RAW.load), default=None),
        Field("data", Codec(_data_lists, _data_arrays), default=None),
        Maximum(),
    )

    @classmethod
    def _from_fields(
        cls, values: dict[str, Any]
    ) -> DestructiveDegradationModel:
        return cls(
            distribution=values.pop("distribution"),
            transform=values.pop("transform"),
            direction=values.pop("direction"),
            beta=values.pop("beta"),
            sigma=values.pop("sigma"),
            threshold=values.pop("threshold"),
            data=values.pop("data"),
            neg_ll=values.pop("_neg_ll"),
            transform_scores=values.pop("transform_scores"),
        )

    def __repr__(self) -> str:
        return (
            "Destructive Degradation Model"
            "\n============================="
            "\nResponse distribution : {}"
            "\nTime transform        : {}"
            "\nDirection             : {}"
            "\nThreshold             : {:.6g}"
            "\nLocation              : {:.6g} + {:.6g}*{}"
            "\nScale (sigma)         : {:.6g}"
        ).format(
            self.distribution.name,
            _TRANSFORMS[self.transform][1],
            self.direction,
            self.threshold,
            self.beta[0],
            self.beta[1],
            _TRANSFORMS[self.transform][1],
            self.sigma,
        )


@refuses_fit_bayes(
    "DestructiveDegradation",
    (
        "no Bayesian target is written for it (each unit is measured once, "
        "so the path and the unit-to-unit spread are confounded but for the "
        "model's form, which the Laplace engine has not been checked on)"
    ),
    "Use fit and its bounds; for units measured repeatedly, "
    "WienerProcess.fit_bayes or GammaProcess.fit_bayes.",
)
class DestructiveDegradation_(FitterRepr):
    """
    Fitter for destructive degradation data (one destructive measurement per
    unit). Use the module-level singleton :data:`DestructiveDegradation`.
    """

    #: The ``repr`` (#614)
    fitter_kind = "destructive degradation fitter"

    def _neg_ll(
        self,
        dist: Any,
        phi_t: npt.NDArray,
        y: npt.NDArray,
        c: npt.NDArray,
        params: npt.NDArray,
    ) -> float:
        beta0, beta1, log_sigma = params
        sigma = np.exp(log_sigma)
        loc = beta0 + beta1 * phi_t
        if canonical_name(dist) in _UNITS and np.min(loc) <= 0:
            # No law there. (A Weibull's density is nan of itself; a Gamma's
            # or an InverseGaussian's is a number, of no meaning.)
            return np.nan
        return self._neg_ll_at(dist, loc, sigma, y, c)

    @staticmethod
    def _neg_ll_at(
        dist: Any,
        loc: npt.NDArray,
        sigma: float,
        y: npt.NDArray,
        c: npt.NDArray,
    ) -> float:
        """The negative log-likelihood of the locations ``loc``, whatever
        they are."""
        ll = 0.0
        obs = c == 0
        if obs.any():
            ll = ll + dist.log_df(y[obs], loc[obs], sigma).sum()
        rc = c == 1
        if rc.any():
            ll = ll + dist.log_sf(y[rc], loc[rc], sigma).sum()
        lc = c == -1
        if lc.any():
            ll = ll + dist.log_ff(y[lc], loc[lc], sigma).sum()
        return -ll

    def _fit_one(
        self,
        dist: Any,
        transform: str,
        x: npt.NDArray,
        y: npt.NDArray,
        c: npt.NDArray,
    ) -> tuple:
        phi = _TRANSFORMS[transform][0]
        phi_t = phi(x)
        # OLS initial values (on the log response for positive-support dists).
        resp = (
            np.log(y)
            if (canonical_name(dist) in _LOG_RESPONSE and np.all(y > 0))
            else y.astype(float)
        )
        A = np.column_stack([np.ones_like(phi_t), phi_t])
        coef, *_ = finite_lstsq(A, resp, rcond=None)
        resid = resp - A @ coef
        sigma0 = max(float(np.std(resid)), 1e-3)
        init = np.array([coef[0], coef[1], np.log(sigma0)])

        with np.errstate(all="ignore"):

            def fun(p: npt.NDArray) -> float:
                return self._neg_ll(dist, phi_t, y, c, p)

            def anywhere(p: npt.NDArray) -> float:
                # (a search may pass through where there is no law)
                loc = p[0] + p[1] * phi_t
                return self._neg_ll_at(dist, loc, np.exp(p[2]), y, c)

            res = minimize(anywhere, init, method="Nelder-Mead")
            res2 = minimize(anywhere, res.x, method="BFGS")
            res = res2 if res2.success else res
            if canonical_name(dist) in _UNITS:
                res.fun = fun(res.x)
                res = self._in_any_unit(dist, phi_t, y, c, (fun, res))

        beta = res.x[:2]
        sigma = float(np.exp(res.x[2]))
        return beta, sigma, float(res.fun), res, fun

    def _in_any_unit(
        self,
        dist: Any,
        phi_t: npt.NDArray,
        y: npt.NDArray,
        c: npt.NDArray,
        search: tuple,
    ) -> Any:
        """The answer of ``search`` (its likelihood and its result), or, where
        that did not end at a peak, the answer of one with the measurements
        in units of their geometric mean.

        The search starts sigma at the scatter of the measurements, which is
        right for a scale. For a Weibull response, whose sigma is a shape,
        that is a shape of 3e5 for readings in millions, where the
        likelihood is 0 to a double. The second search is the same whatever
        the data were read in; which of the two answers is kept can depend
        on it, among those within 1e-6 of each other. ``own`` of the result
        has the likelihood and the answer in the search's units, and the
        unit of each parameter."""
        fun, res = search
        level, scale, start = _UNITS[canonical_name(dist)]
        log_unit = float(np.mean(np.log(y)))
        own = np.exp(np.log(y) - log_unit)

        def fun_own(p: npt.NDArray) -> float:
            return self._neg_ll(dist, phi_t, own, c, p)

        unit = np.array([np.exp(level * log_unit)] * 2 + [scale * log_unit])
        settled = False
        if np.isfinite(res.fun):
            at = np.r_[res.x[:2] / unit[:2], res.x[2] - unit[2]]
            before = float(fun_own(at))
            here, peak = verify_or_polish(
                fun_own,
                OptimizeResult(x=at, fun=before),
                len(y),
                numerical=True,
            )
            checked, settled = verify_or_polish(
                fun, res, len(y), numerical=True
            )
            if peak:
                # The check allows a slope that a long ridge (a Gamma's) can
                # rise by 1e-3 on: here a search goes to its end
                on = minimize(fun_own, here.x, method="BFGS")
                if np.isfinite(on.fun) and on.fun < here.fun - 1e-6:
                    here = on
                # a higher point is the answer, whichever step came to it
                settled = settled and not here.fun < before - 1e-6
            if peak and settled:
                res.settled = checked is res
                return res
            if peak:
                at = _in_unit(here.x, unit)
                return OptimizeResult(
                    x=at, fun=float(fun(at)), own=(fun_own, here, unit)
                )

        first, last = float(np.min(phi_t)), float(np.max(phi_t))
        A = np.column_stack([np.ones_like(phi_t), phi_t])
        coef, *_ = finite_lstsq(A, own, rcond=None)
        mean = np.maximum(A @ coef, 0.02)
        sigma = start(mean, max(float(np.std(np.log(own / mean))), 1e-3))
        ends = np.maximum(coef[0] + coef[1] * np.array([first, last]), 0.02)
        if level == 0.0:
            # (the location is the mean times the rate)
            ends = ends * sigma

        def path(u: npt.NDArray) -> npt.NDArray:
            # by the logs of its locations at the first and the last time,
            # it is above 0 at each (by more than its rounding)
            low, high = np.exp(np.maximum(u[:2], np.log(1e-9)))
            slope = (high - low) / (last - first) if last > first else 0.0
            return np.array([low - slope * first, slope, u[2]])

        def by_ends(u: npt.NDArray) -> float:
            return fun_own(path(u))

        u0 = np.log(np.r_[ends, sigma])
        nm = minimize(by_ends, u0, method="Nelder-Mead")
        bfgs = minimize(by_ends, nm.x, method="BFGS")
        end = bfgs if np.isfinite(bfgs.fun) and bfgs.fun <= nm.fun else nm
        found = OptimizeResult(x=path(end.x), fun=float(end.fun))
        at = _in_unit(found.x, unit)
        value = float(fun(at))
        if not np.isfinite(value) or value > res.fun + 1e-6:
            return res
        if value > res.fun - 1e-6:
            # as high, but for the search's own digits: it is the answer only
            # where it can be checked, and the one before could not be
            if (
                settled
                or not verify_or_polish(
                    fun_own, found, len(y), numerical=True
                )[1]
            ):
                return res
        return OptimizeResult(x=at, fun=value, own=(fun_own, found, unit))

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str = "x",
        y_col: str = "y",
        c_col: str | None = None,
        **fit_options: Any,
    ) -> DestructiveDegradationModel:
        """
        Fit a destructive degradation model from the columns of a
        :class:`pandas.DataFrame`, with the argument names of
        ``DegradationAnalysis.fit_from_df``.

        Parameters
        ----------
        df : pandas.DataFrame
            One row per unit tested.
        x_col : str, optional
            Column of the measurement times. Defaults to ``"x"``.
        y_col : str, optional
            Column of the measurements. Defaults to ``"y"``.
        c_col : str, optional
            Column of the measurements' censoring flags. Default all
            observed.
        **fit_options
            Remaining arguments passed to :meth:`fit`: ``threshold``
            (required), and optionally ``distribution``, ``transform`` and
            ``direction``.

        Returns
        -------
        DestructiveDegradationModel
            The model :meth:`fit` returns for the same arrays.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> age = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> df = pd.DataFrame({
        ...     "age": age,
        ...     "strength": np.exp(4.0 - 0.02 * age + rng.normal(0, 0.1, 24)),
        ... })
        >>> model = DestructiveDegradation.fit_from_df(
        ...     df, x_col="age", y_col="strength", threshold=20
        ... )
        >>> model.sf([50, 80]).round(4)
        array([0.4956, 0.    ])
        """
        return fit_from_columns(self, locals())

    @takes_unit
    @refuses_surpyval_data_with(
        "DestructiveDegradation.fit takes arrays, not a SurpyvalData: x the "
        "age of each specimen, y its reading, and c the reading's own "
        "censoring."
    )
    def fit(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        threshold: float,
        c: npt.ArrayLike | None = None,
        distribution: Any = LogNormal,
        transform: str = "linear",
        direction: str = "auto",
    ) -> DestructiveDegradationModel:
        r"""
        Fit a destructive degradation model.

        Parameters
        ----------
        x : array_like
            Measurement time of each unit (one value per unit).
        y : array_like
            The destructive degradation measurement of each unit.
        threshold : float
            The degradation level ``D_f`` at which a unit is deemed failed.
        c : array_like, optional
            Censoring of each *measurement* (not the time): ``0`` observed,
            ``1`` right-censored (e.g. did not break at the maximum load),
            ``-1`` left-censored (below the test floor). Default all observed.
        distribution : Parametric or str, optional
            Location-scale response distribution -- ``LogNormal`` (default,
            positive response), ``Normal``, or another such as
            ``Logistic`` or ``LogLogistic`` -- as the object or its name.
            A distribution with positive support needs every measurement
            positive. The location of a ``Weibull``, ``LogLogistic``,
            ``Gamma`` or ``InverseGaussian`` is above 0: where a falling
            path comes to 0 the response is 0, and every unit has failed.
        transform : str, optional
            Time transform :math:`\varphi(t)` for the location: ``"linear"``,
            ``"log"``, ``"sqrt"``, ``"reciprocal"``, or ``"best"`` to pick the
            transform with the lowest AICc.
        direction : {'auto', 'increasing', 'decreasing'}, optional
            Whether degradation moves *up* toward the threshold (wear) or
            *down* toward it (strength loss). ``"auto"`` infers it from the
            sign of the time-degradation trend.

        Returns
        -------
        DestructiveDegradationModel
            The fitted model, whose life-distribution methods (``sf``,
            ``ff``, ...) give the probability of having crossed
            ``threshold`` by each time.

        Raises
        ------
        NoFiniteMaximumError
            (A ``ValueError``.) The measurements are proven to leave the
            likelihood without a maximum: they all lie on one path
            (noise-free readings), or were all made at one time, or the
            censored ones let the path run off; or, with a Weibull or
            LogLogistic response, the best path is at 0 at the first or
            the last time, where every reading is below a level.

        Warns
        -----
        UserWarning
            "No finite maximum" when every measurement lies on the fitted
            path but for rounding: the fitted spread is then 0 to the
            precision of the fit, and ``sigma`` is meaningless; the model's
            ``maximum`` is ``"no finite maximum"``. Otherwise, with a
            Normal, LogNormal, Logistic, Gumbel or GumbelLEV response (and
            a Weibull or LogLogistic one measured at two times), the answer
            is proven to be the maximum, and ``maximum`` is ``"verified"``.
            Any other is checked as one (a zero gradient and a
            positive-definite Hessian of the likelihood in ``(beta0, beta1,
            log sigma)``): ``maximum`` is ``"not proven"``, or
            ``"unverified"`` with a warning that the fit "did not reach a
            verified maximum".

        Examples
        --------
        Six units broken at each of four ages; strength falls
        log-linearly with age, and a unit has failed once its strength
        is below 20:

        >>> import numpy as np
        >>> from surpyval.degradation import DestructiveDegradation
        >>> rng = np.random.default_rng(1)
        >>> x = np.repeat([10.0, 20.0, 30.0, 40.0], 6)
        >>> y = np.exp(4.0 - 0.02 * x + rng.normal(0, 0.1, 24))
        >>> model = DestructiveDegradation.fit(x, y, threshold=20)
        >>> model
        Destructive Degradation Model
        =============================
        Response distribution : LogNormal
        Time transform        : t
        Direction             : decreasing
        Threshold             : 20
        Location              : 4.02814 + -0.0206616*t
        Scale (sigma)         : 0.0612395
        >>> model.sf([50, 80]).round(4)
        array([0.4956, 0.    ])
        """
        dist = _resolve_distribution(distribution)
        require_distribution(dist, "DestructiveDegradation.fit")
        # Bad input used to fit silently to nonsense or fail deep inside
        # the least-squares start (``LinAlgError: SVD did not converge``,
        # with LAPACK noise on stderr); it is refused up front instead.
        x, y, c = validate_xy(
            x,
            y,
            (
                np.zeros(np.size(x), dtype=int)
                if c is None
                else np.asarray(c, dtype=int)
            ),
            i_name="c",
        )
        if x.shape[0] < 3:
            raise ValueError(
                "destructive degradation needs at least 3 units to identify "
                "the trend and scale"
            )
        if not np.isin(c, (-1, 0, 1)).all():
            raise ValueError(
                "c must be 0 (observed), 1 (right) or -1 (left): it flags "
                "the reading y, and no degradation model takes a reading "
                "known only to lie in a range (2)."
            )
        if isinstance(threshold, np.ndarray) and threshold.ndim == 0:
            threshold = threshold.item()
        if not isinstance(threshold, Number) or not np.isfinite(threshold):
            raise ValueError("threshold must be a finite number")
        if dist.support[0] >= 0 and np.any(y <= 0):
            raise ValueError(
                "the {} response distribution has positive support, but "
                "some measurements are zero or negative; use a "
                "distribution on the real line (e.g. Normal) for this "
                "response".format(dist.name)
            )

        wanted = refusal_wanted()
        if wanted and np.unique(x).size < 2:
            none = _refusal(dist, "linear", x, y, c)
            if none is not None:
                raise none[1]
        if direction == "auto":
            # Direction from the sign of the (raw-time) trend in the data.
            obs = c == 0
            xt, yt = (x[obs], y[obs]) if obs.sum() >= 3 else (x, y)
            slope = np.polyfit(xt, yt, 1)[0]
            direction = "increasing" if slope >= 0 else "decreasing"
        else:
            check_option(
                "direction", direction, ("auto", "increasing", "decreasing")
            )

        if transform == "best":
            refused = []
            scores = {}
            fits = {}
            n = x.shape[0]
            for name in _TRANSFORMS:
                if not _transform_ok(name, x):
                    continue  # e.g. log(t) or 1/t with a time of zero
                none = _refusal(dist, name, x, y, c) if wanted else None
                if none is not None:
                    if none[0] == "law":
                        # it fits better than any other transform can
                        raise none[1]
                    refused.append(none[1])
                    continue
                try:
                    beta, sigma, nll, res, fun = self._fit_one(
                        dist, name, x, y, c
                    )
                except Exception:
                    continue
                k = 3
                aic = 2 * k + 2 * nll
                aicc = (
                    aic + (2 * k**2 + 2 * k) / (n - k - 1)
                    if n - k - 1 > 0
                    else aic
                )
                scores[name] = aicc
                fits[name] = (beta, sigma, nll, res, fun)
            if refused and not fits:
                raise refused[0]
            if not fits:
                raise RuntimeError("no time transform could be fit")
            best = min(scores, key=lambda k: scores[k])
            beta, sigma, nll, res, fun = fits[best]
            transform = best
            transform_scores = scores
        else:
            check_option(
                "transform", transform, (*sorted(_TRANSFORMS), "best")
            )
            if not _transform_ok(transform, x):
                raise ValueError(
                    "the {!r} time transform, {}, is not finite at every "
                    "measurement time (it needs positive times); use "
                    "another transform or drop the non-positive "
                    "times".format(transform, _TRANSFORMS[transform][1])
                )
            none = _refusal(dist, transform, x, y, c) if wanted else None
            if none is not None:
                raise none[1]
            beta, sigma, nll, res, fun = self._fit_one(
                dist, transform, x, y, c
            )
            transform_scores = None

        def build(beta: npt.NDArray, sigma: float, nll: float) -> Any:
            return DestructiveDegradationModel(
                distribution=dist,
                transform=transform,
                direction=direction,
                beta=beta,
                sigma=sigma,
                threshold=threshold,
                data={"x": x, "y": y, "c": c},
                neg_ll=nll,
                transform_scores=transform_scores,
            )

        model = build(beta, sigma, nll)
        if _warn_if_noise_free(model, x):
            model.maximum = "no finite maximum"
            return model
        # what the search reached, checked as a maximum (#564), in the
        # space it searched: (beta0, beta1, log sigma)
        v, maximum, gap = self._verified(dist, transform, (x, y, c), fun, res)
        if not np.array_equal(v, res.x):
            # polished to a better point
            model = build(v[:2], float(np.exp(v[2])), float(fun(v)))
        model.maximum, model.maximum_gap = maximum, gap
        return model

    def _verified(
        self, dist: Any, transform: str, data: tuple, fun: Any, res: Any
    ) -> tuple[npt.NDArray, str, float | None]:
        """What the search reached: its answer, or a higher point next to
        it, its ``maximum``, and its ``maximum_gap`` where it is proven."""
        x, y, c = data
        if not estimates_only_active():
            phi = _TRANSFORMS[transform][0](x)
            with np.errstate(all="ignore"):
                proven = verify(dist, phi, y, c, res.x)
            if proven is not None:
                return proven[0], reached(True, proven=True), proven[1]
        if res.get("settled", False):
            # (checked as below already)
            return res.x, reached(True), None
        fun, res, unit = res.get("own", (fun, res, None))
        v, maximum = verified_search(
            fun, res, x.shape[0], "The destructive degradation fit"
        )
        return v if unit is None else _in_unit(v, unit), maximum, None


#: Singleton fitter -- call ``DestructiveDegradation.fit(...)``.
DestructiveDegradation = DestructiveDegradation_()
