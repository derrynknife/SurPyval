"""The bootstrap bounds of a fitted parametric regression model
(``method="bootstrap"`` and ``method="bca"`` on ``cb``, ``param_cb``,
``quantile_cb``, the mean and restricted-mean bounds and ``cb_tvc``).

The bootstrap is the case (unit) bootstrap (Efron 1981, "Censored data
and the bootstrap", JASA 76; Efron & Tibshirani 1993, ch. 13; Davison &
Hinkley 1997, sections 3.5 and 7.2): the units are drawn with
replacement, each with its covariates, time or interval, censoring,
truncation window and weight (a row of count ``n`` is ``n`` units), and
the same model is refitted to each resample (``surpyval._bootstrap``).
Nothing is simulated from the model, so left- and interval-censored data
are resampled as they are, and a fit with sampling weights is resampled
as any other.

``method="bootstrap"`` is the percentile interval of the refits;
``method="bca"`` the BCa interval (Efron 1987; Efron & Tibshirani 1993,
ch. 14; Davison & Hinkley 1997, section 5.3), its acceleration from the
jackknife on the same units. Neither is chosen by its coverage.

:class:`ResampleDesign`, the conditional parametric resampling of
Davison & Hinkley's Algorithm 3.3, is kept for the goodness-of-fit
bootstraps (``surpyval.diagnostics``), whose null distribution is the
fitted model's.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval._bootstrap import (
    INSTEAD,
    REFIT_ERRORS,
    Resample,
    Resampling,
    bca_interval,
    bootstrap_draws,
    check_n_boot,
    jackknife_acceleration,
    jackknife_draws,
    kept_jackknife_fits,
    percentile_interval,
    warn_jackknife,
)
from surpyval.utils.no_maximum import quiet_maximum_warnings
from surpyval.utils.shapes import covariate_rows
from surpyval.utils.validation import check_bound_method
from surpyval.utils.warnings import caller_stacklevel

from ._aliasing import covariate_columns
from ._prediction import times_at_hazard

__all__ = ["REFIT_ERRORS", "check_n_boot"]


def bound_method(
    owner: Any, name: str, method: str | None, bca: bool = False
) -> str:
    """The bound ``method`` asks ``owner``'s bound method ``name`` for:
    ``"wald"`` (the default, ``None``, #655), ``"lr"`` (or one of its
    aliases), ``"bootstrap"`` (the percentile interval), and ``"bca"``
    where the caller offers it (``bca=True``), read and refused by
    :func:`~surpyval.utils.validation.check_bound_method`."""
    from ._inference import offered_without_data

    if method is None and getattr(owner, "_by_moments", False):
        # (the default is asked for, and refused with the ones to name)
        method = "wald"
    offered = ("wald", "lr", "bootstrap") + (("bca",) if bca else ())
    offered, reasons = offered_without_data(owner, name, offered)
    return check_bound_method(owner, name, method, offered, **reasons)


@dataclass
class _Fit:
    """A refit: its parameters (as the model reports its own,
    ``_eval_params``), the covariate point its baseline is at, what its
    fit reached, and its parameters with those that ran off at their
    limits (:func:`_at_limits`), which ``param_cb`` reads (its functions,
    ``cb`` and the rest, are of the refit as returned, as the Cox
    bootstraps' curves are, #1683)."""

    params: npt.NDArray
    center: Any
    maximum: Any
    limits: npt.NDArray | None = None
    held_at: float | None = None


@dataclass
class Refits:
    """The refits of one bootstrap of a model (``draws``, the engine's)
    and what they are of."""

    model: Any
    #: What the refits are of (``_covariance_point`` of the model).
    point: tuple
    draws: Any

    @property
    def params(self) -> npt.NDArray:
        """``(n_kept, len(params))``: each kept refit's parameters."""
        k = self.model._eval_params().size
        return np.array([f.params for f in self.draws.fits]).reshape(-1, k)

    @property
    def centers(self) -> list:
        """The baseline point of each kept refit."""
        return [f.center for f in self.draws.fits]

    def warn(self, note: str = "", name: str = "cb") -> None:
        """One warning: that the model itself has no finite maximum, or
        what happened to its refits (:meth:`surpyval._bootstrap.Refits.warn`),
        with ``note`` (a parameter's refits with no value of it). It says
        to compare the bounds with the likelihood-ratio bound only where
        the bound method ``name`` offers it on this fit
        (:func:`no_refits_alternative`)."""
        if self.model.maximum == "no finite maximum":
            # On #583's test with 11 failures, such a fit's bootstrap
            # bounds closed onto its run-off estimate (#617; seen with the
            # parametric bootstrap this case bootstrap replaced).
            warnings.warn(
                "This model's likelihood has no finite maximum (as its fit "
                "warned), so the bootstrap bounds are about its meaningless "
                "estimate. They are not a confidence bound; the data do "
                "not determine the model (too few failures at some "
                "covariate values)" + note + ".",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        compare = (
            ", and compare them with method='lr', which needs no refits"
            if no_refits_alternative(self.model, name) == "method='lr'"
            else ""
        )
        self.draws.warn(
            advice="there are too few failures at some covariate values; "
            "treat the bounds as rough" + compare + note,
            likelihood=not getattr(self.model, "_by_moments", False),
        )


def no_refits_alternative(model: Any, name: str = "cb") -> str | None:
    """The bound that needs no refits which the bound method ``name`` of
    ``model`` offers, for the bootstrap's warnings (#1949): the
    likelihood-ratio bound, where it is offered; the Wald bound where it
    is not, for a fit with weights (whose Wald bound takes the robust
    covariance) or a mean on a baseline on the whole line of an additive
    hazards model; and ``None`` for a model that refuses the
    likelihood-ratio bound as a documented gap (``_lr_gap``), whose
    refusal names the bootstrap, not the Wald bound."""
    lr_gap = getattr(model, "_lr_gap", None)
    if callable(lr_gap) and lr_gap(name) is not None:
        return None
    if getattr(model, "_by_moments", False):
        return None
    if getattr(model, "weighted", False):
        return "method='wald'"
    whole_line = not np.isfinite(float(model.distribution.support[0]))
    if name == "mean_cb" and model._is_additive() and whole_line:
        return "method='wald'"
    return "method='lr'"


def _refuse_unresamplable(model: Any) -> None:
    """Refuse a model whose data a resample cannot be drawn from."""
    if getattr(model, "data", None) is None or model._restored:
        raise ValueError(
            "Bootstrap bounds need the data the model was fitted to, "
            "which a model restored from a dict does not keep; use "
            "method='wald'."
        )
    if model.is_tvc:
        raise ValueError(
            "Bootstrap bounds are not available for a model fitted to "
            "time-varying covariates: a resample would need each "
            "subject's covariate path, which the fit does not keep. "
            "Use method='wald' or method='lr'."
        )


def resampling(model: Any) -> Resampling:
    """The case bootstrap of ``model``: its rows' units drawn with
    replacement, each row with its covariates, time, censoring,
    truncation and weight, and the model refitted from its estimate."""
    _refuse_unresamplable(model)
    data = model.data
    n = np.asarray(data.n, dtype=float)
    x = np.asarray(data.x, dtype=float)
    c = np.asarray(data.c)
    Z = np.asarray(data.Z, dtype=float)
    t = np.asarray(data.t, dtype=float)
    truncated = bool(np.any(np.isfinite(t)))
    weighted = getattr(model, "weighted", False)
    w = None
    if weighted:
        # Scaled to sum to the units, as the fit uses them, so that the
        # refits do not depend on the scale of ``w``.
        w = np.asarray(data.w, dtype=float)
        w = w * (n.sum() / np.sum(n * w))
    p_hat = np.asarray(model._eval_params(), dtype=float)
    kwargs: dict[str, Any] = {
        "fixed": {
            k: v for k, v in model.fixed.items() if k != model.life_parameter
        }
        or None,
        # From the estimate: each resample's maximum is within sampling
        # error of it (a fit from ``init`` that is not verified also
        # searches from the default start).
        "init": None if model.aliased.size else p_hat,
    }
    if not model._is_accelerated_life():
        kwargs["center"] = model._has_center()
    if getattr(model, "_by_moments", False):
        # The same method: these take no start and hold no parameter
        kwargs = {"center": kwargs["center"], "how": model.how}

    columns = getattr(model, "feature_names", None)

    def refit(resample: Resample) -> _Fit:
        keep = resample.counts > 0
        extra: dict[str, Any] = {"n": resample.counts[keep]}
        if weighted:
            assert w is not None
            extra["w"] = w[keep]
        # (a fit from a DataFrame names its coefficients by their columns,
        # and ``fixed`` holds one by that name)
        with quiet_maximum_warnings(), covariate_columns(columns):
            fit = model.model.fit(
                x[keep],
                Z[keep],
                c=c[keep],
                t=t[keep] if truncated else None,
                **extra,
                **kwargs,
            )
        return _Fit(
            np.asarray(fit._eval_params(), dtype=float),
            fit.center,
            fit.maximum,
            _at_limits(fit),
            fit.held_at,
        )

    return Resampling(n, refit)


def _at_limits(fit: Any) -> npt.NDArray:
    """``fit``'s parameters (``_eval_params``) with each one its search
    found running off (``fit._runaway``, the verdict that makes its
    ``maximum`` "no finite maximum") as its fit recorded it
    (``verdict_limits``): under separation, a run-off of the linear
    predictor, each coefficient at the infinity on the side of its sign
    (Albert & Anderson 1984; ``surpyval._bootstrap.at_limit``, #1683),
    the baseline parameter the origin moves ``nan`` alone, the others
    keeping their values; where any other parameter runs off, every
    parameter ``nan``, a refit with no value of any (#1684). Not the
    point the search stopped at, which depends on the search's
    tolerance."""
    params = np.array(fit._eval_params(), dtype=float)
    for i, limit in (getattr(fit, "_runaway", None) or {}).items():
        params[i] = limit
    return params


def refits(model: Any, n_boot: Any, random_state: Any) -> Refits:
    """The bootstrap refits of ``model``: drawn, or those kept on the
    model for this ``n_boot`` and integer ``random_state`` while its
    parameters and data are as they are (``random_state=None`` or a
    ``Generator`` draws afresh each time, from that stream)."""
    from ._inference import _same_point

    n_boot = check_n_boot(n_boot)
    point = model._covariance_point(model._eval_params(), model.center)
    key = None
    if isinstance(random_state, (int, np.integer)) and not isinstance(
        random_state, bool
    ):
        key = (n_boot, int(random_state))
        kept = model._bootstrap_refits
        if kept is not None and key in kept:
            if _same_point(kept[key].point, point):
                return kept[key]
    draws = bootstrap_draws(resampling(model), None, n_boot, random_state)
    out = Refits(model, point, draws)
    if key is not None:
        if model._bootstrap_refits is None:
            model._bootstrap_refits = {}
        model._bootstrap_refits[key] = out
    return out


class ResampleDesign:
    """What a resample of ``model``'s data keeps: each unit's covariates,
    truncation window and censoring (a row with ``n = k`` is ``k``
    units)."""

    def __init__(self, model: Any) -> None:
        _refuse_unresamplable(model)
        data = model.data
        c = np.asarray(data.c)
        if np.any((c != 0) & (c != 1)):
            raise ValueError(
                "A resample simulated from the model takes exact and "
                "right-censored data (truncated or not); this model was "
                "fitted to left- or interval-censored data, whose "
                "inspection times a simulated resample would need and the "
                "data do not record."
            )
        # (the counts are whole numbers: the data handler requires it)
        units = np.repeat(np.arange(len(c)), np.asarray(data.n, dtype=int))
        self.x = np.asarray(data.x, dtype=float)[units]
        self.failed = c[units] == 0
        self.Z = np.asarray(data.Z, dtype=float)[units]
        t = np.asarray(data.t, dtype=float)[units]
        self.tl, self.tr = t[:, 0], t[:, 1]
        self.truncated = bool(
            np.any(np.isfinite(self.tl)) or np.any(np.isfinite(self.tr))
        )
        self._censoring_distribution()

    def _censoring_distribution(self) -> None:
        """The product-limit estimate of the censoring distribution (the
        censored units its events, the failed ones censored at their
        failure, each at risk from its entry): its distinct times and the
        probability at each, the rest of the mass at infinity.

        One sort and running counts, ``O(n log n)``: at a time ``s`` the
        units at risk are those that entered before it (``tl < s``) less
        those that left before it (``x < s``). A unit whose window does
        not open before it leaves (``tl`` not below ``x``, or missing) is
        never at risk, as in the direct count ``x >= s and tl < s``. The
        product runs in time order, so the estimate is the same, to the
        last bit, as counting every unit afresh at every time."""
        x, tl = self.x, self.tl
        times, d = np.unique(x[~self.failed], return_counts=True)
        with np.errstate(invalid="ignore"):
            window = tl < x
        entered = np.searchsorted(np.sort(tl[window]), times, side="left")
        left = np.searchsorted(np.sort(x[window]), times, side="left")
        at_risk = entered - left
        with np.errstate(divide="ignore", invalid="ignore"):
            # The probability of lasting to just before each time: the
            # running product, in time order, of 1 - d / at_risk.
            surv_before = np.cumprod(np.append(1.0, 1.0 - d / at_risk))
            mass = surv_before[:-1] * d / at_risk
        surv = float(surv_before[-1])
        self.censor_times = times
        # The mass at or after each time, and past the last (the tail).
        tail = max(surv, 0.0)
        self.censor_after = np.append(np.cumsum(mass[::-1])[::-1] + tail, tail)
        # Where each failed unit's censoring time may start.
        self.first_later = np.searchsorted(times, self.x[self.failed])

    def censoring(self, rng: np.random.Generator) -> npt.NDArray:
        """A censoring time for every unit: a censored unit's own, and for
        a failed unit one drawn from the censoring distribution given
        that it is at least the unit's failure time (infinite past the
        last censoring time)."""
        C = np.where(self.failed, np.inf, self.x)
        times, after = self.censor_times, self.censor_after
        if not times.size:
            return C
        # Inverse transform on the mass after the failure: the time j
        # with after[j + 1] < w <= after[j], or the tail (j = len(times)).
        w = (1.0 - rng.uniform(size=self.first_later.size)) * after[
            self.first_later
        ]
        j = np.searchsorted(-after, -w, side="right") - 1
        drawn = np.append(times, np.inf)[np.clip(j, 0, times.size)]
        C[self.failed] = drawn
        return C


def _times_at(
    model: Any,
    params: npt.NDArray,
    center: Any,
    H_target: npt.NDArray,
    Z: npt.NDArray,
) -> npt.NDArray:
    """The times at which ``model``'s cumulative hazard at ``params``
    reaches ``H_target``, row by row of ``Z``. A model whose cumulative
    hazard levels off (a cure fraction) inverts it itself
    (``_times_at_hazard``): a target it never reaches is an infinite
    time."""
    own = getattr(model, "_times_at_hazard", None)
    if own is not None:
        return np.asarray(own(params, center, H_target, Z), dtype=float)
    rows = np.asarray(model._centred(Z, center), dtype=float)
    return times_at_hazard(model, params, rows, H_target)


def _jackknife(model: Any) -> list:
    """The jackknife refits of ``model`` (:func:`jackknife_fits`), kept on
    the model beside its bootstrap refits while its parameters and data
    are as they are; a count of its failed refits is warned on every
    use."""
    from ._inference import _same_point

    point = model._covariance_point(model._eval_params(), model.center)
    kept = model._bootstrap_refits
    if kept is not None and "jackknife" in kept:
        if _same_point(kept["jackknife"][0], point):
            warn_jackknife(kept["jackknife"][1])
            return kept["jackknife"][1]
    fits = kept_jackknife_fits(resampling(model))
    if model._bootstrap_refits is None:
        model._bootstrap_refits = {}
    model._bootstrap_refits["jackknife"] = (point, fits)
    fits.warn()
    return fits


# -- the bounds --------------------------------------------------------------


def function_bounds(
    model: Any,
    fits: Refits,
    value: Callable[..., npt.NDArray],
    on: str | None,
    alpha_ci: float,
    bound: str,
    kind: str = "bootstrap",
    at_limits: bool = False,
    note: str = "",
    skip_missing: bool = False,
    instead: str = INSTEAD,
    names: Any = None,
    name: str = "cb",
) -> npt.NDArray:
    """The ``kind`` interval (``"bootstrap"``, the percentile interval,
    or ``"bca"``) of ``value(params, center)``, a function of the
    parameters (and of the covariate point the baseline is at, the
    model's by default) with one value per query point: over the refits,
    each at its own baseline point, about its value at the model's
    parameters. With ``on`` (``sf``, ``ff`` or ``Hf``), ``value`` is the
    cumulative hazard, and the one interval on it is carried to ``on``
    (``sf`` decreases in it, so its lower end is the hazard's upper).
    With ``at_limits``, each refit's parameters are read with those that
    ran off as their fit recorded them (``_Fit.limits``), and a refit
    with no value
    of the one parameter bounded (``nan``, #1684) left out of it; ``note``
    goes into the refits' warning. With ``skip_missing``, a value a refit
    does not define (``nan``) is left out of that value's interval, which
    is read from the refits (and its BCa acceleration from the jackknife
    refits) that define it, and refused past half of them, with the
    engine's warning (``percentile_interval(nan_skip=True)``,
    :func:`~surpyval.univariate._refit_bounds.bca_bounds`), which names
    each value by ``names`` (one per value, flattened; by default its
    index) and says to use ``instead`` (by default the engine's
    ``INSTEAD``). Its warnings name the bound that needs no refits which
    the bound method ``name`` offers (:func:`no_refits_alternative`)."""
    fits.warn(note, name)
    alternative = no_refits_alternative(model, name)

    def of(f: _Fit) -> npt.NDArray:
        return f.limits if at_limits and f.limits is not None else f.params

    p_hat = np.asarray(model._eval_params(), dtype=float)
    est = np.asarray(value(p_hat), dtype=float)
    shape = est.shape
    draws = np.empty((len(fits.centers),) + shape)
    with np.errstate(all="ignore"):
        for i, f in enumerate(fits.draws.fits):
            draws[i] = np.reshape(value(of(f), f.center), shape)
    left_out = 0
    if at_limits:
        lacking = np.isnan(draws.reshape(draws.shape[0], -1)).any(axis=1)
        draws, left_out = draws[~lacking], int(np.sum(lacking))
    flip = on == "sf" and bound != "two-sided"
    side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
    side = side if flip else bound
    missing = skip_missing and bool(np.isnan(draws).any())
    if kind == "bca":
        jack, weights = jackknife_draws(
            resampling(model),
            lambda f: np.ravel(value(of(f), f.center)),
            _jackknife(model),
        )
        if skip_missing:
            from surpyval.univariate._refit_bounds import bca_bounds

            cb = bca_bounds(
                draws,
                est,
                jack,
                weights,
                alpha_ci,
                side,
                names=names,
                instead=instead,
                alternative=alternative,
            )
        else:
            a = jackknife_acceleration(jack, weights).reshape(shape)
            cb = bca_interval(
                draws, est, a, alpha_ci, side, alternative, left_out
            )
    else:
        cb = percentile_interval(
            draws,
            alpha_ci,
            side,
            est,
            nan_skip=missing,
            instead=instead,
            names=names,
            alternative=alternative,
            left_out=left_out,
        )
    if on == "sf":
        if bound == "two-sided":
            cb = cb[..., ::-1]
        with np.errstate(over="ignore"):
            return np.exp(-cb)
    if on == "ff":
        with np.errstate(over="ignore"):
            return -np.expm1(-cb)
    return cb


def param_cb_bootstrap(
    model: Any,
    idx: int,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``param_cb(method=kind)``: the interval of the refits' parameter
    ``idx``. A held parameter's interval is its value, as for the Wald
    bound."""
    names = model.parameter_names
    if names[idx] in model._held():
        value = float(model.params[idx])
        return np.array([value, value] if bound == "two-sided" else [value])
    fits = refits(model, n_boot, random_state)

    def param(p: npt.NDArray, center: Any = None) -> npt.NDArray:
        return np.asarray(p, dtype=float)[idx : idx + 1]

    from surpyval._bootstrap import past_half
    from surpyval.univariate.parametric._bootstrap import (
        missing_note,
        refused_past_half,
    )

    values = [f.limits[idx] for f in fits.draws.fits if f.limits is not None]
    missing = int(np.sum(np.isnan(values)))
    alternative = no_refits_alternative(model, "param_cb")
    note = missing_note(names[idx], missing, alternative) if missing else ""
    if past_half([missing], len(fits.draws.fits))[0]:
        # (the refusal says the count, once, after the refits' warning)
        fits.warn()
    refused = refused_past_half(
        names[idx], missing, len(fits.draws.fits), bound, alternative
    )
    if refused is not None:
        return refused
    cb = function_bounds(
        model,
        fits,
        param,
        None,
        alpha_ci,
        bound,
        kind,
        at_limits=True,
        note=note,
    )
    return np.atleast_1d(cb[0])


def cb_bootstrap(
    model: Any,
    x: npt.ArrayLike,
    Z: Any,
    on: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``cb(method=kind)``: the interval of ``on`` over the refits at each
    ``x`` and row of ``Z`` (paired as for ``sf``, and as the Wald
    ``cb``, which has refused rows that do not pair: one time is used for
    every row, one row at every time). ``sf``, ``ff`` and ``Hf`` are one
    interval, on the cumulative hazard, so they agree exactly; below the
    support the bound is the estimate."""
    on = {"R": "sf", "F": "ff"}.get(on, on)
    fits = refits(model, n_boot, random_state)
    t = np.asarray(x, dtype=float)
    rows = model._prepare_Z(Z)
    # One time for several rows is one bound per row, as the Wald cb
    # gives (#1970: the bounds took the times' shape, and the refits
    # raised numpy's broadcast error).
    n_rows = covariate_rows(rows, model._n_covariates()).shape[0]
    t = np.broadcast_to(t, np.broadcast_shapes(t.shape, (n_rows,)))
    lower = float(model.distribution.support[0])
    below = t < lower
    x_in = np.where(below, lower + 1.0 if np.isfinite(lower) else 0.0, t)
    additive = model._is_additive()
    if on in ("hf", "df"):
        fn = model.model.hf if on == "hf" else model.model.df

        def value(p: npt.NDArray, center: Any = None) -> npt.NDArray:
            with np.errstate(all="ignore"):
                v = fn(x_in, model._centred(rows, center), *p)
            v = np.broadcast_to(np.asarray(v, dtype=float), t.shape)
            if additive:
                # Before a refit's support starts nothing happens (#828).
                v = np.maximum(v, 0.0)
            return np.where(below, 0.0, v)

        return function_bounds(model, fits, value, None, alpha_ci, bound, kind)

    def H_of(p: npt.NDArray, center: Any = None) -> npt.NDArray:
        with np.errstate(all="ignore"):
            H = model.model.Hf(x_in, model._centred(rows, center), *p)
        H = np.broadcast_to(np.asarray(H, dtype=float), t.shape)
        if additive:
            # An additive refit's support starts where its H reaches 0:
            # before it nothing has failed, H is 0 (#828). (Where the
            # model itself is outside its support the bound is nan.)
            H = np.maximum(H, 0.0)
        return np.where(below, 0.0, H)

    return function_bounds(model, fits, H_of, on, alpha_ci, bound, kind)


def quantile_cb_bootstrap(
    model: Any,
    p: npt.NDArray,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``quantile_cb(method=kind)``: the interval of the refits' quantiles
    ``qf(p[i], rows[i])``."""
    fits = refits(model, n_boot, random_state)
    H_target = -np.log1p(-p)

    def value(params: npt.NDArray, center: Any = None) -> npt.NDArray:
        center = model.center if center is None else center
        return _times_at(model, params, center, H_target, rows)

    return function_bounds(model, fits, value, None, alpha_ci, bound, kind)


def tvc_refits(model: Any, n_boot: Any, random_state: Any) -> Refits:
    """The refits of ``cb_tvc(method="bootstrap")``."""
    return refits(model, n_boot, random_state)
