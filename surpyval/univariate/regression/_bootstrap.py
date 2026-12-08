"""The parametric bootstrap bounds of a fitted parametric regression model
(``method="bootstrap"`` on ``cb``, ``param_cb``, ``quantile_cb`` and
``cb_tvc``, #617).

The model is resampled, not the data: each resample simulates a failure
time for every unit from the fitted model at the unit's own covariates
(and within its own truncation window), censors it as the unit was
censored, and refits the same model to the result. The bounds are the
BCa intervals (Efron 1987, "Better bootstrap confidence intervals",
JASA 82) of the refits' functions or parameters: the percentiles of the
refits, moved by a bias correction (from the share of refits below the
estimate) and an acceleration (the skewness of the score of the least
favourable family, from each resample's score at the estimate, so no
refits beyond the ``n_boot``). On #583's accelerated life test (46
failures) the 90% BCa bound covered 0.903, where the percentile
interval, the Wald and the likelihood-ratio bounds covered 0.866 to
0.880 (#617).

The censoring is that of the data, by Davison & Hinkley's conditional
bootstrap (*Bootstrap Methods and their Application*, 1997, Algorithm
3.3): a censored unit is censored at its own censoring time, and a unit
that failed at ``x`` is censored at a time drawn from the product-limit
estimate of the censoring distribution given that it exceeds ``x``
(beyond the last censoring time, never). A test stopped at a common
time (Type I) therefore censors every unit at that time, and data with
no censoring stay uncensored.

A fit with sampling weights ``w`` is resampled by cases instead: the
model knows nothing of the sampling design the weights describe, so
simulating from it would not reproduce the variability of the estimate.
Each resample draws the units i.i.d. with replacement, each with its own
covariates, time, censoring, truncation and weight, and refits the
weighted model. The BCa acceleration is then that of the weighted
estimating equations: the skewness of ``g' A^-1 S*``, ``S*`` each
resample's weighted score at the estimate and ``A^-1`` the inverse of
the weighted information (the bread of the sandwich), not the robust
covariance. Nothing is simulated, so left- and interval-censored data
are resampled as they are, and the resamples are drawn by position
alone, so a seed gives the same bounds at any scale of the weights.
Grouped data (rows with ``n`` above 1) are resampled by row: drawing the
``N`` units with replacement draws each row a multinomial number of
times, with probability ``n_i / N`` each, so each resample is the rows
with those counts. That is the same resample, in distribution, as drawing
the units one by one, but each refit is of the data's rows, not of every
unit (``CaseDesign``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import autograd.numpy as np
import numpy.typing as npt
from scipy.special import ndtr, ndtri

from surpyval.utils.linalg import bootstrap_position
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    quiet_maximum_warnings,
    warn_bootstrap_refits,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._likelihood_ratio import LR_NAMES
from ._prediction import times_at_hazard

#: What a refit that raises is counted as failing with.
REFIT_ERRORS = (
    ValueError,
    RuntimeError,
    ArithmeticError,
    np.linalg.LinAlgError,
)


def bound_method(method: str | None) -> str:
    """The bound ``method`` asks for: ``"wald"``, ``"lr"`` (or one of
    its aliases) or ``"bootstrap"``; anything else is refused. Case does
    not matter, and ``None`` is the default, ``"wald"``, as for the
    univariate models (#655)."""
    if method is None:
        return "wald"
    m = str(method).lower()
    if m in LR_NAMES:
        return "lr"
    if m in ("wald", "bootstrap"):
        return m
    check_option(
        "method",
        method,
        ("wald", "lr", "bootstrap"),
        "Case does not matter, and 'likelihood', 'likelihood-ratio' and "
        "'profile' also mean 'lr'.",
    )
    return m  # pragma: no cover (check_option raised)


def check_n_boot(n_boot: Any) -> int:
    """``n_boot`` as an int, or a ``ValueError`` naming it.

    At least 2: one refit has no spread, and its BCa bounds came back NaN
    without a word (0.24 review)."""
    if (
        isinstance(n_boot, bool)
        or not isinstance(n_boot, (int, np.integer))
        or n_boot < 2
    ):
        raise ValueError(
            "'n_boot' must be a positive integer of at least 2 (the number "
            "of bootstrap refits; 1000 or more is usual, and a few hundred "
            "give rough bounds); got {!r}".format(n_boot)
        )
    return int(n_boot)


@dataclass
class Refits:
    """The refits of one bootstrap of a model: each refit's parameters
    (as the model reports its own, ``_eval_params``) and the covariate
    point its baseline is at, and how many of the ``n_boot`` refits
    reached no verified maximum or failed outright."""

    #: What the refits are of (``_covariance_point`` of the model).
    point: tuple
    n_boot: int
    #: ``(n_kept, len(params))``: the refits that returned a model.
    params: npt.NDArray
    #: The baseline point of each kept refit (the model's ``center``).
    centers: list
    #: ``(n_kept, len(params))``: the score (gradient of the
    #: log-likelihood) of each kept resample at the model's parameters,
    #: from which the BCa interval's acceleration is found.
    scores: npt.NDArray
    #: Kept refits whose likelihood had no finite maximum, or whose
    #: maximum was not verified (the values they reached are kept).
    no_maximum: int
    unverified: int
    #: Refits that raised (left out), ``no_estimate`` of them because
    #: the resample's likelihood has no maximum at all (no failures).
    failed: int
    #: What the model's own fit reached (its ``maximum``).
    model_maximum: str = "verified"
    no_estimate: int = 0

    def warn(self) -> None:
        """One warning: that the model itself has no finite maximum, or
        that some refits had no finite maximum, or that more than
        ``FAILED_SHARE`` of them did not reach a verified maximum or
        failed (``warn_bootstrap_refits``)."""
        if self.model_maximum == "no finite maximum":
            # On #583's test with 11 failures, the bootstrap bound from
            # such a fit covered 0.004 (the Wald bound, [0, 1] or nan
            # there, 1.0 of those that were not nan; #617).
            warnings.warn(
                "This model's likelihood has no finite maximum (as its fit "
                "warned), so the data simulated from it run off the same "
                "way and the bootstrap bounds close onto its meaningless "
                "estimate. They are not a confidence bound; the data do "
                "not determine the model (too few failures at some "
                "covariate values).",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
            return
        warn_bootstrap_refits(
            self.n_boot,
            no_maximum=self.no_maximum,
            no_estimate=self.no_estimate,
            unverified=self.unverified,
            failed=self.failed - self.no_estimate,
            advice="there are too few failures at some covariate values; "
            "treat the bounds as rough, and compare them with "
            "method='lr', which needs no refits",
        )


def refits(model: Any, n_boot: Any, random_state: Any) -> Refits:
    """The bootstrap refits of ``model``: drawn, or those kept on the
    model for this ``n_boot`` and integer ``random_state`` while its
    parameters and data are as they are (``random_state=None`` or a
    ``Generator`` draws afresh each time, from that stream)."""
    from ._inference import _same_point

    n_boot = check_n_boot(n_boot)
    design: Any = (
        CaseDesign(model)
        if getattr(model, "weighted", False)
        else ResampleDesign(model)
    )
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
    out = _draw(model, design, point, n_boot, as_generator(random_state))
    if key is not None:
        if model._bootstrap_refits is None:
            model._bootstrap_refits = {}
        model._bootstrap_refits[key] = out
    return out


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


class CaseDesign:
    """What a case resample of a weighted model's data draws from: every
    unit (a row with ``n = k`` is ``k`` units) with its covariates, time,
    censoring, truncation and weight.

    Grouped data (a row with ``n`` above 1) are resampled by row: drawing
    the units i.i.d. with replacement draws each row a multinomial number
    of times (``N`` draws, row ``i`` with probability ``n_i / N``), so the
    resample is the rows with those counts, the same resample in
    distribution as the units drawn one by one, and each refit is of as
    many rows as the data have rather than of every unit. Data of one
    unit per row are drawn unit by unit, as before."""

    def __init__(self, model: Any) -> None:
        _refuse_unresamplable(model)
        data = model.data
        n = np.asarray(data.n, dtype=int)
        # The weights scaled to sum to the units, as the fit uses them, so
        # that the refits do not depend on the scale of ``w``.
        w = np.asarray(data.w, dtype=float)
        w = w * (n.sum() / np.sum(n * w))
        self.grouped = bool(np.any(n > 1))
        rows = (
            np.arange(n.size)
            if self.grouped
            else np.repeat(np.arange(n.size), n)
        )
        self.x = np.asarray(data.x, dtype=float)[rows]
        self.c = np.asarray(data.c)[rows]
        self.Z = np.asarray(data.Z, dtype=float)[rows]
        self.t = np.asarray(data.t, dtype=float)[rows]
        self.truncated = bool(np.any(np.isfinite(self.t)))
        self.w = w[rows]
        self.units = int(n.sum())
        self.share = n[rows] / self.units

    def resample(self, rng: np.random.Generator) -> tuple:
        """One resample, ``(x, Z, c, t, weights)``: the units drawn with
        replacement (``weights`` the refit's ``w``, and ``n`` for grouped
        data)."""
        if self.grouped:
            counts = rng.multinomial(self.units, self.share)
            k = np.flatnonzero(counts)
            t = self.t[k] if self.truncated else None
            return (
                self.x[k],
                self.Z[k],
                self.c[k],
                t,
                {"w": self.w[k], "n": counts[k]},
            )
        k = rng.integers(0, self.c.size, size=self.c.size)
        t = self.t[k] if self.truncated else None
        return self.x[k], self.Z[k], self.c[k], t, {"w": self.w[k]}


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
                "Bootstrap bounds resample exact and right-censored data "
                "(truncated or not); this model was fitted to left- or "
                "interval-censored data, whose inspection times a resample "
                "would need and the data do not record. Use method='wald' "
                "or method='lr'."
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


def _draw(
    model: Any,
    design: Any,
    point: tuple,
    n_boot: int,
    rng: np.random.Generator,
) -> Refits:
    """``n_boot`` resamples simulated from ``model`` with ``design`` (or,
    for a weighted fit, drawn from its units) and refitted (see the
    module docstring)."""
    p_hat = np.asarray(model._eval_params(), dtype=float)
    cases = isinstance(design, CaseDesign)
    if not cases:
        H = _cumulative_hazard(model, p_hat, model.center)
        H_lo = H(
            np.where(np.isfinite(design.tl), design.tl, -np.inf), design.Z
        )
        H_hi = H(np.where(np.isfinite(design.tr), design.tr, np.inf), design.Z)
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
    score = _score(model, p_hat)
    params, centers, scores = [], [], []
    counts = {
        "no finite maximum": 0,
        "unverified": 0,
        "failed": 0,
        "no estimate": 0,
    }
    for _ in range(n_boot):
        if cases:
            x, Z, c, t, weights = design.resample(rng)
        else:
            x, c, t = _simulate(model, design, p_hat, H_lo, H_hi, rng)
            Z, weights = design.Z, {}
            t = t if design.truncated else None
        try:
            with ignoring_warnings(), quiet_maximum_warnings():
                refit = model.model.fit(
                    x,
                    Z,
                    c=c,
                    t=t,
                    **weights,
                    **kwargs,
                )
        except NoFiniteMaximumError:
            counts["no estimate"] += 1
            continue
        except REFIT_ERRORS:
            counts["failed"] += 1
            continue
        if refit.maximum in counts:
            counts[refit.maximum] += 1
        params.append(np.asarray(refit._eval_params(), dtype=float))
        centers.append(refit.center)
        scores.append(score(refit.data))
    return Refits(
        point=point,
        n_boot=n_boot,
        params=np.array(params).reshape(len(params), p_hat.size),
        centers=centers,
        scores=np.array(scores).reshape(len(scores), p_hat.size),
        no_maximum=counts["no finite maximum"],
        unverified=counts["unverified"],
        failed=counts["failed"] + counts["no estimate"],
        model_maximum=model.maximum,
        no_estimate=counts["no estimate"],
    )


def _cumulative_hazard(
    model: Any, params: npt.NDArray, center: Any
) -> Callable[[npt.NDArray, npt.NDArray], npt.NDArray]:
    """``H(t, Z)``, the cumulative hazard of ``model``'s family at
    ``params`` (its baseline at ``center``), paired by row: 0 at or below
    the start of the support and infinite at its end."""
    lower, upper = (float(v) for v in model.distribution.support)

    def H(t: npt.NDArray, Z: npt.NDArray) -> npt.NDArray:
        t = np.asarray(t, dtype=float)
        rows = model._centred(Z, center)
        inside = (t > lower) & (t < upper)
        t_in = np.where(inside, t, lower + 1.0 if np.isfinite(lower) else 0)
        with np.errstate(all="ignore"):
            out = np.asarray(model.model.Hf(t_in, rows, *params), dtype=float)
        return np.where(inside, out, np.where(t >= upper, np.inf, 0.0))

    return H


def _simulate(
    model: Any,
    design: ResampleDesign,
    p_hat: npt.NDArray,
    H_lo: npt.NDArray,
    H_hi: npt.NDArray,
    rng: np.random.Generator,
) -> tuple:
    """One resample: a failure time for every unit from the fitted model
    at its covariates, within its truncation window (drawn on the
    cumulative hazard, ``H(T) = H(tl) + E`` with ``E`` exponential given
    ``H(T) < H(tr)``), censored at its censoring time."""
    u = rng.uniform(size=design.x.size)
    with np.errstate(over="ignore", invalid="ignore"):
        # E exponential, conditioned on E < H_hi - H_lo.
        E = -np.log1p(u * np.expm1(-(H_hi - H_lo)))
    target = H_lo + E
    T = _times_at(model, p_hat, model.center, target, design.Z)
    C = design.censoring(rng)
    censored = T > C
    x = np.where(censored, C, T)
    t = np.column_stack([design.tl, design.tr])
    return x, censored.astype(int), t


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


# -- the scores of the resamples ---------------------------------------------


def _covariance_or_none(model: Any) -> npt.NDArray | None:
    """The model's covariance (its sandwich's bread, for a fit with
    weights), in the parameterisation of ``_eval_params``, or ``None``
    where it has none: the scale of the derivatives' steps."""
    try:
        with ignoring_warnings():
            if getattr(model, "weighted", False):
                return np.asarray(_bread(model), dtype=float)
            return np.asarray(model.covariance(), dtype=float)
    except (ValueError, np.linalg.LinAlgError):
        return None


def _score(model: Any, p_hat: npt.NDArray) -> Callable[[Any], npt.NDArray]:
    """``score(data)``: the gradient of the log-likelihood of ``data`` at
    the model's own parameters ``p_hat`` (its baseline at its
    ``center``), by central differences in the steps of its covariance
    (``_gradient_step``: of its standard errors); zero for a held
    parameter."""
    from ._fit_skeleton import centred_copy

    names = model.parameter_names
    held = model._held()
    free = [i for i, nm in enumerate(names) if nm not in held]
    step = model._gradient_step(p_hat, _covariance_or_none(model))
    center = model.center
    shift = center is not None and bool(np.any(center))

    def score(data: Any) -> npt.NDArray:
        if shift:
            data = centred_copy(data, center)
        out = np.zeros(p_hat.size)
        with np.errstate(all="ignore"):
            for i in free:
                e = np.zeros(p_hat.size)
                e[i] = step[i]
                up = model.model.neg_ll(data, *(p_hat + e))
                down = model.model.neg_ll(data, *(p_hat - e))
                out[i] = -(float(up) - float(down)) / (2.0 * step[i])
        return out

    return score


# -- the bounds --------------------------------------------------------------


def param_cb_bootstrap(
    model: Any,
    idx: int,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``param_cb(method="bootstrap")``: the BCa interval of the refits'
    parameter ``idx``. A held parameter's interval is its value, as for
    the Wald bound."""
    fits = refits(model, n_boot, random_state)
    fits.warn()
    names = model.parameter_names
    if names[idx] in model._held():
        value = float(model.params[idx])
        return np.array([value, value] if bound == "two-sided" else [value])
    p_hat = np.asarray(model._eval_params(), dtype=float)
    grad = np.zeros((1, p_hat.size))
    grad[0, idx] = 1.0
    cb = bca_bounds(
        fits.params[:, idx][:, None],
        p_hat[idx : idx + 1],
        acceleration(model, fits, grad),
        alpha_ci,
        bound,
    )[0]
    return np.atleast_1d(cb)


def cb_bootstrap(
    model: Any,
    x: npt.ArrayLike,
    Z: Any,
    on: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``cb(method="bootstrap")``: the BCa interval of ``on`` over the
    refits at each ``x`` and row of ``Z`` (paired as for ``sf``). ``sf``,
    ``ff`` and ``Hf`` are one interval, on the cumulative hazard, so they
    agree exactly; below the support the bound is the estimate."""
    on = {"R": "sf", "F": "ff"}.get(on, on)
    fits = refits(model, n_boot, random_state)
    fits.warn()
    t = np.asarray(x, dtype=float)
    rows = model._prepare_Z(Z)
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

        return function_bounds(model, fits, value, None, alpha_ci, bound)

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

    return function_bounds(model, fits, H_of, on, alpha_ci, bound)


def quantile_cb_bootstrap(
    model: Any,
    p: npt.NDArray,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``quantile_cb(method="bootstrap")``: the BCa interval of the
    refits' quantiles ``qf(p[i], rows[i])``."""
    fits = refits(model, n_boot, random_state)
    fits.warn()
    H_target = -np.log1p(-p)

    def value(params: npt.NDArray, center: Any = None) -> npt.NDArray:
        center = model.center if center is None else center
        return _times_at(model, params, center, H_target, rows)

    return function_bounds(model, fits, value, None, alpha_ci, bound)


def tvc_refits(model: Any, n_boot: Any, random_state: Any) -> Refits:
    """The refits of ``cb_tvc(method="bootstrap")`` (warned of)."""
    fits = refits(model, n_boot, random_state)
    fits.warn()
    return fits


def function_bounds(
    model: Any,
    fits: Refits,
    value: Callable[..., npt.NDArray],
    on: str | None,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The BCa bounds on ``value(params, center)``, a function of the
    parameters (and of the covariate point the baseline is at, the
    model's by default) with one value per query point: over the refits,
    each at its own baseline point, about its value at the model's
    parameters. With ``on`` (``sf``, ``ff`` or ``Hf``), ``value`` is the
    cumulative hazard, and the one interval on it is carried to ``on``
    (``sf`` decreases in it, so its lower end is the hazard's upper)."""
    p_hat = np.asarray(model._eval_params(), dtype=float)
    est = np.asarray(value(p_hat), dtype=float)
    shape = est.shape
    draws = np.empty((len(fits.centers),) + shape)
    for i, (p, center) in enumerate(zip(fits.params, fits.centers)):
        draws[i] = np.reshape(value(p, center), shape)
    a = acceleration(model, fits, _jacobian(model, value, p_hat))
    flip = on == "sf" and bound != "two-sided"
    side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
    cb = bca_bounds(
        draws.reshape(len(draws), -1),
        est.reshape(-1),
        a,
        alpha_ci,
        side if flip else bound,
    )
    cb = cb.reshape(shape + cb.shape[1:])
    if on == "sf":
        if bound == "two-sided":
            cb = cb[..., ::-1]
        with np.errstate(over="ignore"):
            return np.exp(-cb)
    if on == "ff":
        with np.errstate(over="ignore"):
            return -np.expm1(-cb)
    return cb


def _jacobian(
    model: Any, value: Callable[..., npt.NDArray], p_hat: npt.NDArray
) -> npt.NDArray:
    """``(n_points, len(p_hat))``: the central-difference gradient of
    ``value`` at ``p_hat`` at each query point, in the steps of the
    covariance (``_gradient_step``: of its standard errors); zero in a
    held parameter."""
    names = model.parameter_names
    held = model._held()
    step = model._gradient_step(p_hat, _covariance_or_none(model))
    size = np.size(value(p_hat))
    cols = []
    with np.errstate(all="ignore"):
        for i, name in enumerate(names):
            if name in held:
                cols.append(np.zeros(size))
                continue
            e = np.zeros(p_hat.size)
            e[i] = step[i]
            up = np.asarray(value(p_hat + e), dtype=float).reshape(-1)
            down = np.asarray(value(p_hat - e), dtype=float).reshape(-1)
            cols.append((up - down) / (2.0 * step[i]))
    return np.stack(cols, axis=-1)


def acceleration(model: Any, fits: Refits, grad: npt.NDArray) -> npt.NDArray:
    """The BCa acceleration of each function whose gradient at the
    estimate is a row of ``grad``: Efron's (1987) parametric
    acceleration, a sixth of the skewness of the score of the least
    favourable family, ``L = grad' I^-1 S``, over the resamples' scores
    ``S`` at the estimate (``I^-1`` the model's covariance). Taken as 0
    (the bias-corrected percentile interval) where the covariance or the
    skewness is not finite."""
    with ignoring_warnings():
        if getattr(model, "weighted", False):
            cov = _bread(model)
        else:
            cov = np.array(model.covariance(), dtype=float)
    held = model._held()
    out = [i for i, nm in enumerate(model.parameter_names) if nm in held]
    cov[out, :] = 0.0
    cov[:, out] = 0.0
    n_points = grad.shape[0]
    if fits.scores.shape[0] < 3 or not np.all(np.isfinite(cov)):
        return np.zeros(n_points)
    with np.errstate(all="ignore"):
        L = fits.scores @ (np.nan_to_num(grad) @ cov).T
        L = L - L.mean(axis=0)
        m2 = np.mean(L**2, axis=0)
        a = np.mean(L**3, axis=0) / (6.0 * m2**1.5)
    return np.where(np.isfinite(a), a, 0.0)


def _bread(model: Any) -> npt.NDArray:
    """The inverse of the weighted information of a weighted ``model``
    (the bread of its sandwich), in the parameterisation of
    ``covariance()``; ``nan`` where it is not finite."""
    p_hat, center, _ = model._inference_state()
    names = model.parameter_names
    held = model._held()
    free = [i for i, nm in enumerate(names) if nm not in held]
    out = np.zeros((len(names), len(names)))
    if not free:
        return out
    inv = model._inverse_information(np.asarray(p_hat), center, free)
    if inv is None:
        return np.full(out.shape, np.nan)
    out[np.ix_(free, free)] = inv
    if model._fit_centring is not None:
        J = model._fit_centring[2]
        out = J @ out @ J.T
    if model.aliased.size:
        out[model.k_dist + model.aliased, :] = np.nan
        out[:, model.k_dist + model.aliased] = np.nan
    return out


def bca_bounds(
    draws: npt.NDArray,
    est: npt.NDArray,
    a: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The BCa bounds (Efron 1987) of each column of ``draws`` (one
    refit per row) about the estimate ``est`` of that column, with
    acceleration ``a``: the quantiles of the draws at ``Phi(z0 + w / (1 -
    a w))``, ``w = z0 + z_alpha``, the bias correction ``z0`` the normal
    quantile of the share of draws below the estimate (ties counted
    half, and the share kept within half a draw of 0 and 1). Where ``1 -
    a w`` is not positive the level is the end of the draws on that
    side. The quantile at level ``p`` is the ``(n + 1) p``-th smallest
    draw, interpolated linearly between draws (``np.quantile``'s
    ``method="weibull"``), and the end draw beyond the first and last.
    Infinite draws (a function that runs off to a limit) count at their
    end; fewer than two draws give ``nan``."""
    n, m = draws.shape
    sides = (2,) if bound == "two-sided" else ()
    if n < 2:
        return np.full((m,) + sides, np.nan)
    tails = {
        "two-sided": [alpha_ci / 2.0, 1.0 - alpha_ci / 2.0],
        "lower": [alpha_ci],
        "upper": [1.0 - alpha_ci],
    }[bound]
    big = np.finfo(float).max
    ordered = np.sort(np.clip(draws, -big, big), axis=0)
    with np.errstate(invalid="ignore"):
        below = np.sum(draws < est, axis=0)
        tied = np.sum(draws == est, axis=0)
    share = np.clip((below + 0.5 * tied) / n, 0.5 / n, 1.0 - 0.5 / n)
    z0 = ndtri(share)
    out = []
    cols = np.arange(m)
    for tail in tails:
        w = z0 + ndtri(tail)
        denom = 1.0 - a * w
        with np.errstate(divide="ignore", invalid="ignore"):
            adjusted = np.where(denom > 0, z0 + w / denom, np.sign(w) * np.inf)
        # The ``(n + 1) p``-th smallest draw, the rule every bootstrap
        # bound shares (``utils.linalg.BOOTSTRAP_QUANTILE_METHOD``).
        pos = bootstrap_position(ndtr(adjusted), n)
        lo = np.clip(np.floor(pos).astype(int), 0, n - 1)
        hi = np.minimum(lo + 1, n - 1)
        frac = pos - lo
        v_lo, v_hi = ordered[lo, cols], ordered[hi, cols]
        with np.errstate(invalid="ignore", over="ignore"):
            v = np.where(frac > 0, v_lo + frac * (v_hi - v_lo), v_lo)
        with np.errstate(invalid="ignore"):
            v = np.where(np.abs(v) >= big, np.sign(v) * np.inf, v)
        # A missing estimate (a nan time) gives nan.
        out.append(np.where(np.isnan(est), np.nan, v))
    return np.stack(out, axis=-1) if bound == "two-sided" else out[0]


def resampled_counts(
    counts: npt.NDArray, cluster: npt.NDArray | None, rng: Any
) -> npt.NDArray:
    """Each row's count in one case-bootstrap resample: the ``sum(counts)``
    units drawn with replacement (a row counted ``n`` is ``n`` units), or,
    with clusters, the clusters drawn with replacement, each bringing
    all its rows. Shared by the Fine-Gray and multi-state Cox case
    bootstraps."""
    if cluster is None:
        # Drawn by unit, so that a row counted n resamples as n rows do.
        ends = np.cumsum(counts)
        units = int(ends[-1])
        drawn = np.searchsorted(
            ends, rng.integers(0, units, size=units), side="right"
        )
        return np.bincount(drawn, minlength=counts.size)
    codes = np.asarray(cluster, dtype=int)
    clusters = int(codes.max()) + 1
    times = np.bincount(
        rng.integers(0, clusters, size=clusters), minlength=clusters
    )
    return counts * times[codes]
