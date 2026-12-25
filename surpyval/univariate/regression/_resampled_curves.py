"""The case-bootstrap bounds of a semi-parametric regression on the curve
it predicts (``cb``) and on the curve's quantiles (``quantile_cb``), for the
models whose estimators give the curve no large-sample variance here: the
proportional odds, Buckley-James and rank-based accelerated failure time
models, the Cox models with random effects, and the causes of a competing
risks model together.

The units are drawn with replacement (whole groups, where there are groups)
and the model is refitted to each resample, its baseline too; the bounds at
a time are the percentile or BCa interval of the refits' curves there (Efron
1981; Davison and Hinkley 1997, sections 3.5 and 5.3). A refit has no value

- past its own last observed time, where no unit of it is at risk;
- where the covariates asked for use a coefficient it could not estimate.

It is left out there, and a time that more than half the refits have no
value at is refused (``surpyval._bootstrap.past_half``). A quantile's
interval is of the refits' own quantiles: the first time a refit's curve is
down to ``1 - p``, past every time where it stops above.

A time with no unit at risk in the model's own data has no bound.

A host gives ``_curve_refits()``, its
:class:`~surpyval.univariate._refit_bounds.RefitBounds`, whose refits are
fitted models of its kind; ``_curve_known(x, rows)``, the survival at each
time and covariate row, ``nan`` where no unit fitted is at risk; and
``_curve_steps(row)``, the times at which the curve of one row steps.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.quantile_bounds import (
    interval_of_quantiles,
    quantiles_of_draws,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_past_tested,
)
from surpyval.utils.warnings import caller_stacklevel

from ._prediction import paired_probabilities, unique_rows
from .proportional_hazards._cox_bootstrap import warn_unestimated

#: The curves ``cb`` bounds, each a function of the survival.
CURVES = ("sf", "R", "ff", "F", "Hf")
#: Why a quantile has no BCa interval, and what to use.
NO_BCA_QUANTILE = (
    "its acceleration is a jackknife, which is inconsistent for the quantile "
    "of a curve that moves in steps (Efron and Tibshirani 1993, section "
    "11.6)",
    "method='bootstrap'",
)


def swapped(bound: str, on: str) -> str:
    """The side of the survival that gives ``bound`` on ``on``: the other
    one for a function that falls as the survival rises."""
    if on == "sf" or bound == "two-sided":
        return bound
    return {"lower": "upper", "upper": "lower"}[bound]


def on_curve(sf: npt.NDArray, on: str, bound: str) -> npt.NDArray:
    """The bounds ``sf`` of a survival, as those of ``on``."""
    if on == "sf":
        return sf
    with np.errstate(divide="ignore"):
        out = 1.0 - sf if on == "ff" else 0.0 - np.log(sf)
    return out[..., ::-1] if bound == "two-sided" else out


def _coefficients(model: Any) -> npt.NDArray:
    return np.atleast_2d(np.asarray(model._curve_coefficients(), dtype=float))


def refitted_values(
    model: Any, fits: list, rows: npt.NDArray, value: Any, use: str
) -> npt.NDArray:
    """``value(refit)``, one value for each of ``rows``, over ``fits``, one
    refit a row: ``nan`` where the row uses a covariate whose coefficient
    ``model`` has and the refit could not estimate, counted in one
    warning."""
    own = ~np.isnan(_coefficients(model))
    lost_in = np.zeros(own.shape[1], dtype=int)
    out = np.full((len(fits), rows.shape[0]), np.nan)
    with np.errstate(all="ignore"):
        for k, fit in enumerate(fits):
            out[k] = value(fit)
            theirs = _coefficients(fit)
            if theirs.shape != own.shape:
                # (a refit without one of the causes: its hazard is 0)
                continue
            lost = (own & np.isnan(theirs)).any(axis=0)
            if lost.any():
                lost_in += lost
                out[k, (rows[:, lost] != 0).any(axis=1)] = np.nan
    warn_unestimated(
        lost_in, len(fits), list(model._curve_covariate_names()), use
    )
    return out


def curve_interval(
    model: Any,
    estimate: npt.NDArray,
    value: Any,
    rows: npt.NDArray,
    names: list,
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The ``method`` interval of ``value(fit)``, one probability for each
    of ``rows``, about ``estimate``; ``nan`` where the estimate is."""
    use = model._CURVE_ALTERNATIVE
    refits = model._curve_refits()
    fits = refits.refits(n_boot, random_state)
    fits.warn(
        likelihood=False,
        advice="the resamples that fail are left out: treat the bounds as "
        f"rough, and compare them with {use}",
    )
    out = np.full(
        estimate.shape + ((2,) if bound == "two-sided" else ()), np.nan
    )
    known = np.isfinite(estimate)
    if not known.any():
        return out
    draws = refitted_values(
        model, fits.fits, rows[known], lambda f: value(f)[known], use
    )
    read = {id(fit): values for fit, values in zip(fits.fits, draws)}

    def of(fit: Any) -> npt.NDArray:
        # (a refit of the bootstrap is read already; one of the jackknife's
        # is read here)
        if id(fit) in read:
            return read[id(fit)]
        return np.asarray(value(fit), dtype=float)[known]

    out[known] = refits.interval(
        method,
        of,
        estimate[known],
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
        names=[n for n, k in zip(names, known) if k],
        alternative=use,
    )
    return out


def warn_past_the_end(x: npt.NDArray, past: npt.NDArray) -> None:
    """Warn that the bounds at the times ``x[past]`` are ``nan``."""
    if not past.any():
        return
    at = np.unique(x[past])
    shown = ", ".join(f"{v:g}" for v in at[:5])
    warnings.warn(
        f"cb: the confidence bounds are nan at x = {shown}"
        f"{', ...' if at.size > 5 else ''}, where no unit of the data is at "
        "risk (past the last observed time, or before the first entry), so "
        "they say nothing of the curve. A parametric model's bounds go on.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


class CurveHooks:
    """What a host of these bounds gives, and can change (see the module
    docstring)."""

    #: The bound that needs no refits, which the warnings point to.
    _CURVE_ALTERNATIVE = "the bounds of a parametric model"
    #: Why there is no Wald and no likelihood-ratio bound of the curve.
    _CURVE_NO_WALD: Any = None
    _CURVE_NO_LR: Any = None

    def _curve_coefficients(self: Any) -> npt.NDArray:
        """The coefficients, ``nan`` where one could not be estimated."""
        return np.asarray(self.beta, dtype=float)

    def _curve_has_data(self: Any) -> bool:
        """Whether the model keeps the data its refits need."""
        return getattr(self, "_fit_data", None) is not None

    def _curve_covariate_names(self: Any) -> list:
        return list(self.parameter_names)

    def _curve_rows(self: Any, Z: Any) -> npt.NDArray:
        """The covariates asked for, one row each."""
        return covariate_rows(
            np.asarray(self._prepare_Z(Z), dtype=float),
            _coefficients(self).shape[1],
        )

    def _curve_method(self: Any, name: str, method: Any) -> str:
        """The kind of bound asked of ``name``, or its refusal."""
        if not self._curve_has_data():
            raise ValueError(
                f"{type(self).__name__}.{name} refits the data the model was "
                "fitted to, which this model does not keep (it was restored "
                "with from_dict, or built with with_params). Refit the model "
                "to its data."
            )
        kinds = ("bootstrap", "bca") if name == "cb" else ("bootstrap",)
        reasons: dict = {}
        if self._CURVE_NO_WALD is not None:
            reasons["wald"] = self._CURVE_NO_WALD
        if self._CURVE_NO_LR is not None:
            reasons["lr"] = self._CURVE_NO_LR
        if name != "cb":
            reasons["bca"] = NO_BCA_QUANTILE
        return check_bound_method(self, name, method, kinds, **reasons)


class ResampledCurvesMixin(CurveHooks):
    """The mixin that gives a model ``cb`` and ``quantile_cb`` by the case
    bootstrap."""

    @keeps_query_shape
    def cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 200,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the predicted survival ``sf``,
        failure probability ``ff`` or cumulative hazard ``Hf``, by the case
        bootstrap: the units are drawn with replacement, the model is
        refitted to each resample, its baseline too, and the bounds at each
        time are the interval of the refits' curves there (Efron 1981;
        Davison and Hinkley 1997, sections 3.5 and 5.3).

        A refit has no value past its own last observed time, and is left
        out there. Past the model's last observed time, where no unit is at
        risk, the bounds are ``nan``, with a warning. Before the first event
        every curve is 1, and so are its bounds. Where only one or two units
        have failed (or are left), the bounds rest on them, and hold the
        curve less often than they say.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or pandas.DataFrame
            The covariates: one row for every time, or a row per time, as
            :meth:`sf` takes them.
        on : {'sf', 'ff', 'Hf'}, optional
            The curve to bound (``'R'`` and ``'F'`` are aliases of ``'sf'``
            and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'bootstrap', 'bca'}, optional
            The percentile interval (the default) or Efron's BCa interval,
            whose acceleration is from refits with each unit left out.
        n_boot : int, optional
            The number of bootstrap refits. Default 200.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling. The refits of an integer seed are
            kept on the model, and shared with :meth:`quantile_cb`.

        Returns
        -------
        numpy array
            The bounds, in the shape of ``x``, with ``[lower, upper]`` on a
            last axis for a two-sided bound.
        """
        check_alpha_ci(alpha_ci)
        return curve_cb(
            self, x, Z, on, alpha_ci, bound, method, n_boot, random_state
        )

    @keeps_query_shape
    def quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 200,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantiles :meth:`qf` (the median life at
        ``p=0.5``), by the case bootstrap of :meth:`cb`: the percentile
        interval of the refits' own quantiles, each the first time at which
        the refit's failure probability reaches ``p``. An end is ``nan``
        where too many of the refits' curves stop short of ``p``: the data
        do not bound the quantile there.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure.
        Z : array like or pandas.DataFrame
            The covariates: one row for every ``p``, or a row for each.
        alpha_ci, bound, method, n_boot, random_state
            As for :meth:`cb` (there is no BCa interval).

        Returns
        -------
        numpy array
            The bounds, in the shape of ``p``, with ``[lower, upper]`` on a
            last axis for a two-sided bound.
        """
        check_alpha_ci(alpha_ci)
        return curve_quantile_cb(
            self, p, Z, alpha_ci, bound, method, n_boot, random_state
        )


def curve_cb(
    model: Any,
    x: npt.ArrayLike,
    Z: Any,
    on: str,
    alpha_ci: float,
    bound: str,
    method: Any,
    n_boot: Any,
    random_state: Any,
    **given: Any,
) -> npt.NDArray:
    """``cb`` of ``model``, whose curve hooks take ``given``."""
    check_alpha_ci(alpha_ci)
    check_option("on", on, CURVES)
    on = {"R": "sf", "F": "ff"}.get(on, on)
    check_option("bound", bound, BOUNDS)
    method = model._curve_method("cb", method)
    warn_past_tested(alpha_ci, method)
    t = np.asarray(x, dtype=float).reshape(-1)
    rows = model._curve_rows(Z)
    check_paired_rows(t.size, rows.shape[0], grid=False)
    size = max(t.size, rows.shape[0]) if t.size else 0
    t = np.broadcast_to(t, (size,)) if size else t
    rows = np.broadcast_to(rows, (size, rows.shape[1]))

    def value(fit: Any) -> npt.NDArray:
        return np.asarray(fit._curve_known(t, rows, **given), dtype=float)

    estimate = value(model)
    asked = ~np.isnan(t) & ~np.isnan(rows).any(axis=1)
    warn_past_the_end(t, asked & np.isnan(estimate))
    out = curve_interval(
        model,
        estimate,
        value,
        rows,
        [f"time {v:g}" for v in t],
        method,
        alpha_ci,
        swapped(bound, on),
        n_boot,
        random_state,
    )
    return on_curve(out, on, bound)


def curve_quantile_cb(
    model: Any,
    p: npt.ArrayLike,
    Z: Any,
    alpha_ci: float,
    bound: str,
    method: Any,
    n_boot: Any,
    random_state: Any,
    **given: Any,
) -> npt.NDArray:
    """``quantile_cb`` of ``model``, whose curve hooks take ``given``."""
    check_alpha_ci(alpha_ci)
    check_option("bound", bound, BOUNDS)
    method = model._curve_method("quantile_cb", method)
    warn_past_tested(alpha_ci, method)
    u, rows, _ = paired_probabilities(p, model._curve_rows(Z))
    use = model._CURVE_ALTERNATIVE
    fits = model._curve_refits().refits(n_boot, random_state)
    fits.warn(
        likelihood=False,
        advice="the resamples that fail are left out: treat the bounds as "
        f"rough, and compare them with {use}",
    )
    uniq, which = unique_rows(rows)

    def value(fit: Any) -> npt.NDArray:
        out = np.full(u.shape, np.nan)
        for k in range(uniq.shape[0]):
            at = which == k
            own = getattr(fit, "_curve_quantiles", None)
            if own is not None:
                out[at] = own(u[at], uniq[k], **given)
                continue
            t = fit._curve_steps(uniq[k], **given)
            row = np.broadcast_to(uniq[k], (t.size, uniq.shape[1]))
            curve = fit._curve_known(t, row, **given)
            out[at] = quantiles_of_draws(t, curve, u[at])[0]
        return out

    draws = refitted_values(model, fits.fits, rows, value, use)
    return interval_of_quantiles(draws, u, alpha_ci, bound, use)
