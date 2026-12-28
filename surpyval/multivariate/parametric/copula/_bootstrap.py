"""The case bootstrap of a fitted copula model (``method="bootstrap"`` on
``covariance``, ``standard_errors``, ``param_cb``, ``cb`` and the
dependence measures' bounds).

The units are resampled, not the model: each resample draws the fit's
units with replacement (a row with a count ``n`` is that many units),
each with its own pair of values, censoring codes, intervals and
truncation window, and the whole fit is done again on it, the margins
this fit estimated and then the copula (or all at once for
``how="MLE"``). A margin passed to the fit already fitted is known, and
is used as it is in every refit. Nothing is assumed of the margins, so it
is the bound of a fit with a non-parametric margin on data the rank-based
variance does not cover (censored, truncated or tied data, or one
parametric and one non-parametric margin), and the only bound of a joint
probability with a non-parametric margin; a fit with parametric margins
has it as well as its Wald bound.

The bounds are the percentile intervals of the refits
(:func:`surpyval.utils.linalg.percentile_bounds`), and the covariance is
the refits' sample covariance. A refit that fails is left out; one with
no finite maximum (a parameter running off to its limit) is kept in the
percentiles, at the end it ran to, and left out of the covariance, which
it would swamp. Both are counted in one warning. Where a parameter ran
off in the fit itself (the t copula's ``nu``, to the Gaussian copula) it
has no variance, and the others' counts the refits where it ran off too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as onp
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling, bootstrap_draws
from surpyval.utils.no_maximum import (
    fit_anyway,
    warn_bootstrap_refits,
)

_ADVICE = (
    "treat the bounds as rough, or fit a family the resamples have a "
    "maximum for"
)


@dataclass
class Refits:
    """The refits of one bootstrap of a copula model: the fitted models,
    whether each reached a finite maximum, and how many of the ``n_boot``
    did not, stopped at an unverified one, or failed outright."""

    models: list
    finite: npt.NDArray
    n_boot: int
    no_maximum: int
    unverified: int
    failed: int
    #: Of ``failed``, the resamples with no maximum at all, and why the
    #: others raised (each exception with its count).
    no_estimate: int = 0
    causes: dict = field(default_factory=dict)
    #: Those at a peak that is not the highest point, kept.
    local: int = 0

    #: The engine's refits, which say so where all are of one resample
    drawn: Any = None

    def warn(self) -> None:
        if self.drawn is not None and self.drawn.of_one:
            self.drawn.warn(advice=_ADVICE)
            return
        warn_bootstrap_refits(
            self.n_boot,
            no_maximum=self.no_maximum,
            no_estimate=self.no_estimate,
            unverified=self.unverified,
            failed=self.failed - self.no_estimate,
            advice=_ADVICE,
            causes=self.causes,
            local=self.local,
        )

    def vectors(self) -> npt.NDArray:
        """Every parameter of each refit (the copula's, then each
        parametric margin's, as ``covariance(margins=True)`` lays them
        out): one row per refit."""
        return onp.array(
            [m._parameter_layout().values for m in self.models], dtype=float
        ).reshape(len(self.models), -1)

    def covariance(self, run_off: npt.NDArray) -> npt.NDArray:
        """The sample covariance of the refits that reached a finite
        maximum (``nan`` with fewer than two). A parameter that ran off in
        the fit itself (``run_off``, as ``ParameterLayout.run_off``) has
        none, and the others' counts the refits where it ran off too, as
        that says nothing against theirs. A refit where one ran off that
        did not in the fit is left out: it would swamp that one's."""
        gone = onp.array(
            [m._parameter_layout().run_off for m in self.models], dtype=bool
        ).reshape(len(self.models), run_off.size)
        as_the_fit = self.finite | (gone & run_off).any(axis=1)
        rows = self.vectors()[as_the_fit & ~(gone & ~run_off).any(axis=1)]
        cov = onp.full((run_off.size, run_off.size), onp.nan)
        left = onp.flatnonzero(~run_off)
        if rows.shape[0] > 1:
            # (laid out by rows, the order np.cov adds in)
            kept = onp.ascontiguousarray(rows[:, left])
            cov[onp.ix_(left, left)] = onp.cov(kept, rowvar=False, ddof=1)
        return cov


def check_resampled(
    model: Any, method: str = "bootstrap", wald: bool = False
) -> None:
    """Refuse the bootstrap of a model that cannot be refitted: one with
    no data. The refusal names ``method`` (``'bootstrap'`` or ``'bca'``)
    and, where the model has its Wald bound (``wald``: a restored model
    with its saved covariance), ``method='wald'``. (The data's counts
    ``n`` are whole numbers of units, which the data's own checks hold
    them to.)"""
    if model.k is None:
        raise ValueError(
            f"method={method!r} refits the model to resamples of its "
            "data, and this model was built from its parameters with "
            "`from_params`: fit it to data for bounds."
        )
    if model.data is None:
        use = (
            "Use method='wald' (the default), from the saved covariance, "
            f"or refit the model to its data for method={method!r}."
            if wald
            else "Its Wald bound is unavailable here too (method='wald' "
            "says why): refit the model to its data for "
            f"method={method!r}."
        )
        raise ValueError(
            f"method={method!r} refits the model to resamples of its "
            "data, and a model restored from a dictionary keeps none. " + use
        )


def resampling(model: Any) -> Resampling:
    """What the case bootstrap of ``model`` draws and how it refits (see
    the module docstring): each row's ``n`` units, drawn as one
    multinomial."""
    from surpyval.multivariate.parametric.data import MultivariateSurpyvalData

    check_resampled(model)
    data = model.data
    specs = list(model._margin_specs or model.margins)
    # The search starts from the estimate, where it is inside the space.
    inside = (
        not model._parameter_layout().on_bound()[: model.params.size].any()
    )
    init = model.params if inside and model.params.size else None

    def refit(resample: Resample) -> Any:
        drawn = resample.counts
        keep = drawn > 0
        sample = MultivariateSurpyvalData(
            data.x[keep],
            c=data.c[keep],
            n=drawn[keep],
            t=data.t[keep],
            xl=data.xl[keep],
            xr=data.xr[keep],
        )
        # A resample whose likelihood runs off is counted from the refit's
        # ``maximum`` (``refits``)
        with fit_anyway():
            fit = model.copula.fit(
                sample, margins=specs, how=model.method, init=init
            )
        if not onp.all(onp.isfinite(fit.params)):
            raise ValueError("the refit's parameters are not finite")
        return fit

    return Resampling(onp.asarray(data.n), refit, multinomial=True)


def refits(model: Any, n_boot: int, random_state: Any) -> Refits:
    """Refit ``model`` to ``n_boot`` resamples of its units (see the
    module docstring)."""
    fits = bootstrap_draws(resampling(model), None, n_boot, random_state)
    finite = [fit.maximum != "no finite maximum" for fit in fits.fits]
    return Refits(
        fits.fits,
        onp.asarray(finite, dtype=bool),
        fits.n_boot,
        fits.no_maximum,
        fits.unverified,
        fits.failed + fits.no_estimate,
        fits.no_estimate,
        fits.causes,
        fits.local,
        fits,
    )
