"""The bounds of the Cox models with random effects on the curves they
predict and on the quantiles: the cluster bootstrap of
:mod:`~surpyval.univariate.regression._resampled_curves`, whole groups drawn
with replacement. The curves are of the population, or at a frailty given:
a fitted group's own effect is itself predicted from the group's data, and a
bound that took it as known would be too narrow."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import check_alpha_ci

from .._resampled_curves import (
    CurveHooks,
    curve_cb,
    curve_quantile_cb,
)
from ._curve_bounds import FrailtyBoundsMixin, refuses_group

_NO_WALD = (
    "the covariance of the baseline, one parameter for each event time, is "
    "not kept with the others'",
    "method='bootstrap'",
)
_NO_LR = (
    "a search over the baseline, one parameter for each event time, is not "
    "built",
    "method='bootstrap'",
)


def _at_risk(
    out: npt.NDArray, x: npt.NDArray, exits: npt.NDArray, entries: Any
) -> npt.NDArray:
    """The curve ``out`` at the times ``x``, ``nan`` where none of the units
    with these ``exits`` (and ``entries``) is at risk."""
    out = np.array(out, dtype=float) * np.ones(x.shape)
    out[x > np.max(exits)] = np.nan
    if entries is not None:
        out[x < np.min(entries)] = np.nan
    return out


class CoxFrailtyCurvesMixin(CurveHooks, FrailtyBoundsMixin):
    """``cb``, ``quantile_cb`` and ``kendall_tau_cb`` of ``CoxFrailty``."""

    _CURVE_ALTERNATIVE = (
        "WeibullFrailty.fit(x, Z, groups=groups), whose bounds need no refits"
    )
    _CURVE_NO_WALD = _NO_WALD
    _CURVE_NO_LR = _NO_LR

    def _curve_rows(self: Any, Z: Any) -> npt.NDArray:
        return FrailtyBoundsMixin._curve_rows(self, Z)

    def _curve_refits(self: Any) -> Any:
        return self._cluster_bootstrap()

    def _curve_steps(self: Any, row: npt.NDArray, **given: Any) -> Any:
        return np.asarray(self.x, dtype=float)

    def _curve_known(
        self: Any,
        x: npt.NDArray,
        rows: npt.NDArray,
        frailty: "float | None" = None,
    ) -> npt.NDArray:
        """:meth:`sf`, ``nan`` past the last observed time."""
        Z = rows if self.beta.size else None
        out = self.sf(x, Z, frailty=frailty)
        return _at_risk(out, x, self._fit_data["x"], None)

    @refuses_group
    @keeps_query_shape
    def cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 1000,
        random_state: Any = None,
        frailty: "float | None" = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the predicted survival ``sf``,
        failure probability ``ff`` or cumulative hazard ``Hf`` of the
        population (marginal, the default), or of a unit whose ``frailty``
        is given, by the cluster bootstrap: whole groups are drawn with
        replacement, the model is refitted to each resample, its baseline
        and the frailty's ``theta`` too, and the bounds at each time are the
        interval of the refits' curves there (Davison and Hinkley 1997,
        section 3.8).

        A refit has no value past its own last observed time, and is left
        out there. Past the model's last observed time the bounds are
        ``nan``, with a warning. Before the first event every curve is 1,
        and so are its bounds. The groups are the sample: with few of them
        the bounds hold the curve less often than they say.

        A bound for a fitted group (``sf(x, Z, group=...)``) is not offered:
        the group's frailty is predicted from its own data, and taken as
        known would give too narrow a bound.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or pandas.DataFrame, optional
            The covariates: one row for every time, or a row per time.
        on : {'sf', 'ff', 'Hf'}, optional
            The curve to bound (``'R'`` and ``'F'`` are aliases of ``'sf'``
            and ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'bootstrap', 'bca'}, optional
            The percentile interval (the default) or Efron's BCa interval,
            whose acceleration is from refits with each group left out.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling.
        frailty : float, optional
            A frailty to condition on; marginal if left out.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxFrailty
        >>> from surpyval.datasets import load_kidney
        >>> df = load_kidney()
        >>> model = CoxFrailty.fit(
        ...     df["time"], Z=(df["sex"] == 2).values[:, None],
        ...     c=1 - df["status"], groups=df["id"]
        ... )
        >>> model.sf([30, 100], [1]).round(3)
        array([0.753, 0.577])
        >>> model.cb([30, 100], [1], n_boot=50, random_state=1).round(3)
        array([[0.61 , 0.859],
               [0.412, 0.712]])
        """
        check_alpha_ci(alpha_ci)
        self._resolve_frailty(None, frailty)
        return curve_cb(
            self,
            x,
            Z,
            on,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            frailty=frailty,
        )

    @refuses_group
    @keeps_query_shape
    def quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 1000,
        random_state: Any = None,
        frailty: "float | None" = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantiles :meth:`qf` (the median life at
        ``p=0.5``), by the cluster bootstrap of :meth:`cb`: the percentile
        interval of the refits' own quantiles. An end is ``nan`` where too
        many of the refits' curves stop short of ``p``.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure.
        Z : array like or pandas.DataFrame, optional
            The covariates: one row for every ``p``, or a row for each.
        alpha_ci, bound, method, n_boot, random_state, frailty
            As for :meth:`cb` (there is no BCa interval).
        """
        check_alpha_ci(alpha_ci)
        self._resolve_frailty(None, frailty)
        return curve_quantile_cb(
            self,
            p,
            Z,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            frailty=frailty,
        )


class MixedEffectsCurvesMixin(CurveHooks):
    """``cb`` and ``quantile_cb`` of ``CoxMixedEffects``."""

    _CURVE_ALTERNATIVE = (
        "Frailty(Weibull, family='lognormal'), whose bounds need no refits"
    )
    _CURVE_NO_WALD = _NO_WALD
    _CURVE_NO_LR = _NO_LR

    def _curve_has_data(self: Any) -> bool:
        return self.__dict__.get("_prep") is not None

    def _curve_rows(self: Any, Z: Any) -> npt.NDArray:
        return self._rows(Z)

    def _curve_refits(self: Any) -> Any:
        return self._cluster_bootstrap()

    def _curve_steps(
        self: Any, row: npt.NDArray, stratum: Any = None, marginal: bool = True
    ) -> Any:
        if self._without(stratum):
            return np.zeros(1)
        return np.asarray(self._baseline(stratum)["x"], dtype=float)

    def _without(self: Any, stratum: Any) -> bool:
        """Whether none of the data are of the ``stratum`` (a refit's can
        lack it)."""
        return self.strata is not None and str(stratum) not in self.strata

    def _curve_known(
        self: Any,
        x: npt.NDArray,
        rows: npt.NDArray,
        stratum: Any = None,
        marginal: bool = True,
    ) -> npt.NDArray:
        """:meth:`sf`, ``nan`` at a time with no unit of the ``stratum`` at
        risk."""
        if self._without(stratum):
            return np.full(x.shape, np.nan)
        data, of = self._prep, slice(None)
        if data.strata is not None:
            codes = [str(v) for v in data.strata_labels]
            of = np.asarray(data.strata) == codes.index(str(stratum))
        Z = rows if self.beta.size else None
        out = self.sf(x, Z, marginal=marginal, stratum=stratum)
        entries = data.tl[of] if data.truncated else None
        return _at_risk(out, x, data.x[of], entries)

    @refuses_group
    @keeps_query_shape
    def cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 1000,
        random_state: Any = None,
        marginal: bool = True,
        stratum: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the predicted survival ``sf``,
        failure probability ``ff`` or cumulative hazard ``Hf`` of a unit of
        a new group, by the cluster bootstrap: whole groups are drawn with
        replacement, the model is refitted to each resample, its baseline
        and the random effects' variances too, and the bounds at each time
        are the interval of the refits' curves there (Davison and Hinkley
        1997, section 3.8).

        A refit has no value past its own last observed time, and is left
        out there. Past the model's last observed time the bounds are
        ``nan``, with a warning. Before the first event every curve is 1,
        and so are its bounds. The groups are the sample: with few of them
        the bounds hold the curve less often than they say. Crossed terms
        have no group to draw, and no bound.

        A bound for a fitted group (``sf(x, Z, group=...)``) is not offered:
        the group's effect is predicted from its own data, and taken as
        known would give too narrow a bound.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or pandas.DataFrame, optional
            The covariates: one row for every time, or a row per time.
        on, alpha_ci, bound, method, n_boot, random_state
            As for :meth:`CoxFrailtyModel.cb
            <surpyval.univariate.regression.frailty.cox_frailty.CoxFrailtyModel.cb>`.
        marginal : bool, optional
            The random effects integrated out (the default), or, with
            ``False``, at 0 (a typical group), as for :meth:`sf`.
        stratum : optional
            The stratum of a stratified fit, whose baseline is used.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxMixedEffects
        >>> from surpyval.datasets import load_kidney
        >>> df = load_kidney()
        >>> model = CoxMixedEffects.fit(
        ...     df["time"], Z=(df["sex"] == 2).values[:, None],
        ...     c=1 - df["status"], groups=df["id"]
        ... )
        >>> model.sf([30, 100], [[1], [1]]).round(3)
        array([0.709, 0.526])
        >>> how = dict(alpha_ci=0.1, n_boot=50, random_state=1)
        >>> model.cb([30, 100], [1], **how).round(3)
        array([[0.633, 0.792],
               [0.39 , 0.659]])
        """
        check_alpha_ci(alpha_ci)
        self._baseline(stratum)
        return curve_cb(
            self,
            x,
            Z,
            on,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            stratum=stratum,
            marginal=marginal,
        )

    @refuses_group
    @keeps_query_shape
    def quantile_cb(
        self: Any,
        p: npt.ArrayLike,
        Z: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 1000,
        random_state: Any = None,
        marginal: bool = True,
        stratum: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the quantiles :meth:`qf` (the median life at
        ``p=0.5``), by the cluster bootstrap of :meth:`cb`: the percentile
        interval of the refits' own quantiles. An end is ``nan`` where too
        many of the refits' curves stop short of ``p``.

        Parameters
        ----------
        p : array like or scalar
            The probabilities of failure.
        Z : array like or pandas.DataFrame, optional
            The covariates: one row for every ``p``, or a row for each.
        alpha_ci, bound, method, n_boot, random_state, marginal, stratum
            As for :meth:`cb` (there is no BCa interval).
        """
        check_alpha_ci(alpha_ci)
        self._baseline(stratum)
        return curve_quantile_cb(
            self,
            p,
            Z,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            stratum=stratum,
            marginal=marginal,
        )
