"""The bounds of ``CompetingRisksProportionalHazards``: on a cause's
coefficients (``param_cb``) and on the curves (``cb``).

The causes' partial likelihoods are the factors of the model's, so a
coefficient's bounds, and those of one cause's net curves, are its own
cause's fit's. The incidence of a cause and the survival of all of them are
functions of every cause's fit together: their bounds are of the case
bootstrap, every cause refitted to each resample of the units
(:mod:`surpyval.univariate.regression._resampled_curves`). A Fine-Gray model
is one fit for each cause, and its bounds are those of ``FineGray``."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.univariate.regression._aliasing import aliased_bound
from surpyval.univariate.regression._resampled_curves import (
    CurveHooks,
    curve_interval,
    on_curve,
    swapped,
    warn_past_the_end,
)
from surpyval.univariate.regression._summary import coefficient_names
from surpyval.utils.linalg import wald_bound_on_support
from surpyval.utils.shapes import check_paired_rows, keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    missing_cause_error,
    unknown_cause_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import (
    wald_by_name_needs_a_maximum,
    wald_needs_a_maximum,
)
from surpyval.utils.warnings import ignoring_warnings

_PARAMETER = ("wald", "lr", "bootstrap", "bca")


class CauseSpecificBoundsMixin(CurveHooks):
    """``param_cb`` and ``cb`` of ``CompetingRisksProportionalHazards``."""

    #: The rows fitted and the fit's options, for the bootstrap's refits
    #: (``model="Cox"``); not saved by ``to_dict``.
    _fit_data: "dict | None" = None

    _CURVE_ALTERNATIVE = (
        "ParametricCompetingRisksRegression.fit(x, Z, e), whose bounds need "
        "no refits"
    )
    _CURVE_NO_WALD = (
        "a covariance of the causes' baselines and coefficients together is "
        "not built",
        "method='bootstrap'",
    )
    _CURVE_NO_LR = (
        "the baselines have no likelihood of their own to profile (the "
        "partial likelihood does not hold them)",
        "method='bootstrap'",
    )

    def __getstate__(self) -> dict:
        # (the refits are drawn again where they are needed)
        state = dict(self.__dict__)
        state.pop("_refit_bounds", None)
        return state

    # -- the hooks of the curves' bounds ------------------------------------

    def _curve_coefficients(self: Any) -> npt.NDArray:
        return np.asarray(self.betas, dtype=float)

    def _curve_covariate_names(self: Any) -> list:
        return coefficient_names(self, np.shape(self.betas)[1])

    def _curve_refits(self: Any) -> RefitBounds:
        point = np.nan_to_num(np.asarray(self.params, dtype=float))
        kept = self.__dict__.get("_refit_bounds")
        if kept is None or kept.point != point.tobytes():
            kept = RefitBounds(self._case_resampling, point)
            self.__dict__["_refit_bounds"] = kept
        return kept

    def _case_resampling(self: Any) -> Resampling:
        """The case bootstrap: the units drawn with replacement, and every
        cause refitted to each resample."""
        data = self._fit_data

        def refit(resample: Resample) -> Any:
            keep = resample.counts > 0
            return type(self).fit(
                data["x"][keep],
                data["Z"][keep],
                data["e"][keep],
                c=data["c"][keep],
                n=resample.counts[keep],
                tl=None if data["tl"] is None else data["tl"][keep],
                tie_method=data["tie_method"],
                center=data["center"],
            )

        return Resampling(data["n"], refit)

    def _curve_known(
        self: Any, x: npt.NDArray, rows: npt.NDArray, event: Any = None
    ) -> npt.NDArray:
        """The chance of no failure by ``x``, or, given an ``event``, of
        none from that cause (one minus its incidence); ``nan`` at a time
        with no unit at risk."""
        data = self._fit_data
        if event is None:
            out = np.array(self.sf(x, rows), dtype=float)
        elif event in self.event_idx_map:
            out = 1.0 - np.asarray(self.cif(x, rows, event), dtype=float)
        else:
            # (a resample with no failure from the cause)
            out = np.ones(x.shape)
        out = out * np.ones(x.shape)
        out[x > np.max(data["x"])] = np.nan
        if data["tl"] is not None:
            out[x < np.min(data["tl"])] = np.nan
        return out

    # -- the bounds -----------------------------------------------------------

    @wald_needs_a_maximum
    def param_cb(
        self: Any,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on one cause's coefficient, by its ``name`` in
        :attr:`parameter_names`, ``"<cause>: <covariate>"``.

        ``method="wald"`` (the default) is from :meth:`standard_errors`, the
        interval of :meth:`summary`. The others are those of the cause's own
        fit, ``models[cause].param_cb``, whose partial likelihood is the
        cause's factor of the model's: ``"lr"`` (``model="Cox"``; the
        profile of the partial likelihood), ``"bootstrap"`` and ``"bca"``.
        A model restored with ``from_dict`` has the Wald bound alone.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.exponential(1 / (0.1 * np.exp(0.7 * Z[:, 0])))
        >>> t_b = rng.exponential(1 / 0.05, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = CompetingRisksProportionalHazards.fit(x, Z, e)
        >>> model.param_cb("a: coef_0").round(3)
        array([0.497, 1.195])
        >>> model.param_cb("a: coef_0", method="lr").round(3)
        array([0.501, 1.201])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        self._refuse_if_penalised()
        names = list(self.parameter_names)
        if name not in names:
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of {names}"
            )
        k = names.index(name)
        kinds: tuple[str, ...] = _PARAMETER
        gone: dict = {}
        if self.models is None:
            kinds = ("wald",)
            why = (
                "it needs the data the model was fitted to, which a model "
                "restored with from_dict does not keep",
                "method='wald' (the default)",
            )
            gone = {"lr": why, "bootstrap": why, "bca": why}
        method = check_bound_method(self, "param_cb", method, kinds, **gone)
        warn_past_tested(alpha_ci, method)

        def of_the_cause() -> npt.NDArray:
            cause = list(self.event_idx_map)[k // np.shape(self.betas)[1]]
            own = self.models[cause]
            return own.param_cb(
                own.parameter_names[k % np.shape(self.betas)[1]],
                alpha_ci=alpha_ci,
                bound=bound,
                method=method,
                n_boot=n_boot,
                random_state=random_state,
            )

        def check() -> None:
            # (an aliased coefficient is the cause's own model's too: what
            # it refuses is refused, and what it says is said by this one)
            if method == "wald":
                self.covariance()
            else:
                with ignoring_warnings():
                    of_the_cause()

        aliased = aliased_bound(self, name, bound, check)
        if aliased is not None:
            return aliased
        if method != "wald":
            return of_the_cause()
        variance = np.diag(np.asarray(self.covariance(), dtype=float))
        return wald_bound_on_support(
            float(self.params[k]),
            float(variance[k]),
            None,
            None,
            alpha_ci,
            bound,
            name=name,
        )

    @keeps_query_shape
    @wald_by_name_needs_a_maximum
    def cb(
        self: Any,
        x: npt.ArrayLike,
        Z: Any,
        event: Any = None,
        on: str = "cif",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "bootstrap",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the cumulative incidence of cause
        ``event`` (``on="cif"``, the default), or on the survival, failure
        probability or cumulative hazard (``on="sf"``, ``"ff"``, ``"Hf"``) of
        all causes (``event=None``) or of one cause's net ones.

        The incidence and the all-cause curves depend on every cause's fit,
        and their bounds are the case bootstrap's: the units are drawn with
        replacement, every cause is refitted to each resample, its baseline
        too, and the bounds at each time are the percentile
        (``method="bootstrap"``) or BCa (``"bca"``) interval of the refits'
        curves (Efron 1981; Davison and Hinkley 1997, sections 3.5 and 5.3).
        A resample with no failure from a cause has an incidence of 0 for
        it; one has no value past its own last observed time, and is left
        out there. Past the model's last observed time the bounds are
        ``nan``, with a warning.

        One cause's net curves are of its own Cox model, and so are their
        bounds: ``models[event].cb``, which has a Wald bound too. A
        Fine-Gray model's are ``FineGray``'s, on the incidence or one minus
        it (``on="sf"``).

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or pandas.DataFrame
            The covariates: one row for every time, or a row per time.
        event : optional
            The cause: needed for ``on="cif"``; for the others ``None`` is
            all causes.
        on : {'cif', 'sf', 'ff', 'Hf'}, optional
            The curve to bound (``'R'`` and ``'F'`` are aliases of ``'sf'``
            and ``'ff'``). Default ``'cif'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'bootstrap', 'bca', 'wald'}, optional
            As above; ``'wald'`` for a net curve or a Fine-Gray model.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.exponential(1 / (0.1 * np.exp(0.7 * Z[:, 0])))
        >>> t_b = rng.exponential(1 / 0.05, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = CompetingRisksProportionalHazards.fit(x, Z, e)
        >>> model.cif([2, 5], [1], "a").round(3)
        array([0.342, 0.574])
        >>> model.cb([2, 5], [1], "a", n_boot=50, random_state=1).round(3)
        array([[0.268, 0.432],
               [0.475, 0.665]])
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, ("cif", "sf", "R", "ff", "F", "Hf"))
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, BOUNDS)
        self._refuse_if_penalised()
        if event is None and (on == "cif" or self.model == "Fine-Gray"):
            raise missing_cause_error("The incidence's bound")
        if event is not None and event not in self.event_idx_map:
            raise unknown_cause_error(event, self.event_idx_map)
        if self.model == "Fine-Gray" or (event is not None and on != "cif"):
            return self._one_cause_cb(
                x, Z, event, on, alpha_ci, bound, method, n_boot, random_state
            )
        method = self._curve_method("cb", method)
        if self.weighted:
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                f"cb(method={method!r})",
                "a weighted bootstrap of the causes together is not built",
                "Use models[event].cb(x, Z), one cause's net curve, whose "
                "Wald bound is robust.",
            )
        warn_past_tested(alpha_ci, method)
        t = np.asarray(x, dtype=float).reshape(-1)
        rows = self._curve_rows(Z)
        check_paired_rows(t.size, rows.shape[0], grid=False)
        size = max(t.size, rows.shape[0]) if t.size else 0
        t = np.broadcast_to(t, (size,)) if size else t
        rows = np.broadcast_to(rows, (size, rows.shape[1]))
        # (an incidence is one minus the chance of none of its failures)
        curve = "ff" if on == "cif" else on

        def value(fit: Any) -> npt.NDArray:
            return fit._curve_known(t, rows, event)

        estimate = value(self)
        asked = ~np.isnan(t) & ~np.isnan(rows).any(axis=1)
        warn_past_the_end(t, asked & np.isnan(estimate))
        out = curve_interval(
            self,
            estimate,
            value,
            rows,
            [f"time {v:g}" for v in t],
            method,
            alpha_ci,
            swapped(bound, curve),
            n_boot,
            random_state,
        )
        return on_curve(out, curve, bound)

    def _one_cause_cb(
        self: Any,
        x: Any,
        Z: Any,
        event: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        method: Any,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The bounds of one cause's own curve, by its own model."""
        if self.models is None:
            raise ValueError(
                "cb needs each cause's own fit, which a model restored with "
                "from_dict does not keep: refit the model to its data."
            )
        method = check_bound_method(
            self, "cb", method, ("bootstrap", "wald"), lr=self._CURVE_NO_LR
        )
        how: dict = {"alpha_ci": alpha_ci, "bound": bound, "method": method}
        if method == "bootstrap":
            how.update(n_boot=n_boot, random_state=random_state)
        return self.models[event].cb(x, self._prepare_Z(Z), on=on, **how)
