"""The parameter covariance and Wald confidence bounds of a fitted
parametric regression model.

``InferenceMixin`` holds them for
:class:`~surpyval.univariate.regression.parametric_regression_model.ParametricRegressionModel`,
which inherits it: ``covariance`` (the inverse of the observed
information, exact where the fit kept it), ``standard_errors``,
``param_cb``, and ``cb``, the bounds on the functions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy.typing as npt
from autograd import hessian, jacobian
from scipy.special import ndtri

import surpyval.utils.boxed_numpy as np
from surpyval.univariate._quantile_at_share import (
    Share,
    warn_quantile_at_share,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.linalg import (
    bound_signs,
    cb_link,
    delta_method_se,
    link_band,
    log_transformed_cb,
    numerical_hessian,
    sf_link_from_H,
    wald_bound_on_support,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.untold import (
    Untold,
    carried,
    known_part,
    untold_of,
    with_untold,
)
from surpyval.utils.validation import (
    BOUNDS,
    CB_ON,
    check_alpha_ci,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_at_the_limit, wald_needs_a_maximum
from surpyval.utils.warnings import warn_no_covariance
from surpyval.utils.weights import ENOUGH_UNITS

from ._aliasing import aliased_bound
from ._bounds import logit_sf_bound, logit_transformed_cb
from ._count_life import count_quantile_cb, is_discrete
from ._every_peak import warn_if_left_out
from ._ran_off import failures_at

if TYPE_CHECKING:
    import pandas as pd

    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )
    from surpyval.utils.surpyval_data import SurpyvalData

    from ._covariate_link import CovariateLink
    from .accelerated_life.lifemodel import LifeModel


def _nan_outside(out: Any, outside: npt.NDArray | None) -> Any:
    """``out`` (one bound per point, or two on the last axis) with the
    points ``outside`` an additive model's support set to nan."""
    if outside is None:
        return out
    out = np.array(out, dtype=float)
    mask = np.broadcast_to(outside, out.shape[: np.ndim(outside)])
    out[mask] = np.nan
    return out


class InferenceMixin:
    """The covariance and confidence bounds of a
    :class:`ParametricRegressionModel`, which inherits this mixin.

    Separated from ``ParametricRegressionModel`` to keep the inference in
    one place; every method here reads the fitted model through the
    attributes and helpers ``ParametricRegressionModel`` defines.
    """

    #: Of a fit with weights whose units are too few for a covariance, once
    #: that was asked for: what is too few (``weights.units_too_few``).
    _too_few_units: Any = None
    #: Of a fit with weights whose units are enough, what none of them tells
    #: of (``utils.untold``), in the parameters its bounds are computed in,
    #: with their centre.
    _untold: tuple | None = None
    #: The two of the robust covariance last asked for, over its clusters or
    #: units.
    _too_few_for_robust: Any = None
    _untold_for_robust: tuple | None = None
    #: What no unit tells of in a model restored from a dict: in the reported
    #: parameters,
    #: and in those.
    _restored_untold: tuple | None = None

    if TYPE_CHECKING:
        # Supplied by ParametricRegressionModel, the one class that
        # inherits this mixin. Declared rather than defined so the methods
        # below type check without the mixin pretending to own them.
        params: npt.NDArray
        k_dist: int
        kind: str
        fixed: dict[str, float]
        distribution: ParametricFitter
        reg_model: CovariateLink | LifeModel
        model: Any
        data: SurpyvalData
        res: Any
        center: npt.NDArray | None
        _fit_centring: tuple | None
        _information: tuple | None
        _solved_covariance: npt.NDArray | None
        _covariance_cache: tuple | None
        _restored_covariance: npt.NDArray | None
        _restored_inference: tuple | None
        _restored: bool
        _lr_searches: list | None
        _bootstrap_refits: dict | None
        is_tvc: bool
        _ran_off: frozenset

        @property
        def _by_moments(self) -> bool: ...

        def _columns_of(self, coefficients: list[int]) -> set[int]: ...

        @property
        def parameter_names(self) -> list: ...

        @property
        def aliased(self) -> npt.NDArray: ...
        @property
        def life_parameter(self) -> str | None: ...
        def _eval_params(self) -> npt.NDArray: ...
        def _held(self) -> set: ...
        def _n_covariates(self) -> int: ...

        def qf(
            self,
            p: npt.ArrayLike,
            Z: npt.ArrayLike | pd.DataFrame,
            *,
            grid: bool = False,
        ) -> npt.NDArray: ...
        def _is_accelerated_life(self) -> bool: ...
        def _is_additive(self) -> bool: ...
        def _life_relation(self) -> str: ...

        def _prepare_Z(
            self, Z: npt.ArrayLike | pd.DataFrame
        ) -> npt.NDArray: ...

        def _centred(
            self, Z: npt.ArrayLike, center: npt.NDArray | None = None
        ) -> Any: ...

        def _outside_support(
            self,
            x: npt.ArrayLike,
            Z: npt.NDArray,
            valid: Any = True,
        ) -> npt.NDArray | None: ...

        def _rounded_below_0(
            self, x: npt.ArrayLike, Z: npt.NDArray
        ) -> npt.NDArray: ...

        def _at_centre_where_rounded(
            self, x: npt.ArrayLike, rows: npt.NDArray, center: Any
        ) -> Any: ...

        def _warn_wald_past_support(
            self, *args: Any, **kwargs: Any
        ) -> None: ...

    # -- confidence bounds -------------------------------------------------

    def _check_inference(self, method: str = "wald") -> None:
        if method in ("bootstrap", "bca") and self._by_moments:
            return
        # A penalised fit has no covariance or bounds (_penalised), and one
        # by moments or spacings only the bootstrap's (_moment_fit).
        from ._penalised import refuse_if_penalised

        refuse_if_penalised(self)
        # A model deserialised with a stored covariance can produce bounds
        # without the original data.
        if self._restored_covariance is not None:
            return
        if self._restored:
            # Restored without a covariance: to_dict stores one only when
            # it was finite at fit time, and the data are not stored.
            raise ValueError(
                "Confidence bounds are unavailable: this model was restored "
                "from a dict that carries no parameter covariance (it could "
                "not be computed when the model was saved), and a restored "
                "model does not keep the data to recompute it."
            )
        if not hasattr(self, "data") or getattr(self, "res", None) is None:
            from surpyval.utils.validation import bound_owner

            raise ValueError(
                "Confidence bounds are only available for models fit from "
                "data; this model was built from parameters (with_params or "
                "from_params) and carries no likelihood or covariance. Fit "
                f"it to the data with {bound_owner(self)}.fit(...) for its "
                "bounds."
            )

    def _refuse_weighted_method(self, method: str) -> None:
        """Refuse the likelihood-ratio bounds of a fit with weights ``w``,
        which weights make invalid. The bootstrap of a weighted fit is the
        case bootstrap, as of any other (``_bootstrap.resampling``)."""
        if not getattr(self, "weighted", False):
            return
        from surpyval.utils.weights import refuse_lr

        if method == "lr":
            raise refuse_lr()

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        Approximate covariance matrix of the fitted parameters, ordered to
        match :attr:`parameter_names`. Computed as the inverse of the Hessian
        of the negative log-likelihood at the MLE (the observed
        information): the exact one the fit computed with autograd to check
        its answer. It falls back to a numerical Hessian where there is
        none at the fitted parameters: an accelerated-life fit (which makes
        no such check), a fit with no finite maximum, one whose Hessian
        there is not positive definite, or a model whose parameters or
        data have changed since the fit. Fixed parameters get
        a zero row/column. It is computed once, and kept while the
        parameters stay as they are.

        A parameter driven to a boundary breaks the Wald approximation; the
        covariance is then returned filled with ``nan`` (with a warning). So
        it is for a fit with weights ``w`` whose units are too few: it needs
        at least one more that differs than there are free parameters. Where
        one unit alone tells of a coefficient, as the only one of its group,
        its row and column are ``nan``, and a warning names it.

        For a fit on centred covariates (#463) the information is that of
        the centred fit, carried to the reported parameters (the baseline
        at ``Z = 0``) by the jacobian of the map between them.
        """
        return known_part(self._whole_covariance())

    def _whole_covariance(self) -> npt.NDArray:
        """:meth:`covariance` with no ``nan`` for what no unit tells of: it
        is carried with it (``utils.untold``)."""
        restored = self._restored_covariance
        if restored is not None:
            return self._saved_with_untold(restored, 0)
        self._check_inference()
        limit = self._limit_state()
        if limit is not None:
            return limit[3]
        _, _, cov = self._inference_state()
        if self._fit_centring is not None:
            cov = carried(cov, self._fit_centring[2])
        if self.aliased.size:
            # No variance for a coefficient that was not estimated (#476).
            cov = with_untold(np.array(cov, dtype=float), untold_of(cov))
            cov[self.k_dist + self.aliased, :] = np.nan
            cov[:, self.k_dist + self.aliased] = np.nan
        return cov

    def _saved_with_untold(self, cov: npt.NDArray, inner: int) -> npt.NDArray:
        """The covariance ``cov`` of a model restored from a dict with what
        no unit tells of, of the reported parameters or the ``inner``."""
        if self._restored_untold is None:
            return cov
        self._say_untold()
        return with_untold(cov, self._restored_untold[inner])

    def _inference_state(
        self,
    ) -> tuple[npt.NDArray, npt.NDArray | None, npt.NDArray]:
        """``(params, center, covariance)`` of the parameterisation the
        confidence bounds are computed in: that of the centred fit behind
        a model that reports its baseline at 0 (#463), where the
        coefficients and the baseline are not nearly collinear, else the
        model's own."""
        limit = self._limit_state()
        if limit is not None:
            return limit[:3]
        restored = self._restored_covariance
        if restored is not None:
            state = self._restored_inference
            if state is not None:
                # The centred fit's, as the original model computes its
                # bounds (#664).
                return (
                    state[0],
                    state[1],
                    self._saved_with_untold(state[2].copy(), 1),
                )
            return (
                np.asarray(self._eval_params(), dtype=float),
                self.center,
                self._saved_with_untold(restored, 0),
            )
        if self._fit_centring is not None:
            params, center = self._fit_centring[:2]
        else:
            params, center = self._eval_params(), self.center
        p_hat = np.asarray(params, dtype=float)
        return p_hat, center, self._observed_covariance(p_hat, center)

    def _limit_state(self) -> tuple | None:
        """:meth:`_inference_state` for the bounds that stay of a fit whose
        coefficients ``_ran_off`` ran off (``_ran_off``), and
        :meth:`covariance` with it: ``(params, center, covariance,
        covariance at Z = 0)``; ``None`` for any other bound. The
        information of what ran off falls to 0, and a numerical one is
        rounding that spoils the others' (a standard error of almost 0 has
        been seen). So it is held here, with the
        baseline at the covariates of the units that failed, where nothing
        else moves with it: what is left is the information of the units that
        are left. ``None`` where the baseline cannot be put there."""
        from ._fit_skeleton import origin_entry

        if not self._ran_off or not wald_at_the_limit():
            return None
        names = list(self.parameter_names)
        k = self.k_dist
        off = [i for i, name in enumerate(names) if name in self._ran_off]
        columns = sorted(self._columns_of([i for i in off if i >= k]))
        data = self.data
        failed = failures_at(columns, data.Z, data.c)
        if failed is None:
            return None
        raw = np.asarray(self._eval_params(), dtype=float)
        at: Any = self.center
        params, entry = raw, origin_entry(self.kind, self.distribution)
        if entry is not None and self._fit_centring is not None:
            params, at = self._fit_centring[:2]
        at = np.zeros(np.shape(data.Z)[1]) if at is None else np.array(at)
        to, back = at.astype(float), np.eye(len(names))
        to[columns] = failed
        if entry is None:
            if np.any(to != at):
                return None
        else:

            def moved(p: npt.NDArray, by: npt.NDArray) -> npt.NDArray:
                return np.concatenate(
                    [np.array(entry[1](p[:k], np.dot(p[k:], by))), p[k:]]
                )

            params = moved(np.asarray(params, dtype=float), at - to)
            home = np.zeros(to.size) if self.center is None else self.center
            back = jacobian(lambda p: moved(p, to - home))(params)
        cov = self._observed_covariance(
            params, to, tuple(names[i] for i in off if i >= k)
        )
        return params, to, cov, carried(cov, back)

    def _observed_covariance(
        self,
        p_hat: npt.NDArray,
        center: npt.NDArray | None,
        known: tuple = (),
    ) -> npt.NDArray:
        """The inverse of the Hessian of the negative log-likelihood at
        ``p_hat``, the baseline at ``center``: the exact one the fit kept
        (``_information``) if it was computed at that point, else a
        numerical one. A covariance computed is kept, and returned (as a
        copy) while the point is the same. The parameters named in
        ``known`` are held at their values, as the fixed ones are."""
        point = self._covariance_point(p_hat, center)
        cached = self._covariance_cache
        same = cached is not None and _same_point(cached[0], point)
        if cached is not None and same and not known:
            self._say_untold()
            untold = None if self._untold is None else self._untold[0]
            return with_untold(cached[1].copy(), untold)
        names = self.parameter_names
        held = self._held() | self._on_an_end() | set(known)
        free = [i for i, nm in enumerate(names) if nm not in held]
        n = len(names)
        cov = np.zeros((n, n))
        if not free:
            return cov
        cov_free = self._inverse_information(p_hat, center, free, bool(known))
        if cov_free is None:
            warn_no_covariance()
            return np.full((n, n), np.nan)
        cov[np.ix_(free, free)] = cov_free
        data = getattr(self, "data", None)
        if getattr(data, "w", None) is not None:
            self._untold = None
            cov = self._robust_covariance(p_hat, center, free, cov)
            if np.any(np.isnan(cov)):
                # (and said again wherever it is asked for)
                return cov
            self._say_untold()
        if not known:
            self._covariance_cache = (point, np.array(cov, subok=False))
        return cov

    def _inverse_information(
        self,
        p_hat: npt.NDArray,
        center: npt.NDArray | None,
        free: list,
        exact: bool = False,
    ) -> npt.NDArray | None:
        """The inverse of the Hessian of the negative log-likelihood (the
        weighted one, for a fit with weights) in the ``free`` parameters
        at ``p_hat``, the baseline at ``center``: the exact Hessian the
        fit kept (``_information``) if it was computed at that point, else
        a numerical one; with ``exact``, that of autograd in ``free``, where
        it has one. None where it is not finite or not invertible."""
        point = self._covariance_point(p_hat, center)
        step = self._hessian_step(p_hat)[free]
        info = self._information
        H: Any = None
        if exact:
            H = self._exact_information(p_hat, center, free)
        elif info is not None and _same_point(info[0], point):
            known = self._solved_covariance
            if known is not None:
                least = np.finfo(float).tiny
                fits = np.all(np.isfinite(known)) and np.all(
                    np.diag(known) >= least
                )
                return known.copy() if fits else None
            H = info[1]
        if H is None:
            H = self._numerical_information(p_hat, center, free, step)
        if not np.all(np.isfinite(H)):
            return None
        # Invert in step-scaled coordinates: with a parameter many orders
        # of magnitude from the others the raw information matrix is too
        # ill-conditioned to invert directly.
        try:
            return np.linalg.inv(H * np.outer(step, step)) * np.outer(
                step, step
            )
        except np.linalg.LinAlgError:
            return None

    def _robust_covariance(
        self,
        p_hat: npt.NDArray,
        center: npt.NDArray | None,
        free: list,
        cov: npt.NDArray,
        group: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """The robust (sandwich) covariance of a fit with weights ``w``:
        ``cov`` (the inverse of the weighted information) on either side
        of the meat ``sum n w^2 s s'`` of the rows' scores in the free
        parameters (``surpyval.utils.weights``). With ``group``, each row's
        cluster (an integer from 0, one per row of the data), the meat is
        ``sum_g u_g u_g'`` instead, ``u_g`` the sum of ``n w s`` over
        cluster ``g``'s rows."""
        from surpyval.utils.weights import (
            row_scores,
            sandwich,
            units_too_few,
            untold,
            what_rows_are,
        )

        data = self.data
        if center is not None and np.any(center):
            from ._fit_skeleton import centred_copy

            data = centred_copy(data, center)
        model = self.model
        p_hat = np.asarray(p_hat, dtype=float)

        def loglik(d: Any, th: Any) -> Any:
            full = [p_hat[i] for i in range(len(p_hat))]
            for k, i in enumerate(free):
                full[i] = th[k]
            return -model.neg_ll(d, *full)

        scores = row_scores(loglik, data, p_hat[free])
        bread = cov[np.ix_(free, free)]
        out = np.zeros_like(cov)
        weights = data.likelihood_weights
        assert weights is not None
        if group is None:
            few = units_too_few(
                bread,
                scores,
                data.n,
                weights,
                what_rows_are(data, np.asarray(data.Z)),
            )
            self._too_few_units = None
            if few is not None and few.different <= few.parameters:
                self._too_few_units = few
                self._say_too_few()
                return np.full(cov.shape, np.nan)
            out[np.ix_(free, free)] = sandwich(bread, scores, data.n, weights)
            if few is None:
                return out
            # (a group of one unit, say: the others' are good)
            whole = np.zeros((len(scores), len(cov)))
            whole[:, free] = scores
            found = untold(cov, whole, data.n, weights)
            self._untold = None if found is None else (found, center)
            return with_untold(out, found)
        import numpy as onp

        omega = onp.asarray(data.n, dtype=float) * weights
        sums = onp.zeros((int(group.max()) + 1, scores.shape[1]))
        onp.add.at(sums, group, omega[:, None] * scores)
        from ._robust import one_cluster_for_robust

        whole = onp.zeros((len(sums), len(cov)))
        whole[:, free] = sums
        if one_cluster_for_robust(
            self,  # type: ignore[arg-type]
            cov,
            whole,
            center,
        ):
            return np.full(cov.shape, np.nan)
        clustered = bread @ (sums.T @ sums) @ bread
        out[np.ix_(free, free)] = 0.5 * (clustered + clustered.T)
        return out

    def _names_untold(self, robust: bool = False) -> tuple:
        """The names of the reported parameters that rest on what no unit
        tells of; with ``robust``, no cluster (or unit) of the robust
        covariance last asked for."""
        found = self._untold_for_robust if robust else self._untold
        if self._restored_untold is not None:
            untold = self._restored_untold[0]
        elif found is None:
            return ()
        else:
            untold, center = found
            if self._fit_centring is not None and np.array_equal(
                np.asarray(center), self._fit_centring[1]
            ):
                untold = untold.through(self._fit_centring[2])
        at = untold.touched(np.eye(len(untold.bread)))
        return tuple(np.array(self.parameter_names)[at].tolist())

    def _say_too_few(self) -> None:
        """Warn that a fit with weights has too few units for a covariance,
        or for some of it, if so."""
        few = self._too_few_units
        if few is None:
            self._say_untold()
            return
        warn_no_covariance(
            f"The model has no covariance: {few.why()}. Its standard errors "
            f"and Wald bounds are nan. {ENOUGH_UNITS}"
        )

    def _say_untold(self, robust: str | None = None) -> None:
        """Warn of the parameters that rest on what no unit tells of, if
        any; or of the robust covariance, over its ``robust`` (``"unit"`` or
        ``"cluster"``)."""
        names = self._names_untold(robust is not None)
        unit = robust or "unit"
        if not names:
            return
        many = len(names) > 1
        warn_no_covariance(
            f"{', '.join(names)} {'have' if many else 'has'} no "
            f"{'robust ' if robust else ''}standard error (nan). "
            f"{'It' if robust else 'With weights (w) it'} comes from how the "
            f"{unit}s differ from each other, and too few {unit}s tell of "
            f"{'these parameters' if many else 'this parameter'}: "
            + (
                "a group that lies in one cluster only, say. "
                if unit == "cluster"
                else "one unit alone in its group, say, whatever its age. "
            )
            + f"Wald bounds that rest on {'them' if many else 'it'} are nan "
            f"too, and all others {'stay' if robust else 'are good'}. Give "
            f"the group more {unit}s, or "
            "join it to another."
        )

    def _untold_entry(self, cov: npt.NDArray) -> dict:
        """What is saved of it for the reported covariance ``cov``, with
        :meth:`_restore_untold`: the directions and the inverse information
        of the reported parameters, and of those that the bounds are
        computed in, where they are others."""
        untold = untold_of(cov)
        if untold is None:
            return {}
        out: dict[str, Any] = {
            "ways": untold.ways.tolist(),
            "bread": untold.bread.tolist(),
        }
        if self._restored_untold is not None:
            inner = self._restored_untold[1]
        else:
            inner = None if self._untold is None else self._untold[0]
        if inner is not None:
            out["inner_ways"] = inner.ways.tolist()
            out["inner_bread"] = inner.bread.tolist()
        return {"untold": out}

    def _restore_untold(self, model_dict: dict) -> None:
        """Take up :meth:`_untold_entry`."""
        saved = model_dict.get("untold")
        if saved is None:
            return
        n = len(self.parameter_names)
        both = [
            Untold(
                np.array(saved[ways], dtype=float).reshape(n, -1),
                np.array(saved[bread], dtype=float).reshape(n, n),
            )
            for ways, bread in (
                ("ways", "bread"),
                ("inner_ways", "inner_bread"),
            )
        ]
        self._restored_untold = (both[0], both[1])

    def _covariance_point(
        self, p_hat: npt.ArrayLike, center: npt.ArrayLike | None
    ) -> tuple:
        """What the covariance at ``p_hat``, the baseline at ``center``,
        is a function of: those two (copied, and a centre of zeros read as
        none), the data and the names of the fixed parameters. Two points
        are the same by :func:`_same_point`."""
        centre = None
        if center is not None and np.any(center):
            centre = np.array(center, dtype=float)
        return (
            np.array(p_hat, dtype=float),
            centre,
            getattr(self, "data", None),
            tuple(sorted(self.fixed)),
        )

    def _exact_information(
        self, p_hat: npt.NDArray, center: npt.NDArray | None, free: list
    ) -> npt.NDArray | None:
        """The Hessian of :meth:`_numerical_information` by autograd, or
        ``None`` where it cannot take it."""
        neg_ll = self._neg_ll_in(p_hat, center, free)
        with np.errstate(all="ignore"):
            try:
                H = np.asarray(hessian(neg_ll)(p_hat[free]), dtype=float)
            except (TypeError, ValueError, NotImplementedError):
                return None
        return H if np.all(np.isfinite(H)) else None

    def _numerical_information(
        self,
        p_hat: npt.NDArray,
        center: npt.NDArray | None,
        free: list,
        step: npt.NDArray,
    ) -> npt.NDArray:
        """The numerical Hessian of the negative log-likelihood in the free
        parameters at ``p_hat``, the baseline at ``center``."""
        neg_ll = self._neg_ll_in(p_hat, center, free)
        return numerical_hessian(neg_ll, p_hat[free], step)

    def _neg_ll_in(
        self, p_hat: npt.NDArray, center: npt.NDArray | None, free: list
    ) -> Any:
        """The negative log-likelihood as a function of the ``free``
        parameters, the others at ``p_hat`` and the baseline at
        ``center``."""
        data = self.data
        if center is not None and np.any(center):
            from ._fit_skeleton import centred_copy

            data = centred_copy(data, center)
        where = {i: j for j, i in enumerate(free)}

        def neg_ll_free(free_vals: npt.NDArray) -> Any:
            full = [
                free_vals[where[i]] if i in where else p_hat[i]
                for i in range(len(p_hat))
            ]
            return self.model.neg_ll(data, *full)

        return neg_ll_free

    def _parameter_bounds(self) -> list:
        """``(lower, upper)`` for every entry of ``params``: the
        distribution's support bounds, then the life model's parameter
        bounds for an accelerated-life model and the limits of a proportional
        hazards fitter of the user's own (the other families' coefficients
        are unbounded)."""
        n_phi = len(self.params) - self.k_dist
        phi_bounds: Any = ((None, None),) * n_phi
        whose = self.reg_model if self._is_accelerated_life() else self.model
        declared = getattr(whose, "phi_bounds", None)
        if declared is not None:
            if callable(declared):
                Z = getattr(getattr(self, "data", None), "Z", None)
                # A model restored without its data: unbounded.
                declared = phi_bounds if Z is None else declared(np.asarray(Z))
            phi_bounds = declared
        return [*self.distribution.bounds, *phi_bounds]

    def _hessian_step(self, p_hat: npt.NDArray) -> npt.NDArray:
        """Finite-difference step for the covariance Hessian, and the
        scale its inversion (numerical or exact) is done in.

        The usual ``eps**(1/3) * max(|p|, 1e-2)``, except that a parameter
        closer to one of its bounds than a few steps gets a step relative
        to that distance. The absolute floor is far larger than, say, an
        accelerated-life coefficient of 5.6e-22 (``InversePower``'s ``a``
        for lives in the thousands), so the difference stepped outside the
        support and the covariance came back nan.
        """
        h = np.finfo(float).eps ** (1.0 / 3.0)
        step = h * np.maximum(np.abs(p_hat), 1e-2)
        for i, (lower, upper) in enumerate(self._parameter_bounds()):
            gaps = [
                p_hat[i] - lower if lower is not None else np.inf,
                upper - p_hat[i] if upper is not None else np.inf,
            ]
            gap = min(gaps)
            if 0 < gap < 10 * step[i]:
                step[i] = h * gap
        return step

    def _gradient_step(
        self, p_hat: npt.NDArray, cov: npt.NDArray | None
    ) -> npt.NDArray:
        """Finite-difference step for a first derivative at ``p_hat`` (the
        rows' scores of a robust covariance, a bootstrap's acceleration):
        ``eps**(1/3)`` of each parameter's standard error (from ``cov``,
        in the parameterisation of ``p_hat``), which moves with the
        parameter's unit, so the derivative does not depend on it; the
        :meth:`_hessian_step` where there is no usable standard error, and
        never longer than that step where it is shortened near a bound.

        The :meth:`_hessian_step` alone has a fixed floor (``1e-2`` of a
        parameter), far too long a step for an additive hazard's
        coefficient of 1e-10 per second: the cluster-robust bounds of a
        log-normal additive hazards fit were 16 times as wide with its
        times in millionths of their unit as in the unit itself.
        """
        plain = self._hessian_step(p_hat)
        if cov is None:
            return plain
        h = np.finfo(float).eps ** (1.0 / 3.0)
        with np.errstate(invalid="ignore"):
            sd = np.sqrt(np.diag(np.asarray(cov, dtype=float)))
        usable = np.isfinite(sd) & (sd > 0)
        step = np.where(usable, h * np.where(usable, sd, 1.0), plain)
        near = plain < h * np.maximum(np.abs(p_hat), 1e-2)
        return np.where(near, np.minimum(step, plain), step)

    def _on_an_end(self) -> set:
        """The estimated parameters at an end of their range, which have no
        standard error and are taken as known by the others' (none, but for a
        model that says so)."""
        return set()

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        Standard errors of the fitted parameters (square roots of the diagonal
        of :meth:`covariance`), ordered to match :attr:`parameter_names`.
        A fixed parameter's is 0, as is that of an accelerated life model's
        life parameter, whose slot in ``params`` holds a placeholder 1
        (the life model gives the life at each stress): index the
        life-model parameters by name, or use :meth:`summary`, which
        leaves the placeholder out. That of a mixture-cure model's ``lfp_p``
        whose estimate is 1, the end of its range, is ``nan``.
        """
        with np.errstate(invalid="ignore"):
            errors = np.sqrt(np.diag(self.covariance()))
        ends = [name in self._on_an_end() for name in self.parameter_names]
        errors[ends] = np.nan
        return errors

    def robust_covariance(
        self, cluster: npt.ArrayLike | None = None
    ) -> npt.NDArray:
        """
        Robust ("sandwich") covariance of the fitted parameters, ordered
        to match :attr:`parameter_names`:
        :math:`A^{-1} B A^{-1}`, the model-based covariance
        :math:`A^{-1}` (:meth:`covariance`) around the sum :math:`B` of
        the outer products of the scores, one per unit or, with
        ``cluster``, one per cluster (Huber 1967; White 1982; Liang and
        Zeger 1986). It stays a valid covariance when the baseline
        distribution is not the right shape, and with ``cluster``, when
        the rows within a cluster are correlated (repeated measures on
        one item, items from one batch). It is the HC0 form, with no
        small-sample factor, as R's ``sandwich::sandwich`` and lifelines'
        ``robust=True`` give it.

        Counts ``n`` are frequency weights: without ``cluster`` a row with
        ``n = 3`` is three independent units, and with it the three share
        the row's label. A fixed parameter's row and column are 0, and an
        aliased coefficient's ``nan``, as in :meth:`covariance`.

        For a fit with weights ``w``, :meth:`covariance` already is the
        robust (sandwich) covariance, and this is the same matrix without
        ``cluster``; with it, the weighted scores ``n w s`` are summed
        within each cluster (R's ``survreg(..., weights = w, robust =
        TRUE)`` with ``cluster()``).

        The estimates are the maximum likelihood ones; only their
        uncertainty changes. Ask for it everywhere at once:
        :meth:`summary`, :meth:`cb`, :meth:`quantile_cb` and
        :meth:`param_cb` take ``robust=True`` (and ``cluster``), and
        :meth:`robust_p_values` gives the p-values, so that one
        coefficient never shows two uncertainties. Without
        ``robust=True`` they all keep the model-based covariance. The
        likelihood-ratio and bootstrap bounds use no covariance, and
        refuse ``robust=True``.

        Parameters
        ----------
        cluster : array_like, optional
            A cluster label for each row given to the fit, in that order
            (for ``fit_from_df``, one per row of the DataFrame, such as
            ``df["id"]``); rows dropped for a missing covariate are matched
            and left out. ``None`` (the default) makes every unit its own
            cluster.

        Returns
        -------
        numpy.ndarray
            The ``(k, k)`` covariance, ``k = len(params)``. Filled with
            ``nan``, with a warning, where there is one cluster only or,
            without ``cluster``, no more different units than free
            parameters. It is no better than the number of clusters: with a
            few it is a guess, and often too small.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullAFT
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullAFT.fit(x, Z)
        >>> model.robust_standard_errors().round(3)
        array([0.756, 0.133, 0.107])
        """
        from ._robust import robust_covariance

        return robust_covariance(self, cluster)  # type: ignore[arg-type]

    def robust_standard_errors(
        self, cluster: npt.ArrayLike | None = None
    ) -> npt.NDArray:
        """
        Robust standard errors of the fitted parameters: the square roots
        of the diagonal of :meth:`robust_covariance` (which describes
        ``cluster``), ordered to match :attr:`parameter_names`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullAFT
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullAFT.fit(x, Z)
        >>> batch = np.arange(100) // 10  # ten batches of ten
        >>> model.robust_standard_errors(cluster=batch).round(3)
        array([0.794, 0.105, 0.114])
        """
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self.robust_covariance(cluster)))

    def _wald_state(
        self, robust: bool, cluster: npt.ArrayLike | None, method: str
    ) -> tuple[npt.NDArray, npt.NDArray | None, npt.NDArray]:
        """``_inference_state()``, the parameterisation and covariance of
        the Wald bounds; with ``robust`` the robust (sandwich) covariance
        in place of the model-based one (clustered by ``cluster``). A
        ``cluster`` without ``robust``, or ``robust`` with a method that
        uses no covariance, is refused."""
        check_robust_request(robust, cluster, method)
        if not robust:
            return self._inference_state()
        from ._robust import robust_inference_state

        return robust_inference_state(self, cluster)  # type: ignore[arg-type]

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a single fitted parameter.

        Three methods; ``"wald"`` is the default:

        - ``"wald"`` -- bounds from the observed information, computed on
          a scale chosen from the parameter's support so the result stays
          inside it: log for a one-sided-bounded distribution or
          life-model parameter (e.g. a positive scale, or Arrhenius's
          ``b`` and Power's ``a``, #655), the natural scale for the
          unbounded covariate coefficients.
        - ``"lr"`` -- the profile-likelihood (likelihood-ratio) interval:
          the values whose profile deviance, every other parameter
          re-fitted, stays below the :math:`\\chi^2_1` critical value
          (aliases ``"likelihood"``, ``"likelihood-ratio"``,
          ``"profile"``), around the estimate to the first crossing on
          each side; a profile with several minima can have values
          outside this interval that the test does not reject. It
          respects the parameter's space (a life model's positive
          constant stays positive) and need not be
          symmetric about the estimate; where the deviance stays below
          the critical value to the edge of the space, the bound is that
          edge, and a side that cannot be found is ``nan``, with a
          warning. It needs the data the model was fitted to.
        - ``"bootstrap"`` -- the case bootstrap's percentile interval
          over ``n_boot`` refits of the model to resamples of its units,
          as :meth:`cb` describes: the parameter's percentiles over the
          refits (Davison & Hinkley 1997, section 5.2.2).
        - ``"bca"`` -- the BCa interval of the same refits (Efron 1987;
          Davison & Hinkley 1997, section 5.3): their percentiles
          corrected for bias (the share of refits below the estimate)
          and for skewness (the acceleration, from the jackknife on the
          same units).

          A refit whose likelihood has no finite maximum is kept. Where
          the linear predictor runs off (separation: its coefficients,
          and with them the baseline parameter it acts on, the one the
          covariate's origin moves), each coefficient enters at the
          infinity on the side of its sign, its estimate there, that
          baseline parameter has no value alone, and the others keep
          their refit values (Albert & Anderson 1984; as the Cox
          bootstraps, #1683). Where any other parameter runs off (a
          covariate-free shape, a life model's), no source defines the
          limit, and the refit has no value of any parameter: it is left
          out of each parameter's bound and counted in the refits'
          warning, and past half the refits a bound is refused: ``nan``,
          with a warning (#1752).
          A parameter held at fit time has its value as its interval.
          Both need the data.

        Parameters
        ----------
        name : str
            The parameter to bound; one of :attr:`parameter_names`.
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'} or None, optional
            As above. Default ``'wald'``; ``None`` means the default too,
            as for the univariate models (#655).
        n_boot : int, optional
            The number of bootstrap refits (``method='bootstrap'`` or
            ``'bca'`` only). Default 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap (``method='bootstrap'`` or
            ``'bca'`` only), as for :meth:`cb`.
        robust : bool, optional
            ``True`` gives the Wald bound on the robust (sandwich)
            covariance, :meth:`robust_covariance`, as ``summary(robust=True)``
            reports it; ``method`` must be ``"wald"``. Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit (as for :meth:`robust_covariance`).

        See Also
        --------
        bound_check : Check one such bound: the model is fitted again with the
            parameter held at it.
        coverage_check : Simulate how often such bounds hold the truth.
        """
        check_alpha_ci(alpha_ci)
        from surpyval._likelihood_ratio.check import bound_as_asked
        from surpyval.univariate.parametric._bound_check import advice

        from ._bootstrap import bound_method, param_cb_bootstrap
        from ._likelihood_ratio import param_cb_lr

        method = bound_method(self, "param_cb", method, bca=True)
        check_robust_request(robust, cluster, method)
        self._refuse_weighted_method(method)
        lr = method == "lr"
        self._check_inference(method)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        if name == self.life_parameter:
            raise ValueError(
                "{!r} is not a parameter of this accelerated life model: it "
                "is {} at each stress. Bound the life-model parameters "
                "({}) instead, or the predictions with cb().".format(
                    name,
                    self._life_relation(),
                    ", ".join(names[self.k_dist :]),
                )
            )
        check_option("bound", bound, BOUNDS)
        aliased = aliased_bound(
            self,
            name,
            bound,
            lambda: self._check_param_cb(
                method, n_boot, random_state, robust, cluster
            ),
        )
        if aliased is not None:
            return aliased
        if lr:
            # (a warning about it says to check it with bound_check, where
            # the model has it)
            instead = advice(self, name, alpha_ci, bound)
            warn_past_tested(alpha_ci, method, lambda: instead)
            with bound_as_asked(instead=instead):
                found = param_cb_lr(self, name, alpha_ci, bound)
            here = names.index(name)
            warn_if_left_out(
                self, found, lambda m: m.params[here], name, alpha_ci, bound
            )
            return found
        idx = names.index(name)
        if method in ("bootstrap", "bca"):
            return param_cb_bootstrap(
                self, idx, alpha_ci, bound, n_boot, random_state, method
            )
        p_hat = float(self.params[idx])
        if robust:
            var = float(self.robust_covariance(cluster)[idx, idx])
        else:
            var = float(self.covariance()[idx, idx])
        few = self._too_few_units
        if robust and few is None:
            few = self._too_few_for_robust
        if np.isnan(var) and (
            few is not None
            or name in self._names_untold()
            or name in self._names_untold(robust=True)
        ):
            # (the covariance has said why)
            return np.full(bound_signs(alpha_ci, bound)[1].shape, np.nan)

        # Distribution parameters carry the distribution's support bounds,
        # and an accelerated life model's parameters its life model's (a
        # positive constant, Arrhenius's b or Power's a, is bounded on the
        # log scale, #655); the covariate coefficients are unbounded.
        lower, upper = self._parameter_bounds()[idx]
        return wald_bound_on_support(
            p_hat, var, lower, upper, alpha_ci, bound, name=name
        )

    def _check_param_cb(
        self,
        method: str,
        n_boot: Any,
        random_state: Any,
        robust: bool,
        cluster: Any,
    ) -> None:
        """Refuse what ``method`` refuses of a coefficient's bound, with
        nothing computed: :meth:`param_cb` answers an aliased coefficient
        with ``nan`` after it."""
        if method in ("bootstrap", "bca"):
            from surpyval._bootstrap import check_n_boot, check_refits

            from ._bootstrap import resampling

            check_n_boot(n_boot)
            resampling(self)
            check_refits(n_boot, random_state)
        elif robust:
            from ._robust import _cluster_labels, refuse_robust

            refuse_robust(self)  # type: ignore[arg-type]
            if cluster is not None:
                _cluster_labels(self, cluster)  # type: ignore[arg-type]

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on a predicted function at covariate vector ``Z``.

        With ``method="wald"`` (the default) the bounds propagate the
        fitted parameter covariance through the requested function by the
        delta method. ``sf``/``ff``/``Hf`` are derived from one bound on
        the baseline family's probability-plot scale, as for the
        univariate models: ``log H`` for a Weibull, Exponential, Rayleigh
        or Gumbel baseline, the normal quantile of ``F`` for a Normal or
        LogNormal one, the logit of ``F`` for the rest (#504; every band
        was on the logit before v0.22). Each keeps ``sf`` in ``(0, 1)``,
        and is formed from the cumulative hazard so the ``Hf`` bound has
        no ceiling where ``sf`` underflows. ``hf``/``df`` use a log-scale
        bound (so they stay positive), or a logit-scale one on a discrete
        baseline, where they are probabilities. On an additive hazards
        model one warning counts the covariate rows at which the Wald bound
        can reach parameters whose failure rate ``h_0(x) + beta'Z`` is
        negative, where the model is not a distribution: it is approximate
        there.

        ``method="lr"`` gives the likelihood-ratio bound instead, as for
        the univariate models' ``cb(method="lr")``: at each ``x`` and row
        of ``Z`` the bound is the extreme of the function over the
        likelihood region of all the parameters, ``{theta : 2[nll(theta)
        - nll_hat] <= chi2_1}``, which is where the function's profile
        deviance reaches the critical value; the ``sf``, ``ff`` and
        ``Hf`` bounds are one bound, so they agree exactly. It does not
        rest on the function being near linear in the parameters, and is
        invariant to their parameterisation, but takes a search of the
        likelihood: about a second a bound, where the Wald bound takes
        milliseconds (the region's boundary is traced once per model and
        level, and kept). It needs the data the model was fitted to;
        where a bound cannot be found it is ``nan``, with a warning. Both
        are large-sample bounds, and neither is exact with few failures:
        on an accelerated life test of 72 units extrapolated 40 °C below
        its coolest cell (#583), the 90% bounds on the five-year
        reliability at the use condition covered 0.897 (Wald) and 0.893
        (likelihood ratio) with 46 failures on average (1000
        repetitions), and 0.877 and 0.866 with 11 (900).

        ``method="bootstrap"`` gives the case (unit) bootstrap bound
        (Efron 1981, "Censored data and the bootstrap", JASA 76; Efron &
        Tibshirani 1993, ch. 13; Davison & Hinkley 1997, sections 3.5 and
        7.2): the units are drawn with replacement, each with its own
        covariates, time or interval, censoring, truncation window and
        weight (a row of count ``n`` is ``n`` units), and the model is
        refitted to each of ``n_boot`` resamples. Nothing is simulated
        from the model, so left- and interval-censored and weighted data
        are resampled as they are. The bound is the percentile interval
        of the refits' values (Davison & Hinkley 1997, section 5.2.2);
        ``method="bca"`` is the BCa interval of the same refits (Efron
        1987; Efron & Tibshirani 1993, ch. 14; Davison & Hinkley 1997,
        section 5.3), their percentiles corrected for bias and for
        skewness, the acceleration from the jackknife on the same units
        (the model refitted with each unit left out). Neither is chosen
        by its coverage; both are offered, and their coverage is in the
        calibration studies (``surpyval/tests/calibration``). ``sf``,
        ``ff`` and ``Hf`` are one interval. Where the model's own
        likelihood has no finite maximum the bounds are about a
        meaningless estimate, and it warns so. A refit with no finite
        maximum (a resample with no failures at some covariate values
        can leave an effect without one) is kept at the estimate it
        reached, and one that raises is left out; one warning counts
        them. It needs the data, and is not available for a
        time-varying-covariate fit. It costs ``n_boot`` refits (and
        ``"bca"`` one more per unit, for the jackknife). With an integer
        ``random_state`` the refits are kept, and shared by every bound
        with the same ``n_boot`` and seed.

        Parameters
        ----------
        x : array like or scalar
            Times at which to evaluate the bound(s).
        Z : array like
            A single covariate vector, used at every ``x`` (one row per
            ``x`` is paired element-wise, as for :meth:`sf`, and a single
            ``x`` is used for every row, a bound per row), by every
            ``method``. Other row counts are refused.
        on : {'sf', 'ff', 'Hf', 'hf', 'df'}, optional
            The function to bound. Default ``'sf'``.
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default), ``'lr'``, ``'bootstrap'`` or
            ``'bca'``, as above (``'lr'`` also as ``'likelihood'``,
            ``'likelihood-ratio'`` or ``'profile'``).
        n_boot : int, optional
            The number of bootstrap refits (``method='bootstrap'`` or
            ``'bca'`` only). Default 1000; a bound at a 5% tail is steadier
            with 1000 or more.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap (``method='bootstrap'`` or
            ``'bca'`` only).
            ``None`` (the default) draws from numpy's global generator,
            so ``np.random.seed`` reproduces it; an int or a ``Generator``
            gives a stream of its own. With an int the refits are kept on
            the model, and every ``cb``, ``param_cb``, ``quantile_cb``
            and ``cb_tvc`` with the same ``n_boot`` and seed reuses them.
        robust : bool, optional
            ``True`` propagates the robust (sandwich) covariance,
            :meth:`robust_covariance`, instead of the model-based one, as
            ``summary(robust=True)`` does; ``method`` must be ``"wald"``.
            Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit (as for :meth:`robust_covariance`).

        Returns
        -------
        numpy array
            The confidence bound(s) on ``on`` at each ``x``.

        See Also
        --------
        coverage_check : Simulate how often such bounds hold the truth.
        """
        check_alpha_ci(alpha_ci)
        from surpyval._likelihood_ratio.check import bound_as_asked
        from surpyval.univariate.parametric._bound_check import function_advice

        from ._bootstrap import bound_method, cb_bootstrap
        from ._likelihood_ratio import cb_lr

        method = bound_method(self, "cb", method, bca=True)
        check_robust_request(robust, cluster, method)
        self._refuse_weighted_method(method)
        lr = method == "lr"
        self._check_inference(method)
        check_option("on", on, CB_ON)
        check_option("bound", bound, BOUNDS)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        # In the parameterisation of the centred fit when there is one
        # (#463): the bounds are the same function of the data, and there
        # the coefficients are not nearly collinear with the baseline.
        # Rows and times paired, as for sf (#488, #657).
        rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
        check_paired_rows(np.size(x), rows.shape[0], grid=False)
        # Outside an additive model's support the bound is nan, as the
        # estimate is (#828); not below the support, where nothing has
        # happened yet.
        outside = None
        if self._is_additive():
            outside = self._outside_support(
                x,
                self._centred(self._prepare_Z(Z)),
                np.asarray(x) >= self.distribution.support[0],
            )
        if method != "wald":
            if lr:
                instead = function_advice(self, on, x, alpha_ci, bound, rows)
                warn_past_tested(alpha_ci, method, lambda: instead)
                with bound_as_asked(instead=instead):
                    out = cb_lr(self, x, Z, on, alpha_ci, bound, outside)
                warn_if_left_out(
                    self,
                    out,
                    lambda m: getattr(m, on)(x, Z),
                    on,
                    alpha_ci,
                    bound,
                )
            else:
                out = cb_bootstrap(
                    self,
                    x,
                    Z,
                    on,
                    alpha_ci,
                    bound,
                    n_boot,
                    random_state,
                    method,
                )
            return _nan_outside(out, outside)
        params, center, cov = self._wald_state(robust, cluster, method)
        Zp = self._centred(self._prepare_Z(Z), center)
        read = self._at_centre_where_rounded(x, rows, center)
        until = np.broadcast_to(
            np.asarray(x, dtype=float).reshape(-1),
            (max(np.size(x), rows.shape[0]),),
        )

        if on in ("hf", "df"):
            fn = read(self.model.hf if on == "hf" else self.model.df)
            est = np.asarray(fn(x, Zp, *params), dtype=float)
            se = delta_method_se(
                lambda p: fn(x, Zp, *p), params, cov, scale_free=True
            )
            # (a discrete life's hazard and mass are probabilities)
            transformed = (
                logit_transformed_cb
                if is_discrete(self.distribution)
                else log_transformed_cb
            )
            out = _nan_outside(transformed(est, se, alpha_ci, bound), outside)
            self._warn_wald_past_support(
                "cb",
                rows,
                out,
                params,
                center,
                cov,
                alpha_ci,
                bound,
                outside,
                until=until,
            )
            return out

        # Below the support nothing has happened yet: H is 0 there, as
        # for sf (the bound is then the estimate, sf = 1). An additive
        # hazard's beta'Z x is not 0 at a negative x, and gave a band
        # around a survival of about 0.9 where sf is 1.
        lower = self.distribution.support[0]
        below = np.asarray(x) < lower
        x_in = np.where(below, lower + 1.0 if np.isfinite(lower) else 0.0, x)

        def H_of(p: npt.NDArray) -> npt.NDArray:
            H = np.asarray(read(self.model.Hf)(x_in, Zp, *p), dtype=float)
            return np.where(below, 0.0, H)

        def sf_of(p: npt.NDArray) -> npt.NDArray:
            S = np.asarray(read(self.model.sf)(x_in, Zp, *p), dtype=float)
            return np.where(below, 1.0, S)

        out = _nan_outside(
            self._sf_bounds(
                H_of,
                sf_of,
                params,
                cov,
                np.shape(x),
                on,
                alpha_ci,
                bound,
            ),
            outside,
        )
        self._warn_wald_past_support(
            "cb",
            rows,
            out,
            params,
            center,
            cov,
            alpha_ci,
            bound,
            outside,
            until=until,
        )
        return out

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the quantile ``qf(p, Z)``: the B-life at
        ``p`` of a unit with covariates ``Z`` (the B10 life is ``p =
        0.1``), the time by which a fraction ``p`` of such units have
        failed; the univariate models' ``quantile_cb`` with the
        covariates of :meth:`qf`.

        Parameters
        ----------
        p : array like or scalar
            The probabilities, in (0, 1), whose quantiles are bounded.
            Outside it the bound is ``nan``, with one warning, as for the
            univariate models (#710; it raised); a missing ``p`` gives
            ``nan``.
        Z : array like or DataFrame
            The covariates, paired with ``p`` as :meth:`qf` pairs them: one
            row per probability, a single row for every probability, or a
            single probability for every row.
        alpha_ci : float, optional
            Total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default) is the delta method on the log of the
            quantile above the support's start (the quantile itself for a
            baseline on the whole line), from its gradient in the
            parameters, :math:`\partial t_p / \partial\theta =
            -(\partial H / \partial\theta) / h` at :math:`t_p`, as for the
            univariate models. On a zero-inflated or cure model it does
            not follow the error of the share failed at 0, or that can
            ever fail: where ``p`` is inside that share's own interval at
            the row, on the side asked for, it warns. On an additive
            hazards model it warns as :meth:`cb` does, of the rows where
            it can reach a negative failure rate. ``'lr'`` is the
            likelihood-ratio bound: the extreme of ``qf(p, Z)`` over the
            parameters' likelihood region, as :meth:`cb` with
            ``method='lr'`` is for a function of time (aliases as there);
            it is slower, and needs the data.
            ``'bootstrap'`` is the percentile interval of the quantile
            over the case bootstrap refits of :meth:`cb`, and ``'bca'``
            the BCa interval of the same refits' quantiles, as there;
            both need the data. On a discrete baseline the bound is, by
            every method, the first count at which the end of :meth:`cb`'s
            band on ``ff`` reaches ``p``, as for the discrete
            distributions.
        n_boot : int, optional
            The number of bootstrap refits (``method='bootstrap'`` or
            ``'bca'`` only). Default 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed of the bootstrap (``method='bootstrap'`` or
            ``'bca'`` only), as for :meth:`cb`.
        robust : bool, optional
            ``True`` uses the robust (sandwich) covariance, as :meth:`cb`
            does with it; ``method`` must be ``"wald"``. Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit (as for :meth:`robust_covariance`).

        Returns
        -------
        numpy array
            The bound(s) on the quantile at each ``p``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.qf(0.1, [1]).round(3)
        np.float64(1.659)
        >>> model.quantile_cb(0.1, [1]).round(3)
        array([1.245, 2.212])
        """
        check_alpha_ci(alpha_ci)
        from surpyval.univariate.parametric._bound_check import function_advice

        from ._bootstrap import bound_method

        method = bound_method(self, "quantile_cb", method, bca=True)
        check_robust_request(robust, cluster, method)
        self._refuse_weighted_method(method)
        self._check_inference(method)
        check_option("bound", bound, BOUNDS)
        probs = np.atleast_1d(np.asarray(p, dtype=float)).reshape(-1)
        rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
        check_paired_rows(
            probs.size, rows.shape[0], grid=False, at="probability"
        )
        # As the univariate models' quantile_cb (#626): NaN, with one
        # warning, where p is outside (0, 1), whose quantiles are the ends
        # of the support and are not bounded; NaN for a missing p. The
        # other p are bounded as before (#710).
        outside = warn_outside_unit_interval(
            probs, "quantile_cb", closed=False
        )
        n = max(probs.size, rows.shape[0])
        probs = np.broadcast_to(probs, (n,)).copy()
        rows = np.ascontiguousarray(np.broadcast_to(rows, (n, rows.shape[1])))
        ok = np.broadcast_to(~outside, (n,)) & ~np.isnan(probs)
        warn_past_tested(
            alpha_ci,
            method,
            lambda: function_advice(
                self, "quantile", probs[ok], alpha_ci, bound, rows[ok]
            ),
        )
        if not ok.all():
            out = np.full((n, 2) if bound == "two-sided" else (n,), np.nan)
            if ok.any():
                out[ok] = self._quantile_cb_rows(
                    probs[ok],
                    rows[ok],
                    alpha_ci,
                    bound,
                    method,
                    n_boot,
                    random_state,
                    robust,
                    cluster,
                )
            return out
        return self._quantile_cb_rows(
            probs,
            rows,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            robust,
            cluster,
        )

    def _quantile_cb_rows(
        self,
        probs: npt.NDArray,
        rows: npt.NDArray,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        """The bounds of :meth:`quantile_cb` at the probabilities
        ``probs``, all in (0, 1), paired with the covariate ``rows`` (one
        row each)."""
        from surpyval._likelihood_ratio.check import bound_as_asked
        from surpyval.univariate.parametric._bound_check import function_advice

        from ._bootstrap import quantile_cb_bootstrap
        from ._likelihood_ratio import quantile_cb_lr

        lr = method == "lr"
        if is_discrete(self.distribution):
            return count_quantile_cb(
                self,
                probs,
                rows,
                bound,
                alpha_ci=alpha_ci,
                method=method,
                n_boot=n_boot,
                random_state=random_state,
                robust=robust,
                cluster=cluster,
            )
        t_hat = np.asarray(self.qf(probs, rows), dtype=float).reshape(-1)
        if lr:
            instead = function_advice(
                self, "quantile", probs, alpha_ci, bound, rows
            )
            with bound_as_asked(instead=instead):
                found = quantile_cb_lr(
                    self, probs, rows, t_hat, alpha_ci, bound
                )
            warn_if_left_out(
                self,
                found,
                lambda m: m.qf(probs, rows),
                "the quantile",
                alpha_ci,
                bound,
            )
            return found
        if method in ("bootstrap", "bca"):
            return quantile_cb_bootstrap(
                self,
                probs,
                rows,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                method,
            )

        params, center, cov = self._wald_state(robust, cluster, method)
        Zc = self._centred(rows, center)
        with np.errstate(all="ignore"):
            se_H = delta_method_se(
                lambda q: self.model.Hf(t_hat, Zc, *q),
                params,
                cov,
                scale_free=True,
            )
            h = np.asarray(self.model.hf(t_hat, Zc, *params), dtype=float)
            se_t = se_H / h
        lower = float(self.distribution.support[0])
        if np.isfinite(lower):
            out = lower + log_transformed_cb(
                t_hat - lower, se_t, alpha_ci, bound
            )
        else:
            alpha, signs = bound_signs(alpha_ci, bound)
            step = signs * ndtri(1.0 - alpha) * se_t[..., None]
            out = t_hat[..., None] + step
            out = out if bound == "two-sided" else out[..., 0]
        if self._share_kind == "limit":
            # (past the share estimated to fail: infinite, as the estimate
            # and a limited failure population's bounds are; it was nan)
            never = np.isposinf(t_hat)
            if never.any():
                out = np.where(
                    never[:, None] if out.ndim == 2 else never, np.inf, out
                )
        if self._share_kind is not None:
            self._warn_quantile_at_share(
                probs, out, Zc, params, cov, alpha_ci, bound, robust
            )
        self._warn_wald_past_support(
            "quantile_cb",
            rows,
            out,
            params,
            center,
            cov,
            alpha_ci,
            bound,
            until=np.max(np.reshape(out, (rows.shape[0], -1)), axis=1),
        )
        return out

    #: Whether the distribution at a row levels off below 1 (``"limit"``)
    #: or starts with a mass at 0 (``"zero"``), at an estimated share:
    #: ``None``, or with it ``_share_hazard``.
    _share_kind: str | None = None

    def _share_hazard(self, Z: Any, params: Any) -> Any:
        """The cumulative hazard ``-log(1 - share)`` at the estimated share
        of each (centred) row of ``Z``, for a model with a
        ``_share_kind``."""
        raise NotImplementedError

    def _warn_quantile_at_share(
        self,
        probs: npt.NDArray,
        out: npt.NDArray,
        Zc: Any,
        params: npt.NDArray,
        cov: npt.NDArray,
        alpha_ci: float,
        bound: str,
        robust: bool,
    ) -> None:
        """Warn where the Wald bound ``out`` on the quantile is asked for
        at a probability inside the row's own Wald interval of the share
        failed at 0, or that can ever fail (#2013): the interval :meth:`cb`
        gives ``ff`` at 0, or where it levels off."""

        def H_of(q: Any) -> Any:
            return self._share_hazard(Zc, q)

        # (the quantile's upper bound goes with the share's lower limit,
        # and its lower bound with the upper)
        side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        with np.errstate(all="ignore"):
            share = -np.expm1(-np.asarray(H_of(params), dtype=float))
            limits = self._sf_bounds(
                H_of,
                lambda q: np.exp(-H_of(q)),
                params,
                cov,
                probs.shape,
                "ff",
                alpha_ci,
                side,
            )
        low = high = None
        if bound == "two-sided":
            low, high = limits[..., 0], limits[..., 1]
        elif bound == "upper":
            low = limits
        else:
            high = limits

        def instead() -> str | None:
            from surpyval._bootstrap import offered_alternative

            from ._bootstrap import bound_method

            use = offered_alternative(
                lambda kind: bound_method(self, "quantile_cb", kind, bca=True),
                ("bootstrap",),
            )
            if use and robust:
                use += " (without robust= and cluster=)"
            return use and f"Use {use}, which includes the share's error."

        warn_quantile_at_share(
            probs,
            out,
            [Share(str(self._share_kind), share, low, high)],
            alpha_ci,
            bound,
            instead,
            " at the covariate row",
        )

    @property
    def _cb_link(self) -> str:
        """The scale of the Wald bands on ``sf``/``ff``/``Hf``: the baseline
        family's probability-plot scale, as for the univariate models
        (#477, #504)."""
        return cb_link(self.distribution)

    def _sf_bounds(
        self,
        H_of: Any,
        sf_of: Any,
        params: npt.NDArray,
        cov: npt.NDArray,
        shape: tuple,
        on: str,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The bounds of :meth:`cb` and :meth:`cb_tvc` on ``sf``, ``ff`` or
        ``Hf``: a Wald bound on the baseline family's scale (``log H``,
        the normal quantile of ``F`` or the logit of ``F``, see
        :attr:`_cb_link`), formed from the cumulative hazard ``H_of(p)``
        and propagated by the delta method, carried to the scale of
        ``on``. ``sf_of(p)`` gives the survival where ``H`` is negative (an
        additive hazard's ``sf`` above 1)."""
        link = self._cb_link
        name = {"R": "sf", "F": "ff"}.get(on, on)

        # Formed from the cumulative hazard, so the Hf bound has no
        # ceiling where sf underflows (#418).
        def u_of(p: npt.NDArray) -> npt.NDArray:
            return sf_link_from_H(H_of(p), link)

        H_hat = np.asarray(H_of(params), dtype=float)
        H_hat = np.broadcast_to(H_hat, np.broadcast_shapes(H_hat.shape, shape))
        u_hat = np.broadcast_to(u_of(params), H_hat.shape)
        with np.errstate(invalid="ignore"):
            # inf - inf where sf is 1 or 0: the bounds are the estimate
            # there (link_band)
            se_u = delta_method_se(u_of, params, cov, scale_free=True)
        cb = link_band(u_hat, se_u, alpha_ci, bound, link, name)
        # A negative H (an additive hazards sf above 1, documented) has no
        # point on these scales: it keeps the clipped-sf logit bound.
        negative = H_hat < 0
        if not negative.any():
            return cb
        sf_hat = np.asarray(sf_of(params), dtype=float)
        se = delta_method_se(sf_of, params, cov, scale_free=True)

        def end(sign: float, tail: float) -> npt.NDArray:
            # One end on the scale of ``on``; sign +1 is sf's upper.
            sf_c = logit_sf_bound(sf_hat, se, sign, tail)
            if name == "sf":
                return sf_c
            # 0.0 - log: sf_c rounds to 1 here, and -log(1) is -0.0 (#760).
            with np.errstate(divide="ignore"):
                return 1.0 - sf_c if name == "ff" else 0.0 - np.log(sf_c)

        # ff and Hf decrease in sf: their lower end is sf's upper.
        flip = -1.0 if name == "sf" else 1.0
        if bound == "two-sided":
            fallback = np.stack(
                [end(flip, alpha_ci / 2.0), end(-flip, alpha_ci / 2.0)],
                axis=-1,
            )
            negative = negative[..., None]
        else:
            sign = flip if bound == "lower" else -flip
            fallback = end(sign, alpha_ci)
        return np.where(negative, fallback, cb)


def check_robust_request(
    robust: bool, cluster: npt.ArrayLike | None, method: str
) -> None:
    """Refuse a request that would mix the robust and the model-based
    uncertainty: ``cluster`` without ``robust=True``, and ``robust=True``
    with a bound that uses no covariance (likelihood ratio, bootstrap)."""
    if cluster is not None and not robust:
        raise ValueError(
            "`cluster` is used only with robust=True: pass robust=True, "
            "cluster=... for bounds on the standard errors clustered by it."
        )
    if robust and method != "wald":
        raise ValueError(
            "robust=True gives Wald bounds on the robust (sandwich) "
            "covariance; method={!r} uses no covariance, so it has no "
            "robust form. Use method='wald' with robust=True, or "
            "method={!r} without it.".format(method, method)
        )


def _same_point(a: tuple, b: tuple) -> bool:
    """Whether ``a`` and ``b``, as ``_covariance_point`` gives them, are
    the same point: equal parameters and centres, the same data object and
    the same fixed parameters."""
    params_a, centre_a, data_a, fixed_a = a
    params_b, centre_b, data_b, fixed_b = b
    if data_a is not data_b or fixed_a != fixed_b:
        return False
    if not np.array_equal(params_a, params_b):
        return False
    if centre_a is None or centre_b is None:
        return centre_a is None and centre_b is None
    return bool(np.array_equal(centre_a, centre_b))


#: Why a bound computed from the data is refused by a model without them.
_NEEDS_DATA = (
    "it is computed from the data, which a model restored from a dict does "
    "not keep"
)


def _data_bounds(offered: tuple[str, ...]) -> str:
    """ "The likelihood-ratio and bootstrap bounds are computed from the
    data", naming only the kinds the bound has (``offered``)."""
    names = {"lr": "likelihood-ratio", "bootstrap": "bootstrap"}
    kinds = [names[k] for k in ("lr", "bootstrap") if k in offered]
    if not kinds:
        return "Its other bounds are computed from the data"
    if len(kinds) == 1:
        return f"Its {kinds[0]} bound is computed from the data"
    return f"Its {kinds[0]} and {kinds[1]} bounds are computed from the data"


def offered_without_data(
    owner: Any, name: str, offered: tuple[str, ...]
) -> tuple[tuple[str, ...], dict]:
    """The bound methods a regression model can run, and the reasons for
    :func:`~surpyval.utils.validation.check_bound_method` of those it
    cannot: those of :func:`_offered_by_data`, less a likelihood-ratio
    bound the model refuses as a documented gap (its ``_lr_gap``, a
    ``(why, use)`` pair, or ``None`` where it has the bound)."""
    if getattr(owner, "_by_moments", False):
        from ._moment_fit import offered_bounds

        return offered_bounds(owner, name, offered)
    offered, reasons = _offered_by_data(owner, name, offered)
    lr_gap = getattr(owner, "_lr_gap", None)
    gap = lr_gap(name) if callable(lr_gap) and "lr" in offered else None
    if gap is None:
        return offered, reasons
    reasons = {**reasons, "lr": gap}
    gone = {"lr"}
    if getattr(owner, "is_tvc", False):
        # (a fit to time-varying covariates has no bootstrap either, and
        # with the likelihood-ratio bound refused only the Wald bound runs)
        why = (
            "a resample would need each subject's covariate path, which a "
            "fit to time-varying covariates does not keep"
        )
        for kind in ("bootstrap", "bca"):
            if kind in offered:
                reasons[kind] = (why, gap[1])
                gone.add(kind)
    return tuple(kind for kind in offered if kind not in gone), reasons


def lr_gaps(parts: Any) -> tuple[str, str] | None:
    """The documented likelihood-ratio gap of a model built on others (a
    competing-risks regression's causes, a multi-state model's
    transitions), as ``(why, use)`` for
    :func:`~surpyval.utils.validation.check_bound_method`, or ``None``
    where none of ``parts`` (``(label, model)`` pairs) has one: each
    part's own ``_lr_gap``, so a composite refuses ``method='lr'`` with
    its parts' reason. The composite calls it only where it holds its
    data, so a restored one gives its refusal for want of the data, which
    names what runs."""
    from surpyval.utils.validation import bound_owner

    found = []
    for label, part in parts:
        lr_gap = getattr(part, "_lr_gap", None)
        gap = lr_gap() if callable(lr_gap) else None
        if gap is not None:
            found.append((label, bound_owner(part), gap))
    if not found:
        return None
    grouped: dict = {}
    for label, owner, gap in found:
        grouped.setdefault((owner, gap), []).append(label)
    clauses = []
    for (owner, gap), labels in grouped.items():
        why = gap[0]
        if len(labels) == 1:
            clauses.append(f"the model of {labels[0]} is a {owner}")
        else:
            named = ", ".join(labels[:-1]) + f" and {labels[-1]}"
            clauses.append(f"the models of {named} are each a {owner}")
            if why.startswith("its "):
                why = "each one's " + why[len("its ") :]
        clauses[-1] += f", and {why}"
    return "; ".join(clauses), found[0][2][1]


def _offered_by_data(
    owner: Any, name: str, offered: tuple[str, ...]
) -> tuple[tuple[str, ...], dict]:
    """The bound methods a regression model can run, and the reasons for
    :func:`~surpyval.utils.validation.check_bound_method` of those it
    cannot: ``offered`` itself for a model that holds its data. A model
    without them (restored from a dict, or built from parameters) runs
    the Wald bound alone, from a stored covariance; one with no
    covariance either is refused here (by ``_check_inference``, or by its
    ``covariance``), and one whose Wald bound is refused too
    (``_wald_problem``) is refused here, saying why and what to do
    (#1693). A model without its data is one restored, or one with no
    ``data``; for the semi-parametric models that keep theirs as
    ``_fit_data`` (interval Cox, proportional odds, frailty), one whose
    ``_fit_data`` is None. Only the kinds in ``offered`` (those the bound
    has for a fitted model) are refused for want of the data; the others
    keep their own reason."""
    from surpyval.utils.validation import bound_owner

    check = getattr(owner, "_check_inference", None)
    if check is not None:
        restored = getattr(owner, "_restored", False)
        if not restored and getattr(owner, "data", None) is not None:
            return offered, {}
        check()
    else:
        if getattr(owner, "_fit_data", True) is not None:
            return offered, {}
        try:
            owner.covariance()
        except ValueError as error:
            raise ValueError(
                f"{bound_owner(owner)}.{name} has no bound here. "
                f"{str(error).rstrip('.')}. {_data_bounds(offered)}, which "
                "a model restored from a dict, or built with with_params, "
                "does not keep: refit the model to its data."
            ) from None
    wald_problem = getattr(owner, "_wald_problem", None)
    why_not_wald = wald_problem() if callable(wald_problem) else None
    if why_not_wald is not None:
        raise ValueError(
            f"{bound_owner(owner)}.{name} has no bound here: its Wald bound "
            f"is refused ({why_not_wald}). {_data_bounds(offered)}, which a "
            "model restored from a dict does not keep: refit the model to "
            "its data."
        )
    use = "method='wald' (the default), from the stored covariance"
    reasons: dict = {
        kind: (_NEEDS_DATA, use)
        for kind in ("lr", "bootstrap")
        if kind in offered
    }
    if "bca" in offered:
        reasons["bca"] = (
            "method='bca' resamples the data, which a model restored from a "
            "dict does not keep",
            use,
        )
    return ("wald",), reasons
