r"""
Time-varying-covariate *fitting* for the accelerated failure time family.

Unlike proportional / additive hazards -- whose cumulative hazard is additive
over disjoint intervals, so a time-varying-covariate subject factorises into
independent left-truncated rows that the ordinary MLE fits unchanged (see
``..tvc_fit.TVCFitMixin``) -- accelerated failure time rescales the *time
axis*. A covariate ``z`` on a segment contributes ``phi(z) = exp(beta'z)``
worth of *accelerated age* per unit real time, so the baseline is evaluated at
the subject's **accumulated** accelerated age

.. math::
    \psi(T) = \int_0^T e^{\beta' Z(u)}\,du = \sum_k e^{\beta' z_k}(b_k - a_k),

and the subject's likelihood is ``[phi(z_last) h0(psi)]^{event}
exp(-H0(psi))``. Because ``psi`` is a within-subject running sum of
``exp(beta'z_k)`` and the episode entry ages in that sum depend on ``beta``,
the episodes cannot be reshaped into independent rows with fixed truncation
points the way the additive families can. A bespoke negative log-likelihood is
therefore needed: on every optimiser step it re-accumulates each subject's
accelerated age before evaluating the baseline.

To keep the shared, well-tested machinery untouched this module does **not**
modify ``AFTFitter.fit`` or the shared ``regression_neg_ll``. It builds a fresh
``AFTTVCFitter``, a subclass of ``AFTFitter``, for the result (so every
ordinary prediction function -- ``sf``, ``Hf``, ``sf_tvc`` -- is inherited
unchanged) whose only override is ``neg_ll``, the accumulated-age
likelihood at the covariates of the data it is given. The fitted
``ParametricRegressionModel`` therefore carries the
*correct* likelihood, so the generic confidence-bound path is right without
any change to that code.
The likelihood is differentiable by autograd, so the fit ends as the ordinary
one does (``finish_search`` and ``keep_information``): a coefficient with no
finite maximum is warned of, and the covariance is the exact observed
information (#555), not a finite-difference Hessian of
``model.model.neg_ll(model.data, ...)``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection
from typing import Any

import numpy
import numpy.typing as npt
from autograd.extend import defvjp, primitive

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.univariate.parametric.fitters import bounds_convert
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
    penalty_from_df,
)
from surpyval.utils.covariates import (
    coefficient_floor,
    in_age_units,
)
from surpyval.utils.no_maximum import reached
from surpyval.utils.no_maximum_proof import rows_of
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.ways_out import refuses_other_letters

from ..kinds import ACCELERATED_FAILURE_TIME
from ..parametric_regression_model import ParametricRegressionModel
from ..tvc_fit import fit_tvc_df, mark_tvc_fit, start_stop_rows


def _validate_full_coverage(
    x: npt.NDArray, tl: npt.NDArray, ident: npt.NDArray, real_line: bool
) -> None:
    """
    Require each subject's episodes to tile ``(0, T]`` completely: first
    entry at or before 0 (``-inf`` for a subject followed since then) and
    no gaps between consecutive episodes; on a baseline defined below 0
    (``real_line``), an exit after 0 too.

    The accumulated accelerated age ``psi(T) = sum_k phi_k (b_k - a_k)``
    implements the integral from 0, so uncovered time would silently
    contribute *zero* accelerated ageing — shifting every subject's window
    by +5 used to return bit-identical parameters (#258). Conditioning a
    delayed-entry AFT fit correctly needs ``psi`` over the unobserved
    pre-entry window, i.e. covariate values the data does not contain, so
    rather than guess them the fit refuses. Cox TVC (``CoxPH.fit_tvc``)
    handles delayed entry and gaps exactly, because its risk-set partial
    likelihood never needs the unobserved history.
    """
    uniq, starts, counts = np.unique(
        ident, return_index=True, return_counts=True
    )
    for u, f, cnt in zip(uniq, starts, counts):
        s_tl = tl[f : f + cnt]
        s_x = x[f : f + cnt]
        if s_tl[0] > 1e-12:
            raise ValueError(
                "subject {} enters observation at {} > 0: the accelerated "
                "failure time TVC likelihood integrates the covariate path "
                "from time 0, and the pre-entry covariates are unobserved. "
                "Start each subject's first interval at 0, or use Cox TVC "
                "(CoxPH.fit_tvc), which handles delayed entry "
                "exactly.".format(u, s_tl[0])
            )
        if real_line and s_x[-1] <= 0:
            raise ValueError(
                "subject {} leaves observation at {} <= 0: the accelerated "
                "failure time model measures accelerated age from 0, so "
                "its age at an exit before 0 needs the covariate between "
                "the exit and 0, which is unobserved.".format(u, s_x[-1])
            )
        if cnt > 1 and np.any(np.abs(s_tl[1:] - s_x[:-1]) > 1e-9):
            raise ValueError(
                "subject {} has a gap between observation intervals: the "
                "accelerated failure time TVC likelihood needs the covariate "
                "path over the subject's whole life, and the in-gap "
                "covariates are unobserved. Make each subject's intervals "
                "contiguous, or use Cox TVC (CoxPH.fit_tvc), which handles "
                "gaps exactly.".format(u)
            )


def _grouped_episodes(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    ident: npt.NDArray,
    real_line: bool = False,
) -> dict:
    """
    From the (subject-contiguous, entry-sorted) episode arrays returned by
    ``handle_tvc``, derive the per-subject grouping the accumulated-age
    likelihood needs.

    Returns a dict of arrays: ``widths`` (b - a per episode), the group
    ``starts`` (first row index of each subject, ascending, for
    ``np.add.reduceat``), the terminal-episode index ``term`` per subject, the
    ``event`` flag per subject (its terminal row is an event), the subject
    ``weight`` (its terminal row's ``n``), and the subject exit times.
    """
    uniq, starts, counts = np.unique(
        ident, return_index=True, return_counts=True
    )
    term = starts + counts - 1
    # Accelerated age is measured from 0 (#952): each episode's part of it
    # after 0 to the exit, and, for an entry before 0, before 0 back to the
    # entry (negative).
    at_0 = np.clip(0.0, tl, x)
    # A subject entered at a finite time on a baseline defined below 0 is
    # conditioned on surviving to it; one followed since -inf, or entered
    # at or before 0 on a baseline that starts there, is not.
    entered = real_line & np.isfinite(tl[starts])
    return {
        "widths": (x - at_0).astype(float),
        "entry_widths": np.where(np.isfinite(tl), tl - at_0, 0.0),
        "entered": entered,
        "starts": starts.astype(int),
        "term": term.astype(int),
        "event": (c[term] == 0),
        "weight": n[term].astype(float),
        "exit": x[term].astype(float),
        "term_c": c[term].astype(int),
        "n_subjects": int(uniq.shape[0]),
    }


@primitive
def _subject_sums(values: npt.NDArray, starts: npt.NDArray) -> npt.NDArray:
    """The sum of ``values`` over each subject's contiguous rows, the
    subjects' first rows at ``starts`` (ascending)."""
    return numpy.add.reduceat(values, starts)


def _subject_sums_vjp(
    ans: npt.NDArray, values: npt.NDArray, starts: npt.NDArray
) -> Callable:
    # Each row's sum is its subject's: the gradient of a row is that of
    # its subject's sum. (Indexing, so autograd differentiates it again
    # for the Hessian.)
    sizes = numpy.diff(numpy.append(starts, numpy.shape(values)[0]))
    subject = numpy.repeat(numpy.arange(len(starts)), sizes)
    return lambda g: g[subject]


defvjp(_subject_sums, _subject_sums_vjp)


def _aft_tvc_neg_ll(self: Any, data: Any, *params: float) -> float:
    """
    Negative log-likelihood of the accelerated-failure-time model along each
    subject's time-varying covariate path.

    The ``neg_ll`` of the result's ``AFTTVCFitter``, in place of the
    ordinary independent-rows ``neg_ll`` for this fit only. The covariates
    are those of ``data`` (the model's stored episodes, or a copy of them
    centred), and with ``None`` those the fit was searched on. All else,
    the grouped episode arrays captured at fit time, lives on
    ``self._tvc``. A fit searched on centred covariates and moved to
    ``Z = 0`` has parameters that go with the covariates as given, and the
    likelihood-ratio bounds on them read this at those (#2017).

    Written in ``autograd.numpy``, with the per-subject sums an autograd
    primitive, so that the fit has its exact gradient and Hessian: the
    no-maximum check and the covariance read them (#555).
    """
    tvc = self._tvc
    k_dist = self.k_dist
    dist_params = params[:k_dist]
    beta = np.array(params[k_dist:])

    # Acceleration factor per episode, accumulated to each subject's total
    # accelerated age via a segment sum over its (contiguous) episode rows.
    Z = tvc["Zep"] if data is None else data.Z
    phi_ep = np.exp(np.dot(Z, beta))
    psi = _subject_sums(phi_ep * tvc["widths"], tvc["starts"])
    psi = np.maximum(psi, numpy.finfo(float).tiny)

    H0 = self.Hf_dist(psi, *dist_params)
    ll = -(tvc["weight"] * H0).sum()
    entered = tvc["entered"]
    if entered.any():
        # Conditioned on surviving to the entry: + H0 at its accelerated
        # age (0 for an entry at 0, #952).
        psi_in = _subject_sums(phi_ep * tvc["entry_widths"], tvc["starts"])
        H_in = self.Hf_dist(psi_in[entered], *dist_params)
        ll = ll + (tvc["weight"][entered] * H_in).sum()

    event = tvc["event"]
    if event.any():
        h0 = self.hf_dist(psi, *dist_params)
        phi_term = phi_ep[tvc["term"]]
        log_haz = np.log(
            np.maximum(phi_term[event] * h0[event], numpy.finfo(float).tiny)
        )
        ll = ll + (tvc["weight"][event] * log_haz).sum()

    return -ll


from .._fit_skeleton import (  # noqa: E402
    Centring,
    LogLinearPhi,
    MirroredDistributionAttrs,
    alias_coefficients,
    assemble_regression_model,
    check_baseline_support,
    check_fixed_and_init,
    free_coefficients,
    judge_search,
    keep_information,
    one_sided_positions,
    optimise_nm_tnc,
    origin_entry,
    say_verdict,
)
from .._no_maximum import (  # noqa: E402
    COVARIATES,
    PENALISED,
    UNPENALISED,
    Words,
    baseline_start,
    refusal_wanted,
    refuse_separated,
)


class AFTTVCFitMixin(MirroredDistributionAttrs):
    """
    Adds time-varying-covariate fitting (``fit_tvc`` and friends) to the
    accelerated failure time fitter. Mixed into ``AFTFitter``; kept separate
    from the additive-hazard ``TVCFitMixin`` because AFT needs its own
    accumulated-age likelihood rather than a reshape-and-refit.
    """

    @refuses_other_letters()
    @penalty_argument("_fit_tvc_penalised", groups=True)
    def fit_tvc(
        self,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        c: npt.ArrayLike,
        Z: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
    ) -> ParametricRegressionModel:
        """
        Fit the accelerated failure time model to start-stop (counting-process)
        time-varying-covariate data.

        Parameters
        ----------
        i : array_like
            Subject identifier per interval row.
        xl, xr : array_like
            The open-closed observation interval ``(xl, xr]`` of each row.
        c : array_like
            Status at ``xr`` in surpyval's convention: ``0`` terminal event,
            ``1`` right-censored interval end (covariate change / exit).
        Z : array_like
            Covariate row, constant on each interval.
        n : array_like, optional
            Count weight per subject (read from the terminal row). Default 1.
        fixed : dict, optional
            Parameters to hold fixed, by name.
        center : bool, optional
            Report the baseline at the covariate means of the interval
            rows (stored as ``model.center``) instead of at ``Z = 0``, as
            for :meth:`fit`.

        Returns
        -------
        ParametricRegressionModel
            The fitted model, carrying the accumulated-age likelihood so its
            confidence bounds are correct.
        """
        from ..proportional_hazards.tvc import handle_tvc
        from .aft_fitter import AFTTVCFitter

        x, c_a, n_a, tl, Z_a, ident = handle_tvc(i, xl, xr, c, Z, n)
        model = self._fit_tvc_arrays(
            x, c_a, n_a, tl, Z_a, ident, AFTTVCFitter, fixed, center
        )
        # The rows as given, in the order of model.data.
        mark_tvc_fit(model, start_stop_rows(ident, tl, x, c_a, Z_a, n_a))
        return model

    fit_tvc_penalised = penalised_entry(
        "_fit_tvc_penalised",
        "call fit_tvc(..., penalizer=...); its default was penalizer=0.1",
    )

    def _fit_tvc_penalised(
        self,
        i: npt.ArrayLike,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        c: npt.ArrayLike,
        Z: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tol: float = 1e-10,
        w: npt.ArrayLike | float | None = None,
        penalty_groups: Any = None,
    ) -> ParametricRegressionModel:
        """
        Fit the accelerated failure time model to start-stop
        time-varying-covariate data (as :meth:`fit_tvc`, on the
        accumulated-age likelihood) with a ridge, lasso or elastic-net
        penalty on the coefficients (as ``fit_penalised``).

        The objective is ``fit_penalised``'s, with ``N`` the number of
        subjects (each weighted by the ``n`` of its last row), the
        likelihood having one term per subject, and the covariates
        standardised over the subjects: each subject's covariate is its
        average over its follow-up, each row weighted by its length ``xr -
        xl``. A subject's accelerated age is the sum over its rows of
        ``exp(beta'z) (xr - xl)``, so splitting a row into several with
        the same covariates leaves the likelihood, ``N`` and the scale,
        and so the fit, unchanged. The model has no covariance, standard
        errors, bounds or tests (see ``fit_penalised``).

        Parameters
        ----------
        i, xl, xr, c, Z, n : array_like
            As for :meth:`fit_tvc` (each subject's rows tile its follow-up
            from 0).
        penalizer, l1_ratio, standardise, tol, penalty_groups
            As for ``fit_penalised``.
        w : None
            Weights are refused: :meth:`fit_tvc` takes none either.

        Returns
        -------
        ParametricRegressionModel
            The fitted model, with ``is_tvc`` and ``penalty`` set.

        Examples
        --------
        Each unit runs at its own stress ``z``, which steps up by 0.5 half
        way through its life; two other covariates do nothing:

        >>> import numpy as np
        >>> from surpyval import WeibullAFT
        >>> rng = np.random.default_rng(1)
        >>> z = rng.normal(size=200)
        >>> T = rng.weibull(2.0, 200) * 5 * np.exp(-0.5 * z)
        >>> other = rng.normal(size=(200, 2))
        >>> i = np.repeat(np.arange(200), 2)
        >>> xl = np.column_stack([0 * T, T / 2]).ravel()
        >>> xr = np.column_stack([T / 2, T]).ravel()
        >>> c = np.tile([1, 0], 200)
        >>> Z = np.column_stack(
        ...     [np.column_stack([z, z + 0.5]).ravel(), other[i]]
        ... )
        >>> model = WeibullAFT.fit_tvc(
        ...     i, xl, xr, c, Z, penalizer=0.05, l1_ratio=1
        ... )
        >>> model.params.round(3)
        array([ 5.502,  1.943,  0.585, -0.066,  0.   ])
        """
        from .._penalised import refuse_weights
        from ..proportional_hazards.tvc import handle_tvc

        refuse_weights(w)
        x, c_a, n_a, tl, Z_a, ident = handle_tvc(i, xl, xr, c, Z, n)
        model = self._fit_tvc_penalised_arrays(
            x,
            c_a,
            n_a,
            tl,
            Z_a,
            ident,
            penalizer,
            l1_ratio,
            standardise,
            tol,
            penalty_groups,
        )
        mark_tvc_fit(model, start_stop_rows(ident, tl, x, c_a, Z_a, n_a))
        return model

    fit_tvc_timeline_penalised = penalised_entry(
        "_fit_tvc_timeline_penalised",
        "call fit_tvc_timeline(..., penalizer=...); its default was "
        "penalizer=0.1",
    )

    def _fit_tvc_timeline_penalised(
        self,
        i: npt.ArrayLike,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tol: float = 1e-10,
        w: npt.ArrayLike | float | None = None,
        penalty_groups: Any = None,
    ) -> ParametricRegressionModel:
        """
        :meth:`fit_tvc_timeline` with a ridge, lasso or elastic-net
        penalty: the timeline is expanded to start-stop rows and fitted by
        :meth:`fit_tvc_penalised`, so it gives the same fit as the
        equivalent start-stop data.

        Parameters
        ----------
        i, x, Z, c, n : array_like
            As for :meth:`fit_tvc_timeline`.
        penalizer, l1_ratio, standardise, tol, penalty_groups, w
            As for :meth:`fit_tvc_penalised`.

        Returns
        -------
        ParametricRegressionModel
            The fitted model, with ``is_tvc`` and ``penalty`` set.
        """
        from ..proportional_hazards.tvc import handle_tvc_timeline

        i2, xl, xr, c2, Z2, n2 = handle_tvc_timeline(i, x, Z, c, n)
        return self._fit_tvc_penalised(
            i2,
            xl,
            xr,
            c2,
            Z2,
            n=n2,
            penalizer=penalizer,
            l1_ratio=l1_ratio,
            standardise=standardise,
            tol=tol,
            w=w,
            penalty_groups=penalty_groups,
        )

    @penalty_argument("_fit_tvc_timeline_penalised", groups=True)
    def fit_tvc_timeline(
        self,
        i: npt.ArrayLike,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
    ) -> ParametricRegressionModel:
        """
        Fit from a per-subject covariate *timeline* (one row per covariate
        change, terminal status on the last row) instead of explicit
        ``(xl, xr]`` intervals. See ``CoxPH.fit_tvc_timeline`` for the format.
        ``fixed`` and ``center`` are as for :meth:`fit_tvc`.
        """
        from ..proportional_hazards.tvc import handle_tvc_timeline

        i2, xl, xr, c2, Z2, n2 = handle_tvc_timeline(i, x, Z, c, n)
        return self.fit_tvc(
            i2, xl, xr, c2, Z2, n=n2, fixed=fixed, center=center
        )

    @penalty_from_df
    def fit_tvc_from_df(
        self,
        df: Any,
        i_col: str,
        xl_col: str,
        xr_col: str,
        c_col: str,
        Z_cols: str | list[str] | None = None,
        n_col: str | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        formula: str | None = None,
    ) -> ParametricRegressionModel:
        """
        ``fit_tvc`` from a start-stop ``DataFrame``. The covariates are
        ``Z_cols``, a single column name or a list, or instead ``formula``,
        a ``formulaic`` formula as in ``fit_from_df``, which codes
        categorical columns; give exactly one. ``feature_names`` (and the
        ``formula`` and its encoding) are recorded on the model, so it
        predicts from a DataFrame with the same design. ``fixed`` and
        ``center`` are as for :meth:`fit_tvc`.
        ``penalizer``, ``l1_ratio``, ``standardise`` and
        ``penalty_groups`` give a penalty, as for :meth:`fit_from_df`.
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return fit_tvc_df(
            self.fit_tvc,
            df,
            {"i": i_col, "xl": xl_col, "xr": xr_col, "c": c_col},
            Z_cols,
            formula,
            n_col,
            fixed=fixed,
            center=center,
        )

    @penalty_from_df
    def fit_tvc_timeline_from_df(
        self,
        df: Any,
        i_col: str,
        x_col: str,
        Z_cols: str | list[str] | None,
        c_col: str,
        n_col: str | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        formula: str | None = None,
    ) -> ParametricRegressionModel:
        """
        :meth:`fit_tvc_timeline` from a covariate-timeline ``DataFrame``,
        as for the proportional hazards models and Cox.

        ``i_col``, ``x_col``, ``c_col`` and ``n_col`` name the columns
        passed to :meth:`fit_tvc_timeline` as ``i``, ``x``, ``c`` and
        ``n``. The covariates are ``Z_cols``, a column name or a list of
        them, or instead (pass ``Z_cols=None``) ``formula``, as for
        :meth:`fit_tvc_from_df`; the model records ``feature_names`` (and
        the ``formula`` and its encoding). ``fixed`` and ``center`` are as
        for :meth:`fit_tvc`. The timeline is the same data as its
        start-stop rows, so the fit is that of :meth:`fit_tvc_from_df`.
        ``penalizer``, ``l1_ratio``, ``standardise`` and
        ``penalty_groups`` give a penalty, as for :meth:`fit_from_df`.

        Examples
        --------
        Each unit runs at its own stress ``z``, which steps up by 0.5 half
        way through its life; the last row of a unit gives its exit time
        and status:

        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import WeibullAFT
        >>> rng = np.random.default_rng(1)
        >>> z = rng.normal(size=100)
        >>> T = rng.weibull(2.0, 100) * 5 * np.exp(-0.5 * z)
        >>> df = pd.DataFrame({
        ...     "id": np.repeat(np.arange(100), 3),
        ...     "time": np.column_stack([0 * T, T / 2, T]).ravel(),
        ...     "z": np.column_stack([z, z + 0.5, z + 0.5]).ravel(),
        ...     "c": 0,
        ... })
        >>> model = WeibullAFT.fit_tvc_timeline_from_df(
        ...     df, "id", "time", "z", "c"
        ... )
        >>> model.feature_names
        ['z']
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return fit_tvc_df(
            self.fit_tvc_timeline,
            df,
            {"i": i_col, "x": x_col, "c": c_col},
            Z_cols,
            formula,
            n_col,
            fixed=fixed,
            center=center,
        )

    def _fit_tvc_penalised_arrays(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
        ident: npt.NDArray,
        penalizer: Any,
        l1_ratio: Any,
        standardise: Any,
        tol: float,
        penalty_groups: Any = None,
    ) -> ParametricRegressionModel:
        """The penalised fit of :meth:`fit_tvc_penalised` on the rows
        ``handle_tvc`` checked."""
        from autograd import grad as ag_grad
        from autograd import hessian as ag_hessian
        from scipy.optimize import OptimizeResult

        from surpyval.utils.no_maximum import warn_unverified

        from .._penalised import PenalisedObjective, penalised_fit
        from ..proportional_hazards.cox_separation import unpenalised
        from ..tvc_fit import subject_units
        from .aft_fitter import AFTTVCFitter

        Z = numpy.atleast_2d(numpy.asarray(Z, dtype=float))
        if Z.shape[0] == 1 and x.shape[0] != 1:
            Z = Z.reshape(-1, 1)
        p = Z.shape[1]
        k = self.k_dist
        real_line = float(self.support[0]) < 0
        _validate_full_coverage(x, tl, ident, real_line)
        check_baseline_support(
            self, SurpyvalData(x, c, n, None, group_and_sort=False)
        )
        grp = _grouped_episodes(x, c, n, tl, ident, real_line)
        phi_param_map = LogLinearPhi.make_param_map(Z, self.param_map)
        bounds = (*self.bounds, *(((None, None),) * p))
        param_map = {
            **self.param_map,
            **{key: v + k for key, v in phi_param_map.items()},
        }
        transform, inv_trans, const, _, _ = bounds_convert(
            grp["exit"], bounds, None, param_map
        )
        init_data = SurpyvalData(
            grp["exit"], grp["term_c"], None, None, group_and_sort=False
        )
        if refusal_wanted():
            free = set(unpenalised(penalizer, p))
            held = {key for key, j in phi_param_map.items() if j not in free}
            self._refuse_no_maximum(grp, Z, held, phi_param_map, UNPENALISED)
        with numpy.errstate(all="ignore"):
            ps = baseline_start(
                self.dist, init_data, refusal_wanted(), words=PENALISED
            ).params
        start = numpy.asarray(
            transform(numpy.array([*ps, *numpy.zeros(p)])), dtype=float
        )

        def build(scale: npt.NDArray, N: float) -> PenalisedObjective:
            # The accumulated-age likelihood of the covariates divided by
            # their scale, over N (the subjects).
            scaled = AFTTVCFitter(self.dist)
            scaled._tvc = {**grp, "Zep": Z / scale}

            def objective(theta: Any) -> Any:
                return scaled.neg_ll(None, *inv_trans(const(theta))) / N

            gradient, curvature = ag_grad(objective), ag_hessian(objective)
            return PenalisedObjective(
                lambda th: float(objective(np.asarray(th))),
                lambda th: numpy.asarray(
                    gradient(np.asarray(th)), dtype=float
                ),
                lambda th: numpy.asarray(
                    curvature(np.asarray(th)), dtype=float
                ),
                start,
            )

        Z_units, n_units = subject_units(x, tl, Z, n, ident)
        with numpy.errstate(all="ignore"):
            fit = penalised_fit(
                build,
                Z_units,
                n_units,
                numpy.arange(k, k + p),
                penalizer,
                l1_ratio,
                standardise,
                tol,
                penalty_groups,
            )
        res, scale = fit.result, fit.penalty.scale
        params = numpy.array(inv_trans(const(res.x)), dtype=float)
        params[k:] = params[k:] / scale
        like = AFTTVCFitter(self.dist)
        like._tvc = {**grp, "Zep": Z}
        with numpy.errstate(all="ignore"):
            neg_ll = float(like.neg_ll(None, *params))
        if not numpy.isfinite(neg_ll):
            raise ValueError(
                "The penalised fit did not reach a finite likelihood; check "
                "the data, or use a larger `penalizer`."
            )
        edata = SurpyvalData(
            x,
            c,
            n,
            numpy.column_stack([tl, numpy.full(tl.shape[0], numpy.inf)]),
            group_and_sort=False,
        )
        edata.add_covariates(Z)
        model = assemble_regression_model(
            like,
            ACCELERATED_FAILURE_TIME,
            LogLinearPhi(LogLinearPhi.NAME_EXP, phi_param_map),
            edata,
            OptimizeResult(x=res.x, fun=res.fun, success=res.verified),
            params,
            bounds,
            phi_param_map,
            {},
            neg_ll=neg_ll,
        )
        model.is_tvc = True
        model.penalty = fit.penalty
        model.maximum = reached(res.verified)
        if not res.verified:
            warn_unverified("The penalised fit")
        model.n_subjects = int(grp["n_subjects"])
        model._ic_n = ic_sample_size(
            numpy.where(grp["event"], 0, 1), grp["weight"]
        )
        return model

    def _refuse_no_maximum(
        self,
        grp: dict,
        Z: npt.NDArray,
        fixed: Collection[str],
        pmap: dict,
        words: Words = COVARIATES,
    ) -> None:
        """Refuse subjects whose covariates ``Z`` separate those that failed
        from those still running (``regression/_no_maximum.py``).

        A subject's accelerated age is a sum over its episodes, each the
        larger the higher its linear predictor. So a direction that leaves
        every episode of the subjects that failed still, and moves none of
        the others' up, never lowers the likelihood: it is that of the
        episodes, each as a unit of its own. (Of a subject that failed and
        whose other episodes alone move, nothing is known.)"""
        if numpy.any(grp["entry_widths"] != 0):
            # Entered before 0, at an age that moves with the covariates
            return
        sizes = numpy.diff(numpy.append(grp["starts"], len(Z)))
        failed = numpy.repeat(grp["event"], sizes)
        weight = numpy.repeat(grp["weight"], sizes) * (grp["widths"] > 0)
        names = sorted(pmap, key=pmap.__getitem__)
        free = [j for j, name in enumerate(names) if name not in fixed]
        entry = origin_entry(ACCELERATED_FAILURE_TIME, self.dist)
        dist_names = list(self.param_map)
        constant = entry is not None and not any(
            dist_names[k] in fixed for k in entry[0]
        )
        refuse_separated(
            rows_of(
                numpy.ones(len(Z)),
                numpy.where(failed, 1.0, numpy.inf),
                Z[:, free],
                weight,
            ),
            constant,
            [names[j] for j in free],
            words,
        )

    def _fit_tvc_arrays(
        self,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        tl: npt.NDArray,
        Z: npt.NDArray,
        ident: npt.NDArray,
        AFTTVCFitter: Any,
        fixed: dict[str, float] | None,
        center: bool = False,
    ) -> ParametricRegressionModel:
        if fixed is None:
            fixed = {}
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        if Z.shape[0] == 1 and x.shape[0] != 1:
            Z = Z.reshape(-1, 1)
        p = Z.shape[1]
        real_line = float(self.support[0]) < 0
        _validate_full_coverage(x, tl, ident, real_line)
        # The exit times inside the baseline's support, as for fit (#565)
        check_baseline_support(
            self, SurpyvalData(x, c, n, None, group_and_sort=False)
        )
        grp = _grouped_episodes(x, c, n, tl, ident, real_line)
        # One coefficient per column, named by its column or ``coef_j``
        # (#614).
        phi_param_map = LogLinearPhi.make_param_map(Z, self.param_map)
        # A column the data cannot determine is held at 0 and reported as
        # nan, with one warning, as by the ordinary fit (#476).
        fixed = alias_coefficients(
            self,
            ACCELERATED_FAILURE_TIME,
            Z,
            n,
            fixed,
            phi_param_map,
            center=center,
        )

        # Centred on the interval rows' means, as the ordinary AFT fit
        # (#463): exp(beta'z) on a covariate far from 0 overflows.
        centring = Centring.plan(
            self, ACCELERATED_FAILURE_TIME, Z, n, fixed, center
        )
        mean = np.zeros(p) if centring is None else centring.center

        # Result fitter: a fresh AFTTVCFitter, an AFTFitter (so all
        # ordinary prediction functions are inherited unchanged) whose
        # likelihood is the accumulated-age one of these episodes.
        like = AFTTVCFitter(self.dist)
        like._tvc = {**grp, "Zep": Z - mean}

        bounds = (*self.bounds, *(((None, None),) * p))
        param_map = {
            **self.param_map,
            **{k: v + self.k_dist for k, v in phi_param_map.items()},
        }
        check_fixed_and_init(fixed, None, param_map)

        # Initial values: a plain distribution fit to the subject exit times,
        # regression coefficients at zero.
        init_data = SurpyvalData(
            grp["exit"], grp["term_c"], None, None, group_and_sort=False
        )
        refuse = refusal_wanted()
        if refuse:
            self._refuse_no_maximum(grp, Z - mean, fixed, phi_param_map)
        ps = baseline_start(self.dist, init_data, refuse, fixed).params
        init = np.array([*ps, *np.zeros(p)])

        transform, inv_trans, const, fixed_idx, not_fixed = bounds_convert(
            grp["exit"], bounds, fixed, param_map
        )
        init = transform(init)[not_fixed]
        coefs = free_coefficients(like, fixed, phi_param_map)
        # Each coefficient in its own covariate's units (#577)
        floor = coefficient_floor(len(init), coefs, Z)
        # (and a Gompertz's shape in the ages', #2373)
        floor = in_age_units(floor, self.dist, not_fixed, grp["exit"])

        with np.errstate(all="ignore"):

            def fun(pars: npt.NDArray) -> float:
                return like.neg_ll(None, *inv_trans(const(pars)))

            # The same search as the ordinary AFT fit (the gradient ladder,
            # then Nelder-Mead and TNC), which says what it found below.
            res = optimise_nm_tnc(fun, init, quiet=True, floor=floor)
            # What it reached, polished where it was not a verified
            # maximum; said once the model is built. The likelihood is one
            # term per subject.
            verdict = judge_search(
                fun,
                res,
                coefs,
                init,
                float(np.sum(grp["weight"])),
                floor=floor,
                one_sided=one_sided_positions(bounds, not_fixed),
            )
            res = verdict.res

        # Episode-level data container so generic consumers (repr, plotting)
        # have the usual attributes; the likelihood reads its covariates
        # (_aft_tvc_neg_ll), as given here.
        edata = SurpyvalData(
            x,
            c,
            n,
            np.column_stack([tl, np.full(tl.shape[0], np.inf)]),
            group_and_sort=False,
        )
        edata.add_covariates(Z)
        raw_neg_ll: Callable | None = None
        if centring is not None:
            # The baseline moved to Z = 0 when that is representable, as
            # for the ordinary fit; the likelihood of the data as given is
            # the check.
            centring.raw, centring.units = edata, init_data
            raw = AFTTVCFitter(self.dist)
            raw._tvc = {**grp, "Zep": Z}
            raw_neg_ll = functools.partial(_aft_tvc_neg_ll, raw, None)

        # The fitter carrying the accumulated-age likelihood is the
        # model's, so its bounds use that likelihood.
        model = assemble_regression_model(
            like,
            ACCELERATED_FAILURE_TIME,
            LogLinearPhi(LogLinearPhi.NAME_EXP, phi_param_map),
            edata,
            res,
            inv_trans(const(res.x)),
            bounds,
            phi_param_map,
            fixed,
            centring=centring,
            raw_neg_ll=raw_neg_ll,
            # (what the search found, for a refusal of the move to Z = 0)
            runaway=verdict.runaway,
            baseline=verdict.baseline,
            verified=verdict.maximum != "unverified",
        )
        model.is_tvc = True
        # One warning for what the search found, as for the ordinary fit
        # (#392, #555): a coefficient that runs off (a covariate level
        # with no events), or else a search that stopped short; and the
        # exact observed information for the covariance, which was a
        # numerical Hessian.
        say_verdict(verdict, data=init_data)
        model.maximum = verdict.maximum
        keep_information(
            model,
            verdict.no_maximum,
            verdict.derivatives,
            inv_trans,
            const,
            res.x,
            centring,
        )

        # Report information criteria on the *subjects*, not the episode
        # rows: the accumulated-age likelihood is one term per subject. The
        # sample size of bic and aic_c is the shared rule (ic_sample_size):
        # the subjects whose failure was observed, or all subjects when
        # none was. With none, bic used to fall back to the episode data.
        model.n_subjects = int(grp["n_subjects"])
        model._ic_n = ic_sample_size(
            np.where(grp["event"], 0, 1), grp["weight"]
        )
        return model
