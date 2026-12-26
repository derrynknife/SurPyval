"""Regression on the mean number of events where a terminal event can end
a unit's history.

:data:`GhoshLin` is Ghosh and Lin's (2002) proportional means model,

.. math::
    \\mu(t \\mid Z) = \\mu_0(t)\\, e^{\\beta' Z},

:math:`\\mu(t \\mid Z)` the mean number of recurrent events by :math:`t` of
a unit with covariates ``Z``, none after its terminal event. It is to
``TerminalMCF``, the estimate of that mean without covariates, what
``AndersenGill`` is to ``NonParametricCounting``. The estimating equation,
its solution and the units' influence are in
``univariate/competing_risks/regression/repeated_events.py``, beside the
Fine-Gray model whose weights it shares; this module reads the data and
holds the model.

Reference
---------
Ghosh, D. and Lin, D. Y. (2002), "Marginal regression models for recurrent
and terminal events", Statistica Sinica 12, 663-688.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import norm

from surpyval.recurrent.nonparametric.terminal_mcf import read_histories
from surpyval.recurrent.regression._cox_runoff import refusing_runoffs
from surpyval.serialisation import (
    ARRAY,
    FLOAT,
    INT,
    LIST,
    Constant,
    Field,
    Maximum,
    SerialisableMixin,
    declared_from_dict,
    declared_to_dict,
)
from surpyval.univariate.competing_risks.regression.repeated_events import (
    Histories,
    RepeatedFit,
    fit_repeated,
    log_mean_influence,
    start_stop_rows,
)
from surpyval.univariate.regression._aliasing import (
    aliased_bound,
    covariate_columns,
    dataframe_covariates,
)
from surpyval.univariate.regression._summary import (
    coefficient_names,
    coefficient_repr,
    coefficient_table,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import numeric_columns
from surpyval.utils.dataframe import (
    as_pandas,
    check_columns,
    column_arguments,
    frame_column,
    require_frame,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import wald_bound_on_support
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.recurrent_data import (
    accepts_terminal_surpyval_data,
    notes_text,
    terminal_event_rows,
)
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.units import label_axes, takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    refuse_unused_bootstrap_options,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import (
    names_its_missing_bounds,
    refuses_other_letters,
)

#: Why there is no likelihood-ratio bound.
_NO_LIKELIHOOD = (
    "the fit solves an estimating equation for the mean, which says "
    "nothing of how a unit's events depend on each other or on its "
    "terminal event, so there is no likelihood to profile "
    "(method='bootstrap' resamples the units)"
)


def _unit_covariates(Z: Any, i: Any, ids: list) -> npt.NDArray:
    """One row of covariates per unit, in the order of ``ids``, from one
    per data row."""
    rows = np.asarray(i)
    nrow = rows.shape[0]
    try:
        given = np.asarray(Z, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "'Z' must be numbers, one row of covariates per row of x; "
            "encode a category as 0 / 1 columns."
        ) from None
    if given.ndim == 1:
        given = given[:, None]
    if given.ndim != 2 or given.shape[0] != nrow or given.shape[1] == 0:
        raise ValueError(
            f"'Z' must have one row of covariates per row of x ({nrow}); "
            f"got an array of shape {np.shape(Z)}. For the mean without "
            "covariates use TerminalMCF."
        )
    bad = ~np.isfinite(given).all(axis=1)
    if bad.any():
        raise ValueError(
            f"'Z' has {int(bad.sum())} row(s) with a missing or infinite "
            "covariate. A covariate describes the whole unit, so its rows "
            "cannot be dropped one by one: fill the value in, or remove "
            "the unit."
        )
    inverse = np.unique(rows, return_inverse=True)[1].reshape(-1)
    out = np.zeros((len(ids), given.shape[1]))
    out[inverse] = given
    changes = (out[inverse] != given).any(axis=1)
    if changes.any():
        units = np.unique(inverse[changes])
        raise ValueError(
            f"'Z' changes within {units.size} unit(s) (the first is "
            f"{ids[units[0]]!r}): it must be the same on every row of a "
            "unit. A unit that has had its terminal event stays in the "
            "risk set, and a covariate that changes would have no value "
            "then. Use the unit's value at entry, or AndersenGill.fit_tvc "
            "for the rate of events while units live."
        )
    return out


def _refuse_entry(h: Any) -> None:
    """Refuse an entry that changes a risk set."""
    late = int(np.sum(h.lo > 0))
    if late:
        raise ValueError(
            f"'tl' brings {late} unit(s) under observation after the first "
            "time in the data, and GhoshLin does not take delayed entry: "
            "the units that had the terminal event are weighted by the "
            "censoring distribution alone, which does not stand for the "
            "units like them that had not entered yet. Use TerminalMCF, "
            "which takes tl, for each group (mcf_diff compares two), or "
            "JointFrailty, which takes tl and covariates."
        )


def _alone(
    h: Histories,
    grid: npt.NDArray,
    code: npt.NDArray,
    t: npt.NDArray,
    out: npt.NDArray,
) -> npt.NDArray:
    """The bounds ``out`` at the times ``t``, NaN, with a warning, from the
    first event at which one unit alone was still under observation: its
    events tell nothing of how the units' counts differ, the mean rises
    and the bounds would keep their width (on the log scale they did, as
    the mean rose five times), the bootstrap's too (that unit's steps are
    the same in every refit that has it). The units that had the terminal
    event stay in the weighted risk sets, but with no events to compare.
    The histories number the times on ``grid`` (``2k`` an event at its
    time ``k``, ``2k + 1`` an end); ``code`` is each query's."""
    ends = np.sort(np.asarray(h.end, dtype=float))
    times = np.sort(np.asarray(h.event_time, dtype=float))
    watched = ends.size - np.searchsorted(ends, times, side="left")
    lone = times[watched == 1]
    if not lone.size:
        return out
    past = np.atleast_1d(code) >= lone[0]
    start = float(grid[int(lone[0] // 2)])
    if not past.any():
        return out
    out = np.array(out, dtype=float)
    out[past] = np.nan
    warnings.warn(
        f"The bounds of the mean are nan from {start:g} on "
        f"({int(past.sum())} of the {past.size} time(s)): from that event "
        "one unit alone is still under observation, so nothing is known of "
        "how the units' counts differ, which the bounds are told from. Stop "
        f"before {start:g}, the last stretch with two units or more.",
        stacklevel=caller_stacklevel(),
    )
    return out


def _fit(h: Histories, center: bool, robust: bool = True) -> RepeatedFit:
    if not h.event_time.size:
        raise ValueError(
            "The data have no recurrent events (no row has c = 0), so "
            "there is nothing to fit."
        )

    def rows() -> tuple:
        x, Z, event, dead, _, _, entry = start_stop_rows(
            h, np.arange(h.Z.shape[1])
        )
        # A unit that had its terminal event stays at risk
        after = float(np.max(x)) + 1.0
        return entry, np.where(dead, after, x), np.where(event, 0, 1), Z

    return refusing_runoffs(
        "GhoshLin", lambda: fit_repeated(h, center, robust), rows
    )


class _Resampled:
    """A refit of the bootstrap: the coefficients and the curve."""

    def __init__(self, fit: RepeatedFit, last: float) -> None:
        self.beta, self.last, self.fit = fit.beta, last, fit

    def _param_vector(self) -> npt.NDArray:
        return self.beta


@names_its_missing_bounds
class GhoshLinModel(SerialisableMixin):
    """
    A fitted proportional means model with a terminal event: the result of
    :data:`GhoshLin`.

    ``params`` (``beta``) are the logs of the ratios of the mean number of
    events, one per covariate, named by ``parameter_names``; ``nan`` where
    aliased. :meth:`covariance`, :meth:`standard_errors`, :meth:`summary`
    and :meth:`param_cb` use the robust covariance, the sum over the units
    of the squares of their influence. ``x`` and ``mcf0`` are the
    baseline: the event times and the mean number of events by each at
    ``Z = center``. :meth:`mcf` is the mean at any covariates.

    Examples
    --------
    >>> from surpyval.recurrent import GhoshLin
    >>> x = [2, 5, 6, 3, 8, 1, 7, 9, 4, 5, 3, 6, 9]
    >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6]
    >>> c = [0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1]
    >>> Z = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    >>> terminal = {1: 1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 0}
    >>> model = GhoshLin.fit(x, Z, i=i, c=c, terminal=terminal)
    >>> model.params.round(3)
    array([-0.916])
    >>> model.mcf([4, 8], [1]).round(3)
    array([0.476, 0.667])
    """

    _optimises = "partial likelihood"

    #: What the fit made of the data's terminal flags (from a
    #: SurpyvalData); empty from arrays.
    notes: tuple = ()

    beta: npt.NDArray
    #: The covariates the baseline is kept at: 0, or the units' means with
    #: ``center=True``.
    center: npt.NDArray
    feature_names: list[str] | None = None
    x: npt.NDArray
    mcf0: npt.NDArray
    #: Whether ``beta`` is the solution (``surpyval.utils.no_maximum``):
    #: ``"verified"`` where it is proven to be the only one, the weights of
    #: the units that had the terminal event held as estimated; then
    #: ``maximum_gap`` is the most that the weighted log partial likelihood,
    #: whose gradient the estimating equation is, can be below its maximum.
    maximum: str = "unknown"
    maximum_gap: float | None = None
    n_units: int
    n_events: int
    n_terminal: int
    #: Where observation begins and the last observed time.
    origin: float
    last: float
    _covariance: npt.NDArray
    # What the bounds on the curve and the refits need (not saved): the
    # histories on the numbered times, the times and the fit on them
    _histories: Histories | None = None
    _grid: npt.NDArray | None = None
    _solution: RepeatedFit | None = None

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state.pop("_refit_bounds", None)
        return state

    # -- the parameters -----------------------------------------------------

    @property
    def params(self) -> npt.NDArray:
        """The coefficients: the log of the ratio of the means for each
        covariate (``nan`` for an aliased one)."""
        return self.beta

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``: the covariates' column names, else
        ``coef_0``, ``coef_1``, ..."""
        return coefficient_names(self, self.beta.size)

    @property
    def aliased(self) -> npt.NDArray:
        """The positions of the coefficients the data cannot determine."""
        return np.flatnonzero(np.isnan(self.beta))

    def _param_vector(self) -> npt.NDArray:
        return self.beta

    def _parameter_bounds(self) -> list:
        """The support of each parameter: the whole line."""
        return [(None, None)] * self.beta.size

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The robust (sandwich) covariance of the coefficients: the sum over
        the units of the outer products of their influence. A unit is one
        term whatever its number of events, so its events may depend on
        each other and on its terminal event in any way, and the term that
        a unit adds through the estimated censoring distribution in the
        weights is included. ``nan`` where a coefficient is aliased or has
        no finite estimate.

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> model.covariance().round(4)
        array([[0.2222]])
        """
        return self._covariance.copy()

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        The square roots of the diagonal of :meth:`covariance`.

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> model.standard_errors().round(4)
        array([0.4714])
        """
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self._covariance))

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The coefficient table, with the columns of ``CoxPH``'s: the
        coefficient, the ratio of the means ``exp(coef)``, the robust
        standard error, the Wald interval, ``z`` and ``p``.

        Parameters
        ----------
        alpha_ci : float, optional
            The total tail probability of the intervals. Default 0.05.

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> model.summary()[["coef", "exp(coef)", "p"]].round(3)
                    coef  exp(coef)      p
        covariate
        coef_0    -0.811      0.444  0.085
        """
        check_alpha_ci(alpha_ci)
        return coefficient_table(
            self.parameter_names, self.beta, self.standard_errors(), alpha_ci
        )

    # -- bounds -------------------------------------------------------------

    def _data(self, what: str) -> tuple[Histories, npt.NDArray, RepeatedFit]:
        """The histories, the times and the fit, or a refusal."""
        if (
            self._histories is None
            or self._grid is None
            or self._solution is None
        ):
            raise ValueError(
                f"{what} needs the data the model was fitted to (each "
                "unit's history), which a model restored with from_dict / "
                "from_json does not keep. Refit it with GhoshLin.fit."
            )
        if self.maximum == "no finite maximum":
            raise ValueError(
                f"{what} needs a finite estimate of every coefficient, and "
                "this fit has none (as it warned): act on the fit's "
                "warning and refit."
            )
        return self._histories, self._grid, self._solution

    def _bootstrap(self) -> Any:
        """The bootstrap over the units, its refits kept."""
        from surpyval.univariate.regression.frailty._frailty_bounds import (
            refit_bounds,
        )

        h, _, _ = self._data("The bootstrap")
        order = np.argsort(h.event_unit, kind="stable")
        times = h.event_time[order]
        counts = np.bincount(h.event_unit, minlength=h.end.size)
        starts = np.cumsum(counts) - counts

        def refit(drawn: npt.NDArray, _: npt.NDArray) -> _Resampled:
            own = counts[drawn]
            new = np.repeat(np.arange(drawn.size), own)
            within = np.arange(new.size) - np.repeat(np.cumsum(own) - own, own)
            at = np.repeat(starts[drawn], own) + within
            sample = Histories(
                h.end[drawn], h.terminal[drawn], h.Z[drawn], new, times[at]
            )
            fit = _fit(sample, bool(np.any(self.center)), robust=False)
            return _Resampled(fit, float(sample.end.max()))

        def zero(drawn: npt.NDArray) -> npt.NDArray:
            return np.all(h.Z[drawn] == 0, axis=0)

        units = np.arange(h.end.size)
        return refit_bounds(
            self, np.ones(units.size, dtype=int), units, refit, zero
        )

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on a coefficient.

        - ``"wald"`` (the default): from the robust :meth:`covariance`.
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of refits to units drawn with replacement, each with its whole
          history; every refit estimates the censoring distribution again.

        There is no likelihood-ratio bound: the fit has no likelihood.

        Parameters
        ----------
        name : str
            One of :attr:`parameter_names`.
        alpha_ci : float, optional
            Total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]``.
        method : {'wald', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The bootstrap's refits (1000 if left out) and seed.

        Returns
        -------
        numpy.ndarray
            The bound(s).

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> model.param_cb("coef_0").round(3)
        array([-1.735,  0.113])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of {names}"
            )
        method = check_bound_method(
            self,
            "param_cb",
            method,
            ("wald", "bootstrap", "bca"),
            lr=_NO_LIKELIHOOD,
        )
        warn_past_tested(alpha_ci, method)
        if method == "wald":
            refuse_unused_bootstrap_options(n_boot, random_state, method)
        n_boot = 1000 if n_boot is None else n_boot

        def check() -> None:
            if method != "wald":
                self._bootstrap().check(n_boot, random_state)

        aliased = aliased_bound(self, name, bound, check)
        if aliased is not None:
            return aliased
        k = names.index(name)
        if method == "wald":
            return np.atleast_1d(
                wald_bound_on_support(
                    float(self.beta[k]),
                    float(self._covariance[k, k]),
                    None,
                    None,
                    alpha_ci,
                    bound,
                    name,
                    "Act on the fit's warning and refit.",
                )
            )
        from surpyval.univariate.regression.frailty._frailty_bounds import (
            boot_param_cb,
        )

        return boot_param_cb(
            self,
            self._bootstrap(),
            name,
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            "method='wald'",
        )

    # -- the mean number of events ------------------------------------------

    def _query(self, x: Any, Z: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The times and their covariate rows, paired."""
        p = self.beta.size
        if type(Z).__name__ == "DataFrame":
            if self.feature_names is not None:
                check_columns(Z, Z=list(self.feature_names))
                Z = Z[self.feature_names]
            Z = Z.to_numpy(dtype=float)
        t = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        rows = covariate_rows(Z, p)
        if rows.ndim != 2 or rows.shape[1] != p:
            raise ValueError(
                f"'Z' must have {p} column(s), one per covariate; got an "
                f"array of shape {np.shape(Z)}."
            )
        check_paired_rows(t.size, rows.shape[0], grid=False)
        size = rows.shape[0] if t.size == 1 else t.size
        return np.broadcast_to(t, (size,)), np.broadcast_to(rows, (size, p))

    def _mean(self, t: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        at = np.searchsorted(self.x, t, side="right")
        lin = (rows - self.center) @ np.nan_to_num(self.beta, nan=0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            out = np.r_[0.0, self.mcf0][at] * np.exp(lin)
            known = (t >= self.origin) & (t <= self.last)
        return np.where(known, out, np.nan)

    @keeps_query_shape
    def mcf(self, x: npt.ArrayLike, Z: npt.ArrayLike) -> Any:
        """
        The mean number of recurrent events by ``x`` of a unit with
        covariates ``Z``, none after its terminal event:
        :math:`\\hat\\mu_0(x)\\, e^{\\hat\\beta' Z}`.

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like
            One covariate row (used for every time) or one per time.

        Returns
        -------
        numpy.ndarray
            The mean at each ``x``, a step function: 0 before the first
            event, NaN before the origin and after the last observed time,
            as ``TerminalMCF``'s.

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> model.mcf([1, 4, 9, 10], [0]).round(3)
        array([0. , 1.2, 1.5, nan])
        """
        return self._mean(*self._query(x, Z))

    @keeps_query_shape
    @wald_needs_a_maximum
    def mcf_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`mcf`.

        ``method="wald"`` (the default) is the normal approximation on the
        log of the mean, its variance the sum of the squares of the units'
        influence on it: on the baseline, through the coefficients and
        through the estimated censoring distribution. ``"bootstrap"`` and
        ``"bca"`` are the percentile and BCa intervals of the curves
        refitted to units drawn with replacement (:meth:`param_cb`); a
        refit's curve is left out past its own last observed time. Both
        need the fitted data, which a model restored from a dictionary
        does not keep. There is no likelihood-ratio bound: the fit has no
        likelihood. From the first event at which one unit alone is still
        under observation every bound is NaN, with a warning saying from
        which age: that unit's events tell nothing of how the units'
        counts differ, which the bounds are told from.

        Parameters
        ----------
        x, Z
            As for :meth:`mcf`.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : {'wald', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The bootstrap's refits (1000 if left out) and seed.

        Returns
        -------
        numpy.ndarray
            The bound(s): 0 and NaN where the mean is.

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> model.mcf_cb(9, [0]).round(3)
        array([0.945, 2.381])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(
            self,
            "mcf_cb",
            method,
            ("wald", "bootstrap", "bca"),
            lr=_NO_LIKELIHOOD,
        )
        t, rows = self._query(x, Z)
        h, grid, fit = self._data(f"mcf_cb(method={method!r})")
        value = self._mean(t, rows)
        # The time on the scale the histories are numbered on: the last
        # one at or before it.
        code = 2.0 * (np.searchsorted(grid, t, side="right") - 1)
        if method == "wald":
            refuse_unused_bootstrap_options(n_boot, random_state, method)
            half = norm.isf(
                alpha_ci / 2 if bound == "two-sided" else alpha_ci
            ) * self._log_mean_se(h, fit, code, rows)
            with np.errstate(over="ignore", invalid="ignore"):
                ends = [
                    np.where(value == 0, 0.0, value * np.exp(sign * half))
                    for sign in (-1, 1)
                ]
            if bound == "two-sided":
                return _alone(h, grid, code, t, np.stack(ends, axis=-1))
            return _alone(h, grid, code, t, ends[bound == "upper"])
        # Only where the mean is known: elsewhere the bound is NaN
        seen = np.flatnonzero(~np.isnan(value))
        out = np.full((t.size, 2) if bound == "two-sided" else t.size, np.nan)
        kept = self._bootstrap()
        kept.check(n_boot, random_state)
        if not seen.size:
            return out
        at_t, at_Z = code[seen], rows[seen]

        def curve(refit: Any) -> npt.NDArray:
            of = refit.fit if isinstance(refit, _Resampled) else fit
            absent = np.isnan(of.beta) & ~np.isnan(self.beta)
            at = np.searchsorted(of.times, at_t, side="right")
            eta = (at_Z - of.center) @ np.nan_to_num(of.beta, nan=0.0)
            with np.errstate(over="ignore"):
                mean = np.r_[0.0, of.baseline][at] * np.exp(eta)
            known = ~np.any((at_Z != 0) & absent, axis=1)
            # (an end of observation at the time k is numbered 2k + 1)
            return np.where(known & (at_t <= refit.last), mean, np.nan)

        fits = kept.refits(1000 if n_boot is None else n_boot, random_state)
        fits.warn(advice="treat the bounds as rough, or use method='wald'")
        out[seen] = kept.interval(
            method,
            curve,
            value[seen],
            alpha_ci,
            bound,
            n_boot,
            random_state,
            fits,
            names=[f"time {v:g}" for v in t[seen]],
            alternative="method='wald'",
        )
        return _alone(h, grid, code, t, out)

    def _log_mean_se(
        self,
        h: Histories,
        fit: RepeatedFit,
        code: npt.NDArray,
        rows: npt.NDArray,
    ) -> npt.NDArray:
        """The standard error of the log of the mean at each query."""
        out = np.zeros(code.size)
        which = np.unique(rows, axis=0, return_inverse=True)[1].reshape(-1)
        for g in np.unique(which):
            mine = np.flatnonzero(which == g)
            at, back = np.unique(code[mine], return_inverse=True)
            influence = log_mean_influence(h, fit, at, rows[mine[0]])
            out[mine] = np.sqrt((influence**2).sum(axis=0))[back]
        return out

    # -- showing and saving -------------------------------------------------

    def plot(self, ax: Any = None) -> Any:
        """
        Plot the baseline, the mean number of events at ``Z = 0`` (or at
        the covariates' means with ``center=True``), as a step function.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axes to draw on. Default: the current axes.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> ax = model.plot()
        """
        from surpyval import plotting

        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()
        ax.step(
            np.r_[self.origin, self.x, self.last],
            np.r_[0.0, self.mcf0, self.mcf0[-1]],
            where="post",
            label="Baseline",
        )
        label_axes(ax, self.unit, "Mean number of events")
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax

    def __repr__(self) -> str:
        lines = [
            "Recurrent-Event Regression SurPyval Model",
            "=========================================",
            "Kind                : Proportional means with a terminal event "
            "(Ghosh-Lin)",
            "Parameterization    : Semi-Parametric",
            f"Data                : {self.n_units} units, {self.n_events} "
            f"recurrent events, {self.n_terminal} terminal events",
            "Coefficients        : exp(coef) is the ratio of the mean number "
            "of events; robust standard errors; Wald 95% intervals",
            coefficient_repr(
                coefficient_table(
                    self.parameter_names, self.beta, self.standard_errors()
                )
            ),
        ]
        return "\n".join(lines) + notes_text(self)

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, strict-JSON dictionary: the
        coefficients, their covariance and the baseline. The restored
        model has the same predictions and Wald bounds on the
        coefficients; the bounds on the curve and the bootstrap need the
        data and a refit.

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> from surpyval.recurrent.regression import GhoshLinModel
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> again = GhoshLinModel.from_dict(model.to_dict())
        >>> bool(again.mcf(6, [1]) == model.mcf(6, [1]))
        True
        """
        return declared_to_dict(self)

    @classmethod
    def from_dict(cls, model_dict: dict) -> GhoshLinModel:
        """
        Rebuild a model from a :meth:`to_dict` dictionary.

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> from surpyval.recurrent.regression import GhoshLinModel
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> GhoshLinModel.from_dict(model.to_dict()).n_terminal
        3
        """
        return declared_from_dict(cls, model_dict)

    _model_tag = "GhoshLinModel"
    _model_kind = "a proportional means model with a terminal event"
    _fields = (
        Constant("parameterization", "Semi-Parametric"),
        Field("beta", ARRAY.numbers()),
        Field("center", ARRAY.numbers()),
        Field("feature_names", LIST, default=None),
        Field("x", ARRAY.numbers()),
        Field("mcf0", ARRAY.numbers()),
        Field("covariance", ARRAY.numbers(matrix=True), attr="_covariance"),
        Maximum(),
        Field("n_units", INT),
        Field("n_events", INT),
        Field("n_terminal", INT),
        Field("origin", FLOAT),
        Field("last", FLOAT),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> GhoshLinModel:
        size = values["beta"].size
        if values["_covariance"].shape != (size, size):
            raise ValueError(
                "The serialised 'covariance' must have one row and column "
                f"per parameter ({size}); got a matrix of shape "
                f"{values['_covariance'].shape}."
            )
        return cls()


@singleton_fitter
@refuses_fit_bayes(
    "GhoshLin",
    (
        "it solves an estimating equation for the mean number of events, "
        "not the likelihood of a model of the data, so there is nothing "
        "for a prior to multiply"
    ),
    "Use ProportionalIntensityNHPP.fit_bayes for the rate of events, with "
    "the terminal event taken as the end of observation.",
)
class GhoshLin(FitterRepr):
    """
    The proportional means model of recurrent events with a terminal event
    (Ghosh and Lin 2002): regression on how many events units have, where
    scrapping or death can end their histories,

    .. math::
        \\mu(t \\mid Z) = \\mu_0(t)\\, e^{\\beta' Z},

    :math:`\\mu(t \\mid Z)` the mean number of events by :math:`t`, none
    after the terminal event, and :math:`\\mu_0` left unspecified.
    ``exp(beta)`` is the ratio of the mean numbers of events, at every
    time.

    **Which model to use.** ``AndersenGill`` on the same data takes the
    terminal event as the end of observation, and its coefficients act on
    the rate of events while units live. Here they act on the number of
    events units have in the end: a covariate that shortens life lowers it
    although the rate is unchanged. Neither is wrong; they answer
    different questions, and it is usual to fit a model of the terminal
    event beside this one, to say which of the two a coefficient comes
    from. ``JointFrailty`` models both together, at the price of Weibull
    baselines and a frailty. With at most one event a unit, the mean is
    the event's cumulative incidence and this is a log-linear model of it;
    ``FineGray`` models :math:`-\\log(1 - \\mu)` instead, and the two agree
    where the incidence is small.

    **How it is estimated.** By the estimating equation

    .. math::
        \\sum_i \\int \\big(Z_i - \\bar{Z}(t; \\beta)\\big)\\, dN_i(t) = 0,

    :math:`\\bar{Z}` the mean covariate of the units at risk weighted by
    :math:`w_i(t) e^{\\beta' Z_i}`. A unit that has had its terminal event
    at :math:`x_i` stays at risk, with the weight :math:`w_i(t) =
    \\hat{G}(t-) / \\hat{G}(x_i-)`, the estimated chance that it would
    still have been under observation; a unit whose observation has ended
    has left. The weights do not depend on the coefficients, so with them
    held the equation has one solution, and ``maximum`` is ``"verified"``
    where the fit is proven to be at it. :math:`\\hat{G}` is the
    Kaplan-Meier of the ends of observation, one for all the units: they
    must be independent of the events, the terminal event and the
    covariates. Where the ends of observation differ with a covariate (one
    group followed for less time) the weights are wrong, which
    ``"verified"`` does not rule out.

    **Covariance.** The sandwich, each unit one term, with the term for
    the estimated :math:`\\hat{G}` in the weights. It assumes nothing of how a
    unit's events depend on each other or on its terminal event. It is a
    large-sample one: in simulations the 95% Wald intervals covered about
    93.5% of the time with 200 units and 95% with 800.

    **Ties.** As in ``TerminalMCF``: at one time the recurrent events come
    first, then the terminal events, then the ends of observation. Events
    at one time share a risk set (Breslow). With no covariate that matters
    the baseline is ``TerminalMCF``'s estimate exactly; with no terminal
    events the fit is ``AndersenGill``'s with ``tie_method="breslow"``.

    ``GhoshLin`` is an instance of this class; its fits return a
    ``GhoshLinModel``.

    Examples
    --------
    >>> from surpyval.recurrent import GhoshLin
    >>> x = [2, 5, 6, 3, 8, 1, 7, 9, 4, 5, 3, 6, 9]
    >>> i = [1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6]
    >>> c = [0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1]
    >>> Z = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    >>> terminal = {1: 1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 0}
    >>> model = GhoshLin.fit(x, Z, i=i, c=c, terminal=terminal)
    >>> model.params.round(3)
    array([-0.916])
    """

    fitter_kind = "proportional means fitter (recurrent and terminal events)"

    @dataframe_covariates
    @takes_unit
    @accepts_terminal_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        i: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        terminal: Any = None,
        n: npt.ArrayLike | None = None,
        tl: npt.ArrayLike | float | None = None,
        center: bool = False,
    ) -> GhoshLinModel:
        """
        Fit the model, to data given as ``TerminalMCF`` takes them with
        covariates beside.

        Parameters
        ----------
        x : array like or SurpyvalData
            The times of the recurrent events and of the end of each
            unit's observation, pooled over the units. Or a
            ``SurpyvalData`` with units ``i`` and covariates, the terminal
            event marked by ``a = 1`` on its event row.
        Z : array like
            The covariates, one row per row of ``x``, the same on every
            row of a unit.
        i : array like
            The unit each row belongs to.
        c : array like
            0 on a recurrent event, 1 on the one row per unit that closes
            its observation.
        terminal : array like or dict
            1 on a unit's closing row (``c = 1``) where the terminal event
            closed its observation, 0 where observation simply stopped; 0
            on every event row. Or a dict ``{unit: 0 or 1}``.
        n : array like, optional
            Must be 1 on every row (repeat the row for simultaneous
            events).
        tl : array like or scalar, optional
            Each unit's entry. Delayed entry is refused: an entry is taken
            only where it is before every time in the data, and changes
            no risk set (one before 0 moves the mean's origin to it).
        center : bool, optional
            ``False`` (default) reports the baseline at ``Z = 0``;
            ``True`` at the covariates' means over the units.

        Returns
        -------
        GhoshLinModel

        Examples
        --------
        >>> from surpyval.recurrent import GhoshLin
        >>> model = GhoshLin.fit(
        ...     [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ...     i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
        ... )
        >>> model.n_units, model.n_events, model.n_terminal
        (5, 5, 3)
        """
        h, end = read_histories(
            x, i, c, terminal, n, tl, "GhoshLin", "AndersenGill"
        )
        _refuse_entry(h)
        Zu = _unit_covariates(Z, i, h.ids)
        # The times numbered, so that at one time the recurrent and then
        # the terminal events come before the ends of observation.
        ended = h.delta == 1
        histories = Histories(
            2.0 * h.hi + ~ended, ended, Zu, h.event_unit, 2.0 * h.event_at
        )
        fit = _fit(histories, center)
        model = GhoshLinModel()
        model.beta = fit.beta
        model.center = fit.center
        model.x = h.grid[(fit.times / 2).astype(int)]
        model.mcf0 = fit.baseline
        model.maximum, model.maximum_gap = fit.maximum, fit.maximum_gap
        model.n_units = h.n_units
        model.n_events = int(h.event_at.size)
        model.n_terminal = int(ended.sum())
        model.origin = float(h.origin)
        model.last = float(end.max())
        model._covariance = fit.influence.T @ fit.influence
        model._histories = histories
        model._grid = h.grid
        model._solution = fit
        return model

    @refuses_other_letters()
    @column_arguments("x", "Z", "i", "c", "terminal", "n", "tl")
    def fit_from_df(
        self,
        df: Any,
        x_col: str,
        Z_cols: str | list[str],
        i_col: str,
        c_col: str,
        terminal_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        *,
        a_col: str | None = None,
        **fit_options: Any,
    ) -> GhoshLinModel:
        """
        :meth:`fit` from the columns of a DataFrame, as
        ``TerminalMCF.fit_from_df`` reads them.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log: one row per recurrent event and one per unit
            closing its observation.
        x_col, i_col, c_col, terminal_col : str
            The columns of ``x``, ``i``, ``c`` and ``terminal``. Give
            ``terminal_col`` or ``a_col``, not both.
        Z_cols : str or list of str
            The covariate columns, which name the coefficients.
        n_col, tl_col : str, optional
            The columns of the counts and of each unit's entry.
        a_col : str, optional
            In place of ``terminal_col``: the column of terminal flags of
            the data model, 1 on the event row (``c = 0``) of a unit's
            terminal event, 0 on its recurrent events, with a row ``c =
            1`` at the end of the record of a unit that had none.
        **fit_options
            ``center``, ``unit``.

        Returns
        -------
        GhoshLinModel

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import GhoshLin
        >>> log = pd.DataFrame({
        ...     "hours": [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        ...     "pump": [1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        ...     "end": [0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        ...     "scrapped": [0, 0, 1, 0, 0, 0, 1, 0, 1, 0],
        ...     "salt": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ... })
        >>> model = GhoshLin.fit_from_df(
        ...     log, "hours", "salt", "pump", "end", "scrapped"
        ... )
        >>> model.parameter_names
        ['salt']
        """
        df = require_frame(as_pandas(df))
        if (terminal_col is None) == (a_col is None):
            raise TypeError(
                "Give terminal_col (1 on the row c = 1 that closes a "
                "unit's observation where the terminal event closed it) or "
                "a_col (1 on the event row of the terminal event), one of "
                "the two."
            )
        columns = {"x": x_col, "i": i_col, "c": c_col, "tl": tl_col}
        arrays: dict[str, Any] = {
            name: frame_column(
                df, column, f"{name}_col", time=name in ("x", "tl")
            )
            for name, column in columns.items()
            if column is not None
        }
        names = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
        check_columns(df, Z_cols=names)
        arrays["Z"] = numeric_columns(df, names)
        labels = [str(name) for name in names]
        if a_col is not None:
            if n_col is not None:
                raise TypeError(
                    "n_col is not read with a_col: each row is one event; "
                    "repeat the row for simultaneous events."
                )
            frame_column(df, a_col, "a_col")
            data = terminal_event_rows(
                np.asarray(arrays["x"], dtype=float),
                arrays["c"],
                df[a_col].to_numpy(dtype=float, na_value=np.nan),
                arrays["i"],
                tl=(
                    None
                    if tl_col is None
                    else np.asarray(arrays["tl"], dtype=float)
                ),
                Z=np.asarray(arrays["Z"], dtype=float),
                covariate_names=labels,
            )
            return self.fit(data, **fit_options)
        if n_col is not None:
            arrays["n"] = frame_column(df, n_col, "n_col")
        with covariate_columns(names):
            model = self.fit(
                **arrays,
                terminal=frame_column(df, terminal_col, "terminal_col"),
                **fit_options,
            )
        model.feature_names = labels
        return model
