"""A Cox model for each transition of a multi-state model, and the
transition and state occupation probabilities it predicts."""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate import _core
from surpyval.multistate._base import (
    check_bound_args,
    probability_bounds,
    step_index,
)
from surpyval.multistate._data import SpellData, check_spells
from surpyval.multistate._entry import multistate_data, other_name
from surpyval.multistate.transitions import TransitionMatrix
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    check_alpha_ci,
    check_bound_method,
    check_option,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.ways_out import names_its_missing_bounds, refuses_arguments

_VARIANCES = ("aalen", "greenwood")
_TIES = ("efron", "breslow")
_CLOCKS = ("forward", "reset")
_CB_METHODS = ("wald", "bootstrap")
#: The most sets of bootstrap refits that a model keeps, and the bytes of all
_KEPT_SETS, _KEPT_BYTES = 4, 100_000_000


@refuses_fit_bayes(
    "MultiStateProportionalHazards",
    NO_FINITE_BASELINE,
    "Use ParametricMultiStateRegression.fit_bayes, each transition "
    "a parametric regression.",
)
@names_its_missing_bounds
class MultiStateProportionalHazards(SerialisableMixin):
    r"""
    Multi-state proportional-hazards regression: a Cox model for each
    transition, and the transition and state occupation probabilities
    predicted from them for a unit with given covariates.

    The hazard of the transition :math:`h` (from state :math:`g` to state
    :math:`k`) of a unit with covariates :math:`z` is

    .. math::
        \lambda_h(t \mid z) = \lambda_{h,0}(t) \exp(\beta_h^\top z),

    each transition with its own baseline hazard and, by default, its own
    coefficients :math:`\beta_h`. A covariate named in ``shared`` has one
    coefficient for every transition instead, or one for each group of
    transitions given for it (the others keep their own). Transitions
    named together in ``proportional_baselines`` share one baseline
    hazard up to a constant factor, :math:`\lambda_{h,0}(t) =
    \lambda_{r,0}(t) e^{\gamma_h}`, with :math:`r` the group's first
    transition. The model is fitted as one
    Cox model to the stacked data (one row for each transition a spell
    could have ended in; see :func:`~surpyval.multistate.to_stacked`),
    stratified by transition, with each covariate expanded into one
    column per transition (Andersen and Keiding, 2002; Putter, Fiocco and
    Geskus, 2007), which is R ``mstate``'s approach. With every effect
    transition-specific the coefficients are those of a separate Cox
    model of each transition.

    The prediction for a covariate row :math:`z` is the Aalen-Johansen
    product integral of the predicted cumulative hazards,
    :math:`dA_h(t \mid z) = d\hat{\Lambda}_{h,0}(t)
    \exp(\hat{\beta}_h^\top z)`, and its standard errors are those of
    ``mstate``'s ``msfit`` and ``probtrans``: they include the
    uncertainty of the coefficients. Like the non-parametric
    :class:`~surpyval.multistate.MultiState` it assumes the process is
    Markov.

    With ``clock="reset"`` each hazard is instead a function of the time
    spent in the state the transition leaves, :math:`\lambda_h(u \mid z)`
    with :math:`u` the time since the state was entered: a semi-Markov
    model, for a process that starts afresh at every move (a repaired
    machine, a relapse whose risk depends on the time since remission).
    The Cox model is fitted to the stacked spells on that time, and a
    baseline's cumulative hazard then jumps at the lengths of the stays
    its moves ended. The time spent in a state is so a discrete variable
    on those lengths, and the probability of being in a state at a time
    is a finite sum over the times the state can have been entered at,
    worked out exactly (R ``mstate`` simulates paths for it,
    ``mssample``). Its bounds are by the bootstrap
    (``cb(..., method="bootstrap")``): the Aalen-Johansen variance holds
    only for a Markov model, and no variance estimator of the
    semi-Markov one is offered.

    Call the class method ``MultiStateProportionalHazards.fit`` (or
    ``fit_from_df``); it returns a fitted instance.

    References
    ----------
    Andersen, P. K. and Keiding, N. (2002), "Multi-state models for event
    history analysis", *Statistical Methods in Medical Research*, 11(2),
    91-115.

    Putter, H., Fiocco, M. and Geskus, R. B. (2007), "Tutorial in
    biostatistics: competing risks and multi-state models", *Statistics
    in Medicine*, 26(11), 2389-2430.

    de Wreede, L. C., Fiocco, M. and Putter, H. (2010), "The mstate
    package for estimation and prediction in non- and semi-parametric
    multi-state and competing risks models", *Computer Methods and
    Programs in Biomedicine*, 99(3), 261-274.
    """

    _optimises = "partial likelihood"

    #: The states and the allowed transitions.
    transitions: TransitionMatrix
    #: The distinct event times (of any transition).
    t: npt.NDArray
    #: ``(n_transitions, p)``: each transition's coefficients, one per
    #: column of ``Z`` (a shared covariate's repeated on every row).
    betas: npt.NDArray
    #: The stratified Cox model fitted to the stacked data.
    cox: Any
    #: The covariates' names (``z0``, ``z1``, ... unless named).
    covariate_names: list
    #: The columns of ``Z`` whose effect is shared by every transition.
    shared: tuple
    #: The columns of ``Z`` with an effect shared by some transitions
    #: only: ``{column: ((transition, ...), ...)}``, the groups of
    #: transition numbers that have one coefficient each.
    shared_groups: dict
    #: The groups of transitions (their numbers) whose baseline hazards
    #: are proportional, each group's reference first.
    baseline_groups: tuple
    #: ``"efron"`` or ``"breslow"``: the ties of the partial likelihood
    #: and of the baseline hazards.
    tie_method: str
    #: The earliest entry: the default start ``s`` of a prediction.
    start: float
    #: The last observed time.
    last: float
    #: ``"forward"`` (hazards of the time since the start: a Markov
    #: model) or ``"reset"`` (hazards of the time in the state: a
    #: semi-Markov model).
    clock: str
    _data: SpellData
    _Z: npt.NDArray
    _beta: npt.NDArray
    _stacked: dict
    _baselines: dict
    _strata: npt.NDArray
    _cache: dict

    # -- fitting ------------------------------------------------------------

    @classmethod
    @refuses_arguments(
        carry_on="A unit that carries on in a state is two rows here, a stay "
        "each. ParametricMultiState, ParametricMultiStateRegression and "
        "DiscreteTimeMultiState take carry_on."
    )
    @takes_unit
    @other_name("s", "state")
    @multistate_data
    @accepts_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        e: npt.ArrayLike,
        state: npt.ArrayLike,
        tl: npt.ArrayLike | float | None = None,
        i: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        transitions: Any = None,
        shared: Any = None,
        tie_method: str = "efron",
        proportional_baselines: Any = None,
        clock: str = "forward",
    ) -> MultiStateProportionalHazards:
        """
        Fit a Cox model to each transition of spells in states.

        Parameters
        ----------
        x, e, state, tl, i, n, transitions
            The spells, as for :meth:`MultiState.fit
            <surpyval.multistate.MultiState.fit>`: ``x`` may be a
            :class:`~surpyval.SurpyvalData` holding the spells and their
            covariates ``Z`` (named by its ``covariate_names``), and
            ``s`` is another name for ``state``.
        Z : array_like
            The covariates, one row per spell (a unit's covariates on each
            of its spells). Missing values are refused: dropping a spell
            would cut a unit's path through its states.
        shared : sequence or dict, optional
            The covariates (columns of ``Z``, by position, or by name for
            ``fit_from_df``) whose effect is the same on more than one
            transition. A sequence (``["age"]``) gives each covariate in
            it one coefficient for every transition. A dict gives a
            covariate one coefficient for the transitions listed for it,
            each a ``(from, to)`` pair (or its name, ``"from -> to"``):
            ``{"age": [("healthy", "dead"), ("ill", "dead")]}`` shares the
            effect of age on the two transitions into death, and the
            other transitions keep their own. Several groups for one
            covariate are a list of such lists. Covariates not named have
            one coefficient per transition (the default for all).
        tie_method : ('efron', 'breslow'), str, optional
            The handling of tied event times, in the partial likelihood
            and the baseline hazards, as :meth:`CoxPH.fit
            <surpyval.CoxPH.fit>`. Defaults to ``'efron'``.
        proportional_baselines : sequence, optional
            Transitions whose baseline hazards are taken as proportional:
            a list of ``(from, to)`` pairs (or a list of such lists for
            several groups). The group shares one baseline hazard, the
            first transition's, and each other transition has its own
            constant factor on it, estimated as a coefficient (named
            ``"baseline: <transition> vs <first>"``, the log of the
            ratio). By default every transition has its own baseline.
        clock : ('forward', 'reset'), str, optional
            What each hazard is a function of: ``'forward'`` (the
            default), the time since the start, a Markov model; or
            ``'reset'``, the time spent in the state the transition
            leaves, a semi-Markov model. On the reset clock each row
            is fitted on its length, ``x - tl`` (``x`` where it was
            observed from the start), and is read as a stay that began
            at its ``tl``, as R ``mstate`` reads it: a row that starts
            part-way through a stay is not marked as such (there is no
            ``carry_on`` here), so give each stay as one row. Lengths
            that are one recorded length are made equal first (they are
            differences of two times, which can differ in their last
            digit), as R's ``timefix`` does.
            The times ``x`` of the predictions are then times since
            ``s``, at which the unit is taken to have just entered its
            state.

        Returns
        -------
        MultiStateProportionalHazards
            The fitted model.

        Examples
        --------
        The MGUS data (``load_mgus2``): does a patient's sex change the
        hazard of progressing to a plasma-cell malignancy, of dying
        without it, or of dying after it?

        >>> from surpyval.datasets import load_mgus2
        >>> from surpyval.multistate import (
        ...     MultiStateProportionalHazards, TransitionMatrix,
        ... )
        >>> df = load_mgus2(spells=True)
        >>> tm = TransitionMatrix.illness_death(("mgus", "pcm", "death"))
        >>> model = MultiStateProportionalHazards.fit(
        ...     df["x"], df[["male"]], df["e"], df["state"], tl=df["tl"],
        ...     i=df["id"], transitions=tm,
        ... )
        >>> model.parameter_names
        ['male: mgus -> pcm', 'male: mgus -> death', 'male: pcm -> death']
        >>> model.params.round(3)
        array([-0.059,  0.228,  0.028])

        The probability that a man diagnosed with MGUS has progressed and
        is alive ten years (120 months) on:

        >>> model.occupancy(120, [1], "pcm", from_state="mgus").round(4)
        np.float64(0.0105)

        Sex acting the same way on both ways of dying (with or without
        PCM), and its own way on progression:

        >>> into_death = [("mgus", "death"), ("pcm", "death")]
        >>> grouped = MultiStateProportionalHazards.fit(
        ...     df["x"], df[["male"]], df["e"], df["state"], tl=df["tl"],
        ...     i=df["id"], transitions=tm, shared={"male": into_death},
        ... )
        >>> grouped.parameter_names
        ['male: mgus -> pcm', 'male: mgus -> death, pcm -> death']
        >>> grouped.params.round(3)
        array([-0.059,  0.208])

        The same hazards on the time since each state was entered (the
        clock reset), where the hazard of dying after progression
        depends on the time since progression:

        >>> reset = MultiStateProportionalHazards.fit(
        ...     df["x"], df[["male"]], df["e"], df["state"], tl=df["tl"],
        ...     i=df["id"], transitions=tm, clock="reset",
        ... )
        >>> reset.params.round(3)
        array([-0.059,  0.228,  0.091])
        >>> reset.occupancy(120, [1], "pcm", from_state="mgus").round(4)
        np.float64(0.0114)
        """
        check_option("tie_method", tie_method, _TIES)
        check_option("clock", clock, _CLOCKS)
        data = check_spells(x, e, state, tl, i, n, transitions)
        Z_arr, names = _covariates(Z, data.x.size)
        every, groups = _shared_effects(shared, names, data.tm)
        baselines = _baseline_groups(proportional_baselines, data.tm)
        return cls._fit(
            data, Z_arr, names, every, tie_method, groups, baselines, clock
        )

    @classmethod
    def _fit(
        cls,
        data: SpellData,
        Z: npt.NDArray,
        names: list,
        shared: tuple,
        tie_method: str,
        groups: dict | None = None,
        baselines: tuple = (),
        clock: str = "forward",
    ) -> MultiStateProportionalHazards:
        from surpyval import CoxPH

        tm = data.tm
        n_trans = tm.n_transitions
        frm, to = tm.from_index(), tm.to_index()
        counts = np.zeros(n_trans)
        for h in range(n_trans):
            counts[h] = data.n[(data.g == frm[h]) & (data.h == to[h])].sum()
        if np.any(counts == 0):
            none = [tm.transitions[h] for h in np.flatnonzero(counts == 0)]
            raise ValueError(
                f"The transitions {none!r} have no events, so their "
                "hazards (and coefficients) cannot be estimated: leave "
                "them out of 'transitions'."
            )
        out = cls()
        out.transitions = tm
        out.covariate_names = list(names)
        out.shared = tuple(shared)
        out.shared_groups = dict(groups or {})
        out.baseline_groups = tuple(tuple(g) for g in baselines)
        strata = np.arange(n_trans)
        for g in out.baseline_groups:
            strata[list(g)] = g[0]
        out._strata = np.unique(strata, return_inverse=True)[1].ravel()
        out.tie_method = tie_method
        out.clock = clock
        out._data = data
        out._Z = Z
        stacked = out._stack()
        tl = stacked["tl"]
        finite = np.isfinite(tl)
        if not finite.any():
            tl_arg = None
        else:
            low = min(tl[finite].min(), stacked["x"].min()) - 1.0
            tl_arg = np.where(finite, tl, low)
        from surpyval.univariate.regression._aliasing import (
            collect_aliased,
            covariate_columns,
            warn_aliased,
        )
        from surpyval.univariate.regression.proportional_hazards import (
            cox_separation,
        )

        ways = (
            f"{cox_separation.LEAVE_OUT}; or give it one effect on several "
            "transitions (shared=), where it does not separate the moves of "
            "them all; or fit that transition alone with CoxPH.fit(..., "
            "firth=True), the other moves as right censored."
        )
        with (
            covariate_columns(None),
            collect_aliased() as found,
            cox_separation.refused_as(
                ways,
                out.parameter_names,
                event="every move",
                among="the units at risk of it",
            ),
        ):
            out.cox = CoxPH.fit(
                stacked["x"],
                stacked["U"],
                1 - stacked["status"],
                stacked["n"],
                tl=tl_arg,
                tie_method=tie_method,
                strata=out._strata[stacked["trans"]],
            )
        if found:
            # Said of the columns of Z, not of their expansion.
            named = names != [f"z{j}" for j in range(len(names))]
            with covariate_columns(names if named else None):
                warn_aliased(
                    out.aliased,
                    f"{found[0][1]}, in the Cox model of each transition",
                )
        beta = np.asarray(out.cox.beta, dtype=float)
        out._beta = np.where(np.isnan(beta), 0.0, beta)
        out.betas = (
            np.vstack(
                [
                    beta[out._design_rows(h)].reshape(len(names))
                    for h in range(n_trans)
                ]
            )
            if names
            else np.zeros((n_trans, 0))
        )
        if clock == "reset":
            # The lengths of the stays that ended in a move, and the
            # start as the parametric clock-reset models take it.
            out.t = np.unique(stacked["x"][stacked["status"] == 1])
            starts = list(data.tl[np.isfinite(data.tl)])
            if not np.all(np.isfinite(data.tl)):
                starts.append(0.0)
            out.start = float(min(starts))
        else:
            out.t = _core.event_table(data).t
            out.start = float(np.min(data.tl))
        out.last = float(np.max(data.x))
        out._stacked = stacked
        out._baselines = out._baseline_parts()
        out._cache = {}
        return out

    @classmethod
    @takes_unit
    @other_name("s_col", "state_col")
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: Any,
        e_col: str,
        state_col: str,
        tl_col: str | None = None,
        i_col: str | None = None,
        n_col: str | None = None,
        transitions: Any = None,
        shared: Any = None,
        tie_method: str = "efron",
        proportional_baselines: Any = None,
        clock: str = "forward",
    ) -> MultiStateProportionalHazards:
        """
        Fit the model to a DataFrame of spells, one row each; ``Z_cols``
        names the covariate columns, and ``shared`` may name some of
        them. The other arguments are those of :meth:`fit`
        (``s_col`` is another name for ``state_col``).

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.multistate import MultiStateProportionalHazards
        >>> df = pd.DataFrame({
        ...     "stop": [2, 6, 3, 9, 4, 7, 5, 8],
        ...     "to": ["ill", "dead", "ill", None, "dead", "ill", "dead",
        ...            "dead"],
        ...     "state": ["healthy", "ill", "healthy", "ill", "healthy",
        ...               "healthy", "healthy", "ill"],
        ...     "start": [0, 2, 0, 3, 0, 0, 0, 7],
        ...     "unit": [1, 1, 2, 2, 3, 4, 5, 4],
        ...     "age": [60, 60, 70, 70, 65, 50, 75, 50],
        ... })
        >>> model = MultiStateProportionalHazards.fit_from_df(
        ...     df, "stop", ["age"], "to", "state", tl_col="start",
        ...     i_col="unit", shared=["age"],
        ... )
        >>> model.parameter_names
        ['age']
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        from surpyval.utils.dataframe import frame_column

        def col(name: str | None, arg: str) -> Any:
            return None if name is None else frame_column(df, name, arg)

        cols = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
        Z = np.column_stack([frame_column(df, c, "Z_cols") for c in cols])
        check_option("tie_method", tie_method, _TIES)
        check_option("clock", clock, _CLOCKS)
        data = check_spells(
            col(x_col, "x_col"),
            col(e_col, "e_col"),
            col(state_col, "state_col"),
            col(tl_col, "tl_col"),
            col(i_col, "i_col"),
            col(n_col, "n_col"),
            transitions,
        )
        Z_arr, _ = _covariates(Z, data.x.size)
        names = [str(c) for c in cols]
        every, groups = _shared_effects(shared, names, data.tm)
        baselines = _baseline_groups(proportional_baselines, data.tm)
        return cls._fit(
            data, Z_arr, names, every, tie_method, groups, baselines, clock
        )

    # -- the design ---------------------------------------------------------

    def _columns(self) -> list[tuple[int | None, tuple]]:
        """The expanded columns: ``(covariate, transitions)``, the
        transitions a column's coefficient applies to; a covariate of
        None is the indicator of a transition whose baseline is
        proportional to its group's first."""
        n_trans = self.transitions.n_transitions
        out: list[tuple[int | None, tuple]] = []
        for j in range(len(self.covariate_names)):
            if j in self.shared:
                out.append((j, tuple(range(n_trans))))
                continue
            groups = list(self.shared_groups.get(j, ()))
            grouped = {h for g in groups for h in g}
            groups += [(h,) for h in range(n_trans) if h not in grouped]
            out += [(j, g) for g in sorted(groups)]
        for g in self.baseline_groups:
            out += [(None, (h,)) for h in g[1:]]
        return out

    def _design_rows(self, h: int) -> npt.NDArray:
        """The expanded column of each covariate for transition ``h``."""
        cols = self._columns()
        return np.array(
            [
                next(
                    i for i, (jj, hh) in enumerate(cols) if jj == j and h in hh
                )
                for j in range(len(self.covariate_names))
            ],
            dtype=np.intp,
        )

    def _expand(self, z: npt.NDArray, h: int) -> npt.NDArray:
        """Covariate rows ``z`` (``(N, p)``) as the expanded design of
        transition ``h``."""
        cols = self._columns()
        U = np.zeros((z.shape[0], len(cols)))
        for i, (j, hh) in enumerate(cols):
            if h in hh:
                U[:, i] = 1.0 if j is None else z[:, j]
        return U

    def _stack(self) -> dict:
        d = self._data
        tm = self.transitions
        frm, to = tm.from_index(), tm.to_index()
        parts: dict = {
            k: [] for k in ("x", "tl", "status", "n", "trans", "U", "row")
        }
        x, tl = d.x, d.tl
        if self.clock == "reset":
            from surpyval.multistate._stepmarkov import snapped
            from surpyval.multistate.parametric import _durations

            # each spell on the time in its state, entered at 0; stays
            # of one recorded length made equal (ties, and the times
            # states are entered at in the predictions)
            x, tl = snapped(_durations(d)), np.full(d.x.size, -np.inf)
        for h in range(tm.n_transitions):
            rows = np.flatnonzero(d.g == frm[h])
            parts["x"].append(x[rows])
            parts["tl"].append(tl[rows])
            parts["status"].append((d.h[rows] == to[h]).astype(int))
            parts["n"].append(d.n[rows])
            parts["trans"].append(np.full(rows.size, h))
            parts["U"].append(self._expand(self._Z[rows], h))
            parts["row"].append(rows)
        return {k: np.concatenate(v) for k, v in parts.items()}

    @property
    def parameter_names(self) -> list[str]:
        """The coefficients' names: the covariate and, unless it is shared
        by every transition, the transitions it applies to (``"age:
        healthy -> ill"``, ``"age: healthy -> dead, ill -> dead"``); and
        ``"baseline: <transition> vs <reference>"`` for the log ratio of
        two proportional baselines."""
        names = self.transitions.transition_names()
        out = []
        for j, hh in self._columns():
            if j is None:
                ref = next(g[0] for g in self.baseline_groups if hh[0] in g)
                out.append(f"baseline: {names[hh[0]]} vs {names[ref]}")
            elif j in self.shared:
                out.append(self.covariate_names[j])
            else:
                which = ", ".join(names[h] for h in hh)
                out.append(f"{self.covariate_names[j]}: {which}")
        return out

    @property
    def params(self) -> npt.NDArray:
        """The coefficients, in the order of ``parameter_names`` (NaN for
        an aliased one)."""
        return np.asarray(self.cox.beta, dtype=float)

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """The coefficients' covariance (the inverse of the observed
        information of the partial likelihood)."""
        return np.asarray(self.cox.covariance(), dtype=float)

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The coefficients' standard errors."""
        return np.sqrt(np.diag(self.covariance()))

    @property
    def maximum(self) -> str:
        """What the fit of the Cox model reached (as ``CoxPH``'s)."""
        return self.cox.maximum

    @property
    def maximum_gap(self) -> "float | None":
        """The most the partial log-likelihood can be below its maximum,
        where that is proven (as ``CoxPH``'s)."""
        return self.cox.maximum_gap

    def neg_ll(self) -> float:
        """The negative of the maximised partial log-likelihood: the sum
        of the transitions' (the stratified model's)."""
        return float(self.cox.neg_ll())

    @property
    def log_likelihood(self) -> float:
        """The maximised partial log-likelihood, ``-neg_ll()``."""
        return -self.neg_ll()

    def aic(self) -> float:
        """Akaike's information criterion of the partial likelihood, as
        ``CoxPH``'s: every estimated coefficient counts."""
        return float(self.cox.aic())

    def aic_c(self) -> float:
        """The small-sample corrected AIC, as ``CoxPH``'s."""
        return float(self.cox.aic_c())

    def bic(self) -> float:
        """The Bayesian information criterion, as ``CoxPH``'s (its sample
        size the number of events)."""
        return float(self.cox.bic())

    @property
    def p_values(self) -> npt.NDArray:
        """The coefficients' Wald p-values."""
        return np.asarray(self.cox.p_values, dtype=float)

    def summary(self, alpha_ci: float = 0.05) -> Any:
        """The coefficients' table (as :meth:`CoxPH`'s ``summary``), one
        row each, named by ``parameter_names``."""
        check_alpha_ci(alpha_ci)
        table = self.cox.summary(alpha_ci=alpha_ci)
        table.index = self.parameter_names
        table.index.name = "covariate"
        return table

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficient the data cannot
        determine (for some transition): NaN in ``params`` and
        ``betas``."""
        cols = self._columns()
        nan = np.isnan(np.asarray(self.cox.beta, dtype=float))
        return np.array(
            sorted(
                {
                    j
                    for j in (cols[i][0] for i in np.flatnonzero(nan))
                    if j is not None
                }
            ),
            dtype=int,
        )

    # -- the baselines ------------------------------------------------------

    def _baseline_parts(self) -> dict:
        """Per stratum (a transition, or a group of transitions with
        proportional baselines), at each event time: the baseline hazard
        increment, the variance term and :math:`\\bar{x}` times the
        increment (survival's ``agsurv``)."""
        st = self._stacked
        t = self.t
        m = t.size
        q = st["U"].shape[1]
        lp = st["U"] @ self._beta
        out: dict = {"haz": [], "varhaz": [], "xbar": []}
        stratum = self._strata[st["trans"]]
        for h in range(int(self._strata.max()) + 1):
            rows = stratum == h
            x, tl = st["x"][rows], st["tl"][rows]
            n, U = st["n"][rows], st["U"][rows]
            dead = st["status"][rows] == 1
            w = n * np.exp(lp[rows])
            first = np.searchsorted(t, tl, side="right")
            last = np.searchsorted(t, x, side="right") - 1
            ok = first <= last
            S0 = np.zeros(m + 1)
            S1 = np.zeros((m + 1, q))
            np.add.at(S0, first[ok], w[ok])
            np.add.at(S0, last[ok] + 1, -w[ok])
            np.add.at(S1, first[ok], (w[:, None] * U)[ok])
            np.add.at(S1, last[ok] + 1, -(w[:, None] * U)[ok])
            S0, S1 = np.cumsum(S0)[:m], np.cumsum(S1, axis=0)[:m]
            nd = np.zeros(m)
            D0 = np.zeros(m)
            D1 = np.zeros((m, q))
            np.add.at(nd, last[dead], n[dead])
            np.add.at(D0, last[dead], w[dead])
            np.add.at(D1, last[dead], (w[:, None] * U)[dead])
            haz = np.zeros(m)
            varhaz = np.zeros(m)
            xbar = np.zeros((m, q))
            for j in np.flatnonzero(nd > 0):
                if self.tie_method == "breslow":
                    haz[j] = nd[j] / S0[j]
                    varhaz[j] = nd[j] / S0[j] ** 2
                    xbar[j] = S1[j] / S0[j] * haz[j]
                else:
                    k = int(round(nd[j]))
                    frac = np.arange(k) / k
                    den = S0[j] - frac * D0[j]
                    haz[j] = np.sum(1.0 / den) * nd[j] / k
                    varhaz[j] = np.sum(1.0 / den**2) * nd[j] / k
                    num = S1[j][None, :] - frac[:, None] * D1[j][None, :]
                    xbar[j] = np.sum(num / den[:, None] ** 2, axis=0) * (
                        nd[j] / k
                    )
            out["haz"].append(haz)
            out["varhaz"].append(varhaz)
            out["xbar"].append(xbar)
        return {k: np.array(v) for k, v in out.items()}

    def _profile(self, z: npt.NDArray) -> dict:
        """The predicted increments and their covariance for one
        covariate row ``z``."""
        key = ("profile", tuple(z.tolist()))
        if key in self._cache:
            return self._cache[key]
        tm = self.transitions
        n_trans = tm.n_transitions
        k = tm.n_states
        frm, to = tm.from_index(), tm.to_index()
        base = self._baselines
        m = self.t.size
        phi = np.empty(n_trans)
        U = np.empty((n_trans, base["xbar"].shape[2]))
        for h in range(n_trans):
            U[h] = self._expand(z[None, :], h)[0]
            phi[h] = np.exp(U[h] @ self._beta)
        # each transition's stratum's baseline
        base = {k: v[self._strata] for k, v in base.items()}
        dH = base["haz"] * phi[:, None]  # (n_trans, m)
        dA = np.zeros((m, k, k))
        dA[:, frm, to] = dH.T
        dA = _core.with_diagonal(dA)
        # Where the predicted hazards of leaving a state add up to more
        # than 1, I + dA has a negative diagonal (mstate warns so too).
        over = np.flatnonzero(
            np.any(np.diagonal(dA, axis1=1, axis2=2) < -1, 1)
        )
        first_over = float(self.t[over[0]]) if over.size else np.inf
        # Cumulative covariances of the cumulative hazards (msfit). Two
        # transitions h, g sharing a baseline share its variance term,
        # times phi_h phi_g. (mstate's agmssurv uses phi_h^2 there, h the
        # lower-numbered of the two, which depends on the order of the
        # transitions; _mstate_cross reproduces it, for the reference
        # check only.)
        same = self._strata[:, None] == self._strata[None, :]
        cross = np.outer(phi, phi)
        if getattr(self, "_mstate_cross", False):
            lo = np.minimum.outer(np.arange(n_trans), np.arange(n_trans))
            cross = phi[lo] ** 2
        varh = np.cumsum(base["varhaz"], axis=1)  # (n_trans, m)
        qv = np.cumsum(
            (base["xbar"] - U[:, None, :] * base["haz"][:, :, None])
            * phi[:, None, None],
            axis=1,
        )  # (n_trans, m, q)
        V = self.covariance()
        V = np.where(np.isnan(V), 0.0, V)
        cumcov = np.einsum("hjq,qr,gjr->jhg", qv, V, qv)
        cumcov += np.einsum("hj,hg->jhg", varh, np.where(same, cross, 0.0))
        inc = np.diff(cumcov, axis=0, prepend=0.0)
        cov = np.zeros((m, k, k, k, k))
        for h in range(n_trans):
            for g in range(n_trans):
                cov[:, frm[h], to[h], frm[g], to[g]] = inc[:, h, g]
        cov_vec = _core._fill_diagonals(cov)
        out = {"dA": dA, "cov": cov_vec, "over": first_over}
        self._cache[key] = out
        return out

    # -- predictions --------------------------------------------------------

    @property
    def states(self) -> tuple:
        """The states, in order."""
        return self.transitions.states

    def _rows(self, Z: Any, size: int) -> npt.NDArray:
        """The covariate rows of a query of ``size`` times: one row for
        every time, or one per time."""
        p = len(self.covariate_names)
        Z = np.asarray(Z, dtype=float)
        if Z.ndim <= 1:
            Z = Z.reshape(1, -1)
        if Z.shape[1] != p:
            raise ValueError(
                f"Z must have {p} covariate column(s); got {Z.shape[1]}."
            )
        if Z.shape[0] == 1:
            return np.repeat(Z, size, axis=0)
        if Z.shape[0] != size:
            raise ValueError(
                "Z must be one covariate row for every time, or one row "
                f"per time ({size}); got {Z.shape[0]} rows."
            )
        return Z

    def _start(self, s: float | None) -> float:
        if s is None:
            return self.start
        s = float(s)
        if np.isnan(s):
            raise ValueError("'s', the start of the prediction, is NaN.")
        return s

    def _first_event(self, s: float) -> float | None:
        """At the default start (the earliest entry), the first event
        time: the starting states are those of the units at risk then."""
        if s != self.start or self.t.size == 0:
            return None
        return float(self.t[0])

    def _p0(self, s: float, from_state: Any) -> npt.NDArray:
        k = self.transitions.n_states
        if from_state is not None:
            p0 = np.zeros(k)
            p0[self.transitions.index(from_state)] = 1.0
            return p0
        if self.clock == "reset" and s != self.start:
            raise ValueError(
                "With clock='reset' a prediction from a start 's' other "
                f"than the earliest entry ({self.start:g}) needs "
                "'from_state': the units under observation at s have been "
                "in their states for different times, and a prediction "
                "takes each to have just entered its state at s. Give the "
                "state entered at s as from_state."
            )
        key = ("p0", s)
        if key not in self._cache:
            self._cache[key] = _core.at_risk_distribution(
                self._data, s, self._first_event(s)
            )[0]
        return self._cache[key]

    def _P(self, z: npt.NDArray, s: float) -> npt.NDArray:
        key = ("P", tuple(z.tolist()), s)
        if key not in self._cache:
            j0 = _core.start_index(self.t, s)
            dA = self._profile(z)["dA"]
            self._cache[key] = _core.product_integral(dA, j0)
        return self._cache[key]

    def _V(self, z: npt.NDArray, s: float, variance: str) -> npt.NDArray:
        key = ("V", tuple(z.tolist()), s, variance)
        if key not in self._cache:
            j0 = _core.start_index(self.t, s)
            prof = self._profile(z)
            V = _core.propagate_variance(prof["dA"], prof["cov"], j0, variance)
            k = self.transitions.n_states
            V = V.reshape(-1, k, k, k, k)
            idx = np.arange(k)
            self._cache[key] = V[:, idx, :, idx, :].transpose(1, 0, 2, 3)
        return self._cache[key]

    def _process(self, z: npt.NDArray) -> Any:
        """On the reset clock, the semi-Markov process of one covariate
        row: its hazards' steps on the time in each state."""
        from surpyval.multistate._stepmarkov import StepProcess

        key = ("process", tuple(z.tolist()))
        if key not in self._cache:
            tm = self.transitions
            frm, to = tm.from_index(), tm.to_index()
            dA = self._profile(z)["dA"]
            self._cache[key] = StepProcess(
                self.t, dA[:, frm, to].T, frm, to, tm.n_states
            )
        return self._cache[key]

    def _horizon(self, tau: npt.NDArray, on_a_grid: bool) -> float:
        """The time a clock-reset prediction is worked out to: the
        longest asked for, rounded up to a whole number of the data's
        spans where the times are on a grid, so that calls for different
        times share their sums (which are small there). Off a grid the
        sums grow with the time, and it is the longest asked for."""
        span = self.last - self.start
        longest = float(np.max(tau, initial=0.0))
        if not span > 0 or not on_a_grid:
            return longest
        return span * max(1.0, float(np.ceil(longest / span)))

    def _reset_matrix(
        self, z: npt.NDArray, tau: npt.NDArray, p0: npt.NDArray | None = None
    ) -> npt.NDArray:
        """``(tau.size, k, k)``: on the reset clock, the chance of being
        in each state (last axis) a time ``tau`` after entering each
        (middle axis); with ``p0``, worked out for the states it gives a
        chance to only (0 for the others)."""
        from surpyval.multistate._stepmarkov import TooManyEntryTimes

        process = self._process(z)
        horizon = self._horizon(tau, process.step is not None)
        k = self.transitions.n_states
        out = np.zeros((tau.size, k, k))
        try:
            for a in range(k):
                if p0 is None or p0[a] != 0:
                    out[:, a, :] = process.occupancy(a, tau, horizon)
        except TooManyEntryTimes as err:
            tm = self.transitions
            raise ValueError(
                "With clock='reset' the probability of being in a state "
                "is a sum over the times the state can have been entered "
                "at, which are sums of the lengths of the observed stays: "
                f"{err.entries} entry times into {tm.states[err.state]!r} "
                f"by the {err.moves} lengths of "
                f"{tm.transition_names()[err.transition]} are more than a "
                "prediction holds. "
                + (
                    "This model has a way back into a state, so the entry "
                    "times multiply with every move, and it needs times "
                    "on a grid: record"
                    if process.cyclic
                    else "Record"
                )
                + " the times ('x' and 'tl') to a common resolution before "
                "fitting (whole days, or a hundredth of a year), so that "
                "the sums fall on its multiples."
            ) from None
        return out

    def _reset_by_row(
        self, x: npt.NDArray, Z: Any, s: float, p0: npt.NDArray, value: Any
    ) -> npt.NDArray:
        """On the reset clock, ``value(P)`` for each distinct covariate
        row, ``P`` its matrices at the times since ``s`` from the states
        of ``p0`` (:meth:`_reset_matrix`); NaN and the warning as
        :meth:`_by_row`."""
        rows = self._rows(Z, x.size)
        out = np.full(x.size, np.nan)
        bad = np.isnan(x) | (x < s) | np.any(np.isnan(rows), axis=1)
        uniq, inverse = np.unique(
            np.where(np.isnan(rows), 0.0, rows), axis=0, return_inverse=True
        )
        inverse = np.asarray(inverse).ravel()
        flagged: list = []
        for u in range(uniq.shape[0]):
            sel = (inverse == u) & ~bad
            if np.any(sel):
                tau = x[sel] - s
                out[sel] = value(self._reset_matrix(uniq[u], tau, p0))
                first = self._profile(uniq[u])["over"]
                if np.any(tau >= first):
                    flagged.append((uniq[u].tolist(), first))
        if flagged:
            _warn_over(flagged, "in the state")
        return out

    def _by_row(
        self,
        x: npt.NDArray,
        Z: Any,
        s: float,
        value: Any,
        check: bool = True,
    ) -> npt.NDArray:
        """``value(z, j0, idx)`` for each distinct covariate row, at the
        query times; NaN for a row with a missing covariate or a time
        before ``s``. With ``check``, one warning for the rows queried
        past a time where their predicted probabilities can leave [0, 1].
        """
        rows = self._rows(Z, x.size)
        out = np.full(x.size, np.nan)
        idx = step_index(self.t, x)
        bad = np.isnan(x) | (x < s) | np.any(np.isnan(rows), axis=1)
        uniq, inverse = np.unique(
            np.where(np.isnan(rows), 0.0, rows), axis=0, return_inverse=True
        )
        inverse = np.asarray(inverse).ravel()
        j0 = _core.start_index(self.t, s)
        flagged: list = []
        for u in range(uniq.shape[0]):
            sel = (inverse == u) & ~bad
            if np.any(sel):
                out[sel] = value(uniq[u], j0, idx[sel])
                first = self._profile(uniq[u])["over"]
                if check and np.any(x[sel] >= first):
                    flagged.append((uniq[u].tolist(), first))
        if flagged:
            _warn_over(flagged)
        return out

    def transition_probabilities(
        self, x: npt.ArrayLike, Z: npt.ArrayLike, s: float | None = None
    ) -> npt.NDArray:
        """
        The predicted transition probability matrices :math:`P(s, t \\mid
        z)` at the times ``x`` for one covariate row ``Z``: element
        ``[..., a, b]`` is the probability of being in state ``b`` at
        ``x`` for a unit in state ``a`` at ``s`` (with ``clock="reset"``,
        for a unit that has just entered ``a`` at ``s``).

        Examples
        --------
        >>> from surpyval.datasets import load_mgus2
        >>> from surpyval.multistate import MultiStateProportionalHazards
        >>> model = MultiStateProportionalHazards.fit_from_df(
        ...     load_mgus2(spells=True), "x", ["male"], "e", "state",
        ...     tl_col="tl", i_col="id",
        ... )
        >>> model.states
        ('death', 'mgus', 'pcm')
        >>> model.transition_probabilities(120, [1]).round(3)
        array([[1.   , 0.   , 0.   ],
               [0.62 , 0.37 , 0.01 ],
               [0.99 , 0.   , 0.01 ]])
        """
        s = self._start(s)
        z = np.asarray(Z, dtype=float).ravel()
        if z.size != len(self.covariate_names):
            raise ValueError(
                f"Z must be one row of {len(self.covariate_names)} "
                "covariate(s)."
            )
        xs = np.asarray(x, dtype=float)
        flat = xs.ravel()
        k = self.transitions.n_states
        if self.clock == "reset":
            out = np.full((flat.size, k, k), np.nan)
            ok = ~(np.isnan(flat) | (flat < s))
            out[ok] = self._reset_matrix(z, flat[ok] - s)
            first = self._profile(z)["over"]
            if np.any(flat[ok] - s >= first):
                _warn_over([(z.tolist(), first)], "in the state")
            return out.reshape(xs.shape + (k, k))
        P = self._P(z, s)
        idx = step_index(self.t, flat)
        j0 = _core.start_index(self.t, s)
        out = np.where(
            (idx < j0)[:, None, None],
            np.eye(k),
            P[np.clip(idx, 0, max(self.t.size - 1, 0))],
        )
        out = np.where(
            (np.isnan(flat) | (flat < s))[:, None, None], np.nan, out
        )
        first = self._profile(z)["over"]
        if np.any(flat >= first):
            _warn_over([(z.tolist(), first)])
        return out.reshape(xs.shape + (k, k))

    @keeps_query_shape
    def occupancy(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> npt.NDArray:
        """
        The predicted state occupation probability: the probability of
        being in ``state`` at ``x`` for a unit with covariates ``Z``.

        Parameters
        ----------
        x : array_like
            The times.
        Z : array_like
            The covariates: one row for every time, or one row per time.
        state : any
            The state.
        s : float, optional
            The time the prediction starts from. Defaults to the earliest
            entry.
        from_state : any, optional
            The unit's state at ``s``. By default the states of the units
            under observation at ``s``, in proportion (as for
            :meth:`MultiState.occupancy
            <surpyval.multistate.MultiState.occupancy>`). With
            ``clock="reset"`` the unit is taken to have just entered its
            state at ``s``, and a start other than the earliest entry
            needs ``from_state``.

        Examples
        --------
        >>> from surpyval.datasets import load_mgus2
        >>> from surpyval.multistate import MultiStateProportionalHazards
        >>> model = MultiStateProportionalHazards.fit_from_df(
        ...     load_mgus2(spells=True), "x", ["male"], "e", "state",
        ...     tl_col="tl", i_col="id",
        ... )

        For a man and a woman, ten years on:


        >>> model.occupancy([120, 120], [[1], [0]], "pcm").round(4)
        array([0.0105, 0.0131])
        """
        s = self._start(s)
        b = self.transitions.index(state)
        p0 = self._p0(s, from_state)
        x = np.asarray(x, dtype=float)
        if self.clock == "reset":
            return self._reset_by_row(x, Z, s, p0, lambda P: P[:, :, b] @ p0)

        def value(z: npt.NDArray, j0: int, idx: npt.NDArray) -> npt.NDArray:
            p = p0 @ self._P(z, s)[:, :, b].T
            return np.where(idx < j0, p0[b], p[np.maximum(idx, 0)])

        return self._by_row(x, Z, s, value)

    @keeps_query_shape
    def cumulative_hazard(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        from_state: Any,
        to_state: Any,
    ) -> npt.NDArray:
        """
        The predicted cumulative hazard of the transition from
        ``from_state`` to ``to_state`` at ``x`` for covariates ``Z``
        (with ``clock="reset"``, ``x`` is the time spent in
        ``from_state``).

        Examples
        --------
        >>> from surpyval.datasets import load_mgus2
        >>> from surpyval.multistate import MultiStateProportionalHazards
        >>> model = MultiStateProportionalHazards.fit_from_df(
        ...     load_mgus2(spells=True), "x", ["male"], "e", "state",
        ...     tl_col="tl", i_col="id",
        ... )
        >>> model.cumulative_hazard(120, [1], "mgus", "pcm").round(4)
        np.float64(0.0971)
        """
        # (refuses a pair that is not a transition)
        self.transitions.transition_index(from_state, to_state)
        x = np.asarray(x, dtype=float)

        def value(z: npt.NDArray, j0: int, idx: npt.NDArray) -> npt.NDArray:
            prof = self._profile(z)["dA"]
            a = self.transitions.index(from_state)
            b = self.transitions.index(to_state)
            H = np.cumsum(prof[:, a, b])
            return np.where(idx < 0, 0.0, H[np.maximum(idx, 0)])

        return self._by_row(x, Z, -np.inf, value, check=False)

    @keeps_query_shape
    def occupancy_se(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
        variance: str = "aalen",
    ) -> npt.NDArray:
        """
        The standard error of :meth:`occupancy`, which includes the
        uncertainty of the coefficients.

        Parameters
        ----------
        x, Z, state, s, from_state
            As for :meth:`occupancy`.
        variance : ('aalen', 'greenwood'), str, optional
            R ``mstate``'s ``probtrans(..., method=)``: ``'aalen'`` (the
            default, as there) or ``'greenwood'``. Both take the
            covariance of the predicted cumulative hazards of ``msfit``
            and the starting distribution as known. There is no robust
            (infinitesimal-jackknife) variance for this model.

        Examples
        --------
        >>> from surpyval.datasets import load_mgus2
        >>> from surpyval.multistate import MultiStateProportionalHazards
        >>> model = MultiStateProportionalHazards.fit_from_df(
        ...     load_mgus2(spells=True), "x", ["male"], "e", "state",
        ...     tl_col="tl", i_col="id",
        ... )
        >>> model.occupancy_se(240, [1], "death").round(4)
        np.float64(0.016)
        """
        if variance == "robust":
            raise ValueError(
                "There is no robust (infinitesimal-jackknife) variance for "
                "MultiStateProportionalHazards: use variance='aalen' or "
                "'greenwood', which include the coefficients' "
                "uncertainty, or MultiState's robust variance without "
                "covariates."
            )
        check_option("variance", variance, _VARIANCES)
        if self.clock == "reset":
            raise ValueError(
                "With clock='reset' the model is semi-Markov, and the "
                "Aalen-Johansen variance of the occupation probabilities "
                "holds only for a Markov model. The semi-Markov "
                "estimator's limit is derived by Spitoni, Verduijn and "
                "Putter 2012, who propose resampling for its bands; no "
                "variance estimator is offered here. Use "
                "cb(..., method='bootstrap') for confidence bounds on "
                "the occupation probabilities."
            )
        s = self._start(s)
        b = self.transitions.index(state)
        p0 = self._p0(s, from_state)
        x = np.asarray(x, dtype=float)

        def value(z: npt.NDArray, j0: int, idx: npt.NDArray) -> npt.NDArray:
            blocks = self._V(z, s, variance)[:, b]
            var = np.einsum("a,jab,b->j", p0, blocks, p0)
            se = np.sqrt(np.maximum(var, 0.0))
            return np.where(idx < j0, 0.0, se[np.maximum(idx, 0)])

        return self._by_row(x, Z, s, value)

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        variance: str = "aalen",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Pointwise confidence bounds on the predicted state occupation
        probability :meth:`occupancy`.

        Parameters
        ----------
        x, Z, state, s, from_state
            As for :meth:`occupancy`.
        alpha_ci, bound, bound_type
            As for :meth:`MultiState.cb <surpyval.multistate.MultiState.cb>`.
        variance : ('aalen', 'greenwood'), str, optional
            The variance; see :meth:`occupancy_se`.
        method : ('wald', 'bootstrap'), str, optional
            ``'wald'`` (the default): from the standard error
            :meth:`occupancy_se`, on the scale ``bound_type``; on the
            forward clock only. ``'bootstrap'``: the percentile interval
            of the probability over ``n_boot`` refits to resamples of
            the units (those of ``i``, each with all its spells), on
            either clock. Without ``i`` every row is resampled as a
            unit of its own: where a unit has several rows, give ``i``,
            or its rows are split and the bounds come out too narrow.
            The bounds are kept inside [0, 1]; ``bound_type`` and
            ``variance`` are then not used. A likelihood-ratio bound
            (``'lr'``) is refused: the baselines have no likelihood to
            profile.
        n_boot : int, optional
            The number of bootstrap refits. Defaults to 1000.
        random_state : int, numpy Generator or None, optional
            The seed of the resampling. ``None`` draws from numpy's
            global generator.

        Examples
        --------
        >>> from surpyval.datasets import load_mgus2
        >>> from surpyval.multistate import MultiStateProportionalHazards
        >>> model = MultiStateProportionalHazards.fit_from_df(
        ...     load_mgus2(spells=True), "x", ["male"], "e", "state",
        ...     tl_col="tl", i_col="id",
        ... )
        >>> model.cb(240, [1], "death").round(4)
        array([0.8079, 0.8707])
        """
        check_alpha_ci(alpha_ci)
        bound_type = check_bound_args(alpha_ci, bound, bound_type, self)
        # (with clock='reset' only the bootstrap: no variance estimator
        # of the semi-Markov occupation probabilities is offered)
        reset = self.clock == "reset"
        # (None is the default, "wald", which the reset clock refuses: the
        # first value offered would be a bootstrap the caller did not ask
        # for)
        method = check_bound_method(
            self,
            "cb",
            "wald" if method is None else method,
            ("bootstrap",) if reset else _CB_METHODS,
            wald=(
                "with clock='reset' the model is semi-Markov, and the "
                "Aalen-Johansen variance of the occupation probabilities "
                "(Andersen, Borgan, Gill and Keiding 1993) holds only "
                "for a Markov model. The semi-Markov estimator's limit "
                "is derived by Spitoni, Verduijn and Putter 2012, who "
                "propose resampling for its bands; no variance "
                "estimator is offered here",
                "method='bootstrap', which refits the model to resamples "
                "of the units",
            ),
            lr=(
                "its baseline hazards are estimated without a likelihood "
                "to profile",
                "method='bootstrap'"
                + ("" if reset else " or method='wald' (the default)"),
            ),
        )
        x = np.asarray(x, dtype=float)
        p = self.occupancy(x, Z, state, s, from_state)
        from surpyval.utils.warnings import ignoring_warnings

        if method == "bootstrap":
            from surpyval._bootstrap import warn_end_refits
            from surpyval.utils.linalg import percentile_bounds

            draws = self._bootstrap_occupancy(
                x, Z, state, s, from_state, n_boot, random_state
            )
            warn_end_refits(draws, alpha_ci, bound)
            # On the forward clock a refit's probabilities can leave
            # [0, 1] where few are at risk (occupancy warns of it for the
            # fit itself); a bound on a probability does not.
            out = np.clip(percentile_bounds(draws, alpha_ci, bound), 0.0, 1.0)
            nan = np.isnan(p)
            out = np.where(nan[:, None] if out.ndim == 2 else nan, np.nan, out)
        else:
            # occupancy has said where the probabilities can leave [0, 1]
            with ignoring_warnings(UserWarning, message="For the covariates"):
                se = self.occupancy_se(x, Z, state, s, from_state, variance)
            out = probability_bounds(p, se, alpha_ci, bound, bound_type)
        past = x > self.last
        if self.clock == "reset":
            # past the longest time the data follow a unit for
            past = x - self._start(s) > self.last - self.start
        if np.any(past):
            from surpyval.univariate.nonparametric.nonparametric import (
                warn_bounds_past_data,
            )

            warn_bounds_past_data(
                "cb", self.last, np.unique(x[past]), "occupancy"
            )
            out = np.where(
                past if out.ndim == 1 else past[:, None], np.nan, out
            )
        return out

    def _bootstrap_occupancy(
        self,
        x: npt.NDArray,
        Z: Any,
        state: Any,
        s: float | None,
        from_state: Any,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """:meth:`occupancy` at ``x`` of each of ``n_boot`` refits to
        resamples of the units, one refit a row; a refit that fails (a
        transition with no events in its resample) is left out, with one
        warning."""
        from dataclasses import replace

        from surpyval._bootstrap import Resampling, check_n_boot

        d = self._data
        # the start of the prediction is the model's, not a resample's
        start = self._start(s)
        if from_state is None:
            p0 = self._p0(start, None)

        check_n_boot(n_boot)

        def refit(resample: Any) -> Any:
            n_new = resample.counts
            keep = n_new > 0
            data = replace(
                d,
                x=d.x[keep],
                tl=d.tl[keep],
                g=d.g[keep],
                h=d.h[keep],
                n=n_new[keep].astype(d.n.dtype),
                cluster=d.cluster[keep],
            )
            fit = self._fit(
                data,
                self._Z[keep],
                self.covariate_names,
                self.shared,
                self.tie_method,
                self.shared_groups,
                self.baseline_groups,
                self.clock,
            )
            fit.start = self.start
            return fit

        def occupancy(fit: Any) -> npt.NDArray:
            if from_state is None:
                fit._cache[("p0", start)] = p0
            return np.ravel(fit.occupancy(x, Z, state, start, from_state))

        rs = Resampling(
            np.asarray(d.n, dtype=int),
            refit,
            units=d.cluster if d.ids_given else None,
        )
        fits, values = self._refits_of(rs, occupancy, n_boot, random_state)
        fits.warn(
            advice="the bounds are from the refits that succeeded; treat "
            "them as rough, or use more data"
        )
        if not values.size:
            return np.full((1, x.size), np.nan)
        return values

    def _refits_of(
        self, rs: Any, value: Any, n_boot: Any, random_state: Any
    ) -> tuple[Any, npt.NDArray]:
        """The bootstrap's refits and ``value`` of each. The refits are kept
        for a whole number as the seed, so that bounds on other states, at
        other times or levels take them again: the last :data:`_KEPT_SETS`
        sets of them, of :data:`_KEPT_BYTES` in all at most, and none of what
        a refit works out for a prediction. They are taken again only while
        all that they were drawn from is as it was (:meth:`_drawn_from`)."""
        from surpyval._bootstrap import array_bytes, bootstrap_draws, keep_last
        from surpyval.utils.warnings import ignoring_warnings

        whole = isinstance(random_state, (int, np.integer))
        if whole and not isinstance(random_state, bool):
            kept = self.__dict__.setdefault("_boot_refits", {})
            key = (int(n_boot), int(random_state), self._drawn_from())
            fits = kept.get(key)
            if fits is None:
                fits = bootstrap_draws(rs, None, n_boot, random_state)
                keep_last(kept, key, fits, _KEPT_SETS)
                for old in list(kept):
                    held = [one.fits for one in list(kept.values())]
                    if array_bytes(held) <= _KEPT_BYTES:
                        break
                    kept.pop(old, None)

            def alone(fit: Any) -> Any:
                # (with predictions of its own, gone after this one)
                own = copy.copy(fit)
                own._cache = {}
                return value(own)

            try:
                with ignoring_warnings(), np.errstate(all="ignore"):
                    values = [alone(fit) for fit in fits.fits]
                return fits, np.array(values, dtype=float)
            except rs.errors:
                # (a refit without a value is to be left out and counted)
                pass
        fits = bootstrap_draws(rs, value, n_boot, random_state)
        return fits, fits.values

    def _drawn_from(self) -> bytes:
        """A digest of the data and the options that a refit is made from, by
        their values: the arrays can be the user's own, and be changed in
        place after the fit, as an option can be set by hand."""
        import hashlib

        d = self._data
        options = (
            d.ids_given,
            d.n_clusters,
            d.reached,
            tuple(d.tm.states),
            np.asarray(self.shared).tolist(),
            [str(name) for name in self.covariate_names],
            self.tie_method,
            self.clock,
            self.start,
            self.shared_groups,
            self.baseline_groups,
        )
        digest = hashlib.sha256(repr(options).encode())
        for held in (*vars(d).values(), self._Z):
            if isinstance(held, np.ndarray):
                digest.update(repr((held.shape, held.dtype.str)).encode())
                digest.update(np.ascontiguousarray(held).tobytes())
        return digest.digest()

    def __getstate__(self) -> dict:
        """What pickles: everything but the refits kept."""
        state = self.__dict__.copy()
        state.pop("_boot_refits", None)
        return state

    # -- serialisation ------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, JSON-serialisable dict. The data
        (the spells and their covariates) are stored and the model is
        refitted on loading, so it predicts exactly as the original.
        """
        d = self._data
        tm = self.transitions
        out = {
            "model": "MultiStateProportionalHazards",
            "transitions": tm.to_dict(),
            "x": d.x.tolist(),
            "tl": d.tl.tolist(),
            "state": [to_native(tm.states[g]) for g in d.g],
            "e": [None if h < 0 else to_native(tm.states[h]) for h in d.h],
            "n": d.n.tolist(),
            "i": d.cluster.tolist() if d.ids_given else None,
            "Z": self._Z.tolist(),
            "covariate_names": list(self.covariate_names),
            "shared": [int(j) for j in self.shared],
            "tie_method": self.tie_method,
        }
        if self.shared_groups:
            out["shared_groups"] = [
                [int(j), [[int(h) for h in g] for g in groups]]
                for j, groups in sorted(self.shared_groups.items())
            ]
        if self.baseline_groups:
            out["baseline_groups"] = [
                [int(h) for h in g] for g in self.baseline_groups
            ]
        if self.clock != "forward":
            out["clock"] = self.clock
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> MultiStateProportionalHazards:
        """Rebuild the model from :meth:`to_dict`."""
        from surpyval.univariate.competing_risks.labels import (
            label_from_native,
        )

        require_model_tag(
            model_dict,
            "MultiStateProportionalHazards",
            "a multi-state proportional-hazards model",
        )
        tm = TransitionMatrix.from_dict(model_dict["transitions"])
        tl = [-np.inf if v is None else v for v in model_dict["tl"]]
        data = check_spells(
            model_dict["x"],
            [label_from_native(v) for v in model_dict["e"]],
            [label_from_native(v) for v in model_dict["state"]],
            tl,
            model_dict.get("i", model_dict.get("id")),
            model_dict["n"],
            tm,
        )
        Z = np.array(model_dict["Z"], dtype=float).reshape(
            len(model_dict["x"]), -1
        )
        return cls._fit(
            data,
            Z,
            list(model_dict["covariate_names"]),
            tuple(model_dict["shared"]),
            model_dict["tie_method"],
            {
                int(j): tuple(tuple(int(h) for h in g) for g in groups)
                for j, groups in model_dict.get("shared_groups", [])
            },
            tuple(
                tuple(int(h) for h in g)
                for g in model_dict.get("baseline_groups", [])
            ),
            model_dict.get("clock", "forward"),
        )

    def __repr__(self) -> str:
        tm = self.transitions
        lines = [
            "Multi-state proportional-hazards model (a Cox model per "
            "transition)",
            f"States: {list(tm.states)!r}",
            f"Transitions: {', '.join(tm.transition_names())}",
            f"Ties: {self.tie_method}",
        ]
        if self.clock != "forward":
            lines.append(f"Clock: {self.clock}")
        lines.append("Coefficients:")
        for name, value in zip(self.parameter_names, self.params):
            lines.append(f"    {name}: {value:.6g}")
        return "\n".join(lines)


def _warn_over(flagged: list, clock: str = "") -> None:
    """Say where predicted probabilities can leave [0, 1] (on the reset
    clock, where every unit left in a state is taken to leave it)."""
    from surpyval.utils.warnings import caller_stacklevel

    z, first = flagged[0]
    more = f" (and {len(flagged) - 1} other rows)" if len(flagged) > 1 else ""
    if clock:
        what = (
            f"state add up to more than 1 at a time {clock} of {first:g}, "
            "so every unit still in the state then is taken to leave it, "
            "and the predicted probabilities at that time and later are "
            "rough."
        )
    else:
        what = (
            f"state add up to more than 1 at time {first:g} and later, so "
            "the predicted probabilities there can leave [0, 1]."
        )
    warnings.warn(
        f"For the covariates {z}{more}, the predicted hazards of leaving a "
        f"{what} This happens "
        "where few are at risk or the covariates are far from the data's; "
        "predict to an earlier time, or for covariates within the data.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _covariates(Z: Any, size: int) -> tuple[npt.NDArray, list]:
    """``Z`` as an ``(N, p)`` float array and its column names."""
    names = None
    if hasattr(Z, "columns"):
        names = [str(c) for c in Z.columns]
    arr = np.asarray(Z, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] != size:
        raise ValueError(
            f"Z must have one row of covariates per spell ({size}); got "
            f"shape {np.shape(Z)}."
        )
    bad = ~np.isfinite(arr)
    if np.any(bad):
        rows = np.flatnonzero(bad.any(axis=1))
        raise ValueError(
            f"Z has missing or infinite covariates on {rows.size} rows "
            f"(the first is row {int(rows[0])}). A multi-state model "
            "cannot drop a spell without cutting a unit's path through "
            "its states: impute them, or leave out the units they belong "
            "to."
        )
    if names is None:
        names = [f"z{j}" for j in range(arr.shape[1])]
    return arr, names


def _covariate_column(item: Any, names: list) -> int:
    """A covariate named by position or by name, as its column."""
    if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
        if not 0 <= int(item) < len(names):
            raise ValueError(
                f"shared names column {item}, but Z has {len(names)} "
                "column(s)."
            )
        return int(item)
    if item in names:
        return names.index(item)
    raise ValueError(
        f"shared names {item!r}, which is not a covariate; the "
        f"covariates are {names!r}."
    )


def _transition(item: Any, tm: TransitionMatrix) -> int | None:
    """The number of the transition ``item`` names (a ``(from, to)``
    pair, or its name ``"from -> to"``), or None if it names none."""
    if isinstance(item, str):
        names = tm.transition_names()
        return names.index(item) if item in names else None
    if isinstance(item, (tuple, list)) and len(item) == 2:
        try:
            return tm.transition_index(item[0], item[1])
        except (ValueError, TypeError):
            return None
    return None


def _transition_groups(value: Any, tm: TransitionMatrix, arg: str) -> list:
    """Groups of transitions: one group (a sequence of transitions) or
    several (a sequence of such sequences), as tuples of their numbers in
    the order given; no transition in two groups."""
    how = (
        "a list of transitions, each a (from, to) pair such as "
        f"{tm.transitions[0]!r}, or a list of such lists"
    )
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{arg} must be {how}; got {value!r}.")
    items = list(value)
    if not items:
        raise ValueError(f"{arg} is empty: it must be {how}.")
    if all(_transition(item, tm) is not None for item in items):
        raw = [items]
    else:
        raw = []
        for group in items:
            if isinstance(group, (str, bytes)) or not hasattr(
                group, "__iter__"
            ):
                raise ValueError(
                    f"{arg} names {group!r}, which is not a transition; it "
                    f"must be {how}. The transitions are "
                    f"{list(tm.transitions)!r}."
                )
            members = list(group)
            bad = [m for m in members if _transition(m, tm) is None]
            if bad or not members:
                raise ValueError(
                    f"{arg} names {bad[0] if bad else group!r}, which is "
                    f"not a transition; it must be {how}. The transitions "
                    f"are {list(tm.transitions)!r}."
                )
            raw.append(members)
    groups = []
    seen: set = set()
    for members in raw:
        hs: list = []
        for m in members:
            h = _transition(m, tm)
            if h not in hs:
                hs.append(h)
        twice = seen.intersection(hs)
        if twice:
            raise ValueError(
                f"{arg} puts the transition {tm.transitions[min(twice)]!r} "
                "in two groups: give each transition at most one group."
            )
        seen.update(hs)
        groups.append(tuple(hs))
    return groups


def _shared_effects(
    shared: Any, names: list, tm: TransitionMatrix
) -> tuple[tuple, dict]:
    """``shared`` as the covariates shared by every transition and, for
    the others, their groups of transitions with one coefficient each:
    ``(all, {column: ((h, ...), ...)})``."""
    if shared is None:
        return (), {}
    if isinstance(shared, (str, int, np.integer)):
        shared = [shared]
    every: set = set()
    groups: dict = {}
    if isinstance(shared, dict):
        n_trans = tm.n_transitions
        for key, value in shared.items():
            j = _covariate_column(key, names)
            if j in every or j in groups:
                raise ValueError(
                    f"shared names the covariate {names[j]!r} twice (by "
                    "name and by position, say): give it once."
                )
            if value is None or (isinstance(value, str) and value == "all"):
                every.add(j)
                continue
            found = _transition_groups(value, tm, f"shared[{key!r}]")
            found = [tuple(sorted(g)) for g in found if len(g) > 1]
            if len(found) == 1 and len(found[0]) == n_trans:
                every.add(j)
            elif found:
                groups[j] = tuple(sorted(found))
    else:
        for item in shared:
            every.add(_covariate_column(item, names))
    return tuple(sorted(every)), groups


def _baseline_groups(value: Any, tm: TransitionMatrix) -> tuple:
    """``proportional_baselines`` as groups of two or more transitions,
    each group's first transition (in the order given) its reference."""
    if value is None:
        return ()
    groups = _transition_groups(value, tm, "proportional_baselines")
    for g in groups:
        if len(g) < 2:
            raise ValueError(
                "Each group of proportional_baselines needs two or more "
                f"transitions; {[tm.transitions[h] for h in g]!r} has one."
            )
    return tuple(groups)
