r"""Multi-state models on a clock that counts (cycles, months,
inspections): on each count a unit in one of the states moves into
another, or stays, with chances that depend on covariates and on the
count.

The states are recorded on every count, so the likelihood is a product of
one multinomial trial per unit and count at risk, and factors by the state
the unit is in: the moves out of state ``a`` are the competing causes of
leaving it, and each state's factor is the likelihood of
:class:`~surpyval.DiscreteTimeCompetingRisks` on the stays in ``a``, which
fits it. What is here is the structure over the states: the transition
matrices as products over the counts, and what follows from them
(:mod:`surpyval.multistate._counts`).

On the forward clock the chances are functions of the count since the
start and the model is Markov: where a unit goes next depends on the state
it is in and the count, not on how it got there. On the reset clock they
are functions of the counts spent in the state, a semi-Markov model: the
states alone are not a Markov chain, the pairs (state, counts in it) are.
With a constant baseline the two are one model.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.check import bound_as_asked, warn_unsettled
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.multistate import _core
from surpyval.multistate._base import (
    check_bound_args,
    probability_bounds,
    time_fraction_bounds,
)
from surpyval.multistate._counts import (
    Course,
    Moves,
    ever,
    functional,
    occupation,
)
from surpyval.multistate._data import SpellData, check_spells
from surpyval.multistate._entry import multistate_data, other_name
from surpyval.multistate.parametric import (
    _durations,
    _reset_entries,
    _with_carry_on,
)
from surpyval.multistate.regression import _covariates
from surpyval.multistate.transitions import TransitionMatrix
from surpyval.serialisation import (
    BOOL,
    FLOATS,
    INTS,
    LIST,
    TOLIST,
    Codec,
    Field,
)
from surpyval.univariate.competing_risks._assembly import block_diagonal
from surpyval.univariate.competing_risks.regression._discrete_time_engine import (  # noqa: E501
    Design,
    Fit,
    remembered,
)
from surpyval.univariate.competing_risks.regression.discrete_time_causes import (  # noqa: E501
    DiscreteTimeCompetingRisks,
    DiscreteTimeCompetingRisksModel,
    check_link_and_baseline,
)
from surpyval.univariate.discrete_time_parts import (
    BOUND_SIDES,
    CB_METHODS,
    CORNERS,
    CountModelMixin,
    profile_ends,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    combined_maximum,
)
from surpyval.utils.shapes import numeric_array
from surpyval.utils.surpyval_data import (
    accepts_surpyval_data,
    covariates_optional,
)
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    check_alpha_ci,
    check_bound_method,
    check_option,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, collecting_warnings
from surpyval.utils.ways_out import names_its_missing_bounds, who_takes

_CLOCKS = ("forward", "reset")
# The chance of having been in a state on a count nothing is known of its
# moves above which a prediction says so (and has no bounds).
_RELIED = 1e-6
# A share closer to 1 than this is 1 to rounding: it has no logit to
# search a bound on.
_CERTAIN = 1e-13

_PANEL = (
    "This model takes moves recorded on every count: where the states are "
    "seen only at some counts (a panel), the moves between two of them "
    "are not known and its likelihood does not hold. "
    "surpyval.PanelMultiState (PanelMultiStateRegression with "
    "covariates) fits states seen at visits, in continuous time, and "
    + who_takes("range", "states-regression")
)


class _Units:
    """What the case bootstrap of one state's fit draws: the units, each
    with all its stays, and the fit to those of its stays in the state.
    In place of the state's own (each stay a unit)."""

    def __init__(
        self,
        model: DiscreteTimeCompetingRisksModel,
        rows: npt.NDArray,
        n: npt.NDArray,
        units: npt.NDArray | None,
    ) -> None:
        self.model, self.rows = model, rows
        self.n, self.units = n, units

    def __call__(self, on_curve: bool = False) -> Any:
        from surpyval._bootstrap import Resample, Resampling

        def refit(resample: Resample) -> Fit:
            fit = _refit(self.model, resample.counts[self.rows])
            if fit is None:
                raise ValueError("no unit of the resample is in the state")
            return fit

        return Resampling(
            self.n, refit, self.units, multinomial=self.units is None
        )


def _refit(
    model: DiscreteTimeCompetingRisksModel, counts: npt.NDArray
) -> Fit | None:
    """One state's fit to its rows with the counts ``counts``, without
    the coefficients they do not determine; ``None`` with no row left."""
    use = counts > 0
    if not np.any(use):
        return None
    design = Design(
        model.x[use],
        model._cause[use],
        counts[use].astype(float),
        model.tl[use],
        model.Z[use],
        len(model.causes),
        model.baseline,
        within=model._design.kept,
    )
    bs, reached = design.maximise(model.link)
    return Fit(design, model.link, bs, reached)


class _Fits:
    """Every state's fit, ``None`` for a state with no way out (or, in a
    resample, with no unit in it), and what they reached."""

    def __init__(self, fits: list[Fit | None]) -> None:
        self.fits = fits
        known = [f for f in fits if f is not None]
        self.maximum = combined_maximum(f.maximum for f in known)
        #: Whether what has no finite maximum is at its limit: only
        #: transitions not made in the resample, their chance 0.
        self.at_limit = self.maximum == "no finite maximum" and all(
            f.at_limit or f.maximum in PASSED_CHECKS for f in known
        )


class _Asked:
    """What a prediction or a bound is of: the occupation probability of
    ``state`` (``"P"``), the counts spent in it (``"los"``) or the chance
    of having reached it (``"reach"``), after ``N`` counts from ``s`` at
    each covariate row, from the distribution ``p0``."""

    def __init__(
        self,
        kind: str,
        state: int,
        N: npt.NDArray,
        rows: npt.NDArray,
        s: float,
        p0: npt.NDArray,
    ) -> None:
        self.kind, self.state = kind, state
        self.N, self.rows = N, rows
        self.s, self.p0 = s, p0
        #: What each value is a share of.
        self.span = N if kind == "los" else np.ones(N.size)


def _logit(share: float) -> tuple[float, float, float]:
    """The logit of ``share`` with its first two derivatives."""
    d = 1.0 / (share * (1.0 - share))
    value = np.log(share) - np.log1p(-share)
    return float(value), d, (2.0 * share - 1.0) * d * d


_TRANSITIONS = Codec(lambda tm: tm.to_dict(), TransitionMatrix.from_dict)


@refuses_fit_bayes(
    "DiscreteTimeMultiState",
    "no Bayesian target is written for it: its baselines can have a "
    "parameter for every transition and count, a number that grows with "
    "the follow-up, which the Laplace engine has not been checked on",
    "Use ParametricMultiStateRegression.fit_bayes on the counts as times, "
    "where a stay has many of them.",
)
@names_its_missing_bounds
class DiscreteTimeMultiState(CountModelMixin):
    r"""A multi-state model on a clock that counts: on each count a unit
    in state ``a`` moves into a state ``b`` reachable from it, with a
    chance that depends on covariates and on the count, or stays.

    The moves out of each state are one multinomial regression, the model
    of :class:`~surpyval.DiscreteTimeCompetingRisks` with the states
    entered as the causes: with :math:`\eta_{ab} = \alpha_{ab}(k) +
    \beta_{ab}' z`,

    - ``link="cloglog"``, grouped proportional hazards: a coefficient is
      the log hazard ratio of the move in a continuous life seen in whole
      counts;
    - ``link="logit"``, the baseline-category logit: a coefficient is the
      log of the factor on the odds of the move against staying.

    Each transition has a free (the default), constant or log-linear
    baseline of its own, on the count since the start
    (``clock="forward"``: the model is Markov) or the count since the
    state was entered (``clock="reset"``: semi-Markov, Markov only in the
    state and the counts spent in it together). With a constant baseline
    the clocks give one model. States may be returned to on either clock.

    One origin with absorbing destinations is
    :class:`~surpyval.DiscreteTimeCompetingRisks`, and without covariates
    a free baseline on the forward clock gives the Aalen-Johansen
    estimate of :class:`~surpyval.multistate.MultiState`.

    The states must be recorded on every count: states seen only at some
    counts are for :class:`~surpyval.multistate.PanelMultiState`.

    Call the class method ``DiscreteTimeMultiState.fit`` (or
    ``fit_from_df``); it returns a fitted instance.

    Attributes
    ----------
    transitions : TransitionMatrix
        The states and the allowed transitions.
    models : dict
        For each state with a way out, the
        :class:`~surpyval.DiscreteTimeCompetingRisksModel` of the moves
        out of it, its causes the states entered. (Its bootstrap bounds
        draw the units of this model, each with all its stays.)
    link, baseline, clock : str
        As fitted.
    covariate_names : list
        The covariates' names (``z0``, ``z1``, ... unless named).
    betas : numpy.ndarray
        Each transition's coefficients, one row per transition (in the
        order of ``transitions.transitions``) and one column per
        covariate; ``nan`` for an aliased one.
    aliased : numpy.ndarray
        The covariate columns whose coefficient the data do not determine
        for some transition.
    maximum : str
        The worst of the states' fits (:attr:`models`): ``"verified"``
        where each is proven to be the maximum of its likelihood, whose
        product the model's is.
    maximum_gap : float or None
        The most the log-likelihood can be below its maximum; ``None``
        where there is no proof.
    start, last : float
        The earliest entry, the default start ``s`` of a prediction, and
        the last count a unit was seen on.

    Examples
    --------
    Machines looked at every month: working, degraded or failed; a
    degraded one may be put right. ``hot`` marks those run hot.

    >>> from surpyval.multistate import DiscreteTimeMultiState
    >>> model = DiscreteTimeMultiState.fit(
    ...     x=[3, 5, 7, 4, 6, 2, 8, 5, 9, 1, 4, 6, 8, 3, 7],
    ...     Z=[0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1],
    ...     e=["degraded", "working", "failed", "degraded", "failed",
    ...        "degraded", None, "failed", None, "degraded", "working",
    ...        "degraded", "failed", "failed", None],
    ...     state=["working", "degraded", "working", "working", "degraded",
    ...            "working", "degraded", "working", "working", "working",
    ...            "degraded", "working", "degraded", "working", "working"],
    ...     tl=[0, 3, 5, 0, 4, 0, 2, 0, 0, 0, 1, 4, 6, 0, 0],
    ...     i=[1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 7, 8],
    ...     baseline="constant",
    ... )
    >>> model.transitions.transition_names()  # doctest: +NORMALIZE_WHITESPACE
    ['degraded -> failed', 'degraded -> working', 'working -> degraded',
     'working -> failed']
    >>> model.transition_probabilities(6, [1]).round(3)
    array([[0.41 , 0.42 , 0.17 ],
           [0.   , 1.   , 0.   ],
           [0.375, 0.375, 0.251]])
    """

    transitions: TransitionMatrix
    models: dict

    def __init__(
        self,
        data: SpellData,
        Z: npt.NDArray,
        names: list,
        link: str,
        baseline: str,
        clock: str,
        models: dict[int, DiscreteTimeCompetingRisksModel],
    ) -> None:
        tm = data.tm
        self.transitions = tm
        self.link, self.baseline, self.clock = link, baseline, clock
        self.covariate_names = list(names)
        self.columns = [str(c) for c in names]
        self.Z = np.asarray(Z, dtype=float).reshape(data.x.size, -1)
        self._data = data
        self.start = float(np.min(data.tl))
        self.last = float(np.max(data.x))
        self._markov = clock == "forward" or baseline == "constant"
        # The states with a way out, and where each one's parameters are:
        # the reported ones, and the fit's own.
        self._from = sorted(models)
        self._subs = models
        self.models = {tm.states[a]: models[a] for a in self._from}
        self.params = np.concatenate(
            [models[a].params for a in self._from]
        ).astype(float)
        self.parameter_names = [
            f"{tm.states[a]} -> {name}"
            for a in self._from
            for name in models[a].parameter_names
        ]
        K, p = tm.n_states, self.Z.shape[1]
        self._into: list[list[int]] = [[] for _ in range(K)]
        self._at = [slice(0, 0)] * K
        self._reported = [slice(0, 0)] * K
        fits: list[Fit | None] = [None] * K
        self.betas = np.full((tm.n_transitions, p), np.nan)
        end = own = 0
        units = data.cluster if data.ids_given else None
        n = data.n.astype(int)
        for a in self._from:
            sub = models[a]
            fits[a] = sub._curve
            self._into[a] = [tm.index(b) for b in sub.causes]
            self._at[a] = slice(end, end + sub._design.size)
            end += sub._design.size
            self._reported[a] = slice(own, own + sub.params.size)
            own += sub.params.size
            for b, row in zip(self._into[a], sub.beta):
                self.betas[tm.matrix[a, b]] = row
            setattr(
                sub,
                "_resampling",
                _Units(sub, np.flatnonzero(data.g == a), n, units),
            )
        self._fits = _Fits(fits)
        self._size = end
        self._bs = np.concatenate([models[a]._bs for a in self._from])
        self._cov_s = block_diagonal([models[a]._cov_s for a in self._from])
        self.aliased = np.flatnonzero(np.isnan(self.betas).any(axis=0))
        self.maximum = combined_maximum(m.maximum for m in models.values())
        gaps = [m.maximum_gap for m in models.values()]
        self.maximum_gap = (
            None
            if None in gaps
            else float(np.sum(np.array(gaps, dtype=float)))
        )
        self._log_likelihood = float(
            sum(models[a].log_likelihood for a in self._from)
        )
        # (what the information criteria take of a design)
        self._design = SimpleNamespace(
            trials=float(sum(models[a]._design.trials for a in self._from))
        )
        self._cache: dict = {}

    # -- fitting ------------------------------------------------------------

    @classmethod
    @takes_unit
    @other_name("s", "state")
    @multistate_data
    @accepts_surpyval_data
    @covariates_optional
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: Any,
        e: npt.ArrayLike,
        state: npt.ArrayLike,
        tl: npt.ArrayLike | float | None = None,
        i: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        transitions: Any = None,
        link: str = "cloglog",
        baseline: str = "free",
        clock: str = "forward",
        carry_on: npt.ArrayLike | None = None,
    ) -> DiscreteTimeMultiState:
        """
        Fit the chances of every move to stays in states counted in whole
        units.

        Parameters
        ----------
        x : array_like
            The count each stay in a state ended on (or, censored, the
            last count the unit was seen to stay through). Whole numbers.
        Z : array_like, DataFrame or None
            The covariates, one row per stay. A covariate that changes is
            given by a stay split into rows at the change (each but the
            last censored). Missing values are refused: dropping a stay
            would cut a unit's path. ``None`` fits the baselines alone.
        e : array_like
            The state the unit moved into on count ``x``; missing
            (``None`` or ``NaN``) where it was still in its state
            (censored).
        state : array_like
            The state the unit was in (``s`` is another name for it).
        tl : array_like, optional
            The count the stay began on (or the unit came under
            observation after, in any state): it is at risk on the counts
            ``tl + 1`` to ``x``. 0 by default.
        i : array_like, optional
            The unit of each row: needed for the bootstrap to draw units
            with all their stays, and to check that each path is whole.
        n : array_like, optional
            The number of identical units in each row, 1 by default.
        transitions : TransitionMatrix or iterable of (from, to), optional
            The allowed transitions; those seen in the data by default.
            One never seen is refused (its chance has no estimate but 0):
            leave it out, and it is taken as never made.
        link : ('cloglog', 'logit'), str, optional
            Grouped proportional hazards (the default) or the
            baseline-category logit.
        baseline : ('free', 'constant', 'log'), str, optional
            Each transition's baseline: a value on each count it was made
            on (the default; its chance is 0 on the others), one for every
            count, or ``alpha + gamma log k``.
        clock : ('forward', 'reset'), str, optional
            What the count ``k`` of the baselines is: that since the start
            (the default; a Markov model), or that since the state was
            entered (semi-Markov). On the reset clock a row is read as a
            stay that began at its ``tl``, unless marked in ``carry_on``.
        carry_on : array_like of bool, optional
            On the reset clock, the rows that carry on their unit's stay
            from the row before (a stay split into rows, where a covariate
            changes): their count in the state runs on.

        Returns
        -------
        DiscreteTimeMultiState
            The fitted model.

        Raises
        ------
        ValueError
            Where the states were not recorded on every count (a unit
            that moved unseen, or an ``x`` of two columns), naming
            :class:`~surpyval.multistate.PanelMultiState`; and where the
            likelihood has no finite maximum, naming the transitions.

        Notes
        -----
        A coefficient the data do not determine is aliased, ``nan``, with
        one warning naming the transitions: it can be so for one and not
        for another. The effects are each transition's own (none is shared
        between transitions).

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ... )
        >>> model.occupancy([2, 4, 6], None, "ill").round(4)
        array([0.2, 0.4, 0. ])
        """
        check_link_and_baseline(link, baseline)
        check_option("clock", clock, _CLOCKS)
        if numeric_array(x, "x").ndim == 2:
            raise ValueError(
                "'x' has two columns, a move known only to lie between two "
                "counts. " + _PANEL
            )
        data = _count_data(
            check_spells(x, e, state, tl, i, n, transitions), clock, carry_on
        )
        rows = np.zeros((data.x.size, 0)) if Z is None else Z
        Z_arr, names = _covariates(rows, data.x.size)
        return cls._fit(data, Z_arr, names, link, baseline, clock)

    @classmethod
    def _fit(
        cls,
        data: SpellData,
        Z: npt.NDArray,
        names: list,
        link: str,
        baseline: str,
        clock: str,
    ) -> DiscreteTimeMultiState:
        tm = data.tm
        made = np.zeros(tm.n_transitions)
        moved = data.h >= 0
        np.add.at(made, tm.matrix[data.g[moved], data.h[moved]], data.n[moved])
        if np.any(made == 0):
            none = [tm.transitions[h] for h in np.flatnonzero(made == 0)]
            raise NoFiniteMaximumError(
                f"The transitions {none!r} have no events, so their chance "
                "on every count is estimated as 0, the edge of its range, "
                "with no coefficient to estimate: leave them out of "
                "'transitions' (they are then taken as never made)."
            )
        table = None
        if names:
            import pandas as pd

            table = pd.DataFrame(Z, columns=[str(c) for c in names])
        x, tl = _clock_rows(data, clock)
        models = {}
        for a in sorted(set(tm.from_index().tolist())):
            rows = np.flatnonzero(data.g == a)
            into = np.empty(rows.size, dtype=object)
            into[:] = [tm.states[h] if h >= 0 else None for h in data.h[rows]]
            said = (
                f"The moves out of state {tm.states[a]!r} (a cause is a "
                "state moved into): "
            )
            with collecting_warnings() as caught:
                try:
                    models[a] = DiscreteTimeCompetingRisks.fit(
                        x[rows],
                        None if table is None else table.iloc[rows],
                        into,
                        n=data.n[rows],
                        tl=tl[rows],
                        link=link,
                        baseline=baseline,
                    )
                except ValueError as err:
                    text = str(err).replace(
                        "surpyval.CompetingRisks gives the incidences",
                        "surpyval.MultiState gives the probabilities",
                    )
                    raise type(err)(said + text) from err
            for w in caught:
                if not str(w.message).startswith("Covariate column(s)"):
                    warnings.warn(
                        said + str(w.message),
                        w.category,
                        stacklevel=caller_stacklevel(),
                    )
        out = cls(data, Z, names, link, baseline, clock, models)
        out._warn_aliased()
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
        link: str = "cloglog",
        baseline: str = "free",
        clock: str = "forward",
        carry_on_col: str | None = None,
    ) -> DiscreteTimeMultiState:
        """
        Fit the model to a DataFrame of stays, one row each; ``Z_cols``
        names the covariate columns (``None`` for the baselines alone),
        and the other arguments are those of :meth:`fit` (``s_col`` is
        another name for ``state_col``).

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.multistate import DiscreteTimeMultiState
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
        >>> model = DiscreteTimeMultiState.fit_from_df(
        ...     df, "stop", None, "to", "state", tl_col="start",
        ...     i_col="unit", baseline="constant",
        ... )
        >>> model.parameter_names  # doctest: +NORMALIZE_WHITESPACE
        ['healthy -> dead: alpha', 'healthy -> ill: alpha',
         'ill -> dead: alpha']
        """
        from surpyval.utils.dataframe import as_pandas, frame_column

        df = as_pandas(df)

        def col(name: str | None, arg: str) -> Any:
            return None if name is None else frame_column(df, name, arg)

        Z = None
        if Z_cols is not None:
            import pandas as pd

            cols = [Z_cols] if isinstance(Z_cols, str) else list(Z_cols)
            Z = pd.DataFrame(
                {str(c): np.asarray(col(c, "Z_cols")) for c in cols}
            )
        return cls.fit(
            col(x_col, "x_col"),
            Z,
            col(e_col, "e_col"),
            col(state_col, "state_col"),
            tl=col(tl_col, "tl_col"),
            i=col(i_col, "i_col"),
            n=col(n_col, "n_col"),
            transitions=transitions,
            link=link,
            baseline=baseline,
            clock=clock,
            carry_on=col(carry_on_col, "carry_on_col"),
        )

    def _warn_aliased(self) -> None:
        """The one warning of the coefficients the data do not determine,
        naming the transitions where it is not all of them."""
        names = self.transitions.transition_names()
        said = []
        for j in self.aliased:
            gone = np.flatnonzero(np.isnan(self.betas[:, j]))
            text = str(j)
            if self.columns[j] != f"z{j}":
                text += f" ({self.columns[j]!r})"
            if gone.size < len(names):
                text += f" (for {', '.join(names[h] for h in gone)})"
            said.append(text)
        if said:
            warnings.warn(
                f"Covariate column(s) {', '.join(said)} of Z cannot be "
                "estimated: each is constant or a combination of the "
                "others over the units at risk where the moves were made. "
                "Their coefficients are aliased -- reported as nan, as R "
                "reports NA -- and the model is fitted without them (a "
                "prediction takes them as 0).",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )

    # -- the parameters -----------------------------------------------------

    @property
    def states(self) -> tuple:
        """The states, in order."""
        return self.transitions.states

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of :attr:`params`: for each state, the inverse of
        the Fisher information of the moves out of it (over all of them
        together), and zeros between states, whose likelihoods are
        separate factors; ``nan`` rows and columns for an aliased
        coefficient.
        """
        out = block_diagonal([self._subs[a].covariance() for a in self._from])
        lost = np.isnan(self.params)
        out[lost] = out[:, lost] = np.nan
        return out

    def _k(self) -> int:
        return self._size

    def _aliased_parameters(self) -> list[str]:
        """The names of the aliased coefficients (for ``param_cb``)."""
        return [
            name
            for name, value in zip(self.parameter_names, self.params)
            if np.isnan(value)
        ]

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str | int,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Confidence bounds on one parameter, named as in
        :attr:`parameter_names` (or its index): ``"wald"``, ``"lr"`` (the
        profile likelihood's, over the parameters of every move out of
        the state; the other states' are in factors of their own),
        ``"bootstrap"`` or ``"bca"`` (the percentile and BCa bounds of
        refits to the units drawn with replacement, each with all its
        stays). ``nan`` for an aliased coefficient.

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ...     baseline="constant",
        ... )
        >>> model.param_cb("healthy -> ill: alpha", method="lr").round(4)
        array([-4.1431, -1.2193])
        """
        names = self.parameter_names
        if isinstance(name, (int, np.integer)) and not isinstance(name, bool):
            r = int(name)
            if not 0 <= r < len(names):
                raise ValueError(
                    f"name must be one of {names} or an index below "
                    f"{len(names)}, got {name!r}."
                )
        elif name in names:
            r = names.index(name)
        else:
            raise ValueError(f"name must be one of {names}, got {name!r}.")
        check_alpha_ci(alpha_ci)
        if bound not in BOUND_SIDES:
            raise ValueError(
                f"bound must be one of {BOUND_SIDES}, got {bound!r}."
            )
        method = check_bound_method(self, "param_cb", method, CB_METHODS)
        warn_past_tested(alpha_ci, method)
        for a in self._from:
            if r < self._reported[a].stop:
                break
        return self._subs[a]._param_bound(
            r - self._reported[a].start,
            names[r],
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    # -- the start of a prediction ------------------------------------------

    def _start(self, s: float | None) -> float:
        if s is None:
            return self.start
        out = float(s)
        if not (np.isfinite(out) and out >= 0 and out == np.floor(out)):
            raise ValueError(
                "'s', the count a prediction starts after, must be a whole "
                f"number of 0 or more; got {s!r}."
            )
        return out

    def _p0(self, s: float, from_state: Any) -> npt.NDArray:
        """The distribution of the states at ``s``."""
        tm = self.transitions
        if from_state is not None:
            p0 = np.zeros(tm.n_states)
            p0[tm.index(from_state)] = 1.0
            return p0
        if not self._markov and s != self.start:
            raise ValueError(
                "With clock='reset' a prediction from a start 's' other "
                f"than the earliest entry ({self.start:g}) needs "
                "'from_state': the units under observation at s have been "
                "in their states for different counts, and a prediction "
                "takes each to have just entered its state at s. Give the "
                "state entered at s as from_state."
            )
        if s not in self._cache:
            # (at the default start, the units at risk on the first count
            # with a move, as MultiState takes them)
            data = self._data
            first = None
            if s == self.start:
                first = float(np.min(data.x[data.h >= 0]))
            self._cache[s] = _core.at_risk_distribution(data, s, first)[0]
        return self._cache[s]

    # -- the chances of moving ----------------------------------------------

    def _course(self, s: float, N: float) -> tuple[npt.NDArray, Course]:
        """The counts the chances of moving are needed on for ``N``
        counts from ``s``, and how the chain reads them."""
        N = int(N)
        if self.baseline == "constant":
            return np.ones(1), Course(np.zeros(N, dtype=int), True)
        first = s if self.clock == "forward" else 0.0
        return (
            first + np.arange(1.0, N + 1.0),
            Course(np.arange(N), self.clock == "forward"),
        )

    def _moves(
        self,
        fits: list,
        counts: npt.NDArray,
        row: npt.NDArray,
        slopes: bool = False,
        reach: int | None = None,
    ) -> Moves:
        out = Moves(
            fits, self._into, self._at, self._size, counts, row, slopes
        )
        if reach is not None:
            out.absorbing(reach)
        return out

    def _unseen(
        self, counts: npt.NDArray, reach: int | None = None
    ) -> npt.NDArray:
        """``(K, counts)``: whether a free baseline knows nothing of the
        moves out of each state on each count, as no unit was at risk of
        them."""
        out = np.zeros((self.transitions.n_states, counts.size), dtype=bool)
        if self.baseline != "free":
            return out
        if "seen" not in self._cache:
            seen = {}
            for a in self._from:
                sub = self._subs[a]
                change = np.zeros(int(sub.x.max()) + 2)
                np.add.at(change, sub.tl.astype(int) + 1, 1.0)
                np.add.at(change, sub.x.astype(int) + 1, -1.0)
                seen[a] = np.cumsum(change) > 0
            self._cache["seen"] = seen
        for a, known in self._cache["seen"].items():
            if a != reach:
                k = np.minimum(counts, known.size - 1).astype(int)
                out[a] = ~known[k]
        return out

    # -- predictions --------------------------------------------------------

    def _asked(
        self, kind: str, x: Any, Z: Any, state: Any, s: Any, from_state: Any
    ) -> tuple[_Asked, Callable]:
        """The question of a call, and a function giving its answers the
        query's shape."""
        start = self._start(s)
        b = self.transitions.index(state)
        p0 = self._p0(start, from_state)
        xs, rows, shaped = self._query_rows(x, Z)
        with np.errstate(invalid="ignore"):
            N = np.floor(xs) - start
        bad = np.isnan(N) | (N < 0) | ~np.all(np.isfinite(rows), axis=1)
        N = np.where(bad, np.nan, N)
        if np.any(np.isposinf(N)) and (
            kind != "reach" or self.baseline != "constant"
        ):
            raise ValueError(
                "x has an infinite count: "
                + (
                    "a state's occupation and the counts spent in it are "
                    "given at finite counts. For the chance of ever being "
                    "in it use probability_of_reaching(np.inf, ...), with "
                    "baseline='constant'."
                    if kind != "reach"
                    else (
                        "the free baseline says nothing after count "
                        f"{self.last:g}, the last seen. Ask at that count, "
                        "or fit baseline='constant'."
                        if self.baseline == "free"
                        else "a log baseline's chances change on every "
                        "count without end, and their limit is not worked "
                        "out. Ask at a finite count."
                    )
                )
            )
        return _Asked(kind, b, N, rows, start, p0), shaped

    def _values(
        self, fits: list, ask: _Asked, lost: npt.NDArray | None = None
    ) -> npt.NDArray:
        """The answers of ``ask`` from the states' fits ``fits``; into
        ``lost``, the chance each relies on of having been in a state on
        a count nothing is known of its moves."""
        out = np.full(ask.N.size, np.nan)
        good = np.flatnonzero(~np.isnan(ask.N))
        if good.size == 0:
            return out
        reach = ask.state if ask.kind == "reach" else None
        rows, inverse = np.unique(ask.rows[good], axis=0, return_inverse=True)
        inverse = inverse.ravel()
        for r in range(rows.shape[0]):
            here = good[inverse == r]
            N = ask.N[here]
            finite = np.isfinite(N)
            if not np.all(finite):
                moves = self._moves(fits, np.ones(1), rows[r], reach=reach)
                out[here[~finite]] = ever(moves, ask.p0, ask.state)[0]
                here, N = here[finite], N[finite]
            if here.size == 0:
                continue
            at = N.astype(int)
            counts, course = self._course(ask.s, float(at.max()))
            moves = self._moves(fits, counts, rows[r], reach=reach)
            unseen = None if lost is None else self._unseen(counts, reach)
            P, gone = occupation(moves, course, ask.p0[None, :], unseen)
            values = P[:, 0, ask.state]
            if ask.kind == "los":
                values = np.r_[0.0, np.cumsum(values)[:-1]]
                gone = np.vstack([gone[:1], gone[:-1]])
            out[here] = values[at]
            if lost is not None:
                lost[here] = gone[at, 0]
        return out

    def _estimate(self, ask: _Asked, bounds: bool = False) -> tuple:
        """The answers from the fit, and which of them rely on a count
        nothing is known of (a free baseline takes no moves there, as the
        Aalen-Johansen estimate does), said in one warning."""
        lost = np.zeros(ask.N.size)
        value = self._values(self._fits.fits, ask, lost)
        relied = lost > _RELIED
        if np.any(relied):
            first = float(np.min(ask.N[relied])) + ask.s
            warnings.warn(
                f"{int(relied.sum())} of the {relied.size} predictions "
                f"(from count {first:g}) give a chance of up to "
                f"{float(lost.max()):.2g} to a state on a count where no "
                "unit was at risk of leaving it, of which a free baseline "
                "says nothing: no move is made there, as in the "
                "Aalen-Johansen estimate"
                + (", and their bounds are nan" if bounds else "")
                + ". Ask at an earlier count, or fit baseline='constant' or "
                "'log'.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return value, relied

    def transition_probabilities(
        self, x: npt.ArrayLike, Z: npt.ArrayLike, s: float | None = None
    ) -> npt.NDArray:
        """
        The transition probability matrices :math:`P(s, x \\mid z)` at the
        counts ``x`` for one covariate row ``Z`` (``None`` without
        covariates): element ``[..., a, b]`` is the probability of being
        in state ``b`` after count ``x`` for a unit in state ``a`` after
        count ``s`` (with ``clock="reset"``, one that has just entered
        ``a`` on it). On the forward clock it is the product of the
        matrices of one count each. Every row sums to 1.

        With a free baseline a state no unit was at risk of leaving on a
        count is not left on it, as in the Aalen-Johansen estimate (a
        row can hold an ill unit still at count 1, if none was ill then).
        ``occupancy`` warns where its answer relies on such a count.

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ... )
        >>> model.states
        ('dead', 'healthy', 'ill')
        >>> model.transition_probabilities(6, None).round(4)
        array([[1. , 0. , 0. ],
               [0.8, 0.2, 0. ],
               [1. , 0. , 0. ]])
        """
        start = self._start(s)
        xs = np.asarray(x, dtype=float)
        _, rows, _ = self._query_rows(np.zeros(1), Z)
        if rows.shape[0] != 1:
            raise ValueError(
                f"Z must be one row of {self.Z.shape[1]} covariate(s); got "
                f"{rows.shape[0]} rows."
            )
        flat = xs.ravel()
        if np.any(np.isposinf(flat)):
            raise ValueError(
                "x has an infinite count: a transition matrix is given at "
                "finite counts."
            )
        K = self.transitions.n_states
        out = np.full((flat.size, K, K), np.nan)
        with np.errstate(invalid="ignore"):
            N = np.floor(flat) - start
            ok = np.flatnonzero(N >= 0)
        if ok.size and np.all(np.isfinite(rows)):
            at = N[ok].astype(int)
            counts, course = self._course(start, float(at.max()))
            moves = self._moves(self._fits.fits, counts, rows[0])
            out[ok] = occupation(moves, course, np.eye(K))[0][at]
        return out.reshape(xs.shape + (K, K))

    def occupancy(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> Any:
        """
        The state occupation probability: the probability of being in
        ``state`` after count ``x`` for a unit with covariates ``Z``.

        Parameters
        ----------
        x : array_like
            The counts; between whole ones the value at the count below.
        Z : array_like
            The covariates: one row for every count, or one row per count
            (``None`` without covariates).
        state : any
            The state.
        s : float, optional
            The count the prediction starts after, the earliest entry by
            default.
        from_state : any, optional
            The unit's state at ``s``; by default the states of the units
            under observation then, in proportion (taken as known by the
            bounds). With ``clock="reset"`` the unit is taken to have just
            entered its state, and a start other than the earliest entry
            needs ``from_state``.

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ...     baseline="constant",
        ... )
        >>> model.occupancy([1, 6, 24], None, "dead").round(4)
        array([0.087 , 0.4967, 0.9715])
        """
        ask, shaped = self._asked("P", x, Z, state, s, from_state)
        return shaped(self._estimate(ask)[0])

    def length_of_stay(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> Any:
        """
        The expected counts spent in ``state`` between ``s`` and ``x``:
        the sum of :meth:`occupancy` over the counts ``s`` to ``x - 1``, a
        unit in a state after count ``k`` spending the next in it. Over
        the states they sum to ``x - s``.

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ...     baseline="constant",
        ... )
        >>> model.length_of_stay(12, None, "healthy").round(4)
        np.float64(5.1693)
        """
        ask, shaped = self._asked("los", x, Z, state, s, from_state)
        return shaped(self._estimate(ask)[0])

    def probability_of_reaching(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> Any:
        """
        The probability of having been in ``state`` by count ``x``
        (whether or not it was left again), 1 for a unit that starts in
        it. For an absorbing state it is :meth:`occupancy`. With
        ``baseline="constant"``, ``x=np.inf`` gives the probability of
        ever reaching it; a free baseline says nothing after the last
        count seen, and a log baseline's limit is not worked out, so they
        refuse it.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ...     baseline="constant",
        ... )
        >>> model.probability_of_reaching([6, np.inf], None, "ill").round(4)
        array([0.3411, 0.5   ])
        """
        ask, shaped = self._asked("reach", x, Z, state, s, from_state)
        return shaped(self._estimate(ask)[0])

    def hazard(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        from_state: Any,
        to_state: Any,
    ) -> Any:
        """
        The chance that a unit in ``from_state`` moves into ``to_state``
        on count ``x`` (with ``clock="reset"``, on the ``x``-th count
        spent in ``from_state``): 0 off the whole counts, and with a free
        baseline 0 on a count the move was not made on. On the forward
        clock it is ``occupancy(x, Z, to_state, s=x - 1,
        from_state=from_state)``, which :meth:`cb` bounds.

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ... )
        >>> model.hazard([2, 3, 4], None, "healthy", "ill")
        array([0.2 , 0.25, 0.  ])
        """
        tm = self.transitions
        # (refuses a pair that is not a transition)
        tm.transition_index(from_state, to_state)
        return self._subs[tm.index(from_state)].hf(x, Z, to_state)

    def cumulative_hazard(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        from_state: Any,
        to_state: Any,
    ) -> Any:
        """
        The sum of :meth:`hazard` over the counts to ``x``, the
        Nelson-Aalen form of the cumulative hazard
        (:meth:`MultiState.cumulative_hazard
        <surpyval.multistate.MultiState.cumulative_hazard>`'s, to which
        it is equal without covariates and with a free baseline).

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ... )
        >>> model.cumulative_hazard([2, 3, 4], None, "healthy", "ill")
        array([0.2 , 0.45, 0.45])
        """
        tm = self.transitions
        tm.transition_index(from_state, to_state)
        sub = self._subs[tm.index(from_state)]
        xs, rows, shaped = self._query_rows(x, Z)
        k = np.floor(xs)
        if self.baseline == "free":
            k = np.where(np.isnan(k), k, np.minimum(k, sub.x.max()))
        elif np.any(np.isposinf(k)):
            raise ValueError(
                "x has an infinite count: ask for the cumulative hazard at "
                "a finite one."
            )
        out = np.full(k.size, np.nan)
        good = ~np.isnan(k) & np.all(np.isfinite(rows), axis=1)
        uniq, inverse = np.unique(rows[good], axis=0, return_inverse=True)
        for r in range(uniq.shape[0]):
            here = np.flatnonzero(good)[inverse.ravel() == r]
            at = np.maximum(k[here], 0.0).astype(int)
            counts = np.arange(1.0, at.max() + 1.0)
            row = None if self.Z.shape[1] == 0 else uniq[r][None, :]
            each = (
                np.ravel(sub.hf(counts, row, to_state))
                if counts.size
                else counts
            )
            out[here] = np.r_[0.0, np.cumsum(each)][at]
        return shaped(out)

    # -- the bounds ---------------------------------------------------------

    def _functional(
        self, ask: _Asked, i: int, fits: list, hessian: bool = False
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """The ``i``-th answer of ``ask`` from ``fits``, with its gradient
        and Hessian in the fits' own coefficients."""
        reach = ask.state if ask.kind == "reach" else None
        N = float(ask.N[i])
        if np.isposinf(N):
            moves = self._moves(fits, np.ones(1), ask.rows[i], True, reach)
            return ever(moves, ask.p0, ask.state, hessian)
        counts, course = self._course(ask.s, N)
        moves = self._moves(fits, counts, ask.rows[i], True, reach)
        return functional(
            moves, course, ask.p0, ask.state, ask.kind == "los", hessian
        )

    def _slopes(self, ask: _Asked) -> npt.NDArray:
        """The gradient of each answer (0 for a missing one)."""
        out = np.zeros((ask.N.size, self._size))
        known = np.flatnonzero(~np.isnan(ask.N))
        if known.size == 0:
            return out
        keys = np.column_stack([ask.N[known], ask.rows[known]])
        _, first, inverse = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        each = np.array(
            [
                self._functional(ask, int(known[j]), self._fits.fits)[1]
                for j in first
            ]
        )
        out[known] = each[inverse.ravel()]
        return out

    def _se(self, ask: _Asked, slopes: npt.NDArray) -> npt.NDArray:
        var = np.einsum("ij,jk,ik->i", slopes, self._cov_s, slopes)
        se = np.sqrt(np.maximum(var, 0.0))
        return np.where(np.isnan(ask.N), np.nan, se)

    def _standard_error(self, kind: str, *query: Any) -> Any:
        ask, shaped = self._asked(kind, *query)
        relied = self._estimate(ask, bounds=True)[1]
        se = self._se(ask, self._slopes(ask))
        return shaped(np.where(relied, np.nan, se))

    def occupancy_se(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> Any:
        """The standard error of :meth:`occupancy`, by the delta method
        over every transition's parameters with the exact gradient (the
        starting distribution taken as known)."""
        return self._standard_error("P", x, Z, state, s, from_state)

    def length_of_stay_se(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> Any:
        """The standard error of :meth:`length_of_stay`, as
        :meth:`occupancy_se`."""
        return self._standard_error("los", x, Z, state, s, from_state)

    def probability_of_reaching_se(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
    ) -> Any:
        """The standard error of :meth:`probability_of_reaching`, as
        :meth:`occupancy_se`."""
        return self._standard_error("reach", x, Z, state, s, from_state)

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
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Pointwise confidence bounds on the state occupation probability
        :meth:`occupancy`, and so on any element of the transition matrix
        (``from_state`` the row, ``state`` the column) and on the chance
        of a move on one count (:meth:`hazard`).

        Parameters
        ----------
        x, Z, state, s, from_state
            As for :meth:`occupancy`. The starting distribution is taken
            as known.
        alpha_ci : float, optional
            The bounds' total tail probability, 0.05 by default.
        bound : ('two-sided', 'lower', 'upper'), str, optional
            Two-sided bounds have a last axis ``[lower, upper]``.
        bound_type : ('log-log', 'plain'), str, optional
            The scale of the Wald bound, as for :meth:`MultiState.cb
            <surpyval.multistate.MultiState.cb>`.
        method : str, optional
            ``'wald'`` (the default): from :meth:`occupancy_se`.
            ``'lr'``: the likelihood-ratio bounds, the lowest and highest
            values at which the likelihood, maximised over every
            transition's parameters with the probability held, is
            :math:`z^2/2` below its maximum. A probability is not monotone
            in the parameters, so each side is searched from several
            corners of the region too, and one not confirmed warns.
            ``'bootstrap'`` and ``'bca'``: the percentile and BCa bounds
            of refits to the units drawn with replacement, each with all
            its stays (without ``i`` every row is a unit). A transition
            not made in a resample is at its limit there, never made.
            With a free baseline, a probability that relies on a count on
            which no unit was at risk of a move (see
            :meth:`transition_probabilities`) has no bound of any kind:
            ``nan``, with a warning.
        n_boot : int, optional
            The number of bootstrap refits. Defaults to 1000.
        random_state : int, numpy Generator or None, optional
            The seed of the resampling.

        Notes
        -----
        With a free baseline a value that relies on a count nothing is
        known of has ``nan`` bounds, with a warning (see
        :meth:`transition_probabilities`).

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ...     baseline="constant",
        ... )
        >>> model.cb(6, None, "dead").round(4)
        array([0.1174, 0.7956])
        >>> model.cb(6, None, "dead", method="lr").round(4)
        array([0.1578, 0.8299])
        """
        check_alpha_ci(alpha_ci)
        return self._bounds(
            "cb",
            "P",
            (x, Z, state, s, from_state),
            alpha_ci,
            bound,
            bound_type,
            method,
            n_boot,
            random_state,
        )

    @wald_needs_a_maximum
    def length_of_stay_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Pointwise confidence bounds on :meth:`length_of_stay`; the
        arguments are those of :meth:`cb`, and the Wald bound is on the
        logit of the share of the ``x - s`` counts spent in the state."""
        check_alpha_ci(alpha_ci)
        return self._bounds(
            "length_of_stay_cb",
            "los",
            (x, Z, state, s, from_state),
            alpha_ci,
            bound,
            "log-log",
            method,
            n_boot,
            random_state,
        )

    @wald_needs_a_maximum
    def probability_of_reaching_cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        state: Any,
        s: float | None = None,
        from_state: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """Pointwise confidence bounds on :meth:`probability_of_reaching`;
        the arguments are those of :meth:`cb`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ...     baseline="constant",
        ... )
        >>> model.probability_of_reaching_cb(
        ...     np.inf, None, "ill", method="lr").round(4)
        array([0.1072, 0.8928])
        """
        check_alpha_ci(alpha_ci)
        return self._bounds(
            "probability_of_reaching_cb",
            "reach",
            (x, Z, state, s, from_state),
            alpha_ci,
            bound,
            bound_type,
            method,
            n_boot,
            random_state,
        )

    def _bounds(
        self,
        name: str,
        kind: str,
        query: tuple,
        alpha_ci: float,
        bound: str,
        bound_type: str,
        method: str,
        n_boot: Any,
        random_state: Any,
    ) -> Any:
        method = check_bound_method(self, name, method, CB_METHODS)
        bound_type = check_bound_args(alpha_ci, bound, bound_type, self)
        warn_past_tested(alpha_ci, method, depth=1)
        ask, shaped = self._asked(kind, *query)
        value, relied = self._estimate(ask, bounds=True)
        slopes = self._slopes(ask)
        if method == "wald":
            se = self._se(ask, slopes)
            if kind == "los":
                out = time_fraction_bounds(
                    value, se, ask.span, alpha_ci, bound
                )
            else:
                out = probability_bounds(
                    value, se, alpha_ci, bound, bound_type
                )
            ends = out if out.ndim == 2 else out[:, None]
        else:
            # (a value no parameter moves, or one that is 1 to rounding, is
            # its own bound)
            with np.errstate(divide="ignore", invalid="ignore"):
                short = ask.span - value > _CERTAIN * ask.span
            moves = np.any(slopes != 0, axis=1) & short
            idx = np.flatnonzero(moves & ~relied)
            width = 2 if bound == "two-sided" else 1
            ends = np.repeat(value[:, None], width, axis=1)
            if method == "lr":
                ends[idx] = self._profiled(ask, idx, value, alpha_ci, bound)
            else:
                from surpyval._bootstrap import check_refits

                check_refits(n_boot, random_state)
                if idx.size:
                    ends[idx] = self._refitted(
                        ask, idx, alpha_ci, bound, method, n_boot, random_state
                    )
        ends = np.where(relied[:, None], np.nan, ends)
        return shaped(ends if bound == "two-sided" else ends[:, 0])

    # -- the likelihood-ratio bounds ----------------------------------------

    def _at_params(self, b: npt.NDArray) -> list:
        """Every state's fit with the coefficients ``b`` (the fits'
        own)."""
        return [
            None if f is None else Fit(f.d, self.link, b[at], "verified")
            for f, at in zip(self._fits.fits, self._at)
        ]

    def _ll(self, b: npt.NDArray) -> float:
        return float(
            sum(
                self._subs[a]._design.log_likelihood(b[self._at[a]], self.link)
                for a in self._from
            )
        )

    def _fisher(self, b: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        return self._of_every_state("fisher", b)

    def _slopes_of_ll(self, b: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The score, and minus the second derivative of :meth:`_ll`."""
        return self._of_every_state("observed", b)

    def _of_every_state(
        self, name: str, b: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The score and the information that the designs' method ``name``
        gives, each state's in its own place."""
        score = np.zeros(self._size)
        info = np.zeros((self._size, self._size))
        for a in self._from:
            at = self._at[a]
            score[at], info[at, at] = getattr(self._subs[a]._design, name)(
                b[at], self.link
            )
        return score, info

    def _corners(self, ask: _Asked, i: int, crit: float) -> list:
        """Where one move's linear predictor on one count is lowest or
        highest over the region, by its Wald approximation: the first, the
        middle and the last count it is made on, for each move."""
        N = float(ask.N[i])
        counts = np.ones(1) if np.isposinf(N) else self._course(ask.s, N)[0]
        reach = ask.state if ask.kind == "reach" else None
        moves = self._moves(self._fits.fits, counts, ask.rows[i], True, reach)
        out = []
        for a, (*_, D) in moves._parts.items():
            at = self._at[a]
            cov = self._cov_s[at, at]
            for j in range(D.shape[1]):
                steps = np.flatnonzero(np.any(D[:, j] != 0, axis=1))
                if steps.size == 0:
                    continue
                for r in np.unique(steps[[0, steps.size // 2, -1]]):
                    move = cov @ D[r, j]
                    size = np.sqrt(D[r, j] @ move)
                    if np.isfinite(size) and size > 0:
                        far = np.zeros(self._size)
                        far[at] = np.sqrt(crit) * move / size
                        out += [self._bs - far, self._bs + far]
        return out if len(out) > 2 else []

    def _profiled(
        self,
        ask: _Asked,
        idx: npt.NDArray,
        value: npt.NDArray,
        alpha_ci: float,
        bound: str,
    ) -> npt.NDArray:
        """The likelihood-ratio bounds at the points ``idx``, searched on
        the logit of the value's share of its span."""
        from scipy.special import expit

        asked = (alpha_ci, bound)
        alpha_ci, bound = signed_side(alpha_ci, bound)
        crit = critical_value(alpha_ci, bound)
        sides = {"two-sided": [0, 1], "lower": [0], "upper": [1]}[bound]
        out = np.repeat(value[idx][:, None], len(sides), axis=1)
        if not crit > 0:
            return out
        ll = remembered(self._ll)
        done: dict[tuple, npt.NDArray] = {}
        settled = True
        for r, i in enumerate(idx.tolist()):
            key = (ask.N[i], *ask.rows[i].tolist())
            if key not in done:
                g = self._on_logit(ask, i)
                ends = self._corners(ask, i, crit)
                with np.errstate(all="ignore"):
                    reach = np.array([g(b)[0] for b in ends])

                    def corners(
                        side: float,
                        ends: list = ends,
                        reach: npt.NDArray = reach,
                    ) -> list[npt.NDArray]:
                        far = np.where(
                            np.isfinite(reach), side * reach, -np.inf
                        )
                        best = np.argsort(-far, kind="stable")[:CORNERS]
                        return [ends[k] for k in best if np.isfinite(far[k])]

                    found, sure = profile_ends(
                        ll,
                        self._fisher,
                        g,
                        self._bs,
                        self._cov_s,
                        crit,
                        corners,
                        self._slopes_of_ll,
                        tuple((-1.0, 1.0)[k] for k in sides),
                    )
                settled = settled and all(sure[k] for k in sides)
                done[key] = ask.span[i] * expit(
                    np.array([found[k] for k in sides])
                )
            out[r] = done[key]
        if not settled:
            what = {
                "P": "on the occupation probability",
                "los": "on the expected counts spent in the state",
                "reach": "on the probability of reaching the state",
            }[ask.kind]
            with bound_as_asked(
                asked[1], "Compare it with method='bootstrap'", asked[0]
            ):
                warn_unsettled(what, found=["search"])
        return out

    def _on_logit(self, ask: _Asked, i: int) -> Callable:
        """The ``i``-th answer of ``ask`` on the logit of its share of its
        span, a function of the coefficients giving its value, gradient
        and Hessian."""
        span = float(ask.span[i])

        def g(b: npt.NDArray) -> tuple[float, npt.NDArray, npt.NDArray]:
            with np.errstate(all="ignore"):
                v, G, H = self._functional(ask, i, self._at_params(b), True)
                psi, d1, d2 = _logit(np.float64(v / span))
                G, H = G / span, H / span
                return psi, d1 * G, d1 * H + d2 * np.outer(G, G)

        return remembered(g)

    # -- the bootstrap ------------------------------------------------------

    def _table_bytes(self) -> int:
        """The size of the tables of a fit's rows, in bytes: every
        state's."""
        return sum(sub._table_bytes() for sub in self._subs.values())

    def _resampling(self, on_curve: bool = False) -> Any:
        """The case bootstrap: the units, each with all its stays (each
        row's ``n`` where they are not named), and every state's refit."""
        from surpyval._bootstrap import Resample, Resampling

        data = self._data
        units = data.cluster if data.ids_given else None

        def refit(resample: Resample) -> _Fits:
            fits: list[Fit | None] = [None] * self.transitions.n_states
            for a in self._from:
                fits[a] = _refit(self._subs[a], resample.counts[data.g == a])
            return _Fits(fits)

        return Resampling(
            data.n.astype(int), refit, units, multinomial=units is None
        )

    def _refitted(
        self,
        ask: _Asked,
        idx: npt.NDArray,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The percentile or BCa bounds at the points ``idx``."""
        part = _Asked(
            ask.kind, ask.state, ask.N[idx], ask.rows[idx], ask.s, ask.p0
        )
        tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
        lower, upper = self._boot_ends(
            lambda found: self._values(found.fits, part),
            self._fits,
            tail,
            method,
            bound,
            n_boot,
            random_state,
        )
        if bound == "two-sided":
            return np.column_stack([lower, upper])
        return (lower if bound == "lower" else upper)[:, None]

    # -- draws --------------------------------------------------------------

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        x: float,
        s: float | None = None,
        from_state: Any = None,
        random_state: Any = None,
    ) -> dict:
        """
        Draw the paths of ``size`` units for each covariate row of ``Z``,
        from ``s`` (as :meth:`occupancy` takes it, with ``from_state``) to
        count ``x``, where each is censored unless it is in a state with
        no way out.

        Returns the stays in the long form of :meth:`fit`, a dictionary
        with ``x``, ``Z``, ``e``, ``state``, ``tl`` and ``i``, so that
        ``DiscreteTimeMultiState.fit(**paths)`` fits them. A unit that
        starts in a state with no way out has no stay to give and is left
        out. With a free baseline a unit in a state no unit was at risk
        of leaving on a count stays in it.

        Examples
        --------
        >>> from surpyval.multistate import DiscreteTimeMultiState
        >>> model = DiscreteTimeMultiState.fit(
        ...     x=[2, 6, 3, 4, 5, 7, 6], Z=None,
        ...     e=["ill", "dead", "ill", None, "dead", None, "dead"],
        ...     state=["healthy", "ill", "healthy", "ill", "healthy",
        ...            "healthy", "healthy"],
        ...     tl=[0, 2, 0, 3, 0, 0, 0], i=[1, 1, 2, 2, 3, 4, 5],
        ...     baseline="constant",
        ... )
        >>> paths = model.random(2, None, 10, random_state=1)
        >>> paths["state"].tolist(), paths["x"].tolist()
        (['healthy', 'ill', 'healthy'], [1.0, 10.0, 4.0])
        """
        from surpyval.utils.rng import as_generator

        if not (isinstance(size, (int, np.integer)) and size >= 0):
            raise ValueError(f"size must be a whole number, got {size!r}.")
        start = self._start(s)
        end = float(x)
        if not (np.isfinite(end) and end == np.floor(end) and end > start):
            raise ValueError(
                "x, the count the paths are drawn to, must be a whole number "
                f"after their start ({start:g}); got {x!r}."
            )
        rng = as_generator(random_state)
        p0 = self._p0(start, from_state)
        _, rows, _ = self._query_rows(1.0, Z)
        if not np.all(np.isfinite(rows)):
            raise ValueError("Z has missing or infinite covariates.")
        counts, course = self._course(start, end - start)
        stays: list[tuple] = []
        for r, row in enumerate(rows):
            stays += self._paths(
                self._moves(self._fits.fits, counts, row),
                course,
                np.array(rng.choice(p0.size, size=int(size), p=p0 / p0.sum())),
                rng,
                r * int(size),
            )
        stays.sort()
        unit, tl, to, g, h = (
            np.array([stay[j] for stay in stays], dtype=int) for j in range(5)
        )
        states = np.empty(self.transitions.n_states + 1, dtype=object)
        states[:-1] = list(self.states)
        return {
            "x": start + to,
            "Z": rows[unit // max(int(size), 1)] if self.columns else None,
            "e": states[h],
            "state": states[g],
            "tl": start + tl,
            "i": unit,
        }

    def _paths(
        self,
        moves: Moves,
        course: Course,
        now: npt.NDArray,
        rng: np.random.Generator,
        first: int,
    ) -> list[tuple]:
        """The stays of units that start in the states ``now`` (their
        numbers from ``first``): each the unit, the counts from the start
        it began and ended on, its state and the one entered (-1:
        censored)."""
        open_ = np.isin(now, self._from)
        since = np.zeros(now.size, dtype=int)
        out = []
        for k in range(course.steps):
            going = np.flatnonzero(open_)
            if going.size == 0:
                break
            c = (
                np.full(going.size, course.at[k])
                if course.markov
                else k - since[going]
            )
            chance = np.cumsum(moves.h[now[going], c], axis=1)
            u = rng.uniform(size=going.size)
            moved = u < chance[:, -1]
            into = np.sum(u[:, None] >= chance, axis=1)
            for j, b in zip(going[moved].tolist(), into[moved].tolist()):
                out.append(
                    (first + j, int(since[j]), k + 1, int(now[j]), int(b))
                )
                now[j], since[j] = b, k + 1
                open_[j] = b in self._from
        for j in np.flatnonzero(open_).tolist():
            if since[j] < course.steps:
                out.append(
                    (first + j, int(since[j]), course.steps, int(now[j]), -1)
                )
        return out

    # -- saving -------------------------------------------------------------

    _model_tag = "DiscreteTimeMultiState"
    _model_kind = "a discrete-time multi-state model"
    _dict_notes = (
        "It holds the stays the model was fitted to (which the "
        "likelihood-ratio and bootstrap bounds refit), and its parameters."
    )
    _fields = (
        Field("transitions", _TRANSITIONS),
        Field("link"),
        Field("baseline"),
        Field("clock"),
        Field("params", FLOATS.numbers()),
        Field("parameter_names", LIST),
        Field("covariate_names", LIST),
        Field("x", FLOATS.numbers(), get=lambda m: m._data.x),
        Field("tl", FLOATS.numbers(), get=lambda m: m._data.tl),
        Field("state", INTS, get=lambda m: m._data.g),
        Field("e", INTS, get=lambda m: m._data.h),
        Field("n", FLOATS.numbers(), get=lambda m: m._data.n),
        Field(
            "i",
            INTS,
            optional=True,
            get=lambda m: m._data.cluster if m._data.ids_given else None,
        ),
        Field("Z", TOLIST),
        Field(
            "carry_on",
            Codec(
                lambda v: [BOOL.dump(a) for a in v],
                lambda v: np.array(v, dtype=bool),
            ),
            optional=True,
            get=lambda m: m._data.carry,
        ),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> DiscreteTimeMultiState:
        link, baseline = values.pop("link"), values.pop("baseline")
        clock, tm = values.pop("clock"), values.pop("transitions")
        check_link_and_baseline(link, baseline)
        check_option("clock", clock, _CLOCKS)
        # (the names are the model's own, made again from its parts)
        values.pop("parameter_names")
        names, params = values.pop("covariate_names"), values.pop("params")
        x, g, h = values.pop("x"), values.pop("state"), values.pop("e")
        units = values.pop("i", None)
        data = SpellData(
            x=x,
            tl=values.pop("tl"),
            g=g,
            h=h,
            n=values.pop("n"),
            cluster=np.arange(x.size) if units is None else units,
            n_clusters=int(x.size if units is None else units.max() + 1),
            tm=tm,
            ids_given=units is not None,
            carry=values.pop("carry_on", None),
        )
        Z = values.pop("Z").reshape(x.size, -1)
        dur, entry = _clock_rows(data, clock)
        models, start = {}, 0
        for a in sorted(set(tm.from_index().tolist())):
            rows = np.flatnonzero(g == a)
            into = [b for b in _in_label_order(tm) if tm.matrix[a, b] >= 0]
            cause = np.array(
                [into.index(b) if b >= 0 else -1 for b in h[rows]], dtype=int
            )
            size = _parameters(
                dur[rows],
                cause,
                data.n[rows],
                entry[rows],
                Z[rows],
                len(into),
                baseline,
            )
            models[a] = DiscreteTimeCompetingRisksModel(
                link,
                baseline,
                [tm.states[b] for b in into],
                params[start : start + size],
                dur[rows],
                cause,
                data.n[rows],
                entry[rows],
                Z[rows],
                [str(c) for c in names] or None,
            )
            start += size
        return cls(data, Z, names, link, baseline, clock, models)

    def __repr__(self) -> str:
        tm, data = self.transitions, self._data
        units = np.unique(data.cluster, return_index=True)[1]
        made = ", ".join(
            f"{name} ({data.n[(data.g == a) & (data.h == b)].sum():g})"
            for name, a, b in zip(
                tm.transition_names(), tm.from_index(), tm.to_index()
            )
        )
        markov = "Markov" if self._markov else "semi-Markov"
        return (
            "Discrete-Time Multi-State Model\n"
            "===============================\n"
            f"States     : {list(tm.states)!r}\n"
            f"Moves      : {made}\n"
            f"Link       : {self.link}\n"
            f"Baseline   : {self.baseline}\n"
            f"Clock      : {self.clock} ({markov})\n"
            f"Units      : {data.n[units].sum():g} "
            f"({self._design.trials:g} unit-counts at risk)\n"
            f"Log-Like   : {self.log_likelihood:.6g}\n"
            f"{self.summary().round(6).to_string()}"
        )


def _in_label_order(tm: TransitionMatrix) -> list[int]:
    """The states' positions in the order a fit takes its causes in."""
    from surpyval.univariate.competing_risks.labels import ordered_labels

    return [tm.index(s) for s in ordered_labels(list(tm.states))]


def _parameters(
    x: npt.NDArray,
    cause: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
    causes: int,
    baseline: str,
) -> int:
    """How many parameters one state's fit reports: its baselines' and a
    coefficient per covariate for each cause."""
    none = [np.zeros(0, dtype=int) for _ in range(causes)]
    q = Design(x, cause, n, tl, Z, causes, baseline, kept=none).q
    return int(sum(q)) + causes * Z.shape[1]


def _clock_rows(
    data: SpellData, clock: str
) -> tuple[npt.NDArray, npt.NDArray]:
    """The counts each row ends on and begins after, on the clock of the
    baselines."""
    if clock == "forward":
        return data.x, data.tl
    entry = _reset_entries(data)
    return _durations(data), np.where(np.isfinite(entry), entry, 0.0)


def _count_data(data: SpellData, clock: str, carry_on: Any) -> SpellData:
    """The stays checked to be whole counts and each unit's a whole path,
    with every entry a count (0 where none was given)."""
    from dataclasses import replace

    if np.any(data.x != np.floor(data.x)):
        raise ValueError(
            "x must be whole counts (the count each stay ended on); round "
            "or group the times first, or use "
            "surpyval.MultiStateProportionalHazards or "
            "ParametricMultiStateRegression on times that are not counts."
        )
    tl = np.where(np.isneginf(data.tl), 0.0, data.tl)
    if np.any(tl != np.floor(tl)) or np.any(tl < 0):
        raise ValueError(
            "tl must be whole counts of 0 or more (the count each stay "
            "began on)."
        )
    if np.any(data.x <= tl):
        raise ValueError(
            "A stay must end on count 1 or later, after its entry tl (0 "
            "where none is given): x counts from 1."
        )
    data = replace(data, tl=tl)
    if data.ids_given:
        _check_paths(data, clock)
    return _with_carry_on(data, carry_on)


def _check_paths(data: SpellData, clock: str) -> None:
    """Refuse a unit that changed state between two of its rows without
    the move being recorded, and on the reset clock one not watched
    between them."""
    order = np.lexsort((data.tl, data.cluster))
    first, then = order[:-1], order[1:]
    same = data.cluster[first] == data.cluster[then]
    first, then = first[same], then[same]
    left_in = np.where(data.h[first] >= 0, data.h[first], data.g[first])
    states = data.tm.states
    changed = np.flatnonzero(left_in != data.g[then])
    if changed.size:
        r, q, was = first[changed[0]], then[changed[0]], left_in[changed[0]]
        raise ValueError(
            f"Rows {r} and {q} are of one unit, which was in "
            f"{states[was]!r} after count {data.x[r]:g} and in "
            f"{states[data.g[q]]!r} after count {data.tl[q]:g}, with no row "
            f"for the move ({changed.size} such pair(s) of rows). " + _PANEL
        )
    gap = np.flatnonzero(data.tl[then] > data.x[first])
    if clock == "reset" and gap.size:
        r, q = first[gap[0]], then[gap[0]]
        raise ValueError(
            f"Rows {r} and {q} are of one unit, not watched from count "
            f"{data.x[r]:g} to {data.tl[q]:g}: with clock='reset' the "
            "chances depend on the counts since the state was entered, "
            "which are not known after the gap. Use clock='forward', or "
            "leave out the unit's rows after it."
        )
