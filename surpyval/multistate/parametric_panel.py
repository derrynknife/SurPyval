"""Parametric multi-state models fitted to states seen only at visits
(panel data): a parametric distribution for each transition's hazard,
on the time since the start (a non-homogeneous Markov model) or on the
time in the state (a semi-Markov model)."""

from __future__ import annotations

import warnings
from contextlib import suppress
from dataclasses import replace
from typing import Any, Callable

import numpy as np
import numpy.typing as npt

from surpyval.multistate import _answers, _constant_rates
from surpyval.multistate._draws import Together
from surpyval.multistate._entry import (
    refuses_misclassification,
    refuses_surpyval_data,
)
from surpyval.multistate._hazards import TransitionHazards
from surpyval.multistate._starts import every_start_active, one_search
from surpyval.multistate.parametric import (
    ParametricMultiState,
    ParametricMultiStateRegression,
    _check_clock,
    _check_reset,
    _fitters,
    _lows,
)
from surpyval.serialisation import require_model_tag, stamp_schema, to_native
from surpyval.univariate.parametric.distributions.weibull import Weibull
from surpyval.utils.dataframe import fit_from_columns, named_columns
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    estimates_only_active,
    fit_anyway,
    quiet_maximum_warnings,
    reached,
    warn_local_maximum,
)
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import collecting_warnings, ignoring_warnings

#: The accuracy of each row of the transition probabilities on the
#: forward clock's grid (see ``surpyval.multistate._forward``).
PANEL_TOL = 1e-9
#: The most steps of a fit's searches together (one whose hazards the data
#: bound takes some tens), the least that the last is given, and the error
#: of a step of the likelihood's grid above which its maximum is not called
#: one.
SEARCH_STEPS = 200
_LAST_STEPS = 40
_LEFT = 1e-6
#: The most grids that a fit is searched on, each planned at the answer of the
#: search before (most take two).
_GRIDS = 6
#: On the reset clock in a model with cycles: the most moves counted
#: between two visits, and the share of a gap's chance that may be left
#: out of it without a warning.
MAX_MOVES = 3
TRUNCATION_TOL = 1e-8
#: The fewest observed moves of a transition (a unit seen in its first
#: state at one visit and in its second at the next) without a warning
#: that its Wald bounds are unreliable. Set from the study
#: ``scripts/studies/panel_multistate_wald_moves.py`` (DECISIONS.md,
#: 10 Dec 2026): on both clocks, the 95% Wald bounds on the log of a
#: transition's parameters covered as little as 0.74 below 15 observed
#: moves (the bins of 0 to 15 moves, 0.74 to 0.91; one at 0.88 and one
#: at 0.896 in 10 to 15) and 0.92 to 0.96 in every bin from 15 up.
FEW_MOVES = 15


def _check_truncation_options(max_moves: Any, truncation_tol: Any) -> None:
    if (
        isinstance(max_moves, bool)
        or not isinstance(max_moves, (int, np.integer))
        or max_moves < 1
    ):
        raise ValueError(
            "'max_moves', the most moves counted between two visits, must "
            f"be a whole number of at least 1; got {max_moves!r}."
        )
    tol = float(truncation_tol)
    if not (np.isfinite(tol) and tol > 0):
        raise ValueError(
            "'truncation_tol' must be a positive number (a share of a "
            f"gap's chance, such as 1e-8); got {truncation_tol!r}."
        )


def observed_moves(pdata: Any) -> npt.NDArray:
    """The observed moves of each transition (in the order of
    ``pdata.tm.transitions``): the gaps between two visits of a unit seen
    in the transition's first state at one and in its second at the
    next (R ``msm``'s ``statetable.msm``). A visit whose state is a
    censoring code (one of several states) is not counted."""
    tm = pdata.tm
    one = pdata.obs.sum(axis=1) == 1
    seen = np.argmax(pdata.obs, axis=1)
    r = pdata.intervals()
    r = r[one[r] & one[r - 1]]
    a, b = seen[r - 1], seen[r]
    return np.array(
        [
            np.sum((a == f) & (b == t))
            for f, t in zip(tm.from_index(), tm.to_index())
        ],
        dtype=int,
    )


def _exponential_starts(pdata: Any, fitters: list) -> list:
    """Each transition's starting model: its distribution fitted to the
    quantiles of the exponential with the intensity of a time-homogeneous
    Markov model (``PanelMultiState``) fitted to the same visits. Starting
    values only: the search then maximises the model's own likelihood."""
    from surpyval.multistate.panel import PanelMultiState
    from surpyval.utils.warnings import ignoring_warnings

    with ignoring_warnings(), _constant_rates.starts_for(fitters):
        markov = PanelMultiState._fit(pdata, [], None)
        q = np.ravel(markov.params)[: pdata.tm.n_transitions]
    span = float(pdata.x.max() - pdata.x.min()) or 1.0
    p = (np.arange(1, 41) - 0.5) / 40.0
    out = []
    for fitter, rate in zip(fitters, q):
        # (an intensity at the boundary: one move in a hundred spans)
        rate = float(rate) if np.isfinite(rate) and rate > 0 else 0.01 / span
        x = -np.log1p(-p) / rate
        with ignoring_warnings():
            out.append(fitter.fit(x=x))
    return out


def _of_one_search(make: Callable[[], list], first: list) -> list:
    """The starting models (``make``) by the constant intensities where the
    first search for them ends, in a list, or an empty one where they are the
    ``first`` again: with the higher ones that further searches find the fit
    can come to a lower end."""
    try:
        with one_search(), ignoring_warnings():
            out = make()
    except _NOT_MADE:
        return []
    if all(
        np.allclose(a.params, b.params, rtol=1e-6, atol=0.0)
        for a, b in zip(out, first)
    ):
        return []
    return [out]


def _counted_starts(spells: Any, fitters: list, Z: Any) -> list:
    """Each transition's starting model by its moves in the ``spells``: its
    distribution (with covariates, the regression on up to 20 of their rows)
    fitted to the quantiles of the exponential with the rate of the moves over
    the time in its state, one move in a hundred spans where there is none."""
    entry = np.where(np.isfinite(spells.tl), spells.tl, 0.0)
    span = float(spells.x.max() - entry.min()) or 1.0
    if Z is not None:
        rows = Z.drop_duplicates().sort_values(list(Z.columns))
        some = np.linspace(0, len(rows) - 1, min(len(rows), 20))
        rows = rows.iloc[some.round().astype(int)]
    tm, out = spells.tm, []
    for fitter, g, h in zip(fitters, tm.from_index(), tm.to_index()):
        here = spells.g == g
        stay = float(np.sum((spells.x - entry)[here]))
        moves = np.count_nonzero(here & (spells.h == h))
        rate = moves / stay if stay > 0 and moves else 0.01 / span
        x = -np.log1p(-(np.arange(1, 41) - 0.5) / 40.0) / rate
        if Z is None:
            out.append(fitter.fit(x=x))
            continue
        each = np.repeat(np.arange(len(rows)), x.size)
        at = rows.iloc[each].reset_index(drop=True)
        out.append(fitter.fit(x=np.tile(x, len(rows)), Z=at))
    return out


def _regression_starts(pdata: Any, fitters: list, names: list) -> list:
    """Each transition's starting regression: fitted to the quantiles of
    the exponential with the intensity, for each of up to 20 of the
    gaps' covariate rows, of a time-homogeneous Markov model with
    covariates (``PanelMultiStateRegression``) fitted to the same visits.
    Starting values only: the search then maximises the model's own
    likelihood."""
    import pandas as pd

    from surpyval.multistate.panel import PanelMultiStateRegression
    from surpyval.univariate.regression._aliasing import (
        collect_aliased,
        warn_collected,
    )
    from surpyval.utils.warnings import ignoring_warnings

    H = pdata.tm.n_transitions
    with ignoring_warnings(), _constant_rates.starts_for(fitters):
        markov = PanelMultiStateRegression._fit(pdata, list(names), None)
        q = np.ravel(markov.params)[:H]
        B = np.nan_to_num(np.asarray(markov.betas, dtype=float))
    rows = pdata.intervals() - 1
    U = np.unique(pdata.Z[rows], axis=0)
    if U.shape[0] > 20:
        U = U[np.linspace(0, U.shape[0] - 1, 20).round().astype(int)]
    span = float(pdata.x.max() - pdata.x.min()) or 1.0
    p = (np.arange(1, 21) - 0.5) / 20.0
    out: list = []
    found: list = []
    for h, fitter in enumerate(fitters):
        rate = float(q[h]) if np.isfinite(q[h]) and q[h] > 0 else 0.0
        rate = rate if rate > 0 else 0.01 / span
        rates = rate * np.exp(np.clip(U @ B[h], -30.0, 30.0))
        x = (-np.log1p(-p)[None, :] / rates[:, None]).ravel()
        Z = pd.DataFrame(np.repeat(U, p.size, axis=0), columns=list(names))
        # (a column the gaps' covariates cannot tell from the others, or
        # from a constant, is aliased in these rows too, and is reported)
        with collect_aliased() as aliased:
            with ignoring_warnings():
                out.append(fitter.fit(x=x, Z=Z))
        found += aliased
    warn_collected(found, "in the fit of each transition")
    return out


def _of_the_spells(pdata: Any, spells: Any, units: list, names: list) -> Any:
    """The covariates (a table, by their ``names``) of each of the ``spells``
    of the visits ``pdata``: those of its unit (``units``) at the last visit
    before it ends."""
    import pandas as pd

    out = np.empty((spells.x.size, pdata.Z.shape[1]))
    for k, (unit, end) in enumerate(zip(units, spells.x)):
        rows = np.flatnonzero(pdata.unit == unit)
        before = int(np.count_nonzero(pdata.x[rows] < end))
        out[k] = pdata.Z[rows[max(before - 1, 0)]]
    return pd.DataFrame(out, columns=list(names))


def _patterns(pdata: Any) -> tuple[npt.NDArray, npt.NDArray]:
    """``(pattern, rows)``: the covariate pattern of the gap that starts
    at each row (0 for a row that starts none) and the distinct rows of
    covariates, one per pattern."""
    pattern = np.zeros(pdata.x.size, dtype=np.intp)
    Z = pdata.Z
    if Z.shape[1] == 0:
        return pattern, np.zeros((1, 0))
    starts = pdata.intervals() - 1
    if starts.size == 0:
        return pattern, Z[:1]
    rows, inverse = np.unique(Z[starts], axis=0, return_inverse=True)
    pattern[starts] = np.ravel(inverse)
    return pattern, rows


def _coarsen(Z: npt.NDArray, names: list, coarsen: Any) -> tuple:
    """``(Z, coarsened)``: the covariates with each coarsened column
    replaced, and ``{name: (distinct values before, after)}`` for each.

    ``coarsen`` is ``None`` (nothing done), a whole number ``k`` (every
    column with more than ``k`` distinct values cut into ``k`` bins of
    about equal counts at its quantiles, as ``pandas.qcut``, each value
    replaced by the mean of the values in its bin), a function (applied
    to every column: one array of values in, one of the same length
    out) or a dict ``{name: k or function}`` for some columns."""
    if coarsen is None:
        return Z, {}
    if isinstance(coarsen, dict):
        unknown = [k for k in coarsen if k not in names]
        if unknown:
            raise ValueError(
                f"coarsen names {unknown[0]!r}, which is not a covariate; "
                f"the covariates are {names}."
            )
        how = {names.index(k): v for k, v in coarsen.items()}
    else:
        how = {j: coarsen for j in range(len(names))}
    Z = np.array(Z, dtype=float, copy=True)
    out: dict = {}
    for j, rule in how.items():
        z = Z[:, j]
        before = int(np.unique(z).size)
        if callable(rule):
            new = np.asarray(rule(z.copy()), dtype=float)
            if new.shape != z.shape or not np.all(np.isfinite(new)):
                raise ValueError(
                    f"coarsen's function for {names[j]!r} must return one "
                    f"finite value for each of the {z.size} rows; got "
                    f"shape {new.shape}."
                )
        else:
            if (
                isinstance(rule, bool)
                or not isinstance(rule, (int, np.integer))
                or rule < 1
            ):
                raise ValueError(
                    "coarsen must be a number of bins (a whole number of "
                    "at least 2), a function of a column's values, or a "
                    f"dict of either by covariate name; got {rule!r}."
                )
            if rule == 1:
                raise ValueError(
                    f"coarsen of 1 for {names[j]!r} would make it one "
                    "value, a constant whose coefficient cannot be "
                    "estimated: give at least 2 bins, or leave the "
                    "covariate out."
                )
            if before <= rule:
                continue
            edges = np.unique(np.quantile(z, np.linspace(0, 1, rule + 1)))
            # (bins (e_j, e_j+1], the lowest closed, as pandas.qcut)
            b = np.clip(np.searchsorted(edges, z, side="left") - 1, 0, None)
            sums = np.bincount(b, weights=z, minlength=edges.size - 1)
            counts = np.bincount(b, minlength=edges.size - 1)
            new = (sums / np.maximum(counts, 1))[b]
        Z[:, j] = new
        out[names[j]] = (before, int(np.unique(new).size))
    return Z, out


class _AtZero:
    """A transition's hazard at its limit 0, the model without that
    transition, as the panel likelihood reads a model (``hf`` and ``Hf``,
    with or without covariates)."""

    @staticmethod
    def hf(t: Any, *_: Any) -> npt.NDArray:
        return np.zeros(np.shape(t))

    Hf = hf


def flag_run_off(joint: Any, neg_ll: Any, tm: Any, what: str) -> Any:
    """The joint fit, with each transition whose hazard runs to 0 flagged:
    a warning that there is no finite maximum, naming it, ``maximum =
    "no finite maximum"``, its positions in ``run_off``, and ``nan`` for
    its parameters' variances and covariances (the others' conditional on
    it, as ``_truncation.flag_boundary`` gives them; where their Hessian
    is not positive definite either, the fit's warning that it is not, for
    ``what``).

    A hazard runs to 0 where the likelihood with it at 0 (the model
    without that transition, the others at the fit) is at least the
    fit's. The maximum of the likelihood over the closed set of hazards
    (``>= 0``) is then at that edge, which no finite value of the
    parameters reaches: the first-order (Karush-Kuhn-Tucker) condition of
    a maximum on the boundary of the parameter space (Self and Liang
    1987, *JASA* 82, 605-610; Nocedal and Wright 2006, *Numerical
    Optimization*, Theorem 12.1). At an interior maximum the edge is
    strictly lower, so a well-posed fit is not touched. With panel data
    a transition with no move seen is not at 0 by itself (a unit can make
    it unseen between visits), and this decides from the likelihood.

    The comparison has no tolerance. A search that stops with the hazard
    at about 1e-13 leaves the likelihood 1e-12 below its value at 0, some
    ten units in the last place, and it is read as it is; one stopped so
    much closer that the two agree to rounding is not flagged, and keeps
    the fit's own verdict. A fit with no finite likelihood (its search
    failed) is not judged."""
    from surpyval.multistate._joint import _BAD, warn_not_definite
    from surpyval.multistate._truncation import _conditional_cov
    from surpyval.utils.no_maximum import warn_no_maximum
    from surpyval.utils.warnings import ignoring_warnings

    if not (np.isfinite(joint.neg_ll) and joint.neg_ll < _BAD):
        return joint
    flagged, at_zero = [], []
    for h in range(len(joint.models)):
        models = list(joint.models)
        models[h] = _AtZero()
        try:
            with np.errstate(all="ignore"), ignoring_warnings():
                value = float(neg_ll(models))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            continue
        if value <= joint.neg_ll:
            flagged.append(h)
            at_zero.append(value)
    if not flagged:
        return joint
    sizes = [len(m.covariance_names) for m in joint.models]
    edges = np.r_[0, np.cumsum(sizes)]
    boundary = np.zeros(int(edges[-1]), dtype=bool)
    for h in flagged:
        lo, hi = edges[h], edges[h + 1]
        boundary[lo:hi] = True
    cov = _conditional_cov(joint, boundary, neg_ll)
    names = tm.transition_names()
    listed = ", ".join(
        f"{names[h]} (the negative log-likelihood {joint.neg_ll - v:.2g} "
        "lower at 0 than at the fit)"
        for h, v in zip(flagged, at_zero)
    )
    one = len(flagged) == 1
    warn_no_maximum(
        f"the hazard of {len(flagged)} of the {len(names)} transitions "
        f"{'runs' if one else 'run'} to 0, {listed}: the likelihood is "
        f"no lower with {'it' if one else 'each'} at 0, the model without "
        f"{'that transition' if one else 'it'}",
        f"{'That transition' if one else 'Those transitions'}' estimates, "
        "standard errors (nan) and bounds mean nothing; the other "
        "transitions' standard errors are conditional on "
        f"{'that hazard' if one else 'those hazards'} held at "
        f"{'its estimate' if one else 'their estimates'}",
        f"leave {'the transition' if one else 'them'} out of "
        "'transitions', or add units or follow-up that show the move",
    )
    others = ~boundary
    if np.any(others) and not np.all(np.isfinite(cov[np.ix_(others, others)])):
        warn_not_definite(what)
    return replace(
        joint, cov=cov, maximum="no finite maximum", run_off=tuple(flagged)
    )


#: How much of itself a cumulative hazard may still rise by, over the times of
#: the data, to be nearly one that is all at the start.
_NEARLY_FLAT = 0.1


class _AtOnce:
    """The limit of a transition's law whose shape runs to 0: its cumulative
    hazard is that of ``model`` at the time ``at``, all of it at the start of
    the clock. A unit that is in the state then makes the move at once, or
    never."""

    def __init__(self, model: Any, at: float) -> None:
        self.model, self.at = model, at

    def Hf(self, t: Any, *_: Any) -> npt.NDArray:
        t = np.asarray(t, dtype=float)
        level = float(np.ravel(self.model.Hf(np.array([self.at])))[0])
        return np.where(t > 0, level, 0.0)

    def hf(self, t: Any, *_: Any) -> npt.NDArray:
        return np.zeros(np.shape(t))


def flag_at_once(
    joint: Any, lik: Any, tm: Any, times: npt.NDArray, clock: str
) -> Any:
    """The joint fit without covariates, with each transition flagged whose
    law has run off to :class:`_AtOnce`: a warning that there is no finite
    maximum, naming it, ``maximum = "no finite maximum"``, and ``nan`` for its
    parameters' variances and covariances (the others' conditional on it, as
    :func:`flag_run_off` gives them).

    That is asked only of a law whose cumulative hazard is nearly the same
    from the first of the ``times`` (those that the data tell of, above 0) to
    the last. It has run off if the likelihood ``lik`` is no lower at the
    limit, the others at the fit, to the accuracy of a grid (each on a grid
    planned for it). No parameters reach the limit, and it is not said that
    none do better."""
    from surpyval.multistate._truncation import _conditional_cov
    from surpyval.utils.no_maximum import warn_no_maximum
    from surpyval.utils.warnings import ignoring_warnings

    def value(models: list) -> float:
        if hasattr(lik, "plan"):  # (the reset clock has no grid)
            lik.plan(models)
        return float(lik.neg_ll(models))

    ends = np.array([times.min(), times.max()])
    gone = []
    with np.errstate(all="ignore"), ignoring_warnings():
        for h, model in enumerate(joint.models):
            first, last = np.ravel(model.Hf(ends))
            if not 0 < first <= last <= (1 + _NEARLY_FLAT) * first < np.inf:
                continue
            at = float(np.median(times))
            models = list(joint.models)
            own = value(models)
            models[h] = _AtOnce(model, at)
            limit = value(models)
            if limit <= own or _same(limit, own):
                gone.append((h, float(-np.expm1(-model.Hf(at))), own - limit))
    if not gone:
        return joint
    names = tm.transition_names()
    # (on the forward clock a unit that comes to the state later has no
    # hazard of that move any more)
    who, when = "a unit", "at once"
    if clock == "forward":
        who = "a unit that is in the state at the start of the clock"
        when = "then"
    warn_no_maximum(
        "the law of "
        + ", ".join(
            f"{names[h]} runs off to a limit, by which {who} makes that move "
            f"{when} (with the chance {p:.3g}) or never (the log-likelihood "
            f"{max(up, 0.0):.2g} higher there than at the fit)"
            for h, p, up in gone
        ),
        "Its estimates, standard errors (nan) and bounds mean nothing; the "
        "other transitions' standard errors are conditional on that law held "
        "at its estimate",
        "give that transition a distribution of one parameter (Exponential), "
        "leave it out of 'transitions', or add visits close to the start",
    )
    edges = np.r_[
        0, np.cumsum([len(m.covariance_names) for m in joint.models])
    ]
    held = np.zeros(int(edges[-1]), dtype=bool)
    for h, *_ in gone:
        held[edges[h] : edges[h + 1]] = True
    value(joint.models)  # (the grid planned at the fit, for the differences)
    cov = _conditional_cov(joint, held, lik.neg_ll)
    return replace(joint, cov=cov, maximum="no finite maximum")


def _warn_unbounded(what: str, stopped: bool, left: float) -> None:
    """The warning of a fit whose search was ``stopped`` at the most steps
    it is given, or whose likelihood is taken with an error of ``left`` in
    a step: its hazards grow without the data bounding them, or nearly."""
    from surpyval.utils.no_maximum import warn_unverified

    why = []
    if stopped:
        why.append(
            "the likelihood still rose, by little, when the search was "
            f"stopped after some {SEARCH_STEPS} steps"
        )
    if left > _LEFT:
        off = "is off by up to {:.1g}" if np.isfinite(left) else "is 0"
        why.append(
            "its hazards are so large, or change so fast, that the "
            f"likelihood {off.format(left)} in a step of time"
        )
    warn_unverified(
        what,
        ", and ".join(why),
        "visits that are far apart for how fast units move, or few of them, "
        "do not tell the hazards: leave out a covariate or a transition, use "
        "a simpler distribution (Exponential), or visit more often",
    )


def _warn_beside(higher: float) -> None:
    """The warning of a fit beside which a search ran off to something
    ``higher``."""
    warn_local_maximum(
        "from another start the search ran off, or did not end at a peak, "
        f"with a log-likelihood {higher:.3g} higher where it ended",
        "The estimates are those of the ordinary peak, and the likelihood "
        "may have no highest point",
        "take more visits, or closer together, or use a simpler "
        "distribution (Exponential)",
    )


def _times_told_of(pdata: Any, clock: str) -> npt.NDArray:
    """The times since the start (forward clock), or since a visit (reset), at
    which visits were made."""
    if clock == "forward":
        return pdata.x[pdata.x > 0]
    ends = pdata.intervals()
    return pdata.x[ends] - pdata.x[ends - 1]


def _same(one: float, other: float) -> bool:
    """Whether two values of a log-likelihood on two grids are the same to the
    accuracy of a grid."""
    return abs(one - other) <= 10.0 * PANEL_TOL * (1.0 + abs(other))


#: What a search raises that cannot be made from its start.
_NOT_MADE = (ValueError, ArithmeticError)
#: The most work of a search that a doubt calls for on the reset clock, in what
#: the first took.
_AS_MUCH_AGAIN = 2
#: On the forward clock the most of the first search and of the whole fit, in
#: what the first took on its first two grids. (One that runs off could go on
#: for minutes after them, on ever finer grids, for a thousandth of the
#: log-likelihood.)
_OF_THE_FIRST, _OF_ALL = 1.25, 1.5
#: Of each further search there, at least this much: a few seconds.
_AT_LEAST = 500_000


class _Work:
    """The work of a search, its calls of the likelihood by the nodes of the
    grid at each (1 without a grid), and the ``most`` that it may be
    (``None``: as much as it takes). With ``ends`` the search after its first
    two grids is given an end (:meth:`first_done`)."""

    def __init__(self, most: "int | None" = None, ends: bool = False) -> None:
        self.done, self.two, self.most, self.ends = 0, 0, most, ends

    def count(self, lik: Any) -> Any:
        """``lik``, its work counted."""
        neg_ll = lik.neg_ll

        def counted(models: list) -> float:
            nodes = getattr(lik, "nodes", None)
            self.done += 1 if nodes is None else int(nodes.size)
            return neg_ll(models)

        lik.neg_ll = counted
        return lik

    def first_done(self) -> None:
        """The searches on the first two grids are made."""
        if self.ends:
            self.two = self.done
            self.most = int(_OF_THE_FIRST * self.done)

    def spent(self) -> bool:
        return self.most is not None and self.done >= self.most

    def for_others(self) -> int:
        """The most work of the searches after this one: of each of them on
        the reset clock, of all on the forward one (:meth:`after`)."""
        if self.ends:
            return int(_OF_ALL * (self.two or self.done)) - self.done
        return _AS_MUCH_AGAIN * self.done

    def after(self, others: list) -> "_Work":
        """The work of one more search after the ``others``."""
        most = self.for_others()
        if self.ends:
            most -= sum(one.done for one in others)
            most = max(most, _AT_LEAST)
        return _Work(most)


def _the_lost_rates(
    model: Any,
    t: npt.NDArray,
    rates: npt.NDArray,
    Hf: Callable[[npt.NDArray], npt.NDArray],
) -> npt.NDArray:
    """``rates``, the hazards of ``model`` at the times ``t``, with those that
    a Weibull law lost found from its cumulative hazard (``Hf(k)``, of the
    times ``t[k]``).

    Where a Weibull law runs off (``alpha`` near 1e300, ``beta`` near 1e-28),
    ``beta / alpha`` is 0 and the power that it multiplies infinite, so the
    product is not a number, though the law and its cumulative hazard ``H``
    are: the hazard is ``beta / t * H``, with proportional hazards and
    accelerated failure times as without covariates (at 0, infinite with
    ``beta`` below 1 and 0 above it). Every other law's ``nan`` is kept, and
    refused by who asked."""
    lost = np.flatnonzero(np.isnan(rates) & (t >= 0))
    if not lost.size:
        return rates
    if getattr(model, "dist", None) is not Weibull:
        return rates
    kind = getattr(model, "kind", None)
    if kind is None:
        plain = model.gamma == 0 and model.lfp_p == 1 and model.f0 == 0
        if not plain:
            return rates
    elif kind not in ("Proportional Hazard", "Accelerated Failure Time"):
        return rates
    params = model.params if kind is None else model.dist_params
    out = rates.copy()
    beta = float(params[1])
    later = lost[t[lost] > 0]
    out[lost] = np.inf if beta < 1 else 0.0
    # (in this order: beta / t can be past the largest number)
    out[later] = beta * np.asarray(Hf(later), dtype=float) / t[later]
    return out


def _on_its_grid(
    lik: Any,
    models: list,
    what: str,
    units: "npt.NDArray | None",
    work: _Work,
) -> tuple[list, int]:
    """The answer of a search of the likelihood ``lik`` from ``models``, on a
    grid planned at that answer, and the steps left for a last search.

    A grid is right where it was planned, and a search can go far from there:
    so the grid is planned again at its answer, and the search goes on, until
    the likelihood there is the one that it was found by. Where that does not
    come to an end (a law that runs off to ever steeper steps), or its
    ``work`` is spent, the best of the answers is taken, each by a grid of its
    own."""
    from surpyval.multistate import _joint

    steps = SEARCH_STEPS
    best, least = models, np.inf
    before, lost = models, False
    lik.plan(models)
    # (the second grid is searched twice: a search that stops at a step of the
    # likelihood can get on from there)
    for search in range(_GRIDS + 1):
        if search == 2 and not lost:
            lik.plan(before)
        before = models
        joint = _joint.fit(
            models,
            lik.neg_ll,
            what,
            covariance=False,
            central=True,
            units=units,
            steps=steps,
            spent=work.spent,
        )
        if search == 2:
            work.first_done()
        stopped = joint.steps >= steps
        # (what is left of them, for the searches from its answer)
        steps = max(steps - joint.steps, _LAST_STEPS)
        models = joint.models
        lik.plan(models)
        value = float(lik.neg_ll(models))
        if value < least:
            best, least = models, value
        # (the grid of its start did not see that nothing seen has a chance
        # there: again from the last answer that has one, on the grid that
        # sees it; and nothing comes of a start that has none)
        lost = not np.isfinite(value)
        if lost and joint.steps > 0 and not work.spent():
            models = best if np.isfinite(least) else before
            continue
        if lost or _same(value, joint.neg_ll) or work.spent():
            break
        # (nor for ever after an answer that runs off)
        if search >= 2 and stopped:
            break
    if lost or least < value - 1e-6:
        models = best
        lik.plan(models)
    return models, steps


def _off_its_grid(lik: Any, joint: Any) -> tuple[float, float]:
    """What the negative log-likelihood of the fit ``joint`` is off by on the
    grid that it was found on, against one planned at its estimates, and its
    value there: 0 within the accuracy of a grid, and infinite where it is not
    a number there."""
    lik.plan(joint.models)
    own = float(lik.neg_ll(joint.models))
    if not np.isfinite(own):
        return np.inf, np.inf
    if _same(own, joint.neg_ll):
        return 0.0, own
    return abs(own - joint.neg_ll), own


class _PanelFit:
    """The fit to states seen at visits that the parametric panel models
    share (with or without covariates): the likelihood on either clock,
    the joint search and what is counted."""

    _panel: Any
    _regression: bool
    _joint: Any

    #: On the reset clock in a model with cycles: the most moves counted
    #: between two visits, the tolerance on what that leaves out, and the
    #: largest share left out of any gap at the estimate (0 without
    #: cycles or on the forward clock, where nothing is left out).
    max_moves: int = MAX_MOVES
    truncation_tol: float = TRUNCATION_TOL
    truncation_error: float = 0.0
    _omitted: list

    def _warn_lr_search(
        self,
        what: str,
        est: npt.NDArray,
        span: npt.NDArray,
        alpha_ci: float,
        bound: str,
    ) -> None:
        """Warn, once a call, that the likelihood-ratio search may stop
        short of its region (``_bounds.warn_may_stop_short``, #2016)."""
        from surpyval.multistate._bounds import warn_may_stop_short

        warn_may_stop_short(
            (
                "a state occupation probability"
                if what == "P"
                else "an expected length of stay"
            ),
            (est > 0) & (est < span),
            alpha_ci,
            bound,
            getattr(self, "_fitters", None) is not None,
        )

    @classmethod
    def _likelihood(
        cls,
        pdata: Any,
        fitters: list,
        clock: str,
        max_moves: int = MAX_MOVES,
    ) -> Any:
        from surpyval.multistate import _panel_likelihood as pl

        pattern, rows = _patterns(pdata)
        Hf = cls._Hf  # type: ignore[attr-defined]

        def hazard(m: Any, t: npt.NDArray, rate: bool, p: int) -> Any:
            t = np.asarray(t, dtype=float)
            at, z = t.ravel(), rows[p]
            out = np.asarray(Hf(m, at, z, rate), dtype=float)
            if rate:
                out = _the_lost_rates(
                    m, at, out, lambda k: Hf(m, at[k], z, False)
                )
            return out.reshape(t.shape)

        if clock == "reset":
            _check_reset(
                fitters, pdata.tm, "model" if cls._regression else "dist"
            )
            return pl.ResetPanelLikelihood(
                pdata, hazard, pattern, cls._batched(rows), max_moves
            )

        names = pdata.tm.transition_names()

        def hazards(models: list, p: int) -> Any:
            def H(t: npt.NDArray, rate: bool) -> npt.NDArray:
                out = np.empty((t.size, len(models)))
                with np.errstate(all="ignore"):
                    for h, m in enumerate(models):
                        out[:, h] = np.ravel(hazard(m, t, rate, p))
                return out

            return TransitionHazards(H, models, names, fitting=True)

        one = cls._batched(rows)

        def batched(
            models: list, t: npt.NDArray, p: npt.NDArray, rate: bool
        ) -> npt.NDArray:
            out = np.empty((t.size, len(models)))
            with np.errstate(all="ignore"):
                for h, m in enumerate(models):
                    out[:, h] = np.ravel(one(m, t, p, rate))
            return out

        lik = pl.ForwardPanelLikelihood(
            pdata,
            hazards,
            _lows(fitters),
            PANEL_TOL,
            pattern,
            None if one is None else batched,
        )
        lik.together = lambda draws, p: Together(draws, rows[p], Hf)
        return lik

    @classmethod
    def _batched(cls, rows: npt.NDArray) -> Any:
        """``hazard(model, t, p, rate)`` of a model with covariates: the
        transition's hazards at the times ``t`` for the covariate rows
        ``rows[p]`` in one evaluation (``None`` without covariates)."""
        if not cls._regression:
            return None

        def hazard(
            model: Any, t: npt.NDArray, p: npt.NDArray, rate: bool
        ) -> npt.NDArray:
            f = model.hf if rate else model.Hf
            out = np.asarray(f(t, rows[p]), dtype=float)
            if rate:
                out = _the_lost_rates(
                    model, t, out, lambda k: model.Hf(t[k], rows[p[k]])
                )
            return out

        return hazard

    @classmethod
    def _search(
        cls,
        pdata: Any,
        fitters: list,
        clock: str,
        models: list,
        max_moves: int = MAX_MOVES,
        alone: "list | None" = None,
        work: "_Work | None" = None,
    ) -> Any:
        """The joint fit from the starting ``models``. ``alone`` are the
        transitions' own fits, where the likelihood is their product. Where
        its ``work`` is spent it is the best that it has come to, a peak or
        not by the same check."""
        from surpyval.multistate import _joint

        work = work or _Work()
        lik = work.count(cls._likelihood(pdata, fitters, clock, max_moves))
        what = f"The fit of {cls.__name__}"
        units = None
        if cls._regression:
            units = _joint.coefficient_units(
                models, pdata.Z[pdata.intervals() - 1], pdata.x
            )
        steps = SEARCH_STEPS
        if clock == "forward":
            models, steps = _on_its_grid(lik, models, what, units, work)

        def last(steps: int) -> Any:
            return _joint.fit(
                models,
                lik.neg_ll,
                what,
                float(pdata.intervals().size),
                central=True,
                units=units,
                steps=0 if work.spent() else steps,
                spent=work.spent,
            )

        joint = last(steps)
        stopped = joint.steps >= steps
        joint = flag_run_off(joint, lik.neg_ll, pdata.tm, what)
        left = getattr(lik, "left", 0.0)
        if clock == "forward":
            # (by a likelihood of its own: this one keeps its grid)
            fresh = work.count(
                cls._likelihood(pdata, fitters, clock, max_moves)
            )
            off, value = _off_its_grid(fresh, joint)
            if off > 0.0 and lik.neg_ll(models) < value:
                # (it left the grid for something worse than it began at)
                run_off = joint.maximum == "no finite maximum"
                joint = last(0)
                off, value = _off_its_grid(fresh, joint)
                if run_off:
                    joint = replace(joint, maximum="unverified")
            if off > 0.0 and np.isfinite(value):
                joint = replace(joint, neg_ll=value)
            left = max(left, off)
        if joint.maximum != "no finite maximum" and not cls._regression:
            joint = flag_at_once(
                joint,
                cls._likelihood(pdata, fitters, clock, max_moves),
                pdata.tm,
                _times_told_of(pdata, clock),
                clock,
            )
        if joint.maximum != "no finite maximum" and left > _LEFT:
            joint = replace(joint, maximum="unverified")
        if joint.maximum == "unverified":
            if stopped or left > _LEFT:
                _warn_unbounded(what, stopped, left)
            else:
                _joint.warn_not_definite(what, joint.step is not None)
        if cls._regression:
            from surpyval.multistate._ridge import flag_ridge, visit_moves

            joint = flag_ridge(
                joint, visit_moves(pdata, clock), lambda h, last: [lik.neg_ll]
            )
        # (the proofs are of our hazards: ``_Hf``)
        ours = f"{cls.__module__}.".startswith("surpyval.")
        if joint.maximum == reached(True) and ours:
            gap = _constant_rates.panel_gap(
                pdata, joint.models, -joint.neg_ll, alone
            )
            joint = _constant_rates.prove_joint(joint, gap)
        return joint

    @classmethod
    def _searched(
        cls,
        pdata: Any,
        fitters: list,
        clock: str,
        rates: Callable[[], list],
        middle: Callable[[], list],
        max_moves: int,
        alone: "list | None",
    ) -> Any:
        """The joint fit from the starting models by constant intensities
        (``rates``; the transitions' own fits, ``alone``, where the likelihood
        is their product), or a higher one from another start: from the
        intensities where the first search for them ends, if further searches
        have changed them, and from ``middle`` where that leaves a doubt."""
        found: list = []
        every = every_start_active()
        ends = clock == "forward" and not every

        def search(start: list, work: _Work) -> None:
            with collecting_warnings() as said:
                joint = cls._search(
                    pdata, fitters, clock, start, max_moves, alone, work
                )
            if work.spent() and ends and joint.maximum in PASSED_CHECKS:
                # (on its way to a peak, where the checks can pass before it
                # is there: it goes on to its end; one whose checks do
                # not pass there is stopped, and says so. One that cannot go on
                # stays where it is)
                with suppress(*_NOT_MADE), collecting_warnings() as more:
                    joint = cls._search(
                        pdata, fitters, clock, joint.models, max_moves, alone
                    )
                    said = more
            found.append((joint, said))

        start = alone if alone and not cls._regression else rates()
        starts = [start]
        once = alone is not None or estimates_only_active()
        if not once:
            # (first: the others are given an end by its work)
            starts = _of_one_search(rates, start) + starts
        # (a clean stop is seldom beaten: maximum_check() asks, and then each
        # search is made to its end)
        first = _Work(ends=ends)
        # (one that cannot be made takes nothing from another)
        with suppress(*(_NOT_MADE if len(starts) > 1 else ())):
            search(starts[0], first)
        others: list = []

        def another(start: list) -> None:
            others.append(_Work() if every else first.after(others))
            search(start, others[-1])

        for other in starts[1:]:
            with suppress(*(_NOT_MADE if found else ())):
                another(other)
        doubt = all(one.maximum not in PASSED_CHECKS for one, _ in found)
        if not once and (doubt or every):
            for other in middle():
                with suppress(*_NOT_MADE):
                    another(other)
        # (the first, but for one that is higher: and an ordinary answer, where
        # the first is one, as a fit that runs off says nothing of the hazards)
        joint, said = found[0]
        above = joint.neg_ll  # (of an end that is higher, and passed over)
        for beside in found[1:]:
            if not beside[0].neg_ll < joint.neg_ll - 1e-6:
                continue
            if (
                beside[0].maximum in PASSED_CHECKS
                or joint.maximum not in PASSED_CHECKS
            ):
                joint, said = beside
            else:
                above = min(above, beside[0].neg_ll)
        higher = joint.neg_ll - above
        if higher > 1e-6 and joint.maximum == reached(True):
            joint = replace(joint, maximum="local maximum")
            _warn_beside(higher)
        for w in said:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        return joint

    @classmethod
    def _middle_starts(
        cls, spells: Any, fitters: list, clock: str, Z: Any = None
    ) -> list:
        """Another start of the search, in a list: each distribution fitted
        to the moves put half way between the visits (``spells``), whose
        shapes are nearer the answer's than an exponential's. Where some
        transition has no such fit (a move never seen, one time of all the
        moves), all start from the rate of their moves over the time in their
        state. Empty where the distributions have no shape."""
        if _constant_rates.constant_fitters(fitters):
            return []
        fit = cls._fit_transitions  # type: ignore[attr-defined]
        tm = spells.tm
        rows = np.zeros((spells.x.size, 0)) if Z is None else Z
        with fit_anyway(), quiet_maximum_warnings(), ignoring_warnings():
            try:
                models = fit(spells, rows, fitters, clock)
                return [[models[pair] for pair in tm.transitions]]
            except _NOT_MADE:
                pass
            try:
                return [_counted_starts(spells, fitters, Z)]
            except _NOT_MADE:
                return []

    def _refit_panel(self, pdata: Any) -> Any:
        """The model fitted again, as it was, to the visits ``pdata``
        (for the bootstrap; their covariates coarsened again as ``fit``
        did, from the values before coarsening)."""
        names: tuple = ()
        if self._regression:
            names = (list(self.covariate_names),)  # type: ignore
            rule = getattr(self, "_coarsen", None)
            if rule is not None:
                pdata = replace(pdata, Z=_coarsen(pdata.Z, *names, rule)[0])
        return type(self)._fit_panel(  # type: ignore[attr-defined]
            pdata,
            self._fitters,  # type: ignore[attr-defined]
            self.clock,  # type: ignore[attr-defined]
            *names,
            self.max_moves,
            self.truncation_tol,
        )

    def _panel_likelihood(self) -> Any:
        """The likelihood the model was fitted by (on the forward clock,
        its grid planned at the fitted models)."""
        models = self._models()  # type: ignore[attr-defined]
        lik = self._likelihood(
            self._panel,
            [m.dist for m in models],
            self.clock,  # type: ignore[attr-defined]
            self.max_moves,
        )
        if self.clock == "forward":  # type: ignore[attr-defined]
            lik.plan(models)
        return lik

    def _check_truncation(self) -> None:
        """At the estimate: what counting at most ``max_moves`` moves
        between two visits leaves out of each gap (reset clock, cycles),
        with a warning where it is above ``truncation_tol``."""
        self._omitted = []
        self.truncation_error = 0.0
        if self.clock != "reset":  # type: ignore[attr-defined]
            return
        lik = self._panel_likelihood()
        if not lik.cyclic:
            return
        self._omitted = lik.omitted(self._models())  # type: ignore
        if not self._omitted:
            return
        values = np.array([v for _, v in self._omitted])
        # NaN where a gap's left-out chance cannot be computed (fitted
        # hazards so extreme that the count of moves is not a number):
        # the error is then unknown, NaN, and the warning says so
        self.truncation_error = float(np.max(values))
        unknown = ~np.isfinite(values)
        over = (values > self.truncation_tol) & ~unknown
        if np.any(over) or np.any(unknown):
            from surpyval.utils.warnings import caller_stacklevel

            p = self._panel
            if np.any(over):
                row, worst = self._omitted[
                    int(np.argmax(np.where(over, values, -np.inf)))
                ]
                most = (
                    f"leaves out more than {self.truncation_tol:g} of the "
                    f"chance of {int(over.sum())} of the {values.size} "
                    f"gaps: the most, {worst:.3g}, for unit "
                    f"{p.ids[p.unit[row]]!r} between {p.x[row - 1]:g} and "
                    f"{p.x[row]:g}. Those gaps' factors may be short by up "
                    "to that"
                )
            else:
                most = (
                    f"leaves out at most {self.truncation_tol:g} of the "
                    "chance of each gap whose share it can compute"
                )
            if np.any(unknown):
                row = self._omitted[int(np.flatnonzero(unknown)[0])][0]
                most += (
                    f"; for {int(unknown.sum())} of the {values.size} gaps "
                    "(the first for unit "
                    f"{p.ids[p.unit[row]]!r} between {p.x[row - 1]:g} and "
                    f"{p.x[row]:g}) the share left out cannot be computed, "
                    "as the fitted hazards are extreme there (check that "
                    "the fit reached its maximum)"
                )
            warnings.warn(
                f"Counting at most {self.max_moves} moves between two "
                f"visits {most}: refit with a larger max_moves (such as "
                f"{self.max_moves + 1}); model.truncation_errors lists "
                "every gap.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )

    def _check_moves(self) -> None:
        """A warning where a transition has fewer than ``FEW_MOVES``
        observed moves (:func:`observed_moves`): its Wald bounds are then
        unreliable."""
        tm = self._panel.tm
        counts = observed_moves(self._panel)
        few = np.flatnonzero(counts < FEW_MOVES)
        if few.size == 0:
            return
        from surpyval.multistate._bounds import lr_gap
        from surpyval.utils.warnings import caller_stacklevel

        names = tm.transition_names()
        listed = ", ".join(f"{names[k]} {counts[k]}" for k in few)
        # (a transition whose model refuses the likelihood ratio as a
        # documented gap: the bootstrap alone is named)
        use = (
            "method='bootstrap'"
            if lr_gap(self) is not None
            else "method='lr' or method='bootstrap'"
        )
        warnings.warn(
            f"{few.size} of the {counts.size} transitions had fewer than "
            f"{FEW_MOVES} observed moves (a unit seen in the first state "
            f"at one visit and in the second at the next): {listed}. "
            "Their parameters' standard errors and the Wald bounds built "
            "on them (cb, length_of_stay_cb) are unreliable with so few; "
            f"in simulation 95% bounds on a transition's parameters covered "
            f"as little as 74% below {FEW_MOVES}, and at least 92% from "
            f"{FEW_MOVES} up. Use {use} for "
            "cb and length_of_stay_cb, or add units or follow-up.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    @property
    def truncation_errors(self) -> Any:
        """A table of the gaps between visits (``unit``, ``start``,
        ``end``) and, for each, ``omitted``: the chance, given what was
        seen before the gap and at the estimate, of more than
        ``max_moves`` moves in it, which the likelihood leaves out (on
        the reset clock in a model with a way back; empty otherwise).
        Largest first."""
        import pandas as pd

        p = self._panel
        rows = np.array([r for r, _ in self._omitted], dtype=int)
        table = pd.DataFrame(
            {
                "unit": [p.ids[p.unit[r]] for r in rows],
                "start": p.x[rows - 1] if rows.size else [],
                "end": p.x[rows] if rows.size else [],
                "omitted": [v for _, v in self._omitted],
            }
        )
        return table.sort_values(
            "omitted", ascending=False, kind="stable"
        ).reset_index(drop=True)

    def _truncation_dict(self) -> dict:
        return {
            "max_moves": int(self.max_moves),
            "truncation_tol": float(self.truncation_tol),
            "truncation_error": float(self.truncation_error),
            "omitted": [[int(r), float(v)] for r, v in self._omitted],
        }

    def _truncation_from_dict(self, model_dict: dict) -> None:
        self.max_moves = int(model_dict.get("max_moves", MAX_MOVES))
        self.truncation_tol = float(
            model_dict.get("truncation_tol", TRUNCATION_TOL)
        )
        self.truncation_error = float(model_dict.get("truncation_error", 0))
        self._omitted = [
            (int(r), float(v)) for r, v in model_dict.get("omitted", [])
        ]

    @property
    def n_obs(self) -> int:
        """The number of gaps between visits (the ``n`` of :meth:`bic`)."""
        return int(self._panel.intervals().size)

    def _ic_terms(self) -> tuple[int, float]:
        return self._joint.k, float(self.n_obs)

    def bic(self) -> float:
        """The Bayesian information criterion, ``2 neg_ll + K ln(n)``,
        ``n`` the number of gaps between visits (:attr:`n_obs`), as
        ``PanelMultiState`` counts them."""
        return super().bic()  # type: ignore[misc]

    def _panel_dict(self) -> dict:
        """The visits, as :meth:`to_dict` saves them."""
        from surpyval.multistate.panel import OBSTYPES

        p = self._panel
        return {
            "x": p.x.tolist(),
            "s": [to_native(v) for v in p.labels],
            "i": [to_native(p.ids[u]) for u in p.unit],
            "obstype": [OBSTYPES[k] for k in p.kind],
            "censored": {
                str(to_native(k)): [to_native(v) for v in states]
                for k, states in p.censored.items()
            },
            "censored_codes": [to_native(k) for k in p.censored],
            "exact_entry": [to_native(v) for v in p.exact_entry],
        }

    @staticmethod
    def _panel_from_dict(model_dict: dict, tm: Any, Z: Any) -> Any:
        from surpyval.multistate.panel import _check_panel
        from surpyval.univariate.competing_risks.labels import (
            label_from_native,
        )

        codes = model_dict.get("censored_codes", [])
        cens = {
            label_from_native(code): [
                label_from_native(v) for v in model_dict["censored"][str(code)]
            ]
            for code in codes
        }
        # (each row's obstype was saved as fitted: an exact entry stays one)
        return _check_panel(
            model_dict["x"],
            [label_from_native(v) for v in model_dict["s"]],
            [label_from_native(v) for v in model_dict["i"]],
            Z,
            model_dict["obstype"],
            tm,
            cens or None,
            [label_from_native(v) for v in model_dict["exact_entry"]] or None,
            None,
        )


class ParametricPanelMultiState(_PanelFit, ParametricMultiState):
    r"""
    A parametric multi-state model fitted to states seen only at visits
    (panel data): a parametric distribution for each transition's
    hazard, so that the intensities can rise or fall with time (a
    Weibull per transition, say), where
    :class:`~surpyval.multistate.PanelMultiState` holds them constant.

    The visits are the data of ``PanelMultiState`` (the time of each
    visit, the state seen, the unit, how it was seen); the fitted model
    is a :class:`~surpyval.multistate.ParametricMultiState`, with all of
    its predictions and bounds.

    With ``clock="forward"`` (the default) each hazard is a function of
    the time since the start (a non-homogeneous Markov model). The
    likelihood of a unit is the product over the gaps between its visits
    of the chance of going from the state seen at one visit to the state
    seen at the next, :math:`P(t_{j-1}, t_j)`, from the Kolmogorov
    forward equations by product integration (on a grid fixed for the
    search: every visit time, and the points between them that the
    accuracy needs at the starting values, chosen again at the estimate
    and the search repeated). With exponential distributions it is
    ``PanelMultiState``'s fit.

    With ``clock="reset"`` each hazard is a function of the time spent in
    the current state (a semi-Markov model). The time a state was entered
    is then not seen either, so the likelihood integrates over it (and
    over the entry into every state the unit may have passed through
    unseen between two visits). Each unit is taken to have entered its
    first state at its first visit. In a progressive model (no state can
    be come back to) every path between two visits is counted; with a
    way back (recovery) their number is unbounded, and the paths of at
    most ``max_moves`` moves (default 3) are counted, what the others
    would add checked gap by gap at the estimate (``truncation_errors``)
    with a warning where it is above ``truncation_tol``.

    A transition with fewer than 15 observed moves (a unit seen in its
    first state at one visit and in its second at the next) is named in
    a warning: in simulation the 95% Wald bounds on a transition's
    parameters covered as little as 74% of the time below that, and at
    least 92% from 15 up. ``cb`` and ``length_of_stay_cb`` also take
    ``method='lr'``, the profile likelihood of the visits over every
    transition's parameters, and ``method='bootstrap'``, the percentile
    interval over refits to the subjects resampled with all their
    visits. The likelihood-ratio bound can stop short of its region (the
    search does not find every extreme) and says so in a warning.

    Every transition is fitted at once (BFGS on the log of positive
    parameters, from each distribution fitted to the exponential of a
    time-homogeneous fit), with the covariance from the whole
    likelihood's Hessian. A transition whose hazard runs to 0 (the
    likelihood with it at 0 at least the fit's, the maximum then on that
    edge) makes the fit's ``maximum`` ``"no finite maximum"``, with a
    warning naming it; a transition with no move seen is not at 0 by
    itself, as a unit can make it unseen between visits.

    Call the class method ``ParametricPanelMultiState.fit`` (or
    ``fit_from_df``); it returns a fitted instance.

    References
    ----------
    Titman, A. C. (2011). "Flexible nonhomogeneous Markov models for
    panel observed data", *Biometrics*, 67(3), 780-787.

    Kalbfleisch, J. D. and Lawless, J. F. (1985). "The analysis of panel
    data under a Markov assumption", *Journal of the American
    Statistical Association*, 80(392), 863-871.
    """

    _panel: Any

    @classmethod
    @takes_unit
    @refuses_misclassification
    @refuses_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        s: npt.ArrayLike,
        i: npt.ArrayLike,
        obstype: npt.ArrayLike | None = None,
        transitions: Any = None,
        dist: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
    ) -> ParametricPanelMultiState:
        """
        Fit a parametric distribution to each transition of states seen
        at visits.

        Parameters
        ----------
        x, s, i, obstype, transitions, censored, exact_entry
            The visits, as for :meth:`PanelMultiState.fit
            <surpyval.multistate.PanelMultiState.fit>`: the time of each
            (``x``), the state seen (``s``, or a code from ``censored``),
            the unit (``i``), how it was seen (``obstype``: ``'panel'``,
            ``'exact'`` or ``'exact_entry'``) and the allowed transitions
            (needed).
        dist : ParametricFitter or dict, optional
            The distribution of every transition (default ``Weibull``),
            or a ``{(from, to): distribution}`` dict with one for each.
        clock : ('forward', 'reset'), str, optional
            The time scale of the hazards: the time since the start
            (``'forward'``, the default; a Markov model) or the time in
            the current state (``'reset'``; a semi-Markov model).
        max_moves : int, optional
            On the reset clock in a model with a way back to a state (an
            illness-death model with recovery, say), the most moves
            counted between two visits (default 3): the paths with more
            are left out of the likelihood. What they would add is
            checked at the estimate, gap by gap (``truncation_errors``,
            the largest as ``truncation_error``). Ignored otherwise,
            where every path is counted.
        truncation_tol : float, optional
            The share of a gap's chance that ``max_moves`` may leave out
            without a warning (default 1e-8).

        Returns
        -------
        ParametricPanelMultiState
            The fitted model.

        Examples
        --------
        >>> from surpyval import Exponential, Weibull
        >>> from surpyval.multistate import ParametricPanelMultiState
        >>> visits = dict(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
        ...        "ok", "worn", "failed", "ok", "ok", "worn", "ok", "ok",
        ...        "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ... )
        >>> model = ParametricPanelMultiState.fit(**visits, dist=Exponential)
        >>> model.params.round(3)
        array([0.658, 0.315])
        >>> model.occupancy(2.0, "worn").round(3)
        np.float64(0.507)

        With exponential distributions this is ``PanelMultiState``'s fit;
        the default, a Weibull per transition, lets each rate change with
        the time since the start (or, with ``clock="reset"``, with the
        time in the state).
        """
        from surpyval import Weibull
        from surpyval.multistate.panel import _check_panel

        _check_clock(clock)
        pdata = _check_panel(
            x, s, i, None, obstype, transitions, censored, exact_entry, None
        )
        fitters = _fitters(Weibull if dist is None else dist, pdata.tm, False)
        _check_truncation_options(max_moves, truncation_tol)
        return cls._fit_panel(
            pdata, fitters, clock, int(max_moves), float(truncation_tol)
        )

    @classmethod
    @takes_unit
    @refuses_misclassification
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        s_col: str,
        i_col: str,
        obstype_col: str | None = None,
        transitions: Any = None,
        dist: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
    ) -> ParametricPanelMultiState:
        """
        Fit the model to a DataFrame of visits, one row each; the columns
        are the arguments of :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import Exponential
        >>> from surpyval.multistate import ParametricPanelMultiState
        >>> df = pd.DataFrame({
        ...     "t": [0, 1, 2, 0, 2, 3, 0, 1, 3],
        ...     "state": ["ok", "worn", "failed", "ok", "worn", "failed",
        ...               "ok", "ok", "worn"],
        ...     "unit": [1, 1, 1, 2, 2, 2, 3, 3, 3],
        ... })
        >>> model = ParametricPanelMultiState.fit_from_df(
        ...     df, "t", "state", "unit",
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     dist=Exponential,
        ... )
        >>> model.transitions.transition_names()
        ['ok -> worn', 'worn -> failed']
        """
        return fit_from_columns(cls, locals())

    @classmethod
    @takes_unit
    @refuses_misclassification
    @refuses_surpyval_data
    def fit_bayes(
        cls,
        x: npt.ArrayLike,
        s: npt.ArrayLike,
        i: npt.ArrayLike,
        obstype: npt.ArrayLike | None = None,
        transitions: Any = None,
        dist: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
        *,
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
    ) -> Any:
        """
        Fit the model by Bayes' rule: priors on the transitions'
        parameters times the likelihood of the visits that :meth:`fit`
        maximises.

        At visits, the chance of what was seen over a gap depends on every
        transition's hazard, so all the parameters have one posterior
        together. With few visits, or few units seen to move, its
        credible intervals are what to use where the confidence bounds
        lean on more data than there are.

        Parameters
        ----------
        x, s, i, obstype, transitions, dist, clock, censored
            The visits and the model, as for :meth:`fit`.
        exact_entry, max_moves, truncation_tol
            As for :meth:`fit`.
        priors : optional
            One set of priors for every transition (``{"alpha": ...,
            "beta": ...}``), or a set a transition, ``{(from, to):
            {...}}``. Each is on the parameter as the model reports it.
            **Every parameter needs a prior**, except the rate of an
            Exponential transition where the posterior is proven to be
            proper without one: a state that cannot be come back to, in
            which some unit was seen at two visits running, with a move
            out of it that something seen cannot be explained without,
            and only plain visits (no exactly timed moves or censoring
            codes). Such a rate given none is flat on its log. Otherwise
            the visits can leave a parameter undetermined (a hazard of 0,
            or one without end, explains them as well), and the fit is
            refused, naming it.
        method : ('auto', 'grid', 'laplace'), str, optional
            ``'auto'`` (the default) is the grid for one free parameter
            and the Laplace approximation beyond, its draws reweighted by
            the exact posterior; ``'grid'`` computes the posterior exactly
            for up to three free parameters, at tens of thousands of
            likelihoods.
        points : int, optional
            The grid's starting points per parameter.

        Returns
        -------
        surpyval.multistate.panel_bayes.BayesianPanelMultiState
            With ``occupancy`` and ``length_of_stay`` for a new unit
            (posterior means), ``occupancy_cri`` and
            ``length_of_stay_cri``, ``param_cri((from, to), name)``,
            ``function_cri``, ``waic`` and ``loo``.

        Raises
        ------
        ValueError
            Where a parameter needs a prior and has none; and where the
            posterior is too far from normal for its reweighted draws to
            be trusted (a Pareto k above 0.7), saying what to do instead:
            there is then no interval.

        Examples
        --------
        >>> import surpyval as sp
        >>> from surpyval.multistate import (
        ...     ParametricPanelMultiState,
        ... )
        >>> model = ParametricPanelMultiState.fit_bayes(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn", "ok",
        ...        "worn", "failed", "ok", "ok", "worn", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     dist=sp.Exponential,
        ...     priors={"failure_rate": sp.prior.between(0.05, 2)})
        >>> model.occupancy_cri([1.0, 2.0], "worn").shape
        (2, 2)
        """
        from surpyval.multistate import panel_bayes

        return panel_bayes.fit(
            cls,
            dict(
                x=x,
                s=s,
                i=i,
                obstype=obstype,
                transitions=transitions,
                dist=dist,
                clock=clock,
                censored=censored,
                exact_entry=exact_entry,
                max_moves=max_moves,
                truncation_tol=truncation_tol,
            ),
            priors=priors,
            method=method,
            points=points,
        )

    @classmethod
    @takes_unit
    @refuses_misclassification
    def fit_bayes_from_df(
        cls,
        df: Any,
        x_col: str,
        s_col: str,
        i_col: str,
        obstype_col: str | None = None,
        transitions: Any = None,
        dist: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
        *,
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
    ) -> Any:
        """
        :meth:`fit_bayes` on a DataFrame of visits, one row each, the
        columns named as :meth:`fit_from_df` names them. ``priors``,
        ``method`` and ``points`` are :meth:`fit_bayes`'s.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.multistate import (
        ...     ParametricPanelMultiState,
        ... )
        >>> df = pd.DataFrame({
        ...     "t": [0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2],
        ...     "state": ["ok", "worn", "failed", "ok", "worn", "failed",
        ...               "ok", "ok", "worn", "ok", "ok"],
        ...     "unit": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        ... })
        >>> model = ParametricPanelMultiState.fit_bayes_from_df(
        ...     df, "t", "state", "unit",
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     dist=sp.Exponential,
        ...     priors={"failure_rate": sp.prior.between(0.05, 2)})
        >>> model.parameter_names[0]
        'ok -> worn: failure_rate'
        """
        return fit_from_columns(
            cls,
            locals(),
            "fit_bayes",
        )

    # -- fitting ------------------------------------------------------------

    @classmethod
    def _fit_panel(
        cls,
        pdata: Any,
        fitters: list,
        clock: str,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
    ) -> ParametricPanelMultiState:
        from surpyval.multistate import _panel_likelihood as pl

        spells = pl.midpoint_spells(pdata)
        cls._likelihood(pdata, fitters, clock)  # (its refusals first)
        _answers.refuse_lives(cls, pdata.tm, clock, fitters, pdata, None)
        alone = _constant_rates.one_way_fits(pdata, fitters, clock)
        joint = cls._searched(
            pdata,
            fitters,
            clock,
            lambda: _exponential_starts(pdata, fitters),
            lambda: cls._middle_starts(spells, fitters, clock),
            max_moves,
            alone,
        )
        out = cls()
        out.transitions = pdata.tm
        out.models = dict(zip(pdata.tm.transitions, joint.models))
        out.clock = clock
        out._data = spells
        out._Z = np.zeros((spells.x.size, 0))
        out._joint = joint
        out._panel = pdata
        # (how each transition was fitted, for the bootstrap's refits; not
        # saved by to_dict)
        out._fitters = list(fitters)
        out.max_moves = max_moves
        out.truncation_tol = truncation_tol
        out._setup()
        out._check_truncation()
        out._check_moves()
        return out

    # -- serialisation ------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, JSON-serialisable dict: the
        visits and each transition's fitted distribution, with the joint
        fit's covariance. The reloaded model predicts, and bounds,
        exactly as the original.
        """
        return stamp_schema(
            {
                "model": "ParametricPanelMultiState",
                "transitions": self.transitions.to_dict(),
                **self._panel_dict(),
                "clock": self.clock,
                "models": [m.to_dict() for m in self._models()],
                "joint": self._joint.to_dict(),
                **self._truncation_dict(),
            }
        )

    @classmethod
    def from_dict(cls, model_dict: dict) -> ParametricPanelMultiState:
        """Rebuild the model from :meth:`to_dict`."""
        from surpyval.multistate import _panel_likelihood as pl
        from surpyval.multistate._joint import JointFit
        from surpyval.multistate.transitions import TransitionMatrix
        from surpyval.univariate.parametric.parametric import Parametric

        require_model_tag(
            model_dict,
            "ParametricPanelMultiState",
            "a parametric multi-state model of panel data",
        )
        tm = TransitionMatrix.from_dict(model_dict["transitions"])
        pdata = cls._panel_from_dict(model_dict, tm, None)
        out = cls()
        out.transitions = tm
        out.models = {
            pair: Parametric.from_dict(sub)
            for pair, sub in zip(tm.transitions, model_dict["models"])
        }
        out.clock = model_dict.get("clock", "forward")
        out._joint = JointFit.from_dict(model_dict["joint"], out._models())
        out._panel = pdata
        out._data = pl.midpoint_spells(pdata)
        out._Z = np.zeros((out._data.x.size, 0))
        out._truncation_from_dict(model_dict)
        out._setup()
        return out

    def __repr__(self) -> str:
        return "\n".join(
            self._repr_lines(
                "Parametric multi-state model of states seen at visits "
                "(a distribution per transition)"
            )
        )


class ParametricPanelMultiStateRegression(
    _PanelFit, ParametricMultiStateRegression
):
    r"""
    A parametric multi-state regression fitted to states seen only at
    visits (panel data): a parametric regression for each transition's
    hazard (a Weibull proportional hazards model per transition, say),
    the panel twin of
    :class:`~surpyval.multistate.ParametricMultiStateRegression`.

    The visits are the data of
    :class:`~surpyval.multistate.PanelMultiStateRegression`, with one
    row of covariates per visit: those of a row hold over the gap that
    starts at it, until the unit's next visit (as in R ``msm``). The
    fitted model is a ``ParametricMultiStateRegression``, with all of its
    predictions and bounds for given covariates.

    On the forward clock (the default; a non-homogeneous Markov model)
    a gap's factor is an element of :math:`P(t_{j-1}, t_j \mid z)`, the
    transition probabilities for the gap's covariates :math:`z`, by
    product integration on a grid of their own for each distinct row of
    covariates (refined at the starting values, again at the estimate).
    On the reset clock (a semi-Markov model) the unit is carried over its
    unknown entry times as in :class:`ParametricPanelMultiState` (with a
    way back, up to ``max_moves`` moves between two visits), each gap's
    hazards those of its covariates. With ``ExponentialPH`` regressions
    both are ``PanelMultiStateRegression``'s fit.

    A transition with fewer than 15 observed moves is named in a warning,
    as for :class:`ParametricPanelMultiState`.

    Every transition is fitted at once (BFGS on central differences, each
    coefficient searched in its covariate's units, and a Newton step at
    the end), from regressions fitted to the exponentials of a
    ``PanelMultiStateRegression`` fit; the covariance is the inverse of
    the whole likelihood's numerical Hessian.

    A covariate measured at every visit (a different value at each) makes
    a row of covariates per gap and a slow fit; ``coarsen`` groups its
    values first, an approximation that is off by default.

    Call the class method ``ParametricPanelMultiStateRegression.fit`` (or
    ``fit_from_df``); it returns a fitted instance.

    References
    ----------
    Titman, A. C. (2011). "Flexible nonhomogeneous Markov models for
    panel observed data", *Biometrics*, 67(3), 780-787.

    Marshall, G. and Jones, R. H. (1995), "Multi-state models and
    diabetic retinopathy", *Statistics in Medicine*, 14(18), 1975-1983.
    """

    #: ``{name: (distinct values before, after)}`` for each covariate
    #: that ``coarsen`` grouped (empty when nothing was grouped).
    coarsened: dict = {}
    #: The visits before coarsening, and ``coarsen``, for the bootstrap's
    #: refits (``None`` for a model restored with ``from_dict``).
    _raw_panel: Any = None
    _coarsen: Any = None

    @classmethod
    @takes_unit
    @refuses_misclassification
    @refuses_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        s: npt.ArrayLike,
        i: npt.ArrayLike,
        obstype: npt.ArrayLike | None = None,
        transitions: Any = None,
        model: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
        coarsen: Any = None,
    ) -> ParametricPanelMultiStateRegression:
        """
        Fit a parametric regression to each transition of states seen at
        visits.

        Parameters
        ----------
        x, s, i, obstype, transitions, censored, exact_entry
            The visits, as for :meth:`PanelMultiState.fit
            <surpyval.multistate.PanelMultiState.fit>`: the time of each
            (``x``), the state seen (``s``, or a code from ``censored``),
            the unit (``i``), how it was seen (``obstype``) and the
            allowed transitions (needed).
        Z : array_like
            The covariates, one row per visit; a row's values hold until
            the unit's next visit. A table's column names name them.
            Missing values are refused.
        model : regression fitter or dict, optional
            The parametric regression of every transition (default
            ``WeibullPH``), such as ``ExponentialPH`` or ``WeibullAFT``,
            or a ``{(from, to): fitter}`` dict with one for each.
        clock : ('forward', 'reset'), str, optional
            The time scale of the hazards: the time since the start
            (``'forward'``, the default) or the time in the current state
            (``'reset'``).
        max_moves : int, optional
            On the reset clock in a model with a way back to a state (an
            illness-death model with recovery, say), the most moves
            counted between two visits (default 3): the paths with more
            are left out of the likelihood. What they would add is
            checked at the estimate, gap by gap (``truncation_errors``,
            the largest as ``truncation_error``). Ignored otherwise,
            where every path is counted.
        truncation_tol : float, optional
            The share of a gap's chance that ``max_moves`` may leave out
            without a warning (default 1e-8).
        coarsen : int, callable or dict, optional
            Group the values of continuous covariates before fitting, so
            that fewer distinct rows of covariates (and on the forward
            clock, fewer grids) are worked out: an approximation, off by
            default (``None``). A whole number ``k`` cuts every covariate
            with more than ``k`` distinct values into ``k`` bins of about
            equal counts at its quantiles (as ``pandas.qcut(z, k,
            duplicates="drop")``) and replaces each value by the mean of
            the values in its bin; a covariate with at most ``k`` values
            (an indicator, say) is left as it is. A function is applied
            to every covariate's column (an array of its values in, one
            of the same length out, such as ``lambda z: z.round(1)``).
            A dict ``{name: k or function}`` coarsens only the
            covariates it names. The fit is exactly the fit to the
            covariates grouped that way by hand; ``coarsened`` reports
            the distinct values of each grouped covariate before and
            after. Predictions take covariate values as given (measured,
            not grouped); ``to_dict`` saves the grouped ``Z``.

        Returns
        -------
        ParametricPanelMultiStateRegression
            The fitted model.

        Examples
        --------
        >>> from surpyval import ExponentialPH
        >>> from surpyval.multistate import (
        ...     ParametricPanelMultiStateRegression,
        ... )
        >>> model = ParametricPanelMultiStateRegression.fit(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4, 0, 1, 2,
        ...        4, 0, 2, 3, 0, 1, 3, 0, 2, 4, 0, 1, 3],
        ...     Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0,
        ...        0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "failed",
        ...        "ok", "worn", "failed", "ok", "worn", "worn", "ok", "ok",
        ...        "worn", "ok", "ok", "ok", "worn", "ok", "worn", "failed",
        ...        "ok", "ok", "worn", "ok", "worn", "failed", "ok", "ok",
        ...        "ok"],
        ...     i=[1] * 4 + [2] * 3 + [3] * 3 + [4] * 3 + [5] * 3 + [6] * 4
        ...     + [7] * 3 + [8] * 3 + [9] * 3 + [10] * 3,
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     model=ExponentialPH,
        ... )
        >>> model.betas.round(2)
        array([[ 0.91],
               [-0.27]])
        >>> model.occupancy(2.0, [1], "worn").round(3)
        np.float64(0.546)
        """
        from surpyval import WeibullPH
        from surpyval.multistate.panel import _check_panel
        from surpyval.multistate.regression import _covariates

        _check_clock(clock)
        if Z is None:
            raise ValueError(
                "Z is needed; without covariates use "
                "ParametricPanelMultiState."
            )
        pdata = _check_panel(
            x, s, i, Z, obstype, transitions, censored, exact_entry, None
        )
        _, names = _covariates(Z, pdata.x.size)
        raw = pdata.Z
        pdata.Z, coarsened = _coarsen(raw, names, coarsen)
        fitters = _fitters(
            WeibullPH if model is None else model, pdata.tm, True
        )
        _check_truncation_options(max_moves, truncation_tol)
        out = cls._fit_panel(
            pdata,
            fitters,
            clock,
            names,
            int(max_moves),
            float(truncation_tol),
        )
        out.coarsened = coarsened
        # (the visits before coarsening and the rule, for the bootstrap,
        # which coarsens each resample again as fit did)
        out._raw_panel = replace(pdata, Z=raw)
        out._coarsen = coarsen
        return out

    @classmethod
    @takes_unit
    @refuses_misclassification
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: Any,
        s_col: str,
        i_col: str,
        obstype_col: str | None = None,
        transitions: Any = None,
        model: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
        coarsen: Any = None,
    ) -> ParametricPanelMultiStateRegression:
        """
        Fit the model to a DataFrame of visits, one row each; ``Z_cols``
        names the covariate columns (a name or a list of them), and the
        other columns are the arguments of :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import ExponentialPH
        >>> from surpyval.multistate import (
        ...     ParametricPanelMultiStateRegression,
        ... )
        >>> df = pd.DataFrame({
        ...     "t": [0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2],
        ...     "state": ["ok", "worn", "failed", "ok", "worn", "failed",
        ...               "ok", "ok", "worn", "ok", "ok"],
        ...     "unit": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        ...     "heavy": [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0],
        ... })
        >>> model = ParametricPanelMultiStateRegression.fit_from_df(
        ...     df, "t", "heavy", "state", "unit",
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     model=ExponentialPH,
        ... )
        >>> model.covariate_names
        ['heavy']
        """
        return fit_from_columns(cls, locals(), read={"Z_cols": named_columns})

    @classmethod
    @takes_unit
    @refuses_misclassification
    @refuses_surpyval_data
    def fit_bayes(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        s: npt.ArrayLike,
        i: npt.ArrayLike,
        obstype: npt.ArrayLike | None = None,
        transitions: Any = None,
        model: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
        coarsen: Any = None,
        *,
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
    ) -> Any:
        """
        Fit the model by Bayes' rule: priors on the transitions'
        parameters times the likelihood of the visits that :meth:`fit`
        maximises.

        At visits, the chance of what was seen over a gap depends on every
        transition's hazard, so all the parameters have one posterior
        together. With few visits, or few units seen to move, its
        credible intervals are what to use where the confidence bounds
        lean on more data than there are.

        Parameters
        ----------
        x, Z, s, i, obstype, transitions, model, clock, censored
            The visits and the model, as for :meth:`fit`.
        exact_entry, max_moves, truncation_tol, coarsen
            As for :meth:`fit`.
        priors : optional
            One set of priors for every transition (``{"alpha": ...,
            "beta": ...}``), or a set a transition, ``{(from, to):
            {...}}``. Each is on the parameter as the model reports it.
            **Every parameter needs a prior**, except the rate of an
            Exponential transition where the posterior is proven to be
            proper without one: a state that cannot be come back to, in
            which some unit was seen at two visits running, with a move
            out of it that something seen cannot be explained without,
            and only plain visits (no exactly timed moves or censoring
            codes). Such a rate given none is flat on its log. Otherwise
            the visits can leave a parameter undetermined (a hazard of 0,
            or one without end, explains them as well), and the fit is
            refused, naming it.
            A coefficient given none is Normal with mean 0 and standard
            deviation 2.5 over its covariate's.
        method : ('auto', 'grid', 'laplace'), str, optional
            ``'auto'`` (the default) is the grid for one free parameter
            and the Laplace approximation beyond, its draws reweighted by
            the exact posterior; ``'grid'`` computes the posterior exactly
            for up to three free parameters, at tens of thousands of
            likelihoods.
        points : int, optional
            The grid's starting points per parameter.

        Returns
        -------
        surpyval.multistate.panel_bayes.BayesianPanelMultiStateRegression
            With ``occupancy`` and ``length_of_stay`` for a new unit
            (posterior means), ``occupancy_cri`` and
            ``length_of_stay_cri``, ``param_cri((from, to), name)``,
            ``function_cri``, ``waic`` and ``loo``.

        Raises
        ------
        ValueError
            Where a parameter needs a prior and has none; and where the
            posterior is too far from normal for its reweighted draws to
            be trusted (a Pareto k above 0.7), saying what to do instead:
            there is then no interval.

        Examples
        --------
        >>> import surpyval as sp
        >>> from surpyval.multistate import (
        ...     ParametricPanelMultiStateRegression,
        ... )
        >>> model = ParametricPanelMultiStateRegression.fit_bayes(
        ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4],
        ...     Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn", "ok",
        ...        "worn", "failed", "ok", "ok", "worn", "ok", "ok", "worn"],
        ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     model=sp.ExponentialPH,
        ...     priors={"failure_rate": sp.prior.between(0.05, 2),
        ...             "z0": sp.prior.between(-2, 2)})
        >>> model.occupancy_cri([1.0, 2.0], [1], "worn").shape
        (2, 2)
        """
        from surpyval.multistate import panel_bayes

        return panel_bayes.fit(
            cls,
            dict(
                x=x,
                Z=Z,
                s=s,
                i=i,
                obstype=obstype,
                transitions=transitions,
                model=model,
                clock=clock,
                censored=censored,
                exact_entry=exact_entry,
                max_moves=max_moves,
                truncation_tol=truncation_tol,
                coarsen=coarsen,
            ),
            priors=priors,
            method=method,
            points=points,
        )

    @classmethod
    @takes_unit
    @refuses_misclassification
    def fit_bayes_from_df(
        cls,
        df: Any,
        x_col: str,
        Z_cols: Any,
        s_col: str,
        i_col: str,
        obstype_col: str | None = None,
        transitions: Any = None,
        model: Any = None,
        clock: str = "forward",
        censored: dict | None = None,
        exact_entry: Any = None,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
        coarsen: Any = None,
        *,
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
    ) -> Any:
        """
        :meth:`fit_bayes` on a DataFrame of visits, one row each, the
        columns named as :meth:`fit_from_df` names them. ``priors``,
        ``method`` and ``points`` are :meth:`fit_bayes`'s, a coefficient
        named by its covariate's column.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.multistate import (
        ...     ParametricPanelMultiStateRegression,
        ... )
        >>> df = pd.DataFrame({
        ...     "t": [0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2],
        ...     "state": ["ok", "worn", "failed", "ok", "worn", "failed",
        ...               "ok", "ok", "worn", "ok", "ok"],
        ...     "unit": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
        ...     "heavy": [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0],
        ... })
        >>> model = ParametricPanelMultiStateRegression.fit_bayes_from_df(
        ...     df, "t", "heavy", "state", "unit",
        ...     transitions=[("ok", "worn"), ("worn", "failed")],
        ...     model=sp.ExponentialPH,
        ...     priors={"failure_rate": sp.prior.between(0.05, 2),
        ...             "heavy": sp.prior.between(-2, 2)})
        >>> model.parameter_names[0]
        'ok -> worn: failure_rate'
        """
        return fit_from_columns(
            cls,
            locals(),
            "fit_bayes",
            read={"Z_cols": named_columns},
        )

    # -- fitting ------------------------------------------------------------

    @classmethod
    def _fit_panel(
        cls,
        pdata: Any,
        fitters: list,
        clock: str,
        names: list,
        max_moves: int = MAX_MOVES,
        truncation_tol: float = TRUNCATION_TOL,
    ) -> ParametricPanelMultiStateRegression:
        from surpyval.multistate import _panel_likelihood as pl

        units: list = []
        spells = pl.midpoint_spells(pdata, units)
        cls._likelihood(pdata, fitters, clock)  # (its refusals first)
        alone = _constant_rates.one_way_fits(pdata, fitters, clock, names)
        joint = cls._searched(
            pdata,
            fitters,
            clock,
            lambda: _regression_starts(pdata, fitters, names),
            lambda: cls._middle_starts(
                spells,
                fitters,
                clock,
                _of_the_spells(pdata, spells, units, names),
            ),
            max_moves,
            alone,
        )
        out = cls()
        out.transitions = pdata.tm
        out.models = dict(zip(pdata.tm.transitions, joint.models))
        out.clock = clock
        out.covariate_names = list(names)
        out._data = spells
        out._Z = np.zeros((spells.x.size, len(names)))
        out._joint = joint
        out._panel = pdata
        # (how each transition was fitted, for the bootstrap's refits; not
        # saved by to_dict)
        out._fitters = list(fitters)
        out.max_moves = max_moves
        out.truncation_tol = truncation_tol
        out._setup()
        out._check_truncation()
        out._check_moves()
        return out

    # -- serialisation ------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the model to a plain, JSON-serialisable dict: the
        visits with their covariates and each transition's fitted
        regression, with the joint fit's covariance. The reloaded model
        predicts, and bounds, exactly as the original.
        """
        return stamp_schema(
            {
                "model": "ParametricPanelMultiStateRegression",
                "transitions": self.transitions.to_dict(),
                **self._panel_dict(),
                "Z": self._panel.Z.tolist(),
                "covariate_names": list(self.covariate_names),
                "coarsened": {
                    k: [int(a), int(b)] for k, (a, b) in self.coarsened.items()
                },
                "clock": self.clock,
                "models": [m.to_dict() for m in self._models()],
                "joint": self._joint.to_dict(),
                **self._truncation_dict(),
            }
        )

    @classmethod
    def from_dict(
        cls, model_dict: dict
    ) -> ParametricPanelMultiStateRegression:
        """Rebuild the model from :meth:`to_dict`."""
        from surpyval.multistate import _panel_likelihood as pl
        from surpyval.multistate._joint import JointFit
        from surpyval.multistate.transitions import TransitionMatrix
        from surpyval.univariate.regression.parametric_regression_model import (  # noqa: E501
            ParametricRegressionModel,
        )

        require_model_tag(
            model_dict,
            "ParametricPanelMultiStateRegression",
            "a parametric multi-state regression of panel data",
        )
        tm = TransitionMatrix.from_dict(model_dict["transitions"])
        names = list(model_dict["covariate_names"])
        Z = np.array(model_dict["Z"], dtype=float).reshape(
            len(model_dict["x"]), len(names)
        )
        pdata = cls._panel_from_dict(model_dict, tm, Z)
        out = cls()
        out.transitions = tm
        out.models = {
            pair: ParametricRegressionModel.from_dict(sub)
            for pair, sub in zip(tm.transitions, model_dict["models"])
        }
        out.clock = model_dict.get("clock", "forward")
        out.covariate_names = names
        out.coarsened = {
            k: (int(a), int(b))
            for k, (a, b) in model_dict.get("coarsened", {}).items()
        }
        out._joint = JointFit.from_dict(model_dict["joint"], out._models())
        out._panel = pdata
        out._data = pl.midpoint_spells(pdata)
        out._Z = np.zeros((out._data.x.size, len(names)))
        out._truncation_from_dict(model_dict)
        out._setup()
        return out

    def __repr__(self) -> str:
        lines = self._repr_lines(
            "Parametric multi-state regression of states seen at visits "
            "(a parametric regression per transition)"
        )
        lines.insert(3, f"Covariates: {', '.join(self.covariate_names)}")
        return "\n".join(lines)
