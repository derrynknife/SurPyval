r"""Whether data have a best fit under a model with a free baseline curve,
from the data alone: ``IntervalCoxPH``, ``CoxPH``'s full likelihood and
``ProportionalOdds``. For use on request; a fit asks it
only where a coefficient's information says that it may have run off.

``_baseline_runoff`` proves that some data have none. This is the other side:
that the likelihood *does* have a highest point. Each row's part of it is a
probability, at most 1. So on parameters along which the log-likelihood stays
above some number, every row's part stays above one, and that alone bounds
the parameters:

**Proportional hazards.** Write ``u_kj = d_kj exp(beta_k'z)`` for a unit's
hazard of cause ``k`` in atom ``j``.

- A unit that ran through atom ``j`` after its entry has ``u_kj <= C`` for
  every cause ``k``. (With a window that closes too: its chance is at most
  ``e^{-u} / (1 - e^{-u})``.)
- A unit, with no closing window, that failed of cause ``k`` in some atoms has
  ``u_kj >= 1/C`` in one of them, as the sum of those is at least its chance.
- So where a unit ``l`` ran through every atom that a failure ``i`` of cause
  ``k`` may lie in, ``beta_k'(z_i - z_l) >= -C'``. If no direction ``d`` but 0
  has ``d'(z_i - z_l) >= 0`` for all such pairs, ``beta_k`` is bounded: the
  pairs then give each of its coordinates, up and down, as a sum of theirs with
  weights not below 0 (:func:`_bounded`).
- With one covariate the pairs need not share a unit. ``beta_k`` cannot go to
  infinity if some failure has, *at each atom* it may lie in, a unit that ran
  through it with a higher ``z``: every ``u_kj`` of the failure would go to 0.

With the coefficients bounded the baselines are in a compact set: each atom's
hazard in ``[0, inf]`` and the causes' shares of it. The likelihood is
continuous on it, if a row's chance is never divided by one that vanishes. A
unit that entered late has the hazards from its entry on, and nothing else, in
its part, so an infinite hazard before is no matter. A window that closes has a
chance above 0 if some failure whose own window does not close lies inside it.
A continuous function on a compact set has a highest point. (In it the hazard
of an atom that no unit ran through is infinite, as the last one's always is.)

With several causes this is of baselines that rise where the fit lets them
(``_cs_npmle``, "Where the mass may go"), as the fit itself is.

**Proportional odds.** ``G_j`` are the failure odds after step ``j``, and ``o =
G exp(eta)``.

- A failure at step ``j`` has ``o_j >= 1/C``: its chance is at most ``o / (1 +
  o)``.
- A unit that entered before the first failure and was seen at step ``j``,
  running or failing, has ``o_j <= C``.
- So a failure at or before the step at which such a unit was seen gives a
  pair, and the coefficients are bounded as above. Then every jump is bounded
  below, and above step by step: a failure's chance ``g e (1 + G_{tl} e) / (1 +
  G_j e)^2`` goes to 0 as ``G_j`` does to infinity with ``G_{tl} <= G_{j-1}``
  bounded. So there is a highest point.

**What this leaves.** For one cause without truncation, or with every failure
known to its atom, and for proportional odds without late entry, the pairs are
those of ``_baseline_runoff``: every set of data has a maximum by the one, or
none (or no single one) by the other, but for what rounding hides. Between the
two are the failures whose interval holds an entry or another cause's atoms,
the closing windows, and proportional odds with late entry. Of those the answer
is ``None`` where neither proof holds.


**Columns that drop out** (:func:`unused_by_curve`, :func:`unused_by_steps`).
With one curve and every unit seen from the start, let a column have the same
value in every two units that are compared, one known to have failed by an age
at which the other is known to be running. Then its direction and the opposite
one both separate, neither strictly: its coefficient can go either way, and the
curve with it, and no unit's chance falls, whichever way. So none changes.
Otherwise, let it have one value in all the units whose part depends on the
hazard in a step, for each step. Multiplying each step's hazard by ``exp(-s
z)``, with that value, undoes a move of ``s`` in the coefficient. Either way
every value of the coefficient is as good as any other, and the fit reports it
as aliased.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

from surpyval.univariate.nonparametric._turnbull_npmle import (
    DOES_NOT_EXIST,
    EXISTS,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

if TYPE_CHECKING:
    from .proportional_hazards._cs_npmle import Structure
    from .proportional_hazards._interval_npmle import Atoms

#: The most pairs that are looked at: more are thinned out evenly
#: (any of them that bound the coefficients prove it).
_MOST_PAIRS = 20_000
#: How many are tried first.
_FEW = 500
_EPS = float(np.finfo(float).eps)


class Answer(NamedTuple):
    """Whether there is a best fit (``None``: not known), why, and the written
    theorem that says so (``""``: none)."""

    exists: "bool | None"
    why: str
    theorem: str = ""


_PAGE = "proofs/semiparametric"


SEPARATED = "the coefficients run off with the baseline"
LEVEL = "the likelihood never falls along some direction: no single best"
SEGMENT = (
    "there is a best answer and no single one: along some direction the "
    "likelihood never falls, and along none does it always rise"
)
BOUNDED = "the units compared bound every coefficient"
OPEN = (
    "no proof either way: the units compared leave some combination of the "
    "covariates free"
)
NO_DATA = "the model does not keep the data it was fitted to"
GAP = "the truncated data leave part of the baseline undetermined"
WINDOW = "a closing window holds no failure with an open one"


def _bounded(apart: npt.NDArray) -> bool:
    """Whether 0 is the only ``d`` with ``apart @ d >= 0``.

    For each coordinate and sign a linear programme gives weights ``mu >= 0``
    with ``apart' mu`` next to it. With an error ``r`` in that, a ``d`` with
    ``apart @ d >= 0`` has ``|d_i| <= |r|_1 max|d|`` for every ``i``: only 0,
    if each ``|r|_1`` is below 1. A half is asked, with the rounding of the
    differences and the sums added.
    """
    p = apart.shape[1]
    if not p:
        return True
    if len(apart) > _FEW and _bounded(apart[:: 1 + len(apart) // _FEW]):
        return True
    apart = apart[np.any(apart != 0, axis=1)]
    if not len(apart):
        return False
    scale = np.abs(apart).max(axis=0)
    if not np.all(scale > 0):
        return False
    unit = apart / scale
    for i in range(p):
        for sign in (1.0, -1.0):
            target = np.zeros(p)
            target[i] = sign
            found = linprog(
                np.ones(len(unit)),
                A_eq=unit.T,
                b_eq=target,
                bounds=(0, None),
                method="highs",
            )
            if found.status != 0:
                return False
            mu = np.maximum(found.x, 0.0)
            off = float(np.abs(unit.T @ mu - target).sum())
            size = float((np.abs(unit) @ np.ones(p)) @ mu)
            if not off + (len(unit) + 8.0) * _EPS * size < 0.5:
                return False
    return True


def unused_by_curve(
    failed_by: npt.NDArray, running_at: npt.NDArray, Z: npt.NDArray
) -> npt.NDArray:
    """The columns of ``Z`` that have the same value in every two units that
    are compared: one that had failed by the step ``failed_by`` with one
    running at ``running_at`` or later (0 where that is not known), as in
    ``_baseline_runoff.curve_rows``."""
    dead, runs = failed_by > 0, running_at > 0
    if not (dead.any() and runs.any()):
        return np.arange(Z.shape[1])
    steps = 1 + int(max(failed_by.max(), running_at.max()))
    least = np.full((steps, Z.shape[1]), np.inf)
    most = np.full((steps, Z.shape[1]), -np.inf)
    np.minimum.at(least, failed_by[dead], Z[dead])
    np.maximum.at(most, failed_by[dead], Z[dead])
    low = np.minimum.accumulate(least)[running_at[runs]]
    high = np.maximum.accumulate(most)[running_at[runs]]
    own = Z[runs]
    # (no unit had failed by then: nothing is compared)
    alone = low > high
    return np.flatnonzero(
        np.all(alone | ((low == own) & (high == own)), axis=0)
    )


def unused_by_steps(
    first: npt.NDArray,
    last: npt.NDArray,
    allowed: npt.NDArray,
    Z: npt.NDArray,
) -> npt.NDArray:
    """The columns of ``Z`` that have, at each step ``allowed`` to some cause,
    one value in all the units whose part of the likelihood depends on the
    hazard there: those of the steps ``first`` to ``last``."""
    left = np.arange(Z.shape[1])
    for j in np.flatnonzero(allowed.any(axis=0)):
        if not left.size:
            break
        there = Z[(first <= j) & (j <= last)][:, left]
        if len(there):
            left = left[np.all(there == there[0], axis=0)]
    return left


#: What a fit says of them.
UNUSED = (
    "the likelihood does not depend on them, as they are the same in all the "
    "units that these data compare (each that had failed by some age with "
    "each still running then), so every value of the coefficient is equally "
    "good and the data cannot choose"
)


def _pairs(
    low: npt.NDArray, high: npt.NDArray, Z: npt.NDArray, holds: npt.NDArray
) -> npt.NDArray:
    """``z_i - z_l`` for the rows ``i`` of ``low`` and ``l`` of ``high``
    where ``holds[i, l]``, less those that rounding may have made."""
    i, j = np.nonzero(holds)
    if i.size > _MOST_PAIRS:
        thin = slice(None, None, 1 + i.size // _MOST_PAIRS)
        i, j = i[thin], j[thin]
    return np.unique(Z[low[i]] - Z[high[j]], axis=0)


def hazards_exist(
    s: "Structure", n: npt.NDArray, Z: npt.NDArray
) -> "bool | None":
    """Whether the coefficients and baselines of the proportional hazards
    likelihood of the structure ``s`` (rows with counts ``n`` and
    covariates ``Z``, none aliased) are proven to have a best value:
    ``True`` or ``None``."""
    N, last = np.size(n), s.left.size - 1
    a, b, cause = s.a[:N], s.b[:N], s.cause[:N]
    w, closes = np.zeros(N, dtype=np.int64), np.full(N, last)
    w[s.row[N:]], closes[s.row[N:]] = s.a[N:], s.b[N:]
    open_ = closes == last
    failed = (cause >= 0) | (b < last)
    for i in np.flatnonzero(~open_):
        inside = open_ & failed & (a >= w[i]) & (b <= closes[i])
        if not np.any(inside):
            return None
    if not Z.shape[1]:
        return True
    ran = a > w
    j = np.arange(last + 1)
    through = (w[:, None] <= j) & (j < a[:, None])
    for k in range(s.allowed.shape[0]):
        mine = failed & open_ & (cause == k)
        if s.allowed.shape[0] == 1:
            mine = failed & open_
        within = (a[:, None] <= j) & (j <= b[:, None]) & s.allowed[k]
        low, high = np.flatnonzero(mine), np.flatnonzero(ran)
        if Z.shape[1] == 1:
            z = Z[:, 0]
            for sign in (1.0, -1.0):
                above = np.where(through, sign * z[:, None], -np.inf).max(
                    axis=0
                )
                beaten = above[None, :] > sign * z[low][:, None]
                if not np.any(np.all(beaten | ~within[low], axis=1)):
                    return None
            continue
        # l ran through every atom of i that cause k may use
        missed = within[low].astype(float) @ (~through[high]).T
        if not _bounded(_pairs(low, high, Z, missed < 0.5)):
            return None
    return True


def odds_exist(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
) -> "bool | None":
    """Whether the proportional odds likelihood of rows seen last at ``x``,
    failed (``c = 0``) or running, ``n`` units each that entered at ``tl``,
    with the covariates ``Z`` (none aliased), is proven to have a best value:
    ``True`` or ``None``."""
    times = np.unique(x[c == 0])
    seen_at = np.searchsorted(times, x, side="right")
    entered = np.searchsorted(times, tl, side="right")
    # (a unit watched at no failure says nothing)
    seen_at = np.where((n > 0) & (seen_at > entered), seen_at, 0)
    failed_at = np.where(c == 0, seen_at, 0)
    low = np.flatnonzero(failed_at > 0)
    high = np.flatnonzero((seen_at > 0) & (entered == 0))
    holds = failed_at[low][:, None] <= seen_at[high][None, :]
    return True if _bounded(_pairs(low, high, Z, holds)) else None


def interval_cox_exists(model: Any) -> "Answer":
    """Whether the data of a fitted ``IntervalCoxPH`` model have a best fit.

    Examples
    --------
    >>> from surpyval import IntervalCoxPH
    >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5]]
    >>> model = IntervalCoxPH.fit(x, [0, 1, 0, 1, 0, 1], c=[2, 2, 2, 2, 2, 0])
    >>> model.maximum_exists
    True
    """
    if model._fit_data is None:
        return Answer(None, NO_DATA)
    return interval_rows_exist(model._fit_data)


def interval_rows_exist(data: Any) -> "Answer":
    """:func:`interval_cox_exists`, of the rows as the fit reads them."""
    from .proportional_hazards import interval_cox as fit

    kept = np.setdiff1d(np.arange(data.Z.shape[1]), fit._aliased(data)[0])
    atoms = fit.find_atoms(data.xl, data.xr, data.c, data.tl, data.n)
    s = structure_of(atoms, data.n)
    return _answer(
        s.verdict,
        lambda: fit._refuse_runoff(data, kept),
        lambda: hazards_exist(s, data.n, data.Z[:, kept]),
        # Theorem 1: of one covariate both ways are looked at, exactly
        decided=kept.size < 2 and not np.any(atoms.w > 0),
        theorem=lambda how: _theorem_of_hazards(s, data.n.size, how),
    )


def structure_of(atoms: "Atoms", n: npt.NDArray) -> "Structure":
    """The rows of an ``IntervalCoxPH`` fit as ``CoxPH`` lays them out."""
    from .proportional_hazards._cs_npmle import Structure

    m, N = atoms.left.size, n.size
    allowed = np.ones((1, m), dtype=bool)
    entered = np.flatnonzero(atoms.w > 0)
    return Structure(
        atoms.left,
        atoms.right,
        allowed,
        np.zeros((1, m)),
        -1,
        np.r_[atoms.a, atoms.w[entered]],
        np.r_[atoms.b, np.full(entered.size, m - 1)],
        np.r_[np.where(atoms.finite, 0, -1), np.full(entered.size, -1)],
        np.r_[n, -n[entered]],
        np.r_[np.arange(N), entered],
        atoms.verdict,
        np.inf,
    )


def cox_exists(model: Any) -> "Answer":
    """Whether the data of a ``CoxPH`` model fitted by the full likelihood
    have a best fit.

    Examples
    --------
    >>> from surpyval import CoxPH
    >>> x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5]]
    >>> model = CoxPH.fit(x, [0, 1, 0, 1, 0, 1], c=[2, 2, 2, 2, 2, 0])
    >>> model.maximum_exists
    True
    """
    if model._fit_data is None:
        return Answer(None, NO_DATA)
    return cox_rows_exist(model._fit_data, model.causes, model.single)


def cox_rows_exist(rows: Any, causes: list, single: bool) -> "Answer":
    """:func:`cox_exists`, of the rows as the fit reads them."""
    from .proportional_hazards import cox_npmle as fit

    kept = np.setdiff1d(np.arange(rows.Z.shape[1]), fit._aliased(rows)[0])
    s = fit.engine.build(
        rows.xl, rows.xr, rows.cause, rows.n, rows.tl, rows.tr, len(causes)
    )
    answer = _answer(
        s.verdict,
        lambda: fit._refuse_runoff(rows, causes, single, kept),
        lambda: hazards_exist(s, rows.n, rows.Z[:, kept]),
        decided=kept.size < 2 and len(causes) == 1 and s.a.size == rows.n.size,
        theorem=lambda how: _theorem_of_hazards(s, rows.n.size, how),
    )
    if answer.why == OPEN and np.any(np.isfinite(rows.tr)):
        return Answer(None, f"{OPEN} (or {WINDOW})")
    return answer


def odds_exists(model: Any) -> "Answer":
    """Whether the data of a fitted ``ProportionalOdds`` model have a best
    fit; not known of a penalised one, which maximises something else.

    Examples
    --------
    >>> from surpyval import ProportionalOdds
    >>> ProportionalOdds.fit([1, 2, 3, 4], [0, 1, 0, 1]).maximum_exists
    True
    """
    data = model._fit_data
    if data is None:
        return Answer(None, NO_DATA)
    if model.penalty is not None:
        return Answer(None, "nothing is known of the penalised likelihood")
    return odds_rows_exist(*(data[k] for k in ("x", "Z", "c", "n", "tl")))


def odds_rows_exist(
    x: npt.NDArray,
    Z: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
) -> "Answer":
    """:func:`odds_exists`, of the rows as the fit reads them."""
    from .proportional_odds import proportional_odds as fit

    times = np.unique(x[c == 0])
    seen = np.searchsorted(times, x, side="right")
    entered = np.searchsorted(times, tl, side="right")
    told = (n > 0) & (seen > entered)
    aliased = fit._po_aliased(Z[told], n[told], 1.0)[0]
    kept = np.setdiff1d(np.arange(Z.shape[1]), aliased)
    return _answer(
        EXISTS,
        lambda: fit._refuse_runoff((x, Z, c, n, tl), kept, ""),
        lambda: odds_exist(x, c, n, tl, Z[:, kept]),
        theorem=lambda how: _theorem_of_odds(bool(np.any(entered > 0)), how),
    )


def _theorem_of_hazards(s: "Structure", N: int, how: str) -> str:
    """The theorem behind an answer on ``N`` rows with proportional hazards,
    or ``""`` where none is written: that there is none, with late entry and
    intervals, with several causes or with right truncation."""
    single = s.allowed.shape[0] == 1
    if single and s.a.size == N:
        return f"{_PAGE}: Theorem 1"
    failed = np.asarray(s.cause[:N]) != -1
    entries_alone = np.all(s.b[N:] == s.left.size - 1)
    known = np.all(s.a[:N][failed] == s.b[:N][failed])
    if single and entries_alone and known:
        return f"{_PAGE}: Theorem 2"
    return f"{_PAGE}: Theorem 5" if how == BOUNDED else ""


def _theorem_of_odds(late: bool, how: str) -> str:
    """The theorem behind an answer on proportional odds, or ``""``."""
    if not late:
        return f"{_PAGE}: Theorem 4"
    return f"{_PAGE}: Theorem 6" if how == BOUNDED else ""


def theorem_of_fit(model: Any) -> str:
    """The theorems by which a ``"verified"`` fit with a free baseline is the
    best (``""`` where that cannot be looked up).

    Examples
    --------
    >>> from surpyval import ProportionalOdds
    >>> from surpyval.univariate.regression import _baseline_exists
    >>> model = ProportionalOdds.fit([1, 2, 3, 4], [0, 1, 0, 1])
    >>> _baseline_exists.theorem_of_fit(model)
    'proofs/semiparametric: Theorem 8'
    """
    data = model._fit_data
    if data is None:
        return ""
    if isinstance(data, dict):
        return f"{_PAGE}: Theorem 8"
    # The likelihood is concave, over baselines that no other beats, and the
    # tangent planes hold it down
    late = np.any(np.isfinite(data.tl) & (data.tl > 0))
    steps = "3b" if late else "3a"
    return f"{_PAGE}: Theorems 3, {steps} and 7"


def _answer(  # type: ignore
    verdict, refuse, exists, decided=False, theorem=lambda how: ""
) -> Answer:
    """The answer from the baseline's own ``verdict``, the refusal of a fit
    and the proof that there is a maximum. Where the data are ``decided`` by
    the refusal alone, there is one unless it proves that there is none.
    ``theorem`` names the theorem behind each reason."""
    if verdict == DOES_NOT_EXIST:
        return Answer(False, GAP, theorem(GAP))
    if verdict != EXISTS:
        return Answer(None, GAP)
    try:
        refuse()
    except NoFiniteMaximumError as error:
        runoff = getattr(error, "runoff", None)
        if runoff is not None and runoff.level:
            if decided:
                return Answer(True, SEGMENT, theorem(SEGMENT))
            return Answer(None, LEVEL)
        return Answer(False, SEPARATED, theorem(SEPARATED))
    if exists():
        return Answer(True, BOUNDED, theorem(BOUNDED))
    if decided:
        return Answer(True, SEGMENT, theorem(SEGMENT))
    return Answer(None, OPEN)
