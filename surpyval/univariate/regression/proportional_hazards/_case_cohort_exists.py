r"""Whether the pseudo-likelihood of a case-cohort fit that compares the cases
with the subcohort alone has a best answer (Self-Prentice's, and Borgan I's
by stratum).

A case ``i``, of weight ``w_i``, is compared with the subcohort at risk at
its age, ``Q_i``, and a case from outside the subcohort is not among them:

.. math::
    \ell = \sum_i w_i \left( \eta_i -
    \log \sum_{k \in Q_i} a_k e^{\eta_k} \right)

Along a direction ``d`` of the coefficients, with ``v = d'z``, the second
derivative of a term is minus the variance of ``v`` over ``Q_i``, and its
slope falls to ``w_i (v_i - max v_k)``, the maximum over ``Q_i``. A case
from outside can be above it, and then its term rises without end. So one
case can gain what another loses, and it is the sum that decides. Let

.. math::
    A(d) = \sum_i w_i \left( v_i - \max_{k \in Q_i} v_k \right) .

If ``A(d) > 0`` the pseudo-likelihood rises to infinity along ``d``. If
``A(d) = 0`` and ``v`` is not one number on some ``Q_i``, its slope falls to
0 and never reaches it, so it rises for ever too. If ``A(d) = 0`` and ``v``
is one number on each ``Q_i``, it does not move. If ``A(d) < 0`` it goes to
minus infinity, and where that is so for every ``d`` that moves it at all, it
has a best answer (it is concave).

*One linear programme.* The mean of ``v`` over ``Q_i`` is at most its
maximum, with equality only where ``v`` is one number there. So

.. math::
    s(d) = \sum_i w_i \left( v_i - \mathrm{mean}_{Q_i} v \right) \ge A(d) ,

which is linear, and ``s(d) > 0`` with ``A(d) \ge 0`` are together what it
takes for there to be no best answer. The programme makes ``s`` as large as
it can be where ``A(d) >= 0``. It works in ordinary numbers, so what it finds
is made exact, in fractions of the covariates as written, and only data with
a direction that passes then are refused.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog
from scipy.sparse import csr_array, hstack, vstack

from surpyval.utils.no_maximum_proof import (
    exactly,
    fractions_of,
    independent_rows,
    solve_exactly,
)

#: How near to 0, in the columns' spread, the programme's numbers count as 0.
_NEAR = 1e-7
#: The most rounds of the programme, and of making its answer exact.
_ROUNDS = 60


class _Cases(NamedTuple):
    """The ages of the cases and what each is compared with: ``weight`` of
    the cases at each age, ``case`` rows with the index ``at`` of their age,
    and ``risk``, the rows of the subcohort at risk at each age."""

    weight: npt.NDArray
    case: npt.NDArray
    own: npt.NDArray
    at: npt.NDArray
    risk: list[npt.NDArray]


def _cases(rows: dict) -> _Cases:
    x, tl = np.asarray(rows["x"], float), np.asarray(rows["tl"], float)
    outside = np.asarray(rows["rho"]) == 0
    case = np.flatnonzero(outside)
    times, at = np.unique(x[case], return_inverse=True)
    own = np.asarray(rows["w"], dtype=float)[case]
    inside = np.flatnonzero(~outside)
    risk = [inside[(tl[inside] < t) & (x[inside] >= t)] for t in times]
    return _Cases(np.bincount(at, weights=own), case, own, at, risk)


def _highest(v: npt.NDArray, cases: _Cases) -> npt.NDArray:
    """The row with the highest ``v`` of those at risk at each age."""
    return np.array([risk[np.argmax(v[risk])] for risk in cases.risk])


def _candidate(Z: npt.NDArray, cases: _Cases) -> npt.NDArray | None:
    """The answer of the programme for the covariates ``Z`` (centred, in
    their spread), or ``None`` where it says that there is a best answer."""
    p, ages = Z.shape[1], cases.weight.size
    share = cases.weight / cases.weight.sum()
    whole = (cases.own / cases.own.sum()) @ Z[cases.case]
    mean = np.array([Z[risk].mean(axis=0) for risk in cases.risk])
    s = whole - share @ mean
    # The unknowns: d, and the maximum at each age. A(d) >= 0 first.
    first = csr_array(np.concatenate([-whole, share])[None, :])
    of = np.arange(ages)
    top = _highest(Z @ s, cases)
    seen = set(zip(of.tolist(), top.tolist()))
    for _ in range(_ROUNDS):
        pairs = np.array(sorted(seen))
        cuts = hstack(
            [
                csr_array(Z[pairs[:, 1]]),
                csr_array(
                    (
                        -np.ones(len(pairs)),
                        (np.arange(len(pairs)), pairs[:, 0]),
                    ),
                    shape=(len(pairs), ages),
                ),
            ]
        )
        res = linprog(
            np.concatenate([-s, np.zeros(ages)]),
            A_ub=vstack([first, cuts]).tocsr(),
            b_ub=np.zeros(1 + len(pairs)),
            bounds=[(-1.0, 1.0)] * p + [(None, None)] * ages,
            method="highs",
        )
        if res.status != 0:
            return None
        d = np.asarray(res.x[:p], dtype=float)
        if not s @ d > _NEAR:
            return None
        v = Z @ d
        top = _highest(v, cases)
        if whole @ d - share @ v[top] >= -_NEAR:
            return d
        new = set(zip(of.tolist(), top.tolist())) - seen
        if not new:
            return None
        seen |= new
    return None


def _passes(
    v: list[Fraction], cases: _Cases
) -> tuple[bool, Fraction, npt.NDArray]:
    """Whether the pseudo-likelihood rises for ever along the direction with
    the values ``v`` of the rows, exactly; ``A`` there; and the row with the
    highest value at each age."""
    order = {value: k for k, value in enumerate(sorted(set(v)))}
    rank = np.array([order[value] for value in v])
    top = _highest(rank, cases)
    A = sum(
        (
            exactly(w) * (v[i] - v[top[t]])
            for i, w, t in zip(
                cases.case.tolist(), cases.own.tolist(), cases.at.tolist()
            )
        ),
        Fraction(0),
    )
    apart = A > 0 or any(np.ptp(rank[risk]) > 0 for risk in cases.risk)
    return bool(A >= 0 and apart), A, top


def _made_exact(
    Z: npt.NDArray, near: npt.NDArray, d: npt.NDArray, cases: _Cases
) -> npt.NDArray | None:
    """A direction next to ``d`` that passes, over the covariates ``Z`` as
    written, or ``None``. ``near`` is ``Z``, centred and in its spread.

    ``d`` as it is does where ``A`` is above 0. Where it is 0, the rows that
    are level at the top of their risk set hold ``d`` there, and ``A = 0``
    itself: these equations are solved in fractions."""
    use = np.flatnonzero(np.abs(d) > 1e-9)
    if not use.size:
        return None
    spread = np.ptp(Z[:, use], axis=0) / np.ptp(near[:, use], axis=0)
    unit = [Fraction(2) ** round(math.log2(s)) for s in spread]
    exact = [
        [value / u for value, u in zip(row, unit)]
        for row in fractions_of(Z[:, use]).tolist()
    ]
    size = d[use] * np.array([float(u) for u in unit]) / spread
    size = size / np.max(np.abs(size))

    def tried(parts: list[Fraction]) -> tuple[bool, Fraction, npt.NDArray]:
        return _passes(
            [
                sum((a * b for a, b in zip(row, parts)), Fraction(0))
                for row in exact
            ],
            cases,
        )

    def out(parts: list[Fraction]) -> npt.NDArray:
        found = np.zeros(d.size)
        found[use] = [float(b / u) for b, u in zip(parts, unit)]
        return found / np.max(np.abs(found))

    for whole in (10, 10**9):
        guess = [exactly(b).limit_denominator(whole) for b in size]
        if any(guess) and tried(guess)[0]:
            return out(guess)

    v = near @ d
    top = _highest(v, cases)
    level = {
        (int(k), int(j))
        for j, risk in zip(top, cases.risk)
        for k in risk[v[risk] >= v[j] - 10 * _NEAR]
        if k != j
    }
    weight = [exactly(w) for w in cases.own.tolist()]

    def total(top: npt.NDArray) -> list[Fraction]:
        return [
            sum(
                (
                    w * (exact[i][c] - exact[int(top[t])][c])
                    for w, i, t in zip(
                        weight, cases.case.tolist(), cases.at.tolist()
                    )
                ),
                Fraction(0),
            )
            for c in range(use.size)
        ]

    for _ in range(_ROUNDS):
        apart = {
            tuple(a - b for a, b in zip(exact[k], exact[j])) for k, j in level
        }
        held = [(list(row),) for row in sorted(apart) if any(row)]
        for more in ([(total(top),)], []):
            chosen = [
                row
                for (row, *_) in independent_rows(
                    [r for r in more if any(r[0])] + held
                )
            ]
            found = solve_exactly(chosen, [{} for _ in chosen], guess)
            if found is None:
                continue
            parts = [value.get(None, Fraction(0)) for value in found]
            if not any(parts):
                continue
            passed, _, now = tried(parts)
            if passed:
                return out(parts)
            # A row that the fractions put above the others by less than the
            # programme can tell is level too
            new = {
                (int(k), int(j))
                for k, j in zip(now, top)
                if k != j and v[k] >= v[j] - 1e3 * _NEAR
            } - level
            if new:
                level |= new
                break
        else:
            return None
    return None


def runoff_of_the_sum(rows: dict) -> tuple[npt.NDArray, bool] | None:
    """A direction of the coefficients along which the pseudo-likelihood of
    the ``rows`` (those of ``case_cohort._rows``, a case with ``rho = 0``)
    rises for ever, its largest part 1 in size, and whether each of its
    columns does so alone; ``None`` where none is proven.

    Examples
    --------
    One case is below two units of the subcohort, and two are above all of
    it by as much together:

    >>> import numpy as np
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     _case_cohort_exists as exists,
    ... )
    >>> z = [2, 2, 0, 2, 3, 3, 0, 2, 2, 2, 0]
    >>> rows = {
    ...     "x": [2, 8, 1, 6, 3, 5, 4, 7, 2, 8, 1],
    ...     "tl": [0] * 11,
    ...     "Z": np.array(z, dtype=float)[:, None],
    ...     "w": [1] * 11,
    ...     "rho": [0] * 6 + [1] * 5,
    ... }
    >>> exists.runoff_of_the_sum(rows)
    (array([1.]), True)
    """
    cases = _cases(rows)
    Z = np.asarray(rows["Z"], dtype=float)
    if not cases.case.size or any(not risk.size for risk in cases.risk):
        return None
    middle = Z.mean(axis=0)
    spread = np.sqrt(np.mean((Z - middle) ** 2, axis=0))
    near = (Z - middle) / np.where(spread > 0, spread, 1.0)
    alone = np.zeros(Z.shape[1])
    for j in np.flatnonzero(spread > 0):
        for sign in (1.0, -1.0):
            v = sign * near[:, j]
            top = _highest(v, cases)
            A = cases.own @ v[cases.case] - cases.weight @ v[top]
            if A < -_NEAR * cases.own.sum():
                continue
            if _passes([exactly(b) for b in (sign * Z[:, j]).tolist()], cases)[
                0
            ]:
                alone[j] = sign
    if np.any(alone):
        return alone, True
    if np.sum(spread > 0) < 2:
        return None
    d = _candidate(near, cases)
    found = None if d is None else _made_exact(Z, near, d, cases)
    return None if found is None else (found, False)
