r"""Whether a frailty fit to units inspected (left or interval censored rows
beside failures and running units) has a best answer, from the data alone:
Theorems 16 to 18 of docs/proofs/frailty.rst, for a Weibull or an Exponential
baseline.

**Separating** (Theorem 16) is what ``utils.no_maximum_proof.prove`` looks for:
a direction of the constant, the shape and the coefficients along which no
unit's likelihood falls and one rises. It holds a direction to every row in
exact arithmetic, and says that there is none on the multipliers of a linear
programme.

**Gathering** (Theorem 17) is the same thing with a level for each group. A
direction ``v`` gathers where in every held group some number ``c_g`` has
``v'y = c_g`` at the failures, at most that at the floors (running units, and
the ages at which a unit inspected was still running) and at least that at the
roofs. So ``v`` with the levels ``-c_g`` separates the units of the held groups
in a model with a level of its own for each. The other way round too. The
directions ``U`` that the theorem leaves out, along which every group's rows
move alike and the shape stays, are those that move no row once the levels make
up for them: they are taken out by leaving out the covariates that the levels
and the other covariates make up."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum_proof import (
    Model,
    Rows,
    fractions_of,
    prove,
    rows_of,
)

#: Past these the programme takes longer than an answer that is asked for
#: whenever a model is saved should
MOST_ROWS = 400
MOST_GROUPS = 60


def _own_columns(Z: npt.NDArray, inv: npt.NDArray) -> npt.NDArray:
    """The columns of ``Z`` that are not made up of a level for each group
    ``inv`` and the columns before them, in exact arithmetic."""
    exact = fractions_of(Z)
    first = np.unique(inv, return_index=True)[1]
    apart = exact - exact[first][np.unique(inv, return_inverse=True)[1]]
    kept: list[int] = []
    # (each column less what the kept ones say of it, with the row that it
    # is known by)
    reduced: list[tuple[int, npt.NDArray]] = []
    for j in range(Z.shape[1]):
        column = apart[:, j].copy()
        for row, other in reduced:
            if column[row] != 0:
                column = column - column[row] / other[row] * other
        rest = [i for i, v in enumerate(column) if v != Fraction(0)]
        if rest:
            kept.append(j)
            reduced.append((rest[0], column))
    return np.array(kept, dtype=int)


def _nothing_gathers(rows: Rows, inv: npt.NDArray, shaped: bool) -> bool:
    """Whether it is proven that no direction gathers the held groups' rows
    ``rows``, of the groups ``inv``."""
    labels, at = np.unique(inv, return_inverse=True)
    levels = np.eye(labels.size)[at][:, 1:]
    Z = rows.Z[:, _own_columns(rows.Z, inv)]
    apart = rows._replace(Z=np.hstack([Z, levels]))
    return prove(apart, Model(spread=shaped, concave=True)).exists


def has_maximum(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    Z: npt.NDArray,
    inv: npt.NDArray,
    shaped: bool,
    family: str,
) -> "tuple[bool | None, str, int | str]":
    """Whether there is a best answer, why, and by which theorem (0 for
    none). ``x`` has the two ends of each row (alike but for an interval),
    ``c`` its censoring code, ``n`` its count, ``Z`` the covariates that a
    constant and the others do not make up, ``inv`` its group; ``shaped`` for
    a Weibull and not for an Exponential."""
    if family not in ("gamma", "lognormal", "inverse_gaussian"):
        return None, "there is no theorem for this law of the frailty", 0
    low = np.where(c == -1, 0.0, x[:, 0])
    high = np.where(c == 1, np.inf, x[:, 1])
    keep = (n > 0) & ((low > 0) | (high < np.inf))
    low, high, Z, n, inv = (a[keep] for a in (low, high, Z, n, inv))
    if np.any(high <= 0):
        return None, "a failure at age 0", 0
    rows = rows_of(low, high, Z, n)
    if len(low) > MOST_ROWS or np.unique(inv).size > MOST_GROUPS:
        return None, "too many units to ask it of the data", 0
    apart = prove(rows, Model(spread=shaped, concave=True))
    if apart.why:
        return False, "a direction of the parameters separates the units", 16
    if shaped and not np.any(rows.exact | (rows.has_low & rows.has_high)):
        why = "a Weibull's shape may fall to 0: every unit was looked at once"
        return None, why, 0
    if not apart.exists:
        return None, "it is not shown that nothing separates the units", 0

    def groups(which: npt.NDArray) -> npt.NDArray:
        return np.isin(np.arange(inv.max() + 1), inv[which])

    if family == "inverse_gaussian":
        if np.all(groups(rows.has_low)[inv]):
            return True, "the best variance is 0 or finite", 18
        return None, "in some group every unit was found failed", 0
    held = groups(rows.exact) | (groups(rows.has_low) & groups(rows.has_high))
    of_held = held[inv]
    if not of_held.any():
        return None, "every group is running, or found failed, as a whole", 0
    if not shaped and np.all(groups(rows.exact)[inv[of_held]]):
        why = "every group that says something of the frailty has a failure"
        return True, f"{why} at a known age", "17a"
    if _nothing_gathers(rows.kept(of_held), inv[of_held], shaped):
        return True, "the likelihood goes to 0 as the variance grows", 17
    why = (
        "a variance without end may be the best: it is not shown that a "
        "frailty alone cannot put the units of every group in order"
    )
    return None, why, 0
