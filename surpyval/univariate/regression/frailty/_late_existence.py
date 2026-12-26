r"""Whether a gamma frailty fit whose groups are in the data as all their units
had survived to their entries (``entry_selects="groups"``) has a best answer,
from the data alone: Theorems 20 and 21 of docs/proofs/frailty.rst, for a
Weibull or an Exponential baseline, failures and running units.

**Escaping** (Theorem 20). With ``v'y`` at the ages of exit, its largest in a
group ``delta`` and ``alpha`` the larger of 0 and its largest at the entries, a
direction ``v`` whose shape does not fall escapes where in every group ``delta
<= alpha``, with ``v'y = delta >= 0`` at every failure. A unit leaves after it
entered, so where the shape rises ``v'y`` is lower at its entry than at its
exit, and ``delta`` above 0 is above ``alpha``: then ``delta <= 0`` everywhere,
and ``v`` separates the units as if none had entered late. It is so too where
the shape stays and ``delta <= 0``. What is left are directions with the shape
as it is, along which ``delta > 0`` in some group with a late unit.

So nothing escapes where (1) nothing separates the units, their entries left
out, and (2) no direction with the shape held has ``v'y <= 0``, and 0 at the
failures, in the groups without a late unit, and the failures at the top of
their group and not below 0 in those with one. (2) asks less of ``v`` than to
escape, as it leaves out that a late unit is at the top too; an answer is then
not given in a few cases that have one. A level for each such group makes it a
question for ``utils.no_maximum_proof.prove``.

**Gathering** (Theorem 21) is as without late entry, at the exits."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum_proof import Model, Rows, prove, rows_of

from ._inspected_existence import (
    MOST_GROUPS,
    MOST_ROWS,
    _nothing_gathers,
    _own_columns,
)


def _spanning(Z: npt.NDArray) -> bool:
    """Whether no column is made up of a constant and the others."""
    return _own_columns(Z, np.zeros(len(Z), dtype=int)).size == Z.shape[1]


def _none_with_the_shape_held(
    x: npt.NDArray,
    failed: npt.NDArray,
    Z: npt.NDArray,
    inv: npt.NDArray,
    late: npt.NDArray,
) -> bool:
    """Whether it is proven that there is no direction as in (2) above."""
    of_late = np.isin(inv, inv[late])
    kept = ~of_late | np.isin(inv, inv[failed])
    of_late, x, failed, Z, inv = (
        a[kept] for a in (of_late, x, failed, Z, inv)
    )
    at = np.flatnonzero(of_late & failed)
    if not x.size:
        return False
    levels = (inv[:, None] == np.unique(inv[of_late])[None, :]).astype(float)
    levels[~of_late] = 0.0
    # The rows with a level for each group with a late unit, and then the
    # failures of those groups, which are not below 0, without it
    Z = np.vstack(
        [
            np.hstack([Z, levels]),
            np.hstack([Z[at], np.zeros((at.size, levels.shape[1]))]),
        ]
    )
    if not _spanning(Z):
        return False
    low = np.r_[x, np.zeros(at.size)]
    high = np.r_[np.where(failed, x, np.inf), x[at]]
    return prove(
        rows_of(low, high, Z), Model(spread=False, concave=True)
    ).exists


def has_maximum(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    Z: npt.NDArray,
    inv: npt.NDArray,
    shaped: bool,
    family: str,
) -> "tuple[bool | None, str, int | str]":
    """Whether there is a best answer, why, and by which theorem (0 for
    none), as ``_inspected_existence.has_maximum``: ``x`` has the age of each
    row's exit and ``tl`` that of its entry. It is never said that there is
    none."""
    if family == "inverse_gaussian":
        why = "with late entry it is known up to any variance, not for all"
        return None, why, 0
    if family != "gamma":
        return None, "there is no theorem for this law with late entry", 0
    if np.any((c != 0) & (c != 1)):
        return None, "units inspected beside late entry", 0
    keep = (n > 0) & ((x > 0) | (c == 0))
    x, c, n, tl, Z, inv = (a[keep] for a in (x, c, n, tl, Z, inv))
    late, failed = tl > 0, c == 0
    if np.any(x <= 0) or np.any(x[late] <= tl[late]):
        return None, "a unit left at the age it entered", 0
    if len(x) > MOST_ROWS or np.unique(inv).size > MOST_GROUPS:
        return None, "too many units to ask it of the data", 0
    if not failed.any() or (shaped and np.all(late[failed])):
        why = "no failure was watched from the start: a shape may fall to 0"
        return None, why, 0
    rows: Rows = rows_of(x, np.where(failed, x, np.inf), Z, n)
    if not (
        _spanning(Z)
        and prove(rows, Model(spread=shaped, concave=True)).exists
        and _none_with_the_shape_held(x, failed, Z, inv, late)
    ):
        why = (
            "the hazards may grow without end: it is not shown that the "
            "groups with no late unit hold them"
        )
        return None, why, 0
    held = np.isin(inv, inv[failed])
    if shaped and not _nothing_gathers(rows.kept(held), inv[held], True):
        why = (
            "a variance without end may be the best: it is not shown that a "
            "failure comes before its group's last age"
        )
        return None, why, 0
    return True, "the likelihood goes to 0 as the parameters run off", 21
