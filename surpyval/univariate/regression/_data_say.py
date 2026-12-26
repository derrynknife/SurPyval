r"""Whether data have a maximum under a proportional hazards or odds
regression whose baseline does not take the covariates in: a condition on the
data alone, by a linear programme whose answer is checked.

Each row reads its age through ``u = psi(a + b y)``, which never falls with
the age, and ``z = u + gamma'Z`` (:mod:`._baseline_cover`). Take a number for
each age that never falls with it, ``m``, and coefficients ``gamma``, not all
of both 0. They are a *way out* if ``m + gamma'Z`` is 0 at every failure at a
known age, at most 0 at every unit still running and at least 0 at every one
found failed (a range is both).

**1. The odds: without a way out there is a maximum.** The likelihood of the
rows given ``(u, gamma)`` is concave, and without a way out it falls along
every direction of the closed cone of such ``u``, at least as fast as some
``c`` times the size of ``u``. A failure adds ``log(b psi'(v))`` to it. With
two different ages ``b`` is at most twice the largest ``|v|`` over their
distance, and ``log psi'`` at most of the size of ``log |v|``, or of ``|v|``
where ``psi`` grows as ``exp(|v|)``: less than any part of ``|u|``. So the
log-likelihood goes to minus infinity wherever ``(a, b)`` runs off; at ``b =
0`` by the ``log b`` of the failures.

**2. The hazards** need one thing more. Above 0 ``psi`` grows only as
``kappa log v``, with ``kappa`` 2 for a normal law and 1 for a logistic or a
largest extreme value. A law that tightens at the first age of all, ``v``
staying put there, gains ``log b`` for each failure at that age; at every
later age ``b psi'(v)`` has a limit and ``u`` rises as ``kappa log b``. Let
``F(e)`` be the least that a shift of 1 at every later age and of ``e < 1`` at
the first costs, with the best coefficients: the shortfalls below 0 of the
failures and of the units found failed, no failure or running unit above it.
(``e`` above 0 is a ``v`` that grows as ``b^e`` at the first age, where a
failure then gains only ``(1 - e) log b``.) Then

- if ``kappa F(e)`` is less than the failures at the first age times the
  smaller of 1 and ``1 - e``, for some ``e``, there is no upper limit;
- if it is more for every ``e``, and there is no way out, there is a maximum.

The proofs are in ``docs/proofs/regressions.rst``, Theorems 9, 11 and 12.

A unit still running before any other row's age, and one found failed after
all of them, add at most 0 and nothing else depends on their ages: they are
left out for a maximum. For no upper limit only the first is (its ``u`` falls
as ``-b``, so it loses nothing); one found failed late counts in ``F``, as the
coefficients can cost it.

Nothing is said where the two are equal, of units seen through windows, of a
parameter held, or without a failure at a known age.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog
from scipy.sparse import coo_array, csr_array, eye_array, hstack, vstack

from surpyval.utils.linalg import finite_lstsq, finite_svd

from ._baseline_cover import FAILED, RUNNING, Problem

_Array = npt.NDArray

#: How fast ``psi`` of the hazards grows with ``log v``.
_KAPPA = {"normal": 2.0, "logistic": 1.0, "largest": 1.0}
#: By how much, per unit, an inequality has to hold.
_CLEAR = 1e-6
#: The largest slope looked for.
_LARGEST = 1e4


class DataSay(NamedTuple):
    """What the data say of a maximum: ``True``, ``False`` or ``None``, in
    words why, and the theorem."""

    exists: "bool | None"
    why: str = ""
    theorem: str = ""


_PAGE = "proofs/regressions"


#: What is said where there is none.
TIGHTENS = (
    "The likelihood has no upper limit: the units that failed at the first "
    "age are set apart by their covariates, so that the baseline can tighten "
    "about that age while the coefficients keep every later unit's hazard "
    "where it was"
)
NO_WAY_OUT = "no baseline and coefficients that run off explain every row"
_WAY_OUT = (
    "it is not ruled out that the baseline and the coefficients run off "
    "together: some rising function of the age and some mix of the covariates "
    "cancel at every failure"
)


class _Told(NamedTuple):
    """The rows that say something of when units fail, by age."""

    link: str
    y: _Array
    kind: _Array
    Z: _Array
    n: _Array
    exact: _Array
    begins: _Array

    @classmethod
    def of(cls, p: Problem, late: bool = False) -> "_Told":
        """The rows of ``p``, with those found failed after every other row's
        age only if ``late``."""
        first = np.min(p.y[p.kind != RUNNING])
        last = np.max(p.y[p.kind != FAILED])
        keep = (p.y >= first) & (late | (p.y <= last))
        y = p.y[keep]
        begins = np.flatnonzero(np.diff(y, prepend=-np.inf))
        return cls(
            p.link,
            y,
            p.kind[keep],
            p.Z[keep],
            p.n[keep],
            p.exact[keep],
            begins,
        )


def data_say(every: Problem, law: str) -> DataSay:
    """Whether the rows of ``every``, with nothing held, have a maximum."""
    if every.failures <= 0:
        return DataSay(None)
    problem = _Told.of(every)
    if problem.begins.size < 2:
        return DataSay(None)
    if problem.link == "hazard" and no_upper_limit(every, law):
        return DataSay(False, TIGHTENS, f"{_PAGE}: Theorem 11")
    if _no_way_out(problem) and (
        problem.link == "odds"
        or _held_at_first(_Told.of(every, late=True), _KAPPA[law])
    ):
        number = 9 if problem.link == "odds" else 12
        return DataSay(True, NO_WAY_OUT, f"{_PAGE}: Theorem {number}")
    return DataSay(None, _WAY_OUT)


def no_upper_limit(every: Problem, law: str) -> bool:
    """Whether the likelihood of the hazards of ``every``, with nothing held,
    is proven to have no upper limit."""
    if every.link != "hazard" or every.failures <= 0:
        return False
    problem = _Told.of(every)
    if problem.begins.size < 2:
        return False
    return _no_upper_limit(_Told.of(every, late=True), _KAPPA[law])


def _first(problem: _Told) -> tuple[_Array, float]:
    """Which rows are at the first age, and how many units failed at it."""
    first = problem.y == problem.y[0]
    return first, float(np.sum(problem.exact[first]))


def _no_upper_limit(problem: _Told, kappa: float) -> bool:
    """Whether ``kappa F(e)`` is less than the failures at the first age
    times the smaller of 1 and ``1 - e`` for some ``e``, by coefficients that
    are checked."""
    first, gain = _first(problem)
    kind, Z, n = problem.kind, problem.Z, problem.n
    p = Z.shape[1]
    must = kind != FAILED
    if gain <= 0 or not p:
        return False
    if np.any(must & ~first & ~np.any(Z != 0, axis=1)):
        # (a later unit with every covariate at 0 cannot be shifted back)
        return False
    # gamma, c >= 0 and d from 0 to 1 (e = d - c), the shortfalls
    size = len(kind)
    shift = np.where(first, 0.0, 1.0)
    at_first = first[:, None].astype(float)
    row = np.hstack([Z, -at_first, at_first])
    counts = np.where(kind == RUNNING, 0.0, n)
    A = vstack(
        [
            hstack([csr_array(row[must]), csr_array((int(must.sum()), size))]),
            hstack([csr_array(-row), -eye_array(size)]),
        ],
        format="csr",
    )
    found = linprog(
        np.r_[np.zeros(p + 1), gain / kappa, counts],
        A,
        np.r_[-shift[must], shift],
        bounds=[(None, None)] * p + [(0, None), (0, 1)] + [(0, None)] * size,
        method="highs",
    )
    if found.status != 0:
        return False
    # A little further, so that rounding leaves none above 0
    gamma, c = found.x[:p] * (1.0 + 1e-7), found.x[p] * (1.0 + 1e-7) + 1e-9
    d = min(max(float(found.x[p + 1]), 0.0), 1.0)
    c += 1e-7 * d
    z = shift + Z @ gamma + (d - c) * first
    if not np.all(z[must] <= 0):
        return False
    cost = float(np.sum(counts * np.maximum(-z, 0.0)))
    left = gain * min(1.0, 1.0 - (d - c))
    return kappa * cost < left - _CLEAR * float(n.sum())


def _columns(problem: _Told) -> tuple[_Array, float]:
    """A one and the covariates, in units of their sizes, and the least
    singular value of these columns (0 where one is 0 throughout)."""
    n = problem.n
    full = np.column_stack([np.ones(len(n)), problem.Z])
    unit = np.sqrt(np.mean(full**2, axis=0))
    if not np.all(unit > 0):
        return full, 0.0
    full = full / unit
    root = np.sqrt(n / float(n.sum()))[:, None]
    return full, float(finite_svd(full * root, compute_uv=False)[-1])


def _no_way_out(problem: _Told) -> bool:
    """Whether there is no way out, by slopes that prove it.

    Let ``s`` be a number for each row, below 0 at the running
    units and above it at those found failed, with ``sum n s Z = 0``, ``sum n
    s = 0`` and the sum ``T`` of ``n s`` over the rows from any later age on
    below 0. Along a way out ``sum n s (m + gamma'Z)`` is at least 0, and it is
    the sum of each ``T`` times the step of ``m`` there, at most 0. So ``m`` is
    a constant and ``m + gamma'Z`` 0 at every row, which it is not for columns
    that a constant is no mix of."""
    full, least = _columns(problem)
    if not least > _CLEAR:
        return False
    s = _slopes(problem, full, 0.0)
    if s is None or not _settled(problem, full, s, least):
        return False
    good = np.all(s[problem.kind == RUNNING] < -_CLEAR / 2)
    good &= np.all(s[problem.kind == FAILED] > _CLEAR / 2)
    return bool(good and np.all(_sums(problem, s)[1:] < -_CLEAR / 2))


def _held_at_first(problem: _Told, kappa: float) -> bool:
    """Whether ``kappa F(e)`` is more than the failures at the first age times
    the smaller of 1 and ``1 - e`` for every ``e``, by slopes that prove it.

    Let ``s`` be slopes that the rows' terms have (at most 1 at a failure, at
    most 0 at a running unit, from 0 to 1 at one found failed), with ``sum n s
    Z = 0``, a sum of at least 0 at the first age, and one of at most 0 over
    all. The log-likelihood is then at most a constant, the ``log(b psi'(v))``
    of the failures and the sum over the later ages times how much ``u`` rises
    to the second (the ages after it have a ``u`` within a constant of that);
    and a sum there below minus the failures at the first age over ``kappa``
    makes up for their ``log b`` (Theorem 12)."""
    full, least = _columns(problem)
    if not least > _CLEAR:
        return False
    first = _first(problem)[1] / kappa / float(problem.n.sum())
    s = _slopes(problem, full[:, 1:], first)
    if s is None or not _settled(problem, full[:, 1:], s, least):
        return False
    T = _sums(problem, s)
    clear = _CLEAR / 2
    good = np.all(s < 1.0 - clear)
    good &= np.all(s[problem.kind == RUNNING] < -clear)
    good &= np.all(s[problem.kind == FAILED] > clear)
    good &= T[0] - T[1] > clear and T[0] < -clear
    return bool(good and T[1] < -first - clear)


def _settled(problem: _Told, columns: _Array, s: _Array, least: float) -> bool:
    """Whether slopes with ``sum n s`` times each of ``columns`` 0 exactly are
    within a quarter of :data:`_CLEAR` of ``s``, and so are their sums.

    The least change that does it is, with the weights as shares, at most the
    size of what the sums are now over ``least``, at most the least singular
    value of the columns. By Cauchy's inequality no sum moves by more, nor a
    slope by more than that over the root of its share. Rounding is at most
    the number of terms times ``2^-52`` times the sizes added up."""
    share = problem.n / float(problem.n.sum())
    terms = columns * (share * s)[:, None]
    off = np.abs(terms.sum(axis=0))
    size = np.abs(terms).sum(axis=0) + np.abs(share * s).sum()
    off = off + (len(s) + 4) * 2.0**-52 * size
    move = 2.0 * float(np.linalg.norm(off)) / least
    return move < _CLEAR / 4 * float(np.sqrt(share.min()))


def _sums(problem: _Told, s: _Array) -> _Array:
    """The sums of ``n s`` from each age on, per unit."""
    each = np.add.reduceat(problem.n * s, problem.begins)
    return each[::-1].cumsum()[::-1] / float(problem.n.sum())


def _slopes(problem: _Told, columns: _Array, first: float) -> "_Array | None":
    """Slopes ``s`` with ``sum n s`` times each of ``columns`` 0, as
    :func:`_no_way_out` and :func:`_held_at_first` ask of them: clear of 0 at
    the running units and those found failed, below 1, and a ``T`` below
    ``-first`` at the second age. ``None`` where a programme finds none; what
    it finds is put right for rounding, and is for the caller to check."""
    n, kind = problem.n, problem.kind
    size, ages, total = len(n), len(problem.begins), float(n.sum())
    share = n / total
    of_age = np.searchsorted(problem.begins, np.arange(size), "right") - 1
    steps = coo_array((share, (of_age, np.arange(size))), shape=(ages, size))
    # T_k = T_(k + 1) + the sum of n s at that age
    links = eye_array(ages) - eye_array(ages, k=1)
    equal = vstack(
        [
            hstack(
                [
                    csr_array((columns * share[:, None]).T),
                    csr_array((columns.shape[1], ages)),
                ]
            ),
            hstack([-steps, links]),
        ]
    )
    low = np.where(kind == FAILED, _CLEAR, -_LARGEST)
    top = np.where(kind == RUNNING, -_CLEAR, 1.0 - _CLEAR)
    above = np.full(ages, -_CLEAR)
    above[1] -= first
    below = np.full(ages, -np.inf)
    if columns.shape[1] > problem.Z.shape[1]:
        # (the constant among the columns makes the whole sum 0)
        above[0] = below[0] = 0.0
        rows = None
    else:
        # only the first two sums matter
        above[2:] = np.inf
        # the sum at the first age: T_1 - T_2 at least 0
        rows = csr_array(
            ([-1.0, 1.0], ([0, 0], [size, size + 1])), shape=(1, size + ages)
        )
    found = linprog(
        np.zeros(size + ages),
        rows,
        None if rows is None else [-_CLEAR],
        equal,
        np.zeros(equal.shape[0]),
        bounds=np.column_stack([np.r_[low, below], np.r_[top, above]]),
        method="highs",
    )
    if found.status != 0:
        return None
    s = np.asarray(found.x[:size])
    if not columns.shape[1]:
        return s
    # The sums made 0 to the last digits, by the least change
    root = np.sqrt(share)
    G = columns * root[:, None]
    off = finite_lstsq(G.T, columns.T @ (s * share), rcond=None)[0]
    return np.asarray(s - off / root)
