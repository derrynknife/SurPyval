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
``Lambda`` be the least that a shift of 1 at every later age costs, with the
best coefficients: the failures' shortfalls below 0, none of them or of the
running units above it. Then

- if ``kappa Lambda`` is less than the number of failures at the first age,
  the likelihood has no upper limit;
- if slopes as in :func:`_bounded` exist, and there is no way out, there is a
  maximum.

(More ``kappa Lambda`` than failures is not enough: ``v`` at the first age can
also grow more slowly than ``b``. The exact condition, but for equality, and
the proofs are in ``docs/proofs/regressions.rst``, Theorems 11 and 12.)

A unit still running before any other row's age, and one found failed after
all of them, add at most 0 and nothing else depends on their ages: they are
left out for a maximum. For no upper limit only the first is (its ``u`` falls
as ``-b``, so it loses nothing); one found failed late counts in ``Lambda``,
as the coefficients can cost it.

Nothing is said where the two are equal, of units seen through windows, of a
parameter held, or without a failure at a known age.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog
from scipy.sparse import coo_array, csr_array, eye_array, hstack, vstack

from ._baseline_cover import FAILED, RUNNING, Problem

_Array = npt.NDArray

#: How fast ``psi`` of the hazards grows with ``log v``.
_KAPPA = {"normal": 2.0, "logistic": 1.0, "largest": 1.0}
#: By how much, per unit, an inequality has to hold.
_CLEAR = 1e-6
#: The largest slope looked for.
_LARGEST = 1e4


class DataSay(NamedTuple):
    """What the data say of a maximum: ``True``, ``False`` or ``None``, and
    in words why."""

    exists: "bool | None"
    why: str = ""


#: What is said where there is none.
TIGHTENS = (
    "The likelihood has no upper limit: the units that failed at the first "
    "age are set apart by their covariates, so that the baseline can tighten "
    "about that age while the coefficients keep every later unit's hazard "
    "where it was."
)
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
    if problem.link == "hazard":
        if _no_upper_limit(_Told.of(every, late=True), _KAPPA[law]):
            return DataSay(False, TIGHTENS)
    if _bounded(problem, law):
        return DataSay(True)
    return DataSay(None, _WAY_OUT)


def _first(problem: _Told) -> tuple[_Array, float]:
    """Which rows are at the first age, and how many units failed at it."""
    first = problem.y == problem.y[0]
    return first, float(np.sum(problem.exact[first]))


def _no_upper_limit(problem: _Told, kappa: float) -> bool:
    """Whether ``kappa Lambda`` is less than the failures at the first age,
    by coefficients that are checked."""
    first, gain = _first(problem)
    kind, Z, n = problem.kind, problem.Z, problem.n
    p = Z.shape[1]
    must = kind != FAILED
    if gain <= 0 or not p:
        return False
    if np.any(must & ~first & ~np.any(Z != 0, axis=1)):
        # (a later unit with every covariate at 0 cannot be shifted back)
        return False
    # gamma, c >= 0 (how far u falls at the first age), the shortfalls
    size = len(kind)
    shift = np.where(first, 0.0, 1.0)
    row = np.hstack([Z, -first[:, None].astype(float)])
    counts = np.where(kind == RUNNING, 0.0, n)
    A = np.vstack(
        [
            np.hstack([row[must], np.zeros((int(must.sum()), size))]),
            np.hstack([-row, -np.eye(size)]),
        ]
    )
    found = linprog(
        np.r_[np.zeros(p + 1), counts],
        A,
        np.r_[-shift[must], shift],
        bounds=[(None, None)] * p + [(0, None)] * (size + 1),
        method="highs",
    )
    if found.status != 0:
        return False
    # A little further, so that rounding leaves none above 0
    gamma, c = found.x[:p] * (1.0 + 1e-7), found.x[p] * (1.0 + 1e-7) + 1e-9
    z = shift + Z @ gamma - c * first
    if not np.all(z[must] <= 0):
        return False
    cost = float(np.sum(counts * np.maximum(-z, 0.0)))
    return kappa * cost < gain - _CLEAR * float(n.sum())


def _bounded(problem: _Told, law: str) -> bool:
    """Whether there is no way out (and, for the hazards, ``kappa Lambda`` is
    more than the failures at the first age), by slopes that prove it.

    *No way out.* Let ``s`` be a number for each row, below 0 at the running
    units and above it at those found failed, with ``sum n s Z = 0``, ``sum n
    s = 0`` and the sum ``T`` of ``n s`` over the rows from any later age on
    below 0. Along a way out ``sum n s (m + gamma'Z)`` is at least 0, and it is
    the sum of each ``T`` times the step of ``m`` there, at most 0. So ``m`` is
    a constant and ``m + gamma'Z`` 0 at every row, which it is not for columns
    that a constant is no mix of.

    *The first age.* Let ``s`` be slopes that the rows' terms have (at most 1
    at a failure, at most 0 at a running unit, from 0 to 1 at one found
    failed), with ``sum n s Z = 0``, a sum of at least 0 at the first age, and
    every sum ``T`` from an age on at most 0. The log-likelihood is then at
    most a constant, the ``log(b psi'(v))`` of the failures and ``T`` of the
    second age times how much ``u`` rises to it, where ``v`` at the first age
    stays above some number; and ``T`` below minus the failures at the first
    age over ``kappa`` makes up for their ``log b``. (Where that ``v`` falls
    without end, so does its ``u``, and the sum there is at least 0.)"""
    n, Z = problem.n, problem.Z
    size, total = len(n), float(n.sum())
    full = np.column_stack([np.ones(size), Z])
    unit = np.sqrt(np.mean(full**2, axis=0))
    if not np.all(unit > 0):
        return False
    full = full / unit
    held = np.linalg.svd(full * np.sqrt(n / total)[:, None], compute_uv=False)
    if not held[-1] > _CLEAR:
        return False
    s = _slopes(problem, full, 0.0)
    if s is None or not _settled(problem, full, s, held[-1]):
        return False
    T = _sums(problem, s)
    good = np.all(s[problem.kind == RUNNING] < -_CLEAR / 2)
    good &= np.all(s[problem.kind == FAILED] > _CLEAR / 2)
    if not (good and np.all(T[1:] < -_CLEAR / 2)):
        return False
    if problem.link == "odds":
        return True
    first = _first(problem)[1] / _KAPPA[law] / total
    s = _slopes(problem, full[:, 1:], first)
    if s is None or not _settled(problem, full[:, 1:], s, held[-1]):
        return False
    T = _sums(problem, s)
    clear = _CLEAR / 2
    good = np.all(s < 1.0 - clear)
    good &= np.all(s[problem.kind == RUNNING] < -clear)
    good &= np.all(s[problem.kind == FAILED] > clear)
    good &= T[0] - T[1] > clear and np.all(T < -clear)
    return bool(good and T[1] < -first - _CLEAR / 2)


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
    :func:`_bounded` asks of them: clear of 0 at the running units and
    those found failed, below 1, and a ``T`` below ``-first`` at
    the second age. ``None`` where a programme finds none; what it finds is
    put right for rounding, and is for the caller to check."""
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
    off = np.linalg.lstsq(G.T, columns.T @ (s * share), rcond=None)[0]
    return np.asarray(s - off / root)
