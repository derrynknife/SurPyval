r"""Proof that a proportional hazards fit with a free baseline is the maximum:
``IntervalCoxPH``, and ``CoxPH`` where it uses the full likelihood.

**The coordinates.** In the coefficients and the increments ``d_kj`` of the
baselines (cause ``k``, atom ``j``) the log-likelihood is not concave. In the
coefficients and the *logs of cumulative hazards* it often is. Cut each
cause's atoms into runs, and let ``theta_kj`` be the log of the hazard of cause
``k`` gathered from the start of atom ``j``'s run to its end. Write ``s_kj =
theta_kj + beta_k'z`` for a row with covariates ``z``. All these are linear in
the parameters ``(beta, theta)``, and each part of a row's log-likelihood below
is concave in them.

1. *A unit that ran through whole runs, and through the first atoms of
   another,* adds ``-e^s`` for each: the hazard it met is the sum of what each
   run had gathered when it ended or the unit left.
2. *A failure of cause* ``k`` *in atoms that only cause* ``k`` *may use, of one
   run,* the first of them after ``theta_lo`` and the last at ``theta_hi``,
   adds ``log(exp(-e^{s_lo}) - exp(-e^{s_hi}))``. That is the log of the
   probability that ``s_lo < W <= s_hi`` for a ``W`` with the density ``exp(w -
   e^w)``, which is log-concave: so it is concave in the two ends taken
   together [Prekopa1973]_.
3. *A failure of cause* ``k`` *in one atom that several causes may use,* where
   a run of each starts, adds ``s_k + log((1 - e^{-lambda}) / lambda)``, with
   ``lambda = sum e^{s}`` over the causes. In ``x = log lambda`` the second
   part is ``log(1 - e^{-e^x}) - x``, which is concave (by 2) and falling, and
   ``x`` is convex in the ``s`` (the log of a sum of exponentials): so it is
   concave in them.
4. *A failure of cause* ``k`` *in the last atom, which several causes share*,
   adds the log of its share, ``s_k - log(sum e^{s})``: concave.

The runs have to be cut at each entry, so that what a unit met from its entry
on is made of whole runs and one that it left early, and at each atom of 3. So
**the likelihood is concave where no cut falls inside the atoms of a failure of
2**, and no failure is of any other kind. That is so for one cause

- without truncation, whatever the censoring: there is one run;
- with late entry, where every failure is known to the atom, as exact ones are;
- with late entry, where no unit entered inside the interval of a failure (the
  atoms that never help are left out first, below);

and for several causes, with or without late entry, where each failure lies in
one atom, or in atoms of its cause alone. It is not known to be so for a
failure whose interval holds an entry, for causes that share the atoms of an
interval, for a failure of unknown cause among several, nor for a
right-truncated row, whose chance is divided by that of its window. These are
"not proven".

**Which baselines.** The proof is about baselines that rise on the atoms of the
fit. For one cause no other does better (the block argument of ``docs/proofs/
semiparametric.rst``). For several causes another can: each cause has atoms of
its own, at the ends of its innermost intervals, and where a failure of
another cause lies inside such an interval, a rise before it can be better than
one after. The theorems on several causes are over those baselines, with the
causes in fixed proportion inside an atom. So of several causes a fit is said to be the maximum only where no
failure of another cause may lie in the interval of any failure
(:func:`places_do_not_matter`).

**The parameter space.** Within a run ``theta`` may not fall, a convex set, and
every place on which the likelihood is above 0 is on it or its edge: some
increments may be 0, and the first of a run with them, where ``theta`` is minus
infinity. Dropping the order, where that leaves the likelihood concave and
defined, only makes the space larger, and a ceiling over it holds.

**The ceiling** (:func:`shortfall`) is that of ``utils.maximum_proof``: tangent
planes at points close round the fit, of which one falls whichever way the
parameters move. Two kinds of parameter are not moved by the points.

- *An increment held at 0 inside a run.* Write the block of equal ``theta`` as
  its first value and the rises ``w >= 0`` inside it. The points have ``w = 0``
  and the planes a slope in ``w`` too. Where the mix of the planes that is
  level in the other parameters has a slope in each ``w`` below 0, no ``w >=
  0`` is higher.
- *A run's first increments, held at 0.* Take any parameters with those
  ``theta`` finite, and the straight line to them from the point with ``theta =
  -K`` there. The slope at its start, in those ``theta``, is ``e^{-K}`` times
  one that stays bounded, over a distance that grows as ``K``: nothing, as
  ``K`` grows. So the plane in the other parameters alone is a ceiling already.
  The same holds for a cause with no share of the last atom.

The points above the fit's log-likelihood are then in a bounded set, so there
is a maximum. Where that set is inside the space it is closed there too, as the
likelihood tends to 0 at the edges that are left out.

**Atoms that never help.** With late entry every atom that some support covers
is kept. For one cause, atom ``j`` is left out if another, ``i``, is inside
every failure's interval that ``j`` is, and is run through by no unit that did
not run through ``j``: moving the hazard of ``j`` to ``i`` lowers no unit's
likelihood, at any coefficients. (A failure's own hazard before its interval is
among what it ran through.) So the maximum without ``j`` is the maximum. The
fit is compared at the same point with that hazard moved, and any difference is
added to the gap.

References
----------
.. [Prekopa1973] Prekopa, A. (1973), "On logarithmic concave measures and
   functions", Acta Scientiarum Mathematicarum 34, 335-343.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_array

from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    SIZES,
    SLOPES_AGREE,
    inverse_root,
    not_below_rounding,
    simplex_corners,
)

from ._cs_npmle import _phi

if TYPE_CHECKING:
    from ._cs_npmle import Structure
    from ._interval_npmle import Atoms

_EPS = float(np.finfo(float).eps)
#: An increment below this share of its run's hazard is taken as 0.
_NOTHING = 1e-9
#: The most numbers in the matrix of the terms: beyond, no proof is tried.
_MOST = 20_000_000


class Rows(NamedTuple):
    """The rows of a fit by atoms: what each unit ran through from its entry,
    and where it failed."""

    #: causes x atoms: where each cause's baseline may rise. The last atom,
    #: whose hazard is infinite, is in it only where causes share it.
    allowed: npt.NDArray
    #: The atom each unit entered at, and the first and last of its support.
    w: npt.NDArray
    a: npt.NDArray
    b: npt.NDArray
    #: The cause it failed of; -1 for one that is only known to have run up to
    #: ``a``, and -2 for a failure of unknown cause.
    cause: npt.NDArray
    n: npt.NDArray
    #: The atoms whose hazard is infinite and that causes share.
    ends: npt.NDArray


class Terms(NamedTuple):
    """The concave parts of the log-likelihood, each a function of a few
    ``s = theta[at] + beta[cause]'z[row]``, listed as ``(row, at)``."""

    #: One place for each ``s``: its row, and its ``theta`` (cause x atoms,
    #: laid flat).
    row: npt.NDArray
    at: npt.NDArray
    #: How many are of part 1; then part 2's ``s_lo`` and ``s_hi`` (positions;
    #: -1 for no ``s_lo``).
    ran: int
    lo: npt.NDArray
    hi: npt.NDArray
    #: Parts 3 and 4: the ``s`` of each failure's atom, which failure each is
    #: of, and whether it is of its cause.
    shared: npt.NDArray
    of: npt.NDArray
    own: npt.NDArray
    #: Whether the hazard of each of these failures' atom is infinite
    #: (part 4).
    last: npt.NDArray


def rows_of_atoms(atoms: "Atoms", n: npt.NDArray) -> Rows:
    """:class:`Rows` of an ``IntervalCoxPH`` fit."""
    allowed = np.ones((1, atoms.left.size), dtype=bool)
    allowed[0, -1] = False
    return Rows(
        allowed,
        atoms.w,
        atoms.a,
        atoms.b,
        np.where(atoms.finite, 0, -1),
        np.asarray(n, dtype=float),
        np.zeros(atoms.left.size, dtype=bool),
    )


def places_do_not_matter(
    xl: npt.NDArray, xr: npt.NDArray, cause: npt.NDArray
) -> bool:
    """Whether no failure of another cause, or of an unknown one, may lie in
    the interval ``(xl, xr]`` of any failure whose age is not known: where in
    it its cause's baseline rises then matters to that cause's own failures and
    to the units still running alone, as with one cause."""
    failed = np.flatnonzero(np.isfinite(xr))
    low, high, k = xl[failed], xr[failed], cause[failed]
    exact = low == high
    for i in np.flatnonzero(~exact):
        meets = np.where(
            exact,
            (low[i] < low) & (low <= high[i]),
            np.maximum(low, low[i]) < np.minimum(high, high[i]),
        )
        if k[i] < 0 or np.any(meets & (k != k[i])):
            return False
    return True


def rows_of_structure(s: "Structure", n: npt.NDArray) -> "Rows | None":
    """:class:`Rows` of a ``CoxPH`` fit of the full likelihood; ``None``
    where a window ends before the last atom (right truncation)."""
    N, last = np.size(n), s.left.size - 1
    if np.any(s.b[N:] < last):
        return None
    w = np.zeros(N, dtype=np.int64)
    w[s.row[N:]] = s.a[N:]
    # A unit that may have failed of any cause at any age from its support's
    # start on is only known to have run up to it
    cause = np.where(
        s.cause[:N] >= 0, s.cause[:N], np.where(s.b[:N] == last, -1, -2)
    )
    rows = Rows(
        s.allowed,
        w,
        s.a[:N],
        s.b[:N],
        cause,
        np.asarray(n, dtype=float),
        np.zeros(last + 1, dtype=bool),
    )
    return _ended(rows, np.array([last]))


def _ended(rows: Rows, atoms: npt.NDArray) -> "Rows | None":
    """The rows with an infinite hazard in each of ``atoms``, which no unit
    ran through; ``None`` where that is not known to be the best there."""
    allowed, a, cause = rows.allowed.copy(), rows.a.copy(), rows.cause.copy()
    ends = rows.ends.copy()
    m = allowed.shape[1]
    for j in atoms.tolist():
        causes = np.flatnonzero(allowed[:, j])
        cover = np.flatnonzero((cause != -1) & (a <= j) & (j <= rows.b))
        for i in cover.tolist():
            inside = np.zeros_like(allowed)
            inside[:, a[i] : rows.b[i] + 1] = allowed[:, a[i] : rows.b[i] + 1]
            k = int(cause[i])
            mine = inside.any(axis=0) if k == -2 else inside[k]
            if causes.size == 1 and k in (-2, causes[0]) and mine[j]:
                # Certain to fail there of this cause, if it runs up to it
                if not np.any(np.delete(inside, causes[0], axis=0)):
                    cause[i] = -1
                elif k >= 0 and mine.sum() == 1:
                    a[i], cause[i] = j, -1
                else:
                    return None
            elif mine[j]:
                if k == -2 or mine.sum() > 1:
                    return None
            elif np.any(mine[j + 1 : m]):
                return None
        if causes.size == 1:
            allowed[causes[0], j] = False
        elif causes.size > 1:
            ends[j] = True
    return rows._replace(allowed=allowed, a=a, cause=cause, ends=ends)


def _never_passed(rows: Rows) -> npt.NDArray:
    """The atoms some failure may be in and no unit ran through."""
    m = rows.ends.size
    through = np.zeros(m + 1)
    met = rows.a > rows.w
    np.add.at(through, rows.w[met], 1.0)
    np.add.at(through, rows.a[met], -1.0)
    return np.flatnonzero(
        (np.cumsum(through)[:m] < 0.5) & rows.allowed.any(axis=0) & ~rows.ends
    )


def _helpful(rows: Rows) -> npt.NDArray:
    """For one cause, the atoms but those that never help (the module's
    docstring)."""
    m = rows.allowed.shape[1]
    j = np.arange(m)[:, None]
    ran = (rows.w <= j) & (j < rows.a)
    failed = (rows.cause != -1) & (rows.a <= j) & (j <= rows.b)
    # How many failures j is in that i is not, and how many units ran
    # through i that did not through j
    f, r = failed.astype(float), ran.astype(float)
    in_all = (f.sum(axis=1)[:, None] - f @ f.T) < 0.5
    by_no_more = (r.sum(axis=1)[None, :] - r @ r.T) < 0.5
    beats = in_all & by_no_more
    same = beats & beats.T
    first = np.tri(m, k=-1, dtype=bool)
    # (of atoms alike, the first is kept)
    out = np.any(beats & (~same | first), axis=1)
    use = failed.any(axis=1) & ~out
    use[-1] = False
    return use & rows.allowed[0]


def _cut(rows: Rows) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray] | None":
    """Where each cause's runs start (causes x atoms), and the first and
    last atom each failure may be of; ``None`` where the likelihood is not
    known to be concave. A failure of unknown cause that can only be of one
    is given it, in ``rows``."""
    rows.cause.setflags(write=True)
    allowed = rows.allowed
    K, m = allowed.shape
    starts = np.zeros((K, m), dtype=bool)
    starts[:, 0] = True
    starts[:, rows.w[rows.w < m]] = True
    starts[:, rows.ends] = True
    first = np.full(rows.a.size, -1)
    last = np.full(rows.a.size, -1)
    failed = np.flatnonzero(rows.cause != -1)
    if not failed.size:
        return None
    a, b, k = rows.a[failed], rows.b[failed], rows.cause[failed]
    # How many atoms of its support each cause may use
    before = np.concatenate(
        [np.zeros((K, 1), int), np.cumsum(allowed, axis=1)], axis=1
    )
    many = before[:, b + 1] - before[:, a]
    unknown = k == -2
    if np.any((many[:, unknown] > 0).sum(axis=0) != 1):
        return None
    k = np.where(unknown, np.argmax(many > 0, axis=0), k)
    rows.cause[failed] = k
    own = many[k, np.arange(k.size)]
    if np.any(own == 0):
        return None
    # The next atom cause k may use at or after a, and the last by b
    up = np.where(allowed, np.arange(m), m)
    up = np.minimum.accumulate(up[:, ::-1], axis=1)[:, ::-1]
    down = np.maximum.accumulate(np.where(allowed, np.arange(m), -1), axis=1)
    lo, hi = up[k, a], down[k, b]
    first[failed], last[failed] = lo, hi
    one = lo == hi
    if np.any(many[:, ~one].sum(axis=0) != own[~one]):
        return None
    with_others = np.unique(lo[one & (allowed[:, lo].sum(axis=0) > 1)])
    starts[:, with_others] |= allowed[:, with_others]
    cuts = np.cumsum(starts, axis=1)
    if np.any(cuts[k, hi] != cuts[k, lo]):
        return None
    return starts, first, last


def _terms(
    rows: Rows,
    starts: npt.NDArray,
    first: npt.NDArray,
    last: npt.NDArray,
    d: npt.NDArray,
) -> "tuple[Terms, npt.NDArray] | None":
    """The parts of the likelihood at the increments ``d``, and ``theta``
    there: ``None`` where some failure has no chance."""
    K, m = d.shape
    theta = np.full((K, m), -np.inf)
    ran_row, ran_at = [], []
    ended = np.where(rows.cause == -1, rows.a, first)
    for k in range(K):
        heads = np.flatnonzero(starts[k])
        ends = np.append(heads[1:], m)
        for s, e in zip(heads.tolist(), ends.tolist()):
            theta[k, s:e] = np.log(np.cumsum(d[k, s:e]))
            # Units that entered by s and met some of the run
            met = np.flatnonzero((rows.w <= s) & (ended > s))
            at = np.minimum(ended[met], e) - 1
            some = theta[k, at] > -np.inf
            ran_row.append(met[some])
            ran_at.append(k * m + at[some])
    row, at = np.concatenate(ran_row), np.concatenate(ran_at)
    ran = row.size
    failed = np.flatnonzero(rows.cause != -1)
    cause = rows.cause[failed]
    f, g = first[failed], last[failed]
    with_others = rows.allowed[:, f].sum(axis=0) > 1
    alone = failed[~with_others]
    k_a, lo_at, hi_at = cause[~with_others], f[~with_others], g[~with_others]
    # A failure in one run ran through the part of it before its interval:
    # that is s_lo, met above, and is taken into part 2 there
    before = np.where(starts[k_a, lo_at], -1, k_a * m + lo_at - 1)
    before[before >= 0] = np.where(
        np.isfinite(theta.ravel()[before[before >= 0]]),
        before[before >= 0],
        -1,
    )
    has = np.flatnonzero(before >= 0)
    lo = np.full(alone.size, -1)
    lo[has] = ran + np.arange(has.size)
    hi = ran + has.size + np.arange(alone.size)
    parts_row = [row, alone[has], alone]
    parts_at = [at, before[has], k_a * m + hi_at]
    if not np.all(np.isfinite(theta.ravel()[parts_at[2]])):
        return None
    start = ran + has.size + alone.size
    both, j_b, k_b = failed[with_others], f[with_others], cause[with_others]
    live = d[:, j_b] > 0
    if not np.all(live[k_b, np.arange(both.size)]):
        return None
    of, which = np.nonzero(live.T)
    parts_row.append(both[of])
    parts_at.append(which * m + j_b[of])
    terms = Terms(
        np.concatenate(parts_row),
        np.concatenate(parts_at),
        ran,
        lo,
        hi,
        start + np.arange(of.size),
        of,
        which == k_b[of],
        rows.ends[j_b],
    )
    return terms, theta


def _slopes(t: Terms, s: npt.NDArray, n: npt.NDArray) -> npt.NDArray:
    """The derivative of the log-likelihood in each ``s`` (terms x
    points)."""
    e = np.exp(s)
    out = np.zeros_like(e)
    out[: t.ran] = -e[: t.ran]
    M = e[t.hi]
    has = t.lo >= 0
    y = M.copy()
    y[has] = e[t.lo[has]] * np.expm1(s[t.hi[has]] - s[t.lo[has]])
    k = 1.0 / np.expm1(y)
    out[t.hi] = k * M
    # (that s_lo was met is in part 1, -e^{s_lo} there)
    out[t.lo[has]] = -k[has] * e[t.lo[has]]
    if t.shared.size:
        one = _one(t, e)[t.of]
        out[t.shared] = t.own[:, None] + one * e[t.shared]
    return out * n[t.row][:, None]


def _sums(t: Terms, e: npt.NDArray) -> npt.NDArray:
    """The sum of ``e^s`` over the causes at each shared failure's atom."""
    out = np.zeros((t.last.size, e.shape[1]))
    np.add.at(out, t.of, e[t.shared])
    return out


def _one(t: Terms, e: npt.NDArray) -> npt.NDArray:
    """The first derivative, in ``lambda``, of the shared failures' second
    part."""
    lam = _sums(t, e)
    p0, p1, _ = _phi(np.where(t.last[:, None], 1.0, lam), 1)
    return np.where(t.last[:, None], -1.0 / lam, p1 / p0)


def _bends(
    t: Terms, s: npt.NDArray, n: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Minus the second derivatives at one point, as ``(i, j, value)`` over
    pairs of ``s``."""
    e = np.exp(s)
    M = e[t.hi]
    has = np.flatnonzero(t.lo >= 0)
    m = np.zeros(M.size)
    m[has] = e[t.lo[has]]
    y = M.copy()
    y[has] = m[has] * np.expm1(s[t.hi[has]] - s[t.lo[has]])
    k = 1.0 / np.expm1(y)
    kk = k * (1.0 + k)
    ran = np.arange(t.ran)
    i = [ran, t.hi, t.lo[has], t.lo[has], t.hi[has]]
    j = [ran, t.hi, t.lo[has], t.hi[has], t.lo[has]]
    cross = -(M * m * kk)[has]
    v = [
        e[: t.ran],
        kk * M**2 - k * M,
        (k * m + kk * m**2)[has],
        cross,
        cross,
    ]
    if t.shared.size:
        ev = e[t.shared]
        lam = _sums(t, e[:, None])[:, 0]
        p0, p1, p2 = _phi(np.where(t.last, 1.0, lam))
        one = np.where(t.last, -1.0 / lam, p1 / p0)
        two = np.where(t.last, 1.0 / lam**2, p2 / p0 - (p1 / p0) ** 2)
        i.append(t.shared)
        j.append(t.shared)
        v.append(-one[t.of] * ev)
        # Every pair of causes at one failure's atom
        size = np.bincount(t.of)
        a = np.repeat(np.arange(ev.size), size[t.of])
        begin = np.cumsum(size) - size
        run = np.arange(a.size) - np.repeat(
            np.cumsum(size[t.of]) - size[t.of], size[t.of]
        )
        b = begin[t.of[a]] + run
        i.append(t.shared[a])
        j.append(t.shared[b])
        v.append(-two[t.of[a]] * ev[a] * ev[b])
    at_i, at_j = np.concatenate(i), np.concatenate(j)
    return at_i, at_j, np.concatenate(v) * n[t.row[at_i]]


def _moved(rows: Rows, d: npt.NDArray) -> "tuple[Rows, npt.NDArray]":
    """The rows and increments of one cause with only the atoms that help:
    the hazard of the others moved to one that beats them."""
    use = _helpful(rows)
    if np.array_equal(use, rows.allowed[0]):
        return rows, d
    out = np.where(use, d[0], 0.0)
    kept = np.flatnonzero(use)
    for q in np.flatnonzero(~use & (d[0] > 0)).tolist():
        ran = (rows.w <= q) & (q < rows.a)
        failed = (rows.cause != -1) & (rows.a <= q) & (q <= rows.b)
        if not failed.any():
            continue
        lo, hi = rows.a[failed].max(), rows.b[failed].min()
        for i in kept[(kept >= lo) & (kept <= hi)].tolist():
            met = (rows.w <= i) & (i < rows.a)
            if not np.any(met & ~ran):
                out[i] += d[0, q]
                break
    return rows._replace(allowed=use[None, :]), out[None, :]


def shortfall(
    rows: "Rows | None",
    Z: npt.NDArray,
    beta: npt.NDArray,
    d: npt.NDArray,
) -> "float | None":
    """The most that the log-likelihood can be anywhere above its value at
    the coefficients ``beta`` (causes x covariates) and increments ``d``
    (causes x atoms), as the module's docstring proves it; ``None`` where it
    is not proven to be at most 1e-6.

    Parameters
    ----------
    rows : Rows or None
        The rows (:func:`rows_of_atoms`, :func:`rows_of_structure`).
    Z : ndarray
        The covariates that have a coefficient, about their centre.
    beta, d : ndarray
        The fit. ``d`` in the last atom is read only where causes share it.
    """
    if rows is None:
        return None
    d, beta = np.atleast_2d(d), np.atleast_2d(beta)
    if d.shape[1] < rows.allowed.shape[1]:
        # (an infinite last increment is not written)
        d = np.column_stack([d, np.zeros(d.shape[0])])
    d = np.where(rows.allowed, d, 0.0)
    with np.errstate(all="ignore"):
        here = _log_likelihood(rows, Z, beta, d)
        found = _best_ends(rows, d)
        if found is None:
            return None
        rows, moved = found
        cuts = _cut(rows)
        if cuts is None:
            return None
        moved = _no_dust(moved, cuts[0])
        made = _terms(rows, *cuts, moved)
        if made is None:
            return None
        gap = _ceiling(rows, cuts[0], made, Z, beta, moved)
        if gap is None:
            return None
        if moved is not d:
            gap += max(_value(made, Z, beta, rows.n) - here, 0.0)
    if not gap <= PROVEN_WITHIN:
        return None
    return not_below_rounding(gap, float(np.sum(rows.n)))


def _best_ends(
    rows: Rows, d: npt.NDArray
) -> "tuple[Rows, npt.NDArray] | None":
    """The rows and increments with an infinite hazard where no unit ran
    through and, for one cause, without the atoms that never help."""
    ends = _never_passed(rows)
    if ends.size:
        ended = _ended(rows, ends)
        if ended is None:
            return None
        rows, d = ended, np.where(ended.allowed, d, 0.0)
    if d.shape[0] == 1 and np.any(rows.w > 0):
        return _moved(rows, d)
    return rows, d


def _no_dust(d: npt.NDArray, starts: npt.NDArray) -> npt.NDArray:
    """``d`` without the increments that are next to nothing in their
    run."""
    run = np.cumsum(starts.ravel()) - 1
    total = np.bincount(run, d.ravel())[run].reshape(d.shape)
    dust = (d > 0) & (d <= _NOTHING * total)
    return np.where(dust, 0.0, d) if dust.any() else d


def _log_likelihood(
    rows: Rows, Z: npt.NDArray, beta: npt.NDArray, d: npt.NDArray
) -> float:
    """The log-likelihood, as it is written in the increments; of several
    causes only where the parts of the module's docstring give it (else
    minus infinity, so that nothing is proven of a point that is moved)."""
    if d.shape[0] != 1:
        cuts = _cut(rows)
        made = None if cuts is None else _terms(rows, *cuts, d)
        return -np.inf if made is None else _value(made, Z, beta, rows.n)
    r = np.exp(Z @ beta[0])
    H = np.append(0.0, np.cumsum(d[0]))
    out = -r * (H[rows.a] - H[rows.w])
    failed = rows.cause != -1
    y = r * (H[rows.b + 1] - H[rows.a])
    out[failed] += np.log(-np.expm1(-y[failed]))
    return float(rows.n @ out)


def _at(
    terms: Terms, theta: npt.NDArray, Z: npt.NDArray, beta: npt.NDArray
) -> npt.NDArray:
    """The value of each ``s``."""
    cause = terms.at // theta.shape[1]
    return theta.ravel()[terms.at] + np.sum(Z[terms.row] * beta[cause], axis=1)


def _value(
    made: tuple[Terms, npt.NDArray],
    Z: npt.NDArray,
    beta: npt.NDArray,
    n: npt.NDArray,
) -> float:
    """The log-likelihood, the sum of its parts."""
    t, theta = made
    s = _at(t, theta, Z, beta)
    e = np.exp(s)
    has = t.lo >= 0
    y = e[t.hi]
    y[has] = e[t.lo[has]] * np.expm1(s[t.hi[has]] - s[t.lo[has]])
    out = -float(e[: t.ran] @ n[t.row[: t.ran]])
    out += float(np.log(-np.expm1(-y)) @ n[t.row[t.hi]])
    if t.shared.size:
        lam = _sums(t, e[:, None])[:, 0]
        p0 = _phi(np.where(t.last, 1.0, lam), 0)[0]
        own = t.shared[t.own]
        second = np.where(t.last, -np.log(lam), np.log(p0))
        out += float((s[own] + second) @ n[t.row[own]])
    return out


def _ceiling(
    rows: Rows,
    starts: npt.NDArray,
    made: tuple[Terms, npt.NDArray],
    Z: npt.NDArray,
    beta: npt.NDArray,
    d: npt.NDArray,
) -> "float | None":
    """The tangent planes' ceiling (``maximum_proof.ceiling``) with the
    increments at 0 inside a run held there."""
    terms, theta = made
    K, m = d.shape
    p = Z.shape[1]
    free = d > 0
    # One share of an atom with an infinite hazard may be held as it is
    held_at = np.flatnonzero(rows.ends)
    free[np.argmax(d[:, held_at], axis=0), held_at] = False
    begins = starts | free
    every = np.arange(terms.at.size)
    # The coefficients in each s
    of_beta = (terms.at // m)[:, None] * p + np.arange(p)
    # An increment at 0 that does not lower the likelihood when it rises is
    # moved like the others (at most a few times)
    for _ in range(4):
        # Each theta's block: the last free increment at or before it
        block = np.cumsum((free | begins).ravel()) - 1
        used = np.unique(block[free.ravel()])
        name = np.full(block.max() + 1, -1)
        name[used] = np.arange(used.size)
        column = name[block]
        D = K * p + used.size
        if terms.at.size * D > _MOST:
            return None
        at = column[terms.at]
        moves = np.flatnonzero(at >= 0)
        Q = csr_array(
            (
                np.concatenate([Z[terms.row].ravel(), np.ones(moves.size)]),
                (
                    np.concatenate([np.repeat(every, p), moves]),
                    np.concatenate([of_beta.ravel(), K * p + at[moves]]),
                ),
            ),
            shape=(every.size, D),
        )
        s0 = _at(terms, theta, Z, beta)
        i, j, v = _bends(terms, s0, rows.n)
        bent = csr_array((v, (i, j)), shape=(every.size,) * 2)
        S = inverse_root((Q.T @ bent @ Q).toarray())
        if S is None:
            return None
        found = _planes(terms, Q, S, s0, rows.n)
        if found is None:
            return None
        top, mix = found
        # The slope in each held rise: that of every theta after it in its
        # block
        own = np.bincount(terms.at, mix, K * m)
        size = np.bincount(terms.at, np.abs(mix), K * m)
        held = (rows.allowed & ~free & ~begins & np.isfinite(theta)).ravel()
        after, sizes = _tails(own, block), _tails(size, block)
        # (one that no unit's chance depends on may be left where it is)
        up = held & (sizes > 0) & (after >= -64.0 * _EPS * sizes)
        if not up.any():
            return top
        free = free | up.reshape(free.shape)
        begins = begins | free
    return None


def _tails(v: npt.NDArray, block: npt.NDArray) -> npt.NDArray:
    """The sum of ``v`` from each place to the end of its ``block``."""
    back = np.cumsum(v[::-1])[::-1]
    ends = np.append(np.flatnonzero(np.diff(block)) + 1, v.size)
    return back - np.append(back, 0.0)[ends[block]]


def _planes(
    terms: Terms,
    Q: csr_array,
    S: npt.NDArray,
    s0: npt.NDArray,
    n: npt.NDArray,
) -> "tuple[float, npt.NDArray] | None":
    """The ceiling above the point ``s0``, and the derivative in each ``s``
    of the mix of the planes that is level; ``Q`` how each ``s`` moves with
    the parameters, and ``S`` one standard error of those in each
    direction."""
    D = Q.shape[1]
    g = S.T @ (Q.T @ _slopes(terms, s0[:, None], n)[:, 0])
    if not float(g @ g) <= PROVEN_WITHIN:
        return None
    corners = simplex_corners(D)
    has = terms.lo >= 0
    for size in SIZES:
        points = g + size * corners
        s = s0[:, None] + Q @ (S @ points.T)
        if not np.all(s[terms.hi[has]] > s[terms.lo[has]]):
            continue
        slopes = _slopes(terms, s, n)
        G = (S.T @ (Q.T @ slopes)).T
        if not np.all(np.isfinite(G)):
            continue
        M = G / size
        off = np.linalg.norm(M + corners, axis=1).max()
        if not off < SLOPES_AGREE / D:
            continue
        # The mix of the planes that is level, by the same factors as the
        # corners below
        system = np.column_stack([M, np.ones(D + 1)])
        factors = lu_factor(system, check_finite=False)
        mix = lu_solve(factors, np.eye(D + 1)[D], trans=1)
        if not mix.min() > 0:
            continue
        heights = np.sum((g - G) * points, axis=1)
        top = float(mix @ heights)
        if not top >= 0:
            continue
        rise = np.diag(top / mix) - heights[:, None]
        # Where all planes but one are as high as the point
        away = lu_solve(factors, rise, check_finite=False)[:D] / size
        region = s0[:, None] + Q @ (S @ away)
        if np.all(np.isfinite(region)) and np.all(
            region[terms.hi[has]] > region[terms.lo[has]]
        ):
            return top, slopes @ mix
    return None
