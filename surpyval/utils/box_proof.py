r"""Proof of a maximum by boxes, for a log-likelihood with no structure to
use, up to about four parameters.

:mod:`surpyval.utils.maximum_proof` needs a concave function. Here nothing is
needed but the formula. The model writes its log-likelihood with the functions
of :mod:`surpyval.utils.enclosures`, which then hold it, and its first and
second derivatives, over a whole box of parameters at once, rounding included.

The theorems and their proofs are in ``docs/proofs/general_prover.rst``;
what follows is the short of it.

**The peak** (:func:`peak`). In units of standard errors, ``t = S u`` with
``S`` a root of the inverse of the information at the fit, let every second
derivative over a box round the fit be within ``e < 1`` of minus the identity
(in the norm). Then from the slope ``g`` at the fit, in the same units,

.. math:: L(fit + S u) \le L(fit) + |g| |u| - (1 - e) |u|^2 / 2

in the box. So nothing in it is more than ``g^2 / (2 (1 - e))`` above the fit.
Beyond ``|u| = 2 |g| / (1 - e)`` all is lower than the fit: if the box holds
that ball, a maximum is inside the ball. ``L`` is strictly concave over the
box, so it is the only one there. That is the whole of the local proof
(:func:`local_maximum`), and says nothing of the rest of the parameter space.

A parameter may sit on an edge of its space (a variance of 0). There the slope
off the edge has to be below 0 over the whole box, and the rest is as above
in the other parameters.

**The rest of a region** (:func:`nowhere_above`). The region less the peak's
box is cut into boxes. A box with centre ``c`` and half widths ``r`` is done
where one of these is no higher than the level ``K`` asked about:

1. the upper end of the range of ``L`` over it;
2. ``L(c)`` and the largest ``|slope| r``, added over the parameters;
3. from any point ``p`` of it, with ``M`` the second derivatives over the box
   in units of ``r``: ``M <= m`` as a matrix gives

   .. math:: L(t) \le L(p) + \sum_i \max_{t_i} \left[ g_i(p) (t_i - p_i)
             + \tfrac{m}{2} \left(\tfrac{t_i - p_i}{r_i}\right)^2 \right]

   ``m`` is at most the largest sum of a row of ``V' M V`` (its diagonal as
   it is, the others in absolute value) for any ``V`` close to orthogonal.
   Where ``m <= 0`` it is taken as 0: ``L`` is concave over the box and lies
   below its tangent plane at ``p``. With ``p`` close to the highest point of
   the box the plane there is close to that height, so that boxes next to the
   peak need not be small.

or where the slope in one parameter keeps its sign over the box, every slope
in it is bounded, ``L`` has a finite upper end there, and the box is not at the
end of the region that the slope points to. ``L`` does not come as close as one
likes to its highest value over the region there: bounded slopes make it
continuous, and it rises from each point, inside the region. If the box is at
that end, ``L`` is at most what it is on the box's face there (whether or not
the slopes are bounded), and only that has to be looked at. Any other box is
halved.

So when no box is left, the highest point of the region is in the peak's box,
or in a box whose ceiling was found, and then no higher than ``K``. A box that
a slope settled may hold points that are higher than ``K`` where the highest
of all is in the peak's box and above ``K`` itself. So with a ``K`` below the
top of the peak that is left out the slopes are not used that way.

**Everything else** is the model's own argument: a ceiling for ``L`` outside
the region (its ``outside``). :func:`prove_maximum` puts the three together.

**What the author of a model's proof answers for.** The code refuses numbers
that are not finite, a fit outside the region or the parameter space, and a
region that reaches past the ends given for that space. The rest it cannot
see. Go through this list, and say in the docstring of the model's proof how
each is met:

1. ``terms`` is the model's log-likelihood, up to a constant that depends on
   no parameter, for every value in the region (compare the two at points of
   *every* chart, not only at the fit).
2. ``outside`` is a ceiling for the *same* ``terms``, constants and weights
   included, for *every* value that the parameters can have outside the
   region, and for what it tends to as they run off. It is worked out with
   ranges, and is the upper end. The best that a search or a grid found on an
   edge is a floor, and not a ceiling.
3. The region, its ends included, is in the parameter space. If an end is not
   a value of the model (a rate of 0), "proven" still says that nothing is
   higher, but the highest point may be on that end, and then the model has
   no maximum: say so where the fit is there, and do not use ``exists``.
4. ``outside=-inf`` says that there is nothing outside: the region is the
   whole parameter space, which is then closed and bounded.
5. For ``exists`` with ``continuous=True`` alone: ``L`` is continuous on the
   region, with values from minus infinity up. A formula can jump and stay
   bounded: at ``1 / x`` with ``x = 0``, inside a function that levels off
   (``log_expit(-1 / p)``), at ``power(x, p)`` where both are 0, at a
   product of 0 and infinity, and at infinity less infinity (``log(x) -
   log(y)`` where both are 0). There the top may only be tended to, and
   reached by no parameters. "Proven", "higher" and ``only_one`` do not need
   it: next to such a point the slopes have no bound, or one on the side
   that the jump goes to, and what is said of them holds. A function of
   one's own (``Jet.chain``) has to give ranges with no bound at the ends of
   its domain and where it jumps, and to hold the value and both derivatives
   over the whole range.
6. ``lower`` and ``upper`` are given wherever the parameter space ends. The
   box round a peak, and so a local maximum, ``exists`` and ``only_one``, is
   otherwise taken to be all inside.
7. Nothing in ``terms`` uses the range of a parameter (``p[0].v``) as if it
   were a constant: its derivative would be lost.
8. The data are the numbers meant: a change of units is made with ranges
   (``constant(x) / s``) or by a power of 2.
9. Where a part is worked out in two ways (``intersect``,
   ``log_ndtr_between``), the slopes and second derivatives of both have
   bounds wherever their overlap has.

The answers are "proven", "higher" with a point where ``L`` is above ``K``
(which is a proof too), and "unfinished", with what was left when the budget
ran out.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Union

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import Iv, Jet, trusted
from surpyval.utils.maximum_proof import PROVEN_WITHIN, inverse_root

Array = npt.NDArray

#: A model's log-likelihood: from a :class:`~surpyval.utils.enclosures.Jet`
#: for each parameter, the terms of its rows as a ``Jet`` whose last axis is
#: the rows, or a list of such. (A term made with ``order=0`` has no
#: derivatives, and then the sum is known by its range alone.)
Terms = Callable[[list[Jet]], Union[Jet, Sequence[Jet]]]

#: Entries (boxes times rows) worked on at once
_ENTRIES = 60_000
#: The share of the region, in every parameter, below which a box is small
_SMALL = 1.0 / 4096.0
#: Boxes looked at before the search gives up
BOXES = 400_000
_EPS = float(np.finfo(float).eps)


class Values(NamedTuple):
    """The log-likelihood over boxes: its range, and those of its slopes
    (boxes by parameters) and second derivatives (by parameters again)."""

    value: Iv
    slope: "Iv | None"
    bend: "Iv | None"


class Peak(NamedTuple):
    """What :func:`peak` found."""

    #: The box round the fit in which it is proven to be the only peak.
    lo: Array
    hi: Array
    #: The most that anything in the box is above the fit.
    gap: float
    #: A maximum is within this much of the fit, in each parameter; ``None``
    #: where that is not proven.
    within: "Array | None"
    #: The same in standard errors, all parameters taken together.
    radius: float
    #: The log-likelihood is at most this in the box.
    top: float = np.inf


class Found(NamedTuple):
    """How a search of a region ended."""

    #: ``"proven"``, ``"higher"`` or ``"unfinished"``.
    status: str
    #: The highest ceiling among the boxes that were done (minus infinity
    #: where the slopes alone settled every one).
    ceiling: float
    #: Where ``"higher"``: a point above the level.
    point: "Array | None"
    #: Where ``"unfinished"``: the ends of the smallest box that holds all
    #: that was left, and how many boxes that was.
    left: "tuple[Array, Array] | None"
    remaining: int
    #: How many boxes were looked at.
    boxes: int


class Maximum(NamedTuple):
    """What :func:`prove_maximum` found."""

    #: ``"proven"``: nowhere is it more than ``gap`` above the fit;
    #: ``"higher"``: ``point`` is; ``"unfinished"``: neither was shown.
    status: str
    #: The most that anything can be above the fit.
    gap: "float | None"
    #: Whether it is proven that there is a maximum at all.
    exists: bool
    #: Whether it is proven that there is only one, and it is at the fit.
    only_one: bool
    peak: "Peak | None"
    search: "Found | None"
    point: "Array | None"


# -- the likelihood over boxes ------------------------------------------------


def evaluate(
    terms: Terms,
    lo: Array,
    hi: Array,
    order: int = 0,
    turn: "Array | None" = None,
) -> Values:
    """The log-likelihood over the boxes ``[lo, hi]`` (each boxes by
    parameters), with ``order`` derivatives: in the parameters, or in ``u``
    where the parameters are ``turn @ u`` and a constant.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.box_proof import evaluate
    >>> from surpyval.utils.enclosures import log
    >>> x = np.array([1.0, 2.0, 6.0])
    >>> def terms(p):
    ...     return log(p[0]) - p[0] * x
    >>> out = evaluate(terms, np.array([[0.25]]), np.array([[0.5]]), 1)
    >>> out.value.lo.round(3), out.value.hi.round(3)
    (array([-8.659]), array([-4.329]))
    """
    lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
    boxes, d = lo.shape
    turn = np.eye(d) if turn is None else turn
    params = [
        Jet(
            Iv(lo[:, i : i + 1], hi[:, i : i + 1]),
            (
                {int(j): Iv(turn[i, j]) for j in np.flatnonzero(turn[i])}
                if order
                else None
            ),
            order=order,
        )
        for i in range(d)
    ]
    with np.errstate(all="ignore"):
        found = terms(params)
        parts = [found] if isinstance(found, Jet) else list(found)
        total = parts[0].sum()
        for part in parts[1:]:
            total = total + part.sum()
    if not isinstance(total, Jet):
        raise ValueError("the terms do not depend on the parameters")

    def column(x: Iv) -> Iv:
        shape = (boxes, 1)
        return Iv(
            np.broadcast_to(x.lo, shape)[:, 0],
            np.broadcast_to(x.hi, shape)[:, 0],
        )

    value = column(total.v)
    slope = bend = None
    if total.order < order:
        # A part that has no derivatives: nothing is known of the sum's
        none = np.full((boxes, d), np.inf)
        more = np.full((boxes, d, d), np.inf)
        return Values(
            value,
            Iv(-none, none),
            Iv(-more, more) if order == 2 else None,
        )
    if order:
        slope = Iv(np.zeros((boxes, d)), np.zeros((boxes, d)))
        for i, g in total.g.items():
            g = column(g)
            slope.lo[:, i], slope.hi[:, i] = g.lo, g.hi
    if order == 2:
        bend = Iv(np.zeros((boxes, d, d)), np.zeros((boxes, d, d)))
        for (i, j), h in total.h.items():
            h = column(h)
            for a, b in ((i, j), (j, i)):
                bend.lo[:, a, b], bend.hi[:, a, b] = h.lo, h.hi
    return Values(value, slope, bend)


def _raised(total: Array, sizes: Array) -> Array:
    """A sum of a few dozen products, raised by more than its rounding."""
    out = total + 128.0 * _EPS * sizes + 1e-300
    return np.where(np.isnan(out), np.inf, out)


# -- the peak -----------------------------------------------------------------


#: Half the width of the peak's box tried, in standard errors
_ROOMS = (3.0, 2.0, 1.4, 1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02)
_SMALL_ROOMS = (0.01, 3e-3, 1e-3, 1e-4)
#: Those tried where any box will do
_FEW = (0.1, 0.02)


def _information(terms: Terms, at: Array) -> "tuple[Array, Array]":
    """The slope and minus the second derivative at a point, as numbers."""
    out = evaluate(terms, at[None], at[None], 2)
    assert out.slope is not None and out.bend is not None
    return out.slope.mid[0], -out.bend.mid[0]


def _bounded(
    at: npt.ArrayLike,
    lower: "npt.ArrayLike | None",
    upper: "npt.ArrayLike | None",
) -> tuple[Array, Array, Array]:
    """The point and the ends of the parameter space, checked."""
    at = np.atleast_1d(np.asarray(at, dtype=float))
    low, high = (
        (
            np.full(at.size, end)
            if x is None
            else np.atleast_1d(np.asarray(x, dtype=float))
        )
        for x, end in ((lower, -np.inf), (upper, np.inf))
    )
    if not np.all(np.isfinite(at)):
        raise ValueError("the point has to be finite")
    # (a nan fails every comparison)
    if not np.all((low <= at) & (at <= high)):
        raise ValueError(
            "the point has to be in the parameter space, between `lower` "
            "and `upper`"
        )
    return at, low, high


def peak(
    terms: Terms,
    at: npt.ArrayLike,
    lower: "npt.ArrayLike | None" = None,
    upper: "npt.ArrayLike | None" = None,
    wide: bool = False,
    within: float = PROVEN_WITHIN,
) -> "Peak | None":
    """A box round ``at`` in which it is proven that nothing is more than
    ``within`` higher; ``None`` where there is none.

    ``lower`` and ``upper`` are the ends of the parameter space, part of it.
    A parameter that is at one is taken to have its maximum there, and it is
    checked that the likelihood falls off it. The box never leaves them.

    ``wide`` looks for the largest, last by cutting it into parts and taking
    the worst of their second derivatives: for a search of the rest, which a
    small box leaves the flat top of the peak to.
    """
    at, low, high = _bounded(at, lower, upper)
    if not trusted():
        return None
    d = at.size
    slope, information = _information(terms, at)
    held = (at <= low) | (at >= high)
    free = np.flatnonzero(~held)
    # (off an edge the second derivative may have no bound: x^1.5 at 0)
    if not np.all(np.isfinite(information[np.ix_(free, free)])):
        return None
    # The parameters are S u and a constant, a held one its own u
    S = np.eye(d)
    error = np.zeros(d)
    if free.size:
        root = inverse_root(information[np.ix_(free, free)])
        if root is None:
            return None
        S[np.ix_(free, free)] = root
        error[free] = np.sqrt(np.sum(root**2, axis=1))
    for i in np.flatnonzero(held):
        # No standard error: as far as the likelihood takes to fall by 1
        fall = abs(slope[i])
        error[i] = 1.0 / fall if 0 < fall < np.inf else max(abs(at[i]), 1.0)
    here = evaluate(terms, at[None], at[None], 1, S)
    assert here.slope is not None
    # (the norm of the slope at the fit, in units of standard errors)
    size = float(np.linalg.norm(here.slope.size[0, free]))
    # (squares below 1e-324 are lost in it)
    size = size * (1.0 + 64.0 * _EPS) + 1e-150
    value = float(here.value.hi[0])
    if not (np.isfinite(value) and np.isfinite(here.value.lo[0])):
        return None

    def judged(
        box: tuple[Array, Array], over: Any, g: Iv, h: Iv
    ) -> "Peak | None":
        if not np.all(np.isfinite(over)):
            return None
        return _peak_in(at, box, (low, high), S, free, size, g, h, within)

    def finished(found: Peak) -> Peak:
        return found._replace(
            top=float(np.nextafter(value + found.gap, np.inf))
        )

    def boxed(room: Array) -> tuple[Array, Array]:
        reach = np.asarray(room)[:, None] * error
        return np.maximum(at - reach, low), np.minimum(at + reach, high)

    # The boxes from the largest down, a few at a time
    best, reached = None, 0.0
    for rooms in (_ROOMS, _SMALL_ROOMS) if wide else (_FEW, _SMALL_ROOMS):
        lo, hi = boxed(np.asarray(rooms))
        out = _in_parts(terms, lo, hi, 2, S)
        assert out.slope is not None and out.bend is not None
        for k in range(len(rooms)):
            best = judged(
                (lo[k], hi[k]),
                out.value.hi[k],
                out.slope[k],
                out.bend[k],
            )
            if best is not None:
                reached = rooms[k]
                break
        if best is not None:
            break
    if best is None:
        return None
    if not wide or d > 4:
        return finished(best)
    for room in _ROOMS:
        if room <= reached:
            break
        lo, hi = boxed(np.array([room]))
        parts = _cut(lo[0], hi[0], (16, 8, 4, 3)[d - 1])
        out = _in_parts(terms, *parts, 2, S)
        assert out.slope is not None and out.bend is not None
        found = judged(
            (lo[0], hi[0]), out.value.hi, _all(out.slope), _all(out.bend)
        )
        if found is not None:
            return finished(found)
    return finished(best)


def _cut(lo: Array, hi: Array, parts: int) -> tuple[Array, Array]:
    """A box cut into ``parts`` in every parameter."""
    d = lo.size
    # (the last end is the box's own, whatever the rounding)
    ends = lo + (hi - lo) * np.linspace(0.0, 1.0, parts + 1)[:, None]
    ends[-1] = hi
    pick = np.indices((parts,) * d).reshape(d, -1).T
    own = np.arange(d)
    return ends[pick, own], ends[pick + 1, own]


def _all(x: Iv) -> Iv:
    """The range over every box."""
    return Iv(np.min(x.lo, axis=0), np.max(x.hi, axis=0))


def _peak_in(
    at: Array,
    box: tuple[Array, Array],
    space: tuple[Array, Array],
    S: Array,
    free: Array,
    size: float,
    slope: Iv,
    bend: Iv,
    allowed: float,
) -> "Peak | None":
    lo, hi = box
    low, high = space
    # (a box so narrow that it rounds to nothing says nothing)
    if not np.all(((lo < at) & (at < hi))[free]):
        return None
    d, k = at.size, free.size
    inward = np.ones(d, dtype=bool)
    inward[free] = False
    for i in np.flatnonzero(inward):
        # The likelihood falls off the edge, over the whole box
        if low[i] == high[i]:
            continue
        falls = slope.hi[i] < 0 if at[i] <= low[i] else slope.lo[i] > 0
        if not (falls and lo[i] < hi[i]):
            return None
    if not k:
        return Peak(lo, hi, 0.0, np.zeros(d), 0.0)
    # The second derivatives in u, and 1 on the diagonal, as large as they
    # get (the norm of a matrix is at most the root of the sum of its squares)
    if not np.all(np.isfinite(slope[free].size)):
        return None
    off = (bend[np.ix_(free, free)] + np.eye(k)).size
    e = float(np.linalg.norm(off)) * (1.0 + 64.0 * _EPS)
    if not e < 0.9:
        return None
    gap = 0.5 * size**2 / (1.0 - e) * (1.0 + 64.0 * _EPS) + 1e-300
    if not gap <= allowed:
        return None
    radius = 2.0 * size / (1.0 - e) * (1.0 + 64.0 * _EPS)
    within: "Array | None" = np.zeros(d)
    assert within is not None
    root = S[np.ix_(free, free)]
    within[free] = radius * np.sqrt(np.sum(root**2, axis=1)) * (1 + 1e-12)
    room = np.minimum(at - lo, hi - at)[free] * (1.0 - 1e-12)
    if not np.all(within[free] < room):
        within = None
    return Peak(lo, hi, gap, within, radius)


def _in_parts(
    terms: Terms, lo: Array, hi: Array, order: int, turn: Array
) -> Values:
    """:func:`evaluate`, a few boxes at a time."""
    step = 64
    parts = [
        evaluate(terms, lo[k : k + step], hi[k : k + step], order, turn)
        for k in range(0, lo.shape[0], step)
    ]
    if len(parts) == 1:
        return parts[0]

    def joined(xs: list) -> Any:
        if xs[0] is None:
            return None
        return Iv(
            np.concatenate([x.lo for x in xs]),
            np.concatenate([x.hi for x in xs]),
        )

    return Values(*(joined([p[j] for p in parts]) for j in range(3)))


def climb(
    terms: Terms,
    at: npt.ArrayLike,
    lower: "npt.ArrayLike | None" = None,
    upper: "npt.ArrayLike | None" = None,
    steps: int = 50,
) -> Array:
    """Where Newton's method leads to from ``at``, inside ``[lower,
    upper]``: a place to take a proof from, and no part of one."""
    here, low, high = _bounded(at, lower, upper)
    value = float(evaluate(terms, here[None], here[None]).value.mid[0])
    for _ in range(steps):
        g, information = _information(terms, here)
        held = ((here <= low) & (g < 0)) | ((here >= high) & (g > 0))
        free = np.flatnonzero(~held)
        if not free.size:
            break
        part = information[np.ix_(free, free)]
        if not (np.all(np.isfinite(g[free])) and np.all(np.isfinite(part))):
            break
        scale = np.sqrt(np.maximum(np.abs(np.diag(part)), 1e-300))
        w, V = np.linalg.eigh(part / np.outer(scale, scale))
        w = np.maximum(np.abs(w), 1e-10)
        step = np.zeros(here.size)
        step[free] = (V @ ((V.T @ (g[free] / scale)) / w)) / scale
        for _ in range(40):
            point = np.clip(here + step, low, high)
            there = float(
                evaluate(terms, point[None], point[None]).value.mid[0]
            )
            if there >= value:
                break
            step *= 0.5
        else:
            break
        small = np.all(np.abs(point - here) <= 4.0 * _EPS * np.abs(here))
        done = small or there - value <= _EPS * abs(value)
        here, value = point, there
        if done:
            break
    return here


# -- the search ---------------------------------------------------------------


def _curved(bend: Iv, r: Array) -> Array:
    """``m`` of the module's formula: for each box, a number that every
    second derivative in its range, in units of the half widths, is at most
    as a matrix. Infinite where the ranges are."""
    n, d = r.shape
    scale = r[:, :, None] * r[:, None, :]
    with np.errstate(over="ignore", invalid="ignore"):
        lo, hi = bend.lo * scale, bend.hi * scale
    good = np.all(np.isfinite(lo) & np.isfinite(hi), axis=(1, 2))
    out = np.full(n, np.inf)
    if not np.any(good):
        return out
    middle = 0.5 * (lo[good] + hi[good])
    # (with what r_i r_j loses where it is next to 0)
    half = 0.5 * (hi[good] - lo[good]) + 1e-322 * bend.size[good]
    V = np.linalg.eigh(middle)[1]
    turned = np.swapaxes(V, 1, 2)
    size = np.abs(turned) @ (np.abs(middle) + half) @ np.abs(V)
    wide = np.abs(turned) @ half @ np.abs(V) + 128.0 * _EPS * size + 1e-300
    M = turned @ middle @ V
    diagonal = np.arange(d)
    top = M[:, diagonal, diagonal] + wide[:, diagonal, diagonal]
    others = np.abs(M) + wide
    others[:, diagonal, diagonal] = 0.0
    top = np.max(top + np.sum(others, axis=2), axis=1)
    # V is within a few units of rounding of orthogonal (that is checked:
    # the norm of V'V - 1 is at most d times its largest entry), and |V'x|^2
    # within as much of |x|^2
    away = np.max(np.abs(turned @ V - np.eye(d)), axis=(1, 2))
    top = np.where(
        d * (away + 8.0 * d * _EPS) < 1e-12, top + 1e-11 * np.abs(top), np.inf
    )
    out[good] = top
    return out


def _from_point(
    value: Array, slope: Iv, down: Array, up: Array, m: Array, r: Array
) -> Array:
    """The ceiling 3. of the module's docstring, from points with the boxes'
    ends ``down`` below them and ``up`` above."""
    m = np.maximum(m, 0.0)[:, None]
    with np.errstate(all="ignore"):
        share = np.where(r > 0, 1.0 / np.where(r > 0, r, 1.0), 0.0)
        above = np.maximum(slope.hi * up, 0.0) + 0.5 * m * (up * share) ** 2
        below = (
            np.maximum(-slope.lo * down, 0.0) + 0.5 * m * (down * share) ** 2
        )
        most = np.maximum(above, below)
        total = np.sum(most, axis=1)
        return _raised(value + total, np.abs(value) + total)


def _best_in_box(g: Array, M: Array, r: Array) -> Array:
    """Close to where ``g h + h' M h / 2`` is highest over ``|h| <= r``."""
    h = np.zeros_like(r)
    diagonal = np.einsum("nii->ni", M)
    for _ in range(12):
        for i in range(r.shape[1]):
            push = g[:, i] + np.einsum("nj,nj->n", M[:, i], h)
            push = push - diagonal[:, i] * h[:, i]
            curve = diagonal[:, i]
            inside = np.where(
                curve < 0,
                push / np.where(curve < 0, -curve, 1.0),
                np.where(push >= 0, np.inf, -np.inf),
            )
            h[:, i] = np.clip(inside, -r[:, i], r[:, i])
    return h


class _Search:
    def __init__(
        self,
        terms: Terms,
        lo: Array,
        hi: Array,
        level: float,
        high: float,
        aim: float,
        by_slope: bool,
        rows: int,
    ) -> None:
        self.terms, self.lo, self.hi = terms, lo, hi
        self.level, self.high, self.aim = level, high, aim
        self.by_slope = by_slope
        self.at_once = max(4, min(2048, _ENTRIES // max(rows, 1)))
        self.ceiling = -np.inf
        self.point: "Array | None" = None

    def done(self, ceiling: Array, small: Array) -> Array:
        """Which boxes are done, and the highest of their ceilings kept."""
        ok = (ceiling <= self.aim) | (small & (ceiling <= self.level))
        if np.any(ok):
            self.ceiling = max(self.ceiling, float(np.max(ceiling[ok])))
        return ok

    def higher(self, points: Array, value: Iv) -> bool:
        # (never where it may be plus infinity, which is outside its domain)
        least = np.where(np.isfinite(value.hi), value.lo, -np.inf)
        k = int(np.argmax(least))
        if least[k] > self.high:
            self.point = points[k].copy()
            return True
        return False

    def small(self, lo: Array, hi: Array) -> Array:
        """Which boxes are small beside the region."""
        return np.all(hi - lo <= _SMALL * (self.hi - self.lo), axis=1)

    def step(self, lo: Array, hi: Array) -> "tuple[Array, Array]":
        """The boxes that are left of these, halved."""
        small = self.small(lo, hi)
        over = evaluate(self.terms, lo, hi, 0).value.hi
        keep = ~self.done(over, small)
        if not np.any(keep):
            return lo[:0], hi[:0]
        lo, hi, over, small = lo[keep], hi[keep], over[keep], small[keep]
        bounded = np.isfinite(over)
        out = evaluate(self.terms, lo, hi, 2)
        slope, bend = out.slope, out.bend
        assert slope is not None and bend is not None
        c = np.clip(0.5 * lo + 0.5 * hi, lo, hi)
        r = np.maximum(hi - c, c - lo) * (1.0 + 4.0 * _EPS)
        at = evaluate(self.terms, c, c, 1)
        assert at.slope is not None
        if self.higher(c, at.value):
            return lo[:0], hi[:0]
        with np.errstate(all="ignore"):
            # The slopes again, from the centre's and the second derivatives.
            # (These are used only where the slopes are bounded too: then
            # there is a slope at every point of the box.)
            steep = ~np.all(np.isfinite(slope.size) | (hi == lo), axis=1)
            reach = np.sum(bend.size * r[:, None, :], axis=2)
            steep |= ~np.all(np.isfinite(reach), axis=1)
            reach = np.where(steep[:, None], np.inf, reach)
            reach = _raised(reach, reach + at.slope.size)
            slope = Iv(
                np.maximum(slope.lo, at.slope.lo - reach),
                np.minimum(slope.hi, at.slope.hi + reach),
            )
            linear = np.sum(np.where(r > 0, slope.size * r, 0.0), axis=1)
            over = np.minimum(
                over,
                _raised(at.value.hi + linear, np.abs(at.value.hi) + linear),
            )
        m = np.where(steep, np.inf, _curved(bend, r))
        over = np.minimum(
            over, _from_point(at.value.hi, at.slope, c - lo, hi - c, m, r)
        )
        keep = ~self.done(over, small)
        # Where the slope keeps its sign: gone, or down to a face. Gone only
        # where every slope along the box is finite, so that the likelihood
        # is smooth at each point of it
        flat = hi == lo
        smooth = np.all(np.isfinite(slope.size) | flat, axis=1)
        smooth &= bounded & self.by_slope
        for i in range(lo.shape[1]):
            known = keep & bounded & (hi[:, i] > lo[:, i])
            rises = known & (slope.lo[:, i] > 0)
            falls = known & (slope.hi[:, i] < 0)
            last, first = hi[:, i] >= self.hi[i], lo[:, i] <= self.lo[i]
            keep &= ~(smooth & ((rises & ~last) | (falls & ~first)))
            up, down = rises & last, falls & first
            lo[up, i] = hi[up, i]
            hi[down, i] = lo[down, i]
        if not np.any(keep):
            return lo[:0], hi[:0]
        lo, hi, small, m = lo[keep], hi[keep], small[keep], m[keep]
        c, r = c[keep], r[keep]
        slope, bend = slope[keep], bend[keep]
        value, tilt = at.value[keep], at.slope[keep]
        # From close to the highest point of each box
        with np.errstate(all="ignore"):
            M = bend.mid
            fine = np.isfinite(m) & np.all(np.isfinite(tilt.mid), axis=1)
            scaled = 0.5 * np.maximum(m, 0.0) * r.shape[1]
            slack = self.level - value.mid
        worth = np.flatnonzero(fine & (scaled < np.maximum(1.0, slack)))
        clear = np.zeros(lo.shape[0], dtype=bool)
        if worth.size:
            lw, hw = lo[worth], hi[worth]
            # (a box cut down to a face has its centre on it)
            start = np.clip(c[worth], lw, hw)
            shift = start - c[worth]
            g = tilt.mid[worth] + np.einsum("nij,nj->ni", M[worth], shift)
            h = _best_in_box(g, M[worth], np.minimum(hw - start, start - lw))
            p = np.clip(start + h, lw, hw)
            there = evaluate(self.terms, p, p, 1)
            assert there.slope is not None
            if self.higher(p, there.value):
                return lo[:0], hi[:0]
            ceiling = _from_point(
                there.value.hi, there.slope, p - lw, hw - p, m[worth], r[worth]
            )
            clear[worth] = self.done(ceiling, small[worth])
        return self.halve(lo[~clear], hi[~clear], slope[~clear], bend[~clear])

    def halve(
        self, lo: Array, hi: Array, slope: Iv, bend: Iv
    ) -> "tuple[Array, Array]":
        if not lo.shape[0]:
            return lo, hi
        wide = hi - lo
        with np.errstate(all="ignore"):
            # The parameter whose range costs the ceiling the most
            cost = slope.size * wide + 0.25 * wide * np.sum(
                bend.size * wide[:, None, :], axis=2
            )
            share = wide / np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
            unknown = ~np.all(np.isfinite(cost) | (wide == 0), axis=1)
            cost = np.where(unknown[:, None], share, cost)
        cost = np.where(wide > 0, cost, -1.0)
        i = np.argmax(cost, axis=1)
        k = np.arange(lo.shape[0])
        cut = 0.5 * lo[k, i] + 0.5 * hi[k, i]
        left_hi, right_lo = hi.copy(), lo.copy()
        left_hi[k, i] = cut
        right_lo[k, i] = cut
        return np.concatenate([lo, right_lo]), np.concatenate([left_hi, hi])


def _around(lo: Array, hi: Array, hole: "Peak | None") -> tuple[Array, Array]:
    """Boxes that cover the region but for the peak's box."""
    if hole is None:
        return lo[None].copy(), hi[None].copy()
    lows, highs = [], []
    lo, hi = lo.copy(), hi.copy()
    for i in range(lo.size):
        a, b = max(hole.lo[i], lo[i]), min(hole.hi[i], hi[i])
        if a > b:
            # (the peak's box is not in the region)
            lows.append(lo.copy())
            highs.append(hi.copy())
            return np.array(lows), np.array(highs)
        if a > lo[i]:
            lows.append(lo.copy())
            end = hi.copy()
            end[i] = a
            highs.append(end)
        if b < hi[i]:
            start = lo.copy()
            start[i] = b
            lows.append(start)
            highs.append(hi.copy())
        lo[i], hi[i] = a, b
    d = lo.size
    return (
        np.array(lows).reshape(-1, d),
        np.array(highs).reshape(-1, d),
    )


def nowhere_above(
    terms: Terms,
    lo: npt.ArrayLike,
    hi: npt.ArrayLike,
    level: float,
    but_for: "Peak | None" = None,
    boxes: int = BOXES,
    rows: "int | None" = None,
    higher: "float | None" = None,
    aim: "float | None" = None,
) -> Found:
    """Whether the log-likelihood is at most ``level`` everywhere in the
    region ``[lo, hi]`` (ends included, all of them finite), leaving out the
    box of a :func:`peak` where one is given.

    Parameters
    ----------
    terms : callable
        The log-likelihood (:data:`Terms`).
    lo, hi : array like
        The region.
    level : float
        The level.
    but_for : Peak, optional
        The part that is settled already. "proven" says nothing of it.
    boxes : int, optional
        How many boxes to look at before giving up.
    rows : int, optional
        How many rows ``terms`` has, which only sets how many boxes are
        worked on at once. Found by calling it if not given.
    higher : float, optional
        What a point has to be above for the search to stop at it; the level
        if not given, and never less.
    aim : float, optional
        A lower level to try for: a box is let pass between the two only
        once it is small. :func:`prove_maximum` aims at the fit itself,
        below which nothing else can be as high.

    Returns
    -------
    Found

    Examples
    --------
    Two peaks, at -1 and at 1, the second the higher by 0.2:

    >>> import numpy as np
    >>> from surpyval.utils.box_proof import nowhere_above
    >>> def terms(p):
    ...     return 0.1 * p[0] - (p[0].square() - 1.0).square()
    >>> nowhere_above(terms, [-3.0], [3.0], 0.11).status
    'proven'
    >>> found = nowhere_above(terms, [-3.0], [3.0], 0.09)
    >>> found.status, bool(found.point[0] > 0.8)
    ('higher', True)
    """
    lo = np.atleast_1d(np.asarray(lo, dtype=float))
    hi = np.atleast_1d(np.asarray(hi, dtype=float))
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("the region's ends have to be finite")
    if lo.shape != hi.shape or not np.all(lo <= hi):
        raise ValueError("the region's `lo` has to be at or below its `hi`")
    if np.isnan(level):
        raise ValueError("the level is not a number")
    if not trusted():
        return Found("unfinished", -np.inf, None, (lo, hi), 1, 0)
    if rows is None:
        rows = _rows(terms, lo)
    high = level if higher is None else max(level, higher)
    aim = level if aim is None else min(aim, level)
    # (a box may rise into the part that is left out)
    by_slope = but_for is None or but_for.top <= level
    search = _Search(terms, lo, hi, level, high, aim, by_slope, rows)
    waiting = [_around(lo, hi, but_for)]
    looked = 0
    while waiting:
        a, b = waiting.pop()
        k = search.at_once
        while a.shape[0] < k and waiting:
            more = waiting.pop()
            a, b = np.concatenate([more[0], a]), np.concatenate([more[1], b])
        if a.shape[0] > k:
            waiting.append((a[:-k], b[:-k]))
            a, b = a[-k:].copy(), b[-k:].copy()
        if not a.shape[0]:
            continue
        if looked >= boxes:
            waiting.append((a, b))
            break
        looked += a.shape[0]
        a, b = search.step(a, b)
        if search.point is not None:
            return Found(
                "higher", search.ceiling, search.point, None, 0, looked
            )
        if a.shape[0]:
            waiting.append((a, b))
    if waiting:
        lows = np.concatenate([w[0] for w in waiting])
        highs = np.concatenate([w[1] for w in waiting])
        left = lows.min(axis=0), highs.max(axis=0)
        return Found(
            "unfinished", search.ceiling, None, left, lows.shape[0], looked
        )
    return Found("proven", search.ceiling, None, None, 0, looked)


def _rows(terms: Terms, at: Array) -> int:
    with np.errstate(all="ignore"):
        found = terms([Jet(Iv(np.full((1, 1), a)), order=0) for a in at])
    parts = [found] if isinstance(found, Jet) else list(found)
    return sum(p.v.shape[-1] if p.v.shape else 1 for p in parts)


# -- the whole proof ----------------------------------------------------------


def prove_maximum(
    terms: Terms,
    at: npt.ArrayLike,
    lo: npt.ArrayLike,
    hi: npt.ArrayLike,
    outside: float,
    lower: "npt.ArrayLike | None" = None,
    upper: "npt.ArrayLike | None" = None,
    within: float = PROVEN_WITHIN,
    boxes: int = BOXES,
    continuous: bool = False,
) -> Maximum:
    """Whether the fit ``at`` is the maximum, over every parameter value.

    Parameters
    ----------
    terms : callable
        The log-likelihood (:data:`Terms`), in coordinates of the model's
        choice.
    at : array like
        The fit, in them.
    lo, hi : array like
        The region that is searched.
    outside : float
        What the log-likelihood is at most outside the region, by the
        model's own argument: for the same ``terms``, for every value
        there, limits included, and rounded up. ``-inf`` only where the
        region is the whole parameter space. (The list in the module's
        docstring is what the argument has to answer for.)
    lower, upper : array like, optional
        The ends of the parameter space, where they are part of it (a
        variance of 0). The region has to be between them.
    within : float, optional
        How far above the fit is let pass.
    boxes : int, optional
        The budget.
    continuous : bool, optional
        The author's word that the log-likelihood is continuous in the
        region (5. of the module's list). Without it ``exists`` is only said
        where everything outside the peak's box is lower than the fit.

    Returns
    -------
    Maximum

    Examples
    --------
    The Exponential of :func:`~surpyval.utils.maximum_proof.prove`. For the
    rates outside [0.01, 10]: the log-likelihood is ``3 log r - 9 r``, at
    most ``3 log 0.01`` below, and it falls from 1/3 on.

    >>> import numpy as np
    >>> from surpyval.utils.box_proof import prove_maximum
    >>> from surpyval.utils.enclosures import log
    >>> x = np.array([1.0, 2.0, 6.0])
    >>> found = prove_maximum(
    ...     lambda p: log(p[0]) - p[0] * x, [1 / 3], [0.01], [10.0], -13.8
    ... )
    >>> found.status, found.gap < 1e-6, found.exists, found.only_one
    ('proven', True, True, True)
    """
    at, least, most = _bounded(at, lower, upper)
    lo = np.atleast_1d(np.asarray(lo, dtype=float))
    hi = np.atleast_1d(np.asarray(hi, dtype=float))
    if not np.all((least <= lo) & (hi <= most)):
        raise ValueError(
            "the region has to be in the parameter space, between `lower` "
            "and `upper`"
        )
    if not np.all((lo <= at) & (at <= hi)):
        raise ValueError("the fit has to be in the region")
    if np.isnan(outside):
        raise ValueError("`outside` is not a number")
    here = evaluate(terms, at[None], at[None]).value
    low = float(here.lo[0])
    if not (np.isfinite(low) and np.isfinite(here.hi[0])):
        return Maximum("unfinished", None, False, False, None, None, None)
    level = float(np.nextafter(low + within, -np.inf))
    top = peak(terms, at, lower, upper, wide=True, within=within)
    # With no peak proven the search covers the fit as well, and can settle
    # it only where the likelihood is flatter than ``within``
    found = nowhere_above(
        terms,
        lo,
        hi,
        level,
        top,
        boxes,
        higher=float(here.hi[0]) + within,
        aim=float(np.nextafter(low, -np.inf)) if top is not None else None,
    )
    # (with a peak whose own top is above the level by rounding, the slopes
    # were not used, and what the search says holds all the same)
    if found.status != "proven" or not outside <= level:
        status = found.status if found.status != "proven" else "unfinished"
        return Maximum(status, None, False, False, top, found, found.point)
    ceiling = max(found.ceiling, float(outside))
    gap = max(ceiling - low, 0.0) * (1.0 + 4.0 * _EPS)
    if top is not None:
        gap = max(gap, top.gap)
    if not gap <= within:
        return Maximum("unfinished", None, False, False, top, found, None)
    alone = top is not None and ceiling < low
    exists = float(outside) <= low and (alone or continuous)
    only_one = alone and top is not None and top.within is not None
    return Maximum("proven", gap, exists, only_one, top, found, None)


def local_maximum(
    terms: Terms,
    at: npt.ArrayLike,
    lower: "npt.ArrayLike | None" = None,
    upper: "npt.ArrayLike | None" = None,
) -> "Peak | None":
    """The proof that there is a local maximum close to ``at``, whatever the
    log-likelihood is elsewhere: a :class:`Peak` whose ``within`` says how
    close, or ``None``.

    Examples
    --------
    >>> from surpyval.utils.box_proof import climb, local_maximum
    >>> def terms(p):
    ...     return 0.1 * p[0] - (p[0].square() - 1.0).square()
    >>> lower_peak = local_maximum(terms, climb(terms, [-0.9]))
    >>> bool(lower_peak.within[0] < 1e-6)
    True
    >>> print(local_maximum(terms, [0.0]))
    None
    """
    found = peak(terms, at, lower, upper)
    return found if found is not None and found.within is not None else None
