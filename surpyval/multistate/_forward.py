r"""The Kolmogorov forward equations of a Markov multi-state model with
smooth transition hazards, solved by product integration.

With :math:`Q(t)` the matrix of the transition hazards (off the diagonal,
the hazard of each transition; on it, minus the sum of its row), the
transition probabilities solve

.. math::
    \frac{\partial P(s, t)}{\partial t} = P(s, t)\, Q(t), \qquad
    P(s, s) = I.

The solution is the product integral of :math:`Q` over :math:`(s, t]`.
Over a short interval :math:`(a, b]` of length :math:`\delta` it is
approximated by the matrix exponential of the fourth-order Magnus
expansion,

.. math::
    \exp\left\{A(b) - A(a) + \frac{\sqrt{3}}{12} \delta^2
    \left[Q(c_1), Q(c_2)\right]\right\},

:math:`A(b) - A(a)` the matrix of the transitions' cumulative hazard
increments (the integral of :math:`Q`, exactly), :math:`c_1, c_2` the
two Gauss-Legendre points of the interval and :math:`[X, Y] = XY - YX`.
Where a transition has masses of its own (the counts of a distribution
on counts, a mass at 0, an exact time) the solution steps over each
such instant with :math:`I + dA` (:mod:`surpyval.multistate._jumps`), and
:math:`A` here is what is left between them.

It is exact where the hazards are constant (or proportional to each
other) on the interval, and otherwise in error by
:math:`O(\delta^5)`. Working with cumulative hazards keeps every step
finite where a hazard is not (a Weibull with a shape below 1, at 0),
and the Gauss points are inside the interval.

The grid is adaptive. Each interval is compared with its two halves; an
interval where they differ by more than its share of the tolerance,
``tol * length / scale`` (in the maximum absolute row sum; ``scale`` the
span of the data), is halved, until every interval passes.
The halves' product is the one used, whose error is about a fifteenth
of that difference (the local error falls 32-fold as the interval
halves). As the matrices are (to that accuracy) stochastic, errors do
not grow as they are carried forward, so the error of each row of
:math:`P(s, t)` is below the tolerance per ``scale`` of time (see
:func:`plan`).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.linalg import expm
from scipy.special import gamma, gammainc

from surpyval.multistate._core import with_diagonal
from surpyval.multistate._hazards import is_signed, refuse_undefined

#: The default accuracy of :math:`P(s, t)`: the largest absolute error of
#: a row (the sum of the absolute errors of its elements).
DEFAULT_TOL = 1e-8
#: The most grid nodes the refinement adds before it stops (with a
#: warning).
MAX_NODES = 2**16
# The largest cumulative hazard increment a step's generator takes (a
# larger one, an infinite one included, is held at it). It only keeps
# the increments' part of the matrix exponential's argument finite (the
# Magnus term is not capped). A cap must not be small: holding
# a rate's increment at it changes the chances of the paths through its
# state (about rate / increment), not only of staying, and the old cap
# of 700 gave a wrong likelihood wherever a step's increment passed it
# (#1741). ``test_forward_cap`` checks the exponential at the cap.
_CERTAIN = 1e30
#: The same for the closed form of two states (:func:`_of_two_states`), of
#: whose rates it adds up four.
_LARGEST = 1e300


def _generators(
    dH: npt.NDArray,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    cap: float = _CERTAIN,
    signed: bool = False,
) -> npt.NDArray:
    """``(m, K, K)``: the increments ``dH`` (``(m, n_transitions)``) as
    the matrices of the transitions, minus their row sums on the
    diagonal; one below 0 is rounding, but for ``signed`` ones."""
    A = np.zeros((dH.shape[0], k, k))
    A[:, frm, to] = np.clip(dH, -cap if signed else 0.0, cap)
    return with_diagonal(A)


#: Below this (the maximum absolute row sum) a matrix is exponentiated by
#: its series to the 8th power, whose remainder is under 0.05^9 / 9! = 6e-18
_SERIES = 0.05


def _exponentials(A: npt.NDArray) -> npt.NDArray:
    """``expm`` of each of a stack of matrices: by the series, in stacked
    multiplications, where a matrix is small (the steps of a fine grid are),
    and by ``scipy`` elsewhere."""
    if A.ndim != 3 or A.shape[0] == 0:
        return expm(A)
    with np.errstate(invalid="ignore"):
        small = np.abs(A).sum(axis=2).max(axis=1) <= _SERIES
    if not small.any():
        return expm(A)
    out = np.empty_like(A)
    B = A[small]
    identity = np.eye(A.shape[1])
    # (in four multiplications, as Paterson and Stockmeyer group them)
    B2 = B @ B
    B4 = B2 @ B2
    low = identity + B + B2 @ (identity / 2.0 + B / 6.0)
    high = identity / 24.0 + B / 120.0 + B2 / 720.0 + B2 @ (B / 5040.0)
    high = high + B4 / 40320.0
    out[small] = low + B4 @ high
    if not small.all():
        out[~small] = expm(A[~small])
    return out


#: The largest norm of a step's generator that scipy's ``expm`` takes. Its
#: error is about the rounding times the norm wherever units go back and
#: forth between states (1e-9 at 1e7, 1e-5 at 1e11): past the accuracy of a
#: step, which no halving of the step then cures, as the halves have the
#: error between them.
_EXPM_MAX_NORM = 1e3


def exponential(omega: npt.NDArray) -> npt.NDArray:
    """``(m, K, K)``: the exponentials of the matrices ``omega``, whose rows
    sum to 0, right at any norm.

    A large one is scaled down by a power of 2 and squared back, each row
    divided by its sum, which is 1, at every squaring: that takes off the
    rounding, which would otherwise double each time (as
    :func:`~surpyval.multistate._generator.transition_matrix` does for
    constant rates; a step's generator can also have elements below 0, of
    the commutator, off the diagonal)."""
    with np.errstate(invalid="ignore", over="ignore"):
        norm = np.abs(omega).sum(axis=-1).max(axis=-1, initial=0.0)
        far = np.flatnonzero((norm > _EXPM_MAX_NORM) & (norm < np.inf))
    if far.size == 0:
        return _exponentials(omega)
    out = np.empty(omega.shape)
    near = np.setdiff1d(np.arange(norm.size), far)
    if near.size:
        out[near] = _exponentials(omega[near])
    squarings = np.frexp(norm[far])[1]
    # (the most squarings first, so that those still to do are a slice)
    order = np.argsort(-squarings, kind="stable")
    far, squarings = far[order], squarings[order]
    P = _exponentials(np.ldexp(omega[far], -squarings[:, None, None]))
    for j in range(int(squarings[0])):
        p = P[: int(np.count_nonzero(squarings > j))]
        p[:] = p @ p
        total = p.sum(axis=-1, keepdims=True)
        # (a sum far from 1 is no rounding: elements below 0 that grow)
        p /= np.where(np.abs(total - 1.0) < 0.5, total, 1.0)
    out[far] = P
    return out


def _of_two_states(
    omega: npt.NDArray, frm: npt.NDArray, to: npt.NDArray
) -> npt.NDArray:
    r""":func:`exponential` of the matrices of a model of three states of which
    one is never left, in closed form.

    With the rates :math:`a` (``i`` to ``j``) and :math:`b` (back), and
    :math:`p` and :math:`q` (from ``i`` and ``j`` to the end), the block of the
    two states is

    .. math::

        B = \begin{pmatrix} -(a + p) & a \\ b & -(b + q) \end{pmatrix},
        \qquad x = \frac{(b + q) - (a + p)}{2}, \quad R = \sqrt{x^2 + ab}.

    Its eigenvalues are :math:`-m \pm R` with :math:`m` the mean of
    :math:`a + p` and :math:`b + q`: the slow and the fast rate of leaving,
    :math:`u = m - R` and :math:`v = m + R`, whose product is
    :math:`\det B = aq + p(b + q)`, so that :math:`u = \det B / v` without a
    difference. By Sylvester's formula, for any function :math:`f`,

    .. math::

        f(B) = \frac{1}{2R} \begin{pmatrix}
        (R + x) f(-u) + (R - x) f(-v) & a \, (f(-u) - f(-v)) \\
        b \, (f(-u) - f(-v)) & (R - x) f(-u) + (R + x) f(-v)
        \end{pmatrix}

    with :math:`(R + x)(R - x) = ab`, which gives the smaller of the two. The
    chances of the two states are this with :math:`f = \exp`, and those of the
    end are :math:`\varphi(B) (p, q)^T` with
    :math:`\varphi(z) = (e^z - 1) / z = \int_0^1 e^{zs} ds`. All terms are
    positive: each element is right to rounding at any size of the rates,
    without a scaling and its squarings (up to a hundred where a hazard runs
    off, most of the time of such a fit).

    The two divided differences are not taken as such: that of the exponential
    is :math:`e^{-u} (1 - e^{-2R}) / 2R` (``expm1``), and that of
    :math:`\varphi` is

    .. math::

        \frac{\varphi(-u) - \varphi(-v)}{2R} =
        \frac{1}{uv} \left(1 - e^{-u} - u \, \frac{e^{-u} - e^{-v}}{2R}\right)

    where :math:`u \ge 1`, whose bracket is above :math:`1 - 2 / e`, and for a
    slower rate, where the two are close, the series in :math:`R` of
    :math:`\int_0^1 s e^{-ms} \sinh(Rs) / (Rs) \, ds`.

    A matrix of another model, a small one, and one with an element below 0
    off its diagonal (of the commutator) are left to :func:`exponential`."""
    k = omega.shape[-1]
    ends = np.setdiff1d(np.arange(k), frm)
    if k != 3 or ends.size != 1:
        return exponential(omega)
    o = int(ends[0])
    i, j = (int(s) for s in np.delete(np.arange(k), o))
    a, b, p, q = omega[:, i, j], omega[:, j, i], omega[:, i, o], omega[:, j, o]
    with np.errstate(invalid="ignore", over="ignore"):
        x = 0.5 * ((b + q) - (a + p))
        both = np.sqrt(np.abs(a)) * np.sqrt(np.abs(b))
        R = np.hypot(x, both)
        m = 0.5 * ((a + p) + (b + q))
        here = (np.minimum(np.minimum(a, b), np.minimum(p, q)) >= 0.0) & (
            m > _SERIES
        )
        here &= np.isfinite(m + R)
    if not here.all():
        out = np.empty(omega.shape)
        out[~here] = exponential(omega[~here])
        if here.any():
            out[here] = _of_two_states(omega[here], frm, to)
        return out
    v = m + R
    # (the products over v by the larger rate first: where its quotient is
    # below the smallest number, so is the product)
    aq, bp, pq = (
        (np.maximum(c, d) / v) * np.minimum(c, d)
        for c, d in ((a, q), (b, p), (p, q))
    )
    u = aq + bp + pq
    # (R + x and R - x over 2 R, of which one is a difference; halves where
    # both are 0, and the two rates one)
    apart = np.where(R > 0, 2.0 * R, 1.0)
    large = np.where(R > 0, (R + np.abs(x)) / apart, 0.5)
    small = np.where(
        R > 0,
        (both / np.where(R > 0, R + np.abs(x), 1.0)) * (both / apart),
        0.5,
    )
    up, down = np.where(x >= 0, large, small), np.where(x >= 0, small, large)
    e1, e2 = np.exp(-u), np.exp(-v)
    f1 = np.where(u > 0, -np.expm1(-u) / np.where(u > 0, u, 1.0), 1.0)
    f2 = -np.expm1(-v) / v
    exp_apart = np.where(R > 0, -e1 * np.expm1(-2.0 * R) / apart, e1)
    # (by v: at the largest rates it is itself below the smallest number. And
    # where the slow rate is not small, from that of the exponential: two
    # rates of 1e14 can differ in their last digits alone)
    far = u >= 1.0
    phi_apart = np.where(
        far,
        (1.0 - e1 - u * exp_apart) / np.where(far, u, 1.0),
        np.where(R > 0, (v * f1 - v * f2) / apart, 0.0),
    )
    near = (R < _NEAR) & ~far
    if near.any():
        phi_apart[near] = v[near] * (
            _moment(1, m[near]) + _moment(3, m[near]) * (R[near] ** 2 / 6.0)
        )
    P = np.zeros(omega.shape)
    P[:, o, o] = 1.0
    P[:, i, i] = e1 * up + e2 * down
    P[:, j, j] = e1 * down + e2 * up
    P[:, i, j], P[:, j, i] = a * exp_apart, b * exp_apart
    P[:, i, o] = (f1 * up + f2 * down) * p + aq * phi_apart
    P[:, j, o] = (f1 * down + f2 * up) * q + bp * phi_apart
    return P


#: Half the difference of two rates below which their divided difference is
#: taken by its series: two terms, the next of which is under R^4 / 120.
_NEAR = 1e-3


def _moment(k: int, m: npt.NDArray) -> npt.NDArray:
    r""":math:`\int_0^1 s^k e^{-ms} ds`, by the incomplete gamma function."""
    with np.errstate(over="ignore"):
        return gamma(k + 1) * gammainc(k + 1, m) / m ** (k + 1)


Hazards = Callable[[npt.NDArray, bool], npt.NDArray]
#: The most that the commutator of a step may take from the rates out of a
#: state: what its "probabilities" can be above 1, relative. On a grid
#: refined to an accuracy it is far below (under 1e-5 at 1e-9); on one
#: planned for other hazards the step is of the second order in place of the
#: fourth where this holds it.
_MOST_BELOW = 0.05
#: What the rows of a step's commutator may sum to by rounding.
_LOST = 1e-6
_GAUSS = np.sqrt(3.0) / 6.0
_MAGNUS = np.sqrt(3.0) / 12.0


def _checked(
    cumhaz: Hazards, t: npt.NDArray, rate: bool = False
) -> npt.NDArray:
    H = np.asarray(cumhaz(t, rate), dtype=float)
    refuse_undefined(H, cumhaz, t)
    return H


def _step(
    cumhaz: Hazards,
    a: npt.NDArray,
    b: npt.NDArray,
    Ha: npt.NDArray,
    Hb: npt.NDArray,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
) -> npt.NDArray:
    """``(m, K, K)``: the fourth-order Magnus step over each ``(a, b]``."""
    d = b - a
    c = 0.5 * (a + b)
    r1 = _checked(cumhaz, c - _GAUSS * d, True)
    r2 = _checked(cumhaz, c + _GAUSS * d, True)
    signed = is_signed(cumhaz)
    fitting = getattr(cumhaz, "fitting", False)
    return _step_values(d, r1, r2, Ha, Hb, frm, to, k, signed, fitting)


def gauss_points(
    a: npt.NDArray, b: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The two points of each ``(a, b]`` where :func:`_step` takes the
    hazards."""
    d = b - a
    c = 0.5 * (a + b)
    return c - _GAUSS * d, c + _GAUSS * d


def _step_values(
    d: npt.NDArray,
    r1: npt.NDArray,
    r2: npt.NDArray,
    Ha: npt.NDArray,
    Hb: npt.NDArray,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    signed: bool = False,
    fitting: bool = False,
) -> npt.NDArray:
    """:func:`_step` from the hazards ``r1``, ``r2`` at the
    :func:`gauss_points` of intervals of lengths ``d``.

    Where a cumulative hazard is past the largest number at both ends its
    increment is not a number: a prediction is ``nan`` there, and says so. In
    a likelihood (``fitting``) it is taken from the hazards: the units have
    left long before, and what is seen of the others has a chance."""
    q1 = _generators(r1, frm, to, k, np.inf, signed)
    q2 = _generators(r2, frm, to, k, np.inf, signed)
    # (P' = P Q multiplies on the right, so the commutator is [Q(c1),
    # Q(c2)], the transpose of the usual Y' = A Y's [A(c2), A(c1)])
    with np.errstate(over="ignore", invalid="ignore"):
        dH = Hb - Ha
        if fitting:
            past = np.isposinf(Ha) & np.isposinf(Hb)
            dH = np.where(past, 0.5 * d[:, None] * (r1 + r2), dH)
        # (two rates past the cap would be the same, and the chances of the two
        # states 1/2 each: the closed form takes them as they are)
        two = fitting and k == 3 and np.unique(frm).size == 2
        cap = _LARGEST if two else _CERTAIN
        omega = _generators(dH, frm, to, k, cap, signed)
        comm = (_MAGNUS * d**2)[:, None, None] * (q1 @ q2 - q2 @ q1)
        # (its rows sum to 0, but for rounding: where the hazards are so large
        # that this is all there is of it, or past the largest number, it is
        # left out)
        off = np.abs(comm.sum(axis=-1)).max(axis=-1, initial=0.0)
        # (a generator with elements below 0 off its diagonal has
        # "probabilities" that grow: over a step far too long for its
        # hazards, a likelihood without a limit)
        below = np.minimum(comm, 0.0)
        below[:, np.arange(k), np.arange(k)] = 0.0
        most = -below.sum(axis=-1).min(axis=-1, initial=0.0)
        held = np.flatnonzero(~(most <= _MOST_BELOW))
        comm[held] *= (_MOST_BELOW / most[held])[:, None, None]
    comm[~(off <= _LOST)] = 0.0
    if fitting:
        return _of_two_states(omega + comm, frm, to)
    return exponential(omega + comm)


def _compared(
    cumhaz: Hazards,
    a: npt.NDArray,
    b: npt.NDArray,
    Ha: npt.NDArray,
    Hb: npt.NDArray,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
) -> tuple[npt.NDArray, npt.NDArray]:
    """For each interval ``(a, b]``, with the cumulative hazards ``Ha`` and
    ``Hb`` at its ends: its step over its two halves, and that step's
    difference from the one-step value (the maximum absolute row sum)."""
    mid = 0.5 * (a + b)
    Hm = _checked(cumhaz, mid)
    one = _step(cumhaz, a, b, Ha, Hb, frm, to, k)
    two = _step(cumhaz, a, mid, Ha, Hm, frm, to, k) @ _step(
        cumhaz, mid, b, Hm, Hb, frm, to, k
    )
    diff = np.abs(one - two).sum(axis=2).max(axis=1)
    return two, diff


def _halves(
    cumhaz: Hazards,
    nodes: npt.NDArray,
    H: npt.NDArray,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`_compared` of the intervals between ``nodes``."""
    return _compared(cumhaz, nodes[:-1], nodes[1:], H[:-1], H[1:], frm, to, k)


def _product(
    steps: npt.NDArray, k: int, first: npt.NDArray | None = None
) -> npt.NDArray:
    """``(m, K, K)``: the running products of ``steps`` (``(m - 1, K,
    K)``), starting from ``first`` (the identity)."""
    P = np.eye(k) if first is None else first
    out = np.empty((steps.shape[0] + 1, k, k))
    out[0] = P
    out[1:] = P @ _prefixes(steps)
    return out


def _prefixes(steps: npt.NDArray) -> npt.NDArray:
    """``steps[0] @ ... @ steps[j]`` for each ``j``, by pairs: the prefixes
    of the products of each pair give every other one, and one more stacked
    multiplication the rest, so that a grid of thousands of steps is a few
    dozen calls of ``matmul``, not one each."""
    m = steps.shape[0]
    if m < 2:
        return steps.copy()
    pairs = _prefixes(steps[0 : m - 1 : 2] @ steps[1::2])
    out = np.empty_like(steps)
    out[0] = steps[0]
    out[1::2] = pairs
    out[2::2] = pairs[: (m - 1) // 2] @ steps[2::2]
    return out


def _refine(
    cumhaz: Hazards,
    nodes: npt.NDArray,
    scale: float,
    tol: float,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    floor: float = 0.0,
    limit: int = MAX_NODES,
) -> npt.NDArray:
    """``nodes`` with every interval halved until its two halves agree
    with its one step to ``tol * length / scale`` (or to ``floor``, where
    given: next to a hazard infinite at an end of an interval, a Weibull
    shape below 1 at 0, the difference falls little faster than the
    length, and the relative rule alone would halve it to the limit of
    the grid). Each interval's fate depends only on itself, so a node set
    holds the same points however far it reaches, short of
    :data:`MAX_NODES`: a warning says where they do not reach the
    accuracy."""
    nodes, left, worst = refine(
        cumhaz, nodes, scale, tol, frm, to, k, floor, limit
    )
    if left > 0:
        from surpyval.utils.warnings import caller_stacklevel

        warnings.warn(
            "The transition probabilities did not reach their accuracy "
            f"({tol:g} per row) within {MAX_NODES} grid points: the "
            f"largest step error is {left:.3g}, between "
            f"t = {nodes[worst]:g} and {nodes[worst + 1]:g}. A hazard "
            "changes very fast there (a fitted shape far from 1, say); "
            "the probabilities nearby are less accurate.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return nodes


#: The errors that are halved together where the nodes do not suffice: those
#: of this much of the largest, or more.
_FIRST = 0.01


def refine(
    cumhaz: Hazards,
    nodes: npt.NDArray,
    scale: float,
    tol: float,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    floor: float,
    most: int,
) -> tuple[npt.NDArray, float, int]:
    """``(nodes, left, worst)``: :func:`_refine` within ``most`` nodes, the
    largest error of a step it leaves above its tolerance (0 where it
    leaves none) and that step's interval. Where the nodes do not suffice
    they are given again, to the largest errors first: else a leap can take
    them all, for errors that are next to nothing."""
    H = _checked(cumhaz, nodes)
    _, diff = _halves(cumhaz, nodes, H, frm, to, k)
    first, by_size = (nodes, H, diff), False
    while True:
        bad = (diff > tol * np.diff(nodes) / scale) & (diff > floor)
        if not np.any(bad):
            return nodes, 0.0, 0
        mid = 0.5 * (nodes[:-1] + nodes[1:])
        # (an interval can halve only so far in floating point)
        split = bad & (mid > nodes[:-1]) & (mid < nodes[1:])
        if by_size:
            split &= diff >= _FIRST * np.max(diff[split], initial=0.0)
        room = most - nodes.size
        if not by_size and int(split.sum()) > room:
            (nodes, H, diff), by_size = first, True
            continue
        if not np.any(split) or room <= 0:
            worst = int(np.argmax(np.where(bad, diff, 0.0)))
            return nodes, float(diff[worst]), worst
        at = np.flatnonzero(split)
        if at.size > room:
            # (the worst of them first)
            at = np.sort(at[np.argsort(-diff[at], kind="stable")[:room]])
        # (the halves alone are new: what an interval is off by stays)
        a, m, b = nodes[at], mid[at], nodes[at + 1]
        Hm = _checked(cumhaz, m)
        _, new = _compared(
            cumhaz,
            np.concatenate([a, m]),
            np.concatenate([m, b]),
            np.concatenate([H[at], Hm]),
            np.concatenate([Hm, H[at + 1]]),
            frm,
            to,
            k,
        )
        diff = np.insert(diff, at + 1, new[at.size :])
        diff[at + np.arange(at.size)] = new[: at.size]
        nodes = np.insert(nodes, at + 1, m)
        H = np.insert(H, at + 1, Hm, axis=0)


@dataclass
class Plan:
    """Where the product integral is taken for :math:`P(s, t)` at some
    times: a grid from ``s`` (``nodes``), and for each time its last
    node at or before it and the nodes of the partial step from there
    (``tails``, ``None`` where the time is a node). ``atoms`` are the
    nodes with a mass, stepped over with the hazards' ``jumps``."""

    nodes: npt.NDArray
    times: npt.NDArray
    last: npt.NDArray
    tails: list
    atoms: npt.NDArray

    def size(self) -> int:
        """The number of its nodes, those of the partial steps too."""
        tails = sum(t.size for t in self.tails if t is not None)
        return int(self.nodes.size + tails)


def plan(
    cumhaz: Hazards,
    s: float,
    times: npt.NDArray,
    scale: float,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    tol: float = DEFAULT_TOL,
    breaks: npt.ArrayLike = (),
    floor: float = 0.0,
) -> Plan:
    """
    The grid of :math:`P(s, t)` at ``times`` (unique, all at or after
    ``s``).

    ``cumhaz(t, False)`` gives the ``(len(t), n_transitions)`` cumulative
    hazards of the transitions (``frm[h]`` to ``to[h]``) at the times
    ``t``, and ``cumhaz(t, True)`` their hazards.

    The grid does not depend on the other times asked for, so neither
    does a probability: its first segment is ``(s, s + scale]`` and each
    later one doubles the reach (``(s + scale 2^{j-1}, s + scale
    2^j]``), each cut into 32 to start and refined interval by interval
    to ``tol * length / scale``; a time inside an interval is reached by
    a partial step from the node before it, refined the same way. So the
    error of a row of :math:`P(s, t)` is about ``tol`` per ``scale`` of
    time. ``breaks`` are times where a hazard may jump or be infinite
    (the start of a distribution's support), made nodes: the error
    estimate holds only where the hazards are smooth in an interval.
    ``floor`` is a step's error that is always small enough (see
    :func:`_refine`).
    """
    times = np.asarray(times, dtype=float)
    end = float(times.max()) if times.size else s
    reach = [0.0, 1.0]
    while s + scale * reach[-1] < end:
        reach.append(2.0 * reach[-1])
    start = np.concatenate(
        [
            s + scale * np.linspace(lo, hi, 33)
            for lo, hi in zip(reach[:-1], reach[1:])
        ]
    )
    jumps = getattr(cumhaz, "jumps", None)
    atoms = np.empty(0) if jumps is None else jumps.times(s, end)
    breaks = np.concatenate([np.asarray(breaks, dtype=float).ravel(), atoms])
    breaks = breaks[(breaks > s) & (breaks < start[-1])]
    nodes = _refine(
        cumhaz,
        np.unique(np.concatenate([start, breaks])),
        scale,
        tol,
        frm,
        to,
        k,
        floor,
        MAX_NODES + atoms.size,
    )
    last = np.searchsorted(nodes, times, side="right") - 1
    tails: list = []
    for t, j in zip(times, last):
        if nodes[j] == t:
            tails.append(None)
        else:
            tails.append(
                _refine(
                    cumhaz,
                    np.array([nodes[j], t]),
                    scale,
                    tol,
                    frm,
                    to,
                    k,
                    floor,
                )
            )
    return Plan(nodes=nodes, times=times, last=last, tails=tails, atoms=atoms)


def _masses(
    cumhaz: Hazards, grid: Plan, nodes: npt.NDArray, k: int
) -> tuple[npt.NDArray, dict]:
    """The matrix of the mass at the first of ``nodes`` (the identity
    without one), and those of the later ones by the position of the node
    in ``nodes``."""
    jumps = getattr(cumhaz, "jumps", None)
    atoms = grid.atoms[grid.atoms <= nodes[-1]]
    if jumps is None or atoms.size == 0:
        return np.eye(k), {}
    at = np.searchsorted(nodes, atoms)
    found = dict(zip(at.tolist(), jumps.matrices(atoms)))
    return found.pop(0, np.eye(k)), found


def evaluate(
    cumhaz: Hazards,
    grid: Plan,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
) -> npt.NDArray:
    """``(len(times), K, K)``: :math:`P(s, t)` at the plan's times, by
    the product integral on its fixed grid. On a fixed grid the result is
    a smooth function of the hazards, so it can be differentiated
    numerically in their parameters."""
    out = np.empty((grid.times.size, k, k))
    if grid.times.size == 0:
        return out
    top = int(grid.last.max()) + 1
    # (the grid's intervals and every partial step's in one evaluation of
    # the hazards)
    pieces = [grid.nodes[:top]] + [t for t in grid.tails if t is not None]
    steps = _pieces_steps(cumhaz, pieces, frm, to, k)
    first, masses = _masses(cumhaz, grid, grid.nodes[:top], k)
    for j, M in masses.items():
        steps[0][j - 1] = steps[0][j - 1] @ M
    P = _product(steps[0], k, first)
    tails = iter(steps[1:])
    for n, (j, tail) in enumerate(zip(grid.last, grid.tails)):
        out[n] = P[j] if tail is None else P[j] @ _chain(next(tails))
    return out


def _pieces_steps(
    cumhaz: Hazards,
    pieces: list,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
) -> list:
    """The step over its two halves of each interval of each of the ``pieces``
    (sets of nodes), the hazards of all of them evaluated together: a model's
    functions cost much the same for one time as for hundreds."""
    a = np.concatenate([t[:-1] for t in pieces])
    b = np.concatenate([t[1:] for t in pieces])
    if a.size == 0:
        return [np.empty((0, k, k)) for _ in pieces]
    mid = 0.5 * (a + b)
    m = a.size
    H = _checked(cumhaz, np.concatenate([a, mid, b]))
    Ha, Hm, Hb = H[:m], H[m : 2 * m], H[2 * m :]
    lo, hi = np.concatenate([a, mid]), np.concatenate([mid, b])
    c1, c2 = gauss_points(lo, hi)
    r = _checked(cumhaz, np.concatenate([c1, c2]), True)
    half = _step_values(
        hi - lo,
        r[: 2 * m],
        r[2 * m :],
        np.concatenate([Ha, Hm]),
        np.concatenate([Hm, Hb]),
        frm,
        to,
        k,
        is_signed(cumhaz),
    )
    both = half[:m] @ half[m:]
    return np.split(both, np.cumsum([t.size - 1 for t in pieces])[:-1])


def _chain(steps: npt.NDArray) -> npt.NDArray:
    out = steps[0]
    for step in steps[1:]:
        out = out @ step
    return out


def _simpson(
    cumhaz: Hazards,
    nodes: npt.NDArray,
    P0: npt.NDArray,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    masses: dict | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`_accumulated` over the intervals of ``nodes``, from the
    hazards."""
    a, b = nodes[:-1], nodes[1:]
    mid = 0.5 * (a + b)
    H = _checked(cumhaz, nodes)
    Hm = _checked(cumhaz, mid)
    first = _step(cumhaz, a, mid, H[:-1], Hm, frm, to, k)
    second = _step(cumhaz, mid, b, Hm, H[1:], frm, to, k)
    return _accumulated(nodes, P0, first, second, masses)


def _accumulated(
    nodes: npt.NDArray,
    P0: npt.NDArray,
    first: npt.NDArray,
    second: npt.NDArray,
    masses: dict | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """From :math:`P` at ``nodes[0]`` (``P0``) and the steps over the halves
    of each interval: :math:`P` at every node and the integral of :math:`P`
    from ``nodes[0]`` to each, by Simpson's rule on each interval (its middle
    reached by the first half of its step). ``masses`` are the matrices of
    the masses at the nodes, taken after the interval ending there is
    integrated. (Each matrix can be a stack of them.)"""
    a, b = nodes[:-1], nodes[1:]
    P = np.empty((nodes.size,) + P0.shape)
    area = np.zeros((nodes.size,) + P0.shape)
    P[0] = P0
    for j in range(a.size):
        Pm = P[j] @ first[j]
        P[j + 1] = Pm @ second[j]
        area[j + 1] = area[j] + (b[j] - a[j]) / 6.0 * (
            P[j] + 4.0 * Pm + P[j + 1]
        )
        if masses and j + 1 in masses:
            P[j + 1] = P[j + 1] @ masses[j + 1]
    return P, area


def integrate(
    cumhaz: Hazards,
    grid: Plan,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
) -> npt.NDArray:
    r"""``(len(times), K, K)``: :math:`\int_s^t P(s, u)\, du` at the
    plan's times (element ``[a, b]`` the expected time spent in ``b``
    by then from ``a`` at ``s``), by Simpson's rule on each interval of
    the plan's grid, with the probabilities at the middle of each
    interval from the first half of its step."""
    out = np.empty((grid.times.size, k, k))
    if grid.times.size == 0:
        return out
    top = int(grid.last.max()) + 1
    nodes = grid.nodes[:top]
    first, masses = _masses(cumhaz, grid, nodes, k)
    if nodes.size > 1:
        P, area = _simpson(cumhaz, nodes, first, frm, to, k, masses)
    else:
        P, area = first[None], np.zeros((1, k, k))
    for n, (j, tail) in enumerate(zip(grid.last, grid.tails)):
        if tail is None:
            out[n] = area[j]
            continue
        _, extra = _simpson(cumhaz, tail, P[j], frm, to, k)
        out[n] = area[j] + extra[-1]
    return out


def of_many(
    together: Callable[[npt.NDArray, bool], npt.NDArray],
    cumhazs: list,
    grid: Plan,
    frm: npt.NDArray,
    to: npt.NDArray,
    k: int,
    integrals: bool = False,
) -> npt.NDArray:
    """``(len(cumhazs), len(times), K, K)``: :func:`evaluate` (or, for the
    ``integrals``, :func:`integrate`) for each of the ``cumhazs``, smooth
    hazards without a mass and none below 0, on one grid: their steps and
    products taken together, from ``together(t, rate)``, the values that each
    of them gives (``(len(cumhazs), len(t), n_transitions)``)."""
    n = len(cumhazs)
    out = np.empty((n, grid.times.size, k, k))
    if grid.times.size == 0 or n == 0:
        return out
    top = int(grid.last.max()) + 1
    pieces = [grid.nodes[:top]] + [t for t in grid.tails if t is not None]
    a = np.concatenate([t[:-1] for t in pieces])
    b = np.concatenate([t[1:] for t in pieces])
    m = a.size
    halves = np.empty((n, 2 * m, k, k))
    if m:
        mid = 0.5 * (a + b)
        lo, hi = np.concatenate([a, mid]), np.concatenate([mid, b])
        c1, c2 = gauss_points(lo, hi)
        ends, points = np.concatenate([a, mid, b]), np.concatenate([c1, c2])
        H, rate = together(ends, False), together(points, True)
        if np.isnan(H).any() or np.isnan(rate).any():
            # (refused as the first of them would be)
            for c, one, its_rate in zip(cumhazs, H, rate):
                refuse_undefined(one, c, ends)
                refuse_undefined(its_rate, c, points)
        h = H.shape[-1]
        halves = _step_values(
            np.tile(hi - lo, n),
            rate[:, : 2 * m].reshape(-1, h),
            rate[:, 2 * m :].reshape(-1, h),
            H[:, : 2 * m].reshape(-1, h),
            H[:, m:].reshape(-1, h),
            frm,
            to,
            k,
        ).reshape(n, 2 * m, k, k)
    # (the intervals first, then the draws)
    first = np.moveaxis(halves[:, :m], 1, 0)
    second = np.moveaxis(halves[:, m:], 1, 0)
    start = np.broadcast_to(np.eye(k), (n, k, k))
    at = np.cumsum([0] + [t.size - 1 for t in pieces])
    grid_steps = slice(at[0], at[1])
    if integrals:
        P, area = _accumulated(
            pieces[0], start, first[grid_steps], second[grid_steps]
        )
    else:
        both = first @ second
        P = np.concatenate([start[None], _prefixes(both[grid_steps])])
    tail = 0
    for q, (j, nodes) in enumerate(zip(grid.last, grid.tails)):
        if nodes is None:
            out[:, q] = area[j] if integrals else P[j]
            continue
        tail += 1
        own = slice(at[tail], at[tail + 1])
        if integrals:
            _, extra = _accumulated(nodes, P[j], first[own], second[own])
            out[:, q] = area[j] + extra[-1]
        else:
            out[:, q] = P[j] @ _chain(both[own])
    return out
