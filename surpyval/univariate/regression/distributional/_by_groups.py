"""The distributional regressions that are one regression, or one law, to each
of several groups of units with no parameter in common: whether there is a
best answer, and the coordinates in which the log-likelihood is concave.

Take a law with a parameter that sets the life (a location, or the log of a
scale) and one other (a spread, or a shape), each on a line in its own
covariates, ``eta = L b`` and ``W g`` (``L`` and ``W`` with a column of ones).

1. *The other parameter.* Let the rows of ``W`` name groups: as many distinct
   rows, ``G``, as columns, and independent. Then ``g`` gives every group any
   value of the parameter, one ``g`` to each choice of ``G`` values.
2. *The life.* Let ``L_s`` be the rows of ``L`` in the group ``s``. If the
   ranks of the ``L_s`` add to the number of columns of ``L``, which are
   independent, then ``L b`` is, over the ``b``, every choice of an ``L_s
   b_s`` for each group, one to a ``b``: the map from ``b`` to the ``L_s b`` is
   one to one, into a space of as many dimensions as it has itself.

So the log-likelihood is a sum over the groups of that of a law of the group's
own, its life on a line in the covariates (of the rank of ``L_s`` less one,
none where all its units are alike): an accelerated failure time regression, or
one of a location. That is so where both parameters have the same group
indicators, or the life has the groups and a slope to each of them.

Then there is a best answer exactly if every group has one, it is made of
theirs, and data in which some group has none are refused (:func:`refuse`):
the units of a group that all failed at one age, say. Each group's
log-likelihood is concave in its own coordinates (``fitters.concave``) and so
their sum is in all of them together (:func:`coordinates_of`).

Without 1 or 2 the groups share something, and the log-likelihood need not be
concave: one location and a spread to each of two groups of failures (the
Behrens-Fisher problem) can have two peaks.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt
from autograd import value_and_grad

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters.concave import (
    Coordinates,
    coordinates,
    family_of,
    in_the_set,
    regression_coordinates,
)
from surpyval.utils.aliases import canonical_name, is_own
from surpyval.utils.linalg import finite_svd
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    SIZES,
    Proof,
    ceiling,
    corners_of,
    not_below_rounding,
    root_of,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.no_maximum_proof import Model, one_age, prove

from .._no_maximum import (
    DISTRIBUTION,
    one_age_message,
    read_rows,
    run_off_message,
)
from ..kinds import DISTRIBUTIONAL
from . import _links
from ._concave import _LIFE, _LOCATION, Concave, _full_rank, groups_of

#: The laws read through one number, ``z = a + b y`` (:class:`Model`): the
#: link of its units looked at once, and whether ``y`` is the log age.
_ONE_NUMBER = {
    "Weibull": ("cloglog", True),
    "LogNormal": ("probit", True),
    "LogLogistic": ("logit", True),
    "Normal": ("probit", False),
    "Logistic": ("logit", False),
    "Gumbel": ("cloglog", False),
    "GumbelLEV": (None, False),
}


class _Group(NamedTuple):
    """The units of one group."""

    #: Which they are.
    rows: npt.NDArray
    #: The life's covariates ``Z`` are ``(Z - middle) @ into`` in as many
    #: columns as they span, with the coefficients ``of @ b``; and the group's
    #: row of ``W``.
    middle: npt.NDArray
    into: npt.NDArray
    of: npt.NDArray
    row: npt.NDArray


class Groups(NamedTuple):
    """A fit as one regression to a group (the module's words)."""

    each: "list[_Group]"
    #: The places of the life's parameter and of the other among the law's
    #: two, their signs, and the places of their coefficients.
    life: int
    other: int
    signs: "tuple[float, float]"
    places: "tuple[npt.NDArray, npt.NDArray]"
    #: The covariates that act on the life.
    Z: npt.NDArray


def groups(bound: Any, data: Any, held: dict) -> "Groups | None":
    """The fit of ``bound`` as one regression to a group, or ``None`` where it
    is not that, or has something ``held`` (a coefficient of 0 is a column
    left out)."""
    life = {**_LIFE, **_LOCATION}.get(family_of(bound.dist))
    names = list(bound.parameter_names)
    if (
        life is None
        or len(names) != 2
        or any(name in names or value != 0 for name, value in held.items())
        or any(
            name != _links.default_link(bounds)
            for name, bounds in zip(bound.links, bound.bounds)
        )
    ):
        return None
    other = 1 - life
    coefs = bound._coefficient_names(None)
    columns: list = [[], []]
    places: list = [[], []]
    at, place = 0, 2
    for i, cols in enumerate(bound._require_positions()):
        for col in cols:
            if coefs[at] not in held:
                columns[i].append(int(col))
                places[i].append(place)
                place += 1
            at += 1
    if not columns[other]:
        return None
    Z = onp.asarray(data.Z, dtype=float)
    counted = onp.asarray(data._likelihood_counts(), dtype=float) > 0
    ones = onp.ones(len(Z))
    W = onp.column_stack([ones, Z[:, columns[other]]])
    named = groups_of(W[counted])
    L = onp.column_stack([ones, Z[:, columns[life]]])
    if named is None or not _full_rank(L[counted]):
        return None
    index = onp.flatnonzero(counted)
    found, rank = [], 0
    for s, row in enumerate(named.rows):
        rows = index[named.of == s]
        part = L[rows, 1:]
        middle = part.mean(axis=0)
        into, of = _spanned(part - middle, onp.max(onp.abs(L[index]), axis=0))
        rank += 1 + len(of)
        found.append(_Group(rows, middle, into, of, row))
    if rank != L.shape[1]:
        return None
    return Groups(
        found,
        life,
        other,
        (bound.signs[life], bound.signs[other]),
        (onp.array(places[life], int), onp.array(places[other], int)),
        Z[:, columns[life]],
    )


def _spanned(
    away: npt.NDArray, size: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray]":
    """``into`` and ``of``: ``away @ into`` has as many columns as the rows
    ``away`` span, and ``away @ b`` is ``away @ into @ (of @ b)``. The
    covariates are of the sizes ``size`` (the first a one)."""
    unit = size[1:]
    if not away.size:
        return onp.zeros((away.shape[1], 0)), onp.zeros((0, away.shape[1]))
    _, parts, turned = finite_svd(away / unit, full_matrices=False)
    turned = turned[parts > 1e-9 * onp.sqrt(len(away))]
    return turned.T / unit[:, None], turned * unit


def _to_blocks(found: Groups) -> npt.NDArray:
    """The matrix from the fit's lines -- the life's (its link's) and the
    other parameter's log where the covariates are 0, then the coefficients in
    their places, each times its sign -- to the groups' own: the two and the
    coefficients of each, one group after another."""
    on_life, on_other = found.places
    size = 2 + on_life.size + on_other.size
    out = []
    for group in found.each:
        life, other = onp.zeros(size), onp.zeros(size)
        life[0], life[on_life] = 1.0, group.middle
        other[1], other[on_other] = group.row[0], group.row[1:]
        slopes = onp.zeros((len(group.of), size))
        slopes[:, on_life] = group.of
        out += [life[None, :], other[None, :], slopes]
    return onp.vstack(out)


class Blocks(NamedTuple):
    """Coordinates in which a log-likelihood is a sum of concave functions,
    each of a block of them alone."""

    #: Each block's place, its coordinates as a function of the group's own
    #: lines, and whether a point of it is inside the set they fill.
    places: "list[slice]"
    to: "list[Callable]"
    inside: "list[Callable]"
    #: The fit's lines from its parameters, their slopes in those, and the
    #: groups' lines from the fit's.
    lines: Callable
    slopes: Callable
    down: npt.NDArray


def coordinates_of(bound: Any, data: Any, held: dict) -> "Concave | None":
    """The coordinates of a fit that is one regression to a group, each
    group's own in turn; ``None`` where it is not, or some group's are not
    known."""
    found = groups(bound, data, held)
    if found is None:
        return None
    bases: list[Coordinates] = []
    for group in found.each:
        extra, units = len(group.of), data[group.rows]
        base = (
            regression_coordinates(
                DISTRIBUTIONAL, bound.dist, units, extra, {}
            )
            if extra
            else coordinates(bound.dist, units, {})
        )
        if base is None:
            return None
        bases.append(base)
    down = _to_blocks(found)
    # (each line in the size of what it moves)
    if not onp.linalg.cond(down / onp.max(onp.abs(down), axis=0)) < 1e8:
        return None
    up = onp.linalg.inv(down)
    life, link = found.life, bound.links[found.life]
    signs = onp.ones(len(down))
    signs[found.places[0]], signs[found.places[1]] = found.signs
    ends = onp.cumsum([2 + len(group.of) for group in found.each])
    places = [
        slice(int(end) - 2 - len(group.of), int(end))
        for end, group in zip(ends, found.each)
    ]
    sign = found.signs[0]

    def pair(first: Any, second: Any) -> Any:
        return np.array([first, second] if life == 0 else [second, first])

    def natural(q: Any, turn: Any) -> Any:
        """The parameters of lines, their coefficients times ``turn``."""
        head = pair(_links.inverse(link, q[0]), np.exp(q[1]))
        return np.concatenate([head, turn * q[2:]])

    def lines(p: Any, turn: Any = signs[2:]) -> Any:
        first = np.array([_links.link(link, p[life]), np.log(p[1 - life])])
        return np.concatenate([first, turn * p[2:]])

    def slopes(p: npt.NDArray) -> npt.NDArray:
        out = onp.diag(signs)
        out[:2, :2] = 0.0
        out[0, life] = 1.0 / p[life] if link == "log" else 1.0
        out[1, 1 - life] = 1.0 / p[1 - life]
        return out

    def own(base: Coordinates) -> Callable:
        return lambda q: base.to(natural(q, sign))

    def within(base: Coordinates) -> Callable:
        return functools.partial(in_the_set, base.positive)

    blocks = Blocks(
        places,
        [own(base) for base in bases],
        [within(base) for base in bases],
        lines,
        slopes,
        down,
    )

    def to(p: Any) -> Any:
        q = np.dot(down, lines(p))
        return np.concatenate([f(q[at]) for f, at in zip(blocks.to, places)])

    def back(t: Any) -> Any:
        q = [lines(base.back(t[at]), sign) for base, at in zip(bases, places)]
        return natural(np.dot(up, np.concatenate(q)), signs[2:])

    def inside(t: npt.NDArray) -> bool:
        return all(f(t[at]) for f, at in zip(blocks.inside, places))

    return Concave(to, back, inside, blocks)


def prove_blocks(
    neg_ll: Callable,
    where: Concave,
    params: npt.NDArray,
    covariance: "npt.NDArray | None",
) -> "Proof | None":
    """``maximum_proof.prove`` for a sum of functions of a block of the
    coordinates each: a ceiling to a block, whose sum is a ceiling. A point
    moved in every block at once gives the slopes of them all, so that a few
    are enough whatever the number of blocks. ``None`` where that is no proof
    (it is then tried on all of them together, which can take steps)."""
    blocks = where.blocks
    if blocks is None or covariance is None:
        return None
    at = onp.asarray(where.to(params), dtype=float)
    q = blocks.down @ onp.asarray(blocks.lines(params), dtype=float)
    move = blocks.down @ blocks.slopes(params)
    spread = move @ covariance @ move.T
    roots = []
    for f, place in zip(blocks.to, blocks.places):
        # (only to place the points: differences do)
        step = 1e-4 * onp.sqrt(onp.diag(spread)[place])
        J = onp.column_stack(
            [
                (
                    onp.asarray(f(q[place] + e), dtype=float)
                    - onp.asarray(f(q[place] - e), dtype=float)
                )
                / (2.0 * onp.max(e))
                for e in onp.diag(step)
            ]
        )
        root = root_of(J @ spread[place, place] @ J.T)
        if root is None:
            return None
        roots.append(root)
    both = value_and_grad(lambda t: neg_ll(where.back(t)))

    def slope(t: npt.NDArray) -> npt.NDArray:
        return -onp.asarray(both(t)[1], dtype=float)

    value, here = both(at)
    gap = _ceiling_over(
        slope, at, roots, blocks, -onp.asarray(here, dtype=float)
    )
    if gap is None or not gap <= PROVEN_WITHIN:
        return None
    return Proof(params, not_below_rounding(gap, float(value)), False)


def _ceiling_over(
    slope: Callable,
    at: npt.NDArray,
    roots: "list[npt.NDArray]",
    blocks: Blocks,
    here: npt.NDArray,
) -> "float | None":
    """The sum of ``maximum_proof.ceiling`` of each block, the points of the
    same number of each block taken together."""
    corners = [corners_of(len(root)) for root in roots]
    steps = [root.T @ here[at_] for root, at_ in zip(roots, blocks.places)]
    parts = list(zip(roots, blocks.places, steps, corners))
    kept: dict = {}

    def together(size: float, j: int) -> npt.NDArray:
        if (size, j) not in kept:
            t = at.copy()
            for root, place, step, each in parts:
                t[place] += root @ (step + size * each[j % len(each)])
            kept[size, j] = slope(t)
        return kept[size, j]

    total = 0.0
    for inside, (root, place, step, each) in zip(blocks.inside, parts):
        # The points that ``ceiling`` asks for, which it works out as here
        asked = {
            (at[place] + root @ (step + size * corner)).tobytes(): (size, j)
            for size in SIZES
            for j, corner in enumerate(each)
        }

        def of_block(
            t: npt.NDArray, asked: dict = asked, place: slice = place
        ) -> npt.NDArray:
            return together(*asked[t.tobytes()])[place]

        found = ceiling(of_block, at[place], root, inside, here[place])
        if found is None:
            return None
        total += found
    return total


class Existence(NamedTuple):
    """Whether there is a best answer."""

    #: ``None`` where it is not known.
    exists: "bool | None"
    #: Why there is none, in words.
    reason: str = ""


def existence(bound: Any, data: Any, held: dict) -> Existence:
    """Whether a fit that is one regression to a group has a best answer:
    whether each of the groups has (``no_maximum_proof``)."""
    found = groups(bound, data, held)
    name = canonical_name(bound.dist) or ""
    if found is None or not (name in _ONE_NUMBER or name == "Gamma"):
        return Existence(None)
    link, log = _ONE_NUMBER.get(name, (None, True))
    sure = True
    for group in found.each:
        units = data[group.rows]
        Z = (found.Z[group.rows] - group.middle) @ group.into
        rows = read_rows(units, Z, bound.dist.support)
        if one_age(rows):
            words = one_age_message(name, rows, DISTRIBUTION)
            return Existence(False, _of_group(words, bound, found, group))
        once = not onp.any(rows.has_low & rows.has_high)
        concave = name in _ONE_NUMBER and (link is not None or not once)
        # (a Gamma gathers where every unit's own age is the same)
        spread = name in _ONE_NUMBER or bool(rows.exact.any())
        proof = prove(rows, Model(True, spread, log, True, concave, link))
        if proof.why and proof.why != "level":
            words = run_off_message([], name, rows, proof.why, DISTRIBUTION)
            return Existence(False, _of_group(words, bound, found, group))
        sure = sure and proof.exists
    return Existence(True if sure else None)


def _of_group(words: str, bound: Any, found: Groups, group: _Group) -> str:
    """``words`` on why one group has no best answer, with which it is."""
    cols = bound._require_positions()[found.other]
    called = ", ".join(
        f"column {int(col)} = {value:.6g}"
        for col, value in zip(cols, group.row[1:])
    )
    return (
        f"{words} (This is so of the {len(group.rows)} rows of the group with "
        f"{called} in Z. The covariates give each group a "
        f"{bound.dist.name} law of its own, so each needs data that "
        "determine one.)"
    )


def refuse(bound: Any, data: Any, held: dict) -> None:
    """Refuse data in which some group is proven to have no best answer (by a
    likelihood of ours: a user's own class or law can have any)."""
    if not is_own(bound):
        return
    found = existence(bound, data, held)
    if found.exists is False:
        raise NoFiniteMaximumError(found.reason)
