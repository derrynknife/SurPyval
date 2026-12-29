"""The regressions with a share of units that never fail, or fail at 0, whose
log-likelihood is concave in the right coordinates: on which data, for which
covariates, and those coordinates. There a fit is proven to be the maximum
(:mod:`surpyval.utils.maximum_proof`).

Zero-inflated
    Where every row says whether its unit was dead on arrival, the
    log-likelihood is that of a binomial regression of the zeros plus that of
    the latency's accelerated failure time regression, with no parameter in
    common: concave where the second is. A row that does not say leaves it
    concave for an Exponential whose covariates name groups: ``1 - f0`` times
    the survival is ``exp(k - rate x)``, and a unit known only to have failed
    by ``x`` adds ``log(1 - exp(k - rate x))``.
The cure models, failures at known ages and units still running
    Write the share (or ``theta``) times the latency's density at the age
    ``u`` as ``exp(v(u))``. For an Exponential, a Gamma and a LogNormal ``v``
    is linear in the law's natural parameters and one more number ``k``,
    which takes in the share. A failure adds ``v`` at its age. A running unit
    takes off the integral ``I`` of ``exp(v)`` up to its age (promotion
    time), or adds ``log(1 - I)`` (mixture): ``I`` is convex, so both are
    concave. So is the condition that a share is below 1, the integral over
    every age.

The covariates have to leave the coordinates a flat, which each function
here checks.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt
from autograd.scipy.special import gammaln
from scipy import special

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters.concave import (
    Coordinates,
    coordinates,
    family_of,
    in_the_set,
    kinds_of_data,
    regression_coordinates,
)
from surpyval.univariate.parametric.fitters.gamma_proof import (
    AT_A_REGRESSION,
    Lives,
    regression_gap,
)
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    DISTRIBUTIONAL,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_proof import PROVEN_WITHIN, concave_state

from . import _links

_HALF_LOG_2PI = 0.5 * onp.log(2.0 * onp.pi)


class Concave(NamedTuple):
    """Coordinates in which a fit's log-likelihood is concave."""

    #: From the free parameters (natural scale) to the coordinates, and back.
    to: Callable
    back: Callable
    #: Whether a point is in the convex set they fill.
    inside: Callable[[npt.NDArray], bool]
    #: Where the log-likelihood is a sum of functions of a block of the
    #: coordinates each, those (``_by_groups.Blocks``).
    blocks: Any = None


class Layout(NamedTuple):
    """The free parameters of a fit, in their order: the latency's, the
    share's, then each one's coefficients."""

    #: How many parameters the latency has.
    k: int
    #: The life's and the share's places among the free coefficients, and
    #: their columns of ``Z``, each times its sign.
    life: npt.NDArray
    share: npt.NDArray
    Z_life: npt.NDArray
    Z_share: npt.NDArray


#: Each latency's parameter that the life's covariates act on, by its class.
_LIFE = {
    "Exponential_": 0,
    "Weibull_": 0,
    "LogNormal_": 0,
    "LogLogistic_": 0,
    "Gamma_": 1,
}


def layout_of(bound: Any, Z: npt.NDArray, held: dict) -> "Layout | None":
    """The :class:`Layout` of a fit of ``bound`` with the covariates ``Z``
    and the parameters ``held``; ``None`` where the covariates act on a
    parameter other than the share and the life, on a link other than the
    default, or where a parameter is held at a value (a coefficient of 0 is
    a column left out)."""
    family = family_of(bound.latency)
    names = list(bound.parameter_names)
    if family not in _LIFE or any(
        name in names or value != 0 for name, value in held.items()
    ):
        return None
    life, share = _LIFE[family], len(names) - 1
    if bound.links[life] != _links.default_link(bound.bounds[life]):
        return None
    coefs = bound._coefficient_names(None)
    places: dict = {life: [], share: []}
    columns: dict = {life: [], share: []}
    at, place = 0, len(names)
    for i, cols in enumerate(bound._require_positions()):
        for col in cols:
            if coefs[at] not in held:
                if i not in places:
                    return None
                places[i].append(place)
                columns[i].append(bound.signs[i] * Z[:, col])
                place += 1
            at += 1

    def stacked(i: int) -> npt.NDArray:
        return onp.column_stack([onp.ones(len(Z)), *columns[i]])

    return Layout(
        len(names) - 1,
        onp.array(places[life], dtype=int),
        onp.array(places[share], dtype=int),
        stacked(life),
        stacked(share),
    )


def _full_rank(columns: npt.NDArray) -> bool:
    """Whether no column is a mix of the others, clear of the rounding."""
    size = onp.max(onp.abs(columns), axis=0, initial=0.0)
    if not (len(columns) and onp.all(size > 0)):
        return False
    parts = onp.linalg.svd(columns / size, compute_uv=False)
    enough = parts.size == columns.shape[1]
    return bool(enough and parts[-1] > 1e-9 * parts[0])


def _placed(order: npt.NDArray) -> npt.NDArray:
    """Where each entry of ``x[order]`` goes to give ``x`` back."""
    return onp.argsort(order)


# -- covariates on the life alone ---------------------------------------------

#: The parameter that each law's life is set by, where it is not in
#: :data:`_LIFE`: a location.
_LOCATION = {"Normal_": 0, "Logistic_": 0, "Gumbel_": 0, "GumbelLEV_": 0}


def life_alone(bound: Any, data: Any, held: dict) -> "Concave | None":
    """The coordinates of a distributional regression whose covariates act on
    the parameter that sets the life and on no other: an accelerated failure
    time regression or, for a law of any age, one of its location."""
    life = {**_LIFE, **_LOCATION}.get(family_of(bound.dist))
    names = list(bound.parameter_names)
    # (a coefficient held at 0 is a column left out)
    if life is None or any(
        name in names or value != 0 for name, value in held.items()
    ):
        return None
    if bound.links[life] != _links.default_link(bound.bounds[life]):
        return None
    coefs = bound._coefficient_names(None)
    columns, at = [], 0
    for i, cols in enumerate(bound._require_positions()):
        for col in cols:
            if coefs[at] not in held:
                if i != life:
                    return None
                columns.append(int(col))
            at += 1
    Z = onp.asarray(data.Z, dtype=float)[:, columns]
    counted = onp.asarray(data._likelihood_counts(), dtype=float) > 0
    if not _full_rank(onp.column_stack([onp.ones(len(Z)), Z])[counted]):
        return None
    base = (
        regression_coordinates(
            DISTRIBUTIONAL, bound.dist, data, len(columns), {}
        )
        if columns
        else coordinates(bound.dist, data, {})
    )
    if base is None:
        return None
    return Concave(
        base.to, base.back, functools.partial(in_the_set, base.positive)
    )


def gamma_gap(
    bound: Any, data: Any, held: dict, params: Any, log_likelihood: float
) -> "float | None":
    """How far the ``log_likelihood`` of a Gamma whose covariates act on its
    rate and on nothing else, fitted with the ``params``, can be below the
    maximum, with too few failures for a concave one
    (``parametric.fitters.gamma_proof``); ``None`` where that is not proven
    to be within 1e-6, for any other fit, and with a parameter held."""
    if family_of(bound.dist) != "Gamma_" or held:
        return None
    if bound.links[1] != _links.default_link(bound.bounds[1]):
        return None
    positions = [list(cols) for cols in bound._require_positions()]
    if any(cols for i, cols in enumerate(positions) if i != 1):
        return None
    Z = onp.asarray(data.Z, dtype=float)[:, positions[1]]
    shape, rate = (float(v) for v in params[:2])
    c = onp.concatenate([[onp.log(rate / shape)], params[2:]])
    lives = Lives(shape, onp.column_stack([onp.ones(len(Z)), Z]), c)
    return regression_gap(data, lives, log_likelihood, AT_A_REGRESSION)


# -- zero-inflated ------------------------------------------------------------


def zero_inflated(
    bound: Any, data: Any, held: dict, kinds: Any
) -> "Concave | None":
    """The coordinates of a zero-inflated regression; ``kinds`` is what each
    row says of its unit (``RowKinds``)."""
    Z = onp.asarray(data.Z, dtype=float)
    layout = layout_of(bound, Z, held)
    counted = onp.asarray(data._likelihood_counts(), dtype=float) > 0
    if layout is None:
        return None
    if onp.any(kinds.coupled & counted):
        return _exponential_with_zeros(bound, data, layout, kinds, counted)
    x = onp.asarray(data.x, dtype=float)
    low = x[:, 0] if x.ndim == 2 else x
    worked = counted & ~kinds.doa & (low > 0)
    # Each part's columns have to differ on the rows that it is fitted to:
    # late entries say nothing of ``f0``, nor zeros of the life
    asked = counted & (kinds.doa | kinds.worked)
    if not (
        worked.any()
        and _full_rank(layout.Z_life[worked])
        and _full_rank(layout.Z_share[asked])
    ):
        return None
    base = _latency_coordinates(bound.latency, data[worked], layout)
    if base is None:
        return None
    return _side_by_side(base, layout, bound.links[-1])


def zero_inflated_gamma_gap(
    bound: Any,
    data: Any,
    held: dict,
    kinds: Any,
    params: Any,
    log_likelihood: float,
) -> "float | None":
    """:func:`gamma_gap` for a Gamma with zeros, where every row says whether
    it is one: how far the zeros' own regression can be from its maximum,
    and the life's on the units that worked."""
    layout = layout_of(bound, onp.asarray(data.Z, dtype=float), held)
    n = onp.asarray(data._likelihood_counts(), dtype=float)
    if (
        layout is None
        or family_of(bound.latency) != "Gamma_"
        or bound.links[-1] != "logit"
        or onp.any(kinds.coupled & (n > 0))
    ):
        return None
    params = onp.asarray(params, dtype=float)
    k = layout.k
    asked = (n > 0) & (kinds.doa | kinds.worked)
    X, count, zero = layout.Z_share[asked], n[asked], kinds.doa[asked]
    f0 = params[k]
    at = onp.concatenate(
        [[onp.log(f0) - onp.log1p(-f0)], params[layout.share]]
    )

    def chance(b: npt.NDArray) -> npt.NDArray:
        return special.expit(X @ b)

    share = chance(at)
    state, gap = concave_state(
        lambda b: X.T @ (count * (zero - chance(b))),
        at,
        (X.T * (count * share * (1.0 - share))) @ X,
    )
    if gap is None:
        return None
    eta = X @ at
    zeros = float(count @ special.log_expit(onp.where(zero, eta, -eta)))
    worked = (n > 0) & kinds.worked & ~kinds.doa
    shape, rate = (float(v) for v in params[:2])
    c = onp.concatenate([[onp.log(rate / shape)], params[layout.life]])
    # (weights would be scaled anew on some of the rows)
    of_life = (
        None
        if data.weighted
        else regression_gap(
            data[worked],
            Lives(shape, layout.Z_life[worked], c),
            log_likelihood - zeros,
            AT_A_REGRESSION,
        )
    )
    if of_life is None or of_life + gap > PROVEN_WITHIN:
        return None
    return of_life + gap


def _latency_coordinates(
    latency: Any, data: Any, layout: Layout
) -> "Coordinates | None":
    """The coordinates of the latency's parameters and the life's
    coefficients on the units ``data`` that worked."""
    extra = layout.life.size
    if not extra:
        return coordinates(latency, data, {})
    return regression_coordinates(
        ACCELERATED_FAILURE_TIME, latency, data, extra, {}
    )


def _side_by_side(base: Coordinates, layout: Layout, link: str) -> Concave:
    """The latency's coordinates, then the share's linear predictor."""
    k = layout.k
    life = onp.r_[onp.arange(k), layout.life]
    order = onp.r_[life, k, layout.share]
    where, m = _placed(order), life.size

    def to(p: Any) -> Any:
        first = np.array([_links.link(link, p[k])])
        return np.concatenate([base.to(p[life]), first, p[layout.share]])

    def back(t: Any) -> Any:
        first = np.array([_links.inverse(link, t[m])])
        return np.concatenate([base.back(t[:m]), first, t[m + 1 :]])[where]

    def inside(t: npt.NDArray) -> bool:
        return in_the_set(base.positive, t)

    return Concave(to, back, inside)


class Groups(NamedTuple):
    """Covariates that only name groups: any value for each can be had."""

    #: One row of each group's columns, as many as there are columns.
    rows: npt.NDArray
    #: Each unit's group.
    of: npt.NDArray


def groups_of(Z: npt.NDArray) -> "Groups | None":
    """The groups that the columns ``Z`` (the constant among them) name;
    ``None`` where they do more than that."""
    rows, of = onp.unique(Z, axis=0, return_inverse=True)
    if rows.shape[0] != rows.shape[1]:
        return None
    if onp.linalg.cond(rows / onp.max(onp.abs(rows), axis=0)) > 1e8:
        return None
    return Groups(rows, onp.asarray(of).reshape(-1))


def _curved(data: Any, kinds: Any, share: Groups, life: Groups) -> npt.NDArray:
    """What each row's part of the log-likelihood curves in, a mix of the
    coordinates (rates, then ``log(1 - f0)``), or 0 for one that is linear.
    The log-likelihood has one highest point only where they span them all."""
    x = onp.asarray(data.x, dtype=float)
    low = x[:, 0] if x.ndim == 2 else x
    c, m = onp.asarray(data.c), len(life.rows)
    out = onp.zeros((len(c), m + len(share.rows)))
    row = onp.arange(len(c))
    # a failure, or a range, in the rate; a zero in the share; one found
    # failed from new in the sum of the two
    rate = ((c == 0) & ~kinds.doa) | (c == 2) | ((c == -1) & kinds.late)
    out[row, life.of] = onp.where(rate, 1.0, 0.0)
    both = kinds.coupled & (c == -1)
    scale = onp.max(onp.abs(low))
    out[row[both], life.of[both]] = -low[both] / scale
    out[row, m + share.of] = onp.where(kinds.doa | both, 1.0, 0.0)
    return out


def _exponential_with_zeros(
    bound: Any, data: Any, layout: Layout, kinds: Any, counted: npt.NDArray
) -> "Concave | None":
    """The coordinates ``(log(1 - f0), rate)``, one of each a group."""
    ends = onp.isfinite(onp.asarray(data.t, dtype=float)[:, 1])
    if family_of(bound.latency) != "Exponential_" or onp.any(
        ends & ~kinds.late & counted
    ):
        return None
    share, life = groups_of(layout.Z_share), groups_of(layout.Z_life)
    if share is None or life is None:
        return None
    if not _full_rank(_curved(data, kinds, share, life)[counted]):
        return None
    link, a, b = bound.links[-1], share.rows, life.rows
    a_inv, b_inv = onp.linalg.inv(a), onp.linalg.inv(b)
    order = onp.r_[0, layout.life, layout.k, layout.share]
    where, m = _placed(order), len(b)

    def to(p: Any) -> Any:
        rate = np.concatenate([np.log(p[:1]), p[layout.life]])
        eta = np.concatenate([_links.link(link, p[1:2]), p[layout.share]])
        f0 = _links.inverse(link, np.dot(a, eta))
        return np.concatenate([np.exp(np.dot(b, rate)), np.log1p(-f0)])

    def back(t: Any) -> Any:
        rate = np.dot(b_inv, np.log(t[:m]))
        eta = np.dot(a_inv, _links.link(link, -np.expm1(t[m:])))
        return np.concatenate(
            [
                np.exp(rate[:1]),
                rate[1:],
                _links.inverse(link, eta[:1]),
                eta[1:],
            ]
        )[where]

    def inside(t: npt.NDArray) -> bool:
        return bool(onp.all(t[:m] > 0) and onp.all(t[m:] < 0))

    return Concave(to, back, inside)


# -- the cure models ----------------------------------------------------------
#
# Each law: the log of the constant of its density, and between its
# parameters at each group's life and its natural ones.


def _constant(family: str, shape: Any, life: Any) -> Any:
    """The log of the constant of the density of ``family``, with the
    ``life`` (log rate, or mean log age) of each group."""
    if family == "Exponential_":
        return life
    if family == "Gamma_":
        return shape * life - gammaln(shape)
    return -0.5 * (life / shape) ** 2 - np.log(shape) - _HALF_LOG_2PI


def cure(bound: Any, data: Any, held: dict, mixture: bool) -> "Concave | None":
    """The coordinates of a mixture (``mixture``) or promotion-time cure
    regression: ``k`` for each group of the share (or, for ``theta``, the
    coefficients that ``k`` is linear in), then the latency's natural
    parameters."""
    family = family_of(bound.latency)
    kinds = kinds_of_data(data, bound.latency.support)
    allowed = {"exact", "right"} | (set() if mixture else {"entry"})
    if family not in ("Exponential_", "Gamma_", "LogNormal_"):
        return None
    Z = onp.asarray(data.Z, dtype=float)
    layout = layout_of(bound, Z, held)
    if layout is None or not kinds <= allowed:
        return None
    if not mixture and bound.links[-1] != "log":
        return None
    life = _life_rows(family, layout)
    if life is None:
        return None
    rows, of = life
    # The groups' constants as a mix of the share's columns
    named = onp.eye(len(rows))[of]
    B = finite_lstsq(layout.Z_share, named, rcond=None)[0]
    if onp.max(onp.abs(layout.Z_share @ B - named)) > 1e-8:
        return None
    share = None
    if mixture:
        share = groups_of(layout.Z_share)
        if share is None:
            return None
    return _natural(family, bound.links[-1], layout, rows, B, share)


def _life_rows(
    family: str, layout: Layout
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """The distinct rows of the life's columns, and which each unit has;
    ``None`` where they are not groups and the law needs them to be."""
    if family == "LogNormal_":
        rows, of = onp.unique(layout.Z_life, axis=0, return_inverse=True)
        return rows, onp.asarray(of).reshape(-1)
    groups = groups_of(layout.Z_life)
    return None if groups is None else (groups.rows, groups.of)


def _natural(
    family: str,
    link: str,
    layout: Layout,
    rows: npt.NDArray,
    B: npt.NDArray,
    share: "Groups | None",
) -> Concave:
    """The coordinates, and the way back, of :func:`cure`."""
    k, m = layout.k, rows.shape[1]
    scale = {"Exponential_": 0, "Gamma_": 1, "LogNormal_": 0}[family]
    heads = [i for i in range(k) if i != scale]
    # shape (none for an Exponential), life, share
    order = onp.r_[heads, scale, layout.life, k, layout.share].astype(int)
    where, s = _placed(order), len(heads)
    log_life = family != "LogNormal_"
    inverse = onp.linalg.inv(rows) if log_life else None
    c = layout.Z_share.shape[1]
    first = share.rows @ B if share is not None else B
    solve = onp.linalg.inv(share.rows) if share is not None else None

    def to(p: Any) -> Any:
        p = p[order]
        shape = p[0] if s else None
        lead = np.log(p[s : s + 1]) if log_life else p[s : s + 1]
        coefs = np.concatenate([lead, p[s + 1 : s + m]])
        A = _constant(family, shape, np.dot(rows, coefs))
        first_of_share = _links.link(link, p[s + m : s + m + 1])
        at = np.concatenate([first_of_share, p[s + m + 1 :]])
        if share is not None:
            at = np.log(_links.inverse(link, np.dot(share.rows, at)))
        head = [at + np.dot(first, A)]
        if shape is not None and family == "LogNormal_":
            head += [np.array([0.5 / shape**2]), coefs / shape**2]
        else:
            head += [p[:s], np.exp(np.dot(rows, coefs))]
        return np.concatenate(head)

    def split(t: Any) -> tuple:
        """The shape, the life's coefficients, and ``log share`` (or the
        coefficients of ``log theta``)."""
        shape = None
        if family == "LogNormal_":
            shape = np.sqrt(0.5 / t[c])
            coefs = t[c + 1 :] * shape**2
        else:
            shape = t[c] if s else None
            coefs = np.dot(inverse, np.log(t[c + s :]))
        A = _constant(family, shape, np.dot(rows, coefs))
        return shape, coefs, t[:c] - np.dot(first, A)

    def back(t: Any) -> Any:
        shape, coefs, at = split(t)
        if share is not None:
            at = np.dot(solve, _links.link(link, np.exp(at)))
        lead = np.exp(coefs[:1]) if log_life else coefs[:1]
        parts = [lead, coefs[1:], _links.inverse(link, at[:1]), at[1:]]
        if s:
            parts.insert(0, np.array([shape]))
        return np.concatenate(parts)[where]

    def inside(t: npt.NDArray) -> bool:
        above = t[c : c + 1] if family == "LogNormal_" else t[c:]
        if not onp.all(above > 0):
            return False
        return share is None or bool(onp.all(split(t)[2] < 0))

    return Concave(to, back, inside)
