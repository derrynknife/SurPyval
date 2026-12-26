"""The joint likelihood of a marker and a lifetime, by adaptive
Gauss-Hermite quadrature over each item's path parameters (#891).

Item ``i``'s marker follows a degradation path model (``LinearPath``,
``ExponentialPath``, ... or a ``PathModel`` of one's own) with
parameters ``theta_i``, read with normal noise:

    y_ij = path(t_ij; theta_i) + e_ij,  e_ij ~ N(0, sigma^2).

The path parameters that vary between items (``varying``) are
multivariate normal about a mean that the item's covariates shift,
``theta_iV ~ N(mu_V + Delta_V z_i, D)``; the others are common,
``theta_iC = mu_C + Delta_C z_i``. The hazard is Weibull proportional
hazards in the path's current value and the covariates (a covariate may
be in the hazard, the path or both: the entries of ``Delta`` and
``gamma`` it is not in are 0, not estimated),

    h_i(t) = h0(t) exp(gamma'z_i + zeta (path(t; theta_i) - c)).

The hazard may follow, in place of the path's value or beside it, the
path's slope or the area under it from age 0 (the links, each with an
effect of its own): ``zeta (path - c)`` is then the sum over the links
(:func:`predictor`), and everything below holds with it. The area may
count older exposure for less (:class:`WeightedArea`: an exponential
weight, or a window), and each link may be followed a lag later
(:class:`LaggedPath`).

Given ``theta_i`` the readings and the lifetime are independent, so an
item's likelihood is the integral over its varying parameters

    L_i = int p(y_i | theta) h(T_i | theta)^d_i S(T_i | theta)
          phi(theta_V; mu_V + Delta_V z_i, D) d theta_V,

evaluated by adaptive Gauss-Hermite quadrature: a product grid
(7 points a dimension; on request without the nodes whose weight is
negligible, :func:`gh_grid`; beyond five varying parameters there is no
grid, and the integral is Laplace's approximation, :mod:`._laplace`)
centred at the mode of the integrand and scaled by its curvature there
(Gauss-Newton: the path's Jacobian, which is the exact curvature for a
path linear in its parameters). The nodes are
placed in the space of the varying parameters themselves and held fixed
while the parameters are searched, so the path is evaluated at fixed
nodes (any path model works, and autograd differentiates the rest),
then placed again at the new parameters until the log-likelihood stops
moving. A common path parameter is searched through the path: its
derivatives are the path model's Jacobian (its own analytic one, else
central differences), and the second derivatives central differences
of that.

An item known only to have failed in an interval ``(l_i, u_i]``
(interval censored; ``l_i = 0`` for left censored) has ``S(l_i |
theta) - S(u_i | theta)`` in place of ``h^d S``, the hazard integrated
over the interval directly (below). An item that came under
observation at ``L_i > 0`` is in the data because it reached ``L_i``,
and one right truncated at ``R_i`` because it failed by then: its
likelihood is divided by ``int (S(L_i | theta) - S(R_i | theta))
phi(theta_V) d theta_V`` over the population's paths, by adaptive
quadrature of its own.

The cumulative hazard along a path is, with ``s = t u`` and ``u = w^4``,

    H(t) = exp(gamma'z) (t / alpha)^beta
           int_0^1 4 beta w^(4 beta - 1) exp(zeta (path(t w^4) - c)) dw,

by 15-point Gauss-Legendre in ``w`` (:func:`age_rule`): the nodes do not
move with ``beta``, so the path is evaluated at fixed ages, and the error is
below 3e-6 relative for shapes up to 5 with the hazard changing by a
factor of up to e^8 over ``(0, t]``. (For a shape below 1 the mass next to
age 0, which the points miss, is known and added: :meth:`AgeRule.shift`.)
For a larger shape or a steeper hazard the interval is split, as finely as
it takes for these integrals to leave the log-likelihood within 1e-6: that is
seen to where the nodes are placed (:func:`settled_nodes`), at the rules' own
differences. It is split where what the hazard follows has a corner too, and
every stretch between two of them as finely. A search does not go where it
takes more than the finest, or where the grid over the path parameters
differs from a smaller one by :data:`GRID_LOST`: the likelihood is not known
there, and it was too high. (By less than that the grid can be off, and by
more than 1e-6, in a fit that passes its checks.)

That is the proportional hazards survival part. The accelerated one
(``Layout.survival == "AFT"``: the marker speeds up the item's ageing)
has its own lifetime terms in :mod:`._aft`, which the integrand and the
search for each item's mode take in place of these
(:func:`lifetime_functions`); the rest is shared.
"""

from __future__ import annotations

import copy
import functools
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd.extend import defjvp, defvjp, primitive
from autograd.scipy.special import logsumexp
from autograd.tracer import getval, isbox

from surpyval.utils.linalg import finite_lstsq, finite_pinv
from surpyval.utils.reading import limits

from ._ranges import POINTS, log_chance, mode_terms

#: Gauss-Hermite points a dimension: in the fit (adaptive; 2-3 fail on
#: sparse data), and in a prediction (by the number of varying path
#: parameters: 15, 15, then 9 for three and 7 for four and five).
GH_FIT = 7
GH_PREDICT = {1: 15, 2: 15, 3: 9, 4: 7, 5: 7}
#: Gauss-Legendre points of the cumulative hazard.
GL_POINTS = 15
#: The most path parameters that may vary on a grid: a full grid has
#: 7^q nodes (2,401 for four, 16,807 for five). Beyond it the integral
#: is Laplace's approximation (:mod:`._laplace`).
MAX_VARYING = 5
#: How the integral over the varying parameters is done: on the full
#: product grid (``"grid"``), on it without the nodes of negligible
#: weight (``"pruned"``), or by Laplace's approximation (``"laplace"``:
#: no grid). The default is the full grid, the more accurate one,
#: wherever there is one (up to ``MAX_VARYING`` varying parameters), and
#: Laplace's approximation beyond; the others are options the caller
#: chooses.
INTEGRATIONS = ("grid", "pruned", "laplace")
#: The pruned grid leaves out the lowest-weight nodes of the product
#: grid, as many as have less than this share of the grid's total weight
#: between them (nodes of equal weight are kept or left out together).
PRUNE_SHARE = 1e-9


def gh_grid(
    dim: int, points: int, prune: bool = False
) -> tuple[npt.NDArray, npt.NDArray]:
    """The ``dim``-dimensional product Gauss-Hermite grid: nodes
    ``(K, dim)`` and log weights ``(K,)`` for ``int exp(-|z|^2) f(z)
    dz``.

    With ``prune`` the nodes of negligible weight are left out: the
    lowest-weight nodes, as many as together hold less than
    ``PRUNE_SHARE`` (1e-9) of the grid's total weight, nodes of equal
    weight kept or left out together (so the grid keeps its symmetries).
    They are the corners, where several coordinates are extreme at once:
    none of 7 points in up to three dimensions, 80 of the 2,401 nodes
    in four and 1,392 of the 16,807 in five. The rule depends on ``dim``
    and ``points`` only, never on the data. The kept nodes are in the
    full grid's order and
    their weights are not rescaled."""
    if dim == 0:
        # (nothing varies: the integrand itself, at its one point)
        return np.zeros((1, 0)), np.zeros(1)
    x, w = np.polynomial.hermite.hermgauss(points)
    grids = np.meshgrid(*([x] * dim), indexing="ij")
    z = np.stack([g.ravel() for g in grids], axis=-1)
    logw = np.zeros(z.shape[0])
    for g in np.meshgrid(*([np.log(w)] * dim), indexing="ij"):
        logw = logw + g.ravel()
    if prune:
        keep = _heavy_enough(logw)
        z, logw = z[keep], logw[keep]
    return z, logw


def _heavy_enough(logw: npt.NDArray) -> npt.NDArray:
    """The mask of the nodes a pruned grid keeps (:func:`gh_grid`)."""
    share = np.exp(logw - np.max(logw))
    share = share / share.sum()
    ordered = np.sort(share)
    # the nodes that could go one at a time, lightest first
    below = int(np.searchsorted(np.cumsum(ordered), PRUNE_SHARE, "left"))
    if below == 0:
        return np.ones(share.size, dtype=bool)
    if below == share.size:  # pragma: no cover - PRUNE_SHARE < 1
        below -= 1
    # ... but every node as heavy as the first one kept stays (a tie is
    # equal to a few ulps: the same product in another order)
    return share >= ordered[below] * (1.0 - 1e-9)


def check_integration(integration: Any, q: int) -> str:
    """The name of the integration over ``q`` varying parameters:
    ``integration`` itself where it is given, else the default for
    ``q``."""
    if integration is None:
        return "grid" if q <= MAX_VARYING else "laplace"
    if not isinstance(integration, str) or integration not in INTEGRATIONS:
        raise ValueError(
            "'integration' is how each item's likelihood is integrated "
            "over its varying path parameters: 'grid' (the full grid of "
            f"{GH_FIT} points in each), 'pruned' (the grid without the "
            "nodes of negligible weight) or 'laplace' (Laplace's "
            "approximation, with no grid), or leave it out for the "
            f"default; got {integration!r}."
        )
    if integration != "laplace" and q > MAX_VARYING:
        raise ValueError(
            f"integration={integration!r} is a grid of {GH_FIT} points in "
            f"each varying path parameter, too many beyond {MAX_VARYING} "
            f"of them ({GH_FIT}^{q} nodes an item for the {q} here): use "
            "integration='laplace' (the default for this many), or name "
            f"up to {MAX_VARYING} in varying=(...), the rest common to "
            "all items."
        )
    return integration


#: The covariance structures of the varying parameters named in words:
#: every pair correlated (one block), or none (each in a block of its
#: own). Any other is given as its blocks.
RANDOM_EFFECTS = ("full", "diagonal")


def check_random_effects(random_effects: Any, varying: Any) -> Any:
    """``random_effects`` for the varying parameters ``varying`` (in the
    path's order), checked and in one form: ``"full"`` (one block: every
    pair correlated), ``"diagonal"`` (each its own block: none
    correlated), or a tuple of blocks, each a tuple of the names of the
    parameters correlated with each other, in ``varying``'s order and the
    blocks by their first. Blocks that make one of the two are named by
    it (so one varying parameter is ``"full"``). Every varying parameter
    is in exactly one block; anything else is refused, saying which."""
    varying = list(varying)
    usage = (
        "'full' (every pair of varying path parameters correlated), "
        "'diagonal' (none), or a list of blocks of the names correlated "
        "with each other, such as [('a', 'b'), ('c',)], each varying "
        f"parameter in exactly one; the varying parameters are {varying!r}"
    )
    if isinstance(random_effects, str):
        if random_effects not in RANDOM_EFFECTS:
            raise ValueError(
                f"'random_effects' is {usage}; got {random_effects!r}."
            )
        if random_effects == "full":
            blocks = [list(varying)]
        else:
            blocks = [[v] for v in varying]
    else:
        try:
            if isinstance(random_effects, dict):
                raise TypeError
            given = list(random_effects)
        except TypeError:
            raise ValueError(
                f"'random_effects' is {usage}; got {random_effects!r}."
            ) from None
        blocks = []
        for block in given:
            if isinstance(block, str):
                block = [block]
            try:
                names = list(block)
            except TypeError:
                names = [block]
            if not names:
                raise ValueError(
                    "'random_effects' has an empty block: each block names "
                    f"one or more varying parameters, of {varying!r}."
                )
            blocks.append(names)
        named = [name for block in blocks for name in block]
        unknown = [name for name in named if name not in varying]
        if unknown:
            raise ValueError(
                f"'random_effects' names {unknown!r}, which are not varying "
                f"path parameters; those are {varying!r} (a parameter "
                "common to all items has no spread to correlate)."
            )
        twice = [v for v in varying if named.count(v) > 1]
        if twice:
            raise ValueError(
                f"'random_effects' names {twice!r} more than once: put each "
                "varying parameter in exactly one block."
            )
        missing = [v for v in varying if v not in named]
        if missing:
            raise ValueError(
                f"'random_effects' leaves out {missing!r}: put each varying "
                "parameter in exactly one block, one correlated with none "
                f"in a block of its own, such as ({missing[0]!r},)."
            )
    ordered = sorted(
        (tuple(sorted(block, key=varying.index)) for block in blocks),
        key=lambda block: varying.index(block[0]),
    )
    if len(ordered) == 1:
        return "full"
    if all(len(block) == 1 for block in ordered):
        return "diagonal"
    return tuple(ordered)


def block_labels(random_effects: Any, varying: Any) -> tuple:
    """The block of each of ``varying`` (``0, 1, ...``) in the checked
    ``random_effects`` (:func:`check_random_effects`)."""
    q = len(varying)
    if random_effects == "full":
        return (0,) * q
    if random_effects == "diagonal":
        return tuple(range(q))
    label = {
        name: k for k, block in enumerate(random_effects) for name in block
    }
    return tuple(label[name] for name in varying)


def _gl_grid() -> tuple[npt.NDArray, npt.NDArray]:
    x, w = np.polynomial.legendre.leggauss(GL_POINTS)
    nodes = (x + 1.0) / 2.0
    return nodes, np.log(w / 2.0 * 4.0)


#: Gauss-Legendre nodes ``w`` on (0, 1) and the log of their weights
#: times the 4 of ``u = w^4``; the ages of the nodes are ``t w^4``.
GL_NODES, GL_LOGW = _gl_grid()
GL_U = GL_NODES**4


# -- the path, twice differentiable by autograd ------------------------------


def _numeric_jacobian(path_model: Any, x: npt.NDArray, P: npt.NDArray) -> Any:
    """``d path / d theta`` at the flat ages ``x`` (M,) and parameters
    ``P`` (M, p), by central differences of the (broadcasting) path."""
    cols = []
    for j in range(P.shape[1]):
        h = 1e-6 * np.maximum(np.abs(P[:, j]), 1.0)
        up, down = P.copy(), P.copy()
        up[:, j] += h
        down[:, j] -= h
        cols.append(
            (path_model.path(x, *up.T) - path_model.path(x, *down.T)) / (2 * h)
        )
    return np.stack(cols, axis=-1)


def path_jacobian(path_model: Any, x: npt.NDArray, P: npt.NDArray) -> Any:
    """``d path / d theta`` ``(..., p)`` at ages ``x`` ``(...)`` and
    parameters ``P`` ``(..., p)``: the path model's own Jacobian where it
    takes arrays of parameters, else central differences."""
    shape = np.shape(x)
    xf = np.asarray(x, dtype=float).ravel()
    Pf = np.asarray(P, dtype=float).reshape(-1, P.shape[-1])
    try:
        with np.errstate(all="ignore"):
            J = np.asarray(path_model.jacobian(xf, *Pf.T), dtype=float)
        if J.shape != Pf.shape:
            raise ValueError
    except Exception:
        with np.errstate(all="ignore"):
            J = _numeric_jacobian(path_model, xf, Pf)
    return J.reshape(shape + (Pf.shape[1],))


#: What of the marker's path the hazard may follow (``link``), in the
#: order of their effects in the parameters, and each effect's name.
LINKS = ("value", "slope", "cumulative")
EFFECTS = {
    "value": "marker_effect",
    "slope": "slope_effect",
    "cumulative": "cumulative_effect",
}


#: The nodes (as fractions of the age) and weights of the area under a
#: path from age 0: the cumulative hazard's rule, ``s = x w^4`` with
#: 15-point Gauss-Legendre in ``w``, which is exact for a polynomial path
#: up to the sixth degree and keeps its accuracy for a path with a
#: logarithmic or root singularity at 0.
AREA_NODES = GL_U
AREA_W = np.exp(GL_LOGW) * GL_NODES**3


class LinkPath:
    """What the hazard follows of a marker's path, as a path of its own
    (``path`` and ``jacobian``, as a path model's): the path's rate of
    change (``"slope"``: the path model's ``slope`` and
    ``slope_jacobian``) or the area under it from age 0
    (``"cumulative"``: 15-point Gauss-Legendre of the path and of its
    Jacobian over ``(0, x)``, ``AREA_NODES``; for a path of joined
    pieces, the path model's own ``area`` and ``area_jacobian``, a
    closed form)."""

    def __init__(self, path_model: Any, link: str) -> None:
        self.base = path_model
        self.link = link
        self.name = f"{path_model.name} ({link})"
        self.parameter_names = list(path_model.parameter_names)
        #: Whether the area is the path model's own closed form: for a
        #: path of joined pieces (one with ``breaks``, a spline), which
        #: the rule below would not follow across its knots.
        self.closed = (
            link == "cumulative"
            and type(self) is LinkPath
            and bool(getattr(path_model, "breaks", ()))
            and hasattr(path_model, "area")
        )

    def path(self, x: Any, *params: Any) -> Any:
        x = np.asarray(x, dtype=float)
        if self.link == "slope":
            return np.asarray(self.base.slope(x, *params), dtype=float)
        if self.closed:
            return np.asarray(self.base.area(x, *params), dtype=float)
        spread = [np.asarray(v, dtype=float)[..., None] for v in params]
        m = np.asarray(
            self.base.path(x[..., None] * AREA_NODES, *spread), dtype=float
        )
        return x * np.sum(AREA_W * m, axis=-1)

    def jacobian(self, x: Any, *params: Any) -> Any:
        x = np.asarray(x, dtype=float)
        if self.link == "slope":
            return np.asarray(
                self.base.slope_jacobian(x, *params), dtype=float
            )
        if self.closed:
            return np.asarray(self.base.area_jacobian(x, *params), dtype=float)
        K = AREA_NODES.size
        P = np.stack(
            [
                np.repeat(np.broadcast_to(np.asarray(v, float), x.shape), K)
                for v in params
            ],
            axis=-1,
        )
        ages = (x[:, None] * AREA_NODES).ravel()
        J = path_jacobian(self.base, ages, P).reshape(x.size, K, -1)
        return x[:, None] * np.einsum("k,mkp->mp", AREA_W, J)


#: The weights the accumulated exposure may take (``weight``).
WEIGHTS = ("exponential", "window")
#: An exponentially weighted area is summed over the last ``EXP_SPAN``
#: scales of the weight (what is older has ``exp(-30)``, 1e-13, of the
#: newest exposure's weight), in pieces that end at these fractions of
#: that span back from the age (the oldest first).
EXP_SPAN = 30.0
EXP_EDGES = (1.0, 0.5, 0.2, 0.0)
#: Plain Gauss-Legendre on (0, 1), for a piece with nothing at its ends.
PLAIN_NODES = GL_NODES
PLAIN_W = np.exp(GL_LOGW) / 4.0


def check_weight(weight: Any) -> tuple | None:
    """``weight`` as ``(kind, scale)`` with a float scale, or ``None``;
    refused unless it is ``None`` or one of ``WEIGHTS`` with one finite
    scale above 0."""
    if weight is None:
        return None
    try:
        kind, scale = weight
        value = float(scale)
        fine = (
            isinstance(kind, str)
            and kind in WEIGHTS
            and not np.ndim(scale)
            and np.isfinite(value)
            and value > 0
        )
    except (TypeError, ValueError):
        fine = False
    if not fine:
        raise ValueError(
            "'weight' says how much of the accumulated exposure (the "
            "'cumulative' link) still counts, by how long ago it was: "
            "('exponential', scale) for exposure that fades as "
            "exp(-(time since) / scale), or ('window', width) to count "
            "only the last 'width' of it, the scale or width one finite "
            "number above 0 in the lifetimes' unit of time; or None for "
            f"all of it, equally; got {weight!r}."
        )
    return (kind, value)


class WeightedArea(LinkPath):
    """The area under a marker's path with older exposure counting for
    less, as a path of its own: at age ``x``

        int_0^x w(x - s) path(s) ds,

    with ``w(u) = exp(-u / scale)`` (``"exponential"``) or ``w(u) = 1``
    for ``u <= scale`` and 0 beyond (``"window"``). :meth:`rule` gives
    the ages and weights of the sum, which the path and its Jacobian
    share."""

    def __init__(self, path_model: Any, weight: tuple) -> None:
        super().__init__(path_model, "cumulative")
        self.kind, self.scale = weight[0], float(weight[1])
        self.name = (
            f"{path_model.name} (cumulative, {self.kind} weight "
            f"{self.scale:g})"
        )

    def rule(self, x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The ages ``(..., K)`` and weights ``(..., K)`` (the kernel
        ``w`` included) of the weighted area at the ages ``x`` ``(...)``.

        A window is one piece, ``(max(x - scale, 0), x)``, by the plain
        area's rule from its older end (``AREA_NODES``: the plain area's
        own sum while the window reaches back to age 0).

        An exponential weight is summed over ``(max(x - 30 scale, 0),
        x)`` in three pieces, which end 100%, 50%, 20% and 0% of that
        span back from ``x`` (``EXP_EDGES``), each by 15-point
        Gauss-Legendre: the kernel changes by a factor of at most
        ``e^15`` over a piece, which the rule follows to 1e-10 of the
        area. The oldest piece is by the plain area's rule where it
        starts at age 0 (a path may have a logarithmic or root
        singularity there), and by plain Gauss-Legendre where it does
        not (there the path is smooth, and what lies at its older end
        has a weight of 1e-13)."""
        x = np.asarray(x, dtype=float)[..., None]
        if self.kind == "window":
            lo = np.maximum(x - self.scale, 0.0)
            width = x - lo
            return lo + width * AREA_NODES, width * AREA_W
        reach = EXP_SPAN * self.scale
        span = np.minimum(x, reach)
        from_zero = x <= reach
        ages, weights = [], []
        for k in range(len(EXP_EDGES) - 1):
            a = x - span * EXP_EDGES[k]
            width = span * (EXP_EDGES[k] - EXP_EDGES[k + 1])
            if k == 0:
                nodes = np.where(from_zero, AREA_NODES, PLAIN_NODES)
                w = np.where(from_zero, AREA_W, PLAIN_W)
            else:
                nodes, w = PLAIN_NODES, PLAIN_W
            s = a + width * nodes
            ages.append(s)
            weights.append(width * w * np.exp(-(x - s) / self.scale))
        return np.concatenate(ages, axis=-1), np.concatenate(weights, axis=-1)

    def path(self, x: Any, *params: Any) -> Any:
        ages, weights = self.rule(x)
        spread = [np.asarray(v, dtype=float)[..., None] for v in params]
        m = np.asarray(self.base.path(ages, *spread), dtype=float)
        return np.sum(weights * m, axis=-1)

    def jacobian(self, x: Any, *params: Any) -> Any:
        x = np.asarray(x, dtype=float)
        ages, weights = self.rule(x)
        K = ages.shape[-1]
        P = np.stack(
            [
                np.repeat(np.broadcast_to(np.asarray(v, float), x.shape), K)
                for v in params
            ],
            axis=-1,
        )
        J = path_jacobian(self.base, ages.ravel(), P).reshape(x.size, K, -1)
        return np.einsum("mk,mkp->mp", weights, J)


class LaggedPath:
    """What the hazard follows of a marker's path ``lag`` later (a path
    model, or a :class:`LinkPath`, as ``inner``): at age ``x`` the
    inner path at ``max(x - lag, 0)``. The lagged path is the path held
    at its age-0 value until ``lag``, so its value there is the path's
    at age 0 and its slope and the area under it are 0 (``held_at_zero``
    is ``False`` for the value, ``True`` for the slope and the area)."""

    def __init__(self, inner: Any, lag: float, held_at_zero: bool) -> None:
        self.inner = inner
        self.lag = float(lag)
        self.held_at_zero = held_at_zero
        self.name = f"{inner.name} ({lag:g} earlier)"
        self.parameter_names = list(inner.parameter_names)

    def _ages(self, x: Any) -> tuple:
        """The inner path's ages, and where ``x`` is past the lag."""
        x = np.asarray(x, dtype=float)
        past = x > self.lag
        if self.held_at_zero:
            # 0 before the lag, whatever the inner path is at age 0
            return np.where(past, x - self.lag, 1.0), past
        return np.maximum(x - self.lag, 0.0), past

    def path(self, x: Any, *params: Any) -> Any:
        ages, past = self._ages(x)
        with np.errstate(all="ignore"):
            out = np.asarray(self.inner.path(ages, *params), dtype=float)
        return np.where(past, out, 0.0) if self.held_at_zero else out

    def jacobian(self, x: Any, *params: Any) -> Any:
        ages, past = self._ages(x)
        P = np.stack(
            [
                np.broadcast_to(np.asarray(v, float), ages.shape)
                for v in params
            ],
            axis=-1,
        )
        J = path_jacobian(self.inner, ages, P)
        return np.where(past[..., None], J, 0.0) if self.held_at_zero else J


#: How finely the integral over age is split, by ``PathFunction.finer``, each
#: stretch between two corners of what the hazard follows: into ``2^m`` even
#: pieces, and by halves on towards both ends down to ``2^-k`` of it, for each
#: ``(k, m)``, and besides into two of every piece of the one before
#: (:func:`_edges`). A steep hazard has all of its mass next to an end, or,
#: with a shape and an effect that are both large, in a narrow peak between
#: them, and wherever that is the change from one to the next is how far off
#: it is. The last only checks the one before it.
SPLITS = ((0, 0), (1, 1), (3, 2), (6, 3), (10, 5), (14, 6))
#: The ones a likelihood may take.
FINER = range(len(SPLITS) - 1)
#: The change of the items' log-likelihoods, summed in size, from one of
#: ``SPLITS`` to the next, up to which the coarser will do; and that of one
#: item's from which the likelihood is not known (:func:`settled_nodes`).
AGE_TOL = 1e-7
AGE_LOST = 1e-3
#: Two splits in a row that bring the error down by less than these gain too
#: little to go on: the path has a kink that is not one of its ``cuts``.
#: (Where it is smooth a split brings the error down a hundred times or more
#: in the end.)
SLOW = (30.0, 10.0)
#: The change of one item's log-likelihood from the grid over the path
#: parameters to one of two points a parameter fewer, from which the
#: likelihood is not known. (Of the 312 patients of the Mayo PBC trial the
#: most is 0.007 at the four links' fits and 0.016 on the way there; on a
#: dozen items with a steep hazard it is whole units where a search was drawn
#: to a likelihood that is too high.)
GRID_LOST = 0.1


#: How many times below its limit each of those has to be, for a likelihood
#: close by to be taken without it (:func:`near_nodes`).
ROOM = 10.0


#: The log weight, less its own, of an age that counts for nothing.
_NOTHING = -1000.0
#: The shape of a Weibull hazard above which its mass over each piece is
#: given and not summed (:meth:`AgeRule.shift`). Up to it the finest split
#: that a likelihood may take (:data:`SPLITS`) sums it within 1e-9.
STEEP = 2e4


@dataclass(frozen=True)
class AgeRule:
    """The rule for ``int_lo^hi f(s) ds`` of each row: the ``ages`` ``(N,
    A)``, their log weights ``logw`` (``-inf`` in a piece of no width) and
    the ends ``a`` and ``b`` ``(N, J)`` of its ``J`` pieces, ``GL_POINTS``
    ages each, in order."""

    ages: npt.NDArray
    logw: npt.NDArray
    a: npt.NDArray
    b: npt.NDArray

    def shift(self, beta: Any, alive: bool = False) -> Any:
        """What to add to ``logw`` for an ``f`` with a Weibull hazard's
        ``s^(beta - 1)`` in it, ``(N, A)``: 0, ``(1, 1)``, for a shape from 1
        to :data:`STEEP`, and for a larger one too where ``f`` has the
        survival in it as well (``alive``).

        Below 1 that is steeper at age 0 than the points follow: they held
        94% of the mass at a shape of 0.1 and 23% at 0.01, too little always,
        so that a search was rewarded for taking the shape to 0. (Too much,
        from an age a little above 0.) A piece's mass is known, ``(b^beta -
        a^beta) / beta``. Its first age gets what the others leave of it, or
        the first that they leave any for, and those before it nothing: they
        are all next to the piece's start. The rule is then exact for a
        hazard in proportion to ``s^(beta - 1)`` whatever the shape.

        A shape above :data:`STEEP` has its mass so close to a piece's end
        that few of its ages see any, or none. Each piece's ages then get the
        piece's mass between them, in the proportions they have: as exact,
        with what else is in the hazard taken at the ages next to the end."""
        steep = not alive and getval(beta) > STEEP
        if not (getval(beta) < 1 or steep):
            return np.zeros((1, 1))
        n, pieces = self.a.shape
        live = self.b > self.a
        b = np.where(live, self.b, 1.0)
        later = live & (self.a > 0)
        share = np.log(np.where(later, self.a / b, 0.5))
        gone = anp.where(later, anp.log(-anp.expm1(beta * share)), 0.0)
        mass = beta * np.log(b) - anp.log(beta) + gone
        size = (n, pieces, -1)
        log_s = np.log(np.where(live[..., None], self.ages.reshape(size), 1.0))
        logw = np.where(live[..., None], self.logw.reshape(size), 0.0)
        own = logw + (beta - 1.0) * log_s
        if steep:
            more = mass - logsumexp(own, axis=2)
            out = anp.where(live, more, 0.0)[..., None]
            out = anp.broadcast_to(out, (n, pieces, log_s.shape[2]))
            return anp.reshape(out, self.ages.shape)
        # each age's part of the mass, and that of the ages after it
        part = anp.exp(own - mass[:, :, None])
        after = anp.cumsum(part[:, :, ::-1], axis=2)[:, :, ::-1] - part
        first = np.argmax(getval(after) < 1.0, axis=2)[..., None]
        places = np.arange(log_s.shape[2])
        its = (places == first).astype(float)
        left = 1.0 - anp.sum(its * after, axis=2)
        left = anp.where(getval(left) > 0, left, 1.0)
        more = mass + anp.log(left) - anp.sum(its * own, axis=2)
        out = its * more[..., None] + _NOTHING * (places < first)
        out = anp.where(live[..., None], out, 0.0)
        return anp.reshape(out, self.ages.shape)


def age_rule(
    lo: npt.NDArray, hi: npt.NDArray, cuts: Any = (), finer: int = 0
) -> AgeRule:
    """The rule for ``int_lo^hi f(s) ds`` (``0 <= lo < hi``, finite), an
    ``f`` in the hazard along a path: the interval split at ``cuts`` (ages,
    ascending: where the path has a kink, its slope a jump), each stretch
    between two of them as finely as ``finer`` says (:data:`SPLITS`), and each
    piece by 15-point Gauss-Legendre: a stretch's first in ``w``, ``s = a +
    (b - a) w^4``, whose ages are close together at its start, where a hazard
    can be steep, and the others in ``s`` itself.

    A stretch and not the interval is what is split, so that every one is
    split further by the next of :data:`SPLITS`. With shares of the interval
    the one after a cut past its middle was the same 15 points in the first
    two, which agreed however wrong they were."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    ends = [np.clip(c, lo, hi) for c in np.asarray(cuts, float).ravel()]
    ends = [lo, *ends, hi]
    shares = (0.0, *_edges(finer))
    edges = [
        start + (end - start) * share
        for start, end in zip(ends, ends[1:])
        for share in shares
    ]
    whole = np.stack([*edges, hi], axis=1)
    a, b = whole[:, :-1], whole[:, 1:]
    n, pieces = a.shape
    nodes = np.tile(GL_U, (pieces, 1))
    logw = np.tile(GL_LOGW + 3 * np.log(GL_NODES), (pieces, 1))
    later = np.arange(pieces) % len(shares) > 0
    nodes[later] = GL_NODES
    logw[later] = GL_LOGW - np.log(4.0)
    width = b - a
    with np.errstate(divide="ignore"):
        logw = np.log(width)[:, :, None] + logw[None]
    ages = a[:, :, None] + width[:, :, None] * nodes[None]
    size = (n, pieces * GL_POINTS)
    return AgeRule(ages.reshape(size), logw.reshape(size), a, b)


@functools.cache
def _edges(finer: int) -> tuple:
    """The inner edges of a stretch split as finely as ``finer`` says
    (:data:`SPLITS`), as shares of it, ascending."""
    k, m = SPLITS[finer]
    halves = 0.5 ** np.arange(1, k + 1)
    even = np.arange(1, 2**m) / 2**m
    before: tuple = ()
    if finer:
        ends = (0.0, *_edges(finer - 1), 1.0)
        middles = [0.5 * (a + b) for a, b in zip(ends, ends[1:])]
        before = (*ends[1:-1], *middles)
    return tuple(sorted({*halves, *(1.0 - halves), *even, *before}))


#: The shape of a Weibull hazard up to which 15 points are within 1e-7, and
#: how finely the integral is split up to each larger one
#: (``PathFunction.finer``), within as much.
SHAPES = ((12.0, 0), (34.0, 1), (200.0, 2), (2000.0, 3), (np.inf, 4))


def split_for(theta: dict) -> int:
    """The split (:data:`SPLITS`) that the largest shape in ``theta`` takes
    by itself, whatever the marker does."""
    shape = float(np.max(np.asarray(theta["beta"], dtype=float)))
    return next(finer for most, finer in SHAPES if not shape > most)


def closer_splits(finer: int) -> range:
    """The splits that one as fine as ``finer`` is to agree with: the next;
    and for one that is split at all, which few likelihoods need, the one
    after it too, as two can agree by chance."""
    return range(finer + 1, min(finer + 2 + (finer > 0), len(SPLITS)))


def age_pieces(path: Any) -> int:
    """How many pieces :func:`age_rule` splits an interval into for
    ``path``."""
    return (len(path.cuts) + 1) * (len(_edges(path.finer)) + 1)


#: The rule over ``(0, 1)``, for its :meth:`AgeRule.shift`.
_UNIT = age_rule(np.zeros(1), np.ones(1))


def lag_rule(
    lo: npt.NDArray, hi: npt.NDArray, lag: Any
) -> tuple[npt.NDArray, npt.NDArray]:
    """The ages ``(N, 2 GL_POINTS)`` and log weights of the rule for
    ``int_lo^hi f(s) ds`` (``0 <= lo < hi``, finite) when the hazard
    follows the marker ``lag`` later (:func:`age_rule`): the interval split
    at ``lag``, where the lagged path has a kink (its slope a jump). A piece
    of no width has weights ``-inf``. ``lag`` may be several ages, ascending
    (``PathFunction.cuts``: the lag, and where a window on the
    accumulated exposure starts to move): the interval is split at each,
    ``GL_POINTS`` ages a piece."""
    rule = age_rule(lo, hi, np.atleast_1d(np.asarray(lag, dtype=float)))
    return rule.ages, rule.logw


def check_lag(lag: Any) -> float:
    """``lag`` as a float, refused unless it is one finite number of 0
    or more."""
    try:
        value = float(lag)
    except (TypeError, ValueError):
        value = np.nan
    if np.ndim(lag) or not np.isfinite(value) or value < 0:
        raise ValueError(
            "'lag' is how long after a reading the hazard follows it (the "
            "hazard at age t follows the marker's path at t - lag, and at "
            "age 0 before the lag), one finite number of 0 or more in the "
            f"lifetimes' unit of time; got {lag!r}."
        )
    return value


class PathFunction:
    """``path(params, x)`` of a path model for autograd: ``params``
    ``(..., p)`` and ``x`` ``(...)`` of one shape, its derivatives the
    path model's Jacobian and, for the second, central differences of
    that. ``terms`` holds what the hazard follows, one ``(link, path,
    function)`` for each of ``links``: the path itself (``"value"``),
    or its :class:`LinkPath`; with a ``lag`` above 0, each of those
    ``lag`` later (:class:`LaggedPath`). With a ``weight`` (``(kind,
    scale)``, :func:`check_weight`) the cumulative link is the
    :class:`WeightedArea`. The readings are always of the path itself
    (``values``).

    ``cuts`` are the ages, ascending, at which what the hazard follows
    has a kink, where the integrals of the hazard over age are split
    (:func:`lag_rule`): the lag, with a window on the accumulated
    exposure the age at which the window stops reaching back to age 0
    (the lag plus its width), and the ages a path of joined pieces
    names as its ``breaks`` (a spline's knots, where its third
    derivative jumps), the lag later.

    ``finer`` is how finely those integrals are split besides
    (:data:`SPLITS`): 0, and as much as it takes where the nodes are placed
    (:func:`settled_nodes`)."""

    #: See above.
    finer: int = 0

    def __init__(
        self,
        path_model: Any,
        links: tuple = ("value",),
        lag: float = 0.0,
        weight: tuple | None = None,
    ) -> None:
        self.model = path_model
        self.values, self.jac = _differentiable(path_model)
        self.links = tuple(links)
        self.lag = float(lag)
        self.weight = weight if "cumulative" in self.links else None
        cuts = [self.lag] if self.lag > 0 else []
        if self.weight is not None and self.weight[0] == "window":
            cuts.append(self.lag + float(self.weight[1]))
        # a path of joined pieces (a spline): its knots, the lag later
        pieces = getattr(path_model, "base", path_model)
        for knot in getattr(pieces, "breaks", ()):
            if knot + self.lag > 0:
                cuts.append(float(knot) + self.lag)
        self.cuts = tuple(sorted(set(cuts)))
        self.terms: list = []
        for link in self.links:
            followed: Any
            if link == "value":
                followed = path_model
            elif link == "cumulative" and self.weight is not None:
                followed = WeightedArea(path_model, self.weight)
            else:
                followed = LinkPath(path_model, link)
            if self.lag > 0:
                followed = LaggedPath(followed, self.lag, link != "value")
                self.terms.append(
                    (link, followed, _differentiable(followed)[0])
                )
            elif link == "value":
                self.terms.append((link, path_model, self.values))
            else:
                self.terms.append(
                    (link, followed, _differentiable(followed)[0])
                )

    def __call__(self, params: Any, x: Any) -> Any:
        return self.values(params, x)


def _differentiable(path_model: Any) -> tuple:
    """``(values, jac)`` of a path model for autograd."""

    @primitive
    def values(params: Any, x: Any) -> Any:
        with np.errstate(all="ignore"):
            return np.asarray(
                path_model.path(x, *np.moveaxis(params, -1, 0)),
                dtype=float,
            )

    @primitive
    def jac(params: Any, x: Any) -> Any:
        return path_jacobian(path_model, x, params)

    def by_parameter(of: Any, params: Any, step: float) -> Any:
        """The central differences of ``of(params)``, of ``step`` of each
        parameter (of 1, for one below it), on a last axis."""
        out = []
        for j in range(params.shape[-1]):
            h = step * np.maximum(np.abs(params[..., j]), 1.0)
            up, down = params.copy(), params.copy()
            up[..., j] += h
            down[..., j] -= h
            change = of(up) - of(down)
            size = h.reshape(h.shape + (1,) * (change.ndim - h.ndim))
            out.append(change / (2 * size))
        return np.stack(out, axis=-1)

    @primitive
    def bend(params: Any, x: Any) -> Any:
        """The path's second derivatives, ``(..., p, p)``."""
        return by_parameter(
            lambda at: path_jacobian(path_model, x, at), params, 1e-5
        )

    def jac_vjp(ans: Any, params: Any, x: Any) -> Any:
        S = bend(params, x)
        return lambda g: anp.sum(g[..., :, None] * S, axis=-2)

    def bend_vjp(ans: Any, params: Any, x: Any) -> Any:
        # (the third, for the line that a coefficient runs off along)
        T = by_parameter(lambda at: bend(at, x), params, 1e-3)
        return lambda g: np.einsum("...kj,...kjl->...l", g, T)

    defvjp(
        values,
        lambda ans, params, x: lambda g: g[..., None] * jac(params, x),
    )
    defvjp(jac, jac_vjp)
    defvjp(bend, bend_vjp)
    # forward mode, which a prediction's confidence bound takes through
    # the path parameters common to all items (their means)
    defjvp(
        values,
        lambda g, ans, params, x: anp.sum(g * jac(params, x), axis=-1),
    )
    return values, jac


class _OneMarker:
    """What the hazard follows of one marker of several, as a path of
    the joint parameter vector: the marker's own (``inner``, a path or
    its :class:`LinkPath`) of its slice of the parameters, less
    ``shift`` (the marker's centre, for its value)."""

    def __init__(self, inner: Any, part: slice, shift: float, P: int):
        self.inner = inner
        self.part = part
        self.shift = float(shift)
        self.P = P
        self.name = getattr(inner, "name", "path")

    def path(self, x: Any, *params: Any) -> Any:
        with np.errstate(all="ignore"):
            out = np.asarray(
                self.inner.path(x, *params[self.part]), dtype=float
            )
        return out - self.shift

    def jacobian(self, x: Any, *params: Any) -> Any:
        x = np.asarray(x, dtype=float)
        own = np.stack(
            [
                np.broadcast_to(np.asarray(v, dtype=float), x.shape)
                for v in params[self.part]
            ],
            axis=-1,
        )
        J = path_jacobian(self.inner, x, own)
        out = np.zeros(x.shape + (self.P,))
        out[..., self.part] = J
        return out


class MarkerPaths:
    """The paths of several markers as the likelihood's ``path``: the
    parameter vector is each marker's path parameters in turn (``parts``
    of the :class:`~._multi.MarkerSet` ``model``), each marker's
    readings are of its own path (:meth:`reading_means`), and ``terms``
    holds what the hazard follows of each, one ``(link, path,
    function)`` for each ``(marker, link)`` of ``links`` (a marker with
    none is read, and not in the hazard), each of the whole vector: a
    marker's value is less its own ``centre`` (the likelihood's centre is
    then 0). ``cuts`` are every marker's, and ``finer`` is as one marker's
    (:class:`PathFunction`)."""

    finer: int = 0

    def __init__(
        self,
        model: Any,
        links: tuple,
        lag: float = 0.0,
        weight: tuple | None = None,
        centres: Any = None,
    ) -> None:
        self.model = model
        from ._multi import lag_of, weight_of

        self.links = tuple(tuple(pair) for pair in links)
        self.lag = lag
        self.weight = weight
        names = list(model.names)
        P = len(model.parameter_names)
        centres = np.zeros(len(names)) if centres is None else centres
        self.centres = np.asarray(centres, dtype=float).reshape(len(names))
        self.parts: list = []
        self.slices: list = list(model.slices)
        cuts: set = set()
        for name, path_model in zip(names, model.models):
            own = tuple(link for marker, link in self.links if marker == name)
            part = PathFunction(
                path_model, own, lag_of(lag, name), weight_of(weight, name)
            )
            self.parts.append(part)
            if own:
                cuts.update(part.cuts)
        self.cuts = tuple(sorted(cuts))
        self.terms: list = []
        for marker, link in self.links:
            k = names.index(marker)
            part, piece = self.parts[k], self.slices[k]
            j = part.links.index(link)
            _, followed, function = part.terms[j]
            shift = self.centres[k] if link == "value" else 0.0
            self.terms.append(
                (
                    link,
                    _OneMarker(followed, piece, shift, P),
                    _sliced(function, piece, shift),
                )
            )

    def reading_means(self, params: Any, arrays: JointArrays) -> Any:
        """Each reading's path value ``(N, K, R)`` at the parameters
        ``(N, K, P)``, each marker's at its own block of columns."""
        out = []
        for k, (part, piece) in enumerate(zip(self.parts, self.slices)):
            cols = arrays.columns(k)
            out.append(_at(part, params[..., piece], arrays.ages[:, cols]))
        return anp.concatenate(out, axis=-1)

    def reading_jacobians(
        self, params: npt.NDArray, arrays: JointArrays
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The paths at the readings ``(N, R)`` and their Jacobian ``(N,
        R, P)`` at the parameters ``(N, P)`` (numbers, for the search for
        each item's mode)."""
        N, R = arrays.ages.shape
        m = np.zeros((N, R))
        J = np.zeros((N, R, params.shape[-1]))
        for k, (part, piece) in enumerate(zip(self.parts, self.slices)):
            cols = arrays.columns(k)
            ages = arrays.ages[:, cols]
            own = np.broadcast_to(
                params[:, None, piece],
                ages.shape + (params[:, piece].shape[-1],),
            )
            m[:, cols] = part.model.path(ages, *np.moveaxis(own, -1, 0))
            J[:, cols, piece] = path_jacobian(part.model, ages, np.array(own))
        return m, J

    def noise(self, sigma: Any, arrays: JointArrays) -> Any:
        """The noise sd of each reading column ``(R,)``."""
        return anp.reshape(sigma, (-1,))[arrays.channel[0]]


def _sliced(function: Any, piece: slice, shift: float) -> Any:
    """``function`` (of one marker's parameters) of the whole vector,
    less ``shift``."""

    def of_all(params: Any, x: Any) -> Any:
        out = function(params[..., piece], x)
        return out - shift if shift else out

    return of_all


def several_markers(path: Any) -> bool:
    """Whether ``path`` is several markers' (:class:`MarkerPaths`)."""
    return isinstance(path, MarkerPaths)


# -- the parameters ---------------------------------------------------------


def scatter(free: Any, mask: npt.NDArray) -> Any:
    """The vector of ``mask``'s length with ``free`` at its ``True``
    entries, in order, and 0 elsewhere (differentiable by autograd)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.all():
        return free
    if not mask.any():
        return anp.zeros(mask.size)
    zero = 0.0 * free[0]
    out, k = [], 0
    for on in mask:
        if on:
            out.append(free[k])
            k += 1
        else:
            out.append(zero)
    return anp.stack(out)


@dataclass
class Layout:
    """The internal parameter vector for a path of ``P`` parameters, of
    which those at ``varying`` vary between items, and ``p`` covariates:
    the path means ``mu`` (at the covariate means), their covariate
    shifts ``Delta`` ``(P, p)`` (the entries of ``shifts``, by rows), the
    log-Cholesky factor of ``D`` (log diagonal, then the lower triangle by
    rows), log ``sigma``, the log Weibull ``alpha`` (at the covariate
    means and the marker's centre) and ``beta``, the hazard's
    coefficients ``gamma`` (the covariates of ``hazard``) and the
    marker's effects ``zeta``, one for each of ``links`` (what of the
    path the hazard follows: its value, slope or cumulative area).
    ``survival`` is the survival part, ``"PH"`` (proportional hazards)
    or ``"AFT"`` (accelerated: the covariates and the links speed up
    the item's ageing); the parameters are the same in both.

    ``shifts`` ``(P, p)`` and ``hazard`` ``(p,)`` say which covariates
    enter which part (default every one in both): an entry that is off is
    held at 0, not estimated.

    ``blocks`` ``(q,)`` labels each varying parameter with its block of
    correlated ones (default one block: every pair correlated). An entry
    of the Cholesky factor between two blocks is held at 0, not
    estimated, so ``D`` is block diagonal: the factor of a matrix that is
    block diagonal, in any order of its rows, is 0 between the blocks
    too, and a factor that is gives such a matrix.

    ``n_causes`` above 1 is competing failure modes (causes): each has a
    hazard of its own, with its own log ``alpha`` and ``beta``, ``gamma``
    and ``zeta``, and the vector holds, after log ``sigma``, each cause's
    own entries in that order and then the entries the causes share, one
    each: ``beta`` where ``shared_beta``, the hazard coefficients of
    ``shared_hazard`` ``(p,)`` and the effects of ``shared_links``
    ``(n_links,)``. ``unpack`` then gives ``alpha`` and ``beta``
    ``(n_causes,)``, ``gamma`` ``(n_causes, p)`` and ``zeta``
    ``(n_causes, n_links)`` (:func:`cause_thetas` gives each cause's).
    With one cause the vector and ``unpack`` are as described above.

    ``n_markers`` above 1 is several markers (:class:`MarkerPaths`): the
    path is their paths' parameters one marker after another, ``links``
    are ``(marker, link)`` pairs, and log ``sigma`` is one entry a marker
    (``unpack`` gives ``sigma`` ``(n_markers,)``); the rest is as
    above.

    ``loaded`` ``(j, place, at, sign)`` holds the items' spread on an
    edge of the valid covariance matrices: the path parameter ``j`` (by
    place in the path, not in ``varying``) varies between items as an
    exact multiple ``lam`` of the varying one at ``place`` (of
    ``varying``), about their means, ``theta_j = mean_j + lam (theta_v -
    mean_v)``: a correlation of ``sign`` (+-1) between the two. ``lam``
    is one entry of the vector after the spread's (``unpack`` gives it as
    ``"lam"``); ``at`` is ``j``'s place among the varying parameters of
    the model with ``j`` varying freely (:attr:`full_varying`), whose
    order the reported parameters keep. ``None``: no such parameter."""

    P: int
    p: int
    varying: tuple
    shifts: Any = None
    hazard: Any = None
    links: tuple = ("value",)
    survival: str = "PH"
    blocks: Any = None
    n_causes: int = 1
    shared_beta: bool = False
    shared_hazard: Any = None
    shared_links: Any = None
    n_markers: int = 1
    loaded: Any = None

    def __post_init__(self) -> None:
        self.links = tuple(self.links)
        if self.loaded is not None:
            j, place, at, sign = self.loaded
            self.loaded = (int(j), int(place), int(at), float(sign))
        self.shifts = (
            np.ones((self.P, self.p), dtype=bool)
            if self.shifts is None
            else np.asarray(self.shifts, dtype=bool).reshape(self.P, self.p)
        )
        self.hazard = (
            np.ones(self.p, dtype=bool)
            if self.hazard is None
            else np.asarray(self.hazard, dtype=bool).reshape(self.p)
        )
        self.blocks = (
            (0,) * len(self.varying)
            if self.blocks is None
            else tuple(int(b) for b in self.blocks)
        )
        self.shared_hazard = (
            np.zeros(self.p, dtype=bool)
            if self.shared_hazard is None
            else np.asarray(self.shared_hazard, dtype=bool).reshape(self.p)
        ) & self.hazard
        self.shared_links = (
            np.zeros(len(self.links), dtype=bool)
            if self.shared_links is None
            else np.asarray(self.shared_links, dtype=bool).reshape(
                len(self.links)
            )
        )

    @property
    def q(self) -> int:
        return len(self.varying)

    @property
    def correlated(self) -> npt.NDArray:
        """``(q, q)``: whether two varying parameters are in one block
        (their correlation estimated, else held at 0)."""
        labels = np.asarray(self.blocks, dtype=int)
        return labels[:, None] == labels[None, :]

    @property
    def lower(self) -> list[tuple[int, int]]:
        """``(row, column)`` of each estimated entry below the diagonal
        of the Cholesky factor (and of each correlation), by rows."""
        same = self.correlated
        return [(r, c) for r in range(self.q) for c in range(r) if same[r, c]]

    @property
    def n_spread(self) -> int:
        """The number of estimated spread parameters: ``q`` sds and the
        correlations within the blocks (and ``lam``, :attr:`loaded`)."""
        return self.q + len(self.lower) + self.n_loaded

    @property
    def n_loaded(self) -> int:
        return 0 if self.loaded is None else 1

    @property
    def full_varying(self) -> tuple:
        """The varying parameters (by place in the path) with the one
        :attr:`loaded` among them where it is, as the model with it
        varying freely has them."""
        if self.loaded is None:
            return tuple(self.varying)
        j, _, at, _ = self.loaded
        out = list(self.varying)
        out.insert(at, j)
        return tuple(out)

    @property
    def full_blocks(self) -> tuple:
        """:attr:`blocks` of :attr:`full_varying`: the parameter
        :attr:`loaded` in the block of the one it is a multiple of."""
        if self.loaded is None:
            return tuple(self.blocks)
        _, place, at, _ = self.loaded
        out = list(self.blocks)
        out.insert(at, self.blocks[place])
        return tuple(out)

    @property
    def common(self) -> tuple:
        return tuple(j for j in range(self.P) if j not in self.varying)

    @property
    def n_shifts(self) -> int:
        return int(self.shifts.sum())

    @property
    def n_hazard(self) -> int:
        return int(self.hazard.sum())

    @property
    def n_links(self) -> int:
        return len(self.links)

    @property
    def n_survival(self) -> int:
        """The number of estimated parameters of the survival part: the
        Weibull ``alpha`` and ``beta``, the hazard's coefficients and
        the effects, of every cause (one each where shared)."""
        if self.n_causes == 1:
            return 2 + self.n_hazard + self.n_links
        return int(self.cause_slots.max()) + 1

    @property
    def cause_slots(self) -> npt.NDArray:
        """``(n_causes, 2 + n_hazard + n_links)``: where in the survival
        part of the vector each cause's log ``alpha``, log ``beta``,
        estimated hazard coefficients and effects are: its own entries,
        cause by cause, then the shared ones."""
        shared = np.concatenate(
            [
                [False, self.shared_beta],
                self.shared_hazard[self.hazard],
                self.shared_links,
            ]
        ).astype(bool)
        own = int((~shared).sum())
        slots = np.zeros((self.n_causes, shared.size), dtype=int)
        for k in range(self.n_causes):
            slots[k, ~shared] = k * own + np.arange(own)
            slots[k, shared] = self.n_causes * own + np.arange(shared.sum())
        return slots

    @property
    def size(self) -> int:
        return (
            self.P
            + self.n_shifts
            + self.n_spread
            + self.n_markers
            + self.n_survival
        )

    def shift_positions(self) -> list[tuple[int, int, int]]:
        """``(position in u, path parameter, covariate column)`` of each
        estimated shift."""
        rows, cols = np.nonzero(self.shifts)
        return [
            (self.P + k, int(j), int(c))
            for k, (j, c) in enumerate(zip(rows, cols))
        ]

    def hazard_positions(self) -> list[tuple[int, int]]:
        """``(position in u, covariate column)`` of each estimated
        hazard coefficient."""
        start = self.P + self.n_shifts + self.n_spread + self.n_markers + 2
        cols = np.flatnonzero(self.hazard)
        return [(start + k, int(c)) for k, c in enumerate(cols)]

    def _delta(self, free: Any) -> Any:
        """``Delta`` ``(P, p)`` with the estimated entries ``free`` and 0
        elsewhere."""
        P, p = self.P, self.p
        if self.shifts.all():
            return anp.reshape(free, (P, p))
        if p == 0 or not self.shifts.any():
            return anp.zeros((P, p))
        rows, k = [], 0
        for j in range(P):
            n = int(self.shifts[j].sum())
            rows.append(scatter(free[k : k + n], self.shifts[j]))
            k += n
        return anp.stack(rows)

    def _gamma(self, free: Any) -> Any:
        """``gamma`` ``(p,)`` with the estimated entries ``free`` and 0
        elsewhere."""
        return scatter(free, self.hazard)

    def unpack(self, u: Any) -> dict:
        P, q = self.P, self.q
        n_shifts, n_hazard = self.n_shifts, self.n_hazard
        i = 0
        mu = u[i : i + P]
        i += P
        Delta = self._delta(u[i : i + n_shifts])
        i += n_shifts
        diag = anp.exp(u[i : i + q])
        i += q
        n_lower = len(self.lower)
        lower = u[i : i + n_lower]
        i += n_lower
        lam = u[i] if self.loaded is not None else None
        i += self.n_loaded
        same = self.correlated
        rows = []
        k = 0
        for r in range(q):
            row = []
            for col in range(q):
                if col < r and same[r, col]:
                    row.append(lower[k])
                    k += 1
                elif col < r:
                    row.append(0.0 * diag[r])
                elif col == r:
                    row.append(diag[r])
                else:
                    row.append(0.0 * diag[r])
            rows.append(anp.stack(row))
        L = anp.stack(rows) if q else anp.zeros((0, 0))
        sigma = (
            anp.exp(u[i])
            if self.n_markers == 1
            else anp.exp(u[i : i + self.n_markers])
        )
        # the survival part starts after the noise
        i += self.n_markers - 1
        loaded = {} if lam is None else {"lam": lam}
        if self.n_causes > 1:
            slots = self.cause_slots
            block = u[i + 1 : i + 1 + self.n_survival]
            each = [block[slots[c]] for c in range(self.n_causes)]
            return {
                **loaded,
                "mu": mu,
                "Delta": Delta,
                "L": L,
                "sigma": sigma,
                "log_alpha": anp.stack([v[0] for v in each]),
                "beta": anp.exp(anp.stack([v[1] for v in each])),
                "gamma": anp.stack(
                    [self._gamma(v[2 : 2 + n_hazard]) for v in each]
                ),
                "zeta": anp.stack([v[2 + n_hazard :] for v in each]),
            }
        return {
            **loaded,
            "mu": mu,
            "Delta": Delta,
            "L": L,
            "sigma": sigma,
            "log_alpha": u[i + 1],
            "beta": anp.exp(u[i + 2]),
            "gamma": self._gamma(u[i + 3 : i + 3 + n_hazard]),
            "zeta": u[i + 3 + n_hazard : i + 3 + n_hazard + self.n_links],
        }

    def pack(self, theta: dict) -> npt.NDArray:
        L = np.asarray(theta["L"], dtype=float)
        q = self.q
        lower = [L[r, c] for r, c in self.lower]
        if self.loaded is not None:
            lower.append(float(theta["lam"]))
        Delta = np.asarray(theta["Delta"], dtype=float).reshape(self.P, self.p)
        if self.n_causes > 1:
            C = self.n_causes
            each = np.column_stack(
                [
                    np.asarray(theta["log_alpha"], dtype=float),
                    np.log(np.asarray(theta["beta"], dtype=float)),
                    np.asarray(theta["gamma"], dtype=float).reshape(C, self.p)[
                        :, self.hazard
                    ],
                    np.asarray(theta["zeta"], dtype=float).reshape(
                        C, self.n_links
                    ),
                ]
            )
            # a shared entry is its mean over the causes (equal in a
            # theta that unpack gave)
            slots = self.cause_slots
            block = np.zeros(self.n_survival)
            np.add.at(block, slots.ravel(), each.ravel())
            block /= np.bincount(slots.ravel(), minlength=block.size)
            return np.concatenate(
                [
                    np.asarray(theta["mu"], dtype=float),
                    Delta[self.shifts],
                    np.log(np.diag(L)) if q else np.zeros(0),
                    np.asarray(lower, dtype=float),
                    np.log(np.atleast_1d(np.asarray(theta["sigma"], float))),
                    block,
                ]
            )
        gamma = np.atleast_1d(np.asarray(theta["gamma"], dtype=float))
        return np.concatenate(
            [
                np.asarray(theta["mu"], dtype=float),
                Delta[self.shifts],
                np.log(np.diag(L)) if q else np.zeros(0),
                np.asarray(lower, dtype=float),
                np.log(np.atleast_1d(np.asarray(theta["sigma"], float))),
                [theta["log_alpha"], np.log(theta["beta"])],
                gamma.reshape(self.p)[self.hazard],
                np.asarray(theta["zeta"], dtype=float).reshape(self.n_links),
            ]
        )


def cause_thetas(theta: dict, layout: Layout) -> list[dict]:
    """``theta`` for each cause's hazard: itself with that cause's
    ``log_alpha``, ``beta``, ``gamma`` and ``zeta`` (the one ``theta``
    where the layout has one cause)."""
    if layout.n_causes == 1:
        return [theta]
    return [
        dict(
            theta,
            log_alpha=theta["log_alpha"][k],
            beta=theta["beta"][k],
            gamma=theta["gamma"][k],
            zeta=theta["zeta"][k],
        )
        for k in range(layout.n_causes)
    ]


# -- the data --------------------------------------------------------------


@dataclass
class JointArrays:
    """The items: counts ``w``, the age ``T`` each left observation (the
    lower end of an interval, 0 for a left censored item observed from
    0), the event flag ``d``, the upper end ``U`` of an interval (``inf``
    where the item has none), the entry age ``L`` (0 for an item observed
    from 0) and the right truncation ``Rt`` (``inf`` for none), the
    centred covariates ``Z`` ``(N, p)``, and the readings padded to ``(N,
    R)``: ``ages``, ``values`` and their ``mask``. ``e`` is the cause of
    each item's failure, its index among the model's causes (competing
    failure modes), and -1 where the item has not failed or its failure
    is of any cause (every item's in a model of one cause).

    ``channel`` ``(N, R)`` is the marker each reading column is of (0
    throughout for one marker). With several markers the columns are in
    blocks, a marker's readings in its own block (padded with its first
    reading's age), the blocks in the markers' order and the same in
    every row, so each marker's path is evaluated only at its own
    readings (:meth:`columns`).

    ``within`` ``(N, R)`` marks the readings known as a range, ``low`` and
    ``high`` its ends (:mod:`._ranges`); ``mask`` marks the others, whose
    value is known."""

    w: npt.NDArray
    T: npt.NDArray
    d: npt.NDArray
    L: npt.NDArray
    Z: npt.NDArray
    ages: npt.NDArray
    values: npt.NDArray
    mask: npt.NDArray
    U: npt.NDArray
    Rt: npt.NDArray
    e: Any = None
    channel: Any = None
    within: Any = None
    low: Any = None
    high: Any = None

    def __post_init__(self) -> None:
        if self.within is None:
            shape = np.shape(self.mask)
            self.within = np.broadcast_to(False, shape)
            self.low = self.high = np.broadcast_to(0.0, shape)
        if self.e is None:
            self.e = np.full(len(self.w), -1, dtype=int)
        if self.channel is None:
            self.channel = np.zeros(np.shape(self.mask), dtype=int)

    def columns(self, k: int) -> npt.NDArray:
        """The reading columns of marker ``k`` (a block)."""
        row = self.channel[0] if len(self.channel) else np.zeros(0, int)
        return np.flatnonzero(row == k)

    @classmethod
    def build(
        cls,
        w: Any,
        T: Any,
        d: Any,
        L: Any,
        Z: Any,
        ages: list,
        values: list,
        U: Any = None,
        Rt: Any = None,
        e: Any = None,
        channels: Any = None,
        n_markers: int = 1,
    ) -> JointArrays:
        """With ``channels`` (several markers), ``ages`` and ``values``
        hold each item's readings of every marker and ``channels`` the
        marker of each (``0`` to ``n_markers - 1``). An item's ``values`` are
        ``(R, 2)``, its readings' ends, where one of them is a range
        (:func:`~surpyval.utils.reading.as_array`)."""
        N = len(ages)
        ends = [limits(np.asarray(v, dtype=float)) for v in values]
        ranged = any(np.any(low < high) for low, high in ends)
        if ranged:
            # (the ends in the values' place, and then the readings)
            low, high = (
                cls.build(
                    *(w, T, d, L, Z, ages),
                    [end[k] for end in ends],
                    channels=channels,
                    n_markers=n_markers,
                )
                for k in (0, 1)
            )
            within = low.mask & (low.values < high.values)
            values = [np.where(a < b, 0.0, a) for a, b in ends]
        else:
            values = [low for low, _ in ends]
        if channels is not None:
            A, V, M, C = _marker_blocks(ages, values, channels, n_markers, T)
        else:
            R = max([len(a) for a in ages] + [1])
            A = np.zeros((N, R))
            V = np.zeros((N, R))
            M = np.zeros((N, R), dtype=bool)
            C = np.zeros((N, R), dtype=int)
            for i, (a, v) in enumerate(zip(ages, values)):
                A[i, : len(a)] = a
                V[i, : len(v)] = v
                M[i, : len(a)] = True
            # padded ages repeat the first (or 0), so the path is defined
            # there
            for i in range(N):
                if len(ages[i]):
                    A[i, len(ages[i]) :] = ages[i][0]
                else:
                    A[i, :] = max(float(np.asarray(T, dtype=float)[i]), 1e-12)
        extra = {}
        if ranged:
            M = M & ~within
            extra = {"within": within, "low": low.values, "high": high.values}
        return cls(
            w=np.asarray(w, dtype=float),
            T=np.asarray(T, dtype=float),
            d=np.asarray(d, dtype=float),
            L=np.asarray(L, dtype=float),
            Z=np.asarray(Z, dtype=float).reshape(N, -1),
            ages=A,
            values=V,
            mask=M,
            U=(
                np.full(N, np.inf)
                if U is None
                else np.asarray(U, dtype=float).reshape(N)
            ),
            Rt=(
                np.full(N, np.inf)
                if Rt is None
                else np.asarray(Rt, dtype=float).reshape(N)
            ),
            e=(
                np.full(N, -1, dtype=int)
                if e is None
                else np.asarray(e, dtype=int).reshape(N)
            ),
            channel=C,
            **extra,
        )

    def of_any_cause(self) -> JointArrays:
        """The items with no cause given (``e`` -1): for a term that is
        of failing by any cause, such as a truncated item's probability
        of being in the data."""
        fields = {k: getattr(self, k) for k in self.__dataclass_fields__}
        fields["e"] = np.full(len(self.w), -1, dtype=int)
        return JointArrays(**fields)

    def take(self, index: Any) -> JointArrays:
        """The items ``index``."""
        return JointArrays(
            **{k: getattr(self, k)[index] for k in self.__dataclass_fields__}
        )

    @property
    def n_read(self) -> npt.NDArray:
        """Each item's readings whose value is known."""
        return self.mask.sum(axis=1).astype(float)

    @property
    def ranged(self) -> npt.NDArray:
        """The items with a reading known as a range."""
        return self.within.any(axis=1)

    @property
    def truncated(self) -> npt.NDArray:
        """The items in the data because they reached an age (left
        truncated) or failed by one (right truncated)."""
        return (self.L > 0) | np.isfinite(self.Rt)


def _marker_blocks(
    ages: list, values: list, channels: list, n_markers: int, T: Any
) -> tuple:
    """The padded ``(ages, values, mask, channel)`` of several markers'
    readings: a block of columns a marker, as wide as the most readings
    of it an item has (at least 1), each item's readings of it in age
    order there and padded with the first of them (with ``T``, as one
    marker's, where the item has none of it)."""
    N = len(ages)
    T = np.asarray(T, dtype=float)
    split = []
    for a, v, ch in zip(ages, values, channels):
        a = np.asarray(a, dtype=float)
        v = np.asarray(v, dtype=float)
        ch = np.asarray(ch, dtype=int)
        mine = []
        for k in range(n_markers):
            on = ch == k
            order = np.argsort(a[on], kind="stable")
            mine.append((a[on][order], v[on][order]))
        split.append(mine)
    widths = [
        max([len(item[k][0]) for item in split] + [1])
        for k in range(n_markers)
    ]
    R = int(sum(widths))
    A = np.zeros((N, R))
    V = np.zeros((N, R))
    M = np.zeros((N, R), dtype=bool)
    C = np.repeat(
        np.repeat(np.arange(n_markers), widths)[None, :], N, axis=0
    ).astype(int)
    for i, item in enumerate(split):
        start = 0
        for k, (a, v) in enumerate(item):
            width = widths[k]
            if len(a):
                A[i, start : start + width] = a[0]
                A[i, start : start + len(a)] = a
                V[i, start : start + len(v)] = v
                M[i, start : start + len(a)] = True
            else:
                A[i, start : start + width] = max(float(T[i]), 1e-12)
            start += width
    return A, V, M, C


# -- the integrand ---------------------------------------------------------


def _path_params(theta: dict, layout: Layout, Z: Any, nodes: Any) -> Any:
    """Each item's full path parameters at the nodes ``(N, K, q)`` of its
    varying ones: ``(N, K, P)``, the common ones its mean."""
    means = theta["mu"][None, :] + anp.dot(Z, anp.transpose(theta["Delta"]))
    N, K = nodes.shape[0], nodes.shape[1]
    loaded = layout.loaded
    cols = []
    for j in range(layout.P):
        if j in layout.varying:
            cols.append(nodes[..., layout.varying.index(j)])
        elif loaded is not None and j == loaded[0]:
            # a multiple of a varying one's departure from its mean
            v = layout.varying[loaded[1]]
            cols.append(
                means[:, j : j + 1]
                + theta["lam"] * (nodes[..., loaded[1]] - means[:, v : v + 1])
            )
        else:
            cols.append(anp.broadcast_to(means[:, j : j + 1], (N, K)))
    return anp.stack(cols, axis=-1)


def varying_jacobian(J: Any, layout: Layout, theta: dict) -> Any:
    """The Jacobian in the varying parameters from ``J`` ``(..., P)``,
    the one in every path parameter: its columns of the varying ones,
    and, where a parameter is a multiple of one of them
    (:attr:`Layout.loaded`), that parameter's column times the
    multiple added to that one's."""
    out = np.array(np.asarray(J)[..., list(layout.varying)])
    if layout.loaded is not None:
        j, place, _, _ = layout.loaded
        out[..., place] += float(theta["lam"]) * np.asarray(J)[..., j]
    return out


def _at(path: Any, params: Any, ages: npt.NDArray) -> Any:
    """``path`` at ``ages`` ``(N, A)`` for parameters ``(N, K, P)``:
    ``(N, K, A)``."""
    N, K, P = params.shape
    A = ages.shape[1]
    full = anp.broadcast_to(params[:, :, None, :], (N, K, A, P))
    x = np.broadcast_to(ages[:, None, :], (N, K, A))
    return path(full, x)


def predictor(
    theta: dict, path: PathFunction, params: Any, ages: npt.NDArray, c: float
) -> Any:
    """The marker's part of the log hazard at ``ages`` ``(N, A)`` for
    parameters ``(N, K, P)``, ``(N, K, A)``: each of the path's links
    times its effect, the value relative to the centre ``c``."""
    zeta = anp.reshape(theta["zeta"], (-1,))
    out: Any = 0.0
    for k, (link, _, function) in enumerate(path.terms):
        followed = _at(function, params, ages)
        if link == "value":
            followed = followed - c
        out = out + zeta[k] * followed
    return out


def log_prior(theta: dict, layout: Layout, Z: Any, nodes: Any) -> Any:
    """``log phi(theta_V; mu_V + Delta_V z, D)`` at the nodes. ``D`` is
    block diagonal where the layout has blocks (``Layout.blocks``): the
    Cholesky factor's entries between them, held at 0, are left out of
    the substitution."""
    q = layout.q
    if q == 0:
        return anp.zeros(nodes.shape[:2])
    V = list(layout.varying)
    mean = theta["mu"][V][None, :] + anp.dot(
        Z, anp.transpose(theta["Delta"][V])
    )
    diff = nodes - mean[:, None, :]
    L = theta["L"]
    same = layout.correlated
    # forward substitution: L x = diff
    xs: list = []
    for r in range(q):
        acc = diff[..., r]
        for c in range(r):
            if same[r, c]:
                acc = acc - L[r, c] * xs[c]
        xs.append(acc / L[r, r])
    quad = sum(x_**2 for x_ in xs)
    log_det = anp.sum(anp.log(anp.stack([L[r, r] for r in range(q)])))
    return -0.5 * q * np.log(2 * np.pi) - log_det - 0.5 * quad


def log_readings(
    theta: dict, path: Any, params: Any, arrays: JointArrays
) -> Any:
    """``log p(y_i | theta)`` at the nodes ``(N, K)``."""
    if several_markers(path):
        m = path.reading_means(params, arrays)
        r = arrays.values[:, None, :] - m
        s2 = path.noise(theta["sigma"], arrays) ** 2
        each = -0.5 * anp.log(2 * np.pi * s2) - r**2 / (2 * s2)
        out = anp.sum(anp.where(arrays.mask[:, None, :], each, 0.0), axis=-1)
        if arrays.within.any():
            out = out + log_chance(m, anp.sqrt(s2), arrays)
        return out
    m = _at(path, params, arrays.ages)
    r = arrays.values[:, None, :] - m
    ss = anp.sum(anp.where(arrays.mask[:, None, :], r**2, 0.0), axis=-1)
    s2 = theta["sigma"] ** 2
    n = arrays.n_read[:, None]
    out = -0.5 * n * anp.log(2 * np.pi * s2) - ss / (2 * s2)
    if arrays.within.any():
        out = out + log_chance(m, theta["sigma"], arrays)
    return out


def log_cumhaz(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    t: npt.NDArray,
    centre: float,
) -> Any:
    """``log H(t_i | theta)`` at the nodes ``(N, K)`` (``-inf`` where
    ``t_i`` is 0)."""
    positive = t > 0
    safe = np.where(positive, t, 1.0)
    if path.cuts or path.finer:
        # from age 0, split at the lag (and a window's start)
        out = log_cumhaz_between(
            theta, path, params, arrays, np.zeros(safe.size), safe, centre
        )
        return anp.where(positive[:, None], out, -anp.inf)
    eta = predictor(theta, path, params, safe[:, None] * GL_U[None, :], centre)
    beta = theta["beta"]
    inner = logsumexp(
        GL_LOGW + (4 * beta - 1) * np.log(GL_NODES) + _UNIT.shift(beta) + eta,
        axis=-1,
    )
    lin = anp.dot(arrays.Z, theta["gamma"])
    base = lin + beta * (anp.log(safe) - theta["log_alpha"])
    out = base[:, None] + anp.log(beta) + inner
    return anp.where(positive[:, None], out, -anp.inf)


def _between(lo: npt.NDArray, hi: npt.NDArray) -> tuple:
    """``(rows, lo, hi)``: the rows with a finite ``hi`` above ``lo``,
    and ``lo`` and ``hi`` made safe (``0`` and ``1``) elsewhere."""
    rows = np.isfinite(hi) & (hi > lo)
    return rows, np.where(rows, lo, 0.0), np.where(rows, hi, 1.0)


#: The log of the share of a cumulative hazard's largest term below which an
#: age counts for nothing in a double, and the split (:data:`SPLITS`) from
#: which there are enough ages to look for those that do.
_NO_SHARE = -45.0
_MANY_AGES = 3


def _plain(x: Any) -> npt.NDArray:
    """``x`` without autograd's boxes, however many there are."""
    while isbox(x):
        x = x._value
    return np.asarray(x, dtype=float)


def _that_count(terms: npt.NDArray) -> npt.NDArray | None:
    """Which of its ages count in each row's cumulative hazard, whose terms
    have the logs ``terms`` ``(N, K, A)`` at the nodes: ``(N, B)``, as many
    for each as the row with the most needs, or ``None`` where that is most
    of them. A steep hazard is split finely for the little of an item's life
    that has all of its mass, wherever that is."""
    share = terms - np.max(terms, axis=2, keepdims=True)
    share = np.max(np.where(np.isnan(share), 0.0, share), axis=1)
    most = int(np.max(np.sum(share > _NO_SHARE, axis=1)))
    if most > 0.7 * share.shape[1]:
        return None
    return np.sort(np.argsort(-share, axis=1, kind="stable")[:, :most], axis=1)


def log_cumhaz_between(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    lo: npt.NDArray,
    hi: npt.NDArray,
    centre: float,
) -> Any:
    """``log (H(hi_i | theta) - H(lo_i | theta))`` at the nodes ``(N,
    K)``, for ``0 <= lo < hi`` (finite): the hazard integrated over
    ``(lo, hi]`` directly, with ``s = lo + (hi - lo) w^4``, by the same
    15-point Gauss-Legendre in ``w`` (with ``lo = 0`` this is the
    cumulative hazard's own rule), so a narrow interval late in life
    loses no precision to a difference of two cumulative hazards. With
    a lag (or a window on the accumulated exposure), split at
    ``path.cuts`` (:func:`lag_rule`). Its derivatives are taken at the ages
    that count for anything (:func:`_that_count`)."""
    rule = age_rule(lo, hi, path.cuts, path.finer)
    s = rule.ages
    log_alpha, beta = theta["log_alpha"], theta["beta"]
    logw = rule.logw + rule.shift(beta)
    traced = any(isbox(v) for v in (beta, theta["zeta"], params))
    if traced and path.finer >= _MANY_AGES:
        plain = {k: _plain(v) for k, v in theta.items()}
        with np.errstate(all="ignore"):
            eta = np.asarray(predictor(plain, path, _plain(params), s, centre))
            of_age = _plain(logw) + (plain["beta"] - 1) * np.log(s)
            count = _that_count(of_age[:, None, :] + eta)
        if count is not None:
            rows = np.arange(len(s))[:, None]
            s = s[rows, count]
            logw = anp.broadcast_to(logw, rule.ages.shape)[rows, count]
    eta = predictor(theta, path, params, s, centre)
    lin = anp.dot(arrays.Z, theta["gamma"])
    log_h = (
        anp.log(beta)
        - log_alpha
        + (beta - 1) * (np.log(s)[:, None, :] - log_alpha)
        + lin[:, None, None]
        + eta
    )
    return logsumexp(logw[:, None, :] + log_h, axis=-1)


def log_fails_between(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    lo: npt.NDArray,
    hi: npt.NDArray,
    centre: float,
) -> Any:
    """``log (1 - S(hi | theta) / S(lo | theta))`` at the nodes ``(N,
    K)``: the probability of failing in ``(lo, hi]`` having reached
    ``lo``, so that with ``S(lo)`` it is ``S(lo) - S(hi)``; 0 for a row
    whose ``hi`` is ``inf`` (no upper end)."""
    rows, lo_s, hi_s = _between(lo, hi)
    if not rows.any():
        return anp.zeros(params.shape[:2])
    log_H = log_cumhaz_between(theta, path, params, arrays, lo_s, hi_s, centre)
    return anp.where(rows[:, None], log1mexp(log_H), 0.0)


#: ``log1mexp`` takes its series below ``H = 0.05``, and holds ``H`` at
#: 50 above (where ``1 - exp(-H)`` is 1 to 22 digits).
_SERIES_CUT = float(np.log(0.05))
_FLAT_CUT = float(np.log(50.0))


def log1mexp(log_H: Any) -> Any:
    """``log(1 - exp(-H))`` of ``H = exp(log_H)``, accurate and with a
    finite derivative everywhere: for a small ``H`` by the series of
    ``(1 - exp(-H)) / H``, which keeps an interval's probability right
    when it is tiny, and held flat for a large one."""
    small_x = anp.minimum(log_H, _SERIES_CUT)
    h = anp.exp(small_x)
    small = small_x + anp.log1p(-h / 2 + h**2 / 6 - h**3 / 24 + h**4 / 120)
    big_x = anp.minimum(anp.maximum(log_H, _SERIES_CUT), _FLAT_CUT)
    big = anp.log(-anp.expm1(-anp.exp(big_x)))
    return anp.where(log_H < _SERIES_CUT, small, big)


def log_event(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    centre: float,
) -> Any:
    """``log h(T_i | theta)`` at the nodes (at age 1 where ``T_i`` is 0,
    a left censored item's, which has no event there)."""
    T = np.where(arrays.T > 0, arrays.T, 1.0)
    eta = predictor(theta, path, params, T[:, None], centre)[..., 0]
    log_alpha, beta = theta["log_alpha"], theta["beta"]
    lin = anp.dot(arrays.Z, theta["gamma"])
    base = (
        anp.log(beta) - log_alpha + (beta - 1) * (anp.log(T) - log_alpha) + lin
    )
    return base[:, None] + eta


# -- competing failure modes (causes) ---------------------------------------
#
# With several causes each has a hazard of its own (its own Weibull
# baseline, coefficients and effects; :func:`cause_thetas`), and an
# item's lifetime term is
#
#     prod_k h_k(T)^(d_k) exp(-sum_k H_k(T)):
#
# the hazard of the cause it failed by and the survival of every cause.
# An item found failed by cause k in ``(l, u]`` has, in place of the
# hazard, ``int_l^u h_k(s) exp(-(H(s) - H(l))) ds`` with ``H`` the sum of
# the causes' cumulative hazards: the cause's hazard and the survival of
# all of them to each age of the interval, which does not factor by
# cause. An accelerated model's causes each have an effective age of
# their own (:mod:`._aft_causes`); the terms are the same.


def log_hazard(
    theta: dict,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    s: npt.NDArray,
    centre: float,
) -> Any:
    """``log h(s | theta)`` at the ages ``s`` ``(N, A)`` (each above 0)
    and the nodes: ``(N, K, A)``."""
    eta = predictor(theta, path, params, s, centre)
    log_alpha, beta = theta["log_alpha"], theta["beta"]
    lin = anp.dot(arrays.Z, theta["gamma"])
    return (
        anp.log(beta)
        - log_alpha
        + (beta - 1) * (np.log(s)[:, None, :] - log_alpha)
        + lin[:, None, None]
        + eta
    )


def log_event_of(
    thetas: list,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    c: Any,
    event: Any = log_event,
) -> Any:
    """The log of each item's hazard at its age ``T``, at the nodes
    ``(N, K)``: its cause's, and for an item with no cause (``e`` -1) the
    sum of the causes' (the hazard of failing at all). ``event``: the log
    of one cause's hazard at each item's age (:func:`lifetime_functions`)."""
    each = [event(th, path, params, arrays, c) for th in thetas]
    out = logsumexp(anp.stack(each), axis=0)
    for k, log_h in enumerate(each):
        out = anp.where((arrays.e == k)[:, None], log_h, out)
    return out


#: The log of what adds up over no time, for :func:`_running`: finite, so that
#: its derivatives are 0 and not ``nan``.
_NONE = -1e6


def _running(log_parts: Any) -> Any:
    """The log of the running sums of ``exp(log_parts)`` ``(n, A, K)`` along
    its ages: each age's part added to that of the one before, then the pairs
    to the pairs before, and so on, in logs, so that none is lost beside a
    later one."""
    n, A, K = log_parts.shape
    back = 1
    while back < A:
        before = anp.concatenate(
            [np.full((n, back, K), _NONE), log_parts[:, :-back]], axis=1
        )
        log_parts = anp.logaddexp(log_parts, before)
        back *= 2
    return log_parts


def _failing_ages(
    thetas: list,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    a: npt.NDArray,
    b: npt.NDArray,
    centre: float,
    survival: str = "PH",
) -> tuple[AgeRule, npt.NDArray, Any, list]:
    """The rule for a failure in ``(a, b]``, the cumulative hazard's over the
    interval (:func:`age_rule`), its log weights ``(N, A)``, and the hazard
    of every cause together from ``a`` to each of its ages at the nodes,
    ``(N, K, A)``, and the log of each cause's hazard there.

    Where the interval is split, the hazard up to each age is the running
    sum of the hazard between one age and the next, 15 points each, so that
    the work is in proportion to the number of ages (up to 240) and not to
    its square. Where it is not, each is from ``a``: that is the same work,
    and nothing to add up."""
    if survival == "AFT":
        from ._aft_causes import failing_ages

        return failing_ages(thetas, path, params, arrays, a, b, centre)
    rule = age_rule(a, b, path.cuts, path.finer)
    s, logw = rule.ages, rule.logw
    n, A = s.shape
    K = params.shape[1]
    split = A > GL_POINTS
    # the stretch up to each age of every row's rule as a row of its own
    again = np.repeat(np.arange(n), A)
    inner = arrays.take(again)
    inner_params = params[again]
    before = a[again]
    if split:
        before = np.concatenate([a[:, None], s[:, :-1]], axis=1).ravel()
    # (none before the first age of a piece of no width: a cut at an end)
    some = s.ravel() > before
    ends = np.where(some, s.ravel(), before + 1.0)
    whole = copy.copy(path)
    whole.finer = 0
    live = s > a[:, None]
    H_to: Any = 0.0
    for th in thetas:
        part = log_cumhaz_between(
            th, whole, inner_params, inner, before, ends, centre
        )
        part = anp.reshape(anp.where(some[:, None], part, _NONE), (n, A, K))
        H_to = H_to + anp.exp(_running(part) if split else part)
    H_to = anp.transpose(H_to, (0, 2, 1))
    with np.errstate(divide="ignore"):
        logw = np.where(live, logw, -np.inf)
    log_h = [log_hazard(th, path, params, arrays, s, centre) for th in thetas]
    return rule, logw, H_to, log_h


def log_each_cause_fails_between(
    thetas: list,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    lo: npt.NDArray,
    hi: npt.NDArray,
    centre: float,
    survival: str = "PH",
) -> Any:
    """:func:`log_cause_fails_between` for every cause at once, whatever the
    items' own, ``(n_causes, N, K)``: the cumulative hazards, nearly all the
    work, are the same for each. ``-inf`` for a row whose ``hi`` is not
    above its ``lo``."""
    rows = np.flatnonzero(hi > lo)
    if not rows.size:
        return np.full((len(thetas), *params.shape[:2]), -np.inf)
    sub, sub_params = arrays.take(rows), params[rows]
    rule, logw, H_to, log_h = _failing_ages(
        thetas, path, sub_params, sub, lo[rows], hi[rows], centre, survival
    )
    found = anp.stack(
        [
            logsumexp(
                (logw + rule.shift(th["beta"], alive=True))[:, None, :]
                + own
                - H_to,
                axis=-1,
            )
            for th, own in zip(thetas, log_h)
        ]
    )
    if rows.size == len(lo):
        return found
    place = np.zeros(len(lo), dtype=int)
    place[rows] = np.arange(rows.size)
    return anp.where((hi > lo)[None, :, None], found[:, place], -np.inf)


def log_cause_fails_between(
    thetas: list,
    path: PathFunction,
    params: Any,
    arrays: JointArrays,
    lo: npt.NDArray,
    hi: npt.NDArray,
    centre: float,
    survival: str = "PH",
) -> Any:
    """The log of the probability, at the nodes ``(N, K)``, that an item
    which reached ``lo`` fails in ``(lo, hi]``, by its cause where it
    has one (``arrays.e``): ``int_lo^hi h_k(s) exp(-(H(s) - H(lo)))
    ds``, by the cumulative hazard's rule over the interval (``s = lo +
    (hi - lo) w^4``, 15-point Gauss-Legendre in ``w``, split at the
    path's cuts), the causes' cumulative hazards from ``lo`` to each of
    its ages by the same rule. An item with no cause (-1) fails by any:
    ``1 - exp(-(H(hi) - H(lo)))``. 0 for a row whose ``hi`` is ``inf``
    (no upper end). ``survival``: the layout's."""
    rows, lo_s, hi_s = _between(lo, hi)
    if not rows.any():
        return anp.zeros(params.shape[:2])
    cumhaz = log_cumhaz_between
    if survival == "AFT":
        from ._aft_causes import log_cumhaz_between as cumhaz
    total = logsumexp(
        anp.stack(
            [
                cumhaz(th, path, params, arrays, lo_s, hi_s, centre)
                for th in thetas
            ]
        ),
        axis=0,
    )
    out = anp.where(rows[:, None], log1mexp(total), 0.0)
    known = np.flatnonzero(rows & (arrays.e >= 0))
    if not known.size:
        return out
    sub = arrays.take(known)
    sub_params = params[known]
    rule, logw, H_to, each_h = _failing_ages(
        thetas,
        path,
        sub_params,
        sub,
        lo_s[known],
        hi_s[known],
        centre,
        survival,
    )
    log_h: Any = 0.0
    for k, (th, own_h) in enumerate(zip(thetas, each_h)):
        own = (sub.e == k).astype(float)[:, None, None]
        log_h = log_h + own * own_h
        shift = rule.shift(th["beta"], alive=True)
        log_h = log_h + own * shift[:, None, :]
    found = logsumexp(logw[:, None, :] + log_h - H_to, axis=-1)
    # back among the items (by index: a chance of 0 has a log of -inf)
    place_ = np.zeros(len(arrays.w), dtype=int)
    place_[known] = np.arange(known.size)
    is_known = np.zeros(len(arrays.w), dtype=bool)
    is_known[known] = True
    return anp.where(is_known[:, None], found[place_], out)


def lifetime_functions(layout: Layout) -> tuple:
    """``(log_cumhaz, log_event, log_fails_between)`` of the layout's
    survival part: this module's (proportional hazards), or the
    accelerated part's (:mod:`._aft`), which take the same arguments."""
    if layout.survival == "AFT":
        from . import _aft

        return _aft.log_cumhaz, _aft.log_event, _aft.log_fails_between
    return log_cumhaz, log_event, log_fails_between


# -- where the nodes go -------------------------------------------------------


#: The items times pieces of the age integral that :func:`_mode_objective`
#: takes at once, at most.
_AT_ONCE = 10_000


def _mode_objective(
    theta: dict,
    layout: Layout,
    path: Any,
    arrays: JointArrays,
    b: npt.NDArray,
    d: npt.NDArray,
    t: npt.NDArray,
    centre: float,
    readings: bool,
    upper: npt.NDArray | None = None,
    prior: bool = True,
) -> tuple:
    """``-log`` of the integrand at the varying parameters ``b`` ``(N,
    q)``, its gradient and its Gauss-Newton curvature (``prior``
    false: without the prior's terms). With ``upper``,
    a row with a finite one fails in ``(t, upper]``: its lifetime term is
    ``S(t) - S(upper)``, whose curvature is taken as that of ``-log(1 -
    exp(-Delta))`` in the interval's cumulative hazard ``Delta`` along
    the first derivatives (a Gauss-Newton term, an upper bound on it). Of
    more items than :data:`_AT_ONCE` it is worked out a part at a time, so
    the memory it takes is bounded (#2266)."""
    size = max(1, _AT_ONCE // age_pieces(path))
    if len(b) > size:
        parts = [
            _mode_objective(
                theta,
                layout,
                path,
                arrays.take(rows),
                b[rows],
                d[rows],
                t[rows],
                centre,
                readings,
                None if upper is None else upper[rows],
                prior,
            )
            for rows in (slice(lo, lo + size) for lo in range(0, len(b), size))
        ]
        return tuple(np.concatenate(each) for each in zip(*parts))
    params = np.asarray(
        _path_params(theta, layout, arrays.Z, b[:, None, :]), dtype=float
    )[:, 0, :]
    V = list(layout.varying)
    q = layout.q
    zeta = np.asarray(theta["zeta"], dtype=float).reshape(-1)

    def followed(ages: npt.NDArray) -> list:
        """``(effect, value, Jacobian in the varying parameters)`` of
        each link at ``ages`` ``(N, A)``."""
        P = np.broadcast_to(params[:, None, :], ages.shape + (layout.P,))
        out = []
        for k, (_, model, _) in enumerate(path.terms):
            m = model.path(ages, *np.moveaxis(P, -1, 0))
            J = varying_jacobian(
                path_jacobian(model, ages, np.array(P)), layout, theta
            )
            out.append((zeta[k], m, J))
        return out

    def log_effect(terms: list) -> Any:
        """The marker's part of the log hazard (the value's centred)."""
        out: Any = 0.0
        for (link, _, _), (effect, m, _) in zip(path.terms, terms):
            out = out + effect * ((m - centre) if link == "value" else m)
        return out

    def weighted(lam: npt.NDArray, terms: list) -> tuple:
        """The gradient and Gauss-Newton curvature of ``sum lam`` in
        the varying parameters, through the links."""
        grad: Any = 0.0
        curve: Any = 0.0
        for effect, _, J in terms:
            grad = grad + effect * np.einsum("nq,nqj->nj", lam, J)
            for other, _, J2 in terms:
                curve = curve + effect * other * np.einsum(
                    "nq,nqi,nqj->nij", lam, J, J2
                )
        return grad, curve

    with np.errstate(all="ignore"):
        f = np.zeros(len(b))
        g = np.zeros((len(b), q))
        H = np.zeros((len(b), q, q))
        if readings and several_markers(path):
            s2m = np.asarray(path.noise(theta["sigma"], arrays)) ** 2
            m, J = path.reading_jacobians(params, arrays)
            J = varying_jacobian(J, layout, theta)
            if arrays.within.any():
                f, g, H = _add_ranges((f, g, H), m, J, np.sqrt(s2m), arrays)
            r = np.where(arrays.mask, arrays.values - m, 0.0)
            J = np.where(arrays.mask[..., None], J, 0.0)
            f = f + np.sum(r**2 / (2 * s2m), axis=1)
            g = g - np.einsum("nr,nrj->nj", r / s2m, J)
            H = H + np.einsum("nri,nrj->nij", J / s2m[:, None], J)
        elif readings:
            s2 = np.square(float(theta["sigma"]))  # (a float's is an error)
            ages = arrays.ages
            P = np.broadcast_to(params[:, None, :], ages.shape + (layout.P,))
            m = path.model.path(ages, *np.moveaxis(P, -1, 0))
            J = varying_jacobian(
                path_jacobian(path.model, ages, np.array(P)), layout, theta
            )
            if arrays.within.any():
                f, g, H = _add_ranges((f, g, H), m, J, np.sqrt(s2), arrays)
            r = np.where(arrays.mask, arrays.values - m, 0.0)
            J = np.where(arrays.mask[..., None], J, 0.0)
            f = f + np.sum(r**2, axis=1) / (2 * s2)
            g = g - np.einsum("nr,nrj->nj", r, J) / s2
            H = H + np.einsum("nri,nrj->nij", J, J) / s2
        if layout.survival == "AFT" and layout.n_causes == 1:
            from ._aft import mode_terms

            life = mode_terms(
                theta,
                arrays,
                d,
                t,
                upper,
                followed,
                log_effect,
                weighted,
                rule=lambda lo, hi: age_rule(lo, hi, path.cuts, path.finer),
            )
            f, g, H = f + life[0], g + life[1], H + life[2]
        elif layout.n_causes > 1:
            of_causes: Any = _cause_mode_terms
            if layout.survival == "AFT":
                from ._aft_causes import cause_mode_terms as of_causes
            life = of_causes(
                theta,
                layout,
                path,
                arrays,
                d,
                t,
                upper,
                (followed, log_effect, weighted),
            )
            f, g, H = f + life[0], g + life[1], H + life[2]
        else:
            # the lifetime: an event flag d at age t, survival to t
            positive = t > 0
            safe = np.where(positive, t, 1.0)
            log_alpha = float(theta["log_alpha"])
            beta = float(theta["beta"])
            lin = arrays.Z @ np.asarray(theta["gamma"], dtype=float)
            if path.cuts or path.finer:
                # from age 0, split at the lag (as log_cumhaz)
                rule = age_rule(
                    np.zeros(safe.size), safe, path.cuts, path.finer
                )
                s_ages, logw = rule.ages, rule.logw + rule.shift(beta)
                terms = followed(s_ages)
                log_lam = (
                    (lin + np.log(beta) - log_alpha)[:, None]
                    + (beta - 1) * (np.log(s_ages) - log_alpha)
                    + logw
                    + log_effect(terms)
                )
            else:
                s_ages = safe[:, None] * GL_U[None, :]
                terms = followed(s_ages)
                log_lam = (
                    (lin + beta * (np.log(safe) - log_alpha))[:, None]
                    + np.log(beta)
                    + GL_LOGW
                    + (4 * beta - 1) * np.log(GL_NODES)
                    + _UNIT.shift(beta)
                    + log_effect(terms)
                )
            lam = np.where(positive[:, None], np.exp(log_lam), 0.0)
            f = f + lam.sum(axis=1)
            grad, curve = weighted(lam, terms)
            g = g + grad
            H = H + curve
            if np.any(d > 0):
                for effect, mT, JT in followed(safe[:, None]):
                    f = f - d * effect * mT[:, 0]
                    g = g - (d * effect)[:, None] * JT[:, 0]
            if upper is not None:
                rows, lo, hi = _between(t, upper)
                if rows.any():
                    rule = age_rule(lo, hi, path.cuts, path.finer)
                    s_ages = rule.ages
                    terms = followed(s_ages)
                    log_lam = (
                        (lin + np.log(beta) - log_alpha)[:, None]
                        + (beta - 1) * (np.log(s_ages) - log_alpha)
                        + rule.logw
                        + rule.shift(beta)
                        + log_effect(terms)
                    )
                    lam = np.where(rows[:, None], np.exp(log_lam), 0.0)
                    delta = np.where(rows, lam.sum(axis=1), 1.0)
                    g_delta, _ = weighted(lam, terms)
                    small = -np.expm1(-delta)
                    f = f - np.where(rows, np.log(small), 0.0)
                    g = (
                        g
                        - np.where(rows, 1.0 / np.expm1(delta), 0.0)[:, None]
                        * g_delta
                    )
                    curve = np.where(rows, np.exp(-delta) / small**2, 0.0)
                    H = H + curve[:, None, None] * np.einsum(
                        "ni,nj->nij", g_delta, g_delta
                    )
        if not prior:
            return f, g, H
        # the prior
        Lc = np.asarray(theta["L"], dtype=float)
        Dinv = np.linalg.inv(Lc @ Lc.T)
        mean = (
            np.asarray(theta["mu"], dtype=float)[V][None, :]
            + arrays.Z @ np.asarray(theta["Delta"], dtype=float)[V].T
        )
        diff = b - mean
        f = f + 0.5 * np.einsum("ni,ij,nj->n", diff, Dinv, diff)
        g = g + diff @ Dinv
        H = H + Dinv[None]
    return f, g, H


def _add_ranges(
    terms: tuple, m: npt.NDArray, J: npt.NDArray, sigma: Any, arrays: Any
) -> tuple:
    """:func:`_mode_objective`'s ``(f, g, H)`` with the readings known as a
    range, at the marker's values ``m`` ``(N, R)`` and their Jacobian ``J``."""
    f, g, H = terms
    chance, slope, curve = mode_terms(m, sigma, arrays)
    J = np.where(arrays.within[..., None], J, 0.0)
    return (
        f + chance,
        g + np.einsum("nr,nrj->nj", slope, J),
        H + np.einsum("nri,nrj->nij", J * curve[..., None], J),
    )


def _cause_mode_terms(
    theta: dict,
    layout: Layout,
    path: PathFunction,
    arrays: JointArrays,
    d: npt.NDArray,
    t: npt.NDArray,
    upper: npt.NDArray | None,
    helpers: tuple,
) -> tuple:
    """The lifetime's part of :func:`_mode_objective` with several
    causes: ``(f, g, H)``. Every cause's cumulative hazard to ``t``, the
    hazard of the item's own cause at ``t`` (of any, for an item with
    none), and for a row that fails in ``(t, upper]`` the term ``(1 -
    exp(-Delta)) Delta_k / Delta`` with ``Delta`` the interval's
    cumulative hazard and ``Delta_k`` its cause's (all of it for an
    item with no cause): the interval's probability where the causes'
    hazards are in proportion over it, which places the nodes; the
    integral itself is :func:`log_cause_fails_between`'s. The curvature
    is the cumulative hazards' and that of ``-log(1 - exp(-Delta))``,
    as with one cause."""
    followed, log_effect, weighted = helpers
    thetas = cause_thetas(theta, layout)
    N, q = len(arrays.w), layout.q
    positive = t > 0
    safe = np.where(positive, t, 1.0)
    cause = np.asarray(arrays.e, dtype=int)

    def effects(raw: list, th: dict) -> list:
        zeta = np.asarray(th["zeta"], dtype=float).reshape(-1)
        return [(zeta[j], m, J) for j, (_, m, J) in enumerate(raw)]

    def log_base(th: dict, s_ages: npt.NDArray, logw: npt.NDArray) -> Any:
        """The log of the baseline hazard at the ages times the rule's
        weights, the covariates' part included."""
        log_alpha, beta = float(th["log_alpha"]), float(th["beta"])
        lin = arrays.Z @ np.asarray(th["gamma"], dtype=float)
        return (
            (lin + np.log(beta) - log_alpha)[:, None]
            + (beta - 1) * (np.log(s_ages) - log_alpha)
            + logw
        )

    f = np.zeros(N)
    g = np.zeros((N, q))
    H = np.zeros((N, q, q))
    rule = age_rule(np.zeros(N), safe, path.cuts, path.finer)
    s_ages = rule.ages
    raw = followed(s_ages)
    at_T = followed(safe[:, None])
    failed = d > 0
    log_h, grads = [], []
    for k, th in enumerate(thetas):
        terms = effects(raw, th)
        logw = rule.logw + rule.shift(float(th["beta"]))
        lam = np.where(
            positive[:, None],
            np.exp(log_base(th, s_ages, logw) + log_effect(terms)),
            0.0,
        )
        f = f + lam.sum(axis=1)
        grad, curve = weighted(lam, terms)
        g = g + grad
        H = H + curve
        if failed.any():
            terms_T = effects(at_T, th)
            log_h.append(
                log_base(th, safe[:, None], np.zeros((N, 1)))[:, 0]
                + log_effect(terms_T)[:, 0]
            )
            grads.append(sum(effect * JT[:, 0] for effect, _, JT in terms_T))
    if failed.any():
        stacked = np.stack(log_h)
        top = stacked.max(axis=0)
        share = np.exp(stacked - top[None])
        total = share.sum(axis=0)
        # an item with no cause: the hazard of failing at all
        log_own = top + np.log(total)
        g_own = sum(
            (share[k] / total)[:, None] * grads[k] for k in range(len(thetas))
        )
        for k in range(len(thetas)):
            mine = cause == k
            log_own = np.where(mine, stacked[k], log_own)
            g_own = np.where(mine[:, None], grads[k], g_own)
        f = f - np.where(failed, d * log_own, 0.0)
        g = g - np.where(failed, d, 0.0)[:, None] * g_own
    if upper is not None:
        rows, lo, hi = _between(t, upper)
        if rows.any():
            rule = age_rule(lo, hi, path.cuts, path.finer)
            s_ages = rule.ages
            raw = followed(s_ages)
            deltas, g_deltas = [], []
            for th in thetas:
                terms = effects(raw, th)
                logw = rule.logw + rule.shift(float(th["beta"]))
                lam = np.where(
                    rows[:, None],
                    np.exp(log_base(th, s_ages, logw) + log_effect(terms)),
                    0.0,
                )
                deltas.append(lam.sum(axis=1))
                g_deltas.append(weighted(lam, terms)[0])
            delta = np.where(rows, sum(deltas), 1.0)
            g_delta = sum(g_deltas)
            small = -np.expm1(-delta)
            f = f - np.where(rows, np.log(small), 0.0)
            g = (
                g
                - np.where(rows, 1.0 / np.expm1(delta), 0.0)[:, None] * g_delta
            )
            curve = np.where(rows, np.exp(-delta) / small**2, 0.0)
            H = H + curve[:, None, None] * np.einsum(
                "ni,nj->nij", g_delta, g_delta
            )
            for k in range(len(thetas)):
                mine = rows & (cause == k)
                if not mine.any():
                    continue
                own = np.where(mine, deltas[k], 1.0)
                f = f - np.where(mine, np.log(own) - np.log(delta), 0.0)
                g = g - np.where(mine, 1.0, 0.0)[:, None] * (
                    g_deltas[k] / own[:, None] - g_delta / delta[:, None]
                )
    return f, g, H


def numeric_theta(theta: dict) -> dict:
    """``theta`` with plain arrays (no autograd boxes)."""
    return {
        k: np.asarray(getattr(v, "_value", v), dtype=float)
        for k, v in theta.items()
    }


def _prior_scale(theta: dict) -> npt.NDArray:
    """The prior spread of each varying parameter, ``sqrt(diag D)``,
    the scale the modes are searched and their curvature inverted in
    (1 where it is not positive and finite)."""
    Lc = np.asarray(theta["L"], dtype=float)
    scale = np.sqrt(np.sum(Lc**2, axis=1)) if Lc.size else np.ones(0)
    return np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)


def _newton_steps(H: npt.NDArray, g: npt.NDArray) -> npt.NDArray:
    """Each item's Newton step ``-H^-1 g`` (``H`` is ``(N, k, k)``, ``g``
    ``(N, k)``). A curvature that is exactly singular (an item whose
    hazard leaves a direction flat in the last bits far beyond the data,
    as on x86-64 Linux) made the batched solve raise for every item; that
    item now takes the least-squares step, and one with no finite step
    gets ``nan`` (which :func:`modes` reads as no step)."""
    with np.errstate(all="ignore"):
        try:
            return -np.linalg.solve(H, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            pass
        out = np.full(g.shape, np.nan)
        for k in range(H.shape[0]):
            try:
                out[k] = -np.linalg.solve(H[k], g[k])
            except np.linalg.LinAlgError:
                try:
                    out[k] = -finite_lstsq(H[k], g[k], rcond=None)[0]
                except (np.linalg.LinAlgError, ValueError):
                    pass
        return out


#: How far (in nats of its objective) a search for a mode may end from the
#: least its last step promises and still be settled: this much, and this
#: share of the objective, whose round-off no step gets below. On fits and
#: bounds of seven joint models, 6,700 searches, none was off by 1e-8.
_SETTLED = 1e-6
_SETTLED_SHARE = 1e-10

#: Each thread's count of the searches for its items' modes that ended with
#: an item away from its mode (:func:`unsettled_searches`).
_UNSETTLED = threading.local()


def unsettled_searches() -> int:
    """How many searches by :func:`_far_modes` in this thread have ended
    with an item away from its mode: at the limit of the steps, with a step
    never accepted, or where its objective overflows at both of its starts.
    The nodes are then not where the integrand is, and the likelihood may
    be off: a likelihood-ratio search reads the count
    (``LikelihoodRegion.guard_count``)."""
    return getattr(_UNSETTLED, "count", 0)


def _all_settled(f: npt.NDArray, g: npt.NDArray, H: npt.NDArray) -> bool:
    """Whether every item is at its mode, by its objective, gradient and
    curvature in the prior's own coordinates (:func:`_whitened_objective`):
    Newton's decrement, what its next step promises to gain, is within what
    is settled (:data:`_SETTLED`). (In the parameters themselves it is the
    round-off of a near singular spread, near a correlation of +-1.)"""
    with np.errstate(all="ignore"):
        gain = -0.5 * np.sum(g * _newton_steps(H, g), axis=1)
        settled = gain <= _SETTLED + _SETTLED_SHARE * np.abs(f)
    return bool(np.all(settled & np.isfinite(f)))


#: The most steps of a search for a mode far from the fit
#: (:func:`_far_modes`).
_FAR_STEPS = 1000


def _whitened_objective(
    theta: dict,
    layout: Layout,
    path: PathFunction,
    arrays: JointArrays,
    mean: npt.NDArray,
    d: npt.NDArray,
    t: npt.NDArray,
    centre: float,
    readings: bool,
    upper: npt.NDArray | None,
) -> Callable[[npt.NDArray], tuple]:
    """The mode search's objective in the prior's own coordinates ``z``,
    ``b = mean + L z``: ``(z, f, g, H)`` at ``z``, the derivatives in it."""
    L = np.asarray(theta["L"], dtype=float)
    eye = np.eye(L.shape[0])

    def at(z: npt.NDArray) -> tuple:
        f, g, H = _mode_objective(
            theta,
            layout,
            path,
            arrays,
            mean + z @ L.T,
            d,
            t,
            centre,
            readings,
            upper,
            False,
        )
        with np.errstate(all="ignore"):
            f = f + 0.5 * np.sum(z**2, axis=1)
            return z, f, g @ L + z, L.T @ H @ L + eye

    return at


def _far_modes(
    theta: dict,
    layout: Layout,
    path: PathFunction,
    arrays: JointArrays,
    mean: npt.NDArray,
    start: npt.NDArray,
    d: npt.NDArray,
    t: npt.NDArray,
    centre: float,
    readings: bool,
    upper: npt.NDArray | None,
    near: bool = False,
) -> npt.NDArray:
    """The modes of :func:`modes` at parameters that may be far from those
    ``start`` was found at: each item's search is from ``start`` or the
    prior's ``mean``, whichever is better for it; from ``start`` alone where
    that is ``near`` (:func:`near_nodes`).

    The steps are taken in the prior's own coordinates ``z``, ``b = mean +
    L z``, where its part of the objective is ``|z|^2 / 2`` however near
    singular its covariance is. (In ``b`` that part's rounding error is
    then larger than what the last steps gain: each was halved until it
    vanished, 400 evaluations of the objective a search.) A whole step
    that lowers the objective by more than 1 is doubled for as long as the
    objective falls: where a hazard that grows exponentially with the
    marker dominates it, a step lowers its logarithm by about 1 only, and
    the logarithm of a double is up to 709."""
    L = np.asarray(theta["L"], dtype=float)
    at = _whitened_objective(
        theta, layout, path, arrays, mean, d, t, centre, readings, upper
    )

    def taken(where: npt.NDArray, new: tuple, old: tuple) -> tuple:
        """``new`` for the items in ``where``, ``old`` for the others."""
        return tuple(
            np.where(where.reshape(-1, *[1] * (n.ndim - 1)), n, o)
            for n, o in zip(new, old)
        )

    with np.errstate(all="ignore"):
        try:
            z = np.linalg.solve(L, (start - mean).T).T
        except np.linalg.LinAlgError:
            z = np.full_like(mean, np.nan)
    now = at(np.where(np.isfinite(z), z, 0.0))
    if not near:
        mid = at(np.zeros_like(mean))
        finite = np.isfinite(now[1]) & ~np.isfinite(mid[1])
        now = taken((now[1] < mid[1]) | finite, now, mid)
    # The items a pass left where they were, to the last bit: every later
    # pass would be the same for them, so they are done, and the others'
    # steps are not halved with theirs. (At the limit of its rounding an
    # item's step is halved about 35 times, until it moves nothing and is
    # taken for no worse: one search of 40 items took 21,900 evaluations
    # of the objective while the last of them settled, #1775.)
    done = np.zeros(len(mean), dtype=bool)
    for _ in range(_FAR_STEPS):
        z, f, g, H = now
        step = _newton_steps(H, g)
        step = np.where(np.isfinite(step), step, 0.0)
        size = np.ones(len(z))
        for _ in range(40):
            new = at(z + size[:, None] * step)
            worse = ~(new[1] <= f + 1e-12 * np.abs(f)) & ~done
            if not worse.any():
                break
            size = np.where(worse, size / 2, size)
        moved = ~worse & ~done
        now = taken(moved, new, now)
        with np.errstate(invalid="ignore"):
            growing = moved & (size == 1.0) & (f - now[1] > 1.0)
        while growing.any():
            new = at(z + 2.0 * size[:, None] * step)
            growing = growing & (new[1] < now[1])
            size = np.where(growing, 2.0 * size, size)
            now = taken(growing, new, now)
        done |= np.all(now[0] == z, axis=1)
        if np.all(np.abs(now[0] - z) <= 1e-10 * (1.0 + np.abs(now[0]))):
            break
    if not _all_settled(*now[1:]):
        _UNSETTLED.count = unsettled_searches() + 1
    return mean + now[0] @ L.T


def modes(
    theta: dict,
    layout: Layout,
    path: PathFunction,
    arrays: JointArrays,
    d: npt.NDArray,
    t: npt.NDArray,
    centre: float,
    readings: bool = True,
    start: npt.NDArray | None = None,
    upper: npt.NDArray | None = None,
    far: bool = False,
    near: bool = False,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Each item's mode of the integrand over its varying parameters and
    the Cholesky factor of the inverse of its (Gauss-Newton) curvature
    there, by damped Gauss-Newton steps (``upper``: as for
    :func:`_mode_objective`), from the prior's mean or from ``start``.

    ``far``: the parameters may be far from those ``start`` was found at.
    The search is then :func:`_far_modes`', and so it is with ``near``, for
    parameters close to those: a few steps from ``start``."""
    theta = numeric_theta(theta)
    V = list(layout.varying)
    N = len(arrays.w)
    if not V:
        # every spread is 0: there is no mode to search for
        return np.zeros((N, 0)), np.zeros((N, 0, 0))
    scale = _prior_scale(theta)
    prior_mean = np.asarray(theta["mu"], dtype=float)[V][None, :] + (
        arrays.Z @ np.asarray(theta["Delta"], dtype=float)[V].T
    )
    b = prior_mean if start is None else np.array(start, dtype=float)
    if far or near:
        b = _far_modes(
            theta,
            layout,
            path,
            arrays,
            prior_mean,
            b,
            d,
            t,
            centre,
            readings,
            upper,
            near,
        )
    f, g, H = _mode_objective(
        theta, layout, path, arrays, b, d, t, centre, readings, upper
    )
    for _ in range(0 if far or near else 200):
        step = _newton_steps(H, g)
        step = np.where(np.isfinite(step), step, 0.0)
        size = np.ones(N)
        for _ in range(40):
            trial = b + size[:, None] * step
            f_new, g_new, H_new = _mode_objective(
                theta,
                layout,
                path,
                arrays,
                trial,
                d,
                t,
                centre,
                readings,
                upper,
            )
            worse = ~(f_new <= f + 1e-12 * np.abs(f))
            if not worse.any():
                break
            size = np.where(worse, size / 2, size)
        accept = ~worse
        b = np.where(accept[:, None], trial, b)
        f = np.where(accept, f_new, f)
        g = np.where(accept[:, None], g_new, g)
        H = np.where(accept[:, None, None], H_new, H)
        moved = np.abs(step * np.where(accept, size, 0.0)[:, None])
        if np.all(moved <= 1e-10 * (scale + np.abs(b))):
            break
    # A row whose cumulative hazard overflows (an age so far beyond the
    # data that the item cannot have survived to it whatever its path:
    # its survival there is 0) has no finite curvature: its nodes are
    # placed by the prior's alone, and its integrand is 0 on them.
    bad = ~np.isfinite(H).all(axis=(-2, -1))
    if bad.any():
        Lc = np.asarray(theta["L"], dtype=float)
        prior = np.linalg.inv(Lc @ Lc.T)
        H = np.where(bad[:, None, None], prior[None], H)
    # The curvature in each varying parameter's own scale (its prior
    # spread), so that neither the inverse nor the floor depends on the
    # unit of time: a slope a second is ten million times smaller than
    # one an hour, and its curvature that squared larger.
    H = H * np.outer(scale, scale)[None]
    with np.errstate(all="ignore"):
        cov = finite_pinv(H)
    cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    if not np.all(np.isfinite(cov)):
        raise np.linalg.LinAlgError("the integrand's curvature is not finite")
    # floored, so the grid has a scale in every direction
    vals, vecs = np.linalg.eigh(cov)
    floor = np.maximum(vals.max(axis=-1, keepdims=True), 1e-300) * 1e-12
    floored = np.any(vals < floor, axis=-1) & ~bad
    vals = np.maximum(vals, floor)
    root = np.einsum("nij,nj->nij", vecs, np.sqrt(vals))
    cov = np.einsum("nij,nkj->nik", root, root)
    root = scale[None, :, None] * np.linalg.cholesky(cov)
    if floored.any():
        # The floor widens the grid in a direction the integrand is
        # far narrower in, and the grid's sum is then wrong (by 1.8 in
        # one item's log-likelihood on a fixture with a level, a rate
        # and a curvature varying, near a correlation of +-1). There the
        # curvature is too ill-conditioned to invert as it is: it is
        # taken in the prior's own coordinates instead.
        root[floored] = _whitened_root(
            theta,
            layout,
            path,
            arrays.take(floored),
            b[floored],
            d[floored],
            t[floored],
            centre,
            readings,
            None if upper is None else upper[floored],
            root[floored],
        )
    return b, root


def _whitened_root(
    theta: dict,
    layout: Layout,
    path: Any,
    arrays: JointArrays,
    b: npt.NDArray,
    d: npt.NDArray,
    t: npt.NDArray,
    centre: float,
    readings: bool,
    upper: npt.NDArray | None,
    fallback: npt.NDArray,
) -> npt.NDArray:
    """The lower Cholesky factor ``(N, q, q)`` of the inverse curvature
    of the integrand at its modes ``b`` taken in the prior's own
    coordinates: with ``L`` the prior's factor, the curvature there is
    ``I + L' H L`` (``H`` the readings' and the lifetime's, without the
    prior's), well conditioned however near singular the prior is; its
    inverse in the parameters is ``A A'`` with ``A = L C^-T`` (``C C'``
    its factorisation), whose lower factor is the transpose of the
    triangle of the QR factorisation of ``A'``: no matrix is formed
    that squares ``L``'s condition number. ``fallback`` where the
    curvature there is not positive definite."""
    _, _, H = _mode_objective(
        theta, layout, path, arrays, b, d, t, centre, readings, upper, False
    )
    Lc = np.asarray(theta["L"], dtype=float)
    out = np.array(fallback, dtype=float)
    q = Lc.shape[0]
    for n in range(len(b)):
        Hw = Lc.T @ H[n] @ Lc + np.eye(q)
        try:
            C = np.linalg.cholesky(0.5 * (Hw + Hw.T))
        except np.linalg.LinAlgError:
            continue
        A = Lc @ np.linalg.inv(C).T
        R = np.linalg.qr(A.T, mode="r")
        lower = R.T * np.sign(np.diag(R))[None, :]
        if np.all(np.isfinite(lower)) and np.all(np.diag(lower) > 0):
            out[n] = lower
    return out


def continued_modes(
    theta: dict,
    layout: Layout,
    path: PathFunction,
    arrays: JointArrays,
    t: npt.NDArray,
    centre: float,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`modes` of items censored at ``t`` (each row at its own age),
    by continuation in the age: from the smallest age, at most doubled at
    each stage, each search started from the last stage's modes. Far
    beyond the data the mode is where the hazard stays small, which a
    search from the modes of nearer ages reaches; from the readings
    alone, the cumulative hazard there overflows."""
    t = np.asarray(t, dtype=float)
    smallest = np.min(t[t > 0]) if np.any(t > 0) else 1.0
    current = np.minimum(t, smallest)
    zero = np.zeros(t.size)
    b, root = modes(theta, layout, path, arrays, zero, current, centre)
    while np.any(current < t):
        current = np.minimum(t, 2.0 * current)
        b, root = modes(
            theta, layout, path, arrays, zero, current, centre, start=b
        )
    return b, root


def adaptive_nodes(
    mode: npt.NDArray, root: npt.NDArray, points: int, prune: bool = False
) -> tuple[npt.NDArray, npt.NDArray]:
    """The nodes ``(N, K, q)`` of each item's adaptive grid and their log
    weights ``(N, K)``, the change of variables included: ``int f db ~
    sum_k exp(logw_k) f(b_k)``. ``prune``: without the nodes of
    negligible weight (:func:`gh_grid`), so ``K`` is below ``points **
    q``; nothing downstream needs a full product."""
    q = mode.shape[1]
    z, logw = gh_grid(q, points, prune)
    nodes = mode[:, None, :] + np.sqrt(2.0) * np.einsum("nij,kj->nki", root, z)
    log_det = q * 0.5 * np.log(2.0) + np.sum(
        np.log(np.diagonal(root, axis1=1, axis2=2)), axis=1
    )
    return (
        nodes,
        logw[None, :] + np.sum(z**2, axis=1)[None, :] + log_det[:, None],
    )


# -- the likelihood --------------------------------------------------------


@dataclass
class Model:
    """What the likelihood needs besides the parameters: the layout, the
    path, the marker's centre ``c`` in the hazard, and how the integral
    over the varying parameters is done (``INTEGRATIONS``)."""

    layout: Layout
    #: A :class:`PathFunction`, or several markers' :class:`MarkerPaths`.
    path: Any
    centre: float
    integration: str = "grid"
    #: How many times closer together than usual the points are along a
    #: steep hazard, for one late age (:mod:`._never`).
    closer: float = 1.0
    #: Whether the integral over the path parameters is by the nodes for a
    #: very steep hazard (:mod:`._steep`).
    steep: bool = False
    #: How many points a varying parameter each item with a reading known as a
    #: range takes, ``(N,)``, or all rows of a prediction
    #: (:func:`._even.range_points`).
    points: Any = None

    def split(self, finer: int) -> Model:
        """This model with its integrals over age split as finely as
        ``finer`` says (:data:`SPLITS`)."""
        if self.path.finer == finer:
            return self
        path = copy.copy(self.path)
        path.finer = finer
        return replace(self, path=path)

    @property
    def prune(self) -> bool:
        return self.integration == "pruned"

    @property
    def laplace(self) -> bool:
        return self.integration == "laplace"

    def prediction_nodes(
        self,
        mode: npt.NDArray,
        root: npt.NDArray,
        theta: dict,
        arrays: JointArrays,
        t: npt.NDArray,
        smaller: int = 0,
    ) -> Any:
        """The nodes of a prediction's integrals, of items still running
        at the ages ``t`` with their readings (their ``mode`` and
        ``root`` at ``theta``, :func:`continued_modes`'): the adaptive
        grid (``GH_PREDICT`` points a dimension, pruned as the fit's
        were) wherever there is one, a Laplace fit's too (one item's
        grid is cheap, and exact for an item with few readings or
        none); beyond ``MAX_VARYING`` varying parameters, Laplace's
        stencil (:mod:`._laplace`). With a reading known as a range, the
        points that takes (:attr:`points`, :mod:`._even`). ``smaller``: a
        grid of so many points a dimension fewer, to hold those against."""
        if self.layout.q in GH_PREDICT or not self.layout.q:
            points = GH_PREDICT.get(self.layout.q, 1)
            if self.layout.q and arrays.within.any():
                from ._even import fewer, nodes_of

                points = POINTS if self.points is None else self.points
                points = fewer(points) if smaller else points
                ends = t, np.zeros(len(t)), None
                own = mode, root
                return nodes_of(theta, self, arrays, own, points, ends)
            prune = self.prune and not smaller
            return adaptive_nodes(mode, root, points - smaller, prune)
        from ._laplace import laplace_nodes

        return laplace_nodes(
            theta, self, arrays, mode, root, t, np.zeros(len(t))
        )


def log_integrals(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    nodes: tuple,
    t: npt.NDArray,
    d: npt.NDArray,
    readings: bool,
    upper: npt.NDArray | None = None,
    hazards: list | None = None,
) -> Any:
    """``log int p(y | theta)^readings h(t | theta)^d S(t | theta)
    phi(theta_V) d theta_V`` of each item, by the fixed nodes ``(b,
    logw)``; with ``upper``, a row with a finite one has ``S(t) -
    S(upper)`` (it failed in ``(t, upper]``) in place of ``S(t)``. Nodes
    that are a Laplace stencil give Laplace's approximation
    (:func:`._laplace.log_integrals`). ``hazards``: as
    :func:`log_integrand` takes it."""
    if not isinstance(nodes, tuple):
        from . import _laplace

        return _laplace.log_integrals(
            theta, model, arrays, nodes, t, d, readings, upper
        )
    terms = log_integrand(
        theta, model, arrays, nodes, t, d, readings, upper, hazards
    )
    return logsumexp(terms, axis=1)


def log_integrand(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    nodes: tuple,
    t: npt.NDArray,
    d: npt.NDArray,
    readings: bool,
    upper: npt.NDArray | None = None,
    hazards: list | None = None,
) -> Any:
    """The terms ``(N, K)`` of :func:`log_integrals`' sums: the log of
    the integrand at each node plus the node's log weight. ``hazards``
    collects the logs of the cumulative hazards in them, each cause's
    ``(C, N, K)``, and the terms (:func:`_missed`)."""
    if model.steep:
        from ._steep import moved

        nodes = moved(theta, model, arrays, nodes)
    b, logw = nodes
    layout, path, c = model.layout, model.path, model.centre
    cumhaz, event, fails_between = lifetime_functions(layout)
    params = _path_params(theta, layout, arrays.Z, b)
    log_g = log_prior(theta, layout, arrays.Z, b) + logw
    if readings:
        log_g = log_g + log_readings(theta, path, params, arrays)
    if layout.n_causes > 1:
        thetas = cause_thetas(theta, layout)
        each = [cumhaz(th, path, params, arrays, t, c) for th in thetas]
        for log_H in each:
            log_g = log_g - anp.exp(log_H)
        if np.any(d > 0):
            log_g = log_g + d[:, None] * log_event_of(
                thetas, path, params, arrays, c, event
            )
        if upper is not None and np.any(np.isfinite(upper)):
            log_g = log_g + log_cause_fails_between(
                thetas, path, params, arrays, t, upper, c, layout.survival
            )
        if hazards is not None:
            hazards.append((np.stack(each), log_g))
        return log_g
    log_H = cumhaz(theta, path, params, arrays, t, c)
    log_g = log_g - anp.exp(log_H)
    if np.any(d > 0):
        log_g = log_g + d[:, None] * event(theta, path, params, arrays, c)
    if upper is not None and np.any(np.isfinite(upper)):
        log_g = log_g + fails_between(theta, path, params, arrays, t, upper, c)
    if hazards is not None:
        hazards.append((np.asarray(log_H)[None], log_g))
    return log_g


def find_modes(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    starts: tuple,
    far: bool = False,
    near: bool = False,
) -> tuple:
    """Every item's ``(mode, root)`` (:func:`modes`) at ``theta``, for its
    likelihood, and the truncated items' for their probability of being in
    the data (``None`` without any). ``starts``, ``far`` and ``near``: where
    each mode is searched from (:func:`modes`)."""
    lik_start, entry_start = starts
    d, T = arrays.d, arrays.T
    U: npt.NDArray | None = arrays.U
    if model.steep:
        # (given their readings alone: :mod:`._steep`)
        d, T, U = np.zeros(len(T)), np.zeros(len(T)), None
    found = modes(
        theta,
        model.layout,
        model.path,
        arrays,
        d,
        T,
        model.centre,
        start=lik_start,
        upper=U,
        far=far,
        near=near,
    )
    if not arrays.truncated.any():
        return found, None
    if model.laplace:
        raise ValueError(
            "Laplace's approximation does not take truncated items "
            "(the fit refuses them): use integration='grid'."
        )
    sub = arrays.take(arrays.truncated).of_any_cause()
    return found, modes(
        theta,
        model.layout,
        model.path,
        sub,
        np.zeros(len(sub.w)),
        np.zeros(len(sub.w)) if model.steep else sub.L,
        model.centre,
        readings=False,
        start=entry_start,
        upper=None if model.steep else sub.Rt,
        far=far,
        near=near,
    )


def at_their_modes(
    theta: dict, model: Model, arrays: JointArrays, modes_found: tuple
) -> bool:
    """Whether every item is at its mode at ``theta``, for ``modes_found``
    ``(modes, entry modes)`` as :func:`place` returns them."""
    layout = model.layout
    if not layout.q:
        return True
    theta = numeric_theta(theta)
    V = list(layout.varying)

    def settled(items: JointArrays, b: npt.NDArray, *ages: Any) -> bool:
        mean = theta["mu"][V][None, :] + items.Z @ theta["Delta"][V].T
        at = _whitened_objective(theta, layout, model.path, items, mean, *ages)
        z = np.linalg.solve(theta["L"], (b - mean).T).T
        return _all_settled(*at(z)[1:])

    own, entry = modes_found
    if not settled(
        arrays, own, arrays.d, arrays.T, model.centre, True, arrays.U
    ):
        return False
    if entry is None:
        return True
    sub = arrays.take(arrays.truncated).of_any_cause()
    none = np.zeros(len(sub.w))
    return settled(sub, entry, none, sub.L, model.centre, False, sub.Rt)


def nodes_at(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    found: tuple,
    smaller: bool = False,
) -> tuple:
    """The nodes at the modes ``found`` at ``theta``
    (:func:`find_modes`), as :func:`neg_ll` takes them: :data:`GH_FIT` a
    parameter, and more for the items with a reading known as a range
    (:class:`Apart`); fewer where ``smaller``, to hold those against."""
    (mode, root), entry = found
    if model.laplace and model.layout.q:
        from ._laplace import laplace_nodes

        stencils = laplace_nodes(
            theta,
            model,
            arrays,
            mode,
            root,
            arrays.T,
            arrays.d,
            True,
            arrays.U,
        )
        return stencils, None
    points = GH_FIT - 2 if smaller else GH_FIT
    if model.steep:
        # (never with a reading known as a range)
        from ._steep import LINES, steep_nodes

        points = points - GH_FIT + LINES
        own = arrays.T, arrays.d, arrays.U
        steep = steep_nodes(theta, model, arrays, found[0], own, True, points)
        if entry is None:
            return steep, None
        sub = arrays.take(arrays.truncated).of_any_cause()
        own = sub.L, np.zeros(len(sub.w)), sub.Rt
        return steep, steep_nodes(theta, model, sub, entry, own, False, points)
    if model.layout.q and arrays.within.any():
        from ._even import fewer, nodes_of

        nodes: Any = Apart()
        for rows, count in apart(model, arrays, points):
            if smaller and count > GH_FIT:
                count = fewer(count)
            some = arrays.take(rows)
            its = mode[rows], root[rows]
            ends = some.T, some.d, some.U
            here = nodes_of(theta, model, some, its, count, ends)
            nodes.append((rows, here))
    else:
        nodes = adaptive_nodes(mode, root, points, model.prune)
    if entry is None:
        return nodes, None
    e_mode, e_root = entry
    return nodes, adaptive_nodes(e_mode, e_root, points, model.prune)


class Apart(list):
    """Every item's nodes where not all have as many: ``[(rows, nodes),
    ...]``, the ``rows`` that have as many each."""


def apart(model: Model, arrays: JointArrays, points: int) -> list:
    """``[(rows, count), ...]``, the items that take ``count`` points a
    parameter each: ``points``, but for those with a reading known as a range
    (:attr:`Model.points`)."""
    own = POINTS if model.points is None else model.points
    counts = np.where(arrays.ranged, own, points)
    return [(np.flatnonzero(counts == k), int(k)) for k in np.unique(counts)]


class Placed(tuple):
    """The nodes :func:`neg_ll` takes, ``(nodes, entry)``: every item's, and
    the truncated items' for their probability of being in the data; with how
    finely the integrals over age are split at them (``finer``,
    :data:`SPLITS`), and by how much the log-likelihood is out for not being
    split finer (``error``)."""

    finer: int = 0
    error: float = 0.0
    #: The most that one item's log-likelihood is out by for that, and the
    #: most that one's changes from the grid to a smaller one.
    worst: float = 0.0
    grid: float = 0.0
    #: The negative log-likelihood by these nodes.
    value: float = np.inf
    #: The error with the next coarser split.
    coarser: float = np.inf

    @property
    def lost(self) -> bool:
        """Whether the likelihood by these nodes is not known."""
        return not (self.worst <= AGE_LOST and self.grid <= GRID_LOST)

    @property
    def sure(self) -> bool:
        """Whether the same would be found all around (:func:`near_nodes`):
        nothing it was decided by is within :data:`ROOM` times its limit."""
        return (
            np.isfinite(self.value)
            and self.error * ROOM <= AGE_TOL
            and self.coarser >= ROOM * AGE_TOL
            and self.grid * ROOM <= GRID_LOST
        )


def _changes(arrays: JointArrays, first: tuple, second: tuple) -> npt.NDArray:
    """How much each item's part of the log-likelihood changes between two
    of :func:`_log_likelihoods`, its own and that of its probability of
    being in the data (``inf`` where one of them has none)."""
    out = np.zeros(len(arrays.w))
    each = np.ones(len(arrays.w), dtype=bool), arrays.truncated
    for rows, coarse, fine in zip(each, first, second):
        if coarse is None:
            continue
        with np.errstate(invalid="ignore"):
            change = np.abs(coarse - fine)
        # (no chance by either: nothing between them)
        change[np.isneginf(coarse) & np.isneginf(fine)] = 0.0
        out[rows] += np.where(np.isfinite(change), change, np.inf)
    return out


def _gains_little(errors: list) -> bool:
    """Whether the last two splits brought the error down by little
    (:data:`SLOW`), of the ``errors`` of all of them so far."""
    if len(errors) < 3:
        return False
    first, second, last = errors[-3:]
    return second * SLOW[0] > first and last * SLOW[1] > second


def _total(arrays: JointArrays, each: tuple) -> float:
    """The negative log-likelihood of :func:`_log_likelihoods`' parts."""
    own, entry = each
    total = float(np.sum(arrays.w * own))
    if entry is not None:
        total -= float(np.sum(arrays.w[arrays.truncated] * entry))
    return -total


def settled_nodes(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    starts: tuple,
    far: bool = False,
    beyond: float = np.inf,
) -> tuple[Model, tuple, Placed]:
    """``(model, found, placed)`` at ``theta``: ``model`` with its integrals
    over age split as finely as it takes, the modes there
    (:func:`find_modes`) and the nodes at them, with how far off the
    log-likelihood is (:class:`Placed`; with ``far``, where it is not known
    the search counts as unsettled, :func:`unsettled_searches`).

    15 points over an item's life are enough for an ordinary hazard (the
    module's docstring). For a steeper one they miss what is close to its
    end: at a shape of 50, or where the marker changes it by ``e^50``, the
    cumulative hazard is some 6% too low, and more the further out. Too low
    a hazard is too high a likelihood, and a search was drawn there: fits
    ended at a log-likelihood of 5,000 and more where it is 20. The split is
    the least of :data:`SPLITS` whose log-likelihood the next one's
    (:func:`closer_splits`) agrees with to :data:`AGE_TOL`, by the
    log-likelihood and by the hazards in it (:func:`_missed`). It is looked
    for from the coarsest that the shape allows (:data:`SHAPES`) at every
    ``theta``, so that the likelihood is a function of ``theta`` alone. Where
    splitting gains little it stops (:data:`SLOW`), at an error that
    :class:`Placed` gives. A negative log-likelihood above ``beyond`` by one
    split and the next is as good as any other: it is split no more."""
    before = unsettled_searches()
    errors: list[float] = []
    # (no hazard of a shape this large is seen by a coarser split. Nodes for a
    # steep hazard are many: they start from the last placement's)
    coarsest = split_for(theta) if model.layout.survival == "PH" else 0
    if model.steep:
        coarsest = max(coarsest, model.path.finer)
    for finer in FINER[coarsest:]:
        at = model.split(finer)
        # (it is the last split's modes that count)
        _UNSETTLED.count = before
        found = find_modes(theta, at, arrays, starts, far)
        if model.layout.q and arrays.within.any() and model.points is None:
            from ._even import range_points

            ends = arrays.T, arrays.d, arrays.U
            counts = range_points(theta, at, arrays, found[0], ends)
            model = replace(model, points=counts)
            at = replace(at, points=counts)
        placed = Placed(nodes_at(theta, at, arrays, found))
        placed.finer = finer
        hazards: list = []
        with np.errstate(all="ignore"):
            each = _log_likelihoods(theta, at, arrays, placed, hazards)
        placed.value = _total(arrays, each)
        smaller = None
        if model.layout.q and not model.laplace:
            smaller = nodes_at(theta, at, arrays, found, smaller=True)
            by_fewer: list = []
            with np.errstate(all="ignore"):
                fewer = _log_likelihoods(theta, at, arrays, smaller, by_fewer)
            placed.grid = float(np.max(_changes(arrays, each, fewer)))
            error, worst, value = _age_error(
                theta, at, arrays, smaller, fewer, by_fewer
            )
        if smaller is None or _MARGIN * AGE_TOL < error < AGE_TOL / _MARGIN:
            error, worst, value = _age_error(
                theta, at, arrays, placed, each, hazards
            )
        placed.error, placed.worst = error, worst
        placed.coarser = errors[-1] if errors else np.inf
        if min(placed.value, value) > beyond:
            placed.error = placed.worst = placed.grid = 0.0
            placed.coarser = 0.0
            return at, found, placed
        errors.append(error)
        if error <= AGE_TOL or (worst <= AGE_LOST and _gains_little(errors)):
            break
        own, entry = found
        starts = own[0], None if entry is None else entry[0]
    if far and placed.lost:
        _UNSETTLED.count = before + 1
    return at, found, placed


def _varying_means(
    theta: dict, layout: Layout, arrays: JointArrays
) -> npt.NDArray:
    """Each item's mean of its varying parameters, ``(N, q)``."""
    V = list(layout.varying)
    mean = np.asarray(theta["mu"], dtype=float)[V][None, :]
    return mean + arrays.Z @ np.asarray(theta["Delta"], dtype=float)[V].T


def whitened_modes(
    theta: dict, model: Model, arrays: JointArrays, found: tuple
) -> tuple:
    """The modes ``found`` at ``theta`` (:func:`find_modes`) in the prior's own
    coordinates, ``b = mean + L z``: the items', and the truncated items' or
    ``None``. A spread close to 0 leaves them as they are."""
    layout = model.layout
    own, entry = found
    if not layout.q:
        return own[0], None if entry is None else entry[0]
    L = np.asarray(theta["L"], dtype=float)
    mean = _varying_means(theta, layout, arrays)

    def of(b: npt.NDArray, mean: npt.NDArray) -> npt.NDArray:
        return np.linalg.solve(L, (b - mean).T).T

    return (
        of(own[0], mean),
        None if entry is None else of(entry[0], mean[arrays.truncated]),
    )


def near_nodes(
    theta: dict, at: Model, arrays: JointArrays, modes_at: tuple
) -> tuple[Model, tuple, Placed] | None:
    """:func:`settled_nodes`' ``(model, found, placed)`` at a ``theta`` close
    to one where it gave the model ``at`` and the modes ``modes_at``
    (:func:`whitened_modes`), and was :attr:`Placed.sure` of them: each mode
    by a few steps from there, the same split, and nothing held against a
    smaller grid or a finer split again. ``None`` where a mode is not found
    so."""
    before = unsettled_searches()
    layout = at.layout
    starts = modes_at
    if layout.q:
        L = np.asarray(theta["L"], dtype=float)
        mean = _varying_means(theta, layout, arrays)
        own, entry = modes_at
        starts = (
            mean + own @ L.T,
            None if entry is None else mean[arrays.truncated] + entry @ L.T,
        )
    found = find_modes(theta, at, arrays, starts, near=True)
    if unsettled_searches() != before:
        _UNSETTLED.count = before
        return None
    placed = Placed(nodes_at(theta, at, arrays, found))
    placed.finer = at.path.finer
    with np.errstate(all="ignore"):
        each = _log_likelihoods(theta, at, arrays, placed)
    placed.value = _total(arrays, each)
    return (at, found, placed) if np.isfinite(placed.value) else None


#: The error of the integrals over age is taken by the smaller grid over the
#: path parameters, at a third of the work, unless that comes this near to
#: what it has to be below: then by the whole grid.
_MARGIN = 0.03


#: A node counts for something in its item's integral where the log of its
#: term is within this of the largest.
_COUNTS = 30.0


def _missed(coarse: tuple, fine: tuple) -> bool:
    """Whether two splits of the integral over age, by the hazards and terms
    that :func:`log_integrand` gives of each, miss a hazard that is between
    their points.

    An item's likelihood has ``exp(-H)``, which is 1 for an ``H`` of 1e-20
    and one of 1e-200. A hazard of a shape of 7,000 is all in the last
    thousandth or so of an item's life, past the last of 15 points, and past
    the last of 30: both gave next to nothing where it is 1, the likelihoods
    agreed to 4e-8, and searches went to shapes of 1e5 to be rewarded for it.
    The logs of two that miss it are nowhere near each other. So those of the
    nodes that count are to be within 1, unless ``H`` is so large that nothing
    is left of the item by either."""
    (first, terms), (second, _) = coarse, fine
    with np.errstate(invalid="ignore"):
        counts = terms >= np.max(terms, axis=1, keepdims=True) - _COUNTS
        apart = np.abs(first - second) > 1.0
    alive = np.minimum(first, second) < _FLAT_CUT
    # (at age 0 neither has any)
    some = np.isfinite(first) | np.isfinite(second)
    return bool(np.any(counts & apart & alive & some))


def _age_error(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    nodes: tuple,
    each: tuple,
    hazards: list,
) -> tuple[float, float, float]:
    """How much the parts ``each`` of the log-likelihood by ``nodes``
    (:func:`_log_likelihoods`, with its ``hazards``) change with ``model``'s
    integrals over age split finer (:func:`closer_splits`), as long as they
    agree: the sum over the items, the most for one, and the negative
    log-likelihood by the last of those splits. The first two are infinite
    where a split and the next miss a hazard (:func:`_missed`)."""
    error = worst = 0.0
    for closer in closer_splits(model.path.finer):
        finer: list = []
        with np.errstate(all="ignore"):
            split = _log_likelihoods(
                theta, model.split(closer), arrays, nodes, finer
            )
        if any(_missed(a, b) for a, b in zip(hazards, finer)):
            error = worst = np.inf
            break
        change = _changes(arrays, each, split)
        error = max(error, float(np.sum(arrays.w * change)))
        worst = max(worst, float(np.max(change)))
        if not error <= AGE_TOL:
            break
    return error, worst, _total(arrays, split)


def place(
    u: npt.NDArray,
    model: Model,
    arrays: JointArrays,
    starts: tuple,
    far: bool = False,
) -> tuple:
    """The adaptive nodes of every item at ``u``, for its likelihood and
    (truncated items) its probability of being in the data -- of reaching
    its entry age and, if right truncated, failing by its right
    truncation -- as :class:`Placed`, and the modes to start the next
    placement from. ``starts`` and ``far``: where each mode is searched from
    (:func:`modes`)."""
    theta = model.layout.unpack(np.asarray(u, dtype=float))
    _, (own, entry), placed = settled_nodes(theta, model, arrays, starts, far)
    return placed, (own[0], None if entry is None else entry[0])


def neg_ll(u: Any, model: Model, arrays: JointArrays, placed: tuple) -> Any:
    """The negative log-likelihood at ``u`` by the fixed nodes."""
    return neg_ll_at(model.layout.unpack(u), model, arrays, placed)


def neg_ll_at(
    theta: dict, model: Model, arrays: JointArrays, placed: tuple
) -> Any:
    """:func:`neg_ll` at the parameters ``theta`` (as ``unpack`` gives
    them) by the fixed nodes ``placed``."""
    if isinstance(placed, Placed):
        model = model.split(placed.finer)
    own, entry = _log_likelihoods(theta, model, arrays, placed)
    ll = anp.sum(arrays.w * own)
    if entry is not None:
        ll = ll - anp.sum(arrays.w[arrays.truncated] * entry)
    return -ll


def _log_likelihoods(
    theta: dict,
    model: Model,
    arrays: JointArrays,
    placed: tuple,
    hazards: list | None = None,
) -> tuple:
    """Every item's log-likelihood by the nodes ``placed``, and the log of
    the truncated items' probability of being in the data (``None`` without
    any). ``hazards``: as :func:`log_integrand` takes it."""
    nodes, entry = placed

    def of(items: JointArrays, nodes: Any) -> Any:
        return log_integrals(
            theta,
            model,
            items,
            nodes,
            items.T,
            items.d,
            readings=True,
            upper=items.U,
            hazards=hazards,
        )

    if isinstance(nodes, Apart):
        parts = [of(arrays.take(rows), here) for rows, here in nodes]
        order = np.argsort(np.concatenate([rows for rows, _ in nodes]))
        own = anp.concatenate(parts)[order]
    else:
        own = of(arrays, nodes)
    if entry is None:
        return own, None
    sub = arrays.take(arrays.truncated).of_any_cause()
    return own, log_integrals(
        theta,
        model,
        sub,
        entry,
        sub.L,
        np.zeros(len(sub.w)),
        readings=False,
        upper=sub.Rt,
        hazards=hazards,
    )
