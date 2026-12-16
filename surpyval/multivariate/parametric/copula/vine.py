"""Vine (pair-copula) constructions: a copula of ``D`` series built from
bivariate copulas.

A vine writes a ``D``-dimensional copula density as a product of
``D (D - 1) / 2`` bivariate copula densities arranged in ``D - 1`` trees
(Bedford and Cooke 2002; Aas, Czado, Frigessi and Bakken 2009). The first
tree's pair-copulas join pairs of the series themselves; each later
tree's join two series given the ones they already share, through the
conditional distributions of the tree before (the h-functions,
``Copula.du`` and ``Copula.dv``). So each pair can have its own kind of
dependence: one pair a Clayton copula's lower-tail dependence, another
none. Two regular shapes are here, on the series in a given ``order``
``v_1, ..., v_D``:

- a **D-vine** (``structure="d"``), a path: tree 1 joins neighbours
  ``(v_i, v_{i+1})``, tree ``j`` joins ``(v_i, v_{i+j})`` given the
  series between them;
- a **C-vine** (``structure="c"``), stars: tree ``j`` joins the root
  ``v_j`` to each later series given ``v_1, ..., v_{j-1}``.

With ``x`` and ``y`` the two arguments of a pair-copula ``C`` (the
conditional probabilities of its two series given the conditioning
ones), the arguments of the next tree are ``dC/dy`` (the first given the
second) and ``dC/dx``; the density multiplies ``c(x, y)`` over the
edges, and a draw inverts the same recursion one series at a time (the
inverse Rosenblatt transform).

A censored row's likelihood is the density integrated over the row's
censored series, each over its range. At the vine's *ends* (a D-vine's
first and last series, a C-vine's last two) the integral is in closed
form, through the h-functions (``VineCopula._censored_log_density``).
A censored series anywhere else is integrated by quadrature
(``VineCopula._integrated_log_density``): an adaptive Gauss-Kronrod
rule on the series' normal score, nested for two such series in a row,
which is the most a row may have (``MAX_INNER_CENSORED``). The
quadrature's error in a row's log-likelihood is below 1e-8 (measured
against ``scipy.integrate`` and the Gaussian and Student-t copulas, to
a Kendall's tau of 0.95 on a pair), the integral being of the vine's
density as computed, whose h-functions are clipped at 1e-10 from 0 and
1.

The closed form at an end carries the end's range through those clipped
h-functions, so far in the tail (where the end's probability given the
rest is near or under 1e-10) it floors that probability: it was off by
30 to 400 in a row's log-likelihood at a Kendall's tau of 0.9, and,
through the nodes of the quadrature over another series, a row with
series away from the ends by 3.6e-6 to 113. Where a value carried for a
censored end, or its probability, is within ``_TAIL`` of 0 or 1, or the
other argument of an edge on its way is at the clip, the end is
integrated by the quadrature instead
(``VineCopula._closed_log_density``); inside the quadrature over another
series a row is computed that way only where those nodes may hold more
than ``_SHARE`` of its integral, and then only at the nodes that may.
Such rows are checked to 1e-8 (an end alone, against
``scipy.integrate.quad``) and 1e-6 (a series away from the ends with a
censored end, against a reference good to about 1e-7); a row with two
series away from the ends at strong dependence, to 1e-7 (the two orders
of nesting differ by up to 5.8e-8 at a Kendall's tau of 0.9). They cost
what a row with one more series away from the ends costs: a row with two
such series and a censored end in the far tail, at a Kendall's tau of
0.9, about a minute of one core per evaluation.
Truncation is not taken.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import warn_no_maximum
from surpyval.utils.rng import as_generator
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option

from .copula import _U_CLIP, Copula, _check_margins, _perfect_dependence

#: The shapes of vine.
STRUCTURES = ("d", "c")
# Above this many series the best path of a D-vine is found greedily
_EXHAUSTIVE_ORDER = 8

#: The most censored series away from the vine's ends that one row may
#: have: each is a dimension of the row's quadrature
#: (``VineCopula._integrated_log_density``).
MAX_INNER_CENSORED = 2
# The quadrature over a censored series away from the ends: the 15-point
# Gauss-Kronrod rule on each panel, the panels' ends at the normal
# scores ``_BASE`` and at the quantiles of the levels ``Phi(_LEVELS)``
# of the series' conditional distributions given known series, read off
# the grid ``_GRID`` of its normal scores; a panel whose rule differs
# from the 7-point Gauss rule it contains by more than ``_RTOL`` of the
# row's integral is halved, up to ``_DEPTH`` times.
_Z_END = 6.4  # (Phi(-6.4) is the 1e-10 the probabilities are clipped at)
_BASE = onp.linspace(-_Z_END, _Z_END, 5)
_LEVELS = onp.array([-4.0, -1.5, 0.0, 1.5, 4.0])
_GRID = onp.linspace(-_Z_END, _Z_END, 33)
_RTOL = 1e-8
_DEPTH = 10
# The most points of the vine's density evaluated at once
_CHUNK = 200_000
# A censored end's closed form is used only where every value carried for
# it, and its probability, is at least this far from 0 and 1; elsewhere
# the end is integrated by the quadrature (``_closed_log_density``)
_TAIL = 1e-8
# ... and where the other argument of an edge on its way is not clipped
# (the h-functions' values are clipped at 1e-10 from 0 and 1)
_AT_CLIP = 1e-9
# A row's quadrature is computed again with the ends of the nodes whose
# closed form is not trusted integrated, where those nodes' upper bound
# is above this fraction of the row's integral, and then only at the
# nodes whose bound times weight is over that fraction shared by
# ``_NODES`` nodes (``VineCopula._integrated_log_density``): together
# the nodes left in closed form change the row's log-likelihood by at
# most ``_SHARE`` (up to the bound)
_SHARE = 1e-8
_NODES = 1e7
# The most a censored end's probability is taken to be above its closed
# form where that is not trusted, in those nodes' bound
_SLACK = 1e4


def _kronrod() -> tuple:
    """The 15-point Gauss-Kronrod rule on ``(0, 1)``: its nodes, its
    weights and the weights of the 7-point Gauss rule on the same nodes
    (0 at the eight it does not use).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate.parametric.copula.vine import _kronrod
    >>> t, wk, wg = _kronrod()
    >>> float(np.round(wk @ t**20 * 21, 12))  # the integral of 21 t^20
    1.0
    >>> float(np.round(wg @ t**12 * 13, 12))
    1.0
    >>> gauss = np.polynomial.legendre.leggauss(7)
    >>> bool(np.allclose(t[wg > 0], 0.5 * (gauss[0] + 1), atol=1e-15))
    True
    """
    x = onp.array(
        [
            0.991455371120812639206854697526329,
            0.949107912342758524526189684047851,
            0.864864423359769072789712788640926,
            0.741531185599394439863864773280788,
            0.586087235467691130294144838258730,
            0.405845151377397166906606412076961,
            0.207784955007898467600689403773245,
            0.0,
        ]
    )
    wk = onp.array(
        [
            0.022935322010529224963732008058970,
            0.063092092629978553290700663189204,
            0.104790010322250183839876322541518,
            0.140653259715525918745189590510238,
            0.169004726639267902826583426598550,
            0.190350578064785409913256402421014,
            0.204432940075298892414161999234649,
            0.209482141084727828012999174891714,
        ]
    )
    wg = onp.array(
        [
            0.0,
            0.129484966168869693270611432679082,
            0.0,
            0.279705391489276667901467771423780,
            0.0,
            0.381830050505118944950369775488975,
            0.0,
            0.417959183673469387755102040816327,
        ]
    )
    nodes = 0.5 * (1.0 + onp.concatenate([-x, x[-2::-1]]))
    return (
        nodes,
        0.5 * onp.concatenate([wk, wk[-2::-1]]),
        0.5 * onp.concatenate([wg, wg[-2::-1]]),
    )


_KRONROD = _kronrod()


def _quantiles(W: Any, levels: Any = None, grid: Any = None) -> Any:
    """The normal scores at which each row of ``W`` (a distribution
    function on the normal scores ``grid``, one row per row of the data)
    reaches each of ``Phi(levels)``, by linear interpolation; the ends
    of the grid where it does not.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.special import ndtr
    >>> from surpyval.multivariate.parametric.copula.vine import (
    ...     _quantiles,
    ... )
    >>> grid = np.linspace(-3.0, 3.0, 61)
    >>> W = ndtr((grid - 1.0) / 0.5)[None, :]  # a N(1, 0.5 ** 2)
    >>> _quantiles(W, np.array([-1.0, 0.0, 2.0]), grid).round(2)
    array([[0.5, 1. , 2. ]])
    """
    levels = _LEVELS if levels is None else levels
    grid = _GRID if grid is None else grid
    W = onp.maximum.accumulate(onp.asarray(W, dtype=float), axis=1)
    q = ndtr(levels)
    G = grid.size
    # the cell of the grid each level falls in
    at = onp.sum(W[:, :, None] < q[None, None, :], axis=1)
    lo = onp.clip(at - 1, 0, G - 2)
    w0 = onp.take_along_axis(W, lo, axis=1)
    w1 = onp.take_along_axis(W, lo + 1, axis=1)
    with onp.errstate(divide="ignore", invalid="ignore"):
        share = onp.where(w1 > w0, (q[None, :] - w0) / (w1 - w0), 0.5)
    share = onp.clip(share, 0.0, 1.0)
    return grid[lo] + share * (grid[lo + 1] - grid[lo])


def _families() -> dict:
    from .archimedean import AMH, Clayton, Frank, Gumbel, Independence, Joe
    from .elliptical import Gaussian, StudentT

    return {
        c.name: c
        for c in (
            Independence,
            Gaussian,
            StudentT,
            Frank,
            Clayton,
            Gumbel,
            Joe,
            AMH,
        )
    }


def default_candidates() -> list:
    """The pair-copulas a fit chooses among by AIC: the independence
    copula, then every built-in family, the Clayton, Gumbel and Joe in
    each of their four rotations.

    Examples
    --------
    >>> from surpyval.multivariate.parametric.copula.vine import (
    ...     default_candidates,
    ... )
    >>> len(default_candidates())
    17
    >>> default_candidates()[:3]
    [Independence copula, Gaussian copula, StudentT copula]
    """
    out = []
    for family in _families().values():
        out.append(family)
        if family.rotatable:
            out.extend(family.rotated(r) for r in (90, 180, 270))
    return out


def _is_independence(family: Any) -> bool:
    return not family.parameter_names


def _clip(u: Any) -> Any:
    return onp.clip(onp.asarray(u, dtype=float), _U_CLIP, 1 - _U_CLIP)


def _as_dim(u: Any) -> dict:
    """Pseudo-observations as a prepared dimension of fully observed
    values with no margin density (see ``Copula._prepare_dim``)."""
    u = _clip(u)
    return {
        "c": onp.zeros(u.shape, dtype=int),
        "u": u,
        "ulo": u,
        "uhi": u,
        "logf": onp.zeros(u.shape),
        "ul": onp.zeros(u.shape),
        "ur": onp.ones(u.shape),
        "has_trunc": False,
    }


def _arg(c: Any, u: Any, lo: Any, hi: Any, known: Any = None) -> dict:
    """An argument of a pair-copula as a prepared dimension (see
    ``Copula._prepare_dim``): each row's value ``u``, or, where it is
    censored (``c`` of 1, -1 or 2), the range it is known to lie in.
    ``known`` is ``False`` in the rows where the argument is conditioned
    on a censored series, and so has no value."""
    u = _clip(u)
    return {
        "known": (
            onp.ones(u.shape, dtype=bool)
            if known is None
            else onp.asarray(known, dtype=bool)
        ),
        "c": onp.asarray(c, dtype=int),
        "u": u,
        "ulo": _clip(lo),
        "uhi": _clip(hi),
        "logf": onp.zeros(u.shape),
        "has_trunc": False,
        "censored": bool(onp.any(onp.asarray(c) != 0)),
    }


def _edge_tail(a: dict, b: dict, tree: int) -> tuple:
    """``(flags, clipped)``: the rows where the closed form of the
    censored end whose argument ``a`` meets ``b`` at an edge of the tree
    ``tree`` is not trusted, and those of them where that is because
    ``b`` is an h-function's value at the clip. Its own values are
    looked at on the side of its range that makes its probability small
    (a left-censored value or an interval's upper end near 0, a
    right-censored value or an interval's lower end near 1); ``b`` only
    after the first tree, where it is a value of the row's own."""
    c = a["c"]
    low = onp.where(c == 2, a["uhi"], a["u"]) < _TAIL
    high = onp.where(c == 2, a["ulo"], a["u"]) > 1 - _TAIL
    flags = ((c == -1) | (c == 2)) & low | ((c == 1) | (c == 2)) & high
    clipped = onp.zeros(c.shape, dtype=bool)
    if tree > 1 and not b["censored"]:
        clipped = (c != 0) & ((b["u"] < _AT_CLIP) | (b["u"] > 1 - _AT_CLIP))
    return flags | clipped, clipped


def _rows_of(arg: dict, rows: Any) -> dict:
    """The rows ``rows`` of an argument (:func:`_arg`)."""
    out = {
        k: (v[rows] if isinstance(v, onp.ndarray) else v)
        for k, v in arg.items()
    }
    out["censored"] = bool(onp.any(out["c"] != 0))
    return out


def _fit_pair(family: Any, x: Any, y: Any, weights: Any) -> tuple | None:
    """``(theta, neg_ll)`` of the pair-copula ``family`` fitted to the
    pseudo-observations ``(x, y)`` (arrays, or arguments of
    :func:`_arg` with censored rows), or ``None`` where it has no finite
    likelihood there. The rows where an argument is not known (it is
    conditioned on a censored series) are left out."""
    dims = [a if isinstance(a, dict) else _as_dim(a) for a in (x, y)]
    usable = onp.ones(dims[0]["u"].shape, dtype=bool)
    for d in dims:
        if "known" in d:
            usable = usable & d["known"]
    if not usable.all():
        dims = [_rows_of(d, usable) for d in dims]
        weights = onp.asarray(weights, dtype=float)[usable]
    if _is_independence(family):
        # (0 on complete rows; a censored row's is the chance of its
        # range, which the other families' likelihoods include too)
        if not any(onp.any(d["c"] != 0) for d in dims):
            return onp.zeros(0), 0.0
        with onp.errstate(all="ignore"):
            value = float(family.neg_ll(onp.zeros(0), dims, weights))
        return (onp.zeros(0), value) if onp.isfinite(value) else None
    to_unbounded, to_bounded = family._bounds_transforms()
    with onp.errstate(all="ignore"):
        start = onp.asarray(
            to_unbounded(family._just_inside(family._init_theta(dims))),
            dtype=float,
        )
        if not onp.all(onp.isfinite(start)):
            return None
        res = minimize(
            lambda phi: family.neg_ll(to_bounded(phi), dims, weights),
            start,
            method="Nelder-Mead",
        )
    if not onp.isfinite(res.fun):
        return None
    return onp.asarray(to_bounded(res.x), dtype=float), float(res.fun)


class _Edge:
    """One pair-copula of a vine: its tree, the two series it joins and
    the series it conditions on (as the data's axes), its family and its
    place in the parameter vector."""

    def __init__(
        self, tree: int, pair: tuple, given: tuple, family: Any, start: int
    ) -> None:
        self.tree = tree
        self.pair = pair
        self.given = given
        self.family = family
        self.slice = slice(start, start + len(family.parameter_names))
        self.independent = _is_independence(family)

    @property
    def label(self) -> str:
        out = f"{self.pair[0]}_{self.pair[1]}"
        if self.given:
            out += "|" + "_".join(str(g) for g in self.given)
        return out

    def pdf(self, x: Any, y: Any, params: Any) -> Any:
        if self.independent:
            return onp.ones(onp.shape(x))
        return self.family.pdf(x, y, *params[self.slice])

    def first_given_second(self, x: Any, y: Any, params: Any) -> Any:
        if self.independent:
            return x
        return _clip(self.family.dv(x, y, *params[self.slice]))

    def second_given_first(self, x: Any, y: Any, params: Any) -> Any:
        if self.independent:
            return y
        return _clip(self.family.du(x, y, *params[self.slice]))

    def next_arg(self, x: dict, y: dict, params: Any, first: bool) -> dict:
        """The argument of the next tree: the first argument given the
        second (``first``) or the second given the first. A censored
        argument stays censored, its range carried through the
        h-function (which increases in it); one given a censored
        argument is not known in that row (``known``)."""
        target, other = (x, y) if first else (y, x)
        known = target["known"] & other["known"] & (other["c"] == 0)
        h = self.first_given_second if first else self.second_given_first

        def at(v: Any) -> Any:
            return (
                h(v, other["u"], params) if first else h(other["u"], v, params)
            )

        u = at(target["u"])
        if not target["censored"]:
            return _arg(onp.zeros(u.shape, dtype=int), u, u, u, known)
        interval = target["c"] == 2
        lo = hi = u
        if interval.any():
            lo = onp.where(interval, at(target["ulo"]), u)
            hi = onp.where(interval, at(target["uhi"]), u)
        return _arg(target["c"], u, lo, hi, known)

    def second_from(self, x: Any, w: Any, params: Any) -> Any:
        """The second argument ``y`` at which ``P(Y <= y | X = x)`` is
        ``w``."""
        if self.independent:
            return w
        return _clip(self.family._invert_du(x, w, params[self.slice]))


def _edge_pairs(kind: str, D: int) -> list:
    """Every edge as ``(tree, first, second)`` in positions of the order,
    tree by tree."""
    out: list = []
    for tree in range(1, D):
        if kind == "d":
            out.extend((tree, i, i + tree) for i in range(D - tree))
        else:
            out.extend((tree, tree - 1, k) for k in range(tree, D))
    return out


def _given(kind: str, first: int, second: int) -> range:
    """The positions an edge conditions on."""
    return range(first + 1, second) if kind == "d" else range(first)


class VineCopula(Copula):
    """A C- or D-vine of given pair-copula families: the copula of a
    model that ``Vine.fit`` and ``Vine.from_params`` return.

    Its parameters are the pair-copulas' in the order of the edges (tree
    by tree), each named by its family's parameter and its edge:
    ``theta_0_1`` for the pair of series 0 and 1, ``rho_0_2|1`` for the
    pair 0 and 2 given series 1.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Clayton, Frank, Gaussian, Vine
    >>> margins = [
    ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
    ... ]
    >>> model = Vine.from_params(
    ...     [2.0, 0.5, 3.0],
    ...     margins,
    ...     families=[[Clayton, Gaussian], [Frank]],
    ... )
    >>> model.copula
    D-vine copula of 3 series (order 0, 1, 2)
    >>> model.parameter_names
    ['theta_0_1', 'rho_1_2', 'theta_0_2|1']
    """

    name = "Vine"

    def __init__(self, kind: str, order: Any, families: list) -> None:
        self.kind = kind
        self.order = [int(d) for d in order]
        self.n_axes = D = len(self.order)
        self.edges: list[_Edge] = []
        self._at: dict = {}
        names: list = []
        bounds: list = []
        closed: list = []
        flat = [f for tree in families for f in tree]
        for (tree, first, second), family in zip(_edge_pairs(kind, D), flat):
            edge = _Edge(
                tree,
                (self.order[first], self.order[second]),
                tuple(self.order[g] for g in _given(kind, first, second)),
                family,
                len(names),
            )
            self.edges.append(edge)
            self._at[(first, second)] = edge
            for name in family.parameter_names:
                names.append(f"{name}_{edge.label}")
                if name in family.closed_bounds:
                    closed.append(names[-1])
            bounds.extend(family.bounds)
        self.parameter_names = names
        self.bounds = tuple(bounds)
        self.closed_bounds = tuple(closed)
        self.dependence_limits = {}
        self.independence_at = {}

    def __repr__(self) -> str:
        return (
            f"{self.kind.upper()}-vine copula of {self.n_axes} series "
            f"(order {', '.join(str(d) for d in self.order)})"
        )

    def _model_cls(self) -> Any:
        from ._nd_model import MultivariateCopulaModel

        return MultivariateCopulaModel

    def _saved(self) -> dict:
        return {
            "copula": "Vine",
            "axes": self.n_axes,
            "vine": {
                "structure": self.kind,
                "order": list(self.order),
                "families": [
                    [e.family.name, int(e.family.rotation)] for e in self.edges
                ],
            },
        }

    def describe(self, params: Any) -> list:
        """Each edge as a dictionary: its ``tree``, the ``pair`` of series
        it joins, the series it is ``given``, its ``family`` (and
        ``rotation``), its ``params`` and the ``kendall_tau`` of its
        pair-copula (of the pair itself in tree 1; given the conditioning
        series, for the vine's pair-copulas, in the later trees)."""
        params = onp.asarray(params, dtype=float)
        out = []
        for edge in self.edges:
            theta = params[edge.slice]
            out.append(
                {
                    "tree": edge.tree,
                    "pair": edge.pair,
                    "given": edge.given,
                    "family": edge.family.name,
                    "rotation": int(edge.family.rotation),
                    "params": theta.copy(),
                    "kendall_tau": (
                        0.0
                        if edge.independent
                        else float(edge.family.kendall_tau(*theta))
                    ),
                }
            )
        return out

    # -- the density -------------------------------------------------------
    def _log_density(self, U: Any, params: Any) -> Any:
        params = onp.asarray(params, dtype=float)
        V = _clip(U)[:, self.order]
        D = self.n_axes
        total = onp.zeros(V.shape[0])

        def add(edge: _Edge, x: Any, y: Any) -> None:
            nonlocal total
            if not edge.independent:
                with onp.errstate(divide="ignore"):
                    total = total + onp.log(
                        onp.asarray(edge.pdf(x, y, params), dtype=float)
                    )

        if self.kind == "d":
            # low[i]: v_i given the tree's window above it; high[i]: the
            # window's last series given the ones below it
            low = [V[:, i] for i in range(D)]
            high = list(low)
            for tree in range(1, D):
                new_low, new_high = [], []
                for i in range(D - tree):
                    edge = self._at[(i, i + tree)]
                    x, y = low[i], high[i + 1]
                    add(edge, x, y)
                    if tree < D - 1:
                        new_low.append(edge.first_given_second(x, y, params))
                        new_high.append(edge.second_given_first(x, y, params))
                low, high = new_low, new_high
        else:
            # w[k]: v_k given the roots so far
            w = [V[:, k] for k in range(D)]
            for root in range(D - 1):
                for k in range(root + 1, D):
                    edge = self._at[(root, k)]
                    y = w[k]
                    add(edge, w[root], y)
                    if root < D - 2:
                        w[k] = edge.second_given_first(w[root], y, params)
        return total

    def pdf(self, U: Any, *params: Any) -> Any:
        """The copula's density at the points ``U`` (one row per point, a
        column per series)."""
        return onp.exp(self._log_density(onp.atleast_2d(U), params))

    def _no_joint_probability(self, what: str) -> ValueError:
        return ValueError(
            f"A vine copula has no closed form for {what}: it is the "
            "integral of the density over all the series, which SurPyval "
            "does not compute. Estimate it from draws (the proportion of "
            "`model.random(size, random_state)` in the region), or fit a "
            "Gaussian or Student-t copula, which has it."
        )

    def cdf(self, U: Any, *params: Any) -> Any:
        """Not computed for a vine; raises a ``ValueError`` saying what to
        use."""
        raise self._no_joint_probability("its joint CDF")

    def _survival(self, U: Any, *params: Any) -> Any:
        raise self._no_joint_probability("its joint survival function")

    def conditional_cdf(
        self, U: Any, of: int, given: Any, params: Any
    ) -> npt.NDArray:
        """The conditional distributions the vine has in closed form:
        those of the last series of the order given all the others."""
        if of != self.order[-1] or set(given) != set(self.order[:-1]):
            raise ValueError(
                "A vine copula has a closed form for the conditional "
                "distribution of the last series of its order given all "
                f"the others only (of={self.order[-1]}); for another, fit "
                "the vine with that series last in `order`, or use a "
                "Gaussian or Student-t copula."
            )
        params = onp.asarray(params, dtype=float)
        V = _clip(U)[:, self.order]
        D = self.n_axes
        if self.kind == "d":
            low = [V[:, i] for i in range(D)]
            high = list(low)
            for tree in range(1, D):
                new_low, new_high = [], []
                for i in range(D - tree):
                    edge = self._at[(i, i + tree)]
                    x, y = low[i], high[i + 1]
                    new_low.append(edge.first_given_second(x, y, params))
                    new_high.append(edge.second_given_first(x, y, params))
                low, high = new_low, new_high
            return high[0]
        w = [V[:, k] for k in range(D)]
        for root in range(D - 1):
            for k in range(root + 1, D):
                w[k] = self._at[(root, k)].second_given_first(
                    w[root], w[k], params
                )
        return w[D - 1]

    def sample(
        self, size: int, params: Any, random_state: Any = None
    ) -> npt.NDArray:
        """``size`` draws from the copula (one row per draw), by the
        inverse Rosenblatt transform: each series in the order from a
        uniform and the series before it."""
        params = onp.asarray(params, dtype=float)
        rng = as_generator(random_state)
        D = self.n_axes
        P = rng.uniform(_U_CLIP, 1 - _U_CLIP, size=(size, D))
        V = onp.empty((size, D))
        V[:, 0] = P[:, 0]
        if self.kind == "d":
            low = {(0, 0): P[:, 0]}  # (i, k): v_i given v_{i+1..k}
            for k in range(1, D):
                value = P[:, k]  # v_k given v_{i..k-1}, for i = 0, 1, ...
                high = {}
                for i in range(k):
                    high[i] = value
                    value = self._at[(i, k)].second_from(
                        low[(i, k - 1)], value, params
                    )
                V[:, k] = value
                low[(k, k)] = high[k] = value
                for i in range(k - 1, -1, -1):
                    low[(i, k)] = self._at[(i, k)].first_given_second(
                        low[(i, k - 1)], high[i + 1], params
                    )
        else:
            for k in range(1, D):
                value = P[:, k]
                for root in range(k - 1, -1, -1):
                    value = self._at[(root, k)].second_from(
                        P[:, root], value, params
                    )
                V[:, k] = value
        U = onp.empty((size, D))
        U[:, self.order] = V
        return _clip(U)

    def kendall_tau(self, *params: float) -> Any:
        """Kendall's tau of each pair of series joined in the first tree
        (a matrix); ``nan`` for the other pairs, whose dependence is
        spread over several pair-copulas (``describe`` gives each
        pair-copula's own tau; estimate a pair's from draws)."""
        out = onp.full((self.n_axes, self.n_axes), onp.nan)
        onp.fill_diagonal(out, 1.0)
        for entry in self.describe(params):
            if entry["tree"] == 1:
                i, j = entry["pair"]
                out[i, j] = out[j, i] = entry["kendall_tau"]
        return out

    def spearman_rho(self, *params: float) -> Any:
        """Spearman's rho of each pair of series joined in the first tree
        (a matrix); ``nan`` for the other pairs, as :meth:`kendall_tau`."""
        out = onp.full((self.n_axes, self.n_axes), onp.nan)
        onp.fill_diagonal(out, 1.0)
        for edge in self.edges:
            if edge.tree == 1:
                theta = onp.asarray(params, dtype=float)[edge.slice]
                i, j = edge.pair
                out[i, j] = out[j, i] = (
                    0.0
                    if edge.independent
                    else float(edge.family.spearman_rho(*theta))
                )
        return out

    def tail_dependence(self, *params: float) -> tuple:
        """``(lambda_L, lambda_U)``, each a matrix with the coefficients
        of the pairs joined in the first tree; ``nan`` for the other
        pairs."""
        lower = onp.full((self.n_axes, self.n_axes), onp.nan)
        onp.fill_diagonal(lower, 1.0)
        upper = lower.copy()
        for edge in self.edges:
            if edge.tree == 1:
                theta = onp.asarray(params, dtype=float)[edge.slice]
                lam = (
                    (0.0, 0.0)
                    if edge.independent
                    else edge.family.tail_dependence(*theta)
                )
                i, j = edge.pair
                lower[i, j] = lower[j, i] = float(lam[0])
                upper[i, j] = upper[j, i] = float(lam[1])
        return lower, upper

    # -- the likelihood ----------------------------------------------------
    @property
    def ends(self) -> tuple:
        """The two series whose censored values are integrated in closed
        form (see :meth:`_censored_log_density`): a D-vine's first and
        last, a C-vine's last two. A censored value of another series is
        integrated by quadrature (:meth:`_integrated_log_density`)."""
        return _ends(self.kind, self.order)

    def _rows_loglik(self, params: Any, dims: list) -> Any:
        codes = onp.column_stack([d["c"] for d in dims])
        U = onp.column_stack([d["u"] for d in dims])
        logf = onp.column_stack([d["logf"] for d in dims])
        observed = codes == 0
        ll = onp.sum(onp.where(observed, logf, 0.0), axis=1)
        if observed.all():
            return ll + self._log_density(U, params)
        params = onp.asarray(params, dtype=float)
        lower = onp.column_stack([d["ulo"] for d in dims])
        upper = onp.column_stack([d["uhi"] for d in dims])
        patterns, which = onp.unique(observed, axis=0, return_inverse=True)
        which = onp.ravel(which)
        for p, pattern in enumerate(patterns):
            rows = onp.flatnonzero(which == p)
            if pattern.all():
                ll[rows] += self._log_density(U[rows], params)
                continue
            censored = set(onp.flatnonzero(~pattern).tolist())
            inner = sorted(censored - set(self.ends))
            if len(inner) > MAX_INNER_CENSORED:
                raise ValueError(
                    _too_many_inner(self.kind, self.order, codes[rows])
                )
            args = [
                _arg(
                    codes[rows, d], U[rows, d], lower[rows, d], upper[rows, d]
                )
                for d in range(self.n_axes)
            ]
            if inner:
                ll[rows] += self._integrated_log_density(args, params, inner)
            else:
                ll[rows] += self._closed_log_density(args, params)
        return ll

    def _closed_log_density(
        self, args: list, params: Any, skip: Any = None
    ) -> Any:
        """:meth:`_censored_log_density`, with each censored end
        integrated by the quadrature (:meth:`_integrated_log_density`)
        instead in the rows where its closed form is not trusted (a value
        carried for it within ``_TAIL`` of 0 or 1). The closed form
        clips the h-functions at ``1e-10``, which in the far tail floors
        the end's probability; the quadrature integrates the vine's
        density, which has no such floor.

        ``skip``, if given, is a function of the rows' upper bounds on
        their values (``bound`` of :meth:`_censored_log_density`) that
        is ``True`` where a row is negligible, so is left in closed form
        (:meth:`_integrate` passes it for its nodes)."""
        total, bound, tail = self._censored_log_density(
            args, params, tails=True
        )
        if not tail:
            return total
        ends = list(tail)
        flags = onp.column_stack([tail[e] for e in ends])
        redo = flags.any(axis=1)
        if skip is not None and redo.any():
            redo = redo & ~skip(bound)
        if not redo.any():
            return total
        total = onp.array(total, dtype=float)
        combos, which = onp.unique(flags[redo], axis=0, return_inverse=True)
        rows = onp.flatnonzero(redo)
        which = onp.ravel(which)
        for k, combo in enumerate(combos):
            picked = rows[which == k]
            over = [e for e, on in zip(ends, combo) if on]
            total[picked] = self._integrated_log_density(
                [_rows_of(a, picked) for a in args], params, over
            )
        return total

    def _conditionals(
        self, pos: int, known: dict, v: Any, params: Any
    ) -> list:
        """The conditional distribution functions of the series at the
        position ``pos`` of the order that the vine has in closed form
        given series of ``known`` (position: values, one per row), at
        the values ``v`` (rows by points): in a D-vine, given the run of
        known series before it and given the run after it; in a C-vine,
        given the known roots before it and, where all of those are
        known, given them and each known later series."""
        D = self.n_axes
        shape = v.shape

        def wide(u: Any) -> Any:
            return onp.broadcast_to(onp.asarray(u)[:, None], shape)

        out = []
        if self.kind == "d":
            a = pos
            while a - 1 in known:
                a -= 1
            b = pos
            while b + 1 in known:
                b += 1
            for start, stop in ((a, pos), (pos, b)):
                if start == stop:
                    continue
                low = [
                    v if i == pos else wide(known[i])
                    for i in range(start, stop + 1)
                ]
                high = list(low)
                for tree in range(1, stop - start + 1):
                    new_low, new_high = [], []
                    for i in range(stop - start + 1 - tree):
                        edge = self._at[(start + i, start + i + tree)]
                        x, y = low[i], high[i + 1]
                        new_low.append(edge.first_given_second(x, y, params))
                        new_high.append(edge.second_given_first(x, y, params))
                    low, high = new_low, new_high
                out.append(high[0] if stop == pos else low[0])
            return out
        m = 0
        while m < pos and m in known:
            m += 1
        later = (
            [k for k in range(pos + 1, D) if k in known] if m == pos else []
        )
        w = {k: wide(known[k]) for k in list(range(m)) + later}
        w[pos] = v
        for root in range(m):
            for k in w:
                if k > root:
                    w[k] = self._at[(root, k)].second_given_first(
                        w[root], w[k], params
                    )
        if m:
            out.append(w[pos])
        for k in later:
            out.append(
                self._at[(pos, k)].first_given_second(w[pos], w[k], params)
            )
        return out

    def _integrated_log_density(
        self, args: list, params: Any, over: Any, turn: Any = None
    ) -> Any:
        """The log of the vine's density integrated over the censored
        series of the rows ``args`` (as :meth:`_censored_log_density`),
        the series ``over`` by quadrature and the others (ends of the
        vine) in closed form.

        Each series of ``over`` is integrated in turn over its censoring
        range on its normal score ``z`` (``u = Phi(z)``), inside the
        integrals of the ones before it, by the 15-point Gauss-Kronrod
        rule on panels. The panels' ends are a fixed set of normal
        scores and, so that the panels are narrow where the density's
        mass is, quantiles of the series' conditional distributions
        given the series known so far (:meth:`_conditionals`: the
        observed ones and the ones integrated before it, at their
        nodes); these move smoothly with the parameters. A panel whose
        rule differs from the 7-point Gauss rule on the same nodes by
        more than ``_RTOL`` of the row's integral is halved, and its
        halves again (up to ``_DEPTH`` times), so the result is the
        integral to much less than that whichever panels were halved. At
        each node the series is a known value, and the rest of the row
        is :meth:`_censored_log_density`'s closed form. Rows with the
        same values are computed once. ``turn``, if given, is the order
        in which the series of ``over`` are integrated, the first
        outermost (by default the one with the most conditionals first)."""
        params = onp.asarray(params, dtype=float)
        D = self.n_axes
        place = {d: i for i, d in enumerate(self.order)}
        table = onp.column_stack(
            [args[d][k] for d in range(D) for k in ("c", "u", "ulo", "uhi")]
        )
        _, first, inverse = onp.unique(
            table, axis=0, return_index=True, return_inverse=True
        )
        inverse = onp.ravel(inverse)
        args = [_rows_of(a, first) for a in args]
        # the series in turn: the one with the most conditionals first
        left = [] if turn is not None else [int(d) for d in over]
        turn = [int(d) for d in turn] if turn is not None else []
        probe = onp.full((1, 1), 0.5)
        have = {
            place[d]: onp.full(1, 0.5)
            for d in range(D)
            if not args[d]["censored"]
        }
        while left:
            counts = [
                len(self._conditionals(place[d], have, probe, params))
                for d in left
            ]
            d = left.pop(int(onp.argmax(counts)))
            turn.append(d)
            have[place[d]] = onp.full(1, 0.5)
        total, flagged = self._integrate(args, turn, params)
        # (rows where the nodes whose end is not trusted in closed form
        # may hold more than _SHARE of the integral: those nodes' ends by
        # the quadrature too)
        rows = onp.flatnonzero(flagged > total + onp.log(_SHARE))
        # (the nodes left in closed form are those under a share of the
        # row's integral; the first pass's integral holds the floored
        # closed form, so it can be far too large, and the row is computed
        # again against the new integral until that holds it to _SHARE)
        while rows.size:
            reference = total[rows]
            total[rows] = self._integrate(
                [_rows_of(a, rows) for a in args],
                turn,
                params,
                reference + onp.log(_SHARE / _NODES),
            )[0]
            rows = rows[total[rows] < reference + onp.log1p(-_SHARE)]
        return total[inverse]

    def _integrate(
        self, point: list, turn: list, params: Any, cap: Any = None
    ) -> tuple:
        """The log of the integral over the series ``turn`` (the first
        outermost) of the vine's density at the rows ``point``, whose
        other censored series are in closed form; and the log of an upper
        bound on the part of it from the nodes where a censored end's
        closed form is not trusted (``_censored_log_density``'s
        ``tail``), -inf where there are none.

        With ``cap`` (each row's log of the most a node may add to it
        and be left so), such a node has its ends integrated by the
        quadrature (:meth:`_closed_log_density`) unless its bound times
        its weight is under the cap, and the bound is -inf; the cap of a
        row of the series inside is the row's less the log of the node's
        weight."""
        D = self.n_axes
        d = turn[0]
        size = point[d]["u"].shape[0]
        if size == 0:
            return onp.zeros(0), onp.zeros(0)
        place = {e: i for i, e in enumerate(self.order)}
        nodes, wk, wg = _KRONROD
        known = [e for e in range(D) if not point[e]["censored"]]
        grid_u = ndtr(_GRID)[None, :]
        panels = 1 + _BASE.size + 2 * _LEVELS.size
        step = max(1, _CHUNK // (panels * nodes.size))
        if size > step:
            parts = [
                self._integrate(
                    [_rows_of(a, slice(start, start + step)) for a in point],
                    turn,
                    params,
                    None if cap is None else cap[start : start + step],
                )
                for start in range(0, size, step)
            ]
            return (
                onp.concatenate([p[0] for p in parts]),
                onp.concatenate([p[1] for p in parts]),
            )
        a = point[d]
        lo = onp.where(a["c"] == 2, a["ulo"], a["u"])
        hi = onp.where(a["c"] == 2, a["uhi"], a["u"])
        lo = onp.where(a["c"] == -1, _U_CLIP, lo)
        hi = onp.where(a["c"] == 1, 1 - _U_CLIP, hi)
        zlo = ndtri(lo)[:, None]
        zhi = onp.maximum(ndtri(hi)[:, None], zlo)
        breaks = [onp.broadcast_to(_BASE, (size, _BASE.size))]
        v = onp.broadcast_to(grid_u, (size, _GRID.size))
        for W in self._conditionals(
            place[d], {place[e]: point[e]["u"] for e in known}, v, params
        ):
            breaks.append(_quantiles(W))
        edges = onp.sort(
            onp.concatenate(
                [
                    zlo,
                    onp.clip(onp.concatenate(breaks, axis=1), zlo, zhi),
                    zhi,
                ],
                axis=1,
            ),
            axis=1,
        )
        count = edges.shape[1] - 1
        row = onp.repeat(onp.arange(size), count)
        left, right = edges[:, :-1].ravel(), edges[:, 1:].ravel()
        keep = right > left
        row, left, right = row[keep], left[keep], right[keep]
        rest = [e for e in range(D) if e != d]
        closed = len(turn) == 1 and any(point[e]["censored"] for e in rest)
        total = onp.zeros(size)
        flagged = onp.zeros(size)
        shift: Any = None
        for depth in range(_DEPTH + 1):
            if row.size == 0:
                break
            width = right - left
            z = left[:, None] + width[:, None] * nodes[None, :]
            at = onp.repeat(row, nodes.size)
            here = [_rows_of(e, at) for e in point]
            u = ndtr(z).ravel()
            here[d] = _arg(onp.zeros(u.shape, dtype=int), u, u, u)
            bound = onp.full(z.size, -onp.inf)
            # (the log of the weight of a node's value in the row's)
            weight = (
                onp.log(width)[:, None]
                + onp.log(wk)[None, :]
                - 0.5 * z**2
                - 0.5 * onp.log(2 * onp.pi)
            )
            if len(turn) > 1:
                value, bound = self._integrate(
                    here,
                    turn[1:],
                    params,
                    (
                        None
                        if cap is None
                        else (cap[row][:, None] - weight).ravel()
                    ),
                )
            elif closed:
                value, top, tail = self._censored_log_density(
                    here, params, tails=True
                )
                bad = (
                    onp.any(list(tail.values()), axis=0)
                    if tail
                    else onp.zeros(z.size, dtype=bool)
                )
                if bad.any() and cap is not None:
                    least = cap[row][:, None] - weight

                    def skip(b: Any) -> Any:
                        return (b.reshape(z.shape) < least).ravel()

                    value = self._closed_log_density(here, params, skip)
                elif bad.any():
                    bound = onp.where(bad, top, -onp.inf)
            else:
                value = self._log_density(
                    onp.column_stack([e["u"] for e in here]), params
                )
            value = value.reshape(z.shape) - 0.5 * z**2
            value = onp.where(onp.isnan(value), -onp.inf, value)
            bound = bound.reshape(z.shape) - 0.5 * z**2
            bound = onp.where(onp.isnan(bound), onp.inf, bound)
            if shift is None:
                shift = onp.full(size, -onp.inf)
                onp.maximum.at(shift, row, value.max(axis=1))
                shift = onp.where(onp.isfinite(shift), shift, 0.0)
            f = onp.exp(value - shift[row][:, None])
            kronrod = width * (f @ wk)
            error = onp.abs(kronrod - width * (f @ wg))
            estimate = total + onp.bincount(row, kronrod, size)
            done = error <= _RTOL * estimate[row]
            if depth == _DEPTH:
                done[:] = True
            total = total + onp.bincount(row[done], kronrod[done], size)
            with onp.errstate(over="ignore"):
                # (the bound's own rule: Kronrod weights are positive)
                g = width * (onp.exp(bound - shift[row][:, None]) @ wk)
            flagged = flagged + onp.bincount(row[done], g[done], size)
            row, left, right = row[~done], left[~done], right[~done]
            middle = 0.5 * (left + right)
            row = onp.concatenate([row, row])
            left, right = (
                onp.concatenate([left, middle]),
                onp.concatenate([middle, right]),
            )
        if shift is None:  # (no row has a range of positive length)
            return onp.full(size, -onp.inf), onp.full(size, -onp.inf)
        with onp.errstate(divide="ignore"):
            constant = shift - 0.5 * onp.log(2 * onp.pi)
            return onp.log(total) + constant, onp.log(flagged) + constant

    def _censored_log_density(
        self, args: list, params: Any, tails: bool = False
    ) -> Any:
        """The log of the vine's density integrated over the censored
        series of the rows ``args`` (an argument per series, in the
        data's axes), all censored in the same series, each an end
        (:attr:`ends`).

        The density of the series is that of the others times, for each
        end, its conditional density given them; the two ends, given the
        series between them (the vine's last tree's conditioning set),
        have the last tree's pair-copula as their copula, with the
        conditional distributions given the series between as margins.
        So a censored end's edges in the earlier trees integrate out,
        and the last edge's term is the pair-copula's own censored
        likelihood (an h-function's difference, or a rectangle's mass),
        on the end's range carried through the h-functions of the trees
        before.

        With ``tails``, it returns ``(total, bound, tail)`` instead:
        ``bound`` is an upper bound on the log of each row's integral
        (:meth:`_tail_bound`); and ``tail`` maps each censored end (a
        series) to the rows where its closed form is not to be trusted:
        where a value carried for it (or the last edge's probability) is
        within ``_TAIL`` of 0 or 1, or an h-function's value it meets
        after the first tree is within ``_AT_CLIP`` of them
        (:func:`_edge_tail`). The h-functions' values are clipped at
        ``1e-10`` from 0 and 1, so in those rows the closed form can be
        off by far more than the quadrature's error
        (``_closed_log_density`` integrates the end by quadrature there
        instead)."""
        D = self.n_axes
        V = [args[d] for d in self.order]
        top = self.edges[-1]
        total = onp.zeros(V[0]["u"].shape)
        last = onp.zeros(V[0]["u"].shape)
        loose = onp.zeros(V[0]["u"].shape, dtype=bool)
        tail = {
            d: onp.zeros(V[0]["u"].shape, dtype=bool)
            for d in self.ends
            if args[d]["censored"]
        }

        def add(edge: _Edge, x: dict, y: dict, ox: int, oy: int) -> None:
            nonlocal total, last
            if tails:
                for a, b, o in ((x, y, ox), (y, x, oy)):
                    if a["censored"]:
                        flags, clipped = _edge_tail(a, b, edge.tree)
                        loose[:] = loose | clipped
                        tail[self.order[o]] |= flags
            if not (x["known"].all() and y["known"].all()):
                raise RuntimeError(
                    "a vine edge was given an argument conditioned on a "
                    "censored series; only the ends are censored in the "
                    "closed form"
                )
            if not (x["censored"] or y["censored"]):
                if not edge.independent:
                    with onp.errstate(divide="ignore"):
                        total = total + onp.log(
                            onp.asarray(
                                edge.pdf(x["u"], y["u"], params), dtype=float
                            )
                        )
            elif edge is top:
                last = edge.family._pair_loglik(params[edge.slice], x, y)
                total = total + last
                if tails:
                    for a, o in ((x, ox), (y, oy)):
                        if a["censored"]:
                            tail[self.order[o]] |= (a["c"] != 0) & (
                                last < onp.log(_TAIL)
                            )

        if self.kind == "d":
            low = list(V)
            high = list(V)
            for tree in range(1, D):
                new_low, new_high = [], []
                for i in range(D - tree):
                    edge = self._at[(i, i + tree)]
                    x, y = low[i], high[i + 1]
                    add(edge, x, y, i, i + tree)
                    if tree < D - 1:
                        new_low.append(edge.next_arg(x, y, params, first=True))
                        new_high.append(
                            edge.next_arg(x, y, params, first=False)
                        )
                low, high = new_low, new_high
        else:
            w = list(V)
            for root in range(D - 1):
                for k in range(root + 1, D):
                    edge = self._at[(root, k)]
                    add(edge, w[root], w[k], root, k)
                    if root < D - 2:
                        w[k] = edge.next_arg(
                            w[root], w[k], params, first=False
                        )
        if tails:
            bound = self._tail_bound(args, params, total, last, tail, loose)
            return total, bound, tail
        return total

    def _tail_bound(
        self,
        args: list,
        params: Any,
        total: Any,
        last: Any,
        tail: dict,
        loose: Any,
    ) -> Any:
        """The ``bound`` of :meth:`_censored_log_density` with ``tails``:
        an upper bound on the log of each row's integral, given its
        closed form ``total``, the last edge's term ``last``, the ends'
        ``tail`` rows and the rows ``loose`` where an h-function value an
        end met was at the clip."""
        # (the end's probability is at most 1, so the integral is at most
        # the closed form without the last edge's term; and at most
        # _SLACK times the closed form, or the closed form itself, below)
        interval = onp.zeros(total.shape, dtype=bool)
        for d in tail:
            interval |= args[d]["c"] == 2
        # (where only an end's own carried values are near 0 or 1, and
        # it is right or left censored, the clipping can only raise
        # its probability, so the closed form is itself a bound)
        slack = onp.where(interval | loose, onp.log(_SLACK), 0.0)
        near_value = total
        if interval.any():
            # (an interval's probability is at most that of the values
            # under its upper end, and of those over its lower end,
            # neither of which a clip can make 0)
            for side in (-1, 1):
                one = list(args)
                for d in tail:
                    a = dict(args[d])
                    on = a["c"] == 2
                    a["c"] = onp.where(on, side, a["c"])
                    a["u"] = onp.where(
                        on, a["uhi"] if side == -1 else a["ulo"], a["u"]
                    )
                    one[d] = a
                near_value = onp.where(
                    interval,
                    onp.minimum(
                        near_value if side == 1 else onp.inf,
                        self._censored_log_density(one, params),
                    ),
                    near_value,
                )
        bound = onp.minimum(total - last, near_value + slack)
        return bound

    def neg_ll(self, params: Any, dims: list, weights: npt.NDArray) -> float:
        params = onp.asarray(params, dtype=float)
        for value, (low, high) in zip(params, self.bounds):
            if (
                not onp.isfinite(value)
                or (low is not None and value < low)
                or (high is not None and value > high)
            ):
                return onp.inf
        with onp.errstate(all="ignore"):
            ll = self._rows_loglik(params, dims)
        total = -float(onp.sum(weights * ll))
        return total if onp.isfinite(total) else onp.inf

    def _bounds_transforms(self) -> tuple:
        parts = [
            (edge.slice, edge.family._bounds_transforms())
            for edge in self.edges
            if not edge.independent
        ]

        def convert(which: int) -> Any:
            def f(values: npt.NDArray) -> npt.NDArray:
                values = onp.asarray(values, dtype=float)
                out = onp.empty(values.shape)
                for sl, transforms in parts:
                    out[sl] = transforms[which](values[sl])
                return out

            return f

        return convert(0), convert(1)

    def _just_inside(self, theta: npt.NDArray) -> npt.NDArray:
        out = onp.array(theta, dtype=float)
        for edge in self.edges:
            if not edge.independent:
                out[edge.slice] = edge.family._just_inside(out[edge.slice])
        return out

    def _init_theta(self, dims: list) -> npt.NDArray:
        weights = onp.ones(len(dims[0]["u"]))
        return _sequential(
            self.kind,
            self.order,
            _args_of(dims),
            weights,
            [[e.family] for e in self.edges],
        )[1]

    def _warn_if_perfectly_dependent(
        self, data: Any, theta: npt.NDArray
    ) -> bool:
        from .elliptical_nd import _pair_view

        for i, j in itertools.combinations(range(self.n_axes), 2):
            sign, rows = _perfect_dependence(_pair_view(data, i, j))
            if not sign:
                continue
            word, relation = (
                ("concordant", "increasing")
                if sign > 0
                else ("discordant", "decreasing")
            )
            warn_no_maximum(
                f"the {rows} rows of series {i} and {j} are perfectly "
                f"{word} (Kendall's tau = {sign}), a dependence no "
                "pair-copula with a finite parameter has; the likelihood "
                "keeps increasing towards it, or peaks only where the "
                "fitted margins stop mapping one series exactly onto the "
                "other",
                "The reported parameters and the dependence measures "
                "derived from them are meaningless",
                f"series {j} is an {relation} function of series {i}: "
                "model that relationship directly, and fit the vine to "
                "the other series",
            )
            return True
        return False

    @takes_unit
    def fit(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        """Fit this vine (its order and families as they are) and its
        margins; ``Vine.fit`` chooses the order and the families and
        then calls it.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton, Frank, Gaussian, Vine
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> truth = Vine.from_params(
        ...     [2.0, 0.5, 3.0],
        ...     margins,
        ...     families=[[Clayton, Gaussian], [Frank]],
        ... )
        >>> X = truth.random(300, random_state=0)
        >>> model = truth.copula.fit(X, margins=[Weibull] * 3)
        >>> model.parameter_names
        ['theta_0_1', 'rho_1_2', 'theta_0_2|1']
        """
        from surpyval.multivariate.parametric.data import (
            MultivariateSurpyvalData,
        )

        data = x
        if not isinstance(x, MultivariateSurpyvalData):
            names = ("c", "n", "t", "margins", "how", "xl", "xr", "init")
            given = dict(zip(names, args))
            given.update(kwargs)
            data = MultivariateSurpyvalData(
                x,
                **{k: given.pop(k, None) for k in ("c", "n", "t", "xl", "xr")},
            )
            args, kwargs = (), given
        _check_data(data, self.order, self.kind)
        return Copula.fit(self, data, *args, **kwargs)


def _censored_axes(data: Any) -> list:
    """The series with a censored value in some row."""
    return [int(d) for d in onp.flatnonzero(onp.any(data.c != 0, axis=0))]


def _ends(kind: str, order: Any) -> tuple:
    """The two series of a vine with ``order`` that may be censored: a
    D-vine's first and last, a C-vine's last two (the pair its last tree
    joins, given all the others but neither of them in a D-vine)."""
    order = list(order)
    if kind == "d" or len(order) == 2:
        return (order[0], order[-1])
    return (order[-2], order[-1])


def _inner(kind: str, order: Any, c: Any) -> Any:
    """Each row's number of censored series away from the ends of a
    vine with ``order`` (``c`` the rows' censoring codes)."""
    ends = list(_ends(kind, order))
    away = [d for d in range(onp.shape(c)[1]) if d not in ends]
    return onp.sum(onp.asarray(c)[:, away] != 0, axis=1)


def _best_ends(c: Any, n: Any = None) -> tuple:
    """``(pair, over)``: the pair of series that, as a vine's ends, leaves
    the fewest rows (of censoring codes ``c``, counted by ``n``) with more
    censored series away from them than are integrated
    (``MAX_INNER_CENSORED``), then the fewest points of quadrature over
    the rows (the points of one series, with one conditional
    distribution, to the power of a row's censored series away from the
    ends), the first such pair in the axes' order; and the number of
    rows it leaves over that limit."""
    c = onp.asarray(c)
    D = c.shape[1]
    n = onp.ones(c.shape[0]) if n is None else onp.asarray(n, dtype=float)
    points = float((1 + _BASE.size + _LEVELS.size) * _KRONROD[0].size)
    best: tuple | None = None
    for pair in itertools.combinations(range(D), 2):
        away = [d for d in range(D) if d not in pair]
        inner = onp.sum(c[:, away] != 0, axis=1)
        cost = (
            float(onp.sum(n * (inner > MAX_INNER_CENSORED))),
            float(onp.sum(n * (points**inner - 1.0))),
        )
        if best is None or cost < best[0]:
            best = (cost, pair, int(onp.sum(inner > MAX_INNER_CENSORED)))
    assert best is not None
    return best[1], best[2]


def _too_many_inner(
    kind: str, order: Any, c: Any, n: Any = None, given: bool = True
) -> str:
    """The refusal of rows (censoring codes ``c``, counts ``n``) with
    more censored series away from the ends of a vine with ``order``
    than are integrated: the rows over the limit by their pattern of
    censored series, and what brings them within it. ``given`` is
    ``False`` where the user left out ``order`` (``order`` is then the
    fit's own, with the ends that leave the fewest such rows)."""
    c = onp.asarray(c)
    ends = _ends(kind, order)
    most = MAX_INNER_CENSORED
    over = _inner(kind, order, c) > most
    rows = int(over.sum())
    patterns, which, counts = onp.unique(
        c[over] != 0, axis=0, return_inverse=True, return_counts=True
    )
    which = onp.ravel(which)
    ranked = sorted(range(len(counts)), key=lambda k: (-counts[k], k))
    shown = []
    for k in ranked[:3]:
        series = [int(d) for d in onp.flatnonzero(patterns[k])]
        away = [d for d in series if d not in ends]
        shown.append(
            f"{int(counts[k])} censored in series {series} ({len(away)} "
            f"away from the ends: {away})"
        )
    if len(ranked) > 3:
        others = int(sum(counts[k] for k in ranked[3:]))
        shown.append(
            f"{others} in {len(ranked) - 3} other pattern(s) of censored "
            "series"
        )
    units = ""
    if n is not None:
        weight = float(onp.sum(onp.asarray(n, dtype=float)[over]))
        if weight != rows:
            units = f", {weight:g} units counting their n,"
    where = (
        "its first and last series (the ends of the path)"
        if kind == "d" or len(order) == 2
        else "its last two series"
    )
    limit = (
        f"A {kind.upper()}-vine takes a row with censored values in {where} "
        f"and in up to {most} of its other series. A censored row's "
        "likelihood is the vine's density integrated over its censored "
        "series: in closed form (through the h-functions) at the ends, and "
        "by a quadrature of one dimension per other censored series, which "
        f"is computed for up to {most}. "
    )
    elliptical = (
        "fit a Gaussian or Student-t copula (Gaussian.fit, StudentT.fit), "
        "which take rows with more censored series."
    )
    if not given:
        return (
            limit
            + "With `order` left out the fit puts at the ends the two series "
            f"that leave the fewest rows over that limit, series "
            f"{ends[0]} and {ends[1]}, and still {rows} row(s){units} "
            f"would be over it: {'; '.join(shown)}. No choice of the two "
            "ends brings every row within the limit, so no `order` does; "
            + elliptical
        )
    told = (
        limit + f"With the order {list(order)} (ends: series {ends[0]} and "
        f"{ends[1]}), {rows} row(s){units} are over the limit: "
        f"{'; '.join(shown)}. "
    )
    pair, left = _best_ends(c, n)
    if left:
        return (
            told + "No choice of the two ends brings every row within the "
            "limit, so no `order` does; " + elliptical
        )
    a, b = pair
    rest = [d for d in range(c.shape[1]) if d not in pair]
    example = [a] + rest + [b] if kind == "d" else rest + [a, b]
    return (
        told + f"Put series {a} and {b} at the ends of `order` (for example "
        f"{example}), which brings every row within the limit, or leave out "
        "`order` and the fit chooses such ends; or " + elliptical
    )


def _check_data(
    data: Any, order: Any = None, kind: str = "d", given: bool = True
) -> None:
    """A vine is fitted without truncation, to rows with up to
    ``MAX_INNER_CENSORED`` censored series away from the ends of its
    order, where given (``given`` is ``False`` where the order is the
    fit's own, the user having left it out)."""
    if onp.isfinite(data.t).any():
        raise ValueError(
            "A vine copula does not take truncated data (t): its "
            "likelihood divides by the vine's mass over the window, which "
            "is not computed. A copula of two series takes truncation: "
            "fit the series in pairs."
        )
    if order is None:
        return
    if (_inner(kind, order, data.c) > MAX_INNER_CENSORED).any():
        raise ValueError(
            _too_many_inner(kind, order, data.c, data.n, given=given)
        )


def _censored_ends(kind: str, data: Any) -> list:
    """The series a default order keeps at the vine's ends: the censored
    ones, where there are at most two; otherwise the pair of
    :func:`_best_ends`."""
    censored = _censored_axes(data)
    if len(censored) <= 2:
        return censored
    return list(_best_ends(data.c, data.n)[0])


def _args_of(dims: list) -> list:
    """Each prepared dimension (``Copula._prepare_dim``) as a vine's
    argument (:func:`_arg`)."""
    return [_arg(d["c"], d["u"], d["ulo"], d["uhi"]) for d in dims]


def _sequential(
    kind: str, order: list, args: list, weights: Any, choices: list
) -> tuple:
    """The families and parameters of a vine fitted tree by tree to the
    pseudo-observations ``args`` (one :func:`_arg` per series): each
    edge, in turn, the candidate of its ``choices`` (one list of
    families per edge) with the lowest AIC on the arguments the trees
    before it give. A censored series' arguments stay censored, so each
    of its edges is fitted to the pair-copula's censored likelihood of
    the series given the ones before it; an edge given a censored series
    is fitted to the rows that observe that series (in the others its
    arguments have no value), and one with no such row is the
    independence copula where that is a choice, or else its first choice
    at a start that does not use the data. ``(families, theta)``."""
    V = [args[d] for d in order]
    D = len(V)
    chosen: list = []
    thetas: list = []
    queue = iter(choices)

    def select(x: dict, y: dict) -> tuple:
        best: tuple | None = None
        options = next(queue)
        if not onp.any((x["known"] & y["known"]) & (weights > 0)):
            family = next(
                (f for f in options if _is_independence(f)), options[0]
            )
            start = family._just_inside(Copula._init_theta(family, []))
            best = (0.0, family, onp.asarray(start, dtype=float))
            options = []
        for family in options:
            fitted = _fit_pair(family, x, y, weights)
            if fitted is None:
                continue
            aic = 2.0 * len(fitted[0]) + 2.0 * fitted[1]
            if best is None or aic < best[0]:
                best = (aic, family, fitted[0])
        if best is None:
            raise ValueError(
                "No pair-copula candidate has a finite likelihood on one "
                "of the vine's pairs; add the Independence copula to "
                "`candidates`."
            )
        chosen.append(best[1])
        thetas.append(best[2])
        edge = _Edge(0, (0, 1), (), best[1], 0)
        return edge, best[2]

    if kind == "d":
        low = list(V)
        high = list(V)
        for tree in range(1, D):
            new_low, new_high = [], []
            for i in range(D - tree):
                x, y = low[i], high[i + 1]
                edge, theta = select(x, y)
                new_low.append(edge.next_arg(x, y, theta, first=True))
                new_high.append(edge.next_arg(x, y, theta, first=False))
            low, high = new_low, new_high
    else:
        w = list(V)
        for root in range(D - 1):
            for k in range(root + 1, D):
                edge, theta = select(w[root], w[k])
                w[k] = edge.next_arg(w[root], w[k], theta, first=False)
    theta = onp.concatenate(thetas) if thetas else onp.zeros(0)
    return chosen, theta


def _default_order(
    kind: str, U: Any, observed: Any = None, ends: Any = ()
) -> list:
    """The order by strongest absolute Kendall's tau (over the rows that
    observe both series of a pair): for a C-vine, each root in turn the
    series with the largest sum of ``|tau|`` with the ones left; for a
    D-vine, the path with the largest sum of ``|tau|`` between neighbours
    (every path up to eight series, then from the strongest pair by
    nearest neighbour). Ties go to the lower axis. The series in
    ``ends`` (at most two: :func:`_censored_ends`) are kept at the ends
    of a D-vine's path, or last in a C-vine's order."""
    from scipy.stats import kendalltau

    D = U.shape[1]
    if observed is None:
        observed = onp.ones(U.shape, dtype=bool)
    ends = [int(e) for e in ends]
    tau = onp.zeros((D, D))
    for i, j in itertools.combinations(range(D), 2):
        both = observed[:, i] & observed[:, j]
        value = (
            kendalltau(U[both, i], U[both, j]).statistic
            if both.sum() >= 3
            else onp.nan
        )
        tau[i, j] = tau[j, i] = abs(value) if onp.isfinite(value) else 0.0
    if kind == "c":
        order: list = []
        for group in ([d for d in range(D) if d not in ends], sorted(ends)):
            left = list(group)
            rest = [d for d in range(D) if d not in order]
            while left:
                sums = [sum(tau[d, e] for e in rest if e != d) for d in left]
                d = left.pop(int(onp.argmax(sums)))
                order.append(d)
                rest.remove(d)
        return order
    if D <= _EXHAUSTIVE_ORDER:
        best: tuple | None = None
        for path in itertools.permutations(range(D)):
            if path[0] > path[-1]:
                continue  # (a path and its reverse are one vine)
            if not set(ends) <= {path[0], path[-1]}:
                continue
            total = sum(tau[a, b] for a, b in zip(path, path[1:]))
            if best is None or total > best[0] + 1e-12:
                best = (total, path)
        assert best is not None
        return list(best[1])
    if ends:
        line = [ends[0]]
        left = [d for d in range(D) if d not in ends]
        while left:
            d = max(left, key=lambda e: (tau[line[-1], e], -e))
            line.append(d)
            left.remove(d)
        return line + ends[1:]
    a, b = onp.unravel_index(int(onp.argmax(tau)), tau.shape)
    line = [int(min(a, b)), int(max(a, b))]
    left = [d for d in range(D) if d not in line]
    while left:
        choices = [(tau[line[0], d], 0, d) for d in left]
        choices += [(tau[line[-1], d], 1, d) for d in left]
        _, end, d = max(choices, key=lambda e: (e[0], -e[2]))
        line = [d] + line if end == 0 else line + [d]
        left.remove(d)
    return line


def _check_order(order: Any, D: int) -> list:
    try:
        out = [int(d) for d in order]
    except (TypeError, ValueError):
        out = []
    if sorted(out) != list(range(D)):
        raise ValueError(
            f"order must be the {D} axes 0 to {D - 1}, each once, in the "
            f"vine's order; got {order!r}."
        )
    return out


def _is_family(value: Any) -> bool:
    return isinstance(value, Copula) and not isinstance(value, VineCopula)


def _edge_choices(
    families: Any, candidates: Any, truncate: Any, kind: str, D: int
) -> list:
    """One list of candidate families per edge, tree by tree."""
    from .archimedean import Independence

    edges = _edge_pairs(kind, D)
    if truncate is not None and (
        isinstance(truncate, bool)
        or not isinstance(truncate, (int, onp.integer))
        or not 1 <= truncate <= D - 1
    ):
        raise ValueError(
            f"truncate must be a number of trees, 1 to {D - 1}, got "
            f"{truncate!r}."
        )
    if candidates is not None:
        candidates = list(candidates)
        if not candidates or not all(_is_family(c) for c in candidates):
            raise ValueError(
                "candidates must be a list of bivariate copula families, "
                "e.g. [Independence, Gaussian, Clayton, "
                "Clayton.rotated(180)]."
            )
    if families is None:
        pool = default_candidates() if candidates is None else candidates
        out = [list(pool) for _ in edges]
    else:
        if candidates is not None:
            raise ValueError(
                "Give families (each edge's pair-copula) or candidates "
                "(the families to choose among by AIC), not both."
            )
        if _is_family(families):
            out = [[families] for _ in edges]
        else:
            trees = [list(t) if not _is_family(t) else [t] for t in families]
            sizes = [D - tree for tree in range(1, D)]
            if truncate is not None:
                trees = (
                    trees[:truncate]
                    + [[Independence] * size for size in sizes[truncate:]][
                        len(trees[truncate:]) * 0 :
                    ]
                )
                trees = trees[: D - 1]
            if [len(t) for t in trees] != sizes or not all(
                _is_family(f) for t in trees for f in t
            ):
                raise ValueError(
                    f"families must be one bivariate copula family, or a "
                    f"list per tree of the {D - 1} trees with a family "
                    f"per edge ({sizes} edges, e.g. [[Clayton, Gaussian], "
                    f"[Frank]] for three series); got {families!r}."
                )
            out = [[f] for t in trees for f in t]
    if truncate is not None:
        out = [
            choice if tree <= truncate else [Independence]
            for (tree, _, _), choice in zip(edges, out)
        ]
    return out


def _as_trees(flat: list, D: int) -> list:
    """A flat list of families (edge by edge) as a list per tree."""
    out, start = [], 0
    for tree in range(1, D):
        out.append(flat[start : start + D - tree])
        start += D - tree
    return out


@refuses_fit_bayes(
    "Vine",
    (
        "no Bayesian target is written for a vine: its parameters are every "
        "pair copula's and every margin's, fitted in stages (a "
        "pseudo-likelihood whose posterior would leave the earlier stages' "
        "uncertainty out)"
    ),
    "Use fit and its bounds; each margin alone has a Bayesian fit "
    "(Weibull.fit_bayes).",
)
class VineFitter:
    """Vine (pair-copula) copulas of two or more series: ``Vine``.

    A vine builds the dependence among ``D`` series from bivariate
    copulas, one per pair of series, so that each pair has its own kind
    of dependence (see the module's description, and "Vines" in the
    multivariate guide). ``Vine.fit`` chooses the order of the series and
    each pair-copula's family, unless they are given, and fits the
    pair-copulas' parameters and the margins.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Clayton, Frank, Gaussian, Vine
    >>> margins = [
    ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
    ... ]
    >>> truth = Vine.from_params(
    ...     [2.0, 0.5, 3.0],
    ...     margins,
    ...     families=[[Clayton, Gaussian], [Frank]],
    ... )
    >>> X = truth.random(300, random_state=0)
    >>> model = Vine.fit(X, margins=[Weibull] * 3, order=[0, 1, 2])
    >>> [(edge["family"], edge["rotation"]) for edge in model.edges]
    [('Joe', 180), ('Gaussian', 0), ('Frank', 0)]

    (The survival Joe copula, whose lower-tail dependence is like the
    Clayton's, has the lower AIC on the first pair of these draws.)
    """

    name = "Vine"

    def __repr__(self) -> str:
        return "Vine copula"

    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        margins: Any = None,
        how: str = "IFM",
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        structure: str = "d",
        families: Any = None,
        order: Any = None,
        truncate: int | None = None,
        candidates: Any = None,
    ) -> Any:
        """Fit a vine copula and its margins to multivariate data, fully
        observed or censored in any of the series.

        The margins are fitted first. Then, on their probabilities, the
        vine is fitted tree by tree: each pair-copula in turn, on the
        arguments the trees before it give, choosing its family by AIC
        where it is not given (a pair-copula given a censored series,
        on the rows that observe that series). Those estimates start
        the maximum likelihood search over all the pair-copulas'
        parameters together (``how="IFM"``), or over them and the
        margins' (``how="MLE"``).

        Parameters
        ----------
        x, c, n, t, xl, xr
            Multivariate survival data, or a ``MultivariateSurpyvalData``
            as ``x``, with ``D >= 2`` axes. Right, left and interval
            censoring is taken in any series. A censored row's
            likelihood is the vine's density integrated over the row's
            censored series: in closed form for the series at the ends
            of the vine's order (a D-vine's first and last series, a
            C-vine's last two), and by a quadrature of one dimension for
            each other censored series (to 1e-8 in the row's
            log-likelihood; an end far in the tail, where the closed
            form's clipping would floor its probability, is integrated
            by the quadrature too, at a higher cost, see the module's
            description). A row may have up to two censored series
            away from the ends (four censored series with both ends);
            more is refused, saying to put the series censored together
            at the ends or to fit a Gaussian or Student-t copula. A row
            with one costs a few hundred evaluations of the density and
            a row with two tens of thousands (rows with the same values
            are computed once), so a fit with many rows of two is slow.
            Truncation is refused.
        margins : sequence of length D
            A distribution to fit, or a fitted model, per series.
        how : {"IFM", "MLE"}
            The margins first and then the vine (the default), or all the
            parameters jointly.
        structure : {"d", "c"}, optional
            A D-vine (a path through the series; the default) or a C-vine
            (a root series per tree). With three series the two are the
            same vines.
        families : Copula or list of lists, optional
            The pair-copulas: one family for every edge, or a list per
            tree with a family per edge, in the order of the edges
            (``[[Clayton, Gaussian], [Frank]]`` for three series; a
            rotated family as ``Clayton.rotated(180)``). By default each
            edge's family is chosen by AIC among ``candidates``.
        order : sequence of int, optional
            The order of the series in the vine (a D-vine's path; a
            C-vine's roots, tree by tree). By default the order of
            strongest absolute Kendall's tau: the D-vine path with the
            largest sum between neighbours, or C-vine roots each with
            the largest sum with the series left; with censored
            series, the best such order with them at the ends (with
            more than two censored series, the two at the ends are the
            pair that leaves the fewest rows with more than two
            censored series elsewhere, then the least to integrate).
        truncate : int, optional
            Keep the pair-copulas of the first ``truncate`` trees and
            make the later ones independence copulas (the series are
            then conditionally independent given enough of the others).
        candidates : list of Copula, optional
            The families chosen among by AIC. By default the
            independence copula and every built-in family, the Clayton,
            Gumbel and Joe in each rotation.

        Returns
        -------
        CopulaModel
            A model whose points are ``(x_1, ..., x_D)`` rows, with
            ``pdf``, ``random``, ``edges`` (each pair-copula's family,
            parameters and Kendall's tau), ``aic``, ``covariance``,
            ``standard_errors`` and ``param_cb``. A vine has no closed
            form for the joint ``sf`` and ``cdf``: they refuse, saying
            to estimate them from ``random``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton, Frank, Gaussian, Vine
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> truth = Vine.from_params(
        ...     [2.0, 0.5, 3.0],
        ...     margins,
        ...     families=[[Clayton, Gaussian], [Frank]],
        ... )
        >>> X = truth.random(300, random_state=0)
        >>> model = Vine.fit(
        ...     X,
        ...     margins=[Weibull] * 3,
        ...     order=[0, 1, 2],
        ...     families=[[Clayton, Gaussian], [Frank]],
        ... )
        >>> model.parameter_names
        ['theta_0_1', 'rho_1_2', 'theta_0_2|1']
        >>> model.params.round(1)
        array([1.9, 0.5, 3.4])
        """
        from surpyval.multivariate.parametric.data import (
            MultivariateSurpyvalData,
        )

        check_option("structure", structure, STRUCTURES)
        check_option("how", how, ("IFM", "MLE"))
        if isinstance(x, MultivariateSurpyvalData):
            given = [
                k
                for k, v in (
                    ("c", c),
                    ("n", n),
                    ("t", t),
                    ("xl", xl),
                    ("xr", xr),
                )
                if v is not None
            ]
            if given:
                raise ValueError(
                    "x is a MultivariateSurpyvalData, which holds the "
                    f"data: leave out {', '.join(given)} (they go in the "
                    "data)."
                )
            data = x
        else:
            data = MultivariateSurpyvalData(x, c=c, n=n, t=t, xl=xl, xr=xr)
        D = data.D
        if order is not None:
            order = _check_order(order, D)
        _check_data(data, order, structure)
        if order is None:
            ends = _censored_ends(structure, data)
            inner = onp.sum(
                data.c[:, [d for d in range(D) if d not in ends]] != 0,
                axis=1,
            )
            if (inner > MAX_INNER_CENSORED).any():
                # (no pair of ends leaves fewer such rows)
                rest = [d for d in range(D) if d not in ends]
                _check_data(
                    data,
                    (
                        [ends[0]] + rest + [ends[1]]
                        if structure == "d"
                        else rest + ends
                    ),
                    structure,
                    given=False,
                )
        margins = _check_margins(margins, D, fitted_only=False)
        choices = _edge_choices(families, candidates, truncate, structure, D)
        probe = VineCopula(
            structure, range(D), _as_trees([c[0] for c in choices], D)
        )
        models = probe._fit_margins(margins, data)
        dims = [
            probe._prepare_dim(models[d], *data.dimension(d)) for d in range(D)
        ]
        if order is None:
            order = _default_order(
                structure,
                onp.column_stack([d["u"] for d in dims]),
                onp.column_stack([d["c"] == 0 for d in dims]),
                ends,
            )
        chosen, theta = _sequential(
            structure,
            order,
            _args_of(dims),
            onp.asarray(data.n, dtype=float),
            choices,
        )
        vine = VineCopula(structure, order, _as_trees(chosen, D))
        init = vine._just_inside(theta) if theta.size else None
        return Copula.fit(vine, data, margins=margins, how=how, init=init)

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_cols: list[str],
        c_cols: list[str] | None = None,
        n_col: str | None = None,
        xl_cols: list[str] | None = None,
        xr_cols: list[str] | None = None,
        tl_cols: list[str] | None = None,
        tr_cols: list[str] | None = None,
        **fit_options: Any,
    ) -> Any:
        """Fit a vine copula and its margins to the columns of a
        :class:`pandas.DataFrame`: the arguments of a copula's
        ``fit_from_df`` (``x_cols``, a column per series, and
        ``n_col``), then the options of :meth:`fit`.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton, Vine
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> X = Vine.from_params(
        ...     [2.0, 1.0, 0.5], margins, families=Clayton
        ... ).random(200, random_state=0)
        >>> df = pd.DataFrame(X, columns=["pump", "motor", "seal"])
        >>> model = Vine.fit_from_df(
        ...     df,
        ...     x_cols=["pump", "motor", "seal"],
        ...     margins=[Weibull] * 3,
        ...     families=Clayton,
        ...     order=[0, 1, 2],
        ... )
        >>> model.parameter_names
        ['theta_0_1', 'theta_1_2', 'theta_0_2|1']
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return Copula.fit_from_df(
            self,
            df,
            x_cols,
            c_cols=c_cols,
            n_col=n_col,
            xl_cols=xl_cols,
            xr_cols=xr_cols,
            tl_cols=tl_cols,
            tr_cols=tr_cols,
            **fit_options,
        )

    @takes_unit
    def from_params(
        self,
        params: Any,
        margins: Any,
        structure: str = "d",
        families: Any = None,
        order: Any = None,
    ) -> Any:
        """The vine model of known parameters and margins, without
        fitting.

        Parameters
        ----------
        params : array like
            The pair-copulas' parameters, edge by edge (tree by tree),
            each family's own (none for an independence copula, ``rho``
            and ``nu`` for a Student-t).
        margins : sequence of fitted models
            One per series, each with ``ff`` and ``df``.
        structure : {"d", "c"}, optional
            A D-vine (the default) or a C-vine.
        families : Copula or list of lists
            The pair-copulas, as for :meth:`fit`. Required.
        order : sequence of int, optional
            The order of the series in the vine; by default the axes'
            own.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Clayton, Frank, Gaussian, Vine
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> model = Vine.from_params(
        ...     [2.0, 0.5, 3.0],
        ...     margins,
        ...     families=[[Clayton, Gaussian], [Frank]],
        ... )
        >>> model.pdf([[8.0, 15.0, 25.0]]).round(8)
        array([0.00020343])
        >>> for e in model.edges:
        ...     print(e["pair"], e["given"], e["family"])
        (0, 1) () Clayton
        (1, 2) () Gaussian
        (0, 2) (1,) Frank
        """
        check_option("structure", structure, STRUCTURES)
        if not isinstance(margins, (list, tuple)):
            margins = _check_margins(margins, 2, fitted_only=True)
        D = len(margins)
        margins = _check_margins(margins, D, fitted_only=True)
        if families is None:
            raise ValueError(
                "families must be given: one bivariate copula family for "
                "every edge, or a list per tree with a family per edge, "
                "e.g. [[Clayton, Gaussian], [Frank]] for three series."
            )
        choices = _edge_choices(families, None, None, structure, D)
        order = _check_order(range(D) if order is None else order, D)
        vine = VineCopula(
            structure, order, _as_trees([c[0] for c in choices], D)
        )
        params = vine._check_params(params)
        return vine._model_cls()(vine, params, margins, data=None, how="given")


Vine = VineFitter()


def restored(model_dict: dict) -> VineCopula:
    """The vine of a saved model."""
    saved = model_dict["vine"]
    families = _families()
    flat = []
    for name, rotation in saved["families"]:
        if name not in families:
            raise ValueError(
                f"Unknown copula family {name!r} in a saved vine; expected "
                f"one of {sorted(families)}."
            )
        flat.append(families[name].rotated(int(rotation)))
    D = int(model_dict["axes"])
    return VineCopula(saved["structure"], saved["order"], _as_trees(flat, D))
