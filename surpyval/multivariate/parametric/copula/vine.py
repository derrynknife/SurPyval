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
censored series, each over its range (to 0 or 1 where it is left- or
right-censored). At the vine's *ends* (a D-vine's first and last
series, a C-vine's last two) the integral is in closed form, through the
h-functions (``VineCopula._censored_log_density``). A censored series
anywhere else is integrated by quadrature
(``VineCopula._integrated_log_density``): an adaptive Gauss-Kronrod rule
on the series' normal score, nested for two such series in a row, which
is the most a row may have (``MAX_INNER_CENSORED``).

Every value the likelihood carries through the h-functions is a normal
score (``u = Phi(z)``), and each built-in family's density and
h-functions are evaluated on that scale (``_scores``), which keeps the
relative accuracy of ``u`` and of ``1 - u`` however near 0 or 1 a value,
or a conditional probability carried through the trees, is. (On the
probability scale they were clipped at ``1e-10``: far in the tail an
end's closed form floored its probability, rows were off by up to
hundreds in the log-likelihood, and a value censored below the clip gave
``-inf`` at every parameter.) A family that is not built in is evaluated
on the probability scale, clipped as before. Scores are carried to
``Z_CAP`` (1e6), so a row as unlikely as ``exp(-4e8)`` keeps a finite
log-likelihood; the quadrature keeps its sums in logs.

The quadrature's panels are placed at the series' conditional
quantiles given the known series on one side of it at a time; where a
row's peak is narrower than they are, or elsewhere (two censored series
next to a nearly degenerate pair-copula make a ridge ``sqrt(1 - rho^2)``
wide; a row far in a tail has its mass beyond the fixed ends, or in a
layer at the end of its range), the first pass's nodes show it, and the
row is integrated again with panels about its peak (``_peaks``); a
panel whose integrand rises steeply past its outermost node towards an
end is split near that end.

Measured, in a row's log-likelihood (16 and 17 Dec 2026): Gaussian
vines against the exact Gaussian copula, 384 rows censored at an end,
away from the ends or both (left, right and interval, the chance of the
censored range from 1e-3 to 1e-12, correlations to 0.95), within
1.1e-12; 192 rows with values from 1e-9 to 1 - 1e-9, within 1.0e-11;
two censored series away from the ends next to a partial correlation
within 1e-3 to 1e-9 of 1 (Kendall's tau 0.97 to 0.99997), within 2e-8
on ordinary rows and, on rows whose log-likelihood is below -100,
within 1e-6 (4e-10 relative); with two or three partial correlations
that near 1 at once no accuracy is claimed (10 of 208 rows were beyond
2e-8, by up to 2e-3, and a row was seen off by about 1); vines of the
other families against ``scipy.integrate``, within
3.4e-13 (36 rows of three-series vines of every built-in family and
rotation, Kendall's tau to 0.95, one or two censored series); Clayton
vines with the parameters of the multivariate Clayton copula against
its closed form, two censored series away from the ends, within 1e-9 to
a Kendall's tau of 0.9999. The quadrature's own tolerance, 1e-8 of a
row's integral on each panel, is the accuracy stated. For a row with
two censored series away from the ends next to a nearly degenerate
pair-copula in any other vine there is no exact reference, only the
agreement of the two orders of nesting, which bounds neither: within
4e-8 to a Kendall's tau of 0.995, up to 0.2 apart at 0.999 (a Clayton
and a Gaussian pair-copula in the last tree with an interval-censored
series). ``Vine.fit`` warns where the fitted vine has a pair-copula
beyond 0.995 and the data such rows.
Truncation is not taken.
"""

from __future__ import annotations

import itertools
import warnings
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
from surpyval.utils.warnings import caller_stacklevel

from . import _scores
from ._scores import _log_diff_ndtr
from .copula import (
    _U_CLIP,
    Copula,
    _check_margins,
    _is_nonparametric,
    _perfect_dependence,
)

#: The shapes of vine.
STRUCTURES = ("d", "c")
# Above this many series the best path of a D-vine is found greedily
_EXHAUSTIVE_ORDER = 8
# How far inside an end of a pair-copula's family a search that
# stopped there is tried again (``VineCopula._off_its_ends``), and the
# least gain in log-likelihood that starts one
_OFF_THE_END = (1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3)
_GAIN = 1e-6

#: The most censored series away from the vine's ends that one row may
#: have: each is a dimension of the row's quadrature
#: (``VineCopula._integrated_log_density``).
MAX_INNER_CENSORED = 2
# The quadrature over a censored series away from the ends, on its normal
# score: the 15-point Gauss-Kronrod rule on each panel, the panels' ends at
# the normal scores ``_BASE`` and at the quantiles of the levels
# ``Phi(_LEVELS)`` of the series' conditional distributions given known
# series, read off the grid ``_GRID`` of its normal scores, and an
# unbounded end of the range a panel of its own (``_quad_log``); a panel
# whose rule differs from the 7-point Gauss rule it contains by more than
# ``_RTOL`` of the row's integral is halved, up to ``_DEPTH`` times.
# (nine fixed ends, 1.6 apart: with five, 3.2 apart, a peak 0.01 wide far
# in the tail sat inside one panel whose two rules agreed while missing
# part of it, 3e-8 off in the log; 16 Dec 2026)
_BASE = onp.linspace(-6.4, 6.4, 9)
_LEVELS = onp.array([-4.0, -1.5, 0.0, 1.5, 4.0])
_GRID = onp.linspace(-10.0, 10.0, 41)
_RTOL = 1e-8
_DEPTH = 10
# The most points of the vine's density evaluated at once
_CHUNK = 200_000
# The top pair-copula's mass over a rectangle (two censored ends) is the
# family's closed form (its quadrants) where every finite end of the
# rectangle is within this normal score of 0 (a probability at least 3e-5
# from 0 and 1, which the probability scale holds to 4e-12) and the mass
# is at least ``_RECT_SHARE`` of the largest quadrant it is a difference
# of (the quadrants are good to about 1e-16, so it keeps about 12
# digits); elsewhere it is integrated (``VineCopula._rectangle``). The
# Gaussian copula's quadrants (scipy's bivariate normal) put a rectangle
# whose mass was 1e-6 of its largest quadrant 2.5e-9 off in the log.
_RECT_Z = 4.0
_RECT_SHARE = 1e-3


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


def _rows_of(arg: dict, rows: Any) -> dict:
    """The rows ``rows`` of an argument (:func:`_arg`)."""
    out = {
        k: (v[rows] if isinstance(v, onp.ndarray) else v)
        for k, v in arg.items()
    }
    out["censored"] = bool(onp.any(out["c"] != 0))
    return out


def _zarg(c: Any, z: Any, lo: Any, hi: Any, known: Any = True) -> dict:
    """An argument of a pair-copula on the normal-score scale (for the
    likelihood): each row's score ``z`` where it is observed (``c`` of
    0), or the range ``[lo, hi]`` of scores it is known to lie in (an
    end at ``-inf`` or ``inf`` where the range reaches 0 or 1).
    ``known`` is ``False`` where the argument is conditioned on a
    censored series, and so has no value (the closed form never uses
    such an argument)."""
    c = onp.asarray(c, dtype=int)
    return {
        "c": c,
        "z": onp.asarray(z, dtype=float),
        "lo": onp.asarray(lo, dtype=float),
        "hi": onp.asarray(hi, dtype=float),
        "known": onp.broadcast_to(onp.asarray(known, dtype=bool), c.shape),
        "censored": bool(onp.any(c != 0)),
    }


def _zrows(arg: dict, rows: Any) -> dict:
    """The rows ``rows`` of an argument (:func:`_zarg`)."""
    return _zarg(
        arg["c"][rows],
        arg["z"][rows],
        arg["lo"][rows],
        arg["hi"][rows],
        arg["known"][rows],
    )


def _zargs(c: Any, U: Any, lo: Any = None, hi: Any = None) -> list:
    """The arguments (:func:`_zarg`, one per series) of the rows ``U``
    (probabilities, not clipped) with censoring codes ``c``: a value
    left-censored at ``u`` lies in ``(0, u]``, right-censored in ``[u,
    1)`` and interval-censored in ``[lo, hi]``."""
    U = onp.asarray(U, dtype=float)
    lo = U if lo is None else onp.asarray(lo, dtype=float)
    hi = U if hi is None else onp.asarray(hi, dtype=float)
    with onp.errstate(divide="ignore", invalid="ignore"):
        z, zlo, zhi = (
            onp.clip(ndtri(a), -_scores.Z_CAP, _scores.Z_CAP)
            for a in (U, lo, hi)
        )
    return _zargs_of(onp.asarray(c, dtype=int), z, zlo, zhi)


def _zargs_of(c: Any, z: Any, zlo: Any, zhi: Any) -> list:
    """:func:`_zargs` from the scores of each row's value (or censoring
    point) and its interval's ends."""
    out = []
    for d in range(c.shape[1]):
        cd = c[:, d]
        lo = onp.where(
            cd == -1, -onp.inf, onp.where(cd == 2, zlo[:, d], z[:, d])
        )
        hi = onp.where(
            cd == 1, onp.inf, onp.where(cd == 2, zhi[:, d], z[:, d])
        )
        out.append(_zarg(cd, z[:, d], lo, hi))
    return out


def _margin_scores(margin: Any, x: Any) -> Any:
    """The normal scores of a margin's distribution function at ``x``,
    from its survival function where that is the smaller (so that a value
    far in the upper tail keeps its accuracy): what ``Copula._prepare_dim``
    clips at ``1e-10`` from 0 and 1, unclipped (up to ``Z_CAP``)."""
    x = onp.asarray(x, dtype=float)
    with onp.errstate(all="ignore"):
        if _is_nonparametric(margin):
            # (the semi-parametric pseudo-likelihood's rescaled step CDF,
            # as ``Copula._prepare_dim``)
            n_units = float(onp.max(getattr(margin, "r", [x.size])))
            F = (
                n_units
                / (n_units + 1.0)
                * onp.asarray(margin.ff(x), dtype=float)
            )
            S = 1.0 - F
        else:
            F = onp.asarray(margin.ff(x), dtype=float)
            sf = getattr(margin, "sf", None)
            S = 1.0 - F if sf is None else onp.asarray(sf(x), dtype=float)
        z = onp.where(F <= 0.5, ndtri(F), -ndtri(S))
    return onp.clip(z, -_scores.Z_CAP, _scores.Z_CAP)


def _quad_log(
    evaluate: Any,
    lo: Any,
    hi: Any,
    breaks: Any,
    peaks: bool = True,
    drops: bool = False,
) -> Any:
    """The log of each row's integral of ``exp(evaluate(rows, z))`` over
    ``z`` in ``[lo, hi]`` (either end may be infinite), by the 15-point
    Gauss-Kronrod rule on panels with ends at ``breaks`` (rows by
    points, clipped to the range); ``evaluate`` takes the rows (indices)
    and normal scores of the nodes, flat, and returns the log of the
    integrand there.

    A panel whose Kronrod value differs from its 7-point Gauss value by
    more than ``_RTOL`` of the row's integral is halved, up to ``_DEPTH``
    times. An unbounded end of the range is a panel ``(-inf, e]`` (or
    ``[e, inf)``) of its own, integrated on ``s = (e - z) / L`` mapped to
    ``t = s / (1 + s)`` in ``[0, 1)``; it is split into ``[e - L, e]`` and
    ``(-inf, e - L]`` with ``L`` doubled. The sums are kept as logs, each
    pass scaled by the larger of the row's sum so far and its largest new
    node, so that a sharp peak found only by halving neither overflows nor
    loses the rest, and a row whose integral is below the smallest double
    keeps a finite log.

    ``drops`` looks for a fall too sharp for the panels at the ends of the
    range (:func:`_drop_at_ends`). A missing value at a node makes the
    row's integral missing."""
    lo = onp.asarray(lo, dtype=float)
    hi = onp.asarray(hi, dtype=float)
    size = lo.size
    if size == 0:
        return onp.zeros(0)
    nodes, wk, wg = _KRONROD
    edges = onp.sort(
        onp.concatenate(
            [
                lo[:, None],
                onp.clip(breaks, lo[:, None], hi[:, None]),
                hi[:, None],
            ],
            axis=1,
        ),
        axis=1,
    )
    count = edges.shape[1] - 1
    row = onp.repeat(onp.arange(size), count)
    left, right = edges[:, :-1].ravel(), edges[:, 1:].ravel()
    keep = (right > left) & (onp.isfinite(left) | onp.isfinite(right))
    row, left, right = row[keep], left[keep], right[keep]
    # kind: 0 a finite panel [left, right]; -1 (-inf, right], +1
    # [left, inf), each with its scale L
    kind = onp.where(
        ~onp.isfinite(left), -1, onp.where(~onp.isfinite(right), 1, 0)
    )
    scale = onp.ones(row.size)
    # the log of each row's sum of its panels accepted so far
    log_total = onp.full(size, -onp.inf)
    # the rows with a missing value at a node
    missing = onp.zeros(size, dtype=bool)
    result_again: Any = None
    s = nodes / (1.0 - nodes)
    log_jac_tail = -2.0 * onp.log1p(-nodes)
    for depth in range(_DEPTH + 1):
        if row.size == 0:
            break
        tail = kind != 0
        width = onp.where(tail, 1.0, right - left)
        end = onp.where(kind == -1, right, left)
        z = onp.where(
            tail[:, None],
            end[:, None] + (kind * scale)[:, None] * s[None, :],
            left[:, None] + width[:, None] * nodes[None, :],
        )
        log_w = onp.where(
            tail[:, None],
            onp.log(scale)[:, None] + log_jac_tail[None, :],
            onp.log(width)[:, None],
        )
        value = onp.asarray(
            evaluate(onp.repeat(row, nodes.size), z.ravel()), dtype=float
        ).reshape(z.shape)
        absent = onp.isnan(value)
        if absent.any():
            # (no density there, not a density of 0: the row has none)
            missing[row[absent.any(axis=1)]] = True
            value = onp.where(absent, -onp.inf, value)
        if depth == 0 and peaks:
            # (rows whose peak the first pass's nodes show to need panels
            # of their own are integrated again with them: _peaks)
            # (a layer at a finite end of the range thinner than the first
            # node's distance from it is _steep_at_ends' below)
            need, extra = _peaks_of_pass(evaluate, lo, hi, row, z, value, size)
            if need is not None:
                pick = onp.flatnonzero(need)
                again = _quad_log(
                    lambda r, x: evaluate(pick[r], x),
                    lo[pick],
                    hi[pick],
                    onp.concatenate([breaks[pick], extra], axis=1),
                    peaks=False,
                    drops=drops,
                )
                keep = ~need[row]
                row, left, right = row[keep], left[keep], right[keep]
                kind, scale = kind[keep], scale[keep]
                z, value, log_w = z[keep], value[keep], log_w[keep]
                log_total = onp.where(need, -onp.inf, log_total)
                result_again = (pick, again)
        raw = value
        value = value + log_w
        # (each pass in units of the larger of the row's sum so far and
        # its largest new node: neither overflows, and a node larger, or
        # far smaller, than the ones before loses nothing)
        top = onp.full(size, -onp.inf)
        onp.maximum.at(top, row, value.max(axis=1))
        base = onp.maximum(top, log_total)
        base = onp.where(onp.isfinite(base), base, 0.0)
        with onp.errstate(under="ignore"):
            f = onp.exp(value - base[row][:, None])
            accepted = onp.exp(log_total - base)
        kronrod = f @ wk
        error = onp.abs(kronrod - f @ wg)
        estimate = accepted + onp.bincount(row, kronrod, size)
        done = error <= _RTOL * estimate[row]
        # (a panel whose integrand rises towards an end, past its
        # outermost node, by more than 1 in the log holds a layer thinner
        # than that node's distance from the end, which both rules miss
        # alike: it is split close to that end)
        # (only the panels the rules would accept are looked at)
        # (and only where what such a layer can hold, the end's value
        # times its nearest node's distance, is over _RTOL of the row)
        near = onp.where(kind == 0, (right - left) * nodes[0], scale * s[0])
        with onp.errstate(divide="ignore", invalid="ignore"):
            floor = (
                onp.log(_RTOL * estimate[row])
                + base[row]
                - onp.log(onp.where(onp.isfinite(near), near, 1.0))
            )
        steep = _steep_at_ends(
            evaluate, row, left, right, kind, raw, done, floor
        )
        done &= steep == 0
        if drops:
            dropped = _drop_at_ends(
                evaluate, row, left, right, kind, raw, done, floor, lo, hi
            )
            done &= dropped == 0
            steep = onp.where(steep != 0, steep, dropped)
        if depth == _DEPTH:
            done[:] = True
        with onp.errstate(divide="ignore"):
            log_total = base + onp.log(
                accepted + onp.bincount(row[done], kronrod[done], size)
            )
        row, left, right = row[~done], left[~done], right[~done]
        kind, scale, steep = kind[~done], scale[~done], steep[~done]
        # halve each panel left: a finite one in two; an unbounded one
        # into [e - L, e] (or [e, e + L]) and the rest with L doubled;
        # one with a layer at an end, at 1/50 of its width (or of L) from
        # that end, and the rest of an unbounded one with L as it was
        with onp.errstate(invalid="ignore"):
            width = onp.where(kind == 0, right - left, 0.0)
        mid = onp.where(
            kind == 0,
            onp.where(
                steep == -1,
                left + _LAYER * width,
                onp.where(
                    steep == 1, right - _LAYER * width, 0.5 * (left + right)
                ),
            ),
            onp.where(
                kind == -1,
                right - onp.where(steep != 0, _LAYER, 1.0) * scale,
                left + onp.where(steep != 0, _LAYER, 1.0) * scale,
            ),
        )
        grow = onp.where(steep != 0, 1.0, 2.0)
        first = (
            row,
            left,
            mid,
            onp.where(kind == -1, -1, 0),
            onp.where(kind == -1, grow * scale, 1.0),
        )
        second = (
            row,
            mid,
            right,
            onp.where(kind == 1, 1, 0),
            onp.where(kind == 1, grow * scale, 1.0),
        )
        row, left, right, kind, scale = (
            onp.concatenate([p, q]) for p, q in zip(first, second)
        )
    log_total[missing] = onp.nan
    if result_again is not None:
        log_total[result_again[0]] = result_again[1]
    return log_total


# A panel with a layer at an end is split this share of its width from it;
# an end is looked at where the integrand's log falls by more than _RISE
# from the nearest node to the next
_LAYER = 0.02
_RISE = 0.5
# The ends of panels looked at for a drop (``_drop_at_ends``): those this
# near an end of the range (a step wide enough to pass it is resolved by
# the panels' nodes)
_CLOSE = 0.1
# ... in a vine with a pair-copula whose Kendall's tau is beyond this
_TAU_STEP = 0.99


def _steep_at_ends(
    evaluate: Any,
    row: Any,
    left: Any,
    right: Any,
    kind: Any,
    value: Any,
    look: Any,
    floor: Any,
) -> Any:
    """Each panel's end at which the integrand is more than 1 above the
    panel's largest node (``value``, its log, weights not included): -1
    its left (lower) end, 1 its right, 0 neither. Only the ends whose
    nearest node is the panel's largest are evaluated (the integrand
    rising towards them), of the panels ``look``, and only where the
    end's value is over ``floor`` (the log below which what a layer there
    could hold is negligible)."""
    best = onp.argmax(value, axis=1)
    top = value[onp.arange(row.size), best]
    last = value.shape[1] - 1
    out = onp.zeros(row.size, dtype=int)
    # (the node nearest a tail panel's finite end is its first)
    rows = onp.arange(row.size)
    # (and only where the integrand falls by more than _RISE from the
    # nearest node to the next: a layer's tail; a panel merely sloping
    # towards an end is left as the rules found it)
    first = onp.where(kind == -1, 0, last)
    second = onp.where(kind == -1, 1, last - 1)
    with onp.errstate(invalid="ignore"):
        rise_left = value[:, 0] - value[:, 1] > _RISE
        rise_right = value[rows, first] - value[rows, second] > _RISE
    near_left = look & (best == 0) & (kind != -1) & rise_left
    near_right = look & onp.where(kind == -1, best == 0, best == last)
    near_right &= (kind != 1) & rise_right
    finite = onp.isfinite(top)
    lefts = onp.flatnonzero(near_left & finite)
    rights = onp.flatnonzero(near_right & finite)
    pick = onp.concatenate([lefts, rights])
    if pick.size == 0:
        return out
    # (both sides in one call of the integrand)
    at = onp.asarray(
        evaluate(row[pick], onp.concatenate([left[lefts], right[rights]])),
        dtype=float,
    )
    at = onp.where(onp.isnan(at), -onp.inf, at)
    with onp.errstate(invalid="ignore"):
        hit = (at > top[pick] + 1.0) & (at > floor[pick])
    side = onp.concatenate(
        [onp.full(lefts.size, -1), onp.full(rights.size, 1)]
    )
    out[pick[hit]] = side[hit]
    return out


def _drop_at_ends(
    evaluate: Any,
    row: Any,
    left: Any,
    right: Any,
    kind: Any,
    value: Any,
    look: Any,
    floor: Any,
    lo: Any,
    hi: Any,
) -> Any:
    """Each panel's end at, or within ``_CLOSE`` of, a finite end of its
    row's range (``lo``, ``hi``) at which the integrand is not what its
    three nearest nodes lead to: -1 its left end, 1 its right, 0
    neither.

    Two series next to a pair-copula within about 1e-6 of degenerate are
    censored at nearly the same place, so the outer integrand falls from
    its full height to 0 over ``sqrt(1 - rho^2)`` at the end of its range,
    nearer to it than the panel's outermost node: both rules miss it
    alike (by up to 1e-3 of the row; #1870). An end counts where the
    difference, over the distance of its nearest node, is more than
    ``_RTOL`` of the row (over ``floor``). ``look`` says which panels the
    rules would accept."""
    out = onp.zeros(row.size, dtype=int)
    nodes = _KRONROD[0]
    s = nodes / (1.0 - nodes)
    for side, end in ((-1, left), (1, right)):
        with onp.errstate(invalid="ignore"):
            close = onp.minimum(end - lo[row], hi[row] - end) <= _CLOSE
        pick = onp.flatnonzero(
            look
            & onp.isfinite(end)
            & close
            # (the nearest node could hold more than the tolerance)
            & (_nearest(value, kind, side)[0] > floor)
            & (out == 0)
        )
        if pick.size == 0:
            continue
        near, second, third = (v[pick] for v in _nearest(value, kind, side))
        at = onp.asarray(evaluate(row[pick], end[pick]), dtype=float)
        # the parabola through the log at the three nearest nodes, at the
        # end (its distances: a finite panel's or an unbounded one's)
        weights = onp.where(
            (kind[pick] == 0)[:, None], _to_end(nodes), _to_end(s)
        )
        with onp.errstate(all="ignore"):
            expected = weights[:, 1] * (second - near) + weights[:, 2] * (
                third - near
            )
            off = onp.abs(
                onp.exp(onp.where(onp.isnan(at), -onp.inf, at) - near)
                - onp.exp(expected)
            )
            hit = onp.isfinite(expected) & (onp.log(off) + near > floor[pick])
        out[pick[hit]] = side
    return out


def _nearest(value: Any, kind: Any, side: int) -> tuple:
    """The values at the three nodes nearest each panel's left (``side``
    -1) or right end; an unbounded panel's first node is the one nearest
    its finite end."""
    last = value.shape[1] - 1
    first = (side == -1) | (kind != 0)
    return tuple(
        onp.where(first, value[:, k], value[:, last - k]) for k in range(3)
    )


def _to_end(x: Any) -> npt.NDArray:
    """The weights that extrapolate from the three smallest distances of
    ``x`` to 0 (Lagrange's)."""
    a, b, c = x[:3]
    return onp.array(
        [
            b * c / ((a - b) * (a - c)),
            a * c / ((b - a) * (b - c)),
            a * b / ((c - a) * (c - b)),
        ]
    )


# Locating a row's peak (``_peaks``): the zoom's points a step and its
# steps, the distances at which the peak's width is read, and the panel
# ends put about it (in units of that width)
_ZOOM_POINTS = 8
_ZOOM_STEPS = 6
_LADDER = 10.0 ** onp.arange(-8.0, 2.0)
_AROUND = onp.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
# A peak gets panels of its own where it falls by more than this (in the
# log) to a neighbouring node of the first pass, or lies beyond the fixed
# panel ends
_STEEP = 2.0


def _fall_width(dist: Any, drop: Any) -> Any:
    """Each row's distance at which the log of the integrand falls by 1
    from its peak, from its falls ``drop`` at the distances ``dist``
    (rows by ladder points, increasing; ``nan`` where a point was not
    moved off the peak): between the last point under 1 and the first
    at 1 or more, as a power of the distance; 10 where it never falls
    by 1."""
    size = dist.shape[0]
    rows = onp.arange(size)
    usable = onp.isfinite(dist) & ~onp.isnan(drop) & (dist > 0)
    over = usable & (drop >= 1.0)
    first = onp.argmax(over, axis=1)
    found = over.any(axis=1)
    d1, f1 = dist[rows, first], drop[rows, first]
    prev = onp.maximum(first - 1, 0)
    d0, f0 = dist[rows, prev], drop[rows, prev]
    ok0 = (first > 0) & usable[rows, prev] & (f0 > 1e-12) & (f0 < 1.0)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        power = onp.log(f1 / f0) / onp.log(d1 / d0)
        inter = d0 * (1.0 / f0) ** (1.0 / power)
        # (from the first point alone: as the distance itself, the
        # narrower guess where the fall is already 1 or more there)
        alone = d1 / onp.where(onp.isfinite(f1), f1, onp.inf)
    width = onp.where(ok0 & (power > 0), inter, alone)
    width = onp.where(found & (width > 0), width, 10.0)
    return onp.minimum(width, 10.0)


def _peaks_of_pass(
    evaluate: Any,
    lo: Any,
    hi: Any,
    row: Any,
    z: Any,
    value: Any,
    size: int,
) -> tuple:
    """:func:`_peaks` from a pass of :func:`_quad_log` (its panels' rows
    ``row`` and nodes ``z``, panels by nodes, with the integrand's
    ``value`` there): first a quick look within each row's best panel,
    and only the rows that may need panels of their own put in a row by
    row table of their nodes in order."""
    panel_top = value.max(axis=1)
    panel_arg = value.argmax(axis=1)
    best = onp.full(size, -onp.inf)
    onp.maximum.at(best, row, panel_top)
    top = (panel_top == best[row]) & onp.isfinite(panel_top)
    k = panel_arg
    last = value.shape[1] - 1
    panels = onp.arange(row.size)
    with onp.errstate(invalid="ignore"):
        fall = onp.maximum(
            onp.where(
                k > 0, panel_top - value[panels, onp.maximum(k - 1, 0)], 0.0
            ),
            onp.where(
                k < last,
                panel_top - value[panels, onp.minimum(k + 1, last)],
                0.0,
            ),
        )
    m = z[panels, k]
    maybe = top & ((fall > _STEEP) | (m < _BASE[0]) | (m > _BASE[-1]))
    if not maybe.any():
        return None, None
    rows = onp.unique(row[maybe])
    # (the table of those rows' nodes in order, padded with inf nodes of
    # value -inf)
    keep = onp.isin(row, rows)
    sub = onp.searchsorted(rows, row[keep])
    zf = z[keep].ravel()
    vf = value[keep].ravel()
    rf = onp.repeat(sub, z.shape[1])
    order = onp.lexsort((zf, rf))
    zf, vf, rf = zf[order], vf[order], rf[order]
    counts = onp.bincount(rf, minlength=rows.size)
    width = max(int(counts.max()), 1)
    start = onp.concatenate([[0], onp.cumsum(counts)[:-1]])
    col = onp.arange(rf.size) - start[rf]
    table_z = onp.full((rows.size, width), onp.inf)
    table_v = onp.full((rows.size, width), -onp.inf)
    table_z[rf, col] = zf
    table_v[rf, col] = vf
    need_sub, extra_sub = _peaks(
        lambda r, x: evaluate(rows[r], x), lo[rows], hi[rows], table_z, table_v
    )
    if extra_sub is None:
        return None, None
    need = onp.zeros(size, dtype=bool)
    need[rows[need_sub]] = True
    return need, extra_sub


def _peaks(evaluate: Any, lo: Any, hi: Any, z: Any, value: Any) -> tuple:
    """``(need, extra)``: the rows whose peak needs panels of its own, and
    the panel ends to put about it, from the integrand's values ``value``
    at the first pass's nodes ``z`` (rows by nodes).

    The panels' ends come from the series' conditional distributions
    given the series known on one side of it at a time, which do not
    place a peak that the series' conditional given all of them has
    elsewhere or far narrower: two censored series next to a nearly
    degenerate pair-copula make a ridge ``sqrt(1 - rho^2)`` wide, and a
    row far in a tail a peak beyond the fixed ends. A row needs panels
    of its own where its best node is more than ``_STEEP`` above a
    neighbouring node (in the log), or beyond the fixed ends. Its peak is
    then located by zooming (``_ZOOM_STEPS`` steps of ``_ZOOM_POINTS``
    points between the best node's neighbours), its width on each side
    read off the fall of the log at distances ``_LADDER``
    (:func:`_fall_width`: where it falls by 1, a normal peak's standard
    deviation, or a boundary's decay length), and panel ends put at the
    peak and at ``_AROUND`` widths either side of it."""
    size = lo.size
    rows = onp.arange(size)
    order = onp.argsort(z, axis=1)
    z = onp.take_along_axis(z, order, axis=1)
    value = onp.take_along_axis(value, order, axis=1)
    k = onp.argmax(value, axis=1)
    best = value[rows, k]
    m = z[rows, k]
    count = onp.sum(onp.isfinite(z), axis=1)
    left = onp.maximum(k - 1, 0)
    right = onp.minimum(k + 1, count - 1)
    with onp.errstate(invalid="ignore"):
        fall = onp.maximum(best - value[rows, left], best - value[rows, right])
    beyond = (m < _BASE[0]) | (m > _BASE[-1])
    need = onp.isfinite(best) & ((fall > _STEEP) | beyond)
    if not need.any():
        return need, None
    pick = onp.flatnonzero(need)
    lo, hi, m, fm = lo[pick], hi[pick], m[pick], best[pick]
    a = onp.where(k[pick] > 0, z[pick, left[pick]], lo)
    b = onp.where(k[pick] < count[pick] - 1, z[pick, right[pick]], hi)
    a = onp.where(onp.isfinite(a), a, m - 1.0)
    b = onp.where(onp.isfinite(b), b, m + 1.0)
    sub = onp.arange(pick.size)

    def at(points: Any) -> Any:
        n = points.shape[1]
        out = onp.asarray(
            evaluate(onp.repeat(pick, n), points.ravel()), dtype=float
        ).reshape(points.shape)
        return onp.where(onp.isnan(out), -onp.inf, out)

    for _ in range(_ZOOM_STEPS):
        step = (b - a) / (_ZOOM_POINTS + 1)
        points = a[:, None] + step[:, None] * onp.arange(1, _ZOOM_POINTS + 1)
        vals = at(points)
        j = onp.argmax(vals, axis=1)
        better = vals[sub, j] > fm
        m = onp.where(better, points[sub, j], m)
        fm = onp.where(better, vals[sub, j], fm)
        a = onp.maximum(m - step, lo)
        b = onp.minimum(m + step, hi)
    # its width on each side: the distance at which the log falls by 1,
    # interpolated on the ladder as a power of the distance (a peak's fall
    # grows as its square, a boundary's as the distance itself)
    sides = []
    for sign in (-1.0, 1.0):
        points = onp.clip(
            m[:, None] + sign * _LADDER[None, :], lo[:, None], hi[:, None]
        )
        dist = onp.abs(points - m[:, None])
        with onp.errstate(invalid="ignore"):
            drop = onp.where(dist > 0, fm[:, None] - at(points), onp.nan)
        sides.append(_fall_width(dist, drop))
    extra = onp.concatenate(
        [
            m[:, None] - sides[0][:, None] * _AROUND[None, ::-1],
            m[:, None],
            m[:, None] + sides[1][:, None] * _AROUND[None, :],
        ],
        axis=1,
    )
    return need, extra


def _one_sided(lo: Any, hi: Any) -> tuple:
    """A range ``[lo, hi]`` of normal scores as a signed sum of at most
    two one-sided events, ``(point, upper, sign)`` each (``sign`` 0 where
    a row has one): below ``hi`` (less below ``lo``) where the range is
    in the lower half, above ``lo`` (less above ``hi``) otherwise."""
    low_start = ~onp.isfinite(lo)
    high_end = ~onp.isfinite(hi)
    below = low_start | (~high_end & (hi <= 0))
    first = (
        onp.where(below, hi, lo),
        ~below,
        onp.ones(lo.shape),
    )
    second = (
        onp.where(below, lo, hi),
        ~below,
        onp.where(low_start | high_end, 0.0, -1.0),
    )
    return first, second


def _rectangle_closed(
    family: Any, theta: Any, xlo: Any, xhi: Any, ylo: Any, yhi: Any
) -> tuple:
    """``(mass, largest)``: a pair-copula's mass over the rectangle
    ``[xlo, xhi] x [ylo, yhi]`` of normal scores as the signed sum of its
    quadrants at the corners (``Copula._quadrant``), and the largest
    quadrant in the sum."""
    mass = onp.zeros(xlo.shape)
    largest = onp.zeros(xlo.shape)
    for px, ux, sx in _one_sided(xlo, xhi):
        for py, uy, sy in _one_sided(ylo, yhi):
            sign = sx * sy
            for flags in itertools.product((False, True), repeat=2):
                rows = (sign != 0) & (ux == flags[0]) & (uy == flags[1])
                if not rows.any():
                    continue
                q = onp.asarray(
                    family._quadrant(
                        ndtr(onp.where(onp.isfinite(px), px, 0.0)[rows]),
                        ndtr(onp.where(onp.isfinite(py), py, 0.0)[rows]),
                        flags[0],
                        flags[1],
                        tuple(theta),
                    ),
                    dtype=float,
                )
                mass[rows] += sign[rows] * q
                largest[rows] = onp.maximum(largest[rows], onp.abs(q))
    return mass, largest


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

    # -- on the normal-score scale (the likelihood; ``_scores``) ----------
    def log_pdf_z(self, x: Any, y: Any, params: Any) -> Any:
        """The log of the pair-copula's density at the normal scores
        ``x``, ``y``."""
        if self.independent:
            return onp.zeros(onp.broadcast_shapes(onp.shape(x), onp.shape(y)))
        return _scores.log_pdf(self.family, x, y, params[self.slice])

    def first_z(self, x: Any, y: Any, params: Any) -> Any:
        """The normal score of the first argument given the second."""
        if self.independent:
            return onp.broadcast_to(
                onp.asarray(x, dtype=float),
                onp.broadcast_shapes(onp.shape(x), onp.shape(y)),
            )
        return _scores.first_given_second(
            self.family, x, y, params[self.slice]
        )

    def second_z(self, x: Any, y: Any, params: Any) -> Any:
        """The normal score of the second argument given the first."""
        if self.independent:
            return onp.broadcast_to(
                onp.asarray(y, dtype=float),
                onp.broadcast_shapes(onp.shape(x), onp.shape(y)),
            )
        return _scores.second_given_first(
            self.family, x, y, params[self.slice]
        )

    def next_z(self, x: dict, y: dict, params: Any, first: bool) -> dict:
        """:meth:`next_arg` on the normal-score scale (:func:`_zarg`): a
        censored argument's range is carried through the h-function,
        which increases in it, ends at 0 or 1 staying there."""
        target, other = (x, y) if first else (y, x)
        known = target["known"] & other["known"] & (other["c"] == 0)
        h = self.first_z if first else self.second_z

        def at(v: Any) -> Any:
            return (
                h(v, other["z"], params) if first else h(other["z"], v, params)
            )

        z = at(target["z"])
        if not target["censored"]:
            return _zarg(target["c"], z, z, z, known)
        return _zarg(target["c"], z, at(target["lo"]), at(target["hi"]), known)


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

    def _run_off(self, params: Any) -> npt.NDArray:
        out = super()._run_off(params)
        for edge in self.edges:
            if not edge.independent:
                out[edge.slice] = edge.family._run_off(params[edge.slice])
        return out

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
        """The log of the vine's density at the points ``U``
        (probabilities, clipped at ``1e-10`` from 0 and 1 as every
        copula's are), through :meth:`_zlog_density`."""
        with onp.errstate(divide="ignore"):
            return self._zlog_density(ndtri(_clip(U)), params)

    def _zlog_density(self, Z: Any, params: Any) -> Any:
        """The log of the vine's density at the points with normal scores
        ``Z`` (one row per point, a column per series), each pair-copula
        and h-function evaluated on that scale without clipping
        (``_scores``)."""
        params = onp.asarray(params, dtype=float)
        V = onp.asarray(Z, dtype=float)[:, self.order]
        D = self.n_axes
        total = onp.zeros(V.shape[0])

        def add(edge: _Edge, x: Any, y: Any) -> None:
            nonlocal total
            if not edge.independent:
                total = total + edge.log_pdf_z(x, y, params)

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
                        new_low.append(edge.first_z(x, y, params))
                        new_high.append(edge.second_z(x, y, params))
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
                        w[k] = edge.second_z(w[root], y, params)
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

    def _prepare_dim(
        self,
        margin: Any,
        x: Any,
        c: Any,
        xl: Any,
        xr: Any,
        tl: Any,
        tr: Any,
    ) -> dict:
        """``Copula._prepare_dim``, with the normal scores of the values
        and of the intervals' ends unclipped (``z``, ``zlo``, ``zhi``;
        :func:`_margin_scores`), which the vine's likelihood uses."""
        out = Copula._prepare_dim(self, margin, x, c, xl, xr, tl, tr)
        out["z"] = _margin_scores(margin, x)
        out["zlo"] = _margin_scores(margin, xl)
        out["zhi"] = _margin_scores(margin, xr)
        return out

    def _rows_loglik(self, params: Any, dims: list, known: Any = None) -> Any:
        codes = onp.column_stack([d["c"] for d in dims])
        logf = onp.column_stack([d["logf"] for d in dims])
        observed = codes == 0
        ll = onp.sum(onp.where(observed, logf, 0.0), axis=1)
        params = onp.asarray(params, dtype=float)
        if "z" in dims[0]:
            Z, Zlo, Zhi = (
                onp.column_stack([d[k] for d in dims])
                for k in ("z", "zlo", "zhi")
            )
            args = _zargs_of(codes, Z, Zlo, Zhi)
        else:
            # (dimensions prepared elsewhere: their probabilities)
            args = _zargs(
                codes,
                onp.column_stack([d["u"] for d in dims]),
                onp.column_stack([d["ulo"] for d in dims]),
                onp.column_stack([d["uhi"] for d in dims]),
            )
            Z = onp.column_stack([a["z"] for a in args])
        if observed.all():
            return ll + self._zlog_density(Z, params)
        patterns, which = onp.unique(observed, axis=0, return_inverse=True)
        which = onp.ravel(which)
        for p, pattern in enumerate(patterns):
            rows = onp.flatnonzero(which == p)
            if pattern.all():
                ll[rows] += self._zlog_density(Z[rows], params)
                continue
            censored = set(onp.flatnonzero(~pattern).tolist())
            inner = sorted(censored - set(self.ends))
            if len(inner) > MAX_INNER_CENSORED:
                raise ValueError(
                    _too_many_inner(self.kind, self.order, codes[rows])
                )
            picked = [_zrows(a, rows) for a in args]
            if inner:
                ll[rows] += self._integrated_log_density(picked, params, inner)
            else:
                ll[rows] += self._censored_log_density(picked, params)
        return ll

    def _conditionals(
        self, pos: int, known: dict, v: Any, params: Any
    ) -> list:
        """The normal scores of the conditional distribution functions of
        the series at the position ``pos`` of the order that the vine has
        in closed form given series of ``known`` (position: normal
        scores, one per row), at the normal scores ``v`` (rows by
        points): in a D-vine, given the run of known series before it and
        given the run after it; in a C-vine, given the known roots before
        it and, where all of those are known, given them and each known
        later series."""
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
                        new_low.append(edge.first_z(x, y, params))
                        new_high.append(edge.second_z(x, y, params))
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
                    w[k] = self._at[(root, k)].second_z(w[root], w[k], params)
        if m:
            out.append(w[pos])
        for k in later:
            out.append(self._at[(pos, k)].first_z(w[pos], w[k], params))
        return out

    def _integrated_log_density(
        self, args: list, params: Any, over: Any, turn: Any = None
    ) -> Any:
        """The log of the vine's density integrated over the censored
        series of the rows ``args`` (one :func:`_zarg` per series, in the
        data's axes), the series ``over`` by quadrature and the others
        (ends of the vine) in closed form (:meth:`_censored_log_density`).

        Each series of ``over`` is integrated in turn over its censoring
        range on its normal score ``z``, inside the integrals of the ones
        before it, by the 15-point Gauss-Kronrod rule on panels
        (:func:`_quad_log`). The panels' ends are a fixed set of normal
        scores and, so that the panels are narrow where the density's
        mass is, quantiles of the series' conditional distributions
        given the series known so far (:meth:`_conditionals`: the
        observed ones and the ones integrated before it, at their
        nodes); these move smoothly with the parameters. An end of the
        range at 0 or 1 is integrated to it, on a panel of its own. A
        panel whose rule differs from the 7-point Gauss rule on the same
        nodes by more than ``_RTOL`` of the row's integral is halved, and
        its halves again (up to ``_DEPTH`` times). At each node the
        series is a known value, and the rest of the row is the closed
        form. Rows with the same values are computed once. ``turn``, if
        given, is the order in which the series of ``over`` are
        integrated, the first outermost (by default the one with the most
        conditionals first)."""
        params = onp.asarray(params, dtype=float)
        D = self.n_axes
        place = {d: i for i, d in enumerate(self.order)}
        table = onp.column_stack(
            [args[d][k] for d in range(D) for k in ("c", "z", "lo", "hi")]
        )
        _, first, inverse = onp.unique(
            table, axis=0, return_index=True, return_inverse=True
        )
        inverse = onp.ravel(inverse)
        args = [_zrows(a, first) for a in args]
        # the series in turn: the one with the most conditionals first
        left = [] if turn is not None else [int(d) for d in over]
        turn = [int(d) for d in turn] if turn is not None else []
        probe = onp.zeros((1, 1))
        have = {
            place[d]: onp.zeros(1) for d in range(D) if not args[d]["censored"]
        }
        while left:
            counts = [
                len(self._conditionals(place[d], have, probe, params))
                for d in left
            ]
            d = left.pop(int(onp.argmax(counts)))
            turn.append(d)
            have[place[d]] = onp.zeros(1)
        return self._integrate(args, turn, params)[inverse]

    def _integrate(self, point: list, turn: list, params: Any) -> Any:
        """The log of the integral over the series ``turn`` (the first
        outermost) of the vine's density at the rows ``point``, whose
        other censored series are in closed form."""
        D = self.n_axes
        d = turn[0]
        size = point[d]["z"].shape[0]
        if size == 0:
            return onp.zeros(0)
        place = {e: i for i, e in enumerate(self.order)}
        nodes = _KRONROD[0]
        known = [e for e in range(D) if not point[e]["censored"]]
        panels = 1 + _BASE.size + 2 * _LEVELS.size
        step = max(1, _CHUNK // (panels * nodes.size))
        if size > step:
            return onp.concatenate(
                [
                    self._integrate(
                        [_zrows(a, slice(start, start + step)) for a in point],
                        turn,
                        params,
                    )
                    for start in range(0, size, step)
                ]
            )
        a = point[d]
        breaks = [onp.broadcast_to(_BASE, (size, _BASE.size))]
        grid = onp.broadcast_to(_GRID, (size, _GRID.size))
        for W in self._conditionals(
            place[d], {place[e]: point[e]["z"] for e in known}, grid, params
        ):
            breaks.append(_quantiles(ndtr(W)))
        rest = [e for e in range(D) if e != d]
        closed = len(turn) == 1 and any(point[e]["censored"] for e in rest)

        def evaluate(rows: Any, z: Any) -> Any:
            here = [_zrows(e, rows) for e in point]
            zeros = onp.zeros(z.shape, dtype=int)
            here[d] = _zarg(zeros, z, z, z)
            if len(turn) > 1:
                value = self._integrate(here, turn[1:], params)
            elif closed:
                value = self._censored_log_density(here, params)
            else:
                value = self._zlog_density(
                    onp.column_stack([e["z"] for e in here]), params
                )
            return value - 0.5 * z**2 - 0.5 * onp.log(2 * onp.pi)

        return _quad_log(
            evaluate,
            a["lo"],
            a["hi"],
            onp.concatenate(breaks, axis=1),
            # (only what is left censored inside makes the integrand a
            # probability, which falls through a step)
            drops=(len(turn) > 1 or closed)
            and self._nearly_degenerate(params),
        )

    def _nearly_degenerate(self, params: Any) -> bool:
        """Whether a pair-copula's Kendall's tau is beyond ``_TAU_STEP`` in
        size (from there the ends of a range can hide a step: errors were
        seen from 0.998). A difference step of the covariance's can leave a
        family's range, where its tau is refused (a Clayton's ``theta``
        below 0): the tau is that just inside it."""
        for edge in self.edges:
            if edge.independent:
                continue
            theta = [
                onp.clip(
                    value,
                    -onp.inf if low is None else low + 1e-9,
                    onp.inf if high is None else high - 1e-9,
                )
                for value, (low, high) in zip(
                    params[edge.slice], edge.family.bounds
                )
            ]
            if abs(float(edge.family.kendall_tau(*theta))) > _TAU_STEP:
                return True
        return False

    def _censored_log_density(self, args: list, params: Any) -> Any:
        """The log of the vine's density integrated over the censored
        series of the rows ``args`` (one :func:`_zarg` per series, in the
        data's axes), all censored in the same series, each an end
        (:attr:`ends`).

        The density of the series is that of the others times, for each
        end, its conditional density given them; the two ends, given the
        series between them (the vine's last tree's conditioning set),
        have the last tree's pair-copula as their copula, with the
        conditional distributions given the series between as margins.
        So a censored end's edges in the earlier trees integrate out,
        and the last edge's term is the pair-copula's own censored
        likelihood (an h-function's difference, or a rectangle's mass,
        :meth:`_top_log`), on the end's range carried through the
        h-functions of the trees before. Every value is carried as its
        normal score, so the closed form keeps its accuracy however far
        in a tail the end's range is."""
        params = onp.asarray(params, dtype=float)
        D = self.n_axes
        flags = onp.column_stack([a["c"] != 0 for a in args])
        if flags.shape[0] and not (flags == flags[:1]).all():
            # (rows censored in different series: each set on its own)
            total = onp.empty(flags.shape[0])
            patterns, which = onp.unique(flags, axis=0, return_inverse=True)
            which = onp.ravel(which)
            for k in range(len(patterns)):
                rows = onp.flatnonzero(which == k)
                total[rows] = self._censored_log_density(
                    [_zrows(a, rows) for a in args], params
                )
            return total
        V = [args[d] for d in self.order]
        top = self.edges[-1]
        total = onp.zeros(V[0]["z"].shape)

        def add(edge: _Edge, x: dict, y: dict) -> None:
            nonlocal total
            if not (x["known"].all() and y["known"].all()):
                raise RuntimeError(
                    "a vine edge was given an argument conditioned on a "
                    "censored series; only the ends are censored in the "
                    "closed form"
                )
            if not (x["censored"] or y["censored"]):
                total = total + edge.log_pdf_z(x["z"], y["z"], params)
            elif edge is top:
                total = total + self._top_log(edge, x, y, params)

        if self.kind == "d":
            low = list(V)
            high = list(V)
            for tree in range(1, D):
                new_low, new_high = [], []
                for i in range(D - tree):
                    edge = self._at[(i, i + tree)]
                    x, y = low[i], high[i + 1]
                    add(edge, x, y)
                    if tree < D - 1:
                        new_low.append(edge.next_z(x, y, params, first=True))
                        new_high.append(edge.next_z(x, y, params, first=False))
                low, high = new_low, new_high
        else:
            w = list(V)
            for root in range(D - 1):
                for k in range(root + 1, D):
                    edge = self._at[(root, k)]
                    add(edge, w[root], w[k])
                    if root < D - 2:
                        w[k] = edge.next_z(w[root], w[k], params, first=False)
        return total

    def _top_log(self, edge: _Edge, x: dict, y: dict, params: Any) -> Any:
        """The log-likelihood term of the vine's last pair-copula with one
        or both arguments censored: the h-function's difference over the
        censored one's range, given the other, or the pair-copula's mass
        over the rectangle of both ranges (:meth:`_rectangle`)."""
        if x["censored"] and y["censored"]:
            return self._rectangle(edge, x, y, params)
        if x["censored"]:
            return _log_diff_ndtr(
                edge.first_z(x["lo"], y["z"], params),
                edge.first_z(x["hi"], y["z"], params),
            )
        return _log_diff_ndtr(
            edge.second_z(x["z"], y["lo"], params),
            edge.second_z(x["z"], y["hi"], params),
        )

    def _rectangle(self, edge: _Edge, x: dict, y: dict, params: Any) -> Any:
        """The log of a pair-copula's mass over the rectangle of the
        ranges of ``x`` and ``y`` (normal scores).

        Where every finite end is within ``_RECT_Z`` of 0 it is the
        family's closed form, a signed sum of its quadrants at the
        rectangle's corners (each quadrant, which the family evaluates
        directly however small it is; #619), unless it is under
        ``_RECT_SHARE`` of the largest of them (where their difference
        cancels). Elsewhere, and for the independence copula's rows that
        are not, it is the integral over ``x``'s range of the density of
        ``x`` times the h-function's difference over ``y``'s range
        (:func:`_quad_log`), which needs only the h-functions on the
        normal-score scale."""
        theta = params[edge.slice]
        xlo, xhi, ylo, yhi = x["lo"], x["hi"], y["lo"], y["hi"]
        out = onp.full(xlo.shape, onp.nan)
        if edge.independent:
            return _log_diff_ndtr(xlo, xhi) + _log_diff_ndtr(ylo, yhi)
        ends = onp.stack([xlo, xhi, ylo, yhi])
        safe = onp.all(
            ~onp.isfinite(ends) | (onp.abs(ends) <= _RECT_Z), axis=0
        )
        if safe.any():
            mass, largest = _rectangle_closed(
                edge.family,
                theta,
                *(e[safe] for e in (xlo, xhi, ylo, yhi)),
            )
            good = (mass > 0) & (mass >= _RECT_SHARE * largest)
            with onp.errstate(divide="ignore", invalid="ignore"):
                out[onp.flatnonzero(safe)[good]] = onp.log(mass[good])
        rest = onp.flatnonzero(onp.isnan(out))
        if rest.size:
            out[rest] = self._rectangle_by_quadrature(
                edge, params, _zrows(x, rest), _zrows(y, rest)
            )
        return out

    def _rectangle_by_quadrature(
        self, edge: _Edge, params: Any, x: dict, y: dict
    ) -> Any:
        """:meth:`_rectangle` as the integral over ``x``'s range of
        ``phi(z) P(y's range | x = z)``, the panels' ends at ``_BASE`` and
        at the quantiles of ``x`` given ``y`` at each end of its range."""
        size = x["lo"].size
        grid = onp.broadcast_to(_GRID, (size, _GRID.size))
        breaks = [onp.broadcast_to(_BASE, (size, _BASE.size))]
        for end in (y["lo"], y["hi"]):
            finite = onp.clip(end, -_scores.Z_CAP, _scores.Z_CAP)
            W = edge.first_z(grid, finite[:, None], params)
            breaks.append(_quantiles(ndtr(W)))
        ylo, yhi = y["lo"], y["hi"]

        def evaluate(rows: Any, z: Any) -> Any:
            return (
                _log_diff_ndtr(
                    edge.second_z(z, ylo[rows], params),
                    edge.second_z(z, yhi[rows], params),
                )
                - 0.5 * z**2
                - 0.5 * onp.log(2 * onp.pi)
            )

        return _quad_log(
            evaluate, x["lo"], x["hi"], onp.concatenate(breaks, axis=1)
        )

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

    def _at_an_end(self, params: Any) -> npt.NDArray:
        out = onp.zeros(len(self.parameter_names), dtype=bool)
        for edge in self.edges:
            if not edge.independent:
                out[edge.slice] = edge.family._at_an_end(params[edge.slice])
        return out

    def _just_inside(self, theta: npt.NDArray) -> npt.NDArray:
        out = onp.array(theta, dtype=float)
        for edge in self.edges:
            if not edge.independent:
                out[edge.slice] = edge.family._just_inside(out[edge.slice])
        return out

    def _search_theta(
        self,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, bool]:
        """:meth:`Copula._search_theta`, searched again from inside where
        it stopped, unverified, with a pair at an end of its family
        (a Gumbel's independence, ``theta = 1``): :meth:`_off_its_ends`.
        The search starts from each pair's own fit, and a pair found at
        its end there starts ``1e-9`` inside it, where the search's map is
        so flat that the pair can stay there though the likelihood of the
        whole vine rises off the end."""
        theta, verified = super()._search_theta(margin_models, data, init)
        if verified or not onp.all(onp.isfinite(theta)):
            return theta, verified
        dims = [
            self._prepare_dim(margin_models[d], *data.dimension(d))
            for d in range(data.D)
        ]
        # Each search takes at least one pair off its end
        for _ in range(len(self.edges)):
            inside = self._off_its_ends(theta, dims, data.n)
            if inside is None:
                break
            further, ok = super()._search_theta(margin_models, data, inside)
            if not self.neg_ll(further, dims, data.n) < self.neg_ll(
                theta, dims, data.n
            ):
                break
            theta, verified = further, ok
            if verified:
                break
        return theta, verified

    def _proven(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> tuple[npt.NDArray, float | None]:
        """For rows observed in every series and a vine whose trees after
        the first are all independence copulas. Its log-likelihood is then
        the sum of its first tree's pairs', each with a parameter of its
        own, so the vine is at its maximum where each pair is.

        In any other vine a later pair's arguments depend on the earlier
        pairs' parameters, and the maximum of each pair in turn (where the
        search starts) is not that of the vine's likelihood (which it ends
        at): that is not proven."""
        from . import _proof

        pairs = [edge for edge in self.edges if not edge.independent]
        if (data.c != 0).any() or not pairs:
            return theta, None
        if any(e.tree != 1 or not _proof.covers(e.family) for e in pairs):
            return theta, None
        dims = self._prepared(margin_models, data)
        out, total = onp.array(theta, dtype=float), 0.0
        for edge in pairs:
            two = [dims[d] for d in edge.pair]
            found = _proof.prove(
                edge.family,
                two,
                data.n,
                float(theta[edge.slice][0]),
                _proof.PROVEN_WITHIN / len(pairs),
            )
            if found is None or found.short_by is None:
                return theta, None
            out[edge.slice] = found.theta
            total += found.short_by
        return out, total

    def _off_its_ends(
        self, theta: npt.NDArray, dims: list, weights: npt.NDArray
    ) -> npt.NDArray | None:
        """``theta`` with each parameter at an end of its family moved
        to where the likelihood is highest on a coarse grid inside it, or
        ``None`` where the likelihood rises off none of the ends."""
        out = self._just_inside(theta)
        best = float(self.neg_ll(out, dims, weights))
        moved = False
        for i in onp.flatnonzero(self._at_an_end(theta)):
            for end, inwards in zip(self.bounds[i], (1.0, -1.0)):
                if end is None or abs(theta[i] - end) > 1.0:
                    continue
                for gap in _OFF_THE_END:
                    trial = out.copy()
                    trial[i] = end + inwards * gap
                    with onp.errstate(all="ignore"):
                        value = float(self.neg_ll(trial, dims, weights))
                    if value < best - _GAIN:
                        best, out, moved = value, trial, True
        return out if moved else None

    def _init_theta(self, dims: list) -> npt.NDArray:
        weights = onp.ones(len(dims[0]["u"]))
        return _sequential(
            self.kind,
            self.order,
            _args_of(dims),
            weights,
            [[e.family] for e in self.edges],
        )[1]

    def _perfect_pairs(self) -> list:
        return [
            [(*sorted(edge.pair), sign)]
            for edge in self.edges
            if not edge.given
            for sign in edge.family.dependence_limits
        ]

    def _warn_if_perfectly_dependent(
        self,
        data: Any,
        theta: npt.NDArray,
        dims: list,
        margin_models: list,
        fitted: list,
        joint: bool,
    ) -> bool:
        """As the bivariate families, for each pair of series that the
        vine's first tree joins, towards the ends its family has. (A pair
        joined given others is left to the likelihood.)"""
        from ._perfect import runs_off
        from .elliptical_nd import _pair_view

        for edge in self.edges:
            if edge.given:
                continue
            i, j = sorted(edge.pair)
            for sign in edge.family.dependence_limits:
                if runs_off(
                    sign,
                    self,
                    dims,
                    margin_models,
                    fitted,
                    joint,
                    data,
                    (i, j),
                ):
                    break
            else:
                continue
            rows = _perfect_dependence(_pair_view(data, i, j))[1]
            word, relation = (
                ("concordant", "increasing")
                if sign > 0
                else ("discordant", "decreasing")
            )
            warn_no_maximum(
                f"the {rows} row(s) of series {i} and {j} are perfectly "
                f"{word} (Kendall's tau = {sign}), a dependence no "
                "pair-copula with a finite parameter has, and the likelihood "
                "keeps increasing towards it",
                "The reported parameters and the dependence measures "
                "derived from them are meaningless",
                f"if series {j} is an {relation} function of series {i}, "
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
        model = Copula.fit(self, data, *args, **kwargs)
        _warn_if_near_degenerate(self, model.params, data)
        return model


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
    # (the points of one series with one conditional distribution: 144,
    # with the five fixed panel ends the cost model was written for)
    points = float((1 + 5 + _LEVELS.size) * _KRONROD[0].size)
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
            "is not computed. A copula of two series, such as Clayton or "
            "Frank, takes truncation: fit the series in pairs."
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


#: Kendall's tau beyond which a fitted pair-copula is reported as near
#: degenerate where rows have two censored series away from the ends
#: (``_warn_if_near_degenerate``)
_TAU_NEAR = 0.995


def _warn_if_near_degenerate(vine: VineCopula, params: Any, data: Any) -> None:
    """Warn, once, where the fitted vine has a pair-copula whose Kendall's
    tau is beyond ``_TAU_NEAR`` in size and the data have rows with two
    censored series away from the ends: such a row's likelihood is a
    quadrature in two dimensions, and next to a nearly degenerate
    pair-copula its integrand is a narrow ridge that the quadrature
    resolves less accurately (DECISIONS.md). Only the fitted model is
    checked, not the optimiser's trial points."""
    rows = int(onp.sum(_inner(vine.kind, vine.order, data.c) == 2))
    if not rows:
        return
    strong = [
        e for e in vine.describe(params) if abs(e["kendall_tau"]) > _TAU_NEAR
    ]
    if not strong:
        return
    top = max(strong, key=lambda e: abs(e["kendall_tau"]))
    pair = f"{top['pair'][0]} and {top['pair'][1]}"
    if top["given"]:
        pair += " given " + ", ".join(str(g) for g in top["given"])
    others = (
        f" ({len(strong)} pair-copulas in all are beyond it)"
        if len(strong) > 1
        else ""
    )
    warnings.warn(
        f"The fitted pair-copula of series {pair} ({top['family']}) has a "
        f"Kendall's tau of {top['kendall_tau']:.5f}, beyond "
        f"{_TAU_NEAR}{others}, and {rows} row(s) have two censored "
        "series away from the ends of the vine's order, whose likelihood "
        "is a quadrature in two dimensions. Its accuracy next to a nearly "
        "degenerate pair-copula was measured two ways. For vines of "
        "Gaussian pair-copulas, against the exact Gaussian copula: within "
        "2e-8 on ordinary rows, and 1e-6 (4e-10 relative) on rows whose "
        "log-likelihood is below -100, at partial correlations from "
        "1 - 1e-3 to 1 - 1e-9 (Kendall's tau 0.97 to 0.99997); with two or "
        "three of them that near 1 at once no accuracy is claimed (a row "
        "was seen off by about 1); Clayton "
        "vines that are a multivariate Clayton copula agree with it to "
        "1e-9. For others, only by how closely the two orders "
        "of nesting agree, which bounds neither: within 4e-8 to a "
        "Kendall's tau of 0.995, up to 0.2 apart at 0.999. Beyond 0.995 "
        "those rows' log-likelihood may be off by more than the 1e-8 "
        "stated for the quadrature. Put the series censored together at "
        "the ends of `order`, where their integral is in closed form, or "
        "model the pair as a deterministic relation.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _warn_if_order_for_censoring(
    kind: str, order: list, data: Any, dims: list, chosen: list
) -> None:
    """Warn, once, where the order a fit chose itself is not the one it
    would choose without the censoring, and that changes the model: more
    than two series are censored (so the ends were picked by the cost of
    integrating, :func:`_best_ends`), some fitted pair-copula is not a
    Gaussian (a vine of Gaussian pair-copulas is the Gaussian copula in
    every order), and the order differs from that of the strongest
    dependence alone (:func:`_default_order` without ends)."""
    from .elliptical import GaussianCopula

    censored = _censored_axes(data)
    if len(censored) <= 2:
        return
    if all(isinstance(f, GaussianCopula) for f in chosen):
        return
    plain = _default_order(
        kind,
        onp.column_stack([d["u"] for d in dims]),
        onp.column_stack([d["c"] == 0 for d in dims]),
    )
    if _same_vine(kind, plain, order):
        return
    ends = _ends(kind, order)
    warnings.warn(
        f"Vine.fit chose the order {list(order)}, with series {ends[0]} "
        f"and {ends[1]} at its ends, to reduce the integration over the "
        f"{len(censored)} censored series ({censored}); by the strength "
        f"of dependence alone it would be {list(plain)}. With pair-copulas "
        "other than the Gaussian the order changes the model: pass "
        f"order={list(order)} to fix it, and give the same order to "
        "compare fits of data with other censoring, or none.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _same_vine(kind: str, a: list, b: list) -> bool:
    """Whether two orders give the same vine: a D-vine's path read either
    way; a C-vine's roots in order, its last two in either order."""
    a, b = list(a), list(b)
    if kind == "d":
        return a == b or a == b[::-1]
    return a[:-2] == b[:-2] and set(a[-2:]) == set(b[-2:])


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
        x: npt.ArrayLike | None = None,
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
            each other censored series, over the whole censoring range,
            every value carried as its normal score so that the
            likelihood keeps its accuracy far in the tails (see the
            module's description for what was measured). Where the
            fitted vine has a pair-copula whose Kendall's tau is beyond
            0.995 and rows have two censored series away from the ends,
            the fit warns: those rows' likelihood was checked there
            only for Gaussian pair-copulas, against the exact Gaussian
            copula (within 2e-8 on ordinary rows), and for the multivariate
            Clayton, and may be off by more than the stated accuracy for
            others. A row may have
            up to two censored series away from the ends (four censored
            series with both ends); more is refused, saying to put the
            series censored together at the ends or to fit a Gaussian or
            Student-t copula. A row with one costs a few hundred
            evaluations of the density and a row with two tens of
            thousands (rows with the same values are computed once), so
            a fit with many rows of two is slow. Truncation is refused.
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
            the largest sum with the series left. With censored series
            the default depends on the censoring: the best such order
            with the censored series at the ends, where their integral
            is in closed form (with more than two censored series, the
            two at the ends are the pair that leaves the fewest rows
            with more than two censored series elsewhere, then the least
            to integrate). For a vine of pair-copulas other than the
            Gaussian, a different order is a different model, so the
            same data with other censoring, or none, can give another
            model by default; give ``order`` to compare such fits.
            Where more than two series are censored, some pair-copula
            is not a Gaussian and the order chosen is not the one the
            strength of dependence alone gives, the fit warns, naming
            both orders.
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
        given_order = order is not None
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
        if not given_order:
            _warn_if_order_for_censoring(structure, order, data, dims, chosen)
        init = vine._just_inside(theta) if theta.size else None
        model = Copula.fit(vine, data, margins=margins, how=how, init=init)
        _warn_if_near_degenerate(vine, model.params, data)
        return model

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
