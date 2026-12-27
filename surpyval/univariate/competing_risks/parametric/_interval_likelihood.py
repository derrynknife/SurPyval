"""
The joint likelihood of a parametric competing-risks model whose data hold
left-censored (``c = -1``) or interval-censored (``c = 2``) rows.

With exact and right-censored rows only, the likelihood is a product of one
factor per cause, and :class:`ParametricCompetingRisks` fits each cause on
its own. A row known to have failed from cause :math:`k` somewhere in
:math:`(a, b]` contributes instead the probability of that,

.. math::
    \\mathrm{CIF}_k(b) - \\mathrm{CIF}_k(a) = \\int_a^b f_k(u)
    \\prod_{j \\neq k} S_j(u)\\,du,

which holds every cause's parameters at once, so the causes are fitted
together here: one maximum-likelihood search over all of their parameters,
with the joint inverse Hessian as the covariance.

A row found failed in :math:`(a, b]` whose cause is not known (``e``
missing) contributes the probability that the first failure of any cause
fell in the window, the sum of those over the causes,

.. math::
    \\sum_k \\left(\\mathrm{CIF}_k(b) - \\mathrm{CIF}_k(a)\\right)
    = S(a) - S(b),

the all-cause survival over the window, which needs no quadrature.

The integral is taken as :meth:`ParametricCompetingRisks.cif` takes it, on
the cause's own probability scale :math:`p = F_k(u)`, where the integrand
is the other causes' survival, bounded by 1. The quadrature is
Gauss-Legendre on panels refined until the integral at a reference value
of the parameters holds to about :math:`10^{-12}`; the nodes are then held
fixed, so the likelihood is a smooth function of the parameters that
autograd differentiates exactly. The fit refines the nodes at its answer
and searches again until the answer no longer moves, so the reported
likelihood, gradient and Hessian are those with nodes refined at the
estimate.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd import hessian, jacobian, value_and_grad
from scipy.optimize import minimize

from surpyval.univariate.competing_risks._alone import (
    at_a_limit,
    at_once_or_never,
    lacks,
    refusal,
    runs_off_to,
    seen_by,
    spread_out,
    with_slope,
)
from surpyval.univariate.competing_risks.labels import label_mask
from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.univariate.parametric.fitters import is_local_minimum
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
    maximum_warnings_quiet,
    quiet_maximum_warnings,
    reached,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.warnings import collecting_warnings, ignoring_warnings

# Gauss-Legendre nodes and weights on (0, 1).
GL_X, GL_W = np.polynomial.legendre.leggauss(8)
GL_X = 0.5 * (GL_X + 1.0)
GL_W = 0.5 * GL_W
# The first panels of a window on its probability scale; a window from
# the start of the support (p = 0) is graded towards it in half decades,
# and one reaching the far tail towards p = 1, where the derivatives of
# the integrand in the parameters (a log t in a shape's) are integrably
# singular. The panels are then halved where the integral at the
# reference parameters is not yet accurate.
PANEL_BASE = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
PANEL_TO_ZERO = 10.0 ** np.arange(-16.0, -1.0, 0.5)
PANEL_TO_ONE = 1.0 - 10.0 ** np.arange(-2.0, -9.0, -1.0)
PANEL_RTOL = 1e-12
_MAX_PANELS = 400


def _gl(lo: npt.NDArray, hi: npt.NDArray) -> tuple:
    """Gauss-Legendre nodes and weights over each panel ``(lo, hi)``,
    one row per panel."""
    width = hi - lo
    return lo[:, None] + width[:, None] * GL_X, width[:, None] * GL_W


def _panels(phi: Any, lo: float, hi: float) -> npt.NDArray:
    """Breakpoints on ``(lo, hi)``, graded, then halved where the
    eight-point rule on a panel and on its two halves differ by more than
    ``PANEL_RTOL`` of the whole integral of ``phi`` (a vectorised function)."""
    edges = lo + (hi - lo) * PANEL_BASE
    if lo == 0:
        edges = np.concatenate([edges, hi * PANEL_TO_ZERO])
    edges = np.concatenate(
        [edges, PANEL_TO_ONE[(PANEL_TO_ONE > lo) & (PANEL_TO_ONE < hi)]]
    )
    edges = np.unique(edges)
    while True:
        a, b = edges[:-1], edges[1:]
        mid = 0.5 * (a + b)
        x, w = _gl(a, b)
        whole = np.sum(w * phi(x), axis=1)
        xl, wl = _gl(a, mid)
        xr, wr = _gl(mid, b)
        halves = np.sum(wl * phi(xl), axis=1) + np.sum(wr * phi(xr), axis=1)
        total = max(abs(float(np.sum(halves))), 1e-300)
        split = np.abs(halves - whole) > PANEL_RTOL * total
        if not split.any() or edges.size > _MAX_PANELS:
            return edges
        edges = np.sort(np.concatenate([edges, mid[split]]))


@dataclass
class _Above:
    """Points ``x`` with the mask of those strictly above a lower support
    end ``lo`` and the points with the others moved inside, so a function
    and its gradient are finite at every point (the masked ones are then
    replaced)."""

    mask: npt.NDArray
    safe: npt.NDArray

    @classmethod
    def of(cls, x: npt.NDArray, lo: float) -> _Above:
        x = np.asarray(x, dtype=float)
        mask = np.isfinite(x) & (x > lo)
        inside = (lo + 1.0) if np.isfinite(lo) else 0.0
        return cls(mask=mask, safe=np.where(mask, x, inside))


def _H(dist: Any, at: _Above, p: Any) -> Any:
    """The cumulative hazard at the points of ``at``, 0 at or below the
    support's lower end."""
    if not at.mask.any():
        return anp.zeros(at.mask.shape)
    return anp.where(at.mask, dist.Hf(at.safe, *p), 0.0)


@dataclass
class _CauseRows:
    """The rows of one cause's events, grouped by kind."""

    # exact failures: count and every cause's view of the time
    n_exact: npt.NDArray
    exact_at: list
    # left- and interval-censored failures: count and window
    n_window: npt.NDArray
    a: npt.NDArray
    b: npt.NDArray
    # the quadrature (set by JointData.adapt): every cause's view of the
    # nodes, and the weights, one row per window, zero-padded
    U_at: list = field(default_factory=list)
    W: npt.NDArray = field(default_factory=lambda: np.zeros((0, 0)))
    # which of the prepared (merged) rows each exact and window row is
    index_exact: npt.NDArray = field(
        default_factory=lambda: np.zeros(0, dtype=int)
    )
    index_window: npt.NDArray = field(
        default_factory=lambda: np.zeros(0, dtype=int)
    )


@dataclass
class JointData:
    """The data of a joint fit, prepared once: rows with the same values
    merged, every point moved inside each cause's support."""

    causes: list
    dists: list
    sizes: list
    los: list
    rows: list  # one _CauseRows per cause
    censored_at: list  # every cause's view of the right-censored times
    n_censored: npt.NDArray
    entry_at: list  # every cause's view of the entry times
    n_entry: npt.NDArray
    n_obs: float
    n_ic: float
    bounds: list = field(default_factory=list)
    # failures found in a window whose cause is not known: count and
    # every cause's view of each window's ends (a, b]
    n_unknown: npt.NDArray = field(default_factory=lambda: np.zeros(0))
    unknown_a: list = field(default_factory=list)
    unknown_b: list = field(default_factory=list)
    # which of the prepared (merged) rows each censored, entry and
    # unknown-cause row is, so a row's entry term can be carried into its
    # own log-likelihood (WAIC and leave-one-out a row)
    index_censored: npt.NDArray = field(
        default_factory=lambda: np.zeros(0, dtype=int)
    )
    index_entry: npt.NDArray = field(
        default_factory=lambda: np.zeros(0, dtype=int)
    )
    index_unknown: npt.NDArray = field(
        default_factory=lambda: np.zeros(0, dtype=int)
    )
    n_rows: int = 0

    def adapt(self, theta: npt.NDArray) -> None:
        """Set every window's quadrature for the parameters ``theta``."""
        params = split(np.asarray(theta, dtype=float), self.sizes)
        for i, rows in enumerate(self.rows):
            if not rows.n_window.size:
                continue
            nodes, weights = [], []
            for a, b in zip(rows.a, rows.b):
                U, W = _window_nodes(self, i, params, a, b)
                nodes.append(U)
                weights.append(W)
            M = max(u.size for u in nodes)
            U = np.zeros((len(nodes), M))
            W = np.zeros((len(nodes), M))
            for r, (u, w) in enumerate(zip(nodes, weights)):
                U[r, : u.size] = u
                U[r, u.size :] = u[-1] if u.size else 1.0
                W[r, : w.size] = w
            rows.U_at = [_Above.of(U, lo) for lo in self.los]
            rows.W = W


def _window_nodes(
    data: JointData, i: int, params: list, a: float, b: float
) -> tuple:
    """Nodes in time and weights for the integral over ``(a, b]`` of
    cause ``i``'s sub-density, on its probability scale at ``params``."""
    dist, p_i = data.dists[i], params[i]
    with np.errstate(all="ignore"):
        Pa = (
            float(np.ravel(dist.ff(np.array([a]), *p_i))[0])
            if (np.isfinite(a))
            else 0.0
        )
        Pb = float(np.ravel(dist.ff(np.array([b]), *p_i))[0])

    def time_at(p: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.asarray(dist.qf(np.clip(p, 0.0, 1.0), *p_i), float)

    def later_than(q: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.asarray(dist.isf(np.clip(q, 0.0, 1.0), *p_i), float)

    def others(u: npt.NDArray) -> npt.NDArray:
        H = np.zeros(u.shape)
        for j, d in enumerate(data.dists):
            if j != i:
                at = _Above.of(u, data.los[j])
                with np.errstate(all="ignore"):
                    H = H + np.where(
                        at.mask, np.asarray(d.Hf(at.safe, *params[j])), 0.0
                    )
        return np.exp(-H)

    at: Any = time_at
    lost = not Pb - Pa > 1e-13 * max(Pb, 1e-300)
    if Pa > 0.5:
        # Above the median F(a) and F(b) are next to 1, and their
        # difference loses its digits: on the survival scale, S(b) to S(a).
        with np.errstate(all="ignore"):
            Qa, Qb = np.asarray(dist.sf(np.array([a, b]), *p_i), dtype=float)
        lost = not Qa - Qb > 1e-13 * max(Qa, 1e-300)
        Pa, Pb, at = float(Qb), float(Qa), later_than
    if not lost:
        edges = _panels(lambda p: others(at(p)), Pa, Pb)
        P, Wp = _gl(edges[:-1], edges[1:])
        U = at(P).ravel()
        with np.errstate(all="ignore"):
            f = np.asarray(dist.df(U, *p_i), dtype=float)
        ok = np.isfinite(U) & (f > 1e-300) & np.isfinite(f)
        W = np.where(ok, Wp.ravel() / np.where(ok, f, 1.0), 0.0)
        U = np.where(ok, U, b)
        return U, W
    # A window that the cause's probability scale cannot resolve (F, or S,
    # is the same at both ends in double precision): in time.
    lo = a if np.isfinite(a) else b - 1.0
    U, W = _gl(np.array([lo]), np.array([b]))
    return U.ravel(), W.ravel()


def _support_lo(dist: Any) -> float:
    return float(getattr(dist, "support", (-np.inf, np.inf))[0])


def prepare(
    causes: list,
    dists: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    t: npt.NDArray,
) -> JointData:
    """Check and arrange the data of a joint fit (see the module
    docstring); raise a ``ValueError`` saying what to do where a row
    cannot be used. The quadrature is set by :meth:`JointData.adapt`."""
    for k, dist in zip(causes, dists):
        if not isinstance(dist, ParametricFitter):
            raise ValueError(
                f"cause {k!r}: left- or interval-censored rows are fitted "
                "jointly over every cause's parameters, which needs a "
                "SurPyval parametric distribution (Weibull, LogNormal, "
                f"...) for each cause, not {type(dist).__name__}."
            )
        if dist.discrete:
            raise ValueError(
                f"cause {k!r}: left- or interval-censored rows are "
                "supported with continuous distributions only; "
                f"{dist.name} is discrete. Use a continuous distribution, "
                "or drop those rows."
            )
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        xl = xr = x
    else:
        xl, xr = x[:, 0], x[:, 1]
    tl = np.asarray(t, dtype=float)[:, 0]
    c = np.asarray(c, dtype=float)
    n = np.asarray(n, dtype=float)
    index = {k: i for i, k in enumerate(causes)}
    ci = np.array([-1 if v is None else index[v] for v in e], dtype=float)
    window = (c == -1) | (c == 2)
    if ((c == 0) & (ci == -1)).any():
        raise ValueError(
            "An exact failure (c = 0) needs its cause in 'e'; a missing "
            "event is a censored row (c = 1) or a failure in a window from "
            "an unknown cause (c = -1 or 2)."
        )

    # Rows with the same values are one row with their counts summed.
    key = np.column_stack([c, ci, xl, xr, tl])
    key = np.where(np.isfinite(key), key, np.sign(key) * 1e308)
    uniq, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = np.ravel(inverse)
    counts = np.bincount(inverse, weights=n, minlength=uniq.shape[0])
    first = np.zeros(uniq.shape[0], dtype=int)
    first[inverse[::-1]] = np.arange(inverse.size)[::-1]
    c, ci, xl, xr, tl = c[first], ci[first], xl[first], xr[first], tl[first]
    n = counts
    window = (c == -1) | (c == 2)

    los = [_support_lo(d) for d in dists]

    def views(points: npt.NDArray) -> list:
        return [_Above.of(points, lo) for lo in los]

    rows = []
    for i in range(len(causes)):
        mine = ci == i
        ex = mine & (c == 0)
        win = mine & window
        rows.append(
            _CauseRows(
                n_exact=n[ex],
                exact_at=views(xl[ex]),
                n_window=n[win],
                a=np.where(c[win] == -1, tl[win], xl[win]),
                b=xr[win],
                index_exact=np.flatnonzero(ex),
                index_window=np.flatnonzero(win),
            )
        )
    cens = c == 1
    entry = np.isfinite(tl)
    unknown = window & (ci == -1)
    a_unknown = np.where(c[unknown] == -1, tl[unknown], xl[unknown])
    bounds: list = []
    for d in dists:
        bounds += list(d.bounds)
    return JointData(
        causes=list(causes),
        dists=list(dists),
        sizes=[d.k for d in dists],
        los=los,
        rows=rows,
        censored_at=views(xl[cens]),
        n_censored=n[cens],
        entry_at=views(tl[entry]),
        n_entry=n[entry],
        n_obs=float(n.sum()),
        n_ic=float(ic_sample_size(c, n)),
        bounds=bounds,
        n_unknown=n[unknown],
        unknown_a=views(a_unknown),
        unknown_b=views(xr[unknown]),
        index_censored=np.flatnonzero(cens),
        index_entry=np.flatnonzero(entry),
        index_unknown=np.flatnonzero(unknown),
        n_rows=int(n.size),
    )


def split(theta: Any, sizes: list) -> list:
    """``theta`` cut into each cause's parameters."""
    out, start = [], 0
    for size in sizes:
        out.append([theta[start + j] for j in range(size)])
        start += size
    return out


def neg_ll(theta: Any, data: JointData) -> Any:
    """The joint negative log-likelihood at ``theta``, every cause's
    parameters in turn (autograd differentiates it), with the quadrature
    last set by :meth:`JointData.adapt`."""
    params = split(theta, data.sizes)
    dists = data.dists
    K = len(dists)
    ll = 0.0
    for j in range(K):
        # Right-censored rows: -H(x), every cause's cumulative hazard;
        # delayed entry: + H(tl), every row conditioned on reaching tl.
        ll = ll - anp.sum(
            data.n_censored * _H(dists[j], data.censored_at[j], params[j])
        )
        ll = ll + anp.sum(
            data.n_entry * _H(dists[j], data.entry_at[j], params[j])
        )
    for i, rows in enumerate(data.rows):
        if rows.n_exact.size:
            # h_i(x) S(x) = f_i(x) prod_{j != i} S_j(x)
            ll = ll + anp.sum(
                rows.n_exact
                * dists[i].log_df(rows.exact_at[i].safe, *params[i])
            )
            for j in range(K):
                if j != i:
                    ll = ll - anp.sum(
                        rows.n_exact
                        * _H(dists[j], rows.exact_at[j], params[j])
                    )
        if rows.n_window.size:
            ll = ll + anp.sum(
                rows.n_window
                * anp.log(window_probability(i, rows, data, params))
            )
    if data.n_unknown.size:
        # A failure of some cause in (a, b]: S(a) - S(b), the all-cause
        # survival over the window, as log S(a) + log(1 - S(b) / S(a)).
        H_a = 0.0
        H_b = 0.0
        for j in range(K):
            H_a = H_a + _H(dists[j], data.unknown_a[j], params[j])
            H_b = H_b + _H(dists[j], data.unknown_b[j], params[j])
        ll = ll + anp.sum(
            data.n_unknown * (-H_a + anp.log(-anp.expm1(H_a - H_b)))
        )
    return -ll


def window_probability(
    i: int, rows: _CauseRows, data: JointData, params: list
) -> Any:
    """Each window's probability of a failure from cause ``i`` in it,
    :math:`\\int_a^b f_i(u) \\prod_{j \\neq i} S_j(u)\\,du`."""
    dists = data.dists
    U_i = rows.U_at[i]
    f = anp.where(U_i.mask, dists[i].df(U_i.safe, *params[i]), 0.0)
    H_o = 0.0
    for j in range(len(dists)):
        if j != i:
            H_o = H_o + _H(dists[j], rows.U_at[j], params[j])
    return anp.sum(rows.W * f * anp.exp(-H_o), axis=1)


# -- the fit ---------------------------------------------------------------


def _to_natural(bounds: list) -> Any:
    """The map from the unbounded search space to the parameters: log of
    the distance from a one-sided bound, logit between two."""

    def natural(u: Any) -> Any:
        out = []
        for j, (lo, hi) in enumerate(bounds):
            v = u[j]
            if lo is not None and hi is not None:
                out.append(lo + (hi - lo) / (1.0 + anp.exp(-v)))
            elif lo is not None:
                out.append(lo + anp.exp(v))
            elif hi is not None:
                out.append(hi - anp.exp(v))
            else:
                out.append(v)
        return anp.array(out)

    return natural


def _to_search(theta: npt.NDArray, bounds: list) -> npt.NDArray:
    out = []
    for v, (lo, hi) in zip(theta, bounds):
        if lo is not None and hi is not None:
            q = (v - lo) / (hi - lo)
            out.append(np.log(q) - np.log1p(-q))
        elif lo is not None:
            out.append(np.log(v - lo))
        elif hi is not None:
            out.append(np.log(hi - v))
        else:
            out.append(v)
    return np.array(out, dtype=float)


@dataclass
class JointFit:
    """What :func:`fit` found: the parameters, each cause's, the joint
    covariance (``None`` where the Hessian is not positive definite), the
    negative log-likelihood and whether it is a verified maximum."""

    theta: npt.NDArray
    params: list
    covariance: npt.NDArray | None
    neg_ll: float
    maximum: str
    k: int
    n_ic: float


def fit(data: JointData, init: npt.NDArray) -> JointFit:
    """Maximise the joint likelihood from ``init`` (the causes' own
    approximate fits): BFGS in the unbounded space, then Newton steps,
    with the quadrature refined at each answer until the answer no longer
    moves; checked to be a verified maximum (zero gradient,
    positive-definite Hessian), as every SurPyval maximum-likelihood fit
    is."""
    natural = _to_natural(data.bounds)
    scale = max(data.n_obs, 1.0)

    def objective(u: Any) -> Any:
        return neg_ll(natural(u), data) / scale

    vg = value_and_grad(objective)
    hess_u = hessian(objective)

    def safe_vg(u: npt.NDArray) -> tuple:
        with np.errstate(all="ignore"):
            val, g = vg(u)
        if not np.isfinite(val) or not np.all(np.isfinite(g)):
            return np.inf, np.zeros_like(u)
        return float(val), np.asarray(g, dtype=float)

    def newton(u: npt.NDArray) -> npt.NDArray:
        # Newton steps, halved until the objective falls.
        for _ in range(20):
            f0, g = safe_vg(u)
            with np.errstate(all="ignore"):
                h = np.asarray(hess_u(u), dtype=float)
            try:
                step = np.linalg.solve(h, g)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            # A step is taken where the objective falls or, as near the
            # optimum it stops falling measurably, where its gradient does.
            t = 1.0
            while t > 1e-6:
                f1, g1 = safe_vg(u - t * step)
                if f1 < f0 or (
                    f1 <= f0 + 1e-12 * abs(f0)
                    and np.max(np.abs(g1)) < np.max(np.abs(g))
                ):
                    break
                t /= 2
            if t <= 1e-6:
                break
            u = u - t * step
            if np.max(np.abs(t * step)) < 1e-12:
                break
        return u

    theta = np.asarray(init, dtype=float)
    u = _to_search(theta, data.bounds)
    with ignoring_warnings(RuntimeWarning):
        for round_ in range(6):
            data.adapt(theta)
            if round_ == 0:
                res = minimize(
                    safe_vg, u, jac=True, method="BFGS", options={"gtol": 1e-9}
                )
                if np.isfinite(res.fun):
                    u = np.asarray(res.x, dtype=float)
            u_new = newton(u)
            moved = np.max(np.abs(u_new - u))
            u = u_new
            theta = np.asarray(natural(u), dtype=float)
            if round_ > 0 and moved < 1e-9:
                break
    theta = np.asarray(natural(u), dtype=float)

    def nll_natural(v: Any) -> Any:
        return neg_ll(v, data)

    jac_nat = jacobian(nll_natural)
    hess_nat = hessian(nll_natural)
    with np.errstate(all="ignore"):
        value = float(nll_natural(theta))
        verified = np.isfinite(value) and is_local_minimum(
            nll_natural,
            jac_nat,
            hess_nat,
            theta,
            obj_scale=data.n_obs,
        )
        try:
            H = np.asarray(hess_nat(theta), dtype=float)
            np.linalg.cholesky(H)
            cov: npt.NDArray | None = np.linalg.inv(H)
        except (np.linalg.LinAlgError, ValueError):
            cov = None
    if not verified:
        warn_unverified(
            UNVERIFIED,
            advice="check that the data hold enough failures of each "
            "cause to estimate its parameters",
        )
    return JointFit(
        theta=theta,
        params=[np.asarray(p, dtype=float) for p in split(theta, data.sizes)],
        covariance=cov,
        neg_ll=value,
        maximum=reached(verified),
        k=int(theta.size),
        n_ic=data.n_ic,
    )


#: What the warning of a fit that is not verified is about.
UNVERIFIED = "The joint competing-risks fit (left- or interval-censored rows)"


#: The slopes that a law which has run off is given to search again from.
_SLOPES = (0.5, 1.0, 2.0, 4.0, 8.0)


@dataclass
class RanOff:
    """What of a joint fit has run off: a warning's words, and how much more
    likely the limit is than the fit; and the causes' positions."""

    why: str
    fix: str
    up: float
    which: list


def ran_off(
    causes: list,
    dists: list,
    data: JointData,
    found: JointFit,
    rows: tuple,
) -> "RanOff | None":
    """Where one cause's law has run off to a failure at the start or never
    (:func:`.._alone.at_once_or_never`) or to a single age
    (:func:`.._alone.runs_off_to`), or the laws have together
    (:func:`.._alone.at_a_limit`). It can be as flat there as a peak."""
    if not np.isfinite(found.neg_ll):
        return None
    flat = at_once_or_never(dists, found.params, causes, rows, found.neg_ll)
    if flat:
        return RanOff(
            "; ".join(
                f"the {dists[k].name} of cause {causes[k]!r} runs off to a "
                "limit, by which a unit fails from it at the start (with the "
                f"chance {gone:.3g}) or never (the log-likelihood "
                f"{max(up, 0.0):.2g} higher there than at the fit)"
                for k, gone, up in flat
            ),
            "provide failures of that cause at known ages, or in windows "
            "that open after the start, or fit it a distribution of one "
            "parameter (Exponential)",
            max(up for *_, up in flat),
            [k for k, *_ in flat],
        )
    if found.maximum not in PASSED_CHECKS:
        return None
    ages = np.unique(np.asarray(rows[0], dtype=float))
    ages = ages[np.isfinite(ages)]

    def value(theta: npt.NDArray) -> float:
        with np.errstate(all="ignore"), ignoring_warnings():
            data.adapt(theta)
            return float(neg_ll(theta, data))

    try:
        gone = runs_off_to(dists, found.params, ages, value)
    finally:
        data.adapt(found.theta)
    if gone:
        return RanOff(
            "; ".join(
                f"the {dists[k].name} of cause {causes[k]!r} gathers at the "
                f"one age {at:g}"
                for k, at in gone
            )
            + ": the likelihood is no lower the more it does",
            "provide failures of that cause at known ages, or in more "
            "windows, or fit it a distribution of one parameter "
            "(Exponential)",
            0.0,
            [k for k, _ in gone],
        )
    begins = min(float(dist.support[0]) for dist in dists)
    x, c, n, e, entry = rows
    if at_a_limit(x, c, n, e, entry, begins, found.neg_ll, near=1e-6):
        return RanOff(
            "the chances of the windows and causes seen come to their shares "
            "in the data, the most that there is, which no laws reach: the "
            "laws run off together",
            "provide failures at known ages, or units still running, or fit "
            "the causes a distribution of one parameter (Exponential)",
            0.0,
            [],
        )
    return None


def settled(
    causes: list,
    dists: list,
    data: JointData,
    search: Callable[[], JointFit],
    rows: tuple,
) -> JointFit:
    """The joint fit that ``search`` finds. Where that has run off
    (:func:`ran_off`), the search is made again with the laws that did at
    ordinary slopes, their chance to fail by the middle age kept, and the
    highest end is taken, one that has run off by its limit. If that is such
    a one, ``maximum`` is ``"no finite maximum"``, with a warning that says
    what ran off, and the fit is the highest of those that ran off."""
    with collecting_warnings() as said:
        found = search()
    gone = ran_off(causes, dists, data, found, rows)
    if gone is not None and not maximum_warnings_quiet():
        ends: list[tuple[JointFit, RanOff | None, list]] = [
            (found, gone, said)
        ]
        for init in _ordinary(dists, found.params, gone.which, rows):
            with collecting_warnings() as again:
                other = fit(data, init)
            if np.isfinite(other.neg_ll):
                off = ran_off(causes, dists, data, other, rows)
                ends.append((other, off, again))
        # (a limit is counted for the fit that is on its way there; of those
        # whose limits no finite end passes, the fit that is highest itself)
        finite = min(
            (end[0].neg_ll for end in ends if end[1] is None), default=np.inf
        )
        told = [
            end
            for end in ends
            if end[1] is not None
            and end[0].neg_ll - max(end[1].up, 0.0) <= finite
        ]
        found, gone, said = min(
            told or [end for end in ends if end[1] is None],
            key=lambda end: end[0].neg_ll,
        )
        data.adapt(found.theta)
    for w in said:
        # (what has run off is told of instead)
        if gone is None or UNVERIFIED not in str(w.message):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if gone is None:
        return found
    warn_no_maximum(
        gone.why,
        (
            "Its estimates, standard errors and bounds mean nothing"
            if gone.which
            else "The estimates, their standard errors and bounds mean nothing"
        ),
        gone.fix,
    )
    return replace(found, maximum="no finite maximum")


def _ordinary(
    dists: list, params: list, which: list, rows: tuple
) -> "list[npt.NDArray]":
    """Starts for a search: the ``params`` of a fit, with the laws ``which``
    given each of :data:`_SLOPES`."""
    ages = np.unique(np.asarray(rows[0], dtype=float))
    at = float(np.median(ages[np.isfinite(ages) & (ages > 0)]))
    out = []
    for slope in _SLOPES:
        start = [np.array(p) for p in params]
        for k in which:
            start[k] = with_slope(dists[k], params[k], at, slope)
        out.append(np.concatenate(start))
    return out if which else []


def start(
    causes: list,
    dists: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    t: npt.NDArray,
) -> tuple[npt.NDArray, dict[str, str]]:
    """Starting values: each cause fitted on its own, its own windows kept
    as they are, another cause's window right censored at its lower end
    (a left-censored row of another cause, which says only that the unit
    reached its entry, left out), as if the causes did not compete inside
    the windows. A cause that alone has no best law is refused where it is
    proven that the causes together have none either
    (:mod:`~surpyval.univariate.competing_risks._alone`). Of any other such
    cause the second value says what the data lack (:mod:`~surpyval.utils.
    unsettled`)."""
    x = np.asarray(x, dtype=float)
    X = np.column_stack([x, x]) if x.ndim == 1 else x
    c = np.asarray(c)
    out = []
    doubts = {}
    why = refusal(dists, causes, x, c, n, e, t[:, 0])
    for k, dist in zip(causes, dists):
        mine = label_mask(e, k)
        c_k = np.where(mine & (c != 1), c, 1).astype(int)
        X_k = X.copy()
        other = ~mine & ((c == 2) | (c == -1))
        X_k[other & (c == 2), 1] = X_k[other & (c == 2), 0]
        # (one starting at the unit's entry says nothing either)
        keep = ~(other & ((c == -1) | (X[:, 0] <= t[:, 0])))
        n_k, t_k = np.asarray(n)[keep], t[keep]
        with ignoring_warnings(), quiet_maximum_warnings():
            try:
                model = dist.fit(x=X_k[keep], c=c_k[keep], n=n_k, t=t_k)
            except NoFiniteMaximumError:
                low = float(dist.support[0])
                seen = seen_by(k, causes, low, x, c, n, e, t[:, 0])
                if why:
                    raise
                doubts[f"cause {k!r}"] = lacks(seen)
                own = c_k[keep] != 1
                x_k, flags = spread_out(X_k[keep], c_k[keep], own, low)
                with fit_anyway():
                    model = dist.fit(x=x_k, c=flags, n=np.tile(n_k, 5))
        out.append(np.ravel(np.asarray(model.params, dtype=float)))
    # (each cause alone has a best law)
    if why and refusal_wanted():
        raise NoFiniteMaximumError(why)
    return np.concatenate(out), doubts
