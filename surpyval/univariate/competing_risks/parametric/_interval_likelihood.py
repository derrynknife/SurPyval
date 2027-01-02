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

Where the cause's shape is near 0, a part of its failures that counts comes
at ages too small for a floating-point number, or for the density there to
be one (a Weibull of shape 0.005 and scale 1 has 2% of them below
:math:`10^{-323}`). The nodes then start at a small age instead, and
:func:`chance_before` gives the chance of the ages before it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import hessian, jacobian, value_and_grad
from scipy.optimize import minimize

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.competing_risks._alone import (
    SCALES,
    at_a_limit,
    at_once_or_never,
    gathered,
    lacks,
    refusal,
    runs_off_to,
    seen_by,
    spread_out,
    with_slope,
)
from surpyval.univariate.competing_risks._given_entry import (
    CauseLife,
    Rows,
    far_rows,
    ll_of,
    plain,
)
from surpyval.univariate.competing_risks.labels import label_mask
from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.univariate.parametric.fitters import is_local_minimum
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.utils.aliases import own_name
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
# The share of a window's integral that its nodes may leave out at the
# smallest ages; past it those ages are taken by :func:`chance_before`.
LEFT_OUT = 1e-14
# The age above which no density is too large for a floating-point number.
SMALL_AGE = 1e-100
# A cause with a node below this share of its window's end has its density
# taken by its log, together with that of the node's weight: at such ages
# the density is next to too large for a number, and is so as soon as a
# search moves on, or its slope is, though their product is no more than 1.
SMALL_SHARE = 1e-100
# Shares of a window's end at which an age to start from is looked for,
# beside its nodes: those of a law that spreads out without end (a
# LogNormal of sigma 1e6) may every one be at an age that rounds to 0.
LADDER = 10.0 ** -np.arange(10.0, 300.0, 10.0)
# What a step of Newton's method that is no shorter than half of the one
# before must gain in the log-likelihood for the search to go on. Next to a
# peak each step is a small part of the one before. Along a ridge, as where
# a law goes to "at once or never", they are not, and a search would go on
# until a scale is too large for a number.
RIDGE_GAIN = 1e-3
# (and how long such a step is, in the logs of the scales and shapes)
RIDGE_STEP = 0.1


def _gl(lo: npt.NDArray, hi: npt.NDArray) -> tuple:
    """Gauss-Legendre nodes and weights over each panel ``(lo, hi)``,
    one row per panel."""
    width = hi - lo
    return lo[:, None] + width[:, None] * GL_X, width[:, None] * GL_W


# The rule of :func:`chance_before`, for the integral over (0, inf) of
# exp(-w) times a function of w: the trapezoidal rule in y, w = exp(y -
# exp(-y)), whose terms die off doubly exponentially at both ends. It holds
# to 1e-15 for ratios of the slopes up to 3, and to 1e-8 up to 300.
_y = np.arange(-33, 30) / 8.0
_BEFORE_W = np.exp(_y - np.exp(-_y))
_BEFORE_S = np.exp(-_BEFORE_W)
_BEFORE_WEIGHT = _BEFORE_S * _BEFORE_W * (1.0 + np.exp(-_y)) / 8.0


def first_age(smallest: Any, b: Any) -> Any:
    """The age the nodes of a window ``(0, b]`` start from where they
    cannot start from 0: above the ``smallest`` age at which every cause's
    density is a number, as the parameters move about in a search, by a
    factor of 1e16 (less where ``b`` is not far above it)."""
    log_first = np.log(smallest)
    up = np.minimum(0.5 * (np.log(b) - log_first), np.log(1e16))
    return np.exp(log_first + up)


def chance_before(H: Any, log_h: Any, others: list) -> Any:
    """The chance of a failure from a cause before a small age ``u``, by
    its own cumulative hazard ``H`` and the log of its hazard rate at ``u``
    and those of the ``others``, a list of pairs.

    Next to 0 a cumulative hazard is a power of the age, so that of another
    cause is a power of this one's, :math:`H_j(v) = H_j(u) s^{r_j}` where
    :math:`s = H(v) / H(u)`, with :math:`r_j` the ratio of the slopes of
    their logs in the log of the age. The chance is then

    .. math::
        H(u) \\int_0^1 \\exp\\{-H(u) s - \\sum_j H_j(u) s^{r_j}\\}\\,ds,

    which needs no age below ``u`` (it is taken over :math:`w = -\\log s`).
    It is exact for Weibull lives, and for any law where no other cause has
    failures before ``u``. Other laws are powers of the age only while
    ``H`` is small, and at the shapes this is for it need not be. The error
    of one cause's chance in a whole window, against integrals of 50 digits:
    none to be seen for shapes of 0.05 and more; for LogLogistics beside
    another cause about 4e-6 of the chance at a shape of 0.005 and 2e-4 near
    0.001; for LogNormals of sigma 300 and 400 4e-6; up to 7% for a Gamma of
    shape 0.0006 beside a Weibull of 0.0006; about 1% for two laws next to
    "at once or never" (LogNormals of sigma 3e4 and 2e4). (In the sum over
    the causes, 1 - S whatever the ratios are, these errors cancel.)
    """
    H, log_h = anp.reshape(H, (-1, 1)), anp.reshape(log_h, (-1, 1))
    gone = H * _BEFORE_S
    for H_j, log_h_j in others:
        H_j = anp.reshape(H_j, (-1, 1))
        # (a cause with next to no failures by then takes nothing away; and
        # the slopes of the ratio divide by up to the cube of its hazard)
        some = H_j > 1e-50
        safe = anp.where(some, H_j, 1.0)
        ratio = anp.exp(anp.reshape(log_h_j, (-1, 1)) - log_h) * H / safe
        ratio = anp.where(some, ratio, 1.0)
        gone = gone + anp.where(some, H_j, 0.0) * anp.exp(-ratio * _BEFORE_W)
    return H[:, 0] * anp.dot(anp.exp(-gone), _BEFORE_WEIGHT)


def early_windows(ages: npt.NDArray) -> tuple:
    """The windows with an age in ``ages`` (not 0), and for every window
    its place among them, or the place after the last."""
    early = np.flatnonzero(ages > 0)
    place = np.full(ages.size, early.size)
    place[early] = np.arange(early.size)
    return early, place


def at_every_window(values: Any, place: npt.NDArray) -> Any:
    """``values``, one for each of the early windows, at every window by
    its ``place`` (:func:`early_windows`): 0 at the others."""
    return anp.concatenate([values, np.zeros(1)])[place]


def _panels(
    phi: Any, lo: float, hi: float, from_start: bool = False, later: int = 1
) -> npt.NDArray:
    """Breakpoints on ``(lo, hi)``, graded, then halved where the
    eight-point rule on a panel and on its two halves differ by more than
    ``PANEL_RTOL`` of the whole integral of ``phi`` (a vectorised function).

    Those of a window from the start of the support are graded towards it. So
    are those of one that starts where another cause is striking: ``phi``,
    the chance that no other has struck by then, is highest at the window's
    start (``lo``, or ``hi`` where the ages are ``later`` the lower the
    probability, -1), and where it has fallen to less than half of that by
    the first of the nodes, all of the integral can be before them."""
    edges = lo + (hi - lo) * PANEL_BASE
    start, width = (lo, hi - lo) if later > 0 else (hi, lo - hi)
    graded = lo == 0 or from_start
    if not graded:
        first = start + width * PANEL_BASE[1] * GL_X[0]
        at_start, by_then = phi(np.array([start, first]))
        graded = by_then < 0.5 * at_start
    if graded:
        edges = np.concatenate([edges, start + width * PANEL_TO_ZERO])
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
    # whether the density at the nodes is found by its log (SMALL_SHARE),
    # and then the logs of the weights
    by_log: bool = False
    log_W: npt.NDArray = field(default_factory=lambda: np.zeros((0, 0)))
    # the windows whose nodes start at a small age and not at 0, every
    # window's place among them, and every cause's view of that age
    early: npt.NDArray = field(default_factory=lambda: np.zeros(0, dtype=int))
    place: npt.NDArray = field(default_factory=lambda: np.zeros(0, dtype=int))
    early_at: list = field(default_factory=list)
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
    # every prepared row, for those taken given their start (_given_entry)
    table: Any = None

    def lives(self, params: list) -> list:
        """Each cause's functions of ages, as :func:`ll_of` takes them."""

        def of(dist: Any, lo: float, p: Any) -> CauseLife:
            def hf(x: npt.NDArray, rows: npt.NDArray) -> Any:
                at = _Above.of(x, lo)
                return anp.where(at.mask, dist.hf(at.safe, *p), 0.0)

            return CauseLife(lambda x, _: _H(dist, _Above.of(x, lo), p), hf)

        return [of(*each) for each in zip(self.dists, self.los, params)]

    def adapt(self, theta: npt.NDArray) -> None:
        """Set every window's quadrature for the parameters ``theta``."""
        params = split(np.asarray(theta, dtype=float), self.sizes)
        for i, rows in enumerate(self.rows):
            if not rows.n_window.size:
                continue
            nodes, weights, first = [], [], []
            for a, b in zip(rows.a, rows.b):
                U, W, age = _window_nodes(self, i, params, a, b)
                nodes.append(U)
                weights.append(W)
                first.append(age)
            M = max(u.size for u in nodes)
            U = np.zeros((len(nodes), M))
            W = np.zeros((len(nodes), M))
            for r, (u, w) in enumerate(zip(nodes, weights)):
                U[r, : u.size] = u
                U[r, u.size :] = u[-1] if u.size else 1.0
                W[r, : w.size] = w
            rows.U_at = [_Above.of(U, lo) for lo in self.los]
            rows.W = W
            rows.by_log = self.los[i] == 0 and bool(
                np.any(U < SMALL_SHARE * rows.b[:, None])
            )
            if rows.by_log:
                with np.errstate(divide="ignore"):
                    rows.log_W = np.log(W)
            ages = np.array(first)
            rows.early, rows.place = early_windows(ages)
            rows.early_at = [
                _Above.of(ages[rows.early], lo) for lo in self.los
            ]


def _window_nodes(
    data: JointData, i: int, params: list, a: float, b: float
) -> tuple:
    """Nodes in time and weights for the integral over ``(a, b]`` of
    cause ``i``'s sub-density, on its probability scale at ``params``, and
    the age they start from where they cannot start from 0 (else 0)."""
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

    def nodes(lo: float, early: float = 0.0) -> tuple:
        """The nodes from the probability ``lo``, reached at the age
        ``early`` where that is not 0, the share of it each stands for,
        their densities and which can be used."""

        def age_at(p: npt.NDArray) -> npt.NDArray:
            U = at(p)
            # A quantile may round to 0 though the age is above ``early``
            # (a LogLogistic's, before it is multiplied by a scale of
            # 1e300): by halving, in the log of the age.
            low = ~(U >= early) if early else np.zeros(U.shape, dtype=bool)
            if low.any():
                below = np.full(int(low.sum()), np.log(early))
                above = np.full(below.shape, np.log(b))
                for _ in range(60):
                    mid = 0.5 * (below + above)
                    with np.errstate(all="ignore"):
                        F = np.asarray(dist.ff(np.exp(mid), *p_i), float)
                    under = F < p[low]
                    below = np.where(under, mid, below)
                    above = np.where(under, above, mid)
                U[low] = np.exp(above)
            return U

        edges = _panels(
            lambda p: others(age_at(p)),
            lo,
            Pb,
            early > 0,
            1 if at is time_at else -1,
        )
        P, Wp = _gl(edges[:-1], edges[1:])
        U = age_at(P).ravel()
        with np.errstate(all="ignore"):
            f = np.asarray(dist.df(U, *p_i), dtype=float)
        return U, Wp.ravel(), f, np.isfinite(U) & (f > 1e-300) & np.isfinite(f)

    if not lost:
        U, Wp, f, ok = nodes(Pa)
        age = 0.0
        if Pa == 0 and data.los[i] == 0 and U.min() < SMALL_AGE:
            ages = np.concatenate([U[ok], b * LADDER])
            with np.errstate(all="ignore"):
                seen = np.asarray(dist.df(ages, *p_i)) > 1e-300
                for d, p in zip(data.dists, params):
                    seen &= np.isfinite(np.asarray(d.df(ages, *p)))
            smallest = ages[seen].min() if seen.any() else b
            if Wp[U < smallest].sum() > LEFT_OUT * Pb:
                age = float(first_age(smallest, b))
                Pu = float(np.ravel(dist.ff(np.array([age]), *p_i))[0])
                U, Wp, f, ok = nodes(Pu, age)
        W = np.where(ok, Wp / np.where(ok, f, 1.0), 0.0)
        U = np.where(ok, U, b)
        return U, W, age
    # A window that the cause's probability scale cannot resolve (F, or S,
    # is the same at both ends in double precision): in time.
    lo = a if np.isfinite(a) else b - 1.0
    U, W = _gl(np.array([lo]), np.array([b]))
    return U.ravel(), W.ravel(), 0.0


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
        table=Rows(n, c, ci.astype(int), np.where(c == -1, tl, xl), xr, tl),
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
    far = far_rows(
        data.lives([[plain(v) for v in p] for p in params]), data.table
    )
    if far.any():
        ll = ll_of(data.lives(params), data.table, far)
        data = without(data, far)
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


def without(data: JointData, far: npt.NDArray) -> JointData:
    """``data`` with the rows that are not ``far``, with their nodes."""

    def some(views: list, kept: npt.NDArray) -> list:
        return [_Above(at.mask[kept], at.safe[kept]) for at in views]

    cens, entry = ~far[data.index_censored], ~far[data.index_entry]
    unknown = ~far[data.index_unknown]
    causes = []
    for rows in data.rows:
        ex, win = ~far[rows.index_exact], ~far[rows.index_window]
        # (none that starts at a small age is far)
        causes.append(
            replace(
                rows,
                n_exact=rows.n_exact[ex],
                exact_at=some(rows.exact_at, ex),
                n_window=rows.n_window[win],
                U_at=some(rows.U_at, win),
                W=rows.W[win],
                log_W=rows.log_W[win] if rows.by_log else rows.log_W,
                place=rows.place[win],
            )
        )
    return replace(
        data,
        rows=causes,
        censored_at=some(data.censored_at, cens),
        n_censored=data.n_censored[cens],
        entry_at=some(data.entry_at, entry),
        n_entry=data.n_entry[entry],
        n_unknown=data.n_unknown[unknown],
        unknown_a=some(data.unknown_a, unknown),
        unknown_b=some(data.unknown_b, unknown),
    )


def window_probability(
    i: int, rows: _CauseRows, data: JointData, params: list
) -> Any:
    """Each window's probability of a failure from cause ``i`` in it,
    :math:`\\int_a^b f_i(u) \\prod_{j \\neq i} S_j(u)\\,du`."""
    dists = data.dists
    U_i = rows.U_at[i]
    if rows.by_log:
        log_f = dists[i].log_df(U_i.safe, *params[i])
        share = anp.where(U_i.mask, anp.exp(rows.log_W + log_f), 0.0)
    else:
        f = anp.where(U_i.mask, dists[i].df(U_i.safe, *params[i]), 0.0)
        share = rows.W * f
    H_o = 0.0
    for j in range(len(dists)):
        if j != i:
            H_o = H_o + _H(dists[j], rows.U_at[j], params[j])
    chance = anp.sum(share * anp.exp(-H_o), axis=1)
    if not rows.early.size:
        return chance
    H, log_h = [], []
    for j, dist in enumerate(dists):
        H.append(_H(dist, rows.early_at[j], params[j]))
        log_h.append(dist.log_df(rows.early_at[j].safe, *params[j]) + H[j])
    others = [(H[j], log_h[j]) for j in range(len(dists)) if j != i]
    before = chance_before(H[i], log_h[i], others)
    return chance + at_every_window(before, rows.place)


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


def fit(
    data: JointData,
    init: npt.NDArray,
    milder: Callable[[], npt.NDArray | None] | None = None,
    refused: Callable[[npt.NDArray], bool] | None = None,
) -> JointFit:
    """Maximise the joint likelihood from ``init`` (the causes' own
    approximate fits), and where that search does not end at a peak that
    passes the checks, from what ``milder`` gives (:func:`milder_start`)
    too: the higher of the two. Each is left where ``refused`` says of where
    it comes to that a fit there is refused whatever it ends at; the first is
    taken to its end after all where the second ends at a peak."""
    found, left = _first_search(data, init, refused)
    passed = found.maximum in PASSED_CHECKS
    again = None if passed or milder is None else milder()
    if again is not None:
        other = _search(data, again, found.neg_ll, refused)
        if left and other is not None and other.maximum in PASSED_CHECKS:
            # (a peak has to be higher than where the first would have ended)
            polished = _search(data, init)
            assert polished is not None
            found = polished
            data.adapt(other.theta)
        if other is not None and not other.neg_ll >= found.neg_ll:
            found = other
        else:
            data.adapt(found.theta)
    if found.maximum not in PASSED_CHECKS:
        _warn_not_a_peak()
    return found


def _first_search(
    data: JointData,
    init: npt.NDArray,
    refused: Callable[[npt.NDArray], bool] | None,
) -> tuple[JointFit, bool]:
    """The search from ``init``, and whether it was left. It is where its
    first steps come to where ``refused`` says that a fit is refused: then
    the point they came to, as not verified, for the second to beat."""
    at: list[npt.NDArray] = []

    def leave(theta: npt.NDArray) -> bool:
        if refused is not None and refused(theta):
            at.append(theta)
            return True
        # (it goes on with the nodes that it had)
        data.adapt(np.asarray(init, dtype=float))
        return False

    found = None
    if refused is not None:
        found = _search(data, init, np.inf, leave)
    if at:
        theta = at[-1]
        fit = JointFit(
            theta=theta,
            params=[
                np.asarray(p, dtype=float) for p in split(theta, data.sizes)
            ],
            covariance=None,
            neg_ll=float(neg_ll(theta, data)),
            maximum=reached(False),
            k=int(theta.size),
            n_ic=data.n_ic,
        )
        return fit, True
    if found is None:
        found = _search(data, init)
    assert found is not None
    return found, False


def _warn_not_a_peak() -> None:
    warn_unverified(
        UNVERIFIED,
        advice="check that the data hold enough failures of each cause to "
        "estimate its parameters",
    )


def _search(
    data: JointData,
    init: npt.NDArray,
    below: float = np.nan,
    refused: Callable[[npt.NDArray], bool] | None = None,
) -> JointFit | None:
    """The maximum of the joint likelihood from ``init``: BFGS in the
    unbounded space, then Newton steps, with the quadrature refined at each
    answer until the answer no longer moves; checked to be a verified
    maximum (zero gradient, positive-definite Hessian), as every SurPyval
    maximum-likelihood fit is. ``None`` where the first of these steps does
    not come to a negative log-likelihood less than ``below``, or comes to
    where ``refused`` says that a fit is refused: a law of a shape of 1e11
    would be polished there for minutes."""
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

    unsettled: list[float] = []

    def newton(u: npt.NDArray) -> tuple[npt.NDArray, bool]:
        # Newton steps, halved until the objective falls; and whether they
        # go along a ridge (RIDGE_GAIN): two in turn that are no shorter
        # than half of the one before and gain next to nothing.
        # Only for a law that is flat next to 0 (by_log): one that closes in
        # on an age has less far to go, and is let go on, unless it has rows
        # far out (far_rows).
        flat = any(rows.by_log for rows in data.rows)
        at = split(np.asarray(natural(u), dtype=float), data.sizes)
        flat = flat or bool(far_rows(data.lives(at), data.table).any())
        last, idle = np.inf, 0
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
            size = float(np.max(np.abs(step)))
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
                # (a long step and no way along it, as at the largest number)
                return u, flat and size > RIDGE_STEP
            u = u - t * step
            if t * size < 1e-12:
                break
            long = size > max(0.5 * last, RIDGE_STEP)
            idle = idle + 1 if long and (f0 - f1) * scale < RIDGE_GAIN else 0
            if flat and idle == 2:
                return u, True
            last = size
        else:
            # (20 steps are far more than the way to a peak needs. At one,
            # with thousands of units, rounding keeps them short but not 0)
            if last > RIDGE_STEP:
                unsettled.append(last)
        return u, flat and len(unsettled) > 1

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
                if not np.isnan(below):
                    theta = np.asarray(natural(u), dtype=float)
                    data.adapt(theta)
                    less = float(neg_ll(theta, data)) < below
                    if not less or (refused is not None and refused(theta)):
                        return None
            u_new, ridge = newton(u)
            moved = np.max(np.abs(u_new - u))
            u = u_new
            theta = np.asarray(natural(u), dtype=float)
            if ridge:
                data.adapt(theta)
            if ridge or (round_ > 0 and moved < 1e-9):
                break
    theta = np.asarray(natural(u), dtype=float)

    def nll_natural(v: Any) -> Any:
        return neg_ll(v, data)

    jac_nat = jacobian(nll_natural)
    hess_nat = hessian(nll_natural)
    with np.errstate(all="ignore"):
        value = float(nll_natural(theta))
        verified = (
            np.isfinite(value)
            and not ridge
            and is_local_minimum(
                nll_natural,
                jac_nat,
                hess_nat,
                theta,
                obj_scale=data.n_obs,
            )
        )
        try:
            H = np.asarray(hess_nat(theta), dtype=float)
            np.linalg.cholesky(H)
            cov: npt.NDArray | None = np.linalg.inv(H)
        except (np.linalg.LinAlgError, ValueError):
            cov = None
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


def _held_by_nothing(
    causes: list, dists: list, found: JointFit, rows: tuple
) -> list:
    """The laws of a fit, by position, that lie inside a window with all the
    failures of their cause (:func:`.._alone.gathered`)."""
    laws = [d.from_params(p) for d, p in zip(dists, found.params)]
    return gathered(dict(zip(causes, laws)), causes, *rows)


def ran_off(
    causes: list,
    dists: list,
    data: JointData,
    found: JointFit,
    rows: tuple,
    doubted: Collection[int] = (),
) -> "RanOff | None":
    """Where one cause's law has run off to a failure at the start or never
    (:func:`.._alone.at_once_or_never`) or to a single age
    (:func:`.._alone.runs_off_to`), or the laws have together
    (:func:`.._alone.at_a_limit`). It can be as flat there as a peak, and
    pass its checks or not by the last digits of the processor. So where some
    causes are ``doubted`` (by position: alone they have no best law), for
    which a search that comes to nothing is refused, a fit that did not pass
    has run off too if the law of every one of them has, to an age."""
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
    passed = found.maximum in PASSED_CHECKS
    if not passed and not doubted:
        return None
    ages = np.unique(np.asarray(rows[0], dtype=float))
    ages = ages[np.isfinite(ages)]

    def value(theta: npt.NDArray) -> float:
        with np.errstate(all="ignore"), ignoring_warnings():
            data.adapt(theta)
            return float(neg_ll(theta, data))

    begins = min(float(dist.support[0]) for dist in dists)
    x, c, n, e, entry = rows
    limit = at_a_limit(x, c, n, e, entry, begins, found.neg_ll, near=1e-6)
    try:
        gone = runs_off_to(dists, found.params, ages, value, limit)
    finally:
        data.adapt(found.theta)
    if not passed and not set(doubted) <= {k for k, _ in gone}:
        return None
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
    if limit:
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
    doubted: Collection[int] = (),
) -> JointFit:
    """The joint fit that ``search`` finds. Where that has run off
    (:func:`ran_off`), the search is made again with the laws that did at
    ordinary slopes, their chance to fail by the middle age kept, and the
    highest end is taken, one that has run off by its limit. If that is such
    a one, ``maximum`` is ``"no finite maximum"``, with a warning that says
    what ran off, and the fit is the highest of those that ran off.

    Where some causes are ``doubted`` (by position: alone they have no best
    law), for which a search that comes to nothing is refused, so too where it
    came to no peak and a law lies inside a window (:func:`.._alone.gathered`):
    one so steep can hold a search up far below the top, or not, by the last
    digits of the processor. Those of the searches made again then count that
    pass their checks or have run off, no lower than the first."""
    with collecting_warnings() as said:
        found = search()
    gone = ran_off(causes, dists, data, found, rows, doubted)
    again_from = [] if gone is None else gone.which
    held_up = (
        gone is None and bool(doubted) and found.maximum not in PASSED_CHECKS
    )
    if held_up:
        again_from = [
            k
            for k in _held_by_nothing(causes, dists, found, rows)
            if own_name(dists[k]) in SCALES
        ]
    ends: list[tuple[JointFit, RanOff | None, list]] = []
    if gone is not None:
        ends.append((found, gone, said))
    if not maximum_warnings_quiet():
        for init in _ordinary(dists, found.params, again_from, rows):
            # (left as soon as it is seen not to come below what is found; one
            # that has to pass its checks is polished first, if it is near)
            level = min([found.neg_ll] + [end[0].neg_ll for end in ends])
            other = _search(data, init, level + (1e-3 if held_up else 0.0))
            if other is None or not np.isfinite(other.neg_ll):
                continue
            peak = other.maximum in PASSED_CHECKS
            off = ran_off(causes, dists, data, other, rows, doubted)
            known = peak or off is not None
            if held_up and not (known and other.neg_ll <= level + 1e-6):
                continue
            with collecting_warnings() as again:
                if not peak:
                    _warn_not_a_peak()
            ends.append((other, off, again))
    if ends:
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
        with ignoring_warnings(), quiet_maximum_warnings(), by_a_search():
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


def milder_start(
    causes: list,
    dists: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    t: npt.NDArray,
) -> npt.NDArray | None:
    """Other starting values than :func:`start`'s: those of the data with
    half a failure more of every cause, found after the last age. A cause
    whose failures were all found in one window has by itself no best law
    but "at once or never", and from a law next to that the search finds no
    way: every slope is next to 0. ``None`` where there are none."""
    seen = np.asarray(x, dtype=float)
    X = np.column_stack([seen, seen]) if seen.ndim == 1 else seen
    ages = X[np.isfinite(X)]
    last = float(ages.max())
    width = (last - min(float(ages.min()), 0.0)) or 1.0
    k = len(causes)
    try:
        init, _ = start(
            causes,
            dists,
            np.concatenate([X, np.tile([last, last + width], (k, 1))]),
            np.concatenate([np.asarray(c), np.full(k, 2)]),
            np.concatenate([2 * np.asarray(n), np.ones(k)]),
            np.concatenate([np.asarray(e, dtype=object), [*causes]]),
            np.concatenate([t, np.tile([-np.inf, np.inf], (k, 1))]),
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    return init if np.all(np.isfinite(init)) else None
