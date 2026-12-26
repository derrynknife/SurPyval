r"""Proof that a panel-count fit is the maximum: a ceiling on the working
likelihood of every mean function, and of every coefficient.

1. The mean function
--------------------
Write :math:`\delta_k \ge 0` for the steps of the mean function
:math:`\Lambda` over the cells of its grid. Both likelihoods of
``panel_count`` are, with a count :math:`n_r` for each run of cells
:math:`C_r` that it is over, and :math:`R_k > 0` the (weighted) units still
inspected in cell :math:`k` or later,

.. math::
    \ell(\delta) = \sum_r n_r \log \sum_{k \in C_r} \delta_k
    - \sum_k R_k \delta_k.

For ``how="MLE"`` a run is the cells between two inspections; for
``"pseudo"`` every run starts at the first cell, as each cumulative count is a
Poisson count of its own.

*There is a maximum*, for any counts: every :math:`R_k` is above 0, so
:math:`\ell` falls to minus infinity as any step grows, and it is concave and
upper semicontinuous on the closed set of the :math:`\delta \ge 0`. With no
events it is at :math:`\delta = 0`.

*The ceiling.* With :math:`D_r` the fit's sum over :math:`C_r`, :math:`G_k =
\sum_{r : k \in C_r} n_r / D_r` and any :math:`a \ge \max_k G_k / R_k`,
:math:`\log x \le x / a - 1 + \log a` gives for every :math:`\delta'`

.. math::
    \ell(\delta') - \ell(\delta) \le \sum_k \delta'_k (G_k / a - R_k)
    + \sum_r n_r (\log a - 1) + \sum_k R_k \delta_k
    \le \sum_r n_r (\log a - 1) + \sum_k R_k \delta_k,

which is 0 at the maximum, where :math:`\max_k G_k / R_k = 1` and
:math:`\sum_k R_k \delta_k = \sum_r n_r`.

*There is only one*, at the times that the likelihood reads (the ends of the
runs with events, the inspections before them and each unit's last). Let two
mean functions have the highest value. Halfway between them :math:`\ell` is as
high, and moving either way along the line that joins them changes nothing. As
the logarithm is strictly concave, the two ends of each run with events then
move by the same amount, and so do two times at which :math:`\Lambda` is equal.
Take a set of times that move together by an amount that is not 0, and all
that is joined to it so. (Time 0 does not move, nor does a time at which both
are 0.) There is room above and below it, so it can move alone, a little up or
down, and its shift must be free: no unit's last inspection is in it, as that
would cost. So one of its times is an end of a run with events, which is then
inside it. Stretching the set away from its lowest time is possible too, costs
nothing and makes that run's mean greater: a contradiction. At any *other*
inspection time ``how="MLE"`` fixes only that the mean is between its
neighbours' (the estimate is a step function there), and between inspections
neither fixes anything.

2. The coefficients
-------------------
With covariates a unit's mean is :math:`e^{\beta' z} \Lambda`. In
:math:`\alpha_j = \log \Lambda(t_j)` and :math:`\beta` the likelihood is
concave: the log of a mean between two inspections,
:math:`\alpha_j + \log(1 - e^{\alpha_{j - 1} - \alpha_j})`, is, and so is
:math:`-e^{\beta' z + \alpha_j}`; and :math:`\alpha_{j-1} \le \alpha_j` is
linear. (In the steps and :math:`\beta` it is not: so the alternation, and
Newton's method in the two together, climb to the one height there is.) So
:math:`P(\beta)`, the highest value over all mean functions, is concave too,
and has at each :math:`\beta` the slope :math:`g = \sum_i (N_i - m_i) z_i`,
with :math:`N_i` the unit's count and :math:`m_i` its mean at the best mean
function (for ``"pseudo"`` a sum over the inspections).

*The slopes, with their error.* The best mean function at a :math:`\beta` is
known only to within :math:`\epsilon` in the likelihood (section 1). As the
rest of the likelihood is concave in :math:`\alpha`, its shortfall is at least
that of the exponentials alone,

.. math::
    \sum_i \left[m^*_i \log(m^*_i / m_i) - m^*_i + m_i\right] \le \epsilon,

with :math:`m^*` the means at the best. The term is at least :math:`3 (m^*_i -
m_i)^2 / (2 m^*_i + 4 m_i)`, so along any direction, with :math:`v_i` the
covariates along it, :math:`Q = \sum_i m_i v_i^2` and :math:`V = \max_i |v_i|`,
the slope is wrong by at most :math:`\eta = \sqrt{2 \epsilon Q} + \frac{2}{3}
\epsilon V`.

*The ceiling.* Take the slopes :math:`g_j` at one point more than there are
coefficients, :math:`\rho` standard errors from the fit in the directions
:math:`c_j` (of length 1, evenly spread). If the simplex with corners
:math:`g_j` holds a ball about 0 with a radius above :math:`\eta`, then
whichever way :math:`\beta` goes from the fit one of the *exact* planes at the
points falls, so no plane need be looked at beyond the fit, and

.. math::
    \max_\beta P \le P(\hat\beta) + \rho \max_j (g_0 - g_j)' c_j
    + 2 \rho \eta,

with :math:`g_0` the slope at the fit: about :math:`\rho^2`. As :math:`P`
falls in every direction there is a maximum. Every best :math:`\beta` is within
that rise over the ball's radius less :math:`\eta` of the fit's: about :math:`d
\rho` standard errors with :math:`d` covariates. (The theorems and their proofs
are in ``docs/proofs/nonparametric.rst``.)

*Whether there is one* is then known in three ways (:func:`has_maximum`). There
is where the planes above bound :math:`P`. There is none where the coefficients
can run off with the mean function at no cost (``_baseline_runoff`` of
``univariate.regression``, from the data alone, before the search) and a unit
without events is left behind (:func:`no_best_answer`); in the other cases of
such a run-off there is no single best answer, and there may be ones without
end. The fit refuses both. Else it is not known. (Without a run-off there is
always one, by Theorem 22: it is only not known that rounding hides none.)

What stays open: the allowance for the rounding of the sums grows with the
number of events, though they are taken to their last digits, and hides the
slopes from about :math:`10^6` events on (of 40 simulated fits all were proven
at :math:`10^4`, 39 at :math:`10^5`, 7 at :math:`10^6` and none at
:math:`10^7`). Nothing is proven then, and the fit is ``"not proven"``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import isotonic_regression

from surpyval.univariate.nonparametric._npmle_proof import Runs, network_step
from surpyval.utils.linalg import finite_svd
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    inverse_root,
    not_below_rounding,
)

if TYPE_CHECKING:
    from surpyval.recurrent.panel_count import Panel

_EPS = float(np.finfo(float).eps)

#: How far from the fit the points are, in standard errors: the ceiling is
#: about the square of it above the fit.
_RADIUS = 5e-4


def _running(v: npt.NDArray) -> "tuple[npt.NDArray, npt.NDArray]":
    """The sums ``v_1 + ... + v_k`` as two numbers each, from a 0: the rounded
    one, and the sum of what each of its additions lost (which is exact, by
    Knuth's two-sum). Together they are wrong by some ``(eps k)^2`` of the sum
    of the sizes of ``v``."""
    s = np.concatenate([[0.0], np.cumsum(v)])
    was, now = s[:-1], s[1:]
    added = now - was
    lost = (was - (now - added)) + (v - added)
    return s, np.concatenate([[0.0], np.cumsum(lost)])


class SharpRuns:
    """The sums of ``Runs``, over runs ``[lo, hi]`` of ``L`` cells, to
    the last digits of the result: each with a bound on its error."""

    def __init__(self, lo: npt.NDArray, hi: npt.NDArray, L: int) -> None:
        self.lo, self.end = lo, hi + 1
        at = np.concatenate([lo, hi + 1])
        self.order = np.argsort(at, kind="stable")
        self.upto = np.searchsorted(at[self.order], np.arange(L), "right")

    def sums(self, v: npt.NDArray) -> "tuple[npt.NDArray, npt.NDArray]":
        """The sum of ``v``, all 0 or more, over each run."""
        s, c = _running(v)
        out = (s[self.end] - s[self.lo]) + (c[self.end] - c[self.lo])
        rest = 8.0 * (len(v) * _EPS) ** 2 * s[-1]
        return out, 4.0 * _EPS * np.abs(out) + rest

    def cover(self, w: npt.NDArray) -> "tuple[npt.NDArray, npt.NDArray]":
        """At each cell, the sum of ``w``, all 0 or more, over the runs that
        hold it."""
        s, c = _running(np.concatenate([w, -w])[self.order])
        out = s[self.upto] + c[self.upto]
        rest = 8.0 * (2 * len(w) * _EPS) ** 2 * 2.0 * float(np.sum(w))
        return out, 4.0 * _EPS * np.abs(out) + rest


class Counts:
    """The likelihood of section 1: the counts ``n`` over the runs ``[lo,
    hi]`` of ``L`` cells, and for each unit (inspection, for the
    pseudo-likelihood) the last cell ``last`` that its mean is read at."""

    def __init__(
        self,
        n: npt.NDArray,
        lo: npt.NDArray,
        hi: npt.NDArray,
        last: npt.NDArray,
        L: int,
    ) -> None:
        self.n, self.lo, self.hi, self.last, self.L = n, lo, hi, last, L
        self.events = math.fsum(n)
        #: Sums over the runs, and over the cells each unit is seen in
        self.runs = Runs(lo, hi, L, 128)
        self.seen = Runs(np.zeros_like(last), last, L, 128)
        #: The same for the ceiling
        self.sharp_runs = SharpRuns(lo, hi, L)
        self.sharp_seen = SharpRuns(np.zeros_like(last), last, L)

    def watched(self, w: npt.NDArray) -> npt.NDArray:
        """``R``: the weight ``w`` of the units seen in each cell or
        later."""
        return self.seen.cover(w)


def counts_of(panel: Panel, how: str) -> Counts:
    """The ``panel``'s likelihood ``how``."""
    if how == "MLE":
        n, lo, hi = panel.r_parts
        return Counts(n, lo, hi, panel.r_last, panel.r_L)
    L = panel.grid.size
    n = np.bincount(panel.hi, panel.N, L)
    at = np.flatnonzero(n)
    return Counts(n[at], np.zeros_like(at), at, panel.hi, L)


def mean_shortfall(
    counts: Counts, w: npt.NDArray, delta: npt.NDArray, doubt: float = 0.0
) -> float:
    """The most that the log-likelihood of any mean function can be above that
    with the steps ``delta``, the units' means multiplied by ``w``: the
    ceiling of section 1, with the rounding of its calculation in it.
    ``doubt`` is the share by which each ``w`` can be wrong."""
    R, wrong = counts.sharp_seen.cover(w)
    if not np.all(R > 0):
        return np.inf
    slack = float(np.max(wrong / R)) + doubt + 2.0 * _EPS
    # (the sum exactly, of products each right to a unit of rounding)
    left = math.fsum(R * delta)
    if not len(counts.n):
        return left * (1.0 + slack)
    D, wrong = counts.sharp_runs.sums(delta)
    if not np.all(D > wrong):
        return np.inf
    # (a chance taken as low as it can be makes a larger)
    G, wrong = counts.sharp_runs.cover(counts.n / (D - wrong))
    a = float(np.max((G + wrong) / R))
    if not 0 < a < np.inf:
        return np.inf
    a *= 1.0 + slack + 4.0 * _EPS
    # (near 1 the rounding of log a is of its own size, and not of 1)
    events = counts.events
    log_a = math.log1p(a - 1.0) if a > 0.5 else math.log(a)
    gap = events * log_a + (left - events)
    return max(gap, 0.0) + left * slack + abs(left - events) * 4.0 * _EPS


def settled_steps(
    counts: Counts, w: npt.NDArray, delta: npt.NDArray
) -> npt.NDArray:
    """The steps after Newton's method among those above 0, from ``delta``
    near the maximum: a few steps to the last digits, which a search that
    compares likelihoods cannot see. Where they are the best of their kind
    and a cell without a step has a slope above 0, it is let in."""
    if not len(counts.n):
        return np.zeros(counts.L)
    runs = counts.runs
    R = counts.watched(w)
    some = delta > 1e-10 * float(delta.max())
    delta = np.where(some, delta, 0.0)
    # The worst share by which a slope is off: among the steps above 0, and
    # of all cells for the one that is kept
    best, least, kept = np.inf, np.inf, delta
    for _ in range(24):
        D = runs.sums(delta)
        if not np.all(D > 0):
            break
        slope = runs.cover(counts.n / D) - R
        share = slope / R
        off = float(np.max(np.abs(share[some])))
        out = float(np.max(share, where=~some, initial=0.0))
        if max(off, out) < least:
            least, kept = max(off, out), delta
        if not off < 0.5 * best:
            if not out > max(1e-11, 2.0 * off):
                break
            some = some | (share >= 0.5 * out)
            best = np.inf
        else:
            best = off
        bend = counts.n / D**2
        ridge = 1e-13 * runs.cover(bend) + 1e-300
        step = network_step(counts.lo, counts.hi, bend, some, ridge, slope)
        if step is None:
            break
        delta = delta + step
        if np.any(delta[some] <= 0):
            some = delta > 0
            delta = np.where(some, delta, 0.0)
            best = np.inf
    return kept


@np.errstate(all="ignore")
def mean_proof(
    panel: Panel, how: str, lam: npt.NDArray
) -> "tuple[npt.NDArray, float | None]":
    """The mean function at the ``panel``'s times, ``lam`` or the maximum
    where that stops short of it, and the most by which its log-likelihood
    ``how`` can be below the maximum; ``None`` where that is not shown to be
    within ``PROVEN_WITHIN``."""
    counts = counts_of(panel, how)
    w = np.ones(len(counts.last))
    at = panel.rel if how == "MLE" else np.arange(counts.L)
    delta = np.diff(np.r_[0.0, lam[at]])
    gap = mean_shortfall(counts, w, delta)
    if gap > PROVEN_WITHIN and how == "MLE":
        new = settled_steps(counts, w, delta)
        less = mean_shortfall(counts, w, new)
        if less <= PROVEN_WITHIN:
            lam, gap = panel.expand(np.cumsum(new)), less
    if not gap <= PROVEN_WITHIN:
        return lam, None
    if not counts.events:
        return lam, gap
    return lam, not_below_rounding(gap, counts.events)


def no_best_answer(panel: Panel) -> bool:
    """Whether the ``panel`` with covariates is proven to have no best answer
    at all, for either likelihood: along some direction ``d`` of the
    coefficients neither likelihood ever falls, and a unit that never counted
    an event has ``d'z`` below every unit that had counted one by its last
    inspection. Without the second part there may be best answers, though
    never a single one."""
    from surpyval.recurrent import panel_count

    if panel.Z is None or not panel.total.sum():
        return False
    d = panel_count._runoff_direction(panel)
    if d is None:
        return False
    v = panel.Z @ d
    units = len(v)
    last, first = np.full(units, -1), np.full(units, panel.grid.size)
    np.maximum.at(last, panel.unit, panel.hi)
    counted = panel.N > 0
    np.minimum.at(first, panel.unit[counted], panel.hi[counted])
    never = panel.total == 0
    # (of the units in the order of their first event, the least so far)
    order = np.argsort(first[~never], kind="stable")
    times = first[~never][order]
    least = np.minimum.accumulate(v[~never][order])
    by = np.searchsorted(times, last[never], side="right") - 1
    below = v[never] < least[by] - 1e-9 * np.max(np.abs(v))
    return bool(np.any(below & (by >= 0)))


def has_maximum(panel: Panel, how: str) -> "tuple[bool | None, str]":
    """Whether the working likelihood ``how`` of the ``panel`` has a maximum
    in the coefficients of its covariates (if it has any) and the mean
    function: ``True``, ``False`` or ``None`` (not known), and why."""
    if panel.Z is None:
        return True, "the likelihood falls as any step of the mean grows"
    from surpyval.recurrent import panel_count

    if not panel.total.sum():
        return True, "a mean of 0 is the best, whatever the coefficients"
    if no_best_answer(panel):
        return False, "the coefficients run off with the mean function"
    if panel_count._runoff_direction(panel) is not None:
        return None, (
            "the coefficients can run off with the mean function at no cost: "
            "there is no single best answer, and there may be none"
        )
    beta, lam0, _ = panel_count._regression_fit(panel, how)
    if regression_proof(panel, how, beta, lam0)[2] is not None:
        return True, "the likelihood falls in every direction from the fit"
    return None, "neither is proven"


def _doubt(Z: npt.NDArray, b: npt.NDArray) -> float:
    """The share by which ``exp(Z b)`` can be wrong: of the exponent, a sum of
    products, and of the exponential."""
    size = float(np.max(np.abs(Z) @ np.abs(b), initial=0.0))
    return _EPS * (2.0 + (len(b) + 1.0) * size)


class _Profile(NamedTuple):
    """The likelihood at the best mean function of a coefficient."""

    delta: npt.NDArray
    #: The most that the mean function can be short of the best
    short: float
    #: The slope, and minus the second derivative
    slope: npt.NDArray
    bend: npt.NDArray
    #: Each unit's mean, and the share that its weight can be wrong by
    mean: npt.NDArray
    doubt: float


def _profile(
    counts: Counts,
    Z: npt.NDArray,
    total: npt.NDArray,
    b: npt.NDArray,
    how: str,
    near: npt.NDArray,
    curved: bool,
) -> _Profile:
    """The profile at ``b``: ``Z`` a row for each entry of ``counts.last``,
    ``total`` its count and ``near`` the steps to start from. ``bend`` is of
    the exponentials alone if not ``curved``."""
    w = np.exp(Z @ b)
    L = counts.L
    if how == "MLE":
        delta = settled_steps(counts, w, near)
    else:
        W = np.bincount(counts.last, w, L)
        S = np.bincount(counts.hi, counts.n, L)
        lam = isotonic_regression(S / W, weights=W, increasing=True).x
        delta = np.diff(np.r_[0.0, lam])
    mean = w * np.cumsum(delta)[counts.last]
    bend = (Z * mean[:, None]).T @ Z
    some = delta > 0
    # The mean function moves with b, which takes some of the curvature
    if curved and len(counts.n) and some.any():
        runs = counts.runs
        with np.errstate(divide="ignore", invalid="ignore"):
            row = counts.n / runs.sums(delta) ** 2
        cross = np.stack([counts.watched(w * z) for z in Z.T], axis=1)
        if np.all(np.isfinite(row)):
            ridge = 1e-13 * runs.cover(row) + 1e-300
            moved = [
                network_step(counts.lo, counts.hi, row, some, ridge, c)
                for c in cross.T
            ]
            if all(m is not None for m in moved):
                bend = bend - cross.T @ np.stack(
                    [m for m in moved if m is not None], axis=1
                )
    doubt = _doubt(Z, b)
    return _Profile(
        delta,
        mean_shortfall(counts, w, delta, doubt),
        Z.T @ (total - mean),
        0.5 * (bend + bend.T),
        mean,
        doubt,
    )


def _spread(d: int) -> npt.NDArray:
    """``d + 1`` directions in ``d`` dimensions, evenly spread, each of
    length 1: the corners of a regular simplex."""
    across = finite_svd(np.ones((1, d + 1)))[2][1:].T
    return across / np.linalg.norm(across[0])


def _slope_error(p: _Profile, X: npt.NDArray, total: npt.NDArray) -> float:
    """``eta`` of section 2 at a point, ``X`` the covariates in standard
    errors, with the rounding of the slope."""
    size = np.sqrt(np.sum(X**2, axis=1))
    Q = float(np.linalg.eigvalsh((X * p.mean[:, None]).T @ X)[-1])
    V = float(np.max(size))
    e = p.short
    # (the means are sums over the cells, and the slope one over the units)
    many = 4.0 * (len(size) + len(p.delta) + 8.0) * _EPS
    rounding = many * float((total + p.mean) @ size)
    rounding += p.doubt * float(p.mean @ size)
    return float(np.sqrt(2.0 * e * Q)) + 2.0 / 3.0 * e * V + rounding


def _ceiling(
    at: Callable[[npt.NDArray, npt.NDArray, bool], _Profile],
    b: npt.NDArray,
    here: _Profile,
    Z: npt.NDArray,
    total: npt.NDArray,
) -> "float | None":
    """The most that the profile can be above the fit's log-likelihood
    anywhere; ``None`` where the planes do not bound it."""
    S = inverse_root(here.bend)
    if S is None or not np.isfinite(here.short):
        return None
    X = Z @ S
    eta = _slope_error(here, X, total)
    points = _spread(len(b))
    slopes = []
    for c in points:
        there = at(b + _RADIUS * (S @ c), here.delta, False)
        if not np.isfinite(there.short):
            return None
        eta = max(eta, _slope_error(there, X, total))
        slopes.append(S.T @ there.slope)
    G = np.array(slopes)
    # Each point's share in the simplex of the slopes, as a function of where
    # one is in it: the share of 0 over its gradient is how far 0 is from the
    # opposite face
    try:
        share = np.linalg.inv(np.vstack([G.T, np.ones(len(G))]))
    except np.linalg.LinAlgError:
        return None
    radius = share[:, -1] / np.linalg.norm(share[:, :-1], axis=1)
    if not 0.99 * float(np.min(radius)) > eta:
        return None
    rise = np.sum((S.T @ here.slope - G) * points, axis=1)
    most = _RADIUS * (max(float(np.max(rise)), 0.0) + 2.0 * eta)
    return here.short + most


@np.errstate(all="ignore")
def regression_proof(
    panel: Panel, how: str, beta: npt.NDArray, lam0: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray, float | None]":
    """The coefficients and the baseline at the ``panel``'s times, ``beta``
    and ``lam0`` or the maximum where they stop short of it, and the most by
    which their log-likelihood ``how`` can be below the maximum; ``None``
    where that is not shown to be within ``PROVEN_WITHIN``."""
    assert panel.Z is not None
    counts = counts_of(panel, how)
    middle = panel.Z.mean(axis=0)
    scale = (panel.Z - middle).std(axis=0)
    units = (panel.Z - middle) / scale
    if how == "MLE":
        Z, total, cells = units, panel.total, panel.rel
    else:
        Z, total = units[panel.unit], panel.N
        cells = np.arange(counts.L)

    def at(b: npt.NDArray, near: npt.NDArray, curved: bool) -> _Profile:
        return _profile(counts, Z, total, b, how, near, curved)

    b = beta * scale
    if not np.all(np.isfinite(b)) or not np.all(np.isfinite(lam0)):
        return beta, lam0, None
    near = np.diff(np.r_[0.0, lam0[cells] * np.exp(float(middle @ beta))])
    # What is reported, and the same with the best mean function
    own = mean_shortfall(counts, np.exp(Z @ b), near, _doubt(Z, b))
    here = at(b, near, True)
    moved = not own <= 0.1 * PROVEN_WITHIN
    last = np.inf
    for _ in range(20):
        S = inverse_root(here.bend)
        if S is None:
            return beta, lam0, None
        step = S.T @ here.slope
        size = float(np.linalg.norm(step))
        # A fit that is near is left; one that moves goes to the last digits
        if size < (1e-4 if moved else 0.1) * _RADIUS or (
            size < 0.1 * _RADIUS and not size < 0.5 * last
        ):
            break
        last = size
        b, moved = b + S @ step, True
        here = at(b, here.delta, True)
        if not np.isfinite(here.short):
            return beta, lam0, None
    gap = _ceiling(at, b, here, Z, total)
    if gap is None:
        return beta, lam0, None
    gap = gap if moved else gap + own
    if not gap <= PROVEN_WITHIN:
        return beta, lam0, None
    if moved:
        beta = b / scale
        lam = np.cumsum(here.delta) * np.exp(-float(middle @ beta))
        lam0 = panel.expand(lam) if how == "MLE" else lam
    return beta, lam0, not_below_rounding(gap, float(np.sum(total)))
