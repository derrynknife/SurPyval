r"""The highest point of a proportional hazards likelihood with a free baseline
where it is not concave: a ceiling on every value of the coefficients, in
boxes. For one cause, without right truncation, and one covariate or two. For
use on request: no fit calls it.

An entry inside a failure's interval keeps the likelihood of
:mod:`._concave_baseline` from being concave, and it can have two peaks. But
with the coefficients held it is concave in the increments ``d_j`` of the
baseline, and that is enough: its dual bounds it.

**The dual.** A failure ``i`` adds ``n_i log(1 - e^{-y_i})``, ``y_i`` being its
hazard ``r_i sum d_j`` over its interval, ``r_i = exp(beta'z_i)``. For any ``k
> 0``

.. math::
    \log(1 - e^{-y}) \le k y + \psi(k), \qquad
    \psi(k) = k \log k - (1 + k) \log(1 + k),

the line that touches it where ``k = 1 / (e^y - 1)``. So whatever ``k_i`` are
taken, the log-likelihood is at most ``sum n_i psi(k_i) + sum_j d_j (P_j -
Q_j)``, with ``P_j`` the sum of ``n_i k_i r_i`` over the failures whose
interval holds ``j``, and ``Q_j`` that of ``n_i r_i`` over the units that ran
through it. Where ``P_j <= Q_j`` at every atom, no baseline is above ``sum n_i
psi(k_i)``. At the best baseline for a ``beta`` the two sides are equal.

**On a box.** Let ``delta`` be the way from the box's centre, and take ``k_i =
exp(l_i + a_i'delta - sigma)``: ``l_i`` from the best baseline at the centre,
``a_i`` its derivative there, and one ``sigma >= 0`` for the box.

- ``P_j`` without ``sigma`` is a sum of exponentials of ``delta``, and ``Q_j``
  another, above its tangent plane. So ``P_j - Q_j`` is below a convex
  function, whose highest value on the box is at a corner. Divided by the least
  that ``Q_j`` can be, it says how large ``sigma`` has to be for ``P_j <= Q_j``
  at every atom, all over the box. With the ``a_i`` as they are the parts of
  first order cancel, and ``sigma`` goes as the square of the box's size.
- ``psi`` is concave in ``log k``: its second derivative there is ``k (log(k /
  (1 + k)) + 1 / (1 + k)) < 0``. So the ceiling is concave in ``delta``, and
  below its tangent plane at the centre, whose highest value is at a corner.

**Far out.** Let a unit ``l`` have run through every atom that failure ``i``
may lie in, and ``g = z_l - z_i``. With ``U`` its hazard there, the failure's
is ``e^{-beta'g} U``, so that the log-likelihood is at most ``log(e^{-beta'g}
U) - U <= -beta'g - 1`` (no row's part is above 0). With one covariate the
units may differ from atom to atom: with ``g`` the least of theirs, above 0,
the failure's hazard is at most ``e^{-beta g}`` times the sum of theirs where
``beta >= 0``, and not where it is below. (So for ``-z`` and ``beta <= 0``.)
Where these bound the coefficients at the height of the best point known, one
box holds all that can be higher. It is split until each part is below that
point or by less than 1e-6 above. A part whose centre is higher than the best
point known makes that the best.
"""

from __future__ import annotations

import heapq
from dataclasses import replace
from itertools import product
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog, minimize

from surpyval.utils.linalg import finite_pinv
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .._baseline_exists import NO_DATA
from .._fit_skeleton import covariate_center
from ._concave_baseline import (
    Rows,
    _best_ends,
    _never_passed,
    places_do_not_matter,
    rows_of_atoms,
    rows_of_structure,
)
from ._cs_npmle import build
from ._interval_npmle import find_atoms

#: The most boxes looked at, for one covariate and for two.
MOST_BOXES = (2_000, 20_000)
_EPS = float(np.finfo(float).eps)
#: The rounding allowed for in a sum, in units of its terms' last place.
_PLACES = 256.0


class Cover(NamedTuple):
    """What :func:`cover` found."""

    #: The best coefficients met, and the log-likelihood there with the best
    #: baseline.
    beta: npt.NDArray
    value: float
    #: The most that the log-likelihood can be above that anywhere; ``None``
    #: where it is not proven to be at most 1e-6.
    gap: "float | None"
    #: How many boxes were looked at, and what is missing where ``gap`` is
    #: ``None``.
    boxes: int
    why: str = ""


class _Data:
    """The rows of one cause as the bounds use them."""

    def __init__(self, rows: Rows, Z: npt.NDArray) -> None:
        self.rows, self.Z, self.n = rows, Z, rows.n
        zero = np.zeros(rows.allowed.shape)
        ended = _best_ends(rows, zero)
        self.ended = None if ended is None else ended[0]
        if self.ended is None:
            return
        self.kept = np.flatnonzero(self.ended.allowed[0])
        j, e = self.kept, self.ended
        self.ran = ((e.w[:, None] <= j) & (j < e.a[:, None])).astype(float)
        self.failed = np.flatnonzero(e.cause != -1)
        f = self.failed
        self.within = ((e.a[f][:, None] <= j) & (j <= e.b[f][:, None])).astype(
            float
        )

    def at(self, beta: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray, float]:
        """The best increments on the atoms kept, which are not held at 0,
        and the log-likelihood."""
        r = np.exp(self.Z @ beta)
        f, n = self.failed, self.n[self.failed]
        # In units of one over what the units that ran through an atom add up
        # to, in which each increment costs itself
        unit = 1.0 / (self.ran.T @ (self.n * r))
        t, on = _best_steps(r[f][:, None] * self.within * unit, n)
        y = r[f] * (self.within @ (t * unit))
        return t * unit, on, float(n @ np.log(-np.expm1(-y)) - t.sum())

    def climb(self, beta: npt.NDArray) -> tuple[npt.NDArray, float]:
        """The peak of the profile that a search from ``beta`` leads to. Its
        slope is that of the likelihood with the best baseline held."""

        def loss(at: npt.NDArray) -> tuple[float, npt.NDArray]:
            d, _, value = self.at(at)
            r = np.exp(self.Z @ at)
            f = self.failed
            y = r[f] * (self.within @ d)
            slope = self.Z[f].T @ (self.n[f] * y / np.expm1(y))
            slope -= self.Z.T @ (self.n * r * (self.ran @ d))
            if not (np.isfinite(value) and np.all(np.isfinite(slope))):
                return np.inf, np.zeros(at.size)
            return -value, -slope

        found = minimize(
            loss, beta, jac=True, method="BFGS", options={"gtol": 1e-9}
        )
        return found.x, -float(found.fun)

    def everywhere(self, d: npt.NDArray, beta: npt.NDArray) -> npt.NDArray:
        """The increments ``d`` of the atoms kept, at the coefficients
        ``beta``, on every atom: 0 on one that never helps, and on one that no
        unit ran through so much that a failure there is certain."""
        out = np.zeros(self.rows.allowed.shape[1])
        out[self.kept] = d
        sure = _never_passed(self.rows)
        if sure.size:
            out[sure] = 40.0 / float(np.exp(self.Z @ beta).min())
        return out

    def far(self) -> "list[npt.NDArray]":
        """The ``g`` of the module's docstring."""
        z, f = self.Z, self.failed
        if z.shape[1] == 1:
            out = []
            for sign in (1.0, -1.0):
                most = np.where(self.ran > 0, sign * z, -np.inf).max(axis=0)
                least = np.where(self.within > 0, most, np.inf).min(axis=1)
                g = np.max(least - sign * z[f, 0], initial=-np.inf)
                if np.isfinite(g) and g > 0:
                    out.append(np.array([sign * g]))
            return out
        missed = self.within @ (1.0 - self.ran).T
        i, m = np.nonzero(missed < 0.5)
        return list(np.unique(z[m] - z[f[i]], axis=0))


def _best_steps(
    W: npt.NDArray, n: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The ``t >= 0`` with the highest ``sum n log(1 - exp(-W t)) - sum t``, a
    concave function, by a primal-dual interior point method: ``t`` and what
    each costs beyond its gain, ``z``, both above 0, with ``t z`` brought to 0;
    and which are not held at 0.
    (Where it stops short the ceiling is a little too high, no more.)"""
    m = W.shape[1]
    t, z = np.full(m, n.sum() / m), np.ones(m)
    k = 1.0 / np.expm1(W @ t)
    off = 1.0 - W.T @ (n * k) - z
    for _ in range(200):
        mean, wrong = float(t @ z) / m, float(np.max(np.abs(off)))
        if mean < 1e-19 and wrong < 1e-11:
            break
        # Towards a tenth of the products, and in the end a thousandth
        aim = max(mean * (0.1 if wrong > 1e-3 else 1e-3), 1e-24)
        H = (W * (n * k * (1.0 + k))[:, None]).T @ W
        H[np.diag_indices(m)] += z / t
        size = np.sqrt(np.diag(H))
        try:
            dt = np.linalg.solve(
                H / np.outer(size, size) + 1e-14 * np.eye(m),
                (aim / t - z - off) / size,
            )
        except np.linalg.LinAlgError:
            break
        dt = dt / size
        dz = aim / t - z - z / t * dt
        if not (np.all(np.isfinite(dt)) and np.all(np.isfinite(dz))):
            break
        # Not all the way to 0, and not so far that k, which is not
        # straight, leaves the balance worse than it was
        far_t = 0.99 / max(float(np.max(-dt / t)), 0.99)
        far_z = 0.99 / max(float(np.max(-dz / z)), 0.99)
        for _ in range(40):
            new_t, new_z = t + far_t * dt, z + far_z * dz
            k = 1.0 / np.expm1(W @ new_t)
            off = 1.0 - W.T @ (n * k) - new_z
            if np.max(np.abs(off)) <= 2.0 * (wrong + mean) + 1e-12:
                break
            far_t, far_z = 0.5 * far_t, 0.5 * far_z
        t, z = new_t, new_z
    return t, t > z


def _ceiling_far(
    far: npt.NDArray, at: npt.NDArray, half: npt.NDArray
) -> float:
    """The most that the log-likelihood can be in a box by the ``g`` in
    ``far``. With one covariate each holds on its own side of 0 alone."""
    if at.size == 1:
        far = far[np.sign(far[:, 0]) * at[0] >= half[0]]
    return float(np.min(np.abs(far) @ half - far @ at, initial=np.inf)) - 1.0


def _region(
    far: npt.NDArray, height: float
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """The box that holds every ``beta`` with ``far @ beta <= -1 - height``,
    ``(low, high)``: from weights not below 0 on those that make each
    coefficient, up and down."""
    p = far.shape[1]
    room = -1.0 - height
    ends = np.zeros((2, p))
    off = 0.0
    for i in range(p):
        for s, sign in enumerate((-1.0, 1.0)):
            target = np.zeros(p)
            target[i] = sign
            found = linprog(
                np.ones(len(far)),
                A_eq=far.T,
                b_eq=target,
                bounds=(0, None),
                method="highs",
            )
            if found.status != 0:
                return None
            mu = np.maximum(found.x, 0.0)
            miss = np.abs(far.T @ mu - target).sum()
            miss += _PLACES * _EPS * (np.abs(far).sum(axis=1) @ mu)
            off = max(off, float(miss))
            ends[s, i] = room * mu.sum()
    if not off < 0.01:
        return None
    # |beta_i| <= end + off max|beta|
    ends += 2.0 * off * np.abs(ends).max()
    if p == 1:
        # (each side's bound says nothing of the other side)
        ends = np.maximum(ends, 0.0)
    if not np.all(-ends[0] <= ends[1]):
        return None
    return -ends[0], ends[1]


def _psi(low: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """``psi`` and its derivative in ``log k``, at ``log k = low``."""
    # log(1 + k), and k log(k / (1 + k)) without losing it for a large k
    more = np.logaddexp(0.0, low)
    slope = -np.exp(low) * np.log1p(np.exp(-low))
    slope = np.where(low < -700.0, 0.0, slope)
    return slope - more, slope


def _ceiling(
    data: _Data,
    beta: npt.NDArray,
    d: npt.NDArray,
    on: npt.NDArray,
    half: npt.NDArray,
) -> float:
    """The most that the log-likelihood can be in the box of half widths
    ``half`` about ``beta``, whatever the baseline: with the best one there
    (``d``, held at 0 but ``on``) or, to a higher ceiling, any other."""
    Z, n, f = data.Z, data.n, data.failed
    r = np.exp(Z @ beta)
    y = r[f] * (data.within @ d)
    k = 1.0 / np.expm1(y)
    if not np.all(np.isfinite(k)):
        return np.inf
    # How the best baseline moves with beta
    weight = n[f] * r[f]
    bend = weight * r[f] * k * (1.0 + k)
    W = data.within[:, on]
    mixed = W.T @ (
        (weight * k * (1.0 - (1.0 + k) * y))[:, None] * Z[f]
    ) - data.ran[:, on].T @ ((n * r)[:, None] * Z)
    move = finite_pinv((W * bend[:, None]).T @ W, hermitian=True) @ mixed
    y_move = r[f][:, None] * (W @ move) + y[:, None] * Z[f]
    a = -(1.0 + k)[:, None] * y_move
    # (a failure as good as certain: any a does, and this moves nothing)
    a = np.where((y > 30.0)[:, None], -Z[f], a)
    low = -y - np.log(-np.expm1(-y))

    corners = np.array(list(product((-1.0, 1.0), repeat=beta.size))) * half
    P = data.within.T @ (
        (weight * k)[:, None] * np.exp((Z[f] + a) @ corners.T)
    )
    each = (n * r)[:, None]
    Q = data.ran.T @ each
    planes = Q + data.ran.T @ (each * (Z @ corners.T))
    over = np.max(P - planes, axis=1)
    over += _PLACES * _EPS * (np.max(P, axis=1) + 2.0 * Q[:, 0])
    least = data.ran.T @ (each[:, 0] * np.exp(-np.abs(Z) @ half))
    if not (np.all(least > 0) and np.all(np.isfinite(over))):
        return np.inf
    sigma = np.log1p(max(float(np.max(over / least)), 0.0))
    height, slope = _psi(low - sigma)
    top = float(n[f] @ height + np.abs((n[f] * slope) @ a) @ half)
    places = _PLACES * _EPS * (1.0 + np.abs(low) + np.abs(a) @ half)
    top += float((n[f] * (np.abs(height) + np.abs(slope))) @ places)
    return top if np.isfinite(top) else np.inf


def cover(
    rows: "Rows | None",
    Z: npt.NDArray,
    beta: npt.NDArray,
    most: "int | None" = None,
) -> Cover:
    """The highest point of the likelihood of ``rows`` (one cause), from the
    fit at ``beta``, and a proof that no other is more than 1e-6 above it, as
    the module's docstring gives it.

    Parameters
    ----------
    rows : Rows or None
        The rows, by :func:`._concave_baseline.rows_of_atoms` or
        :func:`._concave_baseline.rows_of_structure`.
    Z : ndarray
        The covariates that have a coefficient, about their centre.
    beta : ndarray
        Where the search of the fit stopped.
    most : int, optional
        The most boxes to look at; :data:`MOST_BOXES` by default.
    """
    beta = np.ravel(np.asarray(beta, dtype=float))
    p = beta.size

    def fails(why: str) -> Cover:
        return Cover(beta, -np.inf, None, 0, why)

    if rows is None or rows.allowed.shape[0] != 1:
        return fails(
            "there is no slower proof for right truncation or several causes"
        )
    if p not in (1, 2):
        return fails("the slower proof is for one covariate or two")
    if not np.all(rows.n >= 1):
        return fails("the slower proof is for rows of one unit or more")
    data = _Data(rows, Z)
    if data.ended is None or not data.failed.size:
        return fails("no failure tells of the coefficients")
    far = data.far()
    with np.errstate(all="ignore"):
        value = data.at(beta)[2]
        region = _region(np.array(far), value) if far else None
        if region is None:
            return fails("the units compared do not bound the coefficients")
        middle = 0.5 * (region[0] + region[1])
        half = 0.5 * (region[1] - region[0])
        best = Cover(beta, value, None, 0)
        limit = MOST_BOXES[p - 1] if most is None else most
        spread = np.maximum(np.std(Z, axis=0), 1e-300)
        gs = np.array(far)
        highest, looked = -np.inf, 0
        # (the box with the highest ceiling first)
        queue: list = [(-np.inf, 0, middle, half)]
        while queue:
            _, _, at, h = heapq.heappop(queue)
            if looked >= limit:
                why = "too many boxes were needed"
                return best._replace(boxes=looked, why=why)
            looked += 1
            top = _ceiling_far(gs, at, h)
            if top > best.value:
                d, on, value = data.at(at)
                if value > best.value:
                    best = best._replace(beta=at, value=value)
                top = min(top, _ceiling(data, at, d, on, h))
            above = top - best.value
            if above <= PROVEN_WITHIN:
                highest = max(highest, top)
                continue
            side = int(np.argmax(h * spread))
            h = h.copy()
            h[side] *= 0.5
            for s in (-1.0, 1.0):
                to = at.copy()
                to[side] += s * h[side]
                heapq.heappush(queue, (-top, 2 * looked + (s > 0), to, h))
    return best._replace(gap=max(highest - best.value, 0.0), boxes=looked)


#: The most rows times atoms for which a fit looks for other peaks. (Each look
#: takes about a millisecond at this size, and more units leave fewer peaks.)
_SMALL = 5_000
#: How many coefficients are looked at along a line, and how many of the
#: peaks seen are climbed.
_LOOKS, _STARTS = 24, 4
#: How much higher another peak has to be for the fit to go there.
HIGHER = 1e-7


def higher_peak(
    rows: "Rows | None", Z: npt.NDArray, beta: npt.NDArray, value: float
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """The coefficients at a higher peak than ``value``, the log-likelihood of
    the fit at ``beta``, with the best increments there (one for each atom);
    ``None`` where none is seen, where the units compared do not bound the
    coefficients, and for data past :data:`_SMALL`.

    The profile is looked at at :data:`_LOOKS` places along each covariate's
    line through the fit, over the box outside which nothing is as high as the
    fit, and its highest few peaks are climbed. It can miss one: :func:`cover`
    cannot."""
    beta = np.ravel(np.asarray(beta, dtype=float))
    p = beta.size
    if rows is None or rows.allowed.shape[0] != 1 or p == 0:
        return None
    if rows.n.size * rows.allowed.shape[1] > _SMALL:
        return None
    found = []
    with np.errstate(all="ignore"):
        data = _Data(rows, Z)
        if data.ended is None or not data.failed.size:
            return None
        far = data.far()
        region = _region(np.array(far), value) if far else None
        if region is None:
            # (the coefficients may have no best value to climb to)
            return None
        low, high = region
        low = np.minimum(low, beta)
        high = np.maximum(high, beta)
        for j in range(p):
            line = np.linspace(low[j], high[j], _LOOKS)
            line = np.unique(np.append(line, beta[j]))
            looks = np.tile(beta, (line.size, 1))
            looks[:, j] = line
            heights = np.array([data.at(at)[2] for at in looks])
            heights[~np.isfinite(heights)] = -np.inf
            around = np.concatenate([[-np.inf], heights, [-np.inf]])
            tops = np.flatnonzero(
                (heights > around[:-2]) & (heights > around[2:])
            )
            # (the fit's own among them: its search may have stopped short)
            found += [(heights[k], looks[k]) for k in tops]
        out = None
        for _, at in sorted(found, key=lambda top: -top[0])[:_STARTS]:
            top, height = data.climb(at)
            far_out = np.any(top < low) or np.any(top > high)
            if height > value + HIGHER and not far_out:
                value = height
                d = data.at(top)[0]
                out = top, data.everywhere(d, top)
    return out


#: Why nothing is proven of some fits of several causes.
OTHER_PLACES = (
    "a failure of another cause may lie in the interval of a failure: the fit "
    "is sought among baselines that rise at the ages it gives each cause "
    "(model.innermost_intervals), and one that rises elsewhere in such an "
    "interval can be better"
)


def maximum_check(model: Any) -> MaximumCheck:
    """``model.maximum_check()`` of an ``IntervalCoxPH`` model, or a ``CoxPH``
    one of the full likelihood, that its fit did not prove. Where a higher
    point is found the model's ``maximum`` is ``"local maximum"`` from then
    on.

    Examples
    --------
    A unit that entered at 3 lies in the interval of a failure from 1 to 4,
    so the likelihood is not known to be concave:

    >>> from surpyval import IntervalCoxPH
    >>> x = [[1, 4], [2, 6], [3, 3], [5, 5], [2, 7], [6, 6], [7, 7], [4, 5]]
    >>> model = IntervalCoxPH.fit(
    ...     x, [0, 1, 0, 1, 0, 0, 1, 1], c=[2, 2, 0, 0, 2, 0, 1, 2],
    ...     tl=[0, 0, 2, 3, 0, 4, 2, 0],
    ... )
    >>> model.maximum, model.maximum_check().status
    ('not proven', 'proven')
    """
    if model._fit_data is None:
        return MaximumCheck.not_known(NO_DATA)
    if len(getattr(model, "causes", [None])) > 1:
        data = model._fit_data
        if not places_do_not_matter(data.xl, data.xr, data.cause):
            return MaximumCheck.not_known(OTHER_PLACES)
    found = check(model)
    short = found.value - model.log_likelihood
    if short > PROVEN_WITHIN:
        model.maximum = "local maximum"
        beta = model.betas[0] if hasattr(model, "betas") else model.beta
        better = np.array(beta, dtype=float)
        better[~np.isnan(better)] = found.beta
        why = "at these coefficients, with their best baseline"
        if found.gap is not None:
            why += f", nothing is higher by more than {found.gap:.1g}"
        exists = None if found.gap is None else True
        return MaximumCheck.beaten(better, short, why, exists=exists)
    if found.gap is None:
        return MaximumCheck.not_known(found.why)
    gap = max(found.gap + short, 0.0)
    if not gap <= PROVEN_WITHIN:
        # (each is within the limit, and the two together are not)
        return MaximumCheck.exists(
            f"nothing is higher than the fit by more than {gap:.2g}, which "
            f"is above the {PROVEN_WITHIN:.0e} that counts as proven"
        )
    answer = MaximumCheck.proven(
        gap, "a ceiling on the likelihood over every value of the coefficients"
    )
    # (the pairs that bound the coefficients are those of Theorem 5)
    return replace(answer, theorem="proofs/semiparametric: Theorems 5 and 9")


def check(model: Any) -> Cover:
    """:func:`cover` for a fitted ``IntervalCoxPH`` model, or a ``CoxPH``
    one of the full likelihood: whether its fit is the maximum, and the
    higher point where one is found. ``beta`` are the coefficients that the
    data determine (not the aliased ones).

    Examples
    --------
    >>> from surpyval import IntervalCoxPH
    >>> from surpyval.univariate.regression.proportional_hazards import (
    ...     _profile_cover,
    ... )
    >>> x = [[1, 4], [2, 6], [3, 3], [5, 5], [2, 7], [6, 6], [7, 7], [4, 5]]
    >>> model = IntervalCoxPH.fit(
    ...     x, [0, 1, 0, 1, 0, 0, 1, 1], c=[2, 2, 0, 0, 2, 0, 1, 2],
    ...     tl=[0, 0, 2, 3, 0, 4, 2, 0],
    ... )
    >>> found = _profile_cover.check(model)
    >>> model.maximum, found.gap <= 1e-6
    ('not proven', True)
    >>> bool(abs(found.value - model.log_likelihood) < 1e-6)
    True
    """
    from .cox_npmle import CoxNPMLEModel

    data = model._fit_data
    if isinstance(model, CoxNPMLEModel):
        s = build(
            data.xl,
            data.xr,
            data.cause,
            data.n,
            data.tl,
            data.tr,
            len(model.causes),
        )
        rows, beta = rows_of_structure(s, data.n), model.betas[0]
    else:
        atoms = find_atoms(data.xl, data.xr, data.c, data.tl, data.n)
        rows, beta = rows_of_atoms(atoms, data.n), model.beta
    kept = np.flatnonzero(~np.isnan(beta))
    Z = data.Z - covariate_center(data.Z, data.n)
    return cover(rows, Z[:, kept], beta[kept])
