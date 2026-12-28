r"""The maximum of the semi-parametric proportional odds likelihood: when
there is one, and a proof at every fit that it was reached.

**The likelihood is concave.** Write ``theta_k = log G_k`` for the log of the
baseline failure odds after the ``k``-th event time, and ``s_i = theta_{k(i)}
+ eta_i`` for a row seen last at step ``k(i)``, ``eta_i`` linear in the
coefficients. With no late entry the log-likelihood is

.. math::
    \sum_k d_k \log\big(e^{\theta_k} - e^{\theta_{k-1}}\big)
    + \sum_i n_i \delta_i \eta_i
    - \sum_i n_i (1 + \delta_i) \log\big(1 + e^{s_i}\big),

with ``d_k`` failures at step ``k`` and the first logarithm ``theta_1`` alone.
With ``w = theta_k - theta_{k-1}`` the logarithm is ``theta_k + log(1 -
e^{-w})``, concave for ``w > 0``; ``-log(1 + e^s)`` is concave, and every
argument is linear in the coefficients and ``theta`` taken together. The
steps have to rise, ``w > 0``, a convex set, at whose edge the likelihood is
0. So the whole is concave, in the coefficients and the baseline at once: a
point with a slope of 0 is the highest there is.

**When there is a maximum.** The function is closed (it tends to minus
infinity at the edge), so it has a maximum exactly when each direction along
which it never falls leaves it level. Along ``(delta theta, delta eta)`` it
tends to the slope

.. math::
    \sum_i n_i \delta_i (\delta\theta_{k(i)} + \delta\eta_i)
    - \sum_i n_i (1 + \delta_i) \max(0, \delta\theta_{k(i)} + \delta\eta_i),

where ``delta theta`` does not fall with ``k`` (minus infinity elsewhere). A
failure adds ``-|delta s_i|`` and a unit still running ``-max(0, delta
s_i)``: none is above 0, so the slope is 0 only where every failure has
``delta s_i = 0`` and every running unit ``delta s_i <= 0``. These are the
conditions of ``_baseline_runoff.curve_rows`` for these data, no more and no
less. Along such a direction the function is level only if ``delta theta`` is
one number and every ``delta s_i`` is 0, so that ``eta`` moves by one number
in every row: the coefficients are aliased. Otherwise it rises for ever, as
some ``w`` grows or some ``s_i`` of a running unit falls. So, with the aliased
columns left out, **there is a maximum exactly when no covariate, and no
combination of them, separates the failures from the units running**, and it
is a single point. The fit refuses the data it proves to have none, in exact
arithmetic (``cox_separation``).

**The fit is the maximum** (:func:`shortfall`). Take any direction, of length
1 in the fit's information ``H`` (minus the second derivative), and let ``y(t)
> 0`` be minus the second derivative at a distance ``t`` along it, so ``y(0) =
1``. On a term ``a log(1 + e^s)`` the derivative of its part of ``y`` is at
most ``|s'|`` times that part. On a term ``-d log(1 - e^{-w})``, whose part is
``y_k = d w'^2 / (4 sinh^2(w/2))``, it is ``coth(w/2) |w'|`` times it, and as
``coth x <= 1 + 1/sinh x`` that is at most ``|w'| y_k + 2 y_k^{3/2} /
sqrt(d)``. With ``R`` the largest ``|s'|`` or ``|w'|`` there can be in a
direction of length 1 (the largest standard error of an ``s`` or a ``w``) and
``C = 2 / sqrt(min d)``,

.. math::
    y' \ge -(R y + C y^{3/2}), \qquad\text{so}\qquad
    y(t)^{-1/2} \le e^{Rt/2} + C\, \frac{e^{Rt/2} - 1}{R}.

Up to ``t_0 = 0.2 / max(R, C)`` the right side is below 1.22, and so ``y >=
0.67``. If the slope at the fit is at most ``lambda`` in every direction of
length 1 (the length of the Newton step) and ``lambda < 0.67 t_0``, the
function is falling by ``t_0``, in every direction, and then for ever: so it
has a maximum, within ``t_0``, at most ``lambda^2 / 1.34`` above the fit. One
slope and one second derivative are enough, however many event times there
are, and the tridiagonal block of the baseline makes both as cheap as a step
of the search. ``lambda`` has the rounding of the slope added to it, and a
second derivative with more than a hundredth of rounding proves nothing.

**Late entry is not covered.** A unit that entered after an event adds ``+
log(1 + e^{s})`` at its entry, which is convex, and the likelihood need not be
concave. If it entered before the first event it adds nothing. Whether there
is a maximum is known in part (:func:`has_maximum`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.linalg import solveh_banded

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

if TYPE_CHECKING:
    from .proportional_odds import _POLikelihood

#: The rounding allowed for in a sum, in units of the last place of the sum
#: of its terms' sizes.
_PLACES = 64.0
_EPS = float(np.finfo(float).eps)
#: The least of ``y`` up to ``t_0`` (the module's docstring), and ``t_0``.
_LEAST = 0.67
_WITHIN = 0.2


def solve_tridiagonal(band: npt.NDArray, rhs: npt.NDArray) -> npt.NDArray:
    """The solution of a positive definite tridiagonal system, its upper band
    in ``band`` (as ``solveh_banded`` takes it, but for one unknown too);
    ``LinAlgError`` where it is not positive definite."""
    if band.shape[1] > 1:
        return solveh_banded(band, rhs, check_finite=False)
    if not band[1, 0] > 0:
        raise np.linalg.LinAlgError("not positive definite")
    return rhs / band[1, 0]


def _variances(
    joins: npt.NDArray, own: npt.NDArray
) -> "tuple[npt.NDArray, npt.NDArray]":
    """The diagonal of the inverse of the tridiagonal matrix with
    ``-joins[k]`` between ``k - 1`` and ``k`` (``joins[0]`` is 0) and rows
    that sum to ``own``, by sums of positive numbers alone; and those between
    neighbours, of the differences of two."""
    b, s = joins.tolist(), own.tolist()
    m = len(s)
    left, right = [0.0] * m, [0.0] * m
    for k in range(1, m):
        e = s[k - 1] + left[k - 1]
        left[k] = b[k] * e / (b[k] + e)
    for k in range(m - 2, -1, -1):
        e = s[k + 1] + right[k + 1]
        right[k] = b[k + 1] * e / (b[k + 1] + e)
    lo, hi = np.array(left), np.array(right)
    each = 1.0 / (own + lo + hi)
    # Of a difference: the joint beside the way round it through the ends
    apart = np.zeros(m)
    ends = 1.0 / (own + lo)[:-1] + 1.0 / (own + hi)[1:]
    apart[1:] = 1.0 / (joins[1:] + 1.0 / ends)
    return each, apart


def _entered_late(lik: "_POLikelihood") -> npt.NDArray:
    """Which rows entered after an event and before another that they were
    watched at: those whose entry is a term of its own."""
    N = lik.informative.size
    late = np.zeros(N, dtype=bool)
    # (the entries' own terms follow the rows')
    late[lik.entered] = True
    return late & lik.informative


def shortfall(
    lik: "_POLikelihood", u: npt.NDArray, gamma: npt.NDArray
) -> "float | None":
    """The most that the log-likelihood ``lik`` can be anywhere above its
    value at the log jumps ``u`` and coefficients ``gamma``, as the module's
    docstring proves it; ``None`` where it is not proven to be at most
    1e-6, or where a unit entered after an event."""
    if np.any(_entered_late(lik)):
        return None
    with np.errstate(all="ignore"):
        gap = _shortfall(lik, np.asarray(u, float), np.asarray(gamma, float))
    if gap is None or not gap <= PROVEN_WITHIN:
        return None
    return not_below_rounding(gap, float(np.sum(lik.d)))


def _shortfall(
    lik: "_POLikelihood", u: npt.NDArray, gamma: npt.NDArray
) -> "float | None":
    m, p = lik.m, gamma.size
    use = np.flatnonzero(lik.informative)
    k = lik.K[use] - 1
    a = -lik.a[use]
    Z = lik.Zt[use]
    jumps = np.exp(u)
    G = np.cumsum(jumps)
    theta = np.log(G)
    if not (np.all(np.isfinite(theta)) and np.all(jumps > 0)):
        return None
    s = theta[k] + Z @ gamma
    chance = 1.0 / (1.0 + np.exp(-s))
    other = 1.0 / (1.0 + np.exp(s))
    # G before a jump over the jump: 1 / (e^w - 1)
    before = np.append(0.0, G[:-1]) / jumps

    pull = a * chance
    bend = pull * other
    joins = lik.d * before * (1.0 + before)
    own = np.bincount(k, bend, m)
    if not (np.all(own > 0) and np.all(np.isfinite(joins))):
        return None
    after = np.append(joins[1:], 0.0)
    band = np.zeros((2, m))
    band[0, 1:] = -joins[1:]
    band[1] = joins + after + own

    # The slope, and the sizes of the terms summed into it
    rises, falls = lik.d * (1.0 + before), np.append(lik.d * before, 0.0)[1:]
    pulls = np.bincount(k, pull, m)
    slope = rises - falls - pulls
    slope_c = lik.zsum - Z.T @ pull
    size = rises + falls + pulls
    size_c = np.abs(Z).T @ (a + pull)

    cross = np.zeros((m, p))
    for j in range(p):
        cross[:, j] = np.bincount(k, bend * Z[:, j], m)
    square = (Z * bend[:, None]).T @ Z
    try:
        moved = solve_tridiagonal(band, np.column_stack([slope, cross]))
        first, M = moved[:, 0], moved[:, 1:]
        rest = square - cross.T @ M
        S = np.linalg.inv(np.linalg.cholesky(0.5 * (rest + rest.T))).T
    except (np.linalg.LinAlgError, ValueError):
        return None
    left = S.T @ (slope_c - M.T @ slope)
    length = float(np.sqrt(max(float(slope @ first), 0.0) + left @ left))

    # One standard error of each theta, coefficient, s and w
    each, apart = _variances(joins, own)
    sd = np.sqrt(each + np.sum((M @ S) ** 2, axis=1))
    sd_c = np.sqrt(np.sum(S**2, axis=1))
    sd_s = np.sqrt(each[k] + np.sum(((Z - M[k]) @ S) ** 2, axis=1))
    step = np.diff(M, axis=0) @ S
    sd_w = np.sqrt(apart[1:] + np.sum(step**2, axis=1))
    R = float(max(sd_s.max(), sd_w.max(initial=0.0)))
    C = 2.0 / float(np.sqrt(lik.d.min()))

    # The rounding: of the sums, and of each term's own argument
    argument = float(np.max(np.abs(theta[k]) + np.abs(Z) @ np.abs(gamma)))
    places = _PLACES + m + argument
    length += _PLACES * _EPS * float(size @ sd + size_c @ sd_c)
    length += places * _EPS * float(np.sqrt(lik.d.sum()) + pull @ sd_s)
    bent = 3.0 * float(band[1] @ sd**2) + p * float(np.diag(square) @ sd_c**2)
    if not 2.0 * _PLACES * _EPS * bent + 4.0 * places * _EPS <= 0.01:
        return None
    # (a hundredth less of the second derivative)
    length *= 1.01
    if not length < 0.98 * _LEAST * _WITHIN / max(R, C):
        return None
    return length**2 / (2.0 * 0.98 * _LEAST)
