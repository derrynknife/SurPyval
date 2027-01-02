"""The ridge along which an additive hazards likelihood is unbounded.

With a baseline that can concentrate at one time (``RIDGE_PATHS``: every
one of SurPyval's of two parameters or more, but for the Beta4), the
likelihood can have no maximum. Concentrate the baseline at the largest
exact failure, ``x*``: before it the baseline's hazard and cumulative
hazard fall to 0, so the units there see the additive term ``beta'Z``
alone; at it the baseline's hazard grows without bound while its
cumulative hazard stays put; past it the cumulative hazard is infinite.
So the log-likelihood rises as the log of the baseline's hazard at ``x*``,
without limit, wherever the limit is a model the other units can come
from:

- no unit is known to be alive past ``x*``, or the coefficients can cancel
  the baseline there for those that are (below), and
- some coefficients give a positive ``beta'Z`` at every failure before
  ``x*``, and one that is not negative at every other observed time.

Both are facts of the data, not of where the fit stopped, and
:func:`find_ridge` decides them by linear algebra (the second is whether a
set of linear inequalities has a solution, :func:`_feasible`).

**Units alive past the last failure.** Take the units last known alive at one
age ``r > x*``, say a group that ends the study together, with a covariate of
its own. Their cumulative hazard ``H_0(r) + r beta'Z`` stays finite only if
``beta'Z`` falls as ``-g(r)``, with ``g(x) = H_0(x) / x``. Move the
coefficients by ``g(r) u``, for a direction ``u`` with (:func:`_lifts`)

1. ``u'Z = -1`` for each unit known alive at ``r``, and ``u'Z = 0`` at every
   other time that a unit is known alive;
2. ``u'Z >= 0`` where a unit is known to be dead by a time before ``r``, and
   ``u'Z >= -1`` where by ``r`` or later;
3. ``u'Z >= 0`` at a unit that failed or was looked at at 0, where a baseline
   that starts below 0 has a hazard: ``H`` is the baseline's alone there, and
   the hazard ``h_0(0) + beta'Z`` has to stay at 0 or more;

and do so for each such age, ``r_1 < r_2 < ...``, the negative parts of the
``u_k'Z`` of (2) adding to no less than -1. In the limit:

- At a time that a unit is known alive, the moves add 0, or, at ``r``, take
  away exactly the baseline's ``H_0(r)``. So ``H`` is what the coefficients
  gave before the moves, ``x beta'Z``, finite, as at a time before ``x*``.
- The hazard at ``r`` is ``h_0(r) - g(r) + beta'Z``, or
  ``g(r) (r h_0(r) / H_0(r) - 1) + beta'Z``. ``g(r)`` grows without limit,
  and ``x h_0(x) / H_0(x)`` ends above 1 for ``x`` between ``x*`` and
  ``reach`` times it (:class:`RidgePath`), so the hazard is positive.
- For a unit dead by a time ``b`` before ``r``, the moves leave ``H(b)`` as
  it was (``u'Z = 0``), or add to it without limit.
- For one dead by ``b``, ``r`` or later: between ``x*`` and ``reach`` times
  it ``g`` rises, as ``g'(x) = (x h_0(x) / H_0(x) - 1) g(x) / x``, and so
  ``g(b) - g(r)`` grows without limit for ``b > r``. ``H(b)`` is at least
  ``b`` times ``g(b)`` less the greatest ``g(r_k)`` taken from it, so it
  grows without limit, but where ``b = r`` and all of ``g(r)`` is taken: it
  is then what the coefficients gave before the moves. The same difference
  bounds the unit's hazard at ``b``.

A unit dead by a time at which ``H`` grows without limit has a likelihood
that goes to 1. So every unit's goes to a positive number but for the failures
at ``x*``, whose hazard grows without bound, and the log-likelihood rises
without limit as before. (One dead by 0 has the baseline's chance alone, which
falls to 0: with such a unit no ridge is claimed.) The conditions are
sufficient, not necessary: a ridge with a unit dead by an age that they do not
allow, or with an observed time below 0, is not claimed.

The fit is then a local maximum, as an offset model's is at its first failure
(Smith 1985), and its model's ``maximum`` says so (a fit on the boundary of
the support is no stationary point: its warning says so instead). The
Exponential's hazard is constant and the Rayleigh's a line, and cannot
concentrate. A joint fit of several transitions is judged in
``surpyval.multistate._ridge``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_lstsq, finite_svd

from .._prediction import baseline_kind
from ._window_ends import interval_ends

_LOG2 = float(np.log(2.0))
#: The hazard of a standard Normal at 0, in units of 1 / sigma
_NORMAL_HAZARD = float(np.sqrt(2.0 / np.pi))


@dataclass(frozen=True)
class RidgePath:
    """A family's path along the ridge, as its spread ``eps`` falls to 0:
    ``params(x_star, eps)``, the baseline's parameters; ``H``, its
    cumulative hazard at ``x_star`` there; ``hazard(x_star)``, its hazard
    at ``x_star`` times ``eps`` (each to the first order in ``eps``);
    ``shape``, the parameter that runs off, which is ``eps ** power``;
    the path in words; and ``reach``: ``x h_0(x) / H_0(x)`` ends above 1
    for ``x`` from ``x_star`` to ``reach`` times it (both positive)."""

    params: Callable[[float, float], tuple[float, ...]]
    H: float
    hazard: Callable[[float], float]
    shape: str
    power: int
    words: str
    positive: bool = True
    reach: float = np.inf


def _on_the_line(H: float, hazard: float) -> RidgePath:
    """A location at ``x*`` and a scale falling to 0."""
    return RidgePath(
        lambda x, eps: (x, eps),
        H,
        lambda x: hazard,
        "sigma",
        1,
        "mu at x* and sigma falling to 0",
        positive=False,
    )


#: The paths, by the baseline's class (``baseline_kind``).
RIDGE_PATHS = {
    "Weibull": RidgePath(
        lambda x, eps: (x, 1.0 / eps),
        1.0,
        lambda x: 1.0 / x,
        "beta",
        -1,
        "alpha at x* and beta growing",
    ),
    "LogNormal": RidgePath(
        lambda x, eps: (float(np.log(x)), eps),
        _LOG2,
        lambda x: _NORMAL_HAZARD / x,
        "sigma",
        1,
        "mu at log(x*) and sigma falling to 0",
        # (H = log(x / x*)^2 / (2 sigma^2), to the first order)
        reach=float(np.exp(2.0)),
    ),
    "Normal": _on_the_line(_LOG2, _NORMAL_HAZARD),
    "Gumbel": _on_the_line(1.0, 1.0),
    "Logistic": _on_the_line(_LOG2, 0.5),
    "Gamma": RidgePath(
        lambda x, eps: (eps**-2.0, eps**-2.0 / x),
        _LOG2,
        lambda x: _NORMAL_HAZARD / x,
        "alpha",
        -2,
        "alpha growing with the mean alpha / beta at x*",
    ),
    "Gompertz": RidgePath(
        lambda x, eps: (1.0 / eps, 1.0 / eps / float(np.expm1(x / eps))),
        1.0,
        lambda x: 1.0,
        "shape",
        -1,
        "shape growing and rate falling to 0, the cumulative hazard at x* "
        "held",
    ),
    "LogLogistic": RidgePath(
        lambda x, eps: (x, 1.0 / eps),
        _LOG2,
        lambda x: 0.5 / x,
        "beta",
        -1,
        "alpha at x* and beta growing",
        # (H = beta log(x / x*), to the first order)
        reach=float(np.e),
    ),
    # (a smallest extreme value's F at mu is 1 / e: H = -log(1 - 1 / e))
    "GumbelLEV": _on_the_line(
        float(1.0 - np.log(np.expm1(1.0))), float(1.0 / np.expm1(1.0))
    ),
    "InverseGaussian": RidgePath(
        lambda x, eps: (x, eps**-2.0),
        _LOG2,
        lambda x: _NORMAL_HAZARD / x**1.5,
        "lam",
        -2,
        "mu at x* and lam growing",
    ),
    "BirnbaumSaunders": RidgePath(
        lambda x, eps: (eps, x),
        _LOG2,
        lambda x: _NORMAL_HAZARD / x,
        "alpha",
        1,
        "beta at x* and alpha falling to 0",
    ),
    "Beta": RidgePath(
        lambda x, eps: (x * eps**-2.0, (1.0 - x) * eps**-2.0),
        _LOG2,
        lambda x: _NORMAL_HAZARD / float(np.sqrt(x * (1.0 - x))),
        "alpha",
        -2,
        "alpha and beta growing with the mean at x*",
    ),
    # The families of three and four parameters hold a member above on
    # their own path: a Weibull (an ExpoWeibull's mu and a
    # GeneralizedGamma's Q at 1), and a LogLogistic (a GeneralizedF's Q at
    # 0 and P at 1, its shape sqrt(2) / sigma).
    "ExpoWeibull": RidgePath(
        lambda x, eps: (x, 1.0 / eps, 1.0),
        1.0,
        lambda x: 1.0 / x,
        "beta",
        -1,
        "mu at 1, alpha at x* and beta growing",
    ),
    "GeneralizedGamma": RidgePath(
        lambda x, eps: (float(np.log(x)), eps, 1.0),
        1.0,
        lambda x: 1.0 / x,
        "sigma",
        1,
        "Q at 1, mu at log(x*) and sigma falling to 0",
    ),
    "GeneralizedF": RidgePath(
        lambda x, eps: (float(np.log(x)), eps, 0.0, 1.0),
        _LOG2,
        lambda x: float(np.sqrt(0.5)) / x,
        "sigma",
        1,
        "Q at 0, P at 1, mu at log(x*) and sigma falling to 0",
        reach=float(np.e),
    ),
}


@dataclass(frozen=True)
class Ridge:
    """The ridge of an additive hazards likelihood: the last exact failure
    ``x_star``, the family's ``path``, parameters ``coef`` (every
    coefficient) that raise the likelihood in the limit (to its maximum,
    unless a unit's cumulative hazard of 0 at ``x*`` stops the search
    first, or it goes on rising on the ``lifts``' own units alone), and the
    log-likelihood there, which is
    ``level - failures * log(eps)`` at the spread ``eps`` (``failures`` the
    weight of the failures at ``x*``): one the likelihood reaches.
    ``level`` is ``nan`` where a coefficient held fixed takes the
    cumulative hazard at ``x*`` below 0 on this path: the likelihood is
    unbounded all the same (with a larger ``H``), and its size not known.
    ``lifts`` are the ages ``r`` past ``x_star`` at which units are alive,
    each with its direction ``u``: the coefficients are ``coef`` and, for
    each, ``u H_0(r) / r`` (the module's proof)."""

    x_star: float
    path: RidgePath
    coef: npt.NDArray
    level: float
    failures: float
    lifts: tuple[tuple[float, npt.NDArray], ...] = ()

    def log_likelihood(self, eps: float) -> float:
        """The log-likelihood at the spread ``eps``, to first order."""
        return self.level - self.failures * float(np.log(eps))

    def passes_at(self, log_likelihood: float) -> str:
        """The value of the parameter that runs off at which the ridge
        passes ``log_likelihood``, in words (its power of ten: the value
        itself can be outside the doubles)."""
        log_eps = (self.level - log_likelihood) / self.failures
        decade = self.path.power * min(log_eps, 0.0) / np.log(10.0)
        side = "below" if self.path.power > 0 else "above"
        return f"{self.path.shape} is {side} about 1e{round(decade):+03d}"


@dataclass(frozen=True)
class _Rows:
    """The rows' terms of the limit's log-likelihood, each a function of
    the row's own ``r = beta'Z`` (``Z @ coef``): with ``w`` its weight,
    ``w * (log r - A - a r)`` for a failure before ``x*`` (``event``),
    ``w * (-A - a r)`` for one at ``x*`` or a unit alive at ``a``, and
    ``w * log(exp(-A - a r) - exp(-(A + B) - (a + b) r))`` for a time in a
    window (``B`` and ``b`` finite)."""

    Z: npt.NDArray
    w: npt.NDArray
    event: npt.NDArray
    A: npt.NDArray
    a: npt.NDArray
    B: npt.NDArray
    b: npt.NDArray

    def terms(self, r: npt.NDArray) -> tuple[npt.NDArray, ...]:
        """Each row's term and its two derivatives in ``r``."""
        f = -self.A - self.a * r
        g, h = -self.a.copy(), np.zeros_like(r)
        e, window = self.event, np.isfinite(self.B)
        f[e] += np.log(r[e])
        g[e] += 1.0 / r[e]
        h[e] -= 1.0 / r[e] ** 2
        b = self.b[window]
        d = self.B[window] + b * r[window]
        # log(1 - exp(-d)), and its derivatives in r
        q = 1.0 / np.expm1(d)
        f[window] += np.log(-np.expm1(-d))
        g[window] += b * q
        h[window] -= b**2 * q * (1.0 + q)
        return self.w * f, self.w * g, self.w * h


def _limit_H(
    x: npt.NDArray, Z: Any, x_star: float, H_star: float, lifts: Any = ()
) -> npt.NDArray:
    """The cumulative hazard in the limit at the times ``x``, less
    ``x beta'Z``: the baseline's, and what the ``lifts`` add to it at the
    rows ``Z``."""
    H = np.where(x < x_star, 0.0, np.where(x > x_star, np.inf, H_star))
    for r, u in lifts:
        H = np.where((x == r) & (np.asarray(Z) @ u <= -1 + _ROUNDING), 0.0, H)
    for r, u in lifts:
        H = np.where((x > 0) & (np.asarray(Z) @ u > _ROUNDING), np.inf, H)
    return H


def _limit_rows(
    data: Any, x_star: float, H_star: float, lifts: Any = ()
) -> _Rows | None:
    """The rows of ``data`` in the limit, or ``None`` where one has no
    likelihood there: a unit alive, or in an interval, past ``x*`` (and at
    none of the ``lifts``)."""
    before = np.asarray(data.x_o, dtype=float) < x_star
    parts: list[tuple] = []

    def add(
        Z: Any, w: Any, lo: Any, hi: Any = None, event: Any = False
    ) -> None:
        # P(lo < X < hi), a one-sided end infinite (or below every time)
        lo = np.atleast_1d(np.asarray(lo, dtype=float))
        start = np.isfinite(lo)
        H = _limit_H(lo, Z, x_star, H_star, lifts)
        A, a = np.where(start, H, 0.0), np.where(start, lo, 0.0)
        B, b = np.full(lo.shape, np.inf), np.zeros(lo.shape)
        if hi is not None:
            hi = np.asarray(hi, dtype=float)
            end = _limit_H(hi, Z, x_star, H_star, lifts)
            ends = np.isfinite(hi) & np.isfinite(end)
            B[ends] = end[ends] - A[ends]
            b[ends] = hi[ends] - a[ends]
        parts.append((Z, w, np.broadcast_to(event, lo.shape), A, a, B, b))

    if data.x_o.size:
        add(data.Z_o, data.n_o, data.x_o, event=before)
    if data.x_r.size:
        add(data.Z_r, data.n_r, data.x_r)
    if data.x_l.size:
        add(data.Z_l, data.n_l, np.full(np.shape(data.x_l), -np.inf), data.x_l)
    if data.x_il.size:
        add(data.Z_i, data.n_i, data.x_il, data.x_ir)
    if data.x_tl.size:
        add(data.Z_t, -np.asarray(data.n_t), data.x_tl, data.x_tr)
    rows = _Rows(
        *(np.concatenate([np.asarray(p[j]) for p in parts]) for j in range(7))
    )
    return rows if np.all(np.isfinite(rows.A)) else None


def _signs(
    data: Any, x_star: float, start: float = 0.0, lifts: Any = ()
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(positive, signed)``: the covariate rows at which ``beta'Z`` must
    be positive in the limit (each failure, left-censored unit and interval
    or window that ends before ``x*``), and those at which it must not be
    negative (every other observed time up to ``x*``, the time's sign times
    ``Z``: the cumulative hazard ``x beta'Z`` is not negative either). A
    time past ``x*`` at which the ``lifts`` cancel the baseline counts as
    one before it, and one at which they add to it asks nothing. The
    baseline's support starts at ``start``."""
    positive, signed = [], []

    def alone(x: npt.NDArray, Z: npt.NDArray) -> npt.NDArray:
        # Where the coefficients are all there is
        return _limit_H(x, Z, x_star, 1.0, lifts) == 0

    def ends(x: Any, Z: Any) -> None:
        x, Z = np.asarray(x, dtype=float), np.asarray(Z)
        positive.append(Z[alone(x, Z)])

    def observed(x: Any, Z: Any, hazard: bool = True) -> None:
        x, Z = np.asarray(x, dtype=float), np.asarray(Z)
        at = np.isfinite(x) & alone(x, Z)
        if hazard:
            signed.append(Z[at])
        signed.append(np.sign(x[at])[:, None] * Z[at])

    for x, Z in ((data.x_o, data.Z_o), (data.x_l, data.Z_l)):
        if x.size:
            ends(x, Z)
            observed(x, Z)
    if data.x_r.size:
        observed(data.x_r, data.Z_r)
    if data.x_il.size:
        ends(data.x_ir, data.Z_i)
        for x, Z, seen in interval_ends(data, start):
            observed(x, Z, hazard=seen)
    if data.x_tl.size:
        ends(data.x_tr, data.Z_t)
        observed(data.x_tl, data.Z_t, hazard=False)
        observed(data.x_tr, data.Z_t, hazard=False)
    return np.concatenate(positive), np.concatenate(signed)


#: Coefficients scaled to a largest covariate of 1 in each row: a
#: ``beta'Z`` this close to 0 is 0, to rounding.
_ROUNDING = 1e-9
#: The rows a search for allowed coefficients starts from, and adds at a
#: time.
_ROWS_AT_ONCE = 8


def _feasible(
    positive: npt.NDArray,
    signed: npt.NDArray,
    coef: npt.NDArray,
    free: list[int],
) -> npt.NDArray | None:
    """Coefficients, ``coef`` with those at ``free`` moved where they must
    be, with ``positive @ c > 0`` and ``signed @ c >= 0``; ``None`` where
    there are none.

    With the held coefficients' share of ``beta'Z`` as one more column
    (whose coefficient, positive, is divided out), there are none exactly
    where a mixture of the rows, not all of it on ``signed``, is 0
    (Motzkin's theorem of the alternative). A non-negative least squares
    fit of such a mixture finds it, or leaves a residual that is a
    direction every row allows. It is asked of a few rows, and again with
    the rows that its direction breaks until none does: a mixture of a few
    rows that is 0 rules the rest out."""
    held = coef.copy()
    held[free] = 0.0
    every = np.vstack([positive, signed])
    rows = np.column_stack([every[:, free], every @ held])
    strict = np.arange(len(rows)) < len(positive)
    if np.any(held):
        rows = np.vstack([rows, np.append(np.zeros(len(free)), 1.0)])
        strict = np.append(strict, True)
    else:
        rows = rows[:, :-1]
    unit = np.max(np.abs(rows), axis=0, initial=0.0)
    unit[unit == 0] = 1.0
    rows = rows / unit
    size = np.max(np.abs(rows), axis=1, initial=0.0)
    if np.any(strict & (size == 0)):
        # A failure at which no coefficient gives a hazard
        return None
    rows, strict = rows[size > 0], strict[size > 0]
    rows = rows / size[size > 0][:, None]

    def allowed(c: npt.NDArray) -> npt.NDArray:
        r = rows @ c
        return np.where(strict, r > _ROUNDING, r > -_ROUNDING)

    def solution(c: npt.NDArray) -> npt.NDArray:
        out = held.copy()
        scale = c[-1] / unit[-1] if np.any(held) else 1.0
        out[free] = c[: len(free)] / unit[: len(free)] / scale
        return out

    if not strict.any():
        return held
    at = coef[free] * unit[: len(free)]
    at = np.append(at, unit[-1]) if np.any(held) else at
    at = at / max(float(np.max(np.abs(at), initial=0.0)), 1e-300)
    # The fitted coefficients, then each covariate's sum over the rows
    for c in (at, np.sum(rows, axis=0)):
        c = c / max(float(np.max(np.abs(c), initial=0.0)), 1e-300)
        if np.all(allowed(c)):
            return solution(c)
    from scipy.optimize import nnls

    worst = np.argsort(rows @ c - strict)[:_ROWS_AT_ONCE]
    kept = np.unique(np.append(worst, np.flatnonzero(strict)[0]))
    target = np.append(np.zeros(rows.shape[1]), 1.0)
    while True:
        mixture = np.vstack([rows[kept].T, strict[kept].astype(float)])
        y, _ = nnls(mixture, target, maxiter=100 * len(kept))
        c = -(target - mixture @ y)[:-1]
        size_c = float(np.max(np.abs(c), initial=0.0))
        if size_c <= _ROUNDING:
            return None
        c = c / size_c
        ok = allowed(c)
        if np.all(ok):
            return solution(c)
        if not np.all(ok[kept]):
            return None
        broken = np.flatnonzero(~ok)
        order = np.argsort(rows[broken] @ c)[:_ROWS_AT_ONCE]
        kept = np.append(kept, broken[order])


#: The name the packages beside this one import it by
allowed_coefficients = _feasible


def looked_at_0(data: Any, start: float) -> npt.NDArray:
    """The covariates of the units that failed or were looked at at 0, with a
    baseline whose support starts at ``start``."""
    seen = [(data.x_o, data.Z_o), (data.x_r, data.Z_r)]
    seen += [(x, Z) for x, Z, hazard in interval_ends(data, start) if hazard]
    rows = [np.asarray(Z)[np.ravel(x) == 0] for x, Z in seen if np.size(x)]
    return np.concatenate([np.zeros((0, np.shape(data.Z)[1])), *rows])


def _dead_by_0(data: Any) -> bool:
    ends = (data.x_l, data.x_ir, data.x_tr)
    return any(bool(np.any(np.asarray(x) == 0)) for x in ends)


def _lifts(
    data: Any, x_star: float, reach: float, free: list[int], start: float = 0.0
) -> tuple[tuple[float, npt.NDArray], ...] | None:
    """The ages past ``x*`` at which units are known alive, each with the
    direction ``u`` that cancels the baseline there (the module's proof);
    ``None`` where one has none of those looked for. The coefficients at
    ``free`` move, and no other. The baseline's support starts at
    ``start``."""
    everyone = np.zeros((0, np.shape(data.Z)[1]))

    def rows(*parts: tuple) -> tuple[npt.NDArray, npt.NDArray]:
        parts = tuple(part for part in parts if np.size(part[0]))
        x = np.concatenate([np.zeros(0), *(np.ravel(x) for x, _ in parts)])
        Z = np.concatenate([everyone, *(np.asarray(Z) for _, Z in parts)])
        at = np.isfinite(x) & (x != 0)
        return x[at], Z[at]

    alive, Z = rows(
        (data.x_o, data.Z_o),
        (data.x_r, data.Z_r),
        (data.x_il, data.Z_i),
        (data.x_tl, data.Z_t),
    )
    ages = np.unique(alive[alive > x_star])
    if not ages.size:
        return ()
    dead, Z_dead = rows(
        (data.x_l, data.Z_l), (data.x_ir, data.Z_i), (data.x_tr, data.Z_t)
    )
    if (
        not x_star > 0
        # (each age needs a direction that no other's makes up)
        or ages.size > len(free)
        or not ages[-1] < reach * x_star
        or np.any(alive < 0)
        or np.any(dead < 0)
    ):
        return None
    # (a hazard at 0 may not fall, as one at an age before every ``r``)
    at_0 = looked_at_0(data, start)
    dead = np.append(dead, np.zeros(len(at_0)))
    Z_dead = np.concatenate([Z_dead, at_0])
    Z, Z_dead = Z[:, free], Z_dead[:, free]
    unit = np.max(np.abs(Z), axis=0, initial=0.0)
    unit[unit == 0] = 1.0
    Z, Z_dead = Z / unit, Z_dead / unit
    # (rows of 0 below: every direction is in ``V``, with few units too)
    U, size, V = finite_svd(
        np.vstack([Z, np.zeros((len(free), len(free)))]), full_matrices=False
    )
    rank = int(np.sum(size > _ROUNDING * size[0]))
    U, size, V, still = U[: len(Z), :rank], size[:rank], V[:rank], V[rank:].T
    out, taken = [], np.zeros(len(dead))
    for r in ages:
        want = np.where(alive == r, -1.0, 0.0)
        u = V.T @ ((U.T @ want) / size)
        if np.any(np.abs(Z @ u - want) > _ROUNDING):
            return None
        # What it must leave where a unit is dead by a time, which the
        # directions that move no unit alive (``still``) can help with
        left = Z_dead @ u + ((dead >= r) & (dead < reach * x_star))
        if np.any(left < -_ROUNDING):
            asked = np.column_stack([Z_dead @ still, left])
            asked[np.abs(asked) <= _ROUNDING] = 0.0
            k = still.shape[1]
            move = _feasible(asked[:0], asked, np.eye(k + 1)[k], [*range(k)])
            if move is None:
                return None
            u = u + still @ move[:k]
        taken += np.maximum(-(Z_dead @ u), 0.0)
        every = np.zeros(np.shape(data.Z)[1])
        every[free] = u / unit
        out.append((float(r), every))
    return tuple(out) if np.all(taken <= 1 + _ROUNDING) else None


def _maximise(
    rows: _Rows,
    signed: npt.NDArray,
    coef: npt.NDArray,
    free: list[int],
    max_iter: int = 100,
) -> tuple[npt.NDArray, float]:
    """The coefficients that raise the limit's log-likelihood from
    ``coef``, by Newton's method with a line search kept where the limit
    is a model, and the log-likelihood there (``nan`` where the start
    cannot be put there). They are its maximum, unless a unit's cumulative
    hazard of 0 at ``x*`` stops the line search first: it does not move
    along that edge."""
    Z = rows.Z[:, free]
    # The rows' own cumulative hazards at x*, where one starts (``A``) or
    # its window ends (``A + B``). They have the baseline's share there,
    # and ``signed`` does not ask them to be 0 or more.
    ends = np.isfinite(rows.B)
    share = np.append(rows.A, (rows.A + rows.B)[ends])
    time = np.append(rows.a, (rows.a + rows.b)[ends])
    at = share > 0
    share, time = share[at], time[at]
    Z_at = np.vstack([rows.Z, rows.Z[ends]])[at]

    def at_x_star(c: npt.NDArray) -> npt.NDArray:
        return share + time * (Z_at @ c)

    low = at_x_star(coef)
    if np.any(low <= 0):
        # ``beta'Z`` scaled down keeps its signs before x*
        if len(free) < coef.size and np.any(np.delete(coef, free) != 0):
            return coef, np.nan
        coef = (
            coef * 0.5 * float(np.min(share / np.maximum(share - low, share)))
        )
    # (0, or the start's own rounding below it)
    edge = np.minimum(signed @ coef, 0.0)

    def terms(c: npt.NDArray) -> tuple[float, Any, Any]:
        f, g, h = rows.terms(rows.Z @ c)
        total = float(np.sum(f))
        if (
            not np.isfinite(total)
            or np.any(signed @ c < edge)
            or np.any(at_x_star(c) < 0)
        ):
            return -np.inf, g, h
        return total, g, h

    with np.errstate(all="ignore"):
        best, g, h = terms(coef)
        for _ in range(max_iter if free else 0):
            slope = Z.T @ g
            step = finite_lstsq(-(Z.T * h) @ Z, slope, rcond=None)[0]
            if not slope @ step > 0:
                step = slope
            t, moved = 1.0, False
            while t > 1e-12 and not moved:
                trial = coef.copy()
                trial[free] += t * step
                new, g_new, h_new = terms(trial)
                moved = new > best
                t /= 2.0
            if not moved:
                break
            gain, coef, best, g, h = new - best, trial, new, g_new, h_new
            if gain <= 1e-9:
                break
    return coef, best


def find_ridge(
    fitter: Any, data: Any, params: npt.ArrayLike, held: set[int]
) -> Ridge | None:
    """The ridge of ``fitter``'s additive hazards likelihood on ``data``
    (see the module), or ``None`` where none is found. ``held`` are the
    positions in ``params`` of the parameters held fixed or aliased, which
    stay at their values; a baseline parameter held leaves no ridge, and a
    baseline without a path here (the Exponential, any other family, a
    user's own distribution) is not judged."""
    dist = fitter.dist
    path = RIDGE_PATHS.get(baseline_kind(dist))
    k = int(fitter.k_dist)
    if path is None or any(i in held for i in range(k)) or not data.x_o.size:
        return None
    x_o = np.asarray(data.x_o, dtype=float)
    x_star = float(np.max(x_o))
    if (path.positive and not x_star > 0) or _dead_by_0(data):
        return None
    coef = np.array(params, dtype=float)[k:]
    free = [j for j in range(coef.size) if j + k not in held]
    start_at = float(dist.support[0])
    lifts = _lifts(data, x_star, path.reach, free, start_at)
    if lifts is None:
        return None
    rows = _limit_rows(data, x_star, path.H, lifts)
    if rows is None:
        return None
    positive, signed = _signs(data, x_star, start_at, lifts)
    start = _feasible(positive, signed, coef, free)
    if start is None:
        return None
    coef, level = _maximise(rows, signed, start, free)
    failures = float(np.sum(np.asarray(data.n_o)[x_o == x_star]))
    level += failures * float(np.log(path.hazard(x_star)))
    return Ridge(x_star, path, coef, level, failures, lifts)
