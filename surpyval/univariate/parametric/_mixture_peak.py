r"""Proof that there is a peak of a mixture's likelihood beside its fit, and
that the mixture is more likely than its family's best single law.

A mixture of a family whose members can gather at one time has a likelihood
without an upper limit where a failure is exact
(:mod:`.fitters.no_ceiling`), so its fit can only be a local maximum.
That the search stopped at a slope next to
0 does not show that there is one. This does, for mixtures of Weibulls,
LogNormals, LogLogistics, Normals, Logistics and both Gumbels, on exact
failures, units still running and units found failed by an age.

A peak beside the fit
---------------------
The coordinates are the logs ``e_k`` of the parts' weights (up to a constant)
and ``a_k`` and ``b_k`` of ``z = a + b y``, ``y`` the age or its log. In
standard errors ``x`` from the fit, those of the second derivative there, the
slope of the log-likelihood is its slope at the fit, less ``x``, plus what the
second derivative changes by on the way: at most ``K |x|^2 / 2`` for a bound
``K`` on the third derivative along any direction of length 1. On a circle of a
radius ``r`` of ten times the slope at the fit, where ``K r / 2 <= 0.4``, it so
points inwards all round, and is zero somewhere inside (Brouwer). The
log-likelihood curves down there by ``1 - K r`` or more in every direction. So
that point is a peak, the only one inside, and the fit is below it by no more
than the slope's square over ``2 (1 - K r)``.

The bound ``K``
---------------
A row adds ``log sum exp h_k``, ``h_k = e_k + log f_k``, less ``log sum exp
e_k``. Along a direction the third derivative of such a sum is, for the
chances ``p_k`` of the parts,

    ``E h''' + 3 cov(h', h'') + E (h' - E h')^3``,

at most ``E C + 3 (E AB + E A E B) + 8 E A^3`` in size for bounds ``A``, ``B``
and ``C`` on the first three derivatives of the ``h_k``. Those come from how
far ``z``, ``log b`` and ``e_k`` move with a step of length 1, and from bounds
on the derivatives of ``log g`` and ``log G`` over the ``z`` that the circle
reaches.
The ``p_k`` in it are at most ``exp(2 r A)`` times those at the fit, ``A`` the
largest there is, and that is asked to be small.

The derivatives of a row's log chance in ``z``, for its bounds (``_bounds``):

*Failures.* ``log g`` has the second and third derivatives -1 and 0 for the
normal law; ``-e^z`` twice for the smallest extreme value law; and for the
logistic one, whose ``log g = log G + log S``, twice those of ``log G``. With
``G`` in ``(0, 1)`` these are ``-G (1 - G)``, at most 1/4, and ``-G (1 - G) (1
- 2 G)``, at most ``sqrt(3) / 18``.

*Rows of the normal law's* ``log G``. Let ``l = g / G`` and ``w = z + l``. For
a normal ``Z`` the mean of ``Y = z - Z`` given ``Y > 0`` is ``w > 0`` and its
variance ``V = 1 - l w``. So ``w' = V > 0``, the second derivative is ``-l w``,
between -1 and 0, and the third is ``T = w p - l V`` for ``p = l w < 1``. The
mean of what is left of ``Y`` past an age falls with the age, as its density is
log-concave, so ``E Y^2 <= 2 w^2`` and ``V <= w^2``. Hence ``|T| <= w p <= w``,
at most ``sqrt(2 / pi)`` for ``z <= 0``. For ``z > 0``, ``T = l (z^2 - 1) + 3 z
l^2 + 2 l^3`` with ``l <= 2 g(z)``: ``l z^2 <= 0.59``, ``3 z l^2 <= 0.82`` and
``l (2 l^2 - 1) <= 0.22``, and ``T >= -l >= -0.8``. So ``|T| < 5/3``.

*Rows of the smallest extreme value law's* ``log G = log(1 - exp(-t))``, ``t =
e^z``. Its first derivative is ``h = t / (e^t - 1)``, and ``1 - t / 2 <= h <= 1
- t / 2 + t^2 / 12``. With ``s = t + h - 1``, between ``t / 2`` and ``t / 2 +
t^2 / 12``, the second is ``-h s``. It is at most 1/2 in size, as ``(t / 2 +
t^2 / 12) / (1 + t / 2 + t^2 / 6 + t^3 / 24) <= 1/2`` comes to ``6 <= 12 / t +
t^2 / 2``, whose right side is above 7. The third is ``h (s (s + h) - t)``. As
``s + h >= 1`` it is at least ``-t h / 2 > -0.4``. As ``h <= 2 / (2 + t)``, ``s
(s + h) - t`` is at most ``t (t^3 + t^2 - t - 2) / (t + 2)^2``, so the third is
below 1 if ``t^4 + t^3 <= (t + 2)^2 (1 + t / 2 + t^2 / 6 + t^3 / 24 + t^4 /
120)``. Of the right side less the left all terms are above 0 but ``-0.6334
t^4``, and ``t^3 / 3 + 0.075 t^5 >= 0.316 t^4`` and ``11 t^2 / 3 + t^6 / 120 >=
0.349 t^4``. So it is.

Rounding is allowed for as in :mod:`.fitters.one_peak`.

Better than one law
-------------------
The best single law's likelihood is known to within its own proof
(:mod:`.fitters.concave`), so a mixture above that by more is better than every
one (:func:`better_than_one_law`). It has to be by 1e-6 more, and by more than
the two sums can be off by rounding: two equal parts are the one law itself.

Open: whether the peak is the highest of those with no part shrunk onto a
failure, of which there are often several; and which data have none.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    inverse_root,
    not_below_rounding,
)
from surpyval.utils.theorems import is_read

from .fitters.concave import family_of, kinds_of_data
from .fitters.share_proof import _FAMILIES, _LAWS

_Array = npt.NDArray

_ROUNDING = 64.0 * float(np.finfo(float).eps)
#: The most Newton steps from the fit
_STEPS = 30
#: The one-parameter ones are proven another way (:mod:`._mixture_proof`)
_PLACED = frozenset(_FAMILIES) - {"Exponential_", "Rayleigh_"}


class _Rows(NamedTuple):
    law: str
    y: _Array
    n: _Array
    #: 0 a failure, 1 a unit still running, -1 one found failed
    kind: _Array
    to: Any
    back: Any


def _rows_of(dist: Any, data: Any) -> "_Rows | None":
    family = family_of(dist)
    if family not in _PLACED:
        return None
    if kinds_of_data(data, dist.support) - {"exact", "right", "left"}:
        return None
    law, of_log, to, back = _FAMILIES[family]
    ages = [np.asarray(v, float) for v in (data.x_o, data.x_r, data.x_l)]
    y, n = np.concatenate(ages), [data.n_o, data.n_r, data.n_l]
    kind = np.repeat([0, 1, -1], [v.size for v in ages])
    counts = np.concatenate(n).astype(float)
    if of_log:
        # (a unit running at age 0 says nothing)
        says = ~((kind == 1) & (y <= 0))
        y, counts, kind = y[says], counts[says], kind[says]
        if np.any(y <= 0):
            return None
        y = np.log(y)
    return _Rows(law, y, counts, kind, to, back)


def _derivatives(
    law: str, kind: _Array, z: _Array
) -> "tuple[_Array, _Array, _Array]":
    """The log of the chance of each row (its density, less ``log b``) and
    its first two derivatives in ``z``."""
    g, mirror = _LAWS[law], _LAWS[_LAWS[law].mirror]
    out = np.empty((3, *z.shape))
    exact, running, by = (kind == k for k in (0, 1, -1))
    v = z[..., exact]
    out[0][..., exact] = g.log_g(v)
    out[1][..., exact], out[2][..., exact] = g.rho(v), -g.kappa(v, v)[0]
    v = -z[..., running]
    h = mirror.hazard(v)
    out[0][..., running], out[1][..., running] = mirror.log_G(v), -h
    out[2][..., running] = -h * mirror.excess(v)
    v = z[..., by]
    h = g.hazard(v)
    out[0][..., by], out[1][..., by] = g.log_G(v), h
    out[2][..., by] = -h * g.excess(v)
    return out[0], out[1], out[2]


def _bounds(
    law: str, kind: _Array, low: _Array, high: _Array
) -> "tuple[_Array, _Array, _Array]":
    """The most that the first three derivatives in ``z`` of a row's log are
    in size between ``low`` and ``high``."""
    first = np.maximum(
        *(np.abs(_derivatives(law, kind, z)[1]) for z in (low, high))
    )
    exact = kind == 0
    if law == "normal":
        return first, np.ones_like(low), np.where(exact, 0.0, 5.0 / 3.0)
    if law == "logistic":
        # (sqrt(3) / 18 is 0.0962)
        return (
            first,
            np.where(exact, 0.5, 0.25) * np.ones_like(low),
            np.where(exact, 0.2, 0.1) * np.ones_like(low),
        )
    # The extreme value laws, or their mirror images
    up = np.exp(high) if law == "smallest" else np.exp(-low)
    other = kind == (-1 if law == "smallest" else 1)
    return first, np.where(other, 0.5, up), np.where(other, 1.0, up)


class Peak(NamedTuple):
    """A peak of a mixture's likelihood."""

    #: A point beside it, the weights and the parameters
    w: _Array
    params: _Array
    #: The most that the log-likelihood there is below the peak
    short_by: float
    #: The most that the peak is away, in standard errors
    within: float


def peak_beside(
    dist: Any, data: Any, w: npt.ArrayLike, params: npt.ArrayLike
) -> "Peak | None":
    """A mixture of ``dist`` that is proven to be next to a peak of the
    likelihood on ``data``: the one given, by its weights and its parts'
    parameters, or where Newton's method leads from it. ``None`` where that is
    not shown.

    Examples
    --------
    >>> from surpyval import MixtureModel, Weibull
    >>> from surpyval.univariate.parametric._mixture_peak import peak_beside
    >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
    >>> model = MixtureModel.fit(x, dist=Weibull, m=2)
    >>> peak = peak_beside(Weibull, model.data, model.w, model.params)
    >>> peak.short_by < 1e-6, peak.within < 1e-4
    (True, True)
    """
    rows = _rows_of(dist, data)
    w = np.asarray(w, dtype=float)
    given = np.asarray(params, dtype=float)
    if rows is None or not (np.all(w > 0) and np.all(np.isfinite(given))):
        return None
    with np.errstate(all="ignore"):
        places = np.array([rows.to(*(float(v) for v in p)) for p in given])
        t = np.concatenate([np.log(w), places[:, 0], places[:, 1]])
        found: "tuple[float, float] | None" = None
        for step in range(_STEPS + 1):
            found, newton = _short_by(rows, t, w.size)
            if found is not None and found[0] <= PROVEN_WITHIN:
                break
            if newton is None or step == _STEPS:
                return None
            # (not past b = 0)
            b = t[-w.size :]
            down = np.max(-newton[-w.size :] / b)
            t = t + newton * min(1.0, 0.5 / down if down > 0 else 1.0)
    if step:
        m = w.size
        w = np.exp(t[:m] - logsumexp(t[:m]))
        given = np.array(
            [rows.back(*p) for p in zip(t[m : 2 * m], t[2 * m :])]
        )
    if found is None:
        return None
    short_by, within = found
    return Peak(np.asarray(w, dtype=float), given, short_by, within)


def _at(rows: _Rows, t: _Array, m: int) -> tuple:
    """At ``t``: each part's ``z``, its log chance of each row and the first
    two derivatives of that in ``z``, the chances of the parts for each row,
    their weights, the slope of the log-likelihood and minus its second
    derivative, with the first ``e`` held."""
    e, a, b = t[:m], t[m : 2 * m], t[2 * m :]
    n, y, N = rows.n, rows.y, float(np.sum(rows.n))
    exact = (rows.kind == 0).astype(float)
    z = a[:, None] + b[:, None] * y
    log, first, second = _derivatives(rows.law, rows.kind, z)
    h = e[:, None] + log + exact * np.log(b)[:, None]
    p = np.exp(h - logsumexp(h, axis=0))
    w = np.exp(e - logsumexp(e))
    # Each row's slopes in its part's e, a and b
    U = np.stack([np.ones_like(z), first, first * y + exact / b[:, None]])
    P = (p * U).reshape(3 * m, -1)
    ones = np.concatenate([w, np.zeros(2 * m)])
    slope = P @ n - N * ones
    H = -(P * n) @ P.T
    for i in range(3):
        for j in range(3):
            own = U[i] * U[j]
            if i and j:
                own = own + second * (y if i == 2 else 1.0) * (
                    y if j == 2 else 1.0
                )
            if i == j == 2:
                own = own - exact / b[:, None] ** 2
            at = np.arange(m)
            H[i * m + at, j * m + at] += (p * own) @ n
    H[:m, :m] -= N * (np.diag(w) - np.outer(w, w))
    # (adding to every e changes nothing: the first is held)
    free = np.arange(1, 3 * m)
    return z, h, first, second, p, w, slope, -H[np.ix_(free, free)]


def _short_by(
    rows: _Rows, t: _Array, m: int
) -> "tuple[tuple[float, float] | None, _Array | None]":
    """How far the log-likelihood at ``t``, the ``e``, ``a`` and ``b`` of the
    ``m`` parts, is below a peak at most, and how far from it in standard
    errors, or ``None`` where no peak is shown; and the Newton step."""
    a, b = t[m : 2 * m], t[2 * m :]
    if not (np.all(np.isfinite(t)) and np.all(b > 0)):
        return None, None
    n, y, N = rows.n, rows.y, float(np.sum(rows.n))
    exact = (rows.kind == 0).astype(float)
    z, h, first, second, p, w, slope, minus = _at(rows, t, m)
    free = np.arange(1, 3 * m)
    S = inverse_root(minus)
    if S is None:
        return None, None
    s = S.T @ slope[free]
    newton = np.zeros(3 * m)
    newton[free] = S @ s
    # How far e, z and log b move with a step of length 1
    whole = np.zeros((3 * m, S.shape[1]))
    whole[free] = S
    of_e = np.linalg.norm(whole[:m], axis=1)[:, None]
    move = whole[m : 2 * m, None] + whole[2 * m :, None] * y[:, None]
    of_z = np.linalg.norm(move, axis=2)
    of_b = np.linalg.norm(whole[2 * m :], axis=1)[:, None] / b[:, None]
    A = of_e + np.abs(first) * of_z + exact * of_b
    # The rounding of z is that of its two terms
    off = 1.0 + np.abs(a)[:, None] + np.abs(b[:, None] * y) + np.abs(h)
    care = off * (1.0 + np.abs(second) / (1.0 + np.abs(first)))
    lost = _ROUNDING * float((np.sum(p * A * care, axis=0) + np.max(of_e)) @ n)
    curve = A**2 + np.abs(second) * of_z**2 + exact * of_b**2
    blurred = _ROUNDING * float(
        (np.sum(p * curve * care, axis=0) + np.max(of_e) ** 2) @ n
    )
    blurred += float(np.linalg.norm(S.T @ minus @ S - np.eye(len(free))))
    short = float(np.linalg.norm(s)) + lost
    radius = 10.0 * short
    # On the circle, with b down by a tenth at most
    if not radius * float(np.max(of_b)) < 0.1:
        return None, newton
    reach = radius * of_z
    one, two, three = _bounds(rows.law, rows.kind, z - reach, z + reach)
    of_b = of_b / 0.9
    A = of_e + one * of_z + exact * of_b
    B = two * of_z**2 + exact * of_b**2
    C = three * of_z**3 + 2.0 * exact * of_b**3
    # (parts with no chance to speak of are let be: their p at most 1e-300)
    grows = radius * float(np.max(np.where(p > 0, A, 0.0)))
    if not (grows < 0.5 and np.all(p >= 0)):
        return None, newton
    p = np.minimum(p * np.exp(2.0 * grows), 1.0)
    mean_A, mean_B = np.sum(p * A, axis=0), np.sum(p * B, axis=0)
    bend = np.sum(p * (C + 3.0 * A * B + 8.0 * A**3), axis=0)
    K = float((bend + 3.0 * mean_A * mean_B) @ n)
    K += N * 8.0 * float(np.sum(w * np.exp(2.0 * grows) * of_e[:, 0] ** 3))
    if not short + blurred * radius + 0.5 * K * radius**2 <= 0.5 * radius:
        return None, newton
    least = 1.0 - blurred - K * radius
    if not least > 0:
        return None, newton
    gap = not_below_rounding(0.5 * short**2 / least, N)
    return (gap, radius), newton


def better_than_one_law(dist: Any, data: Any, neg_ll: float) -> "bool | None":
    """Whether a mixture with ``neg_ll`` is proven to be more likely on
    ``data`` than every member of ``dist`` alone; ``None`` where the best
    member is not proven to be that.

    Examples
    --------
    >>> from surpyval import MixtureModel, Weibull
    >>> from surpyval.univariate.parametric._mixture_peak import (
    ...     better_than_one_law,
    ... )
    >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
    >>> model = MixtureModel.fit(x, dist=Weibull, m=2)
    >>> better_than_one_law(Weibull, model.data, model.neg_ll())
    True
    """
    one = dist.fit(data)
    if one.maximum != "verified" or one.maximum_gap is None:
        return None
    alone = float(one.neg_ll())
    # (sums of as many logs as there are units, each good to some 1e-15)
    size = float(np.sum(data.n)) + abs(neg_ll) + abs(alone)
    margin = PROVEN_WITHIN + 1e-12 * size
    return bool(alone - neg_ll > one.maximum_gap + margin)


def check_mixture(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a mixture: whether there is a peak beside the
    fit, and whether it is better than its family's best single law.

    Examples
    --------
    >>> from surpyval import MixtureModel, Weibull
    >>> x = [1, 2, 3, 4, 5, 6, 6, 7, 8, 10, 13, 15, 16, 17, 17, 18, 19]
    >>> check = MixtureModel.fit(x, dist=Weibull, m=2).maximum_check()
    >>> check.status, check.maximum_exists, check.distance < 1e-3
    ('peak', False, True)
    """
    dist, data = model.dist, model.data
    if family_of(dist) not in _PLACED:
        return MaximumCheck.not_known(
            "a mixture of an Exponential, Rayleigh, Geometric or Poisson is "
            "proven when it is fitted, and only where no further part would "
            "make it more likely; of other families than the Weibull, "
            "LogNormal, LogLogistic, Normal, Logistic, Gumbel and GumbelLEV "
            "nothing is known"
        )
    peak = peak_beside(dist, data, model.w, model.params)
    if peak is None or peak.short_by > PROVEN_WITHIN:
        return MaximumCheck.not_known(
            "no peak is shown beside the fit: the proof is for failures, "
            "units still running and units found failed by an age, without "
            "windows, and for parts that the data tell apart"
        )
    why = (
        "bounds on how fast the slope can change show one beside the fit "
        "(rounding is allowed for by an estimate)"
    )
    if better_than_one_law(dist, data, float(model.neg_ll())):
        why += f", which is more likely than any single {dist.name}"
    found = MaximumCheck.peak(peak.within + _moved(model, peak), why)
    by = "proofs/offsets_mixtures: Theorem 16"
    # (one that nobody has read yet is not given as a reason)
    return replace(found, theorem=by) if is_read(by) else found


def _moved(model: Any, peak: Peak) -> float:
    """How far Newton's method went from the fit to the point that the peak
    is beside, in standard errors: 0, as a rule."""
    rows = _rows_of(model.dist, model.data)
    given = np.asarray(model.params, dtype=float)
    if rows is None or np.array_equal(peak.params, given):
        return 0.0
    m = len(peak.w)

    def at(w: Any, params: Any) -> _Array:
        places = np.array([rows.to(*(float(v) for v in p)) for p in params])
        return np.concatenate([np.log(w), places[:, 0], places[:, 1]])

    off = at(np.asarray(model.w), given) - at(peak.w, peak.params)
    off = off - np.repeat([off[0], 0.0], [m, 2 * m])
    H = _at(rows, at(peak.w, peak.params), m)[-1]
    return float(np.sqrt(max(float(off[1:] @ H @ off[1:]), 0.0)))
