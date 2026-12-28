r"""Whether a destructive degradation model's likelihood has a highest point,
and the proof that a fit is it.

*A law with a location and a scale* (Normal, Logistic, Gumbel, GumbelLEV; for
a LogNormal ``y`` is the log of the reading). Each reading enters through ``z
= (y - beta0 - beta1 phi(t)) / sigma``, which is linear in ``b = 1 / sigma``,
``-beta0 / sigma`` and ``-beta1 / sigma``. An exact reading adds ``log b + log
g(z)`` and a censored one ``log G(z)`` or ``log(1 - G(z))``, and each of these
is concave where ``log g`` is, as it is for all five. So:

1. There is no maximum exactly where some direction of the three lowers no
   reading's probability and raises one: the readings lie on a path (and the
   censored ones on the right side of it); or the censored ones let the path
   run off; or, with no exact reading, ``b = 0`` is best. Found by a linear
   programme and confirmed in exact arithmetic
   (:mod:`surpyval.utils.no_maximum_proof`).
2. With readings at one time alone every ``beta0 + beta1 phi`` of the same
   value is as good. Where the readings have a best law, as one sample, a
   whole line of paths is best and no single one; else there is none, as in 1.
   So it is where the readings are all censored, at levels that lie on a path:
   every scale is as good.
3. Otherwise there is one maximum, and tangent planes around the fit prove
   it (:mod:`surpyval.utils.maximum_proof`).

*A Weibull or LogLogistic*, whose ``alpha``, not its log, is ``beta0 + beta1
phi(t)`` (above 0 at every time of the data). ``z = b log(y / alpha)`` is not
linear in anything that ``alpha`` is.

With an exact reading and two times or more (Theorem 26 of
``docs/proofs/degradation_joint.rst``):

1. The readings on one path, or on the right side of it, which may be at 0 at
   the first or the last time: no maximum (``"law"``).
2. The exact readings at one time, and the others on such sides that the path
   can turn about its value there and lower no reading's probability: none
   (``"turn"``).
3. Else there is one, but where every reading at the first or at the last time
   is known only to be below a level. The best path may then be at 0 there,
   which is no law. The likelihood on such a path is that of one sample, the
   readings over their distance from that end, and has one best value. The
   sign of its slope as the path is lifted off 0 says that there is a maximum
   (above 0; of a LogLogistic with a shape above 1), or, with three times,
   that there is none (below 0: ``"below"``). In between, and where the slope
   is not clearly either, it is not known.
4. With readings at just two times, ``alpha`` can take any two values, and
   ``(b, b log alpha_1, b log alpha_2)`` are coordinates as above: the proof
   is the same. With more times it is open whether there can be two peaks.

Any other law (a Gamma, whose rate would follow the path) is open.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_proof import prove as prove_concave
from surpyval.utils.no_maximum_proof import (
    Model,
    exactly,
    fractions_of,
    prove,
    rows_of,
    tightens,
)

Array = npt.NDArray


def _normal(z: Array) -> tuple:
    log_g = -0.5 * z**2 - 0.5 * np.log(2 * np.pi)
    return log_g, -z, -np.ones_like(z), log_ndtr(z), log_ndtr(-z)


def _logistic(z: Array) -> tuple:
    log_F, log_S = -np.logaddexp(0.0, -z), -np.logaddexp(0.0, z)
    F, S = np.exp(log_F), np.exp(log_S)
    return log_F + log_S, S - F, -2 * F * S, log_F, log_S


def _smallest(z: Array) -> tuple:
    e = np.exp(z)
    log_F = np.where(e > 0.5, np.log1p(-np.exp(-e)), np.log(-np.expm1(-e)))
    return z - e, 1.0 - e, -e, log_F, -e


class _Law(NamedTuple):
    #: ``log g``, its two derivatives, ``log G`` and ``log(1 - G)`` at ``z``.
    of: Callable[[Array], tuple]
    #: The link of readings that are all censored.
    link: str
    #: Whether ``y`` is the log of the reading.
    log: bool = False
    #: Whether the law is that of ``-y``.
    turned: bool = False
    #: Whether ``alpha`` itself follows the path, not its log.
    alpha: bool = False


_LAWS = {
    "Normal_": _Law(_normal, "probit"),
    "LogNormal_": _Law(_normal, "probit", log=True),
    "Logistic_": _Law(_logistic, "logit"),
    "Gumbel_": _Law(_smallest, "cloglog"),
    "GumbelLEV_": _Law(_smallest, "cloglog", turned=True),
    "Weibull_": _Law(_smallest, "cloglog", log=True, alpha=True),
    "LogLogistic_": _Law(_logistic, "logit", log=True, alpha=True),
}


#: Why a whole line, or curve, of parameters is best.
MANY = ("one time", "level")

#: The words of ``no_maximum_proof`` for the reasons given here.
_WORDS = {"covariates": "path"}


def law_of(dist: Any) -> "_Law | None":
    """What is known of the response distribution ``dist``."""
    return _LAWS.get(family_of(dist))


def _exact_phi(transform: str, x: Array) -> tuple:
    """``phi(x)`` in exact arithmetic, a column, and whether it is a log.
    (A square root is the double that the fit computes with.)"""
    phi = np.empty((len(x), 1), dtype=object)
    times = [exactly(v) for v in x.tolist()]
    if transform == "sqrt":
        return fractions_of(np.sqrt(x)[:, None]), None
    if transform == "reciprocal":
        times = [Fraction(1) / v for v in times]
    phi[:, 0] = times
    return phi, (True,) if transform == "log" else None


def exists(
    dist: Any, transform: str, phi: Array, x: Array, y: Array, c: Array
) -> "tuple[bool | None, str]":
    """Whether there is a maximum: ``(True, "")``; ``(True, why)`` where many
    are equally good, with ``why`` in :data:`MANY` (``"one time"``, or
    ``"level"``: every ``b`` is as good); ``(False, why)``, proven, with
    ``why`` ``"law"`` (the readings are on a path), ``"path"`` (it runs off),
    ``"flat"`` (``b = 0`` is best), ``"turn"`` or ``"below"`` (of a Weibull or
    a LogLogistic: the module's docstring); or ``(None, why)``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Normal
    >>> from surpyval.degradation._destructive_proof import exists
    >>> x, c = np.array([1.0, 2.0, 3.0]), np.zeros(3, dtype=int)
    >>> exists(Normal, "linear", x, x, np.array([5.0, 4.0, 3.0]), c)
    (False, 'law')
    >>> exists(Normal, "linear", x, x, np.array([5.0, 4.0, 3.5]), c)
    (True, '')
    """
    law = law_of(dist)
    if law is None:
        return None, "this law"
    if not np.all(np.isfinite(phi)):
        return None, "times too large or small to work with"
    low = np.where(c == -1, -np.inf, y)
    high = np.where(c == 1, np.inf, y)
    if law.turned:
        low, high = -high, -low
    start = 0.0 if law.log else -np.inf
    if np.unique(x).size < 2:
        # one sample, of a law with a free location and scale
        rows = rows_of(low, high, np.zeros((len(x), 0)), start=start)
        found = prove(rows, Model(log=law.log, concave=True, link=law.link))
        if found.why and found.why != "level":
            return False, _WORDS.get(found.why, found.why)
        if found.why or found.exists:
            return True, "one time"
        return None, "the exact arithmetic did not settle it"
    if law.alpha:
        return _alpha_exists(law, transform, (phi, x, y, c))
    exact_Z, logs = _exact_phi(transform, x)
    rows = rows_of(
        low, high, phi[:, None], start=start, exact_Z=exact_Z, logs=logs
    )
    found = prove(rows, Model(log=law.log, concave=True, link=law.link))
    if found.why == "level":
        return True, "level"
    if found.why:
        return False, _WORDS.get(found.why, found.why)
    if found.exists:
        return True, ""
    return None, "the exact arithmetic did not settle it"


#: How far from 0 a number that decides is to be, as a part of the sizes that
#: went into it: far above their rounding.
_MARGIN = 1e-6
_NEAR = 1e-9


def _alpha_exists(
    law: _Law, transform: str, given: tuple
) -> "tuple[bool | None, str]":
    """:func:`exists` where ``alpha`` follows the path, with readings at two
    times or more."""
    phi, x, y, c = given
    exact = c == 0
    if not exact.any():
        return None, "no exact reading"
    more = [int(np.argmin(phi)), int(np.argmax(phi))]
    times = np.unique(phi)
    apart = np.min(np.diff(times), initial=np.inf) > _MARGIN * abs(times).max()
    # (exact arithmetic is slow, and only asked where it may find a path)
    off = apart and _on_no_path(phi, y, c)
    if not off and _on_a_path(transform, given, more):
        return False, "law"
    at = phi[exact]
    if at.min() == at.max():
        # (up on the side of the readings above a level, and down on the
        # other)
        side = np.sign(phi - at[0]) * c
        if np.all(side >= 0) or np.all(side <= 0):
            return False, "turn"
    if not apart:
        return None, "times too near each other to work with"
    if not off:
        return None, "readings nearly on a path"
    ends = [e for e in more if np.all(c[phi == phi[e]] == -1)]
    if not ends:
        return True, ""
    return _open_ends(law, phi, y, c, phi[ends])


def _on_a_path(transform: str, given: tuple, ends: list) -> bool:
    """Whether a line goes through every exact reading, has the others on
    their sides, and is not below 0 at the first and the last time (the rows
    ``ends``), in exact arithmetic: the path in the reading itself, not its
    log."""
    phi, x, y, c = given
    exact_Z, logs = _exact_phi(transform, x)
    rows = rows_of(
        np.r_[np.where(c == -1, -np.inf, y), 0.0, 0.0],
        np.r_[np.where(c == 1, np.inf, y), np.inf, np.inf],
        np.r_[phi, phi[ends]][:, None],
        start=-np.inf,
        exact_Z=np.vstack([exact_Z, exact_Z[ends]]),
        logs=logs,
    )
    return tightens(rows, Model(log=False))


def _on_no_path(phi: Array, y: Array, c: Array) -> bool:
    """Whether surely no line, above 0 or at 0 at the first or last time,
    goes through every exact reading and has the others on their sides."""
    exact, span = c == 0, np.ptp(phi)
    at, values = phi[exact], y[exact]
    ends = np.array([phi.min(), phi.max()])
    # (what the line is to be at least, and at most)
    where = np.r_[phi[c == 1], ends, phi[c == -1]]
    bound = np.r_[y[c == 1], 0.0, 0.0, y[c == -1]]
    sign = np.r_[np.ones((c == 1).sum() + 2), -np.ones((c == -1).sum())]
    if at.min() == at.max():
        if np.any(values != values[0]):
            return True
        # the slopes that suit each of the others
        off = where - at[0]
        here = off == 0
        if np.any(sign[here] * (bound[here] - values[0]) > 0):
            return True
        slope = (bound[~here] - values[0]) / off[~here]
        least = sign[~here] * off[~here] > 0
        low = np.max(slope[least], initial=-np.inf)
        high = np.min(slope[~least], initial=np.inf)
        return bool(low - high > _NEAR * np.max(np.abs(slope)))
    centre = float(np.mean(at))
    # (over the span: beside times of 1e16 a column of ones is rounding)
    design = np.column_stack([np.ones(at.size), (at - centre) / span])
    line = finite_lstsq(design, values, rcond=None)[0]
    size = np.max(np.abs(values))
    if np.max(np.abs(values - design @ line)) > _NEAR * size:
        return True
    far = size * (1.0 + span / np.ptp(at))
    short = sign * (bound - line[0] - line[1] * (where - centre) / span)
    return bool(np.max(short) > _NEAR * far)


def _open_ends(
    law: _Law, phi: Array, y: Array, c: Array, ends: Array
) -> "tuple[bool | None, str]":
    """:func:`exists` where every reading at each of the times ``ends``, the
    first or the last, is known only to be below a level."""
    found = [_lifted(law, phi, y, c, e) for e in ends]
    known = [f for f in found if f is not None]
    three = np.unique(phi).size == 3
    if three and any(slope < -_MARGIN for _, _, slope in known):
        return False, "below"
    if len(known) == len(found):
        best = max(value for value, _, _ in known)
        # (of two ends that rounding cannot tell apart, both are to rise)
        top = [f for f in known if f[0] >= best - _MARGIN * (1 + abs(best))]
        if all(
            slope > _MARGIN and (law.link != "logit" or b > 1 + _MARGIN)
            for _, b, slope in top
        ):
            return True, ""
    return None, (
        "every reading at the first or the last time is below a level, and "
        "a path that is at 0 there may be better than any above it"
    )


def _lifted(
    law: _Law, phi: Array, y: Array, c: Array, end: float
) -> "tuple[float, float, float] | None":
    """The best log-likelihood of a path that is at 0 at ``end``, its ``b``,
    and the slope of the log-likelihood as the path is lifted there, as a
    part of the sizes that it is a sum of. ``None`` where the search for the
    best, of a concave function of two numbers, did not settle."""
    kept = phi != end
    away, exact, right = abs(phi[kept] - end), c[kept] == 0, c[kept] == 1
    u = np.log(y[kept]) - np.log(away)
    n, centre = float(exact.sum()), float(np.mean(u[exact]))
    X = np.column_stack([np.ones(u.size), u - centre])

    def parts(t: Array) -> tuple:
        z = X @ t
        log_g, d1, d2, log_F, log_S = law.of(z)
        h, r = np.exp(log_g - log_S), np.exp(log_g - log_F)
        one = np.where(exact, d1, np.where(right, -h, r))
        two = np.where(exact, d2, np.where(right, -h * (d1 + h), r * (d1 - r)))
        ll = np.where(exact, log_g, np.where(right, log_S, log_F))
        return float(ll.sum() + n * np.log(t[1])), one, two

    spread = float(np.std(u[exact]))
    t = np.array([0.0, 1.0 / spread if spread > 0 else 1.0])
    with np.errstate(all="ignore"):
        value, one, two = parts(t)
        for _ in range(200):
            slope = X.T @ one + np.array([0.0, n / t[1]])
            H = -(X.T * two) @ X
            H[1, 1] += n / t[1] ** 2
            size = np.sqrt(np.diag(H))
            if not np.all(np.isfinite(H)) or not np.all(size > 0):
                return None
            scaled = H / np.outer(size, size)
            if np.linalg.det(scaled) <= _NEAR:
                return None
            step = np.linalg.solve(scaled, slope / size) / size
            gain = float(slope @ step)
            if gain < 1e-20 * (1.0 + n):
                break
            part = 1.0
            while part > 1e-12:
                new = t + part * step
                if new[1] > 0:
                    at = parts(new)
                    if at[0] >= value + 0.1 * part * gain:
                        break
                    if gain < 1e-12 * (1 + abs(value)) and np.isfinite(at[0]):
                        break  # (the gain is below the rounding of a value)
                part /= 2
            else:
                return None
            t, (value, one, two) = new, at
        else:
            return None
    each = -one / away
    total = float(np.sum(np.abs(each)))
    if not total > 0:
        return None
    # (per unit of log y, which is per unit of log u: no term of ``away``)
    return value, float(t[1]), float(np.sum(each)) / total


def verify(
    dist: Any, phi: Array, y: Array, c: Array, params: Array
) -> "tuple[Array, float] | None":
    """The proof that ``params``, ``(beta0, beta1, log sigma)``, is the
    maximum: the parameters it is of, those or the end of Newton's method
    from there, and the most that the log-likelihood can be above them
    anywhere (at most 1e-6); ``None`` where there is none."""
    law = law_of(dist)
    if law is None:
        return None
    times = np.unique(phi)
    if law.alpha and times.size != 2:
        return None
    value = np.log(y) if law.log else np.asarray(y, dtype=float)
    centre = float(np.mean(phi))
    if law.alpha:
        # one coordinate for each time's log alpha
        columns = [phi == times[0], phi == times[1], value]
    else:
        columns = [np.ones(len(y)), phi - centre, value]
    X = np.column_stack([np.asarray(v, dtype=float) for v in columns])
    exact, right = c == 0, c == 1
    sign = -1.0 if law.turned else 1.0
    n = float(exact.sum())

    def parts(t: Array) -> tuple:
        z = X @ t
        log_g, d1, d2, log_F, log_S = law.of(sign * z)
        if law.turned:
            log_F, log_S = log_S, log_F
        d1 = sign * d1
        h, r = np.exp(log_g - log_S), np.exp(log_g - log_F)
        one = np.where(exact, d1, np.where(right, -h, r))
        two = np.where(exact, d2, np.where(right, -h * (d1 + h), r * (d1 - r)))
        ll = np.where(exact, log_g, np.where(right, log_S, log_F))
        return ll, one, two

    def fun(t: Array) -> "tuple[float, Array]":
        ll, one, _ = parts(t)
        slope = X.T @ one
        slope[2] += n / t[2]
        return float(ll.sum() + n * np.log(t[2])), slope

    def information(t: Array) -> Array:
        H = -(X.T * parts(t)[2]) @ X
        H[2, 2] += n / t[2] ** 2
        return H

    beta0, beta1, log_sigma = np.asarray(params, dtype=float)
    if law.alpha:
        # (the scale is the shape b itself)
        b = np.exp(log_sigma)
        alpha = beta0 + beta1 * times
        if not np.all(alpha > 0):
            return None
        at = np.r_[-b * np.log(alpha), b]
    else:
        b = np.exp(-log_sigma)
        at = np.array([-b * (beta0 + beta1 * centre), -b * beta1, b])
    found = prove_concave(fun, information, at, lambda t: bool(t[2] > 0))
    if not found.holds or found.short_by is None:
        return None
    if not found.moved:
        return np.asarray(params, dtype=float), found.short_by
    a0, a1, b = found.at
    if law.alpha:
        one, two = np.exp(-a0 / b), np.exp(-a1 / b)
        slope = (two - one) / (times[1] - times[0])
        out = np.array([one - slope * times[0], slope, np.log(b)])
    else:
        out = np.array([-(a0 - a1 * centre) / b, -a1 / b, -np.log(b)])
    return out, found.short_by
