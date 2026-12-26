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

1. Exact readings on one path, with the censored ones on the right side of it
   or on it: no maximum.
2. Else, with exact readings at two times or more, and none known only to be
   below a level at a time outside theirs, there is one. An exact reading adds
   at most ``log b - c b |log(y / alpha)|`` and a constant, for some ``c > 0``;
   the sum of ``|log(y / alpha)|`` is not near 0 for any path, so ``b``
   cannot run off to 0 or infinity, nor then ``alpha`` at two of the times,
   which keeps ``beta0`` and ``beta1`` in a closed set. In it ``alpha`` can
   go to 0 only at a time outside those of the exact readings, where a
   reading above a level makes the likelihood 0. One below a level does not:
   the best path may be one that is at 0 there, which is no law. Not known.
3. With readings at just two times, ``alpha`` can take any two values, and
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
    ``why`` ``"law"`` (the readings are on a path), ``"path"`` (it runs off)
    or ``"flat"`` (``b = 0`` is best); or ``(None, why)``.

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
    exact_Z, logs = _exact_phi(transform, x)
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
        return _alpha_exists(phi, x, c, (low, high, start, exact_Z, logs))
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


def _alpha_exists(
    phi: Array, x: Array, c: Array, given: tuple
) -> "tuple[bool | None, str]":
    """:func:`exists` where ``alpha`` follows the path."""
    low, high, _, exact_Z, logs = given
    exact = c == 0
    # the path in the reading itself, not its log. (What is on a path of
    # readings above 0 has alpha above 0 wherever there is a reading that
    # is exact, or that is above a level.)
    inside = exact | (c == 1)
    span = phi[inside] if inside.any() else phi
    within = (phi >= span.min()) & (phi <= span.max())
    rows = rows_of(
        low, high, phi[:, None], start=-np.inf, exact_Z=exact_Z, logs=logs
    )
    if exact.any() and np.all(within) and tightens(rows, Model(log=False)):
        return False, "law"
    if np.unique(x[exact]).size < 2:
        return None, "exact readings at fewer than two times"
    design = np.column_stack([np.ones(exact.sum()), phi[exact]])
    y = low[exact]
    off = y - design @ finite_lstsq(design, y, rcond=None)[0]
    if np.max(np.abs(off)) <= 1e-9 * np.max(np.abs(y)):
        return None, "readings nearly on a path"
    ends = phi[exact].min(), phi[exact].max()
    if np.any((c == -1) & ((phi < ends[0]) | (phi > ends[1]))):
        return None, "readings below a level outside the exact ones' times"
    return True, ""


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
