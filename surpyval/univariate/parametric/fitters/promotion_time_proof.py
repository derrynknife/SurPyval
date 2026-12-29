r"""Proof that a ``PromotionTime`` fit is the maximum, or that there is none,
on failures at known ages and units still running. (The theorems and their
proofs are in ``docs/proofs/counts.rst``, Theorems 21 to 25.)

The hazard is :math:`\theta f_0(x)`, so with :math:`v(x) = \log(\theta
f_0(x))` a unit adds ``v`` at its age, if it failed, less the integral
:math:`I` of :math:`e^v` over the ages it was watched (from its entry on, with
late entry). Where ``v`` is linear in some numbers ``t`` of the law, ``I`` is
convex in them and the log-likelihood concave
(:func:`promotion_coordinates`). With ``k`` for the constant:

- *Rayleigh*: :math:`v = k + \log x - q x^2`, :math:`q = 1 / (2\sigma^2)`;
- *Gamma*: :math:`v = k + p \log x - q x`, with ``p`` the shape (less 1, a
  term with no parameter) and ``q`` the rate;
- *LogNormal*: :math:`v = k + p \log x - q \log^2 x`, :math:`q = 1 /
  (2\sigma^2)`, :math:`p = \mu / \sigma^2` (less 1);
- *InverseGaussian*: :math:`v = k - p / x - q x - 1.5 \log x`, :math:`p =
  \lambda / 2`, :math:`q = \lambda / (2\mu^2)`.

The members are ``q > 0``, and ``p > 0`` for the Gamma and the
InverseGaussian, with any ``k``: a convex set. (These are the arguments for
the cure regressions, ``regression.distributional._concave``, for one
sample. A *Weibull* has such numbers at each shape ``a``,
:math:`v = k + a \log x - q x^a`, and the shapes are
covered as there: ``regression.distributional._one_shape``.)

**Whether there is a maximum** (:func:`edge_of`), for units watched from new.
At ``q = 0`` the law is no member: the hazard is a power of the age, that of a
Weibull (for the Rayleigh, of a Rayleigh), or for the InverseGaussian its own
with an infinite mean. ``theta`` or the mean has run off. Let ``t`` be the best
law with ``q = 0``. It has a slope of 0 in ``k`` and ``p``, and

.. math:: s = \sum_i n_i \int_0^{x_i} g(u) \, e^{v(u)} du
    - \sum_{\text{failed}} n_i \, g(x_i), \quad g = -\partial v / \partial q

in ``q``. A concave function is below its tangent plane at ``t``, so where
:math:`s \le 0` it is nowhere above its value there with :math:`q \ge 0`. It is
strictly concave (:math:`e^v` is, turned over, wherever ``v`` changes), so no
member reaches that value: there is no maximum.

Where :math:`s > 0` some member is above ``t``, and there is a maximum if the
log-likelihood falls to minus infinity along every direction in which ``t``
can run off. In a direction in which it does not, ``v`` changes by some
:math:`\delta v \le 0` at every age below the last (else :math:`I` outgrows
all), and by 0 at every failure. But ``q`` and, where it has to be above 0,
``p`` can only grow, so :math:`\delta v` is a strictly concave function of the
age or of its log, or a line in it: it is 0 at two ages and nowhere above only
if it is 0 throughout. (For the Rayleigh one failure is enough: 0 there, it is
above 0 before.) At the other edge, ``p = 0``, the integral from 0 is infinite.

For the *Weibull* the law at ``q = 0`` is a Weibull at each shape, and ``t`` is
the best of them. With :math:`s > 0` there is a maximum: the likelihood falls
to minus infinity as the shape runs off either way (``_one_shape``'s step 2),
and at each shape as above. With :math:`s \le 0` there can still be one at
another shape. That there is none takes a proof over all of them
(:func:`weibull_has_none`), some 40 ms, tried only then.

For the InverseGaussian ``g`` is the age, and for the others the integrals are
closed: under a hazard :math:`c a x^{a - 1}`, :math:`\int_0^x \log^2 u` is
:math:`c x^a (y^2 - 2 y / a + 2 / a^2)` with :math:`y = \log x`, and
:math:`\int_0^x u^m` is :math:`c a x^{a + m} / (a + m)`.

**What is not proven.** A LogLogistic, a BirnbaumSaunders, a GeneralizedGamma
and an ExpoWeibull: ``v`` is linear in nothing. Rows left censored or in an
interval: they add :math:`\log(1 - e^{-I})`, which rises with the convex
``I``. A fixed parameter: in these numbers it is no linear equation.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt
from autograd.scipy.special import gammaln
from scipy import special

import surpyval.utils.boxed_numpy as np
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .concave import _ENTRY, _WATCHED, Coordinates, family_of, kinds_of_data

_HALF_LOG_2PI = 0.5 * float(onp.log(2.0 * onp.pi))


def _rayleigh_to(p: Any) -> Any:
    sigma, theta = p
    return np.array([np.log(theta) - 2.0 * np.log(sigma), 0.5 / sigma**2])


def _rayleigh_back(t: Any) -> Any:
    k, q = t
    return np.array([(2.0 * q) ** -0.5, np.exp(k - np.log(2.0 * q))])


def _gamma_to(p: Any) -> Any:
    shape, rate, theta = p
    k = np.log(theta) + shape * np.log(rate) - gammaln(shape)
    return np.array([k, shape, rate])


def _gamma_back(t: Any) -> Any:
    k, shape, rate = t
    theta = np.exp(k - shape * np.log(rate) + gammaln(shape))
    return np.array([shape, rate, theta])


def _lognormal_to(p: Any) -> Any:
    mu, sigma, theta = p
    k = np.log(theta) - 0.5 * (mu / sigma) ** 2 - np.log(sigma)
    return np.array([k - _HALF_LOG_2PI, mu / sigma**2, 0.5 / sigma**2])


def _lognormal_back(t: Any) -> Any:
    k, p, q = t
    sigma = (2.0 * q) ** -0.5
    mu = p * sigma**2
    log_theta = k + 0.5 * (mu / sigma) ** 2 + np.log(sigma) + _HALF_LOG_2PI
    return np.array([mu, sigma, np.exp(log_theta)])


def _inverse_gaussian_to(p: Any) -> Any:
    mu, lam, theta = p
    k = np.log(theta) + 0.5 * np.log(lam) + lam / mu - _HALF_LOG_2PI
    return np.array([k, 0.5 * lam, 0.5 * lam / mu**2])


def _inverse_gaussian_back(t: Any) -> Any:
    k, p, q = t
    lam, mu = 2.0 * p, (p / q) ** 0.5
    log_theta = k - 0.5 * np.log(lam) - lam / mu + _HALF_LOG_2PI
    return np.array([mu, lam, np.exp(log_theta)])


#: By the class of F0: which numbers are above 0, and the ways to them from
#: the parameters (``theta`` last) and back
_LINEAR: "dict[str, tuple]" = {
    "Rayleigh_": ((1,), _rayleigh_to, _rayleigh_back),
    "Gamma_": ((1, 2), _gamma_to, _gamma_back),
    "LogNormal_": ((2,), _lognormal_to, _lognormal_back),
    "InverseGaussian_": (
        (1, 2),
        _inverse_gaussian_to,
        _inverse_gaussian_back,
    ),
}


def latency_of(dist: Any) -> Any:
    """The F0 of a ``PromotionTime``, or ``None`` for another
    distribution."""
    from surpyval.univariate.parametric.distributions.promotion_time import (
        PromotionTimeFitter,
    )

    return dist.latency if type(dist) is PromotionTimeFitter else None


def promotion_coordinates(dist: Any) -> "Coordinates | None":
    """The coordinates in which the log-likelihood of ``dist``, a
    ``PromotionTime``, is concave on failures and running units, with or
    without late entry; ``None`` where none are known.

    Examples
    --------
    >>> from surpyval import PromotionTime, Rayleigh
    >>> from surpyval.univariate.parametric.fitters import (
    ...     promotion_time_proof,
    ... )
    >>> law = PromotionTime(Rayleigh)
    >>> known = promotion_time_proof.promotion_coordinates(law)
    >>> known.back(known.to([2.0, 0.5])).round(12).tolist()
    [2.0, 0.5]
    """
    known = _LINEAR.get(family_of(latency_of(dist)))
    if known is None:
        return None
    positive, to, back = known
    return Coordinates(_WATCHED | _ENTRY, positive, to, back, {})


def weibull_shortfall(
    dist: Any, surv_data: Any, params: npt.ArrayLike
) -> "float | None":
    """How far a fit of a ``PromotionTime(Weibull)`` to failures and running
    units watched from new is below the maximum at most; ``None`` where that
    is not proven to be within ``PROVEN_WITHIN``."""
    problem = _shapes(dist, surv_data)
    if problem is None:
        return None
    # (at run time: the regressions import the distributions)
    from surpyval.univariate.regression.distributional._one_shape import (
        prove,
    )

    params = onp.asarray(params, dtype=float)
    if not onp.all(onp.isfinite(params) & (params > 0)):
        return None
    with onp.errstate(all="ignore"):
        ll = -float(dist._neg_ll_func(surv_data, *params, 0.0, 0.0, 1.0))
        found = prove(problem, float(params[1]), ll)
    gap = found.gap
    return gap if gap is not None and gap <= PROVEN_WITHIN else None


def _shapes(dist: Any, surv_data: Any) -> Any:
    """A Weibull's fit as a function of its shape, on failures and running
    units watched from new, or ``None``."""
    if family_of(latency_of(dist)) != "Weibull_":
        return None
    kinds = kinds_of_data(surv_data, dist.support)
    if not kinds <= _WATCHED or "exact" not in kinds:
        return None
    x = onp.concatenate([surv_data.x_o, surv_data.x_r]).astype(float)
    n = onp.concatenate([surv_data.n_o, surv_data.n_r]).astype(float)
    failed = onp.arange(x.size) < surv_data.x_o.size
    says = (n > 0) & (x > 0)
    return _problem(x[says], n[says], failed[says])


def _problem(x: npt.NDArray, n: npt.NDArray, failed: npt.NDArray) -> Any:
    from surpyval.univariate.regression.distributional._one_shape import (
        Problem,
    )

    return Problem(
        onp.log(x),
        n,
        failed,
        onp.ones((x.size, 1)),
        onp.zeros(x.size, dtype=int),
        False,
    )


def weibull_has_none(
    x: npt.NDArray, failed: npt.NDArray, n: npt.NDArray
) -> bool:
    """Whether a ``PromotionTime(Weibull)`` is proven to have no maximum on
    units watched from new to the ages ``x``: at every shape at which it could
    be, the likelihood is higher the closer the law is to a Weibull."""
    from surpyval.univariate.regression.distributional._one_shape import (
        no_maximum,
    )

    none = no_maximum(_problem(x, n, failed))
    return none is not None and bool(onp.all(none))


def has_an_edge(dist: Any, ages: npt.NDArray) -> bool:
    """Whether :func:`edge_of` reads a ``PromotionTime`` with failures at
    ``ages``: of a family it knows, at two ages (one, for a Rayleigh)."""
    family = family_of(latency_of(dist))
    if family not in {*_LINEAR, "Weibull_"} or not onp.all(onp.isfinite(ages)):
        return False
    return onp.unique(ages).size >= 1 + (family != "Rayleigh_")


class Edge(NamedTuple):
    """The best law with ``q = 0``, which no member is."""

    log_likelihood: float
    #: The slope in ``q``, over the size of its terms
    slope: float
    #: The law, in words
    what: str
    #: Its ``k`` and ``p`` (a Weibull's ``log c`` and shape), with the last
    #: age, the third, as the unit of age
    numbers: tuple[float, float, float]


def edge_of(
    dist: Any, x: npt.NDArray, failed: npt.NDArray, n: npt.NDArray
) -> "Edge | None":
    """The :class:`Edge` of a ``PromotionTime`` on units watched from new to
    the ages ``x``, of weights ``n``. A slope above 0 proves that there is a
    maximum, and one that is not that there is none, but for a Weibull
    (:func:`weibull_has_none`). ``None`` for a family with no such edge known,
    and for failures all at one age."""
    if not has_an_edge(dist, x[failed]):
        return None
    family = family_of(latency_of(dist))
    # In units of the last age
    unit = float(onp.max(x))
    u = x / unit
    y = onp.log(u)
    d = onp.where(failed, n, 0.0)
    r = float(onp.sum(d))
    if family == "InverseGaussian_":
        log_c, p, value = _levy(u, d, n)
        # the integral of u e^v, with v = log c - p / u - 1.5 log u
        inside = 2.0 * onp.sqrt(u) * _beyond(p / u)
        inside *= onp.exp(-p * (1.0 / u - 1.0))
        up, down = n * onp.exp(log_c) * inside, d * u
        numbers = log_c + p, p
        what = (
            "one whose F0 has an infinite mean (mu growing without bound, "
            f"lam = {2.0 * p * unit:.4g})"
        )
    else:
        a = 2.0 if family == "Rayleigh_" else _power(y, d, n)
        c = r / float(n @ onp.exp(a * y))
        value = r * float(onp.log(a * c)) + (a - 1.0) * float(d @ y) - r
        H = c * onp.exp(a * y)
        if family == "LogNormal_":
            g, mean = y**2, y**2 - 2.0 * y / a + 2.0 / a**2
        else:
            m = {"Rayleigh_": 2.0, "Weibull_": a}.get(family, 1.0)
            g, mean = u**m, a * u**m / (a + m)
        up, down = n * H * mean, d * g
        scale = unit * c ** (-1.0 / a)
        numbers = float(onp.log(c if family == "Weibull_" else a * c)), a
        what = (
            f"a Rayleigh with sigma = {scale / 2.0**0.5:.4g}"
            if family == "Rayleigh_"
            else f"a Weibull with alpha = {scale:.4g} and beta = {a:.4g}"
        )
        what += ", whose hazard has no ceiling (theta growing without bound)"
    terms = float(onp.sum(onp.abs(up)) + onp.sum(onp.abs(down)))
    slope = float(onp.sum(up) - onp.sum(down)) / terms
    value -= r * float(onp.log(unit))
    return Edge(value, slope, what, (*numbers, unit))


def member_above(
    dist: Any, surv_data: Any, edge: Edge
) -> "npt.NDArray | None":
    """A member more likely than the law at ``edge``, whose slope is above 0:
    that with ``q`` raised from 0 and the other numbers as they are, at the
    ``q`` where that is the most likely. ``None`` where none is found that
    doubles can tell from the law at the edge, or can hold: with a LogNormal
    ``theta`` is ``exp(p ** 2 / (4 q))`` and more, past 1e308 where the slope
    is below some 1e-4."""
    family = family_of(latency_of(dist))
    if family == "Weibull_":
        return _weibull_above(dist, surv_data, edge)
    k, p, unit = edge.numbers

    def member(q: float) -> npt.NDArray:
        """In the data's own unit of age."""
        t = [k, q] if family == "Rayleigh_" else [k, p, q]
        out = onp.array(_LINEAR[family][2](t), dtype=float)
        if family == "Gamma_":
            out[1] /= unit
        elif family == "LogNormal_":
            out[0] += onp.log(unit)
        else:
            out[:-1] *= unit
        return out

    def value(q: float) -> float:
        at = member(q)
        if not (onp.all(onp.isfinite(at)) and at[-1] > 0):
            return -onp.inf
        found = -float(dist._neg_ll_func(surv_data, *at, 0.0, 0.0, 1.0))
        return found if onp.isfinite(found) else -onp.inf

    with onp.errstate(all="ignore"):
        logs = onp.linspace(-20.0, 3.0, 47)
        for _ in range(4):
            values = [value(float(onp.exp(at))) for at in logs]
            i = int(onp.argmax(values))
            ends = logs[max(i - 1, 0)], logs[min(i + 1, logs.size - 1)]
            best, logs = float(logs[i]), onp.linspace(*ends, 9)
        if not values[i] > edge.log_likelihood:
            return None
        return member(float(onp.exp(best)))


def _weibull_above(
    dist: Any, surv_data: Any, edge: Edge
) -> "npt.NDArray | None":
    """The most likely Weibull F0 and ``theta``, by the profile over its
    shape."""
    from surpyval.univariate.regression.distributional._one_shape import (
        highest,
    )

    problem = _shapes(dist, surv_data)
    found = None if problem is None else highest(problem)
    if found is None:
        return None
    b = found[0]
    # (the log of theta times the rate, and the rate, with the largest age as
    # the unit)
    k, rate = problem.at_shapes([b]).at[0]
    if not rate > 0:
        return None
    log_alpha = problem.middle + problem.y.max() - onp.log(rate) / b
    out = onp.array([onp.exp(log_alpha), b, onp.exp(k) / rate])
    value = -float(dist._neg_ll_func(surv_data, *out, 0.0, 0.0, 1.0))
    return out if value > edge.log_likelihood else None


def _power(y: npt.NDArray, d: npt.NDArray, n: npt.NDArray) -> float:
    """The best ``a`` of the hazard ``c a x ** (a - 1)``, a Weibull's shape,
    for log ages ``y`` of at most 0."""
    r, sum_y = float(onp.sum(d)), float(d @ y)

    def slope(a: float) -> float:
        w = n * onp.exp(a * y)
        return r / a + sum_y - r * float(w @ y) / float(onp.sum(w))

    low = high = 1.0
    while slope(high) > 0:
        high *= 2.0
    while slope(low) <= 0:
        low *= 0.5
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        low, high = (middle, high) if slope(middle) > 0 else (low, middle)
    return low


def _levy(
    u: npt.NDArray, d: npt.NDArray, n: npt.NDArray
) -> "tuple[float, float, float]":
    """The best ``log c`` and ``p`` of the hazard ``c exp(-p / u) u ** -1.5``,
    for ages ``u`` of at most 1, and its log-likelihood. The integral to ``u``
    is ``c sqrt(pi / p) erfc(sqrt(p / u))``; each is taken over ``exp(-p)``,
    as they are all too small for a double where the ages are close
    together."""
    r = float(onp.sum(d))
    late, logs = float(d @ (1.0 / u - 1.0)), float(d @ onp.log(u))

    def total(p: float) -> tuple[float, float]:
        """The integrals over ``exp(-p)``, and those of ``1 / u`` times the
        hazard (by parts, half the first over ``p``, and the ends)."""
        rest = n * onp.exp(-p * (1.0 / u - 1.0))
        whole = float(rest @ special.erfcx(onp.sqrt(p / u)))
        whole *= float(onp.sqrt(onp.pi / p))
        return whole, 0.5 * whole / p + float(rest @ u**-0.5) / p

    def slope(p: float) -> float:
        whole, over_age = total(p)
        # (less 1 on both sides, which is all there is of them where the
        # ages are close together)
        return r * (over_age - whole) / whole - late

    low = high = 1.0
    while slope(high) > 0:
        high *= 2.0
    while slope(low) <= 0:
        low *= 0.5
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        low, high = (middle, high) if slope(middle) > 0 else (low, middle)
    # (log c is this and p, which the failures' own -p / u takes off again)
    log_c = float(onp.log(r / total(low)[0]))
    return log_c, low, r * log_c - low * late - 1.5 * logs - r


def _beyond(z2: npt.NDArray) -> npt.NDArray:
    """``1 - sqrt(pi) z erfcx(z)`` at ``z ** 2 = z2``."""
    far = z2 > 1e3
    v = onp.where(far, z2, 1e3)
    series = (0.5 - (0.75 - (1.875 - 6.5625 / v) / v) / v) / v
    z = onp.sqrt(z2)
    with onp.errstate(all="ignore"):
        near = 1.0 - onp.sqrt(onp.pi) * z * special.erfcx(z)
    return onp.where(far, series, near)
