"""The models whose log-likelihood is concave, on which data and in which
coordinates, for the proof that a fit is the maximum
(:mod:`surpyval.utils.maximum_proof`).

A model that is not listed here is not known to be concave, and is not
proven: a fit of it is only checked where it stopped. (Normal and LogNormal
fits to failures and running units with late starts are proven another way,
by :mod:`~surpyval.univariate.parametric.fitters.one_peak`.)

Why each is concave
-------------------
Write a row as the range in which its failure time is known to lie. Two
facts carry most of it. If the log of a density is concave, so is the log
of the probability of a range in its two ends taken together, one of them
infinite included (Prekopa 1973). And a concave function keeps that on a
line, or any flat, through its coordinates, which is what holding a
parameter at a value is, where it is a linear equation in them.

- *Weibull, LogLogistic, LogNormal, Normal, Logistic and both Gumbels, any
  censoring*: with ``z = a + b y``, ``y`` the time or its log and ``b``
  above 0, an exact failure adds ``log b + log g(z)`` and any other row the
  log of a range's probability, with ``g`` the normal, logistic or extreme
  value density. DiscreteWeibull and Geometric are ranges of a Weibull and
  an Exponential.
- *Weibull, Gumbel and Gompertz, failures and suspensions, with late
  entry*: the log hazard is ``a + b v``, ``v`` the log of the time or the
  time, and a row adds it, if it failed, less the integral of its
  exponential over the time it was watched.
- *Exponential and Rayleigh, any censoring and window*: in the rate, the
  second derivative of a row is the variance of the law inside the row's
  range less that inside its window, which is the wider.
- *Normal and LogNormal, exact failures in windows, Gamma and Beta, exact
  failures*: exponential families in their natural parameters.
- *BirnbaumSaunders, any censoring*: ``z = u sqrt(x) - v / sqrt(x)`` is
  linear in ``u`` and ``v``, and so is its slope in ``x``.
- *InverseGaussian, failures and suspensions*: a suspension is a Brownian
  path with drift ``nu`` that has stayed below ``h``, a convex set of paths,
  drifts and levels.
- *Poisson, any censoring*: at least ``k`` events is the ``k``-th arrival
  in time, and the logs of two arrival times have a log-concave density.
- *Regressions*: as their distribution, with ``z`` (or the log hazard)
  linear in the coefficients too. (Of a DiscreteWeibull and a Geometric,
  proportional hazards: a failure on count ``k`` is one between ``k - 1``
  and ``k`` of the Weibull and the Exponential regression.) A Gamma's has
  coordinates of its own (:func:`_gamma_rates`).
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import autograd.numpy as np
import numpy as onp
import numpy.typing as npt
from autograd import hessian, jacobian, value_and_grad

from surpyval.utils.maximum_proof import Proof, prove

#: What rows, and what windows, a log-likelihood is concave on.
_WATCHED = frozenset({"exact", "right"})
_ANY = _WATCHED | {"left", "interval"}
_ENTRY = frozenset({"entry"})
_WINDOWS = _ENTRY | {"end"}


class Coordinates(NamedTuple):
    """Coordinates in which a log-likelihood is concave."""

    #: The kinds of rows and windows (:func:`kinds_of_data`) for which it is.
    data: frozenset
    #: The coordinates that must be above 0.
    positive: tuple
    #: From the parameters to the coordinates.
    to: Callable
    #: And back.
    back: Callable
    #: Per parameter (by its position) that can be held at a value ``v``:
    #: the linear equation it then is, ``(coefficients, right side)``.
    held: dict


def _both(first: Any, second: Any) -> Any:
    return np.array([first, second])


#: z = a + b log(x), with b the shape: Weibull and LogLogistic.
SHAPE_ON_LOG = Coordinates(
    _ANY,
    (1,),
    lambda p: _both(-p[1] * np.log(p[0]), p[1]),
    lambda t: _both(np.exp(-t[0] / t[1]), t[1]),
    {
        0: lambda v: ((1.0, onp.log(v)), 0.0),
        1: lambda v: ((0.0, 1.0), v),
    },
)
#: z = a + b y, with b one over the scale.
_LOCATION_SCALE = Coordinates(
    _ANY,
    (1,),
    lambda p: _both(-p[0] / p[1], 1.0 / p[1]),
    lambda t: _both(-t[0] / t[1], 1.0 / t[1]),
    {
        0: lambda v: ((1.0, v), 0.0),
        1: lambda v: ((0.0, 1.0), 1.0 / v),
    },
)
#: The log hazard, a + b log(x) per unit of log(x).
_WEIBULL_HAZARD = Coordinates(
    _WATCHED | _ENTRY,
    (1,),
    lambda p: _both(np.log(p[1]) - p[1] * np.log(p[0]), p[1]),
    lambda t: _both(np.exp((np.log(t[1]) - t[0]) / t[1]), t[1]),
    {1: lambda v: ((0.0, 1.0), v)},
)
#: The log hazard, a + b x.
_GUMBEL_HAZARD = Coordinates(
    _WATCHED | _ENTRY,
    (1,),
    lambda p: _both(-np.log(p[1]) - p[0] / p[1], 1.0 / p[1]),
    lambda t: _both((np.log(t[1]) - t[0]) / t[1], 1.0 / t[1]),
    {1: lambda v: ((0.0, 1.0), 1.0 / v)},
)
_GOMPERTZ_HAZARD = Coordinates(
    _WATCHED | _ENTRY,
    (),
    lambda p: _both(np.log(p[1]), p[0]),
    lambda t: _both(t[1], np.exp(t[0])),
    {
        0: lambda v: ((0.0, 1.0), v),
        1: lambda v: ((1.0, 0.0), onp.log(v)),
    },
)
#: The natural parameters of the normal density.
_NORMAL_NATURAL = Coordinates(
    frozenset({"exact"}) | _WINDOWS,
    (1,),
    lambda p: _both(p[0] / p[1] ** 2, 0.5 / p[1] ** 2),
    lambda t: _both(0.5 * t[0] / t[1], (2.0 * t[1]) ** -0.5),
    {
        0: lambda v: ((1.0, -2.0 * v), 0.0),
        1: lambda v: ((0.0, 1.0), 0.5 / v**2),
    },
)
#: The parameters themselves.
_NATURAL = Coordinates(
    frozenset({"exact"}),
    (0, 1),
    lambda p: _both(p[0], p[1]),
    lambda t: _both(t[0], t[1]),
    {
        0: lambda v: ((1.0, 0.0), v),
        1: lambda v: ((0.0, 1.0), v),
    },
)

#: The log intensity of the events of a repairable system: Crow-AMSAA's is
#: a Weibull's log hazard, Duane's the same with the scale outside the
#: power, and Cox-Lewis's is linear in its own parameters.
crow_amsaa_coordinates = _WEIBULL_HAZARD
duane_coordinates = Coordinates(
    _WATCHED | _ENTRY,
    (1,),
    lambda p: _both(np.log(p[0]) + np.log(p[1]), p[0]),
    lambda t: _both(t[1], np.exp(t[0]) / t[1]),
    {0: lambda v: ((0.0, 1.0), v)},
)
cox_lewis_coordinates = Coordinates(
    _WATCHED | _ENTRY,
    (),
    lambda p: _both(p[0], p[1]),
    lambda t: _both(t[0], t[1]),
    {
        0: lambda v: ((1.0, 0.0), v),
        1: lambda v: ((0.0, 1.0), v),
    },
)

#: Each family's coordinates, by the name of its class, the first that
#: takes the data being used.
_FAMILIES: "dict[str, tuple[Coordinates, ...]]" = {
    "Weibull_": (SHAPE_ON_LOG, _WEIBULL_HAZARD),
    "LogLogistic_": (SHAPE_ON_LOG,),
    "LogNormal_": (_LOCATION_SCALE, _NORMAL_NATURAL),
    "Normal_": (_LOCATION_SCALE, _NORMAL_NATURAL),
    "Logistic_": (_LOCATION_SCALE,),
    "Gumbel_": (_LOCATION_SCALE, _GUMBEL_HAZARD),
    "GumbelLEV_": (_LOCATION_SCALE,),
    "Gompertz_": (_GOMPERTZ_HAZARD,),
    "Exponential_": (
        Coordinates(
            _ANY | _WINDOWS,
            (0,),
            lambda p: np.array([p[0]]),
            lambda t: np.array([t[0]]),
            {},
        ),
    ),
    "Rayleigh_": (
        Coordinates(
            _ANY | _WINDOWS,
            (0,),
            lambda p: np.array([p[0] ** -2.0]),
            lambda t: np.array([t[0] ** -0.5]),
            {},
        ),
    ),
    "BirnbaumSaunders_": (
        Coordinates(
            _ANY,
            (0, 1),
            lambda p: _both(
                1.0 / (p[0] * np.sqrt(p[1])), np.sqrt(p[1]) / p[0]
            ),
            lambda t: _both((t[0] * t[1]) ** -0.5, t[1] / t[0]),
            {1: lambda v: ((v, -1.0), 0.0)},
        ),
    ),
    "InverseGaussian_": (
        Coordinates(
            _WATCHED,
            (0, 1),
            lambda p: _both(np.sqrt(p[1]) / p[0], np.sqrt(p[1])),
            lambda t: _both(t[1] / t[0], t[1] ** 2),
            {
                0: lambda v: ((v, -1.0), 0.0),
                1: lambda v: ((0.0, 1.0), onp.sqrt(v)),
            },
        ),
    ),
    "Gamma_": (_NATURAL,),
    "Beta_": (_NATURAL,),
    "Poisson_": (
        Coordinates(
            _ANY,
            (),
            lambda p: np.array([np.log(p[0])]),
            lambda t: np.array([np.exp(t[0])]),
            {},
        ),
    ),
    "Geometric_": (
        Coordinates(
            _ANY,
            (0,),
            lambda p: np.array([-np.log1p(-p[0])]),
            lambda t: np.array([-np.expm1(-t[0])]),
            {},
        ),
    ),
    "DiscreteWeibull_": (
        Coordinates(
            _ANY,
            (1,),
            lambda p: _both(np.log(-np.log(p[0])), p[1]),
            lambda t: _both(np.exp(-np.exp(t[0])), t[1]),
            {
                0: lambda v: ((1.0, 0.0), onp.log(-onp.log(v))),
                1: lambda v: ((0.0, 1.0), v),
            },
        ),
    ),
}


def kinds_of_data(data: Any, support: npt.ArrayLike) -> frozenset:
    """The kinds of rows and windows in ``data`` (a ``SurpyvalData``), as
    the likelihood takes them (a censored row inside a window is an
    interval): ``"exact"``, ``"right"``, ``"left"`` and ``"interval"``, and
    ``"entry"`` and ``"end"`` for a window that opens or closes inside the
    ``support``.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.concave import (
    ...     kinds_of_data,
    ... )
    >>> data = SurpyvalData([3, 4, 5], c=[0, 1, 1], tl=[0, 2, 2])
    >>> sorted(kinds_of_data(data, [0, float("inf")]))
    ['entry', 'exact', 'right']
    """
    low, high = onp.asarray(support, dtype=float)
    rows = {
        "exact": data.x_o.size > 0,
        "right": data.x_r.size > 0,
        "left": data.x_l.size > 0,
        "interval": data.x_il.size > 0,
        "entry": bool(onp.any(data.tl_unique > low)),
        "end": bool(onp.any(data.tr_unique < high)),
    }
    return frozenset(kind for kind, there in rows.items() if there)


def family_of(dist: Any) -> str:
    """The name of ``dist``'s class where it is one of the package's own
    distributions, or ``""``: a distribution of the user's own can have any
    name, and a likelihood of any shape."""
    kind = type(dist)
    ours = "surpyval.univariate.parametric.distributions."
    return kind.__name__ if kind.__module__.startswith(ours) else ""


def coordinates(
    dist: Any, data: Any, fixed: "dict[int, float]"
) -> "Coordinates | None":
    """The coordinates in which the log-likelihood of ``dist`` on ``data``
    is concave, with the parameters ``fixed`` (by position) held at their
    values; ``None`` where none are known."""
    known = _FAMILIES.get(family_of(dist))
    if known is None:
        return None
    kinds = kinds_of_data(data, dist.support)
    for each in known:
        if kinds <= each.data and set(fixed) <= set(each.held):
            return each
    return None


#: The baselines whose log-linear regressions are concave, by the
#: regression's kind (``univariate.regression.kinds``) and the class of the
#: distribution. The linear predictor is added to the baseline's first
#: coordinate; of an accelerated failure time it is multiplied by the
#: second one, the shape or one over the scale, on the way.
_REGRESSIONS = {
    ("Proportional Hazard", "Weibull_"),
    ("Proportional Hazard", "Exponential_"),
    ("Proportional Hazard", "Gumbel_"),
    ("Proportional Hazard", "DiscreteWeibull_"),
    ("Proportional Hazard", "Geometric_"),
    ("Accelerated Failure Time", "Weibull_"),
    ("Accelerated Failure Time", "Exponential_"),
    ("Accelerated Failure Time", "LogNormal_"),
    ("Accelerated Failure Time", "LogLogistic_"),
    ("Accelerated Failure Time", "Gamma_"),
    ("Proportional Odds", "Logistic_"),
    # (covariates on the life alone)
    ("Distributional", "Weibull_"),
    ("Distributional", "Exponential_"),
    ("Distributional", "LogNormal_"),
    ("Distributional", "LogLogistic_"),
    ("Distributional", "Gamma_"),
    ("Distributional", "Normal_"),
    ("Distributional", "Logistic_"),
    ("Distributional", "Gumbel_"),
    ("Distributional", "GumbelLEV_"),
}
#: An Exponential in the log of its rate, which a linear predictor adds to.
_LOG_RATE = Coordinates(
    _ANY,
    (),
    lambda p: np.array([np.log(p[0])]),
    lambda t: np.array([np.exp(t[0])]),
    {0: lambda v: ((1.0,), onp.log(v))},
)
#: A Geometric in the log of the rate of the Exponential that its counts
#: are the whole units of, to which a linear predictor adds as well.
_LOG_COUNT_RATE = _LOG_RATE._replace(
    to=lambda p: np.array([np.log(-np.log1p(-p[0]))]),
    back=lambda t: np.array([-np.expm1(-np.exp(t[0]))]),
    held={0: lambda v: ((1.0,), onp.log(-onp.log1p(-v)))},
)
#: The baselines of one parameter. With late entry a failure on count ``k``
#: that entered after ``t`` is ``log(1 - exp(-r))`` less ``r (k - 1 - t)``
#: at the rate ``r``: concave in ``log r`` too.
_LOG_RATES = {
    family: (each, each._replace(data=_WATCHED | _ENTRY))
    for family, each in (
        ("Exponential_", _LOG_RATE),
        ("Geometric_", _LOG_COUNT_RATE),
    )
}


def regression_coordinates(
    kind: str, dist: Any, data: Any, k_coef: int, fixed: "dict[int, float]"
) -> "Coordinates | None":
    """The coordinates in which the log-likelihood of a log-linear
    regression of ``kind`` with ``k_coef`` coefficients after the
    parameters of its baseline ``dist`` is concave on ``data``, with the
    parameters ``fixed`` (by position) held at their values; ``None``
    where none are known."""
    family = family_of(dist)
    if (kind, family) not in _REGRESSIONS:
        return None
    kinds = kinds_of_data(data, dist.support)
    if family == "Gamma_":
        gamma = _gamma_rates(k_coef)
        covered = kinds <= gamma.data and set(fixed) <= set(gamma.held)
        return gamma if covered else None
    known = _LOG_RATES.get(family) or _FAMILIES[family]
    k = 1 if family in _LOG_RATES else 2
    on_baseline = {i for i in fixed if i < k}
    scaled = kind in ("Accelerated Failure Time", "Distributional") and k == 2
    for each in known:
        if each is _NORMAL_NATURAL:
            # (a linear predictor is not linear in these)
            continue
        if kinds <= each.data and on_baseline <= set(each.held):
            return with_coefficients(each, k, k_coef, scaled)
    return None


def _gamma_rates(extra: int) -> Coordinates:
    """``(alpha, alpha log(rate / alpha), alpha coefficients)``, for a Gamma
    whose log rate the covariates act on. With ``s`` the log of a unit's rate
    over ``alpha``, an exact failure adds ``alpha (s + log x - x exp(s))``,
    the perspective of a concave function of ``s``, and ``alpha log(alpha) -
    log Gamma(alpha)``, whose second derivative, ``1 / alpha -
    trigamma(alpha)``, is below 0."""

    def to(p: Any) -> Any:
        head = np.array([p[0], p[0] * (np.log(p[1]) - np.log(p[0]))])
        return np.concatenate([head, p[0] * p[2:]])

    def back(t: Any) -> Any:
        head = np.array([t[0], t[0] * np.exp(t[1] / t[0])])
        return np.concatenate([head, t[2:] / t[0]])

    def on_coefficient(j: int) -> Callable:
        def held(v: float) -> tuple:
            row = onp.zeros(2 + extra)
            row[0], row[2 + j] = -v, 1.0
            return tuple(row), 0.0

        return held

    # (the rate held at a value is no linear equation)
    held: dict = {2 + j: on_coefficient(j) for j in range(extra)}
    held[0] = lambda v: ((1.0,) + (0.0,) * (1 + extra), v)
    return Coordinates(frozenset({"exact"}), (0,), to, back, held)


def with_coefficients(
    base: Coordinates, k: int, k_coef: int, scaled: bool
) -> Coordinates:
    """``base``, coordinates of ``k`` parameters, followed by those of
    ``k_coef`` coefficients: each itself or, where ``scaled``, times the
    second of ``base``'s."""

    def to(p: Any) -> Any:
        head = base.to(p[:k])
        return np.concatenate([head, p[k:] * (head[1] if scaled else 1.0)])

    def back(t: Any) -> Any:
        by = t[1] if scaled else 1.0
        return np.concatenate([base.back(t[:k]), t[k:] / by])

    zeros = (0.0,) * k_coef

    def on_baseline(equation: Callable) -> Callable:
        def held(v: float) -> tuple:
            row, right = equation(v)
            return tuple(row) + zeros, right

        return held

    def on_coefficient(j: int) -> Callable:
        def held(v: float) -> tuple:
            row = onp.zeros(k + k_coef)
            row[k + j] = 1.0
            if scaled:
                row[1] = -v
                return tuple(row), 0.0
            return tuple(row), v

        return held

    held = {i: on_baseline(equation) for i, equation in base.held.items()}
    held.update({k + j: on_coefficient(j) for j in range(k_coef)})
    return Coordinates(base.data, base.positive, to, back, held)


class Flat(NamedTuple):
    """The flat ``t = A s + k`` that parameters held at their values leave
    of the coordinates ``t``; the columns of ``A`` are at right angles."""

    A: npt.NDArray
    k: npt.NDArray

    def down(self, t: npt.NDArray) -> npt.NDArray:
        """``s`` of a point ``t`` on it."""
        return self.A.T @ (t - self.k)

    def up(self, s: Any) -> Any:
        """The point ``t`` at ``s``."""
        return np.dot(self.A, s) + self.k


def flat_of(d: int, equations: "list[tuple[Any, float]]") -> Flat:
    """The flat of ``d`` coordinates on which the linear ``equations``,
    ``(coefficients, right side)``, hold.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.concave import flat_of
    >>> flat = flat_of(2, [((0.0, 1.0), 3.0)])
    >>> flat.up(flat.down([5.0, 3.0])).round(6).tolist()
    [5.0, 3.0]
    """
    if not equations:
        return Flat(onp.eye(d), onp.zeros(d))
    C = onp.array([row for row, _ in equations], dtype=float)
    e = onp.array([right for _, right in equations], dtype=float)
    k = onp.linalg.lstsq(C, e, rcond=None)[0]
    # The directions that leave every equation as it is
    V = onp.linalg.svd(C)[2]
    return Flat(V[len(equations) :].T, k)


#: The sizes of a parameter between which its second derivative can be
#: taken by autograd: that of ``x / alpha`` divides by ``alpha ** 4``, which
#: is infinite above 1e77 (a term is then lost, with no sign of it) and 0
#: below 1e-81.
_FOURTH_POWER_HOLDS = (1e-75, 1e75)


def _by_slopes(
    slope: Callable[[npt.NDArray], npt.NDArray], at: npt.NDArray
) -> npt.NDArray:
    """The second derivative at ``at`` from differences of ``slope``, for a
    likelihood whose own is not finite (autograd's, for a unit watched from
    age 0) or not to be trusted (:data:`_FOURTH_POWER_HOLDS`): each
    coordinate moved by a thousandth of its standard error, as far as its
    own curvature says."""
    out = onp.empty((at.size, at.size))
    for i in range(at.size):
        step = 1e-4 * max(abs(float(at[i])), 1e-4)
        for _ in range(4):
            ahead, behind = at.copy(), at.copy()
            ahead[i] += step
            behind[i] -= step
            column = (slope(ahead) - slope(behind)) / (ahead[i] - behind[i])
            if not (onp.isfinite(column[i]) and column[i] > 0):
                break
            best = 1e-3 / float(onp.sqrt(column[i]))
            if best / 3.0 < step < best * 3.0:
                break
            step = best
        out[i] = column
    return 0.5 * (out + out.T)


def prove_in(
    neg_ll: Callable[[Any], Any],
    where: "tuple[Callable, Callable, tuple | Callable]",
    flat: Flat,
    params: npt.ArrayLike,
    covariance: "npt.ArrayLike | None" = None,
) -> "tuple[Proof, npt.NDArray] | None":
    """The proof that ``params`` maximises the likelihood whose negative
    log is ``neg_ll``, a function of the parameters, and the parameters it
    is of: ``params``, or those that Newton's method leads to.

    ``where`` is ``(to, back, positive)`` of the coordinates in which it is
    concave (:class:`Coordinates`), ``positive`` those of them that must be
    above 0 or a function that says whether a point is in the convex set they
    fill, ``flat`` what held parameters leave of them, and ``covariance`` the
    parameters' covariance matrix, where the fit has it. ``None`` where the
    coordinates of ``params`` are not finite."""
    to, back, positive = where
    params = onp.asarray(params, dtype=float)

    def negative(s: Any) -> Any:
        return neg_ll(back(flat.up(s)))

    both = value_and_grad(negative)
    second = hessian(negative)

    def curvature(s: npt.NDArray) -> npt.NDArray:
        size = onp.abs(onp.asarray(back(flat.up(s)), dtype=float))
        low, high = _FOURTH_POWER_HOLDS
        if onp.all((size <= high) & ((size >= low) | (size == 0))):
            H = onp.atleast_2d(onp.asarray(second(s), dtype=float))
            if onp.all(onp.isfinite(H)):
                return H
        return _by_slopes(lambda v: onp.asarray(both(v)[1], dtype=float), s)

    def fun(s: npt.NDArray) -> "tuple[float, npt.NDArray]":
        value, slope = both(s)
        return -float(value), -onp.asarray(slope, dtype=float)

    def inside(s: npt.NDArray) -> bool:
        t = flat.up(s)
        if not onp.all(onp.isfinite(t)):
            return False
        if callable(positive):
            return bool(positive(t))
        return all(t[i] > 0 for i in positive)

    with onp.errstate(all="ignore"):
        t = onp.asarray(to(params), dtype=float)
        if not onp.all(onp.isfinite(t)):
            return None
        s = flat.down(t)
        cov = None
        if covariance is not None:
            J = flat.A.T @ onp.atleast_2d(jacobian(to)(params))
            cov = J @ onp.asarray(covariance, dtype=float) @ J.T
        proof = prove(fun, curvature, s, inside, cov)
        if not proof.moved:
            return proof, params
        return proof, onp.asarray(back(flat.up(proof.at)), dtype=float)
