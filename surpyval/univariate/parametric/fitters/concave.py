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
  The Gompertz with left censored or interval rows can have two peaks: with
  its shape held it is concave in the log of the rate, and otherwise it is
  proven by a ceiling over the shape (``fitters.gompertz_proof``).
- *Exponential and Rayleigh, any censoring and window*: in the rate, the
  second derivative of a row is the variance of the law inside the row's
  range less that inside its window, which is the wider.
- *Normal and LogNormal, exact failures in windows, Gamma and Beta, exact
  failures*: exponential families in their natural parameters.
- *Gamma, any censoring*: with at least as many exact failures as censored
  rows, or with its shape or its rate held (:func:`gamma_data`). With fewer
  exact failures the likelihood is not known to be concave, and a fit is
  proven by a ceiling over the shape (``fitters.gamma_proof``, which has the
  argument).
- *Beta, any censoring*, with one of its shapes held at 1 or more
  (:func:`_beta_with_one_held`). With both free it is proven by a ceiling
  (``fitters.beta_proof``).
- *BirnbaumSaunders, any censoring*: ``z = u sqrt(x) - v / sqrt(x)`` is
  linear in ``u`` and ``v``, and so is its slope in ``x``.
- *NegativeBinomial with* ``r`` *held, any censoring*: a count's place is
  that of a gamma variable between two arrival times.
- *PromotionTime*: the log hazard is linear in numbers of some laws
  (``promotion_time_proof``).
- *Discretize of any of these that has intervals above*: the same
  log-likelihood, each count a range (:mod:`.count_rows`).
- *InverseGaussian, failures and suspensions*: a suspension is a Brownian
  path with drift ``nu`` that has stayed below ``h``, a convex set of paths,
  drifts and levels. A range of ages is not concave in the two, but in the
  drift alone, with ``lam`` held; with both free it is proven by a ceiling
  over one number (``fitters.inverse_gaussian_proof``).
- *Poisson, any censoring*: at least ``k`` events is the ``k``-th arrival
  in time, and the logs of two arrival times have a log-concave density.
- *Regressions*: as their distribution, with ``z`` (or the log hazard)
  linear in the coefficients too. (Of a DiscreteWeibull and a Geometric,
  proportional hazards: a failure on count ``k`` is one between ``k - 1``
  and ``k`` of the Weibull and the Exponential regression.) A Gamma's has
  coordinates of its own (``_LOG_MEAN``).
- *Accelerated life models*: see :func:`life_coordinates`.
- *Splines (Royston-Parmar)*: see :func:`spline_coordinates`.
- *Additive hazards, constant baseline*: see :func:`rate_coordinates`.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt
from autograd import hessian, jacobian, value_and_grad

import surpyval.utils.boxed_numpy as np
from surpyval.utils import own_law
from surpyval.utils.aliases import is_own
from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.maximum_proof import Proof, prove
from surpyval.utils.splines import lowest_slopes

from .count_rows import continuous_law

#: What rows, and what windows, a log-likelihood is concave on.
_WATCHED = frozenset({"exact", "right"})
_ANY = _WATCHED | {"left", "interval"}
#: The same, for the regressions' own modules.
ANY_CENSORING = _ANY
_ENTRY = frozenset({"entry"})
_WINDOWS = _ENTRY | {"end"}


def in_the_set(positive: "tuple | Callable", t: npt.NDArray) -> bool:
    """Whether ``t`` is inside the set of :attr:`Coordinates.positive`."""
    if callable(positive):
        return bool(positive(t))
    return all(t[i] > 0 for i in positive)


class Coordinates(NamedTuple):
    """Coordinates in which a log-likelihood is concave."""

    #: The kinds of rows and windows (:func:`kinds_of_data`) for which it is.
    data: frozenset
    #: The coordinates that must be above 0; or whether a point of them all
    #: is inside the convex set on which the log-likelihood is concave.
    positive: "tuple | Callable"
    #: From the parameters to the coordinates.
    to: Callable
    #: And back.
    back: Callable
    #: Per parameter (by its position) that can be held at a value ``v``:
    #: the linear equation it then is, ``(coefficients, right side)``.
    held: dict
    #: Whether a fit that passes its checks and whose proof is lost (to
    #: rounding, for intervals 1e-7 of an age wide) is only "not proven", and
    #: not "unverified", with a warning.
    quiet: bool = False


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

#: Those that are concave only with one parameter held at a value, by the
#: class and the parameter's position. A NegativeBinomial's in the log odds
#: at a given ``r``: ``_negative_binomial_maximum``, step 1.
_ONE_HELD: "dict[tuple[str, int], Coordinates]" = {
    ("NegativeBinomial_", 0): Coordinates(
        _ANY,
        (0,),
        lambda p: _both(p[0], np.log(p[1]) - np.log1p(-p[1])),
        lambda t: _both(t[0], 1.0 / (1.0 + np.exp(-t[1]))),
        {0: lambda v: ((1.0, 0.0), v)},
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
    """The name of the class of the package that ``dist`` is one of its
    distributions by, or ``""``: a distribution of the user's own can have
    any name, and a likelihood of any shape."""
    kind = own_law.family_of(dist) if is_own(dist) else None
    ours = "surpyval.univariate.parametric.distributions."
    if kind is None or not kind.__module__.startswith(ours):
        return ""
    return kind.__name__


def running_at_start(
    dist: Any, x: npt.ArrayLike, c: npt.ArrayLike, offset: bool = False
) -> npt.NDArray:
    """Which rows are units still running at the start of the support of
    ``dist``, one of the package's own: they have a chance of 1 whatever the
    parameters, and so no part in a product of chances. None with an
    ``offset``, which moves the start.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.concave import (
    ...     running_at_start,
    ... )
    >>> running_at_start(sp.Weibull, [0.0, 0.0, 2.0], [1, 0, 1])
    array([ True, False, False])
    >>> running_at_start(sp.Normal, [0.0, 0.0, 2.0], [1, 0, 1]).any()
    np.False_
    """
    x, c = onp.asarray(x, dtype=float), onp.asarray(c)
    known = bool(family_of(dist)) and not (offset or dist.discrete)
    start = float(dist.support[0]) if known else -onp.inf
    # (a start that is a parameter is not a number, and nothing is below it)
    return (c == 1) & (x <= start)


def lost_proof_tells(dist: Any) -> bool:
    """Whether a fit of ``dist`` that passes the checks where it stopped, and
    is not proven though its likelihood is concave, is taken not to be a
    maximum. So for the families of :data:`_FAMILIES`. Of a ``Discretize``, a
    PromotionTime and a NegativeBinomial with ``r`` held, a proof lost (in
    rounding, say) leaves the fit "not proven": their data are tested for a
    maximum by other means.

    Examples
    --------
    >>> from surpyval import Discretize, Weibull
    >>> from surpyval.univariate.parametric.fitters.concave import (
    ...     lost_proof_tells,
    ... )
    >>> lost_proof_tells(Weibull), lost_proof_tells(Discretize(Weibull))
    (True, False)
    """
    return family_of(dist) in _FAMILIES


def coordinates(
    dist: Any, data: Any, fixed: "dict[int, float]"
) -> "Coordinates | None":
    """The coordinates in which the log-likelihood of ``dist`` on ``data``
    is concave, with the parameters ``fixed`` (by position) held at their
    values; ``None`` where none are known."""
    if family_of(dist) == "PromotionTimeFitter":
        from .promotion_time_proof import promotion_coordinates

        one = promotion_coordinates(dist)
        fits = one is not None and not fixed
        kinds = kinds_of_data(data, dist.support)
        return one if fits and one is not None and kinds <= one.data else None
    behind = continuous_law(dist)
    name = family_of(dist if behind is None else behind)
    known = _FAMILIES.get(name)
    if known is None and len(fixed) == 1:
        one = _ONE_HELD.get((name, next(iter(fixed))))
        known = None if one is None else (one,)
    if known is None:
        return None
    if family_of(dist) == "Gamma_":
        known += _gamma_censored(data, fixed)
    if family_of(dist) == "Gompertz_" and set(fixed) == {0}:
        # (at one shape the summed hazard is linear in the rate)
        known += (_GOMPERTZ_HAZARD._replace(data=_ANY | _ENTRY, quiet=True),)
    if family_of(dist) == "InverseGaussian_" and set(fixed) == {1}:
        # (the chance of a range is log-concave in the drift alone)
        known += (known[0]._replace(data=_ANY, quiet=True),)
    if family_of(dist) == "Beta_" and len(fixed) == 1:
        known += _beta_with_one_held(fixed)
    kinds = kinds_of_data(data, dist.support)
    if behind is not None and "exact" in kinds:
        # (a count is a range of the continuous law's, never an exact age)
        kinds = kinds - {"exact"} | {"interval"}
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
    ("Proportional Hazard", "Gompertz_"),
    ("Proportional Hazard", "Rayleigh_"),
    ("Proportional Hazard", "DiscreteWeibull_"),
    ("Proportional Hazard", "Geometric_"),
    ("Accelerated Failure Time", "Weibull_"),
    ("Accelerated Failure Time", "Exponential_"),
    ("Accelerated Failure Time", "Rayleigh_"),
    ("Accelerated Failure Time", "LogNormal_"),
    ("Accelerated Failure Time", "LogLogistic_"),
    ("Accelerated Failure Time", "Gamma_"),
    ("Proportional Odds", "Logistic_"),
    ("Proportional Odds", "LogLogistic_"),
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
#: A Rayleigh in the log of ``1 / (2 sigma^2)``, the rate of the Exponential
#: that the squared age has. A linear predictor adds to it, twice where it
#: multiplies the age.
_LOG_SQUARE_RATE = _LOG_RATE._replace(
    to=lambda p: np.array([-np.log(2.0) - 2.0 * np.log(p[0])]),
    back=lambda t: np.array([np.exp(-0.5 * (t[0] + np.log(2.0)))]),
    held={0: lambda v: ((1.0,), -onp.log(2.0) - 2.0 * onp.log(v))},
)
#: The baselines of one parameter. With late entry a failure on count ``k``
#: that entered after ``t`` is ``log(1 - exp(-r))`` less ``r (k - 1 - t)``
#: at the rate ``r``: concave in ``log r`` too.
_LOG_RATES = {
    family: (each, each._replace(data=_WATCHED | _ENTRY))
    for family, each in (
        ("Exponential_", _LOG_RATE),
        ("Geometric_", _LOG_COUNT_RATE),
        ("Rayleigh_", _LOG_SQUARE_RATE),
    )
}
#: A Gamma's shape ``k`` and ``k`` times the log of its mean, which a linear
#: predictor times ``k`` adds to: the argument is that for the accelerated
#: life models (:func:`life_coordinates`), and ``fitters.gamma_proof`` has it
#: for censored rows, on which they serve as :func:`gamma_data` says. The
#: rate held at a value is no linear equation.
_LOG_MEAN = Coordinates(
    frozenset({"exact"}),
    (1,),
    lambda p: _both(p[0] * (np.log(p[0]) - np.log(p[1])), p[0]),
    lambda t: _both(t[1], t[1] * np.exp(-t[0] / t[1])),
    {0: lambda v: ((0.0, 1.0), v)},
)


def gamma_data(data: Any, shape_held: bool = False) -> frozenset:
    """The kinds of rows on which a Gamma's log-likelihood is concave in
    its shape ``k`` and ``k`` times the log of its mean: any where the shape
    is held or ``data`` have, by weight, at least as many exact failures as
    censored rows (``fitters.gamma_proof``, 1 and 2), and otherwise exact
    failures alone.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.concave import gamma_data
    >>> sorted(gamma_data(SurpyvalData([1, 2, 3], [0, 0, 1])))
    ['exact', 'interval', 'left', 'right']
    >>> sorted(gamma_data(SurpyvalData([1, 2, 3], [0, 1, 1])))
    ['exact']
    """
    censored = sum(float(onp.sum(n)) for n in (data.n_r, data.n_l, data.n_i))
    if shape_held or censored <= float(onp.sum(data.n_o)):
        return _ANY
    return frozenset({"exact"})


def _gamma_censored(
    data: Any, fixed: "dict[int, float]"
) -> "tuple[Coordinates, ...]":
    """The coordinates for a Gamma's censored rows (:func:`gamma_data`).
    With the rate held it is the shape itself: the log of the chance of a
    range has the second derivative ``Var(log x | range) - Var(log x)`` in
    it, and the log of a Gamma age, whose density is log-concave, varies the
    less in a range."""
    if set(fixed) == {1}:
        return (_NATURAL._replace(data=_ANY, quiet=True),)
    return (_LOG_MEAN._replace(data=gamma_data(data, 0 in fixed), quiet=True),)


def _beta_with_one_held(
    fixed: "dict[int, float]",
) -> "tuple[Coordinates, ...]":
    """The coordinates for a Beta's censored rows with one of its shapes held
    at 1 or more: the other shape. In ``alpha`` the log of the chance of a
    range has the second derivative ``Var(log x | range) - Var(log x)``. The
    log density of ``y = log x`` is ``alpha y + (beta - 1) log(1 - e^y)``, and
    concave for ``beta`` from 1 up: a range has the smaller variance. (The
    other way round it is ``log(1 - x)``.) Below 1 it is not concave, and
    nothing is claimed."""
    ((_, value),) = fixed.items()
    return (_NATURAL._replace(data=_ANY, quiet=True),) if value >= 1 else ()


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
    known = _LOG_RATES.get(family) or _FAMILIES[family]
    if family == "Gamma_":
        known = (
            _LOG_MEAN._replace(
                data=gamma_data(data, 0 in fixed),
                quiet=not (0 in fixed or kinds <= _LOG_MEAN.data),
            ),
        )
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
    return Coordinates(base.data, base.positive, to, back, held, base.quiet)


class _LifeLaw(NamedTuple):
    """Coordinates of an accelerated life model's law: ``b``, a function of
    its shape or scale, and ``b`` times each parameter of the life model,
    the constant's with ``shift(b)`` added."""

    #: The kinds of rows and windows for which they serve.
    data: frozenset
    #: From the shape or scale to ``b``, and back.
    b: Callable = lambda s: s
    shape: Callable = lambda b: b
    shift: "Callable | None" = None
    #: Whether the shape has to be held at a value.
    held: bool = False


def _over(s: Any) -> Any:
    return 1.0 / s


def _half_over_square(s: Any) -> Any:
    return 0.5 / s**2


def _less_log(b: Any) -> Any:
    return -np.log(b)


def _by_its_log(b: Any) -> Any:
    return b * np.log(b)


_LOCATION = _LifeLaw(_ANY, _over, _over)
_NORMAL_WINDOWS = _LifeLaw(
    frozenset({"exact"}) | _WINDOWS,
    _half_over_square,
    lambda b: (2.0 * b) ** -0.5,
)
_LATE = _WATCHED | _ENTRY
#: For each family, whether it is the log of the life that its ``z`` is
#: linear in, or the life itself, and its coordinates.
_LIFE_LAWS: "dict[str, tuple[bool, tuple[_LifeLaw, ...]]]" = {
    "Weibull_": (True, (_LifeLaw(_ANY), _LifeLaw(_LATE, shift=_less_log))),
    "Exponential_": (True, (_LifeLaw(_ANY), _LifeLaw(_LATE))),
    "LogNormal_": (True, (_LOCATION, _NORMAL_WINDOWS)),
    "Normal_": (False, (_LOCATION, _NORMAL_WINDOWS)),
    "Logistic_": (False, (_LOCATION,)),
    "Gumbel_": (
        False,
        (_LOCATION, _LifeLaw(_LATE, _over, _over, _less_log)),
    ),
    "Gamma_": (
        True,
        (
            _LifeLaw(frozenset({"exact"}), shift=_by_its_log),
            _LifeLaw(_ANY, shift=_by_its_log, held=True),
        ),
    ),
}


def life_coordinates(
    dist: Any,
    place: int,
    form: Any,
    names: "list[str]",
    stresses: npt.NDArray,
    data: Any,
    fixed: "dict[int, float]",
) -> "Coordinates | None":
    r"""The coordinates in which the log-likelihood of an accelerated life
    model is concave on ``data``, or ``None`` where none are known.

    The parameters are those of the distribution ``dist``, the one at
    ``place`` a placeholder for the life, then the life model's, a factor of
    the life as its log (as the fit searches them). ``form`` is the life
    model's ``LinearForm``, ``names`` its parameters in order, ``stresses``
    the stress rows and ``fixed`` the parameters held, by position. The
    placeholder is a coordinate of its own, always held.

    *Why, where the log life is a sum.* Write it
    :math:`m = o + \theta' w`, with ``w`` (1 and a known function of each
    stress) and ``o`` (0, or the log of the stress for the Eyring models)
    known for each row.

    - *Weibull*: :math:`z = \beta (\log x - m) = b (\log x - o) - (b
      \theta)' w` with :math:`b = \beta` is linear in :math:`b` and
      :math:`b \theta`, and the rest is the argument for the Weibull alone:
      any censoring. Its log hazard per unit of log age is :math:`\log b
      + z`: linear too once :math:`\log b` goes into the constant's
      coordinate, so late entry with failures and suspensions.
    - *Exponential*: the log rate is :math:`-m`, linear in
      :math:`\theta`.
    - *LogNormal*: as the Weibull, with :math:`b = 1 / \sigma`. Exact
      failures in windows are an exponential family for each row, with the
      natural parameters :math:`m / \sigma^2` and :math:`1 / (2
      \sigma^2)`, which are linear in :math:`b = 1 / (2 \sigma^2)` and
      :math:`b \theta`.
    - *Gamma, exact failures*: with the shape :math:`k` and the log of the
      mean life :math:`c = \log k + m`, a row adds :math:`k \log k - \log
      \Gamma(k) + (k - 1) \log x - (k c + k x e^{-c})`. The first two
      terms are concave in ``k`` (the second derivative is :math:`1 / k -
      \psi'(k) < 0`). The last is the perspective :math:`k f(u / k)` of the
      convex :math:`f(c) = c + x e^{-c}`, at :math:`u = k c`, and so convex
      in ``k`` and ``u`` together; and ``u`` is linear in :math:`k \theta`
      with :math:`k \log k` in the constant's coordinate. A censored row is
      a concave function of these plus a known one of ``k``, which the exact
      failures make up for where they are at least as many
      (:func:`gamma_data`; ``fitters.gamma_proof`` has the argument). With
      fewer, only a fit with the shape held is proven here (the log of a
      Gamma age has a log-concave density, and the log rate is linear in
      :math:`\theta`).

    *Where the life itself is a sum* (``Linear``, ``GeneralLinear``), the
    same holds of the laws whose location is the life: Normal, Logistic and
    Gumbel, the last with late entry too, the first with exact failures in
    any windows.

    *The other pairings* (a Weibull's life that is a sum, a Normal's that is
    a power) are not proven: at three stresses or more the likelihood can
    have two peaks, and then no coordinates make it concave. With
    exponential lives of mean 0.048, 33.34, 0.8 and 0.252 (2, 9, 3 and 9 of
    them) at the stresses 1, 3, 4 and 8, a linear life has one that rises
    with the stress and one that falls, 31.7 apart in the log-likelihood.

    *Except at few stresses.* Where there are as many different stresses
    as the life model has parameters, none of them held, and they determine
    it, each stress has a life of its own. The coordinates are then ``b``
    times each stress's ``m``: its log life, or its life, where that is the
    law's location. A location that is a life is above 0, which is a convex
    set of them; a peak outside it is not the fit's, and is not claimed."""
    family = family_of(dist)
    if family not in _LIFE_LAWS:
        return None
    of_log, laws = _LIFE_LAWS[family]
    k = 1 if family == "Exponential_" else 2
    # The position of the shape or scale, if there is one
    at = None if k == 1 else 1 - place
    of_shape = None if at is None else fixed.get(at)
    constant = names.index(form.constant)
    signs = form.signs or (1,) * len(names)
    summed = form.of_log == of_log
    held_life = {i for i in fixed if i >= k}
    kinds = kinds_of_data(data, dist.support)
    if family == "Gamma_":
        laws = (laws[0]._replace(data=gamma_data(data)), laws[1])
    for law in laws:
        if (
            kinds <= law.data
            and not (law.held and of_shape is None)
            and not (
                # (linear only beside a shape that is held too)
                law.shift is not None
                and k + constant in held_life
                and of_shape is None
            )
        ):
            break
    else:
        return None
    shift = law.shift
    if summed:
        # b times each parameter; the shift to the constant's alone
        to_m = from_m = _itself
        moved = onp.zeros(len(names))
        moved[constant] = signs[0]
    else:
        lives = None
        if not held_life and not (form.of_log and shift is not None):
            lives = _lives_at_each(form, names, stresses)
        if lives is None:
            return None
        to_m, from_m = lives
        moved = onp.ones(len(names))

    def head(p: Any, value: Any) -> Any:
        out = [value if i == at else p[i] for i in range(k)]
        return np.array(out)

    def shifted(b: Any) -> Any:
        return 0.0 if shift is None else moved * shift(b)

    def to(p: Any) -> Any:
        b = 1.0 if at is None else law.b(p[at])
        return np.concatenate([head(p, b), b * to_m(p[k:]) + shifted(b)])

    def back(t: Any) -> Any:
        b = 1.0 if at is None else t[at]
        value = None if at is None else law.shape(b)
        m = (t[k:] - shifted(b)) / b
        return np.concatenate([head(t, value), from_m(m)])

    def held(i: int) -> Callable:
        def equation(v: float) -> tuple:
            row = onp.zeros(k + len(names))
            row[i] = 1.0
            if i == at:
                return tuple(row), law.b(v)
            if i < k or at is None:
                return tuple(row), v
            row[at] = -v
            right = 0.0
            if i == k + constant and shift is not None:
                right = signs[0] * shift(law.b(of_shape))
            return tuple(row), right

        return equation

    positive: tuple[int, ...] = () if at is None else (at,)
    if not summed and form.of_log:
        positive += tuple(range(k, k + len(names)))
    return Coordinates(
        law.data,
        positive,
        to,
        back,
        {i: held(i) for i in fixed},
        family == "Gamma_" and of_shape is None and not kinds <= {"exact"},
    )


def _itself(m: Any) -> Any:
    return m


class LifeTerms(NamedTuple):
    """The log life (or the life) of each stress row of a life model that is
    a sum: ``design`` times its parameters, and ``known``."""

    design: npt.NDArray
    known: npt.NDArray


def life_terms(form: Any, names: "list[str]", rows: npt.NDArray) -> LifeTerms:
    """The terms of a life model (its ``LinearForm``, and its parameters'
    ``names`` in order) at the stresses ``rows``."""
    signs = form.signs or (1,) * len(names)
    D = onp.empty((len(rows), len(names)))
    D[:, names.index(form.constant)] = signs[0]
    how: "dict[str, Callable]" = {
        "log": onp.log,
        "inverse": onp.reciprocal,
        "as it is": onp.array,
    }
    for j, (name, kind) in enumerate(form.terms):
        D[:, names.index(name)] = signs[j + 1] * how[kind](rows[:, j])
    known = onp.zeros(len(rows))
    if form.power:
        known = form.power * onp.log(rows[:, 0])
    return LifeTerms(D, known)


def _lives_at_each(
    form: Any, names: "list[str]", stresses: npt.NDArray
) -> "tuple[Callable, Callable] | None":
    """From a life model's parameters to its log life at each different
    stress, where it is the life that is a sum (``form``), and to the life
    itself where it is the log life; and back. ``None`` unless there are as
    many stresses as parameters, and each set of lives has its own
    parameters."""
    rows = onp.unique(onp.asarray(stresses, dtype=float), axis=0)
    if len(rows) != len(names):
        return None
    D, known = life_terms(form, names, rows)
    size = onp.abs(D).max(axis=0)
    if not onp.all(size > 0) or onp.linalg.cond(D / size) > 1e8:
        return None
    inverse = onp.linalg.inv(D / size) / size[:, None]

    if form.of_log:
        return (
            lambda p: np.exp(np.dot(D, p) + known),
            lambda m: np.dot(inverse, np.log(m) - known),
        )
    return (
        lambda p: np.log(np.dot(D, p) + known),
        lambda m: np.dot(inverse, np.exp(m) - known),
    )


def _themselves(size: int, data: frozenset, inside: Callable) -> Coordinates:
    """The parameters as their own coordinates, inside a convex set."""

    def held(i: int) -> Callable:
        return lambda v: (tuple(float(j == i) for j in range(size)), v)

    return Coordinates(
        data, inside, _itself, _itself, {i: held(i) for i in range(size)}
    )


def spline_coordinates(
    knots: npt.NDArray,
    scale: str,
    data: Any,
    params: npt.NDArray,
    fixed: "dict[int, float]",
) -> "Coordinates | None":
    r"""The coordinates in which the log-likelihood of a Royston-Parmar
    model is concave on ``data``, or ``None`` where none are known or the
    ``params`` are not a survival curve. The parameters are the spline's
    coefficients, one for each of the ``knots``, then any covariates'.

    The model is :math:`S(t) = 1 - G(s(\log t) + \beta' Z)`, with
    ``s`` linear in its coefficients and so the whole argument
    :math:`\eta` linear in all the parameters. ``G`` is
    :math:`1 - \exp(-e^\eta)` on the hazard scale, the logistic
    distribution on the odds scale and the normal one on the normal scale,
    each with a log-concave density ``g``. So, in the parameters
    themselves:

    - *an exact failure* adds :math:`\log g(\eta) + \log s'`: a concave
      function of ``eta``, and the log of a linear function, where the
      slope :math:`s'` is above 0;
    - *a unit still running* adds :math:`\log(1 - G(\eta))` and *one found
      failed* :math:`\log G(\eta)`, both concave as ``g`` is log-concave;
    - *a failure between two ages* adds :math:`\log(G(\eta_2) -
      G(\eta_1))`, concave in the two together where :math:`\eta_1 <
      \eta_2` (Prekopa), and both are linear in the parameters.

    *The set.* The coefficients of a survival curve are those of a spline
    that rises everywhere, which is a convex set: any mix of two rising
    splines rises. It lies inside the set on which the log-likelihood is
    concave (slopes above 0 at the failures alone), and the proof is about
    both: no coefficients of either have a higher log-likelihood.

    *Its edge.* A slope of 0 at an exact failure is no maximum: the
    log-likelihood falls to minus infinity there. Between the failures
    nothing in the data keeps a spline from falling, and the highest point
    of the likelihood can be one that does. The best survival curve is then
    on the edge of the set, where the slope touches 0, and the fit, which
    does not look for it there, is not it: nothing is claimed of such a
    fit.

    *Late entry* adds :math:`-\log(1 - G(\eta))` at the entry, which is
    convex, and no coordinates make up for it: with an inner knot the
    likelihood can have a peak and be higher elsewhere. On the hazard scale,
    failures at 0.36, 0.64, 0.79 and 1.24 and a unit running at 1.84, that
    entered at 0.278, 0.207, 0.678, 0.386 and 1.6, give one with the knots
    0.36, 0.7 and 1.24, and another rising spline 0.059 above it. The one
    exception is a spline with no inner knot on the hazard scale, a
    Weibull: its log hazard per unit of log age is :math:`\log \gamma_1 +
    \eta`, linear once :math:`\log \gamma_1` goes into the first
    coordinate, and failures and suspensions with late entry are concave as
    a Weibull's are. *Right truncation* is not proven."""
    k = len(knots)
    size = params.size
    kinds = kinds_of_data(data, (0.0, onp.inf))

    def rises(t: npt.NDArray) -> bool:
        return bool(lowest_slopes(knots, t[None, :k])[0][0] > 0)

    if not (onp.all(onp.isfinite(params)) and rises(params)):
        return None
    if kinds <= _ANY:
        return _themselves(size, _ANY, rises)
    if k > 2 or scale != "hazard" or not kinds <= _LATE:
        return None
    if 0 in fixed and 1 not in fixed:
        return None
    first = onp.eye(size)[0]
    known = _themselves(size, _LATE, rises)
    equations = dict(known.held)
    if 0 in fixed:
        at = float(onp.log(fixed[1]))
        equations[0] = lambda v: (tuple(first), v + at)
    return known._replace(
        to=lambda p: p + first * np.log(p[1]),
        back=lambda t: t - first * np.log(t[1]),
        held=equations,
    )


def rate_coordinates(
    Z: npt.NDArray,
    params: npt.NDArray,
    fixed: "dict[int, float]",
    no_rate: bool = False,
) -> Coordinates:
    r"""The coordinates in which the log-likelihood of an additive hazards
    model with a constant baseline is concave: its own parameters, the
    ``rate`` and the covariates' ``beta``, whatever the censoring and the
    windows.

    A unit's hazard, :math:`h = \text{rate} + \beta' Z`, is the same at
    every age and linear in the parameters, and its age an exponential one.
    The log-likelihood of a row in the rate ``h`` of an Exponential has the
    second derivative :math:`V_r - V_w`: the variance of the law inside the
    row's range less that inside its window. (With no window, an exact
    failure is :math:`\log h - h x` and a unit running from its entry to
    ``x`` is ``-h`` times the time it was watched.) The range is inside the
    window, and an Exponential cut to a shorter range has a smaller variance.
    So each row is concave in ``h``, and a concave function of a linear one
    is concave.

    *The set* is that of the models: a rate above 0, and a hazard that is
    not below 0 at any row of ``Z``: half spaces, and so convex.

    *Its edge.* At a row whose units are all still running the likelihood
    can be highest with no hazard at all. That is a maximum, in the model but
    on its edge, where the slope need not be 0: it is not proven here, but
    in ``additive_hazards._proof``, which takes all data but windows that
    close. An exact failure has no likelihood at a hazard of 0, and with no
    window that closes its log-likelihood falls to minus infinity on the way
    there. In a window that closes it does not: the ages tend to an even
    spread over the window, and where the likelihood is highest there it has
    no maximum. The fit then ends near that edge, "unverified"; that there
    is none is not proven. Nor is a rate of 0 in the model: where the
    likelihood is highest there (``no_rate``, for the proof of that) it has
    no maximum."""
    rows = onp.unique(onp.asarray(Z, dtype=float), axis=0)

    def inside(t: npt.NDArray) -> bool:
        hazards = t[0] + rows @ t[1:]
        if no_rate:
            # (0 to the rounding of the flat that holds it there)
            rate = abs(t[0]) <= 1e-12 * onp.max(hazards)
        else:
            rate = t[0] > 0
        return bool(rate and onp.all(hazards > 0))

    return _themselves(params.size, _ANY | _WINDOWS, inside)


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
    k = finite_lstsq(C, e, rcond=None)[0]
    # The directions that leave every equation as it is
    V = finite_svd(C)[2]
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
        return bool(onp.all(onp.isfinite(t))) and in_the_set(positive, t)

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
