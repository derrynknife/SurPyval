r"""The parameters of a distribution with a given mean and standard deviation
(``Weibull.from_moments``).

Only where the two numbers fix the parameters, once: by a formula, or by the
fixed number of steps of ``fitters.direct_moments_and_spacings``. That there is
one answer is shown for each family in
``docs/proofs/direct_moments_and_spacings.rst``.
"""

from collections.abc import Callable
from numbers import Real
from typing import Any, NamedTuple

import numpy as np

from .fitters.concave import family_of
from .fitters.direct_moments_and_spacings import (
    loglogistic_moments,
    weibull_moments,
)

#: ``model.method`` of what is made here
GIVEN_MOMENTS = "given mean and standard deviation"


class _Law(NamedTuple):
    #: The parameters with a mean ``m`` and a standard deviation ``s``
    params: Callable[[float, float], Any]
    #: Whether the mean has to be above 0
    positive: bool = True
    #: What the two numbers have to be besides, as a refusal says it: ``None``
    #: where they are fine
    refuses: "Callable[[float, float], str | None]" = lambda m, s: None


class _OfOne(NamedTuple):
    """A family with one parameter, which the mean alone fixes."""

    params: Callable[[float], Any]
    #: The standard deviation that a mean implies
    sd: Callable[[float], float]
    #: The least mean there is
    above: float = 0.0


def _inverse_gaussian(m: float, s: float) -> "tuple[float, float]":
    return m, m * (m / s) ** 2


def _gamma(m: float, s: float) -> "tuple[float, float]":
    shape = (m / s) ** 2
    return shape, shape / m


def _lognormal(m: float, s: float) -> "tuple[float, float]":
    spread = float(np.log1p((s / m) ** 2))
    return float(np.log(m)) - 0.5 * spread, float(np.sqrt(spread))


def _uniform(m: float, s: float) -> "tuple[float, float]":
    half = float(np.sqrt(3.0)) * s
    return m - half, m + half


def _gumbel(m: float, s: float, sign: float = 1.0) -> "tuple[float, float]":
    scale = float(np.sqrt(6.0) / np.pi) * s
    return m + sign * float(np.euler_gamma) * scale, scale


def _beta(m: float, s: float) -> "tuple[float, float]":
    total = m * (1.0 - m) / s / s - 1.0
    return m * total, (1.0 - m) * total


def _beta_is_there(m: float, s: float) -> "str | None":
    if not 0 < m < 1:
        return f"its mean is between 0 and 1; got mean={m:g}"
    most = float(np.sqrt(m * (1.0 - m)))
    if not s < most:
        return (
            f"with mean={m:g} its standard deviation is below "
            f"sqrt(mean * (1 - mean)) = {most:.6g}; got sd={s:g}"
        )
    return None


#: The most that sd / mean of a BirnbaumSaunders comes near to
_BIRNBAUM_SAUNDERS = float(np.sqrt(5.0))


def _birnbaum_saunders(m: float, s: float) -> "tuple[float, float]":
    c = (s / m) ** 2
    root = float(np.sqrt(1.0 + 3.0 * c))
    # (each form of the one root above 0 where it does not cancel)
    square = 2.0 * c / (1.0 - c + root)
    if c > 1.0:
        square = 2.0 * (c - 1.0 + root) / (5.0 - c)
    return float(np.sqrt(square)), m / (1.0 + 0.5 * square)


def _birnbaum_saunders_is_there(m: float, s: float) -> "str | None":
    if s / m < _BIRNBAUM_SAUNDERS:
        return None
    return (
        "its standard deviation is below sqrt(5) = 2.236 times its mean; got "
        f"{s / m:.4g} times"
    )


def _negative_binomial(m: float, s: float) -> "tuple[float, float]":
    # A count from 1 on: the mean less 1 is r (1 - p) / p
    over = m - 1.0
    p = over / s / s
    return over * p / (1.0 - p), p


def _negative_binomial_is_there(m: float, s: float) -> "str | None":
    if not m > 1:
        return f"it is a count from 1 on, with a mean above 1; got mean={m:g}"
    least = float(np.sqrt(m - 1.0))
    if not s > least:
        return (
            f"with mean={m:g} its standard deviation is above "
            f"sqrt(mean - 1) = {least:.6g}; got sd={s:g}"
        )
    return None


def _beta_geometric(m: float, s: float) -> "tuple[float, float]":
    # var = mean (mean - 1) a / (a - 2)
    k = s * s / (m * (m - 1.0))
    a = 2.0 * k / (k - 1.0)
    return a, (a - 1.0) * (m - 1.0)


def _beta_geometric_is_there(m: float, s: float) -> "str | None":
    if not m > 1:
        return f"it is a count from 1 on, with a mean above 1; got mean={m:g}"
    least = float(np.sqrt(m * (m - 1.0)))
    if not s > least:
        return (
            f"with mean={m:g} its standard deviation is above that of the "
            f"Geometric, sqrt(mean * (mean - 1)) = {least:.6g}; got sd={s:g}"
        )
    return None


_TWO = {
    "Weibull_": _Law(lambda m, s: weibull_moments(m, (s / m) ** 2)[0]),
    "LogLogistic_": _Law(lambda m, s: loglogistic_moments(m, (s / m) ** 2)[0]),
    "LogNormal_": _Law(_lognormal),
    "Gamma_": _Law(_gamma),
    "InverseGaussian_": _Law(_inverse_gaussian),
    "BirnbaumSaunders_": _Law(
        _birnbaum_saunders, refuses=_birnbaum_saunders_is_there
    ),
    "Beta_": _Law(_beta, refuses=_beta_is_there),
    "NegativeBinomial_": _Law(
        _negative_binomial, refuses=_negative_binomial_is_there
    ),
    "BetaGeometric_": _Law(_beta_geometric, refuses=_beta_geometric_is_there),
    "Normal_": _Law(lambda m, s: (m, s), False),
    "Logistic_": _Law(lambda m, s: (m, np.sqrt(3.0) / np.pi * s), False),
    "Gumbel_": _Law(_gumbel, False),
    "GumbelLEV_": _Law(lambda m, s: _gumbel(m, s, -1.0), False),
    "Uniform_": _Law(_uniform, False),
}

_ONE = {
    "Exponential_": _OfOne(lambda m: 1.0 / m, lambda m: m),
    "Rayleigh_": _OfOne(
        lambda m: float(np.sqrt(2.0 / np.pi)) * m,
        lambda m: float(np.sqrt(4.0 / np.pi - 1.0)) * m,
    ),
    "Poisson_": _OfOne(lambda m: m, lambda m: float(np.sqrt(m))),
    "Geometric_": _OfOne(
        lambda m: 1.0 / m, lambda m: float(np.sqrt(m * (m - 1.0))), 1.0
    ),
}


def _number(name: str, value: Any) -> float:
    """``value`` as one finite number."""
    ask = f"from_moments: {name} must be one finite number"
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{ask}; got {value!r}.")
    if not np.isfinite(float(value)):
        raise ValueError(f"{ask}; got {name}={value}.")
    return float(value)


def _refusal(dist: Any) -> ValueError:
    """Why two numbers do not make a ``dist``, and what to do."""
    name = dist.name
    if not family_of(dist):
        why = "it is a distribution of your own, whose moments are not known"
    elif dist.k > 2:
        why = (
            f"it has {dist.k} parameters, more than a mean and a standard "
            "deviation can fix"
        )
    elif dist.k == 1:
        why = "its one parameter is not a matter of the two"
    elif not dist.k:
        why = "it can have any number of parameters"
    else:
        why = (
            "SurPyval has no formula that gives its parameters from them, "
            "with a proof that there is one answer"
        )
    names = ", ".join(dist.parameter_names)
    return ValueError(
        f"{name} cannot be made from a mean and a standard deviation: {why}. "
        f"Give its parameters{f' ({names})' if names else ''} to "
        "from_params, or fit it to data."
    )


def params_from_moments(dist: Any, mean: Any, sd: Any, gamma: Any) -> Any:
    """The parameters of ``dist``, moved by ``gamma``, with this mean and
    standard deviation; a refusal where there are none, or more than one.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._from_moments import (
    ...     params_from_moments,
    ... )
    >>> params_from_moments(sp.Gamma, 100, 50, None).tolist()
    [4.0, 0.04]
    """
    family = family_of(dist)
    two, one = _TWO.get(family), _ONE.get(family)
    if two is None and one is None:
        raise _refusal(dist)
    m = _number("mean", mean)
    given = ""
    if gamma is not None:
        moved = _number("gamma", gamma)
        given, m = f" less gamma={moved:g}", m - moved
    if sd is not None:
        sd = _number("sd", sd)
        if not sd > 0:
            raise ValueError(f"from_moments: sd must be above 0; got sd={sd}.")
    least = one.above if one is not None else 0.0
    if (one is not None or (two is not None and two.positive)) and not (
        m > least
    ):
        raise ValueError(
            f"from_moments: the mean of {dist.name}{given} must be above "
            f"{least:g}; got {m:g}."
        )
    with np.errstate(all="ignore"):
        if one is not None:
            implied = one.sd(m)
            if sd is not None and not abs(sd - implied) <= 1e-9 * implied:
                raise ValueError(
                    f"from_moments: {dist.name} has one parameter, which "
                    f"its mean fixes; with the mean {m:g} its standard "
                    f"deviation is {implied:.10g}, and not {sd:g}. Leave sd "
                    "out, or take a distribution with two parameters."
                )
            params = np.array([one.params(m)], dtype=float)
        else:
            assert two is not None
            if sd is None:
                raise ValueError(
                    f"from_moments: {dist.name} has two parameters, which "
                    "take a mean and a standard deviation; give sd too."
                )
            why = two.refuses(m, sd)
            if why is not None:
                raise ValueError(
                    f"from_moments: no {dist.name} has these moments: {why}."
                )
            params = np.asarray(two.params(m, sd), dtype=float)
    if not np.all(np.isfinite(params)):
        raise ValueError(
            f"from_moments: the parameters of {dist.name} with the mean "
            f"{m:g} and sd={sd} are past what a number holds. Give both in "
            "another unit."
        )
    return params
