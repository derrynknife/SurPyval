"""What a fitted Poisson process says of each unit's next failure beyond
its chance (``next_failure_sf``): the mean time to it. Methods of every
fitted Poisson process (``ParametricRecurrenceModel``), written here once.

The time to a unit's next failure from its age :math:`a` has the survival
function :math:`S(x) = \\exp(-[\\Lambda(a + x) - \\Lambda(a)])` (each
failure is a minimal repair). Where the expected number of failures over
all time, :math:`\\Lambda(\\infty)`, is finite, the unit may never fail
again, with the chance :math:`\\exp(-[\\Lambda(\\infty) - \\Lambda(a)])`,
and the mean time to its next failure is infinite. Otherwise the mean is
:math:`\\int_0^\\infty S(x)\\,dx`, in closed form for the models that have
one, and by quadrature for the others.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.special import exp1, gamma, gammaincc

#: Below this the scaled upper incomplete gamma is worked out from
#: scipy's regularised one (exact to its rounding there); at and above it
#: by its continued fraction, which never overflows.
_DIRECT = 30.0


def scaled_upper_gamma(s: float, u: ArrayLike) -> np.ndarray:
    """:math:`e^u \\Gamma(s, u)` for ``s >= 0`` and ``u >= 0`` (``s = 0``
    is :math:`e^u E_1(u)`), without overflow for a large ``u``.

    Below ``u = 30`` from scipy's ``gammaincc`` (or ``exp1``); from 30 on
    by the continued fraction of :math:`\\Gamma(s, u)`, :math:`e^{-u} u^s /
    (u + 1 - s - 1 (1 - s) / (u + 3 - s - \\dots))`, run until a term
    changes it by less than ``1e-16``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent.parametric.next_failure_answers import (
    ...     scaled_upper_gamma,
    ... )
    >>> scaled_upper_gamma(1.0, [0.0, 5.0, 100.0])
    array([1., 1., 1.])
    >>> round(float(scaled_upper_gamma(0.0, 1000.0)) * 1000.0, 6)  # ~ 1/u
    0.999002
    """
    u = np.asarray(u, dtype=float)
    out = np.empty(u.shape)
    flat_u, flat = u.reshape(-1), out.reshape(-1)
    for i, value in enumerate(flat_u):
        if value < _DIRECT:
            if s == 0:
                flat[i] = np.inf if value == 0 else np.exp(value) * exp1(value)
            else:
                flat[i] = np.exp(value) * gammaincc(s, value) * gamma(s)
            continue
        # The continued fraction (modified Lentz) of e^u u^-s Gamma(s, u)
        tiny = 1e-300
        b = value + 1.0 - s
        c = 1.0 / tiny
        d = 1.0 / b
        h = d
        for k in range(1, 400):
            an = -k * (k - s)
            b += 2.0
            d = an * d + b
            d = tiny if abs(d) < tiny else d
            c = b + an / c
            c = tiny if abs(c) < tiny else c
            d = 1.0 / d
            step = d * c
            h *= step
            if abs(step - 1.0) < 1e-16:
                break
        flat[i] = np.exp(s * np.log(value)) * h
    return out


def _power_law(now: np.ndarray, scale: float, shape: float) -> np.ndarray:
    """The mean time to the next event of :math:`\\Lambda(t) = (t /
    scale)^{shape}` from ``now``: :math:`(scale / shape) e^u \\Gamma(1 /
    shape, u)` with :math:`u = (now / scale)^{shape}`; at ``shape = 1`` it
    is ``scale`` (the HPP's 1 / rate) at every age."""
    with np.errstate(divide="ignore", over="ignore"):
        u = (now / scale) ** shape
    return scale / shape * scaled_upper_gamma(1.0 / shape, u)


def _crow_amsaa(now: np.ndarray, params: np.ndarray) -> np.ndarray:
    alpha, beta = params
    return _power_law(now, alpha, beta)


def _duane(now: np.ndarray, params: np.ndarray) -> np.ndarray:
    # cif = b x^alpha: the power law with shape alpha and scale b^(-1/alpha)
    shape, b = params
    return _power_law(now, b ** (-1.0 / shape), shape)


def _hpp(now: np.ndarray, params: np.ndarray) -> np.ndarray:
    return np.full(now.shape, 1.0 / params[0])


def _cox_lewis(now: np.ndarray, params: np.ndarray) -> np.ndarray:
    """:math:`\\lambda(t) = e^{\\alpha + \\beta t}`. For :math:`\\beta > 0`
    the mean is :math:`e^c E_1(c) / \\beta`, :math:`c = e^{\\alpha + \\beta
    a} / \\beta`; as :math:`\\beta` falls to 0, :math:`c` grows and
    :math:`e^c E_1(c) / \\beta` tends to :math:`1 / (\\beta c) = 1 /
    \\lambda(a)`, the constant rate's mean, with every digit (the continued
    fraction keeps them). For :math:`\\beta < 0` the expected number over
    all time is finite: the mean is infinite."""
    alpha, beta = params
    if beta < 0:
        return np.full(now.shape, np.inf)
    if beta == 0:
        return np.full(now.shape, np.exp(-alpha))
    with np.errstate(over="ignore"):
        c = np.exp(alpha + beta * now) / beta
    return scaled_upper_gamma(0.0, c) / beta


def _musa_okumoto(now: np.ndarray, params: np.ndarray) -> np.ndarray:
    """:math:`\\Lambda(t) = \\log(1 + \\lambda_0 \\theta t) / \\theta`:
    :math:`S(x) = (c / (c + \\lambda_0 \\theta x))^{1/\\theta}`, :math:`c =
    1 + \\lambda_0 \\theta a`, whose integral is :math:`c / (\\lambda_0 (1
    - \\theta))` for :math:`\\theta < 1` and infinite from 1 on: the
    expected number of failures grows without limit, yet the mean time to
    the next one is infinite."""
    lambda0, theta = params
    if theta >= 1:
        return np.full(now.shape, np.inf)
    return (1.0 + lambda0 * theta * now) / (lambda0 * (1.0 - theta))


#: The mean in closed form, by the model's name.
_CLOSED = {
    "Homogeneous Poisson Process": _hpp,
    "Crow-AMSAA": _crow_amsaa,
    "Duane": _duane,
    "Cox-Lewis": _cox_lewis,
    "Musa-Okumoto": _musa_okumoto,
}

#: Where the expected failures ahead pass this, the chance of no failure
#: is below e^-45 (3e-20): the quadrature stops there.
_FAR = 45.0


class NextFailureAnswersMixin:
    """The mean time to each unit's next failure, and its chance of none."""

    dist: Any
    params: np.ndarray
    _ages: Callable

    def next_failure_mean(self, age: ArrayLike | None = None) -> np.ndarray:
        """
        The mean time to each unit's next failure, ahead of its age: the
        integral of :meth:`next_failure_sf` over all time ahead.

        It is infinite where the model expects a finite number of failures
        over all time (``GoelOkumoto``, ``YamadaDelayedS``,
        ``InflectionS``, ``RayleighDefects``, a ``CoxLewis`` with a
        falling intensity): the unit may never fail again, with the chance
        :meth:`next_failure_none`. It is infinite too for a
        ``MusaOkumoto`` with :math:`\\theta \\ge 1`, whose expected count
        grows without limit, but so slowly that the time to the next
        failure has no mean. It is in closed form for ``HPP``,
        ``CrowAMSAA``, ``Duane``, ``CoxLewis`` and ``MusaOkumoto``, and
        found by quadrature for the others.

        Parameters
        ----------
        age : array_like, optional
            Each unit's time now (since new), as for
            :meth:`next_failure_sf`. By default the units are the fitted
            data's items, each at the end of its observation.

        Returns
        -------
        numpy.ndarray
            One mean per unit.

        Examples
        --------
        A homogeneous Poisson process has no memory: :math:`1 / \\lambda`
        at every age. A Crow-AMSAA process with a rising intensity waits
        less the older the unit:

        >>> from surpyval.recurrent import HPP, CrowAMSAA, GoelOkumoto
        >>> HPP.from_params([0.1]).next_failure_mean(age=[0.0, 50.0])
        array([10., 10.])
        >>> CrowAMSAA.from_params([10, 2.0]).next_failure_mean(
        ...     age=[0.0, 10.0, 100.0]).round(4)
        array([8.8623, 3.7894, 0.4975])
        >>> GoelOkumoto.from_params([30, 0.01]).next_failure_mean(age=[200.0])
        array([inf])
        """
        return self._next_mean(
            self._ages(age), np.asarray(self.params, dtype=float)
        )

    def next_failure_none(self, age: ArrayLike | None = None) -> np.ndarray:
        """
        The chance that each unit never fails again after its age,
        :math:`\\exp(-[\\Lambda(\\infty) - \\Lambda(a)])`: the limit of
        :meth:`next_failure_sf` far ahead. It is 0 where the model expects
        failures without limit, and above 0 where it expects a finite
        number over all time (a growth model: the faults left may all be
        found already).

        Examples
        --------
        >>> from surpyval.recurrent import GoelOkumoto, CrowAMSAA
        >>> GoelOkumoto.from_params([30, 0.01]).next_failure_none(
        ...     age=[200.0, 400.0, 600.0]).round(4)
        array([0.0172, 0.5773, 0.9283])
        >>> CrowAMSAA.from_params([10, 1.5]).next_failure_none(age=[5.0])
        array([0.])
        """
        now = self._ages(age)
        params = np.asarray(self.params, dtype=float)
        with np.errstate(all="ignore"):
            total = float(self.dist.cif(np.inf, *params))
            if not np.isfinite(total):
                return np.zeros(now.shape)
            left = total - np.asarray(self.dist.cif(now, *params), float)
        return np.exp(-np.maximum(left, 0.0))

    def _next_mean(self, now: np.ndarray, params: np.ndarray) -> np.ndarray:
        """:meth:`next_failure_mean` at the parameters ``params``."""
        closed = _CLOSED.get(self.dist.name)
        if closed is not None:
            return np.asarray(closed(now, params), dtype=float)
        with np.errstate(all="ignore"):
            total = float(self.dist.cif(np.inf, *params))
        if np.isfinite(total):
            return np.full(now.shape, np.inf)
        return np.array([self._integrated_mean(a, params) for a in now])

    def _integrated_mean(self, now: float, params: np.ndarray) -> float:
        """The integral of :math:`\\exp(-[\\Lambda(a + x) - \\Lambda(a)])`
        over ``x``, for a model with no closed form: out to where the
        expected failures ahead pass ``_FAR`` (45), which is found by
        doubling from the time of the first expected failure. Past it the
        chance of no failure is below 3e-20. Where the count ahead then
        gains at least ``2 log 2`` more by twice that time, the chance falls
        at least as fast as :math:`x^{-2}` there, and what is left is below
        3e-20 times the stretch: nothing to the mean. (A power law of any
        shape above 0.05 does that.) A count ahead that grows more slowly,
        like a logarithm, may have no mean at all, and is refused."""

        def ahead(x: float) -> float:
            with np.errstate(all="ignore"):
                return float(
                    self.dist.cif(now + x, *params)
                    - self.dist.cif(now, *params)
                )

        end = 1.0
        with np.errstate(all="ignore"):
            first = (
                float(
                    self.dist.inv_cif(
                        float(self.dist.cif(now, *params)) + 1.0, *params
                    )
                )
                - now
            )
        if np.isfinite(first) and first > 0:
            end = first
        for _ in range(200):
            if ahead(end) >= _FAR:
                break
            end *= 2.0
        else:
            raise ValueError(
                "The {} model's expected failures ahead of age {:g} do "
                "not reach {:g} in any time this can search, so the mean "
                "time to the next failure cannot be found; use "
                "next_failure_qf for its quantiles.".format(
                    self.dist.name, now, _FAR
                )
            )
        if ahead(2.0 * end) - ahead(end) < 2.0 * np.log(2.0):
            raise ValueError(
                "The {} model's expected failures ahead of age {:g} grow "
                "more slowly than the time, so the mean time to the next "
                "failure may not exist; use next_failure_qf for its "
                "quantiles.".format(self.dist.name, now)
            )
        value, _ = quad(
            lambda x: np.exp(-ahead(x)),
            0.0,
            end,
            limit=200,
            epsabs=0.0,
            epsrel=1e-11,
        )
        return float(value)
