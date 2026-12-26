"""What a fitted Poisson process says of each unit's next failure beyond
its chance (``next_failure_sf``): the mean time to it, the chance of none,
bounds on its quantiles and its mean, and all of these in one call
(``next_failure``). Methods of every fitted Poisson process
(``ParametricRecurrenceModel``), written here once.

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

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import exp1, gamma, gammaincc
from scipy.stats import norm

from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.parametric.counting_process import law_name
from surpyval.utils.linalg import bound_signs, delta_method_se, finite_pinv
from surpyval.utils.validation import (
    BOUNDS,
    canonical_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import (
    caller_stacklevel,
    collecting_warnings,
    ignoring_warnings,
)

#: Below this the scaled upper incomplete gamma is worked out from
#: scipy's regularised one (exact to its rounding there); at and above it
#: by its continued fraction, which never overflows.
_DIRECT = 30.0


def upper_gamma_fraction(s: float, u: float) -> float:
    """:math:`e^u u^{-s} \\Gamma(s, u)` by the continued fraction of
    :math:`\\Gamma(s, u)` (modified Lentz), for a ``u`` of 30 or more or
    far past ``s``. It is of the order of :math:`1 / u` where
    :math:`u^s`, its other factor, can pass the largest double."""
    tiny = 1e-300
    b = u + 1.0 - s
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
    return h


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
        flat[i] = np.exp(s * np.log(value)) * upper_gamma_fraction(s, value)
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

#: The families whose expected number of failures over all time is
#: finite at every parameter: the mean time to the next failure is
#: infinite at every parameter, and so are its bounds.
_FINITE_COUNT = frozenset(
    {
        "Goel-Okumoto",
        "Yamada delayed S-shaped",
        "Inflection S-shaped",
        "Rayleigh defects",
    }
)

#: Where a closed form's mean turns infinite: the parameter's position,
#: and whether it is infinite at and above a value (Musa-Okumoto's
#: theta of 1) or strictly below it (a Cox-Lewis slope below 0).
_EDGE = {"Musa-Okumoto": (1, "above", 1.0), "Cox-Lewis": (1, "below", 0.0)}

#: The side of the expected failures ahead whose bound is a time's bound
_OPPOSITE = {"two-sided": "two-sided", "lower": "upper", "upper": "lower"}

#: Steps of 4 in the search for the time at which a bound on the
#: expected failures ahead reaches a level: 4^60 (1e36) times the
#: estimate's own time either way
_STEPS = 60

#: Halvings of the bracket, on the log of the time: to below a double's
#: rounding
_HALVINGS = 64


def _whitened(covariance: np.ndarray) -> np.ndarray:
    """A matrix ``L`` such that ``theta + L z`` steps about one standard
    error for a ``z`` of length 1: the identity where the covariance gives
    none."""
    try:
        values, vectors = np.linalg.eigh(finite_pinv(covariance))
    except np.linalg.LinAlgError:
        return np.eye(len(covariance))
    return vectors / np.sqrt(np.maximum(values, 1e-10))


class NextFailureAnswersMixin:
    """The mean time to each unit's next failure, and its chance of none."""

    dist: Any
    params: np.ndarray
    _mle: np.ndarray
    _ages: Callable
    _next_gaps: Callable
    covariance: Callable
    _neg_ll: Callable
    _check_inference: Callable
    _check_has_data: Callable
    _bound_kind: Callable
    _function_cb: Callable
    _gained_cb: Callable
    _param_cb_methods: Callable
    _hpp_exact_cb: Callable
    next_failure_sf: Callable
    next_failure_sf_cb: Callable
    next_failure_qf: Callable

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
        closed = _CLOSED.get(law_name(self.dist))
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

        # A model that knows the whole integral gives it (the spline, whose
        # tail is a power law's); at parameters of no process, where a
        # bound's search can step, there is none
        whole = getattr(self.dist, "_mean_ahead", None)
        if whole is not None:
            value = whole(now, params)
            return float("nan") if value is None else float(value)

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

    # -- bounds -------------------------------------------------------------

    def _next_kind(self, name: str, method: Any) -> str:
        """The ``method`` of the bound ``name``, checked as ``mtbf_cb``
        checks its own: ``"wald"``, ``"exact"`` for an HPP, the
        likelihood ratio and the bootstraps."""
        offered = self._param_cb_methods()
        if canonical_bound_method(method, offered) != "exact":
            # (so that the method a refusal names is one this model has)
            self._check_inference()
        return self._bound_kind(name, method, offered)

    def _quantile_at(
        self, start: np.ndarray, level: np.ndarray, params: np.ndarray
    ) -> np.ndarray:
        """The time ahead of ``start`` by which the failures expected
        reach ``level`` (both flat, of one length) at the parameters
        ``params``: :math:`\\Lambda^{-1}(\\Lambda(t) + h) - t`, ``inf``
        where the failures still to come over all time are fewer."""
        with np.errstate(all="ignore"):
            base = np.asarray(self.dist.cif(start, *params), dtype=float)
            total = float(self.dist.cif(np.inf, *params))
            reached = np.asarray(
                self.dist.inv_cif(base + level, *params), dtype=float
            )
        out = np.maximum(reached - start, 0.0)
        return np.where(total - base <= level, np.inf, out)

    def _left_band(
        self, start: np.ndarray, tail: float, side: str
    ) -> np.ndarray:
        """The delta method's one-sided bound (at ``tail``) on the log of
        the failures still to come after ``start`` over all time, as an
        expected count: the limit far ahead of :meth:`_gained_cb`'s
        bound on the failures expected in a stretch."""

        def log_left(params: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                return np.log(
                    float(self.dist.cif(np.inf, *params))
                    - np.asarray(self.dist.cif(start, *params), dtype=float)
                )

        with np.errstate(all="ignore"):
            centre = log_left(self._mle)
            se = delta_method_se(log_left, self._mle, self.covariance(), True)
            z = norm.ppf(1.0 - tail) * (1.0 if side == "upper" else -1.0)
            return np.exp(centre + z * se)

    def _scale_of(
        self, start: np.ndarray, level: np.ndarray, params: np.ndarray
    ) -> np.ndarray:
        """A time of each unit's own size at ``params`` for a search: the
        quantile asked for where it is finite, else the time by which
        half of the failures still to come are expected, else 1."""
        scale = self._quantile_at(start, level, params)
        with np.errstate(all="ignore"):
            base = np.asarray(self.dist.cif(start, *params), dtype=float)
            total = float(self.dist.cif(np.inf, *params))
            half = self._quantile_at(start, 0.5 * (total - base), params)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, half)
        return np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)

    def _wald_reach(
        self,
        start: np.ndarray,
        level: np.ndarray,
        tail: float,
        side: str,
    ) -> np.ndarray:
        """The time ahead of ``start`` at which the delta method's bound
        on the ``side`` (at ``tail``) of the failures expected ahead,
        :meth:`_gained_cb`'s, reaches ``level``; ``inf`` where it never
        does. Bracketed by steps of 4 from the estimate's own time, then
        halved on the log of the time."""
        out = np.full(start.size, np.inf)
        with np.errstate(all="ignore"):
            total = float(self.dist.cif(np.inf, *self._mle))
        open_ = np.ones(start.size, dtype=bool)
        if np.isfinite(total):
            # far ahead the bound tends to that on the failures left
            open_ = self._left_band(start, tail, side) > level
        if not open_.any():
            return out
        begin, target = start[open_], level[open_]

        def band(x: np.ndarray, at: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                return np.asarray(
                    self._gained_cb(begin[at], x, tail, side), dtype=float
                )

        x = self._scale_of(begin, target, self._mle)
        every = np.arange(begin.size)
        above = band(x, every) >= target
        lo, hi = x.copy(), x.copy()
        # those at or above the level at x: step down until below it
        at = every[above]
        for _ in range(_STEPS):
            if at.size == 0:
                break
            lo[at] = lo[at] / 4.0
            still = band(lo[at], at) >= target[at]
            hi[at[still]] = lo[at[still]]
            at = at[still]
        # those below it: step up until at or above it
        at = every[~above]
        for _ in range(_STEPS):
            if at.size == 0:
                break
            hi[at] = 4.0 * hi[at]
            short = band(hi[at], at) < target[at]
            lo[at[short]] = hi[at[short]]
            at = at[short]
        found = np.ones(begin.size, dtype=bool)
        found[at] = False
        at = every[found]
        for _ in range(_HALVINGS):
            if at.size == 0:
                break
            mid = np.sqrt(lo[at] * hi[at])
            up = band(mid, at) >= target[at]
            hi[at[up]] = mid[up]
            lo[at[~up]] = mid[~up]
        result = np.full(begin.size, np.inf)
        result[found] = np.sqrt(lo[found] * hi[found])
        out[open_] = result
        return out

    def _qf_cb(
        self,
        start: np.ndarray,
        level: np.ndarray,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> np.ndarray:
        """:meth:`next_failure_qf_cb` on the flat pairs of ``start`` and
        ``level`` (the failures expected ahead, :math:`-\\log(1 - p)`,
        each above 0 and finite)."""
        if method == "exact":
            return np.asarray(
                self._hpp_exact_cb(
                    lambda rate: level / rate,
                    alpha_ci,
                    bound,
                    "next_failure_qf_cb",
                    rising=False,
                ),
                dtype=float,
            )
        if method == "wald":
            tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
            sides = ("lower", "upper") if bound == "two-sided" else (bound,)
            found = [
                self._wald_reach(start, level, tail, _OPPOSITE[side])
                for side in sides
            ]
            return (
                np.stack(found, axis=-1) if bound == "two-sided" else found[0]
            )
        at = np.arange(start.size, dtype=float)
        if method == "lr":
            return self._lr_of_time(
                lambda k, params: self._quantile_at(
                    start[k], level[k], params
                ),
                self._scale_of(start, level, self._mle),
                at,
                alpha_ci,
                bound,
            )

        def quantile(k: np.ndarray, params: np.ndarray) -> np.ndarray:
            k = np.asarray(k, dtype=int)
            return self._quantile_at(start[k], level[k], params)

        return np.asarray(
            self._function_cb(
                quantile, at, alpha_ci, bound, method, n_boot, random_state
            ),
            dtype=float,
        )

    def _lr_of_time(
        self,
        time: Callable,
        scale: np.ndarray,
        at: np.ndarray,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        """The likelihood-ratio bound(s) on the positive ``time(k,
        params)`` (``inf`` allowed) at each position ``k`` of ``at``: its
        extremes over the region, searched on :math:`-s / time` (``s``
        the position's ``scale``), which is finite where the time is
        ``inf`` (there 0), so a region that holds parameters with an
        infinite time gives an upper bound of ``inf``, and an infinite
        time at the estimate still has a lower bound to find."""
        from . import _bounds

        def f(k: np.ndarray, params: np.ndarray) -> np.ndarray:
            k = np.asarray(k, dtype=int)
            with np.errstate(all="ignore"):
                return np.exp(-scale[k] / time(k, params))

        cb = np.asarray(
            _bounds.lr_function_cb(self, f, at, alpha_ci, bound), dtype=float
        )
        k = np.asarray(at, dtype=int)
        s = scale[k][:, None] if bound == "two-sided" else scale[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            # (exp(-s / time) of 1 is a time of inf)
            return np.where(cb >= 1.0, np.inf, -s / np.log(cb))

    def _lr_of_finite_time(
        self, time: Callable, at: np.ndarray, alpha_ci: float, bound: str
    ) -> np.ndarray:
        """:meth:`_lr_of_time` for a time that is finite at every parameter
        but can be 1e20 times its estimate or more in the region (a
        ``SplineNHPP``'s mean, as its last slope nears 0).

        Three searches, as each stops short on some data where the others
        do not, and each end is the furthest of them: that of
        :meth:`_lr_of_time`, whose function is flat to a double at the far
        end of such a region; one on a function nearly linear in the last
        slope there (with ``L = log(1 + time / estimate)``, ``log L - 1``
        for ``L`` up to 1 and ``-1 / L`` past it, joining with one value and
        one slope); and a constrained search along the splines that stop
        rising somewhere (:meth:`_along_the_edge`). A 0 or ``inf`` from the
        first two is rounding, not a time. An end that only one search came
        to is said to be unconfirmed."""
        from . import _bounds

        k = np.asarray(at, dtype=int)
        scale = np.asarray(time(at, self._mle), dtype=float)

        def far(k: np.ndarray, params: np.ndarray) -> np.ndarray:
            k = np.asarray(k, dtype=int)
            with np.errstate(all="ignore"):
                size = np.log1p(time(k, params) / scale[k])
                return np.where(
                    size <= 1.0, size * np.exp(-1.0), np.exp(-1.0 / size)
                )

        sides = ("lower", "upper") if bound == "two-sided" else (bound,)
        shape = (k.size, len(sides))
        with collecting_warnings() as said:
            near = np.asarray(
                self._lr_of_time(time, scale, at, alpha_ci, bound), float
            ).reshape(shape)
            cb = np.asarray(
                _bounds.lr_function_cb(self, far, at, alpha_ci, bound), float
            ).reshape(shape)
        with np.errstate(all="ignore"):
            size = np.where(cb <= np.exp(-1.0), cb * np.e, -1.0 / np.log(cb))
            other = scale[k][:, None] * np.expm1(size)
        alpha, _ = bound_signs(alpha_ci, bound)
        highest = self._neg_ll(self._mle) + 0.5 * norm.ppf(1.0 - alpha) ** 2
        edge = np.empty(shape)
        for row, i in enumerate(k):

            def one(params: np.ndarray, i: int = int(i)) -> float:
                return float(time(np.array([i]), params)[0])

            for col, side in enumerate(sides):
                edge[row, col] = self._along_the_edge(
                    one, highest, side == "upper"
                )
        # (0 and inf of the first two are an underflow, not a time)
        found = np.stack(
            [
                np.where((v > 0) & np.isfinite(v), v, np.nan)
                for v in (near, other)
            ]
            + [edge]
        )
        up = np.array([side == "upper" for side in sides])
        ends = np.where(
            up,
            np.fmax.reduce(found, axis=0),
            np.fmin.reduce(found, axis=0),
        )
        with np.errstate(all="ignore"):
            met = np.abs(np.log(found) - np.log(ends)) < 1e-3
            met |= found == ends
        # (a time past the largest double was met at a point of the region)
        alone = (met.sum(axis=0) < 2) & np.isfinite(ends)
        if alone.any():
            warnings.warn(
                "The likelihood-ratio bound is the furthest that its "
                f"searches found at {int(alone.sum())} of the {alone.size} "
                "ends, but only one of them went that far, so it is not "
                "confirmed as the region's extreme. Use "
                "method='parametric_bootstrap'.",
                stacklevel=caller_stacklevel(),
            )
        # the searches' own warnings: not that one of them stopped short,
        # which the others answer, nor that it found no end, where another
        # did
        for w in said:
            text = str(w.message)
            if "not confirmed" in text or (
                "could not be found" in text and not np.isnan(ends).any()
            ):
                continue
            warnings.warn(
                w.message, w.category, stacklevel=caller_stacklevel()
            )
        return ends if bound == "two-sided" else ends[:, 0]

    def _along_the_edge(
        self, time: Callable, highest: float, upper: bool
    ) -> float:
        """The greatest (``upper``) or least ``time(params)`` found over the
        parameters whose negative log-likelihood is at most ``highest`` and
        whose spline rises: a constrained search (SLSQP) from the estimate
        and from four places about it, in steps of about a standard error.
        A step onto a spline that falls is drawn back towards the estimate
        until it rises, so the search can run along that edge. ``nan`` if
        no point of the region has a time above 0."""
        dist: Any = self.dist
        rows = dist._slope_rows()
        steps = _whitened(np.asarray(self.covariance(), dtype=float))
        slopes = rows @ self._mle
        scale = time(self._mle)
        sign = 1.0 if upper else -1.0
        size = len(self._mle)
        best = [-np.inf]
        where = [np.zeros(size)]

        def draw_back(z: np.ndarray, rows: np.ndarray) -> np.ndarray:
            """``z`` drawn towards 0 until the slope at each of ``rows``
            is 1e-10 of its value at the estimate or more."""
            there = rows @ self._mle
            now = rows @ (self._mle + steps @ z)
            low = now < 1e-10 * there
            if not low.any():
                return z
            share = (1.0 - 1e-10) * there[low] / (there - now)[low]
            return z * float(np.min(share))

        def pull(z: np.ndarray) -> np.ndarray:
            z = draw_back(z, rows)
            # the lowest slope can lie between the times of ``rows``
            for _ in range(20):
                lowest, t = dist._lowest_slope(self._mle + steps @ z)
                if lowest > 0:
                    break
                z = draw_back(z, dist._slope_rows(np.array([np.log(t)])))
            return z

        def rise(z: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                value = self._neg_ll(self._mle + steps @ pull(z))
            return highest - value if np.isfinite(value) else -1e6

        def reached(z: np.ndarray) -> float:
            """The time's log, towards the end searched; keeps the
            furthest in the region."""
            params = self._mle + steps @ pull(z)
            with np.errstate(all="ignore"):
                value = time(params)
                if not value > 0:
                    return -800.0
                reach = sign * float(np.log(value))
                if reach > best[0] and self._neg_ll(params) <= highest:
                    best[0], where[0] = reach, pull(z)
            return min(reach, 800.0)

        # Two objectives of one order, so of one end. The time's log
        # climbs well where the time is of the data's size. Where it is
        # 1e10 times that, as the last slope nears 0, the log is far too
        # steep: -1 / L of L = log(1 + time / estimate) is then nearly
        # linear in that slope (below L = 1 it joins log L - 1)
        def by_log(z: np.ndarray) -> float:
            return -reached(z)

        def by_flat(z: np.ndarray) -> float:
            value = float(np.exp(sign * reached(z)))
            with np.errstate(all="ignore"):
                big = float(np.log1p(value / scale))
                climbed = np.log(big) - 1.0 if big <= 1.0 else -1.0 / big
            return -sign * float(max(climbed, -800.0))

        conditions = [
            {"type": "ineq", "fun": rise},
            {
                "type": "ineq",
                "fun": lambda z: rows @ (self._mle + steps @ z) / slopes,
                "jac": lambda z: rows @ steps / slopes[:, None],
            },
        ]
        directions = np.random.default_rng(0).standard_normal((4, size))
        starts = [np.zeros(size)]
        starts += [0.8 * u / np.linalg.norm(u) for u in directions]

        def climb(toward: Callable, z: np.ndarray) -> None:
            with ignoring_warnings():
                minimize(
                    toward,
                    z,
                    method="SLSQP",
                    constraints=conditions,
                    options={"ftol": 1e-10, "maxiter": 200},
                )

        def inside(z: np.ndarray) -> np.ndarray:
            """``z``, or the furthest along the way to it that is in the
            region (the solver stops a hair outside)."""
            z = pull(z)
            if rise(z) >= 0:
                return z
            low, high = 0.0, 1.0
            for _ in range(50):
                share = 0.5 * (low + high)
                if rise(share * z) >= 0:
                    low = share
                else:
                    high = share
            return low * z

        if upper:
            # The time is longest where the last slope is least, which is
            # linear in the coefficients: in a convex region (units watched
            # from the start) that point is found from anywhere
            last = rows[-1] / slopes[-1]

            def by_last_slope(z: np.ndarray) -> float:
                return float(last @ (self._mle + steps @ z))

            z = np.zeros(size)
            for _ in range(10):
                before = by_last_slope(z)
                with ignoring_warnings():
                    z = inside(
                        minimize(
                            by_last_slope,
                            z,
                            jac=lambda z: last @ steps,
                            method="SLSQP",
                            constraints=conditions,
                            options={"ftol": 1e-10, "maxiter": 200},
                        ).x
                    )
                if not by_last_slope(z) < 0.999 * before:
                    break
            starts.append(z)
        for z in starts:
            z = inside(z)
            reached(z)
            climb(by_log, z)
        if upper:
            climb(by_flat, starts[-1])
        # and on from the furthest point, while that goes further
        for _ in range(10):
            before = best[0]
            climb(by_flat, where[0])
            climb(by_log, where[0])
            if not best[0] > before + 1e-5:
                break
        return float(np.exp(sign * best[0])) if best[0] > -np.inf else np.nan

    @wald_needs_a_maximum
    def next_failure_qf_cb(
        self,
        p: ArrayLike,
        age: ArrayLike | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_qf`, the time ahead of
        each unit's age by which it has its next failure with probability
        ``p``. A time is a life: its lower bound is the cautious one
        (``bound="lower"``: the unit runs at least that long with
        confidence ``1 - alpha_ci`` before its next failure, with
        probability ``1 - p``).

        A time is the quantile at the parameters where they give one. A
        process with a finite number of failures over all time may leave
        fewer to come than ``p`` needs (:meth:`next_failure_none` above
        ``1 - p``): the time is then ``inf``, and parameters, or refits,
        with such a time count as ``inf``; none is left out. So an upper
        bound of ``inf`` says the data do not rule out that the unit
        never reaches ``p``.

        Parameters
        ----------
        p : array_like
            Probabilities in [0, 1]; ``p = 0`` gives bounds of 0 and ``p
            = 1`` of ``inf``; a value outside gives ``nan``, with a
            warning.
        age : array_like, optional
            Each unit's time now. By default the fitted data's items, each
            at the end of its observation.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            The side of the time.
        method : str, optional
            One of ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` and
            ``'parametric_bootstrap'``, and ``'exact'`` for an ``HPP``.
            ``'wald'`` (the default): :meth:`next_failure_sf_cb`'s bounds
            inverted. The time is that at which the failures expected
            ahead, :math:`\\Lambda(t + x) - \\Lambda(t)`, reach
            :math:`-\\log(1 - p)`; the lower bound is where the delta
            method's upper bound on them (on their log) does, and the
            upper bound where its lower bound does, ``inf`` where that
            never does. So a lower bound on the time is where
            :meth:`next_failure_sf_cb`'s lower bound is ``1 - p``.
            ``'lr'``: the least and greatest time over the
            likelihood-ratio region of the parameters (the time at which
            :meth:`next_failure_sf_cb`'s likelihood-ratio bound is ``1 -
            p``). ``'bootstrap'``, ``'bca'``, ``'parametric_bootstrap'``:
            the intervals of the refits' own times. ``'exact'``: an
            HPP's time is :math:`-\\log(1 - p) / \\lambda`, at the ends of
            the rate's exact interval (``param_cb``).
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------
        numpy.ndarray
            The shape of :meth:`next_failure_qf`'s result, with a last
            axis of ``[lower, upper]`` for two-sided bounds.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GoelOkumoto
        >>> weeks = np.arange(8.0)
        >>> x = np.column_stack([weeks, weeks + 1])
        >>> model = GoelOkumoto.fit(
        ...     x, c=[2] * 8, n=[12, 9, 8, 5, 4, 4, 2, 1]
        ... )
        >>> model.next_failure_qf(0.5, age=[8.0]).round(3)
        array([0.517])
        >>> model.next_failure_qf_cb(0.5, age=[8.0]).round(3)
        array([[0.212, 1.499]])

        The lower bound is where :meth:`next_failure_sf_cb`'s lower bound
        is 0.5:

        >>> lower = model.next_failure_qf_cb(0.5, age=[8.0])[0, 0]
        >>> model.next_failure_sf_cb(lower, age=[8.0]).round(6)[:, 0]
        array([0.5])

        A 90% chance is beyond reach at some parameters the data allow
        (the faults left may be fewer than it needs):

        >>> model.next_failure_qf_cb(0.9, age=[8.0]).round(3)
        array([[0.732,   inf]])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._next_kind("next_failure_qf_cb", method)
        warn_past_tested(alpha_ci, method)
        values = np.asarray(p, dtype=float)
        outside = warn_outside_unit_interval(values, "next_failure_qf_cb")
        flat = np.where(outside, np.nan, values).reshape(-1)
        now = self._ages(age)
        start = np.repeat(now, flat.size)
        prob = np.tile(flat, now.size)
        width: tuple[int, ...] = (2,) if bound == "two-sided" else ()
        out = np.full((start.size,) + width, np.nan)
        out[prob == 0] = 0.0
        out[prob == 1] = np.inf
        inside = (prob > 0) & (prob < 1)
        if inside.any():
            out[inside] = self._qf_cb(
                start[inside],
                -np.log1p(-prob[inside]),
                alpha_ci,
                bound,
                method,
                n_boot,
                random_state,
            )
        out = out.reshape((now.size, flat.size) + width)
        return out[:, 0] if values.ndim == 0 else out

    @wald_needs_a_maximum
    def next_failure_mean_cb(
        self,
        age: ArrayLike | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_mean`, the mean time to
        each unit's next failure. A time is a life: its lower bound is the
        cautious one (``bound="lower"``).

        Where the mean is infinite at some parameters (every parameter
        of a process with a finite number of failures over all time; a
        ``MusaOkumoto`` with :math:`\\theta \\ge 1`; a ``CoxLewis`` with a
        slope below 0), those parameters, or refits, count with a mean of
        ``inf``: the upper bound is ``inf`` where the region of the
        parameters holds some.

        Parameters
        ----------
        age : array_like, optional
            Each unit's time now. By default the fitted data's items, each
            at the end of its observation.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            The side of the mean.
        method : str, optional
            One of ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` and
            ``'parametric_bootstrap'``, and ``'exact'`` for an ``HPP``.
            ``'wald'`` (the default): the delta method on the log of the
            mean; its upper bound is ``inf`` where the Wald region (the
            ellipsoid of the parameters within the normal quantile of the
            estimate) reaches parameters with an infinite mean
            (:math:`\\hat\\theta` plus its quantile's multiple of its
            standard error at 1 or above for a ``MusaOkumoto``, a slope's
            below 0 for a ``CoxLewis``). Where the mean is infinite at the
            estimate, both bounds are ``inf`` for a process with a finite
            number of failures at every parameter; otherwise the delta
            method has no value to work from, and the bounds are ``nan``,
            with a warning (as a likelihood-ratio bound is where its
            function is not finite at the estimate): use ``'lr'``, whose
            greatest mean is then ``inf``. ``'lr'``: the least and
            greatest mean over the
            likelihood-ratio region. The bootstraps: the intervals of the
            refits' own means. ``'exact'``: an HPP's mean is :math:`1 /
            \\lambda`, at the ends of the rate's exact interval
            (``param_cb``).
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------
        numpy.ndarray
            One row per unit: ``[lower, upper]`` for two-sided bounds; a
            one-sided bound has one value per unit.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
        >>> c = [0] * 10 + [1]
        >>> model = CrowAMSAA.fit(x, c=c)
        >>> model.next_failure_mean().round(1)
        array([314.3])
        >>> model.next_failure_mean_cb(alpha_ci=0.1, bound="lower").round(1)
        array([167.9])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._next_kind("next_failure_mean_cb", method)
        warn_past_tested(alpha_ci, method)
        now = self._ages(age)
        if method == "exact":
            return np.asarray(
                self._hpp_exact_cb(
                    lambda rate: np.ones(now.size) / rate,
                    alpha_ci,
                    bound,
                    "next_failure_mean_cb",
                    rising=False,
                ),
                dtype=float,
            )
        if method == "wald":
            return self._mean_wald(now, alpha_ci, bound)
        at = np.arange(now.size, dtype=float)

        def mean(k: np.ndarray, params: np.ndarray) -> np.ndarray:
            return self._next_mean(now[np.asarray(k, dtype=int)], params)

        if method == "lr":
            if hasattr(self.dist, "_mean_ahead"):
                return self._lr_of_finite_time(mean, at, alpha_ci, bound)
            centre = self._next_mean(now, self._mle)
            scale = np.where(np.isfinite(centre), centre, 1.0)
            if not np.isfinite(centre).all():
                scale = np.where(
                    np.isfinite(centre),
                    centre,
                    self._scale_of(now, np.ones(now.size), self._mle),
                )
            return self._lr_of_time(mean, scale, at, alpha_ci, bound)
        return np.asarray(
            self._function_cb(
                mean, at, alpha_ci, bound, method, n_boot, random_state
            ),
            dtype=float,
        )

    def _mean_wald(
        self, now: np.ndarray, alpha_ci: float, bound: str
    ) -> np.ndarray:
        """:meth:`next_failure_mean_cb`'s delta-method bound(s)."""
        alpha, signs = bound_signs(alpha_ci, bound)
        z = norm.ppf(1.0 - alpha)
        centre = self._next_mean(now, self._mle)
        finite = np.isfinite(centre)
        out = np.full((now.size, signs.size), np.inf)
        if finite.any():

            def log_mean(params: np.ndarray) -> np.ndarray:
                with np.errstate(all="ignore"):
                    return np.log(self._next_mean(now[finite], params))

            with np.errstate(all="ignore"):
                se = delta_method_se(
                    log_mean, self._mle, self.covariance(), True
                )
                out[finite] = np.exp(
                    np.log(centre[finite])[:, None] + signs * z * se[:, None]
                )
            edge = _EDGE.get(law_name(self.dist))
            if edge is not None:
                k, way, value = edge
                with np.errstate(invalid="ignore"):
                    step = z * float(np.sqrt(self.covariance()[k, k]))
                far = (
                    self._mle[k] + step >= value
                    if way == "above"
                    else self._mle[k] - step < value
                )
                if far:
                    # the Wald region holds parameters with no mean
                    out[np.ix_(finite, signs > 0)] = np.inf
        base = getattr(self.dist, "base", self.dist).name
        unsure = ~finite & (base not in _FINITE_COUNT)
        if unsure.any():
            # (as lr_function_cb's bound is where its function is not
            # finite at the estimate: nan, saying so)
            out[unsure] = np.nan
            warnings.warn(
                f"The mean time to the next failure is infinite at the "
                f"estimate for {int(unsure.sum())} of the {now.size} "
                f"units, but finite at other parameters, so the delta "
                f"method has no value to work from: their Wald bounds are "
                f"nan. Use method='lr' for the least and the greatest mean "
                f"over the likelihood-ratio region (the greatest is inf).",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        return out if bound == "two-sided" else out[:, 0]

    # -- the one call -------------------------------------------------------

    def next_failure(
        self,
        age: ArrayLike | None = None,
        within: float | None = None,
        quantiles: ArrayLike = (0.1, 0.5, 0.9),
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> list[dict]:
        """
        What the model says of each unit's next failure, as plain data:
        one dictionary per unit, of numbers (``float('inf')`` where a time
        is never reached), lists and ``None``.

        The bounds are two-sided by default (95%), each as ``[lower,
        upper]``. For the cautious side of every answer ask for ``bound=
        "lower"`` (at ``alpha_ci=0.1``, a 90% one-sided bound): the times
        (``quantile_bounds``, ``mean_bound``) are then lower bounds, and
        the chance of failing within ``within`` (``p_within_bound``) an
        upper bound, as a life's are read. ``bound="upper"`` gives the
        other side of each.

        Parameters
        ----------
        age : array_like, optional
            Each unit's time now. By default the fitted data's items, each
            at the end of its observation (then each dictionary has the
            item's label too).
        within : float, optional
            A time ahead: the chance of a failure within it is given, and
            bounded. By default none is.
        quantiles : array_like, optional
            Probabilities of the quantiles of the time to the next
            failure (:meth:`next_failure_qf`). Default ``(0.1, 0.5,
            0.9)``.
        alpha_ci : float, optional
            The bounds' total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            The side of the times; the chance is bounded on the other
            side. Default ``'two-sided'``.
        method, n_boot, random_state : optional
            The kind of bound, as :meth:`next_failure_qf_cb`,
            :meth:`next_failure_mean_cb` and :meth:`next_failure_sf_cb`
            take it (``'wald'`` by default).

        Returns
        -------
        list of dict
            One per unit, with the keys ``age``; ``within``, ``p_within``
            and ``p_within_bound`` (``None`` without ``within``);
            ``quantiles`` and ``quantile_bounds`` (each a dictionary by
            probability); ``mean`` and ``mean_bound``;
            ``p_no_further_failure`` (:meth:`next_failure_none`); and
            ``alpha_ci``, ``bound`` and ``method``. With the fitted items,
            ``item`` too.

        Examples
        --------
        Goel-Okumoto with 30 faults in all and b = 0.01: at an age of 200
        a further failure is all but sure, and the median time to it is
        about 19; by 400 the chance of none is 0.58, so the median is
        never reached:

        >>> from surpyval.recurrent import GoelOkumoto
        >>> model = GoelOkumoto.from_params([30, 0.01])
        >>> early, late = model.next_failure(
        ...     age=[200.0, 400.0], within=50.0, quantiles=[0.5]
        ... )
        >>> round(early["quantiles"][0.5], 1), round(early["p_within"], 3)
        (18.7, 0.798)
        >>> late["quantiles"][0.5], round(late["p_no_further_failure"], 3)
        (inf, 0.577)

        Bounds need a fitted model (a model built by ``from_params`` has
        ``None`` for each, but an HPP's ``method="exact"``):

        >>> import numpy as np
        >>> weeks = np.arange(8.0)
        >>> x = np.column_stack([weeks, weeks + 1])
        >>> fitted = GoelOkumoto.fit(
        ...     x, c=[2] * 8, n=[12, 9, 8, 5, 4, 4, 2, 1]
        ... )
        >>> (unit,) = fitted.next_failure(
        ...     age=[8.0], quantiles=[0.5], alpha_ci=0.1, bound="lower"
        ... )
        >>> round(unit["quantiles"][0.5], 3), round(
        ...     unit["quantile_bounds"][0.5], 3)
        (0.517, 0.286)
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        # (the bounds, called from here, leave the warning to their caller)
        warn_past_tested(alpha_ci, method)
        now = self._ages(age)
        probs = np.atleast_1d(np.asarray(quantiles, dtype=float)).reshape(-1)
        params = np.asarray(self.params, dtype=float)
        times = self.next_failure_qf(probs, age=now)
        means = self._next_mean(now, params)
        none = self.next_failure_none(age=now)
        try:
            self._check_inference()
            bounded = True
        except ValueError:
            # (a model with no likelihood and no saved covariance, as
            # from_params builds: no bound, but an HPP's exact one)
            bounded = method == "exact"
        kw = {
            "alpha_ci": alpha_ci,
            "bound": bound,
            "method": method,
            "n_boot": n_boot,
            "random_state": random_state,
        }
        q_cb = m_cb = s_cb = None
        if bounded:
            q_cb = self.next_failure_qf_cb(probs, age=now, **kw)
            m_cb = self.next_failure_mean_cb(age=now, **kw)
        chance = None
        if within is not None:
            ahead = float(within)
            chance = 1.0 - self.next_failure_sf(ahead, age=now)
            if bounded and method == "exact":
                s_cb = self._hpp_exact_cb(
                    lambda rate: np.exp(-rate * ahead) * np.ones(now.size),
                    alpha_ci,
                    bound,
                    "next_failure",
                    rising=False,
                )
            elif bounded:
                # (a lower bound on a time is one on the reliability)
                s_cb = self.next_failure_sf_cb(ahead, age=now, **kw)
        labels = None
        if age is None:
            from surpyval.utils.model_data import event_data

            labels = np.unique(np.asarray(event_data(self).i)).tolist()

        def plain(value: Any) -> Any:
            if value is None:
                return None
            array = np.asarray(value, dtype=float)
            return array.tolist() if array.ndim else float(array)

        out = []
        for k, t in enumerate(now):
            row: dict[str, Any] = {}
            if labels is not None:
                row["item"] = labels[k]
            row["age"] = float(t)
            row["within"] = None if within is None else float(within)
            row["p_within"] = None if chance is None else float(chance[k])
            if s_cb is None:
                row["p_within_bound"] = None
            else:
                # the chance of failing is 1 - the reliability: its sides
                # swap
                kept = np.asarray(s_cb[k], dtype=float)
                row["p_within_bound"] = plain(
                    1.0 - (kept[::-1] if kept.ndim else kept)
                )
            row["quantiles"] = {
                float(p): float(times[k, j]) for j, p in enumerate(probs)
            }
            row["quantile_bounds"] = {
                float(p): None if q_cb is None else plain(q_cb[k, j])
                for j, p in enumerate(probs)
            }
            row["mean"] = float(means[k])
            row["mean_bound"] = None if m_cb is None else plain(m_cb[k])
            row["p_no_further_failure"] = float(none[k])
            row["alpha_ci"] = float(alpha_ci)
            row["bound"] = bound
            row["method"] = method
            out.append(row)
        return out
