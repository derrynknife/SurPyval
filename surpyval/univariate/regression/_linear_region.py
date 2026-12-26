"""
A look at a likelihood-ratio bound on a quantile, on the survival, the hazard
rate or the density at a time, or on the baseline's shape, of a truncated
proportional hazards, proportional odds or accelerated failure time regression,
in coordinates in which its region is straight (``LinearRegion``, #2043).

Where every life was seen in a window of its own, the region of such a model
can run far out along a long, narrow and nearly level valley: a coefficient
grows without limit, and the baseline with it, so that the units at one end
of the covariates keep their hazard while the others tend to a power law. In
the model's own parameters the valley bends, its digits are lost on the way
(the last ones decide how far a search follows it), and a second one is not
seen from the first.

With a location-scale baseline the likelihood depends on the parameters only
through a level for each row and a slope in (log) time. So here

- the quantile itself is a coordinate: at a value of it the level at the
  covariates asked for is known, and only the slope and the coefficients are
  left to search (for the survival at a time it is the level there that is
  held, and for the shape the slope);
- every probability is taken in logs, a window's from the difference of its
  two levels, so no digits are lost however far out (as ``in_logs`` of
  ``_second_peak.py`` takes it, one point at a time);
- the likelihood is worked out at many points at once, so that at a value of
  the quantile the least deviance is looked for from many starts: each of
  several rows held at an ordinary level, for coefficients in every
  direction and slopes of every size.

The least deviance is followed out from the estimate, along every valley
found, to where it crosses the critical value, or as far as doubles go.

The hazard of a logistic or a normal baseline has another limit, as sigma goes
to 0: one that starts at a threshold. Its valleys run along the first failure,
which the threshold cannot pass, so they are followed in coordinates with the
threshold in them (``_Threshold``). The likelihood can have no limit there: the
first failure's own hazard grows without end as the threshold comes to it. An
end is then not taken as seen, and a bound that the look went past says so
(``End.seen``).

Along covariates that change in steps the survival at a time is held as well:
the place of the time on the baseline's standard law is where the hazards over
the steps come to it (``_Path``). A path that is not made of steps is cut into
a few, and what a look along these has seen is tried on the path itself.

A hazard rate and a density can be held too. The log of either is that of the
slope and a function of the place of its time on the baseline's standard law
and of the level there, which the coefficients give: with these for coordinates
the slope is known (``_RateByPlace``). Where the slope is held it is the level
that is solved for (``_RateAtSlope``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from functools import lru_cache, partial
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, log_ndtr, ndtri, ndtri_exp

from surpyval.univariate._lr_outline import SHORT
from surpyval.univariate.parametric.distributions.exponential import (
    Exponential_,
)
from surpyval.univariate.parametric.distributions.gumbel import Gumbel_
from surpyval.univariate.parametric.distributions.logistic import Logistic_
from surpyval.univariate.parametric.distributions.loglogistic import (
    LogLogistic_,
)
from surpyval.univariate.parametric.distributions.lognormal import LogNormal_
from surpyval.univariate.parametric.distributions.normal import Normal_
from surpyval.univariate.parametric.distributions.rayleigh import Rayleigh_
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.utils.linalg import finite_svd

from ._closed_form_qf import _family
from ._second_peak import in_logs
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

Array = npt.NDArray[np.float64]

_LOG_2PI = float(np.log(2.0 * np.pi))
#: Beyond this ``exp`` is past the doubles
_BIG = 700.0


# ------------------------------------------------- the logs of probabilities


def _log1mexp(d: Array) -> Array:
    """``log(1 - e^-d)`` for ``d >= 0``, exact at either end."""
    d = np.maximum(d, 0.0)
    return np.where(
        d > 0.7, np.log1p(-np.exp(-d)), np.log(-np.expm1(-np.minimum(d, 0.7)))
    )


def _exp(v: Array) -> Array:
    return np.exp(np.minimum(v, _BIG))


#: The least level of a hazard that is told from none
_NO_HAZARD = -1e200


def _sum(a: Array, d: Array, b: Array) -> Array:
    """``a + d``, which is ``b``, where that is known better."""
    return np.where(a < -1e6, b, a + d)


def _log_total(a: Array) -> Array:
    """``log(e^a1 + e^a2 + ...)`` over the last axis."""
    if a.shape[1] == 1:
        return a[:, 0]
    top = np.max(a, axis=1)
    off = a - np.where(np.isfinite(top), top, 0.0)[:, None]
    return top + np.log(np.sum(np.exp(off), axis=1))


class _Link:
    """A standard law on the scale of the level ``L`` of a row at a time:
    the logs of its density, its survival, its distribution function, and
    its probability between two levels ``a`` and ``b = a + d``. Within
    ``low`` and ``high`` they are known to 1e-6."""

    low, high = -1e10, 1e10

    @staticmethod
    def density(L: Array) -> Array:
        raise NotImplementedError

    @staticmethod
    def sf(L: Array) -> Array:
        raise NotImplementedError

    @staticmethod
    def ff(L: Array) -> Array:
        raise NotImplementedError

    @staticmethod
    def mass(a: Array, b: Array, d: Array) -> Array:
        raise NotImplementedError


class _LogHazard(_Link):
    """``L = log H``: the smallest extreme value law. The density, the
    survival and the mass are here given that the unit survived to the first
    level: ``LinearLikelihood.neg_ll`` takes off the hazard up to there, less
    that at the row's entry, where the two would lose their digits apart."""

    high = 600.0

    @staticmethod
    def density(L: Array) -> Array:
        return L

    @staticmethod
    def sf(L: Array) -> Array:
        return np.zeros_like(L)

    @staticmethod
    def ff(L: Array) -> Array:
        return np.where(L < -30.0, L, _log1mexp(_exp(L)))

    @staticmethod
    def mass(a: Array, b: Array, d: Array) -> Array:
        more = _sum(a, d, b) + _log1mexp(d)  # log(H_b - H_a)
        return np.where(more < -30.0, more, _log1mexp(_exp(more)))


class _LogOdds(_Link):
    """``L = log(F / S)``: the logistic law."""

    @staticmethod
    def density(L: Array) -> Array:
        return -np.logaddexp(0.0, L) - np.logaddexp(0.0, -L)

    @staticmethod
    def sf(L: Array) -> Array:
        return -np.logaddexp(0.0, L)

    @staticmethod
    def ff(L: Array) -> Array:
        return -np.logaddexp(0.0, -L)

    @staticmethod
    def mass(a: Array, b: Array, d: Array) -> Array:
        return _log1mexp(d) - np.logaddexp(0.0, a) - np.logaddexp(0.0, -b)


class _Probit(_Link):
    """``L`` the standard normal quantile of ``F``."""

    low, high = -1e5, 1e5

    @staticmethod
    def density(L: Array) -> Array:
        return -0.5 * L * L - 0.5 * _LOG_2PI

    @staticmethod
    def sf(L: Array) -> Array:
        return log_ndtr(-L)

    @staticmethod
    def ff(L: Array) -> Array:
        return log_ndtr(L)

    @staticmethod
    def mass(a: Array, b: Array, d: Array) -> Array:
        # On the side where the window is nearer 0 from below
        flip = a + b > 0
        a, b = np.where(flip, -b, a), np.where(flip, -a, b)
        below = b < 0
        # log Phi(v) + v^2 / 2, for v < 0
        bb, aa = np.where(below, b, -1.0), np.where(below, a, -1.0)
        up, down = (np.log(0.5 * erfcx(-v / np.sqrt(2.0))) for v in (bb, aa))
        apart = np.where(
            below, -0.5 * d * (a + b) + up - down, log_ndtr(b) - log_ndtr(a)
        )
        top = np.where(below, up - 0.5 * bb * bb, log_ndtr(b))
        # A narrow window: its middle's density
        mid, h = 0.5 * (a + b), 0.5 * d
        narrow = h * np.maximum(1.0, np.abs(mid)) < 1e-3
        at_mid = (
            -0.5 * mid * mid
            - 0.5 * _LOG_2PI
            + np.log(d)
            + np.log1p(np.where(narrow, (mid * mid - 1.0) * h * h / 6.0, 0.0))
        )
        return np.where(narrow, at_mid, top + _log1mexp(apart))


class _Scale:
    """A baseline's standard law as a level: ``of`` the level at ``W = (s -
    mu) / sigma``, ``slope`` the log of its slope there, and ``back``, the
    ``W`` of a level."""

    def __init__(
        self,
        of: Callable[[Array], Array],
        slope: Callable[[Array], Array],
        back: Callable[[Array], Array],
    ) -> None:
        self.of, self.slope, self.back = of, slope, back


def _same(v: Array) -> Array:
    return v


def _nothing(v: Array) -> Array:
    return np.zeros_like(v)


_STRAIGHT = _Scale(_same, _nothing, _same)


def _log_softplus(W: Array) -> Array:
    """``log(log(1 + e^W))``."""
    return np.where(W < -36.0, W, np.log(np.logaddexp(0.0, W)))


def _log_expm1_exp(L: Array) -> Array:
    """``log(e^(e^L) - 1)``."""
    H = _exp(L)
    return np.where(L < -36.0, L, H + _log1mexp(H))


def _log_mills(W: Array) -> Array:
    """The log of a standard normal's hazard rate, ``phi / Phi(-W)``."""
    far = W > 30.0
    out = np.where(far, W, 30.0)
    out = np.log(out + 1.0 / out - 2.0 / out**3)
    near = np.where(far, 0.0, W)
    return np.where(far, out, _Probit.density(near) - log_ndtr(-near))


def _probit_log_H(W: Array) -> Array:
    return np.where(W < -8.3, log_ndtr(W), np.log(-log_ndtr(-W)))


def _probit_slope(W: Array) -> Array:
    """The log of the slope of ``_probit_log_H``."""
    # (far down the hazard is the distribution function, and its slope on the
    # log the hazard rate of the other tail)
    far = W < -8.3
    near = np.where(far, 0.0, W)
    here = _log_mills(near) - _probit_log_H(near)
    return np.where(far, _log_mills(np.where(far, -W, 0.0)), here)


#: The level of each standard law on the log of the cumulative hazard, and
#: on the log of the odds of failure, for the standard laws "sev" (smallest
#: extreme value), "logistic" and "normal"
_LOG_H = {
    "sev": _STRAIGHT,
    "logistic": _Scale(
        _log_softplus,
        lambda W: -np.logaddexp(0.0, -W) - _log_softplus(W),
        _log_expm1_exp,
    ),
    "normal": _Scale(
        _probit_log_H,
        _probit_slope,
        lambda L: np.where(
            L < -1.0, ndtri_exp(_LogHazard.ff(L)), -ndtri_exp(-_exp(L))
        ),
    ),
}
_LOG_ODDS = {
    "sev": _Scale(
        _log_expm1_exp,
        lambda W: np.where(W < -36.0, 0.0, W - _log1mexp(_exp(W))),
        _log_softplus,
    ),
    "logistic": _STRAIGHT,
    "normal": _Scale(
        lambda W: log_ndtr(W) - log_ndtr(-W),
        lambda W: _log_mills(np.abs(W)) - log_ndtr(np.abs(W)),
        lambda L: np.where(
            L < 0.0, ndtri_exp(_LogOdds.ff(L)), -ndtri_exp(_LogOdds.sf(L))
        ),
    ),
}
_LAWS: dict[str, type[_Link]] = {
    "sev": _LogHazard,
    "logistic": _LogOdds,
    "normal": _Probit,
}


class _Baseline(NamedTuple):
    """A location-scale baseline: its standard ``law``, whether time is
    taken in logs, and ``(mu, 1 / sigma)`` of its parameters. ``shape``
    is the parameter that gives sigma, or ``None`` where it is a constant:
    1 / sigma to the power ``power``."""

    law: str
    logged: bool
    of: Callable[..., tuple[float, float]]
    shape: int | None
    power: float = -1.0

    def params(self, mu: float, inverse: float) -> list[float]:
        """The parameters with ``of(*params) == (mu, inverse)``."""
        first = mu
        if self.law != "normal" and self.logged:
            # (a scale, or a rate, that goes as one)
            unit = self.of(1.0, 1.0)[0] if self.shape else self.of(1.0)[0]
            way = self.of(2.0, 1.0)[0] if self.shape else self.of(2.0)[0]
            first = np.exp((mu - unit) * np.sign(way - unit))
        shape = inverse if self.power > 0 else 1.0 / inverse
        return [float(first)] if self.shape is None else [float(first), shape]


_BASELINES: dict[type, _Baseline] = {
    Weibull_: _Baseline("sev", True, lambda a, b: (np.log(a), b), 1, 1.0),
    Exponential_: _Baseline("sev", True, lambda r: (-np.log(r), 1.0), None),
    Rayleigh_: _Baseline(
        "sev",
        True,
        lambda s: (np.log(s) + 0.5 * np.log(2.0), 2.0),
        None,
    ),
    Gumbel_: _Baseline("sev", False, lambda m, s: (m, 1.0 / s), 1),
    LogLogistic_: _Baseline(
        "logistic", True, lambda a, b: (np.log(a), b), 1, 1.0
    ),
    Logistic_: _Baseline("logistic", False, lambda m, s: (m, 1.0 / s), 1),
    LogNormal_: _Baseline("normal", True, lambda m, s: (m, 1.0 / s), 1),
    Normal_: _Baseline("normal", False, lambda m, s: (m, 1.0 / s), 1),
}


# ------------------------------------------------------------ the likelihood


#: How far the model's log-likelihood at the estimate, whose windows can have
#: lost digits, can be from the exact one
_NEAR_ENOUGH = 1e-3


class LinearLikelihood:
    """The log-likelihood of the regression whose searches are ``search``,
    at many points at once (``neg_ll``). ``LinearLikelihood.of`` gives
    ``None`` for a model it is not of, and for a fit at a point where the
    model's own likelihood has lost its digits."""

    def __init__(self, search: Any, kind: str, base: _Baseline) -> None:
        self.kind, self.base = kind, base
        self.k = int(search.fitted.k_dist)
        data = search.surv_data
        self.link: type[_Link]
        #: Whether the slope can grow without end: the hazard of a logistic
        #: or a normal baseline tends to one that starts at a threshold and
        #: is constant, or grows evenly, from there
        self.steep = kind == PROPORTIONAL_HAZARD and base.law != "sev"
        if kind == PROPORTIONAL_HAZARD:
            self.link, self.scale = _LogHazard, _LOG_H[base.law]
        elif kind == PROPORTIONAL_ODDS:
            self.link, self.scale = _LogOdds, _LOG_ODDS[base.law]
        else:
            self.link, self.scale = _LAWS[base.law], _STRAIGHT
        #: The power of 1 / slope that the levels go as along a tail in which
        #: they still move with time as the slope falls to 0 (0 for a level
        #: that is the slope times time): a normal's goes as the square of
        #: the way in its own units, or is that where time is accelerated, and
        #: the log of the odds of an extreme value law as its exponential
        self.runs = 0.0
        if base.law == "normal":
            self.runs = 1.0 if self.link is _Probit else 2.0
        elif kind == PROPORTIONAL_ODDS and base.law == "sev":
            self.runs = 1.0
        # (a positive coefficient of a proportional odds model makes life
        # longer)
        self.sign = -1.0 if kind == PROPORTIONAL_ODDS else 1.0
        # Each term of the likelihood: its weight, where its row is at (one
        # time, or two), its covariates, and the time its row was entered at
        self.s: list[Array] = []
        self.Z: list[Array] = []
        self.n: list[Array] = []
        self.what: list[str] = []
        self.entry: list[Array] = []
        s = self.time
        entry = s(data.tl)
        o, r, i = (entry[m] for m in (data.mask_o, data.mask_r, data.mask_i))
        self._add("density", data.n_o, data.Z_o, o, s(data.x_o))
        self._add("sf", data.n_r, data.Z_r, r, s(data.x_r))
        never = np.full(np.size(data.x_l), -np.inf)
        self._add("ff", data.n_l, data.Z_l, never, s(data.x_l))
        self._windows(data.n_i, data.Z_i, i, s(data.x_il), s(data.x_ir))
        if data.x_tl.size:
            n_t = -np.asarray(data.n_t, dtype=float)
            low, high = s(data.x_tl), s(data.x_tr)
            self._windows(n_t, data.Z_t, low, low, high)
        #: The time by which the first failure had happened
        failed = zip(self.what, self.n, self.s)
        self.first = min(
            (np.min(t[-1]) for a, n, t in failed if a != "sf" and n[0] > 0),
            default=np.inf,
        )
        #: The log of the Jacobian of the time the density is of
        self.jacobian = 0.0
        if base.logged and np.size(data.x_o):
            self.jacobian = float(np.sum(data.n_o * s(data.x_o)))
        self.size = int(sum(z.shape[0] for z in self.Z))
        #: The unit that each covariate is in here, so that they all spread
        #: alike whatever they are given in (a power of 2: no digits are lost)
        spread = np.std(np.concatenate(self.Z), axis=0)
        spread = np.where(spread > 0, spread, 1.0)
        self.unit = np.exp2(np.round(np.log2(spread)))
        self.Z = [z / self.unit for z in self.Z]

    @classmethod
    def of(cls, search: Any) -> LinearLikelihood | None:
        fitter = search.fitted.model
        kind = _family(fitter)
        base = _BASELINES.get(type(getattr(fitter, "dist", None)))
        if base is None or kind not in (
            PROPORTIONAL_HAZARD,
            PROPORTIONAL_ODDS,
            ACCELERATED_FAILURE_TIME,
        ):
            return None
        if kind == ACCELERATED_FAILURE_TIME and not base.logged:
            # (its covariates multiply a time that is not in logs)
            return None
        out = cls(search, kind, base)
        params = np.asarray(search.params, dtype=float)
        with np.errstate(all="ignore"):
            here = out.at_params(params)
            exact = float(in_logs(fitter, search.surv_data, *params))
            there = search._lr_raw_neg_ll(params)
        # (only where it is the model's likelihood at the estimate, and that
        # one has its digits there)
        same = abs(here - exact) <= 1e-8 * max(1.0, abs(exact))
        return out if same and abs(here - there) <= _NEAR_ENOUGH else None

    def time(self, t: Any) -> Array:
        t = np.asarray(t, dtype=float)
        if not self.base.logged:
            return t
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(t > 0, np.log(np.where(t > 0, t, 1.0)), -np.inf)

    def level(self, p: float) -> float:
        """The level at the quantile at ``p``, whatever the parameters."""
        if self.link is _LogHazard:
            return float(np.log(-np.log1p(-p)))
        if self.link is _LogOdds:
            return float(np.log(p / (1.0 - p)))
        return float(ndtri(p))

    def cumulative(self, L: float) -> float:
        """The cumulative hazard at the level ``L``."""
        if self.link is _LogHazard:
            return float(np.exp(L))
        if self.link is _LogOdds:
            return float(np.logaddexp(0.0, L))
        return float(-log_ndtr(-L))

    def level_of_logit(self, psi: float) -> float:
        """The level at which the logit of the survival is ``psi``."""
        log_sf, log_ff = -np.logaddexp(0.0, -psi), -np.logaddexp(0.0, psi)
        if self.link is _LogHazard:
            return float(np.log(-log_sf))
        if self.link is _LogOdds:
            return -psi
        # (of the two tails, the one that is known better)
        return float(ndtri_exp(log_ff) if psi > 0 else -ndtri_exp(log_sf))

    def _add(self, what: str, n: Any, Z: Any, entry: Array, *s: Array) -> None:
        n = np.asarray(n, dtype=float).reshape(-1)
        if n.size:
            self.what.append(what)
            self.n.append(n)
            self.Z.append(np.asarray(Z, dtype=float).reshape(n.size, -1))
            self.entry.append(np.asarray(entry, dtype=float))
            self.s.append(np.array(s))

    def _windows(
        self, n: Any, Z: Any, entry: Array, low: Array, high: Array
    ) -> None:
        """The probabilities between ``low`` and ``high``, of a window that
        is open to one side as the ``sf`` or ``ff`` that it is."""
        n, Z = np.asarray(n, dtype=float), np.asarray(Z, dtype=float)
        if not n.size:
            return
        a, b = np.isfinite(low), np.isfinite(high)
        both, left, right = a & b, a & ~b, ~a & b
        self._add("mass", n[both], Z[both], entry[both], low[both], high[both])
        self._add("sf", n[left], Z[left], entry[left], low[left])
        self._add("ff", n[right], Z[right], entry[right], high[right])

    # -- at many points ----------------------------------------------------
    # (a level can pass the doubles on the way: it is then not known)
    @np.errstate(all="ignore")
    def neg_ll(
        self, s0: Array, L0: Array, lam: Array, g: Array, z0: Array
    ) -> Array:
        """The negative log-likelihood at the points where the level at the
        time ``s0`` and the covariates ``z0`` is ``L0``, ``1 / sigma`` is
        ``e^lam`` and the levels move with the covariates by ``g``: arrays
        of the points, ``g`` with a row for each. Infinite where it has
        lost its digits (``_Link.low``)."""
        inverse = np.exp(lam)[:, None]
        # The baseline's own place there
        W0 = self.scale.back(L0 - g @ z0)[:, None]
        total = np.zeros(len(lam)) + self.jacobian
        known = np.ones(len(lam), dtype=bool)
        aft = self.kind == ACCELERATED_FAILURE_TIME
        hazards = self.link is _LogHazard
        terms = zip(self.what, self.n, self.Z, self.s, self.entry)
        for what, n, Z, s, entry in terms:
            entered = np.isfinite(entry)
            if hazards:
                # (the hazard at the entry, or before the row's own time
                # where it was not entered)
                s = np.vstack([np.where(entered, entry, s[0]), s])
            moves = g @ Z.T
            W = [W0 + (at - s0[:, None]) * inverse for at in s]
            L = [w if aft else self.scale.of(w) for w in W]
            if self.steep:
                # (before the threshold there is next to no hazard, and its
                # digits do not matter, but to a failure there)
                if what != "sf":
                    known &= np.all(L[-1] > _NO_HAZARD, axis=1)
                L = [np.maximum(v, _NO_HAZARD) for v in L]
            for v in L:
                near = (v > -_Link.high) | self.steep
                known &= np.all(near & (v < _Link.high), axis=1)
            L = [v + moves for v in L]
            for v in L:
                inside = (v > self.link.low) | self.steep
                known &= np.all(inside & (v < self.link.high), axis=1)

            def apart(i: int, j: int) -> Array:
                """How far apart the levels at two of the times are."""
                # (two that are alike, for how far out they are: the
                # baseline's own difference times the slope between them)
                d = (s[j] - s[i]) * inverse
                if self.scale is _STRAIGHT:
                    return d
                middle = 0.5 * (W[i] + W[j])
                alike = d < 1e-4 * np.maximum(1.0, np.abs(middle))
                by = d * np.exp(self.scale.slope(middle))
                return np.where(alike, by, L[j] - L[i])

            first = 0
            if hazards:
                first = 1
                if what != "ff":
                    d = apart(0, 1)
                    since = _sum(L[0], d, L[1]) + _log1mexp(d)
                    total = total + _exp(np.where(entered, since, L[1])) @ n
            if what == "density":
                term = self.link.density(L[first]) + lam[:, None]
                if not aft:
                    term = term + self.scale.slope(W[first])
            elif what == "sf":
                term = self.link.sf(L[first])
            elif what == "ff":
                term = self.link.ff(L[first])
            else:
                low, high = first, first + 1
                term = self.link.mass(L[low], L[high], apart(low, high))
            total = total - term @ n
        return np.where(known & np.isfinite(total), total, np.inf)

    @np.errstate(all="ignore")
    def levels(
        self,
        point: tuple[Array, Array, Array, Array],
        z0: Array,
        times: Array,
        rows: Array,
    ) -> Array:
        """The level of each of ``rows`` at its time of ``times``, at the
        points ``(s0, L0, lam, g)`` of ``neg_ll``."""
        s0, L0, lam, g = point
        W = self.scale.back(L0 - g @ z0)[:, None]
        W = W + np.exp(lam)[:, None] * (times - s0[:, None])
        if self.kind != ACCELERATED_FAILURE_TIME:
            W = self.scale.of(W)
        return W + g @ rows.T

    # -- and at a model's parameters ---------------------------------------
    def split(self, theta: Array) -> tuple[float, float, Array]:
        """``(mu, lam, g)`` of the parameters ``theta``."""
        mu, inverse = self.base.of(*theta[: self.k])
        g = self.sign * np.asarray(theta[self.k :], dtype=float) * self.unit
        if self.kind == ACCELERATED_FAILURE_TIME:
            g = g * inverse
        return float(mu), float(np.log(inverse)), g

    def params(
        self, s0: float, L0: float, lam: float, g: Array, z0: Array
    ) -> Array:
        """The parameters at a point of ``neg_ll``."""
        inverse = np.exp(lam)
        mu = s0 - self.scale.back(np.array([L0 - g @ z0]))[0] / inverse
        beta = self.sign * g / self.unit
        if self.kind == ACCELERATED_FAILURE_TIME:
            beta = beta / inverse
        return np.r_[self.base.params(mu, inverse), beta]

    def uncentred(self, theta: Array, center: Array) -> Array:
        """The parameters ``theta`` about the covariates ``center``, as they
        are at covariates of 0 (of a baseline that can take that shift)."""
        mu, lam, g = self.split(theta)
        mu += float(g @ (center / self.unit)) / np.exp(lam)
        return np.r_[self.base.params(mu, float(np.exp(lam))), theta[self.k :]]

    def at_params(self, theta: Array) -> float:
        mu, lam, g = self.split(theta)
        # (the baseline's level at its own location)
        L0 = float(self.scale.of(np.zeros(1))[0])
        return float(
            self.neg_ll(
                np.array([mu]),
                np.array([L0]),
                np.array([lam]),
                g[None, :],
                np.zeros(g.size),
            )[0]
        )


# ------------------------------------------------------- the least deviance

#: The step of the differences, where the curvature is 1
_H = 3e-3
#: How many Newton steps a descent takes at most, from a start and from the
#: last point of a valley
_FROM_A_START = 60
_FROM_A_VALLEY = 25


#: The fall in deviance at which a descent is over
_LEAST_FALL = 1e-8
#: A curvature that is as good as infinite
_STEEPEST = 1e100


def _descend(
    f: Callable[[Array], Array], x: Array, B: Array, most: int
) -> tuple[Array, Array]:
    """Each of the points ``x`` taken down to a least of ``f``, a function
    of many points at once, by damped Newton steps with differences: the
    points and the values. The steps' scales start as ``B`` (a matrix for
    each, in whose units the curvature is about 1) and are brought up to
    date on the way, so that a valley of any width and direction is
    followed."""
    x, B = np.array(x), np.array(B)
    m, p = x.shape
    eye = np.eye(p)
    pairs = [(i, j) for i in range(p) for j in range(i)]
    probes = [e * sign for e in eye for sign in (1.0, -1.0)]
    probes += [s * (eye[i] + eye[j]) for i, j in pairs for s in (1.0, -1.0)]
    Y = _H * np.array(probes)
    fx = f(x)
    damp = np.full(m, 1e-3)
    live = np.isfinite(fx)
    for _ in range(most):
        at = np.flatnonzero(live)
        if not at.size:
            break
        # the values about each point, and from them slopes and curvature
        points = x[at][:, None, :] + np.einsum("ab,mcb->mac", Y, B[at])
        v = f(points.reshape(-1, p))
        v = v.reshape(at.size, len(Y)) - fx[at][:, None]
        up, down = v[:, 0 : 2 * p : 2], v[:, 1 : 2 * p : 2]
        g = (up - down) / (2.0 * _H)
        C = np.zeros((at.size, p, p))
        own = up + down
        C[:, range(p), range(p)] = own / _H**2
        for q, (i, j) in enumerate(pairs):
            both = v[:, 2 * p + 2 * q] + v[:, 2 * p + 2 * q + 1]
            C[:, i, j] = (both - own[:, i] - own[:, j]) / (2.0 * _H**2)
            C[:, j, i] = C[:, i, j]
        # (a curvature past there has no eigenvalues to be found)
        known = np.all(np.abs(C) < _STEEPEST, axis=(1, 2)) & np.all(
            np.isfinite(g), axis=1
        )
        # (at an edge of what is defined: shorter steps)
        B[at[~known]] *= 0.1
        damp[at[~known]] *= 10.0
        live[at[~known]] = damp[at[~known]] < 1e8
        at, g, C = at[known], g[known], C[known]
        if not at.size:
            continue
        w, V = np.linalg.eigh(C)
        g = np.einsum("mji,mj->mi", V, g)
        axes = np.einsum("mij,mjk->mik", B[at], V)
        done = np.zeros(at.size, dtype=bool)
        fall = np.zeros(at.size)
        for _ in range(10):
            todo = np.flatnonzero(~done)
            if not todo.size:
                break
            who = at[todo]
            y = -g[todo] / (np.abs(w[todo]) + damp[who][:, None])
            size = np.max(np.abs(y), axis=1, keepdims=True)
            y = y * np.minimum(1.0, 30.0 / np.maximum(size, 1e-300))
            new = x[who] + np.einsum("mij,mj->mi", axes[todo], y)
            value = f(new)
            good = value < fx[who]
            got = who[good]
            fall[todo[good]] = fx[got] - value[good]
            x[got], fx[got] = new[good], value[good]
            damp[got] = np.maximum(0.1 * damp[got], 1e-6)
            done[todo[good]] = True
            damp[who[~good]] *= 10.0
        B[at] = axes / np.sqrt(np.clip(np.abs(w), 1e-2, 1e2))[:, None, :]
        live[at[~done | (fall < _LEAST_FALL)]] = False
        damp[at] = np.minimum(damp[at], 1e6)
    return x, fx


#: The slopes of the starts, as the log of 1 / sigma from the one at which
#: the lives are one unit of the level wide, and from the estimate's; the
#: levels a row is held at; and the sizes of the coefficients
_SLOPES = np.concatenate([np.arange(-4.0, 3.1, 0.5), [-6.0, -9.0, -12.0]])
_NEAR = np.array([-1.5, -0.75, 0.0, 0.75, 1.5])
_FLATTER = np.array([-20.0, -40.0, -80.0, -160.0, -290.0])
_LEVELS = np.array([-5.0, -2.0, -0.5, 1.0, 4.0])
_SIZES = np.geomspace(0.1, 1e4, 24)
_BOTH_WAYS = np.concatenate([-_SIZES[::-1], [0.0], _SIZES])
_TABLE = np.geomspace(0.1, 1e4, 121)
_TABLE = np.concatenate([-_TABLE[::-1], [0.0], _TABLE])
#: How far the slope goes from there: up (or from the estimate's, if that is
#: further), and down. (A normal's level grows as the slope falls, and its
#: digits are lost sooner, but its tail is a power law to within the square of
#: the slope. A hazard's is a power law whose rate can go to 0 with the slope,
#: slowly: it is followed as far as the doubles allow.)
_STEEP, _STEEPER, _FLAT = 7.0, 4.0, 11.0
_FLAT_NORMAL, _FLAT_HAZARD = 6.0, 300.0
#: How much further up it goes where it can grow without end
#: (``LinearLikelihood.steep``), and the level, in the baseline's own units,
#: from which on it counts as no further away
_STEEP_HAZARD, _SLOW = 290.0, 1e4
#: The logs of the ways from a threshold to the first failure: of the starts,
#: and the last ones looked at either way, in widths of the data
_WAYS = np.array([1.5, 0.0, -1.5, -3.0, -5.0, -8.0, -12.0, -18.0])
_NEAREST, _FURTHEST = 28.0, 4.0
#: The most points times rows at the starts of one look, and at once
_MOST = 1_000_000
_BLOCK = 20_000
#: How many times as far from the estimate as at the last look from many
#: starts the next is
_AGAIN = 2.5
#: How many of the starts are followed down, and valleys along
#: (fewer of more than _ROWS / 8 rows, whose likelihood has fewer valleys
#: near its highest)
_STARTS = 8
_ROWS = 4000
_KEPT = 5
#: How far below the critical value the least deviance can be at an end, as a
#: share of it
_JUMP = 1e-4
#: How far above the critical value a valley is still followed
_ABOVE = 12.0
#: What is added to the deviance for coefficients that move the levels by as
#: much as the way in time does, and as the square of that: 1e-8 at a
#: thousand times
_LEASH = 1e-14
#: And for a slope near the least looked at, the square of how far it is past
#: 1 from there, times this; none is this much below it
_SOFT, _WALL = 1e-5, 2.0
#: A number in the levels beyond which they have lost their digits
_LOST = 1e10
#: How many values of the function are looked at on a side, and how many
#: times from many starts
_MOST_STEPS, _MOST_LOOKS = 200, 60
#: How much lower than the valley followed another is that shows it to be too
#: rough to follow, as a share of the critical value, and how many looks are
#: taken on that side from there on
_ROUGH, _ROUGH_LOOKS = 0.01, 8
#: How far a value is followed: a log to where its exponential is no double,
#: another so many widths of the data (at 1e8 a level can pass ``_LOST``)
_LAST = 709.0
_FAR = 1e6
#: And a level that is a standard normal's quantile; and the most that two
#: levels at an end are apart that are taken as the same
_LAST_PROBIT, _SAME_LEVEL = 1e3, 5e-4
#: How far below the greatest value of a rate, as a share, is taken as there;
#: how far below the estimate, on the log, one is 0 to all purposes, if the
#: region goes on; and how far a lower bound on one is as good as that
_AT_TOP, _DOWN_TO_0, _AS_GOOD_AS_0 = 1e-12, 50.0, float(np.log(1e-9))
#: How often a look at a rate works out the likelihood of a row at the most
#: (some ten seconds' work; twice the most of 1,600 looks at random fits)
_MOST_SPENT = 100_000_000
#: (so many times that with more than two free coefficients)
_FOR_MANY = 5
#: The logits of a survival that is 1 to the last double, of one that is short
#: of it by the least double with all its digits, and of one that is 0
_SURE, _SURER, _NEVER = 37.5, 708.0, -745.2
#: How often a look goes on from the lowest valley to those beside it, from how
#: many starts, and how far from 0 a level is in one that runs far
_TURNS, _BESIDE = 4, 4
_RUN = 12.0
#: The shares of the way to the furthest point known that are looked at before
#: a walk starts from there
_SHARES = (0.2, 0.4, 0.6, 0.8, 1.0)
#: and the share of the critical value that their deviance is to stay below
_WELL_INSIDE = 0.8
#: The levels at the time asked for that a look at a rate starts with, those
#: beside one, and the places between which its level is looked for
_AT_LEVELS = np.concatenate(
    [
        np.arange(-14.0, 6.1),
        [-150.0, -60.0, -30.0, -20.0, 9.0, 20.0, 60.0, 300.0],
    ]
)
_BESIDE_IT = np.array([-1.5, -0.7, 0.0, 0.7, 1.5])
_PLACES = np.sinh(np.linspace(-7.4, 7.4, 91))
_FAR_LEVELS = np.geomspace(1e3, 1e300, 100)
#: From which share of the coefficients in its level on the hazard rate of a
#: normal law on the odds falls somewhere (3.2445...)
_FALLS_FROM = 3.24
#: How many points of such a path, times the square of its steps, are worked
#: out in one go
_AT_ONCE = 100_000
#: How many of the points of a look are tried on a path that is no steps
_FURTHEST_KEPT = 4
#: How many faces of the hull of the covariates are looked along
_FACES = 60
#: The shares of the rows, in the order of a direction, that are held at a
#: level
_RANKS = (0.0, 0.25, 0.5, 0.75, 1.0)
#: And how many of them are in a thorough look, just past an end, and how many
#: times as many starts and turns it has: far out there is a valley for each
#: row that is held at a level, and the lowest can be of any
_EVERY, _MORE = 64, 4
#: How many points with as many rows held as there are coefficients such a
#: look starts from, for each of these
_JOINT = 4000
#: How many of these an ordinary look goes down from, and after how many
#: steps it goes on with how many of the valleys that they are in then
_MANY = 64
_HEATS = ((6, 16), (15, 8))
#: By how much less the slope is that such a look goes to along each valley,
#: and the powers of that by which the coefficients can grow
_ALONG = np.array([1.5, 2.0, 4.0, 8.0, 16.0])
_POWERS = np.linspace(-0.5, 3.0, 141)


class _Valley(NamedTuple):
    """A least of the deviance at one value of the function: where, how much,
    and in which of the coordinates that the value leaves
    (``_Held.charts``)."""

    x: Array
    d: float
    chart: int = 0


class End(NamedTuple):
    """An end of a bound: its value (infinite for none), whether the region
    was ``seen`` to end there, or to have no end (else the value is the
    furthest that was seen to be in it), whether another piece of it is
    known to lie ``beyond``, and whether the look was ``left`` for the work
    it took (``_Held.most``)."""

    value: float
    seen: bool
    beyond: bool = False
    left: bool = False


class LinearRegion:
    """The likelihood-ratio region of the searches ``search``. ``quantile``
    and ``slope`` give the values over it of a quantile, of the level at a
    time (``level``), and of the parameter that gives the baseline's sigma
    (``_Held``)."""

    def __init__(
        self, search: Any, likelihood: LinearLikelihood, held: list[int]
    ) -> None:
        self.f = likelihood
        params = np.asarray(search.params, dtype=float)
        self.nll_hat = likelihood.at_params(params)
        self.mu, self.lam, self.g = likelihood.split(params)
        k = likelihood.k
        shape = likelihood.base.shape
        #: Whether the slope moves, and each of the coefficients
        self.sloped = shape is not None and shape not in held
        self.free = np.array(
            [j for j in range(self.g.size) if k + j not in held], dtype=int
        )
        self.beta = likelihood.sign * params[k:] * likelihood.unit
        rows = np.concatenate(likelihood.Z)
        times = np.concatenate([np.mean(s, axis=0) for s in likelihood.s])
        ends = np.concatenate([s.ravel() for s in likelihood.s])
        self.rows, first = np.unique(rows, axis=0, return_index=True)
        self.times = times[first]
        self.wide = float(max(np.ptp(ends), 1e-6 * np.max(np.abs(ends))))
        self.middle = float(np.median(ends))
        #: The greatest slope looked at
        steep = _STEEP - float(np.log(self.wide))
        self.steepest = max(steep, self.lam + _STEEPER)
        #: And that of a hazard with a threshold (``_Threshold``)
        self.sharpest = self.steepest
        if likelihood.steep and np.isfinite(likelihood.first):
            self.sharpest += _STEEP_HAZARD
        self._directions: Array | None = None
        #: The points of the region that looks at a level have been at, and
        #: those of looks at a rate
        self.points, self.rate_points = _Points(self), _Points(self)
        #: How often the likelihood of a row was worked out
        self.spent = 0
        #: Whether the look under way is a thorough one
        self.thorough = False
        #: The deviance and the parameters of valleys that a look has come to
        #: in which the likelihood is higher than at the estimate
        self.higher: list[tuple[float, Array]] = []

    @classmethod
    def of(cls, search: Any) -> LinearRegion | None:
        """The region of the searches ``search``, or ``None`` for a model
        it is not of: another baseline or link, or a location held fixed."""
        likelihood = LinearLikelihood.of(search)
        if likelihood is None:
            return None
        held = sorted(search._user_fixed_idx())
        shape = likelihood.base.shape
        if any(j < likelihood.k and j != shape for j in held):
            return None
        if len(held) == len(search.params) - 1:
            return None  # (nothing to search but the location)
        return cls(search, likelihood, held)

    def quantile(self, p: float, z0: Array, at: float) -> _Held:
        """The quantile at ``p`` and the covariates ``z0``, as a value of
        ``LinearLikelihood.time``; ``at`` at the estimate."""
        return _Quantile(self, self.f.level(p), z0 / self.f.unit, at)

    def level(self, time: float, z0: Array, on: str) -> _Level:
        """The level at the covariates ``z0`` and at ``time``, a value of
        ``LinearLikelihood.time``: from it, the survival there (``on``
        ``"sf"``), and what is one less it or its log (``"ff"``, ``"Hf"``)."""
        return _Level(self, time, z0 / self.f.unit, on)

    def path(self, time: float, steps: Steps, on: str) -> _Level:
        """``level`` along covariates that change in ``steps``."""
        ages = self.f.kind == ACCELERATED_FAILURE_TIME
        since = steps.start > (0.0 if ages else -np.inf)
        if len(steps.rows) == 1 and not np.any(since):
            return self.level(time, steps.rows[0], on)
        steps = steps._replace(rows=steps.rows / self.f.unit)
        return _Path(self, time, steps, on)

    def steps(
        self,
        t: float,
        starts: Array,
        ends: Array,
        rows: Array,
        given: float | None,
    ) -> Steps:
        """The ``Steps`` up to ``t``, from the age ``given`` if there is one,
        of the covariates ``rows`` from ``starts`` to ``ends``."""
        from_age = -np.inf if given is None else given
        ages = self.f.kind == ACCELERATED_FAILURE_TIME
        some = starts < t
        if not ages:
            some = some & (ends > from_age)
        starts, ends, rows = (
            starts[some],
            np.minimum(ends[some], t),
            rows[some],
        )
        # (steps to the same covariates are one)
        new = np.r_[True, np.any(rows[1:] != rows[:-1], axis=1)]
        starts, rows = starts[new], rows[new]
        ends = ends[np.r_[new[1:], True]]
        if ages:
            known = np.clip(from_age - starts, 0.0, ends - starts)
            return Steps(known, ends - starts, rows)
        with np.errstate(divide="ignore"):
            start = self.f.time(np.maximum(starts, from_age))
        return Steps(start, self.f.time(ends), rows)

    def rate(self, on: str, time: float, z0: Array) -> _Held:
        """The log of the hazard rate (``on`` ``"hf"``) or of the density
        (``"df"``) at the covariates ``z0`` and at ``time``, a value of
        ``LinearLikelihood.time``."""
        kind = _RateByPlace if self.sloped else _RateAtSlope
        return kind(self, on, time, z0 / self.f.unit)

    def slope(self) -> _Held | None:
        """The log of 1 / sigma, or ``None`` where it does not move."""
        return _Slope(self) if self.sloped else None

    # -- the deviance --------------------------------------------------------
    def coefficients(self, lam: Array, x: Array) -> Array:
        """How the levels move with every covariate, from the ``x`` of
        those that are free."""
        fixed = np.broadcast_to(self.beta, (len(x), self.beta.size))
        if self.f.kind == ACCELERATED_FAILURE_TIME:
            fixed = fixed * np.exp(lam)[:, None]
        g = np.array(fixed)
        g[:, self.free] = x
        return g

    def deviance(
        self,
        s0: Array,
        L0: Array,
        lam: Array,
        g: Array,
        z0: Array,
        steepest: float,
    ) -> Array:
        """The deviance at the points of ``LinearLikelihood.neg_ll``, with
        next to nothing added for coefficients that move the levels by
        thousands of times what the time does (``_LEASH``); infinite where
        the levels have lost their digits, or the slope is far from any that
        the data could show: ``steepest`` or more, or ``flattest``."""
        far = np.abs(s0 - self.middle) + self.wide
        flattest = self.flattest(far)
        ok = (lam < steepest) & (lam > self.wall(far))
        level = np.exp(np.minimum(lam, 50.0)) * far
        apart = float(np.max(np.sum(np.abs(self.rows - z0), axis=1)))
        moved = np.max(np.abs(g), axis=1, initial=0.0) * apart
        if self.f.steep:
            # (from the threshold on the level goes as the log of that)
            level = np.minimum(level, _SLOW)
        ok &= level + moved < _LOST
        out = np.full(len(lam), np.inf)
        known = np.flatnonzero(ok)
        # (a block at a time, that stays in the processor's cache)
        size = max(_BLOCK // self.f.size, 16)
        self.spent += known.size * self.f.size
        for n in range(0, known.size, size):
            i = known[n : n + size]
            nll = self.f.neg_ll(s0[i], L0[i], lam[i], g[i], z0)
            out[i] = 2.0 * (nll - self.nll_hat)
        # (a valley that runs far is level along it, and its descents would
        # drift out to where the way across it has lost its digits)
        own = 1.0 + level
        if self.f.runs:
            own = own + np.exp(-self.f.runs * (lam + np.log(self.wide)))
        # (and one whose slope runs to 0, or without end, is level along that)
        under = np.maximum(flattest + 1.0 - lam, 0.0)
        if self.f.steep:
            under = under + np.maximum(lam + 1.0 + _WALL - self.sharpest, 0.0)
        # (further out as that itself)
        near = np.minimum(under, 1.0 + _WALL)
        pull = near * (2.0 * under - near)
        return out + _LEASH * (moved / own) ** 2 + _SOFT * pull

    def has(self, theta: Array, crit: float) -> bool:
        """Whether the parameters ``theta`` are in the region at ``crit``."""
        with np.errstate(all="ignore"):
            off = 2.0 * (self.f.at_params(theta) - self.nll_hat)
        return bool(off <= (1.0 + 1e-6) * crit)

    def wall(self, far: Array) -> Array:
        """The slope below which nothing is looked at."""
        out = self.flattest(far) - _WALL
        if self.f.runs == 2.0:
            # (one that does not move the level on the way to the data)
            out = np.minimum(out, -np.log(far) - _FLAT)
        return out

    def flattest(self, far: Array) -> Array:
        """The least slope that is of use, with the function held a way
        ``far`` from the data."""
        f, wide = self.f, float(np.log(self.wide))
        if f.link is _Probit or f.runs == 2.0:
            # (a level at v is the product of its distance and the slope,
            # and goes with 1 / slope along the tail)
            out = -0.5 * (np.log(far) + wide) - _FLAT_NORMAL
        else:
            flat = _FLAT_HAZARD if f.link is _LogHazard else _FLAT
            out = -np.log(far) - flat
        if f.runs and f.link is not _Probit:
            # (the levels keep their digits)
            out = np.maximum(out, -wide - np.log(0.1 * _LOST) / f.runs)
        return out

    def directions(self) -> Array:
        """Directions of the coefficients that are free, to one side each:
        evenly spread ones, and those square to the faces of the hull of the
        rows' covariates, along which the coefficients run off with the rows
        of a face held at their levels (a valley for each)."""
        if self._directions is None:
            n = self.free.size
            rows = self.rows[:, self.free]
            spread = np.std(rows, axis=0)
            spread = np.where(spread > 0, spread, 1.0)
            if n < 2:
                units = np.ones((1, n))
            else:
                units = np.random.default_rng(0).normal(size=(24, n))
                units = np.vstack([np.eye(n), units])
                if n == 2:
                    angle = np.pi * np.arange(12) / 12.0
                    units = np.c_[np.cos(angle), np.sin(angle)]
                units = np.vstack([units, _face_normals(rows / spread)])
                units /= np.linalg.norm(units, axis=1, keepdims=True)
            out = np.zeros((len(units), self.beta.size))
            out[:, self.free] = units / spread
            self._directions = out
        return self._directions

    def ranked(self, along: Array) -> npt.NDArray[np.intp]:
        """Some of the rows: the first and last ones in the order of
        ``along``, and a few between."""
        order = np.argsort(along)
        last = len(order) - 1
        shares = np.linspace(0, 1, _EVERY) if self.thorough else _RANKS
        at = {int(round(share * last)) for share in shares}
        at |= {min(1, last), max(last - 1, 0)}
        return order[sorted(at)]

    def levels(self, lams: Array) -> list[Array]:
        """The levels that a row is held at by the starts with the slopes
        ``lams``: ordinary ones, and those that a law which tends to a
        power law far out has where its slope falls to 0."""
        out = [np.full(lams.shape, v) for v in _LEVELS]
        flat = -lams - np.log(self.wide)
        if self.f.link is _Probit:
            size = np.exp(np.minimum(flat, 25.0))
            out += [v * size for v in (-3.0, -1.0, -0.3, 0.3, 1.0, 3.0)]
        elif self.f.link is _LogHazard:
            out += [np.maximum(flat, 0.0) + v for v in (-2.0, 0.0, 2.0)]
        return out

    # -- the least of it, with a function held ------------------------------
    def look(
        self,
        held: _Held,
        v: float,
        known: Sequence[_Valley] = (),
        thorough: bool = False,
    ) -> list[_Valley]:
        """The valleys with ``held`` at the value ``v``, the lowest first:
        from many starts, and from the ``known`` ones. A ``thorough`` look
        starts from more rows, and from more points."""
        self.thorough = thorough
        try:
            found = self._by_chart(held, v, known)
        finally:
            self.thorough = False
        for low in found:
            if low.d < -1e-3:
                chart = held.charts[low.chart]
                s0, L0, lam, g = chart.place(v, low.x[None, :])
                at = self.f.params(s0[0], L0[0], lam[0], g[0], chart.z0)
                self.higher.append((low.d, at))
        return found

    def _by_chart(
        self, held: _Held, v: float, known: Sequence[_Valley]
    ) -> list[_Valley]:
        """``look`` in each of the coordinates that ``held`` has."""
        if len(held.charts) == 1 or held.together:
            return self._look(held.charts, v, known)
        found: list[_Valley] = []
        for n, chart in enumerate(held.charts):
            mine = [_Valley(a.x, a.d) for a in known if a.chart == n]
            if n:
                mine += chart.taken_over(v, [a for a in known if not a.chart])
            for a in self._look([chart], v, mine):
                found.append(_Valley(a.x, a.d, n))
        return _apart(found)

    def _look(
        self, charts: Sequence[_Held], v: float, known: Sequence[_Valley]
    ) -> list[_Valley]:
        """``look`` in the coordinates of the ``charts``, taken together."""
        x, at = self._picked(charts, v)
        found = list(known)
        for n, held in enumerate(charts):
            mine = x[at == n]
            if self.free.size > (1 if self.thorough else 2):
                mine = np.r_[mine, self._holding_many(held, v, len(charts))]
            if len(mine):
                found += self._down(held, v, mine, _FROM_A_START, n)
        # (a flat valley is not to be all of those that it goes on from)
        others = _apart(found, 1e-2 if self.free.size > 1 else 1e-6)
        found = self._to_those_beside(charts, v, _apart(found))
        if self.thorough:
            # (one that runs far is as good a start as the lowest is)
            others = others if self.free.size > 1 else found
            for other in others[1:]:
                beside = self._to_those_beside(charts, v, [other])
                found = _apart([*found, *beside])
            for other in list(found):
                found = _apart([*found, *self._along(charts, v, other)])
        return found

    def _holding_many(self, held: _Held, v: float, parts: int) -> Array:
        """The best of the starts that hold many rows, a ``parts``-th of
        them: which lead to a low valley shows on the way down."""
        more = _MORE if self.thorough else 1
        x = held.holding_many(v, parts)
        x = self._some(held, v, x, -(-more * _MANY // parts))
        for steps, most in _HEATS:
            if len(x):
                x, d = _descend(held.at(v), x, held.scales(v, x), steps)
                one = np.unique(np.round(d, 2), return_index=True)[1]
                x = x[one[: -(-more * most // parts)]]
        return x

    def _picked(
        self, charts: Sequence[_Held], v: float
    ) -> tuple[Array, npt.NDArray[np.intp]]:
        """The starts that a look goes down from, and the chart of each: the
        lowest, each some way from the others. The lowest of each direction
        comes first."""
        starts: list[Array] = []
        numbers: list[npt.NDArray[np.intp]] = []
        chart: list[npt.NDArray[np.intp]] = []
        more = _MORE if self.thorough else 1
        most = more * max(_MOST // self.f.size, 200) // len(charts)
        for n, held in enumerate(charts):
            x, number = held.starts(v)
            if len(x) > most:
                some = np.random.default_rng(0).permutation(len(x))[:most]
                x, number = x[some], number[some]
            starts.append(x)
            numbers.append(len(charts) * number + n)
            chart.append(np.full(len(x), n))
        x, number = np.concatenate(starts), np.concatenate(numbers)
        at = np.concatenate(chart)
        d = np.concatenate([a.deviance(v, b) for a, b in zip(charts, starts)])
        order = np.argsort(d)
        order = order[np.isfinite(d[order])]
        if not order.size:
            return x[:0], at[:0]
        # (the lowest of each direction, and then the others)
        first = np.zeros(len(order), dtype=bool)
        first[np.unique(number[order], return_index=True)[1]] = True
        if self.thorough:
            stretch = np.round(2.0 * np.arcsinh(x[order, 0]))
            first[np.unique(stretch, return_index=True)[1]] = True
        order = np.r_[order[first], order[~first][:1500]]
        x, at = x[order], at[order]
        # (each some way from those before it by its rows' levels)
        levels = np.empty((len(x), len(self.rows)))
        for n, held in enumerate(charts):
            levels[at == n] = np.arcsinh(held.levels(v, x[at == n]))
        picked: list[int] = []
        left = np.ones(len(x), dtype=bool)
        most = more * min(max(_ROWS // self.f.size, 3), _STARTS)
        for _ in range(most):
            if not np.any(left):
                break
            i = int(np.argmax(left))
            picked.append(i)
            left &= np.max(np.abs(levels - levels[i]), axis=1) > 0.7
        if self.thorough:
            # (many starts on one plateau can be lower than any of a valley
            # elsewhere: the lowest of each stretch of the first coordinate)
            stretch = np.round(2.0 * np.arcsinh(x[:, 0]))
            lowest = np.unique(stretch, return_index=True)[1]
            picked += [int(i) for i in lowest if left[i]]
        return x[picked], at[picked]

    def _some(self, held: _Held, v: float, x: Array, most: int) -> Array:
        """At most so many of the points ``x``: half of them the lowest of
        as many parts of these, and the others any. (Many can be on a plateau
        that is lower than the starts that lead to a deeper valley: one of
        each deviance is taken.)"""
        d = held.deviance(v, x)
        d[~np.isfinite(d)] = np.inf
        one = np.sort(np.unique(np.round(d, 2), return_index=True)[1])
        one = one[np.isfinite(d[one])]
        if len(one) <= most:
            return x[one]
        half = most // 2
        parts = np.array_split(one, half)
        lowest = np.array([part[np.argmin(d[part])] for part in parts])
        others = np.setdiff1d(one, lowest)
        return x[np.r_[lowest, others[: most - half]]]

    def joined(
        self, A: Array, b: Array, lam: Array
    ) -> tuple[Array, npt.NDArray[np.bool_]]:
        """For each of the slopes ``lam`` the coefficients that solve its
        linear equations ``A g = b``, one for each that is free, and which of
        them have any."""
        n, k = b.shape
        g = self.coefficients(lam, np.zeros((n, k)))
        b = b - np.einsum("mkj,mj->mk", A, g)
        A = A[:, :, self.free]
        size = np.prod(np.linalg.norm(A, axis=2), axis=1)
        some = np.abs(np.linalg.det(A)) > 1e-6 * size
        some &= np.all(np.isfinite(b), axis=1)
        g = g[some]
        g[:, self.free] = np.linalg.solve(A[some], b[some][:, :, None])[..., 0]
        return g, some

    def _to_those_beside(
        self, charts: Sequence[_Held], v: float, found: list[_Valley]
    ) -> list[_Valley]:
        """The valleys ``found`` with those beside the lowest, and beside a
        lower one of these, and so on."""
        for _ in range(_TURNS * (_MORE if self.thorough else 1)):
            if not found:
                break
            low, n = found[0].d, found[0].chart
            x = charts[n].beside(v, found[0].x)
            x = x[np.argsort(charts[n].deviance(v, x))[:_BESIDE]]
            if self.free.size > 1:
                most = _BESIDE * self.free.size
                for y in charts[n].exchanged(v, found[0].x):
                    y = y[np.argsort(charts[n].deviance(v, y))[:most]]
                    x = np.r_[x, y]
            more = self._down(charts[n], v, x, _FROM_A_VALLEY, n)
            found = _apart([*found, *more])
            if not found[0].d < low - 1e-4:
                break
        return found

    def _along(
        self, charts: Sequence[_Held], v: float, valley: _Valley
    ) -> list[_Valley]:
        """The ``valley`` with those further along it, as long as they are
        lower (``_Held.further``)."""
        found, n = [valley], valley.chart
        for _ in range(_TURNS):
            x = charts[n].further(v, found[0].x)
            if not len(x):
                break
            x = x[np.argsort(charts[n].deviance(v, x))[:_BESIDE]]
            more = self._down(charts[n], v, x, _FROM_A_VALLEY, n)
            low, found = found[0].d, _apart([*found, *more])
            if not found[0].d < low - 1e-4:
                break
        return found

    @staticmethod
    def _down(
        held: _Held, v: float, x: Array, steps: int, chart: int
    ) -> list[_Valley]:
        """The valleys below the points ``x``."""
        got = _descend(held.at(v), x, held.scales(v, x), steps)
        return [_Valley(a, float(b), chart) for a, b in zip(*got)]

    def follow(self, held: _Held, v: float, x: Array) -> list[_Valley]:
        """The valleys with ``held`` at the value ``v`` from the points
        ``x``."""
        x = held.within(v, x)
        got = _descend(held.at(v), x, held.scales(v, x), _FROM_A_VALLEY)
        return _apart([_Valley(a, float(b)) for a, b in zip(*got)])


class _Points:
    """Points of a region: where (``LinearLikelihood.neg_ll``'s arguments),
    in which coordinates of a ``_Level``, and their deviance."""

    def __init__(self, region: LinearRegion) -> None:
        self.region = region
        self.kept: list[tuple[Array, ...]] = []

    def keep(self, held: _Held, v: float, valleys: list[_Valley]) -> None:
        for n, chart in enumerate(held.charts):
            mine = [a for a in valleys if a.chart == n]
            if mine:
                x = np.array([a.x for a in mine])
                s0, L0, lam, g = chart.place(v, x)
                z0 = np.broadcast_to(chart.z0, (len(x), len(chart.z0)))
                d = np.array([a.d for a in mine])
                # (the coordinates of a level are the same wherever it is)
                own = float(n) if isinstance(chart, _Threshold) else 0.0
                which = np.full(len(x), own)
                self.kept.append((s0, L0, lam, g, z0, x, d, which))

    def at(self, time: float) -> tuple[Array, Array]:
        """The baseline's own place at ``time``, in its units, and the log of
        1 / sigma at each of the points."""
        if len(self.kept) > 1:
            self.kept = [tuple(map(np.concatenate, zip(*self.kept)))]
        s0, L0, lam, g, z0 = self.kept[0][:5]
        W = self.region.f.scale.back(L0 - np.sum(g * z0, axis=1))
        return W + np.exp(lam) * (time - s0), lam

    def levels(self, time: float, z: Array) -> tuple[Array, ...]:
        """The level at ``time`` and the covariates ``z`` at each of the
        points, with the coordinates, the deviance and the chart of each."""
        W, _ = self.at(time)
        g, _, x, d, chart = self.kept[0][3:]
        # (an accelerated life's scale is straight, and its level is this)
        return self.region.f.scale.of(W) + g @ z, x, d, chart


class _Held:
    """A function of the parameters held at a value ``v``: the coordinates
    ``x`` left, and where they are in ``LinearLikelihood.neg_ll``'s."""

    #: Its value and coordinates at the estimate, the step a look along it
    #: starts with, and the covariates the levels are taken from
    hat: float
    x_hat: Array
    step: float
    z0: Array
    #: How often the likelihood of a row is worked out for a side at the most
    most: float = np.inf
    #: Whether to follow a valley to where it is lost takes far longer than
    #: a look at where it should be
    dear = False
    #: The sizes of the coefficients in ``_by_table``
    table: Array = _TABLE

    def __init__(self, region: LinearRegion, steepest: float) -> None:
        self.region, self.steepest = region, steepest
        #: These coordinates, and others that the valleys are looked for in
        self.charts: list[_Held] = [self]
        #: Whether the starts of a look are the best of all of them
        self.together = False

    def place(self, v: float, x: Array) -> tuple[Array, Array, Array, Array]:
        """``(s0, L0, lam, g)`` at the points ``x``."""
        raise NotImplementedError

    def starts(self, v: float) -> tuple[Array, npt.NDArray[np.intp]]:
        """Points to look down from, and for each the direction of its
        coefficients, as a number."""
        raise NotImplementedError

    def drawn(
        self, v: float, n: int, rng: np.random.Generator
    ) -> tuple[Array, Array, Array, Array]:
        """``n`` times, and at random the levels at them, the baseline's own
        places, where its level is not straight, and the slopes."""
        raise NotImplementedError

    def points_at(self, L0: Array, lam: Array, g: Array) -> Array:
        """The points with these slopes and coefficients, and the levels
        ``L0`` at the times of ``drawn``."""
        r = self.region
        return np.c_[lam, g[:, r.free]] if r.sloped else g[:, r.free]

    def holding_many(self, v: float, parts: int = 1) -> Array:
        """Points to look down from with as many rows at ordinary levels as
        there are free coefficients (two or more): a valley is then a set of
        such rows, and those of ``starts`` hold one."""
        r, k = self.region, self.region.free.size
        rng = _drawn_for(v)
        n = k * (_JOINT if r.thorough else _JOINT // _MORE) // parts
        rows = rng.integers(len(r.rows), size=(n, k))
        with np.errstate(all="ignore"):
            return self.with_rows(v, rows, rng.normal(-0.5, 1.5, (n, k)), rng)

    def with_rows(
        self,
        v: float,
        rows: npt.NDArray[np.intp],
        levels: Array,
        rng: np.random.Generator,
    ) -> Array:
        """Points with the ``rows`` of each at these ``levels``: a set of
        linear equations for its coefficients."""
        time, L0, W, lam = self.drawn(v, len(rows), rng)
        W, A, b = self.equations(time, L0, W, lam, rows, levels)
        g, some = self.region.joined(A, b, lam)
        return self.points_at(L0[some], lam[some], g)

    def equations(
        self,
        time: Array,
        L0: Array,
        W: Array,
        lam: Array,
        rows: npt.NDArray[np.intp],
        levels: Array,
    ) -> tuple[Array, Array, Array]:
        """The linear equations for the coefficients of points whose level
        at ``time`` is ``L0``, with these ``rows`` at the ``levels``, and the
        baseline's own places ``W`` there. (Where its level is not straight
        that is one of the unknowns, and the first of the rows is left out.)"""
        r, scale = self.region, self.region.f.scale
        way = np.exp(lam)[:, None] * (r.times[rows] - time[:, None])
        if scale is _STRAIGHT:
            return W, r.rows[rows] - self.z0, levels - L0[:, None] - way
        tied = np.any(self.z0[r.free] != 0)
        if not tied:
            none = np.zeros((len(rows), r.free.size))
            W = scale.back(L0 - r.coefficients(lam, none) @ self.z0)
        A, b = r.rows[rows], levels - scale.of(W[:, None] + way)
        if tied:
            A[:, 0], b[:, 0] = self.z0, L0 - scale.of(W)
        return W, A, b

    def exchanged(self, v: float, x: Array) -> list[Array]:
        """Points beside ``x`` with one of the rows that it holds at ordinary
        levels, as many as there are coefficients, exchanged for each of the
        others, at several levels: as it is otherwise, and at places and
        slopes at random."""
        r, k = self.region, self.region.free.size
        s0, L0, lam, g = self.place(v, x[None, :])
        level = self.levels(v, x[None, :])[0]
        if not np.all(np.isfinite(level)):
            return []
        order = np.argsort(np.abs(level))
        near, others = order[:k], order[k:]
        if len(others) > _EVERY:
            step = np.linspace(0, len(others) - 1, _EVERY).astype(int)
            others = others[step]
        each = np.array(np.meshgrid(range(k), others, _LEVELS, indexing="ij"))
        out, new, to = each.reshape(3, -1)
        n, at = len(out), np.arange(len(out))
        rows, levels = np.tile(near, (n, 1)), np.tile(level[near], (n, 1))
        rows[at, out.astype(int)] = new.astype(int)
        levels[at, out.astype(int)] = to
        W = r.f.scale.back(L0 - g @ self.z0)
        s0, L0, W, lam = (np.repeat(a, n) for a in (s0, L0, W, lam))
        _, A, b = self.equations(s0, L0, W, lam, rows, levels)
        g, _ = r.joined(A, b, lam)
        first = np.tile(x[: len(x) - k], (len(g), 1))
        return [
            np.c_[first, g[:, r.free]],
            self.with_rows(v, rows, levels, _drawn_for(v)),
        ]

    def through(
        self, v: float, lams: Array, way: Array, held: Any, sizes: Array
    ) -> tuple[Array, Array]:
        """Points with the slopes ``lams`` (or another first coordinate)
        and coefficients in the direction ``way`` at which the rows ``held``
        are at a level (``levels``), and how large the coefficients are;
        those of ``sizes`` where that leaves them open."""
        raise NotImplementedError

    def through_all(
        self,
        v: float,
        lams: Array,
        ways: Sequence[Array],
        held: Sequence[Any],
        sizes: Array,
    ) -> list[tuple[Array, Array]]:
        """``through`` in each of the directions ``ways``."""
        return [
            self.through(v, lams, way, rows, sizes)
            for way, rows in zip(ways, held)
        ]

    def points(self, first: Array, size: Array, way: Array) -> Array:
        """The points with the first coordinates ``first``, where these are
        more than the coefficients, and coefficients of the sizes ``size`` in
        the direction ``way``."""
        g = size[:, None] * way[self.region.free]
        return np.c_[first, g] if self.region.sloped else g

    def _targets(self) -> Array:
        """The levels that a row is held at by ``through``."""
        far = [7.0, 11.0] if self.region.f.link is _LogHazard else []
        return np.r_[_LEVELS, far]

    def _by_table(
        self,
        v: float,
        lams: Array,
        way: Array,
        held: Any,
        places: tuple[Array, Array, Array, Array] | None = None,
    ) -> tuple[Array, Array]:
        """``through`` from a table over the size of the coefficients,
        between its entries, and the entries of ``_BOTH_WAYS``; ``places`` is
        ``place`` at the table's points (``_on_table``), if it is known."""
        r, table, q = self.region, self.table, len(self.table)
        if places is None:
            places = self.place(v, self._on_table(lams, way))
        with np.errstate(all="ignore"):
            level = r.f.levels(
                places, self.z0, r.times[held], r.rows[held]
            ).reshape(len(lams), q, len(held))
            off = level - self._targets()[:, None, None, None]
            *at, m, j, h = np.nonzero(off[:, :, :-1] * off[:, :, 1:] < 0)
            a, b = off[*at, m, j, h], off[*at, m, j + 1, h]
            size = table[j] + a / (a - b) * (table[j + 1] - table[j])
        size = np.r_[size, np.tile(_BOTH_WAYS, len(lams))]
        first = np.r_[lams[m], np.repeat(lams, _BOTH_WAYS.size)]
        some = np.isfinite(size)
        size = size[some]
        return self.points(first[some], size, way), size

    def _on_table(self, lams: Array, way: Array) -> Array:
        q = len(self.table)
        first, size = np.repeat(lams, q), np.tile(self.table, len(lams))
        return self.points(first, size, way)

    def spread(
        self, v: float, firsts: Array, sizes: Array
    ) -> tuple[Array, npt.NDArray[np.intp]]:
        """``starts`` with the first arguments ``firsts`` and ``sizes`` of
        ``through``, along every direction."""
        r = self.region
        ways = list(r.directions())
        held = [r.ranked((r.rows - self.z0) @ way) for way in ways]
        found = self.through_all(v, firsts, ways, held, sizes)
        number = [2 * n + (size > 0) for n, (_, size) in enumerate(found)]
        return np.vstack([x for x, _ in found]), np.concatenate(number)

    def beside(self, v: float, x: Array) -> Array:
        """Points beside ``x`` to look down from, where its levels run far:
        each such valley has one or a few rows at an ordinary level and the
        others far to either side, so with the coefficients turned a little,
        and with a row next to the one nearest 0 held in its place."""
        r = self.region
        level = self.levels(v, x[None, :])[0]
        if not r.free.size or np.max(np.abs(level)) < _RUN:
            return np.empty((0, len(x)))
        g = self.place(v, x[None, :])[3]
        firsts = self.beginnings(v, x)
        size = float(np.linalg.norm(g[0]))
        ways = [g[0] / size]
        if r.free.size > 1:
            turns = r.directions()[: 2 * r.free.size + 6]
            turns = turns / np.linalg.norm(turns, axis=1, keepdims=True)
            ways += [
                ways[0] + by * turn
                for by in (-0.3, -0.1, -0.03, 0.03, 0.1, 0.3)
                for turn in turns
            ]
        near = int(np.argmin(np.abs(level)))
        held = []
        for way in ways:
            order = np.argsort((r.rows - self.z0) @ way)
            at = int(np.flatnonzero(order == near)[0])
            held.append(order[max(at - 2, 0) : at + 3])
        sizes = size * np.array([0.5, 1.0, 2.0])
        found = self.through_all(v, firsts, ways, held, sizes)
        return np.vstack([x for x, _ in found])

    def flatter(self, x: Array) -> Array:
        """The first coordinate of the point ``x`` with the slope less by each
        of ``_ALONG``, as far as the valleys that run to a slope of 0 go."""
        return x[0] - np.log(_ALONG)

    def further(self, v: float, x: Array) -> Array:
        """Points along the valley at ``x``, if it runs on as the slope goes
        to 0: the coefficients grow by a power of what the slope falls by,
        with the row nearest a level of 0 held at its own. (Its floor bends,
        and a descent stops long before the last of it.)"""
        if not self.region.sloped or len(x) < 2:
            return np.empty((0, len(x)))
        level = self.levels(v, x[None, :])[0]
        near = int(np.argmin(np.abs(level)))
        first, q = self.flatter(x), len(_POWERS)
        size = (_ALONG[:, None] ** _POWERS).reshape(-1, 1)
        points = np.c_[np.repeat(first, q), size * x[1:]]
        off = self.levels(v, points)[:, near] - level[near]
        off = off.reshape(len(first), q)
        i, j = np.nonzero(off[:, :-1] * off[:, 1:] < 0)
        share = off[i, j] / (off[i, j] - off[i, j + 1])
        power = _POWERS[j] + share * (_POWERS[j + 1] - _POWERS[j])
        size = _ALONG[i] ** power
        return np.c_[first[i], size[:, None] * x[1:]]

    def beginnings(self, v: float, x: Array) -> Array:
        """The first arguments of ``through`` for points beside ``x``."""
        return self.place(v, x[None, :])[2]

    def taken_over(self, v: float, known: list[_Valley]) -> list[_Valley]:
        """The valleys ``known`` in the first of the coordinates that are in
        these too, in these."""
        return []

    def limit(self, way: float) -> tuple[float, bool]:
        """The last value looked at on the side ``way``, and whether there
        are others past it."""
        raise NotImplementedError

    def within(self, v: float, x: Array) -> Array:
        """The points ``x`` with the slope inside the range looked at."""
        return x

    def deviance(self, v: float, x: Array) -> Array:
        return self.region.deviance(*self.place(v, x), self.z0, self.steepest)

    def at(self, v: float) -> Callable[[Array], Array]:
        return partial(self.deviance, v)

    def levels(self, v: float, x: Array) -> Array:
        """The level of each row at its time."""
        r = self.region
        return r.f.levels(self.place(v, x), self.z0, r.times, r.rows)

    def metric(
        self, v: float, x: Array, still: float = 1.0
    ) -> tuple[Array, Array, Array]:
        """How the levels of the rows near 0 move with the coordinates at
        the points ``x``: the roots of the rows' weights in it; its singular
        vectors on their side; and the steps in the coordinates that move
        them by 1 in all along each (a matrix for each point, as ``B`` of
        ``_descend``). The slope's own move counts ``still`` times."""
        m, p = x.shape
        level = np.nan_to_num(self.levels(v, x), nan=1e9)
        J = np.empty((*level.shape, p))
        for j in range(p):
            h = np.zeros(x.shape)
            h[:, j] = 1e-5 * np.maximum(1.0, np.abs(x[:, j]))
            rise = self.levels(v, x + h) - self.levels(v, x - h)
            J[:, :, j] = np.nan_to_num(rise / (2.0 * h[:, j : j + 1]))
        weight = np.exp(-0.5 * np.minimum(np.abs(level), 20.0))
        # (and the slope itself by about 1 on the log)
        own = np.broadcast_to(np.diag(still * self.own(p)), (m, p, p))
        J = np.concatenate([J * weight[:, :, None], own], axis=1)
        # (not by its square: far out one way is 1e6 times as steep)
        size = np.sqrt(np.sum(J**2, axis=1)) + 1e-12
        least = np.broadcast_to(1e-9 * np.eye(p), (m, p, p))
        J = np.concatenate([J / size[:, None, :], least], axis=1)
        U, S, V = finite_svd(np.nan_to_num(J), full_matrices=False)
        steps = np.swapaxes(V, 1, 2) / S[:, None, :] / size[:, :, None]
        return weight, U[:, : level.shape[1]], steps

    def scales(self, v: float, x: Array) -> Array:
        """The scales that the steps from the points ``x`` start with:
        those at which the levels of the rows near 0 move by about 1."""
        return self.metric(v, x)[2]

    def carried(
        self, v: float, to: float, x: Array, still: float = 1.0
    ) -> Array:
        """The points ``x`` at the value ``v`` taken to the value ``to``:
        the coordinates moved so that the rows near 0 keep their levels, as
        those of a valley do (``still``: as in ``metric``)."""
        weight, U, steps = self.metric(v, x, still)
        off = np.nan_to_num(self.levels(to, x) - self.levels(v, x))
        along = np.einsum("mij,mi->mj", U, off * weight)
        return x - np.einsum("mij,mj->mi", steps, along)

    def own(self, p: int) -> Array:
        """How much each coordinate's own move counts beside the levels'."""
        return np.zeros(p)

    def told_apart(self, end: float) -> float:
        """How far another value is from the end ``end`` at the most that is
        taken as the same."""
        return SHORT * abs(end - self.hat)

    def slope_at(self, v: float, away: Array, g: Array, branch: int) -> Array:
        """The log of 1 / sigma of a hazard whose threshold lies ``away``
        before the first failure, where the level moves by ``g`` with the
        covariates: the ``branch``-th, where there are several."""
        raise NotImplementedError

    def level_from(self, v: float, start: Array, power: float) -> Any:
        """The time that the function is of, and the level there of a hazard
        that goes as a ``power`` of the time from the threshold ``start``."""
        raise NotImplementedError

    # -- the ends of its values over the region -----------------------------
    def no_matter(self, way: float, end: float) -> bool:
        """Whether it is of no use to know that the region goes on past
        ``end`` on the side ``way``."""
        return False

    def keep(self, v: float, valleys: list[_Valley]) -> None:
        """Take note of the ``valleys`` at the value ``v``."""

    def short_way(self, way: float, crit: float) -> End | None:
        """``end``, from what other looks have seen of the region; ``None``
        where that is not enough."""
        return None

    def _from_points(
        self,
        at: Array,
        x: Array,
        d: Array,
        chart: npt.NDArray[np.intp],
        way: float,
        crit: float,
    ) -> End | None:
        """``short_way`` from the points ``x`` in the region, where the
        function is ``at``, the deviance ``d`` and the coordinates those of
        ``chart``. The walk starts at the furthest of them, once the values
        up to it are seen to be in the region too."""
        if not at.size:
            return None
        limit, goes_on = self.limit(way)
        far = min(np.max(way * (at - self.hat)), way * (limit - self.hat))
        if not far > 2.0 * self.step:
            return None
        line, before = _Line(self, crit), 0.0
        valleys: list[_Valley] = []
        for share in _SHARES:
            v = self.hat + way * share * far
            near = np.argsort(np.abs(at - v))[:_KEPT]
            known = [_Valley(x[i], d[i], int(chart[i])) for i in near]
            found = line.on(v, known, v)
            low = _least(found)
            # (one that rises and falls again could be past a gap, and one
            # that is near the critical value over one between two of these)
            if not low < _WELL_INSIDE * crit or before > low + 0.05 * crit:
                return None
            before, valleys = low, found
        rest = np.sqrt(crit / max(before, 0.01 * crit)) - 1.0
        step = max(1.05 * float(rest), 1e-3) * far
        return line.out(v, valleys, way, step, limit, goes_on, self.hat)

    def end(self, way: float, crit: float) -> End:
        """The end on the side ``way`` of its values over the region at
        ``crit``: where the least deviance crosses ``crit``, or infinite
        where it is still below it at the last value (``limit``)."""
        with np.errstate(all="ignore"):
            hat = _Valley(self.x_hat, 0.0)
            line = _Line(self, crit)
            return line.out(self.hat, [hat], way, self.step, *self.limit(way))

    def where(self, theta: Array) -> tuple[Array, int]:
        """The coordinates of the parameters ``theta``, and in which of the
        ``charts``."""
        r = self.region
        _, lam, g = r.f.split(theta)
        return np.r_[[lam] if r.sloped else [], g[r.free]], 0

    def valleys_at(
        self, theta: Array | None, v: float, inside: bool
    ) -> list[_Valley]:
        """The valley at the value ``v`` that the parameters ``theta`` are in,
        if they are ``inside`` the region."""
        if theta is None or not inside:
            return []
        x, n = self.where(theta)
        got = self.region.follow(self.charts[n], v, x[None, :])
        return [_Valley(a.x, a.d, n) for a in got]

    def reaches(
        self,
        way: float,
        crit: float,
        end: End,
        found: float,
        theta: Array | None = None,
    ) -> End:
        """``end``, or where another search came to a value ``found``
        further out, the end of the region followed back from it: it is one
        piece from the estimate to there, and goes on, or a piece of its own
        ``beyond``. (A value outside the region says nothing. Where the
        parameters ``theta`` that the search came to are in it, and it is not
        seen to be, these coordinates do not reach there.)"""
        further = min(way * (found - end.value), 1e3)
        if not further > self.told_apart(end.value):
            return end
        with np.errstate(all="ignore"):
            line = _Line(self, crit)
            if not np.isfinite(found):
                found = self.limit(way)[0]
            start = found - way * line.near(found - self.hat)
            inside = theta is not None and self.region.has(theta, crit)
            there = line.look(start, self.valleys_at(theta, start, inside))
            if not _least(there) <= crit:
                return End(end.value, False) if inside else end
            # (just past the end the others saw every value rejected: this
            # valley is another piece, unless they missed it there)
            past = end.value + way * line.near(end.value - self.hat)
            back = line.out(start, there, -way, 0.1 * further, past)
            if not back.seen:
                return End(end.value, False, left=back.left)
            if np.isfinite(back.value):
                return End(end.value, True, beyond=True)
            step = 0.1 * abs(start - self.hat)
            return line.out(start, there, way, step, *self.limit(way))


class _Quantile(_Held):
    """The time at which the level at the covariates ``z0`` is ``L0``: the
    slope, where it moves, and the free coefficients are left."""

    def known(self, v: float) -> tuple[float, float]:
        """The time and the level there that the value ``v`` gives."""
        return v, self.L0

    def __init__(
        self, region: LinearRegion, L0: float, z0: Array, at: float
    ) -> None:
        super().__init__(region, region.steepest)
        self.L0, self.z0, self.hat = L0, np.asarray(z0, dtype=float), at
        self.step = 0.1 * min(region.wide, float(np.exp(-region.lam)))
        own = [region.lam] if region.sloped else []
        self.x_hat = np.array([*own, *region.g[region.free]])
        if region.sloped and region.sharpest > region.steepest:
            self.charts.append(_Threshold(self))

    def limit(self, way: float) -> tuple[float, bool]:
        # (where its exponential is no double, or, of a time that is not in
        # logs, some way out)
        if self.region.f.base.logged:
            return _LAST * way, False
        return self.hat + way * _FAR * self.region.wide, True

    def within(self, v: float, x: Array) -> Array:
        r = self.region
        if not r.sloped:
            return x
        x = np.array(x)
        far = np.array(abs(self.known(v)[0] - r.middle) + r.wide)
        x[:, 0] = np.clip(x[:, 0], r.wall(far) + _WALL, self.steepest - 0.5)
        return x

    def place(self, v: float, x: Array) -> tuple[Array, Array, Array, Array]:
        r, m = self.region, len(x)
        lam = x[:, 0] if r.sloped else np.full(m, r.lam)
        g = r.coefficients(lam, x[:, int(r.sloped) :])
        time, level = self.known(v)
        return np.full(m, time), np.full(m, level), lam, g

    def slope_at(self, v: float, away: Array, g: Array, branch: int) -> Array:
        time, at = self.known(v)
        W0 = self.region.f.scale.back(at - g @ self.z0)
        by = W0 / (time - self.region.f.first + away)
        return np.log(np.where(by > 0, by, np.nan))

    def level_from(self, v: float, start: Array, power: float) -> Any:
        return self.known(v)

    def own(self, p: int) -> Array:
        out = np.zeros(p)
        if self.region.sloped:
            out[0] = np.sqrt(len(self.region.rows))
        return out

    def starts(self, v: float) -> tuple[Array, npt.NDArray[np.intp]]:
        """For each slope and direction of the coefficients, the size at
        which one of several rows is at an ordinary level, or a range of
        sizes."""
        r = self.region
        lams = np.array([r.lam])
        if r.sloped:
            lams = np.r_[_SLOPES - np.log(r.wide), r.lam + _NEAR]
            if r.f.link is _LogHazard and not r.f.runs:
                lams = np.r_[lams, _FLATTER - np.log(r.wide)]
            # (and those at which the level moves by about 1 on the way
            # from the data to a value far out)
            away = abs(self.known(v)[0] - r.middle)
            if away > 4.0 * r.wide:
                lams = np.r_[lams, np.arange(-3.0, 3.1, 1.0) - np.log(away)]
        return self.spread(v, lams, np.zeros(0))

    def drawn(
        self, v: float, n: int, rng: np.random.Generator
    ) -> tuple[Array, Array, Array, Array]:
        r = self.region
        time, level = self.known(v)
        lams = np.r_[_SLOPES - np.log(r.wide), r.lam + _NEAR]
        lam = rng.choice(lams, n) + rng.normal(0.0, 0.3, n)
        lam = lam if r.sloped else np.full(n, r.lam)
        return np.full(n, time), np.full(n, level), _places(n, rng), lam

    def through(
        self, v: float, lams: Array, way: Array, held: Any, sizes: Array
    ) -> tuple[Array, Array]:
        r = self.region
        along = (r.rows - self.z0) @ way
        held = held[np.abs(along[held]) > 1e-9 * np.max(np.abs(along))]
        if r.f.scale is _STRAIGHT and held.size:
            time, at = self.known(v)
            level = at + np.outer(np.exp(lams), r.times[held] - time)
            found = [
                (target[:, None] - level) / along[held]
                for target in r.levels(lams)
            ]
            size = np.concatenate([q.ravel() for q in found])
            lam = np.tile(np.repeat(lams, held.size), len(found))
        else:
            lam, size = self._solved(v, lams, way, held)
            size = np.r_[size, np.tile(_BOTH_WAYS, lams.size)]
            lam = np.r_[lam, np.repeat(lams, _BOTH_WAYS.size)]
        g = size[:, None] * way[r.free]
        return (np.c_[lam, g] if r.sloped else g), size

    def _solved(
        self, v: float, lams: Array, way: Array, held: Any
    ) -> tuple[Array, Array]:
        """The slopes and the sizes of the coefficients at which a row of
        ``held`` is at a level, for a baseline whose own level is not
        straight: from a table over the size, between its entries."""
        r, back = self.region, self.region.f.scale.back
        time, level = self.known(v)
        targets = _LEVELS
        if r.f.link is _LogHazard:
            targets = np.r_[targets, 7.0, 11.0]
        with np.errstate(all="ignore"):
            # The way in time, times the slope, from the function's value to
            # a row at its level
            there = back(
                targets[:, None, None]
                - (r.rows[held] @ way)[None, :, None] * _TABLE
            )
            table = there - back(level - (self.z0 @ way) * _TABLE)
            asked = np.outer(r.times[held] - time, np.exp(lams))
            off = table[:, :, None, :] - asked[None, :, :, None]
            met = off[..., :-1] * off[..., 1:] < 0
        *at, m, j = np.nonzero(met)
        first, last = off[*at, m, j], off[*at, m, j + 1]
        share = first / (first - last)
        return lams[m], _TABLE[j] + share * (_TABLE[j + 1] - _TABLE[j])


class _Level(_Quantile):
    """The level at the covariates ``z0`` and at ``time``, as far as ``on``
    (``LinearRegion.level``) still changes with it."""

    def __init__(
        self, region: LinearRegion, time: float, z0: Array, on: str
    ) -> None:
        self.time, self.on = time, on
        z0 = np.asarray(z0, dtype=float)
        W = (time - region.mu) * np.exp(region.lam)
        at = float(region.f.scale.of(np.array([W]))[0]) + float(region.g @ z0)
        super().__init__(region, np.nan, z0, at)
        self.step = 0.1

    def known(self, v: float) -> tuple[float, float]:
        return self.time, v

    def told_apart(self, end: float) -> float:
        # (a level is the log of a hazard, or as good as)
        return min(super().told_apart(end), _SAME_LEVEL)

    def keep(self, v: float, valleys: list[_Valley]) -> None:
        self.region.points.keep(self, v, valleys)

    def short_way(self, way: float, crit: float) -> End | None:
        """``end``, from the points of the region that looks at other times
        (or covariates) have been at: each is one here too, at a level of its
        own."""
        points = self.region.points
        if not points.kept or len(self.charts) > 2:
            return None
        with np.errstate(all="ignore"):
            L = self.seen_at()
            _, _, x, d, chart = points.kept[0][3:]
            inside = np.isfinite(L) & (d < crit)
            return self._from_points(
                L[inside],
                x[inside],
                d[inside],
                chart[inside].astype(int),
                way,
                crit,
            )

    def seen_at(self) -> Array:
        """The level at each of the points that other looks have been at."""
        return self.region.points.levels(self.time, self.z0)[0]

    def furthest(self, way: float, crit: float) -> list[Array]:
        """The parameters at the points of the region with the furthest
        levels on the side ``way``, of those that looks have been at."""
        if not self.region.points.kept:
            return []
        level = way * self.seen_at()
        s0, L0, lam, g, z0, _, d, _ = self.region.points.kept[0]
        level = np.where(np.isfinite(level) & (d < crit), level, -np.inf)
        at = np.argsort(-level)[:_FURTHEST_KEPT]
        some = [i for i in at if np.isfinite(level[i])]
        f = self.region.f
        return [f.params(s0[i], L0[i], lam[i], g[i], z0[i]) for i in some]

    def limit(self, way: float) -> tuple[float, bool]:
        # (to where the survival is 0, or 1, to the last double; its log,
        # and what it is short of 1, go on from there)
        f = self.region.f
        if way > 0 and self.on == "Hf":
            last = {_LogHazard: f.link.high - 1.0, _Probit: _LAST_PROBIT}
            return max(last.get(f.link, _LAST), self.hat + 1.0), True
        logit = _NEVER if way > 0 else _SURE if self.on == "sf" else _SURER
        last_level = f.level_of_logit(logit)
        # (an estimate past there has its bound there too)
        return way * max(way * last_level, way * self.hat + 1e-6), False


class Steps(NamedTuple):
    """The times and covariates that a survival depends on, up to a time,
    along covariates that change in steps: the start and the end of each step
    (values of ``LinearLikelihood.time``; of an accelerated life, how long it
    is, and how much of it lies before the age ``given``) and its row."""

    start: Array
    end: Array
    rows: Array


class _Path(_Level):
    """The level of a survival at ``time`` along the ``steps`` of its
    covariates, in the coordinates of a level: the slope and the free
    coefficients are left. The place of the time on the baseline's standard
    law is where the hazards over the steps come to that level's."""

    dear = True

    def __init__(
        self, region: LinearRegion, time: float, steps: Steps, on: str
    ) -> None:
        super().__init__(region, time, steps.rows[-1], on)
        self.steps, f = steps, region.f
        # (as much as a rate's, and as much again for the hazards)
        self.most = 2.0 * _MOST_SPENT
        #: The level as a function of the log of the cumulative hazard
        self.own_scale = {
            _LogOdds: _LOG_H["logistic"],
            _Probit: _LOG_H["normal"],
        }.get(f.link, _STRAIGHT)
        self.ages = f.kind == ACCELERATED_FAILURE_TIME
        # (with a normal baseline the hazard on the odds can fall between two
        # rises, as its place moves)
        odds = f.kind == PROPORTIONAL_ODDS and f.base.law == "normal"
        self.most_places, self.branch = 1 + 2 * odds, 0
        #: The places at the value looked at last, for all the charts
        self.found: dict[tuple[float, bytes, bytes], Array] = {}
        W = np.array([(time - region.mu) * np.exp(region.lam)])
        lam, g = np.array([region.lam]), region.g[None, :]
        self.hat = float(self.level_at(W, lam, g)[0])
        #: Whether the place says next to nothing of the level, so that no
        #: valley can be followed by it: the odds, or the hazard, of a
        #: logistic baseline grow evenly far out, and the survival from an age
        #: that is far out too is that of the slope and coefficients alone
        beside = np.r_[W - 0.01, W + 0.01]
        ways = [np.repeat(way, 2, axis=0) for way in self.ways(lam, g)]
        with np.errstate(all="ignore"):
            moved = np.diff(self.log_hazard(beside, ways))[0]
        self.adrift = bool(moved < _TELLS * 0.02)
        if odds:
            self.table, self.together = _TABLE[1::4], True
            self.branch = self.number(W, lam, g)
            self.charts = [self]
            for n in range(3):
                if n != self.branch:
                    other = copy(self)
                    other.branch, other.charts = n, []
                    other.charts.append(other)
                    self.charts.append(other)

    def end(self, way: float, crit: float) -> End:
        if self.adrift:
            return End(self.hat, False, left=True)
        return super().end(way, crit)

    def short_way(self, way: float, crit: float) -> End | None:
        return None if self.adrift else super().short_way(way, crit)

    def number(self, W: Array, lam: Array, g: Array) -> int:
        """Which of the ``places`` of its level the place ``W`` is."""
        if self.most_places == 1:
            return 0
        level = float(self.level_at(W, lam, g)[0])
        off = np.abs(self.places(level, lam, g)[0] - W)
        return int(np.argmin(np.where(np.isnan(off), np.inf, off)))

    def where(self, theta: Array) -> tuple[Array, int]:
        x, _ = super().where(theta)
        mu, lam, g = self.region.f.split(theta)
        W = np.array([(self.time - mu) * np.exp(lam)])
        n = self.number(W, np.array([lam]), g[None, :])
        branches = [getattr(chart, "branch", 0) for chart in self.charts]
        return x, branches.index(n)

    def ways(self, lam: Array, g: Array) -> tuple[Array, ...]:
        """The ways in time, times the slope, from ``time`` to the start and
        to the end of each step and from the one to the other, and the
        coefficients' share of its level. (An accelerated life has one step,
        of its age, with none.)"""
        slope = np.exp(lam)[:, None]
        start, end, rows = self.steps
        u = g @ rows.T
        if self.ages:
            by, u = u / slope, np.zeros((len(lam), 1))
            start, end = (
                _log_total(by + np.log(s))[:, None] for s in (start, end)
            )
        ways = (slope * way for way in (start - self.time, end - self.time))
        return (*ways, slope * (end - start), u)

    def log_hazard(self, W: Array, ways: Sequence[Array]) -> Array:
        """The log of the cumulative hazard over the steps, with ``time`` at
        the places ``W`` on the baseline's standard law."""
        f = self.region.f
        start, end, long, u = ways
        # (a step starts where the one before it ends)
        after = f.scale.of(W[:, None] + end)
        self.region.spent += after.size
        before = f.scale.of(W[:, None] + start[:, :1])
        before = np.c_[before, after[:, :-1]]
        apart = long
        if f.scale is not _STRAIGHT:
            # (two places that are alike, for how far out they are: as in
            # ``neg_ll``)
            middle = W[:, None] + 0.5 * (start + end)
            alike = long < 1e-4 * np.maximum(1.0, np.abs(middle))
            apart = np.array(after - before)
            rise = np.exp(f.scale.slope(middle[alike]))
            apart[alike] = np.broadcast_to(long, alike.shape)[alike] * rise
        apart = np.where(np.isneginf(before), np.inf, apart)
        a, b = before + u, after + u
        if f.link is _LogHazard:
            each = b + _log1mexp(apart)
        elif f.link is _LogOdds:
            # (``b`` less a level ``a`` that is far up is what they differ by)
            over = apart - np.log1p(np.exp(-np.maximum(a, 0.0)))
            over = np.where(a > 0.0, over, b - np.logaddexp(0.0, a))
            each = _log_softplus(over + _log1mexp(apart))
        else:
            lost = f.link.mass(a, b, apart) - f.link.sf(a)
            lost = np.where(np.isneginf(a), f.link.ff(b), lost)
            each = np.where(lost < -30.0, lost, np.log(-_log1mexp(-lost)))
            # (next to nothing is left)
            hazard = f.link.sf(a) - f.link.sf(b)
            each = np.where(lost > -0.5, np.log(hazard), each)
        return _log_total(each)

    def level_at(self, W: Array, lam: Array, g: Array) -> Array:
        """The level with ``time`` at the place ``W``."""
        with np.errstate(all="ignore"):
            return self.own_scale.back(self.log_hazard(W, self.ways(lam, g)))

    def places(self, v: float, lam: Array, g: Array) -> Array:
        """The places of ``time`` at which the level is ``v``."""
        f, target = self.region.f, float(self.own_scale.of(np.array([v]))[0])
        ways = start, end, _, u = self.ways(lam, g)
        alone = np.all(np.isneginf(start)) and start.shape[1] == 1
        if self.ages and alone:
            return v - end
        if f.link is _LogHazard and f.scale is _STRAIGHT:
            return target - self.log_hazard(np.zeros(len(lam)), ways)[:, None]

        # (on the scale of the places, on which one step from the start on is
        # a straight line)
        at = float(f.scale.back(np.array([v]))[0])

        def off(W: Array, i: npt.NDArray[np.intp]) -> Array:
            H = self.log_hazard(W, [way[i] for way in ways])
            past = f.scale.back(self.own_scale.back(H)) - at
            # (far above it, that can be past all doubles)
            cap = 1e3 * (H - target)
            past = np.where(past > 1.0, np.minimum(past, 1.0 + cap), past)
            # (0 itself counts as above: a change of sign is looked for)
            return np.where(past == 0, 1e-300, past)

        # (at which the last step alone comes to it from the start on)
        first = f.scale.back(v - u[:, -1]) - end[:, -1]
        first = np.where(np.isfinite(first), first, 0.0)
        if self.most_places == 1:
            return _rise(off, first)[:, None]
        key = (v, lam.tobytes(), g.tobytes())
        if key not in self.found:
            if self.found and next(iter(self.found))[0] != v:
                self.found.clear()
            self.found[key] = self._falling(off, first, start, end, u)
        return self.found[key]

    def _falling(
        self,
        off: Callable[[Array, npt.NDArray[np.intp]], Array],
        first: Array,
        start: Array,
        end: Array,
        u: Array,
    ) -> Array:
        """``places`` with a normal baseline on the odds: the hazard over a
        step can fall as its place moves up, while its end is past where a
        law's hazard rate starts to fall, and its start not yet where that
        rises again."""
        out = np.full((len(first), self.most_places), np.nan)
        falls = np.isfinite(start) & (u > _FALLS_FROM)
        rises = np.flatnonzero(~np.any(falls, axis=1))
        out[rises, 0] = _rise(_of_rows(off, rises), first[rises])
        some = np.flatnonzero(np.any(falls, axis=1))
        pieces = 1 + some.size * u.shape[1] ** 2 // _AT_ONCE
        for part in np.array_split(some, pieces) if some.size else []:
            of = _of_rows(off, part)
            grid = self._turns(of, start[part], end[part], u[part])
            out[part] = _between(
                of, *_with_turns(of, grid), self.most_places, _CLOSE
            )
        return out

    def _turns(
        self,
        of: Callable[[Array, npt.NDArray[np.intp]], Array],
        start: Array,
        end: Array,
        u: Array,
    ) -> Array:
        """Places in ascending order, for each row of ``u``, from one below
        all of those at which ``of`` is 0 to one above, with those near which
        it can turn between them."""
        falls = np.isfinite(start) & (u > _FALLS_FROM)
        turn = self.region.f.scale.back(-u)
        a = np.min(np.where(falls, turn - end, np.inf), axis=1)
        b = np.max(np.where(falls, -start, -np.inf), axis=1)
        # (each step comes in, and its hazard stops to grow, over a way that
        # is the shorter the further out it does)
        far = 1.0 + np.abs(turn[..., None])
        about = np.array([0.0, 1.0, 3.0]) * np.log1p(far) / far
        near = [
            (way[..., None] + about).reshape(len(u), -1)
            for way in (turn - end, turn - np.where(falls, start, end))
        ]
        near += [-end, -np.where(falls, start, end)]
        grid = np.clip(np.hstack([a[:, None], *near]), a[:, None], b[:, None])
        grid = np.sort(grid, axis=1)
        cell = np.diff(grid, axis=1) / 3.0
        ends = _around(of, a, b)
        grid = np.c_[ends, b, grid, grid[:, 1:] - cell, grid[:, :-1] + cell]
        return np.sort(grid, axis=1)

    def place(self, v: float, x: Array) -> tuple[Array, Array, Array, Array]:
        r, m = self.region, len(x)
        lam = x[:, 0] if r.sloped else np.full(m, r.lam)
        g = r.coefficients(lam, x[:, int(r.sloped) :])
        with np.errstate(all="ignore"):
            W = self.places(v, lam, g)[:, self.branch]
            level = r.f.scale.of(W) + g @ self.z0
        lam = np.where(np.isnan(W), np.nan, lam)
        return np.full(m, self.time), level, lam, g

    def slope_at(self, v: float, away: Array, g: Array, branch: int) -> Array:
        target = float(self.own_scale.of(np.array([v]))[0])
        first = self.region.f.first - away[:, None]
        start, end = self.steps.start - first, self.steps.end - first
        long = self.steps.end - self.steps.start
        u = g @ self.steps.rows.T

        def off(lam: Array, i: npt.NDArray[np.intp]) -> Array:
            slope = np.exp(lam)[:, None]
            ways = slope * start[i], slope * end[i], slope * long, u[i]
            return self.log_hazard(np.zeros(len(lam)), ways) - target

        near = super().slope_at(v, away, g, branch)
        return _rise(off, np.where(np.isfinite(near), near, 0.0))

    def through(
        self, v: float, lams: Array, way: Array, held: Any, sizes: Array
    ) -> tuple[Array, Array]:
        return self._by_table(v, lams, way, held)

    def through_all(
        self,
        v: float,
        lams: Array,
        ways: Sequence[Array],
        held: Sequence[Any],
        sizes: Array,
    ) -> list[tuple[Array, Array]]:
        # (the places in one go: a few points take as long as many)
        x = [self._on_table(lams, way) for way in ways]
        s0, L0, lam, g = self.place(v, np.vstack(x))
        each = zip(*(np.split(a, len(ways)) for a in (s0, L0, lam, g)))
        return [
            self._by_table(v, lams, way, rows, (a, b, c, d))
            for way, rows, (a, b, c, d) in zip(ways, held, each)
        ]

    def seen_at(self) -> Array:
        W, lam = self.region.points.at(self.time)
        return self.level_at(W, lam, self.region.points.kept[0][3])


class _Rate(_Held):
    """The log of the hazard rate (``on`` ``"hf"``) or of the density
    (``"df"``) at the covariates ``z0`` and at ``time``."""

    def __init__(
        self, region: LinearRegion, on: str, time: float, z0: Array
    ) -> None:
        super().__init__(region, region.steepest)
        r, self.most = region, _MOST_SPENT
        self.on, self.time, self.step = on, time, 0.1
        self.z0 = np.asarray(z0, dtype=float)
        W = np.array([(time - r.mu) * np.exp(r.lam)])
        u = np.array([float(r.g @ self.z0)])
        #: The level at the estimate, and the greatest value there is
        self.level_hat = r.f.scale.of(W) + u
        at_hat = self.value(self.level_hat, np.array([r.lam]), u)
        self.hat, self.top = float(at_hat[0]), np.inf

    def value(
        self, L: Array, lam: Array, u: Array, W: Array | None = None
    ) -> Array:
        """The log of the rate where the level is ``L``, the log of 1 / sigma
        ``lam`` and the coefficients' share of the level ``u``; ``W`` is the
        place of the time on the baseline's standard law, if it is known."""
        f = self.region.f
        out = f.link.density(L) - f.link.sf(L) + lam
        if f.scale is not _STRAIGHT:
            out = out + f.scale.slope(f.scale.back(L - u) if W is None else W)
        if f.base.logged:
            out = out - self.time
        if self.on == "df":
            # (a hazard's own link leaves its survival out)
            H = _exp(L) if f.link is _LogHazard else -f.link.sf(L)
            out = out - H
        return out

    def coordinates(
        self, L: Array, lam: Array, g: Array
    ) -> tuple[Array, npt.NDArray[np.intp]]:
        """Those of the points with the levels ``L``, and in which of the
        ``charts``."""
        raise NotImplementedError

    def drawn(
        self, v: float, n: int, rng: np.random.Generator
    ) -> tuple[Array, Array, Array, Array]:
        r, W = self.region, _places(n, rng)
        L = rng.choice(_AT_LEVELS, n) + rng.normal(0.0, 0.5, n)
        lam = np.full(n, r.lam)
        if r.sloped:
            with np.errstate(all="ignore"):
                u = L - r.f.scale.of(W)
                lam = v - self.value(L, np.zeros(n), u, W)
        return np.full(n, self.time), L, W, lam

    def points_at(self, L0: Array, lam: Array, g: Array) -> Array:
        return self.coordinates(L0, lam, g)[0]

    def where(self, theta: Array) -> tuple[Array, int]:
        f = self.region.f
        mu, lam, g = f.split(theta)
        W = np.array([(self.time - mu) * np.exp(lam)])
        L = f.scale.of(W) + g @ self.z0
        x, chart = self.coordinates(L, np.array([lam]), g[None, :])
        return x[0], int(chart[0])

    def told_apart(self, end: float) -> float:
        return min(super().told_apart(end), _SAME_LEVEL)

    def slope_at(self, v: float, away: Array, g: Array, branch: int) -> Array:
        # In w, the log of the place W of the time asked for: the log of the
        # baseline's own hazard goes from a constant to that of a power of W,
        # 0 or 1; the density of a unit falls again once that has failed
        f, df, u = self.region.f, self.on == "df", g @ self.z0
        way = self.time - f.first + away
        way = np.log(np.where(way > 0, way, np.nan))
        c = v + f.base.logged * self.time - u + way
        known = _hazard_from_0(f.base.law)

        def off(w: Array, i: npt.NDArray[np.intp]) -> tuple[Array, Array]:
            W = np.exp(w)
            level, slope = f.scale.of(W), f.scale.slope(W)
            out, rise = w + level + slope - c[i], 1.0 + known.rise(w)
            if df:
                H = _exp(level + u[i])
                out, rise = out - H, rise - H * W * np.exp(slope)
            return out, rise

        start = known.place(c)
        if not df:
            return _newton(off, start, start - 1.0, start + 1.0) - way
        mode = known.mode(u)
        if branch:
            start = np.minimum(start, mode)
            return _newton(off, start, start - 1.0, mode) - way
        last = f.scale.back(np.log(60.0 + 2.0 * np.abs(c)) - u)
        last = np.maximum(np.log(np.maximum(last, 1.0)), mode) + 1.0
        return _newton(off, last, last, mode) - way

    def level_from(self, v: float, start: Array, power: float) -> Any:
        # (the slope of the cumulative hazard there, times the way to it)
        v = v + self.region.f.base.logged * self.time - np.log(power)
        return self.time, v + np.log(self.time - start)

    def through(
        self, v: float, lams: Array, way: Array, held: Any, sizes: Array
    ) -> tuple[Array, Array]:
        r = self.region
        if r.f.scale is not _STRAIGHT:
            return self._by_table(v, lams, way, held)
        along = (r.rows - self.z0) @ way
        held = held[np.abs(along[held]) > 1e-9 * np.max(np.abs(along))]
        if not held.size:
            return self._by_table(v, lams, way, held)
        with np.errstate(all="ignore"):
            _, L, lam, _ = self.place(v, self.points(lams, 0 * lams, way))
            level = np.outer(np.exp(lam), r.times[held] - self.time)
            size = self._targets()[:, None, None] - (L[:, None] + level)
            size = (size / along[held]).ravel()
        first = np.repeat(lams, held.size)
        first = np.tile(first, len(size) // max(len(first), 1))
        some = np.isfinite(size)
        size = size[some]
        return self.points(first[some], size, way), size

    # -- its ends ------------------------------------------------------------
    def limit(self, way: float) -> tuple[float, bool]:
        if way < 0:
            return self.hat - _DOWN_TO_0, True
        last = min(_LAST, self.top - _AT_TOP * max(1.0, abs(self.top)))
        return max(last, self.hat + 1e-6 * (self.top == np.inf)), False

    def no_matter(self, way: float, end: float) -> bool:
        return way < 0 and end < self.hat + _AS_GOOD_AS_0

    def end(self, way: float, crit: float) -> End:
        return self._topped(super().end(way, crit))

    def reaches(
        self,
        way: float,
        crit: float,
        end: End,
        found: float,
        theta: Array | None = None,
    ) -> End:
        return self._topped(super().reaches(way, crit, end, found, theta))

    def _topped(self, end: End) -> End:
        """``end``, or the greatest value there is for one without end."""
        return end._replace(value=min(end.value, self.top))

    def keep(self, v: float, valleys: list[_Valley]) -> None:
        self.region.rate_points.keep(self, v, valleys)

    def short_way(self, way: float, crit: float) -> End | None:
        points = self.region.rate_points
        if not points.kept:
            return None
        with np.errstate(all="ignore"):
            L, _, d, _ = points.levels(self.time, self.z0)
            lam, g = points.kept[0][2:4]
            at = self.value(L, lam, g @ self.z0)
            some = np.isfinite(at) & (d < crit)
            x, chart = self.coordinates(L[some], lam[some], g[some])
            end = self._from_points(at[some], x, d[some], chart, way, crit)
        return end and self._topped(end)


class _RateByPlace(_Rate):
    """A rate in the coordinates of the place of its time on the baseline's
    standard law, and the free coefficients: these give the level there, and
    the log of the slope is what the rate is short of, one for one. (With the
    level itself for the place, a valley along which the coefficients run off
    is lost, where the level is not straight in the place. Where it is, the
    two are as good.)"""

    def __init__(
        self, region: LinearRegion, on: str, time: float, z0: Array
    ) -> None:
        super().__init__(region, on, time, z0)
        g = region.g[None, :]
        self.x_hat = self.coordinates(self.level_hat, np.zeros(1), g)[0][0]
        if region.sharpest > region.steepest:
            self.charts += [
                _Threshold(self, n) for n in range(1 + (on == "df"))
            ]

    def place(self, v: float, x: Array) -> tuple[Array, Array, Array, Array]:
        r, none = self.region, np.zeros(len(x))
        g = r.coefficients(none, x[:, 1:])
        u = g @ self.z0
        straight = r.f.scale is _STRAIGHT
        L = x[:, 0] if straight else r.f.scale.of(x[:, 0]) + u
        lam = v - self.value(L, none, u, None if straight else x[:, 0])
        if r.free.size < r.beta.size:
            # (a held coefficient of an accelerated life moves the levels
            # with the slope, which does not depend on it)
            g = r.coefficients(lam, x[:, 1:])
        return np.full(len(x), self.time), L, lam, g

    def coordinates(
        self, L: Array, lam: Array, g: Array
    ) -> tuple[Array, npt.NDArray[np.intp]]:
        r = self.region
        if r.f.scale is not _STRAIGHT:
            L = r.f.scale.back(L - g @ self.z0)
        return np.c_[L, g[:, r.free]], np.zeros(len(L), dtype=int)

    def flatter(self, x: Array) -> Array:
        return x[0] * _ALONG

    def points(self, first: Array, size: Array, way: Array) -> Array:
        # (``first`` are levels)
        return self.coordinates(first, first, size[:, None] * way)[0]

    def own(self, p: int) -> Array:
        out = np.zeros(p)
        out[0] = 0.3 * np.sqrt(len(self.region.rows))
        return out

    def within(self, v: float, x: Array) -> Array:
        x, f = np.array(x), self.region.f
        # (a level that is the exponential of the place is no double there)
        last = _LAST if f.base.law == "sev" else 1e5
        x[:, 0] = np.clip(x[:, 0], -1e5, min(last, f.link.high))
        return x

    def starts(self, v: float) -> tuple[Array, npt.NDArray[np.intp]]:
        firsts = np.r_[_AT_LEVELS, self.level_hat + _BESIDE_IT]
        return self.spread(v, firsts, np.zeros(0))

    def beginnings(self, v: float, x: Array) -> Array:
        return self.place(v, x[None, :])[1]


class _RateAtSlope(_Rate):
    """A rate where the slope is held: the free coefficients are left, and
    the level is where the rate has its value, at one place or at several (a
    density is as low on either side of its mode), each with coordinates of
    its own: ``branch`` counts them from the highest level down."""

    def __init__(
        self, region: LinearRegion, on: str, time: float, z0: Array
    ) -> None:
        super().__init__(region, on, time, z0)
        r = region
        self.x_hat = np.array(r.g[r.free])
        # (a normal model's hazard on the odds can fall between two rises)
        odds = r.f.kind == PROPORTIONAL_ODDS and r.f.base.law == "normal"
        self.most_places = max(1 + (on == "df"), 1 + 2 * odds)
        if r.f.scale is _STRAIGHT and (on == "df" or r.f.link is _LogOdds):
            # (the mode of each standard law is at 0, and the hazard of a
            # logistic one rises to 1)
            at = np.array([0.0 if on == "df" else _LAST])
            self.top = float(self.value(at, np.array([r.lam]), 0 * at)[0])
        # The estimate's own first
        self.branch = int(
            self.number(self.level_hat, r.g[None, :] @ self.z0)[0]
        )
        self.order = [self.branch]
        for n in range(self.most_places):
            if n != self.branch:
                other = copy(self)
                other.branch, other.charts = n, []
                other.charts.append(other)
                self.charts.append(other)
                self.order.append(n)

    def places(self, v: Array, u: Array) -> Array:
        """The levels at which the rate is ``v``: for each of these and of
        ``u`` the highest ``most_places``, ``nan`` for one that is not."""
        lam = np.array([self.region.lam])
        near, f = _PLACES[:: 4 if self.most_places == 1 else 1], self.region.f
        # (the hazard can go on rising with the level however high it is, but
        # for the log of a hazard, which is no double past there, and a
        # normal quantile, whose hazard has lost its digits)
        hazards = f.link is _LogHazard
        last = {_LogHazard: 0.0, _Probit: f.link.high}.get(f.link, np.inf)
        far = _FAR_LEVELS[_FAR_LEVELS <= last]
        grid = np.tile(np.r_[near, far], (len(v), 1))
        if f.scale is not _STRAIGHT:
            grid = np.c_[grid, near + u[:, None]]
        grid = np.sort(np.minimum(grid, _LAST if hazards else np.inf), axis=1)

        def off(L: Array, i: npt.NDArray[np.intp]) -> Array:
            if self.region.free.size > 2:
                # (most of the work of the many looks that these take)
                self.region.spent += len(L)
            return self.value(L, lam, u[i]) - v[i]

        with np.errstate(all="ignore"):
            return _crossings(off, grid, self.most_places)

    def number(self, L: Array, u: Array) -> npt.NDArray[np.intp]:
        """Which of the ``places`` of the rate there each of ``L`` is."""
        if self.most_places == 1 or not len(L):
            return np.zeros(len(L), dtype=int)
        v = self.value(L, np.array([self.region.lam]), u)
        off = np.abs(self.places(v, u) - L[:, None])
        return np.argmin(np.where(np.isnan(off), np.inf, off), axis=1)

    def place(self, v: float, x: Array) -> tuple[Array, Array, Array, Array]:
        r, m = self.region, len(x)
        lam = np.full(m, r.lam)
        g = r.coefficients(lam, x)
        u = g @ self.z0
        if r.f.scale is _STRAIGHT:
            # (one answer for all, whatever ``u``)
            L = self.places(np.array([v]), np.zeros(1))
            L = np.repeat(L, m, axis=0)
        else:
            L = self.places(np.full(m, v), u)
        L = L[:, self.branch]
        lam = np.where(np.isnan(L), np.nan, lam)
        return np.full(m, self.time), L, lam, g

    def coordinates(
        self, L: Array, lam: Array, g: Array
    ) -> tuple[Array, npt.NDArray[np.intp]]:
        number = self.number(L, g @ self.z0)
        chart = np.argsort(self.order)[number]
        return g[:, self.region.free], chart

    def points(self, first: Array, size: Array, way: Array) -> Array:
        return size[:, None] * way[self.region.free]

    def starts(self, v: float) -> tuple[Array, npt.NDArray[np.intp]]:
        return self.spread(v, np.zeros(1), np.zeros(0))

    def beginnings(self, v: float, x: Array) -> Array:
        return np.zeros(1)


class _Slope(_Held):
    """The log of 1 / sigma: the level at the middle of the data and the
    free coefficients are left."""

    def __init__(self, region: LinearRegion) -> None:
        super().__init__(region, region.sharpest)
        r = region
        self.z0 = np.mean(r.rows, axis=0)
        self.hat, self.step = r.lam, 0.1
        # The level there at the estimate
        W = (r.middle - r.mu) * np.exp(r.lam)
        level = float(r.f.scale.of(np.array([W]))[0]) + float(r.g @ self.z0)
        self.x_hat = np.array([level, *r.g[r.free]])
        if r.sharpest > r.steepest:
            self.charts.append(_Threshold(self))

    def limit(self, way: float) -> tuple[float, bool]:
        # (a slope that is 0, or without end, for these data)
        r = self.region
        if way > 0:
            return r.sharpest - 1e-6, True
        return float(r.flattest(np.array(r.wide))) + 1e-6, True

    def place(self, v: float, x: Array) -> tuple[Array, Array, Array, Array]:
        r, m = self.region, len(x)
        lam = np.full(m, v)
        g = r.coefficients(lam, x[:, 1:])
        return np.full(m, r.middle), x[:, 0], lam, g

    def starts(self, v: float) -> tuple[Array, npt.NDArray[np.intp]]:
        """For each direction and size of the coefficients, the level at
        which one of several rows is at an ordinary one."""
        sizes = _BOTH_WAYS if self.region.free.size else np.zeros(1)
        return self.spread(v, np.array([v]), sizes)

    def drawn(
        self, v: float, n: int, rng: np.random.Generator
    ) -> tuple[Array, Array, Array, Array]:
        L = rng.choice(_AT_LEVELS, n) + rng.normal(0.0, 0.5, n)
        time = np.full(n, self.region.middle)
        return time, L, _places(n, rng), np.full(n, v)

    def points_at(self, L0: Array, lam: Array, g: Array) -> Array:
        return np.c_[L0, g[:, self.region.free]]

    def slope_at(self, v: float, away: Array, g: Array, branch: int) -> Array:
        return np.full(len(away), v)

    def through(
        self, v: float, lams: Array, way: Array, held: Any, sizes: Array
    ) -> tuple[Array, Array]:
        r, scale = self.region, self.region.f.scale
        targets = np.concatenate(r.levels(lams))[:, None, None]
        # The baseline's own place of a row at its level, and so at the
        # middle of the data
        W = scale.back(targets - np.outer(sizes, r.rows[held] @ way))
        W = W - np.exp(v) * (r.times[held] - r.middle)
        start = scale.of(W) + (sizes * (self.z0 @ way))[:, None]
        size = np.broadcast_to(sizes[:, None], start.shape).ravel()
        return np.c_[start.ravel(), size[:, None] * way[r.free]], size


class _Threshold(_Held):
    """The function ``held`` in coordinates for a hazard that comes near to
    starting at a threshold (``LinearLikelihood.steep``): the log of the way
    from there to the first failure, and the free coefficients. The slope is
    then that at which the function has its value."""

    def __init__(self, held: _Held, branch: int = 0) -> None:
        super().__init__(held.region, held.region.sharpest)
        self.held, self.z0, self.branch = held, held.z0, branch
        r = held.region
        self.hat, self.first = held.hat, r.f.first
        #: The last ways looked at, and the power of the way from the
        #: threshold that the hazard goes as
        self.near = float(np.log(r.wide)) - _NEAREST
        self.far = float(np.log(r.wide)) + _FURTHEST
        self.power = 1.0 if r.f.base.law == "logistic" else 2.0

    def place(self, v: float, x: Array) -> tuple[Array, Array, Array, Array]:
        r, m, scale = self.region, len(x), self.region.f.scale
        g = r.coefficients(np.zeros(m), x[:, 1:])
        away = np.exp(x[:, 0])
        lam = self.held.slope_at(v, away, g, self.branch)
        # (from the first failure on, whose way from the threshold is known
        # to all its digits)
        level = scale.of(away * np.exp(lam)) + g @ self.z0
        return np.full(m, self.first), level, lam, g

    def deviance(self, v: float, x: Array) -> Array:
        out, t = super().deviance(v, x), x[:, 0]
        under = np.maximum(self.near + 1.0 - t, 0.0)
        under = under + np.maximum(t - self.far + 1.0, 0.0)
        return np.where(under < 1.0 + _WALL, out + _SOFT * under**2, np.inf)

    def within(self, v: float, x: Array) -> Array:
        x = np.array(x)
        x[:, 0] = np.clip(x[:, 0], self.near, self.far)
        return x

    def own(self, p: int) -> Array:
        out = np.zeros(p)
        out[0] = 0.3 * np.sqrt(len(self.region.rows))
        return out

    def starts(self, v: float) -> tuple[Array, npt.NDArray[np.intp]]:
        ways = _WAYS + float(np.log(self.region.wide))
        return self.spread(v, ways, _BOTH_WAYS)

    def through(
        self, v: float, lams: Array, way: Array, held: Any, sizes: Array
    ) -> tuple[Array, Array]:
        r = self.region
        start = self.first - np.exp(lams)[:, None]
        level, centre = self.baseline(v, start, r.times[held])
        along = (r.rows[held] - centre) @ way
        size = (_LEVELS[:, None, None] - level) / along
        t = np.broadcast_to(lams[None, :, None], size.shape)
        t, size = t.ravel(), size.ravel()
        t = np.r_[t, np.repeat(lams, sizes.size)]
        size = np.r_[size, np.tile(sizes, lams.size)]
        some = np.isfinite(size)
        t, size = t[some], size[some]
        return np.c_[t, size[:, None] * way[r.free]], size

    def with_rows(
        self,
        v: float,
        rows: npt.NDArray[np.intp],
        levels: Array,
        rng: np.random.Generator,
    ) -> Array:
        r, n = self.region, len(rows)
        t = rng.choice(_WAYS, n) + float(np.log(r.wide))
        t = t + rng.normal(0.0, 0.3, n)
        start = self.first - np.exp(t)[:, None]
        level, centre = self.baseline(v, start, r.times[rows])
        none = np.zeros(n)
        g, some = r.joined(r.rows[rows] - centre, levels - level, none)
        return np.c_[t[some], g[:, r.free]]

    def baseline(
        self, v: float, start: Array, times: Array
    ) -> tuple[Array, Array]:
        """The levels at the ``times`` with the threshold at ``start``, and
        the covariates that they are at."""
        after = times - start
        after = np.where(after > 0, after, np.nan)
        if isinstance(self.held, _Slope):
            level = self.region.f.scale.of(after * np.exp(v))
            return level, np.zeros(len(self.z0))
        # (its level less that at the time that the function is of, far from
        # the threshold)
        time, at = self.held.level_from(v, start, self.power)
        return at + self.power * np.log(after / (time - start)), self.z0

    def beginnings(self, v: float, x: Array) -> Array:
        return x[0] + np.array([-2.0, 0.0, 2.0])

    def taken_over(self, v: float, known: list[_Valley]) -> list[_Valley]:
        if not known:
            return []
        x = np.array([a.x for a in known])
        s0, L0, lam, g = self.held.place(v, x)
        W0 = self.region.f.scale.back(L0 - g @ self.z0)
        with np.errstate(all="ignore"):
            t = np.log(self.first - s0 + W0 * np.exp(-lam))
        y = np.c_[t, g[:, self.region.free]][np.isfinite(t)]
        if not len(y):
            return []
        d = self.deviance(v, y)
        return [_Valley(a, float(b)) for a, b in zip(y, d) if np.isfinite(b)]


#: How close a place on a path is come to, for its size (the hazard there has
#: lost a few digits)
_CLOSE = 1e-13
#: And how far from 0 the function that crosses it there can be at the most
_AT_0 = 1e-6
#: How fast the log of the hazard over the steps is to rise with the place at
#: the estimate, for the region to be looked at by it
_TELLS = 1e-3


def _of_rows(
    f: Callable[[Array, npt.NDArray[np.intp]], Array],
    rows: npt.NDArray[np.intp],
) -> Callable[[Array, npt.NDArray[np.intp]], Array]:
    """The functions ``f(x, i)`` of these ``rows``, numbered from 0 on."""
    return lambda x, i: f(x, rows[i])


def _rise(
    f: Callable[[Array, npt.NDArray[np.intp]], Array], near: Array
) -> Array:
    """Where each of the rising functions ``f(x, i)`` crosses 0, looked for
    from ``near`` on; ``nan`` where that is not seen."""
    ends = _around(f, near - 1.0, near + 1.0)
    row = np.arange(len(near))
    v = np.stack([f(ends[:, 0], row), f(ends[:, 1], row)], axis=1)
    return _between(f, ends, v, 1, _CLOSE)[:, 0]


def _around(
    f: Callable[[Array, npt.NDArray[np.intp]], Array], a: Array, b: Array
) -> Array:
    """The places ``a`` and ``b`` of each function ``f(x, i)``, that rises
    before the one and after the other, moved out to where it is below 0 and
    above it."""
    ends = []
    for from_, way in ((a, -1.0), (b, 1.0)):
        at = np.array(from_)
        left = np.flatnonzero(~(way * f(at, np.arange(len(at))) > 0))
        # (those that never come to 0 take one step, the furthest)
        for power in (15, *range(15)):
            if not left.size:
                break
            tried = from_[left] + way * 4.0**power
            there = way * f(tried, left) > 0
            if power == 15:
                left = left[there]
            else:
                at[left] = tried
                left = left[~there]
        ends.append(at)
    return np.stack(ends, axis=1)


class _FromZero(NamedTuple):
    """A standard law whose hazard starts at its 0, a threshold, on a table:
    in the log ``w`` of the place, the log of the ``hazard``, plus ``w``, and
    its slope less 1; and minus the coefficients' share of the level with
    which the density is highest at ``w`` as the slope moves."""

    w: Array
    hazard: Array
    slope: Array
    share: Array

    def rise(self, w: Array) -> Array:
        return np.interp(w, self.w, self.slope)

    def place(self, hazard: Array) -> Array:
        return np.interp(hazard, self.hazard, self.w)

    def mode(self, share: Array) -> Array:
        return np.interp(-share, self.share, self.w)


@lru_cache
def _hazard_from_0(law: str) -> _FromZero:
    """``_FromZero`` of the standard ``law``."""
    far = np.linspace(40.0, 1000.0, 400)
    w = np.r_[-2.0 * far[::-1], np.linspace(-39.99, 39.99, 9000), far[:100]]
    scale, h = _LOG_H[law], 1e-4

    def hazard(w: Array) -> Array:
        W = np.exp(w)
        return scale.of(W) + scale.slope(W)

    with np.errstate(all="ignore"):
        slope = (hazard(w + h) - hazard(w - h)) / (2.0 * h)
        # (at the mode the cumulative hazard is the rate at which the hazard
        # rises over that at which it does itself, all on the log)
        share = w + scale.slope(np.exp(w)) + scale.of(np.exp(w))
        return _FromZero(w, w + hazard(w), slope, share - np.log1p(slope))


def _drawn_for(v: float) -> np.random.Generator:
    """Random numbers that are the same at each look at the value ``v``, and
    others at another: what a look misses the next can find."""
    return np.random.default_rng(np.array([v], dtype=float).view(np.uint32))


def _places(n: int, rng: np.random.Generator) -> Array:
    """``n`` places on a standard law at random: most of them ordinary ones,
    and some far out."""
    ordinary = rng.normal(0.0, 3.0, n)
    far = np.sinh(rng.uniform(-4.0, 4.0, n))
    return np.where(rng.uniform(size=n) < 0.7, ordinary, far)


def _newton(
    f: Callable[[Array, npt.NDArray[np.intp]], tuple[Array, Array]],
    x: Array,
    a: Array,
    b: Array,
) -> Array:
    """Where ``f(x, i)``, which gives its value and its slope as well for
    each of the entries ``i``, crosses 0 between ``a``, where it is below 0,
    and ``b``, where it is above, by Newton's steps from ``x``, or by halves
    where they leave the interval; ``nan`` where it does not."""
    x, a, b = np.array(x), np.array(a), np.array(b)
    there = f(b, np.arange(len(x)))[0] >= 0
    i = np.flatnonzero(there)
    for _ in range(80):
        if not i.size:
            break
        at = x[i]
        value, slope = f(at, i)
        a[i] = np.where(value < 0, at, a[i])
        b[i] = np.where(value < 0, b[i], at)
        new = at - value / slope
        inside = new >= np.minimum(a[i], b[i])
        inside &= new <= np.maximum(a[i], b[i])
        x[i] = np.where(inside, new, 0.5 * (a[i] + b[i]))
        # (the last digits can go to and fro)
        i = i[np.abs(x[i] - at) > 1e-14 * (1.0 + np.abs(at))]
    return np.where(there, x, np.nan)


def _crossings(
    f: Callable[[Array, npt.NDArray[np.intp]], Array],
    grid: Array,
    most: int,
) -> Array:
    """For each row ``i`` of ``grid``, in ascending order, the ``most``
    highest places at which ``f(x, i)`` crosses 0 between its first entry and
    its last, the highest first, and ``nan`` for those that are not there.
    Two on either side of a mode between two entries are found as well."""
    m, q = grid.shape
    row = np.repeat(np.arange(m), q)
    v = f(grid.ravel(), row).reshape(m, q)
    if most > 1:
        # A mode between two entries that both lie below 0, looked for by
        # thirds, is an entry too
        top = np.argmax(np.where(np.isnan(v), -np.inf, v), axis=1)
        best = v[np.arange(m), top]
        i = np.flatnonzero(
            (best < 0) & (best > -3.0) & (0 < top) & (top < q - 1)
        )
        a, b = grid[i, top[i] - 1], grid[i, top[i] + 1]
        for _ in range(60 if i.size else 0):
            c, d = a + (b - a) / 3.0, b - (b - a) / 3.0
            up = f(c, i) < f(d, i)
            a, b = np.where(up, c, a), np.where(up, b, d)
        mode = np.array(grid[:, 0])
        mode[i] = 0.5 * (a + b)
        grid = np.c_[grid, mode]
        order = np.argsort(grid, axis=1)
        grid = np.take_along_axis(grid, order, axis=1)
        v = np.take_along_axis(np.c_[v, f(mode, np.arange(m))], order, axis=1)
    return _between(f, grid, v, most)


def _with_turns(
    f: Callable[[Array, npt.NDArray[np.intp]], Array], grid: Array
) -> tuple[Array, Array]:
    """The entries of ``grid``, in ascending order, and what ``f(x, i)`` is
    there, with the places between them at which it turns, for each ``i`` of
    its rows: those at which it could just reach 0 and turn back."""
    m, q = grid.shape
    v = f(grid.ravel(), np.repeat(np.arange(m), q)).reshape(m, q)
    before, here, after = v[:, :-2], v[:, 1:-1], v[:, 2:]
    up = np.where(here < 0, 1.0, -1.0)
    rise = np.minimum(up * (here - before), up * (here - after))
    fall = np.maximum(up * (here - before), up * (here - after))
    i, j = np.nonzero((rise >= 0) & (np.abs(here) < fall))
    if not i.size:
        return grid, v
    a, b, up = grid[i, j], grid[i, j + 2], up[i, j][:, None]
    parts, some = np.linspace(0.0, 1.0, 33), np.arange(i.size)
    for _ in range(4):
        x = a[:, None] + (b - a)[:, None] * parts
        y = up * f(x.ravel(), np.repeat(i, 33)).reshape(x.shape)
        top = np.argmax(np.where(np.isnan(y), -np.inf, y), axis=1)
        a = x[some, np.maximum(top - 1, 0)]
        b = x[some, np.minimum(top + 1, 32)]
    # (as many more entries for each row; those of others at its first)
    number = np.arange(i.size) - np.searchsorted(i, i)
    turns = np.repeat(grid[:, :1], np.max(number) + 1, axis=1)
    value = np.repeat(v[:, :1], np.max(number) + 1, axis=1)
    turns[i, number], value[i, number] = x[some, top], (up * y)[some, top]
    grid, v = np.c_[grid, turns], np.c_[v, value]
    order = np.argsort(grid, axis=1, kind="stable")
    return (
        np.take_along_axis(grid, order, axis=1),
        np.take_along_axis(v, order, axis=1),
    )


def _between(
    f: Callable[[Array, npt.NDArray[np.intp]], Array],
    grid: Array,
    v: Array,
    most: int,
    close: float = 0.0,
) -> Array:
    """``_crossings`` where ``f`` is ``v`` at the entries of ``grid``; to
    within ``close`` of the size of a place, plus 1, where that is not 0, and
    then only those at which ``f`` is seen to be next to 0."""
    m = len(grid)
    row, cell = np.nonzero(v[:, :-1] * v[:, 1:] < 0)
    a, b = grid[row, cell], grid[row, cell + 1]
    fa, fb = v[row, cell], v[row, cell + 1]
    left = np.flatnonzero(fb != 0)
    for _ in range(100):
        if not left.size:
            break
        a_, b_, fa_, fb_ = a[left], b[left], fa[left], fb[left]
        c = b_ - fb_ * (b_ - a_) / (fb_ - fa_)
        inside = (c > np.minimum(a_, b_)) & (c < np.maximum(a_, b_))
        # (a step past where it seems to be, for the crossing to be seen)
        past = close * (1.0 + np.abs(b_))
        near = np.abs(c - b_) < past
        c = np.where(inside, c, 0.5 * (a_ + b_))
        c = np.where(near, b_ + np.copysign(past, a_ - b_), c)
        fc = f(c, row[left])
        # (the end that stays counts for half: neither is stuck so)
        over = fc * fb_ < 0
        a[left] = np.where(over, b_, a_)
        fa[left] = np.where(over, fb_, 0.5 * fa_)
        b[left], fb[left] = c, fc
        least = np.where(over, 2.0 * past, 0.0)
        least = np.maximum(least, 4e-16 * np.abs(c))
        # (or to where the digits of ``f`` end)
        there = np.abs(fc) <= 10.0 * past
        left = left[~there & (np.abs(c - b_) > least)]
    b[left] = np.nan  # (it was not come to)
    if close:
        b[~(np.abs(fb) < _AT_0)] = np.nan
    out = np.full((m, most), np.nan)
    last = np.searchsorted(row, row, side="right")
    number = last - 1 - np.arange(len(row))
    some = number < most
    out[row[some], number[some]] = b[some]
    return out


def _face_normals(rows: Array) -> Array:
    """The directions square to the faces of the hull of ``rows``, the
    first ``_FACES`` of them; none where they span no volume, or with more
    than three columns (the faces are then too many to work out)."""
    if rows.shape[1] > 3:
        return np.empty((0, rows.shape[1]))
    from scipy.spatial import ConvexHull, QhullError

    try:
        faces = ConvexHull(rows).equations[:, :-1]
    except (QhullError, ValueError):
        return np.empty((0, rows.shape[1]))
    # (to one side each, and once)
    largest = np.argmax(np.abs(faces), axis=1)
    faces = faces / faces[np.arange(len(faces)), largest][:, None]
    return np.unique(np.round(faces, 12), axis=0)[:_FACES]


def _apart(found: list[_Valley], by: float = 1e-6) -> list[_Valley]:
    """The lowest of the valleys ``found``, one of each deviance: a valley
    that runs far is as low at any distance along it."""
    out: list[_Valley] = []
    for v in sorted(found, key=lambda v: v.d):
        if not np.isfinite(v.d) or len(out) == _KEPT:
            break
        if not out or v.d - out[-1].d > by * max(1.0, abs(v.d)):
            out.append(v)
    return out


def _least(valleys: list[_Valley]) -> float:
    return valleys[0].d if valleys else np.inf


class _Line:
    """The least deviance over the coordinates that ``held`` leaves, as a
    function of its value."""

    def __init__(self, held: _Held, crit: float) -> None:
        self.held, self.crit = held, crit
        #: How many looks were taken since a valley was seen to be too rough
        #: to follow, that one included
        self.rough = 0
        self.looks = 0
        #: Whether the valleys are so many that a look can miss some
        self.many = held.region.free.size > 2
        most = held.most * (_FOR_MANY if self.many else 1)
        self.last = held.region.spent + most

    @staticmethod
    def near(apart: float) -> float:
        """How far from an end is taken as at it: a share of its distance
        ``apart`` from the estimate."""
        return max(3e-5 * abs(apart), 1e-9)

    def out(
        self,
        start: float,
        valleys: list[_Valley],
        way: float,
        step: float,
        limit: float,
        goes_on: bool = False,
        origin: float | None = None,
    ) -> End:
        """Where the least deviance first crosses the critical value on the
        side ``way`` of ``start``, whose ``valleys`` are inside the region,
        in steps that start with ``step``; infinite where it is still below
        it at ``limit`` (with ``goes_on``, a value like any other, only
        where it is also level enough to stay there). ``origin`` is where
        the walk to ``start`` began, if not there."""
        origin = start if origin is None else origin
        track = _Track(self, origin)
        track.add(start, valleys)
        least = 1e-6 * step
        looked = abs(start - origin)
        #: (at how many values one was taken for where the valley was lost)
        tried = 0
        for _ in range(_MOST_STEPS):
            if self.rough > _ROUGH_LOOKS or self.looks > _MOST_LOOKS:
                break
            if self.held.region.spent > self.last:
                return End(track.at[-1], False, left=True)
            before = track.least[-1]
            new = track.at[-1] + way * step
            if way * (new - limit) >= 0:
                # (a shorter step is one from there, not at the limit again)
                new, step = limit, abs(limit - track.at[-1])
            valleys = track.ahead(new)
            followed = _least(valleys)
            lost = self.many and followed > self.crit
            if lost and tried < len(track.at):
                # (with many valleys the one followed is soon lost: another
                # goes on, or the step is a shorter one)
                tried = len(track.at)
                valleys = self.look(new, valleys)
            # (one with a threshold is easily lost on the way)
            steep = self.held.region.f.steep
            lost = _least(valleys) > self.crit
            again = steep and (new == limit or lost)
            if self.held.dear and lost:
                again = track.foretold(new) < self.crit
            if again or not valleys:
                valleys = self.look(new, valleys)
            low = _least(valleys)
            # (no further at a time than the deviance is seen to change by
            # little, so that a rise above the critical value is not missed: by
            # the valley followed, if a look finds one that is lower)
            change = min(abs(low - before), abs(followed - before))
            other = lost or low < before
            if self.many and other and low < max(before, 0.5 * self.crit):
                # (another valley, well inside: it goes on there, if it is
                # not across values that are outside)
                if lost or change > 0.3 * self.crit:
                    if step > least and not self._joined(track.at[-1], new):
                        step *= 0.4
                        continue
                    looked = abs(new - origin)
                change = 0.0
            if (
                change > 0.3 * self.crit
                and max(low, before) > -self.crit
                and not self.crit < low < 2.0 * self.crit
                and step > least
            ):
                # (it goes as the square of the step, near the estimate)
                share = np.sqrt(0.2 * self.crit / change)
                step *= min(max(float(share), 0.05), 0.4)
                continue
            far = abs(new - origin)
            if low <= self.crit and far > _AGAIN * looked:
                valleys = self.look(new, valleys)
                looked = far
                low = _least(valleys)
            if low <= self.crit and self._rises(track, new, low):
                step *= 0.4
                if step > least:
                    continue
            if low <= self.crit:
                track.add(new, valleys)
                if new == limit:
                    return End(way * np.inf, not goes_on or track.stays())
                level = abs(low - before) < 0.01 * self.crit
                step *= 2.5 if level else 1.4
                continue
            if not np.isfinite(low):
                # (the digits are lost there: nothing is seen)
                return End(track.at[-1], False)
            stop = track.crossing(new, valleys)
            at_stop = track.least[-1]
            # (just past it, once more from many starts, and with many
            # valleys from others, a little further)
            for n in range(1, 3 if self.many else 2):
                past = stop + way * n * self.near(stop - origin)
                valleys = self.look(past, track.ahead(past), thorough=True)
                low = _least(valleys)
                if low <= self.crit:
                    break
            if low > self.crit:
                # (a jump is of a valley that was lost there, with the least
                # of the others above: the least deviance itself has none)
                jumps = self._jumps(stop, at_stop, track)
                seen = bool(np.isfinite(low)) and not jumps
                rough = self.rough or self._without_a_least(stop, track)
                return End(stop, seen and not rough)
            track.add(past, valleys)
            step = max(0.02 * abs(past - origin), step)
        return End(track.at[-1], False, left=self.many)

    def _joined(self, a: float, b: float) -> bool:
        """Whether looks at values between ``a`` and ``b`` find each inside the
        region."""
        between = (a + share * (b - a) for share in (1 / 3, 2 / 3))
        return all(_least(self.look(s, ())) <= self.crit for s in between)

    def _jumps(self, stop: float, least: float, track: _Track) -> bool:
        """Whether the least deviance at ``stop``, ``least``, is so far below
        the critical value that at the rate at which it has risen it comes to
        that at another value (``_Held.told_apart``)."""
        short = self.crit - least
        if short <= _JUMP * self.crit:
            return False
        for at, d in zip(track.at[::-1], track.least[::-1]):
            if d < least - 0.01 * self.crit:
                further = short * abs(stop - at) / (least - d)
                return bool(further > self.held.told_apart(stop))
        return True

    def _without_a_least(self, stop: float, track: _Track) -> bool:
        """Whether the lowest valley at ``stop`` goes on falling to the last
        way from a threshold to the first failure that is looked at: the
        likelihood then has no limit there, and the end is of the looks."""
        lowest = track.valleys[-1][0]
        held = self.held.charts[lowest.chart]
        if not isinstance(held, _Threshold):
            return False
        t = lowest.x[0]
        back = lowest.x + np.eye(len(lowest.x))[0]
        rise = held.deviance(stop, back[None, :])[0] - lowest.d
        return bool(t < held.near + 1.0 and rise > _JUMP * self.crit)

    def _rises(self, track: _Track, new: float, low: float) -> bool:
        """Whether the least deviance rises between the last value and
        ``new``, where it is ``low``, by enough to be above the critical
        value there: looked at in the middle, where either is near it."""
        high = max(low, track.least[-1])
        if high < 0.5 * self.crit:
            return False
        high += 0.05 * self.crit
        at = 0.5 * (track.at[-1] + new)
        valleys = track.ahead(at) or self.look(at, ())
        again = self.held.region.f.steep or self.held.dear or self.many
        if _least(valleys) > high and again:
            # (the valley at ``new`` can be there as well)
            valleys = self.look(at, valleys)
        return _least(valleys) > high

    def look(
        self, s: float, known: Sequence[_Valley], thorough: bool = False
    ) -> list[_Valley]:
        self.looks += 1
        found = self.held.region.look(self.held, s, known, thorough)
        # (with a threshold the likelihood may have no limit, and a valley is
        # then never at its least: where a look finds one that is lower than
        # the one followed, there can be others that are lower yet)
        low, followed = (
            min((a.d for a in valleys if a.chart), default=np.inf)
            for valleys in (found, known)
        )
        lost = np.isfinite(followed) and low < followed - _ROUGH * self.crit
        if self.rough or (lost and low < self.crit):
            self.rough += 1
        return found

    def on(
        self, a: float, valleys: list[_Valley], s: float, *more: Array
    ) -> list[_Valley]:
        """The ``valleys`` of the value ``a`` at the value ``s``: followed
        down from where they are, from where the levels of the rows near 0
        are kept, with the slope kept too or not, or from ``more``,
        whichever is lowest for each."""
        if not valleys:
            return []
        found: list[_Valley] = []
        for n, held in enumerate(self.held.charts):
            mine = [i for i, v in enumerate(valleys) if v.chart == n]
            if not mine:
                continue
            x = np.array([valleys[i].x for i in mine])
            others = [np.array([at[i] for i in mine]) for at in more]
            tries = [x, held.carried(a, s, x), held.carried(a, s, x, 1e6)]
            tries = [held.within(s, at) for at in [*tries, *others]]
            d = np.array([held.deviance(s, at) for at in tries])
            best = np.array(tries)[np.argmin(d, axis=0), range(len(x))]
            went = held.region.follow(held, s, best)
            found += [_Valley(v.x, v.d, n) for v in went]
        return _apart(found)


class _Track:
    """The valleys of a ``_Line`` followed from one value to the next."""

    def __init__(self, line: _Line, origin: float) -> None:
        self.line, self.crit, self.origin = line, line.crit, origin
        self.at: list[float] = []
        self.least: list[float] = []
        self.valleys: list[list[_Valley]] = []

    def add(self, s: float, valleys: list[_Valley]) -> None:
        self.at.append(s)
        self.least.append(_least(valleys))
        self.valleys.append([v for v in valleys if v.d <= self.crit + _ABOVE])
        self.line.held.keep(s, self.valleys[-1])

    def stays(self) -> bool:
        """Whether the least deviance would stay below the critical value
        if it went on to rise as much again as it has from half as far."""
        far = np.abs(np.array(self.at) - self.at[0])
        half = float(np.interp(0.5 * far[-1], far, self.least))
        rise = 2.0 * (self.least[-1] - half)
        return bool(rise < self.crit - self.least[-1])

    def foretold(self, s: float) -> float:
        """The least deviance at ``s``, had it risen from the last value on
        three times as fast as before it."""
        if len(self.at) == 1:
            return np.inf
        rate = (self.least[-1] - self.least[-2]) / (self.at[-1] - self.at[-2])
        return self.least[-1] + 3.0 * max(rate * (s - self.at[-1]), 0.0)

    def ahead(self, s: float) -> list[_Valley]:
        """The valleys at ``s``, from those at the last value, and from
        where the last two values put them."""
        now, a = self.valleys[-1], self.at[-1]
        if not now or len(self.at) == 1 or not self.valleys[-2]:
            return self.line.on(a, now, s)
        # (the same valley at the one before: the nearest)
        x = np.array([v.x for v in now])
        before = np.array([v.x for v in self.valleys[-2]])
        apart = np.abs(before[None] - x[:, None]) / (1.0 + np.abs(x))[:, None]
        others = np.not_equal.outer(
            [v.chart for v in now], [v.chart for v in self.valleys[-2]]
        )
        far = np.max(apart, axis=2) + np.where(others, 1e9, 0.0)
        same = before[np.argmin(far, axis=1)]
        on = x + (x - same) * (s - a) / (a - self.at[-2])
        return self.line.on(a, now, s, on)

    def crossing(self, out: float, valleys: list[_Valley]) -> float:
        """Where the least deviance crosses the critical value, between the
        last value and ``out``, where it is above it: on the inside, to
        within 1e-7 of its distance from the first."""
        a, da = self.at[-1], self.least[-1]
        b, db = out, _least(valleys)
        root = np.sqrt(self.crit)
        for n in range(60):
            if abs(b - a) <= 1e-7 * abs(a - self.origin) + 1e-12:
                break
            if self.crit - da < 1e-9 * self.crit:
                break
            low, high = np.sqrt(max(da, 0.0)), np.sqrt(db)
            share = (root - low) / (high - low) if np.isfinite(high) else 0.5
            if n % 3 == 2:
                share = 0.5
            s = a + min(max(float(share), 0.02), 0.98) * (b - a)
            found = _apart([*self.ahead(s), *self.line.on(b, valleys, s)])
            d = _least(found)
            if d <= self.crit:
                a, da = s, d
                self.add(s, found)
            else:
                b, db, valleys = s, d, found
        return a
