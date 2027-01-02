r"""Whether a G1 renewal process has a maximum on its data, and whether a fit
is it.

The ``j``-th gap ``x`` of an item (``j`` from 0) is a life stretched by ``(1 +
q)**j``. So its log is the log of a life plus ``j ln(1 + q)``: with a life
whose log has a location and a scale the model *is* the accelerated failure
time regression of the gaps with ``j`` as its covariate, through

.. math::
    z = a + b \ln x + g\, j, \qquad g = -b \ln(1 + q),

which is linear in ``(a, b, g)``, as every ``q`` above -1 is one ``g``. A
failure adds ``ln b + ln f(z)`` (and a constant) and the end of a watch the log
of the chance of passing ``z``. Both are concave for a Weibull (``f`` that of
an extreme value), a LogNormal and a LogLogistic, and with ``b`` known for an
Exponential (1) and a Rayleigh (2). Then

- data have no maximum exactly where a direction of ``(a, b, g)`` lowers no
  row and raises one (:mod:`surpyval.utils.no_maximum_proof`); and
- a fit is proven to be the maximum by the ceiling of
  :mod:`surpyval.utils.maximum_proof`, and is the only one.

*With covariates* the hazard of every gap is multiplied by ``exp(beta'Z)``.
For a Weibull, Exponential or Rayleigh baseline that adds ``beta'Z`` to ``z``,
and all of this holds. For a LogNormal or a LogLogistic it does not: a hazard
that is multiplied is not a life that is stretched, and nothing is proven.

*Any other life*: the likelihood is not known to be concave. Two things are
still proven. If the times that ended in a failure are told apart by ``j`` from
those that did not, it rises for ever as ``q`` runs off. And if some ``q``
stretches one life to every gap that ended in a failure, and to none shorter
than one that did not, a life that can gather around any one time has no upper
limit there (:func:`refusal`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import expit, log_ndtr

from surpyval.recurrent.renewal._no_maximum import (
    ROUNDING,
    ages_of,
    level_gaps,
    life_of,
)
from surpyval.recurrent.renewal._repair_proof import Answer
from surpyval.utils.maximum_proof import prove
from surpyval.utils.no_maximum_proof import Model
from surpyval.utils.no_maximum_proof import prove as prove_data
from surpyval.utils.no_maximum_proof import raising_direction, rows_of

Array = npt.NDArray

#: The laws of ``z``, and ``b`` where it is known.
_LAWS: dict[str, tuple[str, float | None]] = {
    "Weibull": ("cloglog", None),
    "Exponential": ("cloglog", 1.0),
    "Rayleigh": ("cloglog", 2.0),
    "LogNormal": ("probit", None),
    "LogLogistic": ("logit", None),
}


def _law(z: Array, link: str) -> tuple:
    """For a failure and for the end of a watch at ``z``: the log of the
    density or of the chance of passing it, its slope, and minus its second
    derivative."""
    if link == "cloglog":
        e = np.exp(z)
        return (z - e, 1.0 - e, e), (-e, -e, e)
    if link == "logit":
        p = expit(z)
        w = p * (1.0 - p)
        end = -np.logaddexp(0.0, z)
        return (z + 2.0 * end, 1.0 - 2.0 * p, 2.0 * w), (end, -p, w)
    end = log_ndtr(-z)
    ratio = np.exp(-0.5 * z * z - end) / np.sqrt(2.0 * np.pi)
    return (
        (-0.5 * z * z, -z, np.ones_like(z)),
        (end, -ratio, ratio * (ratio - z)),
    )


class G1Problem:
    """The likelihood of the gaps ``x`` in the places ``j`` of their items,
    ``failed`` or not, under the life ``dist``, with the covariates ``Z``;
    with ``trend`` false, that of an ordinary renewal process (``q = 0``),
    whose parameters are given without ``q``."""

    def __init__(
        self,
        x: npt.ArrayLike,
        j: npt.ArrayLike,
        failed: npt.ArrayLike,
        dist: Any,
        Z: npt.ArrayLike | None = None,
        trend: bool = True,
    ) -> None:
        self.trend = trend
        x = np.asarray(x, dtype=float)
        failed = np.asarray(failed, dtype=bool)
        # (a row that ends as it began was not watched)
        seen = failed | (x > 0)
        self.x, self.failed = x[seen], failed[seen]
        place = np.asarray(j, dtype=float) if trend else np.zeros(x.size)
        #: The same for whether there is a maximum, but for their rounding
        self.level = level_gaps(x, place)[seen]
        #: What that rounding can be, as a share of each (of its age)
        ages = ages_of(x, place)[seen]
        with np.errstate(divide="ignore"):
            self.close = ROUNDING * ages / self.x
        self.j = np.asarray(j, dtype=float)[seen]
        rows = np.zeros((x.size, 0)) if Z is None else np.asarray(Z, float)
        self.Z = rows[seen]
        self.name = life_of(dist)
        #: The law of ``z``, ``None`` where nothing is known to be concave
        self.link: str | None = None
        #: ``b``, where the life has it known
        self.b: float | None = None
        if self.name in _LAWS:
            self.link, self.b = _LAWS[self.name]
        if self.Z.shape[1] and self.link != "cloglog":
            self.link = None

    def has_maximum(self) -> Answer:
        """Whether there is a maximum."""
        if self.link is None:
            return self._other_life()
        if self.b is None and self._stretched():
            return _TIGHTENS
        until = np.where(self.failed, self.level, np.inf)
        rows = rows_of(self.level, until, np.column_stack([self.Z, self.j]))
        found = prove_data(
            rows,
            Model(True, self.b is None, True, concave=True, link=self.link),
        )
        if not found.why:
            return Answer(True if found.exists else None)
        return _TIGHTENS if found.why == "law" else _RUNS_OFF

    def _stretched(self) -> bool:
        """Whether one life, stretched by some ``q``, is every time that ended
        in a failure but for the rounding of the ages, and no other time is
        longer (Theorem 1's second case; ``has_maximum`` has it for exact
        numbers). Without covariates."""
        x, j, f = self.x, self.j, self.failed
        if self.Z.shape[1] or not self.trend or np.any(x == 0):
            return False
        if np.unique(j[f]).size < 2:
            return False
        first = int(np.flatnonzero(f)[np.argmin(j[f])])
        last = int(np.flatnonzero(f)[np.argmax(j[f])])
        logs = np.log(x)
        slope = (logs[last] - logs[first]) / (j[last] - j[first])
        over = logs - logs[first] - slope * (j - j[first])
        close = 4.0 * self.close
        return bool(np.all(over <= close) and np.all(over[f] >= -close[f]))

    def _other_life(self) -> Answer:
        from surpyval.recurrent.renewal._no_maximum import _GATHERS

        place = self.j[:, None]
        until = np.where(self.failed, 1.0, np.inf)
        alone = rows_of(np.ones(self.x.size), until, place)
        if raising_direction(Model(False), alone, False) is not None:
            return _RUNS_OFF
        if self.name in _GATHERS:
            until = np.where(self.failed, self.level, np.inf)
            rows = rows_of(self.level, until, place)
            if raising_direction(Model(), rows, True) is not None:
                return _TIGHTENS
        return Answer(None)

    # -- the coordinates ---------------------------------------------------

    def _to(self, params: Array) -> Array:
        """``(a, b, g, *beta)``, less ``b`` where it is known, from ``(q,
        *life, *beta)``."""
        if not self.trend:
            params = np.r_[0.0, params]
        q, beta = params[0], params[self._first_beta() :]
        if self.name == "LogNormal":
            b = 1.0 / params[2]
            a = -params[1] * b
        elif self.b is None:
            b = params[2]
            a = -b * np.log(params[1])
        elif self.name == "Exponential":
            a, b = np.log(params[1]), 1.0
        else:
            a, b = -np.log(2.0 * params[1] ** 2), 2.0
        g = -b * np.log1p(q)
        own = [a] if self.b is not None else [a, b]
        return np.r_[own, [g] if self.trend else [], beta]

    def _back(self, t: Array) -> Array:
        a, rest = t[0], t[1:]
        b = self.b
        if b is None:
            b, rest = rest[0], rest[1:]
        g, beta = (rest[0], rest[1:]) if self.trend else (0.0, rest)
        q = np.expm1(-g / b)
        if self.name == "LogNormal":
            life = [-a / b, 1.0 / b]
        elif self.b is None:
            life = [np.exp(-a / b), b]
        elif self.name == "Exponential":
            life = [np.exp(a)]
        else:
            life = [np.sqrt(0.5 * np.exp(-a))]
        return np.r_[[q] if self.trend else [], life, beta]

    def _first_beta(self) -> int:
        return 3 if self.b is None else 2

    def _function(self) -> tuple[Callable, Callable]:
        y, f = np.log(self.x), self.failed
        place = [self.j] if self.trend else []
        columns = [np.ones(y.size), y, *place, *self.Z.T]
        known = 0.0 if self.b is None else self.b * y
        if self.b is not None:
            del columns[1]
        X = np.column_stack(columns)
        count = float(f.sum())
        link = str(self.link)

        def parts(t: Array) -> tuple:
            fails, ends = _law(X @ t + known, link)
            return tuple(np.where(f, a, b) for a, b in zip(fails, ends))

        def fun(t: Array) -> tuple[float, Array]:
            value, slope, _ = parts(t)
            total, gradient = float(value.sum()), X.T @ slope
            if self.b is None:
                total += count * float(np.log(t[1]))
                gradient[1] += count / t[1]
            return total, gradient

        def information(t: Array) -> Array:
            minus = X.T @ (parts(t)[2][:, None] * X)
            if self.b is None:
                minus[1, 1] += count / t[1] ** 2
            return minus

        return fun, information

    def settle(
        self, params: Array, log_likelihood: float
    ) -> tuple[float | None, Array | None]:
        """The most that the fit ``params``, ``(q, *life, *coefficients)``,
        can be below the maximum, where that is proven; or parameters that are
        proven to be nearer to it than is asked for."""
        if self.link is None:
            return None, None
        fun, information = self._function()
        with np.errstate(all="ignore"):
            proof = prove(
                fun,
                information,
                self._to(np.asarray(params, dtype=float)),
                lambda t: bool(
                    np.all(np.isfinite(t)) and (self.b is not None or t[1] > 0)
                ),
            )
            if not proof.holds:
                return None, None
            if proof.moved:
                return None, self._back(proof.at)
        return proof.short_by, None


_ADVICE = "Watch the items for longer, or fit a model without a trend, "
_RUNS_OFF = Answer(
    False,
    "it keeps rising as q runs off (the times that ended in a failure are "
    "told apart from those that did not by how many failures came before, as "
    "where no item failed twice)",
    _ADVICE + "such as GeneralizedRenewal",
    no_peak=True,
)
_TIGHTENS = Answer(
    False,
    "it has no upper limit as the life concentrates on one time (with the "
    "right q every time between failures is that life stretched, and no item "
    "ran longer without a failure)",
    "Give more failures, or a life whose shape is known (Exponential or "
    "Rayleigh)",
    no_peak=True,
)
