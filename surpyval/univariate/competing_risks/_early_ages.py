r"""The causes' failures at ages too small for a floating-point number.

A Weibull of shape 0.001 and scale 1 has half of its failures below an age of
:math:`10^{-159}` and 38% below :math:`10^{-323}`, the smallest number there
is. A cumulative incidence is an integral over the cause's own probability
``p``, of the chance that no other cause has failed by its quantile at ``p``
(:func:`~._assembly.incidence_on_probability_scale`). Where that quantile
rounds to 0 every other cause was taken not to have started, so that the causes
added up to more than all failures.

What is needed there is not the age but its log. On the right scale the
probability of failure of a law is a straight line in the log of the age: the
log of the cumulative hazard of a Weibull, the log odds of a LogLogistic, the
normal score of a LogNormal; and next to 0 the log of the probability of any
law that starts as a power of the age (a Gamma). An accelerated life moves the
line, a hazard ratio multiplies the hazard, and a cure share and a mass at 0
scale the probability and move it. So each cause's line is read off at three
small ages, and is used below the first of them. The scale is the one on which
the three are in a line, to rounding; a cause that is on none (a mixture) is
left as it was.

The other end is the same: a tenth of that Weibull's units outlive
:math:`10^{308}`, the largest number, so that the chances of the causes by an
infinite time added up to too little. The line is used there too, where it also
goes through the probabilities at the largest ages.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr, ndtri_exp

from surpyval.univariate.parametric.parametric_fitter import log1mexp

Array = npt.NDArray

#: The ages, from the start of a cause's life, its line is read off at, the
#: same number of decades apart. Below the first the line is used.
AGES = 10.0 ** np.array([-270.0, -240.0, -210.0])
_LOG_AGES = np.log(AGES)
#: Those that the line has to pass through too, to be used past the last of
#: them, for the ages too large for a number
_FAR_AGES = 10.0 ** np.array([240.0, 290.0])
_LAST = np.log(_FAR_AGES[-1:])
#: How far the middle one may be from the line of the other two: rounding.
_OFF = 1e-12
#: The line is used for a time where what it can change is more than this
#: share of the cause's probability by then. Less is well within the
#: integral's own accuracy, and the value stays as it was to the last digit.
_COUNTS_FROM = 1e-13


class Early(NamedTuple):
    """A cause as this module needs it. Ages are from ``start``."""

    start: float
    #: The probability of failure and of survival by an age
    failure: Callable[[Array], Any]
    survival: Callable[[Array], Any]
    #: The age by which a probability of failure is reached
    quantile: Callable[[Array], Any]
    #: The probability of ever failing
    limit: float = 1.0
    #: What the hazard is multiplied by (a hazard ratio)
    ratio: float = 1.0
    #: The power a Weibull's probability is raised to (an ExpoWeibull's mu)
    power: float = 1.0
    #: The cumulative hazard by an age, for a unit with a frailty: it counts
    #: also where the probability of failure is 1 to rounding
    hazard: Callable[[Array], Any] | None = None


class _Line(NamedTuple):
    """A cause's line. Its scales are of the cumulative hazard of its law,
    which has digits left where the probability of failure is 1 to rounding
    (a unit with little frailty outlives such an age)."""

    to_scale: Callable[[Array], Array]
    from_scale: Callable[[Array], Array]
    at: float
    slope: float
    mass: float
    share: float
    ratio: float

    def hazard(self, log_age: Array) -> Array:
        """The cumulative hazard by the age with this log."""
        H = self.from_scale(self.at + self.slope * (log_age - _LOG_AGES[0]))
        if self.mass != 0 or self.share != 1:
            H = -np.log1p(self.share * np.expm1(-H) - self.mass)
        return self.ratio * H

    def survival(self, log_age: Array) -> Array:
        return np.exp(-self.hazard(log_age))

    def log_age(self, H: Array) -> Array:
        """The log of the age by which the cumulative hazard is ``H``: minus
        infinity where it is so at once."""
        H = H / self.ratio
        if self.mass != 0 or self.share != 1:
            F = (-np.expm1(-H) - self.mass) / self.share
            H = -np.log1p(-np.clip(F, 0.0, 1.0))
        return _LOG_AGES[0] + (self.to_scale(H) - self.at) / self.slope


class _Steady(NamedTuple):
    """A cause whose survival does not move where the lines are used."""

    level: float

    def survival(self, log_age: Array) -> Array:
        return np.full(log_age.shape, self.level)

    def hazard(self, log_age: Array) -> Array:
        return -np.log(self.survival(log_age))


def _scales(power: float) -> list[tuple[Callable, Callable]]:
    """Each scale of a cumulative hazard, and the way back."""
    out: list[tuple[Callable, Callable]] = [
        (np.log, np.exp),
        # the log odds of failure
        (
            lambda H: H + np.log(-np.expm1(-H)),
            lambda y: np.logaddexp(0.0, y),
        ),
        # the normal score of the probability of failure
        (lambda H: -ndtri_exp(-H), lambda y: -log_ndtr(-y)),
        # its log
        (
            lambda H: np.log(-np.expm1(-H)),
            lambda y: -np.log1p(-np.exp(np.minimum(y, 0.0))),
        ),
    ]
    if power != 1:
        out.insert(
            0,
            (
                # (``log1mexp``: the difference from 1 keeps its digits
                # where the probability is small and where it is near 1)
                lambda H: np.log(-log1mexp(-log1mexp(H) / power)),
                lambda y: -log1mexp(-power * log1mexp(np.exp(y))),
            ),
        )
    return out


@np.errstate(all="ignore")
def _line(cause: Early) -> _Line | None:
    """The cause's line; ``None`` where it is on none."""
    F = np.asarray(cause.failure(np.r_[0.0, AGES]), dtype=float).ravel()
    H = -np.log1p(-np.r_[F, cause.limit]) / cause.ratio
    F = -np.expm1(-H)
    mass = float(F[0]) if np.isfinite(F[0]) else 0.0
    share = float(F[-1]) - mass
    if not share > 0:
        return None
    H = H[1:-1]
    if mass != 0 or share != 1:
        H = -np.log1p(-(F[1:-1] - mass) / share)
    if not (np.all(np.isfinite(H)) and 0 < H[0] < H[1] < H[2]):
        return None
    best: _Line | None = None
    least = np.inf
    for there, back in _scales(cause.power):
        y = there(H)
        if not np.all(np.isfinite(y)):
            continue
        off = abs(y[0] - 2.0 * y[1] + y[2])
        if off <= _OFF * (1.0 + float(np.max(np.abs(y)))) and off < least:
            slope = (y[2] - y[0]) / (_LOG_AGES[2] - _LOG_AGES[0])
            least = off
            best = _Line(
                there, back, float(y[0]), slope, mass, share, cause.ratio
            )
    return best


def _reaches(line: _Line, cause: Early) -> bool:
    """Whether the cause is on its line at the largest ages too: a law that
    is a power of the age next to 0 alone is not."""
    if cause.hazard is not None:
        H = np.asarray(cause.hazard(_FAR_AGES), dtype=float).ravel()
        off = np.abs(line.hazard(np.log(_FAR_AGES)) / H - 1.0)
    else:
        S = 1.0 - np.asarray(cause.failure(_FAR_AGES), dtype=float).ravel()
        off = np.abs(line.survival(np.log(_FAR_AGES)) - S)
    return bool(np.all(off <= 1e-11))


class EarlyAges:
    """The integrand of one cause's incidence where some of its failures are
    at ages that are no number, and which times need it. ``None`` from
    :meth:`of` where none can."""

    def __init__(
        self,
        ends: tuple[float, float],
        weights: tuple[float, float],
        log_age: Callable[[Array], Array],
        by_log: Callable[[Array], Array],
        plain: Callable[[Array], Array],
    ) -> None:
        #: The cause's probabilities below and above which the lines are used
        self.ends = ends
        #: The most that either end can change of an incidence
        self.weights = weights
        self._log_age, self._by_log, self._plain = log_age, by_log, plain

    def matters(self, upper: Array) -> Array:
        """For which of the integrals up to the probabilities ``upper`` it
        can matter."""
        least = _COUNTS_FROM * upper
        late = (upper > self.ends[1]) & (self.weights[1] > least)
        return (self.weights[0] > least) | late

    def __call__(self, p: Array) -> Array:
        """The chance that no other cause has failed by the time that ``p``
        of this one have."""
        p = np.asarray(p, dtype=float).ravel()
        lined = (p < self.ends[0]) | (p > self.ends[1])
        out = np.empty(p.shape)
        if lined.any():
            out[lined] = self._by_log(self._log_age(p[lined]))
        if not lined.all():
            out[~lined] = self._plain(p[~lined])
        return np.where(np.isfinite(out), out, 1.0)

    @classmethod
    def of(
        cls,
        own: Early,
        others: Callable[[], Sequence[Early]],
        upper: Array,
        frailty: Any = None,
        plain: Callable[[Array], Array] | None = None,
    ) -> EarlyAges | None:
        """For the cause ``own`` beside those that ``others`` gives, and
        integrals up to the probabilities ``upper``; ``None`` where the plain
        integrand is right to the integral's accuracy for all of them, or a
        cause that matters is on no line.

        With a ``frailty`` shared by the causes (``_shared_frailty_engine``)
        their failures are those of a unit with a frailty of 1, the integral
        is over the probabilities of all units, and ``plain`` is its
        integrand at the ages that are numbers."""
        least = _COUNTS_FROM * float(np.min(upper))
        with np.errstate(all="ignore"):
            # Before the first of these ages the plain integrand can be off:
            # the least age for the numbers, or what rounding an age past the
            # start loses. After the second they can be infinite.
            lost = max(float(AGES[0]), abs(own.start) * 2.0**-50)
            seen = np.array([0.0, lost, _FAR_AGES[-1]])

            def at_ends(cause: Early) -> tuple[float, float]:
                """The failures by the first, and those past the last."""
                F = np.asarray(cause.failure(seen), dtype=float).ravel()
                F = np.where(np.isfinite(F), F, 0.0)
                if cause.hazard is not None:
                    # (of all units: those with little frailty are left)
                    H = np.asarray(cause.hazard(seen), dtype=float).ravel()
                    F[2] = float(-np.expm1(-frailty.cumulative(H[2:]))[0])
                return float(F[1] - F[0]), max(cause.limit - float(F[2]), 0.0)

            early, late = at_ends(own)
            if float(np.max(upper)) < own.limit:
                late = 0.0  # (every age is before a time that is a number)
            if not max(early, late) > least:
                return None
            rest = [(m, *at_ends(m)) for m in others()]
            early *= max([e for m, e, _ in rest if m.start == own.start] + [0])
            late *= min(1.0, sum(left for _, _, left in rest))
            if not max(early, late) > least:
                return None
            mine = _line(own)
            if mine is None:
                return None
            before: list[_Line | _Steady] = []
            after: list[_Line | _Steady] = []
            far = late > 0 and _reaches(mine, own)
            for m, some, left in rest:
                line = _line(m)
                if m.start == own.start and line is not None:
                    before.append(line)
                elif m.start == own.start and some > _COUNTS_FROM:
                    return None
                else:
                    # (one that started before moves too little to see so
                    # early, and one that starts later has not)
                    t = np.array([max(own.start - m.start, 0.0)])
                    not_yet = m.start > own.start
                    S = 1.0 if not_yet else float(np.ravel(m.survival(t))[0])
                    before.append(_Steady(S))
                if left <= _COUNTS_FROM:
                    # (all that will ever fail of it have by then)
                    after.append(_Steady(1.0 - m.limit))
                elif line is not None and _reaches(line, m):
                    after.append(line)
                else:
                    far = False
            ends = [
                float(np.ravel(own.failure(AGES[:1]))[0]),
                float(np.ravel(own.failure(_FAR_AGES[-1:]))[0]),
            ]
            if frailty is not None:
                H = np.r_[-np.log1p(-ends[0]), mine.hazard(_LAST)]
                ends = (-np.expm1(-frailty.cumulative(H))).tolist()
            if not far:
                ends[1], late, after = np.inf, 0.0, before

        def log_age(p: Array) -> Array:
            H = -np.log1p(-p)
            if frailty is not None:
                H = np.exp(frailty.log_target(H))
            return mine.log_age(H)

        def by_log(at: Array) -> Array:
            if frailty is None:
                S = [
                    np.where(at > 0, b.survival(at), a.survival(at))
                    for a, b in zip(before, after)
                ]
                return np.asarray(np.prod(S, axis=0))
            H = [
                np.where(at > 0, b.hazard(at), a.hazard(at))
                for a, b in zip(before, after)
            ]
            return np.asarray(frailty.others_held(mine.hazard(at), sum(H)))

        def by_age(p: Array) -> Array:
            age = np.asarray(own.quantile(p), dtype=float).ravel()
            out = np.ones(age.shape)
            far = np.isposinf(age)
            for m, _, _ in rest:
                t = np.where(far, 1.0, age + (own.start - m.start))
                S = np.asarray(m.survival(t), dtype=float).ravel()
                S = np.where((t >= 0) & np.isfinite(S), S, 1.0)
                out = out * np.where(far, 1.0 - m.limit, S)
            return out

        return cls(
            (ends[0], ends[1]),
            (early, late),
            log_age,
            by_log,
            by_age if plain is None else plain,
        )
