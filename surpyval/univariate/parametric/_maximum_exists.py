r"""Whether a one-sample likelihood has a maximum, read from the data.

Each row is read as the range of failure times it allows: a failure is
its own time, a unit still running at ``x`` is everything after it, a
unit found failed at ``x`` everything up to it, and an interval is
itself. A discrete family's ``k`` is the interval ``(k - 1, k]`` of the
continuous law behind it. Two tests on those ranges then decide, before
any search, whether the likelihood has a maximum.

**Test 1, one failure time** (:func:`meeting_time`). If one time lies in
every row's range (the latest start is not after the earliest end), the
law can gather ever more tightly around it, and there is no maximum: with
an exact failure there the density has no upper limit; without one the
likelihood is at most :math:`F(c)^{N_1} (1 - F(c))^{N_2}`, with
:math:`N_1` units whose range ends at the time ``c`` and :math:`N_2`
whose range starts there, which laws gathered at ``c`` approach and none
reaches (unless every row is censored at ``c`` itself, when a whole curve
of laws shares the best value).

**Test 2, left and right censored rows only** (:func:`chance_rises`). The
likelihood stays finite as the law flattens towards the same chance of
failure at every age, :math:`N_1 / N` units found failed. It rises from
that flat law exactly when the units found failed have a higher mean
``y`` than those found working, ``y`` the log age (the age itself for the
families on the whole real line, ``log(x / (1 - x))`` for the Beta).

For the families whose log-likelihood is concave in ``a`` and ``b`` of
``z = a + b y`` (Weibull, LogNormal, LogLogistic, Normal, Logistic,
Gumbel, GumbelLEV, and the DiscreteWeibull), it has a highest point,
with ``b > 0``, exactly when both tests pass, and no other peak: the only
directions along which such a likelihood never falls are those test 1
finds, and the only finite edge, ``b = 0``, is the flat law of test 2.

The Gamma, the Beta and the Gompertz have the same two ways out (gather
at one time, or flatten), and their likelihood falls to minus infinity
along the second where a row is an exact failure or an interval, so there
test 1 alone decides.

On left and right censored rows only, test 2 is exact for the Gamma and
the Beta too. The density of ``y`` is log-concave, so ``log F`` and
``log(1 - F)`` are concave in ``y`` and lie below their tangents where
``F = N_1 / N``. Those add up to at most ``g N`` times the difference of
the two mean ``y`` (``g`` the density there) above the flat law's
log-likelihood: with no rise, no member is above it. (A known hazard
ratio changes the law. For the first families its density stays
log-concave, or in the family, and the tests stand. For the Gamma and the
Beta it need not, and without a rise a member can be above the flat law:
there only flat data prove that there is no maximum, as below.)

The Gompertz has a maximum there where the share found failed at the
youngest age is below the share over all ages (:func:`fewest_first`): on
its way to the flat law only the chance at the youngest age is left to
move, and lowering it is then a gain. *Flat data* prove that there is
none (:func:`is_flat`): where the share found failed among the units
inspected up to an age is never below the share over all ages, no law of
any kind has a higher likelihood than the flat one, by the concavity of
the logarithm and a summation by parts. What neither settles is left to
the fit, which must then beat the flat law (:func:`limit_to_beat`). No
rise is not a refusal: there can be a maximum all the same.

**Other families** turn into a simpler law at an edge, and have a maximum
where the likelihood rises from each such law and every other way out
loses it all. ``_edge_laws`` fits those laws and has the slopes.

- BirnbaumSaunders: test 1, and a rise from both edges. Exact: the
  log-likelihood is concave in ``1 / (alpha sqrt(beta))`` and
  ``sqrt(beta) / alpha``.
- InverseGaussian: test 1, and a rise from an infinite mean. Exact for
  exact failures and running units, where the log-likelihood is concave
  in ``sqrt(lam) / mu`` and ``sqrt(lam)``. With other rows a rise proves
  a maximum, and no rise proves nothing.
  Its lam fixed: exact for all rows. The log-likelihood is concave in ``v =
  sqrt(lam) / mu`` (``fitters.inverse_gaussian_proof``, 1). As ``v`` grows all
  of the mass moves to 0, so some unit has to have lasted past an age. At ``v
  = 0``, the infinite mean, its slope is ``sqrt(lam)`` times the units that
  failed less the sum of ``F / (1 - F)`` over those running, ``F`` that law's
  chance of a failure by their ages: it has to be above 0.
  Its mu fixed: exact, but for ranges that end at ``mu``. As lam falls to 0
  the mass goes to 0, and as it grows to ``mu``. So some unit has to have
  lasted past an age, and some row's range must not have ``mu`` in it. Where
  each has it, no member is as likely as the limit (each row's chance is below
  its own there: 1, or 1/2 for a unit running at ``mu`` itself), but for a
  unit found failed by just ``mu``, whose chance falls to 1/2: with one the
  fit has to beat the limit.
- Exponential, Rayleigh, Poisson and Geometric: exact, with a maximum
  where some row's range ends and some row's starts after the first
  possible value: their one parameter only moves the mass later. A
  Poisson of counts that are all 0, and a Geometric of values that are
  all 1, have theirs at the end of the range, a law of the family under
  which the data are certain (``_mle_at_an_end``). With zeros or a limited
  share, or held at another law, they are held to that limit.
- NegativeBinomial and BetaGeometric: as the Geometric, and a rise from
  the simpler law (the Poisson, the Geometric), and from a law whose
  units fail at 1 or never, where none is known to have failed after 1.
  Rises prove a maximum. Flat data prove none, as above, and so does no
  rise from the Poisson on complete data (Aragon, Eberly and Eberly
  1992). Otherwise the fit runs, and has to beat both laws: there can be
  a maximum without a rise.
- NegativeBinomial with windows (``tl``, ``tr``): none where every row
  allows the first value of its window, or every row the last. Otherwise the
  fit has to beat the best law at each edge of the family
  (``_negative_binomial_windows``, with the proof).
- BetaGeometric with windows: none where every row allows the first trial of
  its window, or where units that fail on their first trial or never would
  make every row certain. Otherwise as the NegativeBinomial
  (``_beta_geometric_windows``, with the proof).
- GeneralizedGamma (``_generalized_gamma_maximum`` for failures at known
  ages, ``_generalized_gamma_censored`` for other rows, with the proofs): it
  tends to a power law
  cut off at the last failure, or a Pareto law from the first, and to
  nothing else that isn't a member. There
  is a maximum exactly when a member is above the better of the two, which a
  ceiling over every parameter value settles, but near a tie. Failures alone
  on which it proves that there is none are refused, and the refusal names
  the best of the Weibull, LogNormal and Gamma to fit in its place. With other
  rows they are refused after the search, and only where it did not end at an
  ordinary peak: a peak is kept, as a local maximum (``Answer.peak_stays``).
  Where it can't tell, the fit is made as before.
- ExpoWeibull (``_expo_weibull_maximum``, with the proof): it tends to a
  power law cut off above and to a Frechet law. Data on which every member is
  proven to be below the power law, and that above the Frechet law, are
  refused in the same way: only where the search ended at no ordinary peak.
- GeneralizedGamma, GeneralizedF and ExpoWeibull on left and right censored
  rows only: test 2, where there is no rise. Their densities are log-concave
  on the log age (for the ExpoWeibull with ``v = (x / alpha)^beta`` the
  second derivative of the log is at most ``-(1 + min(mu, 1)) v / 2``, by
  ``v <= sinh v``), so there is none, by the argument for the Gamma.
- Hypoexponential with two stages: with exact failures and running units
  one failure is enough. The density is at most the smaller rate, so that
  rate cannot run off, and every unit gains as the larger one comes back
  from infinity. With other rows there is a maximum where two rates are
  above the best Exponential, the one law it runs to
  (``_hypoexponential_maximum``), and else the fit has to beat that. With
  more stages, the best law with one fewer (:func:`_more_stages`): a peak of
  three can be below it.

A ``Discretize`` of a family is that family on interval data
(``fitters.count_rows``), and is read as it: each count is a range.

- PromotionTime of a Rayleigh, Gamma, LogNormal or InverseGaussian, on
  failures and running units: exact, by the slope at the law whose hazard
  never levels off (``fitters.promotion_time_proof``). Of a Weibull a rise
  from it proves a maximum, and no rise with a search over the shapes that
  there is none.

**One option at a time** (or a limited share with zeros) changes what the
rows ask of the law, with the rest of the argument as above:

- A limited failure population (``lfp``), with an exact failure: test 1 on
  the units that failed. Those still running may never fail, and keep a
  probability of at least ``1 - p`` whatever the law does. Where the test
  passes there is a maximum: the likelihood is at most that of the units
  that failed, which falls to 0 on every other way out. So for the first
  seven families, the Gamma, the Beta and the Gompertz.
- An Exponential or a Rayleigh with a limited share: some unit must have
  failed, and not every row allow a failure at 0. An exact failure or an
  interval then settles it. On left and right censored rows the one way out
  is the same chance at every age, as for the Gompertz without a share.
- A limited failure population with none: every law that the family runs to
  has its failures at one age (``_edge_laws.one_step``, with the proof). A
  member above the best of them proves a maximum, and there surely is one
  where each gives some row no chance. That no law of any kind is above it
  proves that there is none. On one or two ages a whole curve of shapes and
  shares fits equally well.
- Zero inflation (``zi``), with an exact failure above 0: test 1 without
  the rows whose range reaches down to 0 (the zeros, left censored rows
  and intervals from 0), which keep a probability of at least ``f0``.
  Where no row but the zeros can be one, they split off the likelihood
  (``fitters.share_proof.split_zeros``), and the others are read as without
  them, for every family above that is not discrete, and with a limited
  share too.
- An offset, on exact failures and running units. For the Exponential and
  the Rayleigh, test 1: some unit must have lasted beyond the first
  failure. For the Gompertz, two distinct failure times: with its hazard
  held, a later offset only shortens the time watched, so the best offset
  is the first failure.
- An offset on an InverseGaussian, complete data, with ``m`` of the ``N``
  failures at the first time. As the offset rises to within ``d`` of it
  the log-likelihood changes by ``(N - 3 m) / 2 * log(d)``, so it has no
  upper limit where ``N < 3 m``. Far below the data the law is a Normal,
  from which the likelihood rises where the skewness is above 0. With
  ``N > 3 m`` too there is a maximum. With ``N = 3 m`` the likelihood is
  finite at the first failure, and rises from there where ``sum(u) *
  sum(1 / u) < N^2 / 2``, ``u`` the other times less the first: a rise
  from both proves a maximum. Else, with ``N > 3 m``, bounds on the slope of
  the likelihood over every offset find its highest peak, which is the maximum
  where it is above the Normal, and there is none where it is not
  (``fitters.offset_formula``). What they leave open the fit has to settle: it
  has to beat the limits.
- A NegativeBinomial or a BetaGeometric with either parameter fixed: the
  other moves all of the mass to 1 at one end of its range and past every
  count at the other, so some row's range must end and some must start.
- The spread fixed (Weibull's beta, a sigma): some row's range must end
  and some must start, as only the position is left to move.
- The shape or the rate of a Gamma or a Gompertz fixed, or either shape of a
  Beta: the
  same, as the other alone only moves the mass, all of it to one end of the
  support or the other, and a row that such a law does not allow loses all of
  its likelihood on the way.
- The position fixed (Weibull's alpha, a mu): the log-likelihood is
  concave in ``b`` of ``z = b (y - m)``. There is a maximum unless the
  fixed value lies in every row's range, or, on left and right censored
  rows, the slope at ``b = 0`` is not above 0: the sum of ``(y - m) / F``
  over the units found failed less that of ``(y - m) / (1 - F)`` over
  those found working, with ``F`` the family's chance of failure by its
  position.

Ages that differ only by rounding count as the same (:data:`ROUNDING`,
:data:`LAST_DIGITS`): bin edges worked out as a width times a count differ
in the last digit.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import MAX_EMAX, MIN_EMIN, Context
from fractions import Fraction
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.aliases import is_own
from surpyval.utils.no_maximum import (
    edge_law_refusal,
    estimates_only_active,
    few_ages_refusal,
    fitted_anyway,
    flat_law_refusal,
    maximum_warnings_quiet,
    no_maximum_refusal,
    one_age_refusal,
    one_time_refusal,
    touching_refusal,
)
from surpyval.utils.own_law import known_class

from . import _edge_laws
from .fitters.count_rows import continuous_law
from .fitters.offset_formula import formula_peak
from .fitters.share_proof import Split, split_zeros, zero_share

if TYPE_CHECKING:
    from surpyval.utils.surpyval_data import SurpyvalData

#: Two ages closer than this share of their size are the same age. (An edge
#: at 0 has no size of its own: :func:`same_age`.)
ROUNDING = 1e-12

#: The same for a law placed freely along the ages (a Normal, or one with
#: an offset), for which their distance from 0 says nothing: nanoseconds
#: since 1970 an hour apart differ by 2e-6 of their size, and a
#: millisecond apart by 6e-13. There only the last digits held are
#: rounding.
LAST_DIGITS = 4.0 * float(np.finfo(float).eps)


class _Family(NamedTuple):
    """How tests 1 and 2 read a family."""

    #: The scale on which test 2 averages the ages, where it is exact
    scale: str | None
    #: The parameter that sets the spread, which a refusal says to fix
    spread: str
    #: For the families of a position and a spread, the position's
    #: parameter and the chance of failure by it
    position: str = ""
    chance: float = 0.5
    #: Whether no rise proves that there is no maximum (test 2)
    settles: bool = True


class LimitLaw(NamedTuple):
    """A simpler law that a fit can run to and that none of the family's
    members reaches."""

    log_likelihood: float
    #: What it is, to follow "towards"
    what: str
    #: What to do where the fit does not beat it
    advice: str = ""
    #: What the reported parameters are then; by default, only where the
    #: search stopped
    reported: str = (
        ", the standard errors and the bounds are where the search stopped "
        "and are meaningless"
    )
    #: Whether no law of its kind is more likely. Where that is not proven a
    #: fit above it proves nothing.
    proven: bool = True

    def beaten_by(self, log_likelihood: float) -> bool:
        """Whether a fit's log-likelihood is above the law's by more than
        rounding. Such a fit proves that there is a maximum; one that is
        not above it is not the maximum."""
        slack = 1e-9 * max(1.0, abs(self.log_likelihood))
        return bool(log_likelihood > self.log_likelihood + slack)


class Answer(NamedTuple):
    """What the data say about the maximum: that there is none
    (``refusal``, the reason), that they do not settle it (``limit``, the
    law that the fit has to beat), or, with neither, that there is one.

    With both there is none, and ``limit`` is the law that the fit would
    run to. The user's own fit is refused. One made on their behalf by a
    caller that reads its ``maximum`` (a bootstrap's refit, ``fit_best``;
    ``quiet_maximum_warnings``) is made, and ends as "no finite maximum"
    next to that law: a bootstrap that left such resamples out would lose
    the end of its bounds that they reach."""

    refusal: str | None = None
    limit: LimitLaw | None = None
    #: Whether the data are refused though there is a best value, as a whole
    #: curve of parameters has it and the data cannot choose among them
    level: bool = False
    #: Whether a fit that ends at an ordinary peak is kept where ``limit`` is
    #: above it, as a local maximum. With a ``refusal`` (the data are proven to
    #: have no maximum) only another is refused, after the search
    peak_stays: bool = False
    #: Whether nothing is proven, of data that a count of the distinct failures
    #: refuses: a fit that ends at an ordinary peak is given, and compared with
    #: ``limit``; another is refused by that count, after the search
    few: bool = False


class Ranges(NamedTuple):
    """Each informative row's range of failure times and its weight."""

    start: npt.NDArray
    end: npt.NDArray
    weight: npt.NDArray
    #: Whether its unit is known to have failed. A range can have no end for
    #: one that did, up to the end of the support, which with a limited share
    #: is not a unit that is still running
    failed: npt.NDArray

    @property
    def one_sided(self) -> bool:
        """Every row is left or right censored."""
        return bool(np.all(np.isneginf(self.start) | np.isposinf(self.end)))


def failure_ranges(
    dist: Any, surv_data: SurpyvalData, zi: bool = False, every: bool = False
) -> Ranges:
    """The rows of ``surv_data`` as ranges of failure times of ``dist``.

    A range that reaches an end of the support is open on that side, and
    a row whose range is the whole support (a unit running at age 0, one
    found failed by the age at which a Beta ends) says nothing: its
    probability is 1 under every law, and it is left out. So are, with
    ``zi``, the rows that may be zeros, whose range reaches down to 0: an
    exact zero, a left censored row and an interval from 0 (the likelihood
    counts the zeros in it). ``every`` keeps them all."""
    from ._fit_inputs import _row_sets

    start, end, c = _row_sets(surv_data)
    if dist.discrete:
        start = np.where(c == 0, start - 1.0, start)
    low, high = getattr(dist, "dist", dist).support
    start = np.where(start <= low, -np.inf, start)
    end = np.where(end >= high, np.inf, end)
    says = every | ~(np.isneginf(start) & np.isposinf(end))
    if zi:
        says &= np.isfinite(start)
    weight = np.asarray(surv_data.n, dtype=float)
    # A weighted likelihood's rows count by their weights
    if surv_data.likelihood_weights is not None:
        weight = weight * surv_data.likelihood_weights
    return Ranges(start[says], end[says], weight[says], c[says] != 1)


def _exact_and_running(surv_data: SurpyvalData) -> Ranges:
    """Exact and right censored rows as ranges, wherever they lie."""
    x = np.asarray(surv_data.x, dtype=float)
    weight = np.asarray(surv_data.n, dtype=float)
    if surv_data.likelihood_weights is not None:
        weight = weight * surv_data.likelihood_weights
    running = np.asarray(surv_data.c) == 1
    return Ranges(x, np.where(running, np.inf, x), weight, ~running)


def rounding_share(scale: str | None) -> float:
    """The share of the ages' size that is rounding, by the scale on
    which a family places its law."""
    return LAST_DIGITS if scale == "age" else ROUNDING


def same_age(
    one: float, other: float, ages: npt.NDArray, rounding: float
) -> bool:
    """Whether two finite ages differ by rounding alone: by no more than a
    share ``rounding`` of their size.

    For a law placed freely along the ages (:data:`LAST_DIGITS`) an edge can
    be what is left of larger numbers, and says less than its own digits:
    ``0.1 * 3 - 0.3`` is 5.6e-17 for 0, and ``1000.1 - 1000`` is 2.3e-14
    above 0.1. Then it is a share of the way to the nearest other of the
    ``ages``, the numbers that it was worked out with, for two that are next
    to each other or at 0. Whole numbers are held as they are. (Not a share
    of the width of a range: one up to 1e15, for no limit, made 2 and 5 the
    same age.)

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric._maximum_exists import (
    ...     LAST_DIGITS,
    ...     ROUNDING,
    ...     same_age,
    ... )
    >>> same_age(0.1 * 3, 0.3, np.array([0.1, 0.5]), ROUNDING)
    True
    >>> same_age(0.1 * 3 - 0.3, 0.0, np.array([-0.1, 0.1]), LAST_DIGITS)
    True
    >>> same_age(1000.1 - 1000, 0.1, np.array([0.0, 0.2]), LAST_DIGITS)
    True
    >>> same_age(5.0, 2.0, np.array([1.0, 1e15]), ROUNDING)
    False
    """
    apart, size = abs(one - other), max(abs(one), abs(other))
    if apart <= rounding * size:
        return True
    at_0 = min(abs(one), abs(other)) <= 1e-3 * size or one * other < 0
    if rounding != LAST_DIGITS or not (at_0 or apart <= 1e-6 * size):
        return False
    if one == np.rint(one) and other == np.rint(other):
        return False
    rest = ages[np.isfinite(ages) & (ages != one) & (ages != other)]
    near = np.minimum(np.abs(rest - one), np.abs(rest - other))
    return len(near) > 0 and bool(apart <= ROUNDING * np.min(near))


def meeting_time(
    rows: Ranges, rounding: float = ROUNDING
) -> tuple[float, float] | None:
    """Test 1: ``(latest start, earliest end)`` where one failure time
    lies in every row's range, or where the ranges only touch at one;
    ``None`` where no time does. The latest start is above the earliest
    end only where the two differ by rounding (:func:`same_age`)."""
    if rows.start.size == 0:
        return -np.inf, np.inf
    last, first = float(np.max(rows.start)), float(np.min(rows.end))
    if last <= first:
        return last, first
    ages = np.concatenate([rows.start, rows.end])
    return (last, first) if same_age(last, first, ages, rounding) else None


#: What test 2 averages
_MEAN = {
    "age": "mean age",
    "log": "mean log age",
    "logit": "mean log(x / (1 - x))",
}


def _transformed(scale: str | None, x: npt.NDArray) -> npt.NDArray:
    if scale == "age":
        return x
    return np.log(x) if scale == "log" else np.log(x) - np.log1p(-x)


def mean_ages(scale: str, rows: Ranges) -> tuple[float, float, float]:
    """The mean ``y`` of the units found failed and of those found
    working, on left and right censored rows, and the difference between
    them that rounding can make."""
    failed = np.isneginf(rows.start)
    y_failed = _transformed(scale, rows.end[failed])
    y_working = _transformed(scale, rows.start[~failed])
    size = float(max(np.max(np.abs(y_failed)), np.max(np.abs(y_working))))
    near = 0.0
    if scale == "age":
        # Means are taken from the lowest age, and their rounding is by
        # the ages' distances from it
        near = float(min(np.min(y_failed), np.min(y_working)))
        spread = max(np.max(y_failed), np.max(y_working)) - near
        rounding = ROUNDING * float(spread) + LAST_DIGITS * size
    else:
        # An age's relative rounding is its log's absolute one
        rounding = ROUNDING * max(size, 1.0)
    return (
        near + float(np.average(y_failed - near, weights=rows.weight[failed])),
        near
        + float(np.average(y_working - near, weights=rows.weight[~failed])),
        rounding,
    )


def chance_rises(scale: str, rows: Ranges) -> bool | None:
    """Test 2, on rows that are all left or right censored: whether the
    likelihood rises from the flat law, which is whether the units found
    failed have a higher mean ``y`` than those found working. A difference
    within the rounding of the means is looked at in fractions
    (:func:`_exact_sign`); ``None`` where that does not settle it."""
    failed, working, rounding = mean_ages(scale, rows)
    if abs(failed - working) > rounding:
        return failed > working
    if not _whole(rows.weight):
        return None
    by = np.isneginf(rows.start)
    # Each unit as many times as there are of the other kind
    n, others = _whole_times(rows.weight), [0, 0]
    for k in (0, 1):
        others[k] = sum(m for m, kind in zip(n, by) if kind != k)
    times = [m * (others[1] if kind else -others[0]) for m, kind in zip(n, by)]
    return _exact_sign(scale, np.where(by, rows.end, rows.start), times) > 0


def _whole_times(weight: npt.NDArray) -> "list[int]":
    return [int(n) for n in weight]


#: How near 0 a sum can be, as a share of its terms, for rounding to have
#: decided its sign
_NEAR_0 = 1e-12


def _whole(weight: npt.NDArray) -> bool:
    """Whether the weights are whole numbers, whose sums a double holds."""
    return bool(
        np.all(weight == np.floor(weight)) and np.sum(weight) < 2.0**53
    )


def more_dispersed(rows: Ranges) -> bool | None:
    """Whether the counts, each known, have a variance (divided by their
    number) above the mean of ``k - 1``. Near a tie it is decided in whole
    numbers, and ``None`` where the weights are not whole.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric._maximum_exists import (
    ...     Ranges,
    ...     more_dispersed,
    ... )
    >>> k = np.array([1.0, 2.0, 3.0])
    >>> failed = np.ones(3, dtype=bool)
    >>> for first in (2002002.0, 2002001.0):
    ...     n = np.array([first, 2000.0, 2000001.0])
    ...     more_dispersed(Ranges(k - 1, k, n, failed))
    True
    False
    """
    y, n = rows.end - 1.0, rows.weight
    mean = float(np.average(y, weights=n))
    squares, means = float(n @ (y - mean) ** 2), float(n @ y)
    if abs(squares - means) > 1e-9 * (squares + means):
        return squares > means
    if not (_whole(n) and _whole(y)):
        return None
    pairs = [(int(a), int(b)) for a, b in zip(y.tolist(), n.tolist())]
    units = sum(b for _, b in pairs)
    first = sum(a * b for a, b in pairs)
    second = sum(a * a * b for a, b in pairs)
    return units * second - first * first > units * first


#: The logs of ages, to add them up
_DIGITS = Context(prec=60, Emax=MAX_EMAX, Emin=MIN_EMIN)

#: The last place of a number, as a share of it
_PLACE = Fraction(1, 2**52)


def _exact_sign(
    scale: str, ages: npt.NDArray, times: "list[int]", at: float | None = None
) -> int:
    """The sign of the sum of ``y``, or of ``y - y(at)``, over the ``ages``,
    each as many ``times`` as given: in fractions, and logs to 60 digits. An
    age is known to its last place, so a sum that one of those makes 0 is 0:
    the tie of 0.3 and 0.7 about 0.5, or of 10, 20 and 30 in another unit, is
    one."""
    count: dict[float, int] = {}
    for x, n in zip(ages.tolist(), times):
        count[x] = count.get(x, 0) + n
    if at is not None:
        count[at] = count.get(at, 0) - sum(times)
    total = known = Fraction(0)
    for x, n in ((Fraction(x), n) for x, n in count.items() if n):
        if scale == "age":
            total += n * x
            known += abs(n * x) * _PLACE
            continue
        odds = x / (1 - x) if scale == "logit" else x
        log = _DIGITS.ln(_DIGITS.divide(odds.numerator, odds.denominator))
        total += n * Fraction(log)
        known += abs(n) * _PLACE / (1 - x if scale == "logit" else 1)
    return 0 if abs(total) <= known else (1 if total > 0 else -1)


def _ages_of(rows: Ranges) -> int:
    """How many different ages left and right censored rows have."""
    failed = np.isneginf(rows.start)
    return np.unique(np.where(failed, rows.end, rows.start)).size


def fewest_first(rows: Ranges) -> bool:
    """Whether the share found failed at the youngest age is below the
    share over all ages, on left and right censored rows: by whole counts
    exactly, and else by more than rounding."""
    failed = np.isneginf(rows.start)
    age = np.where(failed, rows.end, rows.start)
    youngest = age - np.min(age) <= ROUNDING * abs(np.min(age))
    weight, rounding = rows.weight, 1e-14
    if _whole(weight):
        # (Python's whole numbers, whose products are exact)
        weight = np.array([int(n) for n in weight], dtype=object)
        rounding = 0.0
    units = np.sum(weight)
    below = np.sum(weight[youngest & failed]) * units - np.sum(
        weight[failed]
    ) * np.sum(weight[youngest])
    return bool(below < -rounding * units**2)


def is_flat(rows: Ranges) -> bool:
    """Whether left and right censored rows are flat: at no age is the
    share found failed, among the units inspected up to it, below the
    share over all ages. No law then does better than the same chance of
    failure at every age. (``False`` too where rounding could have decided
    it: weights that are not whole, and shares next to equal.)"""
    failed = np.isneginf(rows.start)
    age = np.where(failed, rows.end, rows.start)
    order = np.argsort(age, kind="stable")
    age, failed, weight = age[order], failed[order], rows.weight[order]
    # Each age once, at its last row
    last = np.append(np.diff(age) > ROUNDING * np.abs(age[1:]), True)
    failures = np.cumsum(weight * failed)
    units = np.cumsum(weight)
    below = failures[last] * units[-1] - failures[-1] * units[last]
    # (at the last age the two are the same product)
    below, up_to = below[:-1], np.flatnonzero(last)[:-1]
    near = np.abs(below) <= _NEAR_0 * units[-1] ** 2
    if np.any(below[~near] < 0):
        return False
    if np.any(near) and not _whole(rows.weight):
        return False
    whole = (int(failures[-1]), int(units[-1]))
    return all(
        int(failures[i]) * whole[1] >= whole[0] * int(units[i])
        for i in up_to[near].tolist()
    )


def flat_law(rows: Ranges) -> LimitLaw:
    """The best law with the same chance of failure at every age, on left
    and right censored rows."""
    failed = float(np.sum(rows.weight[np.isneginf(rows.start)]))
    total = float(np.sum(rows.weight))
    working = total - failed
    return LimitLaw(
        failed * float(np.log(failed / total))
        + working * float(np.log(working / total)),
        f"the same chance of failure, {failed / total:.3g}, at every age",
        "every observation is left or right censored and they show no "
        "clear rise in the chance of failure with age; a fit needs exact "
        "failure times or intervals, or units inspected at ages that tell "
        "early failures from late ones",
    )


def range_in_words(low: float, high: float, one: str) -> str:
    """The times in (``low``, ``high``], or the whole numbers from
    ``low`` to ``high`` (``one`` is "time" or "value"), in words."""
    if not np.isfinite(high):
        return f"any {one} after {low:g}"
    if not np.isfinite(low):
        return f"any {one} up to {high:g}"
    return f"any {one} in ({low:g}, {high:g}]"


def _one_time(
    dist: Any,
    rows: Ranges,
    family: _Family,
    of: str = "every observation",
) -> Answer | None:
    """Why there is no maximum where one time explains every row
    (:func:`meeting_time`), else ``None``; ``of`` says what the rows
    are."""
    spread = family.spread
    met = meeting_time(rows, rounding_share(family.scale))
    if met is None:
        return None
    last, first = met
    if last < first:
        span = range_in_words(
            last, first, "value" if dist.discrete else "time"
        )
        if dist.discrete and first == last + 1.0:
            span = f"{first:g}"
        why = one_time_refusal(dist.name, span, spread, of)
        return Answer(refusal=why)
    # The ranges meet at one time only: some end there and some start
    # there (an exact failure does both)
    ends, starts = rows.end <= last, rows.start >= first
    if np.any(ends & starts):
        why = one_time_refusal(dist.name, f"{first:g}", spread, of)
        return Answer(refusal=why)
    below = float(np.sum(rows.weight[ends]))
    above = float(np.sum(rows.weight[starts]))
    share = below / (below + above)
    if rows.one_sided and np.all(ends | starts):
        return Answer(
            refusal=one_age_refusal(dist.name, first, share, spread),
            level=True,
        )
    return Answer(
        refusal=touching_refusal(
            dist.name, first, share, spread, dist.discrete
        ),
        limit=LimitLaw(
            below * float(np.log(share)) + above * float(np.log1p(-share)),
            f"one gathered at {first:g}, with {share:.3g} of its mass just "
            "below it and the rest just above",
        ),
    )


def _two_ways_out(family: _Family, dist: Any, rows: Ranges) -> Answer:
    """The families that can gather at one time or flatten."""
    gathers = _one_time(dist, rows, family)
    if gathers is not None:
        return gathers
    if not rows.one_sided:
        return Answer()
    rises = (
        fewest_first(rows)
        if family.scale is None
        else chance_rises(family.scale, rows)
    )
    if rises:
        return Answer()
    if rises is None:
        # (within rounding of level)
        return Answer(limit=flat_law(rows))
    if family.scale is not None and family.settles:
        failed, working, _ = mean_ages(family.scale, rows)
        shown = (
            f"the units found failed have a {_MEAN[family.scale]} of "
            f"{failed:.4g}, not above the {working:.4g} of those found "
            "working"
        )
    elif is_flat(rows):
        shown = _FLAT
    else:
        return Answer(limit=flat_law(rows))
    return _flat(dist, rows, shown, family.spread)


_FLAT = (
    "the share found failed among the units inspected up to an age is never "
    "below the share over all ages"
)


def _flat(dist: Any, rows: Ranges, shown: str, spread: str) -> Answer:
    limit = flat_law(rows)
    if dist.discrete:
        shown += " (a failure at 1 is one found failed by 1)"
    why = flat_law_refusal(dist.name, shown, limit.what, spread)
    return Answer(refusal=why, limit=limit)


def _birnbaum_saunders(dist: Any, rows: Ranges) -> Answer:
    gathers = _one_time(dist, rows, _Family(None, "alpha"))
    if gathers is not None:
        return gathers
    advice = (
        "Fit another family (the LogNormal is close to it), or fix alpha "
        "with `fixed={'alpha': ...}`"
    )
    # Where the two edges meet every age has the chance 1/2. No law whose
    # chance rises is as likely where the rows are flat and just half of the
    # units had failed.
    failed = np.isneginf(rows.start)
    halves = (
        rows.one_sided
        and 2 * np.sum(rows.weight[failed]) == np.sum(rows.weight)
        and is_flat(rows)
    )
    edge = _edge_laws.half_never_fail(rows)
    refused = edge.rises is False or halves
    if not edge.rises:
        # Next to 0, beside the root of the ages, the best law of this
        # edge is where the two edges meet
        ages = np.concatenate([rows.start, rows.end])
        corner = 1e-6 * float(np.min(ages[np.isfinite(ages)])) ** 0.5
        law = (
            "a law under which half of the units fail at once and the rest "
            "never (alpha growing without bound)"
            if edge.value < corner
            else "a law under which half of the units never fail (alpha and "
            "beta growing without bound)"
        )
    else:
        edge = _edge_laws.half_fail_at_once(rows)
        refused = edge.rises is False or halves
        if edge.rises:
            return Answer()
        law = (
            "a law under which half of the units fail at once (alpha growing "
            "without bound and beta falling to 0)"
        )
    # (within rounding of level it has to beat that law)
    return Answer(
        refusal=(
            edge_law_refusal(dist.name, law, "", advice) if refused else None
        ),
        limit=LimitLaw(edge.log_likelihood, law),
    )


def _inverse_gaussian(dist: Any, rows: Ranges) -> Answer:
    gathers = _one_time(dist, rows, _Family(None, "lam"))
    if gathers is not None:
        return gathers
    edge = _edge_laws.infinite_mean(rows)
    if edge.rises:
        return Answer()
    law = (
        "an InverseGaussian with an infinite mean (mu growing without bound, "
        f"lam = {edge.value**2:.4g})"
    )
    why = (
        "too many units outlasted the failures for the data to bound the mean"
    )
    advice = (
        "watch more of the units until they fail, fit another family (the "
        "LogNormal is close to it), or fix mu with `fixed={'mu': ...}`"
    )
    refusal = None
    known = np.all((rows.start == rows.end) | np.isposinf(rows.end))
    if known and edge.rises is False:
        refusal = edge_law_refusal(
            dist.name, law, why, advice[0].upper() + advice[1:]
        )
    return Answer(refusal, LimitLaw(edge.log_likelihood, law, advice))


#: Where the one parameter runs as the mass moves before every observation
_RUNS_EARLY = {
    "Exponential_": "failure_rate growing without bound",
    "Rayleigh_": "sigma falling to 0",
    "Poisson_": "mu falling to 0",
    "Geometric_": "p rising to 1",
}


def _bounded_on_one_side(dist: Any, rows: Ranges) -> Answer | None:
    """Why there is no maximum where a law with all of its mass at the
    start of the support, or after every observation, explains every row,
    else ``None``."""
    base = getattr(dist, "dist", dist)
    first = float(base.support[0]) + float(dist.discrete)
    runs = _RUNS_EARLY.get(known_class(base), "")
    if np.all(np.isneginf(rows.start)):
        what = (
            f"every observation allows a failure at {first:g}, the first "
            "possible value"
            if dist.discrete
            else "no observation shows that a unit lasted past any age"
        )
        law = f"one with all of its mass at {first:g}"
        law += f" ({runs})" if runs else ""
        why = edge_law_refusal(
            dist.name,
            law,
            what,
            "Provide a failure later than that, or a unit still running "
            "(right censored, c = 1) at a later one",
        )
        return Answer(refusal=why, limit=LimitLaw(0.0, law))
    if np.all(np.isposinf(rows.end)):
        why = edge_law_refusal(
            dist.name,
            "one with all of its mass after every observation",
            "no unit is known to have failed",
            "Provide at least one failure, exact or in an interval",
        )
        return Answer(refusal=why)
    return None


def _moves_only(dist: Any, rows: Ranges) -> Answer:
    """The families whose one parameter moves the mass later or earlier,
    and the Hypoexponential with two stages, which cannot gather."""
    return _bounded_on_one_side(dist, rows) or Answer()


def _two_stages(dist: Any, rows: Ranges) -> Answer:
    """The Hypoexponential with two stages."""
    from ._hypoexponential_maximum import beats_an_exponential

    beyond = _bounded_on_one_side(dist, rows)
    if beyond is not None:
        return beyond
    if np.all((rows.start == rows.end) | np.isposinf(rows.end)):
        return Answer()
    found, best, rate = beats_an_exponential(*rows[:3])
    if found:
        return Answer()
    return Answer(
        limit=LimitLaw(
            best,
            f"an Exponential with failure_rate = {rate:.4g} (one rate "
            "growing without bound: a stage that takes no time)",
            "fit with fewer stages (stages=1) and compare the AIC",
        )
    )


def _more_stages(surv_data: SurpyvalData, dist: Any, rows: Ranges) -> Answer:
    """The Hypoexponential with three stages or more: as a rate grows without
    end its stage takes no time, and a rate can fall to 0 only where no unit
    is known to have failed. So the laws of fewer stages are all that the
    family runs to, and there is a maximum exactly where some member is above
    the best of them. Slower to fit than to read, so it is worked out once."""
    beyond = _bounded_on_one_side(dist, rows)
    if beyond is not None or estimates_only_active():
        return beyond or Answer()
    # (the data are asked before the fit and after it)
    kept = surv_data.__dict__.setdefault("_fewer_stages", {})
    if dist.k not in kept:
        kept[dist.k] = _fewer_stages(surv_data, dist)
    return Answer(limit=kept[dist.k])


def _fewer_stages(surv_data: SurpyvalData, dist: Any) -> LimitLaw | None:
    from surpyval.utils.no_maximum import quiet_maximum_warnings
    from surpyval.utils.warnings import ignoring_warnings

    fewer = dist._for_stages(dist.k - 1)
    with ignoring_warnings(), quiet_maximum_warnings():
        model = fewer._fit_from_surpyval_data(surv_data, how="MLE")
    best, gap = -float(model._neg_ll), model.maximum_gap
    rates = ", ".join(f"{rate:.4g}" for rate in model.params)
    return LimitLaw(
        # (as high as it can be)
        best + (0.0 if gap is None else float(gap)),
        f"a Hypoexponential with {dist.k - 1} stages (rates {rates}), as "
        "one more stage takes no time",
        f"fit with fewer stages (stages={dist.k - 1})",
        # (a better one can have been missed)
        proven=model.maximum == "verified",
    )


def _promotion_time(dist: Any, rows: Ranges) -> Answer:
    """A PromotionTime on failures and running units, by its slope at the law
    whose hazard has no ceiling (``fitters.promotion_time_proof``)."""
    from .fitters.promotion_time_proof import edge_of, weibull_has_none

    failed = np.isfinite(rows.end)
    ages = np.where(failed, rows.end, rows.start)
    edge = edge_of(dist, ages, failed, rows.weight)
    if edge is None or edge.slope > ROUNDING:
        # (none is known only where :func:`_promotion_reader` says that it
        # is not read)
        return Answer()
    advice = (
        "watch more of the units for longer, or fit the law it tends to "
        "(a Weibull, or a Rayleigh)"
        if "theta" in edge.what
        else "watch more of the units until they fail, or use another F0"
    )
    limit = LimitLaw(edge.log_likelihood, edge.what, advice)
    settled = edge.slope <= -ROUNDING
    if settled and known_class(dist.latency) == "Weibull_":
        # (another shape can have one all the same)
        settled = weibull_has_none(ages, failed, rows.weight)
    if not settled:
        return Answer(limit=limit)
    return Answer(
        edge_law_refusal(
            dist.name,
            edge.what,
            "the failures do not slow down enough before the units still "
            "running were last seen to show that some never fail",
            advice[0].upper() + advice[1:],
        ),
        limit,
    )


def _promotion_reader(dist: Any, surv_data: SurpyvalData) -> _Reader | None:
    """How a PromotionTime's data are read, or ``None``: another F0, rows
    other than failures and running units, or failures all at one age."""
    from .fitters.promotion_time_proof import has_an_edge

    rows = failure_ranges(dist, surv_data, False)
    exact = (rows.start == rows.end) & (rows.end > 0)
    failed = np.isfinite(rows.end) & (rows.end > 0)
    if not np.any(exact) or np.any(failed & ~exact):
        return None
    if has_an_edge(dist, rows.end[exact]):
        return _promotion_time
    # An F0 that gathers at the one time at which every failure can be (those
    # still running may never fail) raises an exact one's density without end
    if known_class(dist.latency) == "Rayleigh_":
        return None
    gathers = _one_time(
        dist,
        Ranges(*(v[failed] for v in rows)),
        _Family("log", dist.parameter_names[1]),
        "every unit that failed",
    )
    return None if gathers is None else lambda dist, rows: gathers


def _count(parameter: str, dist: Any, rows: Ranges) -> Answer:
    """The Poisson and the Geometric, fitted where every row allows the
    first possible value."""
    if not np.all(np.isneginf(rows.start)):
        return _moves_only(dist, rows)
    first = float(dist.support[0]) + 1.0
    end = _RUNS_EARLY[known_class(dist)]
    side = "an upper" if first == 0 else "a lower"
    method = "exact" if first == 0 and np.all(rows.end == first) else "lr"
    return Answer(
        limit=LimitLaw(
            0.0,
            f"one with all of its mass at {first:g} ({end})",
            f"every observation allows a {first:g}, so the data give "
            f"{parameter} {side} bound only: param_cb({parameter!r}, "
            f"method={method!r}) works it out",
            " and its standard error stand for that limit",
        )
    )


def _dispersed_counts(poisson: bool, dist: Any, rows: Ranges) -> Answer:
    """The NegativeBinomial (``poisson``) and the BetaGeometric."""
    beyond = _bounded_on_one_side(dist, rows)
    if beyond is not None:
        return beyond
    spread = "r" if poisson else "a"
    if rows.one_sided:
        ages = np.where(np.isneginf(rows.start), rows.end, rows.start)
        if np.all(ages == ages[0]):
            share = float(
                np.sum(rows.weight[np.isneginf(rows.start)])
                / np.sum(rows.weight)
            )
            return Answer(
                refusal=one_age_refusal(dist.name, ages[0], share, spread),
                level=True,
            )
        if is_flat(rows):
            return _flat(dist, rows, _FLAT, spread)
    if poisson:
        edge = _edge_laws.poisson_law(rows)
        law = (
            f"a Poisson of x - 1 with mean {edge.value:.4g} (r growing "
            "without bound)"
        )
        advice = "use Poisson on x - 1"
    else:
        edge = _edge_laws.geometric_law(rows)
        law = (
            f"a Geometric with p = {edge.value:.4g} (a and b growing "
            "without bound)"
        )
        advice = "use Geometric"
    counts = rows.end - np.where(np.isneginf(rows.start), 0.0, rows.start)
    more: bool | None = edge.rises
    if poisson and np.all(counts == 1.0):
        more = more_dispersed(rows)
    if more and (
        not rows.one_sided or _edge_laws.rises_from_one_or_never(rows)
    ):
        return Answer()
    limit = LimitLaw(edge.log_likelihood, law, advice)
    if poisson and np.all(counts == 1.0) and more is not None:
        return Answer(
            limit=limit,
            refusal=edge_law_refusal(
                dist.name,
                law,
                "the counts vary no more than a Poisson's (their variance, "
                "divided by n, is not above the mean of x - 1)",
                "Use Poisson on x - 1, or fix r with `fixed={'r': ...}`",
            ),
        )
    limits = [limit, *([flat_law(rows)] if rows.one_sided else [])]
    return Answer(limit=max(limits, key=lambda law: law.log_likelihood))


def _windowed_trials(surv_data: SurpyvalData, dist: Any, _: Ranges) -> Answer:
    """The BetaGeometric of counts seen through windows, by the laws at its
    edges (``_beta_geometric_windows``, with the proof)."""
    from . import _beta_geometric_windows as windows

    side = windows.gathers(surv_data)
    if side:
        law, why, advice = {
            "first": (
                "one under which every unit fails on the first trial that "
                "its window (`tl`, `tr`) lets it be seen at",
                "every observation allows that first trial",
                "Provide units that outlived the first trial after their "
                "entry",
            ),
            "never": (
                "one under which a unit fails on its first trial or never",
                "every unit is still running, or was seen only as it failed "
                "(`tr`) and may have failed on its first trial",
                "Provide units seen without an end to their window that "
                "failed, or some that failed after their first trial",
            ),
            "at once": (
                "one under which a unit fails on its first trial or never, "
                "and all of those seen from the start do on the first",
                "every unit seen from the start may have failed on its first "
                "trial, and every one that entered later (`tl`) is still "
                "running",
                "Provide units seen from the start that outlived their first "
                "trial, or some that entered later and failed",
            ),
        }[side]
        return Answer(refusal=edge_law_refusal(dist.name, law, why, advice))
    rows = windows.windowed(surv_data)
    assert rows is not None  # (:func:`covered`)
    best = max(windows.edges(rows), key=lambda edge: edge.log_likelihood)
    what, advice = {
        "geometric": (
            f"a Geometric with p = {best.value:.4g} (a and b growing without "
            "bound)",
            "use Geometric",
        ),
        "a = 0": (
            f"one with a = 0 (b = {best.value:.4g}), under which no unit "
            "fails but those seen only as they did (`tr`)",
            "watch some units until they fail, whenever that is, or fix a "
            "with `fixed={'a': ...}`",
        ),
        "b = 0": (
            f"one with b = 0 (a = {best.value:.4g}), under which every unit "
            "seen from the start fails on its first trial",
            "watch some units from their first trial, or fix b with "
            "`fixed={'b': ...}`",
        ),
        "first or never": (
            "one under which a unit fails on its first trial or never "
            f"({best.value:.4g} of them never; a and b falling to 0)",
            "watch some units for longer",
        ),
    }[best.kind]
    # (found by a search: only the fit's proof says that there is a maximum)
    return Answer(
        limit=LimitLaw(best.log_likelihood, what, advice, proven=False)
    )


def _windowed_counts(surv_data: SurpyvalData, dist: Any, _: Ranges) -> Answer:
    """The NegativeBinomial of counts seen through windows, by the laws at
    its edges (``_negative_binomial_windows``, with the proof)."""
    from . import _negative_binomial_windows as windows

    side = windows.gathers(surv_data)
    if side:
        value = "first" if side < 0 else "last"
        return Answer(
            refusal=edge_law_refusal(
                dist.name,
                f"one under which every unit fails at the {value} value that "
                "its window (`tl`, `tr`) lets it be seen at",
                f"every observation allows that {value} value",
                (
                    "Provide units that outlived the first trial after "
                    "their entry"
                    if side < 0
                    else "Provide units that failed before the last trial "
                    "of their window"
                ),
            )
        )
    rows = windows.windowed(surv_data)
    assert rows is not None  # (:func:`covered`)
    best = max(windows.edges(rows), key=lambda edge: edge.log_likelihood)
    what, advice = {
        "poisson": (
            f"a Poisson of x - 1 with mean {best.value:.4g} (r growing "
            "without bound)",
            "use Poisson on x - 1 (with 1 taken off `tl` and `tr` too)",
        ),
        "log-series": (
            "a log-series law of x - 1, with chances in proportion to "
            f"{best.value:.4g}**(x - 1) / (x - 1) (r falling to 0)",
            "fix r with `fixed={'r': ...}`, or watch some units from their "
            "first trial",
        ),
        "p = 0": (
            f"one with p = 0 (r = {best.value:.4g}), which only the ends of "
            "the windows (`tr`) hold together",
            "watch some units for longer, or fix p with `fixed={'p': ...}`",
        ),
        "first or never": (
            f"one under which a share {best.value:.4g} never fails and the "
            "others fail at 1 (r and p falling to 0)",
            "provide units that failed after the first trial",
        ),
    }[best.kind]
    # (found by a search: only the fit's proof says that there is a maximum)
    return Answer(
        limit=LimitLaw(best.log_likelihood, what, advice, proven=False)
    )


_Reader = Callable[[Any, Ranges], Answer]

# -- one option ---------------------------------------------------------------


_FAILED_OR_NEVER = (
    "every unit that failed (with lfp=True those still running may never fail)"
)


def _limited_share(family: _Family, dist: Any, rows: Ranges) -> Answer:
    gathers = _one_time(
        dist,
        Ranges(*(v[rows.failed] for v in rows)),
        family,
        _FAILED_OR_NEVER,
    )
    return gathers or Answer()


def _limited_share_inspected(
    family: _Family, dist: Any, rows: Ranges
) -> Answer:
    """A limited share with no exact failure, where every law that the
    family runs to has one step (``_edge_laws.one_step``)."""
    if not np.any(np.isfinite(rows.end)):
        return Answer(
            refusal=edge_law_refusal(
                dist.name,
                "one under which no unit ever fails",
                "no observation shows a failure",
                "Provide units that failed",
            )
        )
    step = _edge_laws.one_step(rows, rounding_share(family.scale))
    if step is None:
        return Answer()
    at, by, able = step.age, step.by, step.able
    # Where every failure comes by the one age, all of it can come at any
    # time after the last age below
    anywhere = by == able
    if not anywhere:
        what = (
            f"one whose failures all come at {at:g} ({by:.3g} of the units "
            f"just before it, and {able:.3g} in all)"
        )
    elif np.isneginf(step.after):
        what = f"the same chance of failure, {by:.3g}, at every age"
    else:
        some = "every unit" if able == 1.0 else f"a share {able:.3g}"
        what = (
            f"one under which {some} fails at one time in "
            f"({step.after:g}, {at:g}]"
        )
    limit = LimitLaw(
        step.log_likelihood,
        what,
        "provide exact failure times or narrower intervals, or fit without "
        "`lfp=True`",
    )
    peaks = known_class(dist) in _GATHER_OR_FLATTEN
    if not step.unbeaten:
        return Answer(limit=limit, peak_stays=peaks)
    if step.ages < 3 and by < 1.0 and (step.ages == 1 or by < able < 1.0):
        # The family reaches it, for as many shapes as there are
        return Answer(
            refusal=few_ages_refusal(dist.name, step.ages), level=True
        )
    if anywhere and np.isfinite(step.after):
        return Answer(
            refusal=one_time_refusal(
                dist.name,
                range_in_words(step.after, at, "time"),
                family.spread,
                _FAILED_OR_NEVER,
            ),
            limit=limit if peaks else None,
            peak_stays=peaks,
        )
    why = edge_law_refusal(
        dist.name,
        what,
        "no distribution of any kind is more likely",
        "Provide exact failure times or narrower intervals, or fit without "
        "`lfp=True`",
    )
    return Answer(refusal=why, limit=limit, peak_stays=peaks)


def _limited_share_to_the_end(
    surv_data: SurpyvalData, dist: Any, rows: Ranges
) -> Answer:
    """A limited share of a Beta with no exact failure, where some unit is
    only known to have failed by 1, or after an age. In the limit a law has
    one step, or the same share failed at every age inside and all of the
    units by 1. The rows alone refuse nothing here: the fit has to beat the
    best of both, and there is no best member known where it does not."""
    from ._fit_inputs import _row_sets

    start, end, c = _row_sets(surv_data)
    start = np.where(start <= 0, -np.inf, start)
    # (every range of a unit that failed has its end, 1 as well)
    end = np.where(c == 1, np.inf, np.minimum(end, 1.0))
    says = ~(np.isneginf(start) & np.isposinf(end))
    weight = np.asarray(surv_data._likelihood_counts(), dtype=float)
    own = Ranges(start[says], end[says], weight[says], (c != 1)[says])
    limits = []
    step = _edge_laws.one_step(own, ROUNDING)
    if step is not None:
        what = f"one whose failures all come at {step.age:g}"
        limits.append(LimitLaw(step.log_likelihood, what))
    if rows.one_sided:
        # (of ``rows`` those that failed by 1 are left out, and one that
        # failed after an age counts as running at it)
        flat = LimitLaw(0.0, "one with its mass at the ends of its range")
        if np.any(np.isneginf(rows.start)) and np.any(np.isposinf(rows.end)):
            flat = flat_law(rows)
        limits.append(flat)
    if not limits:
        return Answer()
    best = max(limits, key=lambda law: law.log_likelihood)
    return Answer(limit=best, peak_stays=True)


def _limited_share_of_one_parameter(dist: Any, rows: Ranges) -> Answer:
    """The Exponential and the Rayleigh with a limited share."""
    beyond = _bounded_on_one_side(dist, rows)
    if beyond is not None:
        return beyond
    if not rows.one_sided or fewest_first(rows):
        return Answer()
    if not is_flat(rows):
        return Answer(limit=flat_law(rows))
    ages = np.where(np.isneginf(rows.start), rows.end, rows.start)
    if np.ptp(ages) <= ROUNDING * np.max(np.abs(ages)):
        # Every rate that is high enough, with a share of its own
        return Answer(
            refusal=few_ages_refusal(dist.name, 1, "a second"), level=True
        )
    limit = flat_law(rows)
    why = edge_law_refusal(
        dist.name,
        limit.what,
        _FLAT,
        "Provide exact failure times or intervals, or fit without "
        "`lfp=True`",
    )
    return Answer(refusal=why, limit=limit)


def _with_zeros(
    split: Split, reader: _Reader, dist: Any, rows: Ranges
) -> Answer:
    """What ``reader`` says of the rows that are not zeros, where the zeros
    split off the likelihood (``fitters.share_proof.split_zeros``): their
    share is theirs of the units seen from the start."""
    answer = reader(dist, rows)
    if answer.limit is None:
        return answer
    share = zero_share(split, 0.0)[0]
    added = split.others * float(np.log1p(-share))
    if split.zeros:
        added += split.zeros * float(np.log(share))
    limit = answer.limit
    return answer._replace(
        limit=limit._replace(log_likelihood=limit.log_likelihood + added)
    )


def _zero_inflated(family: _Family, dist: Any, rows: Ranges) -> Answer:
    gathers = _one_time(
        dist,
        rows,
        family,
        "every observation that cannot be a zero (with zi=True a left "
        "censored one, or an interval from 0, can)",
    )
    return gathers or Answer()


def _inverse_gaussian_held(
    held: str, value: float, dist: Any, rows: Ranges
) -> Answer:
    """An InverseGaussian with ``mu`` or ``lam`` held at ``value``."""
    fixed = f"the fixed {held} = {value:g}"
    advice = f"Fix another value, or leave {held} free"
    other = "mu" if held == "lam" else "lam"
    if np.all(rows.start <= 0):
        return Answer(
            refusal=edge_law_refusal(
                dist.name,
                f"one with all of its mass at 0 ({other} falling to 0)",
                "no unit is known to have lasted past any age",
                "Provide a unit that was seen to last (an exact failure was)",
            )
        )
    if held == "lam":
        edge = _edge_laws.infinite_mean(rows, float(np.sqrt(value)))
        if edge.rises:
            return Answer()
        law = "one with an infinite mean (mu growing without bound)"
        why = (
            f"with {fixed}, too many units outlasted the failures for the "
            "data to bound the mean"
        )
        return Answer(
            edge_law_refusal(dist.name, law, why, advice),
            LimitLaw(edge.log_likelihood, law),
        )
    near = rounding_share("log") * value
    if not np.all((rows.start <= value + near) & (rows.end >= value - near)):
        return Answer()
    law = f"one with all of its mass at {fixed} (lam growing without bound)"
    ends, starts = rows.end <= value + near, rows.start >= value - near
    at_it = bool(np.any(ends & starts))
    ll = float(np.sum(rows.weight * (ends | starts)) * np.log(0.5))
    if np.any(ends) and not at_it:
        return Answer(limit=LimitLaw(ll, law, advice))
    why = f"a failure at {value:g} is consistent with every observation"
    return Answer(
        edge_law_refusal(dist.name, law, why, advice),
        None if at_it else LimitLaw(ll, law),
    )


def _spread_fixed(family: _Family, dist: Any, rows: Ranges) -> Answer:
    if np.all(np.isneginf(rows.start)):
        side, way = "lasted past any age", "before"
    elif np.all(np.isposinf(rows.end)):
        side, way = "failed", "after"
    else:
        return Answer()
    return Answer(
        refusal=edge_law_refusal(
            dist.name,
            f"one with all of its mass {way} every observation",
            f"{family.spread} is fixed, and no unit is known to have {side}",
            "Provide a unit that failed and one that lasted past some age "
            "(an exact failure does both)",
        )
    )


def _exact_about(family: _Family, age: float, rows: Ranges) -> int | None:
    """The sign of the slope in :func:`_position_fixed`, where the ages as
    they are given and whole counts settle it, else ``None``."""
    if not _whole(rows.weight) or family.scale is None:
        return None
    by = np.isneginf(rows.start)
    ages = np.where(by, rows.end, rows.start)
    n = _whole_times(rows.weight)
    if family.chance == 0.5:
        times = [m if kind else -m for m, kind in zip(n, by)]
        return _exact_sign(family.scale, ages, times, age)
    # The two kinds do not count the same: only where they pull one way, or
    # not at all
    found, working = (
        _exact_sign(
            family.scale,
            ages,
            [m if of == kind else 0 for m, of in zip(n, by)],
            age,
        )
        for kind in (True, False)
    )
    return found - working if found * working <= 0 else None


def _position_fixed(
    family: _Family, value: float, dist: Any, rows: Ranges
) -> Answer:
    # The position on the scale of y, and as an age
    at = np.log(value) if family.position == "alpha" else value
    age = value
    if family.position == "mu" and family.scale == "log":
        with np.errstate(over="ignore"):
            age = float(np.exp(value))
    rounding = rounding_share(family.scale)
    near = rounding * abs(age)
    fixed = f"the fixed {family.position} = {value:g}"
    advice = f"Fix another value, or leave {family.position} free"
    log_ff, log_sf = np.log(family.chance), np.log1p(-family.chance)
    if np.all((rows.start <= age + near) & (rows.end >= age - near)):
        ends, starts = rows.end <= age + near, rows.start >= age - near
        law = f"one with all of its mass at {fixed}"
        why = edge_law_refusal(
            dist.name,
            law,
            f"a failure at {age:g} is consistent with every observation",
            advice,
        )
        # A range that only reaches the age has the chance on that side
        # of it; an exact failure there has no upper limit
        if np.any(ends & starts):
            return Answer(refusal=why)
        level = False
        if np.all(ends | starts):
            # (each unit was only seen to fail by it or to outlast it, whose
            # chance is the same whatever the spread)
            why = no_maximum_refusal(
                dist.name,
                f"every unit was only seen to have failed by {age:g} or to "
                f"have lasted past it, whose chance is {family.chance:.3g} "
                f"with {fixed}, so every {family.spread} fits equally well",
                f"Provide observations at another age, or leave "
                f"{family.position} free",
                "has no single best answer",
            )
            level = True
        ll = np.sum(rows.weight * (ends * log_ff + starts * log_sf))
        return Answer(refusal=why, limit=LimitLaw(float(ll), law), level=level)
    if not rows.one_sided:
        return Answer()
    failed = np.isneginf(rows.start)
    y = _transformed(family.scale, np.where(failed, rows.end, rows.start))
    terms = np.where(failed, 1 / family.chance, -1 / (1 - family.chance))
    terms = terms * rows.weight * (y - at)
    size = ROUNDING * np.sum(np.abs(terms))
    size += rounding * np.sum(rows.weight) * abs(at)
    slope = float(np.sum(terms))
    total = slope if abs(slope) > size else _exact_about(family, age, rows)
    if total is not None and total > 0:
        return Answer()
    law = f"the same chance of failure, {family.chance:.3g}, at every age"
    why = edge_law_refusal(
        dist.name,
        law,
        f"every observation is left or right censored, and about {fixed} "
        "the chance of failure does not rise with age",
        advice,
    )
    ll = np.sum(rows.weight * np.where(failed, log_ff, log_sf))
    # (within rounding of level the fit has to beat that law)
    refusal = None if total is None else why
    return Answer(refusal=refusal, limit=LimitLaw(float(ll), law))


def _offset_first_failure(dist: Any, rows: Ranges) -> Answer:
    """The Exponential and the Rayleigh with an offset."""
    if meeting_time(rows, LAST_DIGITS) is None:
        return Answer()
    first = float(np.min(rows.end))
    return Answer(refusal=_offset_refusal(dist, first, "no unit lasted past"))


def _offset_gompertz(dist: Any, rows: Ranges) -> Answer:
    exact = rows.start == rows.end
    if meeting_time(Ranges(*(v[exact] for v in rows)), LAST_DIGITS) is None:
        return Answer()
    first = float(np.min(rows.end))
    return Answer(refusal=_offset_refusal(dist, first, "every failure is at"))


def _offset_refusal(dist: Any, first: float, why: str) -> str:
    return edge_law_refusal(
        dist.name,
        f"one that starts at the first failure ({first:g}), with ever more "
        "of its mass just after it",
        f"{why} that time",
        "Provide a later failure, or fit without `offset=True`",
    )


def _offset_inverse_gaussian(
    data: SurpyvalData, dist: Any, rows: Ranges
) -> Answer:
    x, w = rows.end, rows.weight
    first, total = float(np.min(x)), float(np.sum(w))
    at_first = x - first <= LAST_DIGITS * abs(first)
    # The change in the log-likelihood per unit of log(d), times 2
    slope = total - 3.0 * float(np.sum(w[at_first]))
    if slope < -ROUNDING * total:
        return Answer(
            refusal=_offset_refusal(
                dist, first, "more than one failure in three is at"
            )
        )
    mean = float(np.average(x, weights=w))
    gap = x - mean
    var = float(np.average(gap**2, weights=w))
    # Above 0 by more than the rounding of the sum, and of the mean
    rounding = ROUNDING * np.abs(gap) + 1e-15 * abs(mean)
    skewed = bool(np.sum(w * gap**3) > np.sum(w * gap**2 * rounding))
    later, n_later = x[~at_first] - first, w[~at_first]
    balanced = slope <= ROUNDING * total
    # (at N = 3 m, half the change in the log-likelihood per unit of d)
    leaves = float(np.sum(n_later * later) * np.sum(n_later / later))
    if skewed and not (
        balanced and leaves >= 0.5 * total**2 * (1.0 - ROUNDING)
    ):
        return Answer()
    limits = []
    advice = "fit without `offset=True`"
    if not skewed:
        limits.append(
            LimitLaw(
                -0.5 * total * float(np.log(2 * np.pi * var) + 1.0),
                f"a Normal with mean {mean:.4g} and standard deviation "
                f"{var**0.5:.4g} (gamma falling without bound)",
                "the data are not skewed to the right: fit a Normal, or "
                + advice,
            )
        )
    if balanced:
        limits.append(
            LimitLaw(
                0.5 * total * float(np.log(3 / (2 * np.pi)) - 1.0)
                - 1.5 * float(np.sum(n_later * np.log(later))),
                "one that starts at the first failure "
                f"({first:g}), with lam falling to 0",
                advice,
            )
        )
    limit = max(limits, key=lambda limit: limit.log_likelihood)
    if not balanced:
        found = formula_peak(dist, data)
        if found is not None and found.highest:
            return Answer()
        if found is not None and found.highest is False:
            why = "no offset leaves a member as likely as that"
            return Answer(
                edge_law_refusal(
                    dist.name,
                    limit.what,
                    why,
                    limit.advice[0].upper() + limit.advice[1:],
                ),
                limit,
            )
    return Answer(limit=limit)


_GAMMA = _Family("log", "alpha")
_BETA = _Family("logit", "alpha")

#: The chance of failure by an extreme value law's position
_SEV = 1.0 - float(np.exp(-1.0))

# All are keyed by the fitter's class, not by its name: a
# ``CustomDistribution`` may be called "Gompertz" and be another law.

#: The seven families of a position and a spread, on the age or its log
_POSITION_SPREAD = {
    "Weibull_": _Family("log", "beta", "alpha", _SEV),
    "LogNormal_": _Family("log", "sigma", "mu"),
    "LogLogistic_": _Family("log", "beta", "alpha"),
    "Normal_": _Family("age", "sigma", "mu"),
    "Logistic_": _Family("age", "sigma", "mu"),
    "Gumbel_": _Family("age", "sigma", "mu", _SEV),
    "GumbelLEV_": _Family("age", "sigma", "mu", 1.0 - _SEV),
}

#: Three more that can only gather at one time, or flatten
_GATHER_OR_FLATTEN = {
    "Gamma_": _GAMMA,
    "Beta_": _BETA,
    "Gompertz_": _Family(None, "shape"),
}

#: The families that can gather at one time or flatten
_FAMILIES = {
    **_POSITION_SPREAD,
    "DiscreteWeibull_": _Family("log", "beta"),
    **_GATHER_OR_FLATTEN,
}


def spread_parameter(family: str) -> str:
    """The parameter that sets the spread of ``family`` (its fitter's class,
    by name), which a refusal says to fix."""
    return _FAMILIES[family].spread


#: For the families of two parameters that can put any share of the failures
#: before an age, by class: the one that a refusal says to fix
#: (:func:`_one_time`, :func:`_dispersed_counts`)
_ANY_SHARE = {
    **{name: family.spread for name, family in _FAMILIES.items()},
    "BirnbaumSaunders_": "alpha",
    "InverseGaussian_": "lam",
    "NegativeBinomial_": "r",
    "BetaGeometric_": "a",
}


def spread_of_any_share(dist: Any) -> str:
    """The parameter that a refusal of units all looked at once, at one age,
    says to fix for ``dist``; ``""`` for a family that such data settle, or
    that is not known here."""
    base = getattr(dist, "dist", dist)
    if base is not dist and not np.isposinf(base.support[1]):
        # (a Discretize of a Beta has the one value 1)
        return ""
    return _ANY_SHARE.get(known_class(base), "")


_READERS: dict[str, _Reader] = {
    **{
        name: partial(_two_ways_out, family)
        for name, family in _FAMILIES.items()
    },
    "Exponential_": _moves_only,
    "Rayleigh_": _moves_only,
    "Poisson_": partial(_count, "mu"),
    "Geometric_": partial(_count, "p"),
    "BirnbaumSaunders_": _birnbaum_saunders,
    "InverseGaussian_": _inverse_gaussian,
    "Hypoexponential_": _two_stages,
    "NegativeBinomial_": partial(_dispersed_counts, True),
    "BetaGeometric_": partial(_dispersed_counts, False),
}

#: With an offset
_OFFSET_READERS: dict[str, _Reader] = {
    "Exponential_": _offset_first_failure,
    "Rayleigh_": _offset_first_failure,
    "Gompertz_": _offset_gompertz,
}

#: The readers whose slopes are those of the family itself, with no
#: hazard ratio on it. (The others' answers hold for any known ratio.)
_NO_HAZARD_RATIO = {
    "BirnbaumSaunders_",
    "GeneralizedGamma_",
    "InverseGaussian_",
    "Hypoexponential_",
    "NegativeBinomial_",
    "BetaGeometric_",
}


#: The families of two parameters that, either of them held, only move the
#: mass earlier or later with the other.
_SLIDES_WITH_ONE = {"NegativeBinomial_", "BetaGeometric_"}


def _share_reader(name: str, exact: bool) -> _Reader | None:
    """How a fit with a limited share is read, by whether some failure is
    exact."""
    if name in ("Exponential_", "Rayleigh_"):
        return _limited_share_of_one_parameter
    family = _POSITION_SPREAD.get(name)
    # (an InverseGaussian can also run to an infinite mean)
    family = family or _GATHER_OR_FLATTEN.get(name)
    if exact:
        return partial(_limited_share, family) if family else None
    return partial(_limited_share_inspected, family) if family else None


def _split_reader(
    reader: _Reader | None, dist: Any, surv_data: SurpyvalData
) -> _Reader | None:
    """``reader`` for the rows that are not zeros, where they split off,
    and some of them says something of the ages above 0."""
    split = split_zeros(surv_data)
    if reader is None or split is None:
        return None
    if not failure_ranges(dist, surv_data, True).start.size:
        return None
    return partial(_with_zeros, split, reader)


def _split_stages(dist: Any, surv_data: SurpyvalData) -> _Reader | None:
    """How a Hypoexponential's data with zeros are read: the rows that are
    not zeros as they are without them, by the number of stages."""
    split = split_zeros(surv_data)
    if split is None:
        return None
    reader: _Reader = _moves_only if dist.k == 1 else _two_stages
    if dist.k > 2:
        reader = partial(_more_stages, split.rest)
    return _split_reader(reader, dist, surv_data)


def _split_counts(
    name: str, dist: Any, surv_data: SurpyvalData, lfp: bool
) -> _Reader | None:
    """How the counts of a discrete family (``name``, or that behind a
    ``Discretize``) with zeros are read: those that are not zeros by
    themselves, where the zeros split off. (A count of 1 is no zero, though
    its range ``(0, 1]`` would be read as one that may be.)"""
    split = split_zeros(surv_data)
    if split is None:
        return None
    if lfp and continuous_law(dist) is None:
        return None
    reader = _share_reader(name, False) if lfp else _READERS.get(name)
    rows = failure_ranges(dist, split.rest)
    if reader is None or not rows.start.size:
        return None
    counts = partial(_with_zeros, split, reader)
    return lambda dist, _: counts(dist, rows)


_GENERALIZED_GAMMA = _Family("log", "sigma")


def _no_rise(dist: Any, rows: Ranges) -> Answer:
    """Left and right censored rows on which the chance of failure does not
    rise with age, for a family whose density is log-concave on the log age
    and that has more than one shape: the argument for the Gamma (above)
    holds for it, with every one of its limits."""
    if not rows.one_sided or chance_rises("log", rows):
        return Answer()
    failed, working, _ = mean_ages("log", rows)
    limit = flat_law(rows)
    why = edge_law_refusal(
        dist.name,
        limit.what,
        "every observation is left or right censored, and the units found "
        f"failed have a mean log age of {failed:.4g}, not above the "
        f"{working:.4g} of those found working",
        "Check that c = -1 marks the units found failed and c = 1 those "
        "still working; otherwise provide exact failure times or intervals",
    )
    return Answer(refusal=why, limit=limit)


def _known_ages(rows: Ranges) -> bool:
    """Whether there are rows, and every failure at a known age has a finite
    one (another is refused by name afterwards)."""
    return bool(len(rows.start) and not np.any(np.isposinf(rows.start)))


def _few(surv_data: SurpyvalData) -> bool:
    """Whether a count of distinct failures against three free parameters
    would refuse the data (``_check_identifiable``). It proves nothing: two
    failures and some running units can leave a maximum."""
    from ._fit_inputs import too_few_distinct

    return too_few_distinct(surv_data, 3) is not None


def _held_to_the_limits(rows: Ranges, proof: Any, laws: str) -> _Reader | None:
    """With that count, where nothing is proven: the fit is made, and given
    where it ends at an ordinary peak (``Answer.few``), with what every law
    that the family tends to can reach (``laws``; ``proof.best_limit``)."""
    from ._shape_profile import scaled

    data = scaled(*rows[:3])
    best = np.inf if data is None else proof.best_limit(data)
    if not np.isfinite(best):
        return None
    limit = LimitLaw(
        best,
        f"the best of {laws}",
        "the data hold few different failure times: fit a family with fewer "
        "parameters, such as surpyval.Weibull",
    )
    return lambda dist, rows: Answer(limit=limit, few=True)


def _generalized_gamma(dist: Any, surv_data: SurpyvalData) -> _Reader | None:
    """How a GeneralizedGamma's data are read, where the proof settles it:
    ``_generalized_gamma_maximum`` for failures at known ages,
    ``_generalized_gamma_censored`` for the others."""
    from ._generalized_gamma_maximum import decide

    rows = failure_ranges(dist, surv_data)
    if not _known_ages(rows):
        return None
    gathers = _one_time(dist, rows, _GENERALIZED_GAMMA)
    if gathers is not None:
        return lambda dist, rows: gathers
    if rows.one_sided and not chance_rises("log", rows):
        return _no_rise
    if np.all(rows.start == rows.end):
        exists = decide(rows.start, rows.weight).exists
    else:
        if estimates_only_active() or fitted_anyway():
            # (many fits, made whatever the answer, which takes a third of
            # one: each is compared with the limit afterwards)
            return None
        from . import _generalized_gamma_censored as proof

        exists = proof.exists_on(*rows[:3])
        if exists is None and _few(surv_data):
            return _held_to_the_limits(
                rows,
                proof,
                "the power laws that stop at an age and the Pareto laws that "
                "start at one",
            )
    if exists is None:
        return None
    if exists:
        return lambda dist, rows: Answer()
    from .distributions._cut_off_laws import best_cut_off_law

    law = best_cut_off_law(surv_data, logs=True)
    if law is None:  # (not for failures at two ages or more)
        return None
    # (the refusal fits three families to name the best: only when read)
    units = float(rows.weight.sum())
    return lambda dist, rows: _generalized_gamma_refusal(
        dist, surv_data, units, law
    )


def _generalized_gamma_refusal(
    dist: Any, surv_data: SurpyvalData, units: float, law: Any
) -> Answer:
    """Why a GeneralizedGamma has no maximum on these failures, and the law
    it runs to (a ``CutOffLaw``)."""
    few = np.any(np.asarray(surv_data.c) != 0) and _few(surv_data)
    cut, rate = float(np.exp(law.cut)), float(law.rate)
    of = "failures" if np.all(np.asarray(surv_data.c) == 0) else "units"
    if law.side > 0:
        what = (
            f"a Pareto law that starts at the first failure, 1 - F(x) = "
            f"({cut:.6g} / x)**{rate:.4g} from x = {cut:.6g} (Q falling "
            "without bound, sigma * Q held)"
        )
    else:
        what = (
            f"a power law that stops at the last failure, F(x) = "
            f"(x / {cut:.6g})**{rate:.4g} up to x = {cut:.6g} (Q growing "
            "without bound, sigma * Q held)"
        )
    why = (
        f"with {units:g} {of} three parameters are often more than the "
        "ages can fix; nothing is wrong with the data"
    )
    advice = (
        "Fit a family with one shape fewer, which the GeneralizedGamma holds "
        "(the Weibull, LogNormal or Gamma), or fix Q with `fixed={'Q': ...}`"
    )
    if not maximum_warnings_quiet():
        best = _best_simpler_family(surv_data)
        if best is not None:
            advice = (
                "Fit a family with one shape fewer, which the "
                "GeneralizedGamma holds: of the Weibull, LogNormal and Gamma "
                f"the {best[0]} fits these data best (log-likelihood "
                f"{best[1]:.7g}). Or fix Q with `fixed={{'Q': ...}}`"
            )
    return Answer(
        refusal=edge_law_refusal(dist.name, what, why, advice),
        limit=None if few else LimitLaw(law.log_likelihood, what, advice),
        # (failures alone, and few of them, are refused before the search, as
        # they were)
        peak_stays=of == "units" and not few,
    )


#: (Holding beta alone is no way out: the law gathers as mu grows too.)
_EXPO_WEIBULL = _Family("log", "beta and mu")


def _expo_weibull(dist: Any, surv_data: SurpyvalData) -> _Reader | None:
    """How an ExpoWeibull's data are read, where the proof settles it
    (``_expo_weibull_maximum``)."""
    from . import _expo_weibull_maximum as proof
    from .distributions._cut_off_laws import best_cut_off_law

    rows = failure_ranges(dist, surv_data)
    if not _known_ages(rows):
        return None
    gathers = _one_time(dist, rows, _EXPO_WEIBULL)
    if gathers is not None:
        return lambda dist, rows: gathers
    if rows.one_sided and not chance_rises("log", rows):
        return _no_rise
    if estimates_only_active() or fitted_anyway():
        # (as for a GeneralizedGamma)
        return None
    exists = proof.exists_on(*rows[:3])
    if exists is None and _few(surv_data):
        return _held_to_the_limits(
            rows,
            proof,
            "the power laws that stop at an age and the Frechet laws",
        )
    if exists is None:
        return None
    if exists:
        return lambda dist, rows: Answer()
    law = best_cut_off_law(surv_data, logs=True, sides=(-1,))
    if law is None:
        return None
    few = _few(surv_data)
    cut = float(np.exp(law.cut))
    what = (
        f"a power law that stops at the last failure, F(x) = (x / {cut:.6g})"
        f"**{law.rate:.4g} up to x = {cut:.6g} (beta growing without bound "
        "and mu falling to 0, beta * mu held)"
    )
    advice = (
        "Fit surpyval.Weibull, the ExpoWeibull with mu = 1, or fix mu with "
        "`fixed={'mu': ...}`; or, where the data may have an upper limit, a "
        "family that has one"
    )
    why = "the data look bounded above; nothing is wrong with them"
    answer = Answer(
        refusal=edge_law_refusal(dist.name, what, why, advice),
        # (few failures are refused before the search, as they were)
        limit=None if few else LimitLaw(law.log_likelihood, what, advice),
        peak_stays=not few,
    )
    return lambda dist, rows: answer


def _best_simpler_family(surv_data: SurpyvalData) -> tuple[str, float] | None:
    """The best of the Weibull, LogNormal and Gamma by log-likelihood, with
    it; ``None`` where none of them can be fitted."""
    from surpyval.univariate.parametric import Gamma, LogNormal, Weibull
    from surpyval.utils.no_maximum import quiet_maximum_warnings
    from surpyval.utils.warnings import ignoring_warnings

    found = []
    for family in (Weibull, LogNormal, Gamma):
        try:
            with ignoring_warnings(), quiet_maximum_warnings():
                model = family._fit_from_surpyval_data(surv_data, how="MLE")
            ll = -float(model.neg_ll())
        except Exception:  # (a refusal or failure of its own: not named)
            continue
        if np.isfinite(ll):
            found.append((ll, family.name))
    if not found:
        return None
    ll, name = max(found)
    return name, ll


def _option_reader(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool,
    lfp: bool,
    zi: bool,
    fixed: dict[str, float] | None,
) -> _Reader | None:
    """How a fit of ``dist`` with one option is read, if it is."""
    behind = continuous_law(dist)
    name = known_class(dist if behind is None else behind)
    c, x = np.asarray(surv_data.c), np.asarray(surv_data.x, dtype=float)
    exact = c == 0
    first = x if x.ndim == 1 else x[:, 0]
    if zi and not np.any(~exact | (first > 0)):
        return None
    if zi and dist.discrete:
        return _split_counts(name, dist, surv_data, lfp)
    if behind is not None:
        # (each count is a range, and none an exact failure)
        exact = np.zeros_like(exact)
    # A Beta of which some unit is only known to have failed by 1, or after an
    # age, without an exact failure, can also run to a law split between its
    # two ends. (With a share that can fail the first says something too.)
    ends = x if x.ndim == 1 else x[:, 1]
    by_the_end = np.isin(c, (-1, 2)) & (ends >= 1)
    splits = name == "Beta_" and bool(
        np.any(by_the_end) and not np.any(exact & (first > 0))
    )
    if lfp and zi:
        if splits:
            return None
        reader = _share_reader(name, bool(np.any(exact & (first > 0))))
        return _split_reader(reader, dist, surv_data)
    if offset:
        kinds = (0,) if name == "InverseGaussian_" else (0, 1)
        if not np.any(exact) or not np.all(np.isin(c, kinds)):
            return None
        if name == "InverseGaussian_":
            return partial(_offset_inverse_gaussian, surv_data)
        return _OFFSET_READERS.get(name)
    if lfp:
        if splits:
            return partial(_limited_share_to_the_end, surv_data)
        return _share_reader(name, bool(np.any(exact)))
    family = _POSITION_SPREAD.get(name)
    if zi and name == "PromotionTimeFitter":
        return _split_reader(
            _promotion_reader(dist, surv_data), dist, surv_data
        )
    if zi and name == "Hypoexponential_":
        return _split_stages(dist, surv_data)
    if zi:
        if family is None or not np.any(first[exact] > 0):
            return _split_reader(_READERS.get(name), dist, surv_data)
        return partial(_zero_inflated, family)
    held, value = next(iter((fixed or {}).items()))
    if name in ("Gamma_", "Beta_", "Gompertz_"):
        # (either of the two only moves the mass earlier or later)
        return partial(_spread_fixed, _GAMMA._replace(spread=held))
    if name == "InverseGaussian_" and 0 < value < np.inf:
        return partial(_inverse_gaussian_held, held, float(value))
    if name in _SLIDES_WITH_ONE:
        # (all of the rows at 1 is left to the fit)
        if np.all(np.isneginf(failure_ranges(dist, surv_data).start)):
            return None
        return _moves_only
    if family is None:
        return None
    if held == family.spread:
        return partial(_spread_fixed, family)
    if held == family.position and np.isfinite(value):
        if held == "alpha" and not value > 0:
            # (refused for that, once the data are read)
            return None
        return partial(_position_fixed, family, float(value))
    return None


def position_is_fixed(dist: Any, fixed: dict[str, float] | None) -> bool:
    """Whether the position alone is fixed, where left censored rows
    alone, or right censored ones, can leave a maximum."""
    name = known_class(continuous_law(dist) or dist)
    family = _POSITION_SPREAD.get(name)
    position = "mu" if name == "InverseGaussian_" else None
    if family is not None:
        position = family.position
    return position is not None and list(fixed or {}) == [position]


def _covered_windows(
    dist: Any, surv_data: SurpyvalData, name: str
) -> _Reader | None:
    """:func:`covered`, of a plain fit of a NegativeBinomial or a
    BetaGeometric (``name``) to counts seen through windows."""
    from . import _beta_geometric_windows, _negative_binomial_windows
    from ._fit_inputs import too_few_distinct
    from .fitters._truncated_maximum import windows_prove_none

    windows: Any = _negative_binomial_windows
    reader: Any = _windowed_counts
    if name == "BetaGeometric_":
        windows, reader = _beta_geometric_windows, _windowed_trials
    level = windows_prove_none(dist, surv_data)
    if level is not None and level.level:
        # (units all looked at once: many answers are equally good, a law
        # at an edge among them, and they are refused with that)
        return None
    if windows.gathers(surv_data):
        return partial(reader, surv_data)
    rows = windows.windowed(surv_data)
    if rows is None:
        # (counts too long to be looked at)
        return None
    if too_few_distinct(surv_data, dist.k) is not None:
        # (the count refuses them, unless there is a member above every
        # edge found)
        best = max(edge.log_likelihood for edge in windows.edges(rows))
        if windows.member_above(surv_data, best) is None:
            return None
    return partial(reader, surv_data)


def covered(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
    hr: float = 1.0,
) -> _Reader | None:
    """How ``dist``'s data are read, or ``None`` for a fit they do not
    cover: another family, one with truncated rows (but for the
    NegativeBinomial), with two options at
    once (an offset, a limited failure population, zero inflation, a fixed
    parameter; but a limited share with zeros is where the zeros split off),
    or with one that no rule is proven for."""
    if not is_own(dist):
        return None
    base = getattr(dist, "dist", dist)
    name = known_class(base)
    low, high = base.support
    tl = np.asarray(surv_data.tl, dtype=float)
    tr = np.asarray(surv_data.tr, dtype=float)
    options = int(offset) + int(lfp or zi) + len(fixed or {})
    if (
        name in ("NegativeBinomial_", "BetaGeometric_")
        and not options
        and hr == 1
        and (np.any(tl > low) or np.any(np.isfinite(tr)))
    ):
        return _covered_windows(dist, surv_data, name)
    if options > 1 or np.any(tr < high):
        return None
    if np.any(tl > (-np.inf if offset else low)):
        return None
    if options:
        if hr != 1 or (lfp and np.any(np.isfinite(tr))):
            # (seen only as it failed by the end of the support, a unit is
            # one that can fail)
            return None
        return _option_reader(dist, surv_data, offset, lfp, zi, fixed)
    if hr != 1 and name in _NO_HAZARD_RATIO:
        return None
    if name == "Hypoexponential_" and base is dist and dist.k > 2:
        from ._fit_inputs import too_few_distinct

        # (whether some three are above the best two is known only after a
        # search, of seconds: too few failures are counted before it)
        few = too_few_distinct(surv_data, dist.k) is not None
        return None if few else partial(_more_stages, surv_data)
    if name == "Hypoexponential_":
        if base is not dist or dist.k != 2:
            return None
        rows = failure_ranges(dist, surv_data)
        if rows.one_sided and _ages_of(rows) == 1:
            # (a whole curve of rates is as good as any)
            return None
    if base is not dist and not np.isposinf(high):
        # (a Discretize of a Beta has the one value 1)
        return None
    if name == "GeneralizedGamma_":
        return _generalized_gamma(dist, surv_data)
    if name == "ExpoWeibull_":
        return None if hr != 1 else _expo_weibull(dist, surv_data)
    if name == "GeneralizedF_":
        rows = failure_ranges(dist, surv_data)
        if hr != 1 or not len(rows.start) or not rows.one_sided:
            return None
        if meeting_time(rows) is not None or chance_rises("log", rows):
            return None
        return _no_rise
    if name == "PromotionTimeFitter":
        return _promotion_reader(dist, surv_data) if hr == 1 else None
    reader = _READERS.get(name)
    if hr != 1 and name in ("Gamma_", "Beta_"):
        # No rise does not settle these with a hazard ratio
        family = _GAMMA if name == "Gamma_" else _BETA
        return partial(_two_ways_out, family._replace(settles=False))
    return reader


def read_data(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
    hr: float = 1.0,
) -> Answer | None:
    """What the data, which must lie inside the support, say about
    whether the maximum-likelihood fit of ``dist`` (with the known hazard
    ratio ``hr``) has a maximum (:class:`Answer`); ``None`` for a fit that
    is not :func:`covered`."""
    reader = covered(dist, surv_data, offset, lfp, zi, fixed, hr)
    if reader is None:
        return None
    if offset:
        # The support starts at the offset, not at 0
        return reader(dist, _exact_and_running(surv_data))
    return reader(dist, failure_ranges(dist, surv_data, zi))


def limit_to_beat(
    dist: Any,
    surv_data: SurpyvalData,
    offset: bool = False,
    lfp: bool = False,
    zi: bool = False,
    fixed: dict[str, float] | None = None,
    hr: float = 1.0,
) -> LimitLaw | None:
    """The simpler law that a maximum-likelihood fit has to beat to be a
    maximum, where the data do not settle whether there is one, or show
    that there is none and the fit was made all the same
    (:class:`Answer`); ``None`` where there is one, or where no such law
    is known. The one comparison to make after a fit::

        limit = limit_to_beat(dist, surv_data)
        if limit is not None and not limit.beaten_by(log_likelihood):
            ...  # no finite maximum was found: never "verified"

    (``log_likelihood`` as the fit searches it, with a weighted fit's
    weights scaled to sum to the units.)"""
    answer = read_data(dist, surv_data, offset, lfp, zi, fixed, hr)
    judged = answer is not None and (answer.peak_stays and not lfp)
    if answer is None or answer.level or judged or answer.few:
        # (of a level likelihood the best value is reached, and any refit
        # made all the same is at it; a peak that stays is compared with its
        # limit by its own family, but for one with a limited share)
        return None
    return answer.limit
