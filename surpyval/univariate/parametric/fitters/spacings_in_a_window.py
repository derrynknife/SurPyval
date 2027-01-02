r"""The product of spacings of any data, as the likelihood of made up rows;
and the fits by spacings in windows, by the search that finds the highest of
the likelihood's peaks.

The rows
--------
Each age at which some unit failed has the gap before it: a unit that failed
between the age of failure before, or the start of its own window where that is
later, and this one. The oldest failure has the gap after it as well, to the
end of its own window: a unit still running there. The other failures at one
age are failures at a known age, and a censored unit or a range is as it is.
Each row is seen in the window of the unit that it is of.

So a gap is only ever ages at which the unit could have been seen to fail, and
its chance, over its window's, is 1 at most. Were the gap not cut at the start
of the window, a unit that entered at 29 and failed at 30, with the failure
before at 3, would have the "chance" :math:`\\{F(30) - F(3)\\} / R(29)`, which
has no upper limit.

Where all the units have one window this is the product of spacings as Cheng
and Amin have it, with the window's chance taken away once for each spacing,
tied failure and censored unit (Theorem 6 of
``docs/proofs/direct_moments_and_spacings.rst``). Of units that failed at one
age, the one that entered first has the gap before it, and of these the one
whose window ends last. A gap with no room, after a failure at the very end of
its window, is none.

The fits
--------
A maximum-likelihood fit of the rows is the fit by spacings, with all that is
known of the likelihood in windows: that the fit is the highest point, and
which other peaks there are.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric._start_stop import joined_rows
from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

from .direct_moments_and_spacings import same_chances

#: The families whose laws at the ends of their parameters are known
#: (``_truncated_maximum``), and whose peaks are looked for (``_one_curve``,
#: ``_logistic_peaks``)
_FAMILIES = (
    "Weibull_",
    "Gumbel_",
    "GumbelLEV_",
    "Normal_",
    "LogNormal_",
    "Logistic_",
    "LogLogistic_",
)


class Windowed(NamedTuple):
    """The parameters of the highest peak found, the log of the product of
    spacings there, the most that this can be higher anywhere (``None`` where
    that is not shown), the other peaks, and whether the search for it
    ``passed`` its checks, with the ``theorem`` that ``gap`` is by and the one
    that says that there is a highest. Or, where there is no highest point:
    ``towards``, the law that the product keeps rising towards, with the log of
    its own product."""

    params: npt.NDArray
    log_product: float
    gap: "float | None" = None
    other_peaks: tuple = ()
    passed: bool = True
    towards: "str | None" = None
    theorem: str = ""
    exists_theorem: str = ""


#: What the laws of one parameter tend to in windows, as their hazard falls to
#: nothing, and the power of the age that its chances go by
_LEVEL = {
    "Exponential_": ("a law that is level over each window", 1),
    "Rayleigh_": ("a law whose density rises with the age from 0", 2),
}


def level_law(dist: Any, rows: SurpyvalData) -> "tuple[str, float] | None":
    """The law that an Exponential or a Rayleigh tends to in windows as its
    hazard falls to nothing, and the log of its product of spacings, by the
    made up ``rows``; ``None`` where a window has no end, where such a law is
    not one, and for any other family. Where every row is of a unit found
    failed, the law it tends to as its hazard grows: each is then certain.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> rows = windowed.made_up_rows([3, 5], [0, 0], [1, 1], (0, 10))
    >>> what, level = windowed.level_law(sp.Exponential, rows)
    >>> what, round(level, 6)
    ('a law that is level over each window', -3.506558)
    """
    known = _LEVEL.get(family_of(dist))
    t = np.asarray(rows.t, dtype=float)
    if known is not None and np.all(rows.c == -1):
        return "a law under which every unit fails at once", 0.0
    if known is None or not np.all(np.isfinite(t[:, 1])):
        return None
    what, power = known
    x = np.asarray(rows.x, dtype=float)
    x = np.column_stack([x, x]) if x.ndim == 1 else x
    first, last = np.maximum(t[:, 0], 0.0) ** power, t[:, 1] ** power
    start = np.where(rows.c == -1, first, np.maximum(x[:, 0], 0.0) ** power)
    end = np.where(rows.c == 1, last, x[:, 1] ** power)
    chance = np.where(rows.c == 0, power * x[:, 0] ** (power - 1), end - start)
    with np.errstate(all="ignore"):
        return what, float(rows.n @ np.log(chance / (last - first)))


#: Where only units found failed are left, or only units still running
_SURE = "a law under which each unit was sure to be seen as it was"

#: That the product is the likelihood of the made up rows
_THEOREM = "proofs/direct_moments_and_spacings: Theorem 6"


def shifted_window(dist: Any, tl: Any, tr: Any, gamma: Any) -> tuple:
    """The truncation window ``(tl, tr)`` of an offset fit, on the scale
    of ``x - gamma``.

    The truncation bounds live on the same (observed) timescale as x, so
    they must be shifted with it; leaving them unshifted evaluated F(tl)
    on the unshifted distribution and made the objective infinite at the
    true parameters (#268). Infinite bounds are unaffected by the shift.
    A shifted left bound at or below the base distribution's support
    carries F = 0 exactly -- evaluate it as -inf rather than feeding a
    negative time to the base CDF (NaN for e.g. Weibull, which fails the
    whole fit)."""
    s0 = dist.support[0]
    tl = tl - gamma
    tr = tr - gamma
    if anp.isfinite(tl) and tl <= s0:
        tl = -np.inf
    if anp.isfinite(tr) and tr <= s0:
        # The whole window sits below the support: F(tr) = 0 makes the
        # spacings denominator collapse, which neg_mean_D reports as an
        # infinite objective.
        tr = s0
    return tl, tr


@dataclass(frozen=True, eq=False)
class Measured:
    """The rows of a fit by spacings, as it measures them."""

    x: npt.NDArray
    c: npt.NDArray
    n: npt.NDArray
    #: The window of each row, infinite where it cuts nothing off
    t: npt.NDArray

    @cached_property
    def window(self) -> "tuple[float, float]":
        """The latest start and the earliest end of the windows."""
        return float(np.max(self.t[:, 0])), float(np.min(self.t[:, 1]))

    @cached_property
    def shared(self) -> bool:
        """Whether all the rows are seen in one window."""
        return bool(np.all(self.t == self.t[0]))

    @cached_property
    def plain(self) -> bool:
        """Whether the family's own product (``neg_mean_D``) is of such rows:
        one window, no range, some failure at a known age, and room for a gap
        after the last."""
        return bool(
            self.x.ndim == 1
            and np.any(self.c == 0)
            and self.shared
            and np.all(self.x[self.c == 0] < self.window[1])
        )

    @property
    def seen_whole(self) -> bool:
        """Whether no window cuts anything off."""
        return not np.any(np.isfinite(self.t))

    @property
    def ages(self) -> npt.NDArray:
        """Every age that the measure asks the family about."""
        ages = np.concatenate([np.ravel(self.x), np.ravel(self.t)])
        return ages[np.isfinite(ages)]

    @property
    def total(self) -> float:
        """How many units there are."""
        return float(np.sum(self.n))

    @cached_property
    def rows(self) -> SurpyvalData:
        """The made up rows."""
        return made_up_rows(self.x, self.c, self.n, self.t)

    def objective(self, dist: Any, params: Any, gamma: Any = 0.0) -> Any:
        """Minus the mean log spacing of ``dist`` at ``params``, with an offset
        ``gamma``: the family's own product where that is of such rows, else
        by the made up rows."""
        if not self.plain:
            by_rows = dist._neg_ll_func(self.rows, *params, gamma, 0.0, 1.0)
            return by_rows / self.total
        window = shifted_window(dist, *self.window, gamma)
        return dist.neg_mean_D(
            self.x - gamma, self.c, self.n, *window, *params
        )


def measured(dist: Any, data: Any, offset: bool = False) -> Measured:
    """The rows of ``data`` (a mapping with ``x``, ``c``, ``n`` and ``t``) as a
    fit of ``dist`` by spacings measures them: a window's end that cuts nothing
    of the family's support off is infinite; and where the windows differ, a
    unit whose life was split into rows at some ages is one row again
    (``_start_stop.joined_rows``), as a gap is cut at the start of its row.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> data = sp.SurpyvalData([4, 6, 9], c=[1, 0, 0], tl=[0, 4, 0])
    >>> split = {"x": data.x, "c": data.c, "n": data.n, "t": data.t}
    >>> rows = windowed.measured(sp.Weibull, split)
    >>> rows.x.tolist(), rows.c.tolist(), rows.window
    ([6.0, 9.0], [0, 0], (-inf, inf))
    """
    x, c, n = np.asarray(data["x"], dtype=float), data["c"], data["n"]
    t = np.array(data["t"], dtype=float)
    low, high = (float(end) for end in dist.support)
    if not np.all(t == t[0]):
        one = joined_rows(dist, SurpyvalData(x, c, n, t), offset)
        if one is not None:
            x, c, n = np.asarray(one.x, dtype=float), one.c, one.n
            t = np.array(one.t, dtype=float)
    # (the start of a support that is a parameter is not a number)
    if np.isfinite(low) and not offset:
        t[t[:, 0] <= low, 0] = -np.inf
    if np.isfinite(high):
        t[t[:, 1] >= high, 1] = np.inf
    return Measured(x, np.asarray(c), np.asarray(n), t)


def made_up_rows(
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    window: npt.ArrayLike,
) -> SurpyvalData:
    """The rows whose likelihood is the product of spacings of the ages ``x``
    (one for each row, or the two ends) with the flags ``c`` and the counts
    ``n``, all seen in ``window``, or each in its own: a window for each row.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> rows = windowed.made_up_rows([3, 5, 8], [0, 0, 1], [1, 2, 1], (2, 9))
    >>> for row in zip(rows.x.tolist(), rows.c.tolist(), rows.n.tolist()):
    ...     print(row)
    ([3.0, 3.0], -1, 1)
    ([3.0, 5.0], 2, 1)
    ([5.0, 5.0], 0, 1)
    ([5.0, 5.0], 1, 1)
    ([8.0, 8.0], 1, 1)

    The unit that failed at 30 entered at 29, and the gap before it is cut
    there: it was found failed by 30, in its window.

    >>> inf = float("inf")
    >>> own = [(-inf, inf), (29, inf)]
    >>> rows = windowed.made_up_rows([3, 30], [0, 0], [1, 1], own)
    >>> for row in zip(rows.x.tolist(), rows.c.tolist(), rows.t.tolist()):
    ...     print(row)
    (3.0, -1, [-inf, inf])
    (30.0, -1, [29.0, inf])
    (30.0, 1, [29.0, inf])
    """
    ages, flags = np.asarray(x, dtype=float), np.asarray(c)
    counts = np.asarray(n)
    ends = np.column_stack([ages, ages]) if ages.ndim == 1 else ages
    t = np.broadcast_to(np.asarray(window, dtype=float), (len(ends), 2))
    failed = np.flatnonzero(flags == 0)
    # Of those at one age, the first in: of these, the last out
    order = np.lexsort((-t[failed, 1], t[failed, 0], ends[failed, 0]))
    failed = failed[order]
    known, first = np.unique(ends[failed, 0], return_index=True)
    has = failed[first]
    ties = counts.copy()
    ties[has] -= 1
    tied, others = failed[ties[failed] > 0], np.flatnonzero(flags != 0)
    before = np.r_[np.full(min(known.size, 1), -np.inf), known[:-1]]
    late = before <= t[has, 0]
    gaps = np.column_stack([np.where(late, known, before), known])
    last = has[-1:][known[-1:] < t[has[-1:], 1]]
    of = np.concatenate([has, last, tied, others])
    at = np.concatenate([gaps, ends[of[has.size :]]])
    kinds = [np.where(late, -1, 2), np.ones(last.size), flags[tied]]
    kind = np.concatenate([*kinds, flags[others]]).astype(int)
    many = [np.ones(has.size + last.size), ties[tied], counts[others]]
    # (a row with a chance of 1, its unit's whole window, says nothing)
    start = np.where(kind == -1, -np.inf, at[:, 0])
    end = np.where(kind == 1, np.inf, at[:, 1])
    says = (kind == 0) | (start > t[of, 0]) | (end < t[of, 1])
    says |= not np.any(says)
    return SurpyvalData(
        at[says],
        c=kind[says],
        n=np.concatenate(many).astype(int)[says],
        t=t[of][says],
    )


def log_product(
    dist: Any, rows: SurpyvalData, params: npt.ArrayLike, gamma: float = 0.0
) -> float:
    """The log of the product of spacings at ``params``, with an offset
    ``gamma``, by its made up ``rows``. Far out in a tail the family's own
    (``neg_mean_D``) has no digits left, as it takes each spacing from two
    chances of failure next to 1.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> data = [3, 5, 8], [0, 0, 1], [1, 2, 1], (2, 9)
    >>> rows = windowed.made_up_rows(*data)
    >>> round(windowed.log_product(sp.Weibull, rows, [5.0, 2.0]), 6)
    -8.237128
    """
    values = np.asarray(params, dtype=float)
    if not np.all(np.isfinite(values)):
        return -np.inf
    with np.errstate(all="ignore"), ignoring_warnings():
        found = -float(dist._neg_ll_func(rows, *values, gamma, 0.0, 1.0))
    return found if np.isfinite(found) else -np.inf


def is_its_own(dist: Any, data: Measured, found: Windowed) -> bool:
    """Whether the product of spacings of ``dist`` itself is what was
    ``found``, and not one with a function that was put in its place: by the
    chances of failure, and by the product itself where that is worked out
    from them (:attr:`Measured.plain`) and their differences have digits
    left."""
    params = found.params
    x, c, n = data.x, data.c, data.n
    with np.errstate(all="ignore"):
        if not same_chances(dist, params, data.ages):
            return False
        if not data.plain:
            return True
        window = data.window
        low, high = (
            float(dist.ff(end, *params)) if np.isfinite(end) else whole
            for end, whole in zip(window, (0.0, 1.0))
        )
        by = np.asarray(dist.ff(x, *params), dtype=float)
        ends = [high] if not np.any(x[c == 0] >= window[1]) else []
        spaced = np.diff(np.r_[low, np.sort(by[c == 0]), ends])
        parts = np.r_[spaced, high - by[c == 1], by[c == -1] - low]
        counts = np.r_[np.ones(spaced.size), n[c == 1], n[c == -1]]
        # What the last digit of a chance and of a standardised age does
        size = 1.0 + abs(float(params[0] / params[1]))
        lost = float(np.sum(counts / parts)) + np.sum(n) / (high - low)
        rounding = 16.0 * np.finfo(float).eps * (size + params[1]) * lost
        if not (np.all(parts > 0) and rounding < 0.1):
            return True
        total = data.total
        own = -total * float(dist.neg_mean_D(x, c, n, *window, *params))
    size = max(abs(found.log_product), total)
    return abs(own - found.log_product) <= 1e-6 * size + rounding


class UniformEnds(NamedTuple):
    """The ends of the Uniform with the highest product of spacings, its log,
    and whether others are as good (``many``): of a stretch of them, as where
    an end is beyond the windows and the data do not say how far, the
    narrowest. Or ``towards``, the law that the product keeps rising towards,
    with the log of its own. ``ended`` is whether the search came to its
    end."""

    params: npt.NDArray
    log_product: float
    many: bool = False
    towards: "str | None" = None
    ended: bool = True


def best_uniform(rows: SurpyvalData) -> "UniformEnds | None":
    """The Uniform with the highest product of spacings with the made up
    ``rows``, by the search over every one that finds its highest likelihood
    (``fitters.uniform_search``); ``None`` where that finds no law.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> rows = windowed.made_up_rows(
    ...     [1.5, 3.3, 5.3, 6.5], [0] * 4, [4, 1, 4, 4], (0.5, 8)
    ... )
    >>> found = windowed.best_uniform(rows)
    >>> found.params.round(4).tolist(), found.many
    ([1.0833, 6.9167], False)
    """
    from .direct_uniform import found_for

    found = found_for(rows)
    if found.toward:
        nowhere = np.full(2, np.nan)
        return UniformEnds(nowhere, found.limit, towards=found.toward)
    if not found.peaks:
        return None
    a, b, top = found.peaks[0]
    ends = np.array([a, b])
    if found.level:
        t = np.asarray(rows.t, dtype=float)
        first, last = float(np.min(t[:, 0])), float(np.max(t[:, 1]))
        # (an end beyond every window: at the windows' own)
        inner = np.array([max(a, first), min(b, last)])
        value = log_product(_uniform(), rows, inner)
        if value >= top - 1e-9 * max(1.0, abs(top)):
            ends = inner
    return UniformEnds(ends, top, bool(found.level), ended=bool(found.ended))


def _uniform() -> Any:
    from surpyval.univariate.parametric import Uniform

    return Uniform


def solve_in_a_window(
    dist: Any,
    rows: SurpyvalData,
) -> "Windowed | None":
    """The highest peak of the product of spacings with the made up ``rows``,
    or ``None`` where the family's are not looked for in a window, or the
    search for it ended at no peak.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> rows = windowed.made_up_rows(
    ...     [3, 5, 8, 9, 14], [0] * 5, [1] * 5, (2, np.inf)
    ... )
    >>> found = windowed.solve_in_a_window(sp.Weibull, rows)
    >>> found.params.round(3), found.gap <= 1e-6
    (array([7.298, 1.079]), True)
    """
    if family_of(dist) not in _FAMILIES:
        return None
    if np.all(rows.c == -1) or np.all(rows.c == 1):
        # (no spacing has room in the window of its unit)
        nowhere = np.full(dist.k, np.nan)
        return Windowed(nowhere, 0.0, towards=_SURE)
    from surpyval.utils.maximum_check import asked, existence

    from .._existence import theorem_of_fit
    from ._truncated_maximum import limit_to_beat
    from .mle import asked_for

    fit: Any = None
    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            with asked_for(), quiet_maximum_warnings():
                fit = dist._fit_from_surpyval_data(rows, how="MLE")
        except NoFiniteMaximumError:
            pass
        except (ValueError, ArithmeticError):
            return None
        passed = fit is not None and fit.maximum in PASSED_CHECKS
        limit = None if passed else limit_to_beat(dist, rows)
    # (without a verdict the best found is a peak only above the family's
    # limits, and no best one is known to be missing only if it is not)
    ran_off = fit is None or fit.maximum == "no finite maximum"
    if limit is not None and (
        fit is None or not limit.beaten_by(-float(fit._neg_ll))
    ):
        if not ran_off:
            return None
        nowhere, level = np.full(dist.k, np.nan), limit.log_likelihood
        return Windowed(nowhere, level, towards=limit.what)
    if fit is None or not (passed or fit.maximum == "unverified"):
        return None
    by = "" if fit.maximum_gap is None else theorem_of_fit(fit)
    there = existence(fit) if by else None
    there_is = ""
    if there is not None and there.exists:
        there_is = there.theorem or asked(fit).theorem
    return Windowed(
        np.asarray(fit.params, dtype=float),
        -float(fit._neg_ll),
        fit.maximum_gap,
        tuple(fit.other_peaks),
        passed,
        theorem=f"{_THEOREM}; {by}" if by else "",
        exists_theorem=f"{_THEOREM}; {there_is}" if there_is else "",
    )
