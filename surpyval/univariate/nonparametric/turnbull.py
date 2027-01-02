import functools
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.nonparametric.nonparametric_fitter import (
    NonParametricFitter,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fitted_anyway,
    no_maximum_refusal,
    reached,
    warn_no_maximum,
)
from surpyval.utils.validation import check_option
from surpyval.utils.weights import as_weighted

from ._npmle_proof import Rows, prove, settle, stationary
from ._other_bests import (
    MOST_AT_FIT,
    at_the_best,
    falls_apart,
    on_held_pieces,
    only_one,
)
from ._turnbull_npmle import (
    DOES_NOT_EXIST,
    EXISTS,
    NOT_UNIQUE,
    UNDETERMINED,
    npmle_existence,
)

# The unchecked forms: the EM's expected counts carry round-off (a
# fraction of an event where the risk set came out as 0).
from .fleming_harrington import _fleming_harrington as fh
from .kaplan_meier import _kaplan_meier as km
from .nelson_aalen import _nelson_aalen as na

# The estimators that can be applied to the Turnbull ladder. Checked up
# front (``check_turnbull_estimator``), so an unknown name fails with the
# options listed rather than later in the EM or the variance.
TURNBULL_ESTIMATORS: dict[str, Callable[..., npt.NDArray]] = {
    "Fleming-Harrington": fh,
    "Nelson-Aalen": na,
    "Kaplan-Meier": km,
}


def _weighted_fh(
    r: npt.NDArray, d: npt.NDArray, m: npt.NDArray
) -> npt.NDArray:
    """Fleming-Harrington on a weighted ladder: ``r`` and ``d`` the
    weighted numbers at risk and of deaths, ``m`` the (expected) number of
    units dying. Each of the ``m`` tied deaths is taken at the deaths' mean
    weight ``a = d / m`` (R's ``ctype = 2``, as the weighted
    ``FlemingHarrington`` does), so the increment ``sum_{l < m} a / (r - l
    a)`` is the unweighted one at ``r / a`` at risk and ``m`` deaths. It is
    therefore the same at any scale of the weights, and with ``w = 1`` it
    is the unweighted estimate."""
    with np.errstate(all="ignore"):
        a = np.where((d > 0) & (m > 0), d / m, 1.0)
        return fh(r / a, np.where(d > 0, m, 0.0))


def check_turnbull_estimator(estimator: str) -> None:
    """Raise a ``ValueError`` if ``estimator`` is not a Turnbull option."""
    check_option("turnbull_estimator", estimator, TURNBULL_ESTIMATORS)


# The algorithms that compute the estimate (#620): the self-consistency EM
# (the default), and Wellner and Zhan's (1997) hybrid of it with the
# iterative convex minorant, as R's ``Icens::EMICM`` and ``icenReg::ic_np``;
# "auto", the default, is the EM-ICM for untruncated data and the EM with
# truncation, which the EM-ICM does not fit.
TURNBULL_ALGORITHMS = ("auto", "EM", "EMICM")


def check_turnbull_algorithm(algorithm: str) -> None:
    """Raise a ``ValueError`` if ``algorithm`` is not a Turnbull option."""
    check_option("turnbull_algorithm", algorithm, TURNBULL_ALGORITHMS)


def resolve_turnbull_algorithm(algorithm: str, t: npt.ArrayLike) -> str:
    """The algorithm a Turnbull fit of data truncated by ``t`` runs:
    ``"auto"`` is the EM-ICM without truncation and the EM with it."""
    if algorithm != "auto":
        return algorithm
    return "EM" if np.isfinite(np.asarray(t)).any() else "EMICM"


#: The EM's iterations on truncated data before a proof of its answer, and
#: the search that comes with it, are tried.
_EM_SOON = 300


def _innermost(
    lo: npt.NDArray, hi: npt.NDArray, M: int
) -> npt.NDArray[np.bool_]:
    """Pieces inside Turnbull's innermost intervals.

    An innermost interval is a run of pieces ``[a, b]`` that starts at
    some observation's support start (``a`` is a ``lo``) and ends at some
    support end (``b`` is a ``hi``) with no other start in ``(a, b]`` and
    no other end in ``[a, b)``. Without truncation every other piece is
    dominated -- each support containing it also contains an innermost
    interval -- so the NPMLE puts no mass there (Turnbull 1976).
    """
    valid = lo <= hi
    is_lo = np.zeros(M, dtype=bool)
    is_lo[lo[valid]] = True
    is_hi = np.zeros(M, dtype=bool)
    is_hi[hi[valid]] = True
    idx = np.arange(M)
    # The latest start at or before each piece, and the latest end
    # strictly before it (-1 where there is none).
    last_lo = np.maximum.accumulate(np.where(is_lo, idx, -1))
    last_hi = np.maximum.accumulate(np.where(is_hi, idx, -1))
    prev_hi = np.concatenate([[-1], last_hi[:-1]])
    ends = is_hi & (last_lo >= 0) & (prev_hi < last_lo)
    mark = np.zeros(M + 1)
    np.add.at(mark, last_lo[ends], 1.0)
    np.add.at(mark, idx[ends] + 1, -1.0)
    return np.cumsum(mark[:M]) > 0


def innermost_pieces(
    lo: npt.NDArray, hi: npt.NDArray, M: int
) -> npt.NDArray[np.bool_]:
    """The pieces inside Turnbull's innermost intervals of the supports
    ``[lo, hi]`` (piece indices, as :func:`turnbull_pieces` returns
    them), for estimates that find them for a subset of the rows
    (``CompetingRisks`` with interval-censored rows, one cause at a
    time)."""
    return _innermost(lo, hi, M)


def _coverage(a: npt.NDArray, b: npt.NDArray, M: int) -> npt.NDArray:
    """How many of the index ranges ``[a, b]`` contain each piece."""
    count = np.zeros(M + 1)
    np.add.at(count, a, 1.0)
    np.add.at(count, np.minimum(b + 1, M), -1.0)
    return np.cumsum(count[:M])


def _bounds(x: npt.NDArray, c: npt.NDArray, t: npt.NDArray) -> npt.NDArray:
    """The sorted Turnbull bounds, with every exact time in twice.

    All unique bounding points, and the times at which there was an
    observation again, since the failure occurs in a 0 bound e.g. in the
    [1, 1] "interval".
    """
    bounds = np.unique(np.concatenate([np.unique(x), np.unique(t)]))
    exact_times = np.unique(x[c == 0])
    return np.sort(np.concatenate([bounds, exact_times]))


def _censoring_supports(
    bounds: npt.NDArray,
    xl: npt.NDArray,
    xr: npt.NDArray,
    exact_times: npt.NDArray,
) -> tuple[npt.NDArray, ...]:
    """``(lo, hi, exact, right, interval)``: each row's support and kind.

    Each observation's support is the contiguous index range [lo, hi] of
    the pieces its event may lie in. Index j is the piece
    ``(bounds[j], bounds[j+1]]``; an exactly observed time appears twice
    in ``bounds``, and the piece between its two copies is the zero-width
    "interval" that holds the event at that time.

    - an exactly observed event lies in the zero-width piece at the first
      copy of its (duplicated) time;
    - a right-censored event (T > xl) may lie in any piece after the
      censoring time, starting with ``(xl, next bound]``: the piece at
      the *last* copy of xl, as for an interval's lower end below. No mass
      belongs there for exact and right-censored data, but an interval
      ending after xl can need it: one failure in (1, 2] and one unit
      censored at 1.5 have a likelihood of 1, and of 0.375 if the search
      starts at the first bound after xl (#368);
    - an interval-censored event (including left censored, whose interval
      is (-inf, xr]) may lie in any piece in (xl, xr]: the zero-width
      exact interval at xl is excluded when xl is also an exactly
      observed time (the event is known to be after xl), and the one at
      xr is *included* -- the standard (l, r] convention (Turnbull 1976),
      under which an interval whose right endpoint coincides with an
      exact event time may have failed at that time (#272).
    """
    M = bounds.size
    N = xl.size
    exact = xl == xr
    right = ~exact & np.isinf(xr)
    interval = ~exact & ~right

    lo = np.empty(N, dtype=np.int64)
    hi = np.empty(N, dtype=np.int64)
    lo[exact] = np.searchsorted(bounds, xl[exact], side="left")
    hi[exact] = lo[exact]
    lo[right] = np.searchsorted(bounds, xl[right], side="right") - 1
    hi[right] = M - 1
    lo[interval] = np.searchsorted(
        bounds, xl[interval], side="left"
    ) + np.isin(xl[interval], exact_times)
    hi[interval] = (
        np.searchsorted(bounds, xr[interval], side="left")
        - 1
        + np.isin(xr[interval], exact_times)
    )
    return lo, hi, exact, right, interval


def _truncation_windows(
    bounds: npt.NDArray,
    tl: npt.NDArray,
    tr: npt.NDArray,
    exact_times: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(w_lo, w_hi)``: each row's truncation window as an index range.

    The window is the bound points at which an event was observable --
    strictly after its left truncation time and at or before its right
    truncation time.

    Index j stands for the half-open interval ``(bounds[j], bounds[j+1]]``,
    so an event placed there is already strictly after ``bounds[j]``. The
    first admissible index is thus the *last* bound equal to ``tl``: that
    interval is ``(tl, next]``, which respects the strict (entry, exit]
    convention, while the interval starting one index earlier is the
    zero-width ``(tl, tl]`` that an exact event time duplicated into
    ``bounds`` creates -- an event at exactly the entry time, which the
    convention excludes (#260).

    ``side="right" - 1`` lands there exactly, because every finite
    truncation time is itself in ``bounds``. Neither endpoint of the
    search alone will do: ``side="left"`` keeps the zero-width interval
    and readmits an event at the entry time, while ``side="right"``
    discards ``(tl, next]`` as well, one interval too many.

    That interval matters for left censoring under truncation. A
    left-censored event lies in ``(-inf, xr]``, which under an entry at
    ``tl`` is the single interval ``(tl, xr]`` -- often the only one such
    a row has. Without it the row's support is empty, so a *vacuous*
    entry time, one below every observation and excluding nobody, would
    turn a working fit into a raise or drive the EM to the degenerate
    all-zero end of the ladder (#308).

    The window's last piece is the one ending at ``tr`` (an event at
    exactly ``tr`` is observable), found as an interval's upper end is.
    ``side="right" - 1`` would land on the piece *starting* at ``tr``, one
    past the truncation time, and a row would pay, in its denominator,
    for mass it could not have seen: one failure at 1 observable only up
    to 2, one at 1 untruncated and one in (1.5, 3] have a likelihood of
    0.25, and of 0.18 with that extra piece (#368).
    """
    M = bounds.size
    w_lo = np.where(
        np.isfinite(tl),
        np.maximum(np.searchsorted(bounds, tl, side="right") - 1, 0),
        0,
    )
    w_hi = np.where(
        np.isfinite(tr),
        np.searchsorted(bounds, tr, side="left")
        - 1
        + np.isin(tr, exact_times),
        M - 1,
    )
    return w_lo, w_hi


def _intersect_windows(
    lo: npt.NDArray, hi: npt.NDArray, w_lo: npt.NDArray, w_hi: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The supports cut down to the truncation windows.

    An observation's event provably lies inside its own truncation window
    (it was observed), so its support is the *intersection* of its
    censoring support with the window. Without this, mass from
    left-censored or entry-spanning interval observations is
    redistributed below the entry time -- where the event cannot be --
    and the EM can wander to the degenerate all-zero fixed point on
    perfectly valid data (#273).
    """
    lo = np.maximum(lo, w_lo)
    hi = np.minimum(hi, w_hi)
    if (lo > hi).any():
        raise ValueError(
            "An observation's censoring interval does not intersect "
            "its own truncation window, so it has zero probability of "
            "being observed as recorded; check the x, c and t inputs."
        )
    return lo, hi


def _exploitable(
    lo: npt.NDArray,
    hi: npt.NDArray,
    w_lo: npt.NDArray,
    w_hi: npt.NDArray,
    M: int,
) -> npt.NDArray[np.bool_]:
    """Pieces where extra mass never lowers the likelihood.

    Every contribution is a ratio, P(support) / P(window). Raising one
    interval's mass lifts the numerator and the denominator of every
    observation whose support contains it -- a gain wherever the support
    is smaller than the window -- and only the denominator of one whose
    window contains it but whose support does not: the only cost. An
    interval that no observation pays for in that way, but that some
    observation gains from, is reported with the share of the fitted
    mass on it as ``exploitable_mass``.

    It is a diagnostic, not the verdict. Such an interval makes the
    NPMLE fail to exist only if the gain is forced at every admissible
    fit (see ``_turnbull_npmle``), and the share depends on how far the
    EM got: over 240 simulated left-truncated samples whose NPMLE does
    not exist it ranged from 0.11 to 0.99 at the default ``max_iter``.
    The warnings follow ``npmle`` instead.

    The supports are already inside the windows, so an interval with as
    many windows as supports over it is paid for by no one.
    """
    unpaid = _coverage(w_lo, w_hi, M) == _coverage(lo, hi, M)
    gains = (lo > w_lo) | (hi < w_hi)
    return unpaid & (_coverage(lo[gains], hi[gains], M) > 0)


def turnbull_pieces(
    xl: npt.NDArray,
    xr: npt.NDArray,
    c: npt.NDArray,
    tl: npt.NDArray,
    n: npt.NDArray,
) -> tuple[
    npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, str
]:
    """The Turnbull pieces of rows ``(xl, xr]`` (``xl == xr`` exact,
    ``xr = inf`` right censored, ``xl = -inf`` left censored) with entry
    times ``tl`` (``-inf`` for none), for the estimates that put mass on
    them (``IntervalCoxPH``).

    Returns ``(bounds, lo, hi, w_lo, keep, verdict)``: the sorted bounds
    (piece ``j`` is ``(bounds[j], bounds[j + 1]]``; each exact time in
    twice), each row's support ``[lo, hi]`` (inside its window) and window
    start ``w_lo`` as piece indices, the pieces that can carry mass (the
    innermost intervals without truncation, every piece some support
    covers with it) and whether the truncated likelihood has a maximum
    (``npmle_existence``; ``"exists"`` without truncation).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric.turnbull import (
    ...     turnbull_pieces,
    ... )
    >>> xl, xr = np.array([1.0, 2.0, 4.0]), np.array([3.0, 5.0, 4.0])
    >>> c, tl = np.array([2, 2, 0]), np.full(3, -np.inf)
    >>> bounds, lo, hi, w_lo, keep, verdict = turnbull_pieces(
    ...     xl, xr, c, tl, np.ones(3)
    ... )
    >>> bounds[keep].tolist(), verdict
    ([2.0, 4.0], 'exists')
    """
    ends = np.concatenate([xl, xr, tl, [-np.inf, np.inf]])
    exact_times = np.unique(xl[c == 0])
    bounds = np.sort(np.concatenate([np.unique(ends), exact_times]))
    M = bounds.size
    lo, hi, _, _, _ = _censoring_supports(bounds, xl, xr, exact_times)
    if np.isfinite(tl).any():
        w_lo, w_hi = _truncation_windows(
            bounds, tl, np.full(tl.shape, np.inf), exact_times
        )
        lo, hi = _intersect_windows(lo, hi, w_lo, w_hi)
        keep = _coverage(lo, hi, M) > 0
        verdict = npmle_existence(lo, hi, w_lo, w_hi, n, M)[0]
    else:
        w_lo = np.zeros(lo.size, dtype=np.int64)
        keep = _innermost(lo, hi, M)
        verdict = EXISTS
    return bounds, lo, hi, w_lo, keep, verdict


def windowed_pieces(
    xl: npt.NDArray,
    xr: npt.NDArray,
    tl: npt.NDArray,
    tr: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """The Turnbull pieces of rows ``(xl, xr]`` (``xl == xr`` exact, ``xr
    = inf`` right censored, ``xl = -inf`` left censored) with windows
    ``(tl, tr]`` (``-inf`` / ``inf`` for none), for the estimates that
    take right truncation too (``CoxPH``'s full-likelihood route).

    Returns ``(bounds, lo, hi, w_lo, w_hi)``: the sorted bounds (piece
    ``j`` is ``(bounds[j], bounds[j + 1]]``; each exact time in twice),
    each row's support ``[lo, hi]`` cut down to its window, and its window
    ``[w_lo, w_hi]``, as piece indices.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric.turnbull import (
    ...     windowed_pieces,
    ... )
    >>> xl, xr = np.array([1.0, 2.0]), np.array([3.0, 2.0])
    >>> tl, tr = np.array([0.5, -np.inf]), np.array([4.0, np.inf])
    >>> bounds, lo, hi, w_lo, w_hi = windowed_pieces(xl, xr, tl, tr)
    >>> bounds[lo].tolist(), bounds[hi + 1].tolist()
    ([1.0, 2.0], [3.0, 2.0])
    """
    c = np.where(xl == xr, 0, 2)
    ends = np.concatenate([xl, xr, tl, tr, [-np.inf, np.inf]])
    exact_times = np.unique(xl[c == 0])
    bounds = np.sort(np.concatenate([np.unique(ends), exact_times]))
    M = bounds.size
    lo, hi, _, _, _ = _censoring_supports(bounds, xl, xr, exact_times)
    w_lo = np.zeros(xl.size, dtype=np.int64)
    w_hi = np.full(xl.size, M - 1, dtype=np.int64)
    if np.isfinite(tl).any() or np.isfinite(tr).any():
        w_lo, w_hi = _truncation_windows(bounds, tl, tr, exact_times)
        lo, hi = _intersect_windows(lo, hi, w_lo, w_hi)
    return bounds, lo, hi, w_lo, w_hi


def only_best(
    data: "dict[str, Any]", x: npt.NDArray, R: npt.NDArray, most: float
) -> "tuple[bool | None, bool]":
    """Whether a best curve ``R`` of ``data`` at the ladder ``x`` is the only
    one, but for where in an interval the failures lie; ``None`` where it is
    not known, or takes more than ``most`` to tell (``_other_bests``). And
    whether the fit had to be looked at to tell (:func:`at_the_best`)."""
    x_, c = np.asarray(data["x"], dtype=float), np.asarray(data["c"])
    n, t = np.asarray(data["n"], dtype=float), np.asarray(data["t"])
    read = _read(x_, c, t)
    if np.isfinite(t).any():
        npmle = _verdict(read, n, most)[0]
        kept = _telling(read, _windows_differ(read))
        if npmle == UNDETERMINED and np.all(
            _window_chances(read, R)[~kept] > _LEFT_BEFORE
        ):
            # As the fit does: the rows that say something tell. (Another best
            # curve of theirs that is near enough to this one gives every
            # window a chance too, and the rows left out a chance of 1.)
            npmle = _verdict(_read(x_[kept], c[kept], t[kept]), n[kept], most)[
                0
            ]
        if npmle == NOT_UNIQUE:
            return False, False
    ends = (read.lo, read.hi, read.w_lo, read.w_hi)
    if only_one(on_held_pieces(*ends, n, read.bounds.size), most):
        return True, False
    masses = fitted_masses(data, x, R)
    if masses is None:
        return None, True
    lo, hi, w_lo, w_hi, units, p = masses
    ridge = at_the_best(Rows(lo, hi, w_lo, w_hi, units, len(p)), p)
    if ridge.verdict == NOT_UNIQUE:
        return False, True
    # (with windows closed on both sides another peak can be as high)
    return (True if ridge.alone else None), True


def fitted_masses(
    data: "dict[str, Any]",
    x: npt.NDArray,
    R: npt.NDArray,
    every: bool = False,
) -> "tuple[npt.NDArray, ...] | None":
    """The rows of a truncated ``Turnbull`` fit to ``data`` as pieces, but
    for those that say nothing (:func:`_telling`; with ``every``, all rows),
    their counts, and the masses of its curve ``R`` at the ladder ``x``:
    ``(lo, hi, w_lo, w_hi, n, p)``, as :func:`turnbull` has them. ``None``
    where the curve gives the window of a row left out no chance."""
    read, n, p = _as_pieces(data, x, R)
    kept = _telling(read, _windows_differ(read))
    if np.any(_window_chances(read, R)[~kept] <= _LEFT_BEFORE):
        return None
    if every:
        kept[:] = True
    rows = (read.lo, read.hi, read.w_lo, read.w_hi, n)
    return (*(row[kept] for row in rows), p)


def _as_pieces(
    data: "dict[str, Any]", x: npt.NDArray, R: npt.NDArray
) -> "tuple[_Read, npt.NDArray, npt.NDArray]":
    """The rows of ``data`` as pieces, their counts (with weights, the weighted
    ones), and the masses of the curve ``R`` at the ladder ``x``."""
    x_, c = np.asarray(data["x"], dtype=float), np.asarray(data["c"])
    n, t = np.asarray(data["n"], dtype=float), np.asarray(data["t"])
    if data.get("w") is not None:
        w = np.broadcast_to(np.asarray(data["w"], dtype=float), n.shape)
        n = n * (w * (n.sum() / np.sum(n * w)))
    read = _read(x_, c, t)
    p = np.zeros(read.bounds.size)
    after = np.concatenate([[1.0], R])
    p[: len(R)] = np.maximum(-np.diff(after), 0.0)
    # (what is left lies after the last time of the ladder)
    p[len(x)] = max(float(after[-1]), 0.0)
    return read, n, p


def piece_coverage(lo: npt.NDArray, hi: npt.NDArray, M: int) -> npt.NDArray:
    """How many of the index ranges ``[lo, hi]`` contain each of ``M``
    pieces.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric.turnbull import (
    ...     piece_coverage,
    ... )
    >>> piece_coverage(np.array([0, 1]), np.array([1, 2]), 4).tolist()
    [1.0, 2.0, 1.0, 0.0]
    """
    return _coverage(lo, hi, M)


def _initial_mass(
    lo: npt.NDArray,
    hi: npt.NDArray,
    M: int,
    identifiable: npt.NDArray[np.bool_],
    any_truncated: "bool | np.bool_",
    interval: npt.NDArray[np.bool_],
    tr: npt.NDArray,
    estimator: str,
) -> npt.NDArray:
    """The EM's starting probability mass on the pieces."""
    if any_truncated and identifiable.any():
        start = identifiable
        if not interval.any() and not np.isfinite(tr).any():
            # Exact and right-censored data with delayed entry: the
            # Kaplan-Meier with delayed entry is an NPMLE, and it puts
            # mass only on the innermost intervals (the failure times,
            # and the tail after the last censoring). Starting there keeps
            # the EM on it where the data leave the NPMLE free: a unit
            # censored before the next one enters may have failed anywhere
            # in between, and nothing fixes how much probability lies
            # there (``npmle`` is "not unique"). From the identifiable
            # start the EM would keep a share of that free mass there, and
            # the fit would drop where the Kaplan-Meier does not. Not done
            # with interval or left censoring, or right truncation: there
            # the NPMLE can need mass off the innermost intervals.
            inner = _innermost(lo, hi, M) & identifiable
            if inner.any():
                start = inner
        return start / start.sum()
    # Without truncation the NPMLE has no mass off the innermost
    # intervals, but the self-consistency EM only drains the mass it
    # starts with there sublinearly: a residue of ~1e-8 expected failures
    # would stay on such pieces, leaving the estimate at 1 - 1e-9 and its
    # log(-log) bounds at [0, 1]. Starting on the innermost intervals
    # keeps that mass exactly zero (p = 0 stays 0 under the update) and
    # converges in fewer iterations. Only for the Kaplan-Meier update,
    # which is the NPMLE: the Nelson-Aalen and Fleming-Harrington
    # iterations are not likelihood steps and do settle with real mass on
    # those pieces. Under truncation the dominance argument fails (moving
    # mass changes each window's probability), so the identifiable start
    # above is kept.
    support = _innermost(lo, hi, M)
    if any_truncated or estimator != "Kaplan-Meier" or not support.any():
        support = np.ones(M, dtype=bool)
    return support / support.sum()


class _Ranges(NamedTuple):
    """The index ranges the E-step sums over.

    ``lo``/``hi`` are every row's support and ``n`` its count;
    ``w_lo``/``w_hi`` and ``n_truncated`` are the windows and counts of
    the truncated rows only (empty without truncation).
    """

    lo: npt.NDArray
    hi: npt.NDArray
    n: npt.NDArray
    w_lo: npt.NDArray
    w_hi: npt.NDArray
    n_truncated: npt.NDArray


def _expected_events(
    p: npt.NDArray,
    ranges: _Ranges,
    identifiable: npt.NDArray[np.bool_],
    any_truncated: "bool | np.bool_",
) -> npt.NDArray:
    """The E-step: the expected number of events in each piece."""
    lo, hi, n = ranges.lo, ranges.hi, ranges.n
    M = p.size
    # Prefix sums of p turn every range sum into two lookups.
    cumulative = np.concatenate([[0.0], np.cumsum(p)])

    # E-step, observed events: each observation distributes its n
    # events over its support in proportion to p, i.e. it adds
    # n * p_j / P(support) to every interval j in [lo, hi]. Summing
    # the weights n / P(support) over observations via a difference
    # array gives all M totals in one cumsum.
    support_p = cumulative[hi + 1] - cumulative[lo]
    # A row whose support carries no mass (or is empty) contributes
    # nothing, rather than propagating inf/nan through the totals.
    weight = np.where(support_p > 0, n / support_p, 0.0)
    delta = np.zeros(M + 1)
    np.add.at(delta, lo, weight)
    np.add.at(delta, hi + 1, -weight)
    d_observed = p * np.cumsum(delta[:M])

    # E-step, ghosts: a truncated observation was only observable
    # because its event fell inside its window, so for every one seen,
    # unseen "ghost" events fell outside it at rate p_j / P(window).
    # Add n / P(window) everywhere, subtract it back over the window.
    # A scalar in the untruncated branch, where it broadcasts over
    # the per-interval counts without allocating an array of zeros.
    d_ghosts: npt.NDArray | float
    if any_truncated:
        w_lo, w_hi = ranges.w_lo, ranges.w_hi
        window_p = cumulative[w_hi + 1] - cumulative[w_lo]
        ghost_weight = np.where(
            window_p > 0, ranges.n_truncated / window_p, 0.0
        )
        delta = np.zeros(M + 1)
        delta[0] = ghost_weight.sum()
        np.add.at(delta, w_lo, -ghost_weight)
        np.add.at(delta, w_hi + 1, ghost_weight)
        d_ghosts = p * np.cumsum(delta[:M])
    else:
        d_ghosts = 0.0

    # Deaths/Failures/Events
    d = d_ghosts + d_observed
    if any_truncated:
        # Confine the expected counts to the identifiable region.
        d = np.where(identifiable, d, 0.0)
    return d


class _EMResult(NamedTuple):
    """Where the EM stopped: the mass, the ladder and how it ended."""

    p: npt.NDArray
    r: npt.NDArray
    d: npt.NDArray
    iters: int
    converged: bool
    degenerate: bool


def _em(
    p: npt.NDArray,
    ranges: _Ranges,
    identifiable: npt.NDArray[np.bool_],
    any_truncated: "bool | np.bool_",
    estimator: str,
    tol: float,
    max_iter: int,
    units: "_Ranges | None" = None,
) -> _EMResult:
    """The self-consistency EM, from the starting mass ``p``. With
    weights, ``ranges`` carries the weighted counts and ``units`` the
    units' own (for the Fleming-Harrington update's tied deaths)."""
    func = TURNBULL_ESTIMATORS[estimator]
    converged = False
    degenerate = False
    M = p.size
    r = np.zeros(M)
    d = np.zeros(M)
    iters = 0
    for iters in range(1, max_iter + 1):
        d = _expected_events(p, ranges, identifiable, any_truncated)
        # total observed and unobserved failures.
        total_events = d.sum()
        # Risk set, i.e the number of items at risk at immediately before x
        r = total_events - d.cumsum() + d
        # Under truncation, iterate with the Kaplan-Meier self-consistency
        # update (``p`` ∝ ``d``), the canonical Turnbull M-step. The
        # requested hazard-form estimator (Fleming-Harrington /
        # Nelson-Aalen) sets ``R = exp(-H)``, which does *not* satisfy
        # ``p`` ∝ ``d`` -- iterating with it would bias every step and
        # leave truncated fits reporting tol-level non-convergence (issue
        # #203), so there it is applied only to the converged ladder.
        # Untruncated fits iterate with the requested estimator.
        if any_truncated:
            R = km(r, d)
        elif units is not None and estimator == "Fleming-Harrington":
            m = _expected_events(p, units, identifiable, False)
            R = _weighted_fh(r, d, m)
        else:
            R = func(r, d)
        # Calculate the probability mass in each interval
        p_new = np.abs(np.diff(np.hstack([[1], R])))
        # A non-finite update, or (under truncation) a total collapse of
        # mass, is a degenerate fixed point -- not convergence.
        if not np.all(np.isfinite(p_new)) or (
            any_truncated and p_new.sum() <= 0
        ):
            degenerate = True
            break
        if any_truncated:
            p_new = p_new / p_new.sum()
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            converged = True
            break
        p = p_new
    return _EMResult(p, r, d, iters, converged, degenerate)


class _Cliques:
    """The untruncated likelihood on the innermost intervals ("cliques"),
    in the cumulative masses ``F`` the ICM step works with.

    Without truncation the NPMLE puts its mass on the innermost intervals
    only (Turnbull 1976), and every row's support holds each of them
    whole or not at all, so row ``i``'s probability is ``F[hi_i] -
    F[lo_i - 1]`` in clique indices. The mass inside a clique spanning
    several pieces is not identified; it is split over them evenly, as
    the EM's start splits it and every EM step keeps it.
    """

    def __init__(
        self, lo: npt.NDArray, hi: npt.NDArray, n: npt.NDArray, M: int
    ) -> None:
        pieces = np.flatnonzero(_innermost(lo, hi, M))
        # A clique starts at a piece where some support starts
        starts = np.zeros(M, dtype=bool)
        starts[lo] = True
        clique = np.cumsum(starts[pieces]) - 1
        self.pieces, self.clique, self.M = pieces, clique, M
        self.K = int(clique[-1]) + 1
        self.lo = clique[np.searchsorted(pieces, lo, side="left")]
        self.hi = clique[np.searchsorted(pieces, hi, side="right") - 1]
        self.n = np.asarray(n, dtype=float)
        self.N = float(self.n.sum())

    def masses(self, F: npt.NDArray) -> npt.NDArray:
        """Each row's probability."""
        F0 = np.concatenate([[0.0], F])
        return F0[self.hi + 1] - F0[self.lo]

    def loglik(self, S: npt.NDArray) -> float:
        return float(np.sum(self.n * np.log(S))) if np.all(S > 0) else -np.inf

    def gradient(self, S: npt.NDArray) -> npt.NDArray:
        """``D_k``, the log-likelihood's derivative in clique ``k``'s mass:
        the sum of ``n_i / S_i`` over the rows whose support holds it."""
        w = self.n / S
        delta = np.zeros(self.K + 1)
        np.add.at(delta, self.lo, w)
        np.add.at(delta, self.hi + 1, -w)
        return np.cumsum(delta[: self.K])

    def icm_step(
        self, F: npt.NDArray, S: npt.NDArray, ll: float
    ) -> tuple[npt.NDArray, npt.NDArray, float]:
        """One iterative convex minorant step (Groeneboom and Wellner
        1992; Jongbloed 1998): the Newton step of each ``F_k`` alone,
        made monotone by weighted isotonic regression (weights the
        log-likelihood's curvature in each ``F_k``) and kept in [0, 1],
        then halved until the likelihood does not fall."""
        from scipy.optimize import isotonic_regression

        w1 = self.n / S
        w2 = w1 / S
        g = np.zeros(self.K)
        h = np.zeros(self.K)
        before = self.lo - 1
        has = before >= 0
        np.add.at(g, self.hi, w1)
        np.add.at(h, self.hi, w2)
        np.add.at(g, before[has], -w1[has])
        np.add.at(h, before[has], w2[has])
        # F of the last clique is 1; every other ends where a support
        # does, so its curvature is positive
        free = F[:-1]
        target = isotonic_regression(free + g[:-1] / h[:-1], weights=h[:-1]).x
        step = np.clip(target, 0.0, 1.0) - free
        alpha = 1.0
        for _ in range(40):
            F_new = np.append(free + alpha * step, 1.0)
            S_new = self.masses(F_new)
            ll_new = self.loglik(S_new)
            if ll_new >= ll:
                return F_new, S_new, ll_new
            alpha /= 2.0
        return F, S, ll

    def on_pieces(self, F: npt.NDArray) -> npt.NDArray:
        """The mass on the ``M`` pieces, each clique's split evenly."""
        mass = np.diff(np.concatenate([[0.0], F]))
        size = np.bincount(self.clique, minlength=self.K)
        p = np.zeros(self.M)
        p[self.pieces] = (mass / size)[self.clique]
        return p


def _emicm(
    ranges: _Ranges,
    M: int,
    identifiable: npt.NDArray[np.bool_],
    tol: float,
    max_iter: int,
) -> _EMResult:
    """The NPMLE of untruncated data by Wellner and Zhan's (1997) EM-ICM,
    as R's ``Icens::EMICM`` and ``icenReg::ic_np``: each iteration is an
    EM (self-consistency) step followed by an ICM step (``_Cliques``).

    It stops when the Karush-Kuhn-Tucker conditions of the maximum hold
    to ``tol`` (Gentleman and Geyer 1994): with ``D_k`` the derivative of
    the log-likelihood in the mass of innermost interval ``k`` and ``N``
    the number of units, ``D_k <= N`` everywhere (with equality where
    there is mass), so ``kkt = max_k D_k / N - 1`` is 0 at the NPMLE and
    positive elsewhere; and since the log-likelihood is concave, it is at
    most ``N kkt`` below its maximum. The EM's own stop -- the largest
    change of a mass in one step below ``tol`` -- says how slowly it
    moves, not how far it is from the maximum (#620).
    """
    cl = _Cliques(ranges.lo, ranges.hi, ranges.n, M)
    F = np.arange(1, cl.K + 1) / cl.K
    S = cl.masses(F)
    ll = cl.loglik(S)
    converged = False
    iters = 0
    for iters in range(1, max_iter + 1):
        # EM step: each clique's mass times D_k / N (the masses still sum
        # to 1, up to round-off, which the last F absorbs)
        p = np.diff(np.concatenate([[0.0], F])) * cl.gradient(S) / cl.N
        F = np.minimum(np.cumsum(p), 1.0)
        F[-1] = 1.0
        S = cl.masses(F)
        ll = cl.loglik(S)
        if cl.K > 1:
            F, S, ll = cl.icm_step(F, S, ll)
        if cl.gradient(S).max() / cl.N - 1.0 < tol:
            converged = True
            break
    p = cl.on_pieces(F)
    d = _expected_events(p, ranges, identifiable, False)
    r = d.sum() - d.cumsum() + d
    return _EMResult(p, r, d, iters, converged, False)


def _certain(p: npt.NDArray, lo: npt.NDArray, hi: npt.NDArray) -> bool:
    """Whether every row holds all of the mass ``p``: then each has a chance
    of 1, which no other curve can better. So with one age of failure, at
    which a Kaplan-Meier falls from 1 to 0 at once: it has not collapsed."""
    up_to = np.concatenate([[0.0], np.cumsum(p)])
    return bool(np.all(up_to[hi + 1] - up_to[lo] >= 1.0 - 1e-8))


def _collapsed(
    R: npt.NDArray,
    k: int,
    bounds: npt.NDArray,
    tl: npt.NDArray,
    any_truncated: "bool | np.bool_",
) -> bool:
    """Whether the reported survival has entirely collapsed.

    A converged fit whose survival has entirely collapsed (all mass forced
    to the boundary, so S(x) ~ 0 across the whole observed range) is the
    non-identifiable degenerate state, not a real estimate.
    """
    reported = R[:k]
    if any_truncated:
        # Only inspect the identifiable region: positions before the
        # earliest entry time are pinned at 1.0 and would mask every
        # partial collapse from the detector (#260).
        min_tl = (
            np.min(tl[np.isfinite(tl)]) if np.isfinite(tl).any() else -np.inf
        )
        # (``R[j]`` is reported at the end of its piece, ``bounds[j + 1]``)
        idx0 = int(np.searchsorted(bounds[1 : k + 1], min_tl, side="right"))
        inspect = reported[idx0:] if idx0 < reported.shape[0] else reported
    else:
        inspect = reported
    return bool(
        not np.all(np.isfinite(reported))
        or (any_truncated and inspect.size > 0 and np.nanmax(inspect) < 1e-8)
    )


class _Reached(NamedTuple):
    """What a fit says of its maximum, and the search's answer, or the
    better one that the proof led to."""

    em: _EMResult
    state: str
    gap: "float | None"


def _at_the_maximum(
    em: _EMResult,
    ranges: _Ranges,
    windows: tuple[npt.NDArray, npt.NDArray],
    identifiable: npt.NDArray[np.bool_],
    any_truncated: "bool | np.bool_",
    move: bool,
    exists: bool,
) -> _Reached:
    """The proof (``_npmle_proof``) that the search's answer is the most
    likely distribution, for data whose likelihood is known to have a maximum
    (``exists``; it is then only as high as any, to within the gap, if not,
    and not said to be proven). The masses
    it is of are those reported, each piece's share of the expected events.
    With ``move`` an answer that stops short is taken on to the maximum."""
    total = float(em.d.sum())
    if em.degenerate or not total > 0:
        return _Reached(em, "unverified", None)
    rows = (ranges.lo, ranges.hi, *windows, ranges.n)
    answer = prove(*rows, em.d / total, move=move)
    if answer.moved:
        # (at the maximum each piece's share of the expected events is its
        # mass, so the masses that are proven are the ones reported)
        p = answer.p / answer.p.sum()
        d = p * _expected_events(p, ranges, identifiable, any_truncated).sum()
        em = em._replace(p=p, r=d.sum() - d.cumsum() + d, d=d)
    near = answer.gap is not None and answer.gap <= PROVEN_WITHIN
    if near and exists:
        return _Reached(
            em._replace(converged=True), reached(True, True), answer.gap
        )
    passed = (
        (near or answer.gap is None)
        and em.converged
        and stationary(*rows, em.d / em.d.sum())
    )
    return _Reached(em, reached(passed), None)


def _npmle_time(
    bounds: npt.NDArray, npmle_piece: int, npmle_reason: str
) -> float:
    """The time the NPMLE verdict rests on, or NaN.

    The end of the gap's piece under left truncation (the data do not
    link the probability before and after it), the start under right
    truncation (the mirror image).
    """
    if npmle_piece < 0:
        return np.nan
    end = npmle_piece + (0 if npmle_reason == "right" else 1)
    # The last piece has no bound after it: it ends at infinity.
    return bounds[end] if end < bounds.size else np.inf


def _no_npmle_cause(npmle_reason: str) -> str:
    """What typically makes the NPMLE fail to exist, by its reason."""
    if npmle_reason == "right":
        return (
            "It typically comes from early failures observable only up "
            "to times below the later failures (right truncation), so "
            "nothing links the two; overlapping observation windows "
            "remove it."
        )
    if npmle_reason == "left":
        return (
            "It typically comes from a left- or interval-censored "
            "observation (or an early failure) below the other "
            "observations' entry times; entering every unit at a common "
            "time removes it."
        )
    return (
        "It comes from truncation windows that link the "
        "observations in one direction only: some could have seen "
        "the others' failures, but not the reverse."
    )


def _keeps_rising(at: float, npmle_reason: str) -> str:
    """Why there is no best curve: ``it``, the likelihood, has no top."""
    where = f" at t = {at:.4g}" if np.isfinite(at) else ""
    goes = {
        "left": f"the curve falls to 0{where}, before some units entered",
        "right": f"the curve stays at 1 up to t = {at:.4g}, past the end of "
        "some units' windows",
    }.get(npmle_reason, "the curve gives some units' windows no chance")
    return f"keeps rising as {goes}"


def _refusal(
    read: "_Read", n: npt.NDArray, at: float, npmle_reason: str
) -> str:
    """The refusal of data for which there is no best curve. Where that is for
    rows that fill their window, which say nothing beside the others, the curve
    of the others is there to be had."""
    kept = _telling(read, _windows_differ(read))
    if not kept.all():
        rows = Rows(
            read.lo, read.hi, read.w_lo, read.w_hi, n, read.bounds.size
        ).take(kept)
        told = npmle_existence(*rows)[0]
        if told != DOES_NOT_EXIST:
            known = _known_of(read, n, ~kept)[0]
            return no_maximum_refusal(
                "Turnbull",
                f"{' and '.join(known)}. The other units say nothing of how "
                "large the chance of that is, and the likelihood keeps rising "
                "as it goes to 0, so Turnbull's estimate does not exist",
                "Leave those units out for the curve of the others, or fit a "
                "distribution: Weibull.fit(..., how='MLE'), say",
            )
    return no_maximum_refusal(
        "Turnbull",
        f"it {_keeps_rising(at, npmle_reason)}, so Turnbull's estimate does "
        "not exist",
        _no_npmle_cause(npmle_reason)
        + " Or fit a distribution, which needs no such curve: "
        "Weibull.fit(..., how='MLE'), say",
    )


def _at_times(times: "tuple[float, ...]") -> str:
    """The ``times`` in words, a few of them."""
    few = [f"{t:.4g}" for t in times[:5]]
    if len(times) > 5:
        return ", ".join(few) + f" and {len(times) - 5} more times"
    return " and ".join(filter(None, [", ".join(few[:-1]), few[-1]]))


def _not_settled(npmle_reason: str, free: "tuple[float, ...]") -> str:
    """Why it is not settled whether the curve is the best, or the only best
    one, by the reason."""
    return {
        "ridge stopped": "there is a best curve, but the search for others as "
        "likely did not come to an end",
        "ridge many": "the survival at t = "
        + (_at_times(free) if free else "some times")
        + " can be changed without making the data less likely, and whether "
        "some other curve makes them more likely is not known",
        "ridge level": "there is a best curve, but near this one the "
        "likelihood is next to level, and whether another is exactly as "
        "likely is not known",
        "ridge size": "there is a best curve, but the sample has too many "
        "different intervals and windows to look for others as likely (ages "
        "on a coarser grid make them fewer)",
    }.get(
        npmle_reason,
        "with units truncated on both sides, some of them censored, the "
        "data's structure does not guarantee that there is a best curve: the "
        "likelihood may only near its highest value as the chance of some "
        "units' windows goes to 0",
    )


def _not_unique_reason(
    npmle_reason: str, at: float, free: "tuple[float, ...]" = ()
) -> str:
    """Why the NPMLE is not unique, by its reason."""
    if npmle_reason.startswith("ridge"):
        return (
            "the data fix only how some parts of the curve compare, and the "
            f"survival at t = {_at_times(free)} can be changed together "
            "without making them less likely"
            if free
            else "the data fix only how some parts of the curve compare"
        )
    if npmle_reason == "left":
        return (
            "no unit that had entered by t = {:.4g} is known to have "
            "survived past it and further units enter only later, so "
            "how much probability lies before and after it is not "
            "determined".format(at)
        )
    if npmle_reason == "right":
        return (
            "no unit still observable at t = {:.4g} is known to have "
            "failed before it and the others are observable only up "
            "to earlier times, so how much probability lies before and "
            "after it is not determined".format(at)
        )
    if npmle_reason == "apart":
        return (
            "failures at some ages would only make the data less likely, and "
            "without those ages the observations split into groups that "
            "nothing compares, so how much probability each group's range "
            "carries is not determined"
        )
    return (
        "the observations split into groups whose truncation "
        "windows do not overlap, so how much probability each "
        "group's range carries is not determined"
    )


def _warn_fit(
    converged: bool,
    degenerate: bool,
    npmle: str,
    at: float,
    npmle_reason: str,
    tol: float,
    max_iter: int,
    algorithm: str = "EM",
    truncated: bool = True,
    state: str = "not applicable",
    unseen: "tuple[str, str] | None" = None,
    free: "tuple[float, ...]" = (),
) -> None:
    """At most one warning about the fit. ``unseen`` is of the rows left out
    whose window the curve gives no chance (:func:`_no_chance_in_words`).

    The warnings follow the structural verdict computed before the EM
    (#327), not a cut-off on ``exploitable_mass``: the verdict needs no
    constant, and it also catches fits that only *look* settled.
    """
    where = f" (at t = {at:.4g})" if np.isfinite(at) else ""
    more = "" if unseen is None else " {}; {}.".format(*unseen)
    if degenerate and unseen is None:
        warnings.warn(
            "The Turnbull EM reached a degenerate, non-identifiable fixed "
            "point: all probability mass migrated outside the observable "
            "region (typically below the earliest entry time under heavy "
            "left truncation), so the survival estimate has collapsed. The "
            "result is unreliable -- more data or a narrower truncation range "
            "is needed."
        )
    elif npmle == DOES_NOT_EXIST and unseen is not None:
        warn_no_maximum(
            "the Turnbull estimate is not identifiable from this data, as the "
            f"NPMLE does not exist (`npmle` is {npmle!r}). The likelihood "
            "only nears its highest value as some observations' truncation "
            "windows lose all of their probability",
            *unseen,
        )
    elif npmle == DOES_NOT_EXIST:
        warn_no_maximum(
            "the Turnbull estimate is not identifiable from this data, as the "
            "NPMLE does not exist (`npmle` is {!r}). The likelihood only "
            "approaches its supremum on the boundary{}, where some "
            "observations' truncation windows carry no probability at all "
            "(under left truncation: the survival drops to zero before their "
            "entry). Their contributions are conditional on their windows, so "
            "that costs them nothing, and the EM climbs towards the boundary "
            "instead of settling".format(npmle, where),
            "The curve can be far from the truth",
            "raising `max_iter` will not help. "
            + _no_npmle_cause(npmle_reason).rstrip("."),
        )
    elif npmle == NOT_UNIQUE:
        warnings.warn(
            "The Turnbull estimate is not unique for this data (`npmle` is "
            "{!r}): {}. The likelihood is flat in that direction, and the "
            "returned curve is one of many that fit equally well.{}".format(
                npmle, _not_unique_reason(npmle_reason, at, free), more
            )
        )
    elif not converged:
        hint = ""
        if npmle == UNDETERMINED:
            # Two-sided windows with censoring, where the structure alone
            # does not decide whether the maximum is attained.
            why = _not_settled(npmle_reason, free)
            hint = f" Also (`npmle` is {npmle!r}), {why}."
        name = "EM-ICM" if algorithm == "EMICM" else "EM"
        if algorithm == "EM" and not truncated:
            # (the EM-ICM reaches this tolerance in tens of steps where
            # the EM needs tens of thousands, #620)
            hint = (
                " For untruncated data turnbull_algorithm='EMICM' "
                "converges far faster."
            )
        warnings.warn(
            "The Turnbull {} did not converge to within `tol` ({}) in "
            "`max_iter` ({}) iterations; the estimate may be "
            "inaccurate.{}{}{}".format(
                name,
                tol,
                max_iter,
                hint,
                (
                    " It did not reach a verified maximum of the likelihood."
                    if state == "unverified"
                    else ""
                ),
                more,
            )
        )
    elif state == "unverified":
        warnings.warn(
            "The Turnbull {} settled, but did not reach a verified maximum "
            "of the likelihood: the estimate may be inaccurate. A smaller "
            "`tol` and a larger `max_iter` take it further.{}{}".format(
                "EM-ICM" if algorithm == "EMICM" else "EM",
                (
                    f" Also (`npmle` is {npmle!r}), "
                    f"{_not_settled(npmle_reason, free)}."
                    if npmle == UNDETERMINED
                    else ""
                ),
                more,
            )
        )
    elif npmle == UNDETERMINED:
        warnings.warn(
            "Whether the Turnbull estimate is the best curve, and the only "
            f"one, is not settled for this data (`npmle` is {npmle!r}): "
            f"{_not_settled(npmle_reason, free)}. Do not rely on the curve "
            f"alone: compare it with a fitted distribution.{more}"
        )
    elif unseen is not None:
        warnings.warn(
            f"Some units say what the Turnbull curve does not:{more}"
        )


def _truncated_variance_ladder(
    p: npt.NDArray,
    lo: npt.NDArray,
    hi: npt.NDArray,
    n: npt.NDArray,
    kinds: tuple[npt.NDArray, npt.NDArray, npt.NDArray],
    w_lo: npt.NDArray,
    w_hi: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(r_var, d_var)``: the variance ladder from *observed* counts.

    The estimation ladder includes the ghost events -- they are what make
    the estimate correct under truncation -- but ghosts are not data, and
    a risk set inflated by them understates the variance. Exactly
    observed items count one event at their atom and leave the risk set
    there; right-censored items count no event anywhere and leave the
    risk set at their censoring time (one with a finite right truncation
    is known to fail by it, and is an interval). (Redistributing their mass as
    fractional later events and keeping them at risk via a conditional
    tail probability is the anti-conservative mechanism #260 removed for
    untruncated data, and at the last event the near-equal r and d
    floats give huge *negative* Greenwood increments, #273.) Only
    genuinely interval/left-censored items, whose event position is
    unknown, keep the probabilistic redistribution over their support.
    Every item is at risk only while the bound lies inside its own
    observation window, so delayed entry removes it from the early risk
    sets exactly as in the Kaplan-Meier delayed-entry risk set -- to
    which this ladder reduces for exact + right-censored left-truncated
    data. With no truncation every window is the whole ladder (#2452).
    ``kinds`` is ``(exact, right, interval)``.
    """
    exact, right, interval = kinds
    M = p.size
    cumulative = np.concatenate([[0.0], np.cumsum(p)])
    support_p = cumulative[hi + 1] - cumulative[lo]

    # Events: hard counts at exact atoms; interval rows redistribute.
    d_var = np.zeros(M)
    np.add.at(d_var, lo[exact], n[exact])
    weight_int = np.where(interval & (support_p > 0), n / support_p, 0.0)
    delta = np.zeros(M + 1)
    np.add.at(delta, lo, weight_int)
    np.add.at(delta, hi + 1, -weight_int)
    d_var += p * np.cumsum(delta[:M])

    const = np.zeros(M + 1)
    coeff = np.zeros(M + 1)
    # Exact rows: at risk through their event atom, within the window.
    a1 = w_lo
    b1 = np.minimum(lo, w_hi)
    ok = exact & (a1 <= b1)
    np.add.at(const, a1[ok], n[ok])
    np.add.at(const, b1[ok] + 1, -n[ok])
    # Right-censored rows: at risk through their censoring time (the
    # piece ending there, just before their support starts), within
    # the window.
    b1r = np.minimum(lo - 1, w_hi)
    ok = right & (a1 <= b1r)
    np.add.at(const, a1[ok], n[ok])
    np.add.at(const, b1r[ok] + 1, -n[ok])
    # Interval rows: probability 1 before the support, conditional
    # tail (cum[hi+1] - cum[j]) / P(support) inside it, 0 after --
    # all within the window. The j-dependent part is cum[j] times a
    # range-added weight, keeping the ladder O(N + M).
    ok = interval & (a1 <= b1)
    np.add.at(const, a1[ok], n[ok])
    np.add.at(const, b1[ok] + 1, -n[ok])
    a2 = np.maximum(lo + 1, w_lo)
    b2 = np.minimum(hi, w_hi)
    ok = interval & (a2 <= b2) & (support_p > 0)
    tail_const = np.where(
        support_p > 0, n * cumulative[hi + 1] / support_p, 0.0
    )
    np.add.at(const, a2[ok], tail_const[ok])
    np.add.at(const, b2[ok] + 1, -tail_const[ok])
    weight = np.where(support_p > 0, n / support_p, 0.0)
    np.add.at(coeff, a2[ok], weight[ok])
    np.add.at(coeff, b2[ok] + 1, -weight[ok])

    r_var = np.cumsum(const[:M]) - np.cumsum(coeff[:M]) * cumulative[:M]
    return r_var, d_var


def _observed_variance_ladder(
    raw: tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray],
    ladder_x: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(var_r, var_d)`` from the observed counts (the Greenwood ladder).

    For exact and right-censored untruncated data. The estimation ladder
    redistributes each right-censored observation as fractional expected
    events at later times, inflating the information and giving silently
    narrower intervals (#260). Only positions with observed events
    contribute to the variance sum. ``raw`` is the ``(x, c, n, t)`` data
    in one-column form.
    """
    from surpyval.utils import xcnt_to_xrd

    xg, rg, dg = xcnt_to_xrd(*raw)
    var_d = np.zeros(ladder_x.shape[0])
    var_r = np.ones(ladder_x.shape[0])
    pos = np.searchsorted(xg, ladder_x)
    ok = pos < xg.shape[0]
    ok[ok] = np.isclose(xg[pos[ok]], ladder_x[ok])
    var_r[ok] = rg[pos[ok]]
    # Exact times appear twice on the bounds ladder (the zero-width
    # [x, x] interval trick); credit each event count once so the
    # cumulative variance steps once per event time, and on the
    # *second* copy -- where the estimate drops -- since the first
    # carries the survival just before the event.
    last = np.ones(ladder_x.shape[0], dtype=bool)
    last[:-1] = ladder_x[:-1] != ladder_x[1:]
    take = ok & last
    var_d[take] = dg[pos[take]]
    return var_r, var_d


class _Read(NamedTuple):
    """The rows as index ranges of the Turnbull pieces."""

    bounds: npt.NDArray
    #: The rows' two ends, a censored one's as an interval
    xl: npt.NDArray
    xr: npt.NDArray
    #: Each row's support, inside its window, and its kind
    lo: npt.NDArray
    hi: npt.NDArray
    exact: npt.NDArray[np.bool_]
    right: npt.NDArray[np.bool_]
    interval: npt.NDArray[np.bool_]
    #: Its window (every piece, without truncation)
    w_lo: npt.NDArray
    w_hi: npt.NDArray


def _read(x: npt.NDArray, c: npt.NDArray, t: npt.NDArray) -> _Read:
    """The rows ``x``, ``c`` and ``t`` (arrays) as :class:`_Read`."""
    bounds = _bounds(x, c, t)
    exact_times = np.unique(x[c == 0])
    if x.ndim == 1:
        x = np.column_stack([x, x])
    xl, xr = x[:, 0].astype(float), x[:, 1].astype(float)
    tl, tr = t[:, 0], t[:, 1]
    # If there are left and right censored observations,
    # convert them to interval censored observations
    # (a unit still running that is in the data only because it failed by
    # ``tr`` is known to have failed: it is the interval (x, tr])
    xl[c == -1] = -np.inf
    xr[c == 1] = tr[c == 1]
    lo, hi, exact, right, interval = _censoring_supports(
        bounds, xl, xr, exact_times
    )
    w_lo = np.zeros(lo.size, dtype=np.int64)
    w_hi = np.full(lo.size, bounds.size - 1, dtype=np.int64)
    if np.isfinite(t).any():
        w_lo, w_hi = _truncation_windows(bounds, tl, tr, exact_times)
        lo, hi = _intersect_windows(lo, hi, w_lo, w_hi)
    return _Read(bounds, xl, xr, lo, hi, exact, right, interval, w_lo, w_hi)


#: How many rounds leave rows out one after another, as others are
#: (:func:`_telling`), and how many put a group of them at a time back before
#: all that still have to go back do so at once: so many, or as many as look
#: at so many rows and pieces in all. A few do for most data; what more rounds
#: would leave out is kept
_ROUNDS, _LOOKS = 50, 20_000_000


def _telling(read: _Read, anywhere: bool) -> npt.NDArray[np.bool_]:
    """Which rows say something about the curve (all, if none does, or none
    but units still running).

    There is no law here, so a row says nothing only beside others: where its
    range covers every piece in its window on which the curve that the
    others give can have mass. Its chance is then 1 whatever that curve is:
    a unit still running before the first failure, or a range as wide as its
    window. The pieces are Turnbull's innermost intervals, or, where the curve
    can have mass ``anywhere`` in some row's range (with windows that differ,
    say), all of these.

    The pieces are those of the rows that are kept. Of two rows that would
    each say nothing beside the other, the one with the shorter range is
    kept: with a unit found failed by 5 and one still running at 3, a second
    one still running at 2 says nothing, and the one at 3 that the failure
    was after 3. A unit whose failure was seen always says something. (A row
    whose range alone reaches where no other could have been seen to fail says
    nothing either: how much of the curve is there is free with it too.)"""
    lo, hi, M = read.lo, read.hi, read.bounds.size

    def within(pieces: npt.NDArray, a: Any, b: Any) -> npt.NDArray:
        """How many of the ``pieces`` are in each range ``[a, b]``."""
        before = np.concatenate([[0], np.cumsum(pieces)])
        return before[b + 1] - before[a]

    def beside(kept: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """The pieces of the rows ``kept``, and whether a row covers all of
        them that are in its window."""
        if anywhere:
            pieces = _coverage(lo[kept], hi[kept], M) > 0
        else:
            pieces = _innermost(lo[kept], hi[kept], M)
        inside = within(pieces, lo, hi)
        return pieces, inside == within(pieces, read.w_lo, read.w_hi)

    wide = (lo == read.w_lo) & (hi == read.w_hi) & ~read.exact
    kept = ~wide
    rounds = max(_ROUNDS, _LOOKS // (lo.size + M))
    for _ in range(rounds):
        more = kept & ~read.exact & beside(kept)[1]
        if not more.any():
            break
        kept &= ~more
    # Those that say something beside what is left, the shortest first
    size = hi - lo
    for k in range(kept.size):
        pieces, covers = beside(kept)
        silent = covers & (wide | (within(pieces, lo, hi) > 0))
        back = ~kept & ~silent
        if not back.any():
            break
        if k < rounds:
            back &= size == np.min(size[back])
        kept |= back
    # (units still running alone say as little together as each does)
    says = bool(np.any(kept & ~read.right))
    return kept if says else np.ones(kept.size, dtype=bool)


def _windows_differ(read: _Read) -> bool:
    """Whether the rows were seen through different windows. (One window for
    all is none: each chance is of what is inside it. The window of a row that
    fills it says as little as the row.)"""
    tell = (read.lo != read.w_lo) | (read.hi != read.w_hi) | read.exact
    return bool(
        np.any(tell) and (np.ptp(read.w_lo[tell]) or np.ptp(read.w_hi[tell]))
    )


def _at_every_time(out: dict, bounds: npt.NDArray) -> dict:
    """The estimate ``out`` of the rows that say something, with the other
    rows' times on its ladder too: the curve does not fall there."""
    x = out["x"]
    # (the first bound is where the ladder starts from)
    new = np.setdiff1d(bounds[1:][np.isfinite(bounds[1:])], x)
    out["bounds"] = np.sort(
        np.concatenate([out["bounds"], np.setdiff1d(bounds, out["bounds"])])
    )
    if not new.size:
        return out
    at = np.searchsorted(x, new)
    for name in ("r", "d", "var_r", "var_d", "R", "F", "R_upper"):
        if name not in out:
            continue
        held = out[name]
        if name in ("d", "var_d"):
            there = np.zeros(new.size)
        elif name in ("r", "var_r"):
            # those at risk up to the next time: past the last, who is left
            fell = out["d" if name == "r" else "var_d"]
            past = held[-1] - fell[-1] if held.size else 0.0
            there = np.append(held, past)[at]
        else:
            first = 0.0 if name == "F" else 1.0
            there = np.append(first, held)[at]
        out[name] = np.insert(held.astype(float), at, there)
    out["R_lower"] = np.append(out["R"][1:], out["R_lower"][-1:])
    out["x"] = np.insert(x, at, new)
    return out


def turnbull(
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    t: npt.ArrayLike,
    estimator: str = "Fleming-Harrington",
    tol: float = 1e-10,
    max_iter: int = 1000,
    algorithm: str = "auto",
    w: npt.ArrayLike | None = None,
    *,
    refuse: bool = False,
    look: bool = True,
) -> dict:
    """
    Turnbull NPMLE via the EM-ICM for untruncated data and the EM
    (self-consistency) algorithm with truncation (``algorithm="auto"``,
    the default; ``"EM"`` or ``"EMICM"`` to choose, #620; see
    ``turnbull_algorithm`` in :meth:`Turnbull.fit
    <surpyval.univariate.nonparametric.nonparametric_fitter.NonParametricFitter.fit>`).

    A row that says nothing about the curve (:func:`_telling`: a unit still
    running before the first failure, say, or a range as wide as its window)
    changes nothing in it.

    Every observation's support -- the set of Turnbull interval endpoints
    its event could have occurred at -- is a *contiguous* run of indices
    into the sorted ``bounds`` array, as is its truncation (observation)
    window. The E-step therefore never needs an (N x M) matrix: the
    per-observation support probabilities are range sums of ``p``
    (prefix sums), and the per-interval expected event counts are sums of
    per-observation weights over ranges (difference arrays). Each
    iteration is O(N + M) in both time and memory.

    This is the low-level function behind :code:`Turnbull.fit()`: it
    takes data already put in the ``x``, ``c``, ``n``, ``t`` form by
    :class:`~surpyval.SurpyvalData` and returns a dictionary with the
    Turnbull ladder (``x``, ``r``, ``d``), the survival estimate ``R``
    and the EM diagnostics (``converged``, ``iters``, ``npmle``...).
    Use :code:`Turnbull.fit()` unless you need those raw pieces.

    With weights ``w`` (one per row, beside its count ``n``) each row
    counts ``n w`` in the E-step and the M-step, the weights first scaled
    to sum to the units (as a weighted likelihood uses them), so the
    estimate is the weighted NPMLE and does not depend on the scale of
    ``w``. The variance ladder is then not computed (``var_r`` and
    ``var_d`` are absent): a weighted Turnbull estimate's bounds come from
    the case bootstrap (``cb(method='bootstrap')``).

    Truncated data can have no best curve. With ``refuse``, as
    :code:`Turnbull.fit()` has it, they are refused
    (:class:`~surpyval.utils.no_maximum.NoFiniteMaximumError`); without it the
    curve that the EM stops at is given, with a warning. ``look=False`` leaves
    out the look at the fit for other curves that are as likely
    (``_other_bests.at_the_best``): for a caller that makes many fits and does
    not read ``npmle``.

    Examples
    --------
    >>> from surpyval.utils.data_formats import xcnt_handler
    >>> from surpyval.univariate.nonparametric.turnbull import turnbull
    >>> x, c, n, t = xcnt_handler(xl=[1, 2, 3, 1, 9], xr=[5, 3, 6, 8, 10])
    >>> out = turnbull(x, c, n, t)
    >>> out["x"]
    array([ 1.,  2.,  3.,  5.,  6.,  8.,  9., 10.])
    >>> out["R"].round(4)
    array([1.    , 1.    , 0.6376, 0.2771, 0.2771, 0.2771, 0.2771, 0.1019])
    >>> out["converged"]
    True
    """
    # The EM divides by empty risk sets and takes logs of zero mass on
    # purpose. (Not a decorator, whose frame a warning would name.)
    with np.errstate(all="ignore"):
        out, said = _fitted(
            x, c, n, t, estimator, tol, max_iter, algorithm, w, refuse, look
        )
        _warn_fit(**said)
    return out


def _fitted(
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    t: npt.ArrayLike,
    estimator: str,
    tol: float,
    max_iter: int,
    algorithm: str = "auto",
    w: npt.ArrayLike | None = None,
    refuse: bool = False,
    look: bool = True,
) -> "tuple[dict, dict]":
    """:func:`turnbull`'s answer, and what there is to warn of
    (:func:`_warn_fit`). To be called with numpy's warnings held back."""
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1; got {max_iter}")
    check_turnbull_estimator(estimator)
    check_turnbull_algorithm(algorithm)
    # Taken as arrays before anything indexes or slices them. The
    # signature accepts array-like because callers pass lists, but the
    # body below is written against arrays throughout.
    x = np.asarray(x)
    c = np.asarray(c)
    n = np.asarray(n)
    t = np.asarray(t)
    any_truncated = bool(np.isfinite(t).any())
    if algorithm == "EMICM" and any_truncated:
        # The ICM step needs a concave likelihood, which truncation's
        # denominators break.
        raise ValueError(
            "turnbull_algorithm='EMICM' fits untruncated data only; with "
            "truncation (tl or tr) use 'EM' or the default, 'auto'."
        )
    read = _read(x, c, t)
    if refuse and any_truncated:
        # (before the EM, which climbs for long where there is no top)
        rows = (read.lo, read.hi, read.w_lo, read.w_hi, n, read.bounds.size)
        npmle, piece, reason = npmle_existence(*rows)
        if npmle == DOES_NOT_EXIST:
            at = _npmle_time(read.bounds, piece, reason)
            raise NoFiniteMaximumError(_refusal(read, n, at, reason))
    windows = _windows_differ(read)
    estimate = functools.partial(
        _estimate,
        estimator=estimator,
        tol=tol,
        max_iter=max_iter,
        algorithm=algorithm,
        look=look,
    )
    kept = _telling(read, windows)
    out = _by_those_that_tell((x, c, n, t), w, estimate, read, kept)
    # The iterations of the estimators that are not the NPMLE can leave some
    # of the curve off the innermost intervals, before the age that a unit
    # that was left out was still running at, say: it then says something
    if not windows and estimator != "Kaplan-Meier":
        fallen = np.r_[0.0, 1.0 - out["R"], 1.0]
        before = fallen[read.lo] - fallen[read.w_lo]
        if np.any(before[~_telling(read, False)] > _LEFT_BEFORE):
            kept = _telling(read, True)
            out = _by_those_that_tell((x, c, n, t), w, estimate, read, kept)
    said = out.pop("_warning")
    unseen = ~kept & (_window_chances(read, out["R"]) <= _LEFT_BEFORE)
    if any_truncated and not kept.all():
        said.update(_as_of_all_rows(out, read, n, unseen, said))
    if refuse and out["npmle"] == DOES_NOT_EXIST:
        raise NoFiniteMaximumError(
            _refusal(read, n, said["at"], said["npmle_reason"])
        )
    return out, said


#: How much of a curve is taken for none, in a row's window before its range or
#: in all of it
_LEFT_BEFORE = 1e-6


def _verdict(
    read: _Read, n: npt.NDArray, most: float = MOST_AT_FIT
) -> "tuple[str, int, str]":
    """Whether the likelihood of truncated rows has a maximum at all, and
    whether it is seen (in no more work than ``most``) not to be unique, with
    the piece it rests on and why: a property of the data alone; see
    ``_turnbull_npmle`` and ``_other_bests``."""
    rows = (read.lo, read.hi, read.w_lo, read.w_hi, n, read.bounds.size)
    npmle, piece, reason = npmle_existence(*rows)
    if npmle == UNDETERMINED:
        npmle = settle(*rows)
        reason = "blocks" if npmle == NOT_UNIQUE else ""
    if npmle == EXISTS and falls_apart(on_held_pieces(*rows), most):
        npmle, reason = NOT_UNIQUE, "apart"
    return npmle, piece, reason


def curve_fault(
    x: npt.NDArray, c: npt.NDArray, n: npt.NDArray, t: npt.NDArray
) -> "tuple[bool, str] | None":
    """Why the data settle no curve to draw a line through: ``(False, why)``
    where none is the best, ``(True, why)`` where many are, and ``None`` where
    there is one or it is not settled.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric.turnbull import curve_fault
    >>> x, c, n = np.array([2.0, 5.0, 6.0]), np.zeros(3), np.ones(3)
    >>> t = np.array([[1.0, np.inf], [4.0, np.inf], [4.0, np.inf]])
    >>> curve_fault(x, c, n, t)[0]
    False
    >>> t[1, 0] = 1.0
    >>> curve_fault(x, c, n, t) is None
    True
    """
    x, c = np.asarray(x, dtype=float), np.asarray(c)
    n, t = np.asarray(n), np.asarray(t, dtype=float)
    if not np.isfinite(t).any():
        return None
    with np.errstate(all="ignore"):
        out, said = _fitted(x, c, n, t, "Kaplan-Meier", 1e-10, 1000)
    at, reason = said["at"], said["npmle_reason"]
    if out["npmle"] == DOES_NOT_EXIST:
        return False, f"the likelihood {_keeps_rising(at, reason)}"
    if out["npmle"] == NOT_UNIQUE:
        return True, _not_unique_reason(reason, at, said["free"])
    return None


def _there_is_one(npmle: str, reason: str) -> "bool | None":
    """Whether there is a best curve, by the verdict ``npmle`` and its
    ``reason``: that it is not settled can be of the others as likely."""
    if npmle == UNDETERMINED:
        return True if reason.startswith("ridge") else None
    return npmle != DOES_NOT_EXIST


def _window_chances(read: _Read, R: npt.NDArray) -> npt.NDArray:
    """The chance that the curve ``R`` gives each row's window."""
    fallen = np.r_[0.0, 1.0 - R, 1.0]
    after = np.minimum(read.w_hi + 1, fallen.size - 1)
    return fallen[after] - fallen[read.w_lo]


def _as_of_all_rows(
    out: dict,
    read: _Read,
    n: npt.NDArray,
    unseen: npt.NDArray[np.bool_],
    told: dict,
) -> dict:
    """What a fit says of its maximum where rows were left out of its curve:
    put in ``out``, and returned for the warning. The curve gives the windows
    of the rows ``unseen`` no chance.

    The numbers are those of the rows that say something, and the verdict is on
    all of the data. The likelihood of all rows is as high as that of the
    others: a row whose range fills its window has a chance of 1 under every
    curve that gives the window some. Where all rows leave open whether there
    is a best curve, the others tell (if the curve gives every window a
    chance). At a curve that gives a window none the likelihood of all rows is
    no number, so that it is not a maximum, though it can be the limit of
    some. What the fit says of other curves as likely (``told``) holds for all
    rows: those left out have a chance of 1 under these too."""
    said: dict = {}
    if unseen.any():
        said["unseen"] = _no_chance_in_words(read, out["R"], n, unseen)
    npmle, piece, reason = _verdict(read, n)
    if npmle == DOES_NOT_EXIST:
        out["maximum"], out["maximum_gap"] = "no finite maximum", None
    elif out["npmle"] == DOES_NOT_EXIST:
        # (then all rows have none either)
        return said
    elif unseen.any() and out["maximum"] == "verified":
        out["maximum"], out["maximum_gap"] = reached(True), None
    elif npmle == UNDETERMINED and not unseen.any():
        return said
    if npmle == EXISTS and told["npmle_reason"].startswith("ridge"):
        npmle, reason = told["npmle"], told["npmle_reason"]
    out["npmle"], out["_npmle_exists"] = npmle, _there_is_one(npmle, reason)
    return {
        **said,
        "npmle": npmle,
        "at": _npmle_time(read.bounds, piece, reason),
        "npmle_reason": reason,
        "truncated": True,
        "state": out["maximum"],
    }


def _no_chance_in_words(
    read: _Read,
    R: npt.NDArray,
    n: npt.NDArray,
    unseen: npt.NDArray[np.bool_],
) -> "tuple[str, str]":
    """That units are known to have failed where the curve gives no chance,
    and how to read the curve then."""
    fallen = np.r_[0.0, 1.0 - R, 1.0]
    reads = []
    known, ranges = _known_of(read, n, unseen)
    for first, last, low, high in ranges:
        if fallen[first] <= _LEFT_BEFORE:
            reads.append(f"that has reached {high:.4g}")
        elif fallen[first] >= 1.0 - _LEFT_BEFORE:
            reads.append(f"that fails by {low:.4g}")
        else:
            reads.append(
                f"that does not fail between {low:.4g} and {high:.4g}"
            )
    return (
        " and ".join(known)
        + ", and the curve gives that no chance, because nothing in the data "
        "says how large it is",
        "the curve is that of the other units: read it as for a unit "
        + " and ".join(dict.fromkeys(reads)),
    )


def _known_of(
    read: _Read, n: npt.NDArray, which: npt.NDArray[np.bool_]
) -> "tuple[list[str], list[tuple[int, int, float, float]]]":
    """What is known of the units ``which``, whose ranges fill their windows,
    in words, for three of the windows, and these: their first and last pieces
    and the times of their ends."""
    ends = np.r_[read.bounds, np.inf]
    known, ranges = [], []
    each = np.unique(np.column_stack([read.w_lo, read.w_hi])[which], axis=0)
    for first, last in each[:3].tolist():
        same = which & (read.w_lo == first) & (read.w_hi == last)
        units = float(np.sum(n[same]))
        low, high = float(ends[first]), float(ends[last + 1])
        many = f"{units:g} unit{'s are' if units != 1 else ' is'} known to "
        if np.isinf(high):
            known.append(f"{many}have lived past {low:.4g}")
        elif np.isinf(low):
            known.append(f"{many}have failed by {high:.4g}")
        else:
            known.append(
                f"{many}have failed after {low:.4g} and by {high:.4g}"
            )
        ranges.append((first, last, low, high))
    if len(each) > 3:
        known.append(f"so on for {len(each) - 3} more such ranges")
    return known, ranges


def _by_those_that_tell(
    rows: tuple,
    w: "npt.ArrayLike | None",
    estimate: Callable[..., dict],
    read: _Read,
    kept: npt.NDArray[np.bool_],
) -> dict:
    """The estimate of the ``rows`` ``kept``, with the times of them all."""
    if kept.all():
        return estimate(*rows, w=w)
    if w is not None:
        w = np.broadcast_to(np.asarray(w, dtype=float), kept.shape)[kept]
    out = estimate(*(row[kept] for row in rows), w=w)
    return _at_every_time(out, read.bounds)


def _estimate(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    t: npt.NDArray,
    estimator: str,
    tol: float,
    max_iter: int,
    algorithm: str,
    look: bool,
    w: "npt.ArrayLike | None",
) -> dict:
    """:func:`turnbull` for rows that all say something."""
    # The units' own counts (for the tied deaths of the weighted
    # Fleming-Harrington) and, with weights, the weighted counts the EM
    # works with: n w, the weights scaled to sum to the units.
    units_n: npt.NDArray = n
    weighted = w is not None
    if weighted:
        n_f = units_n.astype(float)
        w_arr = np.broadcast_to(np.asarray(w, dtype=float), n_f.shape)
        n = np.asarray(n_f * (w_arr * (n_f.sum() / np.sum(n_f * w_arr))))
    any_truncated = np.isfinite(t).any()
    algorithm = resolve_turnbull_algorithm(algorithm, t)
    read = _read(x, c, t)
    bounds, lo, hi = read.bounds, read.lo, read.hi
    exact, right, interval = read.exact, read.right, read.interval
    tl, tr = t[:, 0], t[:, 1]

    # The count of intervals
    M = bounds.size

    # Exact + right-censored (possibly weighted) untruncated data -- in
    # either 1-D or degenerate-interval form -- is the regime where
    # Turnbull reduces exactly to Kaplan-Meier; keep equivalent 1-D
    # inputs so the variance can use the *observed* count ladder rather
    # than the EM's expected-count ladder, which redistributes censored
    # mass as fractional later events and silently understates the
    # variance (#260, #273).
    km_reducible = not (any_truncated or interval.any() or weighted)
    if km_reducible:
        raw = (
            read.xl,
            np.where(exact, 0, 1),
            np.asarray(n).copy(),
            np.asarray(t).copy(),
        )

    no_rows = np.empty(0, dtype=np.int64)
    ranges = _Ranges(lo, hi, n, no_rows, no_rows, no_rows)
    units = _Ranges(lo, hi, units_n, no_rows, no_rows, no_rows)
    if any_truncated:
        w_lo_all, w_hi_all = read.w_lo, read.w_hi
        truncated = np.isfinite(tl) | np.isfinite(tr)
        ranges = _Ranges(
            lo,
            hi,
            n,
            w_lo_all[truncated],
            w_hi_all[truncated],
            n[truncated],
        )
        units = ranges._replace(n=units_n, n_truncated=units_n[truncated])
        npmle, npmle_piece, npmle_reason = _verdict(read, n)
    else:
        # No denominators: the likelihood is continuous on the compact
        # simplex and attains its maximum.
        npmle, npmle_piece, npmle_reason = EXISTS, -1, ""
        w_lo_all, w_hi_all = np.zeros_like(lo), np.full_like(hi, M - 1)

    # The identifiable support: a bound may carry probability mass only if it
    # lies inside at least one observation's support ``[lo, hi]``. Mass placed
    # elsewhere is non-identifiable, and under truncation the ghost step
    # otherwise migrates it below every entry window into a degenerate,
    # all-zero-survival fixed point (issue #203). Restricting the expected
    # counts to this region each iteration keeps the EM in the identifiable
    # part of the parameter space.
    identifiable = _coverage(lo, hi, M) > 0

    # Intervals where extra mass never lowers the likelihood (see
    # ``_exploitable``).
    exploitable = np.zeros(M, dtype=bool)
    if any_truncated:
        exploitable = _exploitable(lo, hi, w_lo_all, w_hi_all, M)

    p = _initial_mass(
        lo, hi, M, identifiable, any_truncated, interval, tr, estimator
    )
    # What it reached. Only the Kaplan-Meier option reports the most likely
    # distribution; the others' curves do not maximise the likelihood.
    state, gap = "not applicable", None
    if npmle == DOES_NOT_EXIST:
        state = "no finite maximum"
    proves = estimator == "Kaplan-Meier" and state == "not applicable"

    def reach(em: _EMResult) -> _Reached:
        return _at_the_maximum(
            em,
            ranges,
            (w_lo_all, w_hi_all),
            identifiable,
            any_truncated,
            # (the EM is run as asked on data that it need not be used for)
            move=bool(any_truncated) or algorithm == "EMICM",
            exists=npmle in (EXISTS, NOT_UNIQUE),
        )

    if algorithm == "EMICM":
        em = _emicm(ranges, M, identifiable, tol, max_iter)
    else:

        def climb(p: npt.NDArray, most: int) -> _EMResult:
            return _em(
                p,
                ranges,
                identifiable,
                any_truncated,
                estimator,
                tol,
                most,
                units if weighted else None,
            )

        both = np.isfinite(tl).any() and np.isfinite(tr).any()
        if proves and both and bool(np.all(lo == hi)):
            # (only to save time: with thousands of failures ``tol`` is some
            # steps short of what the proof needs, and those steps are quicker
            # than its own way there)
            tol = tol * min(1.0, (1000.0 / float(np.sum(n))) ** 3)
        # An EM that has not settled soon is slow, and mostly the proof takes
        # it to the maximum from where it is
        soon = (
            min(max_iter, _EM_SOON) if proves and any_truncated else max_iter
        )
        em = climb(p, soon)
        if soon < max_iter and not (em.converged or em.degenerate):
            there = reach(em)
            if there.gap is not None:
                em, state, gap = there
            else:
                em = climb(em.p, max_iter - soon)
                em = em._replace(iters=em.iters + soon)
    if proves and gap is None:
        em, state, gap = reach(em)
    p, r, d = em.p, em.r, em.d
    free: tuple[float, ...] = ()
    if look and any_truncated and npmle == EXISTS:
        # Whether the best curve is the only one can take the counts to tell
        rows = Rows(lo, hi, w_lo_all, w_hi_all, np.asarray(n, float), M)
        npmle, why, pieces = at_the_best(rows, p)[:3]
        if npmle != EXISTS:
            npmle_reason = f"ridge {why}".strip()
            times = np.unique(bounds[list(pieces)]) if pieces else bounds[:0]
            free = tuple(times[np.isfinite(times)].tolist())

    # Report the requested hazard-form estimator on the converged ladder.
    if weighted and estimator == "Fleming-Harrington":
        m = _expected_events(p, units, identifiable, any_truncated)
        R = _weighted_fh(r, d, m)
    else:
        R = TURNBULL_ESTIMATORS[estimator](r, d)

    # The ladder reports each piece at its right end, ``bounds[j + 1]``, so
    # it holds the pieces that end at a finite bound. Normally the last
    # bound is +inf (the default ``tr``): the piece ending there, and the
    # one after it, are left out, hence ``k = M - 2``. When every row is
    # right truncated at a finite time the last bound is the largest
    # ``tr``, and only the piece after it has no finite end; slicing
    # ``[:-2]`` there as well would drop the piece ending at the last
    # bound, with whatever failed in it: one failure at 1 observable up to
    # 1 would give sf(1) = 1, and a left censored row at its truncation
    # time an empty ladder (#391).
    k = M - 1 if np.isfinite(bounds[-1]) else M - 2

    degenerate = em.degenerate
    if not degenerate and k > 0:
        degenerate = _collapsed(
            R, k, bounds, tl, any_truncated
        ) and not _certain(p, lo, hi)

    if degenerate and state != "no finite maximum" and gap is None:
        state = "unverified" if estimator == "Kaplan-Meier" else state

    # Heterogeneous by design: arrays, the estimator name, and the
    # convergence flags all go out in the one dictionary.
    #
    # Ladder index j is the piece ``(bounds[j], bounds[j+1]]``, so the
    # survival after it, ``R[j]``, is reported at its *right* end,
    # ``bounds[j+1]`` -- hence ``x = bounds[1:k + 1]`` with ``R[:k]`` (``k``
    # above). The counts that produce ``R[j]`` go out on the same index:
    # slicing them ``[1:k + 1]`` instead would pair each x with the *next*
    # piece's failures, so the variance would step where the estimate had
    # not yet dropped, and ``cb()`` on interval-censored data would give
    # bounds like [0, 1] where the survival estimate is still 1.
    out: dict[str, Any] = {}
    # (what there is to warn of, when the rows left out have been looked at)
    out["_warning"] = {
        "converged": em.converged,
        "degenerate": degenerate,
        "npmle": npmle,
        "at": _npmle_time(bounds, npmle_piece, npmle_reason),
        "npmle_reason": npmle_reason,
        "tol": tol,
        "max_iter": max_iter,
        "algorithm": algorithm,
        "truncated": bool(any_truncated),
        "state": state,
        "free": free,
    }
    out["x"] = bounds[1 : k + 1]
    out["r"] = r[:k]
    out["d"] = d[:k]
    # (none with weights: their bounds are the case bootstrap's)
    if any_truncated and not weighted:
        r_var, d_var = _truncated_variance_ladder(
            p, lo, hi, n, (exact, right, interval), w_lo_all, w_hi_all
        )
        out["var_r"] = r_var[:k]
        out["var_d"] = d_var[:k]
    elif km_reducible:
        out["var_r"], out["var_d"] = _observed_variance_ladder(
            raw, bounds[1 : k + 1]
        )
    elif not weighted:
        # With interval- or left-censored rows, the same observed counts,
        # every row seen from the start to the end (#2452)
        whole = np.zeros(lo.size, dtype=np.int64)
        r_var, d_var = _truncated_variance_ladder(
            p, lo, hi, n, (exact, right, interval), whole, whole + M - 1
        )
        out["var_r"] = r_var[:k]
        out["var_d"] = d_var[:k]
    out["R"] = R[:k]
    out["F"] = 1 - R[:k]
    out["R_upper"] = R[:k]
    out["R_lower"] = R[1 : k + 1]
    out["bounds"] = bounds
    out["model"] = "Turnbull"
    out["turnbull_estimator"] = estimator
    out["turnbull_algorithm"] = algorithm
    out["iters"] = em.iters
    out["converged"] = em.converged
    out["degenerate"] = degenerate
    # How much of the fitted mass landed where the likelihood can be
    # inflated for free (see ``_exploitable``). Reported so a caller
    # can judge a fit that sits largely on that free direction; data
    # without such pieces report exactly zero.
    out["exploitable_mass"] = (
        float(p[exploitable].sum()) if exploitable.any() else 0.0
    )
    out["npmle"] = npmle
    out["_npmle_exists"] = _there_is_one(npmle, npmle_reason)
    out["maximum"] = state
    # (of the weights as given, as every model's)
    out["maximum_gap"] = as_weighted(gap, units_n, w if weighted else None)

    return out


class Turnbull_(NonParametricFitter):
    r"""
    Turnbull estimator class. Returns a `NonParametric` object from method
    :code:`fit()`. Calculates the Non-Parametric estimate of the survival
    function using the Turnbull NPMLE.

    The EM iterates until the largest change in any interval's probability
    mass falls below ``tol`` or ``max_iter`` iterations have run (with a
    warning in the latter case); both can be passed to :code:`fit()`.

    Besides the attributes every non-parametric model has, a Turnbull
    model carries:

    - ``bounds``: the endpoints of the Turnbull pieces, including
      :math:`\pm\infty` (without :math:`+\infty` when every observation
      is right truncated at a finite time); ``x`` is ``bounds[1:]`` without
      a last bound at :math:`+\infty`, so an exactly observed time appears
      twice, and ``d[k]`` is the expected number of failures in the piece
      ending at ``x[k]``;
    - ``R_upper`` and ``R_lower``: the survival at the start and end of
      each piece, the range any curve through it could take;
    - ``turnbull_estimator``, ``converged`` and ``iters``;
    - ``degenerate``: True if the estimate collapsed (with a warning);
    - ``npmle``: whether the likelihood has a maximum, and whether the
      data leave part of the best curve free (#327, #2554). ``"exists"``:
      it has (always the case without truncation), and no curve near this
      one is as likely. ``"not unique"``: it has, but many curves fit
      equally well, and this is one of them: the data leave the
      probability on one side of some time free, or fix only how some
      parts of the curve compare. A warning says so, with the times.
      ``"undetermined"``: one of the two is not settled, and a warning
      says which, and why. That happens with units truncated on both sides,
      some of them censored, and where the search stopped short of the
      maximum. Data for which there is *no* best curve, as the likelihood
      keeps rising while the survival drops to zero before some
      observations' entry (``"does not exist"``), are refused. The
      derivation is in
      ``surpyval/univariate/nonparametric/_turnbull_npmle.py`` and
      ``_other_bests.py`` beside it;
    - ``exploitable_mass``: the share of the fitted mass in pieces where
      mass never lowers the likelihood -- some observation could have
      failed there, and every observation whose truncation window covers
      the piece could too. A diagnostic: it is zero when no such piece
      exists, but its size depends on how far the EM got, so the warnings
      follow ``npmle`` instead.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Turnbull
    >>> x = np.array([[1, 5], [2, 3], [3, 6], [1, 8], [9, 10]])
    >>> model = Turnbull.fit(x)
    >>> model.R
    array([1.        , 1.        , 0.63762815, 0.27711205, 0.27711205,
           0.27711205, 0.27711205, 0.10194383])
    """

    def __init__(self) -> None:
        self.how = "Turnbull"

    def _fit(
        self,
        x: npt.ArrayLike,
        c: npt.ArrayLike,
        n: npt.ArrayLike,
        t: npt.ArrayLike,
        turnbull_estimator: str,
        tol: float,
        max_iter: int,
        turnbull_algorithm: str = "auto",
        w: npt.ArrayLike | None = None,
    ) -> dict:
        return turnbull(
            x,
            c,
            n,
            t,
            turnbull_estimator,
            tol=tol,
            max_iter=max_iter,
            algorithm=turnbull_algorithm,
            w=w,
            refuse=not fitted_anyway(),
        )


Turnbull = Turnbull_()
