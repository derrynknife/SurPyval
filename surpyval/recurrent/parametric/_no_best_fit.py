"""Data on which a growth model has no best fit, told before the search.

Each test here is a proof: where it names an *edge*, the likelihood (or
the least squares) keeps improving as the parameters run off that way, and
no parameters are the best. Where it names none there is a best fit for
the intensities below, or the fit decides (the growth models by least
squares).

**By maximum likelihood**, events with exact times. An intensity whose log
is a straight line, ``a + b v``, in the log of time (``CrowAMSAA``,
``Duane``) or in time itself (``CoxLewis``) has a log-likelihood that is
concave in ``(a, b)``: ``a + b v`` summed over the events, less an
integral of ``exp(a + b v)`` over the time watched. So there is one peak
or none, and only the ends of ``b`` have to be looked at. With ``a`` at
its best for each ``b``:

- as ``b`` grows without bound it falls to minus infinity, unless every
  event is at the latest time any system was watched to, where it rises
  for ever;
- the power law's ``b`` falls to 0. If some system was watched from time 0
  the log-likelihood falls to minus infinity there too. If none was, it
  tends to that of the rate ``c / t``, and there is a maximum exactly when
  it rises from there: when the events' mean log time is above that of the
  rate ``c / t`` over the time watched, ``sum(log(end)**2 -
  log(start)**2) / (2 sum(log(end) - log(start)))``;
- the Cox-Lewis ``b`` falls without bound, and the log-likelihood with it,
  unless every event is at the earliest time watched.

A count over an interval makes the log-likelihood no longer concave. One
thing is still known (:func:`order_of_counts`). With the scale at its best,
the slope of the log-likelihood in ``b`` is, summed over the events, the mean
of ``v`` in the interval the event is known to be in, less its mean over all
the time watched, both under the intensity itself. A mean over a stretch only
grows with either end of it. So where no stretch watched starts or ends after
an event's interval does, the slope is never below 0, and where none starts
or ends before, never above it: there is no maximum. If all are one and the
same stretch it is 0, and every ``b`` fits equally. The same holds for a
growth model's shape, along which its intensity moves to earlier times.

The slope's own slope is, summed over the events, the variance of ``v`` in the
event's interval less that over all the time watched. These intensities are
log-concave in ``v``, so a part of a stretch has less variance than the whole.
Where all was watched over one and the same stretch (:func:`one_watch`), the
log-likelihood is therefore concave in the shape, and what the slope at an end
says of exact times it says of counts. With watches of their own the systems
can give it more than one peak.

So a fit to counts can be a peak, or on its way to an end, where the
log-likelihood is level: there the intensity has gathered in the first or the
last gap between the times in the data (:func:`gathered`), or is ``c / t``. A
fit has to be more likely than both ends (:func:`limits_of_counts`) for its
maximum to be verified.

Right-truncated data, whose likelihood has one more term, are not judged here.

**By least squares** the curve is fitted to the mean cumulative function
(MCF) at each time in the data. As its parameters run off, a curve becomes
level (it jumps to a constant at 0), or stays at 0 and jumps at the last
time, or (the growth models) a line or a parabola. The first is the best
only where the MCF is itself level, and the second only where it is 0
before the last time: anywhere else a slight tilt, or a slight lift, is
closer. Neither is a curve of the model, which rises at every time.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal, localcontext

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

#: The digits the slope at the rate ``c / t`` is worked out to where
#: rounding hides its sign, and what is a tie then: the rounding of the
#: logs of the times given. Events at 3 and 4, watched from 2 to 6, tie
#: exactly (``3 * 4 = 2 * 6``), and in tenths of the unit to 1e-17. (A
#: maximum so near the edge has a shape of 1e-8 or less, at which
#: Crow-AMSAA's ``alpha`` is 0 or infinite in a double.)
_DIGITS = 60
_TIE = Decimal("1e-15")

#: A fit must beat its model's limits by more than this much log-likelihood
#: to be told from them: a search that ran to the edge of the parameters ends
#: within the searches' tolerance (about 1e-8) of the limit's likelihood, on
#: either side of it.
LIMIT_MARGIN = 1e-6


# Set while a bootstrap's refits, or a fit that another model's search
# starts from, run
_KEPT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "surpyval_recurrent_run_offs_kept", default=False
)


@contextlib.contextmanager
def run_offs_kept() -> Iterator[None]:
    """Fit data on which the likelihood runs off, inside the block, instead
    of refusing them: a bootstrap's refits, whose estimates count toward
    the end of the interval that they ran to (left out, they would make it
    narrower), and the fit that another model's search starts from. Such a
    fit is where the search stopped, and its ``maximum`` is ``"no finite
    maximum"``, by which the bootstrap counts it.

    Examples
    --------
    >>> from surpyval.recurrent import CrowAMSAA
    >>> from surpyval.recurrent.parametric._no_best_fit import run_offs_kept
    >>> with run_offs_kept():
    ...     CrowAMSAA.fit([10, 10], c=[0, 1]).maximum
    'no finite maximum'
    """
    token = _KEPT.set(True)
    try:
        yield
    finally:
        _KEPT.reset(token)


def run_offs_are_kept() -> bool:
    """Whether the fits are inside :func:`run_offs_kept`."""
    return _KEPT.get()


def exact_history(s: dict) -> tuple | None:
    """The stretches watched, ``(start, end)``, and the event times of the
    data split ``s`` (``split_for_nhpp_likelihood``); ``None`` where an
    event is known only as one of a count, or an item is in the data
    because it failed (right truncation). An inspection that found
    nothing is time watched.

    Examples
    --------
    >>> from surpyval.recurrent.parametric._no_best_fit import exact_history
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn([2.0, 5.0], c=[0, 1], as_recurrent_data=True)
    >>> start, end, events = exact_history(data.split_for_nhpp_likelihood())
    >>> start.tolist(), end.tolist(), events.tolist()
    ([0.0, 2.0], [2.0, 5.0], [2.0])
    """
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return None
    if np.any(np.asarray(s["n_left"]) > 0) or np.any(np.asarray(s["n_i"]) > 0):
        return None
    start = np.concatenate(
        [s["x_o_prev"], s["x_right_prev"], s["x_left_prev"], s["x_i_l"]]
    ).astype(float)
    end = np.concatenate(
        [s["x_o"], s["x_right"], s["x_left"], s["x_i_r"]]
    ).astype(float)
    watched = end > start
    events = np.asarray(s["x_o"], dtype=float)
    if not (watched.any() and events.size):
        return None
    return start[watched], end[watched], events


def order_of_counts(s: dict) -> str | None:
    """Where the counted events of the data split ``s`` are among the time
    watched: ``"last"`` (no stretch watched starts or ends after an event's
    interval does), ``"first"`` (none starts or ends before), ``"same"``
    (all are one stretch), or ``None``, also with no count or with right
    truncation. An event at a known time is an interval of no length.

    Examples
    --------
    Three weeks of counts, all of them in the first:

    >>> import numpy as np
    >>> from surpyval.recurrent.parametric._no_best_fit import (
    ...     order_of_counts,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> weeks = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
    >>> data = handle_xicn(
    ...     weeks, c=[2, 2, 2], n=[5, 0, 0], as_recurrent_data=True
    ... )
    >>> order_of_counts(data.split_for_nhpp_likelihood())
    'first'
    """
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return None
    n = np.concatenate([s["n_left"], s["n_i"]]).astype(float)
    if not np.any(n > 0):
        return None
    low = np.concatenate([s["x_left_prev"], s["x_i_l"]]).astype(float)
    high = np.concatenate([s["x_left"], s["x_i_r"]]).astype(float)
    exact = np.asarray(s["x_o"], dtype=float)
    begun, done = _watches(s)
    if not begun:
        return None
    low, high = np.r_[low[n > 0], exact], np.r_[high[n > 0], exact]
    last = max(begun) <= low.min() and max(done) <= high.min()
    first = min(begun) >= low.max() and min(done) >= high.max()
    if last and first:
        return "same"
    return "last" if last else "first" if first else None


def _watches(s: dict) -> tuple[Counter, Counter]:
    """The starts and the ends of the time watched in the data split ``s``,
    without those at which one row's stretch goes on as the next one's."""
    low = [s[k] for k in ("x_o_prev", "x_right_prev", "x_left_prev", "x_i_l")]
    high = [s[k] for k in ("x_o", "x_right", "x_left", "x_i_r")]
    starts = Counter(np.concatenate(low).astype(float).tolist())
    ends = Counter(np.concatenate(high).astype(float).tolist())
    return starts - ends, ends - starts


def one_watch(s: dict) -> bool:
    """Whether all the time watched in the data split ``s`` is one stretch,
    of one system or of each: with the scale at its best the log-likelihood
    is then concave in the shape, for counts too (see this module's
    docstring).

    Examples
    --------
    >>> from surpyval.recurrent.parametric._no_best_fit import one_watch
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> def split(x):
    ...     data = handle_xicn(
    ...         x, i=[1, 1, 2], c=[2] * 3, n=[1, 0, 2], as_recurrent_data=True
    ...     )
    ...     return data.split_for_nhpp_likelihood()
    >>> one_watch(split([[0, 3], [3, 8], [0, 8]]))
    True
    >>> one_watch(split([[0, 3], [3, 8], [0, 5]]))
    False
    """
    return all(len(ends) == 1 for ends in _watches(s))


def counted_rows(s: dict) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The start and end of every row's stretch in the data split ``s``, and
    the events counted in it (0 where they have a time, or there are none)."""
    low = [s[k] for k in ("x_left_prev", "x_i_l", "x_o_prev", "x_right_prev")]
    high = [s[k] for k in ("x_left", "x_i_r", "x_o", "x_right")]
    n = np.concatenate([s["n_left"], s["n_i"]]).astype(float)
    start = np.concatenate(low).astype(float)
    end = np.concatenate(high).astype(float)
    return start, end, np.append(n, np.zeros(start.size - n.size))


def gathered(s: dict) -> npt.NDArray:
    """The log-likelihoods that the data split ``s`` tends to as all of an
    intensity gathers at one place, its scale at the best: in each gap
    between the times in the data, in order, or where there are events with
    a time, at each of the times.

    In a gap, each stretch watched that spans it is expected to have the same
    number of events, and any other none: ``-inf`` where an event was counted
    in one of those. At the time of an event the rate has no limit: ``inf``
    where that explains them all.

    Examples
    --------
    Three events between 2 and 10, beside a system watched from 4 to 6 with
    none. The one event expected in each of the two is worse than the three
    in the first alone, before the other was watched or after:

    >>> from surpyval.recurrent.parametric._no_best_fit import gathered
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn(
    ...     [[2, 10], [4, 6]], i=[1, 2], c=[2, 2], n=[3, 0], tl=[2, 4],
    ...     as_recurrent_data=True,
    ... )
    >>> gathered(data.split_for_nhpp_likelihood()).round(4).tolist()
    [-1.4959, -3.5754, -1.4959]
    """
    start, end, n = counted_rows(s)
    exact = np.asarray(s["x_o"], dtype=float)
    cuts = np.unique(np.concatenate([start, end]))
    if exact.size:
        holds = np.all(exact[:, None] == cuts, axis=0)
        for a, b in zip(start[n > 0], end[n > 0]):
            holds &= (a <= cuts) & (cuts <= b)
        return np.where(holds, np.inf, -np.inf)
    spans = (start[:, None] <= cuts[:-1]) & (end[:, None] >= cuts[1:])
    total = float(n.sum())
    share = total / np.maximum(spans.sum(axis=0), 1)
    value = total * np.log(share) - total - float(np.sum(gammaln(n + 1)))
    return np.where(np.all(spans[n > 0], axis=0), value, -np.inf)


def limits_of_counts(s: dict, line: str | None) -> list[float]:
    """The log-likelihoods at the two ends of the shape, the scale at its
    best, of an intensity whose log is a straight line in ``line``, ``"time"``
    or ``"log time"``, for a data split ``s`` with counts over intervals. None
    with exact times alone, which :func:`power_law_edge` and
    :func:`log_linear_edge` settle, nor with right truncation."""
    if line is None or not has_counts(s):
        return []
    ends = gathered(s)
    first, last = float(ends[0]), float(ends[-1])
    start, end, n = counted_rows(s)
    if line == "log time" and np.all(start > 0):
        # The rate c / t, constant in the log of time
        exact = np.asarray(s["x_o"], dtype=float)
        span, total = np.log(end / start), float(n.sum()) + exact.size
        seen = n > 0
        first = total * np.log(total / span.sum()) - total
        first += float(np.sum(n[seen] * np.log(span[seen])))
        first -= float(np.sum(gammaln(n + 1)) + np.sum(np.log(exact)))
    return [first, last]


def has_counts(s: dict) -> bool:
    """Whether the data split ``s`` has events counted over intervals, and no
    right truncation."""
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return False
    return bool(np.any(counted_rows(s)[2] > 0))


def power_law_edge(s: dict) -> str | None:
    """The way the likelihood of a power law runs off on the data split
    ``s``: ``"end"`` (the shape grows without bound), ``"start"`` (it falls
    to 0), one of :func:`order_of_counts`, or ``None`` where there is a
    maximum, or the data are not judged.

    Examples
    --------
    Events soon after a late start fall faster than any power law:

    >>> from surpyval.recurrent.parametric._no_best_fit import (
    ...     power_law_edge,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn(
    ...     [5.1, 5.2, 5.5, 10], c=[0, 0, 0, 1], tl=5, as_recurrent_data=True
    ... )
    >>> power_law_edge(data.split_for_nhpp_likelihood())
    'start'
    """
    history = exact_history(s)
    if history is None:
        return order_of_counts(s)
    start, end, events = history
    if np.all(events == end.max()):
        return "end"
    if np.all(start > 0) and not _above_reciprocal_rate(start, end, events):
        return "start"
    return None


def log_linear_edge(s: dict) -> str | None:
    """As :func:`power_law_edge`, for an intensity whose log is a straight
    line in time: ``"end"`` (the slope grows without bound), ``"start"``
    (it falls without bound), one of :func:`order_of_counts` or ``None``.

    Examples
    --------
    >>> from surpyval.recurrent.parametric._no_best_fit import (
    ...     log_linear_edge,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn([10, 10], c=[0, 1], as_recurrent_data=True)
    >>> log_linear_edge(data.split_for_nhpp_likelihood())
    'end'
    """
    history = exact_history(s)
    if history is None:
        return order_of_counts(s)
    start, end, events = history
    if np.all(events == end.max()):
        return "end"
    if np.all(events == start.min()):
        return "start"
    return None


def reciprocal_rate_mean(
    start: npt.NDArray, end: npt.NDArray, events: npt.NDArray
) -> tuple[float, float]:
    """The events' mean log time, and that of the rate ``c / t`` over the
    stretches ``(start, end)``, all after time 0."""
    w, y = np.log(start), np.log(end)
    limit = np.sum(y * y - w * w) / (2.0 * np.sum(y - w))
    return float(np.mean(np.log(events))), float(limit)


def _above_reciprocal_rate(
    start: npt.NDArray, end: npt.NDArray, events: npt.NDArray
) -> bool:
    """Whether the events' mean log time is above that of the rate ``c /
    t``. In double precision where that settles it, and in ``_DIGITS``
    digits where the difference is no larger than its rounding."""
    # (in units of the last time: the logs are then near 0, and the
    # difference does not depend on the unit)
    last = end.max()
    w, y, v = np.log(start / last), np.log(end / last), np.log(events / last)
    span = float(np.sum(y - w))
    widest = 1.0 - float(w.min())
    if span > 0:
        slope = float(np.mean(v)) - float(np.sum((y - w) * (y + w))) / (
            2.0 * span
        )
        rounding = 1e-14 * widest * (1.0 + len(w) * widest / span)
        if abs(slope) > rounding:
            return slope > 0
    with localcontext() as context:
        context.prec = _DIGITS

        def logs(t: npt.NDArray) -> list[Decimal]:
            return [Decimal(float(u)).ln() for u in t]

        lo, hi, at = logs(start), logs(end), logs(events)
        total = sum((b - a for a, b in zip(lo, hi)), Decimal(0))
        square = sum((b * b - a * a for a, b in zip(lo, hi)), Decimal(0))
        exact = sum(at, Decimal(0)) / len(at) - square / (2 * total)
        return exact > _TIE


def least_squares_edge(q: npt.ArrayLike, d: npt.ArrayLike) -> str | None:
    """The way a least-squares curve runs off, for ``d`` events at each
    time ``q`` in the data (in order; the times on the model's own clock,
    where some may be equal): ``"one time"`` (there is only one after 0,
    and a curve of any shape passes through it), ``"level"`` (the MCF is
    the same at every time after 0), ``"last"`` (it is 0 before the last
    time) or ``None``. Times before 0, which ``CoxLewis`` takes, are not
    judged.

    Examples
    --------
    One event at 4 of a system watched to 9, and one at the end:

    >>> from surpyval.recurrent.parametric._no_best_fit import (
    ...     least_squares_edge,
    ... )
    >>> least_squares_edge([4.0, 9.0], [1, 0])
    'level'
    >>> least_squares_edge([4.0, 9.0], [0, 1])
    'last'
    >>> least_squares_edge([4.0, 9.0], [1, 1]) is None
    True
    """
    q, d = np.asarray(q, dtype=float), np.asarray(d, dtype=float)
    if np.any(q < 0):
        return None
    after = q > 0
    if not after.any() or np.all(q[after] == q.max()):
        return "one time"
    if not np.any(d[after][1:] > 0):
        return "level"
    if not np.any(d[q < q.max()] > 0):
        return "last"
    return None


def likelihood_message(
    name: str, shape: str, edge: str, s: dict, sooner: str
) -> str:
    """Why the ``name`` likelihood of the data split ``s`` has no maximum
    (an ``edge`` of :func:`power_law_edge` or :func:`log_linear_edge`), and
    what to do; ``shape`` is the parameter that runs off, and ``sooner`` how
    it does as the intensity moves to the start."""
    history = exact_history(s)
    if history is None:
        return _counts_message(name, shape, edge, s, sooner)
    start, end, events = history
    if edge == "end":
        why = (
            f"every event is at {end.max():.6g}, the latest time any system "
            f"was watched to, so the likelihood keeps rising as {shape} "
            "grows without bound"
        )
        fix = (
            "Fit HPP (a constant rate), or watch for longer, until some "
            "event comes before the end"
        )
    elif np.all(events == start.min()):
        why = (
            f"every event is at {start.min():.6g}, the earliest time any "
            f"system was watched, so the likelihood keeps rising as {shape} "
            "falls without bound"
        )
        fix = (
            "Fit HPP (a constant rate), or watch for longer, until some "
            "event comes after the start"
        )
    else:
        seen, limit = reciprocal_rate_mean(start, end, events)
        why = (
            "no system was watched from time 0, and the events come so soon "
            f"after the watch began (their mean log time, {seen:.6g}, is not "
            f"above the {limit:.6g} that a rate falling as 1 / t would give) "
            f"that the likelihood keeps rising as {shape} falls to 0"
        )
        fix = (
            "Fit CoxLewis or GoelOkumoto, whose rates can fall faster, or "
            "give each system's record from time 0 if there is one"
        )
    return (
        f"The {name} model has no maximum-likelihood fit to these data: "
        f"{why}. {fix}; or give the parameters priors, with fit_bayes."
    )


def _counts_message(
    name: str, shape: str, edge: str, s: dict, sooner: str
) -> str:
    """:func:`likelihood_message` for the edges of
    :func:`order_of_counts`, and ``"start"`` for counts
    (``_growth_proof.power_law_falls_to_0``)."""
    n = np.concatenate([s["n_left"], s["n_i"]]).astype(float)
    low = np.concatenate([s["x_left_prev"], s["x_i_l"]])[n > 0].min()
    high = np.concatenate([s["x_left"], s["x_i_r"]])[n > 0].max()
    more = "count the events in more, shorter intervals"
    if edge == "same":
        why = (
            f"all that was watched is one interval, {low:.6g} to {high:.6g}, "
            f"in which the events were only counted, so every {shape} fits "
            "them equally"
        )
        fix = f"Fit HPP (a constant rate), or {more}"
    elif edge == "start":
        why = (
            "no system was watched from time 0, and the events come so soon "
            f"after the watch began that no {name} curve is as likely as a "
            "rate falling as 1 / t, which the likelihood keeps rising to as "
            f"{shape} falls to 0"
        )
        fix = (
            "Fit CoxLewis or GoelOkumoto, whose rates can fall faster, or "
            "give each system's record from time 0 if there is one"
        )
    elif edge == "last":
        why = (
            f"every event was in the last interval watched, up to "
            f"{high:.6g}, so the likelihood keeps rising as {shape} grows "
            "without bound"
        )
        fix = f"Fit HPP (a constant rate), watch for longer, or {more}"
    else:
        why = (
            f"every event was in the first interval watched, from {low:.6g}, "
            f"so the likelihood keeps rising as {sooner}"
        )
        fix = f"To say how fast the events thin out, {more}"
    return (
        f"The {name} model has no maximum-likelihood fit to these data: "
        f"{why}. {fix}; or give the parameters priors, with fit_bayes."
    )


def least_squares_message(name: str, edge: str, level: float) -> str:
    """Why no ``name`` curve is the closest to the MCF by least squares (an
    ``edge`` of :func:`least_squares_edge`), and what to do. ``level`` is
    the MCF at the last time."""
    if edge == "one time":
        why = (
            "the data have one time only, and a curve of any shape passes "
            "through one point"
        )
    elif edge == "level":
        why = (
            "the mean cumulative function (MCF) is the same, "
            f"{level:.6g}, at every time in the data after 0 (no event comes "
            "after the first of them), and the sooner a curve rises to that "
            "and levels off, the closer it is"
        )
    else:
        why = (
            "the mean cumulative function (MCF) is 0 until the last time in "
            "the data, and the later a curve starts to rise, the closer it "
            "is"
        )
    fix = "Fit HPP (a constant rate), or watch for longer."
    if edge == "level":
        # (elsewhere every event is at the last time, and the likelihood
        # has no maximum either)
        fix = (
            "Fit by maximum likelihood (how='MLE'), which uses the whole "
            "time watched, or fit HPP (a constant rate)."
        )
    return (
        f"The {name} model has no least squares fit to these data: {why}, "
        f"so none is the closest. {fix}"
    )
