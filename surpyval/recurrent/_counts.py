"""What every ``count`` of a recurrent-event model shares: the reading of
the periods asked for, and the distribution of the number of events in
each."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes.result import interval_levels
from surpyval.utils.shapes import numeric_array
from surpyval.utils.validation import check_alpha_ci

#: The periods a printed count shows, before "... and n more".
_SHOWN = 10


def read_duration(duration: Any) -> "float | npt.NDArray":
    """The period's length, or an array of them, each its own period: a
    float for a scalar. Refused unless every one is positive and
    finite."""
    values = numeric_array(duration, "duration")
    bad = ~(np.isfinite(values) & (values > 0))
    if values.ndim == 0:
        if bad:
            raise ValueError(
                f"duration must be a positive, finite time; got "
                f"{float(values)!r}."
            )
        return float(values)
    if np.any(bad):
        raise ValueError(
            "Every duration must be a positive, finite time; "
            f"{int(bad.sum())} of the {values.size} are not (the first is "
            f"{float(values[bad][0])!r})."
        )
    return values


def read_periods(
    start: Any, end: Any, duration: Any, now: float, systems: Any
) -> "tuple[Any, Any, float]":
    """The starts and ends of the periods ``(start, end]`` (floats for one
    period given by scalars, otherwise arrays of one shape), and the
    number of systems: ``start`` is ``now`` if not given, and the end is
    given by ``end`` or by ``duration`` from the start."""
    if (end is None) == (duration is None):
        raise ValueError(
            "Give the period's end or its duration (one of them)."
        )
    given = {"start": now if start is None else start}
    if end is None:
        given["duration"] = duration
    else:
        given["end"] = end
    arrays = [numeric_array(v, name) for name, v in given.items()]
    try:
        first, last = np.broadcast_arrays(*arrays)
    except ValueError:
        shapes = " and ".join(
            f"{name} {a.shape}" for name, a in zip(given, arrays)
        )
        raise ValueError(
            "The periods do not pair up: give one value, or the same number "
            f"of them, for each of {shapes}."
        ) from None
    if end is None:
        last = first + last
    bad = ~(last > first)
    if np.any(bad):
        a, b = float(first[bad][0]), float(last[bad][0])
        which = (
            "The period must end after it starts"
            if bad.ndim == 0
            else f"Every period must end after it starts, and {bad.sum()} of "
            f"the {bad.size} do not"
        )
        raise ValueError(f"{which}; got ({a:g}, {b:g}].")
    if not float(systems) > 0:
        raise ValueError(f"systems must be positive; got {systems!r}.")
    if first.ndim == 0:
        return float(first), float(last), float(systems)
    return np.array(first), np.array(last), float(systems)


def period_means(
    cif: Callable[[npt.NDArray], npt.NDArray],
    start: Any,
    end: Any,
    systems: float,
) -> npt.NDArray:
    """The expected number of events in each period at each posterior
    point, ``(points, periods)`` (``(points,)`` for one period given by
    scalars), from ``cif``, the ``(points, len(x))`` cumulative
    intensities at the times ``x``."""
    values = cif(np.concatenate([np.ravel(start), np.ravel(end)]))
    half = values.shape[1] // 2
    # (inf - inf at a grid's edge, a point of no weight, which
    # CountPrediction leaves out)
    with np.errstate(invalid="ignore"):
        means: npt.NDArray = systems * (values[:, half:] - values[:, :half])
    return means[:, 0] if np.ndim(end) == 0 else means


class CountDistribution:
    """The distribution of the number of events in a period, or in each of
    several: the members every ``count`` result has.

    A result for one period (asked for with scalars) gives plain answers:
    ``mean`` a float, ``interval`` a pair. One for an array of periods,
    each its own and not a running total, gives ``mean`` the shape of the
    periods, ``pmf``, ``cdf`` and ``quantile`` that shape followed by the
    shape of what they are asked, and ``interval`` a last ``[lower,
    upper]`` axis.
    """

    #: The expected number of events.
    mean: Any
    #: The shape of the periods: ``()`` for one given by scalars.
    _periods: tuple = ()
    #: Each period's probabilities of 0, 1, 2, ... events, and of that many
    #: or fewer.
    _tables: "list[tuple[npt.NDArray, npt.NDArray]]"

    def _shaped(self, values: list) -> Any:
        """One value a period, in the shape of the periods: itself for a
        scalar period."""
        if self._periods == ():
            return values[0]
        return np.asarray(values, dtype=float).reshape(
            self._periods + np.shape(values)[1:]
        )

    def _each(
        self, one: "Callable[[npt.NDArray, npt.NDArray], Any]", asked: Any
    ) -> npt.NDArray:
        """``one(pmf, cdf)`` of every period, for the values ``asked``."""
        if self._periods == ():
            return one(*self._tables[0])  # type: ignore[no-any-return]
        rows = [one(*table) for table in self._tables]
        return np.asarray(rows, dtype=float).reshape(
            self._periods + np.shape(asked)
        )

    def pmf(self, k: npt.ArrayLike) -> npt.NDArray:
        """The probability of exactly ``k`` events."""
        k = np.asarray(k)

        def one(pmf: npt.NDArray, cdf: npt.NDArray) -> npt.NDArray:
            inside = (k >= 0) & (k < len(pmf)) & (k == np.floor(k))
            idx = np.clip(k, 0, len(pmf) - 1).astype(int)
            return np.asarray(np.where(inside, pmf[idx], 0.0), dtype=float)

        return self._each(one, k)

    def cdf(self, k: npt.ArrayLike) -> npt.NDArray:
        """The probability of ``k`` events or fewer."""
        at: npt.NDArray = np.floor(np.asarray(k, dtype=float))

        def one(pmf: npt.NDArray, cdf: npt.NDArray) -> npt.NDArray:
            idx = np.clip(at, 0, len(cdf) - 1).astype(int)
            past = np.where(np.isposinf(at), 1.0, self._past(cdf))
            return np.where(
                at < 0, 0.0, np.where(at >= len(cdf), past, cdf[idx])
            )

        return self._each(one, at)

    def _past(self, cdf: npt.NDArray) -> float:
        """The probability of a number of events no larger than one past
        the end of the table."""
        return 1.0

    def quantile(self, p: npt.ArrayLike) -> npt.NDArray:
        """The smallest count with at least probability ``p`` at or
        below it."""
        p = np.asarray(p, dtype=float)

        def one(pmf: npt.NDArray, cdf: npt.NDArray) -> npt.NDArray:
            at = np.searchsorted(cdf, p - 1e-12, side="left").astype(float)
            if self._past(cdf) < 1.0:
                at = np.where(at >= len(cdf), np.inf, at)[()]
            return at

        return self._each(one, p)

    def interval(self, alpha_ci: float = 0.05) -> Any:
        """A predictive interval for the count: its ``alpha_ci / 2`` and
        ``1 - alpha_ci / 2`` points (it holds the count with at least
        ``1 - alpha_ci`` probability). A pair for one period; a last
        ``[lower, upper]`` axis for several."""
        check_alpha_ci(alpha_ci)
        found = self.quantile(interval_levels(alpha_ci, "two-sided"))
        if self._periods == ():
            lo, hi = found
            return float(lo), float(hi)
        return found

    def _lines(self, title: str, line: "Callable[[tuple], str]") -> str:
        """The printed form of several periods: ``line(index)`` of each, up
        to ``_SHOWN``."""
        index = list(np.ndindex(self._periods))
        lines = [f"{title} {len(index)} periods:"]
        lines += ["  " + line(at) for at in index[:_SHOWN]]
        if len(index) > _SHOWN:
            lines.append(f"  ... and {len(index) - _SHOWN} more")
        return "\n".join(lines)
