"""Whether a growth curve with one shape has a best fit, and whether a fit is
it, both proven by a ceiling over every shape (``_shape_cover``, which has
the argument).

The models are ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``,
``MusaOkumoto``, ``CrowAMSAA``, ``Duane`` and ``CoxLewis``, and any of them on
testing effort (``EffortClock``): the likelihood of failures by effort is that
by time, but for the effort's rate at each failure, which no parameter moves.
The data are any but right truncated: failures with a time, counts over
intervals, late entry, breaks, and systems watched over different times.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from ._no_best_fit import order_of_counts
from ._shape_cover import (
    Bent,
    Chart,
    Closeness,
    Steep,
    Tilted,
    Watch,
    below_the_near_ends,
    cover,
    gap_of,
    watch_of,
)

#: The models with a rate ``h(t) exp(s z(t))``: the clock ``z``, and whether
#: ``h`` is ``-z`` (``_shape_cover.Tilted``).
_TILTED = {
    "GoelOkumoto": (("falling", False),),
    "YamadaDelayedS": (("falling", True),),
    "RayleighDefects": (("square", False),),
    "CrowAMSAA": (("log", False),),
    "Duane": (("log", False),),
    "CoxLewis": (("falling", False), ("rising", False)),
}
#: How much of the MCF's sum of squares a least-squares fit may be off by.
CLOSE_WITHIN = 1e-9


class Answer(NamedTuple):
    """Whether there is a best fit, and why."""

    #: ``None`` where it is not known.
    exists: bool | None
    reason: str


def _one_shape(dist: Any) -> tuple[Any, str] | None:
    """The model whose curve ``dist`` has, and its kind, where it is one of
    those here."""
    from ._change_point_region import _kind
    from .clocks import EffortClock

    base = dist.base if type(dist) is EffortClock else dist
    kind = _kind(base)
    ours = type(base).__module__.startswith("surpyval.recurrent.parametric.")
    if not ours or (kind != "MusaOkumoto" and kind not in _TILTED):
        return None
    return base, kind


def _charts(kind: str, watch: Watch) -> list[Chart]:
    """Every shape of the model ``kind``."""
    if kind == "MusaOkumoto":
        return [
            Chart(Bent(watch), 1.0, True),
            Chart(Steep(watch), 1.0, True),
        ]
    # (a constant rate is a Cox-Lewis, and a limit of the others)
    limit = kind != "CoxLewis"
    return [
        Chart(Tilted(watch, clock, weighted), np.inf, limit)
        for clock, weighted in _TILTED[kind]
    ]


def _shape_of(kind: str, params: NDArray, last: float) -> tuple[int, float]:
    """The chart and the shape of the ``params`` of the model ``kind``."""
    if kind == "MusaOkumoto":
        bend = float(np.exp(np.log(params).sum() + np.log(last)))
        return (0, bend) if bend <= 1 else (1, 1.0 / bend)
    if kind == "CrowAMSAA":
        return 0, float(params[1])
    if kind == "Duane":
        return 0, float(params[0])
    if kind == "RayleighDefects":
        return 0, float((last / params[1]) ** 2)
    rate = float(params[1]) * last
    if kind == "CoxLewis":
        return (1, rate) if rate >= 0 else (0, -rate)
    return 0, rate


def _params_at(kind: str, at: tuple[int, float], last: float) -> NDArray:
    """The model's parameters at a shape, to any scale."""
    chart, s = at
    if kind == "MusaOkumoto":
        return np.array([(s if chart == 0 else 1.0 / s) / last, 1.0])
    if kind == "CrowAMSAA":
        return np.array([last, s])
    if kind == "Duane":
        return np.array([s, last**-s])
    if kind == "RayleighDefects":
        return np.array([1.0, last / np.sqrt(s)])
    if kind == "CoxLewis":
        # (1 at the last time where it rises)
        return np.array([-s, s / last] if chart else [0.0, -s / last])
    return np.array([1.0, s / last])


def _expected(base: Any, watch: Watch, params: NDArray) -> float:
    """The events that the curve expects over all that was watched."""
    rise = base.cif(watch.end * watch.last, *params)
    rise = rise - base.cif(watch.start * watch.last, *params)
    return float(rise @ watch.times)


def _value(chart: Chart, s: float) -> float:
    C, D = chart.of.values(np.array([s]))
    return float(C.at[0] - D.at[0])


class _Fit(NamedTuple):
    """A likelihood, its charts, and a fit's value there."""

    base: Any
    kind: str
    watch: Watch
    charts: list[Chart]


def _likelihood(dist: Any, data: Any) -> _Fit | None:
    known = _one_shape(dist)
    if known is None:
        return None
    s = data.split_for_nhpp_likelihood()
    watch = watch_of(dist._on_clock(s))
    if watch is None or np.any(watch.start < 0):
        return None
    base, kind = known
    if kind in ("CrowAMSAA", "Duane") and np.any(watch.x == 0):
        return None
    return _Fit(base, kind, watch, _charts(kind, watch))


def is_judged(dist: Any, data: Any) -> bool:
    """Whether :func:`prove_shape` is of the model ``dist`` and ``data``."""
    return _likelihood(dist, data) is not None


def prove_shape(
    dist: Any, data: Any, params: Any
) -> tuple[float | None, NDArray | None] | None:
    """The most that the log-likelihood of any curve of the model ``dist`` on
    ``data`` (an ``EventHistoryData``) can be above that of ``params``, and
    ``None``; or ``None`` and the parameters of a curve that is more likely,
    where one is more than 1e-6 above; or ``(None, None)`` where neither
    could be shown. ``None`` for a model or data that are not judged here.

    Examples
    --------
    Counts from two systems watched over different times:

    >>> from surpyval.recurrent import GoelOkumoto
    >>> from surpyval.recurrent.parametric._growth_proof import prove_shape
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn(
    ...     [[0, 2], [2, 6], [0, 3]], i=[1, 1, 2], c=[2] * 3, n=[5, 3, 6],
    ...     as_recurrent_data=True,
    ... )
    >>> model = GoelOkumoto.fit(data)
    >>> gap, better = prove_shape(GoelOkumoto, data, model.params)
    >>> 0 <= gap < 1e-6, better is None
    (True, True)
    """
    fit = _likelihood(dist, data)
    if fit is None:
        return None
    params = np.asarray(params, dtype=float)
    n = fit.watch.n
    with np.errstate(all="ignore"):
        chart, s = _shape_of(fit.kind, params, fit.watch.last)
        off = _expected(fit.base, fit.watch, params) / n - 1.0
        value = _value(fit.charts[chart], s) - n * (off - float(np.log1p(off)))
        if not np.isfinite(value):
            return None, None
        found = cover(fit.charts, value, PROVEN_WITHIN, (chart, s))
        if found is None:
            return None, None
        if found.better is not None:
            better = _scaled(fit, found.better)
            # (a shape that no parameters have, in floating point)
            usable = np.all(np.isfinite(better)) and _held(fit, better)
            return None, better if usable else None
    size = float(np.sum(fit.watch.counts)) + fit.watch.x.size + abs(value)
    return gap_of(found.top, value, size), None


def _held(fit: _Fit, params: NDArray) -> bool:
    """Whether ``params``, as numbers, expect as many events as there are."""
    expected = _expected(fit.base, fit.watch, params)
    return bool(abs(expected - fit.watch.n) < 1e-6 * fit.watch.n)


def _scaled(fit: _Fit, at: tuple[int, float]) -> NDArray:
    """The parameters at a shape, the scale at its best."""
    from ._change_point_region import _AMPLITUDE

    params = _params_at(fit.kind, at, fit.watch.last)
    times = fit.watch.n / np.float64(_expected(fit.base, fit.watch, params))
    return np.array(_AMPLITUDE[fit.kind][1](params, times), dtype=float)


def best_answer(dist: Any, data: Any) -> Answer:
    """Whether some curve of the model ``dist`` is the most likely on ``data``
    (an ``EventHistoryData``), as an :class:`Answer`.

    ``True`` where a curve is found that is more likely than every limit the
    model has as its parameters run off: the likelihood is continuous between
    them, and so has a highest point. ``False`` where a limit is proven to be
    more likely than any curve. A few data are left, such as those where the
    best curve does it all at once, but no test says so.

    Examples
    --------
    >>> from surpyval.recurrent import MusaOkumoto
    >>> from surpyval.recurrent.parametric._growth_proof import best_answer
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> def answer(x):
    ...     c = [0] * (len(x) - 1) + [1]
    ...     data = handle_xicn(x, c=c, as_recurrent_data=True)
    ...     return best_answer(MusaOkumoto, data).exists
    >>> answer([1, 2, 4, 9, 20]), answer([5, 12, 16, 19, 20])
    (True, False)
    """
    fit = _likelihood(dist, data)
    if fit is None:
        return Answer(None, "the model, or right truncation, is not judged")
    s = dist._on_clock(data.split_for_nhpp_likelihood())
    edge = dist._likelihood_edge(s)
    if edge is None and order_of_counts(s) == "same":
        edge = "same"
    if edge == "same":
        return Answer(False, "every shape fits equally: there is no one best")
    if edge is not None:
        return Answer(False, f"the likelihood rises to an end ({edge})")
    with np.errstate(all="ignore"):
        limits = _limits(fit)
        top = max(_highest(chart) for chart in fit.charts)
        most = max(limits.values(), default=-np.inf)
        if top > most + 1e-11 * (1.0 + abs(top)):
            return Answer(True, "a curve is more likely than every limit")
        if below_the_near_ends(fit.charts):
            return Answer(False, "the limit is more likely than any curve")
    return Answer(None, "a limit is as likely as any curve that was found")


def no_best_curve(dist: Any, data: Any) -> bool:
    """Whether it is proven that a limit of the model ``dist`` is more likely
    on ``data`` than any of its curves, by a ceiling over them all."""
    return _below_a_limit(_likelihood(dist, data))


def power_law_falls_to_0(s: dict) -> bool:
    """Whether the likelihood of a power law on the data split ``s``, with
    counts over intervals and every system watched from after time 0, is
    proven to be below that of the rate ``c / t`` at every shape: it then
    rises as the shape falls to 0.

    Examples
    --------
    >>> from surpyval.recurrent.parametric._growth_proof import (
    ...     power_law_falls_to_0,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> def falls(n):
    ...     data = handle_xicn(
    ...         [[2, 3], [3, 9], [2, 5]], i=[1, 1, 2], c=[2] * 3, n=n, tl=2,
    ...         as_recurrent_data=True,
    ...     )
    ...     return power_law_falls_to_0(data.split_for_nhpp_likelihood())
    >>> falls([5, 1, 2]), falls([5, 9, 2])
    (True, False)
    """
    from .crow_amsaa import CrowAMSAA

    watch = watch_of(s)
    if watch is None or not watch.counts.size or np.any(watch.start <= 0):
        return False
    charts = _charts("CrowAMSAA", watch)
    return _below_a_limit(_Fit(CrowAMSAA, "CrowAMSAA", watch, charts))


def _below_a_limit(fit: _Fit | None) -> bool:
    if fit is None:
        return False
    with np.errstate(all="ignore"):
        return below_the_near_ends(fit.charts)


def no_closest_curve(dist: Any, data: Any) -> bool:
    """Whether it is proven that no curve of the model ``dist`` is as close to
    the MCF, by least squares, as one that the model only tends to.

    Examples
    --------
    >>> from surpyval.recurrent import GoelOkumoto
    >>> from surpyval.recurrent.parametric._growth_proof import (
    ...     no_closest_curve,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> def none(x):
    ...     return no_closest_curve(
    ...         GoelOkumoto, handle_xicn(x, as_recurrent_data=True)
    ...     )
    >>> none([5, 8, 9, 10]), none([1, 2, 4, 9])
    (True, False)
    """
    found = _closeness(dist, data)
    if found is None:
        return False
    with np.errstate(all="ignore"):
        return below_the_near_ends(found[-1])


def best_curve(dist: Any, data: Any) -> NDArray | None:
    """The parameters of the most likely curve found over every shape of the
    model ``dist``, to start a search from (``None`` where it is not
    judged)."""
    fit = _likelihood(dist, data)
    if fit is None:
        return None
    with np.errstate(all="ignore"):
        found = [(*_top_of(chart), k) for k, chart in enumerate(fit.charts)]
        _, s, k = max(found)
        params = _scaled(fit, (k, s))
    return params if np.all(np.isfinite(params)) else None


def another_best(dist: Any, model: Any) -> NDArray | None:
    """The parameters of a second curve that is as likely as ``model``'s, the
    best there is, to 1e-6: another peak of the likelihood, over a grid of
    every shape. ``None`` where none is found, or the model is not judged.

    Examples
    --------
    Two failures between 1 and 3 in one system, and 6 and 3 by 5 in two
    others: a curve can expect 2 and 4.5 as it slows, or as it speeds up.

    >>> from surpyval.recurrent import RayleighDefects
    >>> from surpyval.recurrent.parametric._growth_proof import another_best
    >>> model = RayleighDefects.fit(
    ...     [[1, 3], [0, 5], [0, 5]], i=[1, 2, 3], c=[2] * 3, n=[2, 6, 3],
    ...     tl=[1, 0, 0],
    ... )
    >>> other = another_best(RayleighDefects, model)
    >>> for K, c in sorted([model.params.tolist(), other.tolist()]):
    ...     print(round(K, 2), round(c, 2))
    4.5 0.79
    6.18 3.1
    """
    from surpyval.utils.model_data import event_data

    data = event_data(model)
    fit = None if data is None else _likelihood(dist, data)
    if fit is None:
        return None
    with np.errstate(all="ignore"):
        k, s = _shape_of(fit.kind, np.asarray(model.params), fit.watch.last)
        best = _value(fit.charts[k], s)
        for j, chart in enumerate(fit.charts):
            of = chart.of
            unit = of.unit if chart.upto == np.inf else 1.0
            at = unit * 2.0 ** np.arange(-30.0, 40.0, 0.125)
            at = at[at <= chart.upto]
            C, D = of.values(at)
            value = C.at - D.at
            peaks = np.flatnonzero(
                (value[1:-1] > value[:-2] + 1e-12)
                & (value[1:-1] > value[2:] + 1e-12)
            )
            for i in (peaks + 1).tolist():
                there = at[i - 1 : i + 2]
                for _ in range(8):
                    there = np.linspace(there[0], there[-1], 33)
                    C, D = of.values(there)
                    m = int(np.clip(np.argmax(C.at - D.at), 1, 31))
                    top = float(C.at[m] - D.at[m])
                    there = there[m - 1 : m + 2]
                apart = j != k or abs(float(there[1]) / s - 1.0) > 1e-2
                if apart and top > best - PROVEN_WITHIN:
                    params = _scaled(fit, (j, float(there[1])))
                    return params if np.all(np.isfinite(params)) else None
    return None


def _limits(fit: _Fit) -> dict[str, float]:
    """What the likelihood tends to as the shape goes to each end that is no
    curve of the model."""
    out = {}
    for k, chart in enumerate(fit.charts):
        if chart.limit and not chart.of.open:
            out[f"near {k}"] = _value(chart, 0.0)
        elif chart.of.open and not (
            fit.watch.x.size or np.any(fit.watch.low > 0)
        ):
            # Every event was counted from time 0: all at once, there
            begun = fit.watch.start == 0
            J = float(fit.watch.times[begun].sum())
            out[f"near {k}"] = -fit.watch.n * float(np.log(J))
        if chart.upto == np.inf:
            of = chart.of
            first = of.all_top.max()
            if not of.exact and np.all(of.top == first):
                J = float(of.times[of.all_top == first].sum())
                out[f"far {k}"] = -of.n * float(np.log(J))
    return out


def _highest(chart: Chart) -> float:
    """The greatest value found on a chart."""
    return _top_of(chart)[0]


def _top_of(chart: Chart) -> tuple[float, float]:
    """The greatest value found on a chart, by a grid that is made finer about
    its best, and the shape it is at."""
    of = chart.of
    if chart.upto == np.inf:
        s = of.unit * 2.0 ** np.arange(-30.0, 40.0, 0.25)
    else:
        s = chart.upto * 2.0 ** np.arange(-40.0, 0.01, 0.25)
    for _ in range(4):
        C, D = of.values(s)
        value = C.at - D.at
        value[~np.isfinite(value)] = -np.inf
        k = int(np.argmax(value))
        best = float(value[k]), float(s[k])
        s = np.linspace(s[max(k - 1, 0)], s[min(k + 1, s.size - 1)], 33)
    return best


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------
def _closeness(dist: Any, data: Any) -> tuple | None:
    """The kind of the model ``dist``, the MCF of ``data`` after time 0 with
    its times over the last, that last time, and the charts of ``Q``."""
    known = _one_shape(dist)
    if known is None or np.isfinite(np.asarray(data.tr, dtype=float)).any():
        return None
    q, r, d = data.to_xrd()
    y = np.cumsum(d / r)
    t = np.asarray(dist._curve_times(q), dtype=float)
    after = t > 0
    if np.any(t < 0) or not after.any() or not y[-1] > 0:
        return None
    t, y, last = t[after], y[after], float(t.max())
    none, one = np.zeros(0), np.ones(1)
    whole = Watch(none, none, none, none, np.zeros(1), one, one, last)
    charts = [
        chart._replace(of=Closeness(chart.of, t / last, y))
        for chart in _charts(known[1], whole)
    ]
    return known[1], t, y, last, charts


def prove_closest(
    dist: Any, data: Any, params: Any
) -> tuple[float | None, NDArray | None] | None:
    """:func:`prove_shape` for a least-squares fit: the most that the squared
    distance of any curve to the MCF can be below that of ``params``, at most
    ``CLOSE_WITHIN`` of the MCF's sum of squares; or the parameters of a
    closer curve.

    Examples
    --------
    >>> from surpyval.recurrent import MusaOkumoto
    >>> from surpyval.recurrent.parametric._growth_proof import prove_closest
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x, c = [1, 2, 4, 9, 20], [0, 0, 0, 0, 1]
    >>> data = handle_xicn(x, c=c, as_recurrent_data=True)
    >>> model = MusaOkumoto.fit(x, c=c, how="MSE")
    >>> less, closer = prove_closest(MusaOkumoto, data, model.params)
    >>> 0 <= less < 1e-7, closer is None
    (True, True)
    """
    from ._change_point_region import _AMPLITUDE

    found = _closeness(dist, data)
    if found is None:
        return None
    kind, t, y, last, charts = found
    params = np.asarray(params, dtype=float)
    base = getattr(dist, "base", dist)
    square = float(y @ y)
    with np.errstate(all="ignore"):
        error = float(np.sum((base.cif(t, *params) - y) ** 2))
        if not np.isfinite(error):
            return None, None
        # exp(2 Q) is what the curve takes off the sum of squares
        value = 0.5 * float(np.log(max(square - error, 1e-300)))
        margin = 0.5 * CLOSE_WITHIN * square / max(square - error, 1e-300)
        at = _shape_of(kind, params, last)
        answer = cover(charts, value, margin, at)
        if answer is None:
            return None, None
        if answer.better is None:
            less = error - (square - float(np.exp(2.0 * answer.top)))
            return max(less, 0.0), None
        better = _params_at(kind, answer.better, last)
        curve = base.cif(t, *better)
        times = float((curve @ y) / (curve @ curve))
        better = np.array(_AMPLITUDE[kind][1](better, times), dtype=float)
    return None, better if np.all(np.isfinite(better)) else None
