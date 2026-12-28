"""Shared likelihood machinery for parametric regression fitters.

All of SurPyval's parametric regression models (proportional hazards,
proportional odds, accelerated failure time and accelerated life /
parameter substitution) share the same observation model: each row may be
observed, right/left/interval censored, and additionally left, right or
interval truncated. The only thing that differs between the models is how
the covariates ``Z`` enter the distribution functions.

``regression_neg_ll`` therefore expresses the negative log-likelihood purely
in terms of a ``model`` object that exposes the covariate-aware functions
``log_df``, ``log_sf``, ``log_ff`` and ``ff`` (all with the signature
``(x, Z, *params)``). This keeps the censoring and truncation handling in a
single, well-tested place rather than duplicated — and subtly inconsistent —
across each fitter.
"""

from collections.abc import Callable
from typing import Any

import numpy as onp
import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric._rate_across import where_it_changes
from surpyval.univariate.parametric._since_entry import (
    AS_IT_WAS,
    Life,
    is_huge,
    ll_given_windows,
    ways_of,
    without,
)
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    ParametricFitter,
    log1mexp,
    unboxed,
)
from surpyval.utils.share_window import FEW_DIGITS
from surpyval.utils.surpyval_data import SurpyvalData

# Smallest positive float; used to floor probability masses so that
# ``log`` stays finite for impossible (zero-width) intervals.
_TINY = np.finfo(float).tiny

_EPS = float(np.finfo(float).eps)

#: The log of the smallest number there is, 4.9e-324: a log below it was not
#: taken of a double.
_LOG_LEAST = -744.45

#: A distribution's function at the rows of some of the windows: called
#: with times and which windows they are of.
AtRows = Callable[[npt.NDArray, npt.NDArray], Any]
#: Such a function by its name (``"ff"``, ``"log_sf"``, ...).
Functions = Callable[[str], AtRows]


def _put(values: Any, rows: npt.NDArray, others: Boxable) -> Boxable:
    """``others`` with ``values``, one for each true of ``rows``, there."""
    at = onp.where(rows, onp.cumsum(rows) - 1, 0)
    return np.where(rows, values[at], others)


def _window_forms(
    lower: npt.NDArray, upper: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Which windows, by the ``F`` of their two ends, :func:`log_window`
    does not take from the difference: those above the median, those too
    far down the lower tail for ``F``, and the narrow ones."""
    window = upper - lower
    # (each written so that a nan is not one of these, and stays a nan)
    tail = lower > 0.5
    narrow = ~tail & (window < FEW_DIGITS * upper)
    narrow &= upper > _TINY / FEW_DIGITS
    # (an ``F(low)`` below the normal range has few digits, or is 0 where
    # its own function gave up, at 5e-311 say: nothing to one of 1e-290, and
    # as much as all of one of 1e-308)
    lost = (lower < _TINY) & (upper < _TINY / _EPS)
    small = ~(tail | narrow) & ((window < _TINY) | lost)
    return tail, small, narrow


def log_window(
    low: npt.NDArray,
    high: npt.NDArray,
    functions: Functions,
    start: float = -np.inf,
) -> Boxable:
    """The log probability of each window ``(low, high]``, both ends
    finite, to nearly the digits that the functions have, by the rule of
    the univariate fits (``ParametricFitter._window_log_probs``):

    - up to the median, the difference ``F(high) - F(low)``;
    - above it (``F(low) > 1/2``), where the two are next to 1 and their
      difference loses its digits and then is 0, ``log S(low) + log(1 -
      S(high) / S(low))``;
    - where the difference is below the normal range far down the lower
      tail, ``log F(high) + log(1 - F(low) / F(high))``.

    A difference that was 0 used to be floored at the smallest normal
    float in every case: a unit far past the others counted for a constant
    708, however unlikely the parameters made it, and the fit no longer
    saw it (an ExponentialPH rate 22% too high, called "verified").

    A window that holds so few of the units that its two ends still share
    half of their digits or more, or all of them, has ``S(high) / S(low)``
    from the hazard in its middle times its width, and ``F(low) /
    F(high)`` from the reversed hazard (:func:`_across`). One whose
    probability no form has (``log F`` is -inf too) stays at the floor.

    A window that opens at or below ``start``, the start of the
    distribution's support, is ``F(high)``: ``F(low)`` is 0 there, and is
    not evaluated, as its slope can be a nan (``0 * log 0`` in a
    Weibull's), which left the search without a gradient.

    ``functions`` gives the distribution's by name. Each is called as
    ``f(x, rows)`` with the times of the windows ``rows`` (positions), so
    that a form is evaluated only where it is used: autograd then meets no
    infinity from the others."""
    ff = functions("ff")
    every = onp.arange(low.shape[0])
    opens = low > start
    window = upper = ff(high, every)
    lower: Boxable = onp.zeros(low.shape[0])
    if opens.all():
        lower = ff(low, every)
        window = upper - lower
    elif opens.any():
        rows = onp.flatnonzero(opens)
        lower = _put(ff(low[rows], rows), opens, lower)
        window = upper - lower
    tail, small, narrow = _window_forms(unboxed(lower), unboxed(upper))
    others = tail | small | narrow
    out = np.log(np.where(others, _TINY, window))
    if tail.any() or narrow.any():
        both = tail | narrow
        rows = onp.flatnonzero(both)
        out = _put(
            _log_window_from_sf(
                low[rows], high[rows], rows, functions, narrow[rows], start
            ),
            both,
            out,
        )
    if small.any():
        rows = onp.flatnonzero(small)
        out = _put(
            _log_lower_window(low[rows], high[rows], rows, functions, start),
            small,
            out,
        )
    return out


def _log_window_from_sf(
    low: npt.NDArray,
    high: npt.NDArray,
    rows: npt.NDArray,
    functions: Functions,
    narrow: npt.NDArray,
    start: float,
) -> Boxable:
    """:func:`log_window` for windows above the median, and for those
    known to be ``narrow``."""
    log_sf = functions("log_sf")
    at_low = log_sf(low, rows)
    # (no unit is still running at ``low``: nor does one fail after it)
    none = onp.isneginf(unboxed(at_low))
    gap = at_low - np.where(none, 0.0, log_sf(high, rows))
    narrow = ~none & (narrow | _few(gap, at_low))
    if narrow.any():
        plain = getattr(functions, "plain", None)
        across = _across(
            low[narrow],
            high[narrow],
            rows[narrow],
            functions("hf"),
            start,
            None if plain is None else plain("hf"),
        )
        gap = _put(across, narrow, gap)
    return at_low + log1mexp(np.where(none, 1.0, gap))


def _few(gap: Boxable, of: Boxable) -> npt.NDArray:
    """Whether the difference ``gap`` of two logs, the higher ``of``, has
    lost some half of its digits, or all of them."""
    return unboxed(gap) <= FEW_DIGITS * onp.abs(unboxed(of))


def _across(
    low: npt.NDArray,
    high: npt.NDArray,
    rows: npt.NDArray,
    rate: AtRows,
    start: float,
    plain: AtRows | None = None,
) -> Boxable:
    """What a hazard ``rate`` gathers across windows that hold next to
    none of the units: the rate in the middle times the width. Such a
    window can still be wide in time, under a law so flat that it spreads
    the units over many powers of ten: its hazard is then the same per
    unit of ``log t``, so for lives that start at 0 the middle and the
    width are those of ``log t``. (By the hazard at the middle time, a
    window from ``t`` to ``5 t`` was a sixth too unlikely, and a
    LogNormalPO with a sigma of 1e13 on 20 truncated lives had a
    log-likelihood 3.99 too high.)

    That is for a rate that hardly changes across the window. Where it does,
    it is added up over as many pieces as that takes (``_rate_across``): a
    Gompertz whose hazard falls by many powers of ten in a window had a
    chance above 1 there, and a log-likelihood of 67.6 for units that were
    only seen running or found failed."""
    by_log = start >= 0
    if by_log:
        middle = onp.sqrt(low) * onp.sqrt(high)
        width = middle * onp.log1p((high - low) / low)
    else:
        middle, width = low + 0.5 * (high - low), high - low
    return where_it_changes(
        rate(middle, rows) * width, low, high, rows, rate, by_log, plain
    )


def _reversed_hazard(functions: Functions) -> AtRows:
    """``f / F`` far down the lower tail: from the logs of both that the
    distribution has of its own there, where it has them."""
    try:
        log_df, log_ff = functions("_log_df_far"), functions("_log_ff_far")
    except (AttributeError, KeyError):
        log_df, log_ff = functions("log_df"), _deep_log_ff(functions)
    return lambda x, rows: np.exp(log_df(x, rows) - log_ff(x, rows))


def _log_lower_window(
    low: npt.NDArray,
    high: npt.NDArray,
    rows: npt.NDArray,
    functions: Functions,
    start: float,
) -> Boxable:
    """:func:`log_window` for windows too far down the lower tail for
    ``F``."""
    log_ff = _deep_log_ff(functions)

    def has_log(x: npt.NDArray, of: npt.NDArray) -> npt.NDArray:
        with onp.errstate(divide="ignore", invalid="ignore"):
            return onp.isfinite(unboxed(log_ff(x, of)))

    reversed_hazard = _reversed_hazard(functions)
    floor = onp.full(rows.shape, onp.log(_TINY))
    have = has_log(high, rows)
    if not have.any():
        return floor
    at_high = _put(log_ff(high[have], rows[have]), have, floor)
    both = have & (low > start)
    both[both] = has_log(low[both], rows[both])
    if not both.any():
        return at_high
    gap = at_high - _put(log_ff(low[both], rows[both]), both, floor)
    narrow = both & _few(gap, at_high)
    if narrow.any():
        plain = getattr(functions, "plain", None)
        across = _across(
            low[narrow],
            high[narrow],
            rows[narrow],
            reversed_hazard,
            start,
            None if plain is None else _reversed_hazard(plain),
        )
        gap = _put(across, narrow, gap)
    inside = log1mexp(np.where(both, gap, 1.0))
    return at_high + np.where(both, inside, 0.0)


#: A model's functions far down the lower tail, and the distribution's own
#: that each is from.
OWN_FORMS = {"_log_ff_far": "log_ff", "_log_df_far": "log_df"}


def has_own(dist: Any, name: str) -> bool:
    """Whether ``dist`` has a ``log_ff`` or ``log_df`` (``name``) of its own,
    which keeps its digits where ``F`` or the density underflows, and not
    the log of it."""
    own = getattr(type(dist), name, None)
    return own is not None and own is not getattr(ParametricFitter, name)


def _has_far(functions: Functions) -> bool:
    """Whether the model has ``log F`` where ``F`` underflows, from its
    distribution (``_log_ff_far``)."""
    try:
        functions("_log_ff_far")
    except (AttributeError, KeyError):
        return False
    return True


def _deep_log_ff(functions: Functions) -> AtRows:
    """``log F``, with the model's ``_log_ff_far`` where it has one and ``F``
    is below the normal range: its own ``log_ff``, a log taken of ``F``, has
    few digits there or is -inf.

    A window whose probability was still known to the distribution, e^-1791
    say, stood at the floor, a constant 708. The row then had no slope, so
    that a search could end where it was the most unlikely, and the proof of
    a maximum took that constant for the likelihood."""
    log_ff = functions("log_ff")
    if not _has_far(functions):
        return log_ff
    far = functions("_log_ff_far")

    def value(x: npt.NDArray, rows: npt.NDArray) -> Boxable:
        with onp.errstate(divide="ignore", invalid="ignore"):
            plain = log_ff(x, rows)
        # (a nan is not one of these, and stays a nan)
        deep = unboxed(plain) <= onp.log(_TINY)
        if not deep.any():
            return plain
        # (each evaluated only at its own rows, for autograd's sake)
        out = _put(far(x[deep], rows[deep]), deep, onp.zeros(rows.shape))
        if deep.all():
            return out
        return _put(log_ff(x[~deep], rows[~deep]), ~deep, out)

    return value


def log_window_error(
    low: npt.NDArray,
    high: npt.NDArray,
    functions: Functions,
    start: float = -np.inf,
) -> npt.NDArray:
    """How far off each of :func:`log_window`'s values can be by rounding
    in the form it is taken in: a few units in the last place of what a
    difference is taken of, over the difference. ``inf`` where no form has
    the window's probability, which is then a floor and no likelihood. (The
    rounding of a log by its own size, as of any other row's, is not
    counted.)"""
    unit = 4.0 * onp.finfo(float).eps
    every = onp.arange(low.shape[0])

    def at(name: str, x: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
        by = _deep_log_ff(functions) if name == "log_ff" else functions(name)
        return onp.asarray(by(x[rows], rows), dtype=float)

    def of_logs(
        higher: npt.NDArray, lower: npt.NDArray, by_rate: Any
    ) -> npt.NDArray:
        # (of ``log(1 - exp(-gap))``; none where the lower end is far below,
        # and ``by_rate`` where the gap is by a hazard)
        gap = higher - lower
        size = onp.abs(higher) + onp.abs(lower)
        off = unit * size / onp.expm1(onp.minimum(gap, 700.0))
        off = onp.where(gap > 700.0, 0.0, off)
        off = onp.where(_few(gap, higher), by_rate, off)
        return onp.where(onp.isfinite(higher), off, onp.inf)

    with onp.errstate(all="ignore"):
        upper, lower = at("ff", high, every), onp.zeros(low.shape[0])
        opens = onp.flatnonzero(low > start)
        if opens.size:
            lower[opens] = at("ff", low, opens)
        tail, small, narrow = _window_forms(lower, upper)
        # (``F`` far down its tail is an exponential, known to as many
        # units as its exponent is large)
        units = unit * (1.0 - onp.log(upper))
        out = units * onp.where(narrow, 1.0, upper / (upper - lower))
        rows = onp.flatnonzero(tail)
        if rows.size:
            out[rows] = of_logs(
                at("log_sf", low, rows), at("log_sf", high, rows), unit
            )
        rows = onp.flatnonzero(small)
        if rows.size:
            below = onp.full(rows.size, -onp.inf)
            inside = low[rows] > start
            if inside.any():
                below[inside] = at("log_ff", low, rows[inside])
            above = at("log_ff", high, rows)
            out[rows] = of_logs(above, below, unit * (1.0 - above))
            # (a log taken of an ``F`` below the normal range has the few
            # digits that such a number has)
            steps = onp.finfo(float).smallest_subnormal / upper[rows]
            steps = onp.where(upper[rows] < _TINY, steps, 0.0)
            steps[~onp.isfinite(above) | (above < _LOG_LEAST)] = 0.0
            if _has_far(functions):
                # (nor is it taken of ``F`` there)
                steps[:] = 0.0
            gap = onp.minimum(above - below, 1.0)
            out[rows] += steps * (1.0 + 1.0 / gap)
            # (where the lower end's ``F`` was lost it can be anything below
            # the normal range)
            narrow = inside & _few(above - below, above)
            if narrow.any():
                # (a hazard that is lost gives the window no probability)
                at_ends = rows[narrow]
                rate = _reversed_hazard(functions)(high[at_ends], at_ends)
                sure = onp.isfinite(rate) & (onp.asarray(rate) > 0)
                out[at_ends[~sure]] = onp.inf
            lost = inside & ~(below > -onp.inf)
            out[rows] += onp.where(lost, _TINY / upper[rows], 0.0)
    return onp.where(onp.isnan(out), onp.inf, out)


def model_log_window(
    model: Any,
    low: npt.NDArray,
    high: npt.NDArray,
    Z: npt.NDArray,
    *params: Boxable,
) -> Boxable:
    """:func:`log_window` for a regression ``model`` at the rows of ``Z``.
    A model whose units may never fail, or fail at 0, has its own
    (``model._log_window``): the share, or the mass at 0, takes the digits
    of a window that the distribution alone still has."""
    own = getattr(model, "_log_window", None)
    if own is not None:
        return own(low, high, Z, *params)
    functions = _AtRows(model, Z, params)
    return log_window(low, high, functions, support_start(model))


class _AtRows:
    """``model``'s functions by name, each at the rows of ``Z`` asked: the
    formula itself (``_plain_<name>``) where a model has another form of
    it for some rows."""

    def __init__(self, model: Any, Z: npt.NDArray, params: tuple) -> None:
        self.model, self.Z, self.params = model, Z, params

    def __call__(self, name: str) -> AtRows:
        model, Z, params = self.model, self.Z, self.params
        if name in OWN_FORMS and not has_own(model.dist, OWN_FORMS[name]):
            raise AttributeError(name)
        fn = getattr(model, f"_plain_{name}", None)
        fn = getattr(model, name) if fn is None else fn
        return lambda x, rows: fn(x, Z[rows], *params)

    @property
    def plain(self) -> "_AtRows | None":
        """The same at the parameters without autograd's boxes; ``None``
        where they have none."""
        bare = tuple(unboxed(p) for p in self.params)
        if all(p is q for p, q in zip(self.params, bare)):
            return None
        return _AtRows(self.model, self.Z, bare)


def model_log_window_error(
    model: Any,
    low: npt.NDArray,
    high: npt.NDArray,
    Z: npt.NDArray,
    *params: float,
) -> npt.NDArray:
    """:func:`log_window_error` of :func:`model_log_window`; a model with
    its own window has its own of this too."""
    own = getattr(model, "_log_window_error", None)
    if own is not None:
        return own(low, high, Z, *params)
    functions = _AtRows(model, Z, params)
    off = log_window_error(low, high, functions, support_start(model))
    in_range = getattr(model, "_ages_in_range", None)
    if in_range is None:
        return off
    fits = in_range(low, Z, *params) & in_range(high, Z, *params)
    return onp.where(fits, off, onp.inf)


def model_log_ff(
    model: Any, x: npt.NDArray, Z: npt.NDArray, *params: Boxable
) -> Boxable:
    """``log F`` of a regression ``model`` at ``x``, one age for each row of
    ``Z``, however far down the lower tail (:func:`_deep_log_ff`)."""
    log_ff = _deep_log_ff(_AtRows(model, Z, params))
    return log_ff(x, onp.arange(onp.shape(x)[0]))


def support_start(model: Any) -> float:
    """The start of the support of ``model``'s distribution, where its
    ``F`` is 0: ``-inf`` where it has none, or moves with the parameters
    (nan)."""
    start = float(getattr(model, "support", (-onp.inf, onp.inf))[0])
    return -onp.inf if onp.isnan(start) else start


def truncation_log_mass(
    model: Any, data: SurpyvalData, *params: Boxable
) -> Boxable:
    """Log of the probability mass within the truncation interval of
    each truncated row (in the order of ``data.x_tl``).

    The likelihood of a truncated observation is divided by
    ``P(tl < X < tr | Z)`` to account for the fact that it could only have
    been observed within that window. In log space this is a subtraction,
    so the caller subtracts the value returned here.

    A window bounded on one side only is evaluated in log space rather
    than as a difference of CDFs, because the difference underflows and
    the floor that catches it is worse than the underflow. Left
    truncation gives ``1 - F(tl)``, which goes to zero as the fitted
    scale shrinks; once it reaches zero, flooring at the smallest
    positive float caps the correction at ``log(tiny) = -708`` instead of
    the unbounded value it should take. Since the caller *subtracts*
    this, every truncated row then appears to contribute +708 to the
    log-likelihood, and a region the data rules out entirely starts to
    look like the best fit available. A WeibullPH fit to left-truncated
    data walked into exactly that, reporting a log-likelihood 38,000
    higher than its parameters actually earn (#326).

    ``log_sf`` and ``log_ff`` compute those two cases directly and stay
    finite where the difference cannot, so there is nothing to floor.
    A window with both ends is :func:`log_window`'s.
    """
    tl, tr, Z = data.x_tl, data.x_tr, data.Z_t
    # (a window that opens at the start of the support, the usual ``tl`` of
    # 0, cuts nothing off below: see ``log_window``)
    lo_finite = np.isfinite(tl) & (tl > support_start(model))
    hi_finite = np.isfinite(tr)

    # Each window shape is evaluated only when some row has it, and with a
    # stand-in taken from the rows that do: autograd evaluates every branch
    # of a ``np.where``, so an infinity (or, in a branch no row uses, a
    # bound at which the function is -inf -- ``log F(0)`` for the usual
    # left truncation at 0) reaching one of them would poison the gradient
    # of the selected branch, and warned "divide by zero" from every
    # ``covariance``/``cb`` call made outside the fit's error suppression.
    def stand_in(values: Any, rows: Any) -> Any:
        return np.where(rows, values, values[rows][0])

    log_mass: Boxable = np.zeros(tl.shape[0])
    both = lo_finite & hi_finite
    if both.any():
        log_both = model_log_window(
            model, tl[both], tr[both], Z[both], *params
        )
        log_mass = _put(log_both, both, log_mass)
    left = lo_finite & ~hi_finite  # (tl, inf)
    if left.any():
        log_left = model.log_sf(stand_in(tl, left), Z, *params)
        log_mass = np.where(left, log_left, log_mass)
    right = ~lo_finite & hi_finite  # (-inf, tr)
    if right.any():
        log_right = model_log_ff(model, stand_in(tr, right), Z, *params)
        log_mass = np.where(right, log_right, log_mass)
    return log_mass


def tail_is_known(
    model: Any, data: SurpyvalData, within: float, *params: float
) -> bool:
    """Whether the log probability of every row of ``data`` that is one of
    an age range (interval- and left-censored rows, and truncation
    windows) is known at ``params`` to within ``within``. It is not far
    down the lower tail of a regression whose ``log_ff`` is the log of
    ``ff``, where the distribution's own does not take over
    (:func:`_deep_log_ff`): below 2.2e-308 that has few digits, and where it
    is 0 the row stands at a floor, whose slope is 0 and which is no
    likelihood (:func:`log_window`). What is read from the likelihood's
    slopes there proves nothing.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression._likelihood import tail_is_known
    >>> x = [[1.0, 2.0], 990.0, 1000.0, 1010.0, 1020.0]
    >>> Z = np.array([[0.0], [1.0], [0.0], [1.0], [0.0]])
    >>> fit = sp.WeibullPH.fit(x, Z, c=[2, 0, 0, 0, 0])
    >>> tail_is_known(fit.model, fit.data, 1e-6, *fit.params)
    True

    With a shape of 200 the first unit had a chance of 1e-540, which a
    Weibull still has the log of:

    >>> tail_is_known(fit.model, fit.data, 1e-6, 1000.0, 200.0, 0.0)
    True
    """
    for low, high, Z in (
        (data.x_il, data.x_ir, data.Z_i),
        (onp.full(data.x_l.shape, -onp.inf), data.x_l, data.Z_l),
        (data.x_tl, data.x_tr, data.Z_t),
    ):
        both = onp.isfinite(low) & onp.isfinite(high)
        if both.any():
            off = model_log_window_error(
                model, low[both], high[both], Z[both], *params
            )
            if not onp.all(off <= within):
                return False
        ends = ~onp.isfinite(low) & onp.isfinite(high)
        if ends.any():
            p = onp.asarray(model.ff(high[ends], Z[ends], *params))
            log_p = onp.asarray(
                model_log_ff(model, high[ends], Z[ends], *params)
            )
            # (a log below any float's was not taken of ``ff``)
            by_log = onp.isfinite(log_p) & (log_p < _LOG_LEAST)
            if _has_far(_AtRows(model, Z, params)):
                by_log = onp.isfinite(log_p)
            steps = onp.finfo(float).smallest_subnormal
            if not onp.all((p >= _TINY) | by_log | (steps <= within * p)):
                return False
    return True


def regression_neg_ll(
    model: Any, data: SurpyvalData, *params: Boxable
) -> Boxable:
    """Negative log-likelihood for a covariate-aware survival model.

    Parameters
    ----------
    model : object
        Must provide ``log_df``, ``log_sf``, ``log_ff`` and ``ff``, each
        taking ``(x, Z, *params)``; and may provide ``_log_window(low,
        high, Z, *params)`` (:func:`model_log_window`), and ``hf``, which has
        more digits far out than the difference of ``log_df`` and ``log_sf``
        that is taken without it.
    data : SurpyvalData
        Data split into observation types with covariates attached via
        ``add_covariates``.
    *params : float
        The distribution parameters followed by the regression parameters.
    """
    # (the windows first, as rows far out are taken another way)
    windows: Any = 0.0
    if data.x_tl.size:
        inside = truncation_log_mass(model, data, *params)
        windows = (data.n_t * inside).sum()
    if is_huge(windows):
        ways = _steep_windows(model, data, params)
        if ways is not None:
            return _neg_ll_given_windows(model, data, ways, params, inside)
    return -(_ll_of_rows(model, data, params) - windows)


def _ll_of_rows(
    model: Any, data: SurpyvalData, params: tuple[Boxable, ...]
) -> Boxable:
    """What the rows add to :func:`regression_neg_ll`, their windows left
    out."""
    ll: Boxable = 0.0

    if data.x_o.size > 0:
        ll = ll + (data.n_o * model.log_df(data.x_o, data.Z_o, *params)).sum()

    if data.x_r.size > 0:
        ll = ll + (data.n_r * model.log_sf(data.x_r, data.Z_r, *params)).sum()

    if data.x_l.size > 0:
        found = model_log_ff(model, data.x_l, data.Z_l, *params)
        ll = ll + (data.n_l * found).sum()

    if data.x_il.size > 0:
        # Interval censoring: P(xl < X < xr | Z) = F(xr) - F(xl).
        inside = model_log_window(
            model, data.x_il, data.x_ir, data.Z_i, *params
        )
        ll = ll + (data.n_i * inside).sum()

    return ll


def _steep_windows(
    model: Any, data: Any, params: tuple[Boxable, ...]
) -> npt.NDArray | None:
    """How the rows of each window (of ``data.x_tl``) are taken where some
    have next to no chance (``parametric._since_entry``), or ``None`` where
    none has."""
    # (a cure model's distribution does not say whether it is discrete, and a
    # model of a check, ``diagnostics``, may have none)
    if getattr(getattr(model, "dist", None), "discrete", False):
        return None
    own = [unboxed(v) for v in params]

    of = _AtRows(model, data.Z_t, tuple(own))

    late = onp.asarray(data.x_tl > support_start(model))
    every = onp.ones(len(late), dtype=bool)
    ways = ways_of(
        data.x_tl, data.x_tr, of("log_sf"), _deep_log_ff(of), (late, every)
    )
    return ways if ways.any() else None


def _life(of: _AtRows) -> Life:
    """A model's life from its functions."""

    def hf(x: npt.NDArray, rows: npt.NDArray) -> Boxable:
        # (not every model has one of its own)
        if getattr(of.model, "hf", None) is None:
            return np.exp(of("log_df")(x, rows) - of("log_sf")(x, rows))
        return of("hf")(x, rows)

    def log_df(x: npt.NDArray, rows: npt.NDArray) -> Boxable:
        plain = of("log_df")(x, rows)
        lost = ~onp.isfinite(unboxed(plain))
        if not (lost.any() and _has_far(of)):
            return plain
        far = of("_log_df_far")(x[lost], rows[lost])
        if lost.all():
            return far
        kept = of("log_df")(x[~lost], rows[~lost])
        return _put(kept, ~lost, _put(far, lost, onp.zeros(len(x))))

    return Life(log_df, of("log_sf"), _deep_log_ff(of), hf)


def _neg_ll_given_windows(
    model: Any,
    data: SurpyvalData,
    ways: npt.NDArray,
    params: tuple[Boxable, ...],
    inside: Any,
) -> Boxable:
    """:func:`regression_neg_ll` with the rows that their windows' ``ways``
    take given those windows. ``inside`` are the log
    chances of all windows."""
    of = _AtRows(model, data.Z_t, params)
    life = _life(of)
    if of.plain is not None:
        life = life._replace(plain=_life(of.plain))
    ll = ll_given_windows(data, ways, life, support_start(model))
    rest: Any = without(data, ways)
    if not len(rest.truncated_mask):
        return -ll
    if rest.x_tl.size:
        # (one that is not a number would spoil the slopes of all)
        if onp.isfinite(unboxed(inside)).all():
            kept = inside[ways == AS_IT_WAS]
        else:
            kept = truncation_log_mass(model, rest, *params)
        ll = ll - (rest.n_t * kept).sum()
    return -(ll + _ll_of_rows(model, rest, params))


def regression_row_ll(model: Any, data: SurpyvalData, *params: Boxable) -> Any:
    """The log-likelihood of one unit of each row of ``data``, in the
    data's row order: the terms of :func:`regression_neg_ll` before they
    are multiplied by the rows' counts and summed, so that
    ``-(data.n * rows).sum()`` is ``regression_neg_ll`` (unweighted
    data). For the per-row criteria of a Bayesian fit (WAIC and
    leave-one-out cross-validation).

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression._likelihood import (
    ...     regression_row_ll)
    >>> Z = np.random.default_rng(1).normal(size=(20, 1))
    >>> x = sp.Weibull.random(20, 50.0, 2.0, random_state=2)
    >>> fit = sp.WeibullPH.fit(x, Z, c=(x > 60).astype(int))
    >>> rows = regression_row_ll(fit.model, fit.data, *fit.params)
    >>> bool(np.isclose(-(fit.data.n * rows).sum(),
    ...                 fit.model.neg_ll(fit.data, *fit.params)))
    True
    """
    out = onp.zeros(len(data.c))
    if data.x_o.size > 0:
        out[data.mask_o] = model.log_df(data.x_o, data.Z_o, *params)
    if data.x_r.size > 0:
        out[data.mask_r] = model.log_sf(data.x_r, data.Z_r, *params)
    if data.x_l.size > 0:
        out[data.mask_l] = model.log_ff(data.x_l, data.Z_l, *params)
    if data.x_il.size > 0:
        out[data.mask_i] = model_log_window(
            model, data.x_il, data.x_ir, data.Z_i, *params
        )
    if data.x_tl.size > 0:
        out[data.truncated_mask] -= onp.asarray(
            truncation_log_mass(model, data, *params), dtype=float
        )
    return out
