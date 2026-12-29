"""What the software reliability growth models share: the refusal of data
that show no growth.

Each of these models reaches a simpler process at the edge of its
parameters: Goel-Okumoto's ``a (1 - exp(-b t))`` and Musa-Okumoto's
``log(1 + lambda0 theta t) / theta`` become a constant rate (as ``a``
grows and ``b`` falls with ``a b`` held, or as ``theta`` falls to 0), and
Yamada's delayed S-shaped curve becomes an intensity that rises in
proportion to time. Data whose failures do not slow down are fitted best
*at* that edge: the likelihood keeps rising towards it and there is no
maximum, so no finite number of faults (or positive decay) to report. The
fitters here say so, rather than return wherever a search stopped.

For Goel-Okumoto, the delayed S-shaped curve and the Rayleigh model the
log intensity is a known function of time plus a straight line, so with
exact event times the log-likelihood is concave (``_no_best_fit``), and
its slope at the edge decides: there is a maximum exactly where the
failures come earlier, on average, than the limiting process would put
them. So it does for counts over intervals, where the systems were all
watched over the same time. Musa-Okumoto's is not concave, nor is any with
counts of systems watched over different times. An early mean time proves
that the limit is beaten, but a late one proves nothing. There a ceiling over
every curve of the model decides (``_growth_proof``, ``_shape_cover``): it
proves that the limit is more likely than any, and the data are refused, or
that the fit is the best there is. Where rounding leaves it open the fit is
compared with the limits.

Musa-Okumoto has a second limit: where no system was
watched from time 0, its rate can run off to ``c / t`` as ``lambda0``
grows. There an early mean time is not enough for a maximum either: the
failures' mean of ``1 / t`` must also be below that of the rate ``c / t``,
``sum(1 / start - 1 / end) / sum(log(end / start))``, for the likelihood to
rise from that end too.

By least squares the curves have the same limits, and a level one
(``_no_best_fit.least_squares_edge``). Where the squared error falls as
the limit's curve starts to bend there is a best curve; elsewhere the fit
is compared with the limit's.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from surpyval.utils.event_history_data import (
    EventHistoryData,
    refuses_unmodelled_data,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.warnings import (
    caller_stacklevel,
    collecting_warnings,
    ignoring_warnings,
)

from ._growth_proof import (
    best_answer,
    best_curve,
    no_best_curve,
    no_closest_curve,
)
from ._no_best_fit import (
    LIMIT_MARGIN,
    exact_history,
    gathered,
    has_counts,
    log_linear_edge,
    one_watch,
    order_of_counts,
    run_offs_are_kept,
)
from .nhpp_fitter import NHPPFitter, nhpp_log_likelihood

#: What ``LIMIT_MARGIN`` is to the log-likelihood, by least squares: a share
#: of the MCF's own sum of squares.
CURVE_MARGIN = 1e-9
#: How close two mean times are, as a share, to be compared in fractions
#: (times the digits lost), and the keys of the stretches watched in the
#: likelihood's split of the data.
_CLOSE = 1e-9
_STARTS = ("x_left_prev", "x_i_l", "x_o_prev", "x_right_prev")
_ENDS = ("x_left", "x_i_r", "x_o", "x_right")
#: The most cells looked at to prove that no ``InflectionS`` is the best (a
#: second or so; it usually takes a thousand).
_LOOKED = 100_000


def _power_gain(start: np.ndarray, end: np.ndarray, p: int) -> np.ndarray:
    """``end**p - start**p``; for ``p = 0``, ``log(end) - log(start)``
    (the limiting process ``c log t``, of rate ``c / t``)."""
    if p == 0:
        return np.log(end) - np.log(start)
    return end**p - start**p


def limit_centroids(s: dict, p: int, m: int = 1) -> tuple[float, float]:
    """The mean time of the events, and the mean time the limiting
    process ``c t**p`` would give them over the same observation.

    ``s`` is the data split by ``split_for_nhpp_likelihood``. An exact
    event counts at its time; a count over ``(l, r]`` at the mean time of
    an event of the limiting process in it, ``p / (p + 1) (r**(p + 1) -
    l**(p + 1)) / (r**p - l**p)`` (the midpoint for ``p = 1``). The
    limiting process's own mean is the same expression over every
    observed stretch. With ``m`` it is the mean of the time to the power
    ``m`` (``p / (p + m)`` and powers ``p + m`` in the expression), for a
    model whose curve bends with ``t**m``: the Rayleigh model's, with
    ``t**2``.

    Examples
    --------
    Events at 1, 2 and 6 of a test from 0 to 10: their mean time is 3,
    and a constant rate would put it at 5.

    >>> import surpyval as sp
    >>> from surpyval.recurrent.parametric.software_growth import (
    ...     limit_centroids,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> data = handle_xicn(
    ...     [1.0, 2.0, 6.0, 10.0], c=[0, 0, 0, 1], as_recurrent_data=True
    ... )
    >>> seen, limit = limit_centroids(data.split_for_nhpp_likelihood(), 1)
    >>> float(seen), float(limit)
    (3.0, 5.0)
    """
    q = p + m
    ratio = p / q
    starts = [s["x_left_prev"], s["x_i_l"]]
    ends = [s["x_left"], s["x_i_r"]]
    counts = [s["n_left"], s["n_i"]]
    total = float(np.size(s["x_o"]))
    moment = float(np.sum(np.asarray(s["x_o"], dtype=float) ** m))
    for lo, hi, n in zip(starts, ends, counts):
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        n = np.asarray(n, dtype=float)
        total += float(n.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = ratio * _power_gain(lo, hi, q) / _power_gain(lo, hi, p)
        moment += float(np.sum(np.where(n > 0, n * mean, 0.0)))
    starts += [s["x_o_prev"], s["x_right_prev"]]
    ends += [s["x_o"], s["x_right"]]
    lo = np.concatenate([np.asarray(v, dtype=float) for v in starts])
    hi = np.concatenate([np.asarray(v, dtype=float) for v in ends])
    exposure = float(np.sum(_power_gain(lo, hi, p)))
    limit = ratio * float(np.sum(_power_gain(lo, hi, q))) / exposure
    return moment / total, limit


class GrowthNHPPFitter(NHPPFitter):
    """An NHPP whose intensity falls as faults are found and removed: the
    software reliability growth models. It adds to ``NHPPFitter`` the
    refusal of data that show no growth, which have no maximum-likelihood
    estimate (see this module's docstring)."""

    name: str

    #: The limiting process at the edge of the parameters is ``c t**p``:
    #: this ``p`` (1, a constant rate; 2, a rate rising in proportion to
    #: time), or ``None`` where the edge is not one such process.
    _limit_power: int | None = 1
    #: The failures' times are compared with the limit's in the mean of
    #: this power of the time (the power of ``t`` the curve bends with)
    _limit_moment: int = 1
    #: What the limiting process is, in words, and what is lost there
    _limit_name = "a constant rate"
    _no_estimate = "the expected total number of faults a"
    _edge = "a grows without bound and b falls to 0"
    _shape_parameter = "b"
    _sooner = "b grows without bound"
    #: The parameter that is the expected number of faults in all, for a
    #: model that has one (``None``: the faults are not finite).
    total_parameter: str | None = "a"
    #: Whether failures no earlier, on average, than the limit would put
    #: them can prove that there is no maximum (a concave likelihood, with
    #: one peak; :func:`mean_time_decides`). Where not, the fit decides.
    _mean_time_decides = True
    #: Whether failures no less late than a constant rate's, in the mean of
    #: ``max(y - t, 0)`` for every ``y``, prove it (``MusaOkumoto``).
    _excess_decides = False
    #: Whether the rate runs off to ``c / t`` too, where no system was
    #: watched from time 0.
    _reciprocal_limit = False
    _curve_edges = ("one time", "level")

    def _likelihood_edge(self, s: dict) -> str | None:
        """``"first"`` where every event was counted in the first interval
        watched: the likelihood rises as the curve does it all at once.
        (Of late ones, and one interval alone, the mean time tells.)"""
        return "first" if order_of_counts(s) == "first" else None

    def _limits_to_beat(self, s: dict) -> list[float]:
        # (As the curve does it all at once. The other end is a limiting
        # process, which the fit is compared with after.)
        return [float(gathered(s)[0])] if has_counts(s) else []

    def _has_selection(self, s: dict) -> bool:
        return bool(np.size(s["sel_to"]) or np.size(s["gap_to"]))

    def _mean_times(self, data: EventHistoryData) -> tuple | None:
        """The failures' mean time and the limiting process's
        (:func:`limit_centroids`), on the model's clock; ``None`` where
        they are not compared: no one such process, or right truncation."""
        s = self._on_clock(data.split_for_nhpp_likelihood())
        if self._limit_power is None or self._has_selection(s):
            return None
        return limit_centroids(s, self._limit_power, self._limit_moment)

    def _check_identified(
        self, data: EventHistoryData, how: str = "MLE"
    ) -> None:
        """By maximum likelihood, refuse data whose failures come no
        earlier, on average, than the limiting process would put them: the
        likelihood then rises all the way to the edge of the parameters
        (its slope along the profile is the difference of the two mean
        times); and counts that are all in the first interval watched. By
        least squares, refuse a level MCF."""
        if how == "MSE":
            self._check_least_squares(data)
            return
        super()._check_identified(data)
        refuse_late(self, data)

    def _no_growth(self, seen: float | None, limit: float | None) -> str:
        if seen is None or limit is None:
            evidence = (
                "the fitted likelihood is no higher than that of the "
                "model's limit, {}".format(self._limit_name)
            )
        else:
            evidence = (
                "the failures' mean {}time, {:.6g}, is not earlier than "
                "the {:.6g} that the model's limit, {}, would give over "
                "the same observation".format(
                    "squared " if self._limit_moment == 2 else "",
                    seen,
                    limit,
                    self._limit_name,
                )
            )
        return (
            "The data show no reliability growth that the {name} model "
            "can fit: {evidence}. The likelihood then keeps rising as "
            "{edge}, so {lost} has no estimate. Fit HPP (a constant rate) "
            "or CrowAMSAA (a power law, which also fits a rising rate) "
            "and compare them with aic(); or test for longer, until the "
            "failures slow.".format(
                name=self.name,
                evidence=evidence,
                edge=self._edge,
                lost=self._no_estimate,
            )
        )

    def _no_growth_curve(self) -> str:
        """The refusal of a least squares fit no closer than the limit."""
        return (
            "The data show no reliability growth that the {name} model "
            "can fit: by least squares no {name} curve is closer to the "
            "mean cumulative function (MCF) than that of the model's "
            "limit, {limit}. The curve keeps getting closer as {edge}, so "
            "{lost} has no estimate. Fit HPP (a constant rate) or "
            "CrowAMSAA (a power law, which also fits a rising rate); or "
            "test for longer, until the failures slow.".format(
                name=self.name,
                limit=self._limit_name,
                edge=self._edge,
                lost=self._no_estimate,
            )
        )

    def _limits(self, s: dict) -> tuple[int, ...]:
        """The powers ``p`` of the limiting processes ``c t**p`` that the
        model can run off to on the data split ``s``, 0 for ``c log t``."""
        powers = self._limit_powers()
        if self._reciprocal_limit:
            starts = [
                s[k] for k in ("x_o_prev", "x_right_prev", "x_left_prev")
            ]
            if np.all(np.concatenate([*starts, s["x_i_l"]]) > 0):
                powers += (0,)
        return powers

    def _limit_log_likelihoods(self, data: EventHistoryData) -> list[float]:
        """The greatest log-likelihood of each limiting process."""
        s = data.split_for_nhpp_likelihood()
        return [_power_law_limit(s, p) for p in self._limits(s)]

    def _limit_powers(self) -> tuple[int, ...]:
        return () if self._limit_power is None else (self._limit_power,)

    def _near_limits(
        self, params: np.ndarray, start: float, end: float
    ) -> list[tuple[str, np.ndarray]]:
        """Each of the model's limits, in words, and a curve next to it, with
        the expected events by ``end`` of the curve of ``params``, for data
        watched from ``start``: here the scale first, and a shape that falls
        to 0."""
        near = self._level_with(params, np.array([1.0, 1e-9 / end]), end)
        return [(self._limit_name, near)]

    def _level_with(
        self, params: np.ndarray, near: np.ndarray, end: float
    ) -> np.ndarray:
        """``near``, its scale (the first) such that it expects as many events
        by ``end`` as ``params``."""
        near[0] *= float(self.cif(end, *params) / self.cif(end, *near))
        return near

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: EventHistoryData,
        how: str = "MLE",
        init: Any = None,
        frailty: str | None = None,
        cluster: Any = None,
        nested: bool = False,
    ) -> Any:
        fit = super()._fit_from_recurrent_data
        if frailty is not None or cluster is not None or nested:
            return fit(data, how, init, frailty, cluster, nested)
        return fit_against_limits(self, data, how, init, fit)

    _fit_from_recurrent_data.__doc__ = (
        NHPPFitter._fit_from_recurrent_data.__doc__
    )


def mean_time_decides(fitter: Any, data: EventHistoryData) -> bool:
    """Whether the failures' mean time tells if a growth model (``fitter``,
    on its own clock) has a maximum on ``data``: its log-likelihood is
    concave with exact times, and with counts over intervals where all the
    systems were watched over the same time."""
    if not fitter._mean_time_decides:
        return False
    s = fitter._on_clock(data.split_for_nhpp_likelihood())
    return exact_history(s) is not None or one_watch(s)


def refuse_late(fitter: Any, data: EventHistoryData) -> None:
    """Refuse data whose failures come no earlier, on average, than the
    limit of the growth model ``fitter`` would put them, where that
    proves that there is no maximum; and where it does not, data on which a
    ceiling over every curve does (``_growth_proof.no_best_curve``)."""
    means = fitter._mean_times(data)
    if means is None:
        return
    late = _is_late(fitter, data, means)
    if late and mean_time_decides(fitter, data):
        raise NoFiniteMaximumError(fitter._no_growth(*means))
    if run_offs_are_kept() or not (late or fitter._reciprocal_limit):
        return
    if no_best_curve(fitter, data):
        limits = fitter._limit_log_likelihoods(data)
        raise NoFiniteMaximumError(_at_a_limit(fitter, data, limits))


def starts_early(fitter: Any, data: Any) -> bool:
    """Whether the likelihood of the growth model ``fitter`` rises from its
    limit, by the mean time of the events, and falls at the other end, so that
    it has a highest point: decided in fractions where it is close."""
    if not isinstance(fitter, GrowthNHPPFitter):
        return False
    means = fitter._mean_times(data)
    if means is None:
        return False
    s = fitter._on_clock(data.split_for_nhpp_likelihood())
    if fitter._likelihood_edge(s) is not None or order_of_counts(s) == "same":
        return False
    if 0 in fitter._limits(s):
        return False  # (the rate c / t is a limit at that end)
    return not _is_late(fitter, data, means)


def _is_late(fitter: Any, data: Any, means: tuple) -> bool:
    """Whether the failures' mean time is no earlier than the limit's, the two
    being ``means``: in fractions where they are close, as rounding can hide
    which is the greater of two times long after 0."""
    seen, limit = means
    p, m = fitter._limit_power, fitter._limit_moment
    s = fitter._on_clock(data.split_for_nhpp_likelihood())
    low = np.concatenate([np.ravel(s[k]) for k in _STARTS]).astype(float)
    high = np.concatenate([np.ravel(s[k]) for k in _ENDS]).astype(float)
    # (the digits that a difference of two powers of nearly the same time has
    # lost)
    lost = max(
        float(np.sum(high**q) / np.sum(high**q - low**q)) for q in (p, p + m)
    )
    if abs(seen - limit) > _CLOSE * lost * abs(limit):
        return seen >= limit

    def exact(*keys: str) -> list[Fraction]:
        return [Fraction(float(v)) for k in keys for v in np.ravel(s[k])]

    total, moment = Fraction(0), Fraction(0)
    for t in exact("x_o"):
        total, moment = total + 1, moment + t**m
    share = Fraction(p, p + m)
    starts, ends = exact("x_left_prev", "x_i_l"), exact("x_left", "x_i_r")
    for lo, hi, n in zip(starts, ends, exact("n_left", "n_i")):
        if n > 0:
            rise = (hi ** (p + m) - lo ** (p + m)) / (hi**p - lo**p)
            total, moment = total + n, moment + n * share * rise
    starts += exact("x_o_prev", "x_right_prev")
    ends += exact("x_o", "x_right")
    top = sum(b ** (p + m) - a ** (p + m) for a, b in zip(starts, ends))
    exposure = sum(b**p - a**p for a, b in zip(starts, ends))
    return moment * exposure >= total * share * top


def fit_against_limits(
    fitter: Any, data: Any, how: str, init: Any, fit: Callable
) -> Any:
    """``fit(data, how, init)``, the fit of a growth model (``fitter``, on
    its own clock), looked at again where it does no better than the model's
    limit: a search that ran to the edge of the parameters stops at the
    limit's likelihood, to the searches' tolerance, and a maximum inside is
    above it. By maximum likelihood it is refused where no curve is proven to
    be as likely as the limit; where one is proven to be better the search is
    run from it, and where neither is known the fit warns. Its warnings are
    held until then: where it is refused, one that the search found no
    verified maximum would only repeat it."""

    def run(start: Any) -> tuple:
        with collecting_warnings() as said:
            model = fit(data, how, init if start is None else start)
        return model, said

    if how == "MLE":
        # (the fit first, which refuses data it cannot take)
        first = run(None)
        if first[0].maximum_gap is not None:
            # (proven, and to be above the limits too)
            return _warned(*first)
        limits = fitter._limit_log_likelihoods(data)
        model, said = _at_the_highest_peak(fitter, data, limits, first, run)
        if limits and not _log_likelihood(model) > max(limits) + LIMIT_MARGIN:
            if run_offs_are_kept():
                if not _too_steep(fitter, limits):
                    raise NoFiniteMaximumError(
                        _at_a_limit(fitter, data, limits)
                    )
                model.maximum = "no finite maximum"
                return _warned(model, said)
            none = _none_is_best(fitter, data)
            if none:
                raise NoFiniteMaximumError(_at_a_limit(fitter, data, limits))
            start = (
                _better_curve(fitter, data, model) if none is None else None
            )
            if start is not None:
                other, again = run(start)
                if _log_likelihood(other) > max(limits):
                    return _warned(other, again)
            if none is None:
                model.maximum = "no finite maximum"
                _warn_at_the_limit(fitter)
                return model
            # A curve is better than the limit: the search is run from it
            start = best_curve(fitter, data)
            if start is not None:
                other, again = run(start)
                if other.maximum_gap is not None or not (
                    _log_likelihood(other) < _log_likelihood(model)
                ):
                    model, said = other, again
            if model.maximum_gap is None and not said:
                model.maximum = "unverified"
                warn_unverified(f"The {fitter.name} fit")
    else:
        model, said = run(None)
        closer = closer_than_limit(fitter, data, model.params)
        if closer is False:
            raise ValueError(fitter._no_growth_curve())
        if closer is None:
            warnings.warn(
                f"The {fitter.name} curve is no closer to the mean cumulative "
                "function, to within rounding, than that of the model's "
                f"limit, {fitter._limit_name}. The parameters are only where "
                "the search stopped: fit HPP (a constant rate) or CrowAMSAA "
                "(a power law) and compare the curves.",
                stacklevel=caller_stacklevel(),
            )
    return _warned(model, said)


def _none_is_best(fitter: Any, data: Any) -> bool | None:
    """Whether no curve of the growth model ``fitter`` is the most likely on
    ``data`` (``True``), or one is (``False``); ``None`` where neither is
    proven."""
    from ._inflection_cover import is_inflection, no_best_inflection

    if is_inflection(fitter):
        s = fitter._on_clock(data.split_for_nhpp_likelihood())
        if log_linear_edge(s) in ("end", "last"):
            return True
        return no_best_inflection(fitter, data, _LOOKED) or None
    exists = best_answer(fitter, data).exists
    return None if exists is None else not exists


def _better_curve(fitter: Any, data: Any, model: Any) -> Any:
    """The parameters of an ``InflectionS`` that the cover finds to be more
    likely than ``model``, a fit that is no better than the limit; ``None``
    where it finds none. (For the other models ``best_curve`` does this.)"""
    from ._inflection_cover import is_inflection, prove_inflection

    if not is_inflection(fitter):
        return None
    found = prove_inflection(fitter, data, model.params, _LOOKED)
    return None if found is None else found[1]


def _warn_at_the_limit(
    fitter: Any, limit: str | None = None, advice: str | None = None
) -> None:
    """Warn of a fit that is no more likely than the model's ``limit`` (in
    words; the fitter's own by default), where it is not proven that none
    is, with what to fit in its place."""
    names = " and ".join(fitter.parameter_names)
    if limit is None:
        limit = fitter._limit_name
    if advice is None:
        advice = (
            "fit HPP (a constant rate) or CrowAMSAA (a power law) and compare "
            "them with aic(), or test for longer, until the failures slow"
        )
    warn_no_maximum(
        f"the {fitter.name} likelihood is no higher anywhere the search went "
        f"than in the model's limit, {limit}",
        f"The reported {names} are only where the search stopped, and their "
        "standard errors and bounds mean nothing",
        advice,
    )


def _warned(model: Any, said: list) -> Any:
    """``model``, once its warnings are given."""
    for w in said:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return model


def _log_likelihood(model: Any) -> float:
    """The log-likelihood of a fit; ``-inf`` where it has no value, a search
    having stopped where no event is expected in an interval."""
    with np.errstate(all="ignore"):
        value = -float(model._neg_ll(np.asarray(model.params)))
    return -np.inf if np.isnan(value) else value


def _at_the_highest_peak(
    fitter: Any, data: Any, limits: list, first: tuple, run: Callable
) -> tuple:
    """``first``, the fit and its warnings, or where a curve of another
    shape is more likely (``_best_shape``) ``run`` from there. The search
    can run past the peak to the edge of the parameters, where the
    likelihood is level, or (where there can be more than one peak,
    :func:`mean_time_decides`) stop at a lower one. A search that does no
    better than the model's limit has not found the peak, if there is one;
    past it, a peak that is the only one needs no second look."""
    model, said = first
    if model.maximum_gap is not None:
        return model, said
    here = _log_likelihood(model)
    if (
        model.maximum in PASSED_CHECKS
        and here > max(limits, default=-np.inf) + LIMIT_MARGIN
        and mean_time_decides(fitter, data)
    ):
        return model, said
    from ._best_shape import likeliest_shape

    found = likeliest_shape(fitter, data)
    if found is None or not found[0] > here + LIMIT_MARGIN:
        return model, said
    other, again = run(found[1])
    return (other, again) if _log_likelihood(other) > here else (model, said)


def _too_steep(fitter: Any, limits: list) -> bool:
    """Whether the greatest of ``limits`` is the rate ``c / t``. (There
    ``theta`` has a limit too, so a bootstrap's refit has a curve to count,
    where one with no growth has none.)"""
    return fitter._reciprocal_limit and limits[-1] > limits[0]


def _at_a_limit(fitter: Any, data: Any, limits: list) -> str:
    """The refusal of a fit no more likely than the greatest of its
    ``limits``."""
    if _too_steep(fitter, limits):
        return fitter._too_steep()
    means = fitter._mean_times(data)
    early = means is None or means[0] < means[1]
    if early or (
        # (a late mean time says nothing of them)
        fitter._mean_time_decides
        and not mean_time_decides(fitter, data)
    ):
        return fitter._no_growth(None, None)
    return fitter._no_growth(*means)


def closer_than_limit(
    fitter: Any, data: Any, params: Any, cif: Any = None
) -> bool | None:
    """Whether the least squares curve at ``params`` is closer to the MCF
    than the model's limit, ``c t**p``, or one is known to be: the squared
    error falls as the limit's curve starts to bend, by a term in ``t**(p
    + m)`` (``m`` the power of the time that the model bends with). ``False``
    only where no curve is proven to be as close as the limit, or the limit
    goes through every point; ``None`` where neither is known. ``cif`` is the
    curve of ``params``, where it is not that of ``fitter``."""
    p = fitter._limit_power
    if p is None:
        return True
    q, r, d = data.to_xrd()
    mcf = np.cumsum(d / r)
    t = np.asarray(fitter._curve_times(q), dtype=float)
    t = t / t.max()
    limit = t**p
    left = mcf - limit * np.sum(limit * mcf) / np.sum(limit**2)
    bend = left * t ** (p + fitter._limit_moment)
    if np.sum(bend) < -1e-12 * np.sum(np.abs(bend)):
        return True
    with np.errstate(all="ignore"):
        error = float(np.sum(((cif or fitter.cif)(q, *params) - mcf) ** 2))
    margin = CURVE_MARGIN * float(np.sum(mcf**2))
    if error < float(np.sum(left**2)) - margin:
        return True
    exact = float(np.sum(left**2)) <= 1e-28 * float(np.sum(mcf**2))
    return False if exact or no_closest_curve(fitter, data) else None


def _log_power_slope(x: Any, p: int) -> np.ndarray:
    """The log of the slope of ``t**p`` (of ``log t`` for ``p = 0``) at
    ``x``."""
    x = np.asarray(x, dtype=float)
    if p == 0:
        return -np.log(x)
    if p == 1:
        return np.zeros_like(x)
    return np.log(p) + (p - 1) * np.log(x)


def _power_law_limit(s: dict, p: int) -> float:
    """The greatest log-likelihood of the process ``c t**p`` (``c log t``
    for ``p = 0``) for the data split ``s``: in closed form (``c`` is the
    events over the exposure), or searched where right truncation adds its
    terms."""

    def curve(x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.log(x) if p == 0 else x**p

    def log_likelihood(log_c: float) -> float:
        with np.errstate(all="ignore"):
            return float(
                nhpp_log_likelihood(
                    lambda x: np.exp(log_c) * curve(x),
                    lambda x: log_c + _log_power_slope(x, p),
                    s,
                )
            )

    events = np.size(s["x_o"]) + np.sum(s["n_left"]) + np.sum(s["n_i"])
    lo = np.concatenate(
        [s["x_o_prev"], s["x_right_prev"], s["x_left_prev"], s["x_i_l"]]
    ).astype(float)
    hi = np.concatenate(
        [s["x_o"], s["x_right"], s["x_left"], s["x_i_r"]]
    ).astype(float)
    start = np.log(events / np.sum(_power_gain(lo, hi, p)))
    if not (np.size(s["sel_to"]) or np.size(s["gap_to"])):
        return log_likelihood(start)
    with ignoring_warnings():
        res = minimize_scalar(
            lambda u: -log_likelihood(u),
            bracket=(start - 1.0, start + 1.0),
            options={"xtol": 1e-10},
        )
    return -float(res.fun)


def half_time(x_unique: np.ndarray, mcf_hat: np.ndarray) -> tuple:
    """The last value of the non-parametric MCF and the time at which it
    reached half of it (interpolated), for a model's starting values.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent.parametric.software_growth import half_time
    >>> half_time(np.array([1.0, 2.0, 4.0, 8.0]), np.array([1.0, 2, 3, 4]))
    (4.0, 2.0)
    """
    x = np.asarray(x_unique, dtype=float)
    mcf = np.asarray(mcf_hat, dtype=float)
    total = float(mcf[-1])
    t_half = float(np.interp(0.5 * total, mcf, x))
    return total, t_half
