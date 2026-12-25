"""The laws that some families tend to on truncated data, compared with a
fit that a search has verified (#2043).

A truncated likelihood sees a distribution only inside the units' windows.
Members of a family that are far from the data, with most of their mass
outside the windows, can all look alike there, and tend to a law that is no
member of the family. The likelihood is then nearly level a long way out,
and a search can stop there, within the verification's tolerance, or at a
lower maximum next to the data.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr

#: The location-scale families, on the times or (``True``) on their logs,
#: and whether the scale runs off with the location where the windows see
#: the upper tail and where they see the lower one. Where it does not, it
#: tends to the length over which the limit falls by ``e``.
_LOCATION_SCALE = {
    "Normal_": (False, True, True),
    "LogNormal_": (True, True, True),
    "Logistic_": (False, False, False),
    "LogLogistic_": (True, False, False),
    "Gumbel_": (False, True, False),
    "Weibull_": (True, True, False),
    "GumbelLEV_": (False, False, True),
}

#: How much higher (relative) a likelihood must be to count as higher: the
#: margin within which the fitter treats two answers as equal.
_MARGIN = 1e-9


def higher(neg_ll: float, than: float) -> bool:
    """Whether ``neg_ll`` is a better value than ``than``, beyond the
    margin within which the fitter treats two answers as equal."""
    return neg_ll < than - _MARGIN * max(1.0, abs(than))


def _least(
    fun: Callable[[float], float], grid: npt.NDArray
) -> tuple[float, float]:
    """``(value, place)`` of the least ``fun``: the best of ``grid``,
    improved between its neighbours."""

    def safe(q: float) -> float:
        value = float(fun(q))
        return value if np.isfinite(value) else np.inf

    values = [safe(q) for q in grid]
    k = int(np.argmin(values))
    if not np.isfinite(values[k]):
        return np.inf, float(grid[k])
    best = minimize_scalar(
        safe,
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if best.fun < values[k]:
        return float(best.fun), float(best.x)
    return values[k], float(grid[k])


def _log_mass(rate: float, low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
    """``log`` of the integral of ``exp(-rate u)`` from ``low`` to
    ``high``, either of them infinite where that is finite."""
    size = abs(rate)
    # The end where the integrand is the larger
    end = low if rate > 0 else high
    return -rate * end - np.log(size) + np.log(-np.expm1(-size * (high - low)))


def exponential_limit(data: Any, logs: bool) -> tuple[float, int]:
    """``(neg_ll, side)`` of the best exponential law on truncated
    ``data`` (on the logs of the times with ``logs``: a power law), what a
    location-scale family tends to inside the windows as its location runs
    off. ``side`` is 1 for a density that falls (the windows see the
    family's upper tail) and -1 for one that rises. ``neg_ll`` is infinite
    where there is no such law: one that falls needs every unit truncated
    on the left, and one that rises, on the right."""
    return _exponential_law(data, logs)[:2]


def _exponential_law(
    data: Any, logs: bool, only: int = 0
) -> tuple[float, int, float]:
    """``exponential_limit``, of one side alone with ``only``, and the
    law's rate: its density is as ``exp(-rate u)``."""
    with np.errstate(all="ignore"):

        def u(values: Any) -> npt.NDArray:
            values = np.asarray(values, dtype=float)
            return np.log(np.maximum(values, 0.0)) if logs else values

        x_o, n_o = u(data.x_o), np.asarray(data.n_o, dtype=float)
        # (value or ends of each censored unit's interval, its count)
        low = np.concatenate(
            [u(data.x_r), np.full(len(data.x_l), -np.inf), u(data.x_il)]
        )
        high = np.concatenate(
            [np.full(len(data.x_r), np.inf), u(data.x_l), u(data.x_ir)]
        )
        n_c = np.concatenate([data.n_r, data.n_l, data.n_i]).astype(float)
        tl, tr, n_t = u(data.tl_unique), u(data.tr_unique), data.n_t_unique
        seen = np.concatenate([x_o, low, high, tl, tr])
        seen = seen[np.isfinite(seen)]
        wide = float(np.ptp(seen)) if seen.size else 0.0
        every = bool(np.all(data.truncated_mask))
        sides = []
        if every and np.all(np.isfinite(tl)):
            sides.append(1)
        if every and np.all(np.isfinite(tr)):
            sides.append(-1)
        sides = [side for side in sides if only in (0, side)]
        if not wide > 0 or not sides:
            return np.inf, 0, 0.0
        # (in units of the spread, from its middle, for the digits)
        middle = float(np.min(seen)) + wide / 2.0
        x_o, low, high, tl, tr = (
            (v - middle) / wide for v in (x_o, low, high, tl, tr)
        )
        count, total = float(np.sum(n_o)), float(np.sum(n_o * x_o))
        fixed = count * np.log(wide)
        if logs:
            fixed += float(np.sum(n_o * u(data.x_o)))

        def neg_ll(rate: float) -> float:
            return (
                fixed
                + rate * total
                - float(np.sum(n_c * _log_mass(rate, low, high)))
                + float(np.sum(n_t * _log_mass(rate, tl, tr)))
            )

        grid = np.linspace(-9.0, 9.0, 13)
        found = []
        for side in sides:
            least, q = _least(lambda q: neg_ll(side * np.exp(q)), grid)
            found.append((least, side, side * float(np.exp(q)) / wide))
    return min(found)


def _gamma_law(data: Any, neg_ll: float) -> tuple[float, float] | None:
    """What a Gamma tends to on truncated ``data`` as ``beta`` falls to 0,
    a density of ``x^(alpha - 1)`` inside the windows, where that is more
    likely than a fit with ``neg_ll`` (else ``None``): its ``alpha``, and
    the slope of the negative log-likelihood in ``beta`` there.

    The slope is the sum of the times, a censored one's its mean by the law
    over its interval, less the means over the windows. Below 0, there are
    Gammas more likely than the law."""
    limit, _, rate = _exponential_law(data, True, only=-1)
    if not higher(limit, neg_ll):
        return None
    alpha = -rate
    with np.errstate(all="ignore"):

        def mean(low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
            top = np.log(high)
            low = np.log(np.maximum(low, 0.0)) - top
            none = np.zeros(len(low))
            return high * np.exp(
                _log_mass(-alpha - 1.0, low, none)
                - _log_mass(-alpha, low, none)
            )

        low, high, n_c = _intervals(data)
        slope = (
            float(np.sum(data.n_o * data.x_o))
            + float(np.sum(n_c * mean(low, high)))
            - float(
                np.sum(data.n_t_unique * mean(data.tl_unique, data.tr_unique))
            )
        )
    return alpha, slope


def past_the_family(dist: Any, data: Any, neg_ll: float) -> tuple[int, ...]:
    """The positions of the parameters of ``dist``, a location-scale family
    of two parameters or the Gamma, that run off on truncated ``data`` whose
    fit has ``neg_ll``: those that do on the way to the exponential law the
    family tends to, where that law is more likely than the fit; else none.

    The likelihood closes on the law as 1 over the location, so it is
    level to the verification's tolerance long before it is there, and its
    Newton step along a parameter can be small enough to pass for a
    maximum's: a Gumbel's fit was verified at a ``mu`` of -1678, 0.003
    below the constant failure rate it was on its way to.

    A Gamma's density is a power of the time inside the windows as ``beta``
    falls to 0 (``_gamma_law``), an exponential law on the logs. A search can
    stop below the law and short of a maximum that is above it, so ``beta``
    runs off only where no Gamma beside the law is more likely than it
    (``another_peak`` else). Its other limit, ``alpha`` at 0, is left to
    ``_Judge.falling_to_0``: of 6,700 random fits one was verified below it,
    by 7e-6."""
    name = type(dist).__name__
    if not len(data.n_t_unique):
        return ()
    if name == "Gamma_":
        law = _gamma_law(data, neg_ll)
        return (1,) if law is not None and not law[1] < 0 else ()
    family = _LOCATION_SCALE.get(name)
    if family is None:
        return ()
    logs, upper, lower = family
    limit, side = exponential_limit(data, logs)
    if not higher(limit, neg_ll):
        return ()
    return (0, 1) if (upper if side > 0 else lower) else (0,)


#: How many ranges of the times below them an offset has to be to have run
#: off: a maximum of its own is found nearer (``offset_past_logistic``).
_FAR_OFFSET = 10.0


def offset_past_logistic(
    dist: Any, data: Any, gamma: float, neg_ll: float
) -> bool:
    r"""Whether an offset LogLogistic (``dist``) fitted to truncated
    ``data``, with its offset at ``gamma`` and ``neg_ll``, is on its way to
    the exponential law past its own limit.

    As its offset runs to minus infinity a LogLogistic tends to a Logistic,
    whose own fit has no maximum where its location runs off too: inside the
    windows it then tends to an exponential law (``exponential_limit``).
    There is no Logistic to compare the fit with, and the derivatives so far
    out are rounding, so whether the search saw a maximum there depended on
    the processor.

    The offset has run off where it is far below the times and the law is as
    likely as the fit, and the law is the supremum there where neither way
    back to the family from it raises the likelihood: an offset nearer the
    times, by a thousandth of what would bring it to them, or a Logistic
    whose location is nearer them, by a thousandth of what would bring it
    past them."""
    times = np.concatenate([np.ravel(data.x), np.ravel(data.t)])
    times = times[np.isfinite(times)]
    low, high = float(np.min(times)), float(np.max(times))
    wide = high - low
    if not wide > 0 or not low - gamma > _FAR_OFFSET * wide:
        return False
    limit, side, rate = _exponential_law(data, False)
    if not limit <= neg_ll + 1e-7 * max(1.0, abs(limit)):
        return False
    # The end of the windows that the law is the greatest at
    end = low if side > 0 else high

    def member(ranges: float, log_odds: float) -> float:
        gap = ranges * wide
        beta = abs(rate) * gap
        alpha = gap * np.exp(side * log_odds / beta)
        with np.errstate(all="ignore"):
            return float(
                dist._neg_ll_func(
                    data, alpha, beta, end - gap, 0.0, 1.0, hr=1.0
                )
            )

    small = float(np.log(1e-3))
    return not (
        higher(member(1e3, 10.0 * small), limit)
        or higher(member(1e7, small), limit)
    )


def _log_normal_window(low: npt.NDArray, high: npt.NDArray) -> npt.NDArray:
    """``log(Phi(high) - Phi(low))``, from the tail the window is in."""
    flip = low + high < 0
    low, high = np.where(flip, -high, low), np.where(flip, -low, high)
    upper = log_ndtr(-low)
    return upper + np.log(-np.expm1(log_ndtr(-high) - upper))


def _intervals(data: Any) -> tuple[npt.NDArray, ...]:
    """``(low, high, n)`` of the censored units of positive ``data``, each
    known to lie in an interval."""
    low = np.concatenate([data.x_r, np.zeros(len(data.x_l)), data.x_il])
    high = np.concatenate(
        [np.full(len(data.x_r), np.inf), data.x_l, data.x_ir]
    )
    n = np.concatenate([data.n_r, data.n_l, data.n_i])
    return low.astype(float), high.astype(float), n.astype(float)


def birnbaum_saunders_limit(data: Any) -> tuple[float, str]:
    r"""``(neg_ll, what)``: the least negative log-likelihood of the laws
    the BirnbaumSaunders tends to on truncated ``data`` as ``alpha`` grows
    without end, and what ``beta`` does on the way there; infinite where
    nothing is truncated.

    With :math:`a = 1 / (\alpha \sqrt{\beta})` and :math:`b = \sqrt{\beta}
    / \alpha`, :math:`F(x) = \Phi(a \sqrt{x} - b / \sqrt{x})`. For any
    :math:`x` above 0 it tends to :math:`\Phi(a \sqrt{x})` as :math:`b`
    falls to 0 with :math:`a` held, to :math:`\Phi(-b / \sqrt{x})` as
    :math:`a` does with :math:`b` held, and as both do with :math:`\beta`
    held the density inside a window tends to a multiple of :math:`(x +
    \beta) x^{-3/2}`."""
    if not len(data.n_t_unique):
        return np.inf, ""
    x_o = np.asarray(data.x_o, dtype=float)
    n_o = np.asarray(data.n_o, dtype=float)
    count = float(np.sum(n_o))
    low, high, n_c = _intervals(data)
    n_t = data.n_t_unique
    grid = np.linspace(-7.0, 7.0, 15)
    with np.errstate(all="ignore"):
        # Each interval and window by the square roots of its ends, in
        # units of the times' middle
        seen = np.concatenate([x_o, low, high])
        seen = seen[(seen > 0) & np.isfinite(seen)]
        centre = float(np.exp(np.mean(np.log(seen))))
        tl, tr = np.maximum(data.tl_unique, 0.0), data.tr_unique
        low, high, tl, tr = (
            np.sqrt(np.asarray(v, dtype=float) / centre)
            for v in (low, high, tl, tr)
        )
        x_o = x_o / centre
        logs = float(np.sum(n_o * np.log(x_o)))
        fixed = count * (np.log(2.0 * centre) + 0.5 * np.log(2.0 * np.pi))

        def one_sided(
            total: float, ends: tuple[npt.NDArray, ...]
        ) -> Callable[[float], float]:
            # F = Phi(a y) (or 1 - F), y the root of the time (or of its
            # inverse), 0 at the end of the support, where F jumps
            y1, y2, w1, w2 = ends
            y1, w1 = (np.where(v > 0, v, -np.inf) for v in (y1, w1))

            def neg_ll(q: float) -> float:
                a = np.exp(q)
                return (
                    0.5 * a**2 * total
                    - count * q
                    - float(np.sum(n_c * _log_normal_window(a * y1, a * y2)))
                    + float(np.sum(n_t * _log_normal_window(a * w1, a * w2)))
                )

            return neg_ll

        def level(q: float) -> float:
            beta = np.exp(2.0 * q)

            def mass(y1: npt.NDArray, y2: npt.NDArray) -> npt.NDArray:
                return np.log(2.0 * (y2 - y1) * (1.0 + beta / (y1 * y2)))

            return (
                -float(np.sum(n_o * np.log(x_o + beta)))
                - float(np.sum(n_c * mass(low, high)))
                + float(np.sum(n_t * mass(tl, tr)))
            )

        falls = one_sided(float(np.sum(n_o * x_o)), (low, high, tl, tr))
        grows = one_sided(
            float(np.sum(n_o / x_o)), (1 / high, 1 / low, 1 / tr, 1 / tl)
        )
        found = [
            (fixed + 0.5 * logs + _least(falls, grid)[0], "beta falls to 0"),
            (fixed + 1.5 * logs + _least(grows, grid)[0], "beta grows too"),
        ]
        if (
            np.all(data.truncated_mask)
            and np.all(tl > 0)
            and np.all(np.isfinite(tr))
        ):
            found.append(
                (
                    count * np.log(centre)
                    + 1.5 * logs
                    + _least(level, grid)[0],
                    "beta is held",
                )
            )
    return min(found)


def _birnbaum_saunders_neg_ll(data: Any) -> Callable[[float, float], float]:
    """The BirnbaumSaunders' negative log-likelihood of ``data`` at
    ``(log alpha, log beta)``, mostly from sums taken once."""
    x, n = np.asarray(data.x_o, dtype=float), np.asarray(data.n_o, dtype=float)
    count, total, inverse = (
        float(np.sum(v)) for v in (n, n * x, n / np.maximum(x, 1e-300))
    )
    fixed = 1.5 * float(np.sum(n * np.log(x)))
    fixed += count * (np.log(2.0) + 0.5 * np.log(2.0 * np.pi))
    low, high, n_c = _intervals(data)
    tl, tr = np.maximum(data.tl_unique, 0.0), data.tr_unique

    def window(ends: tuple, alpha: float, beta: float) -> npt.NDArray:
        return _log_normal_window(
            *(
                np.sqrt(v / beta) / alpha - np.sqrt(beta / v) / alpha
                for v in ends
            )
        )

    def neg_ll(log_alpha: float, log_beta: float) -> float:
        alpha, beta = np.exp(log_alpha), np.exp(log_beta)
        squares = (total / beta + inverse * beta - 2.0 * count) / alpha**2
        return float(
            fixed
            + 0.5 * squares
            + count * (log_alpha + 0.5 * log_beta)
            - np.sum(n * np.log(x + beta))
            - np.sum(n_c * window((low, high), alpha, beta))
            + np.sum(data.n_t_unique * window((tl, tr), alpha, beta))
        )

    return neg_ll


def _above_the_gamma_law(dist: Any, data: Any, alpha: float) -> npt.NDArray:
    """The most likely Gamma along the ridge that leaves its law at ``beta =
    0``, of index ``alpha`` (``_gamma_law``). The ridge is at an angle: the
    best shape grows with ``beta`` by some mean of the times, which is
    between 0 and the end of the last window."""
    far = float(np.max(data.tr_unique))

    def best(q: float) -> tuple[float, float]:
        beta = np.exp(q) / far
        return _least(
            lambda more: dist._neg_ll_func(
                data, alpha + more, beta, 0.0, 0.0, 1.0
            ),
            np.linspace(0.0, 1.0, 9) * np.exp(q),
        )

    with np.errstate(all="ignore"):
        q = _least(lambda q: best(q)[0], np.linspace(-9.0, 9.0, 19))[1]
        return np.array([alpha + best(q)[1], np.exp(q) / far])


#: The least ``alpha`` of a fit that no limit is above for a higher peak to be
#: looked for: the 19 found in 695 fits were all from above 1.37.
_LARGE_ALPHA = 1.2


def another_peak(
    dist: Any, data: Any, neg_ll: float, params: npt.ArrayLike
) -> "npt.NDArray | None":
    """Where to search again for a fit whose search verified ``params``,
    with ``neg_ll``, on truncated ``data``, or ``None`` (always for a family
    but the BirnbaumSaunders and the Gamma).

    For a Gamma, where the law it tends to as ``beta`` falls to 0 is more
    likely than the fit and there is a maximum above that (``_gamma_law``),
    that maximum: the likelihood is nearly level from the one to the other,
    and the search had stopped short.

    For a BirnbaumSaunders: the best place of the likelihood's profile in
    ``alpha`` that is higher than the fit and than the family's limits.

    Where a limit is higher than the fit, the likelihood may only rise
    towards it, so the place has to be a peak above the limit. It has an
    ``alpha`` from twice the fit's to thirty times. Of the fits below a limit
    one in ten had one on random samples, and one in four with a true
    ``alpha`` of 2.2, up to 0.8 higher in log-likelihood.

    Where none is, any place higher than the fit has a peak by it. It has an
    ``alpha`` of 1.4 to 5 times the fit's, which is large itself: with a true
    ``alpha`` of 0.4 to 3.5 one fit in 37 had one, up to 0.7 higher. One
    further out than that is not found."""
    if type(dist).__name__ == "Gamma_":
        law = _gamma_law(data, neg_ll)
        if law is None or not law[1] < 0:
            return None
        return _above_the_gamma_law(dist, data, law[0])
    if type(dist).__name__ != "BirnbaumSaunders_":
        return None
    limit = birnbaum_saunders_limit(data)[0]
    log_alpha, log_beta = np.log(np.asarray(params, dtype=float))
    below = higher(limit, neg_ll)
    if not below and not log_alpha > np.log(_LARGE_ALPHA):
        return None
    steps = np.arange(-3, 22) if below else np.arange(1, 8)
    alphas = log_alpha + np.log(2.0) * steps / 3.0
    # (the best beta can be a multiple of alpha squared from the times,
    # either way)
    points, least = (33, 4.0) if below else (17, 2.0)
    with np.errstate(all="ignore"):
        value_at = _birnbaum_saunders_neg_ll(data)
        found = [
            _least(
                lambda q: value_at(a, q),
                log_beta
                + np.linspace(-1.0, 1.0, points)
                * (least + 2 * np.logaddexp(0, a)),
            )
            for a in alphas
        ]
    value = np.array([f[0] for f in found])
    k = int(np.argmin(value))
    if below:
        inner = (value[1:-1] < value[:-2]) & (value[1:-1] < value[2:])
        peaks = np.flatnonzero(inner) + 1
        if not peaks.size:
            return None
        k = int(peaks[np.argmin(value[peaks])])
    if not higher(value[k], min(limit, neg_ll)):
        return None
    return np.exp([alphas[k], found[k][1]])
