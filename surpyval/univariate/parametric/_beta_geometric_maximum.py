r"""Proof that a BetaGeometric fit is the maximum, over every ``a`` and
``b``, for counts seen exactly or censored in any way, with or without late
entry.

Number a unit's trials from ``j = 0`` (the count ``k`` is a failure on trial
``k - 1``) and write :math:`\theta = 1 / (a + b)` and :math:`\pi = a / (a +
b)`. A unit that has passed the trials before ``j`` passes that one, or fails
on it, with the chances

.. math::
    \rho_j = \frac{1 - \pi + j\theta}{1 + j\theta}, \qquad
    1 - \rho_j = \frac{\pi}{1 + j\theta},

and :math:`\theta = 0` is a Geometric's. A row says that a unit under
observation from trial ``t`` on passed those up to ``e`` and, unless it was
still running, failed on one of the trials from ``e`` to ``l - 1``.

**1. One** :math:`\theta` **at a time.** The log-likelihood is concave in
:math:`\pi`. The trials passed add logs of linear functions. A failure adds
:math:`\log(1 - R)` with :math:`R = \prod_{e \le j < l} \rho_j`: a product of
positive, falling, linear functions of :math:`\pi`, which is convex (its
second derivative is a sum of products of two slopes, both negative, and
positive factors). So :math:`1 - R` is concave, and its log is. The best
:math:`\pi` is bracketed, and a tangent bounds what is left
(:meth:`_Rows.profile`).

**2. Every** :math:`\theta`. The profile over :math:`\pi` is bounded by
:mod:`._chord_ceiling`, which asks how fast the log-likelihood can bend down
in one parameter with :math:`\pi` held. For a row whose trial of failure is
not known the second derivative of its log is the mean of that of each trial's
plus a variance, so it is at least what the most trials passed and the
fewest entered give.

- *From the Geometric to* :math:`\theta = 1`: each trial passed bends by
  :math:`-(j / (1 - \pi + j\theta))^2` and each entered by :math:`+(j / (1 +
  j\theta))^2`.
- *Beyond*, in :math:`\varphi = 1 / \theta = a + b`: as :math:`\rho_j =
  ((1 - \pi)\varphi + j) / (\varphi + j)` and :math:`1 - \rho_j =
  \pi\varphi / (\varphi + j)`, each trial passed from the second on bends by
  :math:`-((1 - \pi) / ((1 - \pi)\varphi + j))^2`, each entered by
  :math:`+(\varphi + j)^{-2}`, and a failure after the first trial by
  :math:`-\varphi^{-2}`.

Only the :math:`\pi` that can be best over the range matter. With the
failures on the first trial each may have been on, the slope in :math:`\pi`
is the largest it can be; it is then :math:`F / \pi - \sum_j U_j / (1 - \pi +
j\theta)` for ``F`` failures and :math:`U_j` units that passed ``j``, which
rises with :math:`\theta` and falls with :math:`\pi`. So its root at the
largest :math:`\theta` of the range is above every best :math:`\pi`, and the
root at the smallest, with the failures as late as they may be, below.

- *Near* :math:`\varphi = 0` the units fail on the first trial or never. A
  failure known to be on a trial from ``e >= 1`` to ``l - 1`` has a chance of
  at most :math:`\varphi \sum 1 / j`, too low from some :math:`\varphi` on.
  Where there is none, a unit found failed has at most :math:`\pi + \varphi
  \sum_{1 \le j < l} 1 / j` and one still running :math:`1 - \pi`, and the
  highest such a likelihood can be has a closed form.

There is a maximum, as the likelihood there and at the Geometric is below the
fit's. (At least one unit seen from the start has to be known to have passed
its first trial. Else ``b`` can be best at 0, where there is no member.)

**What is not proven.** Windows that end: a unit seen only because it failed
by ``tr`` divides by :math:`1 - R`, and the log-likelihood is not known to be
concave in :math:`\pi`. Counts past :data:`_LONGEST`.

*Rounding.* Each log is of a number near enough to the size of its own
terms, and :data:`_ULPS` units of the last place of those are allowed for.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import _chord_ceiling

_Array = npt.NDArray

#: The longest count that is looked at: every trial is a term of a sum at
#: every ``theta``.
_LONGEST = 3000
#: The rounding allowed for, in units of the last place of a row's terms.
_ULPS = 32.0
#: Steps for the best chance at a ``theta``
_STEPS = 60
#: How many ``theta`` to give up at
_MOST_POINTS = 3000
#: The logs of ``theta`` that :func:`most_likely` looks between, at how many
#: places, and at how many between the best one's neighbours, how often
_LOOKED_OVER = (-14.0, 14.0)
_LOOKS, _LOOKS_CLOSER, _ROUNDS = 57, 9, 8


class _Rows:
    """Rows of trials: under observation from ``t``, all passed up to ``e``,
    and failed on one from ``e`` to ``l - 1`` (still running where ``l`` is
    infinite), with their weights."""

    def __init__(self, t: _Array, e: _Array, l_: _Array, n: _Array) -> None:
        rows = np.column_stack([t, e, l_])
        rows, of = np.unique(rows, axis=0, return_inverse=True)
        n = np.bincount(np.asarray(of).reshape(-1), weights=n)
        t, e, l_ = rows.T
        failed = np.isfinite(l_)
        known, several = l_ == e + 1, failed & (l_ > e + 1)
        self.failures = float(np.sum(n[failed]))
        self.longest = int(np.max(np.where(failed, l_, e)))
        self.j = np.arange(self.longest + 1, dtype=float)

        def on(first: _Array, end: _Array, weight: _Array) -> _Array:
            """The weight of the units with trial ``j`` from ``first`` to
            before ``end``."""
            change = np.zeros(self.j.size + 1)
            np.add.at(change, first.astype(int), weight)
            np.add.at(change, end.astype(int), -weight)
            return np.cumsum(change)[:-1]

        #: The units sure to have passed each trial, and that may have;
        #: those sure to have entered it
        self.passed = on(t, e, n)
        latest = np.where(failed, l_ - 1.0, e)
        self.may_pass = on(t, latest, n)
        self.entered = on(t, np.where(failed, e + 1.0, e), n)
        #: The failures on a known trial: their number, and by the trial
        self.n_known = float(np.sum(n[known]))
        self.failed_on = on(e[known], l_[known], n[known])
        self.e, self.end = e[several].astype(int), l_[several].astype(int)
        self.n_between = n[several]
        #: The failures that may be after the first trial
        self.may_be_late = float(np.sum(n[failed & (l_ >= 2)]))
        # For :meth:`least_phi`
        harmonic = np.concatenate(
            [[0.0, 0.0], np.cumsum(1.0 / np.maximum(self.j[1:], 1.0))]
        )
        # (harmonic[i] is the sum of 1 / j for j from 1 to i - 1)
        late = failed & (e >= 1)
        wide = harmonic[l_[late].astype(int)] - harmonic[e[late].astype(int)]
        self.late = float(np.sum(n[late]))
        self.late_widths = float(n[late] @ np.log(wide))
        self.early = float(np.sum(n[failed & ~late]))
        self.widest = float(
            np.max(harmonic[l_[failed & ~late].astype(int)], initial=0.0)
        )
        self.after = float(np.sum(n[~failed & (t == 0) & (e >= 1)]))
        #: The best chance found at each theta
        self.found: "dict[float, float]" = {}

    # -- at given theta and pi ----------------------------------------------

    def at(
        self, theta: _Array, pi: _Array
    ) -> tuple[_Array, _Array, _Array, _Array]:
        """The log-likelihood at each ``theta`` and ``pi``, its slope and
        second derivative in ``pi``, and what rounding can take from it."""
        entered = 1.0 + self.j * theta[:, None]
        passed = (1.0 - pi)[:, None] + self.j * theta[:, None]
        log_rho = np.log1p(-pi[:, None] / entered)
        value = log_rho @ self.passed - np.log(entered) @ self.failed_on
        off = -(log_rho @ self.passed) + np.log(entered) @ self.failed_on
        # (1 - pi keeps what it lost where pi is near 1)
        off = off + (1.0 / passed) @ self.passed
        slope = -(1.0 / passed) @ self.passed + self.n_known / pi
        second = -(passed**-2.0) @ self.passed - self.n_known / pi**2
        value = value + self.n_known * np.log(pi)
        off = off + self.n_known * (1.0 - np.log(pi))
        if self.e.size:
            parts = []
            for each in (log_rho, 1.0 / passed, passed**-2.0):
                total = np.zeros((theta.size, self.j.size + 1))
                total[:, 1:] = np.cumsum(each, axis=1)
                parts.append(total[:, self.end] - total[:, self.e])
                if each is log_rho:
                    size = 1.0 - total[:, self.end]
            g, first, bend = parts
            rest = -np.expm1(g)
            odds = np.exp(g) / rest
            n = self.n_between
            value = value + np.log(rest) @ n
            slope = slope + (first * odds) @ n
            second = second + (bend * odds - first**2 * odds / rest) @ n
            off = off + (1.0 + np.abs(np.log(rest))) @ n
            off = off + ((size + first) * odds) @ n
        return value, slope, second, _ULPS * np.finfo(float).eps * off

    # -- the profile ---------------------------------------------------------

    def profile(self, theta: _Array) -> _Array:
        """The highest log-likelihood at each ``theta``, from above."""
        theta = np.asarray(theta, dtype=float)
        low, high = np.zeros(theta.size), np.ones(theta.size)
        pi = self._start(theta)
        for _ in range(_STEPS):
            _, slope, second, _ = self.at(theta, pi)
            up = slope > 0
            low, high = np.where(up, pi, low), np.where(up, high, pi)
            with np.errstate(all="ignore"):
                # Newton's step for pi times the slope, or that times
                # 1 - pi, which are nearly straight at the two ends
                step = -slope / second
                to = np.where(
                    up,
                    pi + step / (1.0 + step / pi),
                    pi + step,
                )
            inside = (to > low) & (to < high)
            to = np.where(inside, to, 0.5 * (low + high))
            done = np.abs(to - pi) <= 1e-9 * np.minimum(pi, 1.0 - pi)
            pi = to
            if np.all(done):
                break
        # A point on each side of the top: the function is below the tangent
        # at the first, as far as the second
        value, slope, second, off = self.at(theta, pi)
        for t, best in zip(theta.tolist(), pi.tolist()):
            self.found[t] = best
        with np.errstate(all="ignore"):
            aside = 2.0 * np.abs(slope / second) + 1e-5 / np.sqrt(-second)
        aside = np.minimum(aside, 0.5 * np.minimum(pi, 1.0 - pi))
        way = np.where(slope >= 0, 1.0, -1.0)
        _, across, _, off_across = self.at(theta, pi + way * aside)
        top = value + off + np.abs(slope) * aside
        sure = (across * way <= 0) & np.isfinite(top + off_across)
        return np.where(sure, top, np.inf)

    def _start(self, theta: _Array) -> _Array:
        if self.found:
            at = np.array(sorted(self.found))
            near = np.interp(theta, at, [self.found[v] for v in at.tolist()])
        else:
            trials = np.sum(self.passed) + self.failures
            near = np.full(theta.size, self.failures / trials)
        return np.clip(near, 1e-12, 1.0 - 1e-9)

    # -- how fast it can bend -------------------------------------------------

    def _root(self, passed: _Array, theta: _Array, above: bool) -> _Array:
        """A chance just above, or just below, the root of :math:`F / \\pi =
        \\sum_j U_j / (1 - \\pi + j\\theta)`, for ``passed`` as ``U``; 1 or
        0 where there is none."""
        low, high = np.zeros(theta.size), np.ones(theta.size)
        x = self._start(theta)
        for _ in range(_STEPS):
            left = 1.0 - x[:, None] + self.j * theta[:, None]
            u = (1.0 / left) @ passed
            over = self.failures > x * u
            low, high = np.where(over, x, low), np.where(over, high, x)
            if np.all(high - low <= 1e-3 * np.minimum(high, 1.0 - low)):
                break
            # (the root with the rest held, then a little past it, so that
            # the other end comes in too)
            to = self.failures / u
            to = np.where(over, to * (1.0 + 1e-4), to * (1.0 - 1e-4))
            inside = (to > low) & (to < high)
            x = np.where(inside, to, 0.5 * (low + high))
        return high if above else low

    def _chances_over(self, t0: _Array, t1: _Array) -> tuple[_Array, _Array]:
        """The least and the greatest best ``pi`` at any ``theta`` between
        ``t0`` and ``t1``."""
        return (
            self._root(self.may_pass, t0, False),
            self._root(self.passed, t1, True),
        )

    def bend_in_theta(self, t0: _Array, t1: _Array) -> _Array:
        """``K`` over ranges of ``theta`` from ``t0`` to ``t1``."""
        _, high = self._chances_over(t0, t1)
        j = self.j[1:]
        left = (1.0 - high)[:, None] + j * t0[:, None]
        with np.errstate(divide="ignore"):
            K = (j / left) ** 2 @ self.may_pass[1:]
        K = K - (j / (1.0 + j * t1[:, None])) ** 2 @ self.entered[1:]
        return K + 1e-9 * np.abs(K)

    def bend_in_phi(self, f0: _Array, f1: _Array) -> _Array:
        """``K`` over ranges of ``phi = 1 / theta`` from ``f0`` to ``f1``."""
        low, _ = self._chances_over(1.0 / f1, 1.0 / f0)
        j, q = self.j[1:], (1.0 - low)[:, None]
        K = (q / (q * f0[:, None] + j)) ** 2 @ self.may_pass[1:]
        K = K + self.may_be_late / f0**2
        K = K - (f1[:, None] + j) ** -2.0 @ self.entered[1:]
        return K + 1e-9 * np.abs(K)

    def least_phi(self, level: float) -> "float | None":
        """A ``phi``, at most 1, up to which no log-likelihood reaches
        ``level``; ``None`` where none is found."""
        if self.late:
            at = (level - self.late_widths) / self.late
            return min(1.0, float(np.exp(at)) * (1.0 - 1e-9))
        for phi in 0.5 ** np.arange(1.0, 40.0):
            # w^after (1 - w + phi h)^early at its best w
            whole = 1.0 + phi * self.widest
            w = min(1.0, whole * self.after / (self.after + self.early))
            top = self.after * np.log(w) + self.early * np.log(whole - w)
            if top < level:
                return float(phi)
        return None


def _rows(surv_data: Any) -> "_Rows | None":
    """The rows of a ``SurpyvalData``; ``None`` where some have windows that
    end, or are not covered."""
    if np.any(np.isfinite(np.asarray(surv_data.tr, dtype=float))):
        return None
    c = np.asarray(surv_data.c)
    x = np.asarray(surv_data.x, dtype=float)
    first, last = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    t = np.maximum(np.asarray(surv_data.tl, dtype=float), 0.0)
    # (k is a failure on trial k - 1, by k on one before k)
    e = np.where(c == 0, first - 1.0, np.where(c == -1, 0.0, first))
    e, l_ = np.maximum(e, t), np.where(c == 1, np.inf, last)
    n = np.asarray(surv_data._likelihood_counts(), dtype=float)
    says = ((e > t) | np.isfinite(l_)) & (n > 0)
    t, e, l_, n = (v[says] for v in (t, e, l_, n))
    failed = np.isfinite(l_)
    if not np.any(failed) or not np.any((t == 0) & (e >= 1)):
        return None
    if np.max(np.where(failed, l_, e)) > _LONGEST:
        return None
    return _Rows(t, e, l_, n)


def most_likely(surv_data: Any) -> "_Array | None":
    """The most likely ``a`` and ``b`` that a look over :math:`\\theta = 1 /
    (a + b)` finds, the best :math:`\\pi` at each being known
    (:meth:`_Rows.profile`); ``None`` where that is next to an end of the
    look (a Geometric, or units that fail on the first trial or never), and
    for rows that are not covered. It is a place to search from, and proves
    nothing: another peak could lie between the places looked at.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric._beta_geometric_maximum import (
    ...     most_likely,
    ... )
    >>> data = SurpyvalData([1, 1, 1, 2, 5, 14], c=[0, 0, 0, 0, 0, 1])
    >>> [round(float(v), 2) for v in most_likely(data)]
    [0.47, 0.46]
    >>> most_likely(SurpyvalData([4, 5, 6])) is None  # nearer to a Geometric
    True
    """
    rows = _rows(surv_data)
    if rows is None:
        return None
    at = np.linspace(*_LOOKED_OVER, _LOOKS)
    with np.errstate(all="ignore"):
        for _ in range(_ROUNDS):
            thetas = np.exp(at)
            value = rows.profile(thetas)
            # (infinite where the best chance was not found)
            value = np.where(np.isfinite(value), value, -np.inf)
            i = int(np.argmax(value))
            if i in (0, at.size - 1) or not np.isfinite(value[i]):
                return None
            # (as the profile kept it: the exponential of one number alone
            # can differ from it in the last bit)
            theta = float(thetas[i])
            at = np.linspace(at[i - 1], at[i + 1], _LOOKS_CLOSER)
        if not value[i] > rows.profile(np.zeros(1))[0]:
            return None
    pi = rows.found[theta]
    return np.array([pi / theta, (1.0 - pi) / theta])


def shortfall(surv_data: Any, params: npt.ArrayLike) -> "float | None":
    """How far the log-likelihood at ``params``, ``a`` and ``b``, is below
    the highest at any values of them, at most; ``None`` where that is not
    shown to be within ``PROVEN_WITHIN``.

    Examples
    --------
    >>> from surpyval import BetaGeometric, SurpyvalData
    >>> from surpyval.univariate.parametric._beta_geometric_maximum import (
    ...     shortfall,
    ... )
    >>> data = SurpyvalData([1, 1, 1, 2, 5, 14], c=[0, 0, 0, 0, 0, 1])
    >>> model = BetaGeometric.fit(data)
    >>> shortfall(data, model.params) < 1e-6
    True
    >>> print(shortfall(data, [1.0, 1.0]))
    None
    """
    a, b = np.asarray(params, dtype=float)
    if not (np.isfinite(a + b) and a > 0 and b > 0):
        return None
    rows = _rows(surv_data)
    if rows is None:
        return None
    theta, pi = 1.0 / (a + b), a / (a + b)
    with np.errstate(all="ignore"):
        value, _, _, off = rows.at(np.array([theta]), np.array([pi]))
        fit = float(value[0] - off[0])
        if not np.isfinite(fit):
            return None
        level = fit + 0.9 * PROVEN_WITHIN
        rows.found[theta] = pi
        least = rows.least_phi(fit)
        if least is None or not rows.profile(np.zeros(1))[0] < fit:
            return None
        top = _chord_ceiling.ceiling(
            rows.profile,
            rows.bend_in_theta,
            _chord_ceiling.points_about(theta, 0.0, 1.0),
            level,
            _MOST_POINTS,
        )
        if top is None or least >= 1.0:
            return None if top is None else max(top - fit, 0.0)
        beyond = _chord_ceiling.ceiling(
            lambda phi: rows.profile(1.0 / phi),
            rows.bend_in_phi,
            _chord_ceiling.points_about(1.0 / theta, least, 1.0),
            level,
            _MOST_POINTS,
        )
    return None if beyond is None else max(top - fit, beyond - fit, 0.0)
