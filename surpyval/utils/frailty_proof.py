r"""Whether a Poisson process with a frailty has a maximum, and whether a fit
is it: a ceiling on the log-likelihood over every variance there is.

A cluster ``g`` with ``n_g`` events and a cumulative intensity ``A_g`` at a
frailty of 1 adds :math:`\psi(n_g, A_g, \theta) = \log E[u^{n_g} e^{-u A_g}]`
to the log-likelihood, beside the log intensities of its events, which are
linear in the coordinates :math:`\phi` of :mod:`surpyval.utils.intensity_proof`
(the log intensity is ``a + b v``, plus the covariates' part).

**One peak at each variance.** :math:`\log A_g` is convex in :math:`\phi` (the
log of a sum of exponentials), and :math:`\psi` is concave in
:math:`l = \log A` and falls with it, for a frailty whose log has a
log-concave density. So at each :math:`\theta` the
log-likelihood is concave in :math:`\phi`, with the best value
:math:`P(\theta)`, and tangent planes close around the best :math:`\phi` give a
ceiling on it (:mod:`surpyval.utils.maximum_proof`).

**One ceiling for every other variance.** Let :math:`J(n, m, \theta)` be the
highest value of :math:`\psi(n, e^l, \theta) + m l` over ``l``. Then

.. math::
    L(\phi, \theta) \le S \cdot \phi - \sum_g m_g \log A_g(\phi)
    + \sum_g J(n_g, m_g, \theta)

for any :math:`m_g`, and :math:`\theta` is in the last sum alone. With
:math:`m_g` the expected :math:`u_g A_g` given the data, at the best
:math:`\phi` for a :math:`\theta_i`, the rest is highest at that :math:`\phi`
too. So

.. math::
    P(\theta) \le P(\theta_i)
    + \sum_g [J(n_g, m_g, \theta) - J(n_g, m_g, \theta_i)]

at every :math:`\theta`, with equality at :math:`\theta_i`. (The tangent
planes are those of the first line, mixed so that their slopes cancel, and
the :math:`m_g` are mixed with the same weights: ``J`` is convex in ``m``.) A
few of these, from the fit out to 0 and to infinity, cover every variance.

**Gamma.** With :math:`d = n - m`,

.. math::
    J = \sum_{k<n} \log(1 + k\theta) + m \log m
    - (n + 1/\theta) \log(1 + n\theta) + (d + 1/\theta) \log(1 + d\theta)

while :math:`1 + d\theta > 0`, and no bound beyond. Its derivative is

.. math::
    d^2 f(d\theta) - \sum_{k<n} \frac{f(\theta / (1 + k\theta))}
    {(1 + k\theta)^2}, \qquad f(x) = \frac{x - \log(1 + x)}{x^2}.

As :math:`f` is positive and falls, the terms with ``d`` above 0 fall with
:math:`\theta` and all the others rise. So over a range the derivative lies
between sums known from its two ends, and the ceiling between two points is
known from its values and derivatives there. At :math:`\theta = 0` the
derivative is :math:`(d^2 - n) / 2`, the score test's; where the ceiling from
0 falls from there on, a variance of 0 is the best one.

**Log-normal and inverse Gaussian.** The density of :math:`w = \log u` is
:math:`(2\pi\theta)^{-1/2} e^{-c(w)/\theta}`, times an exponential of ``w``,
with :math:`c = w^2 / 2` or :math:`\cosh w - 1`. Both have :math:`2 c c'' \ge
c'^2`, which makes :math:`c(w) / \theta` convex in ``w`` and :math:`\theta`
together. So by Prekopa's theorem (1973) the integral
over ``w`` leaves :math:`\psi + \frac12 \log\theta` concave in ``l`` and
:math:`\theta` together, and with ``G`` clusters the log-likelihood plus
:math:`\frac G2 \log\theta` in :math:`\phi` and :math:`\theta`. Its tangent
planes at :math:`\theta_i`, mixed to be level in :math:`\phi`, give

.. math::
    P(\theta) \le P(\theta_i) + s (\theta - \theta_i)
    - \frac G2 \log \frac{\theta}{\theta_i},

``s`` the slope of that sum in :math:`\theta`. It is convex, so over a range
it is highest at an end. It is of no use down to 0. There the ceiling is that
of the :math:`m_g`, taken at 0, where they are the :math:`A_g`:

- *Log-normal.* ``J`` has the derivative :math:`(d^2 - V) / 2`, where ``V`` is
  the mean less the variance of :math:`x = uA` given the data, by the heat
  equation. The variance is at most the mean of :math:`x^2 / (x + 1/\theta)`
  (Brascamp and Lieb 1976), which a parabola through ``m`` bounds by its first
  two moments: :math:`V \ge m / (1 + \theta m)`, less a term of the order of
  :math:`\theta^2 m^2`.
- *Inverse Gaussian.* With :math:`B = (\sqrt{1 + 2\theta A} - 1) / \theta`,
  :math:`\psi` is ``-B``, less :math:`n \log(1 + \theta B)`, plus the log of a
  Bessel polynomial of degree ``n - 1`` in :math:`s = \theta / (1 + \theta B)`,
  which is at most ``n (n - 1) / 2`` times ``s``. Let :math:`\hat\psi` have
  that in its place: it is no lower, and the same at :math:`\theta = 0`. So
  ``J`` less its value at 0 is at most the same of :math:`\hat\psi`, whose
  derivative is that of :math:`\hat\psi` in :math:`\theta` at the best ``B``
  *of* :math:`\hat\psi + m l`. That ``B`` lies between bounds that close as
  they are put back into its equation, and so does the derivative.

**A variance that runs off.** *Gamma.* With :math:`m = n` the derivative is
below 0 for ``n`` of 1 or more, and ``J`` is 0 for ``n = 0``. *Log-normal.* A
density of ``w`` of at most :math:`(2\pi\theta)^{-1/2}` gives
:math:`\psi \le \log\Gamma(n) - n l - \frac12 \log(2\pi\theta)`. So in both
the log-likelihood is at most the best of :math:`S \cdot \phi - \sum n_g \log
A_g`, a likelihood in which each cluster has a rate of its own, plus a number
that falls without end. Where that best is finite the log-likelihood has a
maximum, whatever the number of clusters without an event, unless a direction
of :mod:`surpyval.recurrent.regression._separation` has none at any variance.
It is infinite where the shape can run off with a rate for each cluster:
every event at the very end of its own cluster's watch (:class:`AtTheEnd`).

*Inverse Gaussian.* The law does not spread out without end: with its scale
taken into ``a`` it tends to the positive stable law of index 1/2. With
:math:`\kappa = 1 / \theta` a cluster then adds :math:`\kappa +
\Lambda_n(\kappa A + \kappa^2 / 2)`, and :math:`\Lambda_n` falls. So the
log-likelihood is at most the best under that limit plus :math:`G \kappa`. And
it rises from the limit, with a slope of ``G`` in :math:`\kappa`: the limit is
never the best, and there is a maximum wherever no direction of
``_separation`` has none.

**That there is a maximum.** At each variance the points as good as the fit are
in a simplex (:mod:`surpyval.utils.maximum_proof`), and past a finite variance
there are none. So they are a bounded set, and closed, as a variance of 0 is
part of the model. One edge is not: a power law's shape is above 0, and where
nothing was watched from age 0 the likelihood goes on to 0 and below without a
break. There it is proven beside that at or below 0 it is always lower than at
the fit: with the slope in the shape taken off, which can only raise it on that
side, the ceilings are worked out again, and are below the fit.

**Rounding** is as in :mod:`surpyval.utils.maximum_proof`: the slopes at the
planes' points have to differ as the second derivative says, and the heights
allow for slopes that are off (:func:`level_planes`). A ceiling is
otherwise a sum of terms, and what rounding can take from it, by the sizes of
its terms, is left free below the 1e-6 that is proven. Where that is a tenth of
the 1e-6 (a log-likelihood of some 1e7) nothing is proven. The log-normal's
integral is by a trapezoidal rule to about 1e-12.

**A spline.** Where the log of the cumulative intensity is a spline in the log
of age (``SplineNHPP``) and every system is watched from age 0,
:math:`\log A_g` is convex in its coefficients again, and an event adds the
log of the spline's slope, which is concave. The planes bound that too, and the
rest is as it was.

Late entry adds no term here: an item is not in the data because it had no
event before. For lives, whose law is divided by the chance to reach the entry,
none of this holds as it stands.
"""

from __future__ import annotations

from copy import copy
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.special import gammaln

from surpyval.utils.linalg import finite_svd
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    SIZES,
    SLOPES_AGREE,
    not_below_rounding,
    simplex_corners,
)

#: The most ceilings, and rounds of them, before a proof is given up.
_MOST, _ROUNDS = 1000, 12
#: The most to begin with, on either side of the fit.
_FIRST = 100
_NEWTON = 60
#: Half of the Newton decrement squared at which a point is good enough: it
#: is that far below the best, and its ceiling counts it.
_CLOSE = 1e-10
#: What rounding may take from a sum, as a share of its terms' size.
_ROUNDING = 32.0 * float(np.finfo(float).eps)
#: How many numbers an array may hold: more variances wait their turn.
_AT_ONCE = 2_000_000
#: Where, between two variances, the ceilings of both are worked out.
_BETWEEN = np.array([0.0, 0.04, 0.12, 0.25, 0.4, 0.55, 0.7, 0.83, 0.93, 1.0])


#: The error that the heights of the planes allow for in a slope, as
#: ``SLOPES_OFF`` of :mod:`surpyval.utils.maximum_proof`; the error, in
#: standard errors, that the averages beside them do (ten times as much for a
#: log-normal, whose integral is by a rule); and the most that the best
#: ``log A`` of a cluster is taken to move from one variance to another. The
#: last two are assumptions.
_SLOPES_OFF = 0.25
_SLOPES_RIGHT = 1e-12
_LOGS = 40.0


def _stretch(theta: NDArray) -> NDArray:
    """How far from ``theta`` a ceiling that is taken there is used, and at
    least :data:`_LOGS`."""
    return np.maximum(_LOGS, 4.0 * theta)


class Windows(NamedTuple):
    """The stretches of age watched: over each the log intensity is
    ``X phi + phi[slope] v``, for ``v`` from ``low`` to ``high``."""

    low: NDArray
    high: NDArray
    X: NDArray
    #: The coordinate that multiplies ``v``; -1 for a constant rate.
    slope: NDArray
    cluster: NDArray


def _tails(b: NDArray, width: NDArray) -> "tuple[NDArray, NDArray, NDArray]":
    """The integrals of ``exp(-b s)``, ``s exp(-b s)`` and ``s^2 exp(-b s)``
    for ``s`` from 0 to ``width`` (it may be infinite), for each of ``b``, at
    or above 0 (a column)."""
    if np.all(np.isinf(width)):
        one = np.broadcast_to(1.0 / b, (b.shape[0], width.size))
        return one, one**2, 2.0 * one**3
    u = b * width
    near = u < 0.1
    big = np.where(near, 1.0, u)
    fall = np.exp(-big)
    # (in units of 1 / b, where u is not small)
    whole = 1.0 / np.where(b > 0, b, 1.0)
    past = np.where(np.isinf(big), 0.0, big)
    zero = whole * (1.0 - fall)
    one = whole**2 * (1.0 - (1.0 + past) * fall)
    two = whole**3 * (2.0 - (2.0 + 2.0 * past + past**2) * fall)
    if near.any():
        small = np.where(near, u, 0.0)
        term = np.where(near, width, 0.0)
        series = [np.zeros(u.shape) for _ in range(3)]
        for j in range(10):
            for power in range(3):
                series[power] += term / (j + power + 1)
            term = term * -small / (j + 1)
        flat = np.where(near, width, 0.0)
        zero = np.where(near, series[0], zero)
        one = np.where(near, flat * series[1], one)
        two = np.where(near, flat**2 * series[2], two)
    return zero, one, two


class Points(NamedTuple):
    """The clusters' cumulative intensities at several ``phi``."""

    phi: NDArray
    #: A row to each ``phi``, a column to each cluster.
    A: NDArray
    #: The derivatives of ``A``, by the last axis.
    B: NDArray
    #: Of the windows: the integral, and those of ``v`` and ``v^2``.
    parts: "tuple[NDArray, NDArray, NDArray]"


class Histories:
    """What the likelihood needs of the data: the sum ``S`` of the events'
    rows, each cluster's events ``n``, and the time watched. Every cluster
    has a window."""

    def __init__(
        self,
        S: NDArray,
        n: NDArray,
        windows: Windows,
        slopes: "NDArray | None" = None,
        at_end: bool = False,
    ) -> None:
        #: Whether every event is at the very end of its cluster's watch
        self.at_end = at_end
        self.S = np.asarray(S, dtype=float)
        #: For a spline in the log of age, whose log intensity has the log of
        #: its slope too, concave in ``phi``: the slope at each event, by the
        #: coordinates.
        self.rises = slopes
        order = np.argsort(windows.cluster, kind="stable")
        self.windows = w = Windows(*(np.asarray(p)[order] for p in windows))
        present, self.first = np.unique(w.cluster, return_index=True)
        self.of = np.searchsorted(present, w.cluster)
        self.n = np.asarray(n, dtype=float)[present]
        self.G = self.n.size
        self.size = max(1.0, float(self.n.sum()), float(self.G))
        self.most = float(self.n.max(initial=0.0))
        self.k = np.arange(int(self.n.max(initial=0.0)), dtype=float)
        self.whole = self.n.astype(int)
        self.slopes = [int(s) for s in np.unique(w.slope)]
        self.outer = np.einsum("ij,ik->ijk", w.X, w.X).reshape(len(w.X), -1)
        self.rows = max(1, _AT_ONCE // max(1, w.low.size * w.X.shape[1]))

    def _by_cluster(self, values: NDArray) -> NDArray:
        if self.G == self.of.size:
            return values
        return np.add.reduceat(values, self.first, axis=1)

    def at(self, phi: NDArray) -> Points:
        """At each row of ``phi``."""
        low, high, X, slope, _ = self.windows
        K, d = phi.shape
        shape = (K, low.size)
        size, first, second = (np.zeros(shape) for _ in range(3))
        eta = phi @ X.T
        for s in self.slopes:
            here = slice(None) if len(self.slopes) == 1 else slope == s
            lo, hi = low[here], high[here]
            if s < 0:
                size[:, here] = np.exp(eta[:, here]) * (hi - lo)
                continue
            # From the end where the exponential is the larger
            b = phi[:, [s]]
            sign = np.where(b >= 0, 1.0, -1.0)
            end = np.where(b >= 0, hi, lo)
            zero, one, two = _tails(np.abs(b), hi - lo)
            scale = np.exp(eta[:, here] + b * end)
            size[:, here] = scale * zero
            first[:, here] = scale * (end * zero - sign * one)
            second[:, here] = scale * (
                end**2 * zero - 2.0 * sign * end * one + two
            )
        B = np.empty((K, self.G, d))
        for j in range(d):
            column = size * X[:, j]
            if j in self.slopes:
                column = column + np.where(slope == j, first, 0.0)
            B[:, :, j] = self._by_cluster(column)
        return Points(phi, self._by_cluster(size), B, (size, first, second))

    def second(self, points: Points, weight: NDArray) -> NDArray:
        """The sums of the second derivatives of ``A`` over the clusters,
        with a ``weight`` each: a matrix to each row."""
        _, _, X, slope, _ = self.windows
        size, first, second = points.parts
        K, d = points.phi.shape
        by = weight if self.G == self.of.size else weight[:, self.of]
        out = ((by * size) @ self.outer).reshape(K, d, d)
        for s in self.slopes:
            if s < 0:
                continue
            here = slope == s
            across = (by * np.where(here, first, 0.0)) @ X
            out[:, s, :] += across
            out[:, :, s] += across
            out[:, s, s] += np.sum(by * np.where(here, second, 0.0), axis=1)
        return out

    # The events' log intensities, and their derivatives
    def events(self, phi: NDArray) -> NDArray:
        out = phi @ self.S
        if self.rises is None:
            return out
        slope = phi @ self.rises.T
        log = np.log(np.where(slope > 0, slope, 1.0)).sum(axis=1)
        return np.where(np.all(slope > 0, axis=1), out + log, -np.inf)

    def events_slope(self, phi: NDArray) -> NDArray:
        out = np.broadcast_to(self.S, phi.shape)
        if self.rises is None:
            return out
        return out + (1.0 / (phi @ self.rises.T)) @ self.rises

    def events_curve(self, phi: NDArray) -> "NDArray | float":
        if self.rises is None:
            return 0.0
        by = (phi @ self.rises.T) ** -2.0
        return np.einsum("ei,ke,ej->kij", self.rises, by, self.rises)

    def own_rates(self) -> "NDArray | None":
        """The directions of ``phi`` that change the likelihood with a rate
        for each cluster with an event, as columns: all but those that move
        a cluster's log intensity by the same everywhere. ``None`` where it
        is not clear which these are."""
        X = self.windows.X
        apart = (X - X[self.first[self.of]])[self.n[self.of] > 0]
        seen = np.unique(self.windows.slope[self.n[self.of] > 0])
        lines = np.eye(X.shape[1])[seen[seen >= 0].astype(int)]
        rows = [apart, lines] + ([] if self.rises is None else [self.rises])
        _, size, V = finite_svd(np.vstack(rows), full_matrices=False)
        if not size.size or not size[0] > 0:
            return np.zeros((X.shape[1], 0))
        kept = size > 1e-7 * size[0]
        if np.any(size[~kept] > 1e-13 * size[0] * len(X)):
            return None
        return np.asarray(V[kept].T)


class Ceilings(NamedTuple):
    """Ceilings taken at the variances ``theta``: the best ``phi`` at each,
    the log-likelihood there, the most that any other ``phi`` can be higher
    (``short``), and what the family needs for the other variances."""

    theta: NDArray
    phi: NDArray
    value: NDArray
    short: NDArray
    mixed: NDArray

    def taken(self, order: NDArray) -> "Ceilings":
        return Ceilings(*(part[order] for part in self))

    def joined(self, other: "Ceilings") -> "Ceilings":
        both = Ceilings(*(np.concatenate(p) for p in zip(self, other)))
        return both.taken(np.argsort(both.theta, kind="stable"))


def _roots(minus: NDArray) -> "tuple[NDArray, NDArray]":
    """Of each matrix ``S`` with ``S S'`` its inverse, and whether it is
    positive definite."""
    K, d, _ = minus.shape
    diagonal = np.einsum("kii->ki", minus)
    good = np.all(diagonal > 0, axis=1) & np.all(
        np.isfinite(minus), axis=(1, 2)
    )
    unit = np.sqrt(np.where(good[:, None], diagonal, 1.0))
    scaled = np.where(
        good[:, None, None],
        minus / (unit[:, :, None] * unit[:, None, :]),
        np.eye(d),
    )
    scaled = 0.5 * (scaled + np.swapaxes(scaled, 1, 2))
    try:
        root = np.linalg.cholesky(scaled)
    except np.linalg.LinAlgError:
        root = np.tile(np.eye(d), (K, 1, 1))
        for k in range(K):
            try:
                root[k] = np.linalg.cholesky(scaled[k])
            except np.linalg.LinAlgError:
                good[k] = False
    S = np.swapaxes(np.linalg.inv(root), 1, 2) / unit[:, :, None]
    return S, good


class AtTheEnd(NamedTuple):
    r"""Gamma frailties of clusters with one event at most, each at the very
    end of its cluster's watch, as the slope ``b`` runs off with the variance.

    With :math:`\theta = \kappa b` the end :math:`v_g` of a cluster tends to a
    shifted exponential law: an event adds :math:`-\log\kappa - s_g / \kappa`
    and a cluster without one :math:`-(s_g)_+ / \kappa`, with
    :math:`s_g = v_g + x_g \cdot \eta`, not below 0 at an event. Let ``m`` be
    the events, ``T`` the least of :math:`\sum (s_g)_+` over :math:`\eta`, and
    ``I`` the windows of a cluster that end last. The best of that limit is

    .. math::
        B = -m \log(T / m) - m - \sum_{events} \log I_g .

    For a variance of ``G`` or more the log-likelihood is at most
    :meth:`beyond`, which falls to ``B``; and from :meth:`from_where` on it is
    below ``B``. So there is a maximum if and only if some point reaches ``B``.
    """

    m: float
    G: int
    #: No more than ``T`` is, so that ``limit`` is no lower than ``B``: for a
    #: ceiling, and to say that a point is above ``B``
    T: float
    #: The shortest of the windows that end last
    width: float
    #: The sum of ``log I`` over the events, and the largest
    tied: float
    most_tied: float
    #: How much more than this ``T`` it can be, by rounding
    room: float

    @property
    def limit(self) -> float:
        m = self.m
        return float(-m * np.log(self.T / m) - m - self.tied)

    def _steepest(self, theta: float) -> "tuple[float, float]":
        """The slope at which the bound without its last term is highest, and
        that highest value. It is concave in the slope."""
        m, w = self.m, self.width

        def value(b: float) -> float:
            short = -np.expm1(-b * w)
            return float(m * np.log(b / (theta * short)) - b * self.T / theta)

        if not np.isfinite(w):
            b = m * theta / self.T
            return b, value(b)
        fall = self.T / (m * theta)
        if fall >= 0.5 * w:
            return 0.0, float(-m * np.log(theta * w))
        low, high = 0.0, 1.0 / fall
        for _ in range(200):
            b = 0.5 * (low + high)
            x = b * w
            rises = 1.0 / b - (w / np.expm1(x) if x < 700 else 0.0) > fall
            low, high = (b, high) if rises else (low, b)
        return high, value(high)

    def beyond(self, theta: float) -> float:
        """A ceiling on the log-likelihood at every variance from ``theta``
        on; infinite below ``G``."""
        if not theta >= self.G:
            return np.inf
        extra = self.G * self.most_tied / theta
        return self._steepest(theta)[1] - self.tied + extra

    def with_more(self) -> "AtTheEnd":
        """The same with a ``T`` that is no less than it is, and so a
        ``limit`` no higher than ``B``: to say that no point reaches ``B``."""
        return self._replace(T=self.T + self.room, room=0.0)

    def from_where(self) -> "float | None":
        """A variance from which on the log-likelihood is below ``B``, by the
        theorem with ``T`` in the place of what it is."""
        for theta in 2.0 * self.G * 2.0 ** np.arange(12):
            b, value = self._steepest(theta)
            p = self.m / theta
            under = -p * np.log(p) - (1.0 - p) * np.log1p(-p)
            over = value - self.tied - self.limit
            over += self.G * self.most_tied / theta
            flat = -self.m * np.log(theta * self.width) - self.tied
            if (
                b * self.width >= np.log(2.0)
                and flat < self.limit
                and over < 0.5 * under
            ):
                return float(theta)
        return None


def at_the_end(h: Any) -> "AtTheEnd | None":
    """:class:`AtTheEnd` of ``h``; ``None`` where a cluster has two events or
    covariates that change within it, or an event is before the end."""
    if not getattr(h, "at_end", False) or h.rises is not None:
        return None
    w, first = h.windows, h.first
    if h.most > 1 or len(h.slopes) != 1 or h.slopes[0] < 0:
        return None
    if np.any(w.X != w.X[first[h.of]]):
        return None
    v = np.maximum.reduceat(w.high, first)
    last = w.high == v[h.of]
    ties = np.log(np.add.reduceat(last.astype(float), first))
    event, X = h.n > 0, w.X[first]
    X = X[:, np.any(X != 0, axis=0)]
    size = max(1.0, float(np.abs(v).max())) * h.G
    T: "float | None"
    if X.shape[1] == 1 and np.all(X == X[0]):
        # No covariates: from the first of the ends with an event
        T, room = float(np.clip(v - v[event].min(), 0.0, None).sum()), 1e-13
    else:
        T, room = _least_sum(v, X, event), 1e-9
    room *= size
    if T is None or not T > 2.0 * room:
        return None
    return AtTheEnd(
        float(h.n.sum()),
        h.G,
        T - room,
        float((w.high - w.low)[last].min()),
        float(ties[event].sum()),
        float(ties.max()),
        2.0 * room,
    )


def _least_sum(v: NDArray, X: NDArray, event: NDArray) -> "float | None":
    """The least of the sum of the parts above 0 of ``v + X eta``, where that
    is not below 0 at an ``event``."""
    # The least of the sum, as its dual: a weight to each cluster, of at most
    # 1, and not below 0 without an event
    found = linprog(
        -v,
        A_eq=X.T,
        b_eq=np.zeros(X.shape[1]),
        bounds=[(None if e else 0.0, 1.0) for e in event],
        method="highs",
    )
    return float(-found.fun) if found.success else None


class Family:
    """The terms of a frailty's law, by the clusters (columns) at several
    points (rows)."""

    #: The position in ``phi`` of a coordinate that is held on one side of
    #: 0, for a ceiling on the log-likelihood over that side alone, and
    #: whether that is the side at or above 0.
    below: "int | None" = None
    above_0: bool = False
    #: The most ceilings to take before the proof is given up.
    most: int = _MOST
    #: What the slopes are off by at most, in standard errors.
    right: float = _SLOPES_RIGHT

    def __init__(self, histories: Any, edges: "tuple[int, ...]" = ()) -> None:
        self.h, self.edges = histories, edges

    # -- what a law gives ---------------------------------------------------
    def psi(self, A: NDArray, theta: NDArray) -> NDArray:
        """``log E[u^n exp(-u A)]``; ``theta`` is a column."""
        raise NotImplementedError

    def moments(self, A: NDArray, theta: NDArray) -> "tuple[NDArray, NDArray]":
        """The mean and the variance of ``u`` given the data: minus the
        derivative of ``psi`` in ``A``, and its second."""
        raise NotImplementedError

    def kept(self, A: NDArray, theta: NDArray) -> NDArray:
        """What a ceiling keeps of a point for the other variances (a row
        of numbers), averaged over its planes."""
        raise NotImplementedError

    def above(self, c: Ceilings, at: NDArray) -> NDArray:
        """The most that each of the ceilings is above its own value and
        ``short`` between neighbours of its row of ``at`` (variances in
        order, from low to high)."""
        raise NotImplementedError

    def least(self, A: NDArray, at: NDArray) -> NDArray:
        """The least that the sum of ``psi`` can be at the ``A`` of one point
        (a row), between neighbours of ``at``."""
        raise NotImplementedError

    def bend(self, c: Ceilings) -> NDArray:
        """The second derivative of each ceiling in the variance, where it
        was taken: how far apart they can be."""
        raise NotImplementedError

    def runs_off(self, phi: NDArray) -> "float | None":
        """The number to add to :meth:`far` for a ceiling on the
        log-likelihood; ``None`` where there is none."""
        raise NotImplementedError

    def far(self, theta: NDArray) -> NDArray:
        """A function that falls without end."""
        raise NotImplementedError

    def furthest(self, here: Ceilings, start: float) -> "float | None":
        """A variance from which on the log-likelihood is below ``start``,
        its value at the fit, where ``here`` was taken; ``None`` where there
        is none."""
        off = self.runs_off(here.phi[0])
        if off is None:
            return None
        return _falls_to(self, start - off, max(float(here.theta[0]), 1e-3))

    def runs_to(self) -> float:
        """What the log-likelihood can rise to as the coordinates and the
        variance run off together, where :meth:`furthest` knows no end: a
        point no higher than that may be on the way there. Infinite where it
        is not known."""
        return np.inf

    def scale(self, value: float) -> float:
        """The size of what is added up in a ceiling, the log-likelihood
        being ``value``."""
        n = self.h.n
        return abs(value) + float(np.sum(n * (1.0 + np.log1p(n)))) + self.h.G

    # -- the ceilings -------------------------------------------------------
    # (the points are those that ``h.at`` gives, its own)
    # (``of`` is the variance and, for one side alone, the slope taken off
    # the coordinate ``below``: two columns)
    def value(self, points: Any, of: NDArray) -> NDArray:
        out = self.h.events(points.phi)
        out = out + self.psi(points.A, of[:, :1]).sum(axis=1)
        if of.shape[1] > 1:
            out = out - of[:, 1] * points.phi[:, self.below]
        return np.where(np.isfinite(out), out, -np.inf)

    def slope(self, points: Points, u: NDArray, of: NDArray) -> NDArray:
        out = self.h.events_slope(points.phi)
        out = out - np.einsum("kg,kgi->ki", u, points.B)
        if of.shape[1] > 1:
            out[:, self.below] -= of[:, 1]
        return np.asarray(out)

    def slopes(self, points: Any, of: NDArray) -> "tuple":
        """The gradient in ``phi`` and minus the second derivative."""
        u, spread = self.moments(points.A, of[:, :1])
        B = points.B
        minus = self.h.second(points, u) - np.einsum(
            "kgi,kg,kgj->kij", B, spread, B
        )
        minus = minus + self.h.events_curve(points.phi)
        return self.slope(points, u, of), minus

    def ceilings(self, phi: NDArray, theta: NDArray) -> "Ceilings | None":
        """The ceilings at each of ``theta``, from the rows of ``phi`` near
        the best; ``None`` if one of them has none."""
        out = []
        step = max(1, self.h.rows // (phi.shape[1] + 1))
        for at in range(0, theta.size, step):
            rows = slice(at, at + step)
            some = self._some(phi[rows], theta[rows, None])
            if some is None:
                return None
            out.append(some)
        return Ceilings(*(np.concatenate(part) for part in zip(*out)))

    def _some(self, phi: NDArray, of: NDArray) -> "Ceilings | None":
        if self.below is not None:
            # The best at 0 of the coordinate, and the slope off it, where it
            # rises to the other side: on this one the log-likelihood is no
            # higher with that slope taken off
            keep = np.delete(np.arange(phi.shape[1]), self.below)
            level = best_points(self.h, self.value, self.slopes, phi, of, keep)
            if level is None:
                return None
            phi = level[0]
            points = self.h.at(phi)
            u, _ = self.moments(points.A, of)
            off = self.slope(points, u, of)[:, self.below]
            off = np.where((off < 0) == self.above_0, off, 0.0)
            of = np.column_stack([of, off])
        found = best_points(self.h, self.value, self.slopes, phi, of)
        if found is None:
            return None
        phi, value, g, S = found

        def slope(near: NDArray, of: NDArray) -> "tuple[NDArray, NDArray]":
            points = self.h.at(near)
            u, _ = self.moments(points.A, of[:, :1])
            return (
                self.slope(points, u, of),
                self.kept(points.A, of[:, :1]),
            )

        planes = level_planes(slope, phi, of, g, S, self.right)
        if planes is None:
            return None
        return Ceilings(of[:, 0], phi, value, *planes)


def best_points(
    h: Any,
    value: Any,
    slopes: Any,
    phi: NDArray,
    theta: NDArray,
    keep: "NDArray | None" = None,
) -> "tuple[NDArray, NDArray, NDArray, NDArray] | None":
    """Newton's method for functions concave in ``phi``, one to each row,
    from the rows of ``phi``: the points, their values, slopes and roots of
    the inverses of minus their second derivatives. With ``keep`` those of
    the coordinates move, and the others are 0."""
    phi = phi.copy()
    if keep is None:
        keep = np.arange(phi.shape[1])
    else:
        phi[:, np.setdiff1d(np.arange(phi.shape[1]), keep)] = 0.0
    points = h.at(phi)
    at = value(points, theta)
    if not np.all(np.isfinite(at)):
        return None
    d = keep.size
    g, S = np.empty((len(phi), d)), np.empty((len(phi), d, d))
    todo = np.arange(len(phi))
    for _ in range(_NEWTON):
        slope, minus = slopes(points, theta[todo])
        slope, minus = slope[:, keep], minus[:, keep][:, :, keep]
        root, good = _roots(minus)
        if not good.all() or not np.all(np.isfinite(slope)):
            return None
        step = np.einsum("kij,ki->kj", root, slope)
        rise = np.sum(step**2, axis=1)
        g[todo], S[todo] = slope, root
        more = rise >= _CLOSE
        if not more.any():
            return phi, at, g, S
        todo, rise = todo[more], rise[more]
        move = np.einsum("kij,kj->ki", root[more], step[more])
        level = 64.0 * np.finfo(float).eps * np.maximum(1.0, np.abs(at[todo]))
        t = np.ones(todo.size)
        for _ in range(40):
            new = phi[todo]
            new[:, keep] += t[:, None] * move
            points = h.at(new)
            there = value(points, theta[todo])
            risen = there >= at[todo] + 0.1 * t * rise - level
            if risen.all():
                break
            t = np.where(risen, t, 0.5 * t)
        else:
            return None
        phi[todo], at[todo] = new, there
    return None


def level_planes(
    slope: Any,
    phi: NDArray,
    theta: NDArray,
    g: NDArray,
    S: NDArray,
    right: float = _SLOPES_RIGHT,
) -> "tuple[NDArray, NDArray] | None":
    """:func:`surpyval.utils.maximum_proof.ceiling` at each row: the heights
    of the ceilings, and what ``slope`` gives beside each slope, averaged
    with the weights that level the planes.

    A height allows for slopes that are off by :data:`_SLOPES_OFF` of the
    points' distance, over the number of coordinates, as there. The average is
    with the weights that cancel the slopes as computed. Those that cancel the
    true ones differ from them by ``4 d`` times the error of the slopes, over
    the distance, at most; and the height has what that can move the average
    by, for slopes that are off by ``right`` standard errors at most, times
    :func:`_stretch`."""
    K, d = phi.shape
    corners = simplex_corners(d)
    g = np.einsum("kij,ki->kj", S, g)
    if not np.all(np.sum(g**2, axis=1) <= PROVEN_WITHIN):
        return None
    height, mixed = np.empty(K), None
    todo = np.arange(K)
    for size in SIZES:
        at = g[todo][:, None, :] + size * corners
        near = phi[todo][:, None, :] + np.einsum("kij,kcj->kci", S[todo], at)
        G, beside = slope(
            near.reshape(-1, d), np.repeat(theta[todo], d + 1, axis=0)
        )
        G = np.einsum("kij,kci->kcj", S[todo], G.reshape(near.shape))
        M = G / size
        off = np.linalg.norm(M + corners, axis=2).max(axis=1)
        good = off < SLOPES_AGREE / d
        if good.any():
            done = todo[good]
            level = np.concatenate(
                [np.swapaxes(M[good], 1, 2), np.ones((done.size, 1, d + 1))],
                axis=1,
            )
            one = np.zeros((done.size, d + 1, 1))
            one[:, d] = 1.0
            w = np.linalg.solve(level, one)[:, :, 0]
            apart = np.linalg.norm(G[good] - g[done][:, None, :], axis=2)
            apart += 2.0 * _SLOPES_OFF / d * size
            top = np.max(apart * np.linalg.norm(at[good], axis=2), axis=1)
            beside = beside.reshape(todo.size, d + 1, -1)[good]
            if mixed is None:
                mixed = np.empty((K, beside.shape[2]))
            mean = np.einsum("kc,kcj->kj", w, beside)
            spread = np.abs(beside - mean[:, None, :]).max(axis=1).sum(axis=1)
            far = _stretch(theta[done].reshape(done.size, -1)[:, 0])
            top += 4.0 * d * right / size * far * spread
            fine = w.min(axis=1) > 0
            height[done[fine]] = top[fine]
            mixed[done[fine]] = mean[fine]
            good[good] = fine
        todo = todo[~good]
        if not todo.size:
            assert mixed is not None
            return height, mixed
    return None


# ---------------------------------------------------------------------------
# The gamma frailty
# ---------------------------------------------------------------------------
def _f(x: NDArray) -> NDArray:
    """``(x - log(1 + x)) / x**2``, for ``x`` above -1."""
    near = np.abs(x) < 1e-2
    far = np.where(near, 1.0, x)
    out = (far - np.log1p(far)) / far**2
    if near.any():
        small = x[near]
        series = np.zeros(small.shape)
        for j in range(9, 1, -1):
            series = 1.0 / j - small * series
        out[near] = series
    return np.asarray(out)


def highest_between(
    grid: NDArray, value: NDArray, rising: NDArray, falling: NDArray
) -> NDArray:
    """The most that a function can be between neighbours along the last
    axis of ``grid``, from its values and the parts of its derivative that
    rise and that fall."""
    width = np.diff(grid)
    low = rising[..., :-1] + falling[..., 1:]
    high = rising[..., 1:] + falling[..., :-1]
    left, right = value[..., :-1], value[..., 1:]
    # The line up from the left end meets the one down to the right end
    across = np.clip(
        (right - left - low * width) / np.where(high > low, high - low, 1.0),
        0.0,
        width,
    )
    ends = np.maximum(left, right)
    between = np.maximum(left + high * across, ends)
    out = np.where((low >= 0) | (high <= 0), ends, between)
    return np.where(np.isfinite(out), out, np.inf)


class Gamma(Family):
    """A gamma frailty of mean 1 and variance ``theta``."""

    def _steps(self, values: NDArray) -> NDArray:
        """The sums of ``values``, by ``k`` along the last axis, over those
        below each cluster's ``n``."""
        zero = np.zeros((*values.shape[:-1], 1))
        table = np.concatenate([zero, np.cumsum(values, axis=-1)], axis=-1)
        return np.asarray(table[..., self.h.whole])

    def psi(self, A: NDArray, theta: NDArray) -> NDArray:
        n = self.h.n
        tail = np.log1p(theta * A)
        over = np.where(theta > 0, tail / np.where(theta > 0, theta, 1.0), A)
        return self._steps(np.log1p(theta * self.h.k)) - n * tail - over

    def moments(self, A: NDArray, theta: NDArray) -> "tuple[NDArray, NDArray]":
        u = (1.0 + theta * self.h.n) / (1.0 + theta * A)
        return u, theta * u / (1.0 + theta * A)

    def kept(self, A: NDArray, theta: NDArray) -> NDArray:
        # (it is below n + 1 / theta, past which there is no ceiling: with
        # an ``A`` so large that rounding takes it there, by a hair)
        edge = self.h.n + 1.0 / np.where(theta > 0, theta, 1e-300)
        return np.minimum(
            A * self.moments(A, theta)[0],
            edge * (1.0 - 64.0 * np.finfo(float).eps),
        )

    def _highest(
        self, m: NDArray, at: NDArray
    ) -> "tuple[NDArray, NDArray, NDArray]":
        """The sum of ``J`` over the clusters, less its ``m log m``, for the
        rows of ``m`` at the variances in those of ``at``, and the parts of
        its derivative that rise and that fall."""
        t, n = at[..., None], self.h.n
        d = (n - m)[:, None, :]
        at_k = 1.0 + t * self.h.k

        def far(c: NDArray) -> NDArray:
            over = 1.0 / np.where(t > 0, t, 1.0)
            return np.where(t > 0, (c + over) * np.log1p(c * t), c)

        total = self._steps(np.log(at_k)) - far(n) + far(d)
        curved = d**2 * _f(d * t)
        rising = np.where(d <= 0, curved, 0.0) - self._steps(
            _f(t / at_k) / at_k**2
        )
        return (
            total.sum(axis=-1),
            rising.sum(axis=-1),
            np.where(d > 0, curved, 0.0).sum(axis=-1),
        )

    def above(self, c: Ceilings, at: NDArray) -> NDArray:
        out = []
        step = max(1, _AT_ONCE // (at.shape[1] * (self.h.G + self.h.k.size)))
        for a in range(0, len(at), step):
            rows = slice(a, a + step)
            grid = np.column_stack([c.theta[rows], at[rows]])
            total, rising, falling = self._highest(c.mixed[rows], grid)
            out.append(
                highest_between(
                    at[rows],
                    total[:, 1:] - total[:, :1],
                    rising[:, 1:],
                    falling[:, 1:],
                )
            )
        return np.concatenate(out)

    def least(self, A: NDArray, at: NDArray) -> NDArray:
        # The derivative in the variance: three sums, of which the second
        # rises and the others fall
        t, n, k = at[:, None], self.h.n, self.h.k
        z = t * A
        near = z < 1e-3
        y = np.where(near, 1.0, z)
        whole = (np.log1p(y) - y / (1.0 + y)) / y**2
        tail = np.where(
            near, 0.5 - 2.0 * z / 3.0 + 0.75 * z**2 - 0.8 * z**3, whole
        )
        falling = self._steps(k / (1.0 + t * k)) + A**2 * tail
        value = self.psi(np.broadcast_to(A, (at.size, A.shape[-1])), t)
        return -highest_between(
            at,
            -value.sum(axis=1),
            -falling.sum(axis=1),
            (n * A / (1.0 + z)).sum(axis=1),
        )

    def bend(self, c: Ceilings) -> NDArray:
        t, n = c.theta[:, None], self.h.n
        d = n - c.mixed

        def third(e: NDArray) -> NDArray:
            x = e * t
            near = np.abs(x) < 1e-3
            y = np.where(near, 1.0, x)
            whole = (1.0 / (1.0 + y) - 2.0 * _f(y)) / y
            return e**3 * np.where(near, -1.0 / 3.0 + x / 2.0, whole)

        k = self.h.k
        steps = self._steps((k / (1.0 + t * k)) ** 2)
        return np.sum(third(d) - third(n[None]) - steps, axis=1)

    def runs_off(self, phi: NDArray) -> "float | None":
        n = self.h.n[self.h.n > 0]
        best = own_rates_ceiling(self.h, phi)
        return None if best is None else best + float(n @ np.log(n))

    def far(self, theta: NDArray) -> NDArray:
        return self._highest(self.h.n[None], theta[None])[0][0]

    def furthest(self, here: Ceilings, start: float) -> "float | None":
        if not getattr(self.h, "at_end", False):
            return super().furthest(here, start)
        end = at_the_end(self.h)
        if end is None or not start > end.limit:
            return None
        grid = end.G * 1.5 ** np.arange(40)
        fine = [t for t in grid if end.beyond(t) < start]
        return float(fine[0]) if fine else None

    def runs_to(self) -> float:
        end = at_the_end(self.h)
        return np.inf if end is None else end.limit


def own_rates_ceiling(h: Histories, phi: NDArray) -> "float | None":
    """A ceiling on ``S phi - sum n log A(phi)``, the likelihood with a rate
    for each cluster; ``None`` where there is none."""
    own = h.own_rates()
    if own is None:
        return None
    U, n = own, h.n
    some = n > 0

    def value(points: Points, _: NDArray) -> NDArray:
        out = h.events(points.phi) - np.log(points.A[:, some]) @ n[some]
        return np.where(np.isfinite(out), out, -np.inf)

    def slopes(points: Points, _: NDArray) -> "tuple[NDArray, NDArray]":
        A = np.where(some, points.A, 1.0)
        share, B = n / A, points.B
        minus = h.second(points, share) - np.einsum(
            "kgi,kg,kgj->kij", B, share / A, B
        )
        slope = h.events_slope(points.phi) - np.einsum("kg,kgi->ki", share, B)
        return slope, minus + h.events_curve(points.phi)

    if not U.shape[1]:
        return float(value(h.at(phi[None]), phi)[0])

    class Within:
        """``h`` at ``phi + U s``."""

        @staticmethod
        def at(s: NDArray) -> Points:
            return h.at(phi + s @ U.T)

    def within(points: Points, zero: NDArray) -> "tuple[NDArray, NDArray]":
        slope, minus = slopes(points, zero)
        return slope @ U, U.T @ minus @ U

    zero = np.zeros((1, 1))
    found = best_points(Within, value, within, np.zeros((1, U.shape[1])), zero)
    if found is None:
        return None
    s, best, g, S = found
    planes = level_planes(
        lambda near, _: (
            slopes(Within.at(near), zero)[0] @ U,
            np.zeros((len(near), 0)),
        ),
        s,
        zero,
        g,
        S,
    )
    return None if planes is None else float(best[0] + planes[0][0])


# ---------------------------------------------------------------------------
# The log-normal and the inverse Gaussian frailties
# ---------------------------------------------------------------------------
class _Concave(Family):
    """A frailty whose ``psi + log(theta) / 2`` is concave in ``log A`` and
    ``theta`` together. A ceiling keeps, beside each cluster's ``m``, its
    slope in the variance with that logarithm added."""

    _seen: Any = None

    def terms(
        self, A: NDArray, theta: NDArray
    ) -> "tuple[NDArray, NDArray, NDArray, NDArray]":
        """``psi``, the mean and the variance of ``u`` given the data, and
        the derivative of ``psi`` in the variance, above a variance of 0."""
        raise NotImplementedError

    def from_zero(self, m: NDArray, at: NDArray) -> NDArray:
        """How far the ceiling taken at 0 is above its value there, between
        neighbours of ``at``."""
        raise NotImplementedError

    def _terms(self, A: NDArray, theta: NDArray) -> "tuple[NDArray, ...]":
        if (
            self._seen is not None
            and self._seen[0] is A
            and np.array_equal(self._seen[1], theta)
        ):
            return self._seen[2]
        some = theta[:, 0] > 0
        if some.all():
            out = self.terms(A, theta)
        else:
            u = np.ones(A.shape)
            out = (-A, u, np.zeros(A.shape), np.zeros(A.shape))
            if some.any():
                for part, value in zip(out, self.terms(A[some], theta[some])):
                    part[some] = value
        self._seen = (A, theta.copy(), out)
        return out

    def psi(self, A: NDArray, theta: NDArray) -> NDArray:
        return self._terms(A, theta)[0]

    def moments(self, A: NDArray, theta: NDArray) -> "tuple[NDArray, NDArray]":
        _, u, spread, _ = self._terms(A, theta)
        return u, spread

    def kept(self, A: NDArray, theta: NDArray) -> NDArray:
        _, u, _, slope = self._terms(A, theta)
        half = 0.5 / np.where(theta > 0, theta, np.inf)
        return np.column_stack([np.sum(slope + half, axis=1), A * u])

    def above(self, c: Ceilings, at: NDArray) -> NDArray:
        t = c.theta[:, None]
        # (rising, from any point on, or falling and then rising: highest at
        # an end)
        with np.errstate(divide="ignore", invalid="ignore"):
            ends = c.mixed[:, :1] * (at - t) - 0.5 * self.h.G * np.log(at / t)
        out = np.maximum(ends[:, :-1], ends[:, 1:])
        far = np.abs(at - t).max(axis=1) > _stretch(c.theta)
        out[far] = np.inf
        for k in np.flatnonzero(c.theta == 0):
            out[k] = self.from_zero(c.mixed[k, 1:], at[k])
        return np.where(np.isnan(out), np.inf, out)

    def under(self, A: NDArray, theta: float) -> float:
        """The least that the sum of ``psi`` can be at ``A`` for a variance
        of up to ``theta``, by Jensen's inequality."""
        raise NotImplementedError

    def least(self, A: NDArray, at: NDArray) -> NDArray:
        # Concave with half the log of the variance added for each cluster:
        # above its chord there
        half = 0.5 * self.h.G
        some = at > 0
        value = np.full(at.size, np.nan)
        wide = np.broadcast_to(A, (int(some.sum()), A.shape[-1]))
        value[some] = self.terms(wide, at[some, None])[0].sum(axis=1)
        whole = value + half * np.log(np.where(some, at, 1.0))
        left, right = at[:-1], at[1:]
        pace = np.diff(whole) / (right - left)
        # (the chord less the log is lowest where their slopes are the same)
        low = np.clip(
            half / np.where(pace > 0, pace, 1e-300),
            np.where(left > 0, left, right),
            right,
        )
        out = whole[:-1] + pace * (low - left) - half * np.log(low)
        for k in np.flatnonzero(left <= 0):
            out[k] = self.under(A, float(right[k]))
        return out

    def bend(self, c: Ceilings) -> NDArray:
        with np.errstate(divide="ignore"):
            zero = 0.5 * np.sum(c.mixed[:, 1:] ** 2, axis=1)
            return np.where(c.theta > 0, 0.5 * self.h.G / c.theta**2, zero)


class LogNormal(_Concave):
    """A frailty whose log is Normal, of mean 0 and variance ``theta``."""

    right = 10.0 * _SLOPES_RIGHT
    #: How far the integrand has fallen, in nats, at the ends of the rule.
    _DROP = 40.0
    #: The rule's step: a part of the integrand's width at its peak, for one
    #: like a Normal density, and at most this, for a fall like exp(-e^w).
    #: Its error is then below 1e-12, by the integrand's size off the real
    #: line (Trefethen and Weideman 2014).
    _WIDTHS, _STEP = 0.6, 0.25
    _NODES = tuple(2**k + 1 for k in range(5, 15))

    def terms(
        self, A: NDArray, theta: NDArray
    ) -> "tuple[NDArray, NDArray, NDArray, NDArray]":
        n, A_, t = (
            part.ravel() for part in np.broadcast_arrays(self.h.n, A, theta)
        )
        # The peak of n w - A e^w - w^2 / (2 t): from where it still rises,
        # or falls by a rate that Newton's method is quick on
        w = np.minimum(n * t, np.log((n + 1.0) / np.maximum(A_, 1e-300)))
        w = np.where(A_ * t > 1.0, w, np.minimum(w, 0.0))
        for _ in range(200):
            rate = A_ * np.exp(w)
            step = np.clip((n - rate - w / t) / (rate + 1.0 / t), -2.0, 2.0)
            w = w + step
            if np.all(np.abs(step) <= 1e-9 * (1.0 + np.abs(w))):
                break
        rate = A_ * np.exp(w)
        ends = []
        for sign in (-1.0, 1.0):
            # Newton's method from outside, for a fall that is convex
            out = np.sqrt(2.0 * self._DROP * t)
            if sign > 0:
                # (at the second, rate e^v / 2 is above _DROP, and 1 + v is
                # below e^v / 2)
                other = np.log1p(2.0 * self._DROP / rate) + 2.0
                out = np.minimum(out, other)
            for _ in range(200):
                v = sign * out
                fall = rate * (np.expm1(v) - v) + v**2 / (2.0 * t)
                pace = sign * rate * np.expm1(v) + out / t
                move = (fall - self._DROP) / pace
                out = out - move
                if np.all(np.abs(move) <= 1e-2 * out):
                    break
            ends.append(sign * out)
        left, right = ends
        step = np.minimum(self._WIDTHS / np.sqrt(rate + 1.0 / t), self._STEP)
        wanted = (right - left) / step + 1.0
        found = np.full((4, w.size), np.nan)
        for less, nodes in zip((0, *self._NODES), self._NODES):
            here = np.flatnonzero((wanted > less) & (wanted <= nodes))
            for at in range(0, here.size, _AT_ONCE // nodes):
                some = here[at : at + _AT_ONCE // nodes]
                found[:, some] = self._integral(
                    rate[some], t[some], left[some], right[some], nodes
                )
        log_total, one, two = found[0], found[1], found[2]
        psi = (
            n * w
            - rate
            - w**2 / (2.0 * t)
            + log_total
            - 0.5 * np.log(2.0 * np.pi * t)
        )
        # (the moments of u A, and of u)
        x, spread = rate * one, rate**2 * two
        slope = 0.5 * ((n - x) ** 2 - x + spread)
        u = np.exp(w)
        psi, one, two, slope = (
            part.reshape(A.shape) for part in (psi, u * one, u**2 * two, slope)
        )
        return psi, one, two, slope

    @staticmethod
    def _integral(
        rate: NDArray, t: NDArray, left: NDArray, right: NDArray, nodes: int
    ) -> NDArray:
        """The log of the integral, over its peak, and the mean and the
        variance of ``e^v`` for ``v`` from the peak."""
        width = right - left
        v = left[:, None] + width[:, None] * np.linspace(0.0, 1.0, nodes)
        grown = np.exp(v)
        p = np.exp(
            -rate[:, None] * (grown - 1.0 - v) - v**2 / (2.0 * t[:, None])
        )
        total = p.sum(axis=1)
        one = np.einsum("ij,ij->i", p, grown) / total
        off = grown - one[:, None]
        two = np.einsum("ij,ij,ij->i", p, off, off) / total
        whole = np.log(total * width / (nodes - 1))
        return np.stack([whole, one, two, np.zeros(one.size)])

    def from_zero(self, m: NDArray, at: NDArray) -> NDArray:
        t, d = at[:, None], self.h.n - m
        by = np.where(m > 0, m, 1.0)
        fallen = np.log1p(t * m)
        first = 0.5 * np.sum(d**2 * t - fallen, axis=1)
        share = np.minimum(t, 0.25 / by)
        extra = np.minimum(
            0.5 * m * t**2 - t + fallen / by, 0.25 * (t - fallen / by)
        )
        extra = np.where(m > 0, extra / (1.0 - share), 0.0)
        extra = np.where(share < 1.0, extra, np.where(m > 0, np.inf, 0.0))
        more = 0.5 * np.sum(np.maximum(extra, 0.0), axis=1)
        return np.maximum(first[:-1], first[1:]) + more[1:]

    def under(self, A: NDArray, theta: float) -> float:
        # (the mean of n w is 0, that of e^w is e^(theta / 2))
        return -float(np.sum(A)) * float(np.exp(0.5 * theta))

    def runs_off(self, phi: NDArray) -> "float | None":
        n = self.h.n[self.h.n > 0]
        best = own_rates_ceiling(self.h, phi)
        return None if best is None else best + float(np.sum(gammaln(n)))

    def far(self, theta: NDArray) -> NDArray:
        some = np.count_nonzero(self.h.n)
        return -0.5 * some * np.log(2.0 * np.pi * theta)


class _Stable(Family):
    """What the inverse Gaussian frailty tends to as its variance runs off,
    ``A`` times that variance held: the positive stable law of index 1/2, of
    Laplace transform ``exp(-sqrt(2 A))``. Its scale is part of ``A``."""

    @staticmethod
    def chain(
        n: NDArray, k: NDArray, A: NDArray, first: NDArray
    ) -> "tuple[NDArray, NDArray, NDArray]":
        """From the mean ``first`` of ``u`` given no event, the mean and the
        variance given ``n``, and the log of the product of the means given
        0 to ``n - 1``: ``E[u^2]`` given ``j`` events is the mean given ``j``
        times that given ``j + 1``, and the density's derivative gives it
        from the mean. ``k`` is ``1 / theta`` in the density ``u^(-3/2)
        exp(-A u - k (u + 1 / u) / 2)``, and ``A`` has the ``k u / 2``."""
        mean = np.broadcast_to(first, A.shape).copy()
        logs = np.zeros(A.shape)
        most = int(n.max(initial=0.0))
        for j in range(most):
            more = np.flatnonzero(n > j)
            r = mean[:, more]
            logs[:, more] += np.log(r)
            mean[:, more] = ((j + 0.5) * r + 0.5 * k) / (A[:, more] * r)
        after = ((n + 0.5) * mean + 0.5 * k) / (A * mean)
        return mean, mean * (after - mean), logs

    def _chain(self, A: NDArray) -> "tuple[NDArray, NDArray, NDArray]":
        one = np.ones((len(A), 1))
        return self.chain(self.h.n, one, A, 1.0 / np.sqrt(2.0 * A))

    def psi(self, A: NDArray, theta: NDArray) -> NDArray:
        return self._chain(A)[2] - np.sqrt(2.0 * A)

    def moments(self, A: NDArray, theta: NDArray) -> "tuple[NDArray, NDArray]":
        mean, spread, _ = self._chain(A)
        return mean, spread

    def kept(self, A: NDArray, theta: NDArray) -> NDArray:
        return np.zeros((len(A), 0))


class InverseGaussian(_Concave):
    """An inverse Gaussian frailty of mean 1 and variance ``theta``."""

    def terms(
        self, A: NDArray, theta: NDArray
    ) -> "tuple[NDArray, NDArray, NDArray, NDArray]":
        n, k = self.h.n, 1.0 / theta
        root = np.sqrt(1.0 + 2.0 * theta * A)
        mean, spread, logs = _Stable.chain(n, k, A + 0.5 * k, 1.0 / root)
        psi = logs - 2.0 * A / (1.0 + root)
        slope = k**2 * (mean - 1.0) - k * (n - A * mean)
        return psi, mean, spread, slope

    def from_zero(self, m: NDArray, at: NDArray) -> NDArray:
        fine = np.unique(np.r_[np.linspace(0.0, at[-1], 25), at])
        s0, s1, n = fine[:-1, None], fine[1:, None], self.h.n
        pairs = 0.5 * n * (n - 1.0)
        # Where the best B is, for the variances from s0 to s1
        low, high = np.zeros((s0.size, m.size)), 2.0 * m
        for _ in range(6):
            x0, x1 = s0 * low, s1 * high
            y0, y1 = 0.5 * x0, 0.5 * x1
            least = np.minimum(x0 / (1.0 + x0) ** 2, x1 / (1.0 + x1) ** 2)
            up = m + m * y1 / (1.0 + y1) - n * x0 / (1.0 + x0)
            down = m + m * y0 / (1.0 + y0) - n * x1 / (1.0 + x1)
            up = up - pairs * s0 * least
            down = down - pairs * s1 * x1 / (1.0 + x0) ** 2
            low, high = np.maximum(low, down), np.minimum(high, up)
        slope = (
            0.5 * m * high / (1.0 + 0.5 * s0 * high)
            - n * low / (1.0 + s1 * low)
            + pairs / (1.0 + s0 * low) ** 2
        ).sum(axis=1)
        height = np.r_[0.0, np.cumsum(slope * np.diff(fine))]
        place = np.searchsorted(fine, at)
        return np.array(
            [height[a : b + 1].max() for a, b in zip(place, place[1:])]
        )

    def under(self, A: NDArray, theta: float) -> float:
        # (log u >= 1 - 1 / u, whose mean is minus the variance)
        return -float(np.sum(A)) - theta * float(np.sum(self.h.n))

    def runs_off(self, phi: NDArray) -> "float | None":
        limit = _Stable(self.h)
        limit.below, limit.above_0 = self.below, self.above_0
        found = limit.ceilings(phi[None], np.ones(1))
        return (
            None if found is None else float(found.value[0] + found.short[0])
        )

    def far(self, theta: NDArray) -> NDArray:
        return self.h.G / theta

    def runs_to(self) -> float:
        # (there is a maximum wherever no direction has none)
        return -np.inf


# ---------------------------------------------------------------------------
# The proof
# ---------------------------------------------------------------------------
class Verdict(NamedTuple):
    """What :func:`prove` found."""

    #: The most that the log-likelihood is anywhere above the fit's, or
    #: ``None`` where that is not proven.
    gap: "float | None"
    #: Coordinates and a variance (both, of a nested frailty) that are
    #: better than the fit's, by more than :data:`PROVEN_WITHIN`,
    #: where they turned up.
    better: "tuple[NDArray, Any] | None"
    #: Why there is no proof.
    why: str = ""
    #: How many ceilings it took.
    tried: int = 0
    #: Whether these data are proven to have a maximum, so that a search from
    #: ``better`` does not run off. Where it is not, a fit may only be moved
    #: there if it is then proven itself.
    exists: bool = False


def prove(family: Family, phi: NDArray, theta: float) -> Verdict:
    """Whether the log-likelihood of ``family`` is nowhere more than
    :data:`PROVEN_WITHIN` above its value at ``(phi, theta)``."""
    with np.errstate(all="ignore"):
        return _prove(family, np.asarray(phi, dtype=float), float(theta))


def _reach(family: Family, zero: Ceilings, target: float) -> float:
    """How far the ceiling taken at a variance of 0 is below ``target``."""
    room = target - float(zero.value[0] + zero.short[0])
    if not room >= 0:
        return 0.0
    unit = 1.0 / max(1.0, family.h.most, float(np.max(zero.mixed)))
    grid = np.r_[0.0, unit * 1.3 ** np.arange(-60.0, 24.0)]
    fine = family.above(zero, grid[None])[0] <= room
    return float(grid[fine.size if fine.all() else int(np.argmin(fine))])


def _knots(
    theta: float, bend: float, curve: float, begin: float, end: float
) -> NDArray:
    """Where to take the first ceilings, from ``begin`` to ``end``: a ceiling
    rises by ``bend / 2`` times the square of the distance from where it is
    taken, and the best log-likelihood falls by ``curve / 2`` times the
    square of that from ``theta``. So they can be further apart the further
    out they are, by a factor."""
    bend, curve = max(bend, 1e-300), max(curve, 1e-300)
    # (0.7 of what a parabola allows)
    share = min(0.7 * np.sqrt(curve / bend), 0.55)
    start = np.sqrt(1.6 * PROVEN_WITHIN / bend) * (1.0 + share)
    if theta == 0:
        start = begin
    factor = (1.0 + share) / (1.0 - share)

    def offsets(furthest: float) -> NDArray:
        if not 0 < start < furthest:
            return np.zeros(0)
        # (of too many, some: where they are too far apart more are taken)
        by = max(factor, float((furthest / start) ** (1.0 / _FIRST)))
        count = int(np.log(furthest / start) / np.log(by)) + 1
        out = start * by ** np.arange(min(count, _FIRST + 1))
        return out[out < 0.9 * furthest]

    down = theta - offsets(theta - begin)
    first = [begin] if 0 < begin < theta else []
    return np.unique(np.r_[first, down, theta + offsets(end - theta), end])


def _prove(family: Family, phi: NDArray, theta: float) -> Verdict:
    start = float(family.value(family.h.at(phi[None]), np.array([[theta]]))[0])
    lost = _ROUNDING * family.scale(start)
    if not lost <= 0.1 * PROVEN_WITHIN:
        return Verdict(None, None, "the rounding of so large a likelihood")
    target = start + PROVEN_WITHIN - lost
    at = np.array([0.0, theta])[0 if theta > 0 else 1 :]
    first = family.ceilings(np.tile(phi, (at.size, 1)), at)
    if first is None:
        return Verdict(None, None, "no ceiling at the fit's variance")
    here = first.taken(np.array([at.size - 1]))
    # From where on the variance is too large
    end = family.furthest(here, start)
    # With a best point at one variance (no direction leaves the likelihood
    # level or rising), an end to the variance or no way out with it, and no
    # edge, there is a maximum
    exists = not family.edges
    if end is None:
        # Is there a better one at some variance, even so? (Not where a search
        # that goes on from it may run off with it)
        reach = family.runs_to()
        if reach == np.inf:
            return Verdict(
                None, None, "no ceiling for a variance that runs off"
            )
        better = _higher(first, max(target, reach))
        if better is not None:
            return better._replace(exists=exists)
        few = np.geomspace(0.1, 100.0, 7)
        seen = family.ceilings(np.tile(here.phi, (few.size, 1)), few)
        better = None if seen is None else _higher(seen, max(target, reach))
        if better is not None:
            return better._replace(exists=exists)
        return Verdict(None, None, "no ceiling for a variance that runs off")
    better = _higher(first, target)
    if better is not None:
        return better._replace(exists=exists)
    begin = _reach(family, first.taken(np.array([0])), target)
    if theta > 0:
        end = max(end, 1.001 * theta)
        begin = min(begin, 0.999 * theta)
        # How the best log-likelihood falls, from its value a step away
        near = min(1e-2 * theta, 0.5 * (end - theta))
        aside = family.ceilings(here.phi, np.array([theta + near]))
        if aside is None:
            return Verdict(None, None, "no ceiling at a variance")
        drop = float(here.value[0] - aside.value[0])
        curve = 2.0 * max(drop, 1e-2 * PROVEN_WITHIN) / near**2
        bend = float(family.bend(here)[0])
    else:
        curve = bend = 1.0
        end = max(end, begin)
    knots = _knots(theta, bend, curve, begin, end)
    found = _cover(family, first, knots, theta, start, target)
    found = found._replace(exists=exists)
    if found.gap is None or not family.edges:
        return found
    # The coordinates ``edges`` have to be above 0 for a law of the family,
    # and nothing stops the log-likelihood there. Where that with one of
    # them at or below 0 is always lower than the fit's, the maximum has
    # them all above
    knots = np.geomspace(max(begin, 1e-6 * end), end, 8)
    level = start - 1e-9 * max(1.0, abs(start))
    for edge in family.edges:
        below = copy(family)
        below.below = edge
        side = below.ceilings(first.phi, first.theta)
        if side is None:
            return found._replace(gap=None, why="no ceiling at an edge")
        beyond = _cover(below, side, knots, theta, start, level)
        if beyond.gap is None:
            return found._replace(gap=None, why="as good at an edge")
        found = found._replace(tried=found.tried + beyond.tried)
    return found


def _cover(
    family: Family,
    taken: Ceilings,
    knots: NDArray,
    theta: float,
    start: float,
    target: float,
) -> Verdict:
    """Whether ceilings at the variances of those ``taken``, at the
    ``knots``, and at as many between them as it takes, are below
    ``target`` from the first of them to the last."""
    most = 0.0
    done: set = set()
    for _ in range(_ROUNDS):
        knots = np.setdiff1d(knots, taken.theta)
        if taken.theta.size + knots.size > family.most:
            break
        if knots.size:
            nearest = np.abs(knots[:, None] - taken.theta).argmin(axis=1)
            new = family.ceilings(taken.phi[nearest], knots)
            if new is None:
                return Verdict(
                    None, None, "no ceiling at a variance", taken.theta.size
                )
            taken = taken.joined(new)
        better = _higher(taken, target)
        if better is not None:
            return better
        left, right = taken.theta[:-1], taken.theta[1:]
        at = np.array(
            [k for k, ab in enumerate(zip(left, right)) if ab not in done],
            dtype=int,
        )
        # Both ceilings on the way from one variance to the next
        grid = left[at, None] + (right - left)[at, None] * _BETWEEN
        grid[:, -1] = right[at]
        height = np.minimum(
            *(
                family.above(taken.taken(side), grid)
                + (taken.value + taken.short)[side][:, None]
                for side in (at, at + 1)
            )
        ).max(axis=1)
        fine = height <= target
        done |= set(zip(left[at[fine]], right[at[fine]]))
        most = max(most, float(height[fine].max(initial=start)) - start)
        if fine.all():
            gap = not_below_rounding(most, max(abs(start), family.h.size))
            return Verdict(gap, None, "", taken.theta.size)
        a, b = left[at[~fine]], right[at[~fine]]
        # Halfway, by how far each is from the fit
        near, far = np.abs(a - theta), np.abs(b - theta)
        inner = np.sqrt(near * far)
        inner = np.where(inner > 0, inner, 0.25 * np.maximum(near, far))
        knots = np.where(b <= theta, theta - inner, theta + inner)
        knots = np.where((knots > a) & (knots < b), knots, 0.5 * (a + b))
        # (and by its own size well below the fit's)
        knots = np.where(
            (b < 0.7 * theta) & (b > 2.0 * a) & (a > 0), np.sqrt(a * b), knots
        )
        if np.any((knots <= a) | (knots >= b)):
            break
    return Verdict(None, None, "too many ceilings", taken.theta.size)


def proves_none(family: Family, phi: NDArray) -> bool:
    """Whether the log-likelihood of ``family`` is proven to have no maximum
    where the coordinate that is its one edge is above 0, from a ``phi``
    near the best: it rises as that falls to 0.

    Let ``E`` be a value that it has at 0 of the coordinate: values as near
    to it as we like are had above 0. At each variance one of two is shown.
    Either every point at or above 0 is below ``E``; or a point below 0 is
    higher than all of them, and then, as the log-likelihood is concave, the
    best for each value of the coordinate only falls from 0 on. So no point
    above 0 is a maximum."""
    if len(family.edges) != 1:
        return False
    with np.errstate(all="ignore"):
        return _proves_none(family, np.asarray(phi, dtype=float))


def _proves_none(family: Family, phi: NDArray) -> bool:
    edge = family.edges[0]
    side = copy(family)
    side.below, side.above_0 = edge, True
    phi = phi.copy()
    phi[edge] = 0.0
    knots = np.r_[0.0, np.geomspace(1e-3, 1e2, 11)]
    start = np.tile(phi, (knots.size, 1))
    taken = side.ceilings(start, knots)
    if taken is None:
        return False
    at_0 = taken.phi.copy()
    at_0[:, edge] = 0.0
    values = family.value(family.h.at(at_0), knots[:, None])
    k = int(np.argmax(values))
    level = float(values[k])
    # Most data show at once that nothing is to be proven: at this variance
    # the best of all has the coordinate above 0
    best = family.ceilings(at_0[[k]], knots[[k]])
    if best is None or (best.phi[0, edge] > 0 and best.value[0] > level):
        return False
    end = side.furthest(taken.taken(np.array([k])), level)
    if end is None:
        return False
    knots = np.unique(np.r_[knots[knots < end], end])
    taken = side.ceilings(np.tile(at_0[k], (knots.size, 1)), knots)
    free = family.ceilings(np.tile(at_0[k], (knots.size, 1)), knots)
    done: set = set()
    for _ in range(_ROUNDS):
        if taken is None or free is None or taken.theta.size > _MOST:
            return False
        more = []
        for i, ab in enumerate(zip(taken.theta, taken.theta[1:])):
            if ab in done:
                continue
            grid = ab[0] + (ab[1] - ab[0]) * _BETWEEN
            grid[-1] = ab[1]
            pair = np.array([i, i + 1])
            most = side.above(taken.taken(pair), np.stack([grid, grid]))
            most += (taken.value + taken.short)[pair][:, None]
            highest = most.min(axis=0)
            least = np.full(grid.size - 1, -np.inf)
            for j in pair:
                if free.phi[j, edge] < 0:
                    A = family.h.at(free.phi[[j]]).A
                    events = float(family.h.events(free.phi[[j]])[0])
                    least = np.fmax(least, events + family.least(A, grid))
            slack = 1e-9 * max(1.0, abs(level))
            if np.all((highest < level - slack) | (least > highest + slack)):
                done.add(ab)
            else:
                more.append(
                    np.sqrt(ab[0] * ab[1]) if ab[0] > 0 else 0.25 * ab[1]
                )
        if not more:
            return True
        new = np.array(more)
        near = np.abs(new[:, None] - taken.theta).argmin(axis=1)
        one = side.ceilings(taken.phi[near], new)
        two = family.ceilings(free.phi[near], new)
        if one is None or two is None:
            return False
        taken, free = taken.joined(one), free.joined(two)
    return False


def runs_to_the_end(family: Family, phi: NDArray) -> bool:
    """Whether the log-likelihood of ``family``, with a gamma frailty, is
    proven to be below the limit of :class:`AtTheEnd` at every point, and so
    to have no maximum. Every ceiling is over all ``phi``, from one near the
    best with no frailty."""
    end = at_the_end(family.h) if isinstance(family, Gamma) else None
    if end is None:
        return False
    # (``B`` is no lower than this one's limit; and what holds from a variance
    # on with its ``T``, the higher, does with any lower one)
    low = end.with_more()
    last = low.from_where()
    if last is None:
        return False
    with np.errstate(all="ignore"):
        first = family.ceilings(np.asarray(phi, float)[None], np.zeros(1))
        if first is None:
            return False
        lost = _ROUNDING * family.scale(low.limit)
        target = low.limit - 1e-9 * max(1.0, abs(low.limit)) - lost
        knots = np.geomspace(1e-2, last, 40)
        found = _cover(family, first, knots, 0.0, target, target)
    return found.gap is not None


def _higher(taken: Ceilings, target: float) -> "Verdict | None":
    """The verdict where one of the points is better than the fit."""
    best = int(np.argmax(taken.value))
    if not taken.value[best] > target:
        return None
    found = taken.phi[best], float(taken.theta[best])
    return Verdict(None, found, "a better fit", taken.theta.size)


def _falls_to(family: Family, level: float, start: float) -> "float | None":
    """A variance from which ``family.far`` is below ``level``, not much
    above the first."""
    grid = start * 2.0 ** np.arange(-8, 200)
    below = np.zeros(0, dtype=bool)
    for at in range(0, grid.size, 26):
        below = family.far(grid[at : at + 26]) < level
        if below.any():
            break
    if not below.any():
        return None
    k = at + int(np.argmax(below))
    fine = grid[k] * np.linspace(0.5, 1.0, 9)[1:]
    return float(fine[np.argmax(family.far(fine) < level)])
